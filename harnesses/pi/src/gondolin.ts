import { createHash } from "node:crypto";
import path from "node:path";
import type { VM } from "@earendil-works/gondolin";
import {
	createBashTool,
	createReadTool,
	createWriteTool,
	type BashOperations,
	type ExtensionFactory,
	type ReadOperations,
	type WriteOperations,
} from "@earendil-works/pi-coding-agent";
import type { NetworkPolicy } from "./protocol.js";
import type { ResolvedGuestRuntime } from "./guest-image.js";
import { MacosIsolation } from "./macos-isolation.js";

export const GUEST_WORKSPACE = "/workspace";
export const GUEST_RESOURCE_ROOT = `${GUEST_WORKSPACE}/.research-resources`;
export const GUEST_TEST_ROOT = `${GUEST_WORKSPACE}/tests`;
export const GUEST_MEMORY = "4G";
const INVENTORY_LIMIT_BYTES = 256 * 1024;

function hostMatches(hostname: string, configured: string): boolean {
	const host = hostname.toLowerCase().replace(/\.$/, "");
	const expected = configured.toLowerCase().replace(/^\*\./, "").replace(/\.$/, "");
	return expected === "*" || host === expected || host.endsWith(`.${expected}`);
}

export function guestPath(hostWorkspace: string, value: string): string {
	const input = value.trim();
	if (!input || input === ".") return GUEST_WORKSPACE;
	let candidate: string;
	if (input === GUEST_WORKSPACE || input.startsWith(`${GUEST_WORKSPACE}/`)) {
		candidate = path.posix.normalize(input);
	} else if (path.isAbsolute(input)) {
		const relative = path.relative(hostWorkspace, input);
		if (relative.startsWith("..") || path.isAbsolute(relative)) {
			throw new Error("path is outside the session workspace");
		}
		candidate = path.posix.join(GUEST_WORKSPACE, relative.split(path.sep).join(path.posix.sep));
	} else {
		candidate = path.posix.resolve(GUEST_WORKSPACE, input.split(path.sep).join(path.posix.sep));
	}
	if (candidate !== GUEST_WORKSPACE && !candidate.startsWith(`${GUEST_WORKSPACE}/`)) {
		throw new Error("path is outside the session workspace");
	}
	return candidate;
}

function readOperations(vm: VM, hostWorkspace: string): ReadOperations {
	return {
		readFile: async (filePath) => vm.fs.readFile(guestPath(hostWorkspace, filePath)),
		access: async (filePath) => {
			await vm.fs.access(guestPath(hostWorkspace, filePath));
		},
		detectImageMimeType: async () => null,
	};
}

function writeOperations(vm: VM, hostWorkspace: string): WriteOperations {
	return {
		writeFile: async (filePath, content) => {
			await vm.fs.writeFile(guestPath(hostWorkspace, filePath), content, { encoding: "utf8" });
		},
		mkdir: async (directory) => {
			await vm.fs.mkdir(guestPath(hostWorkspace, directory), { recursive: true });
		},
	};
}

function bashOperations(vm: VM, hostWorkspace: string): BashOperations {
	return {
		exec: async (command, cwd, { onData, signal, timeout }) => {
			if (signal?.aborted) throw new Error("aborted");
			const controller = new AbortController();
			const abort = () => controller.abort();
			signal?.addEventListener("abort", abort, { once: true });
			let timedOut = false;
			const effectiveTimeout = timeout ?? 180;
			const timer = effectiveTimeout > 0
				? setTimeout(() => {
					timedOut = true;
					controller.abort();
				}, effectiveTimeout * 1000)
				: undefined;
			try {
				const process = vm.exec(["/bin/sh", "-lc", command], {
					cwd: guestPath(hostWorkspace, cwd),
					env: {
						HOME: "/root",
						PATH: "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
					},
					signal: controller.signal,
					stdout: "pipe",
					stderr: "pipe",
				});
				for await (const chunk of process.output()) onData(chunk.data);
				const result = await process;
				return { exitCode: result.exitCode };
			} catch (error) {
				if (signal?.aborted) throw new Error("aborted");
				if (timedOut) throw new Error(`timeout:${effectiveTimeout}`);
				throw error;
			} finally {
				if (timer) clearTimeout(timer);
				signal?.removeEventListener("abort", abort);
			}
		},
	};
}

export class GondolinController {
	private native: MacosIsolation | undefined;
	private vm: VM | undefined;
	private starting: Promise<VM> | undefined;
	private lastSnapshot: Record<string, unknown> | undefined;

	constructor(
		private readonly hostWorkspace: string,
		private readonly hostResources: string,
		private readonly hostTests: string | undefined,
		private readonly networkPolicy: NetworkPolicy,
		private readonly guestRuntime: ResolvedGuestRuntime,
	) {
		if (guestRuntime.assetDir === "native:macos") {
			this.native = new MacosIsolation(hostWorkspace, hostResources, hostTests);
		}
	}

	createExtension(): ExtensionFactory {
		if (this.native) return this.native.createExtension();
		return (pi) => {
			const hostWorkspace = this.hostWorkspace;
			const localRead = createReadTool(hostWorkspace);
			const localWrite = createWriteTool(hostWorkspace);
			const localBash = createBashTool(hostWorkspace);

			const ensureVm = async (): Promise<VM> => {
				if (this.vm) return this.vm;
			if (!this.starting) {
				this.starting = (async () => {
					const { createHttpHooks, ReadonlyProvider, RealFSProvider, VM } = await import("@earendil-works/gondolin");
					const { httpHooks, env } = createHttpHooks({
							...(this.networkPolicy.allowedHosts.length > 0
								? { allowedHosts: this.networkPolicy.allowedHosts }
								: {}),
							blockInternalRanges: false,
							isRequestAllowed: (request) => {
								const hostname = new URL(request.url).hostname;
								return !this.networkPolicy.deniedHosts.some(
									(host) => hostMatches(hostname, host),
								);
							},
						});
						const created = await VM.create({
							sessionLabel: `research-harness-${path.basename(hostWorkspace)}`,
							memory: GUEST_MEMORY,
							sandbox: { imagePath: this.guestRuntime.assetDir },
							rootfs: { mode: "cow", size: this.guestRuntime.rootfsSize },
							httpHooks,
							env,
							vfs: {
								mounts: {
									[GUEST_WORKSPACE]: new RealFSProvider(hostWorkspace),
									[GUEST_RESOURCE_ROOT]: new ReadonlyProvider(new RealFSProvider(this.hostResources)),
									...(this.hostTests ? { [GUEST_TEST_ROOT]: new ReadonlyProvider(new RealFSProvider(this.hostTests)) } : {}),
								},
							},
						});
						this.vm = created;
						this.lastSnapshot = undefined;
						return created;
					})().finally(() => {
						this.starting = undefined;
					});
				}
				return this.starting;
			};

			pi.on("session_start", async () => {
				await ensureVm();
			});
			pi.registerTool({
				...localRead,
				async execute(id, params, signal, onUpdate) {
					const active = await ensureVm();
					return createReadTool(GUEST_WORKSPACE, {
						operations: readOperations(active, hostWorkspace),
					}).execute(id, params, signal, onUpdate);
				},
			});
			pi.registerTool({
				...localWrite,
				async execute(id, params, signal, onUpdate) {
					const active = await ensureVm();
					return createWriteTool(GUEST_WORKSPACE, {
						operations: writeOperations(active, hostWorkspace),
					}).execute(id, params, signal, onUpdate);
				},
			});
			pi.registerTool({
				...localBash,
				async execute(id, params, signal, onUpdate) {
					const active = await ensureVm();
					return createBashTool(GUEST_WORKSPACE, {
						operations: bashOperations(active, hostWorkspace),
					}).execute(id, params, signal, onUpdate);
				},
			});
		};
	}

	async environmentSnapshot(): Promise<Record<string, unknown> | undefined> {
		if (this.native) return this.native.environmentSnapshot();
		if (!this.vm && this.starting) await this.starting;
		if (!this.vm) return this.lastSnapshot;
		return {
			guestRuntime: {
				memory: GUEST_MEMORY,
				imageRef: this.guestRuntime.imageRef,
				recipeSha256: this.guestRuntime.recipeSha256,
				buildId: this.guestRuntime.buildId,
				manifestSha256: this.guestRuntime.manifestSha256,
				architecture: this.guestRuntime.architecture,
				rootfsSize: this.guestRuntime.rootfsSize,
				installPolicy: this.guestRuntime.installPolicy,
			},
			inventories: {
				pipFreeze: await this.inventory("python -m pip freeze --all"),
				micromambaExplicit: await this.inventory(
					"if command -v micromamba >/dev/null 2>&1; then micromamba list --explicit; else exit 127; fi",
				),
				aptManual: await this.inventory(
					"if command -v apt-mark >/dev/null 2>&1; then apt-mark showmanual; else exit 127; fi",
				),
			},
		};
	}

	async quiesce(): Promise<void> {
		if (this.native) return this.native.quiesce();
		let snapshot: Record<string, unknown> | undefined;
		try {
			snapshot = await this.environmentSnapshot();
		} finally {
			await this.close();
		}
		this.lastSnapshot = snapshot;
	}

	async close(): Promise<void> {
		if (this.native) return this.native.close();
		const active = this.vm ?? await this.starting?.catch(() => undefined);
		if (!active) return;
		await active.close();
		if (active.getHostPid() !== null) throw new Error("Gondolin guest is still running after close");
		if (this.vm === active) this.vm = undefined;
	}

	private async inventory(command: string): Promise<Record<string, unknown>> {
		if (!this.vm) return { command, error: "guest was not started" };
		try {
			const result = await this.vm.exec(["/bin/sh", "-lc", command], {
				signal: AbortSignal.timeout(5000),
				cwd: GUEST_WORKSPACE,
				env: {
					HOME: "/root",
					PATH: "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
				},
			});
			return {
				command,
				exitCode: result.exitCode,
				stdout: compactOutput(result.stdout),
				stderr: compactOutput(result.stderr),
			};
		} catch (error) {
			return { command, error: (error as Error).message };
		}
	}
}

function compactOutput(value: string): Record<string, unknown> {
	const bytes = Buffer.from(value);
	if (bytes.length <= INVENTORY_LIMIT_BYTES) {
		return { value, bytes: bytes.length, truncated: false };
	}
	return {
		value: bytes.subarray(0, INVENTORY_LIMIT_BYTES).toString("utf8"),
		bytes: bytes.length,
		truncated: true,
		sha256: createHash("sha256").update(bytes).digest("hex"),
	};
}
