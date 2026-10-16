import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { basename, dirname, isAbsolute, join, posix, relative, resolve, sep } from "node:path";
import { cp, lstat, mkdir, readFile, readdir, readlink, rm, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import {
	createSyntheticSourceInfo,
	createAgentSession,
	CURRENT_SESSION_VERSION,
	DefaultResourceLoader,
	ModelRuntime,
	SessionManager,
	SettingsManager,
	type AgentSession,
	type Skill,
	type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Type, type TUnsafe } from "typebox";
import { GUEST_RESOURCE_ROOT, GUEST_WORKSPACE, GondolinController } from "./gondolin.js";
import { resolveGuestRuntime, type ResolvedGuestRuntime } from "./guest-image.js";
import { HistoryController } from "./history.js";
import { bindResearchContext } from "./research-context.js";
import { ToolBudgetController, type ToolUsageSnapshot } from "./tool-budget.js";
import { ProtocolError, TurnExecutionError } from "./protocol.js";
import type {
	CancelTurnFrame,
	HarnessLimits,
	HarnessProfileConfig,
	InitializeFrame,
	InspectTurnFrame,
	ReconcileTurnFrame,
	SessionTurnInput,
	SubmissionError,
	SubmittedArtifact,
	SubmissionValidator,
} from "./protocol.js";
import { ProviderProxy, type ProviderTurnSummary } from "./provider-proxy.js";
import {
	snapshotSubmissionArtifacts,
	verifySubmissionRecord,
	type TerminalSubmission,
} from "./submission.js";
import { atomicJson, canonicalJson, canonicalSha256, sha256 } from "./trace.js";
import { parseStrictJson } from "./strict-json.js";

const APP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const RESOURCE_DIRECTORY = ".research-resources";
const MODEL_CONTEXT_WINDOW = 262_144;
const COMPACTION_SETTINGS = {
	enabled: true,
	reserveTokens: 48_000,
	keepRecentTokens: 20_000,
};
export const ISOLATED_RESOURCE_DISCOVERY = {
	noExtensions: true,
	noSkills: true,
	systemPrompt: "",
	appendSystemPrompt: [],
	noPromptTemplates: true,
	noThemes: true,
	noContextFiles: true,
};
const GUEST_RUNTIME_INSTRUCTIONS = `## Guest runtime
- /workspace is an isolated writable task workspace. Task tests at /workspace/tests are read-only. Shared task data, when configured, is read-only at /workspace/data; use it while developing.
- Use the registered read and write tools for files. apply_patch is not available in the guest.
- Invoke task tools directly by their registered tool names. Do not run their implementation files; runtimes such as Node.js may not be installed.`;

interface SavedSubmission {
	submission: TerminalSubmission;
	toolUsage: ToolUsageSnapshot;
}

function interruptedSubmission(turnAttemptId: string, reason: string): TerminalSubmission {
	const submissionJson = canonicalJson({ artifacts: [], submission: {} });
	return { submissionStatus: "rejected", submissionId: `${turnAttemptId}-interrupted`,
		submissionJson, submissionDigest: sha256(submissionJson), submission: {},
		submittedArtifacts: [], validationErrors: [{ path: "/", code: "interrupted_turn", message: reason,
			hint: "Continue from the saved workspace and submit the complete batch." }] };
}

export interface CommittedTurn {
	profileId: string;
	sessionId: string;
	deliveryId: string;
	turnAttemptId: string;
	roundIndex: number;
	historyFromSeq: number;
	historyToSeq: number;
	historyDigest: string;
	deliveryDigest: string;
	attemptInputDigest: string;
	payloadDigest: string;
	replayed: boolean;
	settlementKind: "native" | "reconciled";
	submissionStatus: "accepted" | "rejected";
	submissionId: string;
	submissionJson: string;
	submissionDigest: string;
	submission: Record<string, unknown>;
	submittedArtifacts: SubmittedArtifact[];
	validationErrors: SubmissionError[];
	usage: {
		providerCalls: number;
		unsettledProviderCallIds: string[];
		unfinishedProviderCallIds: string[];
		toolCalls: Record<string, number>;
		artifactBytes: number;
	};
	toolBudget: ToolUsageSnapshot["toolBudget"];
	artifacts: {
		turn: string;
		session: string | undefined;
	};
}

interface PreparedTurn {
	turn: CommittedTurn;
	bindingSha256: string;
	submissionSha256: string;
}

function isInside(root: string, value: string): boolean {
	const path = relative(resolve(root), resolve(value));
	return path === "" || (path !== ".." && !path.startsWith(`..${sep}`) && !isAbsolute(path));
}

function selectedSkills(skills: Skill[], directories: string[]): Skill[] {
	return skills.filter((skill) => directories.some((directory) => isInside(directory, skill.filePath)));
}

function guestResourcePath(hostResourceRoot: string, value: string): string {
	if (!isInside(hostResourceRoot, value)) throw new Error(`resource path escaped snapshot: ${value}`);
	const suffix = relative(hostResourceRoot, value).split(sep).join(posix.sep);
	return suffix ? posix.join(GUEST_RESOURCE_ROOT, suffix) : GUEST_RESOURCE_ROOT;
}

async function optionalJson<T>(path: string): Promise<T | undefined> {
	try {
		const value: unknown = JSON.parse(await readFile(path, "utf8"));
		if (!value || typeof value !== "object" || Array.isArray(value)) {
			throw new Error(`saved JSON is not an object: ${path}`);
		}
		return value as T;
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
		throw error;
	}
}

interface SessionBinding {
	schema: "research_loop.pi-session-binding.v1";
	sessionId: string;
	sessionFile: string | null;
	leafId: string | null;
	sha256: string | null;
	workspaceSha256: string;
	transcriptCwd: string;
	historyBaseSeq: number;
	historyToSeq: number;
}

async function transcriptSha256(path: string, sessionId: string, workspace: string): Promise<string> {
	const stat = await lstat(path);
	if (!stat.isFile()) throw new Error("Pi transcript is not a regular file");
	const content = await readFile(path);
	let header: Record<string, unknown>;
	try {
		header = JSON.parse(content.toString("utf8").split("\n", 1)[0] ?? "null") as Record<string, unknown>;
	} catch {
		throw new Error("Pi transcript header is invalid");
	}
	if (header?.type !== "session" || header.version !== CURRENT_SESSION_VERSION
		|| header.id !== sessionId || header.cwd !== workspace) {
		throw new Error("Pi transcript header differs from the sealed binding");
	}
	return sha256(content);
}

export async function openBoundSession(profileRoot: string, workspace: string,
	sessionDirectory: string): Promise<SessionManager> {
	const bindingPath = join(profileRoot, "session-binding.json");
	const binding = await optionalJson<SessionBinding>(bindingPath);
	const files = (await readdir(sessionDirectory)).filter((name) => name.endsWith(".jsonl"));
	if (!binding) {
		if (files.length) throw new Error("Pi transcript exists without a session binding");
		const manager = SessionManager.create(workspace, sessionDirectory);
		await atomicJson(bindingPath, {
			schema: "research_loop.pi-session-binding.v1", sessionId: manager.getSessionId(),
			sessionFile: null, leafId: null, sha256: null,
			workspaceSha256: await directorySha256(workspace, true),
			transcriptCwd: workspace, historyBaseSeq: 0, historyToSeq: 0,
		} satisfies SessionBinding);
		return manager;
	}
	if (binding.schema !== "research_loop.pi-session-binding.v1" || typeof binding.sessionId !== "string"
		|| !binding.sessionId || typeof binding.workspaceSha256 !== "string"
		|| !/^[a-f0-9]{64}$/.test(binding.workspaceSha256)
		|| typeof binding.transcriptCwd !== "string" || !binding.transcriptCwd
		|| !Number.isSafeInteger(binding.historyBaseSeq) || binding.historyBaseSeq < 0
		|| !Number.isSafeInteger(binding.historyToSeq) || binding.historyToSeq < binding.historyBaseSeq) {
		throw new Error("Pi session binding is invalid");
	}
	if (await directorySha256(workspace, true) !== binding.workspaceSha256) {
		throw new Error("Pi workspace differs from the sealed binding");
	}
	if (binding.sessionFile === null) {
		if (binding.leafId !== null || binding.sha256 !== null || files.length
			|| binding.transcriptCwd !== workspace || binding.historyToSeq !== 0) {
			throw new Error("unsettled Pi transcript requires reconciliation");
		}
		return SessionManager.create(workspace, sessionDirectory, { id: binding.sessionId });
	}
	if (typeof binding.sessionFile !== "string" || binding.sessionFile !== basename(binding.sessionFile)
		|| !binding.sessionFile.endsWith(".jsonl") || typeof binding.leafId !== "string"
		|| !binding.leafId || typeof binding.sha256 !== "string"
		|| !/^[a-f0-9]{64}$/.test(binding.sha256)
		|| !files.includes(binding.sessionFile)) {
		throw new Error("Pi bound session file is missing or invalid");
	}
	const path = join(sessionDirectory, binding.sessionFile);
	if (await transcriptSha256(path, binding.sessionId, binding.transcriptCwd) !== binding.sha256) {
		throw new Error("Pi transcript differs from the sealed binding");
	}
	const manager = SessionManager.open(path, sessionDirectory, workspace);
	if (manager.getSessionId() !== binding.sessionId || manager.getLeafId() !== binding.leafId) {
		throw new Error("Pi transcript leaf differs from the sealed binding");
	}
	return manager;
}

export async function sealBoundSession(profileRoot: string, workspace: string,
	sessionDirectory: string, manager: SessionManager, historyToSeq: number): Promise<void> {
	const bindingPath = join(profileRoot, "session-binding.json");
	const prior = await optionalJson<SessionBinding>(bindingPath);
	const file = manager.getSessionFile();
	const leafId = manager.getLeafId();
	if (!prior || prior.sessionId !== manager.getSessionId() || !file || !leafId
		|| dirname(file) !== sessionDirectory || !Number.isSafeInteger(historyToSeq)
		|| historyToSeq < prior.historyToSeq) throw new Error("Pi session cannot be sealed");
	const names = (await readdir(sessionDirectory)).filter((name) => name.endsWith(".jsonl"));
	if (!names.includes(basename(file))) {
		throw new Error("Pi bound session file is missing");
	}
	await atomicJson(bindingPath, {
		schema: "research_loop.pi-session-binding.v1", sessionId: prior.sessionId,
		sessionFile: basename(file), leafId,
		sha256: await transcriptSha256(file, prior.sessionId, prior.transcriptCwd),
		workspaceSha256: await directorySha256(workspace, true),
		transcriptCwd: prior.transcriptCwd,
		historyBaseSeq: prior.historyBaseSeq, historyToSeq,
	} satisfies SessionBinding);
}

// Recovery is explicit: the caller must stop and verify all previous session/guest writers first.
export async function prepareStoppedTurn(artifactRoot: string, profileId: string,
	turnAttemptId: string): Promise<string> {
	if (![profileId, turnAttemptId].every((value) => /^[a-zA-Z0-9_-]+$/.test(value))) {
		throw new Error("invalid stopped turn identity");
	}
	const profileRoot = join(artifactRoot, "sessions", profileId);
	const turnRoot = join(profileRoot, "turns", turnAttemptId);
	const receiptRoot = join(artifactRoot, "turns", turnAttemptId);
	const preparedPath = join(receiptRoot, "turn_prepared.json");
	const prepared = await optionalJson<PreparedTurn>(preparedPath);
	if (prepared) return sha256(await readFile(preparedPath));
	const saved = await optionalJson<SavedSubmission>(join(turnRoot, "submission.json"));
	const input = JSON.parse(await readFile(join(turnRoot, "input.json"), "utf8")) as SessionTurnInput;
	if (input.profileId !== profileId || input.turnAttemptId !== turnAttemptId) throw new Error("turn identity differs");
	const index = await readFile(join(turnRoot, "provider_index.jsonl"), "utf8");
	if (!index.endsWith("\n")) throw new Error("provider index is incomplete");
	const started = new Set<string>();
	const completed = new Set<string>();
	const finished = new Set<string>();
	for (const line of index.trimEnd().split("\n")) {
		const row = JSON.parse(line);
		if (row.profileId !== profileId || row.turnAttemptId !== turnAttemptId) throw new Error("provider identity differs");
		if (row.type === "provider_call_started") started.add(row.requestId);
		if (row.type === "provider_exchange" && ["complete", "usage_unknown"].includes(row.settlement.status)) {
			finished.add(row.requestId);
			if (row.settlement.status === "complete") completed.add(row.requestId);
		}
	}
	if (saved) {
		if (saved.submission.submissionStatus === "accepted" && [...started].some((id) => !finished.has(id))) {
			throw new Error("submitted turn has unfinished provider calls");
		}
		await verifySubmissionRecord(saved.submission, artifactRoot);
	}
	const budget = JSON.parse(await readFile(join(turnRoot, "tool-budget.json"), "utf8"));
	const toolUsage: ToolUsageSnapshot = { toolCalls: budget.used,
		toolBudget: Object.fromEntries(Object.entries(budget.limits).map(([name, limit]) =>
			[name, { limit: limit as number, used: budget.used[name] ?? 0, remaining: budget.remaining[name] }])) };
	const workspace = join(profileRoot, "workspace");
	const sessionDirectory = join(profileRoot, "pi-session");
	const binding = JSON.parse(await readFile(join(profileRoot, "session-binding.json"), "utf8")) as SessionBinding;
	const files = (await readdir(sessionDirectory)).filter((name) => name.endsWith(".jsonl"));
	const managers = files.map((name) => SessionManager.open(join(sessionDirectory, name), sessionDirectory, workspace))
		.filter((manager) => manager.getSessionId() === binding.sessionId);
	if (managers.length !== 1) throw new Error("stopped session transcript is ambiguous");
	const manager = managers[0]!;
	const submission = saved?.submission ?? interruptedSubmission(turnAttemptId, "Previous worker execution was stopped before submission; continue from its saved workspace and trace.");
	if (!saved) await atomicJson(join(turnRoot, "submission.json"), { submission, toolUsage } satisfies SavedSubmission);
	await sealBoundSession(profileRoot, workspace, sessionDirectory, manager, input.historyToSeq);
	let artifactBytes = Buffer.byteLength(index);
	for (const name of await readdir(join(turnRoot, "provider"))) {
		artifactBytes += (await readFile(join(turnRoot, "provider", name))).length;
	}
	const turn: CommittedTurn = {
		profileId, sessionId: manager.getSessionId(), turnAttemptId,
		deliveryId: input.deliveryId, deliveryDigest: input.deliveryDigest,
		attemptInputDigest: input.attemptInputDigest, payloadDigest: input.payloadDigest,
		roundIndex: input.roundIndex, historyFromSeq: input.historyFromSeq,
		historyToSeq: input.historyToSeq, historyDigest: input.historyDigest,
		replayed: false, settlementKind: "reconciled", ...submission,
		usage: { providerCalls: started.size, artifactBytes, toolCalls: toolUsage.toolCalls,
			unsettledProviderCallIds: [...started].filter((id) => !completed.has(id)),
			unfinishedProviderCallIds: [...started].filter((id) => !finished.has(id)) },
		toolBudget: toolUsage.toolBudget,
		artifacts: { turn: relative(artifactRoot, turnRoot),
			session: relative(artifactRoot, manager.getSessionFile()!) },
	};
	await atomicJson(preparedPath, { turn,
		bindingSha256: sha256(await readFile(join(profileRoot, "session-binding.json"))),
		submissionSha256: sha256(await readFile(join(turnRoot, "submission.json"))),
	} satisfies PreparedTurn);
	return sha256(await readFile(preparedPath));
}

type InspectIdentity = Pick<SessionTurnInput, "profileId" | "deliveryId" | "turnAttemptId"
	| "deliveryDigest" | "attemptInputDigest" | "payloadDigest">;

function matchesInspectIdentity(value: InspectIdentity, input: InspectIdentity): boolean {
	return value.profileId === input.profileId && value.deliveryId === input.deliveryId
		&& value.turnAttemptId === input.turnAttemptId && value.deliveryDigest === input.deliveryDigest
		&& value.attemptInputDigest === input.attemptInputDigest && value.payloadDigest === input.payloadDigest;
}

async function directorySha256(root: string, includeSymlinks = false): Promise<string> {
	const files: Array<{ path: string; sha256: string } | { path: string; symlink: string }> = [];
	async function visit(directory: string): Promise<void> {
		const entries = await readdir(directory, { withFileTypes: true });
		entries.sort((left, right) => Buffer.compare(
			Buffer.from(left.name),
			Buffer.from(right.name),
		));
		for (const entry of entries) {
			const path = join(directory, entry.name);
			if (entry.isDirectory()) await visit(path);
			else if (entry.isFile()) {
				const digest = createHash("sha256");
				for await (const chunk of createReadStream(path)) digest.update(chunk);
				files.push({ path: relative(root, path).replaceAll("\\", "/"), sha256: digest.digest("hex") });
			}
			else if (includeSymlinks && entry.isSymbolicLink()) {
				files.push({ path: relative(root, path).replaceAll("\\", "/"), symlink: await readlink(path) });
			} else throw new Error(`unsupported skill resource entry: ${path}`);
		}
	}
	await visit(root);
	return canonicalSha256(files);
}

export async function pinInitialization(root: string, identity: unknown): Promise<string> {
	const manifestPath = join(root, "manifest.json");
	const previous = await optionalJson<{ initializationSha256?: string }>(manifestPath);
	if (previous) {
		if (typeof previous.initializationSha256 !== "string"
			|| !/^[a-f0-9]{64}$/.test(previous.initializationSha256)) {
			throw new Error("Harness initialization identity is invalid");
		}
		return previous.initializationSha256;
	}
	try {
		if ((await readdir(join(root, "sessions"))).length) {
			throw new Error("Harness sessions exist without an initialization manifest");
		}
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
	}
	const digest = canonicalSha256(identity);
	await atomicJson(manifestPath, { initializationSha256: digest });
	return digest;
}

async function copyDirectory(source: string, target: string): Promise<void> {
	await cp(source, target, { recursive: true, dereference: false, verbatimSymlinks: true });
}

async function runtimePackages(): Promise<Record<string, string>> {
	const lockBody = await readFile(join(APP_ROOT, "pnpm-lock.yaml"));
	async function version(name: string): Promise<string> {
		const installed = JSON.parse(await readFile(join(APP_ROOT, "node_modules", name, "package.json"), "utf8"));
		const value = installed.version;
		if (typeof value !== "string") throw new Error(`installed package version missing: ${name}`);
		return value;
	}
	return {
		node: process.version,
		piCodingAgent: await version("@earendil-works/pi-coding-agent"),
		gondolin: await version("@earendil-works/gondolin"),
		packageLockSha256: sha256(lockBody),
	};
}

function sessionTools(historyToolEnabled: boolean, taskTools: string[], terminalTool: string | undefined): string[] {
    return ["read", "write", "bash", ...(historyToolEnabled ? ["get_trial_history"] : []), ...taskTools, ...(terminalTool ? [terminalTool] : [])];
}

export class SubmissionController {
	private readonly parameters: TUnsafe<Record<string, unknown>>;
	private attemptIndex = 0;
	private profileId = "";
	private turnAttemptId = "";
	private turnRoot = "";
	private value: TerminalSubmission | undefined;
	private persist: ((submission: TerminalSubmission) => Promise<void>) | undefined;
	private validate: SubmissionValidator | undefined;

	constructor(
		private readonly config: InitializeFrame,
		private readonly workspace: string,
	) {
		this.parameters = Type.Unsafe<Record<string, unknown>>(
			config.submissionContract.payloadSchema,
		);
	}

	async begin(
		profileId: string,
		turnAttemptId: string,
		turnRoot: string,
		persist: (submission: TerminalSubmission) => Promise<void>,
		validate: SubmissionValidator,
	): Promise<void> {
		this.profileId = profileId;
		this.turnAttemptId = turnAttemptId;
		this.turnRoot = turnRoot;
		this.attemptIndex = 0;
		try {
			for (const name of await readdir(join(turnRoot, "attempts"))) {
				if (/^\d+$/.test(name)) this.attemptIndex = Math.max(this.attemptIndex, Number(name));
			}
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
		}
		this.value = undefined;
		this.persist = persist;
		this.validate = validate;
	}

	get submission(): TerminalSubmission | undefined {
		return this.value;
	}

	async submitText(text: string): Promise<void> {
		const payload = parseStrictJson(text);
		if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new Error("Return one JSON object");
		// Admission and receipts are identical; no submission tool is exposed to plain Pi.
		await this.tool().execute("final-text", payload as Record<string, unknown>, undefined, undefined, {} as never);
	}

	tool(): ToolDefinition<TUnsafe<Record<string, unknown>>> {
		const toolName = this.config.submissionContract.toolName;
		return {
			name: toolName,
			label: "Submit result",
			description: "Submit the complete structured result as the only tool call to close this turn. Validation errors must be repaired before resubmission.",
			promptSnippet: `${toolName}: submit the complete structured result`,
			parameters: this.parameters,
			executionMode: "sequential",
			execute: async (_toolCallId, params) => {
				if (this.value) throw new Error(`${toolName} may be called only once per turn`);
				this.attemptIndex += 1;
				if (!this.validate) throw new Error("submission validator is not initialized");
				const submission = { ...params };
				const attemptRoot = join(
					this.turnRoot,
					"attempts",
					this.attemptIndex.toString().padStart(4, "0"),
				);
				let artifacts: SubmittedArtifact[];
				try {
					artifacts = await snapshotSubmissionArtifacts(
						this.config.submissionContract.artifactRules,
						this.workspace,
						this.config.artifactRoot,
						this.turnRoot,
						this.attemptIndex,
						submission,
					);
				} catch (error) {
					await rm(attemptRoot, { recursive: true, force: true });
					throw error;
				}
				const submissionJson = canonicalJson({ artifacts, submission });
				const submissionDigest = sha256(submissionJson);
				const decision = await this.validate({
					profileId: this.profileId,
					turnAttemptId: this.turnAttemptId,
					attemptIndex: this.attemptIndex,
					submission,
					artifacts,
					submissionJson,
					submissionDigest,
				});
				if ((decision.decision === "accept") !== (decision.errors.length === 0)) {
					throw new Error("submission validator returned an inconsistent decision");
				}
				await atomicJson(join(attemptRoot, "validation.json"), {
					attemptIndex: this.attemptIndex,
					decision: decision.decision,
					errors: decision.errors,
					submission,
					submissionJson,
					submissionDigest,
					artifacts,
				});
				if (decision.decision === "retry") {
					throw new Error(
						"Submission rejected by the task validator. Repair the reported paths and resubmit. "
						+ `Validation report: ${JSON.stringify(decision)}`,
					);
				}
				const terminal: TerminalSubmission = {
					submissionStatus: decision.decision === "accept" ? "accepted" : "rejected",
					submissionId: `${this.turnAttemptId}-submission-${this.attemptIndex}`,
					submissionDigest,
					submission,
					submittedArtifacts: artifacts,
					validationErrors: decision.errors,
					submissionJson,
				};
				if (!this.persist) throw new Error("submission turn is not initialized");
				await this.persist(terminal);
				this.value = terminal;
				return {
					terminate: true,
					content: [{
						type: "text",
						text: decision.decision === "accept"
							? "Submission accepted. End this turn now."
							: "Submission rejected and the turn is closed.",
					}],
					details: {
						submissionId: terminal.submissionId,
						status: terminal.submissionStatus,
					},
				};
			},
		};
	}

}

export class PersistentProfileSession {
	private readonly profileRoot: string;
	private readonly workspace: string;
	private readonly resourceRoot: string;
	private readonly testRoot: string | undefined;
	private readonly sessionDirectory: string;
	private readonly toolBudget: ToolBudgetController;
	private readonly gondolin: GondolinController;
	private readonly history = new HistoryController();
	private readonly submissions: SubmissionController;
	private session: AgentSession | undefined;
	private recoveryIssue: string | undefined;
	private cancelReason: string | undefined;
	private cancelable = false;
	private historyCursor = 0;
	private retryableDelivery: Pick<CommittedTurn, "deliveryId" | "deliveryDigest" | "historyFromSeq" | "historyToSeq"> | undefined;
	private agentsSha256 = "";
	private skillDirSha256: string[] = [];

	constructor(
		private readonly profile: HarnessProfileConfig,
		private readonly config: InitializeFrame,
		private readonly proxy: ProviderProxy,
		guestRuntime: ResolvedGuestRuntime,
	) {
		this.profileRoot = join(config.artifactRoot, "sessions", profile.profileId);
		this.workspace = join(this.profileRoot, "workspace");
		this.resourceRoot = join(this.workspace, RESOURCE_DIRECTORY);
		this.testRoot = config.testSuite ? join(this.profileRoot, "task-tests") : undefined;
		this.sessionDirectory = join(this.profileRoot, "pi-session");
		this.toolBudget = new ToolBudgetController(
			config.limits.toolCallBudgets,
		);
		this.gondolin = new GondolinController(
			this.workspace,
			this.resourceRoot,
			this.testRoot,
			config.networkPolicy,
			guestRuntime,
		);
		this.submissions = new SubmissionController(config, this.workspace);
	}

	async initialize(): Promise<void> {
		await this.initializeWorkspace();
		await this.initializeTests();
		await mkdir(this.sessionDirectory, { recursive: true });
		const agents = await readFile(this.profile.agentsPath, "utf8");
		const plain = this.config.contextMode === "plain";
		if (plain && agents.trim()) throw new Error("plain Pi requires an empty instruction resource");
		this.agentsSha256 = sha256(agents);
		if (this.agentsSha256 !== this.profile.agentsSha256) {
			throw new Error(`AGENTS.md digest mismatch for profile ${this.profile.profileId}`);
		}
		this.skillDirSha256 = await Promise.all(this.profile.skillDirs.map((path) => directorySha256(path)));
		if (this.skillDirSha256.some((value, index) => value !== this.profile.skillDirSha256[index])) {
			throw new Error(`skill directory digest mismatch for profile ${this.profile.profileId}`);
		}
		const skillDirectories = await this.snapshotResources(agents);
		for (const extension of this.config.toolExtensions) {
			if (sha256(await readFile(extension.path)) !== extension.sha256) {
				throw new Error(`tool extension digest mismatch: ${extension.path}`);
			}
		}
		const providerId = `research-harness-${this.profile.profileId}`;
		const agentDirectory = join(this.profileRoot, "pi-agent");
		await mkdir(agentDirectory, { recursive: true });
		const modelsPath = join(agentDirectory, "models.json");
		await atomicJson(modelsPath, {
			providers: {
				[providerId]: {
					baseUrl: this.proxy.baseUrl(this.profile.profileId),
					api: "openai-responses",
					apiKey: "sidecar-proxy-token",
					models: [{
						id: this.config.model,
						name: this.config.model,
						reasoning: true,
						thinkingLevelMap: {
							off: "none",
							minimal: "minimal",
							low: "low",
							medium: "medium",
							high: "high",
							xhigh: "xhigh",
							max: "max",
						},
						input: ["text"],
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
						contextWindow: MODEL_CONTEXT_WINDOW,
						maxTokens: 32768,
					}],
				},
			},
		});

		const authPath = join(agentDirectory, "auth.json");
		let modelRuntime: ModelRuntime;
		try {
			modelRuntime = await ModelRuntime.create({
				authPath,
				modelsPath,
				refreshOnCreate: false,
			});
			await modelRuntime.setRuntimeApiKey(providerId, "sidecar-proxy-token");
		} finally {
			await rm(authPath, { force: true });
		}
		const model = modelRuntime.getModel(providerId, this.config.model);
		if (!model) throw new Error(`Pi model registration failed for ${providerId}/${this.config.model}`);

		const settings = SettingsManager.inMemory({
			compaction: COMPACTION_SETTINGS,
			retry: { enabled: false },
		});
		const extensionPaths = this.config.toolExtensions.map((extension) => extension.path);
		const loader = new DefaultResourceLoader({
			cwd: this.workspace,
			agentDir: agentDirectory,
			settingsManager: settings,
			...ISOLATED_RESOURCE_DISCOVERY,
			additionalExtensionPaths: extensionPaths,
			additionalSkillPaths: skillDirectories,
			extensionFactories: [
				(pi) => {
					pi.on("before_agent_start", (event) => {
						if (!plain) event.systemPromptOptions.customPrompt = "You are a task agent operating in an isolated workspace. Follow the supplied role instructions.";
						event.systemPromptOptions.cwd = GUEST_WORKSPACE;
					});
				},
				this.gondolin.createExtension(),
				this.toolBudget.createExtension(),
			],
			skillsOverride: ({ skills, diagnostics }) => ({
				skills: selectedSkills(skills, skillDirectories).map((skill) => {
					const filePath = guestResourcePath(this.resourceRoot, skill.filePath);
					const baseDir = posix.dirname(filePath);
					return {
						...skill,
						filePath,
						baseDir,
						sourceInfo: createSyntheticSourceInfo(filePath, {
							source: "task-local",
							scope: "project",
							baseDir,
						}),
					};
				}),
				diagnostics,
			}),
			agentsFilesOverride: () => ({
				agentsFiles: plain ? [] : [{ path: posix.join(GUEST_RESOURCE_ROOT, "AGENTS.md"), content: agents }],
			}),
			appendSystemPromptOverride: () => plain ? [] : [GUEST_RUNTIME_INSTRUCTIONS],
		});
		await loader.reload();
		const extensionErrors = loader.getExtensions().errors;
		if (extensionErrors.length > 0) {
			throw new Error(`Pi extension load failed: ${extensionErrors.map((item) => item.error).join("; ")}`);
		}
		for (const configured of this.config.toolExtensions) {
			const loaded = loader.getExtensions().extensions.find(
				(extension) => extension.resolvedPath === resolve(configured.path));
			const actual = loaded ? [...loaded.tools.keys()].sort() : [];
			if (canonicalJson(actual) !== canonicalJson([...configured.toolNames].sort())) {
				throw new Error(`Pi extension tools differ from the declared manifest: ${configured.path}`);
			}
		}

		let manager: SessionManager;
		try {
			manager = await openBoundSession(this.profileRoot, this.workspace, this.sessionDirectory);
			const binding = await optionalJson<SessionBinding>(join(this.profileRoot, "session-binding.json"));
			this.historyCursor = await this.recoverHistoryCursor();
		} catch (error) {
			this.recoveryIssue = (error as Error).message;
			return;
		}
		const { session } = await createAgentSession({
			cwd: this.workspace,
			agentDir: agentDirectory,
			modelRuntime,
			model,
			thinkingLevel: this.config.thinking,
			resourceLoader: loader,
			settingsManager: settings,
			sessionManager: manager,
			customTools: [
				...(this.config.historyToolEnabled ? [this.history.tool()] : []),
				...(plain ? [] : [this.submissions.tool()]),
			],
			tools: sessionTools(
				this.config.historyToolEnabled,
				this.config.toolExtensions.flatMap((extension) => extension.toolNames),
				plain ? undefined : this.config.submissionContract.toolName,
			),
		});
		this.session = session;
		// Pi can append a model or thinking entry during construction; a sealed resume must stay byte-exact.
		try {
			await openBoundSession(this.profileRoot, this.workspace, this.sessionDirectory);
		} catch (error) {
			this.recoveryIssue = (error as Error).message;
		}
	}

	get executionState(): "ready" | "reconcile_only" {
		return this.recoveryIssue ? "reconcile_only" : "ready";
	}

	requestCancel(reason: string): void {
		if (!this.session || !this.cancelable) {
			throw new ProtocolError("invalid_state", "turn is not in a cancelable execution phase; inspect its result");
		}
		if (this.cancelReason) return;
		this.cancelReason = reason;
		void this.session.abort().catch((error: unknown) => {
			this.recoveryIssue = `cancel abort failed: ${(error as Error).message}`;
		});
	}

	private async snapshotResources(agents: string): Promise<string[]> {
		const bound = await optionalJson(join(this.profileRoot, "session-binding.json"));
		await mkdir(this.resourceRoot, { recursive: true });
		const agentsPath = join(this.resourceRoot, "AGENTS.md");
		if (!bound) {
			await rm(join(this.resourceRoot, "skills"), { recursive: true, force: true });
			await writeFile(agentsPath, agents, "utf8");
		} else if (await readFile(agentsPath, "utf8") !== agents) {
			throw new Error(`AGENTS.md snapshot differs for profile ${this.profile.profileId}`);
		}
		const skillDirectories: string[] = [];
		for (const [index, configuredDirectory] of this.profile.skillDirs.entries()) {
			const source = resolve(configuredDirectory);
			const target = join(this.resourceRoot, "skills", String(index), basename(source));
			if (!bound) await copyDirectory(source, target);
			if (await directorySha256(target) !== this.skillDirSha256[index]) {
				throw new Error(`skill snapshot digest mismatch for profile ${this.profile.profileId}`);
			}
			skillDirectories.push(target);
		}
		return skillDirectories;
	}

	private async initializeWorkspace(): Promise<void> {
		const seed = this.config.workspaceSeed;
		if (!seed) {
			await mkdir(this.workspace, { recursive: true });
			return;
		}
		const receipt = join(this.profileRoot, "workspace-seed.json");
		const existing = await optionalJson<{ sha256?: string }>(receipt);
		if (existing) {
			if (existing.sha256 !== seed.sha256) throw new Error("workspace seed identity differs");
			return;
		}
		if (isInside(this.workspace, seed.path) || isInside(seed.path, this.workspace)) {
			throw new Error("workspace seed overlaps the active workspace");
		}
		if (!(await lstat(seed.path)).isDirectory() || await directorySha256(seed.path) !== seed.sha256) {
			throw new Error("workspace seed digest mismatch");
		}
		const names = await readdir(seed.path);
		if (names.includes(RESOURCE_DIRECTORY) || (this.config.testSuite && names.includes("tests"))) {
			throw new Error("workspace seed contains a reserved mount path");
		}
		await copyDirectory(seed.path, this.workspace);
		if (await directorySha256(this.workspace) !== seed.sha256) {
			throw new Error("workspace seed copy differs");
		}
		await atomicJson(receipt, { sha256: seed.sha256 });
	}

	private async initializeTests(): Promise<void> {
		const suite = this.config.testSuite;
		if (!suite || !this.testRoot) return;
		if (isInside(this.workspace, suite.path) || isInside(suite.path, this.workspace)) {
			throw new Error("test suite overlaps the active workspace");
		}
		if (!(await lstat(suite.path)).isDirectory() || await directorySha256(suite.path) !== suite.sha256) {
			throw new Error("test suite digest mismatch");
		}
		await copyDirectory(suite.path, this.testRoot);
		if (await directorySha256(this.testRoot) !== suite.sha256) {
			throw new Error("test suite snapshot differs");
		}
	}


	async inspectTurn(input: InspectTurnFrame): Promise<{ status: "unstarted" | "unknown" | "unsettled" | "committed"; turn: CommittedTurn | null }> {
		if (input.profileId !== this.profile.profileId) throw new Error("inspect profile does not match session");
		const saved = await optionalJson<SessionTurnInput>(
			join(this.profileRoot, "turns", input.turnAttemptId, "input.json"));
		const committed = await optionalJson<CommittedTurn>(
			join(this.config.artifactRoot, "turns", input.turnAttemptId, "turn_committed.json"));
		if (!saved) {
			if (committed) return { status: "unsettled", turn: null };
			try {
				await lstat(join(this.profileRoot, "turns", input.turnAttemptId));
				return { status: "unknown", turn: null };
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
				return { status: "unstarted", turn: null };
			}
		}
		if (!matchesInspectIdentity(saved, input)) {
			throw new Error("inspect turn identity mismatch");
		}
		if (!committed) return { status: "unsettled", turn: null };
		if (!matchesInspectIdentity(committed, input)
			|| committed.roundIndex !== saved.roundIndex
			|| committed.historyFromSeq !== saved.historyFromSeq
			|| committed.historyToSeq !== saved.historyToSeq
			|| committed.historyDigest !== saved.historyDigest) {
			throw new Error("inspect committed turn identity mismatch");
		}
		await verifySubmissionRecord(committed, this.config.artifactRoot);
		return { status: "committed", turn: committed };
	}

	async reconcileTurn(input: ReconcileTurnFrame): Promise<CommittedTurn> {
		const inspected = await this.inspectTurn({ ...input, type: "inspect_turn" });
		if (inspected.turn) return inspected.turn;
		const root = join(this.config.artifactRoot, "turns", input.turnAttemptId);
		const bytes = await readFile(join(root, "turn_prepared.json"));
		if (sha256(bytes) !== input.preparedSha256) throw new Error("reconciliation evidence digest differs");
		const prepared = JSON.parse(bytes.toString("utf8")) as PreparedTurn;
		const turn = prepared.turn;
		const saved = await optionalJson<SessionTurnInput>(
			join(this.profileRoot, "turns", input.turnAttemptId, "input.json"));
		if (!saved || !matchesInspectIdentity(turn, input)
			|| turn.roundIndex !== saved.roundIndex || turn.historyFromSeq !== saved.historyFromSeq
			|| turn.historyToSeq !== saved.historyToSeq || turn.historyDigest !== saved.historyDigest
			|| (turn.submissionStatus === "accepted" && turn.usage.unfinishedProviderCallIds.length)) {
			throw new Error("turn has no complete reconciliation evidence");
		}
		const bindingBytes = await readFile(join(this.profileRoot, "session-binding.json"));
		const submissionBytes = await readFile(join(this.profileRoot, "turns", input.turnAttemptId, "submission.json"));
		if (sha256(bindingBytes) !== prepared.bindingSha256
			|| sha256(submissionBytes) !== prepared.submissionSha256) {
			throw new Error("reconciliation snapshot differs");
		}
		const accepted = (JSON.parse(submissionBytes.toString("utf8")) as SavedSubmission).submission;
		if (accepted.submissionStatus !== turn.submissionStatus || accepted.submissionId !== turn.submissionId
			|| accepted.submissionDigest !== turn.submissionDigest) {
			throw new Error("reconciliation acceptance differs");
		}
		await verifySubmissionRecord(turn, this.config.artifactRoot);
		const manager = await openBoundSession(this.profileRoot, this.workspace, this.sessionDirectory);
		const binding = JSON.parse(bindingBytes.toString("utf8")) as SessionBinding;
		if (manager.getSessionId() !== turn.sessionId || binding.historyToSeq !== turn.historyToSeq) {
			throw new Error("reconciliation session cut differs");
		}
		const reconciled = { ...turn, settlementKind: "reconciled" as const };
		await atomicJson(join(root, "turn_committed.json"), reconciled);
		this.historyCursor = await this.recoverHistoryCursor();
		this.recoveryIssue = undefined;
		return reconciled;
	}

	async runTurn(input: SessionTurnInput, validate: SubmissionValidator): Promise<CommittedTurn> {
		if (this.recoveryIssue) throw new Error(`Pi session requires reconciliation: ${this.recoveryIssue}`);
		if (!this.session) await this.initialize();
		if (this.recoveryIssue || !this.session) throw new Error("profile session is not initialized");
		this.cancelReason = undefined;
		const turnRoot = join(this.profileRoot, "turns", input.turnAttemptId);
		const commitPath = join(this.config.artifactRoot, "turns", input.turnAttemptId, "turn_committed.json");
		const priorCommit = await optionalJson<CommittedTurn>(commitPath);
		if (priorCommit) {
			if (
				priorCommit.deliveryId !== input.deliveryId
				|| priorCommit.deliveryDigest !== input.deliveryDigest
				|| priorCommit.attemptInputDigest !== input.attemptInputDigest
				|| priorCommit.payloadDigest !== input.payloadDigest
				|| priorCommit.profileId !== input.profileId
				|| priorCommit.historyFromSeq !== input.historyFromSeq
				|| priorCommit.historyToSeq !== input.historyToSeq
				|| priorCommit.historyDigest !== input.historyDigest
			) {
				throw new Error(`committed turn digest mismatch: ${input.turnAttemptId}`);
			}
			await verifySubmissionRecord(priorCommit, this.config.artifactRoot);
			this.acceptCursor(input, true);
			this.historyCursor = input.historyToSeq;
			return { ...priorCommit, replayed: true };
		}
		this.acceptCursor(input, false);
		this.history.end();
		bindResearchContext(this.workspace);
		if (this.config.historyToolEnabled !== (input.historyView !== undefined)) {
			throw new Error("turn history view does not match worker tools");
		}
		if (input.historyView) {
			await this.history.begin(input.historyView, this.config.campaignId, this.config.scopeId);
			bindResearchContext(this.workspace, this.history.researchContext());
		}

		const inputPath = join(turnRoot, "input.json");
		const priorInput = await optionalJson<SessionTurnInput>(inputPath);
		if (priorInput && (priorInput.deliveryId !== input.deliveryId
			|| priorInput.deliveryDigest !== input.deliveryDigest
			|| priorInput.attemptInputDigest !== input.attemptInputDigest
			|| priorInput.payloadDigest !== input.payloadDigest)) {
			throw new Error(`partial turn digest mismatch: ${input.turnAttemptId}`);
		}
		if (priorInput) {
			throw new Error(`partial turn requires reconciliation: ${input.turnAttemptId}`);
		}
		await atomicJson(inputPath, input);

		const submissionPath = join(turnRoot, "submission.json");
		try {
			await this.toolBudget.begin(join(turnRoot, "tool-budget.json"));
			await this.submissions.begin(
				this.profile.profileId,
				input.turnAttemptId,
				turnRoot,
				(value) => atomicJson(submissionPath, {
					submission: value,
					toolUsage: this.toolBudget.snapshot(),
				} satisfies SavedSubmission),
				validate,
			);
			await this.proxy.beginTurn(
				this.profile.profileId,
				this.session.sessionManager.getSessionId(),
				input.turnAttemptId,
				turnRoot,
			);
		} catch (error) {
			this.recoveryIssue = `turn ${input.turnAttemptId} requires reconciliation`;
			this.history.end();
			bindResearchContext(this.workspace);
			const failures = [String(error)];
			try {
				this.toolBudget.end();
			} catch (cleanupError) {
				failures.push(`tool usage finalization failed: ${String(cleanupError)}`);
			}
			try {
				await this.stopWriters();
			} catch (cleanupError) {
				failures.push(`writer shutdown failed: ${String(cleanupError)}`);
			}
			throw new Error(failures.join("; "));
		}
		let submission: TerminalSubmission | undefined;
		let providerSummary: ProviderTurnSummary | undefined;
		let toolSummary: ToolUsageSnapshot | undefined;
		let endedWithoutSubmission = false;
		const failures: string[] = [];
		this.cancelable = true;
		try {
			const deadline = Date.now() + this.config.limits.wallTimeSeconds * 1000;
			let prompt = `${input.message}\n\n${this.toolBudget.budgetMessage(this.config.limits.wallTimeSeconds)}`;
			const attempts = this.config.contextMode === "plain" ? (this.config.submissionContract.maxValidationAttempts ?? 4) : 1;
			for (let attempt = 0; attempt < attempts; attempt++) {
				const remaining = Math.ceil((deadline - Date.now()) / 1000);
				if (remaining <= 0) throw new Error("session wall-time limit reached: text submission");
				await this.promptWithTimeout(prompt, { ...this.config.limits, wallTimeSeconds: remaining });
				if (this.config.contextMode !== "plain") break;
				const last = this.session.messages.at(-1);
				if (last?.role !== "assistant" || last.stopReason === "error") break;
				try {
					await this.submissions.submitText(last.content.filter((part) => part.type === "text").map((part) => part.text).join("\n"));
					break;
				} catch (error) {
					prompt = `Your result could not be admitted: ${String(error)}\nReturn the corrected JSON object only.`;
				}
			}
			submission = this.submissions.submission;
			if (!submission) {
				const lastMessage = this.session.messages.at(-1);
				if (lastMessage?.role === "assistant" && lastMessage.stopReason === "error") {
					throw new Error(`provider response failed: ${lastMessage.errorMessage ?? "unknown provider error"}`);
				}
				endedWithoutSubmission = true;
				throw new Error(
					`session ${this.profile.profileId} ended without ${this.config.submissionContract.toolName}`,
				);
			}
		} catch (error) {
			failures.push(String(error));
		} finally {
			this.cancelable = false;
			this.history.end();
			bindResearchContext(this.workspace);
			try {
				providerSummary = await this.proxy.endTurn(this.profile.profileId);
			} catch (error) {
				failures.push(`provider trace finalization failed: ${String(error)}`);
			}
			try {
				toolSummary = this.toolBudget.end();
			} catch (error) {
				failures.push(`tool usage finalization failed: ${String(error)}`);
			}
		}
		const turnUsage = providerSummary && toolSummary ? [{
			profileId: input.profileId,
			turnAttemptId: input.turnAttemptId,
			usage: {
				providerCalls: providerSummary.providerCalls,
				unsettledProviderCallIds: providerSummary.unsettledProviderCallIds,
				unfinishedProviderCallIds: providerSummary.unfinishedProviderCallIds,
				toolCalls: toolSummary.toolCalls,
				artifactBytes: providerSummary.artifactBytes,
			},
		}] : undefined;
		if (this.cancelReason) failures.push(`turn cancellation requested: ${this.cancelReason}`);
		if (providerSummary?.unfinishedProviderCallIds.length) {
			failures.push(`provider calls remain unfinished: ${providerSummary.unfinishedProviderCallIds.join(", ")}`);
		}
		if (!submission && providerSummary && toolSummary && !this.cancelReason
			&& providerSummary.unfinishedProviderCallIds.length === 0
			&& (endedWithoutSubmission
				|| failures.some((message) => message.includes("session wall-time limit reached:")))) {
			submission = interruptedSubmission(input.turnAttemptId, failures.join("; "));
			await atomicJson(submissionPath, { submission, toolUsage: toolSummary } satisfies SavedSubmission);
			failures.length = 0;
		}
		if (failures.length || !turnUsage) {
			this.recoveryIssue = `turn ${input.turnAttemptId} requires reconciliation`;
			try {
				await this.stopWriters();
			} catch (error) {
				failures.push(`writer shutdown failed: ${String(error)}`);
			}
			const message = failures.join("; ") || "turn accounting is incomplete";
			if (!turnUsage) throw new Error(message);
			throw new TurnExecutionError(message, turnUsage);
		}
		if (!submission) throw new Error("turn ended without a submission");
		if (!providerSummary || !toolSummary) throw new Error("turn accounting is incomplete");
		try {
			return await this.commit(input, submission, providerSummary, toolSummary);
		} catch (error) {
			this.recoveryIssue = `turn ${input.turnAttemptId} requires reconciliation`;
			let message = `turn receipt finalization failed: ${String(error)}`;
			try {
				await this.stopWriters();
			} catch (cleanupError) {
				message += `; writer shutdown failed: ${String(cleanupError)}`;
			}
			throw new TurnExecutionError(message, turnUsage);
		}
	}

	manifestEntry(): Record<string, unknown> {
		if (!this.session) throw new Error("profile session is not initialized");
		const sessionFile = this.session.sessionManager.getSessionFile();
		return {
			profileId: this.profile.profileId,
			agentsSha256: this.agentsSha256,
			skills: this.skillDirSha256.map((value, index) => ({ directoryIndex: index, sha256: value })),
			sessionId: this.session.sessionManager.getSessionId(),
			session: sessionFile ? relative(this.config.artifactRoot, sessionFile) : undefined,
			workspace: relative(this.config.artifactRoot, this.workspace),
			environmentSnapshot: relative(
				this.config.artifactRoot,
				join(this.profileRoot, "environment_snapshot.json"),
			),
		};
	}

	async close(): Promise<void> {
		this.cancelReason ??= "worker control channel closed";
		this.history.end();
		bindResearchContext(this.workspace);
		try {
			if (this.session) {
				this.session.abortCompaction();
				await this.session.abort();
				this.session.dispose();
				this.session = undefined;
			}
		} finally {
			try {
				const snapshot = await this.gondolin.environmentSnapshot();
				await atomicJson(join(this.profileRoot, "environment_snapshot.json"), snapshot ?? {
					status: "guest_not_started",
				});
			} catch (error) {
				await atomicJson(join(this.profileRoot, "environment_snapshot.json"), {
					error: (error as Error).message,
				});
			} finally {
				try {
					await this.gondolin.close();
				} finally {

				}
			}
		}
	}

	private async promptWithTimeout(message: string, limits: HarnessLimits): Promise<void> {
		if (!this.session) throw new Error("profile session is not initialized");
		const session = this.session;
		const options = { expandPromptTemplates: false, source: "rpc" as const };
		let expired = false;
		const run = (async () => {
			await session.prompt(message, options);
			await session.waitForIdle();
		})();
		let timer: NodeJS.Timeout | undefined;
		const timeout = new Promise<never>((_resolve, reject) => {
			timer = setTimeout(() => {
				expired = true;
				reject(new Error(`session wall-time limit reached: ${limits.wallTimeSeconds}s`));
			}, limits.wallTimeSeconds * 1000);
		});
		try {
			await Promise.race([run, timeout]);
		} catch (error) {
			if (expired) {
				session.abortCompaction();
				await session.abort();
				await run.catch(() => undefined);
				if (this.submissions.submission?.submissionStatus === "accepted") return;
			}
			throw error;
		} finally {
			if (timer) clearTimeout(timer);
		}
	}

	private async commit(
		input: SessionTurnInput,
		submission: TerminalSubmission,
		provider: ProviderTurnSummary,
		toolUsage: ToolUsageSnapshot,
		replayed = false,
	): Promise<CommittedTurn> {
		if (!this.session) throw new Error("profile session is not initialized");
		await verifySubmissionRecord(submission, this.config.artifactRoot);
		await this.stopWriters();
		const sessionFile = this.session.sessionManager.getSessionFile();
		const commit: CommittedTurn = {
			profileId: this.profile.profileId,
			sessionId: this.session.sessionManager.getSessionId(),
			deliveryId: input.deliveryId,
			turnAttemptId: input.turnAttemptId,
			roundIndex: input.roundIndex,
			historyFromSeq: input.historyFromSeq,
			historyToSeq: input.historyToSeq,
			historyDigest: input.historyDigest,
			deliveryDigest: input.deliveryDigest,
			attemptInputDigest: input.attemptInputDigest,
			payloadDigest: input.payloadDigest,
			replayed,
			settlementKind: "native",
			...submission,
			usage: {
				providerCalls: provider.providerCalls,
				unsettledProviderCallIds: provider.unsettledProviderCallIds,
				unfinishedProviderCallIds: provider.unfinishedProviderCallIds,
				toolCalls: toolUsage.toolCalls,
				artifactBytes: provider.artifactBytes,
			},
			toolBudget: toolUsage.toolBudget,
			artifacts: {
				turn: relative(this.config.artifactRoot, join(this.profileRoot, "turns", input.turnAttemptId)),
				session: sessionFile ? relative(this.config.artifactRoot, sessionFile) : undefined,
			},
		};
		await sealBoundSession(this.profileRoot, this.workspace, this.sessionDirectory,
			this.session.sessionManager, input.historyToSeq);
		// This record exists only after idle, writer shutdown and the common snapshot.
		await atomicJson(join(this.config.artifactRoot, "turns", input.turnAttemptId, "turn_prepared.json"), {
			turn: commit,
			bindingSha256: sha256(await readFile(join(this.profileRoot, "session-binding.json"))),
			submissionSha256: sha256(await readFile(join(this.profileRoot, "turns", input.turnAttemptId, "submission.json"))),
		} satisfies PreparedTurn);
		await atomicJson(join(this.config.artifactRoot, "turns", input.turnAttemptId, "turn_committed.json"), commit);
		this.historyCursor = input.historyToSeq;
		this.retryableDelivery = submission.submissionStatus === "rejected" ? input : undefined;
		return commit;
	}

	private async stopWriters(): Promise<void> {
        await this.gondolin.quiesce();
    }

	private acceptCursor(input: SessionTurnInput, replay: boolean): void {
		if (input.historyFromSeq === this.historyCursor) return;
		if (replay && input.historyToSeq === this.historyCursor) return;
		if (input.historyToSeq === this.historyCursor
			&& this.retryableDelivery?.deliveryId === input.deliveryId
			&& this.retryableDelivery.deliveryDigest === input.deliveryDigest
			&& this.retryableDelivery.historyFromSeq === input.historyFromSeq
			&& this.retryableDelivery.historyToSeq === input.historyToSeq) return;
		throw new Error(
			`history cursor mismatch for ${this.profile.profileId}: expected ${this.historyCursor}, received ${input.historyFromSeq}`,
		);
	}

	private async recoverHistoryCursor(): Promise<number> {
		const savedTurnRoot = join(this.profileRoot, "turns");
		let savedNames: string[] = [];
		try {
			savedNames = await readdir(savedTurnRoot);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
		}
		const savedAttemptIds = new Set<string>();
		for (const name of savedNames) {
			const saved = await optionalJson<SessionTurnInput>(join(savedTurnRoot, name, "input.json"));
			if (!saved) continue;
			if (saved.profileId !== this.profile.profileId || saved.turnAttemptId !== name) {
				throw new Error(`saved turn identity differs: ${name}`);
			}
			savedAttemptIds.add(name);
			const committed = await optionalJson<CommittedTurn>(
				join(this.config.artifactRoot, "turns", name, "turn_committed.json"));
			if (!committed || !matchesInspectIdentity(committed, saved)
				|| committed.roundIndex !== saved.roundIndex
				|| committed.historyFromSeq !== saved.historyFromSeq
				|| committed.historyToSeq !== saved.historyToSeq
				|| committed.historyDigest !== saved.historyDigest) {
				throw new Error(`partial turn requires reconciliation: ${name}`);
			}
		}
		const binding = await optionalJson<SessionBinding>(join(this.profileRoot, "session-binding.json"));
		if (!binding) throw new Error("Pi session binding is missing");
		this.retryableDelivery = undefined;
		const turnRoot = join(this.config.artifactRoot, "turns");
		let names: string[];
		try {
			names = await readdir(turnRoot);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") return binding.historyToSeq;
			throw error;
		}
		const commits = (
			await Promise.all(names.map((name) => optionalJson<CommittedTurn>(join(turnRoot, name, "turn_committed.json"))))
		)
			.filter((value): value is CommittedTurn => value?.profileId === this.profile.profileId)
			.sort((left, right) => left.roundIndex - right.roundIndex);
		const deliveries = new Map<string, CommittedTurn[]>();
		for (const commit of commits) {
			if (!savedAttemptIds.has(commit.turnAttemptId)) {
				throw new Error(`committed turn has no saved input: ${commit.turnAttemptId}`);
			}
			await verifySubmissionRecord(commit, this.config.artifactRoot);
			const group = deliveries.get(commit.deliveryId) ?? [];
			group.push(commit);
			deliveries.set(commit.deliveryId, group);
		}
		let cursor = binding.historyBaseSeq;
		for (const group of deliveries.values()) {
			const first = group[0]!;
			if (group.some((item) => item.roundIndex !== first.roundIndex
				|| item.historyFromSeq !== first.historyFromSeq
				|| item.historyToSeq !== first.historyToSeq
				|| item.deliveryDigest !== first.deliveryDigest)
				|| group.filter((item) => item.submissionStatus === "accepted").length > 1
				|| first.historyFromSeq !== cursor || first.historyToSeq < cursor) {
				throw new Error(`invalid committed history chain for profile ${this.profile.profileId}`);
			}
			cursor = first.historyToSeq;
			this.retryableDelivery = group.every((item) => item.submissionStatus === "rejected")
				? first : undefined;
		}
		if (cursor !== binding.historyToSeq) throw new Error("Pi history cursor differs from sealed binding");
		return cursor;
	}
}

export class PiWorkerSession {
	private session: PersistentProfileSession | undefined;
	private activeTurn: SessionTurnInput | undefined;
	private readonly proxy: ProviderProxy;

	constructor(
		private readonly config: InitializeFrame,
		apiKey: string,
	) {
		this.proxy = new ProviderProxy(config.baseUrl, apiKey, config.campaignId, config.providerRequestBody);
	}

	async initialize(): Promise<void> {
		const profileSha256 = canonicalSha256({
			agentsSha256: this.config.profile.agentsSha256,
			profileId: this.config.profile.profileId,
			skillDirSha256: this.config.profile.skillDirSha256,
		});
		if (profileSha256 !== this.config.profileSha256) {
			throw new Error("profile digest mismatch");
		}
		await mkdir(this.config.artifactRoot, { recursive: true });
		const guestRuntime = await resolveGuestRuntime(this.config.taskId, this.config.guestRuntime);
		const packages = await runtimePackages();
		// Authority epochs can rotate when the same sealed worker is resumed.
		const {
			requestId: _requestId, artifactRoot: _artifactRoot,
			ownerEpoch: _ownerEpoch, runtimeEpoch: _runtimeEpoch, ...configuration
		} = this.config;
		const { assetDir: _assetDir, ...guestIdentity } = guestRuntime;
		const initializationSha256 = await pinInitialization(this.config.artifactRoot, {
			configuration, guestRuntime: guestIdentity, packages,
		});
		await this.proxy.start();
		const session = new PersistentProfileSession(
			this.config.profile, this.config, this.proxy, guestRuntime,
		);
		this.session = session;
		await session.initialize();
		if (session.executionState === "reconcile_only") return;
		await atomicJson(join(this.config.artifactRoot, "manifest.json"), {
			initializationSha256,
			schema: this.config.schema,
			campaignId: this.config.campaignId,
			taskId: this.config.taskId,
			caseId: this.config.caseId,
			seed: this.config.seed,
			backend: "pi",
			baseUrl: this.config.baseUrl,
			model: this.config.model,
			wireApi: this.config.wireApi,
			thinking: this.config.thinking,
			contextMode: this.config.contextMode ?? "task",
			historyToolEnabled: this.config.historyToolEnabled,
			...(this.config.providerRequestBody ? { providerRequestBody: this.config.providerRequestBody } : {}),
			contextWindow: MODEL_CONTEXT_WINDOW,
			compaction: COMPACTION_SETTINGS,
			submissionContractSha256: this.config.submissionContractSha256,
			submissionContract: {
				contractId: this.config.submissionContract.contractId,
				toolName: this.config.submissionContract.toolName,
				artifactRules: this.config.submissionContract.artifactRules,
				maxValidationAttempts: this.config.submissionContract.maxValidationAttempts,
			},
			guestRuntime: {
				imageRef: guestRuntime.imageRef,
				recipeSha256: guestRuntime.recipeSha256,
				buildId: guestRuntime.buildId,
				manifestSha256: guestRuntime.manifestSha256,
				architecture: guestRuntime.architecture,
				rootfsSize: guestRuntime.rootfsSize,
				installPolicy: guestRuntime.installPolicy,
			},
			profileSha256,
			networkPolicySha256: canonicalSha256(this.config.networkPolicy),
			networkPolicy: this.config.networkPolicy,
			limits: this.config.limits,
			tools: sessionTools(
				this.config.historyToolEnabled,
				this.config.toolExtensions.flatMap((extension) => extension.toolNames),
				this.config.contextMode === "plain" ? undefined : this.config.submissionContract.toolName,
			),
			toolExtensions: this.config.toolExtensions,
			packages,
			profile: session.manifestEntry(),
		});
	}

	get executionState(): "ready" | "reconcile_only" {
		if (!this.session) throw new Error("worker session is not initialized");
		return this.session.executionState;
	}

	async runTurn(input: SessionTurnInput, validate: SubmissionValidator): Promise<CommittedTurn> {
		if (!this.session) throw new Error("worker session is not initialized");
		if (input.profileId !== this.config.profile.profileId) throw new Error("turn profile differs from worker");
		if (this.activeTurn) throw new ProtocolError("invalid_state", "worker already has an active turn");
		this.activeTurn = input;
		try {
			return await this.session.runTurn(input, validate);
		} finally {
			this.activeTurn = undefined;
		}
	}

	cancelTurn(input: CancelTurnFrame): void {
		if (!this.session || !this.activeTurn
			|| input.profileId !== this.activeTurn.profileId
			|| input.turnAttemptId !== this.activeTurn.turnAttemptId) {
			throw new ProtocolError("invalid_state", "cancel does not match the active turn");
		}
		this.session.requestCancel(input.reason);
	}

	async inspectTurn(input: InspectTurnFrame): Promise<{ status: "unstarted" | "unknown" | "unsettled" | "committed"; turn: CommittedTurn | null }> {
		if (!this.session) throw new Error("worker session is not initialized");
		if (input.profileId !== this.config.profile.profileId) throw new Error("inspect profile differs from worker");
		return this.session.inspectTurn(input);
	}

	async reconcileTurn(input: ReconcileTurnFrame): Promise<CommittedTurn> {
		if (!this.session || this.activeTurn) throw new Error("reconciliation requires an idle worker");
		return this.session.reconcileTurn(input);
	}

	async close(): Promise<void> {
		const proxyClose = this.proxy.close();
		try {
			await this.session?.close();
		} finally {
			this.session = undefined;
			await proxyClose;
		}
	}
}
