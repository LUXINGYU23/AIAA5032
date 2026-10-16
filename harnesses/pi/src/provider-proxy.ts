import { request as httpRequest, type IncomingHttpHeaders, type IncomingMessage, type ServerResponse } from "node:http";
import { request as httpsRequest } from "node:https";
import { createServer, type Server } from "node:http";
import { createHash } from "node:crypto";
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import { Redactor, TraceWriter, safeHeaders, sha256 } from "./trace.js";

interface ActiveTurn {
	profileId: string;
	sessionId: string;
	turnAttemptId: string;
	turnRoot: string;
	requestCount: number;
	unsettled: Set<string>;
	unfinished: Set<string>;
	trace: TraceWriter;
}

export interface ProviderTurnSummary {
	providerCalls: number;
	artifactBytes: number;
	unsettledProviderCallIds: string[];
	unfinishedProviderCallIds: string[];
}

function joinTargetUrl(baseUrl: URL, suffix: string, search: string): URL {
	const target = new URL(baseUrl);
	const basePath = target.pathname.replace(/\/+$/, "");
	const suffixPath = suffix.startsWith("/") ? suffix : `/${suffix}`;
	target.pathname = `${basePath}${suffixPath}` || "/";
	target.search = search;
	target.hash = "";
	return target;
}

function responseHeaders(headers: IncomingHttpHeaders): Record<string, string | string[]> {
	const result: Record<string, string | string[]> = {};
	for (const [name, value] of Object.entries(headers)) {
		if (value !== undefined) result[name] = value;
	}
	return result;
}

function hasTokenUsage(value: unknown): value is Record<string, unknown> {
	if (!value || typeof value !== "object" || Array.isArray(value)) return false;
	const { input_tokens, output_tokens } = value as Record<string, unknown>;
	return typeof input_tokens === "number" && Number.isSafeInteger(input_tokens) && input_tokens >= 0
		&& typeof output_tokens === "number" && Number.isSafeInteger(output_tokens) && output_tokens >= 0;
}

export class ProviderProxy {
	private readonly targetBaseUrl: URL;
	private readonly redactor: Redactor;
	private readonly activeTurns = new Map<string, ActiveTurn>();
	private server: Server | undefined;
	private port: number | undefined;

	constructor(baseUrl: string, private readonly apiKey: string, private readonly campaignId: string,
		private readonly requestBody: Record<string, unknown> = {}) {
		const reserved = ["model", "input", "messages", "stream", "tools", "tool_choice", "instructions"];
		if (reserved.some((key) => key in requestBody)) throw new Error("provider options cannot override protocol fields");
		this.targetBaseUrl = new URL(baseUrl);
		if (this.targetBaseUrl.protocol !== "http:" && this.targetBaseUrl.protocol !== "https:") {
			throw new Error("provider base URL must use HTTP(S)");
		}
		if (this.targetBaseUrl.username || this.targetBaseUrl.password || this.targetBaseUrl.search || this.targetBaseUrl.hash) {
			throw new Error("provider base URL must not contain credentials, query parameters, or a fragment");
		}
		this.redactor = new Redactor([apiKey]);
	}

	async start(): Promise<void> {
		if (this.server) return;
		this.server = createServer((request, response) => {
			void this.forward(request, response);
		});
		await new Promise<void>((resolve, reject) => {
			this.server?.once("error", reject);
			this.server?.listen(0, "127.0.0.1", () => resolve());
		});
		const address = this.server.address();
		if (!address || typeof address === "string") throw new Error("provider proxy did not bind a TCP port");
		this.port = address.port;
	}

	baseUrl(profileId: string): string {
		if (!this.port) throw new Error("provider proxy is not started");
		return `http://127.0.0.1:${this.port}/${encodeURIComponent(profileId)}`;
	}

	async beginTurn(
		profileId: string,
		sessionId: string,
		turnAttemptId: string,
		turnRoot: string,
	): Promise<void> {
		if (this.activeTurns.has(profileId)) throw new Error(`profile already has an active turn: ${profileId}`);
		if (await hasProviderTrace(turnRoot)) {
			throw new Error(`provider trace requires reconciliation: ${turnAttemptId}`);
		}
		this.activeTurns.set(profileId, {
			profileId,
			sessionId,
			turnAttemptId,
			turnRoot,
			requestCount: 0,
			unsettled: new Set(),
			unfinished: new Set(),
			trace: new TraceWriter(turnRoot, this.redactor),
		});
	}

	async endTurn(profileId: string): Promise<ProviderTurnSummary> {
		const active = this.activeTurns.get(profileId);
		if (!active) return { providerCalls: 0, artifactBytes: 0,
			unsettledProviderCallIds: [], unfinishedProviderCallIds: [] };
		this.activeTurns.delete(profileId);
		await active.trace.flush();
		return { providerCalls: active.requestCount, artifactBytes: active.trace.bytes,
			unsettledProviderCallIds: [...active.unsettled].sort(),
			unfinishedProviderCallIds: [...active.unfinished].sort() };
	}

	async close(): Promise<void> {
		if (!this.server) return;
		const server = this.server;
		this.server = undefined;
		this.port = undefined;
		const closed = new Promise<void>((resolve, reject) => {
			server.close((error) => (error ? reject(error) : resolve()));
		});
		server.closeAllConnections();
		await closed;
	}

	private async readRequest(request: IncomingMessage): Promise<Buffer> {
		const chunks: Buffer[] = [];
		for await (const chunk of request) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
		return Buffer.concat(chunks);
	}

	private async reject(response: ServerResponse, status: number, message: string): Promise<void> {
		response.writeHead(status, { "content-type": "application/json" });
		response.end(JSON.stringify({ error: { message, type: "research_harness_transport_error" } }));
	}

	private async forward(request: IncomingMessage, response: ServerResponse): Promise<void> {
		try {
			const incoming = new URL(request.url ?? "/", "http://127.0.0.1");
			const segments = incoming.pathname.split("/").filter(Boolean);
			const encodedProfile = segments.shift();
			if (!encodedProfile) return await this.reject(response, 404, "missing profile route");
			const profileId = decodeURIComponent(encodedProfile);
			const active = this.activeTurns.get(profileId);
			if (!active) return await this.reject(response, 409, "profile has no active turn");
			const requestLimit = Number(process.env.RESEARCH_PROVIDER_MAX_REQUESTS ?? "100");
			if (active.requestCount >= requestLimit) return await this.reject(response, 429, "turn request budget exhausted");
			active.requestCount += 1;
			const requestId = `${active.turnAttemptId}-provider-${active.requestCount}`;
			active.unsettled.add(requestId);
			active.unfinished.add(requestId);
			await active.trace.append("provider_index.jsonl", {
				type: "provider_call_started", campaignId: this.campaignId,
				profileId: active.profileId, sessionId: active.sessionId,
				turnAttemptId: active.turnAttemptId, requestId,
			});
			let body = await this.readRequest(request);
			if (request.method === "POST" && segments.join("/") === "responses") {
				const payload = JSON.parse(body.toString("utf8"));
				if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new Error("provider request must be an object");
				const isSummary = payload.tools === undefined && typeof payload.max_output_tokens === "number";
				// Pi's model default is metadata; keep explicit smaller limits for compaction calls.
				if (payload.max_output_tokens === 32768) delete payload.max_output_tokens;
				const upstream = { ...payload, ...this.requestBody };
				const reasoning = upstream.reasoning as { effort?: string } | undefined;
				if (isSummary && reasoning?.effort === "max") {
					// Pi summaries have small output budgets; max reasoning can exhaust them before any summary text.
					upstream.reasoning = { ...reasoning, effort: "low" };
				}
				body = Buffer.from(JSON.stringify(upstream));
			}
			const capturedRequest = this.redactor.buffer(body);
			const target = joinTargetUrl(this.targetBaseUrl, segments.join("/"), incoming.search);
			await active.trace.writeRaw(join("provider", `${requestId}.request.bin`), capturedRequest);

			const headers: Record<string, string | string[]> = {};
			for (const [name, value] of Object.entries(request.headers)) {
				if (value !== undefined && name.toLowerCase() !== "host" && name.toLowerCase() !== "authorization") {
					headers[name] = value;
				}
			}
			headers.authorization = `Bearer ${this.apiKey}`;
			headers.host = target.host;
			headers["accept-encoding"] = "identity";
			delete headers["transfer-encoding"];
			headers["content-length"] = String(body.length);

			const requester = target.protocol === "https:" ? httpsRequest : httpRequest;
			const upstream = requester(
				target,
				{ method: request.method ?? "POST", headers },
				(upstreamResponse) => {
					response.writeHead(upstreamResponse.statusCode ?? 502, upstreamResponse.headers);
					let chunkIndex = 0;
					let responseBytes = 0;
					const responseHash = createHash("sha256");
					const responseRedactor = this.redactor.stream();
					const decoder = new TextDecoder();
					let pendingLine = "";
					let terminal: { id: string; usage?: Record<string, unknown> } | undefined;
					const inspectSse = (value: string): void => {
						pendingLine += value;
						let newline = pendingLine.indexOf("\n");
						while (newline >= 0) {
							const line = pendingLine.slice(0, newline).trimEnd();
							pendingLine = pendingLine.slice(newline + 1);
							if (line.startsWith("data:")) {
								try {
									const event = JSON.parse(line.slice(5).trimStart()) as { type?: string; response?: { id?: unknown; usage?: unknown } };
									if ((event.type === "response.completed" || event.type === "response.incomplete")
										&& typeof event.response?.id === "string") {
										terminal = { id: event.response.id,
											...(hasTokenUsage(event.response.usage) ? { usage: event.response.usage } : {}) };
									}
								} catch {}
							}
							newline = pendingLine.indexOf("\n");
						}
						if (pendingLine.length > 1024 * 1024) pendingLine = "";
					};
					upstreamResponse.on("data", (value: Buffer | string) => {
						const chunk = Buffer.isBuffer(value) ? value : Buffer.from(value);
						inspectSse(decoder.decode(chunk, { stream: true }));
						const captured = responseRedactor.update(chunk);
						chunkIndex += 1;
						responseBytes += captured.length;
						responseHash.update(captured);
						try {
							if (captured.length) {
								void active.trace.writeRaw(join("provider", `${requestId}.response.bin`), captured);
							}
							response.write(chunk);
						} catch (error) {
							upstreamResponse.destroy(error as Error);
						}
					});
					upstreamResponse.on("end", () => {
						inspectSse(decoder.decode());
						const settled = terminal && upstreamResponse.statusCode !== undefined
							&& upstreamResponse.statusCode >= 200 && upstreamResponse.statusCode < 300;
						const tail = responseRedactor.end();
						if (tail.length) {
							responseBytes += tail.length;
							responseHash.update(tail);
							void active.trace.writeRaw(join("provider", `${requestId}.response.bin`), tail);
						}
						void active.trace.append("provider_index.jsonl", {
							type: "provider_exchange",
							campaignId: this.campaignId,
							profileId: active.profileId,
							sessionId: active.sessionId,
							requestId,
							turnAttemptId: active.turnAttemptId,
							request: {
								method: request.method ?? "POST",
								url: target.toString(),
								headers: safeHeaders(request.headers),
								bytes: body.length,
								sha256: sha256(capturedRequest),
								artifact: `provider/${requestId}.request.bin`,
							},
							response: {
								status: upstreamResponse.statusCode,
								headers: safeHeaders(responseHeaders(upstreamResponse.headers)),
								chunks: chunkIndex,
								bytes: responseBytes,
								sha256: responseHash.digest("hex"),
								artifact: `provider/${requestId}.response.bin`,
							},
							settlement: settled && terminal
								? (terminal.usage
									? { status: "complete", responseId: terminal.id, usage: terminal.usage }
									: { status: "usage_unknown", responseId: terminal.id })
								: { status: "unsettled" },
						}).then(() => {
							if (settled) active.unfinished.delete(requestId);
							if (settled && terminal?.usage) active.unsettled.delete(requestId);
							response.end();
						}).catch((error: unknown) => response.destroy(error as Error));
					});
					upstreamResponse.on("error", (error) => response.destroy(error));
				},
			);
			response.on("close", () => {
				if (!response.writableEnded) upstream.destroy();
			});
			upstream.on("error", async (error) => {
				await active.trace.append("provider_index.jsonl", {
					type: "provider_transport_error",
					campaignId: this.campaignId,
					profileId: active.profileId,
					sessionId: active.sessionId,
					requestId,
					turnAttemptId: active.turnAttemptId,
					message: this.redactor.text(error.message),
				});
				if (!response.headersSent) await this.reject(response, 502, "provider transport failed");
				else response.destroy(error);
			});
			upstream.end(body);
		} catch (error) {
			if (!response.headersSent) await this.reject(response, 500, this.redactor.text((error as Error).message));
			else response.destroy(error as Error);
		}
	}
}

async function hasProviderTrace(turnRoot: string): Promise<boolean> {
	try {
		const names = await readdir(turnRoot);
		return names.includes("provider") || names.includes("provider_index.jsonl");
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
		throw error;
	}
}
