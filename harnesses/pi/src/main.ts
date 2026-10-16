import { createInterface } from "node:readline";
import { PiWorkerSession } from "./session.js";
import {
	ProtocolError,
	TurnExecutionError,
	HARNESS_SCHEMA,
	parseFrame,
	type InputFrame,
	type SubmissionValidationDecision,
	type SubmissionValidationRequest,
	type SubmissionValidationResultFrame,
} from "./protocol.js";
import { parseStrictJson } from "./strict-json.js";
import { Redactor } from "./trace.js";

let apiKey: string | undefined;
type ControlFrame = Pick<InputFrame, "requestId" | "campaignId" | "scopeId" | "workerId" | "ownerEpoch" | "runtimeEpoch">;
let boundIdentity: Omit<ControlFrame, "requestId"> | undefined;
let pool: PiWorkerSession | undefined;
let redactor = new Redactor([]);
let closing = false;

type CommandFrame = Exclude<InputFrame, SubmissionValidationResultFrame>;

class SubmissionValidationBroker {
	private readonly pending = new Map<string, {
		requestId: string;
		submissionDigest: string;
		resolve: (decision: SubmissionValidationDecision) => void;
		reject: (error: Error) => void;
	}>();
	private nextId = 0;

	request(
		frame: ControlFrame,
		request: SubmissionValidationRequest,
	): Promise<SubmissionValidationDecision> {
		this.nextId += 1;
		const validationId = `${frame.requestId}-validation-${this.nextId.toString().padStart(6, "0")}`;
		const result = new Promise<SubmissionValidationDecision>((resolve, reject) => {
			this.pending.set(validationId, {
				requestId: frame.requestId,
				submissionDigest: request.submissionDigest,
				resolve,
				reject,
			});
		});
		respondTo(frame, "submission_validation_requested", { validationId, ...request });
		return result;
	}

	resolve(frame: SubmissionValidationResultFrame): void {
		const pending = this.pending.get(frame.validationId);
		if (
			!pending
			|| pending.requestId !== frame.requestId
			|| pending.submissionDigest !== frame.submissionDigest
		) {
			throw new ProtocolError("invalid_state", `unknown submission validation: ${frame.validationId}`);
		}
		this.pending.delete(frame.validationId);
		pending.resolve({ decision: frame.decision, errors: frame.errors });
	}

	rejectAll(error: Error): void {
		for (const pending of this.pending.values()) pending.reject(error);
		this.pending.clear();
	}
}

const validations = new SubmissionValidationBroker();

function respond(value: unknown): void {
	process.stdout.write(`${JSON.stringify(redactor.value(value))}\n`);
}

function respondTo(
	frame: ControlFrame,
	type: string,
	fields: Record<string, unknown> = {},
): void {
	respond({
		type,
		requestId: frame.requestId,
		schema: HARNESS_SCHEMA,
		campaignId: frame.campaignId,
		scopeId: frame.scopeId,
		workerId: frame.workerId,
		ownerEpoch: frame.ownerEpoch,
		runtimeEpoch: frame.runtimeEpoch,
		...fields,
	});
}

function errorCode(error: unknown): string {
	return error instanceof ProtocolError ? error.code : "sidecar_error";
}

async function close(): Promise<void> {
	if (closing) return;
	closing = true;
	validations.rejectAll(new Error("harness sidecar is closing"));
	const activePool = pool;
	pool = undefined;
	try {
		await activePool?.close();
	} finally {
		apiKey = undefined;
		boundIdentity = undefined;
		redactor = new Redactor([]);
	}
}

process.on("SIGTERM", () => {
	void close().finally(() => process.exit(143));
});
process.on("SIGINT", () => {
	void close().finally(() => process.exit(130));
});

respond({ type: "ready", schema: HARNESS_SCHEMA });

async function handle(frame: CommandFrame): Promise<boolean> {
	if (frame.type === "bootstrap_secret") {
		if (apiKey || pool) throw new ProtocolError("invalid_state", "bootstrap_secret is accepted exactly once before initialize");
		apiKey = frame.apiKey;
		boundIdentity = {
			campaignId: frame.campaignId, scopeId: frame.scopeId, workerId: frame.workerId,
			ownerEpoch: frame.ownerEpoch, runtimeEpoch: frame.runtimeEpoch,
		};
		redactor = new Redactor([apiKey]);
		respondTo(frame, "secret_bootstrapped");
		return true;
	}
	if (frame.type === "initialize") {
		if (!apiKey) throw new ProtocolError("invalid_state", "bootstrap_secret must precede initialize");
		if (pool) throw new ProtocolError("invalid_state", "sidecar is already initialized");
		pool = new PiWorkerSession(frame, apiKey);
		try {
			await pool.initialize();
		} catch (error) {
			await pool.close();
			pool = undefined;
			throw error;
		}
		apiKey = undefined;
		respondTo(frame, "initialized", {
			profileId: frame.profile.profileId,
			manifest: "manifest.json",
			executionState: pool.executionState,
		});
		return true;
	}
	if (frame.type === "run_turn") {
		if (!pool) throw new ProtocolError("invalid_state", "sidecar is not initialized");
		const turn = await pool.runTurn(
			frame.turn,
			(request) => validations.request(frame, request),
		);
		respondTo(frame, "turn_committed", { turn });
		return true;
	}

	if (frame.type === "reconcile_turn") {
		if (!pool) throw new ProtocolError("invalid_state", "sidecar is not initialized");
		const turn = await pool.reconcileTurn(frame);
		respondTo(frame, "turn_reconciled", { turn, executionState: pool.executionState });
		return true;
	}
	if (frame.type === "close") {
		await close();
		respondTo(frame, "closed");
		return false;
	}
	return true;
}

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity, terminal: false });
let activeCommand: Promise<void> | undefined;
for await (const line of lines) {
	if (!line.trim()) continue;
	let requestId: string | undefined;
	let requestCampaignId: string | undefined;
	let frame: InputFrame | undefined;
	try {
		const parsed = parseStrictJson(line) as { requestId?: unknown; campaignId?: unknown };
		if (typeof parsed.requestId === "string") requestId = parsed.requestId;
		if (typeof parsed.campaignId === "string") {
			requestCampaignId = parsed.campaignId;
		}
	} catch {
		// parseFrame returns the authoritative protocol error below.
	}
	try {
		frame = parseFrame(line);
	} catch (error) {
		respond({
			type: "error",
			requestId,
			schema: HARNESS_SCHEMA,
			...boundIdentity,
			campaignId: requestCampaignId ?? boundIdentity?.campaignId,
			error: { code: errorCode(error), message: redactor.text((error as Error).message) },
		});
		continue;
	}
	if (frame.type !== "bootstrap_secret" && (!boundIdentity
		|| frame.campaignId !== boundIdentity.campaignId
		|| frame.scopeId !== boundIdentity.scopeId
		|| frame.workerId !== boundIdentity.workerId
		|| frame.ownerEpoch !== boundIdentity.ownerEpoch
		|| frame.runtimeEpoch !== boundIdentity.runtimeEpoch)) {
		respondTo(frame, "error", {
			error: { code: "invalid_state", message: "control identity or epoch differs from bootstrap" },
		});
		continue;
	}
	if (frame.type === "submission_validation_result") {
		try {
			validations.resolve(frame);
		} catch (error) {
			respondTo(frame, "error", {
				error: { code: errorCode(error), message: redactor.text((error as Error).message) },
			});
		}
		continue;
	}
	if (frame.type === "inspect_turn") {
		if (!pool) {
			respondTo(frame, "error", { error: { code: "invalid_state", message: "sidecar is not initialized" } });
		} else {
			void pool.inspectTurn(frame).then((result) => {
				respondTo(frame, "turn_inspected", { ...result,
					profileId: frame.profileId, deliveryId: frame.deliveryId, turnAttemptId: frame.turnAttemptId });
			}).catch((error) => {
				respondTo(frame, "error", {
					error: { code: errorCode(error), message: redactor.text((error as Error).message) },
				});
			});
		}
		continue;
	}
	if (frame.type === "cancel_turn") {
		try {
			if (!pool) throw new ProtocolError("invalid_state", "sidecar is not initialized");
			pool.cancelTurn(frame);
			respondTo(frame, "cancel_requested", {
				profileId: frame.profileId, turnAttemptId: frame.turnAttemptId,
			});
		} catch (error) {
			respondTo(frame, "error", {
				error: { code: errorCode(error), message: redactor.text((error as Error).message) },
			});
		}
		continue;
	}
	if (activeCommand) {
		respondTo(frame, "error", {
			error: { code: "invalid_state", message: "sidecar is processing another command" },
		});
		continue;
	}
	const operation = (async () => {
		try {
			if (!(await handle(frame))) lines.close();
		} catch (error) {
			const failure = {
				code: errorCode(error),
				message: redactor.text((error as Error).message),
				...(error instanceof TurnExecutionError ? { turnUsage: error.turnUsage } : {}),
			};
			validations.rejectAll(error as Error);
			respondTo(frame, "error", {
				error: failure,
			});
		}
	})();
	activeCommand = operation;
	void operation.finally(() => {
		if (activeCommand === operation) activeCommand = undefined;
	});
}

await close();
await activeCommand;
