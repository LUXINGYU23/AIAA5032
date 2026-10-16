import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { HARNESS_SCHEMA, ProtocolError, parseFrame } from "./protocol.js";
import { canonicalSha256, sha256 } from "./trace.js";

const AUTHORITY = { scopeId: "scope-1", workerId: "worker-1", ownerEpoch: 1, runtimeEpoch: 1 };

function runTurnFrame(turn: unknown, payloadJson = JSON.stringify({ campaignId: "campaign-1", turn })) {
	return {
		type: "run_turn", requestId: "request-1", schema: HARNESS_SCHEMA,
		campaignId: "campaign-1", ...AUTHORITY, payloadJson, payloadDigest: sha256(payloadJson),
	};
}

test("parseFrame accepts the explicit responses configuration", () => {
	const candidateSchema = {
		type: "object",
		properties: { value: { type: "number", enum: [1, 0.000001] } },
		required: ["value"],
		additionalProperties: false,
	};
	const submissionContract = {
		contractId: "candidate_batch",
		toolName: "submit_candidates",
		payloadSchema: {
			type: "object",
			properties: {
				candidates: { type: "array", minItems: 16, maxItems: 16, items: candidateSchema },
			},
			required: ["candidates"],
			additionalProperties: false,
		},
		artifactRules: [],
		maxValidationAttempts: null,
	};
	const submissionContractJson = JSON.stringify(submissionContract);
	const input = {
		type: "initialize",
		requestId: "init-1",
		schema: HARNESS_SCHEMA,
		campaignId: "campaign-1",
		...AUTHORITY,
		artifactRoot: "/run/harness",
		workspaceSeed: { path: "/task/codebase", sha256: "e".repeat(64) },
		testSuite: { path: "/task/tests", sha256: "f".repeat(64) },
		baseUrl: "https://provider.example",
		wireApi: "responses",
		model: "model",
		thinking: "max",
		providerRequestBody: { temperature: 0.5, reasoning: { effort: "max" } },
		taskId: "coloring",
		caseId: "public_graphs",
		seed: 1,
		submissionContractJson,
		submissionContractSha256: sha256(submissionContractJson),
		guestRuntime: {
			imageRef: "research/coloring-research:aaaaaaaaaaaa",
			recipeSha256: "a".repeat(64),
			rootfsSize: "8G",
			installPolicy: "session_overlay",
		},
		profileSha256: "c".repeat(64),
		profile: {
			profileId: "research_agent_001",
			agentsPath: "/resources/AGENTS.md",
			agentsSha256: "a".repeat(64),
			skillDirs: [],
			skillDirSha256: [],
		},
		toolExtensions: [],
		networkPolicy: { allowedHosts: ["pubmed.ncbi.nlm.nih.gov"], deniedHosts: ["example.invalid"] },
		limits: { wallTimeSeconds: 60, abortGraceSeconds: 30, killGraceSeconds: 10,
			toolCallBudgets: { read: 4 } },
		historyToolEnabled: false,
	};
	assert.throws(() => parseFrame(JSON.stringify({ ...input, workspaceData: { path: "/private", sha256: "a".repeat(64) } })), ProtocolError);
	const frame = parseFrame(JSON.stringify(input));
	const { workspaceSeed, testSuite, ...withoutWorkspace } = input;
	assert.equal(parseFrame(JSON.stringify(withoutWorkspace)).type, "initialize");
	assert.equal(parseFrame(JSON.stringify({ ...withoutWorkspace, contextMode: "plain" })).type, "initialize");
	assert.throws(() => parseFrame(JSON.stringify({ ...input, contextMode: "plain" })), /cannot receive task resources/);
	assert.throws(() => parseFrame(JSON.stringify({ ...withoutWorkspace, contextMode: "plain", historyToolEnabled: true })), /cannot receive task resources/);
	assert.equal(frame.type, "initialize");
	if (frame.type === "initialize") {
		assert.equal(frame.thinking, "max");
		assert.deepEqual(frame.providerRequestBody, { temperature: 0.5, reasoning: { effort: "max" } });
		assert.deepEqual(frame.submissionContract, submissionContract);
		assert.equal(frame.guestRuntime.imageRef, "research/coloring-research:aaaaaaaaaaaa");
		assert.equal(frame.workspaceSeed?.path, "/task/codebase");
		assert.equal(frame.testSuite?.sha256, "f".repeat(64));
		assert.deepEqual([frame.limits.abortGraceSeconds, frame.limits.killGraceSeconds], [30, 10]);
	}
});

test("parseFrame rejects a submission contract with a changed digest", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "initialize",
			requestId: "init-1",
			schema: HARNESS_SCHEMA,
			campaignId: "campaign-1",
			...AUTHORITY,
			artifactRoot: "/run/harness",
			baseUrl: "https://provider.example",
			wireApi: "responses",
			model: "model",
			thinking: "max",
			taskId: "fixture",
			caseId: "case",
			seed: 1,
			submissionContractJson: JSON.stringify({
				contractId: "fixture",
				toolName: "submit_fixture",
				payloadSchema: { type: "object", properties: {}, additionalProperties: false },
				artifactRules: [],
				maxValidationAttempts: null,
			}),
			submissionContractSha256: "b".repeat(64),
			guestRuntime: {
				imageRef: "research/fixture-research:aaaaaaaaaaaa",
				recipeSha256: "a".repeat(64),
				rootfsSize: "4G",
				installPolicy: "session_overlay",
			},
			profileSha256: "c".repeat(64),
			profile: {
				profileId: "chemist",
				agentsPath: "/resources/AGENTS.md",
				agentsSha256: "a".repeat(64),
				skillDirs: [],
				skillDirSha256: [],
			},
			toolExtensions: [],
			networkPolicy: { allowedHosts: [], deniedHosts: [] },
			limits: { wallTimeSeconds: 60, abortGraceSeconds: 30, killGraceSeconds: 10,
				toolCallBudgets: {} },
			historyToolEnabled: false,
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("parseFrame rejects the package release as a wire schema", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "initialize",
			requestId: "init-old-schema",
			schema: "0.1.0",
			campaignId: "campaign-1",
			...AUTHORITY,
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "protocol_mismatch",
	);
});

test("parseFrame accepts only the provider secret", () => {
	const frame = parseFrame(JSON.stringify({
		type: "bootstrap_secret",
		requestId: "secret-1",
		schema: HARNESS_SCHEMA,
		campaignId: "campaign-1",
		...AUTHORITY,
		apiKey: "provider-secret",
	}));
	assert.equal(frame.type, "bootstrap_secret");
	if (frame.type === "bootstrap_secret") {
		assert.equal(frame.apiKey, "provider-secret");
	}
});

test("parseFrame rejects path traversal turn identifiers", () => {
	assert.throws(
		() => parseFrame(JSON.stringify(runTurnFrame({
				profileId: "research_agent_001",
				deliveryId: "delivery-1",
				turnAttemptId: "../escape",
				roundIndex: 0,
				historyFromSeq: 0,
				historyToSeq: 0,
				historyDigest: "b".repeat(64),
				deliveryDigest: "b".repeat(64),
				basisContinuationSha256: "c".repeat(64),
				attemptInputDigest: "a".repeat(64),
				message: "message",
				}))),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("cancel control frame binds the active attempt and rejects extra fields", () => {
	const frame = {
		type: "cancel_turn", requestId: "cancel-1", schema: HARNESS_SCHEMA,
		campaignId: "campaign-1", ...AUTHORITY,
		profileId: "researcher", turnAttemptId: "attempt-1", reason: "user_requested",
	};
	assert.deepEqual(parseFrame(JSON.stringify(frame)), frame);
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, turnAttemptId: "../escape" })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame");
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, unexpected: true })),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame");
});

test("parseFrame separates immutable delivery and attempt digests", () => {
	const delivery = {
		profileId: "researcher", deliveryId: "delivery-1", roundIndex: 2,
		historyFromSeq: 1, historyToSeq: 3, historyDigest: "a".repeat(64),
		message: "Inspect the source" };
	const deliveryDigest = canonicalSha256(delivery);
	const basisContinuationSha256 = "b".repeat(64);
	const turn = {
		...delivery, turnAttemptId: "attempt-1", deliveryDigest,
		basisContinuationSha256,
		attemptInputDigest: canonicalSha256({ deliveryDigest, turnAttemptId: "attempt-1", basisContinuationSha256 }),
	};
	const frame = runTurnFrame(turn);
	assert.equal(parseFrame(JSON.stringify(frame)).type, "run_turn");
	assert.throws(() => parseFrame(JSON.stringify(runTurnFrame({ ...turn, message: "changed" }))), /digest mismatch/);
	assert.throws(() => parseFrame(JSON.stringify(runTurnFrame({ ...turn, turnAttemptId: "attempt-2" }))), /digest mismatch/);
	assert.throws(() => parseFrame(JSON.stringify(runTurnFrame({ ...turn, basisContinuationSha256: "c".repeat(64) }))), /digest mismatch/);
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, payloadDigest: "0".repeat(64) })), /raw turn payload digest mismatch/);
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, campaignId: "other" })), /payload campaignId mismatch/);
	assert.throws(() => parseFrame(JSON.stringify(runTurnFrame(turn, '{"campaignId":"campaign-1","turn":{},"turn":{}}'))), /duplicate JSON object key/);
});

test("one logical delivery accepts distinct attempts with distinct continuation bases", () => {
	const original = JSON.parse(readFileSync(new URL("../fixtures/turn-golden.json", import.meta.url), "utf8"));
	const variants = [
		original,
		{ ...original, turnAttemptId: "attempt-2" },
		{ ...original, turnAttemptId: "attempt-2", basisContinuationSha256: "c".repeat(64) },
	].map((turn) => ({ ...turn, attemptInputDigest: canonicalSha256({
		deliveryDigest: turn.deliveryDigest,
		turnAttemptId: turn.turnAttemptId,
		basisContinuationSha256: turn.basisContinuationSha256,
	}) }));
	const parsed = variants.map((turn) => parseFrame(JSON.stringify(runTurnFrame(turn))));
	assert.ok(parsed.every((frame) => frame.type === "run_turn"));
	const turns = parsed.map((frame) => frame.type === "run_turn" ? frame.turn : undefined);
	assert.deepEqual(new Set(turns.map((turn) => turn?.deliveryDigest)), new Set([original.deliveryDigest]));
	assert.equal(new Set(turns.map((turn) => turn?.attemptInputDigest)).size, 3);
	assert.deepEqual(parseFrame(JSON.stringify(runTurnFrame(variants[2]))), parsed[2]);
	assert.equal(parseFrame(JSON.stringify({ ...runTurnFrame(variants[2]), ownerEpoch: 2, runtimeEpoch: 2 })).type, "run_turn");
});

test("turn delivery binds sealed measured history", () => {
	const historyView = { sha256: "b".repeat(64), sizeBytes: 50, uri: "file:///tmp/history.json" };
	const delivery = {
		profileId: "researcher", deliveryId: "delivery-1", roundIndex: 1,
		historyFromSeq: 0, historyToSeq: 0, historyDigest: "a".repeat(64),
		message: "Research", historyView,
	};
	const deliveryDigest = canonicalSha256(delivery);
	const basisContinuationSha256 = "b".repeat(64);
	const turn = { ...delivery, turnAttemptId: "attempt-1", deliveryDigest,
		basisContinuationSha256,
		attemptInputDigest: canonicalSha256({ deliveryDigest, turnAttemptId: "attempt-1", basisContinuationSha256 }) };
	assert.equal(parseFrame(JSON.stringify(runTurnFrame(turn))).type, "run_turn");
	assert.throws(() => parseFrame(JSON.stringify(runTurnFrame({ ...turn, historyView: {
		...historyView, sha256: "c".repeat(64),
	} }))), /digest mismatch/);

});

test("Python and Node agree on the Unicode turn identity golden", () => {
	const turn = JSON.parse(readFileSync(new URL("../fixtures/turn-golden.json", import.meta.url), "utf8"));
	const frame = parseFrame(JSON.stringify(runTurnFrame(turn)));
	assert.equal(frame.type, "run_turn");
	if (frame.type === "run_turn") assert.deepEqual(frame.turn, { ...turn, payloadDigest: frame.payloadDigest });
	const rawPayload = JSON.stringify({ campaignId: "campaign-1", turn }, null, 2);
	const prettyFrame = parseFrame(JSON.stringify(runTurnFrame(turn, rawPayload)));
	if (prettyFrame.type === "run_turn") assert.equal(prettyFrame.payloadDigest, sha256(rawPayload));
});

test("Python and Node agree on raw UTF-8 turn payload bytes", () => {
	const golden = JSON.parse(readFileSync(new URL("../fixtures/turn-payload-golden.json", import.meta.url), "utf8"));
	const frame = parseFrame(JSON.stringify({
		type: "run_turn", requestId: "request-golden", schema: HARNESS_SCHEMA,
		campaignId: "campaign-1", ...AUTHORITY, ...golden,
	}));
	assert.equal(frame.type, "run_turn");
	if (frame.type === "run_turn") {
		assert.equal(frame.payloadDigest, sha256(golden.payloadJson));
		assert.equal(frame.turn.message, "检查\nsource ✓");
	}
});

test("inspect requires a safe attempt and all three stored digests", () => {
	const frame = {
		type: "inspect_turn", requestId: "inspect-1", schema: HARNESS_SCHEMA,
		campaignId: "campaign-1", ...AUTHORITY,
		profileId: "researcher", deliveryId: "delivery-1", turnAttemptId: "attempt-1",
		deliveryDigest: "a".repeat(64), attemptInputDigest: "b".repeat(64), payloadDigest: "c".repeat(64),
	};
	assert.equal(parseFrame(JSON.stringify(frame)).type, "inspect_turn");
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, turnAttemptId: "../escape" })), /safe ID/);
	assert.throws(() => parseFrame(JSON.stringify({ ...frame, payloadDigest: "changed" })), /SHA-256/);
	const reconcile = { ...frame, type: "reconcile_turn", preparedSha256: "d".repeat(64) };
	assert.deepEqual(parseFrame(JSON.stringify(reconcile)), reconcile);
	assert.throws(() => parseFrame(JSON.stringify({ ...reconcile, preparedSha256: undefined })), /missing/);
});

test("parseFrame rejects unknown fields instead of silently ignoring them", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "close",
			requestId: "close-1",
			schema: HARNESS_SCHEMA,
			campaignId: "campaign-1",
			...AUTHORITY,
			unexpectedField: true,
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});

test("parseFrame accepts a consistent submission validation result", () => {
	const frame = parseFrame(JSON.stringify({
		type: "submission_validation_result",
		requestId: "turn-1",
		schema: HARNESS_SCHEMA,
		campaignId: "campaign-1",
		...AUTHORITY,
		validationId: "validation-1",
		submissionDigest: "d".repeat(64),
		decision: "retry",
		errors: [{
			path: "/candidates/2",
			code: "historical_duplicate",
			message: "The candidate was already evaluated.",
			hint: "Replace this entry.",
		}],
	}));
	assert.equal(frame.type, "submission_validation_result");
	if (frame.type === "submission_validation_result") {
		assert.equal(frame.errors[0]?.code, "historical_duplicate");
	}
});

test("parseFrame rejects inconsistent submission validation results", () => {
	assert.throws(
		() => parseFrame(JSON.stringify({
			type: "submission_validation_result",
			requestId: "turn-1",
			schema: HARNESS_SCHEMA,
			campaignId: "campaign-1",
			...AUTHORITY,
			validationId: "validation-1",
			submissionDigest: "d".repeat(64),
			decision: "accept",
			errors: [{
				path: "/candidates/0",
				code: "invalid_candidate",
				message: "Invalid.",
				hint: "Replace this entry.",
			}],
		})),
		(error: unknown) => error instanceof ProtocolError && error.code === "invalid_frame",
	);
});
