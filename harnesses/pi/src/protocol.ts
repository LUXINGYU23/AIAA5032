import { canonicalSha256, sha256 } from "./trace.js";
import { parseStrictJson } from "./strict-json.js";

export const HARNESS_SCHEMA = "research_loop.harness.v2";

export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

interface CommonFrame {
	type: string;
	requestId: string;
	schema: string;
	campaignId: string;
	scopeId: string;
	workerId: string;
	ownerEpoch: number;
	runtimeEpoch: number;
}

const FRAME_IDENTITY_KEYS = ["type", "requestId", "schema", "campaignId", "scopeId", "workerId", "ownerEpoch", "runtimeEpoch"] as const;

export interface HarnessProfileConfig {
	profileId: string;
	agentsPath: string;
	agentsSha256: string;
	skillDirs: string[];
	skillDirSha256: string[];
}

export interface HarnessArtifactRuleConfig {
	pathPointer: string;
	allowedSuffixes: string[];
	maxBytes: number;
}

export interface HarnessSubmissionContractConfig {
	contractId: string;
	toolName: string;
	payloadSchema: Record<string, unknown>;
	artifactRules: HarnessArtifactRuleConfig[];
	maxValidationAttempts: number | null;
}

export interface HarnessToolExtensionConfig {
	path: string;
	sha256: string;
	toolNames: string[];
}

export interface NetworkPolicy {
	allowedHosts: string[];
	deniedHosts: string[];
}

export interface HarnessLimits {
	wallTimeSeconds: number;
	abortGraceSeconds: number;
	killGraceSeconds: number;
	toolCallBudgets: Record<string, number>;
}

export interface GuestRuntimeConfig {
	imageRef: string;
	recipeSha256: string;
	rootfsSize: string;
	installPolicy: "session_overlay";
}

export interface DirectorySnapshotConfig {
	path: string;
	sha256: string;
}

export interface HistoryViewRef {
	sha256: string;
	sizeBytes: number;
	uri: string;
}

export interface BootstrapSecretFrame extends CommonFrame {
	type: "bootstrap_secret";
	apiKey: string;
}

export interface InitializeFrame extends CommonFrame {
	type: "initialize";
	artifactRoot: string;
	workspaceSeed?: DirectorySnapshotConfig;
	testSuite?: DirectorySnapshotConfig;
	baseUrl: string;
	wireApi: "responses";
	model: string;
	thinking: ThinkingLevel;
	providerRequestBody?: Record<string, unknown>;
	taskId: string;
	caseId: string;
	seed: number;
	submissionContract: HarnessSubmissionContractConfig;
	submissionContractSha256: string;
	guestRuntime: GuestRuntimeConfig;
	profileSha256: string;
	profile: HarnessProfileConfig;
	toolExtensions: HarnessToolExtensionConfig[];
	networkPolicy: NetworkPolicy;
	limits: HarnessLimits;
	historyToolEnabled: boolean;
	contextMode?: "task" | "plain";
}

export interface SessionTurnInput {
	profileId: string;
	deliveryId: string;
	turnAttemptId: string;
	roundIndex: number;
	historyFromSeq: number;
	historyToSeq: number;
	historyDigest: string;
	deliveryDigest: string;
	basisContinuationSha256: string;
	attemptInputDigest: string;
	payloadDigest: string;
	message: string;
	historyView?: HistoryViewRef;
}

export interface RunTurnFrame extends CommonFrame {
	type: "run_turn";
	payloadDigest: string;
	turn: SessionTurnInput;
}

export interface InspectTurnFrame extends CommonFrame {
	type: "inspect_turn";
	profileId: string;
	deliveryId: string;
	turnAttemptId: string;
	deliveryDigest: string;
	attemptInputDigest: string;
	payloadDigest: string;
}

export interface ReconcileTurnFrame extends Omit<InspectTurnFrame, "type"> {
	type: "reconcile_turn";
	preparedSha256: string;
}

export interface CancelTurnFrame extends CommonFrame {
	type: "cancel_turn";
	profileId: string;
	turnAttemptId: string;
	reason: string;
}

export interface SubmittedArtifact {
	pathPointer: string;
	relativePath: string;
	snapshotPath: string;
	sha256: string;
	sizeBytes: number;
}

export interface SubmissionError {
	path: string;
	code: string;
	message: string;
	hint: string;
}

export interface SubmissionValidationResultFrame extends CommonFrame {
	type: "submission_validation_result";
	validationId: string;
	submissionDigest: string;
	decision: "accept" | "retry" | "reject_turn";
	errors: SubmissionError[];
}

export interface SubmissionValidationRequest {
	profileId: string;
	turnAttemptId: string;
	attemptIndex: number;
	submission: Record<string, unknown>;
	artifacts: SubmittedArtifact[];
	submissionJson: string;
	submissionDigest: string;
}

export interface SubmissionValidationDecision {
	decision: "accept" | "retry" | "reject_turn";
	errors: SubmissionError[];
}

export type SubmissionValidator = (
	request: SubmissionValidationRequest,
) => Promise<SubmissionValidationDecision>;

export interface CloseFrame extends CommonFrame {
	type: "close";
}

export type InputFrame =
	| BootstrapSecretFrame
	| InitializeFrame
	| RunTurnFrame
	| InspectTurnFrame
	| ReconcileTurnFrame
	| CancelTurnFrame
	| SubmissionValidationResultFrame
	| CloseFrame;

export class TurnExecutionError extends Error {
	constructor(message: string, readonly turnUsage: Array<{
		profileId: string;
		turnAttemptId: string;
		usage: { providerCalls: number; unsettledProviderCallIds: string[];
			unfinishedProviderCallIds: string[];
			toolCalls: Record<string, number>; artifactBytes: number };
	}>) {
		super(message);
	}
}

export class ProtocolError extends Error {
	readonly code: string;

	constructor(code: string, message: string) {
		super(message);
		this.name = "ProtocolError";
		this.code = code;
	}
}

function record(value: unknown, name: string): Record<string, unknown> {
	if (!value || typeof value !== "object" || Array.isArray(value)) {
		throw new ProtocolError("invalid_frame", `${name} must be an object`);
	}
	return value as Record<string, unknown>;
}

function exactKeys(data: Record<string, unknown>, expected: readonly string[], name: string): void {
	const actual = Object.keys(data).sort();
	const required = [...expected].sort();
	if (actual.length !== required.length || actual.some((key, index) => key !== required[index])) {
		throw new ProtocolError("invalid_frame", `${name} has unexpected or missing fields`);
	}
}

function string(value: unknown, name: string): string {
	if (typeof value !== "string" || value.length === 0) {
		throw new ProtocolError("invalid_frame", `${name} must be a non-empty string`);
	}
	return value;
}

function digest(value: unknown, name: string): string {
	const result = string(value, name);
	if (!/^[a-f0-9]{64}$/.test(result)) {
		throw new ProtocolError("invalid_frame", `${name} must be a lowercase SHA-256 digest`);
	}
	return result;
}

function stringArray(value: unknown, name: string): string[] {
	if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
		throw new ProtocolError("invalid_frame", `${name} must be a string array`);
	}
	return [...value] as string[];
}

function positiveInteger(value: unknown, name: string): number {
	if (!Number.isInteger(value) || (value as number) <= 0) {
		throw new ProtocolError("invalid_frame", `${name} must be a positive integer`);
	}
	return value as number;
}

function nonnegativeInteger(value: unknown, name: string): number {
	if (!Number.isInteger(value) || (value as number) < 0) {
		throw new ProtocolError("invalid_frame", `${name} must be a non-negative integer`);
	}
	return value as number;
}

function parseGuestRuntime(value: unknown): GuestRuntimeConfig {
	const data = record(value, "guestRuntime");
	exactKeys(data, ["imageRef", "recipeSha256", "rootfsSize", "installPolicy"], "guestRuntime");
	const imageRef = string(data.imageRef, "guestRuntime.imageRef");
	if (!/^research\/[a-z][a-z0-9-]*:[a-f0-9]{12}$/.test(imageRef)) {
		throw new ProtocolError("invalid_frame", "guestRuntime.imageRef must be a logical research image ref");
	}
	const rootfsSize = string(data.rootfsSize, "guestRuntime.rootfsSize");
	if (!/^[1-9][0-9]*[KMGT]$/.test(rootfsSize)) {
		throw new ProtocolError("invalid_frame", "guestRuntime.rootfsSize must be a positive size");
	}
	if (data.installPolicy !== "session_overlay") {
		throw new ProtocolError("invalid_frame", "guestRuntime.installPolicy is unsupported");
	}
	return {
		imageRef,
		recipeSha256: digest(data.recipeSha256, "guestRuntime.recipeSha256"),
		rootfsSize,
		installPolicy: "session_overlay",
	};
}

function parseProfile(value: unknown): HarnessProfileConfig {
	const name = "profile";
	const data = record(value, name);
	exactKeys(data, ["profileId", "agentsPath", "agentsSha256", "skillDirs", "skillDirSha256"], name);
	const profileId = string(data.profileId, `${name}.profileId`);
	if (!/^[a-z][a-z0-9_]*$/.test(profileId)) {
		throw new ProtocolError("invalid_frame", `invalid profileId: ${profileId}`);
	}
	const skillDirs = stringArray(data.skillDirs, `${name}.skillDirs`);
	const skillDirSha256 = stringArray(data.skillDirSha256, `${name}.skillDirSha256`).map(
		(value, digestIndex) => digest(value, `${name}.skillDirSha256[${digestIndex}]`),
	);
	if (skillDirs.length !== skillDirSha256.length) {
		throw new ProtocolError("invalid_frame", `${name} skill directories and digests must have equal length`);
	}
	return {
		profileId,
		agentsPath: string(data.agentsPath, `${name}.agentsPath`),
		agentsSha256: digest(data.agentsSha256, `${name}.agentsSha256`),
		skillDirs,
		skillDirSha256,
	};
}

function parseDirectorySnapshot(value: unknown, name: string): DirectorySnapshotConfig {
	const data = record(value, name);
	exactKeys(data, ["path", "sha256"], name);
	const source = string(data.path, `${name}.path`);
	if (!source.startsWith("/")) throw new ProtocolError("invalid_frame", `${name}.path must be absolute`);
	return { path: source, sha256: digest(data.sha256, `${name}.sha256`) };
}

function parseHistoryView(value: unknown): HistoryViewRef {
	const data = record(value, "historyView");
	exactKeys(data, ["sha256", "sizeBytes", "uri"], "historyView");
	const sizeBytes = nonnegativeInteger(data.sizeBytes, "historyView.sizeBytes");
	if (sizeBytes > 8 * 1024 * 1024) throw new ProtocolError("invalid_frame", "historyView is too large");
	const uri = string(data.uri, "historyView.uri");
	if (!uri.startsWith("file:///")) throw new ProtocolError("invalid_frame", "historyView must be a file URI");
	return { sha256: digest(data.sha256, "historyView.sha256"), sizeBytes, uri };
}

function parseToolExtensions(value: unknown): HarnessToolExtensionConfig[] {
	if (!Array.isArray(value)) throw new ProtocolError("invalid_frame", "toolExtensions must be an array");
	const extensions = value.map((item, index) => {
		const name = `toolExtensions[${index}]`;
		const data = record(item, name);
		exactKeys(data, ["path", "sha256", "toolNames"], name);
		const toolNames = stringArray(data.toolNames, `${name}.toolNames`);
		if (toolNames.length === 0 || toolNames.some((toolName) => !/^[a-z][a-z0-9_]*$/.test(toolName))) {
			throw new ProtocolError("invalid_frame", `${name}.toolNames must contain lowercase identifiers`);
		}
		if (new Set(toolNames).size !== toolNames.length) {
			throw new ProtocolError("invalid_frame", `${name}.toolNames must be unique`);
		}
		return {
			path: string(data.path, `${name}.path`),
			sha256: digest(data.sha256, `${name}.sha256`),
			toolNames,
		};
	});
	const names = extensions.flatMap((extension) => extension.toolNames);
	if (new Set(names).size !== names.length) {
		throw new ProtocolError("invalid_frame", "tool names must be unique across extensions");
	}
	return extensions;
}

function jsonPointer(value: unknown, name: string): string {
	const result = string(value, name);
	if (!result.startsWith("/")) {
		throw new ProtocolError("invalid_frame", `${name} must be a non-root JSON Pointer`);
	}
	return result;
}

function parseSubmissionContract(
	value: unknown,
	name: string,
): HarnessSubmissionContractConfig {
	const data = record(value, name);
	exactKeys(data, [
		"contractId", "toolName", "payloadSchema", "artifactRules", "maxValidationAttempts",
	], name);
	const contractId = string(data.contractId, `${name}.contractId`);
	if (!/^[a-z][a-z0-9_]*$/.test(contractId)) {
		throw new ProtocolError("invalid_frame", `${name}.contractId must be a lowercase identifier`);
	}
	const toolName = string(data.toolName, `${name}.toolName`);
	if (!/^[A-Za-z0-9_-]+$/.test(toolName)) {
		throw new ProtocolError("invalid_frame", `${name}.toolName must be a function identifier`);
	}
	const payloadSchema = record(data.payloadSchema, `${name}.payloadSchema`);
	if (payloadSchema.type !== "object" || payloadSchema.additionalProperties !== false) {
		throw new ProtocolError("invalid_frame", `${name}.payloadSchema must be a strict JSON object schema`);
	}
	if (!Array.isArray(data.artifactRules)) {
		throw new ProtocolError("invalid_frame", `${name}.artifactRules must be an array`);
	}
	const artifactRules = data.artifactRules.map((raw, index) => {
		const ruleName = `${name}.artifactRules[${index}]`;
		const rule = record(raw, ruleName);
		exactKeys(rule, ["pathPointer", "allowedSuffixes", "maxBytes"], ruleName);
		const allowedSuffixes = stringArray(rule.allowedSuffixes, `${ruleName}.allowedSuffixes`);
		if (
			allowedSuffixes.length === 0
			|| new Set(allowedSuffixes).size !== allowedSuffixes.length
			|| allowedSuffixes.some((suffix) => !suffix.startsWith(".") || suffix.includes("/") || suffix.includes("\\"))
		) {
			throw new ProtocolError("invalid_frame", `${ruleName}.allowedSuffixes must contain unique file suffixes`);
		}
		return {
			pathPointer: jsonPointer(rule.pathPointer, `${ruleName}.pathPointer`),
			allowedSuffixes,
			maxBytes: positiveInteger(rule.maxBytes, `${ruleName}.maxBytes`),
		};
	});
	if (new Set(artifactRules.map((rule) => rule.pathPointer)).size !== artifactRules.length) {
		throw new ProtocolError("invalid_frame", `${name}.artifactRules path pointers must be unique`);
	}
	let maxValidationAttempts: number | null = null;
	if (data.maxValidationAttempts !== null) {
		maxValidationAttempts = positiveInteger(
			data.maxValidationAttempts,
			`${name}.maxValidationAttempts`,
		);
	}
	return { contractId, toolName, payloadSchema, artifactRules, maxValidationAttempts };
}

function common(data: Record<string, unknown>): Omit<CommonFrame, "type"> & { type: string } {
	if (data.schema !== HARNESS_SCHEMA) {
		throw new ProtocolError("protocol_mismatch", `expected protocol ${HARNESS_SCHEMA}`);
	}
	return {
		type: string(data.type, "type"),
		requestId: string(data.requestId, "requestId"),
		schema: HARNESS_SCHEMA,
		campaignId: string(data.campaignId, "campaignId"),
		scopeId: string(data.scopeId, "scopeId"),
		workerId: string(data.workerId, "workerId"),
		ownerEpoch: positiveInteger(data.ownerEpoch, "ownerEpoch"),
		runtimeEpoch: positiveInteger(data.runtimeEpoch, "runtimeEpoch"),
	};
}

function pathId(value: unknown, name: string): string {
	const id = string(value, name);
	if (!/^[A-Za-z0-9_-]+$/.test(id)) throw new ProtocolError("invalid_frame", `${name} is not a safe ID`);
	return id;
}

export function parseFrame(line: string): InputFrame {
	let value: unknown;
	try {
		value = parseStrictJson(line);
	} catch (error) {
		throw new ProtocolError("invalid_json", (error as Error).message);
	}
	const data = record(value, "frame");
	const identity = common(data);

	if (identity.type === "bootstrap_secret") {
		exactKeys(data, [...FRAME_IDENTITY_KEYS, "apiKey"], "frame");
        return { ...identity, type: "bootstrap_secret", apiKey: string(data.apiKey, "apiKey") };
	}
	if (identity.type === "close") {
		exactKeys(data, FRAME_IDENTITY_KEYS, "frame");
		return { ...identity, type: "close" };
	}
	if (identity.type === "submission_validation_result") {
		exactKeys(data, [
			...FRAME_IDENTITY_KEYS, "validationId",
			"submissionDigest", "decision", "errors",
		], "frame");
		if (!Array.isArray(data.errors)) {
			throw new ProtocolError("invalid_frame", "errors must be an array");
		}
		const decision = string(data.decision, "decision");
		if (!["accept", "retry", "reject_turn"].includes(decision)) {
			throw new ProtocolError("invalid_frame", "unsupported submission validation decision");
		}
		const errors = data.errors.map((item, index) => {
			const name = `errors[${index}]`;
			const error = record(item, name);
			exactKeys(error, ["path", "code", "message", "hint"], name);
			if (typeof error.path !== "string" || (error.path !== "" && !error.path.startsWith("/"))) {
				throw new ProtocolError("invalid_frame", `${name}.path must be a JSON Pointer`);
			}
			const code = string(error.code, `${name}.code`);
			if (!/^[a-z][a-z0-9_]*$/.test(code)) {
				throw new ProtocolError("invalid_frame", `${name}.code must be a lowercase identifier`);
			}
			if (typeof error.hint !== "string") {
				throw new ProtocolError("invalid_frame", `${name}.hint must be a string`);
			}
			return {
				path: error.path,
				code,
				message: string(error.message, `${name}.message`),
				hint: error.hint,
			};
		});
		if ((decision === "accept") !== (errors.length === 0)) {
			throw new ProtocolError("invalid_frame", "submission validation result is inconsistent");
		}
		return {
			...identity,
			type: "submission_validation_result",
			validationId: string(data.validationId, "validationId"),
			submissionDigest: digest(data.submissionDigest, "submissionDigest"),
			decision: decision as "accept" | "retry" | "reject_turn",
			errors,
		};
	}
	if (identity.type === "inspect_turn" || identity.type === "reconcile_turn") {
		exactKeys(data, [...FRAME_IDENTITY_KEYS, "profileId", "deliveryId", "turnAttemptId",
			"deliveryDigest", "attemptInputDigest", "payloadDigest",
			...(identity.type === "reconcile_turn" ? ["preparedSha256"] : [])], "frame");
		const operation = identity.type === "reconcile_turn"
			? { type: "reconcile_turn" as const, preparedSha256: digest(data.preparedSha256, "preparedSha256") }
			: { type: "inspect_turn" as const };
		return {
			...identity, ...operation,
			profileId: string(data.profileId, "profileId"),
			deliveryId: pathId(data.deliveryId, "deliveryId"),
			turnAttemptId: pathId(data.turnAttemptId, "turnAttemptId"),
			deliveryDigest: digest(data.deliveryDigest, "deliveryDigest"),
			attemptInputDigest: digest(data.attemptInputDigest, "attemptInputDigest"),
			payloadDigest: digest(data.payloadDigest, "payloadDigest"),
		};
	}
	if (identity.type === "cancel_turn") {
		exactKeys(data, [...FRAME_IDENTITY_KEYS, "profileId", "turnAttemptId", "reason"], "frame");
		return {
			...identity, type: "cancel_turn",
			profileId: string(data.profileId, "profileId"),
			turnAttemptId: pathId(data.turnAttemptId, "turnAttemptId"),
			reason: string(data.reason, "reason"),
		};
	}

	if (identity.type === "run_turn") {
		exactKeys(data, [...FRAME_IDENTITY_KEYS, "payloadJson", "payloadDigest"], "frame");
		const payloadJson = string(data.payloadJson, "payloadJson");
		const payloadDigest = digest(data.payloadDigest, "payloadDigest");
		if (sha256(payloadJson) !== payloadDigest) {
			throw new ProtocolError("invalid_frame", "raw turn payload digest mismatch");
		}
		let payload: Record<string, unknown>;
		try {
			payload = record(parseStrictJson(payloadJson), "payloadJson");
		} catch (error) {
			throw new ProtocolError("invalid_frame", `invalid turn payload: ${(error as Error).message}`);
		}
		exactKeys(payload, ["campaignId", "turn"], "payloadJson");
		if (payload.campaignId !== identity.campaignId) {
			throw new ProtocolError("invalid_frame", "turn payload campaignId mismatch");
		}
		const name = "turn";
		const turn = record(payload.turn, name);
		exactKeys(turn, [
			"profileId", "deliveryId", "turnAttemptId", "roundIndex", "historyFromSeq", "historyToSeq",
			"historyDigest", "deliveryDigest", "basisContinuationSha256", "attemptInputDigest", "message",
			...(turn.historyView === undefined ? [] : ["historyView"]),
		], name);
		const deliveryId = pathId(turn.deliveryId, `${name}.deliveryId`);
		const turnAttemptId = pathId(turn.turnAttemptId, `${name}.turnAttemptId`);
		const historyFromSeq = nonnegativeInteger(turn.historyFromSeq, `${name}.historyFromSeq`);
		const historyToSeq = nonnegativeInteger(turn.historyToSeq, `${name}.historyToSeq`);
		if (historyToSeq < historyFromSeq) {
			throw new ProtocolError("invalid_frame", `${name}.historyToSeq precedes historyFromSeq`);
		}
		const parsed = {
			profileId: string(turn.profileId, `${name}.profileId`),
			deliveryId,
			turnAttemptId,
			roundIndex: nonnegativeInteger(turn.roundIndex, `${name}.roundIndex`),
			historyFromSeq,
			historyToSeq,
			historyDigest: digest(turn.historyDigest, `${name}.historyDigest`),
			deliveryDigest: digest(turn.deliveryDigest, `${name}.deliveryDigest`),
			basisContinuationSha256: digest(turn.basisContinuationSha256, `${name}.basisContinuationSha256`),
			attemptInputDigest: digest(turn.attemptInputDigest, `${name}.attemptInputDigest`),
			payloadDigest,
			message: string(turn.message, `${name}.message`),
			...(turn.historyView === undefined ? {} : { historyView: parseHistoryView(turn.historyView) }),
		};
		const expectedDelivery = canonicalSha256({
			deliveryId: parsed.deliveryId,
			historyDigest: parsed.historyDigest,
			historyFromSeq: parsed.historyFromSeq,
			historyToSeq: parsed.historyToSeq,
			message: parsed.message,
			profileId: parsed.profileId,
			roundIndex: parsed.roundIndex,
			...(parsed.historyView === undefined ? {} : { historyView: parsed.historyView }),
		});
		if (parsed.deliveryDigest !== expectedDelivery || parsed.attemptInputDigest !==
			canonicalSha256({ deliveryDigest: expectedDelivery, turnAttemptId,
				basisContinuationSha256: parsed.basisContinuationSha256 })) {
			throw new ProtocolError("invalid_frame", "turn delivery or attempt digest mismatch");
		}
		return {
			...identity,
			type: "run_turn",
			payloadDigest,
			turn: parsed,
		};
	}
	if (identity.type !== "initialize") {
		throw new ProtocolError("unknown_frame", `unknown frame type: ${identity.type}`);
	}

	exactKeys(data, [
		...FRAME_IDENTITY_KEYS, "artifactRoot", "baseUrl", "wireApi",
		...(["workspaceSeed", "testSuite"].filter((key) => key in data)),
		"model", "thinking", "taskId", "caseId", "seed", "submissionContractJson", "submissionContractSha256", "profileSha256",
		"guestRuntime", "profile", "toolExtensions", "networkPolicy", "limits", "historyToolEnabled", "providerRequestBody",
		...("contextMode" in data ? ["contextMode"] : []),
	], "frame");
	const submissionContractJson = string(data.submissionContractJson, "submissionContractJson");
	const submissionContractSha256 = digest(data.submissionContractSha256, "submissionContractSha256");
	if (sha256(submissionContractJson) !== submissionContractSha256) {
		throw new ProtocolError("invalid_frame", "submissionContract digest mismatch");
	}
	let parsedSubmissionContract: unknown;
	try {
		parsedSubmissionContract = parseStrictJson(submissionContractJson);
	} catch {
		throw new ProtocolError("invalid_frame", "submissionContractJson is not valid JSON");
	}
	const submissionContract = parseSubmissionContract(
		parsedSubmissionContract,
		"submissionContractJson",
	);
	const guestRuntime = parseGuestRuntime(data.guestRuntime);
	const policy = record(data.networkPolicy, "networkPolicy");
	exactKeys(policy, ["allowedHosts", "deniedHosts"], "networkPolicy");
	const limits = record(data.limits, "limits");
	exactKeys(limits, ["wallTimeSeconds", "abortGraceSeconds", "killGraceSeconds", "toolCallBudgets"], "limits");
	const toolCallBudgets = record(limits.toolCallBudgets, "limits.toolCallBudgets");
	for (const [toolName, limit] of Object.entries(toolCallBudgets)) {
		if (!/^[A-Za-z0-9_-]+$/.test(toolName)) {
			throw new ProtocolError("invalid_frame", `invalid tool budget name: ${toolName}`);
		}
		nonnegativeInteger(limit, `limits.toolCallBudgets.${toolName}`);
	}
	if (submissionContract.toolName in toolCallBudgets) {
		throw new ProtocolError(
			"invalid_frame",
			`${submissionContract.toolName} cannot have a tool call budget`,
		);
	}
	const thinking = string(data.thinking, "thinking") as ThinkingLevel;
	const thinkingLevels: ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
	if (!thinkingLevels.includes(thinking)) throw new ProtocolError("invalid_frame", `invalid thinking level: ${thinking}`);
	if (data.wireApi !== "responses") throw new ProtocolError("invalid_frame", "wireApi must be responses");
	if (typeof data.historyToolEnabled !== "boolean") {
		throw new ProtocolError("invalid_frame", "historyToolEnabled must be boolean");
	}

	const profile = parseProfile(data.profile);
	const toolExtensions = parseToolExtensions(data.toolExtensions);
	const contextMode = data.contextMode ?? "task";
	if (contextMode !== "task" && contextMode !== "plain") throw new ProtocolError("invalid_frame", "unknown context mode");
	if (contextMode === "plain" && (profile.skillDirs.length || toolExtensions.length || data.historyToolEnabled
		|| data.workspaceSeed || data.testSuite)) {
		throw new ProtocolError("invalid_frame", "plain Pi cannot receive task resources or tools");
	}
	if (data.historyToolEnabled && toolExtensions.some((extension) => extension.toolNames.includes("get_trial_history"))) {
		throw new ProtocolError("invalid_frame", "history tool conflicts with a configured tool");
	}
	const availableTools = new Set([
		"read", "write", "bash",
		...toolExtensions.flatMap((extension) => extension.toolNames),
		...(data.historyToolEnabled ? ["get_trial_history"] : []),
	]);
	if (availableTools.has(submissionContract.toolName)) {
		throw new ProtocolError("invalid_frame", "terminal tool conflicts with another available tool");
	}
	const unavailableBudgets = Object.keys(toolCallBudgets).filter((name) => !availableTools.has(name));
	if (unavailableBudgets.length > 0) {
		throw new ProtocolError(
			"invalid_frame",
			`tool budgets reference unavailable tools: ${unavailableBudgets.sort().join(", ")}`,
		);
	}

	return {
		...identity,
		type: "initialize",
		artifactRoot: string(data.artifactRoot, "artifactRoot"),
		...(data.workspaceSeed === undefined ? {} : { workspaceSeed: parseDirectorySnapshot(data.workspaceSeed, "workspaceSeed") }),
		...(data.testSuite === undefined ? {} : { testSuite: parseDirectorySnapshot(data.testSuite, "testSuite") }),
		baseUrl: string(data.baseUrl, "baseUrl"),
		wireApi: "responses",
		model: string(data.model, "model"),
		thinking,
		...(data.providerRequestBody === undefined ? {} : { providerRequestBody: record(data.providerRequestBody, "providerRequestBody") }),
		taskId: string(data.taskId, "taskId"),
		caseId: string(data.caseId, "caseId"),
		seed: nonnegativeInteger(data.seed, "seed"),
		submissionContract,
		submissionContractSha256,
		guestRuntime,
		profileSha256: digest(data.profileSha256, "profileSha256"),
		profile,
		toolExtensions,
		networkPolicy: {
			allowedHosts: stringArray(policy.allowedHosts, "networkPolicy.allowedHosts"),
			deniedHosts: stringArray(policy.deniedHosts, "networkPolicy.deniedHosts"),
		},
		limits: {
			wallTimeSeconds: positiveInteger(limits.wallTimeSeconds, "limits.wallTimeSeconds"),
			abortGraceSeconds: positiveInteger(limits.abortGraceSeconds, "limits.abortGraceSeconds"),
			killGraceSeconds: positiveInteger(limits.killGraceSeconds, "limits.killGraceSeconds"),
			toolCallBudgets: Object.fromEntries(
				Object.entries(toolCallBudgets).map(([name, limit]) => [
					name,
					nonnegativeInteger(limit, `limits.toolCallBudgets.${name}`),
				]),
			),
		},
		historyToolEnabled: data.historyToolEnabled as boolean,
		contextMode,
	};
}
