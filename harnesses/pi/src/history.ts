import { readFile } from "node:fs/promises";
import { basename } from "node:path";
import { fileURLToPath } from "node:url";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { Type, type TUnsafe } from "typebox";
import type { HistoryViewRef } from "./protocol.js";
import { parseStrictJson } from "./strict-json.js";
import { sha256 } from "./trace.js";

type Kind = "valid" | "nonvalid" | "pending";
interface HistoryRow {
	trialKey: string;
	kind: Kind;
	summary: Record<string, unknown>;
	detail: Record<string, unknown>;
}
interface HistoryView {
	runId: string;
	scopeId: string;
	contextId: string;
	observedCut: number;
	rows: HistoryRow[];
	researchContext?: Record<string, unknown>;
}

function object(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}

export class HistoryController {
	private active: HistoryView | undefined;

	async begin(ref: HistoryViewRef, expectedRun: string, expectedScope: string): Promise<void> {
		if (ref.sizeBytes > 8 * 1024 * 1024) throw new Error("history view exceeds the read-only tool limit");
		const path = fileURLToPath(ref.uri);
		if (basename(path) !== `${ref.sha256}.json`) throw new Error("history view path differs from its identity");
		const bytes = await readFile(path);
		if (bytes.length !== ref.sizeBytes || sha256(bytes) !== ref.sha256) {
			throw new Error("history view content differs from its reference");
		}
		const value: unknown = parseStrictJson(bytes.toString("utf8"), 8 * 1024 * 1024);
		if (!object(value) || value.schema !== "research_loop.trial-history-view.v1"
			|| value.runId !== expectedRun
			|| value.scopeId !== expectedScope
			|| typeof value.contextId !== "string" || !value.contextId
			|| !Number.isSafeInteger(value.observedCut) || (value.observedCut as number) < 0
			|| !Array.isArray(value.rows)) {
			throw new Error("history view schema is invalid");
		}
		const keys = new Set<string>();
		const rows = value.rows.map((item: unknown): HistoryRow => {
			if (!object(item) || typeof item.trialKey !== "string" || !item.trialKey
				|| !["valid", "nonvalid", "pending"].includes(String(item.kind))
				|| !object(item.summary) || !object(item.detail)
				|| keys.has(item.trialKey)) {
				throw new Error("history view trial row is invalid");
			}
			keys.add(item.trialKey);
			return item as unknown as HistoryRow;
		}).sort((left, right) => left.trialKey < right.trialKey ? -1 : left.trialKey > right.trialKey ? 1 : 0);
		if (value.research_context !== undefined && !object(value.research_context)) throw new Error("invalid research context");
		if (object(value.research_context) && value.research_context.observed_cut !== value.observedCut) throw new Error("research context cut mismatch");
		this.active = { runId: expectedRun, scopeId: expectedScope,
			contextId: value.contextId, observedCut: value.observedCut as number, rows,
			...(value.research_context === undefined ? {} : {researchContext:value.research_context as Record<string, unknown>}) };
	}

	end(): void { this.active = undefined; }

	researchContext(): Record<string, unknown> | undefined { return this.active?.researchContext; }

	query(params: Record<string, unknown>): Record<string, unknown> {
		const view = this.active;
		if (!view) throw new Error("trial history is unavailable for this turn");
		const trialKey = params.trial_key;
		const detailed = params.response_format === "detailed";
		if (params.response_format !== undefined && !["concise", "detailed", "index"].includes(String(params.response_format))) {
			throw new Error("invalid history response format");
		}
		if (trialKey !== undefined) {
			if (typeof trialKey !== "string" || !trialKey || params.kind !== undefined || params.after !== undefined) {
				throw new Error("invalid trial detail request");
			}
			const row = view.rows.find((item) => item.trialKey === trialKey);
			const result = { observed_cut: view.observedCut, trial: row
				? { trial_key: row.trialKey, kind: row.kind, detail: row.detail } : null };
			if (Buffer.byteLength(JSON.stringify(result)) > 32_000) throw new Error("history detail is too large");
			return result;
		}
		const kind = params.kind;
		const after = params.after ?? "";
		const limit = params.limit ?? 20;
		if (!["all", "valid", "nonvalid", "pending"].includes(String(kind)) || typeof after !== "string"
			|| !Number.isInteger(limit) || (limit as number) < 1 || (limit as number) > 100) {
			throw new Error("invalid history page request");
		}
		const matches = view.rows.filter((row) => (kind === "all" || row.kind === kind) && row.trialKey > after);
		const items: Array<Record<string, unknown>> = [];
		let lastKey: string | undefined;
		for (const row of matches.slice(0, limit as number)) {
			const item = { trial_key: row.trialKey, kind: row.kind,
				value: params.response_format === "index" ? Object.fromEntries(
					["candidate_sha256", "round_index", "result_status", "score", "code_sha256"].filter(k =>
						Object.hasOwn(row.summary, k)).map(k => [k, row.summary[k]])) : detailed ? row.detail : row.summary };
			if (Buffer.byteLength(JSON.stringify({ items: [...items, item] })) > 32_000) {
				if (items.length === 0) throw new Error("history row is too large");
				break;
			}
			items.push(item);
			lastKey = row.trialKey;
		}
		return {
			observed_cut: view.observedCut,
			kind,
			items,
			next_cursor: items.length < matches.length ? lastKey : null,
		};
	}

	tool(): ToolDefinition<TUnsafe<Record<string, unknown>>> {
		return {
			name: "get_trial_history",
			label: "Read published trial history",
			description: "Read measured trial history at the current frozen cut. Use kind/all pages or trial_key for full candidate and metric detail.",
			promptSnippet: "get_trial_history: query measured trial history at this turn's fixed publication cut",
			parameters: Type.Unsafe<Record<string, unknown>>({
				type: "object", properties: {
					kind: { type: "string", enum: ["all", "valid", "nonvalid", "pending"] },
					trial_key: { type: "string", minLength: 1 },
					after: { type: "string" },
					limit: { type: "integer", minimum: 1, maximum: 100 },
					response_format: { type: "string", enum: ["concise", "detailed", "index"] },
				}, additionalProperties: false,
			}),
			executionMode: "sequential",
			execute: async (_id, params) => {
                const result = this.query(params);
				return { content: [{ type: "text", text: JSON.stringify(result) }], details: result };
			},
		};
	}
}
