import { readFile } from "node:fs/promises";
import type {
	ExtensionFactory,
	ToolCallEvent,
	ToolResultEvent,
} from "@earendil-works/pi-coding-agent";
import { atomicJson } from "./trace.js";

interface ActiveToolTurn {
	budgetPath: string;
	used: Record<string, number>;
	persist: Promise<void>;
	deadlineMs?: number;
}

export interface ToolUsageSnapshot {
	toolCalls: Record<string, number>;
	toolBudget: Record<string, { limit: number; used: number; remaining: number }>;
}

export class ToolBudgetController {
	private active: ActiveToolTurn | undefined;

	constructor(
		private readonly budgets: Readonly<Record<string, number>> = {},
	) {}

	async begin(budgetPath: string): Promise<void> {
		if (this.active) throw new Error("tool budget controller already has an active turn");
		const used = await readBudget(budgetPath, this.budgets);
		this.active = { budgetPath, used, persist: Promise.resolve() };
		await this.persist(this.active);
	}

	end(): ToolUsageSnapshot {
		const active = this.active;
		this.active = undefined;
		return active ? snapshot(active.used, this.budgets) : snapshot({}, this.budgets);
	}

	snapshot(): ToolUsageSnapshot {
		return snapshot(this.active?.used ?? {}, this.budgets);
	}

	budgetMessage(wallTimeSeconds: number): string {
		if (!this.active) throw new Error("tool budget controller has no active turn");
		this.active.deadlineMs = Date.now() + wallTimeSeconds * 1000;
		const finite = Object.entries(this.snapshot().toolBudget);
		const time = `Time remaining for this turn: ${wallTimeSeconds}s. Complete and submit the required result before the deadline.`;
		if (finite.length === 0) return `${time}\nTool call budget for this turn: all available tools are unlimited.`;
		return [
			time,
			"Tool call budget for this turn:",
			...finite.map(([name, state]) => `- ${name}: ${state.remaining} of ${state.limit} calls remaining`),
			"- Other available tools: unlimited",
		].join("\n");
	}

	createExtension(): ExtensionFactory {
		return (pi) => {
			pi.on("tool_call", (event) => this.toolCall(event));
			pi.on("tool_result", (event) => this.toolResult(event));
		};
	}

	private async toolCall(event: ToolCallEvent): Promise<{ block?: boolean; reason?: string; terminate?: boolean } | void> {
		const active = this.active;
		if (!active) return;
		const limit = this.budgets[event.toolName];
		const used = active.used[event.toolName] ?? 0;
		if (limit !== undefined && used >= limit) {
			return {
				block: true,
				reason: JSON.stringify({
					ok: false,
					reason: "tool_budget_exhausted",
					tool: event.toolName,
					limit,
					used,
					remaining: 0,
					scope: "this_agent_this_turn",
					instruction: "Continue with existing evidence or use another available tool.",
				}),
			};
		}
		active.used[event.toolName] = used + 1;
		await this.persist(active);
	}

	private toolResult(event: ToolResultEvent): {
		content?: ToolResultEvent["content"];
		details?: unknown;
		isError?: boolean;
	} | void {
		const active = this.active;
		if (!active) return;
		let content = event.content;
		let details = event.details;
		let isError = event.isError;
		const limit = this.budgets[event.toolName];
		if (limit !== undefined) {
			const used = active.used[event.toolName] ?? 0;
			content = [...content, {
				type: "text",
				text: `[Tool budget: ${event.toolName} has ${Math.max(0, limit - used)} of ${limit} calls remaining in this turn.]`,
			}];
		}
		if (active.deadlineMs !== undefined) {
			content = [...content, {
				type: "text",
				text: `[Turn time remaining: ${Math.max(0, Math.ceil((active.deadlineMs - Date.now()) / 1000))}s. Complete and submit the required result before the deadline.]`,
			}];
		}
		if (content !== event.content || details !== event.details || isError !== event.isError) {
			return { content, details, isError };
		}
	}

	private async persist(active: ActiveToolTurn): Promise<void> {
		active.persist = active.persist.then(() => atomicJson(
			active.budgetPath,
			persistedBudget(active.used, this.budgets),
		));
		await active.persist;
	}
}

function snapshot(
	used: Readonly<Record<string, number>>,
	limits: Readonly<Record<string, number>>,
): ToolUsageSnapshot {
	return {
		toolCalls: Object.fromEntries(Object.entries(used).sort(([left], [right]) => left.localeCompare(right))),
		toolBudget: Object.fromEntries(Object.entries(limits)
			.sort(([left], [right]) => left.localeCompare(right))
			.map(([name, limit]) => {
				const count = used[name] ?? 0;
				return [name, { limit, used: count, remaining: Math.max(0, limit - count) }];
			})),
	};
}

function persistedBudget(
	used: Readonly<Record<string, number>>,
	limits: Readonly<Record<string, number>>,
): Record<string, Record<string, number>> {
	return {
		limits: { ...limits },
		used: { ...used },
		remaining: Object.fromEntries(Object.entries(limits).map(([name, limit]) => [
			name,
			Math.max(0, limit - (used[name] ?? 0)),
		])),
	};
}

async function readBudget(
	path: string,
	limits: Readonly<Record<string, number>>,
): Promise<Record<string, number>> {
	let raw: unknown;
	try {
		raw = JSON.parse(await readFile(path, "utf8"));
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return {};
		throw error;
	}
	if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("invalid persisted tool budget");
	const data = raw as Record<string, unknown>;
	if (Object.keys(data).sort().join() !== "limits,remaining,used") throw new Error("invalid persisted tool budget");
	for (const key of ["limits", "used", "remaining"]) {
		if (!data[key] || typeof data[key] !== "object" || Array.isArray(data[key])) {
			throw new Error("invalid persisted tool budget");
		}
	}
	const savedLimits = data.limits as Record<string, unknown>;
	const used = data.used as Record<string, unknown>;
	const remaining = data.remaining as Record<string, unknown>;
	const limitNames = Object.keys(limits).sort();
	if (
		Object.keys(savedLimits).sort().join() !== limitNames.join()
		|| Object.keys(remaining).sort().join() !== limitNames.join()
		|| limitNames.some((name) => savedLimits[name] !== limits[name])
	) {
		throw new Error("persisted tool budget limits changed");
	}
	for (const [name, count] of Object.entries(used)) {
		if (!/^[A-Za-z0-9_-]+$/.test(name) || !Number.isInteger(count) || (count as number) < 0) {
			throw new Error("invalid persisted tool budget usage");
		}
	}
	for (const [name, limit] of Object.entries(limits)) {
		const count = (used[name] as number | undefined) ?? 0;
		if (count > limit || remaining[name] !== limit - count) {
			throw new Error("invalid persisted tool budget remaining count");
		}
	}
	return used as Record<string, number>;
}
