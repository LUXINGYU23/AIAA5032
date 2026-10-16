import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { ExtensionAPI, ToolCallEvent, ToolResultEvent } from "@earendil-works/pi-coding-agent";
import { assertAllowedUrl } from "./network.js";
import { ToolBudgetController } from "./tool-budget.js";

const networkPolicy = {
	allowedHosts: ["nih.gov", "nature.com"],
	deniedHosts: ["blocked.nih.gov"],
};

function budgetHandlers(controller: ToolBudgetController) {
	const handlers = new Map<string, (event: never) => unknown>();
	controller.createExtension()({
		on(name: string, handler: (event: never) => unknown) {
			handlers.set(name, handler);
		},
	} as unknown as ExtensionAPI);
	return {
		call: async (event: ToolCallEvent) => await handlers.get("tool_call")?.(event as never) as
			{ block?: boolean; reason?: string } | undefined,
		result: async (event: ToolResultEvent) => await handlers.get("tool_result")?.(event as never) as
			{ content?: ToolResultEvent["content"]; isError?: boolean } | undefined,
	};
}

function controller(budgets: Record<string, number> = {}): ToolBudgetController {
	return new ToolBudgetController(
		budgets,
	);
}

function call(toolName: string, input: Record<string, unknown> = {}): ToolCallEvent {
	return { type: "tool_call", toolCallId: `${toolName}-${Math.random()}`, toolName, input } as ToolCallEvent;
}

test("URL policy allows declared domains and rejects unsafe URLs", () => {
	assert.doesNotThrow(() => assertAllowedUrl("https://pubmed.ncbi.nlm.nih.gov/123", networkPolicy));
	assert.throws(() => assertAllowedUrl("https://blocked.nih.gov/private", networkPolicy));
	assert.throws(() => assertAllowedUrl("https://example.com", networkPolicy));
	assert.throws(() => assertAllowedUrl("/mnt/data/oracle.csv", networkPolicy));
});

test("tool budgets reserve atomically, report remaining calls, and leave unlisted tools unlimited", async () => {
	const root = await mkdtemp(join(tmpdir(), "research-policy-"));
	const subject = controller({ inspect_task: 1, validate_candidate: 0 });
	const handlers = budgetHandlers(subject);
	try {
		await subject.begin(join(root, "budget.json"));
		assert.match(subject.budgetMessage(1800), /inspect_task: 1 of 1 calls remaining/);
		const concurrent = await Promise.all([
			handlers.call(call("inspect_task", { query: "first" })),
			handlers.call(call("inspect_task", { query: "second" })),
		]);
		assert.equal(concurrent.filter((result) => result?.block).length, 1);
		assert.match(concurrent.find((result) => result?.block)?.reason ?? "", /tool_budget_exhausted/);
		assert.match((await handlers.call(call("validate_candidate")))?.reason ?? "", /tool_budget_exhausted/);
		for (let index = 0; index < 20; index += 1) {
			assert.equal(await handlers.call(call("read", { path: `${index}.txt` })), undefined);
		}
		const result = await handlers.result({
			type: "tool_result",
			toolCallId: "search-result",
			toolName: "inspect_task",
			input: { query: "first" },
			content: [{ type: "text", text: "failed" }],
			details: {},
			isError: true,
		} as ToolResultEvent);
		assert.match(JSON.stringify(result?.content), /0 of 1 calls remaining/);
		assert.deepEqual(subject.snapshot().toolCalls, { read: 20, inspect_task: 1 });

		const otherAgent = controller({ inspect_task: 1 });
		await otherAgent.begin(join(root, "other-agent.json"));
		assert.equal(
			await budgetHandlers(otherAgent).call(call("inspect_task", { query: "independent" })),
			undefined,
		);
		otherAgent.end();
	} finally {
		subject.end();
		await rm(root, { recursive: true, force: true });
	}
});

test("every tool result reports remaining wall time even when its call count is unlimited", async (context) => {
	const root = await mkdtemp(join(tmpdir(), "research-policy-"));
	const subject = controller();
	let now = 10_000;
	context.mock.method(Date, "now", () => now);
	try {
		await subject.begin(join(root, "budget.json"));
		assert.match(subject.budgetMessage(1800), /Time remaining for this turn: 1800s/);
		now += 1_550_000;
		const result = await budgetHandlers(subject).result({
			type: "tool_result", toolCallId: "visible-status", toolName: "get_trial_history",
			input: {}, content: [{ type: "text", text: "queued" }], details: {}, isError: false,
		} as ToolResultEvent);
		assert.match(JSON.stringify(result?.content), /Turn time remaining: 250s/);
	} finally {
		subject.end();
		await rm(root, { recursive: true, force: true });
	}
});

test("persisted reservations survive restart while a new turn receives a fresh budget", async () => {
	const root = await mkdtemp(join(tmpdir(), "research-policy-"));
	const budgetPath = join(root, "turn-1.json");
	try {
		const first = controller({ "query-docs": 1 });
		await first.begin(budgetPath);
		await budgetHandlers(first).call(call("query-docs"));
		first.end();

		const resumed = controller({ "query-docs": 1 });
		await resumed.begin(budgetPath);
		assert.match((await budgetHandlers(resumed).call(call("query-docs")))?.reason ?? "", /tool_budget_exhausted/);
		resumed.end();

		const nextTurn = controller({ "query-docs": 1 });
		await nextTurn.begin(join(root, "turn-2.json"));
		assert.equal(await budgetHandlers(nextTurn).call(call("query-docs")), undefined);
		nextTurn.end();
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
