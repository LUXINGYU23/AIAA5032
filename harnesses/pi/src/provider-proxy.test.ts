import assert from "node:assert/strict";
import { mkdtemp, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { ProviderProxy } from "./provider-proxy.js";
import { streamSimple } from "@earendil-works/pi-ai/api/openai-responses";
import { normalizeContext } from "@earendil-works/pi-ai/utils/transcript";

test("provider proxy captures raw stream chunks while redacting credentials", async () => {
	const secret = "unit-test-provider-secret";
	let receivedAuthorization = "";
	let receivedBody = "";
	const upstream = createServer(async (request, response) => {
		receivedAuthorization = request.headers.authorization ?? "";
		for await (const chunk of request) receivedBody += chunk.toString();
		response.writeHead(200, {
			"content-type": "text/event-stream",
			"set-cookie": `provider_session=${secret}`,
		});
		response.write("data: first\n\n");
		response.write(`data: ${secret.slice(0, 8)}`);
		response.write(`${secret.slice(8)}\n\n`);
		response.end("data: [DONE]\n\n");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-proxy-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, secret, "campaign-1");
	try {
		await proxy.start();
		await proxy.beginTurn("research_agent_001", "session-1", "turn_1", root);
		const response = await fetch(`${proxy.baseUrl("research_agent_001")}/responses`, {
			method: "POST",
			headers: { authorization: "Bearer sidecar-proxy-token", "content-type": "application/json" },
			body: JSON.stringify({ model: "fake", marker: secret, max_output_tokens: 1024 }),
		});
		const body = await response.text();
		const summary = await proxy.endTurn("research_agent_001");
		assert.equal(response.status, 200);
		assert.match(body, new RegExp(secret));
		assert.equal(receivedAuthorization, `Bearer ${secret}`);
		assert.match(receivedBody, new RegExp(secret));
		assert.equal(JSON.parse(receivedBody).max_output_tokens, 1024);
		assert.equal(summary.providerCalls, 1);
		assert.deepEqual(summary.unsettledProviderCallIds, ["turn_1-provider-1"]);
		assert.deepEqual(summary.unfinishedProviderCallIds, ["turn_1-provider-1"]);

		const requestTrace = await readFile(join(root, "provider", "turn_1-provider-1.request.bin"), "utf8");
		const responseTrace = await readFile(join(root, "provider", "turn_1-provider-1.response.bin"), "utf8");
		const metadata = await readFile(join(root, "provider_index.jsonl"), "utf8");
		assert.doesNotMatch(requestTrace, new RegExp(secret));
		assert.doesNotMatch(responseTrace, new RegExp(secret));
		assert.doesNotMatch(metadata, new RegExp(secret));
		assert.match(responseTrace, /\[REDACTED\]/);
		const [started, index] = metadata.trim().split("\n").map((line) => JSON.parse(line)) as [{
			type: string; requestId: string;
		}, {
			campaignId: string; profileId: string; sessionId: string;
			response: { chunks: number; headers: Record<string, string> };
		}];
		assert.deepEqual([started.type, started.requestId], ["provider_call_started", "turn_1-provider-1"]);
		assert.deepEqual([index.campaignId, index.profileId, index.sessionId], ["campaign-1", "research_agent_001", "session-1"]);
		assert.equal(index.response.chunks, 4);
		assert.equal(index.response.headers["set-cookie"], "[REDACTED]");

		await assert.rejects(
			proxy.beginTurn("research_agent_001", "session-1", "turn_1", root),
			/provider trace requires reconciliation/,
		);
		assert.match(await readFile(join(root, "provider", "turn_1-provider-1.request.bin"), "utf8"), /fake/);
		await assert.rejects(readFile(join(root, "provider", "turn_1-provider-2.request.bin")), { code: "ENOENT" });
	} finally {
		await proxy.close();
		await new Promise<void>((resolve, reject) => upstream.close((error) => (error ? reject(error) : resolve())));
	}
});

test("provider proxy rejects credentials embedded in the base URL", () => {
	assert.throws(
		() => new ProviderProxy("https://user:secret@provider.example/v1", "secret", "campaign-1"),
		/base URL must not contain credentials/,
	);
});

test("provider proxy applies and traces the declared generation settings", async () => {
	let received: Record<string, unknown> = {};
	const upstream = createServer(async (request, response) => {
		let body = "";
		for await (const chunk of request) body += chunk.toString();
		received = JSON.parse(body);
		assert.equal(Number(request.headers["content-length"]), Buffer.byteLength(body));
		response.end("ok");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-settings-"));
	const settings = { temperature: 0.4, max_output_tokens: 1024, reasoning: { effort: "high" }, top_p: 0.9 };
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "unit-test-token", "campaign", settings);
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "turn", root);
		const response = await fetch(proxy.baseUrl("research") + "/responses", {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [], temperature: 1 }),
		});
		assert.equal(await response.text(), "ok");
		await proxy.endTurn("research");
		assert.deepEqual(received, { model: "fixture", input: [], ...settings });
		assert.deepEqual(JSON.parse(await readFile(join(root, "provider/turn-provider-1.request.bin"), "utf8")), received);
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
	assert.throws(() => new ProviderProxy("https://provider.example/v1", "fixture", "campaign", { tools: [] }), /protocol fields/);
});

test("provider proxy reserves summary tokens without changing agent reasoning", async () => {
	const requests: Array<Record<string, unknown>> = [];
	const upstream = createServer(async (request, response) => {
		let body = "";
		for await (const chunk of request) body += chunk.toString();
		requests.push(JSON.parse(body));
		response.end("ok");
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-summary-reasoning-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}`, "fixture", "campaign");
	try {
		await proxy.start();
		await proxy.beginTurn("researcher", "session", "turn", root);
		for (const request of [
			{ model: "fixture", tools: [{ type: "function" }], max_output_tokens: 26053,
				reasoning: { effort: "max" } },
			{ model: "fixture", max_output_tokens: 8192, reasoning: { effort: "max" } },
		]) {
			const response = await fetch(proxy.baseUrl("researcher") + "/responses", {
				method: "POST", body: JSON.stringify(request),
			});
			assert.equal(await response.text(), "ok");
		}
		await proxy.endTurn("researcher");
		assert.deepEqual(requests.map((request) => request.reasoning), [
			{ effort: "max" }, { effort: "low" },
		]);
		assert.deepEqual(requests.map((request) => request.max_output_tokens), [26053, 8192]);
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});

for (const [thinking, effort] of [["off", "none"], ["high", "high"]] as const) {
	test(`actual Pi SDK ${thinking} request preserves the explicit Direct reasoning effort`, async () => {
		let received: Record<string, unknown> = {};
		const upstream = createServer(async (request, response) => {
			let body = "";
			for await (const chunk of request) body += chunk.toString();
			received = JSON.parse(body);
			response.writeHead(200, { "content-type": "text/event-stream" });
			response.end(`data: ${JSON.stringify({ type: "response.completed", response: {
				id: "fixture", status: "completed", output: [], usage: { input_tokens: 1, output_tokens: 0 },
			} })}\n\n`);
		});
		await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
		const address = upstream.address();
		assert(address && typeof address !== "string");
		const root = await mkdtemp(join(tmpdir(), "research-reasoning-parity-"));
		const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "unit-test-token", "campaign", {
			reasoning: { effort },
		});
		try {
			await proxy.start();
			await proxy.beginTurn("research", "session", "turn", root);
			const stream = streamSimple({
				id: "fixture", name: "fixture", api: "openai-responses", provider: "research-harness-research",
				baseUrl: proxy.baseUrl("research"), reasoning: true, thinkingLevelMap: { off: "none", high: "high" },
				input: ["text"], contextWindow: 4096, maxTokens: 128,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			}, normalizeContext({ messages: [{ role: "user", content: "OK", timestamp: 0 }] }), {
				apiKey: "sidecar-proxy-token", ...(thinking === "off" ? {} : { reasoning: thinking }), maxRetries: 0,
			});
			const result = await stream.result();
			assert.notEqual(result.stopReason, "error", result.errorMessage);
			assert.deepEqual(received.reasoning, { effort });
			const summary = await proxy.endTurn("research");
			assert.equal(summary.providerCalls, 1);
			assert.deepEqual(summary.unsettledProviderCallIds, []);
			assert.deepEqual(summary.unfinishedProviderCallIds, []);
			const exchange = JSON.parse((await readFile(join(root, "provider_index.jsonl"), "utf8")).trim().split("\n")[1]!);
			assert.deepEqual(exchange.settlement, {
				status: "complete", responseId: "fixture", usage: { input_tokens: 1, output_tokens: 0 },
			});
		} finally {
			await proxy.close();
			await new Promise<void>((resolve) => upstream.close(() => resolve()));
		}
	});
}

test("provider proxy accounts for an incomplete Responses call with usage", async () => {
	const usage = { input_tokens: 56271, output_tokens: 8192 };
	const upstream = createServer((_request, response) => {
		response.writeHead(200, { "content-type": "text/event-stream" });
		response.end(`data: ${JSON.stringify({ type: "response.incomplete", response: {
			id: "incomplete-1", status: "incomplete",
			incomplete_details: { reason: "max_output_tokens" }, usage,
		} })}\n\n`);
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-incomplete-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign");
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "attempt", root);
		const response = await fetch(`${proxy.baseUrl("research")}/responses`, {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [] }),
		});
		await response.text();
		const summary = await proxy.endTurn("research");
		assert.deepEqual(summary.unsettledProviderCallIds, []);
		assert.deepEqual(summary.unfinishedProviderCallIds, []);
		const exchange = JSON.parse((await readFile(join(root, "provider_index.jsonl"), "utf8")).trim().split("\n")[1]!);
		assert.deepEqual(exchange.settlement, { status: "complete", responseId: "incomplete-1", usage });
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});

test("provider proxy leaves a truncated Responses stream unsettled", async () => {
	const upstream = createServer((_request, response) => {
		response.writeHead(200, { "content-type": "text/event-stream" });
		response.end('data: {"type":"response.created","response":{"id":"partial"}}\n\n');
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-partial-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign");
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "attempt", root);
		const response = await fetch(`${proxy.baseUrl("research")}/responses`, {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [] }),
		});
		await response.text();
		const summary = await proxy.endTurn("research");
		assert.deepEqual(summary.unsettledProviderCallIds, ["attempt-provider-1"]);
		assert.deepEqual(summary.unfinishedProviderCallIds, ["attempt-provider-1"]);
		const exchange = JSON.parse((await readFile(join(root, "provider_index.jsonl"), "utf8")).trim().split("\n")[1]!);
		assert.deepEqual(exchange.settlement, { status: "unsettled" });
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});

test("provider proxy reports a still-streaming call before turn finalization", async () => {
	const upstream = createServer((_request, response) => {
		response.writeHead(200, { "content-type": "text/event-stream" });
		response.write('data: {"type":"response.created","response":{"id":"streaming"}}\n\n');
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-streaming-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign");
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "attempt", root);
		const response = await fetch(`${proxy.baseUrl("research")}/responses`, {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [] }),
		});
		const summary = await proxy.endTurn("research");
		assert.deepEqual(summary.unsettledProviderCallIds, ["attempt-provider-1"]);
		assert.deepEqual(summary.unfinishedProviderCallIds, ["attempt-provider-1"]);
		const records = (await readFile(join(root, "provider_index.jsonl"), "utf8")).trim().split("\n");
		assert.equal(records.length, 1);
		assert.equal(JSON.parse(records[0]!).type, "provider_call_started");
		await response.body?.cancel();
	} finally {
		await proxy.close();
		upstream.closeAllConnections();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});

test("provider proxy keeps missing usage pending after a completed response", async () => {
	const upstream = createServer((_request, response) => {
		response.writeHead(200, { "content-type": "text/event-stream" });
		response.end('data: {"type":"response.completed","response":{"id":"response-1","status":"completed","output":[]}}\n\n');
	});
	await new Promise<void>((resolve) => upstream.listen(0, "127.0.0.1", resolve));
	const address = upstream.address();
	assert(address && typeof address !== "string");
	const root = await mkdtemp(join(tmpdir(), "research-provider-usage-missing-"));
	const proxy = new ProviderProxy(`http://127.0.0.1:${address.port}/v1`, "fixture", "campaign");
	try {
		await proxy.start();
		await proxy.beginTurn("research", "session", "attempt", root);
		const response = await fetch(`${proxy.baseUrl("research")}/responses`, {
			method: "POST", body: JSON.stringify({ model: "fixture", input: [] }),
		});
		await response.text();
		const summary = await proxy.endTurn("research");
		assert.deepEqual(summary.unsettledProviderCallIds, ["attempt-provider-1"]);
		assert.deepEqual(summary.unfinishedProviderCallIds, []);
		const exchange = JSON.parse((await readFile(join(root, "provider_index.jsonl"), "utf8")).trim().split("\n")[1]!);
		assert.deepEqual(exchange.settlement, { status: "usage_unknown", responseId: "response-1" });
	} finally {
		await proxy.close();
		await new Promise<void>((resolve) => upstream.close(() => resolve()));
	}
});
