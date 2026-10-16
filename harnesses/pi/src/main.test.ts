import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { HARNESS_SCHEMA } from "./protocol.js";

test("stale owner cannot validate or close a live worker", async () => {
	const child = spawn(process.execPath, [fileURLToPath(new URL("./main.js", import.meta.url))],
		{ stdio: ["pipe", "pipe", "pipe"] });
	const timeout = setTimeout(() => child.kill(), 10_000);
	const frames = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
	const identity = {
		schema: HARNESS_SCHEMA, campaignId: "campaign-1", scopeId: "scope-1",
		workerId: "worker-1", ownerEpoch: 1, runtimeEpoch: 1,
	};
	const send = (frame: object) => child.stdin.write(`${JSON.stringify(frame)}\n`);
	const receive = async () => JSON.parse((await frames.next()).value as string);
	try {
		assert.deepEqual(await receive(), { type: "ready", schema: HARNESS_SCHEMA });
		send({ ...identity, type: "bootstrap_secret", requestId: "bootstrap", apiKey: "test-provider-key" });
		assert.equal((await receive()).type, "secret_bootstrapped");
		send({
			...identity, ownerEpoch: 2, type: "submission_validation_result", requestId: "stale-validation",
			validationId: "validation-1", submissionDigest: "a".repeat(64), decision: "accept", errors: [],
		});
		const staleValidation = await receive();
		assert.equal(staleValidation.error.code, "invalid_state");
		assert.match(staleValidation.error.message, /epoch/);
		send({ ...identity, ownerEpoch: 2, type: "close", requestId: "stale-close" });
		assert.equal((await receive()).error.code, "invalid_state");
		send({ ...identity, runtimeEpoch: 2, type: "close", requestId: "stale-runtime" });
		assert.equal((await receive()).error.code, "invalid_state");
		send({ ...identity, type: "close", requestId: "close" });
		assert.equal((await receive()).type, "closed");
	} finally {
		clearTimeout(timeout);
		child.kill();
	}
});
