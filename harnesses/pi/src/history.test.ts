import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import test from "node:test";
import { HistoryController } from "./history.js";
import { sha256 } from "./trace.js";

test("published history tool keeps one sealed cut for pages and trial detail", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-history-"));
	try {
		const value = {
			schema: "research_loop.trial-history-view.v1", runId: "run-1", scopeId: "scope-1",
			contextId: "context-1", observedCut: 7, rows: [
				{ trialKey: "b", kind: "valid", summary: { val_bpb: 1.2 }, detail: { code_sha256: "b" } },
				{ trialKey: "a", kind: "valid", summary: { val_bpb: 1.4 }, detail: { code_sha256: "a" } },
				{ trialKey: "c", kind: "nonvalid", summary: { failure: "oom" }, detail: { failure: "oom" } },
			],
		};
		const bytes = Buffer.from(JSON.stringify(value));
		const digest = sha256(bytes);
		await mkdir(join(root, digest.slice(0, 2)));
		const path = join(root, digest.slice(0, 2), `${digest}.json`);
		await writeFile(path, bytes);
		const ref = { sha256: digest, sizeBytes: bytes.length, uri: pathToFileURL(path).href };
		const history = new HistoryController();
		assert.equal(history.tool().name, "get_trial_history");
		await history.begin(ref, "run-1", "scope-1");
		const first = history.query({ kind: "valid", limit: 1 });
		assert.deepEqual(first.items, [{ trial_key: "a", kind: "valid", value: { val_bpb: 1.4 } }]);
		assert.equal(first.next_cursor, "a");
		assert.deepEqual(history.query({ kind: "valid", after: "a" }).items,
			[{ trial_key: "b", kind: "valid", value: { val_bpb: 1.2 } }]);
		assert.deepEqual(history.query({ trial_key: "b" }).trial,
			{ trial_key: "b", kind: "valid", detail: { code_sha256: "b" } });
		assert.deepEqual(history.query({ kind: "pending" }).items, []);
		const index = history.query({ kind: "all", response_format: "index", limit: 2 });
		assert.equal(index.next_cursor, "b");
		assert.deepEqual((index.items as Record<string, unknown>[]).map(r => r.trial_key), ["a", "b"]);
		assert.equal((history.query({ kind: "all", response_format: "index", after: "b" }).items as unknown[]).length, 1);
		await writeFile(path, "tampered");
		assert.equal(history.query({ trial_key: "a" }).observed_cut, 7);
		history.end();
		assert.throws(() => history.query({ kind: "valid" }), /unavailable/);
		await assert.rejects(history.begin(ref, "run-1", "scope-1"), /content differs/);
		await writeFile(path, bytes);
		await assert.rejects(history.begin(ref, "run-1", "other-scope"), /schema is invalid/);
		await assert.rejects(history.begin(ref, "other-run", "scope-1"), /schema is invalid/);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("published history view can grow beyond the wire frame limit", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-history-large-"));
	try {
		const value = { schema: "research_loop.trial-history-view.v1", runId: "run", scopeId: "scope",
			contextId: "context", observedCut: 1, rows: [
				{ trialKey: "trial", kind: "valid", summary: { val_bpb: 1.2 },
					detail: { notes: "x".repeat(1024 * 1024) } },
			] };
		const bytes = Buffer.from(JSON.stringify(value));
		const digest = sha256(bytes);
		await mkdir(join(root, digest.slice(0, 2)));
		const path = join(root, digest.slice(0, 2), `${digest}.json`);
		await writeFile(path, bytes);
		const history = new HistoryController();
		await history.begin({ sha256: digest, sizeBytes: bytes.length, uri: pathToFileURL(path).href },
			"run", "scope");
		assert.equal((history.query({ kind: "valid" }).items as Array<unknown>).length, 1);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});
