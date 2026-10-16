import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { parseStrictJson } from "./strict-json.js";

const fixtures = JSON.parse(await readFile(new URL("../../../fixtures/harness-strict-json.json", import.meta.url), "utf8")) as {
	valid: string[];
	valid_sha256: string[];
	invalid: string[];
};

test("strict harness JSON preserves shared Unicode and raw-byte digests", () => {
	for (const [index, frame] of fixtures.valid.entries()) {
		assert.deepEqual(parseStrictJson(frame), JSON.parse(frame));
		assert.equal(createHash("sha256").update(frame, "utf8").digest("hex"), fixtures.valid_sha256[index]);
	}
});

test("strict harness JSON rejects duplicate keys, unsafe numbers and non-JSON syntax", () => {
	for (const frame of fixtures.invalid) assert.throws(() => parseStrictJson(frame), frame);
	assert.throws(() => parseStrictJson(JSON.stringify({ data: "x".repeat(1024 * 1024) })), /exceeds/);
});
