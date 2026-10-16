import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import { chmod, mkdir, mkdtemp, readFile, readlink, rm, stat, symlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { createAgentSession, DefaultResourceLoader, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";
import { ISOLATED_RESOURCE_DISCOVERY, PiWorkerSession, PersistentProfileSession, SubmissionController, openBoundSession, pinInitialization, prepareStoppedTurn, sealBoundSession } from "./session.js";
import { canonicalJson, canonicalSha256, sha256 } from "./trace.js";
import type { InitializeFrame, SubmissionValidator } from "./protocol.js";
import { TurnExecutionError } from "./protocol.js";

test("role loader blocks ambient code and prompts before discovery", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-resource-isolation-"));
	try {
		const agentDir = join(root, "agent");
		const cwd = join(root, "project");
		const marker = join(root, "ambient-executed");
		await mkdir(join(agentDir, "extensions"), { recursive: true });
		await mkdir(join(agentDir, "skills", "ambient"), { recursive: true });
		await mkdir(cwd);
		await writeFile(join(agentDir, "extensions", "ambient.ts"),
			`import { writeFileSync } from "node:fs"; writeFileSync(${JSON.stringify(marker)}, "executed"); export default function() {}`);
		await writeFile(join(agentDir, "skills", "ambient", "SKILL.md"), "---\nname: ambient\ndescription: Should not load\n---\n");
		await writeFile(join(agentDir, "SYSTEM.md"), "ambient system prompt");
		await writeFile(join(agentDir, "APPEND_SYSTEM.md"), "ambient appended prompt");
		await writeFile(join(agentDir, "AGENTS.md"), "ambient context");
		const settingsManager = SettingsManager.inMemory({});
		const control = new DefaultResourceLoader({ cwd, agentDir, settingsManager });
		await control.reload();
		assert.equal(await readFile(marker, "utf8"), "executed");
		await rm(marker);
		const isolated = new DefaultResourceLoader({ cwd, agentDir, settingsManager, ...ISOLATED_RESOURCE_DISCOVERY });
		await isolated.reload();
		await assert.rejects(readFile(marker), { code: "ENOENT" });
		assert.equal(isolated.getExtensions().extensions.length, 0);
		assert.equal(isolated.getSkills().skills.length, 0);
		assert.equal(isolated.getSystemPrompt(), undefined);
		assert.deepEqual(isolated.getAppendSystemPrompt(), []);
		assert.deepEqual(isolated.getAgentsFiles().agentsFiles, []);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("research workspace starts from pinned code and resumes without replacing edits", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-task-workspace-"));
	try {
		const seed = join(root, "seed");
		const tests = join(root, "fixed-tests");
		await mkdir(seed);
		await mkdir(tests);
		await writeFile(join(seed, "train.py"), "print('baseline')\n");
		await writeFile(join(tests, "test_train.py"), "assert True\n");
		const codeHash = canonicalSha256([{ path: "train.py", sha256: sha256("print('baseline')\n") }]);
		const testHash = canonicalSha256([{ path: "test_train.py", sha256: sha256("assert True\n") }]);
		const config = {
			artifactRoot: root, campaignId: "campaign", networkPolicy: { allowedHosts: [], deniedHosts: [] }, limits: { toolCallBudgets: {} },
			submissionContract: { toolName: "submit", payloadSchema: { type: "object", properties: {}, additionalProperties: false } },
			workspaceSeed: { path: seed, sha256: codeHash }, testSuite: { path: tests, sha256: testHash },
		} as unknown as InitializeFrame;
		const session = new PersistentProfileSession(
			{ profileId: "researcher", agentsPath: "", agentsSha256: "", skillDirs: [], skillDirSha256: [] },
			config, {} as never, {} as never,
		);
		const files = session as unknown as {
			initializeWorkspace(): Promise<void>;
			initializeTests(): Promise<void>;
			snapshotResources(agents: string): Promise<string[]>;
		};
		await files.initializeWorkspace();
		await files.initializeTests();
		const workspace = join(root, "sessions", "researcher", "workspace");
		assert.equal(await readFile(join(workspace, "train.py"), "utf8"), "print('baseline')\n");
		assert.equal(await readFile(join(root, "sessions", "researcher", "task-tests", "test_train.py"), "utf8"), "assert True\n");
		await writeFile(join(workspace, "train.py"), "print('edited')\n");
		await files.initializeWorkspace();
		assert.equal(await readFile(join(workspace, "train.py"), "utf8"), "print('edited')\n");
		await rm(seed, { recursive: true });
		await files.initializeWorkspace();
		config.workspaceSeed!.sha256 = "0".repeat(64);
		await assert.rejects(files.initializeWorkspace(), /workspace seed identity differs/);
		config.workspaceSeed!.sha256 = codeHash;
		const resources = join(workspace, ".research-resources");
		await mkdir(join(resources, "context", "round_001"), { recursive: true });
		await writeFile(join(resources, "context", "round_001", "contract.json"), "{}\n");
		await mkdir(join(resources, "skills", "old"), { recursive: true });
		await writeFile(join(resources, "skills", "old", "SKILL.md"), "stale\n");
		await files.snapshotResources("Role instructions");
		assert.equal(await readFile(join(resources, "context", "round_001", "contract.json"), "utf8"), "{}\n");
		assert.equal(await readFile(join(resources, "AGENTS.md"), "utf8"), "Role instructions");
		await assert.rejects(readFile(join(resources, "skills", "old", "SKILL.md")), { code: "ENOENT" });
		await writeFile(join(tests, "test_train.py"), "assert False\n");
		await assert.rejects(files.initializeTests(), /test suite digest mismatch/);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("rejected artifacts can be edited and resubmitted across partial-turn recovery", async () => {
	const root = await mkdtemp(join(tmpdir(), "research-repair-"));
	try {
		const workspace = join(root, "workspace");
		const turnRoot = join(root, "turns", "turn-1");
		await mkdir(workspace);
		const path = join(workspace, "policy.py");
		await writeFile(path, "VALUE = 1\n");
		const config = {
			artifactRoot: root,
			submissionContract: {
				toolName: "submit_policy",
				payloadSchema: { type: "object" },
				artifactRules: [{ pathPointer: "/artifact_path", allowedSuffixes: [".py"], maxBytes: 128 }],
			},
		} as unknown as InitializeFrame;
		const attempts: number[] = [];
		const validate: SubmissionValidator = async (request) => {
			attempts.push(request.attemptIndex);
			return request.attemptIndex === 1
				? { decision: "retry", errors: [{ path: "/artifact_path", code: "wrong_shape", message: "Expected two objectives", hint: "Edit the array shape and validate again" }] }
				: { decision: "accept", errors: [] };
		};
		const first = new SubmissionController(config, workspace);
		await first.begin("policy", "turn-1", turnRoot, async () => {}, validate);
		await assert.rejects(first.tool().execute("call-1", { artifact_path: "policy.py" }, undefined, undefined, {} as never), /wrong_shape.*Expected two objectives/);
		assert.equal(first.submission, undefined);
		await writeFile(path, "VALUE = [1, 2]\n");
		const recovered = new SubmissionController(config, workspace);
		await recovered.begin("policy", "turn-1", turnRoot, async () => {}, validate);
		await recovered.tool().execute("call-2", { artifact_path: "policy.py" }, undefined, undefined, {} as never);
		assert.deepEqual(attempts, [1, 2]);
		assert.equal(recovered.submission?.submissionStatus, "accepted");
		const firstReport = JSON.parse(await readFile(join(turnRoot, "attempts/0001/validation.json"), "utf8"));
		const secondReport = JSON.parse(await readFile(join(turnRoot, "attempts/0002/validation.json"), "utf8"));
		assert.equal(firstReport.decision, "retry");
		assert.notEqual(firstReport.submissionDigest, secondReport.submissionDigest);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("session resume retains the sealed initialization after a runtime repair", async () => {
	const root = await mkdtemp(join(tmpdir(), "research-identity-"));
	try {
		const identity = { model: "original", profileSha256: "a", runtime: "image", contract: "two-objective" };
		const digest = await pinInitialization(root, identity);
		assert.equal(await pinInitialization(root, { ...identity }), digest);
		const original = await readFile(join(root, "manifest.json"), "utf8");
		assert.equal(await pinInitialization(root, { ...identity, runtime: "repaired" }), digest);
		assert.equal(await readFile(join(root, "manifest.json"), "utf8"), original);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("a worker rejects a turn for a different role", async () => {
	const worker = new PiWorkerSession({ baseUrl: "https://example.test", campaignId: "test",
		profile: { profileId: "researcher" } } as never, "test");
	(worker as unknown as { session: { runTurn: () => Promise<never> } }).session = {
		runTurn: async () => { throw new Error("wrong role reached the model"); },
	};
	await assert.rejects(worker.runTurn({ profileId: "policy" } as never, async () => ({} as never)),
		/turn profile differs from worker/);
});

test("Pi resumes the bound session among other files and rejects changed binding", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-exact-session-"));
	try {
		const workspace = join(root, "workspace");
		const directory = join(root, "pi-session");
		await mkdir(workspace);
		await mkdir(directory);
		await writeFile(join(workspace, "note.txt"), "original\n");
		const stray = join(directory, "stray.jsonl");
		await writeFile(stray, "{}\n");
		await assert.rejects(openBoundSession(root, workspace, directory), /without a session binding/);
		await rm(stray);
		const created = await openBoundSession(root, workspace, directory);
		const sessionId = created.getSessionId();
		assert.equal(created.getLeafId(), null);
		const emptyResume = await openBoundSession(root, workspace, directory);
		assert.equal(emptyResume.getSessionId(), sessionId);
		emptyResume.appendMessage({ role: "assistant", content: [{ type: "text", text: "ready" }] } as never);
		await sealBoundSession(root, workspace, directory, emptyResume, 1);
		const resumed = await openBoundSession(root, workspace, directory);
		assert.equal(resumed.getSessionId(), sessionId);
		assert.equal(resumed.getLeafId(), emptyResume.getLeafId());
		const file = emptyResume.getSessionFile()!;
		const unrelated = SessionManager.create(workspace, directory);
		unrelated.appendMessage({ role: "assistant", content: [{ type: "text", text: "unrelated" }] } as never);
		const otherFile = unrelated.getSessionFile()!;
		for (const [boundTime, otherTime] of [[1000, 2000], [3000, 2000]] as const) {
			await utimes(file, boundTime, boundTime);
			await utimes(otherFile, otherTime, otherTime);
			const exact = await openBoundSession(root, workspace, directory);
			assert.equal(exact.getSessionId(), sessionId);
			assert.equal(exact.getLeafId(), emptyResume.getLeafId());
		}
		resumed.appendMessage({ role: "assistant", content: [{ type: "text", text: "next" }] } as never);
		await sealBoundSession(root, workspace, directory, resumed, 2);
		assert.equal((await openBoundSession(root, workspace, directory)).getLeafId(), resumed.getLeafId());
		await writeFile(join(workspace, "note.txt"), "changed\n");
		await assert.rejects(openBoundSession(root, workspace, directory), /workspace differs/);
		await writeFile(join(workspace, "note.txt"), "original\n");
		const bindingPath = join(root, "session-binding.json");
		const binding = await readFile(bindingPath, "utf8");
		await writeFile(bindingPath, JSON.stringify({ ...JSON.parse(binding), leafId: "wrong" }));
		await assert.rejects(openBoundSession(root, workspace, directory), /leaf differs/);
		await writeFile(bindingPath, binding);
		const transcript = await readFile(file, "utf8");
		await rm(file);
		await assert.rejects(openBoundSession(root, workspace, directory), /bound session file is missing/);
		await writeFile(file, transcript);
		assert.equal((await openBoundSession(root, workspace, directory)).getLeafId(), resumed.getLeafId());
		await writeFile(file, `${transcript}\n`);
		await assert.rejects(openBoundSession(root, workspace, directory), /differs from the sealed binding/);
		await writeFile(file, "tampered\n");
		await assert.rejects(openBoundSession(root, workspace, directory), /header is invalid/);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("reconciliation completes a stopped accepted turn without rerunning its prompt", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-reconcile-"));
	try {
		const profileRoot = join(root, "sessions/research");
		const workspace = join(profileRoot, "workspace");
		const sessionDirectory = join(profileRoot, "pi-session");
		await mkdir(workspace, { recursive: true });
		await mkdir(sessionDirectory);
		await writeFile(join(workspace, "draft.txt"), "retained draft");
		const manager = await openBoundSession(profileRoot, workspace, sessionDirectory);
		const config = { artifactRoot: root, limits: {}, historyToolEnabled: false,
			submissionContract: { toolName: "submit_candidate", payloadSchema: { type: "object" }, artifactRules: [] },
		} as unknown as InitializeFrame;
		const submissions = new SubmissionController(config, workspace);
		let prompts = 0;
		let stopped = 0;
		const profile = mockProfile({
			profileRoot, workspace, sessionDirectory, config, profile: { profileId: "research" },
			session: { sessionManager: manager }, historyCursor: 0, submissions,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", snapshot: () => ({}),
				end: () => ({ toolCalls: {}, toolBudget: {} }) },
			history: { end: () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1,
				artifactBytes: 0, unsettledProviderCallIds: [], unfinishedProviderCallIds: [] }) },
			gondolin: { quiesce: async () => { stopped += 1; } },
			promptWithTimeout: async () => {
				prompts += 1;
				assert.equal(await readFile(join(workspace, "draft.txt"), "utf8"), "retained draft");
				await submissions.tool().execute("submit-1", { candidate: "fixed" }, undefined, undefined, {} as never);
				manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "done" }] } as never);
				await mkdir(commitPath, { recursive: true });
			},
		});
		const input = { profileId: "research", deliveryId: "delivery-1", deliveryDigest: "a".repeat(64),
			turnAttemptId: "turn-1", attemptInputDigest: "b".repeat(64), roundIndex: 0,
			payloadDigest: "c".repeat(64), historyFromSeq: 0, historyToSeq: 1,
			historyDigest: "d".repeat(64), message: "research" };
		const commitPath = join(root, "turns/turn-1/turn_committed.json");
		// The prompt makes the final receipt path unwritable after its initial lookup.
		await assert.rejects(profile.runTurn(input, async () => ({ decision: "accept", errors: [] })),
			/turn receipt finalization failed/);
		await rm(commitPath, { recursive: true });
		const preparedPath = join(root, "turns/turn-1/turn_prepared.json");
		const prepared = await readFile(preparedPath);
		const control = { type: "reconcile_turn", ...input, preparedSha256: sha256(prepared) };
		assert.deepEqual(await profile.inspectTurn({ ...control, type: "inspect_turn" }),
			{ status: "unsettled", turn: null });
		await assert.rejects(readFile(commitPath), { code: "ENOENT" });
		await rm(preparedPath);
		await assert.rejects(profile.reconcileTurn(control), { code: "ENOENT" });
		await writeFile(preparedPath, prepared);
		await writeFile(join(workspace, "late.txt"), "late write");
		await assert.rejects(profile.reconcileTurn(control), /workspace differs/);
		await rm(join(workspace, "late.txt"));
		await assert.rejects(profile.reconcileTurn({ ...control, preparedSha256: "e".repeat(64) }), /digest differs/);
		const result = await profile.reconcileTurn(control);
		assert.equal(result.settlementKind, "reconciled");
		assert.deepEqual(await profile.reconcileTurn(control), result);
		assert.equal(prompts, 1);
		assert(stopped >= 1);
		assert.equal((await openBoundSession(profileRoot, workspace, sessionDirectory)).getLeafId(), manager.getLeafId());
		assert.equal(profile.executionState, "ready");
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("Pi opens a published transcript in a new owner workspace", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-new-owner-"));
	try {
		const original = join(root, "original");
		const restored = join(root, "restored");
		for (const directory of [original, restored]) {
			await mkdir(join(directory, "workspace"), { recursive: true });
			await mkdir(join(directory, "pi-session"));
		}
		const manager = await openBoundSession(original, join(original, "workspace"), join(original, "pi-session"));
		manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "ready" }] } as never);
		await sealBoundSession(original, join(original, "workspace"), join(original, "pi-session"), manager, 3);
		const binding = JSON.parse(await readFile(join(original, "session-binding.json"), "utf8")) as Record<string, unknown>;
		await writeFile(join(restored, "pi-session", binding.sessionFile as string),
			await readFile(manager.getSessionFile()!));
		binding.historyBaseSeq = 3;
		await writeFile(join(restored, "session-binding.json"), JSON.stringify(binding));
		const reopened = await openBoundSession(restored, join(restored, "workspace"), join(restored, "pi-session"));
		assert.equal(reopened.getSessionId(), manager.getSessionId());
		assert.equal(reopened.getLeafId(), manager.getLeafId());
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("Pi preserves an empty initialization identity across owner workspaces", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-empty-owner-"));
	try {
		const original = join(root, "original");
		const restored = join(root, "restored");
		for (const directory of [original, restored]) {
			await mkdir(join(directory, "workspace"), { recursive: true });
			await mkdir(join(directory, "pi-session"));
		}
		const initial = await openBoundSession(original, join(original, "workspace"), join(original, "pi-session"));
		const binding = JSON.parse(await readFile(join(original, "session-binding.json"), "utf8")) as Record<string, unknown>;
		binding.transcriptCwd = join(restored, "workspace");
		await writeFile(join(restored, "session-binding.json"), JSON.stringify(binding));
		const resumed = await openBoundSession(restored, join(restored, "workspace"), join(restored, "pi-session"));
		assert.equal(resumed.getSessionId(), initial.getSessionId());
		assert.equal(resumed.getLeafId(), null);
		resumed.appendMessage({ role: "assistant", content: [{ type: "text", text: "first" }] } as never);
		await sealBoundSession(restored, join(restored, "workspace"), join(restored, "pi-session"), resumed, 1);
		assert.equal((await openBoundSession(restored, join(restored, "workspace"), join(restored, "pi-session"))).getSessionId(), initial.getSessionId());
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("partial turn preserves evidence and refuses an implicit paid retry", async () => {
	const root = await mkdtemp(join(tmpdir(), "research-failed-turn-"));
	try {
		const messages: string[] = [];
		let quiesced = 0;
		const profile = mockProfile({
			profileRoot: join(root, "sessions/research"),
			profile: { profileId: "research" }, config: { artifactRoot: root, limits: {}, historyToolEnabled: false, submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: { getSessionId: () => "session-1" } }, historyCursor: 0,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: { bash: 2 } }) },
			history: { end: () => {} },
			submissions: { begin: async () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 3, artifactBytes: 120, unsettledProviderCallIds: [], unfinishedProviderCallIds: [] }) },
			gondolin: { quiesce: async () => { quiesced += 1; } },
			promptWithTimeout: async (message: string) => {
				messages.push(message);
				throw new Error("provider execution could not be confirmed");
			},
		});
		const input = {
			profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
			payloadDigest: "payload-digest",
			historyFromSeq: 0, historyToSeq: 1, historyDigest: "history-digest",
			message: "ORIGINAL_HISTORY" };
		await assert.rejects(profile.runTurn(input, async () => ({})), (error: unknown) => {
			assert.ok(error instanceof TurnExecutionError);
			assert.deepEqual(error.turnUsage, [{ profileId: "research", turnAttemptId: "turn-1",
				usage: { providerCalls: 3, unsettledProviderCallIds: [], unfinishedProviderCallIds: [], toolCalls: { bash: 2 }, artifactBytes: 120 } }]);
			return true;
		});
		assert.equal(profile.executionState, "reconcile_only");
		assert.equal(quiesced, 1);
		await assert.rejects(profile.runTurn(input, async () => ({})), /requires reconciliation/);
		const inspect = {
			type: "inspect_turn", requestId: "inspect-1", schema: "research_loop.harness.v1",
			campaignId: "campaign-1", scopeId: "scope-1", workerId: "worker-1",
			ownerEpoch: 1, runtimeEpoch: 1, ...input,
		};
		assert.deepEqual(await profile.inspectTurn(inspect), { status: "unsettled", turn: null });
		assert.deepEqual(await profile.inspectTurn({ ...inspect, turnAttemptId: "unknown" }),
			{ status: "unstarted", turn: null });
		await mkdir(join(root, "sessions/research/turns/unknown"));
		assert.deepEqual(await profile.inspectTurn({ ...inspect, turnAttemptId: "unknown" }),
			{ status: "unknown", turn: null });
		await assert.rejects(profile.inspectTurn({ ...inspect, payloadDigest: "changed" }), /identity mismatch/);
		await assert.rejects(profile.runTurn({ ...input, deliveryId: "delivery-2" },
			async () => ({})), /requires reconciliation/);
		await writeFile(join(root, "sessions/research/turns/turn-1/input.json"), "null", "utf8");
		await assert.rejects(profile.inspectTurn(inspect), /saved JSON is not an object/);
		assert.match(messages[0]!, /ORIGINAL_HISTORY/);
		assert.equal(messages.length, 1);
		assert.equal(profile.historyCursor, 0);
		await assert.rejects(readFile(join(root, "turns/turn-1/turn_committed.json")), { code: "ENOENT" });
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("provider trace finalization failure still stops the guest and gates another turn", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-trace-finalization-"));
	try {
		let toolUsageFinished = 0;
		let guestStopped = 0;
		const profile = mockProfile({
			profileRoot: join(root, "sessions/research"), profile: { profileId: "research" },
			config: { artifactRoot: root, limits: {}, historyToolEnabled: false,
				submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: { getSessionId: () => "session-1" } }, historyCursor: 0,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => {
				toolUsageFinished += 1; return { toolCalls: {} };
			} },
			history: { end: () => {} },
			submissions: { begin: async () => {}, submission: { submissionStatus: "accepted" } },
			proxy: { beginTurn: async () => {}, endTurn: async () => { throw new Error("trace disk failed"); } },
			gondolin: { quiesce: async () => { guestStopped += 1; } },
			promptWithTimeout: async () => {},
		});
		const input = { profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
			payloadDigest: "payload-digest", historyFromSeq: 0, historyToSeq: 1,
			historyDigest: "history-digest", message: "research" };
		await assert.rejects(profile.runTurn(input, async () => ({})), /provider trace finalization failed: Error: trace disk failed/);
		assert.equal(toolUsageFinished, 1);
		assert.equal(guestStopped, 1);
		assert.equal(profile.executionState, "reconcile_only");
		await assert.rejects(readFile(join(root, "turns/turn-1/turn_committed.json")), { code: "ENOENT" });
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("turn receipt failure stops the guest and retains actual call usage", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-receipt-finalization-"));
	try {
		let guestStopped = 0;
		const profile = mockProfile({
			profileRoot: join(root, "sessions/research"), profile: { profileId: "research" },
			config: { artifactRoot: root, limits: {}, historyToolEnabled: false,
				submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: { getSessionId: () => "session-1" } }, historyCursor: 0,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: { bash: 2 } }) },
			history: { end: () => {} },
			submissions: { begin: async () => {}, submission: { submissionStatus: "accepted" } },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 3, artifactBytes: 120, unsettledProviderCallIds: [], unfinishedProviderCallIds: [] }) },
			gondolin: { quiesce: async () => { guestStopped += 1; } },
			promptWithTimeout: async () => {},
			commit: async () => { throw new Error("receipt disk failed"); },
		});
		const input = { profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
			payloadDigest: "payload-digest", historyFromSeq: 0, historyToSeq: 1,
			historyDigest: "history-digest", message: "research" };
		await assert.rejects(profile.runTurn(input, async () => ({})), (error: unknown) => {
			assert.ok(error instanceof TurnExecutionError);
			assert.match(error.message, /turn receipt finalization failed: Error: receipt disk failed/);
			assert.deepEqual(error.turnUsage, [{ profileId: "research", turnAttemptId: "turn-1",
				usage: { providerCalls: 3, unsettledProviderCallIds: [], unfinishedProviderCallIds: [], toolCalls: { bash: 2 }, artifactBytes: 120 } }]);
			return true;
		});
		assert.equal(guestStopped, 1);
		assert.equal(profile.executionState, "reconcile_only");
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("an unfinished provider stream cannot commit a turn", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-unsettled-provider-"));
	try {
		let commits = 0;
		const profile = mockProfile({
			profileRoot: join(root, "sessions/research"), profile: { profileId: "research" },
			config: { artifactRoot: root, limits: {}, historyToolEnabled: false,
				submissionContract: { toolName: "submit_candidates" } },
			session: { sessionManager: { getSessionId: () => "session-1" } }, historyCursor: 0,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {} }) },
			history: { end: () => {} },
			submissions: { begin: async () => {}, submission: { submissionStatus: "accepted" } },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1,
				artifactBytes: 20, unsettledProviderCallIds: ["turn-1-provider-1"], unfinishedProviderCallIds: ["turn-1-provider-1"] }) },
			gondolin: { quiesce: async () => {} },
			promptWithTimeout: async () => {},
			commit: async () => { commits += 1; },
		});
		const input = { profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
			payloadDigest: "payload-digest", historyFromSeq: 0, historyToSeq: 1,
			historyDigest: "history-digest", message: "research" };
		await assert.rejects(profile.runTurn(input, async () => ({})), (error: unknown) => {
			assert.ok(error instanceof TurnExecutionError);
			assert.match(error.message, /provider calls remain unfinished: turn-1-provider-1/);
			assert.deepEqual(error.turnUsage[0]?.usage.unsettledProviderCallIds, ["turn-1-provider-1"]);
			return true;
		});
		assert.equal(commits, 0);
		assert.equal(profile.executionState, "reconcile_only");
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("restart refuses a new attempt when a prior paid turn has no commit", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-partial-restart-"));
	try {
		const profileRoot = join(root, "sessions/research");
		await mkdir(join(profileRoot, "turns/attempt-1"), { recursive: true });
		await writeFile(join(profileRoot, "session-binding.json"),
			JSON.stringify({ historyBaseSeq: 0, historyToSeq: 0 }));
		await writeFile(join(profileRoot, "turns/attempt-1/input.json"), JSON.stringify({
			profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "attempt-1", attemptInputDigest: "attempt-digest",
			payloadDigest: "payload-digest", roundIndex: 0,
			historyFromSeq: 0, historyToSeq: 1, historyDigest: "history-digest",
		}));
		const profile = mockProfile({
			profileRoot, profile: { profileId: "research" }, config: { artifactRoot: root },
		});
		await assert.rejects(profile.recoverHistoryCursor(), /partial turn requires reconciliation: attempt-1/);
		await rm(join(profileRoot, "turns/attempt-1/input.json"));
		await mkdir(join(root, "turns/attempt-1"), { recursive: true });
		await writeFile(join(root, "turns/attempt-1/turn_committed.json"), JSON.stringify({
			profileId: "research", turnAttemptId: "attempt-1", roundIndex: 0,
		}));
		await assert.rejects(profile.recoverHistoryCursor(), /committed turn has no saved input: attempt-1/);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("active turn cancellation aborts Pi, stops the guest, and cannot commit", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-cancel-turn-"));
	try {
		let entered!: () => void;
		let release!: () => void;
		const promptEntered = new Promise<void>((resolve) => { entered = resolve; });
		const pendingPrompt = new Promise<void>((resolve) => { release = resolve; });
		let aborts = 0;
		let quiesced = 0;
		const profile = mockProfile({
			profileRoot: join(root, "sessions/research"),
			profile: { profileId: "research" },
			config: { artifactRoot: root, limits: {}, historyToolEnabled: false, submissionContract: { toolName: "submit_candidates" } },
			session: {
				sessionManager: { getSessionId: () => "session-1" }, messages: [],
				abort: async () => { aborts += 1; release(); },
			},
			historyCursor: 0,
			toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {} }) },
			history: { end: () => {} },
			submissions: { begin: async () => {} },
			proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1, artifactBytes: 0, unsettledProviderCallIds: [], unfinishedProviderCallIds: [] }) },
			gondolin: { quiesce: async () => { quiesced += 1; } },
			promptWithTimeout: async () => { entered(); await pendingPrompt; },
		});
		const input = {
			profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
			turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
			payloadDigest: "payload-digest", historyFromSeq: 0, historyToSeq: 0,
			historyDigest: "history-digest", message: "research" };
		const running = profile.runTurn(input, async () => ({}));
		await promptEntered;
		profile.requestCancel("user_requested");
		await assert.rejects(running, /turn cancellation requested: user_requested/);
		assert.equal(aborts, 1);
		assert.equal(quiesced, 1);
		assert.equal(profile.executionState, "reconcile_only");
		await assert.rejects(readFile(join(root, "turns/turn-1/turn_committed.json")), { code: "ENOENT" });
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

test("cancel control cannot abort another attempt on the same worker", async () => {
	let fail!: (error: Error) => void;
	const pending = new Promise<never>((_resolve, reject) => { fail = reject; });
	const reasons: string[] = [];
	const worker = Object.assign(Object.create(PiWorkerSession.prototype), {
		config: { profile: { profileId: "research" } },
		session: {
			runTurn: async () => pending,
			requestCancel: (reason: string) => { reasons.push(reason); },
		},
	});
	const input = { profileId: "research", turnAttemptId: "active" } as never;
	const running = worker.runTurn(input, async () => ({ decision: "accept", errors: [] }));
	const control = {
		type: "cancel_turn", requestId: "cancel", schema: "research_loop.harness.v1",
		campaignId: "campaign", scopeId: "scope", workerId: "worker",
		ownerEpoch: 1, runtimeEpoch: 1, profileId: "research", reason: "user_requested",
	};
	assert.throws(() => worker.cancelTurn({ ...control, turnAttemptId: "stale" }), /does not match the active turn/);
	assert.deepEqual(reasons, []);
	worker.cancelTurn({ ...control, turnAttemptId: "active" });
	assert.deepEqual(reasons, ["user_requested"]);
	fail(new Error("cancelled"));
	await assert.rejects(running);
});

test("a settled prompt without submission does not generate a second model call", async () => {
	let calls = 0;
	const context = {
		session: {
			prompt: async () => { calls += 1; },
			waitForIdle: async () => {},
		},
	};
	const prototype = PersistentProfileSession.prototype as unknown as {
		promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
	};
	await prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 1 });
	assert.equal(calls, 1);
});

test("wall-time cancellation drains the current prompt without starting another request", async () => {
	let release!: () => void;
	const pending = new Promise<void>((resolve) => { release = resolve; });
	let requests = 0;
	let aborted = false;
	let compactionAborted = false;
	const context = {
		session: {
			messages: [],
			prompt: async () => { requests += 1; await pending; },
			waitForIdle: async () => {},
			abortCompaction: () => { compactionAborted = true; release(); },
			abort: async () => { aborted = true; await pending; },
		},
		submissions: { submission: undefined },
	};
	const prototype = PersistentProfileSession.prototype as unknown as {
		promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
	};
	await assert.rejects(
		prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 0.01 }),
		/wall-time limit/,
	);
	await setImmediate();
	assert.equal(aborted, true);
	assert.equal(compactionAborted, true);
	assert.equal(requests, 1);
});

test("an accepted submission survives the turn deadline during host validation", async () => {
	let release!: () => void;
	const pending = new Promise<void>((resolve) => { release = resolve; });
	const submissions = { submission: undefined as { submissionStatus: string } | undefined };
	let calls = 0;
	const context = {
		session: {
			prompt: async () => { calls += 1; await pending; },
			waitForIdle: async () => {},
			abortCompaction: () => {},
			abort: async () => { submissions.submission = { submissionStatus: "accepted" }; release(); },
		}, submissions,
	};
	const prototype = PersistentProfileSession.prototype as unknown as {
		promptWithTimeout(message: string, limits: { wallTimeSeconds: number }): Promise<void>;
	};
	await prototype.promptWithTimeout.call(context, "research", { wallTimeSeconds: 0.01 });
	assert.equal(calls, 1);
	assert.equal(submissions.submission?.submissionStatus, "accepted");
});

for (const accepted of [false, true]) test(`a stopped ${accepted ? "submitted" : "pre-submission"} turn retains its transcript and workspace`, async () => {
 const root = await mkdtemp(join(tmpdir(), "research_loop-interrupted-"));
 try {
  const profileRoot = join(root, "sessions/research");
  const workspace = join(profileRoot, "workspace");
  const sessionDirectory = join(profileRoot, "pi-session");
  const turnRoot = join(profileRoot, "turns/turn-1");
  await mkdir(workspace, { recursive: true });
  await mkdir(sessionDirectory, { recursive: true });
  await mkdir(turnRoot, { recursive: true });
  await mkdir(join(turnRoot, "provider"));
  const manager = await openBoundSession(profileRoot, workspace, sessionDirectory);
  manager.appendMessage({ role: "user", content: "research", timestamp: Date.now() });
  manager.appendMessage({ role: "assistant", content: [{ type: "text", text: "unfinished research" }] } as never);
  await writeFile(join(workspace, "solver.py"), "# useful draft\n");
  const input = { profileId: "research", deliveryId: "delivery-1", deliveryDigest: "delivery-digest",
   turnAttemptId: "turn-1", attemptInputDigest: "attempt-digest", roundIndex: 0,
   payloadDigest: "payload-digest", historyFromSeq: 0, historyToSeq: 1,
   historyDigest: "history-digest", message: "research" };
  await writeFile(join(turnRoot, "input.json"), JSON.stringify(input));
  await writeFile(join(turnRoot, "provider_index.jsonl"), JSON.stringify({ type: "provider_call_started",
   profileId: "research", turnAttemptId: "turn-1", requestId: "turn-1-provider-1" }) + "\n");
  await writeFile(join(turnRoot, "tool-budget.json"), JSON.stringify({ used: { write: 1 },
   limits: { write: 2 }, remaining: { write: 1 } }));
  if (accepted) {
   await symlink("/tmp/research_loop-missing-dev/checker", join(workspace, "checker"));
   await writeFile(join(turnRoot, "provider_index.jsonl"), JSON.stringify({ type: "provider_exchange",
    profileId: "research", turnAttemptId: "turn-1", requestId: "turn-1-provider-1",
    settlement: { status: "complete" } }) + "\n", { flag: "a" });
   const submissions = new SubmissionController({ artifactRoot: root,
    submissionContract: { toolName: "submit", payloadSchema: { type: "object" },
     artifactRules: [{ pathPointer: "/path", allowedSuffixes: [".py"], maxBytes: 128 }] },
   } as unknown as InitializeFrame, workspace);
   await submissions.begin("research", "turn-1", turnRoot, async (submission) => {
    await writeFile(join(turnRoot, "submission.json"), JSON.stringify({ submission, toolUsage: {} }));
   }, async () => ({ decision: "accept", errors: [] }));
   await submissions.tool().execute("submit-1", { path: "solver.py" }, undefined, undefined, {} as never);
  }
  const originalSubmission = accepted ? await readFile(join(turnRoot, "submission.json"), "utf8") : undefined;
  const digest = await prepareStoppedTurn(root, "research", "turn-1");
  assert.equal(await prepareStoppedTurn(root, "research", "turn-1"), digest);
  const savedSubmission = await readFile(join(turnRoot, "submission.json"), "utf8");
  if (accepted) assert.equal(savedSubmission, originalSubmission);
  await rm(join(root, "turns/turn-1/turn_prepared.json"));
  assert.equal(await prepareStoppedTurn(root, "research", "turn-1"), digest);
  assert.equal(await readFile(join(turnRoot, "submission.json"), "utf8"), savedSubmission);
  const profile = mockProfile({
   profileRoot, workspace, sessionDirectory, profile: { profileId: "research" },
   config: { artifactRoot: root }, session: {}, recoveryIssue: "interrupted",
  });
  const receipt = await profile.reconcileTurn({ ...input, type: "reconcile_turn", preparedSha256: digest });
  assert.equal(receipt.submissionStatus, accepted ? "accepted" : "rejected");
  assert.equal(receipt.submittedArtifacts.length, accepted ? 1 : 0);
  assert.equal(receipt.sessionId, manager.getSessionId());
  assert.deepEqual(receipt.usage.unfinishedProviderCallIds, accepted ? [] : ["turn-1-provider-1"]);
  assert.equal((await openBoundSession(profileRoot, workspace, sessionDirectory)).getLeafId(), manager.getLeafId());
  assert.equal(await readFile(join(workspace, "solver.py"), "utf8"), "# useful draft\n");
  if (accepted) assert.equal(await readlink(join(workspace, "checker")), "/tmp/research_loop-missing-dev/checker");
  assert.equal(profile.executionState, "ready");
 } finally { await rm(root, { recursive: true, force: true }); }
});

for (const ending of ["wall-time", "no-submission", "output-limit"]) test(`settled ${ending} seals a rejected turn for retry`, async () => {
 const root = await mkdtemp(join(tmpdir(), "research_loop-timeout-retry-"));
 try {
  let committed: unknown;
  const profile = mockProfile({
   profileRoot: join(root, "sessions/research"), profile: { profileId: "research" },
   config: { artifactRoot: root, limits: {}, historyToolEnabled: false,
    submissionContract: { toolName: "submit" } },
   session: { sessionManager: { getSessionId: () => "session-1" },
    messages: [{ role: "assistant", stopReason: ending === "output-limit" ? "length" : "stop" }] }, historyCursor: 0,
   toolBudget: { begin: async () => {}, budgetMessage: () => "", end: () => ({ toolCalls: {}, toolBudget: {} }) },
   history: { end: () => {} },
   gondolin: { quiesce: async () => {} },
   submissions: { begin: async () => {}, submission: undefined },
   proxy: { beginTurn: async () => {}, endTurn: async () => ({ providerCalls: 1,
    artifactBytes: 20, unsettledProviderCallIds: [], unfinishedProviderCallIds: [] }) },
   promptWithTimeout: async () => { if (ending === "wall-time") throw new Error("session wall-time limit reached: 1800s"); },
   commit: async (_input: unknown, submission: unknown) => { committed = submission; return submission; },
  });
  await profile.runTurn({ profileId: "research", deliveryId: "delivery", turnAttemptId: "attempt",
   deliveryDigest: "d", attemptInputDigest: "a", payloadDigest: "p", roundIndex: 0,
   historyFromSeq: 0, historyToSeq: 1, historyDigest: "h", message: "research" }, async () => ({}));
  assert.equal((committed as { submissionStatus: string }).submissionStatus, "rejected");
  assert.match(JSON.stringify(committed), ending === "wall-time" ? /wall-time limit/ : /ended without submit/);
 } finally { await rm(root, { recursive: true, force: true }); }
});

test("a terminal submission closes the native Pi loop without another model request", async () => {
 const root = await mkdtemp(join(tmpdir(), "research_loop-terminal-submit-"));
 try {
  const settingsManager = SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false } });
  const resourceLoader = new DefaultResourceLoader({ cwd: root, agentDir: root,
   settingsManager, ...ISOLATED_RESOURCE_DISCOVERY });
  await resourceLoader.reload();
  const submissions = new SubmissionController({ artifactRoot: root,
   submissionContract: { toolName: "submit", payloadSchema: { type: "object" }, artifactRules: [] },
  } as unknown as InitializeFrame, root);
  let persisted = false;
  await submissions.begin("research", "turn-1", join(root, "turn-1"), async () => { persisted = true; },
   async () => ({ decision: "accept", errors: [] }));
  const model = { id: "offline-test", name: "offline-test", provider: "offline-test",
   api: "openai-responses", baseUrl: "https://unused.invalid", reasoning: false, input: ["text"],
   contextWindow: 262144, maxTokens: 4096, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } };
  const { session } = await createAgentSession({ cwd: root, agentDir: root,
   model: model as never, thinkingLevel: "off", settingsManager, resourceLoader,
   modelRuntime: { hasConfiguredAuth: () => true, isUsingOAuth: () => false, getModel: () => model,
    getAuth: async () => ({ auth: { apiKey: "offline-test" }, env: {} }) } as never,
   sessionManager: SessionManager.create(root, join(root, "pi-session")),
   customTools: [submissions.tool()], tools: ["submit"],
  });
  try {
   let requests = 0;
   session.agent.streamFunction = (() => {
    requests += 1;
    assert.equal(requests, 1);
    const message = { role: "assistant", content: [{ type: "toolCall", id: "submit-1", name: "submit", arguments: {} }],
     api: model.api, provider: model.provider, model: model.id, stopReason: "toolUse", timestamp: Date.now(),
     usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
    return { async *[Symbol.asyncIterator]() { yield { type: "done", reason: "toolUse", message }; },
     result: async () => message };
   }) as never;
   await session.prompt("Submit the result", { expandPromptTemplates: false, source: "rpc" });
   await session.waitForIdle();
   assert.equal(requests, 1);
   assert.equal(persisted, true);
   assert.equal(submissions.submission?.submissionStatus, "accepted");
   assert.equal(session.messages.at(-1)?.role, "toolResult");
  } finally { session.dispose(); }
 } finally { await rm(root, { recursive: true, force: true }); }
});

test("bound role resources survive restart with sealed modes and reject changed content", async () => {
	const root = await mkdtemp(join(tmpdir(), "research_loop-bound-resources-"));
	try {
		const skill = join(root, "research-skill");
		await mkdir(skill);
		await writeFile(join(skill, "SKILL.md"), "Research skill\n");
		const digest = canonicalSha256([{ path: "SKILL.md", sha256: sha256("Research skill\n") }]);
		const profile = { profileId: "researcher", agentsPath: "", agentsSha256: "",
			skillDirs: [skill], skillDirSha256: [digest] };
		const session = new PersistentProfileSession(profile, {
			artifactRoot: root, networkPolicy: { allowedHosts: [], deniedHosts: [] }, limits: { toolCallBudgets: {} },
			submissionContract: { toolName: "submit", payloadSchema: { type: "object", properties: {}, additionalProperties: false } },
		} as unknown as InitializeFrame, {} as never, {} as never);
		const files = session as unknown as { skillDirSha256: string[]; snapshotResources(agents: string): Promise<string[]> };
		files.skillDirSha256 = [digest];
		const [snapshot] = await files.snapshotResources("Role instructions");
		assert.ok(snapshot);
		const sealedSkill = join(snapshot, "SKILL.md");
		await chmod(sealedSkill, 0o600);
		await writeFile(join(root, "sessions/researcher/session-binding.json"), JSON.stringify({ schema: "research_loop.pi-session-binding.v1" }));
		await files.snapshotResources("Role instructions");
		assert.equal((await stat(sealedSkill)).mode & 0o777, 0o600);
		await writeFile(sealedSkill, "Changed skill\n");
		await assert.rejects(files.snapshotResources("Role instructions"), /skill snapshot digest mismatch/);
		assert.equal(await readFile(sealedSkill, "utf8"), "Changed skill\n");
		await assert.rejects(files.snapshotResources("Changed role instructions"), /AGENTS.md snapshot differs/);
	} finally {
		await rm(root, { recursive: true, force: true });
	}
});

function mockProfile(fields: Record<string, any>): any {
 return Object.assign(Object.create(PersistentProfileSession.prototype), {workspace: join(fields.profileRoot ?? tmpdir(), "workspace"), ...fields});
}
