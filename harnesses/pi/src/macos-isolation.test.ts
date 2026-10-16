import assert from "node:assert/strict";
import { mkdtemp, mkdir, writeFile, symlink, rm, realpath } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { MacosIsolation } from "./macos-isolation.js";

test("macOS isolation permits workspace commands and denies sibling secrets, writes and symlink escape", {skip: process.platform !== "darwin"}, async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "research-isolation-")));
  try {
    const workspace = join(root, "workspace"), resources = join(root, "resources");
    await mkdir(workspace); await mkdir(resources);
    await writeFile(join(root, "secret"), "sensitive-value");
    await writeFile(join(resources, "policy"), "read only");
    await symlink(join(root, "secret"), join(workspace, "link"));
    const box = new MacosIsolation(workspace, resources);
    await assert.rejects(() => box.resolve("link"), /symlink escapes/);
    await assert.rejects(() => box.resolve("/workspace/.research-resources/policy", true), /read-only/);
    const run = (cmd: string) => spawnSync("/usr/bin/sandbox-exec", ["-p", box.profile(), "/bin/sh", "-c", cmd],
      {cwd: workspace, encoding: "utf8", env: {PATH: "/usr/bin:/bin"}});
    assert.equal(run("echo success > result; cat result").stdout.trim(), "success");
    assert.notEqual(run(`cat ${join(root, "secret")}`).status, 0);
    assert.notEqual(run(`echo no > ${join(resources, "policy")}`).status, 0);
    assert.notEqual(run(`echo no > ${join(root, "outside")}`).status, 0);
  } finally { await rm(root, {recursive: true, force: true}); }
});
