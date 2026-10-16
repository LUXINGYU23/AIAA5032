/** Explicit macOS Seatbelt backend for local Pi development; no VM fallback. */
import { spawn } from "node:child_process";
import { access, mkdir, readFile, realpath, writeFile } from "node:fs/promises";
import path from "node:path";
import { createBashTool, createReadTool, createWriteTool, type ExtensionFactory } from "@earendil-works/pi-coding-agent";

export class MacosIsolation {
  constructor(private workspace: string, private resources: string,
    private tests?: string) {
    if (process.platform !== "darwin") throw new Error("macos isolation requires macOS");
    if (!/^[a-zA-Z0-9_./-]+$/.test(workspace)) throw new Error("macos workspace path must be shell-safe");
  }

  private roots(): [string, string, boolean][] {
    return [
      ["/workspace/.research-resources", this.resources, false],
      ...(this.tests ? [["/workspace/tests", this.tests, false] as [string, string, boolean]] : []),
      ["/workspace", this.workspace, true],
    ];
  }

  async resolve(value: string, writable = false): Promise<string> {
    let input = value;
    if (input.startsWith(this.workspace)) input = "/workspace" + input.slice(this.workspace.length);
    if (!path.isAbsolute(input)) input = path.posix.resolve("/workspace", input);
    const root = this.roots().find(([virtual]) => input === virtual || input.startsWith(virtual + "/"));
    if (!root || (writable && !root[2])) throw new Error("path outside permitted workspace or read-only resource");
    const target = path.resolve(root[1], path.posix.relative(root[0], input));
    let ancestor = target;
    while (true) {
      try {
        const resolved = await realpath(ancestor);
        const actualRoot = await realpath(root[1]);
        if (resolved !== actualRoot && !resolved.startsWith(actualRoot + path.sep)) throw new Error("symlink escapes workspace");
        break;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
        const parent = path.dirname(ancestor);
        if (parent === ancestor) throw error;
        ancestor = parent;
      }
    }
    return target;
  }

  profile(): string {
    const quoted = (p: string) => JSON.stringify(p);
    const readRoots = ["/System", "/usr", "/bin", "/sbin", "/Library", "/dev",
      "/private/etc", ...this.roots().map(r => r[1]),
      ...(process.env.RESEARCH_PYTHON_ENVIRONMENT ? [process.env.RESEARCH_PYTHON_ENVIRONMENT] : []),
      ...(process.env.RESEARCH_PYTHON_RUNTIME ? [process.env.RESEARCH_PYTHON_RUNTIME] : [])];
    return `(version 1) (deny default)
      (allow process-fork process-exec signal sysctl-read mach-lookup)
      (allow file-read-metadata)
      (allow file-read* (literal "/"))
      (allow file-read* ${readRoots.map(p => `(subpath ${quoted(p)})`).join(" ")})
      (allow file-write* (subpath ${quoted(this.workspace)}) (literal "/dev/null"))
      ${this.roots().filter(r => !r[2]).map(r => `(deny file-write* (subpath ${quoted(r[1])}))`).join("\n")}`;
  }

  createExtension(): ExtensionFactory {
    return pi => {
      pi.registerTool(createReadTool("/workspace", { operations: {
        readFile: async p => readFile(await this.resolve(p)),
        access: async p => access(await this.resolve(p)),
        detectImageMimeType: async () => null,
      }}));
      pi.registerTool(createWriteTool("/workspace", { operations: {
        writeFile: async (p, content) => writeFile(await this.resolve(p, true), content, "utf8"),
        mkdir: async p => { await mkdir(await this.resolve(p, true), { recursive: true }); },
      }}));
      pi.registerTool(createBashTool("/workspace", { operations: {
        exec: async (command, cwd, { onData, signal, timeout }) => {
          let translated = command;
          for (const [virtual, actual] of this.roots()) translated = translated.replaceAll(virtual, actual);
          const child = spawn("/usr/bin/sandbox-exec", ["-p", this.profile(), "/bin/sh", "-c", translated], {
            cwd: await this.resolve(cwd), detached: true,
            env: { PATH: process.env.RESEARCH_GUEST_PATH ?? "/usr/bin:/bin:/usr/sbin:/sbin",
                   PYTHONDONTWRITEBYTECODE: "1", TMPDIR: this.workspace },
            stdio: ["ignore", "pipe", "pipe"],
          });
          const stop = () => { if (child.pid) { try { process.kill(-child.pid, "SIGKILL"); } catch {} } };
          signal?.addEventListener("abort", stop, { once: true });
          const timer = setTimeout(stop, (timeout ?? 60) * 1000);
          child.stdout.on("data", chunk => onData(chunk));
          child.stderr.on("data", chunk => onData(chunk));
          try {
            return await new Promise<{exitCode: number | null}>((resolve, reject) => {
              child.once("error", reject);
              child.once("exit", code => resolve({ exitCode: code }));
            });
          } finally { clearTimeout(timer); signal?.removeEventListener("abort", stop); }
        },
      }}));
    };
  }
  async environmentSnapshot(): Promise<Record<string, unknown>> {
    return { isolation: "macos-seatbelt", network: "denied", writableRoot: this.workspace,
      readOnlyResources: this.roots().filter(r => !r[2]).map(r => r[1]),
      note: "Native development backend; task OCI/VM images are not used in this mode" };
  }
  async quiesce(): Promise<void> {}
  async close(): Promise<void> {}
}
