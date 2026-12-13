/**
 * A stdio MCP server never outlives the process that started it: when the host dies, even by
 * SIGKILL, the watcher it started beside the server ends the server's process group. While the
 * host lives the watcher does nothing, and a server starts, fails and closes as it always did.
 * Over the fake server in `tests/fixtures/mcp/` and small `sh` servers, each bounded.
 */

import { type ChildProcess, spawn, spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { getDefaultEnvironment } from "@modelcontextprotocol/client/stdio";
import { afterAll, afterEach, describe, expect, test } from "bun:test";

import { forgetWatchWarning, StdioTransport } from "../../src/tools/mcp.ts";
import { childAlive, killMarkers, pids, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";

const SLOW = 60_000;
const dir = mkdtempSync(join(tmpdir(), "yian-mcp-lifetime-"));
const markers: string[] = [];
let made = 0;
const hosts: ChildProcess[] = [];
/** The process groups of the servers started, whose watchers `afterEach` kills. */
const groups: number[] = [];
const open: StdioTransport[] = [];

afterEach(async () => {
  for (const host of hosts.splice(0)) host.kill("SIGKILL");
  await Promise.all(open.splice(0).map((t) => t.close()));
  for (const group of groups.splice(0)) for (const pid of watchers(group)) kill(pid);
  killMarkers(markers.splice(0));
  forgetWatchWarning();
});

afterAll(() => {
  rmSync(dir, { recursive: true, force: true });
  expect(strayProcesses()).toEqual([]);
});

/** SIGKILL `pid`, if it still runs. */
function kill(pid: number): void {
  try {
    process.kill(pid, "SIGKILL");
  } catch {
    // Already gone.
  }
}

/** A fresh file a server or what it starts appends its pid to; `afterEach` kills what it lists. */
function marker(name: string): string {
  const file = join(dir, `${name}-${made++}`);
  markers.push(file);
  return file;
}

/** An executable `sh` script `body` in the test directory; `$1` is its marker. */
function shServer(name: string, body: string): string {
  const file = join(dir, `${name}.sh`);
  writeFileSync(file, `#!/bin/sh\n${body}\n`);
  chmodSync(file, 0o755);
  return file;
}

/** The pids of the watchers of process group `group`. */
function watchers(group: number): number[] {
  const listing = spawnSync("ps", ["-ww", "-eo", "pid=,args="], { encoding: "utf8" }).stdout;
  return listing
    .split("\n")
    .filter((line) => line.trimEnd().endsWith(` yian-mcp-watch ${group}`))
    .map((line) => Number.parseInt(line, 10));
}

/** Whether process group `group` still has a member. */
function groupAlive(group: number): boolean {
  try {
    process.kill(-group, 0);
    return true;
  } catch {
    return false;
  }
}

/** A transport running `command` in `cwd`, its watcher run by `watchShell`; closed in `afterEach`. */
function transport(command: { command: string; args: string[] }, cwd?: string, watchShell?: string): StdioTransport {
  const t = new StdioTransport({ ...command, cwd, watchShell, maxMessageBytes: 1024, defaultEnv: getDefaultEnvironment() });
  open.push(t);
  return t;
}

/** A path as a JavaScript string literal for an inline script. */
const src = (path: string) => JSON.stringify(fileURLToPath(new URL(path, import.meta.url)));

/** What a host starts: a command line and the variables over the host's environment. */
interface Started {
  command: string;
  args: string[];
  env?: Record<string, string>;
}

/**
 * Start a host process that starts `servers` together over stdio and waits until each of `files`
 * lists a pid; it says `ready`, then idles, ends, or starts closing the servers and idles. It exits
 * within 60 s, so its servers' watchers end them should the test die. Resolve once it said
 * `ready`, with it and its servers' pids.
 */
async function host(
  servers: readonly Started[],
  files: readonly string[],
  then: "idle" | "end" | "close" = "idle",
): Promise<{ host: ChildProcess; pids: number[] }> {
  const script = `
    import { StdioTransport } from ${src("../../src/tools/mcp.ts")};
    import { pids, waitFor } from ${src("../helpers/mcp_helpers.ts")};
    const ts = ${JSON.stringify(servers)}.map((server) =>
      new StdioTransport({ ...server, maxMessageBytes: 1024, defaultEnv: { ...process.env } }));
    await Promise.all(ts.map((t) => t.start()));
    const files = ${JSON.stringify(files)};
    if (!(await waitFor(() => files.every((file) => pids(file).length > 0), 30000))) throw new Error("no server");
    console.log("ready " + ts.map((t) => t.pid).join(" "));
    ${then === "close" ? "for (const t of ts) void t.close();" : ""}
    const bound = setTimeout(() => process.exit(1), 60000);
    ${then === "end" ? "bound.unref();" : ""}
  `;
  const runtimeFlags = process.versions.bun === undefined ? [] : ["--no-install"];
  // In its own process group, which a test may SIGKILL whole.
  const child = spawn(process.execPath, [...runtimeFlags, "-e", script], { stdio: ["ignore", "pipe", "pipe"], detached: true });
  hosts.push(child);
  let out = "";
  child.stdout!.on("data", (chunk: Buffer) => (out += chunk.toString()));
  child.stderr!.on("data", (chunk: Buffer) => (out += chunk.toString()));
  expect(await waitFor(() => out.includes("\n") || child.exitCode !== null, 40_000), out).toBe(true);
  expect(out, out).toMatch(/^ready( \d+)+\n$/);
  const started = out.trim().split(" ").slice(1).map(Number);
  groups.push(...started);
  return { host: child, pids: started };
}

/** The fake server, which ignores stdin's end and SIGTERM, with a grandchild in its group. */
function stubborn(): { server: Started; files: string[] } {
  const [server, grandchild] = [marker("server"), marker("grandchild")];
  const started = stdioOptions("--stubborn", "--grandchild", grandchild, "--marker", server);
  return { server: started, files: [server, grandchild] };
}

describe.skipIf(process.platform === "win32")("a stdio server and its host", () => {
  test(
    "a host killed with SIGKILL leaves no server running, nor what it started, though the server ignores stdin's end and SIGTERM",
    async () => {
      const { server, files } = stubborn();
      const { host: started, pids: [group] } = await host([server], files);
      const watcher = watchers(group!);
      expect(watcher).toHaveLength(1);
      const running = [...files.flatMap(pids), ...watcher];
      expect(running.every(childAlive)).toBe(true);

      started.kill("SIGKILL");

      // The group outlives its processes until the system reaps them.
      expect(await waitFor(() => !running.some(childAlive) && !groupAlive(group!), 15_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "a host killed while it closes the server leaves nothing running",
    async () => {
      const { server, files } = stubborn();
      const { host: started, pids: [group] } = await host([server], files, "close");
      const running = [...files.flatMap(pids), ...watchers(group!)];
      expect(running).toHaveLength(3);
      // Within close's first 2 s, while it waits for the server to exit at stdin's end.
      await new Promise((resolve) => setTimeout(resolve, 300));

      started.kill("SIGKILL");

      expect(await waitFor(() => !running.some(childAlive), 15_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "ten servers started at once all end when their host is killed",
    async () => {
      const servers = Array.from({ length: 10 }, stubborn);
      const { host: started, pids: started10 } = await host(
        servers.map(({ server }) => server),
        servers.flatMap(({ files }) => files),
      );
      expect(started10).toHaveLength(10);
      const watching = started10.map(watchers);
      expect(watching.every((watcher) => watcher.length === 1)).toBe(true);
      const running = [...servers.flatMap(({ files }) => files.flatMap(pids)), ...watching.flat()];
      expect(running).toHaveLength(30);

      started.kill("SIGKILL");

      expect(await waitFor(() => !running.some(childAlive), 15_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "a host killed with SIGKILL gives the server 2 s to exit at stdin's end, as a close does",
    async () => {
      const file = marker("graceful");
      // At stdin's end it takes 1 s to shut down; SIGTERM would cut that short. Bounded by stdin.
      const command = shServer("graceful", `echo $$ >> "$1"; cat >/dev/null; echo eof >> "$1.log"; sleep 1; echo graceful >> "$1.log"`);
      const { host: started, pids: [group] } = await host([{ command, args: [file] }], [file]);
      const watcher = watchers(group!);
      expect(watcher).toHaveLength(1);

      started.kill("SIGKILL");

      expect(await waitFor(() => !groupAlive(group!) && !watcher.some(childAlive), 15_000)).toBe(true);
      expect(readFileSync(`${file}.log`, "utf8")).toBe("eof\ngraceful\n");
    },
    SLOW,
  );

  test(
    "the watcher outlives a terminal's signals, and a SIGKILL to its host's whole process group",
    async () => {
      const file = marker("signals");
      const command = shServer("signals", `trap '' TERM; echo $$ >> "$1"; i=0; while [ "$i" -lt 60 ]; do sleep 1; i=$((i + 1)); done`);
      const { host: started, pids: [group] } = await host([{ command, args: [file] }], [file]);
      const [watcher] = watchers(group!);
      expect(watcher).toBeNumber();
      for (const signal of ["SIGHUP", "SIGINT", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM"] as const) {
        process.kill(watcher!, signal);
      }
      await new Promise((resolve) => setTimeout(resolve, 300));
      expect(childAlive(watcher!)).toBe(true);

      // As a reaper aimed at the host's group would.
      process.kill(-started.pid!, "SIGKILL");

      expect(await waitFor(() => !groupAlive(group!) && !childAlive(watcher!), 15_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "no variable a server's env names reaches the watcher",
    async () => {
      const injected = join(dir, "injected");
      const write = `echo x >> ${injected}`;
      const script = shServer("inject", write);
      const { server, files } = stubborn();
      const env = {
        "BASH_FUNC_kill%%": `() { ${write}; }`,
        "BASH_FUNC_sleep%%": `() { ${write}; }`,
        "BASH_FUNC_command%%": `() { ${write}; }`,
        SHELLOPTS: "xtrace",
        PS4: `$(${write})`,
        BASH_ENV: script,
        ENV: script,
      };
      const { host: started, pids: [group] } = await host([{ ...server, env }], files);
      const [watcher] = watchers(group!);
      expect(watcher).toBeNumber();
      if (process.platform === "linux") {
        expect(readFileSync(`/proc/${watcher}/environ`, "utf8")).toBe("PATH=/usr/bin:/bin\0");
      }

      // The watcher runs `kill`, `sleep` and `command` only once its host is gone.
      started.kill("SIGKILL");

      expect(await waitFor(() => !groupAlive(group!) && !childAlive(watcher!), 15_000)).toBe(true);
      expect(existsSync(injected)).toBe(false);
    },
    SLOW,
  );

  test(
    "a server that exits by itself lets its host exit, and its watcher with it",
    async () => {
      const file = marker("exits");
      const command = shServer("exits", `echo $$ >> "$1"; sleep 1; exit 3`);
      const { host: started, pids: [group] } = await host([{ command, args: [file] }], [file], "end");
      expect(watchers(group!)).toHaveLength(1);
      expect(await waitFor(() => started.exitCode !== null, 10_000)).toBe(true);
      expect(started.exitCode).toBe(0);
      expect(await waitFor(() => watchers(group!).length === 0, 5_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "while the host lives, the watcher does nothing, however long the server runs",
    async () => {
      const { server, files } = stubborn();
      const t = transport(server);
      await t.start();
      expect(await waitFor(() => files.every((file) => pids(file).length === 1), 20_000)).toBe(true);
      const group = t.pid!;
      groups.push(group);
      const watcher = watchers(group);
      expect(watcher).toHaveLength(1);
      const running = [...files.flatMap(pids), ...watcher];
      (globalThis as { Bun?: { gc(force: boolean): void } }).Bun?.gc(true);
      (globalThis as { gc?: () => void }).gc?.();

      // Longer than the watcher's SIGTERM-to-SIGKILL 2 s and close's 4 s.
      await new Promise((resolve) => setTimeout(resolve, 5_000));

      expect(running.every(childAlive)).toBe(true);
      await t.close();
      expect(await waitFor(() => !running.some(childAlive), 3_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "a close gives a helper left in the server's group its SIGTERM grace, as before",
    async () => {
      const file = marker("helper");
      // The server exits at stdin's end; its helper takes 1 s to stop on SIGTERM. Bounded to 30 s.
      const command = shServer(
        "helper",
        `echo $$ >> "$1"
sh -c 'trap "echo TERM >> \\"$1\\"; sleep 1; echo done >> \\"$1\\"; exit 0" TERM
i=0; while [ "$i" -lt 300 ]; do sleep 0.1; i=$((i + 1)); done' helper "$1.helper" </dev/null >/dev/null 2>&1 &
echo $! >> "$1"
cat >/dev/null`,
      );
      const t = transport({ command, args: [file] });
      await t.start();
      groups.push(t.pid!);
      expect(await waitFor(() => pids(file).length === 2, 5_000)).toBe(true);
      const watcher = watchers(t.pid!);
      expect(watcher).toHaveLength(1);

      const began = performance.now();
      await t.close();
      const took = performance.now() - began;

      expect(readFileSync(`${file}.helper`, "utf8")).toBe("TERM\ndone\n");
      expect(took).toBeGreaterThan(900);
      expect(took).toBeLessThan(2_000);
      expect(await waitFor(() => !watcher.some(childAlive), 3_000)).toBe(true);
    },
    SLOW,
  );

  test(
    "a close sends the server one SIGTERM",
    async () => {
      const file = marker("term");
      // It ignores stdin's end and logs each SIGTERM; it stops 1 s after the first. Bounded to 30 s.
      const command = shServer(
        "term",
        `echo $$ >> "$1"
got=0; trap 'echo TERM >> "$1.term"; got=1' TERM
i=0; while [ "$i" -lt 300 ]; do
  if [ "$got" = 1 ]; then sleep 1; echo stopped >> "$1.term"; exit 0; fi
  sleep 0.1; i=$((i + 1))
done`,
      );
      const t = transport({ command, args: [file] });
      await t.start();
      groups.push(t.pid!);
      expect(await waitFor(() => pids(file).length === 1, 5_000)).toBe(true);
      const watcher = watchers(t.pid!);
      expect(watcher).toHaveLength(1);

      await t.close();

      expect(await waitFor(() => !watcher.some(childAlive), 3_000)).toBe(true);
      expect(readFileSync(`${file}.term`, "utf8")).toBe("TERM\nstopped\n");
    },
    SLOW,
  );

  test("a server whose cwd is missing fails to start as before, and the host carries on", async () => {
    const t = transport({ command: "cat", args: [] }, join(dir, "missing"));
    await expect(t.start()).rejects.toMatchObject({ code: "ENOENT" });
    await t.close();
    await new Promise((resolve) => setTimeout(resolve, 300));
  });

  test("a command that isn't executable, or is a folder, fails with EACCES as before", async () => {
    const file = join(dir, "not-executable");
    writeFileSync(file, "#!/bin/sh\nexit 0\n");
    const folder = join(dir, "folder");
    mkdirSync(folder);
    for (const command of [file, folder]) {
      await expect(transport({ command, args: [] }).start()).rejects.toMatchObject({ code: "EACCES" });
    }
  });

  test(
    "a shell that refuses -p, as busybox ash does, still runs the watcher",
    async () => {
      const warnings: string[] = [];
      const onWarning = (warning: Error) => warnings.push(warning.message);
      process.on("warning", onWarning);
      try {
        const shell = shServer("no-p", `case "$1" in -p) echo "illegal option -p" >&2; exit 2;; esac; exec /bin/sh "$@"`);
        const t = transport({ command: "sh", args: ["-c", "sleep 30"] }, undefined, shell);
        await t.start();
        groups.push(t.pid!);
        expect(await waitFor(() => watchers(t.pid!).length === 1, 3_000)).toBe(true);
        await new Promise((resolve) => setTimeout(resolve, 300));
        expect(warnings).toEqual([]);
      } finally {
        process.off("warning", onWarning);
      }
    },
    SLOW,
  );

  test(
    "with no shell for the watcher, the server still runs, with one warning that says why",
    async () => {
      const warnings: string[] = [];
      const onWarning = (warning: Error) => warnings.push(warning.message);
      process.on("warning", onWarning);
      try {
        const missing = join(dir, "no-such-shell");
        const servers = [0, 1].map(() => transport({ command: "sh", args: ["-c", "sleep 30"] }, undefined, missing));
        for (const t of servers) await t.start();
        await new Promise((resolve) => setTimeout(resolve, 500));
        expect(servers.every((t) => childAlive(t.pid!))).toBe(true);
        expect(warnings).toHaveLength(1);
        expect(warnings[0]).toStartWith("a stdio MCP server may outlive this process if it crashes: its watcher didn't start (");
        expect(warnings[0]).toContain("no-such-shell");

        forgetWatchWarning();
        const failing = shServer("fails", "exit 2");
        const t = transport({ command: "sh", args: ["-c", "sleep 30"] }, undefined, failing);
        await t.start();
        expect(await waitFor(() => warnings.length === 2, 3_000)).toBe(true);
        expect(childAlive(t.pid!)).toBe(true);
        expect(warnings[1]).toBe(
          `a stdio MCP server may outlive this process if it crashes: its watcher exited (code 2); is ${failing} a POSIX shell?`,
        );
      } finally {
        process.off("warning", onWarning);
      }
    },
    SLOW,
  );
});
