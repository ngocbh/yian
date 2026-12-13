/**
 * Helpers for tests that run the fake MCP server in `tests/fixtures/mcp/`. They import no
 * `bun:test`, so they also run built on Node.
 */

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { type AddressInfo, createServer } from "node:net";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { tool } from "../../src/tools/function_tools.ts";
import { mcpServer } from "../../src/tools/mcp.ts";
import { toolGroups, type ToolGroups } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { testNode } from "./test_node.ts";

// Built, this file runs as `dist/tests/helpers/mcp_helpers.js`, one directory deeper.
const BUILT = import.meta.url.endsWith(".js");
/** The package root. */
export const ROOT = fileURLToPath(new URL(BUILT ? "../../../" : "../../", import.meta.url));
const FAKE_SOURCE = join(ROOT, "tests", "fixtures", "mcp", "fake_server.ts");
const FAKE_BUILT = join(ROOT, "dist", "tests", "fixtures", "mcp", "fake_server.js");

/** The fake server script: the source on Bun, the built file on Node. */
export const FAKE = BUILT ? FAKE_BUILT : FAKE_SOURCE;

/** The Node binary named by `YIAN_TEST_NODE`, checked against the built tools entry. */
export const NODE = testNode(join(ROOT, "dist", "src", "tools", "index.js"));

/** The command and arguments that start the fake server over stdio with `flags`. */
export function stdioOptions(...flags: string[]): { command: string; args: string[] } {
  // Without `--no-install`, Bun may try to install the fixture's imports from the network.
  const runtimeFlags = process.versions.bun === undefined ? [] : ["--no-install"];
  return { command: process.execPath, args: [...runtimeFlags, FAKE, ...flags] };
}

/** The command and arguments that start `named_server.ts` over stdio, its tools named `tools`. */
export function namedOptions(...tools: string[]): { command: string; args: string[] } {
  const runtimeFlags = process.versions.bun === undefined ? [] : ["--no-install"];
  const named = join(ROOT, BUILT ? "dist" : "", "tests", "fixtures", "mcp", BUILT ? "named_server.js" : "named_server.ts");
  return { command: process.execPath, args: [...runtimeFlags, named, ...tools] };
}

/** A tool set from another copy of yian: the brand, and `members` as they are, which this copy hasn't checked. */
export function foreignSet(members: Record<string, unknown>): ToolGroups {
  return Object.defineProperty({ members }, Symbol.for("yian.tool_groups"), { value: true }) as unknown as ToolGroups;
}

/** Sets from another copy of yian that this one refuses, each with the class and text of its error. */
export function badForeignSets(): [ToolGroups, typeof TypeError | typeof RangeError, string][] {
  const server = () => mcpServer({ command: "/never/started", label: "SECRET-LABEL" });
  const read = tool({ name: "read", description: "Read.", parameters: { type: "object" }, execute: () => "" });
  const got = `toolGroups["fake"]: a tool set's member must be an MCP server or an array of FunctionTools, got `;
  return [
    [foreignSet({ fake: [read, "a kind of tool a later yian takes"] }), TypeError, 'toolGroups["fake"][1] must be a FunctionTool, got string'],
    [foreignSet({ fake: { later: [read] } }), TypeError, `${got}Object`],
    [foreignSet({ fake: read }), TypeError, `${got}FunctionTool`],
    [foreignSet({ fake: null }), TypeError, `${got}object`],
    [foreignSet({ fake: toolGroups({ fake: server() }) }), TypeError, `toolGroups["fake"]: a tool set can't hold another set`],
    // Whether or not the flow names it.
    [
      foreignSet({ fake: server(), take: server() }),
      RangeError,
      'toolGroups["take"]: the name is reserved by yian: an engine built-in; reach it with `call: take`',
    ],
  ];
}

/** A TCP port on 127.0.0.1 that was free a moment ago. */
export function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address() as AddressInfo;
      server.close(() => resolve(port));
    });
  });
}

/** Whether process `pid` exists and is not a zombie. */
export function childAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EPERM") return true;
    if ((error as NodeJS.ErrnoException).code === "ESRCH") return false;
    throw error;
  }
  // A zombie still answers signal 0; only its parent can reap it.
  const stat = spawnSync("ps", ["-o", "stat=", "-p", String(pid)], { encoding: "utf8" }).stdout.trim();
  return stat !== "" && !stat.startsWith("Z");
}

/** The pids listed in a marker or grandchild file, one per line; a missing file lists none. */
export function pids(file: string): number[] {
  if (!existsSync(file)) return [];
  return readFileSync(file, "utf8")
    .split("\n")
    .filter((line) => /^\d+$/.test(line.trim()))
    .map(Number);
}

/** Poll `predicate` every 20 ms for up to `ms`; return whether it became true. */
export async function waitFor(predicate: () => boolean | Promise<boolean>, ms: number): Promise<boolean> {
  const deadline = Date.now() + ms;
  for (;;) {
    if (await predicate()) return true;
    if (Date.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

/** The `ps` lines of running fake servers, from the source or the built file. */
export function strayProcesses(): string[] {
  const listing = spawnSync("ps", ["-eo", "pid,command"], { encoding: "utf8" }).stdout;
  return listing.split("\n").filter((line) => line.includes(FAKE_SOURCE) || line.includes(FAKE_BUILT));
}

/**
 * An environment holding `vars` and only the credential store in `dir`, so no host variable or
 * login decides a row.
 */
export function hostEnv(dir: string, vars: Readonly<Record<string, string>> = {}): (name: string) => string | undefined {
  const all = new Map(Object.entries({ YIAN_AUTH_FILE: join(dir, "auth.json"), ...vars }));
  return (name) => all.get(name);
}

/** Assert the server closed and every process listed in `file` (if given) gone. */
export async function expectClosed(server: { readonly isOpen: boolean }, file?: string): Promise<void> {
  assert.equal(server.isOpen, false);
  if (file !== undefined) {
    for (const pid of pids(file)) {
      assert.ok(await waitFor(() => !childAlive(pid), 5_000), `pid ${pid} is still running`);
    }
  }
}

/** Servers a test opened, to close in `afterEach`. */
export interface ServerTracker {
  /** Remember `server` and return it. */
  track<T extends { close(): Promise<void> }>(server: T): T;
  /** Close every server remembered since the last call. */
  closeAll(): Promise<void>;
}

/** A new {@link ServerTracker}. */
export function trackServers(): ServerTracker {
  const open: { close(): Promise<void> }[] = [];
  return {
    track(server) {
      open.push(server);
      return server;
    },
    async closeAll() {
      await Promise.all(open.splice(0).map((server) => server.close()));
    },
  };
}

/** SIGKILL every pid listed in `files`, ignoring pids already gone. */
export function killMarkers(files: Iterable<string>): void {
  for (const file of files) {
    for (const pid of pids(file)) {
      try {
        process.kill(pid, "SIGKILL");
      } catch {
        // Already gone.
      }
    }
  }
}

/**
 * Each JSON record of the log at `log` without the host-only fields that may name a server's
 * command path or cwd: a `tools_offered` `left_out` entry's `error`, a `tool_result`'s `detail`, a TOOL node's
 * failed attempt's `error.message`, and a node failure's `message` with its `traceback`, whose
 * first line is that message.
 */
export function withoutHostOnlyFields(log: string): unknown[] {
  const strip = (value: unknown): unknown => {
    if (Array.isArray(value)) return value.map(strip);
    if (value === null || typeof value !== "object") return value;
    const record = { ...(value as Record<string, unknown>) };
    if (record["kind"] === "tools_offered") for (const left of record["left_out"] as JsonObject[]) delete left["error"];
    if (record["kind"] === "tool_result") delete record["detail"];
    if (record["kind"] === "tool_attempt" && record["event"] === "failed") {
      record["error"] = { ...(record["error"] as Record<string, unknown>), message: null };
    }
    if ("node_id" in record && "traceback" in record) {
      delete record["message"];
      delete record["traceback"];
    }
    return Object.fromEntries(Object.entries(record).map(([key, item]) => [key, strip(item)]));
  };
  return readFileSync(log, "utf8")
    .split("\n")
    .filter((text) => text !== "")
    .map((text) => strip(JSON.parse(text)));
}

/** Every key of every object in `value`, at any depth. */
export function keysOf(value: unknown, into = new Set<string>()): Set<string> {
  if (Array.isArray(value)) for (const item of value) keysOf(item, into);
  else if (value !== null && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      into.add(key);
      keysOf(item, into);
    }
  }
  return into;
}
