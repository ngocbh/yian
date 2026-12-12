/**
 * `RunServers`, the MCP servers one segment of a run opens on first use: an interrupt or a stop
 * ends a call's wait on its server's open, and the open goes on for the run's other uses. Over the
 * fake server in `tests/fixtures/mcp/`.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { McpCallCancelled, McpCallInterrupted, mcpServer, McpToolError, RunServers, type ServerToolSpec } from "../../src/tools/mcp.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import { expectClosed, killMarkers, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";

const SLOW = 30_000;
const markers: string[] = [];
let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-mcp-run-servers-"));
});

afterEach(() => {
  killMarkers(markers.splice(0));
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

const ECHO: ServerToolSpec = { name: "echo", description: "Echo.", parameters: { type: "object", properties: { text: { type: "string" } } } };

/** A server that never finishes starting, its pid in a fresh marker file, and the segment's servers holding it. */
function hanging() {
  const file = join(dir, `hang-${markers.length}`);
  markers.push(file);
  const server = mcpServer({ ...stdioOptions("--marker", file, "--hang"), label: "hang", connectTimeout: 25 });
  const servers = new RunServers([["hang", server]], "run-test");
  return { file, server, servers, tools: new ToolSet({ hang: servers.tools("hang", [ECHO]) }) };
}

/** The error `promise` rejects with; fails the test when it resolves. */
async function rejection(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

for (const [what, kind, text] of [
  ["an interrupt", McpCallInterrupted, "MCP call to 'echo' not sent: interrupted by the user."],
  ["a stop", McpCallCancelled, "MCP call to 'echo' cancelled by a run stop"],
] as const) {
  test(
    `${what} ends a call's wait on its server's open, and the open goes on for the run's other uses`,
    async () => {
      const { file, server, servers, tools } = hanging();
      const cut = new AbortController();
      const options = what === "a stop" ? { signal: cut.signal } : { interrupted: cut.signal };
      const call = rejection(tools.invoke({ group: "hang", name: "echo" }, { text: "x" }, options));
      expect(await waitFor(() => existsSync(file), 20_000)).toBe(true);
      let other = "waiting";
      servers.open("hang").then(
        () => (other = "opened"),
        () => (other = "failed"),
      );
      const began = performance.now();
      cut.abort();
      const error = await call;
      expect(error).toBeInstanceOf(kind);
      expect(error.message).toStartWith(text);
      expect(performance.now() - began).toBeLessThan(2000);
      expect(other).toBe("waiting");
      await servers.close();
      expect(await waitFor(() => other === "failed", 5000)).toBe(true);
      await expectClosed(server, file);
    },
    SLOW,
  );
}

for (const [what, flags, filter] of [
  ["doesn't list", ["--only", "calls"], {}],
  ["denies", [], { deny: ["echo"] }],
] as const) {
  test(
    `a stand-in whose live server ${what} its tool reads that the key's server doesn't offer it now, and sends nothing`,
    async () => {
      const file = join(dir, `marker-${markers.length}`);
      markers.push(file);
      const server = mcpServer({ ...stdioOptions("--marker", file, ...flags), label: "LABEL_MARKER", tools: filter });
      const servers = new RunServers([["fake", server]], "run-test");
      try {
        const error = await rejection(new ToolSet({ fake: servers.tools("fake", [ECHO]) }).invoke("echo", { text: "x" }));
        expect(error).toBeInstanceOf(McpToolError);
        expect(error.message).toBe("MCP server 'fake' doesn't offer the tool 'echo' now");
        const live = (await servers.open("fake")).tools;
        expect(live.map((tool) => tool.name)).not.toContain("echo");
        expect(await new ToolSet({ fake: live }).invoke("calls", {})).toEqual({ result: 0 });
      } finally {
        await servers.close();
      }
      await expectClosed(server, file);
    },
    SLOW,
  );
}
