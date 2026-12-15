/**
 * `RunServers`, the MCP servers one segment of a run opens on first use: an interrupt or a stop
 * ends a call's wait on its server's open, and the open goes on for the run's other uses; every
 * error names the server's key, never its label; and an agent start or a stand-in's call that
 * finds a failed open reads that failure again for the rest of the segment. A server in a tool
 * set is claimed as a top-level one is, and opens only as its key's holder. Over the fake server
 * in `tests/fixtures/mcp/`.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { isReportedToolError, modelText } from "../../src/tools/errors.ts";
import {
  McpCallCancelled,
  McpCallInterrupted,
  McpConnectError,
  McpInvalidRequestError,
  type McpServer,
  McpServerClosed,
  mcpServer,
  McpToolError,
  canonicalListing,
  listingDigest,
  type MemberGroup,
  NO_LISTINGS,
  RunServers,
  withListing,
} from "../../src/tools/mcp.ts";
import { FunctionTool, type RecordedTool } from "../../src/tools/function_tools.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import { expectClosed, killMarkers, pids, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";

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

const ECHO: RecordedTool = {
  name: "echo",
  description: "Echo.",
  parameters: { type: "object", properties: { text: { type: "string" } } },
  resumable: false,
  background: null,
};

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

/** A spec for the fake server's tool `name`, which takes no arguments. */
function bare(name: string): RecordedTool {
  return { name, description: name, parameters: { type: "object", properties: {} }, resumable: false, background: null };
}

test("a server's listing is reused under its version and filter, and a new version or filter has none", () => {
  const opts = (version: string | undefined, deny: string[] = []) => ({ command: "never-started", label: "x", version, tools: { deny } });
  const servers = new RunServers([["gh", mcpServer(opts("v1", ["merge"]))]], "run-test");
  const { digest, tools } = canonicalListing([ECHO]);
  expect(servers.listing("gh")).toBeNull();
  const listing = { group: "gh", source: "mcp", version: "v1", allow: null, deny: ["merge"], digest, tools } as const;
  servers.noteListing(listing);
  expect(servers.listing("gh")).toEqual({ digest, tools: [ECHO], refused: [] });
  expect(servers.listed("gh", "mcp", digest)).toEqual({ tools: [ECHO], refused: [] });
  expect(servers.listed("gh", "host", digest)).toBeNull();
  expect(servers.listing("absent")).toBeNull();
  const held = withListing(NO_LISTINGS, listing);
  expect(new RunServers([["gh", mcpServer(opts("v1", ["merge"]))]], "run-test", held).listing("gh")).toEqual({ digest, tools: [ECHO], refused: [] });
  for (const other of [opts("v2", ["merge"]), opts(undefined, ["merge"]), opts("v1")]) {
    const next = new RunServers([["gh", mcpServer(other)]], "run-test", held);
    expect(next.listing("gh")).toBeNull();
    expect(next.listed("gh", "mcp", digest)).toEqual({ tools: [ECHO], refused: [] });
  }
  // A set's member goes by the same key, wherever its set is.
  const inSet = (other: ReturnType<typeof opts>) => new RunServers([], "run-test", held, [member("mcp", "gh", mcpServer(other))]);
  expect(inSet(opts("v1", ["merge"])).reuseKey("gh")).toEqual({ group: "gh", version: "v1", allow: null, deny: ["merge"] });
  expect(inSet(opts("v1", ["merge"])).listing("gh")).toEqual({ digest, tools: [ECHO], refused: [] });
  for (const other of [opts("v2", ["merge"]), opts(undefined, ["merge"]), opts("v1")]) expect(inSet(other).listing("gh")).toBeNull();
  const allowed = member("mcp", "gh", mcpServer({ command: "never-started", tools: { allow: ["echo"] } }));
  expect(new RunServers([], "run-test", held, [allowed]).reuseKey("gh")).toEqual({ group: "gh", version: null, allow: ["echo"], deny: null });
});

test("a listing's digest is the SHA-256 of its tools as the log writes them, so 1 and 1.0 hash alike", () => {
  const one = { ...ECHO, parameters: { type: "object", maximum: 1 } };
  const { digest, tools } = canonicalListing([one]);
  expect(digest).toMatch(/^[0-9a-f]{64}$/);
  expect(digest).toBe(listingDigest([one]));
  expect(digest).toBe(listingDigest(tools));
  expect(digest).not.toBe(listingDigest([ECHO]));
  expect(Object.isFrozen(tools[0])).toBe(true);
});

/** A fresh marker file the fake server appends its pid to; `afterEach` kills what it lists. */
function marker(): string {
  const file = join(dir, `marker-${markers.length}`);
  markers.push(file);
  return file;
}

test(
  "a server that doesn't start names its key, never its label: its open, its listing and a stand-in's call",
  async () => {
    const server = mcpServer({ command: join(dir, "no-such-command"), label: "LABEL_MARKER" });
    const servers = new RunServers([["fake", server]], "run-test");
    try {
      const errors = [
        await rejection(servers.open("fake")),
        await rejection(servers.list("fake")),
        await rejection(new ToolSet({ fake: servers.tools("fake", [ECHO]) }).invoke("echo", { text: "x" })),
      ];
      for (const error of errors) {
        expect(error).toBeInstanceOf(McpConnectError);
        expect(error.message).toStartWith("MCP server 'fake' didn't start: ");
        expect(modelText(error)).toBe("MCP server 'fake' didn't start (McpConnectError)");
        expect(`${error.message} ${error.stack}`).not.toContain("LABEL_MARKER");
      }
    } finally {
      await servers.close();
    }
  },
  SLOW,
);

test(
  "a stand-in's call that fails once its server started names the key, never the label",
  async () => {
    const file = marker();
    const server = mcpServer({ ...stdioOptions("--marker", file), label: "LABEL_MARKER" });
    const servers = new RunServers([["fake", server]], "run-test");
    try {
      const tools = new ToolSet({ fake: servers.tools("fake", [bare("bad_request"), bare("exit_loudly")]) });
      const refused = await rejection(tools.invoke("bad_request", {}));
      expect(refused).toBeInstanceOf(McpInvalidRequestError);
      expect(refused.message).toBe("MCP server 'fake' tool 'bad_request': bad params (code -32602)");
      const died = await rejection(tools.invoke("exit_loudly", {}));
      expect(died).toBeInstanceOf(McpServerClosed);
      expect(died.message).toStartWith("MCP server 'fake' exited (code 3) during tool 'exit_loudly'\nserver stderr:\n");
      expect(modelText(died)).toBe("MCP server 'fake' stopped (McpServerClosed)");
      expect(`${died.message} ${died.stack}`).not.toContain("LABEL_MARKER");
    } finally {
      await servers.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

test(
  "a server whose label holds one of its secrets is named by its key, though the scrub changed the label in its errors",
  async () => {
    const file = marker();
    const server = mcpServer({ ...stdioOptions("--marker", file), label: "postgres-mcp", env: { PGUSER: "postgres" } });
    const down = mcpServer({ command: join(dir, "no-such-command"), label: "postgres-mcp", env: { PGUSER: "postgres" } });
    const servers = new RunServers(
      [
        ["db", server],
        ["down", down],
      ],
      "run-test",
    );
    try {
      const refused = await rejection(new ToolSet({ db: servers.tools("db", [bare("bad_request")]) }).invoke("bad_request", {}));
      expect(refused.message).toBe("MCP server 'db' tool 'bad_request': bad params (code -32602)");
      const failed = await rejection(servers.list("down"));
      expect(failed.message).toStartWith("MCP server 'down' didn't start: ");
      expect(modelText(failed)).toBe("MCP server 'down' didn't start (McpConnectError)");
      for (const error of [refused, failed]) expect(`${modelText(error)} ${error.stack}`).not.toContain("-mcp'");
    } finally {
      await servers.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

test(
  "a server the host closed during the segment fails a stand-in's call and a TOOL node's open as stopped, naming the key",
  async () => {
    const file = marker();
    const server = mcpServer({ ...stdioOptions("--marker", file), label: "LABEL_MARKER" });
    const servers = new RunServers([["fake", server]], "run-test");
    try {
      const tools = new ToolSet({ fake: servers.tools("fake", [ECHO]) });
      expect(await tools.invoke("echo", { text: "hi" })).toBe("hi");
      await server.close();
      const call = await rejection(tools.invoke("echo", { text: "hi" }));
      // A TOOL node reads the tools of the server `open` gives, and names the key itself.
      const open = servers.keyed("fake", await rejection(servers.open("fake").then((opened) => opened.tools))) as Error;
      for (const error of [call, open]) {
        expect(error).toBeInstanceOf(McpServerClosed);
        expect(isReportedToolError(error)).toBe(true);
        expect(error.message).toBe("MCP server 'fake' is not open");
        expect(modelText(error)).toBe("MCP server 'fake' stopped (McpServerClosed)");
        expect(error.stack ?? "").not.toContain("LABEL_MARKER");
      }
    } finally {
      await servers.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

test("a renamed error is a real error of its class", () => {
  const servers = new RunServers([["fake", mcpServer({ command: "/x/LABEL" })]], "run-test");
  const renamed = servers.keyed("fake", new McpConnectError("MCP server 'LABEL' didn't start: x")) as Error;
  expect(renamed).toBeInstanceOf(McpConnectError);
  expect(renamed.message).toBe("MCP server 'fake' didn't start: x");
  expect(Object.prototype.toString.call(renamed)).toBe("[object Error]");
});

test(
  "one server under two keys starts once, and each key's use of its failure names that key",
  async () => {
    const file = marker();
    const server = mcpServer({ ...stdioOptions("--marker", file, "--stderr", "boom"), label: "LABEL_MARKER" });
    const servers = new RunServers([["one", server], ["two", server]], "run-test");
    try {
      const [one, two] = await Promise.all([rejection(servers.list("one")), rejection(servers.list("two"))]);
      expect(pids(file)).toHaveLength(1);
      expect([modelText(one), modelText(two)]).toEqual([
        "MCP server 'one' didn't start (McpConnectError)",
        "MCP server 'two' didn't start (McpConnectError)",
      ]);
      expect(one.message).toStartWith("MCP server 'one' didn't start: ");
      expect(two.message).toBe(`MCP server 'two'${one.message.slice("MCP server 'one'".length)}`);
      expect(one.cause).toBe(two.cause);
    } finally {
      await servers.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

test(
  "agent starts and stand-ins remember a failed open for the segment; a TOOL node's open and the next segment start the server again",
  async () => {
    const file = marker();
    const server = mcpServer({ ...stdioOptions("--marker", file, "--stderr", "boom"), label: "bad" });
    const servers = new RunServers([["bad", server]], "run-test");
    try {
      const first = await rejection(servers.list("bad"));
      const second = await rejection(servers.list("bad"));
      const call = await rejection(new ToolSet({ bad: servers.tools("bad", [ECHO]) }).invoke("echo", { text: "x" }));
      expect(pids(file)).toHaveLength(1);
      expect(first).toBeInstanceOf(McpConnectError);
      expect([second.message, call.message]).toEqual([first.message, first.message]);
      // A TOOL node's open neither reads nor writes the memory.
      expect(await rejection(servers.open("bad"))).toBeInstanceOf(McpConnectError);
      expect(pids(file)).toHaveLength(2);
      expect((await rejection(servers.list("bad"))).message).toBe(first.message);
      expect(pids(file)).toHaveLength(2);
    } finally {
      await servers.close();
    }
    const next = new RunServers([["bad", server]], "run-test");
    try {
      expect(await rejection(next.list("bad"))).toBeInstanceOf(McpConnectError);
      expect(pids(file)).toHaveLength(3);
    } finally {
      await next.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

test(
  "an open its signal aborted isn't remembered: the next open starts the server, and its failure is",
  async () => {
    const file = marker();
    // Its first start hangs until the abort, however long the process takes to begin; its second fails at once.
    const options = stdioOptions("--marker", file, "--hang", "--restart", "fail");
    const server = mcpServer({ ...options, label: "hang", connectTimeout: 25 });
    const servers = new RunServers([["hang", server]], "run-test");
    try {
      const cut = new AbortController();
      const first = rejection(servers.open("hang", cut.signal, { remember: true }));
      expect(await waitFor(() => pids(file).length === 1, 20_000)).toBe(true);
      const reason = new Error("stopped");
      cut.abort(reason);
      expect(await first).toBe(reason);
      const late = await rejection(servers.open("hang", undefined, { remember: true }));
      expect(late).toBeInstanceOf(McpConnectError);
      expect(late.message).toContain("can't start again");
      expect(pids(file)).toHaveLength(2);
      expect((await rejection(servers.list("hang"))).message).toBe(late.message);
      expect(pids(file)).toHaveLength(2);
    } finally {
      await servers.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);

/** A member of the set `place` under `key`, its key's holder and not the host's, unless `rest` says otherwise. */
function member(place: string, key: string, group: MemberGroup["group"], rest: Partial<MemberGroup> = {}): MemberGroup {
  return { key, place, group, holder: true, hostOpened: false, ...rest };
}

test(
  "every unopened server the call passes is claimed, and only a key's holder opens, at its place",
  async () => {
    const passed = (label: string) => {
      const file = marker();
      return { file, server: mcpServer({ ...stdioOptions("--marker", file), label }) };
    };
    const [top, first, second, lone] = [passed("top"), passed("first"), passed("second"), passed("lone")];
    const members = [
      member("mcp", "gh", first.server, { holder: false }),
      member("mcp", "lone", lone.server),
      member("other", "lone", second.server, { holder: false }),
    ];
    const servers = new RunServers([["gh", top.server]], "run-test", NO_LISTINGS, members);
    try {
      expect(servers.claim()).toBeNull();
      for (const { server } of [top, first, second, lone]) expect(server.claimForRun("another-run")).toBe("given");
      expect([servers.keys, servers.place("gh"), servers.place("lone"), servers.place("mcp")]).toEqual([["gh", "lone"], null, "mcp", undefined]);
      expect((await servers.list("gh")).tools.length).toBeGreaterThan(20);
      expect((await servers.open("lone")).label).toBe("lone");
      expect([top, first, second, lone].map(({ file }) => pids(file).length)).toEqual([1, 0, 0, 1]);
    } finally {
      await servers.close();
    }
    for (const { server, file } of [top, first, second, lone]) {
      await expectClosed(server, file);
      expect(server.claimForRun("another-run")).toBeNull();
    }
  },
  SLOW,
);

test("a claim another run holds releases the rest, and names the member's set", () => {
  const [mine, theirs] = [mcpServer({ command: "/x/mine" }), mcpServer({ command: "/x/theirs" })];
  theirs.claimForRun("another-run");
  const servers = new RunServers([["mine", mine]], "run-test", NO_LISTINGS, [member("mcp", "theirs", theirs, { holder: false })]);
  expect(servers.claim()).toEqual({ key: "theirs", place: "mcp", why: "given" });
  expect(mine.claimForRun("another-run")).toBeNull();
});

test(
  "a member the host opened is used as it is: never claimed, opened or closed, and its errors name its key",
  async () => {
    const file = marker();
    const server = await mcpServer({ ...stdioOptions("--marker", file), label: "LABEL_MARKER" }).open();
    try {
      const servers = new RunServers([], "run-test", NO_LISTINGS, [member("mcp", "gh", server, { hostOpened: true })]);
      expect(servers.claim()).toBeNull();
      // Nor when it isn't its key's holder.
      const shadowed = [member("mcp", "gh", server, { hostOpened: true, holder: false })];
      const other = new RunServers([["gh", mcpServer({ command: "never-started" })]], "run-test", NO_LISTINGS, shadowed);
      expect(other.claim()).toBeNull();
      await other.close();
      expect([server.isOpen, server.openedByRun]).toEqual([true, false]);
      const { tools: specs } = await servers.list("gh");
      expect(specs.map(({ name }) => name).slice(0, 2)).toEqual(["echo", "add"]);
      const tools = new ToolSet({ gh: servers.tools("gh", [ECHO, bare("bad_request")]) });
      expect(await tools.invoke("echo", { text: "hi" })).toBe("hi");
      expect((await rejection(tools.invoke("bad_request", {}))).message).toBe("MCP server 'gh' tool 'bad_request': bad params (code -32602)");
      await servers.close();
      expect([server.isOpen, pids(file).length]).toEqual([true, 1]);
      // Closed by its host, it lists nothing, and is never started again.
      await server.close();
      const closed = await rejection(servers.list("gh"));
      expect(closed).toBeInstanceOf(McpServerClosed);
      expect(closed.message).toStartWith("MCP server 'gh' ");
      expect(pids(file)).toHaveLength(1);
    } finally {
      await server.close();
    }
  },
  SLOW,
);

test("an array in a set holds its key as a server does, and is never claimed, opened or listed as one", async () => {
  const read = new FunctionTool({ name: "read", description: "Read.", parametersJsonSchema: { type: "object" }, execute: () => "" });
  const hidden = mcpServer({ command: "/never/started" });
  const members = [member("mcp", "notes", [read]), member("other", "notes", hidden, { holder: false })];
  const servers = new RunServers([], "run-test", NO_LISTINGS, members);
  expect([servers.keys, servers.place("notes"), servers.source("notes"), servers.source("none")]).toEqual([["notes"], "mcp", "host", null]);
  expect([servers.hostTools("notes"), servers.hostTools("none")]).toEqual([[read], []]);
  expect([servers.members("mcp"), servers.members("other")]).toEqual([[members[0]!], [members[1]!]]);
  expect([servers.listing("notes"), servers.reuseKey("notes")]).toEqual([null, { group: "notes", version: null, allow: null, deny: null }]);
  // The server its key doesn't name is claimed all the same, and never opens.
  expect(servers.claim()).toBeNull();
  expect(hidden.claimForRun("another-run")).toBe("given");
  for (const use of [servers.open("notes"), servers.list("notes")]) {
    expect((await rejection(use)).message).toBe("no MCP server 'notes' opens on first use");
  }
  const error = new Error("as it is");
  expect(servers.keyed("notes", error)).toBe(error);
  await servers.close();
});

test("stand-ins for a place their key's holder isn't at never reach it", async () => {
  const server = mcpServer({ command: "/never/started", concurrencySafe: true });
  const servers = new RunServers([], "run-test", NO_LISTINGS, [member("other", "gh", server)]);
  for (const [place, safe] of [["other", true], ["mcp", false], [null, false]] as const) {
    const [echo] = servers.tools("gh", [ECHO], { place });
    expect(echo!.isConcurrencySafe !== null).toBe(safe);
    if (safe) continue;
    expect((await rejection(new ToolSet({ gh: [echo!] }).invoke("echo", { text: "x" }))).message).toBe("no MCP server 'gh' opens on first use");
  }
});
