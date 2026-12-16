/**
 * Reading `mcpServers` files into unopened MCP servers (`cli/mcp_config.ts`): the accepted and
 * refused entries, their warnings (collected through the `warn` option) and the user config path;
 * and what it says of the servers a run's agents didn't get. A value path quotes its key as JSON
 * (`env["A"]`).
 */

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import os, { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import { leftOutServers, loadMcpConfig, McpConfigError, userMcpConfig } from "../../src/cli/mcp_config.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { LEFT_OUT_REASONS } from "../../src/nodes/contracts.ts";
import { runFlow } from "../../src/run.ts";
import type { LiveChannel } from "../../src/runtime/live.ts";
import { MemoryRunLog, NodeStepRecord } from "../../src/runtime/log.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { McpServer, mcpServer, type McpServerSpec } from "../../src/tools/mcp.ts";
import { type ToolEntry, toolGroups } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import type { Value } from "../../src/typesys/values.ts";
import { namedOptions } from "../helpers/mcp_helpers.ts";
import { NO_ENV, serving, textReply } from "../helpers/run_state_fixtures.ts";
import { testNode } from "../helpers/test_node.ts";

let tmp: string;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-cli-mcp-config-"));
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** An `Env` reading only `vars`. */
function envOf(vars: Record<string, string>): Env {
  return (name) => (Object.hasOwn(vars, name) ? vars[name] : undefined);
}

/** Write `{"mcpServers": servers}` to `name` in the temp dir; return its path. */
function write(name: string, servers: unknown): string {
  const path = join(tmp, name);
  writeFileSync(path, JSON.stringify({ mcpServers: servers }));
  return path;
}

/** The checked options a server was built with. */
function spec(server: McpServer | undefined): McpServerSpec {
  return (server as unknown as { spec: McpServerSpec }).spec;
}

/** The servers `loadMcpConfig` builds, once. */
const load = (...args: Parameters<typeof loadMcpConfig>) => loadMcpConfig(...args)();

/** Return the `McpConfigError` `loadMcpConfig` throws. */
function loadError(
  paths: readonly string[],
  vars: Record<string, string> = {},
  options: { reserved?: Iterable<string>; userConfig?: string } = {},
): McpConfigError {
  try {
    loadMcpConfig(paths, envOf(vars), { ...options, warn: () => {} });
  } catch (error) {
    expect(error).toBeInstanceOf(McpConfigError);
    return error as McpConfigError;
  }
  throw new Error("loadMcpConfig didn't throw");
}

test("user config is under the home yian directory", () => {
  expect(userMcpConfig(envOf({ HOME: "/home/me" }))).toBe(join("/home/me", ".yian", "mcp.json"));
});

test.each<Record<string, string>>([{}, { HOME: "" }])("userMcpConfig falls back to the account's home (%j)", (vars) => {
  expect(userMcpConfig(envOf(vars))).toBe(join(os.userInfo().homedir, ".yian", "mcp.json"));
});

test.skipIf(process.platform === "win32")("a pipe or a device is refused, the user's own config or not, without a wait", () => {
  const fifo = join(tmp, "fifo.json");
  execFileSync("mkfifo", ["-m", "600", fifo]);
  for (const [path, options] of [[fifo, {}], [fifo, { userConfig: fifo }], ["/dev/zero", {}]] as const) {
    expect(loadError([path], {}, options).message).toBe(`${path}: can't read the MCP config: not a regular file`);
  }
}, 10_000);

describe.skipIf(process.platform === "win32")("the user config's owner and mode", () => {
  const servers = { files: { command: "npx" } };

  test("a user config others may write is refused, naming the fix; one they may only read is read", () => {
    const path = write("mcp.json", servers);
    for (const mode of [0o620, 0o602, 0o666]) {
      chmodSync(path, mode);
      expect(loadError([path], {}, { userConfig: path }).message).toBe(
        `${path}: the MCP config can be changed by other users, and its commands run as you; fix it with: chmod go-w ${path}`,
      );
    }
    for (const mode of [0o600, 0o644, 0o444, 0o755]) {
      chmodSync(path, mode);
      expect(Object.keys(load([path], envOf({}), { userConfig: path }))).toEqual(["files"]);
    }
  });

  test("a user config another user owns is refused", () => {
    const path = write("mcp.json", servers);
    const uid = spyOn(process, "getuid").mockReturnValue(process.getuid!() + 1);
    try {
      expect(loadError([path], {}, { userConfig: path }).message).toBe(
        `${path}: the MCP config belongs to another user, and its commands would run as you; keep your own copy`,
      );
    } finally {
      uid.mockRestore();
    }
  });

  test("a symlinked user config is checked at its target", () => {
    const target = write("dotfiles.json", servers);
    const path = join(tmp, "mcp.json");
    symlinkSync(target, path);
    expect(Object.keys(load([path], envOf({}), { userConfig: path }))).toEqual(["files"]);
    chmodSync(target, 0o666);
    expect(loadError([path], {}, { userConfig: path }).message).toStartWith(`${path}: the MCP config can be changed by other users`);
  });

  test("an --mcp-config file is read whatever its owner and mode", () => {
    const user = write("mcp.json", servers);
    const flag = write("flag.json", { other: { command: "npx" } });
    chmodSync(flag, 0o666);
    expect(Object.keys(load([user, flag], envOf({}), { userConfig: user }))).toEqual(["files", "other"]);
  });
});

test("stdio entry expands env and keeps args", () => {
  const path = write("mcp.json", {
    files: { type: "stdio", command: "npx", args: ["-y", "server-files", "."], env: { T: "${TOK}" }, cwd: "/srv" },
  });

  const servers = load([path], envOf({ TOK: "abc" }));

  expect(Object.keys(servers)).toEqual(["files"]);
  const server = servers.files;
  expect(server).toBeInstanceOf(McpServer);
  expect(spec(server).command).toBe("npx");
  expect(spec(server).args).toEqual(["-y", "server-files", "."]);
  expect(spec(server).env).toEqual({ T: "abc" });
  expect(spec(server).cwd).toBe("/srv");
  expect(spec(server).url).toBeUndefined();
  expect(server!.label).toBe("files");
  expect(server!.isOpen).toBe(false);
});

test.each(["http", "streamable-http"])("test_http_entry_expands_headers (%s)", (kind) => {
  const path = write("mcp.json", {
    remote: { type: kind, url: "https://tools.example.com/mcp", headers: { Authorization: "Bearer ${TOKEN}" } },
  });

  const server = load([path], envOf({ TOKEN: "s3cret" })).remote;

  expect(spec(server).url).toBe("https://tools.example.com/mcp");
  expect(spec(server).headers).toEqual({ Authorization: "Bearer s3cret" });
  expect(spec(server).command).toBeUndefined();
  expect(server!.label).toBe("remote");
});

test("sse type is rejected", () => {
  const path = write("mcp.json", { old: { type: "sse", url: "https://x.example.com/sse" } });

  const error = loadError([path]);

  expect(error.message).toContain("the SSE transport isn't supported; use streamable HTTP");
  expect(error.message).toContain(path);
  expect(error.message).toContain("'old'");
});

test.each([
  [
    { type: "websocket", url: "https://x.example.com" },
    "'type' must be one of stdio, http, streamable-http; got 'websocket'",
  ],
  [{ type: "stdio", url: "https://x.example.com" }, "'type' 'stdio' needs 'command', not 'url'"],
  [{ type: "http", command: "srv" }, "'type' 'http' needs 'url', not 'command'"],
  [{ type: 3, command: "srv" }, "'type' must be one of stdio, http, streamable-http; got 3"],
  [{ type: ["stdio"], command: "srv" }, `'type' must be one of stdio, http, streamable-http; got ["stdio"]`],
])("test_type_must_be_known_and_agree_with_command_or_url (%j)", (entry, reason) => {
  const path = write("mcp.json", { s: entry });

  expect(loadError([path]).message).toBe(`${path}: server 's': ${reason}`);
});

test("missing variable names file server and field", () => {
  const path = write("mcp.json", { files: { command: "srv", args: ["--key", "${MISSING}"] } });

  expect(loadError([path]).message).toBe(
    `${path}: server 'files': args[1]: \${MISSING} is not set; set it or write \${MISSING:-default}`,
  );
});

test.each([
  ["${MISSING:-d}", "d"],
  ["${SET:-d}", "v"],
  ["${MISSING:-}", ""],
  ["x${SET}y", "xvy"],
  ["a$$b", "a$b"],
  ["$${SET}", "${SET}"],
  ["cost $5", "cost $5"],
  ["plain", "plain"],
])("test_expansion_forms (%s)", (text, expected) => {
  const path = write("mcp.json", { s: { command: "srv", args: [text] } });

  const server = load([path], envOf({ SET: "v" })).s;

  expect(spec(server).args).toEqual([expected]);
});

test("expansion covers command cwd url and header values", () => {
  const path = write("mcp.json", {
    local: { command: "${BIN}/srv", cwd: "${HOME_DIR}" },
    remote: { url: "https://${HOST}/mcp", headers: { "X-Key": "${KEY}" } },
  });
  const vars = { BIN: "/opt/bin", HOME_DIR: "/home/me", HOST: "tools.example.com", KEY: "k" };

  const servers = load([path], envOf(vars));

  expect(spec(servers.local).command).toBe("/opt/bin/srv");
  expect(spec(servers.local).cwd).toBe("/home/me");
  expect(spec(servers.remote).url).toBe("https://tools.example.com/mcp");
  expect(spec(servers.remote).headers).toEqual({ "X-Key": "k" });
});

test("unterminated reference is an error", () => {
  const path = write("mcp.json", { s: { command: "srv", env: { A: "${OPEN" } } });

  expect(loadError([path], { OPEN: "x" }).message).toBe(
    `${path}: server 's': env["A"]: '\${' must start a \${VAR} or \${VAR:-default} reference;` +
      " write '$$' for a literal '$'",
  );
});

test("a reference inside a default is an error", () => {
  const path = write("mcp.json", { s: { command: "srv", args: ["${A:-${B}}"] } });

  expect(loadError([path], { B: "b" }).message).toContain("args[0]: '${' must start");
});

// Each row: a name yian reserves, or one the caller does.
test.each(["ask_user", "background_list", "mcp", "shadowed"])("the reserved server name %s is an error naming the file", (name) => {
  const first = write("first.json", { ok: { command: "srv" } });
  const second = write("second.json", { [name]: { command: "srv" } });

  const error = loadError([first, second], {}, { reserved: new Set(["shadowed"]) });

  expect(error.message).toBe(
    `${second}: server '${name}': the name is reserved (a registered tool or a yian built-in: take,` +
      " sleep, ask, ask_user, load_skill, background_list, background_wait, background_cancel, mcp); rename the server",
  );
});

test("a reserved name a later file disables is no error", () => {
  const first = write("first.json", { ask_user: { command: "srv" } });
  const second = write("second.json", { ask_user: { disabled: true } });

  expect(Object.keys(load([first, second], envOf({}), { reserved: ["ask_user"] }))).toEqual([]);
});

test("each call builds the servers anew, from what was read", () => {
  const path = write("mcp.json", { s: { command: "srv", args: ["${A}"], tools: { deny: ["push"] } } });
  const build = loadMcpConfig([path], envOf({ A: "1" }));
  rmSync(path);

  const [first, second] = [build(), build()];

  expect(second.s).not.toBe(first.s);
  expect(spec(second.s)).toEqual(spec(first.s));
  expect(spec(second.s)).toMatchObject({ command: "srv", args: ["1"], tools: { allow: null, deny: ["push"] } });
});

test("later file replaces same named server", () => {
  const first = write("a.json", { s: { command: "old", args: ["1"] }, keep: { command: "k" } });
  const second = write("b.json", { s: { url: "https://new.example.com/mcp" } });

  const servers = load([first, second], envOf({}));

  expect(Object.keys(servers).sort()).toEqual(["keep", "s"]);
  expect(spec(servers.s).url).toBe("https://new.example.com/mcp");
  expect(spec(servers.s).command).toBeUndefined();
  expect(spec(servers.s).args).toEqual([]);
});

test("later disabled entry removes server", () => {
  const first = write("a.json", { s: { command: "srv" }, keep: { command: "k" } });
  const second = write("b.json", { s: { disabled: true } });

  expect(Object.keys(load([first, second], envOf({})))).toEqual(["keep"]);
});

test("disabled entry with command is skipped", () => {
  const path = write("mcp.json", {
    off: { command: "srv", disabled: true },
    on: { command: "srv", disabled: false },
  });

  expect(Object.keys(load([path], envOf({})))).toEqual(["on"]);
});

test("unknown keys warn once each and server loads", () => {
  const path = write("mcp.json", { s: { command: "srv", timeout: 30, autoApprove: [], description: "x" } });
  const messages: string[] = [];

  const servers = load([path], envOf({}), { warn: (message) => messages.push(message) });

  expect(messages).toEqual([
    `${path}: server 's': ignoring unknown key 'timeout'`,
    `${path}: server 's': ignoring unknown key 'autoApprove'`,
    `${path}: server 's': ignoring unknown key 'description'`,
  ]);
  expect(spec(servers.s).command).toBe("srv");
});

test("unknown key warning is a user warning", () => {
  const path = write("mcp.json", { s: { command: "srv", alwaysAllow: [] } });
  const messages: string[] = [];

  load([path], envOf({}), { warn: (message) => messages.push(message) });

  expect(messages).toEqual([`${path}: server 's': ignoring unknown key 'alwaysAllow'`]);
});

test("not json names the file", () => {
  const path = join(tmp, "mcp.json");
  writeFileSync(path, "{not json");

  expect(loadError([path]).message).toBe(
    `${path}: the MCP config is not valid JSON:` +
      " Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
  );
});

test.each([
  ['{"mcpServers": {"s": {"command": "a"}, "s": {"command": "b"}}}', "a duplicate server name"],
  ['{"mcpServers": {"s": {"command": "srv", "timeout": NaN}}}', "a NaN token"],
])("%s is not valid JSON (%s)", (text) => {
  const path = join(tmp, "mcp.json");
  writeFileSync(path, text);

  expect(loadError([path]).message).toStartWith(`${path}: the MCP config is not valid JSON: `);
});

test("a file that isn't UTF-8 is not valid JSON", () => {
  const path = join(tmp, "mcp.json");
  writeFileSync(path, Buffer.from([0x7b, 0xff, 0x7d]));

  expect(loadError([path]).message).toBe(`${path}: the MCP config is not valid JSON: not UTF-8 text`);
});

// Each row is wrapped, since `test.each` spreads an array row into arguments.
test.each([[{}], [{ servers: {} }], [[]], [{ mcpServers: [] }], [{ mcpServers: "x" }]])(
  "test_missing_or_wrong_mcp_servers_names_the_file (%j)",
  (document) => {
    const path = join(tmp, "mcp.json");
    writeFileSync(path, JSON.stringify(document));

    expect(loadError([path]).message).toBe(
      `${path}: the MCP config needs an "mcpServers" object mapping names to servers`,
    );
  },
);

test.each([
  ["srv", null],
  [["srv"], null],
  [{ command: "srv", url: "https://x.example.com/mcp" }, "command"],
  [{}, "command"],
  [{ args: ["a"] }, "command"],
  [{ command: "srv", args: "a b" }, "args"],
  [{ command: "srv", args: ["a", 1] }, "args"],
  [{ command: "srv", env: { A: 1 } }, "env"],
  [{ command: "srv", env: ["A=1"] }, "env"],
  [{ url: "https://x.example.com/mcp", headers: { A: true } }, "headers"],
  [{ command: 5 }, "command"],
  [{ command: "srv", cwd: 1 }, "cwd"],
  [{ url: 5 }, "url"],
  [{ command: "srv", disabled: "yes" }, "disabled"],
])("test_bad_entries_name_file_server_and_field (%j)", (entry, field) => {
  const path = write("mcp.json", { s: entry });

  const message = loadError([path]).message;

  expect(message).toContain(path);
  expect(message).toContain("'s'");
  if (field !== null) expect(message).toContain(field);
});

test("bad entries' messages", () => {
  const cases: [unknown, string][] = [
    ["srv", "the entry must be an object, got a string"],
    [{ command: "srv", args: "a" }, "'args' must be a list of strings"],
    [{ command: "srv", env: { A: 1 } }, `env["A"] must be a string, got a number`],
    [{ url: "https://x.example.com/mcp", headers: ["A"] }, "'headers' must be an object of strings, got an array"],
    [{ command: "srv", disabled: "yes" }, "'disabled' must be true or false, got a string"],
  ];
  for (const [entry, reason] of cases) {
    const path = write("mcp.json", { s: entry });
    expect(loadError([path]).message).toBe(`${path}: server 's': ${reason}`);
  }
});

test("an http server off this machine names the file and server", () => {
  const path = write("mcp.json", { remote: { url: "http://tools.example.com/mcp", headers: { Authorization: "Bearer t" } } });
  expect(loadError([path]).message).toBe(
    `${path}: server 'remote': mcpServer url must use https; http is allowed only for localhost, 127.0.0.1, and ::1`,
  );
});

test("mcp server validation errors are reraised", () => {
  const path = write("mcp.json", { s: { url: "ftp://x.example.com/mcp" }, t: { command: "" } });

  const error = loadError([path]);

  expect(error.message).toBe(`${path}: server 's': mcpServer url must be an http or https URL with a host`);
  expect(error.cause).toBeInstanceOf(RangeError);
});

test("missing file names it", () => {
  const path = join(tmp, "absent.json");

  expect(loadError([path]).message).toBe(`${path}: can't read the MCP config: No such file or directory`);
});

test("no files gives no servers", () => {
  expect(Object.keys(load([], envOf({})))).toEqual([]);
});

test("concurrencySafe marks all or some of a server's tools, without a warning", () => {
  const path = write("mcp.json", {
    all: { command: "srv", concurrencySafe: true },
    none: { command: "srv", concurrencySafe: false },
    some: { url: "https://x.example.com/mcp", concurrencySafe: ["search", "fetch"] },
    unset: { command: "srv" },
  });
  const messages: string[] = [];

  const servers = load([path], envOf({}), { warn: (message) => messages.push(message) });

  expect(messages).toEqual([]);
  expect(spec(servers["all"]).concurrencySafe).toBe(true);
  expect(spec(servers["none"]).concurrencySafe).toBe(false);
  expect(spec(servers["some"]).concurrencySafe).toEqual(["search", "fetch"]);
  expect(spec(servers["unset"]).concurrencySafe).toBe(false);
});

test.each<[unknown, string]>([
  ["yes", "a string"],
  [[1], "an array holding a number"],
  [{ search: true }, "an object"],
])("concurrencySafe %j names the file and the server", (value, got) => {
  const path = write("mcp.json", { s: { command: "srv", concurrencySafe: value } });
  expect(loadError([path]).message).toBe(
    `${path}: server 's': 'concurrencySafe' must be true, false or a list of tool names, got ${got}`,
  );
});

test("tools narrows a server's tools by exact name, without a warning, and ${VAR} in it stays as written", () => {
  const path = write("mcp.json", {
    github: { command: "srv", tools: { deny: ["merge_pull_request", "delete_repository", "${TOOL}"] } },
    files: { url: "https://x.example.com/mcp", tools: { allow: ["read", "search"] } },
    unset: { command: "srv" },
  });
  const messages: string[] = [];

  const servers = load([path], envOf({ TOOL: "push" }), { warn: (message) => messages.push(message) });

  expect(messages).toEqual([]);
  expect(servers["github"]!.toolFilter).toEqual({
    allow: null,
    deny: ["${TOOL}", "delete_repository", "merge_pull_request"],
  });
  expect(servers["files"]!.toolFilter).toEqual({ allow: ["read", "search"], deny: null });
  expect(servers["unset"]!.toolFilter).toEqual({ allow: null, deny: null });
});

test.each<[unknown, string]>([
  [["x"], "mcpServer tools must be an object holding allow or deny, got Array"],
  [{ deny: "x" }, "mcpServer tools.deny must be an array of tool names"],
  [{ allow: [""] }, "mcpServer tools.allow must not hold an empty name"],
  [{ allow: ["x"], deny: ["x"] }, `mcpServer tools names ["x"] in both allow and deny`],
  [{ enabled: ["x"] }, "mcpServer tools takes allow and deny, not 'enabled'"],
])("tools %j names the file and the server", (value, message) => {
  const path = write("mcp.json", { s: { command: "srv", tools: value } });
  expect(loadError([path]).message).toBe(`${path}: server 's': ${message}`);
});

test("null counts as absent for every key", () => {
  const path = write("mcp.json", {
    local: { command: "srv", args: null, type: null, env: null, cwd: null, url: null, disabled: null, concurrencySafe: null, tools: null },
    remote: { url: "https://x.example.com/mcp", headers: null, command: null },
  });

  const servers = load([path], envOf({}));

  expect(spec(servers["local"])).toMatchObject({
    command: "srv",
    args: [],
    env: undefined,
    cwd: undefined,
    url: undefined,
    concurrencySafe: false,
    tools: { allow: null, deny: null },
  });
  expect(spec(servers["remote"])).toMatchObject({ url: "https://x.example.com/mcp", headers: undefined });
});

test("a __proto__ server name and a __proto__ env key stay data", () => {
  const path = join(tmp, "mcp.json");
  writeFileSync(path, '{"mcpServers": {"__proto__": {"command": "srv", "env": {"__proto__": "x"}}}}');

  const servers = load([path], envOf({}));

  expect(Object.getPrototypeOf(servers)).toBeNull();
  expect(Object.keys(servers)).toEqual(["__proto__"]);
  const env = spec(servers["__proto__"]).env!;
  expect(Object.keys(env)).toEqual(["__proto__"]);
  expect(Object.getOwnPropertyDescriptor(env, "__proto__")?.value).toBe("x");
});

describe("what is said of the servers an agent didn't get", () => {
  const SLOW = 60_000;
  const missing = () => mcpServer({ command: join(tmp, "missing") });
  const named = (...tools: string[]) => mcpServer(namedOptions(...tools));
  /** A server that writes `lines` to its stderr and exits. */
  const exits = (...lines: string[]) =>
    mcpServer({ command: process.execPath, args: ["-e", `process.stderr.write(${JSON.stringify(lines.join("\n"))}); process.exit(1)`] });

  /** Run one agent granting `grants`, given `tools`, on `live`. */
  async function start(live: LiveChannel, tools: Record<string, ToolEntry>, grants = "mcp") {
    const flow = await loadFlow(
      "id: f\nname: f\nllm_config: {provider: openai, model: test-model}\n" +
        `nodes:\n  worker: {kind: agent, prompt: go, tools: [${grants}]}\noutput: \${worker.output}\n`,
    );
    const result = await runFlow(flow, {}, { live, tools, env: NO_ENV, models: serving(new ScriptedModel([textReply("done")])) });
    expect(result.failure).toBeNull();
  }

  /** Append to a log under `live` an agent's offer with `leftOut` and `groups`. */
  const offer = (live: LiveChannel, leftOut: Value[], groups: Value[] = []) =>
    live.wrap(new MemoryRunLog("r")).append(new NodeStepRecord("a", 1, { kind: "tools_offered", sets: {}, groups, left_out: leftOut }));

  test("each way a server fails to start is said once, and again after it worked", async () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const turn = async (server: McpServer) => {
      await start(live, { mcp: toolGroups({ git: server }) });
      return said.splice(0);
    };

    const first = await turn(missing());
    expect(first).toEqual([expect.stringMatching(/^MCP server 'git' didn't start: .*missing/)]);
    expect(await turn(missing())).toEqual([]);
    expect(await turn(exits("10:01 no token"))).toEqual([expect.stringMatching(/^MCP server 'git' didn't start: .*; server stderr: 10:01 no token$/)]);
    expect(await turn(exits("10:02 no token"))).toEqual([]);
    expect(await turn(missing())).toEqual([]);
    expect(await turn(named("search"))).toEqual([]);
    expect(await turn(missing())).toEqual(first);
  }, SLOW);

  test("a server that exits at once is said once, however yian found out, whatever time it writes", () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const fails = (error: string) => {
      offer(live, [{ group: "git", place: "mcp", source: "mcp", reason: "didnt_start", error }]);
      return said.splice(0).length;
    };
    const closed = (wrote: string) => `MCP server 'git' didn't start: SdkError: Connection closed${wrote}`;
    const late = (wrote: string) => `MCP server 'git' didn't start: Error: Not connected${wrote}`;
    const wrote = (text: string) => `\nserver stderr:\n${text}`;
    expect([closed(wrote("10:01 no token")), late(wrote("10:02 no token")), closed(wrote("another reason"))].map(fails)).toEqual([1, 0, 0]);
    // It may write nothing, and end in either way.
    offer(live, [], [{ group: "git", place: "mcp", source: "mcp", digest: "0" }]);
    const hangs = "MCP server 'git' didn't start within 30 s";
    expect([hangs, closed(""), late(""), closed(""), hangs, late("")].map(fails)).toEqual([1, 1, 1, 0, 0, 0]);
  });

  test("the runs of one chat share what was said", () => {
    const said: string[] = [];
    const newLive = leftOutServers((line) => void said.push(line));
    const gone = { group: "git", place: "mcp", source: "mcp", reason: "didnt_start", error: "no such server" };
    const left = [gone, { ...gone, group: "gh", reason: "name_clash", error: null }];
    const one = newLive();
    offer(one, left);
    const other = newLive();
    for (const live of [other, one]) offer(live, left);
    expect(said).toHaveLength(2);
    offer(other, [], [{ group: "git", place: "mcp", source: "mcp", digest: "0" }]);
    offer(one, [gone]);
    expect(said).toEqual([expect.stringContaining("'git'"), expect.stringContaining("'gh'"), said[0]]);
  });

  test("what the server wrote is on the one line, its controls escaped, and the middle of a long text left to the log", async () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const wrote = exits("\x1b[2J\x1b]0;title\x07red", "", "\ttab\u2028next\u202elast\x85end");
    await start(live, { mcp: toolGroups({ git: wrote, long: exits(`start ${"x".repeat(2_000)} end`) }) });
    expect(said).toHaveLength(2);
    expect(said[0]).toEndWith("; server stderr: ^[[2J^[]0;title^Gred; tab\\u{2028}next\\u{202e}last\ufffdend");
    expect(said[1]).toMatch(/^MCP server 'long' didn't start: .*server stderr: start x+ … x+ end \(cut; the run log has the rest\)$/);
    expect(said[1]!.length).toBeLessThan(450);
  }, SLOW);

  test("a server left out for its names is said once, with what to do; one the agent got at another place isn't", async () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const own = tool({ name: "git", description: "Mine.", parameters: { type: "object" }, execute: () => "" });
    for (let turn = 0; turn < 2; turn++) await start(live, { git: own, mcp: toolGroups({ git: named("search") }) }, "git, mcp");
    expect(said).toEqual([
      "an agent doesn't get the tools of MCP server 'git': another of the agent's tools has its name or one of their names; " +
        "rename the server in its MCP config",
    ]);
    said.length = 0;
    await start(live, { git: named("search"), mcp: toolGroups({ git: named("search") }) }, "git, mcp");
    await start(live, { gh: named("search"), mcp: toolGroups({ gh: named("search") }) }, "gh, mcp");
    expect(said).toEqual([]);
  }, SLOW);

  test("a server with too many tools is said once with the counts and what to do, also when the agent has those it names", () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const error = "its 200 tools, added to the agent's 3, are more than the 128 that openai takes in a request";
    const left = { group: "git", place: "mcp", source: "mcp", reason: "too_many_tools", error };
    const fix = "keep those you need with the entry's \"tools\" in its MCP config, or set YIAN_MAX_AGENT_TOOLS";
    offer(live, [left]);
    offer(live, [{ ...left, error: error.replace("3", "4") }]);
    expect(said.splice(0)).toEqual([`an agent doesn't get the tools of MCP server 'git': ${error}; ${fix}`]);
    offer(live, [{ ...left, group: "gh" }], [{ group: "gh", place: "mcp", source: "mcp", digest: "0" }]);
    expect(said).toEqual([`an agent doesn't get all tools of MCP server 'gh': ${error}; ${fix}`]);
  });

  test("the tools a server lists that no agent is offered are said once, by name with why, and again when they change", async () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const listing = (...listed: JsonObject[]) => {
      const replies = join(tmp, `replies-${JSON.stringify(listed).length}`);
      writeFileSync(replies, JSON.stringify({ "tools/list": `"result":${JSON.stringify({ tools: listed })}` }));
      return mcpServer(namedOptions("--replies", replies));
    };
    const bad = (name: string): JsonObject => ({ name, inputSchema: { type: "object", anyOf: [{}] } });
    const ok = { name: "ok", inputSchema: { type: "object" } };
    for (let turn = 0; turn < 2; turn++) await start(live, { mcp: toolGroups({ kit: listing(ok, bad("update\x1b[2J"), ok, bad("b")) }) });
    const why = "(its input schema has `anyOf` at the root)";
    expect(said.splice(0)).toEqual([
      `agents aren't offered 3 of the tools MCP server 'kit' lists: 'ok' (the server lists it twice), ` +
        `'update\\x1b[2J' (a model can't call it as 'kit_update\\x1b[2J'), 'b' ${why}`,
    ]);
    await start(live, { mcp: toolGroups({ kit: listing(...Array.from({ length: 7 }, (_, index) => bad(`t${index}`))) }) });
    expect(said).toHaveLength(1);
    expect(said[0]).toStartWith("agents aren't offered 7 of the tools MCP server 'kit' lists: 't0' (");
    expect(said[0]).toEndWith(`'t4' ${why}, and 2 more`);
  }, SLOW);

  test("each reason a log may give has a line that names the server", () => {
    const said: string[] = [];
    const live = leftOutServers((line) => void said.push(line))();
    const left = LEFT_OUT_REASONS.map((reason, at) => ({
      group: `s${at}`, place: "mcp", source: reason === "not_passed" ? null : "mcp", reason,
      error: reason === "didnt_start" ? "no such server" : reason === "too_many_tools" ? "its 9 tools are too many" : null,
    }));
    offer(live, left);
    expect(said).toHaveLength(LEFT_OUT_REASONS.length);
    expect(said[0]).toBe("MCP server 's0' didn't start: no such server");
    for (const [at, line] of said.entries()) expect(line).toContain(`MCP server 's${at}'`);
    for (const line of said.slice(1)) expect(line).toMatch(/; (add|rename|give|keep) /);
    // One of them, for another reason.
    said.length = 0;
    offer(live, [{ ...left[2]!, group: "s1", reason: "bad_name" }, { ...left[2]!, group: "s2" }]);
    expect(said).toEqual([expect.stringContaining("MCP server 's1': a model can't call them by the server's name")]);
  });
});

/** The package root. */
const ROOT = join(import.meta.dirname, "../..");
const BUILT = join(ROOT, "dist/src/cli/mcp_config.js");

/** This process's environment without `YIAN_*` keys, so a child reads no ambient yian settings. */
function childEnv(): NodeJS.ProcessEnv {
  return Object.fromEntries(Object.entries(process.env).filter(([key]) => !key.startsWith("YIAN_")));
}

const NODE = testNode(BUILT);

describe.skipIf(!NODE)("the built module on Node", () => {
  test("Node loads a stdio and an HTTP entry with expansion as Bun does", () => {
    const path = write("mcp.json", {
      local: { command: "${BIN}/srv", args: ["-v", "${MISSING:-d}"], env: { T: "${TOK}" }, cwd: "/srv", tools: { deny: ["b", "a"] } },
      remote: { type: "http", url: "https://${HOST}/mcp", headers: { "X-Key": "Bearer ${TOK}" } },
    });
    const vars = { BIN: "/opt/bin", TOK: "abc", HOST: "tools.example.com" };
    const specs = (servers: Record<string, McpServer>) =>
      JSON.stringify(Object.entries(servers).map(([name, server]) => [name, server.label, spec(server)]));
    const script = `
const { loadMcpConfig } = await import(${JSON.stringify(pathToFileURL(BUILT).href)});
const vars = ${JSON.stringify(vars)};
const servers = loadMcpConfig([${JSON.stringify(path)}], (name) => vars[name])();
console.log(JSON.stringify(Object.entries(servers).map(([name, server]) => [name, server.label, server.spec])));
`;
    const result = spawnSync(NODE!, ["--input-type=module", "-e", script], {
      encoding: "utf8",
      timeout: 20_000,
      env: childEnv(),
    });
    expect(result.stderr).toBe("");
    expect(result.status).toBe(0);
    expect(result.stdout).toBe(`${specs(load([path], envOf(vars)))}\n`);
  });
});
