/**
 * `yian run` passes the MCP servers of `~/.yian/mcp.json` and `--mcp-config` as the tool set `mcp`,
 * each opened on first use, over the fake server in `tests/fixtures/mcp/`; a resume passes those
 * read then. Each run waits for every recorded server pid to exit.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { PassThrough } from "node:stream";

import { main } from "../../src/cli/index.ts";
import type { CliIo } from "../../src/cli/utils.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { loadSkills } from "../../src/compose/skills.ts";
import { YianRangeError, YianTypeError } from "../../src/typesys/errors.ts";
import { advance, runFlow, send } from "../../src/run.ts";
import { NodeStartedRecord, NodeStepRecord, type RunRecord } from "../../src/runtime/log.ts";
import { FunctionTool, tool } from "../../src/tools/function_tools.ts";
import { McpSdkMissingError, McpServer, mcpServer } from "../../src/tools/mcp.ts";
import { TOOL_REGISTRY, toolGroups } from "../../src/tools/registry.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { startHttpServer } from "../fixtures/mcp/fake_server.ts";
import { childAlive, killMarkers, pids, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";
import { crashAfter, NO_ENV } from "../helpers/run_state_fixtures.ts";

// Each row starts server processes; the default 5 s is too tight on a loaded machine.
const SLOW = 60_000;

const AGENT_FLOW = `id: mcp_agent
name: mcp_agent
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [fake]
output: \${worker.output}
`;

const PLAIN_FLOW = `id: plain
name: plain
nodes:
  pick:
    kind: code
    code: "return 'plain'"
    output: !str
output: \${pick.output}
`;

let tmp: string;
let home: string;
let runs: number;
const markers: string[] = [];

beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-cli-run-mcp-")));
  home = join(tmp, "home");
  mkdirSync(home);
  runs = 0;
});

afterEach(() => {
  killMarkers(markers.splice(0));
  rmSync(tmp, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

/** A fresh marker file the fake server appends its pid to; `afterEach` kills what it lists. */
function marker(name = "pid"): string {
  const file = join(tmp, name);
  markers.push(file);
  return file;
}

/** Write a flow whose one TOOL node calls `toolId`, server `fake`'s `echo`, with `text: "hi"`. */
function toolFlow(toolId = "{fake: echo}"): string {
  const flow = join(tmp, "flow.yaml");
  writeFileSync(
    flow,
    `id: mcp_tool\nname: mcp_tool\nnodes:\n  call:\n    kind: call\n    call: ${toolId}\n` +
      '    input: {text: "hi"}\noutput: ${call.output}\n',
  );
  return flow;
}

/** Write `text` as a flow file; return its path. */
function flowFile(text: string): string {
  const flow = join(tmp, "flow.yaml");
  writeFileSync(flow, text);
  return flow;
}

/** A config entry that starts the fake server over stdio with `flags`. */
function stdio(...flags: string[]): { command: string; args: string[] } {
  return stdioOptions(...flags);
}

/** Write `servers` as an `mcpServers` file at `path`; return the path. */
function config(path: string, servers: Record<string, unknown>): string {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify({ mcpServers: servers }));
  return path;
}

/** Assert every server child recorded in `files` is gone. */
async function expectNoChildren(...files: string[]): Promise<void> {
  for (const file of files) {
    for (const pid of pids(file)) {
      expect(await waitFor(() => !childAlive(pid), 5_000)).toBe(true);
    }
  }
}

/** The last line of `text`, trimmed. */
function lastLine(text: string): string {
  return text.trim().split("\n").at(-1)!;
}

/**
 * Run `yian run <args> --quiet` with `HOME` and `vars` as its env, on a fresh `--log` or, with
 * `resume`, recovering that log; return its code and output. With `quiet` false, without `--quiet`.
 */
async function run(args: string[], vars: Record<string, string> = {}, resume?: string, quiet = true) {
  const out: string[] = [];
  const err: string[] = [];
  const env: Record<string, string> = { HOME: home, ...vars };
  const io: CliIo = {
    stdout: { write: async (text) => void out.push(text) },
    stderr: { write: async (text) => void err.push(text) },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(env, name) ? env[name] : undefined),
  };
  runs += 1;
  const logArgs = resume === undefined ? ["--log", join(tmp, `run-${runs}.jsonl`)] : ["--resume", resume];
  const code = await main(["run", ...args, ...(quiet ? ["--quiet"] : []), ...logArgs], io);
  const stdout = out.join("");
  const stderr = err.join("");
  return { code, stdout, stderr, output: stdout + stderr };
}

/** The run's output, its whitespace runs collapsed to one space. */
function flat(text: string): string {
  return text.split(/\s+/).join(" ");
}

test(
  "a tool node calls a server from mcp config",
  async () => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });

    const result = await run([toolFlow(), "--mcp-config", cfg]);

    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe("hi");
    expect(pids(pid)).toHaveLength(1);
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "a tool node calls an http server",
  async () => {
    const http = await startHttpServer();
    let result;
    try {
      const cfg = config(join(tmp, "cfg.json"), { web: { url: http.url } });
      result = await run([toolFlow("{web: echo}"), "--mcp-config", cfg]);
    } finally {
      await http.stop();
    }

    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe("hi");
  },
  SLOW,
);

test(
  "the user config is read and a flag file replaces its server",
  async () => {
    const flow = toolFlow();
    const pid = marker();
    config(join(home, ".yian", "mcp.json"), { fake: stdio("--marker", pid) });

    const fromUser = await run([flow]);

    expect(fromUser.code, fromUser.output).toBe(0);
    expect(lastLine(fromUser.stdout)).toBe("hi");
    expect(pids(pid)).toHaveLength(1);

    config(join(home, ".yian", "mcp.json"), { fake: { command: join(tmp, "missing") } });
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });

    const replaced = await run([flow, "--mcp-config", cfg]);

    expect(replaced.code, replaced.output).toBe(0);
    expect(lastLine(replaced.stdout)).toBe("hi");
    expect(pids(pid)).toHaveLength(2);
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "a flow without tools starts no server",
  async () => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });

    const result = await run([flowFile(PLAIN_FLOW), "--mcp-config", cfg]);

    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe("plain");
    expect(existsSync(pid)).toBe(false);
  },
  SLOW,
);

// Each row: a node kind, its fields beside `call: {fake: echo}`, and the run's output.
test.each([
  ["call", 'input: {text: "hi"}', "hi"],
  ["map", 'over: [hi], input: {text: "${item}"}', '["hi"]'],
])(
  "a %s node naming a server's tool as {server: tool} starts that server and no other",
  async (kind, fields, output) => {
    const files = { other: marker("other.pid"), fake: marker("fake.pid") };
    // Listed first and offering `echo` too.
    const cfg = config(join(tmp, "cfg.json"), {
      other: stdio("--only", "echo", "--marker", files.other),
      fake: stdio("--marker", files.fake),
    });
    const node = `{kind: ${kind}, call: {fake: echo}, ${fields}}`;
    const flow = flowFile(`id: mcp_tool\nname: mcp_tool\nnodes:\n  call: ${node}\noutput: \${call.output}\n`);

    const result = await run([flow, "--mcp-config", cfg]);

    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe(output);
    expect(pids(files.fake)).toHaveLength(1);
    expect(existsSync(files.other)).toBe(false);
    await expectNoChildren(files.fake);
  },
  SLOW,
);

/** A one-word ("done") chat-completions stream. */
const DONE =
  [
    { choices: [{ index: 0, delta: { role: "assistant", content: "done" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ]
    .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
    .join("") + "data: [DONE]\n\n";

/**
 * Run `body` with every model request answered `done`; return its result and, for each request, its
 * tool names and system prompt.
 */
async function asked<T>(body: () => Promise<T>): Promise<{ result: T; tools: string[][]; systems: string[] }> {
  const tools: string[][] = [];
  const systems: string[] = [];
  const send = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    type Body = { tools?: { function: { name: string } }[]; messages: { role: string; content: unknown }[] };
    const sent = (await new Request(input as string, init).json()) as Body;
    tools.push((sent.tools ?? []).map((tool) => tool.function.name));
    systems.push(JSON.stringify(sent.messages.filter(({ role }) => role === "system")));
    return new Response(DONE, { headers: { "content-type": "text/event-stream" } });
  }) as typeof fetch;
  try {
    return { result: await body(), tools, systems };
  } finally {
    globalThis.fetch = send;
  }
}

const XAI_AGENT = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };

/** `AGENT_FLOW`, its agent granting `tools`. */
const granting = (tools: string) => AGENT_FLOW.replace("tools: [fake]", `tools: [${tools}]`);

// Each row: a grant, and whether it reaches the server `other` too.
test.each([
  ["fake", false],
  ["{fake: [echo]}", false],
  ["mcp", true],
])(
  "an agent is offered the servers it names, or every one configured by `mcp`, and no other starts: tools: [%s]",
  async (grant, every) => {
    const files = { fake: marker("fake.pid"), other: marker("other.pid") };
    // The user's config and the flag's are read together.
    config(join(home, ".yian", "mcp.json"), { fake: stdio("--only", "echo", "--marker", files.fake) });
    const cfg = config(join(tmp, "cfg.json"), { other: stdio("--only", "add", "--marker", files.other) });

    const { result, tools } = await asked(() => run([flowFile(granting(grant)), "--mcp-config", cfg], XAI_AGENT));

    expect(result.code, result.output).toBe(0);
    expect(tools).toEqual([every ? ["fake_echo", "other_add"] : ["fake_echo"]]);
    expect(pids(files.fake)).toHaveLength(1);
    expect(existsSync(files.other)).toBe(every);
    await expectNoChildren(...Object.values(files).filter((file) => existsSync(file)));
  },
  SLOW,
);

test(
  "no server starts until an agent that grants `mcp` does",
  async () => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });
    const flow = flowFile(`id: idle
name: idle
nodes:
  pick: {kind: code, code: "return false", output: !bool}
  gate: {kind: case, cases: [{when: pick.output, then: worker}], else: plain}
  worker: {kind: agent, prompt: go, tools: [mcp]}
  plain: {kind: code, code: "return 'plain'", output: !str}
output: \${plain.output}
`);

    const result = await run([flow, "--mcp-config", cfg], XAI_AGENT);

    expect(result.code, result.output).toBe(0);
    expect(existsSync(pid)).toBe(false);
  },
  SLOW,
);

test("with no config, a flow that grants `mcp` runs with an empty set", async () => {
  const { result, tools } = await asked(() => run([flowFile(granting("mcp"))], XAI_AGENT));

  expect([result.code, lastLine(result.stdout)], result.output).toEqual([0, "done"]);
  expect(tools).toEqual([[]]);
});

test(
  "a server that doesn't start is left out of `mcp`, and the run goes on with the others",
  async () => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), {
      broken: { command: join(tmp, "missing") },
      fake: stdio("--only", "echo", "--marker", pid),
    });

    const { result, tools, systems } = await asked(() => run([flowFile(granting("mcp")), "--mcp-config", cfg], XAI_AGENT));

    expect(result.code, result.output).toBe(0);
    expect(tools).toEqual([["fake_echo"]]);
    expect(systems[0]).toContain("broken");
    await expectNoChildren(pid);
  },
  SLOW,
);

/** The lines of `text` that say a server isn't there. */
const saidOf = (text: string) => text.split("\n").filter((line) => line.startsWith("warning: ") && line.includes("MCP server"));

test.each([["", false], ["--json", false], ["--quiet", true]])(
  "the servers the agents didn't get are said on stderr, each once for the run however many agents and retries asked: yian run %s",
  async (flag, quiet) => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), {
      gone: { command: join(tmp, "missing") },
      fake: stdio("--only", "echo", "--marker", pid),
    });
    const own = 'defs:\n  fake: {description: Mine., nodes: {n: {kind: code, code: "return 1"}}, output: "${n.output}"}\nnodes:\n';
    const text = granting("mcp")
      .replace("nodes:\n", own)
      .replace("\noutput:", "\n  other: {kind: agent, prompt: go, tools: [mcp], retries: 1, runs_after: [worker]}\n" +
        "  last: {kind: agent, prompt: go, tools: [fake, mcp], runs_after: [other]}\noutput:");
    const args = [flowFile(text), "--mcp-config", cfg, ...(flag === "--json" ? [flag] : [])];

    const { result, tools } = await asked(() => run(args, XAI_AGENT, undefined, quiet));

    expect(result.code, result.output).toBe(0);
    expect(tools).toEqual([["fake_echo"], ["fake_echo"], ["fake"]]);
    const said = [
      expect.stringMatching(/^warning: MCP server 'gone' didn't start: .*missing/),
      "warning: an agent doesn't get the tools of MCP server 'fake': another of the agent's tools has its name or one of their names; " +
        "rename the server in its MCP config",
    ];
    expect(saidOf(result.stderr)).toEqual(quiet ? [] : said);
    if (flag === "--json") expect(JSON.parse(result.stdout)).toMatchObject({ status: "succeeded", output: "done" });
    else expect(result.stdout).toBe("done\n");
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "no secret of the config is in what is said of a server, whatever the server or the connection quotes",
  async () => {
    const secrets = ["envtoken-1", "argtoken-2", "headertoken-3", "usertoken-4", "passtoken-5", "querytoken-6"];
    const [env, arg, header, user, password, query] = secrets as [string, string, string, string, string, string];
    // It quotes its arguments and environment, whole and in another form, and ends.
    const quoting = "const all = [...process.argv.slice(1), process.env.API_KEY]; " +
      "process.stderr.write(all.join(' ') + ' ' + encodeURIComponent(all.join(' ')) + ' ' + btoa(process.env.API_KEY)); process.exit(1)";
    const script = join(tmp, "quoting.mjs");
    writeFileSync(script, quoting);
    const cfg = config(join(tmp, "cfg.json"), {
      local: { command: process.execPath, args: [script, `--token=${arg}`], env: { API_KEY: "${MY_KEY}" } },
      remote: { url: `http://${user}:${password}@127.0.0.1:9/mcp?key=${query}`, headers: { Authorization: `Bearer ${header}` } },
    });

    const { result } = await asked(() => run([flowFile(granting("mcp")), "--mcp-config", cfg], { ...XAI_AGENT, MY_KEY: env }, undefined, false));

    expect(result.code, result.output).toBe(0);
    const said = saidOf(result.stderr);
    expect(said).toEqual([
      expect.stringMatching(/^warning: MCP server 'local' didn't start: .*server stderr: \[REDACTED\] /),
      expect.stringMatching(/^warning: MCP server 'remote' didn't start: /),
    ]);
    for (const secret of secrets) for (const form of [secret, btoa(secret)]) expect(result.output).not.toContain(form);
  },
  SLOW,
);

// Each row: a flow that names a server's tool by its bare name, and the fix its refusal gives.
test.each([
  [`id: t\nname: t\nnodes:\n  call: {kind: call, call: echo, input: {text: hi}}\noutput: \${call.output}\n`, "`{fake: echo}`"],
  [granting("echo"), "`{fake: [echo]}`"],
])("a bare tool name is refused with the group to name, and no server opens", async (text, fix) => {
  const pid = marker();
  const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });

  const result = await run([flowFile(text), "--mcp-config", cfg], XAI_AGENT);

  expect(result.code).toBe(1);
  expect(flat(result.stderr)).toContain("run failed: ");
  expect(flat(result.stderr)).toContain(`a bare name never reaches a tool of a set member or of an MCP server the run opens on first use; name its group, as ${fix}`);
  expect(existsSync(pid)).toBe(false);
  expect(existsSync(join(tmp, `run-${runs}.jsonl`))).toBe(false);
});

test(
  "a server named like its own tool: `call:` reaches the tool, and an agent's grant of the name grants the server",
  async () => {
    const pid = marker("echo.pid");
    const cfg = config(join(tmp, "cfg.json"), { echo: stdio("--only", "echo", "--marker", pid) });

    const called = await run([toolFlow("echo"), "--mcp-config", cfg]);

    expect(called.code, called.output).toBe(0);
    expect(lastLine(called.stdout)).toBe("hi");

    const granted = await asked(() => run([flowFile(granting("echo")), "--mcp-config", cfg], XAI_AGENT));

    expect(granted.result.code, granted.result.output).toBe(0);
    expect(granted.tools).toEqual([["echo_echo"]]);
    expect(pids(pid)).toHaveLength(2);
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "a server's tool named like a registered tool is the server's, named through its group",
  async () => {
    const own = tool({ name: "echo", description: "Not the server's.", parameters: { type: "object" }, execute: () => "registered" });
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });
    TOOL_REGISTRY.set("echo", own);
    let result;
    try {
      result = await run([toolFlow(), "--mcp-config", cfg]);
    } finally {
      TOOL_REGISTRY.delete("echo");
    }

    expect([result.code, lastLine(result.stdout)], result.output).toEqual([0, "hi"]);
    await expectNoChildren(pid);
  },
  SLOW,
);

// `mcp` is the name `yian run` passes the servers under, whether or not the flow uses them.
test("a registered tool named `mcp` is a usage error", async () => {
  const own = tool({ name: "mcp", description: "A tool of the program's.", parameters: { type: "object" }, execute: () => "" });
  TOOL_REGISTRY.set("mcp", own);
  try {
    const result = await run([flowFile(PLAIN_FLOW)]);

    expect(result.code).toBe(2);
    expect(result.stderr).toContain("the registered tool `mcp` has the name yian passes your MCP servers under; rename it");
  } finally {
    TOOL_REGISTRY.delete("mcp");
  }
});

test("a flow granting its own def `mcp` is refused, naming the clash", async () => {
  const text = granting("mcp") + "defs:\n  mcp:\n    description: Say hi.\n    nodes:\n      say: {kind: code, code: \"return 'hi'\", output: !str}\n    output: ${say.output}\n";

  const result = await run([flowFile(text)], XAI_AGENT);

  expect(result.code).toBe(1);
  expect(flat(result.stderr)).toContain("run failed: AGENT node 'worker': `mcp` is both a flow it grants and a tool set of this run; rename one");
});

test(
  "a resume passes the servers read then: an agent that starts after it is offered them, and one that doesn't start is said",
  async () => {
    const files = { fake: marker("fake.pid"), other: marker("other.pid") };
    const [fake, other] = [stdio("--only", "echo", "--marker", files.fake), stdio("--only", "add", "--marker", files.other)];
    const text = granting("mcp").replace("output:", "  second: {kind: agent, prompt: go, tools: [mcp], runs_after: [worker]}\noutput:");
    const cfg = config(join(tmp, "cfg.json"), { fake });
    const second = (record: RunRecord) => record instanceof NodeStartedRecord && record.nodeId === "second";
    const log = await answering(() => cutRun(flowFile(text), cfg, second));

    const now = config(join(tmp, "now.json"), { other, gone: { command: join(tmp, "missing") } });
    const { result, tools } = await asked(() => run(["--mcp-config", now], XAI_AGENT, log, false));

    expect([result.code, lastLine(result.stdout)], result.output).toEqual([0, "done"]);
    expect(tools).toEqual([["other_add"]]);
    expect(saidOf(result.stderr)).toEqual([expect.stringContaining("MCP server 'gone' didn't start: ")]);
    expect(pids(files.fake)).toHaveLength(1);
    await expectNoChildren(...Object.values(files));
  },
  SLOW,
);

test(
  "resuming a finished run starts no granted server",
  async () => {
    const flow = flowFile(AGENT_FLOW);
    const log = join(tmp, "run.jsonl");
    const vars = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };
    const echo = tool({
      name: "echo",
      description: "Return `text`.",
      parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] },
      execute: ({ text }) => text,
    });
    const send = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(DONE, { headers: { "content-type": "text/event-stream" } })) as unknown as typeof fetch;
    try {
      const env = (name: string) => (Object.hasOwn(vars, name) ? vars[name as keyof typeof vars] : NO_ENV(name));
      const finished = await runFlow(await loadFlow(AGENT_FLOW), {}, { log, tools: { fake: [echo] }, env });
      expect(finished.status, String(finished.failure?.message)).toBe("succeeded");
    } finally {
      globalThis.fetch = send;
    }
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });

    const result = await run(["--mcp-config", cfg], vars, log);

    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe("done");
    expect(existsSync(pid)).toBe(false);
  },
  SLOW,
);

/**
 * Run `body` with the first model request answered by a call of `name` and the others `done`; return
 * its result and what the model read of the call.
 */
async function calling<T>(name: string, args: Record<string, unknown>, body: () => Promise<T>): Promise<{ result: T; read: string[] }> {
  const read: string[] = [];
  const call = { index: 0, id: "c1", type: "function", function: { name, arguments: JSON.stringify(args) } };
  const CALL =
    [
      { choices: [{ index: 0, delta: { role: "assistant", tool_calls: [call] }, finish_reason: null }] },
      { choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] },
    ]
      .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
      .join("") + "data: [DONE]\n\n";
  let requests = 0;
  const send = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const { messages } = (await new Request(input as string, init).json()) as { messages: { role: string; content: string }[] };
    read.push(...messages.filter(({ role }) => role === "tool").map(({ content }) => content));
    requests += 1;
    return new Response(requests === 1 ? CALL : DONE, { headers: { "content-type": "text/event-stream" } });
  }) as typeof fetch;
  try {
    return { result: await body(), read };
  } finally {
    globalThis.fetch = send;
  }
}

/** Run `body` with every model request answered `done`. */
const answering = async <T>(body: () => Promise<T>): Promise<T> => (await asked(body)).result;

/** `yian run flow --mcp-config cfg`, its process cut after the first record `cut` picks; return its log. */
async function cutRun(flow: string, cfg: string, cut: (record: RunRecord) => boolean): Promise<string> {
  let [past, crashed] = [false, false];
  const freeze = (_log: unknown, record: RunRecord) => {
    crashed ||= past;
    if (past) throw new Error("simulated crash");
    past = cut(record);
  };
  const ended = await withAppendHook(freeze, () => run([flow, "--mcp-config", cfg], XAI_AGENT));
  expect([ended.code, crashed], ended.output).toEqual([70, true]);
  return join(tmp, `run-${runs}.jsonl`);
}

// Each row: what names the server `fake`, its flow, and the record the run is cut after.
test.each([
  ["an agent cut as it starts", AGENT_FLOW, (record: RunRecord) => record instanceof NodeStartedRecord && record.nodeId === "worker", "done"],
  [
    "a TOOL node cut during its call",
    `id: t\nname: t\nnodes:\n  call: {kind: call, call: {fake: echo}, input: {text: hi}}\noutput: \${call.output}\n`,
    (record: RunRecord) => record instanceof NodeStartedRecord && record.nodeId === "call",
    "hi",
  ],
])(
  "a resume without the config of a server the run was started with is refused, the log unchanged: %s",
  async (_what, text, cut, output) => {
    const files = { fake: marker("fake.pid"), other: marker("other.pid") };
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", files.fake) });
    const log = await cutRun(flowFile(text), cfg, cut);
    const before = readFileSync(log);
    const starts = existsSync(files.fake) ? pids(files.fake).length : 0;
    const message =
      "resume failed: this run was started with MCP server 'fake', which no MCP config read now enables; pass the " +
      "config that has it with --mcp-config FILE, or add it to ~/.yian/mcp.json, and resume again\n";
    // A server that lists `echo` too: it is never opened to look for `fake`.
    const others = config(join(tmp, "others.json"), { other: stdio("--marker", files.other) });
    const off = config(join(tmp, "off.json"), { fake: { disabled: true } });

    // No key either: the server is checked first, so nothing is asked for before the refusal.
    for (const args of [[], ["--mcp-config", others], ["--mcp-config", cfg, "--mcp-config", off]]) {
      const refused = await run(args, {}, log);
      expect([refused.code, refused.stdout]).toEqual([1, ""]);
      expect(refused.stderr).toEndWith(message);
    }
    const json = await run(["--json"], {}, log);
    expect([json.code, JSON.parse(json.stdout).error.code]).toEqual([1, "run.setup"]);

    expect(readFileSync(log)).toEqual(before);
    expect(existsSync(files.other)).toBe(false);
    expect(existsSync(files.fake) ? pids(files.fake).length : 0).toBe(starts);
    // The user config has it: the run goes on.
    config(join(home, ".yian", "mcp.json"), { fake: stdio("--marker", files.fake) });
    const resumed = await answering(() => run([], XAI_AGENT, log));
    expect(resumed.code, resumed.output).toBe(0);
    expect(lastLine(resumed.stdout)).toBe(output);
    await expectNoChildren(files.fake);
  },
  SLOW,
);

test(
  "a resume is refused by the servers it lacks alone, each named",
  async () => {
    const text = AGENT_FLOW.replace("tools: [fake]", "tools: [a, {b: [echo]}, c]");
    const [a, b, c] = [marker("a.pid"), marker("b.pid"), marker("c.pid")].map((file) => stdio("--marker", file));
    const log = await cutRun(
      flowFile(text),
      config(join(tmp, "cfg.json"), { a, b, c }),
      (record) => record instanceof NodeStartedRecord,
    );
    const before = readFileSync(log);

    const refused = await run(["--mcp-config", config(join(tmp, "b.json"), { b })], XAI_AGENT, log);

    expect(refused.code).toBe(1);
    expect(refused.stderr).toContain(
      "resume failed: this run was started with MCP servers 'a' and 'c', which no MCP config read now enables; " +
        "pass the configs that have them with --mcp-config FILE, or add them to ~/.yian/mcp.json, and resume again\n",
    );
    expect(readFileSync(log)).toEqual(before);
    expect(existsSync(join(tmp, "b.pid"))).toBe(false);
  },
  SLOW,
);

// Each row: how the run was given the server: as `yian run` passes it, or as a program or an earlier yian did.
test.each([
  ["in the set `mcp`", (fake: McpServer) => ({ mcp: toolGroups({ fake }) })],
  ["outside a set", (fake: McpServer) => ({ fake })],
])(
  "an agent in progress keeps a server its run was given %s",
  async (_where, given) => {
    const pid = marker();
    const tools = given(mcpServer(stdio("--only", "echo", "--marker", pid)));
    const env = (name: string) => (Object.hasOwn(XAI_AGENT, name) ? XAI_AGENT[name as keyof typeof XAI_AGENT] : NO_ENV(name));
    const log = join(tmp, "host.jsonl");
    const flow = await loadFlow(AGENT_FLOW);
    const crash = new Error("simulated crash");
    let offered = false;
    const freeze = (_log: unknown, record: RunRecord) => {
      if (offered) throw crash;
      offered = record instanceof NodeStepRecord && record.step["kind"] === "tools_offered";
    };
    await expect(withAppendHook(freeze, () => runFlow(flow, {}, { log, tools, env }))).rejects.toBe(crash);
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--only", "echo", "--marker", pid) });

    const resumed = await calling("fake_echo", { text: "hi" }, () => run(["--mcp-config", cfg], XAI_AGENT, log));

    expect(resumed.result.code, resumed.result.output).toBe(0);
    expect(resumed.read).toEqual(["hi"]);
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "a log of a yian that passed each server alone goes on: the agent in progress keeps its own, a later one gets its own",
  async () => {
    const files = { a: marker("a.pid"), b: marker("b.pid"), c: marker("c.pid") };
    const servers = Object.fromEntries(Object.entries(files).map(([key, file]) => [key, stdio("--only", "echo", "--marker", file)]));
    const flow = await loadFlow(`id: alone
name: alone
nodes:
  first: {kind: agent, prompt: go, tools: [a]}
  second: {kind: agent, prompt: go, tools: [b], runs_after: [first]}
  third: {kind: agent, prompt: go, tools: [c], runs_after: [second]}
output: \${third.output}
`);
    const log = join(tmp, "host.jsonl");
    const env = (name: string) => (Object.hasOwn(XAI_AGENT, name) ? XAI_AGENT[name as keyof typeof XAI_AGENT] : NO_ENV(name));
    const tools = Object.fromEntries(Object.entries(servers).map(([key, options]) => [key, mcpServer(options)]));
    const crash = new Error("simulated crash");
    let offered = false;
    const freeze = (_log: unknown, record: RunRecord) => {
      if (offered) throw crash;
      offered = record instanceof NodeStepRecord && record.nodeId === "second" && record.step["kind"] === "tools_offered";
    };
    await expect(answering(() => withAppendHook(freeze, () => runFlow(flow, {}, { log, tools, env })))).rejects.toBe(crash);
    expect(existsSync(files.c)).toBe(false);

    const cfg = config(join(tmp, "cfg.json"), servers);
    const resumed = await calling("b_echo", { text: "hi" }, () => run(["--mcp-config", cfg], XAI_AGENT, log));

    expect([resumed.result.code, lastLine(resumed.result.stdout)], resumed.result.output).toEqual([0, "done"]);
    expect(resumed.read).toEqual(["hi"]);
    // The first agent had ended, so its server isn't started again; the third's starts with it.
    expect([files.a, files.b, files.c].map((file) => pids(file).length)).toEqual([1, 2, 1]);
    await expectNoChildren(...Object.values(files));
  },
  SLOW,
);

test(
  "a run an earlier yian started with a server keyed `mcp` can't go on: the name is the set's now",
  async () => {
    const log = join(tmp, "host.jsonl");
    const entry = stdio("--marker", marker());
    const env = (name: string) => (Object.hasOwn(XAI_AGENT, name) ? XAI_AGENT[name as keyof typeof XAI_AGENT] : NO_ENV(name));
    const flow = await loadFlow(granting("mcp"));
    await crashAfter(8, () => runFlow(flow, {}, { log, tools: { mcp: mcpServer(entry) }, env }));
    const before = readFileSync(log);

    const kept = await run(["--mcp-config", config(join(tmp, "cfg.json"), { mcp: entry })], XAI_AGENT, log);
    const renamed = await run(["--mcp-config", config(join(tmp, "renamed.json"), { other: entry })], XAI_AGENT, log);

    expect([kept.code, renamed.code]).toEqual([1, 1]);
    expect(kept.stderr).toContain("server 'mcp': the name is reserved");
    expect(renamed.stderr).toContain("resume failed: this run was started with MCP server 'mcp'");
    expect(readFileSync(log)).toEqual(before);
  },
  SLOW,
);

test(
  "a resume of a finished run prints its result without the config of its servers",
  async () => {
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });
    const finished = await answering(() => run([flowFile(AGENT_FLOW), "--mcp-config", cfg], XAI_AGENT));
    expect(finished.code, finished.output).toBe(0);
    const log = join(tmp, `run-${runs}.jsonl`);
    const before = readFileSync(log);

    const again = await run([], {}, log);

    expect([again.code, lastLine(again.stdout)], again.output).toEqual([0, "done"]);
    expect(readFileSync(log)).toEqual(before);
    await expectNoChildren(pid);
  },
  SLOW,
);

test(
  "a waiting run prints the command that continues it with its --mcp-config files, and that command works",
  async () => {
    const pid = marker();
    const text = `id: w
name: w
input: {m: !Inbox(str)}
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.m}"}}
  worker: {kind: agent, prompt: go, runs_after: [heard], tools: [fake]}
output: \${worker.output}
`;
    mkdirSync(join(tmp, "my servers"));
    const cfg = config(join(tmp, "my servers", "cfg.json"), { fake: stdio("--marker", pid) });
    const none = config(join(tmp, "none.json"), {});
    const given = ["--mcp-config", none, "--mcp-config", cfg];

    const waiting = await run([flowFile(text), ...given], XAI_AGENT);

    const log = join(tmp, `run-${runs}.jsonl`);
    const hint = `run waiting: heard (take)\ncontinue with: yian run --resume ${log}`;
    expect(waiting.code, waiting.output).toBe(0);
    expect(waiting.stderr).toEndWith(`${hint} --mcp-config ${none} --mcp-config '${cfg}'\n`);
    const before = readFileSync(log);
    // Nothing can move yet, so nothing needs the server: it waits on, as with the config.
    const still = await run([], {}, log);
    expect([still.code, still.stderr.endsWith(`${hint}\n`)], still.output).toEqual([0, true]);
    expect(readFileSync(log)).toEqual(before);

    await send(log, "m", "go", { env: NO_ENV });
    const sent = readFileSync(log);
    const bare = await run([], XAI_AGENT, log);
    expect([bare.code, bare.stderr]).toEqual([1, expect.stringContaining("this run was started with MCP server 'fake'")]);
    expect(readFileSync(log)).toEqual(sent);
    const resumed = await answering(() => run(given, XAI_AGENT, log));
    expect([resumed.code, lastLine(resumed.stdout)], resumed.output).toEqual([0, "done"]);
    await expectNoChildren(pid);
  },
  SLOW,
);

/** A flow whose AGENT grants the tool `tool` and the skill `skill`. */
const grantingFlow = (tool: string, skill: string) => `id: mcp_skill_resume
name: mcp_skill_resume
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [${tool}]
    skills: [${skill}]
output: \${worker.output}
`;

test(
  "a resume runs the recorded flow, not the flow file edited since",
  async () => {
    const vars = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };
    const env = (name: string) => (Object.hasOwn(vars, name) ? vars[name as keyof typeof vars] : NO_ENV(name));
    const skillDir = join(home, ".claude", "skills", "brief");
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, "SKILL.md"), "---\nname: brief\ndescription: Answer briefly.\n---\nBe brief.\n");
    const skills = loadSkills([join(home, ".claude", "skills")]);
    const flow = flowFile(grantingFlow("fake", "brief"));
    const log = join(tmp, "run.jsonl");
    const pid = marker();
    const cfg = config(join(tmp, "cfg.json"), { fake: stdio("--marker", pid) });
    // Cut after START (the run start's five records and START's three): the run records the skill,
    // and its AGENT never starts.
    const loaded = await loadFlow(grantingFlow("fake", "brief"), { searchPaths: [tmp], sourceLabel: "flow.yaml" });
    const tools = { mcp: toolGroups({ fake: mcpServer(stdio("--marker", pid)) }) };
    await crashAfter(8, () => runFlow(loaded, {}, { log, tools, skills, env }));
    // An edit the resume must not read: a tool no server has, a skill no folder holds.
    writeFileSync(flow, grantingFlow("nowhere", "missing-skill"));

    const refused = await run([flow, "--mcp-config", cfg], vars, log);
    const send = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(DONE, { headers: { "content-type": "text/event-stream" } })) as unknown as typeof fetch;
    let result;
    try {
      result = await run(["--mcp-config", cfg], vars, log);
    } finally {
      globalThis.fetch = send;
    }

    expect(refused.code).toBe(2);
    expect(refused.stderr).toContain("--resume runs the flow recorded in the log; leave out <flow>");
    expect(result.code, result.output).toBe(0);
    expect(lastLine(result.stdout)).toBe("done");
    // Only the resume started the recorded flow's agent, so its server.
    expect(pids(pid)).toHaveLength(1);
    await expectNoChildren(pid);
  },
  SLOW,
);

test.skipIf(process.platform === "win32")(
  "a user config others may write is refused before any server starts",
  async () => {
    const pid = marker();
    const user = config(join(home, ".yian", "mcp.json"), { fake: stdio("--marker", pid) });
    chmodSync(user, 0o664);

    const result = await run([toolFlow()]);

    expect(result.code).toBe(1);
    expect(flat(result.output)).toContain(`${user}: the MCP config can be changed by other users`);
    expect(existsSync(pid)).toBe(false);
  },
  SLOW,
);

test("a bad config exits with its message", async () => {
  const cfg = join(tmp, "cfg.json");
  writeFileSync(cfg, "{not json");

  const result = await run([toolFlow(), "--mcp-config", cfg]);

  expect(result.code).toBe(1);
  expect(result.output).toContain("the MCP config is not valid JSON");
});

test(
  "a server a TOOL node calls that doesn't start fails its node, naming the server",
  async () => {
    const cfg = config(join(tmp, "cfg.json"), { broken: { command: join(tmp, "missing") } });

    const result = await run([toolFlow("{broken: echo}"), "--mcp-config", cfg]);

    expect(result.code).toBe(1);
    expect(flat(result.stderr)).toContain("MCP server 'broken' didn't start");
  },
  SLOW,
);

test("a fresh run on the default log path that is refused leaves no run folder", async () => {
  const err: string[] = [];
  const code = await main(["run", toolFlow("echo"), "--quiet"], {
    stdout: { write: async () => {} },
    stderr: { write: async (text) => void err.push(text) },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (name === "HOME" ? home : undefined),
  });

  expect(code).toBe(1);
  expect(err.join("")).toContain("run failed: ");
  const runsDir = join(home, ".yian", "runs");
  expect(readdirSync(runsDir).filter((name) => !name.startsWith("index.sqlite"))).toEqual([]);
});

test("a flow that needs no mcp tool reads no config", async () => {
  const flow = flowFile(PLAIN_FLOW);
  mkdirSync(join(home, ".yian"));
  writeFileSync(join(home, ".yian", "mcp.json"), "{not json");
  const cfg = join(tmp, "cfg.json");
  writeFileSync(cfg, "{not json");

  const fromUser = await run([flow]);
  const withFlag = await run([flow, "--mcp-config", cfg]);

  expect(fromUser.code, fromUser.output).toBe(0);
  expect(lastLine(fromUser.stdout)).toBe("plain");
  expect(withFlag.code, withFlag.output).toBe(0);
});

test("one tool yian doesn't have, among its own, is enough to read the configs", async () => {
  mkdirSync(join(home, ".yian"));
  writeFileSync(join(home, ".yian", "mcp.json"), "{not json");

  const own = await answering(() => run([flowFile(granting("ask_user"))], XAI_AGENT));
  const both = await answering(() => run([flowFile(granting("ask_user, fake"))], XAI_AGENT));

  expect([own.code, lastLine(own.stdout)], own.output).toEqual([0, "done"]);
  expect([both.code, both.stdout], both.output).toEqual([1, ""]);
  expect(both.stderr).toContain("the MCP config is not valid JSON");
});

test.each([
  ["{crm: lookup}", "./crm.ts"],
  ["find", "./crm.ts:lookup"],
])("a flow whose TOOL node calls tool module tool %s reads no config", async (toolId, ref) => {
  writeFileSync(
    join(tmp, "crm.ts"),
    'export const lookup = { name: "lookup", description: "Find.", parameters: { type: "object" }, execute: () => "Ada" };\n',
  );
  const uses = `uses:\n  ${ref === "./crm.ts" ? "crm" : "find"}: ${ref}\n`;
  const flow = flowFile(`id: crm\nname: crm\n${uses}nodes:\n  call: {kind: call, call: ${toolId}}\noutput: \${call.output}\n`);
  mkdirSync(join(home, ".yian"));
  writeFileSync(join(home, ".yian", "mcp.json"), "{not json");

  const result = await run([flow]);

  expect(result.code, result.output).toBe(0);
  expect(lastLine(result.stdout)).toBe("Ada");
});

test(
  "config warnings print as warning lines",
  async () => {
    const cfg = config(join(tmp, "cfg.json"), { fake: { ...stdio(), timeout: 5 } });

    const result = await run([toolFlow(), "--mcp-config", cfg]);

    expect(result.code, result.output).toBe(0);
    const stderr = flat(result.stderr);
    expect(stderr).toContain("warning: ");
    expect(stderr).toContain("server 'fake': ignoring unknown key 'timeout'");
  },
  SLOW,
);

test("a server named like a registered tool exits", async () => {
  const shadowed = new FunctionTool({
    name: "shadowed",
    description: "A registered tool a server may not shadow.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => "shadowed",
  });
  TOOL_REGISTRY.set("shadowed", shadowed);
  const pid = marker();
  const cfg = config(join(tmp, "cfg.json"), { shadowed: stdio("--marker", pid) });
  let result;
  try {
    result = await run([toolFlow(), "--mcp-config", cfg]);
  } finally {
    TOOL_REGISTRY.delete("shadowed");
  }

  expect(result.code).toBe(1);
  expect(result.output).toContain(
    `${cfg}: server 'shadowed': the name is reserved (a registered tool or a yian built-in: take, sleep, ask, ` +
      "ask_user, load_skill, background_list, background_wait, background_cancel, mcp)",
  );
  expect(existsSync(pid)).toBe(false);
});

test("a server named ask user exits", async () => {
  const cfg = config(join(tmp, "cfg.json"), { ask_user: stdio() });

  const result = await run([toolFlow(), "--mcp-config", cfg]);

  expect(result.code).toBe(1);
  expect(result.output).toContain("'ask_user'");
});

test("a server named after a built-in exits", async () => {
  const cfg = config(join(tmp, "cfg.json"), { take: stdio() });

  const result = await run([toolFlow(), "--mcp-config", cfg]);

  expect(result.code).toBe(1);
  expect(result.output).toContain(`${cfg}: server 'take': the name is reserved`);
});

test("a later file disables a user server", async () => {
  const pid = marker();
  config(join(home, ".yian", "mcp.json"), { fake: stdio("--marker", pid) });
  const cfg = config(join(tmp, "cfg.json"), { fake: { disabled: true } });

  const result = await run([toolFlow(), "--mcp-config", cfg]);

  expect(result.code).toBe(1);
  expect(flat(result.output)).toContain("TOOL node 'call' names {fake: echo}: unknown tool group 'fake'");
  expect(existsSync(pid)).toBe(false);
});

test("a TypeError, a RangeError or an Error yian didn't throw is a bug, with its stack", async () => {
  const cfg = config(join(tmp, "cfg.json"), { fake: stdio() });
  const flow = toolFlow();
  const claim = McpServer.prototype.claimForRun;
  const thrown = async (error: Error, ...args: string[]) => {
    McpServer.prototype.claimForRun = () => {
      throw error;
    };
    try {
      return await run([flow, "--mcp-config", cfg, ...args]);
    } finally {
      McpServer.prototype.claimForRun = claim;
    }
  };

  const typeBug = await thrown(new TypeError("Cannot read properties of undefined (reading 'x')"));
  const rangeBug = await thrown(new RangeError("Maximum call stack size exceeded"));
  const plainBug = await thrown(new Error("no module named 'x'"));
  // Known by its class, not its message.
  const worded = await thrown(new Error("MCP servers need the MCP SDK; install it"));
  const json = await thrown(new Error("no module named 'x'"), "--json");
  const typeSetup = await thrown(new YianTypeError("a bad value"));
  const rangeSetup = await thrown(new YianRangeError("a value out of range"));

  // `main` prints its stack, not a `run failed:` line, and exits 70.
  for (const bug of [typeBug, rangeBug, plainBug, worded, json]) {
    expect(bug.code).toBe(70);
    expect(bug.stderr).toContain("\n    at ");
    expect(bug.stderr).not.toContain("run failed:");
  }
  expect(typeBug.stderr).toContain("TypeError: Cannot read properties of undefined (reading 'x')\n    at ");
  // So a host reading --json tells a crash, with no document, from a reported failure.
  expect(json.stdout).toBe("");
  expect([typeSetup.code, rangeSetup.code]).toEqual([1, 1]);
  expect(typeSetup.output).toContain("run failed: a bad value");
  expect(rangeSetup.output).toContain("run failed: a value out of range");
});

test("a missing mcp sdk is a host error", async () => {
  const cfg = config(join(tmp, "cfg.json"), { fake: stdio() });
  const flow = toolFlow("{fake: echo}");
  const openForRun = McpServer.prototype.openForRun;
  McpServer.prototype.openForRun = () => Promise.reject(new McpSdkMissingError("MCP servers need the MCP SDK; install it"));
  let reported;
  try {
    reported = await run([flow, "--mcp-config", cfg]);
  } finally {
    McpServer.prototype.openForRun = openForRun;
  }
  expect(reported.code).toBe(1);
  expect(reported.output).toContain("run failed: MCP servers need the MCP SDK; install it");
});
