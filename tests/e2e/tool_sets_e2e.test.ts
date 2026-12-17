/**
 * A chat whose tool set changes between its turns, over stub MCP servers: what each agent is
 * offered and the gate sees, a call held, one refused and one cut off when its server is gone, and
 * what of a server's spec the log and the models see.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { ChildFlows, type ChildStatus } from "../../src/child_flows.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { type Response, ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { advance, agentCall, agentCalls, close, pendingCalls, release, runFlow, send } from "../../src/run.ts";
import { NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import { pending } from "../../src/tools/context.ts";
import { type FunctionTool, tool } from "../../src/tools/function_tools.ts";
import type { BeforeToolCall, GatedCall } from "../../src/tools/gate.ts";
import { type McpServer, mcpServer, type McpServerOptions } from "../../src/tools/mcp.ts";
import { toolGroups } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { startHttpServer } from "../fixtures/mcp/fake_server.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import {
  hostEnv,
  keysOf,
  killMarkers,
  namedOptions,
  pids,
  stdioOptions,
  strayProcesses,
  withoutHostOnlyFields,
} from "../helpers/mcp_helpers.ts";
import { callReply, Crash, rejected, serving, textReply, userText } from "../helpers/run_state_fixtures.ts";
import { heldScheduler } from "../helpers/schedulers.ts";

// Each turn starts server processes; the default 5 s is too tight on a loaded machine.
const SLOW = 60_000;
const markers: string[] = [];
let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-tool-sets-"));
});

afterEach(() => {
  killMarkers(markers.splice(0));
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

/**
 * Each turn takes the messages that came and replies to them; the last, once the inbox is closed,
 * has 'none'. The first also looks something up. `reply` may call the flow `triage`, whose last step
 * calls the server `bad` itself.
 */
const CHAT = `
id: tool_sets
name: tool_sets
llm_config: {provider: openai, model: test-model}
input:
  owner_messages: !Inbox(Message)
typedefs:
  State: {turn: int, replies: list(str), closed: bool}
defs:
  triage:
    description: Sort a message.
    input: {text: !str}
    nodes:
      sort: {kind: agent, tools: [mcp], input: {text: "\${input.text}"}, prompt: "\${text}"}
      file: {kind: call, call: {bad: echo}, input: {text: "\${sort.output}"}}
    output: \${file.output}
  look:
    nodes:
      check: {kind: agent, tools: [{github: [echo]}], prompt: Check.}
    output: \${check.output}
  answer:
    input: {said: !list(Message), turn: !int, owner_messages: !Inbox(Message)}
    nodes:
      reply:
        kind: agent
        tools: [mcp, triage]
        input: {said: "\${input.said}"}
        steer_inbox: \${input.owner_messages}
        output: !Optional(str)
        prompt: ["\${said}"]
      first:
        kind: case
        depends_on: [reply]
        cases: [{when: "\${input.turn == 1}", then: looked}]
      looked: {kind: call, call: look}
    output: \${reply.output}
  turn:
    input: {turn: !int, replies: !list(str), closed: !bool, owner_messages: !Inbox(Message)}
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.owner_messages}", take: all}}
      route:
        kind: case
        cases: [{when: "\${heard.output.events != []}", then: answered}]
      answered:
        kind: call
        call: answer
        input: {said: "\${heard.output.events}", turn: "\${input.turn}", owner_messages: "\${input.owner_messages}"}
    output: !State
      turn: \${input.turn + 1}
      replies: \${input.replies + [answered.output :- "none"]}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input: {turn: 1, replies: [], closed: false, owner_messages: "\${input.owner_messages}"}
    while: not closed
output: \${chat.output.replies}
`;

/** Values no model and no record may see; each part of a server's spec holds one of its kind. */
const SECRETS = {
  env: "ENVMARK-0123456789",
  arg: "ARGMARK-0123456789",
  value: "VALUEMARK-0123456789",
  header: "HEADERMARK-0123456789",
  user: "USERMARK-0123456789",
  password: "PASSMARK-0123456789",
  query: "QUERYMARK-0123456789",
};
/** Parts of the stdio servers' command paths and folders, which only the host may read. */
const PATHS = ["PATHMARK", "namemark", "CWDMARK"];

/**
 * An unopened server with no label, which its command's file name is then: the command
 * `<dir>/PATHMARK-<key>/namemark-<key>`, which runs the shell text `body` (`null`: no such file) in
 * the folder `<dir>/CWDMARK-<key>` with `args`.
 */
function marked(key: string, body: string | null, args: string[], more: Partial<McpServerOptions> = {}): McpServer {
  const [folder, cwd] = [join(dir, `PATHMARK-${key}`), join(dir, `CWDMARK-${key}`)];
  for (const each of [folder, cwd]) mkdirSync(each, { recursive: true });
  const command = join(folder, `namemark-${key}`);
  if (body !== null) writeFileSync(command, `#!/bin/sh\n${body}\n`, { mode: 0o755 });
  return mcpServer({ command, args, cwd, env: { TOKEN: SECRETS.env }, ...more } as McpServerOptions);
}

/** The server `github`, whose tools are `echo` and `add`, at `version`; each start adds its pid to `marker`. */
function github(marker: string, version: string, more: Partial<McpServerOptions> = {}): McpServer {
  const { command, args } = stdioOptions("--only", "echo,add", "--marker", marker, "--name", SECRETS.arg, `--name=${SECRETS.value}`);
  return marked("github", `exec "${command}" "$@"`, args, { version, ...more });
}

/** A host tool `name` that answers `<name> ran`. */
function hostTool(name: string): FunctionTool {
  return tool({ name, description: `The ${name} tool.`, parameters: { type: "object", properties: {} }, execute: () => `${name} ran` });
}

/** The names of the tools in each request of `model`. */
function offers(model: ScriptedModel): string[][] {
  return model.requests.map((request) => request.tools.map(({ name }) => name));
}

/** The results after the last reply in request `index` of `model`, each with whether it is an error. */
function results(model: ScriptedModel, index: number): [string, boolean][] {
  const { messages } = model.requests[index]!;
  const parts = messages.slice(messages.findLastIndex(({ role }) => role === "assistant")).flatMap((message) => message.parts);
  return parts.filter((part) => part instanceof ToolResultPart).map((part) => [part.content as string, part.isError]);
}

/** The steps of `kind` the log at `log` holds. */
function stepsOf(log: string, kind: string): JsonObject[] {
  return readRunLog(log).flatMap(({ record }) =>
    record instanceof NodeStepRecord && record.step["kind"] === kind ? [record.step as JsonObject] : [],
  );
}

test(
  "a chat whose tool set changes between its turns",
  async () => {
    const log = join(dir, "run.jsonl");
    const marker = join(dir, "github-pids");
    markers.push(marker);
    const env = hostEnv(dir);
    const flow = await loadFlow(CHAT);
    const models: ScriptedModel[] = [];
    let asked: [string, string, GatedCall["source"]][] = [];
    /** A host call's options: a set of `members`, a model that gives `replies`, and a gate that decides as `decide`. */
    const given = (members: Record<string, McpServer | FunctionTool[]>, replies: Response[], decide?: BeforeToolCall) => {
      const model = new ScriptedModel(replies);
      models.push(model);
      asked = [];
      const beforeToolCall: BeforeToolCall = (call, options) => {
        asked.push([call.node.split("/").at(-1)!, call.tool, call.source]);
        return decide?.(call, options);
      };
      return { model, options: { log, env, tools: { mcp: toolGroups(members) }, models: serving(model, env), beforeToolCall } };
    };
    /** Send the person's message `text`, then advance the run until it waits. */
    const turn = async ({ options }: ReturnType<typeof given>, text: string) => {
      await send(log, "owner_messages", userText(text), { env });
      expect((await advance(options)).status).toBe("waiting");
    };
    const linear = () => mcpServer(namedOptions("search_issues"));
    const mcp = (server: string, name: string) => ({ kind: "mcp" as const, server, tool: name });
    const http = await startHttpServer({ only: ["echo"] });
    try {
      // The start needs every server the flow names, and opens none.
      const secretArgs = [SECRETS.arg, `--token=${SECRETS.value}`];
      const bad = () => marked("bad", null, secretArgs);
      const start = given({ github: github(marker, "v1"), bad: bad() }, []);
      expect((await runFlow(flow, {}, start.options)).status).toBe("waiting");
      expect(pids(marker)).toEqual([]);

      // Turn 1: the set's groups are offered to each agent that grants them, and a note says which
      // aren't. The gate sees every agent's calls, each under its group's own key.
      const query = `?token=${SECRETS.query}`;
      const headers = { "x-secret": `Bearer ${SECRETS.header}` };
      const signedIn = http.url.replace("://", `://${SECRETS.user}:${SECRETS.password}@`);
      const one = given(
        {
          github: github(marker, "v1"),
          notes: [hostTool("read"), hostTool("write")],
          web: mcpServer({ url: `${http.url}${query}`, headers }),
          bad: bad(),
          // It says all it was given, then ends.
          loud: marked("loud", 'read -r _; echo "cwd ${PWD##*/} env $TOKEN args $*" >&2; exit 1', secretArgs),
          locked: mcpServer({ url: `${signedIn}${query}`, headers }),
          background: mcpServer(namedOptions("wait", "list")),
        },
        [
          callReply(["triage", { text: "sort this" }, "c1"]),
          callReply(["github_echo", { text: "a" }, "c2"], ["notes_read", {}, "c3"]),
          textReply("sorted"),
          callReply(["github_echo", { text: "b" }, "c4"], ["web_echo", { text: "w" }, "c5"]),
          textReply("hello"),
          callReply(["github_echo", { text: "c" }, "c6"]),
          textReply("looked"),
        ],
      );
      await turn(one, "hi");
      const first = ["github_echo", "github_add", "notes_read", "notes_write", "web_echo"];
      expect(offers(one.model)).toEqual([
        [...first, "triage"],
        first,
        first,
        [...first, "triage"],
        [...first, "triage"],
        ["github_echo"],
        ["github_echo"],
      ]);
      const notes = (model: ScriptedModel) => model.requests[0]!.messages[0]!.text().split("\n\n").slice(1);
      expect(notes(one.model)).toEqual([
        "The tools of MCP server 'bad' aren't offered: it didn't start.",
        "The tools of MCP server 'loud' aren't offered: it didn't start.",
        "The tools of MCP server 'locked' aren't offered: it didn't start.",
        "The tools of MCP server 'background' aren't offered: their names can't be used here.",
      ]);
      expect(asked).toEqual([
        ["reply", "triage", { kind: "flow", flow: "triage", library: null, path: null, def: "triage", fillings: [] }],
        ["sort", "github_echo", mcp("github", "echo")],
        ["sort", "notes_read", { kind: "host", group: "notes", tool: "read" }],
        ["reply", "github_echo", mcp("github", "echo")],
        ["reply", "web_echo", mcp("web", "echo")],
        ["check", "github_echo", mcp("github", "echo")],
      ]);
      expect(results(one.model, 2)).toEqual([["a", false], ["read ran", false]]);
      // The flow tool's own step calls a server that doesn't start: its caller reads the key only.
      expect(results(one.model, 3)).toEqual([["Flow triage failed at node file (node.execute): MCP server 'bad' didn't start (McpConnectError)", true]]);
      expect(results(one.model, 4)).toEqual([["b", false], ["w", false]]);
      const leftOut = stepsOf(log, "tools_offered")[0]!["left_out"] as JsonObject[];
      expect(leftOut.map(({ group, reason }) => [group, reason])).toEqual([
        ["bad", "didnt_start"],
        ["loud", "didnt_start"],
        ["locked", "didnt_start"],
        ["background", "reserved_name"],
      ]);
      expect(pids(marker)).toHaveLength(1);

      // Turn 2: `github` at the version the run listed doesn't start. Nothing is said of what left.
      const two = given({ github: github(marker, "v1"), linear: linear() }, [callReply(["linear_search_issues", {}, "c1"]), textReply("found")]);
      await turn(two, "search");
      const second = ["github_echo", "github_add", "linear_search_issues", "triage"];
      expect(offers(two.model)).toEqual([second, second]);
      expect(notes(two.model)).toEqual([]);
      expect([results(two.model, 1), asked]).toEqual([
        [["search_issues ran", false]],
        [["reply", "linear_search_issues", mcp("linear", "search_issues")]],
      ]);
      expect(pids(marker)).toHaveLength(1);

      // Turn 3: the gate holds a call of `github`. Without the server nothing runs, and once the
      // host allows the call it is refused.
      const held = given({ github: github(marker, "v1"), linear: linear() }, [callReply(["github_echo", { text: "x" }, "c1"])], () => pending());
      await turn(held, "echo x");
      const [call] = pendingCalls(log);
      expect([call!.tool, asked.length]).toEqual(["github_echo", 1]);
      const without = given({ linear: linear() }, []);
      expect((await advance(without.options)).status).toBe("waiting");
      expect([pendingCalls(log), without.model.requests]).toEqual([[call!], []]);
      await release(log, call!.callId, { env });
      const refused = given({ linear: linear() }, [textReply("no github")]);
      expect((await advance(refused.options)).status).toBe("waiting");
      expect(results(refused.model, 0)).toEqual([["MCP server 'github' isn't available now", true]]);
      expect([offers(refused.model), asked]).toEqual([[second], []]);
      expect(pids(marker)).toHaveLength(1);

      // Turn 4: `github` is back, at a new version and without one of its tools, and is listed again.
      const back = () => github(marker, "v2", { tools: { deny: ["add"] } });
      const four = given({ github: back() }, [textReply("back")]);
      await turn(four, "again");
      const fourth = ["github_echo", "triage"];
      expect(offers(four.model)).toEqual([fourth]);
      const listings = stepsOf(log, "tools_listed").filter(({ group }) => group === "github");
      const listed = listings.map(({ version, deny, tools }) => [version, deny, (tools as JsonObject[]).map(({ name }) => name)]);
      expect(listed).toEqual([["v1", null, ["echo", "add"]], ["v2", ["add"], ["echo"]]]);
      expect(pids(marker)).toHaveLength(2);

      // Turn 5: a crash cuts a call the gate allowed before its result. Without the server the model
      // reads that the call may have run, and the agent keeps the tools it was offered.
      const cut = given({ github: back() }, [callReply(["github_echo", { text: "y" }, "c1"])]);
      const crash = new Crash("before the call's result");
      const cutting = withAppendHook(
        (_log, record) => {
          if (record instanceof NodeStepRecord && record.step["kind"] === "tool_result") throw crash;
        },
        () => rejected(turn(cut, "echo y")),
      );
      expect(await cutting).toBe(crash);
      expect([asked.length, pids(marker).length]).toEqual([1, 3]);
      const last = given({ linear: linear() }, [textReply("unsure")]);
      expect((await advance(last.options)).status).toBe("waiting");
      expect([offers(last.model), results(last.model, 0)]).toEqual([[fourth], [[TOOL_OUTCOME_UNKNOWN, true]]]);
      expect(pids(marker)).toHaveLength(3);

      await close(log, "owner_messages", { env });
      const done = await advance(given({}, []).options);
      expect([done.status, done.output]).toEqual(["succeeded", ["hello", "found", "no github", "back", "unsure", "none"]]);
    } finally {
      await http.stop();
    }
    // Each request the models got can be built again from the log.
    for (const each of agentCalls(log)) {
      const view = await agentCall(log, each);
      expect([view.request === null, view.digestMismatch], `${each.nodeId} ${each.n}`).toEqual([false, false]);
    }
    // No model saw any part of a spec. The log holds no secret, and a command's path or folder only
    // in the fields that only the host reads.
    const requests = JSON.stringify(models.flatMap((model) => model.requests));
    for (const leaked of [...PATHS, ...Object.values(SECRETS)]) expect(requests).not.toContain(leaked);
    const text = readFileSync(log, "utf8");
    for (const leaked of Object.values(SECRETS)) expect(text).not.toContain(leaked);
    expect(text).toContain(join("PATHMARK-bad", "namemark-bad"));
    expect(text).toContain("cwd CWDMARK-loud env [REDACTED] args [REDACTED] [REDACTED]");
    const records = withoutHostOnlyFields(log);
    for (const leaked of PATHS) expect(JSON.stringify(records)).not.toContain(leaked);
    const keys = keysOf(records);
    for (const field of ["command", "args", "cwd", "env", "url", "headers"]) expect(keys.has(field)).toBe(false);
  },
  SLOW,
);

test(
  "a child run of the chat is offered what the host's set holds at each of its turns",
  async () => {
    const marker = join(dir, "github-pids");
    markers.push(marker);
    const env = hostEnv(dir);
    const model = new ScriptedModel(["one", "looked", "two", "three"].map((text) => textReply(text)));
    // Its start needs every server the flow names; a later turn may go without one.
    const sets = [
      () => ({ github: github(marker, "v1"), bad: marked("bad", null, []) }),
      () => ({ notes: [hostTool("read")] }),
      () => ({ github: github(marker, "v2", { tools: { deny: ["add"] } }), notes: [hostTool("read"), hostTool("write")] }),
    ];
    let current = sets[0]!;
    const children = new ChildFlows({
      codeRoot: dir,
      logDir: join(dir, "runs"),
      env,
      llmConfig: {},
      models: serving(model, env),
      scheduler: heldScheduler().scheduler,
      skillsFor: () => null,
      preflight: () => {},
      memories: { bind: () => ({}), drift: (drift) => `drift ${drift.input}`, scrub: (error) => error },
      tools: () => ({ mcp: toolGroups(current()) }),
    });
    try {
      const owner = children.owner({ runId: "chat-1", group: "flows", label: "yian-chat", people: ["the user"] });
      const { id, log } = await owner.start(await loadFlow(CHAT), {});
      let status: ChildStatus = await children.next(id);
      for (const set of sets) {
        current = set;
        status = await children.message(id, "owner_messages", "hi");
        while (status.status === "running") status = await children.next(id, status.seq);
        expect(status.status, status.note ?? "").toBe("waiting");
      }
      expect(offers(model)).toEqual([
        ["github_echo", "github_add", "triage"],
        ["github_echo"],
        ["notes_read", "triage"],
        ["github_echo", "notes_read", "notes_write", "triage"],
      ]);
      const listed = stepsOf(log, "tools_listed").map(({ group, version }) => [group, version]);
      expect(listed).toEqual([["github", "v1"], ["notes", null], ["github", "v2"], ["notes", null]]);
    } finally {
      await children.dispose();
    }
  },
  SLOW,
);
