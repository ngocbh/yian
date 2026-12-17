/**
 * `stepTools` reads, from a flow and with nothing run, what its steps call themselves, which
 * `beforeToolCall` never sees: each tool with where it comes from, or `run` while yian can't tell,
 * and each flow before its own steps; for the whole flow, or for one flow an agent grants, as the
 * hook's call names it.
 */

import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { ComposedFlow } from "../src/compose/build/pipeline.ts";
import { loadFlow, loadFlowSource, type LoadOptions } from "../src/compose/loader.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { AgentNode } from "../src/nodes/agent/node.ts";
import type { Node } from "../src/nodes/base.ts";
import { CallNode } from "../src/nodes/call/node.ts";
import { ToolNode } from "../src/nodes/tool/node.ts";
import { loadRecordedFlow, runFlow, runStartTools, type StepTool, stepTools, type StepToolSource } from "../src/run.ts";
import { tool } from "../src/tools/function_tools.ts";
import type { BeforeToolCall } from "../src/tools/gate.ts";
import { mcpServer } from "../src/tools/mcp.ts";
import { type ToolEntry, toolGroups } from "../src/tools/registry.ts";
import { YianRangeError, YianTypeError } from "../src/typesys/errors.ts";
import { hostEnv, stdioOptions, strayProcesses } from "./helpers/mcp_helpers.ts";
import { callReply, graph, NO_ENV, serving, textReply } from "./helpers/run_state_fixtures.ts";

let tmp: string;

const MODULE = `
const named = (name) => ({ name, description: name, parameters: { type: "object", properties: {} }, execute: () => name });
export const quote = named("quote");
export const refund = named("refund");
`;

beforeAll(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-step-tools-")));
  writeFileSync(join(tmp, "tools.ts"), MODULE);
  writeFileSync(join(tmp, "code.ts"), 'import { quote } from "./tools.ts";\nexport const sell = () => quote.execute();\n');
  writeFileSync(join(tmp, "ref.txt"), "./tools.ts:refund\n");
  writeFileSync(
    join(tmp, "kid.yaml"),
    "id: kid_id\nname: kid\ndescription: A kid.\nuses: {price: ./tools.ts:quote}\n" +
      "nodes:\n  s: {kind: call, call: price}\n  t: {kind: call, call: {github: merge}}\noutput: ${s.output}\n",
  );
  writeFileSync(
    join(tmp, "shelf.yaml"),
    "id: shelf_id\nname: shelf\nuses: {shop: ./tools.ts}\ndefs:\n" +
      "  greet:\n    description: Greet.\n    nodes: {g: {kind: call, call: {shop: quote}}}\n    output: ${g.output}\n" +
      "  part:\n    description: Part.\n    nodes: {p: {kind: call, call: search}}\n    output: ${p.output}\n",
  );
});

afterAll(() => {
  rmSync(tmp, { recursive: true, force: true });
  expect(strayProcesses()).toEqual([]);
});

/** Load a flow whose file has every kind of callable, with `nodes` (lines under `nodes:`) and `inputs` (under `input:`). */
function load(nodes: string, inputs = ""): Promise<ComposedFlow> {
  const text = `id: app
name: app
llm_config: {provider: openai, model: test-model}
input:
  lessons: !FileMemory
${inputs}uses:
  crm: ./tools.ts
  one: ./tools.ts:quote
  kept: !include ./ref.txt
  kid: ./kid
  twin: ./kid
  shelf: ./shelf
defs:
  local:
    description: A def.
    nodes: {t: {kind: call, call: search}}
    output: \${t.output}
nodes:
${nodes}`;
  return loadFlow(text, { searchPaths: [tmp], baseDir: tmp, sourceLabel: "app.yaml" });
}

/** A host tool, which takes anything. */
const host = (name: string) => tool({ name, description: name, parameters: { type: "object", properties: {} }, execute: () => name });

const run = (group: string | null, name: string): StepToolSource => ({ kind: "run", group, tool: name });
const module = (alias: string, ref: string, name: string): StepToolSource => ({ kind: "module", alias, ref, export: name, path: join(tmp, "tools.ts") });
const memory: StepToolSource = { kind: "memory", input: "lessons", tool: "list" };
/** The path of `file` in `tmp`; `null` for none. */
const at = (file: string | null) => (file === null ? null : join(tmp, file));
/** The flow called `name`, written in `file` (`null` for none), as its def `def` (`null` for all of it), filled by `fillings`. */
const flow = (
  name: string,
  file: string | null,
  def: string | null,
  library: string | null = null,
  fillings: readonly (string | null)[] = [],
): StepToolSource => ({ kind: "flow", flow: name, library, path: at(file), def, fillings: fillings.map(at) });
/** The def `name` of the file `load` gives. */
const own = (name: string) => flow(name, "app.yaml", name);

/** Each entry as `[node, source]`, its site after them when it has one. */
const shown = (entries: readonly StepTool[]): unknown[] =>
  entries.map(({ node, site, source }) => (site === null ? [node, source] : [node, source, site]));

// Each row: what node `n` is, its lines, and the entries it gives.
test.each<[string, string, () => unknown[]]>([
  ["a bare name", "  n: {kind: call, call: search}\n", () => [["n", run(null, "search")]]],
  ["a group's tool", "  n: {kind: call, call: {github: merge}}\n", () => [["n", run("github", "merge")]]],
  ["a module's tool", "  n: {kind: call, call: {crm: refund}}\n", () => [["n", module("crm", "./tools.ts", "refund")]]],
  ["a module's one export", "  n: {kind: call, call: one}\n", () => [["n", module("one", "./tools.ts:quote", "quote")]]],
  ["an included module ref", "  n: {kind: call, call: kept}\n", () => [["n", module("kept", "./tools.ts:refund\n", "refund")]]],
  ["a memory's tool", "  n: {kind: call, call: {lessons: list}}\n", () => [["n", memory]]],
  ["a built-in", "  n: {kind: call, call: sleep, input: {for: 1s}}\n", () => [["n", { kind: "builtin", tool: "sleep" }]]],
  ["a def", "  n: {kind: call, call: local}\n", () => [["n", own("local")], ["n/t", run(null, "search")]]],
  [
    "a flow of another file, under its alias",
    "  n: {kind: call, call: kid}\n",
    () => [["n", flow("kid", "kid.yaml", null)], ["n/s", module("price", "./tools.ts:quote", "quote")], ["n/t", run("github", "merge")]],
  ],
  [
    "a library's def",
    "  n: {kind: call, call: {shelf: greet}}\n",
    () => [["n", flow("greet", "shelf.yaml", "greet", "shelf")], ["n/g", module("shop", "./tools.ts", "quote")]],
  ],
  [
    "a map over a tool",
    "  n: {kind: map, over: \"${['a']}\", call: {crm: quote}}\n",
    () => [["n", module("crm", "./tools.ts", "quote"), "map node 'n'"]],
  ],
  ["a map over a memory's tool", "  n: {kind: map, over: \"${['a']}\", call: {lessons: list}}\n", () => [["n", memory, "map node 'n'"]]],
  [
    "a loop over a tool",
    "  n: {kind: loop, max: 2, on_max_exceeded: output, call: search, input: {q: a}, until: \"true\"}\n",
    () => [["n", run(null, "search"), "loop node 'n'"]],
  ],
  ["a map over a flow", "  n: {kind: map, over: \"${['a']}\", call: local}\n", () => [["n", own("local")], ["n/t", run(null, "search")]]],
  [
    "a map's own nodes",
    "  n:\n    kind: map\n    over: \"${['a']}\"\n    nodes:\n      x: {kind: call, call: search}\n      y: {kind: call, call: local}\n    output: ${x.output}\n",
    () => [["n/x", run(null, "search")], ["n/y", own("local")], ["n/y/t", run(null, "search")]],
  ],
  [
    "inline calls",
    "  n:\n    kind: code\n    code: return 1\n    output: !int\n    input:\n" +
      "      a: call(github.merge)\n      b: call(crm.quote)\n      c: call(lessons.list)\n      d: call(local)\n",
    () => [
      ["__call_0", run("github", "merge"), "node 'n' input 'a' call(github.merge)"],
      ["__call_1", module("crm", "./tools.ts", "quote"), "node 'n' input 'b' call(crm.quote)"],
      ["__call_2", memory, "node 'n' input 'c' call(lessons.list)"],
      ["__call_3", own("local")],
      ["__call_3/t", run(null, "search")],
    ],
  ],
  // What the code calls is its own business.
  ["a CODE node whose module calls a tool", "  n: {kind: code, code: './code.ts:sell', output: !str }\n", () => []],
  ["an agent, with what it grants", "  n: {kind: agent, prompt: hi, tools: [local, kid, shelf, crm, search, lessons]}\n", () => []],
])("stepTools lists %s", async (_what, nodes, entries) => {
  expect(shown(stepTools(await load(nodes)))).toEqual(entries());
});

test("stepTools lists a take and an ask as built-ins", async () => {
  const nodes = "  n: {kind: call, call: take, input: {from: \"${input.box}\"}}\n  m: {kind: call, call: ask, input: {prompt: hi}}\n";
  expect(shown(stepTools(await load(nodes, "  box: !Inbox(str)\n")))).toEqual([
    ["n", { kind: "builtin", tool: "take" }],
    ["m", { kind: "builtin", tool: "ask" }],
  ]);
});

test("a library on its own lists each def's steps under the def, and a flow with no calls lists none", async () => {
  const library = await loadFlow("id: l\nname: l\nuses: {shop: ./tools.ts}\ndefs:\n" +
    "  greet: {nodes: {g: {kind: call, call: {shop: quote}}}, output: \"${g.output}\"}\n" +
    "  part: {nodes: {p: {kind: call, call: greet}}, output: \"${p.output}\"}\n", { searchPaths: [tmp], baseDir: tmp });
  const quote = module("shop", "./tools.ts", "quote");
  expect(shown(stepTools(library))).toEqual([["greet/g", quote], ["part/p", flow("greet", null, "greet")], ["part/p/g", quote]]);
  expect(stepTools(await load("  n: !str hi\n"))).toEqual([]);
});

test("a flow built in code lists its TOOL and CALL nodes", () => {
  const inner = graph([new ToolNode("t", { toolId: { group: "github", name: "merge" } })], [["__start__", "t"], ["t", "__end__"]]);
  const nodes = [new ToolNode("first", { toolId: "search" }), new CallNode("second", { flowId: "inner", child: inner })];
  const built = new ComposedFlow(graph(nodes, [["__start__", "first"], ["first", "second"], ["second", "__end__"]]));
  const entries = [["first", run(null, "search")], ["second", flow("inner", null, null)], ["second/t", run("github", "merge")]];
  expect(shown(stepTools(built))).toEqual(entries);
  expect(stepTools(built.compiled)).toEqual(stepTools(built));
});

const del = host("del");

/** An MCP server that is never opened: its command doesn't exist. */
const unopened = () => mcpServer({ command: join(tmp, "missing") });

// Each row: what node `n` calls, the run's tools, and the source they give it.
test.each<[string, string, () => Readonly<Record<string, ToolEntry>>, StepToolSource]>([
  ["a top-level tool", "search", () => ({ search: host("search") }), { kind: "host", group: null, tool: "search" }],
  ["a group's tool", "{web: search}", () => ({ web: [host("search")] }), { kind: "host", group: "web", tool: "search" }],
  ["the one group tool of a bare name", "search", () => ({ web: [host("search")] }), { kind: "host", group: "web", tool: "search" }],
  ["a server's tool, unopened", "{web: search}", () => ({ web: unopened() }), { kind: "mcp", server: "web", tool: "search" }],
  ["a server's tool of its own name", "web", () => ({ web: unopened() }), { kind: "mcp", server: "web", tool: "web" }],
  ["a set's array", "{web: search}", () => ({ all: toolGroups({ web: [host("search")] }) }), { kind: "host", group: "web", tool: "search" }],
  ["a set's server", "{web: search}", () => ({ all: toolGroups({ web: unopened() }) }), { kind: "mcp", server: "web", tool: "search" }],
  // What run start refuses stays unknown.
  ["no tool", "search", () => ({}), run(null, "search")],
  ["a tool of two groups", "search", () => ({ web: [host("search")], files: [host("search")] }), run(null, "search")],
  ["a tool its group lacks", "{web: search}", () => ({ web: [host("crawl")] }), run("web", "search")],
  ["a tool its set's array lacks", "{web: search}", () => ({ all: toolGroups({ web: [host("crawl")] }) }), run("web", "search")],
  // A bare name never reaches a tool of a server the run opens, nor a set's.
  ["a bare name beside an unopened server", "search", () => ({ web: unopened() }), run(null, "search")],
  ["a bare name of a set's tool", "search", () => ({ all: toolGroups({ web: [host("search")] }) }), run(null, "search")],
  // A rule may name any group that holds the tool.
  ["a bare name of one tool in two groups", "del", () => ({ all: [del], github: [del] }), run(null, "del")],
  ["a bare name of one tool in a group and a set's array", "del", () => ({ all: [del], set: toolGroups({ github: [del] }) }), run(null, "del")],
  ["a bare name of one tool on its own and in a set's array", "del", () => ({ del, set: toolGroups({ github: [del] }) }), run(null, "del")],
  ["a tool in two groups, by its group", "{github: del}", () => ({ all: [del], github: [del] }), { kind: "host", group: "github", tool: "del" }],
  // A resume may read these the other way, by what its run started with.
  ["a bare name of a server and a group's tool", "search", () => ({ web: [host("search")], search: unopened() }), run(null, "search")],
  [
    "a bare name of a set's member and a group's tool",
    "search",
    () => ({ web: [host("search")], all: toolGroups({ search: [host("search")] }) }),
    run(null, "search"),
  ],
])("the run's tools tell %s", async (_what, call, tools, source) => {
  const read = await load(`  n: {kind: call, call: ${call}}\n`);
  expect(shown(stepTools(read, { tools: tools() }))).toEqual([["n", source]]);
  expect(stepTools(read, { tools: null })[0]!.source.kind).toBe("run");
});

test("the run's tools change no other source, and are refused as a run refuses them", async () => {
  const read = await load("  n: {kind: call, call: {crm: quote}}\n  m: {kind: call, call: sleep, input: {for: 1s}}\n");
  expect(stepTools(read, { tools: { crm: [host("quote")] } })).toEqual(stepTools(read));
  expect(() => stepTools(read, { tools: { search: 5 as unknown as ToolEntry } })).toThrow(YianTypeError);
});

test(
  "a server the host opened answers a bare name; one a run in progress opened reads as before the run",
  async () => {
    const read = await loadFlow(
      "id: r\nname: r\nnodes:\n  a: {kind: call, call: {fake: echo}, input: {text: hi}}\n" +
        "  b: {kind: call, call: peek, depends_on: [a]}\n  c: {kind: call, call: echo, depends_on: [b]}\n" +
        "  d: {kind: call, call: {files: echo}, depends_on: [b], input: {text: hi}}\n",
    );
    const opened = mcpServer(stdioOptions());
    const bare = (entries: readonly StepTool[]) => entries.find(({ node }) => node === "c")!.source;
    await opened.open();
    try {
      expect(bare(stepTools(read, { tools: { fake: opened } }))).toEqual({ kind: "mcp", server: "fake", tool: "echo" });
    } finally {
      await opened.close();
    }

    const server = mcpServer(stdioOptions());
    const during: [boolean, StepTool[]][] = [];
    const peek = tool({
      name: "peek",
      description: "peek",
      parameters: { type: "object", properties: {} },
      execute: () => {
        during.push([server.openedByRun, stepTools(read, { tools })]);
        return "";
      },
    });
    const tools: Record<string, ToolEntry> = { fake: server, peek, web: [host("echo")], set: toolGroups({ files: server }) };
    const before = stepTools(read, { tools });
    expect(shown(before)).toEqual([
      ["a", { kind: "mcp", server: "fake", tool: "echo" }],
      ["b", { kind: "host", group: null, tool: "peek" }],
      ["c", { kind: "host", group: "web", tool: "echo" }],
      ["d", { kind: "mcp", server: "files", tool: "echo" }],
    ]);
    const { status } = await runFlow(read, {}, { env: hostEnv(tmp), tools });
    expect(status).toBe("succeeded");
    expect(during).toEqual([[true, before]]);
  },
  60_000,
);

/** Agents that grant flows at the top level, inside a granted flow, in a map and in a loop. */
const GRANTS = `
id: grants
name: grants
llm_config: {provider: openai, model: test-model}
uses:
  kid: ./kid
  twin: ./kid
  shelf: ./shelf
defs:
  deep:
    description: Deep.
    nodes: {d: {kind: call, call: {github: merge}}}
    output: \${d.output}
  help:
    description: Help.
    nodes:
      t: {kind: call, call: search}
      asks: {kind: agent, prompt: go, tools: [deep, crawl]}
    output: \${asks.output}
  turn:
    input: {q: !str }
    nodes: {c: {kind: agent, prompt: go, tools: [deep]}}
    output: {q: "\${c.output}"}
nodes:
  a: {kind: agent, prompt: go, tools: [help, kid, twin, shelf, crawl]}
  each:
    kind: map
    over: "\${['x']}"
    depends_on: [a]
    nodes:
      b: {kind: agent, prompt: go, tools: [deep]}
    output: \${b.output}
  again: {kind: loop, max: 2, on_max_exceeded: output, call: turn, input: {q: go}, until: "false", depends_on: [each]}
  plain: {kind: call, call: turn, input: {q: go}, depends_on: [again]}
output: \${a.output}
`;
const SEARCH = { kind: "host", group: null, tool: "search" } as const;
const MERGE = { kind: "host", group: "github", tool: "merge" } as const;

test("stepTools takes the hook's call as the grant, wherever the agent is, and reads a recorded flow alike", async () => {
  const read = await loadFlow(GRANTS, { searchPaths: [tmp], baseDir: tmp });
  const tools = { search: host("search"), crawl: host("crawl"), github: [host("merge")] };
  const asked: unknown[] = [];
  const beforeToolCall: BeforeToolCall = (call) => {
    asked.push([call.node, call.tool, call.source.kind === "flow" ? shown(stepTools(read, { grant: call, tools })) : null]);
  };
  const deep = () => [callReply(["deep", {}, "c1"]), textReply("done")];
  const model = new ScriptedModel([
    callReply(["help", {}, "c1"]),
    callReply(["deep", {}, "c1"], ["crawl", {}, "c2"]),
    textReply("helped"),
    callReply(["kid", {}, "c2"]),
    callReply(["twin", {}, "c3"]),
    callReply(["shelf_greet", {}, "c4"]),
    textReply("done"),
    ...[deep(), deep(), deep(), deep()].flat(),
  ]);
  const log = join(tmp, "grants.jsonl");
  const result = await runFlow(read, {}, { log, env: NO_ENV, tools, models: serving(model), beforeToolCall, numWorkers: 1 });
  expect(result.status).toBe("succeeded");
  const quote = module("price", "./tools.ts:quote", "quote");
  expect(asked).toEqual([
    ["a", "help", [["a/help/t", SEARCH]]],
    ["a/help#0/asks", "deep", [["a/help/asks/deep/d", MERGE]]],
    ["a/help#0/asks", "crawl", null],
    ["a", "kid", [["a/kid/s", quote], ["a/kid/t", MERGE]]],
    ["a", "twin", [["a/twin/s", quote], ["a/twin/t", MERGE]]],
    ["a", "shelf_greet", [["a/shelf_greet/g", module("shop", "./tools.ts", "quote")]]],
    ["each#0/b", "deep", [["each/b/deep/d", MERGE]]],
    ["again#0/c", "deep", [["again/c/deep/d", MERGE]]],
    ["again#1/c", "deep", [["again/c/deep/d", MERGE]]],
    ["plain/c", "deep", [["plain/c/deep/d", MERGE]]],
  ]);

  const recorded = (await loadRecordedFlow(log))!;
  expect(stepTools(recorded)).toEqual(stepTools(read));
  expect(stepTools(recorded, { grant: { node: "a", tool: "kid" } })).toEqual(stepTools(read, { grant: { node: "a", tool: "kid" } }));
});

test("what is inside an agent is left out of the whole flow's list and of a granted flow's", async () => {
  const read = await loadFlow(GRANTS, { searchPaths: [tmp], baseDir: tmp });
  expect(shown(stepTools(read))).toEqual([["again", flow("turn", null, "turn")], ["plain", flow("turn", null, "turn")]]);
  // `help`'s own step only: its agent `asks` grants `deep`, whose step calls `{github: merge}`.
  expect(shown(stepTools(read, { grant: { node: "a", tool: "help" } }))).toEqual([["a/help/t", run(null, "search")]]);
});

// Each row: a grant, and why it names no flow.
test.each([
  ["a", "deep", "agent 'a' grants no flow 'deep'"],
  ["a", "crawl", "agent 'a' grants no flow 'crawl'"],
  ["a", "shelf", "agent 'a' grants no flow 'shelf'"],
  ["plain", "c", "'plain' is no agent of this flow"],
  ["a/help", "asks", "'a/help' is no agent of this flow"],
  ["gone#1/b", "deep", "'gone#1/b' is no agent of this flow"],
])("stepTools refuses the grant %s of %s, so an empty list always means no calls", async (node, name, reason) => {
  const read = await loadFlow(GRANTS, { searchPaths: [tmp], baseDir: tmp });
  expect(() => stepTools(read, { grant: { node, tool: name } })).toThrow(new YianRangeError(`stepTools: ${reason}`));
});

/** The graph that runs `nodes` one after another. */
const chain = (...nodes: readonly Node[]) =>
  graph(nodes, ["__start__", ...nodes.map(({ id }) => id)].map((id, at) => [id, nodes[at]?.id ?? "__end__"]));
/** An agent that grants the flow `f`, whose step `t` calls the host tool `name`. */
const granting = (id: string, name: string) => {
  const child = chain(new ToolNode("t", { toolId: name }));
  const parameters = { type: "object", properties: {} };
  return new AgentNode(id, { prompt: "go", tools: [{ kind: "name", name: "f" }], flowTools: [{ name: "f", description: "f", parameters, child, library: null }] });
};

test("a step whose own id starts with an agent's path is listed", async () => {
  const built = new ComposedFlow(chain(granting("a", "search"), new ToolNode("a/x", { toolId: "crawl" }), new ToolNode("a/f/x", { toolId: "crawl" })));
  expect(shown(stepTools(built))).toEqual([["a/x", run(null, "crawl")], ["a/f/x", run(null, "crawl")]]);
  expect(shown(stepTools(built, { grant: { node: "a", tool: "f" } }))).toEqual([["a/f/t", run(null, "search")]]);

  const library = await loadFlow(
    "id: l\nname: l\ndefs:\n" +
      "  d: {nodes: {a: {kind: agent, prompt: hi}}, output: \"${a.output}\"}\n" +
      "  d/a: {nodes: {t: {kind: call, call: search}, m: {kind: map, over: \"${['x']}\", call: search}}, output: \"${t.output}\"}\n",
  );
  expect(shown(stepTools(library))).toEqual([["d/a/t", run(null, "search")], ["d/a/m", run(null, "search"), "map node 'm'"]]);
});

test("a grant reads the flows of every agent its call may name, when a built flow's ids hold a # or a /", () => {
  const read = (...nodes: readonly Node[]) => (node: string) => shown(stepTools(new ComposedFlow(chain(...nodes)), { grant: { node, tool: "f" } }));
  // The agent `x#1` runs under that id, which also reads as the second element of a map `x`.
  const hash = read(granting("x", "search"), granting("x#1", "crawl"));
  const both = [["x/f/t", run(null, "search")], ["x#1/f/t", run(null, "crawl")]];
  expect([hash("x"), hash("x#1")]).toEqual([both, both]);
  const slash = read(new CallNode("c", { flowId: "in", child: chain(granting("x", "search")) }), granting("c/x", "crawl"));
  expect(slash("c/x")).toEqual([["c/x/f/t", run(null, "search")], ["c/x/f/t", run(null, "crawl")]]);
});

test("runStartTools lists only what the run supplies, under agents too", async () => {
  const read = await loadFlow(GRANTS, { searchPaths: [tmp], baseDir: tmp });
  const search = { site: null, name: "search", hint: null };
  const merge = { site: null, name: "{github: merge}", hint: null };
  expect(runStartTools(read)).toEqual([
    { node: "a/help/t", ...search },
    { node: "a/help/asks/deep/d", ...merge },
    { node: "a/kid/t", ...merge },
    { node: "a/twin/t", ...merge },
    { node: "a/shelf_part/p", ...search },
    { node: "each/b/deep/d", ...merge },
    { node: "again/c/deep/d", ...merge },
    { node: "plain/c/deep/d", ...merge },
  ]);
});

/** The files the next tests call flows of, by their path below `written`. */
const WRITTEN: Readonly<Record<string, string>> = {
  "deploy.yaml": "id: deploy_id\nname: deploy\ndescription: Deploy.\nnodes: {d: {kind: call, call: search}}\noutput: ${d.output}\n",
  "ops.yaml":
    "id: ops_id\nname: ops\ndefs:\n" +
    "  deploy: {description: Deploy., nodes: {d: {kind: call, call: search}}, output: \"${d.output}\"}\n" +
    "  release: {description: Release., nodes: {r: {kind: call, call: deploy}}, output: \"${r.output}\"}\n",
  // A def that only calls another library's is a flow of its own.
  "wrap.yaml": "id: wrap_id\nname: wrap\nuses: {base: ./ops}\ndefs:\n  ship: {description: Ship., kind: call, call: {base: deploy}}\n",
  // A flow template, a filling that leaves a hole open, and two that fill every hole.
  "blank.yaml":
    "id: blank_id\nname: blank\ndefs:\n  step: {nodes: {s: {kind: call, call: \"{{tool}}\"}}, output: \"${s.output}\"}\n" +
    "nodes: {b: {kind: call, call: step}, i: !str \"{{note}}\"}\noutput: ${b.output}\n",
  "filled.yaml": "id: filled_id\ntemplate: ./blank\nfill: {tool: search, note: hi}\n",
  "half.yaml": "id: half_id\ntemplate: ./blank\nfill: {tool: search}\n",
  "whole.yaml": "id: whole_id\ntemplate: ./half\nfill: {note: hi}\n",
  "deep/up.yaml": "id: up_id\nname: up\nuses: {ship: ../deploy}\nnodes: {u: {kind: call, call: ship}}\noutput: ${u.output}\n",
};

beforeAll(() => {
  const written = join(tmp, "written");
  mkdirSync(join(written, "deep"), { recursive: true });
  for (const [name, text] of Object.entries(WRITTEN)) writeFileSync(join(written, name), text);
  symlinkSync("deploy.yaml", join(written, "linked.yaml"));
  symlinkSync("written", join(tmp, "other"));
});

/** The flow sources that the steps of `flow` call, by node. */
const flowsOf = (flow: ComposedFlow) => shown(stepTools(flow).filter(({ source }) => source.kind === "flow"));

/** A flow with `uses` and one step, which calls `call`. */
const calling = (uses: string, call: string) => `id: top\nname: top\nuses: {${uses}}\nnodes: {n: {kind: call, call: ${call}}}\noutput: \${n.output}\n`;

const DEPLOY = ["written/deploy.yaml", null] as const;
const IN_OPS = ["written/ops.yaml", "deploy"] as const;

// Each row: how a flow reaches the flows it calls, its text, and each flow's source.
test.each<[string, string, () => unknown[]]>([
  ["another alias", calling("ship: ./written/deploy", "ship"), () => [["n", flow("ship", ...DEPLOY)]]],
  ["a symlink to the file", calling("ship: ./written/linked", "ship"), () => [["n", flow("ship", ...DEPLOY)]]],
  ["a symlinked folder and `..`", calling("ship: ./other/deep/../deploy", "ship"), () => [["n", flow("ship", ...DEPLOY)]]],
  [
    "a file that imports it from another folder",
    calling("up: ./other/deep/up", "up"),
    () => [["n", flow("up", "written/deep/up.yaml", null)], ["n/u", flow("ship", ...DEPLOY)]],
  ],
  ["a library's alias", calling("tools: ./written/ops", "{tools: deploy}"), () => [["n", flow("deploy", ...IN_OPS, "tools")]]],
  [
    "a sibling in its library",
    calling("tools: ./written/ops", "{tools: release}"),
    () => [["n", flow("release", "written/ops.yaml", "release", "tools")], ["n/r", flow("deploy", ...IN_OPS)]],
  ],
  [
    "a library's def that wraps it, which is another flow",
    calling("w: ./written/wrap", "{w: ship}"),
    () => [["n", flow("ship", "written/wrap.yaml", "ship", "w")], ["n/ship", flow("deploy", ...IN_OPS, "base")]],
  ],
  [
    "a filling, as is the template's own def",
    calling("f: ./other/filled", "f"),
    () => [
      ["n", flow("f", "written/blank.yaml", null, null, ["written/filled.yaml"])],
      ["n/b", flow("step", "written/blank.yaml", "step", null, ["written/filled.yaml"])],
    ],
  ],
  [
    "a filling of a filling",
    calling("f: ./written/whole", "f"),
    () => [
      ["n", flow("f", "written/blank.yaml", null, null, ["written/whole.yaml", "written/half.yaml"])],
      ["n/b", flow("step", "written/blank.yaml", "step", null, ["written/whole.yaml", "written/half.yaml"])],
    ],
  ],
  [
    "a def of the file itself, which a map's own nodes call",
    "id: top\nname: top\ndefs: {go: {nodes: {g: {kind: call, call: search}}, output: \"${g.output}\"}}\n" +
      "nodes: {n: {kind: map, over: \"${['a']}\", nodes: {i: {kind: call, call: go}}, output: \"${i.output}\"}}\noutput: ${n.output}\n",
    () => [["n/i", flow("go", "top.yaml", "go")]],
  ],
])("a flow reached through %s says where it is written, as it does read back from the recorded files", async (_how, text, sources) => {
  const read = await loadFlow(text, { searchPaths: [tmp], baseDir: tmp, sourceLabel: "flows/top.yaml" });
  expect(flowsOf(read)).toEqual(sources());
  expect(flowsOf(await loadFlowSource(read.source!))).toEqual(sources());
});

// Each row: a root, its text and label, what the host fills, and the fillings its template's def shows.
test.each<[string, string, LoadOptions, (string | null)[]]>([
  ["a filling", WRITTEN["filled.yaml"]!, { sourceLabel: "filled.yaml" }, ["written/filled.yaml"]],
  ["a filling without a name", WRITTEN["filled.yaml"]!, {}, [null]],
  [
    "a flow template the host fills",
    WRITTEN["blank.yaml"]!,
    { sourceLabel: "blank.yaml", fillText: { text: "{tool: search, note: hi}", label: "fills" } },
    [null],
  ],
  ["a filling whose last hole the host fills", WRITTEN["half.yaml"]!, { sourceLabel: "half.yaml", fill: { note: "hi" } }, [null, "written/half.yaml"]],
])("%s says what fills it, with null for a filling that is no file", async (_what, text, options, fillings) => {
  const step = (name: string) => [name, flow("step", "written/blank.yaml", "step", null, fillings)];
  const read = await loadFlow(text, { searchPaths: [join(tmp, "written")], ...options });
  expect(flowsOf(read)).toEqual([step("b")]);
  expect(flowsOf(await loadFlowSource(read.source!))).toEqual([step("b")]);

  const hosted = await loadFlow(calling("f: f", "f"), { baseDir: tmp, childResolver: () => read });
  const called = [["n", flow("f", "written/blank.yaml", null, null, fillings)], step("n/b")];
  expect(flowsOf(hosted)).toEqual(called);
  expect(flowsOf(await loadFlowSource(hosted.source!))).toEqual(called);
});

test("a text the host names no file for has no path, and two texts of one name have one, which only the first keeps in the record", async () => {
  const one = (call: string) => `id: one\nname: one\ndefs: {go: {nodes: {g: {kind: call, call: ${call}}}, output: "\${g.output}"}}\nnodes: {o: {kind: call, call: go}}\noutput: \${o.output}\n`;
  const top =
    "id: top\nname: top\nuses: {a: a, b: b, c: c, d: d}\nnodes:\n" +
    ["a", "b", "c", "d"].map((name) => `  ${name}_: {kind: call, call: ${name}}\n`).join("") +
    "output: ${a_.output}\n";
  const childResolver = (name: string) =>
    loadFlow(one(name), { baseDir: tmp, ...(name === "a" || name === "b" ? { sourceLabel: "host/one.yaml" } : {}) });
  const read = await loadFlow(top, { baseDir: tmp, childResolver });
  const entries = (named: string) =>
    ["a", "b", "c", "d"].flatMap((name) => {
      const file = named.includes(name) ? "one.yaml" : null;
      return [[`${name}_`, flow(name, file, null)], [`${name}_/o`, flow("go", file, "go")]];
    });
  expect(flowsOf(read)).toEqual(entries("ab"));
  expect(Object.keys(read.source!.files).sort()).toEqual(["<flow>", "<flow>~1", "<flow>~2", "one.yaml", "one.yaml~1"]);
  // The second text's key, `one.yaml~1`, may be a file's own name in an older record.
  expect(flowsOf(await loadFlowSource(read.source!))).toEqual(entries("a"));
});

test("a flow template that a host loads for each of two fillings keeps its path in the record", async () => {
  const dir = join(tmp, "written");
  const blank = "id: t\nname: t\nuses: {step: \"{{which}}\"}\nnodes: {s: {kind: call, call: step}}\noutput: ${s.output}\n";
  writeFileSync(join(dir, "pick.yaml"), blank);
  const childResolver = (which: string) =>
    loadFlow(`id: ${which}\ntemplate: ./pick\nfill: {which: ./${which}}\n`, { searchPaths: [dir], sourceLabel: `pick_${which}.yaml` });
  const top = "id: top\nname: top\nuses: {a: deploy, b: linked}\nnodes: {x: {kind: call, call: a}, y: {kind: call, call: b}}\noutput: ${y.output}\n";
  const read = await loadFlow(top, { baseDir: dir, childResolver });
  const picked = (node: string, name: string, which: string) => [
    [node, flow(name, "written/pick.yaml", null, null, [`written/pick_${which}.yaml`])],
    [`${node}/s`, flow("step", ...DEPLOY)],
  ];
  const sources = [...picked("x", "a", "deploy"), ...picked("y", "b", "linked")];
  expect(flowsOf(read)).toEqual(sources);
  expect(Object.keys(read.source!.files)).toContain("pick.yaml~1");
  expect(flowsOf(await loadFlowSource(read.source!))).toEqual(sources);
});

test("an older record's file whose own name is one a record keeps has no path, and never another file's", async () => {
  const calls = (call: string) => `id: one\nname: one\nnodes: {o: {kind: call, call: ${call}}}\noutput: \${o.output}\n`;
  const filling = "id: mine\ntemplate: ./blank\nfill: {tool: search, note: hi}\n";
  const top =
    "id: top\nname: top\nuses: {a: ./a, b: ./b, c: ./c, d: ./d}\nnodes:\n" +
    ["a", "b", "c", "d"].map((name) => `  ${name}_: {kind: call, call: ${name}}\n`).join("") +
    "output: ${a_.output}\n";
  const files = {
    "top.yaml": { text: top, refs: { "./a": "ok/one.yaml", "./b": "ok/one.yaml~1", "./c": "ok/<flow>", "./d": "ok/<fill>" } },
    "ok/one.yaml": { text: calls("search"), refs: {} },
    "ok/one.yaml~1": { text: calls("quote"), refs: {} },
    "ok/<flow>": { text: calls("search"), refs: {} },
    "ok/<fill>": { text: filling, refs: { "template:./blank": "ok/blank.yaml" } },
    "ok/blank.yaml": { text: WRITTEN["blank.yaml"]!, refs: {} },
  };
  const read = await loadFlowSource({ root: "top.yaml", dir: tmp, codeRoot: null, files });
  expect(flowsOf(read)).toEqual([
    ["a_", flow("a", "ok/one.yaml", null)],
    ["b_", flow("b", null, null)],
    ["c_", flow("c", null, null)],
    ["d_", flow("d", "ok/blank.yaml", null, null, [null])],
    ["d_/b", flow("step", "ok/blank.yaml", "step", null, [null])],
  ]);
});
