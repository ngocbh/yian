/**
 * Typedefs that name others more than once, level after level: few types, with a path to the
 * innermost one for each way down. A load looks at each type, not at each path, wherever the type
 * stands; a message names such a type cut short; and a JSON Schema or an `ask`'s answer fields,
 * which do write a type out at each place, are refused past `YIAN_MAX_YAML_NODES` types.
 *
 * The steps of a load are counted, not timed: how often it reads a `Map`, as a record's fields are.
 */

import { describe, expect, test } from "bun:test";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { flowFingerprint } from "../../src/compile/manifest.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, type Env } from "../../src/defaults.ts";
import { checkInputs, inputSchema } from "../../src/flow_inputs.ts";
import { VectorDBMemory } from "../../src/memory/vectordb.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";
import { runFlow } from "../../src/run.ts";
import { loadErrorAsync } from "../helpers/declarations.ts";
import { NO_ENV } from "../helpers/run_state_fixtures.ts";

/** The typedefs of level `i` of `name`, which name the level below three or four times. */
const SHAPES: Record<string, (name: string, i: number) => string> = {
  records: (name, i) => `  ${name}${i}: {p: ${name}${i - 1}, q: ${name}${i - 1}, l: "list(${name}${i - 1})"}\n`,
  unions: (name, i) =>
    ["a", "b"].map((tag) => `  ${name}${tag}${i}: {kind: Literal(${tag}), p: ${name}${i - 1}, d: "dict(str, ${name}${i - 1})"}\n`).join("") +
    `  ${name}${i}: Union(${name}a${i}, ${name}b${i})\n`,
};

/** The flow of `body`, where `T` and `V` each nest `levels` typedefs of `shape`; they differ only in the innermost. */
function flowOf(shape: string, levels: number, body: string): string {
  const nested = (name: string, leaf: string) =>
    `  ${name}0: {p: ${leaf}}\n` + Array.from({ length: levels }, (_, i) => SHAPES[shape]!(name, i + 1)).join("");
  return `id: f\nname: f\ntypedefs:\n${nested("X", "int")}${nested("Y", "str")}  T: X${levels}\n  V: Y${levels}\n${body}`;
}

const load = (text: string, env: Env = NO_ENV): Promise<ComposedFlow> => loadFlow(text, { env });

/** How many times `run` reads a `Map`: a key, or all its entries. */
async function mapReads(run: () => Promise<unknown>): Promise<number> {
  const { get, keys, values, entries, [Symbol.iterator]: iterate } = Map.prototype;
  let reads = 0;
  const counted = <F extends (this: Map<unknown, unknown>, ...args: never[]) => unknown>(read: F) =>
    function (this: Map<unknown, unknown>, ...args: never[]) {
      reads += 1;
      return Reflect.apply(read, this, args);
    };
  Object.assign(Map.prototype, {
    get: counted(get),
    keys: counted(keys),
    values: counted(values),
    entries: counted(entries),
    [Symbol.iterator]: counted(iterate),
  });
  try {
    await run();
  } finally {
    Object.assign(Map.prototype, { get, keys, values, entries, [Symbol.iterator]: iterate });
  }
  return reads;
}

const INPUT = "input:\n  x: !T\n";
const X = "input:\n  x: !Optional(T)\n";
const LIST = "input:\n  x: !list(T) []\n";
const CALLED = "defs:\n  d:\n    input: {x: !Optional(T)}\n    nodes: {}\n    output: ${input.x}\n";

/** Flows that load, by the place of the type. */
const LOADS: Record<string, string> = {
  "an input passed on": `${X}output: \${input.x}\nnodes: {}\n`,
  "a typed output": `${X}output: !Optional(T) \${input.x}\nnodes: {}\n`,
  "a field of it": `${X}output: \${input.x?.p}\nnodes: {}\n`,
  "a list and a dict": `input:\n  x: !list(T) []\n  d: !dict(str;T) {}\noutput: {a: "\${input.x}", b: "\${input.d}"}\nnodes: {}\n`,
  "a list whose items differ":
    `defs:\n  d:\n    input: {l: !list(Any)}\n    nodes: {}\n    output: !int 1\n${INPUT}  y: !V\n` +
    'nodes:\n  c: {kind: call, call: d, input: {l: ["${input.x}", "${input.y}"]}}\noutput: ${c.output}\n',
  "a list in a typed value": `${X}  y: !Optional(V)\nnodes: {}\noutput: !list(Optional(object)) ["\${input.x}", "\${input.y}"]\n`,
  "a list in an inline body":
    `${INPUT}  y: !T\nnodes:\n  m:\n    kind: map\n    over: \${[input.x, input.y]}\n    input: {x: "\${item}"}\n` +
    "    nodes:\n      k: !int 1\n    output: ${input.x}\noutput: ${m.output}\n",
  "either of two": `${X}  y: !Optional(V)\noutput: \${input.x if input.x != null else input.y}\nnodes: {}\n`,
  "a comprehension": `${LIST}output: \${[r.p for r in input.x if r != null]}\nnodes: {}\n`,
  "a condition": `${LIST}asserts: [len(input.x) >= 0]\noutput: !int 1\nnodes: {}\n`,
  "an isinstance check":
    `input:\n  x: !Optional(Any)\nnodes:\n  c:\n    kind: case\n    cases:\n      - {when: "isinstance(input.x, T)", then: one}\n    else: two\n` +
    "  one: !T ${input.x}\n  two: !int 2\noutput: ${c.output}\n",
  "a code node": `${X}nodes:\n  c:\n    kind: code\n    input: {x: "\${input.x}"}\n    output: !Optional(T)\n    code: return inputs.x;\noutput: \${c.output}\n`,
  "an agent's input": `${X}nodes:\n  a:\n    kind: agent\n    input: {x: "\${input.x}"}\n    prompt: Look at \${x?.p}\noutput: \${a.output}\n`,
  "a called def": `${CALLED}${X}nodes:\n  c: {kind: call, call: d, input: {x: "\${input.x}"}}\noutput: \${c.output}\n`,
  "a map": `${CALLED}${LIST}nodes:\n  m: {kind: map, call: d, over: "\${input.x}", input: {x: "\${item}"}}\noutput: \${m.output}\n`,
  "a loop's carried field":
    `${X}nodes:\n  l:\n    kind: loop\n    times: 2\n    input:\n      x: !Optional(T) \${input.x}\n      n: !int 0\n` +
    "    nodes:\n      k: !int 1\n    output:\n      x: ${input.x}\n      n: ${input.n + 1}\noutput: ${l.output}\n",
  "the output of a flow an agent is granted":
    "defs:\n  d:\n    description: Look.\n    input: {n: !int}\n    nodes: {}\n    output: !Optional(T) null\n" +
    "nodes:\n  a: {kind: agent, prompt: Hi, tools: [d]}\noutput: ${a.output}\n",
};

/** `INPUT` passed to a def that takes `type`. */
const passedTo = (type: string, input = INPUT) =>
  `defs:\n  d:\n    input: {x: !${type}}\n    nodes: {}\n    output: \${input.x}\n${input}` +
  'nodes:\n  c: {kind: call, call: d, input: {x: "${input.x}"}}\noutput: ${c.output}\n';

/** Flows whose load error names the type, by what it refuses. */
const REFUSED: Record<string, string> = {
  "an output of another type": `${INPUT}output: !int \${input.x}\nnodes: {}\n`,
  "an output of another such type": `${INPUT}output: !V \${input.x}\nnodes: {}\n`,
  "an index": `${INPUT}output: \${input.x[0]}\nnodes: {}\n`,
  "a builtin's argument": `${INPUT}output: \${upper(input.x)}\nnodes: {}\n`,
  "a dict's key": `${INPUT}  d: !dict(str;int) {}\noutput: \${input.d[input.x]}\nnodes: {}\n`,
  "a field of a list": "input:\n  x: !list(T)\noutput: ${input.x.p}\nnodes: {}\n",
  "a def's input": passedTo("int"),
  "a def's input that takes no null": passedTo("T", X),
  "an input of another such def": passedTo("V"),
  "a loop's carried field":
    `${INPUT}nodes:\n  l:\n    kind: loop\n    times: 2\n    input:\n      x: \${input.x}\n      n: !int 0\n` +
    "    nodes:\n      k: !int 1\n    output:\n      x: ${input.n}\n      n: ${input.n + 1}\noutput: ${l.output}\n",
  "a case with no else":
    `${INPUT}nodes:\n  c:\n    kind: case\n    on: \${input.x}\n    cases:\n      - {when: a, then: one}\n  one: !int 1\noutput: \${c.output}\n`,
  "a prompt's message": `${INPUT}nodes:\n  a:\n    kind: agent\n    input: {x: "\${input.x}"}\n    prompt:\n      - \${x}\noutput: \${a.output}\n`,
};

describe.each(Object.keys(SHAPES))("typedefs that name others more than once: %s", (shape) => {
  /** Expect the steps of `run` to grow with the levels, not multiply at each: about as much from 6 to 8 as from 4 to 6. */
  async function expectGrowsWithLevels(run: (levels: number) => Promise<unknown>): Promise<void> {
    await run(2); // What the first load alone makes, such as the built-in types.
    const [four, six, eight] = [await mapReads(() => run(4)), await mapReads(() => run(6)), await mapReads(() => run(8))];
    expect((eight - six) / (six - four)).toBeLessThan(2);
  }

  test.each(Object.keys(LOADS))("a load and its digest look at each type once: %s", async (place) => {
    await expectGrowsWithLevels(async (levels) => flowFingerprint((await load(flowOf(shape, levels, LOADS[place]!))).compiled));
  });

  test.each(Object.keys(REFUSED))("a load error names the type cut short: %s", async (place) => {
    const refused = (levels: number) => loadErrorAsync(load(flowOf(shape, levels, REFUSED[place]!)));
    await expectGrowsWithLevels(refused);
    const { message } = await refused(30);
    // At most two types, each cut as any other text of a failure.
    expect(message.length).toBeLessThan(2 * BUILTIN.maxFailureChars + 1000);
    expect(message).toMatch(/… \(\d+(\.\d+e\+\d+)? more characters\)/);
  });
});

describe("a JSON Schema and an ask's answer fields write a type out at each place", () => {
  const granted = (types: string) =>
    `defs:\n  look:\n    description: Look.\n    input: ${types}\n    nodes: {}\n    output: !int 1\n` +
    "nodes:\n  a: {kind: agent, prompt: Hi, tools: [look]}\noutput: ${a.output}\n";
  const reply = "nodes:\n  a: {kind: agent, prompt: Hi, output: !T }\noutput: ${a.output}\n";
  const asked = "nodes:\n  q: {kind: call, call: ask, input: {prompt: Hi}, output: !T }\noutput: ${q.output}\n";
  /** The typedefs of `levels` records that name the one below twice; `T` is the last. */
  const records = (levels: number, body: string, innermost = "{p: int, q: int}") =>
    `id: f\nname: f\ntypedefs:\n  X0: ${innermost}\n` +
    Array.from({ length: levels }, (_, i) => `  X${i + 1}: {p: X${i}, q: X${i}}\n`).join("") +
    `  T: X${levels}\n${body}`;
  const limited = (most: number): Env => (name) => (name === "YIAN_MAX_YAML_NODES" ? String(most) : NO_ENV(name));
  const past = (most: number, what = "a JSON Schema") =>
    `too many types for ${what}: more than ${most}, counting each value of a Literal, and each use of a typedef as a copy ` +
    "(YIAN_MAX_YAML_NODES); type a part of it as `object`";

  test("the largest schema within the limit is written out whole, each place under its own name", async () => {
    // 14 levels are 2^16 - 1 types; 15 are past the limit.
    const flow = await load(records(14, granted("{x: !T }")));
    const { $defs } = (flow.compiled.nodes.get("a") as AgentNode).flowTools[0]!.parameters;
    expect(Object.keys($defs as object)).toHaveLength(2 ** 15 - 1);
    expect(Object.keys($defs as object)).toContain(`x${"_q".repeat(14)}`);
  });

  test.each([
    ["one input", "{x: !T }", 15],
    ["two inputs, each within it", "{x: !T , y: !T }", 14],
    ["an input deeper than any schema could be written", "{x: !T }", 90],
  ])("a flow whose inputs' schema is past the limit isn't granted: %s", async (_, inputs, levels) => {
    const { message } = await loadErrorAsync(load(records(levels, granted(inputs))));
    expect(message).toBe(`node 'a': flow \`look\` can't be a tool: ${past(100_000)}`);
  });

  test("an agent's reply and an ask's answer past the limit are refused at `output:`", async () => {
    for (const [body, message] of [
      [reply, `node 'a': this AGENT's \`output:\` holds ${past(254)}`],
      [asked, `node 'q': this ask's \`output:\` holds ${past(254, "an answer schema")}`],
    ] as const) {
      const text = records(6, body); // 2^8 - 1 types
      await load(text, limited(255));
      const error = await loadErrorAsync(load(text, limited(254)));
      expect(error.message).toBe(message);
      expect(error.diagnostic.frames[0]!.range.startLine).toBe(text.split("\n").findIndex((line) => line.includes("output: !T")) + 1);
      // X0 is 10: itself, `p` and its 3 values, `q`, its item and its 3 values.
      const values = records(5, body, '{p: "Literal(a, b, c)", q: "list(Literal(a, b, c))"}');
      await load(values, limited(2 ** 5 * 10 + 31));
      expect((await loadErrorAsync(load(values, limited(2 ** 5 * 10 + 30)))).message).toContain("holds too many types for");
    }
  });

  test("inputSchema names the input past the limit", async () => {
    const flow = await load(records(90, "input: {n: !int , x: !T }\nnodes: {}\noutput: !int 1\n"));
    expect(() => inputSchema(flow)).toThrow(`input 'x' has no JSON Schema: ${past(100_000)}`);
  });

  test("a memory whose items' schema is past the limit is refused before it opens", async () => {
    const flow = await load(records(90, "input: {m: !VectorDBMemory(T) }\nnodes: {}\noutput: !int 1\n"));
    const embedding = { provider: "openai", model: "small" };
    const m = new VectorDBMemory({ path: join(tmpdir(), "never-opened.db"), embedding, embed: async () => [] });
    const message = `memory \`m\`: its item type has no JSON Schema: ${past(100_000)}`;
    expect(await checkInputs(flow, { m })).toEqual({ ok: false, errors: [{ input: "m", message }] });
    await expect(runFlow(flow, { m }, { env: NO_ENV })).rejects.toThrow(message);
  });
});
