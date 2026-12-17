/**
 * Typedefs that name others more than once, level after level: few types, with a path to the
 * innermost one for each way down. A load looks at each type, not at each path, wherever the type
 * stands, and a message names such a type cut short.
 *
 * The steps of a load are counted, not timed: how often it reads a `Map`, as a record's fields are.
 */

import { describe, expect, test } from "bun:test";

import { flowFingerprint } from "../../src/compile/manifest.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN } from "../../src/defaults.ts";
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

const load = (text: string): Promise<ComposedFlow> => loadFlow(text, { env: NO_ENV });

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
