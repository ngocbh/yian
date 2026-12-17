/**
 * `${T(...)}` constructors resolve at load into each node's type table.
 *
 * A constructor name is a `typedefs:` name; `T(x)` checks a value (exactly `!T ${x}`), and
 * `T(a=..., b=...)` builds a record from exactly the given fields and checks it.
 */

import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { CompiledFlow } from "../../src/compile/model.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, forget, install } from "../../src/defaults.ts";
import type { Node } from "../../src/nodes/base.ts";
import type { CallNode } from "../../src/nodes/call/node.ts";
import { runFlow } from "../../src/run.ts";
import { readTypedefs, typeFor } from "../../src/typesys/types.ts";
import { type Type, typeEquals } from "../../src/typesys/values.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import {
  assembled,
  assembleText,
  type CaseRow,
  loadConformanceFlow,
  loadError,
  loadErrorAsync,
  runCase,
} from "../helpers/declarations.ts";
import { outputTag } from "../helpers/output_tags.ts";

/** What an error adds where a text key is read on a value of unknown kind. */
const DECLARE = "; to read a dict's key, declare the value as a dict, such as `!dict(str;int)`";

const dir = mkdtempSync(join(tmpdir(), "yian-constructor-load-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const env = hostEnv(dir);

install(BUILTIN);
beforeEach(() => install(BUILTIN));
afterEach(forget);

const REG = readTypedefs({
  Buy: { action: "Literal(buy)", conviction: "float" },
  Sell: { action: "Literal(sell)", price: "float" },
  Decision: "Union(Buy, Sell)",
  Size: "Literal(s, m, l)",
});
const BUY = typeFor("Buy", REG);

const A_BUY = { action: "buy", conviction: 0.5 };
const A_SELL = { action: "sell", price: 1.5 };

const TYPEDEFS = `typedefs:
  Buy: {action: Literal(buy), conviction: float}
  Sell: {action: Literal(sell), price: float}
  Decision: Union(Buy, Sell)
  Size: Literal(s, m, l)
`;

// One CODE node `d` that returns the untyped `order` input, so only a check can narrow it.
const HEAD =
  "id: p\nname: p\n" +
  TYPEDEFS +
  `input:
  order: !object
nodes:
  d:
    kind: code
    input:
      order: \${input.order}
    output: !object
    code: |
      return inputs["order"]
`;

const flow = (rest: string) => HEAD + rest;

/** A flow whose node `c` binds `x: <binding>` and returns it. */
const consumer = (binding: string) =>
  flow(`  c:
    kind: code
    input:
      x: ${binding}
    code: |
      return inputs["x"]
output: \${c.output}
`);

/** Return the 1-based line of the first line of `text` containing `marker`. */
function lineOf(text: string, marker: string): number {
  const index = text.split("\n").findIndex((line) => line.includes(marker));
  if (index < 0) throw new Error(`${JSON.stringify(marker)} not in text`);
  return index + 1;
}

/** Return the start line of the error's last frame. */
const errorLine = (error: { diagnostic: { frames: readonly { range: { startLine: number } }[] } }) =>
  error.diagnostic.frames.at(-1)!.range.startLine;

/** Load and run `text` on `inputs`. */
const run = async (text: string, inputs: Record<string, unknown>) =>
  runFlow(await loadConformanceFlow(text), inputs, { env });

/** Run `text` on `inputs` and return its output, expecting it succeeded. */
async function ok(text: string, inputs: Record<string, unknown>): Promise<unknown> {
  const result = await run(text, inputs);
  expect(result.status, result.failure?.message).toBe("succeeded");
  return result.output;
}

/** Assemble `text` as the root flow; return its nodes. */
const loadedNodes = (text: string) => assembleText(text).flow.compiled.nodes;

/** Check that `node`'s type table holds exactly `expected`, in any order. */
function expectTypes(node: Node | undefined, expected: Record<string, Type>): void {
  const types = node!.types;
  expect([...types.keys()].sort()).toEqual(Object.keys(expected).sort());
  for (const [name, typ] of Object.entries(expected)) expect(typeEquals(types.get(name)!, typ)).toBe(true);
}

// ---------- resolution ----------

test("a constructor resolves into the node type table", () => {
  const nodes = loadedNodes(consumer("${Buy(d.output)}"));

  expectTypes(nodes.get("c"), { Buy: BUY });
  expectTypes(nodes.get("d"), {});
});

test.each([
  ["${Buy(${d.output})}", "${Buy(d.output)}"],
  ['${Buy(action="buy", conviction=${d.output.conviction})}', '${Buy(action="buy", conviction=d.output.conviction)}'],
])("a span inside a constructor shows the rewrite: %s", (binding, rewrite) => {
  const error = loadError(() => loadedNodes(consumer(`'${binding}'`)));

  expect(error.diagnostic.message).toBe(`c: \`\${...}\` can't appear inside an expression; write \`${rewrite}\``);
});

test("a union typedef and an enum alias check", async () => {
  const text = flow(`  c:
    kind: code
    input:
      x: \${Decision(d.output.decision)}
      size: \${Size(d.output.size)}
    code: |
      return [inputs["x"]["action"], inputs["size"]]
output: \${c.output}
`);

  expect(await ok(text, { order: { decision: A_SELL, size: "m" } })).toStrictEqual(["sell", "m"]);
  const failed = await run(text, { order: { decision: A_SELL, size: "xl" } });
  expect(failed.failure!.code).toBe("binding.type");
});

test("isinstance with a builtin name does not make it a constructor", () => {
  expectTypes(loadedNodes(consumer("${isinstance(d.output, int)}")).get("c"), { int: typeFor("int", new Map()) });
});

// ---------- positions ----------

const CASE_FLOW = flow(`  route:
    kind: case
    cases:
      - when: Buy(d.output).conviction > 0.4
        then: strong
    else: weak
  strong:
    kind: code
    code: return "strong"
  weak:
    kind: code
    code: return "weak"
output: \${strong.output | weak.output}
`);

test("a constructor in a case when (loads)", () => {
  expectTypes(loadedNodes(CASE_FLOW).get("route"), { Buy: BUY });
});

test.each<[string, object, string]>([
  ["a strong buy", A_BUY, "strong"],
  ["a weak buy", { action: "buy", conviction: 0.1 }, "weak"],
])("a constructor in a case when (runs): %s", async (_name, order, expected) => {
  expect(await ok(CASE_FLOW, { order })).toBe(expected);
});

const ASSERTS_FLOW = flow(`  c:
    kind: code
    input:
      x: \${d.output}
    asserts:
      - Buy(x).conviction > 0.1
    code: |
      return inputs["x"]
output: \${c.output}
asserts:
  - \${Buy(c.output).conviction < 0.9}
`);

test("a constructor in node and flow asserts (loads)", () => {
  expectTypes(loadedNodes(ASSERTS_FLOW).get("c"), { Buy: BUY });
});

test("a constructor in node and flow asserts (runs)", async () => {
  const loaded = await loadConformanceFlow(ASSERTS_FLOW);

  expect((await runFlow(loaded, { order: A_BUY }, { env })).status).toBe("succeeded");
  expect((await runFlow(loaded, { order: { action: "buy", conviction: 0.95 } }, { env })).status).toBe("failed");
  expect((await runFlow(loaded, { order: { action: "buy", conviction: 0.05 } }, { env })).status).toBe("failed");
});

test("a constructor in a flow output (loads)", () => {
  loadedNodes(flow("output:\n  decision: ${Buy(d.output)}\n"));
});

test("a constructor in a flow output (runs)", async () => {
  const text = flow("output:\n  decision: ${Buy(d.output)}\n");

  expect(await ok(text, { order: A_BUY })).toStrictEqual({ decision: A_BUY });
});

const MAP_FLOW =
  "id: m\nname: m\n" +
  TYPEDEFS +
  `input:
  orders: !list(object)
defs:
  one:
    input:
      x: !object
    nodes:
      e:
        kind: code
        input:
          x: \${input.x}
        code: |
          return inputs["x"]["conviction"]
    output: \${e.output}
nodes:
  each:
    kind: map
    call: one
    over: \${input.orders}
    input:
      x: \${Buy(item)}
output: \${each.output}
`;

test("a constructor in a map per-item input (loads)", () => {
  expectTypes(loadedNodes(MAP_FLOW).get("each"), { Buy: BUY });
});

test("a constructor in a map per-item input (runs)", async () => {
  expect(await ok(MAP_FLOW, { orders: [A_BUY, A_BUY] })).toStrictEqual([0.5, 0.5]);
});

// ---------- typed bindings and call types over a constructor ----------

test.each([
  // `test_a_value_lacking_a_field_fails_with_binding_type_naming_it`
  "${Buy(d.output)}",
  // `test_a_bad_built_field_fails_with_binding_type`
  '${Buy(action="buy", conviction=d.output.price)}',
])("a binding whose run fails with binding.type loads: %s", (binding) => {
  loadedNodes(consumer(binding));
});

test("a nested constructor whose run fails with binding.type loads", () => {
  loadedNodes(
    flow(`  c:
    kind: code
    input:
      nested:
        first: \${Buy(d.output)}
    code: |
      return inputs["nested"]
output: \${c.output}
`),
  );
});

test("downstream sees the constructed type", () => {
  // A typed binding over a constructor compares the declared type with the constructor's.
  const error = loadError(() => loadedNodes(consumer("!Sell ${Buy(d.output)}")));

  expect(error.message).toContain('declared Sell, but the value is {"action":Literal(buy),"conviction":float}');
});

test("a call argument is checked with the constructed type", () => {
  const text = flow(`  run:
    kind: call
    call: sell
    input:
      order: \${Buy(d.output)}
output: \${run.output}
`).replace(
    "nodes:\n",
    `defs:
  sell:
    input:
      order: !Sell
    nodes:
      e:
        kind: code
        input:
          order: \${input.order}
        code: |
          return inputs["order"]
    output: \${e.output}
nodes:
`,
  );

  expect(loadError(() => loadedNodes(text)).message).toContain("call node 'run': binding 'order'");
});

const PARENT =
  "id: p\nname: p\n" +
  TYPEDEFS +
  `input:
  order: !object
defs:
  decide:
    input:
      order: !object
    nodes:
      e:
        kind: code
        input:
          order: \${input.order}
        code: |
          return inputs["order"]
    output: \${Buy(e.output)}
nodes:
  run:
    kind: call
    call: decide
    input:
      order: \${input.order}
  use:
    kind: code
    input:
      conviction: \${run.output.conviction}
    code: |
      return inputs["conviction"]
output: \${use.output}
`;

test("a caller sees a child's constructed output type (loads)", async () => {
  await loadFlow(PARENT);
  const text = PARENT.replace("${run.output.conviction}", "${run.output.size}");

  expect((await loadErrorAsync(loadFlow(text))).message).toContain("reads unknown field 'size' on record");
});

test("a caller sees a child's constructed output type (runs)", async () => {
  expect(await ok(PARENT, { order: A_BUY })).toBe(0.5);
});

const INLINE_FLOW = flow(`  inline:
    kind: call
    input:
      decision: \${Buy(d.output)}
    nodes:
      e:
        kind: code
        input:
          c: \${input.decision.conviction}
        code: |
          return inputs["c"]
    output: \${e.output}
output: \${inline.output}
`);

test("an inline body parameter takes the constructed type (loads)", () => {
  const child = (loadedNodes(INLINE_FLOW).get("inline") as CallNode).child as CompiledFlow;

  expect(typeEquals(child.nodes.get(child.startId)!.params![0]!.contract!.type, BUY)).toBe(true);
});

test("an inline body parameter takes the constructed type (runs)", async () => {
  expect(await ok(INLINE_FLOW, { order: A_BUY })).toBe(0.5);
});

const USES_CHILD = `id: child
name: child
typedefs:
  Hold: {action: Literal(hold)}
input:
  order: !object
nodes:
  c:
    kind: code
    input:
      x: \${Hold(input.order)}
    code: |
      return inputs["x"]
output: \${c.output}
`;

const USES_PARENT = `id: parent
name: parent
input:
  order: !object
uses:
  child: child
nodes:
  run:
    kind: call
    call: child
    input:
      order: \${input.order}
output: \${run.output}
`;

/** A resolver that hands back the loaded `USES_CHILD` for `child`. */
async function usesResolver(): Promise<(flowId: string) => ComposedFlow> {
  const loaded: Record<string, ComposedFlow> = { child: await loadFlow(USES_CHILD) };
  return (flowId) => loaded[flowId]!;
}

test("a uses child resolves constructors against its own typedefs (loads)", async () => {
  const loaded = await loadFlow(USES_PARENT, { childResolver: await usesResolver() });

  const child = (loaded.compiled.nodes.get("run") as CallNode).child as CompiledFlow;
  expect(child.nodes.get("c")!.types.has("Hold")).toBe(true);
});

test("a uses child resolves constructors against its own typedefs (runs)", async () => {
  const loaded = await loadConformanceFlow(USES_PARENT, { childResolver: await usesResolver() });

  const result = await runFlow(loaded, { order: { action: "hold" } }, { env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(result.output).toStrictEqual({ action: "hold" });
});

test("a call with several arguments to an unknown name is an unknown function, not a constructor", () => {
  const error = loadError(() => loadedNodes(consumer("${review(d.output, d.output)}")));

  expect(error.message).toBe("c: unknown expression function 'review'");
});

test.each([
  ["binding", consumer('${Buy(d.output, action="buy")}')],
  ["case when", CASE_FLOW.replace("Buy(d.output)", "Buy(d.output, d.output)")],
])("a malformed constructor call is a load error: %s", (_, text) => {
  expect(loadError(() => loadedNodes(text)).message).toContain(
    "Buy(...) takes keyword fields, as in Buy(name=value, ...), or one value to check, as in Buy(x)",
  );
});

test("a parent cannot construct a child's typedef", async () => {
  const text = USES_PARENT.replace(
    "      order: ${input.order}\n",
    "      order: ${input.order}\n  probe:\n    kind: code\n    input:\n" +
      "      x: ${Hold(input.order)}\n    code: |\n      return 1\n",
  );

  const error = await loadErrorAsync(loadFlow(text, { childResolver: await usesResolver() }));

  expect(error.message).toContain("unknown expression function 'Hold'");
});

// ---------- builtin arguments ----------

/** A flow whose node `c` binds `x: <binding>`, with typed flow inputs to read. */
const typedConsumer = (binding: string) => `id: p
name: p
typedefs:
  R: {k: int}
input:
  rec: !R
  recs: !list(R)
  orecs: !Optional(list(R))
  n: !int
  s: !str
  xs: !list(str)
  maybe: !Optional(int)
  any: !object
  m: !dict(str;R)
nodes:
  c:
    kind: code
    input:
      x: ${binding}
    code: |
      return inputs["x"]
output: \${c.output}
`;

describe("a float-typed value may hold an int, so it passes where an int goes", () => {
  const text = `id: p
name: p
input:
  f: !float
  xs: !list(int)
nodes:
  c:
    kind: code
    input:
      tail: \${input.xs[input.f:]}
      item: \${input.xs[input.f]}
      json: \${render_as_json(input.xs, input.f)}
      rounded: \${round(2.25, input.f)}
    code: |
      return [inputs["tail"], inputs["item"], inputs["json"], inputs["rounded"]]
output: \${c.output}
`;

  test("the flow loads and runs with an int for the float", async () => {
    expect(await ok(text, { f: 1n, xs: [1n, 2n, 3n] })).toStrictEqual([[2n, 3n], 2n, "[\n 1,\n 2,\n 3\n]", 2.2]);
  });
});

describe("a field read after a subscript or parentheses is checked by its base's type", () => {
  test.each([
    ["${input.recs[0].nope}", "reference ${input.recs[...].nope} reads unknown field 'nope' on record"],
    ["${(input.rec).nope}", "reference ${input.rec.nope} reads unknown field 'nope' on record"],
    ["${input.xs[0].k}", "reference ${input.xs[...].k} reads field 'k' on type str, which has no fields"],
    [
      "${input.orecs[0].k}",
      "${input.orecs[...].k} reads field 'k' of input.orecs[...], which may be null; write input.orecs[...]?.k",
    ],
    ["${(input.m).a.k}", "${input.m.a.k} reads field 'k' of input.m.a, which may be null; write input.m.a?.k"],
    ["${(input.m).a?.nope}", "reference ${input.m.a?.nope} reads unknown field 'nope' on record"],
    [
      '${input.m["a"].k}',
      "${input.m[...].k} reads field 'k' of input.m[...], which may be null; write input.m[...]?.k",
    ],
    ['${input.m["a"]?.nope}', "reference ${input.m[...]?.nope} reads unknown field 'nope' on record"],
  ])("%s", (binding, message) => {
    const error = loadError(() => loadedNodes(typedConsumer(binding)));
    expect(error.message).toContain(`node 'c' input 'x' from: ${message}`);
  });

  test.each([
    "${input.recs[0].k}",
    "${input.orecs[0]?.k}",
    "${(input.rec).k + 1}",
    "${input.any[0].k}",
    "${(input.m).a?.k}",
  ])(
    "%s loads",
    (binding) => {
      expect(() => loadedNodes(typedConsumer(binding))).not.toThrow();
    },
  );
});

test.each([
  ["${values(input.m).f}", 'reference ${values(...).f} reads field \'f\' on type list({"k":int}), which has no fields'],
  ["${values(input.rec).f}", "reference ${values(...).f} reads field 'f' on type list(Any), which has no fields"],
])("a field read on a builtin's result names the type its arguments give: %s", (binding, message) => {
  expect(loadError(() => loadedNodes(typedConsumer(binding))).message).toContain(`node 'c' input 'x' from: ${message}`);
});

describe("a subscript of a kind it never takes is a load error", () => {
  test.each([
    [
      "${input.rec[0]}",
      'indexing takes a list or text, got {"k":int}; read a record\'s field with a dot, as in `r.name`',
    ],
    ["${input.n[1:]}", "slicing takes a list or text, got int"],
    ["${input.m[0]}", "a dict's keys are text; got int(0..0)"],
    ["${input.m[input.n]}", "a dict's keys are text; got int"],
    ["${1 in input.m}", "a dict's keys are text; got int(1..1)"],
    ["${input.m[1:]}", 'slicing takes a list or text, got dict(str,{"k":int})'],
    [
      '${(input.m if true else input.m)["a"]}',
      'indexing takes a list or text, got dict(str,{"k":int}); read it by name, as in `d.x["a"]`',
    ],
    ["${[d[1] for d in [input.m]]}", "a dict's keys are text; got int(1..1)"],
    ["${[1 in d for d in [input.m]]}", "a dict's keys are text; got int(1..1)"],
    ['${input.xs["a"]}', "an index takes int, got Literal(a)"],
    ["${input.xs[1.5:]}", "slice bounds take int, got float(1.5..1.5)"],
  ])("%s", (binding, message) => {
    const error = loadError(() => loadedNodes(typedConsumer(binding)));
    expect(error.message).toBe(`flow has expressions that can never succeed:\n  node 'c' input 'x' from: ${message}`);
  });

  test.each([
    "${input.xs[0]}",
    "${input.s[-1]}",
    "${input.s[1:]}",
    "${input.any[0]}",
    "${input.xs[input.n]}",
    '${input.m["first-name"]?.k}',
    '${[d["a"]?.k for d in [input.m]]}',
    "${[len(d) for d in [input.m]]}",
    "${input.m[input.s]}",
    '${"a" in input.m}',
    "${len(input.m)}",
    "${1 in input.rec}",
  ])(
    "%s loads",
    (binding) => {
      expect(() => loadedNodes(typedConsumer(binding))).not.toThrow();
    },
  );
});

describe("a value is a dict only where it is declared one, never by narrowing", () => {
  /** A flow whose CASE runs node `c` (flow-style YAML) when `isinstance(input.<name>, <typ>)`. */
  const narrowed = (name: string, typ: string, c: string) => `id: p
name: p
typedefs:
  R: {a: int}
  M: dict(str, int)
  LM: list(M)
input:
  a: !Any
  o: !object
  oa: !Optional(Any)
  m: !dict(str;int)
defs:
  one:
    input: {v: !int}
    nodes:
      p: {kind: code, input: {o: "\${input.v}"}, output: !int, code: return 1}
    output: \${p.output}
nodes:
  route:
    kind: case
    cases:
      - when: \${isinstance(input.${name}, ${typ})}
        then: c
    else: e
  c: ${c}
  e: {kind: code, code: return 0}
output: \${c.output | e.output}
`;
  const code = (binding: string) => `{kind: code, input: {x: '${binding}'}, code: return inputs}`;
  const only = (text: string, typeIt = `type ${text} as dict(str,int) where it is bound (\`!dict(str;int)\`)`) =>
    `${text} is only narrowed to dict(str,int), and only a value declared a dict takes a key or len as one; ${typeIt}`;

  test.each([
    ["a", "M", code('${input.a["k"]}'), only("input.a")],
    ["o", "M", code('${input.o["k"]}'), only("input.o")],
    ["oa", "M", code('${input.oa["k"] :- 0}'), only("input.oa")],
    ["a", "M", code("${len(input.a)}"), only("input.a")],
    [
      "a",
      "LM",
      code('${[d["k"] for d in input.a]}'),
      only("d", "type input.a as list(dict(str,int)) where it is bound (`!list(dict(str;int))`)"),
    ],
    [
      "a",
      "LM",
      `{kind: map, over: '\${input.a}', call: one, input: {v: '\${item["k"] :- 0}'}}`,
      only("item", "type the list item iterates as list(dict(str,int))"),
    ],
    ["a", "M", `{kind: call, call: one, input: {v: '\${input.a["k"]}'}}`, only("input.a")],
  ])("isinstance(input.%s, %s), then %s", (name, typ, c, message) => {
    expect(loadError(() => loadedNodes(narrowed(name, typ, c))).message).toContain(message);
  });

  test.each([
    ["a", "M", code('${"k" in input.a}')],
    ["m", "R", code('${input.m["a"]}')],
    ["m", "R", code("${len(input.m)}")],
    ["m", "R", `{kind: call, call: one, input: {v: '\${input.m["a"] :- 0}'}}`],
  ])("isinstance(input.%s, %s), then %s loads", (name, typ, c) => {
    expect(() => loadedNodes(narrowed(name, typ, c))).not.toThrow();
  });

  test("a dict narrowed to a record keeps a dict's key, which a required input takes with a default", () => {
    const text = narrowed("m", "R", `{kind: call, call: one, input: {v: '\${input.m["a"]}'}}`);
    expect(loadError(() => loadedNodes(text)).message).toContain("a dict's key may be absent");
  });

  test.each([
    ["a key on what isn't read by name", "${(input.m :- 1)['a']}", "an index takes int, got Literal(a)"],
    ["an index of another kind", "${input.m[1.5]}", "an index takes int, got float(1.5..1.5)"],
  ])("declaring a dict wouldn't help with %s, so the error doesn't say it", (_name, binding, problem) => {
    const text = `id: p\nname: p\ninput: {m: !Any }\nnodes:\n  c: {kind: code, input: {v: "${binding}"}, code: return 1}\noutput: \${c.output}\n`;
    expect(loadError(() => loadedNodes(text)).message).toEndWith(` from: ${problem}`);
  });

  test.each([
    ["an untyped node's output", "  x: {kind: code, code: 'return {}'}\n", '${x.output["a"] :- 0}', "Literal(a)"],
    ["a union's field that only one member types as a dict", "", '${input.w.m["k"]}', "Literal(k)"],
  ])("a text index on a reference of unknown type is refused in a binding: %s", (_name, node, binding, label) => {
    const text = `id: p
name: p
typedefs:
  A: {kind: Literal(a), m: "dict(str, int)"}
  K: {k: int}
  C: {kind: Literal(c), m: K}
  W: Union(A, C)
input:
  w: !W
nodes:
${node}  c: {kind: code, input: {v: '${binding}'}, code: return inputs}
output: \${c.output}
`;
    expect(loadError(() => loadedNodes(text)).message).toBe(
      `flow has expressions that can never succeed:\n  node 'c' input 'v' from: an index takes int, got ${label}${DECLARE}`,
    );
  });
});

describe("a dict that a union's member declares is one where a CASE routes to that member", () => {
  /**
   * A flow whose CASE on `input.w.kind` routes `a` and `b` to node `c`, which binds `x: <binding>`,
   * or only `a` with `cases` left out. Each member's `m` has the type given, or none.
   */
  const routed = (binding: string, types: Record<"A" | "B" | "C", string | null>, to = ["a"], c?: string) => `id: p
name: p
typedefs:
  R: {a: int}
${Object.entries(types)
  .map(([name, m]) => `  ${name}: {kind: Literal(${name.toLowerCase()})${m === null ? "" : `, m: "${m}"`}}\n`)
  .join("")}  V: Union(A, B, C)
  X: {is: Literal(x), v: V}
  Y: {is: Literal(y)}
  W: Union(X, Y)
input:
  w: !V
  in: !Optional(W)
  k: !str a
  n: !int 0
defs:
  one:
    input: {v: !Any }
    nodes:
      p: {kind: code, input: {o: "\${input.v}"}, code: return inputs.o}
    output: \${p.output}
nodes:
  route:
    kind: case
    on: \${input.w.kind}
    cases: [${to.map((tag) => `{when: ${tag}, then: c}`).join(", ")}]
    else: e
  c: ${c ?? `{kind: code, input: {x: ${JSON.stringify(binding)}}, code: return inputs.x}`}
  e: {kind: code, code: return 'else'}
output: \${c.output | e.output}
`;
  const D = "dict(str, int)";
  const A = { A: D, B: null, C: null };
  const a = (m: unknown) => ({ w: { kind: "a", m } });

  test.each<[string, unknown]>([
    ["${input.w.m['a']}", 1n],
    ["${input.w.m['absent']}", null],
    ["${input.w.m[input.k]}", 1n],
    ["${len(input.w.m)}", 2n],
    ["${'b' in input.w.m}", true],
    ["${[d['b'] for d in [input.w.m]]}", [2n]],
    ["${[k for k in ['a', 'z'] if k in input.w.m]}", ["a"]],
    ["${input.w.m['a'] if input.n == 0 else 0}", 1n],
    ["n is ${input.w.m['a']}", "n is 1"],
  ])("%s loads and runs", async (binding, result) => {
    expect(await ok(routed(binding, A), a({ a: 1n, b: 2n }))).toStrictEqual(result);
  });

  test.each([
    "{kind: call, call: one, input: {v: \"${input.w.m['a'] :- 0}\"}}",
    "{kind: code, input: {x: {y: [\"${input.w.m['a']}\"]}}, code: 'return inputs.x.y[0]'}",
    "{kind: code, input: {x: !int \"${input.w.m['a']}\"}, code: return inputs.x}",
  ])("at another site: %s", async (c) => {
    expect(await ok(routed("", A, ["a"], c), a({ a: 1n }))).toBe(1n);
  });

  test.each([
    ["['a']", A],
    [".a", A],
    ["['a']", { ...A, B: "Any" }],
  ])("a child's required input takes the key only with a default: %s", (read, types) => {
    const c = `{kind: call, call: one, input: {v: "\${input.w.m${read}}"}}`;
    expect(loadError(() => loadedNodes(routed("", types, ["a"], c))).message).toStartWith(
      "call node 'c': binding 'v' — child expects 'Any', source is 'Optional(int)'; a dict's key may be absent, ",
    );
  });

  test("a MAP reads a key of its item, or of an item's field", async () => {
    for (const [over, read] of [["[{a: 1}]", "item['a']"], ["[{m: {a: 1}}]", "item.m['a']"]]) {
      const type = read === "item['a']" ? D : "Holder";
      const text = `id: p
name: p
typedefs:
  Holder: {m: "${D}"}
  Items: list(${type})
input:
  xs: !Items ${over}
defs:
  one:
    input: {v: !int }
    nodes:
      p: {kind: code, input: {o: "\${input.v}"}, code: return inputs.o}
    output: \${p.output}
nodes:
  c: {kind: map, over: "\${input.xs}", call: one, input: {v: "\${${read} :- 0}"}}
output: \${c.output}
`;
      expect(await ok(text, {})).toStrictEqual([1n]);
    }
  });

  test("a dict in one member's record, that another member's lacks, is left to the run", async () => {
    const reads = (binding: string) => `id: p
name: p
typedefs:
  F: {f: "${D}"}
  Z: {z: int}
  P: {is: Literal(p), h: F}
  Q: {is: Literal(q), h: Z}
  U: Union(P, Q)
input: {q: !U }
nodes:
  c: {kind: code, input: {x: "${binding}"}, code: return inputs.x}
output: \${c.output}
`;
    const p = { q: { is: "p", h: { f: { a: 1n } } } };
    expect(await ok(reads("${input.q.h.f['a']}"), p)).toBe(1n);
    expect(await ok(reads("${1 in input.q.h.f}"), p)).toBe(false);
    for (const read of ["[0]", "[0:1]"]) expect(() => loadedNodes(reads(`\${input.q.h.f${read}}`))).not.toThrow();
    for (const [read, problem] of [
      ["[1.5]", "an index takes int, got float(1.5..1.5)"],
      ["['a':]", "slice bounds take int, got Literal(a)"],
    ] as const) {
      expect(loadError(() => loadedNodes(reads(`\${input.q.h.f${read}}`))).message).toEndWith(` from: ${problem}`);
    }
  });

  test("and where two branches reach the node, each with the same dict", async () => {
    const text = routed("${input.w.m['a']}", { A: D, B: D, C: null }, ["a", "b"]);
    expect(await ok(text, a({ a: 1n }))).toBe(1n);
    expect(await ok(text, { w: { kind: "b", m: { a: 2n } } })).toBe(2n);
  });

  test("and in a nested union", async () => {
    const text = routed("${input.in.v.m['a']}", A)
      .replace("  in: !Optional(W)", "  in: !W")
      .replace("on: ${input.w.kind}", "on: ${input.in.is}")
      .replace("{when: a, then: c}", "{when: x, then: two}")
      .replace("  c: {", "  two: {kind: case, on: \"${input.in.v.kind}\", cases: [{when: a, then: c}], else: e}\n  c: {");
    expect(await ok(text, { ...a({}), in: { is: "x", v: { kind: "a", m: { a: 1n } } } })).toBe(1n);
  });

  test("a dict that may be null reads as any such dict does: null is a miss", async () => {
    const types = { ...A, A: `Optional(${D})` };
    expect(await ok(routed("${input.w.m['a'] :- 7}", types), a({ a: 1n }))).toBe(1n);
    expect(await ok(routed("${input.w.m['a'] :- 7}", types), a(null))).toBe(7n);
    expect(await ok(routed("${'a' in input.w.m}", types), a({ a: 1n }))).toBe(true);
  });

  test.each<[string, string, unknown]>([
    ["list(R)", "[r.t for r in input.w.m]", [{ a: 1n }]],
    ["Optional(R)", "[r.t for r in [input.w.m] if r != null]", { a: 1n }],
    ["dict(str, R)", "[r.t for r in values(input.w.m)]", { k: { a: 1n } }],
  ])("and a record in the member's %s reads an absent Optional field as null through a variable: %s", async (type, read, m) => {
    const text = routed(`\${${read}}`, { ...A, A: type }).replace("  R: {a: int}\n", "  R: {a: int, t: Optional(str)}\n");
    expect(await ok(text, a(m))).toStrictEqual([null]);
  });

  const from = "flow has expressions that can never succeed:\n  node 'c' input 'x' from: ";
  const only = (type: string) =>
    `${from}input.w.m is only narrowed to ${type}, and only a value declared a dict takes a key or len as one; ` +
    `declare input.w.m as ${type} in the type that holds it`;
  test.each<[string, string, Record<"A" | "B" | "C", string | null>, string]>([
    ["a key that isn't text", "${input.w.m[0]}", A, `${from}a dict's keys are text; got int(0..0)`],
    ["a slice", "${input.w.m[0:1]}", A, `${from}slicing takes a list or text, got dict(str,int)`],
    ["another dict in another member", "${input.w.m['a']}", { ...A, C: "dict(str, str)" }, only("dict(str,int)")],
    ["a record in another member", "${input.w.m['a']}", { ...A, B: "R" }, only("dict(str,int)")],
    ["a list in another member", "${len(input.w.m)}", { ...A, B: "list(int)" }, only("dict(str,int)")],
  ])("%s is still refused: %s", (_name, binding, types, message) => {
    expect(loadError(() => loadedNodes(routed(binding, types))).message).toBe(message);
  });

  test("where another member leaves the field untyped, it takes a key and an index, as the value may be either", async () => {
    const types = { ...A, B: "Any" };
    for (const to of [["a"], ["a", "b"], ["b"]]) {
      const key = routed("${input.w.m['a']}", types, to);
      if (to.includes("a")) expect(await ok(key, a({ a: 1n }))).toBe(1n);
      else expect(await ok(key, { w: { kind: "b", m: { a: 1n } } })).toBe(1n);
    }
    for (const to of [["b"], ["a", "b"]]) {
      expect(await ok(routed("${input.w.m[0]}", types, to), { w: { kind: "b", m: [5n] } })).toBe(5n);
      expect(loadError(() => loadedNodes(routed("${input.w.m[[0]]}", types, to))).message).toBe(
        `${from}an index takes int, got list(int)`,
      );
    }
    const guarded = "${input.w.m['a'] if input.w.kind == 'a' else 0}";
    expect(await ok(routed(guarded, types, ["a", "b"]), a({ a: 1n }))).toBe(1n);
  });

  /** A flow whose node `c` reads `\${<read>}` of the member that leaves `m` untyped, where `isinstance` narrows it to `N`. */
  const checked = (read: string, N: string) =>
    routed("", { ...A, B: "Any" }, ["b"], '{kind: case, cases: [{when: "isinstance(input.w.m, N)", then: d}], else: e}')
      .replace("typedefs:\n", `typedefs:\n  N: "${N}"\n`)
      .replace("  e: {", `  d: {kind: code, input: {x: "\${${read}}"}, code: return inputs.x}\n  e: {`)
      .replace("c.output", "d.output");

  test.each(["dict(str, int)", "dict(str, Any)", "R"])("and so it does under a check for %s", async (N) => {
    const value = { w: { kind: "b", m: { a: 1n } } };
    expect(await ok(checked("input.w.m['a']", N), value)).toBe(1n);
    expect(await ok(checked("len(input.w.m)", N), value)).toBe(1n);
    const refusal = (read: string) => loadError(() => loadedNodes(checked(read, N))).message;
    expect(refusal("input.w.m[0]")).toContain("a dict's keys are text; got ");
    expect(refusal("input.w.m[0:1]")).toContain("slicing takes a list or text, got ");
  });

  test("a check for another kind still refuses a key, and one for another dict still lets a test of any value run", async () => {
    for (const N of ["int", "list(int)"]) {
      expect(loadError(() => loadedNodes(checked("input.w.m['a']", N))).message).toEndWith("an index takes int, got Literal(a)");
    }
    expect(await ok(checked("0 in input.w.m", "dict(str, Any)"), { w: { kind: "b", m: { a: 1n } } })).toBe(false);
  });

  test.each([
    "[0 in p.m for p in [input.w]]",
    "[0 in d for p in [input.w] for d in [p.m]]",
    "[0 in d for d in [p.m for p in [input.w]]]",
  ])("a test of a key that isn't text runs, and is false, where a variable's dict is one by its member: %s", async (read) => {
    for (const B of [{}, { B: "Any" }]) {
      expect(await ok(routed(`\${${read}}`, { ...A, ...B }), a({ a: 1n }))).toStrictEqual([false]);
    }
  });
});

describe("a comprehension reads a union member's fields as a reference does", () => {
  const D = "dict(str, int)";
  /** A flow that outputs `binding` over a list `us` of a union: its member `A`, and the typedef `others` of `B`. */
  const over = (binding: string, others: string) => `id: p
name: p
typedefs:
  R: {k: "Optional(int)"}
  A: {kind: Literal(a), m: "${D}", ds: "list(${D})", rs: list(R)}
  ${others}
  U: Union(A, B)
input:
  us: !list(U)
output:
  x: ${JSON.stringify(binding)}
nodes: {}
`;
  const ABSENT = "B: {kind: Literal(b)}";
  const UNTYPED = "B: {kind: Literal(b), m: Any, ds: Any, rs: Any}";
  const us = [{ kind: "a", m: { k: 1n }, ds: [{ k: 2n }], rs: [{}] }, { kind: "b", m: 0n, ds: 0n, rs: 0n }];
  const value = (others: string) => ({ us: others === ABSENT ? [us[0], { kind: "b" }] : us });

  for (const others of [ABSENT, UNTYPED]) {
    test.each<[string, unknown]>([
      ["[p.m['k'] for p in input.us if p.kind == 'a']", [1n]],
      ["[p.m['absent'] for p in input.us if p.kind == 'a']", [null]],
      ["[len(p.m) for p in input.us if p.kind == 'a']", [1n]],
      ["['k' in p.m for p in input.us if p.kind == 'a']", [true]],
      ["[d['k'] for p in input.us if p.kind == 'a' for d in p.ds]", [2n]],
      ["[[d['k'] for d in p.ds] for p in input.us if p.kind == 'a']", [[2n]]],
      ["[r.k for p in input.us if p.kind == 'a' for r in p.rs]", [null]],
      ["[d['k'] for d in input.us[0].ds]", [2n]],
      ["[d['k'] for d in [p.m for p in input.us if p.kind == 'a']]", [1n]],
    ])(`%s, with ${others}`, async (expression, result) => {
      expect(await ok(over(`\${${expression}}`, others), value(others))).toStrictEqual({ x: result });
    });
  }

  test("a field that another member declares as another type is still no dict", () => {
    for (const other of ["B: {kind: Literal(b), m: \"dict(str, str)\"}", "B: {kind: Literal(b), m: R}"]) {
      const text = over("${[p.m['k'] for p in input.us if p.kind == 'a']}", other);
      expect(loadError(() => loadedNodes(text)).message).toEndWith(`an index takes int, got Literal(k)${DECLARE}`);
    }
  });

  test("the run says that a key isn't text, as load can't type the variable's field", async () => {
    const { failure } = await run(over("${[p.m[0] for p in input.us if p.kind == 'a']}", ABSENT), value(ABSENT));
    expect(failure?.message).toContain("a dict's keys are text; got int");
  });
});

describe("lists that differ only in what may be null read as one list where they join", () => {
  /** Read each item of `list`: an Optional field it leaves out, a key of its dict, and the dict's size. */
  const read = (list: string) => `[[r.note, r.scores['k'], len(r.scores)] for r in ${list} if r != null]`;
  const SITES: Record<string, (expression: string) => string> = {
    "a binding": (x) => `nodes:\n  n: {kind: code, input: {x: "\${${x}}"}, code: return inputs.x}\noutput: \${n.output}\n`,
    "an assert": (x) =>
      `nodes:\n  n: {kind: code, input: {as: "\${input.as}", old: "\${input.old}", by: "\${input.by}"}, ` +
      `asserts: ["${x.replaceAll("input.", "")} == [[null, 3, 1]]"], code: "return [[null, 3, 1]]"}\noutput: \${n.output}\n`,
    "a when:": (x) =>
      `nodes:\n  c: {kind: case, cases: [{when: "${x} == [[null, 3, 1]]", then: n}], else: e}\n` +
      `  n: {kind: code, code: "return [[null, 3, 1]]"}\n  e: {kind: code, code: return 'else'}\noutput: \${n.output | e.output}\n`,
    "a child flow's input": (x) =>
      `defs:\n  f: {input: {x: !Any }, nodes: {n: {kind: code, input: {x: "\${input.x}"}, code: return inputs.x}}, output: "\${n.output}"}\n` +
      `nodes:\n  n: {kind: call, call: f, input: {x: "\${${x}}"}}\noutput: \${n.output}\n`,
    "a child flow's output": (x) =>
      `defs:\n  f:\n    input: {as: !list(U) , old: !list(Optional(R)) , by: !dict(str;R) }\n` +
      `    nodes: {k: {kind: code, code: return 1}}\n    output: {x: "\${${x}}", k: "\${k.output}"}\n` +
      `nodes:\n  n: {kind: call, call: f, input: {as: "\${input.as}", old: "\${input.old}", by: "\${input.by}"}}\noutput: \${n.output.x}\n`,
  };
  const flowOf = (site: string, U: string, list: string) => `id: p
name: p
typedefs:
  R: {id: str, note: Optional(str), scores: "dict(str, int)"}
  A: {kind: Literal(a), sure: R, last: Optional(R)}
  B: {kind: Literal(b)}
  U: ${U}
input:
  as: !list(U)
  old: !list(Optional(R))
  by: !dict(str;R)
${SITES[site]!(read(list))}`;
  const item = { id: "r", scores: { k: 3n } };
  const inputs = { as: [{ kind: "a", sure: item, last: item }], old: [item], by: { k: item } };

  for (const U of ["A", "Union(A, B)"]) {
    for (const site of Object.keys(SITES)) {
      test.each([
        "([a.last for a in input.as if a.kind == 'a'] if input.as else input.old)",
        "([a.last for a in input.as if a.kind == 'a'] :- input.old)",
        "([a?.sure for a in input.as if a.kind == 'a'] if input.as else [input.by['k']])",
        "(input.old if input.as else values(input.by))",
      ])(`${site}, with items of ${U}: %s`, async (list) => {
        expect(await ok(flowOf(site, U, list), inputs)).toEqual([[null, 3n, 1n]]);
      });
    }
  }
});

describe("a builtin argument of a kind the builtin never takes is a load error", () => {
  test.each([
    ["${upper(input.n)}", "upper() takes str, got int"],
    ["${upper(input.maybe)}", "upper() takes str, got Optional(int)"],
    ["${upper(null)}", "upper() takes str, got null"],
    ["${sum(input.xs)}", "sum() takes a list of numbers, got list(str)"],
    ["${min(input.n)}", "min() takes a list of numbers or texts, got int"],
    ["${split(input.s, sep=input.n)}", "split() takes str for sep, got int"],
    ["${int(input.xs)}", "int() takes str, int, float or bool, got list(str)"],
    ["${len(5)}", "len() takes str or list, got int(5..5)"],
    ["${len(input.m if true else input.m)}", 'len() takes str or list, got dict(str,{"k":int})'],
    ["${keys(5)}", "keys() takes a record, got int(5..5)"],
    ['${round("2.5")}', 'round() takes a number, got Literal("2.5")'],
  ])("%s", (binding, message) => {
    const error = loadError(() => loadedNodes(typedConsumer(binding)));
    expect(error.message).toBe(`flow has expressions that can never succeed:\n  node 'c' input 'x' from: ${message}`);
  });

  test.each([
    "${upper(input.s)}",
    "${upper(input.any.name)}",
    '${upper(input.maybe :- "")}',
    "${round(input.n, null)}",
    "${split(input.s, null)}",
    "${str(input.xs)}",
    "${sum([1, 2.5, true])}",
    "${keys(input.m)}",
    "${[v.k for v in values(input.m)]}",
  ])("%s loads: the argument may be one", (binding) => {
    expect(() => loadedNodes(typedConsumer(binding))).not.toThrow();
  });

  test("in a condition, a literal argument is checked", () => {
    const text = CASE_FLOW.replace("Buy(d.output).conviction > 0.4", 'upper(5) == "5"');
    const error = loadError(() => loadedNodes(text));
    expect(error.message).toBe("case node 'route' cases[0].when: upper() takes str, got int(5..5)");
  });

  test("in a condition, a text index on a node's output loads when that is a dict", () => {
    const text = CASE_FLOW.replace("Buy(d.output).conviction > 0.4", `d.output["k"] > 0.4`);
    const message = `case node 'route' cases[0].when: an index takes int, got Literal(k)${DECLARE}`;
    expect(loadError(() => loadedNodes(text)).message).toBe(message);
    expect(() => loadedNodes(text.replace(/output: !object/, "output: !dict(str;float)"))).not.toThrow();
  });
});

// ---------- names that are not constructors ----------

test("a builtin type name in a binding is not a conversion", () => {
  const text = consumer("${bool(d.output)}");

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain(
    "unknown expression function 'bool'; types in expressions are typedef names; `bool(...)` is not a conversion",
  );
  expect(errorLine(error)).toBe(lineOf(text, "x: ${bool"));
});

test("Message, a built-in type, is not a constructor", () => {
  const error = loadError(() => loadedNodes(consumer("${Message(d.output)}")));
  expect(error.message).toContain(
    "unknown expression function 'Message'; types in expressions are typedef names; `Message(...)` is not a conversion",
  );
});

test("a builtin type name in a case when is not a conversion", () => {
  const text = CASE_FLOW.replace("Buy(d.output).conviction > 0.4", "bool(d.output) > 0");

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain("case node 'route' cases[0].when: unknown expression function 'bool'; types");
  expect(errorLine(error)).toBe(lineOf(text, "bool(d.output)"));
});

test("an unknown name in a case when is an unknown function", () => {
  const text = CASE_FLOW.replace("Buy(d.output)", "Hold(d.output)");

  expect(loadError(() => loadedNodes(text)).message.split("\n")[0]).toMatch(/unknown expression function 'Hold'$/);
});

test("a constructor in a sleep's until is a binding, checked as a date", () => {
  // A sleep's until: is a TOOL input, where a constructor builds a value; its type must fit.
  const text =
    "id: w\nname: w\n" +
    TYPEDEFS +
    `input:
  when: !date
nodes:
  w:
    kind: call
    call: sleep
    input:
      until: \${Size(input.when)}
output: \${w.output}
`;

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain(
    "node 'w' (call: sleep) input 'until': must be a date or datetime, but the value is Literal(l, m, s)",
  );
  expect(errorLine(error)).toBe(lineOf(text, "until:"));
});

test("a constructor in a call node's asserts is a located load error", () => {
  const text =
    "id: p\nname: p\n" +
    TYPEDEFS +
    `input:
  order: !object
defs:
  check:
    input:
      order: !object
    nodes:
      e:
        kind: code
        input:
          order: \${input.order}
        code: |
          return inputs["order"]
    output: \${e.output}
nodes:
  run:
    kind: call
    call: check
    input:
      order: \${input.order}
    asserts:
      - Buy(output).conviction > 0
output: \${run.output}
`;

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toBe(
    "flow has invalid node asserts:\n" +
      "  node 'run' assert 'Buy(output).conviction > 0': Buy(...) in a call node's asserts is not " +
      "supported; assert inside the child flow",
  );
  expect(errorLine(error)).toBe(lineOf(text, "Buy(output)"));
});

test("a constructor in an agent prompt is a located load error", () => {
  const text =
    "id: a\nname: a\n" +
    TYPEDEFS +
    `input:
  order: !object
nodes:
  ask:
    kind: agent
    input:
      order: \${input.order}
    prompt: "Is it a buy? \${Buy(order)}"
    output: !str
output: \${ask.output}
`;

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain("unknown prompt function 'Buy'");
  expect(error.message).toContain(
    "build or check a typed value with a `typedefs:` constructor `T(...)` in an input binding",
  );
  expect(errorLine(error)).toBe(lineOf(text, "prompt:"));
});

// ---------- static types ----------

/** Like `HEAD`, with `d` declaring `dOutput`. */
const typedHead = (dOutput: string) => HEAD.replace("    output: !object\n", `    output: ${outputTag(dOutput)}\n`);

test("a field read on a constructor result type checks", () => {
  loadedNodes(consumer("${Buy(d.output).conviction}"));
  const text = consumer("${Buy(d.output).size}");

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain("reference ${Buy(...).size} reads unknown field 'size' on record");
  expect(errorLine(error)).toBe(lineOf(text, "x: ${Buy"));
});

test("a field read on a constructor in a case when type checks", () => {
  const text = CASE_FLOW.replace("Buy(d.output).conviction", "Buy(d.output).size");

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain("reads unknown field 'size' on record");
  expect(errorLine(error)).toBe(lineOf(text, "Buy(d.output).size"));
});

test("a disjoint argument is a load error", () => {
  const text =
    typedHead("Sell") +
    `  c:
    kind: code
    input:
      x: \${Buy(d.output)}
    code: |
      return inputs["x"]
output: \${c.output}
`;

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain(
    'Buy(...): the value is {"action":Literal(sell),"price":float}, which can never be a Buy',
  );
  expect(errorLine(error)).toBe(lineOf(text, "x: ${Buy"));
});

test("a narrower or unknown argument loads", () => {
  loadedNodes(typedHead("Decision") + "output: ${Buy(d.output)}\n");
  loadedNodes(typedHead("Optional(Buy)") + "output: ${Buy(d.output)}\n");
});

test("keywords missing a required field are a load error", () => {
  const text = consumer("${Buy(conviction=d.output.conviction)}");

  const error = loadError(() => loadedNodes(text));

  expect(error.message).toContain("Buy(...) is missing required field `action`");
  expect(errorLine(error)).toBe(lineOf(text, "x: ${Buy"));
});

test("keywords missing a field in a case when are a load error", () => {
  const text = CASE_FLOW.replace("Buy(d.output)", "Buy(conviction=d.output.conviction)");

  expect(loadError(() => loadedNodes(text)).message).toContain("Buy(...) is missing required field `action`");
});

test("an unknown keyword field is a load error", () => {
  const text = consumer('${Buy(action="buy", conviction=1, size="m")}');

  expect(loadError(() => loadedNodes(text)).message).toContain("Buy has no field 'size' (fields: action, conviction)");
});

test.each([
  [
    '${Buy(action="sell", conviction=1)}',
    "Buy(...) field 'action': declared Literal(buy), but the value is Literal(sell)",
  ],
  ['${Buy(action="buy", conviction=d.output)}', "Buy(...) field 'conviction': declared float, but the value is str"],
])("a disjoint keyword field is a load error: %s", (binding, message) => {
  const text =
    typedHead("str") +
    `  c:
    kind: code
    input:
      x: ${binding}
    code: |
      return inputs["x"]
output: \${c.output}
`;

  expect(loadError(() => loadedNodes(text)).message).toContain(message);
});

test("keywords cannot build a union", () => {
  const error = loadError(() => loadedNodes(consumer("${Decision(conviction=1)}")));

  expect(error.message).toContain(
    "Decision is a union; construct a member (Buy(...) or Sell(...)), or check a value with Decision(x)",
  );
});

test("keywords cannot build a scalar type", () => {
  const error = loadError(() => loadedNodes(consumer('${Size(name="m")}')));

  expect(error.message).toContain("Size is not a record, so Size(...) takes one value to check, as in Size(x)");
});

describe("constructor messages at a case when", () => {
  test.each([
    [
      "Decision(conviction=1).conviction > 0.4",
      "Decision is a union; construct a member (Buy(...) or Sell(...)), or check a value with Decision(x)",
    ],
    ['Size(name="m") == "m"', "Size is not a record, so Size(...) takes one value to check, as in Size(x)"],
    [
      'Buy(action="buy", conviction=1, size="m").conviction > 0.4',
      "Buy has no field 'size' (fields: action, conviction)",
    ],
    ['Buy("x").conviction > 0.4', "Buy(...): the value is Literal(x), which can never be a Buy"],
    [
      'Buy(d.output).conviction > 0.4 and Size(3) == "m"',
      "Size(...): the value is int(3..3), which can never be a Size",
    ],
    [
      'Buy(action="sell", conviction=1).conviction > 0.4',
      "Buy(...) field 'action': declared Literal(buy), but the value is Literal(sell)",
    ],
    [
      'Buy(conviction=true, action="buy").conviction > 0.4',
      "Buy(...) field 'conviction': declared float, but the value is bool",
    ],
    ["upper(d.output).size > 0", "reference ${upper(...).size} reads field 'size' on type str, which has no fields"],
  ])("%s", (when, message) => {
    const text = CASE_FLOW.replace("Buy(d.output).conviction > 0.4", when);

    const error = loadError(() => loadedNodes(text));

    expect(error.message).toBe(`case node 'route' cases[0].when: ${message}`);
    expect(errorLine(error)).toBe(lineOf(text, "- when:"));
  });
});

// ---------- harvested conformance cases ----------

test.each<CaseRow>(
  [
    "a_builtin_type_name_in_a_case_when_is_not_a_conversion",
    "a_constructor_in_wait_until",
    "a_field_read_on_a_constructor_in_a_case_when",
    "a_malformed_constructor_call_in_a_case_when",
    "an_unknown_name_in_a_case_when_is_an_unknown_function",
    "keywords_missing_a_field_in_a_case_when",
    "a_constructor_in_an_agent_prompt",
    "a_disjoint_argument_is_a_load_error",
    "a_disjoint_keyword_field_is_a_load_error",
    "a_field_read_on_a_constructor_result_type_checks",
    "a_malformed_constructor_call_in_a_binding",
    "an_unknown_keyword_field_is_a_load_error",
    "keywords_cannot_build_a_scalar_type",
    "keywords_cannot_build_a_union",
    "keywords_missing_a_required_field",
    "downstream_sees_the_constructed_type",
  ].map((name) => ({ id: `load-types/compose_constructor_load__${name}`, call: assembled })),
)("assembled: $id", runCase);

test("assembled: load-types/compose_constructor_load__a_constructor_in_a_call_nodes_asserts", () => {
  runCase({ id: "load-types/compose_constructor_load__a_constructor_in_a_call_nodes_asserts", call: assembled });
});
