/**
 * A condition gets the builtin-argument and subscript checks of a binding at load: a CASE `when:`,
 * a LOOP `while:` or `until:`, a node assert and a flow assert. Each is typed as its site reads it
 * when the flow runs, so a condition that can hold still loads.
 */

import { afterAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { runFlow } from "../../src/run.ts";
import { loadErrorAsync } from "../helpers/declarations.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-condition-checks-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const env = hostEnv(dir);

const TYPES = {
  n: "!int",
  xs: "!list(int)",
  rec: "!R",
  m: "!dict(str;int)",
  ms: "!list(dict(str;int))",
  any: "!Any",
  w: "!W",
};
const NAMES = Object.keys(TYPES);
const each = (make: (name: string) => string) => `{${NAMES.map((name) => `${name}: ${make(name)}`).join(", ")}}`;
/** Every input of the flow, typed, with a value. */
const HEAD = `id: p
name: p
typedefs:
  A: {kind: Literal(a), m: "dict(str, int)"}
  B: {kind: Literal(b), s: str}
  W: Union(A, B)
  R: {a: int, d: "dict(str, int)"}
input:
  n: !int 3
  xs: !list(int) [1, 2]
  rec: !R {a: 1, d: {a: 2}}
  m: !dict(str;int) {a: 2}
  ms: !list(dict(str;int)) [{a: 2}]
  any: !Any {a: 2}
  w: !W {kind: a, m: {a: 2}}
`;
const INPUTS = each((name) => `"\${input.${name}}"`);
const TYPED = each((name) => `${TYPES[name as keyof typeof TYPES]} `);
/** A CODE node `<id>` that returns its inputs, typed or not. */
const echo = (id: string, output: string | null, more = "") =>
  `  ${id}: {kind: code, input: ${INPUTS}, ${output === null ? "" : `output: ${output}, `}code: return inputs${more}}\n`;
/** A def that takes every value, typed, and returns them. */
const DEF = `defs:
  same:
    input: ${TYPED}
    nodes:
    ${echo("p", TYPED)}    output: \${p.output}
`;
const asserts = (text: string) => `, asserts: [${JSON.stringify(text)}]`;

/** One place a condition is written. */
interface Site {
  /** The flow that holds it. */
  readonly flow: (condition: string) => string;
  /** How an error names it. */
  readonly where: (condition: string) => string;
  /** What a read of an input starts with. */
  readonly reads: string;
  /** Whether a read takes no field, as a flow assert's short name doesn't. */
  readonly whole?: boolean;
}

const when: Site = {
  flow: (text) => `${HEAD}nodes:
  route:
    kind: case
    cases:
      - when: ${JSON.stringify(text)}
        then: a
    else: b
  a: {kind: code, code: return 1}
  b: {kind: code, code: return 0}
output: \${a.output | b.output}
`,
  where: () => "case node 'route' cases[0].when",
  reads: "input.",
};
const loop = (key: "while" | "until"): Site => ({
  flow: (text) => `${HEAD}${DEF}nodes:
  lp:
    kind: loop
    ${key}: ${JSON.stringify(text)}
    max: 1
    on_max_exceeded: output
    call: same
    input: ${INPUTS}
output: \${lp.output.n}
`,
  where: () => `loop node 'lp' ${key}`,
  reads: "",
});
const nodeAssert = (node: (asserts: string) => string, reads: string, id = "c"): Site => ({
  flow: (text) => `${HEAD}${DEF}nodes:\n${node(asserts(text))}output: \${${id}.output}\n`,
  where: (text) => `node '${id}' assert ${text.includes("'") ? JSON.stringify(text) : `'${text}'`}`,
  reads,
});
const flowAssert = (reads: string, whole = false): Site => ({
  flow: (text) => `${HEAD}asserts: [${JSON.stringify(text)}]\nnodes:\n${echo("c", TYPED)}output: \${c.output.n}\n`,
  where: (text) => `flow assert ${text.includes("'") ? JSON.stringify(text) : `'${text}'`}`,
  reads,
  whole,
});
/** A CALL or a one-turn LOOP of `same`, as `inputs` binds it. */
const spawner = (more: string, inputs = INPUTS) => (text: string) =>
  `  c: {${more}, call: same, input: ${inputs}${text}}\n`;

const SITES: Readonly<Record<string, Site>> = {
  "a case `when:`": when,
  "a loop `while:`": loop("while"),
  "a loop `until:`": loop("until"),
  "a node assert on an input": nodeAssert((text) => echo("c", TYPED, text), ""),
  "a node assert on the output": nodeAssert((text) => echo("c", TYPED, text), "output."),
  "a call assert on an input": nodeAssert(spawner("kind: call"), ""),
  "a call assert on the output": nodeAssert(spawner("kind: call"), "output."),
  "a loop assert on a carried field": nodeAssert(spawner("kind: loop, times: 1"), ""),
  "a loop assert on the output": nodeAssert(spawner("kind: loop, times: 1"), "output."),
  "a flow assert on an input": flowAssert("input."),
  "a flow assert on an input by its short name": flowAssert("", true),
  "a flow assert on a node's output": flowAssert("c.output."),
};

/** `condition` with each `@name` read as `site` reads input `name`. */
const at = (site: Site, condition: string) => condition.replaceAll("@", site.reads);
const loadError = async (text: string) => await loadErrorAsync(loadFlow(text));
const runs = async (text: string) => {
  const result = await runFlow(await loadFlow(text), {}, { env });
  expect(result.failure).toBeNull();
  return result.output;
};

describe.each(Object.entries(SITES))("in %s", (_name, site) => {
  test.each([
    ["len(@n) > 0", "len() takes str or list, got int"],
    ["upper(@n) == 'x'", "upper() takes str, got int"],
    ["len(@rec) > 0", 'len() takes str or list, got {"a":int,"d":dict(str,int)}'],
    ["@n[0] == 1", "indexing takes a list or text, got int"],
    ["@n[1:] == 1", "slicing takes a list or text, got int"],
    [
      "@rec[0] == 1",
      'indexing takes a list or text, got {"a":int,"d":dict(str,int)}; read a record\'s field with a dot, as in `r.name`',
    ],
    ["@xs['a'] == 1", "an index takes int, got Literal(a)"],
    ["@any['a'] == 1", "an index takes int, got Literal(a)"],
    ["@m[0] == 1", "a dict's keys are text; got int(0..0)"],
    ["@m[1:] == 1", "slicing takes a list or text, got dict(str,int)"],
    ["any([len(x) > 0 for x in @xs])", "len() takes str or list, got int"],
    ["any([x['a'] > 0 for x in @xs])", "indexing takes a list or text, got int"],
    ["any([d[1] > 0 for d in @ms])", "a dict's keys are text; got int(1..1)"],
  ])("%s is a load error, as in a binding", async (condition, problem) => {
    const written = at(site, condition);
    const text = site.flow(written);

    const error = await loadError(text);

    expect(error.message).toBe(`${site.where(written)}: ${problem}`);
    const line = error.diagnostic.frames[0]!.range.startLine;
    expect(text.split("\n")[line - 1]).toContain(JSON.stringify(written));
    const binding = `${HEAD}nodes:\n  c: {kind: code, input: {v: ${JSON.stringify(`\${${at(when, condition)}}`)}}, code: return 1}\noutput: \${c.output}\n`;
    expect((await loadError(binding)).message).toContain(`node 'c' input 'v' from: ${problem}`);
  });

  const loaded = [
    "@m['a'] > 1",
    "(@m['b'] :- 5) > 1",
    "len(@m) > 0",
    "'a' in @m",
    "@rec.d['a'] > 1",
    "any([d['a'] > 1 for d in @ms])",
    "@xs[0] == 1",
    "len(@xs[1:]) == 1",
    "@any.a == 2",
    "len(@any?.b :- 'x') == 1",
  ];
  test.each(loaded.filter((text) => site.whole !== true || !/@\w+\??\./.test(text)))("%s loads and holds", async (condition) => {
    await runs(site.flow(at(site, condition)));
  });
});

describe("a dict read at a site run time types by more than the binding", () => {
  test.each([
    ["a case `when:`", when],
    ["a loop `until:`", loop("until")],
    ["a node assert", SITES["a node assert on an input"]!],
    ["a flow assert", SITES["a flow assert on an input"]!],
  ])("in %s, a field only one union member declares is the dict it declares", async (_name, site) => {
    await runs(site.flow(at(site, "@w.kind == 'a' and @w.m['a'] > 1")));
  });

  // An untyped node's values, which the called def declares.
  const untyped = each((name) => `"\${u.output.${name}}"`);
  const fromUntyped = (more: string, reads: string) =>
    nodeAssert((text) => echo("u", null) + spawner(more, untyped)(text), reads);

  test("a call's assert on the output reads the inputs as the called flow declares them", async () => {
    const site = fromUntyped("kind: call", "");
    await runs(site.flow("m['a'] > 1 and len(m) == 1 and output.n == 3"));
    // Without the output, the call itself checks it, on what the caller bound.
    expect((await loadError(site.flow("m['a'] > 1"))).message).toBe(
      `node 'c' assert "m['a'] > 1": an index takes int, got Literal(a)`,
    );
    expect((await loadError(site.flow("output.n == 3 and len(n) > 0"))).message).toBe(
      "node 'c' assert 'output.n == 3 and len(n) > 0': len() takes str or list, got int",
    );
  });
});

describe("a field that may be null", () => {
  const optional = (text: string) =>
    text.replace('R: {a: int,', 'R: {a: "Optional(int)",').replace("rec: !R {a: 1,", "rec: !R {").replace('kind: Literal(a),', 'kind: Literal(a), q: "Optional(int)",');

  test.each([
    ["of a record", "input.rec.a"],
    ["that only one union member declares", "input.w.q"],
  ])("%s keeps its type", async (_name, field) => {
    const guarded = (text: string) => optional(when.flow(`input.w.kind == 'a' and ${text}`));
    expect((await loadError(guarded(`len(${field}) > 0`))).message).toBe(
      "case node 'route' cases[0].when: len() takes str or list, got Optional(int)",
    );
    await runs(guarded(`len(${field} :- 'ab') == 2`));
  });
});

describe("a loop reads its seeds on the first turn and what its body returned on the others", () => {
  /** A loop over one carried field `x`, seeded with `seed` (YAML), whose body returns `returned`. */
  const carried = (seed: string, returned: string, keys: string) => `${HEAD}defs:
  turn:
    input: {x: !Optional(Any) }
    nodes:
      p: {kind: code, input: {x: "\${input.x}"}, ${returned}}
    output: {x: "\${p.output}"}
nodes:
  u: {kind: code, input: {m: "\${input.m}"}, code: 'return inputs["m"]'}
  l: {kind: code, code: 'return [1n]'}
  lp: {kind: loop, ${keys}, call: turn, input: {x: ${seed}}}
output: \${lp.output}
`;
  const until = (text: string) => `until: ${JSON.stringify(text)}, max: 1, on_max_exceeded: output`;
  const asWhile = (text: string) => `while: ${JSON.stringify(text)}, max: 1, on_max_exceeded: output`;
  const assert = (text: string) => `times: 1${asserts(text)}`;
  const DICT = "output: !dict(str;int) , code: 'return {a: 2n}'";
  const INT = "output: !int , code: return 4n";

  test.each([
    ["an untyped seed is the dict the body returns", '"${u.output}"', DICT, assert("x['a'] > 1")],
    ["so is a null seed", "null", DICT, assert("(x['a'] :- 2) > 1")],
    ["so is a record seed, once the body has run", "{b: 1}", DICT, assert("(x?.a :- 2) > 1 and len(output.x) == 1")],
    ["a seed of another kind", "ab", INT, asWhile("x == 4 or len(x) > 0")],
    ["a seed of any type", '"${input.any.b :- [1]}"', INT, asWhile("x == 4 or len(x) > 0")],
    ["a seed whose type load doesn't know", '"${l.output}"', INT.replace("int", "Optional(int)"), asWhile("x == 4 or len(x) > 0")],
    ["a dict seed, and a body that returns a list it doesn't type", '"${input.m}"', "code: 'return [1n]'", assert("output.x == null or x[0] == 1")],
  ])("%s", async (_name, seed, returned, keys) => {
    const result = await runFlow(await loadFlow(carried(seed, returned, keys)), {}, { env });
    expect(result.failure?.code).not.toBe("condition.evaluate");
  });

  const LEN = "len() takes str or list, got int";
  test.each([
    ["a seed and a body of one type", "3", INT, asWhile("len(x) > 0"), `loop node 'lp' while: ${LEN}`],
    ["a null seed", "null", INT, asWhile("x == null or len(x) > 0"), `loop node 'lp' while: ${LEN}`],
    ["an `until:`, which never tests the seed", "ab", INT, until("len(x) > 0"), `loop node 'lp' until: ${LEN}`],
    ["an assert", "3", INT, assert("len(x) > 0"), `node 'lp' assert 'len(x) > 0': ${LEN}`],
    [
      "a record seed, which a `while:` reads as the dict the body returns",
      "{b: 1}",
      DICT,
      asWhile("x[0] == 1"),
      "loop node 'lp' while: a dict's keys are text; got int(0..0)",
    ],
  ])("%s: refused", async (_name, seed, returned, keys, message) => {
    expect((await loadError(carried(seed, returned, keys))).message).toBe(message);
  });
});

describe("a loop's field named `output` is a field in its `while:` and `until:`", () => {
  /** A loop over a field `output` of `type`, and `n` unless `alone`: each turn makes it `next`, while `holds`. */
  const flow = (key: string, [type, seed, next, holds]: readonly string[], alone = true) => {
    const also = (text: string) => (alone ? "" : text);
    return `id: p
name: p
nodes:
  lp:
    kind: loop
    ${key}: ${JSON.stringify((key === "while" ? "" : "not ") + `(${holds}${also(" and n < 9")})`)}
    max: 5
    input: {output: !${type} ${seed}${also(", n: !int 0")}}
    nodes:
      p:
        kind: code
        input: {v: "\${input.output}"${also(', n: "${input.n}"')}}
        output: {output: !${type}${also(", n: !int")}}
        code: "return {output: ${next}${also(", n: inputs.n + 1")}}"
    output: \${p.output}
output: \${lp.output}
`;
  };
  const fields = [
    ["str", "a", "inputs.v + 'a'", "len(output) < 3"],
    ["list(int)", "[1]", "[...inputs.v, 1]", "len(output) < 3 and output[0] == 1"],
    ["dict(str;int)", "{a: 1}", "({a: inputs.v.a + 1})", "output['a'] < 3 and len(output) == 1"],
    ["Optional(str)", "null", "(inputs.v ?? '') + 'a'", "output == null or len(output) < 3"],
  ] as const;
  const ends = ["aaa", [1n, 1n, 1n], { a: 3n }, "aaa"];
  const turns = [2n, 2n, 2n, 3n];

  for (const key of ["while", "until"]) {
    test.each(fields.map((field, i) => [field[0], field[3], field, ends[i], turns[i]] as const))(
      `\`${key}:\` on a %s: %s`,
      async (_type, _holds, field, end, n) => {
        for (const alone of [true, false]) {
          const result = await runFlow(await loadFlow(flow(key, field, alone)), {}, { env });
          expect(result.failure).toBeNull();
          expect(result.output).toEqual(alone ? { output: end } : { output: end, n });
        }
      },
    );

    test.each([
      [["int", "1", "inputs.v + 1", "len(output) < 3"], "len() takes str or list, got int"],
      [["list(int)", "[1]", "inputs.v", "output['a'] == 1"], "an index takes int, got Literal(a)"],
    ] as const)(`a mistake on it is a load error in \`${key}:\`: %j`, async (field, problem) => {
      expect((await loadError(flow(key, field))).message).toBe(`loop node 'lp' ${key}: ${problem}`);
    });
  }
});

describe("a value that holds nothing may be of any kind once it holds something", () => {
  const CODE = "{kind: code, code: return 1}";
  const whenOf = (text: string) => `
    kind: case
    cases: [{when: ${JSON.stringify(text)}, then: yes}]
    else: no`;
  /** Flows that give `x` only as null, each with a condition over it, where `x` is read as `reads`. */
  const NULLS: Readonly<Record<string, readonly [reads: string, flow: (text: string) => string]>> = {
    "an assert on a call's input": [
      "v",
      (text) => `defs:
  f: {input: {v: !Optional(str) }, nodes: {p: ${CODE}}, output: "\${p.output}"}
nodes:
  c: {kind: call, call: f, input: {v: null}${asserts(text)}}
output: \${c.output}
`,
    ],
    "an assert on a node's input": [
      "v",
      (text) => `nodes:\n  c: {kind: code, input: {v: null}, code: return 1${asserts(text)}}\noutput: \${c.output}\n`,
    ],
    "a `when:` in an inline body": [
      "input.v",
      (text) => `nodes:
  c:
    kind: call
    input: {v: null}
    nodes:
      route: ${whenOf(text).replaceAll("\n", "\n    ")}
      "yes": ${CODE}
      "no": ${CODE}
    output: \${yes.output | no.output}
output: \${c.output}
`,
    ],
    "a `while:` on a seed the body passes on": [
      "v",
      (text) => `nodes:
  c:
    kind: loop
    while: ${JSON.stringify(`(${text}) and n < 2`)}
    max: 5
    input: {v: null, n: !int 0}
    nodes:
      p: {kind: code, input: {n: "\${input.n}"}, output: !int , code: return inputs.n + 1}
    output: {v: "\${input.v}", n: "\${p.output}"}
output: \${c.output}
`,
    ],
    "a `when:` where the routing proves it null": [
      "input.w.v",
      (text) => `typedefs:
  A: {kind: Literal(a), v: None}
  B: {kind: Literal(b), v: str}
  W: Union(A, B)
input: {w: !W {kind: a, v: null}}
nodes:
  pick: {kind: case, on: "\${input.w.kind}", cases: [{when: a, then: route}], else: other}
  route: ${whenOf(text)}
  "yes": ${CODE}
  "no": ${CODE}
  other: ${CODE}
output: \${yes.output | no.output | other.output}
`,
    ],
    "a `when:` on an input typed None": [
      "input.v",
      (text) => `input: {v: !None null}
nodes:
  route: ${whenOf(text)}
  "yes": ${CODE}
  "no": ${CODE}
output: \${yes.output | no.output}
`,
    ],
    "a flow assert on an input typed None": [
      "v",
      (text) => `input: {v: !None null}\nasserts: [${JSON.stringify(text)}]\nnodes:\n  c: ${CODE}\noutput: \${c.output}\n`,
    ],
    "an assert on a list of nulls": [
      "v[0]",
      (text) => `nodes:\n  c: {kind: code, input: {v: [null]}, code: return 1${asserts(text)}}\noutput: \${c.output}\n`,
    ],
  };
  const reads = [
    "startswith(@, 'x')",
    "len(@) > 0",
    "abs(@) == 1",
    "@[0] == 1",
    "@['k'] == 1",
    "@[1:] == 'a'",
    "1 in @",
    "[r['k'] for r in @] == [1]",
    "[r.d['k'] for r in @ if r.n['k'] == 1] == [1]",
    "[r.value['k'] for r in items(@)] == [1]",
    "[s['k'] for r in @ for s in r.d] == [1]",
    "[r['k'] for r in (@ :- [])] == [1]",
    "len(@ if @ != null else 5) > 0",
  ];

  /** The reads a value at `path` takes: a key needs a named one. */
  const named = (path: string) => (path.endsWith("]") ? reads.filter((read) => read !== "@['k'] == 1") : reads);

  for (const [name, [path, flow]] of Object.entries(NULLS)) {
    const text = (condition: string) => `id: p\nname: p\n${flow(condition.replaceAll("@", path))}`;
    test.each(named(path).flatMap((read) => [`@ == null or ${read}`, `not (@ != null and ${read})`]))(
      `${name}: %s`,
      async (condition) => {
        const result = await runFlow(await loadFlow(text(condition)), {}, { env });
        expect(result.failure).toBeNull();
      },
    );

    test(`${name}: a literal null is still refused`, async () => {
      expect((await loadError(text("len(null) == 0"))).message).toContain("len() ");
    });
  }

  test.each([
    ["[null]", "all([y == null or (len(y) > 0 and y['k'] == 1) for y in v])"],
    ["[[null]]", "all([y == null or (len(y) > 0 and y['k'] == 1) for x in v for y in x])"],
    ["{r: {k: null}}", "len(v.r.k if v.r.k != null else 'none') > 0"],
    ["{r: {k: null}}", "v.r.k == null or v.r.k['k'] == 1"],
    ["[{k: null}]", "all([y.k == null or (len(y.k) > 0 and y.k['k'] == 1) for y in v])"],
  ])("a null inside `%s`: %s", async (value, condition) => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = flow(condition).replace("v: null", `v: ${value}`);
    expect((await runFlow(await loadFlow(`id: p\nname: p\n${text}`), {}, { env })).failure).toBeNull();
  });

  /** An empty list or record an author leaves untyped, at each site that takes one, with its path in the input. */
  const EMPTY: readonly (readonly [site: string, value: string, path: string, guards: readonly string[]])[] = [
    ["an assert on a call's input", "[]", "v", ["len(v) == 0 or #", "not (v and #)"]],
    ["an assert on a node's input", "[]", "v", ["len(v) == 0 or #", "not (v and #)"]],
    ["an assert on a node's input", "[[]]", "v[0]", ["len(v[0]) == 0 or #", "not (v[0] and #)"]],
    ["an assert on a node's input", "{a: []}", "v.a", ["len(v.a) == 0 or #", "not (v.a and #)"]],
    ["an assert on a call's input", "{}", "v", ["keys(v) == [] or #", "not ('k' in v) or #"]],
    ["an assert on a node's input", "{}", "v", ["keys(v) == [] or #", "not ('k' in v) or #"]],
    ["an assert on a node's input", "{a: {}}", "v.a", ["keys(v.a) == [] or #", "not ('k' in v.a) or #"]],
    ["a `when:` in an inline body", "{}", "input.v", ["keys(input.v) == [] or #", "not ('k' in input.v) or #"]],
    ["a `while:` on a seed the body passes on", "{}", "v", ["keys(v) == [] or #", "not ('k' in v) or #"]],
  ];
  for (const [site, value, path, guards] of EMPTY) {
    const [, flow] = NULLS[site]!;
    const text = (condition: string) => {
      const typed = flow(condition.replaceAll("@", path)).replace("!Optional(str)", "!Optional(Any)");
      return `id: p\nname: p\n${typed.replace("v: null", `v: ${value}`)}`;
    };
    const overList = ["[r['k'] for r in @] == []", "[r.d['k'] for r in @ if r['b'] == 1] == []"];
    const overRecord = ["[r.value['k'] for r in items(@)] == []", "[r['k'] for r in values(@)] == []"];
    const taken = [...named(path), "[r['k'] for r in values(@)] == [1]"];
    const unguarded = value.includes("[") ? overList : overRecord;
    test.each([...unguarded, ...taken.flatMap((read) => guards.map((guard) => guard.replace("#", read)))])(
      `${site} given \`${value}\`: %s`,
      async (condition) => {
        const result = await runFlow(await loadFlow(text(condition)), {}, { env });
        expect(result.failure).toBeNull();
      },
    );
  }

  test.each([
    ["!list(Any) []", "[r['k'] for r in v] == []", "an index takes int, got Literal(k)"],
    ["!list(int) []", "len(v) == 0 or [r[0] for r in v] == [1]", "indexing takes a list or text, got int"],
    ["[1]", "v == null or [r['k'] for r in v] == [1]", "indexing takes a list or text, got int"],
    ["[1]", "v == null or upper(v) == 'A'", "upper() takes str, got list(int)"],
    ["[1]", "v == null or v['k'] == 1", "an index takes int, got Literal(k)"],
    ["[null]", "v == null or v['k'] == 1", "an index takes int, got Literal(k)"],
    ["[null]", "v[0] == null or v[0]['k'] == 1", "an index takes int, got Literal(k)"],
    ["{r: {k: null}}", "v == null or v.r['k'] == null", "indexing takes a list or text"],
    ["{n: 1}", "v == null or len(v) > 0", 'len() takes str or list, got {"n":int}'],
    ["[[1]]", "v == null or [s['k'] for r in v for s in r] == [1]", "indexing takes a list or text, got int"],
  ])("a value with a type or a part is still checked: %j", async (value, condition, problem) => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = `id: p\nname: p\n${flow(condition).replace("v: null", `v: ${value}`)}`;
    expect((await loadError(text)).message).toContain(problem);
  });

  test.each([
    ["[r.key['k'] for r in items(v)] == [1]", "an index takes int, got Literal(k)"],
    ["[r['k'] for v2 in v for r in w] == [1]", "an index takes int, got Literal(k)"],
  ])("beside a null, a variable with a type of its own is still checked: %s", async (condition, problem) => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = flow(condition).replace("v: null", "v: null, w: !list(Any) [1]");
    expect((await loadError(`id: p\nname: p\n${text}`)).message).toEndWith(problem);
  });

  test.each([
    ["len(input.v)", "len() takes str or list, got null"],
    ["input.v['k']", "an index takes int, got Literal(k)"],
    ["K(input.v)", "K(...): the value is None, which can never be a K"],
  ])("a binding reads one by its type: %s", async (read, problem) => {
    const binding = (text: string) => `id: p
name: p
typedefs: {K: {k: int}}
input: {v: !None null}
nodes:
  c: {kind: code, input: {v: ${JSON.stringify(`\${${text}}`)}}, code: return 1}
output: \${c.output}
`;
    for (const text of [read, `${read} if input.v != null else 0`]) {
      expect((await loadError(binding(text))).message).toContain(problem);
    }
  });

  test.each(["len(@) > 0", "@ == null or len(@) > 0", "@ == null or @[0] == 1"])(
    "an Optional(int) that is null is still no text or list: %s",
    async (condition) => {
      for (const site of ["a `when:` on an input typed None", "a flow assert on an input typed None"]) {
        const [path, flow] = NULLS[site]!;
        const text = flow(condition.replaceAll("@", path)).replace("!None", "!Optional(int)");
        expect((await loadError(`id: p\nname: p\n${text}`)).message).toEndWith(", got Optional(int)");
      }
    },
  );
});

describe("a value the routing narrows", () => {
  /** A flow that runs node `c` (flow-style YAML) when `isinstance(input.<name>, <type>)`. */
  const routed = (name: string, type: string, c: string) => `${HEAD}nodes:
  first:
    kind: case
    cases:
      - when: isinstance(input.${name}, ${type})
        then: c
    else: e
  c: ${c}
  d: {kind: code, code: return 1}
  e: {kind: code, code: return 0}
  f: {kind: code, code: return 0}
output: \${${c.includes("kind: case") ? "d" : "c"}.output | e.output | f.output}
`;
  const nested = (text: string) => `{kind: case, cases: [{when: ${JSON.stringify(text)}, then: d}], else: f}`;
  const code = (input: string, text: string) =>
    `{kind: code, input: {v: "\${${input}}"}, code: return 1, asserts: [${JSON.stringify(text)}]}`;

  test("is checked by its narrowed type", async () => {
    expect((await loadError(routed("any", "int", nested("len(input.any) > 0")))).message).toBe(
      "case node 'c' cases[0].when: len() takes str or list, got int",
    );
    expect((await loadError(routed("any", "int", code("input.any", "len(v) > 0")))).message).toBe(
      "node 'c' assert 'len(v) > 0': len() takes str or list, got int",
    );
  });

  test("is no dict unless it is declared one", async () => {
    const only = (text: string) =>
      `${text} is only narrowed to dict(str,int), and only a value declared a dict takes a key or len as one; ` +
      `type ${text} as dict(str,int) where it is bound (\`!dict(str;int)\`)`;
    const text = (c: string) => routed("any", "M", c).replace("typedefs:\n", 'typedefs:\n  M: "dict(str, int)"\n');
    expect((await loadError(text(nested("input.any['a'] > 1")))).message).toBe(
      `case node 'c' cases[0].when: ${only("input.any")}`,
    );
    expect((await loadError(text(code("input.any", "len(v) > 0")))).message).toBe(
      `node 'c' assert 'len(v) > 0': ${only("v")}`,
    );
  });

  test("keeps the dict a union member declares", async () => {
    await runs(routed("w", "A", nested("input.w.m['a'] > 1")));
    // On a branch that no value takes, the routing says nothing of it.
    const never = routed("w", "M", nested("input.w?.m['a'] > 1"));
    await runs(never.replace("typedefs:\n", 'typedefs:\n  M: "dict(str, int)"\n'));
  });
});

describe("a union's field that one member declares a dict and another leaves untyped may be a list", () => {
  const flow = (condition: string, value: string) =>
    when
      .flow(condition)
      .replace("B: {kind: Literal(b), s: str}", "B: {kind: Literal(b), m: Any}")
      .replace("{kind: a, m: {a: 2}}", value);
  const list = "{kind: b, m: [2, 3]}";

  test.each([
    ["input.w.m[0] == 2", list],
    ["input.w.m[0:1] == [2]", list],
    ["len(input.w.m) == 2", list],
    ["2 in input.w.m", list],
    ["input.w.m['a'] == 2", "{kind: a, m: {a: 2}}"],
    ["len(input.w.m) == 1", "{kind: a, m: {a: 2}}"],
  ])("%s holds for %s", async (condition, value) => {
    expect(await runs(flow(condition, value))).toBe(1n);
  });

  test("but no read takes a key of another kind", async () => {
    expect((await loadError(flow("input.w.m[[1]] == 2", list))).message).toBe(
      "case node 'route' cases[0].when: an index takes int, got list(int)",
    );
    expect((await loadError(flow("input.w.m['a':] == []", list))).message).toBe(
      "case node 'route' cases[0].when: slice bounds take int, got Literal(a)",
    );
  });
});

test("a `when:` in a def is checked too", async () => {
  const child = when.flow("len(input.n) > 0").replace(HEAD, "");
  const text = `id: p
name: p
defs:
  child:
    input: {n: !int }
${child.replace(/^(?=.)/gm, "    ")}nodes:
  c: {kind: call, call: child, input: {n: 1}}
output: \${c.output}
`;
  expect((await loadError(text)).message).toContain("cases[0].when: len() takes str or list, got int");
});
