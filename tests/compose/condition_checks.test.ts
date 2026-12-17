/**
 * A condition gets the expression checks of a binding at load: its builtin arguments, its
 * subscripts, and the field reads after a subscript or a call. The sites are a CASE `when:`, a LOOP
 * `while:` or `until:`, a node assert and a flow assert. A subscript, or an argument that also takes
 * a null or a `[]`, is checked only on a value whose type the flow writes and that is surely there.
 * So a condition that can hold still loads, and the run reports what load leaves out.
 */

import { afterAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { SkipModel } from "../../src/compose/validate/skips.ts";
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
  os: "!list(Optional(R))",
  rs: "!dict(str;R)",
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
  Two: {a: int}
input:
  n: !int 3
  xs: !list(int) [1, 2]
  rec: !R {a: 1, d: {a: 2}}
  m: !dict(str;int) {a: 2}
  ms: !list(dict(str;int)) [{a: 2}]
  os: !list(Optional(R)) [{a: 1, d: {a: 2}}, null]
  rs: !dict(str;R) {a: {a: 1, d: {a: 2}}}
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
  /** What an error spells it with, when that isn't `reads`. */
  readonly named?: string;
  /** Whether a read takes no field, as a flow assert's short name doesn't. */
  readonly whole?: boolean;
  /** Whether it names no type, as a call's or a loop's assert doesn't. */
  readonly typeless?: boolean;
  /** Whether load infers the types of what it reads, as a call's output's, rather than the flow writing them. */
  readonly inferred?: boolean;
}

/** Whether `site` takes `condition`. */
const takes = (site: Site, condition: string) =>
  !(site.whole && /@\w+\??\./.test(condition)) && !(site.typeless && /Two\(|isinstance/.test(condition));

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
  "a call assert on an input": { ...nodeAssert(spawner("kind: call"), ""), typeless: true },
  "a call assert on the output": { ...nodeAssert(spawner("kind: call"), "output."), typeless: true, inferred: true },
  "a loop assert on a carried field": { ...nodeAssert(spawner("kind: loop, times: 1"), ""), typeless: true },
  "a loop assert on the output": {
    ...nodeAssert(spawner("kind: loop, times: 1"), "output."),
    typeless: true,
    inferred: true,
  },
  "a flow assert on an input": flowAssert("input."),
  "a flow assert on an input by its short name": { ...flowAssert("", true), named: "input." },
  "a flow assert on a node's output": flowAssert("c.output."),
};

/** `condition` with each `@name` read as `site` reads input `name`. */
const at = (site: Site, condition: string) => condition.replaceAll("@", site.reads);
/** What an error adds where a text key is read on a value of unknown kind. */
const DECLARE = "; to read a dict's key, declare the value as a dict, such as `!dict(str;int)`";

const loadError = async (text: string) => await loadErrorAsync(loadFlow(text));
const runs = async (text: string) => {
  const result = await runFlow(await loadFlow(text), {}, { env });
  expect(result.failure).toBeNull();
  return result.output;
};
/** Expect `text` to load, and its run to fail with `problem`. */
const runReports = async (text: string, problem: string) => {
  const result = await runFlow(await loadFlow(text), {}, { env });
  expect(result.failure?.message).toContain(problem);
};

describe.each(Object.entries(SITES))("in %s", (_name, site) => {
  /** Mistakes on a value that has a type the flow writes and is surely there. */
  const written: [condition: string, problem: string][] = [
    ["len(@n) > 0", "len() takes str or list, got int"],
    ["len(@rec) > 0", 'len() takes str or list, got {"a":int,"d":dict(str,int)}'],
    ["join(@n, ', ') == 'x'", "join() takes a list, got int"],
    ["strip('a', @n) == 'a'", "strip() takes str for chars, got int"],
    ["@n[0] == 1", "indexing takes a list or text, got int"],
    ["@n[1:] == 1", "slicing takes a list or text, got int"],
    [
      "@rec[0] == 1",
      'indexing takes a list or text, got {"a":int,"d":dict(str,int)}; read a record\'s field with a dot, as in `r.name`',
    ],
    ["@rec.a[0] == 1", "indexing takes a list or text, got int"],
    ["@xs['a'] == 1", "an index takes int, got Literal(a)"],
    ["@xs['a':] == []", "slice bounds take int, got Literal(a)"],
    ["@any['a'] == 1", `an index takes int, got Literal(a)${DECLARE}`],
    ["@m[0] == 1", "a dict's keys are text; got int(0..0)"],
    ["@m[@n] == 1", "a dict's keys are text; got int"],
    ["@m[1:] == 1", "slicing takes a list or text, got dict(str,int)"],
    ["any([len(x) > 0 for x in @xs])", "len() takes str or list, got int"],
    ["any([x['a'] > 0 for x in @xs])", "indexing takes a list or text, got int"],
    ["any([d[1] > 0 for d in @ms])", "a dict's keys are text; got int(1..1)"],
  ];
  /** Mistakes that a null and a `[]` make too, so load finds them on a value of any known type. */
  const known: [condition: string, problem: string][] = [
    ["upper(@n) == 'x'", "upper() takes str, got int"],
    ["upper(@xs[0]) == 'x'", "upper() takes str, got int"],
    ["1 in @m", "a dict's keys are text; got int(1..1)"],
    ["upper(@os[0]?.a) == 'x'", "upper() takes str, got Optional(int)"],
    ["values(@m).f == 1", "reference ${values(...).f} reads field 'f' on type list(int), which has no fields"],
    ["@xs[0].f == 1", "reference ${@xs[...].f} reads field 'f' on type int, which has no fields"],
    ["@xs == [] or @xs[0].f.g == 1", "reference ${@xs[...].f.g} reads field 'f' on type int, which has no fields"],
    ["items(@m)[0].f == 1", "reference ${(...)[...].f} reads unknown field 'f' on record"],
    ["(@rec if @n > 1 else @rec).f == 1", "reference ${(...).f} reads unknown field 'f' on record"],
    ["upper(Two(a=1)) == 'x'", 'upper() takes str, got {"a":int}'],
    ["(Two(a=1) if @n > 1 else Two(a=2)).f == 1", "reference ${(...).f} reads unknown field 'f' on record"],
  ];
  const refusedHere = [...(site.inferred ? [] : written), ...known].filter(([condition]) => takes(site, condition));
  test.each(refusedHere)("%s is a load error, as in a binding", async (condition, problem) => {
    const written = at(site, condition);
    const text = site.flow(written);

    const error = await loadError(text);

    expect(error.message).toBe(`${site.where(written)}: ${problem.replaceAll("@", site.named ?? site.reads)}`);
    const line = error.diagnostic.frames[0]!.range.startLine;
    expect(text.split("\n")[line - 1]).toContain(JSON.stringify(written));
    const binding = `${HEAD}nodes:\n  c: {kind: code, input: {v: ${JSON.stringify(`\${${at(when, condition)}}`)}}, code: return 1}\noutput: \${c.output}\n`;
    expect((await loadError(binding)).message).toContain(`node 'c' input 'v' from: ${at(when, problem)}`);
  });

  // Load infers the type of each of these parts, and may miss that the value isn't there.
  const left: [condition: string, reported: string][] = [
    ["@os[0]['a'] == 1", "indexing takes a list or text, got record"],
    ["@xs[1:]['a'] == 1", "an index takes int, got str"],
    ["(@xs :- [1])['a'] == 1", "an index takes int, got str"],
    ["(@xs if @n > 1 else [])['a'] == 1", "an index takes int, got str"],
    ["any([x['a'] > 0 for x in @xs[1:]])", "indexing takes a list or text, got int"],
    ["len(@xs[0]) > 0", "len() takes str or list, got int"],
    ["strip('a', @xs[0]) == 'a'", "strip() takes str for chars, got int"],
    ["@m[@xs[0]] == 1", "a dict's keys are text; got int"],
    ["len(null) > 0", "len() got null; give a default"],
  ];
  test.each(left.filter(([condition]) => takes(site, condition)))(
    "%s loads, and the run reports it",
    async (condition, reported) => {
      await runReports(site.flow(at(site, condition)), reported);
    },
  );
  if (site.inferred) {
    test("a mistake on a value itself loads, and the run reports it", async () => {
      await runReports(site.flow(at(site, "@xs['a'] == 1")), "an index takes int, got str");
      await runReports(site.flow(at(site, "len(@n) > 0")), "len() takes str or list, got int");
    });
  }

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
    "Two(@any).a == 2",
    "Two(a=@n).a == 3",
    "@os[0]?.a == 1",
  ];
  test.each(loaded.filter((condition) => takes(site, condition)))(
    "%s loads and holds, as in a binding",
    async (condition) => {
      await runs(site.flow(at(site, condition)));
      const read = JSON.stringify(`\${${at(when, condition)}}`);
      const binding = `nodes:\n  c: {kind: code, input: {v: ${read}}, code: return inputs.v}\noutput: \${c.output}\n`;
      expect(await runs(HEAD + binding)).toBe(true);
    },
  );

  // A binding says first that the value may be null.
  const optional = [
    ["@os[0].f == 1", "reference ${@os[...].f} reads unknown field 'f' on record"],
    ["@os[0] == null or @os[0].a.f == 1", "reference ${@os[...].a.f} reads field 'f' on type int, which has no fields"],
    ["@os[0].f?.g == 1", "reference ${@os[...].f?.g} reads unknown field 'f' on record"],
    ["@ms[0].a.f == 1", "reference ${@ms[...].a.f} reads field 'f' on type int, which has no fields"],
  ] as const;
  test.each(optional)("%s is a load error: no value has the field", async (condition, problem) => {
    const written = at(site, condition);
    const message = `${site.where(written)}: ${problem.replaceAll("@", site.named ?? site.reads)}`;
    expect((await loadError(site.flow(written))).message).toBe(message);
  });

  // A check that rules a null out takes many forms, so load follows none after a subscript.
  const guarded = [
    "@os[0].a == 1",
    "@os[0] != null and @os[0].a == 1",
    "null == @os[1] or @os[1].a == 1",
    "not @os[1] or @os[1].a == 1",
    "isinstance(@os[0], R) and @os[0].d.a == 2",
    "null in @os or @os[1].a == 1",
    "(@os[1].a if @os[1] != null else 5) == 5",
    "(@os[1] if @n > 5 else @os[0]).a == 1",
    "'a' in @rs and @rs['a'].a == 1",
    "'b' not in @rs or @rs['b'].a == 1",
    "'b' not in keys(@rs) or @rs['b'].a == 1",
    "(@rs['b']?.a :- 0) == 0 or @rs['b'].a == 1",
    "@rs['a']?.a == 1 and @rs['a'].d.a == 2",
    "@rs.a != null and @rs['a'].a == 1",
    "[@rs[key].a for key in keys(@rs)] == [1]",
    "[@rs[key].a for key in ['a', 'b'] if key in @rs] == [1]",
    "(@rs['b'] :- @rs['a']).a == 1",
    "(@os[1]?.d.a :- 5) == 5",
    // `?.` reads null where a record lacks the field.
    "@os[0]?.f == null",
    "(@rs['a']?.f :- 5) == 5",
    "@os[0]?.f != null or @os[0].a == 1",
    "[@w][0]?.f == null",
    // So it does past a list's end.
    "@xs[5]?.f == null",
    "@ms[0].b?.f.g == null",
    // The run checks a constructor's arguments.
    "@n == 3 or Two(@n).a > 1",
    "@n == 3 or Two(a=@xs).a > 1",
  ];
  test.each(guarded.filter((condition) => takes(site, condition)))("%s loads and holds", async (condition) => {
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
  });

  test("a record given to a def's dict input is one to the output's assert alone", async () => {
    const site = nodeAssert((text) => `  c: {kind: call, call: dicts, input: {m: "\${input.rec}"}${text}}\n`, "");
    const flow = (text: string) =>
      site
        .flow(text)
        .replace('d: "dict(str, int)"}\n  Two', "b: int}\n  Two")
        .replace("rec: !R {a: 1, d: {a: 2}}", "rec: !R {a: 1, b: 2}")
        .replace(/ {2}(os|rs): .*\n/g, "")
        .replace(/\ndefs:[^]*nodes:\n {2}c/, `\ndefs:
  dicts: {input: {m: !dict(str;int) }, nodes: {p: {kind: code, code: return 3}}, output: "\${p.output}"}
nodes:
  c`);
    expect(await runs(flow("m['a'] == 1 and output == 3"))).toBe(3n);
    await runReports(flow("m['a'] == 1"), "indexing takes a list or text, got record");
  });
});

describe("a field that may be null", () => {
  const optional = (text: string) =>
    text.replace('R: {a: int,', 'R: {a: "Optional(int)",').replace("rec: !R {a: 1,", "rec: !R {").replace('kind: Literal(a),', 'kind: Literal(a), q: "Optional(int)",');

  const guarded = (text: string) => optional(when.flow(`input.w.kind == 'a' and ${text}`));

  test("is checked where a null is a mistake too", async () => {
    expect((await loadError(guarded("upper(input.rec.a) == 'A'"))).message).toBe(
      "case node 'route' cases[0].when: upper() takes str, got Optional(int)",
    );
  });

  test.each([
    ["of a record", "input.rec.a"],
    ["that only one union member declares", "input.w.q"],
  ])("%s is left to the run elsewhere", async (_name, field) => {
    await runReports(guarded(`len(${field}) > 0`), "len() got null");
    await runs(guarded(`len(${field} :- 'ab') == 2`));
    await runs(guarded(`(${field}['k'] :- 2) == 2`));
  });
});

describe("a read after a subscript of a value that may be null is left to the run", () => {
  const code = "{kind: code, code: return 1}";
  const flow = (nodes: string) => `${HEAD}nodes:\n${nodes}\n`;
  const read = "input.rs['a'].a == 1";
  const when = (condition: string, then = "yes", other = "no") =>
    `{kind: case, cases: [{when: ${JSON.stringify(condition)}, then: ${then}}], else: ${other}}`;
  const leaves = `  "yes": ${code}\n  "no": ${code}`;
  const output = "output: ${yes.output | no.output}";

  test.each([
    [
      "an earlier `when:`",
      `  c:
    kind: case
    cases: [{when: "'a' not in input.rs", then: no}, {when: "${read}", then: yes}]
    else: no
${leaves}
${output}`,
    ],
    [
      "the routing",
      `  r: ${when("input.rs['a'] != null", "c", "e")}
  c: ${when(read)}
  e: ${code}
${leaves}
output: \${yes.output | no.output | e.output}`,
    ],
    [
      "an earlier assert",
      `  c:
    kind: code
    input: {rs: "\${input.rs}"}
    code: return 1
    asserts: ["rs['a'] != null", "rs['a'].a == 1"]
output: \${c.output}`,
    ],
  ])("%s may guard it", async (_name, nodes) => {
    await runs(flow(nodes));
  });

  test("the run reports one that is null", async () => {
    const loaded = await loadFlow(flow(`  c: ${when("input.os[1].a == 1")}\n${leaves}\n${output}`));
    const result = await runFlow(loaded, {}, { env });
    expect(result.failure!.message).toContain("null");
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
    ["a null seed, and a body of one type", "null", INT, asWhile("x == null or x == 4 or len(x) > 0")],
    ["a dict seed, and a body that returns a list it doesn't type", '"${input.m}"', "code: 'return [1n]'", assert("output.x == null or x[0] == 1")],
  ])("%s", async (_name, seed, returned, keys) => {
    const result = await runFlow(await loadFlow(carried(seed, returned, keys)), {}, { env });
    expect(result.failure?.code).not.toBe("condition.evaluate");
  });

  const UPPER = "upper() takes str, got int";
  const LEN = "len() takes str or list, got int";
  test.each([
    ["a `while:`", "3", asWhile("upper(x) == 'A'"), `loop node 'lp' while: ${UPPER}`],
    ["an `until:`", "3", until("upper(x) == 'A'"), `loop node 'lp' until: ${UPPER}`],
    ["an assert", "3", assert("upper(x) == 'A'"), `node 'lp' assert "upper(x) == 'A'": ${UPPER}`],
    ["a `while:`", "!int 3", asWhile("len(x) > 0"), `loop node 'lp' while: ${LEN}`],
    ["an `until:`", "!int 3", until("len(x) > 0"), `loop node 'lp' until: ${LEN}`],
    ["an assert", "!int 3", assert("len(x) > 0"), `node 'lp' assert 'len(x) > 0': ${LEN}`],
  ])("a seed and a body of one type: refused in %s", async (_name, seed, keys, message) => {
    expect((await loadError(carried(seed, INT, keys))).message).toBe(message);
  });

  test.each([
    ["a field", '"${u.output}"', INT, "x == 4 or (x).a == 2"],
    ["an item", '"${l.output}"', DICT, "'a' in x or x[0] == 1"],
    ["an argument", '"${l.output}"', INT, "x == 4 or sorted(x) == [1]"],
  ])("a seed of unknown type isn't taken for what the body returns: %s", async (_name, seed, returned, text) => {
    expect(await runs(carried(seed, returned, asWhile(text)))).not.toBeNull();
  });

  test("a record that the seed makes and the body returns: refused", async () => {
    const R = "output: !Two , code: 'return {a: 4n}'";
    const error = await loadError(carried('"${Two(a=1)}"', R, asWhile("upper(x) == 'A'")));
    expect(error.message).toBe(`loop node 'lp' while: upper() takes str, got {"a":int}`);
  });

  test("a seed and a body of two types: left to the run", async () => {
    await runReports(carried("ab", INT, until("upper(x) == 'AB'")), "upper() takes str, got int");
  });
});

test("an agent's output has the type the flow writes", async () => {
  const text = `id: p
name: p
llm_config: {provider: anthropic, model: m}
nodes:
  a: {kind: agent, prompt: hi, output: !str , asserts: ["output['k'] == 1"]}
  q: {kind: case, cases: [{when: "a.output['k'] == 1", then: g}], else: h}
  g: {kind: code, code: return 1}
  h: {kind: code, code: return 0}
output: \${g.output | h.output}
`;
  expect((await loadError(text)).message).toBe(`node 'a' assert "output['k'] == 1": an index takes int, got Literal(k)`);
  const alone = text.replace(`, asserts: ["output['k'] == 1"]`, "");
  expect((await loadError(alone)).message).toBe("case node 'q' cases[0].when: an index takes int, got Literal(k)");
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
    "@[0].k == 1",
    "@[0]?.k.j == 1",
  ];

  for (const [name, [path, flow]] of Object.entries(NULLS)) {
    const text = (condition: string) => `id: p\nname: p\n${flow(condition.replaceAll("@", path))}`;
    test.each(reads.flatMap((read) => [`@ == null or ${read}`, `not (@ != null and ${read})`]))(
      `${name}: %s`,
      async (condition) => {
        const result = await runFlow(await loadFlow(text(condition)), {}, { env });
        expect(result.failure).toBeNull();
      },
    );

    test(`${name}: a literal null is still refused`, async () => {
      expect((await loadError(text("upper(null) == ''"))).message).toContain("upper() ");
    });
  }

  test.each([
    ["1", "null[0] == null and null['k'] == null and null[1:] == null"],
    ["[null]", "all([y == null or (len(y) > 0 and y['k'] == 1) for y in v])"],
    ["[[null]]", "all([y == null or (len(y) > 0 and y['k'] == 1) for x in v for y in x])"],
    ["{r: {k: null}}", "len(v.r.k if v.r.k != null else 'none') > 0"],
    ["{r: {k: null}}", "v.r.k == null or v.r.k['k'] == 1"],
    ["[{k: null}]", "all([y.k == null or (len(y.k) > 0 and y.k['k'] == 1) for y in v])"],
    ["[{k: null}]", "all([y.k == null or len(y.k if y.k != null else 5) > 0 for y in v])"],
  ])("a null inside `%s`: %s", async (value, condition) => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = flow(condition).replace("v: null", `v: ${value}`);
    expect((await runFlow(await loadFlow(`id: p\nname: p\n${text}`), {}, { env })).failure).toBeNull();
  });

  test("a field of a constructor's result that is always null", async () => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = `typedefs: {N: {n: None}}\n${flow("N(n=v).n == null or len(N(n=null).n) > 0")}`;
    expect((await runFlow(await loadFlow(`id: p\nname: p\n${text}`), {}, { env })).failure).toBeNull();
  });

  test("a field load knows only as null, read after a subscript", async () => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = (condition: string) => `id: p\nname: p\n${flow(condition).replace("v: null", "v: [{s: null, n: 1}]")}`;
    const result = await runFlow(await loadFlow(text("v[0].s == null or v[0].s.z.y == 1")), {}, { env });
    expect(result.failure).toBeNull();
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
    // A list keeps its kind, and takes no key.
    const taken = [...reads.filter((read) => !path.endsWith("]") || read !== "@['k'] == 1"), "[r['k'] for r in values(@)] == [1]"];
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
    ["!list(Any) []", "[r['k'] for r in v] == []", `an index takes int, got Literal(k)${DECLARE}`],
    ["!list(int) []", "len(v) == 0 or [r[0] for r in v] == [1]", "indexing takes a list or text, got int"],
    ["!list(int) [1]", "v == null or v['k'] == 1", "an index takes int, got Literal(k)"],
    ["[1]", "v == null or upper(v) == 'A'", "upper() takes str, got list(int)"],
    ["{n: 1}", "v == null or upper(v) == 'A'", 'upper() takes str, got {"n":int}'],
  ])("a value with a type or a part is still checked: %j", async (value, condition, problem) => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = `id: p\nname: p\n${flow(condition).replace("v: null", `v: ${value}`)}`;
    expect((await loadError(text)).message).toContain(problem);
  });

  test("beside a null, a variable with a type of its own is still checked", async () => {
    const [, flow] = NULLS["an assert on a node's input"]!;
    const text = flow("[r['k'] for v2 in v for r in w] == [1]").replace("v: null", "v: null, w: !list(Any) [1]");
    expect((await loadError(`id: p\nname: p\n${text}`)).message).toEndWith(`an index takes int, got Literal(k)${DECLARE}`);
  });

  test.each([
    ["len(input.v)", "len() takes str or list, got null"],
    ["input.v['k']", "an index takes int, got Literal(k)"],
    ["[r['k'] for r in input.v]", "an index takes int, got Literal(k)"],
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

  test.each(["upper(@) == 'A'", "@ == null or upper(@) == 'A'"])(
    "an Optional(int) that is null is still no text: %s",
    async (condition) => {
      for (const site of ["a `when:` on an input typed None", "a flow assert on an input typed None"]) {
        const [path, flow] = NULLS[site]!;
        const text = flow(condition.replaceAll("@", path)).replace("!None", "!Optional(int)");
        expect((await loadError(`id: p\nname: p\n${text}`)).message).toEndWith(", got Optional(int)");
      }
    },
  );
});

describe("a part that works only on a null loads where the value may be one", () => {
  const CODE = "{kind: code, code: return 1}";
  const HEADER = `id: p
name: p
llm_config: {provider: anthropic, model: claude-test}
typedefs:
  R: {a: int, d: "dict(str, int)"}
`;
  /** For a value of each type, conditions that hold on a null alone, and one that fails on it too. */
  const PARTS: Readonly<Record<string, readonly [onNull: readonly string[], fails: string, problem: string]>> = {
    int: [
      [
        "@[0] == null",
        "@['k'] == null",
        "@[1:] == null",
        "(@)?.f == null",
        "(@)?.f['k'] == null",
        "strip(' a ', @) == 'a'",
        // A null gives way to the `[]`.
        "sum(@ :- []) == 0",
        "(@ :- [])[1:] == []",
        "((@ :- [])[0] :- 2) == 2",
        "((@ :- [])[0]['k'] :- 2) == 2",
        "len(@ if @ != null else []) == 0",
      ],
      "upper(@) == 'A'",
      "upper() takes str, got",
    ],
    R: [["@[0] == null", "@['a'] == null", "(@)?.f.g == null", "@?.a[0] == null", "@?.d[0] == null"], "(@).f == 1", "reads unknown field 'f' on record"],
    "list(int)": [
      [
        "@['k'] == null",
        "@['k']?.f == null",
        "@[0][1] == null",
        "@[0]?.f == null",
        // A slice of null is null.
        "@[1:]['k'] == null",
        "@[0:1][0][1] == null",
        "strip(' a ', @[1:]) == 'a'",
      ],
      "@[0].f == 1",
      "reads field 'f' on type int, which has no fields",
    ],
    str: [["@['k'] == null", "(@)?.f == null", "round(1.5, @) == 2"], "abs(@) == 1", "abs() takes a number, got"],
  };
  /** A value of each type. */
  const VALUES: Readonly<Record<string, string>> = { int: "1", R: "{a: 1, d: {}}", "list(int)": "[1]", str: "'a'" };

  /** Expect `flow`, over a condition on `@`, to run for each of `type`'s, and to be refused for a mistake. */
  const check = async (type: string, flow: (condition: string) => string) => {
    const [onNull, fails, problem] = PARTS[type]!;
    for (const condition of onNull) {
      const result = await runFlow(await loadFlow(flow(condition)), {}, { env });
      expect([condition, result.failure]).toEqual([condition, null]);
    }
    expect((await loadError(flow(`@ == null or ${fails}`))).message).toContain(problem);
  };

  test.each(Object.keys(PARTS))("an optional input of type %s", async (type) => {
    const input = `input: {v: !Optional(${type}) null}`;
    await check(
      type,
      (text) => `${HEADER}${input}
asserts: [${JSON.stringify(text.replaceAll("@", "input.v"))}]
nodes:
  c: {kind: code, input: {v: "\${input.v}"}, code: return 1, asserts: [${JSON.stringify(text.replaceAll("@", "v"))}]}
  route: {kind: case, cases: [{when: ${JSON.stringify(text.replaceAll("@", "input.v"))}, then: yes}], else: no}
  "yes": ${CODE}
  "no": {kind: code, code: "throw new Error('no')"}
output: \${yes.output | no.output}
`,
    );
  });

  const skipped = (type: string): readonly (readonly [kind: string, node: string])[] => {
    const code = `{kind: code, code: ${JSON.stringify(`return ${VALUES[type]}`)}, output: !${type} }`;
    return [
      ["a `code` node", code],
      ["a `call`", `{kind: call, nodes: {m: ${code}}, output: "\${m.output}"}`],
    ];
  };
  const WHOLE: readonly (readonly [kind: string, type: string, node: string])[] = [
    ...Object.keys(PARTS).flatMap((type) => skipped(type).map(([kind, node]) => [kind, type, node] as const)),
    ["a `map`", "list(int)", `{kind: map, over: [1], nodes: {m: {kind: code, code: return 1, output: !int }}, output: "\${m.output}"}`],
    ["a `loop`", "R", `{kind: loop, times: 1, input: {a: 1, d: !dict(str;int) {}}, nodes: {m: {kind: code, code: return 1, output: !int }}, output: {a: "\${m.output}", d: "\${input.d}"}}`],
  ];
  test.each(WHOLE)("the output of %s, of type %s, that a `case` may skip", async (_kind, type, node) => {
    /** Flows whose `x` is skipped; a node that only reads `x` would be skipped with it. */
    const flow = (asserts: string, nodes: string) => `${HEADER}input: {go: !bool false}
${asserts}nodes:
  pick: {kind: case, cases: [{when: input.go, then: x}], else: e}
  x: ${node}
  e: ${CODE}
${nodes}
`;
    await check(type, (text) => {
      const condition = JSON.stringify(text.replaceAll("@", "x.output"));
      return flow(`asserts: [${condition}]\n`, "output: ${e.output :- 1}");
    });
    await check(type, (text) => {
      const c = `{kind: code, input: {v: "\${x.output :- null}"}, code: return 1, asserts: [${JSON.stringify(text.replaceAll("@", "v"))}]}`;
      return flow("", `  c: ${c}\noutput: \${c.output}`);
    });
  });

  describe("an input whose inferred type leaves the null out", () => {
    const LIST = "{kind: code, code: 'return [1n]', output: !list(int) }";
    const flow = (x: string, binding: string, condition: string) => `${HEADER}input: {go: !bool true, xs: !Optional(list(int)) null}
nodes:
  pick: {kind: case, cases: [{when: input.go, then: x}], else: y}
  x: {kind: code, code: "return null", output: !${x} }
  y: {kind: code, code: "return [1]", output: !list(int) }
  c: {kind: code, input: {v: ${binding}}, code: return 1, asserts: [${JSON.stringify(condition)}]}
output: \${c.output}
`;

    test.each([
      ['"${input.xs[1:]}"', "v"],
      ['"${input.xs[1:] if input.go else [1]}"', "v"],
      ['"${x.output | y.output}"', "v"],
      ['"${x.output :- y.output}"', "v"],
      ['"${pick.output}"', "v"],
      ['"${x.output | y.output if input.go else [1]}"', "v"],
      ['{a: "${x.output | y.output}"}', "v.a"],
      // `y` is skipped, and only a reference skips its node.
      ['"${y.output[1:]}"', "v"],
      ['"${y.output if input.go else [1]}"', "v"],
    ])("bound to %s", async (binding, read) => {
      const on = (condition: string) => flow("Optional(list(int))", binding, condition.replaceAll("@", read));
      await runs(on("@['k'] == null"));
      expect((await loadError(on("@ == null or abs(@) == 1"))).message).toContain("abs() takes a number, got");
    });

    test.each([
      ["a `call`", `{kind: call, nodes: {m: ${LIST}}, output: "\${m.output}"}`],
      ["a `map`", '{kind: map, over: [1], nodes: {m: {kind: code, code: return 1, output: !int }}, output: "${m.output}"}'],
    ])("the output of %s: a subscript is left to the run", async (_kind, node) => {
      const on = (binding: string, condition: string) =>
        flow("Optional(list(int))", binding, condition).replace("nodes:\n", `nodes:\n  n: ${node}\n`);
      const problem = "an index takes int, got str";
      await runReports(on('"${n.output}"', "v['k'] == 1"), problem);
      await runReports(on("1", "v == 1").replace("nodes:", `asserts: ["n.output['k'] == 1"]\nnodes:`), problem);
    });

    test("an `if` whose other branch is an empty list", async () => {
      const on = (condition: string) => flow("None", '"${input.go if not input.go else []}"', condition);
      await runs(on("join(v, ',') == ''"));
      expect((await loadError(flow("None", '"${input.go}"', "join(v, ',') == ''"))).message).toContain("join() takes a list");
    });

    test("a binding that declares its type is never null", async () => {
      const error = await loadError(flow("list(int)", '!list(int) "${input.xs[1:]}"', "v['k'] == null"));
      expect(error.message).toContain("an index takes int, got Literal(k)");
    });
  });

  test("an item or an argument whose inferred type leaves the null out", async () => {
    const flow = (input: string, condition: string) => `${HEADER}  A: {kind: Literal(a)}
  B: {kind: Literal(b), n: list(int)}
  U: Union(A, B)
input: {xs: !Optional(list(int)) null, lu: !list(U) [{kind: a}]}
nodes:
  c: {kind: code, input: {v: ${input}}, code: return 1, asserts: [${JSON.stringify(condition)}]}
output: \${c.output}
`;
    await runs(flow('["${input.xs[1:]}"]', "strip(' a ', v[0]) == 'a'"));
    await runs(flow('["${input.xs[1:]}"]', "[strip(' a ', x) for x in v] == ['a']"));
    await runs(flow('["${input.xs[1:]}"]', "[x['k'] for x in v] == [null]"));
    await runs(flow('"${input.lu}"', "(v[0].n['k'] :- 'none') == 'none'"));
  });

  test("a `when:` reads a skipped output with a default", async () => {
    const flow = (when: string) => `${HEADER}input: {go: !bool false}
nodes:
  pick: {kind: case, cases: [{when: input.go, then: x}], else: e}
  x: {kind: code, code: "return [1]", output: !list(int) }
  e: ${CODE}
  route: {kind: case, cases: [{when: ${JSON.stringify(when)}, then: yes}], else: no}
  "yes": ${CODE}
  "no": {kind: code, code: return 2}
output: \${yes.output | no.output}
`;
    expect(await runs(flow("(x.output['k'] :- 7) == 7"))).toBe(1n);
    expect((await loadError(flow("(x.output[0].f :- 7) == 7"))).message).toContain("reads field 'f' on type int");
    // A node that always runs has no null to read.
    const always = flow("(x.output['k'] :- 7) == 7").replace(/ {2}pick: .*\n/, "");
    expect((await loadError(always)).message).toBe("case node 'route' cases[0].when: an index takes int, got Literal(k)");
    // Nor has one that is skipped with the node it reads.
    const after = flow("(x.output['k'] :- 7) == 7").replace("{kind: case, cases: [{when: \"", "{kind: case, depends_on: [x], cases: [{when: \"");
    expect((await loadError(after)).message).toContain("an index takes int, got Literal(k)");
  });

  test("a `?.` read of a field that only some union members have", async () => {
    const flow = (condition: string) => `${HEADER}  A: {kind: Literal(a)}
  B: {kind: Literal(b), n: list(int)}
  U: Union(A, B)
input: {u: !U {kind: a}, any: !Any {}}
nodes:
  c: {kind: code, input: {u: "\${input.u}", any: "\${input.any}"}, code: return 1, asserts: [${JSON.stringify(condition)}]}
output: \${c.output}
`;
    await runs(flow("(u)?.n['k'] == null"));
    await runs(flow("u.kind == 'b' or (u).n['k'] == null"));
    await runs(flow("(any)?.n['k'] == null"));
  });

  test("a builtin takes an empty list of any items", async () => {
    const flow = (text: string) => `id: p
name: p
input: {xs: !list(str) [], one: !list(str) [a]}
nodes:
  c: {kind: code, input: {xs: "\${input.xs}", one: "\${input.one}"}, code: return 1, asserts: [${JSON.stringify(text)}]}
output: \${c.output}
`;
    await runs(flow("sum(xs) == 0"));
    // `min` has no answer for an empty list.
    await runs(flow("xs == [] or min(one) == 'a'"));
    for (const mistake of ["abs(xs) == 0", "abs(xs :- []) == 0", "upper(xs if xs != [] else []) == ''"]) {
      expect((await loadError(flow(mistake))).message).toMatch(/takes (a number|str), got list\(str\)/);
    }
  });
});

/** The type of a constructor's argument doesn't say which values the run converts, or that a node was skipped. */
describe("a constructor call whose argument is a reference is left to the run", () => {
  const types = [
    "  N: {n: None}",
    '  S: {n: "Optional(str)"}',
    "  F: {n: file}",
    "  P: {n: Any}",
    "  Form: {uri: str, mime: None, name: None}",
    "  Files: list(file)",
    "  Ints: list(int)",
    "  V: ",
  ].join("\n");
  const flow = (type: string, condition: string) =>
    `id: p\nname: p\ntypedefs:\n${types}${type}\ninput:\n  v: !V\nnodes:\n  c: {kind: code, input: {v: "\${input.v}"}, ` +
    `code: return 1, asserts: [${JSON.stringify(condition)}]}\noutput: \${c.output}\n`;
  const file = { uri: "a.txt", mime: null, name: null };

  test.each([
    ["a file's JSON form in an Any", "Any", "F(n=v).n.uri == 'a.txt'", file],
    ["the same in an object", "object", "F(n=v).n.uri == 'a.txt'", file],
    ["the same in a record", "Form", "F(n=v).n.uri == 'a.txt'", file],
    ["the same in a part", "P", "F(v).n.uri == 'a.txt'", { n: file }],
    ["the same in a list", "list(Any)", "Files(v)[0].uri == 'a.txt'", [file]],
    ["a list that may be empty", "list(str)", "Ints(v) == []", []],
    ["a null where the field takes one", "Optional(int)", "v != null or S(n=v).n == null", null],
    ["a null where the field is always one", "Optional(int)", "v != null or N(n=v).n == null", null],
    ["a null the check rules out", "None", "v == null or F(n=v).n.uri == 'a.txt'", null],
    ["a value the check rules out", "int", "v == 1 or F(n=v).n.uri == 'a.txt'", 1n],
  ])("%s", async (_name, type, condition, v) => {
    const result = await runFlow(await loadFlow(flow(type.includes("(") ? `"${type}"` : type, condition)), { v }, { env });
    expect(result.failure).toBeNull();
  });

  test("the null of a skipped node", async () => {
    const text = `id: p
name: p
typedefs: {N: {n: None}}
input: {go: !bool false}
asserts: ["x.output != null or N(n=x.output).n == null"]
nodes:
  pick: {kind: case, cases: [{when: input.go, then: x}], else: e}
  x: {kind: code, code: return 1, output: !int }
  e: {kind: code, code: return 2}
output: \${x.output :- e.output}
`;
    expect(await runs(text)).toBe(2n);
  });

  test.each([
    ["N(1) == null", "N(...): the value is int(1..1), which can never be a N"],
    ["F(n=1) == v", "F(...) field 'n': declared file, but the value is int(1..1)"],
    ["F(m=v) == v", "F has no field 'm' (fields: n)"],
    ["F(v).m == 1", "reference ${F(...).m} reads unknown field 'm' on record"],
  ])("what the call shows itself is still checked: %s", async (condition, problem) => {
    expect((await loadError(flow("Any", condition))).message).toContain(`node 'c' assert '${condition}': ${problem}`);
  });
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

  test("is checked by the type it is declared with", async () => {
    const asInt = (c: string) => routed("any", "int", c).replace("any: !Any {a: 2}", "any: !Any 3");
    const problem = "len() takes str or list, got int";
    await runReports(asInt(nested("len(input.any) > 0")), problem);
    await runReports(asInt(code("input.any", "len(v) > 0")), problem);
  });

  test("reads null, in parentheses, where its member lacks the field", async () => {
    const toB = (c: string) => routed("w", "B", c).replace("{kind: a, m: {a: 2}}", "{kind: b, s: x}");
    for (const read of ["(input.w).m == null", "(input.w).m?.a == null", "(input.w if true else input.w).m == null"]) {
      expect(await runs(toB(nested(read)))).toBe(1n);
      expect(await runs(toB(code("input.w", read.replaceAll("input.w", "v"))))).toBe(1n);
    }
    expect((await loadError(routed("w", "B", nested("(input.w).f == null")))).message).toBe(
      "case node 'c' cases[0].when: reference ${input.w.f} reads unknown field 'f' on record",
    );
    await runReports(toB(nested("(input.w).m.a == null")), "null");
    // Without parentheses, and in a binding, the member must have it.
    expect((await loadError(routed("w", "B", nested("input.w.m == null")))).message).toContain("reads unknown field 'm'");
    expect((await loadError(routed("w", "B", `{kind: code, input: {v: "\${(input.w).m :- 1}"}, code: return 1}`))).message).toContain(
      "reads unknown field 'm'",
    );
  });

  test("is no dict unless it is declared one", async () => {
    const text = (c: string) => routed("any", "M", c).replace("typedefs:\n", 'typedefs:\n  M: "dict(str, int)"\n');
    const problem = `an index takes int, got Literal(a)${DECLARE}`;
    expect((await loadError(text(nested("input.any['a'] > 1")))).message).toBe(
      `case node 'c' cases[0].when: ${problem}`,
    );
    expect((await loadError(text(code("input.any", "v['a'] > 1")))).message).toBe(`node 'c' assert "v['a'] > 1": ${problem}`);
    await runReports(text(code("input.any", "len(v) > 0")), "len() takes str or list, got record");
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

  test("the run reports a key of another kind", async () => {
    await runReports(flow("input.w.m[[1]] == 2", list), "an index takes int, got list");
    await runReports(flow("input.w.m['a':] == []", list), "int, got str");
  });
});

test("whether a node may be skipped is asked for each node and each reader", async () => {
  const text = (condition: string) => `id: p
name: p
input: {go: !bool false}
asserts: ["always.output[0] == 1", "x.output == null or x.output['k'] == null"]
nodes:
  always: {kind: code, code: "return [1n]", output: !list(int) }
  pick: {kind: case, cases: [{when: input.go, then: x}], else: e}
  x: {kind: code, code: "return [1n]", output: !list(int) }
  e: {kind: code, code: return 1}
  c: {kind: code, input: {v: "\${x.output}"}, code: return 1, asserts: ["${condition}"]}
output: \${c.output | e.output}
`;
  await runs(text("v[0] == 1"));
  const error = await loadError(text("v['k'] == 1"));
  expect(error.message).toBe(`node 'c' assert "v['k'] == 1": an index takes int, got Literal(k)`);
});

test("load searches once for whether a `case` may skip a node, however often a condition reads it", async () => {
  const search = SkipModel.prototype.maySkipWhileRunning;
  let searches = 0;
  SkipModel.prototype.maySkipWhileRunning = function (producers, consumer, onLimit) {
    if (onLimit === true) searches += 1;
    return search.call(this, producers, consumer, onLimit);
  };
  try {
    const reads = Array.from({ length: 20 }, (_, index) => `x.output[${index}] == null`).join(" or ");
    const x = "  x: {kind: code, code: 'return [1n]', output: !list(int) }\n";
    await loadFlow(when.flow(reads).replace("nodes:\n", `nodes:\n${x}`));
  } finally {
    SkipModel.prototype.maySkipWhileRunning = search;
  }
  expect(searches).toBe(1);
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
