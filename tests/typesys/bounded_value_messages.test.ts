/**
 * Messages that show a value or key stay within the shown-value cap (200): a value shown in its
 * text form (JSON style, JS number spelling), unknown record fields and inputs, deep paths, and
 * host values that aren't yian values.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import process from "node:process";

import { tagText } from "../../src/compose/helpers/tags.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, DefaultsError, forget, install, reload } from "../../src/defaults.ts";
import type { Failure } from "../../src/diagnostics.ts";
import { checkInputNames } from "../../src/nodes/binding.ts";
import { outputContractOrigin, Parameter } from "../../src/nodes/contracts.ts";
import { runFlow } from "../../src/run.ts";
import { readTypedefs, shownTypeLabel, typeFor } from "../../src/typesys/types.ts";
import {
  buildValueAs,
  canonicalTypeLabel,
  codePointCount,
  cutText,
  FileRef,
  renderValuePath,
  requireFields,
  shownNames,
  shownText,
  Type,
  TypeCheckError,
  type Value,
  ValueKind,
  valueRepr,
  writeAsText,
} from "../../src/typesys/values.ts";
import { outputTag } from "../helpers/output_tags.ts";

const CAP = 200;
const MESSAGE_BOUND = 1200;

// Start each test from the built-in values, whatever `YIAN_*` variables the shell sets.
beforeEach(() => install(BUILTIN));
afterEach(forget);

class Foo {}

describe("valueRepr", () => {
  // A message shows text JSON-quoted, so the cut rendering starts with `"`.
  test("cuts a long string to the cap", () => {
    expect(valueRepr("x".repeat(500))).toBe('"' + "x".repeat(CAP - 2) + "…");
  });

  test("keeps a rendering exactly at the cap", () => {
    const value = "x".repeat(CAP - 2);
    expect(valueRepr(value)).toBe(`"${value}"`);
    expect(valueRepr(value)).toHaveLength(CAP);
  });

  test("follows the configured cap", () => {
    reload((name) => (name === "YIAN_MAX_SHOWN_VALUE_CHARS" ? "10" : undefined));
    expect(valueRepr("abcdefghijklmnop")).toBe('"abcdefgh…');
  });

  test("throws a bad defaults variable rather than showing a placeholder", () => {
    const variable = "YIAN_MAX_SHOWN_VALUE_CHARS";
    const saved = process.env[variable];
    process.env[variable] = "1";
    forget();
    try {
      expect(() => valueRepr("abc")).toThrow(DefaultsError);
    } finally {
      if (saved === undefined) delete process.env[variable];
      else process.env[variable] = saved;
    }
  });

  test("shows a small int as its digits", () => {
    expect(valueRepr(5n)).toBe("5");
  });

  test.each<[string, unknown, string]>([
    ["true", true, "true"],
    ["null", null, "null"],
    ["a float", 2.5, "2.5"],
    ["a whole float", 2, "2"],
    ["infinity", Infinity, "Infinity"],
    ["a long int", 12345678901234567890123n, "12345678901234567890123"],
    ["a list", ["a"], '["a"]'],
    ["a record", { k: 1n }, '{"k":1}'],
    ["a file", new FileRef({ uri: "s3://b/k" }), '{"uri":"s3://b/k","mime":null,"name":null}'],
    ["JS key order", { b: 1n, 2: 2n }, '{"2":2,"b":1}'],
    ["a null-prototype record", Object.assign(Object.create(null), { k: "v" }), '{"k":"v"}'],
    ["a Date", new Date(0), "<Date object>"],
    ["a Map", new Map(), "<Map object>"],
    ["a class instance", new Foo(), "<Foo object>"],
    // The prototype's own `constructor` names it, not one the value fakes.
    ["a faked constructor", Object.assign(new Foo(), { constructor: Map }), "<Foo object>"],
    ["a symbol", Symbol("s"), "<symbol object>"],
    ["undefined inside a list", [1n, undefined], "[1,<undefined object>]"],
  ])("spells %s", (_id, value, expected) => {
    expect(valueRepr(value)).toBe(expected);
  });

  test("gives a placeholder when a getter throws", () => {
    const value = {
      get a(): never {
        throw new Error("boom");
      },
    };
    expect(valueRepr(value)).toBe("<Object object>");
  });

  test("renders a cyclic and a very deep value within the cap without recursion", () => {
    const cyclic: unknown[] = [];
    cyclic.push(cyclic);
    expect(valueRepr(cyclic)).toBe("[".repeat(CAP - 1) + "…");

    let deep: unknown = "leaf";
    for (let i = 0; i < 100_000; i++) deep = { a: deep };
    expect(valueRepr(deep)).toBe('{"a":'.repeat(39) + '{"a"…');
  });

  test("renders a huge list in time bounded by the cap", () => {
    const huge: unknown[] = [];
    huge.length = 2 ** 32 - 1;
    const shown = valueRepr(huge);
    expect(shown).toHaveLength(CAP);
    expect(shown.startsWith("[<undefined object>,<undefined object>,")).toBe(true);
  });

  test("a message shows a value that isn't text in its text form", () => {
    const values: Value[] = [
      true,
      12n,
      10n ** 25n,
      1.5,
      1,
      Infinity,
      -Infinity,
      null,
      [1n, "a", null],
      { b: 1n, "2": [true] },
      new FileRef({ uri: "s3://b/k", mime: "text/plain" }),
    ];
    for (const value of values) expect(valueRepr(value)).toBe(writeAsText(value));
  });
});

describe("shownText", () => {
  test("counts code points and never splits a surrogate pair", () => {
    expect(shownText("😀".repeat(CAP))).toBe("😀".repeat(CAP));
    expect(shownText("😀".repeat(CAP + 1))).toBe("😀".repeat(CAP - 1) + "…");
  });
});

describe("cutText", () => {
  test("keeps text that fits", () => {
    expect(cutText("abcd", 4)).toBe("abcd");
  });

  test("keeps the first code points and says how many it cut", () => {
    expect(cutText("abcdef", 4)).toBe("abcd… (2 more characters)");
  });

  test("counts code points and never splits a surrogate pair", () => {
    expect(cutText("😀".repeat(4), 4)).toBe("😀".repeat(4));
    expect(cutText("😀".repeat(7), 4)).toBe("😀".repeat(4) + "… (3 more characters)");
    expect(cutText("ab😀😀", 3)).toBe("ab😀… (1 more characters)");
  });
});

describe("codePointCount", () => {
  test("counts a surrogate pair as one and a lone surrogate as one, as Array.from does", () => {
    for (const text of ["", "abc", "😀", "a😀é", "\ud800𐀀", "𐀀\udc00", "\udc00\ud800", "x\ud800"]) {
      expect(codePointCount(text)).toBe(Array.from(text).length);
    }
  });
});

describe("shownNames", () => {
  test("lists names that fit as JSON", () => {
    expect(shownNames(["a", "b"])).toBe('["a","b"]');
  });

  test("cuts a long list to the cap and says how many names it doesn't show in full", () => {
    const names = Array.from({ length: 100 }, (_, i) => `n${i}`);
    const shown = shownNames(names);
    // The cut keeps 199 code points: `"n0"` to `"n9"` and their commas take 49, and `"n10"` to
    // `"n34"` 6 each with the comma before them, so 35 names show in full.
    expect(shown).toBe(`[${shownText(names.map((name) => JSON.stringify(name)).join(","))}] (65 more)`);
  });
});

describe("renderValuePath", () => {
  test.each<[string, (string | number)[], string]>([
    ["a list index", ["a", 1], "a[1]"],
    ["a field after an index", ["a", 1, "b"], "a[1].b"],
    ["a key that isn't an identifier", [0, "my key"], '[0]["my key"]'],
  ])("renders %s", (_id, path, expected) => {
    expect(renderValuePath(path)).toBe(expected);
  });

  test("cuts each key to the cap", () => {
    expect(renderValuePath(["x".repeat(301)])).toBe("x".repeat(CAP - 1) + "…");
    expect(renderValuePath([" ".repeat(301)])).toBe('["' + " ".repeat(CAP - 2) + "…]");
  });

  test("keeps the start and end of a path longer than four times the cap", () => {
    const shown = renderValuePath(Array.from({ length: 1000 }, (_, i) => `k${i}`));
    expect([...shown]).toHaveLength(4 * CAP);
    expect(shown.startsWith("k0.k1.k2.")).toBe(true);
    expect(shown.endsWith(".k998.k999")).toBe(true);
    expect(shown.slice(2 * CAP, 2 * CAP + 1)).toBe("…");
  });
});

describe("unknown record fields", () => {
  const record = new Type({
    kind: ValueKind.OBJECT,
    fields: new Map([["a", Type.scalar(ValueKind.INTEGER)]]),
    required: new Set(["a"]),
  });

  /** Return the `TypeCheckError` `buildValueAs(record, value)` throws. */
  function buildError(value: unknown): TypeCheckError {
    try {
      buildValueAs(record, value);
    } catch (error) {
      expect(error).toBeInstanceOf(TypeCheckError);
      return error as TypeCheckError;
    }
    throw new Error("buildValueAs did not throw");
  }

  test("a record lists many unknown fields within the cap", () => {
    const value: Record<string, bigint> = {};
    for (let i = 0; i < 200_000; i++) value[`key${i}`] = BigInt(i);
    value["a"] = 1n;
    const error = buildError(value);
    expect(error.message.startsWith("record has unknown fields: [")).toBe(true);
    expect(error.message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
    expect(error.path).toEqual(["key0"]);
  });

  test("a record sorts long unknown names past the cap", () => {
    // Equal up to the cap, so a sort on the cut text could not order them.
    const later = "x".repeat(300) + "b";
    const earlier = "x".repeat(300) + "a";
    const error = buildError({ a: 1n, [later]: 1n, [earlier]: 2n });
    expect(error.message.startsWith('record has unknown fields: ["xxx')).toBe(true);
    expect(error.message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
    expect(error.path).toEqual([earlier]);
  });
});

describe("missing record fields", () => {
  const names = Array.from({ length: 5000 }, (_, i) => `field${i}`);
  const record = new Type({
    kind: ValueKind.OBJECT,
    fields: new Map(names.map((name) => [name, Type.scalar(ValueKind.INTEGER)])),
    required: new Set(names),
  });

  test("a record lists many missing fields within the cap and counts the rest", () => {
    let error: unknown;
    try {
      buildValueAs(record, {});
    } catch (caught) {
      error = caught;
    }
    expect(error).toBeInstanceOf(TypeCheckError);
    const { message, path } = error as TypeCheckError;
    expect(message.startsWith('record missing required fields: ["field0","field1",')).toBe(true);
    expect(message).toMatch(/…\] \(\d+ more\)$/);
    expect(message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
    expect(path).toEqual(["field0"]);
  });

  test("requireFields lists many missing and extra keys within the cap", () => {
    const extra: Record<string, bigint> = {};
    for (const name of names) extra[`x${name}`] = 1n;
    let message = "";
    try {
      requireFields(extra, names, "test");
    } catch (error) {
      expect(error).toBeInstanceOf(RangeError);
      message = (error as RangeError).message;
    }
    expect(message).toMatch(/^invalid test fields; missing=\["field0",.*…\] \(\d+ more\), extra=\["xfield0",.*…\] \(\d+ more\)$/);
    expect(message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
  });
});

test("a union of large records shows a bounded no-member message", () => {
  const member = (prefix: string): Type =>
    new Type({
      kind: ValueKind.OBJECT,
      fields: new Map(Array.from({ length: 100 }, (_, i) => [`${prefix}${i}`, Type.scalar(ValueKind.INTEGER)])),
      required: new Set(Array.from({ length: 100 }, (_, i) => `${prefix}${i}`)),
    });
  const union = new Type({ kind: ValueKind.OBJECT, members: [member("a"), member("b"), member("c")] });
  let message = "";
  try {
    buildValueAs(union, { z: 1n });
  } catch (error) {
    expect(error).toBeInstanceOf(TypeCheckError);
    message = (error as TypeCheckError).message;
  }
  expect(message.startsWith("value matches no member of ")).toBe(true);
  expect(message).toContain(" more characters)");
  expect(message.length).toBeLessThanOrEqual(2 * MESSAGE_BOUND);
});

test.each([-1, 0, 1])("a no-member message cuts a label as `cutText` does, at a member's length + %d", (more) => {
  // The labels hold surrogate pairs, and the members' stand in the union's.
  const record = (name: string) => {
    const fields = Array.from({ length: 12 }, (_, i): [string, Type] => [`${name}${i}`, Type.scalar(ValueKind.STRING)]);
    const nested = new Type({ kind: ValueKind.OBJECT, fields: new Map(fields), required: new Set() });
    return new Type({ kind: ValueKind.OBJECT, fields: new Map([[name, nested]]), required: new Set([name]) });
  };
  const members = [record("😀😀"), record("🚀")];
  const typ = new Type({ kind: ValueKind.OBJECT, members });
  const cap = codePointCount(canonicalTypeLabel(members[1]!)) + more;
  reload((name) => (name === "YIAN_MAX_SHOWN_VALUE_CHARS" ? String(cap) : undefined));
  const shown = (type: Type) => cutText(canonicalTypeLabel(type), cap);
  let error: unknown;
  try {
    buildValueAs(typ, {});
  } catch (caught) {
    error = caught;
  }
  const reasons = ["😀😀", "🚀"].map((name, i) => `${shown(members[i]!)}: record missing required fields: ["${name}"]`);
  expect((error as Error).message).toBe(`value matches no member of ${shown(typ)}: ${reasons.join("; ")}`);
  expect([typ, ...members].map((type) => shown(type).endsWith("more characters)"))).toEqual([true, true, more < 0]);
});

test("unknown inputs list within the cap", () => {
  const raw: Record<string, bigint> = {};
  for (let i = 0; i < 200_000; i++) raw[`name${i}`] = BigInt(i);
  let message = "";
  try {
    checkInputNames([new Parameter("topic")], raw);
  } catch (error) {
    expect(error).toBeInstanceOf(RangeError);
    message = (error as RangeError).message;
  }
  expect(message.startsWith('unknown inputs "name0", "name1", ')).toBe(true);
  expect(message.endsWith("; declared inputs: topic")).toBe(true);
  expect(message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
});

// ---------- runs ----------

/** Nest `leaf` in `levels` levels of `wrap`, as JavaScript a CODE body runs. */
const NEST =
  "const nest = (levels, wrap, leaf = 1) => { let v = leaf; for (let i = 0; i < levels; i++) v = wrap(v); return v; };";

/** The CODE bodies the run rows name. */
const FNS: Record<string, string> = {
  long_str_keys: `${NEST} return {s: nest(200, (v) => ({["k".repeat(10000)]: v}))};`,
  big_set: "const s = new Set(); for (let i = 0; i < 200000; i++) s.add(i); return {s};",
  many_unknown_fields: "const v = {}; for (let i = 0; i < 200000; i++) v[`key${i}`] = i; v.a = 1; return v;",
  wrong_long_field: `return {["f".repeat(250)]: "not an int", g: 1};`,
  deep_list: `${NEST} return nest(200000, (v) => [v]);`,
  dict_of_deep_list: `${NEST} return {s: nest(200000, (v) => [v])};`,
  deep_frozenset: `${NEST} return nest(200000, (v) => new Set([v]));`,
  hidden_deep_list:
    `${NEST} class HidingList extends Array { *[Symbol.iterator]() {} }` +
    " const s = new HidingList(); s.push(nest(200000, (v) => [v])); return {s};",
  yielded_deep_list:
    `${NEST} const deep = [nest(200000, (v) => [v])];` +
    " class YieldingList extends Array { *[Symbol.iterator]() { yield* deep; } } return {s: new YieldingList()};",
};

const LONG_FIELD = "f".repeat(250);

/** A flow whose one CODE node runs `fn`'s body with an optional declared output. */
function bounded(fn: string, output: string | null = null): string {
  return (
    "id: bounded\nname: bounded\nnodes:\n  b:\n    kind: code\n" +
    `    code: ${JSON.stringify(FNS[fn])}\n` +
    "    input:\n      topic: x\n" +
    (output === null ? "" : `    output: ${outputTag(output)}\n`) +
    "output: ${b.output}\n"
  );
}

/** Run the flow for `fn` and return its failure, which must be a `contract.output`. */
async function failureOf(fn: string, output: string | null = null): Promise<Failure> {
  const result = await runFlow(await loadFlow(bounded(fn, output)), {}, { numWorkers: 0 });
  expect(result.status).toBe("failed");
  expect(result.failure?.code).toBe("contract.output");
  return result.failure!;
}

// Host value intake reads no `Set` (design 3.2.1), so no cut rendering of one is shown.
test.each([null, "Any"])("an output holding a big set is not a yian value: %p", async (output) => {
  const failure = await failureOf("big_set", output);
  expect(failure.nodeId).toBe("b");
  expect(failure.message).toBe("output at s: Set is not a yian value");
});

test.each([null, "Any", "{s: Any}"])("a too-deep value under long keys shows a bounded path: %p", async (output) => {
  const failure = await failureOf("long_str_keys", output);
  expect(failure.message).toContain("value nests deeper");
  expect(failure.message).toContain("…");
  expect(failure.message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
});

test("an output record with many unknown fields shows a bounded message", async () => {
  const failure = await failureOf("many_unknown_fields", "{a: int}");
  expect(failure.message).toContain("unknown fields");
  expect(failure.message.length).toBeLessThanOrEqual(MESSAGE_BOUND);
});

test("a long declared field keeps its origin", async () => {
  const flow = await loadFlow(bounded("wrong_long_field", `{${LONG_FIELD}: int, g: int}`));
  const contract = flow.compiled.nodes.get("b")!.outputContract;
  const fieldOrigin = outputContractOrigin(contract, [LONG_FIELD]);
  expect(fieldOrigin).not.toBeNull();
  expect(fieldOrigin).not.toEqual(outputContractOrigin(contract, []));

  const result = await runFlow(flow, {}, { numWorkers: 0 });
  expect(result.status).toBe("failed");
  expect(result.failure?.code).toBe("contract.output");
  expect(result.failure?.trace).toEqual([fieldOrigin!]);
});

test.each(["deep_list", "dict_of_deep_list"].flatMap((fn) => [null, "Any"].map((output) => [fn, output] as const)))(
  "a deep output is located: %s, %p",
  async (fn, output) => {
    const failure = await failureOf(fn, output);
    expect(failure.message).toContain("value nests deeper than 100 levels");
    expect(failure.message).toContain(" at ");
    expect(failure.message).not.toContain("canonical data nesting");
  },
);

test.each([null, "Any", "list(Any)"])("a deep set output is not a yian value: %p", async (output) => {
  // Refused as a `Set` before its nesting is walked (design 3.2.1).
  const failure = await failureOf("deep_frozenset", output);
  expect(failure.nodeId).toBe("b");
  expect(failure.message).toBe("output: Set is not a yian value");
  expect(failure.message).not.toContain("canonical data nesting");
});

test.each([
  ["hiding", "hidden_deep_list", "HidingList"],
  ["yielding", "yielded_deep_list", "YieldingList"],
])("a list %s a deep list is not a yian value", async (_how, fn, name) => {
  // Host value intake reads only plain arrays and never runs a host iterator (design 3.2.1).
  const failure = await failureOf(fn);
  expect(failure.nodeId).toBe("b");
  expect(failure.message).toBe(`output at s: ${name} is not a yian value`);
});

test("a label is whole up to YIAN_MAX_FAILURE_CHARS code points, and cut there as `cutText` cuts it", () => {
  const typ = typeFor("R", readTypedefs({ R: Object.fromEntries(Array.from({ length: 30 }, (_, i) => [`😀${i}`, "Optional(int(1..9))"])) }));
  const whole = canonicalTypeLabel(typ);
  const length = codePointCount(whole);
  expect(length).toBeGreaterThan(500);
  for (const cap of [length, length - 1, 7, 1]) {
    reload((name) => (name === "YIAN_MAX_FAILURE_CHARS" ? String(cap) : undefined));
    expect(canonicalTypeLabel(typ)).toBe(cutText(whole, cap));
    expect(shownTypeLabel(typ)).toBe(cutText(whole, cap));
  }
});

test("a label of 90 records that each hold the one before twice is cut without writing it out", () => {
  let reads = 0;
  class Counted extends Map<string, Type> {
    override get(name: string): Type | undefined {
      reads += 1;
      return super.get(name);
    }
  }
  const pair = (typ: Type) => new Type({ kind: ValueKind.OBJECT, fields: new Counted([["p", typ], ["q", typ]]), required: new Set(["p", "q"]) });
  let typ = Type.scalar(ValueKind.INTEGER);
  for (let level = 0; level < 90; level++) typ = pair(typ);
  const label = canonicalTypeLabel(typ);
  expect(label).toMatch(/^\{"p":\{"p":.*… \(\d\.\d+e\+\d+ more characters\)$/);
  expect([...label].length).toBeLessThan(10_050);
  // Each record's two fields for its length, then those the shown part reaches.
  expect(reads).toBeLessThan(2 * 90 + 10_000);
});

test("a tag a message suggests is whole, however short labels are cut", () => {
  reload((name) => (name === "YIAN_MAX_FAILURE_CHARS" ? "1" : undefined));
  expect(tagText(typeFor("Optional(list(int(1..12)))", new Map()))).toBe("Optional(list(int(1..12)))");
});

describe("two types whose labels are cut to the same text are named by their typedefs", () => {
  const wide = (name: string, last: string) =>
    `  ${name}: {${Array.from({ length: 900 }, (_, i) => `field_${100 + i}: int`).join(", ")}, zz: ${last}}\n`;
  const types = wide("A", "int(1..5)") + wide("B", "int(1..9)") + wide("C", "int(6..9)");
  const load = (body: string) => loadFlow(`id: f\nname: f\ntypedefs:\n${types}${body}`);
  /** A call of a def, or a loop over one, that is given `x` as an `A`, takes it as `taken` and returns it as `returned`. */
  const called = (kind: string, taken: string, returned: string) =>
    `defs:\n  d:\n    input: {x: !${taken} , r: !${returned} }\n    nodes: {}\n    output: {x: "\${input.r}", r: "\${input.r}"}\n` +
    `input: {x: !A , r: !${returned} }\nnodes:\n  c: {${kind}, call: d, input: {x: "\${input.x}", r: "\${input.r}"}}\noutput: \${c.output}\n`;

  test.each([
    ["a call's input", called("kind: call", "C", "C"), "child expects 'C', source is 'A'"],
    ["a loop's seed and what its body returns", called("kind: loop, times: 2", "A", "C"), "body output is 'C', carried source is 'A'"],
    ["what a loop's body returns and takes", called("kind: loop, times: 2", "A", "B"), "returns 'x' as B, but takes 'x' as A"],
  ])("%s", async (_, body, message) => {
    await expect(load(body)).rejects.toThrow(message);
  });

  test("a list of many such values is cut too", async () => {
    const list = Array(1000).fill('"${input.x}"').join(", ");
    const error = await load(`input: {x: !C }\nnodes: {}\noutput: !int [${list}]\n`).catch((each: Error) => each);
    expect((error as Error).message.length).toBeLessThan(BUILTIN.maxFailureChars + 200);
  });
});
