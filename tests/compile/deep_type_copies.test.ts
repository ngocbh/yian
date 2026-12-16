/**
 * A run's copy of its flow shares the flow's types, so a deep `output:` record runs.
 *
 * Copying a compiled flow gives fresh nodes that share their types. A 100-level `output:` record
 * on a CODE node runs, runs learnably, and resumes under 10 nested `defs:` calls, and runs under
 * 50; a union nested at every level runs, also when both its members hold the level below; and a
 * deeper record allowed by a raised type limit fails its output contract instead of overflowing.
 */

import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { copyGraph } from "../../src/compile/model.ts";
import { outputContractType } from "../../src/nodes/contracts.ts";
import { type RunResult, advance, runFlow } from "../../src/run.ts";
import { loadConformanceFlow } from "../helpers/declarations.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-deep-type-copies-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const env = hostEnv(dir);

/** A deep flow takes a few hundred milliseconds; the default 5 s leaves little room on a loaded machine. */
const TIMEOUT = 60_000;

const DEEP_TREE = "./fixtures/compose_codefns.ts:deep_tree";

/** Return a `{tree: {a: ... !str}}` record type nesting `levels` records in total. */
const treeRecord = (levels: number) => "{tree: " + "{a: ".repeat(levels - 1) + "!str" + "}".repeat(levels);

/** Return the value `deep_tree` makes for `n = levels - 1`, matching `treeRecord`. */
function treeValue(levels: number): Record<string, unknown> {
  let tree: unknown = "leaf";
  for (let i = 0; i < levels - 1; i++) tree = { a: tree };
  return { tree };
}

/** Return the lines of a `u` CODE node passing `n` through, with `output:` type `output`. */
const codeNode = (indent: string, output: string) => [
  `${indent}u:`,
  `${indent}  kind: code`,
  `${indent}  code: ${DEEP_TREE}`,
  `${indent}  input:`,
  `${indent}    n: \${input.n}`,
  `${indent}  output: ${output}`,
];

/**
 * Return a flow whose CODE node has a `levels`-level `output:` record under `calls` calls.
 *
 * With `calls = 0` the CODE node sits at the root. Otherwise the root calls `d0`, each `di` calls
 * `d(i+1)`, and the last def holds the CODE node.
 */
function flow(levels: number, calls: number): string {
  const output = treeRecord(levels);
  const lines = ["id: deep", "name: deep", "input:", "  n: !int"];
  if (calls === 0) {
    lines.push("nodes:", ...codeNode("  ", output), "output: ${u.output}");
    return lines.join("\n") + "\n";
  }
  lines.push("defs:");
  for (let i = 0; i < calls; i++) {
    lines.push(`  d${i}:`, "    input:", "      n: !int", "    nodes:");
    if (i < calls - 1) {
      lines.push("      u:", "        kind: call", `        call: d${i + 1}`, "        input:", "          n: ${input.n}");
    } else {
      lines.push(...codeNode("      ", output));
    }
    lines.push("    output: ${u.output}");
  }
  lines.push("nodes:", "  use:", "    kind: call", "    call: d0", "    input:", "      n: ${input.n}", "output: ${use.output}");
  return lines.join("\n") + "\n";
}

/** Assert `result` succeeded with `output`. */
function expectSucceeded(result: RunResult, output: unknown): void {
  expect(result.failure).toBeNull();
  expect(result.status).toBe("succeeded");
  expect(result.output).toEqual(output);
}

test("copying a compiled flow does not recurse through a deep record", async () => {
  const compiled = (await loadConformanceFlow(flow(100, 0), { env })).compiled;

  const copied = copyGraph(compiled);

  expect(copied).not.toBe(compiled);
});

test("a compiled flow copy has its own nodes and shares their types", async () => {
  const original = (await loadConformanceFlow(flow(3, 0), { env })).compiled;

  const copied = copyGraph(original);

  expect(copied.nodes.get("u")).not.toBe(original.nodes.get("u"));
  const typ = outputContractType(original.nodes.get("u")!.outputContract);
  expect(typ).not.toBeNull();
  expect(outputContractType(copied.nodes.get("u")!.outputContract)).toBe(typ);
});

test(
  "a deep record under nested calls runs",
  async () => {
    const loaded = await loadConformanceFlow(flow(100, 10), { env });

    expectSucceeded(await runFlow(loaded, { n: 99n }, { env, numWorkers: 0 }), treeValue(100));
  },
  TIMEOUT,
);

test(
  "a deep record under nested calls runs and resumes",
  async () => {
    const text = flow(100, 10);
    const path = join(dir, "deep.jsonl");

    const first = await runFlow(await loadConformanceFlow(text, { env }), { n: 99n }, {
      env,
      log: path,
      numWorkers: 0,
    });
    expectSucceeded(first, treeValue(100));
    // Cut right after the last expansion so resume replays every call and runs the leaf.
    const lines = readFileSync(path, "utf8").split(/(?<=\n)/);
    const expanded = lines.flatMap((line, i) => (JSON.parse(line).kind === "node_expanded" ? [i] : []));
    expect(expanded).toHaveLength(10);
    writeFileSync(path, lines.slice(0, expanded.at(-1)! + 1).join(""));

    const resumed = await advance({ log: path, env });

    expectSucceeded(resumed, treeValue(100));
  },
  TIMEOUT,
);

test(
  "a deep record at the call nesting limit runs",
  async () => {
    const loaded = await loadConformanceFlow(flow(100, 50), { env });

    expectSucceeded(await runFlow(loaded, { n: 99n }, { env, numWorkers: 0 }), treeValue(100));
  },
  TIMEOUT,
);

test(
  "a union nested at every level runs",
  async () => {
    const typedefs = ["typedefs:", "  S: {k: Literal(s)}", "  T0: {k: Literal(r), a: int}"];
    for (let i = 1; i < 100; i++) typedefs.push(`  T${i}: {k: Literal(r), a: 'Optional(Union(T${i - 1}, S))'}`);
    const text =
      [
        "id: deep",
        "name: deep",
        "input:",
        "  n: !int",
        "nodes:",
        "  u:",
        "    kind: code",
        "    input:",
        "      n: ${input.n}",
        "    output: !T99",
        "    code: |",
        "      let v = {'k': 's'}",
        "      for (let i = 0; i < inputs['n']; i++)",
        "        v = {'k': 'r', 'a': v}",
        "      return v",
        "output: ${u.output}",
        ...typedefs,
      ].join("\n") + "\n";
    let expected: Record<string, unknown> = { k: "s" };
    for (let i = 0; i < 99; i++) expected = { k: "r", a: expected };
    const loaded = await loadConformanceFlow(text, { env });

    expectSucceeded(await runFlow(loaded, { n: 99n }, { env, numWorkers: 0 }), expected);
  },
  TIMEOUT,
);

test.each([
  ["tagged", ["{k: Literal(a), x: NEXT}", "{k: Literal(b), x: NEXT}"], { k: "b" }],
  ["untagged", ["{p: int, x: NEXT}", "{q: int, x: NEXT}"], { q: 1n }],
  ["told apart only after the level below", ["{x: NEXT, z: int}", "{x: NEXT, z: str}"], { z: "s" }],
] as const)(
  "30 levels of unions whose two members hold the level below load and run: %s",
  async (_, members, second) => {
    // In well under a second; a walk of every path would visit the innermost type 2^30 times.
    const typedefs = ["  U30: {f: object}"];
    let value: Record<string, unknown> = { f: { n: 1n } };
    for (let i = 29; i >= 0; i--) {
      const [p, q] = members.map((member) => member.replace("NEXT", `U${i + 1}`));
      typedefs.push(`  P${i}: ${p}`, `  Q${i}: ${q}`, `  U${i}: Union(P${i};Q${i})`);
      value = { x: value, ...second };
    }
    const text =
      [
        "id: nested",
        "name: nested",
        "typedefs:",
        ...typedefs,
        "input:",
        "  u: !U0",
        "defs:",
        "  d:",
        "    input:",
        "      p: !U0",
        "    nodes:",
        "      a: !U0 ${input.p}",
        "    output: !U0 ${a.output}",
        "nodes:",
        "  r: {kind: case, cases: [{when: 'isinstance(input.u, P0)', then: p}], else: q}",
        "  p: !P0 ${input.u}",
        "  q: {kind: call, call: d, input: {p: '${input.u}'}}",
        "output: !U0 ${q.output}",
      ].join("\n") + "\n";
    const loaded = await loadConformanceFlow(text, { env });

    expectSucceeded(await runFlow(loaded, { u: value }, { env, log: join(dir, `${Object.keys(second)[0]}.jsonl`), numWorkers: 0 }), value);
  },
  TIMEOUT,
);

/** 30 levels of unions whose two members hold the level below, from `U30` up to `U0`. */
const NESTED = [
  "  U30: {f: object}",
  ...Array.from({ length: 30 }, (_, i) => [`  P${i}: {p: int, x: U${i + 1}}`, `  Q${i}: {q: int, x: U${i + 1}}`, `  U${i}: Union(P${i};Q${i})`]).flat(),
];

// Each check here finds a type that doesn't fit, or might not, and lets the flow load; a type's whole label would hold
// the innermost one 2^30 times.
test.each([
  ["a tag no typedef names", "  u: !U0\n", "nodes:\n  c: !Optional(Union(P0;Message)) '${input.u}'\noutput: '${c.output}'\n"],
  [
    "a loop's seed that only its `while:` admits",
    "  u: !Optional(U0) null\n",
    "defs:\n  d: {input: {p: !U0 , n: !int 0}, nodes: {a: !int '${input.n + 1}'}, output: {n: '${a.output}'}}\n" +
      "nodes:\n  c: {kind: loop, call: d, input: {p: '${input.u}', n: 0}, while: 'p != null and n < 2', max: 5}\noutput: '${c.output.n}'\n",
  ],
] as const)("a flow whose load writes no error doesn't write a nested type's whole label: %s", async (_, input, body) => {
  const text = `id: f\nname: f\ntypedefs:\n${NESTED.join("\n")}\ninput:\n${input}${body}`;
  expect((await loadConformanceFlow(text, { env })).name).toBe("f");
});

test(
  "a record past the value limit fails its output contract",
  async () => {
    const raised = hostEnv(dir, { YIAN_MAX_TYPE_NESTING: "125" });
    const loaded = await loadConformanceFlow(flow(125, 10), { env: raised });

    const result = await runFlow(loaded, { n: 124n }, { env: raised, numWorkers: 0 });

    expect(result.status).toBe("failed");
    expect(result.failure!.code).toBe("contract.output");
    expect(result.failure!.message).toContain("nests deeper than");
  },
  TIMEOUT,
);
