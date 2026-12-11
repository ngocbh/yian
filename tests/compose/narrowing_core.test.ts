/** Union narrowing: the fact domain, guards into facts, and narrowed reads. */

import { afterEach, describe, expect, test } from "bun:test";

import { Edge } from "../../src/compile/model.ts";
import {
  AllOf,
  type Check,
  CheckLiteral,
  checkText,
  type Guard,
  Holds,
  IsinstanceCheck,
  NOTHING,
  proves,
  TagCheck,
} from "../../src/compose/helpers/condition_guards.ts";
import { isinstanceMembers } from "../../src/compose/helpers/isinstance_types.ts";
import {
  type BaseTypeOf,
  checkedRefs,
  checkFact,
  declaredImpossible,
  type Env,
  envReadType,
  envUnsatisfiable,
  type Fact,
  guardedReadTypes,
  guardEnv,
  ImpossibleCheck,
  impossibleCheckMessage,
  impossibleChecks,
  ImpossibleReason,
  NOT_NARROWABLE,
  type NarrowedRead,
  narrowedReadError,
  narrowedReadMessage,
  narrowedTypeLabel,
  neverValue,
  notIsinstanceFact,
  tagFact,
  unresolvedType,
} from "../../src/compose/helpers/narrowing_facts.ts";
import * as narrowingFacts from "../../src/compose/helpers/narrowing_facts.ts";
import { LoadDiagnostics } from "../../src/compose/helpers/errors.ts";
import { projectOutputContract } from "../../src/compile/output_contracts.ts";
import { readType } from "../../src/compose/helpers/types.ts";
import { BuildContext, NodeDescriptor } from "../../src/compose/nodes/base.ts";
import { CaseDescriptor } from "../../src/compose/nodes/case.ts";
import { narrows } from "../../src/compose/validate/asserts.ts";
import { checkCaseWhenValues } from "../../src/compose/validate/case_exhaustive.ts";
import * as narrowing from "../../src/compose/validate/narrowing.ts";
import {
  computeNarrowing,
  Exact,
  intersectFacts,
  isinstanceFact,
  Members,
  Narrowing,
  narrowContractAt,
  searchedWhenReads,
  unionFacts,
  type Views,
} from "../../src/compose/validate/narrowing.ts";
import { forget } from "../../src/defaults.ts";
import { OriginRef, SourceRange } from "../../src/diagnostics.ts";
import { parseCondition, referenceText } from "../../src/expr/index.ts";
import {
  ContractOrigins,
  isExactly,
  type OutputContract,
  PartialRecordContract,
  sameOutputContract,
  ValueContract,
} from "../../src/nodes/contracts.ts";
import { readTypedefs, type TypeRegistry } from "../../src/typesys/types.ts";
import {
  canonicalTypeLabel,
  Type,
  TypeCheckError,
  typeEquals,
  typesOverlap,
  ValueKind,
} from "../../src/typesys/values.ts";
import type { Case } from "../conformance/runner.ts";
import { assembleText, caseDocument, caseRegistry, cursorAt, loadError } from "../helpers/declarations.ts";

// `caseDocument` reloads the defaults from each case's `env:`.
afterEach(forget);

const TYPEDEFS = {
  Limit: { type: "Literal(limit)", price: "float" },
  Market: { type: "Literal(market)" },
  Leg: "Union(Limit, Market)",
  Buy: { action: "Literal(buy)", qty: "int", leg: "Leg" },
  Hold: { action: "Literal(hold)" },
  Sell: { action: "Literal(sell)", qty: "int", price: "float" },
  Decision: "Union(Buy, Hold, Sell)",
  BuyOrSell: "Union(Buy, Sell)",
  Text: { text: "str" },
  Cancel: { action: "Literal(cancel)", reason: "str" },
  Rest: "Union(Hold, Sell, Cancel)",
  Wide: { action: "Literal(buy, cancel)", qty: "int", leg: "Leg" },
  SellOrWide: "Union(Sell, Wide)",
  TextOrWide: "Union(Text, Wide)",
};
const REGISTRY = readTypedefs(TYPEDEFS);

/** Resolve one type expression against the test typedefs. */
function t(name: string): Type {
  return readType(name, REGISTRY);
}

const [BUY, HOLD, SELL] = [t("Buy"), t("Hold"), t("Sell")];
const DECISION = t("Decision");
const BUY_OR_SELL = t("BuyOrSell");
const LIMIT = t("Limit");
const TEXT = t("Text");
const MARKET = t("Market");
const OBJECT = Type.scalar(ValueKind.OBJECT);
const BOOL = t("bool");
const ROOT = new OriginRef("/s:root/s:node/s:d/s:field/s:output");
const QTY = new OriginRef("/s:root/s:node/s:d/s:field/s:output/s:qty");

/** An exact output contract for `d` with a root and a nested origin. */
function decisionContract(typ: Type = DECISION): ValueContract {
  return new ValueContract(typ, new ContractOrigins({ default: ROOT, entries: [[["qty"], QTY]] }));
}

// --------------------------------------------------------------------------- //
// The fact domain
// --------------------------------------------------------------------------- //

test("union of members is the set union and or of nullability", () => {
  const joined = unionFacts(new Members([BUY]), new Members([SELL, BUY], true));
  expect(joined).toStrictEqual(new Members([BUY, SELL], true));
});

test("union of exact facts keeps an equal type, and joins records as a union", () => {
  expect(unionFacts(new Exact(TEXT), new Exact(TEXT))).toStrictEqual(new Exact(TEXT));
  const joined = unionFacts(new Exact(TEXT), new Exact(BUY_OR_SELL));
  expect(joined).toBeInstanceOf(Exact);
  expect(canonicalTypeLabel((joined as Exact).type)).toBe(canonicalTypeLabel(t("Union(Text, Buy, Sell)")));
  expect(unionFacts(new Exact(TEXT), new Exact(OBJECT))).toBeNull();
  expect(unionFacts(new Exact(BUY), new Members([BUY]))).toBeNull();
  expect(unionFacts(new Members([BUY]), null)).toBeNull();
});

test("intersection of members is the set intersection", () => {
  const met = intersectFacts(new Members([BUY, SELL], true), new Members([SELL, HOLD], true));
  expect(met).toStrictEqual(new Members([SELL], true));
  expect(intersectFacts(new Members([BUY]), new Members([SELL]))).toStrictEqual(new Members([]));
  expect(intersectFacts(new Members([BUY]), null)).toStrictEqual(new Members([BUY]));
});

test("intersection of exact with members", () => {
  expect(intersectFacts(new Exact(BUY), new Members([BUY, SELL]))).toStrictEqual(new Members([BUY]));
  expect(intersectFacts(new Members([BUY, SELL]), new Exact(TEXT))).toStrictEqual(new Exact(TEXT));
  expect(intersectFacts(new Exact(TEXT), new Exact(TEXT))).toStrictEqual(new Exact(TEXT));
  expect(intersectFacts(new Exact(TEXT), new Exact(BUY))).toBeNull();
});

test("isinstanceFact against the base union", () => {
  expect(isinstanceFact(DECISION, BUY)).toStrictEqual(new Members([BUY]));
  expect(isinstanceFact(DECISION, BUY_OR_SELL)).toStrictEqual(new Members([BUY, SELL]));
  expect(isinstanceFact(DECISION, TEXT)).toStrictEqual(new Exact(TEXT));
  expect(isinstanceFact(TEXT, TEXT)).toBeNull();
  expect(isinstanceFact(DECISION, OBJECT)).toBeNull();
  expect(isinstanceFact(DECISION, DECISION)).toBeNull();
  expect(isinstanceFact(DECISION.replace({ nullable: true }), BUY)).toStrictEqual(new Members([BUY]));
  expect(isinstanceFact(OBJECT, TEXT)).toStrictEqual(new Exact(TEXT));
  expect(isinstanceFact(DECISION, BUY.replace({ nullable: true }))).toStrictEqual(new Members([BUY], true));
});

test("isinstanceFact against a partly shared union", () => {
  expect(isinstanceFact(DECISION, t("Rest"))).toStrictEqual(new Members([HOLD, SELL]));
  expect(isinstanceFact(DECISION, t("Optional(Rest)"))).toStrictEqual(new Members([HOLD, SELL], true));
  expect(isinstanceFact(DECISION.replace({ nullable: true }), t("Rest"))).toStrictEqual(
    new Members([HOLD, SELL]),
  );
  // `Buy` values can pass `Wide`, so keeping only `Sell` would be unsound.
  expect(typesOverlap(BUY, t("Wide"))).toBe(true);
  expect(isinstanceFact(DECISION, t("SellOrWide"))).toStrictEqual(new Exact(t("SellOrWide")));
  expect(isinstanceFact(DECISION, t("TextOrWide"))).toStrictEqual(new Exact(t("TextOrWide")));
});

test("the fact algebra lives in helpers and narrowing re-exports it", () => {
  for (const name of ["Exact", "Members", "intersectFacts", "isinstanceFact", "unionFacts"] as const) {
    expect(narrowing[name]).toBe(narrowingFacts[name]);
  }
  // `Env` and `Fact` are types, re-exported with `export type`; nothing to compare at runtime.
});

test("an empty Narrowing gives every node the unchanged maps", () => {
  const producers = new Map([["d", new ValueContract(DECISION)]]);
  const inputs = new Map([["x", new ValueContract(BOOL)]]);
  const empty = new Narrowing({ producers, inputs });
  const [nodeProducers, nodeInputs] = empty.forNode("n");
  expect(nodeProducers).toBe(producers);
  expect(nodeInputs).toBe(inputs);
  expect(empty.environment("n")).toStrictEqual(new Map());
  expect(empty.unordered).toStrictEqual(new Set());
  expect(Object.isFrozen(empty)).toBe(true);
});

test("a Narrowing reads each node's results", () => {
  const producers = new Map([["d", new ValueContract(DECISION)]]);
  const inputs = new Map<string, ValueContract>();
  const nodeView: Views = [new Map([["d", new ValueContract(BUY_OR_SELL)]]), inputs];
  const env: Env = new Map([["d.output", new Members([BUY, SELL])]]);
  const result = new Narrowing({
    producers,
    inputs,
    environments: new Map([["n", env]]),
    views: new Map([["n", nodeView]]),
    unordered: new Set(["loop"]),
  });
  expect(result.forNode("n")).toBe(nodeView);
  expect(result.forNode("m")[0]).toBe(producers);
  expect(result.environment("n")).toBe(env);
  expect(result.unordered).toStrictEqual(new Set(["loop"]));
});

test("notIsinstanceFact keeps the members the check cannot have passed", () => {
  expect(notIsinstanceFact(DECISION, BUY)).toStrictEqual(new Members([HOLD, SELL]));
  expect(notIsinstanceFact(DECISION, t("Rest"))).toStrictEqual(new Members([BUY]));
  // `Buy` only overlaps `Wide`, so a `Buy` value may fail the check: it is kept.
  expect(notIsinstanceFact(DECISION, t("SellOrWide"))).toStrictEqual(new Members([BUY, HOLD]));
  expect(notIsinstanceFact(DECISION, DECISION)).toStrictEqual(new Members([]));
});

test("notIsinstanceFact nullability", () => {
  const nullable = DECISION.replace({ nullable: true });
  expect(notIsinstanceFact(nullable, BUY)).toStrictEqual(new Members([HOLD, SELL], true));
  expect(notIsinstanceFact(nullable, t("Optional(Buy)"))).toStrictEqual(new Members([HOLD, SELL]));
  expect(notIsinstanceFact(nullable, t("Optional(Text)"))).toStrictEqual(new Members([BUY, HOLD, SELL]));
});

test("notIsinstanceFact gives nothing without a union or an exclusion", () => {
  expect(notIsinstanceFact(BUY, BUY)).toBeNull();
  expect(notIsinstanceFact(OBJECT, BUY)).toBeNull();
  expect(notIsinstanceFact(DECISION, TEXT)).toBeNull();
  expect(notIsinstanceFact(DECISION.replace({ nullable: true }), TEXT)).toBeNull();
});

test("tagFact selects members by tag", () => {
  expect(tagFact(DECISION, "action", "buy", true)).toStrictEqual(new Members([BUY]));
  expect(tagFact(DECISION, "action", "buy", false)).toStrictEqual(new Members([HOLD, SELL]));
  expect(tagFact(DECISION, "action", "zzz", true)).toStrictEqual(new Members([]));
  expect(tagFact(DECISION, "action", "zzz", false)).toStrictEqual(new Members([BUY, HOLD, SELL]));
});

test("tagFact nullability", () => {
  const nullable = DECISION.replace({ nullable: true });
  expect(tagFact(nullable, "action", "buy", true)).toStrictEqual(new Members([BUY]));
  expect(tagFact(nullable, "action", "buy", false)).toStrictEqual(new Members([HOLD, SELL], true));
});

test("tagFact gives nothing off a tag field or a union", () => {
  expect(tagFact(DECISION, "qty", "1", true)).toBeNull();
  expect(tagFact(BUY, "action", "buy", true)).toBeNull();
  expect(tagFact(TEXT, "text", "x", false)).toBeNull();
});

test("checkFact dispatches on the check", () => {
  const buy = new IsinstanceCheck("v", "Buy");
  expect(checkFact(buy, DECISION, true, REGISTRY)).toStrictEqual(new Members([BUY]));
  expect(checkFact(buy, DECISION, false, REGISTRY)).toStrictEqual(new Members([HOLD, SELL]));
  expect(checkFact(buy, BUY, true, REGISTRY)).toBeNull();
  const tag = new TagCheck("v", "action", "sell");
  expect(checkFact(tag, DECISION, true, REGISTRY)).toStrictEqual(new Members([SELL]));
  expect(checkFact(tag, DECISION, false, REGISTRY)).toStrictEqual(new Members([BUY, HOLD]));
});

test("checkFact on an unproven base", () => {
  expect(checkFact(new IsinstanceCheck("v", "Buy"), null, true, REGISTRY)).toStrictEqual(new Exact(BUY));
  expect(checkFact(new IsinstanceCheck("v", "Buy"), null, false, REGISTRY)).toBeNull();
  expect(checkFact(new TagCheck("v", "action", "buy"), null, true, REGISTRY)).toBeNull();
});

test("checkFact rejects an unknown type name", () => {
  expect(() => checkFact(new IsinstanceCheck("v", "Nope"), DECISION, true, REGISTRY)).toThrow(TypeCheckError);
});

// --------------------------------------------------------------------------- //
// Guards into facts
// --------------------------------------------------------------------------- //

/** What `condition` proves when it is true. */
function g(condition: string): Guard {
  return proves(parseCondition(condition), true);
}

/** A `BaseTypeOf` over `declared`, keyed by dotted base path; other bases are unproven. */
function types(declared: Record<string, Type> = {}): BaseTypeOf {
  const byBase = new Map(Object.entries(declared));
  return (base) => byBase.get(base) ?? null;
}

/** The facts `condition` proves when true, with the bases typed by `declared`. */
function env(condition: string, declared: Record<string, Type> = {}): Env {
  return guardEnv(g(condition), types(declared), REGISTRY);
}

test("guardEnv of one check", () => {
  expect(env("isinstance(v, Buy)", { v: DECISION })).toStrictEqual(new Map([["v", new Members([BUY])]]));
  expect(env("not isinstance(v, Buy)", { v: DECISION })).toStrictEqual(
    new Map([["v", new Members([HOLD, SELL])]]),
  );
  expect(env("v.action == 'sell'", { v: DECISION })).toStrictEqual(new Map([["v", new Members([SELL])]]));
  expect(env("isinstance(v, Buy)", { v: BUY })).toStrictEqual(new Map());
  expect(env("isinstance(v, Buy)")).toStrictEqual(new Map([["v", new Exact(BUY)]]));
  expect(env("v.action == 'sell'")).toStrictEqual(new Map());
  expect(guardEnv(NOTHING, types(), REGISTRY)).toStrictEqual(new Map());
});

test("guardEnv meets and joins on one base", () => {
  expect(env("isinstance(v, BuyOrSell) and v.action != 'buy'", { v: DECISION })).toStrictEqual(
    new Map([["v", new Members([SELL])]]),
  );
  expect(env("isinstance(v, Buy) or isinstance(v, Sell)", { v: DECISION })).toStrictEqual(
    new Map([["v", new Members([BUY, SELL])]]),
  );
  expect(env("not (isinstance(v, Hold) or v.action == 'sell')", { v: DECISION })).toStrictEqual(
    new Map([["v", new Members([BUY])]]),
  );
});

test("guardEnv over two bases", () => {
  expect(env("isinstance(v, Buy) and isinstance(w, Sell)", { v: DECISION, w: DECISION })).toStrictEqual(
    new Map([
      ["v", new Members([BUY])],
      ["w", new Members([SELL])],
    ]),
  );
  // `w` is unconstrained when `v` is a `Buy`, so only the joined facts on `v` remain.
  expect(env("isinstance(v, Buy) or isinstance(w, Sell)", { v: DECISION, w: DECISION })).toStrictEqual(
    new Map([["v", new Members([BUY, HOLD, SELL])]]),
  );
  // Each way through the `or` proves something about `v`.
  expect(
    env("isinstance(v, Buy) and isinstance(w, Sell) or isinstance(v, Hold)", { v: DECISION, w: DECISION }),
  ).toStrictEqual(new Map([["v", new Members([BUY, HOLD])]]));
});

test("guardEnv skips unknown types and bases it cannot narrow", () => {
  expect(env("isinstance(v, Nope) and isinstance(w, Buy)", { v: DECISION, w: DECISION })).toStrictEqual(
    new Map([["w", new Members([BUY])]]),
  );
  expect(unresolvedType(g("isinstance(v, Nope) and isinstance(w, Buy)"), REGISTRY)).toBe(true);
  expect(unresolvedType(g("isinstance(w, Buy) and v.action == 'x'"), REGISTRY)).toBe(false);
  expect(unresolvedType(g("isinstance(w, Buy) or isinstance(v, int)"), REGISTRY)).toBe(false);

  const baseTypeOf: BaseTypeOf = (base) => (base === "v" ? DECISION : NOT_NARROWABLE);
  const guard = g("isinstance(v, Buy) and isinstance(x, Sell)");
  expect(guardEnv(guard, baseTypeOf, REGISTRY)).toStrictEqual(new Map([["v", new Members([BUY])]]));
});

test("guardEnv types a member-only base through the checks before it", () => {
  expect(env("v.action == 'buy' and v.leg.type == 'limit'", { v: DECISION })).toStrictEqual(
    new Map([
      ["v", new Members([BUY])],
      ["v.leg", new Members([LIMIT])],
    ]),
  );
  expect(env("isinstance(v, Buy) and not isinstance(v.leg, Limit)", { v: DECISION })).toStrictEqual(
    new Map([
      ["v", new Members([BUY])],
      ["v.leg", new Members([MARKET])],
    ]),
  );
  // Into the parts of a nested `or`, and through the `and` inside it.
  expect(
    env("v.action == 'buy' and (v.leg.type == 'limit' or v.leg.type == 'market')", { v: DECISION }),
  ).toStrictEqual(
    new Map([
      ["v", new Members([BUY])],
      ["v.leg", new Members([LIMIT, MARKET])],
    ]),
  );
  // With no check before it, the member-only base stays unproven.
  expect(env("v.leg.type == 'limit' and v.action == 'buy'", { v: DECISION })).toStrictEqual(
    new Map([["v", new Members([BUY])]]),
  );
  expect(env("isinstance(v.leg, Limit) and v.action == 'buy'", { v: DECISION })).toStrictEqual(
    new Map<string, Fact>([
      ["v", new Members([BUY])],
      ["v.leg", new Exact(LIMIT)],
    ]),
  );
});

test("envUnsatisfiable", () => {
  expect(envUnsatisfiable(new Map([["v", new Members([])]]))).toBe(true);
  expect(
    envUnsatisfiable(
      new Map<string, Fact>([
        ["w", new Exact(BUY)],
        ["v", new Members([])],
      ]),
    ),
  ).toBe(true);
  expect(envUnsatisfiable(new Map([["v", new Members([], true)]]))).toBe(false);
  expect(envUnsatisfiable(new Map([["v", new Exact(BUY)]]))).toBe(false);
  expect(envUnsatisfiable(new Map())).toBe(false);
  expect(envUnsatisfiable(env("isinstance(v, Buy) and v.action == 'hold'", { v: DECISION }))).toBe(true);
});

/** The candidate types of `read` under what `condition` proves. */
function reads(read: string, condition: string, declared: Record<string, Type> = {}): NarrowedRead[] {
  return guardedReadTypes(read, g(condition), types(declared), REGISTRY);
}

test("guardedReadTypes reads below the narrowed base", () => {
  expect(reads("v.qty", "isinstance(v, Buy)", { v: DECISION })).toStrictEqual([[BUY, ["qty"], "v"]]);
  expect(reads("v.leg.price", "isinstance(v, Buy)", { v: DECISION })).toStrictEqual([
    [BUY, ["leg", "price"], "v"],
  ]);
  expect(reads("v.qty", "isinstance(v, Buy) or isinstance(v, Sell)", { v: DECISION })).toStrictEqual([
    [BUY_OR_SELL, ["qty"], "v"],
  ]);
});

test("guardedReadTypes takes the longest base", () => {
  const condition = "isinstance(v, Buy) and isinstance(v.leg, Limit)";
  // A conjunct's candidate keeps the meet's facts, so the `Buy` conjunct doesn't forget `Limit`.
  expect(reads("v.leg.price", condition, { v: DECISION })).toStrictEqual([[LIMIT, ["price"], "v.leg"]]);
});

test("guardedReadTypes without a fact for the read", () => {
  expect(reads("v", "isinstance(v, Buy)", { v: DECISION })).toStrictEqual([]);
  expect(reads("w.qty", "isinstance(v, Buy)", { v: DECISION })).toStrictEqual([]);
  expect(reads("vv.qty", "isinstance(v, Buy)", { v: DECISION })).toStrictEqual([]);
  expect(reads("v.qty", "n > 1", { v: DECISION })).toStrictEqual([]);
  // `isinstance(v, Buy) and n > 1` may be false through `n > 1`, so `v` keeps every member.
  expect(reads("v.qty", "not (isinstance(v, Buy) and n > 1)", { v: DECISION })).toStrictEqual([]);
});

test("guardedReadTypes keeps each conjunct's candidate", () => {
  // Two unrelated exact types lose their meet, but each still narrows the read.
  expect(reads("v.qty", "isinstance(v, Buy) and isinstance(v, Text)", { v: OBJECT })).toStrictEqual([
    [BUY, ["qty"], "v"],
    [TEXT, ["qty"], "v"],
  ]);
});

test("envReadType", () => {
  const facts: Env = new Map([
    ["v", new Members([BUY])],
    ["v.leg", new Members([LIMIT])],
  ]);
  expect(envReadType("v.leg.price", facts)).toStrictEqual([LIMIT, ["price"], "v.leg"]);
  expect(envReadType("v.qty", facts)).toStrictEqual([BUY, ["qty"], "v"]);
  expect(envReadType("v", facts)).toBeNull();
  expect(envReadType("w.qty", facts)).toBeNull();
  expect(envReadType("v.qty", new Map([["v", new Members([])]]))).toBeNull();
});

/** The guard each read in `condition` is checked under, with the bases typed by `declared`. */
function checked(
  condition: string,
  declared: Record<string, Type> = {},
  routing: Env | null = null,
): [string, Guard | null][] {
  return checkedRefs(parseCondition(condition), types(declared), REGISTRY, { routing });
}

test("checkedRefs keeps a guard some value satisfies", () => {
  expect(checked("isinstance(v, Buy) and v.qty > 0", { v: DECISION })).toStrictEqual([
    ["v", NOTHING],
    ["v.qty", new Holds(new IsinstanceCheck("v", "Buy"), true)],
  ]);
});

test("a read after a reported check is not checked", () => {
  expect(checked("isinstance(v, Buy) and v.action == 'hold' and v.qty > 0", { v: DECISION }).at(-1)).toStrictEqual([
    "v.qty",
    null,
  ]);
  expect(checked("v.action != 'biy' or v.qty > 0", { v: DECISION }).at(-1)).toStrictEqual(["v.qty", null]);
  expect(checked("v.action == 'zzz' and v.qty > 0", { v: DECISION }).at(-1)).toStrictEqual(["v.qty", null]);
  // A negated check the declared type always passes is reported, so what follows is dead.
  expect(checked("not isinstance(v, Decision) and v.qty > 0", { v: DECISION }).at(-1)).toStrictEqual([
    "v.qty",
    null,
  ]);
  const routing: Env = new Map([["v", new Members([BUY])]]);
  expect(checked("isinstance(v, Sell) and v.qty > 0", { v: DECISION }, routing).at(-1)).toStrictEqual([
    "v.qty",
    null,
  ]);
});

describe("a read that needs a reported check to hold is not checked", () => {
  const rows: [string, Type][] = [
    // No overlap: the check would narrow `v` to `Text`, a type it can never be.
    ["isinstance(v, Text) and v.qty > 0", DECISION],
    ["(isinstance(v, Text) or isinstance(v, Text)) and v.qty > 0", DECISION],
    // A negated check a non-union type always passes.
    ["not isinstance(v, Buy) and v.qty > 0", BUY],
    ["not isinstance(v, Decision) and v.qty > 0", BUY],
    // No overlap, on a record and on a union.
    ["isinstance(v, Hold) and v.qty > 0", BUY],
    ["isinstance(v, str) and v.qty > 0", DECISION],
    // A text that is no tag never equals the tag field.
    ["v.action == 'biy' and v.qty > 0", DECISION],
    ["not (v.action != 'biy') and v.qty > 0", DECISION],
  ];
  for (const [condition, declared] of rows) {
    test(condition, () => {
      expect(checked(condition, { v: declared }).at(-1)).toStrictEqual(["v.qty", null]);
    });
  }
});

test("a read that does not need a reported check is checked", () => {
  // A `!=` with a text that is no tag is always true, so the read after it runs.
  expect(checked("v.action != 'biy' and v.qty > 0", { v: DECISION }).at(-1)![1]).not.toBeNull();
  // The read runs when the reported check is false, as it always is.
  expect(checked("isinstance(v, Text) or v.qty > 0", { v: DECISION }).at(-1)![1]).not.toBeNull();
  // Reporting one occurrence of a check leaves another occurrence of it alone.
  const condition = "(isinstance(v, Buy) and v.action == 'hold') or (v.action == 'hold' and v.qty > 0)";
  expect(checked(condition, { v: DECISION }).at(-1)![1]).not.toBeNull();
});

test("a read after a check the known type decides is checked without it", () => {
  expect(checked("isinstance(v, Decision) or v.nosuch > 0", { v: DECISION }).at(-1)).toStrictEqual([
    "v.nosuch",
    NOTHING,
  ]);
  // A false check on a non-union base proves nothing, so its guard is kept.
  const [read, guard] = checked("isinstance(v, Buy) or v.qty > 0", { v: BUY }).at(-1)!;
  expect(guard).not.toBeNull();
  expect(guardedReadTypes(read, guard!, types({ v: BUY }), REGISTRY)).toStrictEqual([]);
  // The other checks before the read still narrow it.
  expect(
    checked("v.action == 'buy' or isinstance(v, Decision) or v.qty > 0", { v: DECISION }).at(-1),
  ).toStrictEqual(["v.qty", new Holds(new TagCheck("v", "action", "buy"), false)]);
  const routing: Env = new Map([["v", new Members([BUY])]]);
  expect(checked("isinstance(v, Buy) or v.qty > 0", { v: DECISION }, routing).at(-1)).toStrictEqual([
    "v.qty",
    NOTHING,
  ]);
  expect(checked("isinstance(v, Buy) or v.qty > 0", { v: DECISION }).at(-1)).toStrictEqual([
    "v.qty",
    new Holds(new IsinstanceCheck("v", "Buy"), false),
  ]);
  // A check the checks before it decide proves nothing either, so the read is checked under the
  // checks before it.
  expect(
    checked("isinstance(v, Buy) and (isinstance(v, Buy) or v.qty > 0)", { v: DECISION }).at(-1),
  ).toStrictEqual(["v.qty", new Holds(new IsinstanceCheck("v", "Buy"), true)]);
  const condition = "isinstance(v, Buy) or isinstance(v, Hold) or isinstance(v, Sell) or v.qty > 0";
  expect(checked(condition, { v: DECISION }).at(-1)).toStrictEqual([
    "v.qty",
    new AllOf([new Holds(new IsinstanceCheck("v", "Buy"), false), new Holds(new IsinstanceCheck("v", "Hold"), false)]),
  ]);
});

// --------------------------------------------------------------------------- //
// Impossible checks
// --------------------------------------------------------------------------- //

const MORE_REGISTRY = readTypedefs({ ...TYPEDEFS, MaybeText: "Optional(Text)", OptBuy: "Optional(Buy)" });

/** The impossible-check messages of `condition`, with the bases typed by `declared`. */
function impossible(
  condition: string,
  declared: Record<string, Type> = {},
  options: { registry?: TypeRegistry; routing?: Env } = {},
): string[] {
  const { registry = REGISTRY, routing } = options;
  const found = impossibleChecks(parseCondition(condition), types(declared), registry, { routing });
  return found.map(impossibleCheckMessage);
}

test("a check the checks before it rule out is impossible", () => {
  const found = impossibleChecks(
    parseCondition("isinstance(v, Buy) and v.action == 'hold'"),
    types({ v: DECISION }),
    REGISTRY,
  );
  expect(found.map((c) => [c.text, c.base, c.reason])).toEqual([['v.action == "hold"', "v", ImpossibleReason.CONTEXT]]);
  expect(impossibleCheckMessage(found[0]!)).toBe(
    '`v.action == "hold"` can never be true here: v is Buy, by the checks before it',
  );
  expect(impossible("not isinstance(v, Buy) or v.action == 'hold'", { v: DECISION })).toEqual([
    '`v.action == "hold"` can never be true here: v is Buy, by the checks before it',
  ]);
  expect(impossible("v.action != 'buy' and isinstance(v, Buy)", { v: DECISION })).toEqual([
    "`isinstance(v, Buy)` can never be true here: v is Hold | Sell, by the checks before it",
  ]);
});

test("a check the checks before it make always true says so", () => {
  expect(impossible("isinstance(v, Buy) and not isinstance(v, Buy)", { v: DECISION })).toEqual([
    "`not isinstance(v, Buy)` can never be true here: v is Buy, by the checks before it, " +
      "so `isinstance(v, Buy)` is always true",
  ]);
  expect(impossible("isinstance(v, Buy) and v.action != 'buy'", { v: DECISION })).toEqual([
    '`v.action != "buy"` can never be true here: v is Buy, by the checks before it, ' +
      'so `v.action == "buy"` is always true',
  ]);
});

test("a tag value no member has is reported", () => {
  const message =
    'compares v.action with "biy", which is not one of its tags (buy, hold, sell); did you mean "buy"?';
  expect(impossible("v.action == 'biy'", { v: DECISION })).toEqual([`\`v.action == "biy"\` ${message}`]);
  expect(impossible("v.action != 'biy'", { v: DECISION })).toEqual([`\`v.action != "biy"\` ${message}`]);
  expect(impossible("v.action == 'zzzz'", { v: DECISION })).toEqual([
    '`v.action == "zzzz"` compares v.action with "zzzz", which is not one of its tags (buy, hold, sell)',
  ]);
  // A field only `Buy` has is typed through the check before it.
  expect(impossible("v.action == 'buy' and v.leg.type == 'lmit'", { v: DECISION })).toEqual([
    '`v.leg.type == "lmit"` compares v.leg.type with "lmit", which is not one of its ' +
      'tags (limit, market); did you mean "limit"?',
  ]);
});

test("an isinstance the declared type rules out is impossible", () => {
  const message =
    "`isinstance(v, Text)` can never be true: v is declared Decision, and no Decision value fits Text";
  expect(impossible("isinstance(v, Text)", { v: DECISION })).toEqual([message]);
  expect(impossible("not not isinstance(v, Text)", { v: DECISION })).toEqual([message]);
  expect(impossible("not isinstance(v, Text)", { v: DECISION })).toEqual([]);
  // A missing value is checked as null, which a nullable type admits.
  expect(impossible("isinstance(v, MaybeText)", { v: DECISION }, { registry: MORE_REGISTRY })).toEqual([]);
  expect(impossible("isinstance(v, int)", { v: BOOL })).toEqual([
    "`isinstance(v, int)` can never be true: v is declared bool, and no bool value fits int",
  ]);
});

test("an isinstance on a nested base the type rules out is impossible", () => {
  expect(impossible("isinstance(v.leg, Text)", { v: BUY, "v.leg": t("Leg") })).toEqual([
    "`isinstance(v.leg, Text)` can never be true: v.leg is declared Leg, and no Leg value fits Text",
  ]);
  // `leg` is only on `Buy`, so its type comes from the check before it.
  expect(impossible("isinstance(v, Buy) and isinstance(v.leg, Text)", { v: DECISION })).toEqual([
    "`isinstance(v.leg, Text)` can never be true: v.leg is Leg here, " +
      "by the checks before it, and no Leg value fits Text",
  ]);
});

test("a negated isinstance the declared type always passes is impossible", () => {
  expect(impossible("not isinstance(v, Buy)", { v: BUY })).toEqual([
    "`not isinstance(v, Buy)` can never be true: v is declared Buy, so `isinstance(v, Buy)` is always true",
  ]);
  expect(impossible("not isinstance(v, BuyOrSell)", { v: BUY })).toEqual([
    "`not isinstance(v, BuyOrSell)` can never be true: v is declared Buy, " +
      "so `isinstance(v, BuyOrSell)` is always true",
  ]);
  expect(impossible("not isinstance(v, Decision)", { v: DECISION })).toEqual([
    "`not isinstance(v, Decision)` can never be true: v is declared Decision, " +
      "so `isinstance(v, Decision)` is always true",
  ]);
  expect(impossible("not isinstance(v, Buy)", { v: BUY.replace({ nullable: true }) })).toEqual([]);
  expect(impossible("isinstance(v, Buy)", { v: BUY })).toEqual([]);
});

test("a negated isinstance of a nullable typedef", () => {
  const nullableBuy = BUY.replace({ nullable: true });
  const expected = "so `isinstance(v, OptBuy)` is always true";
  expect(impossible("not isinstance(v, OptBuy)", { v: nullableBuy }, { registry: MORE_REGISTRY })).toEqual([
    `\`not isinstance(v, OptBuy)\` can never be true: v is declared Optional(Buy), ${expected}`,
  ]);
  expect(impossible("not isinstance(v, OptBuy)", { v: BUY }, { registry: MORE_REGISTRY })).toEqual([
    `\`not isinstance(v, OptBuy)\` can never be true: v is declared Buy, ${expected}`,
  ]);
});

test("possible checks are not reported", () => {
  expect(impossible("isinstance(v, Buy) or isinstance(v, Sell)", { v: DECISION })).toEqual([]);
  expect(impossible("isinstance(v, Buy) and v.action == 'buy'", { v: DECISION })).toEqual([]);
  expect(impossible("(v.action == 'biy') == true", { v: DECISION })).toEqual([]);
  expect(impossible("v.qty == 'x'", { v: DECISION })).toEqual([]);
  // An always-true check is no error on its own.
  expect(impossible("isinstance(v, Decision)", { v: DECISION })).toEqual([]);
  expect(impossible("isinstance(v, Decision) and v.qty > 0", { v: DECISION })).toEqual([]);
});

test("unproven bases and lost facts prove nothing impossible", () => {
  expect(impossible("isinstance(v, Buy) and v.action == 'hold'", { v: OBJECT })).toEqual([]);
  expect(impossible("isinstance(v, Buy) and v.action == 'hold'")).toEqual([]);
  expect(impossible("isinstance(v, Buy) and isinstance(v, Text)", { v: OBJECT })).toEqual([]);
  expect(impossible("isinstance(v, Buy) and isinstance(v, Text)")).toEqual([]);
  expect(impossible("isinstance(v, Nope)", { v: DECISION })).toEqual([]);
  expect(impossible("isinstance(v, Nope) and not isinstance(v, Nope)", { v: DECISION })).toEqual([]);

  const tree = parseCondition("isinstance(v, Text) and v.action == 'biy'");
  expect(impossibleChecks(tree, () => NOT_NARROWABLE, REGISTRY)).toEqual([]);
});

test("each impossible check is reported once and only first", () => {
  expect(impossible("v.action == 'biy' or v.action == 'biy'", { v: DECISION })).toEqual([
    '`v.action == "biy"` compares v.action with "biy", which is not one of its tags ' +
      '(buy, hold, sell); did you mean "buy"?',
  ]);
  // Once the checks before a literal can't all hold, it is not reported again.
  expect(
    impossible("isinstance(v, Buy) and v.action == 'hold' and v.action == 'sell'", { v: DECISION }),
  ).toEqual(['`v.action == "hold"` can never be true here: v is Buy, by the checks before it']);
});

test("code after an always-true check is not reported", () => {
  // The not-a-tag text is wrong whatever runs before it.
  expect(impossible("isinstance(v, Decision) or v.action == 'biy'", { v: DECISION })).toEqual([
    '`v.action == "biy"` compares v.action with "biy", which is not one of its tags ' +
      '(buy, hold, sell); did you mean "buy"?',
  ]);
  // A read after a check the declared type decides is checked by its site, unnarrowed.
  expect(impossible("isinstance(v, Decision) or v.nosuch > 0", { v: DECISION })).toEqual([]);
  expect(impossible("v.action == 'buy' or isinstance(v, Decision) or v.qty > w", { v: DECISION })).toEqual([]);
  expect(impossible("isinstance(v, Text) or isinstance(v, Decision) or v.x", { v: DECISION })).toEqual([
    "`isinstance(v, Text)` can never be true: v is declared Decision, and no Decision value fits Text",
  ]);
});

test("a check the routing rules out is impossible", () => {
  expect(impossible("v.action == 'hold'", { v: DECISION }, { routing: new Map([["v", new Members([BUY])]]) })).toEqual(
    ['`v.action == "hold"` can never be true here: v is Buy, by the case branch that routes this node'],
  );
  expect(
    impossible("v.action == 'buy'", { v: DECISION }, { routing: new Map([["v", new Members([BUY, SELL])]]) }),
  ).toEqual([]);
  expect(
    impossible(
      "not isinstance(v, Sell) and isinstance(v, Hold)",
      { v: DECISION },
      { routing: new Map([["v", new Members([BUY, SELL])]]) },
    ),
  ).toEqual([
    "`isinstance(v, Hold)` can never be true here: v is Buy | Sell, by the case branch that routes this node",
  ]);
  // A node the routing never runs gets no impossible checks.
  expect(impossible("v.action == 'hold'", { v: DECISION }, { routing: new Map([["v", new Members([])]]) })).toEqual(
    [],
  );
});

test("routing and the checks together use the checks' wording", () => {
  expect(
    impossible(
      "not isinstance(v, Buy) and v.action != 'sell'",
      { v: DECISION },
      { routing: new Map([["v", new Members([BUY, SELL])]]) },
    ),
  ).toEqual([
    '`v.action != "sell"` can never be true here: v is Sell, by the checks before it, ' +
      'so `v.action == "sell"` is always true',
  ]);
  expect(
    impossible("isinstance(v, Buy) or v.qty > 0", { v: DECISION }, { routing: new Map([["v", new Members([BUY])]]) }),
  ).toEqual([]);
});

// --------------------------------------------------------------------------- //
// Messages
// --------------------------------------------------------------------------- //

test("narrowedTypeLabel names members", () => {
  expect(narrowedTypeLabel(BUY, REGISTRY)).toBe("Buy");
  expect(narrowedTypeLabel(BUY_OR_SELL, REGISTRY)).toBe("Buy | Sell");
  expect(narrowedTypeLabel(BUY_OR_SELL.replace({ nullable: true }), REGISTRY)).toBe("Optional(Buy | Sell)");
  expect(narrowedTypeLabel(BUY.replace({ nullable: true }), REGISTRY)).toBe("Optional(Buy)");
  const anonymous = TEXT.replace({ fields: new Map([["note", Type.scalar(ValueKind.STRING)]]) });
  expect(narrowedTypeLabel(anonymous, REGISTRY)).toBe(canonicalTypeLabel(anonymous));
  expect(narrowedTypeLabel(t("SellOrWide"), REGISTRY)).toBe("Wide | Sell");
});

test("narrowedReadMessage", () => {
  expect(narrowedReadMessage("r.answr", "answr", "Done", "r", ["answer"])).toBe(
    "reference ${r.answr} reads field 'answr', which Done doesn't have; r is Done here, " +
      "by the checks before this read; did you mean 'answer'?",
  );
  expect(narrowedReadMessage("v.qty", "qty", "Hold", "v", ["action"])).toBe(
    "reference ${v.qty} reads field 'qty', which Hold doesn't have; v is Hold here, " +
      "by the checks before this read",
  );
});

test("isinstanceMembers keeps the shared members only when nothing else can pass", () => {
  expect(isinstanceMembers(DECISION, t("Rest"))).toStrictEqual([HOLD, SELL]);
  expect(isinstanceMembers(DECISION, BUY)).toStrictEqual([BUY]);
  expect(isinstanceMembers(DECISION, t("SellOrWide"))).toBeNull();
  expect(isinstanceMembers(DECISION, TEXT)).toBeNull();
  expect(isinstanceMembers(TEXT, TEXT)).toBeNull();
});

test("narrowedReadError names the narrowed type only for a field it lacks", () => {
  expect(narrowedReadError("v.qtty", [BUY, ["qtty"], "v"], "plain", REGISTRY)).toBe(
    "reference ${v.qtty} reads field 'qtty', which Buy doesn't have; v is Buy here, " +
      "by the checks before this read; did you mean 'qty'?",
  );
  expect(narrowedReadError("v.price", [BUY_OR_SELL, ["price"], "v"], "plain", REGISTRY)).toBe("plain");
  expect(narrowedReadError("v.nope", [BUY_OR_SELL, ["nope"], "v"], "plain", REGISTRY)).toBe(
    "reference ${v.nope} reads field 'nope', which Buy | Sell doesn't have; " +
      "v is Buy | Sell here, by the checks before this read",
  );
  expect(narrowedReadError("v.leg.prise", [BUY, ["leg", "prise"], "v"], "plain", REGISTRY)).toBe("plain");
  expect(narrowedReadError("v.x", [BOOL, ["x"], "v"], "plain", REGISTRY)).toBe("plain");
});

// --------------------------------------------------------------------------- //
// isinstance checks in a searched CASE
// --------------------------------------------------------------------------- //

/** A CASE `c` over `on` with one case per `[when, then]` pair. */
function caseOf(on: string | null, cases: readonly (readonly [string, string])[]): CaseDescriptor {
  return new CaseDescriptor({ id: "c", on, cases: cases.map(([when, then]) => ({ when, then })) });
}

// --------------------------------------------------------------------------- //
// Propagation fixtures
// --------------------------------------------------------------------------- //

/** A plain node descriptor with optional ordering lists. */
function node(nodeId: string, options: { dependsOn?: string[]; runsAfter?: string[] } = {}): NodeDescriptor {
  return new NodeDescriptor({ id: nodeId, ...options });
}

/** A CASE descriptor and the data and control edges its own build returns. */
function caseNode(
  caseId: string,
  on: string | null,
  cases: readonly (readonly [string, string])[],
  else_: string | null = null,
  options: { whenRanges?: readonly SourceRange[] } = {},
): [CaseDescriptor, Edge[]] {
  const desc = new CaseDescriptor({
    id: caseId,
    on,
    cases: cases.map(([when, then]) => ({ when, then })),
    else_,
    whenRanges: options.whenRanges ?? [],
  });
  return [desc, [...desc.build(new BuildContext({ registry: new Map() })).edges]];
}

/** One data edge from `src`'s output into `dst`'s input group. */
function data(src: string, dst: string, group = "x", optional = false): Edge {
  return new Edge(`${src}->${dst}:${group}`, src, dst, { inputGroup: group, optional });
}

type Item = NodeDescriptor | [CaseDescriptor, Edge[]];

/** Run the narrowing pass over hand-built nodes and edges. */
function compute(
  nodes: readonly Item[],
  edges: readonly Edge[],
  producers: ReadonlyMap<string, OutputContract>,
  inputs: ReadonlyMap<string, ValueContract> = new Map(),
): Narrowing {
  const descriptors = new Map<string, NodeDescriptor>();
  const allEdges = [...edges];
  for (const item of nodes) {
    const desc = Array.isArray(item) ? item[0] : item;
    if (Array.isArray(item)) allEdges.push(...item[1]);
    descriptors.set(desc.id, desc);
  }
  return computeNarrowing(descriptors, allEdges, producers, inputs, { registry: REGISTRY });
}

/** The type node `nodeId` sees for `producer`'s output. */
function viewType(narrowing: Narrowing, nodeId: string, producer = "d"): Type {
  return (narrowing.forNode(nodeId)[0].get(producer) as ValueContract).type;
}

/** `d` (a Decision) routed by `c` on its tag: buy -> b, sell -> s, else -> h. */
function branches(): Item[] {
  return [
    node("d"),
    caseNode(
      "c",
      "${d.output.action}",
      [
        ["buy", "b"],
        ["sell", "s"],
      ],
      "h",
    ),
    node("b"),
    node("s"),
    node("h"),
  ];
}

/** `d` producing a `contract` (default: a Decision with origins). */
const produced = (contract: OutputContract = decisionContract()) => new Map([["d", contract]]);

/** The type `target` sees for `d` under a searched CASE `c` over `cases`. */
function searchedView(
  cases: readonly (readonly [string, string])[],
  else_: string | null = null,
  typ: Type = DECISION,
  target = "b",
): Type {
  const nodes = [node("d"), caseNode("c", null, cases, else_), node("b"), node("s")];
  return viewType(compute(nodes, [], produced(new ValueContract(typ))), target);
}

/** Whether `a` and `b` are equal types; `expect(...).toBe(true)` reads it. */

// --------------------------------------------------------------------------- //
// Searched CASE views
// --------------------------------------------------------------------------- //

test("an isinstance case narrows its target to the member or sub-union", () => {
  expect(typeEquals(searchedView([["isinstance(d.output, Buy)", "b"]]), BUY)).toBe(true);
  expect(typeEquals(searchedView([["isinstance(d.output, BuyOrSell) and x", "b"]]), BUY_OR_SELL)).toBe(true);
});

describe("a case branch sees what its when proves", () => {
  test.each<[string, string]>([
    ["d.output.action == 'buy'", "Buy"],
    ["'buy' == d.output.action", "Buy"],
    ["d.output.action != 'hold'", "BuyOrSell"],
    ["not isinstance(d.output, Hold)", "BuyOrSell"],
    ["isinstance(d.output, Buy) or isinstance(d.output, Sell)", "BuyOrSell"],
    ["not (isinstance(d.output, Hold) or x > 1)", "BuyOrSell"],
  ])("%s", (when, expected) => {
    expect(typeEquals(searchedView([[when, "b"]]), t(expected))).toBe(true);
  });
});

test("a case branch under a check that may not hold is not narrowed", () => {
  expect(typeEquals(searchedView([["isinstance(d.output, Buy) or x > 1", "b"]]), DECISION)).toBe(true);
  expect(typeEquals(searchedView([["not (isinstance(d.output, Buy) and x > 1)", "b"]]), DECISION)).toBe(true);
});

/** The reads of searched CASE `c`'s `when` that some value reaches, with the type each sees for `d`. */
function whenReads(narrowing: Narrowing, when: string): [text: string, type: Type][] {
  return searchedWhenReads(narrowing, "c", parseCondition(when), REGISTRY).map((read) => [
    referenceText(read.node),
    (read.views[0].get("d") as ValueContract).type,
  ]);
}

test("a when: read after an impossible check is not checked", () => {
  const when = "isinstance(d.output, Buy) and d.output.action == 'hold' and d.output.qty > 0";
  const nodes = [node("d"), caseNode("c", null, [[when, "b"]]), node("b")];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  expect(whenReads(narrowing, when).map(([text]) => text)).toEqual(["d.output", "d.output.action"]);
});

test("a when: read after a check the type decides sees the case's view", () => {
  const when = "isinstance(d.output, Decision) or d.output.qty > 0";
  const nodes = [node("d"), caseNode("c", null, [[when, "b"]]), node("b")];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  const reads = whenReads(narrowing, when);
  expect(reads.map(([text]) => text)).toEqual(["d.output", "d.output.qty"]);
  expect(typeEquals(reads[1]![1], DECISION)).toBe(true);
});

test("an isinstance case on a non-union base gives the exact type", () => {
  const nodes = [node("d"), caseNode("c", null, [["isinstance(d.output, Text)", "b"]]), node("b")];
  const narrowing = compute(nodes, [], produced(new ValueContract(OBJECT)));
  expect(narrowing.environment("b")).toStrictEqual(new Map([["d.output", new Exact(TEXT)]]));
  expect(typeEquals(viewType(narrowing, "b"), TEXT)).toBe(true);
});

test("isinstance facts use the original base union", () => {
  // Under an outer `buy` branch, an inner `isinstance(d.output, Buy)` still names a member.
  const nodes = [
    node("d"),
    caseNode("o", "${d.output.action}", [["buy", "c"]], "h"),
    caseNode("c", null, [["isinstance(d.output, Buy)", "b"]]),
    node("b"),
    node("h"),
  ];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  expect(narrowing.environment("b")).toStrictEqual(new Map([["d.output", new Members([BUY])]]));
});

test("an isinstance of a type the base fits gives no fact", () => {
  const nodes = [
    node("d"),
    caseNode("c", null, [["isinstance(d.output, Decision) and isinstance(d.output, Buy)", "b"]]),
    node("b"),
  ];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  expect(narrowing.environment("b")).toStrictEqual(new Map([["d.output", new Members([BUY])]]));
});

test("two isinstance cases into one target join by union", () => {
  const cases = [
    ["isinstance(d.output, Buy)", "b"],
    ["isinstance(d.output, Sell)", "b"],
  ] as const;
  expect(typeEquals(searchedView(cases), BUY_OR_SELL)).toBe(true);
});

test("two isinstance cases on unrelated types into one target narrow to their union", () => {
  const obj = new ValueContract(OBJECT);
  const cases = [
    ["isinstance(d.output, Text)", "b"],
    ["isinstance(d.output, Buy)", "b"],
  ] as const;
  const nodes = [node("d"), caseNode("c", null, cases), node("b")];
  const narrowing = compute(nodes, [], produced(obj));
  const fact = narrowing.environment("b").get("d.output");
  expect(fact).toBeInstanceOf(Exact);
  expect(canonicalTypeLabel((fact as Exact).type)).toBe(canonicalTypeLabel(t("Union(Buy, Text)")));
});

test("a plain case or else into the target drops the fact", () => {
  const nodes = [
    node("d"),
    caseNode(
      "c",
      null,
      [
        ["isinstance(d.output, Buy)", "b"],
        ["x > 1", "b"],
      ],
      "s",
    ),
    node("b"),
    node("s"),
  ];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  expect(narrowing.environment("b")).toStrictEqual(new Map());
  expect(narrowing.environment("s")).toStrictEqual(new Map());
});

test("an unknown isinstance type gives no fact", () => {
  const nodes = [node("d"), caseNode("c", null, [["isinstance(d.output, Nope)", "b"]]), node("b")];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  expect(narrowing.environment("b")).toStrictEqual(new Map());
});

test("a guarded when: read gets the checked view", () => {
  const whens = [
    "isinstance(d.output, Buy) and d.output.qty > 5",
    "isinstance(d.output, Sell) and d.output.qty > 1",
    "d.output.action == 'hold' and isinstance(d.output, Hold)",
  ];
  const nodes = [
    node("d"),
    caseNode("c", null, [
      [whens[0]!, "b"],
      [whens[1]!, "s"],
      [whens[2]!, "s"],
    ]),
    node("b"),
    node("s"),
  ];
  const narrowing = compute(nodes, [], produced(new ValueContract(DECISION)));
  // Each read sees what the checks before it prove.
  expect(typeEquals(whenReads(narrowing, whens[0]!)[1]![1], BUY)).toBe(true);
  expect(typeEquals(whenReads(narrowing, whens[1]!)[1]![1], SELL)).toBe(true);
  // `d.output` and `d.output.action` are read unguarded: they see the CASE's own view.
  expect(typeEquals(whenReads(narrowing, whens[0]!)[0]![1], DECISION)).toBe(true);
  expect(typeEquals(whenReads(narrowing, whens[2]!)[0]![1], DECISION)).toBe(true);
});

// --------------------------------------------------------------------------- //
// Propagation
// --------------------------------------------------------------------------- //

test("an on case narrows each branch and else to the unlisted members", () => {
  // Each `when:` branch sees its member; `else:` sees the rest.
  const narrowing = compute(branches(), [], produced());

  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "s"), SELL)).toBe(true);
  expect(typeEquals(viewType(narrowing, "h"), HOLD)).toBe(true);
  expect(narrowing.environment("b")).toStrictEqual(new Map([["d.output", new Members([BUY])]]));
});

test("views keep origins and unnarrowed nodes get the same maps", () => {
  // A narrowed view keeps the producer's origins; other nodes see the inputs as-is.
  const contract = decisionContract();
  const producers = produced(contract);
  const inputs = new Map([["s", new ValueContract(Type.scalar(ValueKind.STRING))]]);
  const narrowing = compute(branches(), [], producers, inputs);

  const [view, viewInputs] = narrowing.forNode("b");
  expect((view.get("d") as ValueContract).origins).toStrictEqual(contract.origins);
  expect(viewInputs).toBe(inputs);
  const [plainProducers, plainInputs] = narrowing.forNode("d");
  expect(plainProducers).toBe(producers);
  expect(plainInputs).toBe(inputs);
  const [caseProducers, caseInputs] = narrowing.forNode("c");
  expect(caseProducers).toBe(producers);
  expect(caseInputs).toBe(inputs);
});

test("else keeps the base nullability and when branches drop it", () => {
  // A nullable base stays nullable under `else:` only.
  const narrowing = compute(branches(), [], produced(decisionContract(DECISION.replace({ nullable: true }))));

  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "h"), HOLD.replace({ nullable: true }))).toBe(true);
});

test("a when branch and else into one target join to every member", () => {
  // Routing `buy` and `else:` to one node leaves every member possible.
  const nodes = [node("d"), caseNode("c", "${d.output.action}", [["buy", "x"]], "x"), node("x")];
  const narrowing = compute(nodes, [], produced());

  expect(narrowing.environment("x")).toStrictEqual(new Map([["d.output", new Members([BUY, HOLD, SELL])]]));
  expect(typeEquals(viewType(narrowing, "x"), DECISION)).toBe(true);
});

test("a then target named default is narrowed like any node", () => {
  // A `then:` node named `default` sees its member; the name is not reserved.
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [
      ["buy", "b"],
      ["sell", "default"],
    ]),
    node("b"),
    node("default"),
  ];
  const narrowing = compute(nodes, [], produced());

  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "default"), SELL)).toBe(true);
});

test("a then target named default leaves the else target the unlisted members", () => {
  // With `then: default` and `else: h`, `h` still sees the unlisted member.
  const nodes = [
    node("d"),
    caseNode(
      "c",
      "${d.output.action}",
      [
        ["buy", "b"],
        ["sell", "default"],
      ],
      "h",
    ),
    node("b"),
    node("default"),
    node("h"),
  ];
  const narrowing = compute(nodes, [], produced());

  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "default"), SELL)).toBe(true);
  expect(typeEquals(viewType(narrowing, "h"), HOLD)).toBe(true);
});

test("else keeps nullability from a nullable path segment", () => {
  // A nullable record on the way to the base makes the `else:` members nullable.
  const holder = new Type({
    kind: ValueKind.OBJECT,
    fields: new Map([["dec", DECISION]]),
    required: new Set(["dec"]),
    nullable: true,
  });
  const nodes = [node("d"), caseNode("c", "${d.output.dec.action}", [["buy", "b"]], "h"), node("b"), node("h")];
  const narrowing = compute(nodes, [], produced(new ValueContract(holder)));

  expect(narrowing.environment("h")).toStrictEqual(new Map([["d.output.dec", new Members([HOLD, SELL], true)]]));
  const restOrNull = new Type({ kind: ValueKind.OBJECT, members: [HOLD, SELL], nullable: true });
  expect(typeEquals(viewType(narrowing, "h").fields!.get("dec")!, restOrNull)).toBe(true);
  expect(typeEquals(viewType(narrowing, "b").fields!.get("dec")!, BUY)).toBe(true);
});

test("control edges join by union and an edge without facts unconstrains", () => {
  // Two branches into one node give both members; a fact-free route removes the fact.
  const nodes = [
    node("d"),
    node("z"),
    caseNode("c", "${d.output.action}", [
      ["buy", "x"],
      ["sell", "x"],
      ["hold", "y"],
    ]),
    caseNode("g", null, [["z.output > 0", "y"]]),
    node("x"),
    node("y"),
  ];
  const narrowing = compute(nodes, [], produced());

  expect(typeEquals(viewType(narrowing, "x"), BUY_OR_SELL)).toBe(true);
  expect(narrowing.environment("y")).toStrictEqual(new Map());
  expect(typeEquals(viewType(narrowing, "y"), DECISION)).toBe(true);
});

test("a required data group joins its producers by union", () => {
  // A coalesce of the buy and sell branches sees both members.
  const edges = [data("b", "m", "v"), data("s", "m", "v"), data("b", "o", "v", true)];
  const narrowing = compute([...branches(), node("m"), node("o")], edges, produced());

  expect(typeEquals(viewType(narrowing, "m"), BUY_OR_SELL)).toBe(true);
  expect(narrowing.environment("o")).toStrictEqual(new Map());
});

test("depends_on carries the source environment and runs_after does not", () => {
  // A co-skipping ordering edge narrows; a pure-order edge does not.
  const nodes = [...branches(), node("n", { dependsOn: ["b"] }), node("r", { runsAfter: ["b"] })];
  const narrowing = compute(nodes, [], produced());

  expect(typeEquals(viewType(narrowing, "n"), BUY)).toBe(true);
  expect(narrowing.environment("r")).toStrictEqual(new Map());
});

test("contributions intersect", () => {
  // A data group from both branches and a dependency on one give that one.
  const edges = [data("b", "m", "v"), data("s", "m", "v")];
  const narrowing = compute([...branches(), node("m", { dependsOn: ["s"] })], edges, produced());

  expect(typeEquals(viewType(narrowing, "m"), SELL)).toBe(true);
});

test("two required groups from disjoint branches meet empty", () => {
  // An empty member set on a non-nullable base leaves the node unnarrowed.
  const edges = [data("b", "m", "u"), data("s", "m", "v")];
  const narrowing = compute([...branches(), node("m")], edges, produced());

  expect(narrowing.environment("m")).toStrictEqual(new Map([["d.output", new Members([])]]));
  expect(typeEquals(viewType(narrowing, "m"), DECISION)).toBe(true);
});

test("a nested case composes with its own environment", () => {
  // A CASE inside a branch narrows within that branch's members.
  const nodes = [
    node("d"),
    caseNode(
      "c",
      "${d.output.action}",
      [
        ["buy", "c2"],
        ["sell", "c2"],
      ],
      "h",
    ),
    caseNode("c2", "${d.output.action}", [["buy", "p"]], "q"),
    node("p"),
    node("q"),
    node("h"),
  ];
  const narrowing = compute(nodes, [], produced());

  expect(typeEquals(viewType(narrowing, "c2"), BUY_OR_SELL)).toBe(true);
  expect(typeEquals(viewType(narrowing, "p"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "q"), SELL)).toBe(true);
});

test("a contradictory nested case branch is empty", () => {
  // A sell branch inside the buy branch never runs, so it stays unnarrowed.
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [["buy", "c2"]], "h"),
    caseNode("c2", "${d.output.action}", [["sell", "z"]]),
    node("z"),
    node("h"),
  ];
  const narrowing = compute(nodes, [], produced());

  expect(narrowing.environment("z")).toStrictEqual(new Map([["d.output", new Members([])]]));
  expect(typeEquals(viewType(narrowing, "z"), DECISION)).toBe(true);
});

test("outer bases narrow before inner ones", () => {
  // Narrowing `d.output` to Buy lets a nested case narrow `d.output.leg`.
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [["buy", "c2"]], "h"),
    caseNode("c2", "${d.output.leg.type}", [["limit", "l"]]),
    node("l"),
    node("h"),
  ];
  const narrowing = compute(nodes, [], produced());

  const seen = viewType(narrowing, "l");
  expect(typeEquals(seen.fields!.get("leg")!, LIMIT)).toBe(true);
  expect(typeEquals(seen, BUY.replace({ fields: new Map(BUY.fields).set("leg", LIMIT) }))).toBe(true);
  expect((narrowing.forNode("l")[0].get("d") as ValueContract).origins).toStrictEqual(decisionContract().origins);
});

test("flow-input bases narrow the input view", () => {
  // An `on:` over `input.<name>.<tag>` narrows the flow-input contract.
  const inputs = new Map([["order", new ValueContract(DECISION)]]);
  const nodes = [caseNode("c", "${input.order.action}", [["hold", "w"]]), node("w")];
  const narrowing = compute(nodes, [], new Map(), inputs);

  const [producers, view] = narrowing.forNode("w");
  expect(producers).toStrictEqual(new Map());
  expect(typeEquals(view.get("order")!.type, HOLD)).toBe(true);
});

test("a partial-record producer narrows a proven field", () => {
  // A proven union field of a partial record narrows inside the record.
  const contract = new PartialRecordContract([
    ["dec", new ValueContract(DECISION)],
    ["raw", null],
  ]);
  const nodes = [node("d"), caseNode("c", "${d.output.dec.action}", [["sell", "s"]]), node("s")];
  const narrowing = compute(nodes, [], produced(contract));

  const expected = new PartialRecordContract([
    ["dec", new ValueContract(SELL)],
    ["raw", null],
  ]);
  expect(sameOutputContract(narrowing.forNode("s")[0].get("d")!, expected)).toBe(true);
});

test("bases that are not tagged unions give no facts", () => {
  // A non-union base, a non-tag field, or a computed `on:` narrows nothing.
  const producers = new Map<string, OutputContract>([
    ["d", decisionContract()],
    ["t", new ValueContract(TEXT)],
  ]);
  const nodes = [
    node("d"),
    node("t"),
    caseNode("c1", "${t.output.text}", [["hi", "a"]]),
    caseNode("c2", "${d.output.qty}", [["1", "b"]]),
    caseNode("c3", "${d.output.action:-hold}", [["buy", "e"]]),
    node("a"),
    node("b"),
    node("e"),
  ];
  const narrowing = compute(nodes, [], producers);

  for (const nodeId of ["a", "b", "e"]) {
    expect(narrowing.environment(nodeId)).toStrictEqual(new Map());
  }
});

// --------------------------------------------------------------------------- //
// Empty sets
// --------------------------------------------------------------------------- //

/** `d` routed by `c` on every tag to `b`, with a defensive `else: e`. */
function everyTag(): Item[] {
  return [
    node("d"),
    caseNode(
      "c",
      "${d.output.action}",
      [
        ["buy", "b"],
        ["hold", "b"],
        ["sell", "b"],
      ],
      "e",
    ),
    node("b"),
    node("e"),
  ];
}

test("a defensive else after every tag is empty and unnarrowed", () => {
  // `else:` after listing every tag never runs; a non-nullable base keeps its type.
  const narrowing = compute(everyTag(), [], produced());

  expect(narrowing.environment("e")).toStrictEqual(new Map([["d.output", new Members([])]]));
  expect(typeEquals(viewType(narrowing, "e"), DECISION)).toBe(true);
  expect(typeEquals(viewType(narrowing, "b"), DECISION)).toBe(true);
});

test("a defensive else over a nullable base sees None", () => {
  // `else:` after every tag on a nullable base can only see `None`.
  const narrowing = compute(everyTag(), [], produced(decisionContract(DECISION.replace({ nullable: true }))));

  expect(narrowing.environment("e")).toStrictEqual(new Map([["d.output", new Members([], true)]]));
  expect(viewType(narrowing, "e").kind).toBe(ValueKind.NONE);
});

test("a when value that is not a tag narrows its branch to nothing", () => {
  // Narrowing tolerates a typo'd tag: its branch gets an empty member set.
  const nodes = [node("d"), caseNode("c", "${d.output.action}", [["buyy", "b"]], "h"), node("b"), node("h")];
  const narrowing = compute(nodes, [], produced());

  expect(narrowing.environment("b")).toStrictEqual(new Map([["d.output", new Members([])]]));
});

/** The descriptors `compute` builds from `nodes`, by id. */
function descriptorsOf(nodes: readonly Item[]): Map<string, NodeDescriptor> {
  return new Map(nodes.map((item) => (Array.isArray(item) ? item[0] : item)).map((desc) => [desc.id, desc]));
}

test("a when value that is not a tag is a load error", () => {
  // A typo'd tag on a union base is rejected with the union's tags.
  const nodes = [node("d"), caseNode("c", "${d.output.action}", [["buyy", "b"]], "h"), node("b"), node("h")];
  const producers = produced();
  const narrowing = compute(nodes, [], producers);

  const message = loadError(() => checkCaseWhenValues(descriptorsOf(nodes), producers, new Map(), { narrowing }))
    .message;

  expect(message).toStartWith("case node 'c': `when: buyy` is not a tag of `on: ${d.output.action}` (");
  expect(message).toEndWith("); use one of: buy, hold, sell");
});

test("the tag error points at the when value", () => {
  // The error is located at the offending `when:` value's range.
  const ranges = [new SourceRange(5, 15, 5, 18), new SourceRange(7, 15, 7, 19)];
  const nodes = [
    node("d"),
    caseNode(
      "c",
      "${d.output.action}",
      [
        ["buy", "b"],
        ["sel", "s"],
      ],
      null,
      { whenRanges: ranges },
    ),
    node("b"),
    node("s"),
  ];
  const producers = produced();
  const narrowing = compute(nodes, [], producers);
  const diagnostics = new LoadDiagnostics("flow.yaml", "line\n".repeat(10));

  const error = loadError(() =>
    checkCaseWhenValues(descriptorsOf(nodes), producers, new Map(), { narrowing, diagnostics }),
  );

  expect(error.diagnostic.frames.at(-1)!.range).toEqual(ranges[1]!);
});

test("a tag error on a base only the branch view has", () => {
  // A member-only union field is checked against the union the branch sees.
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [["buy", "c2"]], "h"),
    caseNode("c2", "${d.output.leg.type}", [["limt", "l"]]),
    node("l"),
    node("h"),
  ];
  const producers = produced();
  const narrowing = compute(nodes, [], producers);

  const message = loadError(() => checkCaseWhenValues(descriptorsOf(nodes), producers, new Map(), { narrowing }))
    .message;

  expect(message).toStartWith("case node 'c2': `when: limt` is not a tag of `on: ${d.output.leg.type}` (");
  expect(message).toEndWith("); use one of: limit, market");
});

test("a when value the branch view rules out is a load error", () => {
  // `c2` runs only on `c`'s else, where `d` is a Hold or a Sell, so its `when: buy` is dead.
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [["buy", "b"]], "c2"),
    caseNode("c2", "${d.output.action}", [
      ["sell", "s"],
      ["buy", "b2"],
      ["hold", "h"],
    ]),
    node("b"),
    node("s"),
    node("b2"),
    node("h"),
  ];
  const producers = produced();
  const narrowing = compute(nodes, [], producers);

  const message = loadError(() => checkCaseWhenValues(descriptorsOf(nodes), producers, new Map(), { narrowing }))
    .message;

  expect(message).toStartWith(
    "case node 'c2': `when: buy` never matches: the branches that reach this case rule it out, so " +
      "`on: ${d.output.action}` is `",
  );
  expect(message).toEndWith("` here; remove it");
});

test("a when value the branch view keeps loads", () => {
  const nodes = [
    node("d"),
    caseNode("c", "${d.output.action}", [["buy", "b"]], "c2"),
    caseNode("c2", "${d.output.action}", [
      ["sell", "s"],
      ["hold", "h"],
    ]),
    node("b"),
    node("s"),
    node("h"),
  ];
  const producers = produced();
  const narrowing = compute(nodes, [], producers);

  expect(() => checkCaseWhenValues(descriptorsOf(nodes), producers, new Map(), { narrowing })).not.toThrow();
});

// --------------------------------------------------------------------------- //
// Cycles and unknown ids
// --------------------------------------------------------------------------- //

test("nodes Kahn cannot order stay unnarrowed", () => {
  // A branch target on a cycle, and what follows it, are reported unordered.
  const edges = [data("a", "k", "v"), data("k", "a", "w"), data("k", "after", "v")];
  const nodes = [...branches(), node("a", { dependsOn: ["b"] }), node("k"), node("after")];
  const narrowing = compute(nodes, edges, produced());

  expect(narrowing.unordered).toStrictEqual(new Set(["a", "k", "after"]));
  expect(typeEquals(viewType(narrowing, "a"), DECISION)).toBe(true);
  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
});

test("unknown ids are ignored", () => {
  // Edges and dependencies naming unknown nodes neither fail nor contribute.
  const edges = [data("ghost", "b", "v"), data("b", "nowhere", "v")];
  const nodes = [...branches(), node("n", { dependsOn: ["b", "ghost"] })];
  const narrowing = compute(nodes, edges, produced());

  expect(typeEquals(viewType(narrowing, "b"), BUY)).toBe(true);
  expect(typeEquals(viewType(narrowing, "n"), BUY)).toBe(true);
  expect(narrowing.unordered).toStrictEqual(new Set());
});

// --------------------------------------------------------------------------- //
// narrowContractAt
// --------------------------------------------------------------------------- //

test("narrowContractAt the root and a nested record field", () => {
  // The type at the path is replaced and every origin is kept.
  const contract = decisionContract();
  expect(sameOutputContract(narrowContractAt(contract, [], BUY), new ValueContract(BUY, contract.origins))).toBe(true);

  const buy = new ValueContract(BUY, contract.origins);
  const narrowed = narrowContractAt(buy, ["leg"], LIMIT) as ValueContract;
  expect(typeEquals(narrowed.type, BUY.replace({ fields: new Map(BUY.fields).set("leg", LIMIT) }))).toBe(true);
  expect(narrowed.origins).toStrictEqual(contract.origins);
});

test("narrowContractAt does not cross unions or missing fields", () => {
  // A path through a union, an absent field, or a scalar cannot be narrowed.
  const contract = decisionContract();
  expect(narrowContractAt(contract, ["leg"], LIMIT)).toBeNull();
  expect(narrowContractAt(new ValueContract(BUY), ["nope"], LIMIT)).toBeNull();
  expect(narrowContractAt(new ValueContract(BUY), ["qty", "x"], LIMIT)).toBeNull();
});

test("narrowContractAt inside a partial record", () => {
  // A proven field narrows in place; an opaque one cannot be narrowed by a path.
  const inner = new ValueContract(DECISION, new ContractOrigins({ default: ROOT }));
  const contract = new PartialRecordContract([
    ["dec", inner],
    ["raw", null],
  ]);

  const narrowed = narrowContractAt(contract, ["dec"], BUY);
  const expected = new PartialRecordContract([
    ["dec", new ValueContract(BUY, inner.origins)],
    ["raw", null],
  ]);
  expect(sameOutputContract(narrowed, expected)).toBe(true);
  expect(narrowContractAt(contract, ["raw", "x"], BUY)).toBeNull();
  expect(narrowContractAt(contract, ["missing"], BUY)).toBeNull();
});

test("narrowContractAt the root of a partial record rebases field origins", () => {
  // Replacing a whole partial record keeps each field's origins under its name.
  const inner = new ValueContract(DECISION, new ContractOrigins({ default: ROOT, entries: [[["qty"], QTY]] }));
  const contract = new PartialRecordContract([
    ["dec", inner],
    ["raw", null],
  ]);
  const record = new Type({
    kind: ValueKind.OBJECT,
    fields: new Map([
      ["dec", BUY],
      ["raw", Type.scalar(ValueKind.STRING)],
    ]),
    required: new Set(["dec", "raw"]),
  });

  const narrowed = narrowContractAt(contract, [], record);
  const expected = new ValueContract(
    record,
    new ContractOrigins({
      entries: [
        [["dec"], ROOT],
        [["dec", "qty"], QTY],
      ],
    }),
  );
  expect(sameOutputContract(narrowed, expected)).toBe(true);
});

// --------------------------------------------------------------------------- //
// Unknown check kinds
// --------------------------------------------------------------------------- //

/** A check kind no dispatch knows, as a new form would be before it is wired in. */
class OtherCheck {
  readonly base: string;

  constructor(base: string) {
    this.base = base;
    Object.freeze(this);
  }
}

describe("an unknown check kind fails loudly", () => {
  const other = new OtherCheck("v") as unknown as Check;
  const literal = new CheckLiteral(NOTHING, other, true, false);
  const reported = new ImpossibleCheck("x", "v", ImpossibleReason.CONTEXT);
  const sites: [string, () => unknown][] = [
    ["checkFact", () => checkFact(other, DECISION, true, REGISTRY)],
    ["checkText", () => checkText(other)],
    ["declaredImpossible", () => declaredImpossible(literal, DECISION, true, REGISTRY)],
    ["narrows", () => narrows(other, "v", [new ValueContract(DECISION)])],
    ["neverValue", () => neverValue(literal, reported)],
    ["unresolvedType", () => unresolvedType(new Holds(other, true), REGISTRY)],
  ];
  for (const [site, call] of sites) {
    test(site, () => {
      expect(call).toThrow(TypeError);
      expect(call).toThrow(/OtherCheck/);
    });
  }
});

// --------------------------------------------------------------------------- //
// Harvested conformance cases
// --------------------------------------------------------------------------- //

/** One harvested case whose message a narrowing call decides. */
interface NarrowingRow {
  /** The case, `group/name`. */
  id: string;
  /** The path from the document root to the condition. */
  at: (string | number)[];
  /** The site's prefix on the expected message (on its last line, for a multi-line one). */
  prefix: string;
  /** The declared type text of each base path the site types. */
  bases: Record<string, string>;
  /** The condition of the case branch that routes the site; for an `on:` route, its tag check. */
  routing?: string;
  /** The field read whose narrowed error the case pins; without it, the first impossible check. */
  read?: string;
}

/** A `BaseTypeOf` over `bases`: the longest declared prefix of a base, projected to the rest. */
function caseBaseTypeOf(bases: Record<string, string>, registry: TypeRegistry): BaseTypeOf {
  return (base) => {
    const parts = base.split(".");
    for (let cut = parts.length; cut > 0; cut--) {
      const text = bases[parts.slice(0, cut).join(".")];
      if (text === undefined) continue;
      const projected = projectOutputContract(new ValueContract(readType(text, registry)), parts.slice(cut));
      return isExactly(projected, ValueContract) ? projected.type : null;
    }
    return null;
  };
}

/** The narrowing text the site produces for `row`: its first impossible check, or its read's error. */
function producedText(row: NarrowingRow, condition: string, registry: TypeRegistry): string {
  const tree = parseCondition(condition);
  const baseTypeOf = caseBaseTypeOf(row.bases, registry);
  const routing: Env =
    row.routing === undefined ? new Map() : guardEnv(proves(parseCondition(row.routing), true), baseTypeOf, registry);
  if (row.read === undefined) {
    const found = impossibleChecks(tree, baseTypeOf, registry, { routing });
    expect(found.length).toBeGreaterThan(0);
    return impossibleCheckMessage(found[0]!);
  }
  const byRouting = row.routing !== undefined;
  let candidate: NarrowedRead | null | undefined;
  if (byRouting) {
    candidate = envReadType(row.read, routing);
  } else {
    const guard = checkedRefs(tree, baseTypeOf, registry, { routing }).find(([ref]) => ref === row.read)?.[1];
    expect(guard).toBeDefined();
    expect(guard).not.toBeNull();
    candidate = guardedReadTypes(row.read, guard!, baseTypeOf, registry)[0];
  }
  expect(candidate).toBeDefined();
  expect(candidate).not.toBeNull();
  return narrowedReadError(row.read, candidate!, "<unused>", registry, { byRouting });
}

/** Check that the case's message, or its last line, is the row's prefix plus the produced text. */
function runNarrowingRow(row: NarrowingRow): void {
  const { case_, document } = caseDocument(row.id);
  const registry = caseRegistry(document);
  const condition = cursorAt(document, row.at).value;
  expect(typeof condition).toBe("string");
  const produced = producedText(row, condition as string, registry);
  const expected = (case_["expect"] as Case)["load"] as Case;
  const message = (expected["diagnostics"] as Case[])[0]!["message"] as string;
  expect(message.split("\n").at(-1)).toBe(row.prefix + produced);
}

const LOOP_BUILD = "load-loop/engine_loop_build__";
const UNION_NARROWING = "load-types/compose_union_narrowing__";

test.each<NarrowingRow>([
  {
    id: `${LOOP_BUILD}predicate_isinstance_of_a_disjoint_type_is_rejected`,
    at: ["nodes", "ask", "until"],
    prefix: "loop node 'ask': `until:` ",
    bases: { r: "Done" },
  },
  {
    id: `${LOOP_BUILD}predicate_isinstance_ruled_out_by_an_earlier_check`,
    at: ["nodes", "ask", "until"],
    prefix: "loop node 'ask': `until:` ",
    bases: { r: "Step" },
  },
  {
    id: `${LOOP_BUILD}predicate_negated_isinstance_of_the_declared_type_is_rejected`,
    at: ["nodes", "ask", "until"],
    prefix: "loop node 'ask': `until:` ",
    bases: { r: "Done" },
  },
  {
    id: `${LOOP_BUILD}predicate_tag_comparison_with_a_non_tag`,
    at: ["nodes", "ask", "until"],
    prefix: "loop node 'ask': `until:` ",
    bases: { r: "Step" },
  },
  {
    id: `${UNION_NARROWING}a_misspelled_read_in_a_when_names_the_narrowed_type`,
    at: ["nodes", "route", "cases", 0, "when"],
    prefix: "  node 'route' cases[0].when from: ",
    bases: { "d.output": "Decision" },
    read: "d.output.limt",
  },
  {
    id: `${UNION_NARROWING}a_read_in_a_when_of_a_field_the_narrowed_members_lack`,
    at: ["nodes", "route", "cases", 0, "when"],
    prefix: "  node 'route' cases[0].when from: ",
    bases: { "d.output": "Decision" },
    read: "d.output.limit",
  },
  {
    id: `${UNION_NARROWING}a_when_read_narrowed_only_by_the_routing`,
    at: ["nodes", "inner", "cases", 0, "when"],
    prefix: "  node 'inner' cases[0].when from: ",
    bases: { "d.output": "Decision", "input.o": "Reply" },
    routing: 'd.output.action == "buy"',
    read: "d.output.nosuch",
  },
])("narrowing message: $id", runNarrowingRow);

// --------------------------------------------------------------------------- //
// Deep conditions
// --------------------------------------------------------------------------- //

/**
 * A flow whose CASE `route` routes on `inner` nested in `depth` levels of alternating `and`/`or`,
 * each level checking its own `Decision` input `x1`, `x2`, ...
 */
function deeplyNestedCaseFlow(inner: string, depth: number): string {
  let when = `(${inner})`;
  for (let i = 1; i <= depth; i++) {
    const check = i % 2 === 0 ? `input.x${i}.action == 'sell'` : `isinstance(input.x${i}, Buy)`;
    when = `(${when} ${i % 2 === 1 ? "and" : "or"} ${check})`;
  }
  const inputs = Array.from({ length: depth + 1 }, (_, i) => `  x${i}: !Decision\n`).join("");
  const typedefs = Object.entries(TYPEDEFS)
    .map(([name, def]) => `  ${name}: ${JSON.stringify(def)}\n`)
    .join("");
  return (
    `id: deep\nname: deep\ntypedefs:\n${typedefs}input:\n${inputs}nodes:\n` +
    `  route:\n    kind: case\n    cases:\n      - when: "${when}"\n        then: a\n    else: b\n` +
    `  a:\n    kind: code\n    code: |\n      return 1\n` +
    `  b:\n    kind: code\n    code: |\n      return 2\n` +
    "output: ${a.output | b.output}\n"
  );
}

test("a case condition with deeply alternating and/or nesting loads quickly, its facts kept", () => {
  // The guard's tree grows about 1.6x per level while `proves` keeps its graph linear; facts are
  // worked out once per sub-guard, so this takes milliseconds rather than minutes.
  const depth = 40;
  const start = performance.now();
  // Below the innermost `isinstance`, `qty` and `leg` (a field only `Buy` has) read as `Buy`.
  const valid = "isinstance(input.x0, Buy) and input.x0.qty > 0 and input.x0.leg.type == 'limit'";
  expect(assembleText(deeplyNestedCaseFlow(valid, depth)).flow.compiled.nodes.has("route")).toBe(true);
  // The innermost checks still rule out `sell`, and a narrowed read still names its type.
  const contradiction = "isinstance(input.x0, Buy) and input.x0.action == 'sell'";
  expect(loadError(() => assembleText(deeplyNestedCaseFlow(contradiction, depth))).message).toContain(
    "`input.x0.action == \"sell\"` can never be true here: input.x0 is Buy, by the checks before it",
  );
  const misread = "isinstance(input.x0, Buy) and input.x0.price > 0";
  expect(loadError(() => assembleText(deeplyNestedCaseFlow(misread, depth))).message).toContain(
    "reads field 'price', which Buy doesn't have",
  );
  expect(performance.now() - start).toBeLessThan(5000);
});

// --------------------------------------------------------------------------- //
// Dicts
// --------------------------------------------------------------------------- //

/** A flow whose CASE `route` routes on `when`, over a `dict(str, int)` input `d`. */
function dictCaseFlow(when: string): string {
  return (
    "id: dicts\nname: dicts\ntypedefs:\n  Rec: {a: int}\n  Scores: dict(str, int)\ninput:\n  d: !dict(str;int)\nnodes:\n" +
    `  route:\n    kind: case\n    cases:\n      - when: "${when}"\n        then: a\n    else: b\n` +
    "  a:\n    kind: code\n    code: |\n      return 1\n" +
    "  b:\n    kind: code\n    code: |\n      return 2\n" +
    "output: ${a.output | b.output}\n"
  );
}

test("an isinstance on a dict input is judged, not skipped as open", () => {
  expect(loadError(() => assembleText(dictCaseFlow("isinstance(input.d, int)"))).message).toContain(
    "`isinstance(input.d, int)` can never be true: input.d is declared dict(str,int), and no dict(str,int) " +
      "value fits int",
  );
  expect(assembleText(dictCaseFlow("isinstance(input.d, Rec)")).flow.compiled.nodes.has("route")).toBe(true);
});

test("a negated isinstance naming a dict's own type is always true", () => {
  expect(loadError(() => assembleText(dictCaseFlow("not isinstance(input.d, Scores)"))).message).toContain(
    "`not isinstance(input.d, Scores)` can never be true: input.d is declared dict(str,int), so " +
      "`isinstance(input.d, Scores)` is always true",
  );
});
