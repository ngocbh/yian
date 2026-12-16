/**
 * Graph stage: check the builtin arguments and subscripts of every condition, as the reference
 * validator checks a binding's: each searched `when:`, a LOOP's `while:` or `until:`, and the node
 * and flow asserts.
 *
 * A reference has the type run time reads it with (`compile/declared_types`), or a narrower one the
 * CASE routing its node proves. So a part is refused only when run time would refuse every value it
 * may have, and a value is a dict here exactly when it is one at run time. A value that is always
 * null, `[]` or `{}`, such as an option that is switched off, may be of any kind: a check that it
 * holds something guards its reads.
 *
 * It runs on the compiled flow, whose contracts, wiring and type tables are final: run time keeps
 * the types it derives from them.
 *
 * Knows about: the expression checks (`constructors`), the run time's declared types, the CASE
 * narrowing, the LOOP and CALL nodes, and compose's load diagnostics.
 */

import { localTypes, poolDeclaredTypes } from "../../compile/declared_types.ts";
import { Flow } from "../../compile/model.ts";
import { contractType, projectOutputContract, referenceContract, type TypeFn } from "../../compile/output_contracts.ts";
import type { SourceRange } from "../../diagnostics.ts";
import { type DeclaredTypes, exprRefs, localDeclared, surelyDeclaredAt } from "../../expr/expressions.ts";
import type { ExprNode } from "../../expr/grammar.ts";
import type { Node } from "../../nodes/base.ts";
import { CallNode } from "../../nodes/call/node.ts";
import { type Binding, type OutputContract, outputContractType, ValueTemplate } from "../../nodes/contracts.ts";
import { LoopNode } from "../../nodes/loop/node.ts";
import { poolRootLength } from "../../typesys/pool.ts";
import { isList, isRecord, Type, ValueKind } from "../../typesys/values.ts";
import type { LoadDiagnostics } from "../helpers/errors.ts";
import { builtinArgumentErrors, type RefType, subscriptErrors } from "./constructors.ts";
import type { Narrowing } from "./narrowing.ts";
import type { LocalInput } from "./typed_bindings.ts";

const NULL = Type.scalar(ValueKind.NONE);

/** One condition of a flow: a searched `when:`, a LOOP's `while:` or `until:`, or an assert. */
export interface Condition {
  readonly kind: "when" | "predicate" | "assert";
  /** The node that holds it; `null` for a flow assert. */
  readonly node: Node | null;
  /** The condition as written, parsed, with a flow assert's inputs read as `input.<name>`. */
  readonly tree: ExprNode;
  /** The site as an error names it. */
  readonly where: string;
  readonly range: SourceRange | null;
}

/** The types of a condition's references in one evaluation of it. */
interface Evaluation {
  /** A reference's type as narrowed at the site; `null` when the kinds of its values aren't known. */
  readonly refType: RefType;
  /** Its type as run time reads it, which alone decides what is a dict. */
  readonly declared: RefType;
}

/**
 * Reject a condition with a builtin argument or a subscript that can never succeed.
 *
 * @param flow The compiled flow that holds the conditions.
 * @param conditions Its conditions, in the order they are checked.
 * @param options.narrowing What each node may assume from the CASE branches that route it.
 * @param options.localContracts Each node's local input contracts, narrowed by that routing.
 * @param options.typeFn Resolves a constructor name to its type.
 * @param options.diagnostics Factory for located load errors.
 * @throws LoadError at the first problem, as `<site>: <problem>`.
 */
export function checkConditions(
  flow: Flow,
  conditions: readonly Condition[],
  options: {
    narrowing: Narrowing;
    localContracts: ReadonlyMap<string, ReadonlyMap<string, LocalInput>>;
    typeFn: TypeFn;
    diagnostics: LoadDiagnostics;
  },
): void {
  const { narrowing, localContracts, typeFn, diagnostics } = options;
  for (const condition of conditions) {
    const { tree, where, range } = condition;
    const [first, ...others] = evaluations(flow, condition, narrowing, localContracts).map(({ refType, declared }) => [
      ...builtinArgumentErrors(tree, refType, typeFn, declared, true),
      ...subscriptErrors(tree, refType, typeFn, declared, true),
    ]);
    const problem = first!.find((each) => others.every((problems) => problems.includes(each)));
    if (problem !== undefined) throw diagnostics.error(`${where}: ${problem}`, { range });
  }
}

/**
 * Return the types of `condition`'s references each way a run evaluates it: one, but for a LOOP's,
 * which its first turn reads on the seeds and the others on what the body returned.
 */
function evaluations(
  flow: Flow,
  { kind, node, tree }: Condition,
  narrowing: Narrowing,
  localContracts: ReadonlyMap<string, ReadonlyMap<string, LocalInput>>,
): Evaluation[] {
  if (kind === "when" || node === null) {
    const [producers, inputs] = node === null ? [narrowing.producers, narrowing.inputs] : narrowing.forNode(node.id);
    const refType: RefType = (path) => outputContractType(referenceContract(path, producers, inputs));
    return [evaluation(poolDeclaredTypes(flow), refType, poolRootLength)];
  }
  /** Whether `name` is the node's own output: in an assert only, so a LOOP may carry a field `output`. */
  const isResult = (name: string) => kind === "assert" && name === "output";
  /** Types a reference by the contract of its local. */
  const local = (contractOf: (name: string) => OutputContract | null): RefType => (path) => {
    const [name, ...fields] = path.split(".") as [string, ...string[]];
    const contract = isResult(name) ? node.outputContract : contractOf(name);
    return contract && contractType(projectOutputContract(contract, fields));
  };
  const declared = localDeclared(localTypes(flow, node));
  // A typed binding's declared contract is its first.
  const bound = (name: string) => localContracts.get(node.id)?.get(name)?.alternatives[0] ?? null;
  if (node instanceof LoopNode) {
    const carried = (name: string) => node.outputContract && projectOutputContract(node.outputContract, [name]);
    const carriedTypes = localDeclared(node.carriedTypes());
    const turn = evaluation((names) => (isResult(names[0]!) ? declared : carriedTypes)(names), local(carried));
    // An `until:` never tests the seeds.
    if (kind === "predicate" && node.predicateKind === "until") return [turn];
    // A null seed has the type of the value to come.
    const seed = (name: string) => {
      const contract = bound(name);
      return contractType(contract)?.kind === ValueKind.NONE ? carried(name) : contract;
    };
    const seeds = { refType: local(seed), declared: typesByPath(kind === "predicate" ? carriedTypes : declared) };
    return [seeds, turn];
  }
  const readsOutput = exprRefs(tree).some((path) => /^output(\.|$)/.test(path));
  if (node instanceof CallNode && node.child instanceof Flow && readsOutput) {
    // The called flow's END evaluates it, reading the inputs as the flow's START declares them.
    const { child, childInputs } = node;
    const called = poolDeclaredTypes(child);
    return [
      evaluation(
        (names) => called(names[0] === "output" ? [child.endId, ...names] : ["input", ...names]),
        local((name) => childInputs.find((param) => param.name === name)?.contract ?? null),
      ),
    ];
  }
  // Load has no type for an authored `[]`, which holds nothing.
  const own = local(bound);
  return [evaluation(declared, (path) => own(path) ?? (bindsEmptyList(flow.wiring.get(node.id), path) ? NULL : null))];
}

/**
 * Whether a node's `wiring` binds an authored `[]`, or a list of such lists, at `path`: the name of
 * an input, and fields in it.
 */
function bindsEmptyList(wiring: ReadonlyMap<string, Binding> | undefined, path: string): boolean {
  const [name, ...fields] = path.split(".") as [string, ...string[]];
  const source = wiring?.get(name)?.source;
  let value = source instanceof ValueTemplate ? source.value : source;
  for (const field of fields) value = isRecord(value) ? value[field] : undefined;
  const isEmpty = (item: unknown): boolean => isList(item) && item.every(isEmpty);
  return isEmpty(value);
}

/**
 * Return an evaluation whose references have the type `refType` gives, else their declared one,
 * which the value may lack: a field only some union members have. A field another member leaves
 * untyped has neither. A reference's root takes `rootLength` of its names, by default one.
 */
function evaluation(
  types: DeclaredTypes,
  refType: RefType,
  rootLength: (names: readonly string[]) => number = () => 1,
): Evaluation {
  const declared = typesByPath(types);
  const present = (path: string) => {
    const names = path.split(".");
    const used = rootLength(names);
    return surelyDeclaredAt(types(names.slice(0, used)), names.slice(used));
  };
  return { refType: (path) => refType(path) ?? present(path)?.replace({ nullable: true }) ?? null, declared };
}

/** Return `types` as a function of a reference's dotted path. */
function typesByPath(types: DeclaredTypes): RefType {
  return (path) => types(path.split("."));
}
