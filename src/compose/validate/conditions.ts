/**
 * Graph stage: check the expressions of every condition and prompt, as the reference validator
 * checks a binding's: the builtin arguments, the subscripts, and the field reads after one of these.
 * The conditions are each searched `when:`, a LOOP's `while:` or `until:`, and the node and flow
 * asserts; the prompts, each span of an AGENT's prompts and of its steer `render:`.
 *
 * Some parts work on a null or a `[]` though the value's type rules them out: a subscript of null is
 * null, and `sum` of an empty list of texts is 0. And a type that load infers may leave out that the
 * value can be null, missing or `[]`. So such a part is checked only on a value that has a type the
 * flow writes and is surely there. Any other part fails on those values too, so there an inferred
 * type will do.
 *
 * It runs on the compiled flow, whose contracts, wiring and type tables are final, and types a
 * reference as run time does (`compile/declared_types`).
 *
 * Knows about: the expression checks (`constructors`), the prompt sites (`field_reads`), the run
 * time's declared types, which nodes may be skipped (`skips`), the AGENT, LOOP and CALL nodes, and
 * compose's load diagnostics.
 */

import { flowContracts, localTypes } from "../../compile/declared_types.ts";
import type { Flow } from "../../compile/model.ts";
import {
  bindingAlternatives,
  contractType,
  directReferencePath,
  projectOutputContract,
  referenceContract,
  type TypeFn,
} from "../../compile/output_contracts.ts";
import type { SourceRange } from "../../diagnostics.ts";
import type { ExprNode } from "../../expr/grammar.ts";
import { AgentNode, OUTPUT_INPUT_KEY, STEER_INBOX_KEY } from "../../nodes/agent/node.ts";
import { type Node, NodeKind } from "../../nodes/base.ts";
import { CallNode } from "../../nodes/call/node.ts";
import { ValueContract } from "../../nodes/contracts.ts";
import { LoopNode } from "../../nodes/loop/node.ts";
import type { TypeRegistry } from "../../typesys/types.ts";
import { joinedType, type Type, ValueKind } from "../../typesys/values.ts";
import type { LoadDiagnostics } from "../helpers/errors.ts";
import { expressionTrees } from "../helpers/isinstance_types.ts";
import type { BuildResult } from "../nodes/base.ts";
import {
  builtinArgumentErrors,
  builtinFieldErrors,
  constructorErrors,
  fieldReadErrors,
  type RefType,
  subscriptErrors,
} from "./constructors.ts";
import { type LocalSite, localSites, steerRender } from "./field_reads.ts";
import type { SkipModel } from "./skips.ts";

/**
 * One condition of a flow: a searched `when:`, a LOOP's `while:` or `until:`, or an assert; or one
 * span of an AGENT's prompts or of its steer `render:`.
 */
export interface Condition {
  readonly kind: "when" | "predicate" | "assert" | "prompt" | "render";
  /** The node that holds it; `null` for a flow assert. */
  readonly node: Node | null;
  /** The expression as written, parsed, with a flow assert's inputs read as `input.<name>`. */
  readonly tree: ExprNode;
  /** The site as an error names it. */
  readonly where: string;
  readonly range: SourceRange | null;
}

/** Whether a CASE may skip the node `producer` while the node `consumer` runs, or END for `null`. */
type MaySkip = (producer: string, consumer: string | null) => boolean;

/** Return each span of the prompts and the steer `render:` of `buildResults`' AGENT nodes. */
export function promptSpans(buildResults: ReadonlyMap<string, BuildResult>): Condition[] {
  return [...buildResults].flatMap(([nodeId, result]) => {
    const spans = (kind: "prompt" | "render", sites: readonly LocalSite[]): Condition[] =>
      sites.flatMap(([where, text, range]) =>
        expressionTrees(text).map((tree) => ({ kind, node: result.node, tree, where, range })),
      );
    const render = steerRender(nodeId, result);
    return [...spans("prompt", localSites(nodeId, result)), ...spans("render", render === null ? [] : [render])];
  });
}

/**
 * Reject a condition or prompt with a part that can never succeed.
 *
 * @param flow The compiled flow that holds the conditions.
 * @param conditions Its conditions, in the order they are checked.
 * @param options.skips Which nodes may be skipped while another, or END, runs.
 * @param options.registry The flow's typedefs.
 * @param options.typeFn Resolves a constructor name to its type.
 * @param options.diagnostics Factory for located load errors.
 * @throws LoadError at the first problem, as `<site>: <problem>`.
 */
export function checkConditions(
  flow: Flow,
  conditions: readonly Condition[],
  options: { skips: SkipModel; registry: TypeRegistry; typeFn: TypeFn; diagnostics: LoadDiagnostics },
): void {
  const { skips, registry, typeFn, diagnostics } = options;
  const answers = new Map<string, boolean>();
  // Each pair is searched once: the search is slow with many routes.
  const maySkip: MaySkip = (producer, consumer) => {
    const pair = JSON.stringify([producer, consumer]);
    const answer = answers.get(pair) ?? skips.maySkipWhileRunning([producer], consumer, true);
    answers.set(pair, answer);
    return answer;
  };
  for (const condition of conditions) {
    const { tree, where, range } = condition;
    const { typeOf, given } = referenceTypes(flow, condition, maySkip, typeFn);
    const [problem] = [
      ...constructorErrors(tree, registry),
      ...builtinFieldErrors(tree, typeOf, typeFn),
      ...builtinArgumentErrors(tree, typeOf, typeFn, typeOf, given),
      ...subscriptErrors(tree, typeOf, typeFn, typeOf, given),
      ...fieldReadErrors(tree, typeOf, typeFn, true),
    ];
    if (problem !== undefined) throw diagnostics.error(`${where}: ${problem}`, { range });
  }
}

/**
 * Return how `condition` reads a reference: its type, `null` when load can't tell the kind of its
 * values; and that type again when the value is `given`, of a type the flow writes: a flow input, a
 * CODE or AGENT node's output that no CASE may skip, an AGENT's variable, the event of a `render:`,
 * and a node's input that declares its type or is bound to one of these as it is.
 */
function referenceTypes(
  flow: Flow,
  { kind, node }: Condition,
  maySkip: MaySkip,
  typeFn: TypeFn,
): { typeOf: RefType; given: RefType } {
  const [producers, inputs] = flowContracts(flow);
  const declaresOutput = (at: Node | null | undefined) => at?.kind === NodeKind.CODE || at?.kind === NodeKind.AGENT;
  const givenInPool = (path: string): boolean => {
    const head = path.split(".")[0]!;
    if (head === "input") return true;
    return declaresOutput(flow.nodes.get(head)) && !maySkip(head, node?.id ?? null);
  };
  if (kind === "when" || node === null) {
    const typeOf: RefType = (path) => known(contractType(referenceContract(path, producers, inputs)));
    return { typeOf, given: (path) => (givenInPool(path) ? typeOf(path) : null) };
  }

  const types = localTypes(flow, node);
  /** The types of what the local `name` is bound to, and of what else the condition reads by that name. */
  const readTypes = (name: string): (Type | null)[] => {
    if (kind === "render") return [types.get(STEER_INBOX_KEY) ?? null];
    const variable = node instanceof AgentNode ? node.variables.find((each) => each.name === name) : undefined;
    if (variable !== undefined) return [contractType(variable.contract)];
    if (kind === "assert" && name === "output") return [types.get(name) ?? null];
    // A LOOP's first turn reads the seed, and its later ones what the body returned. `types` has the
    // body's type alone when the seed has none.
    if (node instanceof LoopNode) {
      const [seed] = bindingAlternatives(flow.wiring.get(node.id)?.get(name), producers, inputs, typeFn) ?? [];
      return [contractType(seed ?? null), node.carriedTypes().get(name) ?? null];
    }
    const bound = types.get(name === "output" ? OUTPUT_INPUT_KEY : name) ?? null;
    // The called flow evaluates an assert that reads `output`, on its own inputs.
    const called = node instanceof CallNode ? node.childInputs.filter((param) => param.name === name) : [];
    return [bound, ...called.map((param) => contractType(param.contract))];
  };
  const typeOf: RefType = (path) => {
    const [name, ...fields] = path.split(".") as [string, ...string[]];
    const typ = readTypes(name).reduce((one, other) => one && other && joinedType([one, other]));
    return known(typ && contractType(projectOutputContract(new ValueContract(typ), fields)));
  };
  const isGiven = (name: string): boolean => {
    if (kind === "render") return true;
    if (kind === "assert" && name === "output") return declaresOutput(node);
    const binding = flow.wiring.get(node.id)?.get(name);
    // An AGENT's variable has no binding.
    if (binding === undefined || binding.contract !== null) return true;
    const source = directReferencePath(binding);
    return source !== null && givenInPool(source);
  };
  return { typeOf, given: (path) => (isGiven(path.split(".")[0]!) ? typeOf(path) : null) };
}

/** Return `typ`, or `null` when a part of it holds nothing, so that a check may guard a read of another kind. */
function known(typ: Type | null): Type | null {
  return hasNothing(typ) ? null : typ;
}

/** Whether a value of type `typ` is always null or an empty record, or has a part that is, at any depth. */
function hasNothing(typ: Type | null): boolean {
  // Each type once, however often it stands in `typ`: a set gives the items added while it is read.
  const seen = new Set(typ === null ? [] : [typ]);
  for (const { kind, fields, element } of seen) {
    if (kind === ValueKind.NONE || fields?.size === 0) return true;
    for (const field of fields?.values() ?? []) seen.add(field);
    if (element !== undefined) seen.add(element);
  }
  return false;
}
