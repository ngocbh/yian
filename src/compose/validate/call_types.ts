/**
 * Graph-stage: the cross-flow type check for `call`/`map` bindings and `loop` seeds.
 *
 * A loader post-build pass (run after the flow's leaves and child signatures are assembled). Each
 * binding's source contract is resolved from its reference over the parent producer and
 * flow-input contracts (a MAP's `${item...}` from the element type of `over:`), then its type is
 * checked with `typesCompatible` against the child input's declared type (a LOOP's body input for
 * a seed, read as nullable where the LOOP's `while:` proves the seed not null, since that seed
 * never enters the body as null). A literal, a constant operand of a `:-`/`|` escape, or each
 * element of a literal `over:` list read through `${item...}`, is validated by value instead, as
 * the child's start validates it: a CALL/MAP/LOOP edge is not a flow boundary, so text is never
 * converted to a number or bool across it. Its range anchor is the call, map, or loop node's
 * transient Compose `BuildResult.fieldRanges` entry for `siteKey("field", "inputs")` (the coarse
 * `input:` mapping span).
 *
 * Knows about: `compile/validation` (the type comparator), `expr` (the binding-null analysis and
 * escape parsing), `compose/helpers` (shared output-contract inference, the `Any` source hint, YAML
 * 1.1 boolean words, load diagnostics and the text form of a literal), `compose/nodes/loop` (a LOOP
 * body's inputs as its seeds enter them, and its carried field types), and `nodes/binding` (the run
 * boundary's string conversion, named in a hint only).
 */

import { typesCompatible } from "../../compile/validation.ts";
import { reprText, type SourceRange } from "../../diagnostics.ts";
import { type ExprNode, Token, Tree } from "../../expr/grammar.ts";
import { kindName } from "../../expr/builtins.ts";
import {
  ExpressionError,
  evalExpr,
  exprRefs,
  MISSING_ROOT,
  type RefStep,
  referenceText,
  splitReference,
  surelyDeclaredAt,
} from "../../expr/index.ts";
import { bindingCoSkips, scanTemplate, Span } from "../../expr/template.ts";
import {
  Binding,
  bindingSource,
  isExactly,
  type OutputContract,
  Parameter,
  PartialRecordContract,
  ValueContract,
} from "../../nodes/contracts.ts";
import { coerceParam } from "../../nodes/binding.ts";
import type { LoopNode } from "../../nodes/loop/node.ts";
import { MapNode } from "../../nodes/map/node.ts";
import { YianTypeError } from "../../typesys/errors.ts";
import type { TypeRegistry } from "../../typesys/types.ts";
import {
  buildValueAs,
  canonicalTypeLabel,
  isDictType,
  isInboxType,
  isList,
  isMemoryType,
  isRecord,
  type Type,
  TypeCheckError,
  type Value,
} from "../../typesys/values.ts";
import { LoadDiagnostics, shownLiteral } from "../helpers/errors.ts";
import {
  assertExactContracts,
  contractType,
  directReferenceParts,
  itemContract,
  literalValue,
  NOT_LITERAL,
  projectOutputContract,
  referenceContract,
  resolveOutputBindingContract,
  type TypeFn,
} from "../../compile/output_contracts.ts";
import { anySourceHint, namedTypeLabel, suggestTag, unlikeTypeLabels, yamlQuoted } from "../helpers/tags.ts";
import { type FindEmptyKey, readingInput } from "../helpers/value_nesting.ts";
import { formerBooleanFix, valueFits } from "../helpers/yaml_words.ts";
import { type BuildResult, siteKey } from "../nodes/base.ts";
import { carriedFieldTypes, loopEntryInputs } from "../nodes/loop.ts";
import type { Narrowing } from "./narrowing.ts";

/**
 * Cross-flow type check for every `call`/`map` binding and `loop` seed (a loader pass).
 *
 * Each binding must fit the child input's declared type, read over the parent producer and
 * flow-input contracts as the node's `narrowing` view sees them when given: a reference by its
 * resolved contract under `typesCompatible` (a lone `${item...}` through the element type of a
 * proven `over:` list), a literal by value, and a `${ref :- fallback}`/`${ref :? message}` by its
 * de-nulled reference and its fallback. An unproven source, or an opaque or absent child input
 * (the reserved `over` key among them), stays lenient (skipped). Iterates the wiring (not the
 * params) so a mis-named binding still surfaces here when its child decl is absent rather than
 * being silently skipped. A LOOP's seeds are checked the same way against its body's inputs, read
 * as nullable at each path its `while:` proves not null (see `loopEntryInputs`); the error still
 * names the declared input. A seed only that relaxed reading admits must also fit the loop's
 * output, which the seeds are when the body never runs (see `breaksZeroIterationOutput`).
 *
 * @param buildResults Built nodes by id, with their transient ranges and labels.
 * @param producers Exact or partial node output contracts keyed by producer id.
 * @param flowInputs Exact flow input contracts keyed by input name.
 * @param flowWiring Final binding maps keyed by node id and parameter name.
 * @param options.narrowing The union narrowing each node reads against; `null` (the default)
 *   reads every node against the unchanged maps.
 * @param options.typeFn Types a `T(...)` constructor source as `T`.
 * @param options.registry The flow's typedefs, which spell the tag suggested for an `Any` source
 *   by a typedef name.
 * @param options.emptyKey Finds the error for an empty key in a record a binding writes out, thrown
 *   when the record's contract would name a field `""`.
 * @param options.diagnostics Factory for located load errors.
 * @throws TypeError when a producer contract is neither an exact `ValueContract` nor a
 *   `PartialRecordContract`, or a flow-input contract is not an exact `ValueContract`.
 * @throws LoadError when a binding can't fill its child input, located at the node's
 *   Compose-owned `input:` mapping range, else its authored node range.
 */
export function checkCallMapTypes(
  buildResults: ReadonlyMap<string, BuildResult>,
  producers: ReadonlyMap<string, OutputContract>,
  flowInputs: ReadonlyMap<string, ValueContract>,
  flowWiring: ReadonlyMap<string, ReadonlyMap<string, unknown>>,
  options: {
    narrowing?: Narrowing | null;
    typeFn?: TypeFn | null;
    registry?: TypeRegistry | null;
    emptyKey?: FindEmptyKey | null;
    diagnostics?: LoadDiagnostics | null;
  } = {},
): void {
  const { narrowing = null, typeFn = null, registry = null, emptyKey = null } = options;
  const diagnostics = options.diagnostics ?? new LoadDiagnostics();
  assertExactContracts(producers, flowInputs);
  for (const [nodeId, result] of buildResults) {
    const node = result.node;
    // CALL/MAP/LOOP carry `childInputs` to type-check against. A LOOP's seeds fill its body's
    // START like CALL arguments, so they get the same checks, except that a seed path its
    // `while:` proves not null never reaches the body when null, so the body input reads as
    // nullable there; `checkLoopTypeContract` also checks returned fields against the body
    // output. A leaf has no `childInputs`, and a zero-input child has none either, so skip.
    const childInputs = (node as { childInputs?: readonly Parameter[] }).childInputs;
    if (childInputs === undefined || childInputs.length === 0) continue;
    const kind = node.isLoop ? "loop" : node instanceof MapNode ? "map" : "call";
    const childDecls = new Map(childInputs.map((decl) => [decl.name, decl]));
    // A loop is recognised by `isLoop`, so a hand-built loop gets the relaxed
    // reading too.
    const entryDecls = node.isLoop
      ? new Map(loopEntryInputs(node as LoopNode).map((decl) => [decl.name, decl]))
      : childDecls;
    const [nodeProducers, nodeInputs] = narrowing !== null ? narrowing.forNode(nodeId) : [producers, flowInputs];
    const wiring = flowWiring.get(nodeId) ?? new Map<string, unknown>();
    const scope: Scope = {
      producers: nodeProducers,
      flowInputs: nodeInputs,
      item: itemContract(node, wiring, nodeProducers, nodeInputs),
      declared: { producers, flowInputs, item: itemContract(node, wiring, producers, flowInputs) },
      items: literalItems(result, wiring),
      typeFn,
      registry,
    };
    for (const [param, src] of wiring) {
      const decl = childDecls.get(param);
      // `over`, a name caught in build, or an opaque child input: lenient.
      if (decl === undefined || decl.contract === null) continue;
      const entry = entryDecls.get(param)!;
      const message = readingInput(nodeId, param, emptyKey, () => {
        const mismatch = bindingMismatch(src, entry, scope);
        if (entry === decl) return mismatch;
        const strict = bindingMismatch(src, decl, scope);
        // Name the declared input, which the body's start checks values against.
        if (mismatch !== null) return strict ?? mismatch;
        // When the `while:` is false on the seeds the body never runs and the loop outputs the
        // seeds as they are, so a seed only the `while:` admits must also fit the loop's output;
        // otherwise it is rejected as if there were no `while:`.
        const breaks = strict !== null && breaksZeroIterationOutput(node as LoopNode, src, decl, scope, producers, flowInputs);
        return breaks ? strict : null;
      });
      if (message !== null) {
        const range: SourceRange | null = result.fieldRanges.get(siteKey("field", "inputs")) ?? result.nodeRange;
        // An inline call's argument has a label naming it at its authored site.
        const subject =
          result.fieldLabels.get(`input ${reprText(param)}`) ||
          `${kind} node ${reprText(nodeId)}: binding ${reprText(param)}`;
        throw diagnostics.error(`${subject} — ${message()}`, { range });
      }
    }
  }
}

/**
 * Return whether a loop seed must be rejected because the body may never run.
 *
 * With no iteration the loop outputs its seeds, so a seed for a field the body returns must fit
 * that field's carried type, the body's own; a seed it can't be shown to fit is rejected. A field
 * the body never returns is output as its seed whatever the iteration count, so its seed is never
 * rejected here. A seed whose resolved source type does not fit is left to
 * `checkLoopTypeContract`, which rejects the same pair next and names the carried field.
 *
 * @param node The built loop node.
 * @param src The seed binding, raw or a `Binding`.
 * @param decl The body input the seed fills, with a declared contract.
 * @param scope What the node's bindings read.
 * @param producers Node output contracts by producer id, as `checkLoopTypeContract` reads them.
 * @param flowInputs Flow input contracts by name, as `checkLoopTypeContract` reads them.
 * @returns Whether the seed must be rejected with its strict seed error.
 */
function breaksZeroIterationOutput(
  node: LoopNode,
  src: unknown,
  decl: Parameter,
  scope: Scope,
  producers: ReadonlyMap<string, OutputContract>,
  flowInputs: ReadonlyMap<string, ValueContract>,
): boolean {
  const returned = node.returnedFields;
  if (returned !== null && !returned.includes(decl.name)) return false;
  const carried = carriedFieldTypes(node.outputContract).get(decl.name);
  if (carried === undefined) return true;
  const source = resolveOutputBindingContract(src, producers, flowInputs, { typeFn: scope.typeFn });
  if (isExactly(source, ValueContract) && !typesCompatible(source.type, carried)) {
    // Its error says the returned field must keep its carried type, which is why this seed
    // fails; the seed error would blame the body input the `while:` guards.
    return false;
  }
  const carriedDecl = decl.replace({ contract: new ValueContract(carried, decl.contract!.origins) });
  return bindingMismatch(src, carriedDecl, scope) !== null;
}

/**
 * Writes why a binding can't fill a child input. Only for an error: a loop's seed may be let through after it
 * is found, and a type's whole label can be very long.
 */
type Mismatch = () => string;

/** The contracts a node's references read: its producers', its flow inputs' and its `${item}`'s. */
type Views = Readonly<{
  /** Node output contracts by producer id. */
  producers: ReadonlyMap<string, OutputContract>;
  /** Flow input contracts by name. */
  flowInputs: ReadonlyMap<string, ValueContract>;
  /** The element contract `${item}` reads on a MAP over a proven list, else `null`. */
  item: ValueContract | null;
}>;

/** What a CALL/MAP/LOOP node's bindings read, for the load check: its views as narrowed there. */
type Scope = Views &
  Readonly<{
    /** The same views un-narrowed, as run time types a reference, which decide what is a dict. */
    declared: Views;
    /** The elements of a MAP's literal `over:` list, which `${item}` reads by value, else `null`. */
    items: readonly unknown[] | null;
    /** Types a `T(...)` constructor source as `T`. */
    typeFn: TypeFn | null;
    /** The flow's typedefs, which spell a suggested tag by a typedef name. */
    registry: TypeRegistry | null;
  }>;

/**
 * Return the elements of a MAP's literal `over:` list, else `null`.
 *
 * @param result The built node.
 * @param wiring The node's binding map.
 * @returns The literal list's elements, or `null` when the node has no item scope or its `over:`
 *   is not a literal list.
 */
function literalItems(result: BuildResult, wiring: ReadonlyMap<string, unknown>): readonly unknown[] | null {
  const key = result.node.itemSourceKey;
  if (key === null || !wiring.has(key)) return null;
  const over = literalValue(bindingSource(wiring.get(key)));
  return isList(over) ? over : null;
}

/**
 * Return why one binding can't fill the child input `decl`, else `null`.
 *
 * A literal is validated by value with no string conversion, as the child's start validates it:
 * `"2026-01-01"` fits a `date` input but `"3"` does not fit an `int` input. A lone `${item...}` or
 * dict key `${d[key]}`, a `${ref :- fallback}` or `${ref :? message}` over a reference or a dict
 * key, and a `|` coalesce are checked operand by operand (see `operandMismatch`). Any other source
 * is checked by its resolved contract. An Inbox input takes only an inbox of this flow (see
 * `inboxMismatch`), and a memory input only a memory of this flow of the same type (see
 * `memoryMismatch`).
 *
 * @param src The binding, raw or a `Binding`.
 * @param decl The child input, with a declared contract.
 * @param scope What the node's bindings read.
 * @returns The mismatch, without the node and binding names, or `null` when the binding fits or
 *   its type is unproven.
 */
function bindingMismatch(src: unknown, decl: Parameter, scope: Scope): Mismatch | null {
  if (isInboxType(decl.contract!.type)) return inboxMismatch(src, decl, scope);
  if (isMemoryType(decl.contract!.type)) return memoryMismatch(src, decl, scope);
  const source = bindingSource(src);
  const tagged = src instanceof Binding && src.contract !== null;
  if (!tagged) {
    const literal = literalValue(source);
    if (literal !== NOT_LITERAL) return valueMismatch("value", literal, decl);
  }
  const tree = tagged ? null : loneSpan(source);
  if (tree !== null) {
    const path = operandPath(tree);
    // A plain reference or a dict's `d[key]` is checked as an operand.
    const operand = (node: ExprNode) => operandPath(node) !== null || dictKeyType(node, scope) !== null;
    if (
      (path !== null && path.split(".")[0] === "item") ||
      dictKeyType(tree, scope) !== null ||
      (tree instanceof Tree &&
        (tree.data === "default_expr" || tree.data === "required_expr") &&
        operand(tree.children[0]!))
    ) {
      return operandMismatch(tree, decl, scope, { nonNull: false });
    }
    if (tree instanceof Tree && tree.data === "coalesce") {
      const message = operandMismatch(tree, decl, scope, { nonNull: false });
      if (message !== null) return message;
    }
  }
  // A nullable source is fine for a non-nullable child input only when the binding guarantees a
  // non-null value: a non-null literal operand (`${a | 5}`) or text around a span. A present null
  // shadows the child's own `default:` (defaults fill only omitted inputs, never a bound null), so
  // it doesn't cover a null. `!bindingCoSkips` is exactly that non-null guarantee.
  const dictKey = tree !== null && readsDictKey(tree, scope) ? "read" : null;
  return contractMismatch(
    resolveOutputBindingContract(src, scope.producers, scope.flowInputs, { typeFn: scope.typeFn }),
    decl,
    { nonNull: !bindingCoSkips(source), registry: scope.registry, dictKey },
  );
}

/**
 * Return why one binding can't fill the child's Inbox input `decl`, else `null`.
 *
 * Only an inbox input of this flow, read whole as a lone `${input.<name>}`, fills one, so no
 * literal can forge a handle; its element type must then fit the child's.
 *
 * @param src The binding, raw or a `Binding`.
 * @param decl The child's Inbox input.
 * @param scope What the node's bindings read.
 * @returns The mismatch, or `null` when the binding fits.
 */
function inboxMismatch(src: unknown, decl: Parameter, scope: Scope): Mismatch | null {
  const tree = src instanceof Binding && src.contract !== null ? null : loneSpan(bindingSource(src));
  const path = tree === null ? null : operandPath(tree);
  const parts = path === null ? [] : path.split(".");
  const contract =
    parts.length === 2 && parts[0] === "input" ? referenceContract(path!, scope.producers, scope.flowInputs) : null;
  if (!(isExactly(contract, ValueContract) && isInboxType(contract.type))) {
    return () =>
      `child expects ${reprText(canonicalTypeLabel(decl.contract!.type))}, an inbox; bind it to an Inbox ` +
      "input of this flow, as `${input.<name>}`";
  }
  return contractMismatch(contract, decl, { nonNull: false, registry: scope.registry });
}

/**
 * Return why one binding can't fill the child's memory input `decl`, else `null`.
 *
 * Only a memory input of this flow, read whole as a lone `${input.<name>}`, fills one, so no
 * literal can forge a memory; its type must then be the child's exactly: the same memory type and
 * item record, and not Optional unless the child's is.
 *
 * @param src The binding, raw or a `Binding`.
 * @param decl The child's memory input.
 * @param scope What the node's bindings read.
 * @returns The mismatch, or `null` when the binding fits.
 */
function memoryMismatch(src: unknown, decl: Parameter, scope: Scope): Mismatch | null {
  const tree = src instanceof Binding && src.contract !== null ? null : loneSpan(bindingSource(src));
  const path = tree === null ? null : operandPath(tree);
  const parts = path === null ? [] : path.split(".");
  const contract =
    parts.length === 2 && parts[0] === "input" ? referenceContract(path!, scope.producers, scope.flowInputs) : null;
  const registry = scope.registry ?? new Map();
  const expected = () => memoryLabel(decl.contract!.type, registry);
  if (!(isExactly(contract, ValueContract) && isMemoryType(contract.type))) {
    return () => `child expects \`${expected()}\`, a memory; pass a memory input of this flow, as \`\${input.<name>}\``;
  }
  if (typesCompatible(contract.type, decl.contract!.type)) return null;
  return () => `child expects \`${expected()}\`, got \`${memoryLabel(contract.type, registry)}\``;
}

/** Spell the memory type `typ` for a message, its item record by its typedef's name. */
function memoryLabel(typ: Type, registry: TypeRegistry): string {
  const item = typ.element === undefined ? "" : `(${namedTypeLabel(typ.element, registry)})`;
  const text = `${typ.memory}${item}`;
  return typ.nullable ? `Optional(${text})` : text;
}

/** Return the parsed expression of a source that is one whole `${...}`, else `null`. */
function loneSpan(source: unknown): ExprNode | null {
  if (typeof source !== "string") return null;
  let segments;
  try {
    segments = scanTemplate(source);
  } catch (error) {
    if (error instanceof ExpressionError) return null;
    throw error;
  }
  const only = segments.length === 1 ? segments[0] : undefined;
  return only instanceof Span ? only.tree : null;
}

/** Return the dotted path of a plain reference operand (`a.b`), else `null`. */
function operandPath(node: ExprNode): string | null {
  const parts = directReferenceParts(node);
  return parts === null ? null : parts.join(".");
}

/** Whether the plain reference `node` reads a dict's key on its way, a read that may be absent. */
function readsDictKey(node: ExprNode, scope: Scope): boolean {
  const parts = directReferenceParts(node);
  if (parts === null) return false;
  const fields = parts.slice(parts[0] === "item" ? 1 : 2);
  return fields.some((_, end) => isDictType(typeAfter(parts, end, scope)));
}

/**
 * The type `d[key]` reads, `Optional(V)`, when `d` is a plain reference declared a `dict(str, V)`;
 * else `null`. Narrowing doesn't make a dict, nor a dict a record, as run time reads neither.
 */
function dictKeyType(node: ExprNode, scope: Scope): Type | null {
  if (!(node instanceof Tree) || node.data !== "subscript" || (node.children[1] as Tree).data !== "index") return null;
  const parts = directReferenceParts(node.children[0]!);
  if (parts === null) return null;
  const root = contractType(rootContract(parts, scope.declared));
  const dict = surelyDeclaredAt(root, parts.slice(rootLength(parts)), typeAfter(parts, parts.length, scope));
  return isDictType(dict) ? dict.element.replace({ nullable: true }) : null;
}

/** How many names the root of the plain reference `parts` takes: `item` one, `input.<name>` or `<id>.output` two. */
function rootLength(parts: readonly string[]): number {
  return parts[0] === "item" ? 1 : 2;
}

/** The contract of the root of the plain reference `parts` in `views`, a MAP's item for `item`; `null` when unproven. */
function rootContract(parts: readonly string[], views: Views): OutputContract | null {
  if (parts[0] === "item") return views.item;
  return referenceContract(parts.slice(0, 2).join("."), views.producers, views.flowInputs);
}

/** The exact type the plain reference `parts` reads in `views` after its first `end` fields; `null` when unproven. */
function typeAfter(parts: readonly string[], end: number, views: Views): Type | null {
  const used = rootLength(parts);
  const root = rootContract(parts, views);
  const contract = root === null ? null : projectOutputContract(root, parts.slice(used, used + end));
  return isExactly(contract, ValueContract) ? contract.type : null;
}

/**
 * Return why one operand of a lone `${...}` can't fill `decl`, else `null`.
 *
 * A reference is checked by its contract (`item...` through the element type of `over:`, or each
 * element of a literal `over:` by value), and a dict's `d[key]` as `Optional(V)`, since the key may
 * be absent. `head :- fallback` checks `head` without its null, then `fallback`; `head :? message`
 * checks `head` without its null; `a | b | c` checks every operand but the last without its null. A
 * constant is checked by value. A computed operand is left to the child's start.
 *
 * @param node The parsed operand.
 * @param decl The child input, with a declared contract.
 * @param scope What the node's bindings read.
 * @param options.nonNull Whether a null from this operand falls through to another one, so only
 *   its non-null values reach the child.
 * @param options.fallback Whether the operand is what a `:-` or `|` falls back to (default `false`).
 * @returns The mismatch, or `null` when it fits or is unproven.
 */
function operandMismatch(
  node: ExprNode,
  decl: Parameter,
  scope: Scope,
  options: { nonNull: boolean; fallback?: boolean },
): Mismatch | null {
  const { nonNull, fallback = false } = options;
  if (operandPath(node) !== null) return referenceMismatch(node as Tree, decl, scope, { nonNull, fallback });
  const keyType = dictKeyType(node, scope);
  if (keyType !== null) {
    const dictKey = fallback ? "fallback" : "read";
    return contractMismatch(new ValueContract(keyType), decl, { nonNull, registry: scope.registry, dictKey });
  }
  if (node instanceof Tree && node.data === "default_expr") {
    const [head, last] = node.children as [ExprNode, ExprNode];
    return (
      operandMismatch(head, decl, scope, { nonNull: true }) ??
      operandMismatch(last, decl, scope, { nonNull, fallback: true })
    );
  }
  if (node instanceof Tree && node.data === "required_expr") {
    return operandMismatch(node.children[0]!, decl, scope, { nonNull: true });
  }
  if (node instanceof Tree && node.data === "coalesce") {
    const heads = node.children.slice(0, -1);
    for (const head of heads) {
      const message = operandMismatch(head, decl, scope, { nonNull: true });
      if (message !== null) return message;
    }
    return operandMismatch(node.children.at(-1)!, decl, scope, { nonNull, fallback: true });
  }
  if (exprRefs(node).length > 0) return null;
  let value: unknown;
  try {
    value = evalExpr(node, MISSING_ROOT);
  } catch (error) {
    if (error instanceof ExpressionError) return null; // a malformed constant fails when the binding is evaluated
    throw error;
  }
  if (value === null && nonNull) return null;
  // Only a single token was written as the value shown; a computed constant such as `2026-01-01`
  // (arithmetic here) gets no rewrite hint. A number or `inf` is shown as written (`1.50`, not
  // `1.5`; `inf`, not `Infinity`).
  const text = node instanceof Token && (node.type === "NUMBER" || node.type === "INF") ? node.value : null;
  return valueMismatch("default", value, decl, { hint: node instanceof Token, text });
}

/**
 * Return why the value one plain reference reads can't fill `decl`, else `null`.
 *
 * Over a literal `over:` list, each element is read as the run reads it, so an element the read
 * fails on (a missing field after `.`, a `.` step through null or through a value with no fields)
 * is a mismatch too.
 *
 * @param node The parsed reference.
 * @param decl The child input, with a declared contract.
 * @param scope What the node's bindings read.
 * @param options.nonNull Whether a null read here falls through to another operand.
 * @param options.fallback Whether the read is what a `:-` or `|` falls back to (default `false`).
 * @returns The mismatch, or `null` when it fits or is unproven.
 */
function referenceMismatch(
  node: Tree,
  decl: Parameter,
  scope: Scope,
  options: { nonNull: boolean; fallback?: boolean },
): Mismatch | null {
  const { nonNull, fallback = false } = options;
  const { head, steps } = splitReference(node);
  const fields = steps.map((step) => step.name);
  const dictKey = !readsDictKey(node, scope) ? null : fallback ? "fallback" : "read";
  if (head !== "item") {
    const contract = referenceContract([head, ...fields].join("."), scope.producers, scope.flowInputs);
    return contractMismatch(contract, decl, { nonNull, registry: scope.registry, dictKey });
  }
  if (scope.item !== null) {
    const contract = projectOutputContract(scope.item, fields);
    return contractMismatch(contract, decl, { nonNull, registry: scope.registry, dictKey });
  }
  for (const [index, element] of (scope.items ?? []).entries()) {
    const read = readElement(element, steps);
    if (typeof read === "string") {
      return () => `\${${referenceText(node)}} fails on element ${index} of over:, where ${read}`;
    }
    if (read.value === null && nonNull) continue;
    const message = valueMismatch("element", read.value, decl);
    if (message !== null) return message;
  }
  return null;
}

/**
 * Read `steps` from one element of a literal `over:` list as the run reads `item` there.
 *
 * @param element The element.
 * @param steps The reference's steps after `item`.
 * @returns The value read, or why the read fails (`item.a is null; ...`).
 */
function readElement(element: unknown, steps: readonly RefStep[]): { value: unknown } | string {
  let value = element;
  let shown = "item";
  for (const step of steps) {
    if (value === null) {
      // `?.` on null stops the read with null.
      if (step.optional) return { value: null };
      return `${shown} is null; write ${shown}?.${step.name} to read null instead`;
    }
    if (isRecord(value) && Object.hasOwn(value, step.name)) {
      value = value[step.name];
    } else if (isRecord(value) && step.optional) {
      value = null;
    } else if (isRecord(value)) {
      return (
        `${shown} has no field ${reprText(step.name)}; add it to every element, or write ` +
        `${shown}?.${step.name} to read null where it is missing`
      );
    } else {
      return `${shown} is ${kindName(value as Value)}, which has no fields`;
    }
    shown += (step.optional ? "?." : ".") + step.name;
  }
  return { value };
}

/**
 * Return why a source contract can't fill the child input `decl`, else `null`.
 *
 * An `Any` source gets advice to tag the binding or narrow it with `isinstance` when that can help
 * (see `anySourceHint`), and only to tag it when it is a dict's key, which no `case` narrows. A
 * dict's key that fails only for its null gets advice to default it or tag the binding, or, when it
 * is itself the fallback of a `:-` or `|`, to end with a fallback that can't be null.
 *
 * @param contract The source's resolved contract.
 * @param decl The child input, with a declared contract.
 * @param options.nonNull Whether the binding guarantees a non-null value, so a nullable source is
 *   compared without its null.
 * @param options.registry The flow's typedefs, which spell a suggested tag by a typedef name.
 * @param options.dictKey Whether the source reads a dict's key (`readsDictKey`), as the read
 *   itself or as the fallback of a `:-` or `|`; `null` (the default) when it doesn't.
 * @returns The mismatch, or `null` when it fits or is unproven (a `null` contract, or a whole
 *   partial record with no exact type).
 * @throws TypeError when `contract` is neither `null`, an exact `ValueContract` nor a
 *   `PartialRecordContract`.
 */
function contractMismatch(
  contract: OutputContract | null,
  decl: Parameter,
  options: { nonNull: boolean; registry?: TypeRegistry | null; dictKey?: "read" | "fallback" | null },
): Mismatch | null {
  const { nonNull, registry = null, dictKey = null } = options;
  if (contract === null || isExactly(contract, PartialRecordContract)) return null;
  if (!isExactly(contract, ValueContract)) {
    throw new YianTypeError("resolved source contract must be ValueContract, PartialRecordContract, or None");
  }
  const childType = decl.contract!.type;
  const proven = contract.type;
  const source = proven.nullable && !childType.nullable && nonNull ? proven.replace({ nullable: false }) : proven;
  if (typesCompatible(source, childType)) return null;
  return () => {
    const [expected, given] = unlikeTypeLabels(childType, source, registry);
    let message = `child expects ${reprText(expected)}, source is ${reprText(given)}`;
    const hint = anySourceHint(decl.name, source, childType, { registry, narrows: dictKey === null });
    if (hint !== null) message += `; ${hint}`;
    else if (dictKey !== null && source.nullable && typesCompatible(source.replace({ nullable: false }), childType)) {
      const tag = suggestTag(decl.name, childType, "${...}", { registry });
      const fix =
        dictKey === "fallback"
          ? "so the fallback may be null too: end with a fallback that can't be null"
          : "and a null check doesn't narrow it: write `:- <default>` after the read";
      message += `; a dict's key may be absent, ${fix}, or tag the slot (${tag}) to check it at runtime`;
    }
    return message;
  };
}

/**
 * Return why a literal can't fill the child input `decl`, else `null`.
 *
 * @param what What the literal is in the binding (`value`, `default`, or `element`).
 * @param value The literal.
 * @param decl The child input, with a declared contract.
 * @param options.hint Whether to suggest a rewrite; off for a computed constant, whose text is not
 *   one literal (default `true`).
 * @param options.text The literal as written, when it differs from how `shownLiteral` renders the
 *   value (default `null`).
 * @returns The mismatch, with a hint when rewriting the literal would fix it, or `null` when the
 *   value fits.
 */
function valueMismatch(
  what: string,
  value: unknown,
  decl: Parameter,
  options: { hint?: boolean; text?: string | null } = {},
): Mismatch | null {
  const { hint = true, text = null } = options;
  const childType = decl.contract!.type;
  try {
    buildValueAs(childType, value);
    return null;
  } catch (error) {
    if (!(error instanceof TypeCheckError)) throw error;
    return () => {
      let message =
        `child expects ${reprText(canonicalTypeLabel(childType))}, but the ${what} ` +
        `${text || shownLiteral(value)} does not fit`;
      if (error.path.length > 0) message += ` (${error.message})`;
      const suggestion = hint ? literalHint(value, decl, text, { yaml: what !== "default" }) : null;
      return suggestion === null ? message : `${message}; ${suggestion}`;
    };
  }
}

/**
 * Suggest how to rewrite a literal that doesn't fit `decl`, else `null`.
 *
 * A YAML 1.1 boolean spelling such as `yes` gets the `true`/`false` to write when a boolean fits.
 * Other text that a run boundary would convert to a finite number or a bool is written unquoted
 * instead. A value YAML read as a non-text scalar, a boolean or a number, is quoted when its text
 * would fit. Dates are text, so no hint quotes a date.
 *
 * @param value The literal that failed.
 * @param decl The child input, with a declared contract.
 * @param text The literal as written, if known.
 * @param options.yaml Whether YAML read the literal, rather than the `${...}` expression syntax;
 *   only a YAML literal gets the note on how YAML reads booleans.
 * @returns The hint, or `null` when rewriting the literal can't help.
 */
function literalHint(value: unknown, decl: Parameter, text: string | null, options: { yaml: boolean }): string | null {
  const childType = decl.contract!.type;
  const fix = formerBooleanFix(value, childType);
  if (fix !== null) return fix[1];
  if (typeof value === "string") {
    let candidate: unknown;
    try {
      candidate = coerceParam(decl.replace({ coerceStrings: true }), value);
    } catch (error) {
      // Text spelling a float past the double range, or an int the runtime refuses, fits no
      // number however it's written.
      if (error instanceof TypeCheckError) return null;
      throw error;
    }
    if (typeof candidate === "string" || !valueFits(childType, candidate)) return null;
    // The hint would spell infinity `Infinity`, which YAML reads as text.
    if (typeof candidate === "number" && !Number.isFinite(candidate)) return null;
    const written = shownLiteral(buildValueAs(childType, candidate).toObject());
    return `text is not converted between flows, so write ${written} without quotes`;
  }
  if (typeof value === "boolean") {
    if (!valueFits(childType, value ? "true" : "false")) return null;
    if (!options.yaml) return "quote it to keep it as text";
    return "quote it to keep it as text (YAML reads unquoted true/false as booleans)";
  }
  if (typeof value === "bigint" || typeof value === "number") {
    const written = text || shownLiteral(value);
    if (!valueFits(childType, written)) return null;
    return `quote it to keep it as text: ${yamlQuoted(written)}`;
  }
  return null;
}

