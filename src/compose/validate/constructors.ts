/**
 * Graph stage: reject `${T(...)}` constructor calls that can never succeed.
 *
 * A constructor `T(x)` checks the value of `x` against the `typedefs:` type `T`; the keyword form
 * `T(a=..., b=...)` builds a record from exactly the given fields and checks it. Most of what can
 * go wrong is visible in the call itself:
 *
 * - the call mixes keyword and positional arguments, or has several positional ones;
 * - the keyword form names a union (construct a member instead) or a type that is no record, a
 *   field `T` doesn't have, or leaves out a required field;
 * - `T` is an inbox type, which has no constructor;
 * - `T` is a memory type, which has none either;
 * - a field read on the result (`T(x).f`) names a field `T` can't have.
 *
 * `builtinFieldErrors` rejects a field read on a builtin whose result type is known
 * (`upper(x).f` reads a field of text), the same way, and `builtinArgumentErrors` an argument of a
 * kind the builtin never takes (`upper(n)` with `n` an int), and `subscriptErrors` a subscript of a
 * value that is no list or text (`r[0]` of a record) or a dict's key that is never text (`d[0]`,
 * `0 in d`), and `fieldReadErrors` a field read after a subscript or parentheses that the base's
 * type rules out (`xs[0].k` of a list of texts).
 *
 * Given the types of the references an expression reads, a positional argument or a keyword field
 * whose inferred type is disjoint from the declared one is an error too. A narrower or unproven
 * value loads and is left to the runtime check.
 *
 * Knows about: the type relation (`compile/validation`), expressions, the type system, the
 * field-read message (`nodes/contracts`), and compose helpers. Callers are the reference
 * validator, the pipeline's type-table pass and the condition checks (`conditions`).
 */

import { typeRelation } from "../../compile/validation.ts";
import { reprText } from "../../diagnostics.ts";
import {
  bindArguments,
  builtinArgumentError,
  builtinResultType,
  takesDictKeys,
  TEMPLATE_FNS,
  valueKinds,
} from "../../expr/builtins.ts";
import {
  argumentTypes,
  constructorShapeError,
  elementType,
  inferExprType,
  isNamedOperand,
  ISINSTANCE,
  splitReference,
  stepsText,
  stepsType,
  subscriptText,
} from "../../expr/expressions.ts";
import { callSuffixOf, type ExprNode, iterSubtreesTopdown, Token, Tree } from "../../expr/grammar.ts";
import { outputContractFieldError, ValueContract } from "../../nodes/contracts.ts";
import type { RefExpr, TypeRegistry } from "../../typesys/types.ts";
import { poolRootLength } from "../../typesys/pool.ts";
import {
  canonicalTypeLabel,
  isDictType,
  isInboxType,
  isListKind,
  isMemoryType,
  listKindForElement,
  Type,
  ValueKind,
} from "../../typesys/values.ts";
import { constructorTypeFn } from "../helpers/isinstance_types.ts";
import { directReferenceParts, literalType, type TypeFn } from "../../compile/output_contracts.ts";
import { typeItAdvice } from "./field_reads.ts";

/** Resolves a reference path to its proven type, or `null` when it is unknown. */
export type RefType = (path: string) => Type | null;

/**
 * Return why each constructor call in one parsed expression can never succeed.
 *
 * @param tree A parsed `${...}` interior or condition.
 * @param registry The flow's `typedefs:` registry; a callee outside it is no constructor and is
 *   reported elsewhere.
 * @param refType Resolves a reference path to its proven type. `null` (the default) checks only
 *   what the call itself shows.
 * @returns One message per problem, in source order.
 */
export function constructorErrors(tree: ExprNode, registry: TypeRegistry, refType: RefType | null = null): string[] {
  if (!(tree instanceof Tree)) return [];
  const typeFn = constructorTypeFn(registry);
  const errors: string[] = [];
  for (const node of iterSubtreesTopdown(tree)) {
    if (node.data !== "refcall") continue;
    const callSuffix = callSuffixOf(node);
    const name = String(node.children[0]);
    if (callSuffix === undefined || name === ISINSTANCE || TEMPLATE_FNS.has(name)) continue;
    const typ = typeFn(name);
    if (typ === null) continue;
    if (isInboxType(typ)) {
      // A handle names a top-level inbox; building one from a value would forge it.
      errors.push(`\`${name}\` is an inbox type; it has no constructor`);
      continue;
    }
    if (isMemoryType(typ)) {
      // Only the runner binds a memory; building one from a value would forge it.
      errors.push(`\`${name}\` is a memory type; it has no constructor`);
      continue;
    }
    const args = callSuffix.children as Tree[];
    const shapeError = constructorShapeError(name, callSuffix);
    if (shapeError !== null) {
      errors.push(shapeError);
      continue;
    }
    if (args.length === 1 && args[0]!.children.length === 1) {
      const error = valueError(name, typ, args[0]!.children[0]!, refType, typeFn);
      if (error !== null) errors.push(error);
    } else {
      errors.push(...recordErrors(name, typ, args, registry, refType, typeFn));
    }
    const error = resultFieldError(node, name, typ);
    if (error !== null) errors.push(error);
  }
  return errors;
}

/**
 * Return why each field read on a builtin call's result in one expression fails.
 *
 * The result type follows from the arguments' types where it depends on them (`values(d)` of a
 * dict); a builtin whose result type is unknown (`builtinResultType` gives `null`) is left
 * unchecked.
 *
 * @param tree A parsed `${...}` interior or condition.
 * @param refType Resolves a reference path to its proven type; `null` (the default) types only
 *   literals and what they build.
 * @param typeFn Resolves a constructor name to its type; `null` (the default) leaves them unknown.
 * @returns One message per field read the result type can't have, in source order.
 */
export function builtinFieldErrors(
  tree: ExprNode,
  refType: RefType | null = null,
  typeFn: TypeFn | null = null,
): string[] {
  if (!(tree instanceof Tree)) return [];
  const errors: string[] = [];
  for (const node of iterSubtreesTopdown(tree)) {
    if (node.data !== "refcall") continue;
    // A `${upper.f}` read of an input named `upper` is no call.
    const callSuffix = callSuffixOf(node);
    if (callSuffix === undefined) continue;
    const name = String(node.children[0]);
    const infer = (arg: ExprNode) => argumentType(arg, refType, typeFn ?? (() => null));
    const typ = builtinResultType(name, () => argumentTypes(name, callSuffix, infer));
    if (typ === null) continue;
    const error = resultFieldError(node, name, typ);
    if (error !== null) errors.push(error);
  }
  return errors;
}

/**
 * Return why each call to a shipped builtin in one expression can never succeed: an argument
 * whose type the parameter never takes (`builtinArgumentError`), such as `upper(n)` with `n` an
 * int, or a literal `null` where a value is needed. `len` takes a dict-typed operand, but not a
 * value only narrowed to a dict (`narrowedDictError`). An argument of unknown type is left to the
 * call.
 *
 * @param tree A parsed `${...}` interior or condition.
 * @param refType Resolves a reference path to its proven type, as narrowed at the site.
 * @param typeFn Resolves a constructor name to its type; `null` leaves them unknown.
 * @param declared Resolves a reference path to its declared, un-narrowed type, which alone decides
 *   what is a dict.
 * @param emptyIsAny Whether a value that holds nothing (`holdsNothing`) is of unknown kind, as in a
 *   condition: a check such as `x == null or len(x) > 0` guards it.
 * @returns One message per argument, in source order.
 */
export function builtinArgumentErrors(
  tree: ExprNode,
  refType: RefType,
  typeFn: TypeFn | null,
  declared: RefType,
  emptyIsAny = false,
): string[] {
  const errors: string[] = [];
  const typing = siteTyping(refType, declared, typeFn, emptyIsAny);
  visitScoped(tree, typing, (node, scope) => {
    const callSuffix = node.data === "refcall" ? callSuffixOf(node) : undefined;
    const name = String(node.children[0]);
    const fn = TEMPLATE_FNS.get(name);
    if (callSuffix === undefined || fn === undefined) return;
    const args = callSuffix.children as Tree[];
    const positional = args.filter((arg) => arg.children.length === 1).map((arg) => arg.children[0]!);
    const keywords = new Map(
      args.filter((arg) => arg.children.length === 2).map((arg) => [String(arg.children[0]), arg.children[1]!]),
    );
    // A call that doesn't bind is reported by `checkCalls`.
    const bound = bindArguments(fn, positional, keywords);
    if (typeof bound === "string") return;
    bound.forEach((arg, index) => {
      if (!(arg instanceof Tree || arg instanceof Token)) return;
      const typ = typing.typeOf(arg, scope);
      if (typ === null) return;
      const dict = typing.dictOf(arg, scope) !== null;
      const narrowedOnly = !dict && takesDictKeys(fn, index) ? narrowedDictError(arg, typ, scope) : null;
      const error = narrowedOnly ?? builtinArgumentError(name, index, typ, dict);
      if (error !== null) errors.push(error);
    });
  });
  return errors;
}

/**
 * Return why each subscript in one expression can never succeed: a base whose type is never a
 * list or a text (a record keeps its fields, read with a dot), or an index or slice bound whose
 * type is never an int. A dict-typed operand (`isDictOperand`, by its declared type) takes a key
 * instead, in `d[key]` and `key in d`, so a key whose type is never text is refused, and so is a
 * slice. A value only narrowed to a dict (`narrowedDictError`), or a dict not read by name, takes
 * no key. A part of unknown type is left to the evaluation.
 *
 * @param tree A parsed `${...}` interior or condition.
 * @param refType Resolves a reference path to its proven type, as narrowed at the site.
 * @param typeFn Resolves a constructor name to its type; `null` leaves them unknown.
 * @param declared Resolves a reference path to its declared, un-narrowed type, which alone decides
 *   what is a dict.
 * @param emptyIsAny As `builtinArgumentErrors`'.
 * @returns One message per problem, in source order.
 */
export function subscriptErrors(
  tree: ExprNode,
  refType: RefType,
  typeFn: TypeFn | null,
  declared: RefType,
  emptyIsAny = false,
): string[] {
  const errors: string[] = [];
  const typing = siteTyping(refType, declared, typeFn, emptyIsAny);
  visitScoped(tree, typing, (node, scope) => {
    const kindsOf = (part: ExprNode) => {
      if (part instanceof Tree && part.data === "omitted") return null;
      const typ = typing.typeOf(part, scope);
      return typ === null ? null : { kinds: valueKinds(typ), label: canonicalTypeLabel(typ) };
    };
    const keyError = (key: ExprNode) => {
      const found = kindsOf(key);
      if (found?.kinds && found.kinds.size > 0 && !found.kinds.has("str")) {
        errors.push(`a dict's keys are text; got ${found.label}`);
      }
    };
    if ((node.data === "compare_in" || node.data === "compare_notin") && typing.dictOf(node.children[2]!, scope)) {
      keyError(node.children[0]!);
    }
    if (node.data !== "subscript") return;
    const [base, part] = node.children as [ExprNode, Tree];
    const index = part.data === "index";
    const dict = typing.dictOf(base, scope);
    if (dict !== null) {
      if (index) keyError(part.children[0]!);
      else errors.push(`slicing takes a list or text, got ${canonicalTypeLabel(dict)}`);
      return;
    }
    const baseType = typing.typeOf(base, scope);
    const narrowedOnly = index ? narrowedDictError(base, baseType, scope) : null;
    if (narrowedOnly !== null) {
      errors.push(narrowedOnly);
      return;
    }
    const baseKinds = baseType === null ? null : valueKinds(baseType);
    if (baseKinds && baseKinds.size > 0 && !baseKinds.has("list") && !baseKinds.has("str")) {
      // A dict here isn't read by name, so it takes no key; a record keeps its fields.
      let hint = baseKinds.has("record") ? "; read a record's field with a dot, as in `r.name`" : "";
      if (isDictType(baseType)) hint = index ? '; read it by name, as in `d.x["a"]`' : "";
      const label = canonicalTypeLabel(baseType!);
      errors.push(`${index ? "indexing" : "slicing"} takes a list or text, got ${label}${hint}`);
      if (isDictType(baseType)) return;
    }
    const takes = index && typing.mayBeDict(base, scope) ? ["int", "bool", "str"] : ["int", "bool"];
    for (const bound of part.children) {
      const found = kindsOf(bound);
      if (found?.kinds && found.kinds.size > 0 && !takes.some((kind) => found.kinds!.has(kind))) {
        errors.push(`${index ? "an index takes" : "slice bounds take"} int, got ${found.label}`);
      }
    }
  });
  return errors;
}

/** The comprehension variables in scope at a node, by name: each one's type, and the list it iterates. */
interface Scope {
  /** The element type of each one's list, as narrowed at the site. */
  readonly vars: ReadonlyMap<string, Type | null>;
  /** The same, from the declared types, as run time types it. */
  readonly declared: ReadonlyMap<string, Type | null>;
  readonly iterables: ReadonlyMap<string, ExprNode>;
  /** Those whose list draws on a value that holds nothing (`Typing.drawsOnNothing`). */
  readonly drawn: ReadonlySet<string>;
}

const ANY = new Type({ kind: ValueKind.ANY, nullable: true });

const NO_VARS: Scope = { vars: new Map(), declared: new Map(), iterables: new Map(), drawn: new Set() };

/** How a site types an expression's parts in a scope: as narrowed there, and as declared. */
interface Typing {
  typeOf(node: ExprNode, scope: Scope): Type | null;
  declaredOf(node: ExprNode, scope: Scope): Type | null;
  /**
   * The declared dict type of a dict-typed operand (`isDictOperand`) whose value can't be a list or
   * a text, else `null`. Run time knows only the declared types, so narrowing never makes a value a
   * dict, nor a dict a record.
   */
  dictOf(node: ExprNode, scope: Scope): Type | null;
  /**
   * Whether `node` is a dict-typed operand whose value is of unknown kind: a union's field that
   * another member leaves untyped. Run time reads it as a dict when it is a record. So is one of
   * unknown kind that `drawsOnNothing`.
   */
  mayBeDict(node: ExprNode, scope: Scope): boolean;
  /**
   * Whether `node` is or has a value that holds nothing, or is a comprehension variable whose list
   * draws on one, at a site where such a value is of unknown kind.
   */
  drawsOnNothing(node: ExprNode, scope: Scope): boolean;
}

/** Whether a value of type `typ` is always null or an empty record, which tell nothing of a kind meant. */
function holdsNothing(typ: Type | null): boolean {
  return typ !== null && (typ.kind === ValueKind.NONE || typ.fields?.size === 0);
}

/** Whether a value of type `typ` holds nothing, or has a part that does, at any depth. */
function hasNothing(typ: Type | null): boolean {
  if (typ === null) return false;
  return holdsNothing(typ) || hasNothing(typ.element ?? null) || [...(typ.fields?.values() ?? [])].some(hasNothing);
}

/** Return `typ` with each part that holds nothing (`holdsNothing`) read as `Any`, at every depth. */
function nothingAsAny(typ: Type): Type {
  if (holdsNothing(typ)) return ANY;
  if (typ.element !== undefined) {
    const element = nothingAsAny(typ.element);
    return typ.replace({ kind: isListKind(typ.kind) ? listKindForElement(element) : typ.kind, element });
  }
  if (typ.fields === undefined) return typ;
  return typ.replace({ fields: new Map([...typ.fields].map(([name, field]) => [name, nothingAsAny(field)])) });
}

/**
 * The `Typing` of a site whose references `refType` types as narrowed and `declared` as declared.
 * With `emptyIsAny`, a value that holds nothing has an unknown type, but for a literal `null`.
 */
function siteTyping(refType: RefType, declared: RefType, typeFn: TypeFn | null, emptyIsAny: boolean): Typing {
  const fn = typeFn ?? (() => null);
  const known = (typ: Type | null) => (typ !== null && emptyIsAny ? nothingAsAny(typ) : typ);
  const typeOf = (node: ExprNode, scope: Scope) => {
    const typ = argumentType(node, (path) => known(refType(path)), fn, scope.vars);
    return node instanceof Tree ? known(typ) : typ;
  };
  const drawsOnNothing = (node: ExprNode, scope: Scope) => {
    if (!emptyIsAny || !(node instanceof Tree)) return false;
    if (node.data === "comp_var" && scope.drawn.has(String(node.children[0]))) return true;
    return hasNothing(argumentType(node, refType, fn, scope.vars));
  };
  const ofUnknownKind = (typ: Type | null) => typ === null || valueKinds(typ) === null;
  const declaredOf = (node: ExprNode, scope: Scope) => inferExprType(node, declared, fn, scope.declared);
  /** The declared dict type of a dict-typed operand, and the kinds its value may have; `null` when unknown. */
  const operand = (node: ExprNode, scope: Scope) => {
    const typ = isNamedOperand(node) ? declaredOf(node, scope) : null;
    if (!isDictType(typ)) return null;
    const narrowed = typeOf(node, scope);
    return { typ, kinds: narrowed && valueKinds(narrowed) };
  };
  return {
    typeOf,
    declaredOf,
    dictOf: (node, scope) => {
      const found = operand(node, scope);
      return found?.kinds && !found.kinds.has("list") && !found.kinds.has("str") ? found.typ : null;
    },
    mayBeDict: (node, scope) =>
      operand(node, scope)?.kinds === null ||
      (isNamedOperand(node) && drawsOnNothing(node, scope) && ofUnknownKind(typeOf(node, scope))),
    drawsOnNothing,
  };
}

/**
 * Call `visit` on each subtree of `tree` top down, with the comprehension variables in scope there,
 * as `inferExprType` scopes them: a `for` binds its variable to the element type of its list, read
 * in the scope before it.
 */
function visitScoped(
  tree: ExprNode,
  typing: Typing,
  visit: (node: Tree, scope: Scope) => void,
  scope: Scope = NO_VARS,
): void {
  if (!(tree instanceof Tree)) return;
  visit(tree, scope);
  if (tree.data !== "list_comp") {
    for (const child of tree.children) visitScoped(child, typing, visit, scope);
    return;
  }
  for (const clause of tree.children.slice(1) as Tree[]) {
    if (clause.data === "comp_if") {
      visitScoped(clause.children[0]!, typing, visit, scope);
      continue;
    }
    const [target, iterable] = clause.children as [Token, ExprNode];
    visitScoped(iterable, typing, visit, scope);
    const name = String(target);
    const outer = scope;
    const parts = iterable instanceof Tree ? [...iterSubtreesTopdown(iterable)] : [];
    const draws = parts.some((part) => typing.drawsOnNothing(part, outer));
    scope = {
      vars: new Map(scope.vars).set(name, elementType(typing.typeOf(iterable, scope))),
      declared: new Map(scope.declared).set(name, elementType(typing.declaredOf(iterable, scope))),
      iterables: new Map(scope.iterables).set(name, iterable),
      drawn: draws ? new Set([...scope.drawn, name]) : scope.drawn,
    };
  }
  visitScoped(tree.children[0]!, typing, visit, scope);
}

/**
 * Return why `node`, a reference or comprehension variable `narrowed` to a dict but not declared
 * one, takes no key or `len`: run time reads it as a record. `null` for any other operand.
 */
function narrowedDictError(node: ExprNode, narrowed: Type | null, scope: Scope): string | null {
  if (!isNamedOperand(node) || !isDictType(narrowed)) return null;
  const label = canonicalTypeLabel(narrowed.replace({ nullable: false }));
  const text = subscriptText(node);
  const { head, steps } = splitReference(node as Tree);
  let advice: string;
  if ((node as Tree).data === "comp_var" || text === "item") {
    // A comprehension variable, or a MAP's `item`, is typed by the list it iterates.
    const list = scope.iterables.get(head);
    const parts = list === undefined ? null : directReferenceParts(list);
    const iterable = parts && { path: parts.join("."), atRoot: poolRootLength(parts) === parts.length };
    advice = typeItAdvice(text, label, false, { variable: steps.length === 0, iterable });
  } else {
    const names = [head, ...steps.map((step) => step.name)];
    advice = typeItAdvice(text, label, poolRootLength(names) === names.length, { variable: false, iterable: null });
  }
  return `${text} is only narrowed to ${label}, and only a value declared a dict takes a key or len as one; ${advice}`;
}

/**
 * Return why each field read after a subscript or a parenthesized operand fails, given its base's
 * proven type: a `.` step on a value that may be null (write `?.`), or a field the type can't
 * have. A field only some union members have is left to the evaluation, since a check may have
 * narrowed the value.
 *
 * @param tree A parsed `${...}` interior or condition.
 * @param refType Resolves a reference path to its proven type; `null` (the default) types only
 *   literals and what they build.
 * @param typeFn Resolves a constructor name to its type; `null` (the default) leaves them unknown.
 * @returns One message per field read, in source order.
 */
export function fieldReadErrors(
  tree: ExprNode,
  refType: RefType | null = null,
  typeFn: TypeFn | null = null,
): string[] {
  if (!(tree instanceof Tree)) return [];
  const errors: string[] = [];
  for (const node of iterSubtreesTopdown(tree)) {
    if (node.data !== "field_read") continue;
    const base = node.children[0]!;
    const typ = argumentType(base, refType, typeFn ?? (() => null));
    if (typ === null) continue;
    const { steps } = splitReference(node);
    const text = subscriptText(base);
    const nullable = steps.findIndex((step, i) => {
      const receiver = stepsType(typ, steps.slice(0, i));
      return !step.optional && receiver !== null && (receiver.nullable || receiver.kind === ValueKind.NONE);
    });
    if (nullable >= 0) {
      const receiver = text + stepsText(steps.slice(0, nullable));
      const name = steps[nullable]!.name;
      const read = `\${${receiver}.${name}} reads field '${name}' of ${receiver}`;
      errors.push(`${read}, which may be null; write ${receiver}?.${name}`);
      continue;
    }
    const error = outputContractFieldError(
      new ValueContract(typ.replace({ nullable: false })),
      steps.map((step) => step.name),
      text + stepsText(steps),
      { partialUnionFields: true },
    );
    if (error !== null) errors.push(error);
  }
  return errors;
}

/** Return why the field reads trailing call `name(...)`, whose result is `typ`, fail. */
function resultFieldError(node: Tree, name: string, typ: Type): string | null {
  const { steps } = splitReference(node);
  if (steps.length === 0) return null;
  return outputContractFieldError(
    new ValueContract(typ),
    steps.map((step) => step.name),
    `${name}(...)` + stepsText(steps),
  );
}

/** Return why `T(x)`'s value can never be a `T`, else `null`. */
function valueError(name: string, typ: Type, arg: ExprNode, refType: RefType | null, typeFn: TypeFn): string | null {
  const inferred = argumentType(arg, refType, typeFn);
  if (inferred === null || typeRelation(inferred, typ) !== "disjoint") return null;
  return `${name}(...): the value is ${canonicalTypeLabel(inferred)}, which can never be a ${name}`;
}

/** Return why `T(a=..., b=...)` can never build a valid `T`. */
function recordErrors(
  name: string,
  typ: Type,
  args: readonly Tree[],
  registry: TypeRegistry,
  refType: RefType | null,
  typeFn: TypeFn,
): string[] {
  if (typ.members !== undefined) {
    const members = unionMemberNames(name, registry);
    const listed = members.length > 0 ? ` (${members.map((m) => `${m}(...)`).join(" or ")})` : "";
    return [`${name} is a union; construct a member${listed}, or check a value with ${name}(x)`];
  }
  if (typ.fields === undefined) {
    return [`${name} is not a record, so ${name}(...) takes one value to check, as in ${name}(x)`];
  }
  const given = new Map(args.map((arg) => [String(arg.children[0]), arg.children[1]!]));
  const errors: string[] = [];
  for (const fieldName of given.keys()) {
    if (!typ.fields.has(fieldName)) {
      errors.push(`${name} has no field ${reprText(fieldName)} (fields: ${[...typ.fields.keys()].join(", ")})`);
    }
  }
  const missing = [...typ.fields.keys()].filter(
    (fieldName) => (typ.required?.has(fieldName) ?? false) && !given.has(fieldName),
  );
  if (missing.length > 0) {
    const noun = missing.length === 1 ? "field" : "fields";
    errors.push(`${name}(...) is missing required ${noun} ` + missing.map((fieldName) => `\`${fieldName}\``).join(", "));
  }
  for (const [fieldName, value] of given) {
    const declared = typ.fields.get(fieldName);
    if (declared === undefined) continue;
    const inferred = argumentType(value, refType, typeFn);
    if (inferred !== null && typeRelation(inferred, declared) === "disjoint") {
      errors.push(
        `${name}(...) field ${reprText(fieldName)}: declared ${canonicalTypeLabel(declared)}, ` +
          `but the value is ${canonicalTypeLabel(inferred)}`,
      );
    }
  }
  return errors;
}

/**
 * Infer one argument's type, with the comprehension variables `vars` in scope; a literal has its
 * exact type, so a wrong one is disjoint.
 */
function argumentType(
  arg: ExprNode,
  refType: RefType | null,
  typeFn: TypeFn,
  vars: ReadonlyMap<string, Type | null> = new Map(),
): Type | null {
  // `INF` and `NULL` tokens are inferred like any other expression.
  if (arg instanceof Token && (arg.type === "STRING" || arg.type === "NUMBER" || arg.type === "BOOL")) {
    const text = arg.value;
    let value: unknown;
    if (arg.type === "STRING") value = text.slice(1, -1);
    // An int has no digit limit here, as `evalExpr` reads it.
    else if (arg.type === "NUMBER") value = text.includes(".") ? Number(text) : BigInt(text);
    else value = text.toLowerCase() === "true";
    return literalType(value);
  }
  return inferExprType(arg, refType ?? (() => null), typeFn, vars);
}

/** Return the member names a union typedef lists, or `[]` when they aren't all names. */
function unionMemberNames(name: string, registry: TypeRegistry): string[] {
  const definition = registry.get(name);
  if (definition?.kind !== "alias" || definition.target.kind !== "union") return [];
  const members = definition.target.members;
  if (!members.every((member): member is RefExpr => member.kind === "ref")) return [];
  return members.map((member) => member.name);
}
