/**
 * Field-read checks of one condition or expression: the name checks of a read against its root's
 * contracts, narrowed by the checks before it, with the impossible-check report; and the nullable
 * field-read check, where a `.` step whose receiver may be null is a load error and a `?.` step is
 * not.
 *
 * A comprehension variable is a one-name root keyed by its binding occurrence (`m@12`, as
 * `condition_guards.ts` keys its reads), typed by the element type of its iterable, and narrowed
 * by the `if` clauses before its read. Messages print the variable's name, not its key.
 *
 * Knows about: `expr` (reference steps), `nodes/contracts` (the output-contract sum),
 * `compile/output_contracts` (the type a contract gives field reads), `typesys`, and the compose
 * peers `helpers/condition_guards` and `helpers/narrowing_facts`.
 */

import {
  contractType,
  directReferenceParts,
  directReferencePath,
  itemContract,
  projectOutputContract,
  referenceContract,
  type TypeFn,
} from "../../compile/output_contracts.ts";
import { END_ID, type FlowOutput } from "../../compile/model.ts";
import { reprText, type SourceRange } from "../../diagnostics.ts";
import {
  declaredAt,
  declaredExprType,
  elementType,
  ExpressionError,
  inferExprType,
  type RefStep,
  splitReference,
  stepsText,
} from "../../expr/expressions.ts";
import { bindingKey, type ExprNode, iterSubtreesTopdown, Token, Tree } from "../../expr/grammar.ts";
import {
  isExactly,
  type OutputContract,
  outputContractFieldError,
  sameOutputContract,
  ValueContract,
} from "../../nodes/contracts.ts";
import { tagSpelling, type TypeRegistry } from "../../typesys/types.ts";
import {
  fileFieldType,
  isDictType,
  isPlainObject,
  joinedType,
  Type,
  TypeCheckError,
  typeEquals,
  unionField,
  unionTagFields,
  ValueKind,
} from "../../typesys/values.ts";
import {
  type Check,
  type CheckLiteral,
  checkText,
  type Guard,
  guardedReads,
  guardedRefs,
  IsinstanceCheck,
  literalsInContext,
  literalText,
  NotNullCheck,
  proves,
  sameGuard,
  TagCheck,
  unknownCheck,
} from "../helpers/condition_guards.ts";
import {
  type BaseTypeOf,
  checkedRefs,
  candidateEnvs,
  type Env,
  factType,
  guardEnv,
  guardedReadTypes,
  ImpossibleCheck,
  impossibleCheckMessage,
  impossibleChecks,
  ImpossibleReason,
  NOT_NARROWABLE,
  type NarrowedRead,
  narrowedReadError,
  narrowedReadMessage,
  narrowedTypeLabel,
  type NotNarrowable,
  unresolvedType,
} from "../helpers/narrowing_facts.ts";
import { type CaseRead, caseReadsAsWritten } from "../desugar/case_outputs.ts";
import { bindingCoSkips, scanTemplate, Span } from "../../expr/template.ts";
import { Binding, bindingSource } from "../../nodes/contracts.ts";
import { AgentNode, isPromptText, STEER_INBOX_KEY } from "../../nodes/agent/node.ts";
import { LoopNode } from "../../nodes/loop/node.ts";
import { messagesKey, NEW_MESSAGES, poolRootLength } from "../../typesys/pool.ts";
import { LoadDiagnostics, locatedError } from "../helpers/errors.ts";
import { namedTypeLabel } from "../helpers/tags.ts";
import { bindingProducers } from "../edges/producers.ts";
import { type BuildResult, siteKey } from "../nodes/base.ts";
import { type Narrowing, parsedWhen } from "./narrowing.ts";
import { ARITHMETIC, bindingSite, type SearchedWhen, type SkipModel, stringSites } from "./skips.ts";
import { LocalInput, type ResolveOrigin } from "./typed_bindings.ts";

/** The code of a nullable field-read load error. */
export const NULLABLE_FIELD_READ = "expr.nullable_field_read";

/** One field-read error of a condition, without a site prefix, and its diagnostic code. */
export interface FieldReadError {
  readonly message: string;
  readonly code: string;
}

/** What a site knows of its reference roots. */
export interface ReadRoots {
  /**
   * A root's alternatives, the contracts it may have here (`null` for an unknown one);
   * `undefined` when the name is no root at this site. A read is an error only when every
   * alternative rejects it.
   */
  contracts(root: string): readonly (OutputContract | null)[] | undefined;
  /**
   * A root's un-narrowed contract (`null` when unknown, or when its alternatives differ);
   * `undefined` when the name is no root at this site.
   */
  baseContract(root: string): OutputContract | null | undefined;
  /** How many names a reference's root takes at this site: `poolRootLength`, or `() => 1`. */
  rootLength(names: readonly string[]): number;
  /** Whether the root may be null besides its type: a producer that may skip while the reader runs. */
  nullable(root: string): boolean;
  /** Why a root may be null, for the message. */
  why(root: string): string;
  /**
   * Whether the un-narrowed value `fields` below the root is untyped, so a type it is narrowed to
   * holds only at load.
   */
  untyped(root: string, fields: readonly string[]): boolean;
  /**
   * Whether the value `fields` below a comprehension variable is declared with a field `name`, though
   * it may be `untyped`, so that run time reads an absent one as null.
   */
  declares?(root: string, fields: readonly string[], name: string): boolean;
  /** The facts the CASE branch routing this site proves; `null` for none. */
  routing(): Env | null;
  /**
   * The list a comprehension variable iterates, when it is a reference: its path as written, and
   * whether it is a root of the site (else a field of one, or of another variable).
   */
  iterable?(root: string): { path: string; atRoot: boolean } | null;
}

/** Return whether `typ` is untyped for these rules: unknown, `Any`, or plain `object`. */
export function isUntyped(typ: Type | null): boolean {
  return typ === null || typ.kind === ValueKind.ANY || isPlainObject(typ);
}

/**
 * Return one message per read that steps `.` through a value that may be null, in source order,
 * without repeats.
 *
 * The root's receiver may be null when its type is `Optional` or `roots.nullable` says so; a later
 * step's receiver when the previous field is `Optional` or not required. Nullability an earlier
 * `?.` introduced doesn't count (TypeScript optional chains). A guard's narrowing lifts it.
 * Untyped receivers are never flagged, except a root that may be skipped: a `.` right after it is
 * flagged whatever the producer's type. An operand of arithmetic names the whole fix,
 * `(x?.k :- <default>)`, so the skipped-arithmetic check needn't add a second message; one already
 * inside a `:-` or `|` operand of arithmetic has its default and is told only `?.`. An untyped root
 * narrowed to `T` (by a guard or the CASE branch routing the site) needs `?.` for each field `T`
 * doesn't require. A read no value reaches (its guard can never hold) is not checked;
 * `checkImpossibleWhens` or the asserts' check reports the guard.
 *
 * A comprehension variable read checks as a root's (see the module doc).
 *
 * @param tree A parsed expression.
 * @param roots What the site knows of its roots.
 * @param registry The flow's typedefs.
 * @param typeFn Resolves a constructor name in a comprehension's iterable (default none).
 * @returns The messages without a site prefix.
 */
export function nullableReadErrors(
  tree: ExprNode,
  roots: ReadRoots,
  registry: TypeRegistry,
  typeFn: TypeFn | null = null,
): string[] {
  return [...new Set(nullableReads(tree, roots, registry, typeFn).map(([, error]) => error.message))];
}

/**
 * Return each problem of `nullableReadErrors` as `[the whole read as written, its error]`: a
 * nullable read (code `expr.nullable_field_read`), or a field the type an untyped value is
 * narrowed to doesn't have (code `compose.load`), which the name checks, stopping at the untyped
 * value, don't see.
 */
function nullableReads(
  tree: ExprNode,
  siteRoots: ReadRoots,
  registry: TypeRegistry,
  typeFn: TypeFn | null = null,
): [string, FieldReadError][] {
  const roots = withVariables(tree, siteRoots, typeFn, registry);
  const messages: [string, FieldReadError][] = [];
  const operands = arithmeticOperands(tree);
  // What `checkedRefs` gives under each root's alternative, index-aligned with `guardedReads`.
  const checkedOf = new Map<string, (readonly [string, Guard | null][])[]>();
  for (const [index, { node, path }] of guardedReads(tree).entries()) {
    const { head, steps } = splitReference(node);
    const key = path.split(".")[0]!;
    const used = isVariableKey(key) ? 1 : roots.rootLength([head, ...steps.map((step) => step.name)]);
    const rest = steps.slice(used - 1);
    if (rest.length === 0) continue;
    const root = isVariableKey(key) ? key : [head, ...steps.slice(0, used - 1).map((step) => step.name)].join(".");
    const alternatives = roots.contracts(root);
    if (alternatives === undefined) continue;
    const read: Read = {
      root,
      rootText: head + stepsText(steps.slice(0, used - 1)),
      rest,
      fix: operands.get(node) ?? "either",
    };
    let first: FieldReadError | null = null;
    let accepted = alternatives.length === 0;
    if (!checkedOf.has(root)) checkedOf.set(root, []);
    const nullable = roots.nullable(root);
    for (const [which, contract] of alternatives.entries()) {
      // An opaque root walks as `Any`: untyped, unless a guard narrows it or it may be skipped.
      const chosen = contract ?? new ValueContract(Type.scalar(ValueKind.ANY));
      const baseTypeOf = rootBaseType(new Map([[root, chosen]]), nullable ? new Set([root]) : new Set());
      const checked = (checkedOf.get(root)![which] ??= checkedRefs(tree, baseTypeOf, registry, {
        routing: roots.routing(),
      }));
      const guard = checked[index]![1];
      if (guard === null) {
        // Reached by no value under this alternative: the impossible-check report explains it.
        accepted = true;
        break;
      }
      const error = alternativeError(read, chosen, candidateEnvs(guard, baseTypeOf, registry), roots, registry);
      if (error === null) {
        accepted = true;
        break;
      }
      first ??= error;
    }
    if (!accepted && first !== null) messages.push([head + stepsText(steps), first]);
  }
  return messages;
}

/** One read split at its root: the root's flat path, the root as written, and the steps after it. */
interface Read {
  readonly root: string;
  readonly rootText: string;
  readonly rest: readonly RefStep[];
  /** The fix the message names (`ReadFix`). */
  readonly fix: ReadFix;
}

/**
 * The fix a nullable read's message names: `default` for a direct operand of arithmetic, which
 * needs `(x?.k :- <default>)`, as does a part of a `:- null` operand; `optional` for a part of
 * another `:-` or `|` operand of arithmetic, which has its default already and needs only `?.`;
 * `either` for any other read, `?.` or a null check.
 */
type ReadFix = "default" | "optional" | "either";

/**
 * Return the refcalls in arithmetic with their fix: direct operands (parentheses make no node), the
 * branches of a conditional operand, and the parts of a `:-` or `|` operand.
 */
function arithmeticOperands(tree: ExprNode): Map<ExprNode, ReadFix> {
  const operands = new Map<ExprNode, ReadFix>();
  if (!(tree instanceof Tree)) return operands;
  const add = (node: ExprNode, fix: ReadFix = "default"): void => {
    if (!(node instanceof Tree)) return;
    if (node.data === "refcall" || node.data === "comp_var") operands.set(node, fix);
    // A conditional's value is a branch's.
    else if (node.data === "if_expr") [node.children[0]!, node.children[2]!].forEach((branch) => add(branch, fix));
    else if (node.data === "default_expr" || node.data === "coalesce") {
      // A `:- null` default leaves the value null, so it still needs a real default.
      const last = node.children.at(-1);
      const nullDefault = node.data === "default_expr" && last instanceof Token && last.type === "NULL";
      node.children.forEach((part) => add(part, nullDefault ? "default" : "optional"));
    }
  };
  for (const node of iterSubtreesTopdown(tree)) {
    if (ARITHMETIC.has(node.data)) node.children.forEach((child) => add(child));
  }
  return operands;
}

/**
 * Return the read's error under one alternative `contract` of its root, else `null`: it is an error
 * when the walk under every candidate's facts (`candidateEnvs`) gives one, and the first is returned.
 */
function alternativeError(
  read: Read,
  contract: OutputContract,
  envs: readonly Env[],
  roots: ReadRoots,
  registry: TypeRegistry,
): FieldReadError | null {
  let first: FieldReadError | null = null;
  for (const env of envs.length === 0 ? [new Map() as Env] : envs) {
    const error = walk(read, contract, env, roots, registry);
    if (error === null) return null;
    first ??= error;
  }
  return first;
}

/**
 * Return the first `.` step of `read` through a value that may be null, as an error, else `null`.
 *
 * The guard's facts in `env` apply at every prefix of the read: a fact on a prefix gives its type,
 * and a non-null fact on a deeper path proves the prefix is not null either. A walk through a value
 * that is untyped at run time but narrowed to a type (by a guard, or by the CASE branch routing the
 * site) may find any field that type doesn't require absent there. A guard's narrowing of an
 * untyped value also checks each field's name, since the name checks stop at the untyped value.
 */
function walk(
  read: Read,
  contract: OutputContract,
  env: Env,
  roots: ReadRoots,
  registry: TypeRegistry,
): FieldReadError | null {
  const nullable = roots.nullable(read.root);
  let typ = contractType(contract);
  if (typ !== null && nullable) typ = typ.replace({ nullable: true });
  let path = read.root;
  let prefix = read.rootText;
  const fields: string[] = [];
  // Whether a guard's fact gave the type at this step or an earlier one.
  let guarded = false;
  // Whether the walk has read a dict's key, below which only a check in the same expression holds.
  let belowDict = false;
  const narrowed = (): boolean => {
    const fact = env.get(path);
    if (fact !== undefined) {
      const proven = factType(fact);
      // No value fits the facts: the impossible-check report explains it.
      if (proven === null) return false;
      typ = proven;
      guarded = true;
    }
    if (typ !== null && typ.nullable && provesBelow(env, path)) typ = typ.replace({ nullable: false });
    return true;
  };
  if (!narrowed()) return null;
  let why = roots.why(read.root);
  // A root that may be skipped is a missing root at run time, whatever its type: check its step
  // before the untyped stop.
  const nullableError = (message: string): FieldReadError => ({ message, code: NULLABLE_FIELD_READ });
  if (nullable && (typ === null || typ.nullable) && !read.rest[0]!.optional) {
    return nullableError(nullableMessage(prefix, read.rest[0]!.name, why, read.fix));
  }
  for (const step of read.rest) {
    if (typ === null || isUntyped(typ)) return null;
    if (typ.nullable && !step.optional) {
      return nullableError(nullableMessage(prefix, step.name, why, read.fix, belowDict));
    }
    const field = fieldRead(typ, step.name);
    if (field === null) {
      // The name checks report a field a typed value lacks; below an untyped value they stop.
      if (!guarded || !roots.untyped(read.root, fields)) return null;
      const ref = prefix + (step.optional ? "?." : ".") + step.name;
      const names = [...(typ.fields?.keys() ?? []), ...(typ.members ?? []).flatMap((m) => [...m.fields!.keys()])];
      const label = narrowedTypeLabel(typ.replace({ nullable: false }), registry);
      return { message: narrowedReadMessage(ref, step.name, label, prefix, new Set(names)), code: "compose.load" };
    }
    // Run time raises on an absent field of an untyped value, but not on one that the value's type declares.
    const untyped = field.nullable && !step.optional && roots.untyped(read.root, fields);
    if (untyped && !roots.declares?.(read.root, fields, step.name)) {
      const label = narrowedTypeLabel(typ, registry);
      return nullableError(
        narrowedUntypedMessage(prefix, step.name, label, fields.length === 0, {
          variable: isVariableKey(read.root),
          iterable: roots.iterable?.(read.root) ?? null,
        }),
      );
    }
    belowDict ||= isDictType(typ);
    if (isDictType(typ)) why = `key '${step.name}' of a dict may be absent`;
    else why = field.optional ? `field '${step.name}' is Optional` : `field '${step.name}' is not required`;
    typ = field.type?.replace({ nullable: field.nullable }) ?? null;
    path += "." + step.name;
    prefix += (step.optional ? "?." : ".") + step.name;
    fields.push(step.name);
    if (!narrowed()) return null;
  }
  return null;
}

/** Return whether `env` has a fact below `path` that rules out null, which a null `path` can't meet. */
function provesBelow(env: Env, path: string): boolean {
  for (const [base, fact] of env) {
    if (!base.startsWith(path + ".")) continue;
    const typ = factType(fact);
    if (typ !== null && !typ.nullable) return true;
  }
  return false;
}

/**
 * Return the type of field `name` of a non-null `typ` (`null` when untyped), whether it may be null
 * and whether that is because it is `Optional`; `null` when `typ` has no such field. A dict's key
 * reads its value type, and may be null, since any key may be absent.
 */
function fieldRead(typ: Type, name: string): { type: Type | null; nullable: boolean; optional: boolean } | null {
  if (isDictType(typ)) return { type: typ.element, nullable: true, optional: false };
  if (typ.members !== undefined) {
    const read = unionField(typ, name);
    if (read.kind === "absent") return null;
    if (read.kind === "read") {
      const optional = read.type?.nullable ?? false;
      return { type: read.type, nullable: optional, optional };
    }
    // A field only some members have reads null on the others.
    const types = read.members.map((member) => member.fields!.get(name)!.replace({ nullable: false }));
    const same = types.every((t) => typeEquals(t, types[0]!));
    return { type: same ? types[0]! : null, nullable: true, optional: false };
  }
  if (typ.kind === ValueKind.FILE) {
    const field = fileFieldType(name);
    return field === null ? null : { type: field, nullable: field.nullable, optional: field.nullable };
  }
  const field = typ.fields?.get(name);
  if (field === undefined) return null;
  const optional = field.nullable;
  return { type: field, nullable: optional || !(typ.required?.has(name) ?? false), optional };
}

/**
 * Return whether the value `fields` below a root of `contract` is untyped: the root has no
 * contract, or some value on the path is untyped (`isUntyped`), so everything below it is too. A
 * field the path's type doesn't have, or that union members type differently, is not untyped.
 */
export function untypedAt(contract: OutputContract | null, fields: readonly string[]): boolean {
  let typ = contractType(contract);
  for (const name of fields) {
    if (typ === null || isUntyped(typ)) return true;
    const field = fieldRead(typ.replace({ nullable: false }), name);
    if (field === null || field.type === null) return false;
    typ = field.type;
  }
  return typ === null || isUntyped(typ);
}

/**
 * Return the message for `.name` read on `prefix`, untyped and only narrowed to `label`.
 * `options.variable` says `prefix` is a comprehension variable, and `options.iterable` names the
 * list it iterates when that is a reference.
 */
function narrowedUntypedMessage(
  prefix: string,
  name: string,
  label: string,
  atRoot: boolean,
  options: { variable: boolean; iterable: { path: string; atRoot: boolean } | null },
): string {
  return (
    `\${${prefix}.${name}} reads field '${name}', which ${label} doesn't require, of ${prefix}, ` +
    `which is untyped and only narrowed to ${label}; write ${prefix}?.${name}, or ` +
    typeItAdvice(prefix, label, atRoot, options)
  );
}

/**
 * Return how to declare `prefix`, only narrowed to `label`, as a `label` where it is bound:
 * `atRoot` says it is a root, which an `output:` or input declaration binds; a field is typed by its
 * record, and a comprehension variable (`options.variable`) by the list it iterates, which
 * `options.iterable` names when that is a reference.
 */
export function typeItAdvice(
  prefix: string,
  label: string,
  atRoot: boolean,
  options: { variable: boolean; iterable: { path: string; atRoot: boolean } | null },
): string {
  const { variable, iterable } = options;
  const typeAs = (path: string, type: string, root: boolean) =>
    root
      ? `type ${path} as ${type} where it is bound (\`!${tagSpelling(type)}\`)`
      : `declare ${path} as ${type} in the type that holds it`;
  if (!variable) return typeAs(prefix, label, atRoot);
  if (iterable !== null) return typeAs(iterable.path, `list(${label})`, iterable.atRoot);
  return `type the list ${prefix} iterates as list(${label})`;
}

/**
 * Return the message for `.name` read on `prefix`, which may be null because of `why`, naming
 * the read's `fix`. Below a dict's key (`belowDict`), which no `case` narrows, a null check holds
 * only in the same expression.
 */
function nullableMessage(prefix: string, name: string, why: string, fix: ReadFix, belowDict = false): string {
  const check = belowDict
    ? `check ${prefix} != null in the same expression (\`... if ${prefix} != null else ...\`)`
    : `check ${prefix} != null first`;
  const write = {
    default: `write (${prefix}?.${name} :- <default>)`,
    optional: `write ${prefix}?.${name}`,
    either: `write ${prefix}?.${name}, or ${check}`,
  }[fix];
  return `\${${prefix}.${name}} reads field '${name}' of ${prefix}, which may be null (${why}); ${write}`;
}

/** Return whether a path's first name is a comprehension variable's key (`m@12`). */
function isVariableKey(name: string): boolean {
  // `@` is no NAME character, so no reference root has one.
  return name.includes("@");
}

/**
 * Return each comprehension variable of `tree` by key, with the element type of its iterable
 * (`elementType`), or `null` when untyped. `refType` types a reference path; a variable in scope
 * types an iterable that reads it, as narrowed by the comprehension's `if`s before it. `infer` types
 * an iterable: as proven (the default), or as declared (`declaredExprType`).
 */
function variableTypes(
  tree: ExprNode,
  refType: (path: string) => Type | null,
  typeFn: TypeFn | null,
  registry: TypeRegistry,
  { iterables, infer = inferExprType }: { iterables?: Map<string, ExprNode>; infer?: typeof declaredExprType } = {},
): Map<string, Type | null> {
  const types = new Map<string, Type | null>();
  const visit = (node: ExprNode, scope: ReadonlyMap<string, Type | null>, keys: ReadonlyMap<string, string>): void => {
    if (!(node instanceof Tree)) return;
    if (node.data !== "list_comp") {
      for (const child of node.children) visit(child, scope, keys);
      return;
    }
    const local = new Map(scope);
    const localKeys = new Map(keys);
    for (const clause of node.children.slice(1) as Tree[]) {
      if (clause.data === "comp_if") {
        visit(clause.children[0]!, local, localKeys);
        narrowByIf(clause.children[0]!, local, localKeys, registry);
        continue;
      }
      const [target, iterable] = clause.children as [Token, ExprNode];
      visit(iterable, local, localKeys);
      const typ = elementType(infer(iterable, refType, typeFn, local));
      types.set(bindingKey(target), typ);
      iterables?.set(bindingKey(target), iterable);
      local.set(target.value, typ);
      localKeys.set(target.value, bindingKey(target));
    }
    visit(node.children[0]!, local, localKeys);
  };
  visit(tree, new Map(), new Map());
  return types;
}

/**
 * Narrow each variable in `local` (keyed by name; `keys` gives each one's binding key) to what a
 * comprehension's `if` proves of it when true, so the clauses after the `if` read it narrowed.
 */
function narrowByIf(
  condition: ExprNode,
  local: Map<string, Type | null>,
  keys: ReadonlyMap<string, string>,
  registry: TypeRegistry,
): void {
  const names = new Map([...keys].map(([name, key]) => [key, name]));
  const baseTypeOf: BaseTypeOf = (base) => {
    const name = names.get(base);
    return name === undefined ? NOT_NARROWABLE : (local.get(name) ?? null);
  };
  let env: Env;
  try {
    env = guardEnv(proves(condition, true), baseTypeOf, registry);
  } catch (error) {
    // An `isinstance` type that doesn't resolve: the type-table pass reports it.
    if (error instanceof TypeCheckError) return;
    throw error;
  }
  for (const [base, fact] of env) {
    const name = names.get(base);
    const typ = name === undefined ? null : factType(fact);
    if (typ !== null) local.set(name!, typ);
  }
}

/**
 * Return the type a reference path has at a site whose roots have `alternatives`: each
 * alternative projected through the path, when they all agree; else `null`.
 */
function siteRefType(
  roots: ReadRoots,
  alternatives: (root: string) => readonly (OutputContract | null)[] | undefined,
): (path: string) => Type | null {
  return (path) => {
    const names = path.split(".");
    const used = roots.rootLength(names);
    const contracts = alternatives(names.slice(0, used).join("."));
    if (contracts === undefined || contracts.length === 0) return null;
    const types = contracts.map((contract) =>
      contract === null ? null : contractType(projectOutputContract(contract, names.slice(used))),
    );
    if (types.some((typ) => typ === null)) return null;
    const joined = joinedType(types as Type[]);
    return joined !== null && types.every((typ) => typeEquals(typ!, joined)) ? joined : null;
  };
}

/**
 * Return `roots` with the comprehension variables of `tree` added as one-name roots, by key: each
 * one's contract is its element type under the site's (narrowed) contracts, and it is untyped when
 * the element type under the un-narrowed ones is. It may have a declared type even so, by which run
 * time reads (`declares`), as where only some members of a union have the field it comes from.
 */
function withVariables(tree: ExprNode, roots: ReadRoots, typeFn: TypeFn | null, registry: TypeRegistry): ReadRoots {
  const iterables = new Map<string, ExprNode>();
  const narrowed = variableTypes(tree, siteRefType(roots, (root) => roots.contracts(root)), typeFn, registry, { iterables });
  if (narrowed.size === 0) return roots;
  const base = variableTypes(
    tree,
    siteRefType(roots, (root) => {
      const contract = roots.baseContract(root);
      return contract === undefined ? undefined : [contract];
    }),
    typeFn,
    registry,
  );
  const declaredRef = (path: string): Type | null => {
    const names = path.split(".");
    const used = roots.rootLength(names);
    return declaredAt(contractType(roots.baseContract(names.slice(0, used).join(".")) ?? null), names.slice(used));
  };
  const declared = variableTypes(tree, declaredRef, typeFn, registry, { infer: declaredExprType });
  const contractOf = (typ: Type | null | undefined) => (typ ? new ValueContract(typ) : null);
  return {
    contracts: (root) => (narrowed.has(root) ? [contractOf(narrowed.get(root))] : roots.contracts(root)),
    baseContract: (root) => (base.has(root) ? contractOf(base.get(root)) : roots.baseContract(root)),
    rootLength: (names) => (isVariableKey(names[0]!) ? 1 : roots.rootLength(names)),
    nullable: (root) => !narrowed.has(root) && roots.nullable(root),
    why: (root) => (narrowed.has(root) ? "it is Optional" : roots.why(root)),
    untyped: (root, fields) =>
      base.has(root) ? untypedAt(contractOf(base.get(root)), fields) : roots.untyped(root, fields),
    declares: (root, fields, name) => {
      const typ = declaredAt(declared.get(root) ?? null, fields);
      return typ !== null && fieldRead(typ, name) !== null;
    },
    routing: () => roots.routing(),
    iterable: (root) => {
      const node = iterables.get(root);
      if (node === undefined) return roots.iterable?.(root) ?? null;
      if (node instanceof Tree && node.data === "comp_var") {
        // Iterating another variable whole leaves only the list that one iterates to type.
        const { head, steps } = splitReference(node);
        return steps.length === 0 ? null : { path: [head, ...steps.map((step) => step.name)].join("."), atRoot: false };
      }
      const parts = directReferenceParts(node);
      return parts === null ? null : { path: parts.join("."), atRoot: roots.rootLength(parts) === parts.length };
    },
  };
}

/** Return `message` with each comprehension variable key of `keys` printed as its name. */
function unkeyed(message: string, keys: Iterable<string>): string {
  // Never followed by a digit, so `m@3` doesn't match inside `m@31`. A key's characters (NAME
  // characters and `@`) are none special in a pattern.
  for (const key of keys) {
    const pattern = new RegExp(`${key}(?!\\d)`, "g");
    message = message.replace(pattern, key.slice(0, key.indexOf("@")));
  }
  return message;
}

/**
 * Return the name errors of the reads through comprehension variables in `tree` (see
 * `nameErrors`), as for a root's step: an unknown field, a field only some union members have, a
 * field of a scalar, and an impossible check on a variable. A variable is checked on its element
 * type, narrowed by the checks before the read; an untyped one only once a check narrows it.
 *
 * @param tree A parsed expression.
 * @param roots What the site knows of its roots, which type the iterables.
 * @param registry The flow's typedefs.
 * @param typeFn Resolves a constructor name in a comprehension's iterable (default none).
 * @returns The messages without a site prefix, printing each variable's name.
 */
export function variableNameErrors(
  tree: ExprNode,
  roots: ReadRoots,
  registry: TypeRegistry,
  typeFn: TypeFn | null = null,
): string[] {
  const types = variableTypes(tree, siteRefType(roots, (root) => roots.contracts(root)), typeFn, registry);
  if (types.size === 0) return [];
  // An untyped variable walks as `Any`, which accepts every field until a check narrows it.
  const any = new ValueContract(Type.scalar(ValueKind.ANY));
  const keyed = new Map([...types].map(([key, typ]) => [key, [typ === null ? any : new ValueContract(typ)]] as const));
  return nameErrors(tree, keyed, registry, { site: new ReadSite({ comprehension: true }) }).map((message) =>
    unkeyed(message, types.keys()),
  );
}

/**
 * Return the first field-read error of a parsed expression at a site: a name error through a
 * comprehension variable (`variableNameErrors`, code `compose.load`), else the first of
 * `nullableReads`; `null` when there is none.
 */
function firstTreeError(
  tree: ExprNode,
  roots: ReadRoots,
  registry: TypeRegistry,
  typeFn: TypeFn | null,
): FieldReadError | null {
  const [named] = variableNameErrors(tree, roots, registry, typeFn);
  if (named !== undefined) return { message: named, code: "compose.load" };
  return nullableReads(tree, roots, registry, typeFn)[0]?.[1] ?? null;
}

/** Return the root `path` is at or below, else `null`. */
function rootOf(path: string, roots: Iterable<string>): string | null {
  for (const root of roots) {
    if (path === root || path.startsWith(root + ".")) return root;
  }
  return null;
}

/** Return the field names of `path` below `root`, which it is at or below. */
function below(path: string, root: string): string[] {
  return path === root ? [] : path.slice(root.length + 1).split(".");
}

/**
 * Return the declared type of a base path below one of `choice`'s roots, under that root's chosen
 * contract, made nullable below a root in `nullableRoots`; other bases are not narrowed. Exported
 * for tests.
 *
 * @param choice The contract chosen for each root.
 * @param nullableRoots The roots that may be null whatever their contracts say (default none).
 * @returns The site's `BaseTypeOf`: `null` for a base the contract doesn't prove, `NOT_NARROWABLE`
 *   for a base below no root.
 */
export function rootBaseType(
  choice: ReadonlyMap<string, OutputContract>,
  nullableRoots: ReadonlySet<string> = new Set(),
): BaseTypeOf {
  return (base: string): Type | null | NotNarrowable => {
    const root = rootOf(base, choice.keys());
    if (root === null) return NOT_NARROWABLE;
    const projected = projectOutputContract(choice.get(root)!, below(base, root));
    if (!isExactly(projected, ValueContract)) return null;
    if (nullableRoots.has(root)) return projected.type.replace({ nullable: true });
    return projected.type;
  };
}

/**
 * Return the first of `alternatives` when they all have one type, else `null`. Origins are not
 * compared: a typed binding's declared and inferred alternatives differ only there.
 */
function sameTypeContract(alternatives: readonly OutputContract[]): OutputContract | null {
  const first = alternatives[0];
  if (first === undefined) return null;
  const typ = contractType(first)!;
  return alternatives.every((contract) => typeEquals(contractType(contract)!, typ)) ? first : null;
}

/** Return `contracts` without repeats, in order. */
function distinct(contracts: readonly OutputContract[]): OutputContract[] {
  const kept: OutputContract[] = [];
  for (const contract of contracts) {
    if (!kept.some((seen) => sameOutputContract(contract, seen))) kept.push(contract);
  }
  return kept;
}

/**
 * Return whether `check` can prove or rule out anything about `root` under some contract. Exported
 * for tests.
 *
 * A tag comparison on a value that is no union with that tag field (`v.a == 'x'` on a record) is an
 * ordinary comparison, so it narrows nothing; nor does a null check on a value that is never null.
 *
 * @param check A check from a literal of the condition.
 * @param root The root path whose values the check may narrow.
 * @param contracts The contracts the root's value may have.
 * @param nullable Whether the root may be null whatever its contracts say, which makes every value
 *   below it nullable too (default `false`).
 * @returns Whether the check narrows the root.
 * @throws TypeError for a check of a kind this function doesn't know.
 */
export function narrows(
  check: Check,
  root: string,
  contracts: readonly OutputContract[],
  nullable = false,
): boolean {
  if (rootOf(check.base, [root]) === null) return false;
  if (check instanceof IsinstanceCheck) return true;
  if (!(check instanceof TagCheck || check instanceof NotNullCheck)) throw unknownCheck(check);
  // `rootBaseType` makes every base below such a root nullable, so a null check there narrows
  // even when no contract lets the value be null.
  if (check instanceof NotNullCheck && nullable) return true;
  const rest = below(check.base, root);
  for (const contract of contracts) {
    const projected = projectOutputContract(contract, rest);
    if (!isExactly(projected, ValueContract)) {
      // An unproven base takes its type from the checks on the value around it.
      return true;
    }
    const typ = projected.type;
    if (check instanceof NotNullCheck) {
      if (typ.nullable) return true;
    } else if (typ.members !== undefined && unionTagFields(typ).includes(check.field)) {
      return true;
    }
  }
  return false;
}

/** What a condition proves under one choice of root contracts. */
interface ChoiceView {
  readonly choice: ReadonlyMap<string, OutputContract>;
  readonly baseTypeOf: BaseTypeOf;
  readonly impossible: readonly ImpossibleCheck[];
  readonly checked: readonly [string, Guard | null][];
}

/** How a site words a field-read error; frozen. */
export class ReadSite {
  /**
   * Whether the condition runs in a spawned child flow, where `isinstance` is not allowed, so a
   * member-only hint compares the tag instead.
   */
  readonly spawner: boolean;
  /** The pool path each root is bound from, named by a spawner's case hint. */
  readonly unionRoots: ReadonlyMap<string, string>;
  /** Whether the reads are through comprehension variables, which an `if` in the comprehension checks. */
  readonly comprehension: boolean;

  constructor(
    options: { spawner?: boolean; unionRoots?: ReadonlyMap<string, string>; comprehension?: boolean } = {},
  ) {
    this.spawner = options.spawner ?? false;
    this.unionRoots = options.unionRoots ?? new Map();
    this.comprehension = options.comprehension ?? false;
    Object.freeze(this);
  }

  /** Return the read's error on `contract`, else `null`. */
  error(
    contract: OutputContract,
    fields: readonly string[],
    ref: string,
    options: { partialUnionFields: boolean; unionRoot?: string | null },
  ): string | null {
    return outputContractFieldError(contract, fields, ref, {
      partialUnionFields: options.partialUnionFields,
      unionRoot: this.spawner ? (options.unionRoot ?? null) : null,
      isinstanceHint: !this.spawner,
      tagHint: this.spawner,
      comprehensionHint: this.comprehension,
    });
  }
}

/** Return `check` rebuilt with `changes`, as its frozen class can't be updated in place. */
function replaceCheck(
  check: ImpossibleCheck,
  changes: { text?: string; base?: string; alwaysTrue?: string; baseLabel?: string },
): ImpossibleCheck {
  return new ImpossibleCheck(changes.text ?? check.text, changes.base ?? check.base, check.reason, {
    baseLabel: changes.baseLabel ?? check.baseLabel,
    declared: check.declared,
    typeLabel: check.typeLabel,
    alwaysTrue: changes.alwaysTrue ?? check.alwaysTrue,
    value: check.value,
    field: check.field,
    tags: check.tags,
  });
}

/**
 * Return a map from a report on `tree` back to how `authored`, the same condition before its
 * references were rewritten, spells the literal.
 */
function authoredSpelling(
  tree: ExprNode,
  authored: ExprNode | null,
): (check: ImpossibleCheck) => ImpossibleCheck {
  const spelled = new Map<string, CheckLiteral>();
  if (authored !== null) {
    const rewritten = literalsInContext(tree);
    const written = literalsInContext(authored);
    if (rewritten.length === written.length) {
      rewritten.forEach((literal, index) => {
        const text = literalText(literal);
        if (!spelled.has(text)) spelled.set(text, written[index]!);
      });
    }
  }
  return (check) => {
    const original = spelled.get(check.text);
    if (original === undefined) return check;
    const alwaysTrue = check.alwaysTrue ? checkText(original.check, true) : "";
    return replaceCheck(check, { text: literalText(original), base: original.check.base, alwaysTrue });
  };
}

/**
 * Return an assert's impossible checks and field-read errors, each message once.
 *
 * `roots` maps each path whose field reads are checked (a node-local name, `output`, `input.X`,
 * `<id>.output`) to the contracts its value may have; reads below a root in `unwalkedRoots` are
 * left to the site, and a root in `nullableRoots` may also be null whatever its contract says.
 * `and`, `or` and `not` short-circuit, so the checks before a read (`isinstance`, union tag
 * comparisons and null checks) narrow the values it can see (`guardedReadTypes`): a read is fine
 * when any narrowed type allows it, and otherwise the first one's error is reported, naming the
 * narrowed type when it lacks the field. A read nothing narrows is walked on the root's contract.
 * A read that runs only when a reported impossible check is true (`checkedRefs`), or guarded by an
 * `isinstance` whose type name doesn't resolve, is not checked. `authored` is the condition as
 * written when `tree` has its references rewritten; reports spell checks as written.
 *
 * A root with several distinct contracts (a node-local name's alternatives, which carry the branch
 * that routes the node) is checked under each: a check is impossible only when it is impossible
 * under every contract of its base's root, a read is skipped only when it is dead under every
 * contract of some root, and a read is an error only when every contract of its root where it runs
 * rejects it. Facts never cross roots, so each root's contracts are tried with every other such
 * root left unnarrowed, which costs the sum of the alternatives rather than their product. Only
 * roots some check can narrow are tried; reads below the others are walked on each contract. Each
 * distinct (read, guard) pair is checked, since one path can be read both narrowed and not.
 *
 * @param tree The parsed condition.
 * @param roots The checked roots and the contracts each may have.
 * @param registry The flow's typedefs.
 * @param options.partialUnionRoots Roots below which a field only some union members have can be
 *   read (default none).
 * @param options.unwalkedRoots Roots whose reads the site checks itself (default none).
 * @param options.nullableRoots Roots that may be null whatever their contracts say (default none).
 * @param options.site How the site words a field-read error (default a non-spawner site).
 * @param options.authored The condition as written, when `tree` is rewritten (default `null`).
 * @returns The messages without a site prefix, in order, without repeats.
 */
function nameErrors(
  tree: ExprNode,
  roots: ReadonlyMap<string, readonly OutputContract[]>,
  registry: TypeRegistry,
  options: {
    partialUnionRoots?: ReadonlySet<string>;
    unwalkedRoots?: ReadonlySet<string>;
    nullableRoots?: ReadonlySet<string>;
    site?: ReadSite;
    authored?: ExprNode | null;
  } = {},
): string[] {
  const {
    partialUnionRoots = new Set<string>(),
    unwalkedRoots = new Set<string>(),
    nullableRoots = new Set<string>(),
    site = new ReadSite(),
    authored = null,
  } = options;
  const refs = guardedRefs(tree);
  const used = [...roots.keys()].filter((root) => refs.some(([ref]) => rootOf(ref, [root]) !== null));
  if (used.length === 0) return [];
  const contracts = new Map(used.map((root) => [root, distinct(roots.get(root)!)]));
  const literals = literalsInContext(tree);
  const narrowed = used.filter((root) =>
    literals.some((literal) => narrows(literal.check, root, contracts.get(root)!, nullableRoots.has(root))),
  );
  const fixed = new Map<string, OutputContract>();
  for (const root of narrowed) {
    if (contracts.get(root)!.length === 1) fixed.set(root, contracts.get(root)![0]!);
  }
  const varied = narrowed.filter((root) => contracts.get(root)!.length > 1);
  let choices = varied.flatMap((root) =>
    contracts.get(root)!.map((contract) => new Map([...fixed, [root, contract]])),
  );
  if (narrowed.length > 0 && varied.length === 0) choices = [fixed];
  const views: ChoiceView[] = choices.map((choice) => {
    const baseTypeOf = rootBaseType(choice, nullableRoots);
    return {
      choice,
      baseTypeOf,
      impossible: impossibleChecks(tree, baseTypeOf, registry),
      checked: checkedRefs(tree, baseTypeOf, registry),
    };
  });

  /** The views that try each of `root`'s contracts; all views for any other root. */
  const viewsOf = (root: string | null): ChoiceView[] =>
    root === null || !varied.includes(root) ? views : views.filter((view) => view.choice.has(root));

  const spell = authoredSpelling(tree, authored);
  const order = new Map<string, number>();
  literals.forEach((literal, index) => {
    const text = literalText(literal);
    if (!order.has(text)) order.set(text, index);
  });
  const reported = new Map<string, ImpossibleCheck>();
  for (const view of views) {
    for (const check of view.impossible) {
      if (!reported.has(check.text)) reported.set(check.text, check);
    }
  }
  const messages: string[] = [];
  const rank = (text: string) => order.get(text) ?? order.size;
  for (const text of [...reported.keys()].sort((a, b) => rank(a) - rank(b))) {
    let check = reported.get(text)!;
    const group = viewsOf(rootOf(check.base, narrowed));
    if (group.every((view) => view.impossible.some((seen) => seen.text === text))) {
      check = declaredLabel(check, group[0]!.choice, nullableRoots, registry);
      messages.push(impossibleCheckMessage(spell(check)));
    }
  }
  // A read is dead under every combination of contracts when every contract of one root kills it,
  // since what kills it under one root's contract holds whatever the others are.
  const groups = varied.length > 0 ? varied.map((root) => viewsOf(root)) : [views];
  const seenReads = new Map<string, Guard[]>();
  refs.forEach(([ref, guard], index) => {
    const root = rootOf(ref, used);
    if (root === null || ref === root || unwalkedRoots.has(root)) return;
    const seenGuards = seenReads.get(ref) ?? [];
    if (seenGuards.some((seen) => sameGuard(seen, guard))) return;
    seenReads.set(ref, [...seenGuards, guard]);
    if (unresolvedType(guard, registry)) {
      // The type-table pass reports the unknown name.
      return;
    }
    if (views.length > 0 && groups.some((group) => group.every((view) => view.checked[index]![1] === null))) {
      // Reached by no value under any choice: a reported check explains it.
      return;
    }
    const message = readError(
      ref,
      root,
      index,
      viewsOf(root).filter((view) => view.checked[index]![1] !== null),
      narrowed.includes(root) ? null : contracts.get(root)!,
      registry,
      site,
      { partialUnionFields: partialUnionRoots.has(root), nullable: nullableRoots.has(root) },
    );
    if (message !== null) messages.push(message);
  });
  return [...new Set(messages)];
}

/**
 * Return `check` with its declared base type labelled as declared, for a base below a root that is
 * nullable only because its producer may be skipped.
 */
function declaredLabel(
  check: ImpossibleCheck,
  choice: ReadonlyMap<string, OutputContract>,
  nullableRoots: ReadonlySet<string>,
  registry: TypeRegistry,
): ImpossibleCheck {
  if (!check.declared || (check.reason !== ImpossibleReason.NO_OVERLAP && check.reason !== ImpossibleReason.ALWAYS)) {
    return check;
  }
  if (rootOf(check.base, nullableRoots) === null) return check;
  const declared = rootBaseType(choice)(check.base);
  if (!(declared instanceof Type)) return check;
  return replaceCheck(check, { baseLabel: namedTypeLabel(declared, registry) });
}

/**
 * Return why the `index`-th read `ref` below `root` can't work, else `null`.
 *
 * The read is an error when every view in `live` (those trying `root`'s contracts where it runs)
 * rejects it: on each of the `unnarrowed` contracts when no check narrows `root`, else on the
 * view's narrowed types or chosen contract. A narrowed error is preferred over an unnarrowed one.
 * When `root` is `nullable` only because its producer may be skipped, the error names the declared
 * type, not the nullable one the checks narrowed.
 */
function readError(
  ref: string,
  root: string,
  index: number,
  live: readonly ChoiceView[],
  unnarrowed: readonly OutputContract[] | null,
  registry: TypeRegistry,
  site: ReadSite,
  options: { partialUnionFields: boolean; nullable?: boolean },
): string | null {
  const { partialUnionFields, nullable = false } = options;
  const fields = below(ref, root);
  const unionRoot = site.unionRoots.get(root) ?? null;
  if (unnarrowed !== null) {
    let first: string | null = null;
    for (const contract of unnarrowed) {
      const error = site.error(contract, fields, ref, { partialUnionFields, unionRoot });
      if (error === null) return null;
      first ??= error;
    }
    return first;
  }
  const errors: [narrowed: boolean, error: string][] = [];
  for (const { choice, baseTypeOf, checked } of live) {
    const guard = checked[index]![1]!;
    const candidates = guardedReadTypes(ref, guard, baseTypeOf, registry);
    if (candidates.length === 0) {
      const error = site.error(choice.get(root)!, fields, ref, { partialUnionFields, unionRoot });
      if (error === null) return null;
      errors.push([false, error]);
      continue;
    }
    let narrowedError: string | null = null;
    for (const candidate of candidates) {
      const [typ, rest] = candidate;
      const error = site.error(new ValueContract(typ), rest, ref, { partialUnionFields });
      if (error === null) return null;
      if (narrowedError !== null) continue;
      if (nullable) {
        narrowedError = declaredReadError(
          ref,
          candidate,
          error,
          choice.get(root)!,
          fields,
          rootBaseType(choice)(candidate[2]),
          registry,
          site,
          { partialUnionFields, unionRoot },
        );
      } else {
        narrowedError = narrowedReadError(ref, candidate, error, registry);
      }
    }
    errors.push([true, narrowedError!]);
  }
  if (errors.length === 0) return null;
  return (errors.find(([narrowed]) => narrowed) ?? errors[0]!)[1];
}

/**
 * Return a narrowed read's error below a root that is nullable only because its producer may be
 * skipped, worded on the `declared` type of the candidate's base.
 *
 * The narrowed type loses that null, and when the checks leave only null the read (`fields` below
 * the root) is walked on the root's chosen `contract` instead.
 */
function declaredReadError(
  ref: string,
  candidate: NarrowedRead,
  error: string,
  contract: OutputContract,
  fields: readonly string[],
  declared: Type | null | NotNarrowable,
  registry: TypeRegistry,
  site: ReadSite,
  options: { partialUnionFields: boolean; unionRoot: string | null },
): string {
  const { partialUnionFields, unionRoot } = options;
  const [typ, rest, base] = candidate;
  if (!(declared instanceof Type) || declared.nullable) return narrowedReadError(ref, candidate, error, registry);
  if (typ.kind === ValueKind.NONE) {
    return site.error(contract, fields, ref, { partialUnionFields, unionRoot }) ?? error;
  }
  const stripped = typ.replace({ nullable: false });
  const strippedError = site.error(new ValueContract(stripped), rest, ref, { partialUnionFields }) ?? error;
  return narrowedReadError(ref, [stripped, rest, base], strippedError, registry);
}

/**
 * Return a condition's name errors (see `nameErrors`), then its nullable field-read errors
 * (`nullableReadErrors`) on the reads with no name error, each message once.
 *
 * The nullable check reads each root's alternatives from `roots`, an `opaqueRoots` root as one
 * unknown contract (it gets no name check), and takes `nullableRoots` as the roots that may be
 * null besides their type. Reads through comprehension variables get the same checks
 * (`variableNameErrors`).
 *
 * @param tree The parsed condition.
 * @param roots The checked roots and the contracts each may have.
 * @param registry The flow's typedefs.
 * @param options As for `nameErrors`, plus:
 * @param options.opaqueRoots Roots with no contract, still checked for nullable reads (default none).
 * @param options.rootLength How many names a reference's root takes (default one).
 * @param options.why Why a root in `nullableRoots` may be null (default "it is Optional").
 * @param options.untyped Whether a root's un-narrowed value is untyped (default: every one of its
 *   `roots` contracts is untyped, or it has none).
 * @param options.typeFn Resolves a constructor name in a comprehension's iterable (default none).
 * @returns The errors in order: name errors with code `compose.load`, then `nullableReads`'.
 */
export function fieldReadErrors(
  tree: ExprNode,
  roots: ReadonlyMap<string, readonly OutputContract[]>,
  registry: TypeRegistry,
  options: {
    partialUnionRoots?: ReadonlySet<string>;
    unwalkedRoots?: ReadonlySet<string>;
    nullableRoots?: ReadonlySet<string>;
    site?: ReadSite;
    authored?: ExprNode | null;
    opaqueRoots?: ReadonlySet<string>;
    rootLength?: (names: readonly string[]) => number;
    why?: (root: string) => string;
    untyped?: (root: string, fields: readonly string[]) => boolean;
    typeFn?: TypeFn | null;
  } = {},
): FieldReadError[] {
  const {
    nullableRoots = new Set<string>(),
    opaqueRoots = new Set<string>(),
    typeFn = null,
    rootLength = () => 1,
    why = () => "it is Optional",
    untyped = (root: string, fields: readonly string[]) =>
      (roots.get(root) ?? []).every((contract) => untypedAt(contract, fields)),
  } = options;
  const readRoots: ReadRoots = {
    contracts: (root) => roots.get(root) ?? (opaqueRoots.has(root) ? [null] : undefined),
    baseContract: (root) => {
      const alternatives = roots.get(root);
      if (alternatives === undefined) return opaqueRoots.has(root) ? null : undefined;
      return sameTypeContract(alternatives);
    },
    rootLength,
    nullable: (root) => nullableRoots.has(root),
    why,
    untyped,
    routing: () => null,
  };
  const names = [...nameErrors(tree, roots, registry, options), ...variableNameErrors(tree, readRoots, registry, typeFn)];
  // A read the name checks reject gets no second message.
  const named = (read: string) => names.some((message) => message.includes("${" + read + "}"));
  const reads = nullableReads(tree, readRoots, registry, typeFn).filter(
    ([read, error]) => !named(read) && !names.includes(error.message),
  );
  const nullable = reads
    .map(([, error]) => error)
    .filter((error, index, all) => all.findIndex((seen) => seen.message === error.message) === index);
  return [...names.map((message) => ({ message, code: "compose.load" })), ...nullable];
}

/** What `checkFieldReads` checks: one assembled flow level. */
export interface FieldReadLevel {
  readonly flowWiring: ReadonlyMap<string, ReadonlyMap<string, unknown>>;
  readonly buildResults: ReadonlyMap<string, BuildResult>;
  readonly narrowing: Narrowing;
  readonly skips: SkipModel;
  readonly registry: TypeRegistry;
  /** Resolves a constructor name to its type (default none). */
  readonly typeFn?: TypeFn | null;
  /** The level's flow outputs, stamped with their origins (default none). */
  readonly outputs?: readonly FlowOutput[];
  /** Whether the outputs are one value, not named fields (default `false`). */
  readonly valueMode?: boolean;
  /** Where an output with no resolvable origin is reported (default unlocated). */
  readonly outputsRange?: SourceRange | null;
  /** Each node's local input contracts, narrowed by the CASE routing the node (default none). */
  readonly localContracts?: ReadonlyMap<string, ReadonlyMap<string, LocalInput>>;
  /** The same, not narrowed: whether a local is untyped (default none). */
  readonly baseLocals?: ReadonlyMap<string, ReadonlyMap<string, LocalInput>>;
  /** Each searched CASE's authored `when:`s (default none). */
  readonly searchedWhens?: ReadonlyMap<string, readonly SearchedWhen[]>;
  /** Each expanded case value read, by expanded interior, to spell it as written (default none). */
  readonly caseSpellings?: ReadonlyMap<string, CaseRead>;
  /** What owns the level's outputs when it is no flow, such as `inline body of node 'lp'`. */
  readonly outputsOwner?: string | null;
}

/**
 * Check every nullable field read of one flow level at load: node bindings (CASE `on:` and
 * reserved sources included), then each searched CASE's authored `when:`s (its wiring binds only
 * the roots they read), then flow outputs, then node-local sites (AGENT prompts and `render:`,
 * LOOP predicates). The first error throws with code `expr.nullable_field_read`, or
 * `compose.load` for a name error through a comprehension variable.
 *
 * A flow output is read by END. A co-skipping output (a lone reference, or a coalesce of them) is
 * one required group of its producers: a producer may be null there only when it may be skipped
 * while another producer of the group runs. Any other output runs whatever is skipped. A LOOP or
 * `defs:` body's outputs are its own level's.
 *
 * @param level The assembled level.
 * @param options.resolveOrigin Resolves a binding's origin to its source frame (default none).
 * @param options.diagnostics Factory for located load errors (default an unlocated one).
 * @throws LoadError at the first read that steps `.` through a value that may be null.
 */
export function checkFieldReads(
  level: FieldReadLevel,
  options: { resolveOrigin?: ResolveOrigin | null; diagnostics?: LoadDiagnostics | null } = {},
): void {
  const resolveOrigin = options.resolveOrigin ?? null;
  const diagnostics = options.diagnostics ?? new LoadDiagnostics();
  const { flowWiring, buildResults, registry } = level;
  const typeFn = level.typeFn ?? null;
  for (const [nodeId, wiring] of flowWiring) {
    const result = buildResults.get(nodeId) ?? null;
    // A desugared node (an adaptive composer, a lifted call) is named by its author-facing labels,
    // not by its generated id.
    const roots = poolRoots(level, nodeId, wiring, result !== null && result.fieldLabels.size > 0 ? null : nodeId);
    for (const [param, binding] of wiring) {
      for (const site of stringSites(binding)) {
        const text = bindingSource(site);
        const read = firstFieldReadError(text, roots, registry, typeFn);
        if (read === null) continue;
        const message = caseReadsAsWritten(read.message, String(text), level.caseSpellings ?? new Map());
        const [where, fallback] = bindingSite(nodeId, param, result);
        throw locatedError(`${where}: ${message}`, site, fallback, resolveOrigin, diagnostics, { code: read.code });
      }
    }
  }
  for (const [caseId, whens] of level.searchedWhens ?? []) {
    const roots = poolRoots(level, caseId, flowWiring.get(caseId) ?? new Map());
    for (const [index, when, origin, range] of whens) {
      // The CASE build reports a malformed `when:`.
      const tree = parsedWhen(when);
      if (tree === null) continue;
      const error = firstTreeError(tree, roots, registry, typeFn);
      if (error === null) continue;
      throw locatedError(
        `node ${reprText(caseId)} cases[${index}].when: ${error.message}`,
        new Binding(when, { origin }),
        range,
        resolveOrigin,
        diagnostics,
        { code: error.code },
      );
    }
  }
  const { skips, valueMode = false, outputsRange = null } = level;
  for (const output of level.outputs ?? []) {
    for (const site of stringSites(output.binding)) {
      const text = bindingSource(site);
      const group = bindingCoSkips(text) ? bindingProducers(text) : null;
      const endRoots = poolRoots(level, END_ID, new Map(), "END");
      /** Whether `producer` may be skipped while END reads this output. */
      const mayBeNull = (producer: string): boolean =>
        group === null
          ? skips.maySkipWhileRunning([producer], null)
          : group.some((other) => other !== producer && skips.maySkipWhileRunning([producer], other));
      const roots: ReadRoots = {
        ...endRoots,
        nullable: (root) => {
          const producer = producerOfLevel(level, root);
          return producer !== null && mayBeNull(producer);
        },
        why: (root) => {
          const producer = producerOfLevel(level, root);
          return producer !== null && mayBeNull(producer) ? `node ${reprText(producer)} may be skipped` : "it is Optional";
        },
      };
      const read = firstFieldReadError(text, roots, registry, typeFn);
      if (read === null) continue;
      const message = caseReadsAsWritten(read.message, String(text), level.caseSpellings ?? new Map());
      const which = valueMode ? "output" : `output ${reprText(output.name)}`;
      const label = level.outputsOwner ? `${level.outputsOwner} ${which}` : which;
      throw locatedError(`${label}: ${message}`, site, outputsRange, resolveOrigin, diagnostics, { code: read.code });
    }
  }
  for (const [nodeId, result] of buildResults) {
    for (const [where, text, range] of localSites(nodeId, result)) {
      const error = firstFieldReadError(text, localRoots(level, nodeId, result), registry, typeFn);
      if (error !== null) throw diagnostics.error(`${where}: ${error.message}`, { range, code: error.code });
    }
    const predicate = loopPredicateError(nodeId, result, registry, typeFn);
    if (predicate !== null) {
      const [error, range] = predicate;
      throw diagnostics.error(error.message, { range, code: error.code });
    }
    const render = steerRenderSite(level, nodeId, result);
    if (render !== null) {
      const [[where, text, range], roots] = render;
      const error = firstFieldReadError(text, roots, registry, typeFn);
      if (error !== null) throw diagnostics.error(`${where}: ${error.message}`, { range, code: error.code });
    }
  }
}

/**
 * Return the first field-read error of a LOOP's `while:` or `until:` with its range, else `null`:
 * the predicate reads the carried record, typed by the loop's own output contract.
 */
function loopPredicateError(
  nodeId: string,
  result: BuildResult,
  registry: TypeRegistry,
  typeFn: TypeFn | null,
): [error: FieldReadError, range: SourceRange | null] | null {
  const node = result.node;
  if (!(node instanceof LoopNode) || node.predicate === null || node.predicateKind === "times") return null;
  const carried = node.outputContract;
  if (carried === null) return null;
  // The LOOP build reports a malformed predicate.
  const tree = parsedWhen(node.predicate);
  if (tree === null) return null;
  const field = (name: string) => projectOutputContract(carried, [name]);
  const roots: ReadRoots = {
    contracts: (name) => {
      const contract = field(name);
      return contract === null ? undefined : [contract];
    },
    baseContract: (name) => field(name) ?? undefined,
    rootLength: () => 1,
    nullable: () => false,
    why: () => "it is Optional",
    untyped: (name, fields) => untypedAt(field(name), fields),
    routing: () => null,
  };
  const error = firstTreeError(tree, roots, registry, typeFn);
  if (error === null) return null;
  const key = node.predicateKind;
  const range = result.fieldRanges.get(siteKey("field", key)) ?? result.nodeRange;
  return [{ message: `loop node ${reprText(nodeId)} \`${key}:\` ${error.message}`, code: error.code }, range];
}

/**
 * Return an AGENT's `steer_inbox.render:` with its label, range and roots, else `null`: it reads
 * only `event`, typed by the element type of the flow input the steer inbox takes from.
 */
function steerRenderSite(
  level: FieldReadLevel,
  nodeId: string,
  result: BuildResult,
): [site: LocalSite, roots: ReadRoots] | null {
  const site = steerRender(nodeId, result);
  if (site === null) return null;
  const path = directReferencePath(level.flowWiring.get(nodeId)?.get(STEER_INBOX_KEY) ?? null);
  const names = path?.split(".") ?? [];
  if (names.length !== 2 || names[0] !== "input") return null;
  const element = level.narrowing.inputs.get(names[1]!)?.type.element;
  if (element === undefined) return null;
  const roots: ReadRoots = {
    contracts: (root) => (root === "event" ? [new ValueContract(element)] : undefined),
    baseContract: (root) => (root === "event" ? new ValueContract(element) : undefined),
    rootLength: () => 1,
    nullable: () => false,
    why: () => "it is Optional",
    untyped: (_root, fields) => untypedAt(new ValueContract(element), fields),
    routing: () => null,
  };
  return [site, roots];
}

/** One template a node renders over its own names: its site label, text and range. */
export type LocalSite = readonly [where: string, text: string, range: SourceRange | null];

/** Return an AGENT's `steer_inbox.render:`, else `null`. */
export function steerRender(nodeId: string, result: BuildResult): LocalSite | null {
  const node = result.node;
  if (!(node instanceof AgentNode) || node.steerRender === null) return null;
  const range =
    result.fieldRanges.get(siteKey("field", "steer_inbox.render")) ??
    result.fieldRanges.get(siteKey("field", STEER_INBOX_KEY)) ??
    result.nodeRange;
  return [`${result.siteName(nodeId, "steer_inbox")} render`, node.steerRender, range];
}

/** Return each prompt of a node. */
export function localSites(nodeId: string, result: BuildResult): LocalSite[] {
  const node = result.node;
  const sites: LocalSite[] = [];
  if (!(node instanceof AgentNode)) return sites;
  const franges = result.fieldRanges;
  const promptRange = franges.get(siteKey("field", "prompt")) ?? result.nodeRange;
  // `Verbatim` text is no template, so it reads nothing.
  if (isPromptText(node.prompt)) {
    if (typeof node.prompt === "string") sites.push([result.siteName(nodeId, "prompt"), node.prompt, promptRange]);
  } else {
    // A splice `${name}` has no steps, so only message texts are read.
    node.prompt.forEach((item, index) => {
      if (!("text" in item) || typeof item.text !== "string") return;
      const range = franges.get(siteKey("field", `prompt[${index}]`)) ?? promptRange;
      sites.push([`${result.siteName(nodeId, "prompt")}[${index}]`, item.text, range]);
    });
  }
  if (typeof node.systemPrompt === "string" && node.systemPrompt) {
    const range = franges.get(siteKey("field", "system_prompt")) ?? result.nodeRange;
    sites.push([result.siteName(nodeId, "system_prompt"), node.systemPrompt, range]);
  }
  return sites;
}

/**
 * Return the local-scope roots of node `nodeId`: its inputs (and an AGENT's variables), each tried
 * under every alternative, nullable when bound straight from a producer that may be skipped while
 * the node runs (from the authored root, not from a `:- null`), untyped by their un-narrowed
 * contracts.
 */
function localRoots(level: FieldReadLevel, nodeId: string, result: BuildResult): ReadRoots {
  const { skips, narrowing } = level;
  const locals = new Map(level.localContracts?.get(nodeId) ?? []);
  const base = new Map(level.baseLocals?.get(nodeId) ?? []);
  if (result.node instanceof AgentNode) {
    for (const variable of result.node.variables) {
      if (variable.contract === null) continue;
      locals.set(variable.name, new LocalInput([variable.contract]));
      base.set(variable.name, new LocalInput([variable.contract]));
    }
  }
  /** The producer a local is bound straight from, when it may be skipped while the node runs. */
  const skippedProducer = (local: string): string | null => {
    const source = locals.get(local)?.source ?? null;
    if (source === null) return null;
    const names = source.split(".");
    const producer = producerOfLevel(level, names.slice(0, poolRootLength(names)).join("."));
    return producer !== null && skips.maySkipWhileRunning([producer], nodeId) ? producer : null;
  };
  return {
    contracts: (local) => locals.get(local)?.alternatives,
    baseContract: (local) => {
      const alternatives = base.get(local)?.alternatives;
      return alternatives === undefined ? undefined : sameTypeContract(alternatives);
    },
    rootLength: () => 1,
    nullable: (local) => skippedProducer(local) !== null,
    why: (local) => {
      const producer = skippedProducer(local);
      return producer === null ? "it is Optional" : `node ${reprText(producer)} may be skipped while ${reprText(nodeId)} runs`;
    },
    untyped: (local, fields) => (base.get(local)?.alternatives ?? []).every((contract) => untypedAt(contract, fields)),
    routing: () => narrowing.environment(nodeId),
  };
}

/** Return the node a `<p>.output` or `<p>.new_messages` root reads, else `null`. */
function producerOfLevel(level: FieldReadLevel, root: string): string | null {
  const [head, field] = root.split(".");
  if (field === "output" && level.buildResults.has(head!)) return head!;
  if (field === NEW_MESSAGES && level.narrowing.producers.has(messagesKey(head!))) return head!;
  return null;
}

/** Return the first field-read error of a template string (`firstTreeError` per span), else `null`. */
function firstFieldReadError(
  text: unknown,
  roots: ReadRoots,
  registry: TypeRegistry,
  typeFn: TypeFn | null,
): FieldReadError | null {
  if (typeof text !== "string") return null;
  let segments;
  try {
    segments = scanTemplate(text);
  } catch (error) {
    // Reference validation reports a malformed template.
    if (error instanceof ExpressionError) return null;
    throw error;
  }
  for (const segment of segments) {
    if (!(segment instanceof Span)) continue;
    const error = firstTreeError(segment.tree, roots, registry, typeFn);
    if (error !== null) return error;
  }
  return null;
}

/**
 * Return the pool-scope roots node `nodeId` reads (`reader` names it in messages, `null` for "this
 * node"): producers, flow inputs and `item`, typed by the routing-narrowed view of the node,
 * nullable when the producer may be skipped while the node runs, untyped by their un-narrowed
 * contracts.
 */
function poolRoots(
  level: FieldReadLevel,
  nodeId: string,
  wiring: ReadonlyMap<string, unknown>,
  reader: string | null = nodeId,
): ReadRoots {
  const { buildResults, narrowing, skips } = level;
  const typeFn = level.typeFn ?? null;
  const [producers, inputs] = narrowing.forNode(nodeId);
  const node = buildResults.get(nodeId)?.node ?? null;
  const producerOf = (root: string) => producerOfLevel(level, root);
  const isRoot = (root: string): boolean =>
    producerOf(root) !== null || (root.startsWith("input.") && inputs.has(root.slice("input.".length)));
  return {
    contracts: (root) => {
      if (root === "item") {
        if (node === null || node.itemSourceKey === null) return undefined;
        return [itemContract(node, wiring, producers, inputs, typeFn)];
      }
      return isRoot(root) ? [referenceContract(root, producers, inputs)] : undefined;
    },
    baseContract: (root) => {
      if (root === "item") {
        if (node === null || node.itemSourceKey === null) return undefined;
        return itemContract(node, wiring, narrowing.producers, narrowing.inputs, typeFn);
      }
      return isRoot(root) ? referenceContract(root, narrowing.producers, narrowing.inputs) : undefined;
    },
    rootLength: poolRootLength,
    nullable: (root) => {
      const producer = producerOf(root);
      return producer !== null && skips.maySkipWhileRunning([producer], nodeId);
    },
    why: (root) => {
      const producer = producerOf(root);
      if (producer === null || !skips.maySkipWhileRunning([producer], nodeId)) return "it is Optional";
      return `node ${reprText(producer)} may be skipped while ${reader === null ? "this node" : reprText(reader)} runs`;
    },
    untyped: (root, fields) => {
      if (root === "item") {
        return untypedAt(itemContract(node, wiring, narrowing.producers, narrowing.inputs, typeFn), fields);
      }
      return untypedAt(referenceContract(root, narrowing.producers, narrowing.inputs), fields);
    },
    routing: () => narrowing.environment(nodeId),
  };
}
