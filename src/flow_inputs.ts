/**
 * A flow's inputs as a host sees them before it starts a run: their JSON Schema (`inputSchema`),
 * `runFlow`'s check of a run's inputs made with no log and no run (`checkInputs`), so a host can
 * refuse a bad start before it makes anything of its own, the inputs a model gave with each user
 * message in them signed by who gave them (`signInputs`), and the memory tools the flow can call on
 * each memory input (`memoryUses`), so a host can hold a flow to its own policy on a memory.
 *
 * `checkInputs` takes the inputs as `runFlow` takes them (`boundaryInputs`), checks the memory
 * instances as a run does before it opens them (`checkBindings`), and binds the inputs with START's
 * binder as a run's START binds them, so the two can't disagree. A flow input is always typed, so
 * its `contract` is never null.
 *
 * The user messages a model passes a run, in its inputs or in an answer, are signed by who passed
 * them, or refused (`SigningRefused`), by one walk of their declared types (`inputsSignedBy`,
 * `signedAs`), which `signInputs` and the child-flow driver share. Any other message there, which
 * only a run makes, is refused (`forgedRefusal`).
 *
 * Knows about: compile, compose, defaults, diagnostics, labels, memory, nodes, run, runtime, tools'
 * default people and typesys.
 */

import { localTypes, poolDeclaredTypes } from "./compile/declared_types.ts";
import { type Flow, nodeChildren, nodesWithFlowInputs } from "./compile/model.ts";
import { directReferencePathParts } from "./compile/output_contracts.ts";
import { ComposedFlow } from "./compose/build/pipeline.ts";
import { memoryGrantTools, memoryTypeTools } from "./compose/helpers/memory.ts";
import { current, type Env, processEnv, withEnv } from "./defaults.ts";
import { compareCodeUnits, reprText } from "./diagnostics.ts";
import { checkedLabel, labelsAlike } from "./labels.ts";
import type { MemoryContract } from "./memory/base.ts";
import { FileMemory } from "./memory/file.ts";
import { VectorDBMemory } from "./memory/vectordb.ts";
import { FORGED_MESSAGE, forgedMessageAt, isTextMessage } from "./nodes/agent/messages.ts";
import { argumentsSchema } from "./nodes/agent/structured.ts";
import { failureMessage, NodeAssertFailed } from "./nodes/base.ts";
import { BindingError, bindParams, copyValue } from "./nodes/binding.ts";
import { boundaryInputs, libraryRunMessage, startWiring } from "./run.ts";
import { canonicalTyped } from "./runtime/log.ts";
import { checkBindings, type MemoryBinding, memoryBindings } from "./runtime/memories.ts";
import { DEFAULT_PEOPLE } from "./tools/background.ts";
import { YianRangeError, YianTypeError } from "./typesys/errors.ts";
import type { JsonObject, JsonValue } from "./typesys/json.ts";
import { VariablePool } from "./typesys/pool.ts";
import { builtinType } from "./typesys/types.ts";
import {
  buildValueAs,
  fromHost,
  isDictType,
  isInboxType,
  isList,
  isListKind,
  isMemoryType,
  isPlainObject,
  isRecord,
  rejectDeepNesting,
  renderValuePath,
  setField,
  taggedMember,
  Type,
  TypeCheckError,
  type Value,
  type ValueRecord,
  ValueKind,
} from "./typesys/values.ts";

/** One input `checkInputs` refused. */
export interface InputError {
  /**
   * The input's name; `null` for the flow's `asserts:`, which read the inputs together, or for a
   * refusal of the inputs as a whole that no one input brings about.
   */
  readonly input: string | null;
  /** Why, as `runFlow` refuses it or fails its START with it. */
  readonly message: string;
}

/** What `checkInputs` found: the inputs as the flow reads them, or each input it refused. */
export type InputCheck =
  | { readonly ok: true; readonly inputs: Record<string, unknown> }
  | { readonly ok: false; readonly errors: readonly InputError[] };

/** `checkInputs` options. */
export interface CheckInputsOptions {
  /** The environment whose `YIAN_*` values the check reads, as `runFlow`'s `env`. */
  env?: Env | null;
  /**
   * `true` when the host binds the flow's memory inputs after the check: a memory input left out
   * counts as bound, as one given does, so it isn't refused as unbound and the asserts still run.
   * Default `false`.
   */
  memoriesBoundLater?: boolean;
}

/** `signInputs` options. */
export interface SignInputsOptions {
  /**
   * Who gave the inputs: the label each user message in them is signed with, one `labelRefusal`
   * takes that reads as none of `people`.
   */
  author: string;
  /** The run's people, as `runFlow`'s `background.people` gives them; `null` (the default) for `["the user"]`. */
  people?: readonly string[] | null;
  /**
   * The environment whose `YIAN_*` values the walk reads: the `env` the run gets, so it reads as many
   * levels as the run takes.
   */
  env?: Env | null;
}

/**
 * Return the JSON Schema of `flow`'s inputs: a closed object with one property per input, in
 * declaration order, and `required` listing each input that is neither Optional nor defaulted.
 *
 * An input's schema is the one its flow gives a model when an agent grants it as a tool, with a
 * copy of its `default` when it has one that JSON can write (no infinity); ints are `bigint`s. A
 * `file` slot, at any depth, is the file's JSON form, `{uri, mime, name}` with every key present,
 * marked `"x-yian-kind": "file"`. A memory input is `{"x-yian-kind": "memory", "x-yian-memory":
 * <its type>}`, with its item type's schema as `items` when it has one. An inbox input is
 * `{"x-yian-kind": "inbox", "items": <its message type's schema>}`, and is never in `required`,
 * since a run takes its messages through `send`. A host binds memories and inboxes itself.
 *
 * @throws TypeError when `flow` isn't a `ComposedFlow`.
 * @throws RangeError when `flow` is a library, or an input's type has no JSON Schema (one holding
 *   `None`), naming the input.
 */
export function inputSchema(flow: ComposedFlow): JsonObject {
  checkFlow(flow, "inputSchema");
  // Each input is an argument, so `argumentsSchema` writes the properties in order and `required`;
  // an inbox's argument is its message type, and a memory's its item type, or `Any` in its place.
  const args = flow.input.map((param) => {
    const { name, required } = param;
    const type = param.contract!.type;
    if (isInboxType(type)) return { name, type: type.element, required: false };
    if (isMemoryType(type)) return { name, type: type.element ?? Type.scalar(ValueKind.ANY), required };
    return { name, type, required };
  });
  let schema: JsonObject;
  try {
    schema = argumentsSchema(args, { file: fileSchema });
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    const arg = args.find((each) => !schemaFits(each));
    if (arg === undefined) throw error;
    throw new YianRangeError(`input ${reprText(arg.name)} has no JSON Schema: ${error.message}`, { cause: error });
  }
  const shown = schema["properties"] as Record<string, JsonObject>;
  const properties: JsonObject = {};
  for (const param of flow.input) {
    const type = param.contract!.type;
    let property = shown[param.name]!;
    if (isInboxType(type)) {
      property = { items: untitled(property), "x-yian-kind": "inbox" };
    } else if (isMemoryType(type)) {
      const items: JsonObject = type.element === undefined ? {} : { items: untitled(property) };
      property = { ...items, "x-yian-kind": "memory", "x-yian-memory": type.memory };
    } else if (param.hasDefault && finite(param.default)) {
      // A default is a yian value with no file in it (a file default is its JSON form), so JSON.
      const fallback = copyValue(param.default as Value) as JsonValue;
      property = sortedKeys({ ...property, default: fallback });
    }
    setField(properties, param.name, property);
  }
  return { ...schema, properties };
}

/** The schema of a `file` slot: the file's JSON form, every key present, marked as a file. */
function fileSchema(): JsonObject {
  const text = (): JsonObject => ({ anyOf: [{ type: "string" }, { type: "null" }] });
  return {
    additionalProperties: false,
    properties: { uri: { type: "string" }, mime: text(), name: text() },
    required: ["uri", "mime", "name"],
    type: "object",
    "x-yian-kind": "file",
  };
}

/** Whether `arg` alone has a JSON Schema. */
function schemaFits(arg: { name: string; type: Type; required: boolean }): boolean {
  try {
    argumentsSchema([arg], { file: fileSchema });
    return true;
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return false;
  }
}

/** Return `schema` without the `title` `argumentsSchema` gives an argument. */
function untitled(schema: JsonObject): JsonObject {
  const { title: _, ...rest } = schema;
  return rest;
}

/** Whether `value` holds no infinity, which JSON can't write. */
function finite(value: unknown): boolean {
  if (typeof value === "number") return Number.isFinite(value);
  if (typeof value !== "object" || value === null) return true;
  return Object.values(value).every(finite);
}

/** Return `schema` with its keys in code-unit order. */
function sortedKeys(schema: JsonObject): JsonObject {
  return Object.fromEntries(Object.entries(schema).sort(([a], [b]) => compareCodeUnits(a, b)));
}

/**
 * Check `inputs` as `runFlow` would check them as `flow`'s run inputs, with no log and no run:
 * unknown names, an inbox given a value, a memory given anything but an instance (or `null`, for an
 * Optional one), values that aren't yian values or nest too deep, the conversion of text, each
 * memory instance as a run checks it before it opens it (its type, and one item type for one
 * instance), required inputs, values that don't fit their types, defaults that don't fit theirs,
 * and the flow's `asserts:` on its inputs. Nothing is opened, so two instances with one identity
 * are left to the run. With `options.memoriesBoundLater`, a memory input left out isn't refused.
 *
 * @param inputs The object `runFlow` would be given, memory instances included.
 * @param options See `CheckInputsOptions`.
 * @returns `ok` with the inputs as the flow reads them (`input.<name>`): converted, with their
 *   defaults filled, each memory input as given and no inbox; else every input refused, each in the
 *   words `runFlow` would refuse it with, those the run refuses before its log first.
 * @throws TypeError when `flow` isn't a `ComposedFlow`, `inputs` isn't a record or is a Proxy, or a
 *   memory's class declares a malformed contract, as `runFlow` throws.
 * @throws RangeError when `flow` is a library.
 * @throws DefaultsError when a `YIAN_<NAME>` variable in `env` holds a value its entry doesn't accept.
 */
export async function checkInputs(
  flow: ComposedFlow,
  inputs: Readonly<Record<string, unknown>>,
  options: CheckInputsOptions = {},
): Promise<InputCheck> {
  checkFlow(flow, "checkInputs");
  return withEnv(options.env ?? processEnv, async () => {
    const errors: InputError[] = [];
    const taken = takeInputs(flow, inputs, errors);
    const refused = new Set(errors.map((error) => error.input));
    checkMemories(flow, inputs, refused, errors);
    const later = options.memoriesBoundLater ?? false;
    const record = bindStart(flow, inputs, taken, refused, later, errors);
    if (errors.length === 0) await checkAsserts(flow, record, errors);
    if (errors.length > 0) return { ok: false, errors };
    const checked: ValueRecord = {};
    for (const param of flow.input) {
      const type = param.contract!.type;
      if (isMemoryType(type) && Object.hasOwn(inputs, param.name)) {
        // The cast only satisfies `setField`: a memory's instance isn't a value.
        setField(checked, param.name, inputs[param.name] as Value);
      } else if (!isInboxType(type) && Object.hasOwn(record, param.name)) {
        setField(checked, param.name, record[param.name]!);
      }
    }
    return { ok: true, inputs: checked };
  });
}

/**
 * Return `inputs`, which a run of `flow` is to start with, as a new record with each user message in
 * them signed by `options.author`, as a child flow's start signs its owner's model's (`ChildFlows`).
 * Call it on the inputs a model gave, before `checkInputs` and `runFlow`: unsigned, a user message
 * there reaches the flow's agents as their own user's. Not on `checkInputs`' result, whose defaults,
 * the flow's own, it would sign too.
 *
 * Each input is read through its declared type. A user `Message` with no author is signed where the
 * type allows an author, and a `{role: user, text}` message becomes a signed `Message` where the type
 * takes one. Any other user message the type takes is refused, and so is a message of either role,
 * in any input, that carries an author or an action part, and one that only a run makes: an
 * assistant, tool or system turn, or a tool call or tool result part (`forgedMessageAt`), which
 * would reach the flow's agents as their own. An input that nests deeper than `env`'s
 * limit is refused too: the walk reads no deeper, and a run under a higher limit would take it. An
 * input `flow` doesn't declare, inputs that aren't a record and a memory input's instance come back
 * as given, for the run to refuse or bind.
 *
 * @param options See `SignInputsOptions`.
 * @throws SigningRefused For a message refused, with its `code` and its `path` in `inputs`.
 * @throws TypeError when `flow` isn't a `ComposedFlow`, the author isn't a string, or `people` isn't
 *   a list of names.
 * @throws RangeError when `flow` is a library, or `labelRefusal` refuses the author, or it reads as
 *   one of `people` (`labelsAlike`).
 * @throws DefaultsError when a `YIAN_<NAME>` variable in `env` holds a value its entry doesn't accept.
 */
export function signInputs(
  flow: ComposedFlow,
  inputs: Readonly<Record<string, unknown>>,
  options: SignInputsOptions,
): Record<string, unknown> {
  checkFlow(flow, "signInputs");
  const author = checkedLabel(options.author, "an author");
  const { people = null } = options;
  const names = isList(people) && people.every((name) => typeof name === "string" && name !== "");
  if (people !== null && !names) throw new YianTypeError("people must be a list of names");
  const person = (people ?? DEFAULT_PEOPLE).find((each) => labelsAlike(author, each) !== null);
  if (person !== undefined) throw new YianRangeError(`an author ${reprText(author)} reads as the person ${reprText(person)}`);
  return withEnv(options.env ?? processEnv, () => {
    const levels = current().maxValueNesting;
    if (isRecord(inputs)) refuseDeeper(flow, inputs, levels);
    return inputsSignedBy(flow, inputs, author, levels) as Record<string, unknown>;
  });
}

/**
 * Refuse a declared input in `inputs`, but a memory's, that nests deeper than `limit` levels, as a
 * run under that limit refuses it: the walk reads no deeper, so a run under a higher limit would take
 * a message there unsigned.
 *
 * @throws SigningRefused `unsigned_message`, at the first record or list past the limit.
 */
function refuseDeeper(flow: ComposedFlow, inputs: ValueRecord, limit: number): void {
  for (const param of flow.input) {
    if (isMemoryType(param.contract?.type) || !Object.hasOwn(inputs, param.name)) continue;
    try {
      rejectDeepNesting(inputs[param.name], `input ${reprText(param.name)}`, { limit });
    } catch (error) {
      if (!(error instanceof TypeCheckError)) throw error;
      const why = `value nests deeper than ${limit} levels, the limit for signing it, where each record and list is a level`;
      throw new SigningRefused("unsigned_message", why, [param.name, ...error.path]);
    }
  }
}

/**
 * Throw when `flow` can't run.
 *
 * @param caller The function that checks it, for the message.
 * @throws TypeError when `flow` isn't a `ComposedFlow`.
 * @throws RangeError when it is a library.
 */
function checkFlow(flow: ComposedFlow, caller: string): void {
  if (!(flow instanceof ComposedFlow)) throw new YianTypeError(`${caller} expects a ComposedFlow`);
  if (flow.library !== null) throw new YianRangeError(libraryRunMessage(flow));
}

/**
 * Return `inputs` as a run takes them (`boundaryInputs`), less each input it refuses, whose error
 * goes to `errors`. A memory input is left out, as the run leaves it out.
 *
 * @throws TypeError when `inputs` isn't a record or is a Proxy.
 */
function takeInputs(flow: ComposedFlow, inputs: unknown, errors: InputError[]): Record<string, unknown> {
  let whole: RangeError;
  try {
    return boundaryInputs(flow.input, inputs);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    whole = error;
  }
  // The run takes each input on its own, so taking each alone names every one it refuses: each own
  // property, since the run reads an inbox's or a memory's even when it isn't enumerable.
  const taken: ValueRecord = {};
  let named = false;
  for (const name of Object.getOwnPropertyNames(inputs)) {
    // The property as given, so an accessor's getter never runs.
    const alone = Object.defineProperty({}, name, Object.getOwnPropertyDescriptor(inputs, name)!);
    try {
      const one = boundaryInputs(flow.input, alone);
      if (Object.hasOwn(one, name)) setField(taken, name, one[name] as Value);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      errors.push({ input: name, message: error.message });
      named = true;
    }
  }
  if (!named) errors.push({ input: null, message: whole.message });
  return taken;
}

/**
 * Check each memory instance `inputs` gives as a run checks them before it opens them
 * (`checkBindings`), each with the ones before it that passed, so a refusal names its input and
 * goes to `errors`. An input in `refused` isn't checked.
 *
 * @throws TypeError when a memory's class declares a malformed contract, as `runFlow` throws.
 */
function checkMemories(
  flow: ComposedFlow,
  inputs: Readonly<Record<string, unknown>>,
  refused: ReadonlySet<string | null>,
  errors: InputError[],
): void {
  const hostTypes = memoryTypeTools(flow.memoryTypes);
  const passed: MemoryBinding[] = [];
  for (const binding of memoryBindings(flow.input.filter((param) => !refused.has(param.name)), inputs)) {
    try {
      checkBindings([...passed, binding], hostTypes);
      passed.push(binding);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      errors.push({ input: binding.input, message: error.message });
    }
  }
}

/**
 * Bind START over the `taken` inputs as a run's START binds them, each input on its own so every
 * one that fails is named, and return the bound record. An input in `refused` isn't bound, nor is a
 * memory input `inputs` gives, or any memory input when the host binds them `later`: the run binds
 * the value it records when it opens the memory.
 */
function bindStart(
  flow: ComposedFlow,
  inputs: Readonly<Record<string, unknown>>,
  taken: Readonly<Record<string, unknown>>,
  refused: ReadonlySet<string | null>,
  later: boolean,
  errors: InputError[],
): ValueRecord {
  const compiled = flow.compiled;
  const start = compiled.nodes.get(compiled.startId)!;
  // The pool a run's START reads: the inputs as the run commits them, records' keys in order.
  const pool = new VariablePool(compiled.startId);
  pool.store.set(compiled.startId, canonicalTyped(taken, null)[1]);
  const wiring = new Map(Object.entries(startWiring(flow.input, taken)));
  // The options the engine binds a node's params with (`bindNode` in runtime/eval_node.ts); START
  // reads no reference through a resolver.
  const options = { types: start.types, labels: start.bindingLabels, declared: poolDeclaredTypes(compiled) };
  const record: ValueRecord = {};
  for (const param of start.params ?? []) {
    const memory = isMemoryType(param.contract!.type);
    if (refused.has(param.name) || (memory && (later || Object.hasOwn(inputs, param.name)))) continue;
    try {
      const bound = bindParams([param], wiring, pool, options);
      if (Object.hasOwn(bound, param.name)) setField(record, param.name, bound[param.name]!);
    } catch (error) {
      if (!(error instanceof BindingError)) throw error;
      errors.push({ input: param.name, message: failureMessage(error) });
    }
  }
  return record;
}

/** Check the flow's `asserts:` on its inputs against START's bound `record`, as its START does. */
async function checkAsserts(flow: ComposedFlow, record: ValueRecord, errors: InputError[]): Promise<void> {
  const compiled = flow.compiled;
  const start = compiled.nodes.get(compiled.startId)!;
  try {
    await start.run(record, { localTypes: localTypes(compiled, start) });
  } catch (error) {
    if (!(error instanceof NodeAssertFailed)) throw error;
    errors.push({ input: null, message: failureMessage(error) });
  }
}

/** Why a message a run is given is refused (`SigningRefused`). */
export type SigningRefusal = "signed_message" | "unsigned_message" | "forged_message";

/**
 * A message refused where it was passed to a run: one that carries an author or an action part,
 * which only its host may sign (`signed_message`), a user message that can't be signed, which
 * would reach an agent with no author (`unsigned_message`), or one that only a run makes, which
 * would reach an agent as its own turn (`forged_message`). Its message says why, to the model that
 * passed it, and where.
 */
export class SigningRefused extends YianRangeError {
  override name = "SigningRefused";
  /** Why it was refused. */
  readonly code: SigningRefusal;
  /** Where, as a value path in what was passed (`["said", 0, "author"]`); `[]` for the whole value. */
  readonly path: readonly (string | number)[];

  /** Refuse with `code` for `why`, at `path`, which the message names when it isn't empty. */
  constructor(code: SigningRefusal, why: string, path: readonly (string | number)[]) {
    super(path.length === 0 ? why : `${why} (at ${renderValuePath(path)})`);
    this.code = code;
    this.path = Object.freeze([...path]);
  }
}

/** Why a message that carries an author or an action part is refused. */
const SIGNED = "a message you pass can't carry an author or an action part";

/** The built-in `Message` type. */
const MESSAGE = builtinType("Message")!;

/**
 * `inputs`, given for a run of `flow`, with each user message in them signed by `label` where its
 * input's declared type allows an author (`signedAs`), as a new record. Inputs that aren't a record
 * come back as given, and so does an input `flow` doesn't declare, for the run to refuse, and a
 * memory input, which holds the host's own instance and is never read. Only `levels` levels below
 * the inputs are read, the most a run takes.
 *
 * @throws SigningRefused `signed_message` for a message in them that carries an author or an action
 *   part (`signedMessageAt`), `forged_message` for one that only a run makes (`forgedMessageAt`),
 *   and `unsigned_message` for a user message an input's type would take unsigned.
 */
export function inputsSignedBy(flow: ComposedFlow, inputs: unknown, label: string, levels: number): unknown {
  if (!isRecord(inputs)) return inputs;
  const types = new Map(flow.input.map((param) => [param.name, param.contract?.type ?? null]));
  const read = (name: string) => !isMemoryType(types.get(name));
  const entries = Object.entries(inputs);
  const readable = Object.fromEntries(entries.filter(([name]) => read(name)));
  const signed = signedMessageAt(readable, levels);
  if (signed !== null) throw new SigningRefused("signed_message", SIGNED, signed);
  // Each input on its own: the record of inputs is no message, whatever its names.
  for (const [name, value] of Object.entries(readable)) {
    const forged = forgedRefusal(value, levels - 1, [name]);
    if (forged !== null) throw forged;
  }
  const sign = (name: string, value: unknown) =>
    types.has(name) && read(name) ? signedAs(types.get(name)!, value, label, levels - 1, [name]) : value;
  return Object.fromEntries(entries.map(([name, value]) => [name, sign(name, value)]));
}

/**
 * `value`'s first message that carries an author or an action part (`signedMessageAt`), refused as
 * `signed_message`; `null` when none does.
 */
export function signedRefusal(value: unknown, levels: number): SigningRefused | null {
  const at = signedMessageAt(value, levels);
  return at === null ? null : new SigningRefused("signed_message", SIGNED, at);
}

/**
 * `value`'s first message that only a run makes (`forgedMessageAt`), refused as `forged_message` at
 * its path below `path`; `null` when none is. Only `levels` levels below `value` are read.
 */
export function forgedRefusal(
  value: unknown,
  levels: number,
  path: readonly (string | number)[] = [],
): SigningRefused | null {
  const at = forgedMessageAt(value, levels, path);
  return at === null ? null : new SigningRefused("forged_message", FORGED_MESSAGE, at);
}

/**
 * Where in `value` an object that reads as a message carries an author or an action part, as a
 * value path; `null` when none does. A message is a `Message` (`checkMessage`), or a `{role, text}`
 * one a prompt splices in (`isTextMessage`), whose author it would drop. The value is read, not the
 * type the question declares: an untyped answer reaches an agent as a message too. Only the host
 * signs a message. Only `levels` levels below `value` are read: a run refuses a value that nests
 * deeper.
 */
function signedMessageAt(
  value: unknown,
  levels: number,
  path: readonly (string | number)[] = [],
): (string | number)[] | null {
  if (typeof value !== "object" || value === null) return null;
  const { author, parts } = value as { author?: unknown; parts?: unknown };
  const authored = author !== undefined && author !== null;
  const action = Array.isArray(parts) ? parts.findIndex((part) => (part as { type?: unknown } | null)?.type === "action") : -1;
  if (authored && isTextMessage(value)) return [...path, "author"];
  // The shape first, as it is cheap; then the whole value must be a `Message`.
  if ((authored || action !== -1) && isMessage(value)) {
    return authored ? [...path, "author"] : [...path, "parts", action];
  }
  if (levels <= 0) return null;
  for (const [key, item] of Array.isArray(value) ? value.entries() : Object.entries(value)) {
    const at = signedMessageAt(item, levels - 1, [...path, key]);
    if (at !== null) return at;
  }
  return null;
}

/** Why a user `Message` is refused where its type takes it but can't hold the signer's author. */
const UNAUTHORED = "a user message you pass is signed by you, so pass it only where its type takes an author";

/** Why a `{role: user, text}` message is refused where it can't become a signed `Message`. */
const UNSIGNED_TEXT =
  "a {role: user, text} message you pass is signed by you as a Message, so give it only role and text, " +
  "and pass it only where its type takes a Message";

/** Why a `{role: user, text}` message is refused when the `Message` it becomes nests too deep. */
const TEXT_TOO_DEEP =
  "a {role: user, text} message you pass is signed by you as a Message, two levels deeper than you passed it " +
  "and past the nesting limit: pass it higher up";

/**
 * `value` with each user message in it that has no author signed by `label`: every object, at any
 * depth, that reads as a user `Message` with no `author` (`unsignedMessage`), and every
 * `{role: user, text}` message, which becomes a signed `Message` (`signedText`). What the owner's
 * model passes speaks as the owner, never as the child's own user. A message with an author is
 * `signedMessageAt`'s to refuse. Only `levels` levels below `value` are read, as there. A value
 * with nothing to sign comes back as it is, itself.
 *
 * @throws SigningRefused For a `{role: user, text}` message that `signedText` refuses.
 */
function signedBy(value: unknown, label: string, levels: number, path: readonly (string | number)[]): unknown {
  // Only JSON's arrays and objects: a host's value, such as a `FileRef`, stays as it is.
  if (!Array.isArray(value) && !isRecord(value)) return value;
  if (isUserText(value)) return signedText(null, value, label, levels, path);
  // A signed message's fields are read too: a flow may splice in any value inside it.
  const own = unsignedMessage(value) ? { ...value, author: label } : value;
  if (levels <= 0) return own;
  return eachSigned(own, (item, at) => signedBy(item, label, levels - 1, [...path, at]));
}

/**
 * `value`, of the declared type `type`, with each user message in it that has no author signed by
 * `label`, or refused where the type would take it unsigned. A child can narrow, cast or widen a
 * value before a prompt splices it in, so any user message the type takes may reach an agent as
 * one, whatever the type says.
 *
 * - A type that says nothing of its value's shape (`Any`, `object`, a list of no item type, or no
 *   type: `null`) signs any, as `signedBy` does.
 * - A record type whose `author` field takes the label, such as `Message`, signs a value that
 *   reads as a user `Message` with none (`unsignedMessage`), and so does a dict whose value type
 *   takes it. One that takes the value but not the label refuses it.
 * - A `{role: user, text}` message becomes a signed `Message` where the type takes one, and is
 *   refused where the type takes it as it is (`signedText`).
 * - A list, a dict or a record is read through its items, values or fields; a union through the
 *   one member the value is read as (`signingMember`), so nested unions cost no more than the
 *   value's size.
 *
 * A value the type doesn't take is left as given, for the check to refuse. Only `levels` levels
 * below `value` are read, as `signedBy` reads them. A value with nothing to sign comes back as it
 * is, itself.
 *
 * @throws SigningRefused For a user message the type would take unsigned.
 */
export function signedAs(
  type: Type | null,
  value: unknown,
  label: string,
  levels: number,
  path: readonly (string | number)[],
): unknown {
  if (!Array.isArray(value) && !isRecord(value)) return value;
  if (type === null || shapeless(type)) return signedBy(value, label, levels, path);
  if (isUserText(value)) return signedText(type, value, label, levels, path);
  if (type.members !== undefined) {
    const member = isRecord(value) ? signingMember(type.members, value, label) : null;
    return member === null ? value : signedAs(member, value, label, levels, path);
  }
  if (type.fields !== undefined && isRecord(value)) {
    let own: ValueRecord = value;
    if (unsignedMessage(value)) {
      const author = type.fields.get("author");
      if (author !== undefined && fits(author, label)) own = { ...value, author: label };
      else if (fits(type, value)) throw new SigningRefused("unsigned_message", UNAUTHORED, path);
    }
    if (levels <= 0) return own;
    // A field the type doesn't have is the check's to refuse.
    return eachSigned(own, (item, key) => {
      const field = type.fields!.get(key as string);
      return field === undefined ? item : signedAs(field, item, label, levels - 1, [...path, key]);
    });
  }
  if (isListKind(type.kind) && type.element !== undefined && Array.isArray(value) && levels > 0) {
    return eachSigned(value, (item, at) => signedAs(type.element!, item, label, levels - 1, [...path, at]));
  }
  if (isDictType(type) && isRecord(value)) {
    // A dict takes a user message itself as a dict whose `author` key is one of its values.
    let own: ValueRecord = value;
    if (unsignedMessage(value)) {
      if (fits(type.element, label)) own = { ...value, author: label };
      else if (fits(type, value)) throw new SigningRefused("unsigned_message", UNAUTHORED, path);
    }
    if (levels <= 0) return own;
    return eachSigned(own, (item, at) => signedAs(type.element, item, label, levels - 1, [...path, at]));
  }
  return value;
}

/**
 * The member of a union of `members` that `signedAs` reads `value` as: the one its tag picks in a
 * tagged union, as the check picks it. In an untagged union, when `value` is itself a user
 * `Message` (`unsignedMessage`), the first member that takes it signed by `label`, as the run then
 * reads it; else the first that takes `value` as it is. A message nested deeper is read only as
 * that member's type says. `null` when no member does: the check refuses it.
 */
function signingMember(members: readonly Type[], value: ValueRecord, label: string): Type | null {
  const tagged = taggedMember(members, value);
  if (tagged !== null) return tagged[1];
  if (unsignedMessage(value)) {
    const signed = { ...value, author: label };
    const taking = members.find((member) => fits(member, signed));
    if (taking !== undefined) return taking;
  }
  return members.find((member) => fits(member, value)) ?? null;
}

/** Whether `value` is a `{role: user, text}` message, which a prompt splices in as a user turn with no author. */
function isUserText(value: unknown): value is ValueRecord & { text: string } {
  return isTextMessage(value) && value.role === "user";
}

/**
 * The `{role: user, text}` message `value` as a user `Message` holding its text, signed by
 * `label`, where `type` takes that `Message` (`null`, no type, takes any). Where `type` takes
 * neither, or its text is no yian value, `value` as given, for the check to refuse.
 *
 * @throws SigningRefused When `value` holds more than `role`, `text` and a null `author`, which the
 *   `Message` would drop; when `type` takes `value` as it is, so a child could splice it in as a
 *   user turn with no author; or when the `Message`, two levels deeper than `value`, would nest
 *   past the `levels` below it.
 */
function signedText(
  type: Type | null,
  value: ValueRecord & { text: string },
  label: string,
  levels: number,
  path: readonly (string | number)[],
): unknown {
  // Not a yian value: the run's check refuses it at the text the model passed, not in its `Message`.
  if (!value.text.isWellFormed()) return value;
  const kept = (key: string, item: unknown) => key === "role" || key === "text" || (key === "author" && item == null);
  const plain = Object.entries(value).every(([key, item]) => kept(key, item));
  const signed = { role: "user", parts: [{ type: "text", text: value.text }], author: label };
  if (plain && (type === null || fits(type, signed))) {
    // Its parts and their part are two levels the run counts against its limit.
    if (levels < 2) throw new SigningRefused("unsigned_message", TEXT_TOO_DEEP, path);
    return signed;
  }
  if (type === null || fits(type, value)) throw new SigningRefused("unsigned_message", UNSIGNED_TEXT, path);
  return value;
}

/** Whether `value` reads as a user `Message` with no author, which the owner's label signs. */
function unsignedMessage(value: unknown): value is ValueRecord {
  if (!isRecord(value) || value["role"] !== "user") return false;
  return (value["author"] === undefined || value["author"] === null) && isMessage(value);
}

/** `value` with `sign` applied to each of its items or fields, by index or key; `value` itself when none changed. */
function eachSigned(value: unknown[] | ValueRecord, sign: (item: unknown, at: number | string) => unknown): unknown {
  if (Array.isArray(value)) {
    const items = value.map(sign);
    return items.every((item, index) => item === value[index]) ? value : items;
  }
  const entries = Object.entries(value);
  const signed = entries.map(([key, item]) => [key, sign(item, key)] as const);
  return signed.every(([, item], index) => item === entries[index]![1]) ? value : Object.fromEntries(signed);
}

/** Whether `type` says nothing of its value's shape: `Any`, `object`, or a list with no item type. */
function shapeless(type: Type): boolean {
  if (type.kind === ValueKind.ANY || isPlainObject(type)) return true;
  return isListKind(type.kind) && type.element === undefined;
}

/**
 * Whether `value` fits `type` as a run takes it from its host (`fromHost`), which reads a JSON
 * number that is a safe integer as an `int`.
 */
export function fits(type: Type, value: unknown): boolean {
  try {
    buildValueAs(type, fromHost(value, "value"));
    return true;
  } catch (error) {
    if (error instanceof TypeCheckError) return false;
    throw error;
  }
}

/**
 * Whether `value` reads as a `Message`. Its shape is read first, a record of `Message`'s fields with
 * a list of parts, as `fits` copies all of a value: a record that isn't one, however much it holds,
 * costs no more than its keys.
 */
function isMessage(value: unknown): boolean {
  if (!isRecord(value) || !Array.isArray(value["parts"])) return false;
  return Object.keys(value).every((key) => MESSAGE.fields!.has(key)) && fits(MESSAGE, value);
}

/** What a flow can do with one of its memory inputs. */
export interface MemoryUse {
  /** The memory tools a node can call on it, by their own names (`read`, `append`), sorted, each once. */
  readonly tools: readonly string[];
  /** Whether one of them writes: a contract an input of its type can be bound to marks it `write`. */
  readonly writes: boolean;
}

/**
 * Return what `flow` can do with each of its memory inputs, in declaration order, with nothing run
 * and nothing opened: the memory tools an AGENT or TOOL node can call on it, in the flow or in any
 * child flow a `call`, `loop` or `map` wires it into, under the child's own name for it, and
 * whether one of them writes. A tool writes when any class of the input's type the flow can bind
 * marks it `write`: the built-in contract, or one of `flow.memoryTypes`. A library's def counts
 * once a flow calls it; a flow granted as a tool takes no memory, so it adds none. An input no node
 * calls a tool on lists none.
 *
 * @throws TypeError when `flow` isn't a `ComposedFlow`.
 * @throws RangeError when `flow` is a library, or a node calls a tool on a memory input whose type
 *   the flow wasn't loaded with, as a recorded flow's host type is.
 */
export function memoryUses(flow: ComposedFlow): Record<string, MemoryUse> {
  checkFlow(flow, "memoryUses");
  const reach = memoryReach(flow);
  const uses: [string, MemoryUse][] = [];
  for (const param of flow.input) {
    const type = param.contract!.type;
    if (!isMemoryType(type)) continue;
    // Each child input this one reaches, once: a graph built in code may hold a cycle.
    const tools = new Set<string>();
    let granted = false;
    const seen = new Map<Flow, Set<string>>();
    const stack: [Flow, string][] = [[flow.compiled, param.name]];
    while (stack.length > 0) {
      const [graph, input] = stack.pop()!;
      let done = seen.get(graph);
      if (done === undefined) seen.set(graph, (done = new Set()));
      if (done.has(input)) continue;
      done.add(input);
      const found = reach.get(graph)?.get(input);
      if (found === undefined) continue;
      for (const tool of found.tools) tools.add(tool);
      granted ||= found.granted;
      stack.push(...found.into);
    }
    const contracts = memoryContracts(flow, type.memory);
    if (granted && contracts.length === 0) {
      throw new YianRangeError(
        `memory input ${reprText(param.name)} is a ${type.memory}, a type this flow wasn't loaded with; load the ` +
          "flow with loadFlow and pass its class in memoryTypes",
      );
    }
    const writes = contracts.some((contract) => contract.tools.some((spec) => spec.write && tools.has(spec.name)));
    uses.push([param.name, { tools: [...tools].sort(compareCodeUnits), writes }]);
  }
  return Object.fromEntries(uses);
}

/**
 * One memory input of one flow: the tools its own nodes call on it, whether one grants it at all
 * (a whole grant of a type the load doesn't know names no tool), and the child inputs it is wired to.
 */
interface MemoryReach {
  readonly tools: Set<string>;
  granted: boolean;
  readonly into: [Flow, string][];
}

/**
 * Return each memory input of `flow` and of each child flow it holds, by flow and then input: the
 * tools the flow's own nodes call on it, whether one grants it, and each child flow's memory input
 * a node wires it to.
 */
function memoryReach(flow: ComposedFlow): Map<Flow, Map<string, MemoryReach>> {
  const hostTools = memoryTypeTools(flow.memoryTypes);
  const reach = new Map<Flow, Map<string, MemoryReach>>();
  const at = (graph: Flow, input: string): MemoryReach => {
    let inputs = reach.get(graph);
    if (inputs === undefined) reach.set(graph, (inputs = new Map()));
    let found = inputs.get(input);
    if (found === undefined) inputs.set(input, (found = { tools: new Set(), granted: false, into: [] }));
    return found;
  };
  for (const { node, inputs, flow: graph } of nodesWithFlowInputs(flow.compiled)) {
    for (const grant of node.memoryGrants()) {
      const found = at(graph, grant.input);
      found.granted = true;
      for (const tool of memoryGrantTools(grant, inputs, hostTools)) found.tools.add(tool);
    }
    const wiring = graph.wiring.get(node.id);
    for (const child of nodeChildren(node)) {
      for (const param of child.flow.nodes.get(child.flow.startId)?.params ?? []) {
        if (!isMemoryType(param.contract?.type)) continue;
        // A memory passes to a child only whole, as the lone `${input.<name>}` of a memory input.
        const parts = directReferencePathParts(wiring?.get(param.name));
        if (parts?.length !== 2 || parts[0] !== "input" || !isMemoryType(inputs.get(parts[1]!))) continue;
        at(graph, parts[1]!).into.push([child.flow, param.name]);
      }
    }
  }
  return reach;
}

/**
 * Return the contracts of memory type `type` that a `flow` input of that type may be bound to: the
 * built-in one, and each of the classes `flow` was loaded with that declares it; none for a type
 * the flow doesn't know.
 */
function memoryContracts(flow: ComposedFlow, type: string): MemoryContract[] {
  const contracts = [FileMemory.contract, VectorDBMemory.contract, ...flow.memoryTypes.map((cls) => cls.contract)];
  return contracts.filter((contract) => contract.type === type);
}
