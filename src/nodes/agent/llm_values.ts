/**
 * Values (`${...}`) in an AGENT's `llm_config` layers: leaves, contribution, carrying, resolving.
 *
 * A layer is a plain record (all literal), a `ValueTemplate` (fields, block fields or whole
 * blocks from values), or a `Binding` (the whole record from one value). The helpers here find a
 * layer's value leaves and the references they read, decide which lower-layer values a higher
 * layer leaves able to contribute, carry an agent's node and own-flow layers as one reserved
 * binding, resolve that binding against a pool, check the resolved layers, merge a call-time agent's,
 * and bind an agent start's config to its connection. Precedence and merge granularity follow `mergeLlmConfig`.
 *
 * Knows about: diagnostics, expr, llm_clients, nodes/binding, nodes/contracts and typesys.
 */

import { type OriginRef, reprText } from "../../diagnostics.ts";
import { type DeclaredTypes, ExpressionError, exprRefsOf, scanTemplate } from "../../expr/index.ts";
import { Span, type TemplateSegment } from "../../expr/template.ts";
import {
  credentialFieldError,
  LLMConfig,
  mergeLlmConfig,
  SUPPORTED_LLM_PROVIDERS,
} from "../../llm_clients/config.ts";
import { ConnectionFault } from "../../llm_clients/auth/common.ts";
import {
  type AgentConfig,
  bindConnection,
  blockProblem,
  checkModelConfig,
  type Connection,
  type ConnectionView,
  missingModelMessage,
  otherProvider,
  refusedBlock,
} from "../../llm_clients/connection.ts";
import { requireConcreteSelection, resolveAgentConfig, validateLayer } from "../../llm_clients/layers.ts";
import { locatedBlockProblems, PROVIDER_BLOCKS, ValidationError } from "../../llm_clients/provider_blocks.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import {
  isRecord,
  typeName,
  type Type,
  unionField,
  type Value,
  ValueKind,
  type ValueRecord,
  VariablePool,
} from "../../typesys/index.ts";
import { setField } from "../../typesys/values.ts";
import { BindingError, resolveSource } from "../binding.ts";
import { Binding, iterSourceStrings, sameItems, type ValuePath, ValueTemplate } from "../contracts.ts";

/** Says whether a value leaf's value, or the part at a path inside it, may be null or absent. */
export type Nullable = (leaf: unknown, inner: ValuePath) => boolean;

/** Names a field of a layer in an error message, from its path in the layer. */
export type FieldWhere = (field: ValuePath) => string;

/** The reserved AGENT wiring key that carries the node and own-flow layers. */
export const LLM_CONFIG_KEY = "__llm_config";

/** Why a credential field may not come from a value. */
export const CREDENTIAL_FROM_VALUE =
  "credentials and where they are sent come from a saved connection (`yian connection add NAME`) or the run's environment";

/**
 * Return why a whole-record `llm_config` value whose type declares the fields `names` is refused
 * for a credential one, or `null`.
 */
export function declaredCredentialError(names: Iterable<string>): string | null {
  const credential = credentialFieldError(Object.fromEntries([...names].map((name) => [name, null])));
  if (credential === null) return null;
  const [field, message] = credential;
  return `its type declares \`${field}\`; ${message}`;
}

/**
 * What run start fixes for an agent whose `llm_config` resolves only when it runs. Instances are
 * frozen.
 *
 * `path` is the agent's static path. `base` holds the layers below the agent's node and own-flow
 * layers: the enclosing flows' layers and the host layer, merged; empty under `inherit: false`.
 * `template` is the agent's reserved `__llm_config` binding, as written.
 */
export class CallTimeLLM {
  readonly path: string;
  readonly base: Readonly<Record<string, unknown>>;
  readonly template: Binding;

  constructor(fields: { path: string; base: Readonly<Record<string, unknown>>; template: Binding }) {
    this.path = fields.path;
    this.base = fields.base;
    this.template = fields.template;
    Object.freeze(this);
  }
}

/**
 * Return whether a layer leaf is a value rather than a literal.
 *
 * A value is a template string holding a `${...}` span, or a typed `Binding` whose source holds
 * one. A tagged literal and span-free text are literals.
 */
export function isValue(leaf: unknown): boolean {
  if (typeof leaf === "string") return hasSpan(leaf);
  return leaf instanceof Binding && dynamic(leaf.source);
}

/**
 * Pair each value in a layer with its field path.
 *
 * A whole record is the empty path, a whole block `[block]`, a field `[field]`, and a block
 * field `[block, field, ...]` down to the value. A plain record or `null` layer has no values.
 *
 * @param layer A layer: record, `ValueTemplate`, `Binding` or `null`.
 * @returns `[path, leaf]` pairs (the leaf is the template string or typed `Binding`), in tree
 *   order.
 */
export function valueLeaves(layer: unknown): [ValuePath, unknown][] {
  const leaves: [ValuePath, unknown][] = [];
  if (layer instanceof ValueTemplate) collectLeaves(layer.value, [], leaves);
  else if (layer instanceof Binding && isValue(layer)) leaves.push([[], layer]);
  return leaves;
}

/**
 * Return the reference paths a layer's values read, once each, in source order.
 *
 * @param layer A layer: record, `ValueTemplate`, `Binding` or `null`.
 * @returns Paths such as `input.m` or `pick.output`.
 * @throws {ExpressionError} A `${...}` span does not parse.
 */
export function layerRefs(layer: unknown): string[] {
  if (isRecord(layer) || layer === null) return [];
  const refs = new Set<string>();
  for (const [, text] of iterSourceStrings(layer)) {
    for (const ref of exprRefsOf(text)) refs.add(ref);
  }
  return [...refs];
}

/**
 * Return whether every value in a layer reads only its flow's inputs (`input.*`).
 *
 * A layer without values reads nothing, so it qualifies.
 *
 * @param layer A layer: record, `ValueTemplate`, `Binding` or `null`.
 * @returns `true` when no reference has a head other than `input`.
 * @throws {ExpressionError} A `${...}` span does not parse.
 */
export function readsOnlyInputs(layer: unknown): boolean {
  return layerRefs(layer).every((ref) => ref.split(".", 1)[0] === "input");
}

/**
 * Return whether a value of `typ` may be null, or lack the part at `inner`.
 *
 * Each step reads a record field, which must be required and non-`Optional`, or a field every
 * member of a union of records has. Any other step, and an unknown type, may be absent.
 *
 * @param typ The value's type; `null` when it is not known.
 * @param inner Field names inside the value; defaults to empty.
 * @returns `true` unless the value, and every step down `inner`, is present.
 */
export function typeNullable(typ: Type | null, inner: ValuePath = []): boolean {
  if (typ === null) return true;
  let current = typ;
  for (const segment of inner) {
    if (admitsNone(current)) return true;
    if (current.members !== undefined) {
      const read = unionField(current, String(segment));
      if (read.kind !== "read" || read.type === null) return true;
      current = read.type;
      continue;
    }
    if (typeof segment !== "string") return true;
    const field = current.fields?.get(segment);
    if (field === undefined || !current.required?.has(segment)) return true;
    current = field;
  }
  return admitsNone(current);
}

/**
 * A `Nullable` that knows only the types tags declare.
 *
 * A typed `Binding` answers from its contract; any other leaf may be null.
 *
 * @returns Whether the value, or its part at `inner`, may be null or absent.
 */
export function contractNullable(leaf: unknown, inner: ValuePath): boolean {
  if (leaf instanceof Binding && leaf.contract !== null) return typeNullable(leaf.contract.type, inner);
  return true;
}

/**
 * A `Nullable` that answers from the static type of each value in `layer`.
 *
 * @param layer The layer whose value leaves are asked about.
 * @param types Each value leaf's type by its field path; `null` is not proven, so the value may
 *   be null. A leaf whose path is missing answers as `contractNullable` does.
 * @returns Whether a leaf of `layer`, or its part at a path, may be null or absent.
 */
export function typesNullable(layer: unknown, types: readonly (readonly [ValuePath, Type | null])[]): Nullable {
  // A `Binding` leaf is matched by identity, a text leaf by its text: equal texts read the same
  // value.
  const paths = new Map<unknown, ValuePath>(valueLeaves(layer).map(([path, leaf]) => [leaf, path]));

  return (leaf, inner) => {
    const path = paths.get(leaf);
    const entry = path === undefined ? undefined : types.find(([typed]) => sameItems(typed, path));
    if (entry === undefined) return contractNullable(leaf, inner);
    return typeNullable(entry[1], inner);
  };
}

/**
 * Return `lower` without the values `higher` always overrides.
 *
 * A value sets one merge field: a top-level key, or a provider block's field (a deeper value sets
 * the block field it is inside). It can't contribute when `higher` sets that field to a non-null
 * literal, or to a value that can't be null. A higher whole block or whole record shields the
 * field only when it can't be null and its type declares the field as present and non-null. A
 * lower whole block or whole record always contributes, since a partial higher layer leaves the
 * rest of it. By `mergeLlmConfig` a `connection` `higher` always sets also shields a lower `provider`
 * and `model`, and nothing else shields a `provider`: a lower one that differs drops the connection
 * and model below it, even when `higher` sets its own.
 *
 * @param lower The lower-precedence layer.
 * @param higher The layer above it for the same agent.
 * @param nullable Whether a higher value leaf, or a part of it, may be null or absent.
 * @returns `lower` itself when every value can contribute; otherwise a `ValueTemplate` without
 *   the shielded fields and their origins.
 */
export function contributing(lower: unknown, higher: unknown, nullable: Nullable): unknown {
  const shielded: ValuePath[] = [];
  for (const [path] of valueLeaves(lower)) {
    const field = mergeField(path);
    if (field !== null && shieldedBy(field).some((each) => shields(higher, each, nullable)) && !shielded.some((seen) => sameItems(seen, field))) {
      shielded.push(field);
    }
  }
  if (shielded.length === 0) return lower;
  // Only template layers have field values.
  return withoutFields(lower as ValueTemplate, shielded);
}

/**
 * Build the reserved binding that carries an agent's node and own-flow layers.
 *
 * The template is `{node: <node layer>, flow: <flow layer>}`, each carried whole with its
 * literal fields; only flow values the node layer always overrides are dropped. Under
 * `inherit: false` the flow part is left out, as it is when nothing of the flow layer is left.
 * Literal text is escaped so it resolves to itself, and origins are re-keyed under `node` and
 * `flow`.
 *
 * @param nodeLayer The agent's own layer.
 * @param flowLayer The layer of the flow the agent is written in.
 * @param inherit The agent's literal `inherit`.
 * @param nullable Whether a node-layer value leaf may be null or absent.
 * @returns The binding, or `null` when no value can reach the agent.
 */
export function splitLayers(
  nodeLayer: unknown,
  flowLayer: unknown,
  inherit: boolean,
  nullable: Nullable,
): Binding | null {
  const flow = inherit ? contributing(flowLayer, nodeLayer, nullable) : null;
  if (valueLeaves(nodeLayer).length === 0 && valueLeaves(flow).length === 0) return null;
  const tree: Record<string, unknown> = {};
  const origins: [ValuePath, OriginRef][] = [];
  for (const [part, layer] of [["node", nodeLayer], ["flow", flow]] as const) {
    const [value, partOrigins] = carried(layer);
    if (part === "flow" && isRecord(value) && Object.keys(value).length === 0) continue;
    tree[part] = value;
    for (const [path, origin] of partOrigins) origins.push([[part, ...path], origin]);
  }
  return new Binding(new ValueTemplate(tree, origins));
}

/**
 * Return the `connection` and `provider` a call-time agent asks for, each `null` when no layer sets it, or `null`
 * when a value of its layers can set either. Run start knows the two just when this does, so it checks them against
 * each other there; a resume finds the same from the flow and the recorded `base`.
 *
 * @param template The binding `splitLayers` built for the agent.
 * @param base The layers below its own and its flow's (`CallTimeLLM.base`).
 */
export function knownRequest(
  template: Binding,
  base: Readonly<Record<string, unknown>>,
): { readonly connection: string | null; readonly provider: string | null } | null {
  const source = template.source as ValueTemplate;
  if (valueLeaves(source).some(([path]) => path.length < 2 || path[1] === "connection" || path[1] === "provider")) return null;
  const tree = source.value as Record<string, unknown>;
  const pool = new VariablePool();
  const layers = ["flow", "node"].flatMap((part) => {
    const layer = tree[part];
    return layer === undefined ? [] : [isRecord(layer) ? new ValueTemplate(layer as ValueTemplate["value"]) : layer];
  });
  const { connection = null, provider = null } = layers.reduce<Readonly<Record<string, unknown>>>(
    (below, layer) => mergeLlmConfig(resolveLayer(keepValues(layer, () => false), pool), below),
    base,
  ) as Partial<Record<string, string | null>>;
  return { connection, provider };
}

/** One `llm_config` layer a flow file writes for an agent: the agent's own, its flow's or an enclosing flow's. */
export interface WrittenLayer {
  /** The layer as written, or its part of a `splitLayers` binding. */
  readonly written: unknown;
  /** What it resolved to; a field whose value can't reach the agent may be left out. */
  readonly resolved: Readonly<Record<string, unknown>>;
}

/** Return `layer` with its literal fields alone, where none of its values can reach the agent. */
export function writtenLiterals(layer: unknown): WrittenLayer {
  return { written: layer, resolved: literalFields(layer) ?? {} };
}

/**
 * Return the provider the flow itself writes for an agent: the one its config takes from `layers` (`mergeLlmConfig`),
 * when its layer writes it as a literal. `null` when a value gives it, or no layer does.
 *
 * @param layers The agent's layers, the innermost first, without the host's, which the flow doesn't write.
 */
export function writtenProvider(layers: readonly WrittenLayer[]): string | null {
  for (const { written, resolved } of layers) {
    const { provider = null, connection = null } = resolved as Partial<Record<string, string | null>>;
    if (provider !== null) return Object.hasOwn(literalFields(written) ?? {}, "provider") ? provider : null;
    // It drops the provider of the layers below it.
    if (connection !== null) return null;
  }
  return null;
}

/**
 * Resolve a `splitLayers` binding into the node and flow layers.
 *
 * Each layer resolves on its own, so an error names the field under that layer's subject. A null
 * field stays null, which `mergeLlmConfig` reads as unset; a null whole record is an empty layer.
 *
 * @param template The binding `splitLayers` built.
 * @param pool The pool the values read.
 * @param options.nodeWhere Names a node-layer field in an error message, from its path in the
 *   layer, such as `node 'chat' llm_config.model`.
 * @param options.flowWhere Names a flow-layer field the same way, such as `flow llm_config.model`.
 * @param options.declared The declared type of a reference root, given its names, so a declared
 *   field that is absent reads null; `null` (the default) leaves every field read undeclared.
 * @returns The node layer and the flow layer.
 * @throws {BindingError} A value fails to evaluate, a typed value violates its tag
 *   (`binding.type`), or a whole record resolves to something other than a mapping or null
 *   (`contract.input`).
 */
export function resolveLayers(
  template: Binding,
  pool: VariablePool,
  options: { nodeWhere: FieldWhere; flowWhere: FieldWhere; declared?: DeclaredTypes | null },
): [Record<string, unknown>, Record<string, unknown>] {
  const source = template.source as ValueTemplate;
  const declared = options.declared ?? null;
  return [
    resolvePart(source, "node", pool, options.nodeWhere, declared),
    resolvePart(source, "flow", pool, options.flowWhere, declared),
  ];
}

/** Resolve the `part` layer of a `splitLayers` template, naming fields with `where`. */
function resolvePart(
  source: ValueTemplate,
  part: string,
  pool: VariablePool,
  where: FieldWhere,
  declared: DeclaredTypes | null,
): Record<string, unknown> {
  const tree = source.value as Record<string, unknown>;
  if (!Object.hasOwn(tree, part)) return {};
  const layer = tree[part];
  const origins = source.origins.filter(([path]) => path[0] === part);
  const template = new Binding(new ValueTemplate({ [part]: layer }, origins));
  const label = (path: ValuePath): string => where(path.slice(1));
  const resolved = resolveSource(template, pool, { name: LLM_CONFIG_KEY, label, declared }) as Record<string, unknown>;
  return resolvedLayer(resolved[part], layer, where([]));
}

/**
 * Return `layer` without the merge fields that hold a value `keep` rejects.
 *
 * A rejected value takes its whole merge field with it (a top-level key, or a provider block's
 * field), so no partial field is left; a rejected whole block takes the block, and a rejected
 * whole record leaves an empty layer. Literal fields stay.
 *
 * @param layer A layer: record, `ValueTemplate`, `Binding` or `null`.
 * @param keep Whether a value leaf stays.
 * @returns `layer` itself when every value stays; otherwise a `ValueTemplate` without the
 *   dropped fields and their origins, or `{}`.
 */
export function keepValues(layer: unknown, keep: (leaf: unknown) => boolean): unknown {
  const dropped: ValuePath[] = [];
  for (const [path, leaf] of valueLeaves(layer)) {
    if (!keep(leaf)) {
      const field = mergeField(path) ?? path;
      if (!dropped.some((seen) => sameItems(seen, field))) dropped.push(field);
    }
  }
  if (dropped.length === 0) return layer;
  if (dropped.some((field) => field.length === 0)) return {};
  // Only template layers have field values.
  return withoutFields(layer as ValueTemplate, dropped);
}

/**
 * Resolve one layer against a pool into a plain configuration record.
 *
 * Literal text resolves to itself (`$$` reads as `$`), and typed values are checked against their
 * tags. A null whole record is an empty layer.
 *
 * @param layer A layer: record, `ValueTemplate`, `Binding` or `null`.
 * @param pool The pool the values read.
 * @param options.where Names a field in an error message, from its path in the layer, such as
 *   `flow llm_config.model`.
 * @param options.declared As `resolveLayers` takes it.
 * @returns The resolved layer.
 * @throws {BindingError} As `resolveLayers` throws it.
 */
export function resolveLayer(
  layer: unknown,
  pool: VariablePool,
  options: { where?: FieldWhere; declared?: DeclaredTypes | null } = {},
): Record<string, unknown> {
  const { where, declared = null } = options;
  const [part, origins] = carried(layer);
  const layerOrigins = origins.map(([path, origin]) => [["layer", ...path], origin] as const);
  const template = new Binding(new ValueTemplate({ layer: part }, layerOrigins));
  const label = where === undefined ? null : (path: ValuePath) => where(path.slice(1));
  const resolved = resolveSource(template, pool, { name: LLM_CONFIG_KEY, label, declared }) as Record<string, unknown>;
  return resolvedLayer(resolved["layer"], part, where === undefined ? null : where([]));
}

/**
 * Return why a layer resolved from values sets a field no flow file may set, or `null`.
 *
 * `_connection` is internal to recorded runs. A credential field (`api_key`, `base_url`,
 * `organization`, `project`, `headers`) that a value set, as the whole record, a whole block or
 * the field itself, is refused at that field. One written as a literal key is refused as an authored
 * layer's is.
 *
 * @param written The layer as written: a layer (record, `ValueTemplate`, `Binding` or `null`), or
 *   its part of a `splitLayers` binding.
 * @param resolved What `written` resolved to.
 * @param subject Names the layer, such as `node 'chat' llm_config`.
 * @returns The message, naming the field under `subject`; it never echoes a value.
 */
export function refusedResolvedField(
  written: unknown,
  resolved: Readonly<Record<string, unknown>>,
  subject: string,
): string | null {
  const found = refusal(written, resolved);
  if (found === null) return null;
  const [field, text] = found;
  return `${fieldWhere(subject, field)}: ${text}`;
}

/** A layer resolved from values, refused at one of its fields. */
export class LayerFieldError extends YianRangeError {
  override name = "LayerFieldError";
  /**
   * The field at fault; empty for the layer as a whole. A provider block's problem names the
   * deepest key path it reports, such as `["anthropic", "thinking", "budget_tokens"]`.
   */
  readonly field: ValuePath;

  /** Hold the message and the field it names. */
  constructor(message: string, field: ValuePath) {
    super(message);
    this.field = field;
  }
}

/**
 * Check a layer resolved from values as an authored layer is checked, naming the field.
 *
 * Messages read `<subject>.<field><callsite>: ...` for the first field at fault (a provider
 * block's problems name their key path), or `<subject><callsite>: ...` for a problem of the layer
 * as a whole, and never echo a value. A credential field or `_connection` is refused first
 * (`refusedResolvedField`).
 *
 * @param layer The resolved layer.
 * @param subject Names the layer, such as `node 'chat' llm_config`.
 * @param options.written The layer as written, which tells a literal field from one a value set.
 * @param options.callsite Follows the field, such as `` in 'sub'`` for a synthesized agent's layer
 *   inside a call; defaults to empty.
 * @throws {LayerFieldError} The layer sets a field a flow file may not set, an unknown or retired
 *   field, an unknown provider, or a field or block its schema refuses.
 */
export function checkResolvedLayer(
  layer: Readonly<Record<string, unknown>>,
  subject: string,
  options: { written: unknown; callsite?: string },
): void {
  const { written, callsite = "" } = options;
  const found = refusal(written, layer);
  if (found !== null) {
    const [field, text] = found;
    throw new LayerFieldError(`${fieldWhere(subject, field)}${callsite}: ${text}`, field);
  }
  try {
    validateLayer(layer);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    throw new LayerFieldError(`${subject}${callsite}: ${error.message}`, []);
  }
  for (const block of Object.keys(PROVIDER_BLOCKS)) {
    const value = Object.hasOwn(layer, block) ? layer[block] : null;
    if (value === null || value === undefined) continue;
    const problems = locatedBlockProblems(block, value, () => false);
    if (problems.length > 0) {
      const first = problems[0]!;
      throw new LayerFieldError(blockProblem(subject, block, first.message, callsite), [block, ...first.keys]);
    }
  }
  try {
    new LLMConfig(layer);
  } catch (error) {
    if (!(error instanceof ValidationError)) throw error;
    const issue = error.issues[0]!;
    let field: ValuePath = issue.loc.slice(0, 1);
    let text: string;
    if (issue.loc.length === 1 && issue.loc[0] === "provider" && issue.type === "literal_error") {
      text = `not a known provider; use one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`;
    } else if (issue.type === "value_error") {
      text = issue.error!;
    } else {
      // A block's field is named in full, as in `<subject>.openai.temperature`.
      text = issue.msg;
      field = issue.loc;
    }
    throw new LayerFieldError(`${fieldWhere(subject, field)}${callsite}: ${text}`, field);
  }
}

/**
 * Return a synthesized agent's `llm_config` label, with its callsite when nested.
 *
 * @param label The agent's `llm_config` label; `null` for an authored agent.
 * @param parent The static path of the callsite the agent is in; empty at the run's flow.
 * @returns `label`, or `<label> in '<parent>'` when nested; `null` for an authored agent, whose
 *   messages name its path instead.
 */
export function agentLabel(label: string | null, parent: string): string | null {
  if (label === null) return null;
  return parent ? `${label} in ${reprText(parent)}` : label;
}

/** Name a field under an `llm_config` subject, as in `node 'a' llm_config.model`. */
export function fieldWhere(subject: string, field: ValuePath): string {
  return subject + field.map((part) => `.${part}`).join("");
}

/** How messages name an agent's `llm_config`: `site` up to the field, `callsite` after it. */
interface Named {
  readonly path: string;
  readonly label: string | null;
  readonly site: string;
  readonly callsite: string;
}

/** Return how messages name the `llm_config` of the agent at static `path`, or of a synthesized one by `label`. */
function named(path: string, label: string | null): Named {
  const site = label || `node ${reprText(path)} llm_config`;
  const subject = agentLabel(label, parentPath(path)) || site;
  // A nested label names its callsite after the field: `<label>.model in 'sub'`.
  return { path, label, site, callsite: subject.slice(site.length) };
}

/** Return the static path of the callsite an agent is in; empty at the run's flow. */
function parentPath(path: string): string {
  return path.slice(0, Math.max(0, path.lastIndexOf("/")));
}

/**
 * Resolve a call-time agent's layers into the config its start binds (`bindStart`).
 *
 * The node and own-flow layers resolve against `pool` and are each checked as an authored layer
 * is. They merge over the recorded base. Pure: it reads no connection or default, so a replay gives the
 * same config.
 *
 * @param template The agent's reserved `__llm_config` binding.
 * @param pool The pool its values read.
 * @param callTime What run start fixed for the agent.
 * @param options.label The authored site of a synthesized agent's `llm_config`, named instead of
 *   its path.
 * @param options.declared As `resolveLayers` takes it.
 * @returns `config`, the merged layers, which may leave the provider, model and connection out; and whether the
 *   provider it asks for is one the agent's or its flow's `llm_config:` writes as a literal (`literalProvider`).
 * @throws {BindingError} A value breaks its tag (`binding.type`) or fails to resolve (its own
 *   code), or a resolved layer is refused (`contract.input`). The message names the field,
 *   under `node '<path>' llm_config` or the label, and the origin is that field's authored site
 *   when known.
 */
export function callTimeConfig(
  template: Binding,
  pool: VariablePool,
  callTime: CallTimeLLM,
  options: { label: string | null; declared?: DeclaredTypes | null },
): { readonly config: AgentConfig; readonly literalProvider: boolean } {
  const { label, declared = null } = options;
  const { site, callsite } = named(callTime.path, label);
  const parent = parentPath(callTime.path);
  const flowSubject = parent ? `flow ${reprText(parent)} llm_config` : "flow llm_config";
  const tree = (template.source as ValueTemplate).value as Record<string, unknown>;
  const [nodeLayer, flowLayer] = resolveLayers(template, pool, {
    nodeWhere: (field) => fieldWhere(site, field) + callsite,
    flowWhere: (field) => fieldWhere(flowSubject, field),
    declared,
  });
  const parts = [
    ["node", nodeLayer, site, callsite],
    ["flow", flowLayer, flowSubject, ""],
  ] as const;
  for (const [part, layer, where, after] of parts) {
    try {
      checkResolvedLayer(layer, where, { written: Object.hasOwn(tree, part) ? tree[part] : null, callsite: after });
    } catch (error) {
      if (!(error instanceof LayerFieldError)) throw error;
      throw refused(error.message, fieldOrigin(template, [part, ...error.field]));
    }
  }
  const config = mergeLlmConfig(nodeLayer, mergeLlmConfig(flowLayer, callTime.base));
  // The layer that gives the provider, if one of these does: the agent's, else its flow's.
  const from = parts.find(([, layer]) => (layer["provider"] ?? null) !== null)?.[0];
  return { config, literalProvider: from !== undefined && Object.hasOwn(literalFields(tree[from]) ?? {}, "provider") };
}

/**
 * Return `config`, what an agent start asks for, bound to its connection: what its calls use and its
 * `llm_config` step records.
 *
 * With `view`, the connections there are now, the connection is the one `table`, the run's bindings so
 * far, or the view gives (`bindConnection`), and it gives the provider and model `config` leaves out.
 * `null` is a model access that binds none: the config must set both, and its `_connection` is `null`.
 * The result is then checked as the model call would check it. Synchronous, as `bindConnection` is.
 *
 * @param agent.path The agent's static path.
 * @param agent.label The authored site of a synthesized agent's `llm_config`.
 * @param agent.callTime What run start fixed for a call-time agent; `null` for a static one, whose config
 *   run start checked.
 * @param agent.literalProvider Whether a call-time agent's provider is one its own or its flow's `llm_config:`
 *   writes as a literal (`callTimeConfig`).
 * @param agent.restarts Whether an earlier start of the agent recorded its config, which this one asks for again.
 * @throws {ConnectionFault} The connection is gone or changed; or the name reaches another provider than the
 *   config asks for, which run start checked against it (`knownRequest`, for a call-time agent), or a value or an
 *   earlier start gave, as after the name was saved again, or another agent or a rebind bound it so: a rebind can
 *   put each right. Or a static agent's reaches an API that refuses its provider block, though run start took it.
 * @throws {BindingError} A call-time agent's config gives no provider or model, or its connection refuses
 *   its provider block; or, on its first start, the connection a value chose is another provider's than the one
 *   that its own or its flow's layer writes (`contract.input`, with the field's authored site when known).
 *   One that wraps a `RangeError` keeps it as its `cause`.
 */
export function bindStart(
  config: Readonly<AgentConfig>,
  view: ConnectionView | null,
  table: ReadonlyMap<string, Connection>,
  agent: { path: string; label: string | null; callTime: CallTimeLLM | null; literalProvider: boolean; restarts: boolean },
): AgentConfig {
  const { callTime } = agent;
  const { site, callsite, path, label } = named(agent.path, agent.label);
  let bound: AgentConfig;
  try {
    bound =
      view === null
        ? { ...resolveAgentConfig(config, { view, path, label }), _connection: null }
        : bindConnection(view, table, config, { path, label });
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    throw refused(error.message, null, error);
  }
  const connection = bound["_connection"] as Connection | null;
  /** The fault of a connection that `text` says is now another than the config asks for. */
  const changed = (current: Connection, text: string) => {
    const held = table.get(bound["connection"] as string) ?? null;
    return new ConnectionFault({
      code: "provider.connection_changed",
      connection: bound["connection"] as string,
      standsFor: held?.name,
      provider: bound["provider"] as string,
      recordedId: held?.id ?? null,
      currentId: current.id,
      message: callTime === null ? `connection '${bound["connection"]}' changed since the run started: ${text}` : text,
    });
  };
  /** The authored site of a call-time config's `field`; `null` for a static one's. */
  const originOf = (field: string) =>
    callTime === null
      ? null
      : (fieldOrigin(callTime.template, ["node", field]) ?? fieldOrigin(callTime.template, ["flow", field]));
  // A field of a call-time config, at its authored site; else what run start took, and refuses now.
  const refuse = (field: string, message: string, text = `${fieldWhere(site, [field])}${callsite}: ${message}`) =>
    callTime !== null || connection === null ? refused(text, originOf(field)) : changed(connection, text);
  if (connection !== null && connection.provider !== bound["provider"]) {
    const why = otherProvider(bound["connection"] as string, connection.provider, bound["provider"] as string);
    const text = `${fieldWhere(site, ["connection"])}${callsite}: ${why}`;
    // Beside a connection from a value, a provider the flow writes may be the flow's mistake, or its inputs', unless
    // the agent was on it before. Any other is a value's, or fitted when run start checked the two, and the name has
    // moved since. A run that an earlier yian started may have the flow's mistake here, as its log can't say that
    // nothing was checked; a rebind, an interrupt or a cancel ends its stop.
    if (callTime !== null && agent.literalProvider && !agent.restarts && knownRequest(callTime.template, callTime.base) === null) {
      throw refused(text, originOf("connection"));
    }
    throw changed(connection, text);
  }
  if (bound["model"] === null) {
    const error = new YianRangeError(missingModelMessage(path, bound["provider"], { label }));
    throw refused(error.message, null, error);
  }
  try {
    checkModelConfig(bound);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    const block = refusedBlock(bound).slice(1);
    throw refuse(block, error.message, blockProblem(site, block, error.message, callsite));
  }
  return bound;
}

/** Return the `contract.input` failure of a resolved config refused at a field, keeping the refusal it wraps as `cause`. */
function refused(message: string, origin: OriginRef | null, cause?: unknown): BindingError {
  return new BindingError(message, { failureCode: "contract.input", origin, ...(cause === undefined ? {} : { cause }) });
}

/**
 * Return the authored site of `field` (under `node` or `flow`), or its nearest.
 *
 * The deepest written key on the way down that has a site is used; a part written as one
 * whole-record value is that value's site.
 */
function fieldOrigin(template: Binding, field: ValuePath): OriginRef | null {
  const source = template.source as ValueTemplate;
  for (let end = field.length; end > 1; end--) {
    const origin = source.originAt(field.slice(0, end));
    if (origin !== null) return origin;
  }
  const head = field[0];
  const tree = source.value as Record<string, unknown>;
  const part = typeof head === "string" && Object.hasOwn(tree, head) ? tree[head] : null;
  return part instanceof Binding ? part.origin : null;
}

/** Return the field `refusedResolvedField` refuses and why, or `null`. */
function refusal(written: unknown, resolved: Readonly<Record<string, unknown>>): [ValuePath, string] | null {
  if (Object.hasOwn(resolved, "_connection")) return [["_connection"], "internal to recorded runs"];
  const literal = literalFields(written);
  for (const field of Object.keys(resolved)) {
    if (credentialFieldError({ [field]: null }) === null) continue;
    if (literal === null || !Object.hasOwn(literal, field)) return [[field], CREDENTIAL_FROM_VALUE];
  }
  const credential = credentialFieldError(literal ?? {});
  return credential === null ? null : [[], credential[1]];
}

/**
 * Return a written layer's literal top-level fields, or `null` for a whole-record value.
 *
 * A field holding a value anywhere inside it is left out; a tagged literal counts as the literal
 * it tags.
 */
function literalFields(written: unknown): Record<string, unknown> | null {
  const tree = unwrapped(written);
  if (isValue(tree)) return null;
  if (!isRecord(tree)) return {};
  return Object.fromEntries(
    Object.entries(tree)
      .filter(([, item]) => !dynamic(item))
      .map(([key, item]) => [key, unwrapped(item)]),
  );
}

/** Look through templates and tagged literals to the tree they hold. */
function unwrapped(node: unknown): unknown {
  for (;;) {
    if (node instanceof ValueTemplate) node = node.value;
    else if (node instanceof Binding && !isValue(node)) node = node.source;
    else return node;
  }
}

/** Return `text`'s template segments, or `null` when it doesn't scan. */
function segmentsOf(text: string): TemplateSegment[] | null {
  try {
    return scanTemplate(text);
  } catch (error) {
    if (error instanceof ExpressionError) return null;
    throw error;
  }
}

/** Whether `text` holds a `${...}` span; malformed text counts, for later checks. */
function hasSpan(text: string): boolean {
  const segments = segmentsOf(text);
  return segments === null || segments.some((segment) => segment instanceof Span);
}

/** Whether `text` is exactly one `${...}` span, whose value keeps its type; malformed text counts. */
function wholeSpan(text: string): boolean {
  const segments = segmentsOf(text);
  return segments === null || (segments.length === 1 && segments[0] instanceof Span);
}

/** Whether a tree, looking through nested bindings, holds a `${...}` span. */
function dynamic(node: unknown): boolean {
  if (typeof node === "string") return hasSpan(node);
  if (node instanceof Binding) return dynamic(node.source);
  if (node instanceof ValueTemplate) return dynamic(node.value);
  if (isRecord(node)) return Object.values(node).some(dynamic);
  if (Array.isArray(node)) return node.some(dynamic);
  return false;
}

/** Add every value under `node` to `leaves`, with its path. */
function collectLeaves(node: unknown, path: ValuePath, leaves: [ValuePath, unknown][]): void {
  if (isValue(node)) {
    leaves.push([path, node]);
  } else if (isRecord(node)) {
    for (const [key, item] of Object.entries(node)) collectLeaves(item, [...path, key], leaves);
  } else if (Array.isArray(node)) {
    for (const [index, item] of node.entries()) collectLeaves(item, [...path, index], leaves);
  }
}

/** Whether `null` satisfies `typ`. */
function admitsNone(typ: Type): boolean {
  return typ.nullable || typ.kind === ValueKind.NONE;
}

/** Return the field a value at `path` sets, or `null` for a whole record or block. */
function mergeField(path: ValuePath): ValuePath | null {
  if (path.length === 0) return null;
  const head = path[0]!;
  if (typeof head === "string" && Object.hasOwn(PROVIDER_BLOCKS, head)) {
    return path.length >= 2 ? path.slice(0, 2) : null;
  }
  return path.slice(0, 1);
}

/** Return the fields of a higher layer that, always set, keep a lower layer's `field` from counting. */
function shieldedBy(field: ValuePath): readonly ValuePath[] {
  if (field[0] === "provider") return [["connection"]];
  return field[0] === "model" ? [field, ["connection"]] : [field];
}

/** Whether `higher` always sets `field` to a non-null value. */
function shields(higher: unknown, field: ValuePath, nullable: Nullable): boolean {
  let node = higher instanceof ValueTemplate ? higher.value : higher;
  for (const [index, segment] of field.entries()) {
    if (isValue(node)) return !nullable(node, []) && !nullable(node, field.slice(index));
    if (node instanceof Binding) {
      // A tagged literal: its source is the value.
      node = node.source;
      if (node instanceof ValueTemplate) node = node.value;
    }
    if (!isRecord(node) || typeof segment !== "string" || !Object.hasOwn(node, segment)) return false;
    node = node[segment];
  }
  return alwaysSet(node, nullable);
}

/** Whether a higher layer's field value is never null. */
function alwaysSet(node: unknown, nullable: Nullable): boolean {
  if (node === null) return false;
  if (typeof node === "string") {
    // Text around a span stringifies the value, so the result is never null.
    return !hasSpan(node) || !wholeSpan(node) || !nullable(node, []);
  }
  if (node instanceof Binding) return isValue(node) ? !nullable(node, []) : node.source !== null;
  return true;
}

/** Return `template` without the entries at `fields` and the origins under them. */
function withoutFields(template: ValueTemplate, fields: readonly ValuePath[]): ValueTemplate {
  return new ValueTemplate(
    pruned(template.value, fields, []) as ValueTemplate["value"],
    template.origins.filter(([path]) => !fields.some((field) => sameItems(path.slice(0, field.length), field))),
  );
}

/** Rebuild a template tree without the entries at `fields`. */
function pruned(node: unknown, fields: readonly ValuePath[], path: ValuePath): unknown {
  if (!isRecord(node)) return node;
  const out: ValueRecord = {};
  for (const [key, item] of Object.entries(node)) {
    const here = [...path, key];
    if (fields.some((field) => sameItems(field, here))) continue;
    const inside = fields.some((field) => sameItems(field.slice(0, here.length), here));
    setField(out, key, (inside ? pruned(item, fields, here) : item) as Value);
  }
  return out;
}

/** Return a layer as a template part and the origins inside it. */
function carried(layer: unknown): [unknown, readonly (readonly [ValuePath, OriginRef])[]] {
  if (layer === null) return [{}, []];
  if (layer instanceof ValueTemplate) return [layer.value, layer.origins];
  if (layer instanceof Binding) {
    if (layer.source instanceof ValueTemplate) {
      return [
        new Binding(layer.source.value, { origin: layer.origin, contract: layer.contract }),
        layer.source.origins,
      ];
    }
    return [layer, []];
  }
  return [escaped(layer), []];
}

/** Escape every `$` in a literal tree's text, so the binder reads it back unchanged. */
function escaped(node: unknown): unknown {
  // A function replacement, since in a replacement string `"$$"` means one `$`.
  if (typeof node === "string") return node.replaceAll("$", () => "$$");
  if (isRecord(node)) {
    const out: ValueRecord = {};
    for (const [key, item] of Object.entries(node)) setField(out, key, escaped(item) as Value);
    return out;
  }
  if (Array.isArray(node)) return node.map(escaped);
  return node;
}

/** Return one resolved layer, with a null whole record as an empty layer. */
function resolvedLayer(value: unknown, carriedPart: unknown, label: string | null): Record<string, unknown> {
  if (value === null) return {};
  if (isRecord(value)) return value;
  const where = label ?? `binding ${reprText(LLM_CONFIG_KEY)}`;
  throw new BindingError(`${where}: llm_config must resolve to a mapping or null, got ${typeName(value)}`, {
    failureCode: "contract.input",
    origin: carriedPart instanceof Binding ? carriedPart.origin : null,
  });
}
