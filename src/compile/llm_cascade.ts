/**
 * Resolve and replay effective LLM configuration over the static call tree.
 *
 * Resolution is a compile-layer operation: callers provide both the outermost authored layer and
 * the host's defaults, which may be empty; there is no built-in provider or model. An agent that no
 * layer gives a provider and model fails, naming its static path. The resulting map is therefore
 * complete and can be recorded and replayed without consulting process settings again.
 *
 * Static paths join local author node ids with `/`. The Compose parser reserves that separator in
 * node ids, so paths such as `review/summarize` are unambiguous. A child flow is copied at every
 * CALL/MAP/LOOP callsite before either resolution or replay. A root-level copy alone preserves
 * aliases between shared descendant defs and would let one parent's cascade overwrite another's.
 *
 * Knows about: diagnostics, typesys, llm_clients, nodes (base, binding, contracts, the AGENT node
 * and its `llm_config` values) and the compiled model (`copyGraph`). The host gives the view of its
 * connections.
 */

import { compareCodeUnits, type OriginRef, reprText } from "../diagnostics.ts";
import { declaredAt, type DeclaredTypes } from "../expr/index.ts";
import { Verbatim } from "../expr/template.ts";
import { mergeLlmConfig } from "../llm_clients/config.ts";
import { connectionOfAnother, type ConnectionView } from "../llm_clients/connection.ts";
import { checkRequestedName } from "../llm_clients/connection_settings.ts";
import { requireConcreteSelection, resolveAgentConfig, validateLayer } from "../llm_clients/layers.ts";
import {
  agentLabel,
  CallTimeLLM,
  checkResolvedLayer,
  contractNullable,
  contributing,
  type FieldWhere,
  fieldWhere,
  keepValues,
  knownRequest,
  LLM_CONFIG_KEY,
  layerRefs,
  type Nullable,
  readsOnlyInputs,
  resolveLayer,
  resolveLayers,
  typesNullable,
  valueLeaves,
  type WrittenLayer,
  writtenLiterals,
  writtenProvider,
} from "../nodes/agent/llm_values.ts";
import { AgentNode } from "../nodes/agent/node.ts";
import type { Node } from "../nodes/base.ts";
import { BindingError, bindParams, copyValue } from "../nodes/binding.ts";
import { Binding, type Parameter, type ValuePath, ValueTemplate } from "../nodes/contracts.ts";
import { staticPathOf } from "../nodes/ids.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { isRecord, type Type, TypeCheckError, type Value, type ValueRecord, VariablePool } from "../typesys/index.ts";
import { setField, writeAsText } from "../typesys/values.ts";
import { poolDeclaredTypes } from "./declared_types.ts";
import { childPath, type CompiledFlow, copyGraph, nodeChildren, setNodeChildren, type StaticChild } from "./model.ts";

/**
 * A flow as the cascade reads it: its nodes, wiring and START id and, for a composed flow, its own
 * layer and its types.
 */
interface CascadeFlow {
  readonly nodes: ReadonlyMap<string, Node>;
  readonly wiring: ReadonlyMap<string, ReadonlyMap<string, Binding>>;
  readonly startId: string;
  readonly flowLlmConfig?: unknown;
  readonly flowLlmValueTypes?: readonly (readonly [ValuePath, Type | null])[];
}

/** One agent's configuration record. */
type Config = Record<string, unknown>;

/** The configurations a run start resolves for its agents. Frozen. */
export class RunLLM {
  /** Each agent resolved at run start, its complete effective configuration keyed by static path. */
  readonly effective: Record<string, Config>;
  /**
   * Each agent whose configuration is resolved only when it runs, keyed by static agent path: its
   * base, the layers below its node and own-flow layers (`CallTimeLLM.base`).
   */
  readonly callTime: Record<string, Config>;

  /** Hold the two maps. */
  constructor(effective: Record<string, Config>, callTime: Record<string, Config>) {
    this.effective = effective;
    this.callTime = callTime;
    Object.freeze(this);
  }
}

/**
 * Bake every AGENT node's complete effective configuration at run start.
 *
 * The normal precedence is node, current flow, enclosing flows, then caller layer. An AGENT node with
 * `llmInherit` false skips the flow/enclosing/caller layers. What no layer sets comes from the
 * connection the agent requests in `view` (`resolveAgentConfig`).
 *
 * Values (`${...}`) in the run's flow that read only its inputs are resolved here, in that flow's
 * layer and in the layers of its agents. Each input such a value reads is checked first, as START
 * checks it: present unless optional, its default when omitted, and its contract. A value
 * resolving to null leaves its field unset. A flow layer passes down only its literal and resolved
 * fields; Compose has refused any other value an inheriting agent could read
 * (`findInheritedLlmValue`). Any other agent whose layers carry values resolves its configuration
 * only when it runs; run start fixes its base: the enclosing flows' layers and the caller layer,
 * merged, or nothing under `inherit: false`. Its node and own-flow layers ride its reserved
 * `__llm_config` binding. Every returned value and every node-owned value is an independent deep
 * copy.
 *
 * @param flow The flow whose complete static call tree is resolved in place.
 * @param parentConfig The outermost gap-fill layer. At the root this is the CLI/host layer; in a
 *   child it is the already-accumulated enclosing flow layer.
 * @param options.view The run start's connections, which give a static agent the provider and model
 *   its layers leave out; `null` for models that bind no connection: its layers must set both. No
 *   environment is read.
 * @param options.runInputs The run's supplied inputs, coerced at the run boundary; `null` (the
 *   default) is none.
 * @returns The resolved configurations.
 * @throws {RangeError} If a provider or model selection is invalid, an agent has no provider or
 *   model, the connection it requests is missing, refused or another provider's, an input a value
 *   reads is missing or breaks its contract, a value fails to resolve, or a child flow's agent would
 *   inherit an `llm_config` value read only when its flow runs (`findInheritedLlmValue`).
 */
export function resolveRunLlm(
  flow: CascadeFlow,
  parentConfig: Readonly<Config>,
  options: { view: ConnectionView | null; runInputs?: Readonly<Record<string, unknown>> | null },
): RunLLM {
  const { view, runInputs = null } = options;
  const inherited = findInheritedLlmValue(flow);
  if (inherited !== null) {
    const where =
      inherited.owner.length === 0
        ? "the run's flow"
        : `the flow node ${reprText(pathKey(inherited.owner))} calls`;
    const agent = inherited.gate || `node ${reprText(pathKey(inherited.agent))}`;
    throw new YianRangeError(
      `${agent} would inherit ${fieldLabel(inherited.field)} from ${where}, a value read only when that flow ` +
        `runs; ${inheritedValueFix(inherited.field)}`,
    );
  }
  validateLayer(parentConfig);
  const effective: Record<string, Config> = {};
  const callTime: Record<string, Config> = {};
  resolveFlow(flow, copied(parentConfig), {
    view,
    path: [],
    above: [],
    effective,
    callTime,
    inputs: new RunInputs(flow, runInputs ?? {}),
  });
  return new RunLLM(effective, callTime);
}

/** The run's inputs that run-start values read, each checked once as START checks it. */
class RunInputs {
  private readonly startId: string;
  private readonly params: ReadonlyMap<string, Parameter>;
  private readonly supplied: ReadonlyMap<string, unknown>;
  private readonly checked = new Map<string, unknown>();

  /**
   * The declared type at the end of a reference into the run's inputs, given its names: input
   * `k`'s contract type, then its fields, as `poolDeclaredTypes` types `input.<k>`.
   */
  readonly declared: DeclaredTypes = (names) => {
    const [root, name, ...fields] = names;
    if (root !== "input" || name === undefined) return null;
    return declaredAt(this.params.get(name)?.contract?.type ?? null, fields);
  };

  /** Hold `flow`'s declared inputs and the supplied values, none checked yet. */
  constructor(flow: CascadeFlow, supplied: Readonly<Record<string, unknown>>) {
    this.startId = flow.startId;
    const params = flow.nodes.get(flow.startId)?.params ?? [];
    this.params = new Map(params.map((parameter) => [parameter.name, parameter]));
    this.supplied = new Map(Object.entries(supplied));
  }

  /**
   * Check each input the values in `layer` read; return a pool holding them.
   *
   * @param layer A layer whose values read only `input.*`.
   * @param where Names a value's field in a message.
   * @returns A pool whose START record holds every input checked so far; an omitted optional input
   *   without a default is null.
   * @throws {RangeError} An input is missing or breaks its contract; the message names the field
   *   and the input.
   */
  poolFor(layer: unknown, where: FieldWhere): VariablePool {
    for (const [path, leaf] of valueLeaves(layer)) {
      for (const name of this.readNames(leaf)) {
        if (!this.checked.has(name)) this.checked.set(name, this.check(name, where(path)));
      }
    }
    const record: ValueRecord = {};
    for (const [name, value] of this.checked) setField(record, name, copyValue(value as Value));
    const pool = new VariablePool(this.startId);
    pool.set(this.startId, record);
    return pool;
  }

  /** Return a pool with no inputs, for a layer whose values are all dropped. */
  emptyPool(): VariablePool {
    return new VariablePool(this.startId);
  }

  /** Return the names of the inputs a value reads; `${input}` reads them all. */
  private readNames(leaf: unknown): string[] {
    const names: string[] = [];
    for (const ref of layerRefs(leaf)) {
      const parts = ref.split(".");
      names.push(...(parts.length === 1 ? this.params.keys() : parts.slice(1, 2)));
    }
    return [...new Set(names)];
  }

  /** Bind one input as START binds it, and return its value. */
  private check(name: string, where: string): unknown {
    const parameter = this.params.get(name);
    if (parameter === undefined) throw new YianRangeError(`${where}: input ${reprText(name)} is not declared`);
    const present = this.supplied.has(name);
    if (!present && parameter.required) {
      throw new YianRangeError(`${where}: input ${reprText(name)} is required and was not given`);
    }
    const wiring = new Map<string, unknown>(present ? [[name, `\${input.${name}}`]] : []);
    let record: ValueRecord;
    try {
      // The pool checks values as they go in.
      const pool = new VariablePool(this.startId);
      pool.set(this.startId, present ? { [name]: this.supplied.get(name) } : {});
      record = bindParams([parameter], wiring, pool);
    } catch (error) {
      if (error instanceof BindingError) throw new YianRangeError(`${where}: ${error.message}`);
      if (error instanceof TypeCheckError) throw new YianRangeError(`${where}: input ${reprText(name)}: ${error.message}`);
      throw error;
    }
    return Object.hasOwn(record, name) ? record[name] : null;
  }
}

/**
 * Where a static child flow is called: a CALL, MAP or LOOP node, which names it by `flowId`, or an
 * AGENT's flow tool, named by its grant.
 */
type Callsite = { readonly flowId: string; readonly origin: OriginRef | null };

/**
 * An `llm_config` value in an enclosing flow's layer that a child flow's agent inherits. Frozen.
 *
 * Only the run's flow layer may pass a value down, and only one that reads just the run's inputs,
 * which are known at run start; any other value is read only when its flow runs, after the
 * child's agents have their config.
 */
export class InheritedValue {
  /** The static path of the callsite whose flow holds the layer; empty for the run's flow. */
  readonly owner: readonly string[];
  /** The callsite at `owner` (a CALL, MAP or LOOP node, or a flow tool); `null` for the run's flow. */
  readonly callsite: Callsite | null;
  /** The value's field path in its layer; empty for a whole record. */
  readonly field: ValuePath;
  /** The value's authored site, when known. */
  readonly origin: OriginRef | null;
  /** The static path of the agent that inherits it. */
  readonly agent: readonly string[];
  /** The agent's `llmConfigLabel`; `null` for an authored agent. */
  readonly label: string | null;

  /** Record one inherited value. */
  constructor(fields: {
    owner: readonly string[];
    callsite: Callsite | null;
    field: ValuePath;
    origin: OriginRef | null;
    agent: readonly string[];
    label?: string | null;
  }) {
    this.owner = Object.freeze([...fields.owner]);
    this.callsite = fields.callsite;
    this.field = Object.freeze([...fields.field]);
    this.origin = fields.origin;
    this.agent = Object.freeze([...fields.agent]);
    this.label = fields.label ?? null;
    Object.freeze(this);
  }

  /** Name a synthesized agent by its authored site, with its callsite; else `null`. */
  get gate(): string | null {
    return agentLabel(this.label, this.agent.slice(0, -1).join("/"));
  }
}

/**
 * Return the first `llm_config` value a child flow's agent would inherit, if any.
 *
 * The walk follows the cascade: a child's agent inherits every enclosing flow's layer unless it
 * has `inherit: false`. A value reaches it unless a layer closer to the agent (its own, its
 * flow's, a nearer enclosing flow's) always overrides it (`contributing`). A value answers from the
 * static type Compose proved for it, else from its tag.
 *
 * @param flow The run's flow; its static call tree is walked, unchanged.
 * @returns The first such value in static tree order, or `null`.
 */
export function findInheritedLlmValue(flow: CascadeFlow): InheritedValue | null {
  return findInherited(flow, [], null, [], { ids: new Map(), empty: new Set() });
}

/** Name an `llm_config` field path in a message, such as `llm_config.model`. */
export function fieldLabel(field: ValuePath): string {
  return "llm_config" + field.map((part) => `.${part}`).join("");
}

/** Tell the author how to pass an inherited value to a child flow instead. */
export function inheritedValueFix(field: ValuePath): string {
  const name = field.length > 0 ? field.at(-1) : "llm_config";
  return `pass it to the child as an input and write \`\${input.${name}}\` in the child's llm_config`;
}

/** One enclosing flow's layer on the way down to a child flow. */
interface Enclosing {
  /** The flow's number in the walk's `InheritWalk.ids`. */
  readonly flow: number;
  readonly layer: unknown;
  readonly nullable: Nullable;
  readonly owner: readonly string[];
  readonly callsite: Callsite | null;
}

/**
 * What `findInherited` remembers across one walk. Whether a flow's subtree holds an inherited
 * value depends only on the flow and the flows enclosing it (the outermost one is the run's flow),
 * never on the callsites in between, so a def called from many nodes is searched once per chain.
 */
interface InheritWalk {
  /** A number for each flow met, which a chain is keyed by. */
  readonly ids: Map<CascadeFlow, number>;
  /** The chains of flows, from the run's flow down to the one searched, found to hold no value. */
  readonly empty: Set<string>;
}

/** Answer from the static types Compose proved for a flow layer's values, else from tags. */
function flowNullable(flow: CascadeFlow, layer: unknown): Nullable {
  const types = flow.flowLlmValueTypes;
  return types !== undefined && types.length > 0 ? typesNullable(layer, types) : contractNullable;
}

/** Search `flow`, reached at callsite `path` under `enclosing`, and its children. */
function findInherited(
  flow: CascadeFlow,
  path: readonly string[],
  callsite: Callsite | null,
  enclosing: readonly Enclosing[],
  walk: InheritWalk,
): InheritedValue | null {
  let id = walk.ids.get(flow);
  if (id === undefined) {
    id = walk.ids.size;
    walk.ids.set(flow, id);
  }
  const chain = [...enclosing.map((outer) => outer.flow), id].join(",");
  if (walk.empty.has(chain)) return null;
  const layer = flow.flowLlmConfig ?? {};
  const own: Enclosing = { flow: id, layer, nullable: flowNullable(flow, layer), owner: path, callsite };
  for (const [nodeId, node] of flow.nodes) {
    const nodePath = [...path, nodeId];
    if (node instanceof AgentNode && node.llmInherit && enclosing.length > 0) {
      const found = inheritedBy(node, own, enclosing, nodePath);
      if (found !== null) return found;
    }
    for (const child of nodeChildren(node)) {
      const found = findInherited(child.flow, childPath(nodePath, child), callsiteOf(node, child), [...enclosing, own], walk);
      if (found !== null) return found;
    }
  }
  walk.empty.add(chain);
  return null;
}

/** Return the first enclosing value that can reach `node`, innermost layer first. */
function inheritedBy(
  node: AgentNode,
  own: Enclosing,
  enclosing: readonly Enclosing[],
  agent: readonly string[],
): InheritedValue | null {
  const higher: [unknown, Nullable][] = [
    [node.ownLlmConfig, node.llmNullable()],
    [own.layer, own.nullable],
  ];
  for (const outer of [...enclosing].reverse()) {
    let remaining = outer.layer;
    for (const [layer, nullable] of higher) remaining = contributing(remaining, layer, nullable);
    for (const [field, leaf] of valueLeaves(remaining)) {
      // The run's inputs are known at run start.
      if (outer.owner.length === 0 && readsOnlyInputs(leaf)) continue;
      return new InheritedValue({
        owner: outer.owner,
        callsite: outer.callsite,
        field,
        origin: valueOrigin(outer.layer, field, leaf),
        agent,
        label: node.llmConfigLabel,
      });
    }
    higher.push([outer.layer, outer.nullable]);
  }
  return null;
}

/** Return the authored site of the value at `field` in `layer`. */
function valueOrigin(layer: unknown, field: ValuePath, leaf: unknown): OriginRef | null {
  if (layer instanceof Binding) return layer.origin;
  if (leaf instanceof Binding && leaf.origin !== null) return leaf.origin;
  return layer instanceof ValueTemplate ? layer.originAt(field) : null;
}

/**
 * Apply one recorded complete effective map, and call-time agents, to a static flow tree.
 *
 * The effective map and the call-time `agents` together must name exactly the flow's static agent
 * paths, each once. Validation finishes before mutation. Applying deep-copies each config onto its
 * agent's `llmConfig`, gives each call-time agent a `CallTimeLLM` with its base (its `llmConfig`
 * stays `null` until it runs), and de-aliases every static child callsite, without importing settings
 * or reading the environment.
 *
 * @param flow A clean compiled flow to mutate in place.
 * @param effective Recorded complete configurations keyed by static agent path.
 * @param callTime The recorded `RunStarted.call_time_llm`: the base of each agent whose config
 *   resolves only when it runs, keyed by static agent path. `null` (the default) when there are none.
 * @throws {RangeError} If paths are missing, extra or in both maps, a config lacks provider/model,
 *   a call-time path names an agent with no `llm_config` value, or a base is not a valid layer.
 * @throws {TypeError} If a map or one of its entries is not a record.
 */
export function applyEffectiveLlmMap(flow: CascadeFlow, effective: unknown, callTime: unknown = null): void {
  if (!isRecord(effective)) throw new YianTypeError("effective LLM map must be a dict keyed by static agent path");
  const agents = callTime ?? {};
  if (!isRecord(agents)) throw new YianTypeError("call-time LLM bases must be a dict keyed by static agent path");

  const statics = staticAgents(flow);
  const expected = new Set(statics.map(([path]) => path));
  const supplied = new Set([...Object.keys(effective), ...Object.keys(agents)]);
  const missing = [...expected].filter((path) => !supplied.has(path)).sort(compareCodeUnits);
  const extra = [...supplied].filter((path) => !expected.has(path)).sort(compareCodeUnits);
  const both = Object.keys(effective)
    .filter((path) => Object.hasOwn(agents, path))
    .sort(compareCodeUnits);
  if (missing.length > 0 || extra.length > 0 || both.length > 0) {
    const details: string[] = [];
    if (missing.length > 0) details.push(`missing paths: ${writeAsText(missing)}`);
    if (extra.length > 0) details.push(`extra paths: ${writeAsText(extra)}`);
    if (both.length > 0) details.push(`paths in both maps: ${writeAsText(both)}`);
    throw new YianRangeError("effective LLM map path mismatch; " + details.join("; "));
  }

  const labels = agentLabels(statics);
  for (const path of Object.keys(effective).sort(compareCodeUnits)) {
    const config = effective[path];
    if (!isRecord(config)) {
      throw new YianTypeError(`effective LLM config for ${labels.get(path) || reprText(path)} must be a dict`);
    }
    requireConcreteSelection(config, { path, label: labels.get(path) ?? null });
  }
  const carrying = carryingAgentPaths(statics);
  for (const path of Object.keys(agents).sort(compareCodeUnits)) {
    const subject = labels.get(path) || reprText(path);
    if (!carrying.has(path)) {
      throw new YianRangeError(`call-time LLM base for ${subject}: the agent has no llm_config value`);
    }
    const base = agents[path];
    if (!isRecord(base)) throw new YianTypeError(`call-time LLM base for ${subject} must be a dict`);
    try {
      validateLayer(base);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      throw new YianRangeError(`call-time LLM base for ${subject}: ${error.message}`);
    }
  }

  applyFlow(flow, effective as Record<string, Config>, agents as Record<string, Config>, []);
}

/** Resolve one flow scope recursively into `effective` and `callTime`. */
function resolveFlow(
  flow: CascadeFlow,
  parentConfig: Readonly<Config>,
  scope: {
    view: ConnectionView | null;
    path: readonly string[];
    /** The layers of the flows that hold this one, the innermost first. */
    above: readonly WrittenLayer[];
    effective: Record<string, Config>;
    callTime: Record<string, Config>;
    inputs: RunInputs;
  },
): void {
  const { view, path, inputs } = scope;
  const own = runStartFlowLayer(flow, path.length === 0, inputs);
  const flowLayer = mergeLlmConfig(own, parentConfig);
  const layers = [{ written: flow.flowLlmConfig, resolved: own }, ...scope.above];
  checkWrittenName(flow.flowLlmConfig, view, agentLabel(`${FLOW_SUBJECT}.connection`, pathKey(path))!);

  for (const [nodeId, node] of flow.nodes) {
    const nodePath = [...path, nodeId];
    if (node instanceof AgentNode) {
      const key = pathKey(nodePath);
      const label = agentLabel(node.llmConfigLabel, pathKey(path));
      const subject = label ?? `node ${reprText(key)} llm_config`;
      checkWrittenName(node.ownLlmConfig, view, fieldWhere(subject, ["connection"]));
      const carried = flow.wiring.get(nodeId)?.get(LLM_CONFIG_KEY) ?? null;
      const provider = (layer: WrittenLayer) => writtenProvider([layer, ...(node.llmInherit ? layers : [])]);
      if (carried !== null && (path.length > 0 || !readsOnlyInputs(carried))) {
        // Its own layers resolve when it runs; only the layers below them are known now, and recorded.
        const base = node.llmInherit ? copied(parentConfig) : {};
        const agent = label ?? `Agent ${reprText(key)}`;
        checkName(base["connection"], view, agent);
        checkKnownRequest(carried, base, view, { subject: agent, writtenProvider: provider(writtenLiterals(node.ownLlmConfig)) });
        setField(scope.callTime as ValueRecord, key, base as Value);
        node.llmConfig = null;
      } else {
        let resolved: Config;
        let authored: Config;
        if (carried === null) {
          resolved = literalLayer(node.ownLlmConfig, inputs);
          validateLayer(resolved);
          authored = mergeLlmConfig(resolved, node.llmInherit ? flowLayer : {});
        } else {
          [resolved, authored] = resolveCarried(carried, node, parentConfig, { path: key, label, inputs });
        }
        const written = provider({ written: node.ownLlmConfig, resolved });
        const config = resolveAgentConfig(authored, { view, path: key, label, writtenProvider: written });
        node.llmConfig = copied(config);
        setField(scope.effective as ValueRecord, key, copied(config) as Value);
      }
    }

    // Copy at EACH callsite. A copy of only the root preserves shared descendant aliases and lets
    // differently configured parents interfere.
    const children = setChildren(node);
    for (const child of children) resolveFlow(child.flow, flowLayer, { ...scope, path: childPath(nodePath, child), above: layers });
  }
}

const FLOW_SUBJECT = "flow llm_config";

/**
 * Check the connection name that `layer`, a flow's or an agent's as written, holds as a literal: the run's log
 * holds the flow's text, so a key there would show, whatever a layer above says (`checkName`).
 */
function checkWrittenName(layer: unknown, view: ConnectionView | null, subject: string): void {
  const written = layer instanceof ValueTemplate ? layer.value : layer;
  // A value is checked once it is known.
  if (!isRecord(written) || valueLeaves(layer).some(([field]) => field[0] === "connection")) return;
  checkName(plainText(written["connection"]), view, subject);
}

/** Return the text a tag's binding or a host's fill holds as a field beside a value (`Verbatim`); any other value as it is. */
function plainText(field: unknown): unknown {
  if (field instanceof Binding) return plainText(field.source);
  return field instanceof Verbatim ? field.text : field;
}

/**
 * Throw `RangeError`, its message starting with `subject`, unless `name` is unset or one a run can request
 * (`checkRequestedName`), and no key (`ConnectionView.refuseKey`).
 */
function checkName(name: unknown, view: ConnectionView | null, subject: string): void {
  if (name === undefined || name === null) return;
  try {
    const requested = checkRequestedName(name);
    view?.refuseKey(requested);
  } catch (error) {
    if (error instanceof RangeError) throw new YianRangeError(`${subject}: ${error.message}`, { cause: error });
    throw error;
  }
}

/**
 * Throw `ConnectionUnavailable` (`connectionOfAnother`) when the connection a call-time agent asks for is
 * another provider's than the one it asks for, and no value can change either (`knownRequest`). So where its start
 * finds the two apart, the name has moved since. A name that gives no connection now is left to the agent's start,
 * which stops for it.
 */
function checkKnownRequest(
  carried: Binding,
  base: Readonly<Config>,
  view: ConnectionView | null,
  agent: { readonly subject: string; readonly writtenProvider: string | null },
): void {
  const { connection = null, provider = null } = knownRequest(carried, base) ?? {};
  if (view === null || connection === null || provider === null) return;
  let reached: string | undefined;
  try {
    reached = view.byName(connection)?.provider;
  } catch (error) {
    // An environment connection whose variables are refused.
    if (!(error instanceof RangeError)) throw error;
  }
  if (reached !== undefined && reached !== provider) throw connectionOfAnother(connection, reached, { provider, ...agent });
}

/**
 * Return a flow's layer as its agents inherit it at run start.
 *
 * The run's flow keeps its values that read only its inputs, resolved; every other value is
 * dropped with its field, since no agent that inherits the layer statically can read it.
 */
function runStartFlowLayer(flow: CascadeFlow, root: boolean, inputs: RunInputs): Config {
  const authored = flow.flowLlmConfig ?? {};
  let layer: Config;
  if (isRecord(authored)) {
    layer = copied(authored);
  } else {
    const where = (field: ValuePath) => fieldWhere(FLOW_SUBJECT, field);
    const known = keepValues(authored, root ? readsOnlyInputs : () => false);
    const pool = root ? inputs.poolFor(known, where) : inputs.emptyPool();
    layer = resolved(() => resolveLayer(known, pool, { where, declared: inputs.declared }));
    if (root) checkResolvedLayer(layer, FLOW_SUBJECT, { written: known });
  }
  validateLayer(layer);
  return layer;
}

/** Return an agent's own layer that holds no value as a plain record. */
function literalLayer(layer: unknown, inputs: RunInputs): Config {
  if (isRecord(layer)) return copied(layer);
  return resolveLayer(layer, inputs.emptyPool());
}

/**
 * Resolve an agent's reserved `__llm_config` layers and merge them over the caller's; return its own layer, resolved,
 * and the merge.
 *
 * The agent is in the run's flow, and its values read just the run's inputs.
 */
function resolveCarried(
  carried: Binding,
  node: AgentNode,
  parentConfig: Readonly<Config>,
  options: { path: string; label: string | null; inputs: RunInputs },
): [own: Config, merged: Config] {
  const subject = options.label || `node ${reprText(options.path)} llm_config`;
  const nodeWhere = (field: ValuePath) => fieldWhere(subject, field);
  const flowWhere = (field: ValuePath) => fieldWhere(FLOW_SUBJECT, field);
  const where = (field: ValuePath) => (field[0] === "node" ? nodeWhere : flowWhere)(field.slice(1));

  const pool = options.inputs.poolFor(carried.source, where);
  const declared = options.inputs.declared;
  const [nodeLayer, flowLayer] = resolved(() => resolveLayers(carried, pool, { nodeWhere, flowWhere, declared }));
  const written = (carried.source as ValueTemplate).value as Record<string, unknown>;
  checkResolvedLayer(nodeLayer, subject, { written: Object.hasOwn(written, "node") ? written["node"] : null });
  checkResolvedLayer(flowLayer, FLOW_SUBJECT, { written: Object.hasOwn(written, "flow") ? written["flow"] : null });
  return [nodeLayer, node.llmInherit ? mergeLlmConfig(nodeLayer, mergeLlmConfig(flowLayer, parentConfig)) : nodeLayer];
}

/**
 * Return the provider the flow of a run writes for its agent `nodeId` (`writtenProvider`), or `null` for another node.
 *
 * @param flow The run's flow, grown as the run has.
 * @param pool The run's values. The agent has started, so those its layers read are there.
 */
export function runWrittenProvider(flow: CompiledFlow, pool: VariablePool, nodeId: string): string | null {
  const node = flow.nodes.get(nodeId);
  if (!(node instanceof AgentNode)) return null;
  const flows = node.llmInherit ? flowsTo(flow, staticPathOf(nodeId).split("/")).reverse() : [];
  const above = flows.map(({ flowLlmConfig }) => writtenLiterals(flowLlmConfig));
  const carried = flow.wiring.get(nodeId)?.get(LLM_CONFIG_KEY) ?? null;
  if (carried === null) return writtenProvider([writtenLiterals(node.ownLlmConfig), ...above]);
  const where = (field: ValuePath) => fieldWhere(LLM_CONFIG_KEY, field);
  const parts = (carried.source as ValueTemplate).value as Record<string, unknown>;
  const [own, ownFlow] = resolveLayers(carried, pool, { nodeWhere: where, flowWhere: where, declared: poolDeclaredTypes(flow) });
  // A value of a flow further out reaches the agent only from the run's own flow, the last: it writes no provider.
  return writtenProvider([{ written: parts["node"], resolved: own }, { written: parts["flow"], resolved: ownFlow }, ...above.slice(1)]);
}

/** Return the flows that hold the agent at static `path`, `flow`, the outermost, first. */
function flowsTo(flow: CascadeFlow, [nodeId, ...rest]: readonly string[]): CascadeFlow[] {
  if (rest.length === 0) return [flow];
  const child = nodeChildren(flow.nodes.get(nodeId!)!).find(({ segment }) => segment === null || segment === rest[0])!;
  return [flow, ...flowsTo(child.flow, child.segment === null ? rest : rest.slice(1))];
}

/**
 * Return the `connection` and `provider` each call-time agent requests its connection by, keyed by static agent
 * path, where run start knows them (`knownRequest`).
 *
 * @param flow The run's flow; its static call tree is walked, unchanged.
 * @param callTime Each call-time agent's base, keyed by static agent path (`RunLLM.callTime`).
 */
export function knownCallTimeRequests(
  flow: CascadeFlow,
  callTime: Readonly<Record<string, Readonly<Config>>>,
): Record<string, Config> {
  const known: Record<string, Config> = {};
  for (const [path, node, owner] of staticAgents(flow)) {
    if (!Object.hasOwn(callTime, path)) continue;
    const request = knownRequest(owner.wiring.get(node.id)!.get(LLM_CONFIG_KEY)!, callTime[path]!);
    if (request !== null) setField(known as ValueRecord, path, { ...request });
  }
  return known;
}

/**
 * Return the config the last start of each unsettled agent recorded (`AgentNode.recordedLlmConfig`), with
 * the connection it bound.
 *
 * An agent that has not started records nothing; its config is checked when it starts.
 *
 * @param nodes The run's live nodes, keyed by node id.
 * @param steps The steps of each unsettled node, keyed by node id.
 * @returns Each recorded config, keyed by node id.
 */
export function inFlightLlmConfigs(
  nodes: ReadonlyMap<string, unknown>,
  steps: ReadonlyMap<string, readonly unknown[]>,
): Record<string, Config> {
  const configs: Record<string, Config> = {};
  for (const [nodeId, nodeSteps] of steps) {
    const node = nodes.get(nodeId);
    if (node instanceof AgentNode) {
      const recorded = node.recordedLlmConfig(nodeSteps);
      if (recorded !== null) setField(configs as ValueRecord, nodeId, recorded as Value);
    }
  }
  return configs;
}

/**
 * Name the `llm_config` of each run-start agent whose config takes values.
 *
 * A run-start check of such an agent's effective config names the field at fault under this
 * subject. An agent of the run's flow whose layers carry values is named by its own layer. When
 * the run's flow layer holds values, every other agent that inherits it, at any depth, is named
 * with `(flow llm_config)`.
 *
 * @param flow The run's flow.
 * @returns The subject, such as `node 'chat' llm_config`, `Agent 'c/a' (flow llm_config)` or a
 *   synthesized agent's label, keyed by static agent path.
 */
export function valueConfigSubjects(flow: CascadeFlow): Map<string, string> {
  const flowValues = valueLeaves(flow.flowLlmConfig ?? null).length > 0;
  const subjects = new Map<string, string>();
  for (const [path, node, owner] of staticAgents(flow)) {
    const parts = path.split("/");
    const nodeId = parts.at(-1)!;
    if (owner.wiring.get(nodeId)?.has(LLM_CONFIG_KEY)) {
      if (owner === flow) {
        const label = agentLabel(node.llmConfigLabel, "");
        subjects.set(path, label || `node ${reprText(nodeId)} llm_config`);
      }
    } else if (flowValues && node.llmInherit) {
      const agent = agentLabel(node.llmConfigLabel, parts.slice(0, -1).join("/")) || `Agent ${reprText(path)}`;
      subjects.set(path, `${agent} (${FLOW_SUBJECT})`);
    }
  }
  return subjects;
}

/** Run one resolution, reporting a binding failure (it names its field) as a plain `RangeError`. */
function resolved<T>(resolve: () => T): T {
  try {
    return resolve();
  } catch (error) {
    if (!(error instanceof BindingError)) throw error;
    throw new YianRangeError(error.message);
  }
}

/** Return each static agent's path, node and the flow it is in, without mutating. */
function staticAgents(flow: CascadeFlow, path: readonly string[] = []): [string, AgentNode, CascadeFlow][] {
  const agents: [string, AgentNode, CascadeFlow][] = [];
  for (const [nodeId, node] of flow.nodes) {
    const nodePath = [...path, nodeId];
    if (node instanceof AgentNode) agents.push([pathKey(nodePath), node, flow]);
    for (const child of nodeChildren(node)) agents.push(...staticAgents(child.flow, childPath(nodePath, child)));
  }
  return agents;
}

/** Return the static paths of the `staticAgents` entries whose layers ride `__llm_config`. */
function carryingAgentPaths(statics: readonly [string, AgentNode, CascadeFlow][]): Set<string> {
  const paths = new Set<string>();
  for (const [path, , owner] of statics) {
    if (owner.wiring.get(path.split("/").at(-1)!)?.has(LLM_CONFIG_KEY)) paths.add(path);
  }
  return paths;
}

/**
 * Map each synthesized agent's static path to the authored site of its `llm_config`.
 *
 * Walks the static tree like the effective map does, without mutating it. An authored agent has no
 * label and is absent, so its messages keep naming its path.
 *
 * @param flow The flow whose static agents to label.
 * @returns The label of each labelled agent, keyed by static agent path.
 */
export function staticAgentLabels(flow: CascadeFlow): Map<string, string> {
  return agentLabels(staticAgents(flow));
}

/** Map each labelled `staticAgents` entry's path to its label, at the callsite holding it. */
function agentLabels(statics: readonly [string, AgentNode, CascadeFlow][]): Map<string, string> {
  const labels = new Map<string, string>();
  for (const [path, node] of statics) {
    const label = agentLabel(node.llmConfigLabel, path.split("/").slice(0, -1).join("/"));
    if (label !== null) labels.set(path, label);
  }
  return labels;
}

/** Apply already-validated configs and bases, and de-alias children recursively. */
function applyFlow(
  flow: CascadeFlow,
  effective: Readonly<Record<string, Config>>,
  callTime: Readonly<Record<string, Config>>,
  path: readonly string[],
): void {
  for (const [nodeId, node] of flow.nodes) {
    const nodePath = [...path, nodeId];
    if (node instanceof AgentNode) {
      const key = pathKey(nodePath);
      if (Object.hasOwn(callTime, key)) {
        node.llmConfig = null;
        const template = flow.wiring.get(nodeId)!.get(LLM_CONFIG_KEY) as Binding;
        node.callTime = new CallTimeLLM({ path: key, base: copied(callTime[key]!), template });
      } else {
        node.llmConfig = copied(effective[key]!);
        node.callTime = null;
      }
    }

    for (const child of setChildren(node)) applyFlow(child.flow, effective, callTime, childPath(nodePath, child));
  }
}

/** Encode one non-empty static author path. */
function pathKey(path: readonly string[]): string {
  return path.join("/");
}

/** Give `node` a private copy of each static child flow, and return the copies with their segments. */
function setChildren(node: Node): StaticChild[] {
  const children = nodeChildren(node);
  if (children.length === 0) return children;
  const copies = children.map(({ segment, flow }) => ({ segment, flow: copyGraph(flow) }));
  setNodeChildren(node, copies.map((child) => child.flow));
  return copies;
}

/** Where `node` calls `child`: the node itself (a CALL, MAP or LOOP), or a flow tool by its grant. */
function callsiteOf(node: Node, child: StaticChild): Callsite {
  return child.segment === null ? (node as Node & Callsite) : { flowId: child.segment, origin: node.origin };
}

/** Return an independent deep copy of a config record. */
function copied<T>(config: T): T & Config {
  return copyValue(config as Value) as T & Config;
}
