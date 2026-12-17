/**
 * The rebind of a run's connections: `advance`'s `rebind` says which connection each name the run asks
 * for stands for from now on. It is checked against everything of the run that asks for the name before
 * any of it is recorded (`RunResumed.rebound`).
 *
 * Knows about: compile/llm_cascade, diagnostics, llm_clients (connections), nodes/ids, runtime (the state, the
 *              starts an advance makes), typesys.
 */

import { inFlightLlmConfigs, knownCallTimeRequests, runWrittenProvider } from "../compile/llm_cascade.ts";
import { reprText } from "../diagnostics.ts";
import {
  blockProblem,
  checkModelConfig,
  type Connection,
  connectionRecord,
  type ConnectionView,
  isBound,
  type NamedConnection,
  refusedBlock,
  startName,
} from "../llm_clients/connection.ts";
import { isRequestedName } from "../llm_clients/connection_settings.ts";
import { staticPathOf } from "../nodes/ids.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { isRecord } from "../typesys/values.ts";
import { NodeState } from "./common.ts";
import type { NextStart } from "./engine.ts";
import { type RunState, startsInterrupted } from "./state.ts";

/** Why a rebind is refused. */
export type RebindRefusal =
  | "rebind.models"
  | "rebind.name"
  | "rebind.unknown_name"
  | "rebind.target"
  | "rebind.provider"
  | "rebind.method"
  | "rebind.model"
  | "rebind.block"
  | "rebind.thinking";

/**
 * `advance`'s `rebind` can't be done, and nothing was appended. Its message never shows the connection an
 * entry gave, which may be a key pasted by mistake.
 */
export class RebindRefused extends YianRangeError {
  override name = "RebindRefused";
  /** Why it was refused. */
  readonly code: RebindRefusal;
  /** The name whose entry was refused; `null` when the whole rebind was. */
  readonly connection: string | null;
  /**
   * The ids of the agents at work on `connection`, with those the rebind would let pass: each has started on it and
   * hasn't ended, nor will it on an interrupt it has. Empty with none, or when `connection` is `null`. An agent yet
   * to start isn't one, though an interrupt may end its turn too.
   */
  readonly atWork: readonly string[];
  /**
   * The provider the flow itself writes for an agent that asks for `connection`, when no value can change it and the
   * new connection is another provider's. The agent runs only on that provider, in any run of the flow, so a new run
   * helps only if it finds a login of it. It can be another agent than the message names, also one that has ended or
   * that this run left out, as a new run checks them all. `null` when none is known, so another pick or a new run may
   * help, and when there is no new connection to compare with.
   */
  readonly writtenProvider: string | null;

  /** Hold `code`, the message, `connection`, `atWork` and `writtenProvider`. */
  constructor(
    code: RebindRefusal,
    message: string,
    connection: string | null = null,
    atWork: readonly string[] = [],
    writtenProvider: string | null = null,
  ) {
    super(message);
    this.code = code;
    this.connection = connection;
    this.atWork = Object.freeze([...atWork]);
    this.writtenProvider = writtenProvider;
  }
}

/** A model config of the run that asks for a connection by `name`, and the node whose config it is. */
interface Asking {
  readonly node: string;
  readonly name: string | null;
  readonly config: Readonly<Record<string, unknown>>;
}

/**
 * Return the entries of `rebind`, as `advance` was given it: the connection each name is to stand for.
 *
 * @throws RebindRefused `rebind.name` when a key isn't a name a run can ask for.
 * @throws TypeError when `rebind` isn't a plain object, or a value isn't a string.
 */
export function rebindEntries(rebind: unknown): ReadonlyMap<string, string> {
  if (rebind == null) return new Map();
  if (!isRecord(rebind)) throw new YianTypeError('rebind must be an object of connection names, such as { work: "work-2" }');
  const entries = Object.entries(rebind);
  for (const [name, target] of entries) {
    if (!isRequestedName(name)) throw new RebindRefused("rebind.name", "a name to rebind must be one the run asks a connection by");
    if (typeof target !== "string") throw new YianTypeError("each value of rebind must be a connection's name, a string");
  }
  return new Map(entries as [string, string][]);
}

/**
 * Return the connections `entries` give in place of those the run has bound, by the name the run asks for;
 * an entry that gives the same connection changes nothing and is left out. Nothing is changed.
 *
 * A name can be rebound once an agent has bound it, or when one of `starts` asks for it. The connection must
 * be of the provider and method of the one each agent still in flight under the name started on, or of the provider
 * it recorded, when its start's models bound none. It must also fit every config that asks for the name: those of
 * `starts`, and the ones run start fixed of agents that may still start, which hold the provider their login gave
 * where the flow sets none. An agent that has ended holds the name to nothing. A config that a later agent gets
 * from a value is known only as it starts.
 *
 * @param connections Reads the connections there are now; read only for an entry.
 * @param starts The starts this advance would make at once (`nextStarts`).
 * @param ending The nodes in flight that will end on their interrupt, binding nothing (`unboundStarts`).
 * @throws RebindRefused with the code of the check that failed.
 */
export function reboundConnections(
  state: RunState,
  entries: ReadonlyMap<string, string>,
  connections: () => ConnectionView | null,
  starts: readonly NextStart[],
  ending: ReadonlySet<string>,
): Readonly<Record<string, Connection>> {
  if (entries.size === 0) return {};
  const view = connections();
  if (view === null) throw new RebindRefused("rebind.models", "the models given to this run bind no connections, so none can be rebound");
  // One that names no connection asks for its provider's default as it starts.
  const nameOf = (config: Asking["config"]) => (config["connection"] as string | null) ?? askedName(view, config);
  const started = Object.entries(inFlightLlmConfigs(state.flow.nodes, state.nodeSteps)).filter(([node]) => !ending.has(node));
  const starting = starts.map(({ nodeId, asked }): Asking => ({ node: nodeId, name: askedName(view, asked), config: asked }));
  const mayStart = laterStarts(state, ending);
  const asking: Asking[] = [
    ...starting,
    ...Object.entries(state.effectiveLlmByStaticPath)
      .filter(([path]) => mayStart(path))
      .map(([node, config]) => ({ node, name: nameOf(config), config })),
  ];
  const known = new Set([...state.connections.keys(), ...starting.flatMap(({ name }) => name ?? [])]);
  // `RebindRefused.writtenProvider`, of every agent known to ask for the name, whether or not it still starts.
  const writtenBeside = (name: string, given: NamedConnection): string | null => {
    const agents: (readonly [string, Asking["config"]])[] = [
      ...started,
      ...starts.map(({ nodeId, asked }) => [nodeId, asked] as const),
      ...Object.entries(state.effectiveLlmByStaticPath),
      ...Object.entries(knownCallTimeRequests(state.flow, (state.callTimeLlm ?? {}) as Record<string, Asking["config"]>)),
    ];
    const written = agents.flatMap(([node, config]) => (nameOf(config) === name ? runWrittenProvider(state.flow, node) ?? [] : []));
    return written.find((provider) => provider !== given.provider) ?? null;
  };
  const rebound: [string, Connection][] = [];
  for (const [name, target] of entries) {
    const holding = started.filter(([, config]) => nameOf(config) === name);
    const atWork = holding.map(([node]) => node);
    const given = targetOf(view, name, target, atWork);
    if (!known.has(name)) throw unknownName(view, name, known, atWork, given instanceof RebindRefused ? null : writtenBeside(name, given));
    if (given instanceof RebindRefused) throw given;
    const bound = state.connections.get(name) ?? null;
    if (bound !== null && isBound(given, bound)) continue;
    const refuse = (code: RebindRefusal, why: string) =>
      new RebindRefused(code, `the run can't rebind ${reprText(name)} there: ${why}`, name, atWork, writtenBeside(name, given));
    for (const [node, config] of holding) {
      // A start whose models bind no connection recorded its provider alone.
      const on = (config["_connection"] as Connection | null) ?? { provider: config["provider"], method: given.method };
      for (const [code, field] of [["rebind.provider", "provider"], ["rebind.method", "method"]] as const) {
        if (on[field] === given[field]) continue;
        const has = field === "provider" ? "of provider" : "whose method is";
        throw refuse(
          code,
          `node ${reprText(node)} is in the middle of its work on a connection ${has} ${on[field]}, and that one's is ${given[field]}. ` +
            "Interrupt its turn first, or cancel the run",
        );
      }
      if (given.id === bound?.id || !needsReasoning(state, node, config)) continue;
      throw refuse(
        "rebind.thinking",
        `node ${reprText(node)} is in the middle of its tool calls with Anthropic's manual thinking, which only the ` +
          "connection that gave it takes back. Once that turn is interrupted it can be rebound, though Anthropic may " +
          "still refuse its next one",
      );
    }
    for (const { node, config } of asking.filter((each) => each.name === name)) {
      const wanted = (config["provider"] ?? null) as string | null;
      if (wanted !== null && wanted !== given.provider) {
        throw refuse("rebind.provider", `node ${reprText(node)} asks for provider ${wanted}, and that one's is ${given.provider}`);
      }
      const model = config["model"] ?? given.model ?? view.defaultModel;
      if (model === null) {
        const fix = "set YIAN_DEFAULT_MODEL, or the model of a saved connection";
        throw refuse("rebind.model", `node ${reprText(node)} sets no model, and that one has none; ${fix}`);
      }
      const on = { ...config, provider: given.provider };
      const problem = blockRefusal({ ...on, model }, connectionRecord(given));
      // One that the old connection's API refuses too, or the provider's usual one for a name not bound yet, isn't
      // the rebind's to fix: its start fails by itself. On another provider's connection, the block did nothing.
      const moves = bound !== null && bound.provider !== given.provider;
      if (problem !== null && (moves || blockRefusal(on, bound) === null)) {
        throw refuse("rebind.block", blockProblem(`node ${reprText(node)} llm_config`, refusedBlock(on).slice(1), problem));
      }
    }
    rebound.push([name, connectionRecord(given)]);
  }
  return Object.fromEntries(rebound);
}

/**
 * Return `configs`, the model configs a run recorded, as its agents go on with them when `bound` are the
 * connections the run has bound, by requested name: one that started, on the connection its name stands for
 * now; one that didn't, asking for that connection by its own name.
 */
export function reboundConfigs(
  configs: Readonly<Record<string, Readonly<Record<string, unknown>>>>,
  bound: ReadonlyMap<string, Connection>,
): Record<string, Readonly<Record<string, unknown>>> {
  return Object.fromEntries(
    Object.entries(configs).map(([id, config]) => {
      const now = bound.get(config["connection"] as string);
      if (now === undefined) return [id, config];
      return [id, { ...config, ...(Object.hasOwn(config, "_connection") ? { _connection: now } : { connection: now.name }) }];
    }),
  );
}

/** The name a start that asks for `config` requests of `view`; `null` when it can't request one, which its start says. */
function askedName(view: ConnectionView, config: Readonly<Record<string, unknown>>): string | null {
  try {
    const name = startName(view, config);
    if (name !== null) view.refuseKey(name);
    return name;
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}

/**
 * Return whether an agent at a static path may still start: it, or a node it is inside of, is undecided. A call,
 * map or loop that has begun isn't, but its nodes are there now, with a loop's next turn under its own path. A node
 * of `ending` (by id) will end binding nothing, so it counts as decided.
 */
export function laterStarts(state: RunState, ending: ReadonlySet<string>): (path: string) => boolean {
  const undecided = new Set(
    [...state.nodeState].flatMap(([id, now]) => (now === NodeState.UNKNOWN && !ending.has(id) ? [staticPathOf(id)] : [])),
  );
  return (path) => path.split("/").some((_, i, segments) => undecided.has(segments.slice(0, i + 1).join("/")));
}

/** The refusal of `name`, which isn't one of `known`, the names the run can rebind, with its `atWork` and `writtenProvider`. */
function unknownName(
  view: ConnectionView,
  name: string,
  known: ReadonlySet<string>,
  atWork: readonly string[],
  writtenProvider: string | null,
): RebindRefused {
  try {
    view.refuseKey(name);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return new RebindRefused("rebind.name", error.message);
  }
  const names = [...known].map((each) => reprText(each)).join(", ");
  const can = names === "" ? "it can rebind none" : `it can rebind ${names}`;
  const why = `the run can't rebind ${reprText(name)}: no agent has bound it or is about to; ${can}`;
  return new RebindRefused("rebind.unknown_name", why, name, atWork, writtenProvider);
}

/** Return the connection `target` names in `view`, which `name` is to stand for, or its refusal, with the agents `atWork` on it. */
function targetOf(view: ConnectionView, name: string, target: string, atWork: readonly string[]): NamedConnection | RebindRefused {
  let why = "there is no such connection, or this run or this yian can't use it";
  try {
    const found = isRequestedName(target) ? view.byName(target) : null;
    if (found !== null) return found;
  } catch (error) {
    // An environment connection whose variables are refused: the reason names the variable, and never its value.
    if (!(error instanceof RangeError)) throw error;
    why = error.message;
  }
  return new RebindRefused("rebind.target", `the connection to rebind ${reprText(name)} to can't be used: ${why}`, name, atWork);
}

/** Why `connection` refuses what `config` sets; `null` when it takes it. */
function blockRefusal(config: Readonly<Record<string, unknown>>, connection: Connection | null): string | null {
  try {
    checkModelConfig({ ...config, _connection: connection });
    return null;
  } catch (error) {
    if (error instanceof RangeError) return error.message;
    throw error;
  }
}

/**
 * Whether the next request of the started agent `nodeId` must carry reasoning that only its connection takes
 * back: its last reply made tool calls under Anthropic's manual thinking. One that will find itself interrupted
 * sends no other request.
 */
function needsReasoning(state: RunState, nodeId: string, config: Readonly<Record<string, unknown>>): boolean {
  const { provider, anthropic: block } = config;
  const thinking = isRecord(block) ? block["thinking"] : null;
  if (provider !== "anthropic" || !isRecord(thinking) || thinking["type"] !== "enabled") return false;
  const last = state.nodeSteps.get(nodeId)!.findLast((step) => step["kind"] === "model_call" && !Object.hasOwn(step, "error"));
  const reply = last?.["output"];
  const parts = isRecord(reply) && Array.isArray(reply["parts"]) ? reply["parts"] : [];
  return parts.some((part) => isRecord(part) && part["type"] === "tool_call") && !startsInterrupted(state, nodeId);
}
