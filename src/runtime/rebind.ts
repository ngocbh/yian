/**
 * The rebind of a run's connections: `advance`'s `rebind` says which connection each name the run asks
 * for stands for from now on. It is checked against everything of the run that asks for the name before
 * any of it is recorded (`RunResumed.rebound`).
 *
 * Knows about: compile/llm_cascade, diagnostics, llm_clients (connections), runtime (the state, the starts an
 *              advance makes), typesys.
 */

import { inFlightLlmConfigs } from "../compile/llm_cascade.ts";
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
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { isRecord } from "../typesys/values.ts";
import { NodeState } from "./common.ts";
import type { NextStart } from "./engine.ts";
import { type RunState, startsInterrupted } from "./state.ts";

/** Why a rebind is refused. */
export type RebindRefusal =
  | "rebind.finished"
  | "rebind.models"
  | "rebind.name"
  | "rebind.unknown_name"
  | "rebind.target"
  | "rebind.provider"
  | "rebind.method"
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

  /** Hold `code` and the message. */
  constructor(code: RebindRefusal, message: string) {
    super(message);
    this.code = code;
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
 * be of the provider and method the run bound the name to, so it fits each agent that started on it, and fit
 * every other config that asks for it: those of `starts`, and the ones run start fixed of agents that may
 * still start.
 *
 * @param connections Reads the connections there are now; read only for an entry.
 * @param starts The starts this advance would make at once (`nextStarts`).
 * @throws RebindRefused with the code of the check that failed.
 */
export function reboundConnections(
  state: RunState,
  entries: ReadonlyMap<string, string>,
  connections: () => ConnectionView | null,
  starts: readonly NextStart[],
): Readonly<Record<string, Connection>> {
  if (entries.size === 0) return {};
  const view = connections();
  if (view === null) throw new RebindRefused("rebind.models", "the models given to this run bind no connections, so none can be rebound");
  const started = Object.entries(inFlightLlmConfigs(state.flow.nodes, state.nodeSteps));
  const starting = starts.map(({ nodeId, asked }): Asking => ({ node: nodeId, name: askedName(view, asked), config: asked }));
  const asking: Asking[] = [
    ...starting,
    ...Object.entries(state.effectiveLlmByStaticPath)
      .filter(([path]) => mayStart(state, path))
      .map(([node, config]) => ({ node, name: config["connection"] as string | null, config })),
  ];
  const known = new Set([...state.connections.keys(), ...starting.flatMap(({ name }) => name ?? [])]);
  const rebound: [string, Connection][] = [];
  for (const [name, target] of entries) {
    if (!known.has(name)) throw unknownName(view, name, known);
    const bound = state.connections.get(name) ?? null;
    const given = targetOf(view, name, target);
    if (bound !== null && isBound(given, bound)) continue;
    const refuse = (code: RebindRefusal, why: string) => new RebindRefused(code, `the run can't rebind ${reprText(name)} there: ${why}`);
    for (const [code, field] of [["rebind.provider", "provider"], ["rebind.method", "method"]] as const) {
      if (bound === null || bound[field] === given[field]) continue;
      const has = field === "provider" ? "of provider" : "whose method is";
      throw refuse(code, `it bound a connection ${has} ${bound[field]}, and that one's is ${given[field]}`);
    }
    for (const { node, config } of asking.filter((each) => each.name === name)) {
      const wanted = (config["provider"] ?? null) as string | null;
      if (wanted !== null && wanted !== given.provider) {
        throw refuse("rebind.provider", `node ${reprText(node)} asks for provider ${wanted}, and that one's is ${given.provider}`);
      }
      const on = { ...config, provider: given.provider };
      const problem = blockRefusal(on, given, view.defaultModel);
      // One that the provider's usual API refuses too isn't the rebind's to fix: its start fails by itself.
      if (problem !== null && blockRefusal(on, bound, null) === null) {
        throw refuse("rebind.block", blockProblem(`node ${reprText(node)} llm_config`, refusedBlock(on).slice(1), problem));
      }
    }
    if (given.id !== bound?.id) {
      for (const [node, config] of started) {
        if (config["connection"] !== name || !needsReasoning(state, node, config)) continue;
        throw refuse(
          "rebind.thinking",
          `node ${reprText(node)} is in the middle of its tool calls with Anthropic's manual thinking, which only the ` +
            "connection that gave it takes back; interrupt that turn first",
        );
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

/** Whether an agent at the static path `path` may still start: the top-level node it is in hasn't ended. */
function mayStart(state: RunState, path: string): boolean {
  return state.nodeState.get(path.split("/")[0]!) === NodeState.UNKNOWN;
}

/** The refusal of `name`, which isn't one of `known`, the names the run can rebind. */
function unknownName(view: ConnectionView, name: string, known: ReadonlySet<string>): RebindRefused {
  try {
    view.refuseKey(name);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return new RebindRefused("rebind.name", error.message);
  }
  const names = [...known].map((each) => reprText(each)).join(", ");
  const can = names === "" ? "it can rebind none" : `it can rebind ${names}`;
  return new RebindRefused("rebind.unknown_name", `the run can't rebind ${reprText(name)}: no agent has bound it or is about to; ${can}`);
}

/** Return the connection `target` names in `view`, which `name` is to stand for. */
function targetOf(view: ConnectionView, name: string, target: string): NamedConnection {
  let why = "there is no such connection, or this run or this yian can't use it";
  try {
    const found = isRequestedName(target) ? view.byName(target) : null;
    if (found !== null) return found;
  } catch (error) {
    // An environment connection whose variables are refused: the reason names the variable, and never its value.
    if (!(error instanceof RangeError)) throw error;
    why = error.message;
  }
  throw new RebindRefused("rebind.target", `the connection to rebind ${reprText(name)} to can't be used: ${why}`);
}

/** Why `connection` refuses what `config` sets, on `defaultModel` when neither has a model; `null` when it takes it. */
function blockRefusal(config: Readonly<Record<string, unknown>>, connection: NamedConnection | Connection | null, defaultModel: string | null): string | null {
  const named = connection !== null && "headerNames" in connection ? connection : null;
  try {
    checkModelConfig({
      ...config,
      model: config["model"] ?? named?.model ?? defaultModel,
      _connection: named === null ? connection : connectionRecord(named),
    });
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
