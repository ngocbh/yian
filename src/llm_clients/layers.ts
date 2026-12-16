/**
 * Resolve one agent's `llm_config` layers into its complete effective configuration.
 *
 * The compile-time cascade (`compile/llm_cascade.ts`) merges each agent's authored layers over the
 * static call tree and calls `resolveAgentConfig` per agent; `validateLayer` checks every layer
 * before it is merged and `requireConcreteSelection` checks a complete or recorded config before a
 * run uses it. Nothing here reads the environment or saved settings: the host passes a view of its
 * connections in. Every function takes yian values (integers as `bigint`); a key whose value
 * is `undefined` is absent, while `null` counts as written.
 */

import { compareCodeUnits, reprText } from "../diagnostics.ts";
import { YianRangeError } from "../typesys/errors.ts";
import { writeAsText } from "../typesys/values.ts";
import {
  has,
  credentialFieldError,
  LLM_CONFIG_KEYS,
  mergeLlmConfig,
  own,
  removedFormError,
  RETIRED_LLM_CONFIG_KEYS,
  SUPPORTED_LLM_PROVIDERS,
} from "./config.ts";
import {
  type AgentConfig,
  connectionOfAnother,
  connectionUnavailable,
  type ConnectionView,
  missingModelMessage,
  type RequestedConnection,
  resolveRequested,
} from "./connection.ts";
import { blockSchema, checkObject, type Issue, ValidationError } from "./provider_blocks.ts";

const REQUIRED_SELECTION_FIELDS: readonly string[] = ["provider", "model"];

/**
 * Return one agent's complete effective configuration from its merged authored layers.
 *
 * `authored` is the agent's node layer already merged over its flow, enclosing and host layers (or
 * over nothing under `inherit: false`); it is not mutated. `view` is the run start's: where a layer
 * sets no provider or no model, the connection the layers request in it gives them (their own, else
 * their provider's default, else the overall default), and its name is the result's `connection`, so
 * a default changed later doesn't move the agent. Layers that set both and no connection request
 * one at each start, unless the host's allow-list leaves out their provider's default now. With `view`
 * `null`, for models that bind no connection, nothing is filled. The
 * result is then checked as a concrete selection. Every message names `path`, the agent's static
 * path, unless `label`, the authored site of a synthesized agent's `llm_config`, is given.
 * `writtenProvider` is the provider the flow itself writes for the agent, which such a refusal holds.
 *
 * Returns a new configuration that shares no value with the input. Throws `ConnectionUnavailable` (a
 * `RangeError`) if its connection is missing, another provider's or one the host doesn't allow, and
 * `RangeError` if the agent has no provider or no model, its connection is refused, or the result is not a
 * concrete, valid selection.
 */
export function resolveAgentConfig(
  authored: Readonly<AgentConfig>,
  options: { view: ConnectionView | null; path: string; label: string | null; writtenProvider?: string | null },
): AgentConfig {
  const { view, path, label, writtenProvider = null } = options;
  const config = mergeLlmConfig(structuredClone(authored) as AgentConfig, {});
  const lacks = (field: string) => !truthy(own(config, field));
  const subject = label ?? `Agent ${reprText(path)}`;
  if (view !== null && (has(config, "connection") || lacks("provider") || lacks("model"))) {
    fillFromConnection(config, view, { subject, writtenProvider });
  } else if (view !== null) {
    refuseUnlistedDefault(config, view, { subject, writtenProvider });
  }
  if (lacks("provider") || lacks("model")) {
    const provider = own(config, "provider") ?? null;
    const strayModel = provider === null && (view?.defaultModel ?? null) !== null;
    throw new YianRangeError(missingModelMessage(path, provider, { strayModel, label }));
  }
  requireConcreteSelection(config, { path, label });
  return config;
}

/** The agent a refused connection is for: how its message names it, and the provider the flow writes for it. */
type Asking = { readonly subject: string; readonly writtenProvider: string | null };

/**
 * Refuse `config`, which sets a provider and a model and no connection, when the host's allow-list leaves out
 * the provider's default in `view`, which its start would request. Reads only the view.
 */
function refuseUnlistedDefault(config: AgentConfig, view: ConnectionView, agent: Asking): void {
  const provider = own(config, "provider");
  const name = typeof provider === "string" ? view.providerDefault(provider) : null;
  if (name !== null && view.unlisted(name, null) !== null) {
    throw connectionUnavailable(view, name, { provider: provider as string, isDefault: true, ...agent });
  }
}

/**
 * Set on `config` the provider, the model and the name of the connection it requests in `view`, what there
 * is of them. Throws the refusal of one `agent` can't have.
 */
function fillFromConnection(config: AgentConfig, view: ConnectionView, agent: Asking): void {
  const { connection: named = null, provider = null, model = null } = config as Partial<Record<string, string | null>>;
  let requested: RequestedConnection | null;
  try {
    requested = resolveRequested(view, { connection: named, provider, model });
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    throw new YianRangeError(`${agent.subject}: ${error.message}`, { cause: error });
  }
  if (requested !== null) {
    const { name, connection } = requested;
    if (connection === null) throw connectionUnavailable(view, name, { provider, isDefault: named === null, ...agent });
    if (provider !== null && provider !== connection.provider) {
      throw connectionOfAnother(name, connection.provider, { provider, ...agent });
    }
    config["connection"] = name;
    config["provider"] = connection.provider;
  }
  const used = requested === null ? (model ?? view.defaultModel) : requested.model;
  if (used !== null) config["model"] = used;
}

/**
 * Reject a config that could fall through to ambient provider/model settings.
 *
 * `config` is one agent's effective configuration, of yian values. Every message names `path`, the
 * agent's static path, unless `label`, the authored site of a synthesized agent's `llm_config`, is
 * given.
 *
 * Throws `RangeError` if the config has a bad field, or no concrete provider/model.
 */
export function requireConcreteSelection(
  config: Readonly<AgentConfig>,
  options: { path: string; label?: string | null },
): void {
  const subject = options.label || reprText(options.path);
  // A retired key can only come from a map recorded before it retired; such a finished run still
  // replays, and resuming an unfinished one refuses it per agent.
  validateLayer(Object.fromEntries(Object.entries(config).filter(([key]) => !RETIRED_LLM_CONFIG_KEYS.has(key))));
  const missing = REQUIRED_SELECTION_FIELDS.filter((field) => {
    const value = own(config, field);
    return typeof value !== "string" || !value;
  });
  if (missing.length > 0) {
    throw new YianRangeError(`effective LLM config for ${subject} lacks concrete fields: ${writeAsText(missing)}`);
  }
}

/**
 * Reject credentials, unknown fields, retired options and over-deep provider blocks before
 * composition.
 *
 * `config` is one authored, host, or defaults layer, of yian values. Throws `RangeError` if the
 * layer sets a credential field, or a retired or unknown key;
 * `ValidationError` (a `RangeError`) if a provider block's free-form field nests deeper than
 * `current().maxValueNesting` levels, located as `LLMConfig` locates it.
 */
export function validateLayer(config: Readonly<AgentConfig>): void {
  const credential = credentialFieldError(config);
  if (credential !== null) throw new YianRangeError(credential[1]);
  const removed = removedFormError(config);
  if (removed !== null) throw new YianRangeError(removed);
  // The loader checks authored values; a host layer is checked here only for unknown keys, which
  // would otherwise be recorded and silently ignored. Its values, including block contents, are
  // checked against the effective config before the run starts (`checkModelConfig`) and when the
  // model client is built.
  const unknown = Object.keys(config)
    .filter((key) => has(config, key) && !LLM_CONFIG_KEYS.has(key))
    .sort(compareCodeUnits);
  if (unknown.length > 0) {
    throw new YianRangeError(
      `llm_config has unknown field(s) ${writeAsText(unknown)} ` +
        `(allowed: ${[...LLM_CONFIG_KEYS].sort(compareCodeUnits).join(", ")})`,
    );
  }
  rejectDeepBlocks(config);
}

/**
 * Refuse each provider block of `config` whose free-form field nests too deeply, before the
 * layer is copied (the copy recurses). The block's other values are checked once it is merged.
 */
function rejectDeepBlocks(config: Readonly<AgentConfig>): void {
  const issues: Issue[] = [];
  for (const key of SUPPORTED_LLM_PROVIDERS) {
    if (!has(config, key)) continue;
    for (const issue of checkObject(blockSchema(key), config[key]).issues) {
      if (issue.type === "too_deep") issues.push({ ...issue, loc: [key, ...issue.loc] });
    }
  }
  if (issues.length > 0) throw new ValidationError("LLMConfig", issues);
}

/** Whether the yian value `value` counts as set: empty strings, lists and records don't. */
function truthy(value: unknown): boolean {
  if (Array.isArray(value)) return value.length > 0;
  if (value !== null && typeof value === "object") return Object.values(value).some((item) => item !== undefined);
  return Boolean(value);
}
