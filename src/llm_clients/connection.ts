/**
 * The connections model calls use: their nonsecret identity, what a start binds, and what a call sends.
 *
 * There is no built-in provider or model: defaults come only from the environment and the saved
 * connections. `envConnections` reads the environment's `env:` connections, `connectionView` joins
 * them with a `ConnectionStore`'s as of now, and `resolveRequested` resolves the connection name and
 * model an agent start requests against a view. `bindConnection` binds it, and gives the identity a run
 * records (`Connection`). Auth storage owns credentials and refresh: `connectionCredentials` resolves
 * the credentials a call on a bound connection sends and the endpoint they belong to,
 * `callCredentials` lists them, and `scrubCallCredentials` scrubs them from the call's errors. A
 * recorded identity is internal, never a YAML option, and never contains a token, API key or header
 * value; its keys are snake_case because it goes into run logs, which spell keys that way.
 *
 * The `YIAN_*` limits, such as `YIAN_MAX_BASE_URL_CHARS`, come through `defaults.ts`'s `current()`;
 * everything else is read only through the `env` parameter (default `processEnv`), one variable
 * at a time: for the environment's connections, the variables of `ENV_CONNECTION_VARIABLES` and
 * `PROVIDER_BASE_URL_ENV`; `YIAN_DEFAULT_CONNECTION` and `YIAN_DEFAULT_MODEL` for a view's defaults;
 * `YIAN_DEFAULT_EMBEDDING` for `defaultEmbedding`; and, through `ConnectionStore`, `YIAN_AUTH_FILE`,
 * `XDG_CONFIG_HOME` and `HOME` for the store path. An empty value counts as unset.
 */

import { createHash } from "node:crypto";
import { isDeepStrictEqual } from "node:util";

import { type Env, processEnv } from "../defaults.ts";
import { compareCodeUnits, reprText } from "../diagnostics.ts";
import { BasicAuth } from "../llm/auth.ts";
import type { EmbeddingModel } from "../llm/embeddings.ts";
import { scrubError } from "../llm/errors.ts";
import { LOOPBACK_HOSTS, type Scheduler } from "../platform.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { isList, isRecord, valueRepr } from "../typesys/values.ts";
import {
  apiKeyEnvNames,
  AZURE_AD_TOKEN_ENV,
  ENV_CONNECTION_VARIABLES,
  type EnvConnectionVariable,
  envKeys,
  OPTIONAL_API_KEY_PROVIDERS,
  PROVIDER_BASE_URL_ENV,
} from "./api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  type ConnectionFaultCode,
  type Credentials,
  isUsableConnection,
  KEYLESS_LOGINS,
  type OAuthCredentials,
  SavedConnection,
} from "./auth/common.ts";
import { OpenAIAuth } from "./auth/openai.ts";
import {
  calledEndpoint,
  ConnectionStore,
  sameStoreFile,
  StorageError,
  type StoredConnection,
} from "./auth/store.ts";
import {
  credentialFieldError,
  credentialFieldValues,
  isProvider,
  LLMConfig,
  responsesBlockError,
  RETIRED_LLM_CONFIG_KEYS,
  splitOllamaBaseUrl,
  SUPPORTED_LLM_PROVIDERS,
  urlHoldsKey,
  validateBaseUrl,
  validateEndpoint,
} from "./config.ts";
import {
  checkRequestedName,
  holdsKey,
  isRequestedName,
  keyNameError,
  renameText,
  validateHeaderName,
  validateOrganization,
} from "./connection_settings.ts";
import {
  defaultEndpoint,
  OLLAMA_ENDPOINT,
  OPENAI_API_ENDPOINT,
  OPENAI_COMPATIBLE,
  SUBSCRIPTION_ENDPOINT,
} from "./endpoints.ts";
import { blockSchema, checkBlock, type Issue } from "./provider_blocks.ts";
import { redactKeys } from "./redact.ts";

/**
 * The nonsecret identity of a connection a run bound, as its records hold it (`_connection` on a
 * config). `name` is the one it had then; a run names it by the one it was requested by.
 */
export interface Connection {
  readonly name: string;
  readonly id: string;
  readonly provider: string;
  /** `none` is a connection without a credential, such as a local server's. */
  readonly method: "api_key" | "subscription" | "ad_token" | "none";
  readonly endpoint: string;
  readonly organization: string | null;
  readonly project: string | null;
  /** The names, sorted, of the extra headers its key sends. */
  readonly header_names: readonly string[];
}

/**
 * Whether calls on `connection` go to its provider itself, and not to another server that takes the
 * provider's requests, such as a gateway: to the host it calls by default for how it signs in, or one
 * below it, as a region's is (`eu.api.openai.com`), on any path. Azure's always do: its endpoint is
 * the customer's resource.
 */
export function atProviderEndpoint({ provider, method, endpoint }: Connection): boolean {
  const own = defaultEndpoint(provider, method);
  if (own === null) return true;
  const ownHost = new URL(own).host;
  const host = URL.canParse(endpoint) ? new URL(endpoint).host : "";
  return host === ownHost || host.endsWith(`.${ownHost}`);
}

/** One agent's `llm_config` as a mutable record of yian values. */
export type AgentConfig = Record<string, unknown>;

/**
 * The saved connections a host gives its calls: a store, the path of one, or `false` for none, which
 * leaves the environment's connections alone.
 */
export type Connections = string | ConnectionStore | false;

/**
 * Return the store the `connections` of a call's `options` gives, or `false`. Without the option,
 * return `undefined`: the call then uses the store its `env` names.
 *
 * @throws {TypeError} It is anything else. Set to `null` or `undefined`, the option isn't absent, so
 *   a host whose lookup of its own store finds nothing never uses the one in the user's home.
 */
export function connectionStore(
  options: { readonly connections?: Connections },
  env: Env = processEnv,
): ConnectionStore | false | undefined {
  if (!("connections" in options)) return undefined;
  const { connections } = options;
  if (connections === false || connections instanceof ConnectionStore) return connections;
  if (typeof connections === "string" && connections !== "") return new ConnectionStore(connections, { env });
  throw new YianTypeError(
    "connections must be a store's path, a ConnectionStore or false: omit `connections` for the environment's " +
      "store, or pass `false` for none",
  );
}

/** Return the option that passes on the `store` `connectionStore` returned: none for `undefined`. */
export function connectionsOption(
  store: ConnectionStore | false | undefined,
): { connections?: ConnectionStore | false } {
  return store === undefined ? {} : { connections: store };
}

/**
 * Return the allow-list `allow`, which a host gave as `option`, as a copy of its own: the names of the only
 * connections a run may use, saved or `env:`, or `null` for all.
 *
 * @throws {TypeError} It is neither a list nor `null`. Set to `undefined`, the option isn't absent, so a host
 *   whose lookup of its list finds nothing never allows all by accident.
 * @throws {RangeError} It holds anything but names a run can request, which is never echoed.
 */
export function allowedConnections(allow: unknown, option = "allow"): readonly string[] | null {
  if (allow === null) return null;
  if (!isList(allow)) throw new YianTypeError(`${option} must be a list of connection names, or null for all`);
  const names = [...allow].map((name) => {
    try {
      return checkRequestedName(name);
    } catch (error) {
      if (error instanceof RangeError) throw new YianRangeError(`${option} lists connection names: ${error.message}`);
      throw error;
    }
  });
  return Object.freeze(names);
}

/**
 * Say which agent has no model and the three ways to set one.
 *
 * `path` is the agent's static path, or `null` outside a flow; `provider` the selected provider,
 * if one is set. `strayModel` says `YIAN_DEFAULT_MODEL` is set, with no connection to use it on, and
 * `label`, the authored site of a synthesized agent's `llm_config`, is named instead of the path.
 */
export function missingModelMessage(
  path: string | null,
  provider: unknown,
  options: { strayModel?: boolean; label?: string | null } = {},
): string {
  const { strayModel = false, label = null } = options;
  let agent: string | null;
  if (label !== null) {
    // Uppercase the first code point; `slice(0, 1)` would split a surrogate pair.
    const [first = "", ...rest] = label;
    agent = first.toUpperCase() + rest.join("");
  } else if (path) {
    agent = `Agent ${reprText(path)}`;
  } else {
    agent = null;
  }
  let subject: string;
  if (provider === null || provider === undefined) {
    subject = agent ? `${agent} has no provider or model` : "No model is set";
  } else {
    const quoted = typeof provider === "string" ? reprText(provider) : valueRepr(provider);
    subject = agent ? `${agent} has no model for provider ${quoted}` : `No model is set for provider ${quoted}`;
  }
  const login = isProvider(provider) ? provider : "<provider>";
  let message = `${subject}; set llm_config.provider/model, pass --provider/--model, or run \`yian connection add ${login}\``;
  if (strayModel) {
    message +=
      "; YIAN_DEFAULT_MODEL is set but names no provider; set YIAN_DEFAULT_CONNECTION or run `yian connection add <provider>`";
  }
  return message;
}

/**
 * Check that `provider` has an embeddings API yian supports: OpenAI's, or an OpenAI-compatible
 * one.
 *
 * @throws {RangeError} Naming the providers that have one.
 */
export function checkEmbeddingProvider(provider: string): void {
  if (OPENAI_COMPATIBLE.includes(provider)) return;
  const others = OPENAI_COMPATIBLE.filter((name) => name !== "openai").join(", ");
  throw new YianRangeError(
    `provider \`${provider}\` has no embeddings API yian supports; use openai or an OpenAI-compatible ` +
      `provider (${others})`,
  );
}

/**
 * Return the embedding model `text` names as `provider/model`.
 *
 * @throws {RangeError} `text` isn't `provider/model`, holds a control character, or its provider
 *   has no embeddings API.
 */
export function embeddingModel(text: string): EmbeddingModel {
  // A store records the model, and messages and `yian memory` print it.
  if (/[\u0000-\u001f\u007f-\u009f]/.test(text)) throw new YianRangeError("provider/model can't hold control characters");
  const at = text.indexOf("/");
  const provider = text.slice(0, at).trim();
  const model = text.slice(at + 1).trim();
  if (at === -1 || provider === "" || model === "") throw new YianRangeError("give it as provider/model");
  checkEmbeddingProvider(provider);
  return { provider, model };
}

/**
 * Return the model a new VectorDB memory is made with when none is given: `YIAN_DEFAULT_EMBEDDING`,
 * else `store`'s saved default (`yian config embedding`), else `null`. `store` defaults to the store
 * `env` names; `false` is none.
 *
 * @throws {RangeError} The one in effect isn't `provider/model` on a provider with embeddings.
 * @throws AuthError The store can't be read.
 */
export function defaultEmbedding(options: { env?: Env; store?: ConnectionStore | false } = {}): EmbeddingModel | null {
  const { env = processEnv } = options;
  const set = env("YIAN_DEFAULT_EMBEDDING") || null;
  const saved = () => {
    const store = options.store ?? new ConnectionStore(null, { env });
    return store === false ? null : store.read().defaultEmbedding;
  };
  const text = set ?? saved();
  if (text === null) return null;
  try {
    return embeddingModel(text);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    const named =
      set === null ? `The saved default embedding model ${reprText(text)}` : `YIAN_DEFAULT_EMBEDDING=${reprText(text)}`;
    const fix = set === null ? "; run `yian config embedding provider/model`" : "";
    throw new YianRangeError(`${named} is invalid: ${error.message}${fix}`);
  }
}

/**
 * Return the nonsecret identity a run records of `connection`: where its calls go and what they send
 * beside its secret, by header name only. Never its model, a secret or a path.
 */
export function connectionRecord(connection: NamedConnection): Connection {
  const { name, id, provider, method, endpoint, organization, project, headerNames } = connection;
  return { name, id, provider, method, endpoint, organization, project, header_names: [...headerNames] };
}

/**
 * Whether `connection` is still the one `bound` records, whatever it is named and however its endpoint
 * is written now.
 */
export function isBound(connection: NamedConnection, bound: Connection): boolean {
  const now = { ...connectionRecord(connection), name: bound.name, endpoint: calledEndpoint(connection) };
  return isDeepStrictEqual(now, { ...bound, endpoint: calledEndpoint(bound) });
}

const CONNECTION_FIELDS = ["endpoint", "header_names", "id", "method", "name", "organization", "project", "provider"];
const METHODS: ReadonlySet<unknown> = new Set(["api_key", "subscription", "ad_token", "none"]);
// A saved connection's id, or an environment one's (`envConnectionId`).
const CONNECTION_ID = /^(?:c|env)_[0-9a-f]{32}$/;

/**
 * Check the form of a recorded connection, as `connectionRecord` gives one, and return it. The same
 * whatever this process's limits are, so a run log reads the same everywhere; `checkConnection` also
 * checks what its texts say.
 *
 * Throws `RangeError` if it doesn't have exactly the recorded fields, or one has another type or an
 * unknown name, id or method. Errors name the field, never its value.
 */
export function connectionForm(value: unknown): Connection {
  if (!isRecord(value) || !isDeepStrictEqual(Object.keys(value).sort(compareCodeUnits), CONNECTION_FIELDS)) {
    throw new YianRangeError("Invalid recorded connection fields");
  }
  const { name, id, provider, method, endpoint, organization, project, header_names: headerNames } = value;
  const text = (each: unknown) => typeof each === "string" && each !== "";
  const env = typeof name === "string" && name.startsWith("env:");
  const valid: Record<string, boolean> = {
    name: isRequestedName(name),
    id: typeof id === "string" && CONNECTION_ID.test(id) && id.startsWith("env_") === env,
    provider: text(provider),
    method: METHODS.has(method),
    endpoint: text(endpoint) && plainEndpoint(endpoint as string),
    organization: organization === null || text(organization),
    project: project === null || text(project),
    header_names: isList(headerNames) && headerNames.every(text),
  };
  for (const [field, ok] of Object.entries(valid)) {
    if (!ok) throw new YianRangeError(`Invalid recorded connection ${field}`);
  }
  return value as unknown as Connection;
}

/**
 * Whether `endpoint` has the shape of a URL with no user, password, query or fragment, where only a secret
 * could be: no saved or environment connection's endpoint has one. Only the shape: an earlier yian saved
 * some that no URL parser reads, such as a host out of range.
 */
function plainEndpoint(endpoint: string): boolean {
  return /^[A-Za-z][A-Za-z0-9+.-]*:\/\/[^/?#@]+(?:\/[^?#]*)?$/.test(endpoint);
}

/**
 * Check a recorded connection's form (`connectionForm`), and that its calls may go where it says: its
 * provider is supported, its endpoint can carry its secret, and each id or header name can be sent.
 * Return a copy of it.
 *
 * Throws `RangeError` as `connectionForm` does, or if one is invalid.
 */
function checkConnection(value: unknown): Connection {
  const connection = connectionForm(value);
  const { provider, method, endpoint, organization, project, header_names: headerNames } = connection;
  const check = (field: string, valid: () => unknown) => {
    try {
      if (valid() !== false) return;
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
    }
    throw new YianRangeError(`Invalid recorded connection ${field}`);
  };
  check("provider", () => isProvider(provider));
  // Plain http may name any host only where no secret goes.
  check("endpoint", () => validateEndpoint(endpoint, { plainHttp: method === "none" }));
  for (const [field, set] of Object.entries({ organization, project })) {
    if (set !== null) check(field, () => provider === "openai" && validateOrganization(set, field));
  }
  check("header_names", () => headerNames.every((each) => validateHeaderName(each, provider)));
  return structuredClone(connection);
}

/** Whether `a` and `b` record one connection: every field but its name is the same. */
export function sameConnection(a: Connection, b: Connection): boolean {
  return isDeepStrictEqual({ ...a, name: null }, { ...b, name: null });
}

/** Return `config`'s set fields as a new record. */
function setFields(config: LLMConfig): AgentConfig {
  return Object.fromEntries(Object.entries(config.dump()).filter(([, value]) => value !== null));
}

/**
 * Split a config into its validated public fields and the connection it is bound to (`_connection`),
 * `null` for none.
 *
 * `config` holds yian values (ints as `bigint`, as YAML and run records give them); host configs go
 * through `fromHost` at the host entry points (`runFlow`, the factory). `config` is not mutated.
 *
 * Throws `RangeError` if a public field or the connection is invalid, or the connection is another
 * provider's.
 */
export function splitModelConfig(config: Readonly<AgentConfig> | LLMConfig): [LLMConfig, Connection | null] {
  const { _connection: bound = null, ...raw } = config instanceof LLMConfig ? setFields(config) : config;
  const validated = new LLMConfig(raw);
  if (bound === null) return [validated, null];
  const connection = checkConnection(bound);
  if (validated.provider !== connection.provider) {
    throw new YianRangeError(otherProvider(validated.connection ?? connection.name, connection.provider, validated.provider));
  }
  return [validated, connection];
}

/** Say that the connection requested as `name` reaches the provider `reached`, not the `wanted` one. */
export function otherProvider(name: string, reached: string, wanted: string | null): string {
  return `connection '${name}' is a connection of provider ${reached}, not ${wanted}`;
}

/**
 * Validate a resolved config as the factory does, without building a model, and return the
 * validated public fields with the connection it is bound to, if any.
 *
 * `config` holds yian values (ints as `bigint`); host configs go through `fromHost` at the host
 * entry points (`runFlow`, the factory).
 *
 * Throws `RangeError` if a field is invalid, the connection rejects a set field, or the provider's
 * block does not fit the API the call actually reaches (e.g. an `openai` block with `temperature` on a
 * ChatGPT subscription connection, or any block on a model routed to the Responses API,
 * `responsesBlockError`).
 */
export function checkModelConfig(config: Readonly<AgentConfig> | LLMConfig): [LLMConfig, Connection | null] {
  const [validated, connection] = splitModelConfig(config);
  const { provider, model } = validated;
  if (provider !== null) {
    checkProviderBlock(validated, provider, connection);
    const block = validated.blockFor(provider);
    const routed = model === null ? null : responsesBlockError(provider, model, validated.api, block);
    if (routed !== null) throw new YianRangeError(routed);
  }
  return [validated, connection];
}

/**
 * Return `.<provider>` when `checkModelConfig` refused only the provider's block, else `""`.
 *
 * Its fields and connection are checked first; a config that passes those was refused for its block
 * alone. Never throws for a refused config.
 */
export function refusedBlock(config: Readonly<AgentConfig>): string {
  let validated: LLMConfig;
  try {
    [validated] = splitModelConfig(config);
  } catch (error) {
    // What `splitModelConfig` throws for a refused config; anything else is a bug to surface.
    if (error instanceof RangeError) return "";
    throw error;
  }
  return validated.provider === null ? "" : `.${validated.provider}`;
}

const LEADING_KEY_PATH = /^`[^`.]+\.([^`]+)`: ([\s\S]*)$/;

/**
 * Name a provider block's problem under `where`, giving its key path once.
 *
 * A single problem that opens with its backticked key path and a colon, such as
 * `` `openai.temperature`: ... ``, reads `<where>.openai.temperature<callsite>: ...`. Any other
 * reads `<where>.<block><callsite>: <message>`, or `<where><callsite>: <message>` when `block` is
 * empty. `where` names the layer, such as `node 'chat' llm_config`; `block` is the block refused,
 * such as `openai`; `callsite` follows the field, such as `` in 'sub'``.
 */
export function blockProblem(where: string, block: string, message: string, callsite = ""): string {
  const match = LEADING_KEY_PATH.exec(message);
  // Several problems are joined with "; "; moving the first one's path would misname the rest.
  if (block && match !== null && !match[2]!.includes("; `")) {
    return `${where}.${block}.${match[1]}${callsite}: ${match[2]}`;
  }
  return `${where}${block ? `.${block}` : ""}${callsite}: ${message}`;
}

/**
 * Check the provider's block against the schema of the API the call reaches.
 *
 * Load time checks a block against the provider's usual API; the connection can route the call to
 * a narrower one (the ChatGPT subscription endpoint), known only here. Throws `RangeError` if the
 * block has a key or value that API refuses; the message is the block schema's own and never
 * echoes values.
 */
function checkProviderBlock(validated: LLMConfig, provider: string, connection: Connection | null): void {
  const schema = blockSchema(provider, connection);
  const { issues } = checkBlock(schema, validated.blockFor(provider));
  if (issues.length > 0) throw new YianRangeError(issues.map((issue) => blockErrorText(provider, issue)).join("; "));
}

/** Return one block validation issue as text naming its key path, without the input. */
function blockErrorText(provider: string, issue: Issue): string {
  if (issue.type === "value_error") return issue.error!;
  return `\`${provider}.${issue.loc.join(".")}\`: ${issue.msg}`;
}

/**
 * Return the name an agent start that asks for `config` requests of `view`: the one `bindConnection` binds.
 * `null` when it requests none.
 *
 * @throws {RangeError} As `requestedName` does.
 */
export function startName(view: ConnectionView, config: Readonly<AgentConfig>): string | null {
  const { connection = null, provider = null } = config as Partial<Record<string, string | null>>;
  // A provider with no connection at all requests its key variable's, which then is missing.
  return requestedName(view, { connection, provider }) ?? (provider === null ? null : firstVariable(provider));
}

/**
 * Return `config`, the merged layers of an agent start, bound to the connection it requests: with the
 * requested name as `connection`, the identity it has now as `_connection`, and the provider and model
 * the connection gives where `config` sets none (`resolveRequested`); `model` is `null` when nothing gives one.
 *
 * `table` holds what the run has bound so far, by requested name. A name it lacks binds what `view`
 * gives it now. A name it holds binds that same connection, under any name it has by now, and only if
 * nothing else of it changed. Synchronous, so no other start can bind between this check and the
 * record its caller makes. A message says which agent has no model by `agent`, its static path and the
 * authored site of a synthesized one's `llm_config`.
 *
 * The caller compares `provider`, when `config` sets it, with the connection's, refuses a `null` model
 * (`missingModelMessage`), and checks the provider's block (`checkModelConfig`).
 *
 * Throws `ConnectionFault` if the connection is gone, can't be used, or is another one now;
 * `RangeError` if `config` requests none and there is no default, or the name is a key
 * (`ConnectionView.refuseKey`).
 */
export function bindConnection(
  view: ConnectionView,
  table: ReadonlyMap<string, Connection>,
  config: Readonly<AgentConfig>,
  agent: { path: string | null; label: string | null } = { path: null, label: null },
): AgentConfig {
  const { connection: named = null, provider = null, model = null } = config as Partial<Record<string, string | null>>;
  const name = startName(view, config);
  if (name === null) {
    const strayModel = view.defaultModel !== null;
    throw new YianRangeError(missingModelMessage(agent.path, null, { strayModel, label: agent.label }));
  }
  const bound = table.get(name) ?? null;
  const fault = (code: ConnectionFaultCode, currentId: string | null, message?: string) =>
    new ConnectionFault({
      code,
      connection: name,
      standsFor: bound?.name,
      provider: bound?.provider ?? provider,
      recordedId: bound?.id ?? null,
      currentId,
      message,
    });
  let connection = bound === null ? null : view.byId(bound.id);
  if (connection === null) {
    const own = bound?.name ?? name;
    // Said before what its name gives now, which may be another connection that the list does hold.
    const unlisted = view.unlisted(own, bound?.id ?? null);
    let now: NamedConnection | null = null;
    // Its variables are set, but refused.
    let refused: string | null = null;
    try {
      if (unlisted === null) now = view.byName(own);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      refused = error.message;
    }
    if (now === null) {
      if (bound === null) view.refuseKey(name);
      const absent = bound === null ? absentConnection(view, name, { provider, isDefault: named === null }) : undefined;
      throw fault("provider.connection_missing", null, refused ?? (unlisted === null ? absent : unlistedText(name, unlisted)));
    }
    if (bound !== null) throw fault("provider.connection_changed", now.id);
    connection = now;
  } else if (bound !== null && !isBound(connection, bound)) {
    throw fault("provider.connection_changed", connection.id);
  }
  return {
    ...(structuredClone(config) as AgentConfig),
    provider: provider ?? connection.provider,
    model: model ?? connection.model ?? view.defaultModel,
    connection: name,
    // As first bound, so that every record of the name holds one endpoint text.
    _connection: bound === null ? connectionRecord(connection) : { ...bound, name: connection.name },
  };
}

/**
 * Return `config`, a static agent's at run start, with the connection it requests of `view` now as its
 * `_connection`, to check it as its start will (`checkModelConfig`); as it is when it requests none, or one
 * that isn't there, which its start says.
 *
 * Throws `RangeError` if the connection is an environment one whose variables are refused.
 */
export function requestedNow(view: ConnectionView, config: Readonly<AgentConfig>): Readonly<AgentConfig> {
  const found = resolveRequested(view, config as Partial<Record<string, string | null>>)?.connection ?? null;
  return found === null ? config : { ...config, _connection: connectionRecord(found) };
}

/** Return the name of the environment connection of `provider`'s own key variable, or `null`. */
function firstVariable(provider: string): string | null {
  const [variable] = apiKeyEnvNames(provider);
  return variable === undefined ? null : `env:${variable}`;
}

/**
 * Return what to say of the environment connection `name` of a provider's key variable that isn't set;
 * `null` for any other name.
 */
function unsetVariable(name: string): string | null {
  const found = ENV_CONNECTION_VARIABLES.find(({ variable, method }) => name === `env:${variable}` && method === "api_key");
  if (found === undefined) return null;
  const { provider } = found;
  const names = apiKeyEnvNames(provider);
  if (provider === "azure") {
    return (
      `provider azure has no credential; run \`yian connection add NAME --provider azure\`, set ${names.join(" or ")}, or ` +
      `set ${AZURE_AD_TOKEN_ENV} and name it as the connection env:${AZURE_AD_TOKEN_ENV}`
    );
  }
  return (
    `API key for provider '${provider}' is not set. Please set the ${names.join(" or ")} environment variable (e.g. ` +
    `add ${names[0]}=your_key to your .env file), or run \`yian connection add NAME --provider ${provider}\`.`
  );
}

/** Say that the host's allow-list leaves out the connection requested as `name`, whose own name is `own` now. */
function unlistedText(name: string, own: string): string {
  // A login an older yian saved under a name like a key keeps it, and it never shows.
  const now = own === name || !isRequestedName(own) ? "" : `, named '${own}' now,`;
  return `connection '${name}'${now} isn't one the host allows here (its \`allowConnections\`)`;
}

/** Why a run can't have the connection an agent asks for (`ConnectionUnavailable`). */
export type ConnectionUnavailableReason = "not_allowed" | "no_such_connection" | "variable_unset" | "no_default" | "other_provider";

/**
 * A fresh run's start refuses a connection an agent asks for, which the run can't have: the host doesn't
 * allow it (`not_allowed`), there is none of that name (`no_such_connection`), its environment variable isn't
 * set (`variable_unset`), the default it asked for names none (`no_default`), or it is a connection of another
 * provider than the agent asks for (`other_provider`).
 *
 * `connection` is the name the flow asked for, `null` when it asked for a default; `provider` the provider it
 * asked for, else that of an `env:` name's variable, else `null`; `writtenProvider` the one the flow itself writes
 * for the agent, as in a `ConnectionFault`. The message is yian's. It is a refusal, not a stop: the run never
 * started, so there is nothing to resume. Throws `RangeError` if `connection` isn't `null` or a name a run can
 * request (`checkRequestedName`), so a value pasted by mistake never shows.
 */
export class ConnectionUnavailable extends YianRangeError {
  override name = "ConnectionUnavailable";
  readonly connection: string | null;
  readonly provider: string | null;
  readonly reason: ConnectionUnavailableReason;
  readonly writtenProvider: string | null;

  constructor(
    fields: {
      connection: string | null;
      provider: string | null;
      reason: ConnectionUnavailableReason;
      writtenProvider?: string | null;
    },
    message: string,
  ) {
    if (fields.connection !== null) checkRequestedName(fields.connection);
    super(message);
    this.connection = fields.connection;
    this.provider = fields.provider;
    this.reason = fields.reason;
    this.writtenProvider = fields.writtenProvider ?? null;
  }
}

/** Why the connection requested as `name` isn't in `view`, and what to say of it (`absentConnection`). */
function absence(
  view: ConnectionView,
  name: string,
  options: { provider?: string | null; isDefault?: boolean },
): [ConnectionUnavailableReason, string] {
  const { provider = null, isDefault = false } = options;
  const unlisted = view.unlisted(name, null);
  if (unlisted !== null) return ["not_allowed", unlistedText(name, unlisted)];
  const unset = unsetVariable(name);
  if (unset !== null) return ["variable_unset", unset];
  if (name.startsWith("env:")) return ["variable_unset", `there is no connection '${name}'; set ${name.slice("env:".length)}`];
  const add = (added: string) => `yian connection add ${added}${provider === null ? "" : ` --provider ${provider}`}`;
  if (isDefault) {
    const text =
      `the default connection '${name}' is missing, or this yian can't use it; choose another with \`yian connection ` +
      `default <name>\` or YIAN_DEFAULT_CONNECTION, or add one with \`${add("NAME")} --default\``;
    return ["no_default", text];
  }
  const text = `there is no connection '${name}' to use; add it with \`${add(name)}\`, or pick one \`yian connection list\` lists`;
  return ["no_such_connection", text];
}

/**
 * Say that the connection requested as `name` isn't in `view`: the host's allow-list leaves it out, or there
 * is none, or none this yian can use, and how to add it. `provider` is its provider, when known; `isDefault`
 * says a default names it.
 */
export function absentConnection(
  view: ConnectionView,
  name: string,
  options: { provider?: string | null; isDefault?: boolean } = {},
): string {
  return absence(view, name, options)[1];
}

/**
 * Return the refusal of a fresh run's start for the connection requested as `name`, which isn't in `view`, its
 * message `absentConnection`'s, after `subject` and a colon when given.
 */
export function connectionUnavailable(
  view: ConnectionView,
  name: string,
  options: { provider?: string | null; isDefault?: boolean; subject?: string | null; writtenProvider?: string | null } = {},
): ConnectionUnavailable {
  const { provider = null, isDefault = false, subject = null, writtenProvider = null } = options;
  const [reason, text] = absence(view, name, { provider, isDefault });
  const variable = ENV_CONNECTION_VARIABLES.find(({ variable }) => name === `env:${variable}`);
  const fields = { connection: isDefault ? null : name, provider: provider ?? variable?.provider ?? null, reason, writtenProvider };
  return new ConnectionUnavailable(fields, subject === null ? text : `${subject}: ${text}`);
}

/**
 * Return the refusal of a fresh run's start for the connection requested as `name`, of provider `reached`, by an agent
 * that asks for `provider`, its message `otherProvider`'s after `subject` and a colon.
 */
export function connectionOfAnother(
  name: string,
  reached: string,
  { provider, subject, writtenProvider }: { provider: string; subject: string; writtenProvider: string | null },
): ConnectionUnavailable {
  const fields = { connection: name, provider, reason: "other_provider", writtenProvider } as const;
  return new ConnectionUnavailable(fields, `${subject}: ${otherProvider(name, reached, provider)}`);
}

/**
 * Return `config` bound as a call outside any run uses it: the connection it is bound to already, or
 * the one it requests of `store` (default the store `env` names; `false` is none) and `env` now
 * (`bindConnection`), among those `allow` lists, if given. `config` holds yian values (ints as
 * `bigint`); host configs go through `fromHost` at the host entry points.
 *
 * Throws as `splitModelConfig` and `bindConnection` do, `RangeError` if nothing gives a model or the connection
 * is another provider's than `config`'s, and `AuthError` if the store can't be read.
 */
export function resolveModelConfig(
  config: Readonly<AgentConfig> | LLMConfig,
  options: { env?: Env; store?: ConnectionStore | false; allow?: readonly string[] | null } = {},
): AgentConfig {
  const { env = processEnv, allow = null } = options;
  const [validated, bound] = splitModelConfig(config);
  const raw = setFields(validated);
  if (bound !== null) {
    if (validated.model === null) throw new YianRangeError(missingModelMessage(null, bound.provider));
    return { ...raw, _connection: bound };
  }
  const view = defaultsView(options.store ?? new ConnectionStore(null, { env }), env, allow)!;
  const resolved = bindConnection(view, new Map(), raw);
  if (resolved["model"] === null) throw new YianRangeError(missingModelMessage(null, resolved["provider"]));
  // Refuses another provider's connection.
  splitModelConfig(resolved);
  return resolved;
}

/**
 * Return `config` to say what its model is, not to call it: as it is when a run recorded it, whose
 * `_connection` is `null` where the host's own models bind none, else as `resolveModelConfig` gives it,
 * but that one which sets its provider and model needs no connection (`requestedNow`).
 */
export function describedModelConfig(
  config: Readonly<AgentConfig> | LLMConfig,
  options: { env: Env; store?: ConnectionStore | false; allow?: readonly string[] | null },
): Readonly<AgentConfig> {
  const values = config instanceof LLMConfig ? setFields(config) : config;
  if (values["_connection"] !== undefined) return values;
  const { env, store = new ConnectionStore(null, { env }), allow = null } = options;
  if ((values["provider"] ?? null) === null || (values["model"] ?? null) === null) {
    return resolveModelConfig(values, { env, store, allow });
  }
  return requestedNow(defaultsView(store, env, allow)!, values);
}

/** What a call on a connection sends, and where: read together, so one's key never goes to another's endpoint. */
export interface ConnectionAccess {
  /** Its key or tokens, an Azure AD token as a key; `null` when it sends none. */
  readonly credentials: Credentials | null;
  readonly endpoint: string;
  /** The user name and password written in `OLLAMA_BASE_URL`, sent as Basic auth. */
  readonly basic?: readonly [user: string, password: string];
  /** A saved Azure connection's API version; else Azure's calls read `OPENAI_API_VERSION`. */
  readonly apiVersion?: string | null;
}

/**
 * Resolve what a call on the bound `connection` sends, and where, while enforcing its identity.
 *
 * A saved connection is the one with its id in `store` (default the store `env` names; `false` has
 * none), whose secret, header values and endpoint come from one read. `refresh` renews an expiring
 * OpenAI subscription and defaults to `OpenAIAuth`'s; other providers get none. An environment one is
 * read from its variables. Everything the identity records but its name must still be so, so one
 * removed, replaced or edited since fails instead of sending anything, while a rotated saved key is
 * used. `name` is the name the run requests it by, which a fault says (default its own), and `lost` the
 * message of one gone or changed, for a caller that bound it just now and can't rebind it; `signal` and
 * `scheduler` go to the store, and `scheduler` to the default refresh. A stop ends a wait for another
 * caller's refresh at once, but one this call has sent is finished and saved.
 *
 * Rejects with `ConnectionFault` if the connection is gone or changed; with `StorageError` if the
 * store can't be read; with another `AuthError` if a subscription can't be refreshed.
 */
export async function connectionCredentials(
  connection: Connection,
  options: {
    name?: string;
    lost?: string;
    env?: Env;
    store?: ConnectionStore | false;
    refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials>;
    signal?: AbortSignal;
    scheduler?: Scheduler;
  } = {},
): Promise<ConnectionAccess> {
  const { name = connection.name, lost, env = processEnv, refresh, signal, scheduler } = options;
  const { id, provider } = connection;
  const fault = (code: ConnectionFaultCode, currentId: string | null = null, message = lost) =>
    new ConnectionFault({ code, connection: name, standsFor: connection.name, provider, recordedId: id, currentId, message });
  if (connection.name.startsWith("env:")) {
    const { connections, refused } = envConnections(env);
    const current = connections.get(connection.name);
    if (current === undefined) throw fault("provider.connection_missing", null, refused.get(connection.name));
    if (!isBound(current, connection)) throw fault("provider.connection_changed", current.id);
    try {
      return { endpoint: current.endpoint, ...environmentSecret(current, env) };
    } catch (error) {
      if (!(error instanceof AuthError)) throw error;
      throw fault("provider.connection_missing", null, `The environment connection ${current.name} can't be used: ${error.message}`);
    }
  }
  const store = options.store ?? new ConnectionStore(null, { env });
  if (store === false) throw fault("provider.connection_missing");
  let stored: StoredConnection;
  try {
    stored = await store.credentials(id, {
      name: connection.name,
      // Without `signal`: a request cut short may have replaced the saved token with one never seen.
      refresh:
        provider === "openai" ? (refresh ?? ((current) => new OpenAIAuth({ scheduler }).refresh(current))) : undefined,
      signal,
      scheduler,
    });
  } catch (error) {
    if (error instanceof ConnectionFault) throw fault(error.code, error.currentId);
    // A storage error names the file and its fix; logging in again would read the same file.
    if (error instanceof AuthError && !(error instanceof StorageError)) {
      // Only a subscription's refresh fails so.
      const current = store.getById(id)?.name;
      if (current === undefined) throw fault("provider.connection_missing");
      throw new AuthError(
        `${error.message}. Run \`yian connection add ${current} --provider ${provider} --method subscription\` to sign in again`,
        { cause: error, status: error.status ?? undefined },
      );
    }
    throw error;
  }
  if (!isBound(stored.connection, connection)) throw fault("provider.connection_changed", id);
  const { endpoint, apiVersion } = stored.connection;
  return { credentials: stored.credentials, endpoint, apiVersion };
}

/**
 * Return the secret a call on the environment connection `connection` sends: its key or token, or the
 * user name and password in Ollama's URL. Throws `AuthError` for a key no request can carry.
 */
function environmentSecret({ name, provider, method }: EnvConnection, env: Env): Pick<ConnectionAccess, "credentials" | "basic"> {
  const value = env(name.slice("env:".length));
  if (method !== "none") return { credentials: new ApiKeyCredentials(value) };
  const basic = provider === "ollama" && value ? splitOllamaBaseUrl(value)[1] : null;
  return { credentials: null, ...(basic !== null && { basic }) };
}

/**
 * Why the environment connection of `variable` is refused, its variables set but unusable for `error`'s
 * reason. When only its optional key is in the way, as beside plain http, it names the connection
 * without one.
 */
function refusal(
  { variable, provider }: EnvConnectionVariable,
  env: Env,
  store: ConnectionStore | false,
  error: Error,
): string {
  const refused = `The environment connection env:${variable} can't be used: ${error.message}`;
  if (!OPTIONAL_API_KEY_PROVIDERS.has(provider)) return refused;
  try {
    keylessEndpoint(provider, env, store);
  } catch {
    return refused;
  }
  return `${refused}. If the server takes no key, unset ${variable} and use the connection env:${PROVIDER_BASE_URL_ENV[provider]}`;
}

/**
 * Return every credential the model call built from `config` may send: the distinct plain
 * credentials in first-seen order, possibly none.
 *
 * `config` is an `LLMConfig` or a record of yian values; `null` and `undefined` resolve like `{}`. It is
 * bound first, as the factory does (`resolveModelConfig`), unless it is already. A saved
 * connection's secrets are read from the saved connections of `connections` (`connectionStore`) as
 * stored now, without refresh: its key and header values, or its subscription tokens and account id,
 * expired ones too. An environment one's are its variable's: the key or token, or for Ollama the Basic
 * auth password and token of a URL with a user name (`splitOllamaBaseUrl`). For a config that can't be
 * bound, such as one with a provider in another case, all of its provider's are listed: each of its
 * variables' and its default saved connection's. Each step is guarded, so a failing one still leaves
 * the others' credentials. Every header value is listed however short, so a value such as `prod` is
 * scrubbed wherever it appears.
 *
 * Throws `RangeError` only for a config that sets a credential field, such as `api_key`
 * (`credentialFieldError`): no call takes it, so leaving its value off the list would let it show.
 * Throws `TypeError` for `connections` that `connectionStore` refuses.
 */
export function callCredentials(
  config: unknown,
  options: { env?: Env; connections?: Connections } = {},
): readonly string[] {
  const refused = credentialFieldError(config);
  if (refused !== null) throw new YianRangeError(refused[1]);
  const { env = processEnv } = options;
  return listedCredentials(config, env, connectionStore(options, env));
}

/**
 * Return what `callCredentials` lists for `config`, whatever it holds. Never throws.
 *
 * What was sent for a config that can't be bound isn't known, so all of its provider's credentials
 * are listed, whatever the provider's case, and those of the default connection when it names none.
 */
function listedCredentials(config: unknown, env: Env, store: ConnectionStore | false | undefined): readonly string[] {
  const found: string[] = [];
  const list = (secrets: () => readonly string[]) => {
    try {
      found.push(...secrets());
    } catch {}
  };
  const saved = (id: string) => (store === false ? [] : (store ?? new ConnectionStore(null, { env })).secrets(id));
  const secretsOf = ({ name, id }: Connection) =>
    name.startsWith("env:") ? variableSecrets(name.slice("env:".length), env) : saved(id);
  const bind = (from: unknown) => resolveModelConfig(from as AgentConfig | LLMConfig, { env, store })["_connection"] as Connection;
  const value = config ?? {};
  try {
    if (credentialFieldError(value) === null) return [...new Set(secretsOf(bind(value)))];
  } catch {}
  let provider: unknown = null;
  try {
    provider = (value as AgentConfig)["provider"] ?? null;
  } catch {}
  if (typeof provider !== "string") {
    if (provider === null) list(() => secretsOf(bind({})));
    return [...new Set(found)];
  }
  const name = provider.toLowerCase();
  for (const each of ENV_CONNECTION_VARIABLES) {
    if (each.provider === name) list(() => variableSecrets(each.variable, env));
  }
  // Last, since a store that can't be read throws. The model is any: only the connection counts.
  list(() => secretsOf(bind({ provider: name, model: "m" })));
  return [...new Set(found)];
}

/** Return the secrets in `variable`, of `ENV_CONNECTION_VARIABLES`, as a call sends them; none when unset. */
function variableSecrets(variable: string, env: Env): readonly string[] {
  const value = env(variable);
  if (!value) return [];
  if (ENV_CONNECTION_VARIABLES.some((each) => each.variable === variable && each.method !== "none")) return [value];
  // Only Ollama's URL carries any.
  const credentials = variable === PROVIDER_BASE_URL_ENV["ollama"] ? splitOllamaBaseUrl(value)[1] : null;
  return credentials === null ? [] : new BasicAuth(...credentials).credentials();
}

/**
 * Redact every credential `callCredentials` lists for `config`, and each of `sent`, from
 * `error` as `scrubError` does, and return `error` (a string error comes back redacted). Never
 * throws: it runs where a caller handles `error`, which a refusal would replace. So a config with a
 * credential field has that field's value redacted too.
 *
 * `sent` is what the route's auth reported sending, which may no longer be what is stored: a key
 * rotated during the call is another one there. `env` and `connections` are read only as
 * `callCredentials` reads them; `connections` it would refuse count as `false`.
 */
export function scrubCallCredentials<T>(
  error: T,
  config: unknown,
  options: { env?: Env; connections?: Connections; sent?: Iterable<string> } = {},
): T {
  try {
    const { env = processEnv } = options;
    let store: ConnectionStore | false | undefined = false;
    try {
      store = connectionStore(options, env);
    } catch {}
    const keys = [...listedCredentials(config, env, store), ...credentialFieldValues(config)];
    // A throwing `sent` must not drop the config's credentials from the scrub.
    try {
      keys.push(...(options.sent ?? []));
    } catch {}
    return scrubError(error, (text) => redactKeys(text, keys));
  } catch {
    // Scrubbing is best effort; the provider error must survive it.
    return error;
  }
}

// Named connections: the environment's, and a view of them with a store's, which a run resolves
// a requested connection name against.

/**
 * A read-only connection the environment gives, named `env:<VAR>`: a set provider key variable,
 * Azure's AD token, or a keyless local server's URL variable (`ENV_CONNECTION_VARIABLES`).
 *
 * `id` is `env_` and 32 hex digits (`envConnectionId`). `endpoint` is where its calls go: the
 * provider's base-URL variable (`PROVIDER_BASE_URL_ENV`) when set, else its built-in endpoint,
 * never with credentials. It has no organization, project, headers, API version or default model.
 * Its secret stays in the environment, and Azure's calls read `OPENAI_API_VERSION`.
 */
export interface EnvConnection {
  readonly name: string;
  readonly id: string;
  readonly provider: string;
  readonly method: "api_key" | "ad_token" | "none";
  readonly endpoint: string;
  readonly organization: null;
  readonly project: null;
  readonly apiVersion: null;
  readonly headerNames: readonly string[];
  readonly model: null;
}

/** A connection a run can bind: a saved one, or the environment's. */
export type NamedConnection = SavedConnection | EnvConnection;

/** The environment's connections, read once. */
export interface EnvConnections {
  /** The usable ones by name, in `ENV_CONNECTION_VARIABLES` order. */
  readonly connections: ReadonlyMap<string, EnvConnection>;
  /** Why each one whose variables are set but can't be used is refused, by name: it names variables, never values. */
  readonly refused: ReadonlyMap<string, string>;
}

/**
 * Return the id of the environment connection read from `variable`: `env_` and the first 32 hex
 * digits of the sha256 of the variable, the endpoint and the secret (a keyless one's URL as
 * written, credentials included), so it changes when any of them does.
 */
export function envConnectionId(variable: string, endpoint: string, secret: string): string {
  const text = `yian env connection\0${variable}\0${endpoint}\0${secret}`;
  return `env_${createHash("sha256").update(text, "utf8").digest("hex").slice(0, 32)}`;
}

/**
 * Return the endpoint the environment connections of `provider` read with a secret go to: its
 * base-URL variable when set, else its built-in endpoint. Throws `RangeError` naming the variable,
 * never its value, if the URL can't carry a secret (`validateEndpoint`; Azure's also
 * `validateBaseUrl`) or holds a key (`withoutKey`), or Azure's is unset.
 */
export function keyedEndpoint(provider: string, env: Env, store: ConnectionStore | false = false): string {
  const variable = PROVIDER_BASE_URL_ENV[provider];
  const value = variable === undefined ? null : env(variable) || null;
  if (value === null) {
    const builtIn = defaultEndpoint(provider, "api_key");
    if (builtIn !== null) return builtIn;
    throw new YianRangeError(
      `set ${variable} to the Azure OpenAI resource endpoint (https://<resource>.openai.azure.com/)`,
    );
  }
  const checked = checkedUrl(variable!, () => (provider === "azure" ? validateBaseUrl(value) : validateEndpoint(value)));
  return withoutKey(variable!, checked, env, store);
}

/**
 * Return `endpoint`, read from `variable`. Throws `RangeError` if it holds a key that a key variable of `env`
 * sets or `store` saves (`urlHoldsKey`), as a gateway's path may: run logs record endpoints.
 */
function withoutKey(variable: string, endpoint: string, env: Env, store: ConnectionStore | false): string {
  if (!urlHoldsKey(endpoint, envKeys(env)) && (store === false || !store.endpointShowsKey(endpoint))) return endpoint;
  throw new YianRangeError(`${variable} holds an API key, which run logs would show; leave the key out of it`);
}

/** Return what `check` returns; a `RangeError` it throws is rethrown as `variable`'s. */
export function checkedUrl(variable: string, check: () => string): string {
  try {
    return check();
  } catch (error) {
    if (error instanceof RangeError) throw new YianRangeError(error.message.replace(/^base_url\b/, variable));
    throw error;
  }
}

// A URL whose authority holds a user name or password, with or without its scheme.
const USERINFO = /^(?:[A-Za-z][A-Za-z0-9+.-]*:\/\/)?[^/?#]*@/;

/** Whether `url`, a lowercase `scheme://host...`, uses https or goes to a loopback host. */
function secureOrLoopback(url: string): boolean {
  const [, scheme, host = ""] = /^([a-z]+):\/\/(\[[^\]]*\]|[^:/]*)/.exec(url) ?? [];
  return scheme === "https" || LOOPBACK_HOSTS.includes(host.replace(/^\[(.*)\]$/, "$1"));
}

/**
 * Return the keyless environment connection of `provider`, read from its URL variable, set or not,
 * as `[endpoint, url]`: `url` as written, credentials included, else the built-in one. Ollama's
 * URL is read as `splitOllamaBaseUrl` reads it, and its credentials leave the endpoint; with a
 * user name or password, it must use https or go to loopback. Throws `RangeError` naming the
 * variable, never its value, if the URL is invalid or holds a key (`withoutKey`).
 */
export function keylessEndpoint(
  provider: string,
  env: Env,
  store: ConnectionStore | false = false,
): [endpoint: string, url: string] {
  const variable = PROVIDER_BASE_URL_ENV[provider]!;
  const value = env(variable) || null;
  const checked = (endpoint: string) =>
    withoutKey(variable, checkedUrl(variable, () => validateEndpoint(endpoint, { plainHttp: true })), env, store);
  if (provider === "ollama") {
    if (value === null) return [OLLAMA_ENDPOINT, OLLAMA_ENDPOINT];
    const [endpoint] = splitOllamaBaseUrl(value);
    // Credentials go only where a key may: over https, or plain http to loopback.
    if (USERINFO.test(value) && !secureOrLoopback(endpoint)) {
      throw new YianRangeError(
        `${variable} with a user name or password must use https; http is allowed only for localhost, ` +
          "127.0.0.1, and ::1",
      );
    }
    return [checked(endpoint), value];
  }
  if (value === null) return [defaultEndpoint(provider, "none")!, defaultEndpoint(provider, "none")!];
  // No secret goes there, so plain http may name any host; credentials never show.
  return [checked(value), value];
}

/**
 * Read the environment's connections from `env`: `env:<VAR>` for each set provider key variable
 * and Azure AD token, at its provider's endpoint, and the keyless Ollama and vLLM servers, whose
 * connections exist with their URL variable unset (vLLM's only while `VLLM_API_KEY` is unset).
 * Only the variables of `ENV_CONNECTION_VARIABLES` count, and an empty value is unset.
 *
 * A connection whose variables are set but can't be used is refused, not dropped: a key or token
 * beside a URL that isn't `https` (or `http` to loopback), or carries credentials, a query, a
 * fragment or a key, one that `store` saves too; Azure's without `AZURE_OPENAI_ENDPOINT`; an invalid keyless
 * URL, or an Ollama URL with a user name or password over plain `http` to another host.
 *
 * @throws {Error} `ENV_CONNECTION_VARIABLES` holds a variable twice, which no environment can fix.
 */
export function envConnections(env: Env = processEnv, store: ConnectionStore | false = false): EnvConnections {
  const connections = new Map<string, EnvConnection>();
  const refused = new Map<string, string>();
  // Providers with a key set, whose keyless server connection then goes.
  const keyed = new Set<string>();
  const seen = new Set<string>();
  for (const each of ENV_CONNECTION_VARIABLES) {
    const { variable, provider, method } = each;
    const name = `env:${variable}`;
    // Refused rather than one read overwriting another.
    if (seen.has(name)) throw new Error(`Two environment connections are read from ${variable}`);
    seen.add(name);
    const secret = method === "none" ? null : env(variable) || null;
    if (method === "none" ? keyed.has(provider) : secret === null) continue;
    if (method === "api_key") keyed.add(provider);
    try {
      const [endpoint, hashed] =
        secret === null ? keylessEndpoint(provider, env, store) : [keyedEndpoint(provider, env, store), secret];
      const id = envConnectionId(variable, endpoint, hashed);
      const fields = { organization: null, project: null, apiVersion: null, headerNames: Object.freeze([]), model: null };
      connections.set(name, Object.freeze({ name, id, provider, method, endpoint, ...fields }));
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      refused.set(name, refusal(each, env, store, error));
    }
  }
  return { connections, refused };
}

/**
 * The connections a run can bind now, read once: a store's and the environment's, as the host's
 * allow-list leaves them. Every method is synchronous, so a caller can check and record a binding
 * with no wait between.
 */
export interface ConnectionView {
  /**
   * The connection `name` names, saved or `env:`; `null` when there is none, the allow-list leaves
   * it out, or this yian can't run it (`isUsableConnection`). Throws `RangeError` with the reason for
   * an allowed `env:` connection whose variables are refused.
   */
  byName(name: string): NamedConnection | null;
  /** The connection with `id`, under its current name, which the allow-list must hold; `null` otherwise. */
  byId(id: string): NamedConnection | null;
  /**
   * The name the allow-list leaves out, when that is why a run can't use the connection it asks for by `name`:
   * the current one of the connection with `id`, which the run bound, if it is still there, else `name`. `null`
   * when the list isn't why.
   */
  unlisted(name: string, id: string | null): string | null;
  /**
   * The name a call of `provider` requests when it names no connection: the store's default of
   * that provider, else its first set key variable's `env:` connection (`apiKeyEnvNames` order),
   * else its keyless local server's; `null` if none. The name may resolve to nothing in `byName`.
   */
  providerDefault(provider: string): string | null;
  /**
   * The name a call requests when it names neither a connection nor a provider:
   * `YIAN_DEFAULT_CONNECTION`, else the store's default; `null` if neither. Throws `RangeError`,
   * never echoing the value, if `YIAN_DEFAULT_CONNECTION` isn't a name a run can request, or is a key
   * (`refuseKey`).
   */
  overallDefault(): string | null;
  /**
   * Throw `checkConnectionName`'s refusal, a `RangeError`, if no connection here has `name` and it is or
   * holds a secret (`holdsKey`): a key the environment's key variables set, or a key or a header value the
   * store saves now. Call it before saying that `name` isn't there, or recording it.
   */
  refuseKey(name: string): void;
  /** `YIAN_DEFAULT_MODEL`: the model of a call whose layers and connection set none; `null` if unset. */
  readonly defaultModel: string | null;
}

/**
 * Return the view of `store`'s connections (none with `false`) and `env`'s environment
 * connections, as of now.
 *
 * A saved connection this yian can't run (`isUsableConnection`) is left out, as if absent, while
 * the defaults naming it stay: a call that requests it, by name or by a default, resolves to no
 * connection rather than to another. With `allow`, only the connections whose current names it
 * lists are there; `null` or absent allows all. Throws what `allowedConnections` does for another
 * `allow`, and the store's errors (`AuthError`) if it can't be read.
 */
export function connectionView(
  store: ConnectionStore | false,
  env: Env = processEnv,
  options: { allow?: readonly string[] | null } = {},
): ConnectionView {
  const allow = allowedConnections(options.allow ?? null);
  const allowed = allow === null ? null : new Set(allow);
  const state = store === false ? null : store.read();
  const environment = envConnections(env, store);
  const byName = new Map<string, NamedConnection>();
  for (const connection of state?.connections ?? []) {
    if (isUsableConnection(connection)) byName.set(connection.name, connection);
  }
  for (const [name, connection] of environment.connections) byName.set(name, connection);
  const byId = new Map(Array.from(byName.values(), (connection) => [connection.id, connection]));
  // Read through a map: the store's provider defaults are a record any provider name may index.
  const providerDefaults = new Map(Object.entries(state?.providerDefaults ?? {}));
  const envDefault = env("YIAN_DEFAULT_CONNECTION") || null;
  const visible = (connection: NamedConnection | undefined) =>
    connection === undefined || (allowed !== null && !allowed.has(connection.name)) ? null : connection;
  const refuseKey = (name: string) => {
    if (byName.has(name) || name.startsWith("env:")) return;
    if (holdsKey(name, envKeys(env)) || (store !== false && store.showsKey(name))) throw keyNameError();
  };
  return Object.freeze({
    refuseKey,
    byName(name: string): NamedConnection | null {
      const refusal = environment.refused.get(name);
      if (refusal !== undefined && (allowed === null || allowed.has(name))) throw new YianRangeError(refusal);
      return visible(byName.get(name));
    },
    byId(id: string): NamedConnection | null {
      return visible(byId.get(id));
    },
    unlisted(name: string, id: string | null): string | null {
      const now = (id === null ? undefined : byId.get(id)?.name) ?? name;
      return allowed === null || allowed.has(now) ? null : now;
    },
    providerDefault(provider: string): string | null {
      const saved = providerDefaults.get(provider);
      if (saved !== undefined) return saved;
      for (const { variable, provider: owner, method } of ENV_CONNECTION_VARIABLES) {
        const name = `env:${variable}`;
        // An AD token is never a default: a call names it.
        if (owner !== provider || method === "ad_token") continue;
        if (environment.connections.has(name) || environment.refused.has(name)) return name;
      }
      return null;
    },
    overallDefault(): string | null {
      if (envDefault === null) return state?.default ?? null;
      try {
        refuseKey(checkRequestedName(envDefault));
        return envDefault;
      } catch (error) {
        if (error instanceof RangeError) throw new YianRangeError(`Invalid YIAN_DEFAULT_CONNECTION: ${error.message}`);
        throw error;
      }
    },
    defaultModel: env("YIAN_DEFAULT_MODEL") || null,
  });
}

/**
 * Return the view a run's start, or a call outside a run, takes its defaults from: `connectionView`'s of
 * `store`, `env` and `allow`, or `null` for a model access with no `connections` (`undefined`), which binds none.
 *
 * Throws as `connectionView` does, and `RangeError` for the removed `YIAN_DEFAULT_PROVIDER`, rather than
 * run on another default than it says.
 */
export function defaultsView(
  store: ConnectionStore | false | undefined,
  env: Env,
  allow: readonly string[] | null = null,
): ConnectionView | null {
  if (store === undefined) return null;
  if (env("YIAN_DEFAULT_PROVIDER")) {
    throw new YianRangeError("YIAN_DEFAULT_PROVIDER was removed: set YIAN_DEFAULT_CONNECTION to a connection name");
  }
  return connectionView(store, env, { allow });
}

/** What an agent start requests, resolved against a view. */
export interface RequestedConnection {
  /** The requested name, which a run's connection table is keyed by. */
  readonly name: string;
  /** The connection the name gives in the view now; `null` when it gives none. */
  readonly connection: NamedConnection | null;
  /** The connection's provider, else the layers'; a caller checks a layer's `provider` against the connection's. */
  readonly provider: string | null;
  /** The layers' model, else the connection's default, else `YIAN_DEFAULT_MODEL`; `null` if none. */
  readonly model: string | null;
}

/**
 * Return the name a start whose layers set `layers` requests: its `connection` when set; else, with a
 * `provider`, that provider's default in `view` (`providerDefault`); else the overall default
 * (`overallDefault`). `null` when none applies.
 *
 * @throws {RangeError} `layers.connection` or the default isn't a name a run can request (never echoed), or
 *   `YIAN_DEFAULT_CONNECTION` is invalid.
 */
function requestedName(view: ConnectionView, layers: { connection?: string | null; provider?: string | null }): string | null {
  const { connection = null, provider = null } = layers;
  if (connection !== null) return checkRequestedName(connection);
  const name = provider === null ? view.overallDefault() : view.providerDefault(provider);
  if (name === null || isRequestedName(name)) return name;
  throw new YianRangeError(renameText("The default connection"));
}

/**
 * Resolve the connection a start whose layers set `layers` requests (`requestedName`), in `view`.
 * Return `null` when it requests none. Synchronous, as the view is.
 *
 * @throws {RangeError} As `requestedName` does, or the name gives a refused `env:` connection or is a key
 *   (`ConnectionView.refuseKey`).
 */
export function resolveRequested(
  view: ConnectionView,
  layers: { connection?: string | null; provider?: string | null; model?: string | null },
): RequestedConnection | null {
  const name = requestedName(view, layers);
  if (name === null) return null;
  const connection = view.byName(name);
  if (connection === null) view.refuseKey(name);
  return Object.freeze({
    name,
    connection,
    provider: connection?.provider ?? layers.provider ?? null,
    model: layers.model ?? connection?.model ?? view.defaultModel,
  });
}
