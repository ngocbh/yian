/**
 * Record nonsecret connection identities and the selection they come from.
 *
 * There is no built-in provider or model: defaults come only from the environment and the saved
 * logins, read once into a `ConnectionSnapshot`. Auth storage owns credentials and refresh. Binding
 * records on every keyed agent which connection it uses (the saved login or the provider's key
 * environment variable; OpenAI also a subscription, or a missing key), and
 * `recordSelection` records the selection an agent whose config resolves only when it runs binds
 * from. `connectionCredentials` resolves the credentials a model call sends and the endpoint they
 * belong to, `callCredentials` lists them, and `scrubCallCredentials` scrubs them from the call's errors. Recorded metadata is
 * internal, never a YAML option, and never contains a token, API key or header value; its keys
 * are snake_case because it goes into run logs, which spell keys that way.
 *
 * Named connections: `envConnections` reads the environment's `env:` connections,
 * `connectionView` joins them with a `ConnectionStore`'s as of now, and `resolveRequested`
 * resolves the connection name and model an agent start requests against a view.
 *
 * The `YIAN_*` limits, such as `YIAN_MAX_BASE_URL_CHARS`, come through `defaults.ts`'s `current()`;
 * everything else is read only through the `env` parameter (default `processEnv`), one variable
 * at a time: `YIAN_DEFAULT_PROVIDER`, `YIAN_DEFAULT_MODEL`, `OPENAI_BASE_URL` and `OPENAI_API_KEY`
 * for the snapshot; `YIAN_DEFAULT_EMBEDDING` for `defaultEmbedding`; for `callCredentials`, each
 * provider's key variables (`apiKeyEnvNames`, so `GEMINI_API_KEY` after Google's),
 * `AZURE_OPENAI_AD_TOKEN` for Azure and `OLLAMA_BASE_URL` for Ollama; through `ConnectionStore`,
 * `YIAN_AUTH_FILE`, `XDG_CONFIG_HOME` and `HOME` for the store path; for the environment's
 * connections, named or sent by a call, the variables of `ENV_CONNECTION_VARIABLES` and
 * `PROVIDER_BASE_URL_ENV`; and `YIAN_DEFAULT_CONNECTION`. An empty value counts as unset.
 */

import { createHash } from "node:crypto";
import { isAbsolute } from "node:path";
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
  ENV_CONNECTION_VARIABLES,
  type EnvConnectionVariable,
  OPTIONAL_API_KEY_PROVIDERS,
  PROVIDER_BASE_URL_ENV,
} from "./api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  checkRequestedName,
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
  validateBaseUrl,
  validateEndpoint,
} from "./config.ts";
import { validateHeaderName, validateOrganization } from "./connection_settings.ts";
import {
  defaultEndpoint,
  OLLAMA_ENDPOINT,
  OPENAI_API_ENDPOINT,
  OPENAI_COMPATIBLE,
  SUBSCRIPTION_ENDPOINT,
} from "./endpoints.ts";
import { blockSchema, checkBlock, type Issue } from "./provider_blocks.ts";
import { redactKeys } from "./redact.ts";

const FIELDS: ReadonlySet<string> = new Set(["method", "source", "credential_id", "endpoint", "store_path"]);
// Optional fields of a saved API-key login's connection: the connection settings saved with it,
// header names only. Records made before them carry none.
const SETTINGS_FIELDS: ReadonlySet<string> = new Set(["organization", "project", "header_names"]);
// Providers whose agents authenticate with a key and so carry a connection.
const KEYED: ReadonlySet<string> = new Set(SUPPORTED_LLM_PROVIDERS.filter((name) => name !== "ollama"));
const ENVIRONMENT_CONNECTION: Connection = {
  method: "api_key",
  source: "environment",
  credential_id: null,
  endpoint: null,
  store_path: null,
};
// Token variables listed whenever set, though only a call given no key sends them.
const ALWAYS_SENT_ENV: ReadonlyMap<string, readonly string[]> = new Map([["azure", ["AZURE_OPENAI_AD_TOKEN"]]]);
const SELECTION_FIELDS: ReadonlySet<string> = new Set([
  "defaults",
  "provider_models",
  "connections",
  "api_endpoint",
  "stray_model",
  "host",
]);
// What a run recorded on each agent whose key its host passed, when hosts still passed keys: the
// marker, the header names, and the key's endpoint, settings and connection.
const HOST_KEY_MARKER = "_host_key";
const HOST_KEY_FIELDS: ReadonlySet<string> = new Set([
  HOST_KEY_MARKER,
  "_header_names",
  "base_url",
  "organization",
  "project",
  "_connection",
]);

/**
 * The nonsecret identity of the connection an agent uses, as recorded on its config under
 * `_connection`.
 *
 * `organization`, `project` (OpenAI only) and the sorted `header_names` are the settings saved
 * with an API-key login, never a header value; older records carry none.
 */
export interface Connection {
  /** `none` is a saved connection without a credential, such as a local server's. */
  method: "api_key" | "subscription" | "none";
  source: "store" | "environment" | "missing" | "legacy_environment";
  credential_id: string | null;
  endpoint: string | null;
  store_path: string | null;
  organization?: string;
  project?: string;
  header_names?: string[];
}

/** One agent's `llm_config` as a mutable record of yian values. */
export type AgentConfig = Record<string, unknown>;

/** A selection's default provider and its model, either of which may be absent. */
export type Defaults = { provider?: string; model?: string };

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
 * Say which agent has no model and the three ways to set one.
 *
 * `path` is the agent's static path, or `null` outside a flow; `provider` the selected provider,
 * if one is set. `strayModel` says `YIAN_DEFAULT_MODEL` is set without a default provider,
 * `defaultError` why the default connection can't give the provider, and `label`, the authored site
 * of a synthesized agent's `llm_config`, is named instead of the path.
 */
export function missingModelMessage(
  path: string | null,
  provider: unknown,
  options: { strayModel?: boolean; defaultError?: string | null; label?: string | null } = {},
): string {
  const { strayModel = false, defaultError = null, label = null } = options;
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
    // A default was chosen, so its fix is the one to show.
    if (defaultError !== null) return agent ? `${subject}; ${defaultError}` : defaultError;
  } else {
    const quoted = typeof provider === "string" ? reprText(provider) : valueRepr(provider);
    subject = agent ? `${agent} has no model for provider ${quoted}` : `No model is set for provider ${quoted}`;
  }
  const login = isProvider(provider) ? provider : "<provider>";
  let message = `${subject}; set llm_config.provider/model, pass --provider/--model, or run \`yian connection add ${login}\``;
  if (strayModel) {
    message +=
      "; YIAN_DEFAULT_MODEL is set but names no provider; set YIAN_DEFAULT_PROVIDER or run `yian connection add <provider>`";
  }
  return message;
}

/**
 * One detached host selection shared across every static agent in a run. Instances are frozen and
 * hold copies of the values they are given.
 *
 * `defaults` holds the selected default provider and its model, either of which may be absent.
 * `connections` holds one connection per provider: its default saved one, else its key environment
 * variable (for OpenAI, the environment key or a missing one), else none (Ollama). A saved Azure
 * connection carries its resource endpoint. `strayModel` records a `YIAN_DEFAULT_MODEL` that names
 * no provider, and `defaultError` why the default connection can't be used, so an agent that needs a
 * default can say why there is none. A run's log doesn't hold `defaultError`.
 */
export class ConnectionSnapshot {
  readonly defaults: Readonly<Defaults>;
  readonly providerModels: Readonly<Record<string, string>>;
  readonly connections: Readonly<Record<string, Readonly<Connection>>>;
  readonly apiEndpoint: string;
  readonly strayModel: boolean;
  readonly defaultError: string | null;

  constructor(fields: {
    defaults: Readonly<Defaults>;
    providerModels: Readonly<Record<string, string>>;
    connections: Readonly<Record<string, Connection>>;
    apiEndpoint?: string;
    strayModel?: boolean;
    defaultError?: string | null;
  }) {
    this.defaults = Object.freeze(structuredClone(fields.defaults));
    this.providerModels = Object.freeze(structuredClone(fields.providerModels));
    const connections = structuredClone(fields.connections) as Record<string, Connection>;
    for (const connection of Object.values(connections)) Object.freeze(connection);
    this.connections = Object.freeze(connections);
    this.apiEndpoint = fields.apiEndpoint ?? OPENAI_API_ENDPOINT;
    this.strayModel = fields.strayModel ?? false;
    this.defaultError = fields.defaultError ?? null;
    Object.freeze(this);
  }

  /**
   * Return `effective` with each agent's selected connection identity attached; no input map
   * changes.
   *
   * `effective` maps agent paths to configs of yian values with their `provider` set (converting
   * host values is the host entry points' job). Every agent records its provider's connection from
   * the snapshot; an `ollama` agent without a saved one records none. An `azure` agent with a saved
   * login and no `base_url` gets the login's endpoint as its `base_url`; one whose `base_url` names
   * another resource records the environment connection instead, since the saved key belongs to
   * the saved resource.
   */
  bind(effective: Readonly<Record<string, Readonly<AgentConfig>>>): Record<string, AgentConfig> {
    return Object.fromEntries(Object.entries(effective).map(([path, config]) => [path, this.bindOne(config)]));
  }

  /** Return one agent's `config` with its connection attached, as `bind` attaches it. */
  bindOne(config: Readonly<AgentConfig>): AgentConfig {
    const result = structuredClone(config) as AgentConfig;
    attach(this, result);
    return result;
  }
}

/**
 * Record the provider's snapshot connection on one mutable config. An `azure` config may get its
 * `base_url` from the saved login.
 */
function attach(snapshot: ConnectionSnapshot, config: AgentConfig): void {
  const provider = config["provider"];
  if (typeof provider !== "string" || !Object.hasOwn(snapshot.connections, provider)) return;
  let connection = validateConnection(snapshot.connections[provider], provider);
  if (provider === "azure" && connection.source === "store") {
    const baseUrl = config["base_url"];
    if (baseUrl === undefined || baseUrl === null) {
      config["base_url"] = connection.endpoint;
    } else if (!sameEndpoint("azure", baseUrl as string, connection.endpoint as string)) {
      // The saved key belongs to its own resource; another one reads AZURE_OPENAI_API_KEY as before.
      connection = structuredClone(ENVIRONMENT_CONNECTION);
    }
  }
  config["_connection"] = connection;
}

/** The JSON record of a connection selection, as `recordSelection` writes it into a run log. */
export interface SelectionRecord {
  defaults: Defaults;
  provider_models: Record<string, string>;
  connections: Record<string, Connection>;
  api_endpoint: string;
  stray_model: boolean;
  /**
   * Always `null`. A run whose host passed its key, when hosts still passed keys, recorded the key's
   * provider here, and where the key went.
   */
  host: Record<string, unknown> | null;
}

/**
 * Return the JSON record of a selection, limited to the given providers.
 *
 * Only the given providers' saved models and connections are recorded (`providers: null` records
 * every one); the defaults only when their provider is one of them; and the OpenAI endpoint only
 * when OpenAI is one of them (else the built-in one). The record never holds a key or header value.
 */
export function recordSelection(
  snapshot: ConnectionSnapshot,
  options: { providers: Iterable<string> | null },
): SelectionRecord {
  const allowed = options.providers === null ? null : new Set(options.providers);
  const reachable = (provider: unknown): boolean =>
    typeof provider === "string" && (allowed === null || allowed.has(provider));
  return {
    defaults: reachable(snapshot.defaults.provider) ? structuredClone(snapshot.defaults) : {},
    provider_models: Object.fromEntries(Object.entries(snapshot.providerModels).filter(([name]) => reachable(name))),
    connections: Object.fromEntries(
      Object.entries(snapshot.connections)
        .filter(([name]) => reachable(name))
        .map(([name, connection]) => [name, structuredClone(connection)]),
    ),
    // The endpoint configures only OpenAI; another run's records keep the built-in one.
    api_endpoint: reachable("openai") ? snapshot.apiEndpoint : OPENAI_API_ENDPOINT,
    stray_model: snapshot.strayModel,
    host: null,
  };
}

/**
 * Validate a `recordSelection` record and return the snapshot it holds, with only the recorded
 * providers' saved models and connections, sharing no value with `record`.
 *
 * Throws `RangeError` if the record does not have the recorded shape, names an unsupported
 * provider, or holds an invalid connection or endpoint. Errors never echo values.
 */
export function restoreSelection(record: unknown): ConnectionSnapshot {
  try {
    return restore(record);
  } catch (error) {
    if (error instanceof RangeError) {
      throw new YianRangeError(`Invalid recorded connection selection: ${error.message}`);
    }
    throw error;
  }
}

/** Validate and restore a selection record; `restoreSelection` prefixes errors. */
function restore(record: unknown): ConnectionSnapshot {
  if (!isRecord(record) || !hasExactKeys(record, SELECTION_FIELDS)) throw new YianRangeError("fields");
  const defaults = record["defaults"];
  if (
    !isRecord(defaults) ||
    !Object.keys(defaults).every((key) => key === "provider" || key === "model") ||
    (Object.hasOwn(defaults, "model") && !Object.hasOwn(defaults, "provider"))
  ) {
    throw new YianRangeError("defaults");
  }
  for (const value of Object.values(defaults)) nonempty(value, "defaults");
  if (Object.hasOwn(defaults, "provider")) supported(defaults["provider"], "defaults");
  const models = record["provider_models"];
  if (!isRecord(models)) throw new YianRangeError("provider_models");
  for (const [name, model] of Object.entries(models)) {
    supported(name, "provider_models");
    nonempty(model, "provider_models");
  }
  const connections = record["connections"];
  if (!isRecord(connections)) throw new YianRangeError("connections");
  for (const [name, connection] of Object.entries(connections)) {
    supported(name, "connections");
    validateConnection(connection, name);
  }
  if (typeof record["stray_model"] !== "boolean") throw new YianRangeError("stray_model");
  const apiEndpoint = nonempty(record["api_endpoint"], "api_endpoint");
  checkOpenaiEndpoint(apiEndpoint);
  // A record may name the host key its run used: such a run still replays, and is not resumed.
  if (record["host"] !== null && !isRecord(record["host"])) throw new YianRangeError("host fields");
  return new ConnectionSnapshot({
    defaults: defaults as Defaults,
    providerModels: models as Record<string, string>,
    connections: connections as unknown as Record<string, Connection>,
    apiEndpoint,
    strayModel: record["stray_model"],
  });
}

/** Whether `value`'s own keys are exactly `keys`. */
function hasExactKeys(value: object, keys: ReadonlySet<string>): boolean {
  const own = Object.keys(value);
  return own.length === keys.size && own.every((key) => keys.has(key));
}

/** Return `value` if it is a non-empty string; otherwise throw `RangeError` naming `where`. */
function nonempty(value: unknown, where: string): string {
  if (typeof value !== "string" || !value) throw new YianRangeError(where);
  return value;
}

/** Return `value` if it names a supported provider; otherwise throw `RangeError` naming `where`. */
function supported(value: unknown, where: string): string {
  if (!isProvider(value)) {
    throw new YianRangeError(`${where} names an unsupported provider`);
  }
  return value;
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

/** Return the nonsecret SHA-256 identity recorded for an environment API key. */
export function keyIdentity(key: string): string {
  return createHash("sha256").update(key, "utf8").digest("hex");
}

/**
 * Return the endpoint OpenAI API-key calls go to: a non-empty `OPENAI_BASE_URL`, else
 * `OPENAI_API_ENDPOINT`.
 *
 * @throws {RangeError} `OPENAI_BASE_URL` isn't an allowed endpoint (`validateEndpoint`); the
 *   message names the variable, never its value.
 */
function openaiEndpoint(env: Env = processEnv): string {
  const value = env("OPENAI_BASE_URL");
  if (!value) return OPENAI_API_ENDPOINT;
  try {
    return validateEndpoint(value);
  } catch (error) {
    if (error instanceof RangeError) throw new YianRangeError(`Invalid OPENAI_BASE_URL: ${error.message}`);
    throw error;
  }
}

/**
 * Read the saved connections and the environment once, without resolving credentials, and return
 * the snapshot.
 *
 * Each provider uses its default saved connection, which also supplies its model, else its key
 * environment variable. The default provider is `YIAN_DEFAULT_PROVIDER`, else that of the overall
 * default connection (`defaultProvider`), else none; `YIAN_DEFAULT_MODEL` overrides its model. An
 * overall default that can't be used is the snapshot's `defaultError`: only an agent that sets no
 * provider needs it. `store` defaults to the store `env` names; `false` is none.
 *
 * Throws `RangeError` if `YIAN_DEFAULT_PROVIDER` names an unsupported provider, or a provider's
 * default connection is missing, another provider's or one this yian can't use, since a run must not
 * fall back to another account. Throws `AuthError` if the store cannot be read.
 */
export function connectionSnapshot(options: { env?: Env; store?: ConnectionStore | false } = {}): ConnectionSnapshot {
  const { env = processEnv } = options;
  const store = options.store ?? new ConnectionStore(null, { env });
  const view = connectionView(store, env);
  const envProvider = env("YIAN_DEFAULT_PROVIDER") || null;
  const apiEndpoint = openaiEndpoint(env);
  let provider = envProvider?.toLowerCase() ?? null;
  if (envProvider !== null && !isProvider(provider)) {
    throw new YianRangeError(
      `YIAN_DEFAULT_PROVIDER=${reprText(envProvider)} is not a supported provider; ` +
        `set it to one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`,
    );
  }
  let defaultError: string | null = null;
  if (envProvider === null) {
    try {
      provider = defaultProvider(view, env);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      defaultError = error.message;
    }
  }
  const models: Record<string, string> = {};
  const connections: Record<string, Connection> = {};
  for (const each of SUPPORTED_LLM_PROVIDERS) {
    const name = view.providerDefault(each);
    if (name !== null && !name.startsWith("env:")) {
      const { connection } = resolveRequested(view, { provider: each })!;
      if (!(connection instanceof SavedConnection) || connection.provider !== each) {
        throw new YianRangeError(
          `The saved ${each} connection '${name}' can't be used; run \`yian connection add ${name} --provider ${each}\` again`,
        );
      }
      models[each] = connection.model;
      // Only a store has saved connections.
      connections[each] = connectionRecord(connection, (store as ConnectionStore).path);
    } else if (each === "openai") {
      const key = env("OPENAI_API_KEY");
      connections[each] = {
        method: "api_key",
        source: key ? "environment" : "missing",
        credential_id: key ? keyIdentity(key) : null,
        endpoint: apiEndpoint,
        store_path: null,
      };
    } else if (KEYED.has(each)) {
      connections[each] = structuredClone(ENVIRONMENT_CONNECTION);
    }
  }
  let strayModel = false;
  const { defaultModel } = view;
  if (defaultModel !== null) {
    if (provider === null) strayModel = true;
    else models[provider] = defaultModel;
  }
  const defaults: Defaults = {};
  if (provider !== null) {
    defaults.provider = provider;
    if (Object.hasOwn(models, provider)) defaults.model = models[provider]!;
  }
  const validated = Object.fromEntries(
    Object.entries(connections).map(([name, value]) => [name, validateConnection(value, name)]),
  );
  return new ConnectionSnapshot({
    defaults,
    providerModels: models,
    connections: validated,
    apiEndpoint,
    strayModel,
    defaultError,
  });
}

/**
 * Return the provider of `view`'s overall default connection, read from `env` or the store; `null`
 * when there is none. Throws `RangeError`, saying what to change, if it is missing, this yian can't
 * use it, or it isn't its provider's default, since a run records one connection per provider.
 */
function defaultProvider(view: ConnectionView, env: Env): string | null {
  const name = view.overallDefault();
  if (name === null) return null;
  // `yian connection default` changes the store's, which the variable outranks.
  const variable = Boolean(env("YIAN_DEFAULT_CONNECTION"));
  const named = variable ? `YIAN_DEFAULT_CONNECTION='${name}'` : `The default connection '${name}'`;
  let connection: NamedConnection | null;
  try {
    connection = view.byName(name);
  } catch (error) {
    // Only the variable can name an environment connection.
    if (error instanceof RangeError) throw new YianRangeError(`Invalid YIAN_DEFAULT_CONNECTION: ${error.message}`);
    throw error;
  }
  if (connection === null) {
    const fix = variable
      ? "set it to a connection `yian connection list` lists, or unset it"
      : "choose another with `yian connection default <name>`";
    throw new YianRangeError(`${named} is missing, or this yian can't use it; ${fix}`);
  }
  const { provider } = connection;
  const own = view.providerDefault(provider);
  if (own !== name) {
    const fix = variable
      ? "set it to a provider's default, or unset it"
      : "make one connection both with `yian connection default <name>`";
    throw new YianRangeError(
      `${named} isn't the default of its provider ${provider}${own === null ? "" : `, '${own}'`}; ${fix}`,
    );
  }
  return provider;
}

/**
 * Return what a run records of `connection`, saved in the store at `storePath`: its method, id and
 * settings, and an OpenAI or Azure one's endpoint. Another provider's endpoint is read with the
 * credential at the call. Never a secret or a header value. The path is for information: a call
 * reads the store its host gives it, whatever path the record names.
 */
export function connectionRecord(connection: SavedConnection, storePath: string): Connection {
  const { id, provider, method, endpoint, organization, project, headerNames } = connection;
  const record: Connection = {
    method,
    source: "store",
    credential_id: id,
    endpoint: provider === "openai" || provider === "azure" ? endpoint : null,
    store_path: storePath,
  };
  if (organization !== null) record.organization = organization;
  if (project !== null) record.project = project;
  if (headerNames.length > 0) record.header_names = [...headerNames];
  return record;
}

/**
 * Validate the exact nonsecret metadata schema before use or replay, and return a deep copy of
 * `value`.
 *
 * An OpenAI connection records its endpoint and may be a subscription, or a missing or legacy
 * environment key. Another keyed provider's connection is an API key, either a saved
 * login (`store`, pinned by credential id and store path, with the resource endpoint for `azure`)
 * or the provider's key environment variable (`environment`, unpinned). A `store` connection of a
 * provider that runs without a key (Ollama, vLLM) may also have no credential (`none`). A saved
 * API-key login may also record the settings saved with it: `organization` and `project`
 * (`openai` only) and the sorted `header_names`. `provider`, the provider of the config that
 * carries it, defaults to `"openai"`.
 *
 * Throws `RangeError` if the metadata does not fit the schema for `provider`, or `provider` takes
 * no connection. Errors never echo values.
 */
export function validateConnection(value: unknown, provider: unknown = "openai"): Connection {
  if (!isProvider(provider)) {
    throw new YianRangeError("Internal connection metadata is not used for an unsupported provider");
  }
  if (
    !isRecord(value) ||
    ![...FIELDS].every((field) => Object.hasOwn(value, field)) ||
    !Object.keys(value).every((key) => FIELDS.has(key) || SETTINGS_FIELDS.has(key))
  ) {
    throw new YianRangeError("Invalid internal connection metadata fields");
  }
  checkConnectionSettings(value, provider);
  if (provider !== "openai") return validateKeyedConnection(value, provider);
  const { method, source } = value;
  if (
    !["api_key", "subscription"].includes(method as string) ||
    !["store", "environment", "missing", "legacy_environment"].includes(source as string)
  ) {
    throw new YianRangeError("Invalid internal connection method or source");
  }
  if (typeof value["endpoint"] !== "string") throw new YianRangeError("Invalid internal connection endpoint");
  checkOpenaiEndpoint(value["endpoint"]);
  const identity = value["credential_id"];
  const path = value["store_path"];
  if (source === "store") {
    if (typeof identity !== "string" || !identity || typeof path !== "string" || !isAbsolute(path)) {
      throw new YianRangeError("Invalid stored connection identity");
    }
  } else if (
    path !== null ||
    (source === "environment" && (typeof identity !== "string" || [...identity].length !== 64)) ||
    (source !== "environment" && identity !== null)
  ) {
    throw new YianRangeError("Invalid environment connection identity");
  }
  if (method === "subscription" && (source !== "store" || value["endpoint"] !== SUBSCRIPTION_ENDPOINT)) {
    throw new YianRangeError("Invalid subscription connection routing");
  }
  return structuredClone(value) as unknown as Connection;
}

/** Check a recorded OpenAI endpoint; throw a `RangeError` that doesn't echo it. */
function checkOpenaiEndpoint(endpoint: string): void {
  rethrowRange(
    () => validateEndpoint(endpoint),
    "Connection endpoint must be an https URL (http only for localhost, 127.0.0.1 and ::1) " +
      "without credentials, query, or fragment",
  );
}

/**
 * Check the optional settings fields of a connection with the connection fields, for a keyed
 * `provider`.
 *
 * Throws `RangeError` if a settings field is on a connection other than a saved API-key login,
 * `organization` or `project` is on a provider other than `openai`, or a value is malformed.
 * Errors name only the field.
 */
function checkConnectionSettings(value: Readonly<Record<string, unknown>>, provider: string): void {
  if (!Object.keys(value).some((key) => SETTINGS_FIELDS.has(key))) return;
  if (value["source"] !== "store" || value["method"] !== "api_key") {
    throw new YianRangeError("Internal connection settings are only for a saved API-key login");
  }
  for (const field of ["organization", "project"]) {
    if (!Object.hasOwn(value, field)) continue;
    if (provider !== "openai") throw new YianRangeError(`Internal connection ${field} is only for provider openai`);
    rethrowRange(() => validateOrganization(value[field], field), `Invalid internal connection ${field}`);
  }
  if (Object.hasOwn(value, "header_names")) checkHeaderNames(value["header_names"], provider);
}

/** Run `check`, replacing a `RangeError` it throws with one saying `message`. */
function rethrowRange(check: () => unknown, message: string): void {
  try {
    check();
  } catch (error) {
    if (error instanceof RangeError) throw new YianRangeError(message);
    throw error;
  }
}

/**
 * Validate a non-OpenAI provider's connection fields and return a deep copy of `value`.
 *
 * Throws `RangeError` if the method, source, identity, or endpoint is invalid.
 */
function validateKeyedConnection(value: Readonly<Record<string, unknown>>, provider: string): Connection {
  const { method, source } = value;
  const keyed = method === "api_key" && KEYED.has(provider) && (source === "store" || source === "environment");
  if (!keyed && !(method === "none" && source === "store" && KEYLESS_LOGINS.has(provider))) {
    throw new YianRangeError("Invalid internal connection method or source");
  }
  const identity = value["credential_id"];
  const path = value["store_path"];
  const endpoint = value["endpoint"];
  if (source === "environment") {
    if (identity !== null || path !== null || endpoint !== null) {
      throw new YianRangeError("Invalid environment connection identity");
    }
    return structuredClone(value) as unknown as Connection;
  }
  if (typeof identity !== "string" || !identity || typeof path !== "string" || !isAbsolute(path)) {
    throw new YianRangeError("Invalid stored connection identity");
  }
  if (provider === "azure") {
    rethrowRange(() => validateBaseUrl(endpoint), "Invalid stored Azure connection endpoint");
  } else if (endpoint !== null) {
    throw new YianRangeError("Invalid stored connection endpoint");
  }
  return structuredClone(value) as unknown as Connection;
}

/**
 * Check a recorded `header_names`, the sorted names of a saved login's headers, for `provider`.
 *
 * Throws `RangeError` if `value` is not a non-empty sorted list of distinct (ignoring case) header
 * names that `provider` may be sent; errors name only the field.
 */
function checkHeaderNames(value: unknown, provider: string): void {
  const invalid = new YianRangeError("Invalid internal connection header_names");
  if (!isList(value) || value.length === 0) throw invalid;
  // `for...of` visits a hole as `undefined`, so a sparse list fails too.
  for (const name of value) if (typeof name !== "string") throw invalid;
  const names = value as string[];
  const sorted = [...names].sort(compareCodeUnits);
  if (sorted.some((name, index) => name !== names[index])) throw invalid;
  if (new Set(names.map((name) => name.toLowerCase())).size !== names.length) throw invalid;
  for (const name of names) rethrowRange(() => validateHeaderName(name, provider), invalid.message);
}

/** Return `config`'s set fields as a new record. */
function setFields(config: LLMConfig): AgentConfig {
  return Object.fromEntries(Object.entries(config.dump()).filter(([, value]) => value !== null));
}

/**
 * Validate public fields separately from host-owned connection metadata, and return the validated
 * fields with the pinned connection, if any.
 *
 * `config` holds yian values (ints as `bigint`, as YAML and run records give them); host configs go
 * through `fromHost` at the host entry points (`runFlow`, the factory). `config` is not mutated.
 *
 * Throws `RangeError` if a public field or the metadata is invalid, or an Azure `base_url` names
 * another resource than its saved login.
 */
export function splitModelConfig(config: Readonly<AgentConfig> | LLMConfig): [LLMConfig, Connection | null] {
  const { _connection: metadata = null, ...raw } = config instanceof LLMConfig ? setFields(config) : config;
  const validated = new LLMConfig(raw);
  if (metadata === null) return [validated, null];
  const connection = validateConnection(metadata, validated.provider);
  if (
    validated.provider === "azure" &&
    validated.baseUrl !== null &&
    connection.source === "store" &&
    // `validateConnection` requires a saved Azure login to record its endpoint as a string.
    !sameEndpoint("azure", validated.baseUrl, connection.endpoint as string)
  ) {
    // The saved key belongs to one resource; never send it to another.
    throw new YianRangeError("llm_config.base_url names another Azure resource than its saved login");
  }
  return [validated, connection];
}

/**
 * Validate a resolved config as the factory does, without building a model, and return the
 * validated public fields with the pinned connection, if any.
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
 * Resolve a fresh config, preserving any existing pinned connection, and return it as a new record.
 *
 * `config` holds yian values (ints as `bigint`); host configs go through `fromHost` at the host
 * entry points. An unset provider or model comes from the snapshot's defaults and saved models. A
 * config with a model and a pinned connection returns without reading the snapshot. Any other gets
 * its provider's connection as `ConnectionSnapshot.bind` attaches it, including an Azure login's
 * endpoint as `base_url`. The snapshot is `snapshot`, else one of `store` (default the store `env`
 * names) and `env`, read then.
 *
 * With `recorded`, `config` is one a run bound: an Ollama one without a connection was bound to
 * `OLLAMA_BASE_URL`, so it stays so, whatever was saved since, and nothing is read.
 *
 * Throws `RangeError` if no layer sets the provider or its model, or a saved login is invalid
 * (and as `splitModelConfig` does). Throws `AuthError` if the credential store cannot be read.
 */
export function resolveModelConfig(
  config: Readonly<AgentConfig> | LLMConfig,
  options: { snapshot?: ConnectionSnapshot; env?: Env; store?: ConnectionStore | false; recorded?: boolean } = {},
): AgentConfig {
  const [validated, metadata] = splitModelConfig(config);
  const raw = setFields(validated);
  if (metadata !== null && validated.model) {
    raw["_connection"] = metadata;
    return raw;
  }
  if (options.recorded && validated.provider && validated.model && !KEYED.has(validated.provider)) return raw;
  const snapshot = options.snapshot ?? connectionSnapshot({ env: options.env, store: options.store });
  const provider = validated.provider || snapshot.defaults.provider || null;
  const saved = provider !== null && Object.hasOwn(snapshot.providerModels, provider) ? snapshot.providerModels[provider] : null;
  const model = validated.model || saved || null;
  if (provider === null || model === null) {
    const { strayModel, defaultError } = snapshot;
    throw new YianRangeError(missingModelMessage(null, provider, { strayModel, defaultError }));
  }
  raw["provider"] = provider;
  raw["model"] = model;
  if (metadata !== null) raw["_connection"] = metadata;
  else attach(snapshot, raw);
  return raw;
}

/**
 * Pin an old record to its original route without I/O, and return the pinned copy; `config` is
 * not mutated.
 *
 * An old OpenAI record gets its legacy environment API-key route. Another keyed provider's record
 * gets the environment connection: those records always read the provider's key variable. A record
 * whose key came from its host (`usedHostKey`) gets none.
 */
export function legacyConnectionConfig(config: Readonly<AgentConfig>): AgentConfig {
  const result = structuredClone(config) as AgentConfig;
  // Old records serialized every optional public field, including these empty retired defaults
  // (sandbox/cwd, and the keys now written in provider blocks). As nulls they configured nothing;
  // a set one still fails validation.
  const nullable = [...RETIRED_LLM_CONFIG_KEYS];
  if (result["provider"] !== "codex") nullable.push("sandbox", "cwd");
  for (const field of nullable) {
    if (Object.hasOwn(result, field) && result[field] === null) delete result[field];
  }
  const provider = result["provider"];
  if (result["_connection"] !== undefined || usedHostKey(result)) return result;
  if (provider === "openai") {
    result["_connection"] = {
      method: "api_key",
      source: "legacy_environment",
      credential_id: null,
      endpoint: OPENAI_API_ENDPOINT,
      store_path: null,
    };
  } else if (typeof provider === "string" && KEYED.has(provider)) {
    result["_connection"] = structuredClone(ENVIRONMENT_CONNECTION);
  }
  return result;
}

/** Adapt a recorded effective map at the host replay boundary; `effective` is not mutated. */
export function legacyConnectionMap(
  effective: Readonly<Record<string, Readonly<AgentConfig>>>,
): Record<string, AgentConfig> {
  return Object.fromEntries(Object.entries(effective).map(([path, config]) => [path, legacyConnectionConfig(config)]));
}

/**
 * Whether a recorded config says its agent's key came from the host. Yian takes no key from a host
 * now, so such a run still replays but is never resumed.
 */
export function usedHostKey(config: Readonly<AgentConfig>): boolean {
  return Object.hasOwn(config, HOST_KEY_MARKER);
}

/** Return a recorded config without what `usedHostKey`'s key recorded beside it. */
export function withoutHostKey(config: Readonly<AgentConfig>): Readonly<AgentConfig> {
  if (!usedHostKey(config)) return config;
  return Object.fromEntries(Object.entries(config).filter(([key]) => !HOST_KEY_FIELDS.has(key)));
}

/** What a call on a connection sends, and where: read together, so one's key never goes to another's endpoint. */
export interface ConnectionAccess {
  /** Its key or tokens, an Azure AD token as a key; `null` when it sends none. */
  readonly credentials: Credentials | null;
  readonly endpoint: string;
  /** Whether the key is an Azure AD token, which goes as a bearer token. */
  readonly adToken?: boolean;
  /** The user name and password written in `OLLAMA_BASE_URL`, sent as Basic auth. */
  readonly basic?: readonly [user: string, password: string];
}

/** What a saved connection's fault says when the run's own auth file is the one read. */
const SAVED_FAULT: Readonly<Record<ConnectionFaultCode, (provider: string) => string>> = {
  "provider.connection_missing": (provider) =>
    `The saved ${provider} connection this run uses is gone; restore it to resume this run, or run ` +
    `\`yian connection add ${provider}\` and start a new run`,
  "provider.connection_changed": (provider) =>
    `The saved ${provider} connection this run uses changed; restore it to resume this run, or start a new run`,
};

/**
 * Resolve what a call on the recorded `connection` sends, and where, while enforcing the recorded
 * identity; a config without one (`null`), a keyless local server's, is on the environment's.
 *
 * A `store` connection resolves the saved connection with its id in `store` (default the store `env`
 * names; `false` has none), never in the file the record names. Its secret, header values and
 * endpoint come from one read. What it records must still be what the store says, so one removed or
 * replaced since fails instead of switching accounts, while a rotated key is used. `refresh` renews
 * an expiring OpenAI subscription and defaults to `OpenAIAuth`'s; other providers get none. Any other
 * connection is the environment's, as `environmentAccess` reads it; OpenAI's key and endpoint must be
 * the recorded ones. `provider` is the provider of the config that carries `connection`; `signal` and
 * `scheduler` go to the store, and `scheduler` to the default refresh. A stop ends a wait for another
 * caller's refresh at once, but one this call has sent is finished and saved.
 *
 * Rejects with `ConnectionFault` if the connection is gone or changed, or isn't in `store` because the
 * run started on another, which it then says without its path; with `StorageError` if the store can't be
 * read; with another `AuthError` if a subscription can't be refreshed, or no OpenAI connection was
 * selected; with `RangeError` if the metadata is invalid for `provider`.
 */
export async function connectionCredentials(
  connection: unknown,
  provider = "openai",
  options: {
    env?: Env;
    store?: ConnectionStore | false;
    refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials>;
    signal?: AbortSignal;
    scheduler?: Scheduler;
  } = {},
): Promise<ConnectionAccess> {
  const { env = processEnv, refresh, signal, scheduler } = options;
  const checked = connection === null ? null : validateConnection(connection, provider);
  if (checked === null || checked.source !== "store") {
    if (checked?.source === "missing") {
      throw new AuthError(
        "No OpenAI connection was selected; run `yian connection add openai` or set OPENAI_API_KEY before starting a " +
          "new run",
      );
    }
    const access = environmentAccess(provider, env);
    if (checked !== null && provider === "openai") checkOpenaiEnvironment(checked, access);
    return access;
  }
  const store = options.store ?? new ConnectionStore(null, { env });
  // `validateConnection` requires a saved connection's id and path.
  const id = checked.credential_id!;
  const fault = (code: ConnectionFaultCode, currentId: string | null = null, name = provider) =>
    new ConnectionFault({
      code,
      connection: name,
      provider,
      recordedId: id,
      currentId,
      message:
        store !== false && sameStoreFile(store.path, checked.store_path!)
          ? SAVED_FAULT[code](provider)
          : "This run started with another auth file. Resume it with that file, as YIAN_AUTH_FILE or " +
            "`connections`; if its login is gone, start a new run",
    });
  if (store === false) throw fault("provider.connection_missing");
  let stored: StoredConnection;
  try {
    stored = await store.credentials(id, {
      // The record holds no name: only one named after its provider can be told replaced from gone.
      name: provider,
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
      // Only a subscription's refresh fails so. Its connection may have been renamed since the run started.
      const name = store.getById(id)?.name;
      if (name === undefined) throw fault("provider.connection_missing");
      throw new AuthError(
        `${error.message}. Run \`yian connection add ${name} --provider ${provider} --method subscription\` ` +
          "and start a new run",
        { cause: error, status: error.status ?? undefined },
      );
    }
    throw error;
  }
  const { connection: current, credentials } = stored;
  // An id keeps one identity, so only a record or a file changed by hand differs. The recorded
  // path isn't part of it: the store may have moved.
  if (current.provider !== provider || !isDeepStrictEqual(connectionRecord(current, checked.store_path!), checked)) {
    throw fault("provider.connection_changed", current.id, current.name);
  }
  return { credentials, endpoint: current.endpoint };
}

/**
 * Throw the `ConnectionFault` of a recorded OpenAI environment `connection` whose key or endpoint isn't what
 * the environment gives now (`access`): the key belongs to the endpoint it was set beside, so it goes to
 * neither. An old record (`legacy_environment`) holds no key's identity.
 */
function checkOpenaiEnvironment(connection: Connection, access: ConnectionAccess): void {
  // `validateConnection` requires an OpenAI connection's endpoint.
  const { credential_id: recordedId, endpoint } = connection;
  const { apiKey } = access.credentials as ApiKeyCredentials;
  let changed: string;
  if (recordedId !== null && keyIdentity(apiKey) !== recordedId) {
    changed = "OPENAI_API_KEY changed since this run started; set it back";
  } else if (!sameEndpoint("openai", endpoint!, access.endpoint)) {
    // Named, as the variable may have been unset then.
    changed = `OPENAI_BASE_URL isn't the endpoint this run started with; set it to ${endpoint}`;
  } else return;
  throw new ConnectionFault({
    code: "provider.connection_changed",
    connection: "env:OPENAI_API_KEY",
    provider: "openai",
    recordedId,
    message: `${changed} to resume this run, or start a new run`,
  });
}

/** Whether `provider`'s calls reach one endpoint at both URLs, however each is spelled (`calledEndpoint`). */
function sameEndpoint(provider: string, one: string, other: string): boolean {
  const called = (endpoint: string) => calledEndpoint({ provider, endpoint });
  return called(one) === called(other);
}

/**
 * Return the variable a call of `provider` on the environment's connection authenticates with: Azure's AD
 * token, else the first of its key variables set (`apiKeyEnvNames` order), else its keyless local server's
 * URL variable, set or not; `null` if none.
 */
export function usedVariable(provider: string, env: Env): EnvConnectionVariable | null {
  const own = ENV_CONNECTION_VARIABLES.filter((each) => each.provider === provider);
  const set = ({ method, variable }: EnvConnectionVariable) => method === "none" || Boolean(env(variable));
  return own.find((each) => each.method === "ad_token" && set(each)) ?? own.find(set) ?? null;
}

/**
 * Return what a call of `provider` on the environment's connection sends, and where: the key or token of
 * `usedVariable`, or the user name and password in Ollama's URL, at the endpoint of that connection
 * (`envConnections`).
 *
 * Throws `ConnectionFault` if none is set, or its variables are refused; its message names variables, never
 * their values.
 */
export function environmentAccess(provider: string, env: Env = processEnv): ConnectionAccess {
  const used = usedVariable(provider, env);
  const fault = (variable: string, message: string) =>
    new ConnectionFault({ code: "provider.connection_missing", connection: `env:${variable}`, provider, message });
  if (used === null) {
    const variables = apiKeyEnvNames(provider);
    throw fault(
      variables[0]!,
      provider === "azure"
        ? "provider azure has no credential; run `yian connection add azure`, or set AZURE_OPENAI_API_KEY or " +
            "AZURE_OPENAI_AD_TOKEN"
        : `API key for provider '${provider}' is not set. Please set the ${variables.join(" or ")} environment ` +
            `variable (e.g. add ${variables[0]}=your_key to your .env file).`,
    );
  }
  const { variable, method } = used;
  try {
    if (method === "none") {
      const [endpoint, url] = keylessEndpoint(provider, env);
      const basic = provider === "ollama" ? splitOllamaBaseUrl(url)[1] : null;
      return { credentials: null, endpoint, ...(basic !== null && { basic }) };
    }
    const credentials = new ApiKeyCredentials(env(variable));
    return { credentials, endpoint: keyedEndpoint(provider, env), ...(method === "ad_token" && { adToken: true }) };
  } catch (error) {
    if (!(error instanceof RangeError || error instanceof AuthError)) throw error;
    throw fault(variable, refusal(used, env, error));
  }
}

/**
 * Why the environment connection of `variable` is refused, its variables set but unusable for `error`'s
 * reason. When only its optional key is in the way, as beside plain http, it says to unset it.
 */
function refusal({ variable, provider }: EnvConnectionVariable, env: Env, error: Error): string {
  const refused = `The environment connection env:${variable} can't be used: ${error.message}`;
  if (!OPTIONAL_API_KEY_PROVIDERS.has(provider)) return refused;
  try {
    keylessEndpoint(provider, env);
  } catch {
    return refused;
  }
  return `${refused}. If the server takes no key, unset ${variable} instead`;
}

/**
 * Refuse, before a run starts, an Azure config whose call would be refused for where it goes: on the
 * environment's `connection`, it needs `AZURE_OPENAI_ENDPOINT`, and a `base_url` naming the same resource
 * (`otherAzureResource`). With `given`, a host's models make the calls: the config then only needs either
 * one. Throws `RangeError` naming the variable.
 */
export function checkAzureResource(config: LLMConfig, connection: Connection | null, env: Env, given: boolean): void {
  if (config.provider !== "azure" || connection?.source === "store" || (given && config.baseUrl !== null)) return;
  const other = otherAzureResource(config.baseUrl, keyedEndpoint("azure", env));
  if (other !== null) throw new YianRangeError(other);
}

/**
 * Return why an Azure call whose config sets `baseUrl` can't send the environment's key or token, which
 * belongs to the resource at `endpoint`; `null` when it can.
 */
export function otherAzureResource(baseUrl: string | null, endpoint: string): string | null {
  if (baseUrl === null || sameEndpoint("azure", baseUrl, endpoint)) return null;
  return (
    "llm_config.base_url names another Azure resource than AZURE_OPENAI_ENDPOINT, which the environment's key " +
    "belongs to; set both to one resource, or save a connection for it with `yian connection add`"
  );
}

/**
 * Return every credential the model call built from `config` may send: the distinct plain
 * credentials in first-seen order, possibly none.
 *
 * `config` is an `LLMConfig` or a record of yian values; `null` and `undefined` resolve like `{}`.
 * A `store` connection sends its saved secret, read from the saved connections of `connections`
 * (`connectionStore`) as stored now, without refresh: its key and header values, or its
 * subscription tokens and account id, expired ones too. Otherwise (an
 * `environment` or `legacy_environment` connection, or none) the client reads the first set
 * variable of `apiKeyEnvNames` (for Google, `GOOGLE_API_KEY` then `GEMINI_API_KEY`).
 * `AZURE_OPENAI_AD_TOKEN` is listed for `azure` whenever set. For `ollama`, a non-empty
 * `OLLAMA_BASE_URL` whose userinfo has a non-empty user lists the Basic auth password and token the
 * route sends (`splitOllamaBaseUrl`); a malformed value lists nothing. A config without connection
 * metadata is resolved first, as the factory does. For one that doesn't resolve, such as a provider
 * in another case, each of the provider's key variables and its saved login are listed. Each step is
 * guarded, so a failing one still leaves the others' credentials. Every header value is listed
 * however short, so a value such as `prod` is scrubbed wherever it appears.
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
 * A config no call takes, for a credential field or its provider's spelling, is read by its
 * provider alone, whatever its case. What was sent for it isn't known, so each of that provider's
 * key variables is listed beside its saved login.
 */
function listedCredentials(config: unknown, env: Env, store: ConnectionStore | false | undefined): readonly string[] {
  const found: string[] = [];
  const value = config ?? {};
  let provider: unknown = null;
  let connection: unknown = null;
  let unresolved = false;
  const resolve = (from: LLMConfig | AgentConfig) => {
    const resolved = resolveModelConfig(from, { env, store });
    [provider, connection] = [resolved["provider"] ?? null, resolved["_connection"] ?? null];
  };
  try {
    if (value instanceof LLMConfig) provider = value.provider;
    else if (typeof value === "object") {
      const held = value as AgentConfig;
      [provider, connection] = [held["provider"] ?? null, held["_connection"] ?? null];
    }
    unresolved = credentialFieldError(value) !== null;
  } catch {}
  if (connection === null && typeof value === "object") {
    try {
      resolve(value as LLMConfig | AgentConfig);
    } catch {
      unresolved = true;
      try {
        if (provider === null) resolve({});
        else if (typeof provider === "string") resolve({ provider: provider.toLowerCase() });
      } catch {}
    }
  }
  if (typeof provider !== "string") return [...new Set(found)];
  const name = provider.toLowerCase();
  try {
    const source = isRecord(connection) ? connection["source"] : connection === null ? null : undefined;
    if (unresolved || source === null || source === "environment" || source === "legacy_environment") {
      const keys = apiKeyEnvNames(name).flatMap((variable) => env(variable) || []);
      found.push(...(unresolved ? keys : keys.slice(0, 1)));
    }
    // Last, since a store that can't be read throws.
    if (source === "store" && isRecord(connection) && store !== false) {
      const id = connection["credential_id"];
      if (typeof id === "string") found.push(...(store ?? new ConnectionStore(null, { env })).secrets(id));
    }
  } catch {}
  try {
    for (const variable of ALWAYS_SENT_ENV.get(name) ?? []) {
      const token = env(variable);
      if (token) found.push(token);
    }
  } catch {}
  if (name === "ollama") {
    try {
      const url = env("OLLAMA_BASE_URL");
      const credentials = url ? splitOllamaBaseUrl(url)[1] : null;
      if (credentials !== null) found.push(...new BasicAuth(...credentials).credentials());
    } catch {}
  }
  return [...new Set(found)];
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
 * never with credentials. It has no organization, project, headers or default model. Its secret
 * stays in the environment.
 */
export interface EnvConnection {
  readonly name: string;
  readonly id: string;
  readonly provider: string;
  readonly method: "api_key" | "ad_token" | "none";
  readonly endpoint: string;
  readonly organization: null;
  readonly project: null;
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
 * `validateBaseUrl`), or Azure's is unset.
 */
export function keyedEndpoint(provider: string, env: Env): string {
  const variable = PROVIDER_BASE_URL_ENV[provider];
  const value = variable === undefined ? null : env(variable) || null;
  if (value === null) {
    const builtIn = defaultEndpoint(provider, "api_key");
    if (builtIn !== null) return builtIn;
    throw new YianRangeError(
      `set ${variable} to the Azure OpenAI resource endpoint (https://<resource>.openai.azure.com/)`,
    );
  }
  return checkedUrl(variable!, () => (provider === "azure" ? validateBaseUrl(value) : validateEndpoint(value)));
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
 * variable, never its value, if the URL is invalid.
 */
export function keylessEndpoint(provider: string, env: Env): [endpoint: string, url: string] {
  const variable = PROVIDER_BASE_URL_ENV[provider]!;
  const value = env(variable) || null;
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
    return [endpoint, value];
  }
  if (value === null) return [defaultEndpoint(provider, "none")!, defaultEndpoint(provider, "none")!];
  // No secret goes there, so plain http may name any host; credentials never show.
  return [checkedUrl(variable, () => validateEndpoint(value, { plainHttp: true })), value];
}

/**
 * Read the environment's connections from `env`: `env:<VAR>` for each set provider key variable
 * and Azure AD token, at its provider's endpoint, and the keyless Ollama and vLLM servers, whose
 * connections exist with their URL variable unset (vLLM's only while `VLLM_API_KEY` is unset).
 * Only the variables of `ENV_CONNECTION_VARIABLES` count, and an empty value is unset.
 *
 * A connection whose variables are set but can't be used is refused, not dropped: a key or token
 * beside a URL that isn't `https` (or `http` to loopback), or carries credentials, a query or a
 * fragment; Azure's without `AZURE_OPENAI_ENDPOINT`; an invalid keyless URL, or an Ollama URL with
 * a user name or password over plain `http` to another host.
 *
 * @throws {Error} `ENV_CONNECTION_VARIABLES` holds a variable twice, which no environment can fix.
 */
export function envConnections(env: Env = processEnv): EnvConnections {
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
        secret === null ? keylessEndpoint(provider, env) : [keyedEndpoint(provider, env), secret];
      const id = envConnectionId(variable, endpoint, hashed);
      const fields = { organization: null, project: null, headerNames: Object.freeze([]), model: null };
      connections.set(name, Object.freeze({ name, id, provider, method, endpoint, ...fields }));
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      refused.set(name, refusal(each, env, error));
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
   * The name a call of `provider` requests when it names no connection: the store's default of
   * that provider, else its first set key variable's `env:` connection (`apiKeyEnvNames` order),
   * else its keyless local server's; `null` if none. The name may resolve to nothing in `byName`.
   */
  providerDefault(provider: string): string | null;
  /**
   * The name a call requests when it names neither a connection nor a provider:
   * `YIAN_DEFAULT_CONNECTION`, else the store's default; `null` if neither. Throws `RangeError`,
   * never echoing the value, if `YIAN_DEFAULT_CONNECTION` isn't a name a run can request.
   */
  overallDefault(): string | null;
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
 * lists are there; `null` or absent allows all. Throws `RangeError` if `allow` isn't a list of
 * names a run can request, and the store's errors (`AuthError`) if it can't be read.
 */
export function connectionView(
  store: ConnectionStore | false,
  env: Env = processEnv,
  options: { allow?: readonly string[] | null } = {},
): ConnectionView {
  const allow = options.allow ?? null;
  if (allow !== null && !Array.isArray(allow)) throw new YianRangeError("allow must be a list of connection names");
  const allowed = allow === null ? null : new Set(allow.map((name) => allowedName(name)));
  const state = store === false ? null : store.read();
  const environment = envConnections(env);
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
  return Object.freeze({
    byName(name: string): NamedConnection | null {
      const refusal = environment.refused.get(name);
      if (refusal !== undefined && (allowed === null || allowed.has(name))) throw new YianRangeError(refusal);
      return visible(byName.get(name));
    },
    byId(id: string): NamedConnection | null {
      return visible(byId.get(id));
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
        return checkRequestedName(envDefault);
      } catch (error) {
        if (error instanceof RangeError) throw new YianRangeError(`Invalid YIAN_DEFAULT_CONNECTION: ${error.message}`);
        throw error;
      }
    },
    defaultModel: env("YIAN_DEFAULT_MODEL") || null,
  });
}

/** Return `name` if an allow-list may hold it; throw `RangeError` otherwise, never echoing it. */
function allowedName(name: unknown): string {
  try {
    return checkRequestedName(name);
  } catch (error) {
    if (error instanceof RangeError) throw new YianRangeError(`allow lists connection names: ${error.message}`);
    throw error;
  }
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
 * Resolve the connection a start whose layers set `layers` requests, in `view`: its `connection`
 * when set; else, with a `provider`, that provider's default (`providerDefault`); else the overall
 * default (`overallDefault`). Return `null` when none applies. Synchronous, as the view is.
 *
 * @throws {RangeError} `layers.connection` isn't a name a run can request (never echoed), the
 *   name gives a refused `env:` connection, or `YIAN_DEFAULT_CONNECTION` is invalid.
 */
export function resolveRequested(
  view: ConnectionView,
  layers: { connection?: string | null; provider?: string | null; model?: string | null },
): RequestedConnection | null {
  const provider = layers.provider ?? null;
  let name: string | null;
  if (layers.connection !== undefined && layers.connection !== null) name = checkRequestedName(layers.connection);
  else name = provider === null ? view.overallDefault() : view.providerDefault(provider);
  if (name === null) return null;
  const connection = view.byName(name);
  return Object.freeze({
    name,
    connection,
    provider: connection?.provider ?? provider,
    model: layers.model ?? connection?.model ?? view.defaultModel,
  });
}
