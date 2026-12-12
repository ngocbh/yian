/**
 * Record nonsecret connection identities and the selection they come from.
 *
 * There is no built-in provider or model: defaults come only from the environment and the saved
 * logins, read once into a `ConnectionSnapshot`. Auth storage owns credentials and refresh. Binding
 * records on every keyed agent which connection it uses (the saved login or the provider's key
 * environment variable; OpenAI also a host key, subscription, or missing key), and
 * `recordSelection` records the selection an agent whose config resolves only when it runs binds
 * from. `connectionCredentials` resolves the credentials a model call sends, `callCredentials`
 * lists them, and `scrubCallCredentials` scrubs them from the call's errors. Recorded metadata is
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
 * for the snapshot and OpenAI's credentials; `YIAN_DEFAULT_EMBEDDING` for `defaultEmbedding`; for
 * `callCredentials`, each provider's key variables (`apiKeyEnvNames`, so `GEMINI_API_KEY` after
 * Google's), `AZURE_OPENAI_AD_TOKEN` for Azure and `OLLAMA_BASE_URL` for Ollama; and, through
 * `AuthStore`, `YIAN_AUTH_FILE`, `XDG_CONFIG_HOME` and `HOME` for the store path; for the named
 * connections, the variables of `ENV_CONNECTION_VARIABLES` and `PROVIDER_BASE_URL_ENV`,
 * `YIAN_DEFAULT_CONNECTION` and `YIAN_DEFAULT_MODEL`. An empty value counts as unset.
 */

import { createHash } from "node:crypto";
import { isAbsolute } from "node:path";

import { type Env, processEnv } from "../defaults.ts";
import { compareCodeUnits, reprText } from "../diagnostics.ts";
import { BasicAuth } from "../llm/auth.ts";
import type { EmbeddingModel } from "../llm/embeddings.ts";
import { scrubError } from "../llm/errors.ts";
import { LOOPBACK_HOSTS, type Scheduler } from "../platform.ts";
import { YianRangeError } from "../typesys/errors.ts";
import { isList, isRecord, valueRepr } from "../typesys/values.ts";
import { apiKeyEnvNames, ENV_CONNECTION_VARIABLES, PROVIDER_BASE_URL_ENV } from "./api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  checkRequestedName,
  type Credentials,
  isUsableConnection,
  isUsableLogin,
  type OAuthCredentials,
  type ProviderSelection,
  type SavedConnection,
} from "./auth/common.ts";
import { OpenAIAuth } from "./auth/openai.ts";
import { AuthStore, type ConnectionStore, StorageError } from "./auth/store.ts";
import {
  AZURE_NEEDS_BASE_URL,
  azureResourceEndpoint,
  type HostConnection,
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
/**
 * Recorded on each agent that authenticates with a key the host supplies outside the record, so a
 * later model call without that key fails instead of falling back to the environment.
 */
export const HOST_KEY_MARKER = "_host_key";
/**
 * Recorded beside `HOST_KEY_MARKER`: the sorted names of the headers the host sent with its key.
 * Their values, like the key, are never recorded.
 */
export const HEADER_NAMES_KEY = "_header_names";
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
const HOST_RECORD_FIELDS: ReadonlySet<string> = new Set([
  "provider",
  "base_url",
  "organization",
  "project",
  "header_names",
]);

/**
 * The nonsecret identity of the connection an agent uses, as recorded on its config under
 * `_connection`.
 *
 * `organization`, `project` (OpenAI only) and the sorted `header_names` are the settings saved
 * with an API-key login, never a header value; older records carry none.
 */
export interface Connection {
  method: "api_key" | "subscription";
  source: "store" | "environment" | "missing" | "legacy_environment" | "host";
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
 * Say which agent has no model and the three ways to set one.
 *
 * `path` is the agent's static path, or `null` outside a flow; `provider` the selected provider,
 * if one is set. `strayModel` says `YIAN_DEFAULT_MODEL` is set without a default provider, and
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
  let login: string;
  if (provider === null || provider === undefined) {
    subject = agent ? `${agent} has no provider or model` : "No model is set";
    login = "<provider>";
  } else {
    const quoted = typeof provider === "string" ? reprText(provider) : valueRepr(provider);
    subject = agent ? `${agent} has no model for provider ${quoted}` : `No model is set for provider ${quoted}`;
    login = typeof provider === "string" ? provider : valueRepr(provider);
  }
  let message = `${subject}; set llm_config.provider/model, pass --provider/--model, or run 'yian auth ${login}'`;
  if (strayModel) {
    message +=
      "; YIAN_DEFAULT_MODEL is set but names no provider; set YIAN_DEFAULT_PROVIDER or run 'yian auth <provider>'";
  }
  return message;
}

/**
 * One detached host selection shared across every static agent in a run. Instances are frozen and
 * hold copies of the values they are given.
 *
 * `defaults` holds the selected default provider and its model, either of which may be absent.
 * `connections` holds one connection per keyed provider: the saved login, else the provider's key
 * environment variable (for OpenAI, the environment key or a missing one). A saved Azure login's
 * connection carries its resource endpoint. `strayModel` records a `YIAN_DEFAULT_MODEL` that names
 * no provider, so an agent that needs a default can say why it was ignored.
 */
export class ConnectionSnapshot {
  readonly defaults: Readonly<Defaults>;
  readonly providerModels: Readonly<Record<string, string>>;
  readonly connections: Readonly<Record<string, Readonly<Connection>>>;
  readonly apiEndpoint: string;
  readonly strayModel: boolean;

  constructor(fields: {
    defaults: Readonly<Defaults>;
    providerModels: Readonly<Record<string, string>>;
    connections: Readonly<Record<string, Connection>>;
    apiEndpoint?: string;
    strayModel?: boolean;
  }) {
    this.defaults = Object.freeze(structuredClone(fields.defaults));
    this.providerModels = Object.freeze(structuredClone(fields.providerModels));
    const connections = structuredClone(fields.connections) as Record<string, Connection>;
    for (const connection of Object.values(connections)) Object.freeze(connection);
    this.connections = Object.freeze(connections);
    this.apiEndpoint = fields.apiEndpoint ?? OPENAI_API_ENDPOINT;
    this.strayModel = fields.strayModel ?? false;
    Object.freeze(this);
  }

  /**
   * Return `effective` with each agent's selected connection identity attached; no input map
   * changes.
   *
   * `effective` maps agent paths to configs of yian values with their `provider` set (converting
   * host values is the host entry points' job). Every keyed agent without a host key records its
   * provider's connection from the snapshot; an `ollama` agent records none. An `azure` agent with
   * a saved login and no `base_url` gets the login's endpoint as its `base_url`; one whose
   * `base_url` names another resource records the environment connection instead, since the saved
   * key belongs to the saved resource.
   *
   * Agents of `hostKeyProvider` authenticate with a key the host supplies outside the map. Each
   * records the nonsecret `HOST_KEY_MARKER`, and an OpenAI agent records a `host` connection
   * instead of the saved or environment one; other providers record no connection. `hostBaseUrl`,
   * the endpoint the host gave with that key, is recorded on those agents only, and is the OpenAI
   * host connection's endpoint. `hostSettings`, the connection settings the host gave with that
   * key, is recorded on the same agents: `organization` and `project` as given, and the header
   * names (never their values) sorted under `HEADER_NAMES_KEY`. Its key is ignored.
   */
  bind(
    effective: Readonly<Record<string, Readonly<AgentConfig>>>,
    options: { hostKeyProvider?: string | null; hostBaseUrl?: string | null; hostSettings?: HostConnection | null } = {},
  ): Record<string, AgentConfig> {
    const recorded = hostSettingsRecord(options.hostSettings ?? null);
    const result = structuredClone(effective) as Record<string, AgentConfig>;
    for (const config of Object.values(result)) {
      bindOne(this, config, options.hostKeyProvider ?? null, options.hostBaseUrl ?? null, recorded);
    }
    return result;
  }

  /**
   * Return the nonsecret identity of an OpenAI key supplied by the host: validated connection
   * metadata with source `host`, no credential identity, and `endpoint` (the host's `base_url`
   * for that key; `null` uses the snapshot's API endpoint).
   */
  hostConnection(endpoint: string | null = null): Connection {
    return validateConnection({
      method: "api_key",
      source: "host",
      credential_id: null,
      endpoint: endpoint ?? this.apiEndpoint,
      store_path: null,
    });
  }
}

/**
 * Mark one config for the host key, or attach its snapshot connection, in place.
 *
 * `config` is mutable with its `provider` set; `recorded` holds the host settings recorded beside
 * the marker: `organization`, `project` and `HEADER_NAMES_KEY`, each when set.
 */
function bindOne(
  snapshot: ConnectionSnapshot,
  config: AgentConfig,
  hostKeyProvider: string | null,
  hostBaseUrl: string | null,
  recorded: Readonly<Record<string, unknown>>,
): void {
  if (config["provider"] === hostKeyProvider) {
    config[HOST_KEY_MARKER] = true;
    if (hostBaseUrl !== null) config["base_url"] = hostBaseUrl;
    Object.assign(config, structuredClone(recorded));
    if (config["provider"] === "openai") config["_connection"] = snapshot.hostConnection(hostBaseUrl);
    return;
  }
  attach(snapshot, config);
}

/**
 * Record the provider's snapshot connection on one mutable config without a host key. An `azure`
 * config may get its `base_url` from the saved login.
 */
function attach(snapshot: ConnectionSnapshot, config: AgentConfig): void {
  const provider = config["provider"];
  if (typeof provider !== "string" || !Object.hasOwn(snapshot.connections, provider)) return;
  let connection = validateConnection(snapshot.connections[provider], provider);
  if (provider === "azure" && connection.source === "store") {
    const baseUrl = config["base_url"];
    if (baseUrl === undefined || baseUrl === null) {
      config["base_url"] = connection.endpoint;
    } else if (azureResourceEndpoint(baseUrl as string) !== azureResourceEndpoint(connection.endpoint as string)) {
      // The saved key belongs to its own resource; another one reads AZURE_OPENAI_API_KEY as before.
      connection = structuredClone(ENVIRONMENT_CONNECTION);
    }
  }
  config["_connection"] = connection;
}

/**
 * Return the nonsecret host settings recorded beside `HOST_KEY_MARKER`: `organization` and
 * `project` when set, and the sorted header names under `HEADER_NAMES_KEY` when there are headers.
 * The host's key and header values are ignored.
 */
function hostSettingsRecord(hostSettings: HostConnection | null): Record<string, unknown> {
  const recorded: Record<string, unknown> = {};
  if (hostSettings === null) return recorded;
  if (hostSettings.organization !== null) recorded["organization"] = hostSettings.organization;
  if (hostSettings.project !== null) recorded["project"] = hostSettings.project;
  const names = Object.keys(hostSettings.headers ?? {});
  if (names.length > 0) recorded[HEADER_NAMES_KEY] = names.sort(compareCodeUnits);
  return recorded;
}

/**
 * A recorded selection that binds the connection of a config resolved later. Instances are frozen.
 *
 * `snapshot` holds only the recorded providers' saved models and connections; `hostKeyProvider`
 * is the provider whose agents use the host key (`null` when the selection names none);
 * `hostBaseUrl` is where the host key is sent, if the host gave it; `hostSettings` holds the
 * nonsecret settings sent with the host key: `organization`, `project` and `HEADER_NAMES_KEY`,
 * each when set.
 */
export class ConnectionSelection {
  readonly snapshot: ConnectionSnapshot;
  readonly hostKeyProvider: string | null;
  readonly hostBaseUrl: string | null;
  readonly hostSettings: Readonly<Record<string, unknown>>;

  constructor(fields: {
    snapshot: ConnectionSnapshot;
    hostKeyProvider: string | null;
    hostBaseUrl: string | null;
    hostSettings: Readonly<Record<string, unknown>>;
  }) {
    this.snapshot = fields.snapshot;
    this.hostKeyProvider = fields.hostKeyProvider;
    this.hostBaseUrl = fields.hostBaseUrl;
    this.hostSettings = Object.freeze(structuredClone(fields.hostSettings));
    Object.freeze(this);
  }

  /**
   * Return `config` with its connection bound as `ConnectionSnapshot.bind` binds it.
   *
   * `config` is one agent's resolved config of yian values with its `provider` set (converting
   * host values is the host entry points' job); it is not mutated. The new config is marked for
   * the host key with its base_url and settings when its provider is the host key's, else it has
   * the recorded connection of its provider.
   */
  bind(config: Readonly<AgentConfig>): AgentConfig {
    const result = structuredClone(config) as AgentConfig;
    bindOne(this.snapshot, result, this.hostKeyProvider, this.hostBaseUrl, this.hostSettings);
    return result;
  }
}

/** The JSON record of a connection selection, as `recordSelection` writes it into a run log. */
export interface SelectionRecord {
  defaults: Defaults;
  provider_models: Record<string, string>;
  connections: Record<string, Connection>;
  api_endpoint: string;
  stray_model: boolean;
  host: Record<string, unknown> | null;
}

/**
 * Return the JSON record of a selection, limited to the given providers.
 *
 * Only the given providers' saved models and connections are recorded (`providers: null` records
 * every one); the defaults only when their provider is one of them; the OpenAI endpoint only when
 * OpenAI is one of them (else the built-in one); and the host key's provider, endpoint and
 * settings only when it is one of them. Of `hostSettings`, only the organization, project and
 * header names are recorded: the record never holds a key or header value.
 */
export function recordSelection(
  snapshot: ConnectionSnapshot,
  options: {
    providers: Iterable<string> | null;
    hostKeyProvider?: string | null;
    hostBaseUrl?: string | null;
    hostSettings?: HostConnection | null;
  },
): SelectionRecord {
  const allowed = options.providers === null ? null : new Set(options.providers);
  const reachable = (provider: unknown): boolean =>
    typeof provider === "string" && (allowed === null || allowed.has(provider));
  const hostKeyProvider = options.hostKeyProvider ?? null;
  let host: Record<string, unknown> | null = null;
  if (reachable(hostKeyProvider)) {
    const settings = hostSettingsRecord(options.hostSettings ?? null);
    host = { provider: hostKeyProvider };
    if (options.hostBaseUrl !== undefined && options.hostBaseUrl !== null) host["base_url"] = options.hostBaseUrl;
    for (const name of ["organization", "project"]) {
      if (Object.hasOwn(settings, name)) host[name] = settings[name];
    }
    if (Object.hasOwn(settings, HEADER_NAMES_KEY)) host["header_names"] = settings[HEADER_NAMES_KEY];
  }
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
    host,
  };
}

/**
 * Validate a `recordSelection` record and return the selection it holds, sharing no value with
 * `record`.
 *
 * Throws `RangeError` if the record does not have the recorded shape, names an unsupported
 * provider, or holds an invalid connection, endpoint or host setting. Errors never echo values.
 */
export function restoreSelection(record: unknown): ConnectionSelection {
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
function restore(record: unknown): ConnectionSelection {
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
  const snapshot = new ConnectionSnapshot({
    defaults: defaults as Defaults,
    providerModels: models as Record<string, string>,
    connections: connections as unknown as Record<string, Connection>,
    apiEndpoint,
    strayModel: record["stray_model"],
  });
  // The OpenAI host connection is the one use of the endpoint; check it the same way.
  snapshot.hostConnection();
  const host = record["host"];
  if (host === null) {
    return new ConnectionSelection({ snapshot, hostKeyProvider: null, hostBaseUrl: null, hostSettings: {} });
  }
  if (
    !isRecord(host) ||
    !Object.hasOwn(host, "provider") ||
    !Object.keys(host).every((key) => HOST_RECORD_FIELDS.has(key))
  ) {
    throw new YianRangeError("host fields");
  }
  const provider = supported(host["provider"], "host provider");
  const baseUrl = Object.hasOwn(host, "base_url") ? host["base_url"] : null;
  if (baseUrl !== null) {
    validateBaseUrl(baseUrl);
  } else if (provider === "azure") {
    // An Azure key names no resource of its own; the host always gives its endpoint.
    throw new YianRangeError("an azure host key needs its base_url");
  }
  const settings: Record<string, unknown> = {};
  for (const name of ["organization", "project"]) {
    if (Object.hasOwn(host, name)) {
      if (provider !== "openai") throw new YianRangeError(`host ${name} applies only to provider openai`);
      settings[name] = validateOrganization(host[name], name);
    }
  }
  if (Object.hasOwn(host, "header_names")) {
    settings[HEADER_NAMES_KEY] = validateHeaderNames(host["header_names"], provider);
  }
  return new ConnectionSelection({
    snapshot,
    hostKeyProvider: provider,
    hostBaseUrl: baseUrl as string | null,
    hostSettings: settings,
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
 * else the saved default (`yian config embedding`), else `null`. `store` defaults to the store
 * `env` names.
 *
 * @throws {RangeError} The one in effect isn't `provider/model` on a provider with embeddings.
 * @throws AuthError The store can't be read.
 */
export function defaultEmbedding(options: { env?: Env; store?: AuthStore } = {}): EmbeddingModel | null {
  const { env = processEnv } = options;
  const set = env("YIAN_DEFAULT_EMBEDDING") || null;
  const text = set ?? (options.store ?? new AuthStore(null, { env })).read().defaultEmbedding;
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
export function openaiEndpoint(env: Env = processEnv): string {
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
 * Read saved choices and the environment once, without resolving credentials, and return the
 * snapshot.
 *
 * The default provider is `YIAN_DEFAULT_PROVIDER`, else the saved default, else none. Each saved
 * selection supplies its provider's model; `YIAN_DEFAULT_MODEL` overrides the default provider's.
 * Each keyed provider gets a connection: its saved API-key login (or, for OpenAI, subscription),
 * else its key environment variable. A saved login for a provider this version does not support
 * is skipped unless it is the default. `store` defaults to the store `env` names.
 *
 * Throws `RangeError` if `YIAN_DEFAULT_PROVIDER` or the saved default names an unsupported
 * provider, or a supported provider's saved login is of a kind it cannot use (such as a
 * subscription outside OpenAI, or an Azure login without a valid endpoint). Throws `AuthError` if
 * the store cannot be read.
 */
export function connectionSnapshot(options: { env?: Env; store?: AuthStore } = {}): ConnectionSnapshot {
  const { env = processEnv } = options;
  const store = options.store ?? new AuthStore(null, { env });
  const state = store.read();
  const envProvider = env("YIAN_DEFAULT_PROVIDER") || null;
  const apiEndpoint = openaiEndpoint(env);
  const provider = (envProvider || state.defaultProvider || "").toLowerCase() || null;
  if (envProvider !== null && !isProvider(provider)) {
    throw new YianRangeError(
      `YIAN_DEFAULT_PROVIDER=${reprText(envProvider)} is not a supported provider; ` +
        `set it to one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`,
    );
  }
  const models: Record<string, string> = {};
  const connections: Record<string, Connection> = {};
  for (const selection of state.selections) {
    if (!isProvider(selection.provider)) {
      if (envProvider === null && selection.provider === state.defaultProvider) {
        throw new YianRangeError(
          `The saved default provider ${reprText(selection.provider)} is not supported; ` +
            `run 'yian auth ${selection.provider} --remove'`,
        );
      }
      // A login for a provider this version no longer runs selects nothing.
      continue;
    }
    if (!isUsableLogin(selection)) {
      const name = selection.provider;
      throw new YianRangeError(`The saved ${name} login is invalid; run 'yian auth ${name}' again`);
    }
    models[selection.provider] = selection.model;
    if (selection.provider === "openai") {
      connections[selection.provider] = {
        // `isUsableLogin` refuses an OpenAI login without a credential.
        method: selection.method as Connection["method"],
        source: "store",
        credential_id: selection.credentialId,
        endpoint: selection.method === "subscription" ? SUBSCRIPTION_ENDPOINT : apiEndpoint,
        store_path: store.path,
      };
    } else if (selection.method === "api_key") {
      connections[selection.provider] = {
        method: "api_key",
        source: "store",
        credential_id: selection.credentialId,
        endpoint: selection.endpoint,
        store_path: store.path,
      };
    }
    if (selection.method === "api_key") Object.assign(connections[selection.provider]!, selectionSettings(selection));
  }
  for (const keyed of KEYED) {
    if (keyed !== "openai" && !Object.hasOwn(connections, keyed)) {
      connections[keyed] = structuredClone(ENVIRONMENT_CONNECTION);
    }
  }
  let strayModel = false;
  const envModel = env("YIAN_DEFAULT_MODEL");
  if (envModel) {
    if (provider === null) strayModel = true;
    else models[provider] = envModel;
  }
  if (!Object.hasOwn(connections, "openai")) {
    const key = env("OPENAI_API_KEY");
    connections["openai"] = {
      method: "api_key",
      source: key ? "environment" : "missing",
      credential_id: key ? keyIdentity(key) : null,
      endpoint: apiEndpoint,
      store_path: null,
    };
  }
  const defaults: Defaults = {};
  if (provider !== null) {
    defaults.provider = provider;
    if (Object.hasOwn(models, provider)) defaults.model = models[provider]!;
  }
  const validated = Object.fromEntries(
    Object.entries(connections).map(([name, value]) => [name, validateConnection(value, name)]),
  );
  return new ConnectionSnapshot({ defaults, providerModels: models, connections: validated, apiEndpoint, strayModel });
}

/**
 * Return the connection fields that record a saved API-key login's settings: `organization` and
 * `project` when set, and the sorted `header_names` when the login has headers; never a header
 * value.
 */
function selectionSettings(selection: ProviderSelection): Partial<Connection> {
  const settings: Partial<Connection> = {};
  if (selection.organization !== null) settings.organization = selection.organization;
  if (selection.project !== null) settings.project = selection.project;
  if (selection.headerNames.length > 0) settings.header_names = [...selection.headerNames].sort(compareCodeUnits);
  return settings;
}

/**
 * Validate the exact nonsecret metadata schema before use or replay, and return a deep copy of
 * `value`.
 *
 * An OpenAI connection records its endpoint and may be a subscription, a host key, or a missing
 * or legacy environment key. Another keyed provider's connection is an API key, either a saved
 * login (`store`, pinned by credential id and store path, with the resource endpoint for `azure`)
 * or the provider's key environment variable (`environment`, unpinned). A saved API-key login may
 * also record the settings saved with it: `organization` and `project` (`openai` only) and the
 * sorted `header_names`. `provider`, the provider of the config that carries it, defaults to
 * `"openai"`.
 *
 * Throws `RangeError` if the metadata does not fit the schema for `provider`, or `provider` takes
 * no connection. Errors never echo values.
 */
export function validateConnection(value: unknown, provider: unknown = "openai"): Connection {
  if (typeof provider !== "string" || !KEYED.has(provider)) {
    const name = isProvider(provider) ? `provider ${provider}` : "an unsupported provider";
    throw new YianRangeError(`Internal connection metadata is not used for ${name}`);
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
    !["store", "environment", "missing", "legacy_environment", "host"].includes(source as string)
  ) {
    throw new YianRangeError("Invalid internal connection method or source");
  }
  if (typeof value["endpoint"] !== "string") throw new YianRangeError("Invalid internal connection endpoint");
  try {
    validateEndpoint(value["endpoint"]);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    throw new YianRangeError(
      "Connection endpoint must be an https URL (http only for localhost, 127.0.0.1 and ::1) " +
        "without credentials, query, or fragment",
    );
  }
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
  if (Object.hasOwn(value, "header_names")) {
    rethrowRange(() => validateHeaderNames(value["header_names"], provider), "Invalid internal connection header_names");
  }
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
 * Validate a non-OpenAI keyed provider's connection fields and return a deep copy of `value`.
 *
 * Throws `RangeError` if the method, source, identity, or endpoint is invalid.
 */
function validateKeyedConnection(value: Readonly<Record<string, unknown>>, provider: string): Connection {
  if (value["method"] !== "api_key" || (value["source"] !== "store" && value["source"] !== "environment")) {
    throw new YianRangeError("Invalid internal connection method or source");
  }
  const identity = value["credential_id"];
  const path = value["store_path"];
  const endpoint = value["endpoint"];
  if (value["source"] === "environment") {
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
 * Validate a recorded `HEADER_NAMES_KEY` value, the sorted names of host headers, and return a
 * copy of it. `provider` is the provider of the config that carries it.
 *
 * Throws `RangeError` if `value` is not a non-empty sorted list of distinct (ignoring case) header
 * names that `provider` may be sent; errors name only the key.
 */
export function validateHeaderNames(value: unknown, provider: unknown): string[] {
  const invalid = new YianRangeError(`Invalid internal ${HEADER_NAMES_KEY}`);
  if (!isList(value) || value.length === 0) throw invalid;
  // `for...of` visits a hole as `undefined`, so a sparse list fails too.
  for (const name of value) if (typeof name !== "string") throw invalid;
  const names = value as string[];
  const sorted = [...names].sort(compareCodeUnits);
  if (sorted.some((name, index) => name !== names[index])) throw invalid;
  if (new Set(names.map((name) => name.toLowerCase())).size !== names.length) throw invalid;
  for (const name of names) {
    rethrowRange(
      () => validateHeaderName(name, typeof provider === "string" ? provider : null),
      invalid.message,
    );
  }
  return [...names];
}

/**
 * Require a marked config's headers to have exactly its recorded header names.
 *
 * `raw` is the config with `HOST_KEY_MARKER` already removed; `names` the recorded header names,
 * empty when none were recorded. Throws `AuthError` if the header names differ, ignoring case; the
 * message names the missing and unexpected header names, never a value.
 */
function checkHostHeaders(raw: Readonly<AgentConfig>, names: readonly string[]): void {
  const value = raw["headers"];
  const headers = value === null || value === undefined ? {} : value;
  // `LLMConfig` names the malformed field.
  if (!isRecord(headers)) return;
  const diff = headerNameDiff(names, Object.keys(headers));
  if (diff === null) return;
  if (Object.keys(headers).length === 0) {
    const expected = byLowerCase(names);
    const listed = [...expected.keys()].sort(compareCodeUnits).map((name) => expected.get(name)!);
    throw new AuthError(
      `This run's ${messageText(raw["provider"])} connection headers ${listed.join(", ")} came from the host's ` +
        "llmConfig.headers and are not recorded; pass them to advance as headers, with apiKey",
    );
  }
  throw new AuthError(`llm_config.headers must have the header names this run recorded for the host key: ${diff}`);
}

/** Return `value` as a message shows it for a provider: `null` and `undefined` as `None`. */
function messageText(value: unknown): string {
  return value === null || value === undefined ? "None" : String(value);
}

/** Say that this run's host key for `provider` is not recorded, and how to pass it again. */
function hostKeyMissing(provider: unknown): string {
  return (
    `This run's ${messageText(provider)} API key came from the host's llmConfig.api_key and is not ` +
    "recorded; pass it to advance as apiKey"
  );
}

/** Return `names` keyed by their lowercase form; a later name wins a clash. */
function byLowerCase(names: Iterable<string>): Map<string, string> {
  return new Map(Array.from(names, (name): [string, string] => [name.toLowerCase(), name]));
}

/**
 * Describe how the given header names differ from the expected ones, ignoring case.
 *
 * Returns `"missing A, B; not recorded C"` (either part only when the other is empty), names
 * sorted ignoring case; `null` when the names match.
 */
export function headerNameDiff(expected: Iterable<string>, given: Iterable<string>): string | null {
  const expectedNames = byLowerCase(expected);
  const givenNames = byLowerCase(given);
  const missing = [...expectedNames.keys()]
    .sort(compareCodeUnits)
    .filter((name) => !givenNames.has(name))
    .map((name) => expectedNames.get(name)!);
  const extra = [...givenNames.keys()]
    .sort(compareCodeUnits)
    .filter((name) => !expectedNames.has(name))
    .map((name) => givenNames.get(name)!);
  const details: string[] = [];
  if (missing.length > 0) details.push(`missing ${missing.join(", ")}`);
  if (extra.length > 0) details.push(`not recorded ${extra.join(", ")}`);
  return details.length > 0 ? details.join("; ") : null;
}

/** Return `config`'s set fields as a new record, its key and header values included. */
function setFields(config: LLMConfig): AgentConfig {
  const raw: AgentConfig = Object.fromEntries(Object.entries(config.dump()).filter(([, value]) => value !== null));
  // Dumps leave the key and header values out; carry them across explicitly.
  if (config.apiKey !== null) raw["api_key"] = config.apiKey;
  if (config.headers !== null) raw["headers"] = { ...config.headers };
  return raw;
}

/** Remove `key` from `raw` and return its value; `undefined` when absent. */
function pop(raw: AgentConfig, key: string): unknown {
  const value = raw[key];
  delete raw[key];
  return value;
}

/**
 * Validate public fields separately from host-owned connection metadata, and return the validated
 * fields with the pinned connection, if any.
 *
 * `config` holds yian values (ints as `bigint`, as YAML and run records give them); host configs go
 * through `fromHost` at the host entry points (`runFlow`, the factory). A config marked
 * with `HOST_KEY_MARKER` needs its `api_key`, and `headers` with exactly the recorded
 * `HEADER_NAMES_KEY` names (none when absent), compared without case; both are popped from the
 * validated fields. `config` is not mutated.
 *
 * Throws `AuthError` if the config carries `HOST_KEY_MARKER` but no `api_key`, or its headers do
 * not have the recorded names. Throws `RangeError` if a public field or the metadata is invalid,
 * the header names are malformed or appear without the marker, an OpenAI `base_url` differs from
 * the endpoint of its pinned host connection, or an Azure `base_url` names another resource than
 * its saved login.
 */
export function splitModelConfig(config: Readonly<AgentConfig> | LLMConfig): [LLMConfig, Connection | null] {
  const raw = config instanceof LLMConfig ? setFields(config) : Object.fromEntries(Object.entries(config));
  const recordedNames = pop(raw, HEADER_NAMES_KEY) ?? null;
  const headerNames = recordedNames === null ? null : validateHeaderNames(recordedNames, raw["provider"]);
  const marker = pop(raw, HOST_KEY_MARKER);
  if (marker !== undefined) {
    if (marker !== true) throw new YianRangeError("Invalid internal host key marker");
    if (raw["api_key"] === undefined || raw["api_key"] === null) throw new AuthError(hostKeyMissing(raw["provider"]));
    checkHostHeaders(raw, headerNames ?? []);
  } else if (headerNames !== null) {
    throw new YianRangeError(`Internal ${HEADER_NAMES_KEY} needs the host key marker`);
  }
  const metadata = pop(raw, "_connection") ?? null;
  const validated = new LLMConfig(raw);
  if (metadata === null) return [validated, null];
  const connection = validateConnection(metadata, validated.provider);
  if (
    validated.provider === "azure" &&
    validated.baseUrl !== null &&
    connection.source === "store" &&
    // `validateConnection` requires a saved Azure login to record its endpoint as a string.
    azureResourceEndpoint(validated.baseUrl) !== azureResourceEndpoint(connection.endpoint as string)
  ) {
    // The saved key belongs to one resource; never send it to another.
    throw new YianRangeError("llm_config.base_url names another Azure resource than its saved login");
  }
  if (
    validated.provider === "openai" &&
    validated.baseUrl !== null &&
    (connection.source !== "host" || connection.endpoint !== validated.baseUrl)
  ) {
    // A base_url serves only the host key; it must match the pinned route.
    throw new YianRangeError("llm_config.base_url must match its host connection endpoint");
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
 * Throws `AuthError` if the config carries `HOST_KEY_MARKER` but no `api_key`. Throws `RangeError`
 * if a field is invalid, the connection rejects a set field, an `azure` config has no `base_url`,
 * or the provider's block does not fit the API the call actually reaches (e.g. an `openai` block
 * with `temperature` on a ChatGPT subscription connection, or any block on a model routed to the
 * Responses API, `responsesBlockError`).
 */
export function checkModelConfig(config: Readonly<AgentConfig> | LLMConfig): [LLMConfig, Connection | null] {
  const [validated, connection] = splitModelConfig(config);
  if (validated.provider === "azure" && validated.baseUrl === null) throw new YianRangeError(AZURE_NEEDS_BASE_URL);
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
 * Its fields and connection are checked first and an Azure config needs a `base_url`; a config that
 * passes those was refused for its block alone. Never throws for a refused config.
 */
export function refusedBlock(config: Readonly<AgentConfig>): string {
  let validated: LLMConfig;
  try {
    [validated] = splitModelConfig(config);
  } catch (error) {
    // What `splitModelConfig` throws for a refused config; anything else is a bug to surface.
    if (error instanceof RangeError || error instanceof AuthError) return "";
    throw error;
  }
  if (validated.provider === null || (validated.provider === "azure" && validated.baseUrl === null)) return "";
  return `.${validated.provider}`;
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
  const schema = blockSchema(provider, connection, validated.apiKey);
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
 * config with a model and a pinned connection, or a non-OpenAI config with a provider and model
 * that needs no snapshot connection (keyless, or with its own `api_key`), returns without reading
 * the snapshot. Otherwise an OpenAI config with an `api_key` gets a `host` connection, and any
 * other keyed config gets its provider's connection as `ConnectionSnapshot.bind` attaches it,
 * including an Azure login's endpoint as `base_url`. The snapshot is `snapshot`, else one read
 * from `env` then.
 *
 * Throws `RangeError` if no layer sets the provider or its model, or a saved login is invalid
 * (and as `splitModelConfig` does). Throws `AuthError` if the credential store cannot be read.
 */
export function resolveModelConfig(
  config: Readonly<AgentConfig> | LLMConfig,
  options: { snapshot?: ConnectionSnapshot; env?: Env } = {},
): AgentConfig {
  const [validated, metadata] = splitModelConfig(config);
  const raw = setFields(validated);
  if (metadata !== null && validated.model) {
    raw["_connection"] = metadata;
    return raw;
  }
  if (
    validated.provider !== "openai" &&
    validated.provider &&
    validated.model &&
    (!KEYED.has(validated.provider) || validated.apiKey !== null)
  ) {
    return raw;
  }
  const snapshot = options.snapshot ?? connectionSnapshot({ env: options.env });
  const provider = validated.provider || snapshot.defaults.provider || null;
  const saved = provider !== null && Object.hasOwn(snapshot.providerModels, provider) ? snapshot.providerModels[provider] : null;
  const model = validated.model || saved || null;
  if (provider === null || model === null) {
    throw new YianRangeError(missingModelMessage(null, provider, { strayModel: snapshot.strayModel }));
  }
  raw["provider"] = provider;
  raw["model"] = model;
  if (metadata !== null) {
    raw["_connection"] = metadata;
  } else if (provider === "openai" && validated.apiKey !== null) {
    raw["_connection"] = snapshot.hostConnection(validated.baseUrl);
  } else if (validated.apiKey === null) {
    attach(snapshot, raw);
  }
  return raw;
}

/**
 * Pin an old record to its original route without I/O, and return the pinned copy; `config` is
 * not mutated.
 *
 * An old OpenAI record gets its legacy environment API-key route. Another keyed provider's record,
 * unless its key came from the host, gets the environment connection: those records always read the
 * provider's key variable.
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
  if (provider === "openai" && result["_connection"] === undefined) {
    result["_connection"] = {
      method: "api_key",
      source: "legacy_environment",
      credential_id: null,
      endpoint: OPENAI_API_ENDPOINT,
      store_path: null,
    };
  } else if (
    typeof provider === "string" &&
    KEYED.has(provider) &&
    result["_connection"] === undefined &&
    result[HOST_KEY_MARKER] === undefined
  ) {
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
 * Check that the saved OpenAI API-key login `selection` was made for `endpoint`, where a call with
 * its key goes, so a key checked against a gateway is never sent to OpenAI's API, or the reverse.
 * Endpoints compare by scheme, host, port and path, trailing slashes aside.
 *
 * @throws {AuthError} The login was made for another endpoint, or doesn't record one (it was
 *   saved before logins did).
 */
export function checkLoginEndpoint(selection: ProviderSelection, endpoint: string): void {
  if (selection.endpoint === null) {
    throw new AuthError(
      "The saved OpenAI API-key login doesn't record its endpoint; run 'yian auth openai' again and start a new run",
    );
  }
  const key = (url: string) => {
    try {
      const { origin, pathname } = new URL(url);
      return origin + pathname.replace(/\/+$/, "");
    } catch {
      return null;
    }
  };
  const saved = key(selection.endpoint);
  if (saved === null || saved !== key(endpoint)) {
    throw new AuthError(
      "The saved OpenAI API-key login was made for another endpoint than this run's OPENAI_BASE_URL " +
        "(unset is OpenAI's API); set OPENAI_BASE_URL to the endpoint 'yian auth' lists for it, or run " +
        "'yian auth openai' again, and start a new run",
    );
  }
}

/**
 * Resolve fresh credentials while enforcing the recorded connection identity.
 *
 * A `store` connection resolves the saved login it was pinned to, so a later login or removal
 * fails instead of switching accounts; an API key comes with the header values saved beside it,
 * and an OpenAI one only for the endpoint its login was made for (`checkLoginEndpoint`).
 * `refresh` renews an expiring OpenAI subscription and defaults to `OpenAIAuth`'s; other providers
 * get none. OpenAI also resolves its environment key, checking that it is the recorded one. Another
 * provider's `environment` connection resolves nothing here: its client reads the key variable
 * itself. `provider` is the provider of the config that carries `connection`; `signal` and
 * `scheduler` go to the store and the default refresh.
 *
 * Rejects with `AuthError` if the pinned login changed, was removed, or cannot be read, a saved
 * OpenAI key's login was made for another endpoint, or an OpenAI key is missing or changed; with
 * `RangeError` if the metadata is invalid for `provider`, or it is a non-OpenAI `environment`
 * connection.
 */
export async function connectionCredentials(
  connection: unknown,
  provider = "openai",
  options: {
    env?: Env;
    refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials>;
    signal?: AbortSignal;
    scheduler?: Scheduler;
  } = {},
): Promise<Credentials> {
  const { env = processEnv, refresh, signal, scheduler } = options;
  const checked = validateConnection(connection, provider);
  if (checked.source === "store") {
    let credentials: Credentials;
    let login: ProviderSelection | null = null;
    try {
      // `validateConnection` requires a saved login's credential id and absolute store path.
      const store = new AuthStore(checked.store_path, { env, signal, scheduler });
      credentials = await store.credentials(provider, checked.credential_id!, {
        refresh:
          provider === "openai"
            ? (refresh ?? ((current) => new OpenAIAuth({ signal, scheduler }).refresh(current)))
            : undefined,
      });
      if (provider === "openai" && checked.method === "api_key") {
        // The pinned login's endpoint never changes; a login saved since is another one.
        login = store.selection(provider);
        if (login?.credentialId !== checked.credential_id) throw new AuthError("The saved connection changed");
      }
    } catch (error) {
      // A storage error names the file and its fix; logging in again would read the same file.
      if (error instanceof AuthError && !(error instanceof StorageError)) {
        throw new AuthError(`${error.message}. Run 'yian auth ${provider}' and start a new run`, {
          cause: error,
          status: error.status ?? undefined,
        });
      }
      throw error;
    }
    if (credentials.method !== checked.method) {
      throw new AuthError(`The saved connection method changed; run 'yian auth ${provider}' and start a new run`);
    }
    // `validateConnection` requires an OpenAI connection's endpoint.
    if (login !== null) checkLoginEndpoint(login, checked.endpoint!);
    return credentials;
  }
  if (provider !== "openai") throw new YianRangeError(`An environment connection for ${provider} is read by its client`);
  if (checked.source === "host") throw new AuthError(hostKeyMissing("openai"));
  if (checked.source === "missing") {
    throw new AuthError(
      "No OpenAI connection was selected; run 'yian auth openai' or set OPENAI_API_KEY before starting a new run",
    );
  }
  const key = env("OPENAI_API_KEY");
  if (!key) {
    throw new AuthError("This run needs its OpenAI API key in OPENAI_API_KEY; use 'yian auth openai' for a new run");
  }
  if (checked.source === "environment" && keyIdentity(key) !== checked.credential_id) {
    throw new AuthError("The OpenAI environment API key changed since this run started; start a new run");
  }
  return new ApiKeyCredentials(key);
}

/**
 * Return every credential the model call built from `config` may send: the distinct plain
 * credentials in first-seen order, possibly none. Never throws.
 *
 * `config` is an `LLMConfig` or a record of yian values; `null` and `undefined` resolve like `{}`.
 * A config `api_key` is sent in place of any saved login or key variable, and the config's
 * `headers` values are listed whenever given. Otherwise a `store` connection sends its provider's
 * saved login, read without refresh: its key and saved header values, or its subscription tokens
 * and account id, expired ones too. Otherwise (an `environment` or `legacy_environment`
 * connection, or none) the client reads the first set variable of `apiKeyEnvNames` (for Google,
 * `GOOGLE_API_KEY` then `GEMINI_API_KEY`). `AZURE_OPENAI_AD_TOKEN` is listed for `azure`
 * whenever set. For `ollama`, a non-empty `OLLAMA_BASE_URL` whose userinfo has a non-empty user
 * lists the Basic auth password and token the route sends (`splitOllamaBaseUrl`); a malformed
 * value lists nothing. A config without connection metadata is resolved first, as the factory
 * does. Each step is guarded, so a failing one still leaves the others' credentials. Every header
 * value is listed however short, so a value such as `prod` is scrubbed wherever it appears.
 */
export function callCredentials(config: unknown, options: { env?: Env } = {}): readonly string[] {
  const { env = processEnv } = options;
  const found: string[] = [];
  const value = config ?? {};
  let provider: unknown = null;
  let hostKey: string | null = null;
  let connection: unknown = null;
  let headers: unknown = null;
  try {
    let key: unknown = null;
    if (value instanceof LLMConfig) {
      [provider, key, headers] = [value.provider, value.apiKey, value.headers];
    } else if (isRecord(value)) {
      [provider, key] = [value["provider"] ?? null, value["api_key"]];
      [connection, headers] = [value["_connection"] ?? null, value["headers"]];
    }
    if (typeof key === "string" && key) {
      found.push(key);
      hostKey = key;
    }
  } catch {}
  try {
    if (isRecord(headers)) {
      for (const header of Object.values(headers)) if (typeof header === "string" && header) found.push(header);
    }
  } catch {}
  if (connection === null && (hostKey === null || provider === null)) {
    try {
      if (value instanceof LLMConfig || isRecord(value)) {
        const resolved = resolveModelConfig(value, { env });
        [provider, connection] = [resolved["provider"] ?? null, resolved["_connection"] ?? null];
      }
    } catch {}
  }
  if (typeof provider !== "string") return [...new Set(found)];
  const name = provider.toLowerCase();
  if (hostKey === null) {
    try {
      const source = isRecord(connection) ? connection["source"] : connection === null ? null : undefined;
      if (source === "store" && isRecord(connection)) {
        // A store connection without `store_path` adds nothing, and `AuthStore` takes only a
        // string or null path.
        const path = Object.hasOwn(connection, "store_path") ? connection["store_path"] : undefined;
        if (typeof path === "string" || path === null) found.push(...new AuthStore(path, { env }).savedSecrets(name));
      } else if (source === null || source === "environment" || source === "legacy_environment") {
        for (const variable of apiKeyEnvNames(name)) {
          const key = env(variable);
          if (key) {
            found.push(key);
            break;
          }
        }
      }
    } catch {}
  }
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
 * throws.
 *
 * `sent` is what the route's auth reported sending; `env` is read only through `callCredentials`.
 */
export function scrubCallCredentials<T>(
  error: T,
  config: unknown,
  options: { env?: Env; sent?: Iterable<string> } = {},
): T {
  try {
    const keys = [...callCredentials(config, options)];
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
function keyedEndpoint(provider: string, env: Env): string {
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
function checkedUrl(variable: string, check: () => string): string {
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
 * Return the keyless environment connection of `provider` read from `variable`'s URL, set or not,
 * as `[endpoint, url]`: `url` as written, credentials included, else the built-in one. Ollama's
 * URL is read as `splitOllamaBaseUrl` reads it, and its credentials leave the endpoint; with a
 * user name or password, it must use https or go to loopback. Throws `RangeError` naming the
 * variable, never its value, if the URL is invalid.
 */
function keylessEndpoint(provider: string, variable: string, env: Env): [endpoint: string, url: string] {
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
  for (const { variable, provider, method } of ENV_CONNECTION_VARIABLES) {
    const name = `env:${variable}`;
    // Refused rather than one read overwriting another.
    if (seen.has(name)) throw new Error(`Two environment connections are read from ${variable}`);
    seen.add(name);
    const secret = method === "none" ? null : env(variable) || null;
    if (method === "none" ? keyed.has(provider) : secret === null) continue;
    if (method === "api_key") keyed.add(provider);
    try {
      const [endpoint, hashed] =
        secret === null ? keylessEndpoint(provider, variable, env) : [keyedEndpoint(provider, env), secret];
      const id = envConnectionId(variable, endpoint, hashed);
      const fields = { organization: null, project: null, headerNames: Object.freeze([]), model: null };
      connections.set(name, Object.freeze({ name, id, provider, method, endpoint, ...fields }));
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      refused.set(name, `The environment connection ${name} can't be used: ${error.message}`);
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
