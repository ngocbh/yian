/**
 * Build the chat model an `llm_config` selects: the route (where requests go and how they
 * authenticate) and the wire protocol, from the validated config and its pinned connection. An
 * embedding model's `/embeddings` client resolves its credentials the same way.
 *
 * Routes are data: one small builder per provider family returns a `RouteModel`; there is no
 * plugin loading and no SDK. A route's endpoint, key and headers all come from one connection, saved or
 * the environment's, through one read (`connectionCredentials`), so a key goes only to its own endpoint.
 * The environment is read only through the injected `env` (default `processEnv`), at build: what
 * `connection.ts` reads for the snapshot and credentials, and `OPENAI_API_VERSION` for Azure, whose
 * empty value counts as unset.
 */

import { type Env, processEnv } from "../defaults.ts";
import {
  type Auth,
  BasicAuth,
  BearerAuth,
  ExtraHeadersAuth,
  HeaderKeyAuth,
  NoAuth,
  SubscriptionAuth,
} from "../llm/auth.ts";
import { modelProfile } from "../llm/capabilities.ts";
import { type Embed, type Embedder, type EmbeddingModel, openaiEmbeddings } from "../llm/embeddings.ts";
import type { ChatModel, StructuredOutput } from "../llm/events.ts";
import { RouteModel, type WireProtocol } from "../llm/executor.ts";
import type { ReplayDegradedReason } from "../llm/messages.ts";
import { AnthropicMessages, PROTOCOL as ANTHROPIC_MESSAGES } from "../llm/protocols/anthropic_messages.ts";
import { Gemini, PROTOCOL as GEMINI } from "../llm/protocols/gemini.ts";
import { OllamaChat, PROTOCOL as OLLAMA_CHAT } from "../llm/protocols/ollama_chat.ts";
import { OpenAIChat, PROTOCOL as OPENAI_CHAT } from "../llm/protocols/openai_chat.ts";
import { OpenAIResponses, PROTOCOL as OPENAI_RESPONSES } from "../llm/protocols/openai_responses.ts";
import { Route } from "../llm/route.ts";
import type { StructuredTarget } from "../llm/structured.ts";
import { type Scheduler, type Send, warn } from "../platform.ts";
import { YianRangeError } from "../typesys/errors.ts";
import type { JsonObject } from "../typesys/json.ts";
import { fromHost } from "../typesys/values.ts";
import { AZURE_AD_TOKEN_ENV, PROVIDER_API_KEY_ENV } from "./api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  OAuthCredentials,
} from "./auth/common.ts";
import { ConnectionStore } from "./auth/store.ts";
import { azureResourceEndpoint, credentialFieldError, LLMConfig } from "./config.ts";
import {
  checkEmbeddingProvider,
  checkModelConfig,
  type Connection,
  type ConnectionAccess,
  connectionCredentials,
  type Connections,
  type ConnectionSnapshot,
  connectionsOption,
  connectionStore,
  keyIdentity,
  otherAzureResource,
  resolveModelConfig,
} from "./connection.ts";
import { openaiIdHeaders } from "./connection_settings.ts";
import { ANTHROPIC_VERSION, type ChatApi, sendsToResponses } from "./endpoints.ts";
import { isKnownModel } from "./model_catalog.ts";

/** Providers with a dedicated route. */
export const DEDICATED_PROVIDERS: readonly string[] = Object.freeze([
  "ollama",
  "anthropic",
  "google",
  "azure",
]);

/**
 * Return the non-secret account id replay records carry for `identity` (an API key, a ChatGPT
 * account id or an Azure resource endpoint): the first 16 hex digits of the SHA-256 of its UTF-8
 * bytes.
 */
export function accountHash(identity: string): string {
  return keyIdentity(identity).slice(0, 16);
}

/**
 * Emit `message` through `warn` as a `RuntimeWarning` unless `seen` already holds it, then add it
 * to `seen`.
 */
export function warnOnce(seen: Set<string>, message: string): void {
  if (seen.has(message)) return;
  seen.add(message);
  warn(message, "RuntimeWarning");
}

// The texts the default `onWarning` has emitted, so each shows once per process.
const WARNED = new Set<string>();

/** The provider and model a config selects, its fields checked, and the connection its calls use. */
interface Selection {
  provider: string;
  model: string;
  block: JsonObject;
  /** The API `llm_config.api` names for Azure or a Chat Completions vendor, or `null` when unset. */
  api: ChatApi | null;
  /** The Azure resource endpoint the config names, or `null`. */
  baseUrl: string | null;
  /** The pinned connection, whose settings the calls also send; `null` for Ollama on the environment's. */
  connection: Connection | null;
  /** How the model's structured calls ask for their schema (`structured_output`). */
  structuredOutput: StructuredOutput;
}

/** What a route builder gets: the selection, and what its calls send and where, read together at build. */
interface Resolved extends Selection {
  access: ConnectionAccess;
}

/** What every route passes on: the transport, the clock, the env, the replay observer and `structured_output`. */
interface Wiring {
  env: Env;
  send: Send | undefined;
  scheduler: Scheduler | undefined;
  onReplayDegraded: ((reason: ReplayDegradedReason) => void) | undefined;
  structuredOutput: StructuredOutput;
}

/**
 * Return the model sending `protocol`'s bodies over `route`, with `wiring`'s transport, clock and
 * `structured_output`.
 */
function routeModel(route: Route, protocol: WireProtocol, wiring: Wiring): RouteModel {
  const { send, scheduler, structuredOutput } = wiring;
  return new RouteModel({ route, protocol, send, scheduler, structuredOutput });
}

/**
 * Return the API key or Azure token `access` sends, `null` for none, and its secret header values by name,
 * which go on the auth so the scrub knows them.
 */
function keyOf({ credentials }: ConnectionAccess): { key: string | null; secretHeaders: Record<string, string> } {
  if (!(credentials instanceof ApiKeyCredentials)) return { key: null, secretHeaders: {} };
  return { key: credentials.apiKey, secretHeaders: Object.fromEntries(credentials.headers) };
}

/** Wrap `auth` so it also sends the secret connection headers, when there are any. */
function withHeaders(auth: Auth, headers: Record<string, string>): Auth {
  return Object.keys(headers).length > 0 ? new ExtraHeadersAuth(auth, headers) : auth;
}

/** Build the OpenAI API-key route: Responses with a bearer key. */
function openaiModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { connection, access } = resolved;
  const { key, secretHeaders } = keyOf(access);
  const route = new Route({
    provider: "openai",
    baseUrl: access.endpoint,
    path: "responses",
    auth: withHeaders(new BearerAuth(key!), secretHeaders),
    headers: openaiIdHeaders(connection?.organization, connection?.project),
  });
  const protocol = new OpenAIResponses({
    model: resolved.model,
    provider: "openai",
    account: accountHash(key!),
    block: resolved.block,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Build a Chat Completions vendor's route (xAI, DeepSeek, Qwen, GLM, MiniMax, OpenRouter, vLLM):
 * `chat/completions`, or `responses` for a call `sendsToResponses`, with a bearer key; a keyless vLLM
 * sends `"EMPTY"`.
 */
function vendorModel(provider: string, resolved: Resolved, wiring: Wiring): RouteModel {
  const { model, block, access } = resolved;
  const { key, secretHeaders } = keyOf(access);
  // `checkModelConfig` refused a block on a call to the Responses API.
  const responses = sendsToResponses(resolved.api, model);
  const route = new Route({
    provider,
    baseUrl: access.endpoint,
    path: responses ? "responses" : "chat/completions",
    // A keyless vLLM server ignores the value; sending "EMPTY" keeps today's wire request.
    auth: withHeaders(new BearerAuth(key ?? "EMPTY"), secretHeaders),
  });
  const { onReplayDegraded } = wiring;
  const protocol = responses
    ? new OpenAIResponses({
        model,
        provider,
        // The keyless placeholder names no account.
        account: key === null ? null : accountHash(key),
        onReplayDegraded,
      })
    : new OpenAIChat({ model, provider, block, onReplayDegraded });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the Azure OpenAI route: the deployment's `chat/completions` at the resource endpoint, or
 * `openai/responses` for a call `sendsToResponses`, with `api-version` from `OPENAI_API_VERSION`. A key
 * goes as `api-key`, an AD token as a bearer token.
 *
 * Throws `RangeError` if `OPENAI_API_VERSION` is unset or empty.
 */
function azureModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { model, block, access } = resolved;
  const { key, secretHeaders } = keyOf(access);
  const endpoint = azureResourceEndpoint(access.endpoint);
  // An AD token rotates about hourly while the reasoning stays bound to the resource, so the replay
  // account is then the resource's.
  const [auth, account] = access.adToken
    ? [new BearerAuth(key!), accountHash(endpoint)]
    : [new HeaderKeyAuth("api-key", key!), accountHash(key!)];
  const version = wiring.env("OPENAI_API_VERSION");
  if (!version) {
    throw new YianRangeError(
      "provider azure needs OPENAI_API_VERSION, the Azure OpenAI API version (for example " +
        "2025-03-01-preview)",
    );
  }
  // `checkModelConfig` refused a block on a call to the Responses API.
  const responses = sendsToResponses(resolved.api, model);
  const route = new Route({
    provider: "azure",
    baseUrl: endpoint,
    path: responses
      ? "openai/responses"
      : `openai/deployments/${encodeURIComponent(model)}/chat/completions`,
    query: { "api-version": version },
    auth: withHeaders(auth, secretHeaders),
  });
  const { onReplayDegraded } = wiring;
  const protocol = responses
    ? new OpenAIResponses({ model, provider: "azure", account, onReplayDegraded })
    : new OpenAIChat({ model, provider: "azure", block, onReplayDegraded });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the Anthropic route: `v1/messages` with the key as `x-api-key` and the API version as a
 * route header. The replay account is the key's (thinking replays only to the same account).
 */
function anthropicModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { key, secretHeaders } = keyOf(resolved.access);
  const route = new Route({
    provider: "anthropic",
    baseUrl: resolved.access.endpoint,
    path: "v1/messages",
    auth: withHeaders(new HeaderKeyAuth("x-api-key", key!), secretHeaders),
    headers: { "anthropic-version": ANTHROPIC_VERSION },
  });
  const protocol = new AnthropicMessages({
    model: resolved.model,
    provider: "anthropic",
    account: accountHash(key!),
    block: resolved.block,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Return the Gemini API path that streams `model`, and the id the protocol and its records use.
 *
 * One leading `models/` is dropped, as google-genai does; an id in `tunedModels/` keeps that
 * collection. The rest is percent-encoded, so it stays one path segment.
 */
function geminiPath(model: string): [path: string, id: string] {
  const id = model.startsWith("models/") ? model.slice("models/".length) : model;
  const tuned = id.startsWith("tunedModels/");
  const collection = tuned ? "tunedModels" : "models";
  const name = tuned ? id.slice("tunedModels/".length) : id;
  return [`v1beta/${collection}/${encodeURIComponent(name)}:streamGenerateContent`, id];
}

/**
 * Build the Gemini Developer API route: the model's `streamGenerateContent` with `alt=sse`, under the
 * connection's endpoint (the API root), and the key as `x-goog-api-key`, never in the query.
 */
function googleModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { key, secretHeaders } = keyOf(resolved.access);
  const [path, id] = geminiPath(resolved.model);
  const route = new Route({
    provider: "google",
    baseUrl: resolved.access.endpoint,
    path,
    query: { alt: "sse" },
    auth: withHeaders(new HeaderKeyAuth("x-goog-api-key", key!), secretHeaders),
  });
  const protocol = new Gemini({
    model: id,
    provider: "google",
    block: resolved.block,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the native Ollama route: `api/chat`, with no key. Only the user name and password written in
 * `OLLAMA_BASE_URL` are sent, as Basic auth.
 */
function ollamaModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { endpoint, basic } = resolved.access;
  const route = new Route({
    provider: "ollama",
    baseUrl: endpoint,
    path: "api/chat",
    auth: basic === undefined ? new NoAuth() : new BasicAuth(...basic),
  });
  const protocol = new OllamaChat({
    model: resolved.model,
    provider: "ollama",
    block: resolved.block,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the ChatGPT subscription route: Responses at the connection's endpoint, with tokens `read`
 * again on every request, as they expire.
 */
function subscriptionModel(
  resolved: Resolved,
  wiring: Wiring,
  read: () => Promise<ConnectionAccess>,
): RouteModel {
  // `connectionCredentials` refuses a connection whose method isn't the recorded one.
  const tokens = ({ credentials }: ConnectionAccess) => credentials as OAuthCredentials;
  const route = new Route({
    provider: "openai",
    baseUrl: resolved.access.endpoint,
    path: "responses",
    auth: new SubscriptionAuth(async () => tokens(await read())),
  });
  const protocol = new OpenAIResponses({
    model: resolved.model,
    provider: "openai",
    account: accountHash(tokens(resolved.access).accountId),
    block: resolved.block,
    subscription: true,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Return the provider, model and connection an `llm_config` (a record of host values, or an `LLMConfig`)
 * selects. Unset `provider`/`model` come from one saved and environment selection snapshot (`snapshot`,
 * else one read from `store`, default the one `env` names, and `env`). A recorded connection keeps its
 * pinned method and identity, so a later login never takes its place. `recorded` goes to
 * `resolveModelConfig`. Reads no credential.
 *
 * Throws `RangeError` if `checkModelConfig` rejects the config, or no layer sets the provider or its
 * model; a `TypeCheckError` for a record that holds a non-yian value.
 */
function selectModel(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: { env: Env; store: ConnectionStore | false | undefined; snapshot?: ConnectionSnapshot; recorded?: boolean },
): Selection {
  const values = config instanceof LLMConfig ? config : (fromHost(config, "llm_config") as Record<string, unknown>);
  const [validated, connection] = checkModelConfig(resolveModelConfig(values, options));
  // `resolveModelConfig` sets both or throws.
  const provider = validated.provider!;
  return {
    provider,
    model: validated.model!,
    block: validated.blockFor(provider),
    api: validated.api,
    baseUrl: validated.baseUrl,
    connection,
    structuredOutput: validated.structuredOutput ?? "native",
  };
}

/** Where a model's credentials are read, and how the reads wait: `connectionCredentials`' options. */
interface Reading {
  env: Env;
  store: ConnectionStore | false | undefined;
  signal: AbortSignal | undefined;
  scheduler: Scheduler | undefined;
}

/**
 * Return `selection` with what its calls send and where, read once, together (`connectionCredentials`).
 * A config's `base_url` only says which Azure resource it means: it never moves a key there.
 *
 * Rejects as `connectionCredentials` does, and with `ConnectionFault` if `base_url` names another Azure
 * resource than the environment's, whose key then goes to neither.
 */
async function resolveAccess(selection: Selection, reading: Reading): Promise<Resolved> {
  const { provider, baseUrl, connection } = selection;
  const access = await connectionCredentials(connection, provider, reading);
  // A saved connection's own resource was checked with the config.
  const other = provider === "azure" ? otherAzureResource(baseUrl, access.endpoint) : null;
  if (other !== null) {
    const variable = access.adToken ? AZURE_AD_TOKEN_ENV : PROVIDER_API_KEY_ENV[provider];
    const code = "provider.connection_changed";
    throw new ConnectionFault({ code, connection: `env:${variable}`, provider, message: other });
  }
  return { ...selection, access };
}

/**
 * Resolve an `llm_config` (a record of host values, or an `LLMConfig`) into a ready chat model.
 *
 * The provider, model and connection come from `selectModel`, with the saved connections of `connections`
 * (`connectionStore`), by default of the store `env` names. The connection's credentials, header values and
 * endpoint are read once, at build, so every call of the model sends one key to its own endpoint; only a
 * ChatGPT subscription's tokens are read again on every request. A model outside the provider's known list
 * gets `onWarning("Model '<model>' is not in the known model list for provider '<p>'. Continuing
 * anyway.")` (default: `warn`, once per text per process); the subscription never warns. A
 * Chat Completions vendor's or Azure deployment's call goes to the Responses API when its `api` is
 * `responses`, or, unset, when the model `prefersResponses`. Ollama sends only the credentials
 * written in `OLLAMA_BASE_URL`, never a key.
 *
 * `send` and `scheduler` go to the model's transport (`scheduler` also to the credential store),
 * `signal` to every credential read, `snapshot` and `recorded` to `selectModel`, and
 * `onReplayDegraded` to the protocol.
 *
 * Throws what `selectModel` and `connectionCredentials` throw: `ConnectionFault` if the connection is gone
 * or changed, its environment variables are unset or refused, or `base_url` names another Azure resource
 * than the environment key's; `RangeError` if Azure has no `OPENAI_API_VERSION`; a `TypeError` for
 * `connections` that `connectionStore` refuses.
 */
export async function chatModelFromConfig(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: {
    env?: Env;
    snapshot?: ConnectionSnapshot;
    connections?: Connections;
    send?: Send;
    scheduler?: Scheduler;
    signal?: AbortSignal;
    recorded?: boolean;
    onReplayDegraded?: (reason: ReplayDegradedReason) => void;
    onWarning?: (message: string) => void;
  } = {},
): Promise<RouteModel> {
  const { env = processEnv, snapshot, send, scheduler, signal, recorded, onReplayDegraded } = options;
  const onWarning = options.onWarning ?? ((message: string) => warnOnce(WARNED, message));
  // Resolved once, so a relative path names one store for the build and every request after it.
  const store = connectionStore(options, env);
  const reading: Reading = { env, store, signal, scheduler };
  const resolved = await resolveAccess(selectModel(config, { env, store, snapshot, recorded }), reading);
  const { provider, model, connection } = resolved;
  const wiring: Wiring = { env, send, scheduler, onReplayDegraded, structuredOutput: resolved.structuredOutput };
  if (connection !== null && connection.method === "subscription") {
    return subscriptionModel(resolved, wiring, () => connectionCredentials(connection, provider, reading));
  }
  // After the credential read, so a connection that is gone raises without a warning.
  if (!isKnownModel(provider, model)) {
    onWarning(
      `Model '${model}' is not in the known model list for provider '${provider}'. ` +
        "Continuing anyway.",
    );
  }
  if (provider === "openai") return openaiModel(resolved, wiring);
  if (provider === "azure") return azureModel(resolved, wiring);
  if (provider === "anthropic") return anthropicModel(resolved, wiring);
  if (provider === "google") return googleModel(resolved, wiring);
  if (provider === "ollama") return ollamaModel(resolved, wiring);
  return vendorModel(provider, resolved, wiring);
}

/**
 * Return what `chatModelFromConfig(config)` would build, as structured output reads it
 * (`structuredTarget`), without reading any credential: the provider and model, the wire protocol
 * the route speaks, the Anthropic provider block, whether the route is the ChatGPT subscription,
 * and its `structured_output`.
 *
 * A config with its provider, model and connection (a recorded one) reads nothing; otherwise the
 * gaps come from `connections` and `env`, as `selectModel` fills them.
 *
 * Throws `RangeError` if `checkModelConfig` rejects the config, or no layer sets the provider or
 * its model; a `TypeCheckError` for a record that holds a non-yian value; a `TypeError` for
 * `connections` that `connectionStore` refuses.
 */
export function chatModelTarget(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: { env?: Env; connections?: Connections; recorded?: boolean } = {},
): StructuredTarget {
  const { env = processEnv, recorded } = options;
  const selection = selectModel(config, { env, store: connectionStore(options, env), recorded });
  const { provider, api, connection, structuredOutput } = selection;
  const subscription = connection !== null && connection.method === "subscription";
  const protocol = routeProtocol(provider, selection.model, api, subscription);
  // The Gemini route names the model by its id, without a leading `models/`.
  const model = protocol === GEMINI ? geminiPath(selection.model)[1] : selection.model;
  const block = protocol === ANTHROPIC_MESSAGES ? selection.block : null;
  return { provider, model, protocol, block, subscription, structuredOutput };
}

/**
 * Return whether the model `chatModelFromConfig(config)` would build takes an image part, so a
 * host can refuse an image before it sends one. Only a route whose adapter sends images says
 * true, and a model yian doesn't know says false. Reads no credential, as `chatModelTarget`; whether
 * the call goes to a subscription comes from `connections`, as a run given the same ones decides it.
 *
 * Throws as `chatModelTarget` does.
 */
export function chatModelTakesImages(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: { env?: Env; connections?: Connections } = {},
): boolean {
  const target = chatModelTarget(config, options);
  return target.protocol !== null && modelProfile(target.protocol, target.model).imageInput;
}

/**
 * Return the wire protocol `chatModelFromConfig` builds for `provider` and `model`: Responses for
 * the subscription and the OpenAI API key, each native protocol for its provider, and Chat
 * Completions for Azure and the vendors unless the call `sendsToResponses`.
 */
function routeProtocol(provider: string, model: string, api: ChatApi | null, subscription: boolean): string {
  if (subscription || provider === "openai") return OPENAI_RESPONSES;
  if (provider === "anthropic") return ANTHROPIC_MESSAGES;
  if (provider === "google") return GEMINI;
  if (provider === "ollama") return OLLAMA_CHAT;
  return sendsToResponses(api, model) ? OPENAI_RESPONSES : OPENAI_CHAT;
}

/**
 * Build the embeddings client for `config`, an embedding model on an OpenAI-compatible provider,
 * with the key, endpoint and headers that provider's chat calls would use.
 *
 * The provider and model are both required, never filled from the chat defaults. The connection is the
 * provider's, resolved and read once, at build, as a chat model's (`chatModelFromConfig`), with the saved
 * connections of `connections`; a keyless vLLM sends no auth header. `send` and `scheduler` go to the
 * client, `signal` to the credential read.
 *
 * Throws `RangeError` for a config with a credential field (`credentialFieldError`), a provider
 * outside `OPENAI_COMPATIBLE` or an empty model, before anything is read; `AuthError` for an
 * OpenAI ChatGPT subscription login, which can't embed; and what `selectModel` and
 * `connectionCredentials` throw.
 */
export async function embedderFromConfig(
  config: EmbeddingModel,
  options: {
    env?: Env;
    connections?: Connections;
    send?: Send;
    scheduler?: Scheduler;
    signal?: AbortSignal;
  } = {},
): Promise<Embedder> {
  const refused = credentialFieldError(config);
  if (refused !== null) throw new YianRangeError(refused[1]);
  const { provider, model } = config;
  checkEmbeddingProvider(provider);
  if (typeof model !== "string" || model === "") throw new YianRangeError("an embedding model needs a model name");
  const { env = processEnv, send, scheduler, signal } = options;
  const store = connectionStore(options, env);
  const selection = selectModel({ provider, model }, { env, store });
  if (selection.connection?.method === "subscription") {
    throw new AuthError("a ChatGPT subscription can't embed; sign in with an API key");
  }
  const { access, connection } = await resolveAccess(selection, { env, store, signal, scheduler });
  const { key, secretHeaders } = keyOf(access);
  return openaiEmbeddings({
    provider,
    baseUrl: access.endpoint,
    auth: withHeaders(key === null ? new NoAuth() : new BearerAuth(key), secretHeaders),
    model,
    headers: openaiIdHeaders(connection?.organization, connection?.project),
    send,
    scheduler,
  });
}

/** Each `defaultEmbed` made without `connections`. */
const ENVIRONMENT_EMBEDS = new WeakSet<Embed>();

/**
 * Return the `Embed` that builds a client through `embedderFromConfig` with `env` (default
 * `processEnv`) and `connections` on every call, from that call's provider and model, so each call
 * reads the current saved login; the call's `signal` goes to the build and the requests. `send` and
 * `scheduler` go to each client. Give a run's memories the `connections` the run gets: a run given its
 * own refuses a memory whose embed was made without them (`embedsOnEnvironment`).
 *
 * Throws `TypeError` for `connections` that `connectionStore` refuses.
 */
export function defaultEmbed(
  env: Env = processEnv,
  options: { connections?: Connections; send?: Send; scheduler?: Scheduler } = {},
): Embed {
  const connections = connectionStore(options, env);
  const embed: Embed = async (texts, config) => {
    const { signal } = config;
    // The whole config, so that a credential field beside the model is refused, not dropped.
    const embedder = await embedderFromConfig(config, { ...options, env, ...connectionsOption(connections), signal });
    return embedder(texts, { signal });
  };
  if (connections === undefined) ENVIRONMENT_EMBEDS.add(embed);
  return embed;
}

/** Return whether `embed` is a `defaultEmbed` on the environment's saved connections. */
export function embedsOnEnvironment(embed: Embed | undefined): boolean {
  return embed !== undefined && ENVIRONMENT_EMBEDS.has(embed);
}

/**
 * The run's environment and model builder, supplied to nodes that call models. Tests and the
 * conformance runner pass a builder that returns a `ScriptedModel`.
 */
export interface ModelAccess {
  /** The environment model defaults and credentials are read from. */
  readonly env: Env;
  /** The saved connections a run binds and its models read, `false` for none; absent, the store `env` names. */
  readonly connections?: ConnectionStore | false;
  /**
   * Build the chat model `config` (a record of host values) selects for node `nodeId`; `signal`
   * aborts any credential read the build makes, and the model calls `onReplayDegraded` with the
   * reason each time it leaves out replay state it can't send back.
   */
  createModel(
    config: Readonly<Record<string, unknown>>,
    options: {
      nodeId: string;
      signal: AbortSignal;
      onReplayDegraded?: (reason: ReplayDegradedReason) => void;
    },
  ): ChatModel | Promise<ChatModel>;
  /**
   * Return what the model `createModel(config)` builds gives structured output to read
   * (`structuredTarget`), without building it or reading a credential; when absent, a model is
   * built to read it off. Throws as `createModel` does for a config it refuses.
   */
  structuredTarget?(config: Readonly<Record<string, unknown>>): StructuredTarget;
}

/**
 * Return the model access that builds through `chatModelFromConfig` with `env` (default
 * `processEnv`) and the saved connections of `connections` (`connectionStore`), passing on `signal`
 * and `onReplayDegraded`, and reads structured targets through `chatModelTarget`, taking each config
 * as one a run bound (`recorded`). Without `connections`, the store is the one `env` names when it is
 * first needed, then kept. Each model reads its connection once, when it is built, so an agent start
 * finishes on the key it read: one replaced or removed meanwhile is caught by the next start.
 *
 * Throws `TypeError` for `connections` that `connectionStore` refuses.
 */
export function defaultModelAccess(
  env: Env = processEnv,
  options: { connections?: Connections } = {},
): ModelAccess {
  let store = connectionStore(options, env);
  const connections = () => (store ??= new ConnectionStore(null, { env }));
  return {
    env,
    get connections() {
      return connections();
    },
    createModel: (config, { signal, onReplayDegraded }) =>
      chatModelFromConfig(config, {
        env,
        connections: connections(),
        signal,
        recorded: true,
        onReplayDegraded,
      }),
    structuredTarget: (config) => chatModelTarget(config, { env, connections: connections(), recorded: true }),
  };
}

/**
 * Return the saved connections a host's options give (`connectionStore`): taken once, so a later
 * change of directory can't move a relative path to another store.
 *
 * Throws `TypeError` for connections `connectionStore` refuses, and `RangeError` when the options
 * give `models` too, whose connections would be another choice.
 */
export function givenConnections(
  options: { readonly connections?: Connections; readonly models?: ModelAccess | null },
  env: Env,
): ConnectionStore | false | undefined {
  const store = connectionStore(options, env);
  if (store !== undefined && (options.models ?? null) !== null) {
    throw new YianRangeError(
      "models and connections can't be given together: a model access has its own " +
        "(defaultModelAccess(env, { connections }))",
    );
  }
  return store;
}
