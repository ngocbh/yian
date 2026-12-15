/**
 * Build the chat model an `llm_config` selects: the route (where requests go and how they
 * authenticate) and the wire protocol, from the validated config and the connection it is bound to. An
 * embedding model's `/embeddings` client resolves its credentials the same way.
 *
 * Routes are data: one small builder per provider family returns a `RouteModel`; there is no
 * plugin loading and no SDK. A route's endpoint, key and headers all come from one connection, saved or
 * the environment's, through one read (`connectionCredentials`), so a key goes only to its own endpoint.
 * The environment is read only through the injected `env` (default `processEnv`), at build: what
 * `connection.ts` reads to bind a connection and for its credentials, and `OPENAI_API_VERSION` for an Azure
 * connection saved without an API version, or the environment's; an empty value counts as unset.
 */

import { type Env, processEnv } from "../defaults.ts";
import { reprText } from "../diagnostics.ts";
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
import type { OnReplayDegraded } from "../llm/messages.ts";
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
import {
  ApiKeyCredentials,
  ConnectionFault,
  OAuthCredentials,
} from "./auth/common.ts";
import { ConnectionStore } from "./auth/store.ts";
import { azureResourceEndpoint, credentialFieldError, LLMConfig } from "./config.ts";
import {
  allowedConnections,
  checkEmbeddingProvider,
  checkModelConfig,
  type Connection,
  type ConnectionAccess,
  connectionCredentials,
  type Connections,
  connectionsOption,
  connectionStore,
  type ConnectionView,
  connectionView,
  describedModelConfig,
  missingModelMessage,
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

/** What an `llm_config` says of the model it selects. */
interface Selected {
  provider: string;
  model: string;
  block: JsonObject;
  /** The API `llm_config.api` names for Azure or a Chat Completions vendor, or `null` when unset. */
  api: ChatApi | null;
  /** How the model's structured calls ask for their schema (`structured_output`). */
  structuredOutput: StructuredOutput;
  /** The connection the config is bound to, or `null` for none. */
  connection: Connection | null;
  /** The name it requests one by, or `null` when it names none. */
  requested: string | null;
}

/** A model to build. */
interface Selection extends Selected {
  /**
   * The connection its calls use. Its id is the account replay records carry, as a provider's state goes
   * back only to the connection that gave it.
   */
  connection: Connection;
  requested: string;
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
  onReplayDegraded: OnReplayDegraded | undefined;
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
    headers: openaiIdHeaders(connection.organization, connection.project),
  });
  const protocol = new OpenAIResponses({
    model: resolved.model,
    provider: "openai",
    account: connection.id,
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
  const { model, block, access, connection } = resolved;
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
    ? new OpenAIResponses({ model, provider, account: connection.id, onReplayDegraded })
    : new OpenAIChat({ model, provider, account: connection.id, block, onReplayDegraded });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the Azure OpenAI route: the deployment's `chat/completions` at the resource endpoint, or
 * `openai/responses` for a call `sendsToResponses`, with the `api-version` query value the connection
 * is saved with, else `OPENAI_API_VERSION`'s. A key goes as `api-key`, an AD token as a bearer token.
 *
 * Throws `RangeError` if the connection has no API version and `OPENAI_API_VERSION` is unset or empty.
 */
function azureModel(resolved: Resolved, wiring: Wiring): RouteModel {
  const { model, block, access, connection } = resolved;
  const { key, secretHeaders } = keyOf(access);
  const endpoint = azureResourceEndpoint(access.endpoint);
  const auth = connection.method === "ad_token" ? new BearerAuth(key!) : new HeaderKeyAuth("api-key", key!);
  const version = access.apiVersion ?? wiring.env("OPENAI_API_VERSION");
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
    ? new OpenAIResponses({ model, provider: "azure", account: connection.id, onReplayDegraded })
    : new OpenAIChat({ model, provider: "azure", account: connection.id, block, onReplayDegraded });
  return routeModel(route, protocol, wiring);
}

/**
 * Build the Anthropic route: `v1/messages` with the key as `x-api-key` and the API version as a
 * route header.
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
    account: resolved.connection.id,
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
    account: resolved.connection.id,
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
    account: resolved.connection.id,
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
    account: resolved.connection.id,
    block: resolved.block,
    subscription: true,
    onReplayDegraded: wiring.onReplayDegraded,
  });
  return routeModel(route, protocol, wiring);
}

/**
 * Return the provider, model and connection an `llm_config` (a record of host values, or an `LLMConfig`)
 * selects: those it is bound to, as a run's is, or those it requests of `store` (default the one `env`
 * names) and `env` now, among those `allow` lists (`resolveModelConfig`). Reads no credential.
 *
 * Throws `RangeError` if `checkModelConfig` rejects the config, or nothing gives the provider or its
 * model; `ConnectionFault` if the connection it requests is missing; a `TypeCheckError` for a record
 * that holds a non-yian value.
 */
function selectModel(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: { env: Env; store: ConnectionStore | false | undefined; allow: readonly string[] | null },
): Selection {
  const selected = selectionOf(resolveModelConfig(configValues(config), options));
  // `resolveModelConfig` binds one or throws.
  const connection = selected.connection!;
  return { ...selected, connection, requested: selected.requested ?? connection.name };
}

/** Return the allow-list a call's options give (`allowedConnections`): `null`, for all, without the option. */
function allowOption(options: { readonly allow?: readonly string[] | null }): readonly string[] | null {
  return "allow" in options ? allowedConnections(options.allow) : null;
}

/** Return a host's `config` as yian values. Throws `TypeCheckError` for a record that holds a non-yian value. */
function configValues(config: Readonly<Record<string, unknown>> | LLMConfig): Record<string, unknown> | LLMConfig {
  return config instanceof LLMConfig ? config : (fromHost(config, "llm_config") as Record<string, unknown>);
}

/**
 * Return what `config` says of its model. Throws `RangeError` as `checkModelConfig` does, or if it has no
 * provider or model.
 */
function selectionOf(config: Readonly<Record<string, unknown>> | LLMConfig): Selected {
  const [validated, connection] = checkModelConfig(config);
  const { provider, model, api, connection: requested } = validated;
  if (provider === null || model === null) throw new YianRangeError(missingModelMessage(null, provider));
  const structuredOutput = validated.structuredOutput ?? "native";
  return { provider, model, block: validated.blockFor(provider), api, structuredOutput, connection, requested };
}

/** Where a model's credentials are read, and how the reads wait: `connectionCredentials`' options. */
interface Reading {
  env: Env;
  store: ConnectionStore | false | undefined;
  signal: AbortSignal | undefined;
  scheduler: Scheduler | undefined;
  lost?: string;
}

/** Read what the calls of `selection` send, and where (`connectionCredentials`). */
function readAccess({ connection, requested }: Selection, reading: Reading): Promise<ConnectionAccess> {
  return connectionCredentials(connection, { ...reading, name: requested });
}

/**
 * Return `selection` with what its calls send and where, read once, together (`connectionCredentials`).
 *
 * Rejects as `connectionCredentials` does.
 */
async function resolveAccess(selection: Selection, reading: Reading): Promise<Resolved> {
  return { ...selection, access: await readAccess(selection, reading) };
}

/**
 * Resolve an `llm_config` (a record of host values, or an `LLMConfig`) into a ready chat model.
 *
 * The provider, model and connection come from `selectModel`, with the saved connections of `connections`
 * (`connectionStore`), by default of the store `env` names, among those `allow` lists
 * (`allowedConnections`), by default all. The connection's credentials, header values and endpoint are read
 * once, at build, so every call of the model sends one key to its own endpoint; only a ChatGPT
 * subscription's tokens are read again on every request. A model outside the provider's known list
 * gets `onWarning("Model '<model>' is not in the known model list for provider '<p>'. Continuing
 * anyway.")` (default: `warn`, once per text per process); the subscription never warns. A
 * Chat Completions vendor's or Azure deployment's call goes to the Responses API when its `api` is
 * `responses`, or, unset, when the model `prefersResponses`. Ollama sends only the credentials
 * written in `OLLAMA_BASE_URL`, never a key.
 *
 * `allow` isn't asked about a config that a run has bound (`_connection`): the run checks its list at each
 * agent's start.
 *
 * `send` and `scheduler` go to the model's transport (`scheduler` also to the credential store),
 * `signal` to every credential read, and `onReplayDegraded` to the protocol.
 *
 * Throws what `selectModel` and `connectionCredentials` throw: `ConnectionFault` if the connection is gone
 * or changed, or its environment variables are unset or refused; `RangeError` if Azure has no
 * `OPENAI_API_VERSION`; a `TypeError` for `connections` that `connectionStore` refuses; and what
 * `allowedConnections` does for `allow`.
 */
export async function chatModelFromConfig(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: {
    env?: Env;
    connections?: Connections;
    allow?: readonly string[] | null;
    send?: Send;
    scheduler?: Scheduler;
    signal?: AbortSignal;
    onReplayDegraded?: OnReplayDegraded;
    onWarning?: (message: string) => void;
  } = {},
): Promise<RouteModel> {
  const { env = processEnv, send, scheduler, signal, onReplayDegraded } = options;
  const onWarning = options.onWarning ?? ((message: string) => warnOnce(WARNED, message));
  // Resolved once, so a relative path names one store for the build and every request after it.
  const store = connectionStore(options, env);
  const reading: Reading = { env, store, signal, scheduler };
  const resolved = await resolveAccess(selectModel(config, { env, store, allow: allowOption(options) }), reading);
  const { provider, model, connection } = resolved;
  const wiring: Wiring = { env, send, scheduler, onReplayDegraded, structuredOutput: resolved.structuredOutput };
  if (connection.method === "subscription") {
    return subscriptionModel(resolved, wiring, () => readAccess(resolved, reading));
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
 * A config a run recorded reads nothing. Any other's connection comes from `connections`, `allow` and `env`,
 * as `chatModelFromConfig` finds it, and may be missing when the config sets both its provider and model
 * (`describedModelConfig`).
 *
 * Throws `RangeError` if `checkModelConfig` rejects the config, or nothing gives the provider or its
 * model; `ConnectionFault` if what gives them is a connection that is missing; a `TypeCheckError` for a
 * record that holds a non-yian value; a `TypeError` for `connections` that `connectionStore` refuses; and
 * what `allowedConnections` does for `allow`.
 */
export function chatModelTarget(
  config: Readonly<Record<string, unknown>> | LLMConfig,
  options: { env?: Env; connections?: Connections; allow?: readonly string[] | null } = {},
): StructuredTarget {
  const { env = processEnv } = options;
  const given = { env, store: connectionStore(options, env), allow: allowOption(options) };
  const described = describedModelConfig(configValues(config), given);
  const selection = selectionOf(described);
  const { provider, api, connection, structuredOutput } = selection;
  const subscription = connection?.method === "subscription";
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
  options: { env?: Env; connections?: Connections; allow?: readonly string[] | null } = {},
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
 * connections of `connections`, among those `allow` lists; a keyless vLLM sends no auth header. `send` and
 * `scheduler` go to the client, `signal` to the credential read.
 *
 * Throws `RangeError` for a config with a credential field (`credentialFieldError`), a provider
 * outside `OPENAI_COMPATIBLE` or an empty model, before anything is read; `ConnectionFault` if the
 * provider's default connection is missing, or is a ChatGPT subscription, which can't embed, its message
 * saying how to make another the default; and what else `selectModel` and `connectionCredentials` throw.
 */
export async function embedderFromConfig(
  config: EmbeddingModel,
  options: {
    env?: Env;
    connections?: Connections;
    allow?: readonly string[] | null;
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
  const { access, connection } = await embeddingAccess(config, { env, store, allow: allowOption(options), signal, scheduler });
  const { key, secretHeaders } = keyOf(access);
  return openaiEmbeddings({
    provider,
    baseUrl: access.endpoint,
    auth: withHeaders(key === null ? new NoAuth() : new BearerAuth(key), secretHeaders),
    model,
    headers: openaiIdHeaders(connection.organization, connection.project),
    send,
    scheduler,
  });
}

/** The command an agent's fault gives to add an OpenAI login, which may add a subscription. */
const ADD_OPENAI = /`yian connection add NAME --provider openai(?=`)/g;

/**
 * Return the access of the default connection of `config`'s provider, the one an embedding always uses.
 *
 * Throws as `embedderFromConfig` says.
 */
async function embeddingAccess(
  { provider, model }: EmbeddingModel,
  { allow, ...reading }: Reading & { allow: readonly string[] | null },
): Promise<Resolved> {
  try {
    const selection = selectModel({ provider, model }, { ...reading, allow });
    const name = reprText(selection.requested);
    if (selection.connection.method === "subscription") {
      throw new ConnectionFault({
        code: "provider.connection_missing",
        connection: selection.requested,
        provider,
        message:
          `connection ${name} is a ChatGPT subscription, which can't embed; one with an API key can ` +
          `(\`yian connection add NAME --provider ${provider} --method api_key\`)`,
      });
    }
    return await resolveAccess(selection, { ...reading, lost: `connection ${name} was removed or changed just now` });
  } catch (error) {
    if (!(error instanceof ConnectionFault)) throw error;
    // `yian connection add` offers OpenAI's subscription first, which can't embed.
    const add = provider === "openai" ? error.message.replace(ADD_OPENAI, "$& --method api_key") : error.message;
    const uses = `An embedding uses ${provider}'s default connection; make another one the default with`;
    throw error.saying(`${add.replace(/\.$/, "")}. ${uses} \`yian connection default NAME --provider-only\``);
  }
}

/** The options each `defaultEmbed` was made without, of those a run may be given too. */
const EMBEDS_WITHOUT = new WeakMap<Embed, ReadonlySet<"connections" | "allow">>();

/**
 * Return the `Embed` that builds a client through `embedderFromConfig` with `env` (default
 * `processEnv`), `connections` and `allow` on every call, from that call's provider and model, so each
 * call reads the current saved login; the call's `signal` goes to the build and the requests. `send` and
 * `scheduler` go to each client. Give a run's memories the `connections` the run gets, and its
 * `allowConnections` as `allow`: a run given either refuses a memory whose embed was made without it
 * (`embedMadeWithout`).
 *
 * Throws what `connectionStore` does for `connections` and `allowedConnections` for `allow`.
 */
export function defaultEmbed(
  env: Env = processEnv,
  options: { connections?: Connections; allow?: readonly string[] | null; send?: Send; scheduler?: Scheduler } = {},
): Embed {
  const connections = connectionStore(options, env);
  const allow = allowOption(options);
  const embed: Embed = async (texts, config) => {
    const { signal } = config;
    // The whole config, so that a credential field beside the model is refused, not dropped.
    const embedder = await embedderFromConfig(config, { ...options, env, ...connectionsOption(connections), allow, signal });
    return embedder(texts, { signal });
  };
  EMBEDS_WITHOUT.set(embed, new Set((["connections", "allow"] as const).filter((option) => !(option in options))));
  return embed;
}

/** Return whether `embed` is a `defaultEmbed` made without `option`, so not held to what a run was given. */
export function embedMadeWithout(embed: Embed | undefined, option: "connections" | "allow"): boolean {
  return embed !== undefined && EMBEDS_WITHOUT.get(embed)?.has(option) === true;
}

/**
 * The run's environment and model builder, supplied to nodes that call models. Tests and the
 * conformance runner pass a builder that returns a `ScriptedModel`.
 */
export interface ModelAccess {
  /** The environment model defaults and credentials are read from. */
  readonly env: Env;
  /**
   * The saved connections a run binds beside `env`'s own, and its models read; `false` for none. Absent,
   * the run binds no connection: its agents' `llm_config`s set their provider and model themselves.
   */
  readonly connections?: ConnectionStore | false;
  /**
   * The names of the only connections a run may bind, saved or `env:`; `null` or absent for all. A start whose
   * connection isn't listed under its current name finds it missing. Read again at each start, so don't
   * change it during a run.
   */
  readonly allow?: readonly string[] | null;
  /**
   * Build the chat model `config` (a record of host values) selects for node `nodeId`; `signal`
   * aborts any credential read the build makes, and the model calls `onReplayDegraded` for each
   * message of a request it sends without its reasoning or other replay state.
   */
  createModel(
    config: Readonly<Record<string, unknown>>,
    options: {
      nodeId: string;
      signal: AbortSignal;
      onReplayDegraded?: OnReplayDegraded;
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
 * Return the connections an agent's start binds from, as of now: `connectionView`'s of `models`, or
 * `null` for a model access without `connections`, which binds none. Throws as `connectionView` does.
 */
export function accessView({ connections, allow = null, env }: Pick<ModelAccess, "connections" | "allow" | "env">): ConnectionView | null {
  return connections === undefined ? null : connectionView(connections, env, { allow });
}

/**
 * Return the model access that builds through `chatModelFromConfig` with `env` (default
 * `processEnv`) and the saved connections of `connections` (`connectionStore`), passing on `signal`
 * and `onReplayDegraded`, and reads structured targets through `chatModelTarget`. With `allow`, a run
 * on it binds only the connections that lists (`ModelAccess.allow`); without it, the access has no `allow`.
 * Without `connections`, the store is the one `env` names when it is first needed, then kept. Each model reads
 * its connection once, when it is built, so an agent start finishes on the key it read: one replaced
 * or removed meanwhile is caught by the next start.
 *
 * Throws what `connectionStore` does for `connections` and `allowedConnections` for `allow`.
 */
export function defaultModelAccess(
  env: Env = processEnv,
  options: { connections?: Connections; allow?: readonly string[] | null } = {},
): ModelAccess {
  let store = connectionStore(options, env);
  const allow = allowOption(options);
  const connections = () => (store ??= new ConnectionStore(null, { env }));
  return {
    env,
    get connections() {
      return connections();
    },
    ...("allow" in options ? { allow } : {}),
    createModel: (config, { signal, onReplayDegraded }) =>
      chatModelFromConfig(config, {
        env,
        connections: connections(),
        allow,
        signal,
        onReplayDegraded,
      }),
    structuredTarget: (config) => chatModelTarget(config, { env, connections: connections(), allow }),
  };
}

/**
 * Whether `connections` (`ModelAccess.connections`) aren't the ones `env` names, which a resume that gives
 * none would use in their place.
 */
export function isOwnStore(connections: ConnectionStore | false | undefined, env: Env): boolean {
  if (connections === undefined || connections === false) return connections === false;
  return connections.path !== new ConnectionStore(null, { env }).path;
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

/**
 * Return the allow-list a host's options give as `allowConnections` (`allowedConnections`), a copy of its own,
 * so a later change of the host's list doesn't widen it; `null`, for all, without the option.
 *
 * Throws what `allowedConnections` does, and `RangeError` when the options give a list and `models` too, which
 * has its own.
 */
export function givenAllow(options: {
  readonly allowConnections?: readonly string[] | null;
  readonly models?: ModelAccess | null;
}): readonly string[] | null {
  const allow = "allowConnections" in options ? allowedConnections(options.allowConnections, "allowConnections") : null;
  if (allow !== null && (options.models ?? null) !== null) {
    throw new YianRangeError(
      "models and allowConnections can't be given together: a model access has its own " +
        "(defaultModelAccess(env, { connections, allow }))",
    );
  }
  return allow;
}
