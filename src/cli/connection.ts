/**
 * Provider setup over staged authentication and an atomic store, `llm_config` checks, the default
 * embedding model, the provider list, and model listings.
 *
 * `auth` works on the store at `--auth-file`, `$YIAN_AUTH_FILE` or the default path; with `--json`,
 * its removal prints one `yian.cli.v1` document and its OpenAI device sign-in prints JSON lines.
 * `configCheck` checks a host `llm_config` layer read from stdin, `configEmbedding` saves the
 * default embedding model in the same store, `providers` lists the providers
 * and the login kinds `auth` can save for each, and `models` (`yian models`) lists the models an
 * OpenAI subscription login or a provider's key offers.
 */

import { spawn } from "node:child_process";
import type { EventEmitter } from "node:events";

import { current } from "../defaults.ts";
import { compareCodeUnits, reprText } from "../diagnostics.ts";
import type { EmbeddingModel } from "../llm/embeddings.ts";
import { ProviderError } from "../llm/errors.ts";
import { collect } from "../llm/events.ts";
import { Message, Request, TextPart } from "../llm/messages.ts";
import { apiKeyEnvNames, OPTIONAL_API_KEY_PROVIDERS, PROVIDER_API_KEY_ENV } from "../llm_clients/api_key_env.ts";
import { isUsableConnection } from "../llm_clients/auth/common.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  ConnectionStore,
  type OAuthCredentials,
  OpenAIAuth,
  type SavedConnection,
  type StoreState,
} from "../llm_clients/auth/index.ts";
import {
  LLM_CONFIG_KEYS,
  LLMConfig,
  responsesBlockError,
  splitOllamaBaseUrl,
  SUPPORTED_LLM_PROVIDERS,
  validateBaseUrl,
  validateEndpoint,
} from "../llm_clients/config.ts";
import {
  validateHeaderName,
  validateHeaders,
  validateHeaderValue,
  validateOrganization,
} from "../llm_clients/connection_settings.ts";
import {
  checkedUrl,
  type Connection,
  ConnectionSnapshot,
  embeddingModel,
  keyedEndpoint,
  keylessEndpoint,
} from "../llm_clients/connection.ts";
import { defaultEndpoint, prefersResponses } from "../llm_clients/endpoints.ts";
import { chatModelFromConfig, type SavedKeys, warnOnce } from "../llm_clients/factory.ts";
import { listModels, ModelListError, timeoutMilliseconds } from "../llm_clients/model_list.ts";
import { ValidationError } from "../llm_clients/provider_blocks.ts";
import { redactKeys } from "../llm_clients/redact.ts";
import { realScheduler, type Scheduler } from "../platform.ts";
import { isRecord } from "../typesys/index.ts";
import { parseJson } from "../typesys/json.ts";
import { Terminal } from "./terminal.ts";
import { showForTerminal } from "./sanitize.ts";
import { type CliIo, forTerminal, type ParsedArgs, printJson, stopOnSignals, UsageError, type Writer } from "./utils.ts";

const KINDS: Readonly<Record<string, string>> = { api_key: "api-key", subscription: "subscription", none: "none" };
const CANCELLED = "Authentication cancelled; the previous login is unchanged";
const NO_DEFAULT = "No default connection is saved; choose one with 'yian auth <name> --default'";
const SETTINGS_NEED_API_KEY = "--organization, --project and --header apply to API-key authentication";
/** The message for an unknown top-level `llm_config` key, which never names the key. */
export const EXTRA_FIELD = `llm_config has an extra field; the fields are ${[...LLM_CONFIG_KEYS].sort(compareCodeUnits).join(", ")}`;

/** The prompts `auth` asks on a terminal. */
export type AuthTerminal = Pick<Terminal, "askText" | "askChoice" | "close">;

/** What the handlers reach the outside through; each defaults to the real one. Tests pass fakes. */
export interface AuthDeps {
  /** Build the OpenAI authentication service; defaults to `new OpenAIAuth(options)`. */
  openAIAuth?: (options: {
    signal?: AbortSignal;
    requestTimeoutMs?: number;
  }) => Pick<OpenAIAuth, "apiModels" | "browserLogin" | "deviceLogin" | "refresh" | "subscriptionModels">;
  /** List a provider's models; defaults to `listModels`. */
  listModels?: typeof listModels;
  /** Build the model the reply check prompts; defaults to `chatModelFromConfig`. */
  chatModel?: typeof chatModelFromConfig;
  /**
   * The terminal `auth` prompts on, which it closes when done; `null` for none. Defaults to a
   * `Terminal` over stdin when stdin is a TTY, else none.
   */
  terminal?: AuthTerminal | null;
  /** Show the browser sign-in URL and open it; defaults to `openBrowser` on stdout. */
  openUrl?: (url: string) => Promise<void> | void;
  /** The clock deadlines run on; defaults to `realScheduler`. */
  scheduler?: Scheduler;
  /** Where `auth` listens for SIGINT (and SIGTERM, for the JSON device sign-in); defaults to `process`. */
  signals?: Pick<EventEmitter, "on" | "off">;
}

/** The real OpenAI authentication service, the default of `AuthDeps.openAIAuth`. */
const newOpenAIAuth: NonNullable<AuthDeps["openAIAuth"]> = (options) => new OpenAIAuth(options);

/** What a setup step reaches the outside through. */
interface SetupContext {
  io: CliIo;
  deps: AuthDeps;
  /** The terminal to prompt on; `null` when no interactive terminal is available. */
  terminal: AuthTerminal | null;
  /** The command's stop, which cancels every prompt and request. */
  signal: AbortSignal;
  /** Picks the login's model among those listed, null for a cancel; "Model:" asks when absent. */
  pickModel?: ((models: readonly string[]) => Promise<string | null>) | undefined;
  /** Why a step can't go on without a terminal, instead of naming the option it needs. */
  noTerminal?: string | undefined;
  /** Printed once a sign-in waits on the browser or a device code. */
  waitNote?: string | undefined;
}

/** A deadline passed before the work it bounds was done. */
class TimeoutError extends Error {
  override name = "TimeoutError";
}

/**
 * Run `work` with a signal that aborts with `reason` once `ms` milliseconds pass on `scheduler`,
 * and return its result. The timer ends with the work, so none outlives it.
 */
async function withDeadline<T>(
  ms: number,
  reason: Error,
  scheduler: Scheduler,
  work: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const deadline = new AbortController();
  const cancel = new AbortController();
  // A cancelled sleep rejects; the handler keeps that rejection from ending the process.
  void scheduler.sleep(ms, cancel.signal).then(
    () => deadline.abort(reason),
    () => {},
  );
  try {
    return await work(deadline.signal);
  } finally {
    cancel.abort();
  }
}

/** Read `stdin` to its end and return its bytes. */
async function readStdin(stdin: CliIo["stdin"]): Promise<Buffer> {
  const chunks: Buffer[] = [];
  for await (const chunk of stdin) chunks.push(Buffer.from(chunk as string | Uint8Array));
  return Buffer.concat(chunks);
}

/** Decode `bytes` as strict UTF-8, a BOM kept as text; `null` for bytes that aren't UTF-8. */
function stdinText(bytes: Buffer): string | null {
  try {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    return null;
  }
}

/**
 * Refuse a prompt when no interactive terminal is available, and return the terminal.
 *
 * @throws {AuthError} No terminal is available; the message names `option`.
 */
function requireTerminal(option: string, ctx: SetupContext): AuthTerminal {
  if (ctx.terminal === null) {
    const message = `Authentication needs ${option} when no interactive terminal is available`;
    throw new AuthError(ctx.noTerminal ?? message);
  }
  return ctx.terminal;
}

/** Select a value on a terminal, or require an explicit command option. */
async function choose(
  message: string,
  choices: readonly string[],
  options: { initial: string; option: string },
  ctx: SetupContext,
): Promise<string> {
  const terminal = requireTerminal(options.option, ctx);
  const answer = await terminal.askChoice(message, choices, { initial: options.initial, signal: ctx.signal });
  if (answer === null) throw new AuthError(CANCELLED);
  return answer;
}

/** The login's model among `models`: `ctx.pickModel`'s choice, or the "Model:" prompt's. */
async function pickModel(models: readonly string[], ctx: SetupContext): Promise<string> {
  if (ctx.pickModel === undefined) {
    return choose("Model:", models, { initial: models[0]!, option: "--model" }, ctx);
  }
  const picked = await ctx.pickModel(models);
  if (picked === null) throw new AuthError(CANCELLED);
  return picked;
}

/** Read a typed value on a terminal, or require an explicit command option. */
async function ask(message: string, option: string, ctx: SetupContext): Promise<string> {
  const terminal = requireTerminal(option, ctx);
  const answer = await terminal.askText(message, { signal: ctx.signal });
  if (answer === null || !answer.trim()) throw new AuthError(CANCELLED);
  return answer.trim();
}

/**
 * Read the provider's key from the first set variable of `variables`, or a hidden prompt.
 *
 * @param provider Provider name shown in the prompt.
 * @param variables Environment variables checked first, in order.
 * @param optional The provider can run without a key; off a terminal or with an empty answer, no
 *   key is returned.
 * @returns The key, or `null` when an optional key is not given.
 * @throws {AuthError} A required key is missing, or the prompt is cancelled.
 */
async function apiKey(
  provider: string,
  variables: readonly string[],
  ctx: SetupContext,
  { optional = false }: { optional?: boolean } = {},
): Promise<string | null> {
  for (const variable of variables) {
    const key = ctx.io.env(variable);
    if (key) return key;
  }
  if (ctx.terminal === null) {
    if (optional) return null;
    const names = variables.join(" or ");
    const message = `Set ${names} before API-key setup, or run in an interactive terminal`;
    throw new AuthError(ctx.noTerminal ?? message);
  }
  const hint = optional ? " (leave empty for none)" : "";
  const answer = await ctx.terminal.askText(`${provider} API key${hint}:`, { secret: true, signal: ctx.signal });
  if (answer === null) throw new AuthError(CANCELLED);
  if (!answer.trim()) {
    if (optional) return null;
    throw new AuthError("Authentication cancelled; no API key was supplied");
  }
  return answer.trim();
}

/** Return what `fn` returns; a `RangeError` it throws is rethrown as an `AuthError`, its message after `prefix`. */
function asAuthError<T>(prefix: string, fn: () => T): T {
  try {
    return fn();
  } catch (error) {
    if (error instanceof RangeError) throw new AuthError(prefix + error.message);
    throw error;
  }
}

/**
 * Check each `--header` and read the values given through environment variables.
 *
 * `NAME=VARIABLE` reads the value from that variable; `NAME` alone leaves it to a hidden prompt,
 * which needs a terminal. Messages never contain a value or the variable's name, since a mistyped
 * option may put a value where the variable goes.
 *
 * @param specs The `--header` options as given.
 * @param provider The provider the headers go to.
 * @returns Each header name and its value, or `null` to prompt.
 * @throws {AuthError} A name is not an HTTP token, is refused or repeated (names ignore case), a
 *   variable is empty or unset, a value is not allowed, or a value needs a prompt and no terminal
 *   is available.
 */
function headerSources(specs: readonly string[], provider: string, ctx: SetupContext): Map<string, string | null> {
  const sources = new Map<string, string | null>();
  const seen = new Set<string>();
  for (const spec of specs) {
    const split = spec.indexOf("=");
    const name = split === -1 ? spec : spec.slice(0, split);
    const variable = split === -1 ? null : spec.slice(split + 1);
    asAuthError("Invalid --header: ", () => validateHeaderName(name, provider));
    if (seen.has(name.toLowerCase())) throw new AuthError(`--header ${name} is given more than once (names ignore case)`);
    seen.add(name.toLowerCase());
    if (variable === null) {
      if (ctx.terminal === null) {
        throw new AuthError(
          `--header ${name} reads its value from a hidden prompt, which needs a terminal; ` +
            "use --header NAME=VARIABLE to read it from a variable",
        );
      }
      sources.set(name, null);
      continue;
    }
    if (!variable) throw new AuthError(`--header ${name}=VARIABLE needs an environment variable name`);
    const value = ctx.io.env(variable);
    if (!value) throw new AuthError(`The environment variable given for --header ${name} is not set`);
    sources.set(name, asAuthError("Invalid --header: ", () => validateHeaderValue(name, value)));
  }
  return sources;
}

/**
 * Prompt, hidden, for each header value not read yet, and check all of them.
 *
 * @param sources From `headerSources`.
 * @param provider The provider the headers go to.
 * @returns Each header name and its value.
 * @throws {AuthError} A prompt is cancelled or left empty, or a value or the number of headers is
 *   not allowed.
 */
async function headers(
  sources: ReadonlyMap<string, string | null>,
  provider: string,
  ctx: SetupContext,
): Promise<Record<string, string>> {
  const values: Record<string, string> = {};
  for (let [name, value] of sources) {
    if (value === null) {
      // headerSources refused a bare header without a terminal.
      value = await ctx.terminal!.askText(`${name} header value:`, { secret: true, signal: ctx.signal });
      if (value === null) throw new AuthError(CANCELLED);
      if (!value) throw new AuthError(`Authentication cancelled; no value was given for ${name}`);
    }
    values[name] = value;
  }
  return asAuthError("Invalid --header: ", () => validateHeaders(values, provider));
}

/** Start a program that opens a URL; `spawn` by default. */
type Launch = (
  command: string,
  args: readonly string[],
  options: { detached: boolean; stdio: "ignore" },
) => Pick<EventEmitter, "once"> & { unref(): void };

/**
 * Present the login URL on `out` and open it with the host's browser.
 *
 * The platform's opener (`open`, `rundll32 url.dll,FileProtocolHandler` or `xdg-open`) gets the URL
 * as an argument, never through a shell, and runs detached. Resolves once it has started or failed
 * to: the printed URL stays usable either way.
 */
export async function openBrowser(
  url: string,
  out: Writer,
  { platform = process.platform, launch = spawn }: { platform?: NodeJS.Platform; launch?: Launch } = {},
): Promise<void> {
  await out.write(`Open this URL to sign in:\n${url}\n`);
  const [command, args] =
    platform === "darwin"
      ? ["open", [url]]
      : platform === "win32"
        ? ["rundll32", ["url.dll,FileProtocolHandler", url]]
        : ["xdg-open", [url]];
  try {
    const child = launch(command, args, { detached: true, stdio: "ignore" });
    child.unref();
    await new Promise<void>((resolve) => {
      child.once("spawn", () => resolve());
      // Also the listener a later error finds, so it doesn't end the process.
      child.once("error", () => resolve());
    });
  } catch {
    // The displayed URL remains usable when the opener can't start.
  }
}

/** Offer general text-model families from the authenticated API catalog. */
function textModels(models: readonly string[]): string[] {
  return models.filter(
    (name) =>
      ["gpt-", "chatgpt-", "o1", "o3", "o4"].some((prefix) => name.startsWith(prefix)) &&
      !["realtime", "audio", "image", "transcribe", "tts"].some((part) => name.includes(part)),
  );
}

/**
 * Return where the calls of a login to `provider` go, which its check asks and the store keeps
 * with it: its base-URL variable when set, else its built-in endpoint. Azure's is asked for.
 *
 * @throws {AuthError} The variable's URL can't be called, saved, or sent a key; the message names
 *   the variable, never its value.
 */
function signInEndpoint(provider: string, keyed: boolean, env: CliIo["env"]): string {
  return asAuthError("", () => {
    if (keyed) return keyedEndpoint(provider, env);
    const url = provider === "ollama" ? env("OLLAMA_BASE_URL") : null;
    if (url && splitOllamaBaseUrl(url)[1] !== null) {
      throw new AuthError(
        "OLLAMA_BASE_URL has a user name or password, which a saved login can't hold; save none, and give " +
          "runs --provider ollama and --model",
      );
    }
    const [endpoint] = keylessEndpoint(provider, env);
    // Runs read Ollama's variable more loosely than a saved connection's endpoint.
    if (provider !== "ollama") return endpoint;
    return checkedUrl("OLLAMA_BASE_URL", () => validateEndpoint(endpoint, { plainHttp: true }));
  });
}

/** Print each saved login in `store` and the default without reading any credential. */
async function list(store: ConnectionStore, io: CliIo): Promise<void> {
  const state = store.read();
  const overrides = ["YIAN_DEFAULT_PROVIDER", "YIAN_DEFAULT_CONNECTION", "YIAN_DEFAULT_MODEL"].filter((name) =>
    io.env(name),
  );
  if (state.connections.length === 0) {
    await io.stdout.write("No login is saved; run 'yian auth <provider>' to add one\n");
  } else {
    await io.stdout.write("Saved logins:\n");
    for (const { name, provider, method, model, endpoint, organization, project, headerNames } of state.connections) {
      const details = [KINDS[method], `model ${model}`, `endpoint ${endpoint}`];
      // `yian auth` names a login after its provider.
      if (provider !== name) details.unshift(provider);
      if (organization !== null) details.push(`organization ${organization}`);
      if (project !== null) details.push(`project ${project}`);
      // Header values are secrets; only their names are shown.
      if (headerNames.length > 0) details.push(`headers ${headerNames.join(", ")}`);
      await io.stdout.write(`  ${name}: ${details.join(", ")}${name === state.default ? " (default)" : ""}\n`);
    }
    if (state.default === null) await io.stdout.write(`${NO_DEFAULT}\n`);
  }
  if (overrides.length > 0 && state.connections.length > 0) {
    const [is, override] = overrides.length === 1 ? ["is", "overrides"] : ["are", "override"];
    await io.stdout.write(`${overrides.join(" and ")} ${is} set in the environment and ${override} the saved choice\n`);
  }
}

/**
 * Refuse an Azure endpoint that a config's `base_url` could not name.
 *
 * @throws {AuthError} The endpoint is invalid.
 */
function checkEndpoint(endpoint: string): void {
  asAuthError("Invalid Azure endpoint: ", () => validateBaseUrl(endpoint));
}

/** The options of `yian auth` that `checkOptions` checks; an option not given is `undefined`. */
interface AuthOptions {
  method?: string;
  login?: string;
  model?: string;
  apiKeyEnv?: string;
  endpoint?: string;
  organization?: string;
  project?: string;
  header: readonly string[];
  default: boolean;
  remove: boolean;
}

/**
 * Validate the option combination and return the provider name, or with `--default` and
 * `--remove` the saved login's, and headers to use.
 *
 * Azure setup also needs `OPENAI_API_VERSION` and a valid `endpoint`, when given. `organization`
 * and `project` apply to an OpenAI API key, and `header` to every provider sent a key (see
 * `headerSources`).
 *
 * @returns The provider name, and each header name with its value from the environment or `null`
 *   to prompt.
 * @throws {AuthError} The provider or an option does not apply, a connection setting is invalid,
 *   or Azure setup lacks its API version or has an invalid endpoint.
 */
function checkOptions(provider: string, options: AuthOptions, ctx: SetupContext): [string, Map<string, string | null>] {
  const { method, login, model, apiKeyEnv, endpoint, organization, project, header } = options;
  const setup: [string, unknown][] = [
    ["--method", method],
    ["--login", login],
    ["--model", model],
    ["--api-key-env", apiKeyEnv],
    ["--endpoint", endpoint],
    ["--organization", organization],
    ["--project", project],
    ["--header", header.length > 0 ? header : undefined],
  ];
  const given = setup.filter(([, value]) => value !== undefined).map(([option]) => option);
  if (options.default && options.remove) throw new AuthError("Use either --default or --remove, not both");
  if ((options.default || options.remove) && given.length > 0) {
    const action = options.default ? "--default" : "--remove";
    throw new AuthError(`${action} does not take ${given.join(", ")}`);
  }
  const name = provider.toLowerCase();
  // These name a saved login, whatever its provider.
  if (options.default || options.remove) return [name, new Map()];
  if (!(SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(name)) {
    throw new AuthError(`Unsupported provider ${reprText(provider)}; choose one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`);
  }
  if (name !== "openai" && (method !== undefined || login !== undefined)) {
    throw new AuthError("--method and --login apply only to openai");
  }
  if (name !== "azure" && endpoint !== undefined) throw new AuthError("--endpoint applies only to azure");
  if (apiKeyEnv !== undefined && !apiKeyEnv.trim()) throw new AuthError("--api-key-env needs an environment variable name");
  if (name === "ollama" && apiKeyEnv !== undefined) throw new AuthError("ollama takes no API key; omit --api-key-env");
  if (method !== undefined && method !== "subscription" && method !== "api-key") {
    throw new AuthError("Choose --method subscription or --method api-key");
  }
  if (login !== undefined && login !== "browser" && login !== "device") {
    throw new AuthError("Choose --login browser or --login device");
  }
  if (method === "api-key" && login !== undefined) throw new AuthError("--login applies to subscription authentication");
  if (organization !== undefined || project !== undefined) {
    if (name !== "openai") throw new AuthError("--organization and --project apply only to openai");
    if (method === "subscription") throw new AuthError("--organization and --project apply to API-key authentication");
    for (const [field, value] of [
      ["organization", organization],
      ["project", project],
    ] as const) {
      if (value === undefined) continue;
      asAuthError(`Invalid --${field}: `, () => validateOrganization(value, field));
    }
  }
  if (header.length > 0) {
    if (name === "ollama") throw new AuthError("ollama takes no API key, so it takes no --header");
    if (method === "subscription") throw new AuthError("--header applies to API-key authentication");
  }
  if (name === "azure") {
    // The Azure client reads the API version only from the environment.
    if (!ctx.io.env("OPENAI_API_VERSION")) {
      throw new AuthError("Azure needs OPENAI_API_VERSION set to its API version (runs read it too)");
    }
    if (endpoint !== undefined) checkEndpoint(endpoint);
  }
  return [name, headerSources(header, name, ctx)];
}

/**
 * Sign in to OpenAI, choose an available model, and save the login.
 *
 * An API key is saved with the given organization, project and headers, which its model listing
 * sends too; a subscription takes none of them.
 *
 * @throws {AuthError} Sign-in, a setting, the listing, or the model choice fails.
 */
async function setupOpenai(
  store: ConnectionStore,
  method: string | undefined,
  login: string | undefined,
  model: string | undefined,
  apiKeyEnv: string,
  organization: string | undefined,
  project: string | undefined,
  sources: ReadonlyMap<string, string | null>,
  ctx: SetupContext,
): Promise<string> {
  method ??= await choose(
    "OpenAI authentication method:",
    ["subscription", "api-key"],
    { initial: "subscription", option: "--method" },
    ctx,
  );
  if (method === "subscription" && (organization || project || sources.size > 0)) {
    throw new AuthError(SETTINGS_NEED_API_KEY);
  }
  const service = (ctx.deps.openAIAuth ?? newOpenAIAuth)({ signal: ctx.signal });
  let credentials: OAuthCredentials | ApiKeyCredentials;
  let models: readonly string[];
  let choices: readonly string[];
  // Where an API key's calls go, saved with it; a subscription has one endpoint.
  let endpoint: string | null = null;
  if (method === "subscription") {
    login ??= await choose(
      "Subscription sign-in:",
      ["browser", "device"],
      { initial: ctx.io.env("SSH_CONNECTION") ? "device" : "browser", option: "--login" },
      ctx,
    );
    const open = ctx.deps.openUrl ?? ((url: string) => openBrowser(url, ctx.io.stdout));
    const waiting = async () => {
      if (ctx.waitNote !== undefined) await ctx.io.stdout.write(ctx.waitNote);
    };
    const openUrl = async (url: string) => {
      await open(url);
      await waiting();
    };
    credentials =
      login === "device"
        ? await service.deviceLogin(async (url, code) => {
            const line = `Open ${url} and enter code: ${code}\n`;
            await ctx.io.stdout.write(forTerminal(line, ctx.io.stdout));
            await waiting();
          })
        : await service.browserLogin(openUrl);
    models = await service.subscriptionModels(credentials);
    choices = models;
  } else {
    if (login !== undefined) throw new AuthError("--login applies to subscription authentication");
    endpoint = signInEndpoint("openai", true, ctx.io.env);
    // A required key is never null.
    const key = (await apiKey("openai", [apiKeyEnv], ctx))!;
    const values = await headers(sources, "openai", ctx);
    const apiCredentials = new ApiKeyCredentials(key, values);
    credentials = apiCredentials;
    try {
      models = await service.apiModels(apiCredentials, { organization, project, endpoint });
    } catch (error) {
      // The messages are fixed today; scrubbed so no sent secret can reach output.
      if (!(error instanceof AuthError)) throw error;
      throw new AuthError(redactKeys(error.message, [key, ...Object.values(values)]));
    }
    choices = textModels(models);
  }
  if (model === undefined) {
    if (choices.length === 0) {
      throw new AuthError("No general text models were returned; use --model with an available text model");
    }
    model = await pickModel(choices, ctx);
  }
  if (!models.includes(model)) throw new AuthError("The selected model is not available for this connection");
  const fields = { provider: "openai", credentials, model, endpoint, organization, project };
  const { keyChanged } = await store.add("openai", fields);
  await ctx.io.stdout.write(`Saved OpenAI ${method} authentication with model ${model}\n`);
  if (keyChanged) await ctx.io.stdout.write(keyChangedNote("openai"));
  return model;
}

/**
 * Sign in to an OpenAI subscription by device code, writing JSON lines, and save the login.
 *
 * Writes a `code` line, a `waiting` line, and a `done` line once the login is saved with `model`,
 * or the subscription's first model; it becomes the default when the store has none. Aborting
 * `signal` stops the sign-in before the store's rename, rejecting with its reason: nothing is saved
 * and no further line is written.
 *
 * @throws {AuthError} The store is unusable, or sign-in, the listing or the model choice fails.
 */
async function signInLines(
  authFile: string | null,
  model: string | undefined,
  io: CliIo,
  deps: AuthDeps,
  signal: AbortSignal,
): Promise<void> {
  const store = new ConnectionStore(authFile, { env: io.env, signal });
  // Diagnoses an unusable store before any request.
  store.read();
  const service = (deps.openAIAuth ?? newOpenAIAuth)({ signal });
  const credentials = await service.deviceLogin(async (url, code) => {
    await printJson({ event: "code", user_code: code, verification_uri: url }, io.stdout);
    await printJson({ event: "waiting" }, io.stdout);
  });
  const models = await service.subscriptionModels(credentials);
  const chosen = model ?? models[0];
  if (chosen === undefined || !models.includes(chosen)) {
    throw new AuthError("The selected model is not available for this connection");
  }
  await store.add("openai", { provider: "openai", credentials, model: chosen });
  await printJson({ event: "done", models: [...models], model: chosen }, io.stdout);
}

/**
 * What a sign-in that changed only `name`'s key or a header value says: the login keeps its id, and
 * yian can't tell a rotated key from another account's.
 */
function keyChangedNote(name: string): string {
  return (
    "The key or a header value changed, and unfinished runs on this login go on with the new one; if it is " +
    `another account's, run 'yian auth ${name} --remove', then sign in again\n`
  );
}

// The texts the reply check's other warnings have emitted, so each shows once per process.
const WARNED = new Set<string>();

/**
 * Send the model one short prompt and say why it failed, if it did.
 *
 * The model is built as a run builds it once this login is saved, over a snapshot of this login
 * alone, so no other saved login, default selection or environment credential takes part. The
 * build and the call get `YIAN_MODEL_CHECK_TIMEOUT_SECONDS` (30 by default) together on
 * `deps.scheduler`.
 *
 * An Azure deployment goes where a run with no `api` sends it, by its name. When that is Chat
 * Completions and it refuses with HTTP 400, as Azure refuses an operation a deployment doesn't
 * serve, the Responses API is asked too; if it answers, a line on stdout says to set
 * `api: responses`, else the Chat Completions error is the one reported.
 *
 * @param provider Provider name, `openai` excepted.
 * @param model Model id, or the Azure deployment name.
 * @param key API key to send, or `null` for none.
 * @param endpoint Where the login's calls go.
 * @param headers Connection headers sent beside the key.
 * @param stop The command's stop.
 * @returns `null` when the model replied; otherwise the error's name and a short message without
 *   any credential the call sent.
 * @throws The stop's reason when `stop` aborts during the check.
 */
export async function modelAnswers(
  provider: string,
  model: string,
  key: string | null,
  endpoint: string,
  headers: Readonly<Record<string, string>>,
  io: CliIo,
  deps: AuthDeps,
  stop: AbortSignal,
): Promise<string | null> {
  const credentials = key === null ? null : new ApiKeyCredentials(key, headers);
  const names = credentials?.headers.map(([name]) => name) ?? [];
  // The login as a run records it once saved. `savedKeys` has its key already, so no store is read.
  const id = "unsaved";
  const login: Connection = {
    method: key === null ? "none" : "api_key",
    source: "store",
    credential_id: id,
    endpoint: provider === "azure" ? endpoint : null,
    store_path: "/",
    ...(names.length > 0 ? { header_names: names } : {}),
  };
  const snapshot = new ConnectionSnapshot({ defaults: {}, providerModels: {}, connections: { [provider]: login } });
  const savedKeys: SavedKeys = new Map([[id, { credentials, endpoint }]]);
  const seconds = current().modelCheckTimeoutSeconds;
  const timedOut = new TimeoutError(`The model didn't reply within ${seconds} seconds`);
  let responsesOnly = false;
  try {
    await withDeadline(seconds * 1000, timedOut, deps.scheduler ?? realScheduler, async (deadline) => {
      try {
        const signal = AbortSignal.any([stop, deadline]);
        const ask = async (sent: Record<string, unknown>) => {
          const chat = await (deps.chatModel ?? chatModelFromConfig)(sent, {
            env: io.env,
            snapshot,
            connections: false,
            savedKeys,
            signal,
            onWarning: (message) => {
              // The reply decides whether the model is usable, not yian's catalog.
              if (!/^Model .* is not in the known model list/s.test(message)) warnOnce(WARNED, message);
            },
          });
          const prompt = new Message({ role: "user", parts: [new TextPart("Reply with OK.")] });
          await collect(chat.stream(new Request({ messages: [prompt] }), { signal }));
        };
        try {
          await ask({ provider, model });
        } catch (error) {
          const refused = error instanceof ProviderError && error.status === 400;
          if (!(provider === "azure" && !prefersResponses(model) && refused)) throw error;
          try {
            await ask({ provider, model, api: "responses" });
          } catch (second) {
            // Unless a stop or the deadline cut it short, the refusal a run would meet is the one to report.
            throw signal.aborted ? second : error;
          }
          responsesOnly = true;
        }
      } catch (error) {
        // Whatever a call cut short by the deadline rejects with, the deadline is the cause.
        throw deadline.aborted && !stop.aborted ? timedOut : error;
      }
    });
  } catch (error) {
    // A stopped call throws the signal's reason: the stop's is a cancel, rethrown; the deadline's
    // is `timedOut`, reported below like any failure.
    if (stop.aborted) throw error;
    const message = error instanceof Error ? error.message : String(error);
    const folded = redactKeys(message, [key, ...Object.values(headers)]).split(/\s+/).filter(Boolean).join(" ");
    // Cut by code points, so no surrogate pair splits.
    const text = Array.from(folded).slice(0, 200).join("");
    return error instanceof Error ? `${error.name}: ${text}` : text;
  }
  if (responsesOnly) {
    await io.stdout.write(
      `Deployment ${model} answered through the Responses API, not Chat Completions; set api: responses ` +
        "in the llm_config of runs that use it\n",
    );
  }
  return null;
}

/**
 * Read a provider's key, endpoint, and model, check the model, and save the login.
 *
 * A model in the listing of the endpoint saved with the login (`signInEndpoint`) is accepted as is.
 * Any other model, and every Azure deployment, must answer one short prompt. vLLM's key is optional
 * unless `apiKeyEnv` names its variable or headers are given, since headers are sent only beside a
 * key. The listing and the reply check send the headers, which are saved with the key.
 *
 * @throws {AuthError} A value is missing or invalid, or the model did not answer.
 */
async function setupProvider(
  store: ConnectionStore,
  provider: string,
  model: string | undefined,
  apiKeyEnv: string | undefined,
  endpoint: string | undefined,
  sources: ReadonlyMap<string, string | null>,
  ctx: SetupContext,
): Promise<string> {
  if (provider === "azure" && endpoint === undefined) {
    endpoint = await ask("Azure OpenAI endpoint (https://<resource>.openai.azure.com/):", "--endpoint", ctx);
    checkEndpoint(endpoint);
  }
  let key: string | null = null;
  if (provider !== "ollama") {
    // Every provider but ollama has a key variable.
    const variables = apiKeyEnv === undefined ? apiKeyEnvNames(provider) : [apiKeyEnv];
    const optional = OPTIONAL_API_KEY_PROVIDERS.has(provider) && apiKeyEnv === undefined && sources.size === 0;
    key = await apiKey(provider, variables, ctx, { optional });
  }
  endpoint ??= signInEndpoint(provider, key !== null, ctx.io.env);
  const values = await headers(sources, provider, ctx);
  let models: readonly string[] | null = null;
  if (provider === "azure") {
    model ||= await ask("Deployment name:", "--model", ctx);
  } else {
    // Before the listing request.
    if (model === undefined && ctx.pickModel === undefined) requireTerminal("--model", ctx);
    let failure: string | null = null;
    try {
      models = await (ctx.deps.listModels ?? listModels)(provider, {
        apiKey: key,
        baseUrl: endpoint,
        headers: values,
        signal: ctx.signal,
      });
    } catch (error) {
      if (!(error instanceof ModelListError)) throw error;
      // The reasons are fixed today; scrubbed so no sent secret can reach output.
      failure = redactKeys(error.message, [key, ...Object.values(values)]);
    }
    if (model === undefined) {
      if (models !== null && models.length > 0) {
        model = await pickModel(models, ctx);
      } else {
        await ctx.io.stdout.write(
          `Couldn't list the ${provider} models (${forTerminal(failure || "none were returned", ctx.io.stdout)}); type a model name\n`,
        );
        model = await ask("Model:", "--model", ctx);
      }
    }
  }
  if (models === null || !models.includes(model)) {
    const problem = await modelAnswers(provider, model, key, endpoint, values, ctx.io, ctx.deps, ctx.signal);
    if (problem !== null) throw new AuthError(`The model didn't answer: ${problem}; the previous login is unchanged`);
  }
  const credentials = key === null ? null : new ApiKeyCredentials(key, values);
  const { keyChanged } = await store.add(provider, { provider, credentials, model, endpoint });
  await ctx.io.stdout.write(`Saved ${provider} login (${key ? "api-key" : "none"}) with model ${model}\n`);
  if (keyChanged) await ctx.io.stdout.write(keyChangedNote(provider));
  return model;
}

/**
 * Sign in to the provider `name` with `options` (`checkOptions` checked them), save the login in
 * `store` as the connection `name`, and say which one is the default; returns the login's model.
 *
 * @throws {AuthError} As `setupOpenai` and `setupProvider` do.
 */
async function saveLogin(
  store: ConnectionStore,
  name: string,
  options: AuthOptions,
  sources: ReadonlyMap<string, string | null>,
  ctx: SetupContext,
): Promise<string> {
  // Diagnoses an unusable store before account sign-in.
  store.read();
  let saved: string;
  if (name === "openai") {
    const { method, login, model, apiKeyEnv, organization, project } = options;
    const keyEnv = apiKeyEnv ?? "OPENAI_API_KEY";
    saved = await setupOpenai(store, method, login, model, keyEnv, organization, project, sources, ctx);
  } else {
    const { model, apiKeyEnv, endpoint } = options;
    saved = await setupProvider(store, name, model, apiKeyEnv, endpoint, sources, ctx);
  }
  // Read again: `add` makes it the default only when the store has none then.
  const current = store.read().default;
  if (current === null) {
    await ctx.io.stdout.write(`${NO_DEFAULT}\n`);
  } else if (current === name) {
    await ctx.io.stdout.write(`Default connection: ${name}\n`);
  } else {
    const switching = `switch with 'yian auth ${name} --default'`;
    await ctx.io.stdout.write(`Default connection: ${current} (${switching})\n`);
  }
  return saved;
}

/** How `signIn` asks: its prompts, its model choice and what it says (`SetupContext`). */
export interface SignInOptions {
  /** The terminal its prompts go to; with none, a key must come from its variable. */
  terminal: AuthTerminal | null;
  deps: AuthDeps;
  /** Cancels every prompt and request, the browser or device sign-in's wait too. */
  signal: AbortSignal;
  pickModel?: SetupContext["pickModel"];
  noTerminal?: string;
  waitNote?: string;
}

/**
 * Sign in to `provider` and save the login in `io.env`'s store, as `yian auth PROVIDER` does with
 * no options, what it prints going to `io.stdout`; returns the login's model. A cancelled or
 * failed sign-in saves nothing.
 *
 * @throws {AuthError} The provider isn't supported, or the sign-in failed or was cancelled.
 * @throws The signal's reason once it aborts.
 */
export async function signIn(provider: string, io: CliIo, options: SignInOptions): Promise<string> {
  const { signal } = options;
  const ctx: SetupContext = { io, ...options };
  const setup: AuthOptions = { header: [], default: false, remove: false };
  const [name, sources] = checkOptions(provider, setup, ctx);
  return saveLogin(new ConnectionStore(null, { env: io.env, signal }), name, setup, sources, ctx);
}

/** The first of `provider`'s API-key variables set in `io.env`, or null for none. */
export function keyVariable(provider: string, io: Pick<CliIo, "env">): string | null {
  return apiKeyEnvNames(provider).find((name) => io.env(name)) ?? null;
}

/**
 * The models the key in `variable` is offered for `provider`, as `loginModels` lists a saved key's,
 * asked where a run that reads the key there goes; null when there is no listing (azure) or it
 * failed. The listing gets `timeout` seconds.
 */
export async function keyModels(
  provider: string,
  variable: string,
  io: Pick<CliIo, "env">,
  deps: AuthDeps = {},
  timeout: number = current().modelListTimeoutSeconds,
): Promise<readonly string[] | null> {
  if (provider === "azure") return null;
  try {
    const apiKey = io.env(variable) ?? null;
    // Runs on Google's variable go to its built-in endpoint; only a saved login has another.
    const baseUrl =
      provider === "google" ? defaultEndpoint(provider, "api_key") : signInEndpoint(provider, true, io.env);
    const listed = await (deps.listModels ?? listModels)(provider, { apiKey, baseUrl, timeout });
    if (listed === null) return null;
    return provider === "openai" ? textModels(listed) : listed;
  } catch (error) {
    if (error instanceof ModelListError || error instanceof AuthError) return null;
    throw error;
  }
}

/** The saved connections a run uses: each provider's default, unless this yian can't run it. */
function defaultConnections({ connections, providerDefaults }: StoreState): SavedConnection[] {
  return connections.filter((each) => providerDefaults[each.provider] === each.name && isUsableConnection(each));
}

/** The providers with a usable login saved in `io.env`'s store; null when it can't be read. */
export function savedLogins(io: Pick<CliIo, "env">): ReadonlySet<string> | null {
  try {
    const state = new ConnectionStore(null, { env: io.env }).read();
    return new Set(defaultConnections(state).map(({ provider }) => provider));
  } catch (error) {
    if (error instanceof AuthError) return null;
    throw error;
  }
}

/**
 * List, set up, choose the default among, or remove saved provider logins.
 *
 * `yian auth` lists the saved logins and the default.
 *
 * `yian auth PROVIDER` saves the provider's credential, model and endpoint as the connection named
 * after it; it becomes the default only when no default is saved. The endpoint is where the
 * credential was checked: the provider's base-URL variable, such as `ANTHROPIC_BASE_URL`, when
 * set. openai signs in with a subscription or an API key. Other providers read the key from their
 * environment variable or a hidden prompt; ollama takes none, and vllm's is optional unless
 * `--api-key-env` names its variable. A model the provider doesn't list, and every Azure
 * deployment, must answer one short prompt before the login is saved. azure also needs
 * `OPENAI_API_VERSION` set.
 *
 * An openai API key may be saved with `--organization` and `--project`, and every provider sent a
 * key with `--header`; the model listing and the reply check send them too. Values never come from
 * the command line: `--header NAME=VARIABLE` reads one from an environment variable, and
 * `--header NAME` from a hidden prompt. Each save states them again: a save without them keeps
 * none.
 *
 * `yian auth NAME --default` makes a saved login the default. `yian auth NAME --remove` deletes
 * one saved login. `yian auth --remove --auth-file F` deletes the whole file F, a version 1 or
 * damaged one too.
 *
 * `--auth-file F` makes every form use the file F instead of `$YIAN_AUTH_FILE` or
 * `~/.config/yian/auth.json`. `--json` prints one `yian.cli.v1` document on stdout for `--remove`:
 * success, or the error that failed it. For `openai --method subscription --login device` it
 * prints JSON lines: the code to enter, a waiting line, then the saved models or the error;
 * SIGTERM or SIGINT stops the sign-in, saving nothing, with exit 130.
 *
 * A failed or cancelled setup leaves the saved logins unchanged.
 *
 * @returns 0; 1 when the command fails or is cancelled (saved logins stay unchanged); 130 when a
 *   `--json` command is stopped by a signal.
 * @throws {UsageError} `--json` is given to another form.
 */
export async function auth(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const provider = command.args["provider"] as string | undefined;
  const o = command.options;
  const options: AuthOptions = {
    method: o["method"] as string | undefined,
    login: o["login"] as string | undefined,
    model: o["model"] as string | undefined,
    apiKeyEnv: o["api-key-env"] as string | undefined,
    endpoint: o["endpoint"] as string | undefined,
    organization: o["organization"] as string | undefined,
    project: o["project"] as string | undefined,
    header: (o["header"] as string[] | undefined) ?? [],
    default: o["default"] === true,
    remove: o["remove"] === true,
  };
  const json = o["json"] === true;
  // A removal refuses setup options, so its error is the plain document even when they describe a
  // device sign-in.
  const device =
    (provider ?? "").toLowerCase() === "openai" &&
    options.method === "subscription" &&
    options.login === "device" &&
    !options.remove;
  if (json && !(options.remove || device)) {
    throw new UsageError("Invalid value: --json applies to --remove and to openai --method subscription --login device");
  }
  const stop = new AbortController();
  // Only the JSON device sign-in handles SIGTERM; every form takes Ctrl-C.
  const names: NodeJS.Signals[] = json && device ? ["SIGTERM", "SIGINT"] : ["SIGINT"];
  const authFile = (o["auth-file"] as string | undefined) ?? null;
  const open = (path: string | null) => new ConnectionStore(path, { env: io.env, signal: stop.signal });
  const terminal =
    deps.terminal !== undefined ? deps.terminal : io.stdin.isTTY === true ? new Terminal({ input: io.stdin }) : null;
  const ctx: SetupContext = { io, deps, terminal, signal: stop.signal };
  // Installed right before the `try` whose `finally` removes them.
  const off = stopOnSignals(stop, deps.signals ?? process, names);
  try {
    if (provider === undefined) {
      const { method, login, model, apiKeyEnv, endpoint, organization, project } = options;
      const setup =
        [method, login, model, apiKeyEnv, endpoint, organization, project].some((value) => value !== undefined) ||
        options.header.length > 0;
      if (options.remove && authFile !== null) {
        if (options.default || setup) {
          throw new AuthError(
            "--remove without a provider deletes the whole --auth-file; it takes no --default or setup option",
          );
        }
        const store = open(authFile);
        let embedding: string | null = null;
        try {
          embedding = store.read().defaultEmbedding;
        } catch (error) {
          // A damaged file is deleted all the same: that is how it is fixed.
          if (!(error instanceof AuthError)) throw error;
        }
        await store.delete();
        const also = embedding === null ? "" : `, and its default embedding model ${embedding}`;
        if (json) await printJson({ ok: true }, io.stdout);
        else await io.stdout.write(`${forTerminal(`Removed the saved logins in ${authFile}${also}`, io.stdout)}\n`);
        return 0;
      }
      if (options.default || options.remove || setup) {
        throw new AuthError("Name a provider: yian auth <provider> [options]");
      }
      await list(open(authFile), io);
      return 0;
    }
    const [name, sources] = checkOptions(provider, options, ctx);
    if (json && device) {
      await signInLines(authFile, options.model, io, deps, stop.signal);
      return 0;
    }
    const store = open(authFile);
    if (options.remove) {
      const cleared = await store.remove(name);
      if (json) {
        await printJson({ ok: true }, io.stdout);
        return 0;
      }
      await io.stdout.write(`Removed the saved ${name} login\n`);
      if (cleared.default) await io.stdout.write(`${NO_DEFAULT}\n`);
      return 0;
    }
    if (options.default) {
      await store.setDefault(name);
      await io.stdout.write(`Default connection: ${name}\n`);
      return 0;
    }
    await saveLogin(store, name, options, sources, ctx);
    return 0;
  } catch (error) {
    if (stop.signal.aborted) {
      // A stopped --json command exits 130 and writes no document.
      if (json) return 130;
      await io.stderr.write(`${CANCELLED}\n`);
      return 1;
    }
    if (!(error instanceof AuthError)) throw error;
    if (json) {
      const failure = { code: "auth.failed", message: error.message };
      // Device sign-in writes JSON lines, so its error is an event line too.
      await printJson(device ? { event: "error", error: failure } : { error: failure }, io.stdout);
    } else {
      await io.stderr.write(`${forTerminal(error.message, io.stderr)}\n`);
    }
    return 1;
  } finally {
    off();
    terminal?.close();
  }
}

/** One problem in an `llm_config` layer: the field it is at (`null` for none) and what is wrong. */
export interface ConfigProblem {
  field: string | null;
  message: string;
}

/**
 * Check a host `llm_config` layer as a run does and return its errors: the check `configCheck`
 * runs.
 *
 * A credential field (`credentialFieldError`) is reported by name. No key the host chose is, since
 * a pasted key could be the name: an unknown top-level key is reported without its name, a provider
 * block reports its own unknown keys at the object holding them, and a mapping field
 * (`openai.metadata`) reports a bad entry at the field, without the entry's key. When the layer
 * sets both the provider and the model, its block is then checked against the model's API as if no
 * flow or agent layer overrides either, so a layer a run with such overrides accepts can still be
 * refused here.
 *
 * @returns Each distinct error, where `field` is the error's location joined with `.` (up to the
 *   mapping, for a mapping field's entry), or `null` for an unknown top-level key, a plain
 *   `RangeError` or a model-level error, and the block's name for a block the model's API can't
 *   take; empty when the layer is valid.
 */
export function configErrors(layer: Readonly<Record<string, unknown>>): ConfigProblem[] {
  let config: LLMConfig;
  try {
    config = new LLMConfig(layer);
  } catch (error) {
    if (error instanceof ValidationError) {
      const errors: ConfigProblem[] = [];
      const seen = new Set<string>();
      for (const issue of error.issues) {
        // A key the host chose is never named: an unknown key, at the top level or in a provider
        // block, or the key of a mapping field's entry. A pasted key could be the name.
        const entry =
          issue.type === "extra_forbidden" && issue.loc.length === 1
            ? { field: null, message: EXTRA_FIELD }
            : {
                field: (issue.unnamedLoc ?? issue.loc).join(".") || null,
                message: issue.unnamedError ?? issue.msg.replace(/^Value error, /, ""),
              };
        const key = JSON.stringify([entry.field, entry.message]);
        if (!seen.has(key)) {
          seen.add(key);
          errors.push(entry);
        }
      }
      return errors;
    }
    if (error instanceof RangeError) return [{ field: null, message: error.message }];
    throw error;
  }
  const { provider, model } = config;
  // A run refuses this only on the merged config, so the host layer would otherwise pass here.
  // The model is a value, which this check's messages never show.
  const blockError =
    provider !== null && model !== null
      ? responsesBlockError(provider, model, config.api, config.blockFor(provider), "the layer's model")
      : null;
  return blockError === null ? [] : [{ field: provider, message: blockError }];
}

/**
 * Check the host llm_config layer given as a JSON object on stdin.
 *
 * The layer is checked as a run checks the llm_config it is given; values never appear in the
 * errors. Prints a `yian.cli.v1` document `{ok, errors}` with `--json`, else "ok" or one error
 * per line on stderr.
 *
 * @returns 0, or 1 when the layer has errors.
 * @throws {UsageError} stdin is not a JSON object.
 */
export async function configCheck(command: ParsedArgs, io: CliIo): Promise<number> {
  const text = stdinText(await readStdin(io.stdin));
  let layer: unknown = null;
  if (text !== null) {
    try {
      layer = parseJson(text, "plain");
    } catch {
      // Not JSON: refused below like any other non-object.
    }
  }
  if (!isRecord(layer)) throw new UsageError("Invalid value: stdin must be a JSON object (an llm_config layer)");
  const errors = configErrors(layer);
  if (command.options["json"] === true) {
    await printJson({ ok: errors.length === 0, errors }, io.stdout);
  } else if (errors.length === 0) {
    await io.stdout.write("ok\n");
  } else {
    // No line quotes a key the host chose; still, on a terminal any control character shows, not acts.
    const line = ({ field, message }: ConfigProblem) => showForTerminal(field ? `${field}: ${message}` : message, io.stderr);
    await io.stderr.write(errors.map((error) => `${line(error)}\n`).join(""));
  }
  return errors.length === 0 ? 0 : 1;
}

/**
 * Save `provider/model` in the auth store as the embedding model a new VectorDB memory is made with
 * when the run gives no `--embedding`. `YIAN_DEFAULT_EMBEDDING`, when set, still wins; the command
 * then says so on stderr. Without a model, print the default a run would use and where it comes
 * from: `YIAN_DEFAULT_EMBEDDING`, the store's file, or none.
 *
 * @returns 0, or 1 when the store can't be read or written.
 * @throws {UsageError} The model isn't `provider/model` on a provider with embeddings.
 */
export async function configEmbedding(command: ParsedArgs, io: CliIo): Promise<number> {
  const given = command.args["model"] as string | undefined;
  let model: EmbeddingModel | null = null;
  try {
    if (given !== undefined) model = embeddingModel(given);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    throw new UsageError(`Invalid value for 'MODEL': ${error.message}`);
  }
  const store = new ConnectionStore(null, { env: io.env });
  const text = model === null ? null : `${model.provider}/${model.model}`;
  try {
    if (text === null) return await showEmbedding(io, store);
    await store.setDefaultEmbedding(text);
  } catch (error) {
    if (!(error instanceof AuthError)) throw error;
    await io.stderr.write(`${forTerminal(error.message, io.stderr)}\n`);
    return 1;
  }
  await io.stdout.write(`saved the default embedding model ${forTerminal(text, io.stdout)}\n`);
  const set = io.env("YIAN_DEFAULT_EMBEDDING");
  if (set) {
    await io.stderr.write(`YIAN_DEFAULT_EMBEDDING=${forTerminal(set, io.stderr)} is set, and runs use it instead\n`);
  }
  return 0;
}

/** Print the default embedding model a run would use and where it comes from; return 0. */
async function showEmbedding(io: CliIo, store: ConnectionStore): Promise<number> {
  const set = io.env("YIAN_DEFAULT_EMBEDDING");
  const saved = set ? null : store.read().defaultEmbedding;
  const line = set
    ? `default embedding model: ${set}, from YIAN_DEFAULT_EMBEDDING`
    : saved !== null
      ? `default embedding model: ${saved}, saved in ${store.path}`
      : "no default embedding model; set one with `yian config embedding provider/model`";
  await io.stdout.write(`${forTerminal(line, io.stdout)}\n`);
  return 0;
}

/**
 * List the supported providers, the login kinds each takes, and its API-key variable.
 *
 * The login kinds are those `yian auth` can save: openai also takes a subscription, ollama takes
 * no key, and vllm's key is optional.
 */
export async function providers(command: ParsedArgs, io: CliIo): Promise<number> {
  const listed = SUPPORTED_LLM_PROVIDERS.map((name) => {
    let methods: string[];
    if (name === "openai") methods = ["api-key", "subscription"];
    else if (name === "ollama") methods = ["none"];
    else if (OPTIONAL_API_KEY_PROVIDERS.has(name)) methods = ["api-key", "none"];
    else methods = ["api-key"];
    return { name, methods, api_key_env: PROVIDER_API_KEY_ENV[name] ?? null };
  });
  if (command.options["json"] === true) {
    await printJson({ providers: listed }, io.stdout);
    return 0;
  }
  for (const provider of listed) {
    const suffix = provider.api_key_env ? ` (${apiKeyEnvNames(provider.name).join(" or ")})` : "";
    await io.stdout.write(`${provider.name}: ${provider.methods.join(", ")}${suffix}\n`);
  }
  return 0;
}

/**
 * Return the models the openai subscription login in `authFile` offers, in its order: the one
 * that is openai's default.
 *
 * An expiring token is refreshed first. The store's lock wait, each request and the whole listing
 * get `timeoutMs` milliseconds.
 *
 * @throws {AuthError} There is no openai subscription login, or the store, the refresh or the
 *   listing failed.
 * @throws {TimeoutError} `timeoutMs` passed first.
 */
async function subscriptionModels(
  authFile: string,
  timeoutMs: number,
  io: CliIo,
  deps: AuthDeps,
): Promise<readonly string[]> {
  const timedOut = new TimeoutError("The model listing timed out");
  return withDeadline(timeoutMs, timedOut, deps.scheduler ?? realScheduler, async (signal) => {
    try {
      const store = new ConnectionStore(authFile, { env: io.env, signal, lockTimeoutMs: timeoutMs });
      const saved = defaultConnections(store.read()).find(({ provider }) => provider === "openai");
      if (saved?.method !== "subscription") {
        throw new AuthError(`There is no saved openai subscription login in ${authFile}`);
      }
      const service = (deps.openAIAuth ?? newOpenAIAuth)({ signal, requestTimeoutMs: timeoutMs });
      const { credentials } = await store.credentials(saved.id, {
        name: saved.name,
        refresh: (old) => service.refresh(old),
      });
      // A subscription's credential is OAuth, and its id keeps its method.
      return await service.subscriptionModels(credentials as OAuthCredentials);
    } catch (error) {
      // Whatever a call cut short by the deadline rejects with, the deadline is the cause.
      if (signal.aborted) throw timedOut;
      if (!(error instanceof ConnectionFault)) throw error;
      // Its message is a run's.
      throw new AuthError(
        error.code === "provider.connection_missing"
          ? `There is no saved openai subscription login in ${authFile}`
          : `The saved openai subscription login in ${authFile} changed meanwhile; run the command again`,
        { cause: error },
      );
    }
  });
}

/** A model a saved login offers, as `loginModels` lists it. */
export interface LoginModel {
  readonly provider: string;
  readonly model: string;
}

/**
 * The models the saved logins of `io.env`'s store offer, for `yian chat`'s `/model`: for each login a
 * run uses (each provider's default), in the store's order, its saved model, then the others its
 * listing gives (an openai subscription's, or its own endpoint's). A login whose listing fails, or
 * that has none (azure), offers its saved model only, and `failed` names its provider. Each listing
 * gets `timeout` seconds.
 */
export async function loginModels(
  io: CliIo,
  deps: AuthDeps = {},
  timeout: number = current().modelListTimeoutSeconds,
): Promise<{ models: LoginModel[]; failed: string[] }> {
  const store = new ConnectionStore(null, { env: io.env });
  const failed: string[] = [];
  const lists = await Promise.all(
    defaultConnections(store.read()).map(async ({ id, name, provider, method, model: saved }) => {
      let listed: readonly string[] = [];
      try {
        if (method === "subscription") {
          listed = await subscriptionModels(store.path, timeoutMilliseconds(timeout), io, deps);
        } else if (provider !== "azure") {
          // One read gives the key and the endpoint it may go to.
          const { connection, credentials } = await store.credentials(id, { name });
          const key = credentials instanceof ApiKeyCredentials ? credentials : null;
          listed = (await (deps.listModels ?? listModels)(provider, {
            apiKey: key?.apiKey ?? null,
            headers: key === null ? null : Object.fromEntries(key.headers),
            organization: connection.organization,
            project: connection.project,
            baseUrl: connection.endpoint,
            timeout,
          })) ?? [];
          if (provider === "openai") listed = textModels(listed);
        }
      } catch (error) {
        const listing = error instanceof TimeoutError || error instanceof ModelListError;
        if (!(listing || error instanceof AuthError)) throw error;
        failed.push(provider);
      }
      const names = [saved, ...listed.filter((model) => model !== saved)];
      return names.map((model) => ({ provider, model }));
    }),
  );
  return { models: lists.flat(), failed };
}

/**
 * List the models an openai subscription login or a provider's key offers.
 *
 * `yian models --auth-file F` lists the models the openai subscription login saved in F offers, in
 * its order, refreshing an expiring token first. `yian models --provider P` lists the model ids
 * P's host gives the key read from stdin (none when stdin is empty or a terminal), sorted;
 * `--base-url` lists another host, and for openai `OPENAI_BASE_URL` does when it is set. azure has
 * no model listing. `--timeout` (default 8) bounds the whole listing, in seconds. Prints a
 * `yian.cli.v1` document `{models}` or `{error: {code, message, status}}` with `--json`, else one
 * id per line, or the failure on stderr.
 *
 * @returns 0, or 1 when the listing fails.
 * @throws {UsageError} Not exactly one of `--auth-file` and `--provider` is given, `--base-url`
 *   comes without `--provider`, the provider isn't supported, `--timeout` isn't a finite number
 *   above 0, or stdin isn't text.
 */
export async function models(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const authFile = command.options["auth-file"] as string | undefined;
  let provider = command.options["provider"] as string | undefined;
  const baseUrl = command.options["base-url"] as string | undefined;
  const timeout = (command.options["timeout"] as number | undefined) ?? current().modelListTimeoutSeconds;
  if ((authFile === undefined) === (provider === undefined)) {
    throw new UsageError("Invalid value: Give exactly one of --auth-file and --provider");
  }
  if (baseUrl !== undefined && provider === undefined) {
    throw new UsageError("Invalid value: --base-url applies only to --provider");
  }
  if (provider !== undefined) {
    provider = provider.toLowerCase();
    if (!(SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(provider)) {
      throw new UsageError(`Invalid value: Unsupported provider; choose one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`);
    }
  }
  if (!Number.isFinite(timeout) || timeout <= 0) {
    throw new UsageError("Invalid value: --timeout must be a finite number of seconds above 0");
  }
  let error: { code: string; message: string; status: bigint | null } | null = null;
  let listed: readonly string[] | null = null;
  if (provider !== undefined) {
    let key: string | null = null;
    if (io.stdin.isTTY !== true) {
      const text = stdinText(await readStdin(io.stdin));
      if (text === null) throw new UsageError("Invalid value: stdin must be the API key as text");
      key = text.trim() || null;
    }
    try {
      // Runs with an openai key go to OPENAI_BASE_URL when it is set, so its key must not go to OpenAI's host.
      const listedUrl = baseUrl ?? ((provider === "openai" && io.env("OPENAI_BASE_URL")) || null);
      listed = await (deps.listModels ?? listModels)(provider, { apiKey: key, baseUrl: listedUrl, timeout });
    } catch (failure) {
      if (!(failure instanceof ModelListError)) throw failure;
      error = {
        code: failure.timedOut ? "models.timeout" : "models.failed",
        message: `Couldn't list the ${provider} models: ${failure.message}`,
        status: failure.status === null ? null : BigInt(failure.status),
      };
    }
  } else {
    const timeoutMs = timeoutMilliseconds(timeout);
    try {
      listed = await subscriptionModels(authFile!, timeoutMs, io, deps);
    } catch (failure) {
      if (failure instanceof TimeoutError) {
        error = {
          code: "models.timeout",
          message: "Couldn't list the openai subscription models: timed out",
          status: null,
        };
      } else if (failure instanceof AuthError) {
        error = {
          code: "models.failed",
          message: `Couldn't list the openai subscription models: ${failure.message}`,
          status: failure.status === null ? null : BigInt(failure.status),
        };
      } else {
        throw failure;
      }
    }
  }
  const json = command.options["json"] === true;
  if (error !== null) {
    if (json) await printJson({ error }, io.stdout);
    else await io.stderr.write(`${forTerminal(error.message, io.stderr)}\n`);
    return 1;
  }
  if (json) await printJson({ models: listed === null ? null : [...listed] }, io.stdout);
  else if (listed === null) await io.stderr.write(`${provider} has no model listing\n`);
  // One write for the whole listing: a write per id costs a round trip each on long lists.
  else if (listed.length > 0) await io.stdout.write(listed.map((model) => `${forTerminal(model, io.stdout)}\n`).join(""));
  return 0;
}
