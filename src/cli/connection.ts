/**
 * Saved connections and signing in to them, `llm_config` checks, the default embedding model, the
 * provider list, and model listings.
 *
 * `connectionAdd`, `connectionList`, `connectionCheck`, `connectionRemove`, `connectionDefault` and
 * `connectionRename` (`yian connection`) work on the store at `--auth-file`, `$YIAN_AUTH_FILE` or the default path, and so does `auth`, whose
 * logins are the connections named after their providers. Both sign in through `saveLogin`, which
 * checks a login in a temporary store before it is saved. With `--json` each prints one
 * `yian.cli.v1` document, and an OpenAI device sign-in JSON lines.
 * `configCheck` checks a host `llm_config` layer read from stdin, `configEmbedding` saves the
 * default embedding model in the same store, `providers` lists the providers
 * and the login kinds `auth` can save for each, and `models` (`yian models`) lists the models a
 * saved connection or a provider's key is offered.
 */

import { spawn } from "node:child_process";
import type { EventEmitter } from "node:events";
// The default import keeps calls patchable by test spies.
import fs from "node:fs";
import { join } from "node:path";

import { current } from "../defaults.ts";
import { compareCodeUnits, reprText, shellQuote } from "../diagnostics.ts";
import { headerValueProblem } from "../llm/auth.ts";
import type { EmbeddingModel } from "../llm/embeddings.ts";
import { ProviderError } from "../llm/errors.ts";
import { collect } from "../llm/events.ts";
import { Message, Request, TextPart } from "../llm/messages.ts";
import {
  apiKeyEnvNames,
  AZURE_AD_TOKEN_ENV,
  ENV_CONNECTION_VARIABLES,
  OPTIONAL_API_KEY_PROVIDERS,
  PROVIDER_API_KEY_ENV,
} from "../llm_clients/api_key_env.ts";
import { checkConnectionName, isUsableConnection } from "../llm_clients/auth/common.ts";
import {
  type AddedConnection,
  ApiKeyCredentials,
  AuthError,
  type ConnectionFields,
  ConnectionFault,
  ConnectionStore,
  type DeletedStore,
  type OAuthCredentials,
  OpenAIAuth,
  type SavedConnection,
  type StoreState,
} from "../llm_clients/auth/index.ts";
import { checkReplaces, makeLoginFolder } from "../llm_clients/auth/store.ts";
import {
  isProvider,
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
  validateOrganization,
} from "../llm_clients/connection_settings.ts";
import {
  checkedUrl,
  connectionRecord,
  ConnectionSnapshot,
  connectionSnapshot,
  connectionView,
  embeddingModel,
  envConnections,
  keyedEndpoint,
  keylessEndpoint,
  type NamedConnection,
} from "../llm_clients/connection.ts";
import { defaultEndpoint, prefersResponses } from "../llm_clients/endpoints.ts";
import { chatModelFromConfig, warnOnce } from "../llm_clients/factory.ts";
import { listConnectionModels, listModels, ModelListError } from "../llm_clients/model_list.ts";
import { ValidationError } from "../llm_clients/provider_blocks.ts";
import { redactKeys } from "../llm_clients/redact.ts";
import { realScheduler, type Scheduler, withDeadline } from "../platform.ts";
import { isRecord } from "../typesys/index.ts";
import { parseJson } from "../typesys/json.ts";
import { Terminal } from "./terminal.ts";
import { showForTerminal } from "./sanitize.ts";
import {
  type CliIo,
  forTerminal,
  osReason,
  type ParsedArgs,
  printJson,
  stopOnSignals,
  UsageError,
  type Writer,
} from "./utils.ts";

const KINDS: Readonly<Record<string, string>> = { api_key: "api-key", subscription: "subscription", none: "none" };
const CANCELLED = "Authentication cancelled; the previous login is unchanged";
/** What a stopped edit of the store prints: its wait for the store's lock ended, so it wrote nothing. */
const EDIT_CANCELLED = "Cancelled; nothing was changed";
/** What a stopped `connectionCheck` prints; a token it had begun to refresh is saved. */
const CHECK_CANCELLED = "Check cancelled";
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
    scheduler?: Scheduler;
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
  /** Where `auth` listens for SIGINT, and for SIGTERM and SIGHUP during a sign-in; defaults to `process`. */
  signals?: Pick<EventEmitter, "on" | "off">;
}

/** The real OpenAI authentication service, the default of `AuthDeps.openAIAuth`. */
const newOpenAIAuth: NonNullable<AuthDeps["openAIAuth"]> = (options) => new OpenAIAuth(options);

/** How a message names the commands that change the saved connection `name`, quoted. */
interface Commands {
  add(name: string): string;
  /** Make it the default, and its provider's. */
  setDefault(name: string): string;
  /** Make it its provider's default only. */
  setProviderDefault(name: string): string;
  remove(name: string): string;
}

/** `yian connection`'s commands on the store the options `o` name (`commandStore`). */
function connectionCommands(o: ParsedArgs["options"]): Commands {
  const authFile = o["auth-file"] as string | undefined;
  const at = authFile === undefined ? "" : ` --auth-file ${shellQuote(authFile)}`;
  const command = (words: string) => `\`yian connection ${words}${at}\``;
  return {
    add: (name) => command(`add ${name}`),
    setDefault: (name) => command(`default ${name}`),
    setProviderDefault: (name) => command(`default ${name} --provider-only`),
    remove: (name) => command(`remove ${name}`),
  };
}

/** `yian auth`'s commands, which name no `--auth-file`; `yian connection` has the rest. */
function authCommands(o: ParsedArgs["options"]): Commands {
  return {
    ...connectionCommands(o),
    setDefault: (name) => `'yian auth ${name} --default'`,
    remove: (name) => `'yian auth ${name} --remove'`,
  };
}

/** The line that says the store is empty. */
function noneSaved(commands: Commands): string {
  return `No connection is saved; add one with ${commands.add("NAME")}\n`;
}

/** The line that says the store has no default connection. */
function noDefault(commands: Commands): string {
  return `No default connection is saved; choose one with ${commands.setDefault("<name>")}\n`;
}

/** The line that offers a default when the store has none: one of its `connections`, or a new one if none can be. */
function offerDefault(commands: Commands, connections: readonly SavedConnection[]): string {
  if (connections.length === 0) return noneSaved(commands);
  if (connections.some(isUsableConnection)) return noDefault(commands);
  return `This yian can't use any saved connection; add one with ${commands.add("NAME")}\n`;
}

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
  /** Whether to say which variable a key was read from. */
  saysVariable?: boolean;
}

/** A deadline passed before the work it bounds was done. */
class TimeoutError extends Error {
  override name = "TimeoutError";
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
    if (!key) continue;
    if (ctx.saysVariable) await ctx.io.stdout.write(`Using the ${provider} key in ${variable}\n`);
    return key;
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

/** Return a `--header` value that may be sent; the error shows neither it nor the header's name. */
function checkHeaderValue(value: string): string {
  const problem = headerValueProblem(value);
  if (problem !== null) throw new AuthError(`Invalid --header: the ${problem}`);
  return value;
}

/**
 * Check each `--header` and read the values given through environment variables.
 *
 * `NAME=VARIABLE` reads the value from that variable; `NAME` alone leaves it to a hidden prompt,
 * which needs a terminal. Messages never contain a value, the header's name or the variable's, since a
 * mistyped option may put a value in either place.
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
    if (seen.has(name.toLowerCase())) throw new AuthError("--header gives one name more than once (names ignore case)");
    seen.add(name.toLowerCase());
    if (variable === null) {
      if (ctx.terminal === null) {
        throw new AuthError(
          "--header NAME reads its value from a hidden prompt, which needs a terminal; " +
            "use --header NAME=VARIABLE to read it from a variable",
        );
      }
      sources.set(name, null);
      continue;
    }
    if (!variable) throw new AuthError("--header NAME=VARIABLE needs an environment variable name");
    const value = ctx.io.env(variable);
    if (!value) throw new AuthError("The environment variable given for --header is not set");
    sources.set(name, checkHeaderValue(value));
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
      if (!value) throw new AuthError("Authentication cancelled; no header value was given");
      checkHeaderValue(value);
    }
    values[name] = value;
  }
  return asAuthError("Invalid --header: ", () => validateHeaders(values, provider));
}

/**
 * Throw if `endpoint`, `--organization`, `--project` or a `--header` contains `key`, pasted there by mistake:
 * run logs hold a connection's endpoint, organization, project and headers' names. Messages never say where in
 * the text. A key under 8 characters is no secret, as in `secretFormsOf`, and may well be part of an address:
 * `local`, of `localhost`.
 */
function checkKeyApart(
  key: string,
  endpoint: string,
  { organization, project, header }: Pick<LoginOptions, "organization" | "project" | "header">,
): void {
  if (key.length < 8) return;
  if (endpoint.includes(key)) {
    throw new AuthError("The endpoint contains the API key, which run logs would show; leave the key out of it");
  }
  for (const [option, value] of [["--organization", organization], ["--project", project]] as const) {
    if (value?.includes(key)) throw new AuthError(`${option} contains the API key, which run logs would show; give the id`);
  }
  if (header.some((spec) => spec.includes(key))) {
    throw new AuthError(
      "A --header contains the API key, which run logs would show; give the header's name, and its value at the " +
        "prompt or in a variable",
    );
  }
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
 * with it: `given` (`--endpoint`), else its base-URL variable when set, else its built-in endpoint.
 * Azure's is asked for.
 *
 * @throws {AuthError} The URL can't be called, saved, or sent a key; the message names the option or
 *   the variable, never its value.
 */
function signInEndpoint(provider: string, keyed: boolean, env: CliIo["env"], given?: string): string {
  return asAuthError("", () => {
    if (given !== undefined) {
      return checkedUrl("--endpoint", () => {
        if (provider === "azure") return validateBaseUrl(given);
        validateEndpoint(given, { plainHttp: !keyed });
        return provider === "ollama" ? splitOllamaBaseUrl(given)[0] : given;
      });
    }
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

/** The settings a line of a listing shows of a connection; never a secret, only a header's name. */
function shownSettings({ model, endpoint, organization, project, headerNames }: NamedConnection): string[] {
  const shown = model === null ? [] : [`model ${model}`];
  shown.push(`endpoint ${endpoint}`);
  if (organization !== null) shown.push(`organization ${organization}`);
  if (project !== null) shown.push(`project ${project}`);
  if (headerNames.length > 0) shown.push(`headers ${headerNames.join(", ")}`);
  return shown;
}

/** The variables set in `env` that override the store's default connection or its model. */
function overrides(env: CliIo["env"]): string[] {
  return ["YIAN_DEFAULT_PROVIDER", "YIAN_DEFAULT_CONNECTION", "YIAN_DEFAULT_MODEL"].filter((name) => env(name));
}

/** The line that says which `overrides` are set; empty for none. */
function overrideNote(env: CliIo["env"]): string {
  const names = overrides(env);
  if (names.length === 0) return "";
  const [is, override] = names.length === 1 ? ["is", "overrides"] : ["are", "override"];
  return `${names.join(" and ")} ${is} set in the environment and ${override} the saved choice\n`;
}

/** Print each saved login in `store` and the default without reading any credential. */
async function list(store: ConnectionStore, io: CliIo): Promise<void> {
  const state = store.read();
  if (state.connections.length === 0) {
    await io.stdout.write("No login is saved; run 'yian auth <provider>' to add one\n");
    return;
  }
  await io.stdout.write("Saved logins:\n");
  for (const connection of state.connections) {
    const { name, provider, method } = connection;
    const details = [KINDS[method], ...shownSettings(connection)];
    // `yian auth` names a login after its provider.
    if (provider !== name) details.unshift(provider);
    await io.stdout.write(`  ${name}: ${details.join(", ")}${name === state.default ? " (default)" : ""}\n`);
  }
  if (state.default === null) await io.stdout.write(noDefault(authCommands({})));
  await io.stdout.write(overrideNote(io.env));
}

/**
 * Refuse an Azure endpoint that a config's `base_url` could not name.
 *
 * @throws {AuthError} The endpoint is invalid.
 */
function checkEndpoint(endpoint: string): void {
  asAuthError("Invalid Azure endpoint: ", () => validateBaseUrl(endpoint));
}

/** What a sign-in is given besides its provider; an option not given is `undefined`. */
interface LoginOptions {
  /** `api_key`, `subscription` or `none`. */
  method?: string;
  /** `browser` or `device`. */
  login?: string;
  model?: string;
  apiKeyEnv?: string;
  endpoint?: string;
  organization?: string;
  project?: string;
  header: readonly string[];
}

/** The options of `yian auth` that `checkOptions` checks; its `method` is spelled `api-key`. */
interface AuthOptions extends LoginOptions {
  default: boolean;
  remove: boolean;
}

/** A login a sign-in got, before the check of its model. */
interface Login {
  fields: ConnectionFields;
  /** The models its endpoint lists; `null` when it has no listing, or the listing failed. */
  models: readonly string[] | null;
}

/** The methods a connection of `provider` can have. */
function loginMethods(provider: string): readonly string[] {
  if (provider === "openai") return ["api_key", "subscription"];
  if (provider === "ollama") return ["none"];
  return OPTIONAL_API_KEY_PROVIDERS.has(provider) ? ["api_key", "none"] : ["api_key"];
}

/**
 * Check `yian auth`'s options for `provider` and return the provider's name, or with `--default` and
 * `--remove` the saved login's, what its sign-in is given, and its headers (`checkLogin`).
 *
 * @throws {AuthError} The provider or an option does not apply, or as `checkLogin` throws.
 */
function checkOptions(
  provider: string,
  options: AuthOptions,
  ctx: SetupContext,
): [name: string, login: LoginOptions, sources: Map<string, string | null>] {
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
  if (options.default || options.remove) return [name, options, new Map()];
  if (!(SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(name)) {
    throw new AuthError(`Unsupported provider ${reprText(provider)}; choose one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`);
  }
  if (name !== "openai" && (method !== undefined || login !== undefined)) {
    throw new AuthError("--method and --login apply only to openai");
  }
  if (name !== "azure" && endpoint !== undefined) throw new AuthError("--endpoint applies only to azure");
  if (method !== undefined && method !== "subscription" && method !== "api-key") {
    throw new AuthError("Choose --method subscription or --method api-key");
  }
  const checked = { ...options, method: method === "api-key" ? "api_key" : method };
  return [name, checked, checkLogin(name, checked, ctx)];
}

/**
 * Check what a sign-in to the supported `provider` is given, before anything is asked or sent, and
 * return its headers (`headerSources`).
 *
 * Azure also needs `OPENAI_API_VERSION`. `organization` and `project` apply to an OpenAI API key,
 * and `header` to every provider sent a key.
 *
 * @returns Each header name with its value from the environment, or `null` to prompt.
 * @throws {AuthError} An option does not apply, a connection setting is invalid, or Azure lacks its
 *   API version.
 */
function checkLogin(provider: string, options: LoginOptions, ctx: SetupContext): Map<string, string | null> {
  const { method, login, apiKeyEnv, endpoint, organization, project, header } = options;
  if (apiKeyEnv !== undefined && !apiKeyEnv.trim()) throw new AuthError("--api-key-env needs an environment variable name");
  if (provider === "ollama" && apiKeyEnv !== undefined) throw new AuthError("ollama takes no API key; omit --api-key-env");
  if (login !== undefined && login !== "browser" && login !== "device") {
    throw new AuthError("Choose --login browser or --login device");
  }
  if (method !== undefined && method !== "subscription" && login !== undefined) {
    throw new AuthError("--login applies to subscription authentication");
  }
  if (organization !== undefined || project !== undefined) {
    if (provider !== "openai") throw new AuthError("--organization and --project apply only to openai");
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
    if (provider === "ollama") throw new AuthError("ollama takes no API key, so it takes no --header");
    if (method === "subscription" || method === "none") throw new AuthError("--header applies to API-key authentication");
  }
  if (provider === "azure") {
    // The Azure client reads the API version only from the environment.
    if (!ctx.io.env("OPENAI_API_VERSION")) {
      throw new AuthError("Azure needs OPENAI_API_VERSION set to its API version (runs read it too)");
    }
    if (endpoint !== undefined) checkEndpoint(endpoint);
  }
  return headerSources(header, provider, ctx);
}

/**
 * Sign in to OpenAI and choose a model its listing offers.
 *
 * An API key's login has the given organization, project and headers, which its model listing
 * sends too; a subscription takes none of them.
 *
 * @throws {AuthError} Sign-in, a setting, the listing, or the model choice fails.
 */
async function openaiLogin(
  options: LoginOptions,
  sources: ReadonlyMap<string, string | null>,
  ctx: SetupContext,
): Promise<Login> {
  const { organization, project } = options;
  let { method, login, model } = options;
  if (method === undefined) {
    const kind = await choose(
      "OpenAI authentication method:",
      ["subscription", "api-key"],
      { initial: "subscription", option: "--method" },
      ctx,
    );
    method = kind === "api-key" ? "api_key" : kind;
  }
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
    endpoint = signInEndpoint("openai", true, ctx.io.env, options.endpoint);
    // A required key is never null.
    const key = (await apiKey("openai", [options.apiKeyEnv ?? "OPENAI_API_KEY"], ctx))!;
    checkKeyApart(key, endpoint, options);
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
  return { fields: { provider: "openai", credentials, model, endpoint, organization, project }, models };
}

/**
 * Sign in to an OpenAI subscription by device code, writing JSON lines, and save the login as the
 * connection `name`.
 *
 * Writes a `code` line, a `waiting` line, and, once the login is saved with `model` or the
 * subscription's first model, a `done` line, which also holds what `saved` says of it. Aborting the
 * context's signal stops the sign-in before the store's rename, rejecting with its reason: nothing
 * is saved and no further line is written.
 *
 * @throws {AuthError} The store is unusable, `name` is another provider's, or sign-in, the listing
 *   or the model choice fails.
 */
async function signInLines(
  store: ConnectionStore,
  name: string,
  model: string | undefined,
  ctx: SetupContext,
  { makeDefault = false, saved = () => ({}) }: {
    makeDefault?: boolean;
    saved?: (added: AddedConnection) => Record<string, unknown>;
  } = {},
): Promise<void> {
  checkName(store, name, "openai");
  const { stdout } = ctx.io;
  const done = await withUnsaved(store, ctx, async (unsaved) => {
    const service = (ctx.deps.openAIAuth ?? newOpenAIAuth)({ signal: ctx.signal });
    const credentials = await service.deviceLogin(async (url, code) => {
      await printJson({ event: "code", user_code: code, verification_uri: url }, stdout);
      await printJson({ event: "waiting" }, stdout);
    });
    const models = await service.subscriptionModels(credentials);
    const chosen = model ?? models[0];
    if (chosen === undefined || !models.includes(chosen)) {
      throw new AuthError("The selected model is not available for this connection");
    }
    const login = { fields: { provider: "openai", credentials, model: chosen }, models };
    const added = await checkAndSave(store, unsaved, name, login, makeDefault, ctx);
    return { models: [...models], model: chosen, ...saved(added) };
  });
  await printJson({ event: "done", ...done }, stdout);
}

// The texts the reply check's other warnings have emitted, so each shows once per process.
const WARNED = new Set<string>();

/**
 * Send the model one short prompt and say why it failed, if it did.
 *
 * The model is built as a run of this connection alone builds it, so no other saved login, default
 * selection or environment credential takes part. The build and the call get
 * `YIAN_MODEL_CHECK_TIMEOUT_SECONDS` (30 by default) together on `deps.scheduler`.
 *
 * An Azure deployment goes where a run with no `api` sends it, by its name. When that is Chat
 * Completions and it refuses with HTTP 400, as Azure refuses an operation a deployment doesn't
 * serve, the Responses API is asked too; if it answers, a line on stdout says to set
 * `api: responses`, else the Chat Completions error is the one reported.
 *
 * @param store The store that holds the login. A subscription's refreshed token is saved there.
 * @param connection Its connection there, with the model to ask.
 * @param stop The command's stop.
 * @returns `null` when the model replied; otherwise the error's name and a short message without
 *   any credential the call sent.
 * @throws The stop's reason when `stop` aborts during the check.
 */
export async function modelAnswers(
  store: ConnectionStore,
  connection: SavedConnection,
  io: CliIo,
  deps: AuthDeps,
  stop: AbortSignal,
): Promise<string | null> {
  const { id, provider, model } = connection;
  const secrets = store.secrets(id);
  const connections = { [provider]: connectionRecord(connection, store.path) };
  const snapshot = new ConnectionSnapshot({ defaults: {}, providerModels: {}, connections });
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
            connections: store,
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
    // Read again: the call may have refreshed a token.
    const folded = redactKeys(message, [...secrets, ...store.secrets(id)]).split(/\s+/).filter(Boolean).join(" ");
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
 * Read a provider's key, endpoint and model, and list its models there.
 *
 * vLLM's key is optional unless the method, `apiKeyEnv` or headers ask for one, since headers are
 * sent only beside a key. The listing sends the headers, which are saved with the key.
 *
 * @throws {AuthError} A value is missing or invalid.
 */
async function providerLogin(
  provider: string,
  options: LoginOptions,
  sources: ReadonlyMap<string, string | null>,
  ctx: SetupContext,
): Promise<Login> {
  const { method, apiKeyEnv } = options;
  let { model, endpoint } = options;
  if (provider === "azure" && endpoint === undefined) {
    endpoint = await ask("Azure OpenAI endpoint (https://<resource>.openai.azure.com/):", "--endpoint", ctx);
    checkEndpoint(endpoint);
  }
  let key: string | null = null;
  if (provider !== "ollama" && method !== "none") {
    // Every provider but ollama has a key variable.
    const variables = apiKeyEnv === undefined ? apiKeyEnvNames(provider) : [apiKeyEnv];
    const optional =
      OPTIONAL_API_KEY_PROVIDERS.has(provider) && method === undefined && apiKeyEnv === undefined && sources.size === 0;
    key = await apiKey(provider, variables, ctx, { optional });
  }
  endpoint = signInEndpoint(provider, key !== null, ctx.io.env, endpoint);
  if (key !== null) checkKeyApart(key, endpoint, options);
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
  const credentials = key === null ? null : new ApiKeyCredentials(key, values);
  return { fields: { provider, credentials, model, endpoint }, models };
}

/**
 * Throw unless a connection of `provider` can be saved in `store` as `name`: before a sign-in, so an
 * unusable store or another provider's connection of that name is known before anything is sent.
 */
function checkName(store: ConnectionStore, name: string, provider: string): void {
  const saved = store.get(name);
  if (saved !== null) checkReplaces(saved, provider);
}

/**
 * Run `work` with an empty store of its own, in a private folder beside `store`: where a login stays until
 * it is checked. The folder is removed when `work` ends, or at once when the command is stopped.
 *
 * @throws {AuthError} The folder can't be made.
 */
async function withUnsaved<T>(
  store: ConnectionStore,
  { io, signal }: SetupContext,
  work: (unsaved: ConnectionStore) => Promise<T>,
): Promise<T> {
  const folder = makeLoginFolder(store);
  const remove = () => fs.rmSync(folder, { recursive: true, force: true });
  // At once on a stop: a second signal can end the process before the `finally`.
  const onStop = () => {
    try {
      remove();
    } catch {
      // The `finally` tries again and says so.
    }
  };
  signal.addEventListener("abort", onStop, { once: true });
  try {
    return await work(new ConnectionStore(join(folder, "auth.json"), { env: io.env, signal }));
  } finally {
    signal.removeEventListener("abort", onStop);
    try {
      remove();
    } catch (error) {
      await io.stderr.write(`Couldn't remove ${folder}, which may hold the login (${osReason(error as NodeJS.ErrnoException)}); delete it\n`);
    }
  }
}

/**
 * Check `login` and save it in `store` as the connection `name`, in two steps: it goes first to
 * `unsaved` (`withUnsaved`), where its model is checked, then from there to `store`. A failed or
 * stopped check leaves `store` as it was.
 *
 * A model its endpoint lists is accepted as is. Any other, and every Azure deployment, must answer
 * one short prompt.
 *
 * @throws {AuthError} The model didn't answer, `name` is another provider's, another command deleted the
 *   login meanwhile, or storage fails.
 */
async function checkAndSave(
  store: ConnectionStore,
  unsaved: ConnectionStore,
  name: string,
  { fields, models }: Login,
  makeDefault: boolean,
  { io, deps, signal }: SetupContext,
): Promise<AddedConnection> {
  await unsaved.add(name, fields);
  try {
    if (models === null || !models.includes(fields.model)) {
      const problem = await modelAnswers(unsaved, unsaved.require(name), io, deps, signal);
      if (problem !== null) throw new AuthError(`The model didn't answer: ${problem}; the previous login is unchanged`);
    }
    return await store.addFrom(unsaved, name, { makeDefault });
  } catch (error) {
    // `ConnectionStore.delete` of `store` takes the login too, and then neither step finds it.
    if (unsaved.get(name) !== null) throw error;
    throw new AuthError("Another command deleted this login while it was checked, so it isn't saved; sign in again");
  }
}

/**
 * Sign in to `provider` with `options` (`checkLogin` checked them) and save the login in `store` as the
 * connection `name`.
 *
 * @throws {AuthError} As `checkName`, `withUnsaved`, `openaiLogin`, `providerLogin` and `checkAndSave` do.
 */
async function saveLogin(
  store: ConnectionStore,
  name: string,
  provider: string,
  options: LoginOptions,
  sources: ReadonlyMap<string, string | null>,
  makeDefault: boolean,
  ctx: SetupContext,
): Promise<AddedConnection> {
  checkName(store, name, provider);
  // Made before the sign-in, so a folder that can't be used never costs the user the login it gave.
  return withUnsaved(store, ctx, async (unsaved) => {
    const login =
      provider === "openai"
        ? await openaiLogin(options, sources, ctx)
        : await providerLogin(provider, options, sources, ctx);
    return checkAndSave(store, unsaved, name, login, makeDefault, ctx);
  });
}

/** `store` without the command's signal, to read what a change left: a stop now undoes nothing. */
function afterChange(store: ConnectionStore, io: CliIo): ConnectionStore {
  return new ConnectionStore(store.path, { env: io.env });
}

/**
 * Return what `read` returns once a change is made. An `AuthError` it throws is rethrown after `done`, what
 * the change did, so a store that can't be read again doesn't hide it.
 */
function onceDone<T>(done: string, read: () => T): T {
  try {
    return read();
  } catch (error) {
    if (error instanceof AuthError) throw new AuthError(`${done}, but then: ${error.message}`);
    throw error;
  }
}

/**
 * Return the name of the connection a run on `provider` uses: its saved default, else the
 * environment's, `env:` and a variable; null for none.
 */
function usedOn(provider: string, { providerDefaults }: StoreState, env: CliIo["env"]): string | null {
  const saved = providerDefaults[provider];
  if (saved !== undefined) return saved;
  // An Azure run takes the token before the key, though only a call that names the token's connection gets it.
  if (provider === "azure" && env(AZURE_AD_TOKEN_ENV)) return `env:${AZURE_AD_TOKEN_ENV}`;
  return connectionView(false, env).providerDefault(provider);
}

/**
 * Return what a run started now takes from `store` and `env`, or the line that says why none can start, such
 * as a wrong `YIAN_DEFAULT_PROVIDER`.
 */
function runStart(store: ConnectionStore, env: CliIo["env"]): ConnectionSnapshot | string {
  try {
    return connectionSnapshot({ store, env });
  } catch (error) {
    if (error instanceof RangeError) return `No run can start: ${error.message}\n`;
    throw error;
  }
}

/** `usedOn` for a run started now, null too when it would fail: its variables are refused, or no run can start. */
function canUseOn(provider: string, store: ConnectionStore, env: CliIo["env"]): string | null {
  if (typeof runStart(store, env) === "string") return null;
  const used = usedOn(provider, store.read(), env);
  return used !== null && envConnections(env).refused.has(used) ? null : used;
}

/** What to say of runs that use the connection `name` (`usedOn`), such as "use 'work'". */
function usePhrase(name: string | null, env: CliIo["env"]): string {
  if (name === null) return "have no connection";
  if (!name.startsWith("env:")) return `use '${name}'`;
  const { connections, refused } = envConnections(env);
  const found = connections.get(name);
  if (found?.method === "none") return `use '${name}', the server at ${found.endpoint}`;
  const what = name === `env:${AZURE_AD_TOKEN_ENV}` ? "token" : "key";
  if (found !== undefined) return `use '${name}', the ${what} in your environment`;
  return `have only '${name}', from your environment. ${refused.get(name)}`;
}

/**
 * Return the lines, two at most, that say which connection runs use after a change of the connection
 * `name` of `provider`, as a run started now reads the store and the environment:
 *
 * - those on `provider`, when it isn't `name`, unless it was only `renamed`, which changes none of them;
 * - those that name no provider, when they fail or have no connection, or else with `showDefault`.
 *
 * They offer one command at most, which puts right all they say.
 */
function runsNow(
  store: ConnectionStore,
  io: CliIo,
  commands: Commands,
  { name, provider }: { name: string; provider: string },
  { removed = false, renamed = false, showDefault = true }: {
    removed?: boolean;
    renamed?: boolean;
    showDefault?: boolean;
  } = {},
): string {
  const { env } = io;
  const now = afterChange(store, io);
  const state = now.read();
  const { connections, default: saved } = state;
  const usable = connections.filter(isUsableConnection);
  const snapshot = runStart(now, env);
  if (typeof snapshot === "string") return snapshot;
  const used = usedOn(provider, state, env);
  const unused = !removed && !renamed && used !== name;
  // Told that `name` isn't used, the user needs no default that works.
  const shown = showDefault && !unused;
  const variable = ["YIAN_DEFAULT_PROVIDER", "YIAN_DEFAULT_CONNECTION"].find((each) => env(each));
  const unnamed = snapshot.defaults.provider;

  let said = "";
  // Whether `said` offers the command, which then puts right the line before it too.
  let fixes = false;
  if (snapshot.defaultError !== null && variable !== undefined) {
    said = `${variable} names a connection runs can't use now, so runs that name no provider fail; change or unset it\n`;
  } else if (snapshot.defaultError !== null) {
    const failing = connections.find((each) => each.name === saved)!;
    const owner = failing.provider;
    let why = `the default connection '${saved}' isn't ${owner}'s default`;
    let fix = commands.setDefault(unused ? name : (state.providerDefaults[owner] ?? failing.name));
    if (!isUsableConnection(failing)) {
      why = `this yian can't use the default connection '${saved}'`;
      fix = commands.setDefault(usable.some((each) => each.name === name) ? name : "<name>");
      if (usable.length === 0) fix = commands.add("NAME --default");
    }
    said = `Runs that name no provider fail, as ${why}; fix it with ${fix}\n`;
    fixes = true;
  } else if (unnamed === undefined) {
    said = offerDefault(commands, connections);
    fixes = true;
  } else {
    const named = usedOn(unnamed, state, env);
    if (variable !== undefined && (named === null || named !== saved)) {
      const why = saved === null ? "is set" : `overrides the saved default '${saved}'`;
      const what = named === null ? `go to ${unnamed}, which has no connection` : usePhrase(named, env);
      if (named === null || shown) said = `${variable} ${why}, so runs that name no provider ${what}\n`;
    } else if (shown) {
      // No command outranks the variable.
      const change = named === name || variable !== undefined ? "" : ` (switch with ${commands.setDefault(name)})`;
      said = `Default connection: ${named}${change}\n`;
    }
  }

  if (unused) {
    // A default of another provider stays.
    const other = connections.some((each) => each.name === saved && each.provider !== provider);
    const change = other ? commands.setProviderDefault(name) : commands.setDefault(name);
    const fix = fixes ? "" : `; switch with ${change}`;
    return `Runs on ${provider} use its default connection '${used}', not '${name}'${fix}\n${said}`;
  }
  if (removed && (used === null || used.startsWith("env:"))) {
    const choose = !fixes && usable.some((each) => each.provider === provider);
    const fix = choose ? `; choose a saved one with ${commands.setProviderDefault("<name>")}` : "";
    return `Runs on ${provider} now ${usePhrase(used, env)}${fix}\n${said}`;
  }
  return said;
}

/**
 * Return the lines that say what a save leaves to know: that the key may be another account's, and which
 * connection runs use (`runsNow`).
 */
function saveNotes(store: ConnectionStore, io: CliIo, commands: Commands, added: AddedConnection): string {
  const { connection, keyChanged } = added;
  const runs = runsNow(store, io, commands, connection);
  if (!keyChanged) return runs;
  // The connection keeps its id, as yian can't tell a rotated key from another account's.
  return (
    "The key or a header value changed, and unfinished runs on this login go on with the new one; if it is " +
    `another account's, run ${commands.remove(connection.name)}, then sign in again\n${runs}`
  );
}

/**
 * Sign in to `provider` as `yian auth` does, save the login as the connection named after it, and say
 * so; returns the login's model.
 *
 * @throws {AuthError} As `saveLogin` does.
 */
async function authLogin(
  store: ConnectionStore,
  provider: string,
  options: LoginOptions,
  sources: ReadonlyMap<string, string | null>,
  commands: Commands,
  ctx: SetupContext,
): Promise<string> {
  const added = await saveLogin(store, provider, provider, options, sources, false, ctx);
  const { method, model } = added.connection;
  const what =
    provider === "openai" ? `OpenAI ${KINDS[method]} authentication` : `${provider} login (${KINDS[method]})`;
  await ctx.io.stdout.write(`Saved ${what} with model ${model}\n`);
  // What the store holds alone: `yian auth` doesn't say what the environment changes.
  await ctx.io.stdout.write(saveNotes(store, { ...ctx.io, env: () => undefined }, commands, added));
  return model;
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
  const [name, login, sources] = checkOptions(provider, { header: [], default: false, remove: false }, ctx);
  const store = new ConnectionStore(null, { env: io.env, signal });
  return authLogin(store, name, login, sources, authCommands({}), ctx);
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

/** The sign-in options of a command line, as given. */
function loginOptions(o: ParsedArgs["options"]): LoginOptions {
  return {
    method: o["method"] as string | undefined,
    login: o["login"] as string | undefined,
    model: o["model"] as string | undefined,
    apiKeyEnv: o["api-key-env"] as string | undefined,
    endpoint: o["endpoint"] as string | undefined,
    organization: o["organization"] as string | undefined,
    project: o["project"] as string | undefined,
    header: (o["header"] as string[] | undefined) ?? [],
  };
}

/**
 * The store a command line names: `--auth-file`'s, else the environment's.
 *
 * @throws {AuthError} `--auth-file` is empty.
 */
function commandStore(o: ParsedArgs["options"], { io, signal }: SetupContext): ConnectionStore {
  const path = o["auth-file"] as string | undefined;
  // Read as a path, it would be the current folder, and its lock a stray file beside it.
  if (path === "") throw new AuthError("--auth-file needs a path");
  return new ConnectionStore(path ?? null, { env: io.env, signal });
}

/**
 * Run a command's `work` until it ends or a signal of `names` (SIGINT, SIGTERM and SIGHUP unless given)
 * stops it, and return its exit code. `work` gets the terminal its prompts ask on and the command's
 * stop.
 *
 * An `AuthError` is printed on stderr, or with `json` on stdout as a document whose error code is
 * `code`, an `error` event line with `events`.
 *
 * @returns 0; 1 when `work` fails, or is stopped, which prints `cancelled`; 130, printing nothing, when a
 *   `json` command is stopped.
 */
async function guarded(
  io: CliIo,
  deps: AuthDeps,
  { json, code, events = false, cancelled = CANCELLED, names }: {
    json: boolean;
    code: string;
    events?: boolean;
    cancelled?: string;
    names?: readonly NodeJS.Signals[] | undefined;
  },
  work: (ctx: SetupContext) => Promise<void>,
): Promise<number> {
  const stop = new AbortController();
  const terminal =
    deps.terminal !== undefined ? deps.terminal : io.stdin.isTTY === true ? new Terminal({ input: io.stdin }) : null;
  // Installed right before the `try` whose `finally` removes them.
  const off = stopOnSignals(stop, deps.signals, names);
  try {
    await work({ io, deps, terminal, signal: stop.signal });
    return 0;
  } catch (error) {
    if (stop.signal.aborted) {
      if (json) return 130;
      await io.stderr.write(`${cancelled}\n`);
      return 1;
    }
    if (!(error instanceof AuthError)) throw error;
    if (json) {
      const failure = { code, message: error.message };
      await printJson(events ? { event: "error", error: failure } : { error: failure }, io.stdout);
    } else {
      await io.stderr.write(`${forTerminal(error.message, io.stderr)}\n`);
    }
    return 1;
  } finally {
    off();
    terminal?.close();
  }
}

/**
 * Delete the whole file of `store`, a version 1 or damaged one too. Returns what went
 * (`ConnectionStore.delete`) and the lines that say so, where `what` names the file's contents.
 */
async function removeAll(
  store: ConnectionStore,
  what: string,
): Promise<DeletedStore & { said: string }> {
  let embedding: string | null = null;
  try {
    embedding = store.read().defaultEmbedding;
  } catch (error) {
    // A damaged file is deleted all the same: that is how it is fixed.
    if (!(error instanceof AuthError)) throw error;
  }
  const { removed, signIns } = await store.delete();
  const also = embedding === null ? "" : `, and its default embedding model ${embedding}`;
  let said = `Removed the saved ${what} in ${store.path}${also}\n`;
  if (removed === null) said = `There was no file ${store.path} to remove\n`;
  if (removed === "link") said = `Removed the link ${store.path}, not the file it names\n`;
  if (signIns > 0) {
    said += `Removed what ${signIns === 1 ? "an unfinished sign-in" : `${signIns} unfinished sign-ins`} left beside it\n`;
  }
  return { removed, signIns, said };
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
  const options: AuthOptions = { ...loginOptions(o), default: o["default"] === true, remove: o["remove"] === true };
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
  const authFile = (o["auth-file"] as string | undefined) ?? null;
  // A sign-in handles every stop signal, so it always removes the folder it checks the login in;
  // another form takes only Ctrl-C.
  const signingIn = provider !== undefined && !options.default && !options.remove;
  const names = signingIn ? undefined : (["SIGINT"] as const);
  // Device sign-in writes JSON lines, so its error is an event line too.
  return guarded(io, deps, { json, code: "auth.failed", events: device, names }, async (ctx) => {
    const store = commandStore(o, ctx);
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
        const { said } = await removeAll(store, "logins");
        if (json) return printJson({ ok: true }, io.stdout);
        await io.stdout.write(forTerminal(said, io.stdout));
        return;
      }
      if (options.default || options.remove || setup) {
        throw new AuthError("Name a provider: yian auth <provider> [options]");
      }
      return list(store, io);
    }
    const [name, login, sources] = checkOptions(provider, options, ctx);
    if (json && device) return signInLines(store, name, login.model, ctx);
    if (options.remove) {
      const cleared = await store.remove(name);
      if (json) return printJson({ ok: true }, io.stdout);
      await io.stdout.write(`Removed the saved ${name} login\n`);
      if (cleared.default) await io.stdout.write(noDefault(authCommands(o)));
      return;
    }
    if (options.default) {
      await store.setDefault(name);
      await io.stdout.write(`Default connection: ${name}\n`);
      return;
    }
    await authLogin(store, name, login, sources, authCommands(o), ctx);
  });
}

/**
 * Return the provider a new connection `name` is of: `given` (`--provider`), else the one `name` is, else
 * the "Provider:" prompt's choice.
 *
 * @throws {AuthError} `given` isn't a provider; the message never shows it.
 */
async function addedProvider(given: string | undefined, name: string, ctx: SetupContext): Promise<string> {
  if (given === undefined) {
    if (isProvider(name)) return name;
    return choose("Provider:", SUPPORTED_LLM_PROVIDERS, { initial: "openai", option: "--provider" }, ctx);
  }
  const provider = given.toLowerCase();
  if (isProvider(provider)) return provider;
  throw new AuthError(`--provider is one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`);
}

/**
 * Return `given`, the options of `yian connection add`, as a sign-in to `provider` takes them. The method
 * is the one the options given beside it need, or the provider's only one, when `--method` is absent;
 * Azure's endpoint is its variable's when `--endpoint` is.
 *
 * @throws {AuthError} The provider has no such method, an option needs another, the variable of
 *   `--api-key-env` is unset, or Azure's holds an invalid URL; no message shows a value.
 */
function addOptions(provider: string, given: LoginOptions, env: CliIo["env"]): LoginOptions {
  const { login, apiKeyEnv, organization, project, header } = given;
  let { method, endpoint } = given;
  const methods = loginMethods(provider);
  if (method === undefined) {
    const settings = [apiKeyEnv, organization, project, provider === "openai" ? endpoint : undefined];
    if (login !== undefined) method = "subscription";
    else if (settings.some((value) => value !== undefined) || header.length > 0) method = "api_key";
    else if (methods.length === 1) [method] = methods;
  } else if (!Object.hasOwn(KINDS, method)) {
    throw new AuthError(`--method is one of: ${Object.keys(KINDS).join(", ")}`);
  }
  if (method !== undefined && !methods.includes(method)) {
    throw new AuthError(`${provider} has no ${method} login; it takes ${methods.join(" or ")}`);
  }
  if (apiKeyEnv !== undefined && method !== "api_key") throw new AuthError("--api-key-env applies to API-key authentication");
  if (apiKeyEnv?.trim() && !env(apiKeyEnv)) {
    // Not named: a mistyped option may put a key where the variable goes.
    throw new AuthError("The environment variable given for --api-key-env is not set");
  }
  if (method === "subscription" && endpoint !== undefined) {
    throw new AuthError("A subscription has one endpoint, so it takes no --endpoint");
  }
  if (provider === "azure" && endpoint === undefined && env("AZURE_OPENAI_ENDPOINT")) {
    endpoint = signInEndpoint(provider, true, env);
  }
  // Refused before anything is asked; held to a key's rules once there is one.
  if (endpoint !== undefined) signInEndpoint(provider, method === "api_key", env, endpoint);
  return { ...given, method, endpoint };
}

/** What `--json` says of a connection: every field but its secret. */
function connectionDocument(connection: NamedConnection): Record<string, unknown> {
  const { name, id, provider, method, endpoint, model, organization, project, headerNames } = connection;
  return { name, id, provider, method, endpoint, model, organization, project, header_names: [...headerNames] };
}

/** What `--json` says of the store's defaults. */
function defaultsDocument(state: StoreState): Record<string, unknown> {
  return { default: state.default, provider_defaults: { ...state.providerDefaults } };
}

/**
 * Sign in and save the login as the connection NAME.
 *
 * `--provider` is NAME's when NAME is a provider, else asked for. A key comes from `--api-key-env`'s
 * variable, the provider's own, or a hidden prompt, and a header's value from `--header NAME=VARIABLE`
 * or a hidden prompt, never from the command line. The endpoint is `--endpoint`, the provider's
 * base-URL variable or its own. The model must be listed there or answer one short prompt, before the
 * login is saved (`checkAndSave`).
 *
 * A connection of the same provider is replaced, which says whether the id was kept; another
 * provider's is refused. It becomes the default, and its provider's, with `--default` or when there is
 * none.
 *
 * `--json` prints one document on stdout, what the sign-in says going to stderr; with
 * `--login device` it prints JSON lines instead: the code to enter, a waiting line, then the
 * connection or the error.
 *
 * @returns As `guarded` does, with `connection.failed` errors; a failed or stopped command saves
 *   nothing.
 */
export async function connectionAdd(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const json = o["json"] === true;
  const events = json && o["login"] === "device";
  return guarded(io, deps, { json, code: "connection.failed", events }, async (guard) => {
    const ctx: SetupContext = { ...guard, io: json ? { ...io, stdout: io.stderr } : io, saysVariable: true };
    const name = asAuthError("", () => checkConnectionName(command.args["name"]));
    const provider = await addedProvider(o["provider"] as string | undefined, name, ctx);
    const options = addOptions(provider, loginOptions(o), io.env);
    const sources = checkLogin(provider, options, ctx);
    const store = commandStore(o, ctx);
    const makeDefault = o["default"] === true;
    const document = (added: AddedConnection) => ({
      connection: connectionDocument(added.connection),
      replaced: added.replaced !== null,
      kept_id: added.keptId,
      key_changed: added.keyChanged,
      ...onceDone(`Connection '${name}' is saved`, () => defaultsDocument(afterChange(store, io).read())),
    });
    if (events) return signInLines(store, name, options.model, { ...ctx, io }, { makeDefault, saved: document });
    const added = await saveLogin(store, name, provider, options, sources, makeDefault, ctx);
    if (json) return printJson(document(added), io.stdout);
    const { connection } = added;
    const details = [provider, connection.method, ...shownSettings(connection)].join(", ");
    let said = `Saved connection ${name}: ${details}\n`;
    if (added.keptId) said += "It replaces the one saved before and keeps its id\n";
    else if (added.replaced !== null) {
      said += "It replaces the one saved before under a new id, so an unfinished run on that one can't use it\n";
    }
    // Before the store is read again, so a failure there can't hide the save.
    await io.stdout.write(forTerminal(said, io.stdout));
    await io.stdout.write(forTerminal(saveNotes(store, io, connectionCommands(o), added), io.stdout));
  });
}

/**
 * List the saved connections and the environment's `env:` ones, with the defaults marked; `--json` adds
 * their ids. Reads no saved secret and creates nothing.
 */
export async function connectionList(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const json = o["json"] === true;
  return guarded(io, deps, { json, code: "connection.failed" }, async (ctx) => {
    const state = commandStore(o, ctx).read();
    const environment = envConnections(io.env);
    const found = [...environment.connections.values()];
    if (json) {
      const unusable = Array.from(environment.refused, ([name, message]) => ({ name, message }));
      const connections = [...state.connections, ...found].map(connectionDocument);
      return printJson(
        {
          connections,
          ...defaultsDocument(state),
          default_embedding: state.defaultEmbedding,
          unusable,
          overrides: overrides(io.env),
        },
        io.stdout,
      );
    }
    const line = (connection: NamedConnection, marks: string[]) => {
      const { name, provider, method } = connection;
      const details = [provider, method, ...shownSettings(connection)].join(", ");
      return `  ${name}: ${details}${marks.length > 0 ? ` (${marks.join(", ")})` : ""}\n`;
    };
    let said = noneSaved(connectionCommands(o));
    if (state.connections.length > 0) {
      said = "Saved connections:\n";
      for (const connection of state.connections) {
        const { name, provider } = connection;
        const marks = name === state.default ? ["default"] : [];
        if (state.providerDefaults[provider] === name) marks.push(`${provider} default`);
        said += line(connection, marks);
      }
      if (state.default === null) said += offerDefault(connectionCommands(o), state.connections);
      said += overrideNote(io.env);
    }
    if (found.length + environment.refused.size > 0) {
      said += "From the environment:\n";
      for (const connection of found) said += line(connection, []);
      for (const message of environment.refused.values()) said += `  ${message}\n`;
    }
    await io.stdout.write(forTerminal(said, io.stdout));
  });
}

/**
 * Remove the saved connection NAME and say which one runs use instead, the environment's key maybe, or
 * with `--all` remove the whole store file, a version 1 or damaged one too.
 *
 * @throws {UsageError} Neither or both of NAME and `--all` are given.
 */
export async function connectionRemove(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const name = command.args["name"] as string | undefined;
  const json = o["json"] === true;
  if ((name === undefined) !== (o["all"] === true)) throw new UsageError("Give either NAME or --all");
  return guarded(io, deps, { json, code: "connection.failed", cancelled: EDIT_CANCELLED }, async (ctx) => {
    const store = commandStore(o, ctx);
    if (name === undefined) {
      const { removed, signIns, said } = await removeAll(store, "connections");
      if (json) return printJson({ ok: true, removed, unfinished_sign_ins: BigInt(signIns) }, io.stdout);
      await io.stdout.write(forTerminal(said, io.stdout));
      let runs = "";
      const now = afterChange(store, io);
      // Runs read this file only where the environment says it is.
      if (removed !== null && now.path === new ConnectionStore(null, { env: io.env }).path) {
        const start = runStart(now, io.env);
        const keys = ENV_CONNECTION_VARIABLES.filter(({ method }) => method !== "none");
        const used = keys.filter(({ variable, provider }) => canUseOn(provider, now, io.env) === `env:${variable}`);
        const names = used.map(({ variable }) => `env:${variable}`).join(", ");
        if (typeof start === "string") runs = start;
        else if (names !== "") runs = `Runs now use the keys in your environment: ${names}\n`;
      }
      await io.stdout.write(forTerminal(runs, io.stdout));
      return;
    }
    const { connection, ...was } = await store.remove(name);
    const { provider } = connection;
    if (json) {
      const cleared = { default: was.default, provider_default: was.providerDefault ? provider : null };
      const uses = () => canUseOn(provider, afterChange(store, io), io.env);
      const provider_uses = onceDone(`Connection '${name}' is removed`, uses);
      return printJson({ ok: true, cleared, provider_uses }, io.stdout);
    }
    await io.stdout.write(`Removed connection ${name}\n`);
    const runs = runsNow(store, io, connectionCommands(o), connection, { removed: true, showDefault: was.default });
    await io.stdout.write(forTerminal(runs, io.stdout));
  });
}

/**
 * Make the saved connection NAME the default and its provider's, or with `--provider-only` only its
 * provider's.
 */
export async function connectionDefault(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const name = command.args["name"] as string;
  const providerOnly = o["provider-only"] === true;
  return guarded(io, deps, { json: false, code: "connection.failed", cancelled: EDIT_CANCELLED }, async (ctx) => {
    const store = commandStore(o, ctx);
    const connection = await store.setDefault(name, { providerOnly });
    const said = providerOnly ? `Default ${connection.provider} connection: ${name}\n` : "";
    const runs = runsNow(store, io, connectionCommands(o), connection, { showDefault: !providerOnly });
    await io.stdout.write(forTerminal(said + runs, io.stdout));
  });
}

/**
 * Rename the saved connection FROM to TO, with the defaults that name it, and say when a variable that
 * names the default doesn't anymore. Its id stays, so a run that uses it goes on.
 */
export async function connectionRename(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const [from, to] = [command.args["from"] as string, command.args["to"] as string];
  return guarded(io, deps, { json: false, code: "connection.failed", cancelled: EDIT_CANCELLED }, async (ctx) => {
    const store = commandStore(o, ctx);
    const connection = await store.rename(from, to);
    await io.stdout.write(`Renamed connection ${from} to ${to}; it keeps its id, so unfinished runs on it can go on\n`);
    const showDefault = afterChange(store, io).read().default === to;
    const runs = runsNow(store, io, connectionCommands(o), connection, { renamed: true, showDefault });
    await io.stdout.write(forTerminal(runs, io.stdout));
  });
}

/**
 * Check that the saved connection NAME offers its saved model, or `--model`'s: its endpoint lists the
 * model (`listConnectionModels`), or the model answers one short prompt, as a login `connectionAdd`
 * saves must. Nothing is sent elsewhere, and only a subscription's refreshed token is saved. `--json`
 * prints the listing too.
 *
 * @returns As `guarded` does, with `connection.failed` errors.
 */
export async function connectionCheck(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const o = command.options;
  const json = o["json"] === true;
  const name = command.args["name"] as string;
  return guarded(io, deps, { json, code: "connection.failed", cancelled: CHECK_CANCELLED }, async ({ signal, ...ctx }) => {
    const store = commandStore(o, { signal, ...ctx });
    const connection = store.require(name);
    const { id, provider, method } = connection;
    const model = (o["model"] as string | undefined) ?? connection.model;
    if (model === "") throw new AuthError("--model needs a model name");
    let models: readonly string[] | null = null;
    let listingError: string | null = null;
    try {
      models = await listConnectionModels(store, name, { ...deps, signal });
    } catch (error) {
      if (!(error instanceof AuthError) && !(error instanceof ModelListError)) throw error;
      if (error instanceof AuthError) {
        const ended = /; sign in again$/;
        if (method !== "subscription" || !(error.status === 401 || ended.test(error.message))) throw error;
        const command = connectionCommands(o).add(`${name} --provider ${provider} --method subscription`);
        throw new AuthError(`${error.message.replace(ended, "")}; sign in again with ${command}`);
      }
      listingError = error.message;
    }
    const listed = models?.includes(model) === true;
    // What it says on stdout goes to stderr beside a document.
    const checkIo = json ? { ...io, stdout: io.stderr } : io;
    const problem = listed ? null : await modelAnswers(store, { ...connection, model }, checkIo, deps, signal);
    if (store.get(name)?.id !== id) {
      throw new AuthError(`The connection '${name}' was renamed, replaced or removed while it was checked; try again`);
    }
    let said = `Connection ${name}: ${provider} lists no models`;
    if (listingError !== null) said = `Connection ${name}: its models can't be listed (${listingError})`;
    if (models !== null) {
      const count = `${models.length} model${models.length === 1 ? "" : "s"}`;
      said = `Connection ${name}: its endpoint lists ${count}, ${listed ? `${model} among them` : `but not ${model}`}`;
    }
    if (problem !== null) throw new AuthError(`${said}; ${model} didn't answer: ${problem}`);
    if (json) {
      const listing = { models: models === null ? null : [...models], listing_error: listingError };
      return printJson({ connection: connectionDocument(connection), model, ...listing, answered: !listed }, io.stdout);
    }
    await io.stdout.write(forTerminal(`${said}${listed ? "" : `; ${model} answered a prompt`}\n`, io.stdout));
  });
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
  const listed = SUPPORTED_LLM_PROVIDERS.map((name) => ({
    name,
    methods: loginMethods(name).map((method) => KINDS[method]!),
    api_key_env: PROVIDER_API_KEY_ENV[name] ?? null,
  }));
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
 * gets `timeout` seconds, and the answer to a token refresh is awaited past it (`listConnectionModels`).
 */
export async function loginModels(
  io: CliIo,
  deps: AuthDeps = {},
  timeout: number = current().modelListTimeoutSeconds,
): Promise<{ models: LoginModel[]; failed: string[] }> {
  const store = new ConnectionStore(null, { env: io.env });
  const failed: string[] = [];
  const lists = await Promise.all(
    defaultConnections(store.read()).map(async ({ name, provider, method, model: saved }) => {
      let listed: readonly string[] = [];
      try {
        listed = (await listConnectionModels(store, name, { ...deps, timeout })) ?? [];
        if (provider === "openai" && method === "api_key") listed = textModels(listed);
      } catch (error) {
        if (!(error instanceof ModelListError || error instanceof AuthError)) throw error;
        failed.push(provider);
      }
      const names = [saved, ...listed.filter((model) => model !== saved)];
      return names.map((model) => ({ provider, model }));
    }),
  );
  return { models: lists.flat(), failed };
}

/**
 * List the models a saved connection or a provider's key is offered.
 *
 * `yian models --connection NAME` lists what the saved connection NAME is offered at its own endpoint
 * (`listConnectionModels`), refreshing a subscription's expiring token first. `yian models --provider
 * P` lists the model ids P's host gives the key read from stdin (none when stdin is empty or a
 * terminal), sorted; `--base-url` lists another host, and for openai `OPENAI_BASE_URL` does when it is
 * set. azure has no model listing. `--timeout` (default 8) bounds the whole listing, in seconds, but a
 * refresh that was sent is finished and saved, past it or a stop. Prints a `yian.cli.v1` document
 * `{models}` or `{error: {code, message, status}}` with `--json`, else one id per line, or the failure
 * on stderr.
 *
 * @returns 0; 1 when the listing fails; 130, printing nothing, when a signal stops a connection's.
 * @throws {UsageError} Not exactly one of `--connection` and `--provider` is given, `--base-url`
 *   comes without `--provider`, the provider isn't supported, `--timeout` isn't a finite number
 *   above 0, or stdin isn't text.
 */
export async function models(command: ParsedArgs, io: CliIo, deps: AuthDeps = {}): Promise<number> {
  const connection = command.options["connection"] as string | undefined;
  let provider = command.options["provider"] as string | undefined;
  const baseUrl = command.options["base-url"] as string | undefined;
  const timeout = (command.options["timeout"] as number | undefined) ?? current().modelListTimeoutSeconds;
  if ((connection === undefined) === (provider === undefined)) {
    throw new UsageError("Invalid value: Give exactly one of --connection and --provider");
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
    const stop = new AbortController();
    const off = stopOnSignals(stop, deps.signals);
    try {
      const store = new ConnectionStore(null, { env: io.env });
      listed = await listConnectionModels(store, connection!, { ...deps, timeout, signal: stop.signal });
    } catch (failure) {
      if (stop.signal.aborted) return 130;
      const timedOut = failure instanceof ModelListError && failure.timedOut;
      if (!(failure instanceof ModelListError || failure instanceof AuthError)) throw failure;
      error = {
        code: timedOut ? "models.timeout" : "models.failed",
        // The name isn't shown: it may be a pasted key.
        message: `Couldn't list the connection's models: ${failure.message}`,
        status: failure.status === null ? null : BigInt(failure.status),
      };
    } finally {
      off();
    }
  }
  const json = command.options["json"] === true;
  if (error !== null) {
    if (json) await printJson({ error }, io.stdout);
    else await io.stderr.write(`${forTerminal(error.message, io.stderr)}\n`);
    return 1;
  }
  if (json) await printJson({ models: listed === null ? null : [...listed] }, io.stdout);
  else if (listed === null) await io.stderr.write("azure has no model listing\n");
  // One write for the whole listing: a write per id costs a round trip each on long lists.
  else if (listed.length > 0) await io.stdout.write(listed.map((model) => `${forTerminal(model, io.stdout)}\n`).join(""));
  return 0;
}
