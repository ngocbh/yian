/** Immutable credential and selection values shared by authentication services. */

import { current } from "../../defaults.ts";
import { compareCodeUnits } from "../../diagnostics.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import { isRecord } from "../../typesys/index.ts";
import { OPTIONAL_API_KEY_PROVIDERS, PROVIDER_API_KEY_ENV } from "../api_key_env.ts";
import { SUPPORTED_LLM_PROVIDERS, validateBaseUrl, validateEndpoint } from "../config.ts";
import {
  checkRequestedName,
  checkSavedName,
  isRequestedName,
  validateApiVersion,
  validateHeaderName,
  validateHeaders,
  validateOrganization,
} from "../connection_settings.ts";
import { SUBSCRIPTION_ENDPOINT } from "../endpoints.ts";

/**
 * An authentication or credential-storage failure safe to show to a user. Its message names no file;
 * only a `StorageError`'s may name the auth file.
 *
 * `status` is the HTTP status when an authentication request failed with one, else `null`.
 */
export class AuthError extends Error {
  override name = "AuthError";
  readonly status: number | null;

  constructor(message: string, options: ErrorOptions & { status?: number } = {}) {
    const { status = null, ...errorOptions } = options;
    super(message, errorOptions);
    this.status = status;
  }
}

/** Return `link`'s `name` property, or `undefined` if reading it throws. */
function read(link: object, name: string): unknown {
  try {
    return (link as Record<string, unknown>)[name];
  } catch {
    return undefined;
  }
}

/**
 * Whether a model call's error means its credentials were refused or missing.
 *
 * Missing means yian couldn't supply them, which it reports as an `AuthError`. Walks `error` and
 * its `cause` chain, since a wrapping error keeps the provider's as its cause; the walk stops at a
 * non-object, a repeated link, or after 16 links, so a cyclic or runaway chain ends. A link counts
 * when it is an `AuthError`, a link whose `kind` is `"auth"` or `"permission"` (a `ProviderError`'s for
 * a 401 and a 403; one read from a stream or the run log has no `status`), or carries an integer
 * `status` or `code` of 401 or 403, or of 400 with
 * `api_key_invalid` in its text: Gemini reports an invalid key as a 400 whose only distinguishing
 * mark is that reason, so the substring match is deliberate. A link whose `kind` is `"refused"` or
 * `"quota"` doesn't count by its status: yian read that reply as a refusal or a spent budget, which
 * OpenRouter sends with a 403 though the key is good. Callers run this
 * inside a `catch`, so it never throws: a link whose property or text can't be read doesn't
 * count, and a `cause` that can't be read ends the walk.
 */
export function isAuthFailure(error: unknown): boolean {
  const seen = new Set<object>();
  let link: unknown = error;
  while (typeof link === "object" && link !== null && !seen.has(link) && seen.size < 16) {
    seen.add(link);
    // A Proxy's getPrototypeOf trap can make `instanceof` throw; such a link isn't an AuthError.
    try {
      if (link instanceof AuthError) return true;
    } catch {}
    const kind = read(link, "kind");
    if (kind === "auth" || kind === "permission") return true;
    for (const name of kind === "refused" || kind === "quota" ? [] : ["status", "code"]) {
      const status = read(link, name);
      if (typeof status !== "number" || !Number.isInteger(status)) continue;
      if (status === 401 || status === 403) return true;
      if (status === 400) {
        let text: string;
        try {
          text = String(link).toLowerCase();
        } catch {
          text = "";
        }
        if (text.includes("api_key_invalid")) return true;
      }
    }
    try {
      link = (link as { cause?: unknown }).cause;
    } catch {
      return false;
    }
  }
  return false;
}

/** Whether `value` is a non-empty string of visible ASCII (U+0021 to U+007E). */
export function isVisibleText(value: unknown): value is string {
  return typeof value === "string" && /^[\x21-\x7e]+$/.test(value);
}

const HEADERS_SHAPE = "Invalid connection headers: give a mapping of name to value";

/**
 * An API key staged for validation or read from the private store.
 *
 * `headers` are extra request headers sent beside the key, such as a gateway token. They are
 * secrets like the key. Given as a plain record (`undefined` entries skipped) or as an iterable of
 * name/value pairs such as a `Map`, they are kept as frozen pairs sorted by name. Throws
 * `AuthError` if the key is not visible text or a header cannot be sent; messages never echo a
 * value.
 */
export class ApiKeyCredentials {
  // Private, so JSON.stringify, inspect and spreads never show the secrets.
  readonly #apiKey: string;
  readonly #headers: readonly (readonly [string, string])[];

  constructor(apiKey: unknown, headers: unknown = []) {
    if (!isVisibleText(apiKey)) throw new AuthError("Invalid API key credential");
    let pairs: unknown[];
    if (isRecord(headers)) {
      pairs = Object.entries(headers).filter(([, value]) => value !== undefined);
    } else if (typeof headers === "object" && headers !== null && Symbol.iterator in headers) {
      pairs = Array.from(headers as Iterable<unknown>);
    } else {
      throw new AuthError(HEADERS_SHAPE);
    }
    if (
      !pairs.every(
        (pair): pair is [string, unknown] => Array.isArray(pair) && pair.length === 2 && typeof pair[0] === "string",
      )
    ) {
      throw new AuthError(HEADERS_SHAPE);
    }
    // A record keeps only one of two pairs with the same name, so count exact repeats before
    // building it.
    if (new Set(pairs.map(([name]) => name)).size !== pairs.length) {
      throw new AuthError("Invalid connection headers: a header name is given more than once");
    }
    let checked: Record<string, string>;
    try {
      // validateHeaders skips `undefined` values, but only a record's are absent; a pair's
      // `undefined` is a value, refused as `null` is.
      checked = validateHeaders(Object.fromEntries(pairs.map(([name, value]) => [name, value ?? null])), null);
    } catch (error) {
      if (error instanceof RangeError) throw new AuthError(`Invalid connection headers: ${error.message}`);
      throw error;
    }
    this.#apiKey = apiKey;
    this.#headers = Object.freeze(
      Object.entries(checked)
        .sort(([a], [b]) => compareCodeUnits(a, b))
        .map((pair) => Object.freeze(pair)),
    );
    Object.freeze(this);
  }

  /** The login method these credentials are for. */
  get method(): "api_key" {
    return "api_key";
  }

  /** The API key. */
  get apiKey(): string {
    return this.#apiKey;
  }

  /** The extra headers as frozen name/value pairs, sorted by name. */
  get headers(): readonly (readonly [string, string])[] {
    return this.#headers;
  }
}

/**
 * Subscription tokens and routing metadata returned by authentication.
 *
 * Throws `AuthError` unless the tokens and account id are visible text, `residency` is absent or
 * visible text, and `expiresAt` (epoch seconds) is a positive finite number.
 */
export class OAuthCredentials {
  // Private, so JSON.stringify, inspect and spreads never show the tokens.
  readonly #accessToken: string;
  readonly #refreshToken: string;
  /** When the access token expires, in epoch seconds. */
  readonly expiresAt: number;
  /** The subscription account id. */
  readonly accountId: string;
  /** The account's data residency region, if any. */
  readonly residency: string | null;

  constructor(fields: {
    accessToken: unknown;
    refreshToken: unknown;
    expiresAt: unknown;
    accountId: unknown;
    residency?: unknown;
  }) {
    const { accessToken, refreshToken, expiresAt, accountId } = fields;
    const residency = fields.residency ?? null;
    if (
      !isVisibleText(accessToken) ||
      !isVisibleText(refreshToken) ||
      !isVisibleText(accountId) ||
      (residency !== null && !isVisibleText(residency)) ||
      typeof expiresAt !== "number" ||
      !(expiresAt > 0 && expiresAt <= Number.MAX_VALUE)
    ) {
      throw new AuthError("Invalid subscription credentials");
    }
    this.#accessToken = accessToken;
    this.#refreshToken = refreshToken;
    this.expiresAt = expiresAt;
    this.accountId = accountId;
    this.residency = residency;
    Object.freeze(this);
  }

  /** The login method these credentials are for. */
  get method(): "subscription" {
    return "subscription";
  }

  /** The access token. */
  get accessToken(): string {
    return this.#accessToken;
  }

  /** The refresh token. */
  get refreshToken(): string {
    return this.#refreshToken;
  }
}

/** Credentials for one provider login. */
export type Credentials = ApiKeyCredentials | OAuthCredentials;

/** How a provider is logged in to; `"none"` is a provider saved without a credential. */
export type LoginMethod = "api_key" | "subscription" | "none";

/** Whether `value` is a `LoginMethod`. */
function isLoginMethod(value: unknown): value is LoginMethod {
  return value === "api_key" || value === "subscription" || value === "none";
}

/**
 * Return the checked organization, project, sorted header names and API version of a connection of
 * `provider` and `method`. Throws `AuthError` if it can't send them.
 */
function checkSettings(
  provider: string,
  method: LoginMethod,
  organization: unknown,
  project: unknown,
  headerNames: unknown[],
  apiVersion: unknown,
): [organization: string | null, project: string | null, headerNames: readonly string[], apiVersion: string | null] {
  const openaiKey = provider === "openai" && method === "api_key";
  if (!openaiKey && (organization !== null || project !== null)) {
    throw new AuthError("organization and project are only for an openai API-key login");
  }
  if (provider !== "azure" && apiVersion !== null) throw new AuthError("an API version is only for an azure login");
  if (method !== "api_key" && headerNames.length > 0) {
    throw new AuthError("Connection headers are only for an API-key login");
  }
  if (provider === "ollama" && headerNames.length > 0) {
    throw new AuthError("Connection headers are not sent to provider ollama");
  }
  try {
    const checkedOrganization = organization === null ? null : validateOrganization(organization, "organization");
    const checkedProject = project === null ? null : validateOrganization(project, "project");
    const names = headerNames.map((name: unknown) => validateHeaderName(name, provider));
    if (new Set(names.map((name) => name.toLowerCase())).size !== names.length) {
      throw new YianRangeError("a header name is given more than once (names ignore case)");
    }
    const limit = current().maxConnectionHeaders;
    if (names.length > limit) throw new YianRangeError(`headers must have at most ${limit} headers`);
    const checkedVersion = apiVersion === null ? null : validateApiVersion(apiVersion, "the API version");
    return [checkedOrganization, checkedProject, Object.freeze(names.sort(compareCodeUnits)), checkedVersion];
  } catch (error) {
    if (error instanceof RangeError) throw new AuthError(`Invalid connection: ${error.message}`);
    throw error;
  }
}

// A saved connection's id: random, minted when it is added.
const CONNECTION_ID = /^c_[0-9a-f]{32}$/;

/** The codes of a connection fault: the connection a run uses is gone, or is another one now. */
export const CONNECTION_FAULT_CODES = Object.freeze([
  "provider.connection_missing",
  "provider.connection_changed",
] as const);

/** One of `CONNECTION_FAULT_CODES`. */
export type ConnectionFaultCode = (typeof CONNECTION_FAULT_CODES)[number];

/**
 * The message of a fault of `code` on the name `connection` that a run bound, to the one named `standsFor` if it
 * has a name of its own: what happened, and what helps, a rebind among it if `rebinds`.
 */
function faultMessage(code: ConnectionFaultCode, connection: string, standsFor: string | null, rebinds = true): string {
  const what = code === "provider.connection_changed" ? "changed since the run bound it" : "is gone";
  const lost = standsFor ?? connection;
  const variable = lost.startsWith("env:") ? lost.slice("env:".length) : null;
  // A keyless server's variable is its endpoint.
  const values = variable?.endsWith("_BASE_URL") ? "as it was" : "and its endpoint as they were";
  const fix = variable !== null
    ? `set ${variable} ${values}`
    : "put back the login file that held it (a login added again is another connection)";
  const named = `connection '${connection}'${standsFor === null ? " this run uses" : `, which stands for '${standsFor}',`}`;
  return `${named} ${what}; ${fix}${rebinds ? ", or rebind it to another connection" : ""}`;
}

/**
 * A connection a run uses is gone, or is another one now, so the call that needs it never goes
 * out.
 *
 * It is a host fault, not a failure: the run stays resumable, and goes on once the host restores
 * the connection or rebinds its name (`advance`'s `rebind`). `connection` is the name the run
 * requested it by; `standsFor` the connection's own name, when it is another, as after a rebind;
 * `provider` the faulted start's provider, when known; `recordedId` the id the run bound, if any;
 * `currentId` the id the connection's name has now, if any; `memory` the run's memory input whose own
 * model needed it, if one did. A memory binds no connection: it takes its provider's default at each
 * embedding, so no rebind helps, but another default does. `writtenProvider` is the provider the flow
 * itself writes for the agent that needed it, which no value can change, so only a connection of that
 * provider helps; `null` when that isn't certain, for a memory, and outside a run.
 * `message` defaults to one for a name the run bound, which says what puts that connection back; like
 * any given, it never holds a path or a secret. Throws `RangeError` if `code` is neither code, or
 * `connection` isn't a name a run can request (`checkRequestedName`), so a value pasted by mistake
 * never shows.
 */
export class ConnectionFault extends AuthError {
  override name = "ConnectionFault";
  readonly code: ConnectionFaultCode;
  readonly connection: string;
  readonly standsFor: string | null;
  readonly provider: string | null;
  readonly recordedId: string | null;
  readonly currentId: string | null;
  readonly memory: string | null;
  readonly writtenProvider: string | null;
  /** The message it was given; `null` for the default one. */
  readonly #given: string | null;

  constructor(fields: {
    code: ConnectionFaultCode;
    connection: string;
    standsFor?: string | null;
    provider?: string | null;
    recordedId?: string | null;
    currentId?: string | null;
    memory?: string | null;
    writtenProvider?: string | null;
    message?: string;
  }) {
    const { code, connection, provider = null, recordedId = null, currentId = null, memory = null } = fields;
    if (!(CONNECTION_FAULT_CODES as readonly string[]).includes(code)) {
      throw new YianRangeError(`A connection fault's code is ${CONNECTION_FAULT_CODES.join(" or ")}`);
    }
    checkRequestedName(connection);
    const { standsFor = null, writtenProvider = null } = fields;
    // A login an older yian saved under a name like a key keeps it, and it never shows.
    const own = standsFor !== connection && isRequestedName(standsFor) ? standsFor : null;
    super(fields.message ?? faultMessage(code, connection, own));
    this.code = code;
    this.connection = connection;
    this.standsFor = own;
    this.provider = provider;
    this.recordedId = recordedId;
    this.currentId = currentId;
    this.memory = memory;
    this.writtenProvider = writtenProvider;
    this.#given = fields.message ?? null;
  }

  /** @internal Return this fault as another `message` says it. */
  saying(message: string, memory: string | null = this.memory): ConnectionFault {
    const { code, connection, standsFor, provider, recordedId, currentId, writtenProvider } = this;
    const fault = new ConnectionFault({ code, connection, standsFor, provider, recordedId, currentId, memory, writtenProvider, message });
    fault.cause = this;
    return fault;
  }

  /**
   * @internal Return this fault for an agent whose provider the flow writes as `writtenProvider`: a copy, since one
   * fault can serve two agents, as those that share a refresh get one. It keeps the text, stack, cause and notes, but
   * not the class or further fields that a host's own fault may have.
   */
  ofAgent(writtenProvider: string | null): ConnectionFault {
    if (writtenProvider === this.writtenProvider) return this;
    const { code, connection, standsFor, provider, recordedId, currentId, memory } = this;
    const message = this.#given ?? undefined;
    const fault = new ConnectionFault({ code, connection, standsFor, provider, recordedId, currentId, memory, writtenProvider, message });
    fault.stack = this.stack;
    if (this.cause !== undefined) fault.cause = this.cause;
    const { notes } = this as { notes?: unknown };
    if (Array.isArray(notes)) Object.assign(fault, { notes: [...notes] });
    return fault;
  }

  /** @internal Return this fault as the memory input `memory` met it: its message names the input and no rebind. */
  ofMemory(memory: string): ConnectionFault {
    const why = this.#given ?? faultMessage(this.code, this.connection, this.standsFor, false);
    return this.saying(`memory \`${memory}\`: ${why}`, memory);
  }
}

/**
 * The nonsecret part of a saved connection, which a run binds by name and records.
 *
 * `id` is `c_` and 32 hex digits, minted when the connection is added. `method` is `"none"` for
 * a connection without a credential, such as a local server. `endpoint` is the URL its calls go
 * to: never with userinfo, a query or a fragment, and `https://` (or `http://` to loopback)
 * unless `method` is `"none"`; a subscription's is exactly `SUBSCRIPTION_ENDPOINT`.
 * `organization` and `project` are the OpenAI ids an `openai` API key sends; `headerNames` names,
 * sorted, the extra headers its API key sends, whose values stay with the secret. `apiVersion` is the
 * Azure OpenAI API version an `azure` connection's calls send; `null` reads `OPENAI_API_VERSION` at
 * each call. `model` is the default model. Throws `AuthError` if a field is invalid.
 */
export class SavedConnection {
  readonly name: string;
  readonly id: string;
  readonly provider: string;
  readonly method: LoginMethod;
  readonly endpoint: string;
  readonly organization: string | null;
  readonly project: string | null;
  readonly apiVersion: string | null;
  readonly headerNames: readonly string[];
  readonly model: string;

  constructor(fields: {
    name: unknown;
    id: unknown;
    provider: unknown;
    method: unknown;
    endpoint: unknown;
    model: unknown;
    organization?: unknown;
    project?: unknown;
    apiVersion?: unknown;
    headerNames?: unknown;
  }) {
    const { id, provider, method, endpoint, model } = fields;
    const headerNames = fields.headerNames ?? [];
    if (
      typeof id !== "string" ||
      !CONNECTION_ID.test(id) ||
      !isVisibleText(provider) ||
      !isLoginMethod(method) ||
      !isVisibleText(model) ||
      !Array.isArray(headerNames)
    ) {
      throw new AuthError("Invalid connection");
    }
    try {
      this.name = checkSavedName(fields.name);
      // The endpoint shows in `read()` and the log, so it carries no userinfo, query or fragment.
      this.endpoint = validateEndpoint(endpoint, { plainHttp: method === "none" });
      // A subscription's tokens are ChatGPT's, so they never go anywhere else.
      if (method === "subscription" && endpoint !== SUBSCRIPTION_ENDPOINT) {
        throw new YianRangeError(`a subscription's endpoint is ${SUBSCRIPTION_ENDPOINT}`);
      }
    } catch (error) {
      if (error instanceof RangeError) throw new AuthError(`Invalid connection: ${error.message}`);
      throw error;
    }
    const organization = fields.organization ?? null;
    const project = fields.project ?? null;
    this.id = id;
    this.provider = provider;
    this.method = method;
    [this.organization, this.project, this.headerNames, this.apiVersion] = checkSettings(
      provider,
      method,
      organization,
      project,
      headerNames,
      fields.apiVersion ?? null,
    );
    this.model = model;
    Object.freeze(this);
  }
}

/** Providers whose saved login may hold no credential: those that take no key or may run without one. */
export const KEYLESS_LOGINS: ReadonlySet<string> = new Set([
  ...Object.keys(PROVIDER_API_KEY_ENV).filter((provider) => PROVIDER_API_KEY_ENV[provider] === null),
  ...OPTIONAL_API_KEY_PROVIDERS,
]);

/**
 * Whether this yian can run a saved connection: its provider is supported; it has no credential
 * only for a provider `api_key_env.ts` calls keyless; a subscription is OpenAI's; Ollama's has
 * no key; and Azure's endpoint also passes `validateBaseUrl`.
 */
export function isUsableConnection(connection: SavedConnection): boolean {
  const { provider, method } = connection;
  if (
    !(SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(provider) ||
    (method === "none" && !KEYLESS_LOGINS.has(provider)) ||
    (method === "subscription" && provider !== "openai") ||
    (provider === "ollama" && method !== "none")
  ) {
    return false;
  }
  try {
    if (provider === "azure") validateBaseUrl(connection.endpoint);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return false;
  }
  return true;
}

/** A decoded HTTP result; the body may contain credentials, so it stays out of inspection. */
export class HttpResponse {
  /** The HTTP status. */
  readonly status: number;
  // Private, so JSON.stringify, inspect and spreads never show the body.
  readonly #data: unknown;

  constructor(status: number, data: unknown) {
    this.status = status;
    this.#data = data;
    Object.freeze(this);
  }

  /** The decoded JSON body, or `null` when the body wasn't JSON or the reply was a redirect. */
  get data(): unknown {
    return this.#data;
  }
}
