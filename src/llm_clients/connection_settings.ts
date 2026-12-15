/**
 * Checks for a connection's name and settings: an OpenAI organization or project id and extra headers.
 *
 * The settings travel with a provider key, so every caller that accepts them (the auth store,
 * `yian connection add`, `listModels`) checks them here. This module imports nothing from `auth/`, so each
 * can use it. Every check throws `RangeError` with a message that never contains a header value or
 * an id, since header values are secrets; header names are not secret and are named.
 */

import { current } from "../defaults.ts";
import { headerValueProblem } from "../llm/auth.ts";
import { YianRangeError } from "../typesys/errors.ts";
import { isRecord } from "../typesys/index.ts";
import { ENV_CONNECTION_VARIABLES } from "./api_key_env.ts";

const CREDENTIAL = "yian sends the credential itself";
const TRANSPORT = "yian's client sets it";
const OPENAI_IDS = "save the id as the login's organization or project";

/**
 * Header names refused for every provider, lowercase name to reason.
 *
 * Credential headers would replace or duplicate the key yian sends; framing headers would corrupt
 * the request.
 */
export const REFUSED_HEADER_NAMES: Readonly<Record<string, string>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, string>, {
    authorization: CREDENTIAL,
    "proxy-authorization": CREDENTIAL,
    "x-api-key": CREDENTIAL,
    "api-key": CREDENTIAL,
    "x-goog-api-key": CREDENTIAL,
    host: TRANSPORT,
    "content-length": TRANSPORT,
    "transfer-encoding": TRANSPORT,
    connection: TRANSPORT,
    "content-type": TRANSPORT,
  }),
);

/**
 * Header names refused only for `provider: openai`, which has its own fields for them.
 *
 * Other providers (an OpenAI-compatible gateway, say) may send them as ordinary headers.
 */
export const OPENAI_REFUSED_HEADER_NAMES: Readonly<Record<string, string>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, string>, {
    "openai-organization": OPENAI_IDS,
    "openai-project": OPENAI_IDS,
  }),
);

// RFC 9110 token characters.
const TOKEN = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const VISIBLE_ASCII = /^[\x21-\x7e]+$/;

/** Return the number of code points in `text`. */
function codePoints(text: string): number {
  return [...text].length;
}

/**
 * Return `name` unchanged if it may be sent as a connection header.
 *
 * `provider` is the provider the header goes to; `"openai"` also refuses
 * `OPENAI_REFUSED_HEADER_NAMES`, and `null` checks only the names refused for every provider.
 * Throws `RangeError` if `name` is longer than `maxHeaderValueChars` characters, is not an HTTP
 * token, or is a refused name.
 */
export function validateHeaderName(name: unknown, provider: string | null): string {
  const limit = current().maxHeaderValueChars;
  if (typeof name === "string" && codePoints(name) > limit) {
    throw new YianRangeError(`header names must be at most ${limit} characters`);
  }
  if (typeof name !== "string" || !TOKEN.test(name)) {
    throw new YianRangeError("header names must be HTTP tokens: letters, digits and !#$%&'*+-.^_`|~");
  }
  const lower = name.toLowerCase();
  // Both tables have a null prototype, so a name such as `constructor` finds no entry.
  const reason =
    REFUSED_HEADER_NAMES[lower] ?? (provider === "openai" ? OPENAI_REFUSED_HEADER_NAMES[lower] : undefined);
  if (reason !== undefined) throw new YianRangeError(`header ${name} is refused: ${reason}`);
  return name;
}

/**
 * Return a header value unchanged if it may be sent.
 *
 * `name` is the header's name, already checked; messages name it. Throws `RangeError` if
 * `headerValueProblem` finds one.
 */
export function validateHeaderValue(name: string, value: unknown): string {
  const problem = headerValueProblem(value);
  if (problem !== null) throw new YianRangeError(`header ${name} ${problem}`);
  return value as string;
}

/**
 * Return connection headers as a new record if every name and value may be sent.
 *
 * Names compare case-insensitively, so two spellings of one name are refused. An `undefined`
 * entry counts as absent. The result keeps the given order. Throws `RangeError` if `headers` is
 * not a plain record, has more than `maxConnectionHeaders` entries, repeats a name, or has a name
 * or value refused by `validateHeaderName` or `validateHeaderValue`.
 */
export function validateHeaders(headers: unknown, provider: string | null): Record<string, string> {
  if (!isRecord(headers)) throw new YianRangeError("headers must be a mapping of header name to value");
  const entries = Object.entries(headers).filter(([, value]) => value !== undefined);
  const limit = current().maxConnectionHeaders;
  if (entries.length > limit) throw new YianRangeError(`headers must have at most ${limit} headers`);
  const seen = new Set<string>();
  const checked: [string, string][] = [];
  for (const [name, value] of entries) {
    validateHeaderName(name, provider);
    const lower = name.toLowerCase();
    if (seen.has(lower)) throw new YianRangeError(`header ${name} is given more than once (names ignore case)`);
    seen.add(lower);
    checked.push([name, validateHeaderValue(name, value)]);
  }
  // `Object.fromEntries` defines own keys, so a `__proto__` header stays a header.
  return Object.fromEntries(checked);
}

/**
 * Return `value` unchanged if it is an allowed OpenAI organization or project id.
 *
 * `field` is `"organization"` or `"project"`; messages name it. Throws `RangeError` if `value`
 * is not a string, is longer than `maxOrganizationChars` characters, or is not non-empty visible
 * ASCII.
 */
export function validateOrganization(value: unknown, field: string): string {
  if (typeof value !== "string") throw new YianRangeError(`${field} must be a string`);
  const limit = current().maxOrganizationChars;
  if (codePoints(value) > limit) throw new YianRangeError(`${field} must be at most ${limit} characters`);
  if (!VISIBLE_ASCII.test(value)) throw new YianRangeError(`${field} must be non-empty visible ASCII, without spaces`);
  return value;
}

// An Azure OpenAI API version: a date with an optional suffix, `preview` or `latest`. It goes into a URL's query.
const API_VERSION = /^[A-Za-z0-9._-]{1,64}$/;

// A run of hex digits a key may be, as names refuse: a dated version has none this long.
const HEX_RUN = /[0-9A-Fa-f]{16}/;

/**
 * Return `value` if it can be an Azure connection's API version: 1 to 64 letters, digits, dots, hyphens and
 * underscores, not shaped like an API key (`looksLikeKey`) and holding no 16 hex digits in a row, as `list`
 * shows it. Throws `RangeError` naming `field`, never echoing the value.
 */
export function validateApiVersion(value: unknown, field: string): string {
  if (typeof value !== "string" || !API_VERSION.test(value)) {
    throw new YianRangeError(`${field} must be 1 to 64 letters, digits, dots, hyphens and underscores`);
  }
  if (looksLikeKey(value) || HEX_RUN.test(value)) throw new YianRangeError(`${field} can't look like an API key`);
  return value;
}

/** The refusal of an API version that is or holds a secret yian has (`holdsKey`). */
export const KEY_IN_API_VERSION =
  "An API version can't be or hold an API key or a header value yian has, as list shows it";

/**
 * Return the request headers that carry OpenAI organization and project ids.
 *
 * Gives `OpenAI-Organization` and `OpenAI-Project`, in that order, for the ids that are not
 * `null` or `undefined`. Throws `RangeError` if a given id is refused by `validateOrganization`.
 */
export function openaiIdHeaders(organization: unknown, project: unknown): Record<string, string> {
  const headers: Record<string, string> = {};
  if (organization !== null && organization !== undefined) {
    headers["OpenAI-Organization"] = validateOrganization(organization, "organization");
  }
  if (project !== null && project !== undefined) {
    headers["OpenAI-Project"] = validateOrganization(project, "project");
  }
  return headers;
}

// A saved connection's name; `env:` names are the environment's key connections.
const CONNECTION_NAME = /^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?$/;

// What a pasted key that fits a name holds: an `sk-` prefix, or a run of hex digits, as Azure's 32.
const KEY_SHAPED = /^sk-|[0-9a-f]{16}/;

// The prefixes of the providers' keys, at the start of a text or after a character that is no letter or digit:
// OpenAI's, Anthropic's and others' `sk-`, xAI's `xai-`, Groq's `gsk_` and Google's `AIza`.
const KEY_PREFIX = /(?:^|[^A-Za-z0-9])(?:sk-|xai-|gsk_|AIza)/;

// A key of hex digits only: Azure's 32, or more, as some providers' 64.
const HEX_KEY = /^[0-9A-Fa-f]{32,}$/;

/**
 * Whether `text` is shaped like a pasted API key: it holds a provider's key prefix (`sk-`, `xai-`, `gsk_`, `AIza`)
 * at its start or after a character that is no letter or digit, or it is 32 hex digits or more. A model name that
 * starts so, such as `sk-model-alias`, or is all hex digits so, looks like one too.
 */
export function looksLikeKey(text: string): boolean {
  return KEY_PREFIX.test(text) || HEX_KEY.test(text);
}

// The fewest characters of a key that is a secret. A shorter one, such as a local server's dummy one, is part of
// many names and URLs.
const SHORTEST_KEY = 8;

/** Whether `text` is or holds one of `keys`, those under 8 characters aside. */
export function holdsKey(text: string, keys: readonly string[]): boolean {
  return keys.some((key) => key.length >= SHORTEST_KEY && text.includes(key));
}

/** Return the refusal of a connection name that looks like an API key, or is or holds a secret yian has. */
export function keyNameError(): YianRangeError {
  return new YianRangeError(
    "A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short " +
      "name of your own",
  );
}

/** The refusal of an endpoint that holds an API key (`urlHoldsKey`). */
export const KEY_IN_ENDPOINT = "The endpoint contains an API key, which run logs would show; leave the key out of it";

/**
 * Return `name` if it can name a new connection or be requested: the name of a saved one
 * (`checkSavedName`), and not shaped like an API key, since names show in logs. Throws `RangeError`
 * otherwise, never echoing the name.
 */
export function checkConnectionName(name: unknown): string {
  if (KEY_SHAPED.test(checkSavedName(name))) throw keyNameError();
  return name as string;
}

/** Say why no run uses `subject`, a saved connection whose name `checkConnectionName` refuses, and what helps. */
export function renameText(subject: string): string {
  return `${subject}'s name looks like an API key, and run logs show names; give it another with \`yian connection rename\``;
}

/**
 * Return `name` if a saved connection can have it: 1 to 32 lowercase letters, digits and hyphens,
 * starting and ending with a letter or digit. An earlier yian also saved names shaped like an API key,
 * so those can still be read, listed, renamed and removed. Throws `RangeError` otherwise, never echoing
 * the name; one starting with `env:`, the environment's key connections, gets its own message.
 */
export function checkSavedName(name: unknown): string {
  if (typeof name === "string" && CONNECTION_NAME.test(name)) return name;
  if (typeof name === "string" && name.startsWith("env:")) {
    throw new YianRangeError("Connection names starting with env: are reserved for environment keys");
  }
  throw new YianRangeError(
    "A connection name has 1 to 32 lowercase letters, digits and hyphens, and starts and ends with a letter or digit",
  );
}

// The variables an `env:` connection can name.
const ENV_VARIABLES: ReadonlySet<string> = new Set(ENV_CONNECTION_VARIABLES.map((each) => each.variable));

/**
 * Return `name` if a run can request a connection by it: a saved connection's name
 * (`checkConnectionName`), or `env:` and a variable an environment connection is read from
 * (`ENV_CONNECTION_VARIABLES`). Throws `RangeError` otherwise, never echoing the name.
 */
export function checkRequestedName(name: unknown): string {
  if (typeof name === "string" && name.startsWith("env:")) {
    if (ENV_VARIABLES.has(name.slice("env:".length))) return name;
    throw new YianRangeError(
      "An env: connection names a provider key variable, AZURE_OPENAI_AD_TOKEN, OLLAMA_BASE_URL or VLLM_BASE_URL",
    );
  }
  return checkConnectionName(name);
}

/** Whether `name` is one a run can request (`checkRequestedName`). */
export function isRequestedName(name: unknown): name is string {
  try {
    checkRequestedName(name);
    return true;
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}
