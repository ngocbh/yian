/**
 * MCP servers whose tools a flow calls as host tools.
 *
 * `mcpServer` describes a Model Context Protocol server: a command started as a subprocess that
 * speaks over stdio, or a streamable HTTP endpoint. `McpServer.open` starts the server's client,
 * lists the server's tools once and exposes each as a `FunctionTool`; `close` stops the client and
 * the subprocess. A call returns the server's structured content, or its content rendered as text.
 * A failed call throws an `McpError` whose tool error kinds tell an AGENT's tool loop whether its
 * model reads the error and a TOOL node whether `retries:` apply; a stop of the calling run or
 * `close()` ends a waiting call.
 *
 * Knows about: the MCP SDK client (`@modelcontextprotocol/client`, imported when a server opens),
 * `defaults`, `platform` (the version, and `safeFetch` for every HTTP request), `tools/context`,
 * `tools/errors`, `tools/function_tools`, `tools/types` (the output schema check), `llm/body`
 * (exact JSON writes), `llm/errors` (scrubbing the server's secrets from errors, and reading its
 * stdio lines within the received-JSON bounds), `llm/auth`, typesys and diagnostics.
 */

import { type ChildProcess, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import type { Socket } from "node:net";
import type { Writable } from "node:stream";

import type * as Sdk from "@modelcontextprotocol/client";

import { current } from "../defaults.ts";
import { compareCodeUnits, reprText } from "../diagnostics.ts";
import { base64Forms, replaceForms, type SecretForm, secretForms } from "../llm/auth.ts";
import { encodeBody } from "../llm/body.ts";
import { parseReceivedJson, receivedBound, scrubError } from "../llm/errors.ts";
import { toolSchemaFault } from "../llm/json_schema.ts";
import { LOOPBACK_HOSTS, processWarn, RedirectError, safeFetch, VERSION } from "../platform.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { freezeParsed, type JsonObject, logJson, oneLineName, parseJson } from "../typesys/json.ts";
import {
  buildValueAs,
  cutText,
  fromHost,
  isRecord,
  jsonPart,
  jsTypeName,
  quoteAsJson,
  rejectDeepNesting,
  renderValuePath,
  type Type,
  TypeCheckError,
  writeAsText,
} from "../typesys/values.ts";
import type { ToolContext } from "./context.ts";
import { MODEL_TEXT, ownModelText, TOOL_ERROR, ToolCheckError, type ToolErrorKind } from "./errors.ts";
import { FunctionTool, type RecordedTool } from "./function_tools.ts";
import { isCallableName, visibleToolName } from "./grants.ts";
import { inputTypeFromJsonSchema } from "./types.ts";

/**
 * The brands of `McpError`, `AlreadyOpenError` and `McpServer`. yian checks them rather than
 * `instanceof`, so an error or server from another copy of yian (an npm install beside a workspace
 * one) is still known.
 */
const MCP_ERROR = Symbol.for("yian.mcp_error");
const ALREADY_OPEN = Symbol.for("yian.mcp_already_open");
const MCP_SERVER = Symbol.for("yian.mcp_server");

const REPORTED: readonly ToolErrorKind[] = Object.freeze(["reported"]);
const REPORTED_PERMANENT: readonly ToolErrorKind[] = Object.freeze(["reported", "permanent"]);
const REPORTED_TRANSIENT: readonly ToolErrorKind[] = Object.freeze(["reported", "transient"]);
const PERMANENT: readonly ToolErrorKind[] = Object.freeze(["permanent"]);

/**
 * Base class of the errors yian throws for an MCP server. Its texts name the server by its label;
 * a run that opens the server on first use names it by its `tools` key instead.
 */
export class McpError extends Error {
  override name = "McpError";
}

Object.defineProperty(McpError.prototype, MCP_ERROR, { value: true });

/**
 * An MCP server didn't start, didn't list its tools in time, or listed bad tools.
 *
 * The message names the server's label. For a stdio server it ends with the last lines the server
 * wrote to stderr; for an HTTP server it names only the error type and HTTP status, never the URL,
 * which may hold a token. As a call's error, when a run opens the server on first use, an AGENT's
 * model reads it as the call's result: only `MCP server '<label>' didn't start (McpConnectError)`,
 * never what the server or the system said.
 */
export class McpConnectError extends McpError {
  override name = "McpConnectError";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED;
  [MODEL_TEXT] = "An MCP server didn't start (McpConnectError)";
}

/** The MCP SDK, which opening an MCP server needs, isn't installed; the import error is the `cause`. */
export class McpSdkMissingError extends McpError {
  override name = "McpSdkMissingError";
}

/**
 * An MCP server returned an error result for a tool call, or the call failed locally.
 *
 * For an error result the message is the result's content rendered as text, as a successful
 * call's text result is: text blocks, then one-line markers for media. For any other failure
 * while the server is up (for example structured content that isn't a yian value or fails the
 * tool's output schema, thrown as the subclass `McpOutputError`) it names only the server, the
 * tool and the error type. An AGENT's model reads it as the call's result.
 */
export class McpToolError extends McpError {
  override name = "McpToolError";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED;
}

/**
 * An MCP server's tool result failed yian's check: its structured content isn't a yian value, or
 * the tool lists an `outputSchema` and the result had no structured content or content that
 * doesn't fit the schema.
 *
 * It is permanent as well as reported, since yian ran the check and another attempt would call the
 * tool again.
 */
export class McpOutputError extends McpToolError {
  override name = "McpOutputError";
  override readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_PERMANENT;
}

/**
 * An MCP server answered a tool call with a JSON-RPC error.
 *
 * The message names the server and the tool and holds the server's error message and code. An
 * AGENT's model reads it as the call's result.
 */
export class McpRequestError extends McpError {
  override name = "McpRequestError";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED;
  /** The JSON-RPC error code. */
  readonly code: number;

  /**
   * @param message The error message.
   * @param code The JSON-RPC error code.
   */
  constructor(message: string, code: number) {
    super(message);
    this.code = code;
  }
}

/**
 * An MCP server rejected a tool call as malformed or unknown; retrying can't help.
 *
 * Thrown for the JSON-RPC codes -32700, -32600, -32601 and -32602.
 */
export class McpInvalidRequestError extends McpRequestError {
  override name = "McpInvalidRequestError";
  override readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_PERMANENT;
}

/** A tool call took longer than the server's call timeout. */
export class McpTimeoutError extends McpError {
  override name = "McpTimeoutError";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_TRANSIENT;
  /** Always `null`: the next attempt waits the computed backoff. */
  readonly retryAfter: number | null = null;
}

/**
 * A tool call failed because the HTTP connection to the server failed.
 *
 * The message names only the server and the error type or HTTP status, never the URL or the
 * error text, which may hold a token. An AGENT's model reads only
 * `MCP server '<label>' failed to answer (McpTransportError)`.
 */
export class McpTransportError extends McpError {
  override name = "McpTransportError";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_TRANSIENT;
  [MODEL_TEXT] = "An MCP server failed to answer (McpTransportError)";
  /** Always `null`: the next attempt waits the computed backoff. */
  readonly retryAfter: number | null = null;
}

/**
 * The MCP server is gone: yian closed it, its process, connection or session ended, or it sent a
 * message over `YIAN_MAX_MCP_MESSAGE_BYTES` or, on stdio, past the received-JSON bounds, which the
 * message then names. Also a use of a server that isn't open: it never opened, or its host closed
 * it, even mid-run (`MCP server '<label>' is not open`).
 *
 * For a stdio server that ended on its own, the message says how: its exit code or signal. A call
 * in flight then also names its tool and ends with the last lines the server wrote to stderr,
 * with the server's secrets scrubbed. A later call reconnects such a server once (see
 * `McpServer`); when that fails, the calls that waited on it get the reason, and later calls,
 * like calls to a server yian closed, throw it at once. The host still closes the server.
 *
 * An AGENT's model reads it as the call's result, since one server serves many calls: only
 * `MCP server '<label>' stopped (McpServerClosed)`, never what the server wrote. It is permanent,
 * since a call the server may have been running is never sent again.
 */
export class McpServerClosed extends McpError {
  override name = "McpServerClosed";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_PERMANENT;
  [MODEL_TEXT] = "An MCP server stopped (McpServerClosed)";
}

/** Return `error` with the text an AGENT's model reads for it: that the server `label` failed to answer. */
function unanswered(error: McpTransportError, label: string): McpTransportError {
  error[MODEL_TEXT] = `MCP server '${label}' failed to answer (McpTransportError)`;
  return error;
}

/** Return `error` with the text an AGENT's model reads for it: that the server `label` didn't start. */
function didntStart(error: McpConnectError, label: string): McpConnectError {
  error[MODEL_TEXT] = `MCP server '${label}' didn't start (McpConnectError)`;
  return error;
}

/** The calling run stopped while the tool call waited, so the call was cancelled. */
export class McpCallCancelled extends McpError {
  override name = "McpCallCancelled";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = PERMANENT;
}

/**
 * The calling agent took a host interrupt (`ToolContext.interrupted`): a call that waited was
 * cancelled on the server, and one not yet sent never was. An AGENT's model reads it as the call's
 * result.
 */
export class McpCallInterrupted extends McpError {
  override name = "McpCallInterrupted";
  readonly [TOOL_ERROR]: readonly ToolErrorKind[] = REPORTED_PERMANENT;
}

/** Thrown by `open()` and `openForRun()` when the server is already open or still opening. */
export class AlreadyOpenError extends Error {
  override name = "AlreadyOpenError";
}

Object.defineProperty(AlreadyOpenError.prototype, ALREADY_OPEN, { value: true });

/** Return whether `value` carries `brand`; never throws, so a hostile object has no brand. */
function hasBrand(value: unknown, brand: symbol): boolean {
  if (value === null || (typeof value !== "object" && typeof value !== "function")) return false;
  try {
    return (value as Record<symbol, unknown>)[brand] === true;
  } catch {
    return false;
  }
}

/** Return whether `value` is an `McpError` from any copy of yian. */
export function isMcpError(value: unknown): value is McpError {
  return hasBrand(value, MCP_ERROR);
}

/** Return whether `value` is an `AlreadyOpenError` from any copy of yian. */
export function isAlreadyOpenError(value: unknown): value is AlreadyOpenError {
  return hasBrand(value, ALREADY_OPEN);
}

/** The options of `mcpServer`. */
export interface McpServerOptions {
  /** The executable that starts a stdio server. Pass exactly one of `command` and `url`. */
  command?: string;
  /** The command's arguments. Only with `command`. */
  args?: readonly string[];
  /**
   * Variables merged over the MCP SDK's safe default environment (`PATH`, `HOME` and a few
   * others), so the host's secrets reach the server only when passed here. Only with `command`.
   */
  env?: Readonly<Record<string, string>>;
  /** The command's working directory; the host's when absent. Only with `command`. */
  cwd?: string;
  /** The `https` endpoint of a streamable HTTP server; `http` only on `localhost`, `127.0.0.1` or `[::1]`. */
  url?: string;
  /** HTTP headers sent with every request, for example `Authorization`. Only with `url`. */
  headers?: Readonly<Record<string, string>>;
  /**
   * Longest wait in seconds for one tool call. When absent, `YIAN_MCP_CALL_TIMEOUT_SECONDS` (300)
   * is read when the server opens.
   */
  timeout?: number;
  /**
   * Longest wait in seconds for the server to start and list its tools. When absent,
   * `YIAN_MCP_CONNECT_TIMEOUT_SECONDS` (30) is read when the server opens.
   */
  connectTimeout?: number;
  /**
   * The name used in errors; the command's basename, or the URL's host, when absent. A run that
   * opens the server on first use names it by its `tools` key instead.
   */
  label?: string;
  /** Whether the server's tools may run beside other calls: all of them, or those named. */
  concurrencySafe?: boolean | readonly string[];
  /**
   * Narrow the tools the server lists, by exact name, before anything sees them: with `allow`,
   * only those are kept, in the server's order; with `deny`, those are dropped. A name the server
   * doesn't list is ignored. A call to a tool left out never reaches the server.
   */
  tools?: { readonly allow?: readonly string[]; readonly deny?: readonly string[] };
  /**
   * The server's version, which the host chooses: a run that opens the server on first use lists
   * it again when the version or `tools` changes, and reuses its recorded tools while neither does.
   * 1 to 64 letters, digits, `.`, `_`, `:` or `-`. It is recorded as given, so it must hold no
   * secret: build it from the server's non-secret definition.
   */
  version?: string;
}

/** A server's `tools` option, checked: each list sorted by code unit and without duplicates. */
export interface McpToolFilter {
  /** The only tools kept; `null` keeps every tool. */
  readonly allow: readonly string[] | null;
  /** The tools dropped; `null` drops none. */
  readonly deny: readonly string[] | null;
}

/** The keys `mcpServer` takes, in the order its docs give them. */
const OPTION_KEYS: readonly string[] = Object.freeze([
  "command",
  "args",
  "env",
  "cwd",
  "url",
  "headers",
  "timeout",
  "connectTimeout",
  "label",
  "concurrencySafe",
  "tools",
  "version",
]);

/** The checked options of an MCP server, as `mcpServer` builds them. */
export interface McpServerSpec {
  readonly command: string | undefined;
  readonly args: readonly string[];
  readonly env: Readonly<Record<string, string>> | undefined;
  readonly cwd: string | undefined;
  readonly url: string | undefined;
  readonly headers: Readonly<Record<string, string>> | undefined;
  readonly timeout: number | undefined;
  readonly connectTimeout: number | undefined;
  readonly label: string | undefined;
  readonly concurrencySafe: boolean | readonly string[];
  readonly tools: McpToolFilter;
  readonly version: string | null;
}

/**
 * Describe an MCP server, started as a command over stdio or reached by URL.
 *
 * Nothing starts until the server is opened with `open()`. An option given as `null` counts as
 * absent, as `undefined` does.
 *
 * @returns The server, not yet open.
 * @throws {TypeError} An option has the wrong type: `args` a string or holding a non-string, `env`
 *   or `headers` not a record of strings to strings, a timeout not a number, `concurrencySafe`
 *   neither a boolean nor an array of strings, `tools` not a plain object or a list of it not an
 *   array of strings, or `version` not a string.
 * @throws {RangeError} Neither or both of `command` and `url` are given, `url` is not an `http` or
 *   `https` URL with a host or is an `http` URL of a host other than `localhost`, `127.0.0.1` and
 *   `[::1]`, an option is given for the other kind of server, a timeout is not positive and
 *   finite, `command` or `label` is empty, `tools` has a key other than `allow` and `deny`, an
 *   empty name, or a name in both lists, `version` isn't 1 to 64 letters, digits, `.`, `_`, `:` or
 *   `-`, or `options` has a key that is no option, so a misspelled `tools` can't leave every tool
 *   offered.
 *
 * @example
 * const files = mcpServer({ command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", "."] });
 */
export function mcpServer(options: McpServerOptions): McpServer {
  for (const key of Object.keys(options)) {
    if (!OPTION_KEYS.includes(key)) {
      throw new YianRangeError(`mcpServer has no option ${reprText(key)}; it takes ${OPTION_KEYS.join(", ")}`);
    }
  }
  // A `null` option is absent.
  const absent = <T>(value: T | null): T | undefined => (value === null ? undefined : value);
  const command = absent(options.command);
  const args = absent(options.args);
  const env = absent(options.env);
  const cwd = absent(options.cwd);
  const url = absent(options.url);
  const headers = absent(options.headers);
  const timeout = absent(options.timeout);
  const connectTimeout = absent(options.connectTimeout);
  const label = absent(options.label);
  const concurrencySafe = absent(options.concurrencySafe);
  const tools = absent(options.tools);
  const version = absent(options.version);
  if ((command === undefined) === (url === undefined)) {
    throw new YianRangeError("mcpServer needs exactly one of command or url");
  }
  if (command !== undefined) {
    if (typeof command !== "string") {
      throw new YianTypeError(`mcpServer command must be a string, got ${jsTypeName(command)}`);
    }
    if (command === "") throw new YianRangeError("mcpServer command must not be empty");
    if (headers !== undefined) {
      throw new YianRangeError("mcpServer headers needs url; a command server takes env instead");
    }
  } else {
    if (typeof url !== "string") throw new YianTypeError(`mcpServer url must be a string, got ${jsTypeName(url)}`);
    const host = urlHost(url);
    if (host === "") throw new YianRangeError("mcpServer url must be an http or https URL with a host");
    // As base_url's rule: headers and URL tokens never cross the network in cleartext.
    if (/^http:/i.test(url) && !LOOPBACK_HOSTS.includes(host.replace(/^\[(.*)\]$/, "$1"))) {
      throw new YianRangeError("mcpServer url must use https; http is allowed only for localhost, 127.0.0.1, and ::1");
    }
    // An empty args array or string counts as not given.
    const argsGiven = args !== undefined && (args as unknown) !== "" && !(Array.isArray(args) && args.length === 0);
    for (const [name, given] of [
      ["args", argsGiven],
      ["env", env !== undefined],
      ["cwd", cwd !== undefined],
    ] as const) {
      if (given) throw new YianRangeError(`mcpServer ${name} needs command; a url server takes headers instead`);
    }
  }
  const checkedArgs = checkArgs(args);
  const checkedEnv = checkStringRecord("env", env);
  const checkedHeaders = checkStringRecord("headers", headers);
  if (cwd !== undefined && typeof cwd !== "string") {
    throw new YianTypeError(`mcpServer cwd must be a string, got ${jsTypeName(cwd)}`);
  }
  checkSeconds("timeout", timeout);
  checkSeconds("connectTimeout", connectTimeout);
  if (label !== undefined) {
    if (typeof label !== "string") throw new YianTypeError(`mcpServer label must be a string, got ${jsTypeName(label)}`);
    if (label === "") throw new YianRangeError("mcpServer label must not be empty");
  }
  return new McpServer({
    command,
    args: checkedArgs,
    env: checkedEnv,
    cwd,
    url,
    headers: checkedHeaders,
    timeout,
    connectTimeout,
    label,
    concurrencySafe: checkConcurrencySafe(concurrencySafe),
    tools: checkToolFilter(tools),
    version: checkVersion(version),
  });
}

/**
 * Return the hostname of an `http` or `https` URL, or `""` when `url` is not one. The scheme and
 * `//` must be spelled out: `new URL` alone reads `http:example.com` as having a host.
 */
function urlHost(url: string): string {
  if (!/^https?:\/\//i.test(url)) return "";
  try {
    return new URL(url).hostname;
  } catch {
    return "";
  }
}

/** Return a frozen copy of `args`, or throw `TypeError` unless it is an array of strings. */
function checkArgs(args: unknown): readonly string[] {
  if (args === undefined) return Object.freeze([]);
  if (!Array.isArray(args)) {
    throw new YianTypeError("mcpServer args must be an array of strings, not a single string");
  }
  const copy: string[] = [];
  // Index every slot, so a hole reads as `undefined` and fails.
  for (let i = 0; i < args.length; i++) {
    const arg: unknown = args[i];
    if (typeof arg !== "string") throw new YianTypeError("mcpServer args must hold only strings");
    copy.push(arg);
  }
  return Object.freeze(copy);
}

/** Return a frozen copy of `value`, or throw `TypeError` unless it is a record of strings to strings. */
function checkStringRecord(name: string, value: unknown): Readonly<Record<string, string>> | undefined {
  if (value === undefined) return undefined;
  if (!isRecord(value)) throw new YianTypeError(`mcpServer ${name} must be a record of strings to strings`);
  const entries = Object.entries(value);
  for (const [key, item] of entries) {
    if (typeof item !== "string") {
      throw new YianTypeError(`mcpServer ${name} must map strings to strings; ${reprText(key)} doesn't`);
    }
  }
  return Object.freeze(Object.fromEntries(entries) as Record<string, string>);
}

/** Throw unless `value` is `undefined` or a positive, finite number of seconds. */
function checkSeconds(name: string, value: unknown): void {
  if (value === undefined) return;
  if (typeof value !== "number") {
    throw new YianTypeError(`mcpServer ${name} must be a number of seconds, got ${jsTypeName(value)}`);
  }
  if (!(value > 0 && value < Infinity)) {
    throw new YianRangeError(`mcpServer ${name} must be positive and finite, got ${value}`);
  }
}

/** Return `value` (a frozen copy of an array), `false` when absent, or throw `TypeError`. */
function checkConcurrencySafe(value: unknown): boolean | readonly string[] {
  const message = "mcpServer concurrencySafe must be a boolean or an array of tool names";
  if (value === undefined) return false;
  if (typeof value === "boolean") return value;
  if (!Array.isArray(value)) throw new YianTypeError(message);
  const names: string[] = [];
  for (let i = 0; i < value.length; i++) {
    const name: unknown = value[i];
    if (typeof name !== "string") throw new YianTypeError(message);
    names.push(name);
  }
  return Object.freeze(names);
}

/**
 * Return `value` as a frozen filter whose lists are sorted by code unit and without duplicates,
 * so two spellings of one filter are equal; or throw.
 */
function checkToolFilter(value: unknown): McpToolFilter {
  if (value === undefined) return Object.freeze({ allow: null, deny: null });
  if (!isRecord(value)) {
    throw new YianTypeError(`mcpServer tools must be an object holding allow or deny, got ${jsTypeName(value)}`);
  }
  for (const key of Object.keys(value)) {
    if (key !== "allow" && key !== "deny") {
      throw new YianRangeError(`mcpServer tools takes allow and deny, not ${reprText(key)}`);
    }
  }
  const allow = checkToolNames("allow", value["allow"]);
  const deny = checkToolNames("deny", value["deny"]);
  const denied = new Set(deny);
  const both = allow?.filter((name) => denied.has(name)) ?? [];
  if (both.length > 0) throw new YianRangeError(`mcpServer tools names ${writeAsText(both)} in both allow and deny`);
  return Object.freeze({ allow, deny });
}

/** Return the tool names `value` holds, sorted and once each; `null` when absent; or throw. */
function checkToolNames(list: "allow" | "deny", value: unknown): readonly string[] | null {
  if (value === undefined || value === null) return null;
  const message = `mcpServer tools.${list} must be an array of tool names`;
  if (!Array.isArray(value)) throw new YianTypeError(message);
  const names = new Set<string>();
  // Index every slot, so a hole reads as `undefined` and fails.
  for (let i = 0; i < value.length; i++) {
    const name: unknown = value[i];
    if (typeof name !== "string") throw new YianTypeError(message);
    if (name === "") throw new YianRangeError(`mcpServer tools.${list} must not hold an empty name`);
    names.add(name);
  }
  return Object.freeze([...names].sort(compareCodeUnits));
}

/** A server's `version`: 1 to 64 letters, digits, `.`, `_`, `:` or `-`. */
export const SERVER_VERSION = /^[A-Za-z0-9._:-]{1,64}$/;

/** Return `value`, a server's version, or `null` when absent; or throw, never naming the value. */
function checkVersion(value: unknown): string | null {
  if (value === undefined) return null;
  if (typeof value !== "string") {
    throw new YianTypeError(`mcpServer version must be a string, got ${jsTypeName(value)}`);
  }
  if (!SERVER_VERSION.test(value)) {
    throw new YianRangeError("mcpServer version must be 1 to 64 letters, digits, '.', '_', ':' or '-'");
  }
  return value;
}

/** Whether `filter` keeps the listed tool `name`, matched exactly. */
function filterKeeps(filter: McpToolFilter, name: unknown): boolean {
  const holds = (list: readonly string[]) => list.includes(name as string);
  return (filter.allow === null || holds(filter.allow)) && !(filter.deny !== null && holds(filter.deny));
}

/** A server that keeps returning cursors would otherwise keep `open()` listing forever. */
const MAX_PAGES = 100;

/** The owner of a server the host opened. */
const HOST = "host";

/** The longest delay `setTimeout` takes; a longer one fires at once. */
const MAX_TIMER_MS = 2 ** 31 - 1;

/** JSON-RPC codes for a request the server can't parse, route or accept. */
const INVALID_REQUEST_CODES: ReadonlySet<number> = new Set([-32700, -32600, -32601, -32602]);

/** The JSON-RPC code of a request the server refuses as invalid; a refused redirect gets it too. */
const INVALID_REQUEST = -32600;

/** How long closing an HTTP server waits for the server to end its session. */
const TERMINATE_SESSION_MS = 5000;

/** The largest integer JSON over HTTP carries exactly: the SDK writes it with `JSON.stringify`. */
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);

/**
 * The errors `safeFetch` rejected an MCP HTTP request with because the request failed (no
 * connection, a reset), so a call that fails with one is a transport error.
 */
const transportFailures = new WeakSet<object>();

/**
 * Remember `error`, what `safeFetch` rejected the request `init` with, as a transport failure
 * unless it is a refused redirect or the request was aborted; then rethrow it.
 */
function remember(error: unknown, init: RequestInit | undefined): never {
  if (!(error instanceof RedirectError) && !init?.signal?.aborted && typeof error === "object" && error !== null) {
    transportFailures.add(error);
  }
  throw error;
}

/**
 * The errors a stdio send waiting on a full pipe failed with: the server may have read some or
 * all of its line, so the call counts as sent.
 */
const partlyWritten = new WeakSet<object>();

const CR = 0x0d;
const LF = 0x0a;

/**
 * Return `response` with a body that fails once one message passes `max` bytes: one event of a
 * `text/event-stream` body (its bytes other than line ends, up to the blank line that ends it),
 * else the whole body. On the failure `onOverflow` runs and the body errors with a message that
 * names only the cap, never the bytes read.
 */
export function capResponse(response: Response, max: number, onOverflow: () => void): Response {
  // A 204 or 205 answer can't be rebuilt with a body.
  if (response.body === null || response.status === 204 || response.status === 205) return response;
  const type = response.headers.get("content-type")?.split(";")[0]!.trim().toLowerCase();
  const sse = type === "text/event-stream";
  let size = 0;
  // Whether the current line has no bytes yet, so a line end there is a blank line.
  let blank = true;
  // Whether the last byte was a CR, so an LF right after it ends no second line.
  let afterCr = false;
  const fail = (controller: TransformStreamDefaultController<Uint8Array>) => {
    onOverflow();
    controller.error(new Error(`MCP server sent a message over ${max} bytes`));
  };
  const capped = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      if (!sse) {
        size += chunk.length;
        if (size > max) return fail(controller);
      } else {
        for (let i = 0; i < chunk.length; i++) {
          const byte = chunk[i]!;
          if (byte === LF && afterCr) {
            afterCr = false;
            continue;
          }
          afterCr = byte === CR;
          if (byte === CR || byte === LF) {
            if (blank) size = 0;
            blank = true;
          } else {
            blank = false;
            if (++size > max) return fail(controller);
          }
        }
      }
      controller.enqueue(chunk);
    },
  });
  const { status, statusText, headers } = response;
  return new Response(response.body.pipeThrough(capped), { status, statusText, headers });
}

/** One connection of a server: what one `open()` started, and what `close()` ends. */
interface Generation {
  /** Aborted when the open fails, times out or is closed; ends a pending connect or listing. */
  readonly stop: AbortController;
  /** The SDK module, once loaded; its error classes classify a failed call. */
  sdk: typeof Sdk | undefined;
  client: Sdk.Client | undefined;
  transport: StdioTransport | Sdk.StreamableHTTPClientTransport | undefined;
  /** `"host"`, or the token of the run that opened the server, once its tools are listed. */
  owner: string | undefined;
  tools: readonly FunctionTool[] | undefined;
  /** The listed tools yian can't use, which `tools` leaves out. */
  refused: readonly RefusedTool[];
  /**
   * The type of each tool that listed an `outputSchema`, by name, for the check of its results;
   * `null` when the schema is too deep or unsupported, which skips the check.
   */
  outputTypes: ReadonlyMap<string, Type | null>;
  /** The longest wait for one call in seconds, read when the server opened. */
  callTimeout: number;
  /** Whether `close()` ran on this connection. */
  closed: boolean;
  /** Whether the server is known gone: its transport closed. */
  gone: boolean;
  /** What a message from the server passed, which closed the connection: `sent a message over ...`. */
  overflow: string | undefined;
  /** The calls in flight, which `close()` aborts. */
  readonly calls: Set<AbortController>;
  /** The shutdown, once started. */
  closing: Promise<void> | undefined;
  /**
   * The one attempt to reconnect, once a call found the server gone: the new connection, or
   * `undefined` when the attempt failed or `close()` ran.
   */
  reconnecting: Promise<Generation | undefined> | undefined;
  /** The connection the reconnect is opening, which `close()` closes too. */
  next: Generation | undefined;
  /** Why the reconnect failed. */
  reconnectError: Error | undefined;
}

/** A new connection, not yet started. */
function newGeneration(): Generation {
  return {
    stop: new AbortController(),
    sdk: undefined,
    client: undefined,
    transport: undefined,
    owner: undefined,
    tools: undefined,
    refused: [],
    outputTypes: new Map(),
    callTimeout: 0,
    closed: false,
    gone: false,
    overflow: undefined,
    calls: new Set(),
    closing: undefined,
    reconnecting: undefined,
    next: undefined,
    reconnectError: undefined,
  };
}

/**
 * An MCP server whose tools a flow calls as host tools.
 *
 * Build one with `mcpServer`. While open, `tools` holds the tools the server listed when it
 * opened, narrowed by its `tools` option; a later change to the server's tool list is ignored. A
 * server opened with `open()` belongs to the host, which closes it; `await using` does both.
 *
 * When an open server ends on its own (its process exits, or an HTTP server forgets the session),
 * the next call reconnects it once, with the same tools: it starts the command again or opens a
 * new session, then sends the call. Concurrent calls share that one attempt. A call the server may
 * have been running is never sent again; it fails with `McpServerClosed`.
 *
 * @example
 * await using files = await mcpServer({ command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem", "."] }).open();
 * const names = files.tools.map((tool) => tool.name);
 */
export class McpServer {
  /** The name used in errors: the `label` option, else the command's basename, else the URL's host. */
  readonly label: string;
  /** The checked options, read when the server opens. */
  private readonly spec: McpServerSpec;
  /** The connection from `open()` until `close()`; a later open replaces it. */
  private generation: Generation | undefined;
  /**
   * Whether `close()` ran, or the last `open()` failed, since the last `open()` began, so a call
   * fails as closed, not as never opened.
   */
  private closeRequested = false;
  /** The forms of its secrets scrubbed from every error `open()` and a call throw. */
  private readonly secrets: readonly SecretForm[];
  /** How an HTTP server negotiates the protocol era; tests set `"legacy"`. Stdio is always legacy. */
  private mode: "auto" | "legacy" = "auto";
  /** The token of the run in progress that was given the server unopened (`claimForRun`). */
  private claimedBy: string | undefined;

  /** Keep a spec `mcpServer` checked; build a server with `mcpServer`, not this constructor. */
  constructor(spec: McpServerSpec) {
    this.spec = spec;
    this.secrets = secretFormsOf(spec);
    if (spec.label !== undefined) this.label = spec.label;
    // The text after the last `/`; a command ending in `/` keeps the whole command.
    else if (spec.command !== undefined) this.label = spec.command.split("/").pop() || spec.command;
    else this.label = urlHost(spec.url ?? "") || "mcp";
  }

  /** Whether the server is open and its tools are listed. */
  get isOpen(): boolean {
    return this.generation?.owner !== undefined;
  }

  /**
   * Whether an open server has gone away. The next call reconnects it once when it ended on its
   * own; otherwise calls fail at once until it is reopened.
   */
  get isClosed(): boolean {
    const generation = this.generation;
    return generation?.owner !== undefined && generation.gone;
  }

  /** @internal The `concurrencySafe` option: whether all, or which, of its tools may run beside other calls. */
  get concurrencySafe(): boolean | readonly string[] {
    return this.spec.concurrencySafe;
  }

  /** The `tools` option, checked: the names its listing keeps and drops. Known without opening. */
  get toolFilter(): McpToolFilter {
    return this.spec.tools;
  }

  /** The `version` option; `null` when absent. */
  get version(): string | null {
    return this.spec.version;
  }

  /**
   * @internal Claim the unopened server for the run `token` until it releases it
   * (`releaseClaim`), so no other run, nor the host, opens it meanwhile.
   *
   * @returns `null` once it is claimed for `token`; else why not: `opened` when it is open or
   *   opening, `given` when another run holds it.
   */
  claimForRun(token: string): "opened" | "given" | null {
    if (this.generation !== undefined) return "opened";
    if (this.claimedBy !== undefined && this.claimedBy !== token) return "given";
    this.claimedBy = token;
    return null;
  }

  /** @internal Release the run `token`'s claim (`claimForRun`); another's stays. */
  releaseClaim(token: string): void {
    if (this.claimedBy === token) this.claimedBy = undefined;
  }

  /** Whether a run, not the host, opened the server and has not closed it. */
  get openedByRun(): boolean {
    const owner = this.generation?.owner;
    return owner !== undefined && owner !== HOST;
  }

  /**
   * The server's tools, in the order it listed them, but those its `tools` option drops and those
   * yian can't use (`refused`).
   *
   * @throws {McpServerClosed} The server is not open.
   */
  get tools(): readonly FunctionTool[] {
    const generation = this.generation;
    if (generation?.owner === undefined || generation.tools === undefined) throw this.notOpenError();
    return generation.tools;
  }

  /**
   * The tools the server listed that yian can't use, each with why, which `tools` leaves out: one
   * listed twice, without a name, with half a character in it, whose schema's type isn't `object`,
   * or with a schema a `FunctionTool` refuses. One without a name is `tool 3 of its list`.
   *
   * @throws {McpServerClosed} The server is not open.
   */
  get refused(): readonly RefusedTool[] {
    const generation = this.generation;
    if (generation?.owner === undefined) throw this.notOpenError();
    return generation.refused;
  }

  /**
   * Start the server, wait until it lists its tools, and keep it running; the host must then
   * `close()` it.
   *
   * @param options.signal Aborting it while the server starts closes the server and rejects with
   *   the signal's reason.
   * @returns This server.
   * @throws {AlreadyOpenError} The server is already open, or still opening.
   * @throws {McpSdkMissingError} The MCP SDK (`@modelcontextprotocol/client`) is not installed.
   * @throws {McpConnectError} The server doesn't start, doesn't list its tools within the connect
   *   timeout, or `concurrencySafe` names a tool it doesn't list; or `close()` ran while it started.
   */
  open(options: { signal?: AbortSignal } = {}): Promise<this> {
    return this.start(HOST, options.signal);
  }

  /**
   * Open the server on behalf of the run `token`, which closes it when it ends.
   *
   * @param token The opening run's ownership token.
   * @param options.signal As `open()`'s.
   * @returns This server.
   * @throws As `open()` throws.
   */
  openForRun(token: string, options: { signal?: AbortSignal } = {}): Promise<this> {
    return this.start(token, options.signal);
  }

  /**
   * Stop the server and its client: end the calls in flight, then the client and the server's
   * process group, and a reconnect's new server too. Never rejects; closing twice, or before
   * `open()`, does nothing more. A close that is still running when the server is opened again
   * leaves the new connection alone.
   */
  close(): Promise<void> {
    this.closeRequested = true;
    const generation = this.generation;
    if (generation === undefined) return Promise.resolve();
    generation.closed = true;
    // Detached at once, so an `open()` right after starts a connection this close leaves alone.
    this.generation = undefined;
    const next = generation.next;
    if (next === undefined) return this.shutdown(generation);
    next.closed = true;
    return Promise.all([this.shutdown(generation), this.shutdown(next)]).then(() => {});
  }

  /** Close the server, for `await using`. */
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }

  /** Open a new connection and record `owner` once its tools are listed. */
  private async start(owner: string, signal: AbortSignal | undefined): Promise<this> {
    // Checked and set before the first `await`, so two racing opens can't both start.
    if (this.generation !== undefined) throw new AlreadyOpenError(`MCP server '${this.label}' is already open`);
    if (this.claimedBy !== undefined && this.claimedBy !== owner) {
      throw new AlreadyOpenError(`MCP server '${this.label}' was given to a run in progress`);
    }
    this.closeRequested = false;
    const generation = newGeneration();
    this.generation = generation;
    try {
      await this.connect(generation, owner, signal);
    } catch (error) {
      await this.shutdown(generation);
      // As a close: a tool kept from an earlier connection then fails as closed.
      if (this.generation === generation) {
        this.generation = undefined;
        this.closeRequested = true;
      }
      const scrubbed = this.scrubbed(error);
      throw scrubbed instanceof McpConnectError ? didntStart(scrubbed, this.label) : scrubbed;
    }
    return this;
  }

  /**
   * Return `error` as this server's users get it, its message, stack and causes changed in place:
   * this server's secrets scrubbed; then, when a model reads another text for it (`MODEL_TEXT`),
   * so only a host reads these, each cut to `ERROR_KEEP_CHARS` (`cutMiddle`); and a lone surrogate,
   * which the run log can't hold, as U+FFFD, also one the cut makes. The scrub reads the whole
   * text, so a cut never leaves part of a secret.
   */
  private scrubbed<T>(error: T): T {
    const hostOnly = ownModelText(error) !== null;
    return scrubError(error, (text) => (hostOnly ? this.hostText(text) : this.scrubbedText(text)));
  }

  /** @internal `text` as only a host reads it, in the log or a warning: scrubbed, then cut (`cutMiddle`). */
  hostText(text: string): string {
    return cutMiddle(this.scrubbedText(text));
  }

  /**
   * @internal `text` with this server's secrets scrubbed, as in its errors. Its lone surrogates
   * become U+FFFD first, as in the secrets' own forms: repaired later, one could complete a secret.
   */
  scrubbedText(text: string): string {
    return replaceForms(text.toWellFormed(), this.secrets);
  }

  /**
   * Load the SDK, start the server, connect and list its tools within one connect deadline, and
   * record `owner`; throw the error `open()` reports. A reconnect passes the connection it
   * replaces as `kept`, whose tools it keeps without listing them again.
   */
  private async connect(
    generation: Generation,
    owner: string,
    signal: AbortSignal | undefined,
    kept?: Generation,
  ): Promise<void> {
    const label = this.label;
    const http = this.spec.url !== undefined;
    const settings = current();
    const connectTimeout = this.spec.connectTimeout ?? settings.mcpConnectTimeoutSeconds;
    generation.callTimeout = this.spec.timeout ?? settings.mcpCallTimeoutSeconds;
    const deadline = performance.now() + connectTimeout * 1000;
    const stop = generation.stop;
    let timedOut = false;
    let started = false;
    // The transport is closed directly, since `client.close()` can't reach one the SDK hasn't
    // attached yet.
    const halt = () => {
      stop.abort();
      void generation.transport?.close();
    };
    const timer = setTimeout(
      () => {
        timedOut = true;
        halt();
      },
      Math.min(connectTimeout * 1000, MAX_TIMER_MS),
    );
    signal?.addEventListener("abort", halt, { once: true });
    // Run after every `await`: a timeout, `close()` or abort that landed while nothing could be
    // closed still wins.
    const check = () => {
      if (stop.signal.aborted || generation.closed || signal?.aborted) throw new Error("stopped while starting");
    };
    const request = () => ({
      signal: stop.signal,
      timeout: Math.min(Math.max(1, deadline - performance.now()), MAX_TIMER_MS),
    });
    try {
      check();
      const { sdk, defaultEnv } = await loadSdk(!http);
      check();
      generation.sdk = sdk;
      // As the stdio transport does on a line past the cap: the call in flight then fails as
      // closed, naming the cap, rather than waiting out its timeout.
      const overflow = (why: string) => {
        if (generation.overflow !== undefined) return;
        generation.overflow = why;
        generation.gone = true;
        void generation.transport?.close();
      };
      const transport = (generation.transport = this.createTransport(
        sdk,
        defaultEnv,
        settings.maxMcpMessageBytes,
        overflow,
      ));
      const client = new sdk.Client(
        { name: "yian", version: VERSION },
        { capabilities: {}, versionNegotiation: http ? { mode: this.mode } : undefined, listMaxPages: MAX_PAGES },
      );
      generation.client = client;
      readToolsUnchecked(client);
      client.onclose = () => {
        generation.gone = true;
      };
      started = true;
      await client.connect(transport, request());
      check();
      if (kept === undefined) {
        const listed = await listAll(
          {
            listTools: async (params, options) => ({ tools: (await client.listTools(params, options)).tools.map(listedTool) }),
            getServerCapabilities: () => client.getServerCapabilities(),
            getProtocolEra: () => client.getProtocolEra(),
          },
          {
            label,
            httpHeaders: http,
            concurrencySafe: this.spec.concurrencySafe,
            toolFilter: this.spec.tools,
            call: (tool, args, ctx) => this.callTool(tool, args, ctx),
            ...request(),
          },
        );
        check();
        generation.tools = listed.tools;
        generation.refused = listed.refused.map(({ tool, error }) => ({ tool, error: this.hostText(error) }));
        generation.outputTypes = listed.outputTypes;
      } else {
        // The run already holds these tools, and a later change to the server's list is ignored.
        generation.tools = kept.tools;
        generation.refused = kept.refused;
        generation.outputTypes = kept.outputTypes;
      }
      generation.owner = owner;
    } catch (error) {
      const transport = generation.transport;
      let tail = "";
      if (transport instanceof StdioTransport) {
        // The start failed by now: the wait for the server's last lines doesn't make it late.
        clearTimeout(timer);
        await transport.stderrSettled();
        tail = transport.stderrTail();
      }
      const late = `MCP server '${label}' didn't start within ${secondsText(connectTimeout)} s` + tail;
      if (timedOut) throw new McpConnectError(late);
      if (generation.closed) throw new McpConnectError(`MCP server '${label}' was closed while starting`);
      if (generation.overflow !== undefined) {
        throw new McpConnectError(`MCP server '${label}' didn't start: it ${generation.overflow}`);
      }
      if (signal?.aborted) throw signal.reason;
      if (!started || error instanceof McpConnectError) throw error;
      const root = http ? leaf(error, generation.sdk!) : error;
      // The SDK's timeout for a request is what was left of the deadline, so it may fire just
      // before yian's timer.
      if ((root as { code?: unknown } | null)?.code === "REQUEST_TIMEOUT") throw new McpConnectError(late);
      if (http) {
        // Only the type and status: the URL and the error text may hold a token.
        const status = (root as { status?: unknown } | null)?.status;
        const shown = typeof status === "number" ? ` (HTTP ${status})` : "";
        throw new McpConnectError(`MCP server '${label}' didn't start: ${errorName(root)}${shown}`, { cause: root });
      }
      throw new McpConnectError(`MCP server '${label}' didn't start: ${describeError(error)}` + tail, { cause: error });
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", halt);
    }
  }

  /**
   * Return the transport for this server: yian's stdio transport, or the SDK's streamable HTTP
   * transport sending every request through `safeFetch`, which follows no redirect, and reading
   * every reply through `capResponse`. Either calls `onOverflow` with what a message passed when
   * one passes `maxMessageBytes` (or, on stdio, the received-JSON bounds).
   */
  private createTransport(
    sdk: typeof Sdk,
    defaultEnv: Readonly<Record<string, string>>,
    maxMessageBytes: number,
    onOverflow: (why: string) => void,
  ): StdioTransport | Sdk.StreamableHTTPClientTransport {
    const { command, args, env, cwd, url, headers } = this.spec;
    if (command !== undefined) {
      return new StdioTransport({ command, args, env, cwd, maxMessageBytes, defaultEnv, onOverflow });
    }
    return new sdk.StreamableHTTPClientTransport(new URL(url!), {
      fetch: async (input, init) => {
        const response = await safeFetch(input, init).catch((error: unknown) => remember(error, init));
        return capResponse(response, maxMessageBytes, () => onOverflow(overflowText(maxMessageBytes)));
      },
      requestInit: { headers },
    });
  }

  /** End `generation`: its calls, its client and its transport. Never rejects; runs once. */
  private shutdown(generation: Generation): Promise<void> {
    return (generation.closing ??= (async () => {
      generation.stop.abort();
      for (const call of generation.calls) call.abort();
      generation.calls.clear();
      const transport = generation.transport;
      if (transport !== undefined && !(transport instanceof StdioTransport) && transport.sessionId !== undefined) {
        // Before the transport closes, which would abort the DELETE.
        await within(transport.terminateSession().catch(() => {}), TERMINATE_SESSION_MS);
      }
      const transportClosed = transport?.close();
      try {
        await generation.client?.close();
      } catch {
        // The transport's own close below still ends the server.
      }
      await transportClosed;
    })());
  }

  /**
   * Call the server's tool `tool.name` with the checked `args` and return its result as a yian
   * value: the structured content when the server sent it, else the content rendered as text.
   * Every error it throws has this server's secrets scrubbed.
   *
   * @throws {ToolCheckError} An argument is `Infinity`, which JSON can't carry, or, for an HTTP
   *   server, an integer beyond ±(2^53-1); nothing is sent.
   * @throws {Error} The server was never opened.
   * @throws {McpToolError} The server returned an error result, or the call failed in a way no
   *   other error here covers; `McpOutputError` for a result that breaks the tool's `outputSchema`.
   * @throws {McpRequestError} The server answered with a JSON-RPC error; `McpInvalidRequestError`
   *   for a malformed or unknown request, or an HTTP server's redirect.
   * @throws {McpTimeoutError} The call outlasted the call timeout.
   * @throws {McpTransportError} The HTTP request failed, or the server answered it with an HTTP
   *   error status.
   * @throws {McpServerClosed} The server is closed or gone, or an HTTP server forgot the session.
   * @throws {McpCallCancelled} `ctx.signal` aborted before or while the call waited.
   * @throws {McpCallInterrupted} `ctx.interrupted` aborted before the call was sent or while it
   *   waited, and `ctx.signal` didn't.
   */
  private async callTool(tool: ListedTool, args: Record<string, unknown>, ctx: ToolContext<unknown>): Promise<unknown> {
    try {
      return await this.sendCall(tool, args, ctx);
    } catch (error) {
      throw this.scrubbed(error);
    }
  }

  /**
   * The body of `callTool`, before scrubbing. A call that finds the server ended on its own, or
   * that the server refused unsent because it ended or forgot the session, reconnects it once and
   * is sent then. A call the server may have been running is never sent again.
   */
  private async sendCall(tool: ListedTool, args: Record<string, unknown>, ctx: ToolContext<unknown>): Promise<unknown> {
    const { name } = tool;
    const http = this.spec.url !== undefined;
    const refused = unsendable(args, http);
    if (refused !== null) {
      throw new ToolCheckError(`tool call '${name}' arguments at ${renderValuePath(refused.path)}: ${refused.reason}`);
    }
    const sent = http ? (numbersForBigints(args) as Record<string, unknown>) : args;
    // Whether this call waited on a reconnect, and whether the server refused it unread once: after
    // either it is sent at most once more.
    let reconnected = false;
    let unread = false;
    for (;;) {
      // The connection this call goes to; a later open or a reconnect replaces it.
      let generation = this.generation;
      if (this.closeRequested) throw this.closedError();
      if (generation?.gone) {
        if (reconnected || !this.mayReconnect(generation)) throw this.closedError(generation);
        if (ctx.signal.aborted) throw cancelledError(name);
        if (ctx.interrupted.aborted) throw interruptedError(name, ctx.attempt > 1);
        generation = await this.reconnect(generation, name, ctx.signal);
        reconnected = true;
      }
      if (generation?.owner === undefined || generation.client === undefined) throw this.notOpenError();
      if (ctx.signal.aborted) throw cancelledError(name);
      // Not sent: only an earlier attempt, which a resume sends again, may have run.
      if (ctx.interrupted.aborted) throw interruptedError(name, ctx.attempt > 1);
      const result = await this.sendOnce(generation, tool, sent, ctx, !reconnected && !unread);
      if (result !== RESEND) return result;
      // The server ended or forgot the session before it read the call: reconnect, then send it.
      unread = true;
      generation.gone = true;
    }
  }

  /**
   * Send one call on `generation` and return its result as a yian value, or, when `resend` and
   * the server refused the call unread in a way a reconnect may fix, `RESEND`.
   */
  private async sendOnce(
    generation: Generation,
    tool: ListedTool,
    sent: Record<string, unknown>,
    ctx: ToolContext<unknown>,
    resend: boolean,
  ): Promise<unknown> {
    const { name, inputSchema } = tool;
    const client = generation.client!;
    const call = new AbortController();
    // A listener removed when the call settles, not `AbortSignal.any`, which would keep a
    // long-lived run signal holding every call it ever saw.
    const onAbort = () => call.abort();
    ctx.signal.addEventListener("abort", onAbort, { once: true });
    ctx.interrupted.addEventListener("abort", onAbort, { once: true });
    generation.calls.add(call);
    // The SDK starts its timer before sending, and `maxTotalTimeout` bounds input-required rounds.
    const ms = Math.min(generation.callTimeout * 1000, MAX_TIMER_MS);
    let result: unknown;
    try {
      result = await client.callTool(
        { name, arguments: sent, _meta: { "yian/call_id": ctx.callId, "yian/attempt": ctx.attempt } },
        // No `outputSchema`, so the SDK never validates the output itself; yian checks it below.
        {
          toolDefinition: { name, inputSchema: inputSchema as Sdk.Tool["inputSchema"] },
          signal: call.signal,
          timeout: ms,
          maxTotalTimeout: ms,
        },
      );
    } catch (error) {
      if (resend && refusedUnread(generation, error) && this.mayReconnect(generation)) return RESEND;
      throw this.callError(generation, name, error, ctx);
    } finally {
      ctx.signal.removeEventListener("abort", onAbort);
      ctx.interrupted.removeEventListener("abort", onAbort);
      generation.calls.delete(call);
    }
    // `undefined`: the tool listed no `outputSchema`; `null`: one yian can't read as a type.
    this.checkOutput(name, generation.outputTypes.get(name), result as CallResult);
    return resultValue(result as CallResult);
  }

  /**
   * Return the error a failed call to `name` on `generation` throws. yian's own state comes first,
   * since the SDK reports any abort as a request timeout.
   */
  private callError(generation: Generation, name: string, error: unknown, ctx: ToolContext<unknown>): Error {
    const label = this.label;
    const sdk = generation.sdk!;
    const code = error instanceof sdk.SdkError ? error.code : undefined;
    // The tool is named only for a call the server may have been running.
    const tool = neverSent(error, sdk) ? undefined : name;
    if (generation.closed || generation.gone) return this.closedError(generation, tool);
    if (ctx.signal.aborted) return cancelledError(name);
    if (ctx.interrupted.aborted) return interruptedError(name, true);
    if (code === sdk.SdkErrorCode.RequestTimeout) {
      return new McpTimeoutError(
        `MCP server '${label}' tool '${name}' timed out after ${secondsText(generation.callTimeout)} s`,
      );
    }
    if (code === sdk.SdkErrorCode.ConnectionClosed || code === sdk.SdkErrorCode.NotConnected) {
      return this.closedError(generation, tool);
    }
    if (code === undefined && error instanceof Error && error.message === "Not connected") {
      // The SDK's own error for a request sent after the transport closed, or the transport's.
      return this.closedError(generation, tool);
    }
    const failure = httpFailure(error, sdk);
    if (failure instanceof RedirectError) {
      return new McpInvalidRequestError(
        `MCP server '${label}' redirected the request; yian doesn't follow redirects`,
        INVALID_REQUEST,
      );
    }
    if (failure instanceof sdk.SdkHttpError) {
      if (sessionLost(generation, failure)) return this.closedError(generation);
      return unanswered(new McpTransportError(`MCP server '${label}' transport error (HTTP ${failure.status})`), label);
    }
    if (failure !== undefined) {
      return unanswered(new McpTransportError(`MCP server '${label}' transport error (connection failed)`), label);
    }
    if (error instanceof sdk.ProtocolError) {
      const text = `MCP server '${label}' tool '${name}': ${error.message} (code ${error.code})`;
      return INVALID_REQUEST_CODES.has(error.code)
        ? new McpInvalidRequestError(text, error.code)
        : new McpRequestError(text, error.code);
    }
    return new McpToolError(`MCP server '${label}' tool '${name}' failed (${errorName(error)})`, { cause: error });
  }

  /**
   * Whether a call may reconnect `generation`, which is gone: it was open, and neither `close()`
   * nor a message over the cap ended it.
   */
  private mayReconnect(generation: Generation): boolean {
    return (
      !this.closeRequested && !generation.closed && generation.overflow === undefined && generation.tools !== undefined
    );
  }

  /**
   * Wait for the one reconnect of `old`, which the first call to find it gone starts, and return
   * the new connection.
   *
   * @throws {McpCallCancelled} `signal` aborted first; the reconnect carries on for other calls.
   * @throws {McpServerClosed} The reconnect failed, or `close()` ran.
   */
  private async reconnect(old: Generation, name: string, signal: AbortSignal): Promise<Generation> {
    // A call that comes once the attempt has failed gets no copy of its error, which may hold stderr.
    const late = old.reconnectError !== undefined;
    const next = await orCancelled((old.reconnecting ??= this.reopen(old)), signal, name);
    if (next === undefined) throw this.closedError(old, undefined, !late);
    return next;
  }

  /**
   * End what is left of `old`, then open a new connection for its owner with its tools and make it
   * the server's. Never rejects.
   *
   * @returns The new connection; `undefined` when it didn't open, with the error kept in
   *   `old.reconnectError`, or when `close()` ran meanwhile.
   */
  private async reopen(old: Generation): Promise<Generation | undefined> {
    // First, so nothing the old server left running holds a lock or a port the new one needs.
    await this.shutdown(old);
    if (this.generation !== old) return undefined;
    const next = newGeneration();
    old.next = next;
    try {
      await this.connect(next, old.owner!, undefined, old);
    } catch (error) {
      await this.shutdown(next);
      if (!next.closed) old.reconnectError = error instanceof Error ? error : new Error(String(error));
      return undefined;
    } finally {
      old.next = undefined;
    }
    if (this.generation !== old) {
      await this.shutdown(next);
      return undefined;
    }
    this.generation = next;
    return next;
  }

  /**
   * Mark `generation` gone, when given, and return the `McpServerClosed` a call throws. It names
   * the message cap when a message past it closed the connection. For a stdio server that ended
   * on its own it says how; for `tool`, a call the server may have been running then, it also
   * names the tool and adds the server's stderr tail. It says when reconnecting failed, and with
   * `detail` why.
   */
  private closedError(generation?: Generation, tool?: string, detail = false): McpServerClosed {
    const error = this.closedDetail(generation, tool, detail);
    error[MODEL_TEXT] = `MCP server '${this.label}' stopped (McpServerClosed)`;
    return error;
  }

  /**
   * The error of a use of the server while it isn't open: it never opened, or its host closed it,
   * perhaps in the middle of a run. A model reads that it stopped.
   */
  private notOpenError(): McpServerClosed {
    const error = new McpServerClosed(`MCP server '${this.label}' is not open`);
    error[MODEL_TEXT] = `MCP server '${this.label}' stopped (McpServerClosed)`;
    return error;
  }

  /** The body of `closedError`, which gives the error the text a model reads. */
  private closedDetail(generation?: Generation, tool?: string, detail = false): McpServerClosed {
    if (generation !== undefined) generation.gone = true;
    const current = generation ?? this.generation;
    const label = `MCP server '${this.label}'`;
    let text = `${label} is closed`;
    if (current?.overflow !== undefined) return new McpServerClosed(`${text}: it ${current.overflow}`);
    if (current === undefined || this.closeRequested || current.closed) return new McpServerClosed(text);
    const transport = current.transport;
    if (transport instanceof StdioTransport && transport.exitText() !== "") {
      text = `${label} ${transport.exitText()}`;
      // Only the calls in flight get the stderr tail, so later calls don't copy it into every error.
      if (tool !== undefined) text += ` during tool '${tool}'` + transport.stderrTail();
    }
    const failure = current.reconnectError;
    if (failure === undefined) return new McpServerClosed(text);
    if (!detail) return new McpServerClosed(`${text}; reconnecting failed`);
    // The failure is an `open()` error, which names the server first.
    const reason = failure.message.startsWith(`${label} `)
      ? `it ${failure.message.slice(label.length + 1)}`
      : describeError(failure);
    return new McpServerClosed(`${text}; reconnecting failed: ${reason}`, { cause: failure });
  }

  /**
   * Check a non-error result of the tool `name`, as the registry checks a declared output: its
   * structured content, when there is any, must be a yian value, which nests no deeper than
   * `YIAN_MAX_VALUE_NESTING` levels. A tool that listed an `outputSchema`, read open as `type`, must
   * also send structured content that fits the type; a `null` type checks only that it is a yian
   * value, and `undefined` means the tool listed none.
   *
   * @throws {McpOutputError} The structured content nests too deep or isn't a yian value, or for a
   *   tool with an `outputSchema` is missing or doesn't fit the type (the `TypeCheckError` is the
   *   `cause`).
   */
  private checkOutput(name: string, type: Type | null | undefined, result: CallResult): void {
    if (result.isError) return;
    const failed = `MCP server '${this.label}' tool '${name}' failed`;
    if (result.structuredContent == null) {
      if (type === undefined) return;
      throw new McpOutputError(`${failed} (no structured content)`);
    }
    const where = `MCP server '${this.label}' tool '${name}' structured content`;
    const limit = current().maxValueNesting;
    try {
      // First, and without recursion: a value of any depth stops at the limit, and isn't copied.
      rejectDeepNesting(result.structuredContent, where, { limit });
    } catch (error) {
      if (error instanceof TypeCheckError) {
        throw new McpOutputError(`${failed} (structured content nests deeper than ${limit} levels)`, { cause: error });
      }
      throw error;
    }
    try {
      const value = fromHost(result.structuredContent, where);
      if (type !== null && type !== undefined) buildValueAs(type, value);
    } catch (error) {
      if (error instanceof TypeCheckError) throw new McpOutputError(`${failed} (TypeCheckError)`, { cause: error });
      throw error;
    }
  }
}

/** The `McpCallCancelled` for a call to `name`. */
function cancelledError(name: string): McpCallCancelled {
  return new McpCallCancelled(`MCP call to '${name}' cancelled by a run stop`);
}

/**
 * The `McpCallInterrupted` for a call to `name`, whose text the model reads: one the server may
 * have run when `mayHaveRun` (it was sent, or an earlier attempt was), else one never sent.
 */
function interruptedError(name: string, mayHaveRun: boolean): McpCallInterrupted {
  return new McpCallInterrupted(
    mayHaveRun
      ? `MCP call to '${name}' cancelled: interrupted by the user. Its outcome is unknown; check its effect before retrying.`
      : `MCP call to '${name}' not sent: interrupted by the user.`,
  );
}

/** What `sendOnce` returns for a call to send again on a new connection. */
const RESEND = Symbol("resend");

/** Resolve as `promise` does, or reject with the `McpCallCancelled` for `name` once `signal` aborts. */
function orCancelled<T>(promise: Promise<T>, signal: AbortSignal, name: string): Promise<T> {
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(cancelledError(name));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
  });
}

/**
 * Whether the server behind `generation` refused a call with `error` without reading it: none of
 * the call was written, or an HTTP server answered that it doesn't know the session.
 */
function refusedUnread(generation: Generation, error: unknown): boolean {
  const sdk = generation.sdk!;
  return neverSent(error, sdk) || sessionLost(generation, httpFailure(error, sdk));
}

/**
 * Whether `failure` is an HTTP server's answer that it doesn't know the session of `generation`: it
 * restarted, so this client can't reach it again.
 */
function sessionLost(generation: Generation, failure: unknown): boolean {
  if (!(failure instanceof generation.sdk!.SdkHttpError)) return false;
  const transport = generation.transport;
  const session = !(transport instanceof StdioTransport) && transport?.sessionId !== undefined;
  return (
    (failure.status === 404 && session) ||
    (failure.status === 400 && failure.message.includes("Server not initialized"))
  );
}

/** Why a server's connection closed when one of its messages passed the `max` bytes cap. */
function overflowText(max: number): string {
  return `sent a message over ${max} bytes (YIAN_MAX_MCP_MESSAGE_BYTES)`;
}

/** `seconds` in `%g` form: six significant digits, `0.5`, `300`, `1e-05`. */
function secondsText(seconds: number): string {
  const [mantissa, exponentText] = seconds.toExponential(5).split("e") as [string, string];
  const exponent = Number(exponentText);
  const trim = (digits: string) => (digits.includes(".") ? digits.replace(/\.?0+$/, "") : digits);
  if (exponent < -4 || exponent >= 6) {
    return `${trim(mantissa)}e${exponent < 0 ? "-" : "+"}${String(Math.abs(exponent)).padStart(2, "0")}`;
  }
  return trim(seconds.toFixed(5 - exponent));
}

/**
 * The forms `replaceForms` scrubs from a server's errors, of its secrets of 8 or more characters:
 * the `env` values, the `headers` values (`tokenSecrets`), and the URL's (`urlSecrets`), in any
 * letter case; and each of the `args` with the secrets inside it (`argSecrets`), in their own
 * letter case only, so an arg like `production` leaves `Production` alone. Shorter ones, like
 * `DEBUG=1`, `-y` or `x-test: v`, would garble messages and are rarely secrets; the default
 * environment's values (`HOME`, `PATH`) never count. A lone surrogate in a secret counts as
 * U+FFFD, as its server gets it and as `scrubbedText` reads a text.
 */
function secretFormsOf(spec: McpServerSpec): SecretForm[] {
  const anyCase = [...Object.values(spec.env ?? {}), ...Object.values(spec.headers ?? {}).flatMap(tokenSecrets)];
  if (spec.url !== undefined && URL.canParse(spec.url)) anyCase.push(...urlSecrets(new URL(spec.url)));
  const formsOf = (secrets: readonly string[]) =>
    [...new Set(secrets.map((secret) => secret.toWellFormed()))]
      .filter((secret) => secret.length >= 8)
      .flatMap((secret) => [...secretForms(secret), ...base64Forms(secret)]);
  const exact = formsOf(spec.args.flatMap(argSecrets)).map((form) => ({ ...form, ignoreCase: false }));
  return [...formsOf(anyCase), ...exact];
}

/**
 * `value` and, when it has more than one word, the words after its first: the token after a scheme
 * word (`Bearer abcdefgh` gives `abcdefgh` too, since a server may echo the bare token), or a
 * flag's value given in the same arg (`--token abcdefgh`).
 */
function tokenSecrets(value: string): string[] {
  const token = /^\S+\s+(\S.*)$/s.exec(value)?.[1];
  return token === undefined ? [value] : [value, token];
}

/** A URL's username and password, as written and percent-decoded, and its query values. */
function urlSecrets(url: URL): string[] {
  const secrets: string[] = [];
  for (const written of [url.username, url.password]) {
    secrets.push(written);
    try {
      secrets.push(decodeURIComponent(written));
    } catch {
      // A malformed escape: the text as written is all a server could echo.
    }
  }
  return [...secrets, ...url.searchParams.values()];
}

/**
 * `arg` and the secrets a server may echo from inside it: the value after its first `=`
 * (`--token=…`, `API_KEY=…`), without one pair of quotes around it; the value glued to a short
 * flag (`-t…`); and, of each of these, the words after the first (`tokenSecrets`), also of a
 * header line's value (`Authorization: Bearer …`), and a URL's (`urlSecrets`).
 */
function argSecrets(arg: string): string[] {
  const texts = [arg];
  const value = /^[^=]*=(.+)$/s.exec(arg)?.[1];
  if (value !== undefined) texts.push(/^(["'])(.*)\1$/s.exec(value)?.[2] ?? value);
  const glued = /^-[A-Za-z](.+)$/s.exec(arg)?.[1];
  if (glued !== undefined) texts.push(glued);
  return texts.flatMap((text) => {
    const header = /^[\w-]+:\s+(\S.*)$/s.exec(text)?.[1];
    return [
      ...tokenSecrets(text),
      ...(header === undefined ? [] : tokenSecrets(header)),
      ...(URL.canParse(text) ? urlSecrets(new URL(text)) : []),
    ];
  });
}

/** An error's class name. */
function errorName(error: unknown): string {
  return error instanceof Error ? error.name : jsTypeName(error);
}

/**
 * Return the first value in `args` that JSON can't carry to the server, depth first and in order:
 * `Infinity` or `-Infinity`, and for an HTTP server an integer beyond ±(2^53-1); its path and why;
 * or `null` when there is none.
 */
function unsendable(args: unknown, http: boolean): { path: (string | number)[]; reason: string } | null {
  const stack: [unknown, (string | number)[]][] = [[args, []]];
  // A host may call `execute` directly with a cyclic record; each container is walked once.
  const seen = new Set<object>();
  while (stack.length > 0) {
    const [value, path] = stack.pop()!;
    if (value === Infinity || value === -Infinity) return { path, reason: "Infinity can't be sent to an MCP server" };
    if (http && typeof value === "bigint" && (value > MAX_SAFE || value < -MAX_SAFE)) {
      return { path, reason: "an integer beyond ±(2^53-1) can't be sent to an MCP HTTP server" };
    }
    if (typeof value === "object" && value !== null) {
      if (seen.has(value)) continue;
      seen.add(value);
    }
    // Pushed in reverse, so entries pop in order.
    if (Array.isArray(value)) {
      for (let i = value.length - 1; i >= 0; i--) stack.push([value[i], [...path, i]]);
    } else if (isRecord(value)) {
      const keys = Object.keys(value);
      for (let i = keys.length - 1; i >= 0; i--) stack.push([value[keys[i]!], [...path, keys[i]!]]);
    }
  }
  return null;
}

/**
 * Return `value` with each `bigint` as a `number`, for an HTTP server, whose SDK writes requests
 * with `JSON.stringify`; `unsendable` has refused the unsafe ones. Copies only the arrays and
 * records on the way to a `bigint`, so the caller's arguments stay as they were.
 */
function numbersForBigints(value: unknown, done = new Map<object, unknown>()): unknown {
  if (typeof value === "bigint") return Number(value);
  if (typeof value !== "object" || value === null) return value;
  // A container met again gives its result, so one held twice is converted both times. Until its
  // walk ends it maps to itself, so a cycle is left as is; `JSON.stringify` refuses it.
  if (done.has(value)) return done.get(value);
  done.set(value, value);
  let result: unknown = value;
  if (Array.isArray(value)) {
    let copy: unknown[] | undefined;
    value.forEach((item, i) => {
      const next = numbersForBigints(item, done);
      if (next !== item) (copy ??= [...value])[i] = next;
    });
    result = copy ?? value;
  } else if (isRecord(value)) {
    let copy: Record<string, unknown> | undefined;
    for (const [key, item] of Object.entries(value)) {
      const next = numbersForBigints(item, done);
      if (next !== item) (copy ??= { ...value })[key] = next;
    }
    result = copy ?? value;
  }
  done.set(value, result);
  return result;
}

Object.defineProperty(McpServer.prototype, MCP_SERVER, { value: true });

/** Return whether `value` is an `McpServer` from any copy of yian. */
export function isMcpServer(value: unknown): value is McpServer {
  return hasBrand(value, MCP_SERVER);
}

/** A tool a server lists that yian leaves out, and why. */
export interface RefusedTool {
  /**
   * Its name, each lone surrogate in it as U+FFFD; or, for one without a name, its place: `tool 3
   * of its list`. In a listing the run records, also without the server's secrets and cut
   * (`McpServer.hostText`).
   */
  readonly tool: string;
  /**
   * Why, for the host: it may hold what the server wrote in the tool's schema, the server's secrets
   * scrubbed. A model never reads it.
   */
  readonly error: string;
}

/**
 * The most bytes of a tool's description and input schema together, as JSON in UTF-8, that an agent
 * is offered: past what any model can use, and checked before the schema is read.
 */
const MAX_TOOL_BYTES = 256 * 1024;

/** Where a listing's tools come from: an MCP server, or an array of the host's tools. */
export type ListingSource = "mcp" | "host";

/**
 * One listing of a tool group, as an agent's `tools_listed` step records it: the group's key, the
 * listing's source, an MCP server's version and filter (`null` for a host group), its digest
 * (`listingDigest`) and its tools, or `null` when the run holds that listing already; with them, the
 * tools of an MCP server that no model is offered (`RunServers.list`), when there are any.
 */
export interface ToolListing {
  readonly group: string;
  readonly source: ListingSource;
  readonly version: string | null;
  readonly allow: readonly string[] | null;
  readonly deny: readonly string[] | null;
  readonly digest: string;
  readonly tools: readonly RecordedTool[] | null;
  readonly refused?: readonly RefusedTool[];
}

/** The tools a model may be offered of a group, and those of a server that none is, with why. */
export interface ListedTools {
  readonly tools: readonly RecordedTool[];
  readonly refused: readonly RefusedTool[];
}

/**
 * @internal The listings a run recorded: each listing's tools by `listingId`, with those refused
 * when there are any, and the digest of the listing an MCP server gave under each of its reuse keys
 * (`reuseId`), in record order.
 */
export interface RunListings {
  readonly tools: Readonly<Record<string, readonly RecordedTool[]>>;
  readonly refused: Readonly<Record<string, readonly RefusedTool[]>>;
  readonly reuse: Readonly<Record<string, string>>;
}

/** @internal A run's listings before it records any. */
export const NO_LISTINGS: RunListings = Object.freeze({
  tools: Object.freeze({}),
  refused: Object.freeze({}),
  reuse: Object.freeze({}),
});

/** A listing's canonical JSON as the run log writes it (`logJson`): its tools, or both when it refuses any. */
function listingText(tools: readonly RecordedTool[], refused: readonly RefusedTool[]): string {
  return logJson(jsonPart(refused.length === 0 ? tools : { tools, refused }, [], "refuse"));
}

/** The SHA-256 of a listing's canonical JSON (`listingText`): its digest. */
export function listingDigest(tools: readonly RecordedTool[], refused: readonly RefusedTool[] = []): string {
  return sha256Hex(listingText(tools, refused));
}

/**
 * A listing as the run log reads it back, frozen, with its digest (`listingDigest`), so a digest
 * taken live is the one a replay of its record takes.
 */
export function canonicalListing(tools: readonly RecordedTool[], refused: readonly RefusedTool[] = []): ListedTools & { digest: string } {
  const text = listingText(tools, refused);
  const parsed = freezeParsed(parseJson(text, "codec"));
  const digest = sha256Hex(text);
  if (refused.length > 0) return { digest, ...(parsed as unknown as ListedTools) };
  return { digest, tools: parsed as unknown as readonly RecordedTool[], refused: [] };
}

/** The SHA-256 of `text`'s UTF-8 bytes, as 64 lowercase hex digits. */
function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/** @internal The key a run keeps the listing `(group, source, digest)` under. */
export function listingId(group: string, source: ListingSource, digest: string): string {
  return JSON.stringify([group, source, digest]);
}

/** @internal The key a run reuses an MCP server's listing under: its `tools` key, version and filter. */
export function reuseId(group: string, version: string | null, filter: McpToolFilter): string {
  return JSON.stringify([group, version, filter.allow, filter.deny]);
}

/** @internal The listing `(group, source, digest)` of `listings`, or `null`. */
export function recordedListing(listings: RunListings, group: string, source: ListingSource, digest: string): ListedTools | null {
  const { tools, refused } = listings;
  const id = listingId(group, source, digest);
  if (!Object.hasOwn(tools, id)) return null;
  return { tools: tools[id]!, refused: Object.hasOwn(refused, id) ? refused[id]! : [] };
}

/** @internal `listings` with `listing`: its tools, when it gives them, and an MCP server's reuse key. */
export function withListing(listings: RunListings, listing: ToolListing): RunListings {
  const { group, source, version, digest, tools, refused } = listing;
  const id = listingId(group, source, digest);
  return {
    tools: tools === null ? listings.tools : { ...listings.tools, [id]: tools },
    refused: refused === undefined ? listings.refused : { ...listings.refused, [id]: refused },
    reuse: source === "mcp" ? { ...listings.reuse, [reuseId(group, version, listing)]: digest } : listings.reuse,
  };
}

/**
 * Return a copy of `error`, an MCP error that names its server by one of `names`, each a text
 * `MCP server '<label>'`, naming it by the `tools` key `key` instead: where its message, or the
 * text a model reads, begins with one of `names`, it begins `MCP server '<key>'`, and so does its
 * stack's first line. The class, the rest of the text and the cause are kept. Any other error, or
 * one that doesn't begin so, is returned as is. `error` itself never changes, since one server
 * under two keys shares one open and its error.
 */
function keyedError(error: unknown, names: readonly string[], key: string): unknown {
  if (!isMcpError(error)) return error;
  const after = `MCP server ${reprText(key)}`;
  const named = (text: string | null) => names.find((name) => text?.startsWith(name));
  const renamed = (text: string | null) => {
    const before = named(text);
    return before === undefined ? text : after + text!.slice(before.length);
  };
  const message = renamed(error.message)!;
  const model = renamed(ownModelText(error));
  if (message === error.message && model === ownModelText(error)) return error;
  // An error object, as `Error.isError` and `util.inspect` see one, of the error's class.
  const copy = Object.setPrototypeOf(new Error(), Object.getPrototypeOf(error)) as McpError;
  Object.defineProperties(copy, Object.getOwnPropertyDescriptors(error));
  // Set as data: Node's `stack` is an accessor that reads the error it was made for.
  const stack = error.stack;
  const before = named(error.message);
  Object.defineProperties(copy, {
    message: { value: message, writable: true, configurable: true },
    stack: {
      value: typeof stack === "string" && before !== undefined ? stack.replace(before, () => after) : stack,
      writable: true,
      configurable: true,
    },
  });
  if (model !== null) (copy as unknown as Record<symbol, unknown>)[MODEL_TEXT] = model;
  return copy;
}

/** @internal A group in a tool set (`toolGroups`) of a run's `tools`, as the run splits it off. */
export interface MemberGroup {
  readonly key: string;
  /** The key of its set. */
  readonly place: string;
  /** Its MCP server, or its array of the host's tools. */
  readonly group: McpServer | readonly FunctionTool[];
  /** Whether `key` names it in the call: no top-level entry and no earlier set's member has that key. */
  readonly holder: boolean;
  /** Whether it is a server the host opened: the run uses it as it is, and never claims, opens or closes it. */
  readonly hostOpened: boolean;
}

/** @internal Where the tools of `group` come from, as its listing says. */
export function sourceOfGroup(group: MemberGroup["group"]): ListingSource {
  return isMcpServer(group) ? "mcp" : "host";
}

/**
 * @internal The groups one segment of a run resolves at each agent's start: the MCP servers a host
 * passed unopened, which the segment opens on first use under the run's token and closes when it
 * ends (`close`), and the members of its tool sets, servers, some of which the host opened, and
 * arrays of the host's tools; and the run's listings, those its log holds and those the segment's
 * agents record.
 *
 * A key names one group in a call, its holder: a top-level entry, else the member of the first
 * set that has the key. Every method that takes a key means its holder, so a server that isn't one
 * is never opened; the run claims it all the same (`claim`), so no other run is given any of these
 * servers until the segment ends.
 *
 * A server opens once for every use that waits on it. One server under two keys opens once, and
 * each use's error names its own key. A failed open is remembered for the segment only by the
 * uses that ask (`open`'s `remember`: an agent's start and a stand-in's call); any other use, as a
 * TOOL node's attempt, starts the server again.
 */
export class RunServers {
  /** The group each key names, with its place: `null` at the top level, else its set's key. */
  readonly #holders: ReadonlyMap<string, { readonly group: MemberGroup["group"]; readonly place: string | null }>;
  /** Every server passed unopened, a key's holder or not. */
  readonly #unopened: readonly { readonly key: string; readonly place: string | null; readonly server: McpServer }[];
  readonly #members: readonly MemberGroup[];
  /** The members' servers the host opened. */
  readonly #hostOpened: ReadonlySet<McpServer>;
  readonly #token: string;
  #listings: RunListings;
  /** The opens in flight, which every use of the server waits on, each with the stop it opens under. */
  readonly #opening = new Map<McpServer, { readonly open: Promise<McpServer>; readonly stop: AbortSignal }>();
  /** The error of each server whose open failed in this segment, for the uses that remember it. */
  readonly #failed = new Map<McpServer, unknown>();
  /** The servers this segment opened, which `close` closes. */
  readonly #opened = new Set<McpServer>();
  /** Aborted by `close`, to stop the opens still in flight. */
  readonly #closing = new AbortController();

  /**
   * @param servers The unopened top-level servers by `tools` key, each its key's holder.
   * @param token The run's ownership token, which `openForRun` takes.
   * @param listings The listings the run recorded.
   * @param members The groups in the call's tool sets, in `tools` order.
   */
  constructor(
    servers: Iterable<readonly [string, McpServer]>,
    token: string,
    listings: RunListings = NO_LISTINGS,
    members: readonly MemberGroup[] = [],
  ) {
    const top = [...servers].map(([key, server]) => ({ key, place: null, server }));
    const inSets = members.flatMap(({ key, place, group, hostOpened }) => (isMcpServer(group) ? [{ key, place, server: group, hostOpened }] : []));
    const held = [...top.map(({ key, server }) => ({ key, place: null, group: server })), ...members.filter(({ holder }) => holder)];
    this.#holders = new Map(held.map(({ key, place, group }) => [key, { place, group }]));
    this.#unopened = [...top, ...inSets.filter(({ hostOpened }) => !hostOpened)];
    this.#members = members;
    this.#hostOpened = new Set(inSets.filter(({ hostOpened }) => hostOpened).map(({ server }) => server));
    this.#token = token;
    this.#listings = listings;
  }

  /**
   * Claim every unopened server for the run, until `close`.
   *
   * @returns The first server that is open or opening (`opened`) or another run holds (`given`), by
   *   its key and place, having claimed none; else `null`.
   */
  claim(): { key: string; place: string | null; why: "opened" | "given" } | null {
    for (const { key, place, server } of this.#unopened) {
      // `?.`: a server from an older copy of yian can't be claimed.
      const why = server.claimForRun?.(this.#token) ?? null;
      if (why === null) continue;
      this.#release();
      return { key, place, why };
    }
    return null;
  }

  /** Release the run's claims. */
  #release(): void {
    for (const { server } of this.#unopened) server.releaseClaim?.(this.#token);
  }

  /**
   * Where the group `key` names sits in the call's `tools`: `null` for a top-level entry, else its
   * set's key; `undefined` when `key` names none of these groups, as when a top-level tool or array
   * holds it.
   */
  place(key: string): string | null | undefined {
    return this.#holders.get(key)?.place;
  }

  /** Where the tools of the group `key` names come from; `null` when it names none of these groups. */
  source(key: string): ListingSource | null {
    const held = this.#holders.get(key);
    return held === undefined ? null : sourceOfGroup(held.group);
  }

  /** The tools of the array `key` names, as this call passes them; none when it names no array. */
  hostTools(key: string): readonly FunctionTool[] {
    const group = this.#holders.get(key)?.group;
    return group === undefined || isMcpServer(group) ? [] : group;
  }

  /** The MCP server `key` names, or `undefined`. */
  #server(key: string): McpServer | undefined {
    const group = this.#holders.get(key)?.group;
    return isMcpServer(group) ? group : undefined;
  }

  /** The keys that name one of these groups, the top-level ones first, in `tools` order. */
  get keys(): readonly string[] {
    return [...this.#holders.keys()];
  }

  /** The groups in the tool set `set`, in its order. */
  members(set: string): readonly MemberGroup[] {
    return this.#members.filter(({ place }) => place === set);
  }

  /**
   * The listing the run recorded of the server under `key` under the server's version and filter,
   * which an agent's start takes without opening it; `null` before one, and for an array, which a
   * start reads.
   */
  listing(key: string): (ListedTools & { readonly digest: string }) | null {
    if (this.#server(key) === undefined) return null;
    const { group, version, allow, deny } = this.reuseKey(key);
    const reuse = reuseId(group, version, { allow, deny });
    if (!Object.hasOwn(this.#listings.reuse, reuse)) return null;
    const digest = this.#listings.reuse[reuse]!;
    return { digest, ...this.listed(key, "mcp", digest)! };
  }

  /**
   * The key the server under `key` reuses a listing under: `key`, the server's version and its
   * filter, which an array has none of.
   */
  reuseKey(key: string): Pick<ToolListing, "group" | "version" | "allow" | "deny"> {
    const server = this.#server(key);
    // `??`: nor does a server from an older copy of yian.
    const { allow, deny } = server?.toolFilter ?? { allow: null, deny: null };
    return { group: key, version: server?.version ?? null, allow, deny };
  }

  /** Whether the filter of the server under `key` keeps the tool `name`. */
  keeps(key: string, name: string): boolean {
    return filterKeeps(this.reuseKey(key), name);
  }

  /** The listing `(group, source, digest)` the run recorded, or `null`. */
  listed(group: string, source: ListingSource, digest: string): ListedTools | null {
    return recordedListing(this.#listings, group, source, digest);
  }

  /**
   * Why yian can't use the tool `name` that the open server under `key` lists (`McpServer.refused`);
   * `null` when it can, or the server doesn't list it.
   */
  unusable(key: string, name: string): string | null {
    const server = this.#server(key);
    // `?.`: a server from an older copy of yian fails to open for such a tool.
    const refused = server?.isOpen === true ? server.refused?.find(({ tool }) => tool === name) : undefined;
    return refused?.error ?? null;
  }

  /** The source of the run's latest listing of the group `key`, passed now or not; `null` when it never listed it. */
  listedSource(key: string): ListingSource | null {
    const listed = Object.keys(this.#listings.tools).map((id) => JSON.parse(id) as [string, ListingSource, string]);
    return listed.findLast(([group]) => group === key)?.[1] ?? null;
  }

  /** Keep `listing`, which an agent of the segment recorded. */
  noteListing(listing: ToolListing): void {
    this.#listings = withListing(this.#listings, listing);
  }

  /**
   * `name`, a tool of the server under `key`, as a listing's `refused` shows it, to look it up
   * there: with the secrets the server has now.
   */
  refusedName(key: string, name: string): string {
    return this.#server(key)?.hostText(name) ?? name;
  }

  /**
   * Open the server under `key`, unless it is open, and return its tools as it listed them, as a
   * run records them: for an agent's start, which remembers a failed open (`open`'s `remember`).
   *
   * Refused alone are those yian can't use (`McpServer.refused`) and those that would fail each call
   * of an agent that has one, which a TOOL node can still call: one whose name under `key` no model
   * can call (unless no name can be, which leaves the server out whole), one past `MAX_TOOL_BYTES`,
   * and one whose schema a provider refuses (`toolSchemaFault`).
   *
   * @throws As `open`; `McpServerClosed` naming `key` when its host closed it.
   */
  async list(key: string, signal?: AbortSignal): Promise<{ tools: RecordedTool[]; refused: RefusedTool[] }> {
    const server = await this.open(key, signal, { remember: true });
    const tools: RecordedTool[] = [];
    const refused: RefusedTool[] = [];
    try {
      const refuse = (tool: string, error: string) => void refused.push({ tool: server.hostText(tool), error });
      // `??`: a server from an older copy of yian fails to open for any of these.
      for (const { tool, error } of server.refused ?? []) refuse(tool, error);
      const callable = isCallableName(visibleToolName(key, "a"));
      for (const { name, description, parametersJsonSchema: parameters } of server.tools) {
        if (callable && !isCallableName(visibleToolName(key, name))) {
          // Cut, as a server may list thousands of names of many KB, and `tool` beside it holds the name.
          refuse(name, `a model can't call it as ${reprText(cutText(visibleToolName(key, server.hostText(name)), 100))}`);
          continue;
        }
        const text = logJson(parameters);
        const bytes = Buffer.byteLength(description) + Buffer.byteLength(text);
        if (bytes > MAX_TOOL_BYTES) {
          const [size, most] = [bytes, MAX_TOOL_BYTES].map((count) => Math.ceil(count / 1024));
          refuse(name, `its description and input schema are ${size} KB, over the ${most} KB an agent offers of one tool`);
          continue;
        }
        const fault = toolSchemaFault(parameters);
        if (fault !== null) {
          // A fault shows parts of the schema, cut, so it may hold a part of a secret that no scrub knows.
          const secret = server.scrubbedText(text) !== text;
          refuse(name, secret ? "providers refuse its input schema, which holds a secret of the server's" : fault);
          continue;
        }
        tools.push({ name, description, parameters, resumable: false, background: null });
      }
    } catch (error) {
      throw this.keyed(key, error);
    }
    return { tools, refused };
  }

  /**
   * Open the server under `key` for the run, unless this segment or its host has, and return it.
   * Uses that come while it opens wait on the same open. An error names the server by `key`.
   *
   * @param signal The run's stop, which stops the open.
   * @param options.remember Reject at once with the error of an open of this server that failed in
   *   this segment, and remember a new failure; an open the run's stop or the segment's close cut
   *   is never remembered. Without it, the open neither reads nor writes that memory, so a server
   *   that failed is started again.
   * @throws {McpConnectError} The server doesn't start or doesn't list its tools, or someone else
   *   opened it.
   * @throws {McpSdkMissingError} The MCP SDK is not installed: the host's setup.
   * @throws The signal's reason once it aborts.
   */
  open(key: string, signal?: AbortSignal, options: { remember?: boolean } = {}): Promise<McpServer> {
    const server = this.#server(key);
    if (server === undefined) return Promise.reject(notHeldError(key));
    if (this.#opened.has(server) || this.#hostOpened.has(server)) return Promise.resolve(server);
    const remember = options.remember === true;
    if (remember && this.#failed.has(server)) return Promise.reject(this.keyed(key, this.#failed.get(server)));
    let opening = this.#opening.get(server);
    if (opening === undefined) {
      const stop = signal === undefined ? this.#closing.signal : AbortSignal.any([signal, this.#closing.signal]);
      opening = { open: this.#start(server, stop), stop };
      this.#opening.set(server, opening);
      void opening.open.then(
        () => this.#opening.delete(server),
        () => this.#opening.delete(server),
      );
    }
    const { open, stop } = opening;
    return open.catch((error: unknown) => {
      if (remember && !(stop.aborted && error === stop.reason)) this.#failed.set(server, error);
      throw this.keyed(key, error);
    });
  }

  /**
   * Return `error`, which a use of the server under `key` met, naming that server by `key`: an MCP
   * error that names it by its label, as written or as the scrub of its secrets left it, gives a
   * copy, never changing the error, which a server under two keys shares. Anything else is
   * returned as is.
   */
  keyed(key: string, error: unknown): unknown {
    const server = this.#server(key);
    if (server === undefined) return error;
    const name = `MCP server '${server.label}'`;
    return keyedError(error, [name, server.scrubbedText(name)], key);
  }

  /** Open `server` under the run's token, as `open` describes, until `stop` aborts. */
  async #start(server: McpServer, stop: AbortSignal): Promise<McpServer> {
    stop.throwIfAborted();
    try {
      await server.openForRun(this.#token, { signal: stop });
    } catch (error) {
      if (stop.aborted && error === stop.reason) throw error;
      if (error instanceof McpConnectError || error instanceof McpSdkMissingError) throw error;
      const why = isAlreadyOpenError(error) ? "it was opened elsewhere" : describeError(error);
      throw didntStart(new McpConnectError(`MCP server '${server.label}' didn't start: ${why}`, { cause: error }), server.label);
    }
    this.#opened.add(server);
    return server;
  }

  /**
   * Return stand-ins for the tools `specs` of the server under `key`, as a model is shown them.
   * Each call opens the server (`open`, with `signal`, remembering a failed open) and sends through
   * its listed tool of that name; when the server doesn't list it now, or its filter drops it, the
   * call sends nothing and throws `McpToolError` naming `key`. Every error names the server by
   * `key`. A stop or an interrupt of the call ends its wait on the open, which goes on for the
   * run's other uses. A failed open throws `hostFault(error)`, which may make a host's setup error
   * (`McpSdkMissingError`) one the run rejects with. Without a server under `key`, or with one at
   * another place than `place`, where an agent was offered these tools, a call fails and opens
   * nothing: the agent's loop refuses one before it gets here.
   *
   * @throws {TypeError|RangeError} As `FunctionTool` refuses a spec.
   */
  tools(
    key: string,
    specs: readonly RecordedTool[],
    options: { place?: string | null; signal?: AbortSignal; hostFault?: (error: unknown) => unknown } = {},
  ): FunctionTool[] {
    const { place = this.place(key), signal, hostFault = (error: unknown) => error } = options;
    const holder = this.place(key) === place ? this.#server(key) : undefined;
    const held = holder !== undefined;
    // `??`: a server from an older copy of yian has no `concurrencySafe`.
    const safe = holder?.concurrencySafe ?? false;
    return specs.map(({ name, description, parameters }) => {
      const marked = safe === true || (safe !== false && safe.includes(name));
      return new FunctionTool({
        name,
        description,
        parametersJsonSchema: parameters,
        isConcurrencySafe: marked ? () => true : null,
        execute: async (args, ctx) => {
          if (!held) throw notHeldError(key);
          let server: McpServer;
          try {
            server = await untilCut(this.open(key, signal, { remember: true }), ctx, name);
          } catch (error) {
            throw hostFault(error);
          }
          try {
            // The live server's tools, which its filter narrowed: a tool it drops is never sent. A
            // server its host closed has none.
            const listed = server.tools.find((tool) => tool.name === name);
            if (listed === undefined) {
              throw new McpToolError(notOfferedText("mcp", key, name));
            }
            return await listed.execute(args, ctx);
          } catch (error) {
            throw this.keyed(key, error);
          }
        },
      });
    });
  }

  /** Stop the opens in flight, close the servers this segment opened, and release the run's claims. Never rejects. */
  async close(): Promise<void> {
    this.#closing.abort(new Error("the run's MCP servers closed"));
    await Promise.all([...this.#opening.values()].map(({ open }) => open.catch(() => null)));
    await Promise.all([...this.#opened].map((server) => server.close()));
    this.#opened.clear();
    this.#release();
  }
}

/** The error of a use of the server under `key` in a call that passes none there. */
function notHeldError(key: string): RangeError {
  return new YianRangeError(`no MCP server ${reprText(key)} opens on first use`);
}

/** How a text a model reads names the group `key`: by its key, never a server's label; `null` for one never listed. */
export function groupText(source: ListingSource | null, key: string): string {
  return `${source === "mcp" ? "MCP server" : "tool group"} ${reprText(key)}`;
}

/** The text of a refused call of the tool `name`, which the group `key` doesn't offer now. */
export function notOfferedText(source: ListingSource | null, key: string, name: string): string {
  return `${groupText(source, key)} doesn't offer the tool ${reprText(name)} now`;
}

/**
 * Wait for `opening`, the open a call to `name` needs, until the call's stop or interrupt: then
 * throw the call's `McpCallCancelled` or `McpCallInterrupted`, never sent, and leave the open to
 * its other waiters.
 */
function untilCut<T>(opening: Promise<T>, ctx: ToolContext<unknown>, name: string): Promise<T> {
  return new Promise((resolve, reject) => {
    const done = () => {
      ctx.signal.removeEventListener("abort", cut);
      ctx.interrupted.removeEventListener("abort", cut);
    };
    function cut(): void {
      done();
      reject(ctx.signal.aborted ? cancelledError(name) : interruptedError(name, ctx.attempt > 1));
    }
    if (ctx.signal.aborted || ctx.interrupted.aborted) return cut();
    ctx.signal.addEventListener("abort", cut, { once: true });
    ctx.interrupted.addEventListener("abort", cut, { once: true });
    opening.then(
      (value) => {
        done();
        resolve(value);
      },
      (error: unknown) => {
        done();
        reject(error);
      },
    );
  });
}

/**
 * Import the MCP SDK client module, and for a stdio server its default environment.
 *
 * @throws {McpSdkMissingError} The SDK is not installed.
 */
async function loadSdk(stdio: boolean): Promise<{ sdk: typeof Sdk; defaultEnv: Record<string, string> }> {
  try {
    const sdk = await import("@modelcontextprotocol/client");
    const defaultEnv = stdio ? (await import("@modelcontextprotocol/client/stdio")).getDefaultEnvironment() : {};
    return { sdk, defaultEnv };
  } catch (cause) {
    throw new McpSdkMissingError("MCP servers need the MCP SDK; install @modelcontextprotocol/client 2.3.1", { cause });
  }
}

/**
 * @internal Check that the MCP SDK is installed, for a host that goes on without its servers when it
 * isn't, rather than have each run that uses one reject.
 *
 * @throws {McpSdkMissingError} The SDK is not installed.
 */
export async function checkMcpSdk(): Promise<void> {
  await loadSdk(true);
}

/**
 * Return the error an HTTP connect failed with: under the `EraNegotiationFailed` wrappers that
 * the `auto` probe puts around it, so both modes report the same error.
 */
function leaf(error: unknown, sdk: typeof Sdk): unknown {
  let current = error;
  while (
    current instanceof sdk.SdkError &&
    current.code === sdk.SdkErrorCode.EraNegotiationFailed &&
    current.cause !== undefined
  ) {
    current = current.cause;
  }
  return current;
}

/**
 * Return `error` when it is what failed an HTTP call: a refused redirect, a failed request or an
 * HTTP error status; else `undefined`.
 */
function httpFailure(error: unknown, sdk: typeof Sdk): unknown {
  // The client rejects a call with the transport's error as is; only the connect probe wraps one.
  if (error instanceof RedirectError || error instanceof sdk.SdkHttpError) return error;
  if (typeof error === "object" && error !== null && transportFailures.has(error)) return error;
  return undefined;
}

/**
 * Whether `error` failed a call before any of it was written: the SDK found no transport, or the
 * stdio transport had already ended.
 */
function neverSent(error: unknown, sdk: typeof Sdk): boolean {
  if (error instanceof sdk.SdkError) return error.code === sdk.SdkErrorCode.NotConnected;
  return error instanceof Error && error.message === "Not connected" && !partlyWritten.has(error);
}

/** `<Name>: <message>` for an error. */
function describeError(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : `${jsTypeName(error)}: ${String(error)}`;
}

/** What yian uses of the SDK's codec for a protocol version, which the SDK's types don't export. */
interface ResultCodec {
  decodeResult(method: string, raw: unknown): { readonly kind: string; readonly result?: unknown };
  validateResult(method: string, raw: unknown): { readonly ok: boolean; readonly value?: unknown };
}

/** Whether `value` is text, and not empty. */
const isFilled = (value: unknown): value is string => typeof value === "string" && value !== "";

/** The key of a nameless tool's place in its server's list, counted from 1 over all pages. */
const PLACE = Symbol("place");

/** The key of a named tool as its server lists it, in what the SDK is given of it (`readToolsUnchecked`). */
const LISTED = Symbol("listed");

/**
 * Have `client` check each page a server's `tools/list` answers without its tools, which `listAll`
 * checks one by one: the SDK refuses the whole listing for one malformed tool. All else of the page
 * is still checked, and the paging and its cap stay the SDK's. Of each tool the SDK gets only its
 * name, and the tool as the server lists it under `LISTED` (`listedTool` reads it back); one that is
 * no object, or has no text for a name, comes as its `PLACE` alone. So the SDK's own check of a
 * tool's `x-mcp-header` declarations, which writes the server's text to stderr and recurses through
 * the schema, sees none: `listAll` checks them (`headerFault`).
 *
 * `client.request` with a schema of yian's own wouldn't do: for protocol 2026-07-28, the SDK checks
 * the page before it reads that schema. So this wraps the codec the SDK picks for the method, which
 * is private to it. In an SDK without one, the listing is checked as that SDK does.
 */
function readToolsUnchecked(client: Sdk.Client): void {
  const inner = client as unknown as { _resolveOutboundCodec?: (method: string) => ResultCodec };
  const resolve = inner._resolveOutboundCodec?.bind(client);
  if (resolve === undefined) return;
  const isPage = (value: unknown): value is { readonly tools: readonly unknown[] } =>
    isRecord(value) && Array.isArray(value["tools"]);
  let place = 0;
  inner._resolveOutboundCodec = (method) => {
    const codec = resolve(method);
    if (method !== "tools/list") return codec;
    return {
      ...codec,
      decodeResult: (_, raw) => {
        if (!isPage(raw)) return codec.decodeResult(method, raw);
        const decoded = codec.decodeResult(method, { ...raw, tools: [] });
        if (decoded.kind !== "complete") return decoded;
        const tools = raw.tools.map((tool) => {
          place += 1;
          return isRecord(tool) && isFilled(tool["name"]) ? { name: tool["name"], [LISTED]: tool } : { [PLACE]: place };
        });
        return { ...decoded, result: { ...(decoded.result as object), tools } };
      },
      validateResult: (_, value) => {
        if (!isPage(value)) return codec.validateResult(method, value);
        const checked = codec.validateResult(method, { ...value, tools: [] });
        return checked.ok ? { ...checked, value: { ...(checked.value as object), tools: value.tools } } : checked;
      },
    };
  };
}

/** A tool as a server lists it, its fields but `name` unchecked; or a nameless one's `PLACE` alone. */
type Listed = { readonly name: string; readonly [key: string]: unknown; readonly [PLACE]?: undefined } | { readonly [PLACE]: number };

/** Return the tool the SDK gave as `entry`, as its server lists it (`readToolsUnchecked`). */
function listedTool(entry: unknown): unknown {
  return (isRecord(entry) ? (entry as { [LISTED]?: unknown })[LISTED] : undefined) ?? entry;
}

/**
 * The most nameless tools of a listing that are each `refused`; one entry stands for the others, as
 * a server may list millions.
 */
const NAMELESS_REFUSED = 100;

/** Why a nameless tool is refused, and the entry that stands for those past `NAMELESS_REFUSED`. */
const NAMELESS_ERROR = "its name is missing or isn't text";
const NAMELESS_MORE = /^(\d+) more of its list$/;

/**
 * Return how many tools `refused` names: one for each entry, but the one that stands for the nameless tools past
 * the first hundred counts them all.
 */
export function refusedCount(refused: readonly RefusedTool[]): number {
  let count = 0;
  for (const { tool, error } of refused) count += error === NAMELESS_ERROR ? Number(NAMELESS_MORE.exec(tool)?.[1] ?? 1) : 1;
  return count;
}

/** What `listAll` reads from a connected MCP client. */
export interface ToolLister {
  /** List every page of the server's tools, each as the server lists it, or a nameless one's `PLACE` alone. */
  listTools(
    params: undefined,
    options: { signal?: AbortSignal; timeout?: number },
  ): Promise<{ readonly tools: readonly unknown[] }>;
  /** The capabilities the server declared, or `undefined`. */
  getServerCapabilities(): { readonly tools?: unknown } | undefined;
  /** Which of the protocol the server speaks: `legacy` before its version 2026-07-28, else `modern`. */
  getProtocolEra?(): "legacy" | "modern" | undefined;
}

/** A listed tool as a call needs it: its name and its input schema. */
export interface ListedTool {
  readonly name: string;
  readonly inputSchema: JsonObject;
}

/** The options of `listAll`. */
export interface ListOptions {
  /** The server's label, for errors. */
  label: string;
  /** The server's `concurrencySafe` option. */
  concurrencySafe: boolean | readonly string[];
  /** The server's checked `tools` option: the tools it drops before any check. */
  toolFilter: McpToolFilter;
  /** Runs one call of the listed `tool`; each tool's `execute` delegates to it. */
  call: (tool: ListedTool, args: Record<string, unknown>, ctx: ToolContext<unknown>) => Promise<unknown>;
  /** Aborts the listing. */
  signal?: AbortSignal;
  /** The listing's timeout in milliseconds. */
  timeout?: number;
  /**
   * Whether the server's calls carry HTTP headers, as an HTTP server's do. Then a server of the protocol
   * from version 2026-07-28 on has a call send what an `x-mcp-header` declares as a header, and a tool
   * whose declarations can't be sent is refused (`headerFault`).
   */
  httpHeaders?: boolean;
}

/**
 * List the server's tools and wrap each in a `FunctionTool`, but those `toolFilter` drops, which
 * are dropped before any check, and those yian can't use, each `refused` alone. A server that
 * declares no `tools` capability lists none, and gets no `tools/list` request.
 *
 * @returns The tools kept, frozen and in listing order; the type of each one's listed
 *   `outputSchema` read open (`null` when too deep or unsupported), by tool name; and the tools
 *   `refused`, once each, with why: one the server lists twice, of which neither is kept; one with a
 *   lone surrogate in its name, which a call must give as the server does; one with an input schema
 *   whose type is not `"object"`; one `FunctionTool` refuses; one whose `x-mcp-header` a call can't
 *   send, with `httpHeaders` and the protocol from 2026-07-28 on (`headerFault`); and, last, those
 *   without a name, by their places. A `title` or `description` that isn't text, or a malformed `outputSchema`
 *   (`isOutputSchema`), is ignored.
 * @throws {McpConnectError} The server lists more than 100 pages; or `concurrencySafe` names a tool
 *   the server doesn't list, kept or not.
 */
export async function listAll(
  lister: ToolLister,
  options: ListOptions,
): Promise<{ tools: readonly FunctionTool[]; refused: readonly RefusedTool[]; outputTypes: Map<string, Type | null> }> {
  const { label, concurrencySafe, toolFilter, call, signal, timeout, httpHeaders = false } = options;
  const tools: FunctionTool[] = [];
  const refused: RefusedTool[] = [];
  const outputTypes = new Map<string, Type | null>();
  /** How often the server lists each name. */
  const times = new Map<string, number>();
  // As OpenCode does: the SDK would answer for such a server itself, with a `console.debug` line.
  if (lister.getServerCapabilities()?.tools) {
    let listed: readonly Listed[];
    try {
      ({ tools: listed } = (await lister.listTools(undefined, { signal, timeout })) as { tools: typeof listed });
    } catch (error) {
      if ((error as { code?: unknown } | null)?.code === "LIST_PAGINATION_EXCEEDED") {
        throw new McpConnectError(`MCP server '${label}' lists more than ${MAX_PAGES} pages of tools`);
      }
      throw error;
    }
    // Every listed name counts for `concurrencySafe`, so a host may drop a tool it marks.
    for (const each of listed) if (each[PLACE] === undefined) times.set(each.name, (times.get(each.name) ?? 0) + 1);
    const repeated = new Set<string>();
    const nameless: number[] = [];
    const anyRoot = lister.getProtocolEra?.() !== "legacy";
    const headers = httpHeaders && anyRoot;
    for (const each of listed) {
      if (each[PLACE] !== undefined) {
        nameless.push(each[PLACE]);
        continue;
      }
      const { name, title, description, inputSchema, outputSchema } = each;
      // Dropped before yian's checks, so a host can drop a tool yian refuses.
      if (!filterKeeps(toolFilter, name) || repeated.has(name)) continue;
      const refuse = (error: string) => refused.push({ tool: name.toWellFormed(), error });
      if (times.get(name)! > 1) {
        repeated.add(name);
        refuse("the server lists it twice");
        continue;
      }
      if (!name.isWellFormed()) {
        refuse("its name has half a character (a lone surrogate)");
        continue;
      }
      if (!isRecord(inputSchema) || inputSchema.type !== "object") {
        refuse("its input schema's type is not 'object'");
        continue;
      }
      const marked = concurrencySafe === true || (concurrencySafe !== false && concurrencySafe.includes(name));
      const tool: ListedTool = { name, inputSchema: inputSchema as JsonObject };
      let made: FunctionTool;
      try {
        made = new FunctionTool({
          name,
          // Only a model reads it, so half an emoji, which the run log can't hold, is repaired.
          description: ([description, title].find(isFilled) ?? name).toWellFormed(),
          parametersJsonSchema: inputSchema as JsonObject,
          isConcurrencySafe: marked ? () => true : null,
          execute: (args, ctx) => call(tool, args, ctx),
        });
      } catch (error) {
        refuse(`yian can't use it: ${(error as Error).message}`);
        continue;
      }
      // Its copy, which nests no deeper than `MAX_VALUE_NESTING`.
      const fault = headers ? headerFault(made.parametersJsonSchema) : null;
      if (fault !== null) {
        refuse(fault);
        continue;
      }
      tools.push(made);
      if (isOutputSchema(outputSchema, anyRoot)) outputTypes.set(name, inputTypeFromJsonSchema(outputSchema));
    }
    // An `allow` list keeps only the tools it names.
    if (toolFilter.allow === null) {
      const error = NAMELESS_ERROR;
      for (const place of nameless.slice(0, NAMELESS_REFUSED)) refused.push({ tool: `tool ${place} of its list`, error });
      const others = nameless.length - NAMELESS_REFUSED;
      if (others > 0) refused.push({ tool: `${others} more of its list`, error });
    }
  }
  if (typeof concurrencySafe !== "boolean") {
    const unknown = concurrencySafe.filter((name) => !times.has(name));
    if (unknown.length > 0) {
      throw new McpConnectError(
        `MCP server '${label}' marks tools it doesn't list as concurrency-safe: ${writeAsText(unknown)}`,
      );
    }
  }
  return { tools: Object.freeze(tools), refused: Object.freeze(refused), outputTypes };
}

/** The keywords whose schemas an `x-mcp-header` may not be under, as the SDK reads a tool's schema. */
const OFF_CHAIN_KEYWORDS = [
  "items",
  "prefixItems",
  "contains",
  "additionalProperties",
  "unevaluatedProperties",
  "unevaluatedItems",
  "propertyNames",
  "patternProperties",
  "dependentSchemas",
  "oneOf",
  "anyOf",
  "allOf",
  "not",
  "if",
  "then",
  "else",
  "$defs",
  "definitions",
];

/** Those of `OFF_CHAIN_KEYWORDS` whose value is an object of schemas, not a schema. */
const SCHEMAS_BY_NAME = new Set(["patternProperties", "dependentSchemas", "$defs", "definitions"]);

/** An HTTP header's name (RFC 9110's `token`). */
const HEADER_NAME = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;

/** The types of a property an `x-mcp-header` may declare a header for. */
const HEADER_TYPES = new Set(["string", "integer", "number", "boolean"]);

/**
 * @internal Return why a call can't send what a tool's input `schema` declares as headers with
 * `x-mcp-header`, as the MCP SDK rules for protocol 2026-07-28; `null` when it can. Each declaration
 * must be on a property reached from the root through `properties` alone, name an HTTP header, be on a
 * string, integer, number or boolean property, and differ from the others in any letter case. Says
 * nothing of the schema itself, which is the server's.
 *
 * Reads each part of `schema` once, in the SDK's order, with a stack of its own, so a schema of any
 * depth costs its size.
 */
export function headerFault(schema: unknown): string | null {
  const said = "its input schema has";
  const declared = new Set<string>();
  // Each part still to read: whether a chain of `properties` from the root reaches it, and whether it is the root.
  const stack: [part: unknown, reached: boolean, root: boolean][] = [[schema, true, true]];
  while (stack.length > 0) {
    const [part, reached, root] = stack.pop()!;
    if (typeof part !== "object" || part === null) continue;
    const fields = part as Record<string, unknown>;
    if (Object.hasOwn(fields, "x-mcp-header")) {
      if (!reached || root) return `${said} an x-mcp-header that isn't on a property reached through 'properties' alone`;
      const header = fields["x-mcp-header"];
      if (typeof header !== "string" || !HEADER_NAME.test(header)) return `${said} an x-mcp-header that isn't an HTTP header name`;
      if (typeof fields["type"] !== "string" || !HEADER_TYPES.has(fields["type"])) {
        return `${said} an x-mcp-header on a property that isn't a string, integer, number or boolean`;
      }
      const folded = header.toLowerCase();
      if (declared.has(folded)) return `${said} the same x-mcp-header twice, in any letter case`;
      declared.add(folded);
    }
    // Pushed last to first, so they are read in order: the properties, then each keyword's schemas.
    const next: [unknown, boolean, boolean][] = [];
    const properties = fields["properties"];
    if (typeof properties === "object" && properties !== null) {
      for (const child of Object.values(properties)) next.push([child, reached, false]);
    }
    for (const keyword of OFF_CHAIN_KEYWORDS) {
      const value = fields[keyword];
      if (value === undefined) continue;
      const schemas = Array.isArray(value)
        ? value
        : typeof value === "object" && value !== null && SCHEMAS_BY_NAME.has(keyword)
          ? Object.values(value)
          : [value];
      for (const child of schemas) next.push([child, false, false]);
    }
    for (let at = next.length - 1; at >= 0; at--) stack.push(next[at]!);
  }
  return null;
}

/**
 * Whether the `outputSchema` a server lists for a tool is well-formed, as the SDK reads one, so a
 * result can be held to it. Its root is an object's, but for a server of the protocol from version
 * 2026-07-28 on (`anyRoot`).
 */
function isOutputSchema(schema: unknown, anyRoot: boolean): schema is JsonObject {
  if (!isRecord(schema) || !(anyRoot || schema["type"] === "object")) return false;
  const { $schema = "", properties = {}, required = [] } = schema;
  const isText = (value: unknown) => typeof value === "string";
  return isText($schema) && isRecord(properties) && Array.isArray(required) && required.every(isText);
}

/** What `resultValue` reads from a `tools/call` result. */
export interface CallResult {
  readonly content?: readonly unknown[];
  readonly structuredContent?: unknown;
  readonly isError?: boolean;
}

/**
 * Return a tool call's result as a yian value: the structured content when the server sent it,
 * else the content rendered as one string (see `renderContent`).
 *
 * @throws {McpToolError} The result is an error result; its message is the rendered content.
 */
export function resultValue(result: CallResult): unknown {
  if (result.isError) throw new McpToolError(renderContent(result.content ?? []));
  if (result.structuredContent != null) return result.structuredContent;
  return renderContent(result.content ?? []);
}

/**
 * Render MCP content blocks as text, joined by blank lines.
 *
 * Text blocks and embedded text resources give their text. Images, audio, embedded blob resources
 * and resource links give a one-line marker with the mime type, when known, and the decoded size;
 * their bytes are dropped. What the server wrote in a marker is quoted, so it stays on its line.
 * Empty content renders as `""`. A lone surrogate, as a server that cuts text inside an emoji sends,
 * becomes U+FFFD.
 */
function renderContent(content: readonly unknown[]): string {
  const parts: string[] = [];
  const quoted = (value: unknown) => quoteAsJson(String(value).toWellFormed());
  const head = (uri: unknown, mimeType: unknown) => [uri, mimeType].filter(Boolean).map(quoted).join(" ");
  for (const item of content) {
    const block = (isRecord(item) ? item : {}) as Record<string, unknown>;
    const kind = block.type;
    if (kind === "text") {
      parts.push(String(block.text));
    } else if (kind === "image" || kind === "audio") {
      parts.push(`[${kind} ${quoted(block.mimeType)}, ${size(String(block.data))}]`);
    } else if (kind === "resource") {
      const resource = (isRecord(block.resource) ? block.resource : {}) as Record<string, unknown>;
      if (typeof resource.text === "string") parts.push(resource.text);
      else parts.push(`[resource ${head(resource.uri, resource.mimeType)}, ${size(String(resource.blob))}]`);
    } else if (kind === "resource_link") {
      parts.push(`[resource ${head(block.uri, block.mimeType)}]`);
    } else {
      parts.push(`[${oneLineName(String(kind))}]`);
    }
  }
  // The rendering is already a lossy view for the model, so half an emoji is repaired, not refused.
  return parts.join("\n\n").toWellFormed();
}

/** The base64 alphabet. */
const BASE64_CHAR = /[A-Za-z0-9+/]/;

/** Return the size of base64 `data` once decoded: `<n> B`, `<x.y> KB` or `<x.y> MB`. */
function size(data: string): string {
  // Estimated from the encoded length when the server sent malformed base64.
  const bytes = decodedSize(data) ?? Math.floor((data.length * 3) / 4);
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${oneDecimal(bytes, 1024)} KB`;
  return `${oneDecimal(bytes, 1024 * 1024)} MB`;
}

/**
 * Return how many bytes base64-decoding `data` gives, or `null` where decoding fails:
 * characters outside the alphabet are skipped, decoding stops where padding completes a group of
 * four, and a final partial group without padding is an error.
 */
function decodedSize(data: string): number | null {
  let group = 0;
  let pads = 0;
  let bytes = 0;
  for (const char of data) {
    if (char === "=") {
      if (group >= 2 && group + ++pads >= 4) return bytes;
      continue;
    }
    if (!BASE64_CHAR.test(char)) continue;
    pads = 0;
    if (group > 0) bytes += 1;
    group = (group + 1) % 4;
  }
  return group === 0 ? bytes : null;
}

/** `bytes / unit` with one decimal, rounded half to even. */
function oneDecimal(bytes: number, unit: number): string {
  // Exact: `bytes * 10` is a safe integer and `unit` a power of two.
  const scaled = (bytes * 10) / unit;
  let tenths = Math.floor(scaled);
  const rest = scaled - tenths;
  if (rest > 0.5 || (rest === 0.5 && tenths % 2 === 1)) tenths += 1;
  return `${Math.floor(tenths / 10)}.${tenths % 10}`;
}

/**
 * Return a spawn's failure as an `Error` of its message and `code` only: Node and Bun also give it
 * the command's args (`spawnargs`), which may hold secrets, and `util.inspect` shows them.
 */
function spawnFailure(error: unknown): unknown {
  if (!(error instanceof Error)) return error;
  const failure = new Error(error.message);
  const code = (error as NodeJS.ErrnoException).code;
  if (code !== undefined) (failure as NodeJS.ErrnoException).code = code;
  return failure;
}

/**
 * How much of a stdio server's stderr yian keeps, and how many of its last lines a start error, or
 * the error of a call in flight when the server ends, shows.
 */
const STDERR_KEEP_CHARS = 16 * 1024;
const STDERR_LINES = 20;

/** How much of a server's error that only a host reads yian keeps: a server's own text may be megabytes. */
const ERROR_KEEP_CHARS = STDERR_KEEP_CHARS;

/**
 * Return `text`, or when it is longer than `ERROR_KEEP_CHARS` its two halves of that, with how much
 * is cut between them: an error begins with the server and why, and ends with its last stderr lines.
 * Half an emoji at a cut reads U+FFFD, since the run log can't hold one.
 */
function cutMiddle(text: string): string {
  const cut = text.length - ERROR_KEEP_CHARS;
  if (cut <= 0) return text;
  const half = ERROR_KEEP_CHARS / 2;
  return `${text.slice(0, half)}… (${cut} more characters) …${text.slice(-half)}`.toWellFormed();
}

/**
 * The script of a stdio server's watcher, run by `sh` with only `PATH` set, in its own process
 * group; `$1` is the server's process group. It reads the lifeline, fd 3, whose other end only the
 * host holds. A `close` line means the host ended the group, or the server exited by itself: it
 * exits. The lifeline's end means the host died, even by SIGKILL: it runs close's sequence, giving
 * the server 2 s to exit, as its stdin ended too, then sending the group SIGTERM and, 2 s later,
 * SIGKILL. It polls the group each second, stops once it's gone, and checks it just before each
 * signal, as its id may be reused. It ignores the signals a terminal sends. One line, so `ps` shows
 * it whole.
 */
const WATCH_SCRIPT = [
  "g=$1",
  'grace() { i=0; while [ "$i" -lt 2 ] && kill -0 -"$g" 2>/dev/null; do command -p sleep 1; i=$((i + 1)); done; }',
  "trap '' HUP INT QUIT USR1 USR2 ALRM",
  'while IFS= read -r line <&3; do if [ "$line" = close ]; then exit 0; fi; done',
  "grace",
  'kill -0 -"$g" 2>/dev/null || exit 0',
  'kill -TERM -"$g" 2>/dev/null',
  "grace",
  'kill -0 -"$g" 2>/dev/null || exit 0',
  'kill -KILL -"$g" 2>/dev/null',
].join("; ");

/** How long yian waits for a stdio server that ended to have its exit and the last of its stderr read. */
const SETTLE_MS = 500;

/** Whether this process warned that a stdio server runs without its watcher. */
let watchWarned = false;

/** Warn, once per process, that a stdio server runs without its watcher, and `why`. */
function watchLost(why: string): void {
  if (!watchWarned) processWarn(`a stdio MCP server may outlive this process if it crashes: ${why}`);
  watchWarned = true;
}

/** Forget that this process warned of a server without its watcher, so it warns again; for tests. */
export function forgetWatchWarning(): void {
  watchWarned = false;
}

/** The options of `StdioTransport`. */
export interface StdioTransportOptions {
  /** The executable to start. */
  command: string;
  /** Its arguments. */
  args: readonly string[];
  /** Variables merged over `defaultEnv`. */
  env?: Readonly<Record<string, string>>;
  /** The working directory; the host's when absent. */
  cwd?: string;
  /** The longest line read from the server, in bytes. */
  maxMessageBytes: number;
  /**
   * Called with what a line passed, before the transport closes: `maxMessageBytes`
   * (`overflowText`), or the received-JSON bounds.
   */
  onOverflow?: (why: string) => void;
  /** The MCP SDK's `getDefaultEnvironment()`, the base of the server's environment. */
  defaultEnv: Readonly<Record<string, string>>;
  /** The shell that runs the server's watcher (`WATCH_SCRIPT`); `/bin/sh` when absent. */
  watchShell?: string;
}

/**
 * The stdio transport yian gives the MCP SDK client: it starts the server in its own process
 * group, writes and reads newline-delimited JSON-RPC with exact big ints, keeps the tail of the
 * server's stderr, and on close ends the whole group, so a wrapper (`npx`, `uvx`) leaves no
 * grandchildren behind. Off Windows a watcher it starts beside the server ends the group should
 * this process die, even by SIGKILL (`WATCH_SCRIPT`). It has the SDK `Transport` shape without
 * naming the SDK's types.
 */
export class StdioTransport {
  /** Called once when the server is gone: it exited, its stdout ended, or `close()` ran. */
  onclose?: () => void;
  /** Called with a write, read or decode error, or one thrown by `onmessage` or `onclose`. */
  onerror?: (error: Error) => void;
  /** Called with each JSON-RPC message the server sends. */
  onmessage?: (message: unknown) => void;
  private readonly options: StdioTransportOptions;
  private child: ChildProcess | undefined;
  /** stdout bytes after the last newline, and their total length. */
  private pending: Buffer[] = [];
  private pendingBytes = 0;
  private stderrText = "";
  /** Whether keeping only the last of stderr cut its first line, which the tail then leaves out. */
  private stderrCut = false;
  private stdoutEnded = false;
  private stderrEnded = false;
  /** Whether a write to the server's stdin failed, which may come before its exit is seen. */
  private writeFailed = false;
  private exited = false;
  /** The server's exit code, or the signal that killed it, once it exited before `close()`. */
  private exitCode: number | null = null;
  private exitSignal: NodeJS.Signals | null = null;
  private closed = false;
  private ended = false;
  /** Whether the server ended before `close()` ran: it exited or closed its stdout by itself. */
  private endedAlone = false;
  /** Fires `onclose` when the server ended but a pipe or the exit is still missing. */
  private endTimer: ReturnType<typeof setTimeout> | undefined;
  private closeFired = false;
  private closing: Promise<void> | undefined;
  /** Settles on stdin's next `drain` or `close`; every send waiting on a full pipe shares it. */
  private drained: Promise<void> | undefined;
  /** This process's end of the watcher's lifeline, while the watcher watches. */
  private lifeline: Socket | undefined;
  /** Whether the watcher was told to exit or is gone; no watcher starts after. */
  private unwatched = false;
  private readonly settled: Promise<void>;
  private settle!: () => void;

  /** Keep `options`; nothing starts until `start()`. */
  constructor(options: StdioTransportOptions) {
    this.options = options;
    this.settled = new Promise((resolve) => (this.settle = resolve));
  }

  /** The server's process id, or `null` before it started. */
  get pid(): number | null {
    return this.child?.pid ?? null;
  }

  /**
   * How the server ended by itself: `exited (code N)`, `was killed by SIGNAL` or `closed its
   * stdout`; `""` while it runs, or when `close()` ended it.
   */
  exitText(): string {
    if (!this.endedAlone) return "";
    if (this.exitSignal !== null) return `was killed by ${this.exitSignal}`;
    if (this.exitCode !== null) return `exited (code ${this.exitCode})`;
    return "closed its stdout";
  }

  /**
   * The last lines the server wrote to stderr, as an error message suffix, or `""`. A line the keep
   * cut is left out, so the end of a secret the scrub can no longer match never shows.
   */
  stderrTail(): string {
    const lines = this.stderrText.split(/\r\n|\r|\n/);
    if (this.stderrCut) lines.shift();
    if (lines[lines.length - 1] === "") lines.pop();
    if (lines.length === 0) return "";
    return "\nserver stderr:\n" + lines.slice(-STDERR_LINES).join("\n");
  }

  /**
   * Wait for `stderrTail()` to hold the last lines of a server that is gone, as its exit, its closed stdout or
   * a failed write shows: `SETTLE_MS` at most, as when it only closed its stdin. One that runs isn't waited for.
   */
  async stderrSettled(): Promise<void> {
    if (this.ended || this.writeFailed) await within(this.settled, SETTLE_MS);
  }

  /** Start the server; reject with the spawn error when it can't start. */
  start(): Promise<void> {
    if (this.closed) return Promise.reject(new Error("StdioTransport is closed"));
    if (this.child !== undefined) return Promise.reject(new Error("StdioTransport already started"));
    const { command, args, env, cwd, defaultEnv } = this.options;
    return new Promise((resolve, reject) => {
      let child: ChildProcess;
      try {
        child = spawn(command, [...args], {
          cwd,
          env: { ...defaultEnv, ...env },
          stdio: ["pipe", "pipe", "pipe"],
          // Its own process group, so close can signal the server and everything it started.
          detached: true,
          windowsHide: true,
        });
      } catch (error) {
        // Bun may throw here where Node emits `error`.
        this.closed = true;
        reject(spawnFailure(error));
        return;
      }
      this.child = child;
      let spawned = false;
      child.once("spawn", () => {
        spawned = true;
        if (process.platform !== "win32" && !this.unwatched) this.watch(child.pid!);
        resolve();
      });
      child.on("error", (error) => {
        if (spawned) this.report(error);
        else {
          this.closed = true;
          reject(spawnFailure(error));
        }
      });
      child.once("exit", (code, signal) => {
        this.exited = true;
        // An exit `close()` caused, for a server that had closed its stdout, isn't how it ended.
        if (!this.closed) {
          this.exitCode = code;
          this.exitSignal = signal;
          // It exited by itself: its watcher goes, and `close()` ends what it left in its group.
          this.unwatch();
        }
        this.end();
      });
      child.stdin!.on("error", (error) => this.report(error));
      child.stdout!.on("error", (error) => this.report(error));
      child.stdout!.on("data", (chunk: Buffer) => this.read(chunk));
      child.stdout!.once("end", () => {
        this.stdoutEnded = true;
        this.end();
      });
      child.stderr!.on("error", () => {});
      child.stderr!.setEncoding("utf8");
      child.stderr!.on("data", (text: string) => {
        const all = this.stderrText + text;
        if (all.length <= STDERR_KEEP_CHARS) {
          this.stderrText = all;
          return;
        }
        const cut = all.length - STDERR_KEEP_CHARS;
        this.stderrText = all.slice(cut);
        this.stderrCut = !/[\r\n]/.test(all[cut - 1]!);
      });
      child.stderr!.once("close", () => {
        this.stderrEnded = true;
        this.checkEnded();
      });
    });
  }

  /**
   * Start the watcher of the server's process group `group`, in its own group with a fixed
   * environment, so neither the server's signals nor its env reach it; neither it nor its
   * lifeline keeps this process alive. When it can't run, the server runs without it.
   */
  private watch(group: number): void {
    const shell = this.options.watchShell ?? "/bin/sh";
    let watcher: ChildProcess;
    try {
      // No `sh -p`: busybox ash refuses it, and with this fixed env there is nothing for it to guard.
      watcher = spawn(shell, ["-c", WATCH_SCRIPT, "yian-mcp-watch", String(group)], {
        cwd: "/",
        env: { PATH: "/usr/bin:/bin" },
        stdio: ["ignore", "ignore", "ignore", "pipe"],
        detached: true,
      });
    } catch (error) {
      // Bun may throw here where Node emits `error`.
      return watchLost(`its watcher didn't start (${(error as Error).message})`);
    }
    // Bun has no lifeline for a watcher that didn't start, and emits `error`.
    const lifeline = (watcher.stdio[3] ?? undefined) as Socket | undefined;
    this.lifeline = lifeline;
    const gone = (why: string) => {
      if (this.unwatched) return;
      this.unwatched = true;
      this.lifeline = undefined;
      lifeline?.destroy();
      watchLost(why);
    };
    watcher.once("error", (error) => gone(`its watcher didn't start (${error.message})`));
    watcher.once("exit", (code, signal) => {
      const why = signal === null ? `exited (code ${code}); is ${shell} a POSIX shell?` : `was killed by ${signal}`;
      gone(`its watcher ${why}`);
    });
    watcher.unref();
    lifeline?.on("error", () => {});
    lifeline?.unref();
  }

  /** Tell the watcher to exit without signalling the group, which is gone or ends by other means. */
  private unwatch(): void {
    this.unwatched = true;
    const lifeline = this.lifeline;
    this.lifeline = undefined;
    lifeline?.end("close\n", () => lifeline.destroy());
  }

  /** Write `message` as one line; reject when closed or the write fails. */
  send(message: unknown): Promise<void> {
    const stdin = this.child?.stdin;
    if (this.closed || this.ended || stdin == null) return Promise.reject(new Error("Not connected"));
    let line: string;
    try {
      line = encodeBody(message, "MCP message") + "\n";
    } catch (error) {
      return Promise.reject(error);
    }
    return new Promise((resolve, reject) => {
      const flushed = stdin.write(line, (error) => {
        if (!error) return;
        this.writeFailed = true;
        reject(error);
      });
      if (flushed) resolve();
      else this.drain(stdin).then(resolve, reject);
    });
  }

  /** Wait for `stdin` to drain; reject when it closes first. */
  private drain(stdin: Writable): Promise<void> {
    return (this.drained ??= new Promise<void>((resolve, reject) => {
      const done = (error?: Error) => {
        stdin.off("drain", onDrain);
        stdin.off("close", onClose);
        this.drained = undefined;
        if (error) reject(error);
        else resolve();
      };
      const onDrain = () => done();
      const onClose = () => {
        const error = new Error("Not connected");
        partlyWritten.add(error);
        done(error);
      };
      stdin.once("drain", onDrain);
      stdin.once("close", onClose);
    }));
  }

  /**
   * End the server: close its stdin, give it 2 s to exit, then SIGTERM its process group, give
   * the group 2 s, then SIGKILL it. Never rejects; a second call returns the first one's promise.
   */
  close(): Promise<void> {
    return (this.closing ??= this.shutdown());
  }

  /** The body of `close()`, run once. */
  private async shutdown(): Promise<void> {
    this.closed = true;
    const child = this.child;
    const pid = child?.pid;
    if (child === undefined || pid === undefined) {
      this.fireClose();
      return;
    }
    const exit = new Promise<void>((resolve) => {
      if (this.exited) resolve();
      else child.once("exit", () => resolve());
    });
    try {
      child.stdin?.end();
    } catch {
      // Already gone.
    }
    await within(exit, 2000);
    // Even when the leader exited, what it started may still run in its group.
    if (signalGroup(pid, "SIGTERM")) {
      const deadline = Date.now() + 2000;
      while (signalGroup(pid, 0) && Date.now() < deadline) await sleep(50);
      signalGroup(pid, "SIGKILL");
    }
    // Only now: should this process die while closing, the watcher ends the group.
    this.unwatch();
    await within(exit, 1000);
    // Let `onclose` fire with the stderr tail settled.
    await within(this.settled, SETTLE_MS);
    this.fireClose();
    child.stdout?.destroy();
    child.stderr?.destroy();
    child.stdin?.destroy();
  }

  /** Split `chunk` into lines on newline bytes and handle each; close past the size cap. */
  private read(chunk: Buffer): void {
    if (this.closed) return;
    const max = this.options.maxMessageBytes;
    let start = 0;
    for (let newline = chunk.indexOf(0x0a); newline >= 0; newline = chunk.indexOf(0x0a, start)) {
      const piece = chunk.subarray(start, newline);
      start = newline + 1;
      const size = this.pendingBytes + piece.length;
      const line = this.pending.length === 0 ? piece : Buffer.concat([...this.pending, piece], size);
      this.pending = [];
      this.pendingBytes = 0;
      if (size > max) return this.overflow(max);
      this.handleLine(line);
      if (this.closed) return;
    }
    if (start < chunk.length) {
      this.pending.push(chunk.subarray(start));
      this.pendingBytes += chunk.length - start;
      if (this.pendingBytes > max) this.overflow(max);
    }
  }

  /** Report a line longer than `max` bytes and close. */
  private overflow(max: number): void {
    this.refuse(new Error(`MCP server sent a message over ${max} bytes`), overflowText(max));
  }

  /** Report `error`, a line refused for passing a cap (`why` says which), and close. */
  private refuse(error: Error, why: string): void {
    this.pending = [];
    this.pendingBytes = 0;
    this.report(error);
    this.options.onOverflow?.(why);
    void this.close();
  }

  /** Decode one line and hand it to `onmessage`. */
  private handleLine(bytes: Buffer): void {
    let text = bytes.toString("utf8");
    if (text.endsWith("\r")) text = text.slice(0, -1);
    if (text === "") return;
    let message: unknown;
    try {
      message = parseReceivedJson(text);
    } catch (error) {
      // `JSON.parse` would build the tree the bounds keep out, so a line past them is refused.
      const bound = receivedBound(error);
      if (bound !== null) return this.refuse(error as Error, `sent a message that ${bound}`);
      // The strict reader refuses duplicate keys and lone surrogates, which the SDK would read.
      try {
        message = JSON.parse(text);
      } catch {
        this.report(error);
        return;
      }
    }
    try {
      this.onmessage?.(hostInts(message));
    } catch (error) {
      // The SDK `JSON.stringify`s a late response for an unknown id, which throws on a `bigint`.
      this.report(error);
    }
  }

  /** Hand `error` to `onerror`; a throwing handler must not crash the host. */
  private report(error: unknown): void {
    try {
      this.onerror?.(error instanceof Error ? error : new Error(String(error)));
    } catch {
      // Nothing left to tell.
    }
  }

  /**
   * Fire `onclose` once the process exited or stdout ended, after the exit and both stdout and
   * stderr ended or 200 ms, so a grandchild holding a pipe open can't delay it longer.
   */
  private end(): void {
    if (!this.ended) {
      this.ended = true;
      this.endedAlone = !this.closed;
      this.endTimer = setTimeout(() => this.fireClose(), 200);
    }
    this.checkEnded();
  }

  /**
   * Fire `onclose` when the server ended and its exit and both pipes' ends came: `exit` may come
   * before the pipes end, and the server's last answer must reach `onmessage` first; the pipes
   * may end before `exit`, and the calls `onclose` fails must read the exit code.
   */
  private checkEnded(): void {
    if (this.ended && this.exited && this.stdoutEnded && this.stderrEnded) this.fireClose();
  }

  /** Call `onclose`, once. */
  private fireClose(): void {
    if (this.closeFired) return;
    this.closeFired = true;
    clearTimeout(this.endTimer);
    this.settle();
    try {
      this.onclose?.();
    } catch (error) {
      this.report(error);
    }
  }
}

// The timers below keep the process alive on purpose: a host whose last statement is
// `await transport.close()` must not exit before the SIGKILL.

/** Resolve after `ms`. */
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Resolve when `promise` does or after `ms`, whichever comes first; no timer outlives it. */
async function within(promise: Promise<void>, ms: number): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([promise, new Promise<void>((resolve) => (timer = setTimeout(resolve, ms)))]);
  } finally {
    clearTimeout(timer);
  }
}

/** Send `signal` to process group `pid`; return whether the group still existed. Never throws. */
function signalGroup(pid: number, signal: NodeJS.Signals | 0): boolean {
  try {
    process.kill(-pid, signal);
    return true;
  } catch {
    // ESRCH: the group is gone; EPERM: the id now names another user's group. Any other error
    // counts as gone too, so `close()` never rejects.
    return false;
  }
}

/**
 * Turn the `bigint`s of a decoded message into what a host reads: a safe integer becomes a
 * `number`; a bigger one stays a `bigint` only inside a response's `result.structuredContent`,
 * where it is a tool's value, and elsewhere (ids, schema bounds) becomes a `number`. Mutates
 * `message` in place and returns it.
 */
function hostInts(message: unknown): unknown {
  const result = isRecord(message) && "id" in message && isRecord(message.result) ? message.result : undefined;
  const fix = (value: unknown, keep: boolean): unknown => {
    if (typeof value !== "bigint") return value;
    const n = Number(value);
    return keep && !Number.isSafeInteger(n) ? value : n;
  };
  if (typeof message !== "object" || message === null) return fix(message, false);
  const stack: [Record<string, unknown> | unknown[], boolean][] = [[message as Record<string, unknown>, false]];
  while (stack.length > 0) {
    const [container, keep] = stack.pop()!;
    for (const key of Object.keys(container)) {
      const value = (container as Record<string, unknown>)[key];
      if (typeof value === "bigint") (container as Record<string, unknown>)[key] = fix(value, keep);
      else if (typeof value === "object" && value !== null) {
        stack.push([value as Record<string, unknown>, keep || (container === result && key === "structuredContent")]);
      }
    }
  }
  return message;
}
