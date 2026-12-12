/**
 * Private credential storage, with locked atomic writes: one saved login per provider (version 1,
 * with refresh), or named connections (version 2).
 */

import { Buffer } from "node:buffer";
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
// The default import keeps calls patchable by test spies.
import fs from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import process from "node:process";

import { current, type Env, processEnv } from "../../defaults.ts";
import { compareCodeUnits, shellQuote } from "../../diagnostics.ts";
import {
  FileLockError,
  type FileLock,
  homeDir,
  realScheduler,
  type Scheduler,
  sqliteErrorCode,
  waitForLock,
} from "../../platform.ts";
import { YianRangeError, YianTypeError } from "../../typesys/errors.ts";
import { isRecord } from "../../typesys/index.ts";
import { parseJson } from "../../typesys/json.ts";
import { SUPPORTED_LLM_PROVIDERS } from "../config.ts";
import { defaultEndpoint, OPENAI_API_ENDPOINT } from "../endpoints.ts";
import {
  ApiKeyCredentials,
  AuthError,
  type AuthState,
  checkConnectionName,
  checkRequestedName,
  ConnectionFault,
  type Credentials,
  isUsableConnection,
  isUsableLogin,
  OAuthCredentials,
  ProviderSelection,
  SavedConnection,
} from "./common.ts";

// Entry keys written only when set, so a login without them is stored as before.
const OPTIONAL_ENTRY_KEYS = new Set(["endpoint", "organization", "project"]);
const ENTRY_KEYS = ["method", "model", "credential_id", "credentials"];
const STORE_KEYS = ["version", "default_provider", "providers"];
// Written only when set, so a store without a default embedding model reads as before.
const EMBEDDING_KEY = "default_embedding";
const OAUTH_KEYS = ["access_token", "refresh_token", "expires_at", "account_id"];

const OVERSIZED = "Credential storage exceeds its size limit";

/** Saved logins by provider, in file order. */
type Providers = Map<string, [ProviderSelection, Credentials | null]>;

/** What a store holds: the default provider, the logins, and the default embedding model. */
type Saved = [defaultProvider: string | null, providers: Providers, defaultEmbedding: string | null];

/**
 * How a refresh flight ended: its credentials, the locked section's error, or `stopped` when the
 * leader's own signal aborted it before its refresh request went out, so joiners can start over.
 */
type Outcome = { credentials: Credentials } | { error: unknown } | { stopped: true };

// Refreshes in flight in this process, keyed by store path, provider and expected credential id
// (version 1), or by store path, connection id and requested name (version 2), so parallel
// callers share one refresh and a joiner only receives the login it pinned.
const flights = new Map<string, Promise<Outcome>>();

/**
 * Start the refresh flight `key` running `locked`, registered until it settles. It ends `stopped`
 * when `stopped` says the error it rejected with is the leader's own stop, else with the error.
 */
function lead(key: string, locked: () => Promise<Credentials>, stopped: (error: unknown) => boolean): Promise<Outcome> {
  const flight = locked()
    .then(
      (credentials): Outcome => ({ credentials }),
      (error: unknown): Outcome => (stopped(error) ? { stopped: true } : { error }),
    )
    .finally(() => {
      if (flights.get(key) === flight) flights.delete(key);
    });
  flights.set(key, flight);
  return flight;
}

/** Resolve with `outcome`, or reject with `signal.reason` once `signal` aborts first. */
function joined(outcome: Promise<Outcome>, signal: AbortSignal | undefined): Promise<Outcome> {
  if (signal === undefined) return outcome;
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const onAbort = () => reject(signal.reason);
    signal.addEventListener("abort", onAbort, { once: true });
    void outcome.then((value) => {
      signal.removeEventListener("abort", onAbort);
      resolve(value);
    });
  });
}

/** The open store directory and the identity its descriptor had when checked. */
interface Directory {
  fd: number;
  dev: bigint;
  ino: bigint;
}

/** Options of an `AuthStore`. */
export interface AuthStoreOptions {
  /** The environment read for the default path and for `~` (`HOME`); default `processEnv`. */
  env?: Env;
  /** The clock for token expiry and the sleep for the lock wait; default `realScheduler`. */
  scheduler?: Scheduler;
  /** Once aborted, store calls throw its reason before touching storage. */
  signal?: AbortSignal;
  /** Longest wait for the store's lock, in milliseconds; finite and above 0 (default 30 000). */
  lockTimeoutMs?: number;
  /** How long before expiry a subscription token is refreshed, in milliseconds; finite, 0 or more (default 60 000). */
  refreshMarginMs?: number;
}

/** Whether `value` has exactly the keys `keys`. */
function hasKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

/**
 * An `AuthError` the store's file, folder or lock causes, so logging in again can't fix it but
 * fixing the file can. `damaged` is set when the file's logins can't be read back, so only
 * restoring the file keeps them. `retryable` is set only when a wait for a lock timed out, so
 * trying again later may succeed; anything else needs the file or folder fixed.
 *
 * Its name stays "AuthError", as a run failure's `cause_type` shows it; a failed model call
 * records it as `StorageError` (`isStorageError`), so a replay rebuilds it. Its message may name
 * the auth file, so a host relaying errors to others checks `isStorageError` first.
 */
export class StorageError extends AuthError {
  readonly damaged: boolean;
  readonly retryable: boolean;

  constructor(message: string, options: { damaged?: boolean; retryable?: boolean } = {}) {
    super(message);
    this.damaged = options.damaged ?? false;
    this.retryable = options.retryable ?? false;
  }
}

/**
 * Whether `error` is an auth-store fault (`StorageError`): one the store's file, folder or lock
 * causes, whose message may name the auth file, rather than a sign-in failure.
 */
export function isStorageError(error: unknown): error is StorageError {
  return error instanceof StorageError;
}

/**
 * Whether the saved login `previous` sends what `selection` with `credentials` would: the same
 * method, endpoint, organization and project and, for an API key, the same key and header names
 * and values. A subscription is never the same: a new sign-in brings new tokens. The secrets are
 * compared by digest, in constant time.
 */
function sameLogin(
  [saved, savedCredentials]: [ProviderSelection, Credentials | null],
  selection: ProviderSelection,
  credentials: Credentials | null,
): boolean {
  if (
    saved.method !== selection.method ||
    saved.method === "subscription" ||
    saved.endpoint !== selection.endpoint ||
    saved.organization !== selection.organization ||
    saved.project !== selection.project
  ) {
    return false;
  }
  if (!(savedCredentials instanceof ApiKeyCredentials && credentials instanceof ApiKeyCredentials)) {
    return savedCredentials === null && credentials === null;
  }
  return timingSafeEqual(keyDigest(savedCredentials), keyDigest(credentials));
}

/** Throw unless `credentials` is `null` or exactly an `ApiKeyCredentials` or `OAuthCredentials`. */
function checkCredentialClass(credentials: unknown): void {
  // Exactly these classes, not subclasses: a subclass could change what is stored.
  if (
    credentials !== null &&
    !(
      typeof credentials === "object" &&
      (Object.getPrototypeOf(credentials) === ApiKeyCredentials.prototype ||
        Object.getPrototypeOf(credentials) === OAuthCredentials.prototype)
    )
  ) {
    throw new AuthError("Unsupported credential type");
  }
}

/**
 * Return the secret strings of `credentials`: an API key and its header values; subscription
 * tokens and the account id; nothing for `null`.
 */
function secretStrings(credentials: Credentials | null): readonly string[] {
  if (credentials instanceof ApiKeyCredentials) {
    return [credentials.apiKey, ...credentials.headers.map(([, value]) => value)];
  }
  if (credentials instanceof OAuthCredentials) {
    return [credentials.accessToken, credentials.refreshToken, credentials.accountId];
  }
  return [];
}

/** Return the sha256 digest of an API key and its headers, sorted by name. */
function keyDigest(credentials: ApiKeyCredentials): Buffer {
  const headers = [...credentials.headers].sort(([a], [b]) => compareCodeUnits(a, b));
  return createHash("sha256").update(JSON.stringify([credentials.apiKey, headers])).digest();
}

/** What a store path names: the store file, its folder, or its lock file. */
type Part = "file" | "folder" | "lock";

/** The start of a message about `part` at `path`. */
function named(part: Part, path: string): string {
  if (part === "folder") return `Credential storage folder ${path}`;
  return part === "lock" ? `Credential storage lock ${path}` : `Credential storage at ${path}`;
}

/**
 * Return the error for `part` at `path` being readable by others. `owned` says whether this user
 * owns it: only then can a chmod fix it; `null` when unknown.
 */
function notPrivate(part: Part, path: string, owned: boolean | null): StorageError {
  // A folder such as /tmp belongs to root: changing its mode would not help, and doing it with
  // sudo would break the system.
  if (owned === false) {
    return new StorageError(
      `${named(part, path)} belongs to another user; keep logins in a folder of your own, such as the ` +
        "default ~/.config/yian",
    );
  }
  const fix = owned ? `; fix it with: chmod ${part === "folder" ? 700 : 600} ${shellQuote(path)}` : "";
  return new StorageError(`${named(part, path)} must be private to its owner${fix}`);
}

/** Return the error for `part` at `path` not being a folder, or a regular file with one link. */
function notRegular(part: Part, path: string): StorageError {
  const kind = part === "folder"
    ? "a folder, not a symbolic link or a file"
    : "a regular file with one link, not a symbolic link";
  return new StorageError(`${named(part, path)} must be ${kind}`);
}

/**
 * Return the error for the lock at `path` that isn't a regular file with one link, saying what it
 * is instead when it can tell.
 */
function unsafeLock(path: string): StorageError {
  let stats: fs.Stats | null = null;
  try {
    stats = fs.lstatSync(path);
  } catch {
    // Gone since the check: say only what it must be.
  }
  let what = "";
  if (stats?.isSymbolicLink()) what = ", not a symbolic link";
  else if (stats?.isDirectory()) what = ", not a folder";
  else if (stats?.isFIFO()) what = ", not a named pipe";
  else if (stats?.isSocket()) what = ", not a socket";
  else if (stats?.isBlockDevice() || stats?.isCharacterDevice()) what = ", not a device";
  else if (stats !== null && stats.nlink > 1) what = `, not a file with ${stats.nlink} links`;
  return new StorageError(`${named("lock", path)} must be a regular file with one link${what}`);
}

/** Return the error for `part` at `path` being replaced while the store used it. */
function changed(part: Part, path: string): StorageError {
  return new StorageError(`${named(part, path)} changed while in use; try again`);
}

/** Return the storage access error; it has no cause, so no path or system detail shows. */
function accessError(): StorageError {
  return new StorageError("Could not access private credential storage");
}

/** Run a `node:fs` call, turning anything it throws into the storage access error. */
function access<T>(call: () => T): T {
  try {
    return call();
  } catch {
    throw accessError();
  }
}

/** Whether `error` is a `node:fs` error for a missing path. */
function isMissing(error: unknown): boolean {
  return (error as { code?: unknown } | null)?.code === "ENOENT";
}

/** Whether `error` is the `node:fs` error a no-follow open gives for a symbolic link, or a file opened as a folder. */
function isWrongKind(error: unknown): boolean {
  const code = (error as { code?: unknown } | null)?.code;
  return code === "ELOOP" || code === "ENOTDIR";
}

/** Whether this user owns `path`, without following a link; `null` if it can't be checked. */
function ownedByUser(path: string): boolean | null {
  try {
    return fs.lstatSync(path, { bigint: true }).uid === BigInt(process.getuid!());
  } catch {
    return null;
  }
}

/** Close `fd`, turning a failure into the storage access error. */
function closeFd(fd: number): void {
  access(() => fs.closeSync(fd));
}

/**
 * Check that the open descriptor `fd`, the store `part` at `path`, is a private folder or regular
 * file; return its status.
 *
 * Throws `StorageError` naming `path` unless it is the kind asked for (a file with at most one
 * link), owned by this user, and without group or other permission bits.
 */
function checkPrivate(fd: number, path: string, part: "file" | "folder"): fs.BigIntStats {
  const info = access(() => fs.fstatSync(fd, { bigint: true }));
  const directory = part === "folder";
  // An atomic replacement can unlink a snapshot already opened by a reader. Its descriptor
  // remains valid; multiple links would expose the secrets.
  if (!(directory ? info.isDirectory() : info.isFile()) || (!directory && info.nlink > 1n)) {
    throw notRegular(part, path);
  }
  const owned = info.uid === BigInt(process.getuid!());
  if (!owned || (info.mode & 0o077n) !== 0n) throw notPrivate(part, path, owned);
  return info;
}

/**
 * Return the credentials a stored entry of `method` holds; throw if `value` is not their stored
 * form.
 */
function loadCredentials(method: unknown, value: unknown): Credentials | null {
  if (method === "none") {
    if (value !== null) throw new YianTypeError("credentials");
    return null;
  }
  if (!isRecord(value)) throw new YianTypeError("credentials");
  if (method !== "api_key") {
    const optional = Object.hasOwn(value, "residency") ? ["residency"] : [];
    if (!hasKeys(value, [...OAUTH_KEYS, ...optional])) throw new YianTypeError("credentials");
    const expiresAt = value["expires_at"];
    return new OAuthCredentials({
      accessToken: value["access_token"],
      refreshToken: value["refresh_token"],
      expiresAt: typeof expiresAt === "bigint" ? Number(expiresAt) : expiresAt,
      accountId: value["account_id"],
      residency: value["residency"],
    });
  }
  const hasHeaders = Object.hasOwn(value, "headers");
  if (!hasKeys(value, hasHeaders ? ["api_key", "headers"] : ["api_key"])) throw new YianTypeError("credentials");
  const headers = hasHeaders ? value["headers"] : {};
  // The writer omits empty headers, so a stored empty mapping is not canonical.
  if (!isRecord(headers) || (hasHeaders && Object.keys(headers).length === 0)) throw new YianTypeError("headers");
  return new ApiKeyCredentials(value["api_key"], headers);
}

/** Return the stored form of `credentials`, field by field, so a login without headers keeps its bytes. */
function dumpCredentials(credentials: Credentials | null): Record<string, unknown> | null {
  if (credentials === null) return null;
  if (credentials instanceof ApiKeyCredentials) {
    const value: Record<string, unknown> = { api_key: credentials.apiKey };
    if (credentials.headers.length > 0) value["headers"] = Object.fromEntries(credentials.headers);
    return value;
  }
  return {
    access_token: credentials.accessToken,
    refresh_token: credentials.refreshToken,
    expires_at: credentials.expiresAt,
    account_id: credentials.accountId,
    residency: credentials.residency,
  };
}

/**
 * Serialize `value` (objects, strings, numbers and `null`) as JSON with `", "` and `": "`
 * separators, keys in code-unit order and non-ASCII as lowercase `\uXXXX`. Saved login stores use
 * this format, so it doesn't change. A number is spelled as JS spells it (`1e-7`, `9000`).
 */
function spacedJson(value: unknown): string {
  if (value === null) return "null";
  if (typeof value === "number") return String(value);
  if (typeof value === "string") {
    // Each code unit outside printable ASCII is written as lowercase \uXXXX.
    return JSON.stringify(value).replace(
      /[^\x20-\x7e]/g,
      (unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`,
    );
  }
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) => compareCodeUnits(a, b));
  return `{${entries.map(([key, item]) => `${spacedJson(key)}: ${spacedJson(item)}`).join(", ")}}`;
}

/** Return the provider choice, saved logins and embedding model `text` holds; throw if it is not a v1 store. */
function parseStore(text: string): Saved {
  const value = parseJson(text, "plain");
  if (!isRecord(value)) throw new YianTypeError("store");
  const embedding = value[EMBEDDING_KEY];
  if (!hasKeys(value, embedding === undefined ? STORE_KEYS : [...STORE_KEYS, EMBEDDING_KEY])) {
    throw new YianTypeError("store");
  }
  if (embedding !== undefined && typeof embedding !== "string") throw new YianTypeError(EMBEDDING_KEY);
  const providerEntries = value["providers"];
  if (value["version"] !== 1n || !isRecord(providerEntries)) throw new YianTypeError("store");
  const providers: Providers = new Map();
  for (const [provider, entry] of Object.entries(providerEntries)) {
    if (!isRecord(entry)) throw new YianTypeError("entry");
    const optional = Object.keys(entry).filter((key) => OPTIONAL_ENTRY_KEYS.has(key));
    if (!hasKeys(entry, [...ENTRY_KEYS, ...optional])) throw new YianTypeError("entry");
    // The writer omits unset ids, so a stored null is not canonical. A null endpoint stays
    // readable, as stores before these ids allowed it.
    if (entry["organization"] === null || entry["project"] === null) throw new YianTypeError("entry");
    const credentials = loadCredentials(entry["method"], entry["credentials"]);
    const selection = new ProviderSelection({
      provider,
      method: entry["method"],
      model: entry["model"],
      credentialId: entry["credential_id"],
      endpoint: entry["endpoint"],
      organization: entry["organization"],
      project: entry["project"],
      headerNames: credentials instanceof ApiKeyCredentials ? credentials.headers.map(([name]) => name) : [],
    });
    providers.set(provider, [selection, credentials]);
  }
  const fallback = value["default_provider"];
  if (fallback !== null && (typeof fallback !== "string" || !providers.has(fallback))) {
    throw new YianTypeError("default_provider");
  }
  return [fallback, providers, embedding ?? null];
}

/**
 * A store's private JSON file: the checked folder and file, reads without a lock, the
 * `<path>.lock` file lock, and atomic writes. Reading a missing file creates nothing. POSIX-only.
 *
 * The path is `path`, else `YIAN_AUTH_FILE`, else `<XDG_CONFIG_HOME or ~/.config>/yian/auth.json`,
 * with `~` and a leading `~/` expanded from `HOME` (or the account's home directory) and made
 * absolute. `fix` gives the advice a damaged file's message ends with, from the quoted path.
 * Throws `RangeError` if a timing option is out of range.
 */
class PrivateFile {
  /** The file's absolute path. */
  readonly path: string;
  /** Once aborted, calls throw its reason before touching storage. */
  readonly signal: AbortSignal | undefined;
  /** The clock for token expiry and the sleep for the lock wait. */
  readonly scheduler: Scheduler;
  /** How long before expiry a subscription token is refreshed, in milliseconds. */
  readonly refreshMarginMs: number;
  readonly #lockTimeoutMs: number;
  readonly #fix: string;
  // Named after a digest of the file's name, so a sweep never takes another store's temporary in
  // the folder, and a long name leaves room for it.
  readonly #temporary: string;

  constructor(path: string | null | undefined, options: AuthStoreOptions, fix: (quoted: string) => string) {
    const {
      env = processEnv,
      scheduler = realScheduler,
      signal,
      lockTimeoutMs = 30_000,
      refreshMarginMs = 60_000,
    } = options;
    const home = () => homeDir(env);
    let target = path ?? (env("YIAN_AUTH_FILE") || null);
    if (target === null) {
      target = join(env("XDG_CONFIG_HOME") || join(home(), ".config"), "yian", "auth.json");
    }
    if (target === "~" || target.startsWith("~/")) target = home() + target.slice(1);
    this.path = resolve(target);
    this.signal = signal;
    this.scheduler = scheduler;
    this.refreshMarginMs = refreshMarginMs;
    this.#lockTimeoutMs = lockTimeoutMs;
    this.#fix = fix(shellQuote(this.path));
    this.#temporary = `.auth-${createHash("sha256").update(basename(this.path)).digest("hex").slice(0, 16)}-`;
    if (
      typeof lockTimeoutMs !== "number" ||
      !(lockTimeoutMs > 0 && lockTimeoutMs <= Number.MAX_VALUE) ||
      typeof refreshMarginMs !== "number" ||
      !(refreshMarginMs >= 0 && refreshMarginMs <= Number.MAX_VALUE)
    ) {
      throw new YianRangeError("Invalid credential-store timing");
    }
  }

  /** Return the error for the file, whose contents can't be read, `problem` saying why. */
  damaged(problem: string): StorageError {
    return new StorageError(`${named("file", this.path)} ${problem}; restore it, or ${this.#fix}`, { damaged: true });
  }

  /**
   * Open and check the file's directory, creating it (0700) first with `create`; return `null`
   * if it is missing and `create` is not set. The caller closes the descriptor.
   */
  openDirectory(create = false): Directory | null {
    const directory = dirname(this.path);
    if (create) access(() => fs.mkdirSync(directory, { recursive: true, mode: 0o700 }));
    let fd: number;
    try {
      fd = fs.openSync(directory, fs.constants.O_RDONLY | fs.constants.O_DIRECTORY | fs.constants.O_NOFOLLOW);
    } catch (error) {
      if (!create && isMissing(error)) return null;
      if (isWrongKind(error)) throw notRegular("folder", directory);
      throw accessError();
    }
    try {
      const info = checkPrivate(fd, directory, "folder");
      return { fd, dev: info.dev, ino: info.ino };
    } catch (error) {
      closeFd(fd);
      throw error;
    }
  }

  /**
   * Throw unless the file's directory path still names the open `directory`.
   *
   * The file is reached by path, not through the checked directory's descriptor, so a directory
   * swapped in meanwhile would go unchecked.
   */
  checkSameDirectory(directory: Directory): void {
    const info = access(() => fs.lstatSync(dirname(this.path), { bigint: true }));
    if (info.dev !== directory.dev || info.ino !== directory.ino) throw changed("folder", dirname(this.path));
  }

  /**
   * Return the file in `directory` read by `parse`; `null` if there is none. A `StorageError`
   * `parse` throws propagates; anything else it throws makes the file malformed.
   */
  load<T>(directory: Directory | null, parse: (text: string) => T): T | null {
    if (directory === null) return null;
    const limit = current().maxAuthStoreBytes;
    let fd: number;
    try {
      fd = fs.openSync(this.path, fs.constants.O_RDONLY | fs.constants.O_NOFOLLOW | fs.constants.O_NONBLOCK);
    } catch (error) {
      if (isWrongKind(error)) throw notRegular("file", this.path);
      if (!isMissing(error)) throw accessError();
      // A missing file in a swapped-in directory says nothing about the checked one.
      this.checkSameDirectory(directory);
      return null;
    }
    let raw: Uint8Array;
    let size = 0;
    try {
      this.checkSameDirectory(directory);
      const info = checkPrivate(fd, this.path, "file");
      // Sized to the file and one byte more, which shows the file grew: then the read goes on, up
      // to one byte past the limit.
      raw = new Uint8Array(Math.min(Number(info.size), limit) + 1);
      for (;;) {
        if (size === raw.length) {
          if (raw.length > limit) break;
          const grown = new Uint8Array(Math.min(raw.length * 2, limit + 1));
          grown.set(raw);
          raw = grown;
        }
        const n = access(() => fs.readSync(fd, raw, size, raw.length - size, null));
        if (n === 0) break;
        size += n;
      }
    } finally {
      closeFd(fd);
    }
    if (size > limit) throw this.damaged("exceeds its size limit");
    try {
      return parse(new TextDecoder("utf-8", { fatal: true }).decode(raw.subarray(0, size)));
    } catch (error) {
      if (error instanceof StorageError) throw error;
      throw this.damaged("is malformed");
    }
  }

  /** Read the file with `parse` without the lock, creating nothing; `null` if there is none. */
  snapshot<T>(parse: (text: string) => T): T | null {
    this.signal?.throwIfAborted();
    const directory = this.openDirectory();
    try {
      return this.load(directory, parse);
    } finally {
      if (directory !== null) closeFd(directory.fd);
    }
  }

  /**
   * Run `body` holding a private lock, waiting for it up to the lock timeout: the file's
   * `<path>.lock`, or the lock file `options.path` beside it. `options.signal` and
   * `options.scheduler` override the file's for the wait; a `null` signal waits without one.
   *
   * The lock file is only ever touched through `waitForLock`: closing any other descriptor on it
   * would drop this process's lock.
   */
  async locked<T>(
    body: () => T | Promise<T>,
    options: { path?: string; signal?: AbortSignal | null; scheduler?: Scheduler } = {},
  ): Promise<T> {
    const { path = `${this.path}.lock`, scheduler = this.scheduler } = options;
    const signal = options.signal === undefined ? this.signal : (options.signal ?? undefined);
    let lock: FileLock;
    try {
      lock = await waitForLock(path, { private: true, timeoutMs: this.#lockTimeoutMs, signal, scheduler });
    } catch (error) {
      if (signal?.aborted && error === signal.reason) throw error;
      if (!(error instanceof FileLockError)) throw accessError();
      if (error.reason === "busy") {
        throw new StorageError("Timed out waiting for credential storage", { retryable: true });
      }
      if (error.reason === "not-private") throw notPrivate("lock", path, ownedByUser(path));
      if (error.reason === "changed") throw changed("lock", path);
      // A lock file SQLite can't read is a failure of the lock itself, not of the path's kind.
      throw sqliteErrorCode(error.cause) === undefined ? unsafeLock(path) : accessError();
    }
    try {
      return await body();
    } finally {
      lock.release();
    }
  }

  /**
   * Atomically replace the file in `directory` with `value` as spaced JSON.
   *
   * Checks that the directory path still names `directory`, writes a private temporary file
   * beside the store, then renames it over the store and checks that the store path and its
   * directory still name what was written and checked. The file's signal, or `signal` when given
   * (`null` for none), is checked before the rename.
   */
  write(directory: Directory, value: Record<string, unknown>, signal?: AbortSignal | null): void {
    const raw = new TextEncoder().encode(`${spacedJson(value)}\n`);
    if (raw.length > current().maxAuthStoreBytes) throw new AuthError(OVERSIZED);
    // Checked before the temporary file exists, so a swapped-in directory never receives it.
    this.checkSameDirectory(directory);
    const temporary = join(dirname(this.path), `${this.#temporary}${randomBytes(16).toString("hex")}`);
    const { O_CREAT, O_EXCL, O_NOFOLLOW, O_WRONLY } = fs.constants;
    const fd = access(() => fs.openSync(temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600));
    try {
      let written: fs.BigIntStats;
      try {
        written = access(() => fs.fstatSync(fd, { bigint: true }));
        if (written.dev !== directory.dev) throw changed("folder", dirname(this.path));
        let offset = 0;
        while (offset < raw.length) offset += access(() => fs.writeSync(fd, raw, offset));
        access(() => fs.fsyncSync(fd));
      } finally {
        closeFd(fd);
      }
      (signal === undefined ? this.signal : signal)?.throwIfAborted();
      access(() => fs.renameSync(temporary, this.path));
      const target = access(() => fs.lstatSync(this.path, { bigint: true }));
      if (target.dev !== written.dev || target.ino !== written.ino) throw changed("file", this.path);
      this.checkSameDirectory(directory);
      access(() => fs.fsyncSync(directory.fd));
    } finally {
      try {
        fs.unlinkSync(temporary);
      } catch (error) {
        if (!isMissing(error)) throw accessError();
      }
    }
  }

  /**
   * Remove the temporaries that crashed writes of this file left in `directory`; with `legacy`,
   * also an older yian's `.auth-<hex>` ones, which don't name their file, once an hour old. Hold
   * the lock: every write makes and removes its temporary under it. Only files and links go, and
   * one that can't go stays, as it would without the sweep.
   */
  sweep(directory: Directory, legacy = false): void {
    this.checkSameDirectory(directory);
    const folder = dirname(this.path);
    for (const name of access(() => fs.readdirSync(folder))) {
      const own = name.startsWith(this.#temporary) && /^[0-9a-f]{32}$/.test(name.slice(this.#temporary.length));
      if (!own && !(legacy && /^\.auth-[0-9a-f]{32}$/.test(name))) continue;
      try {
        const info = fs.lstatSync(join(folder, name));
        // A write keeps its temporary for moments, so an hour-old one is a crashed write's.
        const stale = own || this.scheduler.now() - info.mtimeMs >= 3_600_000;
        if ((info.isFile() || info.isSymbolicLink()) && stale) fs.unlinkSync(join(folder, name));
      } catch {
        // A leftover that can't go doesn't stop the edit.
      }
    }
  }

  /**
   * Delete the file under its lock, keeping the lock file; with `sweep`, also the temporaries
   * that crashed writes left, an older yian's included.
   *
   * Creates nothing when neither the file nor its lock file exists. A symbolic link at the path
   * is removed, never followed.
   */
  async delete(sweep = false): Promise<void> {
    this.signal?.throwIfAborted();
    const directory = this.openDirectory();
    if (directory === null) return;
    try {
      const exists = (path: string) => {
        try {
          fs.lstatSync(path);
          return true;
        } catch (error) {
          if (isMissing(error)) return false;
          throw accessError();
        }
      };
      if (!exists(this.path) && !exists(`${this.path}.lock`)) {
        // Missing files in a swapped-in directory say nothing about the checked one.
        this.checkSameDirectory(directory);
        return;
      }
      // Unlinking the lock file would let a waiter and a newcomer lock different files, so only
      // the store goes.
      await this.locked(() => {
        if (sweep) this.sweep(directory, true);
        // The unlink goes by path, not through the checked directory's descriptor, so check the
        // path still names that directory, as `write` does.
        this.checkSameDirectory(directory);
        try {
          fs.unlinkSync(this.path);
        } catch (error) {
          if (isMissing(error)) return;
          throw accessError();
        }
        access(() => fs.fsyncSync(directory.fd));
      });
    } finally {
      closeFd(directory.fd);
    }
  }
}

/**
 * Persist one saved login per provider, with an optional default, and an optional default
 * embedding model, privately.
 *
 * A login holds an API key, a subscription, or no credential; an Azure login also holds its
 * endpoint. An API-key login may hold connection settings: extra request headers and, for
 * `openai`, an organization and project id. The store is a JSON file in a directory that, like
 * the file, must be private to its owner and not a symbolic link. Reading a missing store never
 * creates a directory or lock file. Selection and credentials are committed together by `save`;
 * `setDefaultEmbedding` also creates a store, while `remove`, `setDefault` and `delete` change a
 * saved store and never create one. Writes and
 * refreshes hold the `<path>.lock` file lock; a refresh reloads under it and cannot replace a newer
 * connection. The store is POSIX-only.
 *
 * The path is `path`, else `YIAN_AUTH_FILE`, else `<XDG_CONFIG_HOME or ~/.config>/yian/auth.json`,
 * with `~` and a leading `~/` expanded from `HOME` (or the account's home directory) and made
 * absolute. Throws `RangeError` if a timing option is out of range.
 */
export class AuthStore {
  /** The store file's absolute path. */
  readonly path: string;
  readonly #file: PrivateFile;
  readonly #scheduler: Scheduler;
  readonly #signal: AbortSignal | undefined;
  readonly #refreshMarginMs: number;

  constructor(path?: string | null, options: AuthStoreOptions = {}) {
    this.#file = new PrivateFile(
      path,
      options,
      (quoted) => `delete every saved login in it and log in again (yian auth --remove --auth-file ${quoted})`,
    );
    this.path = this.#file.path;
    this.#scheduler = this.#file.scheduler;
    this.#signal = this.#file.signal;
    this.#refreshMarginMs = this.#file.refreshMarginMs;
  }

  /** Read what the store in `directory` holds; empty if none. */
  #load(directory: Directory | null): Saved {
    return this.#file.load(directory, parseStore) ?? [null, new Map(), null];
  }

  /** Load the store without the lock, creating nothing. */
  #snapshot(): Saved {
    return this.#file.snapshot(parseStore) ?? [null, new Map(), null];
  }

  /** Atomically replace the store in `directory` with `saved`. */
  #write(directory: Directory, [defaultProvider, providers, defaultEmbedding]: Saved): void {
    const value: Record<string, unknown> = {
      version: 1,
      default_provider: defaultProvider,
      providers: Object.fromEntries(
        Array.from(providers, ([provider, [selection, credentials]]) => {
          const entry: Record<string, unknown> = {
            method: selection.method,
            model: selection.model,
            credential_id: selection.credentialId,
            credentials: dumpCredentials(credentials),
          };
          for (const key of ["endpoint", "organization", "project"] as const) {
            if (selection[key] !== null) entry[key] = selection[key];
          }
          return [provider, entry];
        }),
      ),
    };
    if (defaultEmbedding !== null) value[EMBEDDING_KEY] = defaultEmbedding;
    this.#file.write(directory, value);
  }

  /** Read a nonsecret snapshot without creating or changing storage. */
  read(): AuthState {
    const [defaultProvider, providers, defaultEmbedding] = this.#snapshot();
    const selections = Object.freeze(Array.from(providers.values(), ([selection]) => selection));
    return Object.freeze({ defaultProvider, selections, defaultEmbedding });
  }

  /** Find the explicit provider's selection, or the saved default's; `null` if there is none. */
  selection(provider?: string | null): ProviderSelection | null {
    const state = this.read();
    const name = provider ?? state.defaultProvider;
    return state.selections.find((item) => item.provider === name) ?? null;
  }

  /**
   * Return a provider's saved secrets as stored, without refresh or writes.
   *
   * Reads without the lock and returns expired subscription tokens as they are, so callers can
   * scrub every secret the login may send.
   *
   * @returns `[apiKey, ...headerValues]` for an API-key login, `[accessToken, refreshToken,
   *   accountId]` for a subscription, and `[]` for a login without a credential or no login.
   * @throws AuthError The store is malformed or cannot be read.
   */
  savedSecrets(provider: string): readonly string[] {
    return secretStrings(this.#snapshot()[1].get(provider)?.[1] ?? null);
  }

  /**
   * Atomically reconnect a provider and optionally make it the default.
   *
   * The new login replaces the old one with its settings: settings not given here are not kept.
   * `credentials` is the validated credential (an API key's headers are saved with it), or `null`
   * for a provider that needs none; `endpoint` is the provider's base URL, such as an Azure
   * resource, or the endpoint an `openai` API key is for (default OpenAI's API); `organization`
   * and `project` are OpenAI ids, for an `openai` API key only; `makeDefault` (default `true`)
   * makes the provider the default.
   *
   * A login saved again unchanged keeps its credential id, so runs pinned to it go on: same method,
   * key, header names and values, endpoint, organization and project, whatever the model. Any
   * other save, a subscription's included, gets a new id.
   *
   * @returns The saved selection.
   * @throws AuthError The values are invalid or storage cannot be written.
   */
  async save(
    provider: string,
    credentials: Credentials | null,
    model: string,
    options: {
      endpoint?: string | null;
      organization?: string | null;
      project?: string | null;
      makeDefault?: boolean;
    } = {},
  ): Promise<ProviderSelection> {
    const { organization = null, project = null, makeDefault = true } = options;
    const openaiKey = provider === "openai" && credentials instanceof ApiKeyCredentials;
    const endpoint = options.endpoint === undefined ? (openaiKey ? OPENAI_API_ENDPOINT : null) : options.endpoint;
    checkCredentialClass(credentials);
    const fields = {
      provider,
      method: credentials === null ? "none" : credentials.method,
      model,
      endpoint,
      organization,
      project,
      headerNames: credentials instanceof ApiKeyCredentials ? credentials.headers.map(([name]) => name) : [],
    };
    let selection = new ProviderSelection({ ...fields, credentialId: randomBytes(16).toString("hex") });
    // The snapshot refuses such a login, so saving it would make every run throw. A provider this
    // version doesn't run is never read, so its login isn't checked.
    if ((SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(provider) && !isUsableLogin(selection)) {
      throw new AuthError(`A ${provider} login can't be saved with this credential or endpoint`);
    }
    this.#signal?.throwIfAborted();
    const directory = this.#file.openDirectory(true)!;
    try {
      await this.#file.locked(() => {
        const [defaultProvider, providers, defaultEmbedding] = this.#load(directory);
        const previous = providers.get(provider);
        if (previous !== undefined && sameLogin(previous, selection, credentials)) {
          selection = new ProviderSelection({ ...fields, credentialId: previous[0].credentialId });
        }
        providers.set(provider, [selection, credentials]);
        this.#write(directory, [makeDefault ? provider : defaultProvider, providers, defaultEmbedding]);
      });
    } finally {
      closeFd(directory.fd);
    }
    return selection;
  }

  /** Remove `provider`'s saved login, or make it the default; throw if it has none. */
  async #update(provider: string, remove: boolean): Promise<void> {
    const missing = () => new AuthError(`There is no saved ${provider} login; run 'yian auth' to list them`);
    this.#signal?.throwIfAborted();
    const directory = this.#file.openDirectory();
    if (directory === null) throw missing();
    try {
      await this.#file.locked(() => {
        let [defaultProvider, providers, defaultEmbedding] = this.#load(directory);
        if (!providers.has(provider)) throw missing();
        if (remove) {
          providers.delete(provider);
          if (defaultProvider === provider) defaultProvider = null;
        } else {
          defaultProvider = provider;
        }
        this.#write(directory, [defaultProvider, providers, defaultEmbedding]);
      });
    } finally {
      closeFd(directory.fd);
    }
  }

  /**
   * Delete a provider's saved login, clearing the default if it names it.
   *
   * @throws AuthError The provider has no saved login or storage fails.
   */
  remove(provider: string): Promise<void> {
    return this.#update(provider, true);
  }

  /**
   * Make a saved provider the default.
   *
   * @throws AuthError The provider has no saved login or storage fails.
   */
  setDefault(provider: string): Promise<void> {
    return this.#update(provider, false);
  }

  /**
   * Save `embedding`, a `provider/model` the caller checked, as the model a new VectorDB memory is
   * made with, creating the store if there is none.
   *
   * @throws AuthError Storage fails.
   */
  async setDefaultEmbedding(embedding: string): Promise<void> {
    this.#signal?.throwIfAborted();
    const directory = this.#file.openDirectory(true)!;
    try {
      await this.#file.locked(() => {
        const [defaultProvider, providers] = this.#load(directory);
        this.#write(directory, [defaultProvider, providers, embedding]);
      });
    } finally {
      closeFd(directory.fd);
    }
  }

  /**
   * Delete the whole saved store under its lock, keeping the lock file.
   *
   * Creates nothing when neither the store nor its lock file exists. A symbolic link at the
   * store's path is removed, never followed.
   *
   * @throws AuthError The directory is not private, the lock wait times out, or storage fails.
   */
  delete(): Promise<void> {
    return this.#file.delete();
  }

  /**
   * Resolve a pinned connection, refreshing expiring subscription tokens under the lock.
   *
   * An API key, or a subscription token valid beyond the refresh margin, returns as saved, read
   * without the lock. Otherwise this takes the lock, reloads, and, unless another caller has
   * refreshed meanwhile, saves and returns `refresh(current)`, which must keep the account id and
   * be fresh. `refresh`'s own errors propagate unchanged.
   *
   * Parallel calls in this process for the same store path, provider and credential id share one
   * refresh flight: the first runs it, the others wait for its credentials or rethrow its error
   * (a failed refresh is not retried). A waiting caller has no timeout of its own: it waits until
   * the flight settles or its store signal aborts. If the leader's signal aborts, the leader
   * rejects with its reason and the waiting callers start over.
   *
   * @throws AuthError The saved login is no longer `expectedCredentialId`, has no credential, has
   *   expired without a `refresh`, the refresh is refused, or storage fails.
   */
  async credentials(
    provider: string,
    expectedCredentialId: string,
    options: { refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials> } = {},
  ): Promise<Credentials> {
    const { refresh } = options;
    const pinned = (providers: Providers) => {
      const pair = providers.get(provider);
      if (pair === undefined || pair[0].credentialId !== expectedCredentialId) {
        throw new AuthError("The saved connection changed");
      }
      if (pair[1] === null) throw new AuthError(`${provider} has no saved credential`);
      return [pair[0], pair[1]] as const;
    };
    const fresh = (credentials: Credentials) =>
      credentials instanceof ApiKeyCredentials ||
      credentials.expiresAt * 1000 > this.#scheduler.now() + this.#refreshMarginMs;
    this.#signal?.throwIfAborted();
    const directory = this.#file.openDirectory();
    try {
      const [, saved] = pinned(this.#load(directory)[1]);
      if (fresh(saved)) return saved;
      // A saved login means the directory exists.
      const locked = () => this.#file.locked(async () => {
        const [defaultProvider, providers, defaultEmbedding] = this.#load(directory!);
        const [selection, credentials] = pinned(providers);
        if (fresh(credentials)) return credentials;
        if (refresh === undefined) throw new AuthError("Subscription credentials expired; sign in again");
        this.#signal?.throwIfAborted();
        const expired = credentials as OAuthCredentials;
        const updated: unknown = await refresh(expired);
        if (
          typeof updated !== "object" ||
          updated === null ||
          Object.getPrototypeOf(updated) !== OAuthCredentials.prototype ||
          (updated as OAuthCredentials).accountId !== expired.accountId
        ) {
          throw new AuthError("Subscription refresh changed account identity");
        }
        const checked = updated as OAuthCredentials;
        if (!fresh(checked)) throw new AuthError("Subscription refresh returned expired credentials");
        providers.set(provider, [selection, checked]);
        this.#write(directory!, [defaultProvider, providers, defaultEmbedding]);
        return checked;
      });
      // Without a refresh the locked section only returns a fresh token or fails: nothing to share.
      if (refresh === undefined) return await locked();
      const key = [this.path, provider, expectedCredentialId].join("\0");
      for (;;) {
        const existing = flights.get(key);
        const signal = this.#signal;
        const stopped = (error: unknown) => signal?.aborted === true && error === signal.reason;
        const outcome = await (existing === undefined ? lead(key, locked, stopped) : joined(existing, signal));
        if ("credentials" in outcome) return outcome.credentials;
        // Never refresh again after a failure: a refresh that timed out may have rotated the
        // token, and reusing the old one can revoke the login.
        if ("error" in outcome) throw outcome.error;
        if (existing === undefined) throw this.#signal!.reason;
        // Only the leader's own stop ended the flight, so the token is still due: start over, and
        // the first joiner back leads the next flight. A stop during the leader's refresh request
        // can't tell whether the server already rotated the token; the next flight sends the saved
        // one.
      }
    } finally {
      if (directory !== null) closeFd(directory.fd);
    }
  }
}

// Version 2 stores named connections; optional keys are written only when set.
const STORE_V2_KEYS = ["version", "connections", "default", "provider_defaults"];
const CONNECTION_KEYS = ["id", "provider", "method", "endpoint", "model", "credentials"];
const OPTIONAL_CONNECTION_KEYS = ["organization", "project"];

/** A saved connection and its secret: `null` for one without a credential. */
type Entry = [SavedConnection, Credentials | null];

/** What a version 2 store holds; an edit changes it in place. */
interface SavedConnections {
  entries: Map<string, Entry>;
  default: string | null;
  providerDefaults: Map<string, string>;
  defaultEmbedding: string | null;
}

/** Return an empty version 2 store. */
function emptyStore(): SavedConnections {
  return { entries: new Map(), default: null, providerDefaults: new Map(), defaultEmbedding: null };
}

/** Return the refusal of the version 1 store at `path`, which this yian doesn't migrate. */
function versionOne(path: string): StorageError {
  return new StorageError(
    `${named("file", path)} holds version 1 logins, which this yian can't read; remove it with ` +
      `\`yian auth --remove --auth-file ${shellQuote(path)}\` and sign in again with \`yian auth <provider>\``,
    { damaged: true },
  );
}

/**
 * Return the connections `text` holds. Throws `versionOne(path)` for a version 1 store, and
 * another error for anything but a version 2 one: unknown keys, an invalid connection, a repeated
 * id, or a default that names no connection or one of another provider.
 */
function parseStoreV2(text: string, path: string): SavedConnections {
  const value = parseJson(text, "plain");
  if (!isRecord(value)) throw new YianTypeError("store");
  if (value["version"] === 1n) throw versionOne(path);
  const embedding = value[EMBEDDING_KEY];
  if (
    value["version"] !== 2n ||
    !hasKeys(value, embedding === undefined ? STORE_V2_KEYS : [...STORE_V2_KEYS, EMBEDDING_KEY])
  ) {
    throw new YianTypeError("store");
  }
  if (embedding !== undefined && typeof embedding !== "string") throw new YianTypeError(EMBEDDING_KEY);
  const connections = value["connections"];
  const pointers = value["provider_defaults"];
  if (!isRecord(connections) || !isRecord(pointers)) throw new YianTypeError("store");
  const saved = emptyStore();
  const ids = new Set<string>();
  for (const [name, entry] of Object.entries(connections)) {
    if (!isRecord(entry)) throw new YianTypeError("entry");
    const optional = OPTIONAL_CONNECTION_KEYS.filter((key) => Object.hasOwn(entry, key));
    // The writer omits unset keys, so a stored null is not canonical.
    if (!hasKeys(entry, [...CONNECTION_KEYS, ...optional]) || optional.some((key) => entry[key] === null)) {
      throw new YianTypeError("entry");
    }
    const stored = entry["credentials"];
    if (isRecord(stored) && stored["residency"] === null) throw new YianTypeError("credentials");
    const credentials = loadCredentials(entry["method"], stored);
    const connection = new SavedConnection({
      name,
      id: entry["id"],
      provider: entry["provider"],
      method: entry["method"],
      endpoint: entry["endpoint"],
      model: entry["model"],
      organization: entry["organization"],
      project: entry["project"],
      headerNames: credentials instanceof ApiKeyCredentials ? credentials.headers.map(([header]) => header) : [],
    });
    if (ids.has(connection.id)) throw new YianTypeError("id");
    ids.add(connection.id);
    saved.entries.set(name, [connection, credentials]);
  }
  const fallback = value["default"];
  if (fallback !== null && (typeof fallback !== "string" || !saved.entries.has(fallback))) {
    throw new YianTypeError("default");
  }
  saved.default = fallback;
  for (const [provider, name] of Object.entries(pointers)) {
    if (typeof name !== "string" || saved.entries.get(name)?.[0].provider !== provider) {
      throw new YianTypeError("provider_defaults");
    }
    saved.providerDefaults.set(provider, name);
  }
  saved.defaultEmbedding = embedding ?? null;
  return saved;
}

/** Return the stored form of `saved`. */
function dumpStoreV2(saved: SavedConnections): Record<string, unknown> {
  const connections = Array.from(saved.entries, ([name, [connection, credentials]]) => {
    const { id, provider, method, endpoint, model, organization, project } = connection;
    const stored = dumpCredentials(credentials);
    if (stored?.["residency"] === null) delete stored["residency"];
    const entry: Record<string, unknown> = { id, provider, method, endpoint, model, credentials: stored };
    if (organization !== null) entry["organization"] = organization;
    if (project !== null) entry["project"] = project;
    return [name, entry];
  });
  const value: Record<string, unknown> = {
    version: 2,
    connections: Object.fromEntries(connections),
    default: saved.default,
    provider_defaults: Object.fromEntries(saved.providerDefaults),
  };
  if (saved.defaultEmbedding !== null) value[EMBEDDING_KEY] = saved.defaultEmbedding;
  return value;
}

/**
 * Whether `connection` with `credentials` is the saved `entry` again, so it keeps its id: the
 * same provider, method, endpoint, organization, project and header names, and for a
 * subscription the same account. The key, header values, tokens and model may differ.
 */
function sameConnection(
  [saved, savedCredentials]: Entry,
  connection: SavedConnection,
  credentials: Credentials | null,
): boolean {
  if (!sameIdentity(saved, connection)) return false;
  if (!(savedCredentials instanceof OAuthCredentials && credentials instanceof OAuthCredentials)) return true;
  return savedCredentials.accountId === credentials.accountId;
}

/**
 * Whether `a` and `b` send the same way: the same provider, method, endpoint, organization,
 * project and header names. Their names, ids and models may differ.
 */
function sameIdentity(a: SavedConnection, b: SavedConnection): boolean {
  const fields = ["provider", "method", "endpoint", "organization", "project"] as const;
  return fields.every((key) => a[key] === b[key]) && a.headerNames.join("\n") === b.headerNames.join("\n");
}

/**
 * Return the fault of the requested name `name`, whose connection `id` `saved` lacks:
 * `changed` when `name` now names another connection, else `missing`.
 */
function gone(saved: SavedConnections, id: string, name: string): ConnectionFault {
  const currentId = saved.entries.get(name)?.[0].id ?? null;
  const code = currentId === null ? "provider.connection_missing" : "provider.connection_changed";
  return new ConnectionFault({ code, connection: name, recordedId: id, currentId });
}

/**
 * Return the entry with `id` in `saved`. Throws the `ConnectionFault` of the requested name `name`
 * when there is none (`gone`), or when its provider can't use it, which only a hand edit makes
 * (`changed`).
 */
function pinned(saved: SavedConnections, id: string, name: string): Entry {
  for (const entry of saved.entries.values()) {
    if (entry[0].id !== id) continue;
    if (isUsableConnection(entry[0])) return entry;
    throw new ConnectionFault({ code: "provider.connection_changed", connection: name, recordedId: id, currentId: id });
  }
  throw gone(saved, id, name);
}

/** Whether two subscriptions hold the same refresh token, compared by digest in constant time. */
function sameRefreshToken(a: OAuthCredentials, b: OAuthCredentials): boolean {
  const digest = (token: string) => createHash("sha256").update(token).digest();
  return timingSafeEqual(digest(a.refreshToken), digest(b.refreshToken));
}

/** Return `name` if it can name a saved connection; throw `checkConnectionName`'s refusal as an `AuthError`. */
function savedName(name: unknown): string {
  try {
    return checkConnectionName(name);
  } catch (error) {
    if (error instanceof RangeError) throw new AuthError(error.message);
    throw error;
  }
}

/** Return the saved entry `name`; throw if there is none. */
function found(saved: SavedConnections, name: string): Entry {
  const entry = saved.entries.get(name);
  if (entry === undefined) {
    throw new AuthError(`There is no connection '${name}'; run \`yian auth\` to list them`);
  }
  return entry;
}

/** Options of a `ConnectionStore`: those of an `AuthStore`. */
export type ConnectionStoreOptions = AuthStoreOptions;

/** What `ConnectionStore.add` saves. */
export interface ConnectionFields {
  provider: string;
  /** The checked secret: an API key with its headers, subscription tokens, or `null` for none. */
  credentials: Credentials | null;
  /** The default model. */
  model: string;
  /** Where calls go; default the provider's (`defaultEndpoint`). Azure's is its resource. */
  endpoint?: string | null;
  /** The OpenAI ids an `openai` API key sends. */
  organization?: string | null;
  project?: string | null;
}

/** A saved connection and its secret, of one read. */
export interface StoredConnection {
  readonly connection: SavedConnection;
  /** `null` for a connection without a credential. */
  readonly credentials: Credentials | null;
}

/** How `ConnectionStore.credentials` reads a connection's secret. */
export interface CredentialsOptions {
  /** The name the caller requested the connection by, which a fault names. */
  name: string;
  /** Return fresh subscription tokens for the expiring `current` ones, of the same account. */
  refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials>;
  /** This call's signal, over the store's: once aborted, the call rejects with its reason, a lock wait included. */
  signal?: AbortSignal;
  /** This call's clock and sleep, over the store's. */
  scheduler?: Scheduler;
}

/** A detached, nonsecret snapshot of a store. */
export interface StoreState {
  /** The saved connections, in file order. */
  readonly connections: readonly SavedConnection[];
  /** The connection used when nothing names one, if any. */
  readonly default: string | null;
  /** Each provider's default connection, by provider. */
  readonly providerDefaults: Readonly<Record<string, string>>;
  /** The saved `provider/model` a new VectorDB memory is made with, if any. */
  readonly defaultEmbedding: string | null;
}

/**
 * Named connections in one private file, `auth.json` version 2: each a nonsecret
 * `SavedConnection` with its secret, plus the store's default connection, each provider's
 * default, and the default embedding model.
 *
 * The file follows `AuthStore`'s private-file rules, at the same path. Reads take no lock and
 * create nothing. Each edit holds the `<path>.lock` file lock only for its read-modify-write,
 * and first removes the temporaries that crashed writes left. A version 1 file is refused, never
 * migrated; `delete` removes it. Names are `checkConnectionName`'s, so the environment's `env:`
 * connections are never saved. Throws `RangeError` if a timing option is out of range.
 */
export class ConnectionStore {
  /** The store file's absolute path. */
  readonly path: string;
  readonly #file: PrivateFile;
  readonly #parse = (text: string) => parseStoreV2(text, this.path);

  constructor(path?: string | null, options: ConnectionStoreOptions = {}) {
    this.#file = new PrivateFile(
      path,
      options,
      (quoted) => `remove it with \`yian auth --remove --auth-file ${quoted}\` and sign in again with \`yian auth <provider>\``,
    );
    this.path = this.#file.path;
  }

  /**
   * Run `change` on the store under the file lock, write what it leaves, and return what it
   * returns. With `create`, a missing folder is made. Without it, a missing folder is an empty
   * store that nothing is written to: only an edit that fails there may leave out `create`.
   */
  async #edit<T>(change: (saved: SavedConnections) => T, create = false): Promise<T> {
    this.#file.signal?.throwIfAborted();
    const directory = this.#file.openDirectory(create);
    if (directory === null) return change(emptyStore());
    try {
      return await this.#file.locked(() => {
        this.#file.sweep(directory);
        const saved = this.#file.load(directory, this.#parse) ?? emptyStore();
        const result = change(saved);
        this.#file.write(directory, dumpStoreV2(saved));
        return result;
      });
    } finally {
      closeFd(directory.fd);
    }
  }

  /** Read a frozen, nonsecret snapshot without creating or changing storage. */
  read(): StoreState {
    const saved = this.#file.snapshot(this.#parse) ?? emptyStore();
    return Object.freeze({
      connections: Object.freeze(Array.from(saved.entries.values(), ([connection]) => connection)),
      default: saved.default,
      // Without a prototype, so a provider's name never reads an inherited property.
      providerDefaults: Object.freeze(Object.assign(Object.create(null), Object.fromEntries(saved.providerDefaults))),
      defaultEmbedding: saved.defaultEmbedding,
    });
  }

  /** The saved connections, in file order. */
  list(): readonly SavedConnection[] {
    return this.read().connections;
  }

  /** The saved connection `name`; `null` if there is none. */
  get(name: string): SavedConnection | null {
    return this.list().find((connection) => connection.name === name) ?? null;
  }

  /** The saved connection with `id`; `null` if there is none. */
  getById(id: string): SavedConnection | null {
    return this.list().find((connection) => connection.id === id) ?? null;
  }

  /**
   * Save `name`, replacing any connection of that name.
   *
   * A replacement keeps the id when it has the same provider, method, endpoint, organization,
   * project and header names and, for a subscription, the same account; then `keyChanged` says
   * whether an API key or a header value changed, which may mean another account. Anything else
   * mints a new id. The connection becomes its provider's default when the provider has none,
   * and the store's when there is none; `makeDefault` makes it both. A connection replaced by
   * another provider's stops being its old provider's default, and none takes its place.
   *
   * @throws AuthError The name, a field or the credential is invalid, the provider can't use the
   *   connection, or storage fails.
   */
  async add(
    name: string,
    fields: ConnectionFields,
    options: { makeDefault?: boolean } = {},
  ): Promise<{ connection: SavedConnection; keptId: boolean; keyChanged: boolean }> {
    const { provider, credentials, model, organization = null, project = null } = fields;
    checkCredentialClass(credentials);
    const method = credentials === null ? "none" : credentials.method;
    const settings = {
      name: savedName(name),
      provider,
      method,
      endpoint: fields.endpoint ?? defaultEndpoint(provider, method),
      model,
      organization,
      project,
      headerNames: credentials instanceof ApiKeyCredentials ? credentials.headers.map(([header]) => header) : [],
    };
    let connection = new SavedConnection({ ...settings, id: `c_${randomBytes(16).toString("hex")}` });
    if (!isUsableConnection(connection)) {
      throw new AuthError("This connection can't be saved: its provider can't use this credential or endpoint");
    }
    return this.#edit((saved) => {
      const previous = saved.entries.get(name);
      let keptId = false;
      let keyChanged = false;
      if (previous !== undefined && sameConnection(previous, connection, credentials)) {
        connection = new SavedConnection({ ...settings, id: previous[0].id });
        keptId = true;
        keyChanged =
          credentials instanceof ApiKeyCredentials &&
          !timingSafeEqual(keyDigest(credentials), keyDigest(previous[1] as ApiKeyCredentials));
      }
      // Set again below when the provider is the same.
      if (previous !== undefined && saved.providerDefaults.get(previous[0].provider) === name) {
        saved.providerDefaults.delete(previous[0].provider);
      }
      saved.entries.set(name, [connection, credentials]);
      if (options.makeDefault || !saved.providerDefaults.has(provider)) saved.providerDefaults.set(provider, name);
      if (options.makeDefault || saved.default === null) saved.default = name;
      return { connection, keptId, keyChanged };
    }, true);
  }

  /**
   * Remove the saved connection `name`, and clear the store's default and its provider's when
   * they name it; return which it cleared. No other connection takes their place.
   *
   * @throws AuthError The name is invalid or saves no connection, or storage fails.
   */
  async remove(name: string): Promise<{ default: boolean; providerDefault: boolean }> {
    savedName(name);
    return this.#edit((saved) => {
      const [{ provider }] = found(saved, name);
      saved.entries.delete(name);
      const cleared = {
        default: saved.default === name,
        providerDefault: saved.providerDefaults.get(provider) === name,
      };
      if (cleared.default) saved.default = null;
      if (cleared.providerDefault) saved.providerDefaults.delete(provider);
      return cleared;
    });
  }

  /**
   * Rename the saved connection `from` to `to`, keeping its id, and move the defaults naming it.
   *
   * @throws AuthError A name is invalid, `from` saves no connection, `to` saves one, or storage
   *   fails.
   */
  async rename(from: string, to: string): Promise<SavedConnection> {
    savedName(from);
    savedName(to);
    return this.#edit((saved) => {
      const [connection, credentials] = found(saved, from);
      if (saved.entries.has(to)) {
        throw new AuthError(`There is already a connection '${to}'; remove it or pick another name`);
      }
      const renamed = new SavedConnection({ ...connection, name: to });
      saved.entries.delete(from);
      saved.entries.set(to, [renamed, credentials]);
      if (saved.default === from) saved.default = to;
      if (saved.providerDefaults.get(renamed.provider) === from) saved.providerDefaults.set(renamed.provider, to);
      return renamed;
    });
  }

  /**
   * Make the saved connection `name` its provider's default and, unless `providerOnly`, the
   * store's.
   *
   * @throws AuthError The name is invalid or saves no connection, or storage fails.
   */
  async setDefault(name: string, options: { providerOnly?: boolean } = {}): Promise<void> {
    savedName(name);
    await this.#edit((saved) => {
      saved.providerDefaults.set(found(saved, name)[0].provider, name);
      if (!options.providerOnly) saved.default = name;
    });
  }

  /**
   * Save `embedding`, a `provider/model` the caller checked, as the model a new VectorDB memory is
   * made with, creating the store if there is none.
   *
   * @throws AuthError Storage fails.
   */
  async setDefaultEmbedding(embedding: string): Promise<void> {
    await this.#edit((saved) => {
      saved.defaultEmbedding = embedding;
    }, true);
  }

  /**
   * Delete the whole store, and the temporaries that crashed writes left, without reading it: the
   * way out of a version 1 or damaged file. Every lock file stays, so a waiter and a newcomer
   * never lock different files. Creates nothing when there is no store.
   *
   * @throws AuthError The folder is not private, the lock wait times out, or storage fails.
   */
  delete(): Promise<void> {
    return this.#file.delete(true);
  }

  /**
   * Return the connection with `id` and its secret: its API key and headers, its subscription
   * tokens, or `null` for one without a credential. Both come from one read, so one connection's
   * secret is never paired with another's endpoint.
   *
   * A key, no credential, or a token valid beyond the refresh margin comes back as stored, read
   * without a lock. An expiring token is refreshed: holding the connection's own lock
   * `<path>.<id>.lock`, this reads again and, unless another caller refreshed meanwhile, calls
   * `refresh(current)`, which must keep the account and return fresh tokens. Only then does it take
   * the file lock, to write them back by id, so a rename is followed; the file lock is never held
   * across a refresh, nor taken before the connection's lock. If the stored refresh token changed
   * meanwhile (a sign-in again to the account), the stored tokens win when fresh; otherwise they
   * are refreshed once more, and a second change fails. `refresh`'s own errors propagate unchanged.
   *
   * Parallel calls in this process for the same store path, id and requested name share one
   * refresh: the first runs it, the others wait for its result or rethrow its error (a failed
   * refresh is not retried). A caller's signal ends only its own wait. If the leader's stops it
   * before its refresh request goes out, the others start over; after that, the server may have
   * rotated the token, so the stop is the refresh's failure, which they share. A refresh that
   * returned is written back whatever the signals say, so rotated tokens are never lost.
   *
   * @throws ConnectionFault No connection has `id` now, its provider can't use it, or it changes
   *   (other than its secret, name or model) during the call: `provider.connection_changed` when
   *   `options.name` now names another connection, else `provider.connection_missing`.
   * @throws AuthError A token expired without a `refresh`, the refresh is refused, or storage
   *   fails (`StorageError`).
   * @throws {RangeError} `options.name` isn't a name a run can request.
   */
  async credentials(id: string, options: CredentialsOptions): Promise<StoredConnection> {
    const { name, refresh } = options;
    checkRequestedName(name);
    const signal = options.signal ?? this.#file.signal;
    const scheduler = options.scheduler ?? this.#file.scheduler;
    signal?.throwIfAborted();
    const fresh = (credentials: Credentials | null) =>
      !(credentials instanceof OAuthCredentials) ||
      credentials.expiresAt * 1000 > scheduler.now() + this.#file.refreshMarginMs;
    const [connection, saved] = pinned(this.#file.snapshot(this.#parse) ?? emptyStore(), id, name);
    if (fresh(saved)) return { connection, credentials: saved };
    // Set just before a refresh request goes out: from then on a stop is a failure, not a restart.
    let sent = false;
    const sending = () => {
      sent = true;
    };
    const locked = () => this.#refreshed(connection, name, { refresh, signal, scheduler, fresh, sending });
    // Without a refresh the locked section only returns a fresh token or fails: nothing to share.
    if (refresh === undefined) return { connection, credentials: await locked() };
    const key = [this.path, id, name].join("\0");
    const stopped = (error: unknown) => !sent && signal?.aborted === true && error === signal.reason;
    for (;;) {
      const existing = flights.get(key);
      const outcome = await (existing === undefined ? lead(key, locked, stopped) : joined(existing, signal));
      // The flight fails unless its tokens' connection still sends as the one its leader read does.
      if ("credentials" in outcome) return { connection, credentials: outcome.credentials };
      // Never refresh again after a failure: a refresh that timed out may have rotated the token,
      // and reusing the old one can revoke the sign-in.
      if ("error" in outcome) throw outcome.error;
      if (existing === undefined) throw signal!.reason;
      // Only the leader's own stop ended the flight, so the token is still due: start over.
    }
  }

  /**
   * Refresh the expiring subscription `first`, the connection `credentials` read, under its own
   * lock; see `credentials`.
   */
  async #refreshed(
    first: SavedConnection,
    name: string,
    options: Pick<CredentialsOptions, "refresh" | "signal"> & {
      scheduler: Scheduler;
      fresh: (credentials: Credentials | null) => boolean;
      sending: () => void;
    },
  ): Promise<Credentials> {
    const { refresh, signal, scheduler, fresh, sending } = options;
    const directory = this.#file.openDirectory();
    // The folder went since the first read, and the connection with it.
    if (directory === null) throw gone(emptyStore(), first.id, name);
    const load = () => this.#file.load(directory!, this.#parse) ?? emptyStore();
    // The entry with the id in `saved`, refusing any change of how the connection sends.
    const check = (saved: SavedConnections): Entry => {
      const entry = pinned(saved, first.id, name);
      if (sameIdentity(entry[0], first)) return entry;
      throw new ConnectionFault({
        code: "provider.connection_changed",
        connection: name,
        recordedId: first.id,
        currentId: first.id,
      });
    };
    try {
      return await this.#file.locked(
        async () => {
          let current = check(load())[1];
          if (fresh(current)) return current!;
          if (refresh === undefined) throw new AuthError("Subscription credentials expired; sign in again");
          for (let retried = false; ; retried = true) {
            const expired = current as OAuthCredentials;
            signal?.throwIfAborted();
            sending();
            const updated: unknown = await refresh(expired);
            if (
              typeof updated !== "object" ||
              updated === null ||
              Object.getPrototypeOf(updated) !== OAuthCredentials.prototype ||
              (updated as OAuthCredentials).accountId !== expired.accountId
            ) {
              throw new AuthError("Subscription refresh changed account identity");
            }
            const checked = updated as OAuthCredentials;
            if (!fresh(checked)) throw new AuthError("Subscription refresh returned expired credentials");
            // The write-back alone holds the file lock, after the connection's lock. It runs with no
            // signal: the server may have rotated the token, so the new one must not be dropped.
            const kept = await this.#file.locked(
              () => {
                const saved = load();
                const [connection, stored] = check(saved);
                if (!sameRefreshToken(stored as OAuthCredentials, expired)) return stored as OAuthCredentials;
                saved.entries.set(connection.name, [connection, checked]);
                this.#file.write(directory!, dumpStoreV2(saved), null);
                return null;
              },
              { scheduler, signal: null },
            );
            if (kept === null) return checked;
            if (fresh(kept)) return kept;
            if (retried) throw new AuthError("Subscription credentials changed while refreshing; sign in again");
            current = kept;
          }
        },
        { path: `${this.path}.${first.id}.lock`, signal, scheduler },
      );
    } finally {
      closeFd(directory!.fd);
    }
  }

  /**
   * Return the secret strings of the connection with `id`, as stored, without a refresh or a lock:
   * an API key and its header values, subscription tokens (expired or not) and the account id, or
   * nothing for a connection without a credential or no connection, so a caller can scrub them.
   *
   * @throws AuthError Storage fails (`StorageError`).
   */
  secrets(id: string): readonly string[] {
    const saved = this.#file.snapshot(this.#parse) ?? emptyStore();
    for (const [connection, credentials] of saved.entries.values()) {
      if (connection.id === id) return secretStrings(credentials);
    }
    return [];
  }
}
