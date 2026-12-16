/** Private storage of named connections and their secrets, with locked atomic writes and refresh. */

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
  isLocked,
  lockFile,
  realScheduler,
  type Scheduler,
  sqliteErrorCode,
  waitForLock,
} from "../../platform.ts";
import { MODEL_TEXT } from "../../tools/errors.ts";
import { YianRangeError, YianTypeError } from "../../typesys/errors.ts";
import { isRecord } from "../../typesys/index.ts";
import { parseJson } from "../../typesys/json.ts";
import { azureResourceEndpoint, stripTrailingSlashes, SUPPORTED_LLM_PROVIDERS, urlHoldsKey } from "../config.ts";
import { envKeys } from "../api_key_env.ts";
import {
  checkConnectionName,
  checkSavedName,
  holdsKey,
  KEY_IN_API_VERSION,
  KEY_IN_ENDPOINT,
  keyNameError,
} from "../connection_settings.ts";
import { defaultEndpoint, OPENAI_API_ENDPOINT } from "../endpoints.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  type Credentials,
  isUsableConnection,
  OAuthCredentials,
  SavedConnection,
} from "./common.ts";
import { LOCK_TIMEOUT_MS, REFRESH_LIMIT_MS, refreshSaved, refreshSent, watchRefreshes } from "./refreshes.ts";

// Written only when set, so a store without a default embedding model reads as before.
const EMBEDDING_KEY = "default_embedding";
const OAUTH_KEYS = ["access_token", "refresh_token", "expires_at", "account_id"];

const OVERSIZED = "Credential storage exceeds its size limit";

/**
 * How a refresh flight ended: its credentials, the locked section's error, or `stopped` when the
 * leader's own signal aborted it before its refresh request went out, so joiners can start over.
 */
type Outcome = { credentials: Credentials } | { error: unknown } | { stopped: true };

// Refreshes in flight in this process, keyed by store path, connection id and requested name, so
// parallel callers share one refresh and a joiner only receives the connection it pinned.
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

/** Options of a `ConnectionStore`. */
export interface ConnectionStoreOptions {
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
  /** Called as a call starts to wait for the store's lock, which another holder has. */
  onWait?: () => void;
}

/** Whether `value` has exactly the keys `keys`. */
function hasKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

/**
 * An `AuthError` the store's file, folder or lock causes, so logging in again can't fix it but
 * fixing the file can. `damaged` is set when the file's logins can't be read back, so only
 * restoring the file keeps them; not for a file a newer yian wrote, which updating yian reads.
 * `retryable` is set only when a wait for a lock timed out, so trying again later may succeed;
 * anything else needs the file or folder fixed.
 *
 * Its name stays "AuthError". A run it stops records nothing of it and can be resumed; a failed model call
 * an older yian recorded is rebuilt as one. Its message may name the auth file, so a host relaying errors to
 * others checks `isStorageError` first, and a model reads `MODEL_TEXT`'s text instead.
 */
export class StorageError extends AuthError {
  readonly [MODEL_TEXT] = "The host's saved connections can't be read; only the host can fix that";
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

/** How a host's wait for token refreshes ended (`waitForRefreshes`). */
export interface RefreshWait {
  /** `saved`: nothing is lost; `failed`: a new token wasn't saved; `timed_out`: a refresh isn't over yet. */
  readonly status: "saved" | "failed" | "timed_out";
  /** Why the first that `failed` did, safe to show to anyone: it names no token and no path. Else `null`. */
  readonly error: string | null;
}

/**
 * Wait until every token refresh this process has sent, for any store, is over: its new token saved, or failed.
 *
 * A subscription's server may replace the old token as soon as it is asked, so a host that ends its process
 * meanwhile loses the sign-in. Await this before you do, with the runs stopped, so that no refresh follows.
 * Resolves at once when none is out, and after a minute at most, the longest an answer and its save take. Never
 * rejects.
 *
 * @param options.scheduler The clock of that minute; default `realScheduler`.
 */
export async function waitForRefreshes({ scheduler = realScheduler }: { scheduler?: Scheduler } = {}): Promise<RefreshWait> {
  let out = refreshSaved();
  if (out === null) return { status: "saved", error: null };
  const over = new AbortController();
  const limit = scheduler.sleep(REFRESH_LIMIT_MS, over.signal);
  const late = limit.catch(() => {}).then(() => true);
  let failure: unknown;
  for (; out !== null; out = refreshSaved()) {
    const saved = out.then((error) => {
      failure ??= error;
      return false;
    });
    if (await Promise.race([saved, late])) return { status: "timed_out", error: null };
  }
  over.abort();
  return failure === undefined ? { status: "saved", error: null } : { status: "failed", error: refreshFailure(failure) };
}

/**
 * Call `watcher` with `true` as each token refresh this process sends goes out, for any store, and at once when
 * one is out already. Call it with `false` once none is, with `error`: why the first that failed did, as
 * `waitForRefreshes` says it, else `null`. None is out later than `REFRESH_LIMIT_MS` after the last `true`, so a
 * host can ask its supervisor to wait that long before it ends the process. A watcher that throws is skipped.
 *
 * @returns What removes the watcher.
 */
export function onRefreshes(watcher: (out: boolean, error: string | null) => void): () => void {
  return watchRefreshes((out, failure) => watcher(out, failure === undefined ? null : refreshFailure(failure)));
}

/** Why a refresh failed with `error`, with no path, which a storage fault may name, and no text yian didn't write. */
function refreshFailure(error: unknown): string {
  try {
    let text: unknown = typeof error;
    if (error instanceof StorageError) text = error.retryable ? error.message : accessError().message;
    else if (error instanceof AuthError) text = error.message;
    else if (error instanceof Error) text = error.name;
    if (typeof text === "string") return text;
  } catch {
    // An error that throws as it is read.
  }
  return "A token's refresh failed";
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

/** Return the way out of a store at `path` whose logins can't be read: remove it and sign in again. */
function signInAgain(path: string): string {
  const at = `--auth-file ${shellQuote(path)}`;
  return `remove it with \`yian connection remove --all ${at}\` and sign in again with \`yian connection add NAME ${at}\``;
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

/** The disks, as Linux names them, that one machine mounts at a time. */
const OWN_DISKS: readonly string[] = ["ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "zfs"];

/**
 * Return what Linux's table of mounts calls the disk of the folder open as `fd`, or `undefined` if the table leaves
 * it out. `statfs` won't do: of a 9p share, it gives the kind of disk that the machine which shares it has.
 */
function mountKind(fd: number): string | undefined {
  const mount = /^mnt_id:\s*(\d+)$/m.exec(fs.readFileSync(`/proc/self/fdinfo/${fd}`, "utf8"))?.[1];
  const table = fs.readFileSync("/proc/self/mountinfo", "utf8").split("\n");
  // "ID PARENT DEVICE ROOT POINT OPTIONS [TAG ...] - KIND SOURCE OPTIONS". A Btrfs folder's device isn't in it.
  return table.find((line) => line.startsWith(`${mount} `))?.split(" - ")[1]?.split(" ")[0];
}

/**
 * Return a name for the processes that see each other's locks on the files in `folder`, open as `fd`: where two get
 * the same name, a lock that one finds free isn't held by the other. It is `disk` on a disk that one machine mounts
 * at a time, since whatever held a lock there before ended with its boot. On any other disk of Linux, whose locks
 * may not reach the other machines that mount it, it is this boot and the disk's device. `null` where neither shows.
 */
function lockReach(folder: string, fd: number): string | null {
  try {
    const { dev } = fs.statSync(folder);
    if (process.platform === "darwin") {
      const disks = fs.readdirSync("/dev").filter((name) => /^disk[0-9]/.test(name));
      const infos = disks.map((name) => fs.statSync(`/dev/${name}`));
      return infos.some((info) => info.isBlockDevice() && info.rdev === dev) ? "disk" : null;
    }
    if (process.platform !== "linux") return null;
    if (OWN_DISKS.includes(mountKind(fd) ?? "")) return "disk";
    const boot = fs.readFileSync("/proc/sys/kernel/random/boot_id", "utf8").trim();
    return /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(boot) ? `${boot}-${dev}` : null;
  } catch {
    return null;
  }
}

/** Return the name of the lock a sign-in holds in its folder, where its `lockReach` is `reach`. */
function loginLock(reach: string | null): string {
  return `login.${reach ?? "unknown"}.lock`;
}

/**
 * The locks this process holds in its sign-ins' folders. One that nothing refers to would be collected, and
 * collecting it lets go of it, though its caller may have kept only the folder's path.
 */
const heldLogins = new Set<FileLock>();

/** How long after a folder of a sign-in was last touched it counts as left, if its lock can't say. */
const LOGIN_LEFT_MS = 3_600_000;
/** How often a running sign-in touches its folder. */
const LOGIN_TOUCH_MS = 600_000;

/** The private folder of a sign-in, whose lock this process holds (`makeLoginFolder`). */
export interface LoginFolder {
  /** Its absolute path. */
  readonly path: string;
  /**
   * Delete what it holds, let go of its lock and remove it. Again, it deletes what was made there since.
   *
   * @throws The `fs` error of what can't be deleted, such as the login. The lock is free then, so a later
   *   sweep tries again.
   */
  remove(): void;
  [Symbol.dispose](): void;
}

/** A folder that a sign-in made beside a store, as `listLoginFolders` finds it. */
export interface LoginFolderInfo {
  /** Its absolute path. */
  readonly path: string;
  /**
   * `running` while its sign-in holds its lock; `ended` once that lock is free, or, where that shows nothing,
   * an hour after the folder was last touched, which a running sign-in does every ten minutes; `unknown` until then.
   */
  readonly state: "running" | "ended" | "unknown";
}

/**
 * A store's private JSON file: the checked folder and file, reads without a lock, the
 * `<path>.lock` file lock, and atomic writes. Reading a missing file creates nothing. Its `path`
 * and options are `ConnectionStore`'s.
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
  readonly #onWait: (() => void) | undefined;
  // Named after a digest of the file's name, so a sweep never takes another store's temporary in
  // the folder, and a long name leaves room for it.
  readonly #temporary: string;
  /** What the names of sign-ins' folders begin with. */
  readonly #login: string;

  constructor(path: string | null | undefined, options: ConnectionStoreOptions) {
    const {
      env = processEnv,
      scheduler = realScheduler,
      signal,
      lockTimeoutMs = LOCK_TIMEOUT_MS,
      refreshMarginMs = 60_000,
      onWait,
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
    this.#onWait = onWait;
    this.#temporary = `.auth-${createHash("sha256").update(basename(this.path)).digest("hex").slice(0, 16)}-`;
    this.#login = `${this.#temporary}login-`;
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
    return new StorageError(`${named("file", this.path)} ${problem}; restore it, or ${signInAgain(this.path)}`, {
      damaged: true,
    });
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
      lock = await waitForLock(path, {
        private: true,
        timeoutMs: this.#lockTimeoutMs,
        signal,
        scheduler,
        onBusy: this.#onWait,
      });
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

  /** Make the private folder of a sign-in to this store in `directory`, holding only its lock, which this process holds. */
  loginFolder(directory: Directory): LoginFolder {
    const parent = dirname(this.path);
    const path = access(() => fs.mkdtempSync(join(parent, this.#login)));
    const name = loginLock(lockReach(parent, directory.fd));
    let lock: FileLock | undefined;
    try {
      lock = lockFile(join(path, "new.lock"), { private: true });
      // It gets its name once it is held, so one of this name that is free has lost its holder.
      fs.renameSync(join(path, "new.lock"), join(path, name));
    } catch {
      lock?.release();
      try {
        fs.rmSync(path, { recursive: true, force: true });
      } catch {
        // It holds no login, and a later sweep removes it.
      }
      throw accessError();
    }
    const held = lock;
    heldLogins.add(held);
    const touched = setInterval(() => {
      const now = this.scheduler.now() / 1000;
      try {
        fs.utimesSync(path, now, now);
      } catch {
        // Removed meanwhile, as `delete` does.
      }
    }, LOGIN_TOUCH_MS);
    touched.unref();
    const remove = () => {
      clearInterval(touched);
      try {
        // The login goes first, while the folder still reads as a running sign-in's. What a link there names stays.
        const folder = fs.lstatSync(path, { throwIfNoEntry: false })?.isDirectory() === true;
        for (const entry of folder ? fs.readdirSync(path) : []) {
          if (entry !== name) fs.rmSync(join(path, entry), { recursive: true, force: true });
        }
      } finally {
        // Then the lock: NFS keeps a folder that holds an open file.
        held.release();
        heldLogins.delete(held);
      }
      fs.rmSync(path, { recursive: true, force: true });
    };
    return { path, remove, [Symbol.dispose]: remove };
  }

  /**
   * Return the folders that sign-ins to this store made in `directory` (`loginFolder`), by name, with how each
   * stands: only this user's, and never what a link of such a name points to.
   */
  loginFolders(directory: Directory): LoginFolderInfo[] {
    this.checkSameDirectory(directory);
    const parent = dirname(this.path);
    // The whole name `mkdtemp` gives, so no folder of a user's own counts.
    const ours = (name: string) => name.startsWith(this.#login) && /^[A-Za-z0-9]{6}$/.test(name.slice(this.#login.length));
    const names = access(() => fs.readdirSync(parent)).filter(ours).sort(compareCodeUnits);
    const here = names.length > 0 ? lockReach(parent, directory.fd) : null;
    return names.flatMap((name): LoginFolderInfo[] => {
      const path = join(parent, name);
      try {
        const info = fs.lstatSync(path);
        if (!info.isDirectory() || info.uid !== process.getuid!()) return [];
        return [{ path, state: this.#loginState(path, info.mtimeMs, here) }];
      } catch {
        // Gone meanwhile.
        return [];
      }
    });
  }

  /** How the sign-in stands whose folder `path` was touched at `touched`, as a process whose `lockReach` is `here` can tell. */
  #loginState(path: string, touched: number, here: string | null): LoginFolderInfo["state"] {
    try {
      const lock = fs.readdirSync(path).find((name) => /^login\.[0-9a-z-]+\.lock$/.test(name));
      if (lock !== undefined) {
        if (isLocked(join(path, lock))) return "running";
        if (here !== null && lock === loginLock(here)) return "ended";
      }
    } catch {
      // A lock that can't be read shows nothing.
    }
    // One being made, an older yian's, or another machine's, whose lock may not reach this one. A time ahead of now
    // counts as one behind it does, or its key would stay until then. So where two machines share a disk and their
    // clocks are over an hour apart, either way, one can end the other's running sign-in.
    return Math.abs(this.scheduler.now() - touched) >= LOGIN_LEFT_MS ? "ended" : "unknown";
  }

  /**
   * Remove from `directory` the folders of sign-ins to this store that ended (`loginFolders`), or with `all` every
   * one, and return how many went. One that can't go stays.
   */
  sweepLogins(directory: Directory, all = false): number {
    let removed = 0;
    for (const { path, state } of this.loginFolders(directory)) {
      if (!all && state !== "ended") continue;
      try {
        fs.rmSync(path, { recursive: true, force: true });
        removed++;
      } catch {
        // A leftover that can't go stops nothing.
      }
    }
    return removed;
  }

  /**
   * Delete the file under its lock, keeping the lock file, the temporaries that crashed writes
   * left, an older yian's included, and the folders of sign-ins.
   *
   * Creates nothing when neither the file nor its lock file exists. A symbolic link at the path
   * is removed, never followed.
   */
  async delete(): Promise<DeletedStore> {
    this.signal?.throwIfAborted();
    const directory = this.openDirectory();
    if (directory === null) return { removed: null, signIns: 0 };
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
      // Without the store's lock, which a sign-in doesn't hold either.
      const signIns = this.sweepLogins(directory, true);
      if (!exists(this.path) && !exists(`${this.path}.lock`)) {
        // Missing files in a swapped-in directory say nothing about the checked one.
        this.checkSameDirectory(directory);
        return { removed: null, signIns };
      }
      // Unlinking the lock file would let a waiter and a newcomer lock different files, so only
      // the store goes.
      return await this.locked(() => {
        this.sweep(directory, true);
        // The unlink goes by path, not through the checked directory's descriptor, so check the
        // path still names that directory, as `write` does.
        this.checkSameDirectory(directory);
        let link: boolean;
        try {
          link = fs.lstatSync(this.path).isSymbolicLink();
          fs.unlinkSync(this.path);
        } catch (error) {
          if (isMissing(error)) return { removed: null, signIns };
          throw accessError();
        }
        access(() => fs.fsyncSync(directory.fd));
        return { removed: link ? "link" : "file", signIns };
      });
    } finally {
      closeFd(directory.fd);
    }
  }
}

// Optional keys are written only when set.
const STORE_KEYS = ["version", "connections", "default", "provider_defaults"];
const CONNECTION_KEYS = ["id", "provider", "method", "endpoint", "model", "credentials"];
const OPTIONAL_CONNECTION_KEYS = ["organization", "project", "api_version"];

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
    `${named("file", path)} holds version 1 logins, which this yian can't read; ${signInAgain(path)}`,
    { damaged: true },
  );
}

/** Return the refusal of the store at `path`, which a newer yian wrote (`parseStore`). */
function newerStore(path: string): StorageError {
  return new StorageError(`${named("file", path)} was written by a newer yian; update yian to use it`);
}

// The keys each login method's stored credentials may hold.
const CREDENTIAL_KEYS: Readonly<Record<string, readonly string[]>> = {
  api_key: ["api_key", "headers"],
  subscription: [...OAUTH_KEYS, "residency"],
};
// How yian names a key it stores.
const KEY_NAME = /^[a-z][a-z0-9_]*$/;

/**
 * Return `value`, a store's parsed file, without the keys this yian doesn't know at its top level, in a
 * connection or in a known method's credentials, when it holds some and all are named as yian names its keys:
 * what a newer yian may have added. `null` when it holds none, or one of another form, which is damage.
 */
function withoutNewerKeys(value: Record<string, unknown>): Record<string, unknown> | null {
  const dropped: string[] = [];
  const only = (record: Record<string, unknown>, keys: readonly string[]) => {
    const kept: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(record)) {
      if (keys.includes(key)) kept[key] = item;
      else dropped.push(key);
    }
    return kept;
  };
  const known = only(value, [...STORE_KEYS, EMBEDDING_KEY]);
  const connections = known["connections"];
  if (isRecord(connections)) {
    const entries = Object.entries(connections).map(([name, entry]) => {
      if (!isRecord(entry)) return [name, entry];
      const kept = only(entry, [...CONNECTION_KEYS, ...OPTIONAL_CONNECTION_KEYS]);
      const method = String(kept["method"]);
      // An unknown method's credentials are left to the strict read, which refuses them.
      if (isRecord(kept["credentials"]) && Object.hasOwn(CREDENTIAL_KEYS, method)) {
        kept["credentials"] = only(kept["credentials"], CREDENTIAL_KEYS[method]!);
      }
      return [name, kept];
    });
    known["connections"] = Object.fromEntries(entries);
  }
  return dropped.length > 0 && dropped.every((key) => KEY_NAME.test(key)) ? known : null;
}

/** Return the error for a store at `path` that shows an API key in a name, which an earlier yian could save. */
function keyInName(path: string): StorageError {
  return new StorageError(
    `${named("file", path)} has a login whose name is or holds an API key saved there, so every list would show ` +
      `the key; give the login another name in the file, or ${signInAgain(path)}`,
    { damaged: true },
  );
}

/**
 * Return the connections `text` holds. Throws `versionOne(path)` for a version 1 store, and `newerStore(path)`
 * for one a newer yian wrote: a version above 2 that holds its connections, or a version 2 one that reads once
 * the keys this yian doesn't know, all named as yian names its keys, are left out (`withoutNewerKeys`). Else
 * as `readStore` throws.
 */
function parseStore(text: string, path: string): SavedConnections {
  const value = parseJson(text, "plain");
  if (!isRecord(value)) throw new YianTypeError("store");
  const version = value["version"];
  if (version === 1n) throw versionOne(path);
  // A later version may change all else, not that the file is a mapping that holds its connections in one.
  if (typeof version === "bigint" && version > 2n && isRecord(value["connections"])) throw newerStore(path);
  const known = withoutNewerKeys(value);
  if (known === null) return readStore(value, path);
  // A file a newer yian wrote is one this yian reads, but for what that one added.
  readStore(known, path);
  throw newerStore(path);
}

/**
 * Return the connections `value`, a store's parsed file, holds. Throws `keyInName(path)` for one with a key in a
 * name (`namesShowKeys`), and another error for anything but a version 2 one: unknown keys, an invalid
 * connection, a repeated id, or a default that names no connection or one of another provider.
 */
function readStore(value: Record<string, unknown>, path: string): SavedConnections {
  const embedding = value[EMBEDDING_KEY];
  if (
    value["version"] !== 2n ||
    !hasKeys(value, embedding === undefined ? STORE_KEYS : [...STORE_KEYS, EMBEDDING_KEY])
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
      apiVersion: entry["api_version"],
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
  if (namesShowKeys(saved)) throw keyInName(path);
  return saved;
}

/** Return the stored form of `saved`. */
function dumpStore(saved: SavedConnections): Record<string, unknown> {
  const connections = Array.from(saved.entries, ([name, [connection, credentials]]) => {
    const { id, provider, method, endpoint, model, organization, project, apiVersion } = connection;
    const stored = dumpCredentials(credentials);
    if (stored?.["residency"] === null) delete stored["residency"];
    const entry: Record<string, unknown> = { id, provider, method, endpoint, model, credentials: stored };
    if (organization !== null) entry["organization"] = organization;
    if (project !== null) entry["project"] = project;
    if (apiVersion !== null) entry["api_version"] = apiVersion;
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
 * Whether `a` and `b` send the same way: the same provider, method, endpoint (`calledEndpoint`),
 * organization, project and header names. Their names, ids, models and API versions may differ: a
 * version changes a request's shape, not where its key goes.
 */
function sameIdentity(a: SavedConnection, b: SavedConnection): boolean {
  const fields = ["provider", "method", "organization", "project"] as const;
  return (
    fields.every((key) => a[key] === b[key]) &&
    calledEndpoint(a) === calledEndpoint(b) &&
    a.headerNames.join("\n") === b.headerNames.join("\n")
  );
}

/**
 * Return where calls of `provider` to `endpoint` go, the same however the endpoint is written: the case of the scheme
 * and host, the scheme's own port, slashes at the end and Azure's OpenAI suffix don't count.
 */
export function calledEndpoint({ provider, endpoint }: Pick<SavedConnection, "provider" | "endpoint">): string {
  // As a call does: the route drops those from the endpoint as written, and only then is it parsed.
  const base = `${provider === "azure" ? azureResourceEndpoint(endpoint) : stripTrailingSlashes(endpoint)}/`;
  return URL.canParse(base) ? new URL(base).href : base;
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

/** Return `name` if a connection can be saved as it; throw `checkConnectionName`'s refusal as an `AuthError`. */
const newName = (name: unknown) => checkedName(name, checkConnectionName);

/** Return `name` if a saved connection can have it; throw `checkSavedName`'s refusal as an `AuthError`. */
const savedName = (name: unknown) => checkedName(name, checkSavedName);

function checkedName(name: unknown, check: (name: unknown) => string): string {
  try {
    return check(name);
  } catch (error) {
    if (error instanceof RangeError) throw new AuthError(error.message);
    throw error;
  }
}

/** The refusal of a name that has a connection already. */
export function takenName(name: string): string {
  return `There is a connection '${name}' already`;
}

/** Throw if `name` is the API key saved under it, however short, or holds it (`holdsKey`), since names show in logs. */
function checkNameHidesNoKey(name: string, credentials: Credentials | null): void {
  if (!(credentials instanceof ApiKeyCredentials)) return;
  if (name !== credentials.apiKey && !holdsKey(name, [credentials.apiKey])) return;
  throw new AuthError("A connection's name can't hold its API key; pick another name");
}

/** Return the API key credentials in `saved`. */
function keysIn(saved: SavedConnections): ApiKeyCredentials[] {
  return Array.from(saved.entries.values()).flatMap(([, secret]) => (secret instanceof ApiKeyCredentials ? [secret] : []));
}

/** Whether a name in `saved` is or holds one of its API keys (`holdsKey`). */
function namesShowKeys(saved: SavedConnections): boolean {
  const keys = keysIn(saved).map(({ apiKey }) => apiKey);
  return Array.from(saved.entries.keys()).some((name) => holdsKey(name, keys));
}

/** Throw if `saved` is another provider's, so a connection of `provider` can't replace it. */
export function checkReplaces(saved: SavedConnection, provider: string): void {
  if (saved.provider === provider) return;
  throw new AuthError(
    `'${saved.name}' is a connection of ${saved.provider}; remove it first, or save this one under another name`,
  );
}

/**
 * Make a private folder beside the file of `store`, for a store that holds a login until it is checked and copied
 * to `store` (`addFrom`). Until its `remove`, which the caller calls, or this process ends, however it ends, the
 * folder's lock says that the sign-in runs. First the folders of sign-ins to `store` that ended are removed, as
 * `removeEndedLoginFolders` does.
 *
 * Never open the lock, the folder's one file: closing it again would let go of it.
 *
 * @throws AuthError The folder of `store` isn't private, or storage fails.
 */
export function makeLoginFolder(store: ConnectionStore): LoginFolder {
  const file = new PrivateFile(store.path, {});
  const directory = file.openDirectory(true)!;
  try {
    file.sweepLogins(directory);
    return file.loginFolder(directory);
  } finally {
    closeFd(directory.fd);
  }
}

/**
 * List the folders that sign-ins to `store` made beside its file (`makeLoginFolder`), by name, each with whether
 * its sign-in still runs; never what one holds. Changes nothing.
 *
 * @throws AuthError The folder of `store` isn't private, or storage fails.
 */
export function listLoginFolders(store: ConnectionStore): readonly LoginFolderInfo[] {
  return besideStore(store, [], (file, directory) => file.loginFolders(directory));
}

/**
 * Remove the folders beside the file of `store` that `listLoginFolders` calls `ended`, each with the login a killed
 * sign-in may have left in it, and return how many went; one that can't be removed stays. Every sign-in and every
 * edit of `store` does the same; a host that starts may do neither.
 *
 * @throws AuthError The folder of `store` isn't private, or storage fails.
 */
export function removeEndedLoginFolders(store: ConnectionStore): number {
  return besideStore(store, 0, (file, directory) => file.sweepLogins(directory));
}

/** Return what `body` returns for the file of `store` in its checked folder, or `none` when there is no folder. */
function besideStore<T>(store: ConnectionStore, none: T, body: (file: PrivateFile, directory: Directory) => T): T {
  const file = new PrivateFile(store.path, {});
  const directory = file.openDirectory();
  if (directory === null) return none;
  try {
    return body(file, directory);
  } finally {
    closeFd(directory.fd);
  }
}

/** What `ConnectionStore.delete` deleted. */
export interface DeletedStore {
  /** What was at the store's path: the file, a symbolic link, whose file stays, or `null` for nothing. */
  readonly removed: "file" | "link" | null;
  /** How many sign-ins left a folder beside it (`makeLoginFolder`), or were still under way. */
  readonly signIns: number;
}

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
  /** The API version an `azure` connection's calls send; none reads `OPENAI_API_VERSION` at each call. */
  apiVersion?: string | null;
}

/** What `ConnectionStore.add` saved. */
export interface AddedConnection {
  readonly connection: SavedConnection;
  /** The connection of that name it replaced, if any. */
  readonly replaced: SavedConnection | null;
  /** Whether it has the replaced connection's id. */
  readonly keptId: boolean;
  /** Whether it kept the id with another API key or header value, which may mean another account. */
  readonly keyChanged: boolean;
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
  /**
   * Return fresh subscription tokens for the expiring `current` ones, of the same account. Let it
   * finish whatever `signal` says: the server may already have replaced the saved token.
   */
  refresh?: (current: OAuthCredentials) => OAuthCredentials | Promise<OAuthCredentials>;
  /**
   * This call's signal, over the store's: once aborted, the call rejects with its reason, a lock wait
   * included, but a `refresh` it has begun is awaited and saved.
   */
  signal?: AbortSignal;
  /** This call's clock and sleep, over the store's. */
  scheduler?: Scheduler;
}

/** Whether the store files at `a` and `b`, absolute paths, are one file, whatever links lead to their folders. */
export function sameStoreFile(a: string, b: string): boolean {
  // The file and its folder are never links themselves (`ConnectionStore`).
  const real = (path: string) => join(fs.realpathSync(dirname(path)), basename(path));
  try {
    return a === b || real(a) === real(b);
  } catch {
    // A folder that isn't there holds no store.
    return false;
  }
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
 * The file and its folder must be private to their owner and not symbolic links. The path is
 * `path`, else `YIAN_AUTH_FILE`, else `<XDG_CONFIG_HOME or ~/.config>/yian/auth.json`, with `~` and
 * a leading `~/` expanded from `HOME` (or the account's home directory) and made absolute. The
 * store is POSIX-only. Reads take no lock and create nothing. Each edit holds the `<path>.lock`
 * file lock only for its read-modify-write, and first removes the temporaries that crashed writes
 * left. A version 1 file is refused, never migrated; `delete` removes it. New names are
 * `checkConnectionName`'s, so the environment's `env:` connections are never saved. Throws
 * `RangeError` if a timing option is out of range.
 */
export class ConnectionStore {
  /** The store file's absolute path. */
  readonly path: string;
  readonly #file: PrivateFile;
  readonly #env: Env;
  readonly #parse = (text: string) => parseStore(text, this.path);

  constructor(path?: string | null, options: ConnectionStoreOptions = {}) {
    this.#file = new PrivateFile(path, options);
    this.path = this.#file.path;
    this.#env = options.env ?? processEnv;
  }

  /**
   * Whether `name`, which no connection here has, is or holds a secret (`holdsKey`): a key or a header value
   * saved here, or a key the environment's key variables set; `false` for a connection's name. A message or a
   * log never shows such a name, though `checkConnectionName` takes it.
   *
   * @throws AuthError Storage fails (`StorageError`).
   */
  showsKey(name: string): boolean {
    return this.#showsKey(this.#file.snapshot(this.#parse) ?? emptyStore(), name);
  }

  #showsKey(saved: SavedConnections, name: string): boolean {
    return !saved.entries.has(name) && holdsKey(name, this.#secrets(saved));
  }

  /** The API keys and header values in `saved`, and the keys in the environment's key variables. */
  #secrets(saved: SavedConnections): string[] {
    const values = keysIn(saved).flatMap(({ headers }) => headers.map(([, value]) => value));
    return [...this.#keys(saved), ...values];
  }

  /**
   * Whether `endpoint` holds a key saved here, or one the environment's key variables set (`urlHoldsKey`). Run
   * logs record endpoints. A header's value, such as a team's name, may be part of one.
   *
   * @throws AuthError Storage fails (`StorageError`).
   */
  endpointShowsKey(endpoint: string): boolean {
    return urlHoldsKey(endpoint, this.#keys(this.#file.snapshot(this.#parse) ?? emptyStore()));
  }

  /** The API keys in `saved` and in the environment's key variables. */
  #keys(saved: SavedConnections): string[] {
    return [...envKeys(this.#env), ...keysIn(saved).map(({ apiKey }) => apiKey)];
  }

  /** Throw if `name` is or holds a key and is no connection's in `saved` (`showsKey`). */
  #checkNotKey(saved: SavedConnections, name: string): void {
    if (this.#showsKey(saved, name)) throw new AuthError(keyNameError().message);
  }

  /** Return the entry `name` of `saved`, read from this store; throw if there is none. */
  #found(saved: SavedConnections, name: string): Entry {
    const entry = saved.entries.get(name);
    if (entry !== undefined) return entry;
    this.#checkNotKey(saved, newName(name));
    // Without the store's path, which only a storage error names.
    throw new AuthError(`There is no connection '${name}'`);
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
        // Those of killed sign-ins, so a login never checked doesn't stay beside the saved ones.
        this.#file.sweepLogins(directory);
        const saved = this.#file.load(directory, this.#parse) ?? emptyStore();
        const result = change(saved);
        this.#file.write(directory, dumpStore(saved));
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

  /**
   * The saved connection `name`.
   *
   * @throws AuthError The name is invalid or saves no connection, or storage fails.
   */
  require(name: string): SavedConnection {
    savedName(name);
    return this.#found(this.#file.snapshot(this.#parse) ?? emptyStore(), name)[0];
  }

  /** The saved connection with `id`; `null` if there is none. */
  getById(id: string): SavedConnection | null {
    return this.list().find((connection) => connection.id === id) ?? null;
  }

  /**
   * Save `name`, replacing the same provider's connection of that name; another provider's is refused,
   * as its secret would be lost.
   *
   * A replacement keeps the id when it has the same provider, method, endpoint, organization,
   * project and header names and, for a subscription, the same account, whatever its model or API
   * version. It then also keeps the endpoint as it was written, which a run may have recorded. Anything
   * else mints a new id. The
   * connection becomes its provider's default when the provider has none, and the store's when
   * there is none; `makeDefault` makes it both. With `replace: false`, a name that has a connection is
   * refused, as found under the file's lock.
   *
   * @throws AuthError The name, a field or the credential is invalid, the provider can't use the
   *   connection, the name is or holds a key (`showsKey`) or is another provider's, or is taken and
   *   `replace` is false, the endpoint holds a key (`endpointShowsKey`), the API version a key or a header
   *   value yian has, another connection's name or endpoint shows this key, its API version this key or a
   *   header value of it, or storage fails.
   */
  async add(
    name: string,
    fields: ConnectionFields,
    options: { makeDefault?: boolean; replace?: boolean } = {},
  ): Promise<AddedConnection> {
    const { provider, credentials, model, organization = null, project = null, apiVersion = null } = fields;
    checkCredentialClass(credentials);
    const method = credentials === null ? "none" : credentials.method;
    const settings = {
      name: newName(name),
      provider,
      method,
      endpoint: fields.endpoint ?? defaultEndpoint(provider, method),
      model,
      organization,
      project,
      apiVersion,
      headerNames: credentials instanceof ApiKeyCredentials ? credentials.headers.map(([header]) => header) : [],
    };
    let connection = new SavedConnection({ ...settings, id: `c_${randomBytes(16).toString("hex")}` });
    if (!isUsableConnection(connection)) {
      throw new AuthError("This connection can't be saved: its provider can't use this credential or endpoint");
    }
    checkNameHidesNoKey(name, credentials);
    return this.#edit((saved) => {
      const previous = saved.entries.get(name);
      let keptId = false;
      let keyChanged = false;
      if (previous !== undefined && options.replace === false) throw new AuthError(takenName(name));
      if (previous !== undefined) checkReplaces(previous[0], provider);
      this.#checkNotKey(saved, name);
      if (previous !== undefined && sameConnection(previous, connection, credentials)) {
        connection = new SavedConnection({ ...settings, endpoint: previous[0].endpoint, id: previous[0].id });
        keptId = true;
        keyChanged =
          credentials instanceof ApiKeyCredentials &&
          !timingSafeEqual(keyDigest(credentials), keyDigest(previous[1] as ApiKeyCredentials));
      }
      saved.entries.set(name, [connection, credentials]);
      if (urlHoldsKey(connection.endpoint, this.#keys(saved))) throw new AuthError(KEY_IN_ENDPOINT);
      if (connection.apiVersion !== null && holdsKey(connection.apiVersion, this.#secrets(saved))) {
        throw new AuthError(KEY_IN_API_VERSION);
      }
      const added = credentials instanceof ApiKeyCredentials ? [credentials.apiKey] : [];
      if (namesShowKeys(saved) || Array.from(saved.entries.values()).some(([each]) => urlHoldsKey(each.endpoint, added))) {
        throw new AuthError(
          "Another connection's name or endpoint is or holds this API key, and run logs show both; change that one first",
        );
      }
      const values = credentials instanceof ApiKeyCredentials ? credentials.headers.map(([, value]) => value) : [];
      const versions = Array.from(saved.entries.values(), ([each]) => each.apiVersion);
      if (versions.some((version) => version !== null && holdsKey(version, [...added, ...values]))) {
        throw new AuthError(
          "Another connection's API version is or holds this API key or a header value of it, as list shows it; change " +
            "that one first",
        );
      }
      if (options.makeDefault || !saved.providerDefaults.has(provider)) saved.providerDefaults.set(provider, name);
      if (options.makeDefault || saved.default === null) saved.default = name;
      return { connection, replaced: previous?.[0] ?? null, keptId, keyChanged };
    }, true);
  }

  /**
   * Copy the connection `name` of the store `other` here, as `options.as` or under its own name: how
   * a connection checked in a store of its own, at a private temporary path, is saved. It is added as
   * `add` adds one, so its id is minted or kept by this store's rules, not `other`'s.
   *
   * The entry and its secret are read holding the connection's own lock in `other`, as a refresh
   * does: this waits for one in progress, in any process, and copies the tokens it wrote. Where the
   * refreshing process died, the lock is free and the stored tokens are copied; if the server had
   * already rotated them, the next refresh says to sign in again. `other` is left as it was, so stop
   * using a subscription's copy there: a refresh by either store ends the other's login.
   *
   * A signal of either store ends the wait. `replace` is `add`'s.
   *
   * @throws AuthError `other` has no connection `name`, it was removed or replaced there during the
   *   wait, or as `add` throws.
   * @throws {TypeError} `other` isn't a `ConnectionStore`.
   * @throws {RangeError} `other` is this store, whatever links lead to its folder.
   */
  async addFrom(
    other: ConnectionStore,
    name: string,
    options: { as?: string; makeDefault?: boolean; replace?: boolean } = {},
  ): Promise<AddedConnection> {
    if (!(other instanceof ConnectionStore)) throw new YianTypeError("addFrom takes the ConnectionStore to copy from");
    if (sameStoreFile(other.path, this.path)) {
      throw new YianRangeError("addFrom copies a connection of another store; `rename` gives this one's another name");
    }
    const { as = name, makeDefault, replace } = options;
    savedName(name);
    newName(as);
    const source = other.#file;
    const signals = [this.#file.signal, source.signal].filter((signal) => signal !== undefined);
    const signal = AbortSignal.any(signals);
    signal.throwIfAborted();
    const read = () => source.snapshot(other.#parse) ?? emptyStore();
    const [{ id }] = other.#found(read(), name);
    const copied = () => {
      const { entries } = read();
      for (const entry of entries.values()) if (entry[0].id === id) return entry;
      throw new AuthError(
        `Connection '${name}' was ${entries.has(name) ? "replaced" : "removed"} in the other store while it was ` +
          "being copied, so nothing was saved here; sign in again",
      );
    };
    const lock = { path: `${other.path}.${id}.lock`, signal };
    const [{ provider, model, endpoint, organization, project, apiVersion }, credentials] = await source.locked(copied, lock);
    const fields = { provider, credentials, model, endpoint, organization, project, apiVersion };
    return this.add(as, fields, { makeDefault, replace });
  }

  /**
   * Remove the saved connection `name`, and clear the store's default and its provider's when
   * they name it; return the connection and which it cleared. No other saved one takes their
   * place, so a call that names only the provider gets the environment's connection, if any.
   *
   * @throws AuthError The name is invalid or saves no connection, or storage fails.
   */
  async remove(name: string): Promise<{ connection: SavedConnection; default: boolean; providerDefault: boolean }> {
    savedName(name);
    return this.#edit((saved) => {
      const [connection] = this.#found(saved, name);
      const { provider } = connection;
      saved.entries.delete(name);
      const cleared = {
        connection,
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
   * @throws AuthError A name is invalid, `from` saves no connection, `to` saves one or is or holds a
   *   key (`showsKey`), or storage fails.
   */
  async rename(from: string, to: string): Promise<SavedConnection> {
    savedName(from);
    newName(to);
    return this.#edit((saved) => {
      const [connection, credentials] = this.#found(saved, from);
      if (from === to) throw new AuthError(`The connection '${to}' already has that name`);
      if (saved.entries.has(to)) {
        throw new AuthError(`There is already a connection '${to}'; remove it or pick another name`);
      }
      checkNameHidesNoKey(to, credentials);
      this.#checkNotKey(saved, to);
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
   * store's; return it.
   *
   * @throws AuthError The name is invalid or saves no connection, or storage fails.
   */
  async setDefault(name: string, options: { providerOnly?: boolean } = {}): Promise<SavedConnection> {
    savedName(name);
    return this.#edit((saved) => {
      const [connection] = this.#found(saved, name);
      saved.providerDefaults.set(connection.provider, name);
      if (!options.providerOnly) saved.default = name;
      return connection;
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
   * Delete the whole store, the temporaries that crashed writes left, and any login a sign-in, running
   * or not, holds beside it, without reading them: the way out of a version 1 or damaged file.
   * Every lock file stays, so a waiter and a newcomer never lock different files. Creates nothing
   * when there is no store.
   *
   * @throws AuthError The folder is not private, the lock wait times out, or storage fails.
   */
  delete(): Promise<DeletedStore> {
    return this.#file.delete();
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
   * @throws {RangeError} `options.name` isn't a name a saved connection can have.
   */
  async credentials(id: string, options: CredentialsOptions): Promise<StoredConnection> {
    const { name, refresh } = options;
    checkSavedName(name);
    const signal = options.signal ?? this.#file.signal;
    const scheduler = options.scheduler ?? this.#file.scheduler;
    signal?.throwIfAborted();
    const fresh = (credentials: Credentials | null) =>
      !(credentials instanceof OAuthCredentials) ||
      credentials.expiresAt * 1000 > scheduler.now() + this.#file.refreshMarginMs;
    const [connection, saved] = pinned(this.#file.snapshot(this.#parse) ?? emptyStore(), id, name);
    if (fresh(saved)) return { connection, credentials: saved };
    // Set just before a refresh request goes out: from then on a stop is a failure, not a restart.
    let sent: ((error?: unknown) => void) | null = null;
    // Each request counts, a retry's too: the new one before the last is over, so none is out uncounted.
    const sending = () => {
      const previous = sent;
      sent = refreshSent();
      previous?.();
    };
    const locked = async () => {
      try {
        const kept = await this.#refreshed(connection, name, { refresh, signal, scheduler, fresh, sending });
        sent?.();
        return kept;
      } catch (error) {
        sent?.(error);
        throw error;
      }
    };
    // Without a refresh the locked section only returns a fresh token or fails: nothing to share.
    if (refresh === undefined) return { connection, credentials: await locked() };
    const key = [this.path, id, name].join("\0");
    const stopped = (error: unknown) => sent === null && signal?.aborted === true && error === signal.reason;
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
                this.#file.write(directory!, dumpStore(saved), null);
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
   * Return every secret string of the connection with `id`, as stored, without a refresh or a lock, in
   * no set order: an API key and its header values, or a subscription's tokens (expired or not) and
   * account id; nothing for a connection without a credential or no connection. A caller can scrub them.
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
