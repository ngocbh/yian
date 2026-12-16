/**
 * The start-up steps `yian run` and `yian chat` share before a run begins: reading and loading
 * the flow file (`readFlowText`, also for `--inputs`), with `yian run`'s fill flags; the
 * `--connection`/`--provider`/`--model` layer; the key preflight (`ensureProviderKeys` over the connections
 * `agentConnections` finds); and a fresh run's log path under `defaultRunsDir`.
 *
 * Knows about: compose, the run boundary's input and LLM-cascade helpers, connections and saved
 * logins, run ids, the platform's home and folder helpers, the CLI's rendering and key prompt.
 */

import { chmodSync, existsSync, mkdirSync, realpathSync, statSync } from "node:fs";
import { stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import { isDeepStrictEqual } from "node:util";

import { knownCallTimeRequests } from "../compile/llm_cascade.ts";
import { copyGraph } from "../compile/model.ts";
import type { ComposedFlow } from "../compose/build/pipeline.ts";
import { LoadError } from "../compose/helpers/errors.ts";
import { loadFlow, type LoadOptions, type TemplateHole, type TemplateReport } from "../compose/loader.ts";
import { hostFills } from "../compose/host_layer.ts";
import { isPlainId, PLAIN_ID_RULE } from "../compose/template.ts";
import { current, type Env, withEnv } from "../defaults.ts";
import { Diagnostic, reprText } from "../diagnostics.ts";
import { AuthError, ConnectionStore } from "../llm_clients/auth/index.ts";
import {
  type Connection,
  connectionCredentials,
  connectionRecord,
  connectionUnavailable,
  connectionView,
  defaultsView,
  resolveRequested,
} from "../llm_clients/connection.ts";
import { checkRequestedName } from "../llm_clients/connection_settings.ts";
import { coerceInputs } from "../nodes/binding.ts";
import {
  homeDir,
  isSystemError,
  readRegularFile,
  type RegularFileHead,
  resolvedPath,
  syncFolder,
} from "../platform.ts";
import { hostInputs, libraryRunMessage, runLogPath, runStartLlm } from "../run.ts";
import { defaultRunId } from "../typesys/seeding.ts";
import { printStyled, renderDiagnostic, writeEngineTrace } from "./render.ts";
import { type CliIo, ensureEnvKey, MissingKeyError, type PromptContext, UsageError } from "./utils.ts";

/** The fill flags of `yian run`: `--fill` pairs, `--fill-file` and `--fill-id`. */
export interface CliFills {
  readonly fill?: readonly string[] | undefined;
  readonly fillFile?: string | undefined;
  readonly fillId?: string | undefined;
}

/** No fill flags. */
export const NO_FILLS: CliFills = {};

/**
 * Return the `k=v` pairs of the repeatable `flag` (`--input`, `--fill`) as text by name: the name
 * stripped, the value everything after the first `=`, taken as given. A later pair wins over an
 * earlier one of the same name; with `unique`, a name given twice is refused.
 *
 * @throws {UsageError} For a pair without `=`, or with `unique`, a name given twice.
 */
export function parseKv(pairs: readonly string[], flag = "--input", { unique = false } = {}): Record<string, string> {
  // A null prototype, so a name `__proto__` is an ordinary key.
  const out: Record<string, string> = Object.create(null);
  for (const pair of pairs) {
    const at = pair.indexOf("=");
    if (at === -1) throw new UsageError(`Invalid value: ${flag} must be k=v (got ${reprText(pair)})`);
    const name = pair.slice(0, at).trim();
    if (unique && Object.hasOwn(out, name)) {
      throw new UsageError(`Invalid value: ${flag} gives ${reprText(name)} twice`);
    }
    out[name] = pair.slice(at + 1);
  }
  return out;
}

/**
 * Refuse a `--fill` that isn't `k=v` or names a hole twice, a `--fill-id` that isn't a plain id,
 * and a fresh run's `--fill-id` with no fill, before anything loads. A resume refuses `--fill` and
 * `--fill-file` (`validateRunLogOptions`) and checks `--fill-id` against the log.
 *
 * @throws {UsageError} For any of them, naming the flag.
 */
export function validateFillOptions(options: CliFills & { resume?: string | undefined }): void {
  const { fill = [], fillFile, fillId, resume } = options;
  checkFillId(fillId);
  if (resume !== undefined) return;
  parseKv(fill, "--fill", { unique: true });
  if (fillId !== undefined && fill.length === 0 && fillFile === undefined) {
    throw new UsageError("Invalid value: --fill-id names a filled flow; give --fill or --fill-file too");
  }
}

/**
 * Refuse a `--fill-id` that isn't a plain id (`isPlainId`), naming the flag.
 *
 * @throws {UsageError} For such an id.
 */
export function checkFillId(fillId: string | undefined): void {
  if (fillId !== undefined && !isPlainId(fillId)) {
    throw new UsageError(`Invalid value for --fill-id: ${reprText(fillId)} isn't a plain id: ${PLAIN_ID_RULE}`);
  }
}

/**
 * Return `loadFlow`'s fill options for the flags: `--fill` as text by name, `--fill-file`'s text
 * labelled with its path as given, and `--fill-id`. The file is read as an `!include`'s is: a
 * regular file, never waited on, of at most `YIAN_MAX_INCLUDE_BYTES` (read under `env`), as
 * UTF-8 text. Like a filling, it must fill at least one hole.
 *
 * @throws {UsageError} For a `--fill-file` that can't be read, isn't a regular file, is larger than
 *   the cap, isn't UTF-8 text, or fills no hole.
 * @throws {LoadError} For a `--fill-file` that isn't one plain YAML mapping of fills.
 */
export async function fillOptions(fills: CliFills, env: Env): Promise<Pick<LoadOptions, "fill" | "fillText" | "id">> {
  const pairs = fills.fill ?? [];
  let fillText: { text: string; label: string } | null = null;
  const path = fills.fillFile;
  if (path !== undefined) {
    const refused = (why: string) => new UsageError(`Invalid value for --fill-file: ${reprText(path)} ${why}`);
    const limit = withEnv(env, () => current().maxIncludeBytes);
    let head: RegularFileHead | null;
    try {
      head = await readRegularFile(path, limit);
    } catch (error) {
      if (!isSystemError(error)) throw error;
      throw refused(`can't be read (${error.code})`);
    }
    if (head === null) throw refused("is not a regular file");
    if (head.bytes.length > limit) throw refused(`is larger than ${limit} bytes (YIAN_MAX_INCLUDE_BYTES)`);
    try {
      fillText = { text: decodeFlowText(head.bytes, path), label: path };
    } catch (error) {
      if (!(error instanceof NotTextError)) throw error;
      throw refused(`is ${error.reason}`);
    }
    if (hostFills({ fillText }) === null) throw refused("fills no hole; give at least one fill");
  }
  const fill = pairs.length === 0 ? null : parseKv(pairs, "--fill", { unique: true });
  return { fill, fillText, id: fills.fillId ?? null };
}

/**
 * Return why `--fill-id` `fillId` can't resume a run whose recorded flow is `flow`, or null: the
 * resume runs the recorded flow, so the id must be the one it recorded.
 */
export function resumedFillId(fillId: string | undefined, flow: ComposedFlow): string | null {
  const id = flow.compiled.flowId;
  if (fillId === undefined || fillId === id) return null;
  return `--fill-id ${fillId} doesn't match this run's flow id ${id}; leave out --fill-id`;
}

/**
 * Read the flow file at `path` and load it to run it, with the fill flags `fills`, returning the
 * flow; or, for a file that gives no text, a flow that doesn't load or a library, write why to
 * `io.stderr` and return its `Diagnostic` (the command then exits 1). A load error is its located
 * diagnostic; with `engineTrace`, the error's stack follows it, boxed. A library is `run.setup`.
 * The file may be a pipe where `pipes` is set; `text` is what the caller has read of it.
 *
 * @throws {UsageError} As `fillOptions` does.
 * @throws {Error} A system error when the file can't be read, and `signal`'s reason, as `readFlowText` does.
 */
export async function loadFlowFile(
  path: string,
  io: CliIo,
  {
    engineTrace,
    fills = NO_FILLS,
    text: given,
    ...pipe
  }: { engineTrace: boolean; fills?: CliFills; text?: Promise<string> | undefined } & PipeOptions,
): Promise<ComposedFlow | Diagnostic> {
  let text: string;
  try {
    text = await (given ?? readFlowText(path, pipe));
  } catch (error) {
    if (!(error instanceof NotTextError)) throw error;
    const message = `can't read ${path}: ${error.reason}`;
    await printStyled(io, message, "red");
    return new Diagnostic({ code: "compose.load", message });
  }
  let flow: ComposedFlow;
  try {
    flow = await loadFlowAt(path, text, io.env, fills);
  } catch (error) {
    if (!(error instanceof LoadError)) throw error;
    // Where in the `.yaml` the flow broke, not the engine's internals, unless asked for.
    await renderDiagnostic(error.diagnostic, io.stderr, io.env);
    await writeEngineTrace(error, engineTrace, io);
    return error.diagnostic;
  }
  if (flow.library === null) return flow;
  // `runFlow` refuses it too, but only after the command has printed its banner and log.
  const message = libraryRunMessage(flow);
  await printStyled(io, message, "red");
  return new Diagnostic({ code: "run.setup", message });
}

/**
 * Load `text`, the flow file at `path`, as `yian run` loads it (`flowFileOptions`), filled by `fills`.
 *
 * @throws {LoadError} For a flow that doesn't load.
 * @throws {UsageError} As `fillOptions` does.
 * @throws {Error} A system error when `path` can't be resolved.
 */
export async function loadFlowAt(
  path: string,
  text: string,
  env: Env,
  fills: CliFills = NO_FILLS,
): Promise<ComposedFlow> {
  return loadFlow(text, { ...flowFileOptions(path, env), ...(await fillOptions(fills, env)) });
}

/**
 * Return `loadFlow`'s options for the flow file at `path`, as `yian run` and `yian check` load it:
 * labelled with its file name, its `uses:` refs and `system.paths` resolved from the file's real
 * folder, symlinks followed, as a child flow's and `yian check --root`'s are.
 *
 * @throws {Error} A system error when `path` can't be resolved.
 */
export function flowFileOptions(path: string, env: Env): LoadOptions {
  const folder = dirname(realpathSync(path));
  // Works around a bug of Node's: after `fs.statSync(pipe)`, `import()` of a file behind a symlink, in a
  // folder it has imported from before, gives an empty module, as its `realpath` stops early. `realpathSync`
  // has just looked at `path` so, and pnpm puts each package behind a symlink.
  statSync(folder);
  return { searchPaths: [folder], sourceLabel: basename(path), env };
}

/** Who filled a hole, as `yian check` and `check_flow` list it: a file and line, or `--fill` with no line. */
export interface HoleFiller {
  readonly file: string;
  readonly line: number | null;
}

/**
 * Return who filled `hole` of `report`, the flow file at `path` inspected as `flowFileOptions`
 * (or a confined check) reads it, or null while it is open: `--fill` for a host's value from code;
 * a fill text's label (`--fill-file`'s path) for one the host layer took from fill text; else the
 * chain file that filled it (`layerPath`), at its line. A layer is told by its place in `chain`,
 * never by its label, which may be anything.
 */
export function holeFiller(report: TemplateReport, hole: TemplateHole, path: string): HoleFiller | null {
  const by = hole.filledBy;
  if (by === null) return null;
  if (hole.verbatim) return { file: "--fill", line: null };
  // The host layer's other fills are fill text's, placed in the text's own lines under its label.
  if (report.host && by.layer === 0) return { file: by.label, line: by.line };
  return { file: layerPath(report, by.layer, path), line: by.line };
}

/**
 * Return the path of `report`'s layer `layer`, for the flow file at `path`: `path` itself for the
 * flow's own layer; else the chain file its label names from the flow's real folder, the folder
 * `flowFileOptions` resolves from, relative to the working folder when `path` is relative.
 */
export function layerPath(report: TemplateReport, layer: number, path: string): string {
  if (layer === (report.host ? 1 : 0)) return path;
  const file = join(dirname(resolvedPath(path)), report.chain[layer]!);
  return isAbsolute(path) ? file : relative(process.cwd(), file);
}

/** The flags for the agents that set no connection, provider or model of their own. */
export interface ModelFlags {
  readonly connection?: string | undefined;
  readonly provider?: string | undefined;
  readonly model?: string | undefined;
}

/**
 * Return the LLM config layer `--connection`, `--provider` and `--model` supply: only the flags that are
 * set, and beside a lone `--connection`, its provider, so an agent on another provider doesn't ask for it.
 * It is the cascade's outermost layer (it fills the gap, not an override): an agent's own `llm_config`
 * and the flow's still win. The run's start says when the connection isn't there.
 *
 * @param env The environment, and `store` the saved connections, the run will get; read only for a connection.
 * @throws {UsageError} For a connection no run can ask for, or one that is or holds a key; it isn't shown.
 * @throws {AuthError} When the saved connections can't be read.
 * @throws {RangeError} When the environment connection's variables can't be used.
 */
export function cliLayer(flags: ModelFlags, env: Env, store: ConnectionStore): Record<string, string> {
  const { connection, model } = flags;
  let { provider } = flags;
  const layer: Record<string, string> = {};
  if (connection !== undefined) {
    const view = connectionView(store, env);
    try {
      view.refuseKey(checkRequestedName(connection));
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      throw new UsageError(`Invalid value for --connection: ${error.message}`);
    }
    layer["connection"] = connection;
    provider ||= view.byName(connection)?.provider;
  }
  if (provider) layer["provider"] = provider;
  if (model) layer["model"] = model;
  return layer;
}

/** A key check's arguments: the key prompt's, the saved connections the run will get, and the stop. */
export interface KeyCheckContext extends PromptContext {
  /** By default, those of the store `env` names. */
  connections?: ConnectionStore | false;
  /** Ends the wait for a saved login another process is refreshing; a refresh of the check's own is finished. */
  signal?: AbortSignal;
}

/**
 * Check that every provider `flow`'s agents use under `layer` and the `supplied` inputs has its
 * key (`ensureProviderKeys`, which prompts at `context.terminal`), returning `null`; or, for a
 * missing key or a failed saved login, write the message to `io.stderr` and return it as a
 * `run.setup` `Diagnostic` (the command then exits 1).
 *
 * @throws `context.signal`'s reason once it aborted: a key prompt or a wait the stop ended is the
 *   stop, not a missing key.
 * @throws Any other error `ensureProviderKeys` throws.
 */
export async function preflightKeys(
  flow: ComposedFlow,
  layer: Readonly<Record<string, string>>,
  supplied: Readonly<Record<string, unknown>>,
  io: CliIo,
  context: KeyCheckContext,
): Promise<Diagnostic | null> {
  try {
    await ensureProviderKeys(flow, layer, supplied, context);
    return null;
  } catch (error) {
    context.signal?.throwIfAborted();
    if (!(error instanceof MissingKeyError || error instanceof AuthError)) throw error;
    await printStyled(io, error.message, "red");
    return new Diagnostic({ code: "run.setup", message: error.message });
  }
}

/** A new run's id and log path, and the run folder made for it (`null` for a given log). */
export interface FreshLog {
  runId: string;
  path: string;
  runDir: string | null;
}

/**
 * Return a new run id and its log path: `log` when given, else `log.jsonl` in a new run folder
 * under `~/.yian/runs` (`defaultRunLogPath`, `HOME` read from `env`), returned as `runDir` so the
 * command can remove it when the run never created its log there.
 */
export function freshLog(log: string | undefined, env: Env): FreshLog {
  const runId = defaultRunId();
  if (log !== undefined) return { runId, path: log, runDir: null };
  const path = defaultRunLogPath(runId, env);
  return { runId, path, runDir: dirname(path) };
}

/** @internal A flow or inputs file that gives no text: `reason` says what it is instead. */
export class NotTextError extends Error {
  override name = "NotTextError";
  readonly reason: string;

  constructor(path: string, reason: string) {
    super(`${path} is ${reason}`);
    this.reason = reason;
  }
}

/** Whether `readFlowText` takes a pipe too, and what ends the wait for its writer. */
export interface PipeOptions {
  readonly pipes?: boolean | undefined;
  readonly signal?: AbortSignal | undefined;
}

/** The most MiB read of a file, as the longest text Node holds is just short of 512 MiB. */
const MAX_FILE_MIB = 511;
/** The most MiB read of a pipe, as one may never end. */
const MAX_PIPE_MIB = 64;

/** @internal The text of the flow or inputs file at `path`, read as `readFlowFile` reads it. */
export async function readFlowText(path: string, options: PipeOptions = {}): Promise<string> {
  return (await readFlowFile(path, options)).text;
}

/**
 * @internal Read the flow or inputs file at `path` as strict UTF-8, a BOM kept, `\r\n` and `\r` read as `\n`,
 * and return its text with the path the system gives the file that was read (`openFilePath`), its device and inode.
 * With `pipes` it may be a pipe, such as a shell's `<(command)`, waited for until `signal` aborts.
 *
 * @throws {NotTextError} When it isn't UTF-8 text, is a file larger than `MAX_FILE_MIB`, is a pipe that
 *   gives nothing or more than `MAX_PIPE_MIB`, or is anything else, such as a device.
 * @throws {Error} A system error when the file can't be read, and `signal`'s reason once it aborts.
 */
export async function readFlowFile(
  path: string,
  { pipes = false, signal }: PipeOptions = {},
): Promise<{ text: string; opened: string | null; dev: bigint; ino: bigint }> {
  const limit = MAX_FILE_MIB * 1024 * 1024;
  const pipeLimit = MAX_PIPE_MIB * 1024 * 1024;
  const tooLarge = () => new NotTextError(path, `larger than ${MAX_FILE_MIB} MiB`);
  // By its size first, so that none of a large file is read; the read is held to the limit too, as it may grow.
  const { size } = await stat(path, { bigint: true });
  if (size > limit) throw tooLarge();
  const file = await readRegularFile(path, limit, { pipeLimit: pipes ? pipeLimit : undefined, signal });
  if (file === null) throw new NotTextError(path, pipes ? "not a file or a pipe" : "not a regular file");
  if (!file.pipe && file.bytes.length > limit) throw tooLarge();
  if (file.pipe && file.bytes.length > pipeLimit) {
    throw new NotTextError(path, `a pipe that gives more than ${MAX_PIPE_MIB} MiB`);
  }
  if (file.pipe && file.bytes.length === 0) {
    throw new NotTextError(path, "an empty pipe: nobody has it open for writing, or its command wrote nothing");
  }
  return { text: decodeFlowText(file.bytes, path), opened: file.path, dev: file.dev, ino: file.ino };
}

/**
 * @internal Decode `bytes`, read from `path`, as `readFlowText` reads a file.
 *
 * @throws {NotTextError} When the bytes aren't UTF-8 text.
 */
export function decodeFlowText(bytes: Uint8Array, path: string): string {
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch (error) {
    if (error instanceof TypeError) throw new NotTextError(path, "not UTF-8 text");
    throw error;
  }
  return text.replace(/\r\n?/g, "\n");
}

/**
 * Create the private CLI directories and the run's folder, and return a fresh run's default log
 * path, `~/.yian/runs/<runId>/log.jsonl` (`runLogPath` under `~/.yian/runs`), with `HOME` from
 * `env` (the account's home directory when it is unset or empty).
 *
 * `~/.yian` and `~/.yian/runs` are created with mode 0700, or set to it if they exist; the run's
 * folder must be new and is created with mode 0700, as a missing home and the folders above it are.
 * The folder above each one created is synced. The file itself is not created: the run log creates
 * it exclusively, owner-only.
 *
 * @throws {Error} When a directory can't be created, changed or synced, a non-directory holds the
 *   path of `~/.yian` or `~/.yian/runs`, or anything holds the run folder's path.
 */
export function defaultRunLogPath(runId: string, env: Env): string {
  const runsDir = resolve(defaultRunsDir(env));
  for (const dir of [dirname(runsDir), runsDir]) {
    makeFolder(dir);
    chmodSync(dir, 0o700);
  }
  return runLogPath(runsDir, runId);
}

/**
 * Make the folder `dir`, unless it exists, and each missing one above it, with mode 0700, and sync the folder
 * above each. One at a time, as Node's recursive `mkdir` never returns where the system says ENOENT though the
 * folder above exists, as in `/proc`.
 *
 * @throws {Error} When one can't be made or synced, or `dir` is there and isn't a folder.
 */
function makeFolder(dir: string): void {
  const missing = [dir];
  // A root is its own parent, and on Windows a drive may be missing.
  for (let above = dirname(dir); !existsSync(above) && above !== dirname(above); above = dirname(above)) {
    missing.unshift(above);
  }
  for (const folder of missing) {
    try {
      mkdirSync(folder, { mode: 0o700 });
    } catch (error) {
      // `dir` was there, or another process has just made the folder.
      const taken = (error as NodeJS.ErrnoException).code === "EEXIST";
      if (!taken || !statSync(folder, { throwIfNoEntry: false })?.isDirectory()) throw error;
      continue;
    }
    syncFolder(dirname(folder));
  }
}

/** Return the CLI's runs folder, `~/.yian/runs`, with `HOME` from `env` as `defaultRunLogPath` reads it. */
export function defaultRunsDir(env: Env): string {
  return join(homeDir(env), ".yian", "runs");
}

/**
 * The connection an agent requests (`agentConnections`): its name and what it is, both `null` when its
 * provider has none at all.
 */
export interface AgentConnection {
  readonly provider: string;
  readonly name: string | null;
  readonly connection: Connection | null;
}

/**
 * @internal Return the distinct connections the agents of `flow` request, as a run started now resolves them.
 *
 * Takes one view of the connections and the defaults, and resolves the `llm_config` cascade as a run's
 * start does (`cliCfg` its outermost gap-fill layer, values read from `inputs`) on a throwaway copy of the
 * compiled flow. An agent whose config resolves only when it runs counts when no value can change what it
 * requests (`knownCallTimeRequests`); another's key is checked at its model call.
 *
 * @param cliCfg The `cliLayer`, possibly empty.
 * @param options.inputs The run's supplied inputs, before coercion; absent supplies none.
 * @param options.store The run's saved connections; absent, those of the store `env` names.
 * @returns Them, in first-seen order.
 * @throws {ConnectionUnavailable} If a requested connection is missing, or the host doesn't allow it.
 * @throws {RangeError} If no layer gives an agent a provider and model, a supplied input can't be
 *   coerced, an input or a value the `llm_config` reads is invalid, or a requested connection is refused or
 *   another provider's.
 * @throws {AuthError} If the saved logins can't be read.
 * @throws {TypeError} As `hostInputs` and `coerceInputs` do.
 */
export function agentConnections(
  flow: ComposedFlow,
  cliCfg: Readonly<Record<string, string>>,
  options: { inputs?: Readonly<Record<string, unknown>>; env: Env; store?: ConnectionStore | false },
): AgentConnection[] {
  const { inputs = {}, env } = options;
  const probe = copyGraph(flow.compiled);
  const view = defaultsView(options.store ?? new ConnectionStore(null, { env }), env)!;
  // Coerced as `runFlow` coerces, so an input selects the provider the run will use.
  const coerced = coerceInputs(flow.input, hostInputs(flow.input, inputs));
  const { effective, callTime } = runStartLlm(probe, coerced, { ...cliCfg }, view);
  const seen: AgentConnection[] = [];
  // A call-time agent whose request no value can change needs its key as surely as a static agent;
  // finding out at its model call would waste the nodes before it.
  const known = { ...effective, ...knownCallTimeRequests(probe, callTime) };
  for (const config of Object.values(known) as Partial<Record<string, string | null>>[]) {
    const requested = resolveRequested(view, config);
    const provider = requested?.provider ?? config["provider"] ?? null;
    if (requested !== null && requested.connection === null) {
      throw connectionUnavailable(view, requested.name, { provider, isDefault: (config["connection"] ?? null) === null });
    }
    // A call-time agent with no provider yet: its model call says what it lacks.
    if (provider === null) continue;
    const { name = null, connection = null } = requested ?? {};
    const each = { provider, name, connection: connection && connectionRecord(connection) };
    if (!seen.some((other) => isDeepStrictEqual(other, each))) seen.push(each);
  }
  return seen;
}

/**
 * @internal Check every key `flow`'s agents will need before the run starts, prompting at
 * `context.terminal` if one is missing.
 *
 * The key variable of each provider with no connection at all is asked for (`ensureEnvKey`), and a prompted
 * key is `set` in `context.env`. Each distinct connection the agents then request (`agentConnections`)
 * resolves what its calls send (`connectionCredentials`).
 *
 * @param cliCfg The `cliLayer`, possibly empty.
 * @param supplied The run's supplied inputs, which `llm_config` values may read to select a
 *   provider.
 * @throws {MissingKeyError} As `ensureEnvKey` does, for a required key that is missing.
 * @throws {AuthError} As `agentConnections` does, or if a connection can't be resolved.
 * @throws {RangeError} As `agentConnections` does, such as for a key beside a URL it can't go to.
 * @throws {TypeError} As `agentConnections` does, for inputs that can't be coerced.
 * @throws {Error} A system error when a saved login can't be read.
 * @throws `context.signal`'s reason once it aborted a wait for a saved login.
 */
export async function ensureProviderKeys(
  flow: ComposedFlow,
  cliCfg: Readonly<Record<string, string>>,
  supplied: Readonly<Record<string, unknown>>,
  context: KeyCheckContext,
): Promise<void> {
  const [env, store, signal] = [context.env.read, context.connections, context.signal];
  const requested = () => agentConnections(flow, cliCfg, { inputs: supplied, env, store });
  for (const { provider, name } of requested()) if (name === null) await ensureEnvKey(provider, context);
  for (const { name, connection } of requested()) {
    // Without one, the run refuses a provider yian doesn't know.
    if (name !== null && connection !== null) await connectionCredentials(connection, { name, env, store, signal });
  }
}
