/**
 * `yian memory`: list the memories under `~/.yian/memory`, and read or change one, named as
 * `FLOW NAME` (that input's default memory, as `yian run` binds it) or `--at PATH` (a memory's
 * folder or `.db` store). It is a host the user runs, so its own output may name a memory's folder; a change it
 * makes is authored by the user.
 *
 * Knows about: compose (the flow's inputs), memory (`FileMemory`, `VectorDBMemory`), the embeddings
 * client, the run index (the runs that used a memory), the type language, the CLI's memory binding
 * (`memory_bind.ts`), start-up and terminal, and the file system.
 */

import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import {
  existsSync,
  lstatSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir, userInfo } from "node:os";
import { basename, join } from "node:path";

import { LoadError } from "../compose/helpers/errors.ts";
import { inspectTemplate, type TemplateReport } from "../compose/loader.ts";
import { type Env, processEnvNames } from "../defaults.ts";
import { compareCodeUnits, Diagnostic } from "../diagnostics.ts";
import { defaultEmbed } from "../llm_clients/factory.ts";
import { type Applied, type Author, type ChangeEntry, memoryErrorKind, type MemorySession } from "../memory/base.ts";
import { diskProblem, FileMemory, type MemberFile, pathProblem, readMembers } from "../memory/file.ts";
import { VectorDBMemory } from "../memory/vectordb.ts";
import { homeDir, isSystemError, withWarnings } from "../platform.ts";
import { readRunIndex, type RunIndexRow, updateRunIndex } from "../run.ts";
import { isReportedToolError } from "../tools/errors.ts";
import { YianRangeError } from "../typesys/errors.ts";
import { type JsonObject, logJson, parseJson } from "../typesys/json.ts";
import { isRecord } from "../typesys/index.ts";
import { parseType, type TypeExpr } from "../typesys/types.ts";
import { isMemoryType } from "../typesys/values.ts";
import {
  accountHome,
  checkMemoryFolder,
  type CliMemory,
  defaultIdentity,
  defaultLocation,
  embeddingFlag,
  memoryRoot,
  projectFolder,
} from "./memory_bind.ts";
import { authorText, diagnosticJson, printStyled } from "./render.ts";
import { checkFillId, defaultRunsDir, flowFileOptions, loadFlowFile, NotTextError, readFlowText } from "./startup.ts";
import { Terminal } from "./terminal.ts";
import {
  atTerminal,
  checkPath,
  type CliIo,
  forTerminal,
  type ParsedArgs,
  printJson,
  printJsonPaged,
  UsageError,
} from "./utils.ts";

/** A memory `yian memory` acts on: its instance and location, and, for a default, its identity. */
export interface MemoryTarget {
  readonly memory: CliMemory;
  /** The memory's folder, or a VectorDBMemory's store file. */
  readonly location: string;
  /** For `FLOW NAME`, the input's default identity; `null` for `--at`. */
  readonly identity: string | null;
}

/** The memory type an input names, and whether it is optional. */
interface MemoryTag {
  readonly memory: string;
  readonly nullable: boolean;
}

/**
 * Return the memory type an input's `tag` names, as the run index reads one (`declaredMemories`):
 * a memory type, alone or in `Optional(...)`, with whether it is optional; null for any other tag,
 * one that doesn't parse, or none. A host's memory type isn't named here: a flow template's
 * typedefs aren't read, and `yian memory` opens only FileMemory and VectorDBMemory.
 */
export function memoryTagType(tag: string | null): MemoryTag | null {
  if (tag === null) return null;
  let typ: TypeExpr;
  try {
    typ = parseType(tag);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return null;
  }
  let nullable = false;
  while (typ.kind === "optional") {
    nullable = true;
    typ = typ.inner;
  }
  return typ.kind === "memory" ? Object.freeze({ memory: typ.type, nullable }) : null;
}

/**
 * Return the id of the flow file at `path`, whether it is a flow template, and the memory type of
 * its input `name`, or null when it has no such memory input. A flow template, a hole still open,
 * can't load, so it is read (`inspectTemplate`): its id, and the input's tag. Any other flow is
 * loaded, and a flow that doesn't load prints its diagnostic and gives it back.
 */
async function flowMemory(
  path: string,
  name: string,
  io: CliIo,
): Promise<{ flowId: string | null; template: boolean; memory: MemoryTag | null } | Diagnostic> {
  let report: TemplateReport | null = null;
  try {
    report = await inspectTemplate(await readFlowText(path), flowFileOptions(path, io.env));
  } catch (error) {
    // The load below reads the file again and says why, as it says it for any flow.
    if (!(error instanceof LoadError || error instanceof NotTextError || isSystemError(error))) throw error;
  }
  if (report !== null && report.holes.some((hole) => hole.filledBy === null)) {
    const tag = report.inputs.find((input) => input.name === name)?.tag ?? null;
    return { flowId: report.id, template: true, memory: memoryTagType(tag) };
  }
  const flow = await loadFlowFile(path, io, { engineTrace: false });
  if (flow instanceof Diagnostic) return flow;
  const typ = flow.input.find((param) => param.name === name)?.contract?.type;
  const memory = isMemoryType(typ) ? { memory: typ.memory, nullable: typ.nullable } : null;
  return { flowId: flow.compiled.flowId, template: false, memory };
}

/**
 * Return the memory `o` names: `flow` and `name` give that input's default memory, at its default
 * location under the home in `io.env`, the flow's id taken from `fillId` when given (`yian run
 * --fill-id`); `at` gives the memory in a folder, or the store a `.db` path names. A store's
 * embeddings go through `io.embed`, or `defaultEmbed` over `io.env`. Nothing is opened or created.
 * A flow template FLOW is read, not loaded (`flowMemory`). A flow that doesn't load prints its
 * diagnostic and gives it back.
 *
 * @throws {UsageError} When neither or both forms are given, `name` is missing, `fillId` isn't a
 *   plain id or comes with `at` or a FLOW with no hole open, the flow has no such memory input, it
 *   is Optional (it has no default) or of a type yian memory doesn't open, or `at` is empty, names
 *   a file where a folder goes (or a folder where a store goes), or a folder that can't be a memory
 *   (`checkMemoryFolder`). A leading `~/` in `at` is the home folder.
 * @throws {RangeError} When the input has no default identity (`defaultIdentity`) or location.
 */
export async function resolveTarget(
  o: { flow?: string | undefined; name?: string | undefined; at?: string | undefined; fillId?: string | undefined },
  io: CliIo,
): Promise<MemoryTarget | Diagnostic> {
  const { flow: flowPath, name, at, fillId } = o;
  if (flowPath === undefined && at === undefined) {
    throw new UsageError("Invalid value: give the memory as FLOW NAME or --at PATH");
  }
  if (flowPath !== undefined && at !== undefined) {
    throw new UsageError("Invalid value: give the memory as FLOW NAME or --at PATH, not both");
  }
  // As `yian run` checks it: a usage error naming the flag, never `defaultIdentity`'s message.
  checkFillId(fillId);
  if (at !== undefined && fillId !== undefined) {
    throw new UsageError("Invalid value: --fill-id names the memory of FLOW NAME, not of --at");
  }
  const embed = io.embed ?? defaultEmbed(io.env);
  const home = homeDir(io.env);
  if (at !== undefined) {
    if (at === "") throw new UsageError("Invalid value for --at: give the memory's folder or store");
    // As --memory reads its path: `--at=~/x` reaches us unexpanded.
    const path = at === "~" || at.startsWith("~/") ? home + at.slice(1) : at;
    const stats = statSync(path, { throwIfNoEntry: false });
    if (path.endsWith(".db")) {
      if (stats?.isDirectory() === true) {
        throw new UsageError(`Invalid value for --at: ${path} is a folder, not a VectorDBMemory's store`);
      }
      const memory = new VectorDBMemory({ path, embed });
      return { memory, location: memory.path, identity: null };
    }
    if (stats?.isDirectory() === false) {
      throw new UsageError(`Invalid value for --at: ${path} is a file, not a memory's folder`);
    }
    try {
      checkMemoryFolder(path, home, (io.accountHome ?? accountHome)());
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      throw new UsageError(`Invalid value for --at: ${error.message}`);
    }
    const memory = new FileMemory({ root: path });
    return { memory, location: memory.root, identity: null };
  }
  if (name === undefined) throw new UsageError("Missing argument 'NAME'.");
  const found = await flowMemory(flowPath!, name, io);
  if (found instanceof Diagnostic) return found;
  // `yian run --fill-id` needs a fill, and a fill a hole open: no such run has this flow's id.
  if (fillId !== undefined && !found.template) {
    throw new UsageError("Invalid value: --fill-id names a filled flow template's memory, and FLOW has no hole open");
  }
  const typ = found.memory;
  if (typ === null) throw new UsageError(`Invalid value: the flow has no memory input \`${name}\``);
  if (typ.nullable) {
    throw new UsageError(
      `Invalid value: \`${name}\` is Optional, so it has no default memory; name its folder or store with --at`,
    );
  }
  if (typ.memory !== "FileMemory" && typ.memory !== "VectorDBMemory") {
    throw new UsageError(`Invalid value: \`${name}\` is a ${typ.memory}, which yian memory doesn't open`);
  }
  // yian memory names a memory with --at, not --memory.
  const identity = defaultIdentity(projectFolder(flowPath!), fillId ?? found.flowId, name, false);
  const location = defaultLocation(home, identity, typ.memory);
  const memory =
    typ.memory === "FileMemory"
      ? new FileMemory({ root: location, id: identity })
      : new VectorDBMemory({ path: location, id: identity, embed });
  return { memory, location, identity };
}

/**
 * Open `target`'s memory, never creating it; a store with the item type it records, which a host
 * opening it by its path doesn't know.
 *
 * @throws {UsageError} When no memory is at its location.
 * @throws What the memory's `open` throws otherwise.
 */
export async function openTarget(target: MemoryTarget, signal: AbortSignal): Promise<MemorySession> {
  try {
    const { memory } = target;
    const itemType = memory instanceof VectorDBMemory ? ((await memory.stored({ signal }))?.itemSchema ?? null) : null;
    return await memory.open({ create: false, itemType, signal });
  } catch (error) {
    if (memoryErrorKind(error) !== "missing") throw error;
    throw new UsageError(`Invalid value: no memory at ${target.location}`);
  }
}

/** A memory `yian memory list` found: its identity, type and folder or store. */
interface Listed {
  readonly identity: string;
  readonly type: string;
  readonly location: string;
}

/**
 * Return the memories under the folder `root`, by identity: each folder holding a memory's
 * identity file (`.yian/identity`, in a real `.yian` folder), and each `.db` store with the
 * identity it records; and what couldn't be read, each with why. The walk follows no symlink and
 * doesn't look inside a memory.
 */
async function findMemories(root: string, signal: AbortSignal): Promise<{ found: Listed[]; unreadable: string[] }> {
  const found: Listed[] = [];
  const unreadable: string[] = [];
  const walk = async (dir: string): Promise<void> => {
    let names: string[];
    try {
      names = readdirSync(dir);
    } catch (error) {
      if (!isSystemError(error)) throw error;
      // A folder removed, or never made, holds no memory.
      if (error.code !== "ENOENT" && error.code !== "ENOTDIR") unreadable.push(`can't read ${dir}`);
      return;
    }
    for (const name of names.sort(compareCodeUnits)) {
      const path = join(dir, name);
      const stats = lstatOrNull(path);
      if (stats?.isFile() === true && name.endsWith(".db")) {
        try {
          const stored = await new VectorDBMemory({ path }).stored({ signal });
          if (stored !== null) found.push({ identity: stored.identity, type: "VectorDBMemory", location: path });
        } catch (error) {
          if (!(error instanceof Error) || signal.aborted) throw error;
          unreadable.push(`${path} isn't a memory's store: ${error.message}`);
        }
        continue;
      }
      if (stats?.isDirectory() !== true) continue;
      const identity = storedIdentity(path);
      if (identity === undefined) unreadable.push(`can't read ${path}`);
      else if (identity === null) await walk(path);
      else found.push({ identity, type: "FileMemory", location: path });
    }
  };
  await walk(root);
  return { found: found.sort((a, b) => compareCodeUnits(a.identity, b.identity)), unreadable };
}

/**
 * The identity in `<dir>/.yian/identity`, one line; `null` when there is none (a symlinked `.yian`
 * is another memory's, not this folder's), and `undefined` when it can't be read.
 */
function storedIdentity(dir: string): string | null | undefined {
  const meta = join(dir, ".yian");
  const path = join(meta, "identity");
  let text: string;
  try {
    if (lstatOrNull(meta)?.isDirectory() !== true || lstatOrNull(path)?.isFile() !== true) return null;
    text = readFileSync(path, "utf8");
  } catch (error) {
    if (isSystemError(error)) return undefined;
    throw error;
  }
  // A synced or hand-written identity may end in a line break.
  text = text.replace(/\r?\n$/, "");
  return text === "" || /[\r\n]/.test(text) ? null : text;
}

/** `lstatSync`, or `null` when nothing is at `path`. */
function lstatOrNull(path: string): ReturnType<typeof lstatSync> | null {
  return lstatSync(path, { throwIfNoEntry: false }) ?? null;
}

/**
 * `yian memory list`: every memory under `~/.yian/memory`, folders and `.db` stores, by identity, as
 * aligned columns of its identity, type and location after a header (nothing when there is none),
 * or with `--json` one document whose `memories` holds `{identity, type, location}` each. What it
 * can't read is a `warning:` line on stderr.
 */
export async function memoryList({ options }: ParsedArgs, io: CliIo): Promise<number> {
  const { found: memories, unreadable } = await findMemories(memoryRoot(homeDir(io.env)), stopOf(io));
  for (const why of unreadable) await printStyled(io, `warning: ${why}; it isn't listed`, "yellow");
  if (options["json"] === true) {
    const listed = memories.map(({ identity, type, location }) => ({ identity, type, location }));
    await printJson({ memories: listed }, io.stdout);
    return 0;
  }
  if (memories.length === 0) return 0;
  const table = [["identity", "type", "location"], ...memories.map((each) => [each.identity, each.type, each.location])];
  const widths = [0, 1].map((column) => Math.max(...table.map((cells) => cells[column]!.length)));
  const lines = table.map((cells) => cells.map((cell, i) => (i < 2 ? cell.padEnd(widths[i]!) : cell)).join("  "));
  // An identity is read from the memory's folder, which anyone who can write there can change.
  await io.stdout.write(`${forTerminal(lines.join("\n"), io.stdout)}\n`);
  return 0;
}

/** What a command does with the memory it opened; returns the exit code. */
type MemoryBody = (session: MemorySession, target: MemoryTarget) => Promise<number>;

/** A memory named as `FLOW NAME`; both absent with `--at`. */
interface Named {
  readonly flow?: string | undefined;
  readonly name?: string | undefined;
}

/** The memory `command` names through its `flow` and `name` positionals. */
function namedOf(command: ParsedArgs): Named {
  return { flow: command.args["flow"] as string | undefined, name: command.args["name"] as string | undefined };
}

/**
 * Return the memory a command whose own argument comes last names, and that argument: its
 * positionals are `FLOW NAME <argument>`, or with `--at` the argument alone. The parser fills the
 * positionals `flow`, `name` and `argument` in order, so they are read as one list.
 *
 * @param argument The argument's positional, such as `change`.
 * @throws {UsageError} For another count of positionals, showing both forms, or a FLOW that isn't
 *   a readable file.
 */
function namedWith(command: ParsedArgs, argument: string): { named: Named; value: string } {
  const given = ["flow", "name", argument]
    .map((key) => command.args[key])
    .filter((value): value is string => typeof value === "string");
  const at = command.options["at"] !== undefined;
  if (given.length !== (at ? 1 : 3)) {
    const shown = argument.toUpperCase();
    throw new UsageError(`Invalid value: give FLOW NAME ${shown}, or --at PATH ${shown}`);
  }
  if (at) return { named: {}, value: given[0]! };
  checkPath("'FLOW'", given[0]!, { exists: true, dir: false, readable: true });
  return { named: { flow: given[0], name: given[1] }, value: given[2]! };
}

/**
 * Open the memory `named` (or `command`'s `--at`) names, run `body` on it, and close it. A flow
 * that doesn't load exits 1 after its diagnostic (a document under `--json`); the memory failing
 * prints `memory failed: <message>` on stderr (a `memory.failed` document) and exits 1.
 *
 * @throws {UsageError} As `resolveTarget` and `openTarget` throw.
 */
async function onMemory(command: ParsedArgs, io: CliIo, named: Named, body: MemoryBody): Promise<number> {
  const { options } = command;
  const json = options["json"] === true;
  let session: MemorySession | null = null;
  try {
    const at = options["at"] as string | undefined;
    const target = await resolveTarget({ ...named, at, fillId: options["fill-id"] as string | undefined }, io);
    if (target instanceof Diagnostic) {
      if (json) await printJson({ error: diagnosticJson(target) }, io.stdout);
      return 1;
    }
    session = await openTarget(target, stopOf(io));
    return await body(session, target);
  } catch (error) {
    if (!(error instanceof Error) || error instanceof UsageError) throw error;
    return failed(io, json, { label: "memory failed", code: "memory.failed", message: error.message });
  } finally {
    await session?.close();
  }
}

/**
 * The error code of a change that wasn't applied: `memory.conflict` when the memory's current
 * text was in the way (it comes back as `current`), else `memory.refused` (a cap, a change no
 * longer kept).
 */
function notAppliedCode(applied: Applied & { ok: false }): string {
  return applied.current === null ? "memory.refused" : "memory.conflict";
}

/** Print `<label>: <message>` on stderr (a `{code, message}` error document under `json`); return 1. */
async function failed(io: CliIo, json: boolean, o: { label: string; code: string; message: string }): Promise<number> {
  await printStyled(io, `${o.label}: ${o.message}`, "red");
  if (json) await printJson({ error: { code: o.code, message: o.message } }, io.stdout);
  return 1;
}

/** The command's stop: `io.stop`, or one that never aborts. */
function stopOf(io: CliIo): AbortSignal {
  return io.stop ?? new AbortController().signal;
}

/** The user making a change from the command line: `USER`, `LOGNAME`, or the account's name. */
function userName(env: Env): string {
  return env("USER") || env("LOGNAME") || userInfo().username;
}

/** The author of a change the command line makes. */
function userAuthor(io: CliIo): Author {
  return { kind: "user", name: userName(io.env) };
}

/** A fresh id for a change the command line makes. */
function changeId(): string {
  return `cli-${randomBytes(8).toString("hex")}`;
}

/** The memory's files at `location`, read with the caps its session records. */
function membersOf(session: MemorySession, location: string): MemberFile[] {
  const { max_depth: maxDepth, max_file_chars: maxFileChars } = session.info.settings;
  return readMembers(location, { maxDepth: Number(maxDepth), maxFileChars: Number(maxFileChars) }).files;
}

/** `count` with its noun, plural unless it is one. */
function counted(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/**
 * `yian memory show`: a line naming the memory (identity, type, folder) and counting its files
 * and characters, then its recall, the part a prompt shows each run, and a note when it was cut.
 * With `--all`, every file too, each after a `== <path> (<n> characters) ==` line. `--json` prints
 * one document with the identity, type, location, version, characters, recall and files (each
 * file's text with `--all`). A VectorDB store counts its items and retired items instead, and
 * `--all` shows each item after a `== item <id> (version <v>) ==` line (`items` in `--json`).
 */
export async function memoryShow(command: ParsedArgs, io: CliIo): Promise<number> {
  const all = command.options["all"] === true;
  return onMemory(command, io, namedOf(command), async (session, { memory, location }) => {
    if (memory instanceof VectorDBMemory) return showStore(command, io, session, memory, location);
    const { version, recall } = await session.snapshot();
    const files = membersOf(session, location);
    const characters = files.reduce((sum, file) => sum + file.chars, 0);
    const { identity, type } = session.info;
    if (command.options["json"] === true) {
      const listed = files.map((file) => ({
        path: file.path,
        characters: BigInt(file.chars),
        hash: file.hash,
        ...(all ? { text: file.text } : {}),
      }));
      const document = { identity, type, location, version, characters: BigInt(characters) };
      await printJson({ ...document, recall: { text: recall.text, cut: recall.cut }, files: listed }, io.stdout);
      return 0;
    }
    const counts = `${counted(files.length, "file")}, ${counted(characters, "character")}`;
    const lines = [`${identity} (${type}) at ${location}: ${counts}`, recall.text];
    if (recall.cut !== null) lines.push(`(${recall.cut})`);
    if (all) {
      for (const file of files) lines.push(`== ${file.path} (${counted(file.chars, "character")}) ==`, file.text);
    }
    await io.stdout.write(`${forTerminal(lines.join("\n"), io.stdout)}\n`);
    return 0;
  });
}

/** Items a page of `VectorDBMemory.items` reads. */
const ITEMS_PAGE = 500;

/** The items of the store `memory`, by id, retired ones included, a page at a time. */
async function* itemPages(memory: VectorDBMemory, signal: AbortSignal): AsyncGenerator<JsonObject[]> {
  for (let after = 0; ; ) {
    const page = await memory.items({ after, limit: ITEMS_PAGE, signal });
    if (page.length > 0) yield page;
    if (page.length < ITEMS_PAGE) return;
    after = Number(page.at(-1)!["id"]);
  }
}

/** The lines `show --all` writes for `item`: its heading, with why it was retired, its text and fields. */
function itemLines(item: JsonObject): string[] {
  const why = item["retired"] === undefined ? "" : `, retired: ${String(item["retired"])}`;
  const lines = [`== item ${String(item["id"])} (version ${String(item["version"])})${why} ==`, String(item["text"])];
  if (item["fields"] !== undefined) lines.push(logJson(item["fields"]));
  return lines;
}

/**
 * `yian memory show` of a VectorDB store: a line naming it and counting its items and the retired
 * ones, as the store records them, then its recall; with `--all` every item, each after an
 * `== item <id> (version <v>) ==` line that says why it was retired, its fields after its text,
 * written a page at a time so a large store is never held whole. `--json` prints the identity,
 * type, location, version, count, retired and recall, and with `--all` the items, also by page.
 */
async function showStore(
  command: ParsedArgs,
  io: CliIo,
  session: MemorySession,
  memory: VectorDBMemory,
  location: string,
): Promise<number> {
  const all = command.options["all"] === true;
  const signal = stopOf(io);
  const { version, recall } = await session.snapshot();
  const { count, retired } = (await memory.stored({ signal }))!;
  const { identity, type } = session.info;
  if (command.options["json"] === true) {
    const counts = { count: BigInt(count), retired: BigInt(retired) };
    const document = { identity, type, location, version, ...counts, recall: { text: recall.text, cut: recall.cut } };
    if (all) await printJsonPaged(document, "items", itemPages(memory, signal), io.stdout);
    else await printJson(document, io.stdout);
    return 0;
  }
  const lines = [`${identity} (${type}) at ${location}: ${counted(count, "item")}, ${retired} retired`];
  lines.push(recall.text, ...(recall.cut === null ? [] : [`(${recall.cut})`]));
  await io.stdout.write(`${forTerminal(lines.join("\n"), io.stdout)}\n`);
  if (!all) return 0;
  for await (const page of itemPages(memory, signal)) {
    await io.stdout.write(`${forTerminal(page.flatMap(itemLines).join("\n"), io.stdout)}\n`);
  }
  return 0;
}

/**
 * `change` as one line of history: its id, time, op and what it changed (a file's path, or a
 * store's item), the change it undoes, and its author.
 */
function changeLine(change: ChangeEntry): string {
  const { path, item, undoes } = change.target;
  const what = typeof path === "string" ? path : `item ${String(item)}`;
  const undoing = typeof undoes === "string" ? ` (undoes ${undoes})` : "";
  return `${change.id}  ${change.at}  ${change.op} ${what}${undoing} by ${authorText(change.author)}`;
}

/** The changes `yian memory history` lists without `--limit`. */
const HISTORY_LIMIT = 20;

/**
 * `yian memory history`: the memory's last changes (`--limit`, 20 by default), newest first, one
 * line each with its id, time, op, path and author (with the run and node that made it). `--json`
 * prints one document whose `changes` holds each change's `id`, `op`, `target`, `author` and `at`.
 */
export async function memoryHistory(command: ParsedArgs, io: CliIo): Promise<number> {
  const limit = (command.options["limit"] as number | undefined) ?? HISTORY_LIMIT;
  return onMemory(command, io, namedOf(command), async (session) => {
    const changes = await session.history({ limit });
    if (command.options["json"] === true) {
      const listed = changes.map(({ id, op, target, author, at }) => ({ id, op, target, author, at }));
      await printJson({ changes: listed }, io.stdout);
      return 0;
    }
    if (changes.length > 0) await io.stdout.write(`${forTerminal(changes.map(changeLine).join("\n"), io.stdout)}\n`);
    return 0;
  });
}

/**
 * `yian memory undo FLOW NAME CHANGE` (or `--at PATH CHANGE`): undo the change `CHANGE` as the
 * user, and print the memory's new version (`--json`: `{change, version}`, `change` the undo's own
 * id). A change that can't be undone prints `undo refused: <reason>` and exits 1: a
 * `memory.conflict` document when its file changed since, `memory.refused` otherwise (it is no
 * longer kept, say).
 */
export async function memoryUndo(command: ParsedArgs, io: CliIo): Promise<number> {
  const { named, value: undone } = namedWith(command, "change");
  const json = command.options["json"] === true;
  return onMemory(command, io, named, async (session) => {
    const id = changeId();
    const applied = await session.undo({ id, changeId: undone, author: userAuthor(io), signal: stopOf(io) });
    if (!applied.ok) {
      return failed(io, json, { label: "undo refused", code: notAppliedCode(applied), message: applied.reason });
    }
    if (json) await printJson({ change: id, version: applied.version }, io.stdout);
    else await io.stdout.write(`undid ${forTerminal(undone, io.stdout)}; the memory's version is ${applied.version}\n`);
    return 0;
  });
}

/**
 * The environment a child of the command gets: each variable as `env` reads it, over the process's
 * names and those an editor and its shell look for, so a command's own environment reaches it.
 */
function childEnv(env: Env): Record<string, string> {
  const names = new Set([...processEnvNames(), "HOME", "PATH", "TMPDIR", "TERM", "EDITOR", "USER", "LANG"]);
  const values: Record<string, string> = {};
  for (const name of names) {
    const value = env(name);
    if (value !== undefined) values[name] = value;
  }
  return values;
}

/** The signals a terminal sends its foreground group that are the editor's while it runs. */
const EDITOR_SIGNALS = ["SIGINT", "SIGQUIT"] as const;

/**
 * Run `$EDITOR` from `env` on the file `path`, the terminal its own and `env` its environment, and
 * resolve once it exits. The variable may hold arguments (`code --wait`), so the shell runs it,
 * the path passed as an argument. Meanwhile yian ignores Ctrl-C and Ctrl-\, as git does: the
 * terminal sends them to the editor too, which handles them, and yian must outlive it to apply or
 * keep the edit. With `json`, the editor's stdout is yian's stderr, so stdout holds only the
 * command's document.
 *
 * @throws {RangeError} When `$EDITOR` isn't set, or the editor fails or exits with an error.
 */
async function runEditor(env: Env, path: string, json: boolean): Promise<void> {
  const editor = env("EDITOR");
  if (!editor) throw new YianRangeError("set $EDITOR to the editor to use");
  const ignore = (): void => {};
  for (const signal of EDITOR_SIGNALS) process.on(signal, ignore);
  try {
    await new Promise<void>((resolve, reject) => {
      const command = ["-c", `${editor} "$1"`, "editor", path];
      const stdio = ["inherit", json ? 2 : "inherit", "inherit"] as const;
      const child = spawn("/bin/sh", command, { stdio: [...stdio], env: childEnv(env) });
      child.on("error", (error) => reject(new YianRangeError(`the editor didn't start: ${error.message}`)));
      child.on("exit", (code, signal) => {
        if (code === 0) resolve();
        else reject(new YianRangeError(`the editor exited with ${signal ?? `code ${code}`}; nothing was changed`));
      });
    });
  } finally {
    for (const signal of EDITOR_SIGNALS) process.off(signal, ignore);
  }
}

/**
 * `yian memory edit`: open a file of the memory (`--file`, the memory's index by default) in an
 * editor (`$EDITOR`), on a private copy, then apply what the person wrote as the user: a `rewrite`
 * of the file, checked against the hash it had when it was read, or a `create` for a new file. An
 * unchanged file changes nothing. A file that can't be a member (a path outside the rules, a
 * symlink or hard link, text that isn't UTF-8 or is over the cap) is refused before the editor
 * opens, as a usage error. Edited text that isn't applied is never lost: the copy stays and
 * the message says where. A file changed meanwhile prints `edit refused: <reason>` (a
 * `memory.conflict` document; `memory.refused` for a cap); a failure of the editor or the change
 * prints `edit failed: <message>` (`memory.failed`); either exits 1. `--json` prints `{change,
 * version}` for an edit, or `{change: null}` for none.
 *
 * A VectorDB store is edited with `--add TEXT`, `--id N` with `--text TEXT` or `--fields JSON`, or
 * `--delete N` instead, with no editor (`--json`: `{change, version, item}`); a FileMemory refuses
 * those flags.
 */
export async function memoryEdit(command: ParsedArgs, io: CliIo): Promise<number> {
  const json = command.options["json"] === true;
  if (command.options["delete"] !== undefined) checkAsks(command, io, "delete");
  return onMemory(command, io, namedOf(command), async (session, { memory, location }) => {
    if (memory instanceof VectorDBMemory) return editStore(command, io, session);
    if (["add", "id", "text", "fields", "delete", "if-version"].some((name) => command.options[name] !== undefined)) {
      const flags = "--add, --id, --text, --fields, --delete and --if-version";
      throw new UsageError(`Invalid value: ${flags} are a VectorDBMemory's; a FileMemory is edited in $EDITOR`);
    }
    const path = (command.options["file"] as string | undefined) ?? String(session.info.settings["index"]);
    const file = membersOf(session, location).find((each) => each.path === path) ?? null;
    // Before the editor opens: the person mustn't type what can't be applied.
    const why =
      pathProblem(path, Number(session.info.settings["max_depth"])) ??
      diskProblem(location, path) ??
      (file === null && lstatOrNull(join(location, path)) !== null
        ? "it isn't UTF-8 text, or is over the memory's size cap"
        : null);
    if (why !== null) {
      throw new UsageError(`Invalid value for --file: \`${path}\` can't be edited as a file of the memory: ${why}`);
    }
    const before = file?.text ?? "";
    // Private: the copy holds the memory's text. In the command's TMPDIR, as the editor would look.
    const folder = mkdtempSync(join(io.env("TMPDIR") || tmpdir(), "yian-memory-edit-"));
    const copy = join(folder, basename(path));
    let keep = false;
    // Once the person has typed, the copy holds their text until the change applies.
    const keptFailure = (label: string, code: string, message: string) => {
      keep = true;
      return failed(io, json, { label, code, message: `${message}; your text is in ${copy}` });
    };
    try {
      writeFileSync(copy, before, { mode: 0o600 });
      try {
        await (io.editor ?? ((each: string) => runEditor(io.env, each, json)))(copy);
      } catch (error) {
        if (!(error instanceof Error) || readFileSync(copy, "utf8") === before) throw error;
        return keptFailure("edit failed", "memory.failed", error.message);
      }
      let text: string;
      try {
        // Fatal, so bytes that aren't UTF-8 aren't silently turned into U+FFFD and written back.
        text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(readFileSync(copy));
      } catch (error) {
        if (!(error instanceof TypeError)) throw error;
        return keptFailure("edit failed", "memory.failed", "the edited text isn't UTF-8");
      }
      if (text === before) {
        if (json) await printJson({ change: null }, io.stdout);
        else await io.stdout.write(`${forTerminal(path, io.stdout)} is unchanged\n`);
        return 0;
      }
      const change: JsonObject =
        file === null ? { op: "create", path, text } : { op: "rewrite", path, text, if_hash: file.hash };
      const id = changeId();
      let applied: Applied;
      try {
        applied = await session.apply({ id, change, author: userAuthor(io), signal: stopOf(io) });
      } catch (error) {
        if (!(error instanceof Error)) throw error;
        return keptFailure("edit failed", "memory.failed", error.message);
      }
      if (!applied.ok) return keptFailure("edit refused", notAppliedCode(applied), applied.reason);
      if (json) await printJson({ change: id, version: applied.version }, io.stdout);
      else {
        await io.stdout.write(`edited ${forTerminal(path, io.stdout)}; the memory's version is ${applied.version}\n`);
      }
      return 0;
    } finally {
      if (!keep) rmSync(folder, { recursive: true, force: true });
    }
  });
}

/** The ways to edit a VectorDB store, for a usage error. */
const STORE_EDITS = "give --add TEXT, --id N with --text TEXT or --fields JSON, or --delete N";

/**
 * Return the `--fields JSON` object, read as yian reads JSON (an int stays an int), or `undefined`
 * when it isn't given.
 *
 * @throws {UsageError} When it isn't a JSON object.
 */
function fieldsOption(text: string | undefined): JsonObject | undefined {
  if (text === undefined) return undefined;
  let value: unknown = null;
  try {
    value = parseJson(text, "plain");
  } catch {
    // Not JSON: refused below like any other non-object.
  }
  if (!isRecord(value)) throw new UsageError("Invalid value for --fields: give a JSON object");
  return value as JsonObject;
}

/**
 * Return item `id` of the store `session` is open on, as its `read` gives it, or the reason it
 * can't be read (`item 9 doesn't exist`, say).
 */
async function readItem(session: MemorySession, id: bigint, signal: AbortSignal): Promise<JsonObject | string> {
  try {
    return (await session.call("read", { id }, { signal })) as JsonObject;
  } catch (error) {
    if (isReportedToolError(error) && error instanceof Error) return error.message;
    throw error;
  }
}

/**
 * Show the runs on this machine whose index records the memory `identity`, whose logs may hold
 * copies of what a change takes out for good, and that runs elsewhere can't be seen; return them.
 */
async function listRunsUsing(command: ParsedArgs, io: CliIo, identity: string): Promise<RunIndexRow[]> {
  const runs = runsUsing(io, identity);
  const unseen = "yian can't see runs on other machines or in a host's own logs";
  const heading = `the runs on this machine that used ${identity}; their logs may hold copies:`;
  const none = `no run on this machine used ${identity}; ${unseen}`;
  await showListing(command, io, runs.length === 0 ? [none] : [heading, ...runLines(io, runs), unseen]);
  return runs;
}

/**
 * `yian memory edit` of a VectorDB store: `--add TEXT` adds an item, `--id N` changes item N's text
 * (`--text`), fields (`--fields`) or both, and `--delete N` deletes it, each as the user and against
 * the item's version: `--if-version V`, the one the person saw, else the one read just before.
 * `--fields` is a JSON object, the fields a typed store's item holds. A delete takes the item and
 * its history for good, so it first lists the runs that used the store and asks, as erase does.
 * Prints `<added|edited|deleted> item <id>` and the new version (`--json`: `{change, version,
 * item}`, and a delete's `runs`, as erase's); an item that can't be read, or a change the store
 * refuses, prints `edit refused: <reason>`, and a no to the delete `delete cancelled: nothing
 * deleted`; each exits 1.
 *
 * @throws {UsageError} For `--file`, anything but exactly one of the three, `--fields` that isn't a
 *   JSON object, `--if-version` with `--add`, and a change the store can't take (an add to a typed
 *   store without fields, say).
 */
async function editStore(command: ParsedArgs, io: CliIo, session: MemorySession): Promise<number> {
  const json = command.options["json"] === true;
  const { add, id, text, delete: gone, file } = command.options as Record<string, string | number | undefined>;
  if (file !== undefined) throw new UsageError(`Invalid value for --file: --file is a FileMemory's; ${STORE_EDITS}`);
  const fields = fieldsOption(command.options["fields"] as string | undefined);
  const actions = [add !== undefined, id !== undefined || text !== undefined, gone !== undefined];
  if (actions.filter(Boolean).length !== 1 || (id !== undefined && text === undefined && fields === undefined)) {
    throw new UsageError(`Invalid value: ${STORE_EDITS}`);
  }
  if (gone !== undefined && fields !== undefined) {
    throw new UsageError("Invalid value for --fields: --fields goes with --add or --id");
  }
  const pinned = command.options["if-version"] as number | undefined;
  if (add !== undefined && pinned !== undefined) {
    throw new UsageError("Invalid value for --if-version: --if-version goes with --id or --delete");
  }
  const signal = stopOf(io);
  let change: JsonObject;
  let verb: string;
  // The runs a delete listed, which its document names as erase's does.
  let runs: RunIndexRow[] | null = null;
  if (add !== undefined) {
    change = { op: "add", text: String(add), ...(fields === undefined ? {} : { fields }) };
    verb = "added";
  } else {
    const item = BigInt((id ?? gone) as number);
    // Read before anything is listed or asked: an item that isn't there needs no question.
    const current = await readItem(session, item, signal);
    if (typeof current === "string") {
      return failed(io, json, { label: "edit refused", code: "memory.refused", message: current });
    }
    // Without --if-version, against the version read now: a run that changes the item meanwhile
    // makes it a conflict.
    const version = pinned === undefined ? current["version"]! : BigInt(pinned);
    // A stale --if-version conflicts at once, before a delete lists runs and asks.
    const now = String(current["version"]);
    if (String(version) !== now) {
      const message = `item ${String(item)} changed since it was read: its version is ${now}, not ${String(version)}`;
      return failed(io, json, { label: "edit refused", code: "memory.conflict", message });
    }
    const edited: JsonObject = fields === undefined ? {} : { fields };
    if (text !== undefined) edited["text"] = String(text);
    change =
      id !== undefined
        ? { op: "edit", id: item, if_version: version, ...edited }
        : { op: "delete", id: item, if_version: version };
    verb = id !== undefined ? "edited" : "deleted";
    if (gone !== undefined) {
      const { identity } = session.info;
      runs = await listRunsUsing(command, io, identity);
      const question = `Delete item ${String(item)} from ${identity}? Its text and history go, and it can't be undone.`;
      if (!(await goesOn(command, io, question))) {
        return failed(io, json, { label: "delete cancelled", code: "memory.cancelled", message: "nothing deleted" });
      }
    }
  }
  const changed = changeId();
  let applied: Applied;
  try {
    applied = await session.apply({ id: changed, change, author: userAuthor(io), signal });
  } catch (error) {
    // The store checks the change before anything is written: a typed store's add needs fields.
    if (error instanceof TypeError) throw new UsageError(`Invalid value: ${error.message}`);
    throw error;
  }
  if (!applied.ok) {
    return failed(io, json, { label: "edit refused", code: notAppliedCode(applied), message: applied.reason });
  }
  const item = add !== undefined ? applied.result["id"]! : change["id"]!;
  if (json) {
    const listed = runs === null ? {} : { runs: runsJson(io, runs) };
    await printJson({ change: changed, version: applied.version, item, ...listed }, io.stdout);
  }
  else await io.stdout.write(`${verb} item ${String(item)}; the memory's version is ${applied.version}\n`);
  return 0;
}

/**
 * Return the runs in `~/.yian/runs` whose index rows record the memory `identity`, by start time,
 * the index updated first (a log it can't read is skipped quietly; `yian status` reports it).
 *
 * @throws What `updateRunIndex` and `readRunIndex` throw.
 */
function runsUsing(io: CliIo, identity: string): RunIndexRow[] {
  const runsDir = defaultRunsDir(io.env);
  if (!existsSync(runsDir)) return [];
  withWarnings(() => {}, () => updateRunIndex(runsDir, { timeoutMs: 1000 }));
  return readRunIndex(runsDir).filter((row) => row.memories.some((memory) => memory.identity === identity));
}

/** `runs` as `--json` lists them: each run's id, status, start time and log. */
function runsJson(io: CliIo, runs: readonly RunIndexRow[]): Record<string, unknown>[] {
  const runsDir = defaultRunsDir(io.env);
  return runs.map((row) => ({
    run_id: row.runId,
    status: row.status,
    started_at: row.startedAt,
    log: join(runsDir, row.runId, "log.jsonl"),
  }));
}

/** `runs` as lines, each with its id, status, start time and log. */
function runLines(io: CliIo, runs: readonly RunIndexRow[]): string[] {
  return runsJson(io, runs).map((run) => `  ${Object.values(run).map(String).join("  ")}`);
}

/**
 * Show `lines`, a command's listing before it asks, where the person reads them: on stdout, or
 * under `--json` on stderr when the command asks (stdout holds only the document), and nowhere
 * when it doesn't ask, since the document holds them.
 */
async function showListing(command: ParsedArgs, io: CliIo, lines: readonly string[]): Promise<void> {
  if (command.options["json"] === true && command.options["yes"] === true) return;
  const out = command.options["json"] === true ? io.stderr : io.stdout;
  await out.write(`${forTerminal(lines.join("\n"), out)}\n`);
}

/**
 * Refuse, before anything is shown, a command that asks first when it runs off a terminal without
 * `--yes`.
 *
 * @throws {UsageError} Then.
 */
function checkAsks(command: ParsedArgs, io: CliIo, verb: string): void {
  if (command.options["yes"] !== true && !atTerminal(io)) {
    throw new UsageError(`Invalid value: ${verb} asks first; off a terminal, pass --yes`);
  }
}

/** Whether the person goes on: `--yes`, or `Yes` to `question` at the terminal (`No` first). */
async function goesOn(command: ParsedArgs, io: CliIo, question: string): Promise<boolean> {
  if (command.options["yes"] === true) return true;
  const terminal = new Terminal({ input: io.stdin, output: io.stderrStream });
  try {
    return (await terminal.askChoice(question, ["No", "Yes"], { signal: stopOf(io) })) === "Yes";
  } finally {
    terminal.close();
  }
}

/**
 * `yian memory erase FLOW NAME FILE` (or `--at PATH FILE`; a VectorDB store's item id in place of
 * `FILE`): list the runs on this machine whose index records the memory (their logs may hold
 * copies of what is erased, and deleting them is the person's choice), say that runs elsewhere
 * can't be seen, ask (`--yes` doesn't; off a terminal it is required), then erase the file (or
 * item), or with `--text` every occurrence of that text in the file, from the memory and its
 * history, as the user, and print the new version and the undos the erase disabled. A no prints
 * `nothing erased`, and an item that doesn't exist `erase refused: <reason>` before anything is
 * listed or asked; each exits 1. `--json` prints `{runs, version, disabled_undos}`.
 */
export async function memoryErase(command: ParsedArgs, io: CliIo): Promise<number> {
  const json = command.options["json"] === true;
  const { named, value: given } = namedWith(command, "target");
  const text = command.options["text"] as string | undefined;
  if (text === "") throw new UsageError("Invalid value for --text: give the text to erase");
  checkAsks(command, io, "erase");
  return onMemory(command, io, named, async (session, { memory }) => {
    const { identity } = session.info;
    // Before anything is listed or asked: a target erase can't take would only fail after the yes.
    const { target, what } = eraseTarget(memory, session, given, text);
    if (memory instanceof VectorDBMemory) {
      const item = await readItem(session, target["item"] as bigint, stopOf(io));
      if (typeof item === "string") {
        return failed(io, json, { label: "erase refused", code: "memory.refused", message: item });
      }
    }
    const runs = await listRunsUsing(command, io, identity);
    if (!(await goesOn(command, io, `Erase ${what} from ${identity}? It can't be undone.`))) {
      return failed(io, json, { label: "erase cancelled", code: "memory.cancelled", message: "nothing erased" });
    }
    const erased = await session.erase({ id: changeId(), target, author: userAuthor(io), signal: stopOf(io) });
    const disabled = erased.disabledUndos;
    if (json) {
      await printJson({ runs: runsJson(io, runs), version: erased.version, disabled_undos: disabled }, io.stdout);
      return 0;
    }
    const undos = disabled.length === 0 ? "it disabled no undo" : `undos it disabled: ${disabled.join(", ")}`;
    const lines = [`erased ${what}; the memory's version is ${erased.version}`, undos];
    await io.stdout.write(`${forTerminal(lines.join("\n"), io.stdout)}\n`);
    return 0;
  });
}

/**
 * Return what erase takes out of `memory` for its argument `given`, and how a line names it: a
 * file of a FileMemory (with `text`, that text in it), or an item of a store, by its id.
 *
 * @throws {UsageError} For a path that can't be a file of the memory, an item id that isn't one,
 *   or `--text` on a store.
 */
function eraseTarget(
  memory: CliMemory,
  session: MemorySession,
  given: string,
  text: string | undefined,
): { target: JsonObject; what: string } {
  if (memory instanceof VectorDBMemory) {
    if (text !== undefined) {
      throw new UsageError(
        "Invalid value for --text: --text is a FileMemory's; a VectorDBMemory's TARGET is an item's id",
      );
    }
    if (!/^[1-9][0-9]*$/.test(given)) {
      throw new UsageError("Invalid value for 'TARGET': a VectorDBMemory's TARGET is an item's id");
    }
    return { target: { item: BigInt(given) }, what: `item ${given}` };
  }
  const why = pathProblem(given, Number(session.info.settings["max_depth"]));
  if (why !== null) {
    throw new UsageError(`Invalid value for 'TARGET': \`${given}\` can't be a file of the memory: ${why}`);
  }
  return text === undefined
    ? { target: { path: given }, what: given }
    : { target: { path: given, text }, what: `${JSON.stringify(text)} from ${given}` };
}

/** The index statuses of a run that hasn't ended, whose resume would go on with the memory. */
const UNFINISHED: ReadonlySet<string> = new Set(["running", "waiting", "stopped", "crashed"]);

/**
 * `yian memory reset`: list the unfinished runs on this machine whose index records the memory
 * (waiting, stopped or crashed: a resume goes on with the emptied memory), ask (`--yes` doesn't,
 * and off a terminal it is required), then empty it: its files and history go, its identity
 * stays. A run running on it now refuses the reset (`memory.refused`); a no prints `nothing
 * reset`; either exits 1. `--json` prints `{identity, runs}`.
 */
export async function memoryReset(command: ParsedArgs, io: CliIo): Promise<number> {
  const json = command.options["json"] === true;
  checkAsks(command, io, "reset");
  return onMemory(command, io, namedOf(command), async (session, target) => {
    const { identity } = session.info;
    const runs = runsUsing(io, identity).filter((row) => UNFINISHED.has(row.status));
    // A live engine reads and writes the memory as it goes; emptying it under the run would mix
    // the two. A waiting, stopped or crashed run takes the emptied memory as it resumes.
    const live = runs.find((row) => row.status === "running");
    if (live !== undefined) {
      const message = `run ${live.runId} is running on this memory; stop it first`;
      return failed(io, json, { label: "reset refused", code: "memory.refused", message });
    }
    const heading = `the unfinished runs on this machine that use ${identity}`;
    await showListing(
      command,
      io,
      runs.length === 0
        ? [`no unfinished run on this machine uses ${identity}`]
        : [`${heading}; a resume goes on with the emptied memory:`, ...runLines(io, runs)],
    );
    let deletes: string;
    if (target.memory instanceof VectorDBMemory) {
      const { count } = (await target.memory.stored({ signal: stopOf(io) }))!;
      deletes = `This deletes ${counted(count, "item")} and its history.`;
    } else {
      const files = membersOf(session, target.location).map((file) => file.path);
      const named = files.length === 0 ? "" : ` (${files.slice(0, 3).join(", ")}${files.length > 3 ? ", …" : ""})`;
      deletes = `This deletes ${counted(files.length, "file")}${named} and its history.`;
    }
    const question = `Empty ${identity} at ${target.location}? ${deletes}`;
    if (!(await goesOn(command, io, question))) {
      return failed(io, json, { label: "reset cancelled", code: "memory.cancelled", message: "nothing reset" });
    }
    await target.memory.reset({ signal: stopOf(io) });
    if (json) await printJson({ identity, runs: runsJson(io, runs) }, io.stdout);
    else await io.stdout.write(`emptied ${forTerminal(identity, io.stdout)}\n`);
    return 0;
  });
}

/**
 * Return `memory` as a VectorDB store for the store-only command `command`.
 *
 * @throws {UsageError} When it is a FileMemory.
 */
function storeOnly(command: string, memory: CliMemory, session: MemorySession): VectorDBMemory {
  if (memory instanceof VectorDBMemory) return memory;
  throw new UsageError(`Invalid value: ${command} is a VectorDBMemory's; ${session.info.identity} is a FileMemory`);
}

/**
 * `yian memory reembed --embedding PROVIDER/MODEL`: embed every item of a VectorDB store again with
 * that model, under the store's lock, then record it as the store's model (`--json`: `{identity,
 * embedding}`). A FileMemory is refused.
 *
 * @throws {UsageError} Without `--embedding`, or for a FileMemory.
 */
export async function memoryReembed(command: ParsedArgs, io: CliIo): Promise<number> {
  const embedding = embeddingFlag(command.options["embedding"] as string | undefined);
  if (embedding === null) throw new UsageError("Invalid value: reembed needs --embedding provider/model");
  return onMemory(command, io, namedOf(command), async (session, { memory }) => {
    const store = storeOnly("reembed", memory, session);
    await store.reembed({ embedding, embed: io.embed ?? defaultEmbed(io.env), signal: stopOf(io) });
    const { identity } = session.info;
    const model = `${embedding.provider}/${embedding.model}`;
    if (command.options["json"] === true) await printJson({ identity, embedding: model }, io.stdout);
    else await io.stdout.write(`${forTerminal(`re-embedded ${identity} with ${model}`, io.stdout)}\n`);
    return 0;
  });
}

/**
 * `yian memory compact`: rebuild a VectorDB store's file under its lock, giving back the space
 * deleted items and history took (`--json`: `{identity}`). A FileMemory is refused.
 *
 * @throws {UsageError} For a FileMemory.
 */
export async function memoryCompact(command: ParsedArgs, io: CliIo): Promise<number> {
  return onMemory(command, io, namedOf(command), async (session, { memory }) => {
    await storeOnly("compact", memory, session).compact({ signal: stopOf(io) });
    const { identity } = session.info;
    if (command.options["json"] === true) await printJson({ identity }, io.stdout);
    else await io.stdout.write(`${forTerminal(`compacted ${identity}`, io.stdout)}\n`);
    return 0;
  });
}
