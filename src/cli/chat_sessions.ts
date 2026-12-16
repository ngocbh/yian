/**
 * The earlier `yian chat` sessions of a folder, which `/resume`, `--resume` and `--continue` go
 * on from, and the person's `/model` actions.
 *
 * A session is a run of the bundled chat flow whose recorded flow folder is the folder the chat
 * works in (`chat.ts` loads the flow there), and whose run id names no flow it started
 * (`chatOf`). The run index finds them; each one's log gives its name, first user line, model and
 * message count, and its fold the transcript a new chat starts from.
 *
 * Knows about: the run index, the run log's records and its fold, the bundled chat flow's names
 * and the waiting children `chat.ts` prints.
 */

import { realpathSync } from "node:fs";
import { join } from "node:path";

import type { WaitingChild } from "../child_flows.ts";
import type { Env } from "../defaults.ts";
import { compareCodeUnits } from "../diagnostics.ts";
import { LLM_CONFIG_STEP } from "../nodes/contracts.ts";
import { withWarnings } from "../platform.ts";
import { copyRunMedia, foldRunLog } from "../run.ts";
import {
  InboxWithdrawnRecord,
  iterRunRecords,
  NodeStepRecord,
  PoolCommitRecord,
  RunStartedRecord,
} from "../runtime/log.ts";
import { readRunIndex, type RunIndexRow, updateRunIndex } from "../runtime/run_index.ts";
import type { JsonObject } from "../typesys/json.ts";
import { FileRef, toHost } from "../typesys/values.ts";
import { CHAT_FLOW_FILE, CHAT_FLOW_ID, CHAT_INBOX, CHAT_PERSON, CHAT_QUEUE } from "./run.ts";
import { sanitize } from "./sanitize.ts";
import type { PickChoice } from "./terminal.ts";

/** How many earlier chats `chatSessions` lists at most, the newest. */
const SESSIONS_LISTED = 20;

/** The `-r<n>` the child-flow toolkit adds to its owner's run id for each child, at the end of a run id. */
const CHILD_SUFFIXES = /(?:-r\d+)+$/;

/**
 * The run id of the chat that run `runId` belongs to, by `yian chat`'s naming: the toolkit names a
 * flow a chat starts `<chat's run id>-r<n>`, and a run that flow starts `<its run id>-r<m>`, so
 * `4f1c-r1-r3` is chat `4f1c`'s. A chat's own run id, a fresh one with no such suffix, is its own.
 */
export function chatOf(runId: string): string {
  return runId.replace(CHILD_SUFFIXES, "");
}

/** A model the assistant's replies use, and the name of the connection they call it on. */
export interface ModelChoice {
  readonly connection: string;
  /** The connection's provider as the model was chosen; absent when it isn't known, as from an older chat's log. */
  readonly provider?: string;
  readonly model: string;
}

/** `choice` as the chat shows it. */
export function choiceName({ connection, model }: ModelChoice): string {
  return `${connection}/${model}`;
}

/** The tool a `/model` action names (`chat.yaml`'s turn reads it so). */
const MODEL_TOOL = "/model";

/**
 * The message `/model` sends to the chat's inbox for `choice`: `person`'s action, its arguments
 * the connection, its provider and the model.
 */
export function modelMessage({ connection, provider, model }: ModelChoice, person: string): Record<string, unknown> {
  const chosen = { connection, ...(provider !== undefined && { provider }), model };
  return { role: "user", author: person, parts: [{ type: "action", tool: MODEL_TOOL, arguments: chosen }] };
}

/** The text of a message's single text part, or null. */
function onlyText(message: unknown): string | null {
  const parts = (message as { parts?: unknown } | null)?.parts;
  if (!Array.isArray(parts) || parts.length !== 1) return null;
  const part = parts[0] as { type?: unknown; text?: unknown };
  return part.type === "text" && typeof part.text === "string" ? part.text : null;
}

/**
 * The model a message sent to the chat chooses (`person`'s `/model` action), or null for any other
 * message.
 */
export function chosenModel(message: unknown, person: string): ModelChoice | null {
  const { author, parts } = (message ?? {}) as { author?: unknown; parts?: unknown };
  if (author !== person || !Array.isArray(parts) || parts.length !== 1) return null;
  const part = parts[0] as { type?: unknown; tool?: unknown; arguments?: unknown };
  return part.type === "action" && part.tool === MODEL_TOOL ? recordedModel(part.arguments) : null;
}

/** The keys of what the user and the runs the chat started send it. */
const LINE_KEYS: ReadonlySet<string> = new Set([`__start__.${CHAT_INBOX}`, `__start__.${CHAT_QUEUE}`]);

/**
 * The line the user sent that `message`, sent to the chat, is: its text, and whether it held more, such as an
 * image; null for a run's report or an action.
 */
function typedLine(message: unknown): { text: string; more: boolean } | null {
  const { author, parts } = (message ?? {}) as { author?: unknown; parts?: unknown };
  if (author != null || !Array.isArray(parts)) return null;
  const texts = parts.flatMap((part) => (part?.type === "text" && typeof part.text === "string" ? [part.text] : []));
  return { text: texts.join("\n"), more: texts.length < parts.length };
}

/** Whether `message`, sent to the chat, is a run's report: signed, and more than actions. */
function isReport(message: unknown): boolean {
  const { author, parts } = (message ?? {}) as { author?: unknown; parts?: unknown };
  return author != null && Array.isArray(parts) && parts.some((part) => part?.type !== "action");
}

/** An earlier chat, as `/resume` lists it. */
export interface ChatSession {
  readonly runId: string;
  readonly log: string;
  /** When it started, as its log records it. */
  readonly startedAt: string;
  /** The first line the user typed. */
  readonly firstLine: string;
  /**
   * The name the chat gave itself, or kept from the chat it went on from; empty when naming gave
   * none, and null until it was tried.
   */
  readonly title: string | null;
  /**
   * The messages it started with (`spokenCount`), and the lines the user typed in it and the
   * replies to them.
   */
  readonly messages: number;
  /** The model it chose, or else the one its last reply used; null when the log doesn't say. */
  readonly model: ModelChoice | null;
  /**
   * The model it chose, with `/model` or as it started from an earlier chat's choice; null when it
   * ran on the defaults, which a chat going on from it then uses too.
   */
  readonly chosen: ModelChoice | null;
}

/**
 * The messages of `history` (a transcript's turns) the user and the assistant said: those with a
 * text part, not a tool call's or its result's alone; 0 for anything but a list of turns.
 */
export function spokenCount(history: unknown): number {
  if (!Array.isArray(history)) return 0;
  const spoken = (message: unknown): boolean => {
    const { role, parts } = (message ?? {}) as { role?: unknown; parts?: unknown };
    const said = role === "user" || role === "assistant";
    return said && Array.isArray(parts) && parts.some((part) => part?.type === "text");
  };
  return history.flat().filter(spoken).length;
}

/** The choice a recorded `{connection, provider, model}` is, the provider absent in older logs; null for anything else. */
function recordedModel(recorded: unknown): ModelChoice | null {
  const { connection, provider, model } = (recorded ?? {}) as Record<string, unknown>;
  if (typeof connection !== "string" || typeof model !== "string") return null;
  return { connection, ...(typeof provider === "string" && { provider }), model };
}

/** Where a record the cheap pass over a log found sits, so it can be read alone. */
type Spot = { readonly after: { afterOffset: number; afterSeq: number; runId: string } | null };

/** The record at `spot` in `log`, built and checked. */
function recordAt(log: string, spot: Spot): unknown {
  for (const entry of iterRunRecords(log, spot.after ?? {})) return entry.envelope.record;
  return null;
}

/** A turn's call that answers it, and the node that gives the chat its name, in its log. */
const ANSWERED = /^chat#\d+\/answered$/;
const TITLED = /^chat#\d+\/titled\/named$/;

/**
 * Read the session in `log`: its first user line and models; null when it isn't the bundled chat's
 * or the user typed nothing in it. A line taken back (`withdraw`) is no line of the chat's. A first
 * pass reads only where the records are; then only the run's start, the sends, the withdrawals and
 * the reply's last steps are built.
 */
function readSession(row: RunIndexRow, log: string): ChatSession | null {
  let start: Spot | null = null;
  const sends: (Spot & { seq: number })[] = [];
  const withdrawals: Spot[] = [];
  const replySteps: Spot[] = [];
  const titled: Spot[] = [];
  let replies = 0;
  let after: Spot["after"] = null;
  for (const entry of iterRunRecords(log, { payloads: false })) {
    const spot = { after };
    const commit = entry.kind === "pool_commit" ? (entry.nodeId ?? "") : null;
    if (entry.kind === "run_started") start = spot;
    else if (commit === "__start__") sends.push({ ...spot, seq: entry.seq });
    else if (entry.kind === "inbox_withdrawn") withdrawals.push(spot);
    else if (commit !== null && ANSWERED.test(commit)) replies++;
    else if (commit !== null && TITLED.test(commit)) titled.push(spot);
    else if (entry.kind === "node_step" && entry.nodeId?.endsWith("/answered/reply")) {
      replySteps.push(spot);
    }
    after = { afterOffset: entry.end, afterSeq: entry.seq, runId: entry.runId };
  }
  const started = start === null ? null : recordAt(log, start);
  if (!(started instanceof RunStartedRecord)) return null;
  const text = started.flow?.files[started.flow.root]?.text ?? "";
  const ours = new RegExp(`^id: ${CHAT_FLOW_ID}$`, "m").test(text);
  if (started.flow?.root !== CHAT_FLOW_FILE || !ours) return null;
  let chosen: ModelChoice | null = null;
  let firstLine: string | null = null;
  let title: string | null = null;
  let lines = 0;
  // The messages it started with, from an earlier chat.
  let seeded = 0;
  const taken = new Set(
    withdrawals.flatMap((spot) => {
      const record = recordAt(log, spot);
      return record instanceof InboxWithdrawnRecord ? record.events : [];
    }),
  );
  for (const spot of sends) {
    if (taken.has(spot.seq)) continue;
    const record = recordAt(log, spot);
    if (!(record instanceof PoolCommitRecord)) continue;
    const value = record.value?.value as Record<string, unknown> | undefined;
    if (record.key === "__start__") {
      chosen = recordedModel(value?.["model"]) ?? chosen;
      title = typeof value?.["title"] === "string" ? value["title"] : title;
      const transcript = value?.["transcript"] as { history?: unknown } | null | undefined;
      seeded = spokenCount(transcript?.history) || seeded;
    } else if (LINE_KEYS.has(record.key)) {
      const choice = chosenModel(value, CHAT_PERSON);
      if (choice !== null) chosen = choice;
      else if (value?.["author"] == null) {
        lines++;
        firstLine ??= onlyText(value);
      }
    }
  }
  // The first name given: a chat is named once.
  for (const spot of titled) {
    const named = recordAt(log, spot);
    if (named instanceof PoolCommitRecord && typeof named.value?.value === "string") {
      title = named.value.value;
      break;
    }
  }
  if (firstLine === null || row.startedAt === null) return null;
  // The reply's last model call: its config step is among its last few steps.
  let used: ModelChoice | null = null;
  for (let i = replySteps.length - 1; i >= 0 && used === null; i--) {
    const step = recordAt(log, replySteps[i]!);
    if (step instanceof NodeStepRecord && step.step["kind"] === LLM_CONFIG_STEP) {
      const { connection: asked, _connection: bound, model } = step.step["effective_llm_config"] as JsonObject;
      const { name, provider } = (bound ?? {}) as JsonObject;
      used = recordedModel({ connection: name, provider, model });
      // An older pick names no provider: this connection's, by the name it was asked for or its own then.
      if (used !== null && chosen !== null && [asked, name].includes(chosen.connection)) chosen = { provider: used.provider, ...chosen };
    }
  }
  const { runId, startedAt } = row;
  const messages = seeded + lines + replies;
  return { runId, log, startedAt, firstLine, title, messages, model: chosen ?? used, chosen };
}

/** The real path of `path`, or `path` when it doesn't resolve. */
function real(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return path;
  }
}

/**
 * Bring the run index of `runsDir` up to date, waiting at most a second for another update, and
 * return its rows; a failed update leaves the rows as they were.
 */
function indexRows(runsDir: string): RunIndexRow[] {
  try {
    withWarnings(() => {}, () => updateRunIndex(runsDir, { timeoutMs: 1000 }));
  } catch {
    // The rows as the last update left them still list every chat that ended before it.
  }
  try {
    return withWarnings(() => {}, () => readRunIndex(runsDir));
  } catch {
    return [];
  }
}

/**
 * The `yian chat` sessions started in the folder `root` whose runs are in `runsDir`, newest first,
 * that the user typed in and that no chat holds now, at most `SESSIONS_LISTED` of them. A log
 * that can't be read is left out, and so is a run a chat started (`chatOf`).
 */
export function chatSessions(runsDir: string, root: string): ChatSession[] {
  const flow = join(real(root), CHAT_FLOW_FILE);
  const rows = indexRows(runsDir).filter(
    (row) => chatOf(row.runId) === row.runId && row.flow === flow && row.status !== "running",
  );
  // Newest first, so the logs are read only until enough chats are found.
  const newer = (a: RunIndexRow, b: RunIndexRow) =>
    compareCodeUnits(b.startedAt ?? "", a.startedAt ?? "") || compareCodeUnits(b.runId, a.runId);
  rows.sort(newer);
  const sessions: ChatSession[] = [];
  for (const row of rows) {
    if (sessions.length === SESSIONS_LISTED) break;
    let session: ChatSession | null;
    try {
      session = readSession(row, join(runsDir, row.runId, "log.jsonl"));
    } catch {
      // A log that can't be read isn't a chat to go on from.
      continue;
    }
    if (session !== null) sessions.push(session);
  }
  return sessions;
}

/** What a new chat starts from: an earlier one's transcript and model, and its children left. */
export interface SessionSeed {
  /** Its run log, beside which the media files its messages hold are. */
  readonly log: string;
  /** Its summary, and its messages as turns. */
  readonly transcript: { summary: string; history: unknown[][] };
  readonly model: ModelChoice | null;
  /** Its name, which the new chat keeps (`ChatSession.title`). */
  readonly title: string | null;
  /** Its message count (`ChatSession.messages`), which `/resume` showed. */
  readonly messages: number;
  /** The earlier chat's child runs, and theirs (`chatOf`), left waiting or stopped; they aren't restarted. */
  readonly waiting: WaitingChild[];
  /** The lines the user typed that had no reply when it ended, oldest first, but those they took back. */
  readonly unanswered: readonly string[];
  /** Whether one of those lines held more than its text, such as an image, which `unanswered` doesn't keep. */
  readonly unkept: boolean;
}

/** The keys in the chat's run log of a turn's state, its history as it starts, and the messages its reply adds to it. */
const TURN_END = /^chat#\d+\/__end__$/;
const TURN_COMPACTED = /^chat#\d+\/compacted$/;
const TURN_ANSWERED = /^chat#\d+\/answered$/;

/** What a turn of the chat leaves: its transcript, the actions no reply read yet, and its name. */
interface TurnState {
  summary: string;
  history: unknown[][];
  noted?: unknown[];
  title?: string | null;
}

/**
 * The seed a new chat takes from `session`: its transcript as its last reply or turn left it (the summary,
 * and every turn's messages, the actions and the runs' reports no reply read joining the last), or as it
 * started when it had none, read by folding its log, and the model it chose, if it chose one; and its
 * children in `runsDir`, and theirs, left waiting or stopped.
 *
 * @throws What `foldRunLog` throws for a log it can't replay.
 */
export async function sessionSeed(
  session: Pick<ChatSession, "runId" | "log" | "title" | "chosen"> & { readonly messages?: number },
  runsDir: string,
  env: Env,
): Promise<SessionSeed> {
  const folded = await foldRunLog(session.log, { env });
  // Each built once the last is known: every turn's holds the whole history.
  let state = (): TurnState => ({ summary: "", history: [] });
  let compacted = state;
  // The user's lines that no reply answered yet, and the runs' reports, by seq; and those that the run has read.
  const lines = new Map<number, { text: string; more: boolean }>();
  const reports = new Map<number, unknown>();
  const read = new Set<number>();
  for (const { entry, value } of folded.records) {
    const record = entry.envelope.record;
    if (record instanceof InboxWithdrawnRecord) {
      for (const seq of record.events) {
        lines.delete(seq);
        reports.delete(seq);
      }
    }
    if (record instanceof NodeStepRecord && record.step["kind"] === "steer") {
      for (const seq of record.step["from"] as readonly bigint[]) read.add(Number(seq));
    }
    if (!(record instanceof PoolCommitRecord)) continue;
    for (const seq of record.take?.events ?? []) read.add(seq);
    if (LINE_KEYS.has(record.key)) {
      const typed = typedLine(record.value?.value);
      if (typed !== null) lines.set(entry.seq, typed);
      else if (value !== null && isReport(record.value?.value)) reports.set(entry.seq, toHost(value.value));
    }
    if (value === null) continue;
    const held = () => toHost(value.value);
    if (record.key === "__start__") {
      state = compacted = () => {
        const { transcript, title } = held() as { transcript: TurnState | null; title: string | null };
        return { summary: "", history: [], ...transcript, title };
      };
    } else if (TURN_COMPACTED.test(record.key)) compacted = held as () => TurnState;
    else if (TURN_ANSWERED.test(record.key)) {
      // The turn may stop after it, as it names the chat.
      const before = compacted;
      state = () => {
        const { summary, history } = before();
        return { summary, history: [...history, ...(held() as { turn: unknown[][] }).turn] };
      };
      for (const seq of read) {
        lines.delete(seq);
        reports.delete(seq);
      }
    } else if (TURN_END.test(record.key)) state = held as () => TurnState;
  }
  // A chat that predates noted actions has none.
  const { summary, history, noted = [], title: named = null } = state();
  // A turn of their own would use up one that compaction keeps.
  const late = [...noted, ...reports.values()];
  const turns = late.length === 0 ? history : [...history.slice(0, -1), [...(history.at(-1) ?? []), ...late]];
  const transcript = { summary, history: turns };
  // A run an authoring run started, the chat's child's child, is the chat's too.
  const waiting = indexRows(runsDir).flatMap((row): WaitingChild[] => {
    if (row.runId === session.runId || chatOf(row.runId) !== session.runId) return [];
    const log = join(runsDir, row.runId, "log.jsonl");
    if (row.status === "stopped" || row.status === "crashed") {
      return [{ run: row.runId, kind: "halted", log }];
    }
    if (row.status !== "waiting") return [];
    const tools = row.waits.filter((wait) => !wait.settled).map((wait) => wait.tool);
    const kind = tools.includes("ask") ? "question" : tools.includes("take") ? "inbox" : "timer";
    return [{ run: row.runId, kind, log }];
  });
  const title = session.title ?? named;
  const messages = session.messages ?? spokenCount(turns);
  const unanswered = [...lines.values()].flatMap(({ text }) => (text === "" ? [] : [text]));
  const unkept = [...lines.values()].some(({ more }) => more);
  return { log: session.log, transcript, model: session.chosen, title, messages, waiting, unanswered, unkept };
}

/**
 * Copy each media file the messages of `seed` hold into the run at `log`, whose folder must exist,
 * so the new chat's replies can read them. A file keeps its `uri`, so the messages go on naming it.
 *
 * @throws What `copyRunMedia` throws for a file it can't copy.
 */
export async function seedMedia(seed: SessionSeed, log: string): Promise<void> {
  for (const message of seed.transcript.history.flat()) {
    const parts = (message as { parts?: unknown } | null)?.parts;
    for (const part of Array.isArray(parts) ? parts : []) {
      const file: unknown = part?.type === "media" ? part.file : null;
      if (FileRef.isFileRef(file)) await copyRunMedia(file, seed.log, log);
    }
  }
}

/** Seconds in a minute, an hour and a day, and the days before a time ago is a date. */
const MINUTE_S = 60;
const HOUR_S = 3600;
const DAY_S = 86_400;
const DAYS_AGO = 30;

/** A UTC time as the run index records one, `2026-10-31T12:00:00.000Z`. */
const UTC_TIME = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.(\d{1,3})\d*)?Z$/;

/**
 * How long before `now` (milliseconds since the epoch) the UTC time `startedAt` was: `<n>s ago`,
 * `<n>m ago`, `<n>h ago` or `<n>d ago`, and from `DAYS_AGO` days its UTC date. A time after `now`
 * is `0s ago`, and text that isn't such a time is given back.
 */
export function timeAgo(startedAt: string, now: number): string {
  const parts = UTC_TIME.exec(startedAt);
  if (parts === null) return startedAt;
  const [year, month, day, hour, minute, second] = parts.slice(1, 7).map(Number) as number[];
  const millis = Number((parts[7] ?? "0").padEnd(3, "0"));
  const at = Date.UTC(year!, month! - 1, day, hour, minute, second, millis);
  const seconds = Math.max(0, Math.floor((now - at) / 1000));
  if (seconds < MINUTE_S) return `${seconds}s ago`;
  if (seconds < HOUR_S) return `${Math.floor(seconds / MINUTE_S)}m ago`;
  if (seconds < DAY_S) return `${Math.floor(seconds / HOUR_S)}h ago`;
  const days = Math.floor(seconds / DAY_S);
  return days < DAYS_AGO ? `${days}d ago` : startedAt.slice(0, 10);
}

/**
 * `session` as `/resume`'s picker offers it at `now`: its name (its first line until named), then
 * when it started, its message count and its model; a search matches its first line too.
 */
export function sessionChoice(session: ChatSession, now: number): PickChoice {
  // Text the user typed or a model wrote: its control and invisible characters shown, not drawn.
  const firstLine = sanitize(session.firstLine.replace(/\s+/g, " ").trim());
  const count = `${session.messages} message${session.messages === 1 ? "" : "s"}`;
  const model = session.model === null ? [] : [choiceName(session.model)];
  const detail = [timeAgo(session.startedAt, now), count, ...model].join(" · ");
  if (session.title === null || session.title === "") return { title: firstLine, detail };
  return { title: sanitize(session.title), detail, also: firstLine };
}
