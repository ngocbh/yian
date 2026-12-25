/**
 * The CLI's terminal: the prompts a run shows on the host's terminal, drawn with questionary's look
 * from keypresses, one widget at a time, always giving the terminal back in cooked mode.
 */

import { emitKeypressEvents, type Interface } from "node:readline";

import { compareCodePoints, reprText } from "../diagnostics.ts";
import { elementType } from "../expr/expressions.ts";
import { coerceParam } from "../nodes/binding.ts";
import { Parameter, ValueContract } from "../nodes/contracts.ts";
import type { QuestionSpec } from "../nodes/tool/questions.ts";
import { answerTypeOf, type ToolContext } from "../tools/context.ts";
import type { AskUserRequest } from "../tools/registry.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { type JsonValue, JSONDecodeError, parseJson } from "../typesys/json.ts";
import { shownTypeLabel } from "../typesys/types.ts";
import {
  buildValueAs,
  isDictType,
  isInboxType,
  isListKind,
  rejectDeepNesting,
  restrictUnion,
  type Type,
  TypeCheckError,
  unionField,
  type Value,
  ValueKind,
  writeAsText,
} from "../typesys/values.ts";
import { ANSI, cells, charCells, clip, columnsOf, fit, fitMiddle, mostCells, rowsOf, wrapLine } from "./cells.ts";
import { liveRows, type LiveRows, SYNC_OFF, SYNC_ON } from "./live_rows.ts";
import { box, userRows } from "./render.ts";
import { sanitize } from "./sanitize.ts";

/** Why a prompt stopped without an answer. */
type StopReason = "interrupt" | "eof" | "closed";

/** The input a `Terminal` reads keys from. */
type Input = NodeJS.ReadableStream & {
  isTTY?: boolean;
  isRaw?: boolean;
  setRawMode?(mode: boolean): unknown;
  readableEnded?: boolean;
  destroyed?: boolean;
};

/** The output a `Terminal` draws on: only `write`, `columns` and `rows` are used. */
type Output = Pick<NodeJS.WritableStream, "write"> & { columns?: number; rows?: number };

export interface TerminalOptions {
  /**
   * The clock the keys after a prompt opens are timed on, in milliseconds, which never goes back;
   * `performance.now`.
   */
  now?: () => number;
  /** Where keys come from; defaults to process.stdin. Raw mode is set only when it is a TTY. */
  input?: Input;
  /** Where prompts are drawn; defaults to process.stderr (stdout stays the run's result). */
  output?: Output;
  /** Called once when Ctrl-C ("interrupt") or the end of input ("eof") closes the terminal. */
  onStop?: (reason: "interrupt" | "eof") => void;
  /**
   * Called with true when a prompt turn takes the terminal and false when it gives it back, with
   * `printed` true when the turn left rows on the screen (a collapsed answer, an approval's card).
   */
  onActive?: (active: boolean, printed: boolean) => void;
  /**
   * Write each prompt once as it opens, with no escape codes or carriage returns, and leave the
   * input in cooked mode: for an output or input that isn't a terminal.
   */
  plain?: boolean;
  /** Draw a line entered at a framed prompt plain, without the user's band: for `NO_COLOR`. */
  noColor?: boolean;
  /** Keys typed ahead before this terminal (another's `typedAhead`), fed to its first widgets. */
  typed?: readonly Key[];
}

/** What `Terminal.approve` asks the user to approve. */
export interface ApproveRequest {
  /** What is to be done, such as `Write a.yaml`; the select's label, cut to one row. */
  title: string;
  /** More about it, written above the select; empty for none. */
  body: string;
  /** A unified diff of the change, or null for none. */
  diff: string | null;
  /** The answers, the approving one first and the rejecting one last. */
  choices: readonly string[];
  /** Ends the prompt, with no answer, when it aborts. */
  signal?: AbortSignal;
  /** Draw the body and diff as a framed card (`diffCard`), rather than as plain lines. */
  frame?: boolean;
  /** The choice preselected, one of `choices`; `APPROVAL_INITIAL` when absent. */
  preselect?: string;
}

/** A prompt ended because the terminal closed (Ctrl-C, end of input, or close()). */
export class TerminalStopped extends Error {
  override name = "TerminalStopped";
  /** What closed the terminal. */
  readonly reason: StopReason;

  /** Build the error for `reason`. */
  constructor(reason: StopReason) {
    super("terminal interaction stopped");
    this.reason = reason;
  }
}

/** One keypress, as the key loop hands it to a widget (or to a `watchKeys` editor). */
export interface Key {
  name: string | undefined;
  ctrl: boolean;
  meta: boolean;
  /** The text the key types, when it types any. */
  str: string | undefined;
  /** Whether Shift was held, on the keys the terminal says so for (Shift-Tab, say). */
  shift?: boolean;
  /**
   * Whether an Escape came just before the key, which the terminal merged into it (as Alt+key):
   * the Escape is dropped and the key is the one typed, so a prompt that must not take a key meant
   * after an Escape can tell.
   */
  escaped?: boolean;
  /**
   * Whether the key is a bracketed paste: one key, whose `str` holds all the text pasted, each
   * line break as `\n`.
   */
  paste: boolean;
}

/** How a widget or a turn ended without an answer: a stop, or its signal aborted. */
type Ending = StopReason | "aborted";

/** How a widget ended. */
type Outcome<T> = { value: T } | { stop: Ending } | { error: unknown };

/** One prompt's state and drawing; the key loop owns the terminal around it. */
interface Widget<T> {
  /** A multi-line label's lines above its last, written once above the frame (`labelPreface`). */
  preface: string;
  /** The frame's lines, styled; a `\n` inside one starts a new row. */
  lines(): string[];
  /** The cursor's line in the frame and that line's text before it, or null to hide the cursor. */
  cursor(): { row: number; before: string } | null;
  /** Apply one key; an outcome ends the widget. */
  key(key: Key): { value: T } | { stop: "interrupt" | "eof" } | undefined;
  /** The one line the frame collapses to once the widget has ended; null erases it and leaves none. */
  done(outcome: Outcome<T>): string | null;
  /**
   * For a plain terminal or a piped input, after a key: the error a refused answer drew, with the
   * typed text dropped so the next line is a fresh answer; undefined when nothing was refused.
   */
  refused?(): string | undefined;
  /** Whether an Enter now would answer nothing, only say so: a menu's, with nothing selected. */
  idle?(): boolean;
  /** The text typed so far, and `set` to put another in its place: a text prompt's. */
  text?(): string;
  set?(text: string): void;
  /** Calls `redraw` when the widget's lines change without a key; returns what stops it. */
  watch?(redraw: () => void): () => void;
  /** Drawn on the whole (alternate) screen, which the terminal gives back as it was. */
  screen?: boolean;
  /** Called once the widget has left the screen, before the turn behind it can draw. */
  closed?(): void;
  /**
   * Its rows stay drawn once it has ended, under the line it collapses to, for what draws on the
   * live rows next to repaint over rather than erase.
   */
  keeps?: boolean;
}

const ESC = "\x1b[";
const SHOW_CURSOR = `${ESC}?25h`;
const HIDE_CURSOR = `${ESC}?25l`;
const PASTE_ON = `${ESC}?2004h`;
const PASTE_OFF = `${ESC}?2004l`;
// The alternate screen: switching back restores the main screen and the cursor as they were.
const ALT_ON = `${ESC}?1049h`;
const ALT_OFF = `${ESC}?1049l`;

/**
 * `output` for a plain terminal: what is written loses its escape codes and carriage returns, and
 * a write left empty is skipped.
 */
function plainOutput(output: Output): Output {
  return {
    write(chunk: unknown, ...rest: unknown[]): boolean {
      const text = String(chunk).replace(ANSI, "").replaceAll("\r", "");
      if (text === "") return true;
      return (output.write as (...args: unknown[]) => boolean)(text, ...rest);
    },
    get columns() {
      return output.columns;
    },
  };
}

/** A unified diff's hunk header: where its old and new lines start. */
const HUNK = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/;

/**
 * `line` in rows of at most `width` cells on any terminal (`mostCells`), wrapped at its spaces
 * (`wrapLine`), each after the first set in by two. So text padded up to a row's end, such as a name
 * a model chose, never starts a row as a line of its own does.
 */
function hangingRows(line: string, width: number): string[] {
  const rows = wrapLine(line, Math.max(1, width - 2), mostCells);
  return rows.map(([start, end], i) => (i === 0 ? "" : "  ") + line.slice(start, end));
}

/**
 * The lines of an approval's card, `columns` wide: a box titled `title` holding `body` and then
 * `diff` (a unified diff) without its `---`/`+++` header, each line numbered (an old line's number
 * for a `-` line, the new one's otherwise), `-` lines red and `+` lines green, a dim `⋯` between
 * hunks; a title too long for the edge is cut in its middle. Long lines wrap at their spaces inside
 * the box, the rows after a line's first set in (`hangingRows`, or past the line number). The text
 * is drawn as it is given: sanitize it first.
 */
export function diffCard(title: string, body: string, diff: string, columns: number): string[] {
  const inner = Math.max(1, columns - 4);
  const rows: [string, string][] = [];
  const add = (text: string, codes: string | null, gutter = "") => {
    const lead = cells(gutter);
    for (const [i, [start, end]] of wrapLine(text, Math.max(1, inner - lead), mostCells).entries()) {
      const part = (i === 0 ? gutter : " ".repeat(lead)) + text.slice(start, end);
      rows.push([part, codes === null ? part : style(codes, part)]);
    }
  };
  const bodyLines = body === "" ? [] : body.replace(/\n$/, "").split("\n");
  for (const row of bodyLines.flatMap((line) => hangingRows(line, inner))) rows.push([row, row]);
  const lines = diff === "" ? [] : diff.replace(/\n$/, "").split("\n").filter((line) => !/^(---|\+\+\+) /.test(line));
  // The widest line number, for the gutter.
  let widest = 1;
  let oldLine = 0;
  let newLine = 0;
  for (const line of lines) {
    const hunk = HUNK.exec(line);
    if (hunk !== null) [oldLine, newLine] = [Number(hunk[1]), Number(hunk[2])];
    else if (line.startsWith("-")) widest = Math.max(widest, String(oldLine++).length);
    else if (line.startsWith("+") || line.startsWith(" ")) widest = Math.max(widest, String(newLine++).length);
  }
  if (body !== "" && lines.length > 0) add("", null);
  let hunks = 0;
  for (const line of lines) {
    const hunk = HUNK.exec(line);
    if (hunk !== null) {
      if (hunks++ > 0) add("⋯", "2");
      [oldLine, newLine] = [Number(hunk[1]), Number(hunk[2])];
    } else if (line.startsWith("-")) {
      add(line.slice(1), "31", `${String(oldLine++).padStart(widest)} - `);
    } else if (line.startsWith("+")) {
      add(line.slice(1), "32", `${String(newLine++).padStart(widest)} + `);
    } else if (line.startsWith(" ")) {
      oldLine++;
      add(line.slice(1), null, `${String(newLine++).padStart(widest)}   `);
    } else add(line, "2");
  }
  // The terminal's widgets draw in colour whatever the environment says, and so does the card.
  const card = box(rows, "cyan", { isTTY: true }, () => undefined, fitMiddle(title, Math.max(1, inner - 2)), inner);
  return card.split("\n");
}

/** Wrap `text` in the SGR `codes`. */
function style(codes: string, text: string): string {
  return `${ESC}${codes}m${text}${ESC}0m`;
}

/**
 * A prompt's head `? <label>`, with the dim `hint` after it when given. Of a multi-line label it
 * holds only the last line: the mark and the lines before are its `labelPreface`.
 */
function promptHead(mark: string, label: string, hint?: string): string {
  const lines = label.split("\n");
  const head = lines.length === 1 ? `${style("1;36", mark)} ${style("1", label)}` : style("1", lines.at(-1)!);
  return hint ? `${head} ${style("2", hint)}` : head;
}

/**
 * The lines of a multi-line label before its last, the first after the mark, each ending in
 * `\r\n`: written once above the frame, so a long label (a plan to approve) is never redrawn.
 * Empty for a one-line label.
 */
function labelPreface(mark: string, label: string): string {
  const lines = label.split("\n").slice(0, -1);
  return lines.map((line, i) => `${i === 0 ? `${style("1;36", mark)} ` : ""}${style("1", line)}\r\n`).join("");
}

/**
 * `index` (-1 for none) moved by an up (up, `k`, Ctrl-P) or down (down, `j`, Ctrl-N) key among
 * `count` rows, wrapping.
 */
function moved(key: Key, index: number, count: number): number {
  const by = step(key);
  if (by === -1) return (index <= 0 ? count : index) - 1;
  return by === 1 ? (index + 1) % count : index;
}

/** The rows `key` moves by: -1 for an up key, 1 for a down key (`moved`), 0 for any other. */
function step(key: Key): -1 | 0 | 1 {
  const up = key.ctrl ? key.name === "p" : !key.meta && (key.name === "up" || key.name === "k");
  const down = key.ctrl ? key.name === "n" : !key.meta && (key.name === "down" || key.name === "j");
  return up ? -1 : down ? 1 : 0;
}

/** The collapsed line `? <label> <answer>`, with nothing after the label when `answer` is empty. */
function collapsed(mark: string, label: string, answer: string): string {
  const head = promptHead(mark, label);
  return answer === "" ? head : `${head} ${style("36", answer)}`;
}

/** Whether `key` types text: printable characters, no control or meta modifier. */
function printable(key: Key): key is Key & { str: string } {
  return key.str !== undefined && key.str !== "" && !key.ctrl && !key.meta && !/[\x00-\x1f\x7f]/.test(key.str);
}

/** Whether `key` is Enter, as either name a terminal's bytes give it. */
export function isEnter(key: Key): boolean {
  return key.name === "return" || key.name === "enter";
}

/** A paste longer than this many lines goes into a `LineEditor` as one token. */
const PASTE_LINES = 3;
/** A paste longer than this many characters goes into a `LineEditor` as one token. */
const PASTE_CHARS = 800;
/** How long a paste pauses before Escape or Ctrl-C, as a key of its own, can end it. */
const PASTE_IDLE_MS = 500;
/** The characters a paste keeps; past them the rest of it is dropped. */
const PASTE_MAX_CHARS = 16_000_000;
/**
 * How long a lone Escape waits for a key to make Alt+key with. Readline's 500 ms would read a quick
 * Esc then Enter as Alt+Enter; a terminal sends a real Alt+key, or an arrow's sequence, as one chunk.
 */
const ESCAPE_CODE_TIMEOUT_MS = 50;

/** A paste a `LineEditor` holds as one token, `[Pasted text #<number> +<lines> lines]`. */
export interface PastedText {
  /** The text pasted, which the token stands for. */
  readonly text: string;
  /** The token's number among those of its message. */
  readonly number: number;
}

/** What a `LineEditor` holds: typed text and pasted tokens, in order. */
export type Draft = readonly (string | PastedText)[];

/** The lines `text` holds; a newline that ends it starts no line. */
function lineCount(text: string): number {
  return text.replace(/\n$/, "").split("\n").length;
}

/** The token a paste is drawn as: `[Pasted text #1 +40 lines]`. */
function pasteLabel(paste: PastedText): string {
  const lines = lineCount(paste.text);
  return `[Pasted text #${paste.number} +${lines} line${lines === 1 ? "" : "s"}]`;
}

/** Whether a paste of `text` goes into a `LineEditor` as a token rather than as text. */
function collapses(text: string): boolean {
  return lineCount(text) > PASTE_LINES || Array.from(text).length > PASTE_CHARS;
}

/**
 * `text` as a draft: one token when it is as long as a paste the input box collapses, else the
 * text.
 */
export function textDraft(text: string): Draft {
  return collapses(text) ? [{ text, number: 1 }] : [text];
}

/** The text `draft` stands for, each token expanded to its paste: what is sent. */
export function draftText(draft: Draft): string {
  return draft.map((part) => (typeof part === "string" ? part : part.text)).join("");
}

/** `draft` as it is shown, each token as its label: what is echoed. */
export function draftLabel(draft: Draft): string {
  return draft.map((part) => (typeof part === "string" ? part : pasteLabel(part))).join("");
}

/**
 * `drafts` as one draft: those holding anything, `between` (a space by default) between them,
 * their tokens numbered afresh from 1, since they become one message.
 */
export function joinDrafts(drafts: readonly Draft[], between = " "): Draft {
  const joined: (string | PastedText)[] = [];
  let number = 0;
  for (const draft of drafts.filter((each) => each.length > 0 && draftText(each) !== "")) {
    if (joined.length > 0) joined.push(between);
    for (const part of draft) {
      joined.push(typeof part === "string" ? part : { text: part.text, number: ++number });
    }
  }
  return joined;
}

/** One unit of a text widget: a character, or a pasted token, which the keys treat as one. */
type Unit = string | PastedText;

/** `draft` as units: each character of its text, each token whole. */
function unitsOf(draft: string | Draft): Unit[] {
  const parts: Draft = typeof draft === "string" ? [draft] : draft;
  return parts.flatMap((part): Unit[] => (typeof part === "string" ? Array.from(part) : [part]));
}

/** What `unit` draws: a newline as `⏎`, a tab as four spaces, a token as its label. */
function drawn(unit: Unit): string {
  if (typeof unit !== "string") return pasteLabel(unit);
  return unit === "\n" ? "⏎" : unit === "\t" ? "    " : unit;
}

/** The text `initial` stands for: itself, or a draft's text with its tokens expanded. */
function textOf(initial: string | Draft): string {
  return typeof initial === "string" ? initial : draftText(initial);
}

/** Whether `a` and `b` hold the same characters and the very same tokens. */
function sameUnits(a: readonly Unit[], b: readonly Unit[]): boolean {
  return a.length === b.length && a.every((unit, i) => unit === b[i]);
}

/**
 * A one-line text editor; `mask` draws `*` per character and keeps the answer off the screen, and
 * with `escapes` Esc ends it as Ctrl-C does. With `clears`, an answer `validate` refuses is cleared,
 * as a plain terminal's is, so a refused text that may be a key doesn't stay on the screen. With
 * `strict`, so is one typed with a key that isn't text and did nothing, such as an arrow key. With
 * `collapse`, a long paste (more than `PASTE_LINES` lines or `PASTE_CHARS` characters) goes in as
 * one token, which the caret and the deleting keys treat as one character and the answer expands.
 */
function textWidget(options: {
  label: string;
  initial?: string;
  mask?: boolean;
  mark?: string;
  instruction?: string;
  validate?: (text: string) => string | undefined;
  strict?: boolean;
  collapse?: boolean;
  escapes?: boolean;
  clears?: boolean;
}): Widget<string> & {
  text(): string;
  caret(): number;
  units(): readonly Unit[];
  set(text: string | Draft): void;
  /** A count that changes whenever the text or the caret may have. */
  version(): number;
} {
  const mark = options.mark ?? "?";
  let chars: Unit[] = Array.from(options.initial ?? "");
  let pos = chars.length;
  let error: string | undefined;
  /** Whether a key typed since the last Enter was dropped. */
  let dropped = false;
  let version = 0;
  const shown = (part: readonly Unit[]): string =>
    options.mask ? "*".repeat(part.length) : part.map((unit) => drawn(unit)).join("");
  const head = (): string => `${promptHead(mark, options.label, options.instruction)} `;
  const text = (): string => draftText(chars);
  const insert = (added: readonly Unit[]): void => {
    // Loops, not `splice(pos, 0, ...added)`, whose one argument per character a long paste would
    // overflow; and in place, so typing at the end stays cheap per key.
    const tail = chars.splice(pos);
    for (const unit of added) chars.push(unit);
    for (const unit of tail) chars.push(unit);
    pos += added.length;
  };
  const paste = (pasted: string): void => {
    // A paste keeps its newlines and tabs, and drops the other control characters.
    const text = pasted.replace(/[\x00-\x08\x0b-\x1f\x7f]/g, "");
    if (!(options.collapse && collapses(text))) return insert(Array.from(text));
    let last = 0;
    for (const unit of chars) if (typeof unit !== "string") last = Math.max(last, unit.number);
    insert([{ text, number: last + 1 }]);
  };
  return {
    preface: labelPreface(mark, options.label),
    lines: () => {
      const line = head() + shown(chars);
      return error === undefined ? [line] : [line, style("31", error)];
    },
    cursor: () => ({ row: 0, before: head() + shown(chars.slice(0, pos)) }),
    key(key) {
      version++;
      const newline = key.name === "return" || key.name === "enter";
      error = undefined;
      if (key.paste) paste(key.str ?? "");
      else if (options.escapes && key.name === "escape") return { stop: "interrupt" };
      else if (newline) {
        const answer = text();
        error = options.strict && dropped ? "That line holds a key that isn't text" : options.validate?.(answer);
        dropped = false;
        if (error === undefined) return { value: answer };
        if (options.clears) {
          chars = [];
          pos = 0;
        }
      } else if (key.ctrl && key.name === "d") {
        if (chars.length === 0) return { stop: "eof" };
        dropped = true;
      } else if (key.name === "home" || (key.ctrl && key.name === "a")) pos = 0;
      else if (key.name === "end" || (key.ctrl && key.name === "e")) pos = chars.length;
      else if (key.ctrl && key.name === "u") {
        chars.splice(0, pos);
        pos = 0;
      } else if (key.name === "left") pos = Math.max(0, pos - 1);
      else if (key.name === "right") pos = Math.min(chars.length, pos + 1);
      else if (key.name === "backspace") {
        if (pos > 0) chars.splice(--pos, 1);
      } else if (key.name === "delete") chars.splice(pos, 1);
      else {
        if (printable(key)) insert(Array.from(key.str));
        // An Escape just before a letter is dropped, and the letter kept.
        if (!printable(key) || key.escaped) dropped = true;
      }
      return undefined;
    },
    done: (outcome) =>
      collapsed(mark, options.label, "value" in outcome && !options.mask ? shown(Array.from(outcome.value)) : ""),
    refused() {
      if (error === undefined) return undefined;
      version++;
      chars.length = 0;
      pos = 0;
      return error;
    },
    text,
    caret: () => pos,
    units: () => chars.slice(),
    set(text) {
      version++;
      // A new array rather than a splice, whose arguments a long text would overflow.
      chars = unitsOf(text);
      pos = chars.length;
      error = undefined;
      dropped = false;
    },
    version: () => version,
  };
}

/** One row of a `PromptList`: what names its item, and its text, drawn as given (styled). */
export interface PromptRow {
  readonly key: string;
  readonly text: string;
}

/**
 * A list of rows under a framed prompt (`LineEditor`), which Down moves into: each row is one
 * item, one row of the screen. No rows hides the list.
 */
export interface PromptList {
  rows(): readonly PromptRow[];
  /** Added to the prompt's hint while the list has rows (how to reach it, say). */
  hint?: string;
  /** Calls `listener` when the rows may have changed; returns what stops it. */
  subscribe?(listener: () => void): () => void;
}

/** A command a `LineEditor`'s menu offers: its whole line, such as `/model`, and what it does. */
export interface PromptCommand {
  readonly name: string;
  readonly description: string;
}

/**
 * What a key did at a `LineEditor`: Enter in the box answers its text (`value`), and Alt+Enter, or
 * Ctrl-X then Enter, answers it to `queue`; Up on the box's first row while lines are queued is
 * `recall`; Enter on a list row `open`s it, Escape in the box is `escape`, Ctrl-D in an empty box
 * the end of input; `null` when the key only edited or moved.
 */
export type EditorAction =
  | { value: string; queue?: true }
  | { recall: true }
  | { open: string }
  | { escape: true }
  | { stop: "eof" }
  | null;

/** The screen rows a prompt's list leaves for what is drawn above the box. */
const LIST_MARGIN = 4;

/**
 * How long a prompt drops keys, in milliseconds, once it takes a yielding `readLine`'s place or
 * opens over a watch's editor (the live box): an Enter meant for the line mustn't answer it.
 */
const YIELD_GRACE_MS = 400;

/**
 * How long a question is on the screen, in milliseconds, before an Enter counts, and the pause after
 * which one is always a press: longer than most held keys take to come again (0.5 to 0.66 s).
 */
export const ENTER_WAIT_MS = 750;

/**
 * How soon an Enter after another is a held key's, in milliseconds: longer than most take between two
 * repeats (30 to 100 ms), and shorter than most people take to press it again.
 */
const ENTER_GAP_MS = 250;

/**
 * From how long after a press an Enter may be its first repeat, in milliseconds: most keyboards wait
 * for 0.5 to 0.66 s. One set to wait for 0.25 to 0.45 s isn't told from a second press, as that is how
 * fast people press twice, so its first repeat counts.
 */
const ENTER_REPEAT_MS = 450;

/**
 * The choice an approval that names none selects at first: the first one, which an Enter alone then
 * takes. With null, nothing is selected until the user types a choice or moves to one.
 */
const APPROVAL_INITIAL: number | null = 0;

/**
 * A line typed in a framed box `columns()` wide: a box holding `> ` and the text, folded onto as
 * many rows as it needs, the dim `hint` below it (and the list's own after it, when it fits), and
 * under that `list`'s rows when it has any. The box has the keys, as a line prompt does, until
 * Down on its last row moves them to the list; there Up and Down move between rows, and Up from
 * the top row, Escape or a typed character goes back to the box. On a short screen the list shows
 * as many rows as fit (`rows()` high, leaving `LIST_MARGIN` rows), the row with the keys among
 * them, and a dim `+N more` for the others. A long paste (more than `PASTE_LINES` lines or
 * `PASTE_CHARS` characters) goes in as one token, `[Pasted text #1 +40 lines]`, numbered among
 * the tokens of the box: the caret steps over it, Backspace, Delete and Ctrl-U take it whole, and
 * the text answered holds the paste. The text and where the keys are last across prompts, so one
 * editor can serve a chat's prompt and the box it keeps up while a reply runs.
 *
 * With `commands`, a `/` typed first in the box opens a menu of them above the box, those the
 * text starts with, the characters typed bold in each name (it closes once none does, the text
 * holds a space or no longer starts with `/`, or on Escape, which then ends nothing): Up and Down
 * move its highlight, Tab completes the highlighted command into the box, and Enter answers it,
 * or the text when that is a command. A paste never opens it. The box, its hint and the list stay
 * drawn under the menu, which shows as many rows as the screen leaves them, then `+N more`.
 *
 * With `queued`, the lines it gives are drawn dim above the menu and the box, one row each
 * (`queued: <line>`), as many as fit, then `+N more`. Alt+Enter, or Ctrl-X then Enter (OpenCode's
 * leader key, for a terminal that has no Alt), answers the text to queue; Ctrl-X before any other
 * key leaves that key as it is. Up on the box's first row, while lines are queued, recalls them.
 */
export class LineEditor {
  readonly #text = textWidget({ label: "", mark: ">", collapse: true });
  readonly #columns: () => number;
  readonly #rows: () => number;
  readonly #hint: () => string;
  /** What the box's top edge names, if anything. */
  readonly #title: () => string;
  /** The list under the hint, if any. */
  readonly list: PromptList | null;
  /** The list row with the keys, its key and place, or null while the box has them. */
  #focus: { key: string; index: number } | null = null;
  /** The draft last entered at a framed prompt (`enter`). */
  #entered: Draft = [];
  /** The commands the menu offers. */
  readonly #commands: readonly PromptCommand[];
  /** Whether a typed `/` opened the menu and nothing closed it since. */
  #menu = false;
  /** The menu's highlighted row, and the text it was for: a new text starts again at the top. */
  #highlight = { index: 0, text: "" };
  /** The last fold, for the text's version and the width it was folded at. */
  #folded: { version: number; columns: number; fold: Fold } | null = null;
  /** The lines queued, drawn above the box. */
  readonly #queued: () => readonly string[];
  /** Whether the last key was Ctrl-X, so an Enter now queues. */
  #leader = false;

  /**
   * @param options.rows The screen's height, which the list keeps within; no bound when absent.
   * @param options.hint The dim line under the box; a function is read at each draw.
   * @param options.title What the box's top edge names (what it sends to, say), read at each draw
   *   and cut to fit; none when absent or empty. Drawn as given: sanitize it first.
   * @param options.queued The lines queued, oldest first, read at each draw; none when absent.
   */
  constructor(options: {
    columns: () => number;
    rows?: () => number;
    hint: string | (() => string);
    list?: PromptList | null;
    commands?: readonly PromptCommand[];
    title?: () => string;
    queued?: () => readonly string[];
  }) {
    this.#queued = options.queued ?? (() => []);
    this.#columns = options.columns;
    this.#commands = options.commands ?? [];
    this.#rows = options.rows ?? (() => Infinity);
    const hint = options.hint;
    this.#hint = typeof hint === "string" ? () => hint : hint;
    this.#title = options.title ?? (() => "");
    this.list = options.list ?? null;
  }

  /** The text typed, each pasted token expanded to its paste. */
  text(): string {
    return this.#text.text();
  }

  /** Whether an Enter now would do something here: the box holds text, or a list row has the keys. */
  inUse(): boolean {
    return this.#text.units().length > 0 || this.focus() !== null;
  }

  /** The text typed and the pasted tokens, in order. */
  draft(): Draft {
    const draft: (string | PastedText)[] = [];
    for (const unit of this.#text.units()) {
      const last = draft.length - 1;
      if (typeof unit === "string" && typeof draft[last] === "string") draft[last] += unit;
      else draft.push(unit);
    }
    return draft;
  }

  /**
   * Replace the text (and its tokens, given a draft), the cursor after it; a new text closes the
   * menu.
   */
  set(text: string | Draft): void {
    if (!sameUnits(unitsOf(text), this.#text.units())) this.#menu = false;
    this.#text.set(text);
  }

  /** Whether the command menu is open. */
  menuOpen(): boolean {
    return this.#matches().length > 0;
  }

  /**
   * The commands the menu shows, those the text starts with; none while it is closed. It closes
   * the menu once none match, so whoever reads it first (drawing or a key) sees the same state.
   */
  #matches(): readonly PromptCommand[] {
    if (!this.#menu) return [];
    const units = this.#text.units();
    const typed = units.every((unit) => typeof unit === "string") ? units.join("") : "";
    const open = typed.startsWith("/") && !/\s/.test(typed);
    const matches = open ? this.#commands.filter((command) => command.name.startsWith(typed)) : [];
    // Once it closes, only a `/` typed first opens it again.
    if (matches.length === 0) this.#menu = false;
    return matches;
  }

  /** The menu's highlighted row among `matches`, back at the top once the text changed. */
  #highlighted(matches: readonly PromptCommand[]): number {
    const text = this.#text.text();
    if (this.#highlight.text !== text) this.#highlight = { index: 0, text };
    return Math.min(this.#highlight.index, matches.length - 1);
  }

  /** Take the draft as entered (`entered`), leaving the box empty. */
  enter(): void {
    this.#entered = this.draft();
    this.set("");
  }

  /** The draft last taken by `enter`: the line a framed prompt answered, its tokens kept. */
  entered(): Draft {
    return this.#entered;
  }

  /** Where the list row with the keys is, or null while the box has them. */
  focus(): number | null {
    return this.#find(this.list?.rows() ?? []);
  }

  /** Where the focused row is among `rows`: by its key; once it went, the row now where it was. */
  #find(rows: readonly PromptRow[]): number | null {
    if (this.#focus === null) return null;
    const at = rows.findIndex((row) => row.key === this.#focus!.key);
    // A row that went (its run ended) gives the keys to the one in its place, or above, or the box.
    const last = rows.length - 1;
    const index = at !== -1 ? at : last < 0 ? null : Math.min(this.#focus.index, last);
    this.#focus = index === null ? null : { key: rows[index]!.key, index };
    return index;
  }

  /** Give the keys to row `index` of `rows`, or to the box for null. */
  #focusOn(rows: readonly PromptRow[], index: number | null): void {
    this.#focus = index === null ? null : { key: rows[index]!.key, index };
  }

  /**
   * The menu's rows, as many as `room` leaves (`+N more` among them), the highlighted one among
   * them: each the command's name, the characters typed bold, then its description when the
   * names leave room for it, cut to fit after the indent. The highlighted row is cyan, the
   * others' descriptions dim.
   */
  #menuRows(matches: readonly PromptCommand[], room: number): string[] {
    const highlight = this.#highlighted(matches);
    const typed = Array.from(this.#text.text()).length;
    const columns = Math.max(1, this.#columns() - 2);
    const width = Math.min(columns, Math.max(...matches.map((command) => cells(command.name))) + 2);
    const rows = matches.map((command, i) => {
      const name = fit(command.name, columns);
      // A name cut to fit ends in `…`, which isn't typed.
      const chars = Array.from(name);
      const bold = Math.min(typed, name === command.name ? chars.length : chars.length - 1);
      const [head, tail] = [chars.slice(0, bold).join(""), chars.slice(bold).join("")];
      const named = `${ESC}1m${head}${ESC}22m${tail}`;
      const pad = " ".repeat(Math.max(0, width - cells(name)));
      const description = width >= columns ? "" : fit(command.description, columns - width);
      if (i === highlight) return `  ${ESC}36m${named}${pad}${description}${ESC}0m`;
      return `  ${named}${pad}${description === "" ? "" : style("2", description)}`;
    });
    return cut(rows, highlight, room);
  }

  /**
   * The queued lines' and the menu's rows above the box and the list's under the hint, each at
   * most what fits, its focused row among them, then `+N more`. They leave `LIST_MARGIN` rows free
   * above them, for what is drawn above the box; the queued lines take theirs first, then an open
   * menu, leaving the list at least one.
   */
  #around(): { queued: string[]; menu: string[]; list: string[] } {
    const { start, end } = this.#window();
    // The box's text rows, its two edges and the hint; the queued lines leave the others two rows.
    const box = end - start + 3;
    const queued = cut(this.#queuedRows(), null, Math.max(1, this.#rows() - LIST_MARGIN - box - 2));
    const room = this.#rows() - LIST_MARGIN - box - queued.length;
    const list = this.list?.rows() ?? [];
    const matches = this.#matches();
    const free = Math.max(1, room - Math.min(1, list.length));
    const menu = matches.length === 0 ? [] : this.#menuRows(matches, free);
    const focus = this.#find(list);
    const pointer = (i: number): string => (i === focus ? `${style("1;36", "»")} ` : "  ");
    const drawn = list.map((row, i) => pointer(i) + row.text);
    return { queued, menu, list: cut(drawn, focus, Math.max(1, room - menu.length)) };
  }

  /** The queued lines' rows, dim, each cut to one row: `queued: <line>`. */
  #queuedRows(): string[] {
    const width = Math.max(1, this.#columns() - 2);
    return this.#queued().map((line) => {
      const shown = line.replaceAll("\n", "⏎").replaceAll("\t", "    ");
      return `  ${style("2", fit(`queued: ${shown}`, width))}`;
    });
  }

  /** The rows, styled: the queued lines, the menu, the box, the hint and the list. */
  lines(): string[] {
    const { rows, width } = this.#fold();
    const { start, end } = this.#window();
    const border = (part: string): string => style("2", part);
    // A box cut to fit says on its edge how many rows it leaves out, after its title.
    const edge = (count: number, arrow: string, title = ""): string => {
      const more = count === 0 ? "" : `─ ${arrow} ${count} more `;
      const room = width - cells(more);
      const label = (title === "" || room < 1 ? "" : `─ ${fit(title, room)} `) + more;
      return label + "─".repeat(Math.max(0, width + 4 - cells(label)));
    };
    const { queued, menu, list } = this.#around();
    // Down moves the menu's highlight, not into the list, while the menu is open.
    const extra = list.length > 0 && menu.length === 0 ? this.list?.hint : undefined;
    const own = this.#hint();
    const both = extra ? `${own} · ${extra}` : own;
    // The list's hint only when it fits on the row: the box's hint matters more.
    const hint = cells(both) + 2 <= this.#columns() ? both : own;
    return [
      ...queued,
      ...menu,
      border(`╭${edge(start, "↑", this.#title())}╮`),
      ...rows.slice(start, end).map((each, i) => {
        const body = each.chars.join("");
        // In a window of a few columns, a wide character is wider than the box.
        const pad = " ".repeat(Math.max(0, width - cells(body)));
        return `${border("│")} ${lead(start + i)}${body}${pad} ${border("│")}`;
      }),
      border(`╰${edge(rows.length - end, "↓")}╯`),
      `  ${style("2", hint)}`,
      ...list,
    ];
  }

  /** The cursor's row among `lines()` and its text before it; null while the list has the keys. */
  cursor(): { row: number; before: string } | null {
    if (this.focus() !== null) return null;
    const { rows, row } = this.#fold();
    const before = rows[row]!.chars.slice(0, this.#text.caret() - rows[row]!.start).join("");
    const { queued, menu } = this.#around();
    const above = queued.length + menu.length;
    return { row: above + row - this.#window().start + 1, before: `│ ${lead(row)}${before}` };
  }

  /**
   * The text rows the box draws, `start` to `end`: all of them, or on a short screen as many as
   * fit (`rows()` high, leaving `LIST_MARGIN` rows above it and three for its edges and the hint),
   * the cursor's row among them.
   */
  #window(): { start: number; end: number } {
    const { rows, row } = this.#fold();
    const room = Math.max(1, this.#rows() - LIST_MARGIN - 3);
    if (rows.length <= room) return { start: 0, end: rows.length };
    const start = Math.min(Math.max(0, row - room + 1), rows.length - room);
    return { start, end: start + room };
  }

  /** Apply one key. */
  key(key: Key): EditorAction {
    // A paste is text, whatever keys it holds: it goes into the box, its newlines kept, or a long
    // one as a token.
    if (key.paste) {
      this.#focus = null;
      this.#menu = false;
      this.#leader = false;
      this.#text.key(key);
      return null;
    }
    const matches = this.#matches();
    if (matches.length > 0) return this.#menuKey(key, matches);
    const list = this.list?.rows() ?? [];
    const focus = this.#find(list);
    const count = list.length;
    const enter = key.name === "return" || key.name === "enter";
    const plain = !key.ctrl && !key.meta;
    const leader = this.#leader;
    this.#leader = focus === null && key.ctrl && key.name === "x";
    if (this.#leader) return null;
    if (focus !== null) {
      if (enter) return { open: list[focus]!.key };
      if (key.name === "escape" || (plain && key.name === "up" && focus === 0)) this.#focus = null;
      else if (plain && key.name === "up") this.#focusOn(list, focus - 1);
      else if (plain && key.name === "down") this.#focusOn(list, Math.min(focus + 1, count - 1));
      else if (printable(key)) {
        this.#focus = null;
        this.#textKey(key);
      }
      return null;
    }
    if (plain && key.name === "down" && count > 0) {
      const { rows, row } = this.#fold();
      if (row === rows.length - 1) this.#focusOn(list, 0);
      return null;
    }
    if (key.name === "escape") return { escape: true };
    if (plain && key.name === "up" && this.#fold().row === 0 && this.#queued().length > 0) return { recall: true };
    const ended = this.#textKey(key);
    return ended !== null && "value" in ended && enter && (key.meta || leader) ? { ...ended, queue: true } : ended;
  }

  /** Apply `key` to the text; a `/` typed into an empty box opens the menu. */
  #textKey(key: Key): EditorAction {
    const opens = this.#commands.length > 0 && key.str === "/" && this.#text.units().length === 0;
    const ended = this.#text.key(key);
    if (opens && printable(key)) this.#menu = true;
    if (ended === undefined) return null;
    return "value" in ended ? ended : ended.stop === "eof" ? { stop: "eof" } : null;
  }

  /** Apply `key` while the menu shows `matches`. */
  #menuKey(key: Key, matches: readonly PromptCommand[]): EditorAction {
    const plain = !key.ctrl && !key.meta;
    const index = this.#highlighted(matches);
    const highlighted = matches[index]!.name;
    if (key.name === "escape") this.#menu = false;
    else if (plain && (key.name === "up" || key.name === "down")) {
      this.#highlight.index = moved(key, index, matches.length);
    } else if (plain && key.name === "tab") this.#text.set(highlighted);
    else if (key.name === "return" || key.name === "enter") {
      const typed = this.#text.text();
      const name = matches.some((command) => command.name === typed) ? typed : highlighted;
      this.#text.set(name);
      return { value: name };
    } else return this.#textKey(key);
    return null;
  }

  /**
   * The rows the text folds onto, each with the index of its first unit (a character or a token)
   * and what each unit draws, and the cursor's row. Kept until the text, the caret or the width
   * changes, since a frame reads it several times.
   */
  #fold(): Fold {
    const version = this.#text.version();
    const columns = this.#columns();
    const kept = this.#folded;
    if (kept !== null && kept.version === version && kept.columns === columns) return kept.fold;
    const fold = this.#foldText(columns);
    this.#folded = { version, columns, fold };
    return fold;
  }

  /** `#fold` worked out afresh for a terminal `columns` wide. */
  #foldText(columns: number): Fold {
    const width = Math.max(1, columns - 6);
    // A token is drawn whole on one row, cut to fit when it is wider than one.
    const chars = this.#text
      .units()
      .map((unit) => (typeof unit === "string" ? drawn(unit) : fit(pasteLabel(unit), width)));
    const rows = [{ start: 0, chars: [] as string[], used: 0 }];
    for (const [i, char] of chars.entries()) {
      let last = rows[rows.length - 1]!;
      const size = cells(char);
      if (last.used + size > width && last.chars.length > 0) {
        last = { start: i, chars: [], used: 0 };
        rows.push(last);
      }
      last.chars.push(char);
      last.used += size;
    }
    const caret = this.#text.caret();
    // A full last row leaves no cell for the cursor after it: it gets a row of its own.
    const last = rows[rows.length - 1]!;
    if (caret === chars.length && last.used >= width) rows.push({ start: chars.length, chars: [], used: 0 });
    const row = rows.findLastIndex((each) => each.start <= caret);
    return { rows, row, width };
  }
}

/** The rows a `LineEditor`'s text folds onto, the cursor's row among them, and their width. */
type Fold = { rows: { start: number; chars: string[] }[]; row: number; width: number };

/**
 * At most `room` of `rows`, the one at `focus` among them: a run of rows ending with a dim
 * `+N more` for the others when they don't all fit.
 */
function cut(rows: readonly string[], focus: number | null, room: number): string[] {
  if (rows.length <= room) return [...rows];
  // No room for `+N more` beside a row: the focused one alone.
  if (room <= 1) return [rows[focus ?? 0]!];
  const shown = Math.max(1, room - 1);
  const start = Math.min(Math.max(0, (focus ?? 0) - shown + 1), rows.length - shown);
  return [...rows.slice(start, start + shown), `  ${style("2", `+${rows.length - shown} more`)}`];
}

/** A choice a `Picker` offers. */
export interface PickChoice {
  /** Its row's text, which a search matches and marks bold. */
  readonly title: string;
  /** Dim text after the title, such as when a chat started. */
  readonly detail?: string;
  /** Text a search matches beside the title, never shown (a named chat's first line). */
  readonly also?: string;
}

/** What a key did at a `Picker`: Enter picked choice `value`, Esc cancelled, or neither. */
export type PickerAction = { value: number } | { cancel: true } | null;

/** The keys a `Picker` takes, after its label. */
const PICK_HINT = "(type to search · ↑/↓ · Enter · Esc)";

/** A title narrower than this many cells leaves out its detail instead. */
const PICK_TITLE_CELLS = 12;

/** `text`'s characters, each lowercased alone, so a match's indices are the text's own. */
function lowered(text: string): string[] {
  return Array.from(text, (char) => char.toLowerCase());
}

/** Where `word` first occurs in `chars`, or -1. */
function occurs(chars: readonly string[], word: readonly string[]): number {
  for (let at = 0; at + word.length <= chars.length; at++) {
    if (word.every((char, i) => chars[at + i] === char)) return at;
  }
  return -1;
}

/**
 * A searchable picker over `choices`: the label, a search box, then the choices that match what
 * is typed in it, each its title, the words found bold, and its detail dim. A choice matches when
 * each word typed occurs, in any case, in its title or its `also`. Up and Down (or Ctrl-P and
 * Ctrl-N) move the highlight among them, wrapping, Enter picks it and Esc cancels; a new search
 * starts at the top. On a short screen the list shows as many rows as fit (`rows()` high, leaving
 * `LIST_MARGIN` rows), the highlighted one among them, then `+N more`.
 */
export class Picker {
  readonly #label: string;
  readonly #choices: readonly PickChoice[];
  readonly #columns: () => number;
  readonly #rows: () => number;
  /** The search typed, by character. */
  #query: string[] = [];
  /** The highlighted choice, by its index among all of them. */
  #highlight: number;

  /** @param options.initial The choice highlighted first; the first when absent. */
  constructor(options: {
    label: string;
    choices: readonly PickChoice[];
    initial?: number;
    columns: () => number;
    rows?: () => number;
  }) {
    this.#label = options.label;
    this.#choices = options.choices;
    this.#columns = options.columns;
    this.#rows = options.rows ?? (() => Infinity);
    this.#highlight = options.initial ?? 0;
  }

  /** The search's words, each lowercased. */
  #words(): string[][] {
    return this.#query.join("").split(/\s+/).filter((word) => word !== "").map(lowered);
  }

  /** The indices of the choices the search matches, in order. */
  #matches(): number[] {
    const words = this.#words();
    return this.#choices.flatMap((choice, i) => {
      const title = lowered(choice.title);
      const also = lowered(choice.also ?? "");
      const found = words.every((word) => occurs(title, word) !== -1 || occurs(also, word) !== -1);
      return found ? [i] : [];
    });
  }

  /** `title` with the search's words bold where each first occurs in it. */
  #marked(title: string): string {
    const chars = Array.from(title);
    const bold = chars.map(() => false);
    const lower = lowered(title);
    for (const word of this.#words()) {
      const at = occurs(lower, word);
      for (let i = 0; at !== -1 && i < word.length; i++) bold[at + i] = true;
    }
    return chars
      .map((char, i) => {
        const opens = bold[i] && !bold[i - 1] ? `${ESC}1m` : "";
        const closes = bold[i] && !bold[i + 1] ? `${ESC}22m` : "";
        return `${opens}${char}${closes}`;
      })
      .join("");
  }

  /** Choice `i`'s row: the pointer when highlighted (cyan), its title marked, its detail dim. */
  #row(i: number, highlighted: boolean): string {
    const choice = this.#choices[i]!;
    const room = Math.max(1, this.#columns() - 3);
    const detail = choice.detail ?? "";
    const titleRoom = detail === "" ? room : room - cells(detail) - 2;
    const keeps = titleRoom >= Math.min(PICK_TITLE_CELLS, cells(choice.title));
    const title = this.#marked(fit(choice.title, keeps ? titleRoom : room));
    if (!keeps || detail === "") {
      return highlighted ? `${style("1;36", "»")} ${style("36", title)}` : `  ${title}`;
    }
    if (!highlighted) return `  ${title}  ${style("2", detail)}`;
    return `${style("1;36", "»")} ${ESC}36m${title}  ${ESC}2m${detail}${ESC}22m${ESC}0m`;
  }

  /** The highlighted choice's place among `matches`: the first once it no longer matches. */
  #focus(matches: readonly number[]): number {
    const at = matches.indexOf(this.#highlight);
    return at === -1 ? 0 : at;
  }

  /** The text width of the search box. */
  #width(): number {
    return Math.max(1, this.#columns() - 6);
  }

  /** The search as the box shows it: its tail, when it is wider than the box. */
  #shown(): string {
    const width = this.#width() - 1;
    const kept: string[] = [];
    let used = 0;
    for (let i = this.#query.length - 1; i >= 0; i--) {
      const char = drawn(this.#query[i]!);
      if (used + cells(char) > width) break;
      kept.unshift(char);
      used += cells(char);
    }
    return kept.join("");
  }

  /** The rows, styled: the label, the search box and the choices that match. */
  lines(): string[] {
    const width = this.#width();
    const border = (part: string): string => style("2", part);
    const shown = this.#shown();
    const placeholder = fit("Search…", width);
    const body = shown === "" ? style("2", placeholder) : shown;
    const pad = " ".repeat(Math.max(0, width - cells(shown === "" ? placeholder : shown)));
    const matches = this.#matches();
    const focus = this.#focus(matches);
    const rows = matches.map((choice, i) => this.#row(choice, i === focus));
    const room = Math.max(1, this.#rows() - LIST_MARGIN - 4);
    // The keys' hint only when it fits on the label's row.
    const hint = cells(`? ${this.#label} ${PICK_HINT}`) < this.#columns() ? PICK_HINT : undefined;
    return [
      promptHead("?", this.#label, hint),
      border(`╭${"─".repeat(width + 4)}╮`),
      `${border("│")} ${lead(0)}${body}${pad} ${border("│")}`,
      border(`╰${"─".repeat(width + 4)}╯`),
      ...(rows.length === 0 ? [`  ${style("2", "No matches")}`] : cut(rows, focus, room)),
    ];
  }

  /** The cursor's row among `lines()`, in the search box, and its text before it. */
  cursor(): { row: number; before: string } {
    return { row: 2, before: `│ > ${this.#shown()}` };
  }

  /** The line the picker collapses to once `index` is picked, or with none picked. */
  done(index: number | null): string {
    const title = index === null ? "" : this.#choices[index]!.title;
    const room = Math.max(1, this.#columns() - cells(this.#label) - 4);
    return collapsed("?", this.#label, fit(title, room));
  }

  /** Apply one key. */
  key(key: Key): PickerAction {
    const matches = this.#matches();
    const focus = this.#focus(matches);
    const plain = !key.ctrl && !key.meta;
    const up = key.ctrl ? key.name === "p" : plain && key.name === "up";
    const down = key.ctrl ? key.name === "n" : plain && key.name === "down";
    const searched = (query: string[]): null => {
      this.#query = query;
      // A new search starts at the top.
      this.#highlight = this.#matches()[0] ?? 0;
      return null;
    };
    if (key.paste) {
      // One line of text: whitespace folded to spaces, and no control character kept.
      const text = (key.str ?? "").replace(/\s+/g, " ").replace(/[\x00-\x1f\x7f-\x9f]/g, "");
      return searched([...this.#query, ...Array.from(text)]);
    }
    if (key.name === "escape") return { cancel: true };
    if (key.name === "return" || key.name === "enter") {
      return matches.length === 0 ? null : { value: matches[focus]! };
    }
    if ((up || down) && matches.length > 0) {
      const count = matches.length;
      this.#highlight = matches[(focus + (up ? count - 1 : 1)) % count]!;
      return null;
    }
    if (key.name === "backspace") return searched(this.#query.slice(0, -1));
    if (key.ctrl && key.name === "u") return searched([]);
    if (printable(key)) return searched([...this.#query, ...Array.from(key.str)]);
    return null;
  }
}

/**
 * `picker` as a prompt answering the index picked; Esc ends it as Ctrl-C does. It collapses to
 * the label and the title picked.
 */
function pickerWidget(picker: Picker): Widget<number> {
  return {
    preface: "",
    lines: () => picker.lines(),
    cursor: () => picker.cursor(),
    key(key) {
      // questionary binds Ctrl-Q like Ctrl-C in its pickers.
      if (key.ctrl && key.name === "q") return { stop: "interrupt" };
      const action = picker.key(key);
      if (action === null) return undefined;
      return "cancel" in action ? { stop: "interrupt" } : action;
    },
    done: (outcome) => picker.done("value" in outcome ? outcome.value : null),
  };
}

/** What a framed box's row `row` starts with: the bold `>` on the first. */
function lead(row: number): string {
  return row === 0 ? `${style("1", ">")} ` : "  ";
}

/** What a framed `readLine` answers when Enter opens a list row. */
type Opened = { open: string };

/**
 * `editor` as a prompt: once entered it collapses to `> <text>` on the user's band (`userRows`,
 * `columns()` wide, plain without `colour`) and the editor is emptied (`LineEditor.enter`); any
 * other ending erases it. With `keeps`, the box stays drawn under it. Escape ends it only with
 * `escape` (answering `ESCAPED`), and Enter on a list row answers `{open}`. No reply runs at a
 * prompt, so a line queued is entered as any other, and a recall does nothing.
 */
function editorWidget(
  editor: LineEditor,
  options: { escape: boolean; columns: () => number; colour: boolean; keeps: boolean },
): Widget<string | typeof ESCAPED | Opened> {
  const { escape, columns, colour, keeps } = options;
  return {
    keeps,
    preface: "",
    lines: () => editor.lines(),
    cursor: () => editor.cursor(),
    key(key) {
      const action = editor.key(key);
      if (action === null || "recall" in action) return undefined;
      if ("escape" in action) return escape ? { value: ESCAPED } : undefined;
      if ("open" in action) return { value: action };
      return action;
    },
    // The line entered as it was shown: its tokens, not the text they stand for.
    done(outcome) {
      if (!("value" in outcome && typeof outcome.value === "string")) return null;
      const rows = userRows(draftLabel(editor.draft()).replaceAll("\n", "⏎"), columns(), colour);
      editor.enter();
      return rows.join("\n");
    },
    watch: (redraw) => editor.list?.subscribe?.(redraw) ?? (() => {}),
  };
}

/** What a `readLine` prompt answers when Escape ends it. */
const ESCAPED: unique symbol = Symbol("escaped");

/** How `readLine` with `escape` ends on Escape: the text typed so far. */
type Escaped = { escape: true; draft: string };

/** A menu's choices, and how it draws and ends. */
interface Menu {
  label: string;
  titles: readonly string[];
  /** What each choice is typed as, such as an option without its description. */
  names: readonly string[];
  /** The choice selected at first; null for none, so that an Enter alone answers nothing. */
  initial: number | null;
  /**
   * What text does. `choose` moves to the choice its letters begin (`pointed`), the default with
   * nothing selected at first; `refuse` selects nothing, since it is meant for something else, and
   * neither may the moves be: the first one goes to the last choice, and no move wraps. With either,
   * `initial` is selected only until a key comes that is neither Enter nor a move. `ignore`, the
   * default with a choice selected at first, leaves what is selected, `j` and `k` moving it.
   */
  text?: "choose" | "refuse" | "ignore";
  /** Draw `●`/`○` before each title. */
  indicator?: boolean;
  /** Esc ends it as Ctrl-C does. */
  escapes?: boolean;
}

/** The choice a menu points at (-1 for none), and the letters typed toward one. */
interface Pointed {
  index: number;
  typed: string;
}

/** What a menu says to an Enter that names no choice. */
const UNSELECTED = "Nothing is selected: type a choice, or move to one with the arrow keys";

/** What a menu that refuses text says to it, and to an Enter with nothing selected. */
const REFUSED = "Nothing is selected: move to a choice with the arrow keys";

/** What a question or an approval says to an Enter that came too soon to count, as one a second later does. */
const TOO_SOON = "That was too soon: wait a second, then press Enter again";

/** The index of the one of `labels` that `text` is, as it is or else the spaces around it aside; -1 for none or several. */
function spelled(text: string, labels: readonly string[]): number {
  const exact = labels.indexOf(text);
  if (exact !== -1) return exact;
  const same = labels.flatMap((label, i) => (label.trim() === text.trim() ? [i] : []));
  return same.length === 1 ? same[0]! : -1;
}

/** Whether the letters `typed` begin `name`, in either case; a number doesn't begin a longer one (`1`, and `10` or `1.5`). */
function begins(typed: string, name: string): boolean {
  const [start, whole] = [typed.trimStart().toLowerCase(), name.trim().toLowerCase()];
  if (!whole.startsWith(start)) return false;
  return !/\p{Nd}$/u.test(start) || !/^[.,]?\p{Nd}/u.test(whole.slice(start.length));
}

/**
 * `row`, the name of a menu's own row, followed by "(leave empty)" while one of `texts`, which name
 * other answers, reads the same.
 */
function rowName(row: string, texts: readonly string[]): string {
  const taken = new Set(texts.map((text) => text.trim().toLowerCase()));
  let name = row;
  while (taken.has(name.toLowerCase())) name = `${name} (leave empty)`;
  return name;
}

/**
 * The index of the one of `names` that the letters `typed` so far stand for: the one they spell
 * (`spelled`), else the only one they spell in either case, else the only one they begin; -1 for
 * none or several.
 */
function begun(typed: string, names: readonly string[]): number {
  const exact = spelled(typed, names);
  if (typed.trim() === "" || exact !== -1) return exact;
  const starts = names.flatMap((name, i) => (begins(typed, name) ? [i] : []));
  const same = starts.filter((i) => names[i]!.trim().length === typed.trim().length);
  const found = same.length === 1 ? same : starts;
  return found.length === 1 ? found[0]! : -1;
}

/**
 * `at` after `key`, in a menu with nothing selected at first: a letter, Backspace or Ctrl-U changes
 * what is typed, which points at the choice it stands for (`begun`); an arrow key moves, and the
 * letters start over.
 */
function pointed(key: Key, at: Pointed, names: readonly string[]): Pointed {
  let typed = at.typed;
  if (printable(key) && (typed !== "" || key.name !== "space")) typed += key.str;
  else if (key.name === "backspace") typed = Array.from(typed).slice(0, -1).join("");
  else if (key.ctrl && key.name === "u") typed = "";
  else return { index: moved(key, at.index, names.length), typed: "" };
  return typed === at.typed ? at : { index: begun(typed, names), typed };
}

/** A menu's rows: its label with `instruction`, or with the letters typed; `rows`; and `hint`. */
function menuLines(label: string, instruction: string, typed: string, rows: readonly string[], hint: string): string[] {
  const head = typed === "" ? promptHead("?", label, instruction) : `${promptHead("?", label)} ${typed}`;
  return [head, ...rows, ...(hint === "" ? [] : [style("31", hint)])];
}

/** A menu answering the chosen index, so equal titles stay apart. A choice is typed (`Menu.text`) or moved to. */
function selectWidget(menu: Menu): Widget<number> {
  const { label, titles, names, initial, text = initial === null ? "choose" : "ignore", indicator, escapes } = menu;
  let at: Pointed = { index: initial === null ? -1 : initial, typed: "" };
  let hint = "";
  // Whether `initial` is selected and nobody has touched the menu.
  let untouched = true;
  const row = (title: string, i: number): string => {
    if (i !== at.index) return `   ${indicator ? "○ " : ""}${title}`;
    return ` ${style("1;36", "»")} ${style("36", `${indicator ? "● " : ""}${title}`)}`;
  };
  const instruction = text === "choose" ? "(Type a choice or use arrow keys)" : "(Use arrow keys)";
  const none = text === "refuse" ? REFUSED : UNSELECTED;
  return {
    preface: labelPreface("?", label),
    lines: () => menuLines(label, instruction, at.typed, titles.map(row), hint),
    cursor: () => null,
    key(key) {
      hint = "";
      if (isEnter(key)) {
        if (at.index !== -1) return { value: at.index };
        hint = none;
        return undefined;
      }
      // questionary binds Ctrl-Q like Ctrl-C in its pickers.
      if (key.ctrl && key.name === "q") return { stop: "interrupt" };
      if (escapes && key.name === "escape") return { stop: "interrupt" };
      if (text === "ignore") {
        // Nothing but the arrow keys and their like moves, a paste neither.
        at.index = moved(key, at.index, titles.length);
        return undefined;
      }
      const by = step(key);
      if (key.paste || (text === "refuse" && (by === 0 || printable(key)))) {
        at = { index: -1, typed: "" };
        hint = none;
      } else if (text === "refuse") {
        const last = titles.length - 1;
        at = { index: at.index === -1 ? last : Math.min(Math.max(at.index + by, 0), last), typed: "" };
      } else {
        const to = pointed(key, at, names);
        at = untouched && to.typed === "" && to.index === at.index ? { index: -1, typed: "" } : to;
      }
      untouched = false;
      return undefined;
    },
    idle: () => at.index === -1,
    done: (outcome) => collapsed("?", label, "value" in outcome ? titles[outcome.value]! : ""),
  };
}

/**
 * Whether a line may give one of `labels` by its number in a list: not once one of them starts with
 * a number itself, signs before it aside, as `1` among `2 nights`, `1 night` could mean either.
 */
function byNumber(labels: readonly string[]): boolean {
  return labels.every((label) => !/^[^\p{L}\p{N}]*\p{N}/u.test(label));
}

/** What a line may give one of `labels` by. */
function givenBy(labels: readonly string[]): string {
  return byNumber(labels) ? "text or number" : "text";
}

/**
 * The label of a prompt whose line answers a choice: `label`, then `titles`, numbered from 1 where
 * a number names one of `labels` (`byNumber`), then `ask`.
 */
function listed(label: string, titles: readonly string[], labels: readonly string[], ask: string): string {
  const rows = byNumber(labels) ? titles.map((title, i) => `${i + 1}. ${title}`) : titles;
  return [label, ...rows.map((row) => `  ${row}`), ask].join("\n");
}

/**
 * The index of the one of `labels` that `text` names: the one it is (`spelled`), else the one it is
 * the number of, from 1, where a number names one (`byNumber`); -1 for none.
 */
function named(text: string, labels: readonly string[]): number {
  const index = spelled(text, labels);
  if (index !== -1 || !byNumber(labels) || !/^\s*[0-9]+\s*$/.test(text)) return index;
  return Number(text) <= labels.length ? Number(text) - 1 : -1;
}

/**
 * Ask for one choice, answering its index: with `selectWidget`, or, for an input that gives `lines`,
 * with a line that must name one (`named`), an empty one naming `blank` when there is one.
 */
async function pick(run: RunWidget, lines: boolean, menu: Menu, blank: number | null = null): Promise<number> {
  if (!lines) return run(selectWidget(menu));
  const { label, titles, names } = menu;
  const chosen = (line: string): number => (blank !== null && line === "" ? blank : named(line, names));
  const or = blank === null ? "" : `, or a blank line for ${JSON.stringify(titles[blank])}`;
  const ask = `A choice's ${givenBy(names)}${or}:`;
  const validate = (line: string) => (chosen(line) === -1 ? `That line isn't a choice's ${givenBy(names)}` : undefined);
  return chosen(await run(textWidget({ label: listed(label, titles, names, ask), validate, strict: true })));
}

/**
 * A yes/no question: `y` or `n` answers at once (questionary's auto-enter), ENTER answers no. A
 * paste never answers it, as in questionary, where pasted text goes to a hidden buffer.
 */
function confirmWidget(label: string): Widget<boolean> {
  const line = `${promptHead("?", label, "(y/N)")} `;
  return {
    preface: labelPreface("?", label),
    lines: () => [line],
    cursor: () => ({ row: 0, before: line }),
    key(key) {
      if (key.paste) return undefined;
      if (key.name === "return" || key.name === "enter") return { value: false };
      // questionary's buffer stays empty, so Ctrl-D is always the end of input; Ctrl-Q is Ctrl-C.
      if (key.ctrl && key.name === "d") return { stop: "eof" };
      if (key.ctrl && key.name === "q") return { stop: "interrupt" };
      if (key.ctrl || key.meta) return undefined;
      if (key.str === "y" || key.str === "Y") return { value: true };
      if (key.str === "n" || key.str === "N") return { value: false };
      return undefined;
    },
    done: (outcome) => collapsed("?", label, "value" in outcome ? (outcome.value ? "Yes" : "No") : ""),
  };
}

/**
 * A multi-select with nothing selected at first, answering the chosen indices in choice order. A
 * choice is typed (`pointed`) or moved to; SPACE, or ENTER after letters, ticks it; and ENTER
 * submits what is ticked. The choice `alone` goes with no other: ticking it unticks the rest, and
 * ticking another unticks it.
 */
function checkboxWidget({ label, titles, names, alone }: Omit<Menu, "initial"> & { alone: number }): Widget<number[]> {
  let at: Pointed = { index: -1, typed: "" };
  let hint = "";
  const selected = new Set<number>();
  const toggle = (i: number): void => {
    if (selected.delete(i)) return;
    if (i === alone) selected.clear();
    else selected.delete(alone);
    selected.add(i);
  };
  const row = (title: string, i: number): string => {
    const pointer = i === at.index ? ` ${style("1;36", "»")} ` : "   ";
    if (selected.has(i)) return pointer + style("32", `● ${title}`);
    return `${pointer}○ ${i === at.index ? style("36", title) : title}`;
  };
  // questionary's answer line: "done", the one title in brackets, or the count.
  const summary = (picked: readonly number[]): string => {
    if (picked.length === 0) return "done";
    if (picked.length === 1) return `[${titles[picked[0]!]}]`;
    return `done (${picked.length} selections)`;
  };
  const instruction = "(Type a choice or use arrow keys, <space> to select)";
  return {
    preface: labelPreface("?", label),
    lines: () => menuLines(label, instruction, at.typed, titles.map(row), hint),
    cursor: () => null,
    key(key) {
      // A paste reaches questionary's checkbox as one paste event, which it ignores.
      if (key.paste) return undefined;
      hint = "";
      if (key.name === "return" || key.name === "enter") {
        if (at.typed === "" && selected.size > 0) {
          return { value: titles.map((_, i) => i).filter((i) => selected.has(i)) };
        }
        if (at.typed === "") hint = "Nothing is ticked: type a choice, or tick one with <space>";
        else if (at.index === -1) hint = UNSELECTED;
        else {
          if (!selected.has(at.index)) toggle(at.index);
          at = { index: at.index, typed: "" };
        }
        return undefined;
      }
      if (key.ctrl && key.name === "q") return { stop: "interrupt" };
      // A space after letters is one of them while a choice goes on with it.
      const inName = at.typed !== "" && names.some((name) => begins(`${at.typed} `, name));
      if (key.name === "space" && printable(key) && at.index !== -1 && !inName) {
        toggle(at.index);
        at = { index: at.index, typed: "" };
      } else at = pointed(key, at, names);
      return undefined;
    },
    idle: () => (at.typed === "" ? selected.size === 0 : at.index === -1),
    done: (outcome) => collapsed("?", label, "value" in outcome ? summary(outcome.value) : ""),
  };
}

/** One prompt turn: its signal, how it ended without an answer, and the active widget's wakeup. */
interface Turn {
  signal: AbortSignal | undefined;
  /**
   * Ctrl-C ends only this turn, and neither stop goes to `onStop`: the caller (`readLine`) gets
   * them as its answer.
   */
  keepOpen: boolean;
  /** The first way the turn ended without an answer; later ones don't replace it. */
  ending: Ending | undefined;
  /** Ends the active widget once `ending` is set; a no-op while no widget runs. */
  wake: () => void;
  /** The raw mode to restore as the turn ends, read as it starts. */
  wasRaw: boolean;
  /**
   * The live rows' `printed` count as the turn took the terminal: the rows printed for good since
   * (a card, a question set's panel, a label's lines above its last, the lines earlier widgets
   * collapsed to, the host's rows printed above a prompt) are what Ctrl-L draws again with it.
   */
  printed: number;
  /** Whether one of its widgets got a key. */
  keyed: boolean;
}

/** Runs one widget inside a turn: its answer, or a throw when it stops, fails or the turn aborts. */
type RunWidget = <T>(widget: Widget<T>) => Promise<T>;

/**
 * Tells which Enters answer a question that shows from now on the clock `now`: none that comes in its
 * first `ENTER_WAIT_MS`, when nobody can have read it, and none that may be a key held down. A
 * terminal says only that an Enter came, not whether the key was let go, so the time since the one
 * before has to tell (`#held`). With `restarts`, each one that doesn't count starts the wait again.
 */
export class EnterWait {
  readonly #now: () => number;
  readonly #restarts: boolean;
  #from: number;
  /** When the last Enter came, whether it counted or not; before all time once another key came. */
  #last = -Infinity;
  /** How many Enters in a row, up to the last, looked like a held key's. */
  #signs = 0;

  constructor(now: () => number, restarts = false) {
    this.#now = now;
    this.#restarts = restarts;
    this.#from = now();
  }

  /** Whether an Enter that comes now counts. */
  counts(): boolean {
    const at = this.#now();
    const held = this.#held(at - this.#last);
    this.#last = at;
    if (at - this.#from >= ENTER_WAIT_MS && !held) return true;
    if (this.#restarts) this.#from = at;
    return false;
  }

  /** Another key came, so Enter isn't held any more: the next one is pressed. */
  letGo(): void {
    this.#last = -Infinity;
  }

  /** The Enter that just counted ticked a choice. The next one answers, so it is taken as held at first. */
  ticked(): void {
    this.#signs = 2;
  }

  /**
   * Whether an Enter that comes `gap` after the last one may be that one, still held. A held key
   * comes again once after a longer while, then over and over after a short one.
   */
  #held(gap: number): boolean {
    const signs = this.#signs;
    this.#signs = 0;
    if (gap >= ENTER_WAIT_MS) return false;
    if (gap < ENTER_GAP_MS) {
      this.#signs = signs + 1;
      return true;
    }
    // Two quick ones in a row are a held key's, where one may be a double tap's. So this is no press,
    // but a repeat that a slow connection or a busy yian kept back.
    if (signs >= 2) return true;
    // The first repeat of a key pressed just before. Only one comes this late, so the next is pressed.
    if (signs === 0 && gap >= ENTER_REPEAT_MS) {
      this.#signs = 1;
      return true;
    }
    return false;
  }
}

/**
 * `widget`, a question that opens now (`now()`), without the Enters that come too soon to count
 * (`EnterWait`): after one, `TOO_SOON` shows under its rows until the next key. When an Enter can't
 * answer anyway (`idle`), `widget` gets it at once, to say why. One that ticks a choice starts the
 * wait for the one that answers. What is typed stays, for the person to read and change; a `plain`
 * terminal, whose tty can't change a line entered, asks for the line again. On an `approval`, each
 * one that comes too soon starts the whole wait again, since a wrong answer there costs more.
 */
function withoutEarlyEnter<T>(widget: Widget<T>, now: () => number, plain: boolean, approval = false): Widget<T> {
  const enters = new EnterWait(now, approval);
  /** Whether the last key was an Enter that came too soon. */
  let early = false;
  let refused: string | undefined;
  return {
    ...widget,
    lines: () => (early ? [...widget.lines(), style("31", TOO_SOON)] : widget.lines()),
    key(key) {
      const again = early;
      if (!isEnter(key)) enters.letGo();
      const answers = isEnter(key) && !widget.idle?.();
      early = answers && !enters.counts();
      if (!early) {
        const ended = widget.key(key);
        if (answers && ended === undefined) enters.ticked();
        return ended;
      }
      if (plain) {
        widget.set?.("");
        // Once for an Enter that is held.
        if (!again) refused = "That line came too soon to have read the question: enter it again";
      }
      return undefined;
    },
    refused() {
      const why = refused ?? widget.refused?.();
      refused = undefined;
      return why;
    },
  };
}

/**
 * An approval's menu, opening now (`now()`), which no key meant for the input box may answer. When it
 * opens over a box in use (`inUse`), nothing is selected and only the arrow keys choose, the last
 * choice first (`Menu.text`), so the rest of a line and its Enter do nothing, nor does a move to a row
 * of the box's list and its Enter approve. An Enter that comes too soon is dropped (`withoutEarlyEnter`).
 * So is any other key in the first `ENTER_WAIT_MS`, as it was pressed before the card could be read,
 * and it shows that the box is in use.
 */
function approvalWidget(menu: Menu, inUse: boolean, now: () => number): Widget<number> {
  const overBox = () => selectWidget({ ...menu, initial: null, text: "refuse" });
  let widget = inUse ? overBox() : selectWidget({ ...menu, text: "choose" });
  const until = now() + ENTER_WAIT_MS;
  const key = (key: Key) => {
    // An Enter that gets here counts, or finds nothing selected and says so.
    if (isEnter(key) || now() >= until) return widget.key(key);
    widget = overBox();
    return undefined;
  };
  return withoutEarlyEnter({ ...widget, key, lines: () => widget.lines(), idle: () => widget.idle!() }, now, false, true);
}

/** Run `action`, dropping what it throws: a cleanup step or host hook never replaces an outcome. */
function quietly(action: () => unknown): void {
  try {
    action();
  } catch {}
}

/**
 * The host's terminal for a run's prompts. Prompts take turns in one FIFO: each turn waits for the
 * ones before it, takes the terminal for its widgets and gives it back restored. Ctrl-C (except at
 * `readLine`), the end of input or `close()` closes the terminal, so every queued and later prompt
 * gets no answer.
 *
 * An input that isn't a TTY (a pipe) gives lines, one for each prompt, and can't be asked again: a
 * line a prompt refuses prints its error and closes the terminal as the end of input does, since
 * the line after it answers the next prompt.
 *
 * @example
 * const terminal = new Terminal({ onStop: () => controller.abort() });
 * const name = await terminal.askText("Name:");
 */
export class Terminal {
  readonly #input: Input;
  readonly #output: Output;
  /** The live rows the prompts draw on, shared with what else draws on the output. */
  readonly #live: LiveRows;
  readonly #onStop: TerminalOptions["onStop"];
  readonly #onActive: TerminalOptions["onActive"];
  readonly #plain: boolean;
  readonly #noColor: boolean;
  #attached = false;
  #closed = false;
  /** Set once the input has ended or failed; the next widget ends with the EOF outcome. */
  #ended = false;
  /** Keys that arrived while no widget was active, fed to the next widget first. */
  #buffer: Key[] = [];
  /** The active widget's key and end handlers. */
  #active: { key: (key: Key) => void; end: () => void } | undefined;
  /** The turn holding the terminal. */
  #turn: Turn | undefined;
  /** Settles once every turn queued so far has finished. */
  #tail: Promise<void> = Promise.resolve();
  /**
   * The host's handler while `watchKeys` runs, and the raw mode to restore once nothing needs the
   * terminal raw.
   */
  #watch:
    | {
        onKey: (key: "escape" | "interrupt") => void;
        edit: ((key: Key) => boolean) | null;
        inUse: () => boolean;
        wasRaw: boolean;
      }
    | undefined;
  /** While `holdRaw` holds the terminal: the raw mode to give back, and the exit hook doing so. */
  #held: { wasRaw: boolean; onExit: () => void } | undefined;
  /** The last key was a `return`, so an `enter` now is the `\n` of the same `\r\n`. */
  #afterReturn = false;
  /** The text of the bracketed paste arriving, or null outside one. */
  #pasting: string[] | null = null;
  /** The characters `#pasting` holds. */
  #pasted = 0;
  /** Whether no key of the paste arriving came for `PASTE_IDLE_MS`. */
  #pasteStalled = false;
  /** Marks the paste arriving stalled once no key came for `PASTE_IDLE_MS`. */
  #pasteTimer: ReturnType<typeof setTimeout> | undefined;
  /** Whether the turn holding the terminal left rows on the screen. */
  #printed = false;
  /** Whether a widget has the whole (alternate) screen, which an exit must give back. */
  #onScreen = false;
  /** How many turns that want an answer (any prompt but a line prompt) wait in the queue. */
  #waiting = 0;
  /** Told each time `#waiting` changes. */
  readonly #onWaiting = new Set<() => void>();
  readonly #now: () => number;
  /** Set when a `readLine` yields: the next turn to start took its place. */
  #yielded = false;
  /** Whether the box was in use when it was last up, as a `readLine` yielded or a watch ended; false once one is up. */
  #boxInUse = false;
  /**
   * Whether the last key went to a prompt that wanted an answer and was withdrawn before it got one:
   * what the user types on is meant for that prompt, not for the next.
   */
  #withdrawn = false;
  /** The turn that drops keys until `#graceUntil` (`#now` time), having taken a line's place. */
  #graced: Turn | undefined = undefined;
  #graceUntil = 0;

  /** Build a terminal over `options.input` and `options.output`; touches neither stream. */
  constructor(options: TerminalOptions = {}) {
    this.#input = options.input ?? process.stdin;
    this.#plain = options.plain === true;
    this.#noColor = options.noColor === true;
    const output = options.output ?? process.stderr;
    this.#output = this.#plain ? plainOutput(output) : output;
    this.#live = liveRows(this.#output);
    this.#onStop = options.onStop;
    this.#onActive = options.onActive;
    this.#now = options.now ?? (() => performance.now());
    this.#buffer = [...(options.typed ?? [])];
  }

  /** The keys typed that no widget has read yet, which `close` drops: for a terminal after it. */
  typedAhead(): Key[] {
    return [...this.#buffer];
  }

  /** Whether the input gives lines rather than keys: it isn't a TTY. */
  get #piped(): boolean {
    return this.#input.isTTY !== true;
  }

  /**
   * Whether a prompt with choices takes a line rather than a menu's keys: a plain terminal can't
   * draw a menu again, and reads what a TTY's own line editing sends.
   */
  get #lines(): boolean {
    return this.#plain || this.#piped;
  }

  /** Whether `approve` can ask: the terminal isn't plain or closed, and its input is a TTY. */
  get canApprove(): boolean {
    return !this.#plain && !this.#closed && this.#input.isTTY === true;
  }

  /** A `LineEditor` as wide as this terminal's output. */
  lineEditor(options: {
    hint: string;
    list?: PromptList | null;
    commands?: readonly PromptCommand[];
    queued?: () => readonly string[];
  }): LineEditor {
    const output = this.#output;
    const size = { columns: () => columnsOf(output), rows: () => rowsOf(output) };
    return new LineEditor({ ...options, ...size });
  }

  /**
   * A free-text or hidden prompt; null when the user cancels or the terminal is closed. With
   * `cancellable`, Esc cancels it too, and neither Esc nor Ctrl-C goes to `onStop`. `validate`
   * refuses an answer with what it returns, and the prompt asks again, cleared: the refused text
   * never becomes its answered line. The keys that come in one burst with a secret's Enter are dropped as
   * it ends, so a key pasted without bracketed paste, a line break in it, never reaches the next
   * prompt.
   */
  async askText(
    label: string,
    options: {
      initial?: string;
      secret?: boolean;
      signal?: AbortSignal;
      cancellable?: boolean;
      validate?: (text: string) => string | undefined;
    } = {},
  ): Promise<string | null> {
    const escapes = options.cancellable === true;
    const { initial, secret, validate } = options;
    const ended = await this.#runTurn(
      options.signal,
      (run) =>
        run(textWidget({ label, initial, mask: secret, escapes, validate, clears: true })).finally(() => {
          if (secret) this.#buffer = [];
        }),
      // A plain terminal leaves the tty cooked, which would echo the secret as it is typed.
      { raw: secret === true, keepOpen: escapes },
    );
    return "value" in ended ? ended.value : null;
  }

  /**
   * Read one line at a `> <label>` prompt, starting from `initial`: `{value}` when it is entered,
   * `{interrupt}` for Ctrl-C, `{eof}` for the end of input or a closed terminal, `{aborted}` with
   * the text typed so far (`draft`) when `signal` aborts first, which erases the prompt. With
   * `escape`, Escape ends the prompt as `{escape}` with the draft, erasing it the same way;
   * elsewhere Escape is ignored. Ctrl-C and Escape leave the terminal open, so the next
   * `readLine` works; keys typed after the prompt ends wait for the next one (all of them while
   * `holdRaw` holds the terminal).
   *
   * With `frame`, on a terminal that isn't plain, the prompt is a box across the terminal holding
   * `> ` and the text, the dim `hint` below it, instead of the label; once entered it collapses
   * to `> <line>` on the user's band (`userRows`), its pasted tokens shown as they were. Given
   * `editor`, the box is that editor's (`LineEditor`, its hint instead of `hint`), its text set to
   * `initial` (a `Draft`, tokens and all, when it holds pasted tokens) when it differs, and Enter
   * on a row of its list answers `{open}` with the row's key and the draft. The editor's box then
   * stays drawn as the prompt ends, emptied once a line is entered (`LineEditor.entered` holds
   * it), for the host's live rows to repaint over. An answer and a draft are text, each token
   * expanded; the editor's `draft()` keeps the tokens.
   *
   * With `yields`, the prompt gives way to a prompt that wants an answer (any but a `readLine`)
   * queued behind it while it is up: it ends as `{yielded}` with the draft, erased as an abort
   * erases it, and a `readLine` called next waits behind that prompt. The prompt that took its
   * place drops the keys typed before it opened, and those of its first `YIELD_GRACE_MS` but
   * Ctrl-C; so does any other prompt that opens while a watch's editor (the live box) is up.
   */
  async readLine<E extends boolean = false>(
    label: string,
    options: {
      signal?: AbortSignal;
      initial?: string | Draft;
      escape?: E;
      frame?: boolean;
      hint?: string;
      editor?: LineEditor;
      yields?: boolean;
    } = {},
  ): Promise<
    | { value: string }
    | { eof: true }
    | { interrupt: true }
    | { aborted: true; draft: string }
    | { yielded: true; draft: string }
    | { open: string; draft: string }
    | (E extends true ? Escaped : never)
  > {
    const { initial = "" } = options;
    if (options.yields !== true) return this.#readLine(label, options);
    // Only prompts queued while this one is up are behind it; one counted before may be ahead.
    let up = false;
    const yielding = new AbortController();
    const onWaiting = () => {
      if (up && this.#waiting > 0) yielding.abort(new Error("a prompt waits behind the line"));
    };
    this.#onWaiting.add(onWaiting);
    const signal =
      options.signal === undefined
        ? yielding.signal
        : AbortSignal.any([options.signal, yielding.signal]);
    try {
      const read = await this.#readLine(label, { ...options, signal, initial }, () => {
        up = true;
        onWaiting();
      });
      if ("aborted" in read && yielding.signal.aborted && options.signal?.aborted !== true) {
        this.#yielded = true;
        this.#boxInUse = options.editor?.inUse() ?? read.draft !== "";
        return { yielded: true, draft: read.draft };
      }
      return read;
    } finally {
      this.#onWaiting.delete(onWaiting);
    }
  }

  /** `readLine` without `yields`; `onUp` is called once the prompt holds the terminal. */
  async #readLine<E extends boolean = false>(
    label: string,
    options: {
      signal?: AbortSignal;
      initial?: string | Draft;
      escape?: E;
      frame?: boolean;
      hint?: string;
      editor?: LineEditor;
    },
    onUp?: () => void,
  ): Promise<
    | { value: string }
    | { eof: true }
    | { interrupt: true }
    | { aborted: true; draft: string }
    | { open: string; draft: string }
    | (E extends true ? Escaped : never)
  > {
    const { signal, initial = "" } = options;
    let widget: Widget<string | typeof ESCAPED | Opened>;
    let draft: () => string;
    if (options.frame === true && !this.#plain) {
      const columns = () => columnsOf(this.#output);
      const editor = options.editor ?? new LineEditor({ columns, hint: options.hint ?? "" });
      if (!sameUnits(unitsOf(editor.draft()), unitsOf(initial))) editor.set(initial);
      widget = editorWidget(editor, {
        escape: options.escape === true,
        columns,
        colour: !this.#noColor,
        keeps: options.editor !== undefined,
      });
      draft = () => editor.text();
    } else {
      const text = textWidget({ label, mark: ">", initial: textOf(initial) });
      widget = options.escape
        ? {
            ...text,
            key: (key) => (key.name === "escape" ? { value: ESCAPED } : text.key(key)),
            done: (outcome) =>
              "value" in outcome && outcome.value === ESCAPED
                ? null
                : text.done(outcome as Outcome<string>),
          }
        : text;
      draft = () => text.text();
    }
    if (signal?.aborted) return { aborted: true, draft: textOf(initial) };
    let ended: { value: string | typeof ESCAPED | Opened } | { stop: StopReason };
    try {
      ended = await this.#runTurn(
        signal,
        (run) => {
          this.#boxInUse = false;
          onUp?.();
          return run(widget);
        },
        { keepOpen: true, wants: false },
      );
    } catch (error) {
      if (signal?.aborted && error === signal.reason) return { aborted: true, draft: draft() };
      throw error;
    }
    if ("value" in ended) {
      const { value } = ended;
      // Only an `escape` prompt answers ESCAPED, so E is true here.
      if (value === ESCAPED) {
        return { escape: true, draft: draft() } as E extends true ? Escaped : never;
      }
      if (typeof value !== "string") return { open: value.open, draft: draft() };
      return { value };
    }
    return ended.stop === "interrupt" ? { interrupt: true } : { eof: true };
  }

  /**
   * A single choice among strings; null when cancelled or closed. The label is drawn through
   * `sanitize` and each choice through `visible` (a provider's model ids are choices); a choice is
   * answered as given. With `cancellable`, Esc
   * or Ctrl-C answers null and leaves the terminal open; otherwise Ctrl-C closes it. Where the
   * input gives lines (`#lines`), one answers with a choice's text or its number, and `initial`
   * isn't used.
   */
  async askChoice(
    label: string,
    choices: readonly string[],
    options: { initial?: string; signal?: AbortSignal; cancellable?: boolean } = {},
  ): Promise<string | null> {
    // questionary's select refuses both too.
    if (choices.length === 0) throw new YianRangeError("askChoice needs at least one choice");
    if (options.initial !== undefined && !choices.includes(options.initial)) {
      throw new YianRangeError(`askChoice's initial ${JSON.stringify(options.initial)} is not one of the choices`);
    }
    const initial = options.initial === undefined ? 0 : choices.indexOf(options.initial);
    const titles = choices.map(visible);
    const escapes = options.cancellable === true;
    // As `approve` shows its title: a sequence in the question is shown, not sent to the terminal.
    const shown = sanitize(label, { sequences: "show" });
    const ended = await this.#runTurn(
      options.signal,
      (run) => pick(run, this.#lines, { label: shown, titles, names: choices, initial, escapes }),
      { keepOpen: escapes },
    );
    return "value" in ended ? choices[ended.value]! : null;
  }

  /**
   * A searchable choice among `choices` (`Picker`): the index picked, or null when Esc or Ctrl-C
   * cancels it, which leaves the terminal open, or the terminal is closed. Each choice is drawn
   * through `visible`. Where the input gives lines (`#lines`), one answers with a title or its
   * number, each listed with its detail.
   */
  async askPick(
    label: string,
    choices: readonly PickChoice[],
    options: { initial?: number; signal?: AbortSignal } = {},
  ): Promise<number | null> {
    if (choices.length === 0) throw new YianRangeError("askPick needs at least one choice");
    const shown = choices.map((choice) => ({
      title: visible(choice.title),
      ...(choice.detail === undefined ? {} : { detail: visible(choice.detail) }),
      ...(choice.also === undefined ? {} : { also: choice.also }),
    }));
    const initial = options.initial ?? 0;
    const output = this.#output;
    const ask = (run: RunWidget): Promise<number> => {
      if (this.#lines) {
        const titles = shown.map(({ title, detail }) => (detail ? `${title} · ${detail}` : title));
        return pick(run, true, { label, titles, names: choices.map(({ title }) => title), initial });
      }
      const size = { columns: () => columnsOf(output), rows: () => rowsOf(output) };
      return run(pickerWidget(new Picker({ label, choices: shown, initial, ...size })));
    };
    const ended = await this.#runTurn(options.signal, ask, { keepOpen: true });
    return "value" in ended ? ended.value : null;
  }

  /**
   * Show `draw`'s rows on the whole screen, the alternate one, until Escape, `q`, Enter or Ctrl-C,
   * or `signal` aborts; then give back the screen as it was and call `onClose`, before any prompt
   * queued behind takes the terminal. `draw` gets the columns, the rows and whether a prompt that
   * wants an answer (any but a `readLine`) waits behind the screen, and is called again on each
   * `subscribe` callback, each key, each time that changes and each resize the output tells of (and
   * before a key once the size changed since the last frame); rows past the screen's height are
   * left out and each is cut to the width. `cursor` places the cursor after each draw, as a
   * prompt's frame does (its row among the rows, and the text before it there); `null` hides it.
   * Given `key`, every key but Ctrl-C goes to it (a paste as one key), with whether a prompt waits
   * behind, in place of the keys that close the screen; it returns whether to close it. Does
   * nothing on a plain terminal or an input that isn't a TTY, and when the terminal is closed.
   * Ctrl-C leaves the terminal open.
   */
  async showScreen(options: {
    draw: (columns: number, rows: number, waiting: boolean) => readonly string[];
    cursor?: () => { row: number; before: string } | null;
    key?: (key: Key, waiting: boolean) => boolean;
    subscribe?: (redraw: () => void) => () => void;
    onClose?: () => void;
    signal?: AbortSignal;
  }): Promise<void> {
    if (this.#plain || this.#input.isTTY !== true || options.signal?.aborted) return;
    const output = this.#output;
    const waiting = () => this.#waiting > 0;
    const widget: Widget<null> = {
      preface: "",
      screen: true,
      lines: () => [...options.draw(columnsOf(output), rowsOf(output), waiting())],
      cursor: () => options.cursor?.() ?? null,
      key(key) {
        if (options.key !== undefined) return options.key(key, waiting()) ? { value: null } : undefined;
        if (key.paste) return undefined;
        const plain = !key.ctrl && !key.meta;
        const leave = key.name === "return" || key.name === "enter" || key.str === "q";
        // A lone Escape can arrive marked meta.
        return key.name === "escape" || (plain && leave) ? { value: null } : undefined;
      },
      done: () => null,
      watch: (redraw) => {
        const stop = options.subscribe?.(redraw);
        this.#onWaiting.add(redraw);
        return () => {
          stop?.();
          this.#onWaiting.delete(redraw);
        };
      },
      closed: options.onClose,
    };
    try {
      // The user opened it, so no key of theirs is dropped.
      await this.#runTurn(options.signal, (run) => run(widget), { keepOpen: true, grace: false });
    } catch (error) {
      if (!(options.signal?.aborted && error === options.signal.reason)) throw error;
    }
  }

  /**
   * Ask the user to approve an action: write `body` and the unified `diff` when there is one (with
   * `frame`, as a card: `diffCard`), then select among `choices` under `title`, `preselect` (or
   * `APPROVAL_INITIAL`) preselected. Letters move to the choice they begin, and keys meant for the
   * input box it opens over answer nothing (`approvalWidget`). All the text is drawn through
   * `sanitize`, its escape sequences shown rather than dropped. Returns the chosen choice; the last
   * one (the reject) for Ctrl-C, which leaves the terminal open; null without drawing or reading
   * when the terminal is plain, closed or its input isn't a TTY, and null when the input ends or
   * `signal` aborts.
   */
  async approve(request: ApproveRequest): Promise<string | null> {
    const { choices, signal } = request;
    if (choices.length === 0) throw new YianRangeError("approve needs at least one choice");
    // Only a person at a terminal can approve: piped input could approve on their behalf.
    if (this.#plain || this.#input.isTTY !== true || signal?.aborted) return null;
    // A sequence is shown, not dropped: what the user approves must not hide anything it holds.
    const shown = (text: string): string => sanitize(text, { sequences: "show" }).replaceAll("\t", "    ");
    const title = shown(request.title.replaceAll("\n", "^J"));
    const texts = [request.body, request.diff ?? ""].map(shown);
    const columns = columnsOf(this.#output);
    // On one row, after its mark: a name in it could start the next.
    const label = fitMiddle(title, Math.max(1, columns - cells("? ")));
    const card = request.frame
      ? diffCard(title, texts[0]!, texts[1]!, columns)
      : texts
          .filter((text) => text !== "")
          .flatMap((text) => text.replace(/\n$/, "").split("\n"))
          .flatMap((line) => hangingRows(line, columns));
    const titles = choices.map(shown);
    if (request.preselect !== undefined && !choices.includes(request.preselect)) {
      const named = JSON.stringify(request.preselect);
      throw new YianRangeError(`approve's preselect ${named} is not one of the choices`);
    }
    const initial = request.preselect === undefined ? APPROVAL_INITIAL : choices.indexOf(request.preselect);
    // Asked behind a screen, the card opens once the user leaves the screen, not the box.
    const behindScreen = this.#onScreen;
    let ended: { value: number } | { stop: StopReason };
    try {
      ended = await this.#runTurn(
        signal,
        (run) => {
          this.#print(card);
          const inUse = this.#withdrawn || (!behindScreen && (this.#watch?.inUse() ?? this.#boxInUse));
          return run(approvalWidget({ label, titles, names: titles, initial }, inUse, this.#now));
        },
        // The menu itself drops the keys that come too soon, since they show the box is in use.
        { keepOpen: true, grace: false },
      );
    } catch (error) {
      if (signal?.aborted && error === signal.reason) return null;
      throw error;
    }
    if ("value" in ended) return choices[ended.value]!;
    return ended.stop === "interrupt" ? choices[choices.length - 1]! : null;
  }

  /**
   * Prompt for each declaration not in `supplied` (key presence, `Object.hasOwn`), all in one turn;
   * an inbox input is never asked for.
   * Returns the explicit answers (omitted inputs absent, Set null a present null), `{}` without
   * drawing when nothing is missing, or null when cancelled or the terminal is closed. Throws what
   * a widget or the output throws.
   */
  async promptInputs(
    decls: readonly Parameter[],
    supplied: Readonly<Record<string, unknown>>,
  ): Promise<Record<string, unknown> | null> {
    // An inbox takes events through `send`, never a value at the start.
    const missing = decls.filter(
      (decl) => !isInboxType(decl.contract?.type ?? null) && !Object.hasOwn(supplied, decl.name),
    );
    if (missing.length === 0) return {};
    const ended = await this.#runTurn(undefined, async (run) => {
      const gathered: [string, unknown][] = [];
      for (const decl of missing) {
        const value = await promptInput(run, this.#lines, decl);
        if (value === OMIT_INPUT) continue;
        gathered.push([decl.name, value === NULL_INPUT ? null : value]);
      }
      // `fromEntries` defines each key as data, so an input named `__proto__` stays an entry.
      return Object.fromEntries(gathered);
    });
    return "value" in ended ? ended.value : null;
  }

  /**
   * The run's ask handler (an `AskUserHandler` from tools/registry.ts): asks `request` in one
   * turn and returns the answer. A question set (`questions`, an `ask` node's
   * `QuestionSpec`s) answers a record keyed by header; `options` a single choice; otherwise a
   * free-text prompt. An `ask` node's answer fits its type (`answerTypeOf`): a `Literal` is a
   * choice, and an answer that doesn't fit prints why and is asked for again. Where the input gives
   * lines (`#lines`), each question takes one. An Enter answers only a question that could be read
   * (`withoutEarlyEnter`), except from a pipe.
   *
   * @throws `ctx.signal.reason` when the signal aborts first, or when Ctrl-C or a closed terminal
   *   ends the call after the signal aborted (an `onStop` that aborts it, say).
   * @throws TerminalStopped `"interrupt"` for Ctrl-C, `"eof"` for the end of input (even when the
   *   signal then aborted), `"closed"` when the terminal is closed.
   */
  // A field, so a host can pass `terminal.askUser` unbound as the `ask` handler.
  readonly askUser = async (request: AskUserRequest, ctx: ToolContext): Promise<unknown> => {
    const signal = ctx.signal;
    const print = (rows: readonly string[]): void => this.#print(rows);
    const columns = (): number => columnsOf(this.#output);
    const refuse = (why: string): void => this.#refuse(why);
    const ended = await this.#runTurn(signal, (turn) => {
      const run: RunWidget = (widget) => turn(this.#piped ? widget : withoutEarlyEnter(widget, this.#now, this.#plain));
      const asking = { run, print, refuse, columns, lines: this.#lines, check: buildValueAs };
      return promptRequest(asking, request, answerTypeOf(ctx));
    });
    if ("value" in ended) return ended.value;
    if (ended.stop !== "eof" && signal.aborted) throw signal.reason;
    throw new TerminalStopped(ended.stop);
  };

  /**
   * Print why the answers of the turn's last prompts are refused, for them to be asked for again. From
   * a pipe, whose next line is for the next question, this ends the terminal as the end of input does.
   *
   * @throws TerminalStopped `"eof"` from a pipe.
   */
  #refuse(why: string): void {
    this.#print([style("31", why)]);
    if (!this.#piped) return;
    this.#turn!.ending ??= "eof";
    this.#closed = true;
    throw new TerminalStopped("eof");
  }

  /**
   * Close the terminal: the active prompt ends, queued and later prompts are refused, listeners
   * detach, input pauses, and a `holdRaw` ends.
   */
  close(): void {
    this.#closed = true;
    this.#release();
    const turn = this.#turn;
    if (turn !== undefined) {
      // The turn's own cleanup detaches and pauses, outside any key dispatch.
      turn.ending ??= "closed";
      turn.wake();
    } else if (this.#attached) {
      this.#detach();
      quietly(() => this.#input.pause());
    }
  }

  /**
   * Keep the terminal raw between prompts and watches until the returned release is called or the
   * terminal closes: the keys typed meanwhile wait in the tty, which a cooked tty would drop past
   * its queue (about 2 KB on macOS). The input still pauses between them. The release, once only,
   * gives back the mode from before, when the prompt or watch up, if any, ends. Does nothing on a
   * plain or closed terminal, an input that isn't a TTY, or one already held.
   */
  holdRaw(): () => void {
    const input = this.#input;
    if (this.#plain || this.#closed || this.#held !== undefined) return () => {};
    if (input.isTTY !== true || typeof input.setRawMode !== "function") return () => {};
    // A prompt or watch up has set raw mode itself; the mode to give back is the one before it.
    const wasRaw = this.#watch?.wasRaw ?? this.#turn?.wasRaw ?? input.isRaw === true;
    // A `process.exit()` elsewhere skips the release.
    const held = { wasRaw, onExit: () => quietly(() => input.setRawMode!(false)) };
    this.#held = held;
    process.once("exit", held.onExit);
    quietly(() => input.setRawMode!(true));
    return () => {
      if (this.#held === held) this.#release();
    };
  }

  /** End the `holdRaw`, if any: its mode goes back now, or as the prompt or watch up ends. */
  #release(): void {
    const held = this.#held;
    if (held === undefined) return;
    this.#held = undefined;
    quietly(() => process.removeListener("exit", held.onExit));
    if (this.#turn === undefined && this.#watch === undefined) {
      quietly(() => this.#input.setRawMode!(held.wasRaw));
    }
  }

  /**
   * Watch the keys while no prompt is up, until `signal` aborts: Escape calls `onKey("escape")`
   * and Ctrl-C `onKey("interrupt")`, rather than raising SIGINT, since the input is raw; other keys
   * wait for the next prompt. Given `edit`, every key but Ctrl-C goes to it first, and only one it
   * doesn't take (returns false for) goes on as above; bracketed paste is then on while the watch
   * runs, so a paste reaches it as one key holding the text, its newlines kept. `inUse` says whether
   * the box it edits is in use (`LineEditor.inUse`), which an `approve` that opens over it asks.
   * Started with no prompt up, the watch first takes the keys that came since the last prompt ended,
   * in order and the same way, before it returns. A prompt meanwhile takes the keys as usual, and the
   * watch goes on after it. Does nothing on a plain terminal or an input that isn't a TTY.
   */
  watchKeys(
    signal: AbortSignal,
    onKey: (key: "escape" | "interrupt") => void,
    edit: ((key: Key) => boolean) | null = null,
    inUse: () => boolean = () => false,
  ): void {
    const input = this.#input;
    if (this.#plain || this.#closed || signal.aborted) return;
    if (input.isTTY !== true || typeof input.setRawMode !== "function") return;
    this.#attach();
    const watch = { onKey, edit, inUse, wasRaw: this.#held?.wasRaw ?? input.isRaw === true };
    this.#watch = watch;
    const output = this.#output;
    // A `process.exit()` elsewhere skips the restore below.
    const onExit = (): void => {
      quietly(() => input.setRawMode!(false));
      if (edit !== null) quietly(() => output.write(PASTE_OFF));
    };
    process.once("exit", onExit);
    quietly(() => input.setRawMode!(true));
    if (edit !== null && this.#turn === undefined) quietly(() => output.write(PASTE_ON));
    input.resume();
    const end = (): void => {
      if (this.#watch === watch) {
        this.#watch = undefined;
        this.#boxInUse = inUse();
      }
      quietly(() => process.removeListener("exit", onExit));
      // A turn holding the terminal restores it when it ends.
      if (this.#turn !== undefined) return;
      quietly(() => input.setRawMode!(this.#held !== undefined || watch.wasRaw));
      if (edit !== null) quietly(() => output.write(PASTE_OFF));
      quietly(() => input.pause());
    };
    signal.addEventListener("abort", end, { once: true });
    // Keys typed just after a prompt ended (with its line, say) are as much the watch's as those
    // typed a moment later. Each goes through `#dispatch` again, last, since a handler may end the
    // watch: what the watch leaves, or what comes after it ended, waits for the next prompt.
    if (this.#turn === undefined) {
      const typed = this.#buffer;
      this.#buffer = [];
      for (const key of typed) this.#dispatch(key);
    }
  }

  /** Normalize one keypress and hand it to the active widget, or buffer it for the next one. */
  readonly #onKeypress = (
    str: string | undefined,
    raw: { name?: string; ctrl?: boolean; meta?: boolean; shift?: boolean; sequence?: string } | undefined,
  ): void => {
    const name = raw?.name;
    // A key typed soon after a lone Escape arrives as Alt+key. No prompt binds Alt, so the Escape
    // is dropped and the key stays the one typed, marked `escaped`.
    const alt = raw?.meta === true ? /^\x1b([^\x00-\x1f\x7f])$/su.exec(raw.sequence ?? "") : null;
    if (name === "paste-start") {
      this.#pasting ??= [];
      this.#pasteIdle();
      return;
    }
    // A paste whose end never came (a terminal dropped it) would keep every later key, Enter and
    // Ctrl-C too. Once it has paused, Escape ends it as it is and Ctrl-C drops it; a pause alone
    // doesn't end it, since a slow link can pause one that is still coming.
    const hatch = name === "escape" || (raw?.ctrl === true && name === "c");
    if (this.#pasting !== null && this.#pasteStalled && hatch) {
      return this.#endPaste(name === "escape");
    }
    if (name === "enter" && this.#afterReturn) {
      this.#afterReturn = false;
      return;
    }
    this.#afterReturn = name === "return";
    // A paste reaches the widget as one key holding its text, so a long one can become a token:
    // its newlines kept, the keys it holds (arrows, Escape, Ctrl-C) only text.
    if (this.#pasting !== null && name !== "paste-end") {
      const text = name === "return" || name === "enter" ? "\n" : (str ?? "");
      if (this.#pasted + text.length <= PASTE_MAX_CHARS) {
        this.#pasting.push(text);
        this.#pasted += text.length;
      }
      this.#pasteIdle();
      return;
    }
    if (name === "paste-end") return this.#endPaste(true);
    const meta = raw?.meta === true && alt === null;
    const shift = raw?.shift === true;
    const escaped = alt === null ? {} : { escaped: true };
    this.#dispatch({ name, ctrl: raw?.ctrl === true, meta, shift, str: alt?.[1] ?? str, paste: false, ...escaped });
  };

  /** A key of the paste arrived: it hasn't paused, and its pause starts again. */
  #pasteIdle(): void {
    this.#pasteStalled = false;
    clearTimeout(this.#pasteTimer);
    this.#pasteTimer = setTimeout(() => (this.#pasteStalled = true), PASTE_IDLE_MS);
    // The pause only arms Escape and Ctrl-C, so it never keeps the process up.
    this.#pasteTimer.unref?.();
  }

  /** End the paste arriving: hand its text on as one paste key, or drop it unless `keep`. */
  #endPaste(keep: boolean): void {
    clearTimeout(this.#pasteTimer);
    const text = this.#pasting?.join("") ?? "";
    this.#pasting = null;
    this.#pasted = 0;
    this.#pasteStalled = false;
    if (!keep || text === "") return;
    this.#dispatch({ name: undefined, ctrl: false, meta: false, str: text, paste: true });
  }

  /** Hand `key` to the active widget or the watch, or buffer it for the next widget. */
  #dispatch(key: Key): void {
    const watch = this.#turn === undefined ? this.#watch : undefined;
    const redraw = this.#redraws(key);
    // Ctrl-C still works in the grace after a prompt took a line's place, and so does Ctrl-L,
    // which answers nothing.
    const graced =
      this.#graced !== undefined && this.#turn === this.#graced && this.#now() < this.#graceUntil;
    if (graced && !(key.ctrl && key.name === "c") && !redraw) return;
    if (this.#active) this.#active.key(key);
    else if (redraw && this.#turn === undefined) {
      // The live rows are the host's (a watch's box under a reply): drawn again as they are.
      this.#live.rerender();
      this.#live.flush();
    } else if (watch !== undefined && key.ctrl && key.name === "c") watch.onKey("interrupt");
    else if (watch?.edit?.(key) === true) this.#withdrawn = false;
    else if (watch !== undefined && key.name === "escape") watch.onKey("escape");
    else this.#buffer.push(key);
  }

  /** Whether `key` is Ctrl-L, which draws yian's rows again in place: on a TTY, not plain. */
  #redraws(key: Key): boolean {
    return key.ctrl && !key.meta && key.name === "l" && !this.#plain && this.#input.isTTY === true;
  }

  /** The input ended or failed (EIO when the terminal goes away): the active or next widget ends. */
  readonly #onEnd = (): void => {
    this.#ended = true;
    this.#active?.end();
  };

  /** Start decoding keys and listen to the input, once for the terminal's life. */
  #attach(): void {
    if (!this.#attached) {
      this.#attached = true;
      // Readline reads only the timeout from the interface it is given (and sets two flags on it), so
      // a plain object sets the timeout without an interface over the input.
      emitKeypressEvents(this.#input, { escapeCodeTimeout: ESCAPE_CODE_TIMEOUT_MS } as unknown as Interface);
      this.#input.on("keypress", this.#onKeypress);
      this.#input.on("end", this.#onEnd);
      this.#input.on("error", this.#onEnd);
    }
    // A stream that already emitted `end` never emits it again.
    if (this.#input.readableEnded === true || this.#input.destroyed === true) this.#ended = true;
  }

  /**
   * Stop listening to the input and drop buffered keys. `emitKeypressEvents` keeps its own `data`
   * listener until the next chunk arrives, on both runtimes, so only our listeners go.
   */
  #detach(): void {
    if (!this.#attached) return;
    this.#attached = false;
    this.#input.removeListener("keypress", this.#onKeypress);
    this.#input.removeListener("end", this.#onEnd);
    this.#input.removeListener("error", this.#onEnd);
    this.#buffer = [];
    this.#endPaste(false);
  }

  /**
   * Run `fn` as one turn of the FIFO: wait for the turns before it, take the terminal (raw mode,
   * listeners, input flowing), let `fn` run widgets, then restore the terminal on every outcome.
   * A plain terminal sets raw mode only with `raw`. While it waits behind another, it counts as
   * wanting an answer (`showScreen` says so) unless `wants` is false. One that wants an answer
   * and opens over the live box or in a yielded line's place drops keys for `YIELD_GRACE_MS`
   * unless `grace` is false.
   * Returns `fn`'s value, or the stop that ended the turn (Ctrl-C, end of input, a closed
   * terminal); throws `signal`'s reason when it aborted first, else `fn`'s error.
   */
  async #runTurn<R>(
    signal: AbortSignal | undefined,
    fn: (run: RunWidget) => Promise<R>,
    options: { keepOpen?: boolean; raw?: boolean; wants?: boolean; grace?: boolean } = {},
  ): Promise<{ value: R } | { stop: StopReason }> {
    const { keepOpen = false, raw = false, wants = true, grace = true } = options;
    if (this.#closed) return { stop: "closed" };
    signal?.throwIfAborted();
    const ahead = this.#tail;
    const { promise: finished, resolve: release } = Promise.withResolvers<void>();
    // The turn behind this one waits for the one ahead too, even when this one leaves early.
    this.#tail = ahead.then(() => finished);
    const turn: Turn = {
      signal,
      keepOpen,
      ending: undefined,
      wake: () => {},
      wasRaw: false,
      printed: 0,
      keyed: false,
    };
    const { promise: queuedAbort, resolve: leaveQueue } = Promise.withResolvers<void>();
    const onAbort = (): void => {
      // A queued turn whose signal aborts after the terminal closed is refused as closed.
      turn.ending ??= this.#closed ? "closed" : "aborted";
      leaveQueue();
      turn.wake();
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    const input = this.#input;
    const output = this.#output;
    const setsRaw = (!this.#plain || raw) && input.isTTY === true && typeof input.setRawMode === "function";
    // A `process.exit()` elsewhere skips the `finally` below.
    const onExit = (): void => {
      if (setsRaw) quietly(() => input.setRawMode!(false));
      quietly(() => output.write(SHOW_CURSOR + PASTE_OFF + (this.#onScreen ? ALT_OFF : "")));
    };
    let started = false;
    let result: { value: R } | { error: unknown } | undefined;
    try {
      // Counted while it waits behind another turn, so a screen up can say a prompt waits.
      const counted = wants && this.#turn !== undefined;
      if (counted) this.#countWaiting(1);
      try {
        await Promise.race([ahead, queuedAbort]);
      } finally {
        if (counted) this.#countWaiting(-1);
      }
      if (turn.ending === undefined && this.#closed) turn.ending = "closed";
      if (turn.ending === undefined) {
        started = true;
        this.#turn = turn;
        turn.printed = this.#live.printed;
        // A prompt over the live box (a watch's editor) or in a yielded line's place: the user
        // may have been typing in the line, and what they typed for it answers nothing here. A
        // line prompt is the line itself coming back, so it takes its keys.
        const overLine = this.#yielded || (this.#watch?.edit ?? null) !== null;
        this.#yielded = false;
        if (wants && grace && overLine) {
          this.#buffer = [];
          this.#graced = turn;
          this.#graceUntil = this.#now() + YIELD_GRACE_MS;
        }
        this.#printed = false;
        quietly(() => this.#onActive?.(true, false));
        this.#attach();
        // Read at turn start: while queued, the turn ahead may still hold the terminal raw. Under a
        // watch or `holdRaw` the terminal is raw for it; the mode before is the one to restore.
        turn.wasRaw = this.#watch?.wasRaw ?? this.#held?.wasRaw ?? input.isRaw === true;
        // Even without raw mode the widgets hide the cursor and turn bracketed paste on.
        process.once("exit", onExit);
        if (setsRaw) input.setRawMode!(true);
        input.resume();
        result = { value: await fn((widget) => this.#runWidget(widget, turn)) };
      }
    } catch (error) {
      result = { error };
    } finally {
      signal?.removeEventListener("abort", onAbort);
      if (started) {
        this.#turn = undefined;
        this.#withdrawn = turn.ending === "aborted" && (turn.keyed ? wants : this.#withdrawn);
        // Each step runs on its own, cooked mode first, so a failing one never skips the rest.
        // Pausing here, in a promise continuation rather than inside the key dispatch, keeps a
        // piped stdin from being restarted by its read-ahead.
        // A watch still running keeps the terminal raw and the input flowing, and restores `wasRaw`
        // itself when it ends; `holdRaw` keeps it raw.
        const watch = this.#watch;
        if (watch !== undefined) watch.wasRaw = turn.wasRaw;
        const keepRaw = watch !== undefined || this.#held !== undefined || turn.wasRaw;
        if (setsRaw) quietly(() => input.setRawMode!(keepRaw));
        quietly(() => process.removeListener("exit", onExit));
        if (watch === undefined) quietly(() => input.pause());
        if (this.#closed) quietly(() => this.#detach());
        // The host draws its live rows over what the turn left, the rows it printed for good
        // above them, in one write; what it doesn't draw goes out after. The cursor shows again
        // unless the host hides it.
        this.#live.hideCursor(false);
        quietly(() => this.#onActive?.(false, this.#printed));
        if (!this.#plain) quietly(() => this.#live.flush());
        const cursor = this.#live.cursorHidden ? "" : SHOW_CURSOR;
        // A watch with an editor still takes pastes.
        quietly(() => output.write(cursor + (watch?.edit ? PASTE_ON : PASTE_OFF)));
      }
    }
    const ending = turn.ending;
    // After the restore, so a handler that prints or exits never meets a raw terminal; before the
    // turns behind are released, so they see what `onStop` did.
    // Only the turn that closed the terminal records "interrupt" or "eof", so this runs once; a
    // `keepOpen` turn hands its stop to its caller instead.
    if ((ending === "interrupt" || ending === "eof") && !keepOpen) quietly(() => this.#onStop?.(ending));
    release();
    if (ending !== undefined && ending !== "aborted") return { stop: ending };
    if (signal?.aborted) throw signal.reason;
    if (result !== undefined && "value" in result) return result;
    throw result!.error;
  }

  /** Print `rows` for good above the prompt drawn next: written now on a plain terminal. */
  #print(rows: readonly string[]): void {
    if (this.#plain) this.#output.write(`${rows.join("\r\n")}\r\n`);
    else this.#live.stage(rows);
  }

  /** Change the count of turns that wait for an answer by `by`, and tell the listeners. */
  #countWaiting(by: number): void {
    this.#waiting += by;
    for (const listener of [...this.#onWaiting]) quietly(listener);
  }

  /**
   * Run `widget` inside `turn` until it ends: draw it, feed it keys, collapse it. Ctrl-C or the end
   * of input records the turn's stop and closes the terminal; the turn restores everything after.
   */
  async #runWidget<T>(widget: Widget<T>, turn: Turn): Promise<T> {
    const stopped = (): unknown =>
      turn.ending === "aborted" ? turn.signal!.reason : new TerminalStopped(turn.ending!);
    if (turn.ending !== undefined) throw stopped();
    const output = this.#output;
    let outcome: Outcome<T> | undefined;
    const { promise: settled, resolve: settle } = Promise.withResolvers<void>();
    // The first outcome wins: a later abort, key or error can't replace it.
    const finish = (ended: Outcome<T>): void => {
      if (outcome !== undefined) return;
      outcome = ended;
      this.#active = undefined;
      settle();
    };
    const stop = (reason: "interrupt" | "eof"): void => {
      if (turn.ending === undefined) {
        turn.ending = reason;
        // A chat counts Ctrl-C presses at its line prompt, so the first one mustn't end the session.
        if (!(turn.keepOpen && reason === "interrupt")) this.#closed = true;
      }
      finish({ stop: turn.ending });
    };
    turn.wake = () => finish({ stop: turn.ending! });
    const live = this.#live;
    // The size a screen widget's frame was last drawn at.
    let drawnAt = "";
    const size = (): string => `${columnsOf(output)}x${rowsOf(output)}`;
    // With `again` (Ctrl-L), every row is drawn again in place, the turn's rows above it too.
    const draw = (again = false): void => {
      // A plain prompt is written once, as it opens; a refused line adds only its error, since
      // the cooked tty already echoed the line.
      if (this.#plain) {
        const refused = widget.refused?.();
        if (refused !== undefined) output.write(`${refused}\n`);
        return;
      }
      const lines = widget.lines();
      if (widget.screen) {
        // From the top, one screen row each, so the screen never scrolls.
        const columns = columnsOf(output);
        const rows = lines.slice(0, rowsOf(output)).map((line) => clip(line, columns));
        const cursor = widget.cursor();
        // The cursor is hidden while the frame draws, and shows only where it places it.
        const place =
          cursor === null || cursor.row >= rows.length
            ? ""
            : `${ESC}${cursor.row + 1};${Math.min(cells(cursor.before), columns - 1) + 1}H${SHOW_CURSOR}`;
        const frame = `${ESC}H${HIDE_CURSOR}${rows.map((row) => `${row}${ESC}K`).join("\r\n")}${ESC}J${place}`;
        output.write(again ? `${SYNC_ON}${frame}${SYNC_OFF}` : frame);
        drawnAt = size();
        return;
      }
      if (again) live.rerender(live.printed - turn.printed);
      const cursor = widget.cursor();
      live.draw(lines, cursor === null ? null : { line: cursor.row, before: cursor.before });
    };
    let drawing = false;
    // The keys of one chunk of input come in one synchronous burst, so they get one frame, drawn
    // once the burst is over: a long paste without bracketed paste would otherwise draw a frame
    // per character. A plain terminal still draws per key: a refused line's error must be written
    // before the next line's keys.
    const redraw = (): void => {
      if (this.#plain) return draw();
      if (drawing) return;
      drawing = true;
      queueMicrotask(() => {
        drawing = false;
        if (outcome !== undefined) return;
        try {
          draw();
        } catch (error) {
          finish({ error });
        }
      });
    };
    const feed = (key: Key): void => {
      try {
        if (key.ctrl && key.name === "c") return stop("interrupt");
        if (this.#redraws(key)) return draw(true);
        // A screen the terminal was resized under is drawn again first: the key meets that frame.
        if (widget.screen && !this.#plain && drawnAt !== size()) draw();
        turn.keyed = true;
        const ended = widget.key(key);
        if (ended !== undefined) return "value" in ended ? finish(ended) : stop(ended.stop);
        const refused = this.#piped ? widget.refused?.() : undefined;
        if (refused !== undefined) {
          this.#print([refused]);
          return stop("eof");
        }
        redraw();
      } catch (error) {
        finish({ error });
      }
    };
    let unwatch = (): void => {};
    try {
      if (this.#plain) output.write(`${widget.preface}${widget.lines().join("\n")}\n`);
      else {
        // The rows printed for good so far go out on the main screen, before another is up.
        if (widget.screen) live.flush();
        else {
          const preface = widget.preface.split("\r\n").slice(0, -1);
          live.stage(preface);
        }
        const screen = widget.screen ? ALT_ON : "";
        this.#onScreen = widget.screen === true;
        // The cursor shows only where a frame places it.
        live.hideCursor(true);
        output.write(screen + PASTE_ON + HIDE_CURSOR);
      }
      draw();
      this.#active = { key: feed, end: () => stop("eof") };
      const again = (): void => {
        if (outcome !== undefined) return;
        try {
          draw();
        } catch (error) {
          finish({ error });
        }
      };
      const stopWatch = widget.watch?.(again) ?? (() => {});
      // Drawn again as the terminal is resized, where the output says so.
      const resizes = !this.#plain ? (output as Partial<Pick<NodeJS.EventEmitter, "on" | "off">>) : {};
      resizes.on?.("resize", again);
      unwatch = () => {
        stopWatch();
        resizes.off?.("resize", again);
      };
      while (outcome === undefined && this.#buffer.length > 0) feed(this.#buffer.shift()!);
      if (outcome === undefined && this.#ended) stop("eof");
      await settled;
      const ended = outcome!;
      // A screen widget leaves no line: the screen it had is given back (below) as it was.
      if (!widget.screen) {
        // A `readLine` a deadline took down leaves no line: the prompt comes back after the reply.
        const vanish = turn.keepOpen && "stop" in ended && ended.stop === "aborted";
        const line = vanish ? null : widget.done(ended);
        // Drawn with the next frame: the host's live rows as the turn ends, or the next widget's.
        if (!this.#plain) {
          if (line !== null) live.stage(line.split("\n"));
          live.set(widget.keeps === true ? widget.lines() : [], null);
          this.#printed ||= line !== null;
        }
      }
    } catch (error) {
      finish({ error });
    } finally {
      this.#active = undefined;
      quietly(unwatch);
      if (widget.screen && !this.#plain) quietly(() => output.write(ALT_OFF));
      if (widget.screen) this.#onScreen = false;
      if (widget.closed) quietly(widget.closed);
    }
    const ended = outcome!;
    if ("value" in ended) return ended.value;
    if ("error" in ended) throw ended.error;
    throw stopped();
  }
}

/**
 * An example for the scalars whose accepted text isn't evident from the type name: a date or
 * datetime (a bare date is not a valid datetime).
 */
const FORMAT_EXAMPLE: ReadonlyMap<ValueKind, string> = new Map([
  [ValueKind.DATE, "2026-05-21"],
  [ValueKind.DATETIME, "2026-05-21T14:30"],
]);

/**
 * The prompt label for one declared input: its name, canonical type, `*` / `[optional]` /
 * `[default: <text form>]`, and a date/datetime example when there is no default.
 *
 * @example
 * inputLabel(asOf); // "as_of (Optional(date)) [optional] e.g. 2026-05-21"
 */
export function inputLabel(decl: Parameter): string {
  const parts = [decl.name];
  const type = decl.contract?.type;
  if (type !== undefined) parts.push(`(${shownTypeLabel(type)})`);
  // Keyed off the kind, so `Optional(date)` gets the example too.
  const example = type === undefined ? undefined : FORMAT_EXAMPLE.get(type.kind);
  const hint = example === undefined ? [] : [`e.g. ${example}`];
  if (decl.required) parts.push("*", ...hint);
  // A default is a yian value (an int is a bigint); it already shows the format, so no example.
  else if (decl.hasDefault) parts.push(`[default: ${writeAsText(decl.default as Value)}]`);
  else parts.push("[optional]", ...hint);
  return parts.join(" ");
}

/** Throws a `TypeCheckError` saying why when a value doesn't fit a type, as `buildValueAs` does. */
export type TypeCheck = (type: Type, value: unknown) => unknown;

/** A user mistake in a list/object editor answer, shown in the editor for correction. */
class StructuredInputError extends YianRangeError {
  override name = "StructuredInputError";
}

/**
 * Parse and recursively validate one list/object editor answer, read as yian's codec JSON.
 * The root shape is checked before the type, so even a nullable declaration refuses a textual
 * `null`: an explicit null is its own prompt action.
 *
 * @returns The native JSON array or object.
 * @throws StructuredInputError (a RangeError) for invalid JSON, a value nesting too deep, the wrong
 *   root shape or a value `check` refuses (`$<path>: <reason>`).
 * @throws TypeError when `type` is neither a list nor an object.
 */
export function parseStructuredInput(
  raw: string,
  type: Type,
  name: string,
  check: TypeCheck = buildValueAs,
): JsonValue {
  let parsed: JsonValue;
  try {
    parsed = parseJson(raw, "codec");
    rejectDeepNesting(parsed, `input ${reprText(name)}`);
  } catch (error) {
    if (error instanceof JSONDecodeError) {
      throw new StructuredInputError(`Invalid JSON at line ${error.line}, column ${error.column}: ${error.reason}`);
    }
    if (error instanceof TypeCheckError) throw new StructuredInputError(error.message);
    throw error;
  }
  if (isListKind(type.kind)) {
    if (!Array.isArray(parsed)) throw new StructuredInputError("Expected a JSON array");
  } else if (type.kind === ValueKind.OBJECT) {
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new StructuredInputError("Expected a JSON object");
    }
  } else {
    throw new YianTypeError("structured prompt type must be a list or object");
  }
  try {
    check(type, parsed);
  } catch (error) {
    if (!(error instanceof TypeCheckError)) throw error;
    const path = error.path
      .map((segment) => (typeof segment === "number" ? `[${segment}]` : `[${JSON.stringify(segment)}]`))
      .join("");
    throw new StructuredInputError(`$${path}: ${error.message}`);
  }
  return parsed;
}

/** Why `read` refuses a text, undefined when it doesn't: the message of the type error it throws. */
export function refusal(read: () => unknown): string | undefined {
  try {
    read();
  } catch (error) {
    if (error instanceof TypeCheckError || error instanceof StructuredInputError) return error.message;
    throw error;
  }
  return undefined;
}

/** What a list or a record is typed as; `null` for any other type. */
export function jsonShape(type: Type): "a JSON array" | "a JSON object" | null {
  if (isListKind(type.kind)) return "a JSON array";
  return type.kind === ValueKind.OBJECT ? "a JSON object" : null;
}

/** The prompt controls: leave the input absent, give it a present null, open its editor. */
const OMIT_INPUT = Symbol("omit input");
const NULL_INPUT = Symbol("set null");
const ENTER_INPUT = Symbol("enter value");

/** The choice that answers null. */
const SET_NULL = "Set null";

// Unicode whitespace: a text of only these characters is blank.
const BLANK_TEXT = /^[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/u;

/** One select choice: its title and the value choosing it gives. */
interface Choice {
  title: string;
  value: unknown;
}

/** Whether a resolved input contract accepts an explicit null. */
function acceptsNull(type: Type | undefined): boolean {
  return type !== undefined && (type.nullable || type.kind === ValueKind.NONE);
}

/**
 * The omission/null/enter choices `decl` allows and the safe one to preselect: omission for a
 * non-required input, else Enter when `withEnter`, else none.
 */
function controlChoices(
  decl: Parameter,
  type: Type | undefined,
  withEnter = false,
): { choices: Choice[]; initial: number | null } {
  const choices: Choice[] = [];
  let initial: number | null = null;
  if (!decl.required) {
    choices.push({ title: decl.hasDefault ? "↩ Use declared default" : "↩ Omit input", value: OMIT_INPUT });
    initial = 0;
  }
  if (acceptsNull(type)) choices.push({ title: SET_NULL, value: NULL_INPUT });
  if (withEnter) {
    choices.push({ title: "Enter value", value: ENTER_INPUT });
    initial ??= choices.length - 1;
  }
  return { choices, initial };
}

/**
 * Ask for one of `choices` (`pick`), `initial` preselected or, when null, none; return its value. A
 * text value is typed as itself unless a title is the same text, any other choice as its title.
 */
async function choose(
  run: RunWidget,
  lines: boolean,
  label: string,
  choices: readonly Choice[],
  initial: number | null,
): Promise<unknown> {
  const titles = choices.map((choice) => choice.title);
  const names = choices.map(({ title, value }) => (typeof value === "string" && !titles.includes(value) ? value : title));
  return choices[await pick(run, lines, { label, titles, names, initial }, initial)]!.value;
}

/** Ask a yes/no question whose Enter answers no: with `confirmWidget`, or for an input that gives `lines`, a line. */
async function confirm(run: RunWidget, lines: boolean, label: string): Promise<boolean> {
  if (!lines) return run(confirmWidget(label));
  const validate = (line: string) => (line === "" || /^\s*(y|yes|n|no)\s*$/i.test(line) ? undefined : "Answer y or n");
  return /^\s*y/i.test(await run(textWidget({ label, instruction: "(y/N)", validate, strict: true })));
}

/**
 * Run the text editor for one open input. A list/object editor validates JSON in place and returns
 * the native value; a scalar editor checks its text as START would and returns it raw, coerced
 * later at the run boundary. An optional blank answer is `OMIT_INPUT`.
 */
async function promptOpenValue(
  run: RunWidget,
  decl: Parameter,
  type: Type | undefined,
  label: string,
): Promise<unknown> {
  const blankOmits = (text: string): boolean => !decl.required && BLANK_TEXT.test(text);
  const shape = type === undefined ? null : jsonShape(type);
  if (type !== undefined && shape !== null) {
    const value = await run(
      textWidget({
        label,
        instruction: `Enter ${shape}`,
        validate: (text) =>
          blankOmits(text) ? undefined : refusal(() => parseStructuredInput(text, type, decl.name)),
      }),
    );
    return blankOmits(value) ? OMIT_INPUT : parseStructuredInput(value, type, decl.name);
  }
  const value = await run(
    textWidget({
      label,
      validate: (text) => {
        if (blankOmits(text) || type === undefined) return undefined;
        // START's own check: the input's string coercion, then its contract.
        return refusal(() => buildValueAs(type, coerceParam(decl, text)));
      },
    }),
  );
  return blankOmits(value) ? OMIT_INPUT : value;
}

/**
 * Ask for one declared input: its value, `OMIT_INPUT` or `NULL_INPUT`; a stop throws through
 * `run`. A required non-nullable bool confirms; other bools and Literals select among the allowed
 * controls and their values, a required Literal with none preselected; a null-capable open input
 * first selects omit, null or Enter, and an optional blank in its editor returns to the palette;
 * other inputs open their editor directly.
 */
async function promptInput(run: RunWidget, lines: boolean, decl: Parameter): Promise<unknown> {
  const label = inputLabel(decl);
  const type = decl.contract?.type;

  if (type?.kind === ValueKind.BOOLEAN) {
    if (decl.required && !acceptsNull(type)) return confirm(run, lines, label);
    const { choices: controls, initial } = controlChoices(decl, type);
    const values = [
      { title: "true", value: true },
      { title: "false", value: false },
    ];
    return choose(run, lines, label, [...controls, ...values], decl.required ? controls.length + 1 : initial);
  }

  if (type?.tags !== undefined && type.tags.size > 0) {
    const nullCapable = acceptsNull(type);
    const values = Array.from(type.tags)
      .sort(compareCodePoints)
      .map((tag) => ({ title: decl.required && !nullCapable ? tag : `Set value: ${tag}`, value: tag }));
    const { choices: controls, initial } = controlChoices(decl, type);
    return choose(run, lines, label, [...controls, ...values], initial);
  }

  if (type?.kind === ValueKind.NONE) {
    const { choices: controls, initial } = controlChoices(decl, type);
    return choose(run, lines, label, controls, initial ?? 0);
  }

  if (acceptsNull(type)) {
    const { choices: controls, initial } = controlChoices(decl, type, true);
    while (true) {
      const action = await choose(run, lines, label, controls, initial);
      if (action !== ENTER_INPUT) return action;
      const value = await promptOpenValue(run, decl, type, label);
      if (value !== OMIT_INPUT) return value;
    }
  }

  return promptOpenValue(run, decl, type, label);
}

const OTHER = "✎ Other (write your own)";
/** The row of a multi-select whose answer is no option. */
const NONE_OF_THESE = "None of these";

/**
 * `text` safe to draw, through `sanitize`: escape sequences are shown rather than dropped (`^[`
 * for ESC), a tab as `^I`, and BIDI and zero-width characters kept. An ask's text comes from the
 * flow or a model, and a raw escape sequence in it could move the cursor, set the clipboard or
 * forge a link.
 */
function visible(text: string): string {
  return sanitize(text, { sequences: "show", tabs: "show", invisible: "keep" });
}

/** Prints rows for good above the prompt that comes next. */
type Print = (rows: readonly string[]) => void;

/** What a request is asked with. */
interface Asking {
  run: RunWidget;
  print: Print;
  /** Says why an answer is refused, before it is asked for again; throws where it can't be. */
  refuse: (why: string) => void;
  columns: () => number;
  /** Whether the input gives lines, one for each question. */
  lines: boolean;
  /** What an answer is checked with. */
  check: TypeCheck;
}

/**
 * Print the box that opens a question set: who needs the input (`title`), the prompt when there is
 * one, and how many questions follow. Rich's `Panel` look, with no wrapping.
 */
function writePanel(print: Print, title: string, prompt: string, count: number): void {
  const body = [
    style("1", "Your input is needed for ") + style("1;36", title),
    ...(prompt ? prompt.split("\n") : []),
    "",
    style("2", `${count} ${count === 1 ? "question" : "questions"} to answer.`),
  ];
  const head = " human input ";
  const headWidth = cells(head);
  const inner = Math.max(headWidth, ...body.map((row) => cells(row))) + 2;
  const left = Math.floor((inner - headWidth) / 2);
  const lines = [
    style("36", `╭${"─".repeat(left)}${head}${"─".repeat(inner - headWidth - left)}╮`),
    ...body.map((line) => `${style("36", "│")} ${line}${" ".repeat(inner - 2 - cells(line))} ${style("36", "│")}`),
    style("36", `╰${"─".repeat(inner)}╯`),
  ];
  print(lines);
}

/** Print a blank line and the `Question i of N · <header>` rule across `columns()`. */
function writeRule(
  print: Print,
  columns: () => number,
  index: number,
  total: number,
  header: string,
): void {
  const title = style("1", `Question ${index} of ${total}`) + (header ? ` ${style("2", `· ${header}`)}` : "");
  const fill = Math.max(0, columns() - cells(title) - 1);
  print(["", `${title} ${style("36", "─".repeat(fill))}`]);
}

/**
 * The answers `line` gives a multi-select: its parts between commas, each the option it names
 * (`named`) or the user's own answer, once each. Parts that are one option's text together, commas
 * and all, are that option.
 */
function picked(line: string, labels: readonly string[]): string[] {
  const parts = line.split(",");
  const answers: string[] = [];
  while (parts.length > 0) {
    const whole = parts.findLastIndex((_, i) => i > 0 && spelled(parts.slice(0, i + 1).join(","), labels) !== -1);
    const part = parts.splice(0, Math.max(whole, 0) + 1).join(",");
    answers.push(labels[named(part, labels)] ?? part.trim());
  }
  return [...new Set(answers)].filter((answer) => answer !== "");
}

/** An answer as it is given: a text, an option's or the user's own; null; or several, for a multi-select. */
type Given = string | null | (string | null)[];

/** Whether an answer of `type` is the text as it is typed: a `str` without tags, or `Any`. */
function isText(type: Type): boolean {
  return type.tags === undefined && (type.kind === ValueKind.STRING || type.kind === ValueKind.ANY);
}

/** `text` as an answer of `type`, read as an input's is: a list or a record from JSON, else the number or bool it spells. */
function readText(type: Type | null, text: string, check: TypeCheck): unknown {
  if (type === null || isText(type)) return text;
  if (jsonShape(type) !== null) return parseStructuredInput(text, type, "answer", check);
  return coerceParam(new Parameter("answer", { contract: new ValueContract(type), coerceStrings: true }), text);
}

/**
 * Return `given` as a value of `type`, its texts read by `readText`, a multi-select's as the list's
 * items; null alone is the whole answer. With no type, it is the answer as given.
 *
 * @throws TypeCheckError when `check` refuses the value, and StructuredInputError as
 *   `parseStructuredInput` does.
 */
export function readAnswer(type: Type | null, given: Given, check: TypeCheck): unknown {
  if (type === null) return given;
  const read = (typ: Type | null, text: string | null) => (text === null ? null : readText(typ, text, check));
  let value: unknown;
  if (!Array.isArray(given)) value = read(type, given);
  else value = given.length === 1 && given[0] === null ? null : given.map((each) => read(elementType(type), each));
  check(type, value);
  return value;
}

/** `label`, followed by what an answer of `type` looks like unless it is any text. */
export function answerLabel(label: string, type: Type | null): string {
  if (type === null || isText(type)) return label;
  const parts = [label, `(${shownTypeLabel(type)})`];
  if (type.kind === ValueKind.BOOLEAN) parts.push("yes or no");
  if (FORMAT_EXAMPLE.has(type.kind)) parts.push(`e.g. ${FORMAT_EXAMPLE.get(type.kind)}`);
  if (type.nullable) parts.push("or blank for null");
  return parts.join(" ");
}

/**
 * Ask for an answer of `type` with no options of its question's: a `Literal` is a choice among its
 * tags, any other type but text a line that must fit it, its type after the label. One that may be
 * null offers it, as a choice or a blank line.
 */
async function askAnswer({ run, lines, check }: Asking, label: string, type: Type | null): Promise<unknown> {
  if (type?.tags !== undefined) {
    const tags = [...type.tags].sort(compareCodePoints);
    const names = type.nullable ? [...tags, rowName(SET_NULL, tags)] : tags;
    return tags[await pick(run, lines, { label, titles: names.map(visible), names, initial: null })] ?? null;
  }
  if (type === null || isText(type)) return run(textWidget({ label }));
  const shape = jsonShape(type);
  const read = (text: string) => readAnswer(type, type.nullable && BLANK_TEXT.test(text) ? null : text, check);
  const widget = textWidget({
    label: answerLabel(label, type),
    ...(shape === null ? {} : { instruction: `Enter ${shape}` }),
    validate: (text) => refusal(() => read(text)),
    // JSON may hold a tab, which is dropped and changes nothing.
    strict: lines && shape === null,
  });
  return read(await run(widget));
}

/**
 * Ask one question, whose answer must fit `type` (any, when null): `askAnswer` without options;
 * else a choice over `label  —  description` rows, "Set null" when the type takes null, and an Other
 * row, answering the bare labels. Other asks for the text that takes its place. A list takes several
 * (a checkbox, with a row for none of them), as `multiSelect` does where there is no type to say. An
 * answer that doesn't fit prints why, and the question is asked again. When the input gives `lines`,
 * one answers: the option it names (`named`), or else itself; for several, as `picked` reads it. A
 * blank one answers nothing.
 */
async function askQuestion(
  asking: Asking,
  question: Omit<QuestionSpec, "header">,
  type: Type | null,
): Promise<unknown> {
  const { run, refuse, lines, check } = asking;
  const options = question.options;
  const label = visible(question.question);
  if (options.length === 0) return askAnswer(asking, label, type);
  const several = type === null || type.kind === ValueKind.ANY ? question.multiSelect : isListKind(type.kind);
  const labels = options.map((option) => option.label);
  const empty = type?.nullable ? rowName(SET_NULL, labels) : null;
  const none = rowName(NONE_OF_THESE, labels);
  const names = empty === null ? labels : [...labels, empty];
  const titles = options.map((option) =>
    visible(option.description ? `${option.label}  —  ${option.description}` : option.label),
  );
  if (empty !== null) titles.push(empty);
  if (lines) {
    const rows = several ? [...names, none] : names;
    const by = givenBy(rows);
    const ask = several
      ? `Options by their ${by}, or your own answers, separated by commas:`
      : `An option's ${by}, or your own answer:`;
    const texts = (line: string) => (several ? picked(line, rows) : [rows[named(line, rows)] ?? line]);
    const read = (line: string): unknown => {
      const answers = texts(line).flatMap((text) => (text === none && several ? [] : [text === empty ? null : text]));
      return readAnswer(type, several ? answers : answers[0]!, check);
    };
    const validate = (line: string) => {
      const answers = texts(line);
      if (answers.every((text) => BLANK_TEXT.test(text))) return "A blank line answers nothing";
      const alone = several && answers.length > 1 && answers.includes(none);
      return alone ? `${JSON.stringify(none)} goes with no other answer` : refusal(() => read(line));
    };
    const shown = several ? [...titles, none] : titles;
    return read(await run(textWidget({ label: listed(label, shown, rows, ask), validate, strict: true })));
  }
  const menu = { label, titles: [...titles, OTHER], names: [...names, "Other"] };
  // Past the labels come the row for null, if any, Other's, and a checkbox's row for none.
  const alone = menu.titles.length;
  const chosen = async (i: number): Promise<string | null> => {
    if (i < names.length) return labels[i] ?? null;
    return run(textWidget({ label: "Your answer", mark: "✎" }));
  };
  for (;;) {
    let answer: Given;
    if (several) {
      answer = [];
      const boxes = { label, titles: [...menu.titles, none], names: [...menu.names, none], alone };
      for (const i of await run(checkboxWidget(boxes))) if (i !== alone) answer.push(await chosen(i));
    } else answer = await chosen(await run(selectWidget({ ...menu, initial: null, indicator: true })));
    const refused = refusal(() => readAnswer(type, answer, check));
    if (refused === undefined) return readAnswer(type, answer, check);
    refuse(refused);
  }
}

/**
 * The type the answers of a form with `headers` make together: of a union, the members with a field
 * for each header and none more that is required. `null`, for any answer, when `type` is a union with
 * none, which no answer fits: the `ask` node says so.
 */
function formType(type: Type | null, headers: readonly string[]): Type | null {
  if (type?.members === undefined) return type;
  const members = type.members.filter(
    ({ fields, required }) =>
      headers.every((header) => fields!.has(header)) && [...(required ?? [])].every((name) => headers.includes(name)),
  );
  return members.length === 0 ? null : restrictUnion(type, members);
}

/** The type of the answer a form of `type` takes under `header`: `null` for any, also where a union's members differ. */
function answerType(type: Type | null, header: string): Type | null {
  if (type?.members === undefined) return isDictType(type) ? type.element : (type?.fields?.get(header) ?? null);
  const field = unionField(type, header);
  return field.kind === "read" ? field.type : null;
}

/** The records of the union `type` that take `answer` under `header`; `type` when it is no union, or none does. */
function narrowed(type: Type | null, header: string, answer: unknown, check: TypeCheck): Type | null {
  if (type?.members === undefined) return type;
  const members = type.members.filter(({ fields }) => refusal(() => check(fields!.get(header)!, answer)) === undefined);
  return members.length === 0 ? type : restrictUnion(type, members);
}

/**
 * Answer one ask request inside a turn: a question set (an `ask` node's `QuestionSpec`s)
 * opens with the panel and asks each question under its rule, answering a record keyed by header;
 * `options` are one choice; otherwise one answer to the question. The request's text is drawn
 * through `visible`; the answers keep its labels and headers as they are. The answer fits `type`,
 * a question set's each the field its header names in a record, or a dict's values; in a union, in the
 * records that the answers before it fit. A set whose answers fit no member of a union together is
 * asked again from its first question.
 */
async function promptRequest(asking: Asking, request: AskUserRequest, type: Type | null): Promise<unknown> {
  const { print, refuse, columns, check } = asking;
  const questions = (request.questions ?? []) as QuestionSpec[];
  if (questions.length > 0) {
    const title = visible(request.title || request.nodeId || "this step");
    writePanel(print, title, visible(request.question), questions.length);
    const form = formType(type, questions.map(({ header }) => header));
    for (;;) {
      const answers: [string, unknown][] = [];
      let fitting = form;
      for (const [i, question] of questions.entries()) {
        const { header } = question;
        writeRule(print, columns, i + 1, questions.length, visible(header));
        const field = answerType(fitting, header);
        const answer = await askQuestion(asking, question, field);
        // One read as text, as its records differ, says nothing of which record it is for.
        if (field !== null) fitting = narrowed(fitting, header, answer, check);
        answers.push([header, answer]);
      }
      // `fromEntries` defines each key as data, so a header `__proto__` stays an entry.
      const record = Object.fromEntries(answers);
      // Any other type was checked question by question.
      const refused = form?.members === undefined ? undefined : refusal(() => check(form, record));
      if (refused === undefined) return record;
      refuse(`These answers don't go together: ${refused}`);
    }
  }
  if (request.options && request.options.length > 0) {
    const options = request.options.map((label) => ({ label, description: "" }));
    return askQuestion(asking, { question: request.question, options, multiSelect: false }, type);
  }
  return askAnswer(asking, visible(request.question || `input for ${request.nodeId}`), type);
}

/**
 * `line`, styled, folded into rows at most `columns` cells wide where the terminal would wrap it
 * (`layout`), each row opening again the styles still open where it starts.
 */
function folded(line: string, columns: number): string[] {
  const sequence = new RegExp(`^${ANSI.source}`);
  const rows: string[] = [];
  let row = "";
  let used = 0;
  let open = "";
  for (let at = 0; at < line.length; ) {
    const found = sequence.exec(line.slice(at));
    if (found !== null) {
      row += found[0];
      open = found[0] === `${ESC}0m` ? "" : open + found[0];
      at += found[0].length;
      continue;
    }
    const char = String.fromCodePoint(line.codePointAt(at)!);
    if (used > 0 && used + charCells(char) > columns) {
      rows.push(open === "" ? row : `${row}${ESC}0m`);
      [row, used] = [open, 0];
    }
    row += char;
    used += charCells(char);
    at += char.length;
  }
  return [...rows, row];
}

/**
 * A question card that a whole-screen view draws inside itself (`showScreen` with `key`): `request`
 * asked as `askUser` asks it (`promptRequest`), for an answer of `type` that `check` takes, each key
 * the view passes going to the widget asking. Its rows are those the card printed (the panel, each
 * question's rule, the line each answered one collapsed to), then the widget asking, folded to
 * `columns()` as the terminal would wrap them.
 * `answer` settles with the answer, or `null` once Escape cancels it or a widget stops (Ctrl-Q,
 * Ctrl-D); `changed` is called, later, each time a widget opens and once the card settles. An Enter
 * counts by `now` (`withoutEarlyEnter`).
 */
export class QuestionCard {
  readonly answer: Promise<{ value: unknown } | null>;
  readonly #columns: () => number;
  readonly #rows: string[] = [];
  /** The widget asking, and how it ends: with its outcome, or cancelled (`null`). */
  #asking: { widget: Widget<unknown>; end: (outcome: { value: unknown } | null) => void } | null = null;

  constructor(
    request: AskUserRequest,
    { type, check }: { type: Type | null; check: TypeCheck },
    columns: () => number,
    changed: () => void,
    now: () => number,
  ) {
    this.#columns = columns;
    // Later, so a view never draws in the middle of a key it is taking.
    const tell = (): void => queueMicrotask(changed);
    const run: RunWidget = <T>(widget: Widget<T>) =>
      new Promise<T>((resolve, reject) => {
        this.#rows.push(...widget.preface.split("\r\n").slice(0, -1));
        const end = (outcome: { value: unknown } | null): void => {
          this.#asking = null;
          if (outcome === null) return reject(new TerminalStopped("interrupt"));
          const line = widget.done(outcome as Outcome<T>);
          if (line !== null) this.#rows.push(...line.split("\n"));
          resolve(outcome.value as T);
        };
        this.#asking = { widget: withoutEarlyEnter(widget, now, false) as Widget<unknown>, end };
        tell();
      });
    const print = (rows: readonly string[]): void => void this.#rows.push(...rows.flatMap((row) => row.split("\n")));
    const refuse = (why: string): void => print([style("31", why)]);
    this.answer = promptRequest({ run, print, refuse, columns, lines: false, check }, request, type).then(
      (value) => ({ value }),
      () => null,
    );
    void this.answer.then(tell);
  }

  /** The rows to draw, styled, one screen row each. */
  lines(): string[] {
    const lines = [...this.#rows, ...(this.#asking?.widget.lines() ?? []).flatMap((line) => line.split("\n"))];
    return lines.flatMap((line) => folded(line, this.#width()));
  }

  /** The cursor's row among `lines()` and the text before it there; null to hide it. */
  cursor(): { row: number; before: string } | null {
    const widget = this.#asking?.widget;
    const at = widget?.cursor() ?? null;
    if (widget === undefined || at === null) return null;
    const width = this.#width();
    const above = [...this.#rows, ...widget.lines().slice(0, at.row)].flatMap((line) => line.split("\n"));
    const before = folded(at.before, width);
    const row = above.reduce((sum, line) => sum + folded(line, width).length, 0) + before.length - 1;
    return { row, before: before.at(-1)! };
  }

  /** The width the rows fold to: the screen's, one cell at least. */
  #width(): number {
    return Math.max(1, this.#columns());
  }

  /** Take one key: Escape cancels the card, any other goes to the widget asking. */
  key(key: Key): void {
    const asking = this.#asking;
    if (asking === null) return;
    if (key.name === "escape" && !key.paste) return asking.end(null);
    const ended = asking.widget.key(key);
    if (ended !== undefined) asking.end("value" in ended ? ended : null);
  }
}
