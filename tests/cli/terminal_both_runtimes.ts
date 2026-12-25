/**
 * Terminal scenarios written once for both runtimes: `Terminal` driven through a fake TTY, with a
 * small screen replayer that turns the drawn output back into the rows a terminal would show. They
 * are plain async functions using `node:assert/strict`, so the same checks run as Bun tests
 * (`terminal.test.ts`) and on Node, where this module is the main one and prints one JSON line per
 * scenario.
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { getEventListeners } from "node:events";
import { PassThrough, Writable } from "node:stream";
import { fileURLToPath } from "node:url";

import { ANSI, cells, mostCells } from "../../src/cli/cells.ts";
import { liveRows } from "../../src/cli/live_rows.ts";
import {
  LineEditor,
  Picker as SearchPicker,
  Terminal,
  type TerminalOptions,
  TerminalStopped,
} from "../../src/cli/terminal.ts";
import { Parameter, ValueContract } from "../../src/nodes/contracts.ts";
import { parseQuestions } from "../../src/nodes/tool/questions.ts";
import { answering, ToolContext } from "../../src/tools/context.ts";
import type { AskUserRequest } from "../../src/tools/registry.ts";
import { builtinType } from "../../src/typesys/types.ts";
import { inboxType, Type, ValueKind } from "../../src/typesys/values.ts";

export const UP = "\x1b[A";
export const DOWN = "\x1b[B";
export const LEFT = "\x1b[D";
export const RIGHT = "\x1b[C";
export const HOME = "\x1b[H";
export const END = "\x1b[F";
export const DELETE = "\x1b[3~";
export const ENTER = "\r";
export const CTRL_A = "\x01";
export const CTRL_C = "\x03";
export const CTRL_D = "\x04";
export const CTRL_E = "\x05";
export const CTRL_L = "\x0c";
export const CTRL_N = "\x0e";
export const CTRL_P = "\x10";
export const CTRL_Q = "\x11";
export const CTRL_U = "\x15";
export const CTRL_X = "\x18";
export const BACKSPACE = "\x7f";
export const SPACE = " ";
export const ESCAPE = "\x1b";
export const PASTE_START = "\x1b[200~";
export const PASTE_END = "\x1b[201~";

/** A TTY-like input: a `PassThrough` that records every `setRawMode` call (none without `tty`). */
export class FakeInput extends PassThrough {
  isTTY: boolean;
  isRaw = false;
  readonly rawCalls: boolean[] = [];
  setRawMode?: (mode: boolean) => this;

  constructor({ tty = true }: { tty?: boolean } = {}) {
    super();
    this.isTTY = tty;
    if (tty) {
      this.setRawMode = (mode: boolean) => {
        this.rawCalls.push(mode);
        this.isRaw = mode;
        return this;
      };
    }
  }
}

/**
 * An output collecting what is written, `columns` wide and a TTY unless `tty` is false; with
 * `throwOn`, that write (1-based) throws once.
 */
export class FakeOutput extends Writable {
  text = "";
  columns: number;
  rows: number | undefined;
  isTTY: boolean;
  writes = 0;
  readonly throwOn: number | undefined;
  readonly failure = new Error("the output broke");

  constructor({ columns = 80, throwOn, tty = true }: { columns?: number; throwOn?: number; tty?: boolean } = {}) {
    super();
    this.columns = columns;
    this.isTTY = tty;
    this.throwOn = throwOn;
  }

  // Collected here rather than in `_write`, so the text is complete as soon as `write` returns.
  override write(chunk: unknown, encoding?: unknown, callback?: unknown): boolean {
    this.writes++;
    if (this.writes === this.throwOn) throw this.failure;
    this.text += String(chunk);
    if (typeof encoding === "function") encoding();
    else if (typeof callback === "function") callback();
    return true;
  }
}

/** What a terminal shows after `text`: its rows (trailing blanks dropped), the cursor and the modes set. */
export interface Screen {
  rows: string[];
  cursor: { row: number; col: number };
  /** Each private mode written, in order, such as `?25l` or `?2004h`; not synchronized output. */
  modes: string[];
  /** Each start (`?2026h`) and end (`?2026l`) of synchronized output, in order. */
  syncs: string[];
  /** The rows an erase of the whole screen (`ESC[2J`) moved off it, oldest first. */
  scrollback: string[];
}

/** Display width of one character: 2 for the CJK and fullwidth ranges the scenarios use. */
function charWidth(char: string): number {
  const code = char.codePointAt(0)!;
  if (/^[\p{Mn}\p{Me}\u200d\ufe00-\ufe0f]$/u.test(char)) return 0;
  return (code >= 0x3000 && code <= 0x9fff) || (code >= 0xff00 && code <= 0xff60) ? 2 : 1;
}

/**
 * Replay `text` on a `columns`-wide terminal. It knows text, `\r`, `\n` (down one row, as with
 * output newline translation off), `ESC[nA`, `ESC[J`, `ESC[2J`, `ESC[K`, `ESC[nG`, `ESC[r;cH` and
 * the alternate screen (`ESC[?1049h` and `l`, which gives back the main screen and its cursor);
 * colours are ignored. Writing past the last column wraps on the next character, as terminals do.
 * `ESC[2J` moves the rows to the scrollback and leaves the cursor, as VTE, tmux and kitty do; xterm
 * drops them. So the scrollback here is one terminal's; that the program never sends `ESC[3J` is
 * what keeps the scrollback everywhere. Given a `height`, a row past the screen's last scrolls the
 * top one into the scrollback (on the alternate screen, off it); without one the screen never
 * scrolls.
 */
export function screen(text: string, columns = 80, height?: number): Screen {
  let rows: string[][] = [[]];
  const scrollback: string[][] = [];
  const modes: string[] = [];
  const syncs: string[] = [];
  let row = 0;
  let col = 0;
  // The main screen while the alternate one is up.
  let main: { rows: string[][]; row: number; col: number } | null = null;
  const line = (): string[] => {
    while (rows.length <= row) rows.push([]);
    return rows[row]!;
  };
  // Down one row, scrolling the screen once past its last.
  const down = (): void => {
    row++;
    if (height === undefined || row < height) return;
    line();
    const top = rows.shift()!;
    if (main === null) scrollback.push(top);
    row = height - 1;
  };
  const pattern = /\x1b\[([?]?)([0-9;]*)([A-Za-z])|([\s\S])/gu;
  for (const match of text.matchAll(pattern)) {
    const [, priv, args, command, char] = match;
    if (char !== undefined) {
      if (char === "\r") col = 0;
      else if (char === "\n") down();
      else {
        const width = charWidth(char);
        if (width === 0) {
          // Drawn on the character before it.
          if (col > 0) line()[col - 1] += char;
          continue;
        }
        if (col + width > columns) {
          down();
          col = 0;
        }
        const cells = line();
        while (cells.length < col) cells.push(" ");
        cells.splice(col, width, char, ...(width === 2 ? [""] : []));
        col += width;
      }
      continue;
    }
    const n = args === "" ? 1 : Number(args);
    if (priv === "?") {
      (args === "2026" ? syncs : modes).push(`?${args}${command}`);
      if (args === "1049" && command === "h" && main === null) {
        main = { rows, row, col };
        rows = [[]];
        row = 0;
        col = 0;
      } else if (args === "1049" && command === "l" && main !== null) {
        ({ rows, row, col } = main);
        main = null;
      }
    } else if (command === "H") {
      const [down = 1, across = 1] = (args ?? "").split(";").map((part) => (part === "" ? 1 : Number(part)));
      row = down - 1;
      col = across - 1;
    }
    else if (command === "A") row = Math.max(0, row - n);
    else if (command === "G") col = Math.max(1, Math.min(n, columns)) - 1;
    else if (command === "K") line().length = Math.min(line().length, col);
    else if (command === "J" && n === 2) {
      scrollback.push(...rows);
      rows = [[]];
    } else if (command === "J") {
      line().length = Math.min(line().length, col);
      rows.length = row + 1;
    } else if (command !== "m") throw new Error(`the replayer doesn't know ESC[${args}${command}`);
  }
  const shown = rows.map((cells) => cells.join("").trimEnd());
  while (shown.length > 0 && shown[shown.length - 1] === "") shown.pop();
  const scrolled = scrollback.map((cells) => cells.join("").trimEnd());
  return { rows: shown, cursor: { row, col }, modes, syncs, scrollback: scrolled };
}

/** Let the streams deliver what was written: they do it in next-tick callbacks and microtasks. */
export function tick(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

/** A fresh fake terminal: its input, output and the `Terminal` over them. */
function setup(
  options: { tty?: boolean; columns?: number; throwOn?: number } & Partial<Pick<
    TerminalOptions,
    "onStop" | "onActive" | "now" | "noColor"
  >> = {},
): { input: FakeInput; output: FakeOutput; terminal: Terminal; view: () => Screen; exitHooks: number } {
  const input = new FakeInput({ tty: options.tty });
  const output = new FakeOutput({ columns: options.columns, throwOn: options.throwOn });
  // Each look at the clock finds a second gone, so no key comes too soon after a prompt opened.
  let clock = 0;
  const terminal = new Terminal({
    now: () => (clock += 1000),
    input,
    output,
    onStop: options.onStop,
    onActive: options.onActive,
    noColor: options.noColor,
    ...(options.now === undefined ? {} : { now: options.now }),
  });
  const exitHooks = process.listenerCount("exit");
  return { input, output, terminal, view: () => screen(output.text, output.columns), exitHooks };
}

/**
 * Raw mode was set once and restored, the exit hook is gone (`exitHooks` is the count before the
 * prompt), and, unless `modes` is false, the cursor and bracketed paste were the last modes written.
 */
function assertRestored(input: FakeInput, output: FakeOutput, exitHooks: number, modes = true): void {
  if (input.isTTY) assert.deepEqual(input.rawCalls, [true, false]);
  assert.equal(input.isRaw, false);
  assert.equal(process.listenerCount("exit"), exitHooks);
  if (modes) assert.deepEqual(screen(output.text).modes.slice(-2).sort(), ["?2004l", "?25h"]);
}

async function typingALineReturnsIt(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = terminal.askText("Name:");
  input.write("hello");
  await tick();
  assert.deepEqual(view().rows, ["? Name: hello"]);
  assert.deepEqual(view().cursor, { row: 0, col: 13 });
  input.write(ENTER);
  assert.equal(await answer, "hello");
  assert.deepEqual(view().rows, ["? Name: hello"]);
  assert.deepEqual(view().cursor, { row: 1, col: 0 });
  assertRestored(input, output, exitHooks);
}

async function anInitialValueCanBeEdited(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = terminal.askText("Name:", { initial: "world" });
  await tick();
  assert.deepEqual(view().rows, ["? Name: world"]);
  input.write(BACKSPACE + LEFT + LEFT + "X");
  await tick();
  assert.deepEqual(view().rows, ["? Name: woXrl"]);
  assert.deepEqual(view().cursor, { row: 0, col: 11 });
  input.write(CTRL_A + "<" + CTRL_E + ">");
  await tick();
  assert.deepEqual(view().rows, ["? Name: <woXrl>"]);
  input.write(HOME + DELETE + END + "!");
  await tick();
  assert.deepEqual(view().rows, ["? Name: woXrl>!"]);
  input.write(CTRL_A + RIGHT + RIGHT + CTRL_U);
  await tick();
  assert.deepEqual(view().rows, ["? Name: Xrl>!"]);
  assert.deepEqual(view().cursor, { row: 0, col: 8 });
  input.write(ENTER);
  assert.equal(await answer, "Xrl>!");
  assertRestored(input, output, exitHooks);
}

async function aBlankAnswerReturnsAnEmptyString(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askText("Name:");
  input.write(ENTER);
  assert.equal(await answer, "");
  assert.deepEqual(view().rows, ["? Name:"]);
}

async function aSecretIsMaskedAndNeverEchoed(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = terminal.askText("Key:", { secret: true });
  input.write("s3cret");
  await tick();
  assert.deepEqual(view().rows, ["? Key: ******"]);
  input.write(ENTER);
  assert.equal(await answer, "s3cret");
  assert.deepEqual(view().rows, ["? Key:"]);
  for (const piece of ["s3", "3c", "cr", "re", "et"]) assert.ok(!output.text.includes(piece), piece);
  assertRestored(input, output, exitHooks);
}

async function aKeyPastedIntoASecretPromptShowsOnlyStars(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 80 });
  const answer = terminal.askText("Key:", { secret: true });
  // Long enough that the input box would hold it as a token.
  const key = "sk-" + "q7".repeat(1_200);
  input.write(PASTE_START + key + PASTE_END);
  await tick();
  assert.ok(view().rows.join("").replace("? Key: ", "").split("").every((char) => char === "*"));
  assert.ok(!output.text.includes("Pasted text"));
  input.write(ENTER);
  assert.equal(await answer, key);
  assert.ok(!output.text.includes("q7q7"));
}

async function aRefusedAnswerIsAskedForAgainClearedAndNeverShownAsTheAnswer(): Promise<void> {
  const { input, terminal, view } = setup();
  const validate = (text: string) => (text.startsWith("sk-") ? "Not a key" : undefined);
  const answer = terminal.askText("Name:", { validate });
  input.write("sk-refused" + ENTER);
  await tick();
  assert.deepEqual(view().rows, ["? Name:", "Not a key"]);
  input.write("ok" + ENTER);
  assert.equal(await answer, "ok");
  assert.deepEqual(view().rows, ["? Name: ok"]);
}

async function aSecretPromptDropsTheKeysThatCameInOneBurstWithItsEnter(): Promise<void> {
  const { input, terminal } = setup();
  const validate = (text: string) => (text ? undefined : "Type the key");
  const answer = terminal.askText("Key:", { secret: true, validate });
  // A key pasted without bracketed paste: a line break before it, and one in it.
  input.write(ENTER + "sk-first" + ENTER + "half" + ENTER);
  assert.equal(await answer, "sk-first");
  const next = terminal.askText("Name:");
  input.write("ok" + ENTER);
  assert.equal(await next, "ok");
}

async function ctrlCReturnsNullAndCallsOnStopOnce(): Promise<void> {
  const stops: string[] = [];
  const rawWhenStopped: boolean[] = [];
  const { input, output, terminal, view, exitHooks } = setup({
    onStop: (reason) => {
      stops.push(reason);
      rawWhenStopped.push(input.isRaw);
    },
  });
  const answer = terminal.askText("Name:");
  input.write("abc" + CTRL_C);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["interrupt"]);
  assert.deepEqual(rawWhenStopped, [false]);
  assert.deepEqual(view().rows, ["? Name:"]);
  assertRestored(input, output, exitHooks);
  const drawn = output.text;
  assert.equal(await terminal.askText("Again:"), null);
  assert.equal(output.text, drawn);
  assert.deepEqual(stops, ["interrupt"]);
}

async function aCancellableTextPromptEndsOnEscOrCtrlCAndTheTerminalStaysOpen(): Promise<void> {
  const stops: string[] = [];
  const { input, terminal } = setup({ onStop: (reason) => stops.push(reason) });
  const escaped = terminal.askText("Key:", { secret: true, cancellable: true });
  input.write("abc" + ESCAPE);
  assert.equal(await escaped, null);
  const interrupted = terminal.askText("Key:", { secret: true, cancellable: true });
  input.write("abc" + CTRL_C);
  assert.equal(await interrupted, null);
  assert.deepEqual(stops, []);
  // The terminal is still open: the next prompt reads a line.
  const next = terminal.askText("Name:");
  input.write("ok" + ENTER);
  assert.equal(await next, "ok");
}

async function ctrlDOnAnEmptyLineIsTheEndOfInput(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.askText("Name:");
  input.write(CTRL_D);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["eof"]);
  assertRestored(input, output, exitHooks);
}

async function theEndOfInputReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.askText("Name:");
  input.end();
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["eof"]);
  assertRestored(input, output, exitHooks);
}

async function ctrlDOnANonEmptyLineIsIgnored(): Promise<void> {
  const stops: string[] = [];
  const { input, terminal } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.askText("Name:");
  input.write("ab" + CTRL_D + ENTER);
  assert.equal(await answer, "ab");
  assert.deepEqual(stops, []);
}

async function aThrowingWriteAtAnySiteRestoresTheTerminal(): Promise<void> {
  // A clean run counts the writes: the modes, the first frame, the redraw after "a", the
  // collapsed line and the restored modes. Enter comes in a chunk of its own, so "a" is redrawn.
  const clean = setup();
  const answered = clean.terminal.askText("Name:");
  clean.input.write("a");
  await tick();
  clean.input.write(ENTER);
  assert.equal(await answered, "a");
  const sites = clean.output.writes;
  assert.equal(sites, 5);
  for (let throwOn = 1; throwOn <= sites; throwOn++) {
    const { input, output, terminal, exitHooks } = setup({ throwOn });
    // Settled from the start: the failure can end the prompt before Enter comes.
    const answer = terminal.askText("Name:").then(
      (value) => ({ value }),
      (error: unknown) => ({ error }),
    );
    input.write("a");
    await tick();
    input.write(ENTER);
    // Up to the redraw the failure is the outcome; after it the answer is recorded and outranks it.
    const expected = throwOn <= 3 ? { error: output.failure } : { value: "a" };
    assert.deepEqual(await answer, expected, `write ${throwOn}`);
    assertRestored(input, output, exitHooks, throwOn !== sites);
  }
}

/** 5,000 `A`s, the keys of one chunk of input. */
const LONG_LINE = "A".repeat(5000);

async function aChunkOfKeysIsDrawnOnceAtAPlainPromptAndAFramedOne(): Promise<void> {
  for (const framed of [false, true]) {
    const { input, output, terminal, view } = setup({ columns: 120 });
    const answer = terminal.readLine("You:", { frame: framed, hint: "h" });
    await tick();
    const before = output.writes;
    input.write(LONG_LINE);
    await tick();
    // One frame for the whole chunk, not one per key.
    assert.equal(output.writes - before, 1, framed ? "framed" : "plain");
    assert.ok(view().rows.join("").includes("A".repeat(100)));
    input.write(ENTER);
    assert.deepEqual(await answer, { value: LONG_LINE });
  }
}

async function enterInTheSameChunkAnswersTheWholeLineAndDrawsNoFrameAfterIt(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 120 });
  const answer = terminal.readLine("You:", { frame: true, hint: "h" });
  await tick();
  const before = output.writes;
  input.write(LONG_LINE + ENTER);
  assert.deepEqual(await answer, { value: LONG_LINE });
  await tick();
  const after = output.writes;
  await tick();
  // Nothing but what ends the prompt: no frame of the typed line before it, none after.
  assert.equal(output.writes, after);
  assert.ok(after - before <= 2, `${after - before} writes`);
}

async function theExitHookRestoresTheTerminalEvenWhenWritingFails(): Promise<void> {
  // Write 1 sets the modes and write 2 draws the first frame, so the hook's write is the one that throws.
  const { input, output, terminal, exitHooks } = setup({ throwOn: 3 });
  const before = process.listeners("exit");
  const answer = terminal.askText("Name:");
  await tick();
  const added = process.listeners("exit").filter((listener) => !before.includes(listener));
  assert.equal(added.length, 1);
  assert.doesNotThrow(() => added[0]!(0));
  assert.deepEqual(input.rawCalls, [true, false]);
  assert.equal(output.writes, 3);
  input.write(ENTER);
  assert.equal(await answer, "");
  assert.equal(process.listenerCount("exit"), exitHooks);
}

async function wideCharactersAtAWrapBoundaryStartTheNextRow(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 10 });
  output.write("above\r\n");
  const answer = terminal.askText("Name:");
  input.write("a日日日日日b");
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: a", "日日日日日", "b"]);
  assert.deepEqual(view().cursor, { row: 3, col: 1 });
  input.write(BACKSPACE);
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: a", "日日日日日"]);
  assert.deepEqual(view().cursor, { row: 2, col: 9 });
  input.write(LEFT.repeat(5));
  await tick();
  assert.deepEqual(view().cursor, { row: 2, col: 0 });
  input.write(ENTER);
  assert.equal(await answer, "a日日日日日");
  assert.deepEqual(view().rows, ["above", "? Name: a", "日日日日日"]);
}

async function aNonTtyInputStillReadsALine(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup({ tty: false });
  const answer = terminal.askText("Name:");
  input.write("answer\n");
  assert.equal(await answer, "answer");
  assert.deepEqual(input.rawCalls, []);
  assertRestored(input, output, exitHooks);
}

async function readLineReturnsEachLineThenTheEndOfInput(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, view, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const first = terminal.readLine("You:");
  input.write("hi");
  await tick();
  assert.deepEqual(view().rows, ["> You: hi"]);
  input.write(ENTER);
  assert.deepEqual(await first, { value: "hi" });
  assertRestored(input, output, exitHooks);
  const second = terminal.readLine("You:");
  input.end();
  assert.deepEqual(await second, { eof: true });
  // The caller handles its own stops: `onStop` hears of none.
  assert.deepEqual(stops, []);
  assert.deepEqual(await terminal.readLine("You:"), { eof: true });
}

async function ctrlCAtReadLineKeepsTheTerminalOpen(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const first = terminal.readLine("You:");
  input.write("abc" + CTRL_C);
  assert.deepEqual(await first, { interrupt: true });
  assert.deepEqual(stops, []);
  assertRestored(input, output, exitHooks);
  const second = terminal.readLine("You:");
  input.write("ok" + ENTER);
  assert.deepEqual(await second, { value: "ok" });
  // A prompt other than `readLine` still closes the terminal on Ctrl-C.
  const name = terminal.askText("Name:");
  input.write(CTRL_C);
  assert.equal(await name, null);
  assert.deepEqual(stops, ["interrupt"]);
  assert.deepEqual(await terminal.readLine("You:"), { eof: true });
}

async function anAbortedReadLineKeepsLaterKeys(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup();
  assert.deepEqual(await terminal.readLine("You:", { signal: AbortSignal.abort(new Error("woke")) }), {
    aborted: true,
    draft: "",
  });
  assert.equal(output.text, "");
  const controller = new AbortController();
  const line = terminal.readLine("You:", { signal: controller.signal });
  await tick();
  controller.abort(new Error("woke"));
  assert.deepEqual(await line, { aborted: true, draft: "" });
  assertRestored(input, output, exitHooks);
  // Keys typed while no prompt is up wait for the next one.
  input.write("later" + ENTER);
  await tick();
  assert.deepEqual(await terminal.readLine("You:"), { value: "later" });
}

async function anAbortedReadLineReturnsItsDraftForTheNextPrompt(): Promise<void> {
  const { input, terminal, view } = setup();
  const controller = new AbortController();
  const line = terminal.readLine("You:", { signal: controller.signal });
  input.write("half");
  await tick();
  controller.abort(new Error("woke"));
  assert.deepEqual(await line, { aborted: true, draft: "half" });
  // The aborted prompt is erased, not collapsed into a line.
  assert.deepEqual(view().rows, []);
  const next = terminal.readLine("You:", { initial: "half" });
  await tick();
  assert.deepEqual(view().rows, ["> You: half"]);
  input.write(" done" + ENTER);
  assert.deepEqual(await next, { value: "half done" });
  // Aborted before it draws, the draft is the initial text.
  const early = terminal.readLine("You:", { initial: "kept", signal: AbortSignal.abort(new Error("woke")) });
  assert.deepEqual(await early, { aborted: true, draft: "kept" });
}

async function aYieldingReadLineGivesWayToAPromptQueuedBehindIt(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ tty: true, now: () => clock });
  const line = terminal.readLine("You:", { yields: true });
  input.write("half");
  await tick();
  const answer = terminal.approve(approval());
  // An Enter typed as the prompt gives way, meant for the line, answers nothing.
  input.write(ENTER);
  assert.deepEqual(await line, { yielded: true, draft: "half" });
  await tick();
  const card = ["? Write a.yaml (Use arrow keys)", "   Approve", "   Reject"];
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  // The next prompt waits behind the approval, which was queued first, and so does another card.
  const other = terminal.approve(approval());
  const next = terminal.readLine("You:", { initial: "half", yields: true });
  // Nor does the rest of the line, just after the card opens or once it has been up a while.
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  clock += 1000;
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  input.write("a" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  input.write(UP + UP + ENTER);
  assert.equal(await answer, "Approve");
  await tick();
  assert.deepEqual(view().rows.slice(-3), card);
  clock += 1000;
  // Moves to a row of the box's list, and the Enter to open it, only ever reject.
  input.write(DOWN + DOWN + ENTER);
  assert.equal(await other, "Reject");
  await tick();
  input.write(" done" + ENTER);
  assert.deepEqual(await next, { value: "half done" });
  // A line prompt behind it doesn't take it down, and neither does one without `yields`.
  const kept = terminal.readLine("You:", { yields: true });
  const behind = terminal.readLine("You:");
  await tick();
  input.write("one" + ENTER);
  assert.deepEqual(await kept, { value: "one" });
  const plain = terminal.readLine("You:");
  const asked = terminal.askText("Name:");
  input.write("two" + ENTER);
  assert.deepEqual(await behind, { value: "two" });
  input.write("three" + ENTER);
  assert.deepEqual(await plain, { value: "three" });
  input.write("ada" + ENTER);
  assert.equal(await asked, "ada");
  // A prompt queued behind it before it is up takes it down as it comes up; one ahead doesn't.
  const ahead = terminal.askText("Name:");
  await tick();
  const queued = terminal.readLine("You:", { initial: "kept", yields: true });
  const later = terminal.approve(approval());
  await tick();
  input.write("bo" + ENTER);
  assert.equal(await ahead, "bo");
  assert.deepEqual(await queued, { yielded: true, draft: "kept" });
  clock += 1000;
  input.write(UP + UP + UP + ENTER);
  assert.equal(await later, "Approve");
  // With nothing typed in the line that gives way, Enter alone takes the first choice.
  const empty = terminal.readLine("You:", { yields: true });
  await tick();
  const last = terminal.approve(approval());
  assert.deepEqual(await empty, { yielded: true, draft: "" });
  await tick();
  assert.deepEqual(view().rows.slice(-3), [`? Write a.yaml ${MENU_HELP}`, " » Approve", "   Reject"]);
  clock += 1000;
  input.write(ENTER);
  assert.equal(await last, "Approve");
}

async function aPromptOpeningWhileTheLiveBoxTakesKeysDropsThemForAWhile(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ tty: true, now: () => clock });
  const editor = new LineEditor({ columns: () => 60, hint: "" });
  const sent: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    () => {},
    (key) => {
      const action = editor.key(key);
      if (action !== null && "value" in action) sent.push(action.value);
      return true;
    },
    () => editor.inUse(),
  );
  input.write("steer");
  await tick();
  clock += 100;
  // The card opens as the user presses Enter, meant to send the line.
  const answer = terminal.approve(approval());
  await tick();
  const card = ["? Write a.yaml (Use arrow keys)", "   Approve", "   Reject"];
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  // However late it comes, with or without the rest of the line.
  for (const keys of [ENTER, "a" + ENTER, "j" + ENTER, PASTE_START + "approve" + PASTE_END + ENTER]) {
    clock += 1000;
    input.write(keys);
    await tick();
    assert.deepEqual(view().rows.slice(-4), [...card, REFUSED], JSON.stringify(keys));
  }
  // The rest of the line undoes a choice moved to, and says so before its Enter.
  for (const key of ["a", BACKSPACE, LEFT]) {
    input.write(UP + UP + key);
    await tick();
    assert.deepEqual(view().rows.slice(-4), [...card, REFUSED], JSON.stringify(key));
  }
  input.write(UP + UP + ENTER);
  assert.equal(await answer, "Approve");
  assert.deepEqual(sent, []);
  // What was typed before the card is still in the box.
  assert.equal(editor.text(), "steer");
  editor.set("");
  // Long after the last key in the box, while it is still up, a card drops keys at first too.
  clock += 1000;
  const later = terminal.approve(approval());
  await tick();
  input.write(ENTER);
  await tick();
  const untouched = [`? Write a.yaml ${MENU_HELP}`, " » Approve", "   Reject", TOO_SOON];
  assert.deepEqual(view().rows.slice(-4), untouched);
  // Ctrl-C still reaches it, as the reject.
  input.write(CTRL_C);
  assert.equal(await later, "Reject");
  // A paste that ends in the grace is dropped whole, like any key; after it, a paste counts.
  clock += 1000;
  const question = terminal.askText("Name:");
  await tick();
  input.write(PASTE_START + "meant\rfor the box" + PASTE_END);
  await tick();
  clock += 1000;
  input.write(PASTE_START + "ada" + PASTE_END + ENTER);
  assert.equal(await question, "ada");
  watch.abort();
  // With the box down, an Enter that comes too soon to have read the card is dropped as well.
  const after = terminal.approve(approval());
  await tick();
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), untouched);
  clock += 1000;
  input.write(ENTER);
  assert.equal(await after, "Approve");
}

async function anApprovalTakesAnEnterAloneOnlyWhileNobodyTyped(): Promise<void> {
  const choices = ["Approve", "Always approve this flow in this chat", "Reject"];
  const help = ` ${MENU_HELP}`;
  const card = (typed: string, marked: number, ...after: string[]): string[] => [
    `? Write a.yaml${typed}`,
    ...choices.map((choice, i) => (i === marked ? ` » ${choice}` : `   ${choice}`)),
    ...after,
  ];
  const { input, terminal, view } = setup();
  const rows = async (): Promise<string[]> => (await tick(), view().rows.slice(1));
  const answer = terminal.approve({ ...approval(), choices });
  assert.deepEqual(await rows(), card(help, 0));
  input.write("no, wait");
  assert.deepEqual(await rows(), card(" no, wait", -1));
  input.write(ENTER);
  assert.deepEqual(await rows(), card(" no, wait", -1, UNSELECTED));
  // The first choice doesn't come back with the letters gone.
  input.write(CTRL_U + ENTER);
  assert.deepEqual(await rows(), card(help, -1, UNSELECTED));
  // As in a question's menu, letters that begin several choices select none of them.
  input.write("a");
  assert.deepEqual(await rows(), card(" a", -1));
  input.write("pprove");
  assert.deepEqual(await rows(), card(" approve", 0));
  // Nor is what goes on from a choice that choice.
  input.write(" this");
  assert.deepEqual(await rows(), card(" approve this", -1));
  input.write(CTRL_U + "al");
  assert.deepEqual(await rows(), card(" al", 1));
  input.write(ENTER);
  assert.equal(await answer, choices[1]);

  for (const [keys, picked] of [
    ["r" + ENTER, "Reject"],
    ["APPROVE" + ENTER, "Approve"],
    [DOWN + ENTER, choices[1]],
    [UP + ENTER, "Reject"],
    [CTRL_N + ENTER, choices[1]],
    ["no" + DOWN + ENTER, "Approve"],
  ] as const) {
    const { input, terminal } = setup();
    const answer = terminal.approve({ ...approval(), choices });
    input.write(keys);
    assert.equal(await answer, picked, JSON.stringify(keys));
  }
  // A key that edits a line was meant for one, and a paste is text.
  const paste = PASTE_START + "no, wait" + PASTE_END;
  for (const keys of [SPACE, BACKSPACE, CTRL_U, LEFT, HOME, "\t", "j", "x" + BACKSPACE, paste, "approve" + paste]) {
    const { input, terminal, view } = setup();
    const answer = terminal.approve({ ...approval(), choices });
    input.write(keys + ENTER);
    await tick();
    assert.deepEqual(view().rows.at(-1), UNSELECTED, JSON.stringify(keys));
    assert.ok(!view().rows.some((row) => row.startsWith(" »")), JSON.stringify(keys));
    input.write(CTRL_C);
    assert.equal(await answer, "Reject");
  }
}

async function anApprovalOverAListRowWithTheKeysTakesNoEnterAlone(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ tty: true, now: () => clock });
  const editor = new LineEditor({ columns: () => 60, hint: "", list: rowList(["r1"]) });
  const card = ["? Write a.yaml (Use arrow keys)", "   Approve", "   Reject"];
  // Down moves into the list, and the Enter after it, meant to open the row, finds the card.
  const answered = async (): Promise<string | null> => {
    input.write(DOWN);
    await tick();
    const answer = terminal.approve(approval());
    await tick();
    clock += 1000;
    input.write(ENTER);
    await tick();
    assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
    // Nor does another Down and Enter approve: the first move goes to the last choice.
    input.write(DOWN + ENTER);
    return answer;
  };
  const line = terminal.readLine("You:", { frame: true, editor, yields: true });
  await tick();
  assert.equal(await answered(), "Reject");
  assert.deepEqual(await line, { yielded: true, draft: "" });
  // Back up, the line has the keys, and leaves none to the box.
  const next = terminal.readLine("You:", { frame: true, editor });
  await tick();
  input.write(UP + "hi" + ENTER);
  assert.deepEqual(await next, { value: "hi" });
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, () => {}, (key) => (editor.key(key), true), () => editor.inUse());
  assert.equal(await answered(), "Reject");
  // The box stays up as the watch ends, and its row keeps the keys.
  watch.abort();
  const ended = terminal.approve(approval());
  await tick();
  clock += 1000;
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [...card, REFUSED]);
  input.write(DOWN + ENTER);
  assert.equal(await ended, "Reject");
  // Once the box is free again, an Enter alone takes the first choice.
  const again = new AbortController();
  terminal.watchKeys(again.signal, () => {}, (key) => (editor.key(key), true), () => editor.inUse());
  input.write(UP);
  await tick();
  again.abort();
  const after = terminal.approve(approval());
  await tick();
  clock += 1000;
  input.write(ENTER);
  assert.equal(await after, "Approve");
}

async function aHeldEnterApprovesNothing(): Promise<void> {
  const every = (ms: number, from: number) => Array.from({ length: 20 }, (_, i) => from + i * ms);
  for (const times of [
    // Held since the card before: it comes again after 0.66 seconds, then 10 times a second.
    every(100, 660),
    // Held on a keyboard that repeats slowly.
    every(500, 500),
    // Pressed over and over: each time too soon starts the wait again.
    every(300, 300),
    [300, 800, 1500, 2200],
  ]) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const answer = terminal.approve(approval());
    let answered = false;
    void answer.then(() => (answered = true));
    await tick();
    for (clock of times) {
      input.write(ENTER);
      await tick();
      assert.equal(answered, false, `${times.slice(0, 4)} at ${clock}`);
    }
    assert.deepEqual(view().rows.slice(-3), [" » Approve", "   Reject", TOO_SOON]);
    clock += 750;
    input.write(ENTER);
    assert.equal(await answer, "Approve");
  }
}

async function keysForAWithdrawnPromptAnswerNoApproval(): Promise<void> {
  const prompts = {
    approval: (terminal: Terminal, signal: AbortSignal) => terminal.approve(approval({ signal })),
    question: (terminal: Terminal, signal: AbortSignal) => terminal.askUser(request({ question: "Q?" }), toolContext(signal)),
  };
  for (const [name, ask] of Object.entries(prompts)) {
    for (const [keys, first] of [["", "Approve"], [DOWN, null], ["y", null]] as const) {
      let clock = 0;
      const { input, terminal, view } = setup({ now: () => clock });
      const withdrawn = new AbortController();
      const asked = Promise.allSettled([ask(terminal, withdrawn.signal)]);
      await tick();
      clock += 1000;
      input.write(keys);
      await tick();
      withdrawn.abort(new Error("taken back"));
      await asked;
      const next = terminal.approve(approval());
      await tick();
      clock += 1000;
      // The Enter meant for the one that left.
      input.write(ENTER);
      await tick();
      const said = `${name} ${JSON.stringify(keys)}`;
      if (first === null) {
        assert.equal(view().rows.at(-1), REFUSED, said);
        input.write(UP + ENTER);
      }
      assert.equal(await next, first ?? "Reject", said);
      // The one after that is asked as usual.
      const after = terminal.approve(approval());
      await tick();
      clock += 1000;
      input.write(ENTER);
      assert.equal(await after, "Approve", said);
    }
  }
  // Nor once another prompt came and went without a key: it is still the last one that got any.
  const line = (terminal: Terminal) => terminal.readLine("You:", { yields: true });
  for (const [name, between, keys, first] of [
    ["approval", prompts.approval, "", null],
    ["question", prompts.question, "", null],
    ["line", line, "", null],
    ["line", line, "x" + BACKSPACE, "Approve"],
  ] as const) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const [taken, second] = [new AbortController(), new AbortController()];
    const asked = terminal.approve(approval({ signal: taken.signal }));
    await tick();
    clock += 1000;
    input.write(DOWN);
    await tick();
    taken.abort(new Error("taken back"));
    assert.equal(await asked, null);
    const came = Promise.allSettled([between(terminal, second.signal)]);
    await tick();
    input.write(keys);
    await tick();
    const next = terminal.approve(approval());
    second.abort(new Error("taken back"));
    await came;
    await tick();
    clock += 800;
    input.write(ENTER);
    await tick();
    const said = `${name} ${JSON.stringify(keys)}`;
    if (first === null) {
      assert.equal(view().rows.at(-1), REFUSED, said);
      input.write(UP + ENTER);
    }
    assert.equal(await next, first ?? "Reject", said);
  }
  // Keys that went to the box since were for the box.
  let clock = 0;
  const { input, terminal } = setup({ now: () => clock });
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, () => {}, () => true, () => false);
  const withdrawn = new AbortController();
  const asked = terminal.approve(approval({ signal: withdrawn.signal }));
  await tick();
  clock += 1000;
  input.write(DOWN);
  await tick();
  withdrawn.abort(new Error("taken back"));
  assert.equal(await asked, null);
  input.write("x");
  await tick();
  const next = terminal.approve(approval());
  await tick();
  clock += 1000;
  input.write(ENTER);
  assert.equal(await next, "Approve");
  watch.abort();
}

async function aPasteIntoAMenuThatTakesNoTextDoesNothing(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askChoice("Pick", ["a", "b"], { initial: "b" });
  input.write(PASTE_START + "j" + PASTE_END);
  await tick();
  assert.deepEqual(view().rows, ["? Pick (Use arrow keys)", "   a", " » b"]);
  input.write(ENTER);
  assert.equal(await answer, "b");
}

async function aKeyThatComesAsAnApprovalOpensIsTheBoxs(): Promise<void> {
  const pasted = PASTE_START + "a" + PASTE_END;
  for (const [early, at] of [["ok", 200], [SPACE, 200], [DOWN, 200], ["a", 200], [pasted, 200], [DOWN, 740], ["a", 740]] as const) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const answer = terminal.approve(approval());
    await tick();
    clock = at;
    input.write(early);
    await tick();
    const card = ["? Write a.yaml (Use arrow keys)", "   Approve", "   Reject"];
    assert.deepEqual(view().rows.slice(-3), card, JSON.stringify(early));
    // With nothing selected, its Enter can't answer, and says so at once.
    input.write(ENTER);
    await tick();
    assert.deepEqual(view().rows.slice(-4), [...card, REFUSED], JSON.stringify(early));
    clock = 750;
    input.write("a" + ENTER);
    await tick();
    assert.deepEqual(view().rows.slice(-4), [...card, REFUSED], JSON.stringify(early));
    input.write(UP + ENTER);
    assert.equal(await answer, "Reject");
  }
  // Nor over the live box, while it is still empty.
  for (const early of ["", "o"]) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const watch = new AbortController();
    terminal.watchKeys(watch.signal, () => {}, () => true, () => false);
    const answer = terminal.approve(approval());
    await tick();
    clock += 200;
    input.write(early);
    await tick();
    clock += 600;
    input.write(ENTER);
    await tick();
    if (early !== "") {
      assert.equal(view().rows.at(-1), REFUSED);
      input.write(UP + UP + ENTER);
    }
    assert.equal(await answer, "Approve");
    watch.abort();
  }
  // Keys typed before the card, with no prompt up to take them, are no answer either.
  let clock = 0;
  const { input, terminal, view } = setup({ now: () => clock });
  const first = terminal.askText("Name:");
  await tick();
  input.write("ada" + ENTER + "a" + ENTER);
  assert.equal(await first, "ada");
  const answer = terminal.approve(approval());
  await tick();
  clock += 1000;
  input.write(ENTER);
  await tick();
  assert.equal(view().rows.at(-1), REFUSED);
  input.write(CTRL_C);
  assert.equal(await answer, "Reject");
}

async function altEnterAndCtrlXEnterQueueTheLiveBoxsLineAndUpOnItsFirstRowRecalls(): Promise<void> {
  const { input, terminal } = setup({ tty: true });
  let queued: string[] = [];
  const editor = new LineEditor({ columns: () => 30, hint: "", queued: () => queued });
  const actions: unknown[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    (key) => actions.push(key),
    (key) => {
      const action = editor.key(key);
      if (action !== null) actions.push(action);
      // As the chat's box does: a line entered leaves it.
      if (action !== null && "value" in action) editor.set("");
      return true;
    },
  );
  // Alt+Enter arrives as Enter merged with an Escape; it queues rather than counting as an Escape.
  input.write(`one${ESCAPE}${ENTER}`);
  await tick();
  input.write(`two${CTRL_X}${ENTER}`);
  await tick();
  input.write(`three${ENTER}`);
  await tick();
  // Ctrl-X before another key leaves that key as it is.
  input.write(`${CTRL_X}a${ENTER}`);
  await tick();
  assert.deepEqual(actions, [
    { value: "one", queue: true },
    { value: "two", queue: true },
    { value: "three" },
    { value: "a" },
  ]);
  editor.set("");
  actions.length = 0;
  // Up recalls only while lines are queued, and only from the box's first row.
  input.write(UP);
  await tick();
  queued = ["one"];
  input.write("x".repeat(30) + UP);
  await tick();
  assert.deepEqual(actions, []);
  editor.set("y");
  input.write(UP);
  await tick();
  assert.deepEqual(actions, [{ recall: true }]);
  watch.abort();
}

async function anEscapeThenEnterAMomentLaterAreTwoKeysWhileAltEnterInOneChunkQueues(): Promise<void> {
  const { input, terminal } = setup({ tty: true });
  const editor = new LineEditor({ columns: () => 30, hint: "", queued: () => ["held"] });
  const actions: unknown[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    (key) => actions.push(key),
    (key) => {
      const action = editor.key(key);
      if (action !== null) actions.push(action);
      if (action !== null && "value" in action) editor.set("");
      return true;
    },
  );
  // Esc to stop the reply, then Enter 100 ms later, as a person types them: two keys.
  input.write(`one${ESCAPE}`);
  await new Promise((resolve) => setTimeout(resolve, 100));
  input.write(ENTER);
  await tick();
  // A terminal sends Alt+Enter as one chunk.
  input.write(`two${ESCAPE}${ENTER}`);
  await tick();
  // An arrow's escape sequence is still the arrow: Up on the first row recalls.
  input.write(UP);
  await tick();
  assert.deepEqual(actions, [{ escape: true }, { value: "one" }, { value: "two", queue: true }, { recall: true }]);
  watch.abort();
}

async function aFramedPromptDrawsTheQueuedLinesAboveItsBoxAndAltEnterEntersItsLine(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => 60, hint: HINT, queued: () => ["fix the tests", "a\nb"] });
  const line = terminal.readLine("You:", { frame: true, editor });
  await tick();
  assert.deepEqual(view().rows, [
    "  queued: fix the tests",
    "  queued: a⏎b",
    FRAME_TOP,
    framed(">"),
    FRAME_BOTTOM,
    `  ${HINT}`,
  ]);
  assert.deepEqual(view().cursor, { row: 3, col: 4 });
  // At a prompt nothing replies, so Alt+Enter enters the line as Enter does.
  input.write(`now${ESCAPE}${ENTER}`);
  assert.deepEqual(await line, { value: "now" });
}

async function aLinePromptAfterAWithdrawnCardTakesKeysAtOnce(): Promise<void> {
  const { input, terminal } = setup({ tty: true, now: () => 0 });
  const line = terminal.readLine("You:", { yields: true });
  await tick();
  const withdrawn = new AbortController();
  const card = terminal.approve({ ...approval(), signal: withdrawn.signal });
  assert.deepEqual(await line, { yielded: true, draft: "" });
  // The card is withdrawn before it opens; the line comes back and takes the first keys.
  withdrawn.abort();
  assert.equal(await card, null);
  const next = terminal.readLine("You:", { yields: true });
  await tick();
  input.write("hi" + ENTER);
  assert.deepEqual(await next, { value: "hi" });
}

async function approvePreselectsTheChoiceItNames(): Promise<void> {
  const { input, terminal, view } = setup();
  const choices = ["Go", "Save", "Cancel"];
  const answer = terminal.approve({ ...approval(), choices, preselect: "Save" });
  await tick();
  assert.deepEqual(view().rows.slice(-3), ["   Go", " » Save", "   Cancel"]);
  input.write(ENTER);
  assert.equal(await answer, "Save");
}

async function onActiveSaysWhetherATurnLeftRows(): Promise<void> {
  const calls: [boolean, boolean][] = [];
  const { input, terminal } = setup({ onActive: (on, printed) => calls.push([on, printed]) });
  const controller = new AbortController();
  const line = terminal.readLine("You:", { signal: controller.signal });
  input.write("half");
  await tick();
  controller.abort(new Error("woke"));
  await line;
  // Erased, it leaves nothing; entered, it leaves its collapsed line.
  const next = terminal.readLine("You:");
  input.write(ENTER);
  await next;
  assert.deepEqual(calls, [
    [true, false],
    [false, false],
    [true, false],
    [false, true],
  ]);
}

async function escapeAtReadLineReturnsTheDraft(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, view, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const line = terminal.readLine("You:", { escape: true, initial: "half" });
  input.write("x");
  await tick();
  // A lone Escape: readline sends it once its escape timeout passes with no key after it.
  input.write(ESCAPE);
  assert.deepEqual(await line, { escape: true, draft: "halfx" });
  // The prompt is erased, as an aborted one is, and the terminal is given back.
  assert.deepEqual(view().rows, []);
  assertRestored(input, output, exitHooks);
  assert.deepEqual(stops, []);
  // The terminal stays open for the next prompt.
  const next = terminal.readLine("You:", { escape: true, initial: "halfx" });
  input.write(ENTER);
  assert.deepEqual(await next, { value: "halfx" });
}

async function escapeAtReadLineWithoutTheOptionIsIgnored(): Promise<void> {
  const { input, terminal, view } = setup();
  const line = terminal.readLine("You:", { initial: "half" });
  input.write(ESCAPE);
  // Past readline's escape timeout, so the Escape reaches the prompt on its own.
  await new Promise((resolve) => setTimeout(resolve, 600));
  await tick();
  assert.deepEqual(view().rows, ["> You: half"]);
  input.write("a" + ENTER);
  assert.deepEqual(await line, { value: "halfa" });
}

async function watchKeysSendsEscapeAndCtrlCAndBuffersTheRest(): Promise<void> {
  const { input, terminal, exitHooks } = setup();
  const keys: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, (key) => keys.push(key));
  assert.deepEqual(input.rawCalls, [true]);
  assert.equal(input.isPaused(), false);
  input.write(ESCAPE);
  // Past readline's escape timeout, so the Escape arrives on its own.
  await new Promise((resolve) => setTimeout(resolve, 600));
  input.write(CTRL_C);
  input.write("ab");
  await tick();
  assert.deepEqual(keys, ["escape", "interrupt"]);
  watch.abort();
  assert.deepEqual(input.rawCalls, [true, false]);
  assert.equal(input.isPaused(), true);
  assert.equal(process.listenerCount("exit"), exitHooks);
  // The other keys wait for the next prompt.
  const line = terminal.readLine("You:");
  input.write(ENTER);
  assert.deepEqual(await line, { value: "ab" });
  assert.deepEqual(keys, ["escape", "interrupt"]);
}

async function watchKeysFirstTakesTheKeysTypedSinceTheLastPrompt(): Promise<void> {
  const { input, terminal } = setup();
  const keys: string[] = [];
  const line = terminal.readLine("You:");
  // Typed with the line, after its Enter: no prompt is up to take them.
  input.write("hi" + ENTER + CTRL_C + "ab" + ESCAPE);
  assert.deepEqual(await line, { value: "hi" });
  await pastEscape();
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, (key) => keys.push(key));
  assert.deepEqual(keys, ["interrupt", "escape"]);
  watch.abort();
  // The other keys still wait for the next prompt.
  const next = terminal.readLine("You:");
  input.write(ENTER);
  assert.deepEqual(await next, { value: "ab" });
  assert.deepEqual(keys, ["interrupt", "escape"]);
}

async function watchKeysWithAnEditorFirstGivesItTheKeysTypedSinceTheLastPrompt(): Promise<void> {
  const { input, terminal } = setup();
  const keys: string[] = [];
  const edited: string[] = [];
  const line = terminal.readLine("You:");
  input.write("hi" + ENTER + "ab" + ENTER + CTRL_C + ESCAPE);
  assert.deepEqual(await line, { value: "hi" });
  await pastEscape();
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    (key) => keys.push(key),
    (key) => {
      if (key.name === "escape") return false;
      edited.push(key.name ?? key.str ?? "?");
      return true;
    },
  );
  assert.deepEqual(edited, ["a", "b", "return"]);
  assert.deepEqual(keys, ["interrupt", "escape"]);
  watch.abort();
  // Nothing was kept for the next prompt.
  const next = terminal.readLine("You:");
  input.write("c" + ENTER);
  assert.deepEqual(await next, { value: "c" });
}

async function aPromptDuringWatchTakesTheKeysThenWatchingResumes(): Promise<void> {
  const { input, terminal } = setup();
  const keys: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, (key) => keys.push(key));
  const answer = terminal.askText("Sure?");
  input.write("yes" + ENTER);
  assert.equal(await answer, "yes");
  // The prompt gives the terminal back raw and flowing, to the watch.
  assert.equal(input.isRaw, true);
  assert.equal(input.isPaused(), false);
  input.write(ESCAPE);
  await new Promise((resolve) => setTimeout(resolve, 600));
  await tick();
  assert.deepEqual(keys, ["escape"]);
  watch.abort();
  assert.equal(input.isRaw, false);
  assert.equal(input.isPaused(), true);
  // A watch that ends while a prompt is up leaves the terminal cooked once the prompt ends.
  const again = new AbortController();
  terminal.watchKeys(again.signal, (key) => keys.push(key));
  const second = terminal.askText("Again?");
  await tick();
  again.abort();
  assert.equal(input.isRaw, true);
  input.write("no" + ENTER);
  assert.equal(await second, "no");
  assert.equal(input.isRaw, false);
  assert.equal(input.isPaused(), true);
  assert.deepEqual(keys, ["escape"]);
}

async function watchKeysOnAPlainOrNonTtyTerminalDoesNothing(): Promise<void> {
  const keys: string[] = [];
  for (const [tty, plain] of [
    [false, false],
    [true, true],
  ] as const) {
    const input = new FakeInput({ tty });
    const terminal = new Terminal({ input, output: new FakeOutput(), plain });
    const watch = new AbortController();
    terminal.watchKeys(watch.signal, (key) => keys.push(key));
    input.write(CTRL_C + ESCAPE);
    await new Promise((resolve) => setTimeout(resolve, 600));
    watch.abort();
    assert.deepEqual(input.rawCalls, []);
    assert.equal(input.listenerCount("keypress"), 0);
  }
  assert.deepEqual(keys, []);
}

async function aPlainTerminalWritesNoEscapesAndSetsNoRawMode(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const line = terminal.readLine("You:");
  input.write("hi" + ENTER);
  assert.deepEqual(await line, { value: "hi" });
  const choice = terminal.askChoice("Pick", ["a", "b"], { initial: "a" });
  // A TTY's line can be asked for again, so a wrong one, or an Enter alone, ends nothing.
  input.write("c" + ENTER + ENTER + "b" + ENTER);
  assert.equal(await choice, "b");
  assert.deepEqual(input.rawCalls, []);
  assert.ok(!/[\x1b\r]/.test(output.text), JSON.stringify(output.text));
  // Each prompt is written once, as it opens.
  const refused = "That line isn't a choice's text or number\n";
  assert.equal(output.text, `> You: \n? Pick\n  1. a\n  2. b\nA choice's text or number: \n${refused}${refused}`);
}

async function aPlainTtysLineAnswersAQuestionWithOptionsAndAnEnterAloneDoesnt(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  let clock = 0;
  const terminal = new Terminal({ input, output, plain: true, now: () => clock });
  const asked = request({ question: "Which?", options: ["red", "blue"] });
  let answer = terminal.askUser(asked, toolContext());
  // Pressed before the question shows: it says so once, however long Enter is held.
  input.write("\n\n\n");
  await tick();
  const list = "? Which?\n  1. red\n  2. blue\nAn option's text or number, or your own answer: \n";
  const soon = "That line came too soon to have read the question: enter it again\n";
  assert.equal(output.text, `${list}${soon}`);
  // The terminal can't take back a line entered too soon, so it is asked for again.
  input.write("red\t\n");
  await tick();
  const early = `${soon}${soon}`;
  assert.equal(output.text, `${list}${early}`);
  clock += 750;
  input.write("\n");
  await tick();
  assert.equal(output.text, `${list}${early}A blank line answers nothing\n`);
  // A line that used a menu's keys holds less than was typed.
  input.write(`${DOWN}\nblue\t\n`);
  await tick();
  const keys = "That line holds a key that isn't text\n";
  assert.equal(output.text, `${list}${early}A blank line answers nothing\n${keys}${keys}`);
  input.write("blue\n");
  assert.equal(await answer, "blue");
  answer = terminal.askUser(asked, toolContext());
  await tick();
  clock += 750;
  input.write("mauve\n");
  assert.equal(await answer, "mauve");
}

async function aPlainTtysLineAnswersAnInputsMenu(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const mode = literal(["slow", "fast"]);
  const decls = [
    decl("ok", BOOL, { required: true }),
    decl("mode", mode, { required: true }),
    decl("pace", mode),
    decl("last", mode, { hasDefault: true, default: "slow" }),
  ];
  const answer = terminal.promptInputs(decls, {});
  // The whole line answers: the rest of `yes`, and its newline, don't go to the next input.
  input.write("maybe\nyes\n" + "\nslow\n" + "\n" + "2\n");
  assert.deepEqual(await answer, { ok: true, mode: "slow", last: "fast" });
  const choice = "A choice's text or number";
  assert.equal(
    output.text,
    "? ok (bool) * (y/N) \nAnswer y or n\n" +
      `? mode (Literal(fast, slow)) *\n  1. fast\n  2. slow\n${choice}: \nThat line isn't a choice's text or number\n` +
      "? pace (Literal(fast, slow)) [optional]\n  1. ↩ Omit input\n  2. Set value: fast\n  3. Set value: slow\n" +
      `${choice}, or a blank line for "↩ Omit input": \n` +
      '? last (Literal(fast, slow)) [default: slow]\n  1. ↩ Use declared default\n  2. Set value: fast\n' +
      `  3. Set value: slow\n${choice}, or a blank line for "↩ Use declared default": \n`,
  );
}

async function aPlainTerminalSetsRawModeForASecretPrompt(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const key = terminal.askText("Key:", { secret: true });
  input.write("sk-typed" + ENTER);
  assert.equal(await key, "sk-typed");
  // The tty doesn't echo the key, and the plain output draws none of it.
  assert.deepEqual(input.rawCalls, [true, false]);
  assert.equal(output.text, "? Key: \n");
}

async function aPlainTerminalWritesARefusedLinesErrorAndReadsTheNextLineAfresh(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const answer = terminal.promptInputs([decl("items", LIST_STR, { required: true })], {});
  // The cooked tty already echoed each line, so only the prompt and the error are written.
  input.write("[\n");
  input.write('["b"]\n');
  assert.deepEqual(await answer, { items: ["b"] });
  assert.equal(
    output.text,
    "? items (list(str)) * Enter a JSON array \nInvalid JSON at line 1, column 2: Expecting value\n",
  );
}

async function aPlainTerminalRefusesALineBeforeTheNextOneInTheSameChunk(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const answer = terminal.promptInputs([decl("items", LIST_STR, { required: true })], {});
  // Each line is refused or taken before the next key of the chunk, so they never run together.
  input.write('[\n["b"]\n');
  assert.deepEqual(await answer, { items: ["b"] });
  assert.equal(
    output.text,
    "? items (list(str)) * Enter a JSON array \nInvalid JSON at line 1, column 2: Expecting value\n",
  );
}

async function aNonTtyReadLineReadsOneLinePerCall(): Promise<void> {
  const { input, terminal } = setup({ tty: false });
  input.write("a\nb\n");
  assert.deepEqual(await terminal.readLine("You:"), { value: "a" });
  assert.deepEqual(await terminal.readLine("You:"), { value: "b" });
  assert.deepEqual(input.rawCalls, []);
  input.end();
  assert.deepEqual(await terminal.readLine("You:"), { eof: true });
}

/** A plain terminal over a pipe holding `lines`, then its end; what it stopped for. */
function piped(lines: string): { output: FakeOutput; terminal: Terminal; stops: string[] } {
  const input = new FakeInput({ tty: false });
  const output = new FakeOutput({ tty: false });
  const stops: string[] = [];
  const terminal = new Terminal({ input, output, plain: true, onStop: (reason) => stops.push(reason) });
  input.end(lines);
  return { output, terminal, stops };
}

async function aPipedLineIsTheAnswerToAQuestionWithOptions(): Promise<void> {
  const days = ["Friday", "Saturday"];
  for (const [line, options, answer] of [
    ["Saturday", days, "Saturday"],
    ["2", days, "Saturday"],
    [" Saturday ", days, "Saturday"],
    // Not an option's text or number: the user's own words, as they wrote them.
    ["Sunday", days, "Sunday"],
    ["saturday", days, "saturday"],
    [" any day ", days, " any day "],
    ["0", days, "0"],
    ["3", days, "3"],
    ["j", days, "j"],
    // An option as it is goes before one with other spaces around it.
    ["a", ["a ", "a", "A"], "a"],
    ["a ", ["a", "a "], "a "],
    [" a", ["b", "a "], "a "],
    ["yes", [" yes", "yes "], "yes"],
  ] as const) {
    const { output, terminal, stops } = piped(`${line}\nnext\n`);
    const asked = request({ question: "Which day?", options: [...options] });
    assert.equal(await terminal.askUser(asked, toolContext()), answer, JSON.stringify(line));
    const rows = options.map((option, i) => `  ${i + 1}. ${option}\n`).join("");
    assert.equal(output.text, `? Which day?\n${rows}An option's text or number, or your own answer: \n`);
    // The next question gets the next line.
    assert.equal(await terminal.askUser(request({ question: "And?" }), toolContext()), "next");
    assert.deepEqual(stops, []);
  }
}

async function aNumberIsOnlyTextOnceAnOptionStartsWithOne(): Promise<void> {
  for (const [line, options, answer] of [
    ["3", ["2", "4", "6"], "3"],
    ["4", ["2", "4", "6"], "4"],
    ["1", ["few", "10"], "1"],
    ["2", ["1.5", "2.5"], "2"],
    ["1", ["2 nights", "1 night"], "1"],
    ["1", ["$2", "$1"], "1"],
    ["2", ["a few", "3 to 5"], "2"],
    ["2", ["one", "Room 5"], "Room 5"],
  ] as const) {
    const { output, terminal } = piped(`${line}\n`);
    const asked = request({ question: "How many?", options: [...options] });
    assert.equal(await terminal.askUser(asked, toolContext()), answer, line);
    const numbers = options[0] === "one";
    const rows = options.map((option, i) => `  ${numbers ? `${i + 1}. ` : ""}${option}\n`).join("");
    const ask = `An option's ${numbers ? "text or number" : "text"}, or your own answer`;
    assert.equal(output.text, `? How many?\n${rows}${ask}: \n`);
  }
  const { output, terminal } = piped("3\n");
  assert.equal(await terminal.askChoice("Stars", ["2", "4", "6"]), null);
  assert.equal(output.text, "? Stars\n  2\n  4\n  6\nA choice's text: \nThat line isn't a choice's text\n");
}

async function aBlankPipedLineIsNoAnswerToAQuestionWithOptions(): Promise<void> {
  for (const line of ["", "  "]) {
    const { output, terminal, stops } = piped(`${line}\nFriday\n`);
    const asked = request({ question: "Which day?", options: ["Friday"] });
    assertStopped(await thrown(terminal.askUser(asked, toolContext())), "eof");
    assert.ok(output.text.endsWith("A blank line answers nothing\n"), output.text);
    assert.deepEqual(stops, ["eof"]);
  }
}

async function aPipedLineThatUsedAMenusKeysIsRefused(): Promise<void> {
  const questions = (multi: boolean) =>
    parseQuestions([{ question: "Which?", header: "x", options: [{ label: "a" }, { label: "b" }], multi_select: multi }]);
  const ask = (multi: boolean) => (terminal: Terminal) => terminal.askUser(request({ questions: questions(multi) }), toolContext());
  const mode = decl("mode", literal(["slow", "fast"]));
  const cases: [string, (terminal: Terminal) => Promise<unknown>][] = [
    ...[DOWN, `${DOWN}b`, `b${UP}`, `b\t`, `${ESCAPE}b`, `b${CTRL_N}`, `b${CTRL_D}`].flatMap(
      (line) => [[line, ask(false)], [line, ask(true)]] as [string, (terminal: Terminal) => Promise<unknown>][],
    ),
    [SPACE, ask(true)],
    [`${SPACE}${DOWN}${SPACE}`, ask(true)],
    [DOWN, (terminal) => terminal.promptInputs([mode], {})],
    [SPACE, (terminal) => terminal.promptInputs([mode], {})],
    [DOWN, (terminal) => terminal.askChoice("Pick", ["a", "b"])],
    [DOWN, (terminal) => terminal.promptInputs([decl("ok", BOOL, { required: true })], {})],
    [SPACE, (terminal) => terminal.promptInputs([decl("ok", BOOL, { required: true })], {})],
  ];
  for (const [line, asked] of cases) {
    const { output, terminal, stops } = piped(`${line}\na\n`);
    const answer = await asked(terminal).then(
      (value) => value,
      (error: unknown) => (assertStopped(error, "eof"), null),
    );
    assert.equal(answer, null, JSON.stringify(line));
    const why = /\S/.test(line) ? "That line holds a key that isn't text\n" : "";
    assert.ok(output.text.endsWith(why), JSON.stringify([line, output.text]));
    assert.deepEqual(stops, ["eof"]);
  }
}

async function aPipedLineAnswersAMultiSelectWithItsPartsBetweenCommas(): Promise<void> {
  const options = ["API", "UI", "Docs, all"].map((label) => ({ label }));
  for (const [line, answer] of [
    ["UI", ["UI"]],
    ["UI, 1", ["UI", "API"]],
    ["API,3", ["API", "Docs, all"]],
    ["Docs, all", ["Docs, all"]],
    ["UI, Docs, all,API", ["UI", "Docs, all", "API"]],
    ["Docs, some", ["Docs", "some"]],
    // `a` and `i` are keys of the menu.
    ["a maintainers' guide, UI", ["a maintainers' guide", "UI"]],
    ["1, API, , 1", ["API"]],
    ["None of these", []],
    ["4", []],
    ["none", ["none"]],
  ] as const) {
    const { output, terminal } = piped(`${line}\n`);
    const questions = parseQuestions([{ question: "Which parts?", header: "parts", multi_select: true, options }]);
    assert.deepEqual(await terminal.askUser(request({ questions }), toolContext()), { parts: answer }, line);
    const asked =
      "? Which parts?\n  1. API\n  2. UI\n  3. Docs, all\n  4. None of these\n" +
      "Options by their text or number, or your own answers, separated by commas: \n";
    assert.ok(output.text.endsWith(asked), output.text);
  }
  // An option of that name is an option, and the row has another.
  for (const [line, answer] of [["none of these", ["none of these"]], ["2", []], ["None of these (leave empty)", []]] as const) {
    const { terminal } = piped(`${line}\n`);
    const named = [{ question: "Which?", header: "x", multi_select: true, options: [{ label: "none of these" }] }];
    assert.deepEqual(await terminal.askUser(request({ questions: parseQuestions(named) }), toolContext()), { x: answer });
  }
  for (const [line, why] of [
    ["", "A blank line answers nothing"],
    ["  ", "A blank line answers nothing"],
    [" , ,", "A blank line answers nothing"],
    ["UI, None of these", '"None of these" goes with no other answer'],
  ] as const) {
    const { output, terminal, stops } = piped(`${line}\nUI\n`);
    const questions = parseQuestions([{ question: "Which parts?", header: "parts", multi_select: true, options }]);
    assertStopped(await thrown(terminal.askUser(request({ questions }), toolContext())), "eof");
    assert.ok(output.text.endsWith(`${why}\n`), output.text);
    assert.deepEqual(stops, ["eof"]);
  }
}

async function eachQuestionOfAPipedSetReadsOneLine(): Promise<void> {
  const { output, terminal } = piped("my own\n2\nthanks\n");
  const options = [{ label: "Friday", description: "cheap" }, { label: "Saturday" }];
  const questions = parseQuestions([
    { question: "Which day?", header: "day", options },
    { question: "Back on?", header: "back", options },
    { question: "Notes?", header: "notes" },
  ]);
  const answer = await terminal.askUser(request({ questions }), toolContext());
  assert.deepEqual(answer, { day: "my own", back: "Saturday", notes: "thanks" });
  assert.ok(output.text.includes("\n  1. Friday  —  cheap\n  2. Saturday\n"), output.text);
}

async function theEndOfAPipeLeavesAQuestionWithOptionsUnanswered(): Promise<void> {
  const { terminal, stops } = piped("");
  const asked = request({ question: "Q?", options: ["a", "b"] });
  assertStopped(await thrown(terminal.askUser(asked, toolContext())), "eof");
  assert.deepEqual(stops, ["eof"]);
}

async function aPipedLineNamesAChoiceOrEndsTheTerminalWithAnError(): Promise<void> {
  const asked = "? Pick\n  1. a\n  2. b\nA choice's text or number: \n";
  for (const [line, answer] of [["b", "b"], ["2", "b"], ["a", "a"]] as const) {
    const { output, terminal, stops } = piped(`${line}\n`);
    assert.equal(await terminal.askChoice("Pick", ["a", "b"]), answer);
    assert.equal(output.text, asked);
    assert.deepEqual(stops, []);
  }
  // An empty line doesn't take the choice a menu preselects.
  for (const line of ["zz", "", "3"]) {
    for (const cancellable of [false, true]) {
      const { output, terminal } = piped(`${line}\nb\n`);
      assert.equal(await terminal.askChoice("Pick", ["a", "b"], { initial: "b", cancellable }), null);
      assert.equal(output.text, `${asked}That line isn't a choice's text or number\n`);
      // The line after it was for the next prompt, so no prompt reads it as this one's.
      assert.equal(await terminal.askText("Next:"), null);
      assert.equal(output.text, `${asked}That line isn't a choice's text or number\n`);
    }
  }
}

async function aPipedLineNamesAPickersChoice(): Promise<void> {
  const asked = "? Pick\n  1. Fix the parser · 2h ago · 4 messages\n  2. Write the docs · 3d ago · 2 messages\n";
  for (const [line, index] of [["2", 1], ["Write the docs", 1], ["1", 0], ["zz", null]] as const) {
    const { output, terminal } = piped(`${line}\n`);
    assert.equal(await terminal.askPick("Pick", CHATS.slice(0, 2), { initial: 1 }), index);
    assert.ok(output.text.startsWith(asked), output.text);
  }
}

async function aThrowingOnStopStillRestoresTheTerminal(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup({
    onStop: () => {
      throw new Error("the handler broke");
    },
  });
  const answer = terminal.askText("Name:");
  input.write(CTRL_C);
  assert.equal(await answer, null);
  assertRestored(input, output, exitHooks);
}

async function aBracketedPasteKeepsItsNewlines(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askText("Name:");
  input.write(PASTE_START + "x\ny" + PASTE_END);
  await tick();
  assert.deepEqual(view().rows, ["? Name: x⏎y"]);
  input.write(ENTER);
  assert.equal(await answer, "x\ny");
}

/** Over a million characters: more than a call can take as separate arguments. */
const HUGE_PASTE = "z".repeat(1_200_000);

async function aPasteOfOverAMillionCharactersAnswersAQuestionWhole(): Promise<void> {
  const { input, terminal } = setup();
  const answer = terminal.askUser(request({ question: "Q?" }), toolContext());
  input.write(PASTE_START + HUGE_PASTE + PASTE_END);
  input.write(ENTER);
  assert.equal(await answer, HUGE_PASTE);
}

async function aPasteOfOverAMillionCharactersGoesIntoAnUnframedReadLineWhole(): Promise<void> {
  const { input, terminal } = setup();
  const line = terminal.readLine("You:");
  input.write(PASTE_START + HUGE_PASTE + PASTE_END);
  input.write(ENTER);
  assert.deepEqual(await line, { value: HUGE_PASTE });
}

async function aLongPipedAnswerOnAPlainTerminalComesBackQuickly(): Promise<void> {
  const input = new FakeInput({ tty: false });
  const output = new FakeOutput({ tty: false });
  const terminal = new Terminal({ input, output, plain: true });
  const answer = terminal.askUser(request({ question: "Q?" }), toolContext());
  // Each piped character is its own key, so typing at the end must stay cheap per key.
  const typed = "z".repeat(200_000);
  input.write(typed + "\n");
  assert.equal(await answer, typed);
}

const HINT = "/exit to leave · ctrl-c interrupts · esc withdraws";
const FRAME_TOP = `╭${"─".repeat(58)}╮`;
const FRAME_BOTTOM = `╰${"─".repeat(58)}╯`;

/** A framed prompt's row holding `text`, of one-cell characters, 60 columns wide. */
const framed = (text: string) => `│ ${text.padEnd(56)} │`;

async function aFramedReadLineDrawsABoxAndAHintThenCollapsesToTheLine(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup({ columns: 60 });
  output.write("above\r\n");
  const line = terminal.readLine("You:", { frame: true, hint: HINT });
  await tick();
  assert.deepEqual(view().rows, ["above", FRAME_TOP, framed(">"), FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(view().cursor, { row: 2, col: 4 });
  input.write("run hello");
  await tick();
  assert.deepEqual(view().rows, ["above", FRAME_TOP, framed("> run hello"), FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(view().cursor, { row: 2, col: 13 });
  input.write(ENTER);
  assert.deepEqual(await line, { value: "run hello" });
  assert.deepEqual(view().rows, ["above", "> run hello"]);
  assertRestored(input, output, exitHooks);
}

async function aFramedReadLineWithAnEditorKeepsItsBoxEmptiedUnderTheLine(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => 60, hint: HINT });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("hello" + ENTER);
  assert.deepEqual(await line, { value: "hello" });
  // The box stays, emptied, for what draws next to repaint over; the editor holds what was entered.
  assert.deepEqual(view().rows, ["> hello", FRAME_TOP, framed(">"), FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(editor.entered(), ["hello"]);
  assert.equal(editor.text(), "");
  // The line entered is on the user's gray band, across the width.
  const band = `\x1b[48;5;237;38;5;252m\x1b[1m>\x1b[22m hello${" ".repeat(53)}\x1b[0m`;
  assert.ok(output.text.includes(band));
}

async function aFramedReadLineEntersItsLineAtTheWidthOfTheTerminalThen(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => output.columns, hint: HINT });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("hello");
  await tick();
  output.columns = 40;
  input.write(ENTER);
  assert.deepEqual(await line, { value: "hello" });
  assert.ok(output.text.includes(`hello${" ".repeat(33)}\x1b[0m`));
}

async function aFramedReadLineWithNoColorEntersAPlainLine(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60, noColor: true });
  const editor = new LineEditor({ columns: () => 60, hint: HINT });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("hello" + ENTER);
  assert.deepEqual(await line, { value: "hello" });
  assert.equal(view().rows[0], "> hello");
  assert.ok(!output.text.includes("48;5;237"));
}

async function aQuestionsRuleIsAsWideAsTheTerminalWhenItIsDrawn(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 60 });
  const questions = parseQuestions([
    { question: "Why?", header: "Why" },
    { question: "Notes?", header: "Notes" },
  ]);
  const answer = terminal.askUser(request({ question: "Q", questions }), toolContext());
  await tick();
  output.columns = 40;
  input.write("x" + ENTER);
  await tick();
  input.write("y" + ENTER);
  await answer;
  const rule = /Question 2 of 2[^─]*?(─+)/.exec(output.text)!;
  // `Question 2 of 2 · Notes`, a space, and the rule across the rest of the 40 columns.
  assert.equal(rule[1]!.length, 40 - 23 - 1);
}

async function aFramedReadLineFoldsALongLineInsideTheBox(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const line = terminal.readLine("You:", { frame: true, hint: HINT });
  // 54 cells fit a row: the 55th character starts the next, and a wide one that doesn't fit too.
  input.write(`${"a".repeat(53)}日本`);
  await tick();
  const wide = `│   日本${" ".repeat(50)} │`;
  assert.deepEqual(view().rows, [FRAME_TOP, framed(`> ${"a".repeat(53)}`), wide, FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(view().cursor, { row: 2, col: 8 });
  input.write(BACKSPACE.repeat(2) + "b");
  await tick();
  // A full row leaves the cursor a row of its own.
  assert.deepEqual(view().rows, [FRAME_TOP, framed(`> ${"a".repeat(53)}b`), framed(""), FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(view().cursor, { row: 2, col: 4 });
  input.write(ENTER);
  assert.deepEqual(await line, { value: `${"a".repeat(53)}b` });
}

async function aBracketedPasteKeepsItsNewlinesFramed(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write(PASTE_START + "x\ny" + PASTE_END);
  await tick();
  assert.deepEqual(view().rows, [FRAME_TOP, framed("> x⏎y"), FRAME_BOTTOM, `  ${HINT}`]);
  input.write(ENTER);
  assert.deepEqual(await answer, { value: "x\ny" });
}

/** A paste of `count` lines, `line 1` to `line <count>`, each ended as a terminal sends it. */
const pastedLines = (count: number) =>
  Array.from({ length: count }, (_, i) => `line ${i + 1}\r`).join("");

/** What `pastedLines(count)` reaches the editor as: its lines, each ended by a newline. */
const pastedText = (count: number) =>
  Array.from({ length: count }, (_, i) => `line ${i + 1}\n`).join("");

async function aLongPasteInAFramedReadLineIsOneTokenExpandedOnEnter(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write("look " + PASTE_START + pastedLines(40) + PASTE_END);
  await tick();
  const box = framed("> look [Pasted text #1 +40 lines]");
  assert.deepEqual(view().rows, [FRAME_TOP, box, FRAME_BOTTOM, `  ${HINT}`]);
  assert.deepEqual(view().cursor, { row: 1, col: 35 });
  input.write(" please" + ENTER);
  assert.deepEqual(await answer, { value: `look ${pastedText(40)} please` });
  assert.deepEqual(view().rows, ["> look [Pasted text #1 +40 lines] please"]);
}

async function aPastedTokenIsAtomicForTheCaretAndTheDeletingKeys(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write("a" + PASTE_START + pastedLines(5) + PASTE_END + "b");
  await tick();
  assert.deepEqual(view().rows[1], framed("> a[Pasted text #1 +5 lines]b"));
  // Left steps over the token in one press, and text goes in on either side of it.
  input.write(LEFT + LEFT + "<" + RIGHT + ">");
  await tick();
  assert.deepEqual(view().rows[1], framed("> a<[Pasted text #1 +5 lines]>b"));
  assert.deepEqual(view().cursor, { row: 1, col: 32 });
  // Backspace after it and Delete before it take it whole.
  input.write(LEFT + BACKSPACE);
  await tick();
  assert.deepEqual(view().rows[1], framed("> a<>b"));
  input.write(PASTE_START + pastedLines(5) + PASTE_END + LEFT + DELETE);
  await tick();
  assert.deepEqual(view().rows[1], framed("> a<>b"));
  // Ctrl-U takes the tokens before the cursor whole too.
  input.write(PASTE_START + pastedLines(5) + PASTE_END + CTRL_U);
  await tick();
  assert.deepEqual(view().rows[1], framed("> >b"));
  input.write(ENTER);
  assert.deepEqual(await answer, { value: ">b" });
}

async function aShortPasteStaysTextAndALongLineIsAToken(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  // Three lines go in as text.
  input.write(PASTE_START + "x\ry\rz" + PASTE_END + " ");
  await tick();
  assert.deepEqual(view().rows[1], framed("> x⏎y⏎z"));
  // One line longer than the threshold is a token.
  input.write(PASTE_START + "w".repeat(801) + PASTE_END);
  await tick();
  assert.deepEqual(view().rows[1], framed("> x⏎y⏎z [Pasted text #1 +1 line]"));
  input.write(ENTER);
  assert.deepEqual(await answer, { value: `x\ny\nz ${"w".repeat(801)}` });
}

async function twoPastesAreNumberedAndTypedTokenTextStaysText(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write(PASTE_START + pastedLines(4) + PASTE_END + " ");
  input.write(PASTE_START + pastedLines(6) + PASTE_END);
  await tick();
  assert.deepEqual(view().rows[1], framed("> [Pasted text #1 +4 lines] [Pasted text #2 +6 lines]"));
  input.write(CTRL_U + "[Pasted text #1 +4 lines]");
  await tick();
  assert.deepEqual(view().rows[1], framed("> [Pasted text #1 +4 lines]"));
  input.write(ENTER);
  assert.deepEqual(await answer, { value: "[Pasted text #1 +4 lines]" });
}

async function aTokenWiderThanTheBoxIsCut(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 20 });
  const answer = terminal.readLine("You:", { frame: true, hint: "" });
  input.write("ab" + PASTE_START + pastedLines(40) + PASTE_END);
  await tick();
  // 14 cells to a row: the token takes a row of its own, cut to fit, and the cursor the next.
  assert.deepEqual(view().rows.slice(1, 4), [
    `│ > ${"ab".padEnd(14)} │`,
    `│   ${"[Pasted text …".padEnd(14)} │`,
    `│   ${"".padEnd(14)} │`,
  ]);
  assert.deepEqual(view().cursor, { row: 3, col: 4 });
  input.write(ENTER);
  assert.deepEqual(await answer, { value: `ab${pastedText(40)}` });
}

/** Wait longer than a paste may pause before Escape or Ctrl-C can end it. */
const pastPastePause = () => new Promise((resolve) => setTimeout(resolve, 800));

async function aPasteSplitByAPauseGoesInWhole(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  let answered = false;
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  void answer.then(() => (answered = true));
  input.write(PASTE_START + "a\rb");
  await pastPastePause();
  // The rest of the paste: its newlines are still newlines, not Enter.
  input.write("\rc" + PASTE_END);
  await tick();
  assert.equal(answered, false);
  assert.deepEqual(view().rows[1], framed("> a⏎b⏎c"));
  input.write(ENTER);
  assert.deepEqual(await answer, { value: "a\nb\nc" });
}

async function escapeAfterAPauseEndsAPasteThatNeverEnds(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  // The terminal dropped the paste's end.
  input.write(PASTE_START + "a\rb");
  await pastPastePause();
  input.write(ESCAPE);
  await pastEscape();
  assert.deepEqual(view().rows[1], framed("> a⏎b"));
  input.write("c" + ENTER);
  assert.deepEqual(await answer, { value: "a\nbc" });
}

async function ctrlCAfterAPauseDropsAPasteThatNeverEnds(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write("x" + PASTE_START + "a\rb");
  await pastPastePause();
  // Ctrl-C drops the paste, and only that: the prompt stays.
  input.write(CTRL_C);
  await tick();
  assert.deepEqual(view().rows[1], framed("> x"));
  input.write("y" + ENTER);
  assert.deepEqual(await answer, { value: "xy" });
}

async function aPasteKeepsItsTabsShownAsSpaces(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const answer = terminal.readLine("You:", { frame: true, hint: HINT });
  input.write(PASTE_START + "a\tb" + PASTE_END);
  await tick();
  assert.deepEqual(view().rows[1], framed("> a    b"));
  assert.deepEqual(view().cursor, { row: 1, col: 10 });
  input.write(PASTE_START + "\tx\ry\rz\rw" + PASTE_END + ENTER);
  assert.deepEqual(await answer, { value: "a\tb\tx\ny\nz\nw" });
}

async function escapeErasesAFramedReadLine(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  output.write("above\r\n");
  const line = terminal.readLine("You:", { frame: true, hint: HINT, escape: true });
  input.write("half");
  await tick();
  input.write(ESCAPE);
  assert.deepEqual(await line, { escape: true, draft: "half" });
  assert.deepEqual(view().rows, ["above"]);
}

/** Wait past readline's escape timeout, so a lone Escape written before arrives as the Escape key. */
function pastEscape(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 600));
}

/**
 * A list of `rows`, each keyed by its first word, that can change, telling its one subscriber with
 * `changed`.
 */
function rowList(rows: string[]) {
  let listener: (() => void) | null = null;
  return {
    rows: () => rows.map((text) => ({ key: text.split(" ")[0]!, text })),
    subscribe(next: () => void) {
      listener = next;
      return () => (listener = null);
    },
    changed: () => listener?.(),
    subscribed: () => listener !== null,
  };
}

async function aFramedReadLineWithAListMovesIntoItAndOpensARow(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const list = rowList(["r1  a.yaml", "r2  b.yaml"]);
  const editor = new LineEditor({ columns: () => 60, hint: HINT, list });
  const box = [FRAME_TOP, framed("> hi"), FRAME_BOTTOM, `  ${HINT}`];
  const line = terminal.readLine("You:", { frame: true, escape: true, editor, initial: "hi" });
  await tick();
  assert.deepEqual(view().rows, [...box, "  r1  a.yaml", "  r2  b.yaml"]);
  // Arrows and Escape inside a paste move nothing.
  input.write(PASTE_START + DOWN + ESCAPE + PASTE_END);
  await tick();
  assert.equal(editor.focus(), null);
  input.write(DOWN);
  await tick();
  assert.deepEqual(view().rows, [...box, "» r1  a.yaml", "  r2  b.yaml"]);
  // The list has the keys: the cursor is hidden, and Down stops at the last row.
  assert.equal(view().modes.at(-1), "?25l");
  input.write(DOWN + DOWN);
  await tick();
  assert.deepEqual(view().rows.slice(-2), ["  r1  a.yaml", "» r2  b.yaml"]);
  input.write(UP);
  await tick();
  assert.deepEqual(view().rows.slice(-2), ["» r1  a.yaml", "  r2  b.yaml"]);
  // Up from the top row gives the keys back to the box, and the text goes on.
  input.write(UP + "!");
  await tick();
  const typed = [FRAME_TOP, framed("> hi!"), FRAME_BOTTOM, `  ${HINT}`];
  assert.deepEqual(view().rows, [...typed, "  r1  a.yaml", "  r2  b.yaml"]);
  assert.equal(view().modes.at(-1), "?25h");
  // Escape in the list goes back to the box; it doesn't end the prompt.
  input.write(DOWN + ESCAPE);
  await pastEscape();
  assert.equal(editor.focus(), null);
  input.write(DOWN + DOWN + ENTER);
  assert.deepEqual(await line, { open: "r2", draft: "hi!" });
  // The editor's box stays drawn, for what draws next to repaint over.
  assert.deepEqual(view().rows, [...typed, "  r1  a.yaml", "» r2  b.yaml"]);
  // The editor keeps the text and the row for the next prompt.
  assert.equal(editor.focus(), 1);
  assert.equal(list.subscribed(), false);
}

async function aListRowThatGoesGivesTheKeysBackAndTheListRedrawsOnItsOwn(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const rows = ["r1  a.yaml"];
  const list = { ...rowList(rows), hint: "↓ runs" };
  const editor = new LineEditor({ columns: () => 60, hint: "esc withdraws", list });
  const line = terminal.readLine("You:", { frame: true, escape: true, editor });
  await tick();
  // The list's hint follows the box's while it has rows.
  assert.deepEqual(view().rows.slice(-2), ["  esc withdraws · ↓ runs", "  r1  a.yaml"]);
  input.write(DOWN);
  await tick();
  assert.equal(editor.focus(), 0);
  rows.pop();
  list.changed();
  await tick();
  assert.deepEqual(view().rows, [FRAME_TOP, framed(">"), FRAME_BOTTOM, "  esc withdraws"]);
  assert.equal(editor.focus(), null);
  // With no rows, Down stays in the box.
  input.write(DOWN + "x" + ENTER);
  assert.deepEqual(await line, { value: "x" });
}

async function aLongListShowsWhatFitsTheFocusedRowAmongThem(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const rows = Array.from({ length: 10 }, (_, i) => `r${i + 1}`);
  // Twelve rows high: the box takes three and the hint one, and four are left above it.
  const editor = new LineEditor({ columns: () => 60, rows: () => 12, hint: "", list: rowList(rows) });
  const line = terminal.readLine("You:", { frame: true, editor });
  await tick();
  assert.deepEqual(view().rows.slice(4), ["  r1", "  r2", "  r3", "  +7 more"]);
  input.write(DOWN.repeat(5));
  await tick();
  assert.deepEqual(view().rows.slice(4), ["  r3", "  r4", "» r5", "  +7 more"]);
  // The focus follows its row's key: a row going above it leaves it on the same item.
  rows.splice(0, 1);
  input.write(ENTER);
  assert.deepEqual(await line, { open: "r5", draft: "" });
}

async function aPasteTallerThanTheScreenShowsTheRowsAroundTheCursor(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  // Twelve rows high: five rows of text fit in the box, under four left above it.
  const editor = new LineEditor({ columns: () => 60, rows: () => 12, hint: "hint" });
  const line = terminal.readLine("You:", { frame: true, editor });
  const text = Array.from({ length: 8 }, (_, i) => String(i).repeat(54)).join("");
  input.write(PASTE_START + text + PASTE_END);
  await tick();
  const rows = view().rows;
  assert.equal(rows.length, 8);
  assert.equal(rows[0], `╭─ ↑ 4 more ${"─".repeat(47)}╮`);
  assert.equal(rows[1], framed(`  ${"4".repeat(54)}`));
  assert.equal(rows[5], framed(""));
  assert.deepEqual(rows.slice(-2), [FRAME_BOTTOM, "  hint"]);
  // The cursor stays on its row, and the window follows it.
  assert.deepEqual(view().cursor, { row: 5, col: 4 });
  input.write(HOME);
  await tick();
  assert.equal(view().rows[1], framed(`> ${"0".repeat(54)}`));
  // Eight rows now: the cursor needs no row of its own after the last.
  assert.equal(view().rows[6], `╰─ ↓ 3 more ${"─".repeat(47)}╯`);
  assert.deepEqual(view().cursor, { row: 1, col: 4 });
  input.write(ENTER);
  assert.deepEqual(await line, { value: text });
}

async function anEnterAfterTheListShiftedOpensTheRunItsPointerIsOn(): Promise<void> {
  const { input, terminal } = setup({ columns: 60 });
  const rows = ["r1  a.yaml", "r2  b.yaml", "r3  c.yaml"];
  const list = rowList(rows);
  const editor = new LineEditor({ columns: () => 60, hint: "", list });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write(DOWN + DOWN);
  await tick();
  assert.equal(editor.focus(), 1);
  // r1 ends and r4 starts at the head: the pointer stays on r2, now the second row again.
  rows.splice(0, 1, "r4  d.yaml");
  rows.splice(1, 0, "r5  e.yaml");
  list.changed();
  await tick();
  assert.equal(editor.focus(), 2);
  input.write(ENTER);
  assert.deepEqual(await line, { open: "r2", draft: "" });
}

async function downOnAFoldedLineMovesIntoTheListOnlyFromItsLastRow(): Promise<void> {
  const { input, terminal } = setup({ columns: 20 });
  const editor = new LineEditor({ columns: () => 20, hint: "", list: rowList(["r1"]) });
  const line = terminal.readLine("You:", { frame: true, editor, initial: "a".repeat(20) });
  // Twenty characters fold onto two rows of fourteen: the cursor at the end is on the last.
  input.write(HOME + DOWN);
  await tick();
  assert.equal(editor.focus(), null);
  input.write(END + DOWN);
  await tick();
  assert.equal(editor.focus(), 0);
  input.write(ENTER);
  assert.deepEqual(await line, { open: "r1", draft: "a".repeat(20) });
}

const MENU_COMMANDS = [
  { name: "/model", description: "Choose the model" },
  { name: "/resume", description: "Go on from an earlier chat" },
  { name: "/exit", description: "Leave the chat" },
];

/** The menu's row for `name` as `MENU_COMMANDS` draws it, without its styles. */
function menuRow(name: string): string {
  const command = MENU_COMMANDS.find((each) => each.name === name)!;
  return `  ${command.name.padEnd(9)}${command.description}`;
}

/**
 * The menu's row for `name` as drawn, `width` cells to its description: the `typed` characters
 * bold, the highlighted row in cyan, and the others' description dim.
 */
function styledMenuRow(
  name: string,
  description: string,
  typed: string,
  highlighted: boolean,
  width = 9,
): string {
  const pad = " ".repeat(width - name.length);
  const named = `\x1b[1m${typed}\x1b[22m${name.slice(typed.length)}${pad}`;
  if (highlighted) return `  \x1b[36m${named}${description}\x1b[0m`;
  return `  ${named}\x1b[2m${description}\x1b[0m`;
}

async function typingASlashOpensTheCommandMenuAboveTheBox(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const list = { ...rowList(["r1  a.yaml"]), hint: "↓ runs" };
  const editor = new LineEditor({ columns: () => 60, hint: HINT, list, commands: MENU_COMMANDS });
  const line = terminal.readLine("You:", { frame: true, escape: true, editor });
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["  r1  a.yaml"]);
  input.write("/");
  await tick();
  // The menu is drawn above the box; the box, its hint and the list stay under it.
  const box = (text: string) =>
    [FRAME_TOP, framed(`> ${text}`), FRAME_BOTTOM, `  ${HINT}`, "  r1  a.yaml"];
  const all = MENU_COMMANDS.map((each) => menuRow(each.name));
  assert.deepEqual(view().rows, [...all, ...box("/")]);
  assert.equal(editor.menuOpen(), true);
  // The cursor stays in the box, after the slash.
  assert.deepEqual(view().cursor, { row: 4, col: 5 });
  // The menu filters by prefix.
  input.write("re");
  await tick();
  assert.deepEqual(view().rows, [menuRow("/resume"), ...box("/re")]);
  assert.deepEqual(view().cursor, { row: 2, col: 7 });
  input.write(BACKSPACE + BACKSPACE);
  await tick();
  // Down and Up move the highlight, not into the list; the cursor stays in the box.
  input.write(DOWN + DOWN);
  await tick();
  const three = (highlighted: string) =>
    MENU_COMMANDS.map((each) =>
      styledMenuRow(each.name, each.description, "/", each.name === highlighted)
    );
  assert.deepEqual(editor.lines().slice(0, 3), three("/exit"));
  assert.equal(editor.focus(), null);
  assert.deepEqual(view().cursor, { row: 4, col: 5 });
  input.write(UP);
  await tick();
  assert.deepEqual(editor.lines().slice(0, 3), three("/resume"));
  // Tab completes the highlighted command into the box.
  input.write("\t");
  await tick();
  assert.deepEqual(view().rows, [menuRow("/resume"), ...box("/resume")]);
  // Escape closes the menu, taking its rows away; it doesn't end the prompt.
  input.write(ESCAPE);
  await pastEscape();
  assert.equal(editor.menuOpen(), false);
  assert.deepEqual(view().rows, box("/resume"));
  assert.deepEqual(view().cursor, { row: 1, col: 11 });
  // A space, or a line not starting with a slash, keeps it closed; so does no match.
  input.write(CTRL_U + "/x");
  await tick();
  assert.equal(editor.menuOpen(), false);
  input.write(CTRL_U + "a/");
  await tick();
  assert.equal(editor.menuOpen(), false);
  input.write(CTRL_U + "/m");
  await tick();
  assert.equal(editor.menuOpen(), true);
  input.write(" ");
  await tick();
  assert.equal(editor.menuOpen(), false);
  input.write(CTRL_U + ENTER);
  assert.deepEqual(await line, { value: "" });
}

async function aCommandMenuBoldsTheTypedCharactersAndMarksItsHighlightedRow(): Promise<void> {
  const { input, terminal } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => 60, hint: HINT, commands: MENU_COMMANDS });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("/");
  await tick();
  // The highlighted row is cyan, the others' names plain and their descriptions dim.
  assert.deepEqual(editor.lines().slice(0, 3), [
    styledMenuRow("/model", "Choose the model", "/", true),
    styledMenuRow("/resume", "Go on from an earlier chat", "/", false),
    styledMenuRow("/exit", "Leave the chat", "/", false),
  ]);
  input.write("re");
  await tick();
  const resume = styledMenuRow("/resume", "Go on from an earlier chat", "/re", true);
  assert.deepEqual(editor.lines()[0], resume);
  input.write(ENTER);
  assert.deepEqual(await line, { value: "/resume" });
}

async function enterInTheCommandMenuRunsTheHighlightedCommand(): Promise<void> {
  const { input, terminal } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => 60, hint: HINT, commands: MENU_COMMANDS });
  const first = terminal.readLine("You:", { frame: true, editor });
  input.write("/" + DOWN + ENTER);
  assert.deepEqual(await first, { value: "/resume" });
  assert.deepEqual(editor.entered(), ["/resume"]);
  // A command typed whole runs as typed, whatever is highlighted.
  const second = terminal.readLine("You:", { frame: true, editor });
  input.write("/exit" + ENTER);
  assert.deepEqual(await second, { value: "/exit" });
}

async function aCommandMenuRowFitsANarrowScreen(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 20 });
  const commands = [
    { name: "/a-very-long-command-name", description: "Does a" },
    { name: "/b", description: "Does b, said at some length" },
  ];
  const editor = new LineEditor({ columns: () => 20, hint: "", commands });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("/a-very");
  await tick();
  assert.deepEqual(view().rows.slice(0, 1), ["  /a-very-long-comm…"]);
  // The typed characters are bold up to where the name is cut.
  assert.equal(editor.lines()[0], "  \x1b[36m\x1b[1m/a-very\x1b[22m-long-comm…\x1b[0m");
  // With room for a description, it is cut to the row.
  input.write(CTRL_U + "/");
  await tick();
  assert.deepEqual(view().rows.slice(0, 2), ["  /a-very-long-comm…", "  /b"]);
  input.write("b");
  await tick();
  assert.deepEqual(view().rows.slice(0, 1), ["  /b  Does b, said …"]);
  input.write(ENTER);
  assert.deepEqual(await line, { value: "/b" });
}

async function aTallCommandMenuShowsWhatFitsAboveTheBoxAndList(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const letters = ["a", "b", "c", "d", "e"];
  const commands = letters.map((name) => ({ name: `/${name}`, description: `Does ${name}` }));
  // Thirteen rows high: `LIST_MARGIN` rows stay free above it, the box takes three, the hint one
  // and the list one, leaving the menu four, three of its rows and `+2 more`.
  let height = 13;
  const list = rowList(["r1"]);
  const rows = () => height;
  const editor = new LineEditor({ columns: () => 60, rows, hint: HINT, list, commands });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write("/");
  await tick();
  const below = [FRAME_TOP, framed("> /"), FRAME_BOTTOM, `  ${HINT}`, "  r1"];
  const row = (name: string) => `  /${name}  Does ${name}`;
  const shown = (...names: string[]) => [...names.map(row), "  +2 more"];
  assert.deepEqual(view().rows, [...shown("a", "b", "c"), ...below]);
  assert.deepEqual(view().cursor, { row: 5, col: 5 });
  // The highlight stays among the rows shown.
  input.write(DOWN.repeat(3));
  await tick();
  assert.deepEqual(view().rows, [...shown("b", "c", "d"), ...below]);
  assert.equal(editor.lines()[2], styledMenuRow("/d", "Does d", "/", true, 4));
  // With room for one row, it is the highlighted one alone.
  height = 9;
  input.write(UP);
  await tick();
  assert.deepEqual(view().rows.slice(0, 2), [row("c"), FRAME_TOP]);
  input.write(ENTER);
  assert.deepEqual(await line, { value: "/c" });
}

async function anOpenCommandMenuTakesItsRowsFromTheListFirst(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const commands = ["a", "b", "c", "d", "e"].map((name) => ({ name: `/${name}`, description: "" }));
  const runs = rowList(["r1", "r2", "r3", "r4", "r5", "r6"]);
  // Sixteen rows high: the menu's five rows and `LIST_MARGIN` free leave the list three rows.
  const size = { columns: () => 60, rows: () => 16 };
  const editor = new LineEditor({ ...size, hint: "", list: runs, commands });
  const line = terminal.readLine("You:", { frame: true, editor });
  await tick();
  assert.deepEqual(view().rows.slice(4), ["  r1", "  r2", "  r3", "  r4", "  r5", "  r6"]);
  input.write("/");
  await tick();
  const menu = ["  /a", "  /b", "  /c", "  /d", "  /e"];
  const box = [FRAME_TOP, framed("> /"), FRAME_BOTTOM, ""];
  assert.deepEqual(view().rows, [...menu, ...box, "  r1", "  r2", "  +4 more"]);
  input.write(ESCAPE);
  await pastEscape();
  assert.deepEqual(view().rows.slice(4), ["  r1", "  r2", "  r3", "  r4", "  r5", "  r6"]);
  input.write(CTRL_U + ENTER);
  assert.deepEqual(await line, { value: "" });
}

async function theListsHintGoesWhileTheCommandMenuIsOpen(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 80 });
  const list = { ...rowList(["r1  a.yaml"]), hint: "↓ runs" };
  const editor = new LineEditor({ columns: () => 80, hint: HINT, list, commands: MENU_COMMANDS });
  const line = terminal.readLine("You:", { frame: true, editor });
  await tick();
  // Down moves the menu's highlight, not into the list, so the list's hint goes while it is open.
  assert.deepEqual(view().rows.slice(-2), [`  ${HINT} · ↓ runs`, "  r1  a.yaml"]);
  input.write("/");
  await tick();
  assert.deepEqual(view().rows.slice(-2), [`  ${HINT}`, "  r1  a.yaml"]);
  input.write(CTRL_U + ENTER);
  assert.deepEqual(await line, { value: "" });
}

async function aPastedSlashOpensNoCommandMenu(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 60 });
  const editor = new LineEditor({ columns: () => 60, hint: HINT, commands: MENU_COMMANDS });
  const line = terminal.readLine("You:", { frame: true, editor });
  input.write(PASTE_START + "/mo" + PASTE_END);
  await tick();
  assert.equal(editor.menuOpen(), false);
  assert.deepEqual(view().rows, [FRAME_TOP, framed("> /mo"), FRAME_BOTTOM, `  ${HINT}`]);
  // Typing on after it keeps the menu closed: only a slash typed first opens it.
  input.write("d");
  await tick();
  assert.equal(editor.menuOpen(), false);
  input.write(ENTER);
  assert.deepEqual(await line, { value: "/mod" });
}

async function watchKeysWithAnEditorGivesItTheKeysButCtrlC(): Promise<void> {
  const { input, terminal } = setup();
  const keys: string[] = [];
  const edited: string[] = [];
  const watch = new AbortController();
  // The editor takes every key but Escape.
  terminal.watchKeys(
    watch.signal,
    (key) => keys.push(key),
    (key) => {
      if (key.name === "escape") return false;
      edited.push(key.name ?? key.str ?? "?");
      return true;
    },
  );
  input.write("ab" + ENTER);
  input.write(CTRL_C);
  input.write(ESCAPE);
  await pastEscape();
  assert.deepEqual(edited, ["a", "b", "return"]);
  assert.deepEqual(keys, ["interrupt", "escape"]);
  watch.abort();
  // Nothing was kept for the next prompt.
  const line = terminal.readLine("You:");
  input.write("c" + ENTER);
  assert.deepEqual(await line, { value: "c" });
}

async function aHeldTerminalStaysRawAcrossPromptsAndWatchesUntilReleased(): Promise<void> {
  const { input, terminal, exitHooks } = setup();
  const release = terminal.holdRaw();
  assert.deepEqual(input.rawCalls, [true]);
  assert.equal(process.listenerCount("exit"), exitHooks + 1);
  const line = terminal.readLine("You:");
  input.write("a" + ENTER);
  assert.deepEqual(await line, { value: "a" });
  // Raw, so the tty keeps what is typed now; paused, so it waits there.
  assert.equal(input.isRaw, true);
  assert.equal(input.isPaused(), true);
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, () => {});
  watch.abort();
  assert.equal(input.isRaw, true);
  assert.equal(input.isPaused(), true);
  const answer = terminal.askText("Sure?");
  input.write("y" + ENTER);
  assert.equal(await answer, "y");
  assert.equal(input.isRaw, true);
  assert.ok(!input.rawCalls.includes(false));
  release();
  assert.equal(input.isRaw, false);
  assert.equal(input.isPaused(), true);
  assert.equal(process.listenerCount("exit"), exitHooks);
  release();
  assert.equal(input.rawCalls.filter((mode) => !mode).length, 1);
}

async function aHeldTerminalReleasedWhileAPromptOrWatchRunsIsCookedOnceItEnds(): Promise<void> {
  const { input, terminal, exitHooks } = setup();
  const release = terminal.holdRaw();
  const answer = terminal.askText("Sure?");
  await tick();
  release();
  assert.equal(input.isRaw, true);
  input.write("y" + ENTER);
  assert.equal(await answer, "y");
  assert.equal(input.isRaw, false);
  assert.equal(input.isPaused(), true);
  const again = terminal.holdRaw();
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, () => {});
  again();
  assert.equal(input.isRaw, true);
  assert.equal(input.isPaused(), false);
  watch.abort();
  assert.equal(input.isRaw, false);
  assert.equal(input.isPaused(), true);
  assert.equal(process.listenerCount("exit"), exitHooks);
}

async function closingAHeldTerminalGivesBackCookedMode(): Promise<void> {
  const { input, terminal, exitHooks } = setup();
  const release = terminal.holdRaw();
  terminal.close();
  assert.deepEqual(input.rawCalls, [true, false]);
  assert.equal(process.listenerCount("exit"), exitHooks);
  release();
  assert.deepEqual(input.rawCalls, [true, false]);
  // A closed, plain or non-TTY terminal isn't held.
  terminal.holdRaw()();
  assert.deepEqual(input.rawCalls, [true, false]);
  const plain = new FakeInput();
  new Terminal({ input: plain, output: new FakeOutput(), plain: true }).holdRaw()();
  const piped = new FakeInput({ tty: false });
  new Terminal({ input: piped, output: new FakeOutput() }).holdRaw()();
  assert.deepEqual([plain.rawCalls, piped.rawCalls], [[], []]);
  assert.equal(process.listenerCount("exit"), exitHooks);
}

async function linesTypedInOneBurstBetweenHeldPromptsReachTheNextPromptsInOrder(): Promise<void> {
  const { input, terminal } = setup();
  const release = terminal.holdRaw();
  const first = terminal.readLine("You:");
  input.write("a" + ENTER + "b" + ENTER + "c" + ENTER);
  assert.deepEqual(await first, { value: "a" });
  assert.deepEqual(await terminal.readLine("You:"), { value: "b" });
  assert.deepEqual(await terminal.readLine("You:"), { value: "c" });
  const last = terminal.readLine("You:");
  input.write("d" + ENTER);
  assert.deepEqual(await last, { value: "d" });
  release();
}

async function aWatchWithAnEditorGetsTheKeysTypedBeforeItFirst(): Promise<void> {
  const { input, terminal } = setup();
  const line = terminal.readLine("You:");
  input.write("w" + ENTER + "x" + ENTER);
  assert.deepEqual(await line, { value: "w" });
  const edited: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    () => {},
    (key) => {
      edited.push(key.name ?? key.str ?? "?");
      return true;
    },
  );
  input.write("y" + ENTER);
  await tick();
  assert.deepEqual(edited, ["x", "return", "y", "return"]);
  watch.abort();
}

async function aWatchStartedWhileAPromptIsUpLeavesTheWaitingKeysToThePrompt(): Promise<void> {
  const edited: string[] = [];
  const watch = new AbortController();
  let watching = false;
  const { input, terminal } = setup({
    // Starts the watch as the next turn takes the terminal, before its prompt reads the keys.
    onActive: (active) => {
      if (!active || !watching) return;
      watching = false;
      terminal.watchKeys(
        watch.signal,
        () => {},
        (key) => {
          edited.push(key.name ?? key.str ?? "?");
          return true;
        },
      );
    },
  });
  const line = terminal.readLine("You:");
  input.write("w" + ENTER + "x" + ENTER);
  assert.deepEqual(await line, { value: "w" });
  watching = true;
  assert.equal(await terminal.askText("Sure?"), "x");
  assert.deepEqual(edited, []);
  input.write("y" + ENTER);
  await tick();
  assert.deepEqual(edited, ["y", "return"]);
  watch.abort();
}

async function aWatchItsEditorEndsWhileTakingTheWaitingKeysEndsThereAndLeavesTheRest(): Promise<void> {
  const { input, terminal, exitHooks } = setup();
  const release = terminal.holdRaw();
  const line = terminal.readLine("You:");
  input.write("a" + ENTER + "xyz");
  assert.deepEqual(await line, { value: "a" });
  const edited: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    () => {},
    (key) => {
      edited.push(key.name ?? key.str ?? "?");
      if (key.name === "x") watch.abort();
      return true;
    },
  );
  assert.deepEqual(edited, ["x"]);
  assert.equal(input.isPaused(), true);
  assert.equal(process.listenerCount("exit"), exitHooks + 1);
  const next = terminal.readLine("You:");
  input.write(ENTER);
  assert.deepEqual(await next, { value: "yz" });
  assert.deepEqual(edited, ["x"]);
  release();
  assert.equal(process.listenerCount("exit"), exitHooks);
}

async function showScreenDrawsOnTheAlternateScreenAndGivesTheScreenBack(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 20 });
  output.rows = 3;
  output.write("chat line\r\n");
  let shown = ["one", "a row longer than the screen is wide", "three", "four"];
  let redraw: (() => void) | null = null;
  const screenUp = terminal.showScreen({
    draw: (columns, rows) => [`${columns}x${rows}`, ...shown],
    subscribe: (next) => {
      redraw = next;
      return () => (redraw = null);
    },
  });
  await tick();
  // As many rows as the screen holds, each cut to the width.
  assert.deepEqual(view().rows, ["20x3", "one", "a row longer than th"]);
  assert.ok(view().modes.includes("?1049h"));
  shown = ["changed"];
  redraw!();
  assert.deepEqual(view().rows, ["20x3", "changed"]);
  input.write("x");
  await tick();
  assert.deepEqual(view().rows, ["20x3", "changed"]);
  input.write("q");
  await screenUp;
  assert.equal(redraw, null);
  assert.deepEqual(view().rows, ["chat line"]);
  assert.deepEqual(view().cursor, { row: 1, col: 0 });
  // Escape leaves it too, and so does Ctrl-C, which leaves the terminal open.
  const escaped = terminal.showScreen({ draw: () => ["x"] });
  input.write(ESCAPE);
  await pastEscape();
  await escaped;
  const again = terminal.showScreen({ draw: () => ["x"] });
  input.write(CTRL_C);
  await again;
  const line = terminal.readLine("You:");
  input.write("ok" + ENTER);
  assert.deepEqual(await line, { value: "ok" });
}

async function showScreenSaysWhenAPromptWaitsBehindItAndClosesFirst(): Promise<void> {
  const events: string[] = [];
  const onActive = (on: boolean, _: boolean, whole: boolean) => events.push(`${whole ? "screen" : "prompt"} ${on ? "up" : "gone"}`);
  const { input, terminal, view } = setup({ columns: 40, onActive });
  const screenUp = terminal.showScreen({
    draw: (_columns, _rows, waiting) => [waiting ? "a prompt waits" : "nothing waits"],
  });
  await tick();
  assert.deepEqual(view().rows, ["nothing waits"]);
  // A line prompt behind it waits on no one; an ask does.
  const line = terminal.readLine("You:", { signal: AbortSignal.timeout(60_000) });
  await tick();
  assert.deepEqual(view().rows, ["nothing waits"]);
  const answer = terminal.askText("Name:");
  await tick();
  assert.deepEqual(view().rows, ["a prompt waits"]);
  input.write("q");
  await screenUp;
  await tick();
  // The host is told the screen is gone before the prompt behind takes the terminal.
  assert.deepEqual(events, ["screen up", "screen gone", "prompt up"]);
  input.write(ENTER);
  assert.deepEqual(await line, { value: "" });
  input.write("ada" + ENTER);
  assert.equal(await answer, "ada");
}

async function showScreenWithAKeyHookHandsItTheKeysAndPlacesTheCursor(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 20 });
  const keys: string[] = [];
  let typed = "";
  const screenUp = terminal.showScreen({
    draw: () => ["head", `> ${typed}`],
    cursor: () => ({ row: 1, before: `\x1b[1m>\x1b[0m ${typed}` }),
    key: (key, waiting) => {
      const name = key.paste ? `paste ${key.str}` : `${key.shift ? "shift-" : ""}${key.name ?? key.str}`;
      keys.push(waiting ? `${name} (waiting)` : name);
      if (key.paste || key.str === "q") typed += key.str;
      return key.name === "escape";
    },
  });
  await tick();
  assert.deepEqual(view().rows, ["head", ">"]);
  assert.deepEqual(view().cursor, { row: 1, col: 2 });
  assert.equal(view().modes.at(-1), "?25h");
  // `q` and Enter no longer leave: the hook has every key, a paste whole.
  input.write("q" + ENTER + "\t" + "\x1b[Z" + PASTE_START + "ab" + PASTE_END);
  await tick();
  assert.deepEqual(keys, ["q", "return", "tab", "shift-tab", "paste ab"]);
  assert.deepEqual(view().rows, ["head", "> qab"]);
  assert.deepEqual(view().cursor, { row: 1, col: 5 });
  // It is told when a prompt waits behind the screen.
  const answer = terminal.askText("Name:");
  await tick();
  input.write("x");
  await tick();
  assert.equal(keys.at(-1), "x (waiting)");
  // It says when the screen closes; Ctrl-C closes it without reaching the hook.
  input.write(ESCAPE);
  await pastEscape();
  await screenUp;
  input.write("ada" + ENTER);
  assert.equal(await answer, "ada");
  const again = terminal.showScreen({ draw: () => ["x"], key: () => (keys.push("again"), false) });
  input.write(CTRL_C);
  await again;
  assert.equal(keys.includes("again"), false);
}

async function showScreenMarksAKeyTypedJustAfterAnEscape(): Promise<void> {
  const { input, terminal } = setup();
  const keys: { str: string | undefined; meta: boolean; escaped: boolean }[] = [];
  const screenUp = terminal.showScreen({
    draw: () => ["x"],
    key: (key) => (keys.push({ str: key.str, meta: key.meta, escaped: key.escaped === true }), key.str === "q"),
  });
  await tick();
  // An Escape with a key soon after reaches the hook as that key, marked; Alt elsewhere is as it was.
  input.write(`${ESCAPE}a`);
  await tick();
  input.write("a");
  await tick();
  input.write("q");
  await screenUp;
  assert.deepEqual(keys, [
    { str: "a", meta: false, escaped: true },
    { str: "a", meta: false, escaped: false },
    { str: "q", meta: false, escaped: false },
  ]);
}

async function showScreenDrawsAgainOnAResizeAndBeforeAKeyAtANewSize(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 40 });
  const draws: number[] = [];
  const keys: number[] = [];
  const screenUp = terminal.showScreen({
    draw: (columns) => (draws.push(columns), ["x"]),
    key: (key) => (keys.push(draws.at(-1)!), key.str === "q"),
  });
  await tick();
  assert.deepEqual(draws, [40]);
  output.columns = 60;
  output.emit("resize");
  assert.deepEqual(draws, [40, 60]);
  // Resized with no event: the key meets a frame drawn at the new size.
  output.columns = 30;
  input.write("q");
  await screenUp;
  assert.deepEqual(keys, [30]);
}

async function aPromptACardAndAQuestionDrawAgainOnAResizeWithNoKey(): Promise<void> {
  const asks: Record<string, [rows: number, ask: (terminal: Terminal) => Promise<unknown>]> = {
    prompt: [4, (terminal) => terminal.readLine("You:", { frame: true, hint: "h", initial: "hi" })],
    card: [4, (terminal) => terminal.approve(approval())],
    question: [1, (terminal) => terminal.askText("Name:", { initial: "hi" })],
  };
  for (const [name, [rows, ask]] of Object.entries(asks)) {
    const { input, output, terminal } = setup({ columns: 60 });
    const listening = output.listenerCount("resize");
    const asked = ask(terminal);
    await tick();
    const fresh = setup({ columns: 30 });
    const askedFresh = ask(fresh.terminal);
    await tick();
    // Narrower, then only lower: drawn as in a window that was so from the start.
    for (const height of [24, 12]) {
      const before = output.text.length;
      [output.columns, output.rows] = [30, height];
      output.emit("resize");
      assert.deepEqual(screen(output.text.slice(before), 30).rows, fresh.view().rows.slice(-rows), `${name}, ${height} high`);
    }
    for (const each of [input, fresh.input]) each.write(ENTER);
    await Promise.all([asked, askedFresh]);
    assert.equal(output.listenerCount("resize"), listening, name);
  }
}

async function aResizeToAFewColumnsKeepsAPromptWithAWideCharacter(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 40 });
  const asked = terminal.readLine("You:", { frame: true, hint: "h", initial: "漢字" });
  await tick();
  for (const columns of [8, 7, 6, 5, 3, 1, 40]) {
    output.columns = columns;
    output.emit("resize");
    await tick();
  }
  assert.ok(view().rows.some((row) => row.startsWith("│ > 漢字")));
  input.write(ENTER);
  assert.deepEqual(await asked, { value: "漢字" });
}

async function aResizeLeavesACardsWaitAndWhatItSaysAsTheyWere(): Promise<void> {
  let clock = 0;
  const { input, output, terminal, view } = setup({ now: () => clock });
  const answer = terminal.approve(approval());
  let answered = false;
  void answer.then(() => (answered = true));
  const resize = async (columns: number) => {
    output.columns = columns;
    output.emit("resize");
    await tick();
  };
  await tick();
  clock = 600;
  await resize(70);
  input.write(ENTER);
  await tick();
  assert.equal(answered, false);
  await resize(60);
  assert.deepEqual(view().rows.slice(-3), [" » Approve", "   Reject", TOO_SOON]);
  // The wait runs from the Enter, not from the resize after it.
  clock = 1300;
  await resize(75);
  clock = 1350;
  input.write(ENTER);
  assert.equal(await answer, "Approve");
}

async function aWatchWithAnEditorTurnsBracketedPasteOnAndAPasteStaysOneLine(): Promise<void> {
  let clock = 0;
  const { input, output, terminal } = setup({ columns: 60, now: () => clock });
  const modes = () => screen(output.text).modes.filter((mode) => mode.startsWith("?2004"));
  const editor = new LineEditor({ columns: () => 60, hint: "" });
  const sent: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    () => {},
    (key) => {
      const action = editor.key(key);
      if (action !== null && "value" in action) sent.push(action.value);
      return action === null || !("escape" in action);
    },
  );
  // The terminal brackets a paste only while bracketed paste is on.
  assert.deepEqual(modes(), ["?2004h"]);
  input.write(PASTE_START + "one\r/exit\r" + UP + "three" + PASTE_END);
  await tick();
  assert.deepEqual(sent, []);
  assert.equal(editor.text(), "one\n/exit\nthree");
  // A prompt meanwhile leaves it on for the watch; past its grace, it takes keys.
  const answer = terminal.askText("Name:");
  await tick();
  clock += 1000;
  input.write("x" + ENTER);
  assert.equal(await answer, "x");
  assert.equal(modes().at(-1), "?2004h");
  input.write(ENTER);
  await tick();
  assert.deepEqual(sent, ["one\n/exit\nthree"]);
  watch.abort();
  assert.equal(modes().at(-1), "?2004l");
}

async function theExitHookLeavesTheAlternateScreen(): Promise<void> {
  const { input, output, terminal } = setup();
  const before = process.listeners("exit");
  const screenUp = terminal.showScreen({ draw: () => ["x"] });
  await tick();
  const added = process.listeners("exit").filter((listener) => !before.includes(listener));
  assert.equal(added.length, 1);
  added[0]!(0);
  assert.equal(screen(output.text).modes.at(-1), "?1049l");
  input.write("q");
  await screenUp;
}

async function showScreenOffATtyDoesNothing(): Promise<void> {
  const { output, terminal } = setup({ tty: false });
  await terminal.showScreen({ draw: () => ["x"] });
  assert.equal(output.text, "");
}

async function wideCharactersRedrawWithoutStaleRows(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 10 });
  output.write("above\r\n");
  const answer = terminal.askText("Name:");
  input.write("日本");
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: 日", "本"]);
  input.write(BACKSPACE);
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: 日"]);
  input.write("本" + ENTER);
  assert.equal(await answer, "日本");
  assert.deepEqual(view().rows, ["above", "? Name: 日", "本"]);
}

async function aLongLineRedrawsWithoutStaleRows(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 10 });
  output.write("above\r\n");
  const answer = terminal.askText("Name:");
  input.write("abcdefghijklmnop");
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: ab", "cdefghijkl", "mnop"]);
  assert.deepEqual(view().cursor, { row: 3, col: 4 });
  input.write(CTRL_A);
  await tick();
  assert.deepEqual(view().cursor, { row: 1, col: 8 });
  input.write(CTRL_E + BACKSPACE.repeat(10));
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name: ab", "cdef"]);
  input.write(CTRL_A + CTRL_E + CTRL_U);
  await tick();
  assert.deepEqual(view().rows, ["above", "? Name:"]);
  input.write("ok" + ENTER);
  assert.equal(await answer, "ok");
  assert.deepEqual(view().rows, ["above", "? Name: ok"]);
}

async function aChoiceMovesWithWraparoundAndReturnsTheTitle(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = terminal.askChoice("Pick", ["a", "b", "c"], { initial: "b" });
  await tick();
  assert.deepEqual(view().rows, ["? Pick (Use arrow keys)", "   a", " » b", "   c"]);
  assert.ok(view().modes.includes("?25l"));
  input.write(DOWN + DOWN);
  await tick();
  assert.deepEqual(view().rows, ["? Pick (Use arrow keys)", " » a", "   b", "   c"]);
  input.write(UP);
  await tick();
  assert.deepEqual(view().rows.slice(1), ["   a", "   b", " » c"]);
  input.write("j");
  await tick();
  assert.deepEqual(view().rows.slice(1), [" » a", "   b", "   c"]);
  input.write("j" + "j" + "k" + "\t");
  await tick();
  assert.deepEqual(view().rows.slice(1), ["   a", " » b", "   c"]);
  input.write(ENTER);
  assert.equal(await answer, "b");
  assert.deepEqual(view().rows, ["? Pick b"]);
  assertRestored(input, output, exitHooks);
}

async function aCancellableChoiceAnswersNullOnEscOrCtrlCAndStaysOpen(): Promise<void> {
  const { input, terminal } = setup();
  const escaped = terminal.askChoice("Pick", ["a", "b"], { cancellable: true });
  await tick();
  input.write(ESCAPE);
  assert.equal(await escaped, null);
  const interrupted = terminal.askChoice("Pick", ["a", "b"], { cancellable: true });
  await tick();
  input.write(CTRL_C);
  assert.equal(await interrupted, null);
  // The terminal is still open: the next choice is asked.
  const answer = terminal.askChoice("Pick", ["a", "b"]);
  await tick();
  input.write(DOWN + ENTER);
  assert.equal(await answer, "b");
}

async function aBadChoiceListIsRefusedWithoutDrawing(): Promise<void> {
  const { output, terminal } = setup();
  await assert.rejects(terminal.askChoice("Pick", []), RangeError);
  await assert.rejects(terminal.askChoice("Pick", ["a", "b"], { initial: "c" }), RangeError);
  assert.equal(output.text, "");
}

/** The choices the picker tests offer: chats, one matched only by its first line. */
const CHATS = [
  { title: "Fix the parser", detail: "2h ago · 4 messages" },
  { title: "Write the docs", detail: "3d ago · 2 messages", also: "the parser's docs" },
  { title: "Parser bench", detail: "5m ago" },
];

/** The picker's search box, 60 columns wide, holding `text` (dim `Search…` when empty). */
const searchBox = (text: string) => [FRAME_TOP, framed(`> ${text || "Search…"}`), FRAME_BOTTOM];

async function aPickerFiltersAsYouTypeAndAnswersTheIndexPicked(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup({ columns: 60 });
  const answer = terminal.askPick("Resume which chat?", CHATS);
  await tick();
  const head = "? Resume which chat? (type to search · ↑/↓ · Enter · Esc)";
  assert.deepEqual(view().rows, [
    head,
    ...searchBox(""),
    "» Fix the parser  2h ago · 4 messages",
    "  Write the docs  3d ago · 2 messages",
    "  Parser bench  5m ago",
  ]);
  // The cursor is in the box, after `> `.
  assert.deepEqual(view().cursor, { row: 2, col: 4 });
  // Each word must occur, in any case, in the title or the text matched beside it.
  input.write("PARS");
  await tick();
  assert.deepEqual(view().rows.slice(1), [
    ...searchBox("PARS"),
    "» Fix the parser  2h ago · 4 messages",
    "  Write the docs  3d ago · 2 messages",
    "  Parser bench  5m ago",
  ]);
  input.write(" b");
  await tick();
  assert.deepEqual(view().rows.slice(4), ["» Parser bench  5m ago"]);
  // Nothing matches: Enter picks nothing, and Backspace widens the search again.
  input.write("x");
  await tick();
  assert.deepEqual(view().rows.slice(4), ["  No matches"]);
  input.write(ENTER);
  await tick();
  input.write(BACKSPACE + BACKSPACE + BACKSPACE);
  await tick();
  // A new search starts at the top; ↓ moves, wrapping.
  input.write(DOWN + DOWN + DOWN + DOWN);
  await tick();
  assert.deepEqual(view().rows.slice(4).map((row) => row.slice(0, 1)), [" ", "»", " "]);
  input.write(ENTER);
  assert.equal(await answer, 1);
  assert.deepEqual(view().rows, ["? Resume which chat? Write the docs"]);
  assertRestored(input, output, exitHooks);
}

async function aPickerBoldsTheMatchedWordsAndMarksItsHighlightedRow(): Promise<void> {
  const picker = new SearchPicker({ label: "Pick", choices: CHATS, columns: () => 60 });
  const type = (text: string) => {
    for (const str of text) picker.key({ name: str, str, ctrl: false, meta: false, paste: false });
  };
  // Too narrow for the keys' hint after the label: the label alone.
  const narrow = new SearchPicker({ label: "Pick", choices: CHATS, columns: () => 30 });
  assert.equal(narrow.lines()[0], "\x1b[1;36m?\x1b[0m \x1b[1mPick\x1b[0m");
  type("parser fix");
  const bold = (text: string) => `\x1b[1m${text}\x1b[22m`;
  assert.deepEqual(picker.lines().slice(4), [
    `\x1b[1;36m»\x1b[0m \x1b[36m${bold("Fix")} the ${bold("parser")}  \x1b[2m2h ago · 4 messages` +
      "\x1b[22m\x1b[0m",
  ]);
  const backspace = { name: "backspace", str: undefined, ctrl: false, meta: false, paste: false };
  for (let i = 0; i < 4; i++) picker.key(backspace);
  // The row matched only by its first line has nothing bold; a dim detail on the others.
  assert.deepEqual(picker.lines().slice(5), [
    "  Write the docs  \x1b[2m3d ago · 2 messages\x1b[0m",
    `  ${bold("Parser")} bench  \x1b[2m5m ago\x1b[0m`,
  ]);
}

async function aPickerStartsOnItsInitialChoiceAndScrollsWithinTheScreen(): Promise<void> {
  const titles = Array.from({ length: 30 }, (_, i) => ({ title: `chat ${i + 1}` }));
  const picker = new SearchPicker({
    label: "Pick",
    choices: titles,
    initial: 20,
    columns: () => 60,
    rows: () => 14,
  });
  const plain = () => picker.lines().map((row) => row.replace(/\x1b\[[0-9;]*m/g, ""));
  // 14 rows leave 6 for the list, beside the head, the box and the margin: 5 and `+25 more`.
  assert.deepEqual(plain().slice(4), [
    "  chat 17",
    "  chat 18",
    "  chat 19",
    "  chat 20",
    "» chat 21",
    "  +25 more",
  ]);
  const key = (name: string) => ({ name, str: undefined, ctrl: false, meta: false, paste: false });
  assert.equal(picker.key(key("up")), null);
  assert.deepEqual(picker.key(key("return")), { value: 19 });
  assert.deepEqual(picker.key(key("escape")), { cancel: true });
}

async function aPasteIntoAPickerDropsControlCharacters(): Promise<void> {
  const picker = new SearchPicker({ label: "Pick", choices: CHATS, columns: () => 60 });
  picker.key({ name: undefined, str: "\x1b[31mX\tY\x9b", ctrl: false, meta: false, paste: true });
  assert.deepEqual(picker.cursor(), { row: 2, before: "│ > [31mX Y" });
}

async function aPickerAnswersNullOnEscOrCtrlCAndStaysOpen(): Promise<void> {
  const { input, terminal } = setup();
  const escaped = terminal.askPick("Pick", CHATS);
  await tick();
  input.write("fix" + ESCAPE);
  assert.equal(await escaped, null);
  const interrupted = terminal.askPick("Pick", CHATS);
  await tick();
  input.write(CTRL_C);
  assert.equal(await interrupted, null);
  const answer = terminal.askPick("Pick", CHATS, { initial: 2 });
  await tick();
  input.write(ENTER);
  assert.equal(await answer, 2);
  await assert.rejects(terminal.askPick("Pick", []), RangeError);
}

async function aPlainTerminalsPickerIsAList(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const terminal = new Terminal({ input, output, plain: true });
  const answer = terminal.askPick("Pick", CHATS.slice(0, 2));
  input.write("2" + ENTER);
  assert.equal(await answer, 1);
  // No search box: the titles and their details, as a list.
  assert.equal(
    output.text,
    "? Pick\n  1. Fix the parser · 2h ago · 4 messages\n  2. Write the docs · 3d ago · 2 messages\n" +
      "A choice's text or number: \n",
  );
}

async function aPromptQueuedWhileAnotherIsRawRestoresCookedMode(): Promise<void> {
  const { input, terminal } = setup();
  const first = terminal.askText("First:");
  await tick();
  assert.equal(input.isRaw, true);
  const second = terminal.askText("Second:");
  input.write("1" + ENTER);
  assert.equal(await first, "1");
  input.write("2" + ENTER);
  assert.equal(await second, "2");
  assert.deepEqual(input.rawCalls, [true, false, true, false]);
  assert.equal(input.isRaw, false);
}

async function equalTitlesMapBackByIndex(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askChoice("Pick", ["same", "same", "other"]);
  input.write(DOWN);
  await tick();
  assert.deepEqual(view().rows.slice(1), ["   same", " » same", "   other"]);
  input.write(ENTER);
  assert.equal(await answer, "same");
  assert.deepEqual(view().rows, ["? Pick same"]);
}

async function concurrentPromptsDrawOneAfterTheOther(): Promise<void> {
  const active: boolean[] = [];
  const { input, output, terminal, view, exitHooks } = setup({ onActive: (on) => active.push(on) });
  const first = terminal.askText("First:");
  const second = terminal.askChoice("Second", ["x", "y"]);
  await tick();
  assert.deepEqual(view().rows, ["? First:"]);
  input.write("one");
  await tick();
  assert.deepEqual(view().rows, ["? First: one"]);
  input.write(ENTER);
  assert.equal(await first, "one");
  await tick();
  assert.deepEqual(view().rows, ["? First: one", "? Second (Use arrow keys)", " » x", "   y"]);
  input.write(DOWN + ENTER);
  assert.equal(await second, "y");
  assert.deepEqual(view().rows, ["? First: one", "? Second y"]);
  assert.deepEqual(active, [true, false, true, false]);
  assert.deepEqual(input.rawCalls, [true, false, true, false]);
  assert.equal(input.isRaw, false);
  assert.equal(process.listenerCount("exit"), exitHooks);
  assert.deepEqual(screen(output.text).modes.slice(-2).sort(), ["?2004l", "?25h"]);
}

async function typeaheadInOneChunkAnswersQueuedPrompts(): Promise<void> {
  const { input, terminal, view } = setup();
  const first = terminal.askText("First:");
  const second = terminal.askText("Second:");
  input.write("a\r\nb\r\n");
  assert.equal(await first, "a");
  assert.equal(await second, "b");
  assert.deepEqual(view().rows, ["? First: a", "? Second: b"]);
}

async function anAlreadyAbortedSignalThrowsWithoutDrawing(): Promise<void> {
  const { output, terminal } = setup();
  const reason = new Error("stopped");
  await assert.rejects(terminal.askText("Name:", { signal: AbortSignal.abort(reason) }), (error) => error === reason);
  await assert.rejects(
    terminal.askChoice("Pick", ["a"], { signal: AbortSignal.abort(reason) }),
    (error) => error === reason,
  );
  assert.equal(output.text, "");
}

async function aQueuedPromptWhoseSignalAbortsNeverDraws(): Promise<void> {
  const { input, terminal, view } = setup();
  const controller = new AbortController();
  const reason = new Error("stopped");
  const first = terminal.askText("First:");
  const second = terminal.askText("Second:", { signal: controller.signal });
  const third = terminal.askText("Third:");
  await tick();
  controller.abort(reason);
  await assert.rejects(second, (error) => error === reason);
  await tick();
  assert.deepEqual(view().rows, ["? First:"]);
  input.write("1" + ENTER);
  assert.equal(await first, "1");
  await tick();
  assert.deepEqual(view().rows, ["? First: 1", "? Third:"]);
  input.write("3" + ENTER);
  assert.equal(await third, "3");
  assert.deepEqual(view().rows, ["? First: 1", "? Third: 3"]);
}

async function anActivePromptWhoseSignalAbortsThrowsTheReason(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const controller = new AbortController();
  const reason = new Error("stopped");
  const answer = terminal.askChoice("Pick", ["a", "b"], { signal: controller.signal });
  await tick();
  controller.abort(reason);
  await assert.rejects(answer, (error) => error === reason);
  assertRestored(input, output, exitHooks);
  assert.deepEqual(stops, []);
  // The terminal stays open: the next prompt runs.
  const next = terminal.askText("Next:");
  input.write("ok" + ENTER);
  assert.equal(await next, "ok");
}

async function aWidgetErrorAfterTheAbortThrowsTheReason(): Promise<void> {
  // Write 1 sets the modes, write 2 draws the frame; the abort ends the widget and write 3, the
  // collapsed line, throws.
  const { input, output, terminal, exitHooks } = setup({ throwOn: 3 });
  const controller = new AbortController();
  const reason = new Error("stopped");
  const answer = terminal.askText("Name:", { signal: controller.signal });
  await tick();
  controller.abort(reason);
  await assert.rejects(answer, (error) => error === reason);
  assert.equal(output.writes, 4);
  assertRestored(input, output, exitHooks);
}

async function promptsOnOneSignalLeaveNoAbortListeners(): Promise<void> {
  const { input, terminal } = setup();
  const controller = new AbortController();
  for (let i = 0; i < 20; i++) {
    const answer = terminal.askText("Name:", { signal: controller.signal });
    input.write(`${i}` + ENTER);
    assert.equal(await answer, `${i}`);
  }
  assert.equal(getEventListeners(controller.signal, "abort").length, 0);
}

/** None of the terminal's listeners are on `input`, and it is paused. */
function assertDetached(input: FakeInput): void {
  for (const event of ["keypress", "end", "error"]) assert.equal(input.listenerCount(event), 0, event);
  assert.equal(input.isPaused(), true);
}

async function closeEndsTheActivePromptAndRefusesLaterOnes(): Promise<void> {
  const stops: string[] = [];
  const active: boolean[] = [];
  const { input, output, terminal, exitHooks } = setup({
    onStop: (reason) => stops.push(reason),
    onActive: (on) => active.push(on),
  });
  const answer = terminal.askText("Name:");
  const queued = terminal.askChoice("Pick", ["a"]);
  input.write("ab");
  await tick();
  terminal.close();
  assert.equal(await answer, null);
  assert.equal(await queued, null);
  assertRestored(input, output, exitHooks);
  assertDetached(input);
  const drawn = output.text;
  assert.equal(await terminal.askText("Again:"), null);
  assert.equal(await terminal.askChoice("Again", ["a"]), null);
  assert.equal(output.text, drawn);
  assert.deepEqual(stops, []);
  assert.deepEqual(active, [true, false]);
}

async function closeWithNoActivePromptDetachesAndPauses(): Promise<void> {
  const { input, terminal } = setup();
  const answer = terminal.askText("Name:");
  input.write("x" + ENTER);
  assert.equal(await answer, "x");
  assert.ok(input.listenerCount("keypress") > 0);
  terminal.close();
  assertDetached(input);
  assert.equal(await terminal.askText("Again:"), null);
}

async function afterCtrlCAQueuedPromptReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const controller = new AbortController();
  const { input, output, terminal, view } = setup({
    onStop: (reason) => {
      stops.push(reason);
      controller.abort(new Error("stopped"));
    },
  });
  const answer = terminal.askText("Name:", { signal: controller.signal });
  const queued = terminal.askText("Queued:", { signal: controller.signal });
  const plain = terminal.askChoice("Plain", ["a"]);
  await tick();
  input.write(CTRL_C);
  assert.equal(await answer, null);
  assert.equal(await queued, null);
  assert.equal(await plain, null);
  assert.deepEqual(stops, ["interrupt"]);
  assert.deepEqual(view().rows, ["? Name:"]);
  assertDetached(input);
  assert.ok(!output.text.includes("Queued"));
  // A closed terminal outranks a signal that is already aborted.
  assert.equal(await terminal.askText("Later:", { signal: controller.signal }), null);
  assert.deepEqual(view().rows, ["? Name:"]);
}

async function afterTheEndOfInputAQueuedPromptReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.askText("Name:");
  const queued = terminal.askText("Queued:");
  await tick();
  input.end();
  assert.equal(await answer, null);
  assert.equal(await queued, null);
  assert.deepEqual(stops, ["eof"]);
  assert.ok(!output.text.includes("Queued"));
}

async function anUnusedTerminalTouchesNothing(): Promise<void> {
  const input = new FakeInput();
  const output = new FakeOutput();
  const before = input.eventNames();
  new Terminal({ input, output });
  input.write("typed");
  await tick();
  assert.deepEqual(input.eventNames(), before);
  assert.equal(input.readableFlowing, null);
  assert.equal(String(input.read()), "typed");
  assert.equal(output.text, "");
}

async function anInputThatAlreadyEndedGivesEofAtTheFirstPrompt(): Promise<void> {
  const stops: string[] = [];
  const { input, terminal } = setup({ tty: false, onStop: (reason) => stops.push(reason) });
  input.end();
  input.resume();
  await new Promise((resolve) => input.once("end", resolve));
  await tick();
  assert.deepEqual(stops, []);
  assert.equal(await terminal.askText("Name:"), null);
  assert.deepEqual(stops, ["eof"]);
  // No isPaused() check: on Bun, pausing a stream that already ended leaves it reporting not paused.
  for (const event of ["keypress", "end", "error"]) assert.equal(input.listenerCount(event), 0, event);
}

async function anInputErrorEndsTheActivePromptAsEndOfInput(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.askText("Name:");
  input.write("ab");
  await tick();
  input.destroy(new Error("EIO"));
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["eof"]);
  assertRestored(input, output, exitHooks);
  for (const event of ["keypress", "end", "error"]) assert.equal(input.listenerCount(event), 0, event);
}

async function aThrowingOnActiveStillRestoresTheTerminal(): Promise<void> {
  const active: boolean[] = [];
  const { input, output, terminal, exitHooks } = setup({
    onActive: (on) => {
      active.push(on);
      throw new Error("the handler broke");
    },
  });
  const answer = terminal.askText("Name:");
  input.write("x" + ENTER);
  assert.equal(await answer, "x");
  assert.deepEqual(active, [true, false]);
  assertRestored(input, output, exitHooks);
}

// The `promptInputs` scenarios: the input prompts of a run, one widget per declared input.

/** One source-free flow input; untyped when `type` is undefined. */
function decl(
  name: string,
  type?: Type,
  options: { required?: boolean; hasDefault?: boolean; default?: unknown } = {},
): Parameter {
  const contract = type === undefined ? null : new ValueContract(type);
  return new Parameter(name, { contract, coerceStrings: true, ...options });
}

const STR = Type.scalar(ValueKind.STRING);
const BOOL = Type.scalar(ValueKind.BOOLEAN);
const LIST_STR = Type.scalar(ValueKind.LIST_STRING);
const LIST_ANY = Type.scalar(ValueKind.LIST_ANY);

/** `kind`, nullable. */
function nullable(kind: ValueKind): Type {
  return new Type({ kind, nullable: true });
}

/** A `Literal(...)` of `tags`. */
function literal(tags: readonly string[], options: { nullable?: boolean } = {}): Type {
  return new Type({ kind: ValueKind.STRING, tags: new Set(tags), nullable: options.nullable ?? false });
}

/** A record with a required int `count`. */
const COUNT_RECORD = new Type({
  kind: ValueKind.OBJECT,
  fields: new Map([["count", Type.scalar(ValueKind.INTEGER)]]),
  required: new Set(["count"]),
});

/** What a menu with nothing selected at first says, and what it says to an Enter that names no choice. */
const MENU_HELP = "(Type a choice or use arrow keys)";
const UNSELECTED = "Nothing is selected: type a choice, or move to one with the arrow keys";
/** What a question or an approval says to an Enter that came too soon to count. */
const TOO_SOON = "That was too soon: wait a second, then press Enter again";
/** What an approval that opened over an input box in use says to the keys meant for the box. */
const REFUSED = "Nothing is selected: move to a choice with the arrow keys";

/** A select as the screen shows it: its label, its choice titles and the marked one (-1 for none). */
type Picker = { label: string; titles: string[]; marked: number };

/** The active select, read off the screen. */
function frame(view: () => Screen): Picker {
  const rows = view().rows;
  const help = [" (Use arrow keys)", ` ${MENU_HELP}`];
  const head = rows.findLastIndex((row) => help.some((each) => row.endsWith(each)));
  assert.ok(head >= 0, `no select on the screen: ${JSON.stringify(rows)}`);
  const choices = rows.slice(head + 1);
  return {
    label: rows[head]!.slice(2).replace(/ \([^(]*arrow keys\)$/, ""),
    titles: choices.map((row) => row.slice(3)),
    marked: choices.findIndex((row) => row.startsWith(" » ")),
  };
}

/** Wait for the active select, move its marker to `title` and press ENTER. */
async function choose(input: FakeInput, view: () => Screen, title: string): Promise<void> {
  const { titles, marked } = await select(view);
  const target = titles.indexOf(title);
  assert.ok(target >= 0, `no choice ${title} in ${JSON.stringify(titles)}`);
  input.write((target > marked ? DOWN : UP).repeat(Math.abs(target - marked)) + ENTER);
}

/** Wait for the active select and return its frame. */
async function select(view: () => Screen): Promise<Picker> {
  await tick();
  return frame(view);
}

// test_prompt_preserves_required_false_enum_and_blank_text
async function aRequiredBoolLiteralAndStringAreAskedInOneTurn(): Promise<void> {
  const active: boolean[] = [];
  const { input, output, terminal, view, exitHooks } = setup({ onActive: (on) => active.push(on) });
  const answer = terminal.promptInputs(
    [
      decl("flag", BOOL, { required: true }),
      decl("mode", literal(["slow", "fast"]), { required: true }),
      decl("note", STR, { required: true }),
    ],
    {},
  );
  await tick();
  assert.deepEqual(view().rows, ["? flag (bool) * (y/N)"]);
  input.write("n");
  const mode = await select(view);
  assert.deepEqual(mode, { label: "mode (Literal(fast, slow)) *", titles: ["fast", "slow"], marked: -1 });
  // Enter alone picks nothing.
  input.write(ENTER);
  await tick();
  assert.equal(view().rows.at(-1), UNSELECTED);
  input.write("slow" + ENTER);
  input.write(ENTER);
  assert.deepEqual(await answer, { flag: false, mode: "slow", note: "" });
  assert.deepEqual(view().rows, ["? flag (bool) * No", "? mode (Literal(fast, slow)) * slow", "? note (str) *"]);
  assert.deepEqual(active, [true, false]);
  assertRestored(input, output, exitHooks);
}

async function aRequiredBoolConfirmsWithYOrNAtOnceAndEnterSaysNo(): Promise<void> {
  const cases: [string, boolean, string][] = [
    ["xy", true, "Yes"],
    ["Y", true, "Yes"],
    ["n", false, "No"],
    ["N", false, "No"],
    [ENTER, false, "No"],
    [PASTE_START + "y" + PASTE_END + ENTER, false, "No"],
  ];
  for (const [keys, expected, shown] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("ok", BOOL, { required: true })], {});
    await tick();
    assert.deepEqual(view().rows, ["? ok (bool) * (y/N)"]);
    input.write(keys);
    assert.deepEqual(await answer, { ok: expected }, keys);
    assert.deepEqual(view().rows, [`? ok (bool) * ${shown}`]);
  }
}

// test_structured_prompt_retries_nested_failure_and_returns_native_value
async function aListEditorShowsTheErrorUnderItAndStaysOpen(): Promise<void> {
  const { input, terminal, view } = setup();
  const rows = new Type({ kind: ValueKind.LIST_OBJECT, element: COUNT_RECORD });
  const answer = terminal.promptInputs([decl("rows", rows, { required: true })], {});
  const head = '? rows (list({"count":int})) * Enter a JSON array';
  input.write('[{"count": "bad"}]' + ENTER);
  await tick();
  assert.deepEqual(view().rows, [
    `${head} [{"count": "bad"}]`,
    '$[0]["count"]: "bad" does not match declared type int',
  ]);
  input.write(LEFT);
  await tick();
  assert.deepEqual(view().rows, [`${head} [{"count": "bad"}]`]);
  input.write(CTRL_E + CTRL_U + '[{"count": 2}]' + ENTER);
  assert.deepEqual(await answer, { rows: [{ count: 2n }] });
  assert.deepEqual(view().rows, ['? rows (list({"count":int})) * [{"count": 2}]']);
}

// test_object_prompt_returns_native_value_and_json_instruction
async function anObjectEditorReturnsTheNativeObject(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("profile", COUNT_RECORD, { required: true })], {});
  await tick();
  assert.deepEqual(view().rows, ['? profile ({"count":int}) * Enter a JSON object']);
  input.write('{"count": 2}' + ENTER);
  assert.deepEqual(await answer, { profile: { count: 2n } });
}

// test_optional_structured_whitespace_is_validated_then_omitted,
// test_nonnullable_defaulted_open_blank_stays_direct_omission
async function anOptionalOrDefaultedDirectEditorOmitsOnABlank(): Promise<void> {
  const decls = [
    decl("items", LIST_STR),
    decl("value", STR, { hasDefault: true, default: "fallback" }),
    decl("list", LIST_ANY, { hasDefault: true, default: [1n] }),
  ];
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(decls, {});
  input.write("   " + ENTER + "   " + ENTER + "   " + ENTER);
  assert.deepEqual(await answer, {});
  assert.equal(view().rows.length, 3);
}

// test_required_structured_whitespace_is_rejected_then_retried
async function aRequiredListEditorRefusesABlank(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("items", LIST_STR, { required: true })], {});
  input.write("   " + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(1), ["Invalid JSON at line 1, column 4: Expecting value"]);
  input.write(CTRL_U + "[]" + ENTER);
  assert.deepEqual(await answer, { items: [] });
}

async function aScalarEditorChecksItsTextAsTheRunWouldAndStaysOpen(): Promise<void> {
  const cases: [Type, string, string, string][] = [
    [Type.scalar(ValueKind.INTEGER), "abc", '"abc" does not match declared type int', " 1_000 "],
    [Type.scalar(ValueKind.NUMBER), "1e999", "number is too large for a float", "inf"],
    [Type.scalar(ValueKind.DATE), "21/05/2026", '"21/05/2026" does not match declared type date: date must look like 2026-05-21', "2026-05-21"],
    [nullable(ValueKind.INTEGER), "", '"" does not match declared type int', "7"],
  ];
  for (const [type, bad, error, good] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("value", type, { required: true })], {});
    if (type.nullable) await choose(input, view, "Enter value");
    await tick();
    input.write(bad + ENTER);
    await tick();
    assert.deepEqual(view().rows.at(-1), error, bad);
    input.write(CTRL_E + CTRL_U + good + ENTER);
    // The text goes back as typed; the run reads it at START.
    assert.deepEqual(await answer, { value: good });
  }
}

// test_structured_prompt_cancellation_bypasses_validation
async function ctrlCInAListEditorReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.promptInputs(
    [decl("items", LIST_STR, { required: true }), decl("later", STR, { required: true })],
    {},
  );
  input.write("[" + CTRL_C);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["interrupt"]);
  assert.ok(!output.text.includes("later"));
  assertRestored(input, output, exitHooks);
}

// test_nullable_structured_enter_rejects_textual_null_then_returns_native
async function aNullableListOrObjectEditorRefusesATextualNull(): Promise<void> {
  const cases: [Type, string, unknown, string][] = [
    [nullable(ValueKind.LIST_ANY), "[null]", [null], "array"],
    [nullable(ValueKind.OBJECT), '{"value": null}', { value: null }, "object"],
  ];
  for (const [type, raw, expected, shape] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("items", type, { required: true })], {});
    const palette = await select(view);
    assert.deepEqual(palette.titles, ["Set null", "Enter value"]);
    assert.equal(palette.titles[palette.marked], "Enter value");
    input.write(ENTER + "null" + ENTER);
    await tick();
    assert.ok(view().rows.at(-2)!.endsWith(`Enter a JSON ${shape} null`), view().rows.at(-2));
    assert.equal(view().rows.at(-1), `Expected a JSON ${shape}`);
    input.write(CTRL_U + raw + ENTER);
    assert.deepEqual(await answer, { items: expected });
  }
}

// test_nullable_open_scalar_enter_preserves_literal_null
async function theTextNullInANullableStringEditorStaysAString(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("note", nullable(ValueKind.STRING))], {});
  const palette = await select(view);
  assert.deepEqual(palette, {
    label: "note (Optional(str)) [optional]",
    titles: ["↩ Omit input", "Set null", "Enter value"],
    marked: 0,
  });
  await choose(input, view, "Enter value");
  input.write("null" + ENTER);
  assert.deepEqual(await answer, { note: "null" });
  assert.deepEqual(view().rows, [
    "? note (Optional(str)) [optional] Enter value",
    "? note (Optional(str)) [optional] null",
  ]);
}

const NULLABLE_OPEN = [nullable(ValueKind.STRING), nullable(ValueKind.LIST_ANY), nullable(ValueKind.OBJECT)];

// test_nullable_open_prompt_cancellation_at_action, test_nullable_open_prompt_cancellation_in_editor
async function cancellingAtThePaletteOrItsEditorReturnsNull(): Promise<void> {
  for (const type of NULLABLE_OPEN) {
    const atPalette = setup();
    const first = atPalette.terminal.promptInputs([decl("value", type)], {});
    atPalette.input.write(CTRL_C);
    assert.equal(await first, null);
    const inEditor = setup();
    const second = inEditor.terminal.promptInputs([decl("value", type)], {});
    await choose(inEditor.input, inEditor.view, "Enter value");
    await tick();
    inEditor.input.end();
    assert.equal(await second, null);
  }
}

// test_nullable_open_blank_can_return_to_omit, test_nullable_open_blank_can_return_to_set_null,
// test_nullable_open_blank_can_reenter_real_value,
// test_prompt_returns_optional_whitespace_to_palette_then_omits
async function anOptionalBlankInThePaletteEditorReturnsToAFreshPalette(): Promise<void> {
  const answers: [Type, string, unknown][] = [
    [nullable(ValueKind.STRING), "ready", "ready"],
    [nullable(ValueKind.LIST_ANY), "[1]", [1n]],
    [nullable(ValueKind.OBJECT), "{}", {}],
  ];
  for (const [type, raw, value] of answers) {
    for (const [then, expected] of [
      ["↩ Omit input", {}],
      ["Set null", { value: null }],
      ["Enter value", { value }],
    ] as const) {
      const { input, terminal, view } = setup();
      const answer = terminal.promptInputs([decl("value", type)], {});
      await choose(input, view, "Enter value");
      input.write("   " + ENTER);
      const palette = await select(view);
      assert.deepEqual(palette.titles, ["↩ Omit input", "Set null", "Enter value"]);
      assert.equal(palette.marked, 0);
      await choose(input, view, then);
      if (then === "Enter value") input.write(raw + ENTER);
      assert.deepEqual(await answer, expected);
    }
  }
}

// test_nullable_open_set_null_does_not_open_editor
async function setNullInThePaletteOpensNoEditor(): Promise<void> {
  const cases: [Type, boolean][] = [
    ...NULLABLE_OPEN.map((type): [Type, boolean] => [type, false]),
    [nullable(ValueKind.STRING), true],
  ];
  for (const [type, required] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("value", type, { required })], {});
    await choose(input, view, "Set null");
    assert.deepEqual(await answer, { value: null });
    assert.equal(view().rows.length, 1);
    assert.ok(view().rows[0]!.endsWith(" Set null"));
  }
}

// test_required_nullable_scalar_editor_preserves_blank
async function aRequiredNullableStringEditorKeepsABlank(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("value", nullable(ValueKind.STRING), { required: true })], {});
  const palette = await select(view);
  assert.deepEqual(palette.titles, ["Set null", "Enter value"]);
  assert.equal(palette.marked, 1);
  input.write(ENTER + ENTER);
  assert.deepEqual(await answer, { value: "" });
}

// test_required_nullable_structured_editor_retries_blank
async function aRequiredNullableListEditorRefusesABlank(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("value", nullable(ValueKind.LIST_ANY), { required: true })], {});
  input.write(ENTER + " " + ENTER);
  await tick();
  assert.equal(view().rows.at(-1), "Invalid JSON at line 1, column 2: Expecting value");
  input.write(CTRL_U + "[]" + ENTER);
  assert.deepEqual(await answer, { value: [] });
}

/** A required string, an optional date, a defaulted int and a required Literal. */
function labelDecls(): Parameter[] {
  return [
    decl("topic", STR, { required: true }),
    decl("as_of", nullable(ValueKind.DATE)),
    decl("window", Type.scalar(ValueKind.INTEGER), { hasDefault: true, default: 30n }),
    decl("mode", literal(["fast", "slow"]), { required: true }),
  ];
}

// test_prompt_labels_carry_marks
async function promptLabelsCarryTheTypeAndTheMark(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(labelDecls(), {});
  input.write("ACME" + ENTER + ENTER + ENTER);
  await choose(input, view, "fast");
  assert.deepEqual(await answer, { topic: "ACME", mode: "fast" });
  assert.deepEqual(view().rows, [
    "? topic (str) * ACME",
    "? as_of (Optional(date)) [optional] e.g. 2026-05-21 ↩ Omit input",
    "? window (int) [default: 30]",
    "? mode (Literal(fast, slow)) * fast",
  ]);
}

// test_prompt_skips_already_supplied, test_gather_treats_present_falsey_values_as_supplied_without_questionary
async function suppliedInputsAreSkippedAndNothingMissingDrawsNothing(): Promise<void> {
  const active: boolean[] = [];
  const { output, terminal } = setup({ onActive: (on) => active.push(on) });
  const supplied = { topic: "x", as_of: "2026-01-01", window: 5n, mode: "fast" };
  assert.deepEqual(await terminal.promptInputs(labelDecls(), supplied), {});
  const falsey = [
    decl("none", nullable(ValueKind.STRING), { required: true }),
    decl("false", BOOL, { required: true }),
    decl("zero", Type.scalar(ValueKind.INTEGER), { required: true }),
    decl("blank", STR, { required: true }),
  ];
  assert.deepEqual(await terminal.promptInputs(falsey, { none: null, false: false, zero: 0n, blank: "" }), {});
  assert.equal(output.text, "");
  assert.deepEqual(active, []);
  // Only the missing input is asked.
  const { input, terminal: other, view } = setup();
  const answer = other.promptInputs(labelDecls(), { topic: "x", window: 5n, mode: "fast" });
  input.write(ENTER);
  assert.deepEqual(await answer, {});
  assert.deepEqual(view().rows, ["? as_of (Optional(date)) [optional] e.g. 2026-05-21 ↩ Omit input"]);
}

// test_prompt_accepting_omission_preserves_start_owned_defaults (the prompt half; START applying
// the defaults is the run's)
async function anInboxInputIsNeverAsked(): Promise<void> {
  const { output, terminal } = setup();
  const inbox = decl("messages", inboxType(STR), { required: true });
  assert.deepEqual(await terminal.promptInputs([inbox], {}), {});
  assert.equal(output.text, "");
}

async function acceptingEveryPreselectionOmitsEachInput(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(
    [
      decl("items", LIST_STR, { hasDefault: true, default: ["a", "b"] }),
      decl("mode", literal(["z", "a"]), { hasDefault: true, default: "z" }),
      decl("flag", nullable(ValueKind.BOOLEAN)),
    ],
    {},
  );
  await tick();
  assert.ok(view().rows[0]!.startsWith("? items (list(str)) [default: "), view().rows[0]);
  assert.ok(view().rows[0]!.endsWith(" Enter a JSON array"), view().rows[0]);
  input.write(ENTER);
  const mode = await select(view);
  assert.deepEqual(mode.titles, ["↩ Use declared default", "Set value: a", "Set value: z"]);
  assert.equal(mode.marked, 0);
  input.write(ENTER);
  const flag = await select(view);
  assert.deepEqual(flag.titles, ["↩ Omit input", "Set null", "true", "false"]);
  assert.equal(flag.marked, 0);
  input.write(ENTER);
  assert.deepEqual(await answer, {});
}

// test_prompt_collects_false_enum_and_text_overrides
async function optionalSelectsAndADefaultedStringCollectAnswers(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(
    [
      decl("flag", nullable(ValueKind.BOOLEAN)),
      decl("mode", literal(["fast", "slow"]), { hasDefault: true, default: "fast" }),
      decl("note", STR, { hasDefault: true, default: "original" }),
    ],
    {},
  );
  await choose(input, view, "false");
  await choose(input, view, "Set value: slow");
  await tick();
  assert.deepEqual(view().rows.at(-1), "? note (str) [default: original]");
  input.write("replacement" + ENTER);
  assert.deepEqual(await answer, { flag: false, mode: "slow", note: "replacement" });
}

// test_finite_prompt_set_null_gathers_present_none
async function setNullInAFiniteSelectGivesAPresentNull(): Promise<void> {
  const cases: [Type, boolean][] = [
    [nullable(ValueKind.BOOLEAN), false],
    [nullable(ValueKind.BOOLEAN), true],
    [literal(["fast", "null"], { nullable: true }), false],
    [literal(["fast", "null"], { nullable: true }), true],
    [Type.scalar(ValueKind.NONE), true],
    [nullable(ValueKind.NONE), false],
  ];
  for (const [type, required] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("value", type, { required })], {});
    await choose(input, view, "Set null");
    assert.deepEqual(await answer, { value: null });
    assert.equal(view().rows.length, 1);
  }
}

// test_null_only_prompt_offers_controls_but_no_value_editor
async function aNullOnlyInputOffersControlsAndNoEditor(): Promise<void> {
  const cases: [Parameter, string[]][] = [
    [decl("nothing", Type.scalar(ValueKind.NONE), { required: true }), ["Set null"]],
    [decl("optional_nothing", nullable(ValueKind.NONE)), ["↩ Omit input", "Set null"]],
    [
      decl("default_nothing", nullable(ValueKind.NONE), { hasDefault: true, default: null }),
      ["↩ Use declared default", "Set null"],
    ],
  ];
  for (const [parameter, titles] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([parameter], {});
    const palette = await select(view);
    assert.deepEqual(palette.titles, titles);
    assert.equal(palette.marked, 0);
    await choose(input, view, "Set null");
    assert.deepEqual(await answer, { [parameter.name]: null });
  }
}

// test_nullable_finite_prompt_omission_stays_absent
async function omissionInANullableFiniteSelectLeavesTheKeyAbsent(): Promise<void> {
  const parameters = [
    decl("flag", nullable(ValueKind.BOOLEAN), { hasDefault: true, default: true }),
    decl("mode", literal(["fast", "null"], { nullable: true }), { hasDefault: true, default: "fast" }),
    decl("nothing", nullable(ValueKind.NONE), { hasDefault: true, default: null }),
  ];
  for (const parameter of parameters) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([parameter], {});
    await choose(input, view, "↩ Use declared default");
    assert.deepEqual(await answer, {});
  }
}

// test_nullable_literal_distinguishes_null_tag_from_set_null
async function aLiteralTagNamedNullStaysTheString(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(
    [decl("mode", literal(["null", "other"], { nullable: true }), { hasDefault: true, default: "other" })],
    {},
  );
  const palette = await select(view);
  assert.deepEqual(palette.titles, ["↩ Use declared default", "Set null", "Set value: null", "Set value: other"]);
  await choose(input, view, "Set value: null");
  assert.deepEqual(await answer, { mode: "null" });
}

// test_nonnullable_finite_default_does_not_offer_set_null
async function aNonNullableBoolOrLiteralOffersNoSetNull(): Promise<void> {
  const cases: [Parameter, string[]][] = [
    [decl("flag", BOOL, { hasDefault: true, default: true }), ["↩ Use declared default", "true", "false"]],
    [
      decl("mode", literal(["fast", "slow"]), { hasDefault: true, default: "fast" }),
      ["↩ Use declared default", "Set value: fast", "Set value: slow"],
    ],
  ];
  for (const [parameter, titles] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([parameter], {});
    const palette = await select(view);
    assert.deepEqual(palette.titles, titles);
    assert.equal(palette.marked, 0);
    input.write(ENTER);
    assert.deepEqual(await answer, {});
  }
}

// test_required_null_capable_prompt_preserves_safe_default
async function aRequiredNullCapableSelectPreselectsASafeChoice(): Promise<void> {
  const cases: [Parameter, unknown, string][] = [
    [decl("flag", nullable(ValueKind.BOOLEAN), { required: true }), false, "false"],
    [decl("nothing", Type.scalar(ValueKind.NONE), { required: true }), null, "Set null"],
  ];
  for (const [parameter, expected, title] of cases) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([parameter], {});
    const palette = await select(view);
    assert.equal(palette.titles[palette.marked], title);
    input.write(ENTER);
    assert.deepEqual(await answer, { [parameter.name]: expected });
  }
}

async function aRequiredLiteralThatMayBeNullPreselectsNothing(): Promise<void> {
  for (const [keys, value] of [["alpha", "alpha"], ["null", "null"], ["set null", null], [DOWN, null]] as const) {
    const { input, terminal, view } = setup();
    const mode = literal(["null", "alpha"], { nullable: true });
    const answer = terminal.promptInputs([decl("mode", mode, { required: true })], {});
    const { titles, marked } = await select(view);
    assert.deepEqual([titles, marked], [["Set null", "Set value: alpha", "Set value: null"], -1]);
    input.write(keys + ENTER);
    assert.deepEqual(await answer, { mode: value });
  }
}

// test_prompt_distinguishes_literal_values_from_omission_labels
async function aLiteralTagThatLooksLikeAControlIsAValue(): Promise<void> {
  const collision = "↩ Use declared default";
  const { input, terminal, view } = setup({ columns: 120 });
  const answer = terminal.promptInputs(
    [decl("mode", literal([collision, "ordinary"]), { hasDefault: true, default: "ordinary" })],
    {},
  );
  const palette = await select(view);
  assert.deepEqual(palette.titles, [collision, "Set value: ordinary", `Set value: ${collision}`]);
  await choose(input, view, `Set value: ${collision}`);
  assert.deepEqual(await answer, { mode: collision });
  for (const [line, value] of [["Set null", null], ["Set value: Set null", "Set null"], ["plain", "plain"]] as const) {
    const { terminal } = piped(`${line}\n`);
    const mode = decl("mode", literal(["Set null", "plain"], { nullable: true }), { required: true });
    assert.deepEqual(await terminal.promptInputs([mode], {}), { mode: value }, line);
  }
}

async function literalTagsAreSortedByCodePoint(): Promise<void> {
  const { input, terminal, view } = setup();
  // UTF-16 order would put the astral U+1F600 (a surrogate pair) before U+FF5E.
  const answer = terminal.promptInputs([decl("mode", literal(["😀", "～", "b", "a"]), { required: true })], {});
  const palette = await select(view);
  assert.deepEqual(palette.titles, ["a", "b", "～", "😀"]);
  input.write(DOWN + ENTER);
  assert.deepEqual(await answer, { mode: "a" });
}

// test_prompt_distinguishes_cancellation_from_omission
async function ctrlCInABoolSelectReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const { input, terminal } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.promptInputs([decl("flag", nullable(ValueKind.BOOLEAN))], {});
  input.write(CTRL_C);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["interrupt"]);
}

// test_prompt_leaves_explicit_null_defaults_omitted_for_every_widget_kind
async function explicitNullDefaultsAreOmittedByThePreselection(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs(
    [
      decl("maybe", nullable(ValueKind.INTEGER), { hasDefault: true, default: null }),
      decl("flag", nullable(ValueKind.BOOLEAN), { hasDefault: true, default: null }),
      decl("mode", literal(["fast", "slow"], { nullable: true }), { hasDefault: true, default: null }),
    ],
    {},
  );
  input.write(ENTER + ENTER + ENTER);
  assert.deepEqual(await answer, {});
  assert.deepEqual(view().rows, [
    "? maybe (Optional(int)) [default: null] ↩ Use declared default",
    "? flag (Optional(bool)) [default: null] ↩ Use declared default",
    "? mode (Optional(Literal(fast, slow))) [default: null] ↩ Use declared default",
  ]);
}

// test_any_prompt_uses_the_scalar_text_editor_without_set_null, test_optional_any_prompt_offers_set_null
async function anAnyInputIsFreeTextThatStaysText(): Promise<void> {
  for (const required of [true, false]) {
    const { input, terminal, view } = setup();
    const answer = terminal.promptInputs([decl("value", Type.scalar(ValueKind.ANY), { required })], {});
    await tick();
    assert.deepEqual(view().rows, [`? value (Any) ${required ? "*" : "[optional]"}`]);
    input.write("3" + ENTER);
    assert.deepEqual(await answer, { value: "3" });
  }
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("value", nullable(ValueKind.ANY))], {});
  const palette = await select(view);
  assert.deepEqual(palette.titles, ["↩ Omit input", "Set null", "Enter value"]);
  await choose(input, view, "Set null");
  assert.deepEqual(await answer, { value: null });
}

async function anUntypedInputIsFreeText(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.promptInputs([decl("name", undefined, { required: true }), decl("other")], {});
  input.write(" raw " + ENTER + "  " + ENTER);
  assert.deepEqual(await answer, { name: " raw " });
  assert.deepEqual(view().rows, ["? name *  raw", "? other [optional]"]);
}

async function theEndOfInputInAConfirmReturnsNull(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.promptInputs([decl("ok", BOOL, { required: true })], {});
  await tick();
  input.end();
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["eof"]);
  assertRestored(input, output, exitHooks);
}

async function ctrlDInAConfirmIsTheEndOfInput(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.promptInputs([decl("ok", BOOL, { required: true })], {});
  input.write("x" + CTRL_D);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["eof"]);
  assertRestored(input, output, exitHooks);
}

async function ctrlQInterruptsAConfirm(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.promptInputs([decl("ok", BOOL, { required: true })], {});
  input.write(CTRL_Q);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["interrupt"]);
  assertRestored(input, output, exitHooks);
}

async function ctrlQInterruptsASelectButNotATextEditor(): Promise<void> {
  const stops: string[] = [];
  const { input, terminal, view } = setup({ onStop: (reason) => stops.push(reason) });
  const text = terminal.askText("Name:");
  input.write("a" + CTRL_Q + "b" + ENTER);
  assert.equal(await text, "ab");
  const answer = terminal.promptInputs([decl("flag", nullable(ValueKind.BOOLEAN))], {});
  await select(view);
  input.write(CTRL_Q);
  assert.equal(await answer, null);
  assert.deepEqual(stops, ["interrupt"]);
  assert.deepEqual(input.rawCalls, [true, false, true, false]);
}

// Blank is Unicode whitespace: U+0085 is blank, U+FEFF is not.
async function anOptionalStringBlankIsUnicodeWhitespace(): Promise<void> {
  const { input, terminal } = setup();
  const answer = terminal.promptInputs([decl("kept", STR), decl("omitted", STR)], {});
  input.write("\uFEFF" + ENTER + "\x85 " + ENTER);
  assert.deepEqual(await answer, { kept: "\uFEFF" });
}

async function aClosedTerminalPromptsNothing(): Promise<void> {
  const { output, terminal } = setup();
  terminal.close();
  assert.equal(await terminal.promptInputs([decl("topic", STR, { required: true })], {}), null);
  assert.equal(output.text, "");
}

async function aFailingOutputFailsTheCall(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup({ throwOn: 2 });
  await assert.rejects(
    terminal.promptInputs([decl("topic", STR, { required: true })], {}),
    (error) => error === output.failure,
  );
  assertRestored(input, output, exitHooks, false);
}

// The `askUser` scenarios: an `ask_user` request's questions rendered and answered on the
// terminal, model options offered as a choice, and the terminal restored after each.

/** An `ask_user` request: `fields` over the absent ones (null). */
function request(fields: Partial<AskUserRequest>): AskUserRequest {
  return { question: "", options: null, questions: null, answerSchema: null, title: null, nodeId: null, ...fields };
}

/** An `ask_user` call's context over `signal` (a fresh, never-aborted one by default). */
function toolContext(signal: AbortSignal = new AbortController().signal): ToolContext {
  return new ToolContext({
    callId: "run-1/ask",
    attempt: 1,
    toolName: "ask_user",
    runId: "run-1",
    node: "ask",
    context: undefined,
    signal,
  });
}

/**
 * What `promise` threw, or `{ resolved }` when it resolved. The rejection is handled at once, so a
 * call that is checked later never counts as unhandled.
 */
function thrown(promise: Promise<unknown>): Promise<unknown> {
  return promise.then(
    (resolved) => ({ resolved }),
    (error: unknown) => error,
  );
}

/** `error` is a `TerminalStopped` for `reason`. */
function assertStopped(error: unknown, reason: "interrupt" | "eof" | "closed"): void {
  assert.ok(error instanceof TerminalStopped, `not a TerminalStopped: ${String(error)}`);
  assert.equal(error.reason, reason);
}

/** A `Question i of N` rule as the screen shows it, `columns` wide. */
function rule(title: string, columns = 80): string {
  return `${title} ${"─".repeat(columns - Array.from(title).length - 1)}`;
}

const OTHER = "✎ Other (write your own)";
const CHECKBOX_HELP = "(Type a choice or use arrow keys, <space> to select)";

// test_multi_select_assembly, test_structured_prompt_metadata_reaches_handler_unchanged
async function aQuestionSetShowsThePanelAndARulePerQuestion(): Promise<void> {
  const active: boolean[] = [];
  const { input, output, terminal, view, exitHooks } = setup({ columns: 120, onActive: (on) => active.push(on) });
  const answer = terminal.askUser(
    request({
      question: "Complete the review",
      questions: parseQuestions([
        { question: "Choose areas", header: "Areas", options: [{ label: "API" }, { label: "UI" }], multi_select: true },
        { question: "Notes?", header: "Notes" },
      ]),
      answerSchema: [
        { name: "Areas", type: "list[str]" },
        { name: "Notes", type: "str" },
      ],
      title: "Release review",
      nodeId: "review/approval",
    }),
    toolContext(),
  );
  await tick();
  const panel = [
    "╭────────────── human input ──────────────╮",
    "│ Your input is needed for Release review │",
    "│ Complete the review                     │",
    "│                                         │",
    "│ 2 questions to answer.                  │",
    "╰─────────────────────────────────────────╯",
  ];
  assert.deepEqual(view().rows, [
    ...panel,
    "",
    rule("Question 1 of 2 · Areas", 120),
    `? Choose areas ${CHECKBOX_HELP}`,
    "   ○ API",
    "   ○ UI",
    `   ○ ${OTHER}`,
    "   ○ None of these",
  ]);
  input.write(DOWN + SPACE + DOWN + SPACE);
  await tick();
  assert.deepEqual(view().rows.slice(-4, -1), ["   ● API", " » ● UI", `   ○ ${OTHER}`]);
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(panel.length), [
    "",
    rule("Question 1 of 2 · Areas", 120),
    "? Choose areas done (2 selections)",
    "",
    rule("Question 2 of 2 · Notes", 120),
    "? Notes?",
  ]);
  input.write("ship it" + ENTER);
  assert.deepEqual(await answer, { Areas: ["API", "UI"], Notes: "ship it" });
  assert.deepEqual(view().rows.slice(-1), ["? Notes? ship it"]);
  assert.deepEqual(active, [true, false]);
  assertRestored(input, output, exitHooks);
}

// test_single_select_assembly
async function aSingleSelectShowsDescriptionsAndReturnsTheBareLabel(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askUser(
    request({
      questions: parseQuestions([
        {
          question: "Which framework?",
          header: "Framework",
          options: [{ label: "React", description: "A UI library" }, { label: "Vue" }],
        },
      ]),
      nodeId: "pick/framework",
    }),
    toolContext(),
  );
  await tick();
  assert.deepEqual(view().rows, [
    "╭────────────── human input ──────────────╮",
    "│ Your input is needed for pick/framework │",
    "│                                         │",
    "│ 1 question to answer.                   │",
    "╰─────────────────────────────────────────╯",
    "",
    rule("Question 1 of 1 · Framework"),
    `? Which framework? ${MENU_HELP}`,
    "   ○ React  —  A UI library",
    "   ○ Vue",
    `   ○ ${OTHER}`,
  ]);
  input.write(DOWN + DOWN + DOWN + DOWN + ENTER);
  assert.deepEqual(await answer, { Framework: "React" });
  assert.deepEqual(view().rows.slice(-1), ["? Which framework? React  —  A UI library"]);
}

async function otherAndTextQuestionsFillARecordKeyedByHeader(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askUser(
    request({
      questions: [
        { question: "Why?", header: "__proto__", options: [], multiSelect: false },
        { question: "Pick", header: "", options: [{ label: "A", description: "" }], multiSelect: false },
        { question: "Anything else?", header: "Extra", options: [], multiSelect: false },
      ],
    }),
    toolContext(),
  );
  await tick();
  assert.deepEqual(view().rows.slice(0, 2), [
    "╭─────────── human input ────────────╮",
    "│ Your input is needed for this step │",
  ]);
  assert.deepEqual(view().rows.slice(-1), ["? Why?"]);
  input.write("because" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-5), [
    "",
    rule("Question 2 of 3"),
    `? Pick ${MENU_HELP}`,
    "   ○ A",
    `   ○ ${OTHER}`,
  ]);
  input.write("other" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-2), [`? Pick ${OTHER}`, "✎ Your answer"]);
  input.write("mine" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["? Anything else?"]);
  input.write(ENTER);
  const record = (await answer) as Record<string, unknown>;
  assert.deepEqual(Object.entries(record), [
    ["__proto__", "because"],
    ["", "mine"],
    ["Extra", ""],
  ]);
  assert.equal(Object.getPrototypeOf(record), Object.prototype);
  assert.deepEqual(view().rows.slice(5), [
    "",
    rule("Question 1 of 3 · __proto__"),
    "? Why? because",
    "",
    rule("Question 2 of 3"),
    `? Pick ${OTHER}`,
    "✎ Your answer mine",
    "",
    rule("Question 3 of 3 · Extra"),
    "? Anything else?",
  ]);
}

/** The context of an `ask` whose answer must fit `type`. */
function typed(type: Type): ToolContext {
  return answering(toolContext(), type);
}

/** `type`, an `object` record whose fields, all required, are `fields`. */
function record(fields: Readonly<Record<string, Type>>): Type {
  return new Type({ kind: ValueKind.OBJECT, fields: new Map(Object.entries(fields)), required: new Set(Object.keys(fields)) });
}

const INT = Type.scalar(ValueKind.INTEGER);

async function aLiteralAnswerIsAChoiceAmongItsTags(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = terminal.askUser(request({ question: "Approve?" }), typed(literal(["revise", "approve"])));
  await tick();
  assert.deepEqual(view().rows, [`? Approve? ${MENU_HELP}`, "   approve", "   revise"]);
  input.write("yes" + ENTER);
  await tick();
  assert.deepEqual(view().rows, ["? Approve? yes", "   approve", "   revise", UNSELECTED]);
  input.write(CTRL_U + "revise" + ENTER);
  assert.equal(await answer, "revise");
  assert.deepEqual(view().rows, ["? Approve? revise"]);
  assertRestored(input, output, exitHooks);
}

async function anEnterAloneNeverAnswersALiteral(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ now: () => clock });
  const asked = request({ question: "Approve?" });
  const approval = typed(literal(["revise", "approve"]));
  input.write(ENTER);
  let answer = terminal.askUser(asked, approval);
  await tick();
  assert.deepEqual(view().rows, [`? Approve? ${MENU_HELP}`, "   approve", "   revise", UNSELECTED]);
  clock += 1000;
  input.write(ENTER);
  await tick();
  assert.equal(view().rows.at(-1), UNSELECTED);
  input.write(UP + ENTER);
  assert.equal(await answer, "revise");
  // Typed ahead, a tag is selected, for an Enter pressed once it shows.
  input.write("approve" + ENTER);
  answer = terminal.askUser(asked, approval);
  await tick();
  assert.deepEqual(view().rows.slice(-4), ["? Approve? approve", " » approve", "   revise", TOO_SOON]);
  clock += 1000;
  input.write(ENTER);
  assert.equal(await answer, "approve");
}

async function aTypedAnswerThatDoesntFitShowsWhyAndIsAskedForAgain(): Promise<void> {
  const small = new Type({ kind: ValueKind.INTEGER, bounds: [1n, 5n] });
  for (const [type, label, wrong, error, right, value] of [
    [INT, "(int)", "five", '"five" does not match declared type int', "5", 5n],
    [small, "(int(1..5))", "9", "9 is outside inclusive int bounds (1, 5)", " 3 ", 3n],
    [Type.scalar(ValueKind.NUMBER), "(float)", "", '"" does not match declared type float', "2.5", 2.5],
    [BOOL, "(bool) yes or no", "maybe", '"maybe" does not match declared type bool', "yes", true],
    [
      Type.scalar(ValueKind.DATE),
      "(date) e.g. 2026-05-21",
      "May 21",
      '"May 21" does not match declared type date: date must look like 2026-05-21',
      "2026-05-21",
      "2026-05-21",
    ],
    [LIST_STR, "(list(str)) Enter a JSON array", "a", "Invalid JSON at line 1, column 1: Expecting value", '["a"]', ["a"]],
    [
      COUNT_RECORD,
      '({"count":int}) Enter a JSON object',
      "{}",
      '$["count"]: record missing required fields: ["count"]',
      '{"count": 2}',
      { count: 2n },
    ],
  ] as const) {
    const { input, terminal, view } = setup();
    const answer = terminal.askUser(request({ question: "Q?" }), typed(type));
    input.write(wrong + ENTER);
    await tick();
    assert.deepEqual(view().rows, [`? Q? ${label} ${wrong}`.trimEnd(), error]);
    input.write(CTRL_U + right + ENTER);
    assert.deepEqual(await answer, value);
    // Answered, it shows no hint of what to enter.
    assert.deepEqual(view().rows, [`? Q? ${label.replace(/ Enter a JSON .*/, "")} ${right}`.trimEnd()]);
  }
}

async function aTextAnswerIsAskedForAsAnUntypedOneIs(): Promise<void> {
  for (const type of [STR, Type.scalar(ValueKind.ANY)]) {
    const { input, terminal, view } = setup();
    const answer = terminal.askUser(request({ question: "Q?" }), typed(type));
    input.write("5" + ENTER);
    assert.equal(await answer, "5");
    assert.deepEqual(view().rows, ["? Q? 5"]);
  }
}

async function eachQuestionsAnswerIsCheckedAgainstItsField(): Promise<void> {
  const { input, terminal, view } = setup();
  const rows = async (count: number) => (await tick(), view().rows.slice(-count));
  const trip = record({
    city: STR,
    pace: literal(["slow", "fast"], { nullable: true }),
    back: nullable(ValueKind.DATE),
  });
  const questions = parseQuestions([
    { question: "Where?", header: "city" },
    { question: "Pace?", header: "pace" },
    { question: "Back on?", header: "back" },
    { question: "Extra?", header: "extra" },
  ]);
  const answer = terminal.askUser(request({ questions }), typed(trip));
  input.write("Rome" + ENTER);
  assert.deepEqual(await rows(4), [`? Pace? ${MENU_HELP}`, "   fast", "   slow", "   Set null"]);
  input.write(UP + ENTER);
  assert.deepEqual(await rows(1), ["? Back on? (Optional(date)) e.g. 2026-05-21 or blank for null"]);
  input.write("soon" + ENTER);
  assert.deepEqual(await rows(1), ['"soon" does not match declared type date: date must look like 2026-05-21']);
  input.write(CTRL_U + ENTER);
  // A question the type has no field for is asked as an untyped one is.
  assert.deepEqual(await rows(1), ["? Extra?"]);
  input.write("no" + ENTER);
  assert.deepEqual(await answer, { city: "Rome", pace: null, back: null, extra: "no" });
}

async function anOptionOrAnOwnAnswerThatDoesntFitItsFieldIsAskedForAgain(): Promise<void> {
  const { input, terminal, view } = setup();
  const rows = async (count: number) => (await tick(), view().rows.slice(-count));
  const stay = record({ nights: INT, rooms: new Type({ kind: ValueKind.LIST_INTEGER, element: INT }) });
  const questions = parseQuestions([
    { question: "Nights?", header: "nights", options: [{ label: "2" }, { label: "a week" }] },
    { question: "Rooms?", header: "rooms", options: [{ label: "1" }, { label: "2" }], multi_select: true },
  ]);
  const answer = terminal.askUser(request({ questions }), typed(stay));
  const nights = [`? Nights? ${MENU_HELP}`, "   ○ 2", "   ○ a week", `   ○ ${OTHER}`];
  input.write("a" + ENTER);
  assert.deepEqual(await rows(6), ["? Nights? a week", '"a week" does not match declared type int', ...nights]);
  input.write(UP + ENTER + "ten" + ENTER);
  const refused = [`? Nights? ${OTHER}`, "✎ Your answer ten", '"ten" does not match declared type int'];
  assert.deepEqual(await rows(7), [...refused, ...nights]);
  input.write("2" + ENTER);
  await tick();
  const rooms = "1" + ENTER + "2" + ENTER + "other" + ENTER + ENTER;
  input.write(rooms + "3x" + ENTER);
  assert.ok((await rows(6))[0]!.startsWith('"3x" does not match declared type int'), view().rows.join("\n"));
  input.write(rooms + "3" + ENTER);
  assert.deepEqual(await answer, { nights: 2n, rooms: [1n, 2n, 3n] });
}

async function aQuestionsTypeSaysWhetherItTakesSeveralOptions(): Promise<void> {
  const options = [{ label: "red" }, { label: "blue" }];
  const any = Type.scalar(ValueKind.ANY);
  const list = new Type({ kind: ValueKind.LIST_STRING, element: STR, nullable: true });
  for (const [multi_select, type, keys, line, value] of [
    // Each was asked again for ever: a text for a list, and a list for a text.
    [false, LIST_STR, "blue" + ENTER + ENTER, "blue", ["blue"]],
    [true, STR, "blue" + ENTER, "blue", "blue"],
    // Without a type, the question says.
    [true, any, "red" + ENTER + "blue" + ENTER + ENTER, "red,blue", ["red", "blue"]],
    [false, any, "blue" + ENTER, "red,blue", "blue"],
    [true, list, "set null" + ENTER + ENTER, "set null", null],
  ] as const) {
    const questions = parseQuestions([{ question: "Which?", header: "h", options, multi_select }]);
    const at = setup();
    const answer = at.terminal.askUser(request({ questions }), typed(record({ h: type })));
    at.input.write(keys);
    assert.deepEqual(await answer, { h: value });
    const { terminal } = piped(`${line.replace("set", "Set")}\n`);
    const own = type === any && !multi_select ? line : value;
    assert.deepEqual(await terminal.askUser(request({ questions }), typed(record({ h: type }))), { h: own });
  }
}

async function anOptionNamedAsTheRowForNullIsItsText(): Promise<void> {
  const options = [{ label: "Set null" }, { label: "x" }];
  const questions = parseQuestions([{ question: "Q?", header: "q", options }]);
  const row = "Set null (leave empty)";
  const tags = literal(["Set null", "x"], { nullable: true });
  for (const [asked, type, at] of [
    [questions, STR.replace({ nullable: true }), ["   ○ Set null", "   ○ x", `   ○ ${row}`, `   ○ ${OTHER}`]],
    [parseQuestions([{ question: "Q?", header: "q" }]), tags, ["   Set null", "   x", `   ${row}`]],
  ] as const) {
    const ask = (terminal: Terminal) => terminal.askUser(request({ questions: asked }), typed(record({ q: type })));
    for (const [keys, line, value] of [["set null", "Set null", "Set null"], ["set null (", row, null], [DOWN.repeat(3), "3", null]] as const) {
      const { input, terminal, view } = setup();
      const answer = ask(terminal);
      await tick();
      assert.deepEqual(view().rows.slice(-at.length), at);
      input.write(keys + ENTER);
      assert.deepEqual(await answer, { q: value }, keys);
      assert.deepEqual(await ask(piped(`${line}\n`).terminal), { q: value }, line);
    }
  }
  // What is written under Other is the text it is.
  const { input, terminal } = setup();
  const nullable = record({ q: STR.replace({ nullable: true }) });
  const own = parseQuestions([{ question: "Q?", header: "q", options: [{ label: "x" }] }]);
  const answer = terminal.askUser(request({ questions: own }), typed(nullable));
  input.write("other" + ENTER + "Set null" + ENTER);
  assert.deepEqual(await answer, { q: "Set null" });
}

async function noneOfTheOptionsIsAnEmptyList(): Promise<void> {
  const questions = parseQuestions([{ question: "Rooms?", header: "r", options: [{ label: "one" }] }]);
  const type = typed(record({ r: new Type({ kind: ValueKind.LIST_INTEGER, element: INT, nullable: true }) }));
  const { input, terminal, view } = setup();
  const answer = terminal.askUser(request({ questions }), type);
  await tick();
  assert.deepEqual(view().rows.slice(-4), ["   ○ one", "   ○ Set null", `   ○ ${OTHER}`, "   ○ None of these"]);
  input.write("none" + ENTER + ENTER);
  assert.deepEqual(await answer, { r: [] });
  for (const line of ["None of these", "3"]) {
    const { output, terminal } = piped(`${line}\n`);
    assert.deepEqual(await terminal.askUser(request({ questions }), type), { r: [] });
    assert.ok(output.text.includes("\n  1. one\n  2. Set null\n  3. None of these\nOptions by"), output.text);
  }
}

const SIZES = [{ question: "Size?", header: "size" }, { question: "Count?", header: "count" }];
/** Records of a small size and of a big one, and one with a field that SIZES doesn't ask for. */
const SIZE_UNION = new Type({
  kind: ValueKind.OBJECT,
  members: [
    record({ size: literal(["small"]), count: literal(["one"]) }),
    record({ size: literal(["big"]), count: literal(["two"]) }),
    record({ size: literal(["none"]), count: literal(["three"]), why: STR }),
  ],
});
const pay = (kind: string, ref: Type) => record({ kind: literal([kind]), amount: INT, ref });
/** Payments whose `ref` is a text in one record and a bool in the other, and one without. */
const PAY_UNION = new Type({
  kind: ValueKind.OBJECT,
  members: [pay("refund", STR), pay("swap", BOOL), record({ kind: literal(["none"]) })],
});
const payForm = (...headers: string[]) => parseQuestions(headers.map((header) => ({ question: `${header}?`, header })));

async function aFormsAnswersThatFitNoRecordOfAUnionAreAskedForAgain(): Promise<void> {
  const { input, terminal, view } = setup();
  // Asked before its record is known, a field whose types differ is a text.
  const questions = payForm("ref", "kind", "amount");
  const answer = terminal.askUser(request({ questions }), typed(PAY_UNION));
  input.write("yes" + ENTER + "swap" + ENTER + "5" + ENTER);
  await tick();
  await tick();
  const rows = view().rows;
  assert.deepEqual(rows.slice(-3), ["", rule("Question 1 of 3 · ref"), "? ref?"]);
  assert.equal(rows.at(-4), `These answers don't go together: "yes" does not match declared type bool`);
  input.write("A1" + ENTER + "refund" + ENTER + "5" + ENTER);
  assert.deepEqual(await answer, { ref: "A1", kind: "refund", amount: 5n });

  // Where no record has the form's fields, no answer fits: the node says so, rather than a form without end.
  const { terminal: odd } = piped("a\nb\n");
  const both = new Type({ kind: ValueKind.OBJECT, members: [record({ a: STR }), record({ b: STR })] });
  const given = await odd.askUser(request({ questions: parseQuestions(SIZES) }), typed(both));
  assert.deepEqual(given, { size: "a", count: "b" });
}

async function eachAnswerOfAFormNarrowsTheRecordsOfItsUnion(): Promise<void> {
  const { input, terminal, view } = setup();
  const sized = terminal.askUser(request({ questions: parseQuestions(SIZES) }), typed(SIZE_UNION));
  await tick();
  // The third record has a field that the form doesn't ask for.
  assert.deepEqual(view().rows.slice(-3), [`? Size? ${MENU_HELP}`, "   big", "   small"]);
  input.write("small" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-2), [`? Count? ${MENU_HELP}`, "   one"]);
  input.write("one" + ENTER);
  assert.deepEqual(await sized, { size: "small", count: "one" });
  for (const [line, value] of [["refund", "yes"], ["swap", true]] as const) {
    const { terminal } = piped(`${line}\n5\nyes\n`);
    const paid = await terminal.askUser(request({ questions: payForm("kind", "amount", "ref") }), typed(PAY_UNION));
    assert.deepEqual(paid, { kind: line, amount: 5n, ref: value });
  }
  // A null that no record takes there leaves them all.
  const loose = (kind: string, n: Type) =>
    new Type({ kind: ValueKind.OBJECT, fields: new Map([["kind", literal([kind])], ["n", n]]), required: new Set(["kind"]) });
  const union = new Type({ kind: ValueKind.OBJECT, members: [loose("a", INT), loose("b", INT)] });
  const { terminal: odd, output } = piped("\na\n");
  await assert.rejects(odd.askUser(request({ questions: payForm("n", "kind") }), typed(union)));
  assert.ok(output.text.includes("These answers don't go together: "), output.text);
}

async function aMessageIsAskedForByItsName(): Promise<void> {
  const message = builtinType("Message")!;
  const { input, terminal, view } = setup();
  const answer = terminal.askUser(request({ question: "Q?" }), typed(message));
  await tick();
  assert.deepEqual(view().rows, ["? Q? (Message) Enter a JSON object"]);
  input.write('{"role": "user", "parts": [{"type": "text", "text": "hi"}]}' + ENTER);
  assert.equal(((await answer) as { role: string }).role, "user");
  const list = terminal.promptInputs([decl("log", new Type({ kind: ValueKind.LIST_OBJECT, element: message }))], {});
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["? log (list(Message)) [optional] Enter a JSON array"]);
  input.write(ENTER);
  assert.deepEqual(await list, {});
}

async function optionsOfAFieldThatMayBeNullOfferNull(): Promise<void> {
  const questions = parseQuestions([{ question: "Nights?", header: "n", options: [{ label: "2" }, { label: "4" }] }]);
  const type = typed(record({ n: nullable(ValueKind.INTEGER) }));
  const { input, terminal, view } = setup();
  const ask = (): Promise<unknown> => terminal.askUser(request({ questions }), type);
  let answer = ask();
  await tick();
  assert.deepEqual(view().rows.slice(-4), ["   ○ 2", "   ○ 4", "   ○ Set null", `   ○ ${OTHER}`]);
  input.write("set null" + ENTER);
  assert.deepEqual(await answer, { n: null });
  answer = ask();
  input.write("other" + ENTER + "7" + ENTER);
  assert.deepEqual(await answer, { n: 7n });
  for (const [line, value] of [["Set null", null], ["4", 4n], ["3", 3n]] as const) {
    const { output, terminal } = piped(`${line}\n`);
    assert.deepEqual(await terminal.askUser(request({ questions }), type), { n: value });
    assert.ok(output.text.endsWith("\n  2\n  4\n  Set null\nAn option's text, or your own answer: \n"), output.text);
  }
}

async function anOwnAnswerToARecordIsJson(): Promise<void> {
  const questions = parseQuestions([{ question: "Who?", header: "who", options: [{ label: "me" }] }]);
  const { input, terminal } = setup();
  const answer = terminal.askUser(request({ questions }), typed(record({ who: COUNT_RECORD })));
  input.write("me" + ENTER + "other" + ENTER + '{"count": 2}' + ENTER);
  assert.deepEqual(await answer, { who: { count: 2n } });
}

async function eachQuestionsAnswerIsCheckedAgainstADictsValues(): Promise<void> {
  const { input, terminal } = setup();
  const questions = parseQuestions([{ question: "Tea?", header: "tea" }, { question: "Milk?", header: "milk" }]);
  const answer = terminal.askUser(request({ questions }), typed(new Type({ kind: ValueKind.OBJECT, element: INT })));
  input.write("x" + BACKSPACE + "2" + ENTER + "x" + ENTER + BACKSPACE + "3" + ENTER);
  assert.deepEqual(await answer, { tea: 2n, milk: 3n });
}

async function aPipedLineAnswersATypedAsk(): Promise<void> {
  const tags = literal(["revise", "approve"]);
  for (const [type, line, value] of [
    [tags, "approve ", "approve"],
    [tags, "2", "revise"],
    [INT, "5", 5n],
    [BOOL, "yes", true],
    [LIST_STR, '["a"]', ["a"]],
    [LIST_STR, '["a",\t"b"]', ["a", "b"]],
  ] as const) {
    const { terminal } = piped(`${line}\nnext\n`);
    assert.deepEqual(await terminal.askUser(request({ question: "Q?" }), typed(type)), value);
    assert.equal(await terminal.askUser(request({ question: "And?" }), toolContext()), "next");
  }
  const questions = parseQuestions([
    { question: "Nights?", header: "nights", options: [{ label: "2" }, { label: "4" }, { label: "6" }] },
    { question: "Rooms?", header: "rooms", options: [{ label: "4" }], multi_select: true },
  ]);
  const type = record({ nights: INT, rooms: new Type({ kind: ValueKind.LIST_INTEGER, element: INT }) });
  // Options that are numbers have none of their own: `3` is 3, not the third.
  const { terminal } = piped("3\n4, 1\n2\n10\n");
  assert.deepEqual(await terminal.askUser(request({ questions }), typed(type)), { nights: 3n, rooms: [4n, 1n] });
  assert.equal(await terminal.askUser(request({ question: "Q?", options: ["8", "6"] }), typed(INT)), 2n);
  assert.equal(await terminal.askUser(request({ question: "Q?" }), typed(literal(["2", "10"]))), "10");
}

async function aPipedLineThatDoesntFitStopsWithTheQuestionOpen(): Promise<void> {
  const nights = { question: "Nights?", header: "n", options: [{ label: "2" }] };
  const choices = "Q?\n  1. approve\n  2. revise\nA choice's text or number: \n";
  for (const [asked, type, line, drawn] of [
    [{ question: "Q?" }, literal(["revise", "approve"]), "Approve", `${choices}That line isn't a choice's text or number\n`],
    [{ question: "Q?" }, literal(["2", "4", "6"]), "3", "A choice's text: \nThat line isn't a choice's text\n"],
    [{ question: "Q?" }, INT, "five", 'Q? (int) \n"five" does not match declared type int\n'],
    [{ question: "Q?" }, LIST_STR, "a", "Enter a JSON array \nInvalid JSON at line 1, column 1: Expecting value\n"],
    [{ questions: parseQuestions([nights]) }, record({ n: INT }), "ten", 'own answer: \n"ten" does not match declared type int\n'],
    [
      { questions: parseQuestions([{ ...nights, multi_select: true }]) },
      record({ n: new Type({ kind: ValueKind.LIST_INTEGER, element: INT }) }),
      "2, ten",
      'by commas: \n"ten" does not match declared type int\n',
    ],
    [{ question: "Q?" }, INT, `5${DOWN}`, "(int) \nThat line holds a key that isn't text\n"],
    // Two answers that fit their questions, but no record of the union together.
    [{ questions: payForm("ref", "kind", "amount") }, PAY_UNION, "yes\nswap\n5\nA1", `These answers don't go together: "yes" does not match declared type bool\n`],
  ] as const) {
    // The line after the wrong one would fit.
    const { output, terminal, stops } = piped(`${line}\n5\n`);
    assertStopped(await thrown(terminal.askUser(request(asked), typed(type))), "eof");
    assert.ok(output.text.endsWith(drawn), output.text);
    assert.deepEqual(stops, ["eof"]);
    assertStopped(await thrown(terminal.askUser(request({ question: "And?" }), toolContext())), "closed");
  }
}

async function aCheckboxTicksWhatIsTypedOrMovedToAndReturnsChoiceOrder(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 120 });
  const ask = (...labels: string[]): Promise<unknown> => {
    const options = labels.map((label) => ({ label }));
    const questions = parseQuestions([{ question: "Pick", header: "P", options, multi_select: true }]);
    return terminal.askUser(request({ questions }), toolContext());
  };
  const none = "None of these";
  const rows = async (): Promise<string[]> => (await tick(), view().rows.slice(-5));

  let answer = ask("API", "UI");
  // Space ticks what is moved to, and unticks it.
  input.write(SPACE + DOWN + SPACE);
  assert.deepEqual(await rows(), [`? Pick ${CHECKBOX_HELP}`, " » ● API", "   ○ UI", `   ○ ${OTHER}`, `   ○ ${none}`]);
  input.write(SPACE + UP + UP);
  assert.deepEqual((await rows()).slice(1), ["   ○ API", "   ○ UI", ` » ○ ${OTHER}`, `   ○ ${none}`]);
  // Letters move to the choice they begin, and Enter ticks it; `a` and `i` are letters too.
  input.write("u");
  assert.deepEqual(await rows(), ["? Pick u", "   ○ API", " » ○ UI", `   ○ ${OTHER}`, `   ○ ${none}`]);
  input.write("i" + ENTER + "other" + SPACE);
  assert.deepEqual(await rows(), [`? Pick ${CHECKBOX_HELP}`, "   ○ API", "   ● UI", ` » ● ${OTHER}`, `   ○ ${none}`]);
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-2), ["? Pick done (2 selections)", "✎ Your answer"]);
  input.write("mine" + ENTER);
  assert.deepEqual(await answer, { P: ["UI", "mine"] });

  // Picked in reverse, the answer still follows the choice order, Other's text in its place.
  answer = ask("API", "UI");
  input.write(UP + UP + SPACE + DOWN + DOWN + SPACE + ENTER + "typed" + ENTER);
  assert.deepEqual(await answer, { P: ["API", "typed"] });

  // A space is a letter while an option goes on with it.
  answer = ask("no", "no wine");
  input.write("no wine" + ENTER + ENTER);
  assert.deepEqual(await answer, { P: ["no wine"] });
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["? Pick [no wine]"]);
}

async function aCheckboxNeverAnswersWithWhatIsntTicked(): Promise<void> {
  const { input, terminal, view } = setup();
  const ask = (): Promise<unknown> => {
    const options = [{ label: "Cheese" }, { label: "Olives" }];
    const questions = parseQuestions([{ question: "Extras?", header: "x", options, multi_select: true }]);
    return terminal.askUser(request({ questions }), toolContext());
  };
  const last = async (): Promise<string> => (await tick(), view().rows.at(-1)!);
  const unticked = "Nothing is ticked: type a choice, or tick one with <space>";
  let answer = ask();
  // However often Enter comes, letters that begin no option aren't an answer, nor is none.
  input.write("mauve" + ENTER + ENTER + ENTER);
  assert.equal(await last(), UNSELECTED);
  input.write(CTRL_U + ENTER + ENTER + ENTER);
  assert.equal(await last(), unticked);
  input.write(DOWN + ENTER + ENTER);
  assert.equal(await last(), unticked);
  // None has a row of its own.
  input.write("none" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), ["   ○ Cheese", "   ○ Olives", `   ○ ${OTHER}`, " » ● None of these"]);
  input.write(ENTER);
  assert.deepEqual(await answer, { x: [] });
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["? Extras? [None of these]"]);

  // It goes with no other, whichever is ticked last.
  answer = ask();
  input.write("cheese" + ENTER + "olives" + ENTER + "none" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), ["   ○ Cheese", "   ○ Olives", `   ○ ${OTHER}`, " » ● None of these"]);
  input.write("cheese" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-4), [" » ● Cheese", "   ○ Olives", `   ○ ${OTHER}`, "   ○ None of these"]);
  input.write(ENTER);
  assert.deepEqual(await answer, { x: ["Cheese"] });

  // An option of that name is an option, and the row has another.
  for (const [keys, value] of [["none of these" + ENTER, ["None of these"]], [UP + SPACE, []]] as const) {
    const options = [{ label: "None of these" }];
    const questions = parseQuestions([{ question: "Which?", header: "x", options, multi_select: true }]);
    const answer = terminal.askUser(request({ questions }), toolContext());
    input.write(keys);
    assert.equal(await last(), `   ○ None of these (leave empty)`.replace("   ○", value.length === 0 ? " » ●" : "   ○"));
    input.write(ENTER);
    assert.deepEqual(await answer, { x: value });
  }
}

async function ctrlQInterruptsACheckbox(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = thrown(
    terminal.askUser(
      request({
        questions: [{ question: "Pick", header: "P", options: [{ label: "A", description: "" }], multiSelect: true }],
      }),
      toolContext(),
    ),
  );
  await tick();
  input.write(CTRL_Q);
  assertStopped(await answer, "interrupt");
  assert.deepEqual(stops, ["interrupt"]);
  assertRestored(input, output, exitHooks);
}

// test_prompt_request_offers_model_options_as_a_choice, test_ask_user_options_reach_the_prompt_request
async function optionsAreOneSelectWithOtherAndNoPanel(): Promise<void> {
  const { input, output, terminal, view } = setup();
  let answer = terminal.askUser(request({ question: "Which?", options: ["A", "B"] }), toolContext());
  await tick();
  assert.deepEqual(view().rows, [`? Which? ${MENU_HELP}`, "   ○ A", "   ○ B", `   ○ ${OTHER}`]);
  input.write(DOWN + DOWN + ENTER);
  assert.equal(await answer, "B");
  assert.deepEqual(view().rows, ["? Which? B"]);
  answer = terminal.askUser(request({ question: "Which?", options: ["A", "B"] }), toolContext());
  input.write(UP + ENTER + "C" + ENTER);
  assert.equal(await answer, "C");
  assert.deepEqual(view().rows, ["? Which? B", `? Which? ${OTHER}`, "✎ Your answer C"]);
  assert.ok(!output.text.includes("human input"));
  assert.ok(!output.text.includes("Question"));
}

async function anOptionIsTypedOrMovedToAndAnEnterAlonePicksNone(): Promise<void> {
  const options = ["red", "blue", "Blue green", "Grey"];
  const menu = (head: string, marked: number, ...after: string[]): string[] => [
    `? Which? ${head}`,
    ...[...options, OTHER].map((title, i) => (i === marked ? ` » ● ${title}` : `   ○ ${title}`)),
    ...after,
  ];
  const { input, terminal, view } = setup();
  const rows = async (): Promise<string[]> => (await tick(), view().rows);
  const answer = terminal.askUser(request({ question: "Which?", options }), toolContext());
  input.write(ENTER);
  assert.deepEqual(await rows(), menu(MENU_HELP, -1, UNSELECTED));
  // Letters that begin several options, or none, select nothing.
  input.write("b");
  assert.deepEqual(await rows(), menu("b", -1));
  input.write("lue g");
  assert.deepEqual(await rows(), menu("blue g", 2));
  input.write("old" + ENTER);
  assert.deepEqual(await rows(), menu("blue gold", -1, UNSELECTED));
  input.write(BACKSPACE.repeat(3));
  assert.deepEqual(await rows(), menu("blue g", 2));
  input.write(CTRL_U);
  assert.deepEqual(await rows(), menu(MENU_HELP, -1));
  input.write("blue g");
  await tick();
  // An arrow key moves from there, and the letters start over.
  input.write(DOWN);
  assert.deepEqual(await rows(), menu(MENU_HELP, 3));
  input.write(SPACE + ENTER);
  assert.equal(await answer, "Grey");

  for (const [keys, picked, among] of [
    ["blue" + ENTER, "blue"],
    ["GREY" + ENTER, "Grey"],
    ["r" + ENTER, "red"],
    ["j" + CTRL_U + "red" + ENTER, "red"],
    [UP + UP + ENTER, "Grey"],
    ["other" + ENTER + "mauve" + ENTER, "mauve"],
    // A pasted word is no choice, and the one typed before it isn't either.
    ["blue" + PASTE_START + "gold" + PASTE_END + ENTER + "red" + ENTER, "red"],
    // A whole option goes before those it begins, and one in the same case before another.
    ["yes" + ENTER, "Yes", ["Yes, later", "Yes"]],
    ["a" + ENTER, "a", ["A", "a"]],
    // A number isn't the start of a longer one.
    ["1" + ENTER + CTRL_U + "20" + ENTER, "20", ["10", "20"]],
    ["1" + ENTER + CTRL_U + "2.5" + ENTER, "2.5", ["1.5", "2.5"]],
    ["1" + ENTER + CTRL_U + "2," + ENTER, "2,000", ["1,000", "2,000"]],
    ["1" + ENTER, "1 night", ["10 nights", "1 night"]],
    ["1" + ENTER, "1. One", ["1. One", "2. Two"]],
    ["room 1" + ENTER + "2" + ENTER, "Room 12", ["Room 12", "Suite"]],
    // Two options alike but for the spaces around them are told apart by an arrow key only.
    ["yes" + ENTER + DOWN + ENTER, " yes", [" yes", "yes "]],
  ] as [string, string, string[]?][]) {
    const { input, terminal } = setup();
    const asked = request({ question: "Which?", options: among ?? options });
    const answer = terminal.askUser(asked, toolContext());
    input.write(keys);
    assert.equal(await answer, picked, JSON.stringify(keys));
  }
}

/** The times a key held down comes again, `count` times every `ms` from `from` on. */
const held = (from: number, ms: number, count: number) => Array.from({ length: count }, (_, i) => from + i * ms);

async function anEnterCountsOnceAQuestionHasBeenOnTheScreen(): Promise<void> {
  const options = [{ label: "red" }, { label: "blue" }];
  const questions = parseQuestions([{ question: "Which?", header: "x", options, multi_select: true }]);
  const cases: [Partial<AskUserRequest>, string, string, unknown][] = [
    [{ question: "Name?" }, "Ann", "? Name? Ann", "Ann"],
    [{ question: "Which?", options: ["red", "blue"] }, "blue", " » ● blue", "blue"],
    [{ questions }, "blue" + SPACE, " » ● blue", { x: ["blue"] }],
  ];
  // The times of the Enters, and whether the last one answers.
  const enters: [number[], boolean][] = [
    // Pressed ahead, or pressed once and too soon.
    [[0, 0], false],
    [[749], false],
    [[750], true],
    // Held since the last question: it comes again after 0.66 seconds, then 10 times a second.
    [[0, ...Array.from({ length: 50 }, (_, i) => 660 + i * 100)], false],
    // Held since a press that came too soon itself.
    [[300, ...Array.from({ length: 50 }, (_, i) => 960 + i * 100)], false],
    [[300, ...Array.from({ length: 50 }, (_, i) => 800 + i * 30)], false],
    // Let go and pressed again.
    [[660, 760, 1009], false],
    [[660, 760, 1010], true],
    // Tapped every 0.3 seconds.
    [[0, 300, 600], false],
    [[0, 300, 600, 900], true],
    [[500, 800], true],
    // Tapped slowly, the second may be the first one held.
    [[500, 1100], false],
    [[500, 1100, 1700], true],
    // Held, with the keys kept back once: for 0.3 seconds, and for as long as a first repeat takes.
    [[300, ...held(800, 33, 30), ...held(2090, 33, 30)], false],
    [[300, ...held(800, 33, 30), ...held(2357, 33, 30)], false],
    // After it, only a pause says that the key was let go.
    [[...held(660, 100, 5), 1809], false],
    [[...held(660, 100, 5), 1810], true],
    // Tapped twice, quickly, and again.
    [[0, 150, 400], false],
    [[300, 450, 900], true],
    [[0, 150, 650, 800, 1300], true],
  ];
  for (const [asked, keys, shown, answer] of cases) {
    for (const [times, counts] of enters) {
      let clock = 0;
      const { input, terminal, view } = setup({ now: () => clock });
      // What is typed ahead stays, to be read and changed.
      input.write(keys);
      const asking = terminal.askUser(request(asked), toolContext());
      let answered = false;
      void asking.then(() => (answered = true));
      await tick();
      for (const at of times) {
        assert.equal(answered, false, `${keys} before ${at}`);
        clock = at;
        input.write(ENTER);
        await tick();
      }
      await tick();
      assert.equal(answered, counts, `${keys} at ${times}`);
      if (!counts) {
        assert.ok(view().rows.includes(shown), view().rows.join("\n"));
        assert.equal(view().rows.at(-1), TOO_SOON);
        assert.ok(!view().rows.some((row) => row.startsWith("Nothing is")), view().rows.join("\n"));
        clock += 750;
        input.write(ENTER);
      }
      assert.deepEqual(await asking, answer);
      assert.ok(!view().rows.includes(TOO_SOON));
    }
  }
  // With nothing selected or ticked an Enter can't answer, so it says what to do at once.
  const unticked = "Nothing is ticked: type a choice, or tick one with <space>";
  for (const [asked, keys, hint] of [
    [{ question: "Which?", options: ["red", "blue"] }, "", UNSELECTED],
    [{ question: "Which?", options: ["red", "blue"] }, "mauve", UNSELECTED],
    [{ questions }, "", unticked],
    [{ questions }, "mauve", UNSELECTED],
    [{ questions }, DOWN, unticked],
  ] as [Partial<AskUserRequest>, string, string][]) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const asking = terminal.askUser(request(asked), toolContext());
    input.write(keys + ENTER);
    await tick();
    assert.equal(view().rows.at(-1), hint, keys);
    // A choice named after it needs its own Enter, pressed once the question was read.
    input.write(CTRL_U + "blue" + ENTER);
    await tick();
    assert.equal(view().rows.at(-1), TOO_SOON, keys);
    clock += 750;
    input.write(ENTER);
    await tick();
    // In a list that one ticks it, and the next submits.
    clock += 750;
    input.write(ENTER);
    assert.deepEqual(await asking, "questions" in asked ? { x: ["blue"] } : "blue");
  }
  // A key that isn't Enter doesn't make an Enter count sooner, and is never dropped.
  let clock = 0;
  const { input, terminal, view } = setup({ now: () => clock });
  const asking = terminal.askUser(request({ question: "Name?" }), toolContext());
  input.write("Bo" + ENTER);
  await tick();
  clock += 100;
  input.write("b");
  await tick();
  // The hint goes with the next key.
  assert.deepEqual(view().rows, ["? Name? Bob"]);
  input.write(ENTER);
  await tick();
  assert.deepEqual(view().rows, ["? Name? Bob", TOO_SOON]);
  clock += 750;
  // Then an Enter alone is an empty text.
  input.write(CTRL_U + ENTER);
  assert.equal(await asking, "");
}

async function anEnterAfterAnotherKeyIsPressed(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ now: () => clock });
  const at = async (ms: number, keys: string): Promise<void> => {
    clock = ms;
    input.write(keys);
    await tick();
  };
  // Held until another key is typed, so the next Enter needn't wait for a pause.
  const name = terminal.askUser(request({ question: "Name?" }), toolContext());
  await at(0, "Bo");
  for (const ms of [600, 630, 660, 690, 720]) await at(ms, ENTER);
  await at(740, "b");
  await at(745, ENTER);
  assert.deepEqual(view().rows, ["? Name? Bob", TOO_SOON]);
  await at(748, "!");
  await at(750, ENTER);
  assert.equal(await name, "Bob!");
  // An approval waits its whole time after each Enter that came too soon, whatever came since.
  clock = 0;
  const answer = terminal.approve(approval());
  await tick();
  await at(600, ENTER);
  await at(800, DOWN);
  await at(1349, ENTER);
  assert.deepEqual(view().rows.slice(-2), [" » Reject", TOO_SOON]);
  await at(2000, UP);
  await at(2099, ENTER);
  await at(2849, ENTER);
  assert.equal(await answer, "Approve");
}

async function theEnterThatTicksAChoiceDoesntSubmitTheList(): Promise<void> {
  const options = [{ label: "red" }, { label: "blue" }];
  const questions = parseQuestions([{ question: "Which?", header: "x", options, multi_select: true }]);
  for (const [times, ticked] of [
    // Held: on a keyboard that waits for 0.5 seconds, on one that waits for 0.3, and for a press at once.
    [held(500, 33, 60), true],
    [held(300, 33, 60), true],
    [[0], true],
    [[749], true],
    [[750], false],
    // Pressed again after the hint.
    [[300, 600], false],
  ] as [number[], boolean][]) {
    let clock = 0;
    const { input, terminal, view } = setup({ now: () => clock });
    const asking = terminal.askUser(request({ questions }), toolContext());
    let answered = false;
    void asking.then(() => (answered = true));
    await tick();
    clock = 5000;
    input.write("blue" + ENTER);
    await tick();
    assert.equal(view().rows.at(-3), " » ● blue");
    for (const ms of times) {
      assert.equal(answered, false, `${times.slice(0, 3)} before ${ms}`);
      clock = 5000 + ms;
      input.write(ENTER);
      await tick();
    }
    await tick();
    assert.equal(answered, !ticked, `${times.slice(0, 3)}`);
    if (ticked) {
      assert.deepEqual([view().rows.at(-4), view().rows.at(-1)], [" » ● blue", TOO_SOON]);
      clock += 750;
      input.write(ENTER);
    }
    assert.deepEqual(await asking, { x: ["blue"] });
  }
  // The next choice needn't wait, nor does an Enter after another key.
  let clock = 0;
  const { input, terminal } = setup({ now: () => clock });
  const asking = terminal.askUser(request({ questions }), toolContext());
  await tick();
  clock = 5000;
  input.write("blue" + ENTER + "red" + ENTER + DOWN + ENTER);
  assert.deepEqual(await asking, { x: ["red", "blue"] });
}

async function aClockSetBackHoldsNoEnterBack(): Promise<void> {
  const dateNow = Date.now;
  let back = 0;
  Date.now = () => dateNow() - back;
  try {
    const input = new FakeInput();
    const terminal = new Terminal({ input, output: new FakeOutput() });
    const answer = terminal.askUser(request({ question: "Name?" }), toolContext());
    await tick();
    back = 3_600_000;
    await new Promise((resolve) => setTimeout(resolve, 800));
    input.write("Ann" + ENTER);
    await tick();
    back = 0;
    input.write("!" + ENTER);
    assert.equal(await answer, "Ann");
  } finally {
    Date.now = dateNow;
  }
}

async function eachQuestionOfASetNeedsItsOwnTimeOnTheScreen(): Promise<void> {
  let clock = 0;
  const { input, terminal, view } = setup({ now: () => clock });
  const questions = parseQuestions([
    { question: "Pick", header: "p", options: [{ label: "A" }] },
    { question: "Name?", header: "n" },
    { question: "Why?", header: "w" },
  ]);
  const asking = terminal.askUser(request({ questions }), toolContext());
  const last = async (): Promise<string> => (await tick(), await tick(), view().rows.at(-1)!);
  await tick();
  clock += 750;
  // The Enter that takes Other is no Enter on the text it asks for, nor is that one on the next question.
  const asks = async (question: string): Promise<void> => {
    assert.equal(await last(), TOO_SOON);
    assert.equal(view().rows.at(-2), question);
  };
  input.write("other" + ENTER + "mine" + ENTER);
  await asks("✎ Your answer mine");
  clock += 750;
  input.write(ENTER + ENTER);
  await asks("? Name?");
  clock += 750;
  input.write("Ann" + ENTER);
  assert.equal(await last(), "? Why?");
  clock += 750;
  input.write(ENTER);
  assert.deepEqual(await asking, { p: "mine", n: "Ann", w: "" });
}

async function anAskShowsControlCharactersInsteadOfSendingThem(): Promise<void> {
  const { input, output, terminal } = setup();
  const osc52 = "\x1b]52;c;aGk=\x07";
  const link = "A\x1b]8;;https://x.example\x1b\\";
  const answer = terminal.askUser(
    request({
      question: `Prompt${osc52}\r\nSecond line`,
      questions: parseQuestions([
        { question: "Pick\x9b2J one", header: "H\x1b[1A", options: [{ label: link, description: "d\x7f" }] },
      ]),
      title: `Title${osc52}`,
    }),
    toolContext(),
  );
  input.write(DOWN + ENTER);
  // The answer keeps the label and the header as the request wrote them.
  assert.deepEqual(await answer, { "H\x1b[1A": link });
  const text = terminal.askUser(request({ question: "Name\x1b]0;owned\x07?" }), toolContext());
  input.write(ENTER);
  assert.equal(await text, "");
  for (const sent of ["\x1b]", "\x07", "\x9b", "\x7f", "\x1b\\", "H\x1b[1A"]) {
    assert.ok(!output.text.includes(sent), JSON.stringify(sent));
  }
  const shown = [
    "Title^[]52;c;aGk=^G",
    "Prompt^[]52;c;aGk=^G",
    "H^[[1A",
    "Pick\uFFFD2J one",
    "A^[]8;;https://x.example^[\\",
    "d^?",
    "Name^[]0;owned^G?",
  ];
  for (const each of shown) {
    assert.ok(output.text.includes(each), JSON.stringify(each));
  }
  // A `\r\n` in the text is a line break.
  assert.ok(!output.text.includes("^M"));
}

async function aChoiceShowsControlCharactersAndAnswersTheChoiceAsGiven(): Promise<void> {
  const { input, output, terminal } = setup();
  const model = "gpt\x1b]52;c;aGk=\x07-x";
  const answer = terminal.askChoice("Model:", ["plain", model]);
  input.write(DOWN + ENTER);
  assert.equal(await answer, model);
  assert.ok(!output.text.includes("\x1b]52"), JSON.stringify(output.text));
  assert.ok(output.text.includes("gpt^[]52;c;aGk=^G-x"), JSON.stringify(output.text));
}

async function aPlainAskIsATextPrompt(): Promise<void> {
  const { input, terminal, view } = setup();
  let answer = terminal.askUser(request({ question: "Name?", options: [], questions: [] }), toolContext());
  input.write(ENTER);
  assert.equal(await answer, "");
  answer = terminal.askUser(request({ nodeId: "ask/name" }), toolContext());
  input.write("Ann" + ENTER);
  assert.equal(await answer, "Ann");
  answer = terminal.askUser(request({}), toolContext());
  input.write(ENTER);
  assert.equal(await answer, "");
  assert.deepEqual(view().rows, ["? Name?", "? input for ask/name Ann", "? input for null"]);
}

// test_stop_event_wakes_active_prompt_and_discards_its_late_answer,
// test_stop_event_set_before_prompt_completion_discards_late_answer
async function anAbortedAskUserThrowsTheReasonAndLeavesLaterKeysBuffered(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const controller = new AbortController();
  const reason = new Error("stopped");
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext(controller.signal)));
  input.write("ear");
  await tick();
  controller.abort(reason);
  assert.equal(await answer, reason);
  assertRestored(input, output, exitHooks);
  input.write("late" + ENTER);
  await tick();
  assert.equal(await terminal.askText("Next:"), "late");
  assert.deepEqual(stops, []);
}

// test_stop_event_wakes_queued_waiter_without_serving_prompt
async function aQueuedAskUserWhoseSignalAbortsNeverDraws(): Promise<void> {
  const { input, output, terminal } = setup();
  const controller = new AbortController();
  const reason = new Error("stopped");
  const first = terminal.askUser(request({ question: "First?" }), toolContext());
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext(controller.signal)));
  await tick();
  controller.abort(reason);
  assert.equal(await queued, reason);
  input.write("1" + ENTER);
  assert.equal(await first, "1");
  assert.ok(!output.text.includes("Queued"));
  await assert.rejects(
    terminal.askUser(request({ question: "Again?" }), toolContext(controller.signal)),
    (error) => error === reason,
  );
  assert.ok(!output.text.includes("Again"));
}

async function aQuestionSetAbortedMidwayDiscardsThePartialRecord(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const controller = new AbortController();
  const reason = new Error("stopped");
  const answer = thrown(
    terminal.askUser(
      request({
        questions: [
          { question: "A?", header: "a", options: [], multiSelect: false },
          { question: "B?", header: "b", options: [], multiSelect: false },
        ],
      }),
      toolContext(controller.signal),
    ),
  );
  input.write("x" + ENTER);
  await tick();
  assert.deepEqual(view().rows.slice(-1), ["? B?"]);
  controller.abort(reason);
  assert.equal(await answer, reason);
  assertRestored(input, output, exitHooks);
}

// test_non_eof_failure_after_a_stop_is_still_discarded
async function aFailingWriteAfterAnAbortStillThrowsTheReason(): Promise<void> {
  // Write 1 sets the modes, write 2 draws the frame; after the abort, write 3 collapses the frame
  // and write 4 restores the modes.
  for (const throwOn of [3, 4]) {
    const { input, output, terminal, exitHooks } = setup({ throwOn });
    const controller = new AbortController();
    const reason = new Error("stopped");
    const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext(controller.signal)));
    await tick();
    controller.abort(reason);
    assert.equal(await answer, reason, `write ${throwOn}`);
    assert.equal(output.writes, 4);
    assertRestored(input, output, exitHooks, false);
  }
}

async function aFailingOutputFailsAQuestionSet(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup({ throwOn: 1 });
  const answer = terminal.askUser(
    request({ questions: [{ question: "A?", header: "a", options: [], multiSelect: false }] }),
    toolContext(),
  );
  await assert.rejects(answer, (error) => error === output.failure);
  assertRestored(input, output, exitHooks);
}

// test_ctrl_c_during_active_prompt_preserves_keyboard_interrupt_and_joins,
// test_cancel_all_wakes_queued_waiters_and_rejects_later_prompt
async function ctrlCThrowsTheReasonOnStopAbortedAndRefusesQueuedCalls(): Promise<void> {
  const stops: string[] = [];
  const controller = new AbortController();
  const reason = new Error("stopped");
  const { input, output, terminal, view, exitHooks } = setup({
    onStop: (stop) => {
      stops.push(stop);
      controller.abort(reason);
    },
  });
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext(controller.signal)));
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext(controller.signal)));
  const plain = thrown(terminal.askUser(request({ question: "Plain?" }), toolContext()));
  await tick();
  input.write(CTRL_C);
  assert.equal(await answer, reason);
  assert.equal(await queued, reason);
  assertStopped(await plain, "closed");
  assert.deepEqual(stops, ["interrupt"]);
  assert.deepEqual(view().rows, ["? Name?"]);
  assertRestored(input, output, exitHooks);
  assert.equal(await thrown(terminal.askUser(request({ question: "Later?" }), toolContext(controller.signal))), reason);
  assertStopped(await thrown(terminal.askUser(request({ question: "Later?" }), toolContext())), "closed");
  assert.deepEqual(view().rows, ["? Name?"]);
}

async function ctrlCWithoutAnAbortThrowsInterrupt(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext()));
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext()));
  await tick();
  input.write(CTRL_C);
  assertStopped(await answer, "interrupt");
  assertStopped(await queued, "closed");
  assert.deepEqual(view().rows, ["? Name?"]);
  assertRestored(input, output, exitHooks);
}

// test_generic_eof_fails_current_prompt_and_cancels_queued_prompts,
// test_eof_that_closed_the_broker_outranks_a_stop_seen_later, test_pooled_prompt_eof_outranks_cancelled_sibling
async function theEndOfInputOutranksTheAbortItCausesAndRefusesQueuedCalls(): Promise<void> {
  const stops: string[] = [];
  const controller = new AbortController();
  const reason = new Error("stopped");
  const { input, output, terminal, exitHooks } = setup({
    onStop: (stop) => {
      stops.push(stop);
      controller.abort(reason);
    },
  });
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext(controller.signal)));
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext(controller.signal)));
  const plain = thrown(terminal.askUser(request({ question: "Plain?" }), toolContext()));
  await tick();
  input.end();
  assertStopped(await answer, "eof");
  assert.equal(await queued, reason);
  assertStopped(await plain, "closed");
  assert.deepEqual(stops, ["eof"]);
  assert.ok(!output.text.includes("Queued") && !output.text.includes("Plain"));
  assertRestored(input, output, exitHooks);
}

async function closeEndsAnActiveAskUserAndRefusesLaterOnes(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup();
  const controller = new AbortController();
  const reason = new Error("stopped");
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext()));
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext()));
  const queuedAborted = thrown(terminal.askUser(request({ question: "Aborted?" }), toolContext(controller.signal)));
  await tick();
  terminal.close();
  // Aborted after the close, so the closed terminal refuses it and the reason is what it throws.
  controller.abort(reason);
  assertStopped(await answer, "closed");
  assertStopped(await queued, "closed");
  assert.equal(await queuedAborted, reason);
  assertRestored(input, output, exitHooks);
  assert.ok(!output.text.includes("Queued") && !output.text.includes("Aborted"));
  const drawn = output.text;
  const aborted = toolContext(AbortSignal.abort(reason));
  assert.equal(await thrown(terminal.askUser(request({ question: "Later?" }), aborted)), reason);
  assertStopped(await thrown(terminal.askUser(request({ question: "Later?" }), toolContext())), "closed");
  assert.equal(output.text, drawn);
}

// test_cancel_all_invokes_every_hook_and_ignores_callback_failures
async function throwingHooksStillRestoreAndRefuseQueuedCalls(): Promise<void> {
  const calls: string[] = [];
  const { input, output, terminal, exitHooks } = setup({
    onStop: (stop) => {
      calls.push(stop);
      throw new Error("onStop broke");
    },
    onActive: (on) => {
      calls.push(String(on));
      throw new Error("onActive broke");
    },
  });
  const answer = thrown(terminal.askUser(request({ question: "Name?" }), toolContext()));
  const queued = thrown(terminal.askUser(request({ question: "Queued?" }), toolContext()));
  await tick();
  input.write(CTRL_C);
  assertStopped(await answer, "interrupt");
  assertStopped(await queued, "closed");
  assert.deepEqual(calls, ["true", "false", "interrupt"]);
  assertRestored(input, output, exitHooks);
}

// test_concurrent_prompts_are_served_in_fifo_order
async function concurrentAskUserCallsAreServedInFifoOrder(): Promise<void> {
  const { input, terminal, view } = setup();
  const answers = ["first", "second", "third"].map((question) =>
    terminal.askUser(request({ question }), toolContext()),
  );
  input.write("1" + ENTER + "2" + ENTER + "3" + ENTER);
  assert.deepEqual(await Promise.all(answers), ["1", "2", "3"]);
  assert.deepEqual(view().rows, ["? first 1", "? second 2", "? third 3"]);
}

const PLAN = "Here is the plan:\n\n1. a\n\nApprove it?";

async function aMultiLineTextLabelIsWrittenOnceAboveTheFrame(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askText(PLAN);
  input.write("apx");
  await tick();
  input.write(BACKSPACE + LEFT + RIGHT + "p");
  await tick();
  assert.deepEqual(view().rows, ["? Here is the plan:", "", "1. a", "", "Approve it? app"]);
  assert.deepEqual(view().cursor, { row: 4, col: 15 });
  input.write(ENTER);
  assert.equal(await answer, "app");
  assert.deepEqual(view().rows, ["? Here is the plan:", "", "1. a", "", "Approve it? app"]);
}

async function aMultiLineChoiceLabelIsWrittenOnceAboveTheFrame(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askChoice(PLAN, ["approve", "reject"]);
  input.write(DOWN + UP + DOWN);
  await tick();
  assert.deepEqual(view().rows, [
    "? Here is the plan:",
    "",
    "1. a",
    "",
    "Approve it? (Use arrow keys)",
    "   approve",
    " » reject",
  ]);
  input.write(ENTER);
  assert.equal(await answer, "reject");
  assert.deepEqual(view().rows, ["? Here is the plan:", "", "1. a", "", "Approve it? reject"]);
}

async function aChoiceTitleWithANewlineRedrawsWithoutStaleRows(): Promise<void> {
  const { input, output, terminal, view } = setup();
  output.write("above\r\n");
  const answer = terminal.askChoice("Pick", ["one\ntwo", "three"]);
  input.write(DOWN + UP + DOWN);
  await tick();
  assert.deepEqual(view().rows, ["above", "? Pick (Use arrow keys)", "   one", "two", " » three"]);
  input.write(DOWN + ENTER);
  assert.equal(await answer, "one\ntwo");
  assert.deepEqual(view().rows, ["above", "? Pick one", "two"]);
}

async function aPasteIntoASelectChangesNothing(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askChoice("Approve?", ["approve", "reject"]);
  input.write(PASTE_START + "just some notes\r" + PASTE_END);
  await tick();
  assert.deepEqual(view().rows, ["? Approve? (Use arrow keys)", " » approve", "   reject"]);
  input.write(ENTER);
  assert.equal(await answer, "approve");
}

async function combiningMarksTakeNoColumn(): Promise<void> {
  const { input, terminal, view } = setup();
  const nfd = "e\u0301".repeat(3);
  const answer = terminal.askText("Name:");
  input.write(nfd);
  await tick();
  assert.deepEqual(view().rows, [`? Name: ${nfd}`]);
  assert.deepEqual(view().cursor, { row: 0, col: 11 });
  input.write(ENTER);
  assert.equal(await answer, nfd);
}

async function aKeyTypedSoonAfterEscapeIsKept(): Promise<void> {
  const { input, terminal, view } = setup();
  const answer = terminal.askText("Name:");
  input.write(ESCAPE);
  await tick();
  input.write("a");
  await tick();
  assert.deepEqual(view().rows, ["? Name: a"]);
  input.write(ENTER);
  assert.equal(await answer, "a");
}

async function ctrlNAndCtrlPMoveInASelectAndACheckbox(): Promise<void> {
  const { input, terminal } = setup({ columns: 120 });
  const choice = terminal.askChoice("Pick", ["a", "b", "c"]);
  input.write(CTRL_N + CTRL_N + CTRL_N + CTRL_P + ENTER);
  assert.equal(await choice, "c");
  const options = [{ label: "API", description: "" }, { label: "UI", description: "" }];
  const question = { question: "Pick", header: "P", options, multiSelect: true };
  const picked = terminal.askUser(request({ questions: [question] }), toolContext());
  input.write(CTRL_N + CTRL_N + SPACE + CTRL_P + CTRL_P + CTRL_P + SPACE + ENTER + "x" + ENTER);
  assert.deepEqual(await picked, { P: ["UI", "x"] });
}

async function aNonTtyTurnStillHasTheExitHook(): Promise<void> {
  const { input, output, terminal, exitHooks } = setup({ tty: false });
  const before = process.listeners("exit");
  const answer = terminal.askChoice("Pick", ["a"]);
  await tick();
  const added = process.listeners("exit").filter((listener) => !before.includes(listener));
  assert.equal(added.length, 1);
  added[0]!(0);
  assert.deepEqual(screen(output.text).modes.slice(-2).sort(), ["?2004l", "?25h"]);
  input.write("a" + ENTER);
  assert.equal(await answer, "a");
  assert.equal(process.listenerCount("exit"), exitHooks);
}

/** A spawned child's exit, waited for at most 10 s with its stdin kept open; what it printed. */
async function runChild(send: string): Promise<{ code: number | null; stdout: string; stderr: string }> {
  // No execArgv forwarded: Node 22.18+ strips types by default, and Bun's execArgv isn't safe to pass on.
  const child = spawn(process.execPath, [fileURLToPath(import.meta.url), "child"], { stdio: "pipe" });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
    stdout += chunk;
  });
  child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
    stderr += chunk;
  });
  child.stdin.on("error", () => {});
  const exited = new Promise<number | null>((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => resolve(code));
  });
  let timer: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<"timeout">((resolve) => {
    timer = setTimeout(() => resolve("timeout"), 10_000);
  });
  try {
    // Never ended: the child must exit on its own with its stdin still open.
    child.stdin.write(send);
    const code = await Promise.race([exited, limit]);
    if (code === "timeout") assert.fail(`the child didn't exit within 10 s; stdout: ${stdout}; stderr: ${stderr}`);
    return { code, stdout, stderr };
  } finally {
    clearTimeout(timer);
    child.kill("SIGKILL");
    await exited.catch(() => {});
    child.stdin.destroy();
  }
}

/** The child side: one `askText` on the process's own stdin and stderr, then `close()`. */
async function child(): Promise<void> {
  const terminal = new Terminal();
  const answer = await terminal.askText("Name:");
  console.log(String(answer));
  terminal.close();
}

async function aChildExitsOnItsOwnAfterAnAnswerWithStdinOpen(): Promise<void> {
  const { code, stdout, stderr } = await runChild("answer\n");
  assert.equal(code, 0, stderr);
  assert.equal(stdout, "answer\n");
}

async function aChildExitsOnItsOwnAfterCtrlCWithStdinOpen(): Promise<void> {
  const { code, stdout, stderr } = await runChild(CTRL_C);
  assert.equal(code, 0, stderr);
  assert.equal(stdout, "null\n");
}

/** An approval request for `approve`, with the Approve and Reject choices. */
function approval(fields: { signal?: AbortSignal; diff?: string | null } = {}) {
  return {
    title: "Write a.yaml",
    body: "a new flow",
    diff: fields.diff ?? null,
    choices: ["Approve", "Reject"],
    signal: fields.signal,
  };
}

async function approveEnterPicksTheFirstChoiceAndDownTheNext(): Promise<void> {
  const { input, output, terminal, view, exitHooks } = setup();
  let answer = terminal.approve(approval({ diff: "--- a.yaml\n+++ a.yaml\n@@ -1 +1 @@\n-old\n+new\n" }));
  await tick();
  assert.deepEqual(view().rows, [
    "a new flow",
    "--- a.yaml",
    "+++ a.yaml",
    "@@ -1 +1 @@",
    "-old",
    "+new",
    `? Write a.yaml ${MENU_HELP}`,
    " » Approve",
    "   Reject",
  ]);
  input.write(ENTER);
  assert.equal(await answer, "Approve");
  assertRestored(input, output, exitHooks);
  answer = terminal.approve(approval());
  input.write(DOWN + ENTER);
  assert.equal(await answer, "Reject");
  assert.equal(view().rows.at(-1), "? Write a.yaml Reject");
}

async function approveShowsItsTextSanitized(): Promise<void> {
  const { input, output, terminal } = setup();
  const answer = terminal.approve({
    title: "Write\x1b[2J a.yaml",
    body: "body\x1b]52;c;aGk=\x07 \u202eend",
    diff: "+line\x1b[1A",
    choices: ["Approve\x07", "Reject"],
  });
  input.write(ENTER);
  assert.equal(await answer, "Approve\x07");
  for (const sent of ["\x1b[2J", "\x1b]", "\x07", "\u202e", "\x1b[1A"]) {
    assert.ok(!output.text.includes(sent), JSON.stringify(sent));
  }
  // A sequence is shown rather than dropped, so the card never hides what the text holds.
  for (const shown of ["Write^[[2J a.yaml", "body^[]52;c;aGk=^G \\u{202e}end", "+line^[[1A", "Approve^G"]) {
    assert.ok(output.text.includes(shown), JSON.stringify(shown));
  }
}

async function aFramedApprovalNumbersTheDiffAndColoursItsLines(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  const diff =
    "--- a.yaml\n+++ a.yaml\n@@ -1,3 +1,3 @@\n id: a\n-name: old\n+name: new\n nodes:\n" +
    "@@ -12 +12,2 @@\n-x\x1b[2J\n+y\n+z\n";
  const answer = terminal.approve({ ...approval({ diff }), frame: true });
  await tick();
  const row = (text: string) => `│ ${text}${" ".repeat(56 - text.length)} │`;
  assert.deepEqual(view().rows, [
    `╭─ Write a.yaml ${"─".repeat(43)}╮`,
    row("a new flow"),
    row(""),
    row(" 1   id: a"),
    row(" 2 - name: old"),
    row(" 2 + name: new"),
    row(" 3   nodes:"),
    row("⋯"),
    row("12 - x^[[2J"),
    row("12 + y"),
    row("13 + z"),
    `╰${"─".repeat(58)}╯`,
    `? Write a.yaml ${MENU_HELP}`,
    " » Approve",
    "   Reject",
  ]);
  // Removed lines red, added green; an escape sequence shown, never sent.
  assert.ok(output.text.includes("\x1b[31m 2 - name: old"));
  assert.ok(output.text.includes("\x1b[32m 2 + name: new"));
  assert.ok(!output.text.includes("\x1b[2J"));
  input.write(ENTER);
  assert.equal(await answer, "Approve");
}

async function aFramedApprovalFoldsALongLineInsideTheCard(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 30 });
  const answer = terminal.approve({ ...approval({ diff: `@@ -1 +1 @@\n+${"y".repeat(30)}\n` }), frame: true });
  await tick();
  assert.deepEqual(view().rows.slice(3, 6), [
    `│ 1 + ${"y".repeat(22)} │`,
    `│     ${"y".repeat(8)}${" ".repeat(14)} │`,
    `╰${"─".repeat(28)}╯`,
  ]);
  input.write(ENTER);
  assert.equal(await answer, "Approve");
}

async function anApprovalSetsInTheRowsAfterALinesFirst(): Promise<void> {
  const forged = "MCP servers it can reach: none";
  // Each pads the text after it to a row of its own, whatever the width.
  const pads = [
    ..." \u00a0\u2800x\u0897\u4dc0\u3248\u{1fae9}\u{1f1e6}".split(/(?:)/u).map((char) => char.repeat(400)),
    "\t".repeat(100),
    "界".repeat(200),
    "\u263a\ufe0f".repeat(200),
  ];
  const body = ["Starts a.yaml in the background.", ...pads.map((pad, i) => `tools ${i}: go${pad}${forged}`)].join("\n");
  for (const columns of [80, 100, 137]) {
    for (const frame of [true, false]) {
      const { input, output, terminal } = setup({ columns });
      const answer = terminal.approve({ ...approval(), body, frame });
      await tick();
      const printed = output.text.replace(ANSI, "").replace(/\r(?!\n)/g, "").split("\r\n");
      const rows = printed.filter((row) => (frame ? row.startsWith("│ ") : !/^(\?| »|   Reject)/.test(row)));
      const texts = rows.map((row) => (frame ? row.slice(2, -2) : row));
      assert.deepEqual(
        texts.filter((row) => !row.startsWith("  ")).map((row) => row.split(/[ :]/).slice(0, 2).join(" ")),
        ["Starts a.yaml", ...pads.map((_, i) => `tools ${i}`)],
        `${columns} ${frame}`,
      );
      // What a row holds fits it on a terminal that draws some of it wider than `cells` counts.
      assert.ok(rows.every((row) => cells(row) <= columns), `${columns} ${frame}`);
      assert.ok(texts.every((text) => cells(text.trimEnd(), mostCells) <= columns - (frame ? 4 : 0)), `${columns} ${frame}`);
      // What the line holds is all there.
      assert.equal(texts.join("").replaceAll(/\s/g, "").split(forged.replaceAll(" ", "")).length, pads.length + 1);
      input.write(ENTER);
      assert.equal(await answer, "Approve");
    }
  }
}

async function aFramedApprovalsDiffFitsATerminalThatDrawsItWider(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 60 });
  const pads = ["\u0897", "\u4dc0"].map((char) => char.repeat(100));
  const diff = `@@ -1 +1 @@\n-old${pads[0]}forged\n+new${pads[1]}forged\n`;
  const answer = terminal.approve({ ...approval({ diff }), frame: true });
  await tick();
  const rows = output.text.replace(ANSI, "").replace(/\r(?!\n)/g, "").split("\r\n").filter((row) => row.startsWith("│ "));
  assert.ok(rows.length > 4);
  for (const row of rows) assert.ok(cells(row.slice(2, -2).trimEnd(), mostCells) <= 56, JSON.stringify(row));
  input.write(ENTER);
  assert.equal(await answer, "Approve");
}

async function aFramedApprovalCutsALongTitle(): Promise<void> {
  const { input, terminal, view } = setup({ columns: 30 });
  const answer = terminal.approve({ ...approval(), title: `Write ${"deep/".repeat(10)}a.yaml`, frame: true });
  await tick();
  // Cut in its middle, so the file's own name stays: in the card's edge, and in the question.
  assert.equal(view().rows[0], "╭─ Write deep/…/deep/a.yaml ─╮");
  assert.equal(view().rows[3], "? Write deep/de…ep/deep/a.yaml");
  input.write(ENTER);
  assert.equal(await answer, "Approve");
}

async function anApprovalsQuestionIsOneLine(): Promise<void> {
  const forged = "MCP servers it can reach: none";
  const pads = " \u0897\u4dc0界".split(/(?:)/u).map((char) => char.repeat(400));
  for (const columns of [20, 40, 55, 80]) {
    for (const pad of [...pads, "\n", "\t"]) {
      const { input, output, terminal } = setup({ columns });
      const answer = terminal.approve({ ...approval(), title: `Run a${pad}${forged}` });
      await tick();
      const printed = output.text.replace(ANSI, "").replace(/\r(?!\n)/g, "").split("\r\n");
      const at = printed.findIndex((row) => row.startsWith("? Run a"));
      assert.equal(printed[at + 1], " » Approve");
      const question = printed[at]!.replace(/ \([^(]*arrow keys\)$/, "");
      assert.ok(cells(question, mostCells) <= columns && !question.includes("\t"), `${columns} ${JSON.stringify(question)}`);
      input.write(ENTER);
      assert.equal(await answer, "Approve");
    }
  }
}

async function approveOffATtyReturnsNullWithoutReading(): Promise<void> {
  const { input, output, terminal } = setup({ tty: false });
  assert.equal(terminal.canApprove, false);
  assert.equal(setup().terminal.canApprove, true);
  input.write(ENTER);
  assert.equal(await terminal.approve(approval()), null);
  assert.equal(output.text, "");
  // The Enter is still there for the next prompt.
  assert.equal(await terminal.askText("Name:"), "");
}

async function ctrlCInApproveRejectsAndKeepsTheTerminalOpen(): Promise<void> {
  const stops: string[] = [];
  const { input, output, terminal, exitHooks } = setup({ onStop: (reason) => stops.push(reason) });
  const answer = terminal.approve(approval());
  input.write(CTRL_C);
  assert.equal(await answer, "Reject");
  assert.deepEqual(stops, []);
  assertRestored(input, output, exitHooks);
  const next = terminal.approve(approval());
  input.write(ENTER);
  assert.equal(await next, "Approve");
}

async function anAbortedApproveReturnsNull(): Promise<void> {
  const { input, terminal } = setup();
  const aborted = new AbortController();
  aborted.abort(new Error("stop"));
  assert.equal(await terminal.approve(approval({ signal: aborted.signal })), null);
  const later = new AbortController();
  const answer = terminal.approve(approval({ signal: later.signal }));
  await tick();
  later.abort(new Error("stop"));
  assert.equal(await answer, null);
  const next = terminal.approve(approval());
  input.write(ENTER);
  assert.equal(await next, "Approve");
}

/** `text` without its escape sequences: the characters it writes. */
function written(text: string): string {
  return text.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
}

/**
 * What `output` was written from `before` (a length of its text) on: one write, synchronized,
 * that goes up to the top of what it draws again and clears from there down, erasing no screen
 * and leaving the row printed `above` it alone.
 */
function assertOneRerender(
  output: FakeOutput,
  before: { text: number; writes: number },
  above = "above",
): void {
  const text = output.text.slice(before.text);
  assert.equal(output.writes, before.writes + 1, JSON.stringify(text));
  assert.ok(text.startsWith("\x1b[?2026h") && text.endsWith("\x1b[?2026l"), JSON.stringify(text));
  assert.match(text, /\x1b\[\d+A\r\x1b\[K\x1b\[2G\x1b\[J/);
  assert.ok(!text.includes("\x1b[2J") && !text.includes("\x1b[3J"), JSON.stringify(text));
  assert.ok(!written(text).includes(above), JSON.stringify(text));
  assert.deepEqual(screen(output.text, output.columns).scrollback, []);
}

async function ctrlLAtAFramedReadLineRedrawsItInPlaceKeepingTheFocus(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  output.write("above\r\n");
  const list = rowList(["r1  a.yaml"]);
  const editor = new LineEditor({ columns: () => 60, hint: HINT, list });
  const line = terminal.readLine("You:", { frame: true, escape: true, editor, initial: "hi" });
  await tick();
  input.write(DOWN);
  await tick();
  const shown = view().rows;
  assert.equal(shown[0], "above");
  const before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  assertOneRerender(output, before);
  const text = output.text.slice(before.text);
  for (const row of shown.slice(1)) assert.equal(written(text).split(row.trim()).length, 2, row);
  assert.deepEqual(view().rows, shown);
  // The list keeps the focus, and nothing reached the box.
  assert.equal(editor.focus(), 0);
  input.write(UP + "!" + ENTER);
  assert.deepEqual(await line, { value: "hi!" });
}

async function ctrlLWhileTheLiveBoxTakesKeysRedrawsTheLiveRowsInPlace(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  const live = liveRows(output);
  live.stage(["above"]);
  const rows = ["⏺ a reply", "· Thinking", "│ > hi"];
  live.draw(rows, { line: 2, before: "│ > hi" });
  const edited: string[] = [];
  const watch = new AbortController();
  terminal.watchKeys(
    watch.signal,
    () => {},
    (key) => {
      edited.push(key.name ?? key.str ?? "?");
      return true;
    },
  );
  const before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  assertOneRerender(output, before);
  const text = output.text.slice(before.text);
  assert.ok(text.includes("\x1b[2A\r\x1b[K\x1b[2G\x1b[J"), JSON.stringify(text));
  for (const row of rows) assert.equal(text.split(row).length, 2, row);
  assert.deepEqual(view().rows, ["above", ...rows]);
  assert.deepEqual(view().cursor, { row: 3, col: 6 });
  // The editor never saw it.
  assert.deepEqual(edited, []);
  watch.abort();
}

async function ctrlLInACardOrAQuestionRedrawsItEvenInTheGrace(): Promise<void> {
  let clock = 0;
  const { input, output, terminal, view } = setup({ columns: 60, now: () => clock });
  output.write("above\r\n");
  const watch = new AbortController();
  terminal.watchKeys(watch.signal, () => {}, () => true);
  const answer = terminal.approve(approval());
  await tick();
  const card = view().rows;
  assert.equal(card[0], "above");
  let before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  assertOneRerender(output, before);
  assert.deepEqual(view().rows, card);
  // It isn't typing: the grace drops keys as long as before, and no longer.
  input.write(ENTER);
  await tick();
  clock += 1000;
  input.write(DOWN + ENTER);
  assert.equal(await answer, "Reject");
  watch.abort();
  // A question's lines above its last are redrawn with it; the card's line above is not.
  const question = terminal.askText("Pick a name\nfor the run:");
  input.write("ada");
  await tick();
  const asked = view().rows;
  assert.deepEqual(asked.slice(-2), ["? Pick a name", "for the run: ada"]);
  const collapsed = asked.at(-3)!;
  assert.ok(collapsed.includes("Reject"), collapsed);
  before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  assertOneRerender(output, before, collapsed);
  const text = output.text.slice(before.text);
  assert.ok(text.includes("\x1b[1A\r\x1b[K\x1b[2G\x1b[J"), JSON.stringify(text));
  assert.ok(written(text).includes("? Pick a name") && written(text).includes("for the run: ada"));
  assert.deepEqual(view().rows, asked);
  input.write(ENTER);
  assert.equal(await question, "ada");
}

async function ctrlLInAScreenRedrawsIt(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 20 });
  output.rows = 3;
  const screenUp = terminal.showScreen({ draw: () => ["one", "two"] });
  await tick();
  output.write("\x1b[Hgarbled");
  const before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  // The screen is yian's: drawn again from its top, with no erase of it.
  const text = output.text.slice(before.text);
  assert.equal(output.writes, before.writes + 1);
  assert.ok(text.startsWith("\x1b[?2026h\x1b[H") && text.endsWith("\x1b[?2026l"), text);
  assert.ok(!text.includes("\x1b[2J") && !text.includes("\x1b[3J"), JSON.stringify(text));
  assert.deepEqual(view().rows, ["one", "two"]);
  input.write("q");
  await screenUp;
}

async function ctrlLOnAPlainTerminalOrOffATtyChangesNothing(): Promise<void> {
  const { input, output, terminal } = setup({ tty: false });
  const line = terminal.readLine("You:");
  input.write("a" + CTRL_L + "b" + ENTER);
  assert.deepEqual(await line, { value: "ab" });
  assert.ok(!output.text.includes("\x1b[2J"));
  const plainInput = new FakeInput();
  const plainOutput = new FakeOutput();
  const plain = new Terminal({ input: plainInput, output: plainOutput, plain: true });
  const typed = plain.readLine("You:");
  plainInput.write("a" + CTRL_L + "b" + ENTER);
  assert.deepEqual(await typed, { value: "ab" });
  assert.equal(plainOutput.text, "> You: \n");
}

async function ctrlLOnALaterQuestionRedrawsThePanelAndTheAnswersAboveIt(): Promise<void> {
  const { input, output, terminal, view } = setup({ columns: 60 });
  output.write("above\r\n");
  const questions = parseQuestions([
    { question: "Why?", header: "Why" },
    { question: "Notes?", header: "Notes" },
  ]);
  const answer = terminal.askUser(request({ question: "Q", questions }), toolContext());
  await tick();
  input.write("x" + ENTER);
  await tick();
  input.write("y");
  await tick();
  const asked = view().rows;
  assert.equal(asked[0], "above");
  assert.ok(asked.some((row) => row.includes("human input")));
  assert.ok(asked.some((row) => row.includes("Question 2 of 2")));
  const before = { text: output.text.length, writes: output.writes };
  input.write(CTRL_L);
  await tick();
  assertOneRerender(output, before);
  const text = output.text.slice(before.text);
  assert.ok(written(text).includes("human input") && written(text).includes("Question 2 of 2"));
  assert.deepEqual(view().rows, asked);
  input.write(ENTER);
  assert.deepEqual(await answer, { Why: "x", Notes: "y" });
}

async function ctrlLInsideAPasteNeitherRedrawsNorAddsText(): Promise<void> {
  const { input, output, terminal } = setup({ columns: 60 });
  const line = terminal.readLine("You:", { frame: true, hint: HINT });
  await tick();
  const before = output.text.length;
  input.write(PASTE_START + "a" + CTRL_L + "b" + PASTE_END);
  await tick();
  assert.ok(!/\x1b\[\d+A\r\x1b\[K\x1b\[2G\x1b\[J/.test(output.text.slice(before)));
  input.write(ENTER);
  assert.deepEqual(await line, { value: "ab" });
}

/** The scenarios by name, in the order `main` runs them. */
export const SCENARIOS: Readonly<Record<string, () => Promise<void>>> = {
  "typing a line returns it": typingALineReturnsIt,
  "an initial value can be edited": anInitialValueCanBeEdited,
  "a blank answer returns an empty string": aBlankAnswerReturnsAnEmptyString,
  "a secret is masked and never echoed": aSecretIsMaskedAndNeverEchoed,
  "a key pasted into a secret prompt shows only stars": aKeyPastedIntoASecretPromptShowsOnlyStars,
  "a refused answer is asked for again, cleared, and never shown as the answer":
    aRefusedAnswerIsAskedForAgainClearedAndNeverShownAsTheAnswer,
  "a secret prompt drops the keys that came in one burst with its Enter": aSecretPromptDropsTheKeysThatCameInOneBurstWithItsEnter,
  "Ctrl-C returns null and calls onStop once": ctrlCReturnsNullAndCallsOnStopOnce,
  "a cancellable text prompt ends on Esc or Ctrl-C and the terminal stays open":
    aCancellableTextPromptEndsOnEscOrCtrlCAndTheTerminalStaysOpen,
  "Ctrl-D on an empty line is the end of input": ctrlDOnAnEmptyLineIsTheEndOfInput,
  "the end of input returns null": theEndOfInputReturnsNull,
  "Ctrl-D on a non-empty line is ignored": ctrlDOnANonEmptyLineIsIgnored,
  "a throwing write at any site restores the terminal": aThrowingWriteAtAnySiteRestoresTheTerminal,
  "the exit hook restores the terminal even when writing fails": theExitHookRestoresTheTerminalEvenWhenWritingFails,
  "a chunk of keys is drawn once at a plain prompt and a framed one": aChunkOfKeysIsDrawnOnceAtAPlainPromptAndAFramedOne,
  "Enter in the same chunk answers the whole line and draws no frame after it":
    enterInTheSameChunkAnswersTheWholeLineAndDrawsNoFrameAfterIt,
  "a non-TTY input still reads a line": aNonTtyInputStillReadsALine,
  "a throwing onStop still restores the terminal": aThrowingOnStopStillRestoresTheTerminal,
  "readLine returns each line, then the end of input": readLineReturnsEachLineThenTheEndOfInput,
  "Ctrl-C at readLine keeps the terminal open": ctrlCAtReadLineKeepsTheTerminalOpen,
  "an aborted readLine keeps later keys": anAbortedReadLineKeepsLaterKeys,
  "a non-TTY readLine reads one line per call": aNonTtyReadLineReadsOneLinePerCall,
  "a piped line is the answer to a question with options": aPipedLineIsTheAnswerToAQuestionWithOptions,
  "a number is only text once an option starts with one": aNumberIsOnlyTextOnceAnOptionStartsWithOne,
  "a piped line that used a menu's keys is refused": aPipedLineThatUsedAMenusKeysIsRefused,
  "a blank piped line is no answer to a question with options": aBlankPipedLineIsNoAnswerToAQuestionWithOptions,
  "a piped line answers a multi-select with its parts between commas":
    aPipedLineAnswersAMultiSelectWithItsPartsBetweenCommas,
  "each question of a piped set reads one line": eachQuestionOfAPipedSetReadsOneLine,
  "the end of a pipe leaves a question with options unanswered": theEndOfAPipeLeavesAQuestionWithOptionsUnanswered,
  "a piped line names a choice or ends the terminal with an error": aPipedLineNamesAChoiceOrEndsTheTerminalWithAnError,
  "a piped line names a picker's choice": aPipedLineNamesAPickersChoice,
  "an aborted readLine returns its draft for the next prompt": anAbortedReadLineReturnsItsDraftForTheNextPrompt,
  "a yielding readLine gives way to a prompt queued behind it":
    aYieldingReadLineGivesWayToAPromptQueuedBehindIt,
  "approve preselects the choice it names": approvePreselectsTheChoiceItNames,
  "a prompt opening while the live box takes keys drops them for a while":
    aPromptOpeningWhileTheLiveBoxTakesKeysDropsThemForAWhile,
  "Alt+Enter and Ctrl-X Enter queue the live box's line, and Up on its first row recalls":
    altEnterAndCtrlXEnterQueueTheLiveBoxsLineAndUpOnItsFirstRowRecalls,
  "an Escape then Enter a moment later are two keys, while Alt+Enter in one chunk queues":
    anEscapeThenEnterAMomentLaterAreTwoKeysWhileAltEnterInOneChunkQueues,
  "a framed prompt draws the queued lines above its box, and Alt+Enter enters its line":
    aFramedPromptDrawsTheQueuedLinesAboveItsBoxAndAltEnterEntersItsLine,
  "a line prompt after a withdrawn card takes keys at once":
    aLinePromptAfterAWithdrawnCardTakesKeysAtOnce,
  "onActive says whether a turn left rows on the screen": onActiveSaysWhetherATurnLeftRows,
  "Escape at readLine with escape returns the draft": escapeAtReadLineReturnsTheDraft,
  "Escape at readLine without escape is ignored": escapeAtReadLineWithoutTheOptionIsIgnored,
  "watchKeys sends Escape and Ctrl-C and buffers the rest": watchKeysSendsEscapeAndCtrlCAndBuffersTheRest,
  "watchKeys first takes the keys typed since the last prompt": watchKeysFirstTakesTheKeysTypedSinceTheLastPrompt,
  "watchKeys with an editor first gives it the keys typed since the last prompt":
    watchKeysWithAnEditorFirstGivesItTheKeysTypedSinceTheLastPrompt,
  "a prompt during a watch takes the keys, then watching resumes": aPromptDuringWatchTakesTheKeysThenWatchingResumes,
  "watchKeys on a plain or non-TTY terminal does nothing": watchKeysOnAPlainOrNonTtyTerminalDoesNothing,
  "a plain terminal writes no escapes and sets no raw mode": aPlainTerminalWritesNoEscapesAndSetsNoRawMode,
  "a plain TTY's line answers a question with options, and an Enter alone doesn't":
    aPlainTtysLineAnswersAQuestionWithOptionsAndAnEnterAloneDoesnt,
  "a plain TTY's line answers an input's menu": aPlainTtysLineAnswersAnInputsMenu,
  "a plain terminal sets raw mode for a secret prompt": aPlainTerminalSetsRawModeForASecretPrompt,
  "a plain terminal refuses a line before the next one in the same chunk":
    aPlainTerminalRefusesALineBeforeTheNextOneInTheSameChunk,
  "a plain terminal writes a refused line's error and reads the next line afresh":
    aPlainTerminalWritesARefusedLinesErrorAndReadsTheNextLineAfresh,
  "a bracketed paste keeps its newlines": aBracketedPasteKeepsItsNewlines,
  "a paste of over a million characters answers a question whole":
    aPasteOfOverAMillionCharactersAnswersAQuestionWhole,
  "a paste of over a million characters goes into an unframed readLine whole":
    aPasteOfOverAMillionCharactersGoesIntoAnUnframedReadLineWhole,
  "a long piped answer on a plain terminal comes back quickly": aLongPipedAnswerOnAPlainTerminalComesBackQuickly,
  "a framed readLine draws a box and a hint, then collapses to the line":
    aFramedReadLineDrawsABoxAndAHintThenCollapsesToTheLine,
  "a framed readLine with an editor keeps its box, emptied, under the line entered":
    aFramedReadLineWithAnEditorKeepsItsBoxEmptiedUnderTheLine,
  "a framed readLine enters its line at the terminal's width then":
    aFramedReadLineEntersItsLineAtTheWidthOfTheTerminalThen,
  "a framed readLine with noColor enters a plain line": aFramedReadLineWithNoColorEntersAPlainLine,
  "a question's rule is as wide as the terminal when it is drawn":
    aQuestionsRuleIsAsWideAsTheTerminalWhenItIsDrawn,
  "a framed readLine folds a long line inside the box": aFramedReadLineFoldsALongLineInsideTheBox,
  "a bracketed paste keeps its newlines in a framed readLine": aBracketedPasteKeepsItsNewlinesFramed,
  "a long paste in a framed readLine is one token, expanded on Enter":
    aLongPasteInAFramedReadLineIsOneTokenExpandedOnEnter,
  "a pasted token is atomic for the caret and the deleting keys":
    aPastedTokenIsAtomicForTheCaretAndTheDeletingKeys,
  "a short paste stays text, and a long line is a token": aShortPasteStaysTextAndALongLineIsAToken,
  "two pastes are numbered, and typed token text stays text":
    twoPastesAreNumberedAndTypedTokenTextStaysText,
  "a token wider than the box is cut": aTokenWiderThanTheBoxIsCut,
  "a paste split by a pause goes in whole": aPasteSplitByAPauseGoesInWhole,
  "Escape after a pause ends a paste that never ends": escapeAfterAPauseEndsAPasteThatNeverEnds,
  "Ctrl-C after a pause drops a paste that never ends": ctrlCAfterAPauseDropsAPasteThatNeverEnds,
  "a paste keeps its tabs, shown as spaces": aPasteKeepsItsTabsShownAsSpaces,
  "Escape erases a framed readLine": escapeErasesAFramedReadLine,
  "a framed readLine with a list moves into it and opens a row": aFramedReadLineWithAListMovesIntoItAndOpensARow,
  "typing a slash opens the command menu above the box": typingASlashOpensTheCommandMenuAboveTheBox,
  "a command menu bolds the typed characters and marks its highlighted row":
    aCommandMenuBoldsTheTypedCharactersAndMarksItsHighlightedRow,
  "a tall command menu shows what fits above the box and list":
    aTallCommandMenuShowsWhatFitsAboveTheBoxAndList,
  "an open command menu takes its rows from the list first":
    anOpenCommandMenuTakesItsRowsFromTheListFirst,
  "the list's hint goes while the command menu is open": theListsHintGoesWhileTheCommandMenuIsOpen,
  "Enter in the command menu runs the highlighted command":
    enterInTheCommandMenuRunsTheHighlightedCommand,
  "a pasted slash opens no command menu": aPastedSlashOpensNoCommandMenu,
  "a command menu row fits a narrow screen": aCommandMenuRowFitsANarrowScreen,
  "a list row that goes gives the keys back, and the list redraws on its own":
    aListRowThatGoesGivesTheKeysBackAndTheListRedrawsOnItsOwn,
  "a long list shows what fits, the focused row among them": aLongListShowsWhatFitsTheFocusedRowAmongThem,
  "a paste taller than the screen shows the rows around the cursor":
    aPasteTallerThanTheScreenShowsTheRowsAroundTheCursor,
  "an Enter after the list shifted opens the run its pointer is on":
    anEnterAfterTheListShiftedOpensTheRunItsPointerIsOn,
  "Down on a folded line moves into the list only from its last row":
    downOnAFoldedLineMovesIntoTheListOnlyFromItsLastRow,
  "watchKeys with an editor gives it the keys but Ctrl-C": watchKeysWithAnEditorGivesItTheKeysButCtrlC,
  "a held terminal stays raw across prompts and watches until released":
    aHeldTerminalStaysRawAcrossPromptsAndWatchesUntilReleased,
  "a held terminal released while a prompt or watch runs is cooked once it ends":
    aHeldTerminalReleasedWhileAPromptOrWatchRunsIsCookedOnceItEnds,
  "closing a held terminal gives back cooked mode": closingAHeldTerminalGivesBackCookedMode,
  "lines typed in one burst between held prompts reach the next prompts in order":
    linesTypedInOneBurstBetweenHeldPromptsReachTheNextPromptsInOrder,
  "a watch with an editor gets the keys typed before it first":
    aWatchWithAnEditorGetsTheKeysTypedBeforeItFirst,
  "a watch started while a prompt is up leaves the waiting keys to the prompt":
    aWatchStartedWhileAPromptIsUpLeavesTheWaitingKeysToThePrompt,
  "a watch its editor ends while taking the waiting keys ends there and leaves the rest":
    aWatchItsEditorEndsWhileTakingTheWaitingKeysEndsThereAndLeavesTheRest,
  "showScreen draws on the alternate screen and gives the screen back":
    showScreenDrawsOnTheAlternateScreenAndGivesTheScreenBack,
  "showScreen says when a prompt waits behind it, and closes before that prompt":
    showScreenSaysWhenAPromptWaitsBehindItAndClosesFirst,
  "showScreen off a TTY does nothing": showScreenOffATtyDoesNothing,
  "showScreen with a key hook hands it the keys and places the cursor":
    showScreenWithAKeyHookHandsItTheKeysAndPlacesTheCursor,
  "showScreen marks a key typed just after an Escape": showScreenMarksAKeyTypedJustAfterAnEscape,
  "showScreen draws again on a resize, and before a key at a new size": showScreenDrawsAgainOnAResizeAndBeforeAKeyAtANewSize,
  "a prompt, a card and a question draw again on a resize, with no key": aPromptACardAndAQuestionDrawAgainOnAResizeWithNoKey,
  "a resize leaves a card's wait, and what it says, as they were": aResizeLeavesACardsWaitAndWhatItSaysAsTheyWere,
  "a resize to a few columns keeps a prompt with a wide character": aResizeToAFewColumnsKeepsAPromptWithAWideCharacter,
  "a watch with an editor turns bracketed paste on, and a paste stays one line":
    aWatchWithAnEditorTurnsBracketedPasteOnAndAPasteStaysOneLine,
  "the exit hook leaves the alternate screen": theExitHookLeavesTheAlternateScreen,
  "wide characters redraw without stale rows": wideCharactersRedrawWithoutStaleRows,
  "wide characters at a wrap boundary start the next row": wideCharactersAtAWrapBoundaryStartTheNextRow,
  "a long line redraws without stale rows": aLongLineRedrawsWithoutStaleRows,
  "a choice moves with wraparound and returns the title": aChoiceMovesWithWraparoundAndReturnsTheTitle,
  "a cancellable choice answers null on Esc or Ctrl-C and stays open":
    aCancellableChoiceAnswersNullOnEscOrCtrlCAndStaysOpen,
  "a bad choice list is refused without drawing": aBadChoiceListIsRefusedWithoutDrawing,
  "a picker filters as you type and answers the index picked":
    aPickerFiltersAsYouTypeAndAnswersTheIndexPicked,
  "a picker bolds the matched words and marks its highlighted row":
    aPickerBoldsTheMatchedWordsAndMarksItsHighlightedRow,
  "a picker starts on its initial choice and scrolls within the screen":
    aPickerStartsOnItsInitialChoiceAndScrollsWithinTheScreen,
  "a paste into a picker drops control characters": aPasteIntoAPickerDropsControlCharacters,
  "a picker answers null on Esc or Ctrl-C and stays open":
    aPickerAnswersNullOnEscOrCtrlCAndStaysOpen,
  "a plain terminal's picker is a list": aPlainTerminalsPickerIsAList,
  "equal titles map back by index": equalTitlesMapBackByIndex,
  "a prompt queued while another is raw restores cooked mode": aPromptQueuedWhileAnotherIsRawRestoresCookedMode,
  "concurrent prompts draw one after the other": concurrentPromptsDrawOneAfterTheOther,
  "typeahead in one chunk answers queued prompts": typeaheadInOneChunkAnswersQueuedPrompts,
  "an already-aborted signal throws without drawing": anAlreadyAbortedSignalThrowsWithoutDrawing,
  "a queued prompt whose signal aborts never draws": aQueuedPromptWhoseSignalAbortsNeverDraws,
  "an active prompt whose signal aborts throws the reason": anActivePromptWhoseSignalAbortsThrowsTheReason,
  "a widget error after the abort throws the reason": aWidgetErrorAfterTheAbortThrowsTheReason,
  "prompts on one signal leave no abort listeners": promptsOnOneSignalLeaveNoAbortListeners,
  "close ends the active prompt and refuses later ones": closeEndsTheActivePromptAndRefusesLaterOnes,
  "close with no active prompt detaches and pauses": closeWithNoActivePromptDetachesAndPauses,
  "after Ctrl-C a queued prompt returns null": afterCtrlCAQueuedPromptReturnsNull,
  "after the end of input a queued prompt returns null": afterTheEndOfInputAQueuedPromptReturnsNull,
  "an unused terminal touches nothing": anUnusedTerminalTouchesNothing,
  "an input that already ended gives EOF at the first prompt": anInputThatAlreadyEndedGivesEofAtTheFirstPrompt,
  "an input error ends the active prompt as end of input": anInputErrorEndsTheActivePromptAsEndOfInput,
  "a throwing onActive still restores the terminal": aThrowingOnActiveStillRestoresTheTerminal,
  "a required bool, Literal and string are asked in one turn": aRequiredBoolLiteralAndStringAreAskedInOneTurn,
  "a required bool confirms with y or n at once and ENTER says no": aRequiredBoolConfirmsWithYOrNAtOnceAndEnterSaysNo,
  "a list editor shows the error under it and stays open": aListEditorShowsTheErrorUnderItAndStaysOpen,
  "an object editor returns the native object": anObjectEditorReturnsTheNativeObject,
  "an optional or defaulted direct editor omits on a blank": anOptionalOrDefaultedDirectEditorOmitsOnABlank,
  "a required list editor refuses a blank": aRequiredListEditorRefusesABlank,
  "a scalar editor checks its text as the run would and stays open":
    aScalarEditorChecksItsTextAsTheRunWouldAndStaysOpen,
  "Ctrl-C in a list editor returns null": ctrlCInAListEditorReturnsNull,
  "a nullable list or object editor refuses a textual null": aNullableListOrObjectEditorRefusesATextualNull,
  "the text null in a nullable string editor stays a string": theTextNullInANullableStringEditorStaysAString,
  "cancelling at the palette or its editor returns null": cancellingAtThePaletteOrItsEditorReturnsNull,
  "an optional blank in the palette's editor returns to a fresh palette":
    anOptionalBlankInThePaletteEditorReturnsToAFreshPalette,
  "Set null in the palette opens no editor": setNullInThePaletteOpensNoEditor,
  "a required nullable string editor keeps a blank": aRequiredNullableStringEditorKeepsABlank,
  "a required nullable list editor refuses a blank": aRequiredNullableListEditorRefusesABlank,
  "prompt labels carry the type and the mark": promptLabelsCarryTheTypeAndTheMark,
  "supplied inputs are skipped and nothing missing draws nothing":
    suppliedInputsAreSkippedAndNothingMissingDrawsNothing,
  "an inbox input is never asked": anInboxInputIsNeverAsked,
  "accepting every preselection omits each input": acceptingEveryPreselectionOmitsEachInput,
  "optional selects and a defaulted string collect answers": optionalSelectsAndADefaultedStringCollectAnswers,
  "Set null in a finite select gives a present null": setNullInAFiniteSelectGivesAPresentNull,
  "a null-only input offers controls and no editor": aNullOnlyInputOffersControlsAndNoEditor,
  "omission in a nullable finite select leaves the key absent": omissionInANullableFiniteSelectLeavesTheKeyAbsent,
  "a Literal tag named null stays the string": aLiteralTagNamedNullStaysTheString,
  "a non-nullable bool or Literal offers no Set null": aNonNullableBoolOrLiteralOffersNoSetNull,
  "a required null-capable select preselects a safe choice": aRequiredNullCapableSelectPreselectsASafeChoice,
  "a required Literal that may be null preselects nothing": aRequiredLiteralThatMayBeNullPreselectsNothing,
  "a Literal tag that looks like a control is a value": aLiteralTagThatLooksLikeAControlIsAValue,
  "Literal tags are sorted by code point": literalTagsAreSortedByCodePoint,
  "Ctrl-C in a bool select returns null": ctrlCInABoolSelectReturnsNull,
  "explicit null defaults are omitted by the preselection": explicitNullDefaultsAreOmittedByThePreselection,
  "an Any input is free text that stays text": anAnyInputIsFreeTextThatStaysText,
  "an untyped input is free text": anUntypedInputIsFreeText,
  "the end of input in a confirm returns null": theEndOfInputInAConfirmReturnsNull,
  "Ctrl-D in a confirm is the end of input": ctrlDInAConfirmIsTheEndOfInput,
  "Ctrl-Q interrupts a confirm": ctrlQInterruptsAConfirm,
  "Ctrl-Q interrupts a select but not a text editor": ctrlQInterruptsASelectButNotATextEditor,
  "an optional string's blank is Unicode whitespace": anOptionalStringBlankIsUnicodeWhitespace,
  "a closed terminal prompts nothing": aClosedTerminalPromptsNothing,
  "a failing output fails the call": aFailingOutputFailsTheCall,
  "a question set shows the panel and a rule per question": aQuestionSetShowsThePanelAndARulePerQuestion,
  "a single select shows descriptions and returns the bare label": aSingleSelectShowsDescriptionsAndReturnsTheBareLabel,
  "Other and text questions fill a record keyed by header": otherAndTextQuestionsFillARecordKeyedByHeader,
  "a Literal answer is a choice among its tags": aLiteralAnswerIsAChoiceAmongItsTags,
  "an Enter alone never answers a Literal": anEnterAloneNeverAnswersALiteral,
  "a typed answer that doesn't fit shows why and is asked for again":
    aTypedAnswerThatDoesntFitShowsWhyAndIsAskedForAgain,
  "a text answer is asked for as an untyped one is": aTextAnswerIsAskedForAsAnUntypedOneIs,
  "each question's answer is checked against its field": eachQuestionsAnswerIsCheckedAgainstItsField,
  "an option or an own answer that doesn't fit its field is asked for again":
    anOptionOrAnOwnAnswerThatDoesntFitItsFieldIsAskedForAgain,
  "a question's type says whether it takes several options": aQuestionsTypeSaysWhetherItTakesSeveralOptions,
  "options of a field that may be null offer null": optionsOfAFieldThatMayBeNullOfferNull,
  "an option named as the row for null is its text": anOptionNamedAsTheRowForNullIsItsText,
  "none of the options is an empty list": noneOfTheOptionsIsAnEmptyList,
  "each answer of a form narrows the records of its union": eachAnswerOfAFormNarrowsTheRecordsOfItsUnion,
  "a form's answers that fit no record of a union are asked for again":
    aFormsAnswersThatFitNoRecordOfAUnionAreAskedForAgain,
  "a Message is asked for by its name": aMessageIsAskedForByItsName,
  "an own answer to a record is JSON": anOwnAnswerToARecordIsJson,
  "each question's answer is checked against a dict's values": eachQuestionsAnswerIsCheckedAgainstADictsValues,
  "a piped line answers a typed ask": aPipedLineAnswersATypedAsk,
  "a piped line that doesn't fit stops with the question open": aPipedLineThatDoesntFitStopsWithTheQuestionOpen,
  "a checkbox ticks what is typed or moved to and returns choice order":
    aCheckboxTicksWhatIsTypedOrMovedToAndReturnsChoiceOrder,
  "a checkbox never answers with what isn't ticked": aCheckboxNeverAnswersWithWhatIsntTicked,
  "Ctrl-Q interrupts a checkbox": ctrlQInterruptsACheckbox,
  "options are one select with Other and no panel": optionsAreOneSelectWithOtherAndNoPanel,
  "an option is typed or moved to, and an Enter alone picks none": anOptionIsTypedOrMovedToAndAnEnterAlonePicksNone,
  "an Enter counts once a question has been on the screen": anEnterCountsOnceAQuestionHasBeenOnTheScreen,
  "an Enter after another key is pressed, not held": anEnterAfterAnotherKeyIsPressed,
  "the Enter that ticks a choice doesn't submit the list": theEnterThatTicksAChoiceDoesntSubmitTheList,
  "a clock set back holds no Enter back": aClockSetBackHoldsNoEnterBack,
  "each question of a set needs its own time on the screen": eachQuestionOfASetNeedsItsOwnTimeOnTheScreen,
  "a plain ask is a text prompt": aPlainAskIsATextPrompt,
  "an ask shows control characters instead of sending them": anAskShowsControlCharactersInsteadOfSendingThem,
  "a choice shows control characters and answers the choice as given":
    aChoiceShowsControlCharactersAndAnswersTheChoiceAsGiven,
  "an aborted askUser throws the reason and leaves later keys buffered":
    anAbortedAskUserThrowsTheReasonAndLeavesLaterKeysBuffered,
  "a queued askUser whose signal aborts never draws": aQueuedAskUserWhoseSignalAbortsNeverDraws,
  "a question set aborted midway discards the partial record": aQuestionSetAbortedMidwayDiscardsThePartialRecord,
  "a failing write after an abort still throws the reason": aFailingWriteAfterAnAbortStillThrowsTheReason,
  "a failing output fails a question set": aFailingOutputFailsAQuestionSet,
  "Ctrl-C throws the reason onStop aborted and refuses queued calls":
    ctrlCThrowsTheReasonOnStopAbortedAndRefusesQueuedCalls,
  "Ctrl-C without an abort throws interrupt": ctrlCWithoutAnAbortThrowsInterrupt,
  "the end of input outranks the abort it causes and refuses queued calls":
    theEndOfInputOutranksTheAbortItCausesAndRefusesQueuedCalls,
  "close ends an active askUser and refuses later ones": closeEndsAnActiveAskUserAndRefusesLaterOnes,
  "throwing hooks still restore and refuse queued calls": throwingHooksStillRestoreAndRefuseQueuedCalls,
  "concurrent askUser calls are served in FIFO order": concurrentAskUserCallsAreServedInFifoOrder,
  "a multi-line text label is written once above the frame": aMultiLineTextLabelIsWrittenOnceAboveTheFrame,
  "a multi-line choice label is written once above the frame": aMultiLineChoiceLabelIsWrittenOnceAboveTheFrame,
  "a choice title with a newline redraws without stale rows": aChoiceTitleWithANewlineRedrawsWithoutStaleRows,
  "a paste into a select changes nothing": aPasteIntoASelectChangesNothing,
  "combining marks take no column": combiningMarksTakeNoColumn,
  "a key typed soon after Escape is kept": aKeyTypedSoonAfterEscapeIsKept,
  "Ctrl-N and Ctrl-P move in a select and a checkbox": ctrlNAndCtrlPMoveInASelectAndACheckbox,
  "a non-TTY turn still has the exit hook": aNonTtyTurnStillHasTheExitHook,
  "a child exits on its own after an answer with stdin open": aChildExitsOnItsOwnAfterAnAnswerWithStdinOpen,
  "a child exits on its own after Ctrl-C with stdin open": aChildExitsOnItsOwnAfterCtrlCWithStdinOpen,
  "approve: Enter picks the first choice and Down the next": approveEnterPicksTheFirstChoiceAndDownTheNext,
  "approve takes an Enter alone only while nobody typed": anApprovalTakesAnEnterAloneOnlyWhileNobodyTyped,
  "an approval over a list row with the keys takes no Enter alone": anApprovalOverAListRowWithTheKeysTakesNoEnterAlone,
  "a key that comes as an approval opens is the box's": aKeyThatComesAsAnApprovalOpensIsTheBoxs,
  "a held Enter approves nothing": aHeldEnterApprovesNothing,
  "keys for a withdrawn prompt answer no approval": keysForAWithdrawnPromptAnswerNoApproval,
  "a paste into a menu that takes no text does nothing": aPasteIntoAMenuThatTakesNoTextDoesNothing,
  "approve shows its text sanitized": approveShowsItsTextSanitized,
  "a framed approval numbers the diff and colours its lines": aFramedApprovalNumbersTheDiffAndColoursItsLines,
  "a framed approval folds a long line inside the card": aFramedApprovalFoldsALongLineInsideTheCard,
  "an approval sets in the rows after a line's first": anApprovalSetsInTheRowsAfterALinesFirst,
  "a framed approval's diff fits a terminal that draws it wider": aFramedApprovalsDiffFitsATerminalThatDrawsItWider,
  "a framed approval cuts a long title": aFramedApprovalCutsALongTitle,
  "an approval's question is one line": anApprovalsQuestionIsOneLine,
  "approve off a TTY returns null without reading": approveOffATtyReturnsNullWithoutReading,
  "Ctrl-C in approve rejects and keeps the terminal open": ctrlCInApproveRejectsAndKeepsTheTerminalOpen,
  "an aborted approve returns null": anAbortedApproveReturnsNull,
  "Ctrl-L at a framed readLine redraws it in place, keeping the focus":
    ctrlLAtAFramedReadLineRedrawsItInPlaceKeepingTheFocus,
  "Ctrl-L while the live box takes keys redraws the live rows in place":
    ctrlLWhileTheLiveBoxTakesKeysRedrawsTheLiveRowsInPlace,
  "Ctrl-L in a card or a question redraws it, even in the grace":
    ctrlLInACardOrAQuestionRedrawsItEvenInTheGrace,
  "Ctrl-L in a screen redraws it": ctrlLInAScreenRedrawsIt,
  "Ctrl-L on a plain terminal or off a TTY changes nothing":
    ctrlLOnAPlainTerminalOrOffATtyChangesNothing,
  "Ctrl-L on a later question redraws the panel and the answers above it":
    ctrlLOnALaterQuestionRedrawsThePanelAndTheAnswersAboveIt,
  "Ctrl-L inside a paste neither redraws nor adds text": ctrlLInsideAPasteNeitherRedrawsNorAddsText,
};

/** Run every scenario, printing `{"name", "ok", "error"?}` per line; return how many failed. */
async function main(): Promise<number> {
  let failures = 0;
  for (const [name, run] of Object.entries(SCENARIOS)) {
    try {
      await run();
      console.log(JSON.stringify({ name, ok: true }));
    } catch (error) {
      failures++;
      const text = error instanceof Error ? (error.stack ?? error.message) : String(error);
      console.log(JSON.stringify({ name, ok: false, error: text }));
    }
  }
  return failures;
}

// `import.meta.main` doesn't exist on Node 22.
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === "child") await child();
  // No process.exit: a leaked listener or timer then shows as a hang.
  else process.exitCode = (await main()) ? 1 : 0;
}
