/**
 * A terminal whose window can be resized, for tests: what is written goes into rows with a
 * scrollback, and a resize moves them as the terminals of one kind do. `ResizingOutput` is a fake
 * TTY drawn on one.
 *
 * `screen` (`terminal_both_runtimes.ts`) replays a text at one size; this one keeps its rows
 * between writes, so a resize meets what is on the screen.
 */

import { FakeOutput } from "../cli/terminal_both_runtimes.ts";

/**
 * What a terminal does with its rows in a narrower or wider window:
 * - `text`: wraps them again, the cursor staying on its character (tmux from 2.9, kitty, VTE);
 * - `bottom`: wraps them again, the cursor staying as many rows above the last one (xterm.js, which
 *   now and then has the cursor or a wrapped row elsewhere);
 * - `cut`: cuts them, the cursor staying on its row (xterm).
 */
export type Kind = "text" | "bottom" | "cut";

/** A row: its cells (a wide character's second is empty), and whether it goes on from the row above. */
interface Row {
  cells: string[];
  wrapped: boolean;
}

/** The cells `char` takes: 2 for an emoji, or CJK and fullwidth; 0 for a mark on the one before it. */
function width(char: string): number {
  if (/^[\p{Mn}\p{Me}‍︀-️]$/u.test(char)) return 0;
  return /^[\p{Emoji_Presentation}　-鿿가-힣＀-｠]$/u.test(char) ? 2 : 1;
}

export class ResizingScreen {
  #rows: Row[] = [{ cells: [], wrapped: false }];
  /** How many of the rows are in the scrollback; the screen starts after them. */
  #scrolled = 0;
  #row = 0;
  #col = 0;
  #columns: number;
  #height: number;
  readonly #kind: Kind;

  constructor(columns: number, height: number, kind: Kind) {
    this.#columns = columns;
    this.#height = height;
    this.#kind = kind;
  }

  /** The rows in the scrollback, oldest first. */
  get scrollback(): string[] {
    return this.#text(0, this.#scrolled);
  }

  /** The rows on the screen, without the blank ones at its end. */
  get rows(): string[] {
    const rows = this.#text(this.#scrolled, this.#rows.length);
    while (rows.at(-1) === "") rows.pop();
    return rows;
  }

  /** Where the cursor is on the screen. */
  get cursor(): { row: number; col: number } {
    return { row: this.#row - this.#scrolled, col: this.#col };
  }

  #text(from: number, to: number): string[] {
    return this.#rows.slice(from, to).map((row) => row.cells.join("").trimEnd());
  }

  write(text: string): void {
    for (const [, priv, args, command, char] of text.matchAll(/\x1b\[([?]?)([0-9;]*)([A-Za-z])|([\s\S])/gu)) {
      const n = Number(args || "1");
      if (char !== undefined) this.#put(char);
      else if (priv === "?" || command === "m") continue;
      else if (command === "A") this.#row = Math.max(this.#scrolled, this.#row - n);
      else if (command === "G") this.#col = Math.min(n, this.#columns) - 1;
      else if (command === "J" && args === "" && this.#kind === "text" && this.#row === this.#scrolled && this.#col === 0) {
        // tmux takes an erase from the screen's first cell as a clear: the screen goes to the scrollback.
        while (this.#rows.length > this.#scrolled + 1 && this.#rows.at(-1)!.cells.length === 0) this.#rows.pop();
        this.#row = this.#scrolled = this.#rows.push({ cells: [], wrapped: false }) - 1;
      } else if ((command === "K" || command === "J") && args === "") {
        this.#cells().length = Math.min(this.#cells().length, this.#col);
        // xterm.js marks the row that goes on, so clearing it parts it from the row above; others
        // mark the row above.
        if (this.#kind === "bottom" && this.#col === 0) this.#rows[this.#row]!.wrapped = false;
        if (command === "J") this.#rows.length = this.#row + 1;
      } else throw new Error(`the resizing screen doesn't know ESC[${priv}${args}${command}`);
    }
  }

  /** The cells of the cursor's row. */
  #cells(): string[] {
    return this.#rows[this.#row]!.cells;
  }

  #put(char: string): void {
    if (char === "\r") this.#col = 0;
    else if (char === "\n") this.#down(false);
    else {
      const wide = width(char);
      if (wide === 0) {
        this.#cells()[this.#col - 1] += char;
        return;
      }
      if (this.#col + wide > this.#columns) {
        this.#down(true);
        this.#col = 0;
      }
      const cells = this.#cells();
      while (cells.length < this.#col) cells.push(" ");
      cells.splice(this.#col, wide, char, ...(wide === 2 ? [""] : []));
      this.#col += wide;
    }
  }

  /** Down one row, which goes on from this one when `wrapped`; past the last, the top one scrolls off. */
  #down(wrapped: boolean): void {
    this.#row++;
    while (this.#rows.length <= this.#row) this.#rows.push({ cells: [], wrapped: false });
    this.#rows[this.#row]!.wrapped = wrapped;
    this.#scrolled = Math.max(this.#scrolled, this.#row - this.#height + 1);
  }

  /** Make the window `columns` wide and `height` rows high. */
  resize(columns: number, height: number): void {
    // Lower: the rows below the cursor go first, then the top ones go into the scrollback. Higher:
    // rows come back from there, in xterm.js only when the cursor is on the last row.
    while (this.#rows.length > this.#scrolled + height && this.#rows.length > this.#row + 1) this.#rows.pop();
    const back = this.#kind !== "bottom" || this.#row === this.#scrolled + this.#height - 1;
    if (height < this.#height) this.#scrolled = Math.max(this.#scrolled, this.#rows.length - height);
    else if (back) this.#scrolled = Math.min(this.#scrolled, Math.max(0, this.#rows.length - height));
    this.#height = height;
    if (columns === this.#columns) return;
    // For xterm.js, the last row is the screen's, blank or not.
    const blank = this.#kind === "bottom" ? this.#scrolled + height - this.#rows.length : 0;
    for (let i = 0; i < blank; i++) this.#rows.push({ cells: [], wrapped: false });
    if (this.#kind === "cut") for (const row of this.#rows) row.cells.length = Math.min(row.cells.length, columns);
    else this.#reflow(columns);
    this.#columns = columns;
    this.#col = Math.min(this.#col, columns - 1);
  }

  #reflow(columns: number): void {
    const lines: Row[][] = [];
    for (const row of this.#rows) {
      if (row.wrapped && lines.length > 0) lines.at(-1)!.push(row);
      else lines.push([row]);
    }
    const bottom = this.#kind === "bottom";
    const rows: Row[] = [];
    let first = this.#rows.length;
    let cursor = this.#row;
    let fromEnd = 0;
    // From the last line up. xterm.js moves the cursor down with each row a line adds and leaves the
    // line the cursor is on then as it is, which needn't be its own.
    for (const line of lines.reverse()) {
      first -= line.length;
      const at = bottom && columns < this.#columns ? cursor : this.#row;
      const holds = at >= first && at < first + line.length;
      if (holds && bottom) {
        rows.unshift(...line.map(({ cells, wrapped }) => ({ cells: cells.slice(0, columns), wrapped })));
        continue;
      }
      const wrapped = wrap(line, columns, holds ? (at - first) * this.#columns + this.#col : 0);
      rows.unshift(...wrapped.rows);
      if (bottom) cursor += wrapped.rows.length - line.length;
      else if (holds) [fromEnd, this.#col] = [rows.length - wrapped.row, wrapped.col];
    }
    if (bottom && this.#scrolled === 0) {
      // On a screen with nothing scrolled off, it drops a row from the end for each the cursor moves.
      const moved = Math.min(cursor, this.#height - 1) - this.#row;
      rows.length = Math.min(rows.length, this.#height + cursor - this.#row - moved);
    }
    this.#rows = rows;
    this.#scrolled = Math.max(0, rows.length - this.#height);
    this.#row = Math.max(this.#scrolled, bottom ? cursor : rows.length - fromEnd);
  }
}

/** The rows `line` takes on a `columns`-wide terminal, and where its cell `at` goes. */
function wrap(line: Row[], columns: number, at: number): { rows: Row[]; row: number; col: number } {
  const cells = line.flatMap((row) => row.cells);
  while (cells.length < at) cells.push(" ");
  const rows: Row[] = [{ cells: [], wrapped: false }];
  let spot: [number, number] | null = null;
  for (const [i, cell] of cells.entries()) {
    const wide = cells[i + 1] === "" ? 2 : 1;
    if (cell !== "" && rows.at(-1)!.cells.length + wide > columns) rows.push({ cells: [], wrapped: true });
    if (i === at) spot = [rows.length - 1, rows.at(-1)!.cells.length];
    rows.at(-1)!.cells.push(cell);
  }
  const [row, col] = spot ?? [rows.length - 1, rows.at(-1)!.cells.length];
  return { rows, row, col };
}

/**
 * A fake TTY drawn on a `ResizingScreen` of `kind`; `resize` resizes both, then emits `resize`. What
 * is written while the alternate screen is up isn't drawn.
 */
export class ResizingOutput extends FakeOutput {
  readonly screen: ResizingScreen;
  #alternate = false;

  constructor(columns: number, rows: number, kind: Kind) {
    super({ columns });
    this.rows = rows;
    this.screen = new ResizingScreen(columns, rows, kind);
  }

  override write(chunk: unknown, encoding?: unknown, callback?: unknown): boolean {
    for (const part of String(chunk).split(/(\x1b\[\?1049[hl])/)) {
      if (part.startsWith("\x1b[?1049")) this.#alternate = part.endsWith("h");
      else if (!this.#alternate) this.screen.write(part);
    }
    return super.write(chunk, encoding, callback);
  }

  resize(columns: number, rows: number): void {
    this.screen.resize(columns, rows);
    this.columns = columns;
    this.rows = rows;
    this.emit("resize");
  }
}
