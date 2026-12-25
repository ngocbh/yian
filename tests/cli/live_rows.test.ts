/**
 * The live rows (`live_rows.ts`): each frame one synchronized write that repaints only the rows
 * that changed, over the old ones, read back through the test screen.
 */

import { describe, expect, test } from "bun:test";

import { layout, LiveRows, liveRows, SYNC_OFF, SYNC_ON } from "../../src/cli/live_rows.ts";
import { type Kind, ResizingOutput } from "../helpers/resizing_screen.ts";
import { FakeOutput, screen } from "./terminal_both_runtimes.ts";

const COLUMNS = 20;

/** Live rows on a fake output `COLUMNS` wide, and the writes each flush made. */
function setup() {
  const output = new FakeOutput({ columns: COLUMNS });
  const live = new LiveRows(output);
  const writes: string[] = [];
  type Cursor = { line: number; before: string } | null;
  const draw = (lines: string[], cursor: Cursor = null) => {
    const before = output.text.length;
    live.draw(lines, cursor);
    const text = output.text.slice(before);
    if (text !== "") writes.push(text);
    return text;
  };
  return { output, live, writes, draw, view: () => screen(output.text, COLUMNS) };
}

describe("a frame", () => {
  test("is one write wrapped in synchronized output, the cursor hidden while it draws", () => {
    const { output, draw } = setup();
    const text = draw(["one", "two"]);
    expect(output.writes).toBe(1);
    expect(text.startsWith(`${SYNC_ON}\x1b[?25l`)).toBe(true);
    expect(text.endsWith(SYNC_OFF)).toBe(true);
  });

  test("that keeps the row count clears nothing below and rewrites only the changed row", () => {
    const { draw, view } = setup();
    draw(["head", "· spin 1s", "box", "hint"]);
    const text = draw(["head", "✢ spin 1s", "box", "hint"]);
    expect(text).not.toContain("\x1b[J");
    expect(text).toContain("✢ spin 1s");
    expect(text).not.toContain("head");
    expect(text).not.toContain("box");
    expect(text).not.toContain("hint");
    expect(view().rows).toEqual(["head", "✢ spin 1s", "box", "hint"]);
  });

  test("writes nothing when nothing changed", () => {
    const { draw, writes } = setup();
    draw(["a", "b"]);
    draw(["a", "b"]);
    expect(writes).toHaveLength(1);
  });

  test("with fewer rows clears what is left below, once", () => {
    const { draw, view } = setup();
    draw(["a", "b", "c"]);
    const text = draw(["a"]);
    expect(text.match(/\x1b\[J/g)).toHaveLength(1);
    expect(view().rows).toEqual(["a"]);
  });

  test("with no rows leaves the cursor where the rows began", () => {
    const { draw, view } = setup();
    draw(["x"]);
    draw(["a", "b", "c"]);
    draw([]);
    expect(view().rows).toEqual([]);
    expect(view().cursor).toEqual({ row: 0, col: 0 });
  });

  test("clears what is left of a shorter row, but never after a row that fills the width", () => {
    const { draw, view } = setup();
    draw(["a long row here"]);
    expect(draw(["short"])).toContain("short\x1b[K");
    const full = "x".repeat(COLUMNS);
    expect(draw([full])).not.toContain(`${full}\x1b[K`);
    expect(view().rows).toEqual([full]);
  });

  test("places the cursor after `before` on its line and shows it", () => {
    const { draw, view } = setup();
    const text = draw(["top", "│ > hi", "bottom"], { line: 1, before: "│ > hi" });
    expect(view().cursor).toEqual({ row: 1, col: 6 });
    expect(text.endsWith(`\x1b[?25h${SYNC_OFF}`)).toBe(true);
  });
});

describe("staged rows", () => {
  test("are printed for good above the live rows in the same write", () => {
    const { live, output, draw, view } = setup();
    draw(["spin", "box"]);
    live.stage(["printed"]);
    draw(["spin", "box"]);
    expect(output.writes).toBe(2);
    expect(view().rows).toEqual(["printed", "spin", "box"]);
  });

  test("the screen shows already at the live rows' top are left as they are", () => {
    const { live, draw, view } = setup();
    draw(["line 1", "line 2", "partial", "spin"]);
    live.stage(["line 1"]);
    const text = draw(["line 2", "line 3", "partial!", "spin"]);
    expect(text).not.toContain("line 1");
    expect(text).not.toContain("line 2");
    expect(text).not.toContain("\x1b[J");
    expect(view().rows).toEqual(["line 1", "line 2", "line 3", "partial!", "spin"]);
  });

  test("kept in place move the cursor down with the rows under them", () => {
    const { live, draw, view } = setup();
    draw(["a", "b", "c"], { line: 1, before: "b" });
    live.stage(["a"]);
    // Nothing changes on screen: the cursor goes down a row, to "c" where it now is.
    draw(["b", "c"], { line: 1, before: "c" });
    expect(view().cursor).toEqual({ row: 2, col: 1 });
  });

  test("wait for the next flush", () => {
    const { live, output, view } = setup();
    live.stage(["later"]);
    expect(output.text).toBe("");
    live.flush();
    expect(view().rows).toEqual(["later"]);
  });
});

describe("after a resize", () => {
  test("a frame erases from the live rows' top and draws them all", () => {
    const { live, draw, view } = setup();
    draw(["a", "b"]);
    live.lose();
    const text = draw(["a", "b"]);
    expect(text).toContain("\x1b[J");
    expect(view().rows).toEqual(["a", "b"]);
  });

  test("a frame at a new width starts over as well", () => {
    const { output, draw } = setup();
    draw(["a", "b"]);
    output.columns = 30;
    expect(draw(["a", "b"])).toContain("\x1b[J");
  });

  test("a frame at a new height starts over as well, and one at the same size doesn't", () => {
    const { output, draw, view } = setup();
    output.rows = 10;
    draw(["a", "b"]);
    expect(draw(["a", "b"])).toBe("");
    output.rows = 5;
    expect(draw(["a", "b"])).toContain("\x1b[J");
    expect(view().rows).toEqual(["a", "b"]);
    expect(draw(["a", "b"])).toBe("");
  });
});

/** The kinds of terminal, by what they do with their rows in a resize. */
const KINDS: Kind[] = ["text", "bottom", "cut"];

describe.each(KINDS)("in a lower window (%s)", (kind) => {
  const rows = Array.from({ length: 10 }, (_, i) => `row ${i + 1}`);
  const box = ["top", "> hi", "bottom"];
  const cursor = (lines: string[]) => ({ line: lines.length - 2, before: "> hi" });

  /** Ten rows and a box drawn in a window 14 high, under two printed rows; then one 8 high. */
  function lowered() {
    const output = new ResizingOutput(COLUMNS, 14, kind);
    const live = new LiveRows(output);
    live.stage(["printed 1", "printed 2"]);
    live.draw([...rows, ...box], cursor([...rows, ...box]));
    expect(live.scrolledOff()).toBe(0);
    output.resize(COLUMNS, 8);
    return { output, live };
  }

  test("tells how many lines the terminal scrolled off, and the next frame leaves them there", () => {
    const { output, live } = lowered();
    const { screen } = output;
    // Eight rows hold the cursor's and seven above it: the first four of the twelve went.
    expect(live.scrolledOff()).toBe(4);
    const kept = [...rows.slice(4), ...box];
    live.draw(kept.slice(-7), cursor(kept.slice(-7)));
    expect(screen.scrollback).toEqual(["printed 1", "printed 2", ...rows.slice(0, 4)]);
    expect(screen.rows).toEqual([...rows.slice(6), ...box]);
    expect(live.scrolledOff()).toBe(0);
  });

  test("the next frame goes up only as far as the lower window reaches, should it be high again", () => {
    const { output, live } = lowered();
    const { screen } = output;
    // The window is high again before the frame for the low one comes.
    screen.resize(COLUMNS, 14);
    live.draw(box, cursor(box));
    const all = [...screen.scrollback, ...screen.rows];
    expect(all).toEqual(["printed 1", "printed 2", ...rows.slice(0, 4), ...box]);
  });
});

test("an output that tells no height has no line scrolled off", () => {
  const { output, live, draw } = setup();
  draw(Array.from({ length: 40 }, (_, i) => `${i}`));
  output.columns = 10;
  expect(live.scrolledOff()).toBe(0);
});

test("a line of which only some rows scrolled off isn't counted", () => {
  const output = new ResizingOutput(COLUMNS, 10, "cut");
  const live = new LiveRows(output);
  // Two rows each, the cursor on the last.
  live.draw(["a", "b", "c"].map((char) => char.repeat(COLUMNS + 1)), { line: 2, before: "c".repeat(COLUMNS + 1) });
  output.resize(COLUMNS, 3);
  expect(live.scrolledOff()).toBe(1);
});

test.each(KINDS)("a question that a wider window joins again keeps each row above it (%s)", (kind) => {
  const output = new ResizingOutput(COLUMNS, 6, kind);
  const { screen } = output;
  const live = new LiveRows(output);
  live.stage(["printed 1", "printed 2"]);
  // Two rows, then one; and the next question three, then two.
  const all = () => [...screen.scrollback, ...screen.rows];
  for (const [question, columns] of [["q".repeat(30), 40], ["r".repeat(90), 50]] as const) {
    live.draw([question], { line: 0, before: question });
    output.resize(columns, 6);
    live.draw([question], { line: 0, before: question });
    expect(all().slice(0, 2)).toEqual(["printed 1", "printed 2"]);
    expect(all().slice(-Math.ceil(question.length / columns)).join("")).toBe(question);
  }
});

describe("after a rerender", () => {
  test("the next frame goes up to the live rows' top, clears below and draws every row", () => {
    const { output, live, draw, view, writes } = setup();
    output.write("printed for good\r\n");
    draw(["reply", "spin", "box"], { line: 2, before: "b" });
    live.rerender();
    const text = draw(["reply", "spin", "box"], { line: 2, before: "b" });
    expect(writes).toHaveLength(2);
    expect(text.startsWith(`${SYNC_ON}\x1b[?25l\x1b[2A\r\x1b[K\x1b[2G\x1b[J`)).toBe(true);
    expect(text).not.toContain("\x1b[2J");
    expect(text).not.toContain("\x1b[3J");
    expect(text).not.toContain("printed for good");
    for (const row of ["reply", "spin", "box"]) expect(text.split(row)).toHaveLength(2);
    expect(view().rows).toEqual(["printed for good", "reply", "spin", "box"]);
    expect(view().scrollback).toEqual([]);
    expect(view().cursor).toEqual({ row: 3, col: 1 });
  });

  test("draws the rows printed last again, and frames go on from there", () => {
    const { output, live, draw, view } = setup();
    live.stage(["above"]);
    live.flush();
    const mark = live.printed;
    live.stage(["card"]);
    draw(["one", "two"]);
    live.rerender(live.printed - mark);
    const before = output.text.length;
    live.flush();
    const text = output.text.slice(before);
    expect(text).toContain("\x1b[2A\r\x1b[K\x1b[2G\x1b[J");
    expect(text).not.toContain("above");
    for (const row of ["card", "one", "two"]) expect(text.split(row)).toHaveLength(2);
    expect(view().rows).toEqual(["above", "card", "one", "two"]);
    const next = draw(["one", "six"]);
    expect(next).not.toContain("\x1b[J");
    expect(view().rows).toEqual(["above", "card", "one", "six"]);
    // The card was drawn again, not printed anew.
    expect(live.printed).toBe(mark + 1);
  });

  test("draws no more rows than the screen holds, so none goes to the scrollback twice", () => {
    const { output, live, draw } = setup();
    output.rows = 10;
    const card = Array.from({ length: 12 }, (_, i) => `card${i + 1}`);
    const box = ["top", "> hi", "bottom", "hint"];
    live.stage(card);
    draw(box, { line: 1, before: "> hi" });
    const shown = screen(output.text, COLUMNS, 10);
    for (let press = 0; press < 3; press++) {
      live.rerender(card.length);
      live.flush();
    }
    const after = screen(output.text, COLUMNS, 10);
    expect(after.scrollback).toEqual(shown.scrollback);
    expect(after.scrollback).toEqual(card.slice(0, 6));
    expect(after.rows).toEqual(shown.rows);
    expect(after.cursor).toEqual(shown.cursor);
  });

  test("after the width changed, draws only the live rows, not those laid out before", () => {
    const { output, live, draw, view } = setup();
    live.stage(["card"]);
    draw(["one", "two"]);
    output.columns = 30;
    live.rerender(1);
    const before = output.text.length;
    live.flush();
    const text = output.text.slice(before);
    expect(text).toContain("\x1b[1A\r\x1b[K\x1b[2G\x1b[J");
    expect(text).not.toContain("card");
    expect(view().rows).toEqual(["card", "one", "two"]);
    // A frame at the new width doesn't make them safe to draw again either.
    live.rerender(1);
    live.flush();
    expect(output.text.slice(before)).not.toContain("card");
    // Rows printed at the new width are.
    live.stage(["new"]);
    draw(["one", "two"]);
    live.rerender(1);
    const again = output.text.length;
    live.flush();
    expect(output.text.slice(again)).toContain("new");
    expect(view().rows).toEqual(["card", "new", "one", "two"]);
  });

  test("after a resize, draws only the live rows", () => {
    const { output, live, draw } = setup();
    live.stage(["card"]);
    draw(["one", "two"]);
    live.lose();
    live.rerender(1);
    const before = output.text.length;
    live.flush();
    const text = output.text.slice(before);
    expect(text).toContain("\x1b[1A\r\x1b[K\x1b[2G\x1b[J");
    expect(text).not.toContain("card");
  });

  test("draws only the rows above that are still on the screen", () => {
    const { output, live, draw } = setup();
    output.rows = 3;
    live.stage(["c1", "c2", "c3"]);
    draw(["a"]);
    live.rerender(3);
    const before = output.text.length;
    live.flush();
    const text = output.text.slice(before);
    expect(text).toContain("\x1b[2A\r\x1b[K\x1b[2G\x1b[J");
    expect(text).not.toContain("c1");
    for (const row of ["c2", "c3", "a"]) expect(text.split(row)).toHaveLength(2);
  });
});

test("a line wider than the terminal takes the rows it wraps onto", () => {
  expect(layout("x".repeat(25), COLUMNS, -1)).toMatchObject({ rows: 2, end: 5 });
  const { draw, view } = setup();
  draw(["x".repeat(25), "next"]);
  draw(["x".repeat(25), "then"]);
  expect(view().rows).toEqual(["x".repeat(COLUMNS), "xxxxx", "then"]);
});

test("a wide character wrapped at the last column leaves no old cell behind it", () => {
  const { draw, view } = setup();
  draw(["y".repeat(COLUMNS)]);
  draw([`${"x".repeat(COLUMNS - 1)}日本`]);
  expect(view().rows).toEqual(["x".repeat(COLUMNS - 1), "日本"]);
});

describe("the cursor", () => {
  test("stays hidden after a frame that doesn't place it while hidden, and shows once not", () => {
    const { live, draw, view } = setup();
    live.hideCursor(true);
    draw(["a"]);
    expect(view().modes.at(-1)).toBe("?25l");
    live.hideCursor(false);
    live.flush();
    expect(view().modes.at(-1)).toBe("?25h");
    expect(live.cursorHidden).toBe(false);
  });
});

test("one output has one set of live rows, shared by all that draw on it", () => {
  const output = new FakeOutput();
  expect(liveRows(output)).toBe(liveRows(output));
  expect(liveRows(new FakeOutput())).not.toBe(liveRows(output));
});
