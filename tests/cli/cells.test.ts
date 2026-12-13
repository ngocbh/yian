/** Measuring text by the cells a terminal draws it in (`cells.ts`). */

import { describe, expect, test } from "bun:test";

import { cells, charCells, fitMiddle, mostCells, wrapLine } from "../../src/cli/cells.ts";
import { WIDE_RANGES } from "../../src/cli/wide_cells.ts";

/**
 * Symbols and emoji Unicode gives East Asian Width W that a table of whole blocks counted one cell
 * wide, though terminals draw them two: what a held call's card must measure right.
 */
const WIDE_SYMBOLS =
  "⌚⌛〈〉⏩⏪⏫⏬⏰⏳◽◾☔☕♈♉♊♋♌♍♎♏♐♑♒♓♿⚓⚡⚪⚫⚽⚾⛄⛅⛎⛔⛪⛲⛳⛵⛺⛽✅✊✋✨❌❎❓❔❕❗➕➖➗➰➿⬛⬜⭐⭕🀄🃏🆎🆑🆒🆓🆔" +
  "🆕🆖🆗🆘🆙🆚🈀🈁🈂🈐🈑🈒🈓🈔🈕🈖🈗🈘🈙🈚🈛🈜🈝🈞🈟🈠🈡🈢🈣🈤🈥🈦🈧🈨🈩🈪🈫🈬🈭🈮🈯🈰🈱🈲🈳🈴🈵🈶🈷🈸🈹🈺🈻🉀🉁🉂" +
  "🉃🉄🉅🉆🉇🉈🉐🉑🉠🉡🉢🉣🉤🉥🟠🟡🟢🟣🟤🟥🟦🟧🟨🟩🟪🟫🟰";

describe("a character's cells", () => {
  test("are two for every East Asian Wide or Fullwidth character, the symbols and emoji among them", () => {
    const symbols = Array.from(WIDE_SYMBOLS);
    expect(symbols).toHaveLength(152);
    expect(symbols.filter((char) => charCells(char) !== 2)).toEqual([]);
    // Hangul Jamo Extended-A, small form variants, Kana Supplement, Tangut, and a CJK extension.
    for (const code of [0xa960, 0xfe10, 0xfe50, 0x1b000, 0x17000, 0x2a700, 0x30000]) {
      expect([code.toString(16), charCells(String.fromCodePoint(code))]).toEqual([code.toString(16), 2]);
    }
  });

  test("are one for narrow and ambiguous characters, and none for a combining mark or joiner", () => {
    expect(["a", "é", "①", "→", "│", "…", "🌡"].map(charCells)).toEqual([1, 1, 1, 1, 1, 1, 1]);
    expect(["中", "가", "Ａ", "😀"].map(charCells)).toEqual([2, 2, 2, 2]);
    expect(["́", "‍", "️"].map(charCells)).toEqual([0, 0, 0]);
  });

  test("come from a table of ranges in order, each apart from the next", () => {
    expect(WIDE_RANGES.length % 2).toBe(0);
    for (let i = 0; i < WIDE_RANGES.length; i += 2) {
      expect(WIDE_RANGES[i]!).toBeLessThanOrEqual(WIDE_RANGES[i + 1]!);
      if (i > 0) expect(WIDE_RANGES[i]!).toBeGreaterThan(WIDE_RANGES[i - 1]! + 1);
    }
  });

  test("count in a line, and wrap it", () => {
    expect(cells("✅ ok")).toBe(5);
    expect(wrapLine("✅✅✅", 4)).toEqual([
      [0, 2],
      [2, 3],
    ]);
  });

  test("are at most what some terminal draws: a mark by itself, and what a newer Unicode or glibc has wide", () => {
    // A mark Unicode 14 has, a hexagram, a circled number, a flag's half and an emoji of Unicode 16.
    const wider = ["\u0897", "\u4dc0", "\u3248", "\u{1f1e6}", "\u{1fae9}"];
    expect(wider.map(charCells)).toEqual([0, 1, 1, 1, 1]);
    expect(wider.map(mostCells)).toEqual([1, 2, 2, 2, 2]);
    // An emoji after its variation selector is two wide on some.
    expect([cells("☺️"), cells("☺️", mostCells)]).toEqual([1, 2]);
    expect(["a", "é", "─", "…", "中"].map(mostCells)).toEqual([1, 1, 1, 1, 2]);
    // Counted so in a folded word, in what a row holds already, and in a word that starts one.
    const rows = (text: string) => wrapLine(text, 4, mostCells).map(([start, end]) => text.slice(start, end));
    expect(["䷀䷀䷀", "䷀ ab", "abc ䷀ ab"].map(rows)).toEqual([["䷀䷀", "䷀"], ["䷀", "ab"], ["abc", "䷀", "ab"]]);
  });
});

test("a text too long is cut in its middle, how it starts and ends kept", () => {
  expect(fitMiddle("flows/a.yaml", 12)).toBe("flows/a.yaml");
  expect(fitMiddle("flows/a.yaml", 11)).toBe("flows….yaml");
  expect(fitMiddle("flows/a.yaml", 10)).toBe("flow….yaml");
  // A wide character that fits neither half whole is left out.
  expect(fitMiddle("中中中中中中", 10)).toBe("中中…中中");
  expect(fitMiddle("abc", 1)).toBe("…");
});
