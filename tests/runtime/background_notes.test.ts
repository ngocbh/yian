/** The texts of a background call's notes, cut to fit the run's limits. */

import { describe, expect, test } from "bun:test";

import { cancelNote, endNote, endNoteElsewhere } from "../../src/runtime/background_notes.ts";
import { canonicalTyped } from "../../src/runtime/log.ts";
import { eventBytes } from "../../src/typesys/json.ts";
import { builtinType } from "../../src/typesys/types.ts";
import { fromHost } from "../../src/typesys/values.ts";

/** A call's handle. */
const H = "r/chat/1/0";

/** The run-log bytes of `message` as an event to an `Inbox(Message)`, as a send sizes it. */
function eventSize(message: unknown): number {
  const [wire] = canonicalTyped(fromHost(message, "the event"), builtinType("Message")!);
  return eventBytes(wire.value);
}

test("the end note names its label, handle, outcome and time, and is cut to fit both limits", () => {
  const call = { label: "build 1", handle: H, startedAt: 0 };
  const limits = { now: 40_000, noteChars: 16_000, maxEventBytes: 1024 * 1024 };
  const ok = endNote(call, { outcome: "done", text: "ok", result: "ok" }, limits);
  expect(ok.text).toBe(`build 1 (handle \`${H}\`) ended after 40 s: done.\n\nok`);
  expect(ok.message).toEqual({ role: "user", author: "build 1", parts: [{ type: "text", text: ok.text }] });
  expect(endNote(call, { outcome: "failed", text: "boom", result: "boom" }, limits).text).toContain("ended after 40 s: failed.\n\nboom");
  // Cut at the note's characters, which a surrogate pair counts as one; the result stays whole.
  const cut = endNote(call, { outcome: "done", text: "x".repeat(20), result: "x".repeat(20) }, { ...limits, noteChars: 10 });
  // The cut points to background_wait, which returns the whole result.
  expect(cut.text.endsWith("\n\nxxxxxxxxxx\n… cut at 10 characters; background_wait with its handle returns all of it")).toBe(true);
  expect(cut.result).toBe("x".repeat(20));
  const faces = endNote(call, { outcome: "done", text: "😀".repeat(20), result: "😀" }, { ...limits, noteChars: 10 });
  expect(faces.text.endsWith(`\n\n${"😀".repeat(10)}\n… cut at 10 characters; background_wait with its handle returns all of it`)).toBe(true);
  // Cut further until the message fits the run's events, as long as fits; the result too.
  const wide = endNote(call, { outcome: "done", text: "é".repeat(5000), result: "é".repeat(5000) }, { ...limits, maxEventBytes: 2_000 });
  expect(eventSize(wide.message)).toBeLessThanOrEqual(2_000);
  const kept = Number(/… cut at (\d+) characters; background_wait with its handle returns all of it$/.exec(wide.text)![1]);
  const head = wide.text.slice(0, wide.text.indexOf("é"));
  const cutAfter = (chars: number) => `${head}${"é".repeat(chars)}\n… cut at ${chars} characters; background_wait with its handle returns all of it`;
  expect(wide.text).toBe(cutAfter(kept));
  expect(eventSize({ ...wide.message, parts: [{ type: "text", text: cutAfter(kept + 1) }] })).toBeGreaterThan(2_000);
  expect(wide.result.length).toBeLessThan(5000);
  expect(eventBytes(wide.result)).toBeLessThanOrEqual(2_000);
  expect(wide.result.endsWith(" characters")).toBe(true);
  // A head over the limit is cut too.
  const tight = endNote(call, { outcome: "done", text: "ok", result: "ok" }, { ...limits, maxEventBytes: 120 });
  expect(eventSize(tight.message)).toBeLessThanOrEqual(120);
  expect(tight.text).toMatch(/^build 1 \(handle .*\n… cut at \d+ characters$/s);
});

describe("an end note for another run's agent", () => {
  const call = { label: "build 1", handle: H, startedAt: 0 };
  const REST = "; background_wait with its handle returns all of it";
  const MB = 1024 * 1024;

  test.each([
    ["by its characters", "x".repeat(20), { noteChars: 10, maxEventBytes: MB }],
    ["to no characters", "x".repeat(20), { noteChars: 0, maxEventBytes: MB }],
    ["between blank lines", "a\n\nb\n\nc\n\nd", { noteChars: 4, maxEventBytes: MB }],
    ["by the event's bytes", "é".repeat(5000), { noteChars: 16_000, maxEventBytes: 2_000 }],
    ["after a lone surrogate", `\ud800${"😀".repeat(20)}`, { noteChars: 10, maxEventBytes: MB }],
    ["though its result quotes a cut note", `x\n… cut at 1 characters${REST}`, { noteChars: 30, maxEventBytes: MB }],
  ])("cut %s, ends with where it was cut", (_name, text, limits) => {
    // A run id, which a handle starts with, may hold a blank line.
    for (const [from, now] of [[call, 40_000], [call, null], [{ ...call, handle: `a\n\nb/${H}` }, 40_000]] as const) {
      const note = endNote(from, { outcome: "done", text, result: text }, { ...limits, now });
      expect(note.text).toEndWith(REST);
      const cut = note.text.slice(0, -REST.length);
      expect(endNoteElsewhere(from, note.message, note.result, limits)).toEqual({ message: { ...note.message, parts: [{ type: "text", text: cut }] }, cut: true });
    }
  });

  test.each(["ok", "", "a\n\nb", `x\n… cut at 1 characters${REST}`])("is the same when it holds its whole result, as %j", (text) => {
    const limits = { noteChars: 16_000, maxEventBytes: MB };
    for (const from of [call, { ...call, handle: `a\n\nb/${H}` }]) {
      const note = endNote(from, { outcome: "done", text, result: text }, { ...limits, now: null });
      expect(endNoteElsewhere(from, note.message, note.result, limits)).toEqual({ message: note.message, cut: false });
    }
  });

  test("keeps its text when the event had no room for the way to the rest", () => {
    const limits = { noteChars: 16_000, maxEventBytes: 160 };
    const { message, text, result } = endNote(call, { outcome: "done", text: "x".repeat(50), result: "x".repeat(50) }, { ...limits, now: null });
    expect(text).toMatch(/\n\nx+\n… cut at \d+ characters$/);
    expect(endNoteElsewhere(call, message, result, limits)).toEqual({ message, cut: true });
  });

  test("keeps its text when its head was cut, or when it isn't what yian writes of the result", () => {
    const tight = { noteChars: 16_000, maxEventBytes: 120 };
    const head = endNote(call, { outcome: "done", text: "ok", result: "ok" }, { ...tight, now: 40_000 });
    expect(endNoteElsewhere(call, head.message, head.result, tight)).toEqual({ message: head.message, cut: true });
    const limits = { noteChars: 10, maxEventBytes: MB };
    const { message } = endNote(call, { outcome: "done", text: "x".repeat(20), result: "" }, { ...limits, now: null });
    expect(endNoteElsewhere(call, message, "y".repeat(20), limits)).toEqual({ message, cut: true });
  });
});

test("a lone surrogate in a call's text or result is made U+FFFD, so the note can be written", () => {
  const call = { label: "build 1", handle: H, startedAt: 0 };
  const note = endNote(call, { outcome: "done", text: "a\ud800b", result: "c\udc00" }, { noteChars: 16_000, maxEventBytes: 1024 * 1024, now: 0 });
  expect(note.text.endsWith("\n\na�b")).toBe(true);
  expect(note.result).toBe("c�");
  expect(eventSize(note.message)).toBeGreaterThan(0);
});

test("a cancel note is a quiet action signed by the label: how long the call ran, and who or what cancelled it", () => {
  const call = { label: "build 1", handle: H, tool: "build", startedAt: 0 };
  const limits = { noteChars: 16_000, maxEventBytes: 1024 * 1024 };
  const summary = (note: object) => (note as { parts: { summary: string }[] }).parts[0]!.summary;
  expect(cancelNote(call, "host", 40_000, limits)).toEqual({
    role: "user",
    author: "build 1",
    parts: [{ type: "action", tool: "background", summary: `build 1 (handle \`${H}\`) was cancelled after 40 s: the host cancelled it.`, arguments: { handle: H, tool: "build" } }],
  });
  expect(summary(cancelNote(call, "interrupt", 2_600, limits))).toBe(`build 1 (handle \`${H}\`) was cancelled after 3 s: an interrupt cancelled it.`);
  expect(summary(cancelNote(call, "stop", 0, limits))).toBe(`build 1 (handle \`${H}\`) was cancelled after 0 s: the run was stopped.`);
  // With no time it says none; a head over the run's events is cut to fit.
  expect(summary(cancelNote(call, "stop", null, limits))).toBe(`build 1 (handle \`${H}\`) was cancelled: the run was stopped.`);
  const tight = cancelNote(call, "host", 40_000, { ...limits, maxEventBytes: 200 });
  expect([eventSize(tight) <= 200, summary(tight)]).toEqual([true, expect.stringMatching(/^build 1 \(handle .*\n… cut at \d+ characters$/s)]);
});
