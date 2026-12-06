/**
 * The image budget of a model request. Past `MODEL_MAX_IMAGE_BYTES` of inline image data, the
 * oldest images become a short note until the request holds at most `MODEL_IMAGE_TARGET_BYTES`.
 * Sizes here are base64 characters: an image of `"A".repeat(8)` is 8 bytes.
 */

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";

import { BUILTIN, forget, install } from "../../src/defaults.ts";
import { MediaPart, Message, type Part, Request, TextPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { AgentSteps, boundImages, IMAGE_REMOVED, writeRunFile } from "../../src/nodes/agent/context.ts";
import { callModel } from "../../src/nodes/agent/live.ts";
import { textReply } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-agent-image-budget-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

beforeEach(() => install({ ...BUILTIN, modelRetries: 0, modelMaxImageBytes: 20, modelImageTargetBytes: 10 }));
afterEach(forget);

/** An inline image of `size` bytes whose data starts with `letter`, so each image is told apart. */
function image(letter: string, size = 8, mime = "image/png"): MediaPart {
  return new MediaPart({ mime, data: letter.repeat(size) });
}

/** A request of one user message per item of `parts`. */
function request(...parts: Part[][]): Request {
  return new Request({ messages: parts.map((items) => new Message({ role: "user", parts: items })) });
}

/** Each message's parts as `text:<text>` or `<mime>:<first data letter or url>`. */
function shape(sent: Request): string[][] {
  return sent.messages.map((message) =>
    message.parts.map((part) => {
      if (part instanceof TextPart) return part.text === IMAGE_REMOVED ? "removed" : `text:${part.text}`;
      if (part instanceof MediaPart) return `${part.mime}:${part.data?.[0] ?? part.url}`;
      return part.type;
    }),
  );
}

test("a request whose images stay under the high mark is sent as is", () => {
  const sent = request([new TextPart("look"), image("A")], [image("B")]);
  expect(boundImages(sent, 20, 10)).toBe(sent);
});

test("past the high mark the oldest images become the note, down to the low mark", () => {
  // 8 + 8 + 8 = 24 passes 20; dropping A (16) and B (8) gets under 10.
  const sent = request([new TextPart("first"), image("A")], [image("B"), new TextPart("second")], [image("C")]);
  expect(shape(boundImages(sent, 20, 10))).toEqual([
    ["text:first", "removed"],
    ["removed", "text:second"],
    ["image/png:C"],
  ]);
});

test("an image added under the next trigger keeps the replaced prefix the same", () => {
  const first = boundImages(request([image("A")], [image("B")], [image("C")]), 20, 10);
  // C and D make 16, under 20, so the cut stays after B.
  const second = boundImages(request([image("A")], [image("B")], [image("C")], [image("D")]), 20, 10);
  expect(shape(second).slice(0, 3)).toEqual(shape(first));
  expect(shape(second)).toEqual([["removed"], ["removed"], ["image/png:C"], ["image/png:D"]]);
  // E makes 24 past C, so the cut moves in one step past C and D.
  const third = boundImages(request([image("A")], [image("B")], [image("C")], [image("D")], [image("E")]), 20, 10);
  expect(shape(third)).toEqual([["removed"], ["removed"], ["removed"], ["removed"], ["image/png:E"]]);
});

test("a PDF and a URL image neither count nor get replaced", () => {
  const pdf = new MediaPart({ mime: "application/pdf", data: "P".repeat(100) });
  const linked = new MediaPart({ mime: "image/png", url: "https://example.com/a.png" });
  const under = request([pdf, linked, image("A")], [image("B")]);
  expect(boundImages(under, 20, 10)).toBe(under);

  const over = request([pdf, linked, image("A")], [image("B")], [image("C")]);
  expect(shape(boundImages(over, 20, 10))).toEqual([
    ["application/pdf:P", "image/png:https://example.com/a.png", "removed"],
    ["removed"],
    ["image/png:C"],
  ]);
});

test("an image's media type counts whatever its case", () => {
  const sent = request([image("A", 8, "IMAGE/PNG")], [image("B", 8, "Image/Jpeg")], [image("C")]);
  expect(shape(boundImages(sent, 20, 10))).toEqual([["removed"], ["removed"], ["image/png:C"]]);
});

test("a low mark above the high mark still bounds the request at the high mark", () => {
  // 24 passes 20; cut to at most 20, which drops only A.
  const sent = request([image("A")], [image("B")], [image("C")]);
  expect(shape(boundImages(sent, 20, 100))).toEqual([["removed"], ["image/png:B"], ["image/png:C"]]);
});

test("the bounded request keeps each message's role and author and the request's tools", () => {
  const message = new Message({ role: "user", parts: [image("A")], author: "ann" });
  const other = new Message({ role: "user", parts: [image("B"), image("C")] });
  const sent = new Request({ messages: [message, other], toolChoice: "none" });
  const bounded = boundImages(sent, 20, 10);
  expect(bounded.messages[0]!.role).toBe("user");
  expect(bounded.messages[0]!.author).toBe("ann");
  expect(bounded.toolChoice).toBe("none");
});

// --- through a model call --- //

const CONFIG = { provider: "anthropic", model: "claude-test" };

test("a model call sends the bounded request, its marks read from the settings", async () => {
  const model = new ScriptedModel([textReply("ok")], CONFIG);
  await callModel(null, model, request([image("A")], [image("B")], [image("C")]), { purpose: "chat" });
  expect(shape(model.requests[0]!)).toEqual([["removed"], ["removed"], ["image/png:C"]]);
});

test("a model call in a run folder bounds its file images once they are inlined", async () => {
  const dir = mkdtempSync(join(root, "run-"));
  // Six bytes each are eight base64 characters.
  const file = (text: string) =>
    new MediaPart({ mime: "image/png", file: writeRunFile(dir, new TextEncoder().encode(text), "image/png") });
  const steps = new AgentSteps(undefined, () => 0, dir, (error) => error, "writer");
  const model = new ScriptedModel([textReply("ok")], CONFIG);

  await callModel(null, model, request([file("aaaaaa")], [file("bbbbbb")], [file("cccccc")]), {
    purpose: "chat",
    record: { steps, digest: "d".repeat(64) },
  });

  const sent = model.requests[0]!;
  expect(shape(sent).slice(0, 2)).toEqual([["removed"], ["removed"]]);
  expect(sent.messages[2]!.parts).toEqual([new MediaPart({ mime: "image/png", data: btoa("cccccc") })]);
});
