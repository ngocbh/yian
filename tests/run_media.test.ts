/**
 * A host's media files for a run: `writeRunMedia` puts bytes where the run reads them,
 * `readRunMedia` reads them back, and `copyRunMedia` carries a run's file into another run. Driven through whole runs whose agent
 * reads a `Message` sent to an inbox, over a scripted model.
 */

import { existsSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, expect, test } from "bun:test";

import { loadFlow } from "../src/compose/loader.ts";
import { MediaPart } from "../src/llm/messages.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { advance, copyRunMedia, FileRef, readRunMedia, runFlow, send, writeRunMedia } from "../src/run_entry.ts";
import { NO_ENV, serving, textReply } from "./helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-run-media-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const FLOW = `\
id: look
name: look
llm_config: {provider: openai, model: gpt-5.5}
input:
  m: !Inbox(Message)
nodes:
  heard:
    kind: call
    call: take
    input: {from: "\${input.m}", take: one}
  reply:
    kind: agent
    input: {history: "\${heard.output.events}"}
    prompt:
      - \${history}
    output: !str
output: \${reply.output}
`;

const PNG = new TextEncoder().encode("not really a png");

/** The log of a new run, in a folder of its own, waiting on its inbox. */
async function waitingRun(): Promise<string> {
  const log = join(mkdtempSync(join(root, "run-")), "log.jsonl");
  const result = await runFlow(await loadFlow(FLOW), {}, { log, env: NO_ENV });
  expect(result.status).toBe("waiting");
  return log;
}

/** A user message holding `file`. */
const holding = (file: FileRef) => ({
  role: "user",
  parts: [
    { type: "text", text: "look" },
    { type: "media", mime: "image/png", file },
  ],
});

/** Send a message holding `file` to the run at `log`, then advance it; return the run and its model. */
async function sendAndAdvance(log: string, file: FileRef) {
  await send(log, "m", holding(file), { env: NO_ENV });
  const model = new ScriptedModel([textReply("done")]);
  const result = await advance({ log, env: NO_ENV, models: serving(model) });
  return { result, model };
}

/** The base64 data of each media part the model received. */
const sentImages = (model: ScriptedModel): (string | null)[] =>
  model.requests.flatMap((request) =>
    request.messages.flatMap((message) => message.parts.filter((part) => part instanceof MediaPart).map((part) => (part as MediaPart).data)),
  );

const base64 = (bytes: Uint8Array) => Buffer.from(bytes).toString("base64");

/** The names in the media folder of the run at `log`, or `[]` when it has none. */
const mediaOf = (log: string): string[] => {
  const media = join(log, "..", "media");
  return existsSync(media) ? readdirSync(media) : [];
};

test("an image a host writes with writeRunMedia and sends in a Message reaches the model inline", async () => {
  const log = await waitingRun();
  const file = writeRunMedia(log, PNG, "image/png");

  const { result, model } = await sendAndAdvance(log, file);

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(sentImages(model)).toEqual([base64(PNG)]);
});

test("an image copied with copyRunMedia keeps its uri and reaches the other run's model", async () => {
  const from = await waitingRun();
  const file = writeRunMedia(from, PNG, "image/png");
  const to = await waitingRun();

  const copied = await copyRunMedia(file, from, to);
  const { result, model } = await sendAndAdvance(to, copied);

  expect(copied.uri).toBe(file.uri);
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(sentImages(model)).toEqual([base64(PNG)]);
});

test("an image of another run, not copied, fails the model call", async () => {
  const from = await waitingRun();
  const file = writeRunMedia(from, PNG, "image/png");
  const to = await waitingRun();

  const { result, model } = await sendAndAdvance(to, file);

  expect(result.status).toBe("failed");
  expect(model.requests).toEqual([]);
});

test.each(["../log.jsonl", "media/../log.jsonl", "/etc/hosts"])(
  "copyRunMedia refuses a uri outside the media folder (%s) with a RangeError, writing nothing",
  async (uri) => {
    const from = await waitingRun();
    const to = await waitingRun();

    const copy = copyRunMedia(new FileRef({ uri, mime: "image/png", name: null }), from, to);

    await expect(copy).rejects.toBeInstanceOf(RangeError);
    expect(mediaOf(to)).toEqual([]);
  },
);

test("copyRunMedia of a missing file rejects with an Error that isn't a RangeError, writing nothing", async () => {
  const from = await waitingRun();
  const to = await waitingRun();
  const missing = new FileRef({ uri: `media/${"0".repeat(64)}.png`, mime: "image/png", name: null });

  const error = await copyRunMedia(missing, from, to).then(
    () => null,
    (reason: unknown) => reason,
  );

  expect(error).toBeInstanceOf(Error);
  expect(error).not.toBeInstanceOf(RangeError);
  expect((error as NodeJS.ErrnoException).code).toBe("ENOENT");
  expect(mediaOf(to)).toEqual([]);
});

test("copyRunMedia refuses a file without a mime type with a RangeError", async () => {
  const from = await waitingRun();
  const file = writeRunMedia(from, PNG, "image/png");
  const to = await waitingRun();

  const copy = copyRunMedia(new FileRef({ uri: file.uri, mime: null, name: file.name }), from, to);

  await expect(copy).rejects.toBeInstanceOf(RangeError);
  expect(mediaOf(to)).toEqual([]);
});

test("readRunMedia returns the bytes writeRunMedia wrote", async () => {
  const log = await waitingRun();
  const file = writeRunMedia(log, PNG, "image/png");

  const bytes = await readRunMedia(log, file);

  expect(new Uint8Array(bytes)).toEqual(PNG);
});

test.each(["../log.jsonl", "media/../log.jsonl", "/etc/hosts"])(
  "readRunMedia refuses a uri outside the media folder (%s) with a RangeError",
  async (uri) => {
    const log = await waitingRun();

    const read = readRunMedia(log, new FileRef({ uri, mime: "image/png", name: null }));

    await expect(read).rejects.toBeInstanceOf(RangeError);
  },
);

test("readRunMedia of a missing file rejects with an Error with code ENOENT that isn't a RangeError", async () => {
  const log = await waitingRun();
  const missing = new FileRef({ uri: `media/${"0".repeat(64)}.png`, mime: "image/png", name: null });

  const error = await readRunMedia(log, missing).then(
    () => null,
    (reason: unknown) => reason,
  );

  expect(error).toBeInstanceOf(Error);
  expect(error).not.toBeInstanceOf(RangeError);
  expect((error as NodeJS.ErrnoException).code).toBe("ENOENT");
});
