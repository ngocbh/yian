/**
 * A structured reply that was refused, and an interrupt that ends the agent before a better one:
 * the reply is in no `new_messages`, whether the interrupt came in the run or in its log after a
 * crash. A log of an older yian, whose messages commit names such a reply, keeps the message it
 * made of it: `null`, the interrupted agent's output.
 */

import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { ModelCallFinished } from "../../src/events.ts";
import { Message, type Request, Response, TextPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { virtualScheduler } from "../../src/platform.ts";
import { advance, agentCall, agentCalls, interrupt, nodeViews, runFlow } from "../../src/run_entry.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { callReply, NO_ENV, serving, textReply } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-refused-reply-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const CONFIG = { provider: "openai", model: "test-model" };
const env = { env: NO_ENV };
let runs = 0;
const newLog = () => join(root, `${++runs}.jsonl`);

/** `count` answers with a record and may call `tools`; `next` reads its new messages. */
const flowText = (tools: readonly string[] = []) => `
id: refused
name: refused
typedefs:
  Answer: {a: int}
input:
  box: !Inbox(Message)
nodes:
  count:
    kind: agent
    prompt: How many files are there?
    tools: [${tools.join(", ")}]
    steer_inbox: \${input.box}
    output: !Optional(Answer)
  next:
    kind: agent
    input:
      history: \${count.new_messages}
    prompt:
      - \${history}
      - user: What happened?
output: \${next.output}
`;

/** A model that answers with `replies`; with `native` it takes the output's schema, else the schema is in the prompt. */
const scripted = (replies: readonly Response[], native = true) =>
  new ScriptedModel(replies, { ...CONFIG, structuredOutput: native ? "native" : "prompt" });

const MARKER = "user: [interrupted by the user]";
const refused = () => textReply('{"value": {"a": "three"}}');
const answered = (value: string) => textReply(`{"value": ${value}}`);
/** A reply the token limit cut before its JSON was whole. */
const truncated = () =>
  new Response({ message: new Message({ role: "assistant", parts: [new TextPart('{"value": {"a"')] }), finishReason: "length" });

const look = new FunctionTool({
  name: "look",
  description: "Look.",
  parametersJsonSchema: { type: "object", properties: {} },
  execute: () => "3 files",
});

const options = { ...env, tools: { look }, random: () => 1 };

/**
 * Run the flow over `model`, to success, and return its log. With `interruptAfter`, a host
 * interrupts `count` as its model call of that number ends.
 */
async function run(model: ScriptedModel, more: { tools?: string[]; interruptAfter?: number } = {}): Promise<string> {
  const log = newLog();
  let calls = 0;
  let pressed: Promise<unknown> | null = null;
  const result = await runFlow(await loadFlow(flowText(more.tools)), {}, {
    ...options,
    log,
    llmConfig: CONFIG,
    scheduler: virtualScheduler(Date.UTC(2026, 11, 16)),
    models: serving(model),
    onEvent: (event) => {
      if (event instanceof ModelCallFinished && ++calls === more.interruptAfter) pressed = interrupt(log, "box", env);
    },
  });
  await pressed;
  expect(result.status, result.failure?.message).toBe("succeeded");
  return log;
}

/** Go on with the run at `log` over a model that answers with `replies`. */
async function resume(log: string, replies: readonly Response[], native = true) {
  const model = scripted(replies, native);
  const result = await advance({ ...options, log, scheduler: virtualScheduler(Date.UTC(2026, 11, 17)), models: serving(model) });
  return { result, model };
}

interface Line {
  readonly seq: number;
  readonly kind: string;
  readonly payload: JsonObject;
}
const lines = (log: string): Line[] =>
  readFileSync(log, "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line) as Line);

/** A new log of the first `count` records of the one at `log`. */
function cut(log: string, count: number): string {
  const path = newLog();
  writeFileSync(path, readFileSync(log, "utf8").split("\n").slice(0, count).join("\n") + "\n");
  return path;
}

/** The seqs of the steps of kind `kind` that `count` took. */
const stepSeqs = (log: string, kind: string): number[] =>
  lines(log).flatMap(({ seq, kind: record, payload }) =>
    record === "node_step" && payload["node_id"] === "count" && (payload["step"] as JsonObject)["kind"] === kind ? [seq] : [],
  );

/** The seq of the last messages commit of `count`. */
const messagesCommit = (log: string): number =>
  lines(log).findLast(({ kind, payload }) => kind === "pool_commit" && payload["node_id"] === "count" && "steps" in payload)!.seq;

/** Each message as `<role>: <its text, or its parts' types>`. */
const shown = (messages: readonly { role: string; parts: readonly { type: string; text?: string }[] }[]) =>
  messages.map(({ role, parts }) => `${role}: ${parts.map((part) => part.text ?? part.type).join("|")}`);

/** `count`'s new messages, as the view of its last attempt shows them. */
async function newMessages(log: string): Promise<string[]> {
  let messages: unknown = null;
  await nodeViews(log, ({ nodeId, outputs }) => {
    if (nodeId === "count") messages = outputs.find(({ name }) => name === "new_messages")?.value;
  }, env);
  return shown(messages as never);
}

/** The conversation the last request of `model` sent, after the system message. */
const sent = (model: { requests: readonly Request[] }) => shown(model.requests.at(-1)!.messages.slice(1) as never);

const ASKED = "user: What happened?";
const LOOKED = ["assistant: tool_call", "tool: tool_result", "assistant: three"];

const REPLIES: [string, () => Response, boolean, boolean][] = [
  ["refused", refused, true, false],
  ["refused", refused, false, false],
  ["refused", refused, true, true],
  ["cut at the token limit", truncated, true, false],
  ["cut at the token limit", truncated, false, true],
];
const ROWS = REPLIES.map(([what, reply, native, tools]) => ({
  name: `${what}, ${native ? "native" : "in the prompt"}, ${tools ? "after tools" : "no tools"}`,
  before: tools ? [callReply(["look", {}, "c1"]), textReply("three")] : [],
  tools: tools ? ["look"] : [],
  history: tools ? LOOKED : [],
  reply,
  native,
}));

test.each(ROWS)("an interrupt as a reply is $name: the reply is in no history", async ({ before, tools, history, reply, native }) => {
  const model = scripted([...before, reply(), textReply("ok")], native);
  const log = await run(model, { tools, interruptAfter: before.length + 1 });
  // The interrupt came before a second structured call.
  expect(stepSeqs(log, "model_call")).toHaveLength(before.length + 1);
  expect(await newMessages(log)).toEqual([...history, MARKER]);
  expect(sent(model)).toEqual([...history, MARKER, ASKED]);
});

test.each(ROWS)("a crash after a reply $name, then an interrupt: the reply is in no history", async ({ before, tools, history, reply, native }) => {
  const whole = await run(scripted([...before, reply(), answered('{"a": 3}'), textReply("ok")], native), { tools });
  const log = cut(whole, stepSeqs(whole, "model_call")[before.length]! + 1);
  await interrupt(log, "box", env);
  const { result, model } = await resume(log, [textReply("ok")], native);
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(await newMessages(log)).toEqual([...history, MARKER]);
  expect(sent(model)).toEqual([...history, MARKER, ASKED]);
});

test.each([
  ["a record", '{"a": 3}', 'assistant: {"a":3}'],
  ["null", "null", "assistant: null"],
])("an accepted answer, %s, is the only structured reply in the history; an interrupt after it changes nothing", async (_name, value, message) => {
  const whole = await run(scripted([refused(), answered(value), textReply("ok")]));
  expect(await newMessages(whole)).toEqual([message]);
  const log = cut(whole, stepSeqs(whole, "model_call")[1]! + 1);
  await interrupt(log, "box", env);
  const { model } = await resume(log, [textReply("ok")]);
  expect(await newMessages(log)).toEqual([message]);
  expect(sent(model)).toEqual([message, ASKED]);
});

// --- logs of an older yian --- //

/** Make the last messages commit of `count` name `steps`. */
function rename(log: string, steps: readonly number[]): void {
  const seq = messagesCommit(log);
  const text = readFileSync(log, "utf8").split("\n");
  const line = JSON.parse(text[seq]!) as Line;
  text[seq] = JSON.stringify({ ...line, payload: { ...line.payload, steps } });
  writeFileSync(log, text.join("\n"));
}

/**
 * The log of a run whose `count` was interrupted after `replies` refused replies, cut after its
 * success, with the commit an older yian wrote: it also names the last refused reply.
 */
async function olderLog(replies = 1): Promise<string> {
  const model = scripted([...Array.from({ length: replies }, refused), textReply("ok")]);
  const log = await run(model, { interruptAfter: replies });
  const success = lines(log).find(({ kind, payload }) => kind === "node_succeeded" && payload["node_id"] === "count")!;
  const older = cut(log, success.seq + 1);
  rename(older, [...stepSeqs(log, "model_call").slice(-1), ...stepSeqs(log, "interrupted")]);
  return older;
}

test("an older yian's log keeps the message: its history is the same on every replay and resume", async () => {
  const older = await olderLog();
  expect(await newMessages(older)).toEqual(["assistant: null", MARKER]);
  const start = lines(older).length;
  const { result, model } = await resume(older, [textReply("ok")]);
  expect(result.output).toBe("ok");
  expect(sent(model)).toEqual(["assistant: null", MARKER, ASKED]);
  // The finished log, as its views read it: `next`'s request is the one it recorded.
  expect(await newMessages(older)).toEqual(["assistant: null", MARKER]);
  const models = { ...options, models: serving(scripted([])) };
  const call = agentCalls(older).find(({ nodeId }) => nodeId === "next")!;
  const { request, digestMismatch } = await agentCall(older, call, models);
  expect(shown(request!.messages as never)).toEqual(["assistant: null", MARKER, ASKED]);
  expect(digestMismatch).toBe(false);
  for (let k = start; k < lines(older).length; k++) {
    const log = cut(older, k);
    const again = await resume(log, [textReply("ok")]);
    expect(again.result.output, `cut at ${k}`).toBe("ok");
    expect(await newMessages(log)).toEqual(["assistant: null", MARKER]);
    if (again.model.requests.length > 0) expect(sent(again.model)).toEqual(["assistant: null", MARKER, ASKED]);
  }
});

test("a commit an older yian wrote whose success a crash lost is written again without the reply", async () => {
  const older = await olderLog();
  const log = cut(older, messagesCommit(older) + 1);
  const { result, model } = await resume(log, [textReply("ok")]);
  expect(result.output).toBe("ok");
  expect(await newMessages(log)).toEqual([MARKER]);
  expect(sent(model)).toEqual([MARKER, ASKED]);
});

test("a commit that names any other refused reply is refused", async () => {
  const older = await olderLog(2);
  const [first, last] = stepSeqs(older, "model_call") as [number, number];
  const honored = stepSeqs(older, "interrupted");
  const answer = await run(scripted([refused(), answered('{"a": 3}'), textReply("ok")]));
  const [wrong, right] = stepSeqs(answer, "model_call") as [number, number];
  for (const [log, steps, expected] of [
    [older, [first, ...honored], honored],
    [older, [first, last, ...honored], honored],
    [answer, [wrong], [right]],
    [answer, [wrong, right], [right]],
  ] as const) {
    rename(log, steps);
    await expect(resume(log, [])).rejects.toThrow(
      `the messages commit of 'count' must name steps [${expected.join(", ")}], found [${steps.join(", ")}]`,
    );
  }
});
