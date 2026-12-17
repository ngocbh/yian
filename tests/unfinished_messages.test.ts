/**
 * `unfinishedMessages`, which gives what an agent that failed or never ended had done so far as
 * messages another run takes, and `endedUnfinished` and `endedByFailure`, which know the notes they
 * end with.
 *
 * The first test cuts logs of many shapes at every record and compares the messages of each cut
 * with the `new_messages` a real interrupt leaves there: the same, closing note and all, but for the
 * closing texts. Each
 * is then spliced into a new run's prompt, which starts.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";

import { afterAll, expect, spyOn, test } from "bun:test";

import { ComposedFlow } from "../src/compose/build/pipeline.ts";
import { LoadError } from "../src/compose/helpers/errors.ts";
import { loadFlow } from "../src/compose/loader.ts";
import { withEnv } from "../src/defaults.ts";
import { ToolCallFinished } from "../src/events.ts";
import { ProviderError } from "../src/llm/errors.ts";
import { type ChatModel, EventStream, PartDone, TextDelta } from "../src/llm/events.ts";
import { Message as ModelMessage, Response, TextPart } from "../src/llm/messages.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { AgentNode } from "../src/nodes/agent/node.ts";
import { virtualScheduler } from "../src/platform.ts";
import {
  advance,
  cancel,
  checkConversation,
  complete,
  endedByFailure,
  endedByInterrupt,
  endedUnfinished,
  interrupt,
  iterRunRecords,
  type Message,
  type MessagePart,
  nodeViews,
  pendingCalls,
  release,
  runFlow,
  type RunFlowOptions,
  send,
  unfinishedMessages,
} from "../src/run_entry.ts";
import { MemoryRunLog } from "../src/runtime/log.ts";
import { pending, type ToolContext } from "../src/tools/context.ts";
import { tool } from "../src/tools/function_tools.ts";
import type { GateDecision, GatedCall } from "../src/tools/gate.ts";
import { readBlocks } from "./docs/doc_blocks.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { callReply, editRecordedFlow, graph, requiredEndFlow, serving, textReply } from "./helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-unfinished-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const env = hostEnv(root);
const CONFIG = { provider: "openai", model: "test-model" };
const START = Date.UTC(2026, 11, 16, 10, 0, 0, 0);

/** The texts this adds, spelled out: hosts carry them in the histories of earlier runs. */
const FAILED = "[this turn failed here]";
const CUT_OFF = "[this turn was cut off here]";
const NOT_RUN = "Not run: this turn failed or was cut off first.";
const UNKNOWN = "The tool call was interrupted; its outcome is unknown. Check its effect before retrying.";
/** The texts an interrupt closes with. */
const INTERRUPTED = "[interrupted by the user]";
const SKIPPED = "Not run: interrupted by the user.";
const CAPPED = "Tool-call limit reached (1 turn). No more tool calls will run; give your final answer now.";
const USER_INTERRUPTED = "The user interrupted this tool call; its outcome is unknown. Check its effect before retrying.";

const said = (role: "user" | "assistant", text: string): Message => ({ role, parts: [{ type: "text", text }] });
const user = (text: string, author?: string): Message => (author === undefined ? said("user", text) : { ...said("user", text), author });

/** A fresh run folder's log path, holding `lines` when given. */
function runLog(lines: readonly string[] = []): string {
  const dir = mkdtempSync(join(root, "run-"));
  mkdirSync(join(dir, "media"), { recursive: true });
  const log = join(dir, "log.jsonl");
  if (lines.length > 0) writeFileSync(log, lines.map((line) => `${line}\n`).join(""));
  return log;
}

const linesOf = (log: string) => readFileSync(log, "utf8").split("\n").filter(Boolean);

/** An agent `reply` in a run whose inbox `box` steers it, with `rest` of its fields and `more` of the flow. */
const agentFlow = (tools: readonly string[], { output = "Optional(str)", rest = "", more = "", steers = "\${input.box}" } = {}) => `
id: work
name: work
llm_config: {provider: openai, model: test-model}
input:
  box: !Inbox(Message)
${more}nodes:
  reply:
    kind: agent
    steer_inbox: ${steers}
    tools: [${tools.join(", ")}]
    prompt: go
    output: !${output}
${rest}output: !str done
`;

/** The tools the flows grant: `look` runs beside others, `save` alone, `boom` throws, `wait` pends, `build` can move to the background. */
const TOOLS = {
  look: tool({
    name: "look",
    description: "Look.",
    parameters: { type: "object", properties: { at: { type: "string" } } },
    isConcurrencySafe: () => true,
    execute: ({ at }: { at?: string }) => `saw ${at}`,
  }),
  save: tool({ name: "save", description: "Save.", parameters: { type: "object", properties: {} }, execute: () => "saved" }),
  boom: tool({
    name: "boom",
    description: "Throw.",
    parameters: { type: "object", properties: {} },
    execute: () => {
      throw new Error("the disk is on fire");
    },
  }),
  echo: tool({ name: "echo", description: "Say the note.", parameters: { type: "object", properties: {} }, execute: () => FAILED }),
  wait: tool({ name: "wait", description: "Wait.", parameters: { type: "object", properties: {} }, execute: () => pending() }),
  build: tool({
    name: "build",
    description: "Build.",
    parameters: { type: "object", properties: {} },
    background: { wait: 1 },
    execute: (_args, ctx: ToolContext) => new Promise((resolve) => ctx.signal.addEventListener("abort", () => resolve("ended"), { once: true })),
  }),
};

/** One shape of run: its flow, what its model says, and what its host does while it waits. */
interface Shape {
  readonly flow: string;
  readonly replies: () => ConstructorParameters<typeof ScriptedModel>[0];
  /** The agent read; `reply` by default. */
  readonly agent?: string;
  /** Steps of the host, one each time the run waits. */
  readonly host?: readonly ((log: string) => Promise<unknown>)[];
  /** The time of the host's later moves, in ms after the run's start; 0 by default. */
  readonly later?: number;
  /** What the host's `beforeToolCall` says; none without it. */
  readonly gate?: (call: GatedCall) => GateDecision | ReturnType<typeof pending>;
  readonly ends: "succeeded" | "failed" | "waiting";
  /** The closing texts its cuts give, in the order they are first read. */
  readonly closes: readonly string[];
}

const box = (message: Message) => (log: string) => send(log, "box", message, { env });
const answer = (output: string, at = 0) => (log: string) => complete(log, pendingCalls(log)[at]!.callId, { output }, { env });
const look = (at: string, id: string): [string, { at: string }, string] => ["look", { at }, id];

/** `model`, whose request numbered (from 1) as one of `steers` waits until those messages are sent. */
function steering(model: ScriptedModel, log: () => string, steers: Readonly<Record<number, Message[]>>): ChatModel {
  async function* replying(...args: Parameters<ChatModel["stream"]>) {
    for (const message of steers[model.requests.length + 1] ?? []) await send(log(), "box", message, { env });
    yield* model.stream(...args);
  }
  const { provider, model: name, structuredOutput } = model;
  return { provider, model: name, structuredOutput, stream: (...args) => new EventStream(replying(...args)) };
}

/** A reply the provider cut off at the token limit: its text, then `call`, whose arguments don't parse. */
function truncated(text: string, call: [string, string, string]): Response {
  const { parts } = callReply(call).message;
  return new Response({ message: new ModelMessage({ role: "assistant", parts: [new TextPart(text), ...parts] }), finishReason: "length" });
}

/** A loop whose turn is an agent and a node beside it. */
const CHAT_PAIR = `
id: pair
name: pair
llm_config: {provider: openai, model: test-model}
nodes:
  chat:
    kind: loop
    input: {n: !int 0}
    times: 3
    nodes:
      reply: {kind: agent, tools: [look, wait], prompt: go, output: !str}
      tidy: {kind: code, output: !int, code: return 1}
    output: {n: "\${tidy.output}"}
output: !str done
`;

/** A flow of two agents, the second not waiting for the first. */
const TEAM = `defs:
  team:
    description: Ask the team.
    nodes:
      first: {kind: agent, tools: [look, wait], prompt: go, output: !str}
      second: {kind: agent, tools: [look, wait], prompt: go, output: !str}
    output: "\${first.output + second.output}"
`;

/** Two turns of a chat loop, each a take and then the agent. */
const CHAT = `
id: chat
name: chat
llm_config: {provider: openai, model: test-model}
input:
  box: !Inbox(Message)
nodes:
  chat:
    kind: loop
    input: {box: "\${input.box}", closed: !bool false, answer: !Optional(str) null}
    until: \${closed}
    max: 5
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.box}", take: all}}
      reply:
        kind: agent
        steer_inbox: \${input.box}
        input: {said: "\${heard.output.events}"}
        tools: [look, save]
        prompt: ["\${said}"]
        output: !Optional(str)
    output: {closed: "\${heard.output.closed}", answer: "\${reply.output}"}
output: !str done
`;

/** A flow the agent is granted, which asks a person. */
const APPROVE = `defs:
  approve:
    description: Ask the owner.
    input: {what: !str}
    nodes:
      answer: {kind: call, call: ask, input: {prompt: "\${input.what}"}, output: !str}
    output: \${answer.output}
`;

/** A flow the agent is granted, which fails. */
const FAILS = `defs:
  clean:
    description: Clean.
    nodes:
      rub: {kind: code, output: !str, code: "throw new Error('no cloth')"}
    output: \${rub.output}
`;

const SHAPES: Record<string, Shape> = {
  "several replies, whose call ids repeat, and an answer": {
    flow: agentFlow(["look", "save"]),
    replies: () => [callReply(look("a", "c1"), look("b", "c2")), callReply(["save", {}, "c1"], look("c", "c2")), textReply("done")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a tool that throws, so the agent fails": {
    flow: agentFlow(["look", "boom", "save"]),
    replies: () => [callReply(look("a", "c1"), ["boom", {}, "c2"], ["save", {}, "c3"])],
    ends: "failed",
    closes: [NOT_RUN, UNKNOWN],
  },
  "calls the model got wrong": {
    flow: agentFlow(["look", "save"]),
    replies: () => [callReply(["look", "{not json", "c1"], ["missing", {}, "c2"], ["look", { at: 3 }, "c3"], ["save", {}, "c4"]), textReply("sorry")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a provider that fails, after a retry": {
    flow: agentFlow(["save"]),
    replies: () => [
      callReply(["save", {}, "c1"]),
      new ProviderError("overloaded", "down"),
      callReply(["save", {}, "c1"]),
      new ProviderError("auth", "the key is refused"),
    ],
    ends: "failed",
    closes: [NOT_RUN, UNKNOWN],
  },
  "calls that wait for a person and a host, beside calls that run": {
    flow: agentFlow(["ask_user", "look", "wait", "save"]),
    replies: () => [callReply(look("a", "c1"), ["ask_user", { question: "Which port?" }, "c2"], ["wait", {}, "c3"], ["save", {}, "c4"]), textReply("done")],
    host: [answer("81"), answer("ok")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a question nobody answers in time": {
    flow: agentFlow(["ask_user", "save"]),
    replies: () => [callReply(["ask_user", { question: "Ship?", timeout: "30m" }, "c1"], ["save", {}, "c2"]), textReply("done")],
    host: [() => Promise.resolve()],
    later: 3_600_000,
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "calls the host's check holds, refuses and allows": {
    flow: agentFlow(["look", "save", "wait"]),
    replies: () => [callReply(look("no", "c1"), look("held", "c2"), look("yes", "c3"), ["save", {}, "c4"]), callReply(["save", {}, "c1"]), textReply("done")],
    gate: (call) => {
      if (call.arguments["at"] === "no") return { refuse: "The owner said no." };
      return call.arguments["at"] === "held" ? pending() : { run: true };
    },
    host: [(log) => release(log, pendingCalls(log)[0]!.callId, { env })],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a flow that asks a person, granted as a tool": {
    flow: agentFlow(["approve", "save"], { more: APPROVE }),
    replies: () => [callReply(["approve", { what: "Ship?" }, "c1"], ["save", {}, "c2"]), textReply("done")],
    host: [answer("yes")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a granted flow that fails": {
    flow: agentFlow(["clean", "save"], { more: FAILS }),
    replies: () => [callReply(["clean", {}, "c1"], ["save", {}, "c2"]), textReply("done")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "the tool-call cap": {
    flow: agentFlow(["save"], { rest: "    env: {max_tool_iterations: 1}\n" }),
    replies: () => [callReply(["save", {}, "c1"], ["save", {}, "c2"]), textReply("done")],
    ends: "succeeded",
    closes: [NOT_RUN],
  },
  "a structured answer after tools, right at the second try": {
    flow: agentFlow(["save"], { output: "Optional(Answer)", more: "typedefs:\n  Answer: {a: int}\n" }),
    replies: () => [callReply(["save", {}, "c1"]), textReply("one"), textReply('{"value": {"a": "x"}}'), textReply('{"value": {"a": 1}}')],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a call that moved to the background": {
    flow: agentFlow(["build", "save"], { rest: "    background_tools: true\n" }),
    replies: () => [callReply(["build", {}, "c1"], ["save", {}, "c2"]), textReply("building")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a reply cut off at the token limit": {
    flow: agentFlow(["look", "save"]),
    replies: () => [callReply(["save", {}, "c1"]), truncated("Let me", ["look", '{"at": "', "c1"])],
    ends: "failed",
    closes: [NOT_RUN, UNKNOWN],
  },
  "a reply refused for two calls of one id": {
    flow: agentFlow(["look", "save"]),
    replies: () => [callReply(["save", {}, "c1"]), callReply(look("a", "c1"), look("b", "c1"))],
    ends: "failed",
    closes: [NOT_RUN, UNKNOWN],
  },
  "steers the agent's template renders": {
    flow: agentFlow(["save"], { steers: '{from: "${input.box}", render: "Note: ${event}"}' }),
    replies: () => [callReply(["save", {}, "c1"]), textReply("done"), textReply("and done")],
    ends: "succeeded",
    closes: [NOT_RUN, UNKNOWN],
  },
  "turns of a chat loop, with steers": {
    flow: CHAT,
    agent: "chat#1/reply",
    replies: () => [textReply("hi"), callReply(look("a", "c1")), callReply(["save", {}, "c1"]), textReply("done"), textReply("and done")],
    host: [box(user("hello", "Ann")), box(user("look", "Ann"))],
    ends: "waiting",
    closes: [NOT_RUN, UNKNOWN],
  },
};

/** The steers a shape's model calls get as they start, by the call's place. */
const STEERS: Record<string, Readonly<Record<number, Message[]>>> = {
  "steers the agent's template renders": { 1: [user("use port 81", "Ann"), user("no name")], 2: [user("and log it")] },
  "turns of a chat loop, with steers": {
    2: [user("use port 81", "Ann"), user("no name")],
    4: [user(CUT_OFF, "Bob")],
  },
};

/** Run `shape` on a fresh log to its end, doing its host's steps as it waits; return the log. */
async function play(name: string, shape: Shape): Promise<string> {
  const log = runLog();
  const model = steering(new ScriptedModel(shape.replies(), CONFIG), () => log, STEERS[name] ?? {});
  let result = await runFlow(await loadFlow(shape.flow), {}, { ...drive(shape, model, START), log });
  for (const step of shape.host ?? []) {
    expect(result.status, `${name}: ${result.failure?.message}`).toBe("waiting");
    await step(log);
    result = await advance({ ...drive(shape, model), log });
  }
  expect(result.status, `${name}: ${result.failure?.message}`).toBe(shape.ends);
  return log;
}

/** What `runFlow` and `advance` take to run `shape` on `model`. */
function drive(shape: Shape, model: ChatModel, now = START + (shape.later ?? 0)) {
  return {
    env,
    models: serving(model),
    scheduler: virtualScheduler(now),
    random: () => 1,
    tools: { ...TOOLS, ask: () => pending() },
    ...(shape.gate === undefined ? {} : { beforeToolCall: shape.gate }),
  };
}

/** Where `agent` stands in the log at `log`: the status of its last start, and its new messages once it succeeded. */
async function agentAt(log: string, agent: string) {
  const found = { status: null as string | null, messages: null as Message[] | null };
  let last = 0;
  await nodeViews(log, ({ nodeId, attempt, status, outputs }) => {
    if (nodeId !== agent || attempt < last) return;
    last = attempt;
    found.status = status;
    found.messages = (outputs.find(({ name }) => name === "new_messages")?.value ?? null) as Message[] | null;
  });
  return found;
}

/**
 * Interrupt the run at `log` and move it until its agents ended; return `agent`'s new messages, `null` when it
 * had recorded a failure, which no interrupt stops.
 */
async function interrupted(log: string, shape: Shape, agent: string): Promise<Message[] | null> {
  await interrupt(log, "box", { env });
  await advance({ ...drive(shape, new ScriptedModel([], CONFIG)), log });
  return (await agentAt(log, agent)).messages;
}

/** The note that closes messages, whichever it is. */
const CLOSED = user("closed");

/**
 * `messages` with the note that closes them as `CLOSED`, and each text that closes a call as `not run` or `unknown`.
 * The agent's structured output is left out, as only an agent that ended has one: `null` after an interrupt, or the
 * answer of one that had all of it.
 */
function leveled(messages: readonly Message[]): Message[] {
  const kind = (content: string): string => {
    if ([NOT_RUN, SKIPPED, CAPPED].includes(content)) return "not run";
    return [UNKNOWN, USER_INTERRUPTED].includes(content) ? "unknown" : content;
  };
  const part = (each: MessagePart): MessagePart =>
    each.type === "tool_result" && each.is_error ? { ...each, content: kind(each.content) } : each;
  const kept = messages.filter(({ parts: [first] }) => first?.type !== "text" || !["null", '{"a":1}'].includes(first.text));
  const closed = ending(kept) !== "nothing";
  const body = (closed ? kept.slice(0, -1) : kept).map((message) => ({ ...message, parts: message.parts.map(part) }));
  return closed ? [...body, CLOSED] : body;
}

/** A run that answers `message` after `history`. */
const NEXT = `
id: next
name: next
llm_config: {provider: openai, model: test-model}
input:
  history: !list(Message)
  message: !Message
nodes:
  answer:
    kind: agent
    input: {history: "\${input.history}", message: "\${input.message}"}
    prompt: ["\${history}", "\${message}"]
    output: !str
output: \${answer.output}
`;

/** What `agent` of the run at `log` did, which hasn't finished. */
async function unfinished(log: string, agent = "reply"): Promise<Message[]> {
  const messages = await unfinishedMessages(log, agent);
  expect(messages).not.toBeNull();
  return messages!;
}

/** How `messages` end, as the functions a host asks say. */
function ending(messages: readonly Message[]): string {
  const [unfinished, failed, interrupted] = [endedUnfinished(messages), endedByFailure(messages), endedByInterrupt(messages)];
  expect([failed && !unfinished, unfinished && interrupted]).toEqual([false, false]);
  if (unfinished) return failed ? "failed" : "cut off";
  return interrupted ? "interrupted" : "nothing";
}

/** The content of each tool result of `messages`, in order. */
const results = (messages: readonly Message[]) =>
  messages.flatMap(({ parts }) => parts.flatMap((part) => (part.type === "tool_result" ? [part.content] : [])));

/** Start a run with `history` before its message, and return how many messages its model read. */
async function nextRun(history: readonly Message[]): Promise<number> {
  const model = new ScriptedModel([textReply("ok")], CONFIG);
  const result = await runFlow(await loadFlow(NEXT), { history, message: user("go on", "Ann") }, { env, models: serving(model), log: runLog() });
  expect(result.status, result.failure?.message).toBe("succeeded");
  return model.requests[0]!.messages.slice(1).length;
}

/**
 * Cut the log of `lines`, a run of `shape`, after each record. Check each cut's messages of `agent`, from its first
 * start on, against what a real interrupt leaves there, and that a new run starts from them; return the closing texts
 * they gave.
 */
async function sweep(shape: Shape, lines: readonly string[]): Promise<string[]> {
  const agent = shape.agent ?? "reply";
  const first = [...iterRunRecords(runLog(lines))].find(({ kind, nodeId }) => kind === "node_started" && nodeId === agent)!.seq;
  for (let k = 1; k <= first; k += 1) expect(await unfinishedMessages(runLog(lines.slice(0, k)), agent), `cut at ${k}, unstarted`).toEqual([]);
  const closes = new Set<string>();
  let latest: Message[] = [];
  for (let k = first + 1; k <= lines.length; k += 1) {
    const log = runLog(lines.slice(0, k));
    const where = `cut at ${k} of ${lines.length}`;
    const { status, messages: ended } = await agentAt(log, agent);
    const messages = await unfinishedMessages(log, agent);
    expect(linesOf(log), where).toEqual(lines.slice(0, k));
    // Once the agent finished, its new_messages are there instead.
    expect([messages === null, ended !== null], where).toEqual([status === "succeeded", status === "succeeded"]);
    if (messages === null) continue;
    if (status === "failed") {
      // The record that fails the agent changes only how its messages end.
      expect(messages, where).toEqual([...latest.slice(0, -1), user(FAILED)]);
      continue;
    }
    const before = latest;
    latest = messages;
    const real = await interrupted(log, shape, agent);
    expect(ending(messages), where).toBe("cut off");
    const left = real === null ? null : leveled(real);
    if (left === null) expect(shape.ends, where).toBe("failed");
    // An interrupt that comes once the whole answer is recorded stops nothing, so it leaves no note.
    else expect(leveled(messages), where).toEqual(left.at(-1) === CLOSED ? left : [...left, CLOSED]);
    if (isDeepStrictEqual(messages, before)) continue;
    checkConversation(messages);
    expect(await nextRun(messages), where).toBe(messages.length + 1);
    for (const content of results(messages)) if ([NOT_RUN, UNKNOWN].includes(content)) closes.add(content);
  }
  return [...closes];
}

for (const [name, shape] of Object.entries(SHAPES)) {
  test(`cut at every record, an agent's messages are those an interrupt leaves there: ${name}`, async () => {
    expect(await sweep(shape, linesOf(await play(name, shape)))).toEqual([...shape.closes]);
  }, 120_000);
}

test("a run that crashed, went on and was cut again keeps the first start's steps and closers", async () => {
  const name = "several replies, whose call ids repeat, and an answer";
  const shape = SHAPES[name]!;
  const lines = linesOf(await play(name, shape));
  const log = runLog(lines.slice(0, lines.findIndex((line) => line.includes('"kind":"calls_started"')) + 1));
  const result = await advance({ ...drive(shape, new ScriptedModel([...shape.replies()].slice(1), CONFIG)), log });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(await sweep(shape, linesOf(log))).toEqual([NOT_RUN, UNKNOWN]);
}, 120_000);

/** `flow`'s log once its run, which `model` drives with `tools`, stopped moving. */
async function ran(flow: string, replies: ConstructorParameters<typeof ScriptedModel>[0], steers: Readonly<Record<number, Message[]>> = {}) {
  const log = runLog();
  const model = steering(new ScriptedModel(replies, CONFIG), () => log, steers);
  const result = await runFlow(await loadFlow(flow), {}, { env, log, models: serving(model), tools: { ...TOOLS, ask: () => pending() } });
  return { log, result };
}

test("what a model reads of an agent whose tool threw: its work so far, how each call stands, then the note", async () => {
  const replies = [callReply(["save", {}, "c1"]), callReply(look("a", "c1"), ["boom", {}, "c2"], ["save", {}, "c3"])];
  const { log, result } = await ran(agentFlow(["look", "save", "boom"]), replies, { 1: [user("use port 81", "Ann")] });
  expect(result.status).toBe("failed");
  const call = (name: string, id: string, args = {}): MessagePart => ({ type: "tool_call", id, name, arguments: args });
  const answered = (name: string, call_id: string, content: string, is_error = false): Message => ({
    role: "tool",
    parts: [{ type: "tool_result", call_id, name, content, ...(is_error ? { is_error } : {}) }],
  });
  expect(await unfinishedMessages(log, "reply")).toEqual([
    { role: "assistant", parts: [call("save", "c1")] },
    answered("save", "c1", "saved"),
    user("use port 81", "Ann"),
    { role: "assistant", parts: [call("look", "c1", { at: "a" }), call("boom", "c2"), call("save", "c3")] },
    answered("look", "c1", "saw a"),
    answered("boom", "c2", UNKNOWN, true),
    answered("save", "c3", NOT_RUN, true),
    user(FAILED),
  ]);
});

test("the docs' example is what an agent gives whose process died in its second reply's second call", async () => {
  const flow = agentFlow(["save", "build", "deploy", "notify"]);
  const saving = [new TextPart("Saving the plan."), ...callReply(["save", { path: "plan.md" }, "c1"]).message.parts];
  const replies = [
    new Response({ message: new ModelMessage({ role: "assistant", parts: saving }), finishReason: "tool_calls" }),
    callReply(["build", {}, "c1"], ["deploy", {}, "c2"], ["notify", {}, "c3"]),
    textReply("done"),
  ];
  const named = (name: string, answer: string) =>
    tool({ name, description: `${name}.`, parameters: { type: "object", properties: {}, additionalProperties: true }, execute: () => answer });
  const tools = { save: named("save", "saved"), build: named("build", "built"), deploy: named("deploy", "deployed"), notify: named("notify", "told") };
  const log = runLog();
  const model = steering(new ScriptedModel(replies, CONFIG), () => log, { 1: [user("Use port 81", "Ann")] });
  await runFlow(await loadFlow(flow), {}, { env, log, models: serving(model), tools });
  const lines = linesOf(log);
  const deploying = lines.findIndex((line) => line.includes('"calls":[1]'));
  const messages = await unfinished(runLog(lines.slice(0, deploying + 1)));
  const shown = messages.map(({ role, author, parts }) => {
    const texts = parts.map((part) => {
      if (part.type === "tool_call") return `${part.name}(${JSON.stringify(part.arguments)})`;
      return part.type === "tool_result" ? `${part.name}: ${part.content}` : (part as { text: string }).text;
    });
    return `${(author == null ? role : `${role} (${author})`).padEnd(12)}${texts.join("  ")}\n`;
  });
  const page = readBlocks(readFileSync(new URL("../docs/src/content/docs/embedding.md", import.meta.url), "utf8"), "embedding.md");
  expect(page.find(({ text }) => text.includes(CUT_OFF))!.text).toBe(shown.join(""));
});

test("an agent that ended in its first model call gives the note alone, and a program can count it", async () => {
  const { log, result } = await ran(agentFlow(["save"]), [new ProviderError("bad_request", "the image can't be read")]);
  expect(result.status).toBe("failed");
  expect(await unfinishedMessages(log, "reply")).toEqual([user(FAILED)]);
  const lines = linesOf(log);
  const started = lines.findIndex((line) => line.includes('"kind":"node_started"') && line.includes('"node_id":"reply"'));
  expect(await unfinishedMessages(runLog(lines.slice(0, started + 1)), "reply")).toEqual([user(CUT_OFF)]);
  expect(await unfinishedMessages(runLog(lines.slice(0, started)), "reply")).toEqual([]);
  expect(ending([])).toBe("nothing");
  expect(await nextRun([user("look at this", "Ann"), user(FAILED)])).toBe(3);
});

for (const output of ["Optional(str)", "str"]) {
  test(`an interrupt in the first model call gives its note alone, as new_messages has it: output ${output}`, async () => {
    const log = runLog();
    async function* asking() {
      await interrupt(log, "box", { env });
      yield new TextDelta(0, "");
    }
    const { provider, model, structuredOutput } = new ScriptedModel([], CONFIG);
    const models = serving({ provider, model, structuredOutput, stream: () => new EventStream(asking()) });
    await runFlow(await loadFlow(agentFlow(["save"], { output })), {}, { env, log, models, tools: TOOLS });
    const lines = linesOf(log);
    const landed = lines.findIndex((line) => JSON.parse(line).kind === "interrupted");
    expect(await unfinishedMessages(runLog(lines.slice(0, landed)), "reply")).toEqual([user(CUT_OFF)]);
    expect(await unfinishedMessages(runLog(lines.slice(0, landed + 1)), "reply")).toEqual([user(INTERRUPTED)]);
    const ended = output === "str" ? await unfinishedMessages(log, "reply") : (await agentAt(log, "reply")).messages;
    expect(ended).toEqual([user(INTERRUPTED)]);
  });
}

for (const output of ["Optional(str)", "str"]) {
  test(`an agent an interrupt stopped ends as an interrupt ends it, before and after it honors it: output ${output}`, async () => {
    const { log, result } = await ran(agentFlow(["wait", "save"], { output }), [callReply(["wait", {}, "c1"]), textReply("done")]);
    expect(result.status).toBe("waiting");
    await interrupt(log, "box", { env });
    const messages = await unfinished(log);
    expect(results(messages)).toEqual([USER_INTERRUPTED]);
    expect(messages.at(-1)).toEqual(user(INTERRUPTED));
    expect(ending(messages)).toBe("interrupted");
    const { failure } = await advance({ env, log, models: serving(new ScriptedModel([], CONFIG)), tools: TOOLS });
    // An output that can't be null fails the agent, so nothing but this gives its messages.
    expect(failure?.code ?? null).toBe(output === "str" ? "agent.interrupted" : null);
    expect(output === "str" ? await unfinishedMessages(log, "reply") : (await agentAt(log, "reply")).messages).toEqual(messages);
  });
}

test("a run cut while an interrupt stops a streaming reply gives exactly the messages the agent ends with", async () => {
  const log = runLog();
  const first = new ScriptedModel([callReply(["save", {}, "c1"])], CONFIG);
  // The interrupt lands once the second reply streamed a text and a whole call, of which it keeps the text.
  async function* cut() {
    yield new TextDelta(0, "Let me");
    yield new PartDone(1, callReply(["save", {}, "c1"]).message.parts[0]!);
    await interrupt(log, "box", { env });
    yield new TextDelta(2, "more");
  }
  const { provider, model, structuredOutput } = first;
  const stream: ChatModel["stream"] = (...args) => (first.requests.length === 0 ? first.stream(...args) : new EventStream(cut()));
  const models = serving({ provider, model, structuredOutput, stream });
  await runFlow(await loadFlow(agentFlow(["save"])), {}, { env, log, models, tools: TOOLS });
  const ended = (await agentAt(log, "reply")).messages!;
  expect(ended.slice(2)).toEqual([said("assistant", "Let me"), user(INTERRUPTED)]);
  const lines = linesOf(log);
  const last = lines.findIndex((line) => line.includes('"kind":"node_succeeded"') && line.includes('"node_id":"reply"'));
  const landed = lines.findIndex((line) => JSON.parse(line).kind === "interrupted");
  for (let k = landed + 1; k <= last; k += 1) {
    const replied = lines.slice(landed, k).some((line) => line.includes('"finish":"interrupted"'));
    const messages = await unfinished(runLog(lines.slice(0, k)));
    expect(messages, `cut at ${k} of ${lines.length}`).toEqual(replied ? ended : ended.filter((_, index) => index !== 2));
  }
});

test("a waiting run gives what it did so far, the same once the host cancels it", async () => {
  const { log } = await ran(agentFlow(["wait"]), [callReply(["wait", {}, "c1"])]);
  const messages = await unfinished(log);
  expect(results(messages)).toEqual([UNKNOWN]);
  await cancel(log);
  expect(await unfinishedMessages(log, "reply")).toEqual(messages);
});

test("a deadline that passed counts once the log records it: before, the call's outcome is unknown", async () => {
  const name = "a question nobody answers in time";
  const shape = SHAPES[name]!;
  const asked = linesOf(await play(name, shape));
  // The run waits: nothing has moved it since the deadline.
  const log = runLog(asked.slice(0, asked.findIndex((line) => JSON.parse(line).kind === "node_waiting") + 1));
  expect(results(await unfinished(log))).toEqual([UNKNOWN, "saved"]);
  await advance({ ...drive(shape, new ScriptedModel([new ProviderError("auth", "the key is refused")], CONFIG)), log });
  const [late] = results(await unfinished(log));
  expect(late).not.toBe(UNKNOWN);
  expect(late).toContain("answer");
});

test("an agent inside a flow a model called reads by its own id", async () => {
  const helper = `defs:
  ask_helper:
    description: Ask the helper.
    nodes:
      helper: {kind: agent, prompt: help, tools: [wait], output: !str}
    output: \${helper.output}
`;
  const { log, result } = await ran(agentFlow(["ask_helper"], { more: helper }), [callReply(["ask_helper", {}, "c1"]), callReply(["wait", {}, "w1"])]);
  expect(result.status, result.failure?.message).toBe("waiting");
  const helperId = [...iterRunRecords(log)].find(({ nodeId }) => nodeId?.endsWith("/helper"))!.nodeId!;
  for (const [agent, name] of [["reply", "ask_helper"], [helperId, "wait"]] as const) {
    const messages = await unfinished(log, agent);
    expect(messages[0]!.parts).toMatchObject([{ type: "tool_call", name }]);
    expect(results(messages)).toEqual([UNKNOWN]);
  }
});

test("no text of a tool, a model or a signed person passes for a closing note", async () => {
  const { log } = await ran(agentFlow(["echo", "wait"]), [callReply(["echo", {}, "c1"]), callReply(["wait", {}, "c1"])], { 1: [user(FAILED, "Ann")] });
  const messages = await unfinished(log);
  expect(messages.map(({ role, author }) => [role, author ?? null])).toEqual([
    ["assistant", null],
    ["tool", null],
    ["user", "Ann"],
    ["assistant", null],
    ["tool", null],
    ["user", null],
  ]);
  // Each end of the list but yian's own.
  for (let end = 0; end < messages.length; end += 1) expect([end, ending(messages.slice(0, end))]).toEqual([end, "nothing"]);
  for (const [note, how] of [[FAILED, "failed"], [CUT_OFF, "cut off"]] as const) {
    const ends: [string, Message, string][] = [
      ["the note, which a message with no author and its text can't be told from", user(note), how],
      ["a person's", user(note, "Ann"), "nothing"],
      ["a model's", said("assistant", note), "nothing"],
      ["a tool's", { role: "tool", parts: [{ type: "tool_result", call_id: "c1", name: "echo", content: note }] }, "nothing"],
      ["the note in a longer text", user(`${note} go on`), "nothing"],
      ["the note and a part", { role: "user", parts: [...user(note).parts, { type: "text", text: "go on" }] }, "nothing"],
      ["an interrupt's", user(INTERRUPTED), "interrupted"],
    ];
    for (const [what, message, expected] of ends) expect([note, what, ending([message])]).toEqual([note, what, expected]);
  }
  // Only the last message counts: a turn that failed, and the cut one after it, read as cut off.
  expect([ending([user(FAILED), user(CUT_OFF)]), ending([user(CUT_OFF), user(FAILED)])]).toEqual(["cut off", "failed"]);
});

/** How a run of `flow` left each agent of `agents`, once `after` did what its host does. */
interface Ending {
  readonly flow?: string;
  readonly replies: ConstructorParameters<typeof ScriptedModel>[0];
  readonly options?: (stop: AbortController) => Partial<RunFlowOptions>;
  /** The message `runFlow` rejects with; it resolves by default. */
  readonly rejects?: string;
  readonly after?: (log: string) => Promise<unknown>;
  /** Keep the log up to the first line that holds this text, as a crash there would. */
  readonly cut?: string;
  readonly flowOf?: (flow: ComposedFlow) => ComposedFlow;
  readonly agents?: Readonly<Record<string, string>>;
}

const looks = callReply(look("a", "c1"));
const waits = callReply(["wait", {}, "c2"]);
const auth = () => new ProviderError("auth", "the key is refused");
const STRUCTURED = agentFlow(["look"], { output: "Answer", more: "typedefs:\n  Answer: {a: int}\n" });

/** `reply`, and `nodes` beside it. */
const beside = (nodes: string) => `
id: beside
name: beside
llm_config: {provider: openai, model: test-model}
input: {score: !float 0}
nodes:
  reply: {kind: agent, tools: [look, wait], prompt: go, output: !str}
${nodes}`;

const ENDINGS: Record<string, Ending> = {
  "failed: its model call fails": { replies: [looks, auth()] },
  "failed: its first model call fails": { replies: [auth()] },
  "failed: its model can't be made": {
    replies: [],
    options: () => ({
      models: {
        env,
        createModel: () => {
          throw new Error("no such model here");
        },
      },
    }),
  },
  "failed: its model call times out, once its retries are spent": {
    replies: [looks, new ProviderError("timeout", "no reply in 600 s")],
    options: () => ({ env: hostEnv(root, { YIAN_MODEL_RETRIES: "0" }) }),
  },
  "failed: its tool throws": { replies: [looks, callReply(["boom", {}, "c2"])] },
  "failed: its reply is cut off at the token limit": { replies: [looks, truncated("Let me", ["look", '{"at": "', "c2"])] },
  "failed: its structured answer is wrong each time": { flow: STRUCTURED, replies: [looks, ...Array.from({ length: 5 }, () => textReply("no"))] },
  "failed: its answer breaks its assert": {
    flow: agentFlow(["look"], { output: "str", rest: "    asserts: [\"output != 'no'\"]\n" }),
    replies: [looks, textReply("no")],
  },
  "failed, and its run is cancelled after": { replies: [looks, auth()], after: (log) => cancel(log).catch(() => null) },
  "cut off: its process dies in its first model call": { replies: [textReply("done")], cut: '"kind":"llm_config"' },
  "cut off: its process dies as its model streams": { replies: [looks, textReply("done")], cut: '"kind":"tool_result"' },
  "cut off: its process dies between two tries of a model call": {
    replies: [looks, new ProviderError("overloaded", "down"), textReply("done")],
    cut: '"error":{"kind":"overloaded"',
  },
  "cut off: its process dies after a wrong structured answer": {
    flow: STRUCTURED,
    replies: [looks, textReply("ok"), textReply("no"), textReply('{"a": 1}')],
    cut: '"text":"no"',
  },
  "cut off: its host stops the run, as a deadline of the host's does": {
    rejects: "too late",
    flow: agentFlow(["look", "stop"]),
    replies: [looks, callReply(["stop", {}, "c2"])],
    options: (stop) => {
      const ends = tool({
        name: "stop",
        description: "Stop the run.",
        parameters: { type: "object", properties: {} },
        execute: () => {
          stop.abort(new DOMException("too late", "TimeoutError"));
          return "stopped";
        },
      });
      return { signal: stop.signal, tools: { ...TOOLS, stop: ends } };
    },
  },
  "cut off: its host's onEvent throws": {
    rejects: "the host's screen is gone",
    replies: [looks, textReply("done")],
    options: () => ({
      onEvent: (event) => {
        if (event instanceof ToolCallFinished) throw new Error("the host's screen is gone");
      },
    }),
  },
  "cut off: its host cancels the run": { replies: [looks, waits], after: (log) => cancel(log) },
  "cut off: the node beside it fails": {
    flow: beside(`  tidy: {kind: code, output: !str, code: "throw new Error('no cloth')"}\noutput: \${tidy.output}\n`),
    replies: [looks, waits],
  },
  "cut off: its run fails, as no node can reach its output": {
    flow: beside(`  gate:
    kind: case
    cases: [{when: "\${input.score >= 1.0}", then: tidy}]
  tidy: {kind: code, output: !str, code: return "x"}
output: \${tidy.output}
`),
    flowOf: requiredEndFlow,
    replies: [looks, waits],
  },
  "in a map: the item that failed, and the one beside it": {
    flow: `
id: mapped
name: mapped
llm_config: {provider: openai, model: test-model}
input: {items: !list(str) [a, b, c]}
nodes:
  each:
    kind: map
    over: \${input.items}
    nodes:
      work: {kind: agent, tools: [look, wait], prompt: go, output: !str}
    output: \${work.output}
output: !str done
`,
    replies: [looks, waits, looks, auth()],
    agents: { "each#0/work": "cut off", "each#1/work": "failed", "each#2/work": "nothing" },
  },
  "in a loop: a turn's agent that failed, after the turn that answered": {
    flow: CHAT_PAIR,
    replies: [textReply("hi"), looks, auth()],
    agents: { "chat#0/reply": "finished", "chat#1/reply": "failed", "chat#2/reply": "nothing" },
  },
  "in a loop: a turn's agent whose neighbour failed": {
    flow: CHAT_PAIR.replace("return 1", "throw new Error('no cloth')"),
    replies: [looks, waits],
    agents: { "chat#0/reply": "cut off" },
  },
  "in a called flow": {
    flow: `
id: called
name: called
llm_config: {provider: openai, model: test-model}
${TEAM}nodes:
  ask: {kind: call, call: team}
output: \${ask.output}
`,
    replies: [looks, waits, looks, auth()],
    agents: { "ask/first": "cut off", "ask/second": "failed" },
  },
  "in a flow a model called: its own failure, not its caller's, which goes on": {
    flow: agentFlow(["look", "team", "wait"], { more: TEAM }),
    replies: [callReply(["team", {}, "c1"]), looks, waits, looks, auth(), waits],
    agents: { reply: "cut off", "reply/team#0/first": "cut off", "reply/team#0/second": "failed" },
  },
  "in a flow a model called, whose caller fails later": {
    flow: agentFlow(["look", "team", "wait"], { more: TEAM }),
    replies: [callReply(["team", {}, "c1"]), looks, waits, looks, auth(), auth()],
    agents: { reply: "failed", "reply/team#0/first": "cut off", "reply/team#0/second": "failed" },
  },
  "an agent whose called flow can't grow the run, which the log records under its name, goes on": {
    flow: agentFlow(["look", "team", "wait"], { more: TEAM }),
    replies: [callReply(["team", {}, "c1"]), waits],
    options: () => ({ env: hostEnv(root, { YIAN_MAX_TOTAL_NODES: "4" }) }),
    agents: { reply: "cut off" },
  },
};

for (const [name, { flow = agentFlow(["look", "wait", "boom"]), agents, ...run }] of Object.entries(ENDINGS)) {
  test(`how a log ends an agent, ${name}`, async () => {
    const stop = new AbortController();
    const options = { env, tools: TOOLS, ...run.options?.(stop) };
    const loaded = (run.flowOf ?? ((each: ComposedFlow) => each))(await loadFlow(flow, { env: options.env ?? env }));
    let log = runLog();
    const models = serving(new ScriptedModel(run.replies, CONFIG));
    const random = () => 0;
    // One node at a time, so the replies go to the agents in the order they start.
    const running = runFlow(loaded, {}, { numWorkers: 1, scheduler: virtualScheduler(START), random, models, log, ...options });
    expect(await running.then(() => null, (error: Error) => error.message)).toBe(run.rejects ?? null);
    await run.after?.(log);
    if (run.cut !== undefined) {
      const lines = linesOf(log);
      const at = lines.findIndex((line) => line.includes(run.cut!));
      expect(at).toBeGreaterThan(0);
      log = runLog(lines.slice(0, at + 1));
    }
    const expected = agents ?? { reply: name.slice(0, name.search(/[:,]/)) };
    const found: Record<string, string> = {};
    for (const agent of Object.keys(expected)) {
      const messages = await unfinishedMessages(log, agent, { flow: run.flowOf === undefined ? null : loaded });
      found[agent] = messages === null ? "finished" : ending(messages);
    }
    expect(found).toEqual(expected);
  });
}

test("an agent that failed while an interrupt waited for it ends as the interrupt ends it", async () => {
  const tools = {
    ...TOOLS,
    boom: tool({
      name: "boom",
      description: "Throw once interrupted.",
      parameters: { type: "object", properties: {} },
      execute: async () => {
        await interrupt(log, "box", { env });
        throw new Error("the command was killed");
      },
    }),
  };
  const log = runLog();
  const models = serving(new ScriptedModel([looks, callReply(["boom", {}, "c2"])], CONFIG));
  const { failure } = await runFlow(await loadFlow(agentFlow(["look", "boom"])), {}, { env, log, models, tools });
  expect([failure?.nodeId, failure?.code]).toEqual(["reply", "node.execute"]);
  expect(ending(await unfinished(log))).toBe("interrupted");
});

test("an agent that finished, in a run that failed after it, gives null: its new_messages keep the next run from paying twice", async () => {
  const PAY = `
id: pay
name: pay
llm_config: {provider: openai, model: test-model}
input:
  history: !list(Message)
  message: !Message
nodes:
  reply:
    kind: agent
    input: {history: "\${input.history}", message: "\${input.message}"}
    tools: [pay]
    prompt: ["\${history}", "\${message}"]
    output: !str
  note: {kind: call, call: note, input: {text: "\${reply.output}"}, output: !str}
output: \${note.output}
`;
  const parameters = { type: "object", properties: { text: { type: "string" } } };
  let paid = 0;
  let up = false;
  const tools = {
    pay: tool({ name: "pay", description: "Pay Bob.", parameters, execute: () => `payment ${(paid += 1)}` }),
    note: tool({
      name: "note",
      description: "Write a note.",
      parameters,
      execute: () => {
        if (!up) throw new Error("the notes service is down");
        return "noted";
      },
    }),
  };
  /** Run a turn over a model that pays unless its history says it did. */
  const turn = async (history: Message[], message: Message) => {
    const log = runLog();
    const paying = history.some(({ role }) => role === "tool") ? [] : [callReply(["pay", {}, "c1"])];
    const models = serving(new ScriptedModel([...paying, textReply("It's paid.")], CONFIG));
    return { log, result: await runFlow(await loadFlow(PAY), { history, message }, { env, log, models, tools }) };
  };
  const first = await turn([], user("Pay Bob", "Ann"));
  expect([first.result.status, first.result.failure?.nodeId]).toEqual(["failed", "note"]);
  expect(await unfinishedMessages(first.log, "reply")).toBeNull();
  const done = (await agentAt(first.log, "reply")).messages!;
  expect(results(done)).toEqual(["payment 1"]);
  up = true;
  const next = await turn([user("Pay Bob", "Ann"), ...done], user("Did it work?", "Ann"));
  expect([next.result.status, paid]).toEqual(["succeeded", 1]);
});

/** Agents under each kind of node a run grows its graph with, all after `first`. */
const NESTED = `
id: nested
name: nested
llm_config: {provider: openai, model: test-model}
defs:
  ask_helper:
    description: Ask the helper.
    nodes:
      helper: {kind: agent, prompt: help, output: !str}
    output: \${helper.output}
input:
  items: !list(str) [a]
nodes:
  first: {kind: agent, prompt: go, tools: [wait, ask_helper], output: !str}
  fetch:
    kind: call
    call: ask_helper
    runs_after: [first]
  each:
    kind: map
    over: \${input.items}
    runs_after: [first]
    nodes:
      echo: {kind: agent, prompt: go, output: !str}
      size: {kind: code, output: !int, code: return 1}
    output: \${echo.output}
  chat:
    kind: loop
    runs_after: [first]
    input: {closed: !bool false}
    until: \${closed}
    max: 3
    nodes:
      turns:
        kind: loop
        input: {closed: !bool false}
        until: \${closed}
        max: 3
        nodes:
          reply: {kind: agent, prompt: go, output: !str}
        output: {closed: !bool true}
    output: {closed: !bool true}
output: !str done
`;

test("an agent that hasn't started gives [], wherever a run would put it; any other id is refused", async () => {
  const { log, result } = await ran(NESTED, [callReply(["wait", {}, "c1"])]);
  expect(result.status, result.failure?.message).toBe("waiting");
  for (const id of ["fetch/helper", "each#0/echo", "each#12/echo", "chat#0/turns#2/reply", "chat#1/turns#0/reply", "first/ask_helper#0/helper"]) {
    expect([id, await unfinishedMessages(log, id)]).toEqual([id, []]);
  }
  const refused = [
    // No node of a run of this flow: a static path, or a number too many, missing or misspelled.
    "nobody", "", "chat/turns/reply", "chat#0/turns/reply", "chat/turns#0/reply", "chat#01/turns#0/reply", "chat#/turns#0/reply", "chat#0/reply",
    "chat#0/turns#0/reply#0", "each/echo", "fetch#0/helper", "fetch/helper/x", "first#0", "first/ask_helper/helper", "first/helper", "first/wait#0/helper",
    // Nodes, but no agents.
    "fetch", "chat", "chat#0/turns", "each#0/size", "__start__", "first/ask_helper#0/__start__",
  ];
  for (const id of refused) {
    const error = await unfinishedMessages(log, id).catch((thrown: unknown) => thrown);
    expect([id, (error as Error).name, (error as Error).message]).toEqual([id, "RangeError", `run log ${log}: its flow has no agent '${id}'`]);
  }
});

test("an agent that a flow built in code names like a turn's is known by that id alone", async () => {
  const agent = new AgentNode("w#1/x", { prompt: "go", llmConfig: CONFIG, tools: ["wait"] });
  const flow = new ComposedFlow(graph([agent], [["__start__", "w#1/x"], ["w#1/x", "__end__"]]));
  const log = runLog();
  const model = new ScriptedModel([callReply(["wait", {}, "c1"])], CONFIG);
  expect((await runFlow(flow, {}, { env, log, models: serving(model), tools: TOOLS })).status).toBe("waiting");
  expect((await unfinishedMessages(log, "w#1/x", { flow }))?.map(({ role }) => role)).toEqual(["assistant", "tool", "user"]);
  expect(await unfinishedMessages(log, "w#2/x", { flow }).catch(String)).toBe(`RangeError: run log ${log}: its flow has no agent 'w#2/x'`);
});

test("every agent a run started is known by the id its log gives it", async () => {
  const replies = [callReply(["ask_helper", {}, "c1"]), ...Array.from({ length: 6 }, () => textReply("ok"))];
  const { log, result } = await ran(NESTED, replies);
  expect(result.status, result.failure?.message).toBe("succeeded");
  const started = new Set([...iterRunRecords(log, { kinds: ["node_started"] })].map(({ nodeId }) => nodeId!));
  const agents: string[] = [];
  for (const id of started) {
    const read = await unfinishedMessages(log, id).catch((error: Error) => error.message);
    if (read === null) agents.push(id);
    else expect(read).toContain("its flow has no agent");
  }
  expect(agents.sort()).toEqual(["chat#0/turns#0/reply", "each#0/echo", "fetch/helper", "first", "first/ask_helper#0/helper"]);
});

test("it refuses a log whose flow no longer loads", async () => {
  const { log } = await ran(agentFlow(["wait"]), [callReply(["wait", {}, "c1"])]);
  editRecordedFlow(log, (text) => text.replace("kind: agent", "kind: agnt"));
  await expect(unfinishedMessages(log, "reply")).rejects.toBeInstanceOf(LoadError);
});

test("it reads a log the same under any settings: it takes those the run recorded", async () => {
  const set = (vars: Record<string, string>) => hostEnv(root, vars);
  const retries = { YIAN_AGENT_RETRIES: "4", YIAN_MODEL_RETRIES: "1" };
  const structured = agentFlow(["wait"], { output: "Optional(Answer)", more: "typedefs:\n  Answer: {a: int}\n" });
  const pairs: [Record<string, string>, Record<string, string>][] = [[{}, retries], [retries, {}], [retries, { YIAN_AGENT_RETRIES: "9" }]];
  for (const [own, others] of pairs) {
    const log = runLog();
    const models = serving(new ScriptedModel([callReply(["wait", {}, "c1"])], CONFIG));
    const result = await runFlow(await loadFlow(structured, { env: set(own) }), {}, { env: set(own), log, models, tools: TOOLS });
    expect(result.status, result.failure?.message).toBe("waiting");
    const under = await withEnv(set(others), () => unfinished(log));
    expect(results(under)).toEqual([UNKNOWN]);
    expect(under).toEqual(await withEnv(set(own), () => unfinished(log)));
  }
});

test("it reads and replays the log once", async () => {
  const { log } = await ran(agentFlow(["wait"]), [callReply(["wait", {}, "c1"])]);
  const replays = spyOn(MemoryRunLog, "fromRecords");
  try {
    await unfinishedMessages(log, "reply");
    expect(replays).toHaveBeenCalledTimes(1);
  } finally {
    replays.mockRestore();
  }
});
