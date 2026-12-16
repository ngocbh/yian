/**
 * `endedByInterrupt`, which says from a turn's messages whether an interrupt stopped the agent they
 * end with, beside the exact answer in the run's log: the agent's `interrupted` step. Each turn
 * here is one run: a `take`, then an AGENT that the inbox also steers.
 */

import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { ModelCallFinished, NodeStarted, type RunEvent } from "../../src/events.ts";
import { type ChatModel, type Event, EventStream, Finish, TextDelta } from "../../src/llm/events.ts";
import type { Request, Response } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { rebuildMessages } from "../../src/nodes/agent/messages.ts";
import { advance, endedByInterrupt, interrupt, iterRunRecords, type Message, runFlow, send } from "../../src/run_entry.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { callReply, NO_ENV, serving, textReply } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-ended-by-interrupt-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const CONFIG = { provider: "anthropic", model: "claude-test" };
const env = { env: NO_ENV };
let runs = 0;
const runLog = () => join(root, `${++runs}.jsonl`);

/**
 * The text that ends an interrupted agent's messages, spelled out: hosts carry it in the histories
 * of earlier runs, so `endedByInterrupt` has to know it whatever yian writes later.
 */
const MARKER = "[interrupted by the user]";
const user = (text: string): Message => ({ role: "user", parts: [{ type: "text", text }] });
const assistant = (text: string): Message => ({ role: "assistant", parts: [{ type: "text", text }] });
const roles = (messages: readonly Message[]) => messages.map((message) => message.role);

/** One turn: what was said, then the reply's new messages, after the turns of `history`. */
const turnFlow = (output: string, tools: readonly string[]) => `
id: turn
name: turn
typedefs:
  Answer: {a: int}
input:
  box: !Inbox(Message)
  history: !list(list(Message)) []
nodes:
  heard:
    kind: call
    call: take
    input: {from: "\${input.box}", take: all}
  reply:
    kind: agent
    steer_inbox: \${input.box}
    tools: [${tools.join(", ")}]
    input: {said: "\${heard.output.events}"}
    prompt: ["\${said}"]
    output: !${output}
output: !list(list(Message)) \${input.history + [heard.output.events + reply.new_messages]}
`;

/** What a turn's run does: `during` runs in each model call before it starts (`k` 0) and after its kth event. */
interface Turn {
  readonly script: (Response | Event[])[];
  readonly said?: Message;
  readonly output?: string;
  readonly tool?: (log: string) => unknown;
  readonly during?: (log: string, call: number, k: number) => unknown;
  readonly onEvent?: (log: string, event: RunEvent) => void;
  readonly history?: Message[][];
}

/** `model` with `during` run in each call, as `Turn` says. */
function hooked(model: ScriptedModel, during: (call: number, k: number) => unknown): ChatModel {
  return {
    provider: model.provider,
    model: model.model,
    stream(request: Request, options?: { signal?: AbortSignal }): EventStream {
      const inner = model.stream(request, options);
      const call = model.requests.length;
      return new EventStream(
        (async function* () {
          let k = 0;
          await during(call, k);
          for await (const event of inner) {
            yield event;
            await during(call, ++k);
          }
        })(),
        () => inner.close(),
      );
    },
  };
}

/** Run one turn; return its run's end, its log, the turns it gave and how many model calls it made. */
async function turn({ script, said = user("hi"), output = "Optional(str)", tool, during, onEvent, history }: Turn) {
  const log = runLog();
  const flow = await loadFlow(turnFlow(output, tool === undefined ? [] : ["look"]));
  const model = new ScriptedModel(script, CONFIG);
  const look = new FunctionTool({
    name: "look",
    description: "Look.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => tool?.(log) ?? "seen",
  });
  const options = {
    ...env,
    numWorkers: 0,
    tools: tool === undefined ? null : { look },
    models: serving(hooked(model, (call, k) => during?.(log, call, k))),
    onEvent: (event: RunEvent) => onEvent?.(log, event),
  };
  const first = await runFlow(flow, history === undefined ? {} : { history }, { ...options, log, llmConfig: CONFIG });
  expect(first.status, first.failure?.message).toBe("waiting");
  await send(log, "box", said, env);
  const result = await advance({ ...options, log });
  return { result, log, turns: (result.output ?? []) as Message[][], calls: model.requests.length };
}

/** The agents of the run at `log` that an interrupt stopped, as the docs read them. */
function stopped(log: string): (string | null)[] {
  const agents = new Set<string | null>();
  for (const { nodeId, envelope } of iterRunRecords(log, { kinds: ["node_step"] })) {
    const { record } = envelope;
    if ("step" in record && record.step["kind"] === "interrupted") agents.add(nodeId);
  }
  return [...agents];
}

/** How many `interrupted` records the log at `log` holds. */
const pressed = (log: string) => [...iterRunRecords(log, { kinds: ["interrupted"] })].length;

const chunks = (...texts: string[]): Event[] => [...texts.map((text) => new TextDelta(0, text)), new Finish({ reason: "stop" })];
const press = (log: string) => interrupt(log, "box", env);
const empty = () => chunks();

/** An agent stopped at each point, how many model calls it made, and the roles of the messages it left before the marker. */
const CUT: Record<string, { turn: Turn; calls: number; left: Message["role"][] }> = {
  "before its first model call": {
    turn: {
      script: [],
      onEvent: (log, event) => void (event instanceof NodeStarted && event.nodeId === "reply" && press(log)),
    },
    calls: 0,
    left: [],
  },
  "before any text of its reply": {
    turn: { script: [chunks("", "x")], during: (log, _call, k) => k === 1 && press(log) },
    calls: 1,
    left: [],
  },
  "in the middle of its reply": {
    turn: { script: [chunks("one", " two", " three")], during: (log, _call, k) => k === 2 && press(log) },
    calls: 1,
    left: ["assistant"],
  },
  "during a tool call": {
    turn: { script: [callReply(["look", {}, "c1"], ["look", {}, "c2"])], tool: async (log) => void (await press(log)) },
    calls: 1,
    left: ["assistant", "tool", "tool"],
  },
  "during a structured answer": {
    turn: { script: [chunks('{"value": {"a"', ": 1}}")], output: "Optional(Answer)", during: (log, _call, k) => k === 1 && press(log) },
    calls: 1,
    left: [],
  },
};

for (const [when, { turn: made, calls, left }] of Object.entries(CUT)) {
  test(`an agent stopped ${when} ends its turn with the marker, and its log has its step`, async () => {
    const { result, log, turns, calls: called } = await turn(made);
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(called).toBe(calls);
    expect(roles(turns[0]!)).toEqual(["user", ...left, "user"]);
    expect(endedByInterrupt(turns[0]!)).toBe(true);
    expect(stopped(log)).toEqual(["reply"]);
  });
}

test("an agent that answered, in text or with a value, didn't end by an interrupt", async () => {
  for (const made of [{ script: [textReply("done")] }, { script: [textReply('{"value": {"a": 1}}')], output: "Optional(Answer)" }]) {
    const { result, log, turns } = await turn(made);
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(roles(turns[0]!)).toEqual(["user", "assistant"]);
    expect(endedByInterrupt(turns[0]!)).toBe(false);
    expect([stopped(log), pressed(log)]).toEqual([[], 0]);
  }
});

test("an interrupt that lands after the whole reply is recorded, but stopped no one", async () => {
  const { log, turns } = await turn({
    script: [textReply("done")],
    onEvent: (path, event) => void (event instanceof ModelCallFinished && press(path)),
  });
  expect(turns).toEqual([[user("hi"), assistant("done")]]);
  expect(endedByInterrupt(turns[0]!)).toBe(false);
  expect([stopped(log), pressed(log)]).toEqual([[], 1]);
});

test("a typed line with the marker's words that ends a turn looks the same, unless its send has an author", async () => {
  const typed = user(MARKER);
  for (const [said, same] of [[typed, true], [{ ...typed, author: "Ann" }, false]] as const) {
    // Taken as the turn's message, and an empty reply.
    const taken = await turn({ script: [empty()], said });
    expect(taken.turns).toEqual([[said]]);
    // Read as a steer, and an empty reply to it.
    const steered = await turn({
      script: [textReply("one"), empty()],
      during: (log, call, k) => call === 1 && k === 1 && send(log, "box", said, env),
    });
    expect(steered.turns).toEqual([[user("hi"), assistant("one"), said]]);
    for (const { turns, log } of [taken, steered]) {
      expect(endedByInterrupt(turns[0]!)).toBe(same);
      expect([stopped(log), pressed(log)]).toEqual([[], 0]);
    }
  }
});

test("a typed line with the marker's words that a reply answers doesn't end its turn", async () => {
  const { turns } = await turn({ script: [textReply("who did?")], said: user(MARKER) });
  expect(endedByInterrupt(turns[0]!)).toBe(false);
});

test("a turn of several agents is asked about its last one, and one agent's messages about that one", async () => {
  const flow = await loadFlow(`
id: two
name: two
input: {box: !Inbox(Message)}
nodes:
  a: {kind: agent, steer_inbox: "\${input.box}", prompt: a, output: !Optional(str)}
  b: {kind: agent, steer_inbox: "\${input.box}", input: {a: "\${a.output}"}, prompt: b, output: !Optional(str)}
output: !list(list(Message)) \${[a.new_messages, b.new_messages]}
`);
  const log = runLog();
  const model = hooked(new ScriptedModel([chunks("one", " two"), textReply("three")], CONFIG), (call, k) => call === 1 && k === 1 && press(log));
  const { output } = await runFlow(flow, {}, { ...env, numWorkers: 0, models: serving(model), log, llmConfig: CONFIG });
  const [a, b] = output as Message[][];
  expect([endedByInterrupt(a!), endedByInterrupt(b!)]).toEqual([true, false]);
  expect([endedByInterrupt([...a!, ...b!]), endedByInterrupt([...b!, ...a!])]).toEqual([false, true]);
  expect(stopped(log)).toEqual(["a"]);
});

test("an agent whose output can't be null fails, so only its log's step says that it was stopped", async () => {
  const { result, log } = await turn({ script: [chunks("one", " two")], output: "str", during: (path, _call, k) => k === 1 && press(path) });
  expect([result.status, result.failure?.code, result.output]).toEqual(["failed", "agent.interrupted", null]);
  expect(stopped(log)).toEqual(["reply"]);
});

test("a stopped turn still says so after a new run took it as its history, whose log says nothing of it", async () => {
  const old = await turn({ script: [chunks("one", " two")], during: (log, _call, k) => k === 1 && press(log) });
  const { turns, log } = await turn({ script: [textReply("done")], said: user("go on"), history: old.turns });
  expect(turns).toEqual([old.turns[0]!, [user("go on"), assistant("done")]]);
  expect(turns.map(endedByInterrupt)).toEqual([true, false]);
  expect(stopped(log)).toEqual([]);
});

test("the message an interrupted agent's steps rebuild to is the one endedByInterrupt knows", () => {
  const written = rebuildMessages([{ kind: "interrupted", by: 5n }], null).toObject() as Message[];
  expect(written).toEqual([user(MARKER)]);
  expect(endedByInterrupt(written)).toBe(true);
});

test("only a last user message of that one text, with no author, ends a turn by an interrupt", () => {
  const marker = user(MARKER);
  const text = { type: "text", text: MARKER } as const;
  const image = { type: "media", mime: "image/png", file: { uri: "media/a.png" } };
  const ends: [string, unknown[], boolean][] = [
    ["nothing", [], false],
    ["the marker", [marker], true],
    ["the marker with null fields", [{ ...marker, author: null, protocol: null, provider_payload: null }], true],
    ["the marker, then a reply", [marker, assistant("ok")], false],
    ["an author", [{ ...marker, author: "Ann" }], false],
    ["an empty author", [{ ...marker, author: "" }], false],
    ["the assistant", [{ ...marker, role: "assistant" }], false],
    ["no part", [{ role: "user", parts: [] }], false],
    ["a second text", [{ role: "user", parts: [text, { type: "text", text: "and more" }] }], false],
    ["a text before it", [{ role: "user", parts: [{ type: "text", text: "context" }, text] }], false],
    ["an image after it", [{ role: "user", parts: [text, image] }], false],
    ["a part of another kind", [{ role: "user", parts: [{ type: "refusal", text: MARKER }] }], false],
    ["more words", [user(`${MARKER} `)], false],
  ];
  for (const [name, messages, ended] of ends) expect([name, endedByInterrupt(messages as Message[])]).toEqual([name, ended]);
});
