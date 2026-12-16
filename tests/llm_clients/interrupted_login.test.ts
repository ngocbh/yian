/**
 * An interrupted turn ends without its login (#2062): a start that opens interrupted after an earlier one called a
 * model only replays what the log holds, so it binds no connection, reads no login and records no `llm_config`. A
 * start that isn't interrupted, and another agent on the same name, still bind as before.
 */

import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { ModelCallStarted, type RunEvent } from "../../src/events.ts";
import { Message, Request, TextPart } from "../../src/llm/messages.ts";
import { ConnectionFault } from "../../src/llm_clients/auth/index.ts";
import { chatModelTarget, type ModelAccess } from "../../src/llm_clients/factory.ts";
import { callModel, ReplayModel } from "../../src/nodes/agent/live.ts";
import { CapabilityFault } from "../../src/nodes/base.ts";
import { advance, agentCall, agentCalls, complete, interrupt, pendingCalls, runFlow, send } from "../../src/run.ts";
import { NodeStepRecord, type RunLog, type RunRecord } from "../../src/runtime/log.ts";
import { pending } from "../../src/tools/context.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { anthropicStream, signedThinking, textBlock, toolUse } from "../helpers/anthropic_stub.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { ConnectionRig, keyOf } from "../helpers/connection_rig.ts";
import { chatTool, inOrder, type Replier, type Reply, recording, rejected, responsesText, sse, toolReply } from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-interrupted-login-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;

/** A `ConnectionRig` in a folder of its own under `dir`. */
class Rig extends ConnectionRig {
  constructor() {
    super(join(dir, String(rigs++)));
  }
}

/** `recording`'s access, which reads a config's structured target as yian's own does, with no credential. */
function targeting(rig: Rig, reply: Replier): ReturnType<typeof recording> {
  const models = recording(rig.env, reply);
  return Object.assign(models, {
    structuredTarget: (config: Readonly<Record<string, unknown>>) =>
      chatModelTarget(config, { env: rig.env, connections: models.connections as ModelAccess["connections"] & object }),
  });
}

/** The `act` tool, whose calls `ran` counts. */
function acting(ran: string[] = []) {
  const parametersJsonSchema = { type: "object", properties: {} };
  const execute = async () => (ran.push("act"), "acted");
  return { act: new FunctionTool({ name: "act", description: "Act.", parametersJsonSchema, execute }) };
}

/** Stop the host as a start's `nth` model call goes out. */
const stopAtCall = (nth: number) => {
  let calls = 0;
  return (event: RunEvent) => {
    if (event instanceof ModelCallStarted && ++calls === nth) throw new Error("host stopped");
  };
};

/** The kinds of the steps `node` recorded. */
const kindsOf = (rig: Rig, node: string) =>
  rig.records().flatMap(({ kind, payload }) => (kind === "node_step" && payload["node_id"] === node ? [payload["step"].kind] : []));

/** An OpenAI Responses stream whose reply `text` was cut off at the output token limit. */
function cutText(text: string): string[] {
  const message = { id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text }] };
  const response = { id: "resp_1", status: "incomplete", incomplete_details: { reason: "max_output_tokens" }, output: [message] };
  return sse([
    ["response.output_item.added", { output_index: 0, item: { ...message, content: [] } }],
    ["response.output_text.delta", { output_index: 0, content_index: 0, item_id: "msg_1", delta: text }],
    ["response.incomplete", { response }],
  ]);
}

/** A chat whose turns each name the connection their reply calls, steered and interrupted on `notes`. */
const TURNS = `id: chat
name: chat
typedefs:
  Turn: {text: str, connection: str}
input:
  said: !Inbox(Turn)
  notes: !Inbox(str)
nodes:
  turns:
    kind: loop
    input: {said: "\${input.said}", notes: "\${input.notes}", last: !Optional(str) null}
    times: 2
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.said}"}}
      turn: {kind: code, input: {events: "\${heard.output.events}"}, output: !Turn , code: "return inputs.events[0]"}
      reply:
        kind: agent
        input: {text: "\${turn.output.text}"}
        prompt: "\${text}"
        llm_config: {connection: "\${turn.output.connection}"}
        steer_inbox: \${input.notes}
        tools: [act]
        output: !Optional(str)
    output: {last: "\${reply.output}"}
output: \${turns.output.last}
`;

test("the issue's example: an interrupt ends a turn whose login is gone after its model call, and the next turn binds another", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-w", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
  const home = await rig.save("home", "sk-h");
  const ran: string[] = [];
  const models = recording(rig.env, inOrder(chatTool("act", "{}"), responsesText("from home")));
  const options = { log: rig.log, env: rig.env, models, tools: acting(ran) };
  expect((await runFlow(await loadFlow(TURNS), {}, options)).status).toBe("waiting");
  await send(rig.log, "said", { text: "hi", connection: "work" });
  // Stopped as the reply's second call goes out: the first called `act`, which ran.
  await rejected(advance({ ...options, onEvent: stopAtCall(2) }));
  expect(ran).toEqual(["act"]);
  await rig.store.remove("work");
  expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  await interrupt(rig.log, "notes");
  const before = rig.steps("llm_config").length;
  expect((await advance(options)).status).toBe("waiting");
  // The turn ended null, with nothing sent, no tool run and no connection bound.
  expect(models.requests).toHaveLength(1);
  expect(ran).toEqual(["act"]);
  expect(rig.steps("llm_config")).toHaveLength(before);
  expect(kindsOf(rig, "turns#0/reply").at(-1)).toBe("interrupted");
  // Its calls still say the connection they used, as the start that made them recorded it.
  const calls = agentCalls(rig.log).filter((entry) => entry.nodeId === "turns#0/reply");
  expect(calls.map((entry) => [entry.n, entry.finish, entry.connection?.name])).toEqual([[2, "tool_calls", "work"]]);
  const view = await agentCall(rig.log, { nodeId: "turns#0/reply", n: 2 }, { env: rig.env });
  expect([view.connection?.name, view.connection?.provider, view.attempts.map((attempt) => attempt.connection?.name)]).toEqual(["work", "vllm", ["work"]]);
  // Its request is rebuilt on the config that start recorded, and the view says the interrupt ended it.
  expect([view.request !== null, view.unrebuilt, view.digestMismatch, view.interrupted]).toEqual([true, null, false, true]);
  // The next turn asks for another name, which it binds.
  await send(rig.log, "said", { text: "again", connection: "home" });
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "from home"]);
  expect(models.requests.map((sent) => [new URL(sent.url).host, keyOf(sent)])).toEqual([["gpu.example", "sk-w"], ["api.openai.com", "sk-h"]]);
  expect(rig.bound().at(-1)).toEqual(["home", "home", home]);
});

test("an interrupted start that called a model reads no saved login, even ones that can't be read", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, inOrder(toolReply("act", "{}"), responsesText("done")));
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  expect((await runFlow(await loadFlow(TURNS), {}, options)).status).toBe("waiting");
  await send(rig.log, "said", { text: "hi", connection: "work" });
  await rejected(advance({ ...options, onEvent: stopAtCall(2) }));
  await interrupt(rig.log, "notes");
  const [text, restore] = [rig.text(), rig.spoil()];
  expect((await advance(options)).status).toBe("waiting");
  restore();
  expect(rig.text().startsWith(text)).toBe(true);
  expect(models.requests).toHaveLength(1);
});

test("a start that isn't interrupted is still refused before anything is appended", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, inOrder(toolReply("act", "{}"), responsesText("done")));
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  expect((await runFlow(await loadFlow(TURNS), {}, options)).status).toBe("waiting");
  await send(rig.log, "said", { text: "hi", connection: "work" });
  await rejected(advance({ ...options, onEvent: stopAtCall(2) }));
  await rig.store.remove("work");
  const text = rig.text();
  for (let i = 0; i < 2; i++) {
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  }
  expect(rig.text()).toBe(text);
});

test("another agent in flight on the lost name still holds the run, until it is interrupted too", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const asks = (id: string, inbox: string) =>
    `  ${id}: {kind: agent, prompt: hi, steer_inbox: "\${input.${inbox}}", tools: [act], llm_config: {connection: work}, output: !Optional(str) }\n`;
  const flow = await loadFlow(
    `id: f\nname: f\ninput:\n  one: !Inbox(str)\n  two: !Inbox(str)\nnodes:\n${asks("a", "one")}${asks("b", "two")}output:\n  a: \${a.output}\n  b: \${b.output}\n`,
  );
  const models = recording(rig.env, inOrder(toolReply("act", "{}"), toolReply("act", "{}"), responsesText("done")));
  const checked: string[][] = [];
  // Both wait for their call's approval, once each has called its model.
  const options = {
    log: rig.log,
    env: rig.env,
    models,
    tools: acting(),
    beforeToolCall: () => pending(),
    numWorkers: 2,
    checkLlmConfigs: async (configs: Readonly<Record<string, unknown>>) => void checked.push(Object.keys(configs).sort()),
  };
  expect((await runFlow(flow, {}, options)).waits).toHaveLength(2);
  await rig.store.remove("work");
  await interrupt(rig.log, "one");
  const held = pendingCalls(rig.log).find(({ node }) => node === "b")!;
  await complete(rig.log, held.callId, { output: "ok" }, { env: rig.env });
  const text = rig.text();
  // The host is asked about b, which still needs its login, and not about a, which ends on its interrupt.
  expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  expect(checked.at(-1)).toEqual(["b"]);
  expect(rig.text()).toBe(text);
  await interrupt(rig.log, "two");
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", { a: null, b: null }]);
  expect(checked.at(-1)).toEqual([]);
  expect(models.requests).toHaveLength(2);
});

test("a call held for approval when the login went is closed by the interrupt, and never runs", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const ran: string[] = [];
  const flow = await loadFlow(TURNS);
  const models = recording(rig.env, inOrder(toolReply("act", "{}")));
  const options = { log: rig.log, env: rig.env, models, tools: acting(ran), beforeToolCall: () => pending() };
  expect((await runFlow(flow, {}, options)).status).toBe("waiting");
  await send(rig.log, "said", { text: "hi", connection: "work" });
  expect((await advance(options)).waits.map(({ node }) => node)).toEqual(["turns#0/reply"]);
  await rig.store.remove("work");
  const { calls } = await interrupt(rig.log, "notes");
  expect(calls).toHaveLength(1);
  expect((await advance(options)).status).toBe("waiting");
  expect(ran).toEqual([]);
  expect(models.requests).toHaveLength(1);
  expect(kindsOf(rig, "turns#0/reply").at(-1)).toBe("interrupted");
});

// --- what the replay reads off the recorded config --------------------------- //

/** An agent with `output`, steered and interrupted on `notes`, calling `act`, on `work` with `config`'s other fields. */
const agentOn = (config: string, output: string, typedefs = "") => `id: f
name: f
${typedefs}input:
  notes: !Inbox(str)
llm_config: {connection: work${config}}
nodes:
  a: {kind: agent, prompt: hi, steer_inbox: "\${input.notes}", tools: [act], output: ${output} }
output: \${a.output}
`;

/** Run `flow` on `models` until the process dies right after the `nth` model call is recorded; remove `work`, then interrupt. */
async function diedAfterCall(rig: Rig, flow: string, models: ModelAccess, nth: number) {
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  let calls = 0;
  let died = false;
  const die = (_log: RunLog, record: RunRecord) => {
    if (died) throw new Error("killed");
    died = record instanceof NodeStepRecord && record.step["kind"] === "model_call" && ++calls === nth;
  };
  const loaded = await loadFlow(flow);
  await withAppendHook(die, () => rejected(runFlow(loaded, {}, options)));
  await rig.store.remove("work");
  expect(await rejected(advance(options))).toBeInstanceOf(ConnectionFault);
  await interrupt(rig.log, "notes");
  return options;
}

test("a structured agent on Anthropic's manual thinking replays its structured calls on the plan the recorded config gives", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a", { provider: "anthropic", model: "claude-opus-5-5" });
  const thinking = ", anthropic: {max_tokens: 4096, thinking: {type: enabled, budget_tokens: 1024}}";
  const flow = agentOn(thinking, "!Optional(Answer)", "typedefs:\n  Answer: {city: str}\n");
  const replies = [
    anthropicStream("tool_use", signedThinking("s1", "act first"), toolUse("t1", "act", {})),
    anthropicStream("end_turn", signedThinking("s2", "done"), textBlock("Paris it is")),
    // The structured call's first reply misses the field, so the next call corrects it.
    anthropicStream("end_turn", textBlock("{}")),
  ];
  const models = targeting(rig, (_sent, count) => [replies[Math.min(count, replies.length) - 1]!]);
  const options = await diedAfterCall(rig, flow, models, 3);
  const sent = models.requests.length;
  const result = await advance(options);
  // The structured call's digest matched, and the interrupt ended the correction before it went out.
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  expect(models.requests).toHaveLength(sent);
  expect(rig.steps("model_call").map((step) => step["purpose"])).toEqual(["chat", "chat", "structured_native"]);
});

test("an unstructured agent's reply cut at the token limit fails as it would have, naming the setting of the recorded config", async () => {
  const flow = agentOn("", "!Optional(str)");
  const replier = inOrder(toolReply("act", "{}"), cutText("half an ans"));
  // As the run fails when nothing stops it.
  const whole = new Rig();
  await whole.save("work", "sk-a");
  const ended = await runFlow(await loadFlow(flow), {}, { log: whole.log, env: whole.env, models: recording(whole.env, replier), tools: acting() });
  expect(ended.failure?.code).toBe("agent.output_truncated");
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, replier);
  const options = await diedAfterCall(rig, flow, models, 2);
  const result = await advance(options);
  expect([result.status, result.failure?.code, result.failure?.message]).toEqual(["failed", "agent.output_truncated", ended.failure?.message]);
  expect(result.failure?.message).toContain("openai.max_output_tokens");
  expect(models.requests).toHaveLength(2);
});

test("a host's own structured model, on an access that gives no structured target, still binds and replays as before", async () => {
  const flow = agentOn("", "!Optional(Answer)", "typedefs:\n  Answer: {city: str}\n");
  const replier = inOrder(toolReply("act", "{}"), responsesText("Paris it is"), responsesText("{}"));
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, replier);
  const saved = await rig.store.list();
  const options = await diedAfterCall(rig, flow, models, 3);
  const sent = models.requests.length;
  // Its plan comes off the model it builds, so it needs its connection.
  expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  expect(saved.map(({ name }) => name)).toEqual(["work"]);
  await rig.save("again", "sk-a");
  const result = await advance({ ...options, rebind: { work: "again" } });
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  expect(models.requests).toHaveLength(sent);
});

// --- a run cut anywhere, then interrupted ------------------------------------ //

/** An OpenAI Responses stream that calls `act` and then `note`, with call ids `act1` and `note1`. */
function actAndNote(): string[] {
  const item = (name: string, index: number) => ({
    id: `fc_${name}`,
    type: "function_call",
    name,
    arguments: "{}",
    call_id: `${name}1`,
    status: "completed",
    index,
  });
  const calls = [item("act", 0), item("note", 1)].map(({ index: _, ...call }) => call);
  return sse([
    ...calls.flatMap((call, index): [string, Record<string, unknown>][] => [
      ["response.output_item.added", { output_index: index, item: { ...call, arguments: "", status: "in_progress" } }],
      ["response.function_call_arguments.delta", { output_index: index, item_id: call.id, delta: "{}" }],
      ["response.output_item.done", { output_index: index, item: call }],
    ]),
    ["response.completed", { response: { id: "resp_1", status: "completed", output: calls } }],
  ]);
}

/** `act`, which may be sent again after a cut, and `note`, which may not; `ran` counts the calls of each. */
function actAndNoteTools(ran: string[]) {
  const parametersJsonSchema = { type: "object", properties: {} };
  const tool = (name: string, resumable: boolean) =>
    new FunctionTool({ name, description: `${name}.`, parametersJsonSchema, resumable, execute: async () => (ran.push(name), "done") });
  return { act: tool("act", true), note: tool("note", false) };
}

/**
 * The calls of node `a` that the records in `lines` started but gave no result, by tool name: its first reply calls
 * `act` then `note`, its second `act` (`toolReply`'s `call_1`).
 */
function cutCalls(lines: readonly string[]): string[] {
  const steps = lines
    .map((line) => JSON.parse(line))
    .filter(({ kind, payload }) => kind === "node_step" && payload["node_id"] === "a")
    .map(({ payload }) => ({ n: Number(payload["n"]), ...payload["step"] }));
  const results = new Set(steps.filter(({ kind }) => kind === "tool_result").map(({ call_id }) => call_id));
  const ids = [["act1", "note1"], ["call_1"]];
  const replies = new Map(steps.filter(({ kind }) => kind === "model_call").map(({ n }, i) => [n, ids[i] ?? []]));
  const name = (id: string) => (id === "call_1" ? "act" : id.replace(/1$/, ""));
  return steps
    .filter(({ kind }) => kind === "calls_started")
    .flatMap(({ reply, calls }) => (calls as number[]).map((index) => replies.get(Number(reply))![Number(index)]!))
    .filter((id) => !results.has(id))
    .map(name);
}

test.each([
  ["an unstructured agent", "!Optional(str)", "", (): Reply[] => [responsesText("Paris")]],
  [
    "a structured agent",
    "!Optional(Answer)",
    "typedefs:\n  Answer: {city: str}\n",
    (): Reply[] => [responsesText("Paris"), toolReply("ScalarWrapper", '{"value": {"city": "Paris"}}')],
  ],
])("%s cut after any record past its first model call, then interrupted, replays to its end and calls no model", async (_, output, typedefs, answer) => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const flow = await loadFlow(agentOn("", output, typedefs).replace("tools: [act]", "tools: [act, note]"));
  const ran: string[] = [];
  const models = targeting(rig, inOrder(actAndNote(), toolReply("act", "{}"), ...answer()));
  const options = { env: rig.env, models, tools: actAndNoteTools(ran) };
  const whole = await runFlow(flow, {}, { ...options, log: rig.log });
  expect([whole.status, whole.failure?.message, whole.output]).toEqual(["succeeded", undefined, output === "!Optional(str)" ? "Paris" : { city: "Paris" }]);
  const sent = models.requests.length;
  const lines = rig.text().split("\n").filter(Boolean);
  const first = lines.findIndex((line) => line.includes('"kind":"model_call"'));
  const ended = lines.findIndex((line) => JSON.parse(line).kind === "pool_commit" && JSON.parse(line).payload["node_id"] === "a");
  expect([first > 0, ended > first]).toEqual([true, true]);
  await rig.store.remove("work");
  const cuts: [number, string[], string[], string][] = [];
  for (let end = first + 1; end < ended; end++) {
    const log = join(dir, `cut-${rigs}-${end}.jsonl`);
    writeFileSync(log, `${lines.slice(0, end).join("\n")}\n`);
    ran.length = 0;
    await interrupt(log, "notes");
    const result = await advance({ ...options, log });
    cuts.push([end, cutCalls(lines.slice(0, end)).filter((name) => name === "act"), [...ran], `${result.status} ${result.failure?.message ?? ""}`]);
  }
  // Each ends on its interrupt; the only tool sent again is a resumable call the cut left without a result.
  expect(cuts.map(([end, , , status]) => [end, status])).toEqual(cuts.map(([end]) => [end, "succeeded "]));
  expect(cuts.map(([end, cut, again]) => [end, again])).toEqual(cuts.map(([end, cut]) => [end, cut]));
  expect(cuts.some(([, cut]) => cut.length > 0)).toBe(true);
  expect(models.requests).toHaveLength(sent);
});

test("a start that only replays has no model to call past its log: the call is refused, naming the node, before it goes out", async () => {
  const target = { provider: "openai", model: "gpt-x", protocol: null, block: null, subscription: false };
  const model = new ReplayModel("turns#0/reply", target);
  expect([model.provider, model.model, model.target]).toEqual(["openai", "gpt-x", target]);
  const events: unknown[] = [];
  const sinks = { nodeId: "turns#0/reply", provider: "openai", model: "gpt-x", connection: null, emitEvent: (event: unknown) => void events.push(event), emitStream: null };
  const request = new Request({ messages: [new Message({ role: "user", parts: [new TextPart("hi")] })] });
  const fault = await rejected(callModel(sinks as never, model, request, { purpose: "chat" }));
  expect(fault).toBeInstanceOf(CapabilityFault);
  expect(String((fault as CapabilityFault).original)).toContain("node 'turns#0/reply' only replays");
  expect(events).toEqual([]);
});
