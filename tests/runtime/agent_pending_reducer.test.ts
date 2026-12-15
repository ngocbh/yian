/**
 * The run reducer's rules for an AGENT's pending host calls: registration, results, closers,
 * complete and pendingCalls.
 */

import { describe, expect, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { dirname, join } from "node:path";

import { loadFlow } from "../../src/compose/loader.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { AgentNode } from "../../src/nodes/agent/node.ts";
import { pendingCalls, replayRunLog, runFlow } from "../../src/run.ts";
import { ASK_TIMED_OUT_RESULT, TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { MemoryRunLog, NodeStepRecord, readRunLog, RunResumedRecord, type RunLog } from "../../src/runtime/log.ts";
import {
  callResultStep,
  commitPrepared,
  DeliveryRefused,
  prepareComplete,
  prepareNodeStarted,
  prepareNodeStep,
  prepareNodeWaiting,
  prepareNodeWoken,
  prepareRunResumed,
  type RunState,
} from "../../src/runtime/state.ts";
import { wakeableNodes } from "../../src/runtime/waits.ts";
import { pending } from "../../src/tools/context.ts";
import { callReply, NO_ENV, RUN_ID, serving } from "../helpers/run_state_fixtures.ts";
import { call, paramFlow, started, tool } from "../helpers/waits_fixtures.ts";

const agent = (id: string) => new AgentNode(id, { prompt: "go", tools: ["ask_user", "lookup"] });

/** A recorded chat reply calling `calls` (`[id, name, args]`). */
const reply = (...calls: [string, string, Record<string, unknown>][]) => ({
  kind: "model_call",
  purpose: "chat",
  model: "m",
  request_sha256: "0".repeat(64),
  started_at: "2026-10-20T14:02:11.123Z",
  first_token_at: null,
  output: {
    format: "yian.message.v1",
    role: "assistant",
    parts: calls.map(([id, name, args]) => ({ type: "tool_call", id, name, arguments: args })),
  },
  response_id: null,
  finish: "tool_calls",
  usage: null,
});

/** The yian call id of call `index` of `node`'s reply `n`. */
const agentCall = (node: string, n: number, index: number) => `${RUN_ID}/${node}/${n}/${index}`;

/** The `pending` step of call `index` of `node`'s reply `n`, whose provider id is `toolCallId`. */
const pendingOf = (node: string, n: number, index: number, toolCallId: string, tool = "ask_user") => ({
  kind: "pending",
  call_id: agentCall(node, n, index),
  tool,
  tool_call_id: toolCallId,
  reply: BigInt(n),
  index: BigInt(index),
});

/** An agent's `calls_started` step naming `calls` of its reply `n`. */
const startedOf = (n: number, ...calls: number[]) => ({ kind: "calls_started", reply: BigInt(n), calls: calls.map(BigInt) });

/** An agent's `tool_result` step for provider call `toolCallId`. */
const result = (toolCallId: string, output = "yes", extra: Record<string, unknown> = {}) => ({
  kind: "tool_result",
  call_id: toolCallId,
  started_at: null,
  output,
  is_error: false,
  ...extra,
});

function start(log: RunLog, state: RunState, node: string): void {
  commitPrepared(log, state, prepareNodeStarted(state, node));
}

/** Commit `body` as `node`'s next step; return its seq. */
function step(log: RunLog, state: RunState, node: string, body: Record<string, unknown>): number {
  const prepared = prepareNodeStep(state, node, body);
  commitPrepared(log, state, prepared);
  return prepared.expectedSequence;
}

describe("an agent's pending step", () => {
  test("registers an open call keyed by its provider id; several per reply", () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }], ["c2", "lookup", { x: 1 }]));
    step(log, state, "a", startedOf(1, 0, 1));
    const seq = step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    step(log, state, "a", pendingOf("a", 1, 1, "c2", "lookup"));
    const registered = state.waits.calls.get(agentCall("a", 1, 0))!;
    expect([registered.nodeId, registered.tool, registered.resultKey, registered.state, registered.pendingSeq]).toEqual([
      "a",
      "ask_user",
      "c1",
      "open",
      seq,
    ]);
    commitPrepared(log, state, prepareNodeWaiting(state, "a", { callIds: [agentCall("a", 1, 0), agentCall("a", 1, 1)] }));
    expect(state.waits.waiting.get("a")!.callIds).toEqual([agentCall("a", 1, 0), agentCall("a", 1, 1)]);
  });

  test("an ask_user's pending step may hold its deadline", () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q", timeout: "1m" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", { ...pendingOf("a", 1, 0, "c1"), deadline: "2026-10-21T00:00:00.000Z" });
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.deadline).toBe("2026-10-21T00:00:00.000Z");
  });

  // An agent is told apart by its kind, not by calling no host tool: a TOOL node calling a
  // memory's tool calls none either.
  test("an agent whose grants are all memories is checked as an agent", () => {
    const memoryOnly = new AgentNode("m", { prompt: "go", tools: ["lessons"], memoryInputs: ["lessons"] });
    const { log, state } = started(paramFlow([], memoryOnly));
    start(log, state, "m");
    expect(() => prepareNodeStep(state, "m", { ...pendingOf("m", 1, 0, "c1"), tool: "take" })).toThrow(
      "an agent's pending tool must name a host tool",
    );
  });

  test("agent pending refusals", () => {
    const { log, state } = started(paramFlow([], agent("a"), agent("b")));
    start(log, state, "a");
    start(log, state, "b");
    const refuse = (node: string, body: Record<string, unknown>) =>
      expect(() => prepareNodeStep(state, node, body)).toThrow(RangeError);
    refuse("a", pendingOf("a", 1, 0, "c1")); // no reply yet
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), call_id: agentCall("a", 1, 1) }); // id doesn't match index
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), call_id: agentCall("b", 1, 0) });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), tool_call_id: "" });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), index: -1n });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), reply: 2n });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), arguments: {} });
    // Only ask_user times out, and its deadline is a record time.
    refuse("a", { ...pendingOf("a", 1, 0, "c1", "lookup"), deadline: "2026-10-21T00:00:00.000Z" });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), deadline: "tomorrow" });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), tool: "take" });
    refuse("a", { ...pendingOf("a", 1, 0, "c1"), tool: "" });
    step(log, state, "a", result("c0", "x")); // a step after the reply: still the latest reply
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    refuse("a", pendingOf("a", 1, 0, "c1")); // registered once
    step(log, state, "a", result("c1"));
    step(log, state, "a", reply(["c9", "lookup", {}]));
    refuse("a", pendingOf("a", 1, 0, "c1")); // an earlier reply
  });
  test("the latest reply survives a resume, and a later reply takes its place", () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    commitPrepared(log, state, prepareRunResumed(state, { numWorkers: 0 }));
    start(log, state, "a");
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    step(log, state, "a", result("c1"));
    step(log, state, "a", reply(["c2", "ask_user", { question: "q" }]));
    expect(() => prepareNodeStep(state, "a", pendingOf("a", 1, 0, "c2"))).toThrow(
      "an agent's pending reply must be node 'a''s latest model_call step 5, got 1",
    );
    step(log, state, "a", startedOf(5, 0));
    step(log, state, "a", pendingOf("a", 5, 0, "c2"));
    expect(state.waits.calls.get(agentCall("a", 5, 0))!.state).toBe("open");
  });
});

describe("an agent's tool_result", () => {
  test("answers its node's call of the latest reply; repeated provider ids don't collide", () => {
    const { log, state } = started(paramFlow([], agent("a"), agent("b")));
    start(log, state, "a");
    start(log, state, "b");
    step(log, state, "a", reply(["c0", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", pendingOf("a", 1, 0, "c0"));
    // Another agent's provider numbered its call c0 too: its own result, no collision.
    step(log, state, "b", reply(["c0", "lookup", {}]));
    step(log, state, "b", result("c0", "b's"));
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.state).toBe("open");
    step(log, state, "a", result("c0"));
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.state).toBe("answered");
    // The next reply reuses c0 for an inline call: the node's own detail, not a second answer.
    step(log, state, "a", reply(["c0", "lookup", {}]));
    step(log, state, "a", result("c0", "inline"));
    expect(callResultStep(state, agentCall("a", 1, 0))!["output"]).toBe("yes");
  });

  test("after a resume closes an agent's call, the agent writes its one closer", () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    const resumed = prepareRunResumed(state, { numWorkers: 0 });
    expect(resumed.record).toEqual(new RunResumedRecord(["a"], 0, [agentCall("a", 1, 0)]));
    commitPrepared(log, state, resumed);
    start(log, state, "a");
    const closer = result("c1", TOOL_OUTCOME_UNKNOWN, { is_error: true, closed: "crashed" });
    expect(() => prepareNodeStep(state, "a", { ...closer, closed: "timed_out" })).toThrow(/closed \(crashed\)/);
    expect(() => prepareNodeStep(state, "a", result("c1"))).toThrow(/closed \(crashed\)/);
    const seq = step(log, state, "a", closer);
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.resultSeq).toBe(seq);
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.state).toBe("closed");
    expect(() => prepareNodeStep(state, "a", closer)).toThrow(/closer/);
  });

  test("a closed result for an open call is refused", () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    expect(() => prepareNodeStep(state, "a", result("c1", "x", { closed: "crashed" }))).toThrow(/open/);
  });
});

describe("complete on an agent's call", () => {
  const waitingAgent = () => {
    const { log, state, path } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    return { log, state, path, id: agentCall("a", 1, 0) };
  };

  test("a call's view names the key its answer is stored under", () => {
    const { log, state } = started(paramFlow([], agent("a"), tool("t", "ask")));
    start(log, state, "a");
    start(log, state, "t");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q" }]));
    step(log, state, "a", startedOf(1, 0));
    step(log, state, "a", pendingOf("a", 1, 0, "c1"));
    step(log, state, "t", { kind: "pending", call_id: call("t"), tool: "ask", arguments: {} });
    // complete builds the agent call's view; its key is the provider id.
    expect((prepareComplete(state, agentCall("a", 1, 0), { output: "yes" })!.record as NodeStepRecord).step["call_id"]).toBe("c1");
    expect(state.waits.calls.get(agentCall("a", 1, 0))!.resultKey).toBe("c1");
    expect(state.waits.calls.get(call("t"))!.resultKey).toBe(call("t"));
  });

  test("an output becomes the text the model reads", () => {
    const { state, id } = waitingAgent();
    expect(prepareComplete(state, id, { output: { n: 1 } })!.record).toEqual(
      new NodeStepRecord("a", 4, { kind: "tool_result", call_id: "c1", started_at: null, output: '{"n":1}', is_error: false }),
    );
  });

  test("an error is a reported error result", () => {
    const { state, id } = waitingAgent();
    expect((prepareComplete(state, id, { error: "no" })!.record as NodeStepRecord).step).toEqual({
      kind: "tool_result",
      call_id: "c1",
      started_at: null,
      output: "no",
      is_error: true,
    });
  });

  test("an output that isn't a yian value is refused; the call stays open", () => {
    const { state, id } = waitingAgent();
    expect(() => prepareComplete(state, id, { output: () => 1 })).toThrow(DeliveryRefused);
    expect(state.waits.calls.get(id)!.state).toBe("open");
  });

  test("a repeat of the same answer is a no-op; another answer is refused", () => {
    const { log, state, id } = waitingAgent();
    commitPrepared(log, state, prepareComplete(state, id, { output: "yes" })!);
    expect(prepareComplete(state, id, { output: "yes" })).toBeNull();
    expect(() => prepareComplete(state, id, { output: "no" })).toThrow(/already answered/);
  });
});

test("pendingCalls reads an agent call's arguments from its reply", () => {
  const { log, state, path } = started(paramFlow([], agent("a")));
  start(log, state, "a");
  step(log, state, "a", reply(["c1", "ask_user", { question: "Ship?" }], ["c2", "lookup", { x: 1n }]));
  step(log, state, "a", startedOf(1, 0, 1));
  const seq = step(log, state, "a", pendingOf("a", 1, 1, "c2", "lookup"));
  log.close();
  expect(pendingCalls(path)).toEqual([
    { callId: agentCall("a", 1, 1), node: "a", tool: "lookup", arguments: { x: 1n }, pendingSeq: seq, deadline: null, ask: null, held: false, source: null, target: null },
  ]);
});

describe("a timeout wake leaves the agent's other calls open", () => {
  /** Agent `a` waiting on `ask_user` (with a deadline, provider id c1) and `lookup` (c2). */
  const waitingOnTwo = () => {
    const { log, state } = started(paramFlow([], agent("a")));
    start(log, state, "a");
    step(log, state, "a", reply(["c1", "ask_user", { question: "q", timeout: "1m" }], ["c2", "lookup", {}]));
    step(log, state, "a", startedOf(1, 0, 1));
    step(log, state, "a", { ...pendingOf("a", 1, 0, "c1"), deadline: "2026-10-21T00:00:00.000Z" });
    step(log, state, "a", pendingOf("a", 1, 1, "c2", "lookup"));
    commitPrepared(log, state, prepareNodeWaiting(state, "a", { callIds: [agentCall("a", 1, 0), agentCall("a", 1, 1)] }));
    return { log, state, ask: agentCall("a", 1, 0), lookup: agentCall("a", 1, 1) };
  };
  const closer = (toolCallId: string) => result(toolCallId, ASK_TIMED_OUT_RESULT, { is_error: true, closed: "timed_out" });

  test("the wake times out only the ask; a wake by answers still needs every call settled", () => {
    const { log, state, ask } = waitingOnTwo();
    expect(() => prepareNodeWoken(state, "a")).toThrow(/still waits on open call/);
    commitPrepared(log, state, prepareNodeWoken(state, "a", [ask]));
    expect(state.waits.calls.get(ask)!.closedReason).toBe("timed_out");
  });

  test("the re-wait names the still-open call registered before the wake", () => {
    const { log, state, ask, lookup } = waitingOnTwo();
    commitPrepared(log, state, prepareNodeWoken(state, "a", [ask]));
    step(log, state, "a", closer("c1"));
    // The timed-out ask is closed: it can't be waited on again.
    expect(() => prepareNodeWaiting(state, "a", { callIds: [ask, lookup] })).toThrow(/was closed \(timed_out\)/);
    commitPrepared(log, state, prepareNodeWaiting(state, "a", { callIds: [lookup] }));
    expect(state.waits.waiting.get("a")!.callIds).toEqual([lookup]);
  });

  test("a call answered after the wake may be named; the node is wakeable at once", () => {
    const { log, state, ask, lookup } = waitingOnTwo();
    commitPrepared(log, state, prepareNodeWoken(state, "a", [ask]));
    step(log, state, "a", closer("c1"));
    commitPrepared(log, state, prepareComplete(state, lookup, { output: "found" })!);
    commitPrepared(log, state, prepareNodeWaiting(state, "a", { callIds: [lookup] }));
    expect(wakeableNodes(state.waits)).toEqual(["a"]);
  });

  test("a call answered before the wake can't be named again after it", () => {
    const { log, state, ask, lookup } = waitingOnTwo();
    commitPrepared(log, state, prepareComplete(state, lookup, { output: "found" })!);
    commitPrepared(log, state, prepareNodeWoken(state, "a", [ask]));
    step(log, state, "a", closer("c1"));
    expect(() => prepareNodeWaiting(state, "a", { callIds: [lookup] })).toThrow(SETTLED_BEFORE);
  });

  test("a call answered after the wake but before a resume's start can't be named after it", () => {
    const { log, state, ask, lookup } = waitingOnTwo();
    commitPrepared(log, state, prepareNodeWoken(state, "a", [ask]));
    step(log, state, "a", closer("c1"));
    commitPrepared(log, state, prepareComplete(state, lookup, { output: "found" })!);
    commitPrepared(log, state, prepareRunResumed(state, { numWorkers: 0 }));
    start(log, state, "a");
    expect(() => prepareNodeWaiting(state, "a", { callIds: [lookup] })).toThrow(SETTLED_BEFORE);
  });
});

/** The refusal of a wait naming a call registered before the last wake and settled before the evaluation began. */
const SETTLED_BEFORE = /registered before the node's latest start or wake and settled before it/;

/** Agent `a` granted `ask_user` and the defs `shout`, which answers, and `fail`, which fails. */
const FLOW_CALLS = `
id: flow_calls
name: flow_calls
llm_config: {provider: openai, model: test-model}
defs:
  shout:
    description: Shout the text back.
    input: {text: !str}
    kind: code
    code: return inputs.text.toUpperCase()
    output: !str
  fail:
    description: Fail.
    input: {text: !str}
    kind: code
    code: throw new Error("no " + inputs.text)
    output: !str
nodes:
  a:
    kind: agent
    prompt: go
    tools: [ask_user, shout, fail]
output: \${a.output}
`;

describe("a flow call beside an ask_user the wake timed out", () => {
  /**
   * The state of a run whose agent `a` called the def `name` (call 0) beside an `ask_user` with a
   * deadline (call 1) and waits on both; the flow's scope ended while it waited, then a wake timed
   * the ask out.
   */
  async function wokenAfterScope(name: string) {
    const flow = await loadFlow(FLOW_CALLS);
    const path = join(mkdtempSync(join(dirname(process.env.HOME!), "flow-calls-")), "log.jsonl");
    const model = new ScriptedModel(
      [callReply([name, { text: "f" }, "cF"], ["ask_user", { question: "q", timeout: "2d" }, "cQ"])],
      { provider: "openai", model: "test-model" },
    );
    // On the real clock, so the scope ends long before the ask's deadline; the reducer reads no clock.
    const result = await runFlow(flow, {}, { env: NO_ENV, log: path, runId: "r", models: serving(model), tools: { ask: () => pending() } });
    expect(result.status, result.failure?.message).toBe("waiting");
    const log = MemoryRunLog.fromRecords(readRunLog(path));
    const state = replayRunLog(flow, log);
    commitPrepared(log, state, prepareNodeWoken(state, "a", ["r/a/2/1"]));
    return { state, flowCall: "r/a/2/0" };
  }

  test("one its scope answered before the wake can't be waited on after it", async () => {
    const { state, flowCall } = await wokenAfterScope("shout");
    expect(state.waits.calls.get(flowCall)!.state).toBe("answered");
    expect(() => prepareNodeWaiting(state, "a", { callIds: [flowCall] })).toThrow(SETTLED_BEFORE);
  });

  test("one that failed before the evaluation began can't be waited on", async () => {
    const { state, flowCall } = await wokenAfterScope("fail");
    expect(state.waits.calls.get(flowCall)!.closedReason).toBe("failed");
    expect(() => prepareNodeWaiting(state, "a", { callIds: [flowCall] })).toThrow(`NodeWaiting call '${flowCall}' was closed (failed)`);
  });
});
