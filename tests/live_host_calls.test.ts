/**
 * Host calls and aborts that a live follower makes inside its callback, while a record is being
 * appended: a call lands as one made in the next microtask does, and nothing starts after an abort.
 */
import { afterAll, afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleepMs } from "node:timers/promises";

import { loadFlow } from "../src/compose/loader.ts";
import { type RunEvent, ToolCallStarted } from "../src/events.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import {
  advance,
  backgroundCalls,
  cancel,
  cancelBackground,
  close,
  complete,
  disposeBackground,
  inspectRun,
  interrupt,
  pendingCalls,
  release,
  replayRunLog,
  type RunFlowOptions,
  type RunResult,
  runFlow,
  send,
  withdraw,
} from "../src/run.ts";
import { LiveChannel, type LiveFrame } from "../src/runtime/live.ts";
import {
  decodeRecord,
  JsonlRunLog,
  NodeStepRecord,
  NodeSucceededRecord,
  readRunLog,
  type RecordEnvelope,
} from "../src/runtime/log.ts";
import { pending, type ToolContext } from "../src/tools/context.ts";
import { TransientToolError } from "../src/tools/errors.ts";
import { tool } from "../src/tools/function_tools.ts";
import { chatLoop, slowTool } from "./helpers/background_flows.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { callReply, rejected, serving, textReply, userText } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-live-host-calls-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
afterEach(() => disposeBackground());

const env = hostEnv(dir);
/** For a test that runs a flow once for each of its records. */
const EACH_RECORD = 60_000;
const CONFIG = { provider: "openai", model: "test-model" };
const parameters = { type: "object", properties: {} };
let logs = 0;
const freshLog = () => join(dir, `run-${++logs}.jsonl`);

/** An agent that runs `lookup`, then waits on `hold`, then on `pay`, which the host holds. */
const FLOW = `
id: live_host_calls
name: live_host_calls
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(str)
nodes:
  reply:
    kind: agent
    prompt: go
    tools: [hold, lookup, pay]
    steer_inbox: \${input.m}
    output: !Optional(str)
output: \${reply.output}
`;

/** What a record is: its kind, or its step's. */
const kindOf = ({ kind, record }: RecordEnvelope) => (record instanceof NodeStepRecord ? String(record.step["kind"]) : kind);

/** How a follower acts on a record: in its callback, or in the next microtask. */
type When = "in the callback" | "in a microtask";
const WHENS: readonly When[] = ["in the callback", "in a microtask"];
const doing = (when: When, act: () => void) => (when === "in the callback" ? act() : queueMicrotask(act));

/** Call `fn` with each record `live` sends, decoded. */
function onRecord(live: LiveChannel, fn: (envelope: RecordEnvelope) => void): void {
  live.subscribe((frame: LiveFrame) => {
    if (frame.type === "record") fn(decodeRecord(frame.line));
  });
}

/** A host call on the log, with the ids of its pending calls so far. */
type HostCall = (log: string, calls: readonly string[]) => Promise<unknown>;
const stopReply: HostCall = (log) => interrupt(log, "m", { env });

/** The other host calls, each with where it is made: the first or the last record of a kind. */
const CALLS: readonly [name: string, which: "first" | "last", kind: string, call: HostCall][] = [
  ['interrupt until "now"', "last", "node_started", (log) => interrupt(log, "m", { env, until: "now" })],
  ["send", "first", "tool_result", (log) => send(log, "m", "look here", { env })],
  ["close", "first", "tool_result", (log) => close(log, "m", { env })],
  ["cancel", "first", "tool_result", (log) => cancel(log, { env })],
  ["complete", "first", "pending", (log, calls) => complete(log, calls[0]!, { output: "yes" }, { env })],
  ["release", "last", "pending", (log, calls) => release(log, calls[1]!, { env })],
  // The run's loop has ended by the time these land.
  ["complete", "first", "run_waiting", (log, calls) => complete(log, calls[0]!, { output: "yes" }, { env })],
  ["cancel", "last", "run_waiting", (log) => cancel(log, { env })],
];

/**
 * Run FLOW to its end, or to its wait on `pay`, answering `hold`, and `act` as the follower gets
 * record `at`. Returns what came of `act`, of the run and of its tools, and the log's records.
 */
async function acted(act: (log: string, calls: readonly string[]) => unknown, at: number, when: When, numWorkers: number) {
  const log = freshLog();
  const ran: string[] = [];
  const slow = (name: string) =>
    tool({
      name,
      description: name,
      parameters,
      execute: async (_args: unknown, ctx: ToolContext) => {
        for (let i = 0; i < 3 && !ctx.interrupted.aborted; i++) await sleepMs(1);
        ran.push(`${name} ${ctx.interrupted.aborted ? "was told" : "ran on"}`);
        return "found";
      },
    });
  const hold = tool({ name: "hold", description: "Hold.", parameters, execute: () => pending() });
  const tools = { lookup: slow("lookup"), pay: slow("pay"), hold };
  const replies = [callReply(["lookup", {}, "c0"]), callReply(["hold", {}, "c1"]), callReply(["pay", {}, "c2"])];
  const model = new ScriptedModel([...replies, ...Array.from({ length: 4 }, () => textReply("done"))], CONFIG);
  const live = new LiveChannel();
  const calls: string[] = [];
  onRecord(live, (envelope) => {
    if (kindOf(envelope) === "pending") calls.push(String((envelope.record as NodeStepRecord).step["call_id"]));
    if (envelope.seq === at) doing(when, () => act(log, calls));
  });
  const options: RunFlowOptions & { log: string } = {
    env, log, tools, live, numWorkers, models: serving(model), runId: "r",
    beforeToolCall: (call) => (call.tool === "pay" ? pending() : undefined),
  };
  let end: string;
  try {
    let result = await runFlow(await loadFlow(FLOW), {}, options);
    if (result.status === "waiting" && pendingCalls(log).some(({ callId }) => callId === calls[0])) {
      await complete(log, calls[0]!, { output: "yes" }, { env });
    }
    if (result.status === "waiting") result = await advance(options);
    end = result.status;
  } catch (error) {
    end = `threw ${(error as Error).message}`;
  }
  await sleepMs(0);
  const { status } = inspectRun(log);
  const held = JsonlRunLog.resume(log);
  replayRunLog(await loadFlow(FLOW), held);
  held.close();
  return { end, ran, status, kinds: readRunLog(log).map(kindOf) };
}

/** What `call` gives, its value or its error, once it settles. */
function outcomeOf(call: Promise<unknown>) {
  const outcome: { value?: unknown; error?: string } = {};
  call.then(
    (value) => void (outcome.value = value),
    (error: Error) => void (outcome.error = `${error.name}: ${error.message}`),
  );
  return outcome;
}

/** Make `call` at record `at`, in the callback and in a microtask; check that both give the same, and no error. */
async function expectAlike(call: HostCall, at: number, numWorkers: number) {
  const made: unknown[] = [];
  for (const when of WHENS) {
    const outcomes: ReturnType<typeof outcomeOf>[] = [];
    const run = await acted((log, calls) => outcomes.push(outcomeOf(call(log, calls))), at, when, numWorkers);
    expect(outcomes.flatMap(Object.keys)).not.toContain("error");
    made.push({ at, outcomes, ...run });
  }
  expect(made[0]).toEqual(made[1]);
  return made[0] as { outcomes: { value: unknown }[] };
}

/** The kinds of the records of a run whose follower does nothing. */
const plainKinds = async (numWorkers: number) => (await acted(() => {}, -1, "in the callback", numWorkers)).kinds;

test.each(CALLS)("%s from a follower, at the %s %s, lands as in a microtask", async (_, which, kind, call) => {
  const kinds = await plainKinds(2);
  const { outcomes } = await expectAlike(call, which === "first" ? kinds.indexOf(kind) : kinds.lastIndexOf(kind), 2);
  expect(outcomes).toHaveLength(1);
});

describe.each([0, 2])("with %i workers", (numWorkers) => {
  test("an interrupt from a follower lands, at each record, as in a microtask", async () => {
    const kinds = await plainKinds(numWorkers);
    expect(kinds.filter((kind) => kind === "pending")).toHaveLength(2);
    // From the first node on: a call made before its run has an engine waits for one.
    for (let at = kinds.indexOf("node_started"); at < kinds.length; at++) await expectAlike(stopReply, at, numWorkers);
  }, EACH_RECORD);
});

/** A TOOL node, three side by side after it, of which one asks and one's tool fails at first, then a wait and a last one. */
const TOOL_NODES = `
id: tool_nodes
name: tool_nodes
input: {m: !Inbox(str)}
nodes:
  first: {kind: call, call: order, input: {}}
  asked: {kind: call, call: ask, depends_on: [first], input: {prompt: "ok?"}}
  left: {kind: call, call: order, depends_on: [first], input: {}}
  right: {kind: call, call: flaky, depends_on: [first], retries: 1, input: {}}
  told: {kind: call, call: take, depends_on: [asked, left, right], input: {from: "\${input.m}"}}
  last: {kind: call, call: order, depends_on: [told], input: {}}
output: \${last.output}
`;

/** An agent whose first reply calls four tools at once: the host refuses one, holds one and lets two run. */
const GATED_CALLS = `
id: gated_calls
name: gated_calls
llm_config: {provider: openai, model: test-model}
nodes:
  reply: {kind: agent, prompt: go, tools: [order, refused, held]}
output: \${reply.output}
`;

/**
 * TOOL nodes side by side, then an agent that calls the same two tools in one reply: `CALL` makes a host call on
 * `m` as it starts. The agent reads what is sent, or finds that an interrupt of the node's stands.
 */
const HOST_CALLS = `
id: host_calls
name: host_calls
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(str)
nodes:
  first: {kind: call, call: CALL, input: {}}
  second: {kind: call, call: order, input: {}}
  reply: {kind: agent, prompt: go, depends_on: [first, second], tools: [CALL, order], steer_inbox: "\${input.m}", output: !Optional(str)}
output: \${reply.output}
`;

/**
 * Run `source` to its end, answering its waits, with an abort from its follower at record `at`; `goOn`
 * then runs the rest of it. `starts` are the nodes whose tools started, in order.
 */
async function abortedAt(at: number, source: string, numWorkers: number) {
  const log = freshLog();
  const host = new AbortController();
  const starts: string[] = [];
  const named = (name: string, fails = false) =>
    tool({
      name,
      description: name,
      parameters,
      isConcurrencySafe: () => true,
      execute: async (_args: unknown, ctx: ToolContext) => {
        starts.push(ctx.node);
        await sleepMs(1);
        if (fails && ctx.attempt === 1) throw new TransientToolError("busy", { retryAfter: 0 });
        return "done";
      },
    });
  const ask = () => {
    starts.push("asked");
    return "yes";
  };
  const calling = (name: string, call: HostCall) =>
    tool({
      name,
      description: name,
      parameters,
      isConcurrencySafe: () => true,
      execute: async (_args: unknown, ctx: ToolContext) => {
        starts.push(ctx.node);
        await call(log, []);
        return "done";
      },
    });
  const tools = {
    ask, order: named("order"), flaky: named("flaky", true), refused: named("refused"), held: named("held"),
    tell: calling("tell", (path) => send(path, "m", "look here", { env })), halt: calling("halt", stopReply),
  };
  const gated = callReply(["order", {}, "c0"], ["refused", {}, "c1"], ["held", {}, "c2"], ["order", {}, "c3"]);
  const call = /tell|halt/.exec(source)?.[0];
  const first = call === undefined ? gated : callReply([call, {}, "c0"], ["order", {}, "c1"]);
  const model = new ScriptedModel([first, ...Array.from({ length: 4 }, () => textReply("done"))], CONFIG);
  const live = new LiveChannel();
  /** How many tools and model calls had started at the abort. */
  let started: { tools: number; models: number } | null = null;
  const count = () => ({ tools: starts.length, models: model.requests.length });
  onRecord(live, ({ seq }) => {
    if (seq !== at) return;
    started = count();
    host.abort(new Error("host stop"));
  });
  const options: RunFlowOptions & { log: string } = {
    env, log, tools, numWorkers, models: serving(model), runId: "r",
    // Only there, as a gate changes when a call starts.
    ...(source === GATED_CALLS && {
      beforeToolCall: (call) => (call.tool === "held" ? pending() : call.tool === "refused" ? { refuse: "no" } : undefined),
    }),
  };
  const toEnd = async (result: RunResult, more: { live?: LiveChannel; signal?: AbortSignal }): Promise<string> => {
    if (result.status !== "waiting" || more.signal?.aborted) return result.status;
    const [held] = pendingCalls(log);
    await (held === undefined ? send(log, "m", "go", { env }) : release(log, held.callId, { env }));
    return toEnd(await advance({ ...options, ...more }), more);
  };
  const followed = { live, signal: host.signal };
  const end = await runFlow(await loadFlow(source), {}, { ...options, ...followed })
    .then((result) => toEnd(result, followed))
    .catch((error: Error) => `threw ${error.message}`);
  await sleepMs(3);
  const held = JsonlRunLog.resume(log);
  replayRunLog(await loadFlow(source), held);
  held.close();
  const goOn = async () => toEnd(await advance(options), {});
  return { log, end, starts, started, now: count(), status: inspectRun(log).status, kinds: readRunLog(log).map(kindOf), goOn };
}

test.each([
  ["TOOL nodes", 0, TOOL_NODES, ["asked", "first", "last", "left"]],
  ["TOOL nodes", 2, TOOL_NODES, ["asked", "first", "last", "left"]],
  ["TOOL nodes", 3, TOOL_NODES, ["asked", "first", "last", "left"]],
  ["an agent's calls", 0, GATED_CALLS, []],
  ["an agent's calls", 2, GATED_CALLS, []],
  ["tools that send", 2, HOST_CALLS.replaceAll("CALL", "tell"), ["first", "second"]],
  ["tools that interrupt", 2, HOST_CALLS.replaceAll("CALL", "halt"), ["first", "second"]],
])("nothing starts after an abort from a follower, at each record of a run of %s with %i workers", async (_, numWorkers, source, once) => {
  const { kinds, ...plain } = await abortedAt(-1, source, numWorkers);
  expect(plain.end).toBe("succeeded");
  for (const [at, kind] of kinds.entries()) {
    const run = await abortedAt(at, source, numWorkers);
    // The host's own calls between two segments have no follower.
    if (run.started === null) continue;
    expect([at, kind, run.now]).toEqual([at, kind, run.started]);
    // Nothing is recorded of a stop before the first node starts; a wait, and END's two records, end the run.
    const ends = kind === "run_waiting" ? "waiting" : at >= kinds.length - 2 ? "succeeded" : "stopped";
    expect([at, kind, run.status]).toEqual([at, kind, at < kinds.indexOf("node_started") ? "crashed" : ends]);
    if (run.status === "succeeded") continue;
    // Then the run goes on: a node with no success on the log runs its tool once, and another never again.
    const done = readRunLog(run.log).flatMap(({ record }) => (record instanceof NodeSucceededRecord ? [record.nodeId] : []));
    run.starts.length = 0;
    expect(await run.goOn()).toBe("succeeded");
    const again = run.starts.filter((node) => once.includes(node)).sort();
    expect([at, kind, again]).toEqual([at, kind, once.filter((node) => !done.includes(node))]);
  }
}, EACH_RECORD);

test("an abort from a follower at an agent's read of its steer inbox starts no tool beside it, whenever that would start", async () => {
  // `order` is checked `turns` microtasks after `tell` has ended. At one of them it starts right after the read.
  const placed: [before: number, after: number][] = [];
  let late = 0;
  for (let turns = 0; late < 5 && turns < 40; turns++) {
    const log = freshLog();
    const host = new AbortController();
    const told = Promise.withResolvers<void>();
    let orders = 0;
    let before = -1;
    const checkedLate = {
      "~standard": {
        version: 1,
        vendor: "test",
        jsonSchema: { input: () => parameters, output: () => ({}) },
        validate: async (value: unknown) => {
          await told.promise;
          for (let turn = 0; turn < turns; turn++) await null;
          return { value };
        },
      },
    } as const;
    const tell = async () => {
      await send(log, "m", "look here", { env });
      told.resolve();
      return "done";
    };
    const tools = {
      tell: tool({ name: "tell", description: "Tell.", parameters, execute: tell }),
      order: tool({ name: "order", description: "Order.", parameters: checkedLate, execute: () => `order ${++orders}` }),
    };
    const live = new LiveChannel();
    onRecord(live, (envelope) => {
      if (kindOf(envelope) !== "steer") return;
      before = orders;
      host.abort(new Error("host stop"));
    });
    const flow = await loadFlow(HOST_CALLS.replace("[first, second], tools: [CALL, order]", "[first]").replace("CALL", "tell"));
    const model = new ScriptedModel([textReply("done")], CONFIG);
    const options = { env, log, tools, live, models: serving(model), numWorkers: 2, signal: host.signal, runId: "r" };
    expect(await rejected(runFlow(flow, {}, options))).toMatchObject({ message: "host stop" });
    placed.push([before, orders]);
    if (before === 0) late++;
  }
  // The first starts before the read, and the last five would start well after it.
  expect([placed[0], late]).toEqual([[1, 1], 5]);
  expect(placed.filter(([before, after]) => after !== before)).toEqual([]);
});

test("an abort from `onEvent` as a tool call starts doesn't run that tool", async () => {
  const host = new AbortController();
  const onEvent = (event: RunEvent) => {
    if (event instanceof ToolCallStarted) host.abort(new Error("host stop"));
  };
  let looked = false;
  const { run } = await lookedUp(new LiveChannel(), () => void (looked = true), { onEvent, signal: host.signal });
  expect(await rejected(run)).toMatchObject({ message: "host stop" });
  expect(looked).toBe(false);
});

test("an abort from the callback of a background call's re-attach doesn't start it again, and ends it", async () => {
  const build = slowTool({ wait: 0 }, {}, { resumable: true });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const log = freshLog();
  const options = { env, log, tools: { build: build.tool }, models: serving(model) };
  await runFlow(await loadFlow(chatLoop({ times: 2 })), {}, { ...options, runId: "r" });
  await send(log, "m", userText("go"), { env });
  expect((await advance(options)).status).toBe("waiting");
  await disposeBackground(log);
  const live = new LiveChannel();
  const host = new AbortController();
  onRecord(live, ({ kind }) => {
    if (kind === "background_attached") host.abort(new Error("host stop"));
  });
  expect(await rejected(advance({ ...options, live, signal: host.signal }))).toMatchObject({ message: "host stop" });
  expect(build.calls).toHaveLength(1);
  // The last one is the note that it was cancelled.
  expect(readRunLog(log).map(kindOf).slice(-3)).toEqual(["background_attached", "background_cancelled", "pool_commit"]);
  expect(backgroundCalls(log)).toEqual([]);
});

/** Run FLOW with only the tool `lookup`, whose call runs `during`, following it with `live`; returns the log. */
async function lookedUp(live: LiveChannel, during: (log: string) => unknown, options: Partial<RunFlowOptions> = {}) {
  const log = freshLog();
  const execute = async () => {
    await during(log);
    return "found";
  };
  const lookup = tool({ name: "lookup", description: "Look up.", parameters, execute });
  const model = new ScriptedModel([callReply(["lookup", {}, "c0"]), textReply("done"), textReply("done")], CONFIG);
  const flow = await loadFlow(FLOW.replace("[hold, lookup, pay]", "[lookup]"));
  const run = runFlow(flow, {}, { env, log, tools: { lookup }, live, models: serving(model), runId: "r", ...options });
  return { log, run, model };
}

test("an abort from the callback of a steer step starts no model call", async () => {
  const live = new LiveChannel();
  const host = new AbortController();
  onRecord(live, (envelope) => {
    if (kindOf(envelope) === "steer") host.abort(new Error("host stop"));
  });
  const { run, model } = await lookedUp(live, (log) => send(log, "m", "look here", { env }), { signal: host.signal });
  expect(await rejected(run)).toMatchObject({ message: "host stop" });
  expect(model.requests).toHaveLength(1);
});

test("a withdraw takes back the message whose record the follower just got", async () => {
  const live = new LiveChannel();
  let taken: ReturnType<typeof outcomeOf> | null = null;
  let sent: number | null = null;
  const { log, run } = await lookedUp(live, async (log) => {
    live.subscribe((frame) => {
      if (frame.type === "record" && taken === null) taken = outcomeOf(withdraw(log, "m", { env }));
    });
    sent = await send(log, "m", "never mind", { env });
    await sleepMs(1);
  });
  expect((await run).output).toBe("done");
  expect(taken!).toEqual({ value: [{ seq: sent, value: "never mind", by: null }] });
  expect(readRunLog(log).map(kindOf).filter((kind) => kind === "inbox_withdrawn")).toHaveLength(1);
});

test("cancelBackground cancels the call whose record the follower just got", async () => {
  const build = slowTool({ wait: 0 });
  const live = new LiveChannel();
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const cancelled: ReturnType<typeof outcomeOf>[] = [];
  const log = freshLog();
  live.subscribe((frame) => {
    if (frame.type === "record" && build.calls.length > 0 && cancelled.length === 0) cancelled.push(outcomeOf(cancelBackground(log, "m", { env })));
  });
  const options = { env, log, tools: { build: build.tool }, live, models: serving(model), runId: "r" };
  await runFlow(await loadFlow(chatLoop({ times: 2 })), {}, options);
  await send(log, "m", userText("go"), { env });
  expect((await advance(options)).status).toBe("waiting");
  expect(cancelled).toEqual([{ value: { seq: expect.any(Number), handles: [expect.any(String)] } }]);
  expect(build.calls[0]!.ctx.signal.aborted).toBe(true);
});

test("calls made in one callback land in the order made, and a second follower gets every record in order", async () => {
  const live = new LiveChannel();
  const made: ReturnType<typeof outcomeOf>[] = [];
  const second: number[] = [];
  const { log, run } = await lookedUp(live, async (log) => {
    live.subscribe((frame) => {
      if (frame.type !== "record" || made.length > 0) return;
      const calls = [send(log, "m", "a", { env }), interrupt(log, "m", { env }), interrupt(log, "m", { env }), send(log, "m", "b", { env })];
      made.push(...calls.map(outcomeOf));
    });
    onRecord(live, ({ seq }) => second.push(seq));
    await send(log, "m", "first", { env });
    await sleepMs(1);
  });
  await run;
  const first = second[0]!;
  expect(made).toMatchObject([{ value: first + 1 }, { value: { seq: first + 2 } }, { value: { seq: null } }, { value: first + 3 }]);
  expect(second).toEqual(readRunLog(log).map(({ seq }) => seq).slice(first));
});

test("a call or an abort from `onEvent`, after the append, still lands at once", async () => {
  const host = new AbortController();
  const lands: [kind: string, act: (log: string) => unknown][] = [
    ["interrupted", (log) => interrupt(log, "m", { env })],
    ["run_stopped", () => host.abort(new Error("host stop"))],
  ];
  for (const [kind, act] of lands) {
    const log = freshLog();
    const last: string[] = [];
    const onEvent = (event: RunEvent) => {
      if (event.type !== "NodeStarted" || event.nodeId !== "reply") return;
      act(log);
      last.push(kindOf(readRunLog(log).at(-1)!));
    };
    const model = new ScriptedModel([textReply("done")], CONFIG);
    const flow = await loadFlow(FLOW.replace("    tools: [hold, lookup, pay]\n", ""));
    await runFlow(flow, {}, { env, log, onEvent, signal: host.signal, models: serving(model), runId: "r" }).catch(() => {});
    expect(last).toEqual([kind]);
  }
});

test("an abort from the callback of the run's last record changes nothing", async () => {
  const plain = await lookedUp(new LiveChannel(), () => {});
  await plain.run;
  const last = readRunLog(plain.log).length - 1;
  for (const when of WHENS) {
    const live = new LiveChannel();
    const host = new AbortController();
    onRecord(live, ({ seq }) => {
      if (seq === last) doing(when, () => host.abort(new Error("host stop")));
    });
    const { log, run } = await lookedUp(live, () => {}, { signal: host.signal });
    expect((await run).status).toBe("succeeded");
    await sleepMs(0);
    expect([host.signal.aborted, readRunLog(log).length - 1]).toEqual([true, last]);
  }
});

describe("a log that fails once it has written a record", () => {
  /** A channel whose run's log throws `error` after it wrote and sent the first record `breaks` picks. */
  function breaking(error: Error, breaks: (kind: string) => boolean): LiveChannel {
    const live = new LiveChannel();
    const wrap = live.wrap.bind(live);
    live.wrap = (log) => {
      const wrapped = wrap(log);
      let broken = false;
      const append: typeof wrapped.append = (record) => {
        const envelope = wrapped.append(record);
        if (broken || !breaks(kindOf(envelope))) return envelope;
        broken = true;
        throw error;
      };
      return Object.create(wrapped, { append: { value: append } });
    };
    return live;
  }

  test("a host call from that record's callback fails as a later one does", async () => {
    let sending = false;
    const live = breaking(new Error("the disk is gone"), () => sending);
    const made: ReturnType<typeof outcomeOf>[] = [];
    const { run } = await lookedUp(live, async (log) => {
      live.subscribe(() => {
        if (made.length === 0) made.push(outcomeOf(send(log, "m", "inside", { env })));
      });
      sending = true;
      expect(await rejected(send(log, "m", "first", { env }))).toMatchObject({ message: "the disk is gone" });
      made.push(outcomeOf(send(log, "m", "later", { env })));
      await sleepMs(1);
    });
    await rejected(run);
    expect(made).toEqual([{ error: expect.stringContaining("run-log sequence mismatch") }, made[0]!]);
  });

  // The log's error is the run's, as it is without the abort.
  test.each(["node_started", "llm_config", "model_call", "tool_result", "node_succeeded"])(
    "an abort from the callback of its %s doesn't replace its error",
    async (kind) => {
      const live = breaking(new Error("the disk is gone"), (each) => each === kind);
      const host = new AbortController();
      onRecord(live, (envelope) => {
        if (kindOf(envelope) === kind) host.abort(new Error("host stop"));
      });
      const { run } = await lookedUp(live, () => {}, { signal: host.signal });
      expect(await rejected(run)).toMatchObject({ message: "the disk is gone" });
    },
  );
});
