/**
 * The TOOL node: retries, backoff and jitter, permanent and transient errors, and the recorded
 * attempts, directly through `node.run` on a virtual scheduler (`caps.scheduler`, `caps.random`)
 * and through `FlowEngine`.
 */

import { expect, test } from "bun:test";

import { END_ID, FlowOutput, START_ID } from "../../src/compile/model.ts";
import { current, forget, install } from "../../src/defaults.ts";
import type { Failure } from "../../src/diagnostics.ts";
import { NodeFailed, type RunEvent, RunFailed, RunSucceeded } from "../../src/events.ts";
import { CapabilityFault, HostOutputError, NodeKind, Output } from "../../src/nodes/base.ts";
import { NodeSteps, Parameter, ValueContract } from "../../src/nodes/contracts.ts";
import { backoff, ToolAttemptsFailed, ToolNode } from "../../src/nodes/tool/node.ts";
import { type Scheduler, virtualScheduler } from "../../src/platform.ts";
import { NodeStepRecord } from "../../src/runtime/log.ts";
import type { ToolContext } from "../../src/tools/context.ts";
import {
  MODEL_TEXT,
  ownModelText,
  PermanentToolError,
  TOOL_ERROR,
  ToolCheckError,
  type ToolErrorKind,
  TransientToolError,
} from "../../src/tools/errors.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import { typeFor } from "../../src/typesys/index.ts";
import { TypeCheckError, type ValueRecord } from "../../src/typesys/values.ts";
import { engine, graph, rejected } from "../helpers/run_state_fixtures.ts";

/** JS has no built-in `TimeoutError`, so the rows throw this one. */
class TimeoutError extends Error {
  override name = "TimeoutError";
}

/** What a tool's context showed for one call. */
interface SeenCall {
  callId: string;
  attempt: number;
  node: string;
  signal: AbortSignal;
}

/**
 * A `FunctionTool` named `flaky` that throws the scripted errors in order, then returns `value`;
 * `seen` records each call's context. (A `FunctionTool` is frozen, so this holds one.)
 */
class FlakyTool {
  readonly seen: SeenCall[] = [];
  readonly tool: FunctionTool;

  constructor(errors: unknown[], value: unknown = "ok") {
    const script = [...errors];
    this.tool = new FunctionTool({
      name: "flaky",
      description: "Do one flaky thing.",
      parametersJsonSchema: { type: "object", properties: {} },
      execute: (_args, ctx: ToolContext) => {
        this.seen.push({ callId: ctx.callId, attempt: ctx.attempt, node: ctx.node, signal: ctx.signal });
        if (script.length > 0) throw script.shift();
        return value;
      },
    });
  }
}

/** A virtual scheduler that records each sleep it is asked for, in milliseconds. */
function recordingScheduler(): { scheduler: Scheduler; sleeps: number[] } {
  const inner = virtualScheduler();
  const sleeps: number[] = [];
  const scheduler: Scheduler = {
    now: () => inner.now(),
    sleep(ms, signal) {
      sleeps.push(ms);
      return inner.sleep(ms, signal);
    },
  };
  return { scheduler, sleeps };
}

/**
 * Run a TOOL node calling `tool` directly, with `retries`, a recording scheduler, a draw of 1 and
 * a live signal unless given; return the outcome (or the error) with the sleeps and the steps
 * recorded through `NodeSteps(1, [], ...)` unless `steps` is `null` (no steps).
 */
async function runDirect(
  tool: FunctionTool,
  options: { retries?: number; inputs?: Record<string, unknown>; signal?: AbortSignal; steps?: null } = {},
): Promise<{ result: unknown; error: unknown; sleeps: number[]; recorded: ValueRecord[] }> {
  const { retries = 1, inputs = {}, signal = new AbortController().signal } = options;
  const { scheduler, sleeps } = recordingScheduler();
  const recorded: ValueRecord[] = [];
  const steps = options.steps === null ? undefined : new NodeSteps(1, [], (step) => recorded.push(step));
  const node = new ToolNode("call", { toolId: tool.name, retries });
  const tools = new ToolSet({ [tool.name]: tool });
  try {
    const result = await node.run(inputs, { tools, scheduler, random: () => 1, signal, steps });
    return { result, error: undefined, sleeps, recorded };
  } catch (error) {
    return { result: undefined, error, sleeps, recorded };
  }
}

/** A jitter draw that must not be taken. */
function noDraw(): number {
  throw new Error("drew a jitter");
}

/** Run `body` with the retry base and cap set, restoring the defaults once it settles. */
async function withDelays<T>(base: number, cap: number, body: () => T | Promise<T>): Promise<T> {
  install({ ...current(), toolRetryDelaySeconds: base, toolRetryMaxDelaySeconds: cap });
  try {
    return await body();
  } finally {
    forget();
  }
}

/** The steps, failure and sleeps of one engine run, and the error `run()` rejected with. */
interface EngineRun {
  events: readonly RunEvent[];
  steps: ValueRecord[];
  sleeps: number[];
  error: unknown;
}

/**
 * Run START -> TOOL `call` -> END through the engine, the tool set holding `tool`, on a recording
 * scheduler (or `options.scheduler`) with a draw of 1 unless given; END outputs `${call.output}`.
 */
async function runEngine(
  node: ToolNode,
  tool: FunctionTool,
  options: {
    numWorkers?: number;
    random?: () => number;
    signal?: AbortSignal;
    scheduler?: Scheduler;
    wiring?: Readonly<Record<string, Readonly<Record<string, unknown>>>>;
  } = {},
): Promise<EngineRun> {
  const { numWorkers = 0, random = () => 1, signal, wiring } = options;
  const recording = recordingScheduler();
  const scheduler = options.scheduler ?? recording.scheduler;
  const flow = graph([node], [[START_ID, node.id], [node.id, END_ID]], {
    outputs: [new FlowOutput("result", `\${${node.id}.output}`)],
    ...(wiring === undefined ? {} : { wiring }),
  });
  const events: RunEvent[] = [];
  const built = engine(flow, {
    tools: new ToolSet({ [tool.name]: tool }),
    scheduler,
    random,
    numWorkers,
    ...(signal === undefined ? {} : { signal }),
    onEvent: (event) => {
      events.push(event);
    },
  });
  let error: unknown;
  try {
    await built.run();
  } catch (caught) {
    error = caught;
  }
  const steps = built.log
    .records()
    .map((envelope) => envelope.record)
    .filter((record) => record instanceof NodeStepRecord)
    .map((record) => (record as NodeStepRecord).step);
  return { events, steps, sleeps: recording.sleeps, error };
}

/** The run's failure: the `RunFailed` event's. */
function runFailure(events: readonly RunEvent[]): Failure {
  const last = events.at(-1);
  expect(last).toBeInstanceOf(RunFailed);
  return (last as RunFailed).failure;
}

/** The run's output: the `RunSucceeded` event's. */
function runOutput(events: readonly RunEvent[]): unknown {
  const last = events.at(-1);
  expect(last).toBeInstanceOf(RunSucceeded);
  return (last as RunSucceeded).output;
}

test("tool node rejects a bad retries count", () => {
  const rows: [unknown, typeof TypeError | typeof RangeError, string][] = [
    ["2", TypeError, '"2"'],
    [true, TypeError, "true"],
    [1.5, TypeError, "1.5"],
    [-1, RangeError, "-1"],
  ];
  for (const [retries, error, got] of rows) {
    const build = () => new ToolNode("call", { toolId: "flaky", retries: retries as number });
    expect(build).toThrow(error);
    expect(build).toThrow(`node 'call': retries must be a non-negative int, got ${got}`);
  }
});

test("hostToolCall names the tool, the inputs, their proven types and the output type", () => {
  const int = typeFor("int", new Map());
  const node = new ToolNode("call", { toolId: "flaky" });
  node.params = [new Parameter("symbol"), new Parameter("qty")];
  node.inputTypes = new Map([["qty", int]]);
  node.outputContract = new ValueContract(int);
  const call = node.hostToolCall()!;
  expect(call.toolId).toBe("flaky");
  expect(call.inputs).toEqual(["symbol", "qty"]);
  expect([...call.inputTypes]).toEqual([["qty", int]]);
  expect(call.outputType).toBe(int);

  const bare = new ToolNode("bare", { toolId: "x" }).hostToolCall()!;
  expect(bare.inputs).toEqual([]);
  expect(bare.inputTypes.size).toBe(0);
  expect(bare.outputType).toBeNull();
});

test("a TOOL node's kind, title and traits", () => {
  const node = new ToolNode("call", { toolId: "flaky", title: "Call" });
  expect(node.kind).toBe(NodeKind.TOOL);
  expect(node.title).toBe("Call");
  expect(node.needsTools).toBe(true);
  expect(node.needsSteps).toBe(true);
});

test("the backoff doubles from the base and draws from its upper half", () => {
  const error = new TimeoutError("a");
  expect([1, 2, 3].map((failure) => backoff(failure, error, () => 1))).toEqual([1, 2, 4]);
  expect([1, 2].map((failure) => backoff(failure, error, () => 0))).toEqual([0.5, 1.0]);
});

test("the backoff stops at the cap", async () => {
  const delays = await withDelays(10, 15, () =>
    [1, 2, 3].map((failure) => backoff(failure, new TimeoutError(), () => 1)),
  );
  expect(delays).toEqual([10, 15, 15]);
});

test("retryAfter replaces the backoff up to the cap and takes no draw", () => {
  expect(backoff(1, new TransientToolError("busy", { retryAfter: 7 }), noDraw)).toBe(7);
  expect(backoff(1, new TransientToolError("busy", { retryAfter: 100 }), noDraw)).toBe(30);
});

test("a retryAfter that isn't a finite number of seconds, or on an unbranded error, gets the backoff", () => {
  const transient = (retryAfter: unknown) => ({ [TOOL_ERROR]: ["transient"], retryAfter });
  const throwing = {
    [TOOL_ERROR]: ["transient"],
    get retryAfter(): number {
      throw new Error("no retryAfter");
    },
  };
  const rows: unknown[] = [
    transient(-1),
    transient(Number.NaN),
    transient(Number.POSITIVE_INFINITY),
    transient("5"),
    throwing,
    { retryAfter: 7 },
  ];
  for (const error of rows) expect(backoff(1, error, () => 1)).toBe(1);
});

test("a huge failure count gets the cap", () => {
  expect(backoff(2000, new TimeoutError(), () => 1)).toBe(30);
  expect(backoff(10 ** 6, new TimeoutError(), () => 1)).toBe(30);
});

test("a zero base gives a zero backoff, never NaN", async () => {
  const delays = await withDelays(0, 30, () =>
    [1, 10 ** 6].map((failure) => backoff(failure, new TimeoutError(), () => 1)),
  );
  expect(delays).toEqual([0, 0]);
});

test("ToolAttemptsFailed is an Error named ToolAttemptsFailed with its cause", () => {
  const cause = new TimeoutError("b");
  const error = new ToolAttemptsFailed("tool 'flaky' failed after 2 attempts", { cause });
  expect(error).toBeInstanceOf(Error);
  expect(error.name).toBe("ToolAttemptsFailed");
  expect(error.message).toBe("tool 'flaky' failed after 2 attempts");
  expect(error.cause).toBe(cause);
});

test("forward without steps retries in memory", async () => {
  const flaky = new FlakyTool([new TimeoutError("a"), new TimeoutError("b")]);

  const { result, sleeps } = await runDirect(flaky.tool, { retries: 2, steps: null });

  expect(result).toEqual(new Output("ok"));
  expect(flaky.seen.map((ctx) => ctx.attempt)).toEqual([1, 2, 3]);
  expect(sleeps).toEqual([1000, 2000]);
});

test("a resumed start continues the numbering and re-waits", async () => {
  const recorded: ValueRecord[] = [];
  const prior: ValueRecord[] = [
    { kind: "tool_attempt", event: "failed", attempt: 1n, error: { type: "TimeoutError", message: "a" }, retry_in: 1 },
    { kind: "tool_attempt", event: "started", attempt: 2n },
    { kind: "tool_attempt", event: "failed", attempt: 2n, error: { type: "TimeoutError", message: "b" }, retry_in: 2 },
  ];
  // Starts: the first evaluation, a crash inside attempt 3's start, and this one.
  const steps = new NodeSteps(3, prior, (step) => recorded.push(step));
  const timeout = new TimeoutError("d");
  const flaky = new FlakyTool([timeout]);
  const { scheduler, sleeps } = recordingScheduler();
  const node = new ToolNode("call", { toolId: "flaky", retries: 2 });
  const tools = new ToolSet({ flaky: flaky.tool });

  const error = await rejected(node.run({}, { tools, scheduler, random: () => 1, steps }));

  expect(flaky.seen.map((ctx) => ctx.attempt)).toEqual([4]);
  expect(sleeps).toEqual([2000]);
  expect(recorded).toEqual([]);
  expect(error).toBeInstanceOf(ToolAttemptsFailed);
  expect((error as Error).message).toBe(
    "tool 'flaky' failed after 4 attempts: attempt 1: TimeoutError: a; " +
      "attempt 2: TimeoutError: b; attempt 3: unfinished; attempt 4: TimeoutError: d",
  );
  expect((error as Error).cause).toBe(timeout);
});

/** The recorded steps of attempt 1's failure with `TimeoutError: a`, then attempt 2's start. */
const FAILED_ONCE: readonly ValueRecord[] = [
  { kind: "tool_attempt", event: "failed", attempt: 1n, error: { type: "TimeoutError", message: "a" }, retry_in: 1 },
  { kind: "tool_attempt", event: "started", attempt: 2n },
];

/** Run a TOOL node calling `flaky` as start number `starts`, after the recorded `prior`; return what it threw. */
async function failedStart(flaky: FunctionTool, retries: number, starts: number, prior: readonly ValueRecord[] = []): Promise<Error> {
  const node = new ToolNode("call", { toolId: "flaky", retries });
  const steps = new NodeSteps(starts, [...prior], () => 0);
  const { scheduler } = recordingScheduler();
  return (await rejected(node.run({}, { tools: new ToolSet({ flaky }), scheduler, random: () => 1, steps }))) as Error;
}

test("a start after one that was cut off lists it as unfinished when its call fails, whatever retries: is", async () => {
  const cut = "attempt 1: unfinished; attempt 2";
  for (const thrown of [new TimeoutError("b"), new PermanentToolError("b"), new ToolCheckError("b")]) {
    const error = await failedStart(new FlakyTool([thrown]).tool, 0, 2);
    expect(error).toBeInstanceOf(ToolAttemptsFailed);
    expect([error.message, error.cause]).toEqual([`tool 'flaky' failed after 2 attempts: ${cut}: ${thrown.name}: b`, thrown]);
  }
  const permanent = await failedStart(new FlakyTool([new PermanentToolError("b")]).tool, 3, 2);
  expect(permanent.message).toBe(`tool 'flaky' failed after 2 attempts: ${cut}: PermanentToolError: b`);
});

test("a cut-off call whose arguments the tool's validator then refuses fails with its outcome unknown", async () => {
  let calls = 0;
  const refusing = (refusal: () => { issues: { message: string }[] }) =>
    new FunctionTool({
      name: "flaky",
      description: "Take nothing any more.",
      parametersJsonSchema: { type: "object", properties: {} },
      parametersValidator: { "~standard": { version: 1, vendor: "test", validate: refusal } },
      execute: () => ++calls,
    });
  const closed = refusing(() => ({ issues: [{ message: "the window is closed" }] }));
  const why = "tool 'flaky' arguments failed its validator: the window is closed";
  const cutShort = (reason: string) =>
    `the call was interrupted and its outcome is unknown; it can't run again: ${reason}. Check its effect before retrying`;
  for (const retries of [0, 2]) {
    expect((await failedStart(closed, retries, 1)).message).toBe(why);
    const cut = await failedStart(closed, retries, 2);
    expect([cut.name, cut.message, (cut.cause as Error).message]).toEqual(["PermanentToolError", cutShort(why), why]);
    // Cut in its second attempt, after one that failed; then in none, as it waited to retry.
    expect((await failedStart(closed, retries, 2, FAILED_ONCE)).message).toBe(
      `tool 'flaky' failed after 3 attempts: attempt 1: TimeoutError: a; attempt 2: unfinished; attempt 3: PermanentToolError: ${cutShort(why)}`,
    );
    expect((await failedStart(closed, retries, 2, FAILED_ONCE.slice(0, 1))).message).toBe(why);
  }
  // What a model may read of the refusal, in place of its message, is what it reads of the failure.
  const secret = refusing(() => {
    throw Object.assign(new Error("SECRET"), { [MODEL_TEXT]: "the check failed" });
  });
  const hidden = await failedStart(secret, 0, 2);
  expect([hidden.message, ownModelText(hidden)]).toEqual([cutShort("SECRET"), cutShort("the check failed")]);
  const listed = await failedStart(secret, 0, 2, FAILED_ONCE);
  expect(listed.message).toContain("SECRET");
  expect(ownModelText(listed)).toEndWith(`attempt 3: PermanentToolError: ${cutShort("the check failed")}`);
  expect(calls).toBe(0);
});

test("a stop or a host fault while a cut-off call's arguments are checked is itself, not a refusal", async () => {
  const stop = new AbortController();
  const reason = new Error("stopped");
  const fault = new CapabilityFault(new Error("fault"));
  const checks: [unknown, AbortSignal | undefined, (value: unknown) => { value: unknown }][] = [
    [reason, stop.signal, (value) => (stop.abort(reason), { value })],
    [
      fault,
      undefined,
      () => {
        throw fault;
      },
    ],
  ];
  for (const [thrown, signal, validate] of checks) {
    const flaky = new FunctionTool({
      name: "flaky",
      description: "End the run as its arguments are checked.",
      parametersJsonSchema: { type: "object", properties: {} },
      parametersValidator: { "~standard": { version: 1, vendor: "test", validate } },
      execute: () => "never called",
    });
    const node = new ToolNode("call", { toolId: "flaky", retries: 0 });
    const steps = new NodeSteps(2, [], () => 0);
    expect(await rejected(node.run({}, { tools: new ToolSet({ flaky }), signal, steps }))).toBe(thrown);
  }
});

test("a permanent error on the first attempt fails unchanged", async () => {
  const permanent = new PermanentToolError("no");
  const flaky = new FlakyTool([permanent]);

  const { error, sleeps, recorded } = await runDirect(flaky.tool, { retries: 3 });

  expect(error).toBe(permanent);
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
  expect(recorded).toEqual([]);
});

test("a permanent error on the second attempt stops the retries", async () => {
  const permanent = new PermanentToolError("no");
  const flaky = new FlakyTool([new TimeoutError("a"), permanent]);

  const { error, sleeps } = await runDirect(flaky.tool, { retries: 3 });

  expect(error).toBeInstanceOf(ToolAttemptsFailed);
  expect((error as Error).message).toBe(
    "tool 'flaky' failed after 2 attempts: attempt 1: TimeoutError: a; attempt 2: PermanentToolError: no",
  );
  expect((error as Error).cause).toBe(permanent);
  expect(flaky.seen).toHaveLength(2);
  expect(sleeps).toEqual([1000]);
});

test("an error both permanent and transient is not retried", async () => {
  class Both extends PermanentToolError {
    override name = "Both";
    override readonly [TOOL_ERROR]: readonly ToolErrorKind[] = Object.freeze(["permanent", "transient"]);
  }
  const both = new Both("both");
  const flaky = new FlakyTool([both]);

  const { error } = await runDirect(flaky.tool, { retries: 3 });

  expect(error).toBe(both);
  expect(flaky.seen).toHaveLength(1);
});

test("a ToolCheckError is not retried", async () => {
  const check = new ToolCheckError("bad result");
  const flaky = new FlakyTool([check]);

  const { error, sleeps } = await runDirect(flaky.tool, { retries: 3 });

  expect(error).toBe(check);
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
});

test("a check error also branded transient is not retried", async () => {
  class TransientCheck extends ToolCheckError {
    override readonly [TOOL_ERROR]: readonly ToolErrorKind[] = Object.freeze(["check", "transient"]);
  }
  const check = new TransientCheck("bad result");
  const flaky = new FlakyTool([check]);

  const { error, sleeps, recorded } = await runDirect(flaky.tool, { retries: 2 });

  expect(error).toBe(check);
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
  expect(recorded).toEqual([]);
});

test("an invalid argument is not retried", async () => {
  const calls: unknown[] = [];
  const counted = new FunctionTool({
    name: "flaky",
    description: "Count one call.",
    parametersJsonSchema: { type: "object", properties: { n: { type: "integer" } }, required: ["n"] },
    execute: (args) => {
      calls.push(args.n);
      return "ok";
    },
  });

  const { error, sleeps } = await runDirect(counted, { retries: 3, inputs: { n: "x" } });

  expect(error).toBeInstanceOf(TypeCheckError);
  expect(calls).toEqual([]);
  expect(sleeps).toEqual([]);
});

test("an unknown argument is not retried", async () => {
  const flaky = new FlakyTool([]);

  const { error, sleeps } = await runDirect(flaky.tool, { retries: 3, inputs: { bogus: 1 } });

  expect(error).toBeInstanceOf(RangeError);
  expect((error as Error).message).toContain("unsupported argument");
  expect(flaky.seen).toEqual([]);
  expect(sleeps).toEqual([]);
});

test("a tool's own failed call of another tool with bad arguments is retried like any error", async () => {
  // The inner set's argument check throws a plain RangeError, which the outer tool lets through.
  const echo = new FunctionTool({
    name: "echo",
    description: "Echo.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => "echoed",
  });
  const inner = new ToolSet({ echo });
  let attempts = 0;
  const outer = new FunctionTool({
    name: "outer",
    description: "Calls echo.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: async () => (++attempts === 1 ? await inner.invoke("echo", { bogus: 1 }) : "done"),
  });

  const { result, error, sleeps } = await runDirect(outer, { retries: 1 });

  expect(error).toBeUndefined();
  expect(result).toEqual(new Output("done"));
  expect(attempts).toBe(2);
  expect(sleeps).toHaveLength(1);
});

test("validate checks arguments without calling the tool", async () => {
  const flaky = new FlakyTool([]);
  const tools = new ToolSet({ flaky: flaky.tool });

  await tools.validate("flaky", {});
  await expect(tools.validate("flaky", { bogus: 1 })).rejects.toThrow("unsupported argument");

  expect(flaky.seen).toEqual([]);
});

test("a host stop from the tool is neither retried nor recorded", async () => {
  const controller = new AbortController();
  const thrown = new TimeoutError("stopped");
  let calls = 0;
  const stopping = new FunctionTool({
    name: "flaky",
    description: "Stop the run, then fail.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => {
      calls += 1;
      controller.abort(new Error("host stop"));
      throw thrown;
    },
  });

  const { error, sleeps, recorded } = await runDirect(stopping, { retries: 2, signal: controller.signal });

  expect(error).toBe(thrown);
  expect(calls).toBe(1);
  expect(sleeps).toEqual([]);
  expect(recorded).toEqual([]);
});

test("a capability fault from the tool is neither retried nor recorded", async () => {
  const fault = new CapabilityFault(new Error("log down"));
  const flaky = new FlakyTool([fault]);

  const { error, sleeps, recorded } = await runDirect(flaky.tool, { retries: 2 });

  expect(error).toBe(fault);
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
  expect(recorded).toEqual([]);
});

test("an execute returning a rejected promise is retried like any error", async () => {
  let calls = 0;
  const later = new FunctionTool({
    name: "flaky",
    description: "Fail once, later.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => {
      calls += 1;
      return calls === 1 ? Promise.reject(new TimeoutError("a")) : Promise.resolve("x");
    },
  });

  const { result, sleeps } = await runDirect(later, { retries: 3 });

  expect(result).toEqual(new Output("x"));
  expect(calls).toBe(2);
  expect(sleeps).toEqual([1000]);
});

test("exhausted retries list every attempt", async () => {
  const last = new TimeoutError("b");
  const flaky = new FlakyTool([new TimeoutError("a"), last]);

  const { error } = await runDirect(flaky.tool, { retries: 1 });

  expect(error).toBeInstanceOf(ToolAttemptsFailed);
  expect((error as Error).message).toBe(
    "tool 'flaky' failed after 2 attempts: attempt 1: TimeoutError: a; attempt 2: TimeoutError: b",
  );
  expect((error as Error).cause).toBe(last);
  expect(flaky.seen).toHaveLength(2);
});

test("a failure after 100 attempts, or ten, lists every attempt", async () => {
  for (const count of [100, 10]) {
    const numbers = Array.from({ length: count }, (_, index) => index + 1);
    const flaky = new FlakyTool(numbers.map((n) => new TimeoutError(`e${n}`)));

    const { error } = await runDirect(flaky.tool, { retries: count - 1 });

    expect(flaky.seen).toHaveLength(count);
    const every = numbers.map((n) => `attempt ${n}: TimeoutError: e${n}`).join("; ");
    expect((error as Error).message).toBe(`tool 'flaky' failed after ${count} attempts: ${every}`);
  }
});

test("odd error text is recorded safely", async () => {
  class BadStr extends Error {
    override name = "BadStr";
  }
  const bad = new BadStr();
  Object.defineProperty(bad, "message", {
    get() {
      throw new Error("no text");
    },
  });
  const longName = new Error("boom");
  longName.name = "E".repeat(5000);
  const rows: [unknown, { type: string; message: string }][] = [
    [bad, { type: "BadStr", message: "<BadStr object>" }],
    [new TimeoutError("a\uD800b"), { type: "TimeoutError", message: "a?b" }],
    [new TimeoutError("x".repeat(10_000)), { type: "TimeoutError", message: "x".repeat(199) + "…" }],
    [longName, { type: "E".repeat(199) + "…", message: "boom" }],
  ];
  for (const [thrown, shown] of rows) {
    const { result, recorded } = await runDirect(new FlakyTool([thrown]).tool);

    expect(result).toEqual(new Output("ok"));
    const [failed, started] = recorded;
    expect(failed!.error).toEqual(shown);
    expect(started).toEqual({ kind: "tool_attempt", event: "started", attempt: 2n });
  }
});

test("a thrown non-Error is wrapped in an Error, retried as transient and recorded as an Error", async () => {
  const object = { code: 7 };
  for (const [value, message] of [["boom", "boom"], [object, "[object Object]"], [undefined, "undefined"]] as const) {
    const once = await runDirect(new FlakyTool([value]).tool, { retries: 1 });
    expect(once.result).toEqual(new Output("ok"));
    expect(once.recorded[0]!.error).toEqual({ type: "Error", message });
  }

  const alone = await runDirect(new FlakyTool(["boom"]).tool, { retries: 0 });
  expect((alone.error as Error).constructor).toBe(Error);
  expect((alone.error as Error).message).toBe("boom");
  expect((alone.error as Error).cause).toBe("boom");

  const twice = await runDirect(new FlakyTool(["a", "b"]).tool, { retries: 1 });
  expect(twice.error).toBeInstanceOf(ToolAttemptsFailed);
  expect((twice.error as Error).message).toBe(
    "tool 'flaky' failed after 2 attempts: attempt 1: Error: a; attempt 2: Error: b",
  );
  expect(((twice.error as Error).cause as Error).cause).toBe("b");
});

test("a tool's result is taken in as a yian value", async () => {
  const { result } = await runDirect(new FlakyTool([], 5).tool);
  expect(result).toEqual(new Output(5n));
});

test("a result that isn't a yian value is refused after one call, never retried", async () => {
  const flaky = new FlakyTool([], { a: new Date(0) });

  const { error, sleeps } = await runDirect(flaky.tool, { retries: 2 });

  expect(error).toBeInstanceOf(HostOutputError);
  expect((error as Error).message).toBe("output at a: Date is not a yian value");
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
});

test("retries zero fails as before and records no step", async () => {
  const flaky = new FlakyTool([new TimeoutError("a")]);

  const { events, steps, sleeps } = await runEngine(new ToolNode("call", { toolId: "flaky" }), flaky.tool);

  const failure = runFailure(events);
  expect(failure.code).toBe("node.execute");
  expect(failure.message).toBe("a");
  expect(failure.causeType).toBe("TimeoutError");
  expect(flaky.seen).toHaveLength(1);
  expect(steps).toEqual([]);
  expect(sleeps).toEqual([]);
});

for (const numWorkers of [0, 2]) {
  test(`two failures then success records each attempt (numWorkers ${numWorkers})`, async () => {
    const flaky = new FlakyTool([new TimeoutError("a"), new TimeoutError("b")]);
    const node = new ToolNode("call", { toolId: "flaky", retries: 2 });

    const { events, steps, sleeps } = await runEngine(node, flaky.tool, { numWorkers });

    expect(runOutput(events)).toBe("ok");
    expect(flaky.seen.map((ctx) => ctx.attempt)).toEqual([1, 2, 3]);
    expect(new Set(flaky.seen.map((ctx) => ctx.callId))).toEqual(new Set(["run-123/call"]));
    expect(sleeps).toEqual([1000, 2000]);
    expect(steps).toEqual([
      { kind: "tool_attempt", event: "failed", attempt: 1n, error: { type: "TimeoutError", message: "a" }, retry_in: 1 },
      { kind: "tool_attempt", event: "started", attempt: 2n },
      { kind: "tool_attempt", event: "failed", attempt: 2n, error: { type: "TimeoutError", message: "b" }, retry_in: 2 },
      { kind: "tool_attempt", event: "started", attempt: 3n },
    ]);
  });
}

test("jitter draws from half to the full delay", async () => {
  const flaky = new FlakyTool([new TimeoutError("a"), new TimeoutError("b")]);
  const node = new ToolNode("call", { toolId: "flaky", retries: 2 });

  const { events, steps, sleeps } = await runEngine(node, flaky.tool, { random: () => 0 });

  expect(runOutput(events)).toBe("ok");
  expect(steps.filter((step) => step.event === "failed").map((step) => step.retry_in)).toEqual([0.5, 1.0]);
  expect(sleeps).toEqual([500, 1000]);
});

test("the backoff stops at the cap, through the engine", async () => {
  const flaky = new FlakyTool([new TimeoutError("a"), new TimeoutError("b"), new TimeoutError("c")]);

  const { events, steps, sleeps } = await withDelays(10, 15, () =>
    runEngine(new ToolNode("call", { toolId: "flaky", retries: 3 }), flaky.tool),
  );

  expect(runOutput(events)).toBe("ok");
  expect(steps.filter((step) => step.event === "failed").map((step) => step.retry_in)).toEqual([10, 15, 15]);
  expect(sleeps).toEqual([10_000, 15_000, 15_000]);
});

for (const [retryAfter, waited] of [
  [7, 7],
  [100, 30],
] as const) {
  test(`retryAfter replaces the backoff up to the cap (${retryAfter})`, async () => {
    const flaky = new FlakyTool([new TransientToolError("busy", { retryAfter })]);
    const node = new ToolNode("call", { toolId: "flaky", retries: 1 });

    const { events, steps, sleeps } = await runEngine(node, flaky.tool, { random: noDraw });

    expect(runOutput(events)).toBe("ok");
    expect(steps[0]!.retry_in).toBe(waited);
    expect(sleeps).toEqual([waited * 1000]);
  });
}

test("exhausted retries list every attempt, through the engine", async () => {
  const flaky = new FlakyTool([new TimeoutError("a"), new TimeoutError("b")]);

  const { events } = await runEngine(new ToolNode("call", { toolId: "flaky", retries: 1 }), flaky.tool);

  const failure = runFailure(events);
  expect(failure.code).toBe("node.execute");
  expect(failure.causeType).toBe("ToolAttemptsFailed");
  expect(failure.message).toBe(
    "tool 'flaky' failed after 2 attempts: attempt 1: TimeoutError: a; attempt 2: TimeoutError: b",
  );
  expect(flaky.seen).toHaveLength(2);
});

test("an output contract failure is not retried", async () => {
  const flaky = new FlakyTool([], "bad");
  const node = new ToolNode("call", { toolId: "flaky", retries: 3 });
  node.outputContract = new ValueContract(typeFor("int", new Map()));

  const { events, sleeps } = await runEngine(node, flaky.tool);

  expect(runFailure(events).code).toBe("contract.output");
  expect(flaky.seen).toHaveLength(1);
  expect(sleeps).toEqual([]);
});

test("a result that isn't a yian value fails contract.output, through the engine", async () => {
  const flaky = new FlakyTool([], { a: new Date(0) });

  const { events } = await runEngine(new ToolNode("call", { toolId: "flaky", retries: 2 }), flaky.tool);

  const failure = runFailure(events);
  expect(failure.code).toBe("contract.output");
  expect(failure.message).toBe("output at a: Date is not a yian value");
  expect(flaky.seen).toHaveLength(1);
});

test("an invalid argument fails node.execute with no call, through the engine", async () => {
  const calls: unknown[] = [];
  const counted = new FunctionTool({
    name: "flaky",
    description: "Count one call.",
    parametersJsonSchema: { type: "object", properties: { n: { type: "integer" } }, required: ["n"] },
    execute: (args) => {
      calls.push(args.n);
      return "ok";
    },
  });
  const node = new ToolNode("call", { toolId: "flaky", retries: 3 });
  node.params = [new Parameter("n")];

  const { events, sleeps } = await runEngine(node, counted, { wiring: { call: { n: "x" } } });

  const failure = runFailure(events);
  expect(failure.code).toBe("node.execute");
  expect(failure.causeType).toBe("TypeCheckError");
  expect(calls).toEqual([]);
  expect(sleeps).toEqual([]);
});

for (const numWorkers of [0, 2]) {
  test(`a stop during the backoff wait stops the run (numWorkers ${numWorkers})`, async () => {
    const host = new AbortController();
    const reason = new Error("stop now");
    const inner = virtualScheduler();
    // The stop lands as the wait begins, so the delegated sleep rejects at once.
    const scheduler: Scheduler = {
      now: () => inner.now(),
      sleep(ms, signal) {
        host.abort(reason);
        return inner.sleep(ms, signal);
      },
    };
    const flaky = new FlakyTool([new TimeoutError("a")]);
    const node = new ToolNode("call", { toolId: "flaky", retries: 2 });

    const { events, steps, error } = await runEngine(node, flaky.tool, {
      numWorkers,
      scheduler,
      signal: host.signal,
    });

    expect(error).toBe(reason);
    expect(host.signal.aborted).toBe(true);
    expect(flaky.seen).toHaveLength(1);
    expect(steps.map((step) => step.event)).toEqual(["failed"]);
    expect(events.some((event) => event instanceof NodeFailed)).toBe(false);
  });
}
