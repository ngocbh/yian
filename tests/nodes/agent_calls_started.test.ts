/**
 * An AGENT's `calls_started` steps: each is on disk before the calls it names start, with nothing awaited
 * in between, so after any crash, stop or power loss a call that one names may have run, and any
 * other never did. No text the model reads claims more than that.
 *
 * Directed cases first, then random lives of one reply: crashes, stops, an interrupt, holds answered
 * at different times, and tools whose `isConcurrencySafe` answer changes between starts.
 */

import { afterAll, describe, expect, spyOn, test } from "bun:test";
import fs, { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleepMs } from "node:timers/promises";

import { loadFlow } from "../../src/compose/loader.ts";
import { CallHeld, NodeWoken, type RunEvent } from "../../src/events.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { SKIPPED_TOOL_RESULT, TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { withWarnings } from "../../src/platform.ts";
import { advance, complete, DeliveryRefused, inspectRun, interrupt, pendingCalls, release, runFlow, type RunFlowOptions, type RunResult } from "../../src/run.ts";
import { LiveChannel } from "../../src/runtime/live.ts";
import { NodeStepRecord, readRunLog, type RunLog, type RunRecord, SCHEMA_VERSION } from "../../src/runtime/log.ts";
import { pending, type ToolContext } from "../../src/tools/context.ts";
import { FunctionTool, tool } from "../../src/tools/function_tools.ts";
import type { BeforeToolCall, GateDecision } from "../../src/tools/gate.ts";
import type { JsonObject, JsonValue } from "../../src/typesys/json.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { callReply, Crash, rejected, serving, textReply } from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-calls-started-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const env = hostEnv(dir);
const CONFIG = { provider: "openai", model: "test-model" };

/** One agent that grants each tool of `toolset` and the flow `shout`, and reads the steer inbox `m`. */
const FLOW = await loadFlow(`
id: started
name: started
llm_config: {provider: openai, model: test-model}
defs:
  shout:
    description: Shout.
    input: {q: !Any }
    nodes:
      loud: {kind: code, input: {q: "\${input.q}"}, output: !str , code: "return String(inputs.q).toUpperCase();"}
    output: \${loud.output}
input:
  m: !Inbox(str)
nodes:
  reply:
    kind: agent
    prompt: go
    tools: [together, alone, again, again_alone, waits, shout]
    steer_inbox: \${input.m}
    output: !Optional(str)
output: \${reply.output}
`);

type ToolName = "together" | "alone" | "again" | "again_alone" | "waits";
/** Each host tool: whether its calls may start together, and whether it is resumable. */
const TOOLS: Record<ToolName, { safe: boolean; resumable: boolean }> = {
  together: { safe: true, resumable: false },
  alone: { safe: false, resumable: false },
  again: { safe: true, resumable: true },
  again_alone: { safe: false, resumable: true },
  // Its handler answers `pending()`.
  waits: { safe: true, resumable: false },
};

let logs = 0;
const freshLog = () => join(dir, `${logs++}.jsonl`);

type Steps = Record<string, any>[];
const stepsOf = (log: string): Steps =>
  (existsSync(log) ? readRunLog(log) : []).flatMap(({ record }) => (record instanceof NodeStepRecord && record.nodeId === "reply" ? [record.step] : []));
/** Each result the log holds, as `<call id> <its closed word, error or ok>`, and its text. */
const resultsOf = (log: string): [string, string][] =>
  stepsOf(log).flatMap((step) => (step["kind"] === "tool_result" ? [[`${step["call_id"]} ${step["closed"] ?? (step["is_error"] ? "error" : "ok")}`, step["output"]]] : []));
const isStep = (record: RunRecord, kind: string) => record instanceof NodeStepRecord && record.step["kind"] === kind;

/** The host tools; `run` sees each call as it starts, and gives its answer's text. */
function toolset(run: (name: ToolName, args: Record<string, unknown>, ctx: ToolContext) => unknown, safe = (name: ToolName) => TOOLS[name].safe) {
  return Object.fromEntries(
    (Object.keys(TOOLS) as ToolName[]).map((name) => [
      name,
      tool({
        name,
        description: name,
        parameters: { type: "object", properties: { q: { type: "string" } } },
        resumable: TOOLS[name].resumable,
        isConcurrencySafe: () => safe(name),
        execute: (args, ctx) => run(name, args as Record<string, unknown>, ctx) as never,
      }),
    ]),
  );
}

type More = Omit<RunFlowOptions, "log">;
type Calls = readonly (readonly [string, JsonValue])[];
/** The options of a run whose reply makes `calls`, as `c0`, `c1`, ..., then answers, going on from `log`. */
function options(log: string, calls: Calls, tools: ReturnType<typeof toolset>, more: More = {}): More & { log: string } {
  const replies = [callReply(...calls.map(([name, q], i): [string, JsonObject, string] => [name, { q }, `c${i}`])), textReply("done")];
  const made = stepsOf(log).filter((step) => step["kind"] === "model_call").length;
  return { env, log, runId: "r", tools, models: serving(new ScriptedModel(replies.slice(made), CONFIG)), ...more };
}

/** Refuse each append from the record after the one `at` picks on, as a crash right after it would. */
function cutAfter(at: (record: RunRecord) => boolean) {
  const crash = new Crash("cut");
  let cut = false;
  const hook = (_log: RunLog, record: RunRecord) => {
    if (cut) throw crash;
    cut = at(record);
  };
  return { crash, run: async (fn: () => Promise<unknown>) => expect(await rejected(withAppendHook(hook, fn))).toBe(crash) };
}

// --- the step, then the starts ----------------------------------------------- //

describe("nothing is awaited between a calls_started step and the starts of its calls", () => {
  const slowly: BeforeToolCall = async () => void (await sleepMs(1));
  test.each<[string, Calls, More, string[][]]>([
    ["calls that start together", [["together", "a"], ["again", "b"], ["waits", "c"]], {}, [["a", "b", "c"]]],
    ["calls that run alone", [["alone", "a"], ["again_alone", "b"]], {}, [["a"], ["b"]]],
    ["calls a slow hook allowed", [["together", "a"], ["together", "b"]], { beforeToolCall: slowly }, [["a", "b"]]],
  ])("%s", async (_, calls, more, groups) => {
    const log = freshLog();
    const seen: string[] = [];
    const tools = toolset(async (name, { q }) => {
      seen.push(String(q));
      await sleepMs(1);
      return name === "waits" ? pending() : "ok";
    });
    // A host's interrupt made as the step is appended waits one microtask, so it finds every call started.
    const mark = (_log: RunLog, record: RunRecord) => void (isStep(record, "calls_started") && queueMicrotask(() => seen.push("|")));
    await withAppendHook(mark, () => runFlow(FLOW, {}, options(log, calls, tools, more)));
    expect(seen).toEqual(groups.flatMap((group) => [...group, "|"]));
    expect(stepsOf(log).filter((step) => step["kind"] === "calls_started").map((step) => step["calls"].length)).toEqual(groups.map((group) => group.length));
  });

  test("a released call, and one sent again after a cut", async () => {
    const log = freshLog();
    const seen: string[] = [];
    const tools = toolset((_, { q }, ctx) => (seen.push(`${q}@${ctx.attempt}`), "ok"));
    const mark = (_log: RunLog, record: RunRecord) => void (isStep(record, "calls_started") && queueMicrotask(() => seen.push("|")));
    const calls: Calls = [["again", "a"]];
    const gated = { beforeToolCall: () => pending() };
    await withAppendHook(mark, async () => {
      await runFlow(FLOW, {}, options(log, calls, tools, gated));
      await release(log, pendingCalls(log)[0]!.callId, { env });
      const { run } = cutAfter((record) => isStep(record, "calls_started"));
      await run(() => advance(options(log, calls, tools, gated)));
      expect((await advance(options(log, calls, tools, gated))).status).toBe("succeeded");
    });
    expect(seen).toEqual(["a@1", "|", "a@2", "|"]);
  });
});

test("the step is synced before any call it names starts: a run that lost all but its synced records never says of one that ran that it didn't", async () => {
  // The log's length as each fsync returned is what a power loss leaves.
  const log = freshLog();
  const synced = new Map<number, number>();
  const real = fs.fsyncSync;
  const spy = spyOn(fs, "fsyncSync").mockImplementation((fd) => {
    real(fd);
    synced.set(fs.fstatSync(fd).ino, fs.fstatSync(fd).size);
  });
  const copies: string[] = [];
  const calls: Calls = [["together", "a"], ["again", "b"], ["alone", "c"], ["again_alone", "d"]];
  try {
    const tools = toolset((_, { q }) => {
      const copy = freshLog();
      writeFileSync(copy, readFileSync(log).subarray(0, synced.get(fs.statSync(log).ino) ?? 0));
      copies.push(copy);
      return `ran ${q}`;
    });
    expect((await runFlow(FLOW, {}, options(log, calls, tools))).status).toBe("succeeded");
  } finally {
    spy.mockRestore();
  }
  const ended = [];
  for (const copy of copies) {
    const again: string[] = [];
    const tools = toolset((_, { q }, ctx) => (again.push(`${q}@${ctx.attempt}`), `ran ${q}`));
    expect((await advance(options(copy, calls, tools))).status).toBe("succeeded");
    ended.push([resultsOf(copy).map(([how]) => how).join(", "), again.join(", ")]);
  }
  expect(ended).toEqual([
    ["c0 crashed, c1 ok, c2 ok, c3 ok", "b@2, c@1, d@1"],
    ["c0 crashed, c1 ok, c2 ok, c3 ok", "b@2, c@1, d@1"],
    ["c0 ok, c1 ok, c2 crashed, c3 ok", "d@1"],
    ["c0 ok, c1 ok, c2 ok, c3 ok", "d@2"],
  ]);
});

test.each<[string, string[], string[]]>([
  ["interrupt", ["c0 ok", "c1 ok", "c2 skipped"], ["a", "b"]],
  ["stop", ["c0 crashed", "c1 crashed", "c2 ok"], ["a", "b", "c"]],
])("a host's %s made as the step is appended lands once the calls it names have started", async (how, results, ran) => {
  const log = freshLog();
  const started: string[] = [];
  const tools = toolset(async (_, { q }) => (started.push(String(q)), await sleepMs(1), "ok"));
  const live = new LiveChannel();
  const stop = new AbortController();
  let told: Promise<void> | null = null;
  live.follow((frame) => {
    if (frame.type !== "record" || told !== null || !frame.line.includes('"calls_started"')) return;
    told = Promise.resolve().then(async () => void (how === "stop" ? stop.abort(new Error("host stopped")) : await interrupt(log, "m", { env })));
  });
  const calls: Calls = [["together", "a"], ["together", "b"], ["alone", "c"]];
  const first = await runFlow(FLOW, {}, options(log, calls, tools, { live, signal: stop.signal })).catch((error: unknown) => error);
  await told;
  if (how === "stop") expect(first).toBe(stop.signal.reason);
  const done = how === "stop" ? await advance(options(log, calls, tools)) : (first as RunResult);
  expect([done.status, resultsOf(log).map(([end]) => end), started]).toEqual(["succeeded", results, ran]);
});

test("a run aborted from inside the append starts none of the calls the step names, and the resume takes them as ones that may have run", async () => {
  const log = freshLog();
  const ran: string[] = [];
  const tools = toolset((_, { q }, ctx) => (ran.push(`${q}@${ctx.attempt}`), "ok"));
  const live = new LiveChannel();
  const stop = new AbortController();
  live.follow((frame) => void (frame.type === "record" && frame.line.includes('"calls_started"') && stop.abort(new Error("host stopped"))));
  const calls: Calls = [["together", "a"], ["again", "b"], ["alone", "c"]];
  expect(await rejected(runFlow(FLOW, {}, options(log, calls, tools, { live, signal: stop.signal })))).toBe(stop.signal.reason);
  expect([ran, readRunLog(log).at(-1)!.kind, inspectRun(log).status]).toEqual([[], "run_stopped", "stopped"]);
  expect((await advance(options(log, calls, tools))).status).toBe("succeeded");
  expect([ran, resultsOf(log)]).toEqual([["b@2", "c@1"], [["c0 crashed", TOOL_OUTCOME_UNKNOWN], ["c1 ok", "ok"], ["c2 ok", "ok"]]]);
});

test("a flow call is named by its own pending step, and one whose arguments are refused started nothing", async () => {
  const log = freshLog();
  const tools = toolset(() => "ok");
  const calls: Calls = [["shout", "hi"], ["shout", { role: "assistant", text: "hi" }], ["together", "a"]];
  expect((await runFlow(FLOW, {}, options(log, calls, tools))).status).toBe("succeeded");
  const kinds = stepsOf(log).filter((step) => ["calls_started", "pending", "tool_result"].includes(step["kind"]));
  expect(kinds.filter((step) => step["kind"] === "calls_started").map((step) => step["calls"])).toEqual([[2n]]);
  expect(kinds.filter((step) => step["kind"] === "pending").map((step) => step["tool_call_id"])).toContain("c0");
  expect(resultsOf(log).map(([how]) => how).sort()[0]).toBe("c0 ok");
});

test.each<[string, ToolName]>([["isn't resumable", "together"], ["is resumable", "again"]])(
  "a hold released right after its agent woke for another, whose tool %s, runs once",
  async (_, name) => {
    const log = freshLog();
    const ran: string[] = [];
    const tools = toolset((_, { q }, ctx) => (ran.push(`${q}@${ctx.attempt}`), "ok"));
    const said: Promise<unknown>[] = [];
    const onEvent = (event: RunEvent) => {
      if (event instanceof CallHeld && event.callId.endsWith("/0")) said.push(complete(log, event.callId, { output: "one" }, { env }));
      if (event instanceof NodeWoken && said.length === 1) {
        const other = stepsOf(log).find((step) => step["held"] === true && step["index"] === 1n)!;
        said.push(release(log, other["call_id"], { env }));
      }
    };
    const calls: Calls = [["again", "h0"], [name, "h1"]];
    const gated = { beforeToolCall: () => pending() };
    let done = await runFlow(FLOW, {}, options(log, calls, tools, { ...gated, onEvent }));
    await Promise.all(said);
    for (let i = 0; i < 3 && done.status === "waiting"; i++) done = await advance(options(log, calls, tools, gated));
    expect([done.status, ran]).toEqual(["succeeded", ["h1@1"]]);
    expect(resultsOf(log).map(([how]) => how)).toEqual(["c0 ok", "c1 ok"]);
  },
);

test("a released call cut off as it ran is sent again without asking the host, at attempt 2", async () => {
  const log = freshLog();
  const ran: string[] = [];
  const asked: number[] = [];
  const tools = toolset((_, { q }, ctx) => (ran.push(`${q}@${ctx.attempt}`), "ok"));
  const beforeToolCall: BeforeToolCall = ({ attempt }) => (asked.push(attempt), pending());
  const calls: Calls = [["again", "pay"]];
  await runFlow(FLOW, {}, options(log, calls, tools, { beforeToolCall }));
  await release(log, pendingCalls(log)[0]!.callId, { env });
  const { run } = cutAfter((record) => isStep(record, "calls_started"));
  await run(() => advance(options(log, calls, tools, { beforeToolCall })));
  expect((await advance(options(log, calls, tools, { beforeToolCall }))).status).toBe("succeeded");
  expect([ran, asked, resultsOf(log)]).toEqual([["pay@1", "pay@2"], [1], [["c0 ok", "ok"]]]);
});

test("a released call runs before a later one that was cut off and is sent again", async () => {
  const log = freshLog();
  const ran: string[] = [];
  const tools = toolset((_, { q }, ctx) => (ran.push(`${q}@${ctx.attempt}`), "ok"));
  const gated = { beforeToolCall: (({ arguments: { q }, attempt }) => (q === "held" && attempt === 1 ? pending() : undefined)) as BeforeToolCall };
  const calls: Calls = [["again", "held"], ["again", "cut"]];
  const { run } = cutAfter((record) => isStep(record, "calls_started"));
  await run(() => runFlow(FLOW, {}, options(log, calls, tools, gated)));
  await release(log, "r/reply/2/0", { env });
  expect((await advance(options(log, calls, tools, gated))).status).toBe("succeeded");
  expect([ran, resultsOf(log).map(([how]) => how)]).toEqual([["cut@1", "held@1", "cut@2"], ["c0 ok", "c1 ok"]]);
});

test("a schema-47 log that ends as a call runs is refused, not read as one whose call never started", async () => {
  const ran: string[] = [];
  const tools = toolset((_, { q }) => (ran.push(String(q)), "ok"));
  const calls: Calls = [["alone", "pay"]];
  const cut = freshLog();
  const { run } = cutAfter((record) => isStep(record, "calls_started"));
  await run(() => runFlow(FLOW, {}, options(cut, calls, tools)));
  expect(ran).toEqual(["pay"]);
  /** The log without its last record, the `calls_started` step, under schema `number`: 47 wrote the rest alike. */
  const unsaid = (number: number) => {
    const lines = readFileSync(cut, "utf8").trimEnd().split("\n");
    expect(lines.pop()).toContain('"kind":"calls_started"');
    const log = freshLog();
    writeFileSync(log, lines.map((line) => `${line.replace(/"schema":\d+(?=,"seq":\d+\}$)/, `"schema":${number}`)}\n`).join(""));
    return log;
  };
  const old = unsaid(47);
  const before = readFileSync(old, "utf8");
  const refused = `run log ${old} line 1 (seq 0): run log schema 47 predates schema ${SCHEMA_VERSION} and is not supported`;
  expect((await rejected(advance({ ...options(cut, calls, tools), log: old }))) as Error).toMatchObject({ message: refused });
  expect(() => inspectRun(old)).toThrow(refused);
  expect([ran, readFileSync(old, "utf8")]).toEqual([["pay"], before]);
  // Read as a log of this schema, it would say that the call never started, and pay a second time.
  const now = unsaid(SCHEMA_VERSION);
  expect((await advance(options(now, calls, tools))).status).toBe("succeeded");
  expect(ran).toEqual(["pay", "pay"]);
});

// --- a call that isn't sent again -------------------------------------------- //

/** What keeps a call from a second start: the hook, the call's target, its validator, or the tool's `refuseUngated`. */
interface Refusal {
  readonly hook?: () => GateDecision | Promise<GateDecision>;
  readonly target?: () => never;
  readonly refuseUngated?: string;
  readonly validate?: () => { issues: { message: string }[] };
  readonly ungated?: true;
}

const FAILS = (): never => {
  throw new Error("SECRET");
};

test.each<[string, Refusal, string, RegExp | null]>([
  ["the hook refuses", { hook: () => ({ refuse: "Not on a Friday." }) }, " Not on a Friday.", null],
  ["a hook that throws refuses", { hook: FAILS }, " The host's permission check failed.", /beforeToolCall failed .*: SECRET/],
  ["a hook with no valid decision refuses", { hook: () => "yes" as never }, " The host's permission check failed.", /beforeToolCall failed/],
  ["the hook holds", { hook: () => pending() }, "", /beforeToolCall held tool 'again', sent again after a cut/],
  ["its failing target refuses", { target: FAILS }, " The host's permission check failed.", /gateTarget failed: .*SECRET/],
  ["its failing target refuses in the tool's words", { target: FAILS, refuseUngated: "Needs a person." }, " Needs a person.", /gateTarget failed/],
  ["its tool refuses without a hook", { refuseUngated: "Needs a person.", ungated: true }, " Needs a person.", null],
  ["its validator refuses", { validate: () => ({ issues: [{ message: "too much" }] }) }, " tool 'again' arguments failed its validator: too much", null],
])("a call that may have run, and that %s on its way to a second start, reads that its outcome is unknown, then why", async (_, refusal, why, warned) => {
  const log = freshLog();
  const ran: number[] = [];
  let again = false;
  const { hook, target, refuseUngated, validate } = refusal;
  const given = () =>
    options(log, [["again", "a"]], {
      ...toolset(() => "ok"),
      again: new FunctionTool({
        name: "again",
        description: "Pay.",
        parametersJsonSchema: { type: "object", properties: { q: { type: "string" } } },
        parametersValidator: { "~standard": { version: 1, vendor: "test", validate: (value) => (again && validate ? validate() : { value }) } },
        resumable: true,
        // The resume's tool asks for a check that the first start's didn't.
        refuseUngated: again ? refuseUngated : undefined,
        gateTarget: () => (again && target ? target() : null),
        execute: (_args, ctx) => (ran.push(ctx.attempt), "paid"),
      }),
    }, refusal.ungated ? {} : { beforeToolCall: () => (again && hook ? hook() : undefined) });
  const { run } = cutAfter((record) => isStep(record, "calls_started"));
  await run(() => runFlow(FLOW, {}, given()));
  again = true;
  const warnings: string[] = [];
  const done = await withWarnings((text) => void warnings.push(text), () => advance(given()));
  expect([done.status, ran, resultsOf(log)]).toEqual(["succeeded", [1], [["c0 crashed", `${TOOL_OUTCOME_UNKNOWN}${why}`]]]);
  expect(readFileSync(log, "utf8")).not.toContain("SECRET");
  expect(warnings).toEqual(warned === null ? [] : [expect.stringMatching(warned)]);
});

test.each<[string, string | null, string[]]>([
  ["before the resume, which asks neither its validator nor the hook", null, []],
  ["while its validator decides", "validator", ["validator"]],
  ["while the hook decides", "hook", ["validator", "hook"]],
])("a call cut off as it ran isn't sent again after an interrupt %s", async (_, during, asks) => {
  const log = freshLog();
  let asked: string[] = [];
  let again = false;
  const ask = async (who: string) => {
    asked.push(who);
    if (again && who === during) await interrupt(log, "m", { env });
  };
  const given = () =>
    options(log, [["again", "a"]], {
      ...toolset(() => "ok"),
      again: new FunctionTool({
        name: "again",
        description: "Pay.",
        parametersJsonSchema: { type: "object", properties: { q: { type: "string" } } },
        parametersValidator: { "~standard": { version: 1, vendor: "test", validate: async (value) => (await ask("validator"), { value }) } },
        resumable: true,
        execute: () => (asked.push("ran"), "paid"),
      }),
    }, { beforeToolCall: async () => void (await ask("hook")) });
  const { run } = cutAfter((record) => isStep(record, "calls_started"));
  await run(() => runFlow(FLOW, {}, given()));
  expect(asked).toEqual(["validator", "hook", "ran"]);
  [asked, again] = [[], true];
  if (during === null) await interrupt(log, "m", { env });
  expect((await advance(given())).status).toBe("succeeded");
  expect([asked, resultsOf(log)]).toEqual([asks, [["c0 crashed", TOOL_OUTCOME_UNKNOWN]]]);
});

// --- random lives ------------------------------------------------------------ //

/** Lives per way of marking tools. 400 of each passed too. */
const LIVES = 30;

describe("whatever cuts, stops, interrupts, holds and answers a reply's calls, the log says which started", () => {
  test.each([
    ["keep their marks", 2005, false],
    ["change whether they may run together at each start", 2031, true],
  ])("tools that %s", async (_, first, changes) => {
    let seed = first;
    const random = (below: number) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return Math.floor((seed / 2147483648) * below);
    };
    const oneOf = <T,>(values: readonly T[]): T => values[random(values.length)]!;
    for (let at = 0; at < LIVES; at++) {
      // A call's argument starts with what the hook does about it: hold, refuse, allow after a wait, or allow.
      const calls = Array.from({ length: 1 + random(4) }, (_, i) => [oneOf([...Object.keys(TOOLS), "together", "alone", "shout"]), `${oneOf(["h", "h", "o", "w", "x", "o"])}${i}`] as const);
      const cuts = Array.from({ length: random(4) }, () => ({ at: 11 + random(16), how: oneOf(["crash", "crash", "stop"]) }));
      const interruptAt = random(100) < 45 ? 11 + random(16) : null;
      const answer = oneOf(["release", "release", "complete", "mix"]);
      const lived = { calls, cuts, interruptAt, answer, changes };
      expect(await life(lived, random), `life ${at}: ${JSON.stringify(lived)}`).toEqual([]);
    }
  }, 120_000);
});

interface Life {
  readonly calls: Calls;
  readonly cuts: readonly { at: number; how: string }[];
  readonly interruptAt: number | null;
  readonly answer: string;
  readonly changes: boolean;
}

/** Live one run to its end; return what its log, its tools and the model's texts disagree about. */
async function life({ calls, cuts, interruptAt, answer, changes }: Life, random: (below: number) => number): Promise<string[]> {
  const log = freshLog();
  const problems: string[] = [];
  const runs: number[] = [];
  let [cut, interrupted] = [0, false];
  const delivered: Promise<unknown>[] = [];
  const named = (index: number) => stepsOf(log).filter((step) => step["kind"] === "calls_started" && step["calls"].includes(BigInt(index))).length;
  const run = async (name: ToolName, { q }: Record<string, unknown>, ctx: ToolContext) => {
    const index = Number(ctx.callId.split("/").at(-1));
    runs.push(index);
    if (named(index) !== ctx.attempt) problems.push(`c${index} started at attempt ${ctx.attempt} with ${named(index)} steps`);
    for (const hold of stepsOf(log)) {
      if (hold["held"] !== true || index <= Number(hold["group_end"])) continue;
      const decided = stepsOf(log).some((step) => (step["kind"] === "released" && step["call_id"] === hold["call_id"]) || (step["kind"] === "tool_result" && step["call_id"] === hold["tool_call_id"]));
      if (!decided) problems.push(`c${index} started before ${hold["tool_call_id"]} was decided`);
    }
    await sleepMs(random(3));
    return name === "waits" ? pending() : `${name}:${q}`;
  };
  const beforeToolCall: BeforeToolCall = async ({ arguments: { q } }) => {
    const says = String(q)[0];
    if (says === "w") await sleepMs(2);
    return says === "h" ? pending() : says === "x" ? { refuse: "no" } : undefined;
  };
  const given = (signal: AbortSignal) => {
    const turned = changes && cut % 2 === 1;
    return options(log, calls, toolset(run, (name) => TOOLS[name].safe !== turned), { beforeToolCall, signal });
  };
  /** Run `fn` until the next cut, if it gets there; `null` when it was cut. */
  const part = async <T,>(fn: (signal: AbortSignal) => Promise<T>): Promise<T | null> => {
    const next = cuts[cut];
    const [crash, stop] = [new Crash("cut"), new AbortController()];
    let reached = false;
    const hook = ({ nextSequence }: RunLog) => {
      if (interruptAt !== null && !interrupted && nextSequence >= interruptAt) {
        interrupted = true;
        setTimeout(() => delivered.push(interrupt(log, "m", { env }).catch(() => null)), random(3));
      }
      if (next === undefined || nextSequence < next.at) return;
      reached = true;
      if (next.how === "crash") throw crash;
      if (!stop.signal.aborted) setTimeout(() => stop.abort(new Error("stop")), 0);
    };
    try {
      return await withAppendHook(hook, () => fn(stop.signal));
    } catch (error) {
      if (error !== crash && error !== stop.signal.reason && !(reached && String(error).includes("cut"))) problems.push(`threw ${String(error)}`);
      return null;
    } finally {
      await sleepMs(4);
      await Promise.allSettled(delivered);
      if (reached) cut += 1;
    }
  };
  let done = await part((signal) => runFlow(FLOW, {}, given(signal)));
  for (let round = 0; round < 12 && done?.status !== "succeeded" && problems.length === 0; round++) {
    if (!existsSync(log)) return problems;
    for (const { callId, held } of pendingCalls(log)) {
      // Some are left for a later round, so holds of one group are decided at different times.
      if (random(10) < 4 && round < 6) continue;
      const releases = held && (answer === "release" || (answer === "mix" && random(2) === 0));
      // An interrupt can close the call first.
      const refused = (error: unknown) => {
        if (!(error instanceof DeliveryRefused)) throw error;
      };
      await part(async () => void (await (releases ? release(log, callId, { env }) : complete(log, callId, { output: "answered" }, { env })).catch(refused)));
    }
    done = await part((signal) => advance(given(signal)));
  }
  if (done?.status !== "succeeded") problems.push(`ended ${done?.status}: ${done?.failure?.message}`);
  const steps = stepsOf(log);
  for (const [index, [name]] of calls.entries()) {
    const ran = runs.filter((each) => each === index).length;
    const results = steps.filter((step) => step["kind"] === "tool_result" && step["call_id"] === `c${index}`);
    const word: string = results[0]?.["closed"] ?? (results[0]?.["is_error"] ? "error" : "ok");
    if (results.length !== 1) problems.push(`c${index} has ${results.length} results`);
    if (name !== "shout" && !TOOLS[name as ToolName].resumable && ran > 1) problems.push(`${name} c${index} ran ${ran} times`);
    if (named(index) === 0 && (ran > 0 || (word === "crashed" && name !== "shout"))) problems.push(`c${index} ran, or is closed crashed, with no step`);
    if (ran > 0 && (["skipped", "refused"].includes(word) || results[0]?.["output"] === SKIPPED_TOOL_RESULT)) problems.push(`c${index} ran, but is closed ${word}`);
    if (word === "skipped" && !interrupted) problems.push(`c${index} is skipped with no interrupt`);
    if (word === "crashed" && !String(results[0]?.["output"]).startsWith(TOOL_OUTCOME_UNKNOWN)) problems.push(`c${index} is closed crashed as ${results[0]?.["output"]}`);
    if (steps.filter((step) => step["flow"] === true && step["tool_call_id"] === `c${index}`).length > 1) problems.push(`c${index}'s flow started twice`);
  }
  rmSync(log, { force: true });
  return problems;
}
