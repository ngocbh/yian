/**
 * Background tool calls as a host sees them: the checks a run makes of them before it starts, and
 * the calls `src/run.ts` hosts. This process's owner adopts a call that moved and sends its end to
 * the agent's steer inbox as a note signed by the call's label. Runs use the shared chat loop on
 * temp logs, with scripted models.
 */

import { afterAll, afterEach, describe, expect, spyOn, test } from "bun:test";
import { chmodSync, copyFileSync, existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { loadFlow } from "../src/compose/loader.ts";
import { withEnv } from "../src/defaults.ts";
import { reprText } from "../src/diagnostics.ts";
import { NodeSucceeded, type RunEvent, ToolCallStarted } from "../src/events.ts";
import type { ChatModel } from "../src/llm/events.ts";
import { labelRefusal } from "../src/labels.ts";
import { type ScriptedReply, ScriptedModel } from "../src/llm/testing.ts";
import { ApiKeyCredentials, ConnectionStore } from "../src/llm_clients/auth/index.ts";
import { toolLimitText } from "../src/nodes/agent/results.ts";
import { isLocked, lockFile, virtualScheduler, withWarnings } from "../src/platform.ts";
import { isActionMessage } from "../src/nodes/base.ts";
import {
  advance,
  backgroundCalls,
  type BackgroundRunOptions,
  cancel,
  cancelBackground,
  close,
  complete,
  disposeBackground,
  holdNotes,
  inspectRun,
  interrupt,
  loadRecordedFlow,
  type NoteEvent,
  type OwedNote,
  owedNotes,
  pendingCalls,
  release,
  replayRunLog,
  runFlow,
  type RunStatus,
  send,
  withdraw,
} from "../src/run.ts";
import { leasePath } from "../src/runtime/background_lease.ts";
import { type DeliveryOp, prepareDelivery } from "../src/runtime/engine.ts";
import {
  BackgroundAttachedRecord,
  BackgroundCancelledRecord,
  BackgroundSettledRecord,
  InboxWithdrawnRecord,
  InterruptedRecord,
  JsonlRunLog,
  NodeStepRecord,
  PoolCommitRecord,
  readRunLog,
  type RunLog,
} from "../src/runtime/log.ts";
import { commitPrepared, DeliveryRefused, type PreparedTransition } from "../src/runtime/state.ts";
import { type BackgroundClaim, pending, type ToolContext } from "../src/tools/context.ts";
import { ReportedToolError } from "../src/tools/errors.ts";
import { FunctionTool, tool } from "../src/tools/function_tools.ts";
import type { BeforeToolCall, GatedCall } from "../src/tools/gate.ts";
import { mcpServer } from "../src/tools/mcp.ts";
import { type ToolEntry, toolGroups } from "../src/tools/registry.ts";
import { YianTypeError } from "../src/typesys/errors.ts";
import type { JsonObject } from "../src/typesys/json.ts";
import {
  type BackgroundCancelled,
  BackgroundDetached,
  type BackgroundOptions,
  BackgroundTimedOut,
  DEFAULT_PEOPLE,
  isBackgroundCancelled,
  labelStem,
  toolLabelRefusal,
} from "../src/tools/background.ts";
import { withAppendHook } from "./helpers/append_hook.ts";
import {
  backgroundOfLog,
  callOf,
  chat,
  chatLoop,
  freshLog,
  handleOf,
  replayLog,
  resultOf,
  sendsOf,
  settled,
  settleTicks,
  slowTool,
  spawnChild,
  stepsOf,
  resultText,
  toolResultText,
  until,
  withChat,
  yieldOf,
} from "./helpers/background_flows.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { callReply, rejected, serving, textReply, userText } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-background-host-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
// No test leaves a call running into the next.
afterEach(() => disposeBackground());

const env = hostEnv(dir);
const model = new ScriptedModel([], { provider: "openai", model: "test-model" });

test("background_tools needs a run log", async () => {
  const flow = await loadFlow(chatLoop());
  await expect(runFlow(flow, {}, { env, tools: { build: slowTool().tool }, models: serving(model) })).rejects.toThrow(
    "background_tools needs a run log",
  );
  // Before any tool module starts: this one's import would fail the run otherwise.
  writeFileSync(join(dir, "broken.ts"), 'throw new Error("boom");\n');
  const text = chatLoop({ tools: ["build", "broken"] }).replace("nodes:\n", "uses:\n  broken: ./broken.ts\nnodes:\n");
  const modules = await loadFlow(text, { searchPaths: [dir] });
  await expect(runFlow(modules, {}, { env, tools: { build: slowTool().tool }, models: serving(model) })).rejects.toThrow(
    "node 'loop/chat': background_tools needs a run log; pass runFlow a log",
  );
  // An agent that runs every call to its end needs none.
  const plain = await loadFlow(chatLoop({ background: false }));
  const result = await runFlow(plain, {}, { env, tools: { build: slowTool().tool }, models: serving(model) });
  expect(result.status).toBe("waiting");
});

test("a label that reads as a person, or a reserved stem, refuses the run at start", async () => {
  const flow = await loadFlow(chatLoop());
  const log = freshLog();
  const options = { env, log, tools: { build: slowTool().tool }, models: serving(model) };
  await expect(runFlow(flow, {}, { ...options, background: { people: ["Build"] } })).rejects.toThrow(
    "tool `build`'s label `build` reads as 'Build', one of the people",
  );
  const shell = slowTool({ label: "shell" }).tool;
  await expect(
    runFlow(flow, {}, { ...options, log: freshLog(), tools: { build: shell }, background: { reserved: { shell: ["terminal_run"] } } }),
  ).rejects.toThrow("label stem `shell` is reserved for terminal_run");
  expect(existsSync(log)).toBe(false); // refused before the run start
  // The tool a reserved stem is for may take it, and a tool that declares no background is never checked.
  const allowed = { reserved: { shell: ["build"] }, people: ["Build"] };
  await expect(runFlow(flow, {}, { ...options, tools: { build: shell }, background: allowed })).resolves.toMatchObject({
    status: "waiting",
  });
  const plain = { build: slowTool(null).tool };
  await expect(
    runFlow(flow, {}, { ...options, log: freshLog(), tools: plain, background: { people: ["Build"] } }),
  ).resolves.toMatchObject({ status: "waiting" });
});

test("a resume checks the labels with its own people, before it appends", async () => {
  const flow = await loadFlow(chatLoop());
  const log = freshLog();
  const tools = { build: slowTool().tool };
  await runFlow(flow, {}, { env, log, tools, models: serving(model) });
  await send(log, "m", userText("go"), { env });
  const before = statSync(log).size;
  await expect(advance({ log, env, tools, models: serving(model), background: { people: ["Build"] } })).rejects.toThrow(
    "tool `build`'s label `build` reads as 'Build', one of the people",
  );
  expect(statSync(log).size).toBe(before);
});

test("background options are checked", async () => {
  const flow = await loadFlow(chatLoop());
  const options = { env, log: freshLog(), tools: { build: slowTool().tool }, models: serving(model) };
  for (const people of ["Ada", new Set(["Ada"]), [""], ["Ada", 1], ["Ada", null], [, "Ada"], Array(1)]) {
    const error = await rejected(runFlow(flow, {}, { ...options, background: { people } as never }));
    expect(error).toEqual(new YianTypeError("background.people must be a list of names"));
  }
  await expect(runFlow(flow, {}, { ...options, background: { later: true } as never })).rejects.toThrow(
    "background has an unknown option 'later'",
  );
  await expect(runFlow(flow, {}, { ...options, background: { reserved: { shell: "run" } } as never })).rejects.toThrow(
    "background.reserved['shell'] must be a list of tool names",
  );
  await expect(runFlow(flow, {}, { ...options, background: { reserved: { shell: [, "run"] } } as never })).rejects.toThrow(
    "background.reserved['shell'] must be a list of tool names",
  );
  await expect(runFlow(flow, {}, { ...options, background: { onNote: "later" } as never })).rejects.toThrow(
    "background.onNote must be a function or null",
  );
  await expect(runFlow(flow, {}, { ...options, background: { signers: ["build 1"] } as never })).rejects.toThrow(
    "background.signers must be a function or null",
  );
});

test("a person may have a name no label may, and no label reads as it", async () => {
  // Names `labelRefusal` refuses: a Persian one holds U+200C, and an emoji U+FE0F.
  const people = ["Yian", "Via Smith", "Paul R2", "\u0639\u0644\u06cc\u200c\u0631\u0636\u0627", "Bo \u2764\ufe0f", "ada ", "Minh  Tran"];
  for (const name of people) expect([name, labelRefusal(name)?.code]).not.toEqual([name, undefined]);
  const flow = await loadFlow(chatLoop());
  const start = (label: string, log = freshLog()) =>
    runFlow(flow, {}, { env, log, tools: { build: slowTool({ label }).tool }, models: serving(model), background: { people } });
  for (const [label, person] of [["Ada", "ada "], ["minh_tran", "Minh  Tran"], ["bo \u2764", "Bo \u2764\ufe0f"], ["\u0639\u0644\u06cc\u0631\u0636\u0627", people[3]]]) {
    await expect(start(label!)).rejects.toThrow(`tool \`build\`'s label \`${label}\` reads as ${reprText(person!)}, one of the people`);
  }
  const log = freshLog();
  expect((await start("build", log)).status).toBe("waiting");
  // A resume takes them too, whatever people the run started with.
  await send(log, "m", userText("go"), { env });
  const resumed = { log, env, tools: { build: slowTool({ label: "build" }).tool }, models: serving(new ScriptedModel([textReply("hi")], CONFIG)) };
  expect((await advance({ ...resumed, background: { people: [...people, "The User."] } })).status).toBe("waiting");
});

test("labels: a stem, and the default people", () => {
  expect([labelStem("shell 3"), labelStem("build"), labelStem("shell 3a")]).toEqual(["shell", "build", "shell 3a"]);
  const labels = { people: DEFAULT_PEOPLE, reserved: {} };
  expect(toolLabelRefusal("The User", "t", labels)).toContain("reads as 'the user'");
  expect(toolLabelRefusal("the user 2", "t", labels)).toContain("reads as 'the user'");
  expect(toolLabelRefusal("yian", "t", labels)).toContain("is reserved: nothing is signed yian or office");
  expect(toolLabelRefusal("build", "t", labels)).toBeNull();
});

// --- the calls a run hosts ---------------------------------------------------- //

const CONFIG = { provider: "openai", model: "test-model" };

/** The seq of the log's first `calls_started` step, or `Infinity` while there is none. */
function startedSeq(log: string): number {
  const started = readRunLog(log).find(({ record }) => record instanceof NodeStepRecord && record.step["kind"] === "calls_started");
  return started?.seq ?? Infinity;
}

/** A copy of `log` that ends after its first `records` records, as a crash there leaves it. */
function cutCopy(log: string, records: number): string {
  const copy = join(mkdtempSync(join(dirname(log), "cut-")), "run.jsonl");
  const lines = readFileSync(log, "utf8").split("\n");
  writeFileSync(copy, `${lines.slice(0, records).join("\n")}\n`);
  return copy;
}

/** Labels that read as a name under the host's options only by their words and numbers alone, each with why. */
const READS_AS: [label: string, background: BackgroundRunOptions, why: string][] = [
  ["the_user", {}, "label `the_user` reads as 'the user', one of the people"],
  ["office.", {}, "label `office.` is reserved: nothing is signed yian or office"],
  ["minh-tran", { people: ["minh", "Minh Tran"] }, "label `minh-tran` reads as 'Minh Tran', one of the people"],
  ["User 2", { people: ["user2"] }, "label `User 2` reads as 'user2', one of the people"],
  ["shell-job", { reserved: { "shell job": ["terminal_run"] } }, "label stem `shell-job` reads as `shell job`, which is reserved for terminal_run"],
];
test.each(READS_AS)("a tool labelled `%s` refuses a start, and a resume of a run whose log records it: that run is only viewed, or cancelled", async (label, background, why) => {
  const flow = await loadFlow(chatLoop());
  const options = { env, tools: { build: slowTool({ label }).tool }, models: serving(model), background };
  const fresh = freshLog();
  await expect(runFlow(flow, {}, { ...options, log: fresh })).rejects.toThrow(`tool \`build\`'s ${why}`);
  expect(existsSync(fresh)).toBe(false);

  const log = freshLog();
  await runFlow(flow, {}, { ...options, log, tools: { build: slowTool({ label: "placeholder" }).tool } });
  writeFileSync(log, readFileSync(log, "utf8").replaceAll("placeholder", label));
  await send(log, "m", userText("go"), { env });
  const before = readFileSync(log, "utf8");
  await expect(advance({ ...options, log })).rejects.toThrow(`tool \`build\`'s ${why}`);
  expect(readFileSync(log, "utf8")).toBe(before);
  expect(inspectRun(log).status).toBe("waiting");
  await cancel(log);
  expect(inspectRun(log).status).toBe("cancelled");
});

test("a call open under a label refused since keeps it and can end, though its run is refused a resume", async () => {
  const build = slowTool({ wait: 0, label: "minh-tran" });
  const replies = [callReply(["build", {}, "c1"]), textReply("started")];
  const { log, env, drive } = await chat(chatLoop(), { tools: { build: build.tool }, models: serving(new ScriptedModel(replies, CONFIG)) }, "go");
  await send(log, "m", userText("go on"), { env });
  const why = "tool `build`'s label `minh-tran` reads as 'Minh Tran', one of the people";
  await expect(advance({ ...drive, background: { people: ["Minh Tran"] } })).rejects.toThrow(why);
  const [call] = backgroundCalls(log);
  expect(call).toMatchObject({ label: "minh-tran 1", state: "open" });
  build.finish("exit 0");
  await until(() => settled(log, call!.handle));
  expect(sendsOf(log).at(-1)).toMatchObject({ value: { author: "minh-tran 1" }, background: { outcome: "done", result: "exit 0" } });
});

test("a label only a hook names that reads as a person falls back to its tool's", async () => {
  const build = slowTool({ wait: 0, onYield: () => ({ label: "the_user" }) });
  const replies = [callReply(["build", {}, "c1"]), textReply("started")];
  const warned: string[] = [];
  const { log } = await withWarnings(
    (message) => void warned.push(message),
    () => chat(chatLoop(), { tools: { build: build.tool }, models: serving(new ScriptedModel(replies, CONFIG)) }, "go"),
  );
  expect(backgroundCalls(log).map((call) => call.label)).toEqual(["build 1"]);
  expect(warned).toEqual(["tool `build`'s label `the_user 1`, whose stem `the_user` reads as 'the user', one of the people, so it is signed `build 1`"]);
});

test("an open call keeps its label beside a child's that reads as it, and can end; the next call avoids both", async () => {
  const build = slowTool({ wait: 0 });
  const first = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log, env, drive } = await chat(chatLoop(), { tools: { build: build.tool }, models: serving(first) }, "go");
  await send(log, "m", userText("go on"), { env });
  const second = new ScriptedModel([callReply(["build", {}, "c2"]), textReply("started")], CONFIG);
  const signers = () => ["build-1", "Build_2."];
  expect((await advance({ ...drive, models: serving(second), background: { signers } })).status).toBe("waiting");
  const calls = backgroundCalls(log);
  expect(calls.map((call) => call.label)).toEqual(["build 1", "build 3"]);
  build.finish("exit 0"); // the oldest
  await until(() => settled(log, calls[0]!.handle));
  expect(sendsOf(log).at(-1)).toMatchObject({ value: { author: "build 1" }, background: { handle: calls[0]!.handle, outcome: "done" } });
});

test("a resumed run whose call a hook labelled with a very long number numbers its next call past it", async () => {
  for (const number of ["9007199254740993", "123456789012345678901234567890"]) {
    const labels = [`build ${number}`];
    const build = slowTool({ wait: 0, onYield: () => ({ label: labels.shift() }) });
    const first = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
    const { log, env, drive } = await chat(chatLoop(), { tools: { build: build.tool }, models: serving(first) }, "go");
    await disposeBackground(log);
    await send(log, "m", userText("go on"), { env });
    const second = new ScriptedModel([callReply(["build", {}, "c2"]), textReply("started")], CONFIG);
    expect((await advance({ ...drive, models: serving(second) })).status).toBe("waiting");
    expect(backgroundCalls(log).at(-1)!.label).toBe(`build ${BigInt(number) + 1n}`);
    await disposeBackground(log);
  }
});

test("a run's moved call is adopted by this process, and its end note reaches the agent's inbox", async () => {
  const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log, result } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model), scheduler }, "go");
  expect(result.status).toBe("waiting");
  const handle = yieldOf(stepsOf(log, "loop#0/chat"), "c1")!["handle"] as string;
  build.finish("exit 0");
  await until(() => settled(log, handle));
  expect(sendsOf(log).at(-1)).toMatchObject({
    key: `background:${handle}:end`,
    value: { author: "build 1" },
    by: { kind: "tool", name: "build", node: "loop#0/chat" },
    background: { handle, outcome: "done", result: "exit 0" },
  });
  expect(build.calls[0]!.ctx.signal.aborted).toBe(false); // its own end aborts nothing
});

test("signers that throw, or give no list, are a host's bug: the claim warns, avoids none, and the run goes on", async () => {
  const broken = [
    [() => { throw new Error("host bug"); }, "a host's background.signers threw (host bug)"],
    [() => new Set(["build 1"]), "a host's background.signers must give a list of labels, got Set"],
    [() => [, "build 1"], "a host's background.signers must give a list of labels, got Array"],
  ] as const;
  for (const [signers, why] of broken) {
    const build = slowTool({ wait: 0 });
    const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("heard")], CONFIG);
    const warned: string[] = [];
    const options = { tools: { build: build.tool }, models: serving(model), background: { signers: signers as () => string[] } };
    const { log, drive, result } = await withWarnings(
      (message) => void warned.push(message),
      () => chat(chatLoop({ times: 3 }), options, "go"),
    );
    expect(result.status).toBe("waiting");
    const handle = yieldOf(stepsOf(log, "loop#0/chat"), "c1")!["handle"] as string;
    expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ label: "build 1" });
    expect(warned).toEqual([`${why}, so the call's label avoids no signer's`]);
    // The run resumes: the end note's turn runs.
    build.finish("exit 0");
    await until(() => settled(log, handle));
    expect((await advance(drive)).status).toBe("waiting");
    expect(model.requests).toHaveLength(3);
  }
});

test("a yield the log refuses gives its label back, so a resume in this process numbers from 1", async () => {
  // As the crash sweep cuts: the cut run and its resume share this process's owner of the log.
  const flow = await loadFlow(chatLoop({ times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const build = slowTool({ wait: 0 }, {}, { resumable: true });
  const first = { env, log, tools: { build: build.tool }, models: serving(new ScriptedModel([callReply(["build", {}, "c1"])], CONFIG)) };
  // After the call started: the yield's append is refused.
  const cut = (runLog: RunLog) => {
    if (runLog.nextSequence > startedSeq(log)) throw new Error("cut");
  };
  await withAppendHook(cut, async () => {
    await runFlow(flow, {}, first);
    await send(log, "m", userText("go"), { env });
    await expect(advance(first)).rejects.toThrow("cut");
  });
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toBeUndefined();
  await advance({ log, env, tools: { build: build.tool }, models: serving(new ScriptedModel([textReply("started")], CONFIG)) });
  // Sent again at attempt 2, and moved again.
  expect(build.calls.map((call) => call.ctx.attempt)).toEqual([1, 2]);
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ label: "build 1" });
});

test("an agent whose steer inbox can't hold a Message runs its calls to their end, with one warning", async () => {
  // A def's agent reads its `Inbox(Any)` input as its steer inbox, given the run's `Inbox(str)`.
  const flow = await loadFlow(`
id: through-a-def
name: through_a_def
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(str)
defs:
  turn:
    input:
      m: !Inbox(Any)
    nodes:
      chat:
        kind: agent
        prompt: build it
        tools: [build]
        steer_inbox: \${input.m}
        background_tools: true
        output: !str
    output: \${chat.output}
nodes:
  step: {kind: call, call: turn, input: {m: "\${input.m}"}}
output: \${step.output}
`);
  const log = freshLog();
  const build = slowTool({ wait: 0 }, {}, { endsAtOnce: true });
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["build", {}, "c2"]), textReply("built it")], CONFIG);
  const warned: string[] = [];
  const options = { env: hostEnv(dirname(log)), log, tools: { build: build.tool }, models: serving(model) };
  const result = await withWarnings((message) => void warned.push(message), () => runFlow(flow, {}, options));
  expect(result.output).toBe("built it");
  expect(build.calls.map((call) => call.ctx.background)).toEqual([null, null]);
  expect(warned).toEqual(["calls on steer inbox 'm' run to their end: its events can't be a Message, which a background call's notes are"]);
});

test("a waiting run lists its open background calls, and onNote fires once the note lands", async () => {
  const build = slowTool({ wait: 0 });
  const notes: NoteEvent[] = [];
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("it built")], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), background: { onNote: (note: NoteEvent) => void notes.push(note) } };
  const { log, drive, result } = await chat(chatLoop({ times: 2 }), options, "go");
  const handle = handleOf(log, "c1");
  expect(result.background).toEqual([
    {
      handle,
      inbox: "m",
      tool: "build",
      label: "build 1",
      node: "loop#0/chat",
      owner: yieldOf(stepsOf(log, "loop#0/chat"), "c1")!["owner"] as string,
      startedAt: callOf(log, handle)!.startedAt,
      state: "open",
      outcome: null,
      delivered: null,
      live: true,
    },
  ]);
  build.finish("exit 0");
  await until(() => notes.length === 1);
  expect(notes).toEqual([{ log, handle, kind: "end", quiet: false, seq: sendsOf(log).at(-1)!.seq, outcome: "done" }]);
  const next = await advance(drive);
  expect([next.status, next.background]).toEqual(["succeeded", []]);
  expect(model.requests[2]!.messages.at(-1)!.text()).toContain("build 1 (handle `");
});

test("a note's turn is held to the agent's tool-iteration cap, and counts toward the loop's times", async () => {
  const flowText = chatLoop({ times: 2, tools: ["build", "lookup"] }).replace(
    "        background_tools: true\n",
    "        background_tools: true\n        env: {max_tool_iterations: 2}\n",
  );
  const build = slowTool({ wait: 0 });
  const lookup = slowTool(null, {}, { endsAtOnce: true, name: "lookup" });
  const model = new ScriptedModel(
    [
      callReply(["build", {}, "c1"]), textReply("started"), // turn 1
      callReply(["lookup", {}, "l1"]), callReply(["lookup", {}, "l2"]), textReply("it built"), // the note's turn
    ],
    CONFIG,
  );
  const { log, drive } = await chat(flowText, { tools: { build: build.tool, lookup: lookup.tool }, models: serving(model) }, "go");
  build.finish("exit 0");
  await until(() => settled(log, handleOf(log, "c1")));
  const result = await advance(drive);
  expect(lookup.calls).toHaveLength(1); // the second call met the cap
  expect(toolResultText(model.requests[4]!, "l2")).toBe(toolLimitText(2));
  expect(result.status).toBe("succeeded"); // the note's turn was the loop's second, and last
});

test("the run's end cancels a background call still running, and aborts it", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("done")], CONFIG);
  const { log, result } = await chat(chatLoop({ times: 1 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  expect(result.status).toBe("succeeded");
  expect(callOf(log, handleOf(log, "c1"))).toMatchObject({ state: "settled", outcome: "cancelled", delivered: "none" });
  const reason = build.calls[0]!.ctx.signal.reason;
  expect([isBackgroundCancelled(reason), (reason as BackgroundCancelled).why]).toEqual([true, "run_end"]);
  build.finish("late");
  await settleTicks();
  expect(sendsOf(log).filter((sent) => sent.key?.startsWith("background:"))).toEqual([]); // refused ended, dropped
});

test("cancel(log) from this process ends the run and aborts its calls, whatever the YIAN_* values are", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log, env, result } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  expect(result.status).toBe("waiting");
  expect(build.calls[0]!.ctx.signal.aborted).toBe(false);
  await withEnv((name) => (name === "YIAN_AGENT_RETRIES" ? "4" : env(name)), () => cancel(log));
  expect((build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("run_end");
});

test("cancelBackground cancels one, some, or all of the inbox's calls, and the owner aborts them", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["build", {}, "c2"]), textReply("started")], CONFIG);
  const { log, env } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  const [h1, h2] = [handleOf(log, "c1"), handleOf(log, "c2")];
  const { seq, handles } = await cancelBackground(log, "m", { env, handles: [h1] });
  expect(handles).toEqual([h1]);
  expect(readRunLog(log).find((envelope) => envelope.seq === seq)!.record).toMatchObject({ inbox: "m", handles: [h1], by: null, why: "host" });
  expect((build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("host");
  expect(build.calls[1]!.ctx.signal.aborted).toBe(false);
  // A settled call is left out, so nothing is appended.
  expect(await cancelBackground(log, "m", { env, handles: [h1] })).toEqual({ seq: null, handles: [] });
  const by = { kind: "user", name: "Ada" } as const;
  expect((await cancelBackground(log, "m", { env, by })).handles).toEqual([h2]);
  expect(lastCancel(log)).toMatchObject({ handles: [h2], by });
  await expect(cancelBackground(log, "m", { env, handles: ["r/nope/1/0"] })).rejects.toThrow(DeliveryRefused);
  await expect(cancelBackground(log, "m", { env, handles: [] })).rejects.toThrow("handles must name at least one call");
  await expect(cancelBackground(log, "m", { env, handles: [1] as never })).rejects.toThrow("handles must be a list of call handles");
  build.finish("late");
  build.finish("late");
  await settleTicks();
  // Only each call's cancel note: their ends send none.
  expect(sendsOf(log).filter((sent) => sent.key?.startsWith("background:")).map((sent) => sent.key)).toEqual([`background:${h1}:cancelled`, `background:${h2}:cancelled`]);
  expect(backgroundOfLog(log).map((call) => [call.outcome, call.delivered, call.owed])).toEqual([["cancelled", "none", []], ["cancelled", "none", []]]);
});

/**
 * Run the chat loop with `build` on a fresh log and send "go", all under an append hook that
 * refuses every append once the log holds an interrupt that cancels background calls. Once `build`
 * has started, interrupt with `cancelBackground`: that record lands, the yield after it is refused,
 * and the run raises. Returns the cut log and what `advance` takes.
 */
async function cutRightAfterInterruptCancel(build: ReturnType<typeof slowTool>) {
  const flow = await loadFlow(chatLoop({ times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, tools: { build: build.tool }, models: serving(new ScriptedModel([callReply(["build", {}, "c1"])], CONFIG)) };
  const cut = () => {
    if (readRunLog(log).some(({ record }) => record instanceof InterruptedRecord && record.cancelBackground)) throw new Error("cut");
  };
  await withAppendHook(cut, async () => {
    await runFlow(flow, {}, { ...opts, log });
    await send(log, "m", userText("go"), { env });
    const running = advance({ ...opts, log });
    await until(() => build.calls.length === 1);
    await interrupt(log, "m", { env, cancelBackground: true });
    await expect(running).rejects.toThrow("cut");
  });
  return { log, opts };
}

test("a crash between an interrupt-cancel and the yield of a call it moved: the resend is cancelled at its yield", async () => {
  const build = slowTool({ wait: 5 }, {}, { resumable: true });
  const { log, opts } = await cutRightAfterInterruptCancel(build);
  expect(readRunLog(log).at(-1)!.record).toMatchObject({ inbox: "m", cancelBackground: true });
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toBeUndefined();
  await advance({ log, ...opts, models: serving(new ScriptedModel([], CONFIG)) }); // the resume sends build again
  const resent = build.calls.at(-1)!;
  expect(resent.ctx.attempt).toBe(2);
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ moved: "interrupt", cancelled: true });
  expect((resent.ctx.signal.reason as BackgroundCancelled).why).toBe("interrupt");
  expect(backgroundOfLog(log).map((call) => [call.state, call.outcome])).toEqual([["settled", "cancelled"]]);
  build.finish("late");
  build.finish("late");
  await settleTicks();
  expect(sendsOf(log).filter((sent) => sent.key?.startsWith("background:"))).toEqual([]); // nothing was adopted
});

test("a cancel press while an earlier interrupt's move is still committing cancels it at its yield, though no call is open yet", async () => {
  const hold = Promise.withResolvers<void>();
  const build = slowTool({ wait: 5, onYield: () => hold.promise.then(() => ({})) });
  const flow = await loadFlow(chatLoop({ times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, log, tools: { build: build.tool }, models: serving(new ScriptedModel([callReply(["build", {}, "c1"])], CONFIG)) };
  await runFlow(flow, {}, opts);
  await send(log, "m", userText("go"), { env });
  const running = advance(opts);
  await until(() => build.calls.length === 1);
  await interrupt(log, "m", { env }); // moves the call, whose hook holds its yield
  const press = await interrupt(log, "m", { env, cancelBackground: true }); // the agent is already stopping
  expect(readRunLog(log).at(-1)!.record).toEqual(new BackgroundCancelledRecord({ inbox: "m", handles: [], why: "interrupt" }));
  expect(press.cancelled).toEqual([]);
  hold.resolve();
  expect((await running).status).toBe("waiting");
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ moved: "interrupt", cancelled: true });
  expect((build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("interrupt");
});

test("a press whose turn is over cancels the open calls only: the next turn's reader isn't cut, and a call it moves isn't cancelled", async () => {
  const build = slowTool({ wait: 0 });
  const hold = Promise.withResolvers<void>();
  const stall = slowTool({ wait: 0, onYield: () => hold.promise.then(() => ({})) }, {}, { name: "stall" });
  const model = new ScriptedModel(
    [callReply(["build", {}, "c1"]), textReply("started"), callReply(["stall", {}, "c2"]), textReply("stalled")],
    CONFIG,
  );
  const flow = await loadFlow(chatLoop({ tools: ["build", "stall"], times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, log, tools: { build: build.tool, stall: stall.tool }, models: serving(model) };
  await runFlow(flow, {}, opts);
  await send(log, "m", userText("go"), { env });
  expect((await advance(opts)).status).toBe("waiting");
  // The person presses as turn 1 shows; the press lands once turn 2 has taken the next message.
  const seen = readRunLog(log).at(-1)!.seq;
  await send(log, "m", userText("next"), { env });
  const running = advance(opts);
  await until(() => stall.calls.length === 1); // moving, its yield held
  const press = await interrupt(log, "m", { env, seen, cancelBackground: true });
  const h1 = handleOf(log, "c1");
  expect(lastCancel(log)).toEqual(new BackgroundCancelledRecord({ inbox: "m", handles: [h1], why: "host" }));
  expect([press.turnOver, press.nodes, press.cancelled]).toEqual([true, [], [h1]]);
  hold.resolve();
  const done = await running;
  expect([done.status, done.output]).toEqual(["succeeded", "stalled"]);
  expect(yieldOf(stepsOf(log, "loop#1/chat"), "c2")).toMatchObject({ moved: "at_once", cancelled: false });
  expect((build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("host");
});

/** `a` and, once `heard` takes from `q`, `b`: both read `m` as their steer inbox, with `background_tools`. */
const OLD_AND_NEW = `
id: old_and_new
name: old_and_new
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(Message)
  q: !Inbox(Message)
nodes:
  a:
    kind: agent
    prompt: go
    tools: [buildA]
    steer_inbox: \${input.m}
    background_tools: true
    output: !Optional(str)
  heard: {kind: call, call: take, input: {from: "\${input.q}", take: one}}
  b:
    kind: agent
    input: {got: "\${heard.output.events}"}
    prompt: "heard \${got}"
    tools: [buildB]
    steer_inbox: \${input.m}
    background_tools: true
    output: !Optional(str)
output: '\${(a.output :- "-") + "/" + (b.output :- "-")}'
`;

test("a press that cuts only the turn shown cancels at their yield the calls of the readers it names, not the next turn's", async () => {
  const holds = [Promise.withResolvers<void>(), Promise.withResolvers<void>()];
  const buildA = slowTool({ wait: 0, onYield: () => holds[0]!.promise.then(() => ({})) }, {}, { name: "buildA" });
  const buildB = slowTool({ wait: 0, onYield: () => holds[1]!.promise.then(() => ({})) }, {}, { name: "buildB" });
  const model = new ScriptedModel([callReply(["buildA", {}, "c1"]), callReply(["buildB", {}, "c2"]), textReply("b done")], CONFIG);
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, log, tools: { buildA: buildA.tool, buildB: buildB.tool }, models: serving(model), numWorkers: 4 };
  const running = runFlow(await loadFlow(OLD_AND_NEW), {}, opts);
  await until(() => buildA.calls.length === 1); // a's call moves, its yield held
  // The person presses as a's reply shows; a take on the other branch, and b, come before it lands.
  const seen = readRunLog(log).at(-1)!.seq;
  await send(log, "q", userText("go"), { env });
  await until(() => buildB.calls.length === 1);
  const press = await interrupt(log, "m", { env, seen, cancelBackground: true });
  expect(readRunLog(log).find((e) => e.seq === press.seq)!.record).toMatchObject({ nodes: ["a"], cancelBackground: true });
  for (const hold of holds) hold.resolve();
  const done = await running;
  expect([done.status, done.output]).toEqual(["succeeded", "-/b done"]);
  expect(yieldOf(stepsOf(log, "a"), "c1")).toMatchObject({ cancelled: true });
  expect(yieldOf(stepsOf(log, "b"), "c2")).toMatchObject({ cancelled: false });
});

test("an unfenced press that cancels background calls cancels at its yield a call of the reader an earlier press cut too", async () => {
  const holds = [Promise.withResolvers<void>(), Promise.withResolvers<void>()];
  const buildA = slowTool({ wait: 0, onYield: () => holds[0]!.promise.then(() => ({})) }, {}, { name: "buildA" });
  const buildB = slowTool({ wait: 0, onYield: () => holds[1]!.promise.then(() => ({})) }, {}, { name: "buildB" });
  const model = new ScriptedModel([callReply(["buildA", {}, "c1"]), callReply(["buildB", {}, "c2"])], CONFIG);
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, log, tools: { buildA: buildA.tool, buildB: buildB.tool }, models: serving(model), numWorkers: 4 };
  const running = runFlow(await loadFlow(OLD_AND_NEW), {}, opts);
  await until(() => buildA.calls.length === 1); // a's call moves, its yield held
  expect(await interrupt(log, "m", { env })).toMatchObject({ nodes: ["a"] });
  await send(log, "q", userText("go"), { env });
  await until(() => buildB.calls.length === 1);
  const press = await interrupt(log, "m", { env, cancelBackground: true });
  expect(readRunLog(log).find((e) => e.seq === press.seq)!.record).toMatchObject({ nodes: ["b"], cancelBackground: true });
  for (const hold of holds) hold.resolve();
  const done = await running;
  expect([done.status, done.output]).toEqual(["succeeded", "-/-"]);
  expect(yieldOf(stepsOf(log, "a"), "c1")).toMatchObject({ cancelled: true });
  expect(yieldOf(stepsOf(log, "b"), "c2")).toMatchObject({ cancelled: true });
});

test("an offline press that cancels background calls of a crashed run cancels the call it resends at its yield", async () => {
  const build = slowTool({ wait: 1 }, {}, { resumable: true });
  const flow = await loadFlow(chatLoop({ times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const opts = { env, tools: { build: build.tool }, models: serving(new ScriptedModel([callReply(["build", {}, "c1"])], CONFIG)) };
  await runFlow(flow, {}, { ...opts, log });
  await send(log, "m", userText("go"), { env });
  // The process dies as the call would move: its yield never lands.
  const cut = () => {
    if (build.calls.length > 0) throw new Error("cut");
  };
  await withAppendHook(cut, () => expect(advance({ ...opts, log })).rejects.toThrow("cut"));
  const press = await interrupt(log, "m", { env, cancelBackground: true });
  expect(readRunLog(log).at(-1)!.record).toMatchObject({ nodes: ["loop#0/chat"], cancelBackground: true });
  expect(press.cancelled).toEqual([]);
  await advance({ ...opts, log, models: serving(new ScriptedModel([], CONFIG)) }); // the resume sends build again
  expect(build.calls.at(-1)!.ctx.attempt).toBe(2);
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ cancelled: true });
  expect((build.calls.at(-1)!.ctx.signal.reason as BackgroundCancelled).why).toBe("interrupt");
});

/**
 * Advance the chat loop under a host stop: its reply moves `build` (wait 0), then the next one runs
 * `stall`, which ends only when its signal aborts; once `stall` has started, the stop aborts.
 * Returns the log, `build`, and the run's rejection.
 */
async function stoppedRunWithMovedCall() {
  const build = slowTool({ wait: 0 });
  let stalled = false;
  const stall = tool({
    name: "stall",
    description: "Stall.",
    parameters: { type: "object" },
    execute: (_args, ctx) => ((stalled = true), new Promise((_resolve, reject) => ctx.signal.addEventListener("abort", () => reject(ctx.signal.reason)))),
  });
  const flow = await loadFlow(chatLoop({ tools: ["build", "stall"], times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), callReply(["stall", {}, "s1"])], CONFIG);
  const stop = new AbortController();
  const opts = { env, log, tools: { build: build.tool, stall }, models: serving(model) };
  await runFlow(flow, {}, opts);
  await send(log, "m", userText("go"), { env });
  const running = advance({ ...opts, signal: stop.signal });
  await until(() => stalled);
  stop.abort(new Error("stop"));
  return { log, build, opts, raised: await rejected(running) };
}

test("a host stop records the end of the run's background calls, and their notes, before the segment lets go of the log", async () => {
  const { log, raised, opts } = await stoppedRunWithMovedCall();
  const handle = handleOf(log, "c1");
  expect((raised as Error).message).toBe("stop");
  const [stopped, cancelled, note] = readRunLog(log).slice(-3);
  expect([stopped!.kind, cancelled!.record]).toEqual(["run_stopped", new BackgroundCancelledRecord({ inbox: null, handles: [handle], why: "stop" })]);
  expect(backgroundOfLog(log).map((call) => [call.state, call.outcome, call.owed, call.endSent])).toEqual([["settled", "cancelled", [], note!.seq]]);
  const [sent] = cancelNotes(log);
  expect([sent!.seq, sent!.key, sent!.background]).toEqual([note!.seq, `background:${handle}:cancelled`, { handle, again: cancelled!.seq }]);
  expect(timeless(summaryOf(sent!.value))).toBe(`build 1 (handle \`${handle}\`) was cancelled after N s: the run was stopped.`);
  // The stopped step runs again as the run resumes, and its next model call reads the note.
  const model = new ScriptedModel([textReply("it was stopped")], CONFIG);
  await advance({ ...opts, models: serving(model) });
  expect(JSON.stringify(model.requests[0])).toContain(`(handle \`${handle}\`) was cancelled after`);
  expect(model.requests).toHaveLength(1);
  const flow = await loadRecordedFlow(log);
  expect(inspectRun(log, { flow }).background).toEqual(inspectRun(log).background);
});

test("a host stop while an advance sets up its segment records the end of the run's background calls too", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log, env, drive } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  await send(log, "m", userText("again"), { env });
  const stop = new AbortController();
  // The check runs while the log is held, before the segment's engine runs: the stop lands there.
  const checkLlmConfigs = async () => stop.abort(new Error("stop"));
  expect(((await rejected(advance({ ...drive, signal: stop.signal, checkLlmConfigs }))) as Error).message).toBe("stop");
  expect(lastCancel(log)).toEqual(new BackgroundCancelledRecord({ inbox: null, handles: [handleOf(log, "c1")], why: "stop" }));
  expect(cancelNotes(log).map((sent) => sent.key)).toEqual([`background:${handleOf(log, "c1")}:cancelled`]);
  expect((build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("stop");
});

test("a host stop aborts this process's calls; a crash before its record leaves the handles open", async () => {
  const stopped = await stoppedRunWithMovedCall();
  expect((stopped.build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("stop");
  const crash = (_log: RunLog, record: unknown) => {
    if (record instanceof BackgroundCancelledRecord) throw new Error("crash");
  };
  const crashed = await withAppendHook(crash, () => stoppedRunWithMovedCall());
  expect((crashed.raised as Error).message).toBe("stop");
  expect(backgroundOfLog(crashed.log).map((call) => call.state)).toEqual(["open"]);
  expect(crashed.build.calls[0]!.ctx.signal.aborted).toBe(false); // left to the restart rule
});

test("under a hold, a cancel drops the call's owed notes and owes its cancel note, which goes once at the release", async () => {
  const build = slowTool({ wait: 0 });
  const notes: NoteEvent[] = [];
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), background: { onNote: (note: NoteEvent) => void notes.push(note) } };
  const { log, env } = await chat(chatLoop({ times: 2 }), options, "go");
  const handle = handleOf(log, "c1");
  const hold = await holdNotes(log);
  expect(await build.calls[0]!.ctx.background!.note("50%")).toEqual({ sent: true }); // withheld at once, so owed
  expect(callOf(log, handle)!.owed).toHaveLength(1);
  const seq = (await cancelBackground(log, "m", { env })).seq!;
  expect(callOf(log, handle)).toMatchObject({ outcome: "cancelled", owed: [seq] });
  expect(sendsOf(log).filter((sent) => sent.seq > seq)).toEqual([]);
  expect(notes.at(-1)).toEqual({ log, handle, kind: "held", quiet: true, seq, outcome: "cancelled" });
  // This process minds the owed note, so no other process's reconcile sends it meanwhile.
  expect(backgroundCalls(log).map((call) => [call.handle, call.state, call.live])).toEqual([[handle, "owed", true]]);
  await hold.release();
  await settleTicks();
  const sent = sendsOf(log).filter((each) => each.seq > seq);
  expect(sent.map((each) => [each.key, each.background])).toEqual([[`background:${handle}:end:again:${seq}`, { handle, again: seq }]]);
  expect(timeless(summaryOf(sent[0]!.value))).toBe(`build 1 (handle \`${handle}\`) was cancelled after N s: the host cancelled it.`);
  expect(notes.at(-1)).toEqual({ log, handle, kind: "end", quiet: true, seq: sent[0]!.seq, outcome: "cancelled" });
  expect([callOf(log, handle)!.owed, backgroundCalls(log)]).toEqual([[], []]);
});

/** The last `background_cancelled` record of the run log at `log`. */
const lastCancel = (log: string) => readRunLog(log).findLast(({ record }) => record instanceof BackgroundCancelledRecord)!.record;

/** The summary of the quiet note `value`. */
const summaryOf = (value: JsonObject) => (value["parts"] as JsonObject[])[0]!["summary"] as string;

/** `text` with each count of seconds a call ran read as `N`, since the runs keep real time. */
const timeless = (text: string) => text.replace(/\b\d+ s\b/g, "N s");

/** The sends of the run log at `log` that tell the agent a call was cancelled, in order. */
const cancelNotes = (log: string) =>
  sendsOf(log).filter((sent) => isActionMessage(sent.value) && / was cancelled( after \d+ s)?: /.test(summaryOf(sent.value)));

test.each([
  ["a host's cancelBackground", "the host cancelled it", "host"],
  ["an interrupt that cancels", "an interrupt cancelled it", "interrupt"],
] as const)("%s sends each call it cancels a quiet note, which starts no turn; the agent reads it with its next one", async (_name, why, recorded) => {
  const build = slowTool({ wait: 0 });
  const notes: NoteEvent[] = [];
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["build", {}, "c2"]), textReply("started"), textReply("heard")], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), background: { onNote: (note: NoteEvent) => void notes.push(note) } };
  const { log, env, drive } = await chat(SKIPS_ACTION_ONLY_TURNS, options, "go");
  const [h1, h2] = [handleOf(log, "c1"), handleOf(log, "c2")];
  // The agent waits at its take, so the interrupt alone would append nothing: a cancel records it.
  const seq = recorded === "host" ? (await cancelBackground(log, "m", { env })).seq! : (await interrupt(log, "m", { env, cancelBackground: true })).seq!;
  expect(readRunLog(log).find((envelope) => envelope.seq === seq)!.record).toMatchObject({ handles: [h1, h2], why: recorded });
  const sent = cancelNotes(log);
  expect(sent.map((each) => [each.seq, each.key, each.background])).toEqual([
    [seq + 1, `background:${h1}:cancelled`, { handle: h1, again: seq }],
    [seq + 2, `background:${h2}:cancelled`, { handle: h2, again: seq }],
  ]);
  expect(sent[0]!.by).toEqual({ kind: "tool", name: "build", run: callOf(log, h1)!.handle.split("/")[0], node: "loop#0/chat" });
  expect(sent[1]!.value).toEqual({
    role: "user",
    author: "build 2",
    parts: [{ type: "action", tool: "background", summary: expect.any(String), arguments: { handle: h2, tool: "build" } }],
  });
  expect(timeless(summaryOf(sent[1]!.value))).toBe(`build 2 (handle \`${h2}\`) was cancelled after N s: ${why}.`);
  expect(notes.slice(-2)).toEqual([
    { log, handle: h1, kind: "end", quiet: true, seq: seq + 1, outcome: "cancelled" },
    { log, handle: h2, kind: "end", quiet: true, seq: seq + 2, outcome: "cancelled" },
  ]);
  expect(callOf(log, h1)).toMatchObject({ outcome: "cancelled", why: recorded, delivered: "none", owed: [], endSent: seq + 1 });
  // A cancel again finds nothing open, and sends nothing more.
  expect(await cancelBackground(log, "m", { env })).toEqual({ seq: null, handles: [] });
  // No turn: the loop's take reads the notes, and the turn skips the agent.
  expect((await advance(drive)).status).toBe("waiting");
  expect(model.requests).toHaveLength(2);
  // The person's next message starts one, whose request holds them.
  await send(log, "m", userText("anything new?"), { env });
  await advance(drive);
  expect(model.requests).toHaveLength(3);
  const request = JSON.stringify(model.requests[2]);
  expect([h1, h2].map((handle) => request.includes(`(handle \`${handle}\`) was cancelled after`))).toEqual([true, true]);
  expect(cancelNotes(log)).toHaveLength(2);
  const flow = await loadFlow(SKIPS_ACTION_ONLY_TURNS);
  expect(inspectRun(log, { flow }).background).toEqual(inspectRun(log).background);
});

test.each([
  ["a cancel note", false],
  ["a cancel note", true],
  ["a quiet running note", false],
  ["a quiet running note", true],
] as const)("with only %s unread, the agent idle, a press appends nothing, and the next message's turn isn't cut (an advance between: %p)", async (name, between) => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("a real answer")], CONFIG);
  const { log, env, drive } = await chat(SKIPS_ACTION_ONLY_TURNS, { tools: { build: build.tool }, models: serving(model) }, "go");
  if (name === "a cancel note") expect((await interrupt(log, "m", { env, cancelBackground: true })).cancelled).toHaveLength(1);
  else expect(await build.calls[0]!.ctx.background!.note("50%", { quiet: true })).toEqual({ sent: true });
  const last = readRunLog(log).at(-1)!.seq;
  // An action starts no turn, so the run still waits for the next message: nothing to stop, and,
  // the cancel note's call settled, nothing to cancel.
  const presses = name === "a cancel note" ? [{ cancelBackground: true }, {}, { seen: last }] : [{}, { seen: last }];
  for (const press of presses) expect((await interrupt(log, "m", { env, ...press })).seq).toBeNull();
  expect(readRunLog(log).at(-1)!.seq).toBe(last);
  if (between) {
    expect((await advance(drive)).status).toBe("waiting"); // the take reads the note; the turn is skipped
    expect(model.requests).toHaveLength(2);
  }
  await send(log, "m", userText("hello again"), { env });
  await advance(drive);
  expect(model.requests).toHaveLength(3);
  const cut = ["loop#1/chat", "loop#2/chat"].some((node) => stepsOf(log, node).some((step) => step["kind"] === "interrupted"));
  expect([cut, JSON.stringify(model.requests[2]).includes("hello again")]).toEqual([false, true]);
});

test("a crash between a cancel and its note leaves the note owed: the next advance sends it once", async () => {
  const { log, env, drive, notes, H } = await movedCallWithNotes();
  const crash = (_log: RunLog, record: unknown) => {
    if (record instanceof PoolCommitRecord && record.sendKey === `background:${H}:cancelled`) throw new Error("crash");
  };
  const warned = await processWarnings(async () => {
    await withAppendHook(crash, () => cancelBackground(log, "m", { env }));
    await settleTicks();
  });
  expect(warned).toEqual([`background call build 1 (handle '${H}')'s cancel note wasn't sent: crash`]);
  const [seq] = callOf(log, H)!.owed as [number];
  expect([cancelNotes(log), backgroundCalls(log).map((call) => call.state)]).toEqual([[], ["owed"]]);
  await advance(drive);
  const [sent] = cancelNotes(log);
  expect([sent!.key, sent!.background]).toEqual([`background:${H}:end:again:${seq}`, { handle: H, again: seq }]);
  // Rebuilt from the log, timed by the cancel's record.
  expect(timeless(summaryOf(sent!.value))).toBe(`build 1 (handle \`${H}\`) was cancelled after N s: the host cancelled it.`);
  expect(notes.at(-1)).toEqual({ log, handle: H, kind: "end", quiet: true, seq: sent!.seq, outcome: "cancelled" });
  await advance(drive);
  expect([cancelNotes(log).length, callOf(log, H)!.owed, backgroundCalls(log)]).toEqual([1, [], []]);
});

test("a cancel note owed under a hold whose inbox closes meanwhile is dropped at the release, and the host hears it refused, quiet", async () => {
  const { log, env, notes, H } = await movedCallWithNotes();
  const hold = await holdNotes(log);
  const { seq } = await cancelBackground(log, "m", { env });
  await close(log, "m", { env });
  await hold.release();
  await settleTicks();
  expect([cancelNotes(log), callOf(log, H)!.owed]).toEqual([[], []]);
  expect(readRunLog(log).at(-1)!.record).toEqual(new BackgroundSettledRecord({ handle: H, outcome: "cancelled", delivered: "refused", result: null }));
  expect(notes.at(-1)).toEqual({ log, handle: H, kind: "refused", quiet: true, seq: readRunLog(log).at(-1)!.seq, outcome: "cancelled" });
  expect(notes.find((note) => note.kind === "held")).toEqual({ log, handle: H, kind: "held", quiet: true, seq: seq!, outcome: "cancelled" });
});

test("a closed steer inbox refuses a cancel note: the call stays cancelled, a refused settle drops the note, and the host hears of it", async () => {
  const { log, env, notes, H } = await movedCallWithNotes();
  await close(log, "m", { env });
  const { seq } = await cancelBackground(log, "m", { env });
  expect(cancelNotes(log)).toEqual([]);
  expect(readRunLog(log).at(-1)!.record).toEqual(new BackgroundSettledRecord({ handle: H, outcome: "cancelled", delivered: "refused", result: null }));
  expect(callOf(log, H)).toMatchObject({ state: "settled", outcome: "cancelled", why: "host", owed: [], settledAt: seq });
  expect(notes.at(-1)).toEqual({ log, handle: H, kind: "refused", quiet: true, seq: seq! + 1, outcome: "cancelled" });
});

/** Deliver `op` to the waiting run of `flowText` at `log` as another process would: this process's owner never sees it. */
async function deliverElsewhere(log: string, flowText: string, op: DeliveryOp): Promise<void> {
  const authority = JsonlRunLog.resume(log);
  try {
    const state = replayRunLog(await loadFlow(flowText), authority);
    commitPrepared(authority, state, prepareDelivery(state, op) as PreparedTransition);
  } finally {
    authority.close();
  }
}

test("a call another process cancelled is stopped, with the cancel's reason, at this process's next advance of the run, if its watch hasn't yet", async () => {
  const flowText = chatLoop({ times: 3 });
  const moved = async () => {
    const build = slowTool({ wait: 0 });
    const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("again")], CONFIG);
    return { build, ...(await chat(flowText, { tools: { build: build.tool }, models: serving(model) }, "go")) };
  };
  const cancelled = await moved();
  await deliverElsewhere(cancelled.log, flowText, { kind: "background_cancel", inbox: "m", why: "host" });
  await send(cancelled.log, "m", userText("again"), { env: cancelled.env });
  await advance(cancelled.drive);
  expect((cancelled.build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("host");
  // A run another process ended: this process's advance finds it over, and stops the call then.
  const ended = await moved();
  await deliverElsewhere(ended.log, flowText, { kind: "cancel" });
  expect((await advance(ended.drive)).status).toBe("cancelled");
  expect((ended.build.calls[0]!.ctx.signal.reason as BackgroundCancelled).why).toBe("run_end");
});

test("a call that moves in a run's first segment sends its note with the run's id and recorded limits", async () => {
  // The agent runs in `runFlow`'s own segment, then the run waits at a take.
  const flow = await loadFlow(`
id: first
name: first
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(Message)
nodes:
  chat:
    kind: agent
    prompt: build it
    tools: [build]
    steer_inbox: \${input.m}
    background_tools: true
    output: !str
  heard: {kind: call, call: take, depends_on: [chat], input: {from: "\${input.m}", take: all}}
output: \${chat.output}
`);
  const log = freshLog();
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const env = hostEnv(dirname(log), { YIAN_BACKGROUND_NOTE_CHARS: "3" });
  // The run's clock, so the note's "ended after 0 s" holds however slowly the test runs.
  const scheduler = virtualScheduler(0);
  const result = await runFlow(flow, {}, { env, log, runId: "r", tools: { build: build.tool }, models: serving(model), scheduler });
  expect(result.status).toBe("waiting");
  build.finish("exit 0");
  await until(() => settled(log, "r/chat/2/0"));
  expect(sendsOf(log).at(-1)).toMatchObject({ by: { kind: "tool", name: "build", run: "r", node: "chat" } });
  expect(sendsOf(log).at(-1)!.value).toMatchObject({ parts: [{ text: "build 1 (handle `r/chat/2/0`) ended after 0 s: done.\n\nexi\n… cut at 3 characters; background_wait with its handle returns all of it" }] });
});

test.each(["a new listener", "null"] as const)("an advance that can't move the run still takes its onNote (%s)", async (second) => {
  const build = slowTool({ wait: 0 });
  const heard: string[] = [];
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const first = { tools: { build: build.tool }, models: serving(model), background: { onNote: () => void heard.push("first") } };
  const { log, env: runEnv, result } = await chat(chatLoop({ times: 2 }), first, "go");
  // Nothing can move, so this advance returns at once.
  const onNote = second === "null" ? null : () => void heard.push("second");
  const again = await advance({ log, env: runEnv, tools: { build: build.tool }, models: serving(model), background: { onNote } });
  expect([result.status, again.status]).toEqual(["waiting", "waiting"]);
  build.finish("exit 0");
  await until(() => settled(log, handleOf(log, "c1")));
  await settleTicks();
  expect(heard).toEqual(second === "null" ? [] : ["second"]);
});

test("a call the default interrupt moved still starts a turn when its note lands", async () => {
  const build = slowTool({ wait: 30 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("it built")], CONFIG);
  const log = freshLog();
  const runEnv = hostEnv(dirname(log));
  const drive = { env: runEnv, log, tools: { build: build.tool }, models: serving(model) };
  await runFlow(await loadFlow(chatLoop({ times: 2 })), {}, drive);
  await send(log, "m", userText("go"), { env: runEnv });
  const running = advance(drive);
  await until(() => build.calls.length === 1);
  await interrupt(log, "m", { env: runEnv }); // the cut uses the turn's Stop up
  expect((await running).status).toBe("waiting");
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ moved: "interrupt" });
  expect(build.calls[0]!.ctx.signal.aborted).toBe(false);
  build.finish("exit 0");
  await until(() => settled(log, handleOf(log, "c1")));
  const next = await advance(drive);
  expect([next.status, next.output]).toEqual(["succeeded", "it built"]);
  expect(model.requests[1]!.messages.at(-1)!.text()).toContain("build 1 (handle `");
});

test("a released call gets the window and moves like any call, an interrupt included", async () => {
  const build = slowTool({ wait: 30 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"])], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), beforeToolCall: () => pending() };
  const { log, env: runEnv, drive } = await chat(chatLoop({ times: 2 }), options, "go");
  const [held] = pendingCalls(log);
  await release(log, held!.callId, { env: runEnv });
  const running = advance(drive);
  await until(() => build.calls.length === 1);
  await interrupt(log, "m", { env: runEnv, until: "now" });
  expect((await running).status).toBe("waiting");
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c1")).toMatchObject({ handle: held!.callId, moved: "interrupt" });
  // Moved, never cut: the release keeps an interrupt from cutting a call it ran.
  expect([build.calls[0]!.ctx.signal.aborted, build.calls[0]!.ctx.interrupted.aborted]).toEqual([false, false]);
});

/** Agents `a`, then `b`, both reading `m` as their steer inbox with `background_tools`; then the run waits at a take. */
const TWO_AGENTS_ONE_INBOX = `
id: two
name: two
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(Message)
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.m}", take: all}}
  a:
    kind: agent
    input: {got: "\${heard.output.events}"}
    prompt: "heard \${got}"
    tools: [build]
    steer_inbox: \${input.m}
    background_tools: true
    output: !Optional(str)
  b:
    kind: agent
    depends_on: [a]
    prompt: go on
    tools: [build]
    steer_inbox: \${input.m}
    background_tools: true
    output: !Optional(str)
  rest: {kind: call, call: take, depends_on: [b], input: {from: "\${input.m}", take: all}}
output: \${b.output}
`;

test("two agents on one steer inbox share its calls and its cap", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel(
    [callReply(["build", {}, "c1"]), textReply("a started"), callReply(["build", {}, "c1"]), textReply("b waits")],
    CONFIG,
  );
  const options = { tools: { build: build.tool }, models: serving(model), env: hostEnv(dir, { YIAN_BACKGROUND_MAX_OPEN: "1" }) };
  const { log } = await chat(TWO_AGENTS_ONE_INBOX, options, "go");
  expect(resultText(stepsOf(log, "b"), "c1")).toBe("1 background call is open: wait on one with background_wait, or stop one with background_cancel.");
  expect(backgroundOfLog(log).map((call) => [call.node, call.inbox, call.state])).toEqual([["a", "m", "open"]]);
  expect(build.calls).toHaveLength(1);
});

test("a released call isn't capped again: it passed the cap at its check, before the hold", async () => {
  // `a` and `b` read `m` side by side; the host holds `a`'s call, and `b`'s moves meanwhile.
  const flow = TWO_AGENTS_ONE_INBOX.replace("    depends_on: [a]\n", "    depends_on: [heard]\n").replace("depends_on: [b]", "depends_on: [a, b]");
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), callReply(["build", {}, "c1"]), textReply("ok"), textReply("ok")], CONFIG);
  // `b`'s call runs only once `a`'s is held, so `a`'s passed the cap with none open.
  let held = () => {};
  const aHeld = new Promise<void>((resolve) => (held = resolve));
  const beforeToolCall = (call: GatedCall) => (call.node === "a" ? (held(), pending()) : aHeld.then(() => undefined));
  const options = { tools: { build: build.tool }, models: serving(model), beforeToolCall, env: hostEnv(dir, { YIAN_BACKGROUND_MAX_OPEN: "1" }) };
  const { log, drive } = await chat(flow, options, "go");
  expect(backgroundOfLog(log).map((call) => call.node)).toEqual(["b"]);
  await release(log, pendingCalls(log)[0]!.callId, { env: options.env });
  await advance(drive);
  expect(yieldOf(stepsOf(log, "a"), "c1")).toMatchObject({ moved: "at_once" });
  expect(backgroundOfLog(log).map((call) => call.node).sort()).toEqual(["a", "b"]);
});

test("the cap counts the calls open as each is checked: one that ended since the reply frees its place, and a resume counts as it finds them", async () => {
  // Turn 1 moves A. Turn 2's first call moves when A's note lands, then its second is checked: only
  // the first call is open.
  const build = slowTool({ wait: 30 }, {}, { resumable: true });
  const model = new ScriptedModel(
    [
      callReply(["build", { wait: 0n }, "c1"]), textReply("started"),
      callReply(["build", { wait: 5n }, "c1"], ["build", { wait: 0n }, "c2"], ["build", { wait: 0n }, "c3"]), textReply("two more"),
    ],
    CONFIG,
  );
  const log = freshLog();
  const runEnv = hostEnv(dirname(log), { YIAN_BACKGROUND_MAX_OPEN: "2" });
  const drive = { env: runEnv, log, tools: { build: build.tool }, models: serving(model) };
  await runFlow(await loadFlow(chatLoop({ times: 3 })), {}, drive);
  await send(log, "m", userText("go"), { env: runEnv });
  await advance(drive);
  await send(log, "m", userText("more"), { env: runEnv });
  const running = advance(drive);
  await until(() => build.calls.length === 2);
  build.finish("A done"); // its note steers turn 2's first call, which moves
  await running;
  const refusal = "2 background calls are open: wait on one with background_wait, or stop one with background_cancel.";
  expect(yieldOf(stepsOf(log, "loop#1/chat"), "c2")).toMatchObject({ label: "build 3" });
  expect(resultText(stepsOf(log, "loop#1/chat"), "c3")).toBe(refusal);
  // Cut after the first call's yield, before the second starts: a resume checks the others again.
  const lines = readFileSync(log, "utf8").split("\n").filter((line) => line !== "");
  const copy = cutCopy(log, lines.findIndex((line) => line.includes('"loop#1/chat"') && line.includes('"background":{')) + 1);
  const again = slowTool({ wait: 30 }, {}, { resumable: true });
  await advance({ env: runEnv, log: copy, tools: { build: again.tool }, models: serving(new ScriptedModel([textReply("two more")], CONFIG)) });
  expect(yieldOf(stepsOf(copy, "loop#1/chat"), "c2")).toMatchObject({ label: "build 3" });
  expect(resultText(stepsOf(copy, "loop#1/chat"), "c3")).toBe(refusal);
  // The moved call, which no process runs at the copy, re-attaches; the second never started, so it's its first attempt.
  expect(again.calls.map(({ ctx }) => [ctx.callId?.slice(-4), ctx.attempt]).sort()).toEqual([["/2/0", 2], ["/2/1", 1]]);
});

test("a resume never refuses to send again a call that started, though the cap is full", async () => {
  // Agents a and b at once, one place. a's call starts and still runs; then b's is checked, starts and moves.
  const flow = TWO_AGENTS_ONE_INBOX.replace("    depends_on: [a]\n", "    depends_on: [heard]\n").replace("depends_on: [b]", "depends_on: [a, b]");
  const build = slowTool({ wait: 30 }, {}, { resumable: true });
  const model = new ScriptedModel([callReply(["build", { wait: 20n }, "c1"]), callReply(["build", { wait: 0n }, "c1"]), textReply("ok"), textReply("ok")], CONFIG);
  let aRuns = () => {};
  const aStarted = new Promise<void>((resolve) => (aRuns = resolve));
  const beforeToolCall = (call: GatedCall) => (call.node === "a" ? undefined : aStarted.then(() => undefined));
  const log = freshLog();
  const drive = { env: hostEnv(dirname(log), { YIAN_BACKGROUND_MAX_OPEN: "1" }), tools: { build: build.tool }, models: serving(model), beforeToolCall };
  await runFlow(await loadFlow(flow), {}, { ...drive, log });
  await send(log, "m", userText("go"), { env: drive.env });
  const running = advance({ ...drive, log });
  await until(() => build.calls.some(({ ctx }) => ctx.node === "a"));
  aRuns();
  await until(() => yieldOf(stepsOf(log, "b"), "c1") !== undefined);
  const copy = cutCopy(log, readRunLog(log).length);
  const again = slowTool({ wait: 30 }, {}, { resumable: true });
  const resumed = advance({ ...drive, log: copy, tools: { build: again.tool }, models: serving(new ScriptedModel([textReply("x"), textReply("y")], CONFIG)) });
  await until(() => again.calls.length === 2);
  expect(again.calls.map(({ ctx }) => [ctx.node, ctx.attempt]).sort()).toEqual([["a", 2], ["b", 2]]);
  for (const tools of [build, again]) for (const _ of tools.calls) tools.finish("done");
  await Promise.all([running, resumed]);
  expect(resultText(stepsOf(copy, "a"), "c1")).toBe("done");
});

// --- notes ---------------------------------------------------------------------- //

test("a loud note is numbered, keyed and signed, and refused before the move, after the end and past the cap", async () => {
  const replies: unknown[] = [];
  const build = slowTool({ wait: 0 }, {}, { onStart: async (ctx) => void replies.push(await ctx.background!.note("early")) });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), env: hostEnv(dir, { YIAN_BACKGROUND_MAX_NOTES: "2" }) };
  const { log } = await chat(chatLoop({ times: 3 }), options, "go");
  const ctx = build.calls[0]!.ctx;
  const handle = ctx.background!.handle;
  expect(replies).toEqual([{ sent: false, reason: "the call hasn't moved to the background yet" }]);
  expect(await ctx.background!.note("50%")).toEqual({ sent: true });
  expect(await ctx.background!.note("90%")).toEqual({ sent: true });
  expect(await ctx.background!.note("95%")).toEqual({ sent: false, reason: "a call sends at most 2 notes" });
  const notes = sendsOf(log).filter((sent) => sent.key !== null);
  expect(notes.map((sent) => [sent.key, sent.background])).toEqual([
    [`background:${handle}:1`, { handle, note: 1 }],
    [`background:${handle}:2`, { handle, note: 2 }],
  ]);
  expect(notes[0]).toMatchObject({
    value: { author: "build 1", parts: [{ type: "text", text: `build 1 (handle \`${handle}\`) is still running.\n\n50%` }] },
    by: { kind: "tool", name: "build", node: "loop#0/chat" },
  });
  expect(callOf(log, handle)).toMatchObject({ state: "open", notes: 2 });
  build.finish("done");
  await until(() => settled(log, handle));
  expect(await ctx.background!.note("late")).toEqual({ sent: false, reason: "the call has ended" });
});

/**
 * A chat loop of three turns that skips a turn whose messages are all actions and keeps them for
 * the next one, as `yian chat`'s `noted` does: `chat` reads the kept actions, then the new messages.
 */
const SKIPS_ACTION_ONLY_TURNS = `
id: bg
name: bg
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(Message)
nodes:
  loop:
    kind: loop
    input:
      m: \${input.m}
      noted: !list(Message) []
      said: !Optional(str) null
    times: 3
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.m}", take: all}}
      route:
        kind: case
        cases:
          - when: \${not all([len(e.parts) > 0 and all([p.type == "action" for p in e.parts]) for e in heard.output.events])}
            then: chat
      chat:
        kind: agent
        input: {noted: "\${input.noted}", got: "\${heard.output.events}"}
        prompt:
          - \${noted}
          - \${got}
        tools: [build]
        steer_inbox: \${input.m}
        background_tools: true
        output: !Optional(str)
    output:
      noted: \${input.noted + heard.output.events if chat.output == null else []}
      said: \${chat.output}
output: \${loop.output.said}
`;

test("a quiet note is an action signed by the label, and an action-only turn is skipped", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log, drive } = await chat(SKIPS_ACTION_ONLY_TURNS, { tools: { build: build.tool }, models: serving(model) }, "go");
  const ctx = build.calls[0]!.ctx;
  const handle = ctx.background!.handle;
  expect(await ctx.background!.note("checkpoint saved", { quiet: true })).toEqual({ sent: true });
  const value = sendsOf(log).at(-1)!.value;
  expect(value).toMatchObject({
    role: "user",
    author: "build 1",
    parts: [{ type: "action", tool: "background", summary: "checkpoint saved", arguments: { handle, tool: "build" } }],
  });
  expect(isActionMessage(value)).toBe(true);
  // The loop's take reads it, and the turn skips the agent: no model call.
  expect((await advance(drive)).status).toBe("waiting");
  expect(model.requests).toHaveLength(2);
});

test.each([
  ["a loud note moves", false, "steer"],
  ["a quiet note never moves", true, "window"],
] as const)("%s the agent's other calls still in their window", async (_name, quiet, moved) => {
  // `a` moves at once and sends a note just after; `b`, beside it, is still in its 1 s window.
  const noteOnMove = (ctx: ToolContext) =>
    ctx.background!.moved.addEventListener("abort", () => queueMicrotask(() => void ctx.background!.note("half way", { quiet })), { once: true });
  const a = slowTool({ wait: 0 }, {}, { name: "a", safe: true, onStart: noteOnMove });
  const b = slowTool({ wait: 1 }, {}, { name: "b", safe: true });
  const model = new ScriptedModel([callReply(["a", {}, "c1"], ["b", {}, "c2"]), textReply("started")], CONFIG);
  const { log } = await chat(chatLoop({ times: 2, tools: ["a", "b"] }), { tools: { a: a.tool, b: b.tool }, models: serving(model) }, "go");
  expect(sendsOf(log).at(-1)).toMatchObject({ key: `background:${handleOf(log, "c1")}:1` });
  // An action is no steer: `b` runs out its window.
  expect(yieldOf(stepsOf(log, "loop#0/chat"), "c2")).toMatchObject({ label: "b 1", moved });
  expect(resultText(stepsOf(log, "loop#0/chat"), "c2")!.includes("A new message came, so it moved early.")).toBe(!quiet);
});

test("a quiet note a skipped turn read is kept, and the next turn's request holds it", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("nothing new")], CONFIG);
  const { log, env, drive } = await chat(SKIPS_ACTION_ONLY_TURNS, { tools: { build: build.tool }, models: serving(model) }, "go");
  expect(await build.calls[0]!.ctx.background!.note("checkpoint saved", { quiet: true })).toEqual({ sent: true });
  expect((await advance(drive)).status).toBe("waiting"); // the take reads it; the turn is skipped
  await send(log, "m", userText("anything new?"), { env });
  await advance(drive);
  expect(model.requests).toHaveLength(3);
  const request = JSON.stringify(model.requests[2]);
  expect([request.includes("checkpoint saved"), request.includes("anything new?")]).toEqual([true, true]);
});

/**
 * A chat whose `build` call moved at once and still runs, while the run waits at its take; `notes`
 * hears each note's `onNote`, and the model answers each later turn.
 */
async function movedCallWithNotes(times = 3) {
  const build = slowTool({ wait: 0 });
  const notes: NoteEvent[] = [];
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), ...Array.from({ length: times }, () => textReply("heard"))], CONFIG);
  const options = { tools: { build: build.tool }, models: serving(model), background: { onNote: (note: NoteEvent) => void notes.push(note) } };
  const { log, env, drive } = await chat(chatLoop({ times }), options, "go");
  const ctx = build.calls[0]!.ctx;
  return { log, env, drive, build, notes, model, ctx, H: ctx.background!.handle };
}

/** Run `body`, collecting the process's warnings, which the owner of background calls raises. */
async function processWarnings(body: (warned: string[]) => Promise<void>): Promise<string[]> {
  const warned: string[] = [];
  const listen = (warning: Error) => void warned.push(warning.message);
  process.on("warning", listen);
  try {
    await body(warned);
  } finally {
    process.off("warning", listen);
  }
  return warned;
}

test("a closed inbox settles the call refused, with its result, and the host hears of it", async () => {
  const { log, env, build, notes, H } = await movedCallWithNotes();
  await close(log, "m", { env });
  build.finish("late");
  await until(() => settled(log, H));
  expect(readRunLog(log).at(-1)!.record).toBeInstanceOf(BackgroundSettledRecord);
  expect(callOf(log, H)).toMatchObject({ outcome: "done", delivered: "refused" });
  expect(resultOf(log, H)).toBe("late");
  await until(() => notes.length > 0);
  expect(notes).toEqual([{ log, handle: H, kind: "refused", quiet: false, seq: readRunLog(log).at(-1)!.seq, outcome: "done" }]);
});

test("an end note refused key_reused settles refused, so the handle never stays open, with a warning", async () => {
  const { log, env, build, H } = await movedCallWithNotes();
  await send(log, "m", userText("mine"), { env, key: `background:${H}:end` }); // a host took the key first
  const warned = await processWarnings(async (seen) => {
    build.finish("done");
    await until(() => settled(log, H) && seen.length > 0);
  });
  expect(callOf(log, H)).toMatchObject({ state: "settled", delivered: "refused" });
  expect(warned).toEqual([expect.stringContaining("was refused (key_reused), so it settles refused")]);
});

test("while notes are held, an end settles held with its result, and no note goes out", async () => {
  const { log, build, notes, H } = await movedCallWithNotes();
  const hold = await holdNotes(log);
  build.finish("done");
  await until(() => settled(log, H));
  expect(callOf(log, H)).toMatchObject({ outcome: "done", delivered: "held" });
  expect(resultOf(log, H)).toBe("done");
  expect(sendsOf(log).filter((send) => send.key === `background:${H}:end`)).toEqual([]);
  await until(() => notes.length > 0);
  expect(notes).toEqual([{ log, handle: H, kind: "held", quiet: false, seq: readRunLog(log).at(-1)!.seq, outcome: "done" }]);
  await hold.release();
});

test("a hold withholds each unread note by its seq and its own by, and one that lands while held; the call owes them", async () => {
  const { log, drive, ctx, H } = await movedCallWithNotes();
  await ctx.background!.note("40%");
  await advance(drive); // the next turn reads it
  await ctx.background!.note("50%"); // sent, unread: the run waits at its take
  const noteSeq = sendsOf(log).at(-1)!.seq;
  const hold = await holdNotes(log);
  expect(readRunLog(log).at(-1)!.record).toMatchObject({ inbox: "m", events: [noteSeq], by: { kind: "tool", name: "build", node: "loop#0/chat" } });
  expect(callOf(log, H)).toMatchObject({ state: "open", owed: [noteSeq] });
  expect(await ctx.background!.note("60%")).toEqual({ sent: true });
  const later = sendsOf(log).at(-1)!.seq;
  expect(readRunLog(log).at(-1)!.record).toMatchObject({ events: [later] });
  expect(callOf(log, H)!.owed).toEqual([noteSeq, later]);
  await hold.release();
});

test("the last release sends each owed note again, once; a held end goes as its end note", async () => {
  const { log, ctx, build, notes, H } = await movedCallWithNotes();
  await ctx.background!.note("50%");
  const noteSeq = sendsOf(log).at(-1)!.seq;
  const [outer, inner] = [await holdNotes(log), await holdNotes(log)];
  build.finish("done");
  await until(() => settled(log, H));
  const endSeq = readRunLog(log).at(-1)!.seq; // background_settled{held}
  await inner.release(); // the outer hold still stands
  expect(sendsOf(log).at(-1)!.seq).toBe(noteSeq);
  await outer.release();
  const again = sendsOf(log).slice(-2);
  expect(again.map((send) => [send.key, send.background])).toEqual([
    [`background:${H}:end:again:${noteSeq}`, { handle: H, again: noteSeq }],
    [`background:${H}:end:again:${endSeq}`, { handle: H, again: endSeq }],
  ]);
  expect(again[0]!.value).toMatchObject({ parts: [{ text: `build 1 (handle \`${H}\`) is still running.\n\n50%` }] });
  expect(again[1]!.value).toMatchObject({ parts: [{ text: expect.stringContaining(`build 1 (handle \`${H}\`) ended after`) }] });
  expect(callOf(log, H)!.owed).toEqual([]);
  expect(notes.map((note) => [note.kind, note.seq])).toEqual([["note", noteSeq], ["held", endSeq], ["note", again[0]!.seq], ["end", again[1]!.seq]]);
  const count = sendsOf(log).length;
  await outer.release();
  expect(sendsOf(log)).toHaveLength(count);
});

test("a host withdraw that takes a call's end note leaves it withdrawn, and yian never sends it again", async () => {
  const { log, env, build, notes, H } = await movedCallWithNotes();
  build.finish("done");
  await until(() => settled(log, H) && notes.length === 1);
  const endSeq = callOf(log, H)!.settledAt!;
  const taken = await withdraw(log, "m", { env }); // no by: every unread send
  expect(taken.map((event) => [event.seq, event.by])).toEqual([[endSeq, { kind: "tool", name: "build", run: expect.any(String), node: "loop#0/chat" }]]);
  expect(callOf(log, H)).toMatchObject({ delivered: "withdrawn", owed: [] });
  expect(backgroundCalls(log).map((call) => [call.handle, call.state])).toEqual([[H, "withdrawn"]]);
  expect(notes.at(-1)).toEqual({ log, handle: H, kind: "taken", quiet: false, seq: endSeq, outcome: "done" });
  // A hold has nothing left to withhold, and its release nothing to send.
  const records = readRunLog(log).length;
  await (await holdNotes(log)).release();
  expect(readRunLog(log)).toHaveLength(records);
});

test("a host withdraw through the engine moving the run takes a note too, and the host hears of it", async () => {
  const build = slowTool({ wait: 0 });
  const notes: NoteEvent[] = [];
  let log = "";
  let runEnv = env;
  // Runs after `build` moved: its end note lands while the agent runs, and the host takes it back.
  const lookup = tool({
    name: "lookup",
    description: "Look.",
    parameters: { type: "object" },
    execute: async () => {
      const handle = build.calls[0]!.ctx.background!.handle;
      build.finish("done");
      await until(() => notes.length === 1);
      await withdraw(log, "m", { env: runEnv, events: [callOf(log, handle)!.settledAt!] });
      return "found";
    },
  });
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["lookup", {}, "c2"]), textReply("started")], CONFIG);
  const flow = await loadFlow(chatLoop({ times: 2, tools: ["build", "lookup"] }));
  log = freshLog();
  runEnv = hostEnv(dirname(log));
  const drive = { env: runEnv, log, tools: { build: build.tool, lookup }, models: serving(model), background: { onNote: (note: NoteEvent) => void notes.push(note) } };
  await runFlow(flow, {}, drive);
  await send(log, "m", userText("go"), { env: runEnv });
  expect((await advance(drive)).status).toBe("waiting");
  const handle = handleOf(log, "c1");
  expect(notes.map((note) => note.kind)).toEqual(["end", "taken"]);
  expect(callOf(log, handle)).toMatchObject({ delivered: "withdrawn" });
  // The agent never read it.
  expect(model.requests[1]!.messages.some((message) => message.text().includes("ended after"))).toBe(false);
});

test("onNote runs in the owner's process for each note; an advance that omits it keeps it, null clears it, and one that throws is warned of", async () => {
  const { drive, ctx, notes } = await movedCallWithNotes(10);
  expect(await ctx.background!.note("first")).toEqual({ sent: true });
  await advance({ ...drive, background: {} }); // a turn reads it
  expect(await ctx.background!.note("still here")).toEqual({ sent: true });
  expect(notes.map((note) => [note.kind, note.quiet, note.outcome])).toEqual([["note", false, null], ["note", false, null]]);
  await advance({ ...drive, background: { onNote: null } });
  expect(await ctx.background!.note("unheard")).toEqual({ sent: true });
  expect(notes).toHaveLength(2);
  const throwing = () => {
    throw new Error("host bug");
  };
  const warned = await processWarnings(async (seen) => {
    await advance({ ...drive, background: { onNote: throwing } });
    expect(await ctx.background!.note("warned")).toEqual({ sent: true }); // never fatal
    await until(() => seen.length > 0);
  });
  expect(warned).toEqual(["a host's onNote for background call build 1 threw: host bug"]);
});

test("a note withheld while the host lets the notes go is sent again, and the agent reads it once", async () => {
  const { log, drive, ctx, build, H, model } = await movedCallWithNotes();
  const hold = await holdNotes(log);
  // The host releases as the withhold's withdraw is about to land.
  const sent = await withAppendHook(
    (_log, record) => void (record instanceof InboxWithdrawnRecord && hold.release()),
    () => ctx.background!.note("50%"),
  );
  expect(sent).toEqual({ sent: true });
  await until(() => sendsOf(log).some((send) => send.key?.startsWith(`background:${H}:end:again:`) === true));
  expect(callOf(log, H)!.owed).toEqual([]);
  build.finish("done");
  await until(() => settled(log, H));
  await advance(drive);
  const reads = model.requests.filter((request) => JSON.stringify(request).includes("50%"));
  expect(reads.length).toBeGreaterThan(0);
  expect(sendsOf(log).filter((send) => JSON.stringify(send.value).includes("50%"))).toHaveLength(2); // the note and its resend
});

test("an end withheld twice, whose second resend a host takes, reads withdrawn", async () => {
  const { log, env, build, notes, H } = await movedCallWithNotes();
  build.finish("done");
  await until(() => settled(log, H) && notes.length === 1);
  await (await holdNotes(log)).release();
  const first = sendsOf(log).at(-1)!;
  await (await holdNotes(log)).release();
  const second = sendsOf(log).at(-1)!;
  expect(second.key).toBe(`background:${H}:end:again:${first.seq}`);
  const taken = await withdraw(log, "m", { env });
  expect(taken.map((event) => event.seq)).toEqual([second.seq]);
  expect(callOf(log, H)).toMatchObject({ delivered: "withdrawn", endSent: second.seq });
  // The run's own fold, on replay, reads the same.
  expect(replayLog(log, await loadFlow(chatLoop({ times: 3 }))).background.calls.get(H)).toEqual(callOf(log, H));
  expect(notes.at(-1)).toMatchObject({ kind: "taken", seq: second.seq });
});

test("a withdraw by the call's own by outside a hold owes the note, and it goes again at once", async () => {
  const { log, env, ctx, H } = await movedCallWithNotes();
  await ctx.background!.note("50%");
  const note = sendsOf(log).at(-1)!;
  const taken = await withdraw(log, "m", { env, by: note.by });
  expect(taken.map((event) => event.seq)).toEqual([note.seq]);
  await until(() => sendsOf(log).at(-1)!.key === `background:${H}:end:again:${note.seq}`);
  expect(callOf(log, H)!.owed).toEqual([]);
});

test("a claimed end is shown in the claimer's result, which settles the call shown, and no note goes", async () => {
  const build = slowTool({ wait: 0 });
  const read = tool({
    name: "read",
    description: "Read a build's end.",
    parameters: { type: "object" },
    execute: async (_args, ctx) => {
      const claim = ctx.backgroundCalls!.claim(ctx.backgroundCalls!.list()[0]!.handle);
      build.finish("exit 0");
      const { text } = await claim.ended;
      claim.show();
      return `read: ${text}`;
    },
  });
  const handle = "r/loop#0/chat/2/0";
  const replies = [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), callReply(["background_wait", { handles: [handle] }, "c3"])];
  const model = new ScriptedModel([...replies, textReply("done")], CONFIG);
  const flow = chatLoop({ times: 2, tools: ["build", "read"] });
  const { log } = await chat(flow, { runId: "r", tools: { build: build.tool, read }, models: serving(model) }, "go");
  expect(handleOf(log, "c1")).toBe(handle);
  const step = stepsOf(log, "loop#0/chat").find((each) => each["call_id"] === "c2")!;
  expect(step["shows"]).toEqual([{ handle, outcome: "done" }]);
  expect(step["output"]).toBe(`read: build 1 (handle \`${handle}\`) ended after 0 s: done.\n\nexit 0`);
  const seq = readRunLog(log).find(({ record }) => record instanceof NodeStepRecord && record.step["call_id"] === "c2")!.seq;
  expect(callOf(log, handle)).toMatchObject({ state: "settled", outcome: "done", delivered: "shown", settledAt: seq });
  await settleTicks();
  expect(sendsOf(log).filter((sent) => sent.key?.startsWith("background:"))).toEqual([]);
  // background_wait reads the output that showed it from the log.
  expect(resultText(stepsOf(log, "loop#0/chat"), "c3")).toBe(`build 1 (handle \`${handle}\`) has ended: done.\n\n${step["output"]}`);
});

test("background_wait reads an end note's whole result from the run log", async () => {
  const build = slowTool({ wait: 0 });
  const handle = "r/loop#0/chat/2/0";
  const model = new ScriptedModel(
    [callReply(["build", {}, "c1"]), textReply("started"), callReply(["background_wait", { handles: [handle] }, "w1"]), textReply("read it")],
    CONFIG,
  );
  // Its note is cut at 5 characters.
  const env = hostEnv(dir, { YIAN_BACKGROUND_NOTE_CHARS: "5" });
  const { log, drive } = await chat(chatLoop({ times: 2 }), { runId: "r", tools: { build: build.tool }, models: serving(model), env }, "go");
  build.finish("x".repeat(20));
  await until(() => settled(log, handle));
  expect(sendsOf(log).at(-1)!.value).toMatchObject({ parts: [{ text: expect.stringContaining("… cut at 5 characters; background_wait with its handle returns all of it") }] });
  await advance(drive);
  expect(resultText(stepsOf(log, "loop#1/chat"), "w1")).toBe(`build 1 (handle \`${handle}\`) has ended: done.\n\n${"x".repeat(20)}`);
});

test("a claim lapses when its claimer settles without showing it, an error result included, and the end goes as a note once", async () => {
  const build = slowTool({ wait: 0 }, {}, { safe: true });
  // `peek` claims build 1 and returns at once; `fumble` claims build 2, ends both, shows build 2, then reports an error.
  const peek = tool({ name: "peek", description: "Peek.", parameters: { type: "object" }, execute: (_args, ctx) => {
    ctx.backgroundCalls!.claim(ctx.backgroundCalls!.list()[0]!.handle);
    return "peeked";
  } });
  const fumble = tool({ name: "fumble", description: "Fumble.", parameters: { type: "object" }, execute: async (_args, ctx) => {
    const claim = ctx.backgroundCalls!.claim(ctx.backgroundCalls!.list()[1]!.handle);
    build.finish("one");
    build.finish("two");
    await claim.ended;
    claim.show();
    throw new ReportedToolError("dropped it");
  } });
  const model = new ScriptedModel(
    [callReply(["build", {}, "c1"], ["build", {}, "c2"]), callReply(["peek", {}, "c3"]), callReply(["fumble", {}, "c4"]), textReply("done")],
    CONFIG,
  );
  const flow = chatLoop({ times: 2, tools: ["build", "peek", "fumble"] });
  const { log } = await chat(flow, { tools: { build: build.tool, peek, fumble }, models: serving(model) }, "go");
  const [h1, h2] = [handleOf(log, "c1"), handleOf(log, "c2")];
  await until(() => settled(log, h1) && settled(log, h2));
  await settleTicks();
  expect(stepsOf(log, "loop#0/chat").find((step) => step["call_id"] === "c4")).not.toHaveProperty("shows");
  expect(sendsOf(log).filter((sent) => sent.key?.endsWith(":end")).map((sent) => sent.key)).toEqual([`background:${h1}:end`, `background:${h2}:end`]);
  expect([callOf(log, h1)!.delivered, callOf(log, h2)!.delivered]).toEqual(["note", "note"]);
});

/** The keys of the run log's background sends: end notes, notes and owed notes. */
const backgroundKeys = (log: string) => sendsOf(log).flatMap((sent) => (sent.key?.startsWith("background:") ? [sent.key] : []));

/** Start a two-turn chat loop granting `tools` on a fresh log, with `replies`, and send `go`; the caller advances it. */
async function waitingChat(tools: Record<string, ToolEntry>, replies: ScriptedReply[]) {
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const drive = { env, log, tools, models: serving(new ScriptedModel(replies, CONFIG)) };
  await runFlow(await loadFlow(chatLoop({ times: 2, tools: Object.keys(tools) })), {}, drive);
  await send(log, "m", userText("go"), { env });
  return { log, env, drive };
}

/** A tool `read` that claims the agent's first open call and hands its claim to `use`, returning what `use` returns. */
const reader = (use: (claim: BackgroundClaim, ctx: ToolContext) => Promise<string>, background: BackgroundOptions | null = null) =>
  tool({
    name: "read",
    description: "Read a build's end.",
    parameters: { type: "object" },
    background,
    execute: (_args, ctx) => use(ctx.backgroundCalls!.claim(ctx.backgroundCalls!.list()[0]!.handle), ctx),
  });

test("a claimer that moves to the background lets its claim go: the end goes as a note, and its ended still resolves", async () => {
  const build = slowTool({ wait: 0 });
  const claimed = Promise.withResolvers<void>();
  const seen = Promise.withResolvers<{ outcome: string }>();
  const read = reader(async (claim) => {
    claimed.resolve();
    seen.resolve(await claim.ended);
    claim.show(); // does nothing: the claimer moved
    return "read";
  }, { wait: 30 });
  const { log, env, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
  const running = advance(drive);
  await claimed.promise;
  await interrupt(log, "m", { env }); // moves `read` to the background
  await running;
  build.finish("exit 0");
  expect(await seen.promise).toMatchObject({ outcome: "done" });
  const h1 = handleOf(log, "c1");
  await until(() => settled(log, h1));
  expect(callOf(log, h1)!.delivered).toBe("note");
  expect(backgroundKeys(log).filter((key) => key.startsWith(`background:${h1}`))).toEqual([`background:${h1}:end`]);
});

test.each([true, false])("a claimed call a host cancels resolves its claimer's ended as cancelled; shown, its cancel note doesn't go (show: %p)", async (shows) => {
  const build = slowTool({ wait: 0 });
  const claimed = Promise.withResolvers<void>();
  const read = reader(async (claim) => {
    claimed.resolve();
    const end = await claim.ended;
    if (shows) claim.show();
    return `read: ${end.outcome}, ${end.text}`;
  });
  const { log, env, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
  const running = advance(drive);
  await claimed.promise;
  const h1 = handleOf(log, "c1");
  const { seq } = await cancelBackground(log, "m", { env, handles: [h1] });
  // While the claim stands, the note waits for its claimer's result.
  expect(cancelNotes(log)).toEqual([]);
  await running;
  await settleTicks();
  const step = stepsOf(log, "loop#0/chat").find((each) => each["call_id"] === "c2")!;
  expect(timeless(step["output"] as string)).toBe(`read: cancelled, build 1 (handle \`${h1}\`) was cancelled after N s: the host cancelled it.`);
  if (shows) {
    expect([step["shows"], cancelNotes(log)]).toEqual([[{ handle: h1, outcome: "cancelled" }], []]);
    expect(callOf(log, h1)).toMatchObject({ outcome: "cancelled", delivered: "shown", owed: [] });
  } else {
    expect([step["shows"] ?? null, cancelNotes(log).map((sent) => [sent.key, sent.background])]).toEqual([null, [[`background:${h1}:cancelled`, { handle: h1, again: seq! }]]]);
    expect(callOf(log, h1)).toMatchObject({ outcome: "cancelled", delivered: "none", owed: [] });
  }
});

test("a claimed call a host cancels, its claim lapsing unshown while a hold stands: the cancel note is owed, and goes once at the release", async () => {
  const build = slowTool({ wait: 0 });
  const claimed = Promise.withResolvers<void>();
  const answer = Promise.withResolvers<void>();
  const read = reader(async (claim) => {
    claimed.resolve();
    await claim.ended;
    await answer.promise;
    return "read";
  });
  const { log, env, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
  const running = advance(drive);
  await claimed.promise;
  const h1 = handleOf(log, "c1");
  const { seq } = await cancelBackground(log, "m", { env, handles: [h1] });
  const hold = await holdNotes(log);
  answer.resolve();
  await running;
  await settleTicks();
  expect([cancelNotes(log), callOf(log, h1)!.owed]).toEqual([[], [seq!]]);
  await hold.release();
  await settleTicks();
  expect(cancelNotes(log).map((sent) => [sent.key, sent.background])).toEqual([[`background:${h1}:end:again:${seq}`, { handle: h1, again: seq! }]]);
  expect(callOf(log, h1)!.owed).toEqual([]);
});

test("a call cancelled after its end reached its claimer, before show(), shows nothing and sends no end note, only its cancel note", async () => {
  const build = slowTool({ wait: 0 });
  const got = Promise.withResolvers<void>();
  const go = Promise.withResolvers<void>();
  const read = reader(async (claim) => {
    build.finish("exit 0");
    const { text } = await claim.ended;
    got.resolve();
    await go.promise;
    claim.show();
    return `read: ${text}`;
  });
  const warnings: string[] = [];
  const { log, env, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
  await withWarnings((message) => void warnings.push(message), async () => {
    const running = advance(drive);
    await got.promise;
    await cancelBackground(log, "m", { env, handles: [handleOf(log, "c1")] });
    go.resolve();
    await running;
    await settleTicks();
  });
  expect(stepsOf(log, "loop#0/chat").find((step) => step["call_id"] === "c2")).not.toHaveProperty("shows");
  expect(callOf(log, handleOf(log, "c1"))).toMatchObject({ outcome: "cancelled", delivered: "none" });
  expect([backgroundKeys(log), warnings]).toEqual([[`background:${handleOf(log, "c1")}:cancelled`], []]);
});

test("under a host's hold a shown end is shown, and an unshown one settles held and goes once at the release", async () => {
  for (const show of [true, false]) {
    const build = slowTool({ wait: 0 });
    const read = reader(async (claim) => {
      build.finish("exit 0");
      await claim.ended;
      if (show) claim.show();
      return "read";
    });
    const { log, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
    const hold = await holdNotes(log);
    await advance(drive);
    const h1 = handleOf(log, "c1");
    await until(() => settled(log, h1));
    await hold.release();
    await settleTicks();
    expect(callOf(log, h1)!.delivered).toBe(show ? "shown" : "held");
    expect(backgroundKeys(log)).toHaveLength(show ? 0 : 1);
  }
});

test("a cut right after the claimer's result that shows an end: the resume replays it, and no note goes", async () => {
  const build = slowTool({ wait: 0 });
  const read = reader(async (claim) => {
    build.finish("exit 0");
    const { text } = await claim.ended;
    claim.show();
    return `read: ${text}`;
  });
  const { log, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"])]);
  const shown = () => readRunLog(log).some(({ record }) => record instanceof NodeStepRecord && Object.hasOwn(record.step, "shows"));
  // The first append after the shows step is refused.
  const cut = () => {
    if (shown()) throw new Error("cut");
  };
  await withAppendHook(cut, () => expect(advance(drive)).rejects.toThrow("cut"));
  await advance({ ...drive, models: serving(new ScriptedModel([textReply("ok")], CONFIG)) });
  await settleTicks();
  const h1 = handleOf(log, "c1");
  expect([callOf(log, h1)!.delivered, backgroundKeys(log)]).toEqual(["shown", []]);
  const records = readRunLog(log);
  const flow = await loadFlow(chatLoop({ times: 2, tools: ["build", "read"] }));
  expect(replayLog(log, flow).background.calls.get(h1)).toEqual(backgroundOfLog(log).find((call) => call.handle === h1));
  expect(records.at(-1)!.seq).toBeGreaterThan(0);
});

test("a host stop while a claimer holds a claim settles the call once, whether its end came or not", async () => {
  for (const ended of [true, false]) {
    const build = slowTool({ wait: 0 });
    const waiting = Promise.withResolvers<void>();
    const read = reader(async (claim, ctx) => {
      if (ended) {
        build.finish("exit 0");
        await claim.ended;
      }
      waiting.resolve();
      return await new Promise((_resolve, reject) => ctx.signal.addEventListener("abort", () => reject(ctx.signal.reason)));
    });
    const stop = new AbortController();
    const { log, drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"])]);
    const running = advance({ ...drive, signal: stop.signal });
    await waiting.promise;
    stop.abort(new Error("stop"));
    await expect(running).rejects.toThrow("stop");
    if (!ended) build.finish("late");
    await settleTicks();
    const h1 = handleOf(log, "c1");
    expect(callOf(log, h1)!.state).toBe("settled");
    // The stop aborts the claimer, whose claim lapses unshown: an end that came goes as its note,
    // and the stop finds the call settled; else the stop cancels it, and its cancel note goes.
    expect(backgroundKeys(log)).toEqual([`background:${h1}:${ended ? "end" : "cancelled"}`]);
  }
});

test("list() reads a claimed call whose end came here as here, until its claimer settles", async () => {
  const build = slowTool({ wait: 0 }, {}, { onStart: (ctx) => ctx.background?.progress("90%") });
  let listed: unknown = null;
  const read = reader(async (claim, ctx) => {
    build.finish("exit 0");
    await claim.ended;
    const { here, progress, held } = ctx.backgroundCalls!.list()[0]!;
    listed = { here, progress, held };
    claim.show();
    return "read";
  });
  const { drive } = await waitingChat({ build: build.tool, read }, [callReply(["build", {}, "c1"]), callReply(["read", {}, "c2"]), textReply("ok")]);
  await advance(drive);
  expect(listed).toEqual({ here: true, progress: "90%", held: false });
});

test("a crash between background_cancel's record and its result: the resend finds the call cancelled and says so", async () => {
  const flow = await loadFlow(chatLoop({ times: 2 }));
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const build = slowTool({ wait: 0 });
  const handle = "r/loop#0/chat/2/0";
  const replies = [callReply(["build", {}, "c1"]), callReply(["background_cancel", { handle }, "x1"])];
  const first = { env, log, tools: { build: build.tool }, models: serving(new ScriptedModel(replies, CONFIG)) };
  // The cancel's result is refused, as a crash right after its record would leave it.
  const cut = (_log: RunLog, record: unknown) => {
    if (record instanceof NodeStepRecord && record.step["call_id"] === "x1") throw new Error("cut");
  };
  await withAppendHook(cut, async () => {
    await runFlow(flow, {}, { ...first, runId: "r" });
    await send(log, "m", userText("go"), { env });
    await expect(advance(first)).rejects.toThrow("cut");
  });
  expect(readRunLog(log).filter(({ record }) => record instanceof BackgroundCancelledRecord)).toHaveLength(1);
  await advance({ env, log, tools: { build: build.tool }, models: serving(new ScriptedModel([textReply("done")], CONFIG)) });
  expect(resultText(stepsOf(log, "loop#0/chat"), "x1")).toBe("build 1 has already ended: cancelled.");
  expect(readRunLog(log).filter(({ record }) => record instanceof BackgroundCancelledRecord)).toHaveLength(1);
});

/** The chat loop with `build` and `stall`, its agent waiting on its moved `build` call with `background_wait`; the caller cancels or stops. */
async function waitingOnBuild(signal: AbortSignal | null = null) {
  const build = slowTool({ wait: 0 });
  const replies = [callReply(["build", {}, "c1"]), callReply(["background_wait", { seconds: 30 }, "w1"]), textReply("ok")];
  const { log, env, drive } = await waitingChat({ build: build.tool, stall: slowTool(null, {}, { name: "stall" }).tool }, replies);
  const running = advance({ ...drive, ...(signal === null ? {} : { signal }) });
  const waits = () => stepsOf(log, "loop#0/chat").some((step) => JSON.stringify(step["output"] ?? null).includes("background_wait"));
  await until(waits);
  await settleTicks();
  return { log, env, running, H: handleOf(log, "c1"), wait: () => stepsOf(log, "loop#0/chat").find((each) => each["call_id"] === "w1") };
}

test("background_wait on a call a host cancels while it waits shows the cancel, with why and when, and the cancel note doesn't go", async () => {
  const { log, env, running, H, wait } = await waitingOnBuild();
  await cancelBackground(log, "m", { env, handles: [H] });
  await running;
  await settleTicks();
  expect(timeless(wait()!["output"] as string)).toBe(`build 1 (handle \`${H}\`) was cancelled after N s: the host cancelled it.`);
  expect([wait()!["shows"], cancelNotes(log)]).toEqual([[{ handle: H, outcome: "cancelled" }], []]);
  expect(callOf(log, H)).toMatchObject({ outcome: "cancelled", delivered: "shown", owed: [] });
});

test("an interrupt that cancels, or a stop, while background_wait waits aborts the wait, which shows nothing, and the cancel note goes", async () => {
  const pressed = await waitingOnBuild();
  const { seq } = await interrupt(pressed.log, "m", { env: pressed.env, cancelBackground: true });
  await pressed.running;
  await settleTicks();
  expect(pressed.wait()!["shows"]).toBeUndefined();
  expect(cancelNotes(pressed.log).map((sent) => [sent.key, sent.background])).toEqual([[`background:${pressed.H}:cancelled`, { handle: pressed.H, again: seq! }]]);
  expect(callOf(pressed.log, pressed.H)).toMatchObject({ outcome: "cancelled", why: "interrupt", owed: [] });
  const stop = new AbortController();
  const stopped = await waitingOnBuild(stop.signal);
  stop.abort(new Error("stop"));
  expect(((await rejected(stopped.running)) as Error).message).toBe("stop");
  const cancel = lastCancel(stopped.log) as BackgroundCancelledRecord;
  expect(cancel.why).toBe("stop");
  expect(cancelNotes(stopped.log).map((sent) => sent.key)).toEqual([`background:${stopped.H}:cancelled`]);
  expect(callOf(stopped.log, stopped.H)!.owed).toEqual([]);
});

test("two agents on one steer inbox wait on one call: the second reads that another call waits on it", async () => {
  const build = slowTool({ wait: 0 });
  // `b` starts beside `a`, and waits until `a`'s background_wait holds the call's claim: the call
  // claims as it starts.
  const started: string[] = [];
  const onEvent = (event: unknown) => void (event instanceof ToolCallStarted && started.push(event.toolCallId));
  const holding = () => started.includes("w1");
  const gatekeep = tool({
    name: "gatekeep",
    description: "Wait for a.",
    parameters: { type: "object" },
    execute: async () => {
      await until(holding);
      await settleTicks();
      return "go";
    },
  });
  const a = new ScriptedModel([callReply(["build", {}, "c1"]), callReply(["background_wait", { seconds: 30 }, "w1"]), textReply("a done")], CONFIG);
  const b = new ScriptedModel([callReply(["gatekeep", {}, "g1"]), callReply(["background_wait", { seconds: 1 }, "w2"]), textReply("b done")], CONFIG);
  // Each agent's requests go to its own script: `b`'s prompt is "go on".
  const model: ChatModel = {
    provider: "openai",
    model: "test-model",
    stream: (request, options) => (JSON.stringify(request.messages).includes("go on") ? b : a).stream(request, options),
  };
  const flow = TWO_AGENTS_ONE_INBOX.replace("    depends_on: [a]\n", "    depends_on: [heard]\n")
    .replace("    tools: [build]\n    steer_inbox: ${input.m}\n    background_tools: true\n    output: !Optional(str)\n  rest", "    tools: [gatekeep]\n    steer_inbox: ${input.m}\n    background_tools: true\n    output: !Optional(str)\n  rest")
    .replace("depends_on: [b]", "depends_on: [a, b]");
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const drive = { env, log, tools: { build: build.tool, gatekeep }, models: serving(model), onEvent };
  await runFlow(await loadFlow(flow), {}, { ...drive, runId: "r" });
  await send(log, "m", userText("go"), { env });
  const running = advance(drive);
  await until(() => stepsOf(log, "b").some((step) => step["call_id"] === "w2"));
  build.finish("built");
  await running;
  const handle = "r/a/2/0";
  expect(resultText(stepsOf(log, "b"), "w2")).toBe(
    `Still running after 1 s: build 1.\nbuild 1 (handle \`${handle}\`) is still running; another call is waiting on it.`,
  );
  expect(resultText(stepsOf(log, "a"), "w1")).toStartWith(`build 1 (handle \`${handle}\`) ended after`);
  expect(callOf(log, handle)!.delivered).toBe("shown");
});

test("a cut end note says background_wait with the call's handle returns all of it; a wait with none finds nothing open", async () => {
  const build = slowTool({ wait: 0 });
  const handle = "r/loop#0/chat/2/0";
  const replies = [callReply(["build", {}, "c1"]), textReply("started"), callReply(["background_wait", {}, "w1"]), textReply("read it")];
  const env = hostEnv(dir, { YIAN_BACKGROUND_NOTE_CHARS: "5" });
  const { log, drive } = await chat(chatLoop({ times: 2 }), { runId: "r", tools: { build: build.tool }, models: serving(new ScriptedModel(replies, CONFIG)), env }, "go");
  build.finish("x".repeat(20));
  await until(() => settled(log, handle));
  expect((sendsOf(log).at(-1)!.value["parts"] as { text: string }[])[0]!.text).toEndWith("… cut at 5 characters; background_wait with its handle returns all of it");
  await advance(drive);
  expect(resultText(stepsOf(log, "loop#1/chat"), "w1")).toBe("No background calls are open.");
});

test("disposeBackground detaches: the calls abort with BackgroundDetached and their handles stay open", async () => {
  const { log, build } = await movedCallWithNotes();
  await disposeBackground(log);
  expect(build.calls[0]!.ctx.signal.reason).toBeInstanceOf(BackgroundDetached);
  expect(backgroundOfLog(log).map((call) => call.state)).toEqual(["open"]);
  build.finish("too late");
  await settleTicks();
  expect(sendsOf(log).filter((send) => send.key?.startsWith("background:"))).toEqual([]);
  await disposeBackground(); // every log; nothing left, no throw
});

test("disposeBackground waits for one try at a busy log at most, not for a send's further ones", async () => {
  const { log, build } = await movedCallWithNotes();
  const { resume } = JsonlRunLog;
  let tries = 0;
  let detached: Promise<void> | null = null;
  const spy = spyOn(JsonlRunLog, "resume").mockImplementation((...args) => {
    tries += 1;
    detached ??= disposeBackground(log);
    return Reflect.apply(resume, JsonlRunLog, args);
  });
  const holder = lockFile(`${realpathSync(log)}.lock`);
  try {
    build.finish("built");
    await until(() => detached !== null);
    await detached;
    expect(tries).toBe(1);
  } finally {
    spy.mockRestore();
    holder.release();
  }
  expect(backgroundSends(log)).toEqual([]);
});

test("an owner learns of a cancel made by another process and aborts its call", async () => {
  const log = freshLog();
  const child = spawnChild("yian-background-child.ts", [log, "move-and-wait"]);
  try {
    expect(await child.line()).toBe("moved");
    await cancelBackground(log, "m", { env: hostEnv(dirname(log)) });
    // The cancel's note goes from here, where it was recorded, though this process runs no call.
    const handle = handleOf(log, "c1");
    expect(cancelNotes(log).map((sent) => sent.key)).toEqual([`background:${handle}:cancelled`]);
    expect(await child.line()).toBe("aborted: BackgroundCancelled host");
    expect(await child.exited).toBe(0);
    expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]); // it let its lease go
    expect([cancelNotes(log).length, callOf(log, handle)!.owed]).toEqual([1, []]);
  } finally {
    child.kill();
  }
}, 30_000);

test("an owner learns that another process ended the run, once the log is at rest, and aborts its call", async () => {
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const child = spawnChild("yian-background-child.ts", [log, "move-and-wait"]);
  try {
    expect(await child.line()).toBe("moved");
    await send(log, "m", userText("last"), { env });
    const models = serving(new ScriptedModel([textReply("bye")], CONFIG));
    // The loop's second turn answers, which ends the run here, in this process.
    expect((await advance({ log, env, tools: { build: slowTool({ wait: 0 }).tool }, models })).status).toBe("succeeded");
    expect(await child.line()).toBe("aborted: BackgroundCancelled run_end");
    expect(await child.exited).toBe(0);
    expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]);
  } finally {
    child.kill();
  }
}, 30_000);

test("a run that ends lists the background calls its end cancelled, and inspectRun shows them", async () => {
  const { log, env, drive, H } = await movedCallWithNotes(2);
  await send(log, "m", userText("last"), { env });
  const result = await advance(drive); // the turn's answer ends the run
  expect(result.status).toBe("succeeded");
  expect(result.background.map((call) => [call.handle, call.outcome, call.state, call.delivered, call.live])).toEqual([[H, "cancelled", "settled", "none", false]]);
  expect(inspectRun(log).background.map((call) => [call.state, call.outcome])).toEqual([["settled", "cancelled"]]);
  expect(inspectRun(log, { flow: await loadRecordedFlow(log) }).background.map((call) => call.state)).toEqual(["settled"]);
  expect((await advance(drive)).background.map((call) => call.handle)).toEqual([H]); // an ended run's result, again
});

test("a cancelled run lists the background calls its end cancelled; a waiting run's open calls read live", async () => {
  const { log, env, drive, H } = await movedCallWithNotes();
  expect(inspectRun(log).background.map((call) => [call.state, call.live])).toEqual([["open", true]]);
  await cancel(log);
  const result = await advance(drive);
  expect([result.status, result.background.map((call) => [call.handle, call.outcome, call.live])]).toEqual(["cancelled", [[H, "cancelled", false]]]);
});

test("backgroundCalls lists open and owed calls, and whether each owner's lease is held; a held end that went is no longer listed", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["build", {}, "c2"]), textReply("started")], CONFIG);
  const { log } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  const [H1, H2] = [handleOf(log, "c1"), handleOf(log, "c2")];
  const hold = await holdNotes(log);
  build.finish("built"); // the first call ends while held: it settles held, its end owed
  await until(() => settled(log, H1));
  expect(backgroundCalls(log).map((call) => [call.handle, call.state, call.live])).toEqual([[H1, "owed", true], [H2, "open", true]]);
  await hold.release();
  await until(() => inspectRun(log).background[0]!.state === "held"); // its held end went after all
  expect(backgroundCalls(log).map((call) => [call.handle, call.state])).toEqual([[H2, "open"]]);
  await disposeBackground(log);
  expect(inspectRun(log).background.map((call) => [call.state, call.live])).toEqual([["held", false], ["open", false]]);
  expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]); // nothing left behind
});

/** The background sends of the run log at `log`, as `[key, background]`. */
const backgroundSends = (log: string) => sendsOf(log).flatMap((sent) => (sent.key?.startsWith("background:") ? [[sent.key, sent.background]] : []));

/** The sends of the run log at `log` that send an owed note again, in order, each as `owedNotes` lists its note. */
const sentAgain = (log: string): unknown[] =>
  sendsOf(log).flatMap(({ background, inbox, key, value }) =>
    background !== null && "again" in background ? [{ seq: background.again, inbox, key, quiet: isActionMessage(value), message: value }] : [],
  );

/** What `sentAgain` compares of the notes `owedNotes` listed. */
const asSent = (owed: readonly OwedNote[]): unknown[] => owed.map(({ seq, inbox, key, quiet, message }) => ({ seq, inbox, key, quiet, message }));

/** The seqs of the sends of the run log at `log` that a withdraw took back. */
const takenBack = (log: string): number[] => readRunLog(log).flatMap(({ record }) => (record instanceof InboxWithdrawnRecord ? record.events : []));

/** Advance the run at `drive.log` as a process started afresh does, this one's calls and holds gone. */
async function afterRestart(drive: { log: string }, hold: { release(): Promise<void> }) {
  await disposeBackground(drive.log);
  await hold.release();
  return advance(drive as Parameters<typeof advance>[0]);
}

test("owedNotes gives the notes a resume sends first, message for message: an open call's notes, an end and a cancel, and none that was read", async () => {
  const [build, check, lint] = ["build", "check", "lint"].map((name) => slowTool({ wait: 0 }, {}, { name }));
  const started = callReply(["build", {}, "c1"], ["check", {}, "c2"], ["lint", {}, "c3"]);
  const model = new ScriptedModel([started, textReply("started"), textReply("heard"), textReply("heard")], CONFIG);
  const tools = { build: build!.tool, check: check!.tool, lint: lint!.tool };
  const notes: NoteEvent[] = [];
  const background = { onNote: (note: NoteEvent) => void notes.push(note) };
  const { log, env, drive } = await chat(chatLoop({ tools: Object.keys(tools), times: 4 }), { tools, models: serving(model), background }, "go");
  const [open, ended, cancelled] = ["c1", "c2", "c3"].map((id) => handleOf(log, id)) as [string, string, string];
  const { note } = build!.calls[0]!.ctx.background!;
  await note("10%");
  await advance(drive); // a turn reads it
  await note("20%"); // unread, so the hold takes it back
  const hold = await holdNotes(log);
  await note("30%", { quiet: true });
  check!.finish("all green");
  await until(() => settled(log, ended));
  await cancelBackground(log, "m", { env, handles: [cancelled] });

  const before = readFileSync(log, "utf8");
  const owed = owedNotes(log);
  expect(owed.map(({ handle, label, kind }) => [handle, label, kind])).toEqual([
    [open, "build 1", "note"],
    [open, "build 1", "note"],
    [ended, "check 1", "end"],
    [cancelled, "lint 1", "cancel"],
  ]);
  expect(owed.map(({ message }) => message.author)).toEqual(["build 1", "build 1", "check 1", "lint 1"]);
  expect(owed[2]!.message.parts).toEqual([{ type: "text", text: `check 1 (handle \`${ended}\`) ended: done.\n\nall green` }]);
  // The hold took back the one note it found unread; the log holds no send of the others.
  expect(owed.map(({ withdrawn }) => withdrawn)).toEqual([true, true, false, false]);
  expect(owed.filter(({ withdrawn }) => withdrawn).map(({ seq }) => seq)).toEqual(takenBack(log));
  expect(owed.map(({ quiet }) => quiet)).toEqual([false, true, false, true]);
  expect(readFileSync(log, "utf8")).toBe(before);

  await afterRestart(drive, hold);
  expect(sentAgain(log)).toEqual(asSent(owed));
  // The host hears of each as loud or quiet, as the list said.
  const heard = new Map(notes.map(({ seq, quiet }) => [seq, quiet]));
  expect(sendsOf(log).flatMap(({ background, seq }) => (background !== null && "again" in background ? [heard.get(seq)] : []))).toEqual([false, true, false, true]);
  // The resume takes the calls up one by one: the open one, whose tool isn't resumable, got its lost note in between.
  const kinds = backgroundSends(log).slice(-5).map(([key]) => String(key).replace(/:\d+$/, ""));
  expect(kinds).toEqual([`background:${open}:end:again`, `background:${open}:end:again`, `background:${open}:lost`, `background:${ended}:end:again`, `background:${cancelled}:end:again`]);
  expect(owedNotes(log)).toEqual([]);
});

/** What a cut end note says after the cut, in the run whose agent can still ask. */
const REST = "; background_wait with its handle returns all of it";

/** The text of `message`, which holds one text part. */
const textOf = (message: object): string => {
  const { parts } = message as { parts: { type: string; text: string }[] };
  expect(parts.map(({ type }) => type)).toEqual(["text"]);
  return parts[0]!.text;
};

/** A chat whose notes `setting` limits, by default to 20 characters, and whose one call still runs. */
async function chatWithShortNotes(setting: Record<string, string> = { YIAN_BACKGROUND_NOTE_CHARS: "20" }) {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("heard")], CONFIG);
  const home = hostEnv(mkdtempSync(join(dir, "limits-")));
  const options = { tools: { build: build.tool }, models: serving(model), env: (name: string) => setting[name] ?? home(name) };
  const { log, env, drive } = await chat(chatLoop(), options, "go");
  return { log, env, drive, build, H: handleOf(log, "c1") };
}

describe.each([
  ["that ended while held", false],
  ["whose sent end a hold took back", true],
])("owedNotes cuts the end note of a call %s to the run's recorded limits", (_name, sent) => {
  /** The chat, its call ended as `result`, and the hold that owes its note. */
  async function owing(result: string, setting?: Record<string, string>) {
    const made = await chatWithShortNotes(setting);
    let hold = sent ? null : await holdNotes(made.log);
    made.build.finish(result);
    await until(() => settled(made.log, made.H));
    hold ??= await holdNotes(made.log);
    return { ...made, hold };
  }
  const long = "x".repeat(500);

  test("without the way to the rest that a resume gives, and beside the whole result", async () => {
    const { log, drive, H, hold } = await owing(long);
    const before = readFileSync(log, "utf8");
    const owed = owedNotes(log);
    expect(owed.map(({ handle, kind, withdrawn, whole }) => [handle, kind, withdrawn, whole])).toEqual([[H, "end", sent, long]]);
    const text = textOf(owed[0]!.message);
    expect(text.slice(text.indexOf("\n\n"))).toBe(`\n\n${"x".repeat(20)}\n… cut at 20 characters`);
    expect(text).toStartWith(`build 1 (handle \`${H}\`) ended`);
    expect(readFileSync(log, "utf8")).toBe(before);

    // The same run's agent can ask, so a resume still tells it how.
    await afterRestart(drive, hold);
    expect(sentAgain(log)).toEqual(asSent([{ ...owed[0]!, message: { ...owed[0]!.message, parts: [{ type: "text", text: text + REST }] } }]));
  });

  test("and to its events' bytes", async () => {
    const { log, drive, hold } = await owing("é".repeat(3000), { YIAN_MAX_EVENT_BYTES: "2000" });
    const [note] = owedNotes(log);
    const text = textOf(note!.message);
    const cut = /\n\né+\n… cut at (\d+) characters$/.exec(text);
    expect(Number(cut![1])).toBeGreaterThan(500);
    // The result is cut too, to fit a record of its own, which takes more of it.
    expect(note!.whole).toMatch(/^é+\n… cut at \d+ characters$/);
    expect(note!.whole!.length).toBeGreaterThan(Number(cut![1]) + 20);
    await afterRestart(drive, hold);
    expect(sentAgain(log)).toEqual(asSent([{ ...note!, message: { ...note!.message, parts: [{ type: "text", text: text + REST }] } }]));
  });

  test("the same once the run ended", async () => {
    const { log, env, hold } = await owing(long);
    const owed = owedNotes(log);
    await cancel(log);
    await hold.release();
    expect(owedNotes(log, { ended: true })).toEqual(owed);
    expect([textOf(owed[0]!.message).endsWith("… cut at 20 characters"), owed[0]!.whole]).toEqual([true, long]);
  });

  test.each(["done", "", `y\n… cut at 1 characters${REST}`])("but not one that fits, such as %j", async (result) => {
    const { log, drive, H, hold } = await owing(result, { YIAN_BACKGROUND_NOTE_CHARS: "200" });
    const owed = owedNotes(log);
    expect(owed.map(({ handle, whole }) => [handle, whole])).toEqual([[H, null]]);
    expect(textOf(owed[0]!.message)).toEndWith(`: done.\n\n${result}`);
    await afterRestart(drive, hold);
    expect(sentAgain(log)).toEqual(asSent(owed));
  });
});

test("owedNotes gives a cut end note the same after each hold that takes it back", async () => {
  const { log, build, H } = await chatWithShortNotes();
  const first = await holdNotes(log);
  build.finish("x".repeat(500));
  await until(() => settled(log, H));
  const [held] = owedNotes(log); // in no send yet
  await first.release();
  expect(textOf(sendsOf(log).at(-1)!.value)).toEndWith(REST);
  await (await holdNotes(log)).release(); // its first send is taken back and goes again
  await holdNotes(log);
  const [again] = owedNotes(log);
  expect([held!.withdrawn, again!.withdrawn, takenBack(log).length]).toEqual([false, true, 2]);
  expect([textOf(held!.message), textOf(again!.message)].map((text) => text.slice(text.indexOf("\n\n")))).toEqual(Array(2).fill(`\n\n${"x".repeat(20)}\n… cut at 20 characters`));
  expect([held!.whole, again!.whole]).toEqual(["x".repeat(500), "x".repeat(500)]);
});

test("owedNotes gives no whole text for a cut note the call sent while it ran, which the log holds only cut", async () => {
  const { log, drive, build } = await chatWithShortNotes();
  await build.calls[0]!.ctx.background!.note("y".repeat(50));
  const hold = await holdNotes(log);
  const owed = owedNotes(log);
  expect(owed.map(({ kind, whole }) => [kind, whole])).toEqual([["note", null]]);
  expect(textOf(owed[0]!.message)).toEndWith(`\n\n${"y".repeat(20)}\n… cut at 20 characters`);
  await afterRestart(drive, hold);
  expect(sentAgain(log)).toEqual(asSent(owed));
});

test("owedNotes gives a note held twice once, at the seq of its last send", async () => {
  const { log, drive, build, H } = await movedCallWithNotes(3);
  await build.calls[0]!.ctx.background!.note("10%");
  const first = await holdNotes(log);
  const [note] = owedNotes(log);
  expect(owedNotes(log)).toHaveLength(1);
  await first.release(); // it goes again, unread
  expect(sentAgain(log)).toEqual(asSent([note!]));
  expect(owedNotes(log)).toEqual([]);
  const second = await holdNotes(log);
  const again = owedNotes(log);
  expect(takenBack(log)).toEqual([note!.seq, again[0]!.seq]);
  expect(again).toEqual([{ ...note!, seq: again[0]!.seq, key: `background:${H}:end:again:${again[0]!.seq}` }]);
  await afterRestart(drive, second);
  expect(sentAgain(log)).toEqual(asSent([note!, ...again]));
});

test("a call lost, or refused its re-attach, while notes are held owes that note", async () => {
  const { log, drive, handles } = await movedResumable({ ids: ["c1", "c2"], gate: true });
  await disposeBackground(log);
  const hold = await holdNotes(log);
  await advance({ ...drive, beforeToolCall: (call: GatedCall) => (call.callId === handles[0] ? { refuse: "not now" } : pending()) });
  const owed = owedNotes(log);
  expect(owed.map(({ handle, kind }) => [handle, kind])).toEqual(handles.map((handle) => [handle, "end"]));
  expect(JSON.stringify(owed[0]!.message)).toContain("The host refused to resume it after a restart: not now.");
  expect(JSON.stringify(owed[1]!.message)).toContain("is run by no process any more: outcome unknown; check before retrying.");
  await afterRestart(drive, hold);
  expect(sentAgain(log)).toEqual(asSent(owed));
});

test("owedNotes reads a run another writer holds, and gives none for an open call that owes nothing, a closed inbox or an ended run", async () => {
  const { log, env, build, H } = await movedCallWithNotes();
  expect(owedNotes(log)).toEqual([]);
  const hold = await holdNotes(log);
  build.finish("done");
  await until(() => settled(log, H));
  const writer = JsonlRunLog.resume(log);
  try {
    expect(owedNotes(log)).toHaveLength(1);
  } finally {
    writer.close();
  }
  await close(log, "m", { env }); // it takes no note any more: a resume settles the call refused
  expect([backgroundCalls(log).map((call) => call.state), owedNotes(log)]).toEqual([["owed"], []]);
  await cancel(log);
  expect(owedNotes(log)).toEqual([]);
  await hold.release();
  const second = await movedCallWithNotes();
  const held = await holdNotes(second.log);
  second.build.finish("done");
  await until(() => settled(second.log, second.H));
  await cancel(second.log);
  expect([inspectRun(second.log).background.map((call) => call.state), owedNotes(second.log)]).toEqual([["held"], []]);
  await held.release();
});

/**
 * A waiting chat on its last turn, its notes held by `hold`, with one background call of each kind, by name: `build` is
 * open and owes the note the hold took back; `check` ended, and `lint` was cancelled, while held; the hold took back
 * `unit`'s end; the host took `docs`'s; and the agent read `site`'s. The model answers that turn with `last`.
 */
async function owingChat(last: ScriptedReply) {
  const names = ["build", "check", "lint", "unit", "docs", "site"];
  const made = new Map(names.map((name) => [name, slowTool({ wait: 0 }, {}, { name })]));
  const calls = names.map((name): [string, JsonObject, string] => [name, {}, name]);
  const model = new ScriptedModel([callReply(...calls), textReply("started"), textReply("heard"), last], CONFIG);
  const tools = Object.fromEntries([...made].map(([name, { tool }]) => [name, tool]));
  const { log, env, drive } = await chat(chatLoop({ tools: names, times: 3 }), { tools, models: serving(model) }, "go");
  const handles = Object.fromEntries(names.map((name) => [name, handleOf(log, name)]));
  const finish = async (name: string) => {
    made.get(name)!.finish(`${name} ran`);
    await until(() => settled(log, handles[name]!));
  };
  await finish("site");
  await advance(drive); // a turn reads it
  await finish("docs");
  await withdraw(log, "m", { env, events: [callOf(log, handles["docs"]!)!.settledAt!] });
  await made.get("build")!.calls[0]!.ctx.background!.note("20%");
  await finish("unit");
  const hold = await holdNotes(log);
  await finish("check");
  await cancelBackground(log, "m", { env, handles: [handles["lint"]!] });
  return { log, env, drive, handles, hold };
}

/** Each way a run ends: the model's last answer, and the call that ends it after a user's message. */
const ENDINGS: readonly [RunStatus, ScriptedReply, (chat: Awaited<ReturnType<typeof owingChat>>) => Promise<unknown>][] = [
  ["succeeded", textReply("bye"), ({ drive }) => advance(drive)],
  ["failed", new Error("no answer"), ({ drive }) => advance(drive)],
  ["cancelled", textReply("unread"), ({ log }) => cancel(log)],
];

test.each(ENDINGS)("owedNotes lists what a run that %s still owed when asked, wherever the process died around the end", async (status, last, end) => {
  const owing = await owingChat(last);
  const { log, env, handles, hold } = owing;
  const before = owedNotes(log);
  expect(before.map(({ label, kind, withdrawn }) => [label, kind, withdrawn])).toEqual([
    ["build 1", "note", true],
    ["check 1", "end", false],
    ["lint 1", "cancel", false],
    ["unit 1", "end", true],
  ]);
  const { length } = readRunLog(log);
  await send(log, "m", userText("last"), { env });
  await end(owing);
  await hold.release(); // too late: nothing is sent to a run that ended
  expect(inspectRun(log).status).toBe(status);

  // The end cancelled the call still open, which owes nothing then; every other note is owed as before.
  const text = readFileSync(log, "utf8");
  const after = before.filter(({ handle }) => handle !== handles["build"]);
  expect(owedNotes(log)).toEqual([]);
  expect(owedNotes(log, { ended: false })).toEqual([]);
  expect(owedNotes(log, { ended: true })).toEqual(after);
  const states = Object.fromEntries(inspectRun(log).background.map((call) => [call.tool, call.state]));
  expect(states).toEqual({ build: "settled", check: "held", lint: "held", unit: "held", docs: "withdrawn", site: "settled" });
  expect(readFileSync(log, "utf8")).toBe(text);

  // A process that died around the end left the log cut after a record, or inside one.
  const lines = text.trimEnd().split("\n");
  const cut = join(dirname(log), "cut.jsonl");
  const seen = new Set<boolean>();
  for (let kept = length; kept <= lines.length; kept++) {
    const whole = `${lines.slice(0, kept).join("\n")}\n`;
    for (const left of kept < lines.length ? [whole, whole + lines[kept]!.slice(0, 40)] : [whole]) {
      writeFileSync(cut, left);
      const ended = inspectRun(cut).status === status;
      seen.add(ended);
      expect([kept, owedNotes(cut, { ended: true })]).toEqual([kept, ended ? after : before]);
      expect([kept, owedNotes(cut)]).toEqual([kept, ended ? [] : before]);
    }
  }
  expect([...seen]).toEqual([false, true]);
});

test("an ended run's owed notes are those of its held calls, a closed inbox's too, and none that went or was refused", async () => {
  // Once the run ended no inbox takes a note, so one closed before makes no difference.
  const closed = await movedCallWithNotes();
  const hold = await holdNotes(closed.log);
  closed.build.finish("done");
  await until(() => settled(closed.log, closed.H));
  const [note] = owedNotes(closed.log);
  await close(closed.log, "m", { env: closed.env });
  expect(owedNotes(closed.log, { ended: true })).toEqual([]);
  await cancel(closed.log);
  expect([inspectRun(closed.log).background.map((call) => call.state), owedNotes(closed.log, { ended: true })]).toEqual([["held"], [note!]]);
  await hold.release();

  // A note that its closed inbox refused before the end is owed no more.
  const refused = await movedCallWithNotes();
  await close(refused.log, "m", { env: refused.env });
  refused.build.finish("late");
  await until(() => settled(refused.log, refused.H));
  await cancel(refused.log);
  expect([inspectRun(refused.log).background.map((call) => call.state), owedNotes(refused.log, { ended: true })]).toEqual([["settled"], []]);

  // One that was sent isn't owed, though nothing read it: an end, and a held end that went once released.
  for (const [held, state] of [[false, "settled"], [true, "held"]] as const) {
    const sent = await movedCallWithNotes();
    const hold = held ? await holdNotes(sent.log) : null;
    sent.build.finish("done");
    await until(() => settled(sent.log, sent.H));
    await hold?.release();
    expect(inspectRun(sent.log).unread).toHaveLength(1);
    await cancel(sent.log);
    expect([inspectRun(sent.log).background.map((call) => call.state), owedNotes(sent.log, { ended: true })]).toEqual([[state], []]);
  }
});

test("a run ended before its take woke lists each background note once: unread when it was sent, else owed", async () => {
  // Sent to the waiting take; sent there after a hold; and still held as the run ends.
  for (const [held, released] of [[false, false], [true, true], [true, false]] as const) {
    const { log, env, drive, build, H } = await movedCallWithNotes();
    const hold = held ? await holdNotes(log) : null;
    build.finish("done");
    await until(() => settled(log, H));
    if (released) await hold!.release();
    const sent = inspectRun(log).unread.map(({ seq }) => seq);
    const said = await send(log, "m", userText("and you?"), { env });
    await cancel(log);
    const { unread } = await advance(drive);
    expect([held, released, sent.length, unread]).toEqual([held, released, held && !released ? 0 : 1, new Map([["m", [...sent, said]]])]);
    expect(owedNotes(log, { ended: true }).map(({ handle }) => handle)).toEqual(sent.length === 0 ? [H] : []);
    if (!released) await hold?.release();
  }
});

test("a call that moves after its host detached the run, while a segment of it runs here, is detached at once", async () => {
  const build = slowTool({ wait: 1 });
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const options = { log, env, tools: { build: build.tool }, models: serving(new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG)) };
  await runFlow(await loadFlow(chatLoop({ times: 2 })), {}, options);
  await send(log, "m", userText("go"), { env });
  const going = advance(options);
  await until(() => build.calls.length === 1);
  await disposeBackground(); // the call is still in its 1 s window
  const result = await going;
  expect(build.calls[0]!.ctx.signal.reason).toBeInstanceOf(BackgroundDetached);
  expect(result.background.map((call) => [call.state, call.live])).toEqual([["open", false]]);
  expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]);
  build.finish("too late");
  await settleTicks();
  expect(sendsOf(log).filter((sent) => sent.key?.startsWith("background:"))).toEqual([]);
});

test("an owner keeps its lease while it owes a note: a lone call that ended under a hold reads owed and live", async () => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started")], CONFIG);
  const { log } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  const H = handleOf(log, "c1");
  const hold = await holdNotes(log);
  build.finish("built");
  await until(() => settled(log, H));
  await settleTicks();
  expect(backgroundCalls(log).map((call) => [call.state, call.live])).toEqual([["owed", true]]);
  await hold.release(); // its end goes, and the owner owes nothing more
  await until(() => inspectRun(log).background[0]!.state === "held");
  expect(inspectRun(log).background.map((call) => [call.state, call.live])).toEqual([["held", false]]);
  expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]);
});

test.each(["end", "cancel note"])("once the run ends, a call that still owes its %s reads held, and backgroundCalls lists nothing", async (owes) => {
  const build = slowTool({ wait: 0 });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), textReply("bye")], CONFIG);
  const { log, env, drive } = await chat(chatLoop({ times: 2 }), { tools: { build: build.tool }, models: serving(model) }, "go");
  const H = handleOf(log, "c1");
  const hold = await holdNotes(log);
  // Under the hold, it ends, settled held, or a host cancels it: its end or its cancel note is owed.
  if (owes === "end") build.finish("built");
  else await cancelBackground(log, "m", { env });
  await until(() => settled(log, H));
  expect(backgroundCalls(log).map((call) => call.state)).toEqual(["owed"]);
  await send(log, "m", userText("last"), { env });
  const result = await advance(drive); // the hold still stands as the run ends
  expect([result.status, result.background]).toEqual(["succeeded", []]);
  expect(inspectRun(log).background.map((call) => [call.state, call.delivered])).toEqual([["held", owes === "end" ? "held" : "none"]]);
  const flow = await loadRecordedFlow(log);
  expect(inspectRun(log, { flow }).background.map((call) => call.state)).toEqual(["held"]);
  expect(backgroundCalls(log)).toEqual([]); // an ended run has nothing left to mind
  await hold.release(); // its note can never go now
  await until(() => readdirSync(dirname(log)).every((name) => !name.includes(".bg-")));
});

test("a lease that can't be probed reads its owner as not alive, with one warning, and never costs the result", async () => {
  const { log, drive, H } = await movedCallWithNotes();
  await disposeBackground(log);
  const owner = callOf(log, H)!.owner;
  // A lease file nobody may read, as another user's would be.
  const lease = `${realpathSync(log)}.bg-${owner}.lock`;
  writeFileSync(lease, "");
  chmodSync(lease, 0o000);
  try {
    const warned: string[] = [];
    const listed = withWarnings((message) => void warned.push(message), () => backgroundCalls(log));
    expect(listed.map((call) => [call.handle, call.live])).toEqual([[H, false]]);
    expect(warned).toHaveLength(1);
    expect(warned[0]).toStartWith(`can't tell whether the owner of background call ${H} is alive: `);
    const result = await withWarnings(() => {}, () => advance(drive));
    expect([result.status, result.background.map((call) => call.live)]).toEqual(["waiting", [false]]);
  } finally {
    chmodSync(lease, 0o600);
  }
});

test("disposeBackground of a log that is gone detaches its calls all the same, and of one never owned, or one no file can be, does nothing", async () => {
  const { log, build } = await movedCallWithNotes();
  rmSync(log);
  await disposeBackground(log);
  expect(build.calls[0]!.ctx.signal.reason).toBeInstanceOf(BackgroundDetached);
  await disposeBackground(join(dirname(log), "never.jsonl"));
  await disposeBackground(join(dirname(log), `${"n".repeat(300)}.jsonl`));
});

test("after a restart, a call whose tool isn't resumable gets a quiet lost note, and its dead owner's lease file goes", async () => {
  const { log, drive, notes, H } = await movedCallWithNotes();
  const owner = callOf(log, H)!.owner;
  await disposeBackground(log); // the process that owned it is gone
  // A crash leaves its lease file behind, unlocked.
  const lease = `${realpathSync(log)}.bg-${owner}.lock`;
  writeFileSync(lease, "");
  await advance(drive);
  const lost = sendsOf(log).find((sent) => sent.key === `background:${H}:lost`)!;
  expect(lost.background).toEqual({ handle: H, lost: true });
  expect(lost.value).toMatchObject({
    author: "build 1",
    parts: [{ type: "action", tool: "background", summary: expect.stringContaining("outcome unknown; check before retrying"), arguments: { handle: H, tool: "build" } }],
  });
  expect(callOf(log, H)).toMatchObject({ state: "settled", outcome: "lost", delivered: "note", settledAt: lost.seq });
  expect(notes.at(-1)).toEqual({ log, handle: H, kind: "end", quiet: true, seq: lost.seq, outcome: "lost" });
  expect(existsSync(lease)).toBe(false);
  expect(backgroundCalls(log)).toEqual([]);
  // A second advance finds nothing to take up.
  const count = sendsOf(log).length;
  await advance(drive);
  expect(sendsOf(log)).toHaveLength(count);
});

test("a call another live process runs is left to it; once that process is killed, the next advance finds it lost", async () => {
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const child = spawnChild("yian-background-child.ts", [log, "move-and-wait"]);
  try {
    expect(await child.line()).toBe("moved");
    const [H] = backgroundOfLog(log).map((call) => call.handle) as [string];
    const models = serving(new ScriptedModel([textReply("heard")], CONFIG));
    const drive = { log, env, tools: { build: slowTool({ wait: 0 }).tool }, models };
    expect((await advance(drive)).status).toBe("waiting");
    expect(backgroundSends(log)).toEqual([]);
    expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toHaveLength(1); // its lease stays
    child.kill(); // as a crash: its lease file stays behind, unlocked
    expect(await child.exited).toBeNull();
    await advance(drive);
    expect(backgroundSends(log)).toEqual([[`background:${H}:lost`, { handle: H, lost: true }]]);
    expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]);
  } finally {
    child.kill();
  }
}, 30_000);

/**
 * A chat whose resumable `build` calls (`ids`, `c1` by default) moved at once and still run, while
 * the run, started at `START`, waits at its take; `notes` hears each note's `onNote`.
 */
async function movedResumable(options: { ids?: string[]; background?: BackgroundOptions; gate?: boolean } = {}) {
  const ids = options.ids ?? ["c1"];
  const build = slowTool({ wait: 0, ...options.background }, { target: { type: "string" } }, { resumable: true });
  const notes: NoteEvent[] = [];
  const replies = [callReply(...ids.map((id): [string, JsonObject, string] => ["build", { target: id, wait: 0 }, id])), textReply("started"), textReply("heard"), textReply("heard")];
  const scheduler = virtualScheduler(START);
  const run = { tools: { build: build.tool }, models: serving(new ScriptedModel(replies, CONFIG)), scheduler, ...(options.gate ? { beforeToolCall: () => undefined } : {}) };
  const { log, env, drive } = await chat(chatLoop(), { ...run, background: { onNote: (note: NoteEvent) => void notes.push(note) } }, "go");
  return { log, env, drive, build, notes, handles: ids.map((id) => handleOf(log, id)) };
}

/** When `movedResumable`'s runs start. */
const START = Date.parse("2026-01-01T00:00:00Z");

test("after a restart, a resumable call re-attaches under its handle at attempt 2, its label, start and note numbers kept", async () => {
  const { log, drive, build, handles } = await movedResumable();
  const H = handles[0]!;
  const first = build.calls[0]!.ctx;
  expect(await first.background!.note("40%")).toEqual({ sent: true }); // note 1
  const { owner, startedAt } = callOf(log, H)!;
  await disposeBackground(log);
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, tools: { build: again.tool } });
  const attached = readRunLog(log).find(({ record }) => record instanceof BackgroundAttachedRecord)!.record as BackgroundAttachedRecord;
  expect([attached.handle, attached.attempt, attached.owner === owner]).toEqual([H, 2, false]);
  expect(callOf(log, H)).toMatchObject({ state: "open", owner: attached.owner, attempt: 2, startedAt });
  const [{ args, ctx }] = again.calls as [{ args: Record<string, unknown>; ctx: ToolContext }];
  expect(args).toEqual({ target: "c1" }); // yian's wait left out
  expect([ctx.callId, ctx.attempt, ctx.background!.moved.aborted, ctx.background!.handle]).toEqual([H, 2, true, H]);
  expect(await ctx.background!.note("60%")).toEqual({ sent: true });
  expect(sendsOf(log).at(-1)!.key).toBe(`background:${H}:2`); // numbered on from the first process's
  expect(backgroundCalls(log).map((call) => [call.handle, call.live])).toEqual([[H, true]]);
  again.finish("done");
  await until(() => settled(log, H));
  expect(sendsOf(log).at(-1)).toMatchObject({ key: `background:${H}:end`, value: { author: "build 1" }, background: { handle: H, outcome: "done" } });
});

test("a re-attached call keeps its first start: past its time limit by the run's clock, it is stopped at once", async () => {
  const { log, drive, handles } = await movedResumable({ background: { timeLimit: 60 } });
  const H = handles[0]!;
  await disposeBackground(log);
  const again = slowTool({ wait: 0, timeLimit: 60 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, tools: { build: again.tool }, scheduler: virtualScheduler(START + 120_000) });
  await until(() => settled(log, H));
  expect(callOf(log, H)).toMatchObject({ attempt: 2, outcome: "timed_out" });
  expect(again.calls[0]!.ctx.signal.reason).toBeInstanceOf(BackgroundTimedOut);
});

test("a re-attach the gate refuses fails loudly; one it holds gets a lost note; onNote tells the host of both", async () => {
  const { log, drive, notes, handles } = await movedResumable({ ids: ["c1", "c2"], gate: true });
  const [H1, H2] = handles as [string, string];
  await disposeBackground(log);
  const asked: GatedCall[] = [];
  const gate = (call: GatedCall) => (asked.push(call), call.callId === H1 ? { refuse: "not now" } : pending());
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, tools: { build: again.tool }, beforeToolCall: gate });
  expect(asked.map(({ callId, tool, attempt, arguments: args, scopes }) => [callId, tool, attempt, args, scopes])).toEqual([
    [H1, "build", 2, { target: "c1", wait: 0 }, []],
    [H2, "build", 2, { target: "c2", wait: 0 }, []],
  ]);
  expect(again.calls).toEqual([]);
  expect(callOf(log, H1)).toMatchObject({ outcome: "failed", delivered: "note" });
  const failed = sendsOf(log).find((sent) => sent.key === `background:${H1}:end`)!;
  expect(failed.value).toMatchObject({
    author: "build 1",
    parts: [{ text: expect.stringContaining("The host refused to resume it after a restart: not now. How its first run ended is unknown; check before retrying.") }],
  });
  expect(callOf(log, H2)).toMatchObject({ outcome: "lost", delivered: "note" });
  expect(notes.filter((note) => [H1, H2].includes(note.handle)).map((note) => [note.handle, note.kind, note.outcome, note.reattach])).toEqual([
    [H1, "refused", "failed", true],
    [H2, "held", "lost", true],
  ]);
});

/** A tool set whose member `notes` is the array of `tools`. */
const inNotes = (...tools: FunctionTool[]) => toolGroups({ notes: tools });

/** A resumable `build` as a set's array holds it; `properties` sets its parameters apart from another's. */
const memberTool = (properties: Readonly<Record<string, JsonObject>> = {}, resumable = true) => slowTool({ wait: 0 }, properties, { resumable });

/**
 * A chat granted the tool sets `mcp` and `other` whose call `c1` of `first`, the tool of `mcp`'s array
 * `notes`, moved at once and still runs, while the run waits for a message; it goes on for `times` turns.
 */
async function movedMember(first: ReturnType<typeof memberTool>, ...replies: ScriptedReply[]) {
  const model = new ScriptedModel([callReply(["notes_build", {}, "c1"]), textReply("started"), ...replies], CONFIG);
  const tools = { mcp: inNotes(first.tool), other: toolGroups({}) };
  const { log, env, drive } = await chat(chatLoop({ tools: ["mcp", "other"], times: 4 }), { tools, models: serving(model), beforeToolCall: () => undefined }, "go");
  return { log, env, drive, H: handleOf(log, "c1") };
}

test("a loose call of a tool in a set's array re-attaches while the next call passes it at the same place, and the gate sees its key", async () => {
  const { log, drive, H } = await movedMember(memberTool());
  await disposeBackground(log);
  const asked: GatedCall[] = [];
  const again = memberTool();
  await advance({ ...drive, tools: { mcp: inNotes(again.tool), other: toolGroups({}) }, beforeToolCall: (call) => void asked.push(call) });
  expect(asked.map(({ callId, tool, source, attempt }) => [callId, tool, source, attempt])).toEqual([
    [H, "notes_build", { kind: "host", group: "notes", tool: "build" }, 2],
  ]);
  expect([callOf(log, H)!.state, again.calls.map(({ ctx }) => [ctx.callId, ctx.attempt])]).toEqual(["open", [[H, 2]]]);
  again.finish("done");
  await until(() => settled(log, H));
  expect(sendsOf(log).at(-1)).toMatchObject({ key: `background:${H}:end`, value: { author: "notes_build 1" }, background: { handle: H, outcome: "done" } });
});

test("a loose call of the run's own tool re-attaches beside one of an array that is gone", async () => {
  const model = new ScriptedModel([callReply(["build", {}, "c1"], ["notes_build", {}, "c2"]), textReply("started"), textReply("heard")], CONFIG);
  const tools = { build: memberTool().tool, mcp: inNotes(memberTool().tool) };
  const { log, drive } = await chat(chatLoop({ tools: ["build", "mcp"] }), { tools, models: serving(model) }, "go");
  await disposeBackground(log);
  const again = memberTool();
  await advance({ ...drive, tools: { build: again.tool, mcp: toolGroups({}) } });
  const [own, gone] = [handleOf(log, "c1"), handleOf(log, "c2")];
  expect(again.calls.map(({ ctx }) => ctx.callId)).toEqual([own]);
  expect([callOf(log, own), callOf(log, gone)]).toMatchObject([{ state: "open", attempt: 2 }, { outcome: "failed" }]);
});

const REMOVED: [what: string, pass: (tool: FunctionTool) => Record<string, ToolEntry>][] = [
  ["removed", () => ({ mcp: toolGroups({}), other: toolGroups({}) })],
  ["moved to another set", (same) => ({ mcp: toolGroups({}), other: inNotes(same) })],
  ["passed changed", () => ({ mcp: inNotes(memberTool({ target: { type: "string" } }).tool), other: toolGroups({}) })],
  ["named by a top-level entry", (same) => ({ notes: [same], mcp: inNotes(same), other: toolGroups({}) })],
  ["passed as a server", () => ({ mcp: toolGroups({ notes: mcpServer({ command: "/never/started" }) }), other: toolGroups({}) })],
];
test.each(REMOVED)("a loose call of a tool in a set's array that is %s is refused, the gate not asked; one that can't resume is lost", async (_what, pass) => {
  for (const resumable of [true, false]) {
    const { log, drive, H } = await movedMember(memberTool({}, resumable), textReply("heard"));
    await disposeBackground(log);
    const asked: string[] = [];
    const again = memberTool({}, resumable);
    await advance({ ...drive, tools: pass(again.tool), beforeToolCall: ({ tool }) => void asked.push(tool) });
    expect([asked, again.calls]).toEqual([[], []]);
    expect(callOf(log, H)).toMatchObject({ outcome: resumable ? "failed" : "lost", delivered: "note" });
    const said = JSON.stringify(sendsOf(log).at(-1)!.value);
    expect(said.includes("The host refused to resume it after a restart: tool 'notes_build' isn't available now.")).toBe(resumable);
  }
});

test("a loose call re-attaches by the listing its agent was offered, after its array changed and the run went on", async () => {
  const [old, changed] = [memberTool(), memberTool({ target: { type: "string" } })];
  const { log, env, drive, H } = await movedMember(old, callReply(["notes_build", {}, "c2"]), textReply("started"), textReply("heard"));
  // The next turn's agent is offered the changed array, while the first call runs on.
  await send(log, "m", userText("again"), { env });
  await advance({ ...drive, tools: { mcp: inNotes(changed.tool), other: toolGroups({}) } });
  const H2 = handleOf(log, "c2");
  expect([old.calls.length, changed.calls.length, callOf(log, H)!.state, callOf(log, H2)!.state]).toEqual([1, 1, "open", "open"]);
  await disposeBackground(log);
  const again = memberTool();
  await advance({ ...drive, tools: { mcp: inNotes(again.tool), other: toolGroups({}) } });
  expect(again.calls.map(({ ctx }) => ctx.callId)).toEqual([H]);
  expect([callOf(log, H), callOf(log, H2)]).toMatchObject([{ state: "open", attempt: 2 }, { outcome: "failed", delivered: "note" }]);
});

/** Two agents granted the set `mcp`, each with its own steer inbox; `b` starts once `go` holds a message. */
const PAIR = `
id: pair
name: pair
llm_config: {provider: openai, model: test-model}
input: {ma: !Inbox(Message), mb: !Inbox(Message), go: !Inbox(str)}
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.go}"}}
  a: {kind: agent, prompt: a, tools: [mcp], steer_inbox: "\${input.ma}", background_tools: true, output: !str}
  b: {kind: agent, prompt: b, tools: [mcp], steer_inbox: "\${input.mb}", background_tools: true, output: !str, runs_after: [heard]}
  end: {kind: call, call: take, input: {from: "\${input.go}"}, runs_after: [a, b]}
output: \${a.output}\${b.output}
`;

test("two agents in progress, each offered another version of an array, each go on with their own: its loose call and its later ones", async () => {
  const hold = tool({ name: "hold", description: "Hold.", parameters: { type: "object", properties: {} }, execute: () => pending() });
  const VERSIONS = { one: {}, two: { target: { type: "string" } } } as const;
  const version = (name: keyof typeof VERSIONS) => {
    const build = memberTool(VERSIONS[name]);
    return { build, tools: { mcp: inNotes(build.tool, hold) } };
  };
  const script = (model: ScriptedModel) => ({ models: serving(model), beforeToolCall: () => undefined });
  const turn = (build: string, held: string) => [callReply(["notes_build", {}, build]), callReply(["notes_hold", {}, held])];
  const first = new ScriptedModel([...turn("a1", "a2"), ...turn("b1", "b2")], CONFIG);
  const log = freshLog();
  const env = hostEnv(dirname(log));
  const start = { log, env, ...script(first) };
  expect((await runFlow(await loadFlow(PAIR), {}, { ...start, tools: version("one").tools })).status).toBe("waiting");
  await send(log, "go", "b", { env });
  expect((await advance({ ...start, tools: version("two").tools })).status).toBe("waiting");
  expect(first.requests.length).toBe(4);
  const [A, B] = [handleOf(log, "a1"), handleOf(log, "b1")];
  const held = pendingCalls(log).filter(({ callId }) => /\/(a|b)\//.test(callId)).map(({ callId }) => callId).toSorted();
  expect(held.length).toBe(2);
  await disposeBackground(log);

  // A restart with each version, on a copy of the log each.
  for (const [name, own, lost] of [["one", A, B], ["two", B, A]] as const) {
    const copy = freshLog();
    copyFileSync(log, copy);
    const agent = own === A ? "a" : "b";
    const { build, tools } = version(name);
    // `a` goes on first: each agent builds again, then answers.
    const replies = ["a", "b"].flatMap((each) => [callReply(["notes_build", {}, `${each}3`]), textReply(each)]);
    const drive = { log: copy, env, tools, ...script(new ScriptedModel(replies, CONFIG)) };
    for (const callId of held) {
      await complete(copy, callId, { output: "held" }, { env });
      expect((await advance(drive)).failure).toBeNull();
    }
    const later = handleOf(copy, `${agent}3`);
    expect(build.calls.map(({ ctx }) => [ctx.callId, ctx.attempt])).toEqual([[own, 2], [later, 1]]);
    expect([callOf(copy, own), callOf(copy, lost)]).toMatchObject([{ state: "open", attempt: 2 }, { outcome: "failed" }]);
    const other = agent === "a" ? "b" : "a";
    const refused = stepsOf(copy, other).find((step) => step["kind"] === "tool_result" && step["call_id"] === `${other}3`);
    expect(refused!["output"]).toBe("tool 'notes_build' isn't available now: its group changed");
    await disposeBackground(copy);
  }
});

test("reconcile sends a dead owner's owed note unless a hold stands here; the hold's release sends it", async () => {
  const { log, drive, build, H } = await movedCallWithNotes();
  const first = await holdNotes(log);
  build.finish("done"); // it ends while held: settled held, its end owed
  await until(() => settled(log, H));
  const [seq] = callOf(log, H)!.owed as [number];
  const lease = leasePath(realpathSync(log), callOf(log, H)!.owner);
  await disposeBackground(log); // the process that owed it is gone
  await first.release();
  const hold = await holdNotes(log);
  await advance(drive);
  expect(callOf(log, H)!.owed).toEqual([seq]); // the hold stands here
  // This process holds the dead owner's lease while it owes its note, so no other process sends it.
  expect(backgroundCalls(log).map((call) => [call.handle, call.state, call.live])).toEqual([[H, "owed", true]]);
  expect(isLocked(lease)).toBe(true);
  await hold.release();
  // Its end, written again, gives no time: when it ended is unknown here.
  expect(sendsOf(log).at(-1)).toMatchObject({
    key: `background:${H}:end:again:${seq}`,
    value: { author: "build 1", parts: [{ text: `build 1 (handle \`${H}\`) ended: done.\n\ndone` }] },
  });
  expect(callOf(log, H)!.owed).toEqual([]);
  expect(existsSync(lease)).toBe(false); // given back once the note went
});

test("under a hold here, a lost call on a closed inbox settles refused, and the advance goes on", async () => {
  const { log, env, drive, notes, H } = await movedCallWithNotes();
  await close(log, "m", { env });
  await disposeBackground(log);
  const hold = await holdNotes(log);
  try {
    await advance(drive);
    expect(callOf(log, H)).toMatchObject({ outcome: "lost", delivered: "refused", owed: [] });
    expect(notes.at(-1)).toMatchObject({ handle: H, kind: "refused", quiet: false, outcome: "lost" });
  } finally {
    await hold.release();
  }
  // With no hold, once.
  const second = await movedCallWithNotes();
  await close(second.log, "m", { env: second.env });
  await disposeBackground(second.log);
  await advance(second.drive);
  expect(callOf(second.log, second.H)).toMatchObject({ outcome: "lost", delivered: "refused" });
  expect(readRunLog(second.log).filter(({ record }) => record instanceof BackgroundSettledRecord)).toHaveLength(1);
  expect(second.notes.at(-1)).toMatchObject({ kind: "refused", quiet: false });
});

test("one rule for a refused note: a running note is dropped, an end settles refused, and an end that reached the agent stays delivered", async () => {
  // In the owner: an open call's withheld running note, refused once the inbox closed, is dropped; the call runs on.
  const one = await movedCallWithNotes();
  await one.ctx.background!.note("50%");
  const hold = await holdNotes(one.log);
  await close(one.log, "m", { env: one.env });
  await hold.release();
  expect(callOf(one.log, one.H)).toMatchObject({ state: "open" });
  one.build.finish("done"); // its end note is refused: it settles refused, owing nothing
  await until(() => settled(one.log, one.H));
  expect(callOf(one.log, one.H)).toMatchObject({ delivered: "refused", owed: [] });
  // In a reconcile: a dead owner's withheld note and end, refused there: the end, which reached the agent, stays delivered.
  const two = await movedCallWithNotes();
  await two.ctx.background!.note("50%");
  two.build.finish("done");
  await until(() => settled(two.log, two.H));
  const held = await holdNotes(two.log); // withholds both, unread
  expect(callOf(two.log, two.H)!.owed).toHaveLength(2);
  await disposeBackground(two.log);
  await held.release();
  await close(two.log, "m", { env: two.env });
  await advance(two.drive);
  expect(callOf(two.log, two.H)).toMatchObject({ outcome: "done", delivered: "note", owed: [] });
  expect(readRunLog(two.log).filter(({ record }) => record instanceof BackgroundSettledRecord)).toHaveLength(1);
});

test("a stale lease file stays until a reconcile takes up a call; an id outside the id alphabet is no lease of this log", async () => {
  const { log, drive } = await movedCallWithNotes();
  await disposeBackground(log);
  const stale = `${realpathSync(log)}.bg-deadbeef.lock`;
  const other = `${realpathSync(log)}.bg-x.bg-deadbeef.lock`; // the lease of another log, `run.jsonl.bg-x`
  writeFileSync(stale, "");
  writeFileSync(other, "");
  await advance(drive); // takes up the lost call
  expect([existsSync(stale), existsSync(other)]).toEqual([false, true]);
  writeFileSync(stale, "");
  await advance(drive); // nothing to take up
  expect(existsSync(stale)).toBe(true);
});

test("without a hold, reconcile sends a dead owner's owed notes at once, in order; ones that can never go settle refused", async () => {
  const { log, env, drive, build, ctx, H } = await movedCallWithNotes();
  await ctx.background!.note("50%");
  const noteSeq = sendsOf(log).at(-1)!.seq;
  const hold = await holdNotes(log); // withholds the note, then holds the end
  build.finish("done");
  await until(() => settled(log, H));
  const owed = callOf(log, H)!.owed;
  expect(owed).toHaveLength(2);
  await disposeBackground(log); // the process that owed them is gone, its hold with it
  await hold.release();
  await advance(drive);
  expect(sendsOf(log).filter((sent) => sent.background !== null && "again" in sent.background).map((sent) => sent.key)).toEqual(
    owed.map((seq) => `background:${H}:end:again:${seq}`),
  );
  expect(sendsOf(log).find((sent) => sent.key === `background:${H}:end:again:${noteSeq}`)!.value).toMatchObject({
    parts: [{ text: `build 1 (handle \`${H}\`) is still running.\n\n50%` }],
  });
  expect(callOf(log, H)!.owed).toEqual([]);
  // An owed note whose inbox closed can never go: the call settles refused, which drops it.
  const second = await movedCallWithNotes();
  const held = await holdNotes(second.log);
  second.build.finish("done");
  await until(() => settled(second.log, second.H));
  await disposeBackground(second.log);
  await held.release();
  await close(second.log, "m", { env });
  await advance(second.drive);
  expect(callOf(second.log, second.H)).toMatchObject({ delivered: "refused", owed: [] });
  expect(readRunLog(second.log).some(({ record }) => record instanceof BackgroundSettledRecord && record.delivered === "refused")).toBe(true);
});

test("a call that ends while held on a closed inbox settles refused, and owes nothing", async () => {
  const { log, env, build, notes, H } = await movedCallWithNotes();
  await close(log, "m", { env });
  const hold = await holdNotes(log);
  build.finish("late");
  await until(() => settled(log, H));
  expect(callOf(log, H)).toMatchObject({ outcome: "done", delivered: "refused", owed: [] });
  await until(() => notes.length > 0);
  expect(notes.map((note) => note.kind)).toEqual(["refused"]);
  await hold.release();
  expect(backgroundCalls(log)).toEqual([]);
});

test("a re-attach without a hook honours the tool's refuseUngated: it is refused, never run unchecked", async () => {
  const { log, drive, handles } = await movedResumable();
  const H = handles[0]!;
  await disposeBackground(log);
  const calls: unknown[] = [];
  const guarded = tool({
    name: "build",
    description: "Build.",
    parameters: { type: "object", properties: { target: { type: "string" } } },
    background: { wait: 0 },
    resumable: true,
    refuseUngated: "never run unchecked",
    execute: (args) => (calls.push(args), new Promise(() => {})),
  });
  await advance({ ...drive, tools: { build: guarded } });
  expect(calls).toEqual([]);
  expect(callOf(log, H)).toMatchObject({ outcome: "failed" });
  expect(sendsOf(log).find((sent) => sent.key === `background:${H}:end`)!.value).toMatchObject({ parts: [{ text: expect.stringContaining("never run unchecked") }] });
});

test.each<[string, BeforeToolCall, (() => never) | null]>([
  ["throws", () => { throw new Error("SECRET"); }, null],
  ["gives no valid decision", () => "yes" as never, null],
  ["isn't asked, as the call's target fails", () => undefined, () => { throw new Error("SECRET"); }],
])("a re-attach whose hook %s is refused, and its note never says that the call, which had started, didn't run", async (_, beforeToolCall, gateTarget) => {
  const { log, drive, handles } = await movedResumable({ gate: true });
  await disposeBackground(log);
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  const build = gateTarget === null ? again.tool : new FunctionTool({ ...again.tool, gateTarget });
  await withWarnings(() => {}, () => advance({ ...drive, tools: { build }, beforeToolCall }));
  expect(again.calls).toEqual([]);
  const [{ text }] = (sendsOf(log).find((sent) => sent.key === `background:${handles[0]}:end`)!.value as { parts: { text: string }[] }).parts as [{ text: string }];
  expect(text.slice(text.indexOf("The host"))).toBe(
    "The host refused to resume it after a restart: The host's permission check failed. How its first run ended is unknown; check before retrying.",
  );
});

test("a host stop while the hook is asked about a re-attach is the stop", async () => {
  // Even when the hook never answers, the stop ends the advance.
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  const two = await movedResumable({ gate: true });
  await disposeBackground(two.log);
  const stop = new AbortController();
  const asking = Promise.withResolvers<void>();
  const never = () => (asking.resolve(), new Promise<undefined>(() => {}));
  const going = advance({ ...two.drive, tools: { build: again.tool }, beforeToolCall: never, signal: stop.signal });
  await asking.promise;
  stop.abort(new Error("host stop"));
  await expect(going).rejects.toThrow("host stop");
  expect(again.calls).toEqual([]);
  expect(callOf(two.log, two.handles[0]!)).not.toMatchObject({ outcome: "failed" });
});

test("a call resent after a crash and moved again re-attaches at the attempt after the one that moved", async () => {
  const { log, env, drive } = await movedResumable();
  // A copy cut once c1 started, before its yield: the resume sends it again, at attempt 2.
  const copy = cutCopy(log, startedSeq(log) + 1);
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, log: copy, env, tools: { build: again.tool }, models: serving(new ScriptedModel([textReply("started"), textReply("heard")], CONFIG)) });
  const H = handleOf(copy, "c1");
  expect(callOf(copy, H)).toMatchObject({ state: "open", attempt: 2 });
  await disposeBackground(copy);
  await advance({ ...drive, log: copy, env, tools: { build: again.tool }, models: serving(new ScriptedModel([textReply("x")], CONFIG)) });
  expect(again.calls.map(({ ctx }) => [ctx.callId === H, ctx.attempt])).toEqual([[true, 2], [true, 3]]);
});

test("a host that detaches while a re-attach is asked about leaves the call open, and no lease behind", async () => {
  const { log, drive, handles } = await movedResumable({ gate: true });
  const H = handles[0]!;
  await disposeBackground(log);
  const gate = async () => {
    await disposeBackground(log); // a shutdown, meanwhile
    return undefined;
  };
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, tools: { build: again.tool }, beforeToolCall: gate });
  expect(again.calls).toEqual([]);
  expect(callOf(log, H)).toMatchObject({ state: "open", attempt: 1 });
  expect(readdirSync(dirname(log)).filter((name) => name.includes(".bg-"))).toEqual([]);
});

test("a re-attached call's owed notes go first, at its re-attach", async () => {
  const { log, drive, build, handles } = await movedResumable();
  const H = handles[0]!;
  const hold = await holdNotes(log);
  await build.calls[0]!.ctx.background!.note("40%"); // withheld while it runs: owed
  const [owed] = callOf(log, H)!.owed as [number];
  await disposeBackground(log);
  await hold.release();
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, { resumable: true });
  await advance({ ...drive, tools: { build: again.tool } });
  expect(callOf(log, H)).toMatchObject({ state: "open", attempt: 2, owed: [] });
  const keys = sendsOf(log).filter((sent) => sent.key?.startsWith(`background:${H}:`)).map((sent) => sent.key);
  expect(keys).toEqual([`background:${H}:1`, `background:${H}:end:again:${owed}`]);
});

test("background_attached is in the log before the re-attached tool starts", async () => {
  const { log, drive, handles } = await movedResumable();
  const H = handles[0]!;
  await disposeBackground(log);
  let seen = false;
  const again = slowTool({ wait: 0 }, { target: { type: "string" } }, {
    resumable: true,
    onStart: () => void (seen = readRunLog(log).some(({ record }) => record instanceof BackgroundAttachedRecord && record.handle === H)),
  });
  await advance({ ...drive, tools: { build: again.tool } });
  expect(seen).toBe(true);
});

test("a run stopped at an agent whose connection is gone leaves its background call open, and goes on with it", async () => {
  const store = new ConnectionStore(join(dir, "connections", "auth.json"));
  for (const name of ["openai", "later"]) await store.add(name, { ...CONFIG, credentials: new ApiKeyCredentials("sk-fake") });
  const saved = readFileSync(store.path);
  const after = "  after: {kind: agent, prompt: go on, depends_on: [chat], output: !str, llm_config: {connection: later}}\n";
  const flow = await loadFlow(withChat("stops", "", after, "${after.output}"));
  const build = slowTool({ wait: 0 }, {}, { resumable: true });
  const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started it"), textReply("done")], CONFIG);
  const log = freshLog();
  const options = { env: hostEnv(dirname(log)), log, tools: { build: build.tool }, models: { ...serving(model), connections: store } };
  const onEvent = (event: RunEvent) => void (event instanceof NodeSucceeded && event.nodeId === "chat" && rmSync(store.path));
  const error = await rejected(runFlow(flow, {}, { ...options, onEvent, runId: "r" }));
  expect(error).toMatchObject({ code: "provider.connection_missing", connection: "later" });
  expect(inspectRun(log).stop).toMatchObject({ reason: "connection", connection: "later" });
  expect(backgroundOfLog(log).map(({ handle, state }) => [handle, state])).toEqual([["r/chat/2/0", "open"]]);

  writeFileSync(store.path, saved, { mode: 0o600 });
  const result = await advance(options);
  expect([result.status, result.output]).toEqual(["succeeded", "done"]);
});
