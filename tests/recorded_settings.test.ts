/**
 * The functions that only read a run's log read it under the `YIAN_*` values the run recorded: each
 * gives the same whatever the reader's own values are, and takes no `env`. What goes on with a run
 * still needs the run's values (`defaults_recorded.test.ts`, `host_api.test.ts`).
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { flowFingerprint } from "../src/compile/manifest.ts";
import { ComposedFlow } from "../src/compose/build/pipeline.ts";
import { loadFlow } from "../src/compose/loader.ts";
import { current, ENTRIES, withEnv } from "../src/defaults.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import {
  agentCall,
  agentCalls,
  backgroundCalls,
  foldRunLog,
  inspectRun,
  loadRecordedFlow,
  nodeView,
  nodeViews,
  type NodeView,
  owedNotes,
  pendingCalls,
  runFlow,
  staticNodes,
  unfinishedMessages,
} from "../src/run_entry.ts";
import { Skill } from "../src/skills/catalog.ts";
import { pending } from "../src/tools/context.ts";
import { tool } from "../src/tools/function_tools.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { callReply, rejected, serving, textReply } from "./helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-recorded-settings-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

type Settings = Readonly<Record<string, string>>;
const set = (settings: Settings) => hostEnv(root, settings);

/** An agent whose structured output takes retries, a CODE node, and an agent that waits on a tool. */
const FLOW = `
id: settings
name: settings
llm_config: {provider: openai, model: test-model}
typedefs:
  Answer: {a: int}
nodes:
  first:
    kind: agent
    prompt: go
    output: !Answer
  shown:
    kind: code
    input: {a: "\${first.output}"}
    code: return inputs.a
    output: !Answer
  reply:
    kind: agent
    runs_after: [shown]
    prompt: go
    tools: [wait]
    output: !str
output: \${reply.output}
`;

const TOOLS = { wait: tool({ name: "wait", description: "Wait.", parameters: { type: "object", properties: { at: {} } }, execute: () => pending() }) };

/** Run `FLOW` under `settings` until its second agent waits on a call with a nested argument, as a flow built in code when `built`. */
async function waitingRun(settings: Settings, { built = false } = {}): Promise<{ log: string; flow: ComposedFlow }> {
  const env = set(settings);
  const loaded = await loadFlow(FLOW, { env });
  const flow = built ? new ComposedFlow(loaded.compiled) : loaded;
  const log = join(mkdtempSync(join(root, "run-")), "log.jsonl");
  const model = new ScriptedModel([textReply('{"a": 3}'), callReply(["wait", { at: [[["deep"]]] }, "c1"])], { provider: "openai", model: "test-model" });
  const result = await runFlow(flow, {}, { env, log, tools: TOOLS, models: serving(model) });
  expect(result.status, result.failure?.message).toBe("waiting");
  return { log, flow };
}

const everyView = async (log: string, options = {}) => {
  const views: NodeView[] = [];
  await nodeViews(log, (view) => views.push(view), options);
  return views;
};

/** Every function that reads a log and writes nothing, as `[what it gives]`; `options` holds the flow when it was built in code. */
const READERS: Record<string, (log: string, options: { flow?: ComposedFlow }, flow: ComposedFlow) => unknown> = {
  inspectRun: (log) => inspectRun(log),
  "inspectRun with the flow": (log, _options, flow) => inspectRun(log, { flow }),
  pendingCalls: (log) => pendingCalls(log),
  backgroundCalls: (log) => backgroundCalls(log),
  owedNotes: (log) => owedNotes(log),
  agentCalls: (log) => agentCalls(log),
  loadRecordedFlow: async (log) => {
    const flow = await loadRecordedFlow(log);
    return flow && [flowFingerprint(flow.compiled), staticNodes(flow).map(([path, node]) => [path, node.kind])];
  },
  foldRunLog: async (log, options) => (await foldRunLog(log, options)).records.map(({ entry, value }) => [entry.seq, value?.toWire() ?? null]),
  agentCall: (log, options) => Promise.all(agentCalls(log).map((call) => agentCall(log, call, options))),
  nodeView: (log, options) => nodeView(log, "first", 1, options),
  nodeViews: (log, options) => everyView(log, options),
  unfinishedMessages: (log, options) => unfinishedMessages(log, "reply", options),
};

const RETRIES = { YIAN_AGENT_RETRIES: "4", YIAN_MODEL_RETRIES: "1", YIAN_MAX_TOTAL_NODES: "5000" };
/** Each setting at a value that isn't its default. */
const ALL_OTHER = Object.fromEntries(
  ENTRIES.map((each) => [each.variable, String(each.default === each.minimum ? each.default + 1 : each.minimum)]),
);

describe.each([
  ["the defaults", "raised retries", {}, RETRIES],
  ["raised retries", "the defaults", RETRIES, {}],
  ["raised retries", "others", RETRIES, { YIAN_AGENT_RETRIES: "9" }],
  ["the defaults", "every setting changed", {}, ALL_OTHER],
] as [string, string, Settings, Settings][])("a run started with %s, read with %s", (_own, _others, own, others) => {
  for (const built of [false, true]) {
    test(built ? "its flow built in code" : "its flow files recorded", async () => {
      const { log, flow } = await waitingRun(own, { built });
      const options = built ? { flow } : {};
      for (const [name, read] of Object.entries(READERS)) {
        const expected = await withEnv(set(own), async () => read(log, options, flow));
        expect(await withEnv(set(others), async () => read(log, options, flow)), name).toEqual(expected);
      }
      const views = await withEnv(set(others), () => everyView(log, options));
      expect(views.map(({ nodeId, kind, status, missing }) => [nodeId, kind, status, missing])).toEqual([
        ["__start__", "start", "succeeded", null],
        ["first", "agent", "succeeded", null],
        ["shown", "code", "succeeded", null],
        ["reply", "agent", "waiting", null],
      ]);
    });
  }
});

test("each refuses env by name, whatever it is", async () => {
  const { log, flow } = await waitingRun({});
  const calls: Record<string, (options: object) => unknown> = {
    inspectRun: (options) => inspectRun(log, options),
    "inspectRun with the flow": (options) => inspectRun(log, { flow, ...options }),
    loadRecordedFlow: (options) => loadRecordedFlow(log, options),
    foldRunLog: (options) => foldRunLog(log, options),
    agentCall: (options) => agentCall(log, agentCalls(log)[0]!, options),
    nodeView: (options) => nodeView(log, "first", 1, options),
    nodeViews: (options) => nodeViews(log, () => {}, options),
    unfinishedMessages: (options) => unfinishedMessages(log, "reply", options),
  };
  const message = "env was removed here: a log is read under the YIAN_* values its run recorded; drop the option";
  for (const [name, call] of Object.entries(calls)) {
    for (const env of [set({}), null, undefined]) {
      const error = await rejected((async () => call({ env }))());
      expect([name, error]).toMatchObject([name, { message }]);
      expect(error).toBeInstanceOf(RangeError);
    }
  }
});

test("none compiles with an env in its options, built elsewhere too", () => {
  const rest = { codeRoot: null, maxLineBytes: null };
  const options = { ...rest, env: set({}) };
  const call = { nodeId: "reply", n: 1 };
  // Never called: the typecheck is the test. Each call fails to compile with `options`, and for its `env` alone.
  const calls = (log: string) => [
    [inspectRun(log, rest), loadRecordedFlow(log, rest), foldRunLog(log, rest), agentCall(log, call, rest)],
    [nodeView(log, "reply", 1, rest), nodeViews(log, () => {}, rest), unfinishedMessages(log, "reply", rest)],
    // @ts-expect-error env is refused
    inspectRun(log, options),
    // @ts-expect-error env is refused
    loadRecordedFlow(log, options),
    // @ts-expect-error env is refused
    foldRunLog(log, options),
    // @ts-expect-error env is refused
    agentCall(log, call, { ...options, models: null }),
    // @ts-expect-error env is refused
    nodeView(log, "reply", 1, options),
    // @ts-expect-error env is refused
    nodeViews(log, () => {}, options),
    // @ts-expect-error env is refused
    unfinishedMessages(log, "reply", options),
  ];
  expect(typeof calls).toBe("function");
});

/** A copy of the log at `log` that says its run recorded `defaults`. */
function recording(log: string, defaults: string): string {
  const copy = join(mkdtempSync(join(root, "edited-")), "log.jsonl");
  const text = readFileSync(log, "utf8");
  expect(text).toContain('"defaults":{}');
  writeFileSync(copy, text.replace('"defaults":{}', `"defaults":${defaults}`));
  return copy;
}

test.each([
  ['{"NO_SUCH":5}', "this run started with YIAN_NO_SUCH, which this version of yian does not know"],
  [
    '{"MAX_VALUE_NESTING":100000}',
    "this run recorded an invalid value YIAN_MAX_VALUE_NESTING=100000; YIAN_MAX_VALUE_NESTING accepts an integer from 1 to 100",
  ],
])("a recorded value yian can't take is an error that names it: %s", async (defaults, message) => {
  const { log: own, flow } = await waitingRun({});
  const log = recording(own, defaults);
  const calls: Record<string, () => unknown> = {
    "inspectRun with the flow": () => inspectRun(log, { flow }),
    loadRecordedFlow: () => loadRecordedFlow(log),
    foldRunLog: () => foldRunLog(log),
    agentCall: () => agentCall(log, agentCalls(log)[0]!),
    unfinishedMessages: () => unfinishedMessages(log, "reply"),
  };
  for (const [name, call] of Object.entries(calls)) {
    expect([name, await rejected((async () => call())())]).toMatchObject([name, { name: "DefaultsMismatchError", message }]);
  }
  // The records alone still say where the run stands, and what its nodes gave.
  expect(inspectRun(log).status).toBe("waiting");
  const [, first] = await everyView(log);
  expect(first).toMatchObject({ nodeId: "first", status: "succeeded", kind: null, inputs: null, missing: `the run's flow doesn't load: ${message}` });
  expect(first!.outputs[0]).toMatchObject({ name: "output", value: { a: 3n } });
});

test.each([
  ["the defaults", {}, RETRIES, "the default YIAN_* values"],
  ["raised retries", RETRIES, {}, "YIAN_AGENT_RETRIES=4, YIAN_MAX_TOTAL_NODES=5000, YIAN_MODEL_RETRIES=1"],
] as [string, Settings, Settings, string][])(
  "a flow built in code that the host loaded under other settings is refused, naming the run's: %s",
  async (_, own, others, named) => {
    const { log, flow } = await waitingRun(own, { built: true });
    const other = await loadFlow(FLOW, { env: set(others) });
    const [given, recorded] = [other, flow].map(({ compiled }) => flowFingerprint(compiled));
    const message = `flow fingerprint mismatch: recorded '${recorded}', supplied '${given}'; the run started with ${named}`;
    const calls: Record<string, () => unknown> = {
      inspectRun: () => inspectRun(log, { flow: other }),
      foldRunLog: () => foldRunLog(log, { flow: other }),
      agentCall: () => agentCall(log, agentCalls(log)[0]!, { flow: other }),
      unfinishedMessages: () => unfinishedMessages(log, "reply", { flow: other }),
    };
    for (const [name, call] of Object.entries(calls)) {
      const error = await rejected((async () => call())());
      expect([name, error]).toMatchObject([name, { message }]);
      expect(error).toBeInstanceOf(RangeError);
    }
    expect((await nodeView(log, "first", 1, { flow: other })).missing).toBe(message);
  },
);

test("agentCall reads the run's skills under its settings, and calls a host's models under the reader's", async () => {
  const name = "s".repeat(80);
  const flow = `
id: skilled
name: skilled
llm_config: {provider: openai, model: test-model}
typedefs:
  Answer: {a: int}
nodes:
  first: {kind: agent, prompt: go, skills: [${name}], output: !Answer}
output: \${first.output}
`;
  const env = set({ YIAN_MAX_SKILL_NAME_CHARS: "100", YIAN_AGENT_RETRIES: "4" });
  const skills = withEnv(env, () => new Map([[name, new Skill({ name, description: "d", instructions: "Do it." })]]));
  const log = join(mkdtempSync(join(root, "run-")), "log.jsonl");
  const model = new ScriptedModel([textReply("done"), textReply('{"a": 3}')], { provider: "openai", model: "test-model" });
  const ran = await runFlow(await loadFlow(flow, { env }), {}, { env, log, skills, models: serving(model) });
  expect(ran.status, ran.failure?.message).toBe("succeeded");
  // No request matches another digest, so the host's model is built to read how it was asked.
  writeFileSync(log, readFileSync(log, "utf8").replace(/"request_sha256":"[0-9a-f]+"/g, `"request_sha256":"${"0".repeat(64)}"`));

  const seen: string[] = [];
  const told = (method: string) => void seen.push(`${method}: ${current().agentRetries}`);
  const models = { env, structuredTarget: () => told("structuredTarget") as never, createModel: () => (told("createModel"), model) };
  const call = agentCalls(log).at(-1)!;
  const view = await withEnv(set({ YIAN_AGENT_RETRIES: "9" }), () => agentCall(log, call, { models }));
  expect([call.purpose, view.unrebuilt, view.digestMismatch, view.request?.system?.includes(name)]).toEqual(["structured_native", null, true, true]);
  expect(seen).toEqual(["structuredTarget: 9", "createModel: 9"]);
});

test("nodeViews calls onView under the reader's own settings", async () => {
  const { log } = await waitingRun(RETRIES);
  const seen: number[] = [];
  await withEnv(set({ YIAN_AGENT_RETRIES: "9" }), () => nodeViews(log, () => void seen.push(current().agentRetries)));
  expect(seen).toEqual([9, 9, 9, 9]);
});
