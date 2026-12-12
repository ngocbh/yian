/**
 * `advance` opens the MCP servers passed to it unopened on first use, only for an unfinished run,
 * over the fake server in `tests/fixtures/mcp/`. Every run sees only the test's credential store in
 * its environment.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { Message, Response, TextPart, ToolCallPart, ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { type AdvanceOptions, type RunFlowOptions, advance, agentCall, agentCalls, runFlow } from "../../src/run.ts";
import type { ToolContext } from "../../src/tools/context.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { type McpServer, mcpServer } from "../../src/tools/mcp.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { NodeStepRecord, readRunLog, type RunRecord } from "../../src/runtime/log.ts";
import { expectClosed, hostEnv, killMarkers, pids, stdioOptions, strayProcesses } from "../helpers/mcp_helpers.ts";
import { Crash, rejected } from "../helpers/run_state_fixtures.ts";

const SLOW = 30_000;
const markers: string[] = [];
let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-mcp-resume-"));
});

afterEach(() => {
  killMarkers(markers.splice(0));
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

const WHOAMI_FLOW = `
id: mcp_resume
name: mcp_resume
nodes:
  call:
    kind: call
    call: {fake: whoami}
output: \${call.output}
`;

/** `runFlow` in `hostEnv(dir)`. */
function run(flow: ComposedFlow, inputs: Readonly<Record<string, unknown>>, options: RunFlowOptions = {}) {
  return runFlow(flow, inputs, { env: hostEnv(dir), ...options });
}

/** `advance` in `hostEnv(dir)`. */
function resume(flow: ComposedFlow, options: AdvanceOptions) {
  return advance({ env: hostEnv(dir), ...options });
}

/** An unopened fake server over stdio, its pid appended to a fresh marker file. */
function fake(): [McpServer, string] {
  const file = join(dir, `marker-${markers.length + 1}`);
  markers.push(file);
  return [mcpServer(stdioOptions("--marker", file)), file];
}

/** Crash a run of `text` (`WHOAMI_FLOW`) inside its TOOL node and return the call's context. */
async function crashedRun(log: string, text = WHOAMI_FLOW): Promise<ToolContext> {
  const seen: ToolContext[] = [];
  const crash = new Crash("simulated crash");
  let frozen = false;
  const whoami = tool({
    name: "whoami",
    description: "Crash the process on the call.",
    parameters: { type: "object", properties: {} },
    execute: (_args, ctx) => {
      seen.push(ctx);
      frozen = true;
      return "never recorded";
    },
  });
  const freeze = () => {
    if (frozen) throw crash;
  };
  const flow = await loadFlow(text);
  const crashed = withAppendHook(freeze, () => run(flow, {}, { log, tools: { fake: [whoami] }, runId: "run-5c2e" }));
  expect(await rejected(crashed)).toBe(crash);
  expect(seen).toHaveLength(1);
  return seen[0]!;
}

test(
  "a resumed tool node calls an unopened server which the resume closes",
  async () => {
    const log = join(dir, "run.jsonl");
    const first = await crashedRun(log);
    const [server, marker] = fake();

    const resumed = await resume(await loadFlow(WHOAMI_FLOW), { log, tools: { fake: server } });

    expect(resumed.failure).toBeNull();
    expect(resumed.status).toBe("succeeded");
    expect(first.callId).toBe("run-5c2e/call");
    expect(resumed.output).toBe(`run-5c2e/call ${first.attempt + 1}`);
    await expectClosed(server, marker);
  },
  SLOW,
);

test(
  "resuming a finished run starts no server",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(WHOAMI_FLOW);
    const whoami = tool({
      name: "whoami",
      description: "Answer without a server.",
      parameters: { type: "object", properties: {} },
      execute: () => "local",
    });
    const finished = await run(flow, {}, { log, tools: { fake: [whoami] } });
    expect(finished.status).toBe("succeeded");
    const [server, marker] = fake();

    const resumed = await resume(flow, { log, tools: { fake: server } });

    expect(resumed.status).toBe("succeeded");
    expect(resumed.output).toBe("local");
    expect(existsSync(marker)).toBe(false);
    await expectClosed(server);
  },
  SLOW,
);

test(
  "a bad entry fails before the log is touched",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(WHOAMI_FLOW);
    await crashedRun(log);
    const before = [readFileSync(log), statSync(log, { bigint: true }).mtimeNs];
    const [server, marker] = fake();

    const error = await rejected(
      resume(flow, { log, tools: { fake: server, g: [(text: string) => text] as never } }),
    );

    expect(error).toBeInstanceOf(TypeError);
    expect((error as Error).message).toStartWith('tools["g"][0] must be a FunctionTool');
    expect([readFileSync(log), statSync(log, { bigint: true }).mtimeNs]).toEqual(before);
    expect(existsSync(marker)).toBe(false);
    await expectClosed(server);
    const resumed = await resume(flow, { log, tools: { fake: server } });
    expect(resumed.status).toBe("succeeded");
  },
  SLOW,
);

test(
  "a server that doesn't start on resume is a failed attempt the call retries, and a later resume finishes it",
  async () => {
    const log = join(dir, "run.jsonl");
    const text = WHOAMI_FLOW.replace("call: {fake: whoami}", "call: {fake: whoami}\n    retries: 2");
    const flow = await loadFlow(text);
    await crashedRun(log, text);
    const badFile = join(dir, "bad");
    markers.push(badFile);
    const bad = mcpServer({ ...stdioOptions("--marker", badFile, "--stderr", "boom"), label: "bad" });
    // The host stops the resume once the call's failed attempt is in, while it waits to retry.
    const stop = new AbortController();
    const failed = (_log: unknown, record: unknown) => {
      if (record instanceof NodeStepRecord && record.step["event"] === "failed") queueMicrotask(() => stop.abort(new Error("stopped")));
    };

    const error = await rejected(withAppendHook(failed, () => resume(flow, { log, tools: { fake: bad }, signal: stop.signal })));

    expect(error).toBe(stop.signal.reason);
    expect(pids(badFile)).toHaveLength(1);
    await expectClosed(bad, badFile);
    const [server, marker] = fake();
    const resumed = await resume(flow, { log, tools: { fake: server } });
    expect(resumed.failure).toBeNull();
    expect(resumed.output).toStartWith("run-5c2e/call ");
    await expectClosed(server, marker);
  },
  SLOW,
);

test(
  "a check that needs no tools fails before the server starts",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(WHOAMI_FLOW);
    await crashedRun(log);
    const [server, marker] = fake();

    const error = await rejected(resume(flow, { log, tools: { fake: server }, skills: new Map([["x", {}]]) as never }));

    expect(error).toBeInstanceOf(TypeError);
    expect((error as Error).message).toContain("skills");
    expect(existsSync(marker)).toBe(false);
    await expectClosed(server);
    const resumed = await resume(flow, { log, tools: { fake: server } });
    expect(resumed.status).toBe("succeeded");
  },
  SLOW,
);

test(
  "a stop before the servers open on resume starts none",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(WHOAMI_FLOW);
    await crashedRun(log);
    const [a, markerA] = fake();
    const [b, markerB] = fake();
    const stop = new AbortController();
    stop.abort(new Error("stopped"));

    expect(await rejected(resume(flow, { log, tools: { a, b }, signal: stop.signal }))).toBe(stop.signal.reason);

    expect(existsSync(markerA) || existsSync(markerB)).toBe(false);
    await expectClosed(a);
    await expectClosed(b);
    const [server] = fake();
    const resumed = await resume(flow, { log, tools: { fake: server } });
    expect(resumed.status).toBe("succeeded");
    await expectClosed(server);
  },
  SLOW,
);

/** A flow whose AGENT `worker` is granted `grants`. */
function agentFlow(grants: string): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_resume_agent
name: mcp_resume_agent
llm_config: {provider: openai, model: test-model}
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [${grants}]
output: \${worker.output}
`);
}

/** A model access that serves `model` for every agent. */
function serving(model: ScriptedModel): ModelAccess {
  return { env: hostEnv(dir), createModel: () => model };
}

/** A final answer. */
function answer(text = "done"): Response {
  return new Response({ message: new Message({ role: "assistant", parts: [new TextPart(text)] }), finishReason: "stop" });
}

/** A reply that calls the tool `name` with `args`. */
function calling(name: string, args: JsonObject): Response {
  const call = new ToolCallPart({ id: "c0", name, arguments: args });
  return new Response({ message: new Message({ role: "assistant", parts: [call] }), finishReason: "tool_calls" });
}

/** The steps of `kind` the log at `log` holds. */
function stepsOf(log: string, kind: string): JsonObject[] {
  return readRunLog(log).flatMap(({ record }) =>
    record instanceof NodeStepRecord && record.step["kind"] === kind ? [record.step as JsonObject] : [],
  );
}

/** A hook that refuses the first append after the one `cut` picks, as a crash there would. */
function cutAfter(cut: (record: RunRecord) => boolean, crash: Crash) {
  let seen = false;
  return (_log: unknown, record: RunRecord) => {
    if (seen) throw crash;
    seen = cut(record);
  };
}

/** Whether `record` is an agent's step of `kind`. */
const stepOf = (kind: string) => (record: RunRecord) => record instanceof NodeStepRecord && record.step["kind"] === kind;

for (const [what, grants] of [
  ["its one server's listing", ["one"]],
  ["the first of its two servers' listings", ["one", "two"]],
] as const) {
  test(
    `a cut after ${what}: the restart is fresh, lists only what the run didn't, and records the offer once`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await agentFlow(grants.join(", "));
      const crash = new Crash("cut after a listing");
      const first = Object.fromEntries(grants.map((key) => [key, fake()[0]]));
      const crashed = withAppendHook(cutAfter(stepOf("tools_listed"), crash), () =>
        run(flow, {}, { log, tools: first, models: serving(new ScriptedModel([answer("never")])) }),
      );
      expect(await rejected(crashed)).toBe(crash);
      expect(stepsOf(log, "tools_listed").map((step) => step["group"])).toEqual(["one"]);
      expect(stepsOf(log, "tools_offered")).toEqual([]);

      const again = grants.map(() => fake());
      const model = new ScriptedModel([answer()]);
      const resumed = await resume(flow, { log, tools: Object.fromEntries(grants.map((key, index) => [key, again[index]![0]])), models: serving(model) });
      expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
      // `one`'s listing is reused, so it doesn't open; `two` lists now.
      expect(again.map(([, file]) => pids(file).length)).toEqual(grants.map((key) => (key === "one" ? 0 : 1)));
      const listed = stepsOf(log, "tools_listed");
      expect(listed.map((step) => step["group"])).toEqual([...grants]);
      const [offer] = stepsOf(log, "tools_offered") as [JsonObject];
      expect(stepsOf(log, "tools_offered")).toHaveLength(1);
      expect(offer["groups"]).toEqual(listed.map((step) => ({ group: step["group"]!, place: null, source: "mcp", digest: step["digest"]! })));
      expect(model.requests[0]!.tools.map((spec) => spec.name)).toContain("one_echo");
      expect((await agentCall(log, agentCalls(log)[0]!, { env: hostEnv(dir) })).digestMismatch).toBe(false);
      for (const server of [...Object.values(first), ...again.map(([server]) => server)]) await expectClosed(server);
    },
    SLOW,
  );
}

test(
  "a cut after the offer: the restart reads it, lists and records nothing, and gives the model the same tools",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await agentFlow("one, gone");
    const crash = new Crash("cut after the offer");
    const [one, oneFile] = fake();
    const gone = mcpServer({ command: join(dir, "no-such-command"), label: "gone" });
    const firstModel = new ScriptedModel([answer("never")]);
    const crashed = withAppendHook(cutAfter(stepOf("tools_offered"), crash), () =>
      run(flow, {}, { log, tools: { one, gone }, models: serving(firstModel) }),
    );
    expect(await rejected(crashed)).toBe(crash);
    const before = readFileSync(log, "utf8");

    // `gone` starts now, but the invocation keeps its offer: it stays left out.
    const [oneAgain, oneAgainFile] = fake();
    const [goneAgain, goneAgainFile] = fake();
    const model = new ScriptedModel([answer()]);
    const resumed = await resume(flow, { log, tools: { one: oneAgain, gone: goneAgain }, models: serving(model) });
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    expect([pids(oneFile).length, pids(oneAgainFile).length, pids(goneAgainFile).length]).toEqual([1, 0, 0]);
    const after = readFileSync(log, "utf8").slice(before.length);
    expect(after).not.toContain('"tools_listed"');
    expect(after).not.toContain('"tools_offered"');
    const tools = model.requests[0]!.tools.map((spec) => spec.name);
    expect(tools.some((name) => name.startsWith("one_"))).toBe(true);
    expect(tools.some((name) => name.startsWith("gone_"))).toBe(false);
    expect(model.requests[0]!.messages[0]!.text()).toContain("The tools of MCP server 'gone' aren't offered: it didn't start.");
    expect((await agentCall(log, agentCalls(log)[0]!, { env: hostEnv(dir) })).digestMismatch).toBe(false);
    for (const server of [one, gone, oneAgain, goneAgain]) await expectClosed(server);
  },
  SLOW,
);

test(
  "a cut after a model call to an offered server's tool: the restart closes the call crashed, and the model reads that its outcome is unknown",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await agentFlow("one");
    const crash = new Crash("cut in the call");
    const [one] = fake();
    // The model call is recorded; the tool call's result never is.
    const started = (record: RunRecord) => record instanceof NodeStepRecord && record.step["kind"] === "model_call";
    const crashed = withAppendHook(cutAfter(started, crash), () =>
      run(flow, {}, { log, tools: { one }, models: serving(new ScriptedModel([calling("one_echo", { text: "hi" })])) }),
    );
    expect(await rejected(crashed)).toBe(crash);
    const [again, againFile] = fake();
    const model = new ScriptedModel([answer()]);
    const resumed = await resume(flow, { log, tools: { one: again }, models: serving(model) });
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    const results = model.requests[0]!.messages.flatMap((message) => message.parts.filter((part) => part instanceof ToolResultPart));
    expect(results.map((part) => [part.content, part.isError])).toEqual([[TOOL_OUTCOME_UNKNOWN, true]]);
    expect(pids(againFile)).toHaveLength(0);
    expect(stepsOf(log, "tools_listed")).toHaveLength(1);
    expect(stepsOf(log, "tools_offered")).toHaveLength(1);
    for (const call of agentCalls(log)) expect((await agentCall(log, call, { env: hostEnv(dir) })).digestMismatch).toBe(false);
    await expectClosed(one);
    await expectClosed(again);
  },
  SLOW,
);
