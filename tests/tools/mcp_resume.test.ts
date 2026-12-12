/**
 * `advance` opens the MCP servers passed to it unopened on first use, only for an unfinished run,
 * over the fake server in `tests/fixtures/mcp/`. Every run sees only the test's credential store in
 * its environment.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { Message, Response, TextPart, ToolCallPart, ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { bindToolGroups } from "../../src/nodes/agent/servers.ts";
import { CapabilityFault } from "../../src/nodes/base.ts";
import { NodeSteps } from "../../src/nodes/contracts.ts";
import {
  type AdvanceOptions,
  type RunFlowOptions,
  advance,
  agentCall,
  agentCalls,
  pendingCalls,
  release,
  runFlow,
  send,
} from "../../src/run.ts";
import { pending, type ToolContext } from "../../src/tools/context.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { listingDigest, type McpServer, mcpServer } from "../../src/tools/mcp.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { NodeStepRecord, readRunLog, type RunRecord } from "../../src/runtime/log.ts";
import { gated } from "../helpers/gate.ts";
import { expectClosed, hostEnv, killMarkers, namedOptions, pids, stdioOptions, strayProcesses } from "../helpers/mcp_helpers.ts";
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

/** A reply that makes `calls`, each a tool's name and its arguments. */
function calling(...calls: [name: string, args: JsonObject][]): Response {
  const parts = calls.map(([name, args], index) => new ToolCallPart({ id: `c${index}`, name, arguments: args }));
  return new Response({ message: new Message({ role: "assistant", parts }), finishReason: "tool_calls" });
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

/**
 * Run `worker`, granted `one`, through a reply of two calls, cut once the first one's result is
 * recorded; return the closed server.
 */
async function cutBetweenCalls(log: string): Promise<McpServer> {
  const crash = new Crash("cut between two calls");
  const [one] = fake();
  const reply = calling(["one_echo", { text: "hi" }], ["one_add", { a: 1, b: 2 }]);
  const crashed = withAppendHook(cutAfter(stepOf("tool_result"), crash), async () =>
    run(await agentFlow("one"), {}, { log, tools: { one }, models: serving(new ScriptedModel([reply])) }),
  );
  expect(await rejected(crashed)).toBe(crash);
  await expectClosed(one);
  return one;
}

/** The tool results the model read in its first request, each with whether it is an error. */
function firstResults(model: ScriptedModel): [string, boolean][] {
  const parts = model.requests[0]!.messages.flatMap((message) => message.parts.filter((part) => part instanceof ToolResultPart));
  return parts.map((part) => [part.content, part.isError]);
}

test(
  "a cut after some of a reply's calls: the restart keeps their results, closes the rest crashed and matches each digest",
  async () => {
    const log = join(dir, "run.jsonl");
    await cutBetweenCalls(log);
    const [one, file] = fake();
    const model = new ScriptedModel([answer()]);
    const resumed = await resume(await agentFlow("one"), { log, tools: { one }, models: serving(model) });
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    expect(firstResults(model)).toEqual([
      ["hi", false],
      [TOOL_OUTCOME_UNKNOWN, true],
    ]);
    expect(pids(file)).toEqual([]);
    expect([stepsOf(log, "tools_listed").length, stepsOf(log, "tools_offered").length]).toEqual([1, 1]);
    for (const call of agentCalls(log)) expect((await agentCall(log, call, { env: hostEnv(dir) })).digestMismatch).toBe(false);
    await expectClosed(one);
  },
  SLOW,
);

/** Run `worker`, granted `one`, until the gate holds its call, then release the call. */
async function releasedCall(log: string): Promise<void> {
  const [one] = fake();
  const models = serving(new ScriptedModel([calling(["one_echo", { text: "hi" }])]));
  const waiting = await run(await agentFlow("one"), {}, gated({ log, tools: { one }, models }, () => pending()));
  expect(waiting.status).toBe("waiting");
  await expectClosed(one);
  await release(log, pendingCalls(log)[0]!.callId, { env: hostEnv(dir) });
}

for (const [what, stop, results] of [
  ["a cut after some of a reply's calls", cutBetweenCalls, [["hi", false], [TOOL_OUTCOME_UNKNOWN, true]]],
  ["a held call was released", releasedCall, [["hi", false]]],
] as const) {
  test(
    `${what}, then the offered server isn't passed, or passed open: the resume is refused and appends nothing`,
    async () => {
      const log = join(dir, "run.jsonl");
      await stop(log);
      const flow = await agentFlow("one");
      const before = readFileSync(log, "utf8");
      const resumeWith = (tools: RunFlowOptions["tools"], model = new ScriptedModel([])) =>
        resume(flow, gated({ log, tools, models: serving(model) }, stop === releasedCall ? () => undefined : null));
      const missing = (await rejected(resumeWith({}))) as Error;
      expect(missing).toBeInstanceOf(RangeError);
      expect(missing.message).toContain("grants unknown tool or group 'one'");
      const [opened] = fake();
      await opened.open();
      try {
        const error = (await rejected(resumeWith({ one: opened }))) as Error;
        expect(error.message).toContain("isn't recorded; the run started without it");
      } finally {
        await opened.close();
      }
      expect(readFileSync(log, "utf8")).toBe(before);

      const [one] = fake();
      const model = new ScriptedModel([answer()]);
      expect((await resumeWith({ one }, model)).status).toBe("succeeded");
      expect(firstResults(model)).toEqual(results.map(([text, isError]) => [text, isError]));
      await expectClosed(one);
    },
    SLOW,
  );
}

/** A flow whose agents `worker`, then `later`, are granted `grant`. */
function twoAgents(grant: string): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_resume_two
name: mcp_resume_two
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [${grant}]}
  later: {kind: agent, prompt: go, runs_after: [worker], tools: [${grant}]}
output: \${later.output}
`);
}

/** The nodes that recorded a step of `kind` in the log at `log`, in order. */
function nodesOf(log: string, kind: string): string[] {
  return readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === kind ? [record.nodeId] : []));
}

/** Check that every model call of the log at `log` rebuilds to the request it recorded. */
async function expectRebuilt(log: string): Promise<void> {
  for (const call of agentCalls(log)) {
    const view = await agentCall(log, call, { env: hostEnv(dir) });
    expect([view.request === null, view.digestMismatch], `${call.nodeId} ${call.n}`).toEqual([false, false]);
  }
}

test(
  "a new version while an agent runs: the agent keeps the tools it was offered, and the next one gets the new list",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await twoAgents("fake");
    const crash = new Crash("cut after the offer");
    const v1 = mcpServer({ ...namedOptions("echo", "old"), label: "fake", version: "v1" });
    const crashed = withAppendHook(cutAfter(stepOf("tools_offered"), crash), () =>
      run(flow, {}, { log, tools: { fake: v1 }, models: serving(new ScriptedModel([])) }),
    );
    expect(await rejected(crashed)).toBe(crash);

    const v2 = mcpServer({ ...namedOptions("echo", "new"), label: "fake", version: "v2" });
    const model = new ScriptedModel([calling(["fake_old", {}], ["fake_echo", {}]), answer(), calling(["fake_new", {}]), answer()]);
    const resumed = await resume(flow, { log, tools: { fake: v2 }, models: serving(model) });
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    expect(model.requests.map((request) => request.tools.map((spec) => spec.name))).toEqual([
      ["fake_echo", "fake_old"],
      ["fake_echo", "fake_old"],
      ["fake_echo", "fake_new"],
      ["fake_echo", "fake_new"],
    ]);
    expect(stepsOf(log, "tool_result").map((step) => [step["output"], step["is_error"] ?? false])).toEqual([
      ["MCP server 'fake' doesn't offer the tool 'old' now", true],
      ["echo ran", false],
      ["new ran", false],
    ]);
    expect(stepsOf(log, "tools_listed").map((step) => step["version"])).toEqual(["v1", "v2"]);
    expect(nodesOf(log, "tools_listed")).toEqual(["worker", "later"]);
    await expectRebuilt(log);
    for (const server of [v1, v2]) await expectClosed(server);
  },
  SLOW,
);

test(
  "an agent waiting on a held call keeps the tools it was offered after another agent lists a new version",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(`
id: mcp_resume_held
name: mcp_resume_held
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(str)
nodes:
  worker: {kind: agent, prompt: go, tools: [fake]}
  heard:
    kind: call
    call: take
    input:
      from: \${input.m}
  other: {kind: agent, prompt: go, runs_after: [heard], tools: [fake]}
output: \${worker.output}
`);
    const at = (version: string, ...tools: string[]) => mcpServer({ ...namedOptions(...tools), label: "fake", version });
    const servers = [at("v1", "echo", "old"), at("v2", "echo", "new"), at("v2", "echo", "new")] as const;
    const toolsOf = (model: ScriptedModel) => model.requests.map((request) => request.tools.map((spec) => spec.name));
    const held = new ScriptedModel([calling(["fake_echo", {}])]);
    const waiting = await run(flow, {}, gated({ log, tools: { fake: servers[0] }, models: serving(held) }, () => pending()));
    expect([waiting.failure, waiting.status]).toEqual([null, "waiting"]);

    // `other` lists the new version while `worker` still waits.
    await send(log, "m", "go", { env: hostEnv(dir) });
    const other = new ScriptedModel([calling(["fake_new", {}]), answer()]);
    const listed = await resume(flow, gated({ log, tools: { fake: servers[1] }, models: serving(other) }, () => undefined));
    expect([listed.failure, listed.status]).toEqual([null, "waiting"]);
    expect(toolsOf(other)).toEqual([["fake_echo", "fake_new"], ["fake_echo", "fake_new"]]);

    await release(log, pendingCalls(log)[0]!.callId, { env: hostEnv(dir) });
    const model = new ScriptedModel([calling(["fake_old", {}]), answer()]);
    const resumed = await resume(flow, gated({ log, tools: { fake: servers[2] }, models: serving(model) }, () => undefined));
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    expect(toolsOf(model)).toEqual([["fake_echo", "fake_old"], ["fake_echo", "fake_old"]]);
    expect(stepsOf(log, "tool_result").map((step) => step["output"])).toEqual([
      "new ran",
      "echo ran",
      "MCP server 'fake' doesn't offer the tool 'old' now",
    ]);
    expect(nodesOf(log, "tools_offered")).toEqual(["worker", "other"]);
    await expectRebuilt(log);
    for (const server of servers) await expectClosed(server);
  },
  SLOW,
);

test(
  "a cut after a listing that gives no tools again: the restart reuses it, or lists another version, and records the offer once",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await twoAgents("fake");
    const at = (version: string): [McpServer, string] => {
      const file = join(dir, `marker-${markers.length + 1}`);
      markers.push(file);
      return [mcpServer({ ...stdioOptions("--marker", file), label: "fake", version }), file];
    };
    const [v1] = at("v1");
    const first = new Crash("cut after the first offer");
    const started = withAppendHook(cutAfter(stepOf("tools_offered"), first), () =>
      run(flow, {}, { log, tools: { fake: v1 }, models: serving(new ScriptedModel([])) }),
    );
    expect(await rejected(started)).toBe(first);
    const [v2, v2File] = at("v2");
    const second = new Crash("cut after the second listing");
    const listed = withAppendHook(cutAfter(stepOf("tools_listed"), second), () =>
      resume(flow, { log, tools: { fake: v2 }, models: serving(new ScriptedModel([answer()])) }),
    );
    expect(await rejected(listed)).toBe(second);
    expect(pids(v2File)).toHaveLength(1);
    expect(stepsOf(log, "tools_listed").map((step) => [step["version"], step["tools"] === null])).toEqual([["v1", false], ["v2", true]]);
    expect(nodesOf(log, "tools_offered")).toEqual(["worker"]);

    const cut = readFileSync(log);
    for (const [version, opens] of [["v2", 0], ["v3", 1]] as const) {
      const copy = join(dir, `run-${version}.jsonl`);
      writeFileSync(copy, cut);
      const [server, file] = at(version);
      const model = new ScriptedModel([answer()]);
      const resumed = await resume(flow, { log: copy, tools: { fake: server }, models: serving(model) });
      expect([resumed.failure, resumed.status], version).toEqual([null, "succeeded"]);
      expect(pids(file), version).toHaveLength(opens);
      expect(stepsOf(copy, "tools_listed").map((step) => [step["version"], step["tools"] === null]), version).toEqual(
        [["v1", false], ["v2", true], ["v3", true]].slice(0, 2 + opens),
      );
      expect(nodesOf(copy, "tools_offered"), version).toEqual(["worker", "later"]);
      expect(model.requests[0]!.tools.map((spec) => spec.name), version).toContain("fake_echo");
      await expectRebuilt(copy);
      await expectClosed(server, file);
    }
    for (const server of [v1, v2]) await expectClosed(server);
  },
  SLOW,
);

for (const [what, kind, offers] of [
  ["their one listing and their offers", "tools_listed", 0],
  ["their two offers", "tools_offered", 1],
] as const) {
  test(
    `two agents starting together, cut between ${what}: the restart opens nothing, and each records one offer of that listing`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await loadFlow(`
id: mcp_resume_together
name: mcp_resume_together
llm_config: {provider: openai, model: test-model}
nodes:
  a: {kind: agent, prompt: go, tools: [one]}
  b: {kind: agent, prompt: go, tools: [one]}
output: \${a.output}
`);
      const crash = new Crash("cut between records");
      const [one, oneFile] = fake();
      const crashed = withAppendHook(cutAfter(stepOf(kind), crash), () =>
        run(flow, {}, { log, tools: { one }, models: serving(new ScriptedModel([])) }),
      );
      expect(await rejected(crashed)).toBe(crash);
      expect(pids(oneFile)).toHaveLength(1);
      expect([stepsOf(log, "tools_listed").length, stepsOf(log, "tools_offered").length]).toEqual([1, offers]);

      const [again, againFile] = fake();
      const resumed = await resume(flow, { log, tools: { one: again }, models: serving(new ScriptedModel([answer(), answer()])) });
      expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
      expect(pids(againFile)).toEqual([]);
      const [listing, ...more] = stepsOf(log, "tools_listed");
      expect(more).toEqual([]);
      expect(nodesOf(log, "tools_offered").sort()).toEqual(["a", "b"]);
      const groups = [{ group: "one", place: null, source: "mcp", digest: listing!["digest"]! }];
      expect(stepsOf(log, "tools_offered").map((offer) => offer["groups"])).toEqual([groups, groups]);
      await expectRebuilt(log);
      for (const server of [one, again]) await expectClosed(server);
    },
    SLOW,
  );
}

for (const [what, kind] of [
  ["its recorded offer", "tools_offered"],
  ["a listing the run recorded", "tools_listed"],
] as const) {
  test(
    `a tool that would show under a built-in's name, from ${what}, fails the agent before any model call`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await agentFlow("background");
      const crash = new Crash("cut");
      const first = mcpServer({ ...namedOptions("go"), label: "named" });
      const crashed = withAppendHook(cutAfter(stepOf(kind), crash), () =>
        run(flow, {}, { log, tools: { background: first }, models: serving(new ScriptedModel([])) }),
      );
      expect(await rejected(crashed)).toBe(crash);
      // The log of a yian that didn't reserve the name yet: the same listing, its tool named `wait`.
      const before = stepsOf(log, "tools_listed")[0]!;
      const tools = [{ ...(before["tools"] as JsonObject[])[0]!, name: "wait" }];
      const text = readFileSync(log, "utf8").replace('"name":"go"', '"name":"wait"').replaceAll(before["digest"] as string, listingDigest(tools as never));
      writeFileSync(log, text);

      const again = mcpServer({ ...namedOptions("wait"), label: "named" });
      const model = new ScriptedModel([answer("never")]);
      const resumed = await resume(flow, { log, tools: { background: again }, models: serving(model) });
      expect(resumed.status).toBe("failed");
      expect(resumed.failure!.message).toContain("would show as `background_wait`, a name yian reserves");
      expect(model.requests).toEqual([]);
      for (const server of [first, again]) await expectClosed(server);
    },
    SLOW,
  );
}

const HOST_GROUP = "agent node 'worker' was offered tool group 'one', an array of the host's tools, which this version of yian can't offer again";

test(
  "a log whose agent was offered a host's group, as a later yian writes, is read; its resume is refused, and fails nothing a later yian would resume",
  async () => {
    const log = join(dir, "run.jsonl");
    await cutBetweenCalls(log);
    const listed = stepsOf(log, "tools_listed")[0]!;
    const text = readFileSync(log, "utf8").replaceAll('"source":"mcp"', '"source":"host"');
    writeFileSync(log, text);
    expect([...stepsOf(log, "tools_listed"), ...(stepsOf(log, "tools_offered")[0]!["groups"] as JsonObject[])]).toEqual([
      { ...listed, source: "host" },
      { group: "one", place: null, source: "host", digest: listed["digest"]! },
    ]);

    const call = await agentCall(log, agentCalls(log)[0]!, { env: hostEnv(dir) });
    expect(call.digestMismatch).toBe(false);
    expect(call.request!.tools.map((spec) => spec.name)).toContain("one_echo");

    const flow = await agentFlow("one");
    const [one, marker] = fake();
    const model = new ScriptedModel([answer("never")]);
    const error = await rejected(resume(flow, { log, tools: { one }, models: serving(model) }));
    expect((error as Error).message).toContain(HOST_GROUP);
    expect(model.requests).toEqual([]);
    expect(pids(marker)).toEqual([]);
    const after = readFileSync(log, "utf8");
    expect(after).toStartWith(text);
    const added = after.slice(text.length).trimEnd().split("\n");
    expect(added.map((line) => (JSON.parse(line) as JsonObject)["kind"])).toEqual(["run_resumed", "node_started"]);

    // As a server's again, the offer is one this yian binds, as the later yian binds the host's.
    writeFileSync(log, after.replaceAll('"source":"host"', '"source":"mcp"'));
    const [again] = fake();
    const resumed = await resume(flow, { log, tools: { one: again }, models: serving(new ScriptedModel([answer()])) });
    expect([resumed.failure, resumed.status]).toEqual([null, "succeeded"]);
    for (const server of [one, again]) await expectClosed(server);
  },
  SLOW,
);

test.each([
  ["a server the call doesn't pass", "mcp", "agent node 'worker' was offered MCP server 'one', which this call doesn't pass"],
  ["a group of the host's", "host", HOST_GROUP],
])("a start whose recorded offer names %s rejects the run, and records nothing", async (_what, source, message) => {
  const digest = listingDigest([]);
  const offer = { kind: "tools_offered", sets: {}, groups: [{ group: "one", place: null, source, digest }], left_out: [] };
  const recorded: unknown[] = [];
  const steps = new NodeSteps(2, [offer], (step) => recorded.push(step));
  const error = await rejected(bindToolGroups([{ kind: "name", name: "one" }], new ToolSet({}), steps, { nodeId: "worker" }));
  expect(error).toBeInstanceOf(CapabilityFault);
  expect((error as Error).message).toContain(message);
  expect(recorded).toEqual([]);
});
