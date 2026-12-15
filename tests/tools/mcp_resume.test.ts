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
import type { Failure } from "../../src/diagnostics.ts";
import { ReplayDegraded, type RunEvent } from "../../src/events.ts";
import { Message, Response, TextPart, ToolCallPart, ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { SKIPPED_TOOL_RESULT, TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { bindToolGroups, offeredGrants } from "../../src/nodes/agent/servers.ts";
import { CapabilityFault } from "../../src/nodes/base.ts";
import { type LeftOutReason, NodeSteps } from "../../src/nodes/contracts.ts";
import {
  type AdvanceOptions,
  type RunFlowOptions,
  advance,
  agentCall,
  agentCalls,
  complete,
  interrupt,
  pendingCalls,
  release,
  runFlow,
  send,
} from "../../src/run.ts";
import { pending, type ToolContext } from "../../src/tools/context.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { asToolGrant, grantText } from "../../src/tools/grants.ts";
import { listingDigest, type McpServer, mcpServer, type MemberGroup, NO_LISTINGS, RunServers } from "../../src/tools/mcp.ts";
import { isToolGroups, type ToolEntry, toolGroups, type ToolGroups, ToolSet } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { PreservedThinkingApi, signedThinking, textBlock, thinkingIn, toolUse } from "../helpers/anthropic_stub.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { NodeStartedRecord, NodeStepRecord, readRunLog, type RunRecord, type RunStartedRecord } from "../../src/runtime/log.ts";
import { gated } from "../helpers/gate.ts";
import { badForeignSets, expectClosed, hostEnv, killMarkers, namedOptions, pids, stdioOptions, strayProcesses } from "../helpers/mcp_helpers.ts";
import { Crash, rejected, userText } from "../helpers/run_state_fixtures.ts";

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
    // Nor does a set from another copy of yian, whose members this one hasn't checked.
    for (const [mcp, kind, message] of badForeignSets()) {
      const refused = (await rejected(resume(flow, { log, tools: { mcp } }))) as Error;
      expect([refused instanceof kind, refused.message]).toEqual([true, message]);
    }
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

/** A flow whose AGENT `worker` is granted `grants`; `steered` gives it the steer inbox `m`. */
function agentFlow(grants: string, steered = false): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_resume_agent
name: mcp_resume_agent
llm_config: {provider: openai, model: test-model}
${steered ? "input:\n  m: !Inbox(str)\n" : ""}nodes:
  worker:
    kind: agent
    prompt: go
    tools: [${grants}]
${steered ? "    steer_inbox: \${input.m}\n    output: !Optional(str)\n" : ""}output: \${worker.output}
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
 * Run `worker`, granted `one`, through a reply of two calls, cut once the second one has started;
 * return the closed server.
 */
async function cutInSecondCall(log: string): Promise<McpServer> {
  const crash = new Crash("cut in the second call");
  let starts = 0;
  const second = (record: RunRecord) => stepOf("calls_started")(record) && ++starts === 2;
  const [one] = fake();
  const reply = calling(["one_echo", { text: "hi" }], ["one_add", { a: 1, b: 2 }]);
  const crashed = withAppendHook(cutAfter(second, crash), async () =>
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
  "a cut in the second of a reply's calls: the restart keeps the first's result, closes the second crashed and matches each digest",
  async () => {
    const log = join(dir, "run.jsonl");
    await cutInSecondCall(log);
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
  ["a cut in the second of a reply's calls", cutInSecondCall, [["hi", false], [TOOL_OUTCOME_UNKNOWN, true]]],
  ["a held call was released", releasedCall, [["hi", false]]],
] as const) {
  test(
    `${what}, then the offered server is passed open: the resume is refused and appends nothing`,
    async () => {
      const log = join(dir, "run.jsonl");
      await stop(log);
      const flow = await agentFlow("one");
      const before = readFileSync(log, "utf8");
      const resumeWith = (tools: RunFlowOptions["tools"], model = new ScriptedModel([])) =>
        resume(flow, gated({ log, tools, models: serving(model) }, stop === releasedCall ? () => undefined : null));
      const [opened] = fake();
      await opened.open();
      try {
        const error = (await rejected(resumeWith({ one: opened }))) as Error;
        expect(error.message).toBe(KIND.replace("fake", "one"));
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

/** Bind the one group `one` of a recorded offer, of `place` and `source`, with `tools`; nothing is recorded. */
async function bindOffer(tools: ToolSet, source: "mcp" | "host", place: string | null = null) {
  const digest = listingDigest(ONE_TOOLS);
  const offer = { kind: "tools_offered", sets: {}, groups: [{ group: "one", place, source, digest }], left_out: [] };
  const recorded: unknown[] = [];
  const steps = new NodeSteps(2, [offer], (step) => recorded.push(step));
  try {
    return await bindToolGroups([{ kind: "name", name: "one" }], tools, steps, { nodeId: "worker" });
  } finally {
    expect(recorded).toEqual([]);
  }
}

const ONE_TOOLS = [{ name: "echo", description: "Echo.", parameters: { type: "object", properties: {} }, resumable: false, background: null }];

/** The run's servers `servers` and its sets' `members`, with `one`'s listing of `ONE_TOOLS` recorded, from a server and from an array. */
function listedServers(servers: Record<string, McpServer>, members: readonly MemberGroup[] = []): ToolSet {
  const run = new RunServers(Object.entries(servers), "r", NO_LISTINGS, members);
  const listing = { group: "one", version: null, allow: null, deny: null, digest: listingDigest(ONE_TOOLS), tools: ONE_TOOLS };
  for (const source of ["mcp", "host"] as const) run.noteListing({ ...listing, source });
  return new ToolSet({}).withServers(run, ["one"]);
}

test("an offered group the call passes at another place, or as another kind, keeps its tools, each unavailable", async () => {
  const [one, marker] = fake();
  const echo = tool({ name: "echo", description: "Echo.", parameters: { type: "object", properties: {} }, execute: () => "live" });
  const at = (place: string, group: MemberGroup["group"], holder = true): MemberGroup => ({ key: "one", place, group, holder, hostOpened: false });
  const server = "MCP server 'one' isn't available now";
  const group = "tool group 'one' isn't available now";
  for (const [tools, source, place, text] of [
    [listedServers({ one }), "mcp", null, null],
    [listedServers({ one }), "mcp", "set", server],
    [listedServers({}), "mcp", null, server],
    [listedServers({}, [at("set", one)]), "mcp", "set", null],
    [listedServers({}, [at("set", one)]), "mcp", null, server],
    [listedServers({}, [at("other", one), at("set", one, false)]), "mcp", "set", server],
    // A top-level entry, or an earlier set's member, holds the key.
    [listedServers({}, [at("set", one, false)]), "mcp", "set", server],
    [listedServers({}, [at("set", [echo])]), "host", "set", null],
    [listedServers({}, [at("other", [echo])]), "host", "set", group],
    [listedServers({}, [at("set", [echo], false)]), "host", "set", group],
    [listedServers({}), "host", "set", group],
    // A key keeps no kind: the array passed where a server was, or the reverse, isn't the one offered.
    [listedServers({}, [at("set", [echo])]), "mcp", "set", server],
    [listedServers({}, [at("set", one)]), "host", "set", group],
  ] as const) {
    const bound = await bindOffer(tools, source, place);
    expect([bound.groups.get("one")!.map((each) => each.name), [...bound.unavailable]]).toEqual([["echo"], text === null ? [] : [['["one","echo"]', text]]]);
    expect(bound.groups.get("one")![0] === echo).toBe(source === "host" && text === null);
    expect(bound.sources.get('["one","echo"]')).toEqual(
      source === "mcp" ? { kind: "mcp", server: "one", tool: "echo" } : { kind: "host", group: "one", tool: "echo" },
    );
  }
  expect(pids(marker)).toEqual([]);
});

test("the start of an agent whose bare grant and group grant of one name reach two groups fails, naming it, before anything opens", async () => {
  // Run start refuses these grants, so the start is driven alone.
  const [server, marker] = fake();
  const steps = new NodeSteps(1, [], () => {
    throw new Error("nothing is recorded");
  });
  const grants = [asToolGrant("search"), { kind: "group", group: "search", tools: ["query"] }] as const;
  const bind = (servers: RunServers, recorded: string[] | null) =>
    bindToolGroups(grants, new ToolSet({ toolbox: [staticTool("search")] }).withServers(servers, recorded), steps, { nodeId: "reply" });
  const member = new RunServers([], "r", NO_LISTINGS, [{ key: "search", place: "mcp", group: server, holder: true, hostOpened: false }]);
  const message = "agent node 'reply' grants `search` as `toolbox`'s tool and as a tool group of its own; grant `{toolbox: [search]}`";
  // At the run's start, and at an advance that first passes the name.
  for (const recorded of [null, []]) {
    const error = (await rejected(bind(member, recorded))) as Error;
    expect([error instanceof RangeError, error.message]).toEqual([true, message]);
  }
  expect(pids(marker)).toEqual([]);
});

test("a set's grant becomes its offered members', and a grant stays when the group left out under its key isn't the one it names", () => {
  const grants = [asToolGrant("one"), { kind: "group", group: "one", tools: ["echo"] }, asToolGrant("mcp"), asToolGrant("two")] as const;
  const sets = new Map([["mcp", ["x", "y"]]]);
  const offered = { kept: new Set(["one"]), none: new Set<string>() };
  const left = (reason: LeftOutReason, place: string | null = "mcp") => [{ group: "one", place, source: "mcp", reason, error: null }] as const;
  const names = (groups: Set<string>, leftOut: ReturnType<typeof left>, unlisted: string[] = []) =>
    offeredGrants(grants, { groups, sets, leftOut, unlisted: new Set(unlisted) }).map(grantText);
  const rest = ["x", "y", "two"];
  const all = ["one", "{one: [echo]}", ...rest];
  // Left out as itself, at either place.
  for (const place of [null, "mcp"]) for (const reason of ["didnt_start", "not_passed"] as const) expect(names(offered.none, left(reason, place))).toEqual(rest);
  expect(names(offered.none, [] as never, ["one"])).toEqual(rest);
  // The key is offered at one place and left out at another.
  for (const reason of ["didnt_start", "name_clash"] as const) expect(names(offered.kept, left(reason))).toEqual(all);
  // A set's member is left out for its names only when no grant names it: the grant is a static tool's.
  for (const reason of ["name_clash", "reserved_name", "bad_name", "refused_label"] as const) expect(names(offered.none, left(reason))).toEqual(all);
});

/**
 * A chat granting its agent `reply` `grants`: each message `m` holds starts `reply` on the
 * conversation so far, which holds its earlier calls and their results.
 */
function chatFlow(grants: string, llm = "provider: openai, model: test-model"): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_resume_chat
name: mcp_resume_chat
llm_config: {${llm}}
input:
  m: !Inbox(Message)
defs:
  turn:
    input:
      history: !list(Message)
      closed: !bool
      m: !Inbox(Message)
    nodes:
      heard:
        kind: call
        call: take
        input: {from: "\${input.m}", take: all}
      reply:
        kind: agent
        input: {talk: "\${input.history + heard.output.events}"}
        tools: [${grants}]
        system_prompt: Be exact.
        prompt:
          - \${talk}
        output: !str
    output:
      history: \${input.history + heard.output.events + reply.new_messages}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input: {history: [], closed: false, m: "\${input.m}"}
    while: not closed
output: \${chat.output.closed}
`);
}

/** Send `text` to the chat `flow` runs in `log`, then `advance` it with `options`; it waits for the next message. */
async function say(log: string, flow: ComposedFlow, text: string, options: Omit<AdvanceOptions, "log">): Promise<void> {
  await send(log, "m", userText(text), { env: hostEnv(dir) });
  const result = await resume(flow, { log, ...options });
  expect([result.failure, result.status]).toEqual([null, "waiting"]);
}

/** The names of the tools each request `model` was sent offers. */
const toolsOf = (model: ScriptedModel) => model.requests.map((request) => request.tools.map((spec) => spec.name));

/** The offer's one group left out because the call didn't pass it. */
const notPassed = (group: string, source: "mcp" | null = "mcp") => ({ group, place: null, source, reason: "not_passed", error: null });

test(
  "advance without a server the flow names isn't refused: a fresh start reads that it isn't available now and gets none of its tools, until a call passes it again",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("fake, other");
    const servers: McpServer[] = [];
    const at = () => {
      servers.push(mcpServer({ ...namedOptions("echo"), label: "SECRET-LABEL" }));
      return servers.at(-1)!;
    };
    expect((await run(flow, {}, { log, tools: { fake: at(), other: at() } })).status).toBe("waiting");

    const first = new ScriptedModel([calling(["fake_echo", {}]), answer()]);
    await say(log, flow, "one", { tools: { fake: at() }, models: serving(first) });
    expect(toolsOf(first)).toEqual([["fake_echo"], ["fake_echo"]]);
    // `other` was never listed, so its kind isn't known.
    const [system] = first.requests[0]!.messages;
    expect(system!.text()).toEndWith("Be exact.\n\nThe tools of tool group 'other' aren't offered: it isn't available now.");

    const second = new ScriptedModel([answer()]);
    await say(log, flow, "two", { tools: {}, models: serving(second) });
    expect(toolsOf(second)).toEqual([[]]);
    expect(second.requests[0]!.messages[0]!.text()).toEndWith(
      "Be exact.\n\nThe tools of MCP server 'fake' aren't offered: it isn't available now.\n\n" +
        "The tools of tool group 'other' aren't offered: it isn't available now.",
    );

    const third = new ScriptedModel([answer()]);
    await say(log, flow, "three", { tools: { other: at(), fake: at() }, models: serving(third) });
    expect(toolsOf(third)).toEqual([["fake_echo", "other_echo"]]);
    expect(third.requests[0]!.messages[0]!.text()).toBe("Be exact.");

    expect(stepsOf(log, "tools_offered").map((offer) => offer["left_out"])).toEqual([
      [notPassed("other", null)],
      [notPassed("fake"), notPassed("other", null)],
      [],
    ]);
    expect(stepsOf(log, "tools_listed").map((step) => step["group"])).toEqual(["fake", "other"]);
    await expectRebuilt(log);
    expect(readFileSync(log, "utf8")).not.toContain("SECRET-LABEL");
    for (const server of servers) await expectClosed(server);
  },
  SLOW,
);

test(
  "a key the call no longer passes is named as the run last listed it: a server's, then an array's",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("notes");
    const servers: McpServer[] = [];
    const server = () => {
      servers.push(mcpServer(namedOptions("echo")));
      return servers.at(-1)!;
    };
    const inSet = (members: Parameters<typeof toolGroups>[0]) => ({ mcp: toolGroups(members) });
    expect((await run(flow, {}, { log, tools: inSet({ notes: server() }) })).status).toBe("waiting");
    const left: [tools: Readonly<Record<string, ToolEntry>>, note: string | null][] = [
      [inSet({ notes: server() }), null],
      [inSet({}), "MCP server 'notes'"],
      [inSet({ notes: [staticTool("read")] }), null],
      [inSet({}), "tool group 'notes'"],
    ];
    for (const [index, [tools, named]] of left.entries()) {
      const model = new ScriptedModel([answer()]);
      await say(log, flow, `turn ${index}`, { tools, models: serving(model) });
      const note = named === null ? "" : `\n\nThe tools of ${named} aren't offered: it isn't available now.`;
      expect(model.requests[0]!.messages[0]!.text()).toBe(`Be exact.${note}`);
    }
    expect(stepsOf(log, "tools_offered").map((offer) => (offer["left_out"] as JsonObject[]).map(({ source }) => source))).toEqual([[], ["mcp"], [], ["host"]]);
    await expectRebuilt(log);
    for (const each of servers) await expectClosed(each);
  },
  SLOW,
);

test("run start still refuses a name the call doesn't pass, an agent's or a TOOL node's", async () => {
  const log = join(dir, "run.jsonl");
  for (const [flow, message] of [
    [await agentFlow("fake"), "AGENT node 'worker' grants unknown tool or group 'fake'"],
    [await agentFlow("{fake: [echo]}"), "AGENT node 'worker' grants unknown tool group 'fake'"],
    [await loadFlow(WHOAMI_FLOW), "TOOL node 'call' names {fake: whoami}: unknown tool group 'fake'"],
  ] as const) {
    const error = (await rejected(run(flow, {}, { log, tools: {} }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain(message);
    expect(existsSync(log)).toBe(false);
  }
});

const KIND =
  "resume refused: 'fake' was given per agent start when the run started, as an MCP server the run opens on first use or " +
  "a tool set's member; pass it the same way, or leave it out";

for (const grant of ["fake", "{fake: [echo]}"]) {
  test(
    `a key keeps its kind: a server an agent grants (${grant}), passed at advance as a group, a tool or an open server, is refused before any server is claimed, and nothing is appended`,
    async () => {
      const log = join(dir, "run.jsonl");
      const chat = await chatFlow(grant);
      const [server, marker] = fake();
      expect((await run(chat, {}, { log, tools: { fake: server } })).status).toBe("waiting");
      await send(log, "m", userText("go"), { env: hostEnv(dir) });
      const before = readFileSync(log, "utf8");
      const last = readRunLog(log).at(-1)!.seq;
      const [opened] = fake();
      await opened.open();
      // Another run holds it, so a claim would be refused, with another message.
      const [held] = fake();
      expect(held.claimForRun("another run")).toBeNull();
      try {
        for (const entry of [[staticTool("echo")], [], staticTool("fake"), opened]) {
          const options = { log, tools: { fake: entry, held }, models: serving(new ScriptedModel([])) };
          const error = (await rejected(resume(chat, options))) as Error;
          expect(error).toBeInstanceOf(RangeError);
          expect(error.message).toBe(KIND);
        }
      } finally {
        await opened.close();
      }
      expect(readFileSync(log, "utf8")).toBe(before);
      expect(readRunLog(log).at(-1)!.seq).toBe(last);
      expect(pids(marker)).toEqual([]);
    },
    SLOW,
  );
}

test(
  "a server only a TOOL node calls may be passed at advance as a group or an open server, which the node calls",
  async () => {
    const flow = await toolChat("{fake: echo}");
    const echo = tool({
      name: "echo",
      description: "Echo.",
      parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] },
      execute: ({ text }) => `static ${String(text)}`,
    });
    const [opened] = fake();
    await opened.open();
    try {
      for (const [entry, output] of [[[echo], "static hi"], [opened, "hi"]] as const) {
        const log = join(dir, `${output}.jsonl`);
        expect((await run(flow, {}, { log, tools: { fake: fake()[0] } })).status).toBe("waiting");
        await send(log, "m", userText("go"), { env: hostEnv(dir) });
        const result = await resume(flow, { log, tools: { fake: entry } });
        expect([result.failure, result.output]).toEqual([null, output]);
      }
    } finally {
      await opened.close();
    }
  },
  SLOW,
);

test("a TOOL node's call a host completes keeps its answer when its group is left out since", async () => {
  const log = join(dir, "run.jsonl");
  const flow = await toolChat("{fake: echo}");
  const [server, marker] = fake();
  expect((await run(flow, {}, { log, tools: { fake: server } })).status).toBe("waiting");
  await send(log, "m", userText("go"), { env: hostEnv(dir) });
  const parameters = { type: "object", properties: { text: { type: "string" } } };
  const echo = tool({ name: "echo", description: "Answer later.", parameters, execute: () => pending() });
  expect((await resume(flow, { log, tools: { fake: [echo] } })).status).toBe("waiting");
  await complete(log, pendingCalls(log)[0]!.callId, { output: "the host's answer" }, { env: hostEnv(dir) });
  const result = await resume(flow, { log, tools: {} });
  expect([result.failure, result.output]).toEqual([null, "the host's answer"]);
  expect(pids(marker)).toEqual([]);
});

test(
  "a server passed at advance under a group's name a TOOL node calls answers, whatever static tool has that name",
  async () => {
    const log = join(dir, "run.jsonl");
    // Started with a static group `fake`, so the run recorded no group to resolve per start.
    await crashedRun(log);
    const [server, marker] = fake();
    const resumed = await resume(await loadFlow(WHOAMI_FLOW), { log, tools: { fake: server, toolbox: [staticTool("fake")] } });
    expect([resumed.failure, resumed.output]).toEqual([null, "run-5c2e/call 2"]);
    await expectClosed(server, marker);
  },
  SLOW,
);

/** A flow that takes a message from `m`, then calls the tool `call` with `input`, with `retries:`. */
function toolChat(call: string, input = "text: hi", retries = 3): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_resume_tool
name: mcp_resume_tool
input:
  m: !Inbox(Message)
nodes:
  heard:
    kind: call
    call: take
    input: {from: "\${input.m}"}
  call:
    kind: call
    call: ${call}
    runs_after: [heard]
    input: {${input}}
    retries: ${retries}
output: \${call.output}
`);
}

/** A host tool `name` that takes nothing and answers `static`. */
const staticTool = (name: string) =>
  tool({ name, description: "A host tool.", parameters: { type: "object", properties: {} }, execute: () => "static" });

for (const call of ["{fake: echo}", "fake"]) {
  test(
    `a TOOL node calling ${call} of a server the call no longer passes fails once, saying it isn't available now, and no static tool answers it`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await toolChat(call);
      const [server, marker] = fake();
      expect((await run(flow, {}, { log, tools: { fake: server } })).status).toBe("waiting");
      await send(log, "m", userText("go"), { env: hostEnv(dir) });
      // The static `fake` takes no `text`, so a check of the node's inputs against it would refuse the resume.
      const result = await resume(flow, { log, tools: { toolbox: [staticTool("fake")] } });
      expect([result.status, result.failure!.message, result.failure!.causeType]).toEqual([
        "failed",
        "tool group 'fake' isn't available now",
        "PermanentToolError",
      ]);
      expect(stepsOf(log, "tool_attempt")).toEqual([]);
      expect(startsOf(log, "call")).toBe(1);
      expect(pids(marker)).toEqual([]);
    },
    SLOW,
  );
}

/** How many times the log at `log` starts node `node`. */
function startsOf(log: string, node: string): number {
  return readRunLog(log).filter(({ record }) => record instanceof NodeStartedRecord && record.nodeId === node).length;
}

/**
 * Where a run of `toolChat` is cut before its call ends: as it starts, once its first attempt has
 * failed, or as its second one starts. At `nowhere`, before the call starts, none has run.
 */
const CUTS: Readonly<Record<string, (record: RunRecord) => boolean>> = {
  nowhere: () => false,
  "its start": (record) => record instanceof NodeStartedRecord && record.nodeId === "call",
  "a failed attempt": (record) => stepOf("tool_attempt")(record) && (record as NodeStepRecord).step["event"] === "failed",
  "a retry": (record) => stepOf("tool_attempt")(record) && (record as NodeStepRecord).step["event"] === "started",
};

/**
 * Run `toolChat(call, input)` with the servers `first` gives, cut it at `cut` and resume it with
 * those `then` gives; return the failure.
 */
async function cutCall(
  call: string,
  input: string,
  cut: string,
  first: () => Record<string, McpServer>,
  then: () => Record<string, McpServer>,
  retries = 3,
): Promise<Failure> {
  const log = join(dir, `${cut}.jsonl`);
  const flow = await toolChat(call, input, retries);
  const passed: McpServer[] = [];
  const pass = (servers: Record<string, McpServer>) => (passed.push(...Object.values(servers)), servers);
  expect((await run(flow, {}, { log, tools: pass(first()) })).status).toBe("waiting");
  await send(log, "m", userText("go"), { env: hostEnv(dir) });
  if (cut !== "nowhere") {
    const crash = new Crash("cut in the call");
    const tools = pass(first());
    expect(await rejected(withAppendHook(cutAfter(CUTS[cut]!, crash), () => resume(flow, { log, tools })))).toBe(crash);
  }
  const result = await resume(flow, { log, tools: pass(then()) });
  expect([result.status, startsOf(log, "call")]).toEqual(["failed", cut === "nowhere" ? 1 : 2]);
  for (const server of passed) await expectClosed(server);
  return result.failure!;
}

/** The failure of a call a cut may have left running, which `why` keeps from running again. */
const cutShort = (why: string) =>
  `the call was interrupted and its outcome is unknown; it can't run again: ${why}. Check its effect before retrying`;

// Each row: what changed, the call, what the resume passes, and why the call can't run again (or, where
// none may have run, the whole text).
for (const [what, then, why, text = why] of [
  ["its server removed", () => ({}), "tool group 'fake' isn't passed", "tool group 'fake' isn't available now"],
  [
    "its tool dropped by the server's filter",
    () => ({ fake: mcpServer({ ...stdioOptions("--only", "fail,add"), tools: { deny: ["fail"] }, label: "SECRET-LABEL" }) }),
    "`fake` has no tool `fail`; it has add",
  ],
  [
    "its server replaced by one without the tool",
    () => ({ fake: mcpServer({ ...namedOptions("other"), label: "SECRET-LABEL" }) }),
    "`fake` has no tool `fail`; it has other",
  ],
  [
    "its tool's arguments changed",
    () => ({ fake: mcpServer({ ...namedOptions("fail"), label: "SECRET-LABEL" }) }),
    "tool 'fail' received unsupported argument(s) [\"message\"]; allowed: []",
  ],
] as [string, () => Record<string, McpServer>, string, string?][]) {
  test(
    `a TOOL node's call a crash cut, ${what} since, fails with its outcome unknown, also after a failed attempt; one known to have ended isn't`,
    async () => {
      const texts: Record<string, string> = {};
      for (const cut of Object.keys(CUTS)) {
        texts[cut] = (await cutCall("{fake: fail}", "message: it failed", cut, () => ({ fake: fake()[0] }), then)).message;
      }
      const known = what === "its server removed" ? "PermanentToolError" : "RangeError";
      const failed = "attempt 1: McpToolError: it failed";
      expect(texts).toEqual({
        nowhere: text,
        "its start": cutShort(why),
        "a failed attempt": `tool 'fake_fail' failed after 2 attempts: ${failed}; attempt 2: ${known}: ${text}`,
        "a retry": `tool 'fake_fail' failed after 3 attempts: ${failed}; attempt 2: unfinished; attempt 3: PermanentToolError: ${cutShort(why)}`,
      });
      expect(JSON.stringify(texts)).not.toContain("SECRET-LABEL");
    },
    SLOW,
  );
}

test(
  "a bare call a crash cut, its server then without the tool of its name, fails with its outcome unknown",
  async () => {
    const texts: string[] = [];
    for (const cut of ["nowhere", "its start"]) {
      const first = () => ({ fake: mcpServer({ ...namedOptions("fake"), label: "SECRET-LABEL" }) });
      const then = () => ({ fake: mcpServer({ ...namedOptions("fake"), label: "SECRET-LABEL", tools: { deny: ["fake"] } }) });
      texts.push((await cutCall("fake", "", cut, first, then)).message);
    }
    const why = "MCP server 'fake' doesn't offer the tool 'fake' now";
    expect(texts).toEqual([why, cutShort(why)]);
  },
  SLOW,
);

test(
  "a TOOL node's call a crash cut, its server then failing to start, lists the cut attempt as unfinished, without retries: too",
  async () => {
    const broken = () => ({
      fake: mcpServer({ command: process.execPath, args: ["-e", "console.error('SECRET-STDERR'); process.exit(3)"], label: "SECRET-LABEL" }),
    });
    const start = "MCP server 'fake' didn't start (McpConnectError)";
    const read = async (cut: string) => {
      const failure = await cutCall("{fake: echo}", "text: hi", cut, () => ({ fake: fake()[0] }), broken, 0);
      expect(failure.message).not.toContain("SECRET-LABEL");
      // The host reads what the server wrote; the caller of a flow tool reads `modelText`.
      expect(failure.message).toContain("SECRET-STDERR");
      return failure.modelText;
    };
    expect(await read("nowhere")).toBe(start);
    expect(await read("its start")).toBe(`tool 'fake_echo' failed after 2 attempts: attempt 1: unfinished; attempt 2: McpConnectError: ${start}`);
  },
  SLOW,
);

test(
  "a bare grant of a name the run recorded per start isn't answered by a static group's tool once its server is removed",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("github");
    const github = () => mcpServer({ ...namedOptions("search"), label: "github" });
    const toolbox = [staticTool("github")];
    const servers = [github(), github()];
    expect((await run(flow, {}, { log, tools: { github: servers[0]!, toolbox } })).status).toBe("waiting");
    const first = new ScriptedModel([answer()]);
    await say(log, flow, "one", { tools: { github: servers[1]!, toolbox }, models: serving(first) });
    const second = new ScriptedModel([calling(["github", {}], ["toolbox_github", {}]), answer()]);
    await say(log, flow, "two", { tools: { toolbox }, models: serving(second) });
    expect([toolsOf(first), toolsOf(second)]).toEqual([[["github_search"]], [[], []]]);
    expect(stepsOf(log, "tool_result").map((step) => step["output"])).toEqual(["Unavailable tool: github", "Unavailable tool: toolbox_github"]);
    expect(stepsOf(log, "tools_offered").at(-1)!["left_out"]).toEqual([notPassed("github")]);
    await expectRebuilt(log);
    for (const server of servers) await expectClosed(server);
  },
  SLOW,
);

test("a server passed at advance under a name one of the run's own tools answered at the start doesn't take it", async () => {
  const marker = join(dir, "marker-search");
  markers.push(marker);
  const server = () => mcpServer({ ...stdioOptions("--marker", marker), label: "whoami" });
  const toolbox = [staticTool("whoami")];
  const log = join(dir, "agent.jsonl");
  const chat = await chatFlow("whoami");
  expect((await run(chat, {}, { log, tools: { toolbox } })).status).toBe("waiting");
  const model = new ScriptedModel([calling(["whoami", {}]), answer()]);
  await say(log, chat, "go", { tools: { whoami: server(), toolbox }, models: serving(model) });
  expect([toolsOf(model), stepsOf(log, "tool_result").map((step) => step["output"])]).toEqual([[["whoami"], ["whoami"]], ["static"]]);

  const toolLog = join(dir, "tool.jsonl");
  const flow = await loadFlow(WHOAMI_FLOW.replace("{fake: whoami}", "whoami\n    input: {text: hi}"));
  const parameters = { type: "object", properties: { text: { type: "string" } } };
  const taking = [tool({ name: "whoami", description: "A host tool.", parameters, execute: () => "static" })];
  const crash = new Crash("cut as the call starts");
  const started = cutAfter((record) => record instanceof NodeStartedRecord && record.nodeId === "call", crash);
  expect(await rejected(withAppendHook(started, () => run(flow, {}, { log: toolLog, tools: { toolbox: taking } })))).toBe(crash);
  // The node's inputs are checked against the static tool, before anything moves.
  const error = (await rejected(resume(flow, { log: toolLog, tools: { whoami: server(), toolbox } }))) as Error;
  expect(error.message).toContain("input 'text': tool 'whoami' takes no such input");
  expect((await resume(flow, { log: toolLog, tools: { whoami: server(), toolbox: taking } })).output).toBe("static");
  expect(pids(marker)).toEqual([]);
});

test(
  "a server that moves between the top level and the tool sets keeps its name and its listing for the agents that start after",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("gh");
    const files = Array.from({ length: 5 }, (_, index) => join(dir, `gh-${index}`));
    markers.push(...files);
    const gh = files.map((file) => mcpServer({ ...stdioOptions("--marker", file), label: "gh" }));
    expect((await run(flow, {}, { log, tools: { gh: gh[0]! } })).status).toBe("waiting");
    const models = [0, 1, 2, 3].map(() => new ScriptedModel([answer()]));
    const passes: Record<string, ToolEntry>[] = [
      { gh: gh[1]! },
      { a: toolGroups({ gh: gh[2]! }) },
      // The second set's member becomes the key's holder, then loses it to the top level again.
      { a: toolGroups({}), b: toolGroups({ gh: gh[3]! }) },
      { b: toolGroups({ gh: gh[3]! }), gh: gh[4]! },
    ];
    for (const [index, tools] of passes.entries()) {
      await say(log, flow, `turn ${index}`, { tools, models: serving(models[index]!) });
    }
    const offers = stepsOf(log, "tools_offered").map((offer) => [(offer["groups"] as JsonObject[]).map(({ place }) => place), offer["left_out"]]);
    expect(offers).toEqual([[[null], []], [["a"], []], [["b"], []], [[null], []]]);
    for (const model of models) expect(toolsOf(model)[0]).toContain("gh_echo");
    expect(stepsOf(log, "tools_listed")).toHaveLength(1);
    expect(files.map((file) => pids(file).length)).toEqual([0, 1, 0, 0, 0]);
    await expectRebuilt(log);
    for (const server of gh) await expectClosed(server);
  },
  SLOW,
);

test("a set's member only an agent or only a TOOL node names is recorded as a top-level one, so an advance without it goes on", async () => {
  const perStart = (log: string) => (readRunLog(log)[0]!.record as RunStartedRecord).perStart;
  const named = { sets: [], groups: ["fake"] };
  const [first, second] = [fake(), fake()];
  const log = join(dir, "agent.jsonl");
  const chat = await chatFlow("{fake: [whoami]}");
  expect((await run(chat, {}, { log, tools: { mcp: toolGroups({ fake: first[0] }) } })).status).toBe("waiting");
  expect(perStart(log)).toEqual(named);
  const model = new ScriptedModel([answer()]);
  await say(log, chat, "go", { tools: {}, models: serving(model) });
  expect(toolsOf(model)).toEqual([[]]);

  const toolLog = join(dir, "tool.jsonl");
  const flow = await toolChat("{fake: whoami}", "", 0);
  expect((await run(flow, {}, { log: toolLog, tools: { mcp: toolGroups({ fake: second[0] }) } })).status).toBe("waiting");
  expect(perStart(toolLog)).toEqual(named);
  await send(toolLog, "m", userText("go"), { env: hostEnv(dir) });
  const result = await resume(flow, { log: toolLog, tools: {} });
  expect([result.status, result.failure!.message]).toEqual(["failed", "tool group 'fake' isn't available now"]);
  expect([first, second].flatMap(([, marker]) => pids(marker))).toEqual([]);
});

test(
  "a bare grant of a recorded name isn't answered by a static group's tool after its server moves into a set",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("github");
    const github = () => mcpServer({ ...namedOptions("search"), label: "github" });
    const toolbox = [staticTool("github")];
    const servers = [github(), github()];
    expect((await run(flow, {}, { log, tools: { github: servers[0]!, toolbox } })).status).toBe("waiting");
    const model = new ScriptedModel([calling(["github", {}], ["toolbox_github", {}], ["github_search", {}]), answer()]);
    await say(log, flow, "one", { tools: { toolbox, mcp: toolGroups({ github: servers[1]! }) }, models: serving(model) });
    expect(toolsOf(model)).toEqual([["github_search"], ["github_search"]]);
    expect(stepsOf(log, "tool_result").map((step) => step["output"])).toEqual([
      "Unavailable tool: github",
      "Unavailable tool: toolbox_github",
      "search ran",
    ]);
    const [offer] = stepsOf(log, "tools_offered");
    expect((offer!["groups"] as JsonObject[]).map(({ group, place }) => [group, place])).toEqual([["github", "mcp"]]);
    await expectRebuilt(log);
    for (const server of servers) await expectClosed(server);
  },
  SLOW,
);

test("a member passed at advance under a name a static group's tool answered at the start doesn't take it", async () => {
  const [server, marker] = fake();
  const toolbox = [staticTool("whoami")];
  const log = join(dir, "agent.jsonl");
  const chat = await chatFlow("whoami");
  expect((await run(chat, {}, { log, tools: { toolbox } })).status).toBe("waiting");
  const model = new ScriptedModel([calling(["whoami", {}]), answer()]);
  await say(log, chat, "go", { tools: { toolbox, mcp: toolGroups({ whoami: server }) }, models: serving(model) });
  expect([toolsOf(model), stepsOf(log, "tool_result").map((step) => step["output"])]).toEqual([[["whoami"], ["whoami"]], ["static"]]);
  expect([stepsOf(log, "tools_offered"), pids(marker)]).toEqual([[], []]);
});

test("an advance whose tools make one name a static group's tool and a set's member is refused, as a run start is, and nothing is appended", async () => {
  const log = join(dir, "run.jsonl");
  // At the start both forms name one group of the host's.
  const chat = await chatFlow("gh, {gh: [search]}");
  expect((await run(chat, {}, { log, tools: { gh: [staticTool("search")] } })).status).toBe("waiting");
  await send(log, "m", userText("go"), { env: hostEnv(dir) });
  const before = readFileSync(log, "utf8");
  const [server, marker] = fake();
  const error = (await rejected(resume(chat, { log, tools: { toolbox: [staticTool("gh")], mcp: toolGroups({ gh: server }) } }))) as Error;
  expect([error instanceof RangeError, error.message]).toEqual([
    true,
    "AGENT node 'chat/reply' grants `gh` as `toolbox`'s tool and `{gh: [search]}` as a tool group; grant `{toolbox: [gh]}`",
  ]);
  expect([readFileSync(log, "utf8") === before, pids(marker)]).toEqual([true, []]);
});

test(
  "a set passed under the key of a server the run started with is refused when an agent grants it, and counts as left out when only a TOOL node calls it",
  async () => {
    const [server, unused, first] = [fake()[0], fake()[0], fake()[0]];
    const log = join(dir, "agent.jsonl");
    const chat = await chatFlow("fake");
    expect((await run(chat, {}, { log, tools: { fake: first } })).status).toBe("waiting");
    await send(log, "m", userText("go"), { env: hostEnv(dir) });
    const before = readFileSync(log, "utf8");
    const tools = () => ({ fake: toolGroups({ fake: server }) });
    expect(((await rejected(resume(chat, { log, tools: tools() }))) as Error).message).toBe(KIND);
    expect(readFileSync(log, "utf8")).toBe(before);

    const toolLog = join(dir, "tool.jsonl");
    const flow = await toolChat("{fake: whoami}", "", 0);
    expect((await run(flow, {}, { log: toolLog, tools: { fake: unused } })).status).toBe("waiting");
    await send(toolLog, "m", userText("go"), { env: hostEnv(dir) });
    const result = await resume(flow, { log: toolLog, tools: tools() });
    expect([result.status, result.failure!.message]).toEqual(["failed", "tool group 'fake' isn't available now"]);
    for (const each of [server, unused, first]) await expectClosed(each);
  },
  SLOW,
);

test(
  "a TOOL node calls its server wherever the resume passes it: in a tool set, or opened by the host there",
  async () => {
    const flow = await toolChat("{fake: echo}", "text: hi", 0);
    for (const opened of [false, true]) {
      const log = join(dir, `${opened}.jsonl`);
      const [first, server] = [fake()[0], fake()[0]];
      expect((await run(flow, {}, { log, tools: { fake: first } })).status).toBe("waiting");
      await send(log, "m", userText("go"), { env: hostEnv(dir) });
      if (opened) await server.open();
      try {
        const result = await resume(flow, { log, tools: { mcp: toolGroups({ fake: server }) } });
        expect([result.failure, result.output, server.isOpen]).toEqual([null, "hi", opened]);
      } finally {
        await server.close();
      }
      await expectClosed(first);
    }
  },
  SLOW,
);

test(
  "a set the run grants, left out at advance or passed as anything else, is refused before any server is claimed, and nothing is appended; an empty one is not",
  async () => {
    const log = join(dir, "run.jsonl");
    const chat = await chatFlow("mcp");
    const [member, marker] = fake();
    expect((await run(chat, {}, { log, tools: { mcp: toolGroups({ fake: member }) } })).status).toBe("waiting");
    expect((readRunLog(log)[0]!.record as RunStartedRecord).perStart).toEqual({ sets: ["mcp"], groups: [] });
    await send(log, "m", userText("go"), { env: hostEnv(dir) });
    const before = readFileSync(log, "utf8");
    // Another run holds it, so a claim would be refused, with another message.
    const [held] = fake();
    expect(held.claimForRun("another run")).toBeNull();
    const [opened] = fake();
    await opened.open();
    try {
      for (const entry of [undefined, [], [staticTool("echo")], staticTool("mcp"), held, opened]) {
        const tools = { ...(entry === undefined ? {} : { mcp: entry }), held: toolGroups({ held }) };
        const error = (await rejected(resume(chat, { log, tools }))) as Error;
        expect([error instanceof RangeError, error.message]).toEqual([
          true,
          "resume refused: the run grants `mcp`, a set of tool groups; pass `mcp: toolGroups({...})` (it may be empty)",
        ]);
      }
    } finally {
      await opened.close();
    }
    expect(((await rejected(resume(chat, { log }))) as Error).message).toStartWith("resume refused: the run grants `mcp`");
    expect(readFileSync(log, "utf8")).toBe(before);
    const model = new ScriptedModel([answer()]);
    expect((await resume(chat, { log, tools: { mcp: toolGroups({}) }, models: serving(model) })).failure).toBeNull();
    expect(toolsOf(model)).toEqual([[]]);
    expect(pids(marker)).toEqual([]);
  },
  SLOW,
);

test("a name the run's own tools answered at its start, passed at advance as a set, is refused, and nothing is appended", async () => {
  const chat = await chatFlow("mcp");
  const [open] = fake();
  await open.open();
  const entries = { tool: staticTool("mcp"), group: [staticTool("echo")], empty: [], open };
  try {
    for (const [what, entry] of Object.entries(entries)) {
      const log = join(dir, `${what}.jsonl`);
      expect((await run(chat, {}, { log, tools: { mcp: entry } })).status).toBe("waiting");
      await send(log, "m", userText("go"), { env: hostEnv(dir) });
      const before = readFileSync(log, "utf8");
      const [member, marker] = fake();
      const error = (await rejected(resume(chat, { log, tools: { mcp: toolGroups({ fake: member }) } }))) as Error;
      expect([error instanceof RangeError, error.message.startsWith("resume refused: tool")]).toEqual([true, true]);
      expect([readFileSync(log, "utf8") === before, pids(marker)]).toEqual([true, []]);
    }
  } finally {
    await open.close();
  }
}, SLOW);

/** An unopened `named_server.ts` serving `tools`, labelled unlike any key. */
const server = (...tools: string[]) => mcpServer({ ...namedOptions(...tools), label: "SECRET-LABEL" });

/** Each offer the log at `log` holds: the groups offered and left out, as `<place>/<group>`. */
const offersOf = (log: string) =>
  stepsOf(log, "tools_offered").map((offer) =>
    [offer["groups"], offer["left_out"]].map((groups) => (groups as JsonObject[]).map(({ place, group }) => `${String(place)}/${String(group)}`)),
  );

test(
  "a start is offered the members its own call passes: one dropped since is gone without a note, its tool unknown",
  async () => {
    const log = join(dir, "run.jsonl");
    const chat = await chatFlow("mcp");
    expect((await run(chat, {}, { log, tools: { mcp: toolGroups({ one: server("echo") }) } })).status).toBe("waiting");
    const models = [[answer()], [calling(["one_echo", {}]), answer()]].map((replies) => new ScriptedModel(replies));
    await say(log, chat, "one", { tools: { mcp: toolGroups({ one: server("echo") }) }, models: serving(models[0]!) });
    await say(log, chat, "two", { tools: { mcp: toolGroups({ two: server("echo") }) }, models: serving(models[1]!) });
    expect(models.map(toolsOf)).toEqual([[["one_echo"]], [["two_echo"], ["two_echo"]]]);
    expect(models[1]!.requests[0]!.messages[0]!.text()).toBe("Be exact.");
    expect(stepsOf(log, "tool_result").map((step) => step["output"])).toEqual(["Unavailable tool: one_echo"]);
    expect(offersOf(log)).toEqual([[["mcp/one"], []], [["mcp/two"], []]]);
    await expectRebuilt(log);
  },
  SLOW,
);

test("advance names the set it isn't passed, of two the run grants", async () => {
  const log = join(dir, "run.jsonl");
  const chat = await chatFlow("zed, mcp");
  expect((await run(chat, {}, { log, tools: { mcp: toolGroups({}), zed: toolGroups({}) } })).status).toBe("waiting");
  expect((readRunLog(log)[0]!.record as RunStartedRecord).perStart).toEqual({ sets: ["mcp", "zed"], groups: [] });
  await send(log, "m", userText("go"), { env: hostEnv(dir) });
  for (const [passed, missing] of [["mcp", "zed"], ["zed", "mcp"]] as const) {
    const error = (await rejected(resume(chat, { log, tools: { [passed]: toolGroups({}) } }))) as Error;
    expect(error.message).toStartWith(`resume refused: the run grants \`${missing}\`, a set of tool groups;`);
  }
});

test(
  "a server added at advance takes the names under its key from a shorter key at the next start, though it doesn't start, and from no invocation in progress",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(`
id: mcp_resume_nested
name: mcp_resume_nested
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [ask_user, mcp]}
  after: {kind: agent, prompt: go, runs_after: [worker], tools: [mcp]}
output: \${worker.output}
`);
    const ask_user = () => pending();
    const git = () => ({ git: server("hub_search"), ok: server("echo") });
    const first = new ScriptedModel([calling(["ask_user", { question: "Go on?" }])]);
    expect((await run(flow, {}, { log, tools: { ask_user, mcp: toolGroups(git()) }, models: serving(first) })).status).toBe("waiting");
    await complete(log, pendingCalls(log)[0]!.callId, { output: "yes" }, { env: hostEnv(dir) });

    const model = new ScriptedModel([calling(["git_hub_search", {}]), answer(), calling(["git_hub_search", {}]), answer("later")]);
    const dead = mcpServer({ command: join(dir, "no-such-command"), label: "SECRET-LABEL" });
    const result = await resume(flow, { log, tools: { ask_user, mcp: toolGroups({ ...git(), git_hub: dead }) }, models: serving(model) });
    expect([result.failure, result.status]).toEqual([null, "succeeded"]);
    const offer = ["ask_user", "git_hub_search", "ok_echo"];
    expect([toolsOf(first), toolsOf(model)]).toEqual([[offer], [offer, offer, ["ok_echo"], ["ok_echo"]]]);
    expect(stepsOf(log, "tool_result").slice(1).map((step) => step["output"])).toEqual(["hub_search ran", "Unavailable tool: git_hub_search"]);
    expect(offersOf(log)).toEqual([[["mcp/git", "mcp/ok"], []], [["mcp/ok"], ["mcp/git", "mcp/git_hub"]]]);
    await expectRebuilt(log);
  },
  SLOW,
);

test(
  "a server an agent names that the advance doesn't pass still has the names under its key, which a set's shorter key doesn't take",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(`
id: mcp_resume_longer
name: mcp_resume_longer
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [ask_user]}
  after: {kind: agent, prompt: go, runs_after: [worker], tools: [git_hub, mcp]}
output: \${worker.output}
`);
    const ask_user = () => pending();
    const set = () => toolGroups({ git: server("hub_search"), ok: server("echo") });
    const first = new ScriptedModel([calling(["ask_user", { question: "Go on?" }])]);
    expect((await run(flow, {}, { log, tools: { ask_user, git_hub: server("search"), mcp: set() }, models: serving(first) })).status).toBe("waiting");
    await complete(log, pendingCalls(log)[0]!.callId, { output: "yes" }, { env: hostEnv(dir) });

    const model = new ScriptedModel([answer(), answer("later")]);
    const result = await resume(flow, { log, tools: { ask_user, mcp: set() }, models: serving(model) });
    expect([result.failure, result.status]).toEqual([null, "succeeded"]);
    expect([toolsOf(model), offersOf(log)]).toEqual([[["ask_user"], ["ok_echo"]], [[["mcp/ok"], ["null/git_hub", "mcp/git"]]]]);
  },
  SLOW,
);

test(
  "a member added at advance is no part of the invocation in progress, and is offered to the next start; a member moved to another set, or now an array, is unavailable to it, the host unasked",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(`
id: mcp_resume_sets
name: mcp_resume_sets
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [ask_user, mcp, other]}
  after: {kind: agent, prompt: go, runs_after: [worker], tools: [mcp, other]}
output: \${worker.output}
`);
    const ask_user = () => pending();
    const first = new ScriptedModel([calling(["ask_user", { question: "Go on?" }])]);
    const mcp = toolGroups({ kept: server("echo"), moved: server("echo"), turned: server("echo") });
    expect((await run(flow, {}, { log, tools: { ask_user, mcp, other: toolGroups({}) }, models: serving(first) })).status).toBe("waiting");
    await complete(log, pendingCalls(log)[0]!.callId, { output: "yes" }, { env: hostEnv(dir) });

    const turned = [staticTool("echo")];
    const now = { mcp: toolGroups({ added: server("echo"), kept: server("echo"), turned }), other: toolGroups({ moved: server("echo") }) };
    const asked: string[] = [];
    const model = new ScriptedModel([
      calling(["moved_echo", {}], ["turned_echo", {}], ["added_echo", {}], ["kept_echo", {}]), answer(),
      calling(["added_echo", {}], ["moved_echo", {}], ["turned_echo", {}]), answer("later"),
    ]);
    const options = { log, tools: { ask_user, ...now }, models: serving(model) };
    const result = await resume(flow, gated(options, (call) => void asked.push(`${call.node} ${call.tool}`)));
    expect([result.failure, result.status]).toEqual([null, "succeeded"]);
    const offer = ["ask_user", "kept_echo", "moved_echo", "turned_echo"];
    const later = ["added_echo", "kept_echo", "turned_echo", "moved_echo"];
    expect([toolsOf(first), toolsOf(model)]).toEqual([[offer], [offer, offer, later, later]]);
    expect(asked).toEqual(["worker kept_echo", "after added_echo", "after moved_echo", "after turned_echo"]);
    expect(stepsOf(log, "tool_result").slice(1).map((step) => step["output"])).toEqual([
      "MCP server 'moved' isn't available now",
      "MCP server 'turned' isn't available now",
      "Unavailable tool: added_echo",
      "echo ran", "echo ran", "echo ran", "static",
    ]);
    expect(offersOf(log)).toEqual([
      [["mcp/kept", "mcp/moved", "mcp/turned"], []],
      [["mcp/added", "mcp/kept", "mcp/turned", "other/moved"], []],
    ]);
    expect(stepsOf(log, "tools_listed").map((step) => `${String(step["source"])} ${String(step["group"])}`).slice(-1)).toEqual(["host turned"]);
    await expectRebuilt(log);
    expect(readFileSync(log, "utf8")).not.toContain("SECRET-LABEL");
  },
  SLOW,
);

test(
  "a bare name means after a resume what it did at the run's start, whatever its set's members are keyed: a static group's tool, or the member",
  async () => {
    const chat = await chatFlow("search, mcp");
    const call = () => new ScriptedModel([calling(["search", {}], ["search_query", {}]), answer()]);
    const toolbox = [staticTool("search")];
    const searching = () => ({ toolbox, mcp: toolGroups({ search: server("query"), ok: server("echo") }) });

    // A static tool's at the start: the member that comes later is left out, with a note.
    const log = join(dir, "static.jsonl");
    expect((await run(chat, {}, { log, tools: { toolbox, mcp: toolGroups({}) } })).status).toBe("waiting");
    expect((readRunLog(log)[0]!.record as RunStartedRecord).perStart).toEqual({ sets: ["mcp"], groups: [] });
    const model = call();
    await say(log, chat, "one", { tools: searching(), models: serving(model) });
    expect(toolsOf(model)[0]).toEqual(["search", "ok_echo"]);
    expect(stepsOf(log, "tool_result").map((step) => step["output"])).toEqual(["static", "Unavailable tool: search_query"]);
    expect(offersOf(log)).toEqual([[["mcp/ok"], ["mcp/search"]]]);
    expect(model.requests[0]!.messages[0]!.text()).toBe(
      "Be exact.\n\nThe tools of MCP server 'search' aren't offered: their names can't be used here.",
    );
    await expectRebuilt(log);

    // The member's at the start, which the run recorded: no static tool of the name answers it later.
    const other = join(dir, "member.jsonl");
    const started = { toolbox: [staticTool("find")], mcp: toolGroups({ search: server("query") }) };
    expect((await run(chat, {}, { log: other, tools: started })).status).toBe("waiting");
    expect((readRunLog(other)[0]!.record as RunStartedRecord).perStart).toEqual({ sets: ["mcp"], groups: ["search"] });
    const models = [call(), call()];
    await say(other, chat, "one", { tools: searching(), models: serving(models[0]!) });
    await say(other, chat, "two", { tools: { toolbox, mcp: toolGroups({}) }, models: serving(models[1]!) });
    expect(models.map((each) => toolsOf(each)[0])).toEqual([["search_query", "ok_echo"], []]);
    expect(stepsOf(other, "tool_result").map((step) => step["output"])).toEqual([
      "Unavailable tool: search", "query ran",
      "Unavailable tool: search", "Unavailable tool: search_query",
    ]);
    expect(offersOf(other)).toEqual([[["mcp/search", "mcp/ok"], []], [[], ["null/search"]]]);
    await expectRebuilt(other);
  },
  SLOW,
);

test("a request rebuilt from an offer that names a key twice, offered from one set and left out of another, lists its tools", async () => {
  const log = join(dir, "run.jsonl");
  const tools = { one: toolGroups({ fake: server("echo") }), two: toolGroups({ fake: server("other") }) };
  expect((await run(await agentFlow("fake, two"), {}, { log, tools, models: serving(new ScriptedModel([answer()])) })).failure).toBeNull();
  expect(offersOf(log)).toEqual([[["one/fake"], ["two/fake"]]]);
  await expectRebuilt(log);
  // Also from a log that left it out for another reason than its names: the offered one keeps its grant.
  const text = readFileSync(log, "utf8");
  const left = (error: string, reason: string) => `{"error":${error},"group":"fake","place":"two","reason":"${reason}"`;
  const edited = text.replace(left("null", "name_clash"), left('"it stopped"', "didnt_start"));
  expect(edited === text).toBe(false);
  writeFileSync(log, edited);
  const view = await agentCall(log, agentCalls(log)[0]!, { env: hostEnv(dir) });
  expect(view.request!.tools.map((spec) => spec.name)).toEqual(["fake_echo"]);
}, SLOW);

/** What a later call passes as its tools when `one`'s `echo` and `add` are gone, and what a call of `one_echo` then reads. */
const GONE = [
  ["a server the call doesn't pass", () => ({}), "MCP server 'one' isn't available now"],
  [
    "a tool its server's filter drops",
    (marker: string) => ({
      one: mcpServer({ ...stdioOptions("--marker", marker), label: "SECRET-LABEL", concurrencySafe: true, tools: { deny: ["echo", "add"] } }),
    }),
    "MCP server 'one' doesn't offer the tool 'echo' now",
  ],
  [
    "a server the call passes in a tool set since",
    (marker: string) => ({
      mcp: toolGroups({ one: mcpServer({ ...stdioOptions("--marker", marker), label: "SECRET-LABEL", concurrencySafe: true }) }),
    }),
    "MCP server 'one' isn't available now",
  ],
] as const;

/** A fresh marker file, and the tools `pass` gives a call with it. */
function gone(pass: (marker: string) => Record<string, McpServer | ToolGroups>): { tools: Record<string, McpServer | ToolGroups>; marker: string } {
  const marker = join(dir, `marker-${markers.length + 1}`);
  markers.push(marker);
  return { tools: pass(marker), marker };
}

/** Check that the servers a call was passed as `gone` gave never started, and that no record names one by its label. */
async function expectNeverStarted(log: string, { tools, marker }: ReturnType<typeof gone>): Promise<void> {
  expect(pids(marker)).toEqual([]);
  for (const entry of Object.values(tools)) {
    for (const server of isToolGroups(entry) ? (Object.values(entry.members) as McpServer[]) : [entry]) await expectClosed(server);
  }
  expect(readFileSync(log, "utf8")).not.toContain("SECRET-LABEL");
}

for (const [what, pass, text] of GONE) {
  test(
    `an invocation in progress keeps its offer, and a call of ${what} is refused before its arguments are read or the host is asked`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await agentFlow("ask_user, one");
      const [one] = fake();
      const ask_user = () => pending();
      const first = new ScriptedModel([calling(["ask_user", { question: "Go on?" }])]);
      expect((await run(flow, {}, { log, tools: { ask_user, one }, models: serving(first) })).status).toBe("waiting");
      await complete(log, pendingCalls(log)[0]!.callId, { output: "yes" }, { env: hostEnv(dir) });

      const now = gone(pass);
      const asked: string[] = [];
      const model = new ScriptedModel([calling(["one_echo", { text: "hi" }], ["one_echo", { wrong: 1 }]), answer()]);
      const options = { log, tools: { ask_user, ...now.tools }, models: serving(model) };
      const result = await resume(
        flow,
        gated(options, (call) => {
          asked.push(call.tool);
          return undefined;
        }),
      );
      expect([result.failure, result.status]).toEqual([null, "succeeded"]);
      expect(asked).toEqual([]);
      const offered = first.requests[0]!.tools;
      expect(offered.map((spec) => spec.name)).toContain("one_echo");
      expect(model.requests.map((request) => request.tools)).toEqual([offered, offered]);
      expect(stepsOf(log, "tool_result").slice(1).map((step) => [step["output"], step["is_error"]])).toEqual([
        [text, true],
        [text, true],
      ]);
      await expectRebuilt(log);
      await expectNeverStarted(log, now);
      await expectClosed(one);
    },
    SLOW,
  );

  test(
    `a call cut after it started, then found to be of ${what}, ends crashed: no text says it isn't available`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await agentFlow("one");
      const crash = new Crash("cut in the call");
      const [one] = fake();
      const reply = calling(["one_echo", { text: "hi" }]);
      const options = gated({ log, tools: { one }, models: serving(new ScriptedModel([reply])) }, () => undefined);
      expect(await rejected(withAppendHook(cutAfter(stepOf("calls_started"), crash), () => run(flow, {}, options)))).toBe(crash);

      const now = gone(pass);
      const model = new ScriptedModel([answer()]);
      const result = await resume(flow, gated({ log, tools: now.tools, models: serving(model) }, () => undefined));
      expect([result.failure, result.status]).toEqual([null, "succeeded"]);
      expect(firstResults(model)).toEqual([[TOOL_OUTCOME_UNKNOWN, true]]);
      expect(stepsOf(log, "tool_result").map((step) => step["closed"])).toEqual(["crashed"]);
      expect(readFileSync(log, "utf8")).not.toContain(" now\"");
      await expectRebuilt(log);
      await expectNeverStarted(log, now);
      await expectClosed(one);
    },
    SLOW,
  );

  test(
    `a held call released when it is of ${what} ends with the same text, and nothing starts`,
    async () => {
      const log = join(dir, "run.jsonl");
      await releasedCall(log);
      const now = gone(pass);
      const model = new ScriptedModel([answer()]);
      const result = await resume(await agentFlow("one"), gated({ log, tools: now.tools, models: serving(model) }, () => undefined));
      expect([result.failure, result.status]).toEqual([null, "succeeded"]);
      expect(firstResults(model)).toEqual([[text, true]]);
      await expectRebuilt(log);
      await expectNeverStarted(log, now);
    },
    SLOW,
  );

  test(
    `with an interrupt pending, calls of ${what} that a cut may have left running together end crashed, and only those after them read as not run`,
    async () => {
      const log = join(dir, "run.jsonl");
      const flow = await agentFlow("one, note", true);
      const crash = new Crash("cut in the calls");
      const [, marker] = fake();
      const one = mcpServer({ ...stdioOptions("--marker", marker), concurrencySafe: true });
      const note = staticTool("note");
      const reply = calling(["one_echo", { text: "hi" }], ["one_add", { a: 1, b: 2 }], ["note", {}]);
      const atResult = (_log: unknown, record: RunRecord) => {
        if (stepOf("tool_result")(record)) throw crash;
      };
      const options = { log, tools: { one, note }, models: serving(new ScriptedModel([reply])) };
      expect(await rejected(withAppendHook(atResult, () => run(flow, {}, options)))).toBe(crash);
      await interrupt(log, "m", { env: hostEnv(dir) });

      const now = gone(pass);
      const result = await resume(flow, { log, tools: { note, ...now.tools }, models: serving(new ScriptedModel([])) });
      expect([result.failure, result.status, result.output]).toEqual([null, "succeeded", null]);
      expect(stepsOf(log, "tool_result").map((step) => [step["call_id"], step["output"]])).toEqual([
        ["c0", TOOL_OUTCOME_UNKNOWN],
        ["c1", TOOL_OUTCOME_UNKNOWN],
        ["c2", SKIPPED_TOOL_RESULT],
      ]);
      await expectNeverStarted(log, now);
      await expectClosed(one);
    },
    SLOW,
  );
}

for (const [what, pass, text] of GONE) {
  test(
    `a call of ${what}, checked again after a cut, leaves no background call counted open that isn't`,
    async () => {
      const env = hostEnv(dir, { YIAN_BACKGROUND_MAX_OPEN: "1" });
      const flow = await loadFlow(`
id: mcp_resume_background
name: mcp_resume_background
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(Message)
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [job, one]
    steer_inbox: \${input.m}
    background_tools: true
    output: !str
output: \${worker.output}
`);
      const texts: Record<string, unknown[]> = {};
      for (const resumable of [true, false]) {
        const log = join(dir, `${resumable}.jsonl`);
        const crash = new Crash("cut as the first job ends");
        let cut = false;
        // The server's call runs alone between the jobs, so the cut at the first one leaves both others unstarted.
        const job = (cuts: boolean) =>
          tool({
            name: "job",
            description: "Do job `n`.",
            parameters: { type: "object", properties: { n: { type: "integer" } } },
            resumable,
            isConcurrencySafe: () => true,
            background: {},
            execute: ({ n }) => {
              cut = cuts;
              return `job ${String(n)} done`;
            },
          });
        const hook = () => {
          if (cut) throw crash;
        };
        const [one] = fake();
        const reply = calling(["job", { n: 1 }], ["one_echo", { text: "hi" }], ["job", { n: 2 }]);
        const first = { env, log, tools: { job: job(true), one }, models: serving(new ScriptedModel([reply])) };
        expect(await rejected(withAppendHook(hook, () => runFlow(flow, {}, first)))).toBe(crash);

        const now = gone(pass);
        const model = new ScriptedModel([answer()]);
        const result = await advance({ env, log, tools: { job: job(false), ...now.tools }, models: serving(model) });
        expect([result.failure, result.status]).toEqual([null, "succeeded"]);
        texts[String(resumable)] = firstResults(model).map(([text]) => text);
        await expectNeverStarted(log, now);
        await expectClosed(one);
      }
      expect(texts).toEqual({
        true: ["job 1 done", text, "job 2 done"],
        false: [TOOL_OUTCOME_UNKNOWN, text, "job 2 done"],
      });
    },
    SLOW,
  );
}

/** Cut `worker`, granted `one`, right after the record `cut` picks, before it answers its reply's one call. */
async function cutWorker(log: string, cut: (record: RunRecord) => boolean): Promise<void> {
  const crash = new Crash("cut in the invocation");
  const [one] = fake();
  const models = serving(new ScriptedModel([calling(["one_echo", { text: "hi" }])]));
  const flow = await agentFlow("one");
  expect(await rejected(withAppendHook(cutAfter(cut, crash), () => run(flow, {}, { log, tools: { one }, models })))).toBe(crash);
  await expectClosed(one);
}

for (const [what, stop, results] of [
  ["after the offer", (log: string) => cutWorker(log, stepOf("tools_offered")), [[], []]],
  [
    "before its reply's call starts",
    (log: string) => cutWorker(log, stepOf("model_call")),
    [[["hi", false]], [["MCP server 'one' isn't available now", true]]],
  ],
  [
    "once its reply's call has started",
    (log: string) => cutWorker(log, stepOf("calls_started")),
    [[[TOOL_OUTCOME_UNKNOWN, true]], [[TOOL_OUTCOME_UNKNOWN, true]]],
  ],
  ["at a held call", releasedCall, [[["hi", false]], [["MCP server 'one' isn't available now", true]]]],
] as const) {
  test(
    `an invocation cut ${what}, then its server removed, sends the requests it sends with the server, its call's result apart`,
    async () => {
      const kept = join(dir, "kept.jsonl");
      const removed = join(dir, "removed.jsonl");
      await stop(kept);
      writeFileSync(removed, readFileSync(kept));
      const [one] = fake();
      const flow = await agentFlow("one");
      const models = [new ScriptedModel([answer()]), new ScriptedModel([answer()])];
      for (const [index, [log, tools]] of ([[kept, { one }], [removed, {}]] as const).entries()) {
        const result = await resume(flow, gated({ log, tools, models: serving(models[index]!) }, () => undefined));
        expect([result.failure, result.status]).toEqual([null, "succeeded"]);
        await expectRebuilt(log);
      }
      expect(models.map(firstResults)).toEqual(results.map((each) => each.map(([text, isError]) => [text, isError])));
      const requests = models.map((model) => model.requests.map(withoutResults));
      expect(requests[0]!.length).toBe(1);
      expect(requests[0]![0]!.tools.map((spec) => spec.name)).toContain("one_echo");
      expect(requests[1]).toEqual(requests[0]!);
      await expectClosed(one);
    },
    SLOW,
  );
}

/** The tools `request` offers, and its messages as JSON but the tool results. */
function withoutResults({ tools, messages }: ScriptedModel["requests"][number]) {
  return { tools, messages: messages.filter((message) => message.role !== "tool").map((message) => message.toJSON()) };
}

const OPUS = "provider: anthropic, model: claude-opus-5-5";

/** `options` with every agent's Claude model on `api`, and `left`, why each request left thinking out. */
function thinkingOn<T extends object>(api: PreservedThinkingApi, options: T) {
  const left: string[] = [];
  const models: ModelAccess = {
    env: hostEnv(dir),
    createModel: (_, { onReplayDegraded }) => api.model("claude-opus-5-5", { onReplayDegraded }),
  };
  const onEvent = (event: RunEvent) => {
    if (event instanceof ReplayDegraded) left.push(event.reason);
  };
  return { options: { ...options, models, onEvent }, left };
}

test(
  "a Claude model's earlier thinking is left out of a start whose server is gone or back, and sent by a start with the same tools",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await chatFlow("fake", OPUS);
    const api = new PreservedThinkingApi(["S1", "S2", "S3", "S4"].map((each) => ["end_turn", signedThinking(each), textBlock(each)] as const));
    const servers = [1, 2, 3, 4].map(() => mcpServer(namedOptions("echo")));
    expect((await run(flow, {}, { log, tools: { fake: servers[0]! } })).status).toBe("waiting");
    const lefts: string[][] = [];
    for (const fake of [servers[1]!, null, servers[2]!, servers[3]!]) {
      const { options, left } = thinkingOn(api, { tools: fake === null ? {} : ({ fake } as Record<string, McpServer>) });
      await say(log, flow, "go", options);
      lefts.push(left);
    }
    expect(api.sent.map((body) => (body.tools ?? []).map((each) => each.name))).toEqual([["fake_echo"], [], ["fake_echo"], ["fake_echo"]]);
    expect(api.sent.map(thinkingIn)).toEqual([[], [], [], ["S3"]]);
    expect(lefts).toEqual([[], ["other_prefix"], ["other_prefix"], ["other_prefix"]]);
    expect(api.refused).toEqual([]);
    await expectRebuilt(log);
    for (const server of servers) await expectClosed(server);
  },
  SLOW,
);

test(
  "a running agent whose server is gone keeps its offer, so its Claude model's thinking goes back",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await agentFlow("ask_user, one");
    const api = new PreservedThinkingApi([
      ["tool_use", signedThinking("S1"), toolUse("c0", "ask_user", { question: "Go on?" })],
      ["tool_use", signedThinking("S2"), toolUse("c1", "one_echo", { text: "hi" })],
      ["end_turn", textBlock("done")],
    ]);
    const [one] = fake();
    const ask_user = () => pending();
    expect((await run(flow, {}, { log, ...thinkingOn(api, { tools: { ask_user, one } }).options })).status).toBe("waiting");
    await complete(log, pendingCalls(log)[0]!.callId, { output: "yes" }, { env: hostEnv(dir) });
    const { options, left } = thinkingOn(api, { tools: { ask_user } });
    expect((await resume(flow, { log, ...options })).output).toBe("done");
    expect(api.sent.map(thinkingIn)).toEqual([[], ["S1"], ["S1", "S2"]]);
    expect([left, api.refused]).toEqual([[], []]);
    await expectClosed(one);
  },
  SLOW,
);
