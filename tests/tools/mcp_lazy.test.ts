/**
 * A run opens an MCP server passed to it unopened on first use: when an agent that grants it
 * starts, or a TOOL node calls it. A server that doesn't start gives its tools a tool error, and
 * the run carries on. Over the fake server in `tests/fixtures/mcp/`.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { Message, Response, TextPart, ToolCallPart, ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { advance, agentCall, agentCalls, complete, pendingCalls, release, runFlow, type RunFlowOptions } from "../../src/run.ts";
import { NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import { pending } from "../../src/tools/context.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { type McpServer, mcpServer } from "../../src/tools/mcp.ts";
import type { ToolEntry } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { gated } from "../helpers/gate.ts";
import { expectClosed, hostEnv, killMarkers, pids, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";

// Each row starts at least one server process; the default 5 s is too tight on a loaded machine.
const SLOW = 30_000;
const markers: string[] = [];
let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-mcp-lazy-"));
});

afterEach(() => {
  killMarkers(markers.splice(0));
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

/** A fresh marker file the fake server appends its pid to; `afterEach` kills what it lists. */
function marker(name: string): string {
  const file = join(dir, name);
  markers.push(file);
  return file;
}

/** An unopened fake server over stdio, labelled `label`, that appends its pid to `file`. */
function fake(label: string, file: string): McpServer {
  return mcpServer({ ...stdioOptions("--marker", file), label });
}

/** An unopened server whose command doesn't exist, so it never starts. */
function broken(label: string): McpServer {
  return mcpServer({ command: join(dir, "no-such-command"), label });
}

/** `runFlow` in `hostEnv(dir)`, so no host variable or login decides a row. */
function run(flow: ComposedFlow, tools: Readonly<Record<string, ToolEntry>>, options: RunFlowOptions = {}) {
  return runFlow(flow, {}, { env: hostEnv(dir), tools, ...options });
}

/** A flow whose AGENT `worker` is granted `grants`. */
function agentFlow(grants: string): Promise<ComposedFlow> {
  return loadFlow(`
id: mcp_lazy
name: mcp_lazy
llm_config: {provider: openai, model: test-model}
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [${grants}]
output: \${worker.output}
`);
}

/** A reply that calls `name` with `args`. */
function calling(name: string, args: JsonObject): Response {
  const call = new ToolCallPart({ id: "c0", name, arguments: args });
  return new Response({ message: new Message({ role: "assistant", parts: [call] }), finishReason: "tool_calls" });
}

/** A final answer. */
function answer(text = "done"): Response {
  return new Response({ message: new Message({ role: "assistant", parts: [new TextPart(text)] }), finishReason: "stop" });
}

/** A model access that serves `model` for every agent. */
function serving(model: ScriptedModel): ModelAccess {
  return { env: hostEnv(dir), createModel: () => model };
}

/** The tool names and system prompt of request `index` of `model`. */
function sent(model: ScriptedModel, index: number): { tools: string[]; system: string } {
  const request = model.requests[index]!;
  return { tools: request.tools.map((spec) => spec.name), system: request.messages[0]!.text() };
}

/** The tool results the model read in request `index`. */
function toolResults(model: ScriptedModel, index: number): [string, boolean][] {
  return model.requests[index]!.messages.flatMap((message) =>
    message.role === "tool"
      ? message.parts.filter((part) => part instanceof ToolResultPart).map((part) => [part.content, part.isError] as [string, boolean])
      : [],
  );
}

/** The steps of `kind` the log at `log` holds, each with its node. */
function stepsOf(log: string, kind: string): [string, JsonObject][] {
  return readRunLog(log).flatMap(({ record }) =>
    record instanceof NodeStepRecord && record.step["kind"] === kind ? [[record.nodeId, record.step as JsonObject]] : [],
  );
}

/** Whether `names` are the fake server's tools under the key `fake`, and nothing else. */
function onlyFake(names: readonly string[]): boolean {
  return names.length > 20 && names.slice(0, 3).join() === "fake_echo,fake_add,fake_fail" && names.every((name) => name.startsWith("fake_"));
}
const NOTE = "The tools of MCP server 'bad' aren't offered: MCP server 'bad' didn't start";

test(
  "a server opens when the agent that grants it starts, and one nothing grants never opens",
  async () => {
    const [used, idle] = [marker("used"), marker("idle")];
    const servers = { fake: fake("fake", used), idle: fake("idle", idle) };
    const seen: boolean[] = [];
    const probe = tool({
      name: "probe",
      description: "Note whether the servers are open.",
      parameters: { type: "object", properties: {} },
      execute: () => {
        seen.push(servers.fake.isOpen, servers.idle.isOpen);
        return "probed";
      },
    });
    const flow = await loadFlow(`
id: mcp_lazy_open
name: mcp_lazy_open
llm_config: {provider: openai, model: test-model}
nodes:
  first:
    kind: call
    call: probe
  worker:
    kind: agent
    runs_after: [first]
    prompt: go
    tools: [fake]
output: \${worker.output}
`);
    const model = new ScriptedModel([calling("fake_echo", { text: "hi" }), answer()]);
    const result = await run(flow, { ...servers, probe }, { models: serving(model) });
    expect(result.failure).toBeNull();
    expect(seen).toEqual([false, false]);
    expect(toolResults(model, 1)).toEqual([["hi", false]]);
    expect(pids(used)).toHaveLength(1);
    expect(existsSync(idle)).toBe(false);
    await expectClosed(servers.fake, used);
    await expectClosed(servers.idle);
  },
  SLOW,
);

test(
  "an agent whose server doesn't start reads why in its prompt, isn't given its tools, and the run carries on",
  async () => {
    const log = join(dir, "run.jsonl");
    const file = marker("fake");
    const tools = { fake: fake("fake", file), bad: broken("bad") };
    const model = new ScriptedModel([calling("fake_echo", { text: "hi" }), answer()]);
    const result = await run(await agentFlow("bad, fake"), tools, { log, models: serving(model) });
    expect(result.failure).toBeNull();
    expect(result.output).toBe("done");
    const first = sent(model, 0);
    expect(onlyFake(first.tools)).toBe(true);
    expect(first.system).toContain(NOTE);
    expect(toolResults(model, 1)).toEqual([["hi", false]]);
    // The failure is the agent's; the listing the run's, recorded once with the tools' specs.
    const [[node, unavailable]] = stepsOf(log, "mcp_unavailable") as [[string, JsonObject]];
    expect([node, unavailable["server"]]).toEqual(["worker", "bad"]);
    expect(unavailable["error"]).toStartWith("MCP server 'bad' didn't start");
    const listed = stepsOf(log, "mcp_tools");
    expect(listed.map(([at, step]) => [at, step["server"]])).toEqual([["worker", "fake"]]);
    expect((listed[0]![1]["tools"] as JsonObject[]).map((spec) => `fake_${spec["name"] as string}`)).toEqual(first.tools);
    // The agent-call view rebuilds the same request from the log.
    const view = await agentCall(log, agentCalls(log)[0]!, { env: hostEnv(dir) });
    expect(view.digestMismatch).toBe(false);
    expect(view.request!.system).toContain(NOTE);
    expect(view.request!.tools.map((spec) => spec.name)).toEqual(first.tools);
    await expectClosed(tools.fake, file);
    expect(tools.bad.isOpen).toBe(false);
  },
  SLOW,
);

test(
  "a resume rebuilds the agent's request from the log: the server that didn't start stays left out, and none opens",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await agentFlow("bad, fake");
    const hold = () => pending();
    const first = new ScriptedModel([calling("fake_echo", { text: "hi" })]);
    const files = [marker("one"), marker("two"), marker("three")];
    const waiting = await run(flow, { fake: fake("fake", files[0]!), bad: broken("bad") }, gated({ log, models: serving(first) }, hold));
    expect(waiting.status).toBe("waiting");
    const [call] = pendingCalls(log);
    await complete(log, call!.callId, { output: "approved" }, { env: hostEnv(dir) });

    // Both servers start fine now, but the resumed agent neither calls nor lists them.
    const model = new ScriptedModel([answer()]);
    const tools = { fake: fake("fake", files[1]!), bad: fake("bad", files[2]!) };
    const resumed = await advance(gated({ log, env: hostEnv(dir), tools, models: serving(model) }, hold));
    expect(resumed.failure).toBeNull();
    expect(resumed.status).toBe("succeeded");
    const again = sent(model, 0);
    expect(onlyFake(again.tools)).toBe(true);
    expect(again.system).toContain(NOTE);
    expect(toolResults(model, 0)).toEqual([["approved", false]]);
    expect(existsSync(files[1]!) || existsSync(files[2]!)).toBe(false);
    for (const server of Object.values(tools)) await expectClosed(server);
  },
  SLOW,
);

test(
  "a call whose server doesn't start is the call's error, which the model reads, and the run carries on",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await agentFlow("fake");
    const hold = () => pending();
    const first = new ScriptedModel([calling("fake_echo", { text: "hi" })]);
    const file = marker("fake");
    const opened = fake("fake", file);
    expect((await run(flow, { fake: opened }, gated({ log, models: serving(first) }, hold))).status).toBe("waiting");
    const [call] = pendingCalls(log);
    await release(log, call!.callId, { env: hostEnv(dir) });

    // The released call runs in the next segment, whose server doesn't start.
    const model = new ScriptedModel([answer()]);
    const resumed = await advance(gated({ log, env: hostEnv(dir), tools: { fake: broken("fake") }, models: serving(model) }, hold));
    expect(resumed.failure).toBeNull();
    expect(resumed.output).toBe("done");
    const [[content, isError]] = toolResults(model, 0) as [[string, boolean]];
    expect(content).toStartWith("MCP server 'fake' didn't start");
    expect(isError).toBe(true);
    await expectClosed(opened, file);
  },
  SLOW,
);

test(
  "the run lists a server once: a later agent that grants it takes the recorded tools",
  async () => {
    const log = join(dir, "run.jsonl");
    const flow = await loadFlow(`
id: mcp_lazy_twice
name: mcp_lazy_twice
llm_config: {provider: openai, model: test-model}
nodes:
  a:
    kind: agent
    prompt: go
    tools: [{fake: [echo]}]
  b:
    kind: agent
    runs_after: [a]
    prompt: go
    tools: [fake]
output: \${b.output}
`);
    const model = new ScriptedModel([answer("one"), answer("two")]);
    const file = marker("fake");
    const server = fake("fake", file);
    const result = await run(flow, { fake: server }, { log, models: serving(model) });
    expect(result.output).toBe("two");
    expect(sent(model, 0).tools).toEqual(["fake_echo"]);
    expect(onlyFake(sent(model, 1).tools)).toBe(true);
    expect(stepsOf(log, "mcp_tools").map(([node]) => node)).toEqual(["a"]);
    expect(pids(file)).toHaveLength(1);
    await expectClosed(server, file);
  },
  SLOW,
);

test(
  "a TOOL node opens its server at the call, and one that doesn't start fails the call",
  async () => {
    const flow = await loadFlow(
      "id: mcp_lazy_tool\nname: mcp_lazy_tool\nnodes:\n  call:\n    kind: call\n    call: {bad: echo}\n" +
        '    input: {text: "hi"}\noutput: ${call.output}\n',
    );
    const result = await run(flow, { bad: broken("bad") });
    expect(result.status).toBe("failed");
    expect(result.failure!.message).toContain("MCP server 'bad' didn't start");
  },
  SLOW,
);

test(
  "a bare tool name never reaches a server the run opens on first use",
  async () => {
    const file = marker("fake");
    const server = fake("fake", file);
    const flow = await loadFlow(
      'id: mcp_lazy_bare\nname: mcp_lazy_bare\nnodes:\n  call:\n    kind: call\n    call: echo\n    input: {text: "hi"}\n' +
        "output: ${call.output}\n",
    );
    let error: Error | null = null;
    try {
      await run(flow, { fake: server });
    } catch (thrown) {
      error = thrown as Error;
    }
    expect(error).toBeInstanceOf(RangeError);
    expect(error!.message).toContain("name its MCP server, as `{fake: echo}`");
    expect(existsSync(file)).toBe(false);
    await expectClosed(server);
  },
  SLOW,
);

test(
  "a host-opened server that died between runs reconnects on its next call",
  async () => {
    const file = marker("fake");
    const server = await fake("fake", file).open();
    try {
      const exit = await loadFlow("id: e\nname: e\nnodes:\n  call:\n    kind: call\n    call: {fake: answer_then_exit}\noutput: ${call.output}\n");
      expect((await run(exit, { fake: server })).output).toBe("bye");
      expect(await waitFor(() => server.isClosed, 10_000)).toBe(true);
      const echo = await loadFlow(
        'id: f\nname: f\nnodes:\n  call:\n    kind: call\n    call: {fake: echo}\n    input: {text: "again"}\noutput: ${call.output}\n',
      );
      const result = await run(echo, { fake: server });
      expect(result.failure).toBeNull();
      expect(result.output).toBe("again");
      expect(pids(file)).toHaveLength(2);
    } finally {
      await server.close();
    }
    await expectClosed(server, file);
  },
  SLOW,
);
