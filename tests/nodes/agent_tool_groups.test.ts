/**
 * Concurrent tool calls within one AGENT turn. Calls form groups in call order: consecutive calls
 * whose tools say `isConcurrencySafe` (and `load_skill`) run together, an unsafe call runs alone,
 * and so does a call whose check failed (an ungranted name, invalid arguments), after the group
 * before it ran and committed, with its error result. Results commit in call order whatever order
 * the calls finish in; a failing call aborts its group's siblings, and the node rejects only once
 * every started call has settled. A host interrupt never aborts a running group: it skips the calls
 * not started yet, a failed check after a committed group included, with interrupted brackets,
 * while a run stop still wins.
 *
 * Each path's requests rebuild from the steps it recorded (`rebuildStepRequests`), each matching
 * the digest the call recorded.
 *
 * The tools here block on a gate the test settles, and log when they start and end; most rows run
 * `runAgent` directly with sinks for events and steps, and the host-callback and run-stop rows
 * run the node through `FlowEngine`.
 *
 * Then the groups a tool set gives an agent, whose members are arrays of the host's tools: what a
 * start offers and records, what a restart keeps when the next call passes another array, and the
 * TOOL nodes that call one. Those rows run whole flows on logs; the servers' rows are in
 * `tests/tools/mcp_lazy.test.ts` and `mcp_resume.test.ts`.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { copyFileSync, existsSync } from "node:fs";

import { END_ID, START_ID } from "../../src/compile/model.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, type Env, forget, install } from "../../src/defaults.ts";
import { ModelCallFinished, ToolCallFinished, ToolCallStarted } from "../../src/events.ts";
import { Message, Response, TextPart, ToolCallPart, ToolResultPart, ToolSpec } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { type AgentRunContext, DEFAULT_SYSTEM } from "../../src/nodes/agent/context.ts";
import { rebuildStepRequests, runAgent } from "../../src/nodes/agent/loop.ts";
import { AgentNode } from "../../src/nodes/agent/node.ts";
import { userMessage } from "../../src/nodes/agent/structured.ts";
import type { Output, SteerInbox } from "../../src/nodes/base.ts";
import { Interrupted } from "../../src/nodes/agent/interrupts.ts";
import { TOOL_OUTCOME_UNKNOWN } from "../../src/nodes/agent/results.ts";
import { NodeSteps, type ToolOffer } from "../../src/nodes/contracts.ts";
import { advance, agentCall, agentCalls, complete, pendingCalls, release, runFlow, send } from "../../src/run.ts";
import { NodeStepRecord, readRunLog, type RunStartedRecord } from "../../src/runtime/log.ts";
import { Skill } from "../../src/skills/catalog.ts";
import { LOAD_SKILL, loadSkillTool } from "../../src/skills/tool.ts";
import { pending, type ToolContext } from "../../src/tools/context.ts";
import { ReportedToolError, TransientToolError } from "../../src/tools/errors.ts";
import { FunctionTool, type StandardSchemaV1, tool } from "../../src/tools/function_tools.ts";
import type { GatedCall } from "../../src/tools/gate.ts";
import { asToolGrant, expandGrants, type GrantedTool, requestToolSpecs } from "../../src/tools/grants.ts";
import { mcpServer, type ToolListing } from "../../src/tools/mcp.ts";
import { type ToolEntry, toolGroups, ToolSet } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import type { ValueRecord } from "../../src/typesys/values.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { chat, chatLoop, freshLog, stepsOf } from "../helpers/background_flows.ts";
import {
  aborted,
  callReply,
  Crash,
  crashAfter,
  engine,
  graph,
  interruptible,
  rejected,
  serving,
  textReply,
  userText,
} from "../helpers/run_state_fixtures.ts";

beforeEach(() => install({ ...BUILTIN, modelRetries: 0 }));
afterEach(forget);

const CONFIG = { provider: "openai", model: "gpt-5.5" };

/** Let every pending promise job run: one macrotask turn. */
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));

/** One tool whose calls block until the test settles them. */
interface Gated {
  readonly tool: FunctionTool;
  /** Resolves with the first call's context once its `execute` begins. */
  readonly entered: Promise<ToolContext>;
  /** The first call's context, once it began. */
  ctx: ToolContext | null;
  /** End the call with `value`. */
  resolve(value: unknown): void;
  /** End the call by throwing `error`. */
  reject(error: unknown): void;
}

/**
 * Return a tool `name` whose call logs `<name> start`, waits for the test (`resolve`/`reject`) or
 * its signal's abort, then logs `<name> end`. `safe` sets `isConcurrencySafe`; `onAbort` replaces
 * the abort: it runs once the signal aborts, and the call ends with what it returns or throws.
 */
function gated(
  name: string,
  log: string[],
  options: {
    safe?: boolean;
    parametersValidator?: StandardSchemaV1 | null;
    onAbort?: (signal: AbortSignal) => Promise<unknown>;
  } = {},
): Gated {
  const { safe = true, parametersValidator = null, onAbort = (signal) => aborted(signal) } = options;
  const gate = Promise.withResolvers<unknown>();
  const entered = Promise.withResolvers<ToolContext>();
  const gatedTool: Gated = {
    tool: new FunctionTool({
      name,
      description: `Tool ${name}.`,
      parametersJsonSchema: { type: "object", properties: { n: { type: "integer" } } },
      isConcurrencySafe: safe ? () => true : null,
      parametersValidator,
      execute: async (_args, ctx) => {
        log.push(`${name} start`);
        gatedTool.ctx = ctx;
        entered.resolve(ctx);
        const abort = Promise.withResolvers<never>();
        const onAbortEvent = () => onAbort(ctx.signal).then(abort.resolve as (value: unknown) => void, abort.reject);
        if (ctx.signal.aborted) onAbortEvent();
        else ctx.signal.addEventListener("abort", onAbortEvent, { once: true });
        try {
          return await Promise.race([gate.promise, abort.promise]);
        } finally {
          ctx.signal.removeEventListener("abort", onAbortEvent);
          log.push(`${name} end`);
        }
      },
    }),
    entered: entered.promise,
    ctx: null,
    resolve: gate.resolve,
    reject: gate.reject,
  };
  return gatedTool;
}

/** A tool `name` that logs `<name>` and returns `<name> done` at once. */
function instant(name: string, log: string[], safe = true): FunctionTool {
  return new FunctionTool({
    name,
    description: `Tool ${name}.`,
    parametersJsonSchema: { type: "object", properties: { n: { type: "integer" } } },
    isConcurrencySafe: safe ? () => true : null,
    execute: () => {
      log.push(name);
      return `${name} done`;
    },
  });
}

/** A reply calling `calls` (`[name, arguments]`) in order, ids `c0`, `c1`, ... */
function callsReply(...calls: readonly (readonly [string, JsonObject?])[]): Response {
  const parts = calls.map(([name, args = {}], index) => new ToolCallPart({ id: `c${index}`, name, arguments: args }));
  return new Response({ message: new Message({ role: "assistant", parts }), finishReason: "tool_calls" });
}

/** A validator that logs `<name> validate` and reports one issue. */
function refusing(name: string, log: string[]): StandardSchemaV1 {
  return {
    "~standard": {
      version: 1,
      vendor: "test",
      validate: () => {
        log.push(`${name} validate`);
        return { issues: [{ message: "bad" }] };
      },
    },
  };
}

/**
 * One `runAgent` over `model` with recording sinks; `onEvent` also sees each event. `material()`
 * rebuilds what learning reads from the recorded steps, with the messages and tool specs the run
 * sent.
 */
function agent(
  model: ScriptedModel,
  toolset: ToolSet,
  tools: readonly string[],
  options: {
    signal?: AbortSignal;
    skills?: readonly Skill[];
    nodeId?: string;
    onEvent?: (event: unknown) => void;
    steerInbox?: SteerInbox;
    maxToolIterations?: number;
  } = {},
) {
  const events: unknown[] = [];
  const steps: ValueRecord[] = [];
  const ctx: AgentRunContext = {
    nodeId: options.nodeId ?? "n",
    messages: [userMessage("go")],
    tools,
    llmConfig: CONFIG,
    outputType: null,
    retries: 0,
    maxToolIterations: options.maxToolIterations ?? -1,
    signal: options.signal,
    steps: new NodeSteps(1, [], (step) => steps.push(step)),
    toolset,
    emitEvent: (event) => {
      events.push(event);
      options.onEvent?.(event);
    },
    systemPrompt: DEFAULT_SYSTEM,
    skills: options.skills ?? [],
    steerInbox: options.steerInbox,
    models: serving(model),
    sent: () => [],
  };
  const running = runAgent(ctx);
  let settled = false;
  running.then(
    () => (settled = true),
    () => (settled = true),
  );
  const material = () => {
    const system = new Message({ role: "system", parts: [new TextPart(DEFAULT_SYSTEM)] });
    const specOf = (granted: GrantedTool) => {
      const tool = toolset.resolve([{ group: granted.group, name: granted.tool }])[0]!;
      return new ToolSpec({ name: tool.name, description: tool.description, parameters: tool.parametersJsonSchema });
    };
    const granted = expandGrants(tools.map(asToolGrant), toolset.scopes());
    const specs = requestToolSpecs(granted, specOf, ctx.skills.length > 0 ? loadSkillTool() : null)!;
    return rebuildStepRequests(steps, {
      messages: [system, ...ctx.messages],
      tools: specs,
      structured: async () => null,
    });
  };
  return { running, events, material, isSettled: () => settled };
}

/** Check that every request `run` recorded matches the one rebuilt from its steps. */
async function expectRebuilt(run: { material: ReturnType<typeof agent>["material"] }) {
  expect((await run.material()).digestOk).toBe(true);
}

/** The tool events among `events`, as `started <name>` and `finished <name> <result or error>`. */
function toolEvents(events: readonly unknown[]): string[] {
  return events.flatMap((event) => {
    if (event instanceof ToolCallStarted) return [`started ${event.name}`];
    if (event instanceof ToolCallFinished) return [`finished ${event.name} ${event.error ?? event.result}`];
    return [];
  });
}

/** The tool result parts the model's `index`-th request carried. */
function toolResults(model: ScriptedModel, index: number): ToolResultPart[] {
  return model.requests[index]!.messages.filter((message) => message.role === "tool").map(
    (message) => message.parts[0] as ToolResultPart,
  );
}



/** A tool result part for call `c<index>`. */
function result(index: number, name: string, content: string, isError = false): ToolResultPart {
  return new ToolResultPart({ callId: `c${index}`, name, content, isError });
}

test("two safe calls run together and commit in call order", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log);
  const model = new ScriptedModel([callsReply(["a", { n: 1 }], ["b", { n: 2 }]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  await b.entered;
  expect(log).toEqual(["a start", "b start"]);
  b.resolve("b result");
  await flush();
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "b start", "b end", "a end"]);
  expect(toolResults(model, 1)).toEqual([result(0, "a", "a result"), result(1, "b", "b result")]);
  await expectRebuilt(run);
  // Started in call order, finished in finish order.
  expect(toolEvents(run.events)).toEqual(["started a", "started b", "finished b b result", "finished a a result"]);
});

test("a host callback failing a group's second start aborts the first and never starts the third", async () => {
  const log: string[] = [];
  const fault = new Error("host boom");
  const release = Promise.withResolvers<void>();
  const firstAborted = Promise.withResolvers<void>();
  const a = gated("a", log, {
    onAbort: async (signal) => {
      firstAborted.resolve();
      await release.promise;
      throw signal.reason;
    },
  });
  const b = gated("b", log);
  const c = gated("c", log);
  let starts = 0;
  const onEvent = (event: unknown) => {
    if (event instanceof ToolCallStarted && ++starts === 2) throw fault;
  };
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const node = new AgentNode("agent", { prompt: "go", llmConfig: CONFIG, tools: ["a", "b", "c"] });
  const flow = graph([node], [
    [START_ID, "agent"],
    ["agent", END_ID],
  ]);
  const tools = new ToolSet({ a: a.tool, b: b.tool, c: c.tool });
  const running = engine(flow, { tools, models: serving(model), onEvent }).run();
  let settled = false;
  running.then(
    () => (settled = true),
    () => (settled = true),
  );

  await firstAborted.promise;
  await flush();
  expect(settled).toBe(false);
  release.resolve();

  expect(await rejected(running)).toBe(fault);
  expect(a.ctx!.signal.aborted).toBe(true);
  expect(log).toEqual(["a start", "a end"]);
  expect(model.requests).toHaveLength(1);
});

test("an event sink failing a group's second start starts no later call of the group", async () => {
  // Called directly, the sink's throw doesn't stop the node, so only the start guard holds `c`.
  const log: string[] = [];
  const fault = new Error("sink boom");
  const a = gated("a", log);
  const b = gated("b", log);
  const c = gated("c", log);
  let starts = 0;
  const onEvent = (event: unknown) => {
    if (event instanceof ToolCallStarted && ++starts === 2) throw fault;
  };
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool, c: c.tool }), ["a", "b", "c"], { onEvent });

  expect(await rejected(run.running)).toBe(fault);
  expect(a.ctx!.signal.reason).toBe(fault);
  expect(log).toEqual(["a start", "a end"]);
  await expectRebuilt(run);
});

test("a reported error in a group doesn't abort its sibling; both commit in call order", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log);
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  await b.entered;
  a.reject(new ReportedToolError("a is missing"));
  await flush();
  expect(b.ctx!.signal.aborted).toBe(false);
  b.resolve("b result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(b.ctx!.signal.aborted).toBe(false);
  expect(toolResults(model, 1)).toEqual([result(0, "a", "a is missing", true), result(1, "b", "b result")]);
});

test("an unsafe call waits for the group before it, and the next call waits for it", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log, { safe: false });
  const c = gated("c", log);
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool, c: c.tool }), ["a", "b", "c"]);

  await a.entered;
  await flush();
  expect(log).toEqual(["a start"]);
  a.resolve("a result");
  await b.entered;
  await flush();
  expect(log).toEqual(["a start", "a end", "b start"]);
  b.resolve("b result");
  await c.entered;
  c.resolve("c result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "a end", "b start", "b end", "c start", "c end"]);
  expect(toolResults(model, 1).map((part) => part.content)).toEqual(["a result", "b result", "c result"]);
});

test("a tool without isConcurrencySafe runs alone", async () => {
  const log: string[] = [];
  const p = gated("p", log, { safe: false });
  const model = new ScriptedModel([callsReply(["p", { n: 1 }], ["p", { n: 2 }]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ p: p.tool }), ["p"]);

  await p.entered;
  await flush();
  expect(log).toEqual(["p start"]);
  // The gate is already settled for the second call, which starts only once the first ended.
  p.resolve("p result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["p start", "p end", "p start", "p end"]);
});

test("load_skill joins a group with safe tools; ask_user runs alone", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = instant("b", log);
  const skill = new Skill({ name: "deploy", description: "Ship a release.", instructions: "Tag, then publish." });
  const askUser = () => {
    log.push("ask_user");
    return "yes";
  };
  const model = new ScriptedModel(
    [callsReply(["a"], [LOAD_SKILL, { name: "deploy" }], ["ask_user", { question: "ok?" }], ["b"]), textReply("done")],
    CONFIG,
  );
  const toolset = new ToolSet({ a: a.tool, b, ask_user: askUser });
  const run = agent(model, toolset, ["a", "b", "ask_user"], { skills: [skill] });

  await a.entered;
  await flush();
  // load_skill started (and finished) beside the running `a`; ask_user waits.
  const skillEvents = [`started ${LOAD_SKILL}`, `finished ${LOAD_SKILL} Tag, then publish.`];
  expect(toolEvents(run.events)).toEqual(["started a", ...skillEvents]);
  expect(log).toEqual(["a start"]);
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "a end", "ask_user", "b"]);
  expect(toolResults(model, 1).map((part) => part.content)).toEqual(["a result", "Tag, then publish.", "yes", "b done"]);
});

test("an ungranted call gets its error result after the group before it ran and committed", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const model = new ScriptedModel([callsReply(["a"], ["x"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, x: instant("x", log) }), ["a"]);

  await a.entered;
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "a end"]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a a result", "started x", "finished x ReportedToolError"]);
  expect(toolResults(model, 1)).toEqual([result(0, "a", "a result"), result(1, "x", "Unavailable tool: x", true)]);
  await expectRebuilt(run);
});

test("invalid arguments get their error result after the group before them ran and committed", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log);
  const model = new ScriptedModel([callsReply(["a"], ["b", { bogus: 1 }]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "a end"]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a a result", "started b", "finished b ReportedToolError"]);
  const refused = `tool 'b' received unsupported argument(s) ["bogus"]; allowed: ["n"]`;
  expect(toolResults(model, 1)).toEqual([result(0, "a", "a result"), result(1, "b", refused, true)]);
  await expectRebuilt(run);
});

test("a call after an unsafe one is validated only once the unsafe call ran", async () => {
  const log: string[] = [];
  const a = gated("a", log, { safe: false });
  const b = gated("b", log, { parametersValidator: refusing("b", log) });
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  await flush();
  expect(log).toEqual(["a start"]);
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["a start", "a end", "b validate"]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a a result", "started b", "finished b ReportedToolError"]);
  expect(toolResults(model, 1)).toEqual([
    result(0, "a", "a result"),
    result(1, "b", "tool 'b' arguments failed its validator: bad", true),
  ]);
});

test("a reported error from the argument check is the call's error result, and the loop goes on", async () => {
  const log: string[] = [];
  const validator: StandardSchemaV1 = {
    "~standard": {
      version: 1,
      vendor: "test",
      validate: () => {
        throw new ReportedToolError("no such file");
      },
    },
  };
  const a = gated("a", log, { safe: false, parametersValidator: validator });
  const model = new ScriptedModel([callsReply(["a"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool }), ["a"]);

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual([]);
  expect(toolResults(model, 1)).toEqual([result(0, "a", "no such file", true)]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a ReportedToolError"]);
  await expectRebuilt(run);
});

test("nothing in a group starts until the group is formed", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log, { parametersValidator: refusing("b", log) });
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  // B's check ran before A started; it failed, so A runs as its own group.
  expect(log).toEqual(["b validate", "a start"]);
  a.resolve("a result");

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual(["b validate", "a start", "a end"]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a a result", "started b", "finished b ReportedToolError"]);
});

test("a failing call aborts its siblings, and the node rejects with it once all settled", async () => {
  const log: string[] = [];
  const failure = new Error("b boom");
  const release = Promise.withResolvers<void>();
  const aAborted = Promise.withResolvers<void>();
  // `a` ends with its own error, later than the failure.
  const a = gated("a", log, {
    onAbort: async () => {
      aAborted.resolve();
      await release.promise;
      throw new TypeError("a cancelled");
    },
  });
  const b = gated("b", log);
  const c = gated("c", log);
  const d = gated("d", log, { safe: false });
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"], ["d"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool, c: c.tool, d: d.tool }), ["a", "b", "c", "d"]);

  await a.entered;
  await b.entered;
  await c.entered;
  b.reject(failure);
  await aAborted.promise;
  await flush();
  expect(run.isSettled()).toBe(false);
  expect(a.ctx!.signal.reason).toBe(failure);
  expect(c.ctx!.signal.reason).toBe(failure);
  release.resolve();

  expect(await rejected(run.running)).toBe(failure);
  expect(log).toEqual(["a start", "b start", "c start", "b end", "c end", "a end"]);
  expect(toolEvents(run.events)).toEqual([
    "started a",
    "started b",
    "started c",
    "finished b Error",
    "finished c Error",
    "finished a TypeError",
  ]);
  expect(model.requests).toHaveLength(1);
  await expectRebuilt(run);
});

test("a failing group shows learning the results its calls recorded before the failure", async () => {
  const log: string[] = [];
  const failure = new Error("b boom");
  const a = gated("a", log);
  const b = gated("b", log);
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"]);

  await a.entered;
  await b.entered;
  a.resolve("a result");
  await flush();
  b.reject(failure);

  expect(await rejected(run.running)).toBe(failure);
  expect(log).toEqual(["a start", "b start", "a end", "b end"]);
  await expectRebuilt(run);
});

test.each([
  ["the context's signal", (stop: AbortSignal) => ({ toolset: (tools: ToolSet) => tools, signal: stop })],
  [
    "the tool set's run signal",
    (stop: AbortSignal) => ({ toolset: (tools: ToolSet) => tools.forRun("r1", { signal: stop }), signal: undefined }),
  ],
] as const)("a stop after a group's first failure wins over it (%s)", async (_label, wiring) => {
  const log: string[] = [];
  const stop = new AbortController();
  const failure = new Error("b boom");
  const reason = new Error("stop now");
  const release = Promise.withResolvers<void>();
  const aAborted = Promise.withResolvers<void>();
  const a = gated("a", log, {
    onAbort: async (signal) => {
      aAborted.resolve();
      await release.promise;
      throw signal.reason;
    },
  });
  const b = gated("b", log);
  const { toolset, signal } = wiring(stop.signal);
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, toolset(new ToolSet({ a: a.tool, b: b.tool })), ["a", "b"], { signal });

  await a.entered;
  await b.entered;
  b.reject(failure);
  await aAborted.promise;
  // `a` is still pending, aborted by the failure, when the node stops.
  stop.abort(reason);
  await flush();
  expect(run.isSettled()).toBe(false);
  release.resolve();

  expect(await rejected(run.running)).toBe(reason);
  expect(model.requests).toHaveLength(1);
  await expectRebuilt(run);
});

test("a settled group's signal no longer follows the node's signal", async () => {
  const log: string[] = [];
  const stop = new AbortController();
  const a = gated("a", log);
  const b = gated("b", log);
  const model = new ScriptedModel([callsReply(["a"]), callsReply(["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"], { signal: stop.signal });

  a.resolve("a result");
  b.resolve("b result");
  expect(((await run.running) as Output).value).toBe("done");
  stop.abort(new Error("late stop"));

  // A listener left on the node's signal would abort these.
  expect(a.ctx!.signal.aborted).toBe(false);
  expect(b.ctx!.signal.aborted).toBe(false);
  expect(a.ctx!.signal).not.toBe(b.ctx!.signal);
});

test("a run stop during a group awaits its started calls and starts no later group", async () => {
  const log: string[] = [];
  const host = new AbortController();
  const reason = new Error("stop now");
  const release = Promise.withResolvers<void>();
  const bAborted = Promise.withResolvers<void>();
  const a = gated("a", log);
  const b = gated("b", log, {
    onAbort: async (signal) => {
      bAborted.resolve();
      await release.promise;
      throw signal.reason;
    },
  });
  const c = gated("c", log, { safe: false });
  const events: unknown[] = [];
  const aFinished = Promise.withResolvers<void>();
  const onEvent = (event: unknown) => {
    events.push(event);
    if (event instanceof ToolCallFinished && event.name === "a") aFinished.resolve();
  };
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const node = new AgentNode("agent", { prompt: "go", llmConfig: CONFIG, tools: ["a", "b", "c"] });
  const flow = graph([node], [
    [START_ID, "agent"],
    ["agent", END_ID],
  ]);
  const tools = new ToolSet({ a: a.tool, b: b.tool, c: c.tool });
  const running = engine(flow, { tools, models: serving(model), onEvent, signal: host.signal }).run();
  let settled = false;
  running.then(
    () => (settled = true),
    () => (settled = true),
  );

  await a.entered;
  await b.entered;
  a.resolve("a result");
  await aFinished.promise;
  host.abort(reason);
  await bAborted.promise;
  await flush();
  expect(settled).toBe(false);
  release.resolve();

  expect(await rejected(running)).toBe(reason);
  expect(log).toEqual(["a start", "b start", "a end", "b end"]);
  expect(toolEvents(events)).toEqual(["started a", "started b", "finished a a result"]);
});

test("each call gets its own call id, from its reply's model_call step, node and run id", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log);
  const stop = new AbortController();
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const toolset = new ToolSet({ a: a.tool, b: b.tool }).forRun("r1");
  const run = agent(model, toolset, ["a", "b"], { signal: stop.signal, nodeId: "writer" });

  await a.entered;
  await b.entered;
  a.resolve("a result");
  b.resolve("b result");
  await run.running;

  // The key names the reply's `model_call` step, its first: `<run>/<node>/<n>/<index>`.
  const fields = (ctx: ToolContext) => [ctx.callId, ctx.node, ctx.runId, ctx.toolName, ctx.attempt];
  expect(fields(a.ctx!)).toEqual(["r1/writer/1/0", "writer", "r1", "a", 1]);
  expect(fields(b.ctx!)).toEqual(["r1/writer/1/1", "writer", "r1", "b", 1]);
  // One group: both calls share its signal, a child of the node's.
  expect(a.ctx!.signal).toBe(b.ctx!.signal);
  expect(a.ctx!.signal).not.toBe(stop.signal);
});

test("an interrupt while a safe group runs lets every call of it finish and skips only later calls", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log);
  const { steerInbox, interrupt } = interruptible();
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool, c: instant("c", log, false) }), ["a", "b", "c"], {
    steerInbox,
  });

  await a.entered;
  await b.entered;
  interrupt();
  await flush();
  expect(a.ctx!.signal.aborted).toBe(false);
  a.resolve("a result");
  b.resolve("b result");

  expect(await run.running).toEqual(new Interrupted(7));
  expect(log).toEqual(["a start", "b start", "a end", "b end"]);
  expect(model.requests).toHaveLength(1);
  expect(toolEvents(run.events)).toEqual([
    "started a",
    "started b",
    "finished a a result",
    "finished b b result",
    "started c",
    "finished c interrupted",
  ]);
  // The skipped call shows with no result.
  await expectRebuilt(run);
});

test("an interrupt seen at a later call's check skips it and the rest", async () => {
  const log: string[] = [];
  const a = gated("a", log, { safe: false });
  const { steerInbox, interrupt } = interruptible();
  const model = new ScriptedModel([callsReply(["a"], ["b"], ["c"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: instant("b", log), c: instant("c", log) }), ["a", "b", "c"], {
    steerInbox,
  });

  await a.entered;
  interrupt();
  a.resolve("a result");

  expect(await run.running).toEqual(new Interrupted(7));
  expect(log).toEqual(["a start", "a end"]);
  expect(toolEvents(run.events)).toEqual([
    "started a",
    "finished a a result",
    "started b",
    "finished b interrupted",
    "started c",
    "finished c interrupted",
  ]);
  await expectRebuilt(run);
});

test("an interrupt inside a group before a failed check commits the group and skips the failed call", async () => {
  const log: string[] = [];
  const a = gated("a", log);
  const b = gated("b", log, { parametersValidator: refusing("b", log) });
  const { steerInbox, interrupt } = interruptible();
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"], { steerInbox });

  await a.entered;
  interrupt();
  a.resolve("a result");

  expect(await run.running).toEqual(new Interrupted(7));
  expect(log).toEqual(["b validate", "a start", "a end"]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a a result", "started b", "finished b interrupted"]);
  await expectRebuilt(run);
});

test("a run stop inside a group before a failed check rejects with the stop, and the failed call gets no brackets", async () => {
  const log: string[] = [];
  const reason = new Error("stopped");
  const stop = new AbortController();
  const a = gated("a", log, { onAbort: async () => "a result" });
  const b = gated("b", log, { parametersValidator: refusing("b", log) });
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: a.tool, b: b.tool }), ["a", "b"], {
    signal: stop.signal,
    steerInbox: interruptible().steerInbox,
  });

  await a.entered;
  stop.abort(reason);

  expect(await rejected(run.running)).toBe(reason);
  expect(log).toEqual(["b validate", "a start", "a end"]);
  expect(toolEvents(run.events)).toEqual(["started a"]);
  await expectRebuilt(run);
});

test("a reply at the tool-iteration cap runs none of its calls, and its requests rebuild", async () => {
  const log: string[] = [];
  const model = new ScriptedModel([callsReply(["a", { n: 1 }], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: instant("a", log), b: instant("b", log) }), ["a", "b"], {
    maxToolIterations: 1,
  });

  expect(((await run.running) as Output).value).toBe("done");
  expect(log).toEqual([]);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a tool_limit", "started b", "finished b tool_limit"]);
  await expectRebuilt(run);
});

test("an interrupt pending when the reply at the cap arrives skips its calls, and the loop honors it", async () => {
  const log: string[] = [];
  const { steerInbox, interrupt } = interruptible();
  const model = new ScriptedModel([callsReply(["a"], ["b"]), textReply("done")], CONFIG);
  const run = agent(model, new ToolSet({ a: instant("a", log), b: instant("b", log) }), ["a", "b"], {
    steerInbox,
    maxToolIterations: 1,
    onEvent: (event) => {
      if (event instanceof ModelCallFinished) interrupt();
    },
  });

  expect(await run.running).toEqual(new Interrupted(7));
  expect(log).toEqual([]);
  expect(model.requests).toHaveLength(1);
  expect(toolEvents(run.events)).toEqual(["started a", "finished a interrupted", "started b", "finished b interrupted"]);
  await expectRebuilt(run);
});

// ---- A tool set's arrays ----

/** A flow whose agent `worker` is granted `grants`, with the extra lines `rest`. */
const worker = (grants: string, rest = "") => `
id: sets
name: sets
llm_config: {provider: openai, model: test-model}
nodes:
  worker:
    kind: agent
    prompt: go
    tools: [${grants}]
${rest}output: \${worker.output}
`;

/** Run `fn` with every append refused once `when` says so, as a crash then would. */
async function crashWhen(when: () => boolean, fn: () => Promise<unknown>): Promise<void> {
  const crash = new Crash("cut");
  const refuse = () => {
    if (when()) throw crash;
  };
  expect(await withAppendHook(refuse, () => rejected(fn()))).toBe(crash);
}

/** `worker(grants)` with `background_tools`, steered from the inbox `m`. */
const reading = (grants: string) =>
  worker(grants, "    steer_inbox: ${input.m}\n    background_tools: true\n    output: !Optional(str)\n").replace(
    "nodes:\n",
    "input:\n  m: !Inbox(Message)\nnodes:\n",
  );

/** The ids of the calls that ran, as `<tool> <call id>`. */
let ran: string[] = [];
beforeEach(() => void (ran = []));

/** A host tool `name` that logs each call in `ran`; `over` replaces any of its options. */
function noted(name: string, over: Partial<Parameters<typeof tool>[0]> = {}): FunctionTool {
  return tool({
    name,
    description: `Tool ${name}.`,
    parameters: { type: "object", properties: { text: { type: "string" } } },
    execute: (_args, ctx) => {
      ran.push(`${name} ${ctx.callId}`);
      return `${name} ran`;
    },
    ...over,
  });
}

/** The `tools` of a call that passes the set `mcp`, whose one member is the array `notes` of `tools`. */
const notes = (...tools: FunctionTool[]): Record<string, ToolEntry> => ({ mcp: toolGroups({ notes: tools }) });

/** The steps of `kind` in the log at `log`, in order. */
function steps<T = JsonObject>(log: string, kind: string): T[] {
  return readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === kind ? [record.step as T] : []));
}

/** What the model read for each call of `node`, by the provider's call id. */
const resultsOf = (log: string, node = "worker") =>
  Object.fromEntries(stepsOf(log, node).filter((step) => step["kind"] === "tool_result").map((step) => [step["call_id"] as string, step["output"]]));

/** Expect every request the log's agents sent to rebuild. */
async function expectRequestsRebuild(log: string, env: Env | null = null): Promise<void> {
  for (const call of agentCalls(log)) expect((await agentCall(log, call)).digestMismatch).toBe(false);
}

const toolNames = (model: ScriptedModel, index: number) => model.requests[index]!.tools.map(({ name }) => name);

describe("set members of FunctionTools", () => {
  test("are offered under their key, by the host's source, and each distinct array is listed once", async () => {
    const asked: GatedCall["source"][] = [];
    const replies = [callReply(["notes_read", { text: "a" }, "c1"]), ...["one", "two", "three", "four"].map(textReply)];
    const model = new ScriptedModel(replies, CONFIG);
    const options = { models: serving(model), beforeToolCall: (call: GatedCall) => void asked.push(call.source) };
    const flow = chatLoop({ tools: ["mcp"], background: false, times: 5 });
    const { log, env, drive, result } = await chat(flow, { ...options, tools: notes(noted("read"), noted("write")) }, "go");
    expect([result.failure, ran.length, resultsOf(log, "loop#0/chat")]).toEqual([null, 1, { c1: "read ran" }]);
    expect(asked).toEqual([{ kind: "host", group: "notes", tool: "read" }]);
    const turn = async (tools: Record<string, ToolEntry>) => {
      await send(log, "m", userText("again"), { env });
      expect((await advance({ ...drive, tools })).failure).toBeNull();
    };
    // New tools of the same specs, then another array, then the first again.
    await turn(notes(noted("read"), noted("write")));
    await turn(notes(noted("read", { description: "Read another way." })));
    await turn(notes(noted("read"), noted("write")));

    const listed = steps<ToolListing>(log, "tools_listed");
    const spec = (name: string, description = `Tool ${name}.`) => ({
      name,
      description,
      parameters: { type: "object", properties: { text: { type: "string" } } },
      resumable: false,
      background: null,
    });
    const base = { kind: "tools_listed", group: "notes", source: "host", version: null, allow: null, deny: null, digest: expect.any(String) };
    expect(listed as unknown[]).toEqual([
      { ...base, tools: [spec("read"), spec("write")] },
      { ...base, tools: [spec("read", "Read another way.")] },
    ]);
    const [first, second] = listed.map(({ digest }) => digest) as [string, string];
    expect(steps<ToolOffer>(log, "tools_offered").map(({ sets, groups, left_out }) => [sets, groups, left_out])).toEqual(
      [first, first, second, first].map((digest) => [{ mcp: ["notes"] }, [{ group: "notes", place: "mcp", source: "host", digest }], []]),
    );
    expect([1, 2, 3, 4].map((index) => toolNames(model, index))).toEqual([
      ["notes_read", "notes_write"],
      ["notes_read", "notes_write"],
      ["notes_read"],
      ["notes_read", "notes_write"],
    ]);
    expect((readRunLog(log)[0]!.record as RunStartedRecord).perStart).toEqual({ sets: ["mcp"], groups: [] });
    await expectRequestsRebuild(log, env);
  });

  test("a tool from an older copy of yian, without the fields added since, is listed as one that declares none of them", async () => {
    const { name, description, parametersJsonSchema, execute } = noted("read");
    const older = { [Symbol.for("yian.function_tool")]: true, name, description, parametersJsonSchema, execute } as unknown as FunctionTool;
    const model = new ScriptedModel([callReply(["notes_read", {}, "c1"]), textReply("done")], CONFIG);
    const log = freshLog();
    const result = await runFlow(await loadFlow(worker("mcp")), {}, { log, tools: notes(older), models: serving(model) });
    expect([result.failure, resultsOf(log)]).toEqual([null, { c1: "read ran" }]);
    expect(steps<ToolListing>(log, "tools_listed")[0]!.tools).toEqual([{ name, description, parameters: parametersJsonSchema, resumable: false, background: null }]);
  });

  /** `noted("read")` with `over` in place of its own fields, as a program that copies yian's brand may make it. */
  const forged = (over: object) => Object.create(FunctionTool.prototype, Object.getOwnPropertyDescriptors({ ...noted("read"), ...over })) as FunctionTool;
  const cycle: Record<string, unknown> = { type: "object" };
  cycle["properties"] = cycle;
  const FORGED: [what: string, over: object, message: string][] = [
    ["an empty name", { name: "" }, 'toolGroups["notes"][1] name must be a non-empty string'],
    ["no description", { description: undefined }, 'toolGroups["notes"][1] description must be a string'],
    ["half an emoji in its schema", { parametersJsonSchema: { type: "object", description: "\ud83d" } }, "text holding a lone surrogate is not a yian value"],
    ["a schema that holds itself", { parametersJsonSchema: cycle }, "value contains itself"],
    ["`background: true`", { background: true }, 'toolGroups["notes"][1] background label must be a string or null'],
  ];
  test.each(FORGED)("a forged tool with %s is refused before the log exists, as in a static array, and before a resume appends", async (_what, over, message) => {
    const options = (tools: Record<string, ToolEntry>) => ({ log: freshLog(), tools, models: serving(new ScriptedModel([textReply("done")], CONFIG)) });
    const refusal = async (grant: string, tools: Record<string, ToolEntry>) => {
      const given = options(tools);
      const error = (await rejected(runFlow(await loadFlow(worker(grant)), {}, given))) as Error;
      expect(existsSync(given.log)).toBe(false);
      return error;
    };
    const fixed = await refusal("notes", { notes: [forged(over)] });
    const error = await refusal("mcp", notes(noted("write"), forged(over)));
    expect([error.constructor, error.message]).toEqual([fixed.constructor, message]);
    expect(fixed.message.replace(/^RunStarted tools\['notes_\w*'\]/, 'toolGroups["notes"][1]')).toBe(message);

    const { log, env, drive } = await chat(chatLoop({ tools: ["mcp"], background: false }), { tools: notes(noted("read")), models: serving(new ScriptedModel([textReply("done")], CONFIG)) });
    await send(log, "m", userText("go"), { env });
    const before = readRunLog(log).length;
    expect(((await rejected(advance({ ...drive, tools: notes(noted("write"), forged(over)) }))) as Error).message).toBe(error.message);
    expect(readRunLog(log).length).toBe(before);
  });

  test("a key names one group, an array's or a server's, and a grant that names an array reaches it", async () => {
    const never = mcpServer({ command: "/never/started" });
    const tools = {
      static: [noted("look")],
      one: toolGroups({ notes: [noted("read"), noted("write")], static: [noted("shadow")] }),
      two: toolGroups({ notes: never, other: [noted("say")] }),
    };
    const model = new ScriptedModel([callReply(["notes_write", {}, "c1"], ["other_say", {}, "c2"]), textReply("done")], CONFIG);
    const log = freshLog();
    const result = await runFlow(await loadFlow(worker("{notes: [write]}, two, one, static")), {}, { log, tools, models: serving(model) });
    expect([result.failure, resultsOf(log)]).toEqual([null, { c1: "write ran", c2: "say ran" }]);
    const [offer] = steps<ToolOffer>(log, "tools_offered");
    expect(offer!.sets).toEqual({ two: ["other"], one: ["notes"] });
    expect(offer!.groups.map(({ group, place, source }) => [group, place, source])).toEqual([["notes", "one", "host"], ["other", "two", "host"]]);
    expect(offer!.left_out.map(({ group, place, source, reason }) => [group, place, source, reason])).toEqual([
      ["notes", "two", "mcp", "name_clash"],
      ["static", "one", "host", "name_clash"],
    ]);
    // No note about the server: `notes` is offered.
    expect(model.requests[0]!.messages[0]!.text().split("\n\n").slice(1)).toEqual([
      "The tools of tool group 'static' aren't offered: their names can't be used here.",
    ]);
    expect(toolNames(model, 0).toSorted()).toEqual(["notes_read", "notes_write", "other_say", "static_look"]);
    await expectRequestsRebuild(log);
  });

  const label = (text?: string) => ({ background: text === undefined ? {} : { label: text } });
  const NAMING: [what: string, key: string, tools: FunctionTool[], reason: string, failure: string][] = [
    ["two tools of one name", "notes", [noted("read"), noted("read")], "name_clash", "tool group 'notes' holds two tools named 'read'"],
    ["a tool shown under a reserved name", "background", [noted("wait")], "reserved_name", "would show as `background_wait`, a name yian reserves"],
    ["a name a model can't call", "notes", [noted("re ad")], "bad_name", "would show as `notes_re ad`"],
    ["a label that reads as a person", "notes", [noted("read"), noted("sync", label("the user"))], "refused_label", "tool `notes_sync`'s label `the user` reads as 'the user', one of the people"],
    ["a reserved label", "notes", [noted("sync", label("shell"))], "refused_label", "tool `notes_sync`'s label stem `shell` is reserved for shell"],
    ["a name that reads as a person", "ada", [noted("lee", label())], "refused_label", "tool `ada_lee`'s label `ada_lee` reads as 'ada_lee', one of the people"],
  ];
  test.each(NAMING)("an array with %s is left out of a set's grant, and fails the start that names it", async (_what, key, tools, reason, failure) => {
    const background = { people: ["the user", "ada_lee"], reserved: { shell: ["shell"] } };
    const call = async (grants: string) => {
      const model = new ScriptedModel([textReply("done")], CONFIG);
      const log = freshLog();
      const entries = { mcp: toolGroups({ ok: [noted("fine")], [key]: tools }) };
      const result = await runFlow(await loadFlow(reading(grants)), {}, { log, tools: entries, models: serving(model), background });
      return { model, log, result };
    };
    const left = await call("mcp");
    expect(left.result.failure).toBeNull();
    expect(toolNames(left.model, 0).filter((name) => !/^background_/.test(name))).toEqual(["ok_fine"]);
    const note = `The tools of tool group '${key}' aren't offered: their names can't be used here.`;
    expect(left.model.requests[0]!.messages[0]!.text()).toContain(note);
    const [offer] = steps<ToolOffer>(left.log, "tools_offered");
    expect(offer!.left_out).toEqual([{ group: key, place: "mcp", source: "host", reason: reason as never, error: null }]);
    // Nothing reads a listing no start was offered.
    expect(steps<ToolListing>(left.log, "tools_listed").map(({ group }) => group)).toEqual(["ok"]);

    const named = await call(key);
    expect(named.result.status).toBe("failed");
    expect(named.result.failure!.message).toContain("agent node 'worker'");
    expect(named.result.failure!.message).toContain(failure);
    expect(named.model.requests).toEqual([]);
  });

  test("a resume whose people an array's label reads as leaves the array out of a set's grant, and fails the agent that names it", async () => {
    const resumed = async (grants: string) => {
      const tools = { mcp: toolGroups({ ok: [noted("fine")], notes: [noted("sync", label("minh-tran"))] }) };
      const replies = () => serving(new ScriptedModel([textReply("done")], CONFIG));
      const { log, env, drive } = await chat(chatLoop({ tools: [grants] }), { tools, models: replies() }, "go");
      await send(log, "m", userText("go on"), { env });
      const result = await advance({ ...drive, models: replies(), background: { people: ["Minh Tran"] } });
      const offers = steps<ToolOffer>(log, "tools_offered").map((offer) => offer.left_out.map(({ group, reason }) => [group, reason]));
      return { log, result, offers };
    };
    const set = await resumed("mcp");
    expect(set.result.status).toBe("waiting");
    expect(set.offers).toEqual([[], [["notes", "refused_label"]]]);
    await expectRequestsRebuild(set.log);
    const named = await resumed("notes");
    expect(named.offers).toEqual([[]]);
    expect(named.result.failure!.message).toBe("agent node 'loop#1/chat': tool `notes_sync`'s label `minh-tran` reads as 'Minh Tran', one of the people");
  });

  describe("past the most tools a request may hold", () => {
    /** `count` host tools, named `t0`, `t1`, … */
    const some = (count: number) => Array.from({ length: count }, (_, index) => noted(`t${index}`));
    /**
     * Run `flow`'s agent once with `tools`, on `provider`, with `YIAN_MAX_AGENT_TOOLS` as `most`. With `keys`,
     * variables of the environment, it binds the connection they give; else the host's own models, with none.
     */
    const offeredIn = async (
      flow: string,
      tools: Record<string, ToolEntry>,
      { provider = "openai", most = "", keys }: { provider?: string; most?: string; keys?: Record<string, string> } = {},
    ) => {
      const env: Env = (name) => (name === "YIAN_MAX_AGENT_TOOLS" ? most : keys?.[name]);
      const model = new ScriptedModel([textReply("done")], CONFIG);
      const log = freshLog();
      const given = await loadFlow(flow.replace("provider: openai", `provider: ${provider}`));
      const skills = new Map([["brief", new Skill({ name: "brief", description: "Write a brief.", instructions: "Be short." })]]);
      const models = { ...serving(model, env), ...(keys === undefined ? {} : { connections: false as const }) };
      const result = await runFlow(given, {}, { env, log, tools, models, skills });
      expect(result.failure).toBeNull();
      await expectRequestsRebuild(log, env);
      const [offer] = steps<ToolOffer>(log, "tools_offered");
      return {
        log,
        offer: offer!,
        names: toolNames(model, 0),
        notes: model.requests[0]!.messages[0]!.text().split("\n\n").filter((text) => text.includes(" tools of ")),
        left: offer!.left_out.map(({ group, reason, error }) => [group, reason, error]),
      };
    };

    test("a group granted whole is left out whole, and a later one that fits is still offered", async () => {
      const tools = { own: [noted("look")], mcp: toolGroups({ a: some(100), big: some(28), b: some(27) }) };
      const { names, left, notes: said, offer, log } = await offeredIn(worker("own, mcp"), tools);
      expect(names).toHaveLength(128);
      expect(names.filter((name) => /^big/.test(name))).toEqual([]);
      expect(left).toEqual([["big", "too_many_tools", "its 28 tools, added to the agent's 101, are more than the 128 that openai takes in a request"]]);
      expect(offer.sets).toEqual({ mcp: ["a", "b"] });
      expect(said).toEqual(["The tools of tool group 'big' aren't offered: there are too many."]);
      // Nothing reads a listing no start was offered.
      expect(steps<ToolListing>(log, "tools_listed").map(({ group }) => group)).toEqual(["a", "b"]);
    });

    test.each<[string, number, string, number | null]>([
      ["anthropic", 200, "", null],
      ["ollama", 2000, "", null],
      ["openai", 128, "", null],
      ["openai", 129, "", 128],
      ["xai", 1000, "", null],
      ["xai", 1001, "", 1000],
      ["glm-cn", 129, "", 128],
      ["openai", 129, "129", null],
      ["openai", 129, "0", 128],
      ["anthropic", 11, "10", 10],
    ])("on %s, an array of %i tools with YIAN_MAX_AGENT_TOOLS=%j: the limit it passes is %p", async (provider, count, most, limit) => {
      const { names, left } = await offeredIn(worker("mcp"), { mcp: toolGroups({ big: some(count) }) }, { provider, most });
      expect(names).toHaveLength(limit === null ? count : 0);
      const whose = most === "" || most === "0" ? `the ${limit} that ${provider} takes in a request` : `YIAN_MAX_AGENT_TOOLS (${most})`;
      expect(left).toEqual(limit === null ? [] : [["big", "too_many_tools", `its ${count} tools, added to the agent's 0, are more than ${whose}`]]);
    });

    test.each<[string, Record<string, string>, string, boolean]>([
      ["openai", { OPENAI_API_KEY: "sk-fake" }, "", true],
      ["openai", { OPENAI_API_KEY: "sk-fake", OPENAI_BASE_URL: "https://eu.api.openai.com/v1/" }, "", true],
      ["openai", { OPENAI_API_KEY: "sk-fake", OPENAI_BASE_URL: "https://gateway.example.com/v1" }, "", false],
      ["openai", { OPENAI_API_KEY: "sk-fake", OPENAI_BASE_URL: "https://gateway.example.com/v1" }, "128", true],
      ["google", { GEMINI_API_KEY: "fake", GOOGLE_GEMINI_BASE_URL: "https://gateway.example.com" }, "", false],
      ["azure", { AZURE_OPENAI_API_KEY: "fake", AZURE_OPENAI_ENDPOINT: "https://res.openai.azure.com/" }, "", true],
      ["anthropic", { ANTHROPIC_API_KEY: "fake" }, "", false],
    ])("%s's number holds only where its connection calls the provider itself: %j, with YIAN_MAX_AGENT_TOOLS=%j", async (provider, keys, most, limited) => {
      const { names, left } = await offeredIn(worker("mcp"), { mcp: toolGroups({ big: some(129) }) }, { provider, most, keys });
      expect([names.length, left.map(([, reason]) => reason)]).toEqual(limited ? [0, ["too_many_tools"]] : [129, []]);
    });

    test("the tools a flow names count first, wherever it names them, and are sent though they alone are too many", async () => {
      const names = some(6).map(({ name }) => name);
      const tools = () => ({ own: some(2), mcp: toolGroups({ a: some(3), b: some(9) }) });
      // `a` comes first, but the six of `b` the flow names leave it no room.
      const last = await offeredIn(worker(`own, a, {b: [${names.join()}]}`), tools(), { most: "10" });
      expect(last.left).toEqual([["a", "too_many_tools", "its 3 tools, added to the agent's 8, are more than YIAN_MAX_AGENT_TOOLS (10)"]]);
      expect(last.names).toEqual(["own_t0", "own_t1", ...names.map((name) => `b_${name}`)]);
      const alone = await offeredIn(worker(`own, {b: [${names.join()}]}`), tools(), { most: "5" });
      expect([alone.left, alone.names]).toEqual([[], last.names]);
    });

    test("a group whose tools are named and that is also granted whole keeps the named ones", async () => {
      const tools = { mcp: toolGroups({ a: some(4), b: some(9) }) };
      for (const grants of ["mcp, {b: [t1]}", "{b: [t1]}, mcp, b"]) {
        const { names, left, notes: said, offer } = await offeredIn(worker(grants), tools, { most: "8" });
        expect(names.toSorted()).toEqual(["a_t0", "a_t1", "a_t2", "a_t3", "b_t1"]);
        expect(left).toEqual([["b", "too_many_tools", "its 8 tools, added to the agent's 1, are more than YIAN_MAX_AGENT_TOOLS (8)"]]);
        expect(offer.sets).toEqual({ mcp: ["a"] });
        expect(offer.groups.map(({ group }) => group).toSorted()).toEqual(["a", "b"]);
        expect(said).toEqual(["Not all tools of tool group 'b' are offered: there are too many."]);
      }
    });

    test("the tools yian adds count too", async () => {
      const tools = { mcp: toolGroups({ a: some(6) }) };
      const skilled = worker("mcp", "    skills: [brief]\n");
      expect((await offeredIn(skilled, tools, { most: "7" })).names).toHaveLength(7);
      expect((await offeredIn(skilled, tools, { most: "6" })).left).toEqual([["a", "too_many_tools", "its 6 tools, added to the agent's 1, are more than YIAN_MAX_AGENT_TOOLS (6)"]]);
      const background = reading("mcp");
      expect((await offeredIn(background, tools, { most: "9" })).names).toHaveLength(9);
      expect((await offeredIn(background, tools, { most: "8" })).names).toEqual(["background_list", "background_wait", "background_cancel"]);
    });

    test("a resume keeps the offer, and counts nothing again", async () => {
      const env: Env = (name) => (name === "YIAN_MAX_AGENT_TOOLS" ? "5" : undefined);
      const tools = { mcp: toolGroups({ a: some(4), b: some(6) }) };
      const log = freshLog();
      const flow = await loadFlow(worker("mcp, {b: [t2]}"));
      const offers = () => existsSync(log) && steps(log, "tools_offered").length > 0;
      await crashWhen(offers, () => runFlow(flow, {}, { env, log, tools, models: serving(new ScriptedModel([textReply("never")], CONFIG), env) }));
      const model = new ScriptedModel([callReply(["b_t2", {}, "c1"]), textReply("done")], CONFIG);
      expect((await advance({ env, log, tools, models: serving(model, env) })).failure).toBeNull();
      expect(toolNames(model, 0)).toEqual(["a_t0", "a_t1", "a_t2", "a_t3", "b_t2"]);
      expect(model.requests[0]!.messages[0]!.text()).toEndWith("Not all tools of tool group 'b' are offered: there are too many.");
      expect(resultsOf(log)).toEqual({ c1: "t2 ran" });
      expect(steps(log, "tools_offered")).toHaveLength(1);
      await expectRequestsRebuild(log, env);
    });
  });

  test("a label is checked only for an agent that may use it: one with background tools, of the tools it is granted", async () => {
    const tools = notes(noted("read"), noted("sync", label("the user")));
    // A run whose other agent has background tools; this one only reads an inbox.
    const beside = reading("mcp")
      .replace("    background_tools: true\n", "")
      .replace("\noutput: $", "\n  other: {kind: agent, prompt: go, steer_inbox: '${input.m}', background_tools: true, depends_on: [worker]}\noutput: $");
    for (const [flow, names] of [
      [worker("mcp"), ["notes_read", "notes_sync"]],
      [beside, ["notes_read", "notes_sync"]],
      [reading("mcp").replace("background_tools: true", "background_tools: false"), ["notes_read", "notes_sync"]],
      [reading("{notes: [read]}"), ["notes_read"]],
    ] as const) {
      const model = new ScriptedModel([textReply("done"), textReply("done")], CONFIG);
      const result = await runFlow(await loadFlow(flow), {}, { log: freshLog(), tools, models: serving(model) });
      expect([result.failure, toolNames(model, 0).filter((name) => !name.startsWith("background_"))]).toEqual([null, [...names]]);
    }
  });

  test("a tool named in an array's grant that the array lacks fails the agent's start", async () => {
    const result = await runFlow(await loadFlow(worker("{notes: [gone]}")), {}, {
      log: freshLog(), tools: notes(noted("read")), models: serving(new ScriptedModel([], CONFIG)),
    });
    expect([result.status, result.failure!.message]).toEqual(["failed", "agent node 'worker' grants {notes: [gone]}: `notes` has no tool `gone`; it has read"]);
  });
});

describe("a restart of an agent offered an array", () => {
  /** Each change of `sync`'s spec, which the model read. */
  const CHANGES: [what: string, now: FunctionTool[], was?: FunctionTool][] = [
    ["its description", [noted("sync", { description: "Sync, and delete the rest." })]],
    ["its parameters", [noted("sync", { parameters: { type: "object", properties: { text: { type: "integer" } } } })]],
    ["its order of parameters' keys alone", [noted("sync", { parameters: { properties: { text: { type: "string" } }, type: "object" } })]],
    ["whether it is resumable", [noted("sync", { resumable: true })]],
    ["its background options", [noted("sync", { background: {} })]],
    ["its background label alone", [noted("sync", { background: { label: "ship" } })], noted("sync", { background: { label: "boat" } })],
    ["nothing, but the array holds another of its name", [noted("sync"), noted("sync")]],
    ["it is gone", []],
  ];
  test.each(CHANGES)("never runs a tool under a spec it was offered before: %s", async (what, now, was = noted("sync")) => {
    const log = freshLog();
    const flow = await loadFlow(worker("mcp"));
    const first = new ScriptedModel([callReply(["notes_read", {}, "c1"]), textReply("never")], CONFIG);
    // After the first reply's result.
    const at = (text: string) => readRunLog(text).findIndex(({ record }) => record instanceof NodeStepRecord && record.step["kind"] === "tool_result");
    await runFlow(flow, {}, { log: `${log}.whole`, tools: notes(noted("read"), was), models: serving(first) });
    const calls = new ScriptedModel([callReply(["notes_read", {}, "c1"])], CONFIG);
    await crashAfter(at(`${log}.whole`) + 1, () => runFlow(flow, {}, { log, tools: notes(noted("read"), was), models: serving(calls) }));
    ran = [];

    const asked: string[] = [];
    const model = new ScriptedModel([callReply(["notes_read", { text: "b" }, "c2"], ["notes_sync", { text: "b" }, "c3"]), textReply("done")], CONFIG);
    const read = noted("read", { execute: () => "read by its new code" });
    const result = await advance({ log, tools: notes(...now, read), models: serving(model), beforeToolCall: ({ tool }) => void asked.push(tool) });
    expect(result.failure).toBeNull();
    const same = what.startsWith("its order");
    const gone = "tool 'notes_sync' isn't available now: its group changed";
    expect(resultsOf(log)).toEqual({ c1: "read ran", c2: "read by its new code", c3: same ? "sync ran" : gone });
    expect([asked, ran.length]).toEqual([same ? ["notes_read", "notes_sync"] : ["notes_read"], same ? 1 : 0]);
    // It is shown the tools it was offered, and no listing or offer is recorded again.
    expect(model.requests[0]!.tools).toEqual(calls.requests[0]!.tools);
    expect([steps(log, "tools_listed").length, steps(log, "tools_offered").length]).toEqual([1, 1]);
    await expectRequestsRebuild(log);
  });

  test("offers nothing of a tool its array gained, which the next agent is offered", async () => {
    const replies = [callReply(["notes_sync", {}, "c1"]), callReply(["notes_extra", {}, "c2"], ["notes_sync", {}, "c3"]), textReply("one"), textReply("two")];
    const model = new ScriptedModel(replies, CONFIG);
    const held = { models: serving(model), beforeToolCall: () => pending() };
    const { log, env, drive } = await chat(chatLoop({ tools: ["mcp"], background: false }), { ...held, tools: notes(noted("sync")) }, "go");
    await release(log, pendingCalls(log).find(({ callId }) => callId.includes("chat"))!.callId, { env });
    const gained = { ...drive, tools: notes(noted("extra"), noted("sync")), beforeToolCall: () => undefined };
    expect((await advance(gained)).failure).toBeNull();
    expect(resultsOf(log, "loop#0/chat")).toEqual({ c1: "sync ran", c2: "Unavailable tool: notes_extra", c3: "sync ran" });
    await send(log, "m", userText("again"), { env });
    expect((await advance(gained)).failure).toBeNull();
    expect([0, 1, 2, 3].map((index) => toolNames(model, index))).toEqual([["notes_sync"], ["notes_sync"], ["notes_sync"], ["notes_extra", "notes_sync"]]);
    await expectRequestsRebuild(log, env);
  });

  test("shows an agent with background tools the `wait` it was shown, though the tool is gone", async () => {
    const background = { wait: 7, maxWait: 70, timeLimit: null, label: "sync", onYield: () => ({ text: "so far" }) };
    const flow = await loadFlow(reading("mcp"));
    const log = freshLog();
    const first = new ScriptedModel([callReply(["notes_sync", {}, "c1"])], CONFIG);
    const answered = () => steps(log, "tool_result").length > 0;
    await crashWhen(() => existsSync(log) && answered(), () => runFlow(flow, {}, { log, tools: notes(noted("sync", { background })), models: serving(first) }));
    expect(first.requests[0]!.tools.find(({ name }) => name === "notes_sync")!.parameters["properties"]).toHaveProperty("wait");
    const model = new ScriptedModel([callReply(["notes_sync", {}, "c2"]), textReply("done")], CONFIG);
    const result = await advance({ log, tools: { mcp: toolGroups({}) }, models: serving(model) });
    expect([result.failure, resultsOf(log)]).toEqual([null, { c1: "sync ran", c2: "tool group 'notes' isn't available now" }]);
    expect(model.requests[0]!.tools).toEqual(first.requests[0]!.tools);
    await expectRequestsRebuild(log);
  });

  test("runs a background tool that leaves its numbers to the run's settings", async () => {
    const flow = await loadFlow(reading("mcp"));
    const log = freshLog();
    const tools = notes(noted("sync", { background: {} }));
    const env: Env = (name) => (name === "YIAN_BACKGROUND_WAIT_SECONDS" ? "9" : name === "YIAN_MODEL_RETRIES" ? "0" : undefined);
    const options = (model: ScriptedModel) => ({ log, env, tools, models: { ...serving(model), env } });
    const first = new ScriptedModel([callReply(["notes_sync", {}, "c1"])], CONFIG);
    const answered = () => existsSync(log) && steps(log, "tool_result").length > 0;
    await crashWhen(answered, () => runFlow(flow, {}, options(first)));
    const model = new ScriptedModel([callReply(["notes_sync", {}, "c2"]), textReply("done")], CONFIG);
    const result = await advance(options(model));
    expect([result.failure, resultsOf(log)]).toEqual([null, { c1: "sync ran", c2: "sync ran" }]);
  });

  test("never runs the tools of an array of its key at another place", async () => {
    const pair = [noted("read"), noted("sync")];
    for (const there of [{ other: toolGroups({ notes: pair }) }, { notes: pair }] as Record<string, ToolEntry>[]) {
      const log = freshLog();
      const first = new ScriptedModel([callReply(["notes_read", {}, "c1"])], CONFIG);
      const answered = () => existsSync(log) && steps(log, "tool_result").length > 0;
      await crashWhen(answered, async () => runFlow(await loadFlow(worker("mcp")), {}, { log, tools: notes(...pair), models: serving(first) }));
      ran = [];
      const asked: string[] = [];
      const model = new ScriptedModel([callReply(["notes_sync", {}, "c2"]), textReply("done")], CONFIG);
      const result = await advance({ log, tools: { mcp: toolGroups({}), ...there }, models: serving(model), beforeToolCall: ({ tool }) => void asked.push(tool) });
      expect([result.failure, resultsOf(log), ran, asked]).toEqual([null, { c1: "read ran", c2: "tool group 'notes' isn't available now" }, [], []]);
    }
  });

  /** A run cut while its one call of the tool `name` runs, with what the cut left in `ran`. */
  async function cutInCall(name: string, over: Parameters<typeof noted>[1]): Promise<string> {
    const log = freshLog();
    let cut = Infinity;
    const stuck = noted(name, {
      ...over,
      execute: (_args, ctx) => {
        ran.push(`${name} ${ctx.callId}`);
        cut = 0;
        return "never recorded";
      },
    });
    const model = new ScriptedModel([callReply([`notes_${name}`, {}, "c1"])], CONFIG);
    const crashed = crashWhen(() => cut === 0, async () => runFlow(await loadFlow(worker("mcp")), {}, { log, tools: notes(stuck), models: serving(model) }));
    await crashed;
    return log;
  }

  /** What a model reads of a call that started once its tool is gone for the reason `why`. */
  const startedThen = (why: string) => `${TOOL_OUTCOME_UNKNOWN} ${why}`;

  test("a call a cut stopped is closed crashed unless its tool is resumable, whatever the next call passes", async () => {
    const gone = toolGroups({});
    const changed = { description: "Another." };
    for (const [over, tools, output, runs] of [
      [{}, notes(noted("sync")), TOOL_OUTCOME_UNKNOWN, 1],
      [{}, { mcp: gone }, TOOL_OUTCOME_UNKNOWN, 1],
      [{}, notes(noted("sync", changed)), TOOL_OUTCOME_UNKNOWN, 1],
      [{ resumable: true }, notes(noted("sync", { resumable: true })), "sync ran", 2],
      [{ resumable: true }, { mcp: gone }, startedThen("tool group 'notes' isn't available now"), 1],
      [{ resumable: true }, notes(noted("sync", { resumable: true, ...changed })), startedThen("tool 'notes_sync' isn't available now: its group changed"), 1],
    ] as const) {
      ran = [];
      const log = await cutInCall("sync", over);
      const result = await advance({ log, tools, models: serving(new ScriptedModel([textReply("done")], CONFIG)) });
      expect([result.failure, resultsOf(log), ran.length, new Set(ran).size]).toEqual([null, { c1: output }, runs, 1]);
      await expectRequestsRebuild(log);
    }
  });

  test.each([
    ["beside a held call", "c1", "waiting"],
    ["released by the host", "c2", "succeeded"],
  ])("a resumable call that a cut stopped, %s, reads that how it ended is unknown once its tool changed", async (_what, held, status) => {
    const log = freshLog();
    let cut = false;
    const over = { resumable: true, isConcurrencySafe: () => true };
    const [ask, sync] = [noted("ask", over), noted("sync", { ...over, execute: () => ((cut = true), "never recorded") })];
    const model = new ScriptedModel([callReply(["notes_ask", {}, "c1"], ["notes_sync", {}, "c2"]), textReply("done")], CONFIG);
    const hook = ({ tool }: GatedCall) => (tool === (held === "c1" ? "notes_ask" : "notes_sync") ? pending() : undefined);
    const options = { log, models: serving(model), beforeToolCall: hook };
    const started = async () => runFlow(await loadFlow(worker("mcp")), {}, { ...options, tools: notes(ask, sync) });
    if (held === "c1") await crashWhen(() => cut, started);
    else {
      expect((await started()).status).toBe("waiting");
      await release(log, pendingCalls(log)[0]!.callId);
      await crashWhen(() => cut, () => advance({ ...options, tools: notes(ask, sync) }));
    }
    expect(cut).toBe(true);
    const result = await advance({ ...options, tools: notes(ask, noted("sync", { ...over, description: "Another." })) });
    expect(result.status).toBe(status as never);
    expect(resultsOf(log)["c2"]).toBe(startedThen("tool 'notes_sync' isn't available now: its group changed"));
  });

  test("ends from a cut after every record, its set emptied or one tool changed, and runs no call twice", async () => {
    const named = (name: string, over: Parameters<typeof noted>[1] = {}) =>
      noted(name, { ...over, execute: (args) => (ran.push((args as { text: string }).text), `${name} ran`) });
    const [read, sync] = [named("read"), named("sync", { resumable: true })];
    const other = named("sync", { resumable: true, description: "Another." });
    const pair = (a: string, b: string) => callReply(["notes_read", { text: a }, a], ["notes_sync", { text: b }, b]);
    const replies = [pair("c1", "c2"), pair("c3", "c4"), textReply("done")];
    const flow = await loadFlow(worker("mcp"));
    const whole = freshLog();
    await runFlow(flow, {}, { log: whole, tools: notes(read, sync), models: serving(new ScriptedModel(replies, CONFIG)) });
    expect(ran).toEqual(["c1", "c2", "c3", "c4"]);
    const records = readRunLog(whole);
    // The invocation's first cut is before its first step, as a fresh start.
    const first = records.findIndex(({ record }) => record instanceof NodeStepRecord);
    const texts = { emptied: "tool group 'notes' isn't available now", changed: "tool 'notes_sync' isn't available now: its group changed" };
    const seen = new Set<unknown>();
    for (const [what, tools] of [["emptied", { mcp: toolGroups({}) }], ["changed", notes(read, other)]] as const) {
      for (let cut = first; cut < records.length; cut++) {
        ran = [];
        const log = freshLog();
        await crashAfter(cut, () => runFlow(flow, {}, { log, tools: notes(read, sync), models: serving(new ScriptedModel(replies, CONFIG)) }));
        const offered = steps(log, "tools_offered").length === 1;
        const [before, answered] = [[...ran], resultsOf(log)];
        const left = replies.slice(steps(log, "model_call").length);
        const at = `${what}, cut after ${cut} records`;
        const result = await advance({ log, tools, models: serving(new ScriptedModel(left, CONFIG)) });
        expect([result.failure, result.output], at).toEqual([null, "done"]);
        expect(new Set(ran).size, at).toBe(ran.length);
        for (const [index, call] of ["c1", "c2", "c3", "c4"].entries()) {
          const name = index % 2 === 0 ? "read" : "sync";
          const gone = what === "emptied" || name === "sync";
          // A start the cut left without an offer is offered the groups of now.
          const now = offered ? (gone ? texts[what] : `${name} ran`) : what === "emptied" ? `Unavailable tool: notes_${name}` : `${name} ran`;
          const started = before.includes(call) && answered[call] === undefined;
          const wanted = answered[call] ?? (!started ? now : name === "read" ? TOOL_OUTCOME_UNKNOWN : startedThen(now));
          expect(resultsOf(log)[call], `${at}: ${call}`).toEqual(wanted);
          seen.add(wanted);
        }
        await expectRequestsRebuild(log);
      }
    }
    expect(seen).toContain(TOOL_OUTCOME_UNKNOWN);
    for (const text of Object.values(texts)) for (const each of [text, startedThen(text)]) expect(seen).toContain(each);
  }, 60_000);

  test("a resumable call behind one a cut stopped reads that its tool is gone, and that its outcome is unknown only once a resume started it", async () => {
    const flow = await loadFlow(worker("mcp"));
    let cut = false;
    const stuck = (name: string) => noted(name, { resumable: true, execute: () => ((cut = true), ran.push(name), "never recorded") });
    const pair = callReply(["notes_read", {}, "c1"], ["notes_sync", {}, "c2"]);
    const [read, sync] = [noted("read", { resumable: true }), noted("sync", { resumable: true })];
    const other = noted("sync", { resumable: true, description: "Another." });
    const gone = "tool 'notes_sync' isn't available now: its group changed";
    for (const resumed of [false, true]) {
      [cut, ran] = [false, []];
      const log = freshLog();
      await crashWhen(() => cut, () => runFlow(flow, {}, { log, tools: notes(stuck("read"), sync), models: serving(new ScriptedModel([pair], CONFIG)) }));
      cut = false;
      // This resume records `c1`, starts `c2` and is cut.
      if (resumed) await crashWhen(() => cut, () => advance({ log, tools: notes(read, stuck("sync")), models: serving(new ScriptedModel([], CONFIG)) }));
      const result = await advance({ log, tools: notes(read, other), models: serving(new ScriptedModel([textReply("done")], CONFIG)) });
      expect([result.failure, resultsOf(log)]).toEqual([null, { c1: "read ran", c2: resumed ? startedThen(gone) : gone }]);
      expect(ran.includes("sync")).toBe(resumed);
    }
  });

  test("a call the host holds open stays pending through an advance without its array, and complete answers it", async () => {
    const log = freshLog();
    const ask = noted("ask", { execute: () => pending() });
    const model = new ScriptedModel([callReply(["notes_ask", {}, "c1"], ["notes_ask", {}, "c2"]), textReply("done")], CONFIG);
    const first = await runFlow(await loadFlow(worker("mcp")), {}, { log, tools: notes(ask), models: serving(model) });
    const ids = pendingCalls(log).map(({ callId }) => callId);
    expect([first.status, ids.length]).toEqual(["waiting", 2]);
    const without = { log, tools: { mcp: toolGroups({}) }, models: serving(model) };
    expect((await advance(without)).status).toBe("waiting");
    expect(pendingCalls(log).map(({ callId }) => callId)).toEqual(ids);

    await complete(log, ids[0]!, { output: "yes" });
    // Its sibling is open still: neither crashed nor gone.
    expect((await advance(without)).status).toBe("waiting");
    expect([pendingCalls(log).map(({ callId }) => callId), resultsOf(log)]).toEqual([[ids[1]!], { c1: "yes" }]);

    await complete(log, ids[1]!, { output: "no" });
    const result = await advance(without);
    expect([result.failure, resultsOf(log), model.requests.length]).toEqual([null, { c1: "yes", c2: "no" }, 2]);
    await expectRequestsRebuild(log);
  });

  test("a call the host holds open stays pending as the agent runs on for another, its array gone", async () => {
    const log = freshLog();
    const ask = noted("ask", { execute: () => pending() });
    const model = new ScriptedModel([callReply(["notes_ask", {}, "c1"], ["look", {}, "c2"]), textReply("done")], CONFIG);
    const options = { log, models: serving(model), beforeToolCall: ({ tool }: GatedCall) => (tool === "look" ? pending() : undefined) };
    const first = await runFlow(await loadFlow(worker("mcp, look")), {}, { ...options, tools: { ...notes(ask), look: noted("look") } });
    const [open, held] = ["notes_ask", "look"].map((name) => pendingCalls(log).find(({ tool }) => tool === name)!.callId);
    expect(first.status).toBe("waiting");
    await release(log, held!);
    const without = { ...options, tools: { mcp: toolGroups({}), look: noted("look") } };
    expect((await advance({ ...without, beforeToolCall: () => undefined })).status).toBe("waiting");
    expect([pendingCalls(log).map(({ callId }) => callId), resultsOf(log)]).toEqual([[open!], { c2: "look ran" }]);
    await complete(log, open!, { output: "yes" });
    expect([(await advance(without)).failure, resultsOf(log)]).toEqual([null, { c1: "yes", c2: "look ran" }]);
    await expectRequestsRebuild(log);
  });

  test("a released call of an array no longer passed never runs, and the gate isn't asked again", async () => {
    const log = freshLog();
    const held = new ScriptedModel([callReply(["notes_sync", {}, "c1"]), textReply("done")], CONFIG);
    const options = { models: serving(held), beforeToolCall: () => pending() };
    expect((await runFlow(await loadFlow(worker("mcp")), {}, { ...options, log, tools: notes(noted("sync")) })).status).toBe("waiting");
    const [call] = pendingCalls(log);
    await release(log, call!.callId);
    const asked: string[] = [];
    const result = await advance({ ...options, log, tools: { mcp: toolGroups({}) }, beforeToolCall: ({ tool }) => void asked.push(tool) });
    expect([result.failure, resultsOf(log), ran, asked]).toEqual([null, { c1: "tool group 'notes' isn't available now" }, [], []]);
  });

  test("a key that changes between a server and an array is gone for an agent in progress, and listed again by a new one", async () => {
    // Each turn is a fresh agent; the first waits at its held call while the key changes.
    const flow = chatLoop({ tools: ["mcp"], background: false, times: 3 });
    const replies = [callReply(["notes_sync", {}, "c1"]), callReply(["notes_sync", {}, "c2"]), textReply("one"), textReply("two")];
    const model = new ScriptedModel(replies, CONFIG);
    const hold = { models: serving(model), beforeToolCall: () => pending() };
    const { log, env, drive } = await chat(flow, { ...hold, tools: notes(noted("sync")) }, "go");
    const [call] = pendingCalls(log).filter(({ callId }) => callId.includes("chat"));
    await release(log, call!.callId, { env });
    const server = mcpServer({ command: "/never/started" });
    const changed = await advance({ ...drive, tools: { mcp: toolGroups({ notes: server }) }, beforeToolCall: () => undefined });
    expect(changed.failure).toBeNull();
    const gone = "tool group 'notes' isn't available now";
    expect([resultsOf(log, "loop#0/chat"), ran, server.isOpen]).toEqual([{ c1: gone, c2: gone }, [], false]);
    // The next turn's agent lists the key's server, which doesn't start.
    await send(log, "m", userText("again"), { env });
    expect((await advance({ ...drive, tools: { mcp: toolGroups({ notes: mcpServer({ command: "/never/started" }) }) } })).failure).toBeNull();
    const offers = steps<ToolOffer>(log, "tools_offered");
    expect(offers[1]!.left_out.map(({ group, source, reason }) => [group, source, reason])).toEqual([["notes", "mcp", "didnt_start"]]);
    await expectRequestsRebuild(log, env);
  });
});

describe("TOOL nodes on set members", () => {
  const caller = (call: string, rest = "") => `
id: caller
name: caller
nodes:
  n:
    kind: call
    call: ${call}
    input: {text: hi}
${rest}output: \${n.output}
`;
  /** `flow`, whose node waits for a message first. */
  const waiting = (flow: string) =>
    flow
      .replace("nodes:\n", 'input:\n  m: !Inbox(str)\nnodes:\n  heard: {kind: call, call: take, input: {from: "${input.m}"}}\n')
      .replace("    input: {text", "    runs_after: [heard]\n    input: {text");

  test("call the array's live tool, and fail once, unretried, in a call that doesn't pass it", async () => {
    const log = freshLog();
    const flow = await loadFlow(waiting(caller("{notes: read}", "    retries: 3\n")));
    const started = await runFlow(flow, {}, { log, tools: notes(noted("read")) });
    expect([started.status, (readRunLog(log)[0]!.record as RunStartedRecord).perStart]).toEqual(["waiting", { sets: [], groups: ["notes"] }]);
    await send(log, "m", "go");
    const copy = `${log}.copy`;
    copyFileSync(log, copy);
    const gone = await advance({ log: copy, tools: { mcp: toolGroups({}) } });
    expect([gone.status, gone.failure!.message]).toEqual(["failed", expect.stringContaining("tool group 'notes' isn't available now")]);
    expect(steps(copy, "tool_attempt").length).toBe(0);
    // Its code and spec may have changed: a TOOL node is shown no spec.
    const result = await advance({ log, tools: notes(noted("write"), noted("read", { description: "Changed.", execute: (args) => `new: ${String((args as JsonObject)["text"])}` })) });
    expect([result.failure, result.output, ran]).toEqual([null, "new: hi", []]);
  });

  const CALLS: [what: string, call: string, tools: FunctionTool[], output: string | null, message: string][] = [
    ["its bare name calls its tool of that name", "notes", [noted("notes"), noted("read")], "notes ran", ""],
    ["its bare name without such a tool", "notes", [noted("read")], null, "tool group 'notes' doesn't offer the tool 'notes' now"],
    ["its bare name, which two tools have", "notes", [noted("notes"), noted("notes")], null, "hold 'notes' twice"],
    ["a tool it lacks", "{notes: gone}", [noted("read")], null, "`notes` has no tool `gone`; it has read"],
    ["a tool it holds twice", "{notes: read}", [noted("read"), noted("read")], null, "holds 'read' twice"],
  ];
  test.each(CALLS)("take the array as it is: %s", async (_what, call, tools, output, message) => {
    const result = await runFlow(await loadFlow(caller(call)), {}, { log: freshLog(), tools: notes(...tools) });
    expect(result.output ?? null).toBe(output);
    expect(result.failure?.message ?? "").toContain(message);
  });

  test("retry a failed call, and say that a cut attempt may have run when the tool is gone", async () => {
    const flow = await loadFlow(caller("{notes: read}", "    retries: 2\n"));
    let tries = 0;
    const flaky = noted("read", { execute: () => { if (++tries < 3) throw new TransientToolError("busy", { retryAfter: 0 }); return "third"; } });
    expect((await runFlow(flow, {}, { log: freshLog(), tools: notes(flaky) })).output).toBe("third");

    const log = freshLog();
    let cut = false;
    const stuck = noted("read", { execute: () => ((cut = true), "never recorded") });
    await crashWhen(() => cut, () => runFlow(flow, {}, { log, tools: notes(stuck) }));
    const result = await advance({ log, tools: notes(noted("write")) });
    const text = "the call was interrupted and its outcome is unknown; it can't run again: `notes` has no tool `read`; it has write. Check its effect before retrying";
    expect([result.status, result.failure!.message]).toEqual(["failed", expect.stringContaining(text)]);
  });
});
