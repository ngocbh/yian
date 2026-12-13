/**
 * Call-time `llm_config` agents: the layers each one gets as its base, applying the resolved
 * values, and what run start knows of the connection each one requests.
 */

import { expect, test } from "bun:test";

import {
  applyEffectiveLlmMap,
  knownCallTimeRequests,
  type RunLLM,
  resolveRunLlm,
} from "../../src/compile/llm_cascade.ts";
import { flowFingerprint } from "../../src/compile/manifest.ts";
import { type CompiledFlow, copyGraph } from "../../src/compile/model.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";

import { savedView } from "../helpers/views.ts";

const ROOT = `id: f
name: f
llm_config: {provider: openai, openai: {temperature: 0.5}}
nodes:
  pick: {kind: agent, prompt: Pick., output: !str, llm_config: {model: pick-model}}
  chat: {kind: agent, prompt: Go., llm_config: {model: '\${pick.output}'}}
  solo:
    kind: agent
    prompt: Go.
    llm_config: {inherit: false, provider: anthropic, model: '\${pick.output}'}
output: \${chat.output}
`;

const NESTED = `id: f
name: f
llm_config: {provider: anthropic}
defs:
  child:
    input: {m: !str }
    llm_config: {anthropic: {temperature: 0.3}}
    nodes:
      a: {kind: agent, prompt: Go., llm_config: {model: '\${input.m}'}}
      b: {kind: agent, prompt: Go., llm_config: {model: b-model}}
    output: \${a.output}
nodes:
  c: {kind: call, call: child, input: {m: x}}
output: \${c.output}
`;

/** Load `text`; resolve a private copy of it under the host layer `host`. */
async function resolved(
  text: string,
  host: Record<string, unknown> = {},
): Promise<[flow: CompiledFlow, privateFlow: CompiledFlow, runLlm: RunLLM]> {
  const flow = (await loadFlow(text)).compiled;
  const privateFlow = copyGraph(flow);
  return [flow, privateFlow, resolveRunLlm(privateFlow, { ...host }, { view: savedView({ openai: "default-model" }) })];
}

/** Return the AGENT at static path `path` (callsite ids, then the node id, joined with `/`). */
function agentAt(flow: CompiledFlow, path: string): AgentNode {
  const parts = path.split("/");
  let current = flow;
  for (const callsite of parts.slice(0, -1)) {
    current = (current.nodes.get(callsite) as unknown as { child: CompiledFlow }).child;
  }
  return current.nodes.get(parts.at(-1)!) as AgentNode;
}

/** Return the child flow the node `callsite` of `flow` calls. */
const childOf = (flow: CompiledFlow, callsite: string) =>
  (flow.nodes.get(callsite) as unknown as { child: CompiledFlow }).child;

/** Return the error `run` throws, failing the test when it returns. */
function thrown(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected an error");
}

/** Expect `run` to throw an error of class `kind` whose message matches `pattern`. */
function expectThrow(run: () => unknown, kind: typeof RangeError | typeof TypeError, pattern: RegExp | string): void {
  const error = thrown(run);
  expect(error).toBeInstanceOf(kind);
  if (typeof pattern === "string") expect(error.message).toContain(pattern);
  else expect(error.message).toMatch(pattern);
}

test("a root call-time agent gets the host layer as its base", async () => {
  const [, , runLlm] = await resolved(ROOT, { model: "host-model" });
  expect(Object.keys(runLlm.effective)).toEqual(["pick"]);
  // The run's flow layer rides in the agent's own reserved binding, not in its base.
  expect(runLlm.callTime).toEqual({ chat: { model: "host-model" }, solo: {} });
});

test("a nested call-time agent gets the outer layers without its own flow layer", async () => {
  const [, , runLlm] = await resolved(NESTED, { model: "host-model" });
  expect(Object.keys(runLlm.effective)).toEqual(["c/b"]);
  expect(runLlm.callTime).toEqual({ "c/a": { provider: "anthropic", model: "host-model" } });
});

test("apply sets each call-time agent and leaves it unresolved", async () => {
  const [, , runLlm] = await resolved(NESTED, { model: "host-model" });
  const fresh = copyGraph((await loadFlow(NESTED)).compiled);
  applyEffectiveLlmMap(fresh, runLlm.effective, runLlm.callTime);
  const a = agentAt(fresh, "c/a");
  const b = agentAt(fresh, "c/b");
  expect(a.callTime!.path).toBe("c/a");
  expect(a.callTime!.base).toEqual({ provider: "anthropic", model: "host-model" });
  // Its own layers, which name the field at fault when its connection refuses one.
  expect(a.callTime!.template as unknown).toBe(childOf(fresh, "c").wiring.get("a")!.get("__llm_config"));
  expect(a.llmConfig).toBeNull();
  expect(b.callTime).toBeNull();
  expect(b.llmConfig).toEqual(runLlm.effective["c/b"]!);
  // Each node holds its own copy.
  (a.callTime!.base as Record<string, unknown>)["model"] = "changed";
  expect(runLlm.callTime["c/a"]!["model"]).toBe("host-model");
});

test("the two maps must cover every agent once", async () => {
  const [flow, , runLlm] = await resolved(ROOT);
  const { effective, callTime } = runLlm;
  const withoutChat = Object.fromEntries(Object.entries(callTime).filter(([key]) => key !== "chat"));
  expectThrow(
    () => applyEffectiveLlmMap(copyGraph(flow), effective, withoutChat),
    RangeError,
    'missing paths: ["chat"]',
  );
  expectThrow(() => applyEffectiveLlmMap(copyGraph(flow), effective), RangeError, 'missing paths: ["chat","solo"]');
  expectThrow(
    () => applyEffectiveLlmMap(copyGraph(flow), effective, { ...callTime, ghost: {} }),
    RangeError,
    'extra paths: ["ghost"]',
  );
  const overlap = { ...effective, chat: effective["pick"]! };
  expectThrow(
    () => applyEffectiveLlmMap(copyGraph(flow), overlap, callTime),
    RangeError,
    'in both maps: ["chat"]',
  );
});

test("a call-time path must name an agent with llm_config values", async () => {
  const [flow, , runLlm] = await resolved(ROOT);
  const effective = Object.fromEntries(Object.entries(runLlm.effective).filter(([key]) => key !== "pick"));
  expectThrow(
    () => applyEffectiveLlmMap(copyGraph(flow), effective, { ...runLlm.callTime, pick: {} }),
    RangeError,
    /'pick'.*no llm_config value/,
  );
});

test("a call-time base must be a valid layer", async () => {
  const [flow, , runLlm] = await resolved(ROOT);
  const apply = (chat: unknown) => () =>
    applyEffectiveLlmMap(copyGraph(flow), runLlm.effective, { ...runLlm.callTime, chat });
  expectThrow(apply("x"), TypeError, "'chat' must be a dict");
  expectThrow(apply({ bogus: 1n }), RangeError, /'chat'.*unknown field/);
  expectThrow(apply({ provider: "openai", api_key: "k" }), RangeError, /'chat'.*api_key/);
});

test("the fingerprint ignores the call-time attributes", async () => {
  const [flow, privateFlow, runLlm] = await resolved(ROOT);
  const before = flowFingerprint(flow);
  applyEffectiveLlmMap(privateFlow, runLlm.effective, runLlm.callTime);
  expect(agentAt(privateFlow, "chat").callTime).not.toBeNull();
  expect(agentAt(flow, "chat").callTime).toBeNull();
  expect(flowFingerprint(privateFlow)).toBe(before);
});

const LITERAL_PROVIDERS = `id: f
name: f
llm_config: {provider: google}
nodes:
  pick: {kind: agent, prompt: Pick., output: !str, llm_config: {model: pick-model}}
  chat: {kind: agent, prompt: Go., llm_config: {provider: anthropic, model: '\${pick.output}'}}
  flowed: {kind: agent, prompt: Go., llm_config: {model: '\${pick.output}'}}
  named: {kind: agent, prompt: Go., llm_config: {connection: work, model: '\${pick.output}'}}
  solo:
    kind: agent
    prompt: Go.
    llm_config: {inherit: false, model: '\${pick.output}'}
output: \${chat.output}
`;

/** Return what run start knows each call-time agent of `text` requests, over the host layer `host`. */
async function known(text: string, host: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
  const [, privateFlow, runLlm] = await resolved(text, host);
  return knownCallTimeRequests(privateFlow, runLlm.callTime);
}

test("run start knows the request of an agent whose layers name it in literals", async () => {
  expect(await known(LITERAL_PROVIDERS, { model: "host-model" })).toEqual({
    chat: { connection: null, provider: "anthropic" },
    flowed: { connection: null, provider: "google" },
    // The provider under it is another connection's.
    named: { connection: "work", provider: null },
    // The overall default, whichever that is when it starts.
    solo: { connection: null, provider: null },
  });
  // Without a layer of its flow, the host's decides; its connection isn't `solo`'s.
  expect(await known(LITERAL_PROVIDERS.replace("llm_config: {provider: google}\n", ""), { connection: "openai" })).toMatchObject({
    flowed: { connection: "openai", provider: null },
    solo: { connection: null, provider: null },
  });
});

test.each([
  ["a provider", "{provider: !str '${pick.output.p}', model: m}"],
  ["a connection", "{connection: !str '${pick.output.c}', model: m}"],
  ["a whole record", "'${pick.output}'"],
])("%s from a value isn't known", async (_, layer) => {
  const text = `id: f
name: f
nodes:
  pick: {kind: code, output: !object, code: "return {}"}
  chat: {kind: agent, prompt: Go., llm_config: ${layer}}
output: \${chat.output}
`;
  expect(await known(text)).toEqual({});
});

test("a nullable provider value above a literal is not known", async () => {
  const text = `id: f
name: f
input: {p: !Optional(str) }
llm_config: {provider: anthropic}
defs:
  child:
    input: {p: !Optional(str) }
    nodes:
      a: {kind: agent, prompt: Go., llm_config: {provider: '\${input.p}', model: m}}
    output: \${a.output}
nodes:
  c: {kind: call, call: child, input: {p: '\${input.p}'}}
output: \${c.output}
`;
  expect(await known(text)).toEqual({});
});

test("a recorded call-time map must be a record", async () => {
  const [flow, , runLlm] = await resolved(ROOT);
  expectThrow(() => applyEffectiveLlmMap(copyGraph(flow), runLlm.effective, [runLlm.callTime]), TypeError, "must be");
});
