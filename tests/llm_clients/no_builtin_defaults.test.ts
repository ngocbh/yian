/**
 * No built-in provider or model: each layer wins over lower ones, and a run without a model fails
 * naming what is missing.
 */

import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, expect, test } from "bun:test";

import { resolveRunLlm } from "../../src/compile/llm_cascade.ts";
import { copyGraph } from "../../src/compile/model.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { connectionView, resolveModelConfig } from "../../src/llm_clients/connection.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { type RunFlowOptions, runFlow } from "../../src/run.ts";
import { rejected, textReply } from "../helpers/run_state_fixtures.ts";
import { seedLogin } from "../helpers/seed_login.ts";

const FIXES = ["llm_config.provider/model", "--provider/--model", "yian connection add <provider>"];

// Each test's environment: a private store in a fresh directory and no default provider or
// model.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-no-defaults-"));
  vars = new Map([["YIAN_AUTH_FILE", join(home, "auth.json")]]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

/** Load the one-agent flow, with the flow layer `llmConfig` when given. */
function flow(llmConfig: string | null = null): Promise<ComposedFlow> {
  const flowLayer = llmConfig === null ? "" : `llm_config: ${llmConfig}\n`;
  return loadFlow(`id: f\nname: f\n${flowLayer}nodes:\n  write: {kind: agent, prompt: hi}\noutput: \${write.output}\n`);
}

/** Resolve a copy of `loaded` under the host layer `layer` and this test's connections. */
function resolve(loaded: ComposedFlow, layer: Record<string, unknown> = {}): Record<string, Record<string, unknown>> {
  const view = connectionView(new ConnectionStore(null, { env }), env);
  return resolveRunLlm(copyGraph(loaded.compiled), { ...layer }, { view }).effective;
}

const OPENAI = { YIAN_DEFAULT_CONNECTION: "openai" };
const ON_KEY = { YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", XAI_API_KEY: "k3", YIAN_DEFAULT_MODEL: "env-m" };
test.each<[Record<string, string>, Record<string, unknown>, string | null, (string | undefined)[]]>([
  [{}, {}, null, ["anthropic", "saved-anth", "anthropic"]],
  [OPENAI, {}, null, ["openai", "saved-oai", "openai"]],
  // A saved connection's own model comes before the environment's.
  [{ ...OPENAI, YIAN_DEFAULT_MODEL: "env-m" }, {}, null, ["openai", "saved-oai", "openai"]],
  [ON_KEY, {}, null, ["xai", "env-m", "env:XAI_API_KEY"]],
  [ON_KEY, { provider: "anthropic" }, null, ["anthropic", "saved-anth", "anthropic"]],
  [ON_KEY, { model: "host-m" }, null, ["xai", "host-m", "env:XAI_API_KEY"]],
  [ON_KEY, { connection: "openai" }, null, ["openai", "saved-oai", "openai"]],
  [ON_KEY, { model: "host-m" }, "{provider: anthropic, model: flow-m}", ["anthropic", "flow-m", undefined]],
])("each layer wins over lower layers %#", async (envVars, layer, flowConfig, expected) => {
  await seedLogin(env, { provider: "openai", key: "k1", model: "saved-oai" });
  await seedLogin(env, { provider: "anthropic", key: "k2", model: "saved-anth" });
  for (const [name, value] of Object.entries(envVars)) vars.set(name, value);

  const config = resolve(await flow(flowConfig), layer)["write"]!;

  expect([config["provider"], config["model"], config["connection"]]).toEqual(expected);
});

test("resolveModelConfig without a model names the fixes", () => {
  let error: unknown;
  try {
    resolveModelConfig({}, { env });
  } catch (caught) {
    error = caught;
  }
  expect(error).toBeInstanceOf(RangeError);
  const message = (error as RangeError).message;
  expect(message).toStartWith("No model is set");
  for (const fix of FIXES) expect(message).toContain(fix);
});

/** Models on this test's saved connections, each made by `createModel`. */
const models = (createModel: ModelAccess["createModel"]): ModelAccess => ({
  env,
  connections: new ConnectionStore(null, { env }),
  createModel,
});

/** The `RangeError` a run of `loaded` on `inputs` rejects with, with no model built. */
async function startError(
  loaded: ComposedFlow,
  inputs: Record<string, unknown> = {},
  options: RunFlowOptions = {},
): Promise<RangeError> {
  const log = join(home, "r.jsonl");
  const forbidden = models(() => {
    throw new Error("no model may be built when the run cannot start");
  });
  const error = await rejected(runFlow(loaded, inputs, { log, env, models: forbidden, ...options }));
  expect(error).toBeInstanceOf(RangeError);
  expect(existsSync(log)).toBe(false);
  return error as RangeError;
}

test("provider without model names that provider", async () => {
  const message = (await startError(await flow("{provider: anthropic}"))).message;
  expect(message).toContain("Agent 'write'");
  expect(message).toContain("provider 'anthropic'");
  expect(message).toContain("yian connection add anthropic");

  const nested = await loadFlow(
    "id: f\nname: f\nllm_config: {provider: anthropic}\n" +
      "defs:\n  sub:\n    nodes:\n      draft: {kind: agent, prompt: hi}\n" +
      "    output: ${draft.output}\n" +
      "nodes:\n  review: {kind: call, call: sub}\noutput: ${review.output}\n",
  );
  expect((await startError(nested)).message).toContain("Agent 'review/draft' has no model for provider 'anthropic'");
});

test("a bad YIAN_DEFAULT_CONNECTION stops a run with an agent that needs a default, and no other", async () => {
  await seedLogin(env, { provider: "anthropic", key: "k", model: "saved-anth" });
  vars.set("YIAN_DEFAULT_CONNECTION", "gone").set("YIAN_DEFAULT_MODEL", "env-m");
  const problem = "Agent 'write': the default connection 'gone' is missing, or this yian can't use it; ";
  expect((await startError(await flow())).message).toStartWith(problem);
  expect((await startError(await flow("{model: m}"))).message).toStartWith(problem);
  // A value pasted by mistake never shows.
  vars.set("YIAN_DEFAULT_CONNECTION", "Sk-Pasted");
  const { message } = await startError(await flow());
  expect(message).toContain("Invalid YIAN_DEFAULT_CONNECTION");
  expect(message).not.toContain("Pasted");

  const replying = models(() => new ScriptedModel([textReply("hi")]));
  const ran = await runFlow(await flow(), {}, { env, models: replying, llmConfig: { provider: "anthropic" } });
  expect([ran.status, ran.output]).toEqual(["succeeded", "hi"]);
});

test("YIAN_DEFAULT_PROVIDER was removed: a run or a call that would have read it says what to set", async () => {
  await seedLogin(env, { provider: "anthropic", key: "k", model: "saved-anth" });
  vars.set("YIAN_DEFAULT_PROVIDER", "anthropic");
  const removed = "YIAN_DEFAULT_PROVIDER was removed: set YIAN_DEFAULT_CONNECTION to a connection name";
  for (const layer of [null, "{provider: anthropic, model: m}"]) {
    expect((await startError(await flow(layer))).message).toBe(removed);
  }
  expect(() => resolveModelConfig({ provider: "anthropic", model: "m" }, { env })).toThrow(removed);
  // Models that bind no connection read no default.
  const bare = { env, createModel: () => new ScriptedModel([textReply("hi")]) };
  const ran = await runFlow(await flow("{provider: anthropic, model: m}"), {}, { env, models: bare });
  expect(ran.status).toBe("succeeded");
});

/** A flow whose TOOL `ask` composes its question with `adaptive_questions`. */
function gateFlow(adaptiveQuestions: string): Promise<ComposedFlow> {
  return loadFlow(
    "id: f\nname: f\ninput: {proj: !str }\nnodes:\n  ask:\n    kind: call\n    call: ask\n" +
      "    input:\n      proj: ${input.proj}\n" +
      `    adaptive_questions: ${adaptiveQuestions}\n` +
      "output: ${ask.output}\n",
  );
}

test.each([
  ["{prompt: 'Q ${proj}', llm_config: {provider: anthropic}}", "has no model for provider 'anthropic'"],
  ["{prompt: 'Q ${proj}'}", "has no provider or model"],
])("synthesized agent without model names its llm_config: %s", async (adaptiveQuestions, subject) => {
  // The ask handler declares the gate's context input `proj`; it is never reached.
  const tools = { ask: { handler: () => "unused", inputs: { proj: { type: "string" } } } };
  const message = (await startError(await gateFlow(adaptiveQuestions), { proj: "x" }, { tools })).message;
  expect(message).toStartWith(`Node 'ask' adaptive_questions.llm_config ${subject}; `);
  expect(message).not.toContain("ask__compose");
});

test("run records the layer that wins", async () => {
  await seedLogin(env, { provider: "openai", key: "k1", model: "saved-oai" });
  await seedLogin(env, { provider: "anthropic", key: "k2", model: "saved-anth" });
  vars.set("YIAN_DEFAULT_CONNECTION", "openai");
  vars.set("YIAN_DEFAULT_MODEL", "env-m");
  const log = join(home, "r.jsonl");

  const result = await runFlow(await flow(), {}, {
    log,
    env,
    llmConfig: { provider: "anthropic" },
    models: models(() => new ScriptedModel([textReply("ok")])),
  });

  expect(result.status, result.failure?.message).toBe("succeeded");
  const started = JSON.parse(readFileSync(log, "utf8").split("\n")[0]!);
  expect(started.kind).toBe("run_started");
  const recorded = started.payload.effective_llm_by_static_path.write;
  expect(recorded).toEqual({ provider: "anthropic", model: "saved-anth", connection: "anthropic" });
});

test("default model without provider is named only when needed", async () => {
  vars.set("YIAN_DEFAULT_MODEL", "m");

  const config = resolve(await flow("{provider: anthropic, model: x}"))["write"]!;
  expect([config["provider"], config["model"]]).toEqual(["anthropic", "x"]);

  const message = (await startError(await flow())).message;
  expect(message).toContain("Agent 'write'");
  expect(message).toContain("YIAN_DEFAULT_MODEL is set but names no provider");
});
