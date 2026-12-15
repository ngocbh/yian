/** How `llm_config` layers and defaults resolve to a provider and model. */

import { describe, expect, test } from "bun:test";

import { resolveRunLlm } from "../../src/compile/llm_cascade.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { current } from "../../src/defaults.ts";
import { type ConnectionView, ConnectionUnavailable, missingModelMessage } from "../../src/llm_clients/connection.ts";
import { requireConcreteSelection, resolveAgentConfig, validateLayer } from "../../src/llm_clients/layers.ts";

import { savedView } from "../helpers/views.ts";

/** The saved connections of the tests, each named after its provider; the first is the default. */
const SAVED = savedView({ anthropic: "default-model", openai: "gpt-saved" });

/** Resolve `authored` as the agent at `review/chat`, on the connections of `view`. */
function resolve(
  authored: Record<string, unknown>,
  { view = SAVED, label = null }: { view?: ConnectionView | null; label?: string | null } = {},
): Record<string, unknown> {
  return resolveAgentConfig(authored, { view, path: "review/chat", label });
}

/** Return the message of the `RangeError` `run` throws, failing the test on any other outcome. */
function rangeError(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(RangeError);
    return (error as RangeError).message;
  }
  throw new Error("expected a RangeError");
}

test("a config that sets nothing takes the default connection's provider and model, and its name", () => {
  expect(resolve({})).toEqual({ provider: "anthropic", model: "default-model", connection: "anthropic" });
});

test("an authored provider and model request their connection at each start, so none is named", () => {
  const authored = { provider: "openai", model: "gpt-authored" };
  expect(resolve(authored)).toEqual(authored);
});

test("an authored provider and model are refused when the host's allow-list leaves out their provider's default", () => {
  const authored = { provider: "openai", model: "gpt-authored" };
  const reads: string[] = [];
  const view = (allow: string[] | null) => {
    const made = savedView({ anthropic: "default-model", openai: "gpt-saved" }, {}, { allow, reads });
    reads.length = 0;
    return made;
  };
  // With no list, or one that holds it, the config is as authored, and nothing is read past the view's own read.
  for (const allow of [null, ["openai"]]) {
    expect(resolve(authored, { view: view(allow) })).toEqual(authored);
    expect(reads).toEqual([]);
  }
  let error: unknown = null;
  try {
    resolve(authored, { view: view(["anthropic"]) });
  } catch (caught) {
    error = caught;
  }
  expect(error).toBeInstanceOf(ConnectionUnavailable);
  const { connection, provider, reason, message } = error as ConnectionUnavailable;
  expect({ connection, provider, reason, message }).toEqual({
    connection: null,
    provider: "openai",
    reason: "not_allowed",
    message: "Agent 'review/chat': connection 'openai' isn't one the host allows here (its `allowConnections`)",
  });
  expect(reads).toEqual([]);
  // A provider with no default has none to refuse: its start says what it lacks.
  expect(resolve({ provider: "xai", model: "grok" }, { view: view(["anthropic"]) })).toEqual({ provider: "xai", model: "grok" });
  // With no list, a default that names no connection is left to the start, as it was.
  const gone = { ...savedView({}), providerDefault: () => "gone", byName: () => null };
  expect(resolve(authored, { view: gone })).toEqual(authored);
});

test("a provider without a model takes its default connection's", () => {
  const config = resolve({ provider: "openai", openai: { temperature: 0.5 } });

  expect(config).toEqual({ provider: "openai", model: "gpt-saved", connection: "openai", openai: { temperature: 0.5 } });
});

test("a named connection gives its provider and, where none is set, its model", () => {
  expect(resolve({ connection: "openai" })).toEqual({ provider: "openai", model: "gpt-saved", connection: "openai" });
  expect(resolve({ connection: "openai", model: "m" })).toEqual({ provider: "openai", model: "m", connection: "openai" });
  expect(resolve({ connection: "openai", provider: "openai" })).toEqual({
    provider: "openai",
    model: "gpt-saved",
    connection: "openai",
  });
});

test("a named connection must be there, and its provider the one set", () => {
  expect(rangeError(() => resolve({ connection: "work" }))).toBe(
    "Agent 'review/chat': there is no connection 'work' to use; add it with `yian connection add work`, or pick one " +
      "`yian connection list` lists",
  );
  expect(rangeError(() => resolve({ connection: "openai", provider: "anthropic", model: "m" }))).toBe(
    "Agent 'review/chat': connection 'openai' is a connection of provider openai, not anthropic",
  );
  expect(rangeError(() => resolve({ connection: "work", provider: "openai" }, { label: "node 'ask' llm_config" }))).toBe(
    "node 'ask' llm_config: there is no connection 'work' to use; add it with `yian connection add work --provider " +
      "openai`, or pick one `yian connection list` lists",
  );
});

test("an environment connection has no model: YIAN_DEFAULT_MODEL gives it, after a saved connection's own", () => {
  const env = { OPENAI_API_KEY: "sk-test", YIAN_DEFAULT_MODEL: "gpt-env" };
  const used = { provider: "openai", model: "gpt-env", connection: "env:OPENAI_API_KEY" };
  expect(resolve({ provider: "openai" }, { view: savedView({}, env) })).toEqual(used);
  expect(resolve({ connection: "env:OPENAI_API_KEY" }, { view: savedView({}, env) })).toEqual(used);
  expect(resolve({}, { view: savedView({}, { ...env, YIAN_DEFAULT_CONNECTION: "env:OPENAI_API_KEY" }) })).toEqual(used);
  expect(resolve({ provider: "openai" }, { view: savedView({ openai: "gpt-saved" }, env) })["model"]).toBe("gpt-saved");
});

test("an environment connection whose variables are refused says why, and no value", () => {
  const view = savedView({}, { OPENAI_API_KEY: "sk-test", OPENAI_BASE_URL: "http://example.com/v1", YIAN_DEFAULT_MODEL: "m" });
  const message = rangeError(() => resolve({ provider: "openai" }, { view }));
  expect(message).toStartWith("Agent 'review/chat': The environment connection env:OPENAI_API_KEY can't be used: OPENAI_BASE_URL");
  expect(message).not.toContain("sk-test");
});

test("a default that is missing says how to choose another", () => {
  const view = savedView({ openai: "m" }, { YIAN_DEFAULT_CONNECTION: "gone" });
  expect(rangeError(() => resolve({}, { view }))).toBe(
    "Agent 'review/chat': the default connection 'gone' is missing, or this yian can't use it; choose another with " +
      "`yian connection default <name>` or YIAN_DEFAULT_CONNECTION, or add one with `yian connection add NAME --default`",
  );
});

test("the default connection's model never serves another provider", () => {
  expect(rangeError(() => resolve({ provider: "google" }))).toBe(
    "Agent 'review/chat' has no model for provider 'google'; set " +
      "llm_config.provider/model, pass --provider/--model, or run `yian connection add google`",
  );
});

test("a missing model names the label", () => {
  const message = rangeError(() => resolve({ provider: "google" }, { label: "adaptive_questions.llm_config of node 'ask'" }));

  expect(message).toStartWith("Adaptive_questions.llm_config of node 'ask' has no model for provider 'google'");
});

test("a missing provider names the path", () => {
  for (const view of [savedView({}), null]) {
    expect(rangeError(() => resolve({}, { view }))).toStartWith("Agent 'review/chat' has no provider or model;");
  }
});

test("a default model without a connection to take the provider from is named", () => {
  const message = rangeError(() => resolve({}, { view: savedView({}, { YIAN_DEFAULT_MODEL: "gpt-x" }) }));

  expect(message).toBe(missingModelMessage("review/chat", null, { strayModel: true }));
  expect(message).toContain("YIAN_DEFAULT_MODEL");
});

test("without connections nothing is filled", () => {
  expect(resolve({ provider: "openai", model: "m", connection: "work" }, { view: null })).toEqual({
    provider: "openai",
    model: "m",
    connection: "work",
  });
  expect(rangeError(() => resolve({ provider: "openai" }, { view: null }))).toContain("has no model for provider 'openai'");
});

test.each([
  ["_host_key", true, 'unknown field(s) ["_host_key"]'],
  ["base_url", "https://example.test/v1", "`base_url` was removed"],
  ["api_key", "sk-x", "llm_config.api_key is not accepted"],
])("a credential field or the old host key marker is rejected: %s", (field, value, message) => {
  expect(rangeError(() => resolve({ provider: "openai", model: "m", [field]: value }))).toContain(message);
});

test("the result matches the cascade and never aliases its inputs", async () => {
  const text = `
id: f
name: f
llm_config: {provider: openai, openai: {temperature: 0.3}}
nodes:
  chat: {kind: agent, prompt: hi, llm_config: {openai: {max_output_tokens: 5}}}
output: \${chat.output}
`;
  const flow = (await loadFlow(text)).compiled;
  const { effective } = resolveRunLlm(flow, {}, { view: SAVED });
  const expected = effective["chat"];
  const authored = { provider: "openai", openai: { temperature: 0.3, max_output_tokens: 5n } };

  const config = resolve(authored);

  expect(config).toEqual(expected!);
  (config["openai"] as Record<string, unknown>)["temperature"] = 9;
  expect(authored.openai.temperature).toBe(0.3);
});

describe("edge cases", () => {
  test("the exact messages", () => {
    expect(rangeError(() => requireConcreteSelection({ provider: "openai" }, { path: "agent" }))).toBe(
      'effective LLM config for \'agent\' lacks concrete fields: ["model"]',
    );
  });

  test("a block's free-form field nested too deeply is refused at the field; its other values wait for the merge", () => {
    const limit = current().maxValueNesting;
    let deep: unknown = 1n;
    for (let level = 0; level < 20_000; level++) deep = [deep];
    const layer = { openrouter: { provider: { a: deep }, top_k: "x" }, vllm: { chat_template_kwargs: { a: deep } } };
    expect(rangeError(() => validateLayer(layer))).toBe(
      "2 validation errors for LLMConfig\nopenrouter.provider\n" +
        `  Value nests deeper than ${limit} levels, the limit for a yian value (each record and list is a level)\n` +
        "vllm.chat_template_kwargs\n" +
        `  Value nests deeper than ${limit} levels, the limit for a yian value (each record and list is a level)`,
    );
    validateLayer({ openrouter: { provider: { a: [[1n]] }, top_k: "x" }, vllm: null });
  });

  test("undefined values are absent", () => {
    requireConcreteSelection(
      { provider: "openai", model: "m", api: undefined, _connection: undefined, _host_key: undefined },
      { path: "agent" },
    );
    const config = resolve({ provider: "openai", model: undefined, connection: undefined, _host_key: undefined });
    expect(config).toEqual({ provider: "openai", model: "gpt-saved", connection: "openai" });
  });
});
