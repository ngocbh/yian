/**
 * Provider blocks in `llm_config`: which block checks each key, block names, and dumps; host intake
 * through `LLMConfig.fromHost`; and validation messages, which never hold a value.
 */

import { inspect } from "node:util";

import { describe, expect, test } from "bun:test";

import { compareCodeUnits } from "../../src/diagnostics.ts";
import { LLM_CONFIG_KEYS, LLMConfig, mergeLlmConfig, SUPPORTED_LLM_PROVIDERS } from "../../src/llm_clients/config.ts";
import { validateLayer } from "../../src/llm_clients/layers.ts";
import { type Issue, PROVIDER_BLOCKS, ValidationError } from "../../src/llm_clients/provider_blocks.ts";
import { fromHost } from "../../src/typesys/values.ts";

const SENTINEL = "sk-sentinel-5f0c2a9e";

/** Return the `ValidationError` that building an `LLMConfig` from `data` (with `make`) throws. */
function failure(data: unknown, make: (data: unknown) => unknown = (value) => new LLMConfig(value)): ValidationError {
  try {
    make(data);
  } catch (error) {
    expect(error).toBeInstanceOf(ValidationError);
    expect((error as ValidationError).title).toBe("LLMConfig");
    return error as ValidationError;
  }
  throw new Error("expected a ValidationError");
}

/** Return the message of the error that building an `LLMConfig` from `data` throws. */
function error(data: unknown): string {
  return failure(data).message;
}

/** Return the `{loc, type, msg}` of each issue found in `data`. */
function issues(data: unknown): Pick<Issue, "loc" | "type" | "msg">[] {
  return failure(data).issues.map(({ loc, type, msg }) => ({ loc, type, msg }));
}

test("every provider's block is checked by its own block schema", () => {
  for (const provider of SUPPORTED_LLM_PROVIDERS) {
    const block = PROVIDER_BLOCKS[provider]!;
    const caught = failure({ [provider]: { not_a_field: true } });
    expect(caught.issues.map((issue) => issue.loc)).toEqual([[provider]]);
    expect(caught.message).toContain(`\`${provider}.not_a_field\` ${block.api}`);
  }
});

test("llm config keys are spelled as authored", () => {
  expect(LLM_CONFIG_KEYS).toEqual(
    new Set([
      "connection",
      "provider",
      "model",
      "structured_output",
      "api",
      ...SUPPORTED_LLM_PROVIDERS,
    ]),
  );
  expect(LLM_CONFIG_KEYS.has("qwen_cn")).toBe(false);
});

test("block of the selected provider is valid", () => {
  const config = new LLMConfig({ provider: "anthropic", anthropic: { max_tokens: 8000n, temperature: 0.2 } });
  expect(config.blockFor("anthropic")["max_tokens"]).toBe(8000n);
  expect(config.blockFor("anthropic")).toEqual({ max_tokens: 8000n, temperature: 0.2 });
});

test("block of another provider is still checked", () => {
  const message = error({ provider: "anthropic", openai: { temprature: 0.2 } });
  expect(message).toContain("`openai.temprature` is not a supported field");
});

test("block contents are checked by type", () => {
  expect(error({ anthropic: { max_tokens: "8000" } })).toContain("anthropic.max_tokens");
});

test("dash block is accepted and dumped by its authored name", () => {
  const config = new LLMConfig({ provider: "qwen-cn", "qwen-cn": { enable_thinking: true } });
  expect(config.dump()["qwen-cn"]).toEqual({ enable_thinking: true });
  expect(Object.hasOwn(config.dump(), "qwen_cn")).toBe(false);
  expect(config.blockFor("qwen-cn")).toEqual({ enable_thinking: true });
});

test("dash block typo names the block", () => {
  expect(error({ "qwen-cn": { enable_thinkng: true } })).toContain("`qwen-cn.enable_thinkng` is not a supported field");
});

test.each([
  ["qwen_cn", "qwen-cn"],
  ["glm_cn", "glm-cn"],
  ["minimax_cn", "minimax-cn"],
])("underscore spelling %s of a dash block is rejected", (underscoreName, authored) => {
  expect(error({ [underscoreName]: {} })).toContain(`write \`${authored}\``);
});

test("keyword construction still works", () => {
  const config = new LLMConfig({ provider: "openai", model: "gpt-5.4" });
  expect(config.provider).toBe("openai");
  expect(config.model).toBe("gpt-5.4");
});

test("unset blocks are absent from every dump", () => {
  const dump = new LLMConfig({ provider: "openai", model: "gpt-5.4" }).dump();
  expect(Object.keys(dump).filter((key) => (SUPPORTED_LLM_PROVIDERS as readonly string[]).includes(key))).toEqual([]);
});

test("set block dumps without null fields at any depth", () => {
  const config = new LLMConfig({ openai: { reasoning: { effort: "high", summary: null }, temperature: null } });
  expect(config.dump()["openai"]).toEqual({ reasoning: { effort: "high" } });
});

test("blockFor an unset block is empty", () => {
  expect(new LLMConfig({ provider: "openai" }).blockFor("openai")).toEqual({});
  expect(new LLMConfig({ provider: "openai" }).blockFor("glm-cn")).toEqual({});
});

test("blockFor returns a fresh record", () => {
  const config = new LLMConfig({ "glm-cn": { thinking: { type: "enabled" } } });
  (config.blockFor("glm-cn")["thinking"] as Record<string, unknown>)["type"] = "disabled";
  expect(config.blockFor("glm-cn")).toEqual({ thinking: { type: "enabled" } });
});

test("dump round trips", () => {
  const config = new LLMConfig({
    provider: "google",
    model: "gemini-3-pro",
    google: { generationConfig: { temperature: 0.5, thinkingConfig: { thinkingLevel: "HIGH" } } },
    "minimax-cn": { thinking: { type: "adaptive" } },
    ollama: { think: true },
  });
  expect(new LLMConfig(config.dump()).dump()).toEqual(config.dump());
  expect(Object.keys(config.dump())).toEqual(["provider", "model", "minimax-cn", "ollama", "google"]);
});

test.each([
  [{ openai: { metadata: { team: 1n }, user: SENTINEL } }],
  [{ openai: { service_tier: SENTINEL } }],
  [{ anthropic: { max_tokens: SENTINEL } }],
  [{ "qwen-cn": { reasoning_effort: SENTINEL } }],
  [{ glm: SENTINEL }],
  [{ google: { safetySettings: [{ category: SENTINEL, threshold: "OFF" }] } }],
])("errors do not echo block values %#", (data) => {
  expect(error(data)).not.toContain(SENTINEL);
});

// -- cascade merge ----------------------------------------------------------------

test("blocks merge per field", () => {
  const specific = { anthropic: { temperature: 0.2 } };
  const base = { anthropic: { max_tokens: 8000n, temperature: 1.0 }, provider: "anthropic" };
  expect(mergeLlmConfig(specific, base)).toEqual({
    provider: "anthropic",
    anthropic: { max_tokens: 8000n, temperature: 0.2 },
  });
});

test("nested block values are replaced whole", () => {
  const specific = { anthropic: { thinking: { type: "adaptive" } } };
  const base = { anthropic: { thinking: { type: "enabled", budget_tokens: 2048n }, top_k: 5n } };
  expect(mergeLlmConfig(specific, base)).toEqual({ anthropic: { thinking: { type: "adaptive" }, top_k: 5n } });
});

test("null block fields are dropped", () => {
  const specific = { openai: { temperature: null, top_p: 0.5 } };
  const base = { openai: { temperature: 0.7, user: null } };
  const merged = mergeLlmConfig(specific, base);
  expect(merged).toEqual({ openai: { temperature: 0.7, top_p: 0.5 } });
  expect(Object.keys(merged["openai"] as object)).toEqual(["temperature", "top_p"]);
});

test("a null block keeps the base block", () => {
  const base = { openai: { temperature: 0.7 } };
  expect(mergeLlmConfig({ openai: null }, base)).toEqual(base);
});

test("a non-record specific block replaces whole", () => {
  expect(mergeLlmConfig({ openai: "high" }, { openai: { temperature: 0.7 } })).toEqual({ openai: "high" });
});

test("a non-record base block is kept for validation", () => {
  // A malformed host block must reach validation, not be hidden by an authored one.
  expect(mergeLlmConfig({ openai: { temperature: 0.7 } }, { openai: "high" })).toEqual({ openai: "high" });
});

// The specific layer, the base under it, and their merge.
const CONNECTION_MERGES: [string, Record<string, unknown>, Record<string, unknown>, Record<string, unknown>][] = [
  ["a connection drops the lower provider and model", { connection: "work" }, { provider: "openai", model: "m", api: "chat" }, { connection: "work", api: "chat" }],
  ["even the same connection's", { connection: "work" }, { connection: "work", model: "m" }, { connection: "work" }],
  ["a connection's own model stays", { connection: "work", model: "n" }, { provider: "openai", model: "m" }, { connection: "work", model: "n" }],
  ["a connection's own provider stays", { connection: "work", provider: "azure" }, { provider: "openai", model: "m" }, { connection: "work", provider: "azure" }],
  ["another provider drops the lower connection and model", { provider: "openai" }, { connection: "work", provider: "anthropic", model: "m" }, { provider: "openai" }],
  ["the same provider keeps them", { provider: "openai" }, { connection: "work", provider: "openai", model: "m" }, { connection: "work", provider: "openai", model: "m" }],
  ["a provider keeps a connection whose provider no layer names", { provider: "openai" }, { connection: "work", model: "m" }, { connection: "work", provider: "openai", model: "m" }],
  ["a model keeps the lower connection", { model: "n" }, { connection: "work", model: "m" }, { connection: "work", model: "n" }],
  ["a null connection drops nothing", { connection: null }, { connection: "work", provider: "openai", model: "m" }, { connection: "work", provider: "openai", model: "m" }],
];

test.each(CONNECTION_MERGES)("merge: %s", (_label, specific, base, merged) => {
  expect(mergeLlmConfig(specific, base)).toEqual(merged);
});

test("a connection is a name a run can request, and dumps when set", () => {
  for (const connection of ["work", "a", "env:ANTHROPIC_API_KEY", "env:OLLAMA_BASE_URL"]) {
    const config = new LLMConfig({ connection, model: "m" });
    expect(config.connection).toBe(connection);
    expect(config.dump()).toEqual({ provider: null, model: "m", connection });
  }
  // Recorded configs compare full dumps, so an unset one adds nothing.
  expect(new LLMConfig({ connection: null }).dump()).toEqual({ provider: null, model: null });
  for (const connection of ["Work", "env:HOME", "", "sk_proj_0123", "a\u0000b", "q".repeat(33)]) {
    const found = failure({ connection }).issues;
    expect(found.map(({ loc, type }) => [loc, type])).toEqual([[["connection"], "value_error"]]);
    if (connection !== "") expect(found[0]!.msg).not.toContain(connection);
  }
  expect(issues({ connection: 3n })).toEqual([{ loc: ["connection"], type: "string_type", msg: "Input should be a valid string" }]);
});

test("_connection is replaced whole", () => {
  const specific = { _connection: { method: "api_key" } };
  const base = { _connection: { method: "subscription", source: "store" } };
  expect(mergeLlmConfig(specific, base)).toEqual(specific);
});

test("a dash block merges across layers", () => {
  const specific = { "qwen-cn": { enable_thinking: false } };
  const base = { "qwen-cn": { enable_thinking: true, thinking_budget: 512n } };
  expect(mergeLlmConfig(specific, base)).toEqual({ "qwen-cn": { enable_thinking: false, thinking_budget: 512n } });
});

test("merge does not mutate its inputs", () => {
  const specific = { openai: { reasoning: { effort: "low" }, top_p: null }, model: "m" };
  const base = { openai: { reasoning: { summary: "auto" }, temperature: 0.2 }, model: null };
  const snapshot = structuredClone([specific, base]);
  const merged = mergeLlmConfig(specific, base);
  (merged["openai"] as Record<string, unknown>)["temperature"] = 1.5;
  expect([specific, base]).toEqual(snapshot);
});

const LAYERS: readonly Record<string, unknown>[] = [
  {},
  { provider: "openai", model: null },
  { openai: null },
  { openai: { temperature: 0.2, user: null } },
  { openai: { reasoning: { effort: "high" }, temperature: null } },
  { openai: { reasoning: { summary: "auto" }, top_p: 0.5 } },
  { openai: {} },
  { openai: "not-a-block" },
  { openai: ["also", "not"] },
  { anthropic: { thinking: { type: "enabled", budget_tokens: 2048n } } },
  { anthropic: { thinking: { type: "adaptive" }, max_tokens: 100n } },
  { "qwen-cn": { enable_thinking: true }, _connection: { method: "api_key" } },
  { "qwen-cn": { enable_thinking: null, top_k: 4n }, _connection: { method: "x" } },
  { temperature: 0.3, model: "m" },
];

test("merge is associative over every triple of layers", () => {
  let checked = 0;
  for (const host of LAYERS) {
    for (const flow of LAYERS) {
      for (const node of LAYERS) {
        const left = mergeLlmConfig(node, mergeLlmConfig(flow, host));
        const right = mergeLlmConfig(mergeLlmConfig(node, flow), host);
        expect(left).toEqual(right);
        checked += 1;
      }
    }
  }
  expect(checked).toBe(2744);
});

test("host layer rejects the underscore spelling of a dash block", () => {
  const layer = { qwen_cn: { enable_thinking: true } };
  expect(() => validateLayer(layer)).toThrow(RangeError);
  expect(() => validateLayer(layer)).toThrow("`qwen_cn` is not an llm_config key; write `qwen-cn`");
});

test("host layer reports a removed form as the config does, first match first", () => {
  const message = (layer: Record<string, unknown>): string => {
    try {
      validateLayer(layer);
    } catch (error) {
      expect(error).toBeInstanceOf(RangeError);
      return (error as RangeError).message;
    }
    throw new Error("expected a RangeError");
  };
  expect(message({ provider: "CoDeX" })).toStartWith("Native Codex configuration has been removed");
  expect(message({ cwd: null })).toStartWith("Native Codex configuration has been removed");
  expect(message({ sandbox: 1n, temperature: 1n })).toStartWith("`temperature` moved into the provider block");
  expect(message({ temperature: 1n, qwen_cn: {} })).toBe("`qwen_cn` is not an llm_config key; write `qwen-cn`");
});

test("host layer unknown key lists the authored keys", () => {
  let message = "";
  try {
    validateLayer({ modle: "x" });
  } catch (error) {
    expect(error).toBeInstanceOf(RangeError);
    message = (error as RangeError).message;
  }
  expect(message).toContain('unknown field(s) ["modle"]');
  expect(message).toContain([...LLM_CONFIG_KEYS].sort(compareCodeUnits).join(", "));
});

test("host layer accepts a dash block", () => {
  validateLayer({ "qwen-cn": { enable_thinking: true } });
});

describe("fromHost", () => {
  test("fromHost takes a JSON config with whole numbers as ints", () => {
    const data = { provider: "anthropic", anthropic: { max_tokens: 1024 } };
    const config = LLMConfig.fromHost(data);
    expect(config.blockFor("anthropic")["max_tokens"]).toBe(1024n);
    expect(failure(data).issues.map((issue) => issue.type)).toContain("int_type");
  });

  test("fromHost refuses what the constructor refuses", () => {
    const data = { provider: "nope" };
    expect(failure(data, LLMConfig.fromHost).issues).toEqual(failure(data).issues);
  });

  test("fromHost refuses a value that is not a yian value", () => {
    const key = "sk-proj-SENTINEL-0123456789abcdef";
    for (const data of [{ model: NaN }, JSON.parse('{"model": "\\ud800"}'), { model: `${key}\ud800` }]) {
      let error: unknown;
      try {
        LLMConfig.fromHost(data);
      } catch (caught) {
        error = caught;
      }
      expect(error).toBeInstanceOf(RangeError);
      expect((error as Error).name).toBe("TypeCheckError");
      expect((error as Error).message).not.toContain("SENTINEL");
    }
  });
});

describe("value-free validation messages", () => {
  const K = "sk-proj-SENTINEL-0123456789abcdef";
  // Each config is refused and holds K as a value, never as a key.
  const CASES: [string, Record<string, unknown>][] = [
    ["provider", { provider: K }],
    ["api_key", { provider: "openai", api_key: K }],
    ["base_url", { provider: "openai", base_url: `https://${K}.example/` }],
    ["azure base_url", { provider: "azure", base_url: `https://${K}@x.example/` }],
    ["connection", { connection: K }],
    ["env connection", { connection: `env:${K}` }],
    ["organization", { organization: K }],
    ["project", { project: K }],
    ["headers", { headers: { "X-Gateway": K } }],
    ["reasoning effort", { openai: { reasoning: { effort: K } } }],
    ["reasoning", { openai: { reasoning: K } }],
    ["long safety_identifier", { openai: { safety_identifier: K.repeat(4) } }],
    ["long metadata value", { openai: { metadata: { a: K.repeat(20) } } }],
    ["temperature", { temperature: K }],
    ["retired anthropic_effort", { anthropic_effort: K }],
    ["anthropic block", { anthropic: { output_config: { effort: K } } }],
    ["google block", { google: { generationConfig: { thinkingConfig: { thinkingLevel: K } } } }],
    ["sandbox", { sandbox: K }],
  ];

  test.each(CASES)("validation messages and issues never hold a key-shaped value (%s)", (_label, data) => {
    for (const make of [(value: unknown) => new LLMConfig(value), LLMConfig.fromHost]) {
      const error = failure(data, make);
      expect(error.message).not.toContain("SENTINEL");
      expect(inspect(error)).not.toContain("SENTINEL");
      expect(JSON.stringify(error.issues)).not.toContain("SENTINEL");
    }
  });

  test("validation messages name keys as written, at any depth", () => {
    for (const data of [{ [K]: 1 }, { openai: { [K]: 1 } }, { openai: { metadata: { [K]: 5 } } }]) {
      expect(error(data)).toContain(K);
    }
  });
});

describe("edge cases", () => {
  test("a non-record is not a config", () => {
    for (const data of [[1], null, "provider: openai", new Map()]) {
      expect(issues(data)).toEqual([{ loc: [], type: "model_type", msg: "Input should be a valid dictionary" }]);
    }
  });

  test("an underscore block name comes before a retired key, which comes before the Codex options", () => {
    expect(issues({ sandbox: 1n, temperature: 1n, qwen_cn: {} })).toEqual([
      { loc: [], type: "value_error", msg: "Value error, `qwen_cn` is not an llm_config key; write `qwen-cn`" },
    ]);
    expect(error({ sandbox: 1n, temperature: 1n })).toContain("`temperature` moved into the provider block");
    expect(error({ provider: "codex", temperature: 1n })).toContain("`temperature` moved into the provider block");
    expect(error({ provider: "CoDeX" })).toContain("Native Codex configuration has been removed");
    expect(error({ cwd: "/tmp" })).toContain("Native Codex configuration has been removed");
  });

  test("field issues come in field order, then extras in written order", () => {
    expect(
      issues({
        zzz: 1n,
        anthropic: 3n,
        api: "tty",
        structured_output: "json",
        connection: "Work",
        model: 1n,
        provider: "azure",
        aaa: 2n,
        openai: { x: 1n },
      }).map(({ loc, type }) => [loc, type]),
    ).toEqual([
      [["model"], "string_type"],
      [["connection"], "value_error"],
      [["structured_output"], "literal_error"],
      [["api"], "literal_error"],
      [["openai"], "value_error"],
      [["anthropic"], "model_type"],
      [["zzz"], "extra_forbidden"],
      [["aaa"], "extra_forbidden"],
    ]);
  });

  test("the provider error lists the providers", () => {
    expect(issues({ provider: "nope" })).toEqual([
      {
        loc: ["provider"],
        type: "literal_error",
        msg:
          'Input should be "openai", "xai", "deepseek", "qwen", "qwen-cn", "glm", "glm-cn", "minimax", ' +
          '"minimax-cn", "openrouter", "vllm", "ollama", "anthropic", "google" or "azure"',
      },
    ]);
  });

  test("a credential field is refused before the other fields are read", () => {
    expect(issues({ base_url: "https://a.example", model: 1n }).map(({ loc }) => loc)).toEqual([["base_url"]]);
    expect(issues({ provider: "x", headers: {}, zzz: 1n }).map(({ loc }) => loc)).toEqual([["headers"]]);
  });

  test("value errors carry the validator's own message", () => {
    const found = failure({ connection: "Work" }).issues;
    expect(found).toHaveLength(1);
    expect(found[0]!.loc).toEqual(["connection"]);
    expect(found[0]!.type).toBe("value_error");
    expect(found[0]!.error).toStartWith("A connection name has");
    expect(found[0]!.msg).toBe(`Value error, ${found[0]!.error!}`);
  });

  test("blockFor returns fresh copies and refuses a name with no block", () => {
    const config = new LLMConfig({ openai: { reasoning: { effort: "high" } } });
    expect(config.blockFor("openai")).not.toBe(config.blockFor("openai"));
    expect(config.dump()["openai"]).not.toBe(config.dump()["openai"]);
    for (const name of ["constructor", "toString", "qwen_cn", "codex"]) {
      expect(() => config.blockFor(name)).toThrow(RangeError);
    }
  });

  test("an instance is frozen", () => {
    const config = new LLMConfig({ provider: "openai" });
    expect(Object.isFrozen(config)).toBe(true);
    expect(() => {
      (config as { model: string | null }).model = "x";
    }).toThrow(TypeError);
  });

  test("JSON.stringify shows exactly the five public fields", () => {
    const config = new LLMConfig({
      provider: "openai",
      model: "gpt-5.4",
      openai: { max_output_tokens: 100n },
    });
    expect(JSON.parse(JSON.stringify(config))).toEqual({
      connection: null,
      provider: "openai",
      model: "gpt-5.4",
      structuredOutput: null,
      api: null,
    });
  });

  test("undefined properties read as absent", () => {
    const config = new LLMConfig({
      provider: "openai",
      model: undefined,
      temperature: undefined,
      qwen_cn: undefined,
    });
    expect(config.dump()).toEqual({ provider: "openai", model: null });
    expect(new LLMConfig({ openai: { stream: undefined } }).blockFor("openai")).toEqual({});
  });

  test("null counts as written in the presence checks", () => {
    expect(error({ temperature: null })).toContain("`temperature` moved into the provider block");
    expect(error({ sandbox: null })).toContain("Native Codex configuration has been removed");
    expect(error({ qwen_cn: null })).toContain("write `qwen-cn`");
    expect(error({ openai: { stream: null } })).toContain("`openai.stream` is built by yian");
    expect(issues({ zzz: null })).toEqual([
      { loc: ["zzz"], type: "extra_forbidden", msg: "Extra inputs are not permitted" },
    ]);
  });

  test("constructor and toString as top-level keys are extra inputs", () => {
    expect(issues({ constructor: "x", toString: "y" })).toEqual([
      { loc: ["constructor"], type: "extra_forbidden", msg: "Extra inputs are not permitted" },
      { loc: ["toString"], type: "extra_forbidden", msg: "Extra inputs are not permitted" },
    ]);
  });

  test("a fromHost config round-trips through dump", () => {
    const host = fromHost(
      { provider: "anthropic", model: "claude-sonnet-4-5", anthropic: { max_tokens: 8000, temperature: 0.5 } },
      "llm_config",
    );
    const config = new LLMConfig(host);
    expect(config.dump()).toEqual({
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      anthropic: { max_tokens: 8000n, temperature: 0.5 },
    });
    expect(new LLMConfig(config.dump()).dump()).toEqual(config.dump());
  });

  test("undefined values are unset in both layers", () => {
    const merged = mergeLlmConfig(
      { model: undefined, openai: { top_p: undefined, user: "u" } },
      { model: "m", openai: { temperature: 0.2, user: undefined }, project: undefined },
    );
    expect(merged).toEqual({ model: "m", openai: { temperature: 0.2, user: "u" } });
    expect(Object.keys(merged)).toEqual(["model", "openai"]);
    expect(Object.keys(merged["openai"] as object)).toEqual(["temperature", "user"]);
  });

  test("both non-record blocks: the specific one wins", () => {
    expect(mergeLlmConfig({ openai: "high" }, { openai: ["low"] })).toEqual({ openai: "high" });
  });

  test("merged blocks are new records and other values are shared", () => {
    const connection = { method: "api_key" };
    const block = { temperature: 0.2 };
    const merged = mergeLlmConfig({ _connection: connection }, { openai: block });
    expect(merged["_connection"]).toBe(connection);
    expect(merged["openai"]).not.toBe(block);
    expect(merged["openai"]).toEqual(block);
  });

  test("toString and __proto__ layer keys are replaced whole and stay own data keys", () => {
    const specific = Object.fromEntries([
      ["toString", { b: 2n }],
      ["__proto__", { y: 2n }],
    ]);
    const base = Object.fromEntries([
      ["toString", { a: 1n }],
      ["__proto__", { x: 1n }],
    ]);
    const merged = mergeLlmConfig(specific, base);
    expect(Object.getPrototypeOf(merged)).toBe(Object.prototype);
    for (const [key, value] of [
      ["toString", { b: 2n }],
      ["__proto__", { y: 2n }],
    ] as const) {
      const descriptor = Object.getOwnPropertyDescriptor(merged, key);
      expect(descriptor?.value).toEqual(value);
      expect(descriptor?.writable && descriptor.enumerable && descriptor.configurable).toBe(true);
    }
    expect(Object.keys(merged)).toEqual(["toString", "__proto__"]);
    // A base-only key is copied as an own key too.
    expect(Object.hasOwn(mergeLlmConfig({}, base), "__proto__")).toBe(true);
  });
});
