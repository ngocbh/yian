/**
 * Provider connections: the credentials and headers a model reads from the environment and the
 * store. The factory tests build the model with `chatModelFromConfig` and check what a recording
 * `send` receives (it answers 400, so a test checks the request). The environment table test
 * also builds and calls a model for every provider and connection source, so the factory's reads
 * are held to the same table.
 */

import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { ENTRIES, type Env } from "../../src/defaults.ts";
import { collect } from "../../src/llm/events.ts";
import type { RouteModel } from "../../src/llm/executor.ts";
import { Message, Request, TextPart } from "../../src/llm/messages.ts";
import { ENV_CONNECTION_VARIABLES, PROVIDER_API_KEY_ENV, PROVIDER_BASE_URL_ENV } from "../../src/llm_clients/api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  type ConnectionFaultCode,
  type Credentials,
  OAuthCredentials,
} from "../../src/llm_clients/auth/common.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import {
  azureResourceEndpoint,
  SUPPORTED_LLM_PROVIDERS,
} from "../../src/llm_clients/config.ts";
import {
  type AgentConfig,
  atProviderEndpoint,
  blockProblem,
  callCredentials,
  checkModelConfig,
  bindConnection,
  type Connection,
  connectionCredentials,
  connectionForm,
  connectionRecord,
  connectionView,
  defaultEmbedding,
  embeddingModel,
  envConnectionId,
  envConnections,
  refusedBlock,
  resolveModelConfig,
  resolveRequested,
  splitModelConfig,
} from "../../src/llm_clients/connection.ts";
import { defaultEndpoint, OPENAI_COMPATIBLE } from "../../src/llm_clients/endpoints.ts";
import {
  chatModelFromConfig,
  defaultModelAccess,
  embedderFromConfig,
} from "../../src/llm_clients/factory.ts";
import { requireConcreteSelection, validateLayer } from "../../src/llm_clients/layers.ts";
import type { Send } from "../../src/platform.ts";
import { type LoginFields, seedLogin } from "../helpers/seed_login.ts";

/** The record of a saved connection of `provider`, with `changes` applied. */
const saved = (provider: string, endpoint: string, changes: Record<string, unknown> = {}) => ({
  name: "work",
  id: `c_${"a".repeat(32)}`,
  provider,
  method: "api_key",
  endpoint,
  organization: null,
  project: null,
  header_names: [],
  ...changes,
});
const ANTHROPIC = saved("anthropic", "https://api.anthropic.com");
const OPENAI = saved("openai", "https://api.openai.com/v1");
const HEADER_VALUE = "gw-token-3f9a20c1";

/** Return the error `run` throws, failing the test if it throws none. */
function thrown(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a throw");
}

/** Return the `RangeError` `run` throws, failing the test on any other outcome. */
function rangeError(run: () => unknown): RangeError {
  const error = thrown(run);
  expect(error).toBeInstanceOf(RangeError);
  return error as RangeError;
}

/** Return the error `promise` rejects with, failing the test if it resolves. */
async function rejected(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

/** Return the fields and message of the `ConnectionFault` `promise` rejects with, failing the test on any other outcome. */
async function faultOf(promise: Promise<unknown>) {
  const error = await rejected(promise);
  expect(error).toBeInstanceOf(ConnectionFault);
  const { code, connection, provider, recordedId, currentId, message } = error as ConnectionFault;
  return { code, connection, provider, recordedId, currentId, message };
}

/** The message of the fault of the connection requested as `name`, which the run bound, that is gone. */
const gone = (name: string) => new ConnectionFault({ code: "provider.connection_missing", connection: name }).message;
/** The message of the fault of the connection requested as `name`, which the run bound, that changed. */
const changed = (name: string) => new ConnectionFault({ code: "provider.connection_changed", connection: name }).message;

// Each test's environment: conftest's base (a private store in a fresh directory), changed per test.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-connections-"));
  vars = new Map([["YIAN_AUTH_FILE", join(home, "auth.json")]]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

/** Return the test's store. */
function authStore(): ConnectionStore {
  return new ConnectionStore(null, { env });
}

/**
 * Write the store's file by hand with `connections` by name, each its provider's default and the
 * first the store's unless `defaultName` says otherwise: entries `add` refuses to save.
 */
function writeStore(connections: Record<string, Record<string, unknown>>, defaultName?: string | null): void {
  const entries = Object.entries(connections).map(([name, entry], i) => [
    name,
    { id: `c_${String(i).repeat(32)}`, model: "m", credentials: null, ...entry },
  ]);
  const value = {
    version: 2,
    connections: Object.fromEntries(entries),
    default: defaultName === undefined ? Object.keys(connections)[0]! : defaultName,
    provider_defaults: Object.fromEntries(Object.entries(connections).map(([name, { provider }]) => [provider, name])),
  };
  writeFileSync(authStore().path, JSON.stringify(value), { mode: 0o600 });
}

/** Change fields of the connection saved as `name` in the store's file, as a hand edit does. */
function editStore(name: string, fields: Record<string, unknown>): void {
  const { path } = authStore();
  const data = JSON.parse(readFileSync(path, "utf8"));
  Object.assign(data.connections[name], fields);
  writeFileSync(path, JSON.stringify(data), { mode: 0o600 });
}

/** What a run records of the connection saved as `name`. */
const record = (name: string): Connection => connectionRecord(authStore().get(name)!);

/** The message of the `RangeError` a config on `connection` is refused with; `null` when it is taken. */
function refusal(connection: unknown): string | null {
  const provider = (connection as { provider?: unknown } | null)?.provider;
  const config = { provider: SUPPORTED_LLM_PROVIDERS.includes(provider as never) ? provider : "openai", model: "m" };
  try {
    expect(splitModelConfig({ ...config, _connection: connection })[1]).toEqual(connection as Connection);
    return null;
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return error.message;
  }
}

describe("a recorded connection", () => {
  const ID = "0123456789abcdef".repeat(2);

  test("holds exactly its eight fields, each of its form, whatever its provider", () => {
    for (const connection of [
      ANTHROPIC,
      saved("openai", "https://api.openai.com/v1", { organization: "org-a", project: "proj-a", header_names: ["X-Gateway", "X-Trace"] }),
      saved("openai", "https://chatgpt.com/backend-api/codex", { method: "subscription" }),
      saved("vllm", "http://gpu-box:8000/v1", { method: "none" }),
      saved("azure", "https://r.openai.azure.com/", { name: "env:AZURE_OPENAI_AD_TOKEN", id: `env_${ID}`, method: "ad_token" }),
      // A later yian's provider: a log reads the same everywhere.
      saved("future", "https://api.future.example"),
      // Endpoints an earlier yian saved, though no client can open them: only their shape is checked.
      ...["https://10.0.0.300:8000/v1", "https://gpu.123/v1", "https://xn--a.example/v1"].map((endpoint) => saved("openai", endpoint)),
    ]) {
      expect(connectionForm(connection)).toBe(connection as never);
    }
    const { endpoint: _, ...without } = ANTHROPIC;
    for (const value of [null, [], "work", {}, without, { ...ANTHROPIC, model: "m" }, { ...ANTHROPIC, store_path: "/a" }]) {
      expect(rangeError(() => connectionForm(value)).message).toBe("Invalid recorded connection fields");
    }
  });

  test.each<[string, unknown[]]>([
    ["name", [null, "", "Work", "env:HOME", "sk-DO-NOT-ECHO", 1]],
    ["id", [null, "", "abc", `c_${ID.slice(1)}`, `C_${ID}`, `env_${ID}`]],
    ["provider", [null, "", ["openai"]]],
    ["method", [null, "", "oauth"]],
    // Only a secret could be in a user, a password, a query or a fragment, which no saved or environment one has.
    ["endpoint", [null, "", 5, "https://u:p@a.example/v1", "https://:p@a.example/v1", "https://u@a.example/v1", "https://a.example/v1?key=k", "https://a.example/v1?", "https://a.example/v1#k", "a.example/v1"]],
    ["organization", ["", 5]],
    ["project", ["", 5]],
    ["header_names", [null, "X-Gateway", [""], [5]]],
  ])("refuses another %s, naming the field and no value", (field, values) => {
    for (const value of values) {
      const { message } = rangeError(() => connectionForm({ ...ANTHROPIC, [field]: value }));
      expect(message).toBe(`Invalid recorded connection ${field}`);
    }
  });

  test("has an id of its name's kind", () => {
    const named = { name: "env:ANTHROPIC_API_KEY", id: `env_${ID}` };
    expect(connectionForm({ ...ANTHROPIC, ...named })).toMatchObject(named);
    for (const other of [{ ...named, id: `c_${ID}` }, { id: `env_${ID}` }]) {
      expect(rangeError(() => connectionForm({ ...ANTHROPIC, ...other })).message).toBe("Invalid recorded connection id");
    }
  });

  test("is used only as its provider's, at an endpoint that may carry what it sends", () => {
    const refused: [string, Record<string, unknown>][] = [
      ["provider", { ...ANTHROPIC, provider: "future" }],
      ["provider", { ...ANTHROPIC, provider: "constructor" }],
      ["organization", { ...ANTHROPIC, organization: "org-a" }],
      ["project", { ...ANTHROPIC, project: "proj-a" }],
      ["organization", { ...OPENAI, organization: "has space" }],
      ["header_names", { ...OPENAI, header_names: ["OpenAI-Project"] }],
      ["header_names", { ...ANTHROPIC, header_names: ["Authorization"] }],
      ...[
        "https:api.example",
        "https:///x",
        "ftp://api.example/v1",
        "https://u:p@api.example/v1",
        "https://api.example/v1?key=x",
        "http://api.example/v1",
        "HTTP://api.example/v1",
      ].map((endpoint): [string, Record<string, unknown>] => ["endpoint", { ...OPENAI, endpoint }]),
    ];
    for (const [field, connection] of refused) {
      expect([connection, refusal(connection)]).toEqual([connection, `Invalid recorded connection ${field}`]);
    }
    for (const endpoint of ["HTTPS://API.example/v1", "http://localhost:8000/v1", "HTTP://[::1]/v1"]) {
      expect(refusal({ ...OPENAI, endpoint })).toBeNull();
    }
    // No secret goes there.
    expect(refusal(saved("vllm", "http://gpu-box:8000/v1", { method: "none" }))).toBeNull();
    expect(refusal(saved("vllm", "http://gpu-box:8000/v1"))).toBe("Invalid recorded connection endpoint");
  });

  test("is refused beside another provider", () => {
    const config = { provider: "ollama", model: "m", _connection: ANTHROPIC };
    expect(rangeError(() => splitModelConfig(config)).message).toBe(
      "connection 'work' is a connection of provider anthropic, not ollama",
    );
    // No layer holds one.
    const layer = { provider: "anthropic", model: "m", _connection: ANTHROPIC };
    expect(rangeError(() => validateLayer(layer)).message).toContain('unknown field(s) ["_connection"]');
  });
});

test("azure resource endpoint", () => {
  for (const url of [
    "https://r.openai.azure.com/",
    "https://r.openai.azure.com/openai",
    "https://r.openai.azure.com/openai/v1/",
  ]) {
    expect(azureResourceEndpoint(url)).toBe("https://r.openai.azure.com");
  }
});

describe("whether a connection calls its provider itself", () => {
  const itself = (provider: string, endpoint: string, method = "api_key") =>
    atProviderEndpoint(saved(provider, endpoint, { method }) as Connection);

  test("each provider's own endpoint does, by each way to sign in, and no other server does", () => {
    for (const provider of SUPPORTED_LLM_PROVIDERS.filter((each) => each !== "azure")) {
      expect(itself(provider, defaultEndpoint(provider, "api_key")!)).toBe(true);
      expect(itself(provider, "https://gateway.example.com/v1")).toBe(false);
    }
    const codex = defaultEndpoint("openai", "subscription")!;
    expect([itself("openai", codex, "subscription"), itself("openai", codex)]).toEqual([true, false]);
  });

  test.each([
    ["openai", "https://API.OpenAI.com:443/v1//", true],
    ["openai", "https://api.openai.com/v2", true],
    ["openai", "https://eu.api.openai.com/v1", true],
    ["xai", "https://us-east-1.api.x.ai/v1", true],
    ["glm", "https://api.z.ai/api/coding/paas/v4", true],
    ["openai", "https://api.openai.com.example.org/v1", false],
    ["openai", "https://notapi.openai.com/v1", false],
    ["openai", "https://openai.com/v1", false],
    ["openai", "https://example.org/https://api.openai.com/v1", false],
    ["openai", "https://api.openai.com@example.org/v1", false],
    ["openai", "https://api.openai.com:8443/v1", false],
    ["openai", "api.openai.com/v1", false],
    ["openai", "https://api.x.ai/v1", false],
  ])("%s at %s: %p, as the host is its own, or one below it", (provider, endpoint, own) => {
    expect(itself(provider, endpoint)).toBe(own);
  });

  test.each(["https://res.openai.azure.com/", "https://res.openai.azure.com/openai/v1", "https://gateway.example.com"])(
    "Azure's %s does, as its endpoint is always the customer's resource",
    (endpoint) => {
      expect(itself("azure", endpoint)).toBe(true);
      expect(itself("azure", endpoint, "ad_token")).toBe(true);
    },
  );
});

test("no config takes a credential field or the old record's keys", () => {
  for (const [field, value] of Object.entries({
    api_key: "k",
    organization: "org-abc",
    project: "proj-abc",
    headers: { "X-Gateway": HEADER_VALUE },
    base_url: "https://gateway.example/v1",
    _host_key: true,
    _header_names: ["X-Gateway"],
  })) {
    const config = { provider: "openai", model: "m", [field]: value };
    for (const read of [splitModelConfig, checkModelConfig, (value: AgentConfig) => resolveModelConfig(value, { env })]) {
      const { message } = rangeError(() => read(config));
      expect(message).toContain(field);
      expect(message).not.toContain(HEADER_VALUE);
    }
    const recorded = rangeError(() => requireConcreteSelection(config, { path: "agent" }));
    expect(recorded.message).toContain(field);
  }
});

describe("edge cases", () => {
  test("blockProblem moves one leading key path and keeps the rest whole", () => {
    const extra = "Extra inputs are not permitted";
    expect(blockProblem("node 'chat' llm_config", "openai", `\`openai.temperature\`: ${extra}`, " in 'sub'")).toBe(
      `node 'chat' llm_config.openai.temperature in 'sub': ${extra}`,
    );
    const several = `\`openai.temperature\`: ${extra}; \`openai.top_p\`: ${extra}`;
    expect(blockProblem("llm_config", "openai", several)).toBe(`llm_config.openai: ${several}`);
    expect(blockProblem("llm_config", "", "`openai.temperature`: bad")).toBe("llm_config: `openai.temperature`: bad");
    expect(blockProblem("llm_config", "openai", "no path here", " in 'sub'")).toBe(
      "llm_config.openai in 'sub': no path here",
    );
  });

  const subscription = {
    provider: "openai",
    model: "m",
    openai: { temperature: 0.2 },
    _connection: {
      ...OPENAI,
      method: "subscription",
      endpoint: "https://chatgpt.com/backend-api/codex",
    },
  };

  test("checkModelConfig checks the block against the API the connection reaches", () => {
    expect(rangeError(() => checkModelConfig(subscription)).message).toContain("`openai.temperature`");
  });

  test("checkModelConfig refuses a Chat Completions block on a model routed to the Responses API", () => {
    const routed = { provider: "openrouter", model: "openai/gpt-5-codex", openrouter: { temperature: 0.5 } };
    expect(rangeError(() => checkModelConfig(routed)).message).toBe(
      "The 'openrouter' block mirrors the Chat Completions request, but model 'openai/gpt-5-codex' is routed " +
        "to the Responses API by its name; remove the block, or set api: chat if the model is served through " +
        "Chat Completions.",
    );
    expect(refusedBlock(routed)).toBe(".openrouter");
    const azure = { provider: "azure", model: "prod-codex", azure: { seed: 1n } };
    expect(rangeError(() => checkModelConfig(azure)).message).toContain("model 'prod-codex' is routed to the Responses API");
    // No block, a model on Chat Completions, and OpenAI (always the Responses API) are fine.
    checkModelConfig({ provider: "openrouter", model: "openai/gpt-5-codex" });
    checkModelConfig({ ...routed, openrouter: { temperature: null } });
    checkModelConfig({ ...routed, model: "openai/gpt-5" });
    checkModelConfig({ provider: "openai", model: "gpt-5-codex", openai: { temperature: 0.5 } });
  });

  test("checkModelConfig follows api over the model's name for a Chat Completions block", () => {
    checkModelConfig({ provider: "openrouter", model: "openai/gpt-5-codex", api: "chat", openrouter: { temperature: 0.5 } });
    const responses = { provider: "deepseek", model: "deepseek-chat", api: "responses", deepseek: { temperature: 1 } };
    expect(rangeError(() => checkModelConfig(responses)).message).toBe(
      "The 'deepseek' block mirrors the Chat Completions request, but api: responses sends model " +
        "'deepseek-chat' to the Responses API; remove the block or set api: chat.",
    );
    expect(refusedBlock(responses)).toBe(".deepseek");
    checkModelConfig({ ...responses, deepseek: null });
  });

  test("validateLayer ignores undefined values", () => {
    validateLayer({
      provider: "anthropic",
      model: "m",
      _host_key: undefined,
      sandbox: undefined,
      temperature: undefined,
      modle: undefined,
      _connection: undefined,
    });
  });

  test("constructor as a layer key is unknown", () => {
    expect(rangeError(() => validateLayer({ constructor: "x" })).message).toContain(
      'llm_config has unknown field(s) ["constructor"] (allowed: ',
    );
  });

  test("refusedBlock names the block only when the block alone was refused", () => {
    expect(refusedBlock({ provider: "anthropic", model: 1n })).toBe("");
    expect(refusedBlock({ model: "m" })).toBe("");
    expect(refusedBlock(subscription)).toBe(".openai");
  });
});

test("resolve model config names stray default model", () => {
  vars.set("YIAN_DEFAULT_MODEL", "m");
  expect(rangeError(() => resolveModelConfig({}, { env })).message).toContain(
    "YIAN_DEFAULT_MODEL is set but names no provider",
  );
});

describe("the default embedding model", () => {
  const small = { provider: "openai", model: "text-embedding-3-small" };

  test("is the saved one, which the store keeps as logins change", async () => {
    const store = authStore();
    expect(defaultEmbedding({ env })).toBeNull();

    await store.setDefaultEmbedding("openai/text-embedding-3-small");
    await seedLogin(env, { provider: "anthropic", key: "saved-secret", model: "m" });
    await store.setDefault("anthropic");
    await store.remove("anthropic");

    expect(defaultEmbedding({ env })).toEqual(small);
    expect(store.read().defaultEmbedding).toBe("openai/text-embedding-3-small");
    expect(JSON.parse(readFileSync(store.path, "utf8"))["default_embedding"]).toBe("openai/text-embedding-3-small");
  });

  test("YIAN_DEFAULT_EMBEDDING overrides the saved one", async () => {
    await authStore().setDefaultEmbedding("openai/text-embedding-3-small");
    vars.set("YIAN_DEFAULT_EMBEDDING", "vllm/bge-m3");

    expect(defaultEmbedding({ env })).toEqual({ provider: "vllm", model: "bge-m3" });
  });

  test("refuses a value that isn't provider/model on a provider with embeddings", async () => {
    vars.set("YIAN_DEFAULT_EMBEDDING", "text-embedding-3-small");
    expect(rangeError(() => defaultEmbedding({ env })).message).toBe(
      "YIAN_DEFAULT_EMBEDDING='text-embedding-3-small' is invalid: give it as provider/model",
    );
    vars.set("YIAN_DEFAULT_EMBEDDING", "openai/text\u001b[31m");
    expect(rangeError(() => defaultEmbedding({ env })).message).toEndWith(
      "is invalid: provider/model can't hold control characters",
    );
    expect(() => embeddingModel("open\nai/x")).toThrow("provider/model can't hold control characters");
    expect(() => embeddingModel("openai/x\u0085")).toThrow("provider/model can't hold control characters");
    vars.set("YIAN_DEFAULT_EMBEDDING", "anthropic/claude");
    expect(rangeError(() => defaultEmbedding({ env })).message).toStartWith(
      "YIAN_DEFAULT_EMBEDDING='anthropic/claude' is invalid: provider `anthropic` has no embeddings API",
    );
  });

  test("a store without one reads as before, and one that isn't text is malformed", async () => {
    const store = authStore();
    const write = (value: object) => writeFileSync(store.path, JSON.stringify(value), { mode: 0o600 });
    const empty = { version: 2, connections: {}, default: null, provider_defaults: {} };
    write(empty);
    expect(defaultEmbedding({ env })).toBeNull();

    write({ ...empty, default_embedding: null });
    expect(thrown(() => store.read())).toBeInstanceOf(AuthError);
  });
});

describe("a provider's saved connection this yian can't use is refused, never replaced by an environment key", () => {
  const key = { api_key: "k" };
  const oauth = { access_token: "a", refresh_token: "r", expires_at: 9999999999, account_id: "acct" };
  const codex = "https://chatgpt.com/backend-api/codex";
  const azure = "https://r.openai.azure.com/";
  // `add` refuses these connections, so each is written to the store file as a hand edit could.
  const rows: [string, string, object | null, string][] = [
    ["openai", "none", null, "http://evil.example/v1"],
    ["anthropic", "subscription", oauth, codex],
    ["anthropic", "none", null, "https://evil.example"],
    ["google", "subscription", oauth, codex],
    ["azure", "none", null, azure],
    ["azure", "api_key", key, "HTTPS://r.openai.azure.com/"],
    ["ollama", "api_key", key, "https://gpu-box:11434"],
  ];
  test.each(rows)("%s %s %#", async (provider, method, credentials, endpoint) => {
    writeStore({ [provider]: { provider, method, credentials, endpoint } });
    for (const { variable } of ENV_CONNECTION_VARIABLES) if (!variable.endsWith("_URL")) vars.set(variable, "env-key");
    const { requests, send } = recorder();
    for (const layers of [{ provider, model: "m" }, { connection: provider }, {}]) {
      expect(await faultOf(ask(layers, send))).toMatchObject({
        code: "provider.connection_missing",
        connection: provider,
        currentId: null,
      });
    }
    expect(requests).toEqual([]);
  });
});

describe("binding a start's connection", () => {
  const NONE: ReadonlyMap<string, Connection> = new Map();
  /** Bind `config` to the connections there are now, over what the run has bound. */
  const bind = (config: AgentConfig, table = NONE) => bindConnection(connectionView(authStore(), env), table, config);
  /** The table of a run that bound `name` to the connection saved as `as` now. */
  const bound = (name: string, as = name) => new Map([[name, record(as)]]);
  /** Save `name`, an Anthropic connection unless `fields` says otherwise. */
  const add = (name: string, fields: Partial<LoginFields> = {}) => {
    const { key = `sk-${name}`, headers = {}, provider = "anthropic", model = `m-${name}`, endpoint } = fields;
    return authStore().add(name, { provider, credentials: new ApiKeyCredentials(key, headers), model, endpoint });
  };
  /** The fields of the `ConnectionFault` `run` throws. */
  const fault = (run: () => unknown) => {
    const error = thrown(run);
    expect(error).toBeInstanceOf(ConnectionFault);
    const { code, connection, recordedId, currentId, message } = error as ConnectionFault;
    return { code, connection, recordedId, currentId, message };
  };

  test("gives what each kind of request leaves out, and records its identity without a secret", async () => {
    await add("work", { headers: { "X-Trace": "t-value", "X-Gateway": "g-value" } });
    vars.set("OPENAI_API_KEY", "sk-env-secret").set("YIAN_DEFAULT_MODEL", "fallback");
    const work = record("work");
    expect(work.header_names).toEqual(["X-Gateway", "X-Trace"]);
    const onWork = { provider: "anthropic", model: "m-work", connection: "work", _connection: work };
    expect(bind({})).toEqual(onWork);
    expect(bind({ provider: "anthropic" })).toEqual(onWork);
    expect(bind({ connection: "work" })).toEqual(onWork);
    expect(bind({ model: "other", anthropic: { max_tokens: 5n } })).toEqual({ ...onWork, model: "other", anthropic: { max_tokens: 5n } });
    const openai = bind({ provider: "openai" });
    expect(openai).toMatchObject({ model: "fallback", connection: "env:OPENAI_API_KEY" });
    expect(openai["_connection"]).toEqual(connectionRecord(envConnections(env).connections.get("env:OPENAI_API_KEY")!));
    expect(JSON.stringify([bind({}), openai], (_, value) => (typeof value === "bigint" ? String(value) : value))).not.toMatch(
      /secret|sk-|-value/,
    );
    // The caller compares the two, naming the field at fault.
    expect(bind({ connection: "work", provider: "openai", model: "m" })).toMatchObject({ provider: "openai", _connection: work });
  });

  test("a name the run bound stays on that connection, under any name it has by now", async () => {
    await add("work");
    const table = bound("work");
    await authStore().rename("work", "renamed");
    // Another connection has the name now.
    await add("work");
    expect(bind({ connection: "work" }, table)).toMatchObject({
      connection: "work",
      _connection: { ...table.get("work")!, name: "renamed" },
    });
    expect(bind({ connection: "work" })["_connection"]).toEqual(record("work"));
  });

  test("a rotated key, another model or another spelling of the endpoint is the same connection", async () => {
    await add("work", { endpoint: "https://gw.example/v1" });
    const table = bound("work");
    await add("work", { key: "sk-new", model: "m2", endpoint: "https://gw.example/v1" });
    expect(bind({ connection: "work" }, table)).toMatchObject({ model: "m2", _connection: table.get("work")! });
    editStore("work", { endpoint: "https://GW.example:443/v1/" });
    // As first bound, so every record of the name is the same.
    expect(bind({ connection: "work" }, table)["_connection"]).toEqual(table.get("work")!);
  });

  test.each<[string, string, Record<string, unknown>]>([
    ...SUPPORTED_LLM_PROVIDERS.map((provider): [string, string, Record<string, unknown>] => [
      provider,
      provider === "azure" ? "https://r.openai.azure.com" : "https://old.example/v1",
      { endpoint: provider === "azure" ? "https://other.openai.azure.com" : "https://new.example/v1" },
    ]),
    ["openai", "https://old.example/v1", { organization: "org-b" }],
    ["openai", "https://old.example/v1", { project: "proj-b" }],
    ["vllm", "https://old.example/v1", { method: "none", credentials: null }],
  ])("a %s connection at %s edited by hand under its id has changed: %j", async (provider, endpoint, edit) => {
    const key = provider === "ollama" ? {} : { key: "sk-saved" };
    const id = await seedLogin(env, { provider, ...key, model: "m", endpoint });
    const table = bound(provider);
    const { requests, send } = recorder();
    const config = bind({ connection: provider }, table);
    editStore(provider, edit);
    const expected = { code: "provider.connection_changed", connection: provider, recordedId: id, currentId: id };
    expect(fault(() => bind({ connection: provider }, table))).toMatchObject(expected);
    // Nor does a call it was bound for go out.
    expect(await faultOf(ask(config, send))).toMatchObject(expected);
    expect(requests).toEqual([]);
  });

  test("its header names are part of it, and their values aren't", async () => {
    await add("work", { headers: { "X-Gateway": "a" } });
    const table = bound("work");
    await add("work", { headers: { "X-Gateway": "b" } });
    expect(bind({ connection: "work" }, table)["_connection"]).toEqual(table.get("work")!);
    editStore("work", { credentials: { api_key: "k", headers: { "X-Other": "a" } } });
    expect(fault(() => bind({ connection: "work" }, table)).code).toBe("provider.connection_changed");
  });

  test("one removed is missing; one added again under its name is another", async () => {
    await add("work");
    const table = bound("work");
    const recordedId = table.get("work")!.id;
    await authStore().remove("work");
    expect(fault(() => bind({ connection: "work" }, table))).toEqual({
      code: "provider.connection_missing",
      connection: "work",
      recordedId,
      currentId: null,
      message: gone("work"),
    });
    const { connection } = await add("work");
    expect(fault(() => bind({ connection: "work" }, table))).toEqual({
      code: "provider.connection_changed",
      connection: "work",
      recordedId,
      currentId: connection.id,
      message: changed("work"),
    });
  });

  test("an environment connection is the one it was while its variable, endpoint and secret are", () => {
    vars.set("XAI_API_KEY", "sk-1").set("YIAN_DEFAULT_MODEL", "m");
    const { _connection } = bind({ provider: "xai" }) as { _connection: Connection };
    const table = new Map([["env:XAI_API_KEY", _connection]]);
    expect(bind({ provider: "xai" }, table)["_connection"]).toEqual(_connection);
    vars.set("XAI_API_KEY", "sk-2");
    expect(fault(() => bind({ provider: "xai" }, table))).toMatchObject({
      code: "provider.connection_changed",
      message: changed("env:XAI_API_KEY"),
    });
    vars.delete("XAI_API_KEY");
    expect(fault(() => bind({ connection: "env:XAI_API_KEY" }, table))).toMatchObject({
      code: "provider.connection_missing",
      currentId: null,
      message: gone("env:XAI_API_KEY"),
    });
  });

  test("a provider with none asks for its key, and one whose variables are refused says why", () => {
    expect(fault(() => bind({ provider: "xai", model: "m" }))).toEqual({
      code: "provider.connection_missing",
      connection: "env:XAI_API_KEY",
      recordedId: null,
      currentId: null,
      message:
        "API key for provider 'xai' is not set. Please set the XAI_API_KEY environment variable (e.g. add " +
        "XAI_API_KEY=your_key to your .env file), or run `yian connection add NAME --provider xai`.",
    });
    expect(fault(() => bind({ provider: "azure", model: "m" })).message).toBe(
      "provider azure has no credential; run `yian connection add NAME --provider azure`, set AZURE_OPENAI_API_KEY, or " +
        "set AZURE_OPENAI_AD_TOKEN and name it as the connection env:AZURE_OPENAI_AD_TOKEN",
    );
    vars.set("XAI_API_KEY", "sk-secret").set("ANTHROPIC_API_KEY", "sk-secret").set("ANTHROPIC_BASE_URL", "http://u:pw@gw.example");
    const refused = fault(() => bind({ provider: "anthropic", model: "m" }));
    expect(refused).toMatchObject({ code: "provider.connection_missing", connection: "env:ANTHROPIC_API_KEY" });
    expect(refused.message).toStartWith("The environment connection env:ANTHROPIC_API_KEY can't be used: ANTHROPIC_BASE_URL");
    expect(refused.message).not.toMatch(/secret|pw|gw\.example/);
  });

  test("a config that names nothing is no fault, and one that nothing gives a model has none", () => {
    expect(rangeError(() => bind({})).message).toStartWith("No model is set; ");
    vars.set("XAI_API_KEY", "sk-1");
    // The caller refuses it, once it has compared the providers.
    expect(bind({ provider: "xai" })).toMatchObject({ provider: "xai", model: null, connection: "env:XAI_API_KEY" });
    for (const config of [{ provider: "xai" }, { provider: "openai", connection: "env:XAI_API_KEY" }]) {
      const { message } = rangeError(() => resolveModelConfig(config, { env }));
      expect(message).toStartWith(`No model is set for provider '${config.provider}'; `);
    }
  });
});

test("resolve model config keeps the connection a config is bound to, reading nothing", async () => {
  // Any read of the environment fails the test.
  const unread: Env = (name) => {
    throw new Error(`read ${name}`);
  };
  const pinned = { provider: "anthropic", model: "m", connection: "work", _connection: ANTHROPIC };
  expect(resolveModelConfig(pinned, { env: unread })).toEqual(pinned);
  expect(rangeError(() => resolveModelConfig({ ...pinned, model: null }, { env: unread })).message).toStartWith(
    "No model is set for provider 'anthropic'",
  );

  await seedLogin(env, { provider: "anthropic", key: "saved-secret", model: "m" });
  expect(resolveModelConfig({ provider: "anthropic", model: "m" }, { env })).toEqual({
    provider: "anthropic",
    model: "m",
    connection: "anthropic",
    _connection: record("anthropic"),
  });
  expect(rangeError(() => resolveModelConfig({ connection: "anthropic", provider: "openai", model: "m" }, { env })).message).toBe(
    "connection 'anthropic' is a connection of provider anthropic, not openai",
  );
  // Without a store, only the environment's.
  expect(thrown(() => resolveModelConfig({ provider: "anthropic", model: "m" }, { env, store: false }))).toBeInstanceOf(
    ConnectionFault,
  );
});

test("connection credentials per provider", async () => {
  const id = await seedLogin(env, { provider: "anthropic", key: "saved-anth-key", model: "m" });
  const pinned = record("anthropic");
  const read = (connection: Connection) => connectionCredentials(connection, { env });
  const keyOf = async (connection: Connection) => ((await read(connection)).credentials as ApiKeyCredentials).apiKey;

  expect((await read(pinned)).endpoint).toBe("https://api.anthropic.com");
  expect(await keyOf(pinned)).toBe("saved-anth-key");

  // A rotated key keeps the id, so a run on it goes on with the new key.
  expect(await seedLogin(env, { provider: "anthropic", key: "rotated-key", model: "m2" })).toBe(id);
  expect(await keyOf(pinned)).toBe("rotated-key");

  // Another endpoint is another connection, even under the same name.
  await seedLogin(env, { provider: "anthropic", key: "other-key", model: "m", endpoint: "https://gw.example" });
  const names = { connection: "anthropic", provider: "anthropic", recordedId: id };
  expect(await faultOf(read(pinned))).toEqual({
    ...names,
    code: "provider.connection_changed",
    message: changed("anthropic"),
    currentId: authStore().read().connections[0]!.id,
  });
  // A fault says the name the run requests it by too, as after a rebind.
  const asked = await faultOf(connectionCredentials(pinned, { env, name: "lead" }));
  const both = { code: "provider.connection_changed", connection: "lead", standsFor: "anthropic" } as const;
  expect(asked).toMatchObject({ code: both.code, connection: "lead", message: new ConnectionFault(both).message });
  await authStore().remove("anthropic");
  expect(await faultOf(read(pinned))).toEqual({
    ...names,
    code: "provider.connection_missing",
    message: gone("anthropic"),
    currentId: null,
  });
});

describe("an environment connection's key goes to the endpoint set beside it", () => {
  const KEY = "env-key-5d20";
  /** What a call on the environment connection `name`, bound as it is now, sends, and where: its access with its secret shown. */
  const read = async (name: string, bound = connectionRecord(envConnections(env).connections.get(name)!)) => {
    const { credentials, ...access } = await connectionCredentials(bound, { env });
    return { ...access, key: credentials === null ? null : (credentials as ApiKeyCredentials).apiKey };
  };

  test("each variable's, as its env: connection names it", async () => {
    for (const { variable, provider, method } of ENV_CONNECTION_VARIABLES) {
      for (const url of [null, "https://env-host.example/base"]) {
        vars = new Map([["YIAN_AUTH_FILE", join(home, "auth.json")]]);
        if (method !== "none") vars.set(variable, KEY);
        const base = PROVIDER_BASE_URL_ENV[provider];
        if (url !== null && base !== undefined) vars.set(base, url);
        if (provider === "azure" && url === null) continue;
        const { endpoint } = envConnections(env).connections.get(`env:${variable}`)!;
        expect([variable, url, await read(`env:${variable}`)]).toEqual([
          variable,
          url,
          { endpoint, key: method === "none" ? null : KEY },
        ]);
        if (url !== null && base !== undefined) expect(endpoint).toBe(url);
      }
    }
  });

  test("Ollama's user name and password are its URL's, which goes without them", async () => {
    vars.set("OLLAMA_BASE_URL", "http://user:p%40ss@localhost:11434/v1");
    expect(await read("env:OLLAMA_BASE_URL")).toEqual({ endpoint: "http://localhost:11434", key: null, basic: ["user", "p@ss"] });
  });

  test("one changed, unset or refused since it was bound is a fault that names variables only", async () => {
    vars.set("ANTHROPIC_API_KEY", KEY);
    const name = "env:ANTHROPIC_API_KEY";
    const bound = connectionRecord(envConnections(env).connections.get(name)!);
    const names = { provider: "anthropic", connection: name, recordedId: bound.id };
    vars.set("ANTHROPIC_BASE_URL", "https://gw.example");
    expect(await faultOf(read(name, bound))).toEqual({
      ...names,
      code: "provider.connection_changed",
      message: changed(name),
      currentId: envConnections(env).connections.get(name)!.id,
    });
    vars.set("ANTHROPIC_BASE_URL", "http://user:pw-3c11@gw.example");
    const missing = { ...names, code: "provider.connection_missing", currentId: null } as const;
    const refused = await faultOf(read(name, bound));
    expect(refused).toMatchObject(missing);
    expect(refused.message).toStartWith(`The environment connection ${name} can't be used: ANTHROPIC_BASE_URL must be`);
    for (const value of ["pw-3c11", "gw.example", KEY]) expect(refused.message).not.toContain(value);
    vars.delete("ANTHROPIC_API_KEY");
    expect(await faultOf(read(name, bound))).toEqual({
      ...missing,
      message: gone(name),
    });
    // Nor does a value that can't go in a header.
    vars.delete("ANTHROPIC_BASE_URL");
    vars.set("ANTHROPIC_API_KEY", `${KEY}\nX-Other: 1`);
    expect((await faultOf(read(name))).message).toBe(`The environment connection ${name} can't be used: Invalid API key credential`);
  });
});

test("a recorded connection that isn't what the store says is refused, so no field of it is trusted", async () => {
  const id = await seedLogin(env, {
    provider: "openai",
    key: "sk-saved",
    headers: { "X-Gateway": "gw" },
    model: "gpt-x",
    organization: "org-a",
    endpoint: "https://gw.example/v1",
  });
  const recorded = record("openai");
  await connectionCredentials(recorded, { env });
  for (const change of [
    { endpoint: "https://evil.example/v1" },
    { organization: "org-b" },
    { project: "proj" },
    { header_names: ["X-Other"] },
    { header_names: [] },
    { provider: "anthropic" },
    { method: "none" as const },
  ]) {
    expect(await faultOf(connectionCredentials({ ...recorded, ...change }, { env }))).toEqual({
      code: "provider.connection_changed",
      message: changed("openai"),
      connection: "openai",
      provider: change.provider ?? "openai",
      recordedId: id,
      currentId: id,
    });
  }
  // Its name is only what it was saved as then.
  await authStore().rename("openai", "other");
  expect((await connectionCredentials(recorded, { env })).endpoint).toBe("https://gw.example/v1");
});

test("a pinned connection is read from the store given", async () => {
  const login = { provider: "anthropic", model: "m" };
  await seedLogin(env, { ...login, key: "sk-recorded" });
  const recorded = record("anthropic");

  // The same store at another path: the id finds its connection.
  mkdirSync(join(home, "moved"), { mode: 0o700 });
  const moved = new ConnectionStore(join(home, "moved", "auth.json"));
  copyFileSync(authStore().path, moved.path);
  const { credentials } = await connectionCredentials(recorded, { env, store: moved });
  expect((credentials as ApiKeyCredentials).apiKey).toBe("sk-recorded");

  // Another store doesn't have it, and nothing opens the one that does.
  const empty = new ConnectionStore(join(home, "moved", "other.json"));
  const another = new ConnectionStore(join(home, "moved", "another.json"));
  await seedLogin(another.path, { ...login, key: "sk-another" });
  for (const [store, code] of [[empty, "missing"], [another, "changed"], [false, "missing"]] as const) {
    const fault = await faultOf(connectionCredentials(recorded, { env, store }));
    expect([fault.code, fault.message]).toEqual([
      `provider.connection_${code}`,
      code === "missing" ? gone("anthropic") : changed("anthropic"),
    ]);
  }
  vars.set("YIAN_AUTH_FILE", empty.path);
  expect((await rejected(connectionCredentials(recorded, { env }))).message).toBe(gone("anthropic"));
});

test("without a store, there is no saved default embedding model", async () => {
  await authStore().setDefaultEmbedding("openai/saved-embedding");
  expect(defaultEmbedding({ env })).toEqual({ provider: "openai", model: "saved-embedding" });
  expect(defaultEmbedding({ env, store: false })).toBeNull();
});

/** One request a `recorder` received. */
interface Sent {
  url: string;
  headers: Headers;
}

/** A `send` that records each request and answers it 400, so a test checks the request, not a reply. */
function recorder(): { requests: Sent[]; send: Send } {
  const requests: Sent[] = [];
  const send: Send = async (input, init) => {
    requests.push({ url: String(input), headers: new Headers(init.headers) });
    return new Response(JSON.stringify({ error: { message: "refused" } }), {
      status: 400,
      headers: { "content-type": "application/json" },
    });
  };
  return { requests, send };
}

const BUILD = { nodeId: "n", signal: new AbortController().signal };
const HI = new Request({ messages: [new Message({ role: "user", parts: [new TextPart("hi")] })] });

/** Build `config` with `send` and ask it "hi"; the recorder's 400 is swallowed. */
async function ask(config: Record<string, unknown>, send: Send): Promise<void> {
  const model = await chatModelFromConfig(config, { env, send, onWarning: () => {} });
  await collect(model.stream(HI)).catch(() => null);
}

/** The values of `names` in `headers`, by lower-case name; a missing header is `null`. */
function picked(headers: Headers, names: string[]): Record<string, string | null> {
  return Object.fromEntries(names.map((name) => [name, headers.get(name)]));
}

const ANTHROPIC_URL = "https://api.anthropic.com/v1/messages";
const SAVED_HEADER = "saved-gw-7c2e91";
const SETTING_HEADERS = ["openai-organization", "openai-project", "x-gateway"];

/** Remove every provider key and endpoint variable the factory tests could pick up. */
function noProviderKeys(): void {
  for (const name of ["OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"]) vars.delete(name);
}

/** Save an OpenAI key login with organization, project and an `X-Gateway` header. */
function saveOpenAIWithSettings(options: { makeDefault?: boolean } = {}): Promise<string> {
  return seedLogin(env, {
    provider: "openai",
    key: "sk-saved-4b1f",
    headers: { "X-Gateway": SAVED_HEADER },
    model: "gpt-x",
    organization: "org-saved",
    project: "proj-saved",
    ...options,
  });
}

test("non-OpenAI connection adds no OpenAI route", async () => {
  vars.set("ANTHROPIC_API_KEY", "env-key");
  const { requests, send } = recorder();
  await ask(resolveModelConfig({ provider: "anthropic", model: "m" }, { env }), send);
  expect(requests.map(({ url, headers }) => [url, headers.get("x-api-key")])).toEqual([[ANTHROPIC_URL, "env-key"]]);
});

describe("a saved connection's calls go to its endpoint with its credential, never the environment's", () => {
  const ENV_SECRET = "env-secret-5d20";

  /** Set every key and token variable to `ENV_SECRET`, and every URL variable to another host. */
  function setEnvironment(): void {
    for (const { variable } of ENV_CONNECTION_VARIABLES) vars.set(variable, ENV_SECRET);
    for (const variable of Object.values(PROVIDER_BASE_URL_ENV)) vars.set(variable, "https://env-host.example");
    vars.set("OLLAMA_BASE_URL", `http://user:${ENV_SECRET}@127.0.0.1:11434`);
    vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
  }

  /** Assert that `request` went to `endpoint` without anything the environment holds. */
  function expectOwn(request: Sent, endpoint: string): void {
    expect(request.url).toStartWith(endpoint);
    const sent = JSON.stringify([request.url, ...request.headers]);
    for (const value of [ENV_SECRET, btoa(`user:${ENV_SECRET}`), "env-host"]) expect(sent).not.toContain(value);
  }

  const rows: [string, string | undefined, string][] = [
    ["vllm", undefined, "http://evil.example:8000/v1"],
    ["ollama", undefined, "http://evil.example:11434"],
    ...SUPPORTED_LLM_PROVIDERS.filter((provider) => provider !== "ollama").map((provider): [string, string, string] => [
      provider,
      "saved-key",
      provider === "azure" ? "https://r.openai.azure.com" : "https://gw.example/v1",
    ]),
  ];
  test.each(rows)("%s, key %j", async (provider, key, endpoint) => {
    await seedLogin(env, { provider, ...(key !== undefined && { key }), model: "m", endpoint });
    setEnvironment();
    const { requests, send } = recorder();
    await ask({ provider, model: "m" }, send);
    expect(requests).toHaveLength(1);
    expectOwn(requests[0]!, endpoint);
    if (key !== undefined) expect(JSON.stringify([...requests[0]!.headers])).toContain(key);
    // As a run binds it, too, and as an embedding model's client.
    const bound = resolveModelConfig({ provider, model: "m" }, { env });
    const model = await chatModelFromConfig(bound, { env, send, onWarning: () => {} });
    await collect(model.stream(HI)).catch(() => null);
    expectOwn(requests[1]!, endpoint);
    if (!OPENAI_COMPATIBLE.includes(provider)) return;
    const embed = await embedderFromConfig({ provider, model: "e" }, { env, send });
    await embed(["hi"], { signal: BUILD.signal }).catch(() => null);
    expectOwn(requests[2]!, endpoint);
  });

  test("no variable is read for a route but Azure's API version", async () => {
    for (const [provider, key, endpoint] of rows) {
      await seedLogin(env, { provider, ...(key !== undefined && { key }), model: "m", endpoint });
      const bound = resolveModelConfig({ provider, model: "m" }, { env });
      setEnvironment();
      const read = new Set<string>();
      const recording: Env = (name) => {
        read.add(name);
        return env(name);
      };
      const connections = authStore();
      const model = await chatModelFromConfig(bound, {
        env: recording,
        connections,
        onWarning: () => {},
      });
      expect(model).toBeDefined();
      const limits = new Set<string>(ENTRIES.map((entry) => entry.variable));
      expect([...read].filter((name) => !limits.has(name) && name !== "HOME")).toEqual(
        provider === "azure" ? ["OPENAI_API_VERSION"] : [],
      );
      for (const name of [...Object.values(PROVIDER_BASE_URL_ENV)]) vars.delete(name);
    }
  });

  test("the key and the endpoint come from one read, so a connection replaced meanwhile mixes neither", async () => {
    const saved = { provider: "anthropic", model: "m" };
    await seedLogin(env, { ...saved, key: "sk-old", headers: { "X-Gateway": "gw-old" }, endpoint: "https://old.example" });
    const config = resolveModelConfig(saved, { env });
    const { credentials } = ConnectionStore.prototype;
    const reads = spyOn(ConnectionStore.prototype, "credentials").mockImplementation(async function (
      this: ConnectionStore,
      ...args: Parameters<typeof credentials>
    ) {
      const stored = await credentials.apply(this, args);
      await seedLogin(env, { ...saved, key: "sk-new", headers: { "X-Gateway": "gw-new" }, endpoint: "https://new.example" });
      return stored;
    });
    const { requests, send } = recorder();
    try {
      await ask(config, send);
      expect(requests.map(({ url, headers }) => [url, headers.get("x-api-key"), headers.get("x-gateway")])).toEqual([
        ["https://old.example/v1/messages", "sk-old", "gw-old"],
      ]);
      // The next build finds the replacement, another connection, and sends nothing.
      expect((await faultOf(ask(config, send))).message).toBe(changed("anthropic"));
      expect(requests).toHaveLength(1);
    } finally {
      reads.mockRestore();
    }
  });

  test("one removed or replaced between the bind and the read sends nothing, the environment's key least of all", async () => {
    const saved = { provider: "anthropic", model: "m", endpoint: "https://old.example" };
    const { credentials } = ConnectionStore.prototype;
    const edits: [string, () => Promise<unknown>][] = [
      ["provider.connection_missing", () => authStore().remove("anthropic")],
      [
        "provider.connection_changed",
        () => seedLogin(env, { ...saved, key: "sk-new", endpoint: "https://new.example" }),
      ],
    ];
    setEnvironment();
    for (const [code, edit] of edits) {
      await seedLogin(env, { ...saved, key: "sk-old" });
      const config = resolveModelConfig({ provider: "anthropic", model: "m" }, { env });
      const reads = spyOn(ConnectionStore.prototype, "credentials").mockImplementation(async function (
        this: ConnectionStore,
        ...args: Parameters<typeof credentials>
      ) {
        await edit();
        return credentials.apply(this, args);
      });
      const { requests, send } = recorder();
      try {
        expect((await faultOf(ask(config, send))).code).toBe(code as ConnectionFaultCode);
      } finally {
        reads.mockRestore();
      }
      expect(requests).toEqual([]);
    }
  });
});

test("an environment key's calls go to its provider's endpoint, whatever another provider's variable says", async () => {
  for (const { variable, provider } of ENV_CONNECTION_VARIABLES) {
    for (const each of Object.values(PROVIDER_BASE_URL_ENV)) vars.set(each, "https://elsewhere.example");
    const base = PROVIDER_BASE_URL_ENV[provider];
    if (base !== undefined) vars.set(base, "https://env-host.example/base");
    for (const each of ENV_CONNECTION_VARIABLES) if (each.method !== "none") vars.delete(each.variable);
    vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
    const keyless = variable === base;
    if (!keyless) vars.set(variable, "env-key-5d20");
    const { requests, send } = recorder();
    // Azure's AD token is no default, so it is named.
    await ask({ provider, model: "m", connection: `env:${variable}` }, send);
    expect(requests).toHaveLength(1);
    const { origin } = new URL(requests[0]!.url);
    expect([variable, origin]).toEqual([
      variable,
      base === undefined ? new URL(defaultEndpoint(provider, "api_key")!).origin : "https://env-host.example",
    ]);
    expect(JSON.stringify([...requests[0]!.headers]).includes("env-key-5d20")).toBe(!keyless);
  }
});

test("saved key reaches the client", async () => {
  await seedLogin(env, { provider: "anthropic", key: "saved-anth-key", model: "claude-x", makeDefault: false });
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "claude-x" }, send);
  vars.set("ANTHROPIC_API_KEY", "env-key");
  await ask({ provider: "anthropic", model: "claude-x" }, send);
  expect(requests).toHaveLength(2);
  for (const { url, headers } of requests) {
    expect(url).toBe(ANTHROPIC_URL);
    expect(headers.get("x-api-key")).toBe("saved-anth-key");
  }
});

test("env key used without saved login", async () => {
  vars.set("ANTHROPIC_API_KEY", "env-key");
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "claude-x" }, send);
  expect(requests.map(({ headers }) => headers.get("x-api-key"))).toEqual(["env-key"]);
});

test("azure saved login reaches client", async () => {
  await seedLogin(env, {
    provider: "azure",
    key: "az-key",
    model: "dep",
    endpoint: "https://r.openai.azure.com/",
    makeDefault: false,
  });
  vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
  vars.set("AZURE_OPENAI_API_KEY", "az-env-key");
  vars.set("AZURE_OPENAI_ENDPOINT", "https://other.openai.azure.com");
  const { requests, send } = recorder();
  await ask({ provider: "azure" }, send);
  await ask({ connection: "env:AZURE_OPENAI_API_KEY", model: "dep" }, send);
  const path = "openai/deployments/dep/chat/completions?api-version=2025-03-01-preview";
  expect(requests.map(({ url, headers }) => [url, headers.get("api-key")])).toEqual([
    [`https://r.openai.azure.com/${path}`, "az-key"],
    [`https://other.openai.azure.com/${path}`, "az-env-key"],
  ]);
});

test("saved OpenAI settings reach the client", async () => {
  noProviderKeys();
  await saveOpenAIWithSettings();
  const reads = spyOn(ConnectionStore.prototype, "credentials");
  try {
    const { requests, send } = recorder();
    await ask({ provider: "openai", model: "gpt-x" }, send);
    expect(picked(requests[0]!.headers, [...SETTING_HEADERS, "authorization"])).toEqual({
      "openai-organization": "org-saved",
      "openai-project": "proj-saved",
      "x-gateway": SAVED_HEADER,
      authorization: "Bearer sk-saved-4b1f",
    });
    // Read once, at build, so the model's calls all send the key it was built with.
    expect(reads).toHaveBeenCalledTimes(1);
  } finally {
    reads.mockRestore();
  }
});

describe("one read of the key per model", () => {
  test("each model of a run reads its own connection once, however many calls it makes", async () => {
    noProviderKeys();
    await seedLogin(env, { provider: "anthropic", key: "sk-ant", model: "claude-x", makeDefault: false });
    await saveOpenAIWithSettings({ makeDefault: false });
    const reads = spyOn(ConnectionStore.prototype, "credentials");
    try {
      const access = defaultModelAccess(env);
      for (const provider of ["anthropic", "openai", "anthropic"]) {
        await access.createModel({ provider, model: "m" }, BUILD);
      }
      expect(reads).toHaveBeenCalledTimes(3);
      const { requests, send } = recorder();
      const model = await chatModelFromConfig({ provider: "openai", model: "gpt-x" }, { env, send, onWarning: () => {} });
      for (let i = 0; i < 3; i++) await collect(model.stream(HI)).catch(() => null);
      expect(requests).toHaveLength(3);
      expect(reads).toHaveBeenCalledTimes(4);
    } finally {
      reads.mockRestore();
    }
  });

  test("a model finishes on the key it read, and the next one gets the rotated key, or is refused once it is gone", async () => {
    noProviderKeys();
    for (const provider of ["anthropic", "openai", "xai"]) {
      const saved = { provider, model: "m" };
      const id = await seedLogin(env, { ...saved, key: "sk-old" });
      const config = resolveModelConfig(saved, { env });
      const { requests, send } = recorder();
      const build = () => chatModelFromConfig(config, { env, send, onWarning: () => {} });
      const call = (model: RouteModel) => collect(model.stream(HI)).catch(() => null);
      const first = await build();
      await call(first);
      expect(await seedLogin(env, { ...saved, key: "sk-new" })).toBe(id);
      await call(first);
      const second = await build();
      await authStore().remove(provider);
      await call(first);
      await call(second);
      const sent = requests.map(({ headers }) => headers.get("x-api-key") ?? headers.get("authorization")!.slice(7));
      expect(sent).toEqual(["sk-old", "sk-old", "sk-old", "sk-new"]);
      expect((await faultOf(build())).message).toBe(gone(provider));
    }
  });

  test("a config bound to the environment's server stays there, whatever is saved since", async () => {
    vars.set("OLLAMA_BASE_URL", "http://127.0.0.1:9");
    const config = resolveModelConfig({ provider: "ollama", model: "l" }, { env });
    await seedLogin(env, { provider: "ollama", model: "l", endpoint: "http://gpu-box:11434" });
    const model = (await defaultModelAccess(env).createModel(config, BUILD)) as RouteModel;
    expect(model.route.baseUrl).toBe("http://127.0.0.1:9");
    const fresh = await chatModelFromConfig({ provider: "ollama", model: "l" }, { env });
    expect(fresh.route.baseUrl).toBe("http://gpu-box:11434");
  });
});

test("saved OpenAI ids without headers read the credentials once, at build", async () => {
  // The key is read once at build, for the replay account.
  noProviderKeys();
  await seedLogin(env, { provider: "openai", key: "sk-saved", model: "gpt-x", organization: "org-saved" });
  const reads = spyOn(ConnectionStore.prototype, "credentials");
  try {
    const { requests, send } = recorder();
    const model = await chatModelFromConfig({ provider: "openai", model: "gpt-x" }, { env, send, onWarning: () => {} });
    expect(reads).toHaveBeenCalledTimes(1);
    await collect(model.stream(HI)).catch(() => null);
    expect(picked(requests[0]!.headers, SETTING_HEADERS)).toEqual({
      "openai-organization": "org-saved",
      "openai-project": null,
      "x-gateway": null,
    });
  } finally {
    reads.mockRestore();
  }
});

test("saved Anthropic headers reach the client", async () => {
  noProviderKeys();
  await seedLogin(env, { provider: "anthropic", key: "sk-ant", headers: { "X-Gateway": SAVED_HEADER }, model: "m" });
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "m" }, send);
  expect(picked(requests[0]!.headers, ["x-api-key", "x-gateway"])).toEqual({
    "x-api-key": "sk-ant",
    "x-gateway": SAVED_HEADER,
  });
});

test("environment keys never get saved settings", async () => {
  noProviderKeys();
  await saveOpenAIWithSettings({ makeDefault: false });
  await seedLogin(env, {
    provider: "azure",
    key: "az-saved",
    headers: { "X-Gateway": SAVED_HEADER },
    model: "dep",
    endpoint: "https://r.openai.azure.com/",
    makeDefault: false,
  });
  vars.set("GOOGLE_API_KEY", "env-key");
  vars.set("AZURE_OPENAI_API_KEY", "az-env-key");
  vars.set("AZURE_OPENAI_ENDPOINT", "https://other.openai.azure.com/");
  vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
  const { requests, send } = recorder();
  await ask({ provider: "google", model: "g" }, send);
  await ask({ connection: "env:AZURE_OPENAI_API_KEY", model: "dep" }, send);
  expect(requests).toHaveLength(2);
  for (const { headers } of requests) {
    expect(picked(headers, SETTING_HEADERS)).toEqual({
      "openai-organization": null,
      "openai-project": null,
      "x-gateway": null,
    });
  }
});

test("resaving the login with another key fails the build; resaving it unchanged doesn't", async () => {
  noProviderKeys();
  await saveOpenAIWithSettings();
  const recorded = resolveModelConfig({ provider: "openai", model: "gpt-x" }, { env });
  await saveOpenAIWithSettings();
  await chatModelFromConfig(recorded, { env, onWarning: () => {} });
  await seedLogin(env, { provider: "openai", key: "sk-other", model: "gpt-x", organization: "org-saved" });
  const { requests, send } = recorder();
  const error = await rejected(chatModelFromConfig(recorded, { env, send, onWarning: () => {} }));
  expect(error).toBeInstanceOf(ConnectionFault);
  expect(error.message).toBe(changed("openai"));
  expect(requests).toEqual([]);
});

describe("saved headers must match the recorded names", () => {
  test.each([[["X-Other"]], [["X-Gateway", "X-Trace"]], [[]]])("%p", async (names) => {
    noProviderKeys();
    await seedLogin(env, { provider: "anthropic", key: "sk-ant", headers: { "X-Gateway": SAVED_HEADER }, model: "m" });
    const recorded = resolveModelConfig({ provider: "anthropic", model: "m" }, { env });
    const other = { ...recorded, _connection: { ...(recorded["_connection"] as Connection), header_names: names } };
    const { requests, send } = recorder();
    const error = await rejected(chatModelFromConfig(other, { env, send, onWarning: () => {} }));
    expect(error).toBeInstanceOf(ConnectionFault);
    expect(error.message).toBe(changed("anthropic"));
    expect(error.message).not.toContain(SAVED_HEADER);
    expect(requests).toEqual([]);
  });
});

/** An environment that sets `vars`, and nothing else. */
function envOf(vars: Readonly<Record<string, string>>): Env {
  return (name) => (Object.hasOwn(vars, name) ? vars[name] : undefined);
}

/** Each connection's name, provider, method and endpoint. */
function rows(connections: Iterable<{ name: string; provider: string; method: string; endpoint: string }>) {
  return Array.from(connections, ({ name, provider, method, endpoint }) => [name, provider, method, endpoint]);
}

const LOCAL_SERVERS = [
  ["env:OLLAMA_BASE_URL", "ollama", "none", "http://localhost:11434"],
  ["env:VLLM_BASE_URL", "vllm", "none", "http://localhost:8000/v1"],
];

describe("environment connections", () => {
  test("each set key variable is an env: connection at its provider's endpoint, in listing order", () => {
    const { connections, refused } = envConnections(
      envOf({
        OPENAI_API_KEY: "sk-openai-secret",
        ANTHROPIC_API_KEY: "sk-ant-secret",
        GOOGLE_API_KEY: "g-own-secret",
        GEMINI_API_KEY: "g-fallback-secret",
        DASHSCOPE_CN_API_KEY: "d-secret",
      }),
    );
    expect(rows(connections.values())).toEqual([
      ["env:OPENAI_API_KEY", "openai", "api_key", "https://api.openai.com/v1"],
      ["env:ANTHROPIC_API_KEY", "anthropic", "api_key", "https://api.anthropic.com"],
      ["env:GOOGLE_API_KEY", "google", "api_key", "https://generativelanguage.googleapis.com"],
      ["env:GEMINI_API_KEY", "google", "api_key", "https://generativelanguage.googleapis.com"],
      ["env:DASHSCOPE_CN_API_KEY", "qwen-cn", "api_key", "https://dashscope.aliyuncs.com/compatible-mode/v1"],
      ...LOCAL_SERVERS,
    ]);
    expect(refused.size).toBe(0);
    for (const [name, connection] of connections) {
      expect(connection.name).toBe(name);
      expect(connection.id).toMatch(/^env_[0-9a-f]{32}$/);
      expect([connection.organization, connection.project, connection.headerNames, connection.model]).toEqual([
        null,
        null,
        [],
        null,
      ]);
      expect(Object.isFrozen(connection) && Object.isFrozen(connection.headerNames)).toBe(true);
      expect(JSON.stringify(connection)).not.toContain("secret");
    }
  });

  test("the id hashes the variable, the endpoint and the secret, so it changes when any does", () => {
    const id = (vars: Record<string, string>, name: string) => envConnections(envOf(vars)).connections.get(name)!.id;
    const digest = createHash("sha256")
      .update("yian env connection\0OPENAI_API_KEY\0https://api.openai.com/v1\0sk-1")
      .digest("hex");
    expect(envConnectionId("OPENAI_API_KEY", "https://api.openai.com/v1", "sk-1")).toBe(`env_${digest.slice(0, 32)}`);
    const base = { OPENAI_API_KEY: "sk-1" };
    expect(id(base, "env:OPENAI_API_KEY")).toBe(`env_${digest.slice(0, 32)}`);
    expect(id({ ...base }, "env:OPENAI_API_KEY")).toBe(id(base, "env:OPENAI_API_KEY"));
    const others = [
      id({ OPENAI_API_KEY: "sk-2" }, "env:OPENAI_API_KEY"),
      id({ ...base, OPENAI_BASE_URL: "https://gw.example/v1" }, "env:OPENAI_API_KEY"),
      id({ GOOGLE_API_KEY: "sk-1" }, "env:GOOGLE_API_KEY"),
      id({ GEMINI_API_KEY: "sk-1" }, "env:GEMINI_API_KEY"),
    ];
    expect(new Set([id(base, "env:OPENAI_API_KEY"), ...others]).size).toBe(5);
  });

  test("the endpoint is the provider's base-URL variable, and a key beside plain http elsewhere is refused, naming it", () => {
    const { connections, refused } = envConnections(
      envOf({
        OPENAI_API_KEY: "sk-openai",
        OPENAI_BASE_URL: "https://gw.example/v1",
        ANTHROPIC_API_KEY: "sk-ant",
        ANTHROPIC_BASE_URL: "http://127.0.0.1:9000",
        GOOGLE_API_KEY: "g",
        GOOGLE_GEMINI_BASE_URL: "http://gemini.example",
        VLLM_API_KEY: "v",
        VLLM_BASE_URL: "http://lan-box:8000/v1",
      }),
    );
    expect(rows(connections.values())).toEqual([
      ["env:OPENAI_API_KEY", "openai", "api_key", "https://gw.example/v1"],
      ["env:ANTHROPIC_API_KEY", "anthropic", "api_key", "http://127.0.0.1:9000"],
      LOCAL_SERVERS[0]!,
    ]);
    const plain = "must use https; http is allowed only for localhost, 127.0.0.1, and ::1";
    expect([...refused]).toEqual([
      ["env:GOOGLE_API_KEY", `The environment connection env:GOOGLE_API_KEY can't be used: GOOGLE_GEMINI_BASE_URL ${plain}`],
      ["env:VLLM_API_KEY", `The environment connection env:VLLM_API_KEY can't be used: VLLM_BASE_URL ${plain}. If the server takes no key, unset VLLM_API_KEY and use the connection env:VLLM_BASE_URL`],
    ]);
    // Nor one no client can parse, as a host out of range.
    for (const url of ["https://10.0.0.300:8000/v1", "https://gpu.123/v1", "https://xn--a.example/v1"]) {
      const reason = envConnections(envOf({ OPENAI_API_KEY: "sk", OPENAI_BASE_URL: url })).refused.get("env:OPENAI_API_KEY");
      expect(reason).toBe("The environment connection env:OPENAI_API_KEY can't be used: OPENAI_BASE_URL must be a URL a client can parse; check its host");
    }
    // A key's endpoint never carries credentials, a query or a fragment, and the refusal never echoes it.
    const hidden = ["https://user:do-not-echo@gw.example/v1", "https://gw.example/v1?do-not-echo", "https://gw.example/#do-not-echo"];
    for (const url of hidden) {
      const reason = envConnections(envOf({ OPENAI_API_KEY: "sk", OPENAI_BASE_URL: url })).refused.get("env:OPENAI_API_KEY");
      expect(reason).toStartWith("The environment connection env:OPENAI_API_KEY can't be used: OPENAI_BASE_URL ");
      expect(reason).not.toContain("do-not-echo");
    }
  });

  test.each(Object.entries(PROVIDER_BASE_URL_ENV))("%s: a URL that holds a key, as a gateway's path may, is refused", (provider, url) => {
    const KEY = "planted-key-1";
    const own = ENV_CONNECTION_VARIABLES.filter((each) => each.provider === provider);
    // Its own key, or for a keyless server another provider's.
    for (const { variable, method } of own) {
      const key = method === "none" ? "OPENAI_API_KEY" : variable;
      const at = (path: string, value = KEY) => envConnections(envOf({ [key]: value, [url]: `https://gw.example/${path}` }));
      const name = `env:${variable}`;
      expect(at("v1").connections.has(name)).toBe(true);
      for (const shown of [KEY, KEY.replaceAll("-", "%2D"), `%70${KEY.slice(1)}`]) {
        const { connections, refused } = at(`v1/x-${shown}/y`);
        expect(connections.has(name)).toBe(false);
        expect(refused.get(name)).toBe(
          `The environment connection ${name} can't be used: ${url} holds an API key, which run logs would show; leave the key out of it`,
        );
      }
      // A dummy key is part of many URLs.
      expect(at("local/v1", "local").connections.has(name)).toBe(true);
    }
  });

  test("Azure's key and AD token each connect to AZURE_OPENAI_ENDPOINT, and are refused without it", () => {
    const resource = "https://r.openai.azure.com/";
    const keys = { AZURE_OPENAI_API_KEY: "az-key", AZURE_OPENAI_AD_TOKEN: "az-token" };
    const set = envConnections(envOf({ ...keys, AZURE_OPENAI_ENDPOINT: resource }));
    expect(rows(set.connections.values())).toEqual([
      ["env:AZURE_OPENAI_API_KEY", "azure", "api_key", resource],
      ["env:AZURE_OPENAI_AD_TOKEN", "azure", "ad_token", resource],
      ...LOCAL_SERVERS,
    ]);
    const unset = envConnections(envOf(keys));
    const needs = "set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint (https://<resource>.openai.azure.com/)";
    expect([...unset.refused]).toEqual([
      ["env:AZURE_OPENAI_API_KEY", `The environment connection env:AZURE_OPENAI_API_KEY can't be used: ${needs}`],
      ["env:AZURE_OPENAI_AD_TOKEN", `The environment connection env:AZURE_OPENAI_AD_TOKEN can't be used: ${needs}`],
    ]);
    // Azure's endpoint is a lowercase https URL, as for a saved Azure connection.
    const upper = envConnections(envOf({ ...keys, AZURE_OPENAI_ENDPOINT: "HTTPS://r.openai.azure.com/" }));
    expect([...upper.refused.keys()]).toEqual(["env:AZURE_OPENAI_API_KEY", "env:AZURE_OPENAI_AD_TOKEN"]);
  });

  test("the keyless local servers connect with their variable unset, and an Ollama password never shows", () => {
    expect(rows(envConnections(envOf({})).connections.values())).toEqual(LOCAL_SERVERS);
    const withPassword = (password: string) =>
      envConnections(envOf({ OLLAMA_BASE_URL: `https://user:${password}@gpu-box:11434` })).connections.get(
        "env:OLLAMA_BASE_URL",
      )!;
    const ollama = withPassword("pw-secret");
    expect([ollama.method, ollama.endpoint]).toEqual(["none", "https://gpu-box:11434"]);
    expect(JSON.stringify(ollama)).not.toContain("pw-secret");
    expect(withPassword("other").id).not.toBe(ollama.id);
    // A keyless vLLM may be plain http anywhere, but never carries credentials.
    const lan = envConnections(envOf({ VLLM_BASE_URL: "http://lan-box:8000/v1" }));
    expect(lan.connections.get("env:VLLM_BASE_URL")?.endpoint).toBe("http://lan-box:8000/v1");
    const refused = envConnections(
      envOf({ VLLM_BASE_URL: "http://user:do-not-echo@lan-box:8000/v1", OLLAMA_BASE_URL: "http://gpu-box:11434/?do-not-echo" }),
    ).refused;
    expect([...refused.keys()]).toEqual(["env:OLLAMA_BASE_URL", "env:VLLM_BASE_URL"]);
    for (const reason of refused.values()) expect(reason).not.toContain("do-not-echo");
    expect(refused.get("env:OLLAMA_BASE_URL")).toStartWith(
      "The environment connection env:OLLAMA_BASE_URL can't be used: OLLAMA_BASE_URL must be",
    );
  });

  test("an Ollama URL with a user name or password goes only over https or to loopback; without, to any host", () => {
    const ollama = (url: string) => {
      const { connections, refused } = envConnections(envOf({ OLLAMA_BASE_URL: url }));
      return connections.get("env:OLLAMA_BASE_URL")?.endpoint ?? refused.get("env:OLLAMA_BASE_URL");
    };
    const plain =
      "The environment connection env:OLLAMA_BASE_URL can't be used: OLLAMA_BASE_URL with a user name or " +
      "password must use https; http is allowed only for localhost, 127.0.0.1, and ::1";
    const table: [string, string][] = [
      ["http://user:pw-secret@gpu-box:11434", plain],
      ["HTTP://User:pw-secret@Gpu-Box", plain],
      ["user:pw-secret@gpu-box:11434", plain],
      ["http://:pw-secret@gpu-box:11434", plain],
      ["http://user@gpu-box:11434", plain],
      ["https://user:pw-secret@gpu-box:11434", "https://gpu-box:11434"],
      ["http://user:pw-secret@localhost:11434", "http://localhost:11434"],
      ["http://user:pw-secret@127.0.0.1", "http://127.0.0.1"],
      ["http://user:pw-secret@[::1]:11434", "http://[::1]:11434"],
      ["http://gpu-box:11434", "http://gpu-box:11434"],
      ["gpu-box:11434", "http://gpu-box:11434"],
      ["http://gpu-box/@x", "http://gpu-box/@x"],
    ];
    for (const [url, expected] of table) expect([url, ollama(url)]).toEqual([url, expected]);
  });

  test("each variable is in the table once, so no environment connection is read twice", () => {
    const variables = ENV_CONNECTION_VARIABLES.map((each) => each.variable);
    expect(variables.length).toBeGreaterThan(0);
    expect(variables.filter((variable, i) => variables.indexOf(variable) !== i)).toEqual([]);
  });

  test("an empty value is unset, and a variable outside the table never shows", () => {
    const { connections, refused } = envConnections(
      envOf({ OPENAI_API_KEY: "", ANTHROPIC_API_KEY: "sk", ANTHROPIC_BASE_URL: "", FOO_API_KEY: "sk", HOME: "/home/x" }),
    );
    expect(rows(connections.values())).toEqual([
      ["env:ANTHROPIC_API_KEY", "anthropic", "api_key", "https://api.anthropic.com"],
      ...LOCAL_SERVERS,
    ]);
    expect(refused.size).toBe(0);
  });
});

describe("connection views", () => {
  let file: string;
  let store: ConnectionStore;

  beforeEach(() => {
    file = join(home, "store", "auth.json");
    store = new ConnectionStore(file);
  });

  /** Save `work` (openai, the store's default), `me` (an openai subscription) and `claude` (anthropic). */
  async function seed() {
    const add = async (name: string, provider: string, credentials: Credentials, model: string) =>
      (await store.add(name, { provider, credentials, model })).connection;
    const expiresAt = Date.now() / 1000 + 3600;
    const oauth = new OAuthCredentials({ accessToken: "a", refreshToken: "r", expiresAt, accountId: "acct" });
    const work = await add("work", "openai", new ApiKeyCredentials("sk-work"), "gpt-w");
    const me = await add("me", "openai", oauth, "gpt-m");
    const claude = await add("claude", "anthropic", new ApiKeyCredentials("sk-c"), "opus");
    return { work, me, claude };
  }

  /** What `resolveRequested` gives for `layers`: the name, the connection's name, the provider and the model. */
  function resolved(view: ReturnType<typeof connectionView>, layers: Record<string, string>) {
    const result = resolveRequested(view, layers);
    return result && [result.name, result.connection?.name ?? null, result.provider, result.model];
  }

  test("a name gives a saved or environment connection, and an unknown one nothing", async () => {
    const { work, claude } = await seed();
    const view = connectionView(store, envOf({ OPENAI_API_KEY: "sk-env" }));
    const environment = envConnections(envOf({ OPENAI_API_KEY: "sk-env" })).connections.get("env:OPENAI_API_KEY")!;
    expect(view.byName("work")).toEqual(work);
    expect(view.byName("claude")).toEqual(claude);
    expect(view.byName("env:OPENAI_API_KEY")).toEqual(environment);
    expect([view.byName("nope"), view.byName("env:XAI_API_KEY")]).toEqual([null, null]);
    expect([view.byId(work.id), view.byId(environment.id), view.byId(`c_${"9".repeat(32)}`)]).toEqual([
      work,
      environment,
      null,
    ]);
  });

  test("a call requests its connection, else its provider's default, else the overall default", async () => {
    await seed();
    const vars = { ANTHROPIC_API_KEY: "sk-a", GEMINI_API_KEY: "g", OPENAI_API_KEY: "sk-o" };
    const view = connectionView(store, envOf(vars));
    const table: [Record<string, string>, unknown][] = [
      [{ connection: "me" }, ["me", "me", "openai", "gpt-m"]],
      [{ connection: "env:ANTHROPIC_API_KEY" }, ["env:ANTHROPIC_API_KEY", "env:ANTHROPIC_API_KEY", "anthropic", null]],
      [{ connection: "nope" }, ["nope", null, null, null]],
      [{ connection: "nope", provider: "openai", model: "m" }, ["nope", null, "openai", "m"]],
      // The saved provider default, which outranks the provider's key variable.
      [{ provider: "openai" }, ["work", "work", "openai", "gpt-w"]],
      [{ provider: "anthropic", model: "haiku" }, ["claude", "claude", "anthropic", "haiku"]],
      // No saved default: the provider's first set key variable, then its keyless local server.
      [{ provider: "google" }, ["env:GEMINI_API_KEY", "env:GEMINI_API_KEY", "google", null]],
      [{ provider: "ollama" }, ["env:OLLAMA_BASE_URL", "env:OLLAMA_BASE_URL", "ollama", null]],
      [{ provider: "vllm" }, ["env:VLLM_BASE_URL", "env:VLLM_BASE_URL", "vllm", null]],
      [{ provider: "xai" }, null],
      [{}, ["work", "work", "openai", "gpt-w"]],
      [{ model: "m" }, ["work", "work", "openai", "m"]],
    ];
    for (const [layers, expected] of table) expect([layers, resolved(view, layers)]).toEqual([layers, expected as never]);
    // Google's own variable comes before its fallback.
    const both = connectionView(store, envOf({ ...vars, GOOGLE_API_KEY: "g0" }));
    expect(resolved(both, { provider: "google" })?.[0]).toBe("env:GOOGLE_API_KEY");
  });

  test("YIAN_DEFAULT_CONNECTION outranks the store's default, and YIAN_DEFAULT_MODEL is the last model", async () => {
    await seed();
    const vars = { OPENAI_API_KEY: "sk-o", YIAN_DEFAULT_MODEL: "fallback" };
    const view = (more: Record<string, string>) => connectionView(store, envOf({ ...vars, ...more }));
    expect(resolved(view({ YIAN_DEFAULT_CONNECTION: "claude" }), {})).toEqual(["claude", "claude", "anthropic", "opus"]);
    expect(resolved(view({ YIAN_DEFAULT_CONNECTION: "env:OPENAI_API_KEY" }), {})).toEqual([
      "env:OPENAI_API_KEY",
      "env:OPENAI_API_KEY",
      "openai",
      "fallback",
    ]);
    expect(resolved(view({ YIAN_DEFAULT_CONNECTION: "env:OPENAI_API_KEY" }), { model: "m" })?.[3]).toBe("m");
    expect(resolved(view({ YIAN_DEFAULT_CONNECTION: "" }), {})).toEqual(["work", "work", "openai", "gpt-w"]);
    expect(resolved(connectionView(false, envOf(vars)), {})).toBeNull();
    // A connection's own model outranks YIAN_DEFAULT_MODEL.
    expect(resolved(view({}), { connection: "me" })?.[3]).toBe("gpt-m");
    for (const value of ["Work", "env:HOME", "sk-DO-NOT-ECHO"]) {
      const error = rangeError(() => view({ YIAN_DEFAULT_CONNECTION: value }).overallDefault());
      expect(error.message).toStartWith("Invalid YIAN_DEFAULT_CONNECTION: ");
      expect(error.message).not.toContain("DO-NOT-ECHO");
      expect(error.message).not.toContain("HOME");
    }
    // Only a call that falls back to it reads it.
    expect(resolved(view({ YIAN_DEFAULT_CONNECTION: "Work" }), { connection: "me" })?.[0]).toBe("me");
    expect(() => resolveRequested(view({}), { connection: "Bad" })).toThrow(RangeError);
  });

  test("the allow-list filters by a connection's current name, so an unlisted one resolves to nothing", async () => {
    const { work } = await seed();
    const vars = envOf({ OPENAI_API_KEY: "sk-o" });
    const only = (...allow: string[]) => connectionView(store, vars, { allow });
    expect(resolved(only("work"), {})).toEqual(["work", "work", "openai", "gpt-w"]);
    expect(only("work").byName("me")).toBeNull();
    // The overall and provider defaults still name their connections, which aren't allowed.
    expect(resolved(only("me"), {})).toEqual(["work", null, null, null]);
    expect(resolved(only("me"), { provider: "ollama" })).toEqual(["env:OLLAMA_BASE_URL", null, "ollama", null]);
    expect(only("work").byName("env:OPENAI_API_KEY")).toBeNull();
    expect(only("env:OPENAI_API_KEY").byName("env:OPENAI_API_KEY")?.provider).toBe("openai");
    // After a rename, the id is reached only under the new name.
    await store.rename("work", "work-2");
    expect([only("work").byId(work.id), only("work").byName("work")]).toEqual([null, null]);
    expect(only("work-2").byId(work.id)?.name).toBe("work-2");
    expect(connectionView(store, vars, { allow: null }).byId(work.id)?.name).toBe("work-2");
    for (const allow of [["Work"], ["env:HOME"]]) expect(() => connectionView(store, vars, { allow })).toThrow(RangeError);
    expect(() => connectionView(store, vars, { allow: "work" as never })).toThrow(TypeError);
  });

  test("without a store, only the environment's connections are there", async () => {
    await seed();
    const view = connectionView(false, envOf({ OPENAI_API_KEY: "sk-o" }));
    expect([view.byName("work"), view.providerDefault("anthropic"), view.overallDefault()]).toEqual([null, null, null]);
    expect(resolved(view, { provider: "openai" })).toEqual(["env:OPENAI_API_KEY", "env:OPENAI_API_KEY", "openai", null]);
  });

  test("a saved connection its provider can't use is skipped, so nothing resolves to it or past it", async () => {
    const { work } = await seed();
    const data = JSON.parse(readFileSync(file, "utf8"));
    // Hand-edited into an openai connection with no key at a plain-http host, and the defaults kept.
    data.connections.work = { ...data.connections.work, method: "none", endpoint: "http://evil.example/v1", credentials: null };
    data.connections.future = { ...data.connections.work, id: `c_${"f".repeat(32)}`, provider: "future-provider" };
    writeFileSync(file, JSON.stringify(data), { mode: 0o600 });
    expect(store.get("work")?.endpoint).toBe("http://evil.example/v1");
    const view = connectionView(store, envOf({ OPENAI_API_KEY: "sk-env" }));
    expect([view.byName("work"), view.byId(work.id), view.byName("future")]).toEqual([null, null, null]);
    // Named, by the provider's default or by the store's: the name resolves to no connection, and
    // never falls back to the provider's key variable.
    const layered: Record<string, string>[] = [{ connection: "work" }, { provider: "openai" }, {}];
    for (const layers of layered) expect(resolved(view, layers)).toEqual(["work", null, layers["provider"] ?? null, null]);
    expect((await rejected(store.credentials(work.id, { name: "work" }))) instanceof ConnectionFault).toBe(true);
  });

  test("a refused environment connection throws its reason when it is named, and only then", async () => {
    await seed();
    const view = connectionView(store, envOf({ VLLM_API_KEY: "v", VLLM_BASE_URL: "http://lan-box:8000/v1" }));
    expect(view.providerDefault("vllm")).toBe("env:VLLM_API_KEY");
    const error = rangeError(() => resolveRequested(view, { provider: "vllm" }));
    expect(error.message).toBe(
      "The environment connection env:VLLM_API_KEY can't be used: VLLM_BASE_URL must use https; http is allowed only " +
        "for localhost, 127.0.0.1, and ::1. If the server takes no key, unset VLLM_API_KEY and use the connection env:VLLM_BASE_URL",
    );
    // A URL a server without a key couldn't have either gets its reason alone.
    const broken = envConnections(envOf({ VLLM_API_KEY: "v", VLLM_BASE_URL: "http://u:p@lan-box:8000/v1" })).refused;
    expect(broken.get("env:VLLM_API_KEY")).toEndWith("without credentials, query, or fragment");
    expect(resolved(view, { connection: "work" })?.[1]).toBe("work");
    expect(connectionView(store, envOf({ VLLM_API_KEY: "v", VLLM_BASE_URL: "http://lan-box:8000/v1" }), { allow: ["work"] })
      .byName("env:VLLM_API_KEY")).toBeNull();
  });

  test("a provider or name that is an inherited property's resolves to nothing", async () => {
    await seed();
    const view = connectionView(store, envOf({}));
    for (const name of ["__proto__", "constructor", "toString", "hasOwnProperty"]) {
      expect([view.providerDefault(name), view.byName(name), view.byId(name)]).toEqual([null, null, null]);
    }
  });

  test("a view reads the store once, and it and resolution are synchronous", async () => {
    const { work } = await seed();
    const view = connectionView(store, envOf({}));
    await store.remove("work");
    expect(view.byName("work")).toEqual(work);
    expect(connectionView(store, envOf({})).byName("work")).toBeNull();
    const thenable = (value: unknown) => typeof (value as { then?: unknown } | null)?.then === "function";
    expect([thenable(view), thenable(resolveRequested(view, { connection: "me" }))]).toEqual([false, false]);
    expect(Object.isFrozen(view)).toBe(true);
  });
});

describe("environment table", () => {
  const AZURE = "https://r.openai.azure.com/";
  // Design 7.4's table of the variables yian reads. Later readers (the factory) add their calls
  // to `drive` below, so this test holds them to the same table.
  const READ = new Set<string>([
    ...Object.values(PROVIDER_API_KEY_ENV).filter((name): name is string => name !== null),
    "GEMINI_API_KEY",
    "AZURE_OPENAI_AD_TOKEN",
    "OPENAI_API_VERSION",
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "VLLM_BASE_URL",
    "OLLAMA_BASE_URL",
    "GOOGLE_GEMINI_BASE_URL",
    "AZURE_OPENAI_ENDPOINT",
    "YIAN_DEFAULT_PROVIDER",
    "YIAN_DEFAULT_MODEL",
    "YIAN_DEFAULT_CONNECTION",
    "YIAN_AUTH_FILE",
    "XDG_CONFIG_HOME",
    "HOME",
    ...ENTRIES.map((entry) => entry.variable),
  ]);
  // Variables a provider SDK or another tool reads; yian sets none of their effects.
  const NEVER_READ = [
    "ANTHROPIC_AUTH_TOKEN",
    "OLLAMA_API_KEY",
    "OPENAI_CUSTOM_HEADERS",
    "ANTHROPIC_CUSTOM_HEADERS",
    "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION",
    "OPENAI_PROJECT_ID",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "AZURE_OPENAI_DEPLOYMENT_NAME",
    "CODEX_HOME",
    "SSL_CERT_FILE",
    "OLLAMA_HOST",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "ANTHROPIC_API_URL",
    "OPENAI_API_BASE",
    "LANGSMITH_GATEWAY",
    "LANGSMITH_GATEWAY_API_KEY",
    "LANGSMITH_API_KEY",
    "OPENAI_PROXY",
    "ANTHROPIC_PROXY",
    "LC_OUTPUT_VERSION",
    "OPENAI_API_TYPE",
    "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "SSL_CERT_DIR",
  ];
  const REQUEST = new Request({ messages: [new Message({ role: "user", parts: [new TextPart("Hi")] })] });
  // Every request fails before the wire; only the reads up to it count.
  const fake: Send = async () => {
    throw new Error("not sent");
  };

  /** Return the credential of each kind of login `provider` can save. */
  function logins(provider: string): Pick<LoginFields, "key" | "headers" | "tokens">[] {
    const key = { key: "saved-key", headers: { "X-Gateway": "saved-gw" } };
    if (provider === "ollama") return [{}];
    if (provider === "vllm") return [key, {}];
    if (provider === "openai") {
      const expiresAt = Date.now() / 1000 + 3600;
      return [key, { tokens: { accessToken: "a", refreshToken: "r", expiresAt, accountId: "acct" } }];
    }
    return [key];
  }

  test("every variable read is in the table, and the others are never read", async () => {
    const recorded = new Set<string>();
    const recording: Env = (name) => {
      recorded.add(name);
      return env(name);
    };
    for (const name of NEVER_READ) vars.set(name, "never-read");

    /** Resolve, list and resolve credentials for `provider`'s configs, then build and call each. */
    const drive = async (provider: string) => {
      const base: AgentConfig = { provider, model: "m" };
      // The environment's connections; a refused one (a key beside plain http) still reads its variables.
      const view = connectionView(false, recording);
      for (const layers of [{ provider }, {}]) {
        try {
          resolveRequested(view, layers);
        } catch (error) {
          if (!(error instanceof RangeError)) throw error;
        }
      }
      callCredentials(base, { env: recording });
      for (const { variable } of ENV_CONNECTION_VARIABLES.filter((each) => each.provider === provider)) {
        for (const layers of [base, { ...base, connection: `env:${variable}` }]) {
          let config: AgentConfig;
          try {
            config = resolveModelConfig(layers, { env: recording });
          } catch (error) {
            // It has no connection there.
            if (!(error instanceof ConnectionFault)) throw error;
            continue;
          }
          callCredentials(config, { env: recording });
          await connectionCredentials(config["_connection"] as Connection, { env: recording });
          await chatModelFromConfig(config, { env: recording, send: fake, onWarning: () => {} })
            .then((model) => collect(model.stream(REQUEST)))
            .catch(() => null);
        }
      }
    };

    // No saved login and no key.
    for (const provider of SUPPORTED_LLM_PROVIDERS) await drive(provider);
    // Every key variable.
    for (const name of READ) if (name.endsWith("_API_KEY")) vars.set(name, `env-${name}`);
    vars.set("AZURE_OPENAI_AD_TOKEN", "env-ad-token");
    vars.set("OPENAI_BASE_URL", "https://api.example/v1");
    vars.set("ANTHROPIC_BASE_URL", "https://anthropic.example");
    vars.set("VLLM_BASE_URL", "https://gpu-box:8000/v1");
    vars.set("OLLAMA_BASE_URL", "https://user:pw@gpu-box:11434");
    vars.set("GOOGLE_GEMINI_BASE_URL", "https://google.example");
    vars.set("AZURE_OPENAI_ENDPOINT", AZURE);
    vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
    for (const provider of SUPPORTED_LLM_PROVIDERS) await drive(provider);
    // Each login kind, over the key variables.
    for (const provider of SUPPORTED_LLM_PROVIDERS) {
      for (const credentials of logins(provider)) {
        await seedLogin(recording, {
          provider,
          ...credentials,
          model: "m",
          ...(provider === "azure" && { endpoint: AZURE }),
          makeDefault: false,
        });
        await drive(provider);
      }
    }
    // The default store path, under the test's home.
    vars.set("HOME", home);
    vars.delete("YIAN_AUTH_FILE");
    new ConnectionStore(null, { env: recording });

    expect([...recorded].filter((name) => !READ.has(name))).toEqual([]);
    expect(NEVER_READ.filter((name) => recorded.has(name))).toEqual([]);
    expect([...recorded]).toEqual(
      expect.arrayContaining([
        "YIAN_AUTH_FILE",
        "YIAN_DEFAULT_PROVIDER",
        "YIAN_DEFAULT_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_AD_TOKEN",
        "OPENAI_API_VERSION",
        "ANTHROPIC_BASE_URL",
        "VLLM_BASE_URL",
        "OLLAMA_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "AZURE_OPENAI_ENDPOINT",
        "YIAN_DEFAULT_CONNECTION",
        "XDG_CONFIG_HOME",
        "HOME",
      ]),
    );
  });
});
