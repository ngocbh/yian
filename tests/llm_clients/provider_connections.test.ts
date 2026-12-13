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
  blockProblem,
  callCredentials,
  checkModelConfig,
  type Connection,
  connectionCredentials,
  connectionSnapshot,
  ConnectionSnapshot,
  connectionView,
  defaultEmbedding,
  embeddingModel,
  envConnectionId,
  envConnections,
  keyIdentity,
  legacyConnectionConfig,
  legacyConnectionMap,
  refusedBlock,
  resolveModelConfig,
  resolveRequested,
  splitModelConfig,
  usedHostKey,
  validateConnection,
  withoutHostKey,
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

const STORE: Connection = {
  method: "api_key",
  source: "store",
  credential_id: "abc",
  endpoint: null,
  store_path: "/abs/auth.json",
};
const ENVIRONMENT: Connection = {
  method: "api_key",
  source: "environment",
  credential_id: null,
  endpoint: null,
  store_path: null,
};
const OPENAI_STORE: Connection = { ...STORE, endpoint: "https://api.openai.com/v1" };
const HEADER_VALUE = "gw-token-3f9a20c1";

/** Return `base` with `changes` applied. */
function withChanges(base: object, changes: Record<string, unknown>): Record<string, unknown> {
  return { ...base, ...changes };
}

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

/** The message of the fault of a saved `provider` connection that is gone. */
const gone = (provider: string) =>
  `The saved ${provider} connection this run uses is gone; restore it to resume this run, or run ` +
  `\`yian connection add ${provider}\` and start a new run`;
/** The message of the fault of a saved `provider` connection that changed. */
const changed = (provider: string) =>
  `The saved ${provider} connection this run uses changed; restore it to resume this run, or start a new run`;

// Each test's environment: conftest's base (a private store in a fresh directory, the default
// provider and model), changed per test.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-connections-"));
  vars = new Map([
    ["YIAN_AUTH_FILE", join(home, "auth.json")],
    ["YIAN_DEFAULT_PROVIDER", "openai"],
    ["YIAN_DEFAULT_MODEL", "gpt-5.5"],
  ]);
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

/** Return the connection a snapshot records for the saved API-key connection `credentialId`. */
function storeConnection(credentialId: string, endpoint: string | null = null): Connection {
  return {
    method: "api_key",
    source: "store",
    credential_id: credentialId,
    endpoint,
    store_path: authStore().path,
  };
}

test("connection metadata validation per provider", () => {
  expect(validateConnection(STORE, "anthropic")).toEqual(STORE);
  expect(validateConnection(ENVIRONMENT, "anthropic")).toEqual(ENVIRONMENT);
  const { endpoint: _endpoint, ...withoutEndpoint } = STORE;
  const rejected = [
    withChanges(STORE, { method: "subscription" }),
    withChanges(ENVIRONMENT, { source: "host" }),
    withChanges(ENVIRONMENT, { source: "missing" }),
    withChanges(ENVIRONMENT, { source: "legacy_environment" }),
    withChanges(STORE, { endpoint: "https://api.anthropic.com" }),
    withChanges(ENVIRONMENT, { credential_id: "abc" }),
    withChanges(STORE, { store_path: "auth.json" }),
    withChanges(STORE, { credential_id: "" }),
    withoutEndpoint,
  ];
  for (const value of rejected) rangeError(() => validateConnection(value, "anthropic"));

  const azureStore = withChanges(STORE, { endpoint: "https://r.openai.azure.com/" });
  expect(validateConnection(azureStore, "azure")).toEqual(azureStore as unknown as Connection);
  expect(validateConnection(ENVIRONMENT, "azure")).toEqual(ENVIRONMENT);
  for (const value of [
    STORE,
    withChanges(STORE, { endpoint: "http://r.openai.azure.com/" }),
    withChanges(ENVIRONMENT, { endpoint: "https://r.openai.azure.com/" }),
  ]) {
    rangeError(() => validateConnection(value, "azure"));
  }

  // A saved connection without a credential, only for a provider that runs without a key.
  const keyless = withChanges(STORE, { method: "none" });
  for (const provider of ["ollama", "vllm"]) {
    expect(validateConnection(keyless, provider)).toEqual(keyless as unknown as Connection);
    rangeError(() => validateConnection(withChanges(ENVIRONMENT, { method: "none" }), provider));
  }
  for (const [value, provider] of [[STORE, "ollama"], [ENVIRONMENT, "ollama"], [keyless, "anthropic"], [keyless, "azure"]]) {
    expect(rangeError(() => validateConnection(value, provider)).message).toBe(
      "Invalid internal connection method or source",
    );
  }
  for (const provider of ["unknown-secret", null, ["openai"]]) {
    expect(rangeError(() => validateConnection(ENVIRONMENT, provider)).message).toMatch(
      /not used for an unsupported provider$/,
    );
  }
});

test("validate connection takes saved login settings", () => {
  const openai = {
    ...OPENAI_STORE,
    organization: "org-a",
    project: "proj-a",
    header_names: ["X-Gateway", "X-Trace"],
  };
  expect(validateConnection(openai)).toEqual(openai);
  const anthropic = { ...STORE, header_names: ["X-Gateway"] };
  expect(validateConnection(anthropic, "anthropic")).toEqual(anthropic);
  const azure = { ...STORE, endpoint: "https://r.openai.azure.com/", header_names: ["X-Gateway"] };
  expect(validateConnection(azure, "azure")).toEqual(azure);
  // Old records carry none of them.
  expect(validateConnection(OPENAI_STORE)).toEqual(OPENAI_STORE);
});

describe("validate connection refuses misplaced settings", () => {
  const rows: [string, Record<string, unknown>, string][] = [
    [
      "openai",
      { ...OPENAI_STORE, source: "environment", credential_id: "a".repeat(64), store_path: null, header_names: ["X-Gateway"] },
      "saved API-key login",
    ],
    [
      "openai",
      { ...OPENAI_STORE, source: "host", credential_id: null, store_path: null },
      "Invalid internal connection method or source",
    ],
    [
      "openai",
      {
        ...OPENAI_STORE,
        method: "subscription",
        endpoint: "https://chatgpt.com/backend-api/codex",
        header_names: ["X-Gateway"],
      },
      "saved API-key login",
    ],
    ["anthropic", { ...ENVIRONMENT, header_names: ["X-Gateway"] }, "saved API-key login"],
    ["anthropic", { ...STORE, organization: "org-a" }, "organization is only for provider openai"],
    ["google", { ...STORE, project: "proj-a" }, "project is only for provider openai"],
    ["openai", { ...OPENAI_STORE, organization: "has space" }, "connection organization"],
    ["openai", { ...OPENAI_STORE, project: null }, "connection project"],
    ["openai", { ...OPENAI_STORE, header_names: [] }, "connection header_names"],
    ["openai", { ...OPENAI_STORE, header_names: ["X-B", "X-A"] }, "connection header_names"],
    ["openai", { ...OPENAI_STORE, header_names: ["OpenAI-Project"] }, "connection header_names"],
    ["anthropic", { ...STORE, header_names: ["Authorization"] }, "connection header_names"],
    ["anthropic", { ...STORE, header_names: "X-Gateway" }, "connection header_names"],
    ["anthropic", { ...STORE, headers: { "X-Gateway": "v" } }, "metadata fields"],
  ];
  test.each(rows)("%s %#", (provider, value, message) => {
    const error = rangeError(() => validateConnection(value, provider));
    expect(error.message).toContain(message);
    expect(error.message).not.toContain("has space");
  });
});

test("an environment key's identity is its SHA-256 hex", () => {
  expect(keyIdentity("sk-test")).toBe("f3abf2a6cc4f00987743db5f544ba345b4899ae31f326d8ee9c4816de153c9e0");
});

test("an inherited property name is an unsupported provider", () => {
  for (const provider of ["__proto__", "constructor", "toString"]) {
    expect(rangeError(() => validateConnection(ENVIRONMENT, provider)).message).toBe(
      "Internal connection metadata is not used for an unsupported provider",
    );
  }
});

test("an OpenAI endpoint must be https, or http on loopback, of a host without credentials", () => {
  const refused = [
    "https:api.example",
    "https:///x",
    "ftp://api.example/v1",
    "https://u:p@api.example/v1",
    "http://api.example/v1",
    "HTTP://api.example/v1",
  ];
  for (const endpoint of refused) {
    expect(rangeError(() => validateConnection({ ...OPENAI_STORE, endpoint })).message).toBe(
      "Connection endpoint must be an https URL (http only for localhost, 127.0.0.1 and ::1) " +
        "without credentials, query, or fragment",
    );
  }
  for (const endpoint of ["HTTPS://API.example/v1", "http://localhost:8000/v1", "HTTP://[::1]/v1"]) {
    const connection = { ...OPENAI_STORE, endpoint };
    expect(validateConnection(connection)).toEqual(connection);
  }
});

test("split and layer accept non-OpenAI metadata", () => {
  expect(splitModelConfig({ provider: "anthropic", model: "m", _connection: STORE })[1]).toEqual(STORE);
  rangeError(() => splitModelConfig({ provider: "ollama", model: "m", _connection: STORE }));

  validateLayer({ provider: "anthropic", model: "m", _connection: STORE });
  rangeError(() => validateLayer({ provider: "ollama", model: "m", _connection: STORE }));

  expect(
    rangeError(() =>
      splitModelConfig({
        provider: "azure",
        model: "deployment",
        base_url: "https://r.openai.azure.com/",
        _connection: withChanges(STORE, { endpoint: "https://other.openai.azure.com/" }),
      }),
    ).message,
  ).toMatch(/another Azure resource/);
  const [, metadata] = splitModelConfig({
    provider: "azure",
    model: "deployment",
    base_url: "https://r.openai.azure.com",
    _connection: withChanges(STORE, { endpoint: "https://r.openai.azure.com/openai/v1/" }),
  });
  expect(metadata!.endpoint).toBe("https://r.openai.azure.com/openai/v1/");
});

test("legacy adds an environment connection, except to a recorded host key's agent and a keyless one", () => {
  expect(legacyConnectionConfig({ provider: "anthropic", model: "m" })).toEqual({
    provider: "anthropic",
    model: "m",
    _connection: ENVIRONMENT,
  });
  expect(
    Object.hasOwn(
      legacyConnectionConfig({ provider: "anthropic", model: "m", _host_key: true }),
      "_connection",
    ),
  ).toBe(false);
  expect(Object.hasOwn(legacyConnectionConfig({ provider: "ollama", model: "m" }), "_connection")).toBe(false);
  const openai = legacyConnectionConfig({ provider: "openai", model: "m" });
  expect((openai["_connection"] as Connection).source).toBe("legacy_environment");
  expect(legacyConnectionConfig({ provider: "anthropic", model: "m", _connection: STORE })["_connection"]).toEqual(
    STORE,
  );
  // An `undefined` value is an absent key.
  const pinned = legacyConnectionConfig({ provider: "openai", model: "m", _connection: undefined });
  expect((pinned["_connection"] as Connection).source).toBe("legacy_environment");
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

test("an agent recorded with its host's key is known by the marker, and reads without the host's settings", () => {
  const config = { provider: "openai", model: "m", openai: { temperature: 0.2 } };
  const recorded = {
    ...config,
    _host_key: true,
    base_url: "https://gateway.example/v1",
    organization: "org-abc",
    project: "proj-abc",
    _header_names: ["X-Gateway"],
  };
  expect(usedHostKey(recorded)).toBe(true);
  expect(withoutHostKey(recorded)).toEqual(config);
  expect(usedHostKey(config)).toBe(false);
  expect(withoutHostKey(config)).toBe(config);
  // An Azure endpoint isn't the host key's, so an agent without the marker keeps it.
  const azure = { provider: "azure", model: "dep", base_url: "https://r.openai.azure.com/" };
  expect(withoutHostKey(azure)).toBe(azure);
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

test("snapshot connections are frozen copies", () => {
  const snapshot = new ConnectionSnapshot({ defaults: {}, providerModels: {}, connections: { anthropic: ENVIRONMENT } });
  expect(() => {
    (snapshot.connections["anthropic"] as Connection).source = "store";
  }).toThrow(TypeError);
  expect(snapshot.connections["anthropic"]!.source).toBe("environment");
  expect(ENVIRONMENT.source).toBe("environment");
});

test("a legacy connection map pins each agent and leaves its input alone", () => {
  const effective = { o: { provider: "openai", model: "m" }, a: { provider: "anthropic", model: "m" } };
  const pinned = legacyConnectionMap(effective);
  expect((pinned["o"]!["_connection"] as Connection).source).toBe("legacy_environment");
  expect(pinned["a"]!["_connection"]).toEqual(ENVIRONMENT);
  expect(effective).toEqual({ o: { provider: "openai", model: "m" }, a: { provider: "anthropic", model: "m" } });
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
      ...OPENAI_STORE,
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
    const azure = { provider: "azure", model: "prod-codex", base_url: "https://r.openai.azure.com", azure: { seed: 1n } };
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
  vars.delete("YIAN_DEFAULT_PROVIDER");
  vars.set("YIAN_DEFAULT_MODEL", "m");
  expect(rangeError(() => resolveModelConfig({}, { env })).message).toContain(
    "YIAN_DEFAULT_MODEL is set but names no provider",
  );
});

test("snapshot connections per provider", async () => {
  const saved = await seedLogin(env, { provider: "anthropic", key: "saved-secret", model: "m" });

  const { connections } = connectionSnapshot({ env });

  expect(connections["anthropic"]).toEqual(storeConnection(saved));
  expect(connections["google"]).toEqual(ENVIRONMENT);
  expect(Object.hasOwn(connections, "ollama")).toBe(false);
  expect(connections["openai"]).toEqual({
    method: "api_key",
    source: "missing",
    credential_id: null,
    endpoint: "https://api.openai.com/v1",
    store_path: null,
  });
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
    const message = `The saved ${provider} connection '${provider}' can't be used; run \`yian connection add ${provider} --provider ${provider}\` again`;
    expect(rangeError(() => connectionSnapshot({ env })).message).toBe(message);
    const { requests, send } = recorder();
    const error = await rejected(ask({ provider, model: "m", ...(provider === "azure" && { base_url: azure }) }, send));
    expect([error.message, requests]).toEqual([message, []]);
  });

  test("one saved under another provider's default is refused", async () => {
    const store = authStore();
    await store.add("mine", { provider: "openai", credentials: new ApiKeyCredentials("sk-openai"), model: "m" });
    // The store's parser refuses such a default, so only another reader of it could give one.
    const state = { ...store.read(), providerDefaults: { anthropic: "mine" } };
    const reads = spyOn(store, "read").mockReturnValue(state);
    try {
      expect(rangeError(() => connectionSnapshot({ env, store })).message).toBe(
        "The saved anthropic connection 'mine' can't be used; run `yian connection add mine --provider anthropic` again",
      );
    } finally {
      reads.mockRestore();
    }
  });
});

test("the snapshot records keyless connections and skips unsupported providers", async () => {
  const vllm = await seedLogin(env, { provider: "vllm", model: "v", endpoint: "http://gpu-box:8000/v1" });
  const ollama = await seedLogin(env, { provider: "ollama", model: "l", makeDefault: false });
  const snapshot = connectionSnapshot({ env });
  expect([snapshot.providerModels["ollama"], snapshot.providerModels["vllm"]]).toEqual(["l", "v"]);
  // Like another provider's, the record leaves the endpoint to the call's read of the store.
  expect(snapshot.connections["vllm"]).toEqual({ ...storeConnection(vllm), method: "none" });
  expect(snapshot.connections["ollama"]).toEqual({ ...storeConnection(ollama), method: "none" });

  const claude = { provider: "claude", method: "api_key", endpoint: "https://api.example", credentials: { api_key: "k" } };
  const xai = { provider: "xai", method: "api_key", endpoint: "https://api.x.ai/v1", credentials: { api_key: "k" } };
  writeStore({ xai, claude });
  const { connections, providerModels } = connectionSnapshot({ env });
  expect([Object.hasOwn(providerModels, "claude"), Object.hasOwn(connections, "claude")]).toEqual([false, false]);

  writeStore({ xai, claude }, "claude");
  connectionSnapshot({ env });
  // An empty value counts as unset.
  for (const value of [undefined, ""]) {
    if (value === undefined) vars.delete("YIAN_DEFAULT_PROVIDER");
    else vars.set("YIAN_DEFAULT_PROVIDER", value);
    expect(connectionSnapshot({ env }).defaultError).toBe(
      "The default connection 'claude' is missing, or this yian can't use it; choose another with " +
        "`yian connection default <name>`",
    );
  }
});

describe("the default connection", () => {
  beforeEach(() => {
    vars.delete("YIAN_DEFAULT_PROVIDER");
    vars.delete("YIAN_DEFAULT_MODEL");
  });

  /** Save `name`, a connection of `provider` whose key and model are `name`'s. */
  const add = async (name: string, provider: string, options: { makeDefault?: boolean } = {}) =>
    (await authStore().add(name, { provider, credentials: new ApiKeyCredentials(`sk-${name}`), model: `m-${name}` }, options))
      .connection;

  test("is the first one saved, even without makeDefault, and then only one saved or set with it", async () => {
    await seedLogin(env, { provider: "anthropic", key: "sk-a", model: "first", makeDefault: false });
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "anthropic", model: "first" });
    await seedLogin(env, { provider: "google", key: "g", model: "second", makeDefault: false });
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "anthropic", model: "first" });
    await seedLogin(env, { provider: "xai", key: "x", model: "third" });
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "xai", model: "third" });
    await authStore().setDefault("google");
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "google", model: "second" });
    // Removing it promotes no other, though each provider keeps its own default.
    await authStore().remove("google");
    const left = connectionSnapshot({ env });
    expect([left.defaults, left.providerModels]).toEqual([{}, { anthropic: "first", xai: "third" }]);
  });

  test("a connection of any name is used by its provider's default", async () => {
    const work = await add("work", "anthropic");
    const other = await add("other", "anthropic");
    expect(connectionSnapshot({ env }).connections["anthropic"]).toEqual(storeConnection(work.id));
    await authStore().setDefault("other");
    const snapshot = connectionSnapshot({ env });
    expect([snapshot.connections["anthropic"], snapshot.defaults]).toEqual([
      storeConnection(other.id),
      { provider: "anthropic", model: "m-other" },
    ]);
  });

  test("YIAN_DEFAULT_CONNECTION outranks the store's, and YIAN_DEFAULT_PROVIDER outranks both", async () => {
    await add("work", "anthropic");
    await add("lab", "google");
    vars.set("YIAN_DEFAULT_CONNECTION", "lab");
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "google", model: "m-lab" });
    vars.set("YIAN_DEFAULT_PROVIDER", "Anthropic");
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "anthropic", model: "m-work" });
  });

  /** What `resolveModelConfig` says when nothing sets a provider. */
  const refusal = () => rangeError(() => resolveModelConfig({ model: "m" }, { env })).message;

  test("one that isn't its provider's default is refused, as a run records one connection per provider", async () => {
    await add("work", "anthropic");
    await add("other", "anthropic");
    await authStore().setDefault("other", { providerOnly: true });
    expect(refusal()).toBe(
      "The default connection 'work' isn't the default of its provider anthropic, 'other'; make one connection " +
        "both with `yian connection default <name>`",
    );
    // Whatever sets a provider needs no default.
    expect(resolveModelConfig({ provider: "anthropic" }, { env })["model"]).toBe("m-other");
    vars.set("YIAN_DEFAULT_CONNECTION", "other");
    expect(connectionSnapshot({ env }).defaults).toEqual({ provider: "anthropic", model: "m-other" });
  });

  const MISSING = "is missing, or this yian can't use it; set it to a connection `yian connection list` lists, or unset it";
  const NOT_DEFAULT = "isn't the default of its provider anthropic, 'other'";
  test.each<[string, string]>([
    ["gone", `YIAN_DEFAULT_CONNECTION='gone' ${MISSING}`],
    ["env:XAI_API_KEY", `YIAN_DEFAULT_CONNECTION='env:XAI_API_KEY' ${MISSING}`],
    ["work", `YIAN_DEFAULT_CONNECTION='work' ${NOT_DEFAULT}; set it to a provider's default, or unset it`],
    [
      "env:ANTHROPIC_API_KEY",
      `YIAN_DEFAULT_CONNECTION='env:ANTHROPIC_API_KEY' ${NOT_DEFAULT}; set it to a provider's default, or unset it`,
    ],
    [
      "env:GOOGLE_API_KEY",
      "Invalid YIAN_DEFAULT_CONNECTION: The environment connection env:GOOGLE_API_KEY can't be used: " +
        "GOOGLE_GEMINI_BASE_URL must use https; http is allowed only for localhost, 127.0.0.1, and ::1",
    ],
    ["env:HOME", "Invalid YIAN_DEFAULT_CONNECTION: "],
    ["sk-DO-NOT-ECHO", "Invalid YIAN_DEFAULT_CONNECTION: "],
  ])("YIAN_DEFAULT_CONNECTION=%s fails what needs a default, naming the variable, and nothing else", async (name, problem) => {
    await add("work", "anthropic");
    await add("other", "anthropic");
    await authStore().setDefault("other", { providerOnly: true });
    vars.set("ANTHROPIC_API_KEY", "sk-env").set("GOOGLE_API_KEY", "g-env");
    vars.set("GOOGLE_GEMINI_BASE_URL", "http://gw.example").set("YIAN_DEFAULT_MODEL", "m");
    vars.set("YIAN_DEFAULT_CONNECTION", name);
    const message = refusal();
    if (problem.endsWith(": ")) expect(message).toStartWith(problem);
    else expect(message).toBe(problem);
    expect(message).not.toMatch(/DO-NOT-ECHO|HOME/);
    expect(resolveModelConfig({ provider: "anthropic" }, { env })["model"]).toBe("m-other");
    // YIAN_DEFAULT_PROVIDER outranks it, so then nothing reads it.
    vars.set("YIAN_DEFAULT_PROVIDER", "anthropic");
    expect(connectionSnapshot({ env })).toMatchObject({ defaults: { provider: "anthropic" }, defaultError: null });
  });
});

test("bind records store and environment connections", async () => {
  const saved = await seedLogin(env, { provider: "anthropic", key: "saved-secret", model: "m" });
  const snapshot = connectionSnapshot({ env });
  const effective = {
    a: { provider: "anthropic", model: "m" },
    g: { provider: "google", model: "g" },
    o: { provider: "ollama", model: "l" },
  };

  const bound = snapshot.bind(effective);

  expect(bound["a"]!["_connection"]).toEqual(storeConnection(saved));
  expect(bound["g"]!["_connection"]).toEqual(ENVIRONMENT);
  expect(Object.hasOwn(bound["o"]!, "_connection")).toBe(false);
  expect(Object.hasOwn(effective.a, "_connection")).toBe(false);
});

test("bind azure endpoint rules", async () => {
  const effective = { z: { provider: "azure", model: "dep" } };

  let bound = connectionSnapshot({ env }).bind(effective)["z"]!;
  expect(Object.hasOwn(bound, "base_url")).toBe(false);
  expect(bound["_connection"]).toEqual(ENVIRONMENT);

  const saved = await seedLogin(env, {
    provider: "azure",
    key: "saved-secret",
    model: "dep",
    endpoint: "https://r.openai.azure.com/",
  });
  const snapshot = connectionSnapshot({ env });
  const store = storeConnection(saved, "https://r.openai.azure.com/");

  bound = snapshot.bind(effective)["z"]!;
  expect(bound["base_url"]).toBe("https://r.openai.azure.com/");
  expect(bound["_connection"]).toEqual(store);

  for (const base_url of ["https://r.openai.azure.com/openai/v1/", "https://R.openai.azure.com:443"]) {
    const same = { provider: "azure", model: "dep", base_url };
    bound = snapshot.bind({ z: same })["z"]!;
    expect(bound["base_url"]).toBe(base_url);
    expect(bound["_connection"]).toEqual(store);
    expect(splitModelConfig(bound)[1]).toEqual(store as unknown as Connection);
  }

  const other = { provider: "azure", model: "dep", base_url: "https://other.openai.azure.com/" };
  bound = snapshot.bind({ z: other })["z"]!;
  expect(bound["base_url"]).toBe("https://other.openai.azure.com/");
  expect(bound["_connection"]).toEqual(ENVIRONMENT);
});

test("resolve model config attaches without rereading on replay", async () => {
  // Any read of the environment, the snapshot's first step, fails the test.
  const unread: Env = (name) => {
    throw new Error(`read ${name}`);
  };
  // A run's Ollama config without a connection stays the environment's; only a fresh one reads.
  const ollama = { provider: "ollama", model: "l" };
  expect(resolveModelConfig(ollama, { env: unread, recorded: true })).toEqual(ollama);
  const local = await seedLogin(env, { provider: "ollama", model: "x", endpoint: "http://gpu-box:11434" });
  expect(resolveModelConfig(ollama, { env, recorded: true })).toEqual(ollama);
  expect(resolveModelConfig(ollama, { env })["_connection"]).toEqual({ ...storeConnection(local), method: "none" });
  const pinned = { provider: "anthropic", model: "m", _connection: STORE };
  expect(resolveModelConfig(pinned, { env: unread })).toEqual(pinned);

  expect(resolveModelConfig({ provider: "anthropic", model: "m" }, { env })["_connection"]).toEqual(ENVIRONMENT);
  const saved = await seedLogin(env, { provider: "anthropic", key: "saved-secret", model: "m" });
  expect(resolveModelConfig({ provider: "anthropic", model: "m" }, { env })["_connection"]).toEqual(
    storeConnection(saved),
  );
  const azure = await seedLogin(env, {
    provider: "azure",
    key: "saved-secret",
    model: "dep",
    endpoint: "https://r.openai.azure.com/",
  });
  const resolved = resolveModelConfig({ provider: "azure", model: "dep" }, { env });
  expect(resolved["base_url"]).toBe("https://r.openai.azure.com/");
  expect(resolved["_connection"]).toEqual(storeConnection(azure, "https://r.openai.azure.com/"));
});

test("connection credentials per provider", async () => {
  const saved = await seedLogin(env, { provider: "anthropic", key: "saved-anth-key", model: "m" });
  const pinned = storeConnection(saved);
  const read = (connection: unknown) => connectionCredentials(connection, "anthropic", { env });
  const keyOf = async (connection: unknown) => ((await read(connection)).credentials as ApiKeyCredentials).apiKey;

  expect((await read(pinned)).endpoint).toBe("https://api.anthropic.com");
  expect(await keyOf(pinned)).toBe("saved-anth-key");

  // A rotated key keeps the id, so a run on it goes on with the new key.
  expect(await seedLogin(env, { provider: "anthropic", key: "rotated-key", model: "m2" })).toBe(saved);
  expect(await keyOf(pinned)).toBe("rotated-key");

  // Another endpoint is another connection, even under the same name.
  await seedLogin(env, { provider: "anthropic", key: "other-key", model: "m", endpoint: "https://gw.example" });
  const names = { connection: "anthropic", provider: "anthropic", recordedId: saved };
  expect(await faultOf(read(pinned))).toEqual({
    ...names,
    code: "provider.connection_changed",
    message: changed("anthropic"),
    currentId: authStore().read().connections[0]!.id,
  });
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
  /** What a call of `provider` sends, and where: its access with each secret shown. */
  const read = async (provider: string, connection: unknown = provider === "ollama" ? null : ENVIRONMENT) => {
    const { credentials, ...access } = await connectionCredentials(connection, provider, { env });
    return { ...access, key: credentials === null ? null : (credentials as ApiKeyCredentials).apiKey };
  };

  test("each variable's, as its env: connection names it", async () => {
    for (const { variable, provider, method } of ENV_CONNECTION_VARIABLES) {
      if (provider === "openai") continue;
      for (const url of [null, "https://env-host.example/base"]) {
        vars = new Map([["YIAN_AUTH_FILE", join(home, "auth.json")]]);
        if (method !== "none") vars.set(variable, KEY);
        const base = PROVIDER_BASE_URL_ENV[provider];
        if (url !== null && base !== undefined) vars.set(base, url);
        if (provider === "azure" && url === null) continue;
        const { endpoint } = envConnections(env).connections.get(`env:${variable}`)!;
        const adToken = method === "ad_token" ? { adToken: true } : {};
        expect([variable, url, await read(provider)]).toEqual([
          variable,
          url,
          { endpoint, key: method === "none" ? null : KEY, ...adToken },
        ]);
        if (url !== null && base !== undefined) expect(endpoint).toBe(url);
      }
    }
  });

  test("Ollama's user name and password are its URL's, which goes without them", async () => {
    vars.set("OLLAMA_BASE_URL", "http://user:p%40ss@localhost:11434/v1");
    expect(await read("ollama")).toEqual({ endpoint: "http://localhost:11434", key: null, basic: ["user", "p@ss"] });
  });

  test("one unset, or whose URL can't carry a key, is a fault that names variables only", async () => {
    const names = { provider: "xai", connection: "env:XAI_API_KEY", recordedId: null, currentId: null };
    const missing = "provider.connection_missing";
    expect(await faultOf(read("xai"))).toEqual({
      ...names,
      code: missing,
      message:
        "API key for provider 'xai' is not set. Please set the XAI_API_KEY environment variable (e.g. add " +
        "XAI_API_KEY=your_key to your .env file).",
    });
    vars.set("ANTHROPIC_API_KEY", KEY);
    vars.set("ANTHROPIC_BASE_URL", "http://user:pw-3c11@gw.example");
    const refused = await faultOf(read("anthropic"));
    expect(refused).toMatchObject({ code: missing, connection: "env:ANTHROPIC_API_KEY" });
    expect(refused.message).toStartWith(
      "The environment connection env:ANTHROPIC_API_KEY can't be used: ANTHROPIC_BASE_URL must be",
    );
    for (const value of ["pw-3c11", "gw.example", KEY]) expect(refused.message).not.toContain(value);
    // Nor is a value that can't go in a header.
    vars.delete("ANTHROPIC_BASE_URL");
    vars.set("ANTHROPIC_API_KEY", `${KEY}\nX-Other: 1`);
    expect((await faultOf(read("anthropic"))).message).toBe(
      "The environment connection env:ANTHROPIC_API_KEY can't be used: Invalid API key credential",
    );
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
  const recorded = resolveModelConfig({ provider: "openai", model: "gpt-x" }, { env })["_connection"] as Connection;
  expect(recorded).toEqual({
    ...storeConnection(id, "https://gw.example/v1"),
    organization: "org-a",
    header_names: ["X-Gateway"],
  });
  await connectionCredentials(recorded, "openai", { env });
  const { header_names: _names, ...withoutNames } = recorded;
  for (const record of [
    { ...recorded, endpoint: "https://evil.example/v1" },
    { ...recorded, organization: "org-b" },
    { ...recorded, project: "proj" },
    { ...recorded, header_names: ["X-Other"] },
    withoutNames,
  ]) {
    expect(await faultOf(connectionCredentials(record, "openai", { env }))).toEqual({
      code: "provider.connection_changed",
      message: changed("openai"),
      connection: "openai",
      provider: "openai",
      recordedId: id,
      currentId: id,
    });
  }
  // Nor is an id another provider's record names.
  const other = await faultOf(connectionCredentials(storeConnection(id), "anthropic", { env }));
  expect([other.code, other.message]).toEqual(["provider.connection_changed", changed("anthropic")]);
});

test("a pinned connection is read from the store given, never from the file its record names", async () => {
  const login = { provider: "anthropic", model: "m" };
  const id = await seedLogin(env, { ...login, key: "sk-recorded" });
  const recorded = connectionSnapshot({ env }).connections["anthropic"]!;
  expect(recorded).toEqual(storeConnection(id));
  // It says what a resume needs, without the path.
  const elsewhere =
    "This run started with another auth file. Resume it with that file, as YIAN_AUTH_FILE or `connections`; " +
    "if its login is gone, start a new run";

  // The same store at another path: the id finds its connection, whatever path was recorded.
  mkdirSync(join(home, "moved"), { mode: 0o700 });
  const moved = new ConnectionStore(join(home, "moved", "auth.json"));
  copyFileSync(authStore().path, moved.path);
  const { credentials } = await connectionCredentials(recorded, "anthropic", { env, store: moved });
  expect((credentials as ApiKeyCredentials).apiKey).toBe("sk-recorded");

  // Another store doesn't have it, so nothing opens the recorded file.
  const empty = new ConnectionStore(join(home, "moved", "other.json"));
  const another = new ConnectionStore(join(home, "moved", "another.json"));
  await seedLogin(another.path, { ...login, key: "sk-another" });
  for (const [store, code] of [[empty, "missing"], [another, "changed"], [false, "missing"]] as const) {
    const fault = await faultOf(connectionCredentials(recorded, "anthropic", { env, store }));
    expect([fault.code, fault.message]).toEqual([`provider.connection_${code}`, elsewhere]);
  }
  vars.set("YIAN_AUTH_FILE", empty.path);
  expect((await rejected(connectionCredentials(recorded, "anthropic", { env }))).message).toBe(elsewhere);
});

test("a pinned connection its own store lost is gone, through a linked folder too", async () => {
  const id = await seedLogin(env, { provider: "anthropic", model: "m", key: "sk-recorded" });
  await authStore().remove("anthropic");
  // Above the store's own folder, which can't be a link.
  symlinkSync(dirname(home), join(home, "link"));
  const linked = new ConnectionStore(join(home, "link", relative(dirname(home), authStore().path)));
  for (const store of [authStore(), linked]) {
    const fault = await faultOf(connectionCredentials(storeConnection(id), "anthropic", { env, store }));
    expect(fault.message).toBe(gone("anthropic"));
  }
});

test("a snapshot without a store gives the environment's connections alone", async () => {
  await seedLogin(env, { provider: "anthropic", key: "sk-saved", model: "saved-model" });
  vars.delete("YIAN_DEFAULT_PROVIDER");
  vars.delete("YIAN_DEFAULT_MODEL");
  vars.set("OPENAI_API_KEY", "sk-environment");
  const saved = connectionSnapshot({ env });
  expect([saved.defaults, saved.connections["anthropic"]!.source]).toEqual([
    { provider: "anthropic", model: "saved-model" },
    "store",
  ]);
  const none = connectionSnapshot({ env, store: false });
  expect([none.defaults, none.providerModels, none.connections["anthropic"]]).toEqual([{}, {}, ENVIRONMENT]);
  expect(none.connections["openai"]!.source).toBe("environment");

  await authStore().setDefaultEmbedding("openai/saved-embedding");
  expect(defaultEmbedding({ env })).toEqual({ provider: "openai", model: "saved-embedding" });
  expect(defaultEmbedding({ env, store: false })).toBeNull();
});

test("snapshot records saved settings without values", async () => {
  const savedHeader = "saved-gw-7c2e91";
  const openai = await seedLogin(env, {
    provider: "openai",
    key: "sk-saved-4b1f",
    headers: { "X-Gateway": savedHeader },
    model: "gpt-x",
    organization: "org-saved",
    project: "proj-saved",
  });
  const anthropic = await seedLogin(env, {
    provider: "anthropic",
    key: "sk-ant-saved",
    headers: { "X-Trace": "t", "X-Gateway": "g" },
    model: "m",
    makeDefault: false,
  });
  const plain = await seedLogin(env, { provider: "google", key: "g-saved", model: "g", makeDefault: false });

  const { connections } = connectionSnapshot({ env });

  expect(connections["openai"]).toEqual({
    ...storeConnection(openai, "https://api.openai.com/v1"),
    organization: "org-saved",
    project: "proj-saved",
    header_names: ["X-Gateway"],
  });
  expect(connections["anthropic"]).toEqual({ ...storeConnection(anthropic), header_names: ["X-Gateway", "X-Trace"] });
  expect(connections["google"]).toEqual(storeConnection(plain));
  expect(JSON.stringify(connections)).not.toContain(savedHeader);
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
  await ask({ provider: "anthropic", model: "m", _connection: ENVIRONMENT }, send);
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
    const bound = connectionSnapshot({ env }).bindOne({ provider, model: "m" });
    const model = await chatModelFromConfig(bound, { env, send, recorded: true, onWarning: () => {} });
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
      const bound = connectionSnapshot({ env }).bindOne({ provider, model: "m" });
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
        recorded: true,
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
    await ask({ provider, model: "m", ...(provider === "azure" && { base_url: vars.get(base!) }) }, send);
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
  // A config base_url on another resource reads the environment key instead of the saved one, whose resource it is.
  vars.set("AZURE_OPENAI_API_KEY", "az-env-key");
  vars.set("AZURE_OPENAI_ENDPOINT", "https://other.openai.azure.com");
  const { requests, send } = recorder();
  await ask({ provider: "azure" }, send);
  await ask({ provider: "azure", model: "dep", base_url: "https://R.openai.azure.com:443/openai/v1" }, send);
  await ask({ provider: "azure", model: "dep", base_url: "https://other.openai.azure.com/" }, send);
  const path = "openai/deployments/dep/chat/completions?api-version=2025-03-01-preview";
  expect(requests.map(({ url, headers }) => [url, headers.get("api-key")])).toEqual([
    [`https://r.openai.azure.com/${path}`, "az-key"],
    [`https://r.openai.azure.com/${path}`, "az-key"],
    [`https://other.openai.azure.com/${path}`, "az-env-key"],
  ]);
  // Neither key goes to a third one.
  const third = ask({ provider: "azure", model: "dep", base_url: "https://third.openai.azure.com/" }, send);
  expect((await faultOf(third)).message).toStartWith("llm_config.base_url names another Azure resource");
  expect(requests).toHaveLength(3);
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

  test("an Ollama config a run bound without a connection stays the environment's", async () => {
    vars.set("OLLAMA_BASE_URL", "http://127.0.0.1:9");
    const config = connectionSnapshot({ env }).bindOne({ provider: "ollama", model: "l" });
    await seedLogin(env, { provider: "ollama", model: "l", endpoint: "http://gpu-box:11434" });
    const model = (await defaultModelAccess(env).createModel(config, BUILD)) as RouteModel;
    expect(model.route.baseUrl).toBe("http://127.0.0.1:9");
    const fresh = await chatModelFromConfig(config, { env });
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
  // An Azure base_url on another resource reads the environment key.
  await ask({ provider: "azure", model: "dep", base_url: "https://other.openai.azure.com/" }, send);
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
  test.each([[["X-Other"]], [["X-Gateway", "X-Trace"]], [null]])("%p", async (names) => {
    noProviderKeys();
    await seedLogin(env, { provider: "anthropic", key: "sk-ant", headers: { "X-Gateway": SAVED_HEADER }, model: "m" });
    const recorded = resolveModelConfig({ provider: "anthropic", model: "m" }, { env });
    const { header_names: _, ...connection } = recorded["_connection"] as Connection;
    const other = { ...recorded, _connection: names === null ? connection : { ...connection, header_names: names } };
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
      ["env:VLLM_API_KEY", `The environment connection env:VLLM_API_KEY can't be used: VLLM_BASE_URL ${plain}. If the server takes no key, unset VLLM_API_KEY instead`],
    ]);
    // A key's endpoint never carries credentials, a query or a fragment, and the refusal never echoes it.
    const hidden = ["https://user:do-not-echo@gw.example/v1", "https://gw.example/v1?do-not-echo", "https://gw.example/#do-not-echo"];
    for (const url of hidden) {
      const reason = envConnections(envOf({ OPENAI_API_KEY: "sk", OPENAI_BASE_URL: url })).refused.get("env:OPENAI_API_KEY");
      expect(reason).toStartWith("The environment connection env:OPENAI_API_KEY can't be used: OPENAI_BASE_URL ");
      expect(reason).not.toContain("do-not-echo");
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
    for (const allow of [["Work"], ["env:HOME"], "work"]) {
      expect(() => connectionView(store, vars, { allow: allow as never })).toThrow(RangeError);
    }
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
        "for localhost, 127.0.0.1, and ::1. If the server takes no key, unset VLLM_API_KEY instead",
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

    /** Snapshot, resolve, list and resolve credentials for `provider`'s configs, then build and call each. */
    const drive = async (provider: string) => {
      const base: AgentConfig = provider === "azure" ? { provider, model: "m", base_url: AZURE } : { provider, model: "m" };
      connectionSnapshot({ env: recording });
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
      const configs = [
        resolveModelConfig(base, { env: recording }),
        legacyConnectionConfig(base),
      ];
      for (const config of configs) {
        callCredentials(config, { env: recording });
        if (config["_connection"] !== undefined) {
          // Only the reads count.
          await connectionCredentials(config["_connection"], provider, { env: recording }).catch(() => null);
        }
        await chatModelFromConfig(config, { env: recording, send: fake, onWarning: () => {} })
          .then((model) => collect(model.stream(REQUEST)))
          .catch(() => null);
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
