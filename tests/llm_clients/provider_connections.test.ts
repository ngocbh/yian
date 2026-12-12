/**
 * Provider connections: the credentials and headers a model reads from the environment and the
 * store. The factory tests build the model with `chatModelFromConfig` and check what a recording
 * `send` receives (it answers 400, so a test checks the request). The environment table test
 * also builds and calls a model for every provider and connection source, so the factory's reads
 * are held to the same table.
 */

import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { ENTRIES, type Env } from "../../src/defaults.ts";
import { collect } from "../../src/llm/events.ts";
import { Message, Request, TextPart } from "../../src/llm/messages.ts";
import { ENV_CONNECTION_VARIABLES, PROVIDER_API_KEY_ENV } from "../../src/llm_clients/api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  type Credentials,
  OAuthCredentials,
  type ProviderSelection,
} from "../../src/llm_clients/auth/common.ts";
import { AuthStore, ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import {
  azureResourceEndpoint,
  HostConnection,
  LLMConfig,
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
  HOST_KEY_MARKER,
  headerNameDiff,
  keyIdentity,
  legacyConnectionConfig,
  legacyConnectionMap,
  refusedBlock,
  resolveModelConfig,
  resolveRequested,
  splitModelConfig,
  validateConnection,
} from "../../src/llm_clients/connection.ts";
import { chatModelFromConfig, defaultModelAccess, type SavedKeys } from "../../src/llm_clients/factory.ts";
import { requireConcreteSelection, validateLayer } from "../../src/llm_clients/layers.ts";
import type { Send } from "../../src/platform.ts";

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
const MARKED = { provider: "anthropic", model: "m", [HOST_KEY_MARKER]: true, api_key: "k" };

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
function authStore(): AuthStore {
  return new AuthStore(null, { env });
}

/** Return the connection a snapshot records for the saved API-key login `selection`. */
function storeConnection(selection: ProviderSelection, endpoint: string | null = null): Connection {
  return {
    method: "api_key",
    source: "store",
    credential_id: selection.credentialId,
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

  expect(rangeError(() => validateConnection(ENVIRONMENT, "ollama")).message).toMatch(/not used for provider ollama/);
  for (const provider of ["unknown-secret", null, ["openai"]]) {
    expect(rangeError(() => validateConnection(ENVIRONMENT, provider)).message).toMatch(
      /not used for an unsupported provider$/,
    );
  }
});

test("bind records host settings on marked agents only", () => {
  // What a snapshot reads with no saved login and no provider key in the environment.
  const snapshot = new ConnectionSnapshot({
    defaults: {},
    providerModels: {},
    connections: {
      openai: { ...ENVIRONMENT, source: "missing", endpoint: "https://api.openai.com/v1" },
      anthropic: ENVIRONMENT,
    },
  });
  const host = new HostConnection({
    apiKey: "sk-host-6d1e",
    organization: "org-abc",
    project: "proj-abc",
    headers: { "X-Trace": "t", "X-Gateway": HEADER_VALUE },
  });
  const effective = {
    o: { provider: "openai", model: "m" },
    a: { provider: "anthropic", model: "m" },
  };
  const bound = snapshot.bind(effective, { hostKeyProvider: "openai", hostSettings: host });
  expect(bound["o"]!["organization"]).toBe("org-abc");
  expect(bound["o"]!["project"]).toBe("proj-abc");
  expect(bound["o"]!["_header_names"]).toEqual(["X-Gateway", "X-Trace"]);
  expect(bound["a"]).toEqual({ provider: "anthropic", model: "m", _connection: ENVIRONMENT });
  expect(JSON.stringify(bound)).not.toContain(HEADER_VALUE);
  expect(JSON.stringify(bound)).not.toContain("sk-host-6d1e");
  expect(Object.hasOwn(bound["o"]!, "api_key")).toBe(false);
  expect(Object.hasOwn(effective.o, "organization")).toBe(false);

  const plain = snapshot.bind(effective, {
    hostKeyProvider: "openai",
    hostSettings: new HostConnection({ apiKey: "k" }),
  });
  for (const key of ["organization", "project", "_header_names"]) {
    expect(Object.hasOwn(plain["o"]!, key)).toBe(false);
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
      { ...OPENAI_STORE, source: "host", credential_id: null, store_path: null, organization: "org-a" },
      "saved API-key login",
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

test("header name diff names missing and unrecorded headers ignoring case", () => {
  expect(headerNameDiff(["X-Trace", "X-Gateway"], ["x-gateway", "X-TRACE"])).toBeNull();
  expect(headerNameDiff([], [])).toBeNull();
  expect(headerNameDiff(["X-Trace", "X-Gateway"], ["x-gateway", "X-Extra", "A-New"])).toBe(
    "missing X-Trace; not recorded A-New, X-Extra",
  );
  expect(headerNameDiff(["X-Trace"], [])).toBe("missing X-Trace");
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

test("legacy adds environment connection except host key and keyless", () => {
  expect(legacyConnectionConfig({ provider: "anthropic", model: "m" })).toEqual({
    provider: "anthropic",
    model: "m",
    _connection: ENVIRONMENT,
  });
  expect(
    Object.hasOwn(
      legacyConnectionConfig({ provider: "anthropic", model: "m", [HOST_KEY_MARKER]: true }),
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
  expect(
    legacyConnectionConfig({ provider: "anthropic", model: "m", [HOST_KEY_MARKER]: undefined })["_connection"],
  ).toEqual(ENVIRONMENT);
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

test("split model config needs the recorded headers", () => {
  const names = ["X-Gateway", "X-Trace"];
  let error = thrown(() => splitModelConfig({ ...MARKED, _header_names: names }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("X-Gateway");
  expect(error.message).toContain("X-Trace");
  expect(error.message).toContain("pass them to advance as headers, with apiKey");
  error = thrown(() =>
    splitModelConfig({
      ...MARKED,
      _header_names: names,
      headers: { "X-Gateway": HEADER_VALUE, "X-Other": HEADER_VALUE },
    }),
  );
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("X-Trace");
  expect(error.message).toContain("X-Other");
  expect(error.message).not.toContain(HEADER_VALUE);
  error = thrown(() => splitModelConfig({ ...MARKED, headers: { "X-Gateway": HEADER_VALUE } }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("X-Gateway");

  // Names compare without case.
  const [validated] = splitModelConfig({
    ...MARKED,
    _header_names: names,
    headers: { "x-gateway": HEADER_VALUE, "X-TRACE": "t" },
  });
  expect(validated.headers).toEqual({ "x-gateway": HEADER_VALUE, "X-TRACE": "t" });
});

describe("split model config rejects malformed header names", () => {
  const rows: [string, unknown][] = [
    ["empty", []],
    ["unsorted", ["X-Trace", "X-Gateway"]],
    ["case-duplicate", ["X-Gateway", "x-gateway"]],
    ["not-a-token", ["bad name"]],
    ["refused", ["Authorization"]],
    ["not-a-list", "X-Gateway"],
    ["not-text", [1n]],
  ];
  test.each(rows)("%s", (_id, names) => {
    const error = rangeError(() =>
      splitModelConfig({ ...MARKED, _header_names: names, headers: { "X-Gateway": "v" } }),
    );
    expect(error.message).toContain("_header_names");
  });
});

test("split model config reads an undefined marker as absent and names a missing provider None", () => {
  const [validated] = splitModelConfig({ provider: "anthropic", model: "m", [HOST_KEY_MARKER]: undefined });
  expect(validated.provider).toBe("anthropic");
  const error = thrown(() => splitModelConfig({ model: "m", [HOST_KEY_MARKER]: true }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toStartWith("This run's None API key");
});

test("snapshot connections are frozen copies", () => {
  const snapshot = new ConnectionSnapshot({ defaults: {}, providerModels: {}, connections: { anthropic: ENVIRONMENT } });
  expect(() => {
    (snapshot.connections["anthropic"] as Connection).source = "store";
  }).toThrow(TypeError);
  expect(snapshot.connections["anthropic"]!.source).toBe("environment");
  expect(ENVIRONMENT.source).toBe("environment");
});

test("split model config refuses header names without the marker", () => {
  const { [HOST_KEY_MARKER]: _marker, ...unmarked } = MARKED;
  const error = rangeError(() =>
    splitModelConfig({ ...unmarked, _header_names: ["X-Gateway"], headers: { "X-Gateway": "v" } }),
  );
  expect(error.message).toContain("_header_names");
});

test("split and resolve carry headers beside the key", () => {
  const config = new LLMConfig({
    provider: "anthropic",
    model: "m",
    api_key: "k",
    headers: { "X-Gateway": HEADER_VALUE },
  });
  const [validated] = splitModelConfig(config);
  expect(validated.headers).toEqual({ "X-Gateway": HEADER_VALUE });
  expect(validated.apiKey).toBe("k");
  let resolved = resolveModelConfig(config, { env });
  expect(resolved["headers"]).toEqual({ "X-Gateway": HEADER_VALUE });
  expect(resolved["api_key"]).toBe("k");
  resolved = resolveModelConfig(
    { ...MARKED, _header_names: ["X-Gateway"], headers: { "X-Gateway": HEADER_VALUE } },
    { env },
  );
  expect(resolved["headers"]).toEqual({ "X-Gateway": HEADER_VALUE });
  expect(Object.hasOwn(resolved, "_header_names")).toBe(false);
  // The OpenAI route resolves through the snapshot and still keeps them.
  resolved = resolveModelConfig(
    { provider: "openai", model: "m", api_key: "k", organization: "org-abc", headers: { "X-Gateway": HEADER_VALUE } },
    { env },
  );
  expect(resolved["organization"]).toBe("org-abc");
  expect(resolved["headers"]).toEqual({ "X-Gateway": HEADER_VALUE });
});

test("layers refuse recorded header names", () => {
  expect(rangeError(() => validateLayer({ provider: "anthropic", _header_names: ["X-Gateway"] })).message).toContain(
    "_header_names is internal to recorded runs",
  );
});

test("a recorded map takes settings only beside the marker", () => {
  const marked: Record<string, unknown> = {
    provider: "openai",
    model: "m",
    [HOST_KEY_MARKER]: true,
    organization: "org-abc",
    project: "proj-abc",
    _header_names: ["X-Gateway"],
  };
  requireConcreteSelection(marked, { path: "agent" });
  for (const key of ["organization", "project", "_header_names"]) {
    const unmarked = { provider: "openai", model: "m", [key]: marked[key] };
    expect(rangeError(() => requireConcreteSelection(unmarked, { path: "agent" })).message).toContain(
      `'agent' has ${key} without a host key`,
    );
  }
  for (const names of [[], ["X-B", "X-A"], ["Authorization"], "X-A"]) {
    expect(
      rangeError(() => requireConcreteSelection({ ...marked, _header_names: names }, { path: "agent" })).message,
    ).toMatch(/'agent'.*_header_names/);
  }
  expect(
    rangeError(() => requireConcreteSelection({ ...marked, organization: "has space" }, { path: "agent" })).message,
  ).toMatch(/'agent'.*organization/);
  for (const key of ["organization", "project"]) {
    const anthropic = { ...marked, provider: "anthropic", [key]: marked[key] };
    delete anthropic[key === "project" ? "organization" : "project"];
    expect(rangeError(() => requireConcreteSelection(anthropic, { path: "agent" })).message).toContain(
      `'agent': ${key} applies only to provider openai`,
    );
  }
  expect(
    rangeError(() => requireConcreteSelection({ ...marked, headers: { "X-Gateway": "v" } }, { path: "agent" })).message,
  ).toContain("headers");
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

  test("checkModelConfig accepts the block beside a host key on a subscription connection", () => {
    // A host key sends the same agent to the Responses API, which accepts the block.
    checkModelConfig({ ...subscription, api_key: "host-key" });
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
      [HOST_KEY_MARKER]: undefined,
      _header_names: undefined,
      api_key: undefined,
      base_url: undefined,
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
    expect(refusedBlock({ provider: "azure", model: "m" })).toBe("");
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
  const saved = await authStore().save("anthropic", new ApiKeyCredentials("saved-secret"), "m");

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
    await store.save("anthropic", new ApiKeyCredentials("saved-secret"), "m");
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
    write({ version: 1, default_provider: null, providers: {} });
    expect(store.read().defaultEmbedding).toBeNull();

    write({ version: 1, default_provider: null, providers: {}, default_embedding: null });
    expect(thrown(() => store.read())).toBeInstanceOf(AuthError);
  });
});

describe("snapshot rejects impossible saved logins", () => {
  const key = { api_key: "k" };
  const oauth = { access_token: "a", refresh_token: "r", expires_at: 9999999999, account_id: "acct", residency: null };
  // `save` refuses these logins, so each is written to the store file as another writer could.
  const rows: [string, string, object | null, string | null][] = [
    ["openai", "none", null, null],
    ["openai", "api_key", key, "http://api.example/v1"],
    ["anthropic", "subscription", oauth, null],
    ["google", "api_key", key, "https://example.com/"],
    ["azure", "api_key", key, null],
    ["azure", "none", null, "https://r.openai.azure.com/"],
    ["azure", "api_key", key, "http://r.openai.azure.com/"],
    ["ollama", "api_key", key, null],
    ["anthropic", "none", null, null],
  ];
  test.each(rows)("%s %#", (provider, method, credentials, endpoint) => {
    const entry = { method, model: "m", credential_id: "a".repeat(32), credentials, ...(endpoint ? { endpoint } : {}) };
    const store = { version: 1, default_provider: null, providers: { [provider]: entry } };
    writeFileSync(join(home, "auth.json"), JSON.stringify(store), { mode: 0o600 });
    expect(rangeError(() => connectionSnapshot({ env })).message).toBe(
      `The saved ${provider} login is invalid; run 'yian auth ${provider}' again`,
    );
  });
});

test("snapshot accepts keyless logins and skips unsupported ones", async () => {
  const store = authStore();
  await store.save("ollama", null, "l", { makeDefault: false });
  await store.save("vllm", null, "v", { makeDefault: false });
  await store.save("claude", new ApiKeyCredentials("k"), "c", { makeDefault: false });

  const snapshot = connectionSnapshot({ env });

  expect(snapshot.providerModels["ollama"]).toBe("l");
  expect(snapshot.connections["vllm"]).toEqual(ENVIRONMENT);
  expect(Object.hasOwn(snapshot.providerModels, "claude")).toBe(false);
  expect(Object.hasOwn(snapshot.connections, "claude")).toBe(false);

  vars.delete("YIAN_DEFAULT_PROVIDER");
  await store.setDefault("claude");
  expect(rangeError(() => connectionSnapshot({ env })).message).toContain(
    "saved default provider 'claude' is not supported",
  );
  // An empty value counts as unset.
  vars.set("YIAN_DEFAULT_PROVIDER", "");
  expect(rangeError(() => connectionSnapshot({ env })).message).toContain(
    "saved default provider 'claude' is not supported",
  );
});

test("bind records store and environment connections", async () => {
  const saved = await authStore().save("anthropic", new ApiKeyCredentials("saved-secret"), "m");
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

  const hosted = snapshot.bind(effective, { hostKeyProvider: "anthropic" });
  expect(hosted["a"]![HOST_KEY_MARKER]).toBe(true);
  expect(Object.hasOwn(hosted["a"]!, "_connection")).toBe(false);
  expect(hosted["g"]!["_connection"]).toEqual(ENVIRONMENT);
});

test("bind azure endpoint rules", async () => {
  const effective = { z: { provider: "azure", model: "dep" } };

  let bound = connectionSnapshot({ env }).bind(effective)["z"]!;
  expect(Object.hasOwn(bound, "base_url")).toBe(false);
  expect(bound["_connection"]).toEqual(ENVIRONMENT);

  const saved = await authStore().save("azure", new ApiKeyCredentials("saved-secret"), "dep", {
    endpoint: "https://r.openai.azure.com/",
  });
  const snapshot = connectionSnapshot({ env });
  const store = storeConnection(saved, "https://r.openai.azure.com/");

  bound = snapshot.bind(effective)["z"]!;
  expect(bound["base_url"]).toBe("https://r.openai.azure.com/");
  expect(bound["_connection"]).toEqual(store);

  const same = { provider: "azure", model: "dep", base_url: "https://r.openai.azure.com/openai/v1/" };
  bound = snapshot.bind({ z: same })["z"]!;
  expect(bound["base_url"]).toBe("https://r.openai.azure.com/openai/v1/");
  expect(bound["_connection"]).toEqual(store);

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
  expect(resolveModelConfig({ provider: "ollama", model: "l" }, { env: unread })).toEqual({
    provider: "ollama",
    model: "l",
  });
  const pinned = { provider: "anthropic", model: "m", _connection: STORE };
  expect(resolveModelConfig(pinned, { env: unread })).toEqual(pinned);

  expect(resolveModelConfig({ provider: "anthropic", model: "m" }, { env })["_connection"]).toEqual(ENVIRONMENT);
  const saved = await authStore().save("anthropic", new ApiKeyCredentials("saved-secret"), "m");
  expect(resolveModelConfig({ provider: "anthropic", model: "m" }, { env })["_connection"]).toEqual(
    storeConnection(saved),
  );
  const azure = await authStore().save("azure", new ApiKeyCredentials("saved-secret"), "dep", {
    endpoint: "https://r.openai.azure.com/",
  });
  const resolved = resolveModelConfig({ provider: "azure", model: "dep" }, { env });
  expect(resolved["base_url"]).toBe("https://r.openai.azure.com/");
  expect(resolved["_connection"]).toEqual(storeConnection(azure, "https://r.openai.azure.com/"));
});

test("resolve model config leaves a host key unpinned, and keeps or pins openai's host connection", async () => {
  // Any read of the environment, the snapshot's first step, fails the test.
  const unread: Env = (name) => {
    throw new Error(`read ${name}`);
  };
  const hosted = resolveModelConfig({ provider: "anthropic", model: "m", api_key: "k" }, { env: unread });
  expect(Object.hasOwn(hosted, "_connection")).toBe(false);
  const host = new ConnectionSnapshot({ defaults: {}, providerModels: {}, connections: {} }).hostConnection();
  const recorded = { provider: "openai", model: "m", api_key: "k", _connection: host };
  expect(resolveModelConfig(recorded, { env: unread })["_connection"]).toEqual(host);

  await authStore().save("anthropic", new ApiKeyCredentials("saved-secret"), "m");
  expect(resolveModelConfig({ provider: "openai", model: "m", api_key: "k" }, { env })["_connection"]).toEqual(host);
});

test("connection credentials per provider", async () => {
  const saved = await authStore().save("anthropic", new ApiKeyCredentials("saved-anth-key"), "m", {
    makeDefault: false,
  });
  const pinned = storeConnection(saved);

  const credentials = await connectionCredentials(pinned, "anthropic", { env });
  expect((credentials as ApiKeyCredentials).apiKey).toBe("saved-anth-key");

  await authStore().save("anthropic", new ApiKeyCredentials("other-key"), "m", { makeDefault: false });
  let error = await rejected(connectionCredentials(pinned, "anthropic", { env }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("yian auth anthropic");
  await authStore().remove("anthropic");
  error = await rejected(connectionCredentials(pinned, "anthropic", { env }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("yian auth anthropic");
  error = await rejected(connectionCredentials(ENVIRONMENT, "anthropic", { env }));
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("read by its client");
});

test("snapshot records saved settings without values", async () => {
  const savedHeader = "saved-gw-7c2e91";
  const openai = await authStore().save(
    "openai",
    new ApiKeyCredentials("sk-saved-4b1f", { "X-Gateway": savedHeader }),
    "gpt-x",
    { organization: "org-saved", project: "proj-saved" },
  );
  const anthropic = await authStore().save(
    "anthropic",
    new ApiKeyCredentials("sk-ant-saved", { "X-Trace": "t", "X-Gateway": "g" }),
    "m",
    { makeDefault: false },
  );
  const plain = await authStore().save("google", new ApiKeyCredentials("g-saved"), "g", { makeDefault: false });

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
function saveOpenAIWithSettings(options: { makeDefault?: boolean } = {}): Promise<ProviderSelection> {
  return authStore().save(
    "openai",
    new ApiKeyCredentials("sk-saved-4b1f", { "X-Gateway": SAVED_HEADER }),
    "gpt-x",
    { organization: "org-saved", project: "proj-saved", ...options },
  );
}

test("non-OpenAI connection adds no OpenAI route", async () => {
  vars.set("ANTHROPIC_API_KEY", "env-key");
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "m", _connection: ENVIRONMENT }, send);
  expect(requests.map(({ url, headers }) => [url, headers.get("x-api-key")])).toEqual([[ANTHROPIC_URL, "env-key"]]);
});

test("a host key on a non-OpenAI connection adds no OpenAI route", async () => {
  vars.set("ANTHROPIC_API_KEY", "env-key");
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "m", api_key: "host-key", _connection: ENVIRONMENT }, send);
  expect(requests.map(({ url, headers }) => [url, headers.get("x-api-key")])).toEqual([[ANTHROPIC_URL, "host-key"]]);
});

test("saved key reaches the client", async () => {
  await authStore().save("anthropic", new ApiKeyCredentials("saved-anth-key"), "claude-x", { makeDefault: false });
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

test("host key beats saved login and sets no endpoint", async () => {
  await authStore().save("anthropic", new ApiKeyCredentials("saved-anth-key"), "m", { makeDefault: false });
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "m", api_key: "host" }, send);
  const recorded = legacyConnectionConfig({ provider: "anthropic", model: "m", [HOST_KEY_MARKER]: true });
  await ask({ ...recorded, api_key: "host" }, send);
  expect(requests.map(({ url, headers }) => [url, headers.get("x-api-key")])).toEqual([
    [ANTHROPIC_URL, "host"],
    [ANTHROPIC_URL, "host"],
  ]);
});

test("azure saved login reaches client", async () => {
  await authStore().save("azure", new ApiKeyCredentials("az-key"), "dep", {
    endpoint: "https://r.openai.azure.com/",
    makeDefault: false,
  });
  vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
  // A config base_url on another resource reads the environment key instead of the saved one.
  vars.set("AZURE_OPENAI_API_KEY", "az-env-key");
  const { requests, send } = recorder();
  await ask({ provider: "azure" }, send);
  await ask({ provider: "azure", model: "dep", base_url: "https://other.openai.azure.com/" }, send);
  const path = "openai/deployments/dep/chat/completions?api-version=2025-03-01-preview";
  expect(requests.map(({ url, headers }) => [url, headers.get("api-key")])).toEqual([
    [`https://r.openai.azure.com/${path}`, "az-key"],
    [`https://other.openai.azure.com/${path}`, "az-env-key"],
  ]);
});

test("saved OpenAI settings reach the client", async () => {
  noProviderKeys();
  await saveOpenAIWithSettings();
  const reads = spyOn(AuthStore.prototype, "credentials");
  try {
    const { requests, send } = recorder();
    await ask({ provider: "openai", model: "gpt-x" }, send);
    expect(picked(requests[0]!.headers, [...SETTING_HEADERS, "authorization"])).toEqual({
      "openai-organization": "org-saved",
      "openai-project": "proj-saved",
      "x-gateway": SAVED_HEADER,
      authorization: "Bearer sk-saved-4b1f",
    });
    // The key is still resolved per request: once at build, once for the request.
    expect(reads).toHaveBeenCalledTimes(2);
  } finally {
    reads.mockRestore();
  }
});

describe("a run's saved keys", () => {
  const BUILD = { nodeId: "n", signal: new AbortController().signal };

  test("one model access reads a saved API key once for all its builds", async () => {
    noProviderKeys();
    await authStore().save("anthropic", new ApiKeyCredentials("sk-ant"), "claude-x", { makeDefault: false });
    await saveOpenAIWithSettings({ makeDefault: false });
    const reads = spyOn(AuthStore.prototype, "credentials");
    try {
      const access = defaultModelAccess(env);
      for (let i = 0; i < 3; i++) {
        await access.createModel({ provider: "anthropic", model: "claude-x" }, BUILD);
        await access.createModel({ provider: "openai", model: "gpt-x" }, BUILD);
      }
      expect(reads).toHaveBeenCalledTimes(2);
      // Another model access, as another run has, reads again.
      await defaultModelAccess(env).createModel({ provider: "anthropic", model: "claude-x" }, BUILD);
      expect(reads).toHaveBeenCalledTimes(3);
    } finally {
      reads.mockRestore();
    }
  });

  test("an OpenAI model with a run's saved keys reads its key once, not per request", async () => {
    noProviderKeys();
    await saveOpenAIWithSettings();
    const reads = spyOn(AuthStore.prototype, "credentials");
    try {
      const { requests, send } = recorder();
      const savedKeys: SavedKeys = new Map();
      const config = { provider: "openai", model: "gpt-x" };
      const model = await chatModelFromConfig(config, { env, send, savedKeys, onWarning: () => {} });
      await collect(model.stream(HI)).catch(() => null);
      await collect(model.stream(HI)).catch(() => null);
      expect(requests.map(({ headers }) => headers.get("authorization"))).toEqual([
        "Bearer sk-saved-4b1f",
        "Bearer sk-saved-4b1f",
      ]);
      expect(reads).toHaveBeenCalledTimes(1);
    } finally {
      reads.mockRestore();
    }
  });

  test("a login replaced in the run keeps the key the run read; without them the old pin is refused", async () => {
    noProviderKeys();
    const selection = await authStore().save("anthropic", new ApiKeyCredentials("sk-old"), "m");
    const config = resolveModelConfig({ provider: "anthropic", model: "m" }, { env });
    const savedKeys: SavedKeys = new Map();
    const { requests, send } = recorder();
    const build = () => chatModelFromConfig(config, { env, send, savedKeys, onWarning: () => {} });
    await collect((await build()).stream(HI)).catch(() => null);
    await authStore().save("anthropic", new ApiKeyCredentials("sk-new"), "m");
    await collect((await build()).stream(HI)).catch(() => null);
    expect(requests.map(({ headers }) => headers.get("x-api-key"))).toEqual(["sk-old", "sk-old"]);
    const error = await chatModelFromConfig(config, { env, send, onWarning: () => {} }).catch((caught) => caught);
    expect((error as Error).message).toStartWith("The saved connection changed");
    expect(selection.credentialId).not.toBe(authStore().selection("anthropic")!.credentialId);
  });
});

test("saved OpenAI ids without headers read the credentials once, at build", async () => {
  // The key is read once at build, for the replay account.
  noProviderKeys();
  await authStore().save("openai", new ApiKeyCredentials("sk-saved"), "gpt-x", { organization: "org-saved" });
  const reads = spyOn(AuthStore.prototype, "credentials");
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
  await authStore().save("anthropic", new ApiKeyCredentials("sk-ant", { "X-Gateway": SAVED_HEADER }), "m");
  const { requests, send } = recorder();
  await ask({ provider: "anthropic", model: "m" }, send);
  expect(picked(requests[0]!.headers, ["x-api-key", "x-gateway"])).toEqual({
    "x-api-key": "sk-ant",
    "x-gateway": SAVED_HEADER,
  });
});

/** Save the OpenAI and Azure logins with settings, neither the default, and set the environment keys. */
async function savedSettingsBesideEnvironmentKeys(): Promise<void> {
  noProviderKeys();
  await saveOpenAIWithSettings({ makeDefault: false });
  await authStore().save("azure", new ApiKeyCredentials("az-saved", { "X-Gateway": SAVED_HEADER }), "dep", {
    endpoint: "https://r.openai.azure.com/",
    makeDefault: false,
  });
  vars.set("GOOGLE_API_KEY", "env-key");
  vars.set("AZURE_OPENAI_API_KEY", "az-env-key");
  vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
}

/** Check that none of `requests` sent a saved setting. */
function expectNoSettings(requests: { headers: Headers }[]): void {
  for (const { headers } of requests) {
    expect(picked(headers, SETTING_HEADERS)).toEqual({
      "openai-organization": null,
      "openai-project": null,
      "x-gateway": null,
    });
  }
}

test("environment keys never get saved settings", async () => {
  await savedSettingsBesideEnvironmentKeys();
  const { requests, send } = recorder();
  await ask({ provider: "google", model: "g" }, send);
  // An Azure base_url on another resource reads the environment key.
  await ask({ provider: "azure", model: "dep", base_url: "https://other.openai.azure.com/" }, send);
  expect(requests).toHaveLength(2);
  expectNoSettings(requests);
});

test("host keys never get saved settings", async () => {
  await savedSettingsBesideEnvironmentKeys();
  const { requests, send } = recorder();
  await ask({ provider: "openai", model: "gpt-x", api_key: "sk-host" }, send);
  await ask({ provider: "azure", model: "dep", api_key: "az-host", base_url: "https://r.openai.azure.com/" }, send);
  expect(requests).toHaveLength(2);
  expectNoSettings(requests);
});

test("resaving the login with another key fails the build; resaving it unchanged doesn't", async () => {
  noProviderKeys();
  await saveOpenAIWithSettings();
  const recorded = resolveModelConfig({ provider: "openai", model: "gpt-x" }, { env });
  await saveOpenAIWithSettings();
  await chatModelFromConfig(recorded, { env, onWarning: () => {} });
  await authStore().save("openai", new ApiKeyCredentials("sk-other"), "gpt-x", { organization: "org-saved" });
  const { requests, send } = recorder();
  const error = await rejected(chatModelFromConfig(recorded, { env, send, onWarning: () => {} }));
  expect(error).toBeInstanceOf(AuthError);
  expect(error.message).toContain("yian auth openai");
  expect(requests).toEqual([]);
});

describe("saved headers must match the recorded names", () => {
  test.each([[["X-Other"]], [["X-Gateway", "X-Trace"]], [null]])("%p", async (names) => {
    noProviderKeys();
    await authStore().save("anthropic", new ApiKeyCredentials("sk-ant", { "X-Gateway": SAVED_HEADER }), "m");
    const recorded = resolveModelConfig({ provider: "anthropic", model: "m" }, { env });
    const { header_names: _, ...connection } = recorded["_connection"] as Connection;
    const changed = { ...recorded, _connection: names === null ? connection : { ...connection, header_names: names } };
    const { requests, send } = recorder();
    const error = await rejected(chatModelFromConfig(changed, { env, send, onWarning: () => {} }));
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toContain("yian auth anthropic");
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
      ["env:VLLM_API_KEY", `The environment connection env:VLLM_API_KEY can't be used: VLLM_BASE_URL ${plain}`],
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
        "for localhost, 127.0.0.1, and ::1",
    );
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

  /** Return the logins of each kind `provider` can save. */
  function logins(provider: string): (Credentials | null)[] {
    const key = new ApiKeyCredentials("saved-key", { "X-Gateway": "saved-gw" });
    if (provider === "ollama") return [null];
    if (provider === "vllm") return [key, null];
    if (provider === "openai") {
      const expiresAt = Date.now() / 1000 + 3600;
      return [key, new OAuthCredentials({ accessToken: "a", refreshToken: "r", expiresAt, accountId: "acct" })];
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
        resolveModelConfig({ ...base, api_key: "host-key" }, { env: recording }),
        legacyConnectionConfig(base),
      ];
      for (const config of configs) {
        callCredentials(config, { env: recording });
        if (config["_connection"] !== undefined) {
          // Only the reads count; an environment connection outside OpenAI refuses.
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
    vars.set("VLLM_BASE_URL", "http://gpu-box:8000/v1");
    vars.set("OLLAMA_BASE_URL", "http://user:pw@gpu-box:11434");
    vars.set("OPENAI_API_VERSION", "2025-03-01-preview");
    for (const provider of SUPPORTED_LLM_PROVIDERS) await drive(provider);
    // Each login kind, over the key variables.
    const store = new AuthStore(null, { env: recording });
    for (const provider of SUPPORTED_LLM_PROVIDERS) {
      for (const credentials of logins(provider)) {
        await store.save(provider, credentials, "m", {
          endpoint: provider === "azure" ? AZURE : null,
          makeDefault: false,
        });
        await drive(provider);
      }
    }
    // The default store path, under the test's home.
    vars.set("HOME", home);
    vars.delete("YIAN_AUTH_FILE");
    new AuthStore(null, { env: recording });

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
