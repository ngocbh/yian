/**
 * The credentials a call sends are scrubbed: each scrub test runs on text through `redactKeys`
 * and on errors through `scrubCallCredentials`. The scrub set follows what yian's own clients
 * send: Azure doesn't fall back to `OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN` is never listed, and
 * a subscription lists its account id.
 */

import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";

import type { Env } from "../../src/defaults.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import { LLMConfig } from "../../src/llm_clients/config.ts";
import {
  type AgentConfig,
  callCredentials,
  type Connection,
  resolveModelConfig,
  scrubCallCredentials,
} from "../../src/llm_clients/connection.ts";
import { redactKeys } from "../../src/llm_clients/redact.ts";
import { seedLogin } from "../helpers/seed_login.ts";

const AZURE_URL = "https://r.openai.azure.com/";

// Each test's environment: a store path in a fresh directory and no key, token or default.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-call-credentials-"));
  vars = new Map([["YIAN_AUTH_FILE", join(home, "auth", "auth.json")]]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

/** Return `callCredentials` of `config` in the test's environment. */
function listed(config: unknown): readonly string[] {
  return callCredentials(config, { env });
}

/** Return `{provider, model, ...fields}` resolved, with its connection. */
function resolved(provider: string, model: string, fields: AgentConfig = {}): AgentConfig {
  const config = resolveModelConfig({ provider, model, ...fields }, { env });
  expect(Object.hasOwn(config, "_connection")).toBe(true);
  return config;
}

/** Return the connection of a resolved config. */
function connectionOf(config: AgentConfig): Connection {
  return config["_connection"] as Connection;
}

/** Return the record of a saved Anthropic connection with `id`, whose secret it doesn't hold. */
function savedConnection(id: string): Connection {
  const endpoint = "https://api.anthropic.com";
  const sent = { organization: null, project: null, header_names: [] };
  return { name: "anthropic", id, provider: "anthropic", method: "api_key", endpoint, ...sent };
}

test("a config that sets a credential field is refused by name, never listed without it", () => {
  // No call takes the key, so a caller that scrubbed with this list would let it show.
  const key = "sk-host-sentinel-zqxw";
  for (const [field, value] of Object.entries({ api_key: key, headers: { "X-Gateway": key }, organization: key, project: key })) {
    let message = "";
    try {
      listed({ provider: "vllm", model: "m", [field]: value });
    } catch (error) {
      expect(error).toBeInstanceOf(RangeError);
      message = (error as Error).message;
    }
    expect(message).toContain(`llm_config.${field} is not accepted`);
    expect(message).not.toContain(key);
  }
});

test("an LLMConfig lists what its record does", () => {
  vars.set("VLLM_API_KEY", "sk-env-vllm");
  expect(listed({ provider: "vllm", model: "m" })).toEqual(["sk-env-vllm"]);
  expect(listed(new LLMConfig({ provider: "vllm", model: "m" }))).toEqual(["sk-env-vllm"]);
});

test("provider key variable", () => {
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  const config = resolved("anthropic", "claude-x");
  expect(connectionOf(config).name).toBe("env:ANTHROPIC_API_KEY");
  expect(listed(config)).toEqual(["sk-env-anthropic"]);
});

test("openai key variable", () => {
  vars.set("OPENAI_API_KEY", "sk-env-openai");
  const config = resolved("openai", "gpt-x");
  expect(connectionOf(config).name).toBe("env:OPENAI_API_KEY");
  expect(listed(config)).toEqual(["sk-env-openai"]);
});

test("saved api key login wins the variable", async () => {
  await seedLogin(env, { provider: "anthropic", key: "sk-saved-anthropic", model: "claude-x" });
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  const config = resolved("anthropic", "claude-x");
  expect(connectionOf(config).name).toBe("anthropic");
  expect(listed(config)).toEqual(["sk-saved-anthropic"]);
});

describe("saved subscription tokens", () => {
  test.each([
    ["fresh", 3600],
    ["expired", -3600],
  ])("%s", async (_id, expiresIn) => {
    await seedLogin(env, {
      provider: "openai",
      tokens: {
        accessToken: "access-secret",
        refreshToken: "refresh-secret",
        expiresAt: Date.now() / 1000 + expiresIn,
        accountId: "acct",
      },
      model: "gpt-x",
    });
    const config = resolved("openai", "gpt-x");
    expect(connectionOf(config).method).toBe("subscription");
    expect(new Set(listed(config))).toEqual(new Set(["access-secret", "refresh-secret", "acct"]));
  });
});

test("sdk fallback variables", () => {
  vars.set("GEMINI_API_KEY", "sk-env-gemini");
  expect(listed(resolved("google", "gemini-x"))).toEqual(["sk-env-gemini"]);
  // An empty value counts as unset.
  vars.set("GOOGLE_API_KEY", "");
  expect(listed(resolved("google", "gemini-x"))).toEqual(["sk-env-gemini"]);
  vars.set("GOOGLE_API_KEY", "sk-env-google");
  expect(listed(resolved("google", "gemini-x"))).toEqual(["sk-env-google"]);

  // Azure reads only its own key variable.
  vars.set("OPENAI_API_KEY", "sk-env-openai");
  vars.set("AZURE_OPENAI_ENDPOINT", AZURE_URL);
  expect(listed({ provider: "azure", model: "dep" })).toEqual([]);
});

test("each environment connection's own secret only", () => {
  vars.set("AZURE_OPENAI_ENDPOINT", AZURE_URL);
  vars.set("AZURE_OPENAI_API_KEY", "sk-env-azure");
  vars.set("AZURE_OPENAI_AD_TOKEN", "ad-token-secret");
  expect(listed(resolved("azure", "dep"))).toEqual(["sk-env-azure"]);
  expect(listed(resolved("azure", "dep", { connection: "env:AZURE_OPENAI_AD_TOKEN" }))).toEqual(["ad-token-secret"]);
  // Which one a config that can't be bound would have sent isn't known.
  vars.delete("AZURE_OPENAI_ENDPOINT");
  expect(listed({ provider: "azure", model: "dep" })).toEqual(["sk-env-azure", "ad-token-secret"]);

  // yian's Anthropic client never sends ANTHROPIC_AUTH_TOKEN.
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  vars.set("ANTHROPIC_AUTH_TOKEN", "auth-token-secret");
  expect(listed(resolved("anthropic", "claude-x"))).toEqual(["sk-env-anthropic"]);
});

test("environment header values are not listed", () => {
  // The clients drop SDK header variables, so their values are never sent.
  vars.set("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer custom-secret");
  vars.set("ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer custom-secret");
  const keys: Record<string, string> = { openai: "sk-env-openai", anthropic: "sk-env-anthropic" };
  vars.set("OPENAI_API_KEY", keys["openai"]!);
  vars.set("ANTHROPIC_API_KEY", keys["anthropic"]!);
  for (const provider of ["openai", "anthropic"]) {
    expect(listed({ provider, model: "m" })).toEqual([keys[provider]!]);
  }
});

test("unresolved config is resolved first", async () => {
  await seedLogin(env, { provider: "anthropic", key: "sk-saved-anthropic", model: "claude-x" });
  expect(listed({ provider: "anthropic", model: "c" })).toEqual(["sk-saved-anthropic"]);
});

test("a malformed store gives no store secrets, so all the provider's others are listed", () => {
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  mkdirSync(join(home, "broken"), { mode: 0o700 });
  const path = join(home, "broken", "auth.json");
  writeFileSync(path, "{not json");
  chmodSync(path, 0o600);
  const config = { provider: "anthropic", model: "c", _connection: savedConnection(`c_${"0".repeat(32)}`) };
  vars.set("YIAN_AUTH_FILE", path);
  for (const each of [config, { provider: "anthropic", model: "c" }]) expect(listed(each)).toEqual(["sk-env-anthropic"]);
});

test("a saved connection's secrets come from the store given", async () => {
  const login = { provider: "anthropic", model: "c" };
  const id = await seedLogin(env, { ...login, key: "sk-saved-anthropic" });
  const bound = (to: string) => ({ ...login, _connection: savedConnection(to) });
  expect(listed(bound(id))).toEqual(["sk-saved-anthropic"]);
  // One removed since sent a secret no one can read now.
  expect(listed(bound(`c_${"0".repeat(32)}`))).toEqual([]);
  // A record no run writes is bound to nothing: all its provider's are listed.
  expect(listed({ ...login, _connection: { ...savedConnection(id), id: 5 } })).toEqual(["sk-saved-anthropic"]);

  mkdirSync(join(home, "own"), { mode: 0o700 });
  const own = join(home, "own", "auth.json");
  const other = await seedLogin(own, { ...login, key: "sk-own-anthropic" });
  for (const connections of [own, new ConnectionStore(own)]) {
    expect(callCredentials(bound(id), { env, connections })).toEqual([]);
    expect(callCredentials(bound(other), { env, connections })).toEqual(["sk-own-anthropic"]);
    expect(callCredentials(login, { env, connections })).toEqual(["sk-own-anthropic"]);
    expect(scrubCallCredentials("sk-own-anthropic", login, { env, connections })).toBe("[REDACTED]");
  }
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  expect(callCredentials(bound(id), { env, connections: false })).toEqual([]);
  expect(callCredentials(login, { env, connections: false })).toEqual(["sk-env-anthropic"]);
});

test.each([null, undefined])("`connections: %p` is refused, and a scrub then reads no store but hides what was sent", async (none) => {
  await seedLogin(env, { provider: "openai", key: "sk-saved-openai", model: "m" });
  vars.set("OPENAI_API_KEY", "sk-env-openai");
  const connections = none as unknown as false;
  const config = { provider: "openai", model: "m" };
  expect(() => callCredentials(config, { env, connections })).toThrow(TypeError);
  const secrets = spyOn(ConnectionStore.prototype, "secrets");
  const read = spyOn(ConnectionStore.prototype, "read");
  try {
    const text = "sent sk-env-openai and sk-sent-openai";
    expect(scrubCallCredentials(text, config, { env, connections, sent: ["sk-sent-openai"] })).toBe(
      "sent [REDACTED] and [REDACTED]",
    );
    // The user's saved key isn't this host's to look up.
    expect([read.mock.calls, secrets.mock.calls]).toEqual([[], []]);
  } finally {
    read.mockRestore();
    secrets.mockRestore();
  }
});

test("a provider in another case, which no call takes, lists its key variable and its saved login", async () => {
  vars.set("VLLM_API_KEY", "sk-env-vllm");
  await seedLogin(env, { provider: "vllm", key: "sk-saved-vllm", model: "m" });
  expect(listed({ provider: "vllm", model: "m" })).toEqual(["sk-saved-vllm"]);
  expect(listed({ provider: "VLLM", model: "m" })).toEqual(["sk-env-vllm", "sk-saved-vllm"]);
});

test("an invalid provider lists nothing", () => {
  expect(listed({ provider: "nope" })).toEqual([]);
});

describe("an empty config uses the saved default", () => {
  test.each([[null], [{}]])("%#", async (config) => {
    expect(listed(config)).toEqual([]);
    await seedLogin(env, { provider: "anthropic", key: "sk-saved-anthropic", model: "claude-x" });
    expect(listed(config)).toEqual(["sk-saved-anthropic"]);
  });
});

describe("garbage configs never throw", () => {
  test.each([["not a config"], [5n], [{ _connection: "junk" }], [{ provider: 3n }]])("%#", (config) => {
    expect(listed(config)).toEqual([]);
  });
});

test("a masked saved key is removed through redactKeys", async () => {
  const key = "sk-saved-sentinel-zqxw";
  await seedLogin(env, { provider: "anthropic", key, model: "claude-x" });
  const config = resolved("anthropic", "claude-x");
  const message = redactKeys(`invalid x-api-key: ${key.slice(0, 8)}****${key.slice(-4)}`, listed(config));
  expect(message).toBe("invalid x-api-key: [REDACTED]");
  expect(message).not.toContain(key.slice(0, 8));
  expect(message).not.toContain(key.slice(-4));
});

test("a masked saved key is removed from a ProviderError cause", async () => {
  const key = "sk-saved-sentinel-zqxw";
  await seedLogin(env, { provider: "anthropic", key, model: "claude-x" });
  const config = resolved("anthropic", "claude-x");
  const cause = new ProviderError("auth", `invalid x-api-key: ${key.slice(0, 8)}****${key.slice(-4)}`);
  const error = new Error("model call failed", { cause });
  // Bun builds a stack on its first read; reading it now, as a logger may have, makes the scrub rewrite it.
  expect(cause.stack).toContain(key.slice(0, 8));
  expect(scrubCallCredentials(error, config, { env })).toBe(error);
  expect(cause.message).toBe("invalid x-api-key: [REDACTED]");
  for (const text of [cause.message, cause.stack!]) {
    expect(text).not.toContain(key.slice(0, 8));
    expect(text).not.toContain(key.slice(-4));
  }
});

test("a keyless provider sends nothing", () => {
  vars.set("OLLAMA_API_KEY", "env-ollama-key");
  expect(listed({ provider: "ollama", model: "m" })).toEqual([]);
});

describe("ollama base url credentials", () => {
  test("userinfo lists the password and the basic token", () => {
    vars.set("OLLAMA_BASE_URL", "http://u:test-pass-1@gpu-box:11434");
    expect(listed({ provider: "ollama", model: "m" })).toEqual(["test-pass-1", "dTp0ZXN0LXBhc3MtMQ=="]);
  });

  test("an empty user sends no auth, so nothing is listed", () => {
    vars.set("OLLAMA_BASE_URL", "http://:pw@h");
    expect(listed({ provider: "ollama", model: "m" })).toEqual([]);
  });

  test("a malformed value lists nothing and doesn't throw", () => {
    vars.set("OLLAMA_BASE_URL", "http://u:test-pass-1@h:0");
    expect(listed({ provider: "ollama", model: "m" })).toEqual([]);
  });

  test("unset or empty lists nothing", () => {
    expect(listed({ provider: "ollama", model: "m" })).toEqual([]);
    vars.set("OLLAMA_BASE_URL", "");
    expect(listed({ provider: "ollama", model: "m" })).toEqual([]);
  });
});

test("a missing openai connection sends nothing", () => {
  expect(listed({ provider: "openai", model: "gpt-x" })).toEqual([]);
});

test("saved login header values are listed", async () => {
  await seedLogin(env, {
    provider: "anthropic",
    key: "sk-saved-anthropic",
    headers: { "X-Gateway": "gw-saved", "X-Env": "prod" },
    model: "claude-x",
  });
  vars.set("ANTHROPIC_API_KEY", "sk-env-anthropic");
  const config = resolved("anthropic", "claude-x");
  expect(connectionOf(config).name).toBe("anthropic");
  expect(new Set(listed(config))).toEqual(new Set(["sk-saved-anthropic", "gw-saved", "prod"]));
});

/** Save a deepseek login whose `X-Env` header is the short value `prod`, and return its config. */
async function shortHeaderLogin(): Promise<AgentConfig> {
  const key = "sk-saved-sentinel-zqxw";
  await seedLogin(env, { provider: "deepseek", key, headers: { "X-Env": "prod" }, model: "m" });
  return { provider: "deepseek", model: "m" };
}

test("a short header value is removed through redactKeys", async () => {
  const config = await shortHeaderLogin();
  expect(redactKeys("gateway rejected X-Env=prod for tenant prod-eu", listed(config))).toBe(
    "gateway rejected X-Env=[REDACTED] for tenant [REDACTED]-eu",
  );
});

test("a short header value is removed from a ProviderError", async () => {
  const config = await shortHeaderLogin();
  const error = new ProviderError("auth", "gateway rejected X-Env=prod for tenant prod-eu");
  scrubCallCredentials(error, config, { env });
  expect(error.message).toBe("gateway rejected X-Env=[REDACTED] for tenant [REDACTED]-eu");
});

test("a sent credential is removed with the listed ones", () => {
  vars.set("DEEPSEEK_API_KEY", "sk-env-sentinel-zqxw");
  const config = { provider: "deepseek", model: "m" };
  const error = new Error("rejected sk-env-sentinel-zqxw and route-token-sentinel");
  scrubCallCredentials(error, config, { env, sent: ["route-token-sentinel"] });
  expect(error.message).toBe("rejected [REDACTED] and [REDACTED]");
});

test("a saved subscription's account id is removed", async () => {
  await seedLogin(env, {
    provider: "openai",
    tokens: {
      accessToken: "access-secret",
      refreshToken: "refresh-secret",
      expiresAt: Date.now() / 1000 + 3600,
      accountId: "acct-sentinel-zqxw",
    },
    model: "gpt-x",
  });
  const error = new ProviderError("auth", "account acct-sentinel-zqxw has no access-secret");
  scrubCallCredentials(error, resolved("openai", "gpt-x"), { env });
  expect(error.message).toBe("account [REDACTED] has no [REDACTED]");
});

describe("scrubbing with a config no call takes keeps the error and removes what it can", () => {
  const host = "host-value-sentinel-zqxw";
  const refused: [string, unknown][] = [
    ...["api_key", "base_url", "organization", "project"].map((field): [string, unknown] => [
      field,
      { provider: "vllm", model: "m", [field]: host },
    ]),
    ["headers", { provider: "vllm", model: "m", headers: { "X-Gateway": host, "X-Env": "prod" } }],
    ["an inherited field", Object.assign(Object.create({ api_key: host }), { provider: "vllm", model: "m" })],
    ["a field set to null", { provider: "vllm", model: "m", api_key: null, project: host }],
    ["a provider in another case", { provider: "VLLM", model: "m", api_key: host }],
    ["a key beside a connection", { provider: "vllm", model: "m", connection: "work", api_key: host }],
    ["an Azure provider in another case", { provider: "Azure", model: "m", api_key: host }],
  ];
  test.each(refused)("%s", async (_, config) => {
    const provider = (config as { provider: string }).provider.toLowerCase();
    vars.set("VLLM_API_KEY", "sk-env-vllm-zqxw");
    vars.set("AZURE_OPENAI_API_KEY", "sk-env-azure-zqxw");
    await seedLogin(env, {
      provider,
      key: "sk-saved-zqxw",
      headers: { "X-Saved": "saved-header-zqxw" },
      model: "m",
      ...(provider === "azure" && { endpoint: AZURE_URL }),
    });
    const said = `${host} sk-env-${provider}-zqxw sk-saved-zqxw saved-header-zqxw route-token-sentinel`;
    const error = new Error(`rejected ${said}`, { cause: new ProviderError("auth", said) });
    expect(scrubCallCredentials(error, config, { env, sent: ["route-token-sentinel"] })).toBe(error);
    const hidden = Array(5).fill("[REDACTED]").join(" ");
    expect([error.message, (error.cause as Error).message]).toEqual([`rejected ${hidden}`, hidden]);
    expect(error.stack).not.toContain("zqxw");
  });

  test("no provider: the value goes, and the default provider's login", async () => {
    await seedLogin(env, { provider: "anthropic", key: "sk-saved-zqxw", model: "claude-x" });
    const error = new Error(`rejected ${host} and sk-saved-zqxw`);
    expect(scrubCallCredentials(error, { api_key: host }, { env })).toBe(error);
    expect(error.message).toBe("rejected [REDACTED] and [REDACTED]");
  });

  test("a login that can't be read keeps the key variables hidden, both of Google's", async () => {
    await seedLogin(env, { provider: "google", key: "sk-saved-zqxw", model: "m" });
    const bound = resolved("google", "m");
    writeFileSync(join(home, "auth", "auth.json"), "not json");
    vars.set("GOOGLE_API_KEY", "sk-env-google-zqxw");
    vars.set("GEMINI_API_KEY", "sk-env-gemini-zqxw");
    const error = new Error("rejected sk-env-google-zqxw and sk-env-gemini-zqxw");
    expect(scrubCallCredentials(error, { ...bound, api_key: host }, { env })).toBe(error);
    expect(error.message).toBe("rejected [REDACTED] and [REDACTED]");
  });

  test("an unknown provider: the value goes", () => {
    const error = new Error(`rejected ${host}`);
    expect(scrubCallCredentials(error, { provider: "nope", model: "m", api_key: host }, { env })).toBe(error);
    expect(error.message).toBe("rejected [REDACTED]");
  });

  test("a field that throws when read keeps the others' values hidden", () => {
    const config = Object.defineProperty({ provider: "vllm", project: host }, "api_key", {
      enumerable: true,
      get() {
        throw new Error("unreadable");
      },
    });
    const error = new Error(`rejected ${host}`);
    expect(scrubCallCredentials(error, config, { env })).toBe(error);
    expect(error.message).toBe("rejected [REDACTED]");
  });

  test("an Azure endpoint stays readable", () => {
    vars.set("AZURE_OPENAI_API_KEY", "sk-env-azure-zqxw");
    vars.set("AZURE_OPENAI_ENDPOINT", AZURE_URL);
    const error = new Error(`no answer from ${AZURE_URL}`);
    expect(scrubCallCredentials(error, { provider: "azure", model: "m", api_key: host }, { env }).message).toBe(`no answer from ${AZURE_URL}`);
  });
});

describe("scrubbing with a garbage config never throws", () => {
  test.each([["not a config"], [5n], [{ _connection: "junk" }], [{ provider: 3n }]])("%#", (config) => {
    const error = new Error("rejected route-token-sentinel");
    expect(scrubCallCredentials(error, config, { env, sent: ["route-token-sentinel"] })).toBe(error);
    expect(error.message).toBe("rejected [REDACTED]");
    const broken: Iterable<string> = {
      [Symbol.iterator]() {
        throw new Error("no credentials");
      },
    };
    expect(scrubCallCredentials(error, config, { env, sent: broken })).toBe(error);
    // A throwing sent still leaves the config's own credentials scrubbed.
    vars.set("VLLM_API_KEY", "sk-env-sentinel-zqxw");
    const keyed = { provider: "vllm", model: "m" };
    const fresh = new Error("rejected sk-env-sentinel-zqxw");
    expect(scrubCallCredentials(fresh, keyed, { env, sent: broken })).toBe(fresh);
    expect(fresh.message).toBe("rejected [REDACTED]");
  });
});
