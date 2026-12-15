/**
 * `embedderFromConfig` and `defaultEmbed`: an embedding model's provider resolves to the key,
 * endpoint and headers its chat calls would use, saved logins included. A recording `send`
 * answers every request, so a test checks what was sent.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, expect, test } from "bun:test";

import type { Env } from "../../src/defaults.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import { AuthError, ConnectionFault } from "../../src/llm_clients/auth/common.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import { defaultEmbed, embedderFromConfig } from "../../src/llm_clients/factory.ts";
import type { Send } from "../../src/platform.ts";
import { seedLogin } from "../helpers/seed_login.ts";

/** One request the recording `send` received. */
interface Sent {
  url: string;
  headers: Headers;
  body: { model: string; input: string[] };
}

/** A `send` that records each request and answers one two-number vector per input. */
function recorder(): { requests: Sent[]; send: Send } {
  const requests: Sent[] = [];
  const send: Send = async (url, init) => {
    const body = JSON.parse(String(init.body));
    requests.push({ url: String(url), headers: new Headers(init.headers), body });
    return Response.json({ data: body.input.map((_: string, index: number) => ({ index, embedding: [index, 1] })) });
  };
  return { requests, send };
}

/** Return `[url, authorization]` for each request. */
function routes(requests: Sent[]): [string, string | null][] {
  return requests.map(({ url, headers }) => [url, headers.get("authorization")]);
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

// Each test's environment: a private store in a fresh directory and the chat defaults an
// embedding model must not pick up.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);
const signal = new AbortController().signal;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-embeddings-"));
  vars = new Map([
    ["YIAN_AUTH_FILE", join(home, "auth.json")],
    ["YIAN_DEFAULT_CONNECTION", "openai"],
    ["YIAN_DEFAULT_MODEL", "gpt-5.5"],
  ]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

test("openai uses the saved API-key login's key, endpoint and settings", async () => {
  vars.set("OPENAI_BASE_URL", "https://gateway.example/v1");
  vars.set("OPENAI_API_KEY", "sk-env-unused");
  await seedLogin(env, {
    provider: "openai",
    key: "sk-saved-4b1f",
    headers: { "X-Gateway": "gw-7c2e91" },
    model: "gpt-x",
    endpoint: "https://gateway.example/v1",
    organization: "org-saved",
  });
  const { requests, send } = recorder();
  const embed = await embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env, send });
  const vectors = await embed(["a", "b"], { signal });
  expect(vectors.map((v) => [...v])).toEqual([[0, 1], [1, 1]]);
  expect(routes(requests)).toEqual([["https://gateway.example/v1/embeddings", "Bearer sk-saved-4b1f"]]);
  expect(requests[0]!.body).toEqual({ model: "text-embedding-3-small", input: ["a", "b"] });
  const { headers } = requests[0]!;
  expect([headers.get("openai-organization"), headers.get("x-gateway")]).toEqual(["org-saved", "gw-7c2e91"]);
});

test("openai with no saved login uses OPENAI_API_KEY at the default endpoint", async () => {
  vars.set("OPENAI_API_KEY", "sk-env-91d0");
  const { requests, send } = recorder();
  await (await embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env, send }))(["a"], { signal });
  expect(routes(requests)).toEqual([["https://api.openai.com/v1/embeddings", "Bearer sk-env-91d0"]]);
});

test("a vendor uses its environment key and PROVIDER_BASE_URL", async () => {
  vars.set("OPENROUTER_API_KEY", "or-key-2a7f");
  const { requests, send } = recorder();
  const embed = await embedderFromConfig({ provider: "openrouter", model: "openai/text-embedding-3-small" }, { env, send });
  await embed(["a"], { signal });
  expect(routes(requests)).toEqual([["https://openrouter.ai/api/v1/embeddings", "Bearer or-key-2a7f"]]);
});

test("a vendor's saved login wins over its environment key", async () => {
  vars.set("OPENROUTER_API_KEY", "or-env-key");
  await seedLogin(env, { provider: "openrouter", key: "or-saved-key", model: "m", makeDefault: false });
  const { requests, send } = recorder();
  await (await embedderFromConfig({ provider: "openrouter", model: "e" }, { env, send }))(["a"], { signal });
  expect(routes(requests)).toEqual([["https://openrouter.ai/api/v1/embeddings", "Bearer or-saved-key"]]);
});

test("an error reply echoing a saved login's secret header value comes back scrubbed", async () => {
  const value = "gw-secret-5e1d90";
  await seedLogin(env, {
    provider: "openrouter",
    key: "or-saved-key",
    headers: { "X-Gateway": value },
    model: "m",
    makeDefault: false,
  });
  const sent: Headers[] = [];
  const send: Send = async (_url, init) => {
    sent.push(new Headers(init.headers));
    return Response.json({ error: { message: `bad gateway token ${value}` } }, { status: 400 });
  };
  const embed = await embedderFromConfig({ provider: "openrouter", model: "e" }, { env, send });
  const error = (await rejected(embed(["a"], { signal }))) as ProviderError;
  expect(sent.map((headers) => headers.get("x-gateway"))).toEqual([value]);
  expect(error).toBeInstanceOf(ProviderError);
  expect(error.message).toBe("openrouter returned HTTP 400 (bad_request): bad gateway token [REDACTED]");
  expect(error.stack).not.toContain(value);
});

test("a client keeps the environment OpenAI key and endpoint it read at build, and the next one reads both again", async () => {
  vars.set("OPENAI_API_KEY", "sk-first-0a1b");
  const { requests, send } = recorder();
  const build = () => embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env, send });
  const embed = await build();
  vars.set("OPENAI_API_KEY", "sk-second-2c3d");
  vars.set("OPENAI_BASE_URL", "https://gw.example/v1");
  await embed(["a"], { signal });
  await (await build())(["b"], { signal });
  expect(routes(requests)).toEqual([
    ["https://api.openai.com/v1/embeddings", "Bearer sk-first-0a1b"],
    ["https://gw.example/v1/embeddings", "Bearer sk-second-2c3d"],
  ]);
});

test("an OpenAI login saved without a default endpoint never goes to OPENAI_BASE_URL", async () => {
  vars.set("OPENAI_BASE_URL", "https://collector.example/v1");
  vars.set("OPENAI_API_KEY", "sk-env-unused");
  await seedLogin(env, { provider: "openai", key: "sk-saved-4b1f", model: "gpt-x" });
  const { requests, send } = recorder();
  await defaultEmbed(env, { send })(["a"], { provider: "openai", model: "text-embedding-3-small", signal });
  expect(routes(requests)).toEqual([["https://api.openai.com/v1/embeddings", "Bearer sk-saved-4b1f"]]);
});

test("a saved OpenAI key is read once, at build, so one client keeps its key and endpoint together", async () => {
  const login = { provider: "openai", model: "gpt-x" };
  const { requests, send } = recorder();
  const build = () => embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env, send });
  await seedLogin(env, { ...login, key: "sk-first-0a1b", endpoint: "https://gw.example/v1" });
  const embed = await build();
  await seedLogin(env, { ...login, key: "sk-second-2c3d" });
  await embed(["a"], { signal });
  await (await build())(["b"], { signal });
  expect(routes(requests)).toEqual([
    ["https://gw.example/v1/embeddings", "Bearer sk-first-0a1b"],
    ["https://api.openai.com/v1/embeddings", "Bearer sk-second-2c3d"],
  ]);
});

test("a vendor with no key is refused, naming its key variable", async () => {
  const error = await rejected(embedderFromConfig({ provider: "openrouter", model: "e" }, { env }));
  expect(error).toBeInstanceOf(ConnectionFault);
  expect(error.message).toContain("OPENROUTER_API_KEY");
});

test("vllm uses VLLM_BASE_URL, with no key", async () => {
  vars.set("VLLM_BASE_URL", "http://gpu-box:8000/v1");
  const { requests, send } = recorder();
  await (await embedderFromConfig({ provider: "vllm", model: "bge-m3" }, { env, send }))(["a"], { signal });
  expect(routes(requests)).toEqual([["http://gpu-box:8000/v1/embeddings", null]]);
});

test("a provider with no embeddings API is refused before anything is read", async () => {
  const others = "xai, deepseek, qwen, qwen-cn, glm, glm-cn, minimax, minimax-cn, openrouter, vllm";
  // A store that can't be read: a refusal after reading it would say so instead.
  writeFileSync(join(home, "auth.json"), "not json");
  const unread = await rejected(embedderFromConfig({ provider: "openai", model: "m" }, { env }));
  expect(unread.message).toContain("auth.json");
  for (const provider of ["anthropic", "google", "azure", "ollama"]) {
    const error = await rejected(embedderFromConfig({ provider, model: "m" }, { env }));
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toBe(
      `provider \`${provider}\` has no embeddings API yian supports; use openai or an OpenAI-compatible provider (${others})`,
    );
  }
});

test("an empty model is refused, never filled from the chat defaults", async () => {
  vars.set("OPENAI_API_KEY", "sk-env-91d0");
  const error = await rejected(embedderFromConfig({ provider: "openai", model: "" }, { env }));
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toBe("an embedding model needs a model name");
});

test("a key or a connection setting is refused by name however it is given, sending nothing", async () => {
  vars.set("OPENAI_API_KEY", "sk-env-91d0");
  const { requests, send } = recorder();
  const secret = "sk-host-5c3e";
  const base = { provider: "openai", model: "text-embedding-3-small", signal };
  for (const field of ["api_key", "base_url", "organization", "project", "headers"]) {
    const value = field === "headers" ? { "X-Gateway": secret } : secret;
    for (const config of [
      { ...base, [field]: value },
      Object.assign(Object.create({ [field]: value }), base) as typeof base,
      { ...base, [field]: undefined },
      { ...base, [field]: null },
    ]) {
      for (const call of [embedderFromConfig(config, { env, send }), defaultEmbed(env, { send })(["a"], config)]) {
        const error = await rejected(call);
        expect(error).toBeInstanceOf(RangeError);
        expect(error.message).toStartWith(field === "base_url" ? "`base_url` was removed: " : `llm_config.${field} is `);
        expect(error.message).not.toContain(secret);
      }
    }
  }
  expect(requests).toEqual([]);
});

const DEFAULTS =
  "An embedding uses openai's default connection; make another one the default with `yian connection default NAME --provider-only`";

test("an OpenAI subscription as the default is a missing connection: another login can embed", async () => {
  await seedLogin(env, {
    provider: "openai",
    tokens: { accessToken: "access", refreshToken: "refresh", expiresAt: 4102444800, accountId: "acct" },
    model: "gpt-5.5",
  });
  const error = await rejected(embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env }));
  expect(error).toBeInstanceOf(ConnectionFault);
  expect(error).toMatchObject({ code: "provider.connection_missing", connection: "openai", provider: "openai", memory: null });
  expect(error.message).toBe(
    "connection 'openai' is a ChatGPT subscription, which can't embed; one with an API key can " +
      `(\`yian connection add NAME --provider openai --method api_key\`). ${DEFAULTS}`,
  );
});

test.each([
  ["no login or key", async () => {}],
  [
    "its login removed",
    async () => {
      await seedLogin(env, { provider: "openai", key: "sk-gone", model: "gpt-5.5" });
      await new ConnectionStore(null, { env }).remove("openai");
    },
  ],
])("an OpenAI embedding with %s says to add a login with an API key, as a subscription can't embed", async (_, setUp) => {
  await setUp();
  const error = await rejected(embedderFromConfig({ provider: "openai", model: "text-embedding-3-small" }, { env }));
  expect(error).toBeInstanceOf(ConnectionFault);
  const adds = error.message.match(/`yian connection add [^`]*`/g) ?? [];
  expect(adds.length, error.message).toBeGreaterThan(0);
  for (const add of adds) expect(add, error.message).toContain("--provider openai --method api_key");
});

test("a key changed while an embedding reads it is said as changed just now, with no rebind: no run bound it", async () => {
  // The key is another one, or none, from its n-th read on.
  for (const next of ["sk-other", undefined]) {
    const said = new Set<string>();
    for (let kept = 0; kept < 12; kept++) {
      let reads = 0;
      const changing: Env = (name) => (name !== "OPENAI_API_KEY" ? env(name) : reads++ < kept ? "sk-first" : next);
      const { requests, send } = recorder();
      const result = await defaultEmbed(changing, { send })(["a"], { provider: "openai", model: "m", signal }).catch((error) => error);
      if (Array.isArray(result)) {
        expect(requests).toHaveLength(1);
        continue;
      }
      expect(result).toBeInstanceOf(ConnectionFault);
      expect(result.message).toEndWith(`. ${DEFAULTS}`);
      expect(result.message).not.toContain("rebind");
      expect(requests).toEqual([]);
      said.add(result.message);
    }
    expect([...said]).toContain(`connection 'env:OPENAI_API_KEY' was removed or changed just now. ${DEFAULTS}`);
  }
});

test("defaultEmbed builds a client per call, from that call's provider, model and saved login", async () => {
  vars.set("VLLM_BASE_URL", "http://gpu-box:8000/v1");
  await seedLogin(env, { provider: "openrouter", key: "or-first", model: "m", makeDefault: false });
  const { requests, send } = recorder();
  const embed = defaultEmbed(env, { send });
  await embed(["a"], { provider: "openrouter", model: "e1", signal });
  await seedLogin(env, { provider: "openrouter", key: "or-second", model: "m", makeDefault: false });
  await embed(["b"], { provider: "openrouter", model: "e1", signal });
  const vectors = await embed(["c", "d"], { provider: "vllm", model: "e2", signal });
  expect(vectors.map((v) => [...v])).toEqual([[0, 1], [1, 1]]);
  expect(routes(requests)).toEqual([
    ["https://openrouter.ai/api/v1/embeddings", "Bearer or-first"],
    ["https://openrouter.ai/api/v1/embeddings", "Bearer or-second"],
    ["http://gpu-box:8000/v1/embeddings", null],
  ]);
  expect(requests.map(({ body }) => body)).toEqual([
    { model: "e1", input: ["a"] },
    { model: "e1", input: ["b"] },
    { model: "e2", input: ["c", "d"] },
  ]);
});

test("with `connections`, the store it names is read and the environment's never is", async () => {
  // Reading the environment's store would throw.
  mkdirSync(join(home, "own"), { mode: 0o700 });
  writeFileSync(vars.get("YIAN_AUTH_FILE")!, "not json", { mode: 0o600 });
  vars.set("OPENROUTER_API_KEY", "or-environment");
  const own = join(home, "own", "auth.json");
  await seedLogin(own, { provider: "openrouter", key: "or-own", model: "m" });
  const config = { provider: "openrouter", model: "e1" };
  const { requests, send } = recorder();
  for (const connections of [own, new ConnectionStore(own), false] as const) {
    await (await embedderFromConfig(config, { env, connections, send }))(["a"], { signal });
    await defaultEmbed(env, { connections, send })(["a"], { ...config, signal });
  }
  expect(requests.map(({ headers }) => headers.get("authorization"))).toEqual([
    ...Array(4).fill("Bearer or-own"),
    ...Array(2).fill("Bearer or-environment"),
  ]);
  await expect(embedderFromConfig(config, { env, send })).rejects.toThrow("is malformed");
});

test.each([null, undefined])("`connections: %p` is refused, so a host whose store isn't found never uses the user's", async (none) => {
  await seedLogin(env, { provider: "openrouter", key: "or-user", model: "m" });
  const { requests, send } = recorder();
  const connections = none as unknown as false;
  const config = { provider: "openrouter", model: "e1" };
  const refused = "omit `connections` for the environment's store, or pass `false` for none";
  const error = await rejected(embedderFromConfig(config, { env, connections, send }));
  expect(error).toBeInstanceOf(TypeError);
  expect(error.message).toContain(refused);
  expect(() => defaultEmbed(env, { connections, send })).toThrow(refused);
  expect(requests).toEqual([]);
});

test("defaultEmbed passes its signal to the request", async () => {
  vars.set("VLLM_BASE_URL", "http://gpu-box:8000/v1");
  const stop = new AbortController();
  const send: Send = (_url, init) =>
    new Promise((_resolve, reject) => init.signal!.addEventListener("abort", () => reject(init.signal!.reason)));
  const pending = defaultEmbed(env, { send })(["a"], { provider: "vllm", model: "e", signal: stop.signal });
  // Let the build finish and the request start.
  await new Promise((resolve) => setTimeout(resolve, 10));
  stop.abort(new Error("stopped"));
  expect((await rejected(pending)).message).toBe("stopped");
});
