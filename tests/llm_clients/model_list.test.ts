/**
 * Model listing per provider host, through an injected `request` (no network), plus two loopback
 * tests through the default `request`, and the `status` a failed listing carries; and a saved
 * connection's models, its expiring subscription token refreshed and kept whatever stops the listing.
 */

import http from "node:http";
import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inspect } from "node:util";

import { afterEach, beforeEach, describe, expect, test } from "bun:test";

import { current, withEnv } from "../../src/defaults.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import { ApiKeyCredentials, AuthError, HttpResponse, OAuthCredentials } from "../../src/llm_clients/auth/common.ts";
import type { request } from "../../src/llm_clients/auth/http.ts";
import { type AuthRequest, OpenAIAuth } from "../../src/llm_clients/auth/openai.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import { OPENAI_COMPATIBLE, PROVIDER_BASE_URL } from "../../src/llm_clients/endpoints.ts";
import {
  listConnectionModels,
  type ListConnectionModelsOptions,
  listModels,
  ModelListError,
} from "../../src/llm_clients/model_list.ts";
import { lockFile, virtualScheduler } from "../../src/platform.ts";

const KEY = "sk-test-SENTINEL-0123456789";
const BODY_MARKER = "Incorrect API key provided";
const AUTH_HEADERS = ["authorization", "x-api-key", "x-goog-api-key"];
const GATEWAY = "gw-SENTINEL-token-9876";
const ORG = "org-SENTINEL-1234";
const PROJECT = "proj_SENTINEL-5678";

/** One call the fake `request` saw. */
interface Call {
  url: string;
  base: string;
  params: Record<string, string>;
  /** Header names lowercased to their values. */
  headers: Record<string, string>;
  /** Header names as sent. */
  names: string[];
  timeoutMs: number;
  bodyLimit: number | undefined;
}

type Fake = typeof request & { calls: Call[] };

/** Return a fake `request` that records each call and answers it with `handler`. */
function server(handler: (call: Call) => HttpResponse | Promise<HttpResponse>): Fake {
  const calls: Call[] = [];
  const fake = async (method: string, url: string, options: Parameters<typeof request>[2]) => {
    expect(method).toBe("GET");
    const call: Call = {
      url,
      base: url.split("?")[0]!,
      params: Object.fromEntries(new URL(url).searchParams),
      headers: Object.fromEntries(Object.entries(options.headers).map(([name, value]) => [name.toLowerCase(), value])),
      names: Object.keys(options.headers),
      timeoutMs: options.timeoutMs,
      bodyLimit: options.bodyLimit,
    };
    calls.push(call);
    return handler(call);
  };
  return Object.assign(fake, { calls });
}

function ok(data: unknown): Fake {
  return server(() => new HttpResponse(200, data));
}

/** A `request` that fails the test if called (its throw would surface as the wrong reason). */
async function neverCalled(): Promise<HttpResponse> {
  throw new Error("no request expected");
}

/** Return a `request` that throws `raised`. */
function raising(raised: unknown): typeof request {
  return async () => {
    throw raised;
  };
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

/** Every text an error shows. */
function texts(error: Error): string[] {
  return [String(error), inspect(error), error.stack ?? ""];
}

function assertClean(error: Error, message: string): void {
  expect(error).toBeInstanceOf(ModelListError);
  expect(error.name).toBe("ModelListError");
  expect(error.message).toBe(message);
  expect((error as ModelListError).timedOut).toBe(message === "timed out");
  expect("cause" in error).toBe(false);
  for (const text of texts(error)) {
    expect(text).not.toContain(KEY);
    expect(text).not.toContain(BODY_MARKER);
  }
}

function assertNoSettings(error: Error): void {
  for (const text of texts(error)) {
    for (const value of [GATEWAY, ORG, PROJECT]) expect(text).not.toContain(value);
  }
}

test("anthropic pages with after_id and key headers", async () => {
  const fake = server((call) =>
    "after_id" in call.params
      ? new HttpResponse(200, {
          data: [{ id: "claude-c" }, { id: "claude-a" }],
          has_more: false,
          last_id: "claude-c",
        })
      : new HttpResponse(200, {
          data: [{ id: "claude-b" }, { id: "claude-a" }],
          has_more: true,
          last_id: "claude-a",
        }),
  );
  expect(await listModels("anthropic", { apiKey: KEY, request: fake })).toEqual(["claude-a", "claude-b", "claude-c"]);
  expect(fake.calls.map((call) => call.base)).toEqual(Array(2).fill("https://api.anthropic.com/v1/models"));
  expect(fake.calls[0]!.params).toEqual({ limit: "1000" });
  expect(fake.calls[1]!.params).toEqual({ limit: "1000", after_id: "claude-a" });
  for (const call of fake.calls) {
    expect(call.headers["x-api-key"]).toBe(KEY);
    expect(call.headers["anthropic-version"]).toBe("2023-06-01");
    expect(call.headers).not.toHaveProperty("authorization");
    expect(call.timeoutMs).toBeGreaterThan(0);
    expect(call.timeoutMs).toBeLessThanOrEqual(8000);
    expect(call.bodyLimit).toBe(current().maxModelListBytes);
  }
});

test("anthropic custom base url", async () => {
  const fake = ok({ data: [{ id: "m" }], has_more: false });
  expect(await listModels("anthropic", { apiKey: KEY, baseUrl: "https://gateway.example.com/", request: fake })).toEqual(
    ["m"],
  );
  expect(fake.calls[0]!.base).toBe("https://gateway.example.com/v1/models");
});

test("google uses key header, filters generateContent and strips the prefix", async () => {
  const fake = server((call) =>
    "pageToken" in call.params
      ? new HttpResponse(200, {
          models: [
            { name: "models/gemini-2.5-flash", supportedGenerationMethods: ["generateContent"] },
            { name: "models/aqa" },
          ],
        })
      : new HttpResponse(200, {
          models: [
            { name: "models/gemini-2.5-pro", supportedGenerationMethods: ["generateContent", "countTokens"] },
            { name: "models/text-embedding-004", supportedGenerationMethods: ["embedContent"] },
          ],
          nextPageToken: "tok2",
        }),
  );
  expect(await listModels("google", { apiKey: KEY, request: fake })).toEqual(["gemini-2.5-flash", "gemini-2.5-pro"]);
  expect(fake.calls).toHaveLength(2);
  expect(fake.calls[1]!.params["pageToken"]).toBe("tok2");
  for (const call of fake.calls) {
    expect(call.base).toBe("https://generativelanguage.googleapis.com/v1beta/models");
    expect(call.headers["x-goog-api-key"]).toBe(KEY);
    expect(call.params).not.toHaveProperty("key");
    expect(call.url).not.toContain("key=");
    expect(call.url).not.toContain(KEY);
  }
});

const DEFAULT_LISTING_URL: Record<string, string> = {
  openai: "https://api.openai.com/v1/models",
  xai: "https://api.x.ai/v1/models",
  deepseek: "https://api.deepseek.com/models",
  qwen: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models",
  "qwen-cn": "https://dashscope.aliyuncs.com/compatible-mode/v1/models",
  glm: "https://api.z.ai/api/paas/v4/models",
  "glm-cn": "https://open.bigmodel.cn/api/paas/v4/models",
  minimax: "https://api.minimax.io/v1/models",
  "minimax-cn": "https://api.minimaxi.com/v1/models",
  openrouter: "https://openrouter.ai/api/v1/models",
  vllm: "http://localhost:8000/v1/models",
};

test("every openai-compatible route has a listing url", () => {
  expect(Object.keys(DEFAULT_LISTING_URL).sort()).toEqual([...OPENAI_COMPATIBLE].sort());
});

describe("openai-compatible default host", () => {
  for (const provider of OPENAI_COMPATIBLE) {
    test(provider, async () => {
      const fake = ok({ object: "list", data: [{ id: "z" }, { id: "a" }, { id: "z" }] });
      expect(await listModels(provider, { apiKey: KEY, request: fake })).toEqual(["a", "z"]);
      expect(fake.calls.map((call) => call.url)).toEqual([DEFAULT_LISTING_URL[provider]!]);
      expect(fake.calls[0]!.headers["authorization"]).toBe(`Bearer ${KEY}`);
    });
  }
});

describe("openai custom base url", () => {
  for (const baseUrl of ["https://gateway.example.com/v1", "https://gateway.example.com/v1/"]) {
    test(baseUrl, async () => {
      const fake = ok({ data: [{ id: "m" }] });
      expect(await listModels("openai", { apiKey: KEY, baseUrl, request: fake })).toEqual(["m"]);
      expect(fake.calls.map((call) => call.url)).toEqual(["https://gateway.example.com/v1/models"]);
    });
  }
});

test("routed provider without an endpoint never falls back to openai", async () => {
  // The tables are frozen, so pin that every routed provider but openai has its own endpoint, and that names the tables
  // only inherit are unsupported.
  for (const provider of OPENAI_COMPATIBLE.filter((name) => name !== "openai")) {
    expect(Object.hasOwn(PROVIDER_BASE_URL, provider)).toBe(true);
  }
  for (const provider of ["constructor", "toString", "__proto__"]) {
    assertClean(await rejected(listModels(provider, { apiKey: KEY, request: neverCalled })), "unsupported provider");
  }
});

describe("ollama lists tags", () => {
  const rows: [string | null, string][] = [
    [null, "http://localhost:11434/api/tags"],
    ["http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/api/tags"],
    ["http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/api/tags"],
    // Read as runs read OLLAMA_BASE_URL: no scheme gets http://, an upper-case scheme gets :11434.
    ["localhost:11434", "http://localhost:11434/api/tags"],
    ["HTTP://gpu-box", "http://gpu-box:11434/api/tags"],
  ];
  for (const [baseUrl, url] of rows) {
    test(String(baseUrl), async () => {
      const fake = ok({ models: [{ name: "qwen3:8b" }, { name: "llama3.2:latest" }] });
      expect(await listModels("ollama", { baseUrl, request: fake })).toEqual(["llama3.2:latest", "qwen3:8b"]);
      expect(fake.calls.map((call) => call.url)).toEqual([url]);
    });
  }
});

test("ollama sends no key even when given one", async () => {
  // No key is sent, so a LAN http host is not held to the base_url rules.
  const fake = ok({ models: [{ name: "m" }] });
  expect(await listModels("ollama", { apiKey: KEY, baseUrl: "http://192.168.1.5:11434", request: fake })).toEqual([
    "m",
  ]);
  const call = fake.calls[0]!;
  expect(call.url).toBe("http://192.168.1.5:11434/api/tags");
  expect(AUTH_HEADERS.filter((name) => name in call.headers)).toEqual([]);
  expect(JSON.stringify(call)).not.toContain(KEY);
});

test("ollama sends the base url's user name and password as basic auth", async () => {
  const fake = ok({ models: [{ name: "m" }] });
  expect(await listModels("ollama", { baseUrl: "http://user:pw@gpu-box:11434", request: fake })).toEqual(["m"]);
  const call = fake.calls[0]!;
  // The userinfo leaves the URL, which Node's fetch would refuse.
  expect(call.url).toBe("http://gpu-box:11434/api/tags");
  expect(call.headers["authorization"]).toBe(`Basic ${btoa("user:pw")}`);
});

test("azure has no listing", async () => {
  expect(await listModels("azure", { apiKey: KEY, request: neverCalled })).toBeNull();
});

describe("unknown provider raises", () => {
  for (const provider of ["nope", null]) {
    test(String(provider), async () => {
      assertClean(await rejected(listModels(provider, { apiKey: KEY, request: neverCalled })), "unsupported provider");
    });
  }
});

describe("no key sends no auth header even with env keys", () => {
  const rows: [string, unknown][] = [
    ["openai", { data: [] }],
    ["anthropic", { data: [], has_more: false }],
    ["google", { models: [] }],
    ["ollama", { models: [] }],
  ];
  for (const [provider, body] of rows) {
    test(provider, async () => {
      const names = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"];
      const saved = names.map((name) => process.env[name]);
      for (const name of names) process.env[name] = "env-key-must-not-be-sent";
      try {
        const fake = ok(body);
        expect(await listModels(provider, { request: fake })).toEqual([]);
        expect(AUTH_HEADERS.filter((name) => name in fake.calls[0]!.headers)).toEqual([]);
        expect(JSON.stringify(fake.calls)).not.toContain("env-key-must-not-be-sent");
      } finally {
        names.forEach((name, at) => {
          if (saved[at] === undefined) delete process.env[name];
          else process.env[name] = saved[at];
        });
      }
    });
  }
});

describe("invalid request sends nothing", () => {
  const rows: [string, string | null, unknown, unknown][] = [
    // A key is sent, so the base URL must pass validateBaseUrl.
    ["openai", "http://gateway.example.com/v1", KEY, 8],
    ["openai", "https://gateway.example.com/v1?x=1", KEY, 8],
    ["anthropic", "https://user:pw@gateway.example.com", KEY, 8],
    ["google", "https://gateway.example.com/\n", KEY, 8],
    // Not a URL at all, even without a key.
    ["openai", "gateway.example.com/v1", null, 8],
    ["vllm", "ftp://localhost/v1", null, 8],
    ["vllm", "http://[::1/v1", null, 8],
    // An OLLAMA_BASE_URL runs would refuse.
    ["ollama", "gpu-box", null, 8],
    ["ollama", "http://user:secret-pw@gpu-box:70000", null, 8],
    // A key the HTTP client would refuse in a header.
    ["openai", null, `${KEY}\n`, 8],
    ["openai", null, "sk-é", 8],
    ["openai", null, new TextEncoder().encode("bytes-key"), 8],
    // The timeout.
    ["openai", null, KEY, 0],
    ["openai", null, KEY, -1],
    ["openai", null, KEY, Number.NaN],
    ["openai", null, KEY, Number.POSITIVE_INFINITY],
    ["openai", null, KEY, "8"],
  ];
  for (const [provider, baseUrl, apiKey, timeout] of rows) {
    test(`${provider} ${JSON.stringify(baseUrl)} ${inspect(apiKey)} ${String(timeout)}`, async () => {
      const options = { apiKey: apiKey as string, baseUrl, timeout: timeout as number, request: neverCalled };
      assertClean(await rejected(listModels(provider, options)), "invalid request");
    });
  }
});

test("a base url with a long run of inner slashes is read in linear time", async () => {
  // `/\/+$/` backtracks quadratically here: about 6 s for this input.
  const fake = ok({ data: [{ id: "m" }] });
  const started = performance.now();
  expect(await listModels("vllm", { baseUrl: `http://x${"/".repeat(100_000)}a/`, request: fake })).toEqual(["m"]);
  expect(performance.now() - started).toBeLessThan(1000);
  expect(fake.calls[0]!.base).toBe(`http://x${"/".repeat(100_000)}a/models`);
});

test("keyless http base url is allowed", async () => {
  const fake = ok({ data: [{ id: "m" }] });
  expect(await listModels("vllm", { baseUrl: "http://10.0.0.5:8000/v1", request: fake })).toEqual(["m"]);
});

describe("http error carries only the status", () => {
  for (const provider of ["openai", "anthropic", "google", "openrouter"]) {
    test(provider, async () => {
      const fake = server(() => new HttpResponse(401, { error: { message: `${BODY_MARKER}: ${KEY}` } }));
      const error = await rejected(listModels(provider, { apiKey: KEY, request: fake }));
      assertClean(error, "HTTP 401");
      expect((error as ModelListError).status).toBe(401);
    });
  }
});

describe("the status is the HTTP status", () => {
  for (const status of [401, 403, 404]) {
    test(String(status), async () => {
      const fake = server(() => new HttpResponse(status, { error: { message: `${BODY_MARKER}: ${KEY}` } }));
      const error = await rejected(listModels("openai", { apiKey: KEY, request: fake }));
      assertClean(error, `HTTP ${status}`);
      expect((error as ModelListError).status).toBe(status);
    });
  }
});

test("refused redirect is an http status", async () => {
  const fake = server(() => new HttpResponse(302, null));
  const error = await rejected(listModels("anthropic", { apiKey: KEY, request: fake }));
  assertClean(error, "HTTP 302");
  expect((error as ModelListError).status).toBe(302);
  expect(fake.calls).toHaveLength(1);
});

test("a failure without an HTTP status has a null status", async () => {
  const failures: [() => Promise<unknown>, string][] = [
    [() => listModels("nope", { apiKey: KEY, request: neverCalled }), "unsupported provider"],
    [() => listModels("openai", { apiKey: KEY, timeout: 0, request: neverCalled }), "invalid request"],
    [() => listModels("openai", { apiKey: KEY, request: raising(new ProviderError("timeout", "slow")) }), "timed out"],
    [() => listModels("openai", { apiKey: KEY, request: raising(new TypeError("fetch failed")) }), "can't reach host"],
    [() => listModels("openai", { apiKey: KEY, request: ok(null) }), "invalid response"],
  ];
  for (const [list, message] of failures) {
    const error = await rejected(list());
    assertClean(error, message);
    expect((error as ModelListError).status).toBeNull();
  }
});

describe("transport failures map to a clean reason", () => {
  const rows: [Error, string][] = [
    [new ProviderError("timeout", `slow ${KEY}`), "timed out"],
    [new ProviderError("connection", `refused ${KEY}`), "can't reach host"],
    [new ProviderError("server", `reset ${KEY}`), "can't reach host"],
    [new TypeError(`fetch failed ${KEY}`), "can't reach host"],
    [new Error(`${BODY_MARKER} ${KEY}`), "can't reach host"],
    [new ProviderError("protocol", `too large ${KEY}`), "invalid response"],
  ];
  for (const [raised, message] of rows) {
    test(`${raised.name} ${raised instanceof ProviderError ? raised.kind : ""}`, async () => {
      assertClean(await rejected(listModels("openai", { apiKey: KEY, request: raising(raised) })), message);
    });
  }
});

test("a caller abort rejects with signal.reason", async () => {
  const controller = new AbortController();
  const reason = new Error("stop");
  const fake = async (): Promise<HttpResponse> => {
    controller.abort(reason);
    throw new ProviderError("connection", "aborted");
  };
  expect(await rejected(listModels("openai", { apiKey: KEY, signal: controller.signal, request: fake }))).toBe(reason);
  // The default request rejects before sending anything once the signal has aborted.
  const options = { apiKey: KEY, baseUrl: "http://127.0.0.1:9/v1", signal: controller.signal };
  expect(await rejected(listModels("openai", options))).toBe(reason);
});

describe("malformed response is invalid", () => {
  const rows: unknown[] = [
    new HttpResponse(200, null),
    new HttpResponse(200, [{ id: "m" }]),
    new HttpResponse(200, { data: "m" }),
    new HttpResponse(200, { data: [{ id: 5 }] }),
    new HttpResponse(200, { data: [{ id: 5n }] }),
    new HttpResponse(200, { data: [{ id: { x: 1 } }] }),
    new HttpResponse(200, { models: [] }),
    { data: [{ id: "m" }] },
  ];
  rows.forEach((response, at) => {
    test(`row ${at}`, async () => {
      const fake = async () => response as HttpResponse;
      assertClean(await rejected(listModels("openai", { apiKey: KEY, request: fake })), "invalid response");
    });
  });
});

test("timeout is shared by every page", async () => {
  // Each page takes 150 ms and always has more; a 400 ms budget allows three, each getting what's left.
  const scheduler = virtualScheduler();
  const fake = server(async (call) => {
    await scheduler.sleep(150);
    const id = `m${fake.calls.indexOf(call)}`;
    return new HttpResponse(200, { data: [{ id }], has_more: true, last_id: id });
  });
  const error = await rejected(listModels("anthropic", { apiKey: KEY, timeout: 0.4, scheduler, request: fake }));
  assertClean(error, "timed out");
  expect(fake.calls.map((call) => call.timeoutMs)).toEqual([400, 250, 100]);
});

test("a timeout past the safe milliseconds still lists", async () => {
  // A clock near the real one: the clamped deadline is then past 2^53, where adding rounds.
  const scheduler = virtualScheduler(Date.now());
  const fake = server((call) => {
    // The real transport's sleep refuses a non-finite timeout the same way.
    if (!Number.isFinite(call.timeoutMs)) throw new RangeError(`sleep needs a finite number of milliseconds, got ${call.timeoutMs}`);
    return new HttpResponse(200, { data: [{ id: "m-b" }, { id: "m-a" }] });
  });
  const ids = await listModels("openai", { apiKey: KEY, timeout: 1e308, scheduler, request: fake });
  expect(ids).toEqual(["m-a", "m-b"]);
  expect(fake.calls[0]!.timeoutMs).toBeGreaterThan(0);
  expect(Number.isFinite(fake.calls[0]!.timeoutMs)).toBe(true);
});

describe("a cursor that comes back is invalid", () => {
  const rows: [string, (call: Call) => HttpResponse][] = [
    ["anthropic", () => new HttpResponse(200, { data: [{ id: "m" }], has_more: true, last_id: "m" })],
    // The cursor cycles back to an earlier one rather than repeating the last.
    ["anthropic", (call) => {
      const id = call.params["after_id"] === "a" ? "b" : "a";
      return new HttpResponse(200, { data: [{ id }], has_more: true, last_id: id });
    }],
    ["google", () => new HttpResponse(200, { models: [], nextPageToken: "tok" })],
  ];
  rows.forEach(([provider, handler], at) => {
    test(`${provider} row ${at}`, async () => {
      const fake = server(handler);
      assertClean(await rejected(listModels(provider, { apiKey: KEY, request: fake })), "invalid response");
      expect(fake.calls.length).toBeLessThanOrEqual(3);
    });
  });
});

describe("pages past the cap are invalid", () => {
  const rows: [string, (call: Call, at: number) => HttpResponse][] = [
    ["anthropic", (_, at) => new HttpResponse(200, { data: [{ id: `m${at}` }], has_more: true, last_id: `m${at}` })],
    ["google", (_, at) => new HttpResponse(200, { models: [], nextPageToken: `tok${at}` })],
  ];
  for (const [provider, handler] of rows) {
    test(provider, async () => {
      const fake = server((call) => handler(call, fake.calls.length));
      const env = (name: string) => (name === "YIAN_MAX_MODEL_LIST_PAGES" ? "3" : undefined);
      const error = await rejected(withEnv(env, () => listModels(provider, { apiKey: KEY, request: fake })));
      assertClean(error, "invalid response");
      expect(fake.calls).toHaveLength(3);
    });
  }
});

test("a listing may take exactly the page cap", async () => {
  const fake = server(() =>
    new HttpResponse(200, { data: [{ id: `m${fake.calls.length}` }], has_more: fake.calls.length < 3, last_id: `m${fake.calls.length}` }),
  );
  const env = (name: string) => (name === "YIAN_MAX_MODEL_LIST_PAGES" ? "3" : undefined);
  expect(await withEnv(env, () => listModels("anthropic", { apiKey: KEY, request: fake }))).toEqual(["m1", "m2", "m3"]);
});

/** Start `server` on a loopback port and return its URL root. */
async function listen(server: http.Server): Promise<string> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

/** Stop `server`, dropping any open connection. */
async function stop(server: http.Server): Promise<void> {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
}

test("slow drip body stops at the deadline", async () => {
  // Real transport over loopback: the server sends headers, then a byte every 50 ms.
  let closed = false;
  const drip = http.createServer((_req, res) => {
    res.writeHead(200, { "Content-Length": "100000" });
    res.write("{");
    let sent = 0;
    const timer = setInterval(() => (sent++ < 100 ? res.write(" ") : clearInterval(timer)), 50);
    res.on("close", () => {
      clearInterval(timer);
      closed = true;
    });
  });
  const root = await listen(drip);
  try {
    const started = performance.now();
    const error = await rejected(listModels("openai", { apiKey: KEY, baseUrl: `${root}/v1`, timeout: 0.5 }));
    const elapsed = performance.now() - started;
    assertClean(error, "timed out");
    expect(elapsed).toBeLessThan(1000);
    for (let wait = 0; !closed && wait < 20; wait++) await new Promise((resolve) => setTimeout(resolve, 50));
    expect(closed).toBe(true);
  } finally {
    await stop(drip);
  }
});

describe("listing sends connection headers beside the key", () => {
  const rows: [string, unknown, string][] = [
    ["openai", { data: [{ id: "m" }] }, "authorization"],
    ["openrouter", { data: [{ id: "m" }] }, "authorization"],
    ["anthropic", { data: [{ id: "m" }], has_more: false }, "x-api-key"],
    ["google", { models: [] }, "x-goog-api-key"],
  ];
  for (const [provider, body, keyHeader] of rows) {
    test(provider, async () => {
      const fake = ok(body);
      await listModels(provider, { apiKey: KEY, headers: { "X-Gateway": GATEWAY }, request: fake });
      const headers = fake.calls[0]!.headers;
      expect(headers["x-gateway"]).toBe(GATEWAY);
      expect(headers[keyHeader]).toContain(KEY);
    });
  }
});

test("listing takes header values as strings", async () => {
  const fake = ok({ data: [{ id: "m" }] });
  await listModels("openai", { apiKey: KEY, headers: { "X-Gateway": GATEWAY }, request: fake });
  expect(fake.calls[0]!.headers["x-gateway"]).toBe(GATEWAY);
});

test("openai listing sends organization and project", async () => {
  const fake = ok({ data: [{ id: "m" }] });
  await listModels("openai", { apiKey: KEY, organization: ORG, project: PROJECT, request: fake });
  const headers = fake.calls[0]!.headers;
  expect(headers["openai-organization"]).toBe(ORG);
  expect(headers["openai-project"]).toBe(PROJECT);
  expect(headers["authorization"]).toBe(`Bearer ${KEY}`);
});

test("connection headers never replace the protocol headers", async () => {
  const fake = ok({ data: [{ id: "m" }], has_more: false });
  await listModels("anthropic", { apiKey: KEY, headers: { "Anthropic-Version": "1999-01-01" }, request: fake });
  const call = fake.calls[0]!;
  // One spelling only, since the HTTP client would join two into one value.
  expect(call.names.filter((name) => name.toLowerCase() === "anthropic-version")).toEqual(["anthropic-version"]);
  expect(call.headers["anthropic-version"]).toBe("2023-06-01");
});

describe("invalid connection settings send nothing", () => {
  const rows: [string, string | null, Record<string, unknown>][] = [
    // Settings travel with a key: none without one, and never to keyless ollama.
    ["openai", null, { headers: { "X-Gateway": GATEWAY } }],
    ["vllm", null, { headers: { "X-Gateway": GATEWAY } }],
    ["ollama", KEY, { headers: { "X-Gateway": GATEWAY } }],
    ["openai", null, { organization: ORG }],
    // Organization and project are OpenAI's own.
    ["anthropic", KEY, { organization: ORG }],
    ["openrouter", KEY, { project: PROJECT }],
    // Refused names and values.
    ["openai", KEY, { headers: { Authorization: GATEWAY } }],
    ["anthropic", KEY, { headers: { "x-api-key": GATEWAY } }],
    ["openai", KEY, { headers: { "OpenAI-Organization": ORG } }],
    ["openai", KEY, { headers: { "X-Gateway": `${GATEWAY}\n` } }],
    ["openai", KEY, { headers: { "X-Gateway": `${GATEWAY}é` } }],
    ["openai", KEY, { headers: { "X Gateway": GATEWAY } }],
    ["openai", KEY, { headers: { "X-Gateway": 5 } }],
    ["openai", KEY, { headers: { "x-a": GATEWAY, "X-A": GATEWAY } }],
    ["openai", KEY, { headers: [["X-Gateway", GATEWAY]] }],
    ["openai", KEY, { organization: `${ORG} x` }],
    ["openai", KEY, { project: "" }],
  ];
  rows.forEach(([provider, apiKey, settings], at) => {
    test(`row ${at}: ${provider}`, async () => {
      const error = await rejected(listModels(provider, { apiKey, request: neverCalled, ...settings }));
      assertClean(error, "invalid request");
      assertNoSettings(error);
    });
  });
});

test("gateway header name openai refuses goes to other providers", async () => {
  const fake = ok({ data: [{ id: "m" }] });
  await listModels("openrouter", { apiKey: KEY, headers: { "OpenAI-Organization": ORG }, request: fake });
  expect(fake.calls[0]!.headers["openai-organization"]).toBe(ORG);
});

test("http error never echoes connection settings", async () => {
  const echoed = `${BODY_MARKER}: ${GATEWAY} ${ORG} ${PROJECT}`;
  const fake = server(() => new HttpResponse(401, { error: { message: echoed } }));
  const options = { apiKey: KEY, headers: { "X-Gateway": GATEWAY }, organization: ORG, project: PROJECT };
  const error = await rejected(listModels("openai", { ...options, request: fake }));
  assertClean(error, "HTTP 401");
  assertNoSettings(error);
});

describe("transport failure never echoes connection settings", () => {
  const rows = [new Error(`${GATEWAY} ${ORG}`), new TypeError(GATEWAY), new ProviderError("protocol", PROJECT)];
  for (const raised of rows) {
    test(raised.name, async () => {
      const options = { apiKey: KEY, headers: { "X-Gateway": GATEWAY }, organization: ORG, project: PROJECT };
      const error = await rejected(listModels("openai", { ...options, request: raising(raised) }));
      expect(error).toBeInstanceOf(ModelListError);
      expect("cause" in error).toBe(false);
      assertNoSettings(error);
    });
  }
});

test("default transport does not follow a redirect with the headers", async () => {
  // Real transport over loopback: the first host redirects to a second origin, which must never be
  // contacted, so the gateway header goes only to the host asked.
  const seen: http.IncomingHttpHeaders[] = [];
  let contacted = 0;
  const second = http.createServer((_req, res) => res.end("{}"));
  second.on("connection", () => contacted++);
  const target = `${await listen(second)}/v1/models`;
  const first = http.createServer((req, res) => {
    seen.push(req.headers);
    res.writeHead(307, { Location: target, "Content-Length": "0", Connection: "close" });
    res.end();
  });
  const root = await listen(first);
  try {
    const options = { apiKey: KEY, baseUrl: `${root}/v1`, headers: { "X-Gateway": GATEWAY }, timeout: 1 };
    const error = await rejected(listModels("openai", options));
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(contacted).toBe(0);
    expect(seen).toHaveLength(1);
    expect(seen[0]!["x-gateway"]).toBe(GATEWAY);
    assertClean(error, "HTTP 307");
    assertNoSettings(error);
  } finally {
    await Promise.all([stop(first), stop(second)]);
  }
});

test("empty headers need no key", async () => {
  const fake = ok({ models: [] });
  expect(await listModels("ollama", { headers: {}, request: fake })).toEqual([]);
});

describe("a saved connection's models", () => {
  const FAR = 4102444800;
  let folder: string;
  let store: ConnectionStore;

  beforeEach(() => {
    folder = mkdtempSync(join(tmpdir(), "yian-model-list-"));
    store = new ConnectionStore(join(folder, "auth.json"));
  });

  afterEach(() => rmSync(folder, { recursive: true, force: true }));

  const tokens = (turn: number, expiresAt: number, accountId = "acct-1") =>
    new OAuthCredentials({ accessToken: `access-${turn}`, refreshToken: `refresh-${turn}`, expiresAt, accountId });

  /** Save the subscription `me`, its token expired unless `expiresAt` is given. */
  const subscribe = async (expiresAt = 1) =>
    (await store.add("me", { provider: "openai", credentials: tokens(1, expiresAt), model: "gpt-a" })).connection;

  /**
   * ChatGPT's sign-in host and catalog. A refresh replaces the token as it arrives, then answers `delay`
   * milliseconds later unless its request is aborted or times out, and a replaced token is refused. `sent`
   * lists what was asked, with the token used, and `built` the options of each service.
   */
  function chatgpt({ delay = 0, during }: { delay?: number; during?: () => Promise<unknown> } = {}) {
    const sent: string[] = [];
    let turn = 1;
    const ask: AuthRequest = async (_, url, { headers, form, signal, timeoutMs }) => {
      if (url !== "https://auth.openai.com/oauth/token") {
        const token = headers["Authorization"]!;
        sent.push(`models ${token}`);
        if (token !== `Bearer access-${turn}`) return new HttpResponse(401, {});
        const listed = [{ slug: "gpt-a", visibility: "list", priority: 1n }, { slug: "gpt-b", visibility: "list", priority: 2n }];
        return new HttpResponse(200, { models: listed });
      }
      sent.push(`refresh ${form!["refresh_token"]}`);
      if (form!["refresh_token"] !== `refresh-${turn}`) return new HttpResponse(400, { error: "invalid_grant" });
      turn += 1;
      await during?.();
      await new Promise<void>((resolve, reject) => {
        const late = () => reject(new Error("timed out"));
        const answered = timeoutMs < delay ? setTimeout(late, timeoutMs) : setTimeout(resolve, delay);
        signal?.addEventListener("abort", () => {
          clearTimeout(answered);
          reject(signal.reason);
        });
      });
      return new HttpResponse(200, { access_token: `access-${turn}`, refresh_token: `refresh-${turn}`, expires_in: 3600n });
    };
    const built: Parameters<NonNullable<ListConnectionModelsOptions["openAIAuth"]>>[0][] = [];
    const openAIAuth: ListConnectionModelsOptions["openAIAuth"] = (options) => {
      built.push(options);
      return new OpenAIAuth({ ...options, request: ask });
    };
    return { openAIAuth, sent, built };
  }

  /** The options that answer a key's listing with `fake`. */
  const asking = (fake: typeof request): ListConnectionModelsOptions => ({
    listModels: (provider, options) => listModels(provider, { ...options, request: fake }),
  });

  test("are asked at its own endpoint, with its key and settings", async () => {
    const credentials = new ApiKeyCredentials(KEY, { "X-Gateway": GATEWAY });
    const endpoint = "https://gateway.example/v1";
    await store.add("work", { provider: "openai", credentials, model: "m", endpoint, organization: ORG, project: PROJECT });
    await store.add("other", { provider: "openai", credentials: new ApiKeyCredentials("sk-other"), model: "m" });
    const fake = ok({ data: [{ id: "b" }, { id: "a" }] });
    expect(await listConnectionModels(store, "work", asking(fake))).toEqual(["a", "b"]);
    expect(fake.calls.map(({ url, headers }) => ({ url, headers }))).toEqual([
      {
        url: "https://gateway.example/v1/models",
        headers: {
          authorization: `Bearer ${KEY}`,
          "x-gateway": GATEWAY,
          "openai-organization": ORG,
          "openai-project": PROJECT,
        },
      },
    ]);
  });

  test("are asked without a key when it has none, and not at all for azure", async () => {
    await store.add("local", { provider: "ollama", credentials: null, model: "m", endpoint: "http://gpu.example:11434" });
    const fake = ok({ models: [{ name: "llama" }] });
    expect(await listConnectionModels(store, "local", asking(fake))).toEqual(["llama"]);
    expect(fake.calls.map(({ url, headers }) => [url, headers])).toEqual([["http://gpu.example:11434/api/tags", {}]]);
    const azure = { provider: "azure", credentials: new ApiKeyCredentials(KEY), model: "dep", endpoint: "https://r.openai.azure.com/" };
    await store.add("az", azure);
    expect(await listConnectionModels(store, "az", asking(neverCalled))).toBeNull();
  });

  test("of a subscription are its catalog's, an expiring token refreshed first and saved", async () => {
    const { id } = await subscribe();
    const { openAIAuth, sent } = chatgpt();
    expect(await listConnectionModels(store, "me", { openAIAuth })).toEqual(["gpt-a", "gpt-b"]);
    expect(sent).toEqual(["refresh refresh-1", "models Bearer access-2"]);
    // Saved, so it isn't refreshed again.
    expect(await listConnectionModels(store, "me", { openAIAuth })).toEqual(["gpt-a", "gpt-b"]);
    expect(sent.slice(2)).toEqual(["models Bearer access-2"]);
    expect([store.get("me")!.id, store.secrets(id)]).toEqual([id, ["access-2", "refresh-2", "acct-1"]]);
  });

  // The server replaced the token as the request arrived: dropping the answer would end the sign-in.
  test.each(["deadline", "stop"])("a %s during the refresh fails the listing, and the new token is saved", async (which) => {
    const { id } = await subscribe();
    const { openAIAuth, sent } = chatgpt({ delay: 300 });
    const stop = new AbortController();
    const reason = new Error("stopped");
    if (which === "stop") setTimeout(() => stop.abort(reason), 50);
    const options = { openAIAuth, signal: stop.signal, timeout: which === "stop" ? 30 : 0.05 };
    const error = await rejected(listConnectionModels(store, "me", options));
    if (which === "stop") expect(error).toBe(reason);
    else assertClean(error, "timed out");
    expect(sent).toEqual(["refresh refresh-1"]);
    expect(store.secrets(id)).toEqual(["access-2", "refresh-2", "acct-1"]);
    expect(await listConnectionModels(store, "me", { openAIAuth })).toEqual(["gpt-a", "gpt-b"]);
  });

  test("a token's refresh gets neither the listing's timeout nor its stop", async () => {
    await subscribe();
    const { openAIAuth, built } = chatgpt();
    const { signal } = new AbortController();
    await listConnectionModels(store, "me", { openAIAuth, signal, timeout: 5 });
    expect(built.map((options) => [options.requestTimeoutMs, options.signal])).toEqual([
      [undefined, undefined],
      [5_000, expect.any(AbortSignal)],
    ]);
  });

  test.each(["deadline", "stop"])("the %s ends a wait for another command's refresh at once", async (which) => {
    const { id } = await subscribe();
    const lock = lockFile(`${store.path}.${id}.lock`, { private: true });
    try {
      const { openAIAuth, sent } = chatgpt();
      const stop = new AbortController();
      const reason = new Error("stopped");
      if (which === "stop") setTimeout(() => stop.abort(reason), 50);
      const options = { openAIAuth, signal: stop.signal, timeout: which === "stop" ? 10 : 0.1 };
      const started = performance.now();
      const error = await rejected(listConnectionModels(store, "me", options));
      if (which === "stop") expect(error).toBe(reason);
      else assertClean(error, "timed out");
      expect(performance.now() - started).toBeLessThan(5_000);
      expect(sent).toEqual([]);
    } finally {
      lock.release();
    }
  });

  test.each(["a key's", "a subscription's"])("a stop ends %s listing at once", async (which) => {
    await store.add("work", { provider: "openai", credentials: new ApiKeyCredentials(KEY), model: "m" });
    await subscribe(FAR);
    const stop = new AbortController();
    const reason = new Error("stopped");
    let ended: unknown = null;
    /** A request that stops the listing as it goes out, and ends once its signal is aborted. */
    const held = (signal: AbortSignal | undefined) =>
      new Promise<never>((_, reject) => {
        const end = (error: unknown) => {
          ended ??= error;
          reject(error);
        };
        signal?.addEventListener("abort", () => end(signal.reason));
        stop.abort(reason);
        setTimeout(() => end(new Error("the request went on after the stop")), 100);
      });
    const options: ListConnectionModelsOptions = {
      signal: stop.signal,
      listModels: (_, { signal } = {}) => held(signal),
      openAIAuth: (each) => new OpenAIAuth({ ...each, request: (_, __, { signal }) => held(signal) }),
    };
    expect(await rejected(listConnectionModels(store, which === "a key's" ? "work" : "me", options))).toBe(reason);
    expect(ended).toBe(reason);
  });

  test("the whole listing gets the timeout, the catalog's request too", async () => {
    await subscribe(FAR);
    const { openAIAuth, built } = chatgpt();
    const scheduler = virtualScheduler();
    await listConnectionModels(store, "me", { openAIAuth, timeout: 60, scheduler });
    expect(built).toEqual([{ signal: expect.any(AbortSignal), requestTimeoutMs: 60_000, scheduler }]);
    // No deadline's sleeper stays behind: it would move the virtual clock.
    await scheduler.sleep(1);
    expect(scheduler.now()).toBe(1);
    expect(await listConnectionModels(store, "me", { openAIAuth, timeout: 1e306 })).toEqual(["gpt-a", "gpt-b"]);
  });

  test.each([0, -1, NaN, Infinity])("a timeout of %p is refused before anything is sent", async (timeout) => {
    await subscribe();
    const { openAIAuth, sent } = chatgpt();
    assertClean(await rejected(listConnectionModels(store, "me", { openAIAuth, timeout })), "invalid request");
    expect(sent).toEqual([]);
  });

  test("a refused token or key is an error without a secret", async () => {
    await subscribe();
    await store.add("work", { provider: "openai", credentials: new ApiKeyCredentials(KEY), model: "m" });
    const refused = server(() => new HttpResponse(401, { error: { message: `${BODY_MARKER}: ${KEY}` } }));
    const error = await rejected(listConnectionModels(store, "work", asking(refused)));
    assertClean(error, "HTTP 401");
    expect((error as ModelListError).status).toBe(401);
    const { openAIAuth } = chatgpt();
    await listConnectionModels(store, "me", { openAIAuth });
    // A copy of the store from before that refresh holds a token the server replaced.
    await store.add("me", { provider: "openai", credentials: tokens(1, 1), model: "gpt-a" });
    const expired = await rejected(listConnectionModels(store, "me", { openAIAuth }));
    expect(expired).toBeInstanceOf(AuthError);
    expect([expired.message, (expired as AuthError).status]).toEqual([
      "OpenAI authentication request failed (HTTP 400, invalid_grant); sign in again",
      400,
    ]);
  });

  test("a name that isn't saved, or one this yian can't use, sends nothing", async () => {
    const none = { ...asking(neverCalled), openAIAuth: () => { throw new Error("no service expected"); } };
    const refusal = async (name: string) => {
      const error = await rejected(listConnectionModels(store, name, none));
      expect(error).toBeInstanceOf(AuthError);
      return error.message;
    };
    expect(await refusal("gone")).toBe(
      `There is no connection 'gone'; run \`yian connection list --auth-file ${store.path}\` to list them`,
    );
    expect(await refusal(KEY)).not.toContain(KEY);
    expect(await refusal("env:OPENAI_API_KEY")).toContain("env:");
    expect(readdirSync(folder)).toEqual([]);
    const odd = { id: `c_${"b".repeat(32)}`, provider: "xai", method: "none", endpoint: "https://h", model: "m", credentials: null };
    const saved = { version: 2, connections: { odd }, default: "odd", provider_defaults: {} };
    writeFileSync(store.path, JSON.stringify(saved), { mode: 0o600 });
    expect(await refusal("odd")).toBe("This yian can't use the connection 'odd'");
  });

  test.each<[string, () => Promise<unknown>]>([
    ["removed", () => store.remove("me")],
    ["replaced", () => store.add("me", { provider: "openai", credentials: tokens(9, FAR, "acct-2"), model: "gpt-a" })],
  ])("one %s during its refresh fails the listing, naming no run", async (_, during) => {
    await subscribe();
    const { openAIAuth, sent } = chatgpt({ during });
    const error = await rejected(listConnectionModels(store, "me", { openAIAuth }));
    expect([error.constructor, error.message]).toEqual([
      AuthError,
      "The connection 'me' was replaced or removed while its models were listed; try again",
    ]);
    expect(sent).toEqual(["refresh refresh-1"]);
  });
});
