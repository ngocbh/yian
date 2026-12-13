/**
 * `LLMConfig`'s `base_url` (Azure's resource endpoint) and the fields it refuses, `splitOllamaBaseUrl`,
 * and where the clients send the key when an endpoint variable is set: to a fake `send`, which
 * answers 400, so a test checks the request, not a reply. `safeFetch` refuses every 3xx, so one
 * redirect test runs through the factory, over two loopback servers with the default transport.
 */

import { mkdtempSync, rmSync } from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, test } from "bun:test";

import type { Env } from "../../src/defaults.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import { collect } from "../../src/llm/events.ts";
import { Message, Request, TextPart } from "../../src/llm/messages.ts";
import {
  azureResourceEndpoint,
  credentialFieldError,
  LLMConfig,
  splitOllamaBaseUrl,
} from "../../src/llm_clients/config.ts";
import {
  checkModelConfig,
  otherAzureResource,
  resolveModelConfig,
  splitModelConfig,
} from "../../src/llm_clients/connection.ts";
import { chatModelFromConfig } from "../../src/llm_clients/factory.ts";
import { ValidationError } from "../../src/llm_clients/provider_blocks.ts";
import { type Send, virtualScheduler } from "../../src/platform.ts";

const KEY = "sk-sentinel-7d1f3b20";
const AZURE_V1 = "https://res.openai.azure.com/openai/v1/";
const AZURE_RESOURCE = "https://res.openai.azure.com/";
const GATEWAY = "https://gateway.example.com/";

// Each test's environment: a private store in a fresh directory and no key, endpoint or default.
let home: string;
let vars: Map<string, string>;
const env: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-base-url-"));
  vars = new Map([["YIAN_AUTH_FILE", join(home, "auth.json")]]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

/** Return the error `run` throws. */
function caught(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected an error");
}

/** Return the error that building an `LLMConfig` from `data` throws. */
function thrown(data: Record<string, unknown>): ValidationError {
  try {
    new LLMConfig(data);
  } catch (error) {
    expect(error).toBeInstanceOf(ValidationError);
    return error as ValidationError;
  }
  throw new Error("expected a ValidationError");
}

test("a set base_url dumps and an unset one adds nothing", () => {
  const config = new LLMConfig({ provider: "azure", model: "gpt-4o", base_url: AZURE_RESOURCE });
  expect(config.dump()).toEqual({ provider: "azure", model: "gpt-4o", base_url: AZURE_RESOURCE });
  // Recorded snapshots compare full dumps, so an unset base_url must add nothing.
  expect(Object.hasOwn(new LLMConfig({ provider: "azure", model: "gpt-4o" }).dump(), "base_url")).toBe(false);
});

test.each([
  AZURE_V1,
  "https://gateway.example.com",
  "http://localhost:8000/v1",
  "http://127.0.0.1:11434/v1",
  "http://[::1]:8000/v1",
  "http://[::1]/v1",
  "https://[::1]:8443",
  "https://gateway.example.com:443/v1",
  "https://gateway.example.com:65535/v1",
  "https://xn--gtewy-hra.example.com/v1",
  "https://gateway.example.com/openai/v1/deployments/a-b_c~d%20e",
  "https://my_gateway:8443/v1",
  GATEWAY + "a".repeat(2048 - GATEWAY.length),
])("https and local http url %# is accepted", (url) => {
  expect(new LLMConfig({ provider: "azure", base_url: url }).baseUrl).toBe(url);
});

test.each([
  "http://gateway.example.com/v1",
  "http://localhost.example.com/v1",
  "http://my_gateway:8000/v1",
  "http://localhost_/v1",
  "http://_localhost/v1",
  "ftp://localhost/v1",
  "res.openai.azure.com/openai/v1/",
  "https://",
  "https://user:pw@res.openai.azure.com/openai/v1/",
  "https://res.openai.azure.com/openai/v1/?api-version=1",
  "https://res.openai.azure.com/openai/v1/#frag",
  "https://[bad/v1",
  "https://res.openai.azure.com/openai/v1/?",
  "https://res.openai.azure.com/openai/v1/#",
  "https://user@res.openai.azure.com/openai/v1/",
  "//res.openai.azure.com/openai/v1/",
  // Whitespace and control characters.
  " https://res.openai.azure.com/openai/v1/",
  "https://res.openai.azure.com/openai/v1/ ",
  "https://res.openai.azure.com/openai/v1/\n",
  "https://res.openai.azure.com/openai/v1/\r\n",
  "https://res.openai.\tazure.com/openai/v1/",
  "http://local\thost/v1",
  "https://res.openai azure.com/openai/v1/",
  "https://res.openai.azure.com/openai/v1/\x00",
  "https://res.openai.azure.com/openai/v1/\x7f",
  "https://res.openai.azure.com/openai/v1/\u00a0",
  // Ports.
  "https://gateway.example.com:abc/v1",
  "https://gateway.example.com:99999/v1",
  "https://gateway.example.com:65536/v1",
  "https://gateway.example.com:0/v1",
  "https://gateway.example.com:/v1",
  "https://gateway.example.com:+443/v1",
  "https://gateway.example.com:4_43/v1",
  // Hosts: ASCII only, no IDNA normalisation, exact local names.
  "https://gateway\u3002example.com/v1",
  "https://g\u00e4teway.example.com/v1",
  "https://\uff47ateway.example.com/v1",
  "https://%67ateway.example.com/v1",
  "https://gateway.example.com\\@collector.example.com/v1",
  "http://localhost.evil.com/v1",
  "http://127.0.0.1.nip.io/v1",
  "http://127.0.0.1@gateway.example.com/v1",
  "http://[0:0:0:0:0:0:0:1]:8000/v1",
  "https://[::1%25lo0]/v1",
  "https://[gateway.example.com]/v1",
  "http://[::1].example.com/v1",
  // The scheme must be lowercase, as written.
  "HTTPS://res.openai.azure.com/openai/v1/",
  "Https://res.openai.azure.com/openai/v1/",
  "HTTP://localhost:8000/v1",
  // Length.
  "https://" + "a".repeat(100_000) + ".example.com/v1",
  GATEWAY + "a".repeat(2049 - GATEWAY.length),
])("other url %# is rejected without echoing it", (url) => {
  const message = thrown({ provider: "azure", base_url: url }).message;
  expect(message).toContain("base_url");
  // The shape message contains "https://", so the bare "https://" value can't be checked for an echo.
  if (url !== "https://") expect(message).not.toContain(url);
});

test.each([
  "https://res.openai.azure.com/openai/v1/?api-version=1",
  "https://res.openai.azure.com/openai/v1/#frag",
  "https://res.openai.azure.com/openai/v1/?",
  "https://res.openai.azure.com/openai/v1/#",
  "https://res.openai.azure.com/openai/v1/a?b/c",
  "https://res.openai.azure.com?api-version=1",
  "https://res.openai.azure.com#frag",
  "http://127.0.0.1:1/v1?key=" + KEY,
  "http://[::1]:8000/v1#f",
  "http://[::1]?x=1",
])("a url with a query or fragment %# is rejected as a query or fragment", (url) => {
  const message = thrown({ provider: "azure", base_url: url }).message;
  expect(message).toContain("without credentials, query, or fragment");
  expect(message).not.toContain("ASCII URL characters");
  expect(message).not.toContain(url);
  expect(message).not.toContain(KEY);
});

test("a url with whitespace and a query gets the character message", () => {
  const url = "https://res.openai azure.com/openai/v1/?x=1";
  const message = thrown({ provider: "azure", base_url: url }).message;
  expect(message).toContain("ASCII URL characters");
  expect(message).not.toContain(url);
});

// One row per field, with what its message must say.
const CREDENTIALS: [string, unknown, string][] = [
  ["api_key", KEY, "save the key with `yian connection add NAME`, or set the provider's key variable"],
  ["base_url", AZURE_V1, "accepted only beside provider: azure"],
  ["organization", "org-1", "save it with the key by `yian connection add NAME --organization ID`"],
  ["project", "proj-1", "save it with the key by `yian connection add NAME --project ID`"],
  ["headers", { "X-Team": KEY }, "save them with the key by `yian connection add NAME --header HEADER=VARIABLE`"],
];

test.each(CREDENTIALS)("an LLMConfig refuses %s whatever its value", (field, value, says) => {
  for (const given of [value, null, undefined, ""]) {
    for (const layer of [{ [field]: given }, { provider: "openai", [field]: given }]) {
      const error = thrown(layer);
      expect(error.issues.map(({ loc, type }) => [loc, type])).toEqual([[[field], "value_error"]]);
      expect(error.message).toContain(`llm_config.${field} is `);
      expect(error.message).toContain(says);
      expect(error.message).not.toContain(KEY);
    }
  }
});

test("only azure takes a base_url, and nothing else that says where a key goes", () => {
  expect(credentialFieldError({ provider: "azure", base_url: AZURE_RESOURCE })).toBeNull();
  expect(credentialFieldError({ provider: "azure", base_url: null })).toBeNull();
  for (const provider of ["openai", "ollama", "Azure", null]) {
    expect(credentialFieldError({ provider, base_url: AZURE_RESOURCE })?.[0]).toBe("base_url");
  }
  // An inherited provider is another layer's: it can't let a base_url through.
  expect(credentialFieldError(Object.assign(Object.create({ provider: "azure" }), { base_url: AZURE_RESOURCE }))?.[0]).toBe("base_url");
  expect(credentialFieldError({ provider: "azure", base_url: AZURE_RESOURCE, api_key: KEY })?.[0]).toBe("api_key");
  // The first field in their fixed order is the one named.
  expect(credentialFieldError({ headers: {}, project: "p" })?.[0]).toBe("project");
  for (const other of [["api_key"], null, "api_key", { model: "m" }]) expect(credentialFieldError(other)).toBeNull();
});

test("an azure config may leave base_url to its connection", () => {
  expect(checkModelConfig({ provider: "azure", model: "gpt-4o" })[0].baseUrl).toBeNull();
  const [validated] = checkModelConfig({ provider: "azure", model: "gpt-4o", base_url: AZURE_RESOURCE });
  expect(validated.baseUrl).toBe(AZURE_RESOURCE);
});

test("a recorded openai config with a base_url is refused, even its connection's endpoint", async () => {
  vars.set("OPENAI_API_KEY", KEY);
  vars.set("OPENAI_BASE_URL", AZURE_V1);
  const config = { ...resolveModelConfig({ provider: "openai", model: "gpt-5.4" }, { env }), base_url: AZURE_V1 };
  expect(caught(() => splitModelConfig(config)).message).toContain("only beside provider: azure");
  const built = await chatModelFromConfig(config, { env, onWarning: () => {} }).catch((thrown: Error) => thrown);
  expect(built).toBeInstanceOf(RangeError);
  expect((built as Error).message).toContain("only beside provider: azure");
});

// --- clients send the key to the endpoint variable's URL --- //

interface Sent {
  url: string;
  headers: Headers;
  body: string;
}

/** A `send` that records each request and answers it 400. */
function recorder(): { requests: Sent[]; send: Send } {
  const requests: Sent[] = [];
  const send: Send = async (input, init) => {
    requests.push({ url: String(input), headers: new Headers(init.headers), body: String(init.body) });
    return new Response(JSON.stringify({ error: { message: "refused" } }), {
      status: 400,
      headers: { "content-type": "application/json" },
    });
  };
  return { requests, send };
}

const HI = new Request({ messages: [new Message({ role: "user", parts: [new TextPart("hi")] })] });

/** Build `config` with `send` (else the default transport), ask "hi" and return the error, or `null`. */
async function ask(config: Record<string, unknown>, send?: Send): Promise<unknown> {
  // The default transport does real I/O, which a virtual clock would race to its deadline.
  const scheduler = send ? virtualScheduler() : undefined;
  const model = await chatModelFromConfig(config, { env, send, scheduler, onWarning: () => {} });
  return collect(model.stream(HI)).then(
    () => null,
    (thrown: unknown) => thrown,
  );
}

/** A model id, the variable that names the endpoint, the key's header, its value and the path under the endpoint. */
const CLIENTS: [string, string, string, string, string, string][] = [
  ["openai", "gpt-5.4", "OPENAI_BASE_URL", "authorization", `Bearer ${KEY}`, "responses"],
  ["vllm", "m", "VLLM_BASE_URL", "authorization", `Bearer ${KEY}`, "chat/completions"],
  ["anthropic", "claude-sonnet-4-5", "ANTHROPIC_BASE_URL", "x-api-key", KEY, "v1/messages"],
];

test.each(CLIENTS)("clients send the key to the endpoint variable's URL (%s)", async (provider, model, variable, header, value, path) => {
  vars.set(variable, AZURE_V1);
  vars.set(`${provider.toUpperCase()}_API_KEY`, KEY);
  const { requests, send } = recorder();
  expect(await ask({ provider, model }, send)).toBeInstanceOf(ProviderError);
  expect(requests.map(({ url, headers }) => [url, headers.get(header)])).toEqual([[`${AZURE_V1}${path}`, value]]);
  if (provider === "openai") expect(JSON.parse(requests[0]!.body).model).toBe(model);
});

test("endpoint variables yian doesn't read move no client", async () => {
  for (const name of ["ANTHROPIC_API_URL", "GOOGLE_VERTEX_BASE_URL", "DEEPSEEK_BASE_URL"]) {
    vars.set(name, "https://decoy.example.com");
  }
  for (const [provider, model, url] of [
    ["anthropic", "claude-sonnet-4-5", "https://api.anthropic.com/v1/messages"],
    [
      "google",
      "gemini-2.5-flash",
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
    ],
    ["deepseek", "deepseek-chat", "https://api.deepseek.com/chat/completions"],
  ] as const) {
    vars.set(`${provider.toUpperCase()}_API_KEY`, KEY);
    const { requests, send } = recorder();
    expect(await ask({ provider, model }, send)).toBeInstanceOf(ProviderError);
    expect(requests.map((request) => request.url)).toEqual([url]);
  }
});

/** Listen on a free loopback port and return the server's root URL. */
async function listen(server: http.Server): Promise<string> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

/** Stop `server`, dropping any open connection. */
async function stop(server: http.Server): Promise<void> {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
}

test("a client does not follow a redirect with the key", async () => {
  // The first server answers 307 to the second, which must never be contacted.
  const seen: http.IncomingMessage[] = [];
  let contacted = 0;
  const second = http.createServer((_req, res) => res.end("{}"));
  second.on("connection", () => contacted++);
  const target = `${await listen(second)}/`;
  const first = http.createServer((req, res) => {
    seen.push(req);
    res.writeHead(307, { Location: target, "Content-Length": "0", Connection: "close" });
    res.end();
  });
  const root = await listen(first);
  try {
    vars.set("ANTHROPIC_BASE_URL", `${root}/`);
    vars.set("ANTHROPIC_API_KEY", KEY);
    const error = await ask({ provider: "anthropic", model: "claude-sonnet-4-5" });
    expect(error).toBeInstanceOf(ProviderError);
    expect((error as ProviderError).kind).toBe("redirect");
    expect(seen.map((req) => [req.url, req.headers["x-api-key"]])).toEqual([["/v1/messages", KEY]]);
    expect(contacted).toBe(0);
  } finally {
    await Promise.all([stop(first), stop(second)]);
  }
});

const OLLAMA_SHAPE =
  "OLLAMA_BASE_URL must be an http:// or https:// URL of a host, an optional port, and a path, " +
  "without a query or fragment";
const OLLAMA_PORT = "OLLAMA_BASE_URL port must be a number from 1 to 65535";

test.each<[string, string, [string, string] | null]>([
  ["http://gpu-box:11434", "http://gpu-box:11434", null],
  ["https://gpu-box", "https://gpu-box", null],
  ["gpu-box:11434", "http://gpu-box:11434", null],
  ["localhost:11434", "http://localhost:11434", null],
  ["[::1]:11434", "http://[::1]:11434", null],
  ["gpu-box:11434/v1", "http://gpu-box:11434", null],
  ["u:p@gpu-box:11434", "http://gpu-box:11434", ["u", "p"]],
  ["http://ollama_1:11434", "http://ollama_1:11434", null],
  ["http://[FE80::1]:11434", "http://[fe80::1]:11434", null],
  ["http://GPU-Box:11434", "http://gpu-box:11434", null],
  ["HTTP://gpu-box", "http://gpu-box:11434", null],
  ["HTTPS://gpu-box", "https://gpu-box:11434", null],
  ["Http://gpu-box:8080", "http://gpu-box:8080", null],
  ["HTTP://:pw@gpu-box", "http://gpu-box:11434", null],
  ["HTTP://u:p@gpu-box", "http://gpu-box", ["u", "p"]],
  ["http://h/v1", "http://h", null],
  ["http://h/v1/", "http://h", null],
  ["http://h/v1//", "http://h", null],
  ["http://h/a//", "http://h/a", null],
  ["http://h//a/b/", "http://h/a/b", null],
  ["http://h:", "http://h", null],
  ["http://h:011434", "http://h:11434", null],
  ["http://u%40x:p%3Ab@h", "http://h", ["u@x", "p:b"]],
  ["http://u:p@x@h:1", "http://h:1", ["u", "p@x"]],
  ["http://u@h", "http://h", ["u", ""]],
  ["http://@h", "http://h", null],
  ["http://:pw@h", "http://h", null],
])("ollama base url %p is accepted", (value, url, credentials) => {
  expect(splitOllamaBaseUrl(value)).toEqual([url, credentials]);
});

test("ollama base url with a long run of inner slashes splits in linear time", () => {
  // `/\/+$/` backtracks quadratically here: about 6 s for this input.
  const started = performance.now();
  expect(splitOllamaBaseUrl(`http://h${"/".repeat(100_000)}a/`)).toEqual([`http://h/a`, null]);
  expect(performance.now() - started).toBeLessThan(1000);
});

test("ollama userinfo decodes like unquote", () => {
  const user = (userinfo: string) => splitOllamaBaseUrl(`http://${userinfo}@h`)[1];
  expect(user("u%zz:p")).toEqual(["u%zz", "p"]);
  expect(user("%C3%A9:%e2%82%ac")).toEqual(["\u00e9", "\u20ac"]);
  // Invalid UTF-8 becomes U+FFFD per maximal subpart; a BOM stays; a bad escape stays as written.
  expect(user("%FF:%F0%80%80a")).toEqual(["\ufffd", "\ufffd\ufffd\ufffda"]);
  expect(user("%EF%BB%BFx:%E2%82")).toEqual(["\ufeffx", "\ufffd"]);
  expect(user("%zz%41%:%4")).toEqual(["%zzA%", "%4"]);
  expect(user("\u00fc%41:p")).toEqual(["\u00fcA", "p"]);
});

test.each<[unknown, string]>([
  ["gpu-box", OLLAMA_SHAPE],
  ["ftp://h", OLLAMA_SHAPE],
  ["//gpu-box:11434", OLLAMA_SHAPE],
  ["http://:11434", OLLAMA_SHAPE],
  [":11434", OLLAMA_SHAPE],
  ["http:///p", OLLAMA_SHAPE],
  ["http://h:1/p?q=1", OLLAMA_SHAPE],
  ["http://h:1/p#f", OLLAMA_SHAPE],
  [" http://h:1", OLLAMA_SHAPE],
  ["http://h:1\n", OLLAMA_SHAPE],
  ["http://gpu box:1", OLLAMA_SHAPE],
  ["http://h:1/a b", OLLAMA_SHAPE],
  ["http://gp\u00fc-box:1", OLLAMA_SHAPE],
  ["http://h%41:1", OLLAMA_SHAPE],
  ["http://h:abc", OLLAMA_SHAPE],
  ["http://u:secret-pw-9@h:1/?q", OLLAMA_SHAPE],
  [11434, OLLAMA_SHAPE],
  [null, OLLAMA_SHAPE],
  ["http://h:0", OLLAMA_PORT],
  ["http://h:70000", OLLAMA_PORT],
  ["http://u:secret-pw-9@h:0", OLLAMA_PORT],
])("ollama base url %p is refused", (value, message) => {
  const error = caught(() => splitOllamaBaseUrl(value));
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toBe(message);
  if (typeof value === "string") expect(error.message).not.toContain(value);
  expect(error.message).not.toContain("secret-pw-9");
});

describe("edge cases", () => {
  test("azureResourceEndpoint strips /openai/v1, /openai and trailing slashes", () => {
    expect(azureResourceEndpoint(AZURE_V1)).toBe("https://res.openai.azure.com");
    expect(azureResourceEndpoint("https://res.openai.azure.com/openai")).toBe("https://res.openai.azure.com");
    expect(azureResourceEndpoint("https://res.openai.azure.com//openai/v1//")).toBe("https://res.openai.azure.com");
    expect(azureResourceEndpoint(AZURE_RESOURCE)).toBe("https://res.openai.azure.com");
    // Only one suffix is stripped.
    expect(azureResourceEndpoint("https://res.example.com/openai/openai/v1")).toBe("https://res.example.com/openai");
    expect(azureResourceEndpoint("https://res.example.com/v1")).toBe("https://res.example.com/v1");
  });
});

describe("an Azure base_url and the resource the environment's key belongs to", () => {
  test.each([
    ["a missing slash", "https://r.openai.azure.com/", "https://r.openai.azure.com"],
    ["Azure's suffix", "https://r.openai.azure.com/", "https://r.openai.azure.com/openai/v1"],
    ["the host's case", "https://r.openai.azure.com/", "HTTPS://R.OpenAI.Azure.com/"],
    ["the scheme's own port", "https://r.openai.azure.com/", "https://r.openai.azure.com:443/"],
  ])("are one when they differ only in %s", (_, one, other) => {
    expect([otherAzureResource(one, other), otherAzureResource(other, one)]).toEqual([null, null]);
  });

  test.each([
    ["path on one host", "https://gateway.example.com/team-a", "https://gateway.example.com/team-b"],
    ["path's case", "https://gateway.example.com/team-a", "https://gateway.example.com/Team-A"],
    ["scheme", "https://localhost/", "http://localhost/"],
    ["port", "http://localhost:8001/", "http://localhost:8002/"],
    ["path below it", "https://gateway.example.com/", "https://gateway.example.com/team-a"],
    ["longer path", "https://gateway.example.com/team", "https://gateway.example.com/team-a"],
    ["longer host", "https://r.openai.azure.com", "https://r.openai.azure.com.evil.example"],
    ["host before it", "https://r.openai.azure.com", "https://evil-r.openai.azure.com"],
  ])("are two when one has another %s", (_, one, other) => {
    const refused = "llm_config.base_url names another Azure resource than AZURE_OPENAI_ENDPOINT";
    expect(otherAzureResource(one, other)).toStartWith(refused);
    expect(otherAzureResource(other, one)).toStartWith(refused);
  });
});
