/**
 * A run keeps the connections it bound: a resume uses the recorded ones. One that is gone or changed
 * stops it, which the log records, and a store that can't be read stops it unrecorded, until the host
 * puts that right.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { ModelCallFinished, ModelCallStarted, NodeFailed, type RunEvent } from "../../src/events.ts";
import { ConnectionFault, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { StorageError } from "../../src/llm_clients/auth/store.ts";
import { chatModelFromConfig, type ModelAccess } from "../../src/llm_clients/factory.ts";
import type { Send } from "../../src/platform.ts";
import { advance, inspectRun, runFlow, type RunFlowOptions } from "../../src/run.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import {
  anthropicText,
  chatText,
  inOrder,
  ollamaText,
  type Replier,
  recording,
  rejected,
  responsesText,
  type Sent,
  toolReply,
  withFetch,
} from "../helpers/run_state_fixtures.ts";
import { seedLogin } from "../helpers/seed_login.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-provider-connection-recovery-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let files = 0;

/** A fresh environment with its own credential store at `auth` and `vars` set, and a log path. */
function fresh(vars: Record<string, string> = {}): { env: Env; auth: string; path: string } {
  const root = join(dir, String(files++));
  // The credential store refuses a directory others can read.
  mkdirSync(root, { mode: 0o700 });
  return { env: hostEnv(root, vars), auth: join(root, "auth.json"), path: join(root, "run.jsonl") };
}

/** The flow whose one agent calls `provider`'s `model`. */
const flowOf = (env: Env, provider: string, model: string) =>
  loadFlow(
    "id: pinned\nname: pinned\nnodes:\n" +
      `  agent: {kind: agent, prompt: hi, llm_config: {provider: ${provider}, model: ${model}}}\n` +
      "output: ${agent.output}\n",
    { env },
  );

/** Answer `texts` in call order, repeating the last, each in the stream its URL's provider speaks. */
function answers(...texts: string[]): Replier {
  return (sent, count) => {
    const text = texts[Math.min(count, texts.length) - 1]!;
    const path = new URL(sent.url).pathname;
    if (path.endsWith("/messages")) return anthropicText(text);
    if (path.endsWith("/api/chat")) return ollamaText(text);
    return path.endsWith("/responses") ? responsesText(text) : chatText(text);
  };
}

/** The key a request sent: Anthropic's `x-api-key`, else the bearer token. */
const keyOf = (sent: Sent) => sent.headers.get("x-api-key") ?? sent.headers.get("authorization")?.replace(/^Bearer /, "");

/** Throw as the first model call goes out, once its start bound its connection. */
function stopBeforeModel(event: RunEvent): void {
  if (event instanceof ModelCallStarted) throw new Error("host stopped before model");
}

/** Run `flow` to a log at `path` and expect the host to stop it before its model call is recorded. */
async function interrupt(flow: ComposedFlow, path: string, options: RunFlowOptions): Promise<void> {
  const error = await rejected(runFlow(flow, {}, { log: path, onEvent: stopBeforeModel, ...options }));
  expect((error as Error).message).toContain("host stopped");
}

/** The records in the log at `path`. */
const records = (path: string): { kind: string; payload: Record<string, any> }[] =>
  readFileSync(path, "utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line));

/** The connection the last start in the log at `path` recorded. */
const recorded = (path: string): Record<string, any> =>
  records(path).findLast(({ payload }) => payload["step"]?.kind === "llm_config")!.payload["step"].effective_llm_config._connection;

/** The kinds of the records in the log at `path`. */
const kindsOf = (path: string): string[] => records(path).map((record) => record.kind);

/** The kinds of the steps in the log at `path`. */
const stepsOf = (path: string): string[] =>
  records(path).flatMap(({ kind, payload }) => (kind === "node_step" ? [payload.step.kind] : []));

test("a run records its connection's id, and resumes on it after its key was rotated", async () => {
  const { env, path } = fresh();
  const login = { provider: "anthropic", model: "claude-x", endpoint: "https://gw.example" };
  const id = await seedLogin(env, { ...login, key: "old-key" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env, models: recording(env, answers("ok")) });
  expect(recorded(path)).toEqual({
    name: "anthropic",
    id,
    provider: "anthropic",
    method: "api_key",
    endpoint: "https://gw.example",
    organization: null,
    project: null,
    header_names: [],
  });

  expect(await seedLogin(env, { ...login, key: "new-key" })).toBe(id);
  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.requests.map((sent) => [sent.url, keyOf(sent)])).toEqual([["https://gw.example/v1/messages", "new-key"]]);
  for (const key of ["old-key", "new-key"]) expect(readFileSync(path, "utf8")).not.toContain(key);
});

test.each([
  ["anthropic", "claude-x"],
  ["openai", "gpt-x"],
])("a failed %s call never shows the key it sent, though the saved one was rotated meanwhile", async (provider, model) => {
  const { env, path } = fresh();
  const login = { provider, model };
  const id = await seedLogin(env, { ...login, key: "sk-sent-0a1b2c3d", headers: { "X-Gateway": "gw-sent-4e5f6a7b" } });
  const models = recording(env, answers("unused"));
  const send: Send = async (_url, init) => {
    const sent = new Headers(init.headers);
    const rotated = { key: "sk-rotated-8c9d0e1f", headers: { "X-Gateway": "gw-rotated-2a3b4c5d" } };
    expect(await seedLogin(env, { ...login, ...rotated })).toBe(id);
    const echoed = `refused ${[...sent].map(([name, value]) => `${name}: ${value}`).join("; ")}`;
    return new Response(JSON.stringify({ error: { message: echoed } }), { status: 401 });
  };
  const createModel: ModelAccess["createModel"] = (config, options) =>
    chatModelFromConfig(config, { env, send, ...options });
  const result = await runFlow(await flowOf(env, provider, model), {}, { log: path, models: { ...models, createModel }, env });
  expect(result.status).toBe("failed");
  expect(result.failure!.message).toContain("x-gateway: [REDACTED]");
  expect(result.failure!.message + readFileSync(path, "utf8")).not.toMatch(/sk-sent|gw-sent|rotated/);
});

test("a run never resumes on another connection: one saved since for another endpoint, or with its endpoint edited", async () => {
  const login = { provider: "anthropic", key: "new-key", model: "claude-x" };
  /** Start a run, change what it finds on resume, and expect that to stop the resume. */
  const stopped = async (change: (at: { env: Env; auth: string }) => unknown) => {
    const at = fresh();
    await seedLogin(at.env, { ...login, key: "old-key" });
    const models = recording(at.env, answers("ok"));
    await interrupt(await flowOf(at.env, "anthropic", "claude-x"), at.path, { env: at.env, models });
    await change(at);
    const sent = models.requests.length;
    const error = (await rejected(advance({ log: at.path, models, env: at.env }))) as Error;
    expect(error).toBeInstanceOf(ConnectionFault);
    expect(error.message).toBe(
      "connection 'anthropic' this run uses changed since the run bound it; restore it, or rebind it: " +
        'advance({ rebind: { anthropic: "<connection>" } })',
    );
    expect(models.requests).toHaveLength(sent);
    expect(kindsOf(at.path)).not.toContain("node_failed");
    expect(readFileSync(at.path, "utf8")).not.toContain("-key");
  };
  await stopped(({ env }) => seedLogin(env, { ...login, endpoint: "https://gw.example" }));
  // By hand, the file can give the recorded id another endpoint.
  await stopped(({ auth }) => writeFileSync(auth, readFileSync(auth, "utf8").replace("https://api.anthropic.com", "https://gw.example")));
});

test("a run on a saved Azure login needs no AZURE_OPENAI_ENDPOINT", async () => {
  const { env, path } = fresh({ OPENAI_API_VERSION: "2024-10-21" });
  await seedLogin(env, { provider: "azure", key: "saved-key", model: "dep", endpoint: "https://r.openai.azure.com/" });
  await withFetch(answers("ok"), async (requests) => {
    const result = await runFlow(await flowOf(env, "azure", "dep"), {}, { log: path, env });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(requests.map(({ url, headers }) => [new URL(url).host, headers.get("api-key")])).toEqual([
      ["r.openai.azure.com", "saved-key"],
    ]);
  });
});

test("environment connection never switches to a later login", async () => {
  const { env, path } = fresh({ ANTHROPIC_API_KEY: "env-key" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env, models: recording(env, answers("ok")) });
  expect(recorded(path)["name"]).toBe("env:ANTHROPIC_API_KEY");

  await seedLogin(env, { provider: "anthropic", key: "later-key", model: "claude-x" });
  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.requests.length).toBeGreaterThan(0);
  expect(models.requests.map(keyOf)).toEqual(models.requests.map(() => "env-key"));
});

describe("a run whose connection goes stops, and goes on once it is back", () => {
  const TWO_AGENTS = `id: two
name: two
nodes:
  first: {kind: agent, prompt: hi, llm_config: {connection: anthropic, model: claude-x}}
  second:
    kind: agent
    prompt: \${said}
    input: {said: "\${first.output}"}
    llm_config: {connection: anthropic, model: claude-x}
output: \${second.output}
`;
  /** Give the connection in the store at `auth` another id, as saving another login under its name does. */
  const replace = (auth: string) => {
    const text = readFileSync(auth, "utf8");
    expect(text).toMatch(/c_[0-9a-f]{32}/);
    writeFileSync(auth, text.replaceAll(/c_[0-9a-f]{32}/g, `c_${"0".repeat(32)}`), { mode: 0o600 });
  };
  const GONE =
    "connection 'anthropic' this run uses is gone; add it back with `yian connection add anthropic --provider anthropic`, " +
    'or rebind it: advance({ rebind: { anthropic: "<connection>" } })';

  test.each<[string, (auth: string) => void, string | null]>([
    ["is gone", (auth) => rmSync(auth), "provider.connection_missing"],
    ["is another one", replace, "provider.connection_changed"],
    ["can't be read", (auth) => writeFileSync(auth, "not json", { mode: 0o600 }), null],
  ])("the one a later agent needs %s", async (_, change, code) => {
    const { env, auth, path } = fresh();
    await seedLogin(env, { provider: "anthropic", key: "saved-key", model: "claude-x" });
    const saved = readFileSync(auth);
    const models = recording(env, (sent, count) => {
      if (count === 1) change(auth);
      return answers("one", "two")(sent, count);
    });
    const events: RunEvent[] = [];
    const onEvent = (event: RunEvent) => void events.push(event);
    const flow = await loadFlow(TWO_AGENTS, { env });
    const error = (await rejected(runFlow(flow, {}, { log: path, models, env, onEvent }))) as Error;
    if (code === null) {
      expect(error).toBeInstanceOf(StorageError);
      expect(error.message).toContain(auth);
    } else {
      expect(error).toBeInstanceOf(ConnectionFault);
      expect(error).toMatchObject({ code, provider: "anthropic" });
      if (code === "provider.connection_missing") expect(error.message).toBe(GONE);
    }
    expect(events.filter((event) => event instanceof NodeFailed)).toEqual([]);
    expect(models.requests).toHaveLength(1);

    // The log says which connection stopped it, or that the start was cut short, and never where
    // the store is.
    expect(kindsOf(path)).not.toContain("node_failed");
    expect(readFileSync(path, "utf8")).not.toContain(auth);
    expect(inspectRun(path)).toMatchObject(
      code === null
        ? { status: "crashed", stop: null }
        : { status: "stopped", stop: { reason: "connection", connection: "anthropic", code } },
    );

    // Resumed too early it stops the same way, however often.
    for (let i = 0; i < 4; i++) {
      expect(((await rejected(advance({ log: path, models, env }))) as Error).message).toBe(error.message);
    }
    writeFileSync(auth, saved, { mode: 0o600 });
    const result = await advance({ log: path, models, env });
    expect([result.status, result.output]).toEqual(["succeeded", "two"]);
    expect(models.requests.map(keyOf)).toEqual(["saved-key", "saved-key"]);
  });

  const LOOP = `id: loop
name: loop
nodes:
  agent: {kind: agent, prompt: hi, tools: [act], llm_config: {provider: openai, model: gpt-x}}
output: \${agent.output}
`;
  /** The `act` tool, which runs `act` and counts its calls. */
  const acting = (act: () => unknown) => {
    const calls = { count: 0 };
    const tool = new FunctionTool({
      name: "act",
      description: "Act.",
      parametersJsonSchema: { type: "object", properties: {} },
      execute: async () => {
        calls.count++;
        await act();
        return "acted";
      },
    });
    return { tools: { act: tool }, calls };
  };

  test.each<[string, (auth: string) => void, typeof ConnectionFault | typeof StorageError]>([
    ["is gone", (auth) => rmSync(auth), ConnectionFault],
    ["can't be read", (auth) => writeFileSync(auth, "not json", { mode: 0o600 }), StorageError],
  ])("a subscription that %s at a later request of the loop", async (_, change, fault) => {
    const { env, auth, path } = fresh();
    const tokens = { accessToken: "at-1", refreshToken: "rt-1", expiresAt: 4102444800, accountId: "acct" };
    await seedLogin(env, { provider: "openai", tokens, model: "gpt-x" });
    const saved = readFileSync(auth);
    const { tools, calls } = acting(() => change(auth));
    const models = recording(env, inOrder(toolReply("act", "{}"), responsesText("done")));
    const flow = await loadFlow(LOOP, { env });
    const events: RunEvent[] = [];
    const onEvent = (event: RunEvent) => void events.push(event);
    expect(await rejected(runFlow(flow, {}, { log: path, tools, models, env, onEvent }))).toBeInstanceOf(fault);
    expect(models.requests).toHaveLength(1);
    expect(stepsOf(path)).toEqual(["llm_config", "model_call", "tool_result"]);
    expect(events.filter((event) => event instanceof ModelCallFinished && event.error !== null)).toEqual([]);

    expect(await rejected(advance({ log: path, tools, models, env }))).toBeInstanceOf(fault);
    writeFileSync(auth, saved, { mode: 0o600 });
    const result = await advance({ log: path, tools, models, env });
    expect([result.status, result.output]).toEqual(["succeeded", "done"]);
    // What was recorded is replayed: neither the first request nor the tool runs again.
    expect([models.requests.length, calls.count]).toEqual([2, 1]);
    // The start that found it gone recorded nothing.
    expect(stepsOf(path)).toEqual(["llm_config", "model_call", "tool_result", "llm_config", "model_call"]);
  });

  test.each(["rotated", "removed"])("but an API key %s while a tool runs stops nothing: the start keeps the key it read", async (how) => {
    const { env, path } = fresh();
    const login = { provider: "openai", model: "gpt-x" };
    await seedLogin(env, { ...login, key: "old-key" });
    const store = new ConnectionStore(null, { env });
    const { tools } = acting(() => (how === "rotated" ? seedLogin(env, { ...login, key: "new-key" }) : store.remove("openai")));
    const models = recording(env, inOrder(toolReply("act", "{}"), responsesText("done")));
    const result = await runFlow(await loadFlow(LOOP, { env }), {}, { log: path, tools, models, env });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map(keyOf)).toEqual(["old-key", "old-key"]);
  });
});

test("a keyless run stays on the environment's server, whatever is saved since", async () => {
  const { env, path } = fresh({ OLLAMA_BASE_URL: "http://user:pw-7d1e@localhost:11434" });
  const flow = await flowOf(env, "ollama", "llama3");
  const models = recording(env, answers("ok"));
  await interrupt(flow, path, { env, models });
  expect(recorded(path)).toMatchObject({ name: "env:OLLAMA_BASE_URL", method: "none", endpoint: "http://localhost:11434" });
  expect(readFileSync(path, "utf8")).not.toContain("pw-7d1e");

  await seedLogin(env, { provider: "ollama", model: "llama3", endpoint: "http://gpu-box:11434" });
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.requests.map(({ url }) => new URL(url).origin)).toEqual(models.requests.map(() => "http://localhost:11434"));
});

const SAVED_HEADER = "saved-gw-51ad0e";

test("saved settings are recorded by name and sent on resume", async () => {
  const { env, path } = fresh();
  await seedLogin(env, {
    provider: "openai",
    key: "sk-saved",
    headers: { "X-Gateway": SAVED_HEADER },
    model: "gpt-x",
    organization: "org-saved",
    project: "proj-saved",
  });
  const flow = await flowOf(env, "openai", "gpt-x");
  await interrupt(flow, path, { env, models: recording(env, answers("ok")) });
  expect(recorded(path)).toMatchObject({
    organization: "org-saved",
    project: "proj-saved",
    header_names: ["X-Gateway"],
  });
  expect(readFileSync(path, "utf8")).not.toContain(SAVED_HEADER);
  expect(readFileSync(path, "utf8")).not.toContain("sk-saved");

  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.requests).toHaveLength(1);
  const { url, headers } = models.requests[0]!;
  expect(new URL(url).host).toBe("api.openai.com");
  expect(keyOf(models.requests[0]!)).toBe("sk-saved");
  expect(["OpenAI-Organization", "OpenAI-Project", "X-Gateway"].map((name) => headers.get(name))).toEqual([
    "org-saved",
    "proj-saved",
    SAVED_HEADER,
  ]);
});
