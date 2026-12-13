/** A resumed run keeps each provider's recorded connection. */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, expect, test } from "bun:test";

import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { NodeStarted, type RunEvent } from "../../src/events.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { chatModelFromConfig, type ModelAccess } from "../../src/llm_clients/factory.ts";
import type { Send } from "../../src/platform.ts";
import { advance, runFlow, type RunFlowOptions } from "../../src/run.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import {
  anthropicText,
  chatText,
  ollamaText,
  type Replier,
  recording,
  rejected,
  responsesText,
  type Sent,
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

/** Throw when the agent starts, as a host stopping before the model call. */
function stopBeforeModel(event: RunEvent): void {
  if (event instanceof NodeStarted && event.nodeId === "agent") throw new Error("host stopped before model");
}

/** Run `flow` to a log at `path` and expect the host to stop it before the model call. */
async function interrupt(flow: ComposedFlow, path: string, options: RunFlowOptions): Promise<void> {
  const error = await rejected(runFlow(flow, {}, { log: path, onEvent: stopBeforeModel, ...options }));
  expect((error as Error).message).toContain("host stopped");
}

/** Make the store at `auth` fail every read, and expect a fresh run of `flow` to read it and fail. */
async function breakStore(env: Env, auth: string, flow: ComposedFlow): Promise<void> {
  writeFileSync(auth, "not json", { mode: 0o600 });
  const models = recording(env, answers("ok"));
  const error = await rejected(runFlow(flow, {}, { models, env }));
  expect((error as Error).message).toContain(`Credential storage at ${auth} is malformed`);
  // Logging in again reads the same file and fails the same way, so that isn't the advice.
  expect((error as Error).message).not.toContain("start a new run");
}

/** The agent's effective config the log at `path` records at the run's start. */
function recorded(path: string): Record<string, any> {
  return JSON.parse(readFileSync(path, "utf8").split("\n")[0]!).payload["effective_llm_by_static_path"]["agent"];
}

test("a run records its connection's id, and resumes on it after its key was rotated", async () => {
  const { env, auth, path } = fresh();
  const login = { provider: "anthropic", model: "claude-x", endpoint: "https://gw.example" };
  const id = await seedLogin(env, { ...login, key: "old-key" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env });
  expect(recorded(path)["_connection"]).toEqual({
    method: "api_key",
    source: "store",
    credential_id: id,
    endpoint: null,
    store_path: auth,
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
    chatModelFromConfig(config, { env, send, recorded: true, ...options });
  const result = await runFlow(await flowOf(env, provider, model), {}, { log: path, models: { ...models, createModel }, env });
  expect(result.status).toBe("failed");
  expect(result.failure!.message).toContain("x-gateway: [REDACTED]");
  expect(result.failure!.message + readFileSync(path, "utf8")).not.toMatch(/sk-sent|gw-sent|rotated/);
});

test("a run never resumes on another connection: one saved since for another endpoint, or an older yian's login", async () => {
  const login = { provider: "anthropic", key: "new-key", model: "claude-x" };
  const changed = "The saved anthropic connection this run uses changed; restore it to resume this run, or start a new run";
  /** Start a run, change what it finds on resume, and return how the resume failed. */
  const resumed = async (change: (at: { env: Env; auth: string; path: string }) => unknown) => {
    const at = fresh();
    await seedLogin(at.env, { ...login, key: "old-key" });
    await interrupt(await flowOf(at.env, "anthropic", "claude-x"), at.path, { env: at.env });
    await change(at);
    const models = recording(at.env, answers("ok"));
    const result = await advance({ log: at.path, models, env: at.env });
    expect([result.status, models.requests]).toEqual(["failed", []]);
    expect(readFileSync(at.path, "utf8")).not.toContain("-key");
    return result.failure!.message;
  };
  expect(await resumed(({ env }) => seedLogin(env, { ...login, endpoint: "https://gw.example" }))).toContain(changed);

  // An older yian recorded its login's id, which no connection has.
  const older = ({ path }: { path: string }) => {
    const text = readFileSync(path, "utf8");
    expect(text).toMatch(/c_[0-9a-f]{32}/);
    writeFileSync(path, text.replaceAll(/c_[0-9a-f]{32}/g, "a".repeat(32)));
  };
  expect(await resumed(older)).toContain(changed);
  // Its store, if still there, is refused as version 1.
  const versionOne = { version: 1, default_provider: null, providers: {} };
  const message = await resumed((at) => {
    older(at);
    writeFileSync(at.auth, JSON.stringify(versionOne));
  });
  expect(message).toContain("holds version 1 logins, which this yian can't read; remove it with `yian connection remove --all");
});

test("environment connection never switches to a later login", async () => {
  const { env, path } = fresh({ ANTHROPIC_API_KEY: "env-key" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env });
  expect(recorded(path)["_connection"]["source"]).toBe("environment");

  await seedLogin(env, { provider: "anthropic", key: "later-key", model: "claude-x" });
  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.requests.length).toBeGreaterThan(0);
  expect(models.requests.map(keyOf)).toEqual(models.requests.map(() => "env-key"));
});

test("removed login fails cleanly", async () => {
  const { env, path } = fresh();
  await seedLogin(env, { provider: "anthropic", key: "old-key", model: "claude-x" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env });

  await new ConnectionStore(null, { env }).remove("anthropic");
  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status).toBe("failed");
  expect(result.failure!.message).toContain("run `yian connection add anthropic` and start a new run");
  expect(models.requests).toEqual([]);
});

test("ollama resume never reads the snapshot", async () => {
  const { env, auth, path } = fresh();
  const flow = await flowOf(env, "ollama", "llama3");
  await interrupt(flow, path, { env });
  expect("_connection" in recorded(path)).toBe(false);

  await breakStore(env, auth, flow);
  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(new URL(models.requests[0]!.url).pathname).toBe("/api/chat");
});

const SAVED_HEADER = "saved-gw-51ad0e";
const CONNECTION_FIELDS = ["credential_id", "endpoint", "method", "source", "store_path"];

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
  await interrupt(flow, path, { env });
  const connection = recorded(path)["_connection"];
  expect(connection["organization"]).toBe("org-saved");
  expect(connection["project"]).toBe("proj-saved");
  expect(connection["header_names"]).toEqual(["X-Gateway"]);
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

test("a login without settings records and replays the old fields", async () => {
  const { env, path } = fresh();
  await seedLogin(env, { provider: "anthropic", key: "saved-key", model: "claude-x" });
  const flow = await flowOf(env, "anthropic", "claude-x");
  await interrupt(flow, path, { env });
  expect(Object.keys(recorded(path)["_connection"]).sort()).toEqual(CONNECTION_FIELDS);

  const models = recording(env, answers("ok"));
  const result = await advance({ log: path, models, env });

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(keyOf(models.requests[0]!)).toBe("saved-key");
  expect(models.requests[0]!.headers.get("X-Gateway")).toBeNull();
});
