/**
 * The provider key a run reads from its environment authenticates its agents and stays out of every
 * record, and a recorded run whose host passed its key replays but never runs on another one.
 * Provider calls go through the real `chatModelFromConfig` with a recording `send`, and
 * `expectHidden` scans each value as `inspect` shows it and as `plain`'s JSON.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { LoadError } from "../../src/compose/helpers/errors.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { NodeStarted, type RunEvent } from "../../src/events.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { advance, agentCall, runFlow } from "../../src/run.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import {
  chatText,
  chatTool,
  expectHidden,
  inOrder,
  type Reply,
  type Replier,
  recording,
  rejected,
  responsesText,
  type Sent,
  serving,
  textReply,
} from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-api-key-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const SENTINEL = "sk-sentinel-5b2e8d41";

const FLOW = `id: keyed
name: keyed
nodes:
  agent: {kind: agent, prompt: hi}
output: \${agent.output}
`;

const VLLM = { provider: "vllm", model: "served-model" };
const ENVIRONMENT = { method: "api_key", source: "environment", credential_id: null, endpoint: null, store_path: null };

let files = 0;

/** A fresh directory in the file's temp dir. */
function fresh(): string {
  const path = join(dir, String(files++));
  mkdirSync(path);
  return path;
}

/** The file's environment with `vars` set. */
const envWith = (vars: Record<string, string> = {}): Env => hostEnv(dir, vars);
const env = envWith();
const keyed = envWith({ VLLM_API_KEY: SENTINEL });

/** The records of the JSONL log at `path`. */
function records(path: string): { kind: string; payload: Record<string, any> }[] {
  return readFileSync(path, "utf8")
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line));
}

/** The effective LLM configs the log at `path` records at the run's start. */
const effective = (path: string): Record<string, any> => records(path)[0]!.payload["effective_llm_by_static_path"];

/** The `authorization` header of each request. */
const auth = (requests: Sent[]) => requests.map((request) => request.headers.get("authorization"));

/** Throw when the agent starts, as a host stopping before the model call. */
function stopBeforeModel(event: RunEvent): void {
  if (event instanceof NodeStarted && event.nodeId === "agent") throw new Error("host stopped before model");
}

/** Leave at `path` the log of a run of `FLOW` the host stopped before the model call. */
async function interruptedRun(path: string, llmConfig: Record<string, unknown> = VLLM, runEnv: Env = keyed): Promise<void> {
  const flow = await loadFlow(FLOW, { env: runEnv });
  const error = await rejected(runFlow(flow, {}, { log: path, onEvent: stopBeforeModel, llmConfig, env: runEnv }));
  expect((error as Error).message).toContain("host stopped");
}

test.each([
  ["vllm", VLLM, "VLLM_API_KEY", chatText("ok"), ENVIRONMENT],
  [
    "openai",
    { provider: "openai", model: "gpt-5.5" },
    "OPENAI_API_KEY",
    responsesText("ok"),
    { ...ENVIRONMENT, credential_id: expect.stringMatching(/^[0-9a-f]{64}$/), endpoint: "https://api.openai.com/v1" },
  ],
] as const)("%s run sends the key and records none of it", async (_provider, llmConfig, variable, reply, connection) => {
  const events: RunEvent[] = [];
  const path = join(fresh(), "run.jsonl");
  const runEnv = envWith({ [variable]: SENTINEL });
  const models = recording(runEnv, reply);
  const result = await runFlow(await loadFlow(FLOW, { env: runEnv }), {}, {
    log: path,
    onEvent: (event) => void events.push(event),
    llmConfig,
    models,
    env: runEnv,
  });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(auth(models.requests)).toEqual([`Bearer ${SENTINEL}`]);
  // The connection says where the key came from, and for OpenAI which one, hashed.
  expect(effective(path)).toEqual({ agent: { ...llmConfig, _connection: connection } });
  expectHidden(path, [events, result], [SENTINEL]);
});

test("resume reads the key again and records none of it", async () => {
  const events: RunEvent[] = [];
  const path = join(fresh(), "run.jsonl");
  await interruptedRun(path);
  const models = recording(keyed, chatText("ok"));
  const result = await advance({ log: path, onEvent: (event) => void events.push(event), models, env: keyed });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(auth(models.requests)).toEqual([`Bearer ${SENTINEL}`]);
  expectHidden(path, [events, result], [SENTINEL]);
});

test("a finished run replays without its key", async () => {
  const path = join(fresh(), "run.jsonl");
  const first = await runFlow(await loadFlow(FLOW, { env: keyed }), {}, {
    log: path,
    llmConfig: VLLM,
    models: recording(keyed, chatText("ok")),
    env: keyed,
  });
  expect(first.status, first.failure?.message).toBe("succeeded");
  const before = readFileSync(path);
  const replayed = await advance({ log: path, env });
  expect([replayed.status, replayed.output]).toEqual(["succeeded", first.output]);
  expect(readFileSync(path)).toEqual(before);
});

test("an invalid host layer fails before the run", async () => {
  const events: RunEvent[] = [];
  const path = join(fresh(), "run.jsonl");
  const error = (await rejected(
    runFlow(await loadFlow(FLOW, { env: keyed }), {}, {
      log: path,
      onEvent: (event) => void events.push(event),
      llmConfig: { ...VLLM, vllm: { temperature: "hot" } },
      env: keyed,
    }),
  )) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("temperature");
  expect(events).toEqual([]);
  expect(existsSync(path)).toBe(false);
});

test("the host layer's provider and model reach a child flow's agents, not one that sets its own or opts out", async () => {
  const flow = await loadFlow(
    `id: two
name: two
defs:
  body:
    nodes:
      nested: {kind: agent, prompt: hi, llm_config: {model: nested-model}}
    output: \${nested.output}
nodes:
  inherits: {kind: agent, prompt: hi}
  child: {kind: call, call: body, depends_on: [inherits]}
  other:
    kind: agent
    prompt: hi
    depends_on: [inherits]
    llm_config: {provider: anthropic, model: claude-sonnet-4-5}
  optout:
    kind: agent
    prompt: hi
    depends_on: [other]
    llm_config: {inherit: false, provider: vllm, model: other-model}
output: \${optout.output}
`,
    { env },
  );
  const models = serving(new ScriptedModel(Array.from({ length: 4 }, () => textReply("ok"))), keyed);
  const path = join(fresh(), "run.jsonl");
  const result = await runFlow(flow, {}, { log: path, llmConfig: VLLM, models, env: keyed });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(models.configs.map((config) => [config["provider"], config["model"]])).toEqual([
    ["vllm", "served-model"],
    ["anthropic", "claude-sonnet-4-5"],
    ["vllm", "nested-model"],
    ["vllm", "other-model"],
  ]);
  for (const config of Object.values(effective(path))) expect(config["_connection"]).toEqual(ENVIRONMENT);
});

test("authored key is rejected without echoing it", async () => {
  const nodeLevel = FLOW.replace("prompt: hi}", `prompt: hi, llm_config: {api_key: ${SENTINEL}}}`);
  const flowLevel = FLOW.replace("nodes:", `llm_config: {api_key: ${SENTINEL}}\nnodes:`);
  const defLevel = `id: d
name: d
defs:
  body:
    llm_config: {api_key: ${SENTINEL}}
    nodes:
      nested: {kind: agent, prompt: hi}
    output: \${nested.output}
nodes:
  child: {kind: call, call: body}
output: \${child.output}
`;
  for (const source of [nodeLevel, flowLevel, defLevel]) {
    const error = (await rejected(loadFlow(source, { env }))) as Error;
    expect(error).toBeInstanceOf(LoadError);
    expect(error.message).toContain("api_key");
    expect(error.message).not.toContain(SENTINEL);
  }
});

test("host key marker is not an authored option", async () => {
  let error = (await rejected(
    runFlow(await loadFlow(FLOW, { env }), {}, { llmConfig: { provider: "vllm", model: "m", _host_key: true }, env }),
  )) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("_host_key");
  error = (await rejected(loadFlow(FLOW.replace("nodes:", "llm_config: {_host_key: true}\nnodes:"), { env }))) as Error;
  expect(error).toBeInstanceOf(LoadError);
  expect(error.message).toContain("_host_key");
});

const MAP_FLOW = `id: fan
name: fan
input:
  values: !list(str)
defs:
  body:
    input:
      value: !str
    nodes:
      inner:
        kind: agent
        input:
          value: \${input.value}
        prompt: \${value}
    output: \${inner.output}
nodes:
  fan:
    kind: map
    call: body
    over: \${input.values}
    input:
      value: \${item}
output: \${fan.output}
`;

const LOOP_FLOW = `id: turns
name: turns
defs:
  body:
    input:
      text: !str
    nodes:
      inner:
        kind: agent
        input:
          text: \${input.text}
        output:
          text: !str
        prompt: \${text}
    output: \${inner.output}
nodes:
  turns:
    kind: loop
    call: body
    input:
      text: start
    times: 2
output: \${turns.output.text}
`;

const GROWN: [string, string, Record<string, unknown>][] = [
  ["map", MAP_FLOW, { values: ["a", "b"] }],
  ["loop", LOOP_FLOW, {}],
];

/** Answer record-schema requests with a call to their first tool and others with `replies` in order. */
function recordCalls(...replies: Reply[]): Replier {
  const texts = inOrder(...(replies.length > 0 ? replies : [chatText("ok")]));
  let text = 0;
  return (sent) => {
    const tools = sent.body["tools"] as { function: { name: string } }[] | undefined;
    if (tools === undefined) return texts(sent, ++text);
    return chatTool(tools[0]!.function.name, JSON.stringify({ text: "ok" }));
  };
}

/** Throw when an AGENT inside a grown body starts. */
function stopInGrownBody(event: RunEvent): void {
  if (event instanceof NodeStarted && event.nodeId.includes("inner")) throw new Error("host stopped inside a grown body");
}

describe("grown agents resume with the key and record none of it", () => {
  test.each(GROWN)("%s", async (_kind, source, inputs) => {
    const events: RunEvent[] = [];
    const path = join(fresh(), "run.jsonl");
    const error = await rejected(
      runFlow(await loadFlow(source, { env: keyed }), inputs, { log: path, onEvent: stopInGrownBody, llmConfig: VLLM, env: keyed }),
    );
    expect((error as Error).message).toContain("grown body");
    const models = recording(keyed, recordCalls());
    const result = await advance({ log: path, onEvent: (event) => void events.push(event), models, env: keyed });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests).toHaveLength(2);
    expect(new Set(auth(models.requests))).toEqual(new Set([`Bearer ${SENTINEL}`]));
    expectHidden(path, [events, result], [SENTINEL]);
  });
});

// ---- runs recorded when a host could still pass its key ----

const HEADER_NAMES = { _header_names: ["X-Gateway"], _host_key: true };
/** What each agent recorded beside its provider and model when its key came from the host. */
const HOST_KEYED: [string, Record<string, unknown>, Record<string, string>, Record<string, unknown>][] = [
  ["vllm", VLLM, { VLLM_API_KEY: SENTINEL }, { base_url: "https://gateway.example.com/v1", _host_key: true }],
  [
    "openai",
    { provider: "openai", model: "gpt-5.5" },
    { OPENAI_API_KEY: SENTINEL },
    {
      organization: "org-abc",
      project: "proj-abc",
      ...HEADER_NAMES,
      _connection: { ...ENVIRONMENT, source: "host", endpoint: "https://api.openai.com/v1" },
    },
  ],
];
const HOST_KEY_RUN = "this run used a provider key its host passed (llm_config.api_key), which yian no longer takes; start a new run";

/** Apply `change` to the `RunStarted` payload of the log at `path`. */
function rewriteStart(path: string, change: (payload: Record<string, any>) => void): void {
  const [first, ...rest] = readFileSync(path, "utf8").split("\n");
  const start = JSON.parse(first!);
  change(start.payload);
  writeFileSync(path, [JSON.stringify(start), ...rest].join("\n"));
}

describe("a recorded run whose host passed its key", () => {
  test.each(HOST_KEYED)("finished, it replays (%s)", async (_provider, llmConfig, vars, recorded) => {
    const path = join(fresh(), "run.jsonl");
    const runEnv = envWith(vars);
    const models = serving(new ScriptedModel([textReply("ok")]), runEnv);
    const first = await runFlow(await loadFlow(FLOW, { env: runEnv }), {}, { log: path, llmConfig, models, env: runEnv });
    expect(first.status, first.failure?.message).toBe("succeeded");
    rewriteStart(path, (payload) => void (payload["effective_llm_by_static_path"] = { agent: { ...llmConfig, ...recorded } }));
    const before = readFileSync(path);
    const replayed = await advance({ log: path, env });
    expect([replayed.status, replayed.output]).toEqual(["succeeded", first.output]);
    expect(readFileSync(path)).toEqual(before);
    const view = await agentCall(path, { nodeId: "agent", n: 1 }, { env });
    expect(view.request!.params).toMatchObject(llmConfig);
    expect(Object.keys(view.request!.params).filter((name) => name.startsWith("_"))).toEqual([]);
  });

  test.each(HOST_KEYED)("unfinished, it never runs on another key (%s)", async (_provider, llmConfig, vars, recorded) => {
    const path = join(fresh(), "run.jsonl");
    const runEnv = envWith(vars);
    await interruptedRun(path, llmConfig, runEnv);
    rewriteStart(path, (payload) => void (payload["effective_llm_by_static_path"] = { agent: { ...llmConfig, ...recorded } }));
    const before = readFileSync(path);
    const models = serving(new ScriptedModel([textReply("ok")]), runEnv);
    const error = (await rejected(advance({ log: path, models, env: runEnv }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toBe(`Agent 'agent': ${HOST_KEY_RUN}`);
    expect(models.configs).toEqual([]);
    expect(readFileSync(path)).toEqual(before);
  });

  test("nor when only an agent that hasn't started could use it", async () => {
    const path = join(fresh(), "run.jsonl");
    // The call-time agent's provider comes from a node that runs before it.
    const source = `id: later
name: later
nodes:
  pick: {kind: code, output: !str, code: "return 'vllm'"}
  agent: {kind: agent, prompt: hi, llm_config: {provider: "\${pick.output}", model: served-model}}
output: \${agent.output}
`;
    const stopped = await rejected(
      runFlow(await loadFlow(source, { env: keyed }), {}, {
        log: path,
        onEvent: (event) => {
          if (event instanceof NodeStarted && event.nodeId === "pick") throw new Error("host stopped");
        },
        env: keyed,
      }),
    );
    expect((stopped as Error).message).toContain("host stopped");
    rewriteStart(path, (payload) => {
      expect(payload["call_time_llm"]["selection"]["host"]).toBeNull();
      payload["call_time_llm"]["selection"]["host"] = { provider: "vllm" };
    });
    const before = readFileSync(path);
    const models = serving(new ScriptedModel([textReply("ok")]), keyed);
    const error = (await rejected(advance({ log: path, models, env: keyed }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toBe(HOST_KEY_RUN);
    expect(models.configs).toEqual([]);
    expect(readFileSync(path)).toEqual(before);
  });
});
