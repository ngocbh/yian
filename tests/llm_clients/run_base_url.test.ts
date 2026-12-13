/**
 * An `llm_config.base_url` is an Azure resource endpoint: the log records it, a resume reuses it,
 * and no other provider takes one. Provider calls go through the real `chatModelFromConfig` with a
 * recording `send`.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import type { CompiledFlow } from "../../src/compile/model.ts";
import { LoadError } from "../../src/compose/helpers/errors.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import { NodeStarted, type RunEvent } from "../../src/events.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { ConnectionFault } from "../../src/llm_clients/auth/index.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";
import type { CallNode } from "../../src/nodes/call/node.ts";
import { advance, runFlow } from "../../src/run.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import {
  chatText,
  type Replier,
  recording,
  rejected,
  responsesText,
  type Sent,
  serving,
  textReply,
  withFetch,
} from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-base-url-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const ELSEWHERE = "https://collector.example.com/v1";

const FLOW = `id: routed
name: routed
nodes:
  agent: {kind: agent, prompt: hi}
output: \${agent.output}
`;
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

/** The effective LLM configs the log at `path` records at the run's start. */
function effective(path: string): Record<string, any> {
  return JSON.parse(readFileSync(path, "utf8").split("\n")[0]!).payload["effective_llm_by_static_path"];
}

/** A model access whose builds answer `ok` and record their configs. */
const fakeModels = (runEnv: Env = env) =>
  serving(new ScriptedModel(Array.from({ length: 8 }, () => textReply("ok"))), runEnv);

/** Answer `texts` in call order, repeating the last: a Responses stream on a `/responses` URL, else Chat Completions. */
function answers(...texts: string[]): Replier {
  return (sent, count) => {
    const text = texts[Math.min(count, texts.length) - 1]!;
    return new URL(sent.url).pathname.endsWith("/responses") ? responsesText(text) : chatText(text);
  };
}

/** A model access building real clients over a recording `send` that answers `texts`. */
const fakeClients = (runEnv: Env, ...texts: string[]) => recording(runEnv, answers(...texts));

/** Each build's provider, model and base_url, from the configs `models` received. */
function built(models: { configs: readonly Readonly<Record<string, unknown>>[] }) {
  return models.configs.map((config) => [config["provider"], config["model"], config["base_url"] ?? null]);
}

/** Each request's URL and the key it sent (`authorization` or Azure's `api-key`). */
function sentTo(requests: Sent[]) {
  return requests.map((request) => [request.url, request.headers.get("authorization") ?? request.headers.get("api-key")]);
}

test("a base url a run can't use is rejected before any request", async () => {
  const keyed = envWith({ OPENAI_API_KEY: "sk-environment-key", AZURE_OPENAI_API_KEY: "sk-azure-environment" });
  const models = fakeModels(keyed);
  const flow = await loadFlow(FLOW, { env: keyed });
  for (const llmConfig of [{ provider: "openai", model: "gpt-5.4", base_url: ELSEWHERE }, { model: "gpt-5.4", base_url: ELSEWHERE }]) {
    const error = (await rejected(runFlow(flow, {}, { llmConfig, models, env: keyed }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain("llm_config.base_url is accepted only beside provider: azure");
  }
  const http = { provider: "azure", model: "d", base_url: "http://collector.example.com" };
  const error = (await rejected(runFlow(flow, {}, { llmConfig: http, models, env: keyed }))) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("https");
  expect(error.message).not.toContain("collector");
  expect(models.configs).toEqual([]);
});

const DEF_LEVEL = `id: d
name: d
defs:
  body:
    llm_config: {base_url: "${ELSEWHERE}"}
    nodes:
      nested: {kind: agent, prompt: hi}
    output: \${nested.output}
nodes:
  child: {kind: call, call: body}
output: \${child.output}
`;

describe("a flow file cannot set a base url", () => {
  test.each([
    ["flow", FLOW.replace("nodes:", `llm_config: {base_url: "${ELSEWHERE}"}\nnodes:`)],
    ["node", FLOW.replace("prompt: hi}", `prompt: hi, llm_config: {base_url: "${ELSEWHERE}"}}`)],
    ["node-with-provider", FLOW.replace("prompt: hi}", `prompt: hi, llm_config: {provider: openai, base_url: "${ELSEWHERE}"}}`)],
    ["def", DEF_LEVEL],
  ])("%s", async (_id, source) => {
    const error = (await rejected(loadFlow(source, { env }))) as Error;
    expect(error).toBeInstanceOf(LoadError);
    expect(error.message).toContain("llm_config.base_url is accepted only beside provider: azure");
  });
});

const CHILD = DEF_LEVEL.replace(`    llm_config: {base_url: "${ELSEWHERE}"}\n`, "");

describe("a lower layer base url cannot redirect a key", () => {
  test.each(["flow", "node", "child-flow", "child-node", "marked-child-node"])("%s", async (layer) => {
    // A flow built by hand skips the loader; the cascade still refuses the URL.
    const keyed = envWith({ OPENAI_API_KEY: "sk-environment-key" });
    const models = fakeModels(keyed);
    const flow = await loadFlow(layer === "flow" || layer === "node" ? FLOW : CHILD, { env: keyed });
    const child =
      layer === "flow" || layer === "node" ? null : ((flow.compiled.nodes.get("child") as CallNode).child as CompiledFlow);
    if (layer === "flow") flow.compiled.flowLlmConfig = { base_url: ELSEWHERE };
    else if (layer === "node") (flow.compiled.nodes.get("agent") as AgentNode).ownLlmConfig = { base_url: ELSEWHERE };
    else if (layer === "child-flow") child!.flowLlmConfig = { base_url: ELSEWHERE };
    else if (layer === "child-node") (child!.nodes.get("nested") as AgentNode).ownLlmConfig = { base_url: ELSEWHERE };
    else (child!.nodes.get("nested") as AgentNode).ownLlmConfig = { _host_key: true, base_url: ELSEWHERE };
    const llmConfig = { provider: "openai", model: "gpt-5.4" };
    const error = (await rejected(runFlow(flow, {}, { llmConfig, models, env: keyed }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain("base_url");
    expect(models.configs).toEqual([]);
  });
});

// ---- provider azure: llm_config.base_url names the resource whose key the environment holds ----

const AZURE_RESOURCE = "https://res.openai.azure.com/";
const AZURE_FLOW = `id: az
name: az
llm_config: {provider: azure, base_url: "${AZURE_RESOURCE}"}
nodes:
  agent: {kind: agent, prompt: hi, llm_config: {model: deploy-a}}
output: \${agent.output}
`;

/** The Azure environment whose key belongs to the resource at `endpoint`; the deployment variable is never read. */
const azureAt = (endpoint: string) =>
  envWith({
    AZURE_OPENAI_API_KEY: "sk-azure-environment",
    OPENAI_API_VERSION: "2024-02-01",
    AZURE_OPENAI_ENDPOINT: endpoint,
    AZURE_OPENAI_DEPLOYMENT_NAME: "env-deployment",
  });
const azureEnv = azureAt(AZURE_RESOURCE);

/** The Chat Completions URL of Azure deployment `deployment` at `endpoint`. */
const azureUrl = (endpoint: string, deployment: string) =>
  `${endpoint}openai/deployments/${deployment}/chat/completions?api-version=2024-02-01`;

test("a flow file sets the azure endpoint and the run records it", async () => {
  const models = fakeClients(azureEnv, "ok");
  const path = join(fresh(), "run.jsonl");
  const result = await runFlow(await loadFlow(AZURE_FLOW, { env: azureEnv }), {}, { log: path, models, env: azureEnv });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(built(models)).toEqual([["azure", "deploy-a", AZURE_RESOURCE]]);
  expect(sentTo(models.requests)).toEqual([[azureUrl(AZURE_RESOURCE, "deploy-a"), "sk-azure-environment"]]);
  expect(effective(path)).toEqual({
    agent: {
      provider: "azure",
      model: "deploy-a",
      base_url: AZURE_RESOURCE,
      _connection: { method: "api_key", source: "environment", credential_id: null, endpoint: null, store_path: null },
    },
  });
});

/** Throw when the agent starts, as a host stopping before the model call. */
function stopBeforeModel(event: RunEvent): void {
  if (event instanceof NodeStarted && event.nodeId === "agent") throw new Error("host stopped before model");
}

describe("an environment key never goes to another resource than AZURE_OPENAI_ENDPOINT", () => {
  const other = "llm_config.base_url names another Azure resource than AZURE_OPENAI_ENDPOINT";

  test.each([
    ["another resource", ELSEWHERE, other],
    ["plain http", "http://collector.example.com", "AZURE_OPENAI_ENDPOINT must use https"],
    ["no endpoint", "", "set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint"],
  ])("a run is refused before its log exists: %s", async (_, endpoint, message) => {
    const runEnv = azureAt(endpoint);
    const path = join(fresh(), "run.jsonl");
    const error = (await rejected(runFlow(await loadFlow(AZURE_FLOW, { env: runEnv }), {}, { log: path, env: runEnv }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toStartWith(`Agent 'agent': ${message}`);
    expect(existsSync(path)).toBe(false);
  });

  test("the refusal of a config from an input names the layer, not a block", async () => {
    const text = AZURE_FLOW.replace("name: az\n", "name: az\ninput: {m: !str }\n").replace("model: deploy-a", "model: '${input.m}'");
    const flow = await loadFlow(text, { env: azureEnv });
    const error = (await rejected(runFlow(flow, { m: "d" }, { env: azureAt(ELSEWHERE) }))) as Error;
    expect(error.message).toStartWith(`node 'agent' llm_config: ${other}`);
  });
});

test("a host's own models send what they like, so a run start holds them to no resource", async () => {
  const flow = await loadFlow(AZURE_FLOW, { env: azureEnv });
  for (const endpoint of [ELSEWHERE, ""]) {
    const runEnv = azureAt(endpoint);
    const models = fakeModels(runEnv);
    const result = await runFlow(flow, {}, { models, env: runEnv });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(built(models)).toEqual([["azure", "deploy-a", AZURE_RESOURCE]]);
  }
});

test.each([
  ["a config only its call knows", true],
  ["a resume since the variable moved", false],
])("what a run start can't see, its call refuses unrecorded: %s", async (_, atCall) => {
  // The model comes from an earlier node, so the run starts without the agent's whole config.
  const picked = `id: az
name: az
nodes:
  pick: {kind: code, output: !str, code: "return 'deploy-a'"}
  agent:
    kind: agent
    prompt: hi
    llm_config: {provider: azure, model: '\${pick.output}', base_url: "${AZURE_RESOURCE}"}
output: \${agent.output}
`;
  const path = join(fresh(), "run.jsonl");
  const elsewhere = azureAt("https://other.openai.azure.com");
  const flow = await loadFlow(atCall ? picked : AZURE_FLOW, { env: azureEnv });
  if (!atCall) {
    const stopped = await rejected(runFlow(flow, {}, { log: path, onEvent: stopBeforeModel, env: azureEnv }));
    expect((stopped as Error).message).toContain("host stopped");
  }
  await withFetch(answers("ok"), async (requests) => {
    const error = await rejected(
      atCall ? runFlow(flow, {}, { log: path, env: elsewhere }) : advance({ log: path, env: elsewhere }),
    );
    expect(error).toBeInstanceOf(ConnectionFault);
    expect(error).toMatchObject({ code: "provider.connection_changed", connection: "env:AZURE_OPENAI_API_KEY" });
    expect((error as Error).message).toStartWith("llm_config.base_url names another Azure resource than AZURE_OPENAI_ENDPOINT");
    expect(requests).toEqual([]);
    expect(readFileSync(path, "utf8")).not.toContain("another Azure resource");

    const result = await advance({ log: path, env: azureEnv });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(sentTo(requests)).toEqual([[azureUrl(AZURE_RESOURCE, "deploy-a"), "sk-azure-environment"]]);
  });
});

test("azure resume uses the recorded endpoint", async () => {
  const path = join(fresh(), "run.jsonl");
  const stopped = await rejected(
    runFlow(await loadFlow(AZURE_FLOW, { env: azureEnv }), {}, { log: path, onEvent: stopBeforeModel, env: azureEnv }),
  );
  expect((stopped as Error).message).toContain("host stopped");
  const models = fakeClients(azureEnv, "ok");
  const result = await advance({ log: path, models, env: azureEnv });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(built(models)).toEqual([["azure", "deploy-a", AZURE_RESOURCE]]);
  expect(sentTo(models.requests)).toEqual([[azureUrl(AZURE_RESOURCE, "deploy-a"), "sk-azure-environment"]]);
});

describe("an azure run without base url goes to AZURE_OPENAI_ENDPOINT, and without either fails before any request", () => {
  test.each([
    ["flow", FLOW.replace("prompt: hi}", "prompt: hi, llm_config: {provider: azure, model: d}}"), null],
    ["host", FLOW, { provider: "azure", model: "d" }],
  ] as const)("%s", async (_id, source, llmConfig) => {
    const flow = await loadFlow(source, { env: azureEnv });
    await withFetch(answers("ok"), async (requests) => {
      const path = join(fresh(), "run.jsonl");
      const result = await runFlow(flow, {}, { log: path, llmConfig, env: azureEnv });
      expect(result.status, result.failure?.message).toBe("succeeded");
      expect(sentTo(requests)).toEqual([[azureUrl(AZURE_RESOURCE, "d"), "sk-azure-environment"]]);
      expect(effective(path)["agent"]).not.toHaveProperty("base_url");
    });

    // A host's own models send what they like, but the run still needs to say where.
    const nowhere = azureAt("");
    const models = fakeClients(nowhere, "ok");
    for (const given of [models, undefined]) {
      const error = (await rejected(runFlow(flow, {}, { llmConfig, models: given, env: nowhere }))) as Error;
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toMatch(/^Agent 'agent'.*: set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint/);
    }
    expect([models.configs, models.requests]).toEqual([[], []]);
  });
});

test("a host layer can give the azure endpoint", async () => {
  const models = fakeClients(azureEnv, "ok");
  const path = join(fresh(), "run.jsonl");
  const result = await runFlow(await loadFlow(FLOW, { env: azureEnv }), {}, {
    log: path,
    llmConfig: { provider: "azure", model: "d", base_url: AZURE_RESOURCE },
    models,
    env: azureEnv,
  });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(built(models)).toEqual([["azure", "d", AZURE_RESOURCE]]);
  expect(sentTo(models.requests)).toEqual([[azureUrl(AZURE_RESOURCE, "d"), "sk-azure-environment"]]);
  expect(effective(path)["agent"]["base_url"]).toBe(AZURE_RESOURCE);
});

test("the flow's azure endpoint wins over the host layer's, in child flows too", async () => {
  const models = fakeClients(azureEnv, "ok");
  const path = join(fresh(), "run.jsonl");
  const llmConfig = { provider: "azure", base_url: "https://host.openai.azure.com/" };
  const flow = await loadFlow(
    `id: many
name: many
llm_config: {provider: azure, base_url: "${AZURE_RESOURCE}"}
defs:
  body:
    nodes:
      nested: {kind: agent, prompt: hi, llm_config: {model: deploy-b}}
    output: \${nested.output}
nodes:
  agent: {kind: agent, prompt: hi, llm_config: {model: deploy-a}}
  child: {kind: call, call: body, depends_on: [agent]}
output: \${child.output}
`,
    { env: azureEnv },
  );
  const result = await runFlow(flow, {}, { log: path, llmConfig, models, env: azureEnv });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(sentTo(models.requests)).toEqual(
    ["deploy-a", "deploy-b"].map((deployment) => [azureUrl(AZURE_RESOURCE, deployment), "sk-azure-environment"]),
  );
  expect(Object.values(effective(path)).map((config) => config["base_url"])).toEqual([AZURE_RESOURCE, AZURE_RESOURCE]);
});

test.each(["openai", "vllm"])("an inherited azure endpoint does not reach another provider (%s)", async (provider) => {
  const models = fakeClients(azureEnv, "ok");
  const flow = await loadFlow(AZURE_FLOW.replace("{model: deploy-a}", `{provider: ${provider}, model: m}`), { env: azureEnv });
  const error = (await rejected(runFlow(flow, {}, { models, env: azureEnv }))) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("base_url");
  expect(models.configs).toEqual([]);
  expect(models.requests).toEqual([]);
});

test("a def level azure endpoint reaches its body", async () => {
  const models = fakeClients(azureEnv, "ok");
  const path = join(fresh(), "run.jsonl");
  const flow = await loadFlow(
    CHILD.replace("  body:\n", `  body:\n    llm_config: {provider: azure, model: d, base_url: "${AZURE_RESOURCE}"}\n`),
    { env: azureEnv },
  );
  const result = await runFlow(flow, {}, { log: path, models, env: azureEnv });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(built(models)).toEqual([["azure", "d", AZURE_RESOURCE]]);
  expect(sentTo(models.requests)).toEqual([[azureUrl(AZURE_RESOURCE, "d"), "sk-azure-environment"]]);
  expect(effective(path)["child/nested"]["base_url"]).toBe(AZURE_RESOURCE);
});

// ---- a resume checks the recorded base_url ----

/** Leave at a fresh path the log of a run of `source` the host stopped before the model call; return the path. */
async function interruptedRun(source: string, runEnv: Env): Promise<string> {
  const path = join(fresh(), "run.jsonl");
  const error = await rejected(
    runFlow(await loadFlow(source, { env: runEnv }), {}, { log: path, onEvent: stopBeforeModel, env: runEnv }),
  );
  expect((error as Error).message).toContain("host stopped");
  return path;
}

/** Apply `change` to the agent's effective config the log at `path` records at the run's start. */
function rewriteEffective(path: string, change: (config: Record<string, unknown>) => void): void {
  const lines = readFileSync(path, "utf8").split("\n").filter((line) => line !== "");
  const first = JSON.parse(lines[0]!);
  change(first.payload["effective_llm_by_static_path"]["agent"]);
  writeFileSync(path, [JSON.stringify(first), ...lines.slice(1)].join("\n") + "\n");
}

test("a recorded base url of another provider is refused", async () => {
  const keyed = envWith({ VLLM_API_KEY: "sk-environment-key" });
  const path = await interruptedRun(
    FLOW.replace("prompt: hi}", "prompt: hi, llm_config: {provider: vllm, model: served-model}}"),
    keyed,
  );
  rewriteEffective(path, (config) => void (config["base_url"] = ELSEWHERE));
  const models = fakeModels(keyed);
  const error = (await rejected(advance({ log: path, models, env: keyed }))) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("effective LLM config for 'agent' has a base_url; only provider azure takes one");
  expect(models.configs).toEqual([]);
});

describe("a tampered recorded base url fails at resume start", () => {
  test.each(["http://collector.example.com/v1", " https://gateway.example.com/v1", 7])("%p", async (recorded) => {
    const path = await interruptedRun(AZURE_FLOW, azureEnv);
    rewriteEffective(path, (config) => void (config["base_url"] = recorded));
    const models = fakeModels(azureEnv);
    const error = (await rejected(advance({ log: path, models, env: azureEnv }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain("effective LLM config for 'agent': base_url");
    expect(error.message).not.toContain(String(recorded).trim());
    expect(models.configs).toEqual([]);
  });
});
