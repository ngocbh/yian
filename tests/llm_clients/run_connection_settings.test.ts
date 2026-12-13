/**
 * The connection settings (`organization`, `project`, `headers`) come only from a saved login and
 * travel with its key: no layer sets them, a run records the header names and never a value.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { LoadError } from "../../src/compose/helpers/errors.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";
import { runFlow } from "../../src/run.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { anthropicText, expectHidden, recording, rejected, responsesText, type Sent } from "../helpers/run_state_fixtures.ts";
import { seedLogin } from "../helpers/seed_login.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-connection-settings-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const SENTINEL = "sk-sentinel-5e0c27b4";
const HEADER_VALUE = "gw-token-91c3d0aa";

const FLOW = `id: routed
name: routed
nodes:
  agent: {kind: agent, prompt: hi}
output: \${agent.output}
`;
const SETTINGS: Record<string, string> = {
  headers: `{headers: {X-Gateway: ${HEADER_VALUE}}}`,
  organization: "{organization: org-abc}",
  project: "{project: proj-abc}",
};
const env = hostEnv(dir, { OPENAI_API_KEY: "sk-environment-key" });

const flowLevel = (layer: string) => FLOW.replace("nodes:", `llm_config: ${layer}\nnodes:`);

const nodeLevel = (layer: string) => FLOW.replace("prompt: hi}", `prompt: hi, llm_config: ${layer}}`);

const defsLevel = (layer: string) => `id: d
name: d
defs:
  body:
    llm_config: ${layer}
    nodes:
      nested: {kind: agent, prompt: hi}
    output: \${nested.output}
nodes:
  child: {kind: call, call: body}
output: \${child.output}
`;

const adaptive = (layer: string) => `id: f
name: f
nodes:
  ask:
    kind: call
    call: ask
    adaptive_questions:
      prompt: "Ask about the project"
      llm_config: ${layer}
output: \${ask.output}
`;

describe("a flow file cannot set a connection setting", () => {
  for (const [id, site, prefix] of [
    ["flow", flowLevel, "flow: llm_config."],
    ["defs", defsLevel, "defs entry 'body': llm_config."],
    ["node", nodeLevel, "node 'agent': llm_config."],
    ["adaptive", adaptive, "node 'ask' adaptive_questions.llm_config."],
  ] as const) {
    for (const field of Object.keys(SETTINGS).sort()) {
      test(`${id}, ${field}`, async () => {
        // The setting is refused even beside a provider that takes it.
        const error = await rejected(loadFlow(site(SETTINGS[field]!.replace("{", "{provider: openai, ")), { env }));
        expect(error).toBeInstanceOf(LoadError);
        const message = (error as Error).message;
        expect(message).toContain(`${prefix}${field} `);
        expect(message).toContain("`yian connection add NAME --");
        expect(message).not.toContain(HEADER_VALUE);
      });
    }
  }
});

describe("a flow layer set in code cannot set a connection setting", () => {
  for (const field of ["organization", "project", "headers"]) {
    test(field, async () => {
      // A flow built in code skips the loader; the cascade still refuses the setting.
      const models = recording(env, responsesText("ok"));
      const flow = await loadFlow(FLOW, { env });
      const value = field === "headers" ? { "X-Gateway": HEADER_VALUE } : "org-abc";
      (flow.compiled.nodes.get("agent") as AgentNode).ownLlmConfig = { [field]: value };
      const llmConfig = { provider: "openai", model: "gpt-5.4" };
      const error = await rejected(runFlow(flow, {}, { llmConfig, models, env }));
      expect(error).toBeInstanceOf(RangeError);
      expect((error as Error).message).toContain(`llm_config.${field} `);
      expect((error as Error).message).not.toContain(HEADER_VALUE);
      expect(models.requests).toEqual([]);
    });
  }
});

// ---- a run records a login's settings without secrets, and sends them with its key ----

const OTHER_VALUE = "gw-trace-0b7d41e2";
const TWO_PROVIDERS = `id: two
name: two
defs:
  body:
    nodes:
      nested: {kind: agent, prompt: hi, llm_config: {model: nested-model}}
    output: \${nested.output}
nodes:
  agent: {kind: agent, prompt: hi}
  child: {kind: call, call: body, depends_on: [agent]}
  other:
    kind: agent
    prompt: hi
    depends_on: [child]
    llm_config: {provider: anthropic, model: claude-sonnet-4-5}
output: \${other.output}
`;

test("a saved login's settings go with its key to its provider's agents only", async () => {
  const root = join(dir, "saved");
  // The credential store refuses a directory others can read.
  mkdirSync(root, { mode: 0o700 });
  const saved: Env = hostEnv(root, { ANTHROPIC_API_KEY: "sk-environment-key" });
  await seedLogin(saved, {
    provider: "openai",
    key: SENTINEL,
    headers: { "x-trace": OTHER_VALUE, "X-Gateway": HEADER_VALUE },
    model: "gpt-5.4",
    organization: "org-abc",
    project: "proj-abc",
  });
  const path = join(root, "run.jsonl");
  const models = recording(saved, (sent) =>
    new URL(sent.url).pathname.endsWith("/messages") ? anthropicText("ok") : responsesText("ok"),
  );
  const result = await runFlow(await loadFlow(TWO_PROVIDERS, { env: saved }), {}, {
    log: path,
    llmConfig: { provider: "openai", model: "gpt-5.4" },
    models,
    env: saved,
  });
  expect(result.status, result.failure?.message).toBe("succeeded");

  // The config each agent's start recorded, by node id.
  const { agent, "child/nested": nested, other } = Object.fromEntries(
    readFileSync(path, "utf8")
      .split("\n")
      .filter((line) => line.includes('"kind":"llm_config"'))
      .map((line) => JSON.parse(line).payload)
      .map(({ node_id, step }) => [node_id, step["effective_llm_config"]]),
  );
  const connection = { name: "openai", organization: "org-abc", project: "proj-abc", header_names: ["X-Gateway", "x-trace"] };
  expect(agent).toMatchObject({ provider: "openai", model: "gpt-5.4", _connection: connection });
  expect(nested).toMatchObject({ provider: "openai", model: "nested-model", _connection: connection });
  // Another provider's agent gets none of the login's settings.
  const none = { name: "env:ANTHROPIC_API_KEY", organization: null, project: null, header_names: [] };
  expect(other["_connection"]).toMatchObject(none);
  expectHidden(path, [result], [HEADER_VALUE, OTHER_VALUE, SENTINEL]);

  const names = ["authorization", "x-api-key", "openai-organization", "openai-project", "x-gateway", "x-trace"];
  const sent = (request: Sent) => names.map((name) => request.headers.get(name));
  const settings = [`Bearer ${SENTINEL}`, null, "org-abc", "proj-abc", HEADER_VALUE, OTHER_VALUE];
  expect(models.requests.map(sent)).toEqual([settings, settings, [null, "sk-environment-key", null, null, null, null]]);
});
