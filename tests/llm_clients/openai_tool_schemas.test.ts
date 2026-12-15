/**
 * A host tool's schema without `properties` at its root or `items` on an array reaches OpenAI,
 * Azure and OpenRouter's OpenAI models with them empty, through a real run, while the log and the
 * request's digest keep it as the host wrote it.
 */

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { agentCall, agentCalls, runFlow } from "../../src/run.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { chatText, PLAIN_FLOW, recording, responsesText } from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-openai-tool-schemas-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const now = new FunctionTool({
  name: "now",
  description: "Say the time.",
  parametersJsonSchema: { type: "object" },
  execute: () => "noon",
});
const tag = new FunctionTool({
  name: "tag",
  description: "Tag it.",
  parametersJsonSchema: { type: "object", properties: { tags: { type: "array" } } },
  execute: () => "done",
});
const WRITTEN: JsonObject[] = [{ type: "object" }, { type: "object", properties: { tags: { type: "array" } } }];
const FILLED: JsonObject[] = [
  { type: "object", properties: {} },
  { type: "object", properties: { tags: { type: "array", items: {} } } },
];

const AZURE = {
  AZURE_OPENAI_API_KEY: "az-test-key",
  AZURE_OPENAI_ENDPOINT: "https://east.openai.azure.com/",
  OPENAI_API_VERSION: "2025-03-01-preview",
};
const OPENROUTER = { OPENROUTER_API_KEY: "or-test-schemas" };
const routes: [string, Record<string, string>, string[], JsonObject[]][] = [
  ["{provider: openai, model: gpt-5.5}", { OPENAI_API_KEY: "sk-test-schemas" }, responsesText("6"), FILLED],
  ["{provider: azure, model: gpt-4o}", AZURE, chatText("6"), FILLED],
  ["{provider: azure, model: gpt-5.5, api: responses}", AZURE, responsesText("6"), FILLED],
  ["{provider: openrouter, model: openai/gpt-5.5}", OPENROUTER, chatText("6"), FILLED],
  ["{provider: openrouter, model: openai/gpt-5.5, api: responses}", OPENROUTER, responsesText("6"), FILLED],
  ["{provider: openrouter, model: anthropic/claude-opus-5.5}", OPENROUTER, chatText("6"), WRITTEN],
  ["{provider: xai, model: grok-4}", { XAI_API_KEY: "xai-test-schemas" }, chatText("6"), WRITTEN],
];

test.each(routes)("%s", async (config, keys, answer, sent) => {
  const root = mkdtempSync(join(dir, "run-"));
  const env = hostEnv(root, keys);
  const models = recording(env, answer);
  const log = join(root, "run.jsonl");
  const text = PLAIN_FLOW.replace("{provider: openai, model: test-model}", config).replace(
    "    kind: agent\n",
    "    kind: agent\n    tools: [now, tag]\n",
  );
  const result = await runFlow(await loadFlow(text, { env }), { question: "Hi." }, { tools: { now, tag }, models, env, log });
  expect(result.status, result.failure?.message).toBe("succeeded");

  const tools = (models.requests[0]!.body as { tools: { parameters?: JsonObject; function?: { parameters: JsonObject } }[] }).tools;
  expect(tools.map((each) => (each.function ?? each).parameters)).toEqual(sent);

  expect(readFileSync(log, "utf8")).not.toContain('"items":{}');
  const view = await agentCall(log, agentCalls(log)[0]!, { env });
  expect(view.request!.tools.map((each) => each.parameters)).toEqual(WRITTEN);
  expect(view.digestMismatch).toBe(false);
});
