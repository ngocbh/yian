/**
 * The adaptive composer's LLM config label, which names the gate in replayed MAP errors, resume
 * checks and run-start errors.
 */

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, expect, test } from "bun:test";

import { applyEffectiveLlmMap, resolveRunLlm, staticAgentLabels } from "../../src/compile/llm_cascade.ts";
import { flowFingerprint } from "../../src/compile/manifest.ts";
import { copyGraph } from "../../src/compile/model.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";
import { checkRecordedLlmFields, runFlow } from "../../src/run.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { rejected } from "../helpers/run_state_fixtures.ts";

const LLM_SITE = "node 'ask' adaptive_questions.llm_config";

const OPENAI = "{provider: openai, model: m}";

const GATE_FLOW = `\
id: f
name: f
input: {proj: !str }
nodes:
  ask:
    kind: call
    call: ask
    input:
      proj: \${input.proj}
    adaptive_questions:
      prompt: "Q \${proj}"
      llm_config: ${OPENAI}
output: \${ask.output}
`;

const AGENT_FLOW = `\
id: f
name: f
nodes:
  w: {kind: agent, prompt: hi, llm_config: ${OPENAI}}
output: \${w.output}
`;

/** Replay `text`'s resolved map without the model at `path`; return the error message. */
async function replayWithoutModel(text: string, path: string): Promise<string> {
  const flow = (await loadFlow(text)).compiled;
  const effective = resolveRunLlm(copyGraph(flow), { provider: "openai", model: "m" }, { view: null }).effective;
  delete effective[path]!["model"];
  try {
    applyEffectiveLlmMap(copyGraph(flow), effective);
  } catch (error) {
    expect(error).toBeInstanceOf(RangeError);
    return (error as RangeError).message;
  }
  throw new Error("expected a RangeError");
}

test("a replayed map error names the gate", async () => {
  const gate = await replayWithoutModel(GATE_FLOW, "ask__compose");
  expect(gate).toStartWith(`effective LLM config for ${LLM_SITE} lacks concrete fields`);
  const agent = await replayWithoutModel(AGENT_FLOW, "w");
  expect(agent).toStartWith("effective LLM config for 'w' lacks concrete fields");
});

test("a resumed record names the gate by its static label", async () => {
  const flow = (await loadFlow(GATE_FLOW)).compiled;
  expect(staticAgentLabels(flow)).toEqual(new Map([["ask__compose", LLM_SITE]]));
  const recorded = { ask__compose: { provider: "openai", model: "m", temperature: 0.5 } };
  let error: unknown = null;
  try {
    checkRecordedLlmFields(recorded, staticAgentLabels(flow));
  } catch (caught) {
    error = caught;
  }
  expect(error).toBeInstanceOf(RangeError);
  expect((error as RangeError).message).toStartWith(`${LLM_SITE}: `);
});

test("composer label is render only", async () => {
  const flow = (await loadFlow(GATE_FLOW)).compiled;
  const composer = flow.nodes.get("ask__compose") as AgentNode;
  expect(composer.llmConfigLabel).toBe(LLM_SITE);
  const unlabeled = copyGraph(flow);
  (unlabeled.nodes.get("ask__compose") as AgentNode).llmConfigLabel = null;
  expect(flowFingerprint(unlabeled)).toBe(flowFingerprint(flow));
  const plain = (await loadFlow(AGENT_FLOW)).compiled.nodes.get("w") as AgentNode;
  expect(plain.llmConfigLabel).toBeNull();
});

// ---------- run start ----------

const AZURE = "{provider: azure, model: d}";

const dir = mkdtempSync(join(tmpdir(), "yian-adaptive-run-start-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** The run's ask handler, declaring the gate's context input `proj`; never reached. */
const ASK_TOOL = { handler: () => "unused", inputs: { proj: { type: "string" } } };

// A key, and no endpoint to send it to.
const env = hostEnv(dir, { AZURE_OPENAI_API_KEY: "private-key" });

/** The message of the `RangeError` running `text` on `inputs` rejects with. */
async function runStartError(text: string, inputs: Record<string, unknown>): Promise<string> {
  const error = await rejected(runFlow(await loadFlow(text), inputs, { env, tools: { ask: ASK_TOOL } }));
  expect(error).toBeInstanceOf(RangeError);
  return (error as RangeError).message;
}

const REFUSED =
  "The environment connection env:AZURE_OPENAI_API_KEY can't be used: set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint";

test("a run start error names the gate", async () => {
  const message = await runStartError(GATE_FLOW.replace(OPENAI, AZURE), { proj: "x" });
  expect(message).toStartWith(`${LLM_SITE}: ${REFUSED}`);
  expect(message).not.toContain("ask__compose");
});

test("a plain agent run start error is unchanged", async () => {
  const message = await runStartError(AGENT_FLOW.replace(OPENAI, AZURE), {});
  expect(message).toStartWith(`Agent 'w': ${REFUSED}`);
});
