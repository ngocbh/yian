/**
 * An AGENT refuses to send an image to a route model whose profile takes no image input
 * (`modelProfile(...).imageInput`), before any request; a model that takes images gets it inline.
 * Driven through a whole run over a `RouteModel` with a fake transport.
 */

import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, forget, install } from "../../src/defaults.ts";
import { NoAuth } from "../../src/llm/auth.ts";
import { RouteModel } from "../../src/llm/executor.ts";
import { OpenAIChat } from "../../src/llm/protocols/openai_chat.ts";
import { Route } from "../../src/llm/route.ts";
import { writeRunFile } from "../../src/nodes/agent/context.ts";
import { runFlow } from "../../src/run.ts";
import { NO_ENV, serving } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-image-input-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

beforeEach(() => install({ ...BUILTIN, modelRetries: 0 }));
afterEach(forget);

/** A flow whose agent splices `history` and answers with `output`. */
const flow = (output = "!str") => `\
id: look
name: look
llm_config: {provider: openai, model: gpt-5.5}
input:
  history: !list(Message)
nodes:
  reply:
    kind: agent
    input: {history: "\${input.history}"}
    prompt:
      - \${history}
    output: ${output}
output: \${reply.output}
`;

const PNG = new TextEncoder().encode("not really a png");

/** A Chat Completions route model for `model` whose transport answers "done" and keeps each body it sent. */
function chatModel(model: string): { model: RouteModel; bodies: string[] } {
  const bodies: string[] = [];
  const chunk = { id: "c", object: "chat.completion.chunk", created: 1, model, choices: [{ index: 0, delta: { content: "done" }, finish_reason: "stop" }] };
  const route = new Route({ provider: "openai", baseUrl: "https://api.example", path: "chat/completions", auth: new NoAuth() });
  const protocol = new OpenAIChat({ model, provider: "openai" });
  const send = async (_url: unknown, init: RequestInit) => {
    bodies.push(String(init.body));
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { "content-type": "text/event-stream" } });
  };
  return { model: new RouteModel({ route, protocol, send }), bodies };
}

/** Run the flow on a history whose second message holds an image stored in the run folder. */
async function runOnImage(model: RouteModel, output?: string) {
  const dir = join(mkdtempSync(join(root, "run-")), "r");
  mkdirSync(dir);
  const file = writeRunFile(dir, PNG, "image/png");
  const history = [
    { role: "user", parts: [{ type: "text", text: "hi" }] },
    { role: "user", parts: [{ type: "text", text: "look" }, { type: "media", mime: "image/png", file }] },
  ];
  return await runFlow(await loadFlow(flow(output)), { history }, { log: join(dir, "log.jsonl"), models: serving(model), env: NO_ENV });
}

test("an image for a route model that takes none fails the node with node.execute, sending nothing", async () => {
  const { model, bodies } = chatModel("deepseek-chat");
  const result = await runOnImage(model);

  expect(result.status).toBe("failed");
  expect(result.failure?.code).toBe("node.execute");
  expect(result.failure?.nodeId).toBe("reply");
  expect(result.failure?.message).toBe(
    "node 'reply': model openai_chat/deepseek-chat takes no image input, and the request holds an image (message 2)",
  );
  expect(bodies).toEqual([]);
});

test("a structured agent's only call refuses an image for a route model that takes none", async () => {
  const { model, bodies } = chatModel("deepseek-chat");
  const result = await runOnImage(model, "{answer: !str}");

  expect(result.failure?.code).toBe("node.execute");
  expect(result.failure?.message).toBe(
    "node 'reply': model openai_chat/deepseek-chat takes no image input, and the request holds an image (message 2)",
  );
  expect(bodies).toEqual([]);
});

test("an image for a route model that takes images reaches its request inline", async () => {
  const { model, bodies } = chatModel("gpt-5.5");
  const result = await runOnImage(model);

  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(bodies).toHaveLength(1);
  expect(bodies[0]).toContain(`data:image/png;base64,${Buffer.from(PNG).toString("base64")}`);
});
