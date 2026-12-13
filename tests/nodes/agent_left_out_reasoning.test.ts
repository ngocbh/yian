/**
 * The reasoning a model was sent without, as an agent's `model_call` steps record it
 * (`reasoning_left_out`) and `agentCall` shows it: whole runs against stubbed APIs.
 */

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, forget, install } from "../../src/defaults.ts";
import type { ChatModel } from "../../src/llm/events.ts";
import type { LeftOutReason } from "../../src/llm/messages.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { advance, agentCall, agentCalls, runFlow } from "../../src/run.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { crashAfter, recording, type Reply, type Sent, sse } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-left-out-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));
beforeEach(() => install({ ...BUILTIN, modelRetries: 1 }));
afterEach(forget);

/** Whether `second` still has its lookup to make: no tool result follows its "Go on.". */
const asksFirst = (sent: Sent) => {
  const body = JSON.stringify(sent.body);
  return body.includes("Go on.") && !body.slice(body.lastIndexOf("Go on.")).includes("found");
};

/** A reply in the format of the API `sent` went to: reasoning if `thinks`, then a call of `lookup` or a text. */
function answer(sent: Sent, { thinks = true } = {}): string[] {
  const calls = asksFirst(sent);
  const records = !calls && JSON.stringify(sent.body).includes('"Record"');
  const { pathname } = new URL(sent.url);
  if (pathname.endsWith("/responses")) {
    const call = (id: string, name: string, args: string) => ({ id, type: "function_call", call_id: id, name, arguments: args });
    const text = { id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text: "Hi." }] };
    const output = [
      ...(thinks ? [{ id: "rs_1", type: "reasoning", summary: [{ type: "summary_text", text: "Hm." }], encrypted_content: "e" }] : []),
      // A structured call offers `Record` for its answer.
      records ? call("fc_2", "Record", '{"n": 1}') : calls ? call("fc_1", "lookup", "{}") : text,
    ];
    return sse([
      ...output.map((item, i): [string, Record<string, unknown>] => ["response.output_item.done", { output_index: i, item }]),
      ["response.completed", { response: { id: "resp_1", status: "completed", output } }],
    ]);
  }
  if (pathname.endsWith(":streamGenerateContent")) {
    const said = calls ? { functionCall: { id: "call_1", name: "lookup", args: {} } } : { text: "Hi." };
    const content = { role: "model", parts: [...(thinks ? [{ text: "Hm.", thought: true }] : []), said] };
    return [`data: ${JSON.stringify({ candidates: [{ index: 0, content, finishReason: "STOP" }] })}\n\n`];
  }
  const call = { index: 0, id: "call_1", type: "function", function: { name: "lookup", arguments: "{}" } };
  const said = calls ? { tool_calls: [call] } : { content: "Hi." };
  const delta = { role: "assistant", ...(thinks && { reasoning_content: "Hm." }), ...said };
  const chunk = { id: "c", object: "chat.completion.chunk", created: 0, model: "m", choices: [{ index: 0, delta, finish_reason: "stop" }] };
  return [`data: ${JSON.stringify(chunk)}\n\n`, "data: [DONE]\n\n"];
}

/** A flow whose agent `second`, on `model`, carries on what `first` said on `model-1`, and looks something up. */
const handOver = (provider: string, model: string, output = "!str") => `
id: hand_over
name: hand_over
llm_config: {provider: ${provider}, model: model-1}
nodes:
  first:
    kind: agent
    system_prompt: Be exact.
    prompt: Hello.
    output: !str
  second:
    kind: agent
    input:
      history: \${first.new_messages}
    llm_config: {model: ${model}}
    tools: [lookup]
    system_prompt: Be exact.
    prompt:
      - user: Hello.
      - \${history}
      - user: Go on.
    output: ${output}
output: \${second.output}
`;
const TOOLS = () => ({
  lookup: new FunctionTool({
    name: "lookup",
    description: "Look it up.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => "found",
  }),
});
const KEYS = { OPENAI_API_KEY: "sk-o", DEEPSEEK_API_KEY: "sk-d", GOOGLE_API_KEY: "sk-g", XAI_API_KEY: "sk-x" };

let runs = 0;

/** Run `flow` against `reply`; return its log, its `ReplayDegraded` events, and what a later start needs. */
async function run(flow: string, reply: (sent: Sent) => Reply = (sent) => answer(sent), log = join(root, `${runs++}.jsonl`)) {
  const env = hostEnv(join(root, "home"), KEYS);
  const models = recording(env, reply);
  const events: unknown[] = [];
  const result = await runFlow(await loadFlow(flow), {}, {
    log,
    env,
    models,
    tools: TOOLS(),
    onEvent: (event) => {
      if (event.type === "ReplayDegraded") events.push(event.toJSON());
    },
  });
  return { log, result, events, env, models };
}

/** Each `model_call` step of `node` in the log: whether it failed, and its `reasoning_left_out`. */
function steps(log: string, node = "second"): [failed: boolean, leftOut: unknown][] {
  return readFileSync(log, "utf8")
    .trimEnd()
    .split("\n")
    .map((line) => JSON.parse(line))
    .filter(({ kind, payload }) => kind === "node_step" && payload.node_id === node && payload.step.kind === "model_call")
    .map(({ payload: { step } }) => ["error" in step, step.reasoning_left_out]);
}

/** What `agentCall` shows of each call of `second`: the reasoning left out, and the places of the messages that hold some. */
async function shown({ log, env, models }: Awaited<ReturnType<typeof run>>) {
  const views = [];
  for (const entry of agentCalls(log).filter(({ nodeId }) => nodeId === "second")) {
    const { request, digestMismatch } = await agentCall(log, entry, { env, models });
    expect(digestMismatch).toBe(false);
    const holding = request!.messages.flatMap(({ parts }, i) => (parts.some(({ type }) => type === "reasoning") ? [i] : []));
    views.push([request!.reasoningLeftOut, holding]);
  }
  return views;
}

describe("an agent that carries on another's chat", () => {
  test("on the same model, records and shows nothing left out", async () => {
    const ran = await run(handOver("openai", "model-1"));
    expect(ran.result.status, ran.result.failure?.message).toBe("succeeded");
    expect(steps(ran.log)).toEqual([[false, undefined], [false, undefined]]);
    expect(await shown(ran)).toEqual([[[], [1]], [[], [1, 3]]]);
  });

  test("on another model, records and shows the first agent's reply, and one event says it", async () => {
    const ran = await run(handOver("openai", "model-2"));
    expect(ran.result.status, ran.result.failure?.message).toBe("succeeded");
    const left = [{ reason: "other_model", messages: [1] }];
    // `first` sent no history, and its step says nothing.
    expect(steps(ran.log, "first")).toEqual([[false, undefined]]);
    expect(steps(ran.log)).toEqual([[false, left], [false, left]]);
    expect(await shown(ran)).toEqual([[left, [1]], [left, [1, 3]]]);
    expect(ran.events).toEqual([{ node_id: "second", reason: "other_model" }]);
  });

  test("a reply without reasoning has none to lose, though its ids stay behind", async () => {
    const ran = await run(handOver("openai", "model-2"), (sent) => answer(sent, { thinks: false }));
    expect(ran.events).toEqual([{ node_id: "second", reason: "other_model" }]);
    expect(steps(ran.log)).toEqual([[false, undefined], [false, undefined]]);
  });

  test.each(["google", "xai"])("%s never takes it back: one entry covers every message, and no event says it", async (provider) => {
    const ran = await run(handOver(provider, "model-2"));
    expect(ran.result.status, ran.result.failure?.message).toBe("succeeded");
    const left = [{ reason: "unsupported", messages: null }];
    expect(steps(ran.log)).toEqual([[false, left], [false, left]]);
    expect(await shown(ran)).toEqual([[left, [1]], [left, [1, 3]]]);
    expect(ran.events).toEqual([]);
  });

  test("a structured call records its own", async () => {
    const ran = await run(handOver("openai", "model-2", "{n: !int}"));
    expect(ran.result.status, ran.result.failure?.message).toBe("succeeded");
    const left = [{ reason: "other_model", messages: [1] }];
    expect(steps(ran.log)).toEqual([[false, left], [false, left], [false, left]]);
    expect((await shown(ran)).map(([each]) => each)).toEqual([left, left, left]);
  });
});

test("each attempt records what its own request left out, once", async () => {
  let failed = false;
  const ran = await run(handOver("openai", "model-2"), (sent) => {
    if (!asksFirst(sent) || failed) return answer(sent);
    failed = true;
    return new Response("busy", { status: 503 });
  });
  expect(ran.result.status, ran.result.failure?.message).toBe("succeeded");
  const left = [{ reason: "other_model", messages: [1] }];
  expect(steps(ran.log)).toEqual([[true, left], [false, left], [false, left]]);
});

test("a call shows what its last attempt went without", async () => {
  let asked = 0;
  const env = hostEnv(join(root, "home"), KEYS);
  const inner = recording(env, (sent) => (++asked === 2 ? new Response("busy", { status: 503 }) : answer(sent)));
  // Each attempt says another reason, as when a resume retries on a host's other model.
  const reasons: LeftOutReason[] = ["malformed", "missing", "unknown_field", "unusable"];
  const models: ModelAccess = {
    ...inner,
    createModel: async (config, options) => {
      const model = await inner.createModel(config, { ...options, onReplayDegraded: undefined });
      const stream: ChatModel["stream"] = (request, at) => {
        options.onReplayDegraded?.(reasons.shift()!, 2);
        return model.stream(request, at);
      };
      return { provider: model.provider, model: model.model, stream };
    },
  };
  const log = join(root, `${runs++}.jsonl`);
  const result = await runFlow(await loadFlow(handOver("openai", "model-1")), {}, { log, env, models, tools: TOOLS() });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const entry = agentCalls(log).find(({ nodeId, attempts }) => nodeId === "second" && attempts === 2)!;
  const view = await agentCall(log, entry, { env, models });
  expect(view.request!.reasoningLeftOut).toEqual([{ reason: "unknown_field", messages: [1] }]);
});

test("a resume takes the recorded calls back, and the next one records what it left out", async () => {
  const whole = await run(handOver("openai", "model-2"));
  const lines = readFileSync(whole.log, "utf8").trimEnd().split("\n");
  // Cut before the last call, with the first recorded.
  const last = lines.findLastIndex((line) => line.includes('"reasoning_left_out"'));
  const log = join(root, `${runs++}.jsonl`);
  await crashAfter(last, () => run(handOver("openai", "model-2"), undefined, log));
  const { env } = whole;
  const models = recording(env, (sent) => answer(sent));
  const resumed = await advance({ log, env, models, tools: TOOLS() });
  expect(resumed.status, resumed.failure?.message).toBe("succeeded");
  expect(models.requests).toHaveLength(1);
  expect(steps(log)).toEqual(steps(whole.log));
});
