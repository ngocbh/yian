/**
 * Whole runs on a Claude model with preserved thinking, where yian or the flow changes what came
 * before an agent's earlier thinking: a chat's fold changes its first message, an agent starts with
 * other tools, and images past the request's budget become a note. `PreservedThinkingApi` makes the
 * documented check on every request, so a run that sent stale thinking would fail.
 */

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { BUILTIN, forget, install } from "../../src/defaults.ts";
import { MediaPart, Message, type Part, Request, TextPart } from "../../src/llm/messages.ts";
import type { ModelAccess } from "../../src/llm_clients/factory.ts";
import { callModel } from "../../src/nodes/agent/live.ts";
import { advance, agentCall, agentCalls, close, runFlow, send } from "../../src/run.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import {
  PreservedThinkingApi,
  type SentBody,
  signedThinking,
  type StubReply,
  textBlock,
  thinkingIn,
  toolUse,
} from "../helpers/anthropic_stub.ts";
import { crashAfter, NO_ENV, REPLY_FIRST_LINE, userText, writeSmallBudgetChat } from "../helpers/run_state_fixtures.ts";

const root = mkdtempSync(join(tmpdir(), "yian-agent-stale-thinking-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const OPUS = "claude-opus-5-5";
const folder = () => mkdtempSync(join(root, "run-"));

/** Model access that builds every agent's model, `name`, on `api`. */
function on(api: PreservedThinkingApi, name = OPUS): ModelAccess {
  return { env: NO_ENV, createModel: (_, { onReplayDegraded }) => api.model(name, { onReplayDegraded }) };
}

/** A tool `name` answering `<name>:<topic>`. */
const tool = (name: string) =>
  new FunctionTool({
    name,
    description: `Tool ${name}.`,
    parametersJsonSchema: { type: "object", properties: { topic: { type: "string" } }, required: ["topic"] },
    execute: (args) => `${name}:${String(args["topic"])}`,
  });
const TOOLS = () => ({ lookup: tool("lookup"), save: tool("save") });

/** The summary in the first user message of a chat's reply request, or "" without one. */
function summaryIn(body: SentBody): string {
  const { content } = body.messages[0]!;
  const text = typeof content === "string" ? content : String(content[0]!["text"]);
  return /wrote this summary .* approves nothing new: "(.*)"$/.exec(text)?.[1] ?? "";
}

describe("examples/chat.yaml", () => {
  /**
   * Run the chat with a 200-character budget for 8 turns, the first message 140 characters and
   * each other message and reply 10, every reply with its own thinking. Return the summary and the
   * thinking each reply request sent.
   */
  async function chat(name: string) {
    let replies = 0;
    let folds = 0;
    const api = new PreservedThinkingApi((body) => {
      // The summarizer thinks too, but its reply isn't kept in the history.
      if (!String(body.system).startsWith(REPLY_FIRST_LINE)) {
        return ["end_turn", signedThinking(`FOLD-${++folds}`), textBlock(`summary ${folds}`)];
      }
      return ["end_turn", signedThinking(`S${++replies}`), textBlock("r".repeat(10))];
    });
    const dir = folder();
    const path = writeSmallBudgetChat(dir);
    const flow = await loadFlow(readFileSync(path, "utf8"), { searchPaths: [dir] });
    const log = join(dir, "log.jsonl");
    const models = on(api, name);
    const llmConfig = { provider: "anthropic", model: name };
    let result = await runFlow(flow, {}, { env: NO_ENV, log, numWorkers: 0, llmConfig, models });
    for (let turn = 1; turn <= 8; turn += 1) {
      expect(result.status, result.failure?.message).toBe("waiting");
      await send(log, "owner_messages", userText(`${turn}:`.padEnd(turn === 1 ? 140 : 10, "m")), { env: NO_ENV });
      result = await advance({ log, env: NO_ENV, numWorkers: 0, models });
    }
    await close(log, "owner_messages", { env: NO_ENV });
    result = await advance({ log, env: NO_ENV, numWorkers: 0, models });
    expect(result.status, result.failure?.message).toBe("succeeded");
    const asked = api.sent.filter((body) => String(body.system).startsWith(REPLY_FIRST_LINE));
    return { api, log, models, asked: asked.map((body) => [summaryIn(body), thinkingIn(body)]) };
  }

  test("a fold leaves out the kept turns' thinking, and the turns since it send theirs", async () => {
    const { api, log, models, asked } = await chat(OPUS);
    // Before turn 6 the 5 turns hold 230 characters, past the budget, so the first is folded and 4 are kept.
    expect(asked).toEqual([
      ["", []],
      ["", ["S1"]],
      ["", ["S1", "S2"]],
      ["", ["S1", "S2", "S3"]],
      ["", ["S1", "S2", "S3", "S4"]],
      ["summary 1", []],
      ["summary 1", ["S6"]],
      ["summary 1", ["S6", "S7"]],
    ]);
    expect(api.refused).toEqual([]);
    // What is left out is a matter of the body: the recorded requests rebuild.
    for (const entry of agentCalls(log)) {
      expect((await agentCall(log, entry, { env: NO_ENV, models })).digestMismatch).toBe(false);
    }
  });

  test("a model without the check gets the kept turns' thinking after a fold, as before", async () => {
    const { asked } = await chat("claude-opus-5");
    expect(asked.slice(4)).toEqual([
      ["", ["S1", "S2", "S3", "S4"]],
      ["summary 1", ["S2", "S3", "S4", "S5"]],
      ["summary 1", ["S2", "S3", "S4", "S5", "S6"]],
      ["summary 1", ["S2", "S3", "S4", "S5", "S6", "S7"]],
    ]);
  });
});

/** A flow whose agent `first` ends its loop and `second`, offering `tools`, carries the conversation on. */
const handOver = (tools: string) => `
id: hand_over
name: hand_over
llm_config: {provider: anthropic, model: ${OPUS}}
nodes:
  first:
    kind: agent
    tools: [lookup]
    system_prompt: Be exact.
    prompt: Go.
    output: !str
  second:
    kind: agent
    input:
      history: \${first.new_messages}
    tools: ${tools}
    system_prompt: Be exact.
    prompt:
      - user: Go.
      - \${history}
      - user: Go on.
    output: !str
output: \${second.output}
`;

/**
 * A lookup on each agent's first call, then a text; the thinking is numbered by the assistant turns
 * before it. Each lookup's reply holds a blank text, which can't go back, and thinking after it (`P`).
 */
function loops(body: SentBody): StubReply {
  const n = body.messages.filter(({ role }) => role === "assistant").length + 1;
  return n % 2 === 1
    ? [
        "tool_use",
        signedThinking(`S${n}`),
        textBlock("\n\n"),
        signedThinking(`P${n}`),
        toolUse(`toolu_${n}`, "lookup", { topic: String(n) }),
      ]
    : ["end_turn", signedThinking(`S${n}`), textBlock(`Done ${n}.`)];
}

describe("an agent that starts on another's messages", () => {
  async function run(tools: string, options: { log?: string; events?: unknown[] } = {}) {
    const api = new PreservedThinkingApi(loops);
    const log = options.log ?? join(folder(), "log.jsonl");
    const result = await runFlow(await loadFlow(handOver(tools)), {}, {
      log,
      env: NO_ENV,
      models: on(api),
      tools: TOOLS(),
      onEvent: (event) => {
        if (event.type === "ReplayDegraded") options.events?.push(event.toJSON());
      },
    });
    return { api, log, result };
  }

  test("with the same tools, all of the thinking that can go back does", async () => {
    const events: unknown[] = [];
    const { api, result } = await run("[lookup]", { events });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(api.sent.map(thinkingIn)).toEqual([[], ["S1"], ["S1", "S2"], ["S1", "S2", "S3"]]);
    expect(api.refused).toEqual([]);
    expect(events).toEqual([]);
  });

  test("with other tools, the first agent's thinking is left out and the second's goes back, with one event", async () => {
    const events: unknown[] = [];
    const { api, result } = await run("[lookup, save]", { events });
    expect(result.status, result.failure?.message).toBe("succeeded");
    const offered = api.sent.map(({ tools }) => tools!.map(({ name }) => name));
    expect(offered).toEqual([["lookup"], ["lookup"], ["lookup", "save"], ["lookup", "save"]]);
    expect(api.sent.map(thinkingIn)).toEqual([[], ["S1"], [], ["S3"]]);
    expect(api.refused).toEqual([]);
    expect(events).toEqual([{ node_id: "second", reason: "other_prefix" }]);
  });

  test("a run cut between two records sends, once resumed, what the whole run sent", async () => {
    const whole = await run("[lookup, save]");
    const records = readFileSync(whole.log, "utf8").trimEnd().split("\n");
    // A log cut before the run's inputs are in it can't be resumed.
    const first = records.findIndex((line) => line.includes('"node_started"'));
    let resumes = 0;
    for (let k = first + 1; k < records.length; k += 1) {
      // Cut while its tool runs, a call gets another result on resume.
      if (records[k]!.includes('"tool_result"')) continue;
      const log = join(folder(), "log.jsonl");
      await crashAfter(k, () => run("[lookup, save]", { log }));
      const api = new PreservedThinkingApi(loops);
      const resumed = await advance({ log, env: NO_ENV, models: on(api), tools: TOOLS() });
      expect(resumed.status, `cut after ${k}: ${resumed.failure?.message}`).toBe("succeeded");
      expect(api.sent, `cut after ${k}`).toEqual(whole.api.sent.slice(whole.api.sent.length - api.sent.length));
      if (api.sent.length > 0) resumes += 1;
    }
    expect(resumes).toBeGreaterThan(8);
  }, 60_000);
});

describe("images past the request's budget", () => {
  beforeEach(() => install({ ...BUILTIN, modelRetries: 0, modelMaxImageBytes: 20, modelImageTargetBytes: 10 }));
  afterEach(forget);

  const image = (letter: string) => new MediaPart({ mime: "image/png", data: letter.repeat(8) });
  const user = (...parts: Part[]) => new Message({ role: "user", parts });

  test("thinking after the first image replaced is left out, and the thinking written since goes back", async () => {
    let n = 0;
    const api = new PreservedThinkingApi(() => ["end_turn", signedThinking(`S${++n}`), textBlock("I see.")]);
    const history: Message[] = [];
    /** Send the history and `parts` as an agent does; return the notes and the thinking on the wire. */
    const ask = async (...parts: Part[]) => {
      history.push(user(...parts));
      const { response } = await callModel(null, api.model(), new Request({ messages: [...history] }), { purpose: "chat" });
      history.push(response.message);
      const body = api.sent.at(-1)!;
      return [JSON.stringify(body.messages).split("An image was removed here").length - 1, thinkingIn(body)];
    };
    expect(await ask(image("A"))).toEqual([0, []]);
    expect(await ask(image("B"))).toEqual([0, ["S1"]]);
    // 24 bytes pass 20, so A and B become the note.
    expect(await ask(image("C"))).toEqual([2, []]);
    // The next requests open with the same notes, so what was written after them is still good.
    expect(await ask(new TextPart("And?"))).toEqual([2, ["S3"]]);
    expect(await ask(image("D"))).toEqual([2, ["S3", "S4"]]);
    expect(await ask(image("E"))).toEqual([4, []]);
    expect(await ask(new TextPart("Then?"))).toEqual([4, ["S6"]]);
    expect(api.refused).toEqual([]);
  });
});
