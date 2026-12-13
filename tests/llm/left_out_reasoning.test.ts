/**
 * What each protocol says it left out of a request: for each reply in the history that loses its
 * reasoning, why and the message's place; or once for all, on an API that never takes reasoning back.
 */

import { describe, expect, test } from "bun:test";

import {
  Message,
  type Part,
  ReasoningPart,
  RefusalPart,
  replayRecord,
  Request,
  TextPart,
  ToolCallPart,
  ToolResultPart,
} from "../../src/llm/messages.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { AnthropicMessages } from "../../src/llm/protocols/anthropic_messages.ts";
import { Gemini } from "../../src/llm/protocols/gemini.ts";
import { OllamaChat } from "../../src/llm/protocols/ollama_chat.ts";
import { chatOptions, OpenAIChat } from "../../src/llm/protocols/openai_chat.ts";
import { OpenAIResponses } from "../../src/llm/protocols/openai_responses.ts";

type Options = ConstructorParameters<typeof OpenAIChat>[0];
type Calls = [reason: string, message: number | null][];

const say = (role: "system" | "user", text: string) => new Message({ role, parts: [new TextPart(text)] });
const reply = (...parts: Part[]) => new Message({ role: "assistant", parts });
const called = new ToolCallPart({ id: "call_1", name: "lookup", arguments: {} });
const result = new Message({ role: "tool", parts: [new ToolResultPart({ callId: "call_1", name: "lookup", content: "7" })] });

/** A protocol under test: how it is built, and a reasoning part it takes back, with `fields` in its record. */
interface Case {
  build(options: Options): { buildBody(request: Request): JsonObject };
  protocol: string;
  provider: string;
  /** The fields of a reasoning record the protocol takes back. */
  fields: JsonObject;
  /** The fields of one that names its route but holds nothing to send back. */
  bare?: JsonObject;
}
const MODEL = "claude-opus-5-5";
const ANTHROPIC: Case = {
  build: (options) => new AnthropicMessages(options),
  protocol: "anthropic_messages",
  provider: "anthropic",
  fields: { signature: "s" },
  bare: {},
};
const RESPONSES: Case = {
  build: (options) => new OpenAIResponses(options),
  protocol: "openai_responses",
  provider: "openai",
  fields: { item: { type: "reasoning", id: "rs_1", summary: [], encrypted_content: "e" } },
  bare: { item: { type: "reasoning", id: "rs_1", summary: [] } },
};
const DEEPSEEK: Case = {
  build: (options) => new OpenAIChat(options),
  protocol: "openai_chat",
  provider: "deepseek",
  fields: { field: "reasoning_content" },
  bare: { field: "reasoning" },
};
const OLLAMA: Case = { build: (options) => new OllamaChat(options), protocol: "ollama_chat", provider: "ollama", fields: {} };
const TAKES_IT_BACK = [ANTHROPIC, RESPONSES, { ...RESPONSES, provider: "openrouter" }, DEEPSEEK, OLLAMA];
const NEVER: Case[] = [
  { build: (options) => new Gemini(options), protocol: "gemini", provider: "google", fields: {} },
  { ...DEEPSEEK, provider: "openai" },
  { ...DEEPSEEK, provider: "xai" },
];

/** A reasoning part of `each`'s `model`, its record holding `fields`. */
const thought = (each: Case, fields = each.fields, model = MODEL) =>
  new ReasoningPart("Hm.", replayRecord({ protocol: each.protocol, provider: each.provider, model }, fields));

/** What `each` says it left out of a request of `messages`, with `block` as its provider block. */
function leftOut(each: Case, messages: Message[], options: Partial<Options> = {}): Calls {
  const calls: Calls = [];
  const onReplayDegraded = (reason: string, message: number | null) => void calls.push([reason, message]);
  each.build({ model: MODEL, provider: each.provider, onReplayDegraded, ...options }).buildBody(new Request({ messages }));
  return calls;
}

describe.each(TAKES_IT_BACK)("$protocol to $provider", (each) => {
  const text = new TextPart("A.");

  test("says nothing of reasoning that goes back, nor of a reply without any", () => {
    const messages = [say("system", "Be exact."), say("user", "Q"), reply(thought(each), text), say("user", "Q"), reply(text), say("user", "Q")];
    expect(leftOut(each, messages)).toEqual([]);
  });

  test("names each reply whose reasoning another model or account wrote", () => {
    const other = each === ANTHROPIC ? { account: "work" } : { model: "m-2" };
    const reason = each === ANTHROPIC ? "other_account" : "other_model";
    const lost = reply(thought(each), text);
    // The place is the message's own, whatever the messages before it become: two user messages in one
    // turn, a reply as two items.
    const before = [say("system", "S"), say("user", "Q"), say("user", "Q"), lost, say("user", "Q"), reply(text, called), result];
    expect(leftOut(each, [...before, lost, say("user", "Q")], other)).toEqual([
      [reason, 3],
      [reason, 7],
    ]);
    expect(leftOut(each, [say("user", "Q"), lost, say("user", "Q")], other)).toEqual([[reason, 1]]);
  });

  test("names a reply whose reasoning has no payload, as a flow that cleared it leaves it", () => {
    const cleared = reply(new ReasoningPart("Hm."), text);
    expect(leftOut(each, [say("user", "Q"), cleared, say("user", "Q"), reply(thought(each), text), say("user", "Q")])).toEqual([["unusable", 1]]);
  });

  test("a record at fault names the reason over a cleared payload in the same reply", () => {
    const mixed = reply(new ReasoningPart("Hm."), thought(each, each.fields, "m-2"), new ReasoningPart("Hm."), text);
    const account = { account: "work" };
    expect(leftOut(each, [say("user", "Q"), mixed, say("user", "Q")], each === ANTHROPIC ? account : {})).toEqual([
      [each === ANTHROPIC ? "other_account" : "other_model", 1],
    ]);
  });
});

describe("reasoning that came with nothing to send back", () => {
  const ask = (each: Case, options?: Partial<Options>) =>
    leftOut(each, [say("user", "Q"), reply(thought(each, each.bare), new TextPart("A.")), say("user", "Q")], options);

  test("unsigned thinking on Anthropic", () => expect(ask(ANTHROPIC)).toEqual([["unusable", 1]]));
  test("another field's on DeepSeek", () => expect(ask(DEEPSEEK)).toEqual([["unusable", 1]]));
  test("unencrypted reasoning on OpenAI, when no state is kept", () => {
    expect(ask(RESPONSES, { block: { store: false } })).toEqual([["unusable", 1]]);
    expect(ask(RESPONSES)).toEqual([]);
  });
});

describe("reasoning with nothing after it in its reply", () => {
  const ask = (each: Case, ...parts: Part[]) => leftOut(each, [say("user", "Q"), reply(...parts), say("user", "Q")]);

  test.each([ANTHROPIC, RESPONSES])("isn't sent by $protocol", (each) => {
    expect(ask(each, thought(each))).toEqual([["nothing_after", 1]]);
  });

  test("nor by anthropic_messages with a text or refusal it doesn't send", () => {
    expect(ask(ANTHROPIC, thought(ANTHROPIC), new TextPart(" \n"))).toEqual([["nothing_after", 1]]);
    expect(ask(ANTHROPIC, thought(ANTHROPIC), new RefusalPart("No."))).toEqual([["nothing_after", 1]]);
    // The last message is sent empty.
    expect(leftOut(ANTHROPIC, [say("user", "Q"), reply(thought(ANTHROPIC))])).toEqual([["nothing_after", 1]]);
    // Reasoning left out already has its reason.
    expect(ask(ANTHROPIC, new ReasoningPart("Hm."))).toEqual([["unusable", 1]]);
  });

  test.each([DEEPSEEK, OLLAMA])("is sent by $protocol", (each) => {
    expect(ask(each, thought(each))).toEqual([]);
  });
});

describe("thinking a Claude model with preserved thinking wrote after something else", () => {
  const block = (prefix: string | null) => thought(ANTHROPIC, { signature: "s", prefix_sha256: prefix });

  test("names each reply that loses some, also where a message before it isn't sent", () => {
    const messages = [
      say("system", "Be exact."),
      reply(),
      say("user", "Q"),
      reply(block("0"), called),
      result,
      reply(block("0"), new TextPart("A.")),
      say("user", "Q"),
    ];
    expect(leftOut(ANTHROPIC, messages)).toEqual([["other_prefix", 3], ["other_prefix", 5]]);
  });

  test("names a block after one that can't go back as written, which goes alone", () => {
    const messages = [say("user", "Q"), reply(thought(ANTHROPIC), new TextPart(" "), block(null), called), result];
    expect(leftOut(ANTHROPIC, messages)).toEqual([["unusable", 1]]);
  });
});

describe.each(NEVER)("$protocol to $provider, which never takes reasoning back", (each) => {
  test("says so once, whatever the reasoning's record", () => {
    const text = new TextPart("A.");
    const messages = [say("user", "Q"), reply(thought(each), text), say("user", "Q"), reply(new ReasoningPart("Hm."), text), say("user", "Q")];
    expect(leftOut(each, messages)).toEqual([["unsupported", null]]);
    expect(leftOut(each, messages.slice(0, 1))).toEqual([]);
    expect(leftOut(each, [say("user", "Q"), reply(text), say("user", "Q")])).toEqual([]);
  });

  test("says nothing of a request it refuses", () => {
    const calls: Calls = [];
    const onReplayDegraded = (reason: string, message: number | null) => void calls.push([reason, message]);
    const protocol = each.build({ model: MODEL, provider: each.provider, onReplayDegraded });
    const messages = [say("user", "Q"), reply(thought(each), result.parts[0]!)];
    expect(() => protocol.buildBody(new Request({ messages }))).toThrow(TypeError);
    expect(calls).toEqual([]);
  });
});

test("Chat Completions names a reply by its place in the request, where user messages are joined", () => {
  const options = { ...chatOptions("deepseek", MODEL), joinUserMessages: true };
  const [gone, kept] = [reply(thought(DEEPSEEK, {}, "another")), reply(thought(DEEPSEEK))];
  const messages = [say("user", "Q"), say("user", "R"), gone, say("user", "Q"), say("user", "R"), kept, say("user", "Q"), gone];
  expect(leftOut(DEEPSEEK, messages, { options })).toEqual([["other_model", 2], ["other_model", 7]]);
});

test("Gemini names the replies whose signatures it left out, and that the thoughts never go", () => {
  const gemini = NEVER[0]!;
  const signed = new TextPart("A.", replayRecord({ protocol: "gemini", provider: "google", model: "m-2" }, { thought_signature: "s" }));
  expect(leftOut(gemini, [say("user", "Q"), reply(thought(gemini), signed), say("user", "Q")])).toEqual([
    ["other_model", 1],
    ["unsupported", null],
  ]);
});
