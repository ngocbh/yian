/**
 * Tests for the history thinking `src/llm/protocols/anthropic_messages.ts` leaves out because
 * `system`, `tools`, an earlier message or an earlier block of its own message isn't what it was
 * when a model with preserved thinking wrote it.
 * Each conversation runs through a `RouteModel` on `PreservedThinkingApi`, which makes the
 * documented check itself and refuses a request that fails it.
 */

import { describe, expect, test } from "bun:test";

import { collect } from "../../src/llm/events.ts";
import { SSEEvent } from "../../src/llm/framing.ts";
import {
  type LeftOutReason,
  Message,
  type Part,
  ReasoningPart,
  Request,
  TextPart,
  ToolCallPart,
  ToolResultPart,
  ToolSpec,
} from "../../src/llm/messages.ts";
import { AnthropicMessages } from "../../src/llm/protocols/anthropic_messages.ts";
import { requestSha256 } from "../../src/nodes/agent/context.ts";
import { type JsonObject, type JsonValue, logJson, parseJson } from "../../src/typesys/json.ts";
import {
  anthropicStream,
  CHECKED_MODELS,
  PreservedThinkingApi,
  redactedThinking,
  signedThinking,
  type StubBlock,
  type StubReply,
  textBlock,
  thinkingIn,
  toolUse,
} from "../helpers/anthropic_stub.ts";

const OPUS = "claude-opus-5-5";

const spec = (name: string, description = `Tool ${name}.`) =>
  new ToolSpec({ name, description, parameters: { type: "object", properties: { x: { type: "string" } } } });
const LOOKUP = spec("lookup");
const SAVE = spec("save");

const user = (text: string) => new Message({ role: "user", parts: [new TextPart(text)] });
const system = (text: string) => new Message({ role: "system", parts: [new TextPart(text)] });

/** A reply of signed thinking, its text shown, then text. */
const said = (signature: string, text = "Fine."): StubReply => [
  "end_turn",
  signedThinking(signature, "Let me see."),
  textBlock(text),
];
/** A reply of signed thinking then a call to `lookup`. */
const called = (signature: string, id: string): StubReply => [
  "tool_use",
  signedThinking(signature),
  toolUse(id, "lookup", { x: "a" }),
];

/** What one request sends besides the history. */
interface Ask {
  model?: string;
  system?: string | null;
  tools?: ToolSpec[];
  block?: JsonObject;
}

/** A conversation on a `PreservedThinkingApi`, whose `history` grows by each message and reply. */
class Conversation {
  readonly api: PreservedThinkingApi;
  readonly reasons: LeftOutReason[] = [];
  history: Message[] = [];

  constructor(...replies: StubReply[]) {
    this.api = new PreservedThinkingApi(replies);
  }

  /** Send the history and `message`, and keep the reply; return the thinking the request sent back. */
  async ask(message: Message | string, { model = OPUS, system: instructions = "Be brief.", tools = [LOOKUP], block }: Ask = {}) {
    this.history.push(typeof message === "string" ? user(message) : message);
    const messages = [...(instructions === null ? [] : [system(instructions)]), ...this.history];
    const route = this.api.model(model, { block, onReplayDegraded: (reason) => this.reasons.push(reason) });
    this.history.push((await collect(route.stream(new Request({ messages, tools })))).message);
    return thinkingIn(this.api.sent.at(-1)!);
  }

  /** Answer the last reply's calls, as `ask` sends a message. */
  answer(options: Ask = {}) {
    const calls = this.history.at(-1)!.parts.filter((part) => part instanceof ToolCallPart);
    const results = calls.map(({ id, name }) => new ToolResultPart({ callId: id, name, content: "found", isError: false }));
    return this.ask(new Message({ role: "tool", parts: results }), options);
  }

  /** The content the last request sent for each assistant message. */
  assistantTurns() {
    return this.api.sent.at(-1)!.messages.filter(({ role }) => role === "assistant").map(({ content }) => content);
  }
}

describe("the stubbed API's check", () => {
  // The stub is the judge here, so it must refuse what the API refuses.
  test("it refuses thinking sent back after other instructions, and accepts it unchanged", async () => {
    const api = new PreservedThinkingApi([said("S1"), said("S2")]);
    const body = { model: OPUS, system: "A", messages: [{ role: "user", content: "Hi." }] };
    const send = (each: object) => api.send("https://api.example", { method: "POST", headers: {}, body: JSON.stringify(each) });
    await send(body);
    const turn = { role: "assistant", content: [{ type: "thinking", thinking: "", signature: "S1" }, { type: "text", text: "Fine." }] };
    const messages = [...body.messages, turn, { role: "user", content: "Go on." }];
    expect((await send({ ...body, messages })).status).toBe(200);
    expect((await send({ ...body, system: "B", messages })).status).toBe(400);
    expect(api.refused).toEqual([expect.stringContaining("messages.1.content.0: Invalid `signature`")]);
  });
});

describe("an unchanged prefix", () => {
  test("every block goes back on every request, through tool loops and turns", async () => {
    const chat = new Conversation(
      called("S1", "toolu_1"),
      ["tool_use", redactedThinking("R2"), textBlock("More."), toolUse("toolu_2", "lookup", { x: "b" })],
      ["end_turn", signedThinking("S3"), redactedThinking("R3"), textBlock("Done.")],
      said("S4"),
    );
    expect(await chat.ask("Go.")).toEqual([]);
    expect(await chat.answer()).toEqual(["S1"]);
    expect(await chat.answer()).toEqual(["S1", "R2"]);
    expect(await chat.ask("Thanks.")).toEqual(["S1", "R2", "S3+R3"]);
    expect(chat.api.refused).toEqual([]);
    expect(chat.reasons).toEqual([]);
    // Each request opens with the last one's messages, byte for byte, so its cached prefix is read.
    for (const [i, body] of chat.api.sent.slice(1).entries()) {
      const before = chat.api.sent[i]!.messages;
      expect(JSON.stringify(body.messages.slice(0, before.length))).toBe(JSON.stringify(before));
    }
  });

  test("a message joining the instructions in place keeps the thinking", async () => {
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("Hi.");
    chat.history.push(user("Go on."));
    expect(await chat.ask(system("Answer in French."))).toEqual(["S1"]);
    expect(chat.api.sent.at(-1)!.messages.map(({ role }) => role)).toEqual(["user", "assistant", "user", "system"]);
  });

  test("other request settings aren't compared", async () => {
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("Hi.", { block: { output_config: { effort: "low" } } });
    expect(await chat.ask("Go on.", { block: { output_config: { effort: "high" }, max_tokens: 9n } })).toEqual(["S1"]);
  });

  test("tools described with their keys in another order keep the thinking", async () => {
    const turned = new ToolSpec({
      name: "lookup",
      description: "Tool lookup.",
      parameters: { properties: { x: { type: "string" } }, type: "object" },
    });
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("Hi.");
    expect(await chat.ask("Go on.", { tools: [turned] })).toEqual(["S1"]);
  });

  test("the system text as a string or as one block is the same", async () => {
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("Hi.");
    expect(await chat.ask("Go on.", { block: { system: [{ type: "text", text: "Be brief." }] } })).toEqual(["S1"]);
  });

  test("a cache marker that moves keeps the thinking, wherever it sits", async () => {
    // Each block replaces `system` and `tools` whole, so only where the markers sit differs.
    const marked = (inSystem: boolean): JsonObject => {
      const marker = { cache_control: { type: "ephemeral" } };
      const tool = { name: "lookup", description: "Look up.", input_schema: { type: "object" } };
      return {
        system: [{ type: "text", text: "Be brief.", ...(inSystem ? marker : {}) }],
        tools: [{ ...tool, ...(inSystem ? {} : marker) }],
        ...marker,
      };
    };
    const chat = new Conversation(said("S1"), said("S2"), said("S3"));
    await chat.ask("Hi.", { block: marked(true) });
    expect(await chat.ask("Go on.", { block: marked(false) })).toEqual(["S1"]);
    expect(await chat.ask("And?", { block: { ...marked(true), cache_control: null } })).toEqual(["S1", "S2"]);
  });
});

describe("changed instructions or tools", () => {
  const changes: [string, Ask][] = [
    ["the system text", { system: "Be thorough." }],
    ["a system text taken out", { system: null }],
    ["a tool added", { tools: [LOOKUP, SAVE] }],
    ["a tool's description", { tools: [spec("lookup", "Look up.")] }],
    ["a tool's schema", { tools: [new ToolSpec({ name: "lookup", description: "Tool lookup.", parameters: {} })] }],
  ];
  for (const [name, change] of changes) {
    test(`${name}: the thinking before it stays out, and the thinking after it goes back`, async () => {
      const chat = new Conversation(said("S1"), said("S2"), said("S3"), said("S4"), said("S5"));
      await chat.ask("One.");
      expect(await chat.ask("Two.")).toEqual(["S1"]);
      expect(await chat.ask("Three.", change)).toEqual([]);
      expect(chat.reasons).toEqual(["other_prefix", "other_prefix"]);
      expect(await chat.ask("Four.", change)).toEqual(["S3"]);
      expect(await chat.ask("Five.", change)).toEqual(["S3", "S4"]);
      expect(chat.api.refused).toEqual([]);
    });
  }

  test("a block that is out stays out when the first instructions come back", async () => {
    const chat = new Conversation(said("S1"), said("S2"), said("S3"), said("S4"));
    await chat.ask("One.");
    expect(await chat.ask("Two.", { system: "Be thorough." })).toEqual([]);
    // S1 was written after these instructions, but S2, which is stale now, was written without it.
    expect(await chat.ask("Three.")).toEqual([]);
    expect(await chat.ask("Four.")).toEqual(["S3"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("a message loses all of its thinking, signed and redacted, and keeps its text and calls", async () => {
    const chat = new Conversation(
      ["tool_use", signedThinking("S1"), redactedThinking("R1"), textBlock("Looking."), toolUse("toolu_1", "lookup", { x: "a" })],
      said("S2", "Found."),
      said("S3"),
    );
    await chat.ask("Go.");
    await chat.answer();
    expect(await chat.ask("And?", { system: "Be thorough." })).toEqual([]);
    expect(chat.assistantTurns()).toEqual([
      [{ type: "text", text: "Looking." }, { type: "tool_use", id: "toolu_1", name: "lookup", input: { x: "a" } }],
      // One lone text goes as a string, as it does for a reply that had no thinking.
      "Found.",
    ]);
    expect(chat.api.refused).toEqual([]);
  });

  test("thinking that is only redacted is left out too", async () => {
    const redacted = (data: string): StubReply => ["end_turn", redactedThinking(data), textBlock("Fine.")];
    const chat = new Conversation(redacted("R1"), redacted("R2"), redacted("R3"));
    await chat.ask("One.");
    expect(await chat.ask("Two.")).toEqual(["R1"]);
    expect(await chat.ask("Three.", { system: "Be thorough." })).toEqual([]);
    expect(chat.api.refused).toEqual([]);
  });

  test("in an open tool loop the thinking is left out, and the call still goes with its result", async () => {
    const chat = new Conversation(called("S1", "toolu_1"), called("S2", "toolu_2"), said("S3"));
    await chat.ask("Go.");
    expect(await chat.answer({ tools: [LOOKUP, SAVE] })).toEqual([]);
    const call = (id: string) => ({ type: "tool_use", id, name: "lookup", input: { x: "a" } });
    const result = (id: string) => [{ type: "tool_result", content: "found", tool_use_id: id, is_error: false }];
    expect(chat.api.sent.at(-1)!.messages).toEqual([
      { role: "user", content: "Go." },
      { role: "assistant", content: [call("toolu_1")] },
      { role: "user", content: result("toolu_1") },
    ]);
    // The loop goes on, and the thinking written since goes back while its call is open.
    expect(await chat.answer({ tools: [LOOKUP, SAVE] })).toEqual(["S2"]);
    expect(chat.api.refused).toEqual([]);
  });
});

describe("a changed earlier message", () => {
  test("a history cut at the front leaves out the kept turns' thinking", async () => {
    const chat = new Conversation(said("S1"), said("S2"), said("S3"), said("S4"));
    await chat.ask("One.");
    await chat.ask("Two.");
    chat.history = chat.history.slice(2);
    expect(await chat.ask("Three.")).toEqual([]);
    expect(await chat.ask("Four.")).toEqual(["S3"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("a request that sends the calls as text leaves out the thinking after the first of them", async () => {
    const chat = new Conversation(called("S1", "toolu_1"), said("S2"), said("S3"), said("S4"));
    await chat.ask("Go.");
    await chat.answer();
    expect(await chat.ask("And?", { tools: [] })).toEqual([]);
    expect(chat.assistantTurns()[0]).toBe('Called the tool lookup (call id toolu_1) with {"x":"a"}.');
    // The next request sends the same texts, so what was written after them goes back.
    expect(await chat.ask("Then?", { tools: [] })).toEqual(["S3"]);
    expect(chat.api.refused).toEqual([]);
  });
});

describe("a reply whose own blocks don't all go back as written", () => {
  const call = (id: string) => toolUse(id, "lookup", { x: "a" });
  const search: StubBlock[] = [
    [{ type: "server_tool_use", id: "srvtoolu_1", name: "web_search", input: { query: "q" } }, []],
    [{ type: "web_search_tool_result", tool_use_id: "srvtoolu_1", content: [] }, []],
  ];
  const found = (delta: object): StubBlock => [{ type: "text", text: "" }, [{ type: "text_delta", text: "Found." }, delta]];
  const citation = { type: "page_location" };
  const started = (field: object): StubBlock => [{ type: "tool_use", id: "toolu_0", name: "lookup", input: {}, ...field }, []];
  const cut: StubBlock = [{ type: "tool_use", id: "toolu_0", name: "lookup", input: {} }, [{ type: "input_json_delta", partial_json: '{"x": ' }]];
  const replies: [string, StubBlock[]][] = [
    ["a whitespace text", [textBlock("\n\n")]],
    ["an empty text", [[{ type: "text", text: "" }, []]]],
    ["a server tool's blocks", search],
    ["a block of an unknown type", [[{ type: "new_block", id: "new_1" }, []]]],
    ["a text with a citation", [found({ type: "citations_delta", citation })]],
    ["a text that starts with a citation", [[{ type: "text", text: "Found.", citations: [citation] }, []]]],
    ["a delta of an unknown type", [found({ type: "new_delta", extra: 1 })]],
    ["a call made by code", [started({ caller: { type: "code_execution_20260120", tool_id: "srvtoolu_1" } })]],
    ["a toolset's call", [started({ toolset_name: "files" })]],
    ["a call whose arguments don't parse", [cut]],
    ["a call with an id the API refuses", [call("toolu 0")]],
  ];
  for (const [name, blocks] of replies) {
    test(`${name}: the thinking after it never goes back, and the thinking before it does`, async () => {
      const after = [signedThinking("P2"), redactedThinking("Q2"), call("toolu_2"), signedThinking("P3"), call("toolu_3")];
      const chat = new Conversation(
        called("S1", "toolu_1"),
        ["tool_use", signedThinking("S2"), ...blocks, ...after],
        said("S3"),
        said("S4"),
      );
      await chat.ask("Go.");
      await chat.answer();
      expect(await chat.answer()).toEqual(["S1", "S2"]);
      expect(await chat.ask("And?")).toEqual(["S1", "S2", "S3"]);
      expect(chat.api.refused).toEqual([]);
      // Once in each request after that reply. Nothing changed since it, so no prefix is at fault.
      expect(chat.reasons).toEqual(["unusable", "unusable"]);
    });
  }

  test("thinking after such a block stays out when it is the history's only thinking", async () => {
    const chat = new Conversation(["tool_use", textBlock(" "), signedThinking("P1"), call("toolu_1")], said("S2"));
    await chat.ask("Go.");
    expect(await chat.answer()).toEqual([]);
    expect(chat.assistantTurns()).toEqual([[{ type: "tool_use", id: "toolu_1", name: "lookup", input: { x: "a" } }]]);
    expect(chat.api.refused).toEqual([]);
    expect(chat.reasons).toEqual(["unusable"]);
  });

  test("fields that hold their default don't count", async () => {
    const plain: StubBlock = [{ type: "text", text: "", citations: null }, [{ type: "text_delta", text: "Looking." }]];
    const chat = new Conversation(
      ["tool_use", plain, started({ caller: { type: "direct" } }), signedThinking("S1"), call("toolu_1")],
      said("S2"),
    );
    await chat.ask("Go.");
    expect(await chat.answer()).toEqual(["S1"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("a delta of an unknown type inside thinking doesn't count, so the thinking next to it goes with it", async () => {
    const [start, deltas] = signedThinking("S1");
    const chat = new Conversation(
      ["tool_use", [start, [{ type: "new_delta", extra: 1 }, ...deltas]], redactedThinking("R1"), textBlock("Looking."), signedThinking("P1"), call("toolu_1")],
      said("S2"),
    );
    await chat.ask("Go.");
    expect(await chat.answer()).toEqual(["S1+R1+P1"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("thinking after a text of its own reply goes when the system text changes", async () => {
    const chat = new Conversation(["tool_use", textBlock("Looking."), signedThinking("S1"), call("toolu_1")], said("S2"));
    await chat.ask("Go.");
    expect(await chat.answer({ system: "Be thorough." })).toEqual([]);
    expect(chat.reasons).toEqual(["other_prefix"]);
  });

  test("thinking after a call stays when the log's JSON brings the call's arguments back in another order", async () => {
    const chat = new Conversation(
      ["tool_use", toolUse("toolu_0", "lookup", { b: 1, a: 2 }), signedThinking("P1"), call("toolu_1")],
      said("S2"),
    );
    await chat.ask("Go.");
    chat.history = chat.history.map((message) => Message.fromJSON(parseJson(logJson(message.toJSON()), "plain")));
    expect(Object.keys((chat.history[1]!.parts[0] as ToolCallPart).arguments!)).toEqual(["a", "b"]);
    expect(await chat.answer()).toEqual(["P1"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("text and calls that do go back keep all of the thinking between them", async () => {
    const chat = new Conversation(
      ["tool_use", signedThinking("S1"), textBlock("Looking."), signedThinking("P1"), call("toolu_1"), signedThinking("Q1"), call("toolu_2")],
      said("S2"),
      said("S3"),
    );
    await chat.ask("Go.");
    expect(await chat.answer()).toEqual(["S1+P1+Q1"]);
    expect(await chat.ask("And?")).toEqual(["S1+P1+Q1", "S2"]);
    expect(chat.reasons).toEqual([]);
    expect(chat.api.refused).toEqual([]);
  });

  const edits: [string, StubBlock, Part][] = [
    ["text", textBlock("Looking."), new TextPart("Edited.")],
    ["call", call("toolu_0"), new ToolCallPart({ id: "toolu_0", name: "lookup", arguments: { x: "b" } })],
  ];
  test.each(edits)("a %s a flow edits before a thinking block of its own message makes it stale", async (_, block, edited) => {
    const chat = new Conversation(["tool_use", signedThinking("S1"), block, signedThinking("P1"), call("toolu_1")], said("S2"));
    await chat.ask("Go.");
    const { parts, protocol, providerPayload } = chat.history[1]!;
    const changed = [parts[0]!, edited, ...parts.slice(2)];
    chat.history[1] = new Message({ role: "assistant", parts: changed, protocol, providerPayload });
    expect(await chat.answer()).toEqual([]);
    expect(chat.reasons).toEqual(["other_prefix"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("a model without the check gets that thinking too, as before", async () => {
    const chat = new Conversation(["tool_use", signedThinking("S1"), textBlock("\n\n"), signedThinking("P1"), call("toolu_1")], said("S2"));
    await chat.ask("Go.");
    expect(await chat.answer({ model: "claude-opus-5" })).toEqual(["S1+P1"]);
    expect(chat.reasons).toEqual([]);
  });
});

describe("a record without the key", () => {
  /** The same message with each thinking record as it was written before records held the key. */
  function unkeyed(message: Message): Message {
    const parts = message.parts.map((part) => {
      if (!(part instanceof ReasoningPart)) return part;
      const { prefix_sha256: _, ...record } = part.providerPayload!;
      return new ReasoningPart(part.text, record);
    });
    return new Message({ role: message.role, parts, protocol: message.protocol, providerPayload: message.providerPayload });
  }

  test("it is sent whatever changed, with the requests otherwise as they were", async () => {
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("One.");
    chat.history = chat.history.map(unkeyed);
    const request = new Request({ messages: [system("Be thorough."), ...chat.history, user("Two.")], tools: [LOOKUP] });
    const body = new AnthropicMessages({ model: OPUS, provider: "anthropic" }).buildBody(request);
    expect(body["messages"]).toEqual([
      { role: "user", content: "One." },
      { role: "assistant", content: [{ type: "thinking", thinking: "Let me see.", signature: "S1" }, { type: "text", text: "Fine." }] },
      { role: "user", content: "Two." },
    ]);
  });

  test("it goes out with a later block that is stale, so no gap is left between blocks", async () => {
    const chat = new Conversation(said("S1"), said("S2"), said("S3"));
    await chat.ask("One.");
    chat.history = chat.history.map(unkeyed);
    expect(await chat.ask("Two.")).toEqual(["S1"]);
    expect(await chat.ask("Three.", { system: "Be thorough." })).toEqual([]);
    expect(chat.api.refused).toEqual([]);
  });
});

describe("which models", () => {
  for (const model of CHECKED_MODELS) {
    test(`${model} gets no stale thinking`, async () => {
      const chat = new Conversation(said("S1"), said("S2"), said("S3"));
      await chat.ask("One.", { model });
      expect(await chat.ask("Two.", { model })).toEqual(["S1"]);
      expect(await chat.ask("Three.", { model, system: "Be thorough." })).toEqual([]);
      expect(chat.api.refused).toEqual([]);
    });
  }

  for (const model of ["claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-opus-4-5"]) {
    test(`${model}, which makes no such check, gets all the thinking, and its records hold no key`, async () => {
      const chat = new Conversation(said("S1"), said("S2"), said("S3"));
      await chat.ask("One.", { model });
      expect(await chat.ask("Two.", { model, system: "Be thorough." })).toEqual(["S1"]);
      expect(await chat.ask("Three.", { model, tools: [SAVE] })).toEqual(["S1", "S2"]);
      expect(chat.reasons).toEqual([]);
      const records = chat.history.flatMap(({ parts }) => parts).filter((part) => part instanceof ReasoningPart);
      expect(records.map((part) => Object.keys(part.providerPayload!))).toEqual(
        records.map(() => ["kind", "v", "provider", "model", "signature"]),
      );
    });
  }

  test("a checked model's thinking goes to a model without the check whatever changed, and is left out back on the first", async () => {
    const chat = new Conversation(said("S1"), said("S2"), said("S3"));
    await chat.ask("One.");
    expect(await chat.ask("Two.", { model: "claude-opus-5", system: "Be thorough." })).toEqual(["S1"]);
    expect(await chat.ask("Three.", { system: "Be thorough." })).toEqual(["S2"]);
    expect(chat.api.refused).toEqual([]);
  });

  test("another model's thinking isn't checked, so it goes to a checked model whatever changed", async () => {
    const chat = new Conversation(said("S1"), said("S2"));
    await chat.ask("One.", { model: "claude-opus-5" });
    expect(await chat.ask("Two.", { system: "Be thorough." })).toEqual(["S1"]);
    expect(chat.reasons).toEqual([]);
  });
});

describe("the neutral request", () => {
  test("leaving thinking out changes neither the request nor its digest", async () => {
    const chat = new Conversation(said("S1"));
    await chat.ask("One.");
    const request = new Request({ messages: [system("Be thorough."), ...chat.history, user("Two.")], tools: [LOOKUP] });
    const digest = requestSha256(request);
    const protocol = new AnthropicMessages({ model: OPUS, provider: "anthropic" });
    expect(protocol.buildBody(request)).toEqual(protocol.buildBody(request));
    expect(requestSha256(request)).toBe(digest);
    expect(chat.history[1]!.parts[0]).toBeInstanceOf(ReasoningPart);
  });
});

describe("the key a thinking record holds", () => {
  const BODY: JsonObject = {
    model: OPUS,
    system: [{ type: "text", text: "Be brief." }],
    tools: [
      { name: "lookup", description: "Look up.", input_schema: { type: "object", properties: {} } },
      { name: "save", description: "Save.", input_schema: { type: "object", properties: {} } },
    ],
    messages: [
      { role: "user", content: "Go." },
      { role: "assistant", content: [{ type: "text", text: "Looking." }, { type: "tool_use", id: "t", name: "lookup", input: {} }] },
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "t", content: [{ type: "text", text: "found" }], is_error: false },
          { type: "text", text: "First." },
          { type: "text", text: "Second." },
        ],
      },
      { role: "system", content: [{ type: "text", text: "Be kind." }, { type: "text", text: "Be fair." }] },
    ],
  };
  const REPLY: StubReply = ["end_turn", signedThinking("S1"), redactedThinking("R1"), textBlock("Fine.")];

  /** The records of `reply`'s parts, parsed as the answer to `body`. */
  async function records(body: JsonObject | null, reply = REPLY, model = OPUS): Promise<(JsonObject | null)[]> {
    const events = anthropicStream(...reply).split("\n\n").filter(Boolean);
    async function* frames() {
      for (const event of events) yield new SSEEvent({ data: event.slice(event.indexOf("data: ") + 6) });
    }
    const { message } = await collect(new AnthropicMessages({ model, provider: "anthropic" }).parse(frames(), body));
    return message.parts.map((part) => part.providerPayload ?? null);
  }
  const key = async (body: JsonObject) => (await records(body))[0]!["prefix_sha256"];

  test("a signed and a redacted block's records hold the same SHA-256", async () => {
    const envelope = { kind: "anthropic_messages", v: 1n, provider: "anthropic", model: OPUS };
    const prefix_sha256 = expect.stringMatching(/^[0-9a-f]{64}$/);
    const [signed, redacted, text] = await records(BODY);
    expect(signed).toEqual({ ...envelope, signature: "S1", prefix_sha256 });
    expect(redacted).toEqual({ ...envelope, redacted: "R1", prefix_sha256 });
    expect(redacted!["prefix_sha256"]).toBe(signed!["prefix_sha256"]!);
    expect(text).toBeNull();
  });

  test("there is none for unsigned thinking, for a model without the check, or when no body is given", async () => {
    const unsigned: StubReply = ["end_turn", signedThinking(""), textBlock("Fine.")];
    expect(Object.keys((await records(BODY, unsigned))[0]!)).toEqual(["kind", "v", "provider", "model"]);
    for (const read of [await records(BODY, REPLY, "claude-opus-5"), await records(null)]) {
      expect(Object.keys(read[0]!)).toEqual(["kind", "v", "provider", "model", "signature"]);
    }
  });

  /** `BODY` with `change` made to a copy of it. */
  function changed(change: (body: Record<string, any>) => void): JsonObject {
    const body = structuredClone(BODY) as Record<string, any>;
    change(body);
    return body as JsonObject;
  }
  const MARKER = { type: "ephemeral", ttl: "1h" };

  const same: [string, (body: Record<string, any>) => void][] = [
    ["the system text as a string", (body) => (body["system"] = "Be brief.")],
    ["a message's text as one block", (body) => (body["messages"][0].content = [{ type: "text", text: "Go." }])],
    ["a marker on the body", (body) => (body["cache_control"] = MARKER)],
    ["a marker on a system block", (body) => (body["system"][0].cache_control = MARKER)],
    ["a marker on a tool", (body) => (body["tools"][0].cache_control = MARKER)],
    ["a marker on a message's block", (body) => (body["messages"][1].content[1].cache_control = MARKER)],
    ["a marker inside a tool result", (body) => (body["messages"][2].content[0].content[0].cache_control = MARKER)],
    ["the keys in another order", (body) => (body["tools"][0] = Object.fromEntries(Object.entries(body["tools"][0]).reverse()))],
    ["history thinking", (body) => body["messages"][1].content.unshift({ type: "thinking", thinking: "", signature: "S0" })],
    ["history thinking with its text", (body) => body["messages"][1].content.unshift({ type: "thinking", thinking: "Hm.", signature: "S0" })],
    ["redacted history thinking", (body) => body["messages"][1].content.unshift({ type: "redacted_thinking", data: "R0" })],
    ["another setting", (body) => (body["tool_choice"] = { type: "none" })],
    ["another model", (body) => (body["model"] = "claude-sonnet-5-5")],
  ];
  test.each(same)("it is the same with %s", async (_, change) => {
    expect(await key(changed(change))).toBe((await key(BODY))!);
  });

  const different: [string, (body: Record<string, any>) => void][] = [
    ["another system text", (body) => (body["system"][0].text = "Be thorough.")],
    ["a space at the end of the system text", (body) => (body["system"][0].text += " ")],
    ["a system string that starts with a line break", (body) => (body["system"] = "\nBe brief.")],
    ["no system text", (body) => delete body["system"]],
    ["no tools", (body) => delete body["tools"]],
    ["the tools in another order", (body) => body["tools"].reverse()],
    ["a strict tool", (body) => (body["tools"][0].strict = true)],
    ["a tool's parameter named cache_control", (body) => (body["tools"][0].input_schema.properties.cache_control = MARKER)],
    ["a call's argument named cache_control", (body) => (body["messages"][1].content[1].input.cache_control = MARKER)],
    ["another earlier message", (body) => (body["messages"][0].content = "Stop.")],
    ["another role", (body) => (body["messages"][0].role = "system")],
    ["another assistant text", (body) => (body["messages"][1].content[0].text = "Searching.")],
    ["a message's blocks in another order", (body) => body["messages"][1].content.reverse()],
    ["another call id", (body) => (body["messages"][1].content[1].id = "u")],
    ["another tool result", (body) => (body["messages"][2].content[0].content[0].text = "[cleared]")],
    ["another result id", (body) => (body["messages"][2].content[0].tool_use_id = "u")],
    ["a result turned into an error", (body) => (body["messages"][2].content[0].is_error = true)],
    ["two texts joined into one", (body) => body["messages"][2].content.splice(1, 2, { type: "text", text: "First.\nSecond." })],
    ["a message split in two", (body) => body["messages"].splice(3, 0, { role: "user", content: body["messages"][2].content.splice(1) })],
    ["a message's only texts joined into one", (body) => (body["messages"][3].content = "Be kind.\nBe fair.")],
    ["another system message", (body) => (body["messages"][3].content = "Be harsh.")],
    ["one message fewer", (body) => body["messages"].pop()],
  ];
  test.each(different)("it differs with %s", async (_, change) => {
    expect(await key(changed(change))).not.toBe((await key(BODY))!);
  });

  test("thinking later in a reply holds the hash of the blocks before it too", async () => {
    const [first, , second, third] = await records(BODY, [
      "end_turn",
      signedThinking("S1"),
      textBlock("Fine."),
      signedThinking("S2"),
      redactedThinking("R2"),
      textBlock("Done."),
    ]);
    expect(second!["prefix_sha256"]).not.toBe(first!["prefix_sha256"]!);
    expect(third!["prefix_sha256"]).toBe(second!["prefix_sha256"]!);
  });

  test("thinking after a block that doesn't go back as written holds its signature and a null hash", async () => {
    const [first, , second] = await records(BODY, ["end_turn", signedThinking("S1"), textBlock(" "), signedThinking("S2"), textBlock("Done.")]);
    expect(first!["prefix_sha256"]).toEqual(expect.any(String));
    expect(second).toMatchObject({ signature: "S2", prefix_sha256: null });
  });

  test("a key that is neither a string nor null makes the record malformed, like any field that can't be read", () => {
    const envelope = { kind: "anthropic_messages", v: 1n, provider: "anthropic", model: OPUS };
    const sent = (record: JsonObject): [JsonValue, LeftOutReason[]] => {
      const reasons: LeftOutReason[] = [];
      const reply = new Message({ role: "assistant", parts: [new ReasoningPart("", record), new TextPart("Fine.")] });
      const protocol = new AnthropicMessages({ model: OPUS, provider: "anthropic", onReplayDegraded: (reason) => reasons.push(reason) });
      const body = protocol.buildBody(new Request({ messages: [user("Hi."), reply, user("Go on.")] }));
      return [(body["messages"] as JsonObject[])[1]!["content"]!, reasons];
    };
    expect(sent({ ...envelope, signature: "S1", prefix_sha256: 1n })).toEqual(["Fine.", ["malformed"]]);
    expect(sent({ ...envelope, prefix_sha256: "a".repeat(64) })).toEqual(["Fine.", ["malformed"]]);
  });
});
