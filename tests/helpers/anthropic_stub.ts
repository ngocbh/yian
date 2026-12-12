/**
 * A stubbed Anthropic Messages API. `anthropicStream` writes one reply's server-sent events.
 * `PreservedThinkingApi` also checks the thinking each request sends back, as Anthropic's "Prefix
 * checks on thinking blocks" page says the models with preserved thinking do. It compares the
 * parsed JSON itself, so a test doesn't rest on the hash the adapter computes.
 */

import { isDeepStrictEqual } from "node:util";

import { NoAuth } from "../../src/llm/auth.ts";
import { RouteModel } from "../../src/llm/executor.ts";
import type { ReplayDegradedReason } from "../../src/llm/messages.ts";
import { AnthropicMessages } from "../../src/llm/protocols/anthropic_messages.ts";
import { Route } from "../../src/llm/route.ts";
import type { Send } from "../../src/platform.ts";
import type { JsonObject } from "../../src/typesys/json.ts";

/** A content block a stubbed reply streams: its start, then its deltas. */
export type StubBlock = [start: object, deltas: object[]];

/** An Anthropic Messages stream of `blocks`, each a started block and its deltas, ending with `stop`. */
export function anthropicStream(stop: string, ...blocks: StubBlock[]): string {
  const event = (type: string, data: object = {}) => `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
  const usage = { input_tokens: 10, output_tokens: 5 };
  const message = { id: "msg_1", type: "message", role: "assistant", model: "claude-opus-5-5", content: [], usage };
  return [
    event("message_start", { message }),
    ...blocks.flatMap(([start, deltas], index) => [
      event("content_block_start", { index, content_block: start }),
      ...deltas.map((delta) => event("content_block_delta", { index, delta })),
      event("content_block_stop", { index }),
    ]),
    event("message_delta", { delta: { stop_reason: stop }, usage }),
    event("message_stop"),
  ].join("");
}

/** A text block holding `text`, and its one delta. */
export const textBlock = (text: string): StubBlock => [{ type: "text", text: "" }, [{ type: "text_delta", text }]];

/** A `tool_use` block calling `name` with `args`, and its one delta. */
export const toolUse = (id: string, name: string, args: object): StubBlock => [
  { type: "tool_use", id, name, input: {} },
  [{ type: "input_json_delta", partial_json: JSON.stringify(args) }],
];

/** A signed `thinking` block, its text's delta if it shows `thinking`, and its signature's. */
export const signedThinking = (signature: string, thinking = ""): StubBlock => [
  { type: "thinking", thinking: "", signature: "" },
  [...(thinking ? [{ type: "thinking_delta", thinking }] : []), { type: "signature_delta", signature }],
];

/** A `redacted_thinking` block holding `data`. */
export const redactedThinking = (data: string): StubBlock => [{ type: "redacted_thinking", data }, []];

type Block = Record<string, unknown>;

/** A Messages request body, as the API reads it. */
export interface SentBody {
  model: string;
  system?: unknown;
  tools?: { name: string }[];
  messages: { role: string; content: string | Block[] }[];
  [key: string]: unknown;
}

/** A reply the stub gives: its stop reason, then its blocks. */
export type StubReply = [stop: string, ...blocks: StubBlock[]];

// The models the docs list under "What each model does when the prefix check fails".
export const CHECKED_MODELS = [
  "claude-fable-5-2",
  "claude-mythos-5-2",
  "claude-fable-5-1",
  "claude-mythos-5-1",
  "claude-opus-5-5",
  "claude-sonnet-5-5",
  "claude-haiku-5-5",
];

/** The signature or data a thinking block is known by, or `null` for any other block. */
const thinkingId = (block: Block): string | null =>
  block["type"] === "thinking" ? String(block["signature"]) : block["type"] === "redacted_thinking" ? String(block["data"]) : null;

/** The deltas a whole block is made of below; `finished` keeps any other as it came. */
const JOINED = ["text_delta", "thinking_delta", "signature_delta", "input_json_delta"];

/** The block a reply's stubbed `block` streams, whole, as the API wrote it, without the fields that hold their default. */
function finished([start, deltas]: StubBlock): Block {
  const { citations, caller, ...block } = start as Block;
  const joined = (key: string) => (deltas as Block[]).map((delta) => delta[key] ?? "").join("");
  const others = (deltas as Block[]).filter((delta) => !JOINED.includes(String(delta["type"])));
  if (citations) block["citations"] = citations;
  if (caller && (caller as Block)["type"] !== "direct") block["caller"] = caller;
  if (others.length > 0) block["others"] = others;
  if (block["type"] === "text") block["text"] = `${block["text"]}${joined("text")}`;
  if (block["type"] === "thinking") block["signature"] = joined("signature");
  if (block["type"] === "tool_use" && deltas.length > 0) {
    const json = joined("partial_json");
    try {
      block["input"] = JSON.parse(json);
    } catch {
      block["input"] = json;
    }
  }
  return block;
}

/** `content` as its blocks: a string is short for one text block. */
const blocksOf = (content: unknown): Block[] =>
  typeof content === "string" ? [{ type: "text", text: content }] : ((content ?? []) as Block[]);

/** `value` without any `cache_control` marker. Only a body with no data key of that name is checked here. */
function unmarked(value: unknown): unknown {
  return JSON.parse(JSON.stringify(value), (key, each) => (key === "cache_control" ? undefined : each));
}

/**
 * What the API reads of `body` before message `end`, then `own`, the blocks before a thinking block
 * in its own message, less the thinking in both, which isn't compared as content.
 */
function before(body: SentBody, end: number, own: Block[]): unknown {
  const compared = (content: unknown) => blocksOf(content).filter((block) => thinkingId(block) === null);
  return unmarked({
    system: blocksOf(body.system),
    tools: body.tools ?? [],
    messages: body.messages.slice(0, end).map(({ role, content }) => ({ role, content: compared(content) })),
    own: compared(own),
  });
}

/** Each thinking block of `body` by its signature or data, in order, a message's on one line joined by `+`. */
export function thinkingIn(body: SentBody): string[] {
  return body.messages
    .map(({ content }) => blocksOf(content).map(thinkingId).filter((id) => id !== null).join("+"))
    .filter((line) => line !== "");
}

/**
 * A stubbed Messages API that gives `replies` in turn, or the reply `replies` returns for each
 * body, and refuses, with the API's 400, a request
 * whose thinking a model with preserved thinking wrote after other `system`, `tools` or messages,
 * after other blocks of its own message, or after another thinking block. It also refuses a message with no content, and a tool call
 * without its result next.
 */
export class PreservedThinkingApi {
  /** Each request's body, the refused ones too. */
  readonly sent: SentBody[] = [];
  /** The error of each refused request. */
  readonly refused: string[] = [];
  readonly #reply: (body: SentBody) => StubReply | undefined;
  /** What came before each thinking block when a checked model wrote it, by signature or data. */
  readonly #written = new Map<string, { prefix: unknown; previous: string | null }>();

  constructor(replies: readonly StubReply[] | ((body: SentBody) => StubReply)) {
    const queue = typeof replies === "function" ? [] : [...replies];
    this.#reply = typeof replies === "function" ? replies : () => queue.shift();
  }

  /** A model on this API: `name`, with `block` as its `anthropic` block. */
  model(name = "claude-opus-5-5", options: { block?: JsonObject; onReplayDegraded?: (reason: ReplayDegradedReason) => void } = {}) {
    return new RouteModel({
      route: new Route({ provider: "anthropic", baseUrl: "https://api.example", path: "v1/messages", auth: new NoAuth() }),
      protocol: new AnthropicMessages({ model: name, provider: "anthropic", ...options }),
      send: this.send,
    });
  }

  readonly send: Send = async (_url, init) => {
    const body = JSON.parse(String(init.body)) as SentBody;
    this.sent.push(body);
    const problem = this.#problem(body);
    const reply = this.#reply(body);
    if (problem !== null || reply === undefined) {
      const message = problem ?? "no reply left";
      this.refused.push(message);
      return new Response(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message } }), { status: 400 });
    }
    if (CHECKED_MODELS.includes(body.model)) this.#sign(body, reply);
    return new Response(anthropicStream(...reply), { headers: { "content-type": "text/event-stream" } });
  };

  /** Keep what came before each thinking block of `reply`. */
  #sign(body: SentBody, reply: StubReply): void {
    const blocks = (reply.slice(1) as StubBlock[]).map(finished);
    let previous = body.messages.flatMap(({ content }) => blocksOf(content).map(thinkingId)).findLast((id) => id !== null) ?? null;
    for (const [j, block] of blocks.entries()) {
      const id = thinkingId(block);
      if (id === null) continue;
      this.#written.set(id, { prefix: before(body, body.messages.length, blocks.slice(0, j)), previous });
      previous = id;
    }
  }

  /** Why the API refuses `body`, or `null`. */
  #problem(body: SentBody): string | null {
    let previous: string | null = null;
    for (const [i, { content }] of body.messages.entries()) {
      const blocks = blocksOf(content);
      if (blocks.length === 0 || blocks.some((block) => block["type"] === "text" && String(block["text"]).trim() === "")) {
        return `messages.${i}: content must not be empty`;
      }
      const calls = blocks.filter((block) => block["type"] === "tool_use").map((block) => block["id"]);
      const results = blocksOf(body.messages[i + 1]?.content).map((block) => block["tool_use_id"]);
      if (!calls.every((id) => results.includes(id))) return `messages.${i}: tool_use without a tool_result next`;
      if (!CHECKED_MODELS.includes(body.model)) continue;
      for (const [j, block] of blocks.entries()) {
        const id = thinkingId(block);
        if (id === null) continue;
        const written = this.#written.get(id);
        const moved = written !== undefined && previous !== null && written.previous !== previous;
        previous = id;
        if (written === undefined || (!moved && isDeepStrictEqual(written.prefix, before(body, i, blocks.slice(0, j))))) continue;
        return `messages.${i}.content.${j}: Invalid \`signature\` in \`thinking\` block. The block is bound to a different conversation.`;
      }
    }
    return null;
  }
}
