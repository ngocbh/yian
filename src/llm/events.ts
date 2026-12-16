/**
 * Stream events a model emits, and how they add up to a `Response`.
 *
 * An adapter turns a provider's stream into these events: deltas per part index, an
 * authoritative `PartDone` per part when the provider gives one, usage, and one `Finish`
 * last. Each event has a `type` discriminant equal to its class name. `ReplyAssembler` and
 * `collect` assemble them into a `Response`; `EventStream` is the iterator a `ChatModel`
 * returns, which owns and closes the underlying connection.
 */

import { current } from "../defaults.ts";
import { YianRangeError, YianTypeError } from "../typesys/errors.ts";
import { JSONBoundError, JSONDecodeError, type JsonObject, type JsonValue, parseJson } from "../typesys/json.ts";
import { encodeBody } from "./body.ts";
import { parseReceivedJson, ProviderError } from "./errors.ts";
import {
  checkJsonValue,
  isPart,
  Message,
  MessageFormatError,
  ReasoningPart,
  Response,
  TextPart,
  ToolCallPart,
  typeName,
  type Part,
  type Request,
  type Usage,
} from "./messages.ts";

/** More text for the text part at `index`. */
export class TextDelta {
  readonly type = "TextDelta" as const;
  /** The part's position in the reply. */
  readonly index: number;
  /** The new text. */
  readonly text: string;

  constructor(index: number, text: string) {
    this.index = index;
    this.text = text;
  }
}

/** More reasoning text for the reasoning part at `index`. */
export class ReasoningDelta {
  readonly type = "ReasoningDelta" as const;
  /** The part's position in the reply. */
  readonly index: number;
  /** The new text. */
  readonly text: string;

  constructor(index: number, text: string) {
    this.index = index;
    this.text = text;
  }
}

/** More of the tool call at `index`. */
export class ToolCallDelta {
  readonly type = "ToolCallDelta" as const;
  /** The part's position in the reply. */
  readonly index: number;
  /** The call id, when this delta carries it. */
  readonly id: string | null;
  /** The tool name, when this delta carries it. */
  readonly name: string | null;
  /** More arguments text. */
  readonly arguments: string;

  constructor(options: { index: number; id: string | null; name: string | null; arguments: string }) {
    this.index = options.index;
    this.id = options.id;
    this.name = options.name;
    // Read as a property: a binding named `arguments` is a SyntaxError in strict code.
    this.arguments = options.arguments;
  }
}

/** The final part at `index`; it replaces whatever its deltas built. */
export class PartDone {
  readonly type = "PartDone" as const;
  /** The part's position in the reply. */
  readonly index: number;
  /** The complete part. */
  readonly part: Part;

  constructor(index: number, part: Part) {
    this.index = index;
    this.part = part;
  }
}

/** Token counts so far; the last report wins. */
export class UsageReport {
  readonly type = "UsageReport" as const;
  /** The counts. */
  readonly usage: Usage;

  constructor(usage: Usage) {
    this.usage = usage;
  }
}

/** The reply ended; a stream's last event. */
export class Finish {
  readonly type = "Finish" as const;
  /** The finish reason, e.g. `stop` or `tool_calls`. */
  readonly reason: string | null;
  /** The provider's id for the reply. */
  readonly responseId: string | null;
  /** The adapter's protocol id, for `Message.protocol`. */
  readonly protocol: string | null;
  /** Message-level opaque data, for `Message.providerPayload`. */
  readonly providerPayload: JsonObject | null;

  constructor(options: {
    reason: string | null;
    responseId?: string | null;
    protocol?: string | null;
    providerPayload?: JsonObject | null;
  }) {
    this.reason = options.reason;
    this.responseId = options.responseId ?? null;
    this.protocol = options.protocol ?? null;
    this.providerPayload = options.providerPayload ?? null;
  }
}

/** One stream event. */
export type Event = TextDelta | ReasoningDelta | ToolCallDelta | PartDone | UsageReport | Finish;

/** Return `text` with each raw U+0000 to U+001F inside a JSON string escaped as `\u00XX`. */
function escapeControls(text: string): string {
  let out = "";
  let start = 0;
  let inString = false;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (!inString) {
      if (code === 0x22) inString = true;
    } else if (code === 0x5c) {
      // The escaped character can't end the string.
      i++;
    } else if (code === 0x22) {
      inString = false;
    } else if (code < 0x20) {
      out += text.slice(start, i) + "\\u" + code.toString(16).padStart(4, "0");
      start = i + 1;
    }
  }
  return out + text.slice(start);
}

/**
 * Parse a tool call's complete arguments text.
 *
 * An empty text is an empty object. Otherwise the text must be a JSON object that
 * `parseReceivedJson` reads within its bounds (ints as `bigint`; no `NaN` or `Infinity`,
 * overflowing float, duplicate key or unpaired surrogate), nested at most
 * `current().maxValueNesting` levels. Raw control characters such as tabs and newlines are
 * accepted inside strings.
 *
 * @param text The arguments text as the model sent it.
 * @returns `[object, null]` on success, `[null, text]` on any failure, so the caller can
 *   apply its own checks to the raw text.
 */
export function parseArguments(text: string): [JsonObject | null, string | null] {
  if (text === "") return [{}, null];
  try {
    // Models send raw tabs and newlines inside string values, which the provider SDKs
    // accept; a strict parse would reject working calls.
    const value = parseReceivedJson(escapeControls(text));
    if (typeof value !== "object" || value === null || Array.isArray(value)) return [null, text];
    // `parseJson` already refuses everything else `checkJsonValue` does, at any depth.
    checkJsonValue(value, "");
    return [value, null];
  } catch (error) {
    if (error instanceof JSONDecodeError || error instanceof MessageFormatError) return [null, text];
    throw error;
  }
}

/**
 * Read a tool call's complete arguments that a provider sent as JSON, not as text, as
 * `parseReceivedJson` read them: an object nested at most `current().maxValueNesting` levels.
 *
 * @returns As `parseArguments`: `[null, text]`, the value's JSON text, for any other value.
 */
export function readArguments(value: JsonValue): [JsonObject | null, string | null] {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return [null, encodeBody(value)];
  try {
    checkJsonValue(value, "");
    return [value, null];
  } catch (error) {
    if (error instanceof MessageFormatError) return [null, encodeBody(value)];
    throw error;
  }
}

/**
 * A text `parseDeepArguments` stopped at the received value bound after it had nested past
 * `YIAN_MAX_VALUE_NESTING`: too deep either way, but with no value built to say where.
 */
export class ArgumentsTooDeepError extends YianRangeError {
  override name = "ArgumentsTooDeepError";
  /** The nesting limit the text passed. */
  readonly limit: number;

  constructor(limit: number) {
    super(`value nests deeper than ${limit} levels, the limit for a yian value (each record and list is a level)`);
    this.limit = limit;
  }
}

/**
 * Parse a tool call's arguments text, or a structured reply's, for a caller that checks the depth
 * of the object itself: as `parseArguments`, but at any depth, within only the received value
 * bound (`YIAN_MAX_RECEIVED_JSON_VALUES`), so the caller can say where a deep value passes
 * `YIAN_MAX_VALUE_NESTING`.
 *
 * @returns The object; `null` when the text is not one, or holds more values than the bound.
 * @throws {ArgumentsTooDeepError} The value bound stopped the read after the text had nested past
 *   the limit.
 */
export function parseDeepArguments(text: string): JsonObject | null {
  if (text === "") return {};
  const escaped = escapeControls(text);
  const maxValues = current().maxReceivedJsonValues;
  try {
    const value = parseJson(escaped, "plain", { maxValues });
    return typeof value === "object" && value !== null && !Array.isArray(value) ? value : null;
  } catch (error) {
    if (!(error instanceof JSONDecodeError)) throw error;
    if (error instanceof JSONBoundError) {
      // Read again up to the nesting limit, so the bound the text passes first decides.
      const limit = current().maxValueNesting;
      try {
        parseJson(escaped, "plain", { maxValues, maxDepth: limit });
      } catch (again) {
        if (again instanceof JSONBoundError && again.bound === "depth") throw new ArgumentsTooDeepError(limit);
      }
    }
    return null;
  }
}

/**
 * Return a finished part as the limits in force here read it: a call whose arguments nest past
 * `current().maxValueNesting`, as one a host's model built under a higher limit can, keeps only
 * their text.
 */
function donePart(part: Part): Part {
  if (!(part instanceof ToolCallPart) || part.arguments === null) return part;
  const { id, name, providerPayload } = part;
  const [args, text] = readArguments(part.arguments);
  if (args !== null) return part;
  return new ToolCallPart({ id, name, arguments: null, rawArguments: part.rawArguments ?? text, providerPayload });
}

/** The deltas seen so far at one index. */
interface Assembly {
  kind: "TextDelta" | "ReasoningDelta" | "ToolCallDelta";
  chunks: string[];
  id: string | null;
  name: string | null;
}

/**
 * Build the part the deltas at `index` describe.
 *
 * @throws {ProviderError} A tool call has no id or no name (kind `protocol`).
 * @throws {MessageFormatError} The joined text is not valid, e.g. it has an unpaired surrogate.
 */
function assemblyPart(assembly: Assembly, index: number): Part {
  const text = assembly.chunks.join("");
  if (assembly.kind === "TextDelta") return new TextPart(text);
  if (assembly.kind === "ReasoningDelta") return new ReasoningPart(text);
  if (assembly.id === null) throw new ProviderError("protocol", `tool call ${index} has no id`);
  if (assembly.name === null) throw new ProviderError("protocol", `tool call ${index} has no name`);
  const [args, raw] = parseArguments(text);
  return new ToolCallPart({ id: assembly.id, name: assembly.name, arguments: args, rawArguments: raw });
}

/**
 * Assembles a reply from its stream events, added in stream order.
 *
 * Parts are ordered by index. A `PartDone` part wins, as `donePart` reads it; otherwise the part
 * is built from its deltas, with a tool call's id and name taken from the first non-`null` value
 * and its arguments parsed by `parseArguments`. The stream must end with exactly one `Finish`.
 */
export class ReplyAssembler {
  #added = false;
  #done = new Map<number, Part>();
  #assemblies = new Map<number, Assembly>();
  #usage: Usage | null = null;
  #finish: Finish | null = null;

  /**
   * Add the next event.
   *
   * @throws {TypeError} `event` is not a stream event.
   * @throws {Error} An event follows the `Finish`, or one index has deltas of different kinds.
   */
  add(event: Event): void {
    const value: unknown = event;
    if (
      !(
        value instanceof TextDelta ||
        value instanceof ReasoningDelta ||
        value instanceof ToolCallDelta ||
        value instanceof PartDone ||
        value instanceof UsageReport ||
        value instanceof Finish
      )
    ) {
      throw new YianTypeError(`not a stream event: ${typeName(value)}`);
    }
    if (this.#finish !== null) throw new Error("event after finish");
    this.#added = true;
    if (event instanceof PartDone) {
      this.#done.set(event.index, donePart(event.part));
    } else if (event instanceof UsageReport) {
      this.#usage = event.usage;
    } else if (event instanceof Finish) {
      this.#finish = event;
    } else {
      let assembly = this.#assemblies.get(event.index);
      if (assembly === undefined) {
        assembly = { kind: event.type, chunks: [], id: null, name: null };
        this.#assemblies.set(event.index, assembly);
      } else if (assembly.kind !== event.type) {
        throw new Error(`index ${event.index} mixes ${assembly.kind} and ${event.type}`);
      }
      if (event instanceof ToolCallDelta) {
        assembly.chunks.push(event.arguments);
        assembly.id ??= event.id;
        assembly.name ??= event.name;
      } else {
        assembly.chunks.push(event.text);
      }
    }
  }

  /**
   * Return the reply. The message's protocol and provider payload, the finish reason and the
   * response id come from the `Finish`; usage comes from the last `UsageReport`.
   *
   * @throws {ProviderError} No `Finish` arrived (kind `incomplete`, retryable), or a tool call
   *   built from deltas has no id or no name (kind `protocol`).
   * @throws {MessageFormatError} A part built from deltas holds text that is not valid (for
   *   example an unpaired surrogate), so it could never be sent back.
   */
  response(): Response {
    const finish = this.#finish;
    if (finish === null) {
      throw new ProviderError("incomplete", "the stream ended before its finish event", { retryable: true });
    }
    const parts = this.#indices().map((index) => this.#done.get(index) ?? assemblyPart(this.#assemblies.get(index)!, index));
    const message = new Message({
      role: "assistant",
      parts,
      protocol: finish.protocol,
      providerPayload: finish.providerPayload,
    });
    return new Response({ message, usage: this.#usage, finishReason: finish.reason, responseId: finish.responseId });
  }

  /**
   * Return an assistant message of the parts that arrived so far, or `null` before any event:
   * done parts, text and reasoning built from their deltas, and tool calls that have both an
   * id and a name. A part that can't be built, such as text with an unpaired surrogate, is
   * left out. Never throws.
   */
  partial(): Message | null {
    if (!this.#added) return null;
    const parts: Part[] = [];
    for (const index of this.#indices()) {
      const done = this.#done.get(index);
      if (done !== undefined) {
        if (isPart(done)) parts.push(done);
        continue;
      }
      const assembly = this.#assemblies.get(index)!;
      if (assembly.kind === "ToolCallDelta" && (assembly.id === null || assembly.name === null)) continue;
      try {
        parts.push(assemblyPart(assembly, index));
      } catch (error) {
        if (!(error instanceof MessageFormatError)) throw error;
      }
    }
    return new Message({ role: "assistant", parts });
  }

  /** Return every index with a part or deltas, in numeric order. */
  #indices(): number[] {
    return Array.from(new Set([...this.#done.keys(), ...this.#assemblies.keys()])).sort((a, b) => a - b);
  }
}

/**
 * Assemble a reply from its stream events with a `ReplyAssembler`.
 *
 * When adding an event throws, `for await` closes the source, so a generator or
 * `EventStream` releases its connection.
 *
 * @param events The events, in stream order, ending with one `Finish`.
 * @returns The reply, with an assistant message.
 * @throws As `ReplyAssembler.add` and `ReplyAssembler.response` do, or as the source does.
 */
export async function collect(events: AsyncIterable<Event> | Iterable<Event>): Promise<Response> {
  const assembler = new ReplyAssembler();
  for await (const event of events) assembler.add(event);
  return assembler.response();
}

/**
 * Iterator over a model's events that owns the underlying connection.
 *
 * Closing is idempotent and also happens when the events run out or throw, when a
 * `for await` loop exits early, and on `await using` exit, so a connection is released
 * however iteration ends.
 */
export class EventStream implements AsyncIterableIterator<Event> {
  #events: AsyncIterator<Event> | Iterator<Event>;
  #close: (() => void | Promise<void>) | undefined;
  #closing: Promise<void> | null = null;

  /**
   * @param events The events; their `return()`, when they have one, runs when the stream closes.
   * @param close Releases the connection; called once, before the events' `return()`, so it
   *   may abort a pending read.
   */
  constructor(events: AsyncIterator<Event> | Iterator<Event>, close?: () => void | Promise<void>) {
    this.#events = events;
    this.#close = close;
  }

  /** Return the next event, closing the stream when the events end or throw; done once closed. */
  async next(): Promise<IteratorResult<Event>> {
    if (this.#closing !== null) return { done: true, value: undefined };
    let result: IteratorResult<Event>;
    try {
      result = await this.#events.next();
    } catch (error) {
      // The read error is the one the caller acts on (a retryable ProviderError, say); a
      // failed close stays stored for later close() callers.
      await this.close().catch(() => {});
      throw error;
    }
    if (result.done) {
      await this.close();
      return { done: true, value: undefined };
    }
    return result;
  }

  /** Close the stream; `for await` calls this when a loop exits early. */
  async return(): Promise<IteratorResult<Event>> {
    await this.close();
    return { done: true, value: undefined };
  }

  /**
   * Release the connection, then close the events; later calls return the first call's
   * promise. The `close` callback runs once even if the events' `return()` throws.
   */
  close(): Promise<void> {
    if (this.#closing === null) {
      // Stored before the callback runs, so a callback that closes the stream again (an
      // abort listener, say) gets this promise rather than a second run.
      const { promise, resolve } = Promise.withResolvers<void>();
      this.#closing = promise;
      resolve(this.#release());
    }
    return this.#closing;
  }

  /** Run the `close` callback, then the events' `return()`. */
  async #release(): Promise<void> {
    try {
      await this.#close?.();
    } finally {
      await this.#events.return?.();
    }
  }

  /** Return the stream itself. */
  [Symbol.asyncIterator](): EventStream {
    return this;
  }

  /** Close the stream, for `await using`. */
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}

/**
 * How a structured call asks for its schema: `native`, the route's structured output (a tool or a
 * JSON-schema format), or `prompt`, an instruction in the prompt, for a model that can't call
 * tools.
 */
export type StructuredOutput = "native" | "prompt";

/**
 * A model that answers requests, provider-neutral.
 *
 * A failed call throws a `ProviderError`; any other error from a stream is a defect.
 */
export interface ChatModel {
  /** The provider name, e.g. `openai`. */
  readonly provider: string;
  /** The model name. */
  readonly model: string;
  /** How its structured calls ask for their schema; unset is `native`. */
  readonly structuredOutput?: StructuredOutput;

  /**
   * Start one call and return its events; each call opens its own stream.
   *
   * The stream ends with exactly one `Finish` or throws a `ProviderError`. `Finish` is the
   * last event: an adapter holds it until the provider's end of stream, so usage and
   * `PartDone`s come before it. Aborting `signal` ends the stream by throwing the signal's
   * reason. Closing the stream releases the connection. `stream()` returns at once and
   * sending starts on the first `next()`, so provider failures surface from `next()`, not
   * from `stream()`.
   *
   * @param request The call's input.
   * @param options `signal` aborts the call.
   * @returns The reply's events.
   */
  stream(request: Request, options?: { signal?: AbortSignal }): EventStream;
}
