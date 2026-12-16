/**
 * Structured output: choose how a call is sent per route, model and schema, and read the JSON
 * object from the reply.
 *
 * `planStructured` picks a strategy (a forced or unforced tool, the route's JSON-schema output
 * format, or a prompt for a model set to `structured_output: prompt`) from the first matching row
 * of a fixed table, and the request fields it needs. The resulting `StructuredPlan` `apply`s
 * those fields to a request, gives the prompt strategy's `instruction` and the retry
 * `correction` texts, and `parse`s the reply's JSON object; `parse` throws
 * `StructuredOutputError`, or its subclass `MissingToolCallError` for a tool strategy's reply with
 * no call of the schema's tool. The caller validates replies against the schema it passed.
 */

import { YianTypeError } from "../typesys/errors.ts";
import { type JsonObject, oneLineName } from "../typesys/json.ts";
import { encodeBody } from "./body.ts";
import { modelProfile } from "./capabilities.ts";
import { ArgumentsTooDeepError, type ChatModel, parseDeepArguments, type StructuredOutput } from "./events.ts";
import { RouteModel } from "./executor.ts";
import {
  anthropicOutputSchema,
  constAsEnum,
  functionTool,
  hasOpenSchema,
  moveAzureKeywords,
  strictJsonSchema,
  withinAnthropicGrammarLimits,
} from "./json_schema.ts";
import {
  copyJson,
  isPlainObject,
  NamedTool,
  OutputFormat,
  RefusalPart,
  Request,
  type Response,
  type ToolChoice,
  ToolCallPart,
  type ToolSpec,
} from "./messages.ts";
import { AnthropicMessages } from "./protocols/anthropic_messages.ts";
import { OpenAIResponses } from "./protocols/openai_responses.ts";

/**
 * A structured reply that holds no valid answer: no JSON object, a call of the schema's tool whose
 * arguments are not one, a refusal, or (`MissingToolCallError`) no call of the schema's tool.
 */
export class StructuredOutputError extends Error {
  override name = "StructuredOutputError";
}

/** A structured reply that did not call the schema's tool. */
export class MissingToolCallError extends StructuredOutputError {
  override name = "MissingToolCallError";
}

/**
 * How a structured call is sent: a tool the model must call, a tool it may call, the route's
 * JSON-schema output format, or an instruction in the prompt.
 */
export type Strategy = "forced_tool" | "unforced_tool" | "json_schema" | "prompt";

/** What the strategy choice reads off a model. */
export interface StructuredTarget {
  /** The provider name, e.g. `azure`. */
  readonly provider: string;
  /** The model name (the deployment name on Azure). */
  readonly model: string;
  /** The wire protocol's name, e.g. `anthropic_messages`; `null` for a model without one. */
  readonly protocol: string | null;
  /** The provider block, read for Anthropic's `thinking`; `null` when the protocol exposes none. */
  readonly block: JsonObject | null;
  /** Whether the route is the ChatGPT subscription. */
  readonly subscription: boolean;
  /** How the model's structured calls ask for their schema; unset is `native`. */
  readonly structuredOutput?: StructuredOutput;
}

/**
 * Return the target `planStructured` reads off `model`.
 *
 * A `RouteModel` gives its protocol's name, an `AnthropicMessages` block and an `OpenAIResponses`
 * subscription flag; any other `ChatModel` has no wire protocol. Every model gives its
 * `structuredOutput`.
 */
export function structuredTarget(model: ChatModel): StructuredTarget {
  const structuredOutput = model.structuredOutput ?? "native";
  if (!(model instanceof RouteModel)) {
    const { provider } = model;
    return { provider, model: model.model, protocol: null, block: null, subscription: false, structuredOutput };
  }
  const protocol = model.protocol;
  return {
    provider: model.provider,
    model: model.model,
    protocol: protocol.name,
    block: protocol instanceof AnthropicMessages ? protocol.block : null,
    subscription: protocol instanceof OpenAIResponses && protocol.subscription,
    structuredOutput,
  };
}

/** The targets of the models with no wire protocol, a host's own `ChatModel`: a plan for one reads no more of it. */
export const NO_PROTOCOL_TARGETS: readonly StructuredTarget[] = (["native", "prompt"] as const).map((structuredOutput) =>
  Object.freeze({ provider: "", model: "", protocol: null, block: null, subscription: false, structuredOutput }),
);

/** The request fields a plan sets; omitted ones are empty. */
interface PlanFields {
  tools?: readonly ToolSpec[];
  toolChoice?: ToolChoice;
  parallelToolCalls?: boolean | null;
  outputFormat?: OutputFormat | null;
}

/** How one structured call is sent: its strategy and the request fields it sets. */
export class StructuredPlan {
  /** How the call is sent. */
  readonly strategy: Strategy;
  /** The schema's name, its root `title`: the tool name and the output format name. */
  readonly name: string;
  /** The JSON schema the reply must match, a copy. */
  readonly schema: JsonObject;
  /** The tools the request carries: the schema's tool, the tools earlier requests sent, or none. */
  readonly tools: readonly ToolSpec[];
  /** The request's tool choice. */
  readonly toolChoice: ToolChoice;
  /** The request's `parallelToolCalls`; `null` leaves it unsent. */
  readonly parallelToolCalls: boolean | null;
  /** The request's output format, or `null`. */
  readonly outputFormat: OutputFormat | null;

  constructor(options: { strategy: Strategy; name: string; schema: JsonObject } & PlanFields) {
    this.strategy = options.strategy;
    this.name = options.name;
    this.schema = copyJson(options.schema);
    this.tools = Object.freeze([...(options.tools ?? [])]);
    this.toolChoice = options.toolChoice ?? null;
    this.parallelToolCalls = options.parallelToolCalls ?? null;
    this.outputFormat = options.outputFormat ?? null;
  }

  /**
   * Return `request` with this plan's tools, tool choice, parallel calls flag and output format;
   * its messages are kept. The prompt strategy without tools returns `request` itself. For the
   * prompt strategy the caller appends `instruction()` as a user message.
   *
   * @throws {TypeError} When `request` already has tools or an output format, whatever the strategy.
   */
  apply(request: Request): Request {
    if (request.tools.length > 0 || request.outputFormat !== null) {
      throw new YianTypeError("a structured request carries only the schema's tool");
    }
    if (this.strategy === "prompt" && this.tools.length === 0) return request;
    return new Request({
      messages: request.messages,
      tools: this.tools,
      toolChoice: this.toolChoice,
      parallelToolCalls: this.parallelToolCalls,
      outputFormat: this.outputFormat,
    });
  }

  /**
   * Return the user message that asks a prompt-strategy model for JSON matching the schema.
   *
   * @throws {Error} When the strategy is not `prompt`.
   */
  instruction(): string {
    if (this.strategy !== "prompt") throw new Error("only the prompt strategy has an instruction");
    const schema = encodeBody(this.schema);
    return `Respond with ONLY a JSON object matching this JSON schema (no prose, no code fences):\n${schema}`;
  }

  /** Return the user message that asks for a new reply after an invalid one, `detail` saying why. */
  correction(detail: string): string {
    const ask =
      this.strategy === "prompt"
        ? "Respond with ONLY a JSON object matching the schema."
        : "Respond with valid data matching the schema.";
    return `Your previous output was invalid: ${detail}. ${ask}`;
  }

  /**
   * Return the JSON object `response` answers with, unvalidated (ints as `bigint`).
   *
   * The tool strategies read the first call of the schema's tool whose arguments parsed, or else
   * whose raw arguments text is a JSON object. The text strategies read the message's text with
   * `parseObjectReply`. A reply the provider cut off at the token limit (`finishReason` `length`)
   * says so after its invalid arguments or text.
   *
   * @throws {MissingToolCallError} A tool strategy's reply has no call of the schema's tool.
   * @throws {StructuredOutputError} A tool strategy's calls of the schema's tool have no JSON
   *   object for arguments; the message gives the first one's raw text, cut to 200 characters. A
   *   text strategy's reply holds no JSON object; the message names the model's refusal, if any,
   *   else the text, or, for a reply with no text, the tools it called.
   */
  parse(response: Response): JsonObject {
    const parts = response.message.parts;
    const cutOff = response.finishReason === "length" ? "; the reply was cut off at the token limit" : "";
    if (this.strategy === "forced_tool" || this.strategy === "unforced_tool") {
      let unparsed: string | null = null;
      for (const part of parts) {
        if (!(part instanceof ToolCallPart) || part.name !== this.name) continue;
        // The adapter's parse refuses arguments nesting past the limit and keeps their raw text.
        const args = part.arguments ?? (part.rawArguments === null ? null : parseObject(part.rawArguments));
        if (args !== null) return args;
        unparsed ??= part.rawArguments ?? "";
      }
      if (unparsed === null) {
        throw new MissingToolCallError(`the reply did not call the ${this.name} tool; call it with the answer`);
      }
      const shown = cutText(unparsed, SHOWN_ARGUMENTS_CHARS);
      throw new StructuredOutputError(`the ${this.name} call's arguments are not a JSON object: ${shown}${cutOff}`);
    }
    const text = response.message.text();
    const value = parseObjectReply(text);
    if (value !== null) return value;
    const refusals = parts.filter((part) => part instanceof RefusalPart);
    if (refusals.length > 0) {
      throw new StructuredOutputError(`the model refused: ${refusals.map((part) => part.text).join("\n")}`);
    }
    if (text.trim() !== "") throw new StructuredOutputError(`Invalid json output: ${text.trim()}${cutOff}`);
    const calls = parts.filter((part) => part instanceof ToolCallPart).map((part) => oneLineName(part.name));
    const only = calls.length > 0 ? `, only tool calls (${calls.join(", ")})` : "";
    throw new StructuredOutputError(`Invalid json output: the reply held no text${only}${cutOff}`);
  }
}

// Enough of a call's arguments to see where they went wrong, without echoing a whole answer.
const SHOWN_ARGUMENTS_CHARS = 200;

/** Return `text` cut to its first `limit` code points, with `…` when it was longer. */
function cutText(text: string, limit: number): string {
  const points = Array.from(text);
  return points.length > limit ? points.slice(0, limit).join("") + "…" : text;
}

const FENCE = "```";
/** LangChain's strip set. */
const STRIPPED = " \n\r\t`";

/** Return `text` without the whitespace and backticks around it. */
function strip(text: string): string {
  // A loop, not a `[...]+$` regex, which backtracks quadratically over a long inner run.
  let start = 0;
  let end = text.length;
  while (start < end && STRIPPED.includes(text[start]!)) start++;
  while (end > start && STRIPPED.includes(text[end - 1]!)) end--;
  return text.slice(start, end);
}

/**
 * Return the text inside the first code fence of `text`, without its info string (e.g. `json`),
 * up to the last fence after it or the end, stripped like `strip`; `""` when `text` has no
 * fence. Taking the last fence keeps fences inside the JSON's strings.
 */
function fenced(text: string): string {
  const start = text.indexOf(FENCE);
  if (start === -1) return "";
  const body = text.slice(start + FENCE.length).replace(/^[A-Za-z0-9_+.-]*/, "");
  const end = body.lastIndexOf(FENCE);
  return strip(end === -1 ? body : body.slice(0, end));
}

/**
 * Return the JSON object a model's text reply holds, or `null`: the text stripped of whitespace
 * and backticks, or else the text inside its first code fence up to the last one, must be one JSON
 * object, with no repair. Duplicate keys and lone surrogates are refused, and so is a text holding
 * more than `YIAN_MAX_RECEIVED_JSON_VALUES` values. The object may nest past
 * `YIAN_MAX_VALUE_NESTING`: the caller checks the value it holds.
 *
 * @throws {StructuredOutputError} `structured output: value nests deeper than ...` for a text the
 *   value bound stopped after it had nested past the limit.
 */
export function parseObjectReply(text: string): JsonObject | null {
  return parseObject(strip(text)) ?? parseObject(fenced(text));
}

/**
 * Return the JSON object `text` holds, at any depth, or `null`; an empty text holds none (checked
 * here because `parseDeepArguments` reads `""` as `{}`).
 */
function parseObject(text: string): JsonObject | null {
  if (text === "") return null;
  try {
    return parseDeepArguments(text);
  } catch (error) {
    if (!(error instanceof ArgumentsTooDeepError)) throw error;
    throw new StructuredOutputError(`structured output: ${error.message}`);
  }
}

/**
 * Whether a structured call to `target` keeps the tools the earlier requests sent: a model on
 * Anthropic Messages with preserved thinking (`preservedThinking`).
 */
export function keepsSentTools(target: StructuredTarget): boolean {
  return target.protocol === "anthropic_messages" && modelProfile(target.protocol, target.model).preservedThinking;
}

/**
 * Return how a structured call for `schema` is sent to `target`: the first matching row wins.
 *
 * 1. the target's `structuredOutput` is `prompt` (`structured_output: prompt` in `llm_config`):
 *    `prompt`;
 * 1a. no wire protocol: `json_schema` with the tool's parameters (the provider-neutral form);
 * 1b. Anthropic, a model that keeps the tools sent before (`keepsSentTools`) after requests that
 *    sent tools: `json_schema` with `anthropicOutputSchema`, or `prompt` for an open schema or one
 *    past the grammar limits (`withinAnthropicGrammarLimits`, with `sent`'s strict tools);
 * 2. Anthropic with `thinking` on and an open schema, or one past the grammar limits: the tool,
 *    unforced (thinking forbids a forced tool, and the output format's grammar rejects an open
 *    schema and refuses one past its limits);
 * 3. Anthropic with `thinking` on: `json_schema` with `anthropicOutputSchema`;
 * 4. Anthropic, a model whose profile (`modelProfile`) takes a named tool choice: the tool, forced;
 * 5. Anthropic otherwise: the tool, unforced;
 * 6. Ollama: `json_schema` with the schema as given;
 * 7. Gemini: `json_schema` with `constAsEnum`;
 * 8. Azure, an open schema: the tool, forced (`strict: false` on Responses);
 * 9. Azure, a legacy deployment (`schemaAsTool` in its profile): the tool, forced, keywords kept;
 * 10. Azure otherwise: strict `json_schema` with the rejected keywords moved into descriptions;
 * 11. any other route: the tool (`strict: false` for an open schema on Responses), forced when
 *    the route is the subscription or the model's profile takes a named tool choice, else
 *    unforced.
 *
 * Azure's tool rows send `parallelToolCalls: false` on Chat and leave it unsent on Responses;
 * row 11 sends `false`.
 *
 * Rows 1 and 1b keep `sent`, with tool choice `none`, on a model with preserved thinking. That
 * model checks each thinking block sent back against the tools before it, so the tool loop's
 * thinking stays valid only while the tools stay the same.
 *
 * @param target The route and model, from `structuredTarget`.
 * @param schema The JSON schema; it is not changed.
 * @param sent The tools the conversation's earlier requests sent: a tool loop's.
 * @returns The plan.
 * @throws {TypeError} When the schema has no non-empty string `title`, its name.
 */
export function planStructured(
  target: StructuredTarget,
  schema: JsonObject,
  sent: readonly ToolSpec[] = [],
): StructuredPlan {
  const name = schema["title"];
  if (typeof name !== "string" || name === "") {
    throw new YianTypeError("a structured output schema needs a title, its name");
  }
  const plan = (strategy: Strategy, fields: PlanFields = {}) =>
    new StructuredPlan({ ...fields, strategy, name, schema });
  const format = (formatSchema: JsonObject, strict: boolean | null = null) =>
    new OutputFormat({ name, schema: formatSchema, strict });
  const tools = (strict: boolean | null) => [functionTool(schema, strict)];

  const keep = sent.length > 0 && keepsSentTools(target);
  const kept: PlanFields = keep ? { tools: sent, toolChoice: "none" } : {};

  if (target.structuredOutput === "prompt") return plan("prompt", kept);
  if (target.protocol === null) {
    return plan("json_schema", { outputFormat: format(functionTool(schema, null).parameters) });
  }
  const open = hasOpenSchema(schema);
  const responses = target.protocol === "openai_responses";
  /** The schema as Anthropic's output format beside `beside`, or `null` when the format can't take it. */
  const anthropicFormat = (beside: readonly ToolSpec[]): OutputFormat | null => {
    if (open) return null;
    const formatSchema = anthropicOutputSchema(schema);
    // The limits are for all the strict schemas of the request together.
    const strict = beside.filter((tool) => tool.strict === true).map((tool) => tool.parameters);
    return withinAnthropicGrammarLimits([formatSchema, ...strict]) ? format(formatSchema) : null;
  };
  if (keep) {
    const outputFormat = anthropicFormat(sent);
    return outputFormat === null ? plan("prompt", kept) : plan("json_schema", { ...kept, outputFormat });
  }

  if (target.protocol === "anthropic_messages") {
    const thinking = target.block?.["thinking"];
    const thinkingOn = isPlainObject(thinking) && thinking["type"] !== "disabled";
    if (thinkingOn) {
      const outputFormat = anthropicFormat([]);
      if (outputFormat === null) return plan("unforced_tool", { tools: tools(null) });
      return plan("json_schema", { outputFormat });
    }
    if (modelProfile(target.protocol, target.model).namedToolChoice) {
      return plan("forced_tool", { tools: tools(null), toolChoice: new NamedTool(name) });
    }
    return plan("unforced_tool", { tools: tools(null) });
  }
  if (target.protocol === "ollama_chat") return plan("json_schema", { outputFormat: format(schema) });
  if (target.protocol === "gemini") return plan("json_schema", { outputFormat: format(constAsEnum(schema)) });

  if (target.provider === "azure") {
    const parallelToolCalls = responses ? null : false;
    if (open) {
      const strict = responses ? false : null;
      return plan("forced_tool", { tools: tools(strict), toolChoice: new NamedTool(name), parallelToolCalls });
    }
    if (modelProfile(target.protocol, target.model).schemaAsTool) {
      return plan("forced_tool", { tools: tools(null), toolChoice: new NamedTool(name), parallelToolCalls });
    }
    const strictSchema = strictJsonSchema(schema);
    return plan("json_schema", { outputFormat: format(moveAzureKeywords(strictSchema) ?? strictSchema, true) });
  }

  const strict = responses && open ? false : null;
  if (target.subscription || modelProfile(target.protocol, target.model).namedToolChoice) {
    return plan("forced_tool", { tools: tools(strict), toolChoice: new NamedTool(name), parallelToolCalls: false });
  }
  return plan("unforced_tool", { tools: tools(strict), parallelToolCalls: false });
}
