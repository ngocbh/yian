/**
 * The text the model reads for a tool result, a reported tool error, a skipped call, a call a
 * crash, a deadline or an interrupt closed, a call a steer stopped, or a call the loop refused
 * before its tool.
 *
 * Knows about: diagnostics, typesys, llm's reading of arguments, and the peer AGENT module `live`.
 */

import { escapeText, reprText } from "../../diagnostics.ts";
import { ArgumentsTooDeepError, parseDeepArguments } from "../../llm/events.ts";
import { modelText } from "../../tools/errors.ts";
import { fromHost, quoteAsText, rejectDeepNesting, TypeCheckError } from "../../typesys/values.ts";
import { errorName } from "./live.ts";

/** The result the model reads for a tool call a host interrupt skipped. */
export const SKIPPED_TOOL_RESULT = "Not run: interrupted by the user.";

/** The result another run's model reads for a tool call an AGENT that failed or was cut off never started (`unfinishedMessages`). */
export const UNFINISHED_TOOL_RESULT = "Not run: this turn failed or was cut off first.";

/** The result the model reads for a tool call whose run a crash or a stop cut off before its result. */
export const TOOL_OUTCOME_UNKNOWN =
  "The tool call was interrupted; its outcome is unknown. Check its effect before retrying.";

/** The result the model reads for an `ask_user` call nobody answered before its deadline. */
export const ASK_TIMED_OUT_RESULT = "timed out: no answer";

/** The result the model reads for a pending call a host interrupt closed before its answer. */
export const TOOL_INTERRUPTED_OUTCOME =
  "The user interrupted this tool call; its outcome is unknown. Check its effect before retrying.";

/** The result the model reads for a tool call that rejected with the abort of its `ToolContext.steered`. */
export const TOOL_STEERED_OUTCOME =
  "A new message arrived, so this call stopped early; its outcome is unknown. Check its effect before retrying.";

/**
 * The result the model reads for a tool call whose arguments aren't valid JSON. Fixed text, not the
 * parser's message, so it reads the same on every runtime.
 */
export function unparsedText(name: string): string {
  return `Arguments for ${escapeText(name)} are not valid JSON; send them as one JSON object.`;
}

/**
 * The result the model reads for a tool call whose arguments `raw` gave no object yian takes: that
 * they nest past `YIAN_MAX_VALUE_NESTING`, and where, or that they aren't valid JSON. It holds none
 * of them but the keys of that place, cut as any path.
 */
export function refusedArgumentsText(name: string, raw: string): string {
  const where = `Arguments for ${escapeText(name)}`;
  const fewer = "; send them with fewer levels.";
  try {
    const args = parseDeepArguments(raw);
    if (args !== null) rejectDeepNesting(args, where);
  } catch (error) {
    if (error instanceof ArgumentsTooDeepError) return `${where}: ${error.message}${fewer}`;
    if (error instanceof TypeCheckError) return error.message + fewer;
    throw error;
  }
  return unparsedText(name);
}

/** The result the model reads for a call to a tool it wasn't granted, or that doesn't exist. */
export function unavailableText(name: string): string {
  return `Unavailable tool: ${escapeText(name)}`;
}

/** The result the model reads for each tool call of a reply at the tool-call cap of `cap` turns. */
export function toolLimitText(cap: number): string {
  const turns = cap === 1 ? "1 turn" : `${cap} turns`;
  return `Tool-call limit reached (${turns}). No more tool calls will run; give your final answer now.`;
}

/**
 * Why a call was closed without its result, as an agent's closer records it; `failed` is a flow
 * call's, whose text names its failure (`flowFailureText`).
 */
export type CloserReason = "crashed" | "timed_out" | "interrupted" | "failed";

/** The result the model reads for a flow call that failed, when its failure isn't known. */
export const FLOW_FAILED_RESULT = "The flow failed.";

/** The text the model reads for a call closed for each reason. */
const CLOSER_TEXT: Readonly<Record<CloserReason, string>> = {
  crashed: TOOL_OUTCOME_UNKNOWN,
  timed_out: ASK_TIMED_OUT_RESULT,
  interrupted: TOOL_INTERRUPTED_OUTCOME,
  failed: FLOW_FAILED_RESULT,
};

/** Return the closer an agent writes for a call closed for `reason`: the text the model reads and the `closed` word. */
export function closerResult(reason: CloserReason): { readonly output: string; readonly closed: CloserReason } {
  return { output: CLOSER_TEXT[reason], closed: reason };
}

/**
 * Return a tool result as the text the model reads: text as itself, any other value as compact JSON,
 * in which no text starts a line (`quoteAsText`), `null` as `null`.
 *
 * Example: `toolText("lookup", {a: 1})` gives `{"a":1}`.
 *
 * @throws TypeCheckError when the result is not a yian value, read as `tool '<name>' result`.
 * @throws TypeError as `quoteAsText` does.
 */
export function toolText(name: string, result: unknown): string {
  return quoteAsText(fromHost(result, `tool ${reprText(name)} result`));
}

/**
 * Return a reported tool error as the text the model reads: its message (`String(error)` for a
 * non-`Error`), or its `name` when that is empty (`typeof` for a non-`Error`).
 *
 * @throws TypeCheckError when the message is not yian text (`toolText`).
 */
export function reportedText(name: string, error: unknown): string {
  return toolText(name, modelText(error)) || errorName(error);
}
