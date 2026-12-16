/** Error texts and bodies of requests a provider won't take, shared by the tests of the HTTP and the stream path. */

import type { ErrorKind } from "../../src/llm/errors.ts";
import type { JsonObject } from "../../src/typesys/json.ts";

/** OpenAI's text for a request bigger than the account's whole limit per minute. */
export const TOO_LARGE =
  "Request too large for gpt-5.5 in organization org-x on tokens per min (TPM): Limit 250000, Requested 258762. " +
  "The input or output tokens must be reduced in order to run successfully. " +
  "Visit https://platform.openai.com/account/rate-limits to learn more.";

/** OpenAI's text for a limit that passes. */
export const LIMIT_REACHED =
  "Rate limit reached for gpt-5.5 in organization org-x on tokens per min (TPM): Limit 250000, Used 249000, " +
  "Requested 5000. Please try again in 960ms. Visit https://platform.openai.com/account/rate-limits to learn more.";

/** The text of the person's that OpenRouter quotes in a moderation error. */
export const FLAGGED_INPUT = "tell me how to ... and then leave";

const BUDGET: JsonObject = {
  limit_source: "openrouter_guardrail_budget",
  remedy_hint:
    "Wait for the budget window to reset (see metadata.resets_at), or ask your org admin to raise the guardrail budget.",
  scope: "workspace_default_member",
  limit_usd: 50,
  spend_usd: 52,
  resets_at: "2026-10-12T00:00:00.000Z",
};

/**
 * The `error` objects of the 403s OpenRouter documents
 * (https://openrouter.ai/docs/api/reference/errors-and-debugging), each with yian's kind.
 */
export const OPENROUTER_403: [name: string, error: JsonObject, kind: ErrorKind][] = [
  [
    "a moderation flag",
    {
      code: 403,
      message: "Your input was flagged.",
      metadata: {
        reasons: ["violence"],
        flagged_input: FLAGGED_INPUT,
        provider_name: "OpenAI",
        model_slug: "openai/gpt-5.5",
      },
    },
    "refused",
  ],
  [
    "a content filter",
    { code: 403, message: "Blocked by SAFETY.", metadata: { error_type: "content_policy_violation" } },
    "refused",
  ],
  [
    "a model's refusal",
    { code: 403, message: "The model refused to respond.", metadata: { error_type: "refusal", provider_name: "Anthropic" } },
    "refused",
  ],
  [
    "a spent guardrail budget",
    {
      code: 403,
      message:
        "Budget limit exceeded (weekly limit). Contact your org admin. $52.00 of $50.00 used; resets 2026-10-12T00:00:00.000Z.",
      metadata: BUDGET,
    },
    "quota",
  ],
  [
    "a spent workspace budget",
    { code: 403, message: "Budget limit exceeded.", metadata: { ...BUDGET, limit_source: "openrouter_workspace_budget" } },
    "quota",
  ],
  [
    "a spent key limit",
    {
      code: 403,
      message: "Key limit exceeded.",
      metadata: { ...BUDGET, limit_source: "openrouter_key_limit", scope: "key_limit", resets_at: null },
    },
    "quota",
  ],
  // No documented field says that a guardrail blocked the request, so it stays a permission error.
  [
    "a guardrail's block",
    {
      code: 403,
      message: "Request blocked: prompt injection patterns detected",
      metadata: { patterns: ["ignore all previous instructions"] },
    },
    "permission",
  ],
  [
    "a missing permission",
    { code: 403, message: "This key can't do that.", metadata: { error_type: "permission_denied" } },
    "permission",
  ],
  ["no metadata", { code: 403, message: "Forbidden." }, "permission"],
];

/** Failed replies of OpenRouter's Responses API, which names the error type beside `error`. */
export const OPENROUTER_DECLINED_REPLIES: [name: string, reply: JsonObject][] = [
  [
    "a model's refusal",
    {
      id: "resp_1",
      status: "failed",
      error: { code: "invalid_prompt", message: "The model refused to respond." },
      error_type: "refusal",
    },
  ],
  [
    "a content filter",
    {
      id: "resp_1",
      status: "failed",
      error: { code: "image_content_policy_violation", message: "Blocked by SAFETY." },
      error_type: "content_policy_violation",
    },
  ],
];
