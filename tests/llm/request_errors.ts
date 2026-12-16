/** Error texts and bodies of requests a provider won't take, shared by the tests of the HTTP and the stream path. */

/** OpenAI's text for a request bigger than the account's whole limit per minute. */
export const TOO_LARGE =
  "Request too large for gpt-5.5 in organization org-x on tokens per min (TPM): Limit 250000, Requested 258762. " +
  "The input or output tokens must be reduced in order to run successfully. " +
  "Visit https://platform.openai.com/account/rate-limits to learn more.";

/** OpenAI's text for a limit that passes. */
export const LIMIT_REACHED =
  "Rate limit reached for gpt-5.5 in organization org-x on tokens per min (TPM): Limit 250000, Used 249000, " +
  "Requested 5000. Please try again in 960ms. Visit https://platform.openai.com/account/rate-limits to learn more.";
