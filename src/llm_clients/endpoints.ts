/**
 * Each provider's default endpoint and the protocol constants that go with it, shared by the
 * model routes, model listing, connection records and OpenAI login. It imports nothing, so any
 * module may import it.
 */

/** The OpenAI API endpoint used when nothing configures another. */
export const OPENAI_API_ENDPOINT = "https://api.openai.com/v1";

/** The endpoint an OpenAI subscription (ChatGPT login) calls. */
export const SUBSCRIPTION_ENDPOINT = "https://chatgpt.com/backend-api/codex";

/** The Anthropic API root used when nothing configures another. */
export const ANTHROPIC_ENDPOINT = "https://api.anthropic.com";

/** The `anthropic-version` header value every Anthropic request sends. */
export const ANTHROPIC_VERSION = "2023-06-01";

/** The Gemini Developer API root used when nothing configures another. */
export const GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com";

/** The local Ollama server used when `OLLAMA_BASE_URL` is unset. */
export const OLLAMA_ENDPOINT = "http://localhost:11434";

/**
 * Providers on an OpenAI-compatible API. Ollama is not one: it has its own native route, which
 * sends the `ollama` block to `/api/chat` as written.
 */
export const OPENAI_COMPATIBLE: readonly string[] = Object.freeze([
  "openai",
  "xai",
  "deepseek",
  "qwen",
  "qwen-cn",
  "glm",
  "glm-cn",
  "minimax",
  "minimax-cn",
  "openrouter",
  "vllm",
]);

/**
 * The default base URL of each OpenAI-compatible provider other than `openai`, whose endpoint the
 * connection records. Dual-region providers keep separate endpoints because international and
 * China accounts cannot share credentials.
 */
export const PROVIDER_BASE_URL: Readonly<Record<string, string>> = Object.freeze({
  xai: "https://api.x.ai/v1",
  deepseek: "https://api.deepseek.com",
  qwen: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
  "qwen-cn": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  glm: "https://api.z.ai/api/paas/v4/",
  "glm-cn": "https://open.bigmodel.cn/api/paas/v4/",
  minimax: "https://api.minimax.io/v1",
  "minimax-cn": "https://api.minimaxi.com/v1",
  openrouter: "https://openrouter.ai/api/v1",
  vllm: "http://localhost:8000/v1",
});

// The endpoints of the providers outside `PROVIDER_BASE_URL` that have one of their own.
const OWN_ENDPOINT: Readonly<Record<string, string>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, string>, {
    anthropic: ANTHROPIC_ENDPOINT,
    google: GOOGLE_ENDPOINT,
    ollama: OLLAMA_ENDPOINT,
  }),
);

/**
 * Return the endpoint a connection of `provider` signed in by `method` calls unless it names
 * another: an OpenAI subscription's or API's, or the provider's default. `null` for Azure, whose
 * resource has none, and for an unknown provider.
 */
export function defaultEndpoint(provider: string, method: string): string | null {
  if (provider === "openai") return method === "subscription" ? SUBSCRIPTION_ENDPOINT : OPENAI_API_ENDPOINT;
  if (Object.hasOwn(PROVIDER_BASE_URL, provider)) return PROVIDER_BASE_URL[provider]!;
  return OWN_ENDPOINT[provider] ?? null;
}

const RESPONSES_PREFIXES = ["gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro", "gpt-5.6-sol"];

/**
 * Whether an OpenAI-compatible or Azure `model` is served through the Responses API rather than
 * Chat Completions by its name: it starts with `gpt-5-pro`, `gpt-5.2-pro`, `gpt-5.4-pro`,
 * `gpt-5.5-pro` or `gpt-5.6-sol`, or contains `codex`.
 */
export function prefersResponses(model: string): boolean {
  return RESPONSES_PREFIXES.some((prefix) => model.startsWith(prefix)) || model.includes("codex");
}

/** What `llm_config.api` names: the Responses API or Chat Completions. */
export type ChatApi = "responses" | "chat";

/** The values `llm_config.api` takes. */
export const CHAT_APIS: readonly ChatApi[] = Object.freeze(["responses", "chat"]);

/** Whether `provider` serves both APIs, so `llm_config.api` picks one: Azure and the Chat Completions vendors. */
export function takesApi(provider: string): boolean {
  return provider === "azure" || Object.hasOwn(PROVIDER_BASE_URL, provider);
}

/**
 * Whether a call of `takesApi` provider goes to the Responses API: `api` when set, else
 * `prefersResponses(model)`.
 */
export function sendsToResponses(api: ChatApi | null, model: string): boolean {
  return api === null ? prefersResponses(model) : api === "responses";
}
