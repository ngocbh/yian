/**
 * Canonical provider to API-key environment variable mapping.
 *
 * The single source of truth for which environment variables hold the API key for each supported
 * LLM provider, and in which order they are read; which variable sets where a provider's
 * environment connections call; and so which variables an `env:` connection can name. It holds
 * names, and only `envKeys` reads an environment; the clients and the CLI read the variables. A saved
 * login takes precedence over these variables when the client is built.
 *
 * When adding a new provider, register its variable here so the CLI asks for it instead of the
 * first API call failing.
 */

import type { Env } from "../defaults.ts";

/** Provider name to the variable that holds its API key; `null` for a provider that takes none. */
export const PROVIDER_API_KEY_ENV: Readonly<Record<string, string | null>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, string | null>, {
    openai: "OPENAI_API_KEY",
    anthropic: "ANTHROPIC_API_KEY",
    google: "GOOGLE_API_KEY",
    azure: "AZURE_OPENAI_API_KEY",
    xai: "XAI_API_KEY",
    deepseek: "DEEPSEEK_API_KEY",
    // Dual-region providers each carry their own account; keys are not interchangeable between
    // the international and China endpoints.
    qwen: "DASHSCOPE_API_KEY",
    "qwen-cn": "DASHSCOPE_CN_API_KEY",
    glm: "ZHIPU_API_KEY",
    "glm-cn": "ZHIPU_CN_API_KEY",
    minimax: "MINIMAX_API_KEY",
    "minimax-cn": "MINIMAX_CN_API_KEY",
    openrouter: "OPENROUTER_API_KEY",
    // Local runtimes do not authenticate.
    ollama: null,
    // vLLM is keyless by default but can be started with `--api-key`; the key is optional (see
    // OPTIONAL_API_KEY_PROVIDERS).
    vllm: "VLLM_API_KEY",
  }),
);

/**
 * Further key variables a provider's client reads, in order, when its own (`PROVIDER_API_KEY_ENV`)
 * is unset.
 */
const API_KEY_ENV_FALLBACKS: Readonly<Record<string, readonly string[]>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, readonly string[]>, {
    google: ["GEMINI_API_KEY"],
  }),
);

/**
 * Provider name to the variable that sets where its environment connections call, when set: the
 * base URL, or Azure's resource endpoint. `OLLAMA_BASE_URL` may carry Basic-auth credentials.
 */
export const PROVIDER_BASE_URL_ENV: Readonly<Record<string, string>> = Object.freeze(
  Object.assign(Object.create(null) as Record<string, string>, {
    openai: "OPENAI_BASE_URL",
    anthropic: "ANTHROPIC_BASE_URL",
    google: "GOOGLE_GEMINI_BASE_URL",
    azure: "AZURE_OPENAI_ENDPOINT",
    ollama: "OLLAMA_BASE_URL",
    vllm: "VLLM_BASE_URL",
  }),
);

/** The variable an Azure AD token is read from, for its own environment connection. */
export const AZURE_AD_TOKEN_ENV = "AZURE_OPENAI_AD_TOKEN";

/** A variable an environment connection `env:<variable>` is read from, and what it connects to. */
export interface EnvConnectionVariable {
  readonly variable: string;
  readonly provider: string;
  /** `none` for a keyless local server's URL variable. */
  readonly method: "api_key" | "ad_token" | "none";
}

/**
 * Self-hosted runtimes whose key variable may be unset.
 *
 * vLLM runs keyless unless its server was started with `--api-key`, so its client sends a dummy
 * key and the CLI does not ask for one.
 */
export const OPTIONAL_API_KEY_PROVIDERS: ReadonlySet<string> = new Set(["vllm"]);

/**
 * Return the variable name for `provider`'s API key, or `null` if none applies.
 *
 * Unknown providers also give `null`: callers treat that as "no key check possible", not as "no
 * key required".
 */
export function getApiKeyEnv(provider: string): string | null {
  const key = provider.toLowerCase();
  return Object.hasOwn(PROVIDER_API_KEY_ENV, key) ? (PROVIDER_API_KEY_ENV[key] ?? null) : null;
}

/**
 * Return every variable that can hold `provider`'s API key, in the order its client reads them:
 * its own (`getApiKeyEnv`) first, then any fallbacks (`GEMINI_API_KEY` for Google). The first set
 * one wins. Keyless and unknown providers give an empty list.
 */
export function apiKeyEnvNames(provider: string): readonly string[] {
  const own = getApiKeyEnv(provider);
  if (own === null) return [];
  return [own, ...(API_KEY_ENV_FALLBACKS[provider.toLowerCase()] ?? [])];
}

/**
 * Every variable an environment connection can name, in listing order: by provider, each of its
 * key variables (`apiKeyEnvNames`), then Azure's AD token, then the URL variable of a keyless
 * local server (Ollama, and vLLM, whose key is optional).
 */
export const ENV_CONNECTION_VARIABLES: readonly EnvConnectionVariable[] = Object.freeze(
  Object.keys(PROVIDER_API_KEY_ENV).flatMap((provider): EnvConnectionVariable[] => {
    const variables: EnvConnectionVariable[] = apiKeyEnvNames(provider).map((variable) => ({
      variable,
      provider,
      method: "api_key",
    }));
    if (provider === "azure") variables.push({ variable: AZURE_AD_TOKEN_ENV, provider, method: "ad_token" });
    if (PROVIDER_API_KEY_ENV[provider] === null || OPTIONAL_API_KEY_PROVIDERS.has(provider)) {
      variables.push({ variable: PROVIDER_BASE_URL_ENV[provider]!, provider, method: "none" });
    }
    return variables.map((each) => Object.freeze(each));
  }),
);

/** Return the API keys and tokens `env` sets in the variables of `ENV_CONNECTION_VARIABLES`. */
export function envKeys(env: Env): string[] {
  return ENV_CONNECTION_VARIABLES.flatMap(({ variable, method }) => (method === "none" ? [] : env(variable) || []));
}
