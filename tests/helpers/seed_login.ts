/**
 * The one helper that saves the logins tests need, so the store's format is written in one place.
 * Neither it nor anything it imports imports `bun:test`, so it also runs built on Node.
 */

import type { Env } from "../../src/defaults.ts";
import { ApiKeyCredentials, AuthStore, OAuthCredentials } from "../../src/llm_clients/auth/index.ts";

/**
 * The login `seedLogin` saves: an API key's when it has a `key`, a subscription's when it has
 * `tokens`, else one without a credential.
 */
export interface LoginFields {
  provider: string;
  key?: string;
  /** Extra request headers saved with `key`. */
  headers?: Record<string, string>;
  /** Subscription tokens; `expiresAt` is in epoch seconds. */
  tokens?: {
    accessToken: string;
    refreshToken: string;
    expiresAt: number;
    accountId: string;
    residency?: string | null;
  };
  model: string;
  /** Default OpenAI's API for an `openai` key, else none; `null` saves an `openai` key without one. */
  endpoint?: string | null;
  organization?: string;
  project?: string;
  /** Whether the login becomes the store's default (it does unless `false`). */
  makeDefault?: boolean;
}

/**
 * Save a login in the credential store at `auth`, a path or the environment a run finds its store
 * in, replacing the provider's saved one; return the credential id a run on it records.
 */
export async function seedLogin(auth: string | Env, login: LoginFields): Promise<string> {
  const { provider, key, headers, tokens, model, ...settings } = login;
  const store = typeof auth === "string" ? new AuthStore(auth) : new AuthStore(null, { env: auth });
  const secret = key !== undefined ? new ApiKeyCredentials(key, headers) : tokens ? new OAuthCredentials(tokens) : null;
  const { credentialId } = await store.save(provider, secret, model, settings);
  return credentialId;
}
