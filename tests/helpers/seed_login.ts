/**
 * The one helper that saves the logins tests need, so the store's format is written in one place.
 * Neither it nor anything it imports imports `bun:test`, so it also runs built on Node.
 */

import type { Env } from "../../src/defaults.ts";
import { ApiKeyCredentials, ConnectionStore, OAuthCredentials } from "../../src/llm_clients/auth/index.ts";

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
  /** Where its calls go; default the provider's own endpoint. Azure's resource has none. */
  endpoint?: string;
  organization?: string;
  project?: string;
  /**
   * Whether the login becomes the store's default (it does unless `false`). The first one saved is
   * the default even with `false`, as a store with connections but no default would have none.
   */
  makeDefault?: boolean;
}

/**
 * Save a connection named after its provider, as `yian connection add PROVIDER` does, in the store at
 * `auth`, a path or the environment a run finds its store in, replacing the one of that name; return
 * its id, which a run on it records.
 */
export async function seedLogin(auth: string | Env, login: LoginFields): Promise<string> {
  const { provider, key, headers, tokens, makeDefault = true, ...fields } = login;
  const store = typeof auth === "string" ? new ConnectionStore(auth) : new ConnectionStore(null, { env: auth });
  const credentials =
    key !== undefined ? new ApiKeyCredentials(key, headers) : tokens ? new OAuthCredentials(tokens) : null;
  const { connection } = await store.add(provider, { provider, credentials, ...fields }, { makeDefault });
  return connection.id;
}
