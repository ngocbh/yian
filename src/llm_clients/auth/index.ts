/**
 * Provider credentials, private connection storage, and explicit login effects.
 *
 * This model-access leaf stages credentials before selection is committed. The store owns atomic
 * credential/default updates and refresh serialization; OpenAI services own authentication HTTP
 * and browser callback lifetimes. Neither owns a model, agent loop, conversation, CLI prompt, or
 * native Codex process. Authentication HTTP goes through the transport's `shortRequest`, which
 * guards the whole exchange with one deadline and cancellation, caps the reply, and never follows
 * redirects.
 *
 * Also exports the option types of the store (`ConnectionStoreOptions`) and of `OpenAIAuth`'s
 * injected sender (`AuthRequest`, `AuthRequestOptions`).
 *
 * Knows about: Node's built-in modules (`node:net` for the browser callback listener,
 * `node:crypto`, the file system), `defaults.ts`, `platform.ts`'s scheduler and file lock, the
 * transport's `shortRequest` and `llm/errors.ts`'s `ProviderError`, the `typesys` and
 * `diagnostics.ts` helpers, the connection settings checks in `connection_settings.ts`, and
 * injected HTTP, clock, and host callbacks.
 */

export type { Credentials, SavedConnection } from "./common.ts";
export {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  HttpResponse,
  isAuthFailure,
  OAuthCredentials,
} from "./common.ts";
export { type AuthRequest, type AuthRequestOptions, OpenAIAuth } from "./openai.ts";
export {
  type AddedConnection,
  type ConnectionFields,
  ConnectionStore,
  type ConnectionStoreOptions,
  type CredentialsOptions,
  type DeletedStore,
  isStorageError,
  listLoginFolders,
  type LoginFolder,
  type LoginFolderInfo,
  makeLoginFolder,
  type RefreshWait,
  removeEndedLoginFolders,
  type StoredConnection,
  onRefreshes,
  type StoreState,
  waitForRefreshes,
} from "./store.ts";
export { REFRESH_LIMIT_MS } from "./refreshes.ts";
