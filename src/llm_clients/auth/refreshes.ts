/**
 * The token refreshes this process has sent whose new token isn't saved yet.
 *
 * The sign-in server may replace the old token as soon as it is asked, so a process that ends before the
 * answer is saved loses the sign-in. The store counts each refresh here (`refreshSent`); whatever ends the
 * process on a signal waits for them: a host with the store's `waitForRefreshes`, the `yian` command here.
 */

/** How long the sign-in server has to answer a request, in milliseconds. */
export const ANSWER_TIMEOUT_MS = 30_000;
/** How long a store waits for a lock, in milliseconds: the file's, to save a new token, counts from its answer. */
export const LOCK_TIMEOUT_MS = 30_000;
/** The longest a refresh is out, in milliseconds: the server's answer, then the save's wait for the lock. */
export const REFRESH_LIMIT_MS = ANSWER_TIMEOUT_MS + LOCK_TIMEOUT_MS;

let unsaved = 0;
let saved = Promise.withResolvers<unknown>();
// Why the first that failed of those out together did, or `undefined`.
let failure: unknown;
const watchers = new Set<(out: boolean, failure?: unknown) => void>();

/**
 * Count a refresh as out, just before its request is sent. Call what it returns once the new token is saved,
 * or with the error when it failed; a later call does nothing.
 */
export function refreshSent(): (error?: unknown) => void {
  unsaved += 1;
  if (unsaved === 1) {
    saved = Promise.withResolvers<unknown>();
    failure = undefined;
    for (const watcher of watchers) watcher(true);
  }
  let over = false;
  return (error) => {
    if (over) return;
    over = true;
    failure ??= error;
    unsaved -= 1;
    if (unsaved > 0) return;
    for (const watcher of watchers) watcher(false, failure);
    saved.resolve(failure);
  };
}

/** Resolves once no refresh is out, to the error of the first that failed, if any; `null` when none is out. */
export function refreshSaved(): Promise<unknown> | null {
  return unsaved === 0 ? null : saved.promise;
}

/**
 * Call `watcher` with `true` as a refresh goes out with none before it, and at once when one is out already, so it
 * misses none. Call it with `false` once none is, with the error the first that failed threw, if one did. Each is
 * over within `REFRESH_LIMIT_MS`. Returns its remover.
 */
export function onRefreshes(watcher: (out: boolean, failure?: unknown) => void): () => void {
  watchers.add(watcher);
  if (unsaved > 0) watcher(true);
  return () => void watchers.delete(watcher);
}
