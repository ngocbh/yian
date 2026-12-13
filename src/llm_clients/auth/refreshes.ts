/**
 * The token refreshes this process has sent whose new token isn't saved yet.
 *
 * The sign-in server may replace the old token as soon as it is asked, so a process that ends before the
 * answer is saved loses the sign-in. The store counts each refresh here (`refreshSent`); a host that ends
 * its process on a signal, as the `yian` command does, waits for them.
 */

/** How long the sign-in server has to answer a request, in milliseconds. */
export const ANSWER_TIMEOUT_MS = 30_000;
/** How long a store waits for a lock, in milliseconds: the file's, to save a new token, counts from its answer. */
export const LOCK_TIMEOUT_MS = 30_000;

let unsaved = 0;
let saved = Promise.withResolvers<void>();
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
    saved = Promise.withResolvers<void>();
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
    saved.resolve();
  };
}

/** Resolves once no refresh is out; `null` when none is. */
export function refreshSaved(): Promise<void> | null {
  return unsaved === 0 ? null : saved.promise;
}

/**
 * Call `watcher` with `true` as a refresh goes out with none before it, and with `false` once none is, and with the
 * error when one of them failed. Returns its remover.
 */
export function onRefreshes(watcher: (out: boolean, failure?: unknown) => void): () => void {
  watchers.add(watcher);
  return () => void watchers.delete(watcher);
}
