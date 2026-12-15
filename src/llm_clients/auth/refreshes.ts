/**
 * The token refreshes this process has sent whose new token isn't saved yet.
 *
 * The sign-in server may replace the old token as soon as it is asked, so a process that ends before the
 * answer is saved loses the sign-in. The store counts each refresh here (`refreshSent`); whatever ends the
 * process on a signal waits for them: a host with the store's `waitForRefreshes`, the `yian` command here.
 */

import { AuthError } from "./common.ts";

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
 * Count a refresh as out, just before its request is sent. Call what it returns with nothing once the new token
 * is saved, or with what the refresh threw when it failed, `undefined` too; a later call does nothing. Watchers
 * are told once the count is right.
 */
export function refreshSent(): (...failed: [error?: unknown]) => void {
  unsaved += 1;
  if (unsaved === 1) {
    saved = Promise.withResolvers<unknown>();
    failure = undefined;
  }
  tell(true);
  let over = false;
  return (...failed) => {
    if (over) return;
    over = true;
    // A failure that threw nothing still isn't a save.
    if (failed.length > 0) failure ??= failed[0] ?? new AuthError("A token's refresh failed and gave no reason");
    unsaved -= 1;
    if (unsaved > 0) return;
    saved.resolve(failure);
    tell(false, failure);
  };
}

/** Call the watchers there are now. One that throws is skipped: its fault is its own, and the others go on. */
function tell(out: boolean, failure?: unknown): void {
  for (const watcher of [...watchers]) call(watcher, out, failure);
}

function call(watcher: (out: boolean, failure?: unknown) => void, out: boolean, failure?: unknown): void {
  try {
    watcher(out, failure);
  } catch {
    // Nothing of the refresh depends on it.
  }
}

/** Resolves once no refresh is out, to the error of the first that failed, if any; `null` when none is out. */
export function refreshSaved(): Promise<unknown> | null {
  return unsaved === 0 ? null : saved.promise;
}

/**
 * Call `watcher` with `true` as each refresh goes out, and at once when one is out already, so it misses none.
 * Call it with `false` once none is, with the error the first that failed threw, if one did. None is out later
 * than `REFRESH_LIMIT_MS` after the last `true`. Returns its remover, even when the first call throws.
 */
export function watchRefreshes(watcher: (out: boolean, failure?: unknown) => void): () => void {
  watchers.add(watcher);
  if (unsaved > 0) call(watcher, true);
  return () => void watchers.delete(watcher);
}
