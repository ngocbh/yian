/**
 * The token refreshes this process has sent whose new token isn't saved yet.
 *
 * The sign-in server may replace the old token as soon as it is asked, so a process that ends before the
 * answer is saved loses the sign-in. The store counts each refresh here (`refreshSent`); a host that ends
 * its process on a signal, as the `yian` command does, waits for them.
 */

let unsaved = 0;
let saved = Promise.withResolvers<void>();
const watchers = new Set<(out: boolean) => void>();

/**
 * Count a refresh as out, just before its request is sent. Call what it returns once the new token is saved
 * or the refresh failed; a later call does nothing.
 */
export function refreshSent(): () => void {
  unsaved += 1;
  if (unsaved === 1) {
    saved = Promise.withResolvers<void>();
    for (const watcher of watchers) watcher(true);
  }
  let over = false;
  return () => {
    if (over) return;
    over = true;
    unsaved -= 1;
    if (unsaved > 0) return;
    for (const watcher of watchers) watcher(false);
    saved.resolve();
  };
}

/** Resolves once no refresh is out; `null` when none is. */
export function refreshSaved(): Promise<void> | null {
  return unsaved === 0 ? null : saved.promise;
}

/** Call `watcher` with `true` as a refresh goes out with none before it, and with `false` once none is. Returns its remover. */
export function onRefreshes(watcher: (out: boolean) => void): () => void {
  watchers.add(watcher);
  return () => void watchers.delete(watcher);
}
