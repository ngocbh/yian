/** Changing a file between the check of its path and its open, as another process could. */

import fs from "node:fs";

import { spyOn } from "bun:test";

/** Run `fn` with `change` called once, just before `fs.promises.open` first opens `path`. */
export async function beforeOpen<T>(path: string, change: () => void, fn: () => Promise<T>): Promise<T> {
  const { open } = fs.promises;
  let changed = false;
  const spy = spyOn(fs.promises, "open").mockImplementation(((target: fs.PathLike, ...rest: unknown[]) => {
    if (!changed && target === path) {
      changed = true;
      change();
    }
    return (open as (...args: unknown[]) => unknown)(target, ...rest);
  }) as typeof fs.promises.open);
  try {
    const result = await fn();
    if (!changed) throw new Error(`nothing opened ${path}`);
    return result;
  } finally {
    spy.mockRestore();
  }
}
