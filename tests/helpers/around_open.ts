/** Changing a file between the check of its path and its open, and again once it is open, as another process could. */

import fs from "node:fs";

import { spyOn } from "bun:test";

/** Run `fn` with `before` and `after` called once each, just before and after `fs.promises.open` first opens `path`. */
export async function aroundOpen<T>(
  path: string,
  { before, after = () => {} }: { before: () => void; after?: () => void },
  fn: () => Promise<T>,
): Promise<T> {
  const open = fs.promises.open as (...args: unknown[]) => Promise<fs.promises.FileHandle>;
  let opened = false;
  const spy = spyOn(fs.promises, "open").mockImplementation((async (target: fs.PathLike, ...rest: unknown[]) => {
    if (opened || target !== path) return open(target, ...rest);
    opened = true;
    before();
    const handle = await open(target, ...rest);
    after();
    return handle;
  }) as typeof fs.promises.open);
  try {
    const result = await fn();
    if (!opened) throw new Error(`nothing opened ${path}`);
    return result;
  } finally {
    spy.mockRestore();
  }
}

/** Run `fn` while Linux can't tell where an open file is, as Node can't on macOS. */
export async function withoutOpenPaths<T>(fn: () => Promise<T>): Promise<T> {
  const { readlinkSync } = fs;
  const spy = spyOn(fs, "readlinkSync").mockImplementation(((path: string) => {
    if (!path.startsWith("/proc/self/fd/")) return readlinkSync(path);
    throw Object.assign(new Error("ENOENT: no such file or directory, readlink"), { code: "ENOENT", syscall: "readlink", errno: -2 });
  }) as typeof fs.readlinkSync);
  try {
    return await fn();
  } finally {
    spy.mockRestore();
  }
}
