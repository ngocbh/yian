/** A process that changes directory under a relative store path. */

import { mkdirSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";

import { type LoginFields, seedLogin } from "./seed_login.ts";

/**
 * Give `call` the relative path of the store in `<root>/here` that holds `login`, and once it has
 * returned its promise go to `<root>/there`, where the same path names a store holding `other`; come
 * back once the promise settles. The folders are made the first time.
 */
export async function movingCwd<T>(
  root: string,
  { login, other }: { login: LoginFields; other: LoginFields },
  call: (connections: string) => Promise<T>,
): Promise<T> {
  const connections = join("own", "auth.json");
  const [here, there] = [join(root, "here"), join(root, "there")];
  for (const [folder, saved] of [[here, login], [there, other]] as const) {
    mkdirSync(join(folder, "own"), { recursive: true, mode: 0o700 });
    await seedLogin(join(folder, connections), saved);
  }
  const cwd = process.cwd();
  process.chdir(here);
  try {
    const result = call(connections);
    process.chdir(there);
    return await result;
  } finally {
    process.chdir(cwd);
  }
}
