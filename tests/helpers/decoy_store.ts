/** The environment's own stores as decoys, which a host that passes `connections` must never reach. */

// The default import is the one the store calls through, so its calls can be spied on.
import fs from "node:fs";
import { dirname, join } from "node:path";

import { expect, spyOn } from "bun:test";

import type { Env } from "../../src/defaults.ts";
import { seedLogin } from "./seed_login.ts";

/** The key each decoy's login holds. */
const DECOY_KEY = "sk-decoy-5b1f7a3e";

/** The calls through which the store could reach a file or its folder. */
const CALLS = [
  "openSync", "lstatSync", "statSync", "existsSync", "readFileSync", "readdirSync", "mkdirSync", "renameSync", "unlinkSync",
] as const;

/**
 * Run `body` with a decoy store at both places the environment's store can be, `$YIAN_AUTH_FILE` and
 * `$HOME/.config/yian/auth.json`, each with a default OpenAI login on `DECOY_KEY`, and expect it to
 * reach neither: a call on a decoy's folder throws and is counted, the folder itself can't be opened,
 * and the environment isn't asked where its store is.
 *
 * `body` gets an environment of the test's `HOME` and `YIAN_AUTH_FILE`, and `vars`.
 */
export async function besideDecoys<T>(
  vars: Readonly<Record<string, string>>,
  body: (env: Env) => Promise<T>,
): Promise<T> {
  const home = process.env["HOME"]!;
  process.env["YIAN_AUTH_FILE"] = join(dirname(home), "decoy", "auth.json");
  const decoys = [process.env["YIAN_AUTH_FILE"], join(home, ".config", "yian", "auth.json")];
  for (const decoy of decoys) await seedLogin(decoy, { provider: "openai", key: DECOY_KEY, model: "decoy-model" });
  const folders = decoys.map((decoy) => dirname(decoy));
  const asked = new Set<string>();
  const env: Env = (name) => {
    asked.add(name);
    return vars[name] ?? (name === "HOME" || name === "YIAN_AUTH_FILE" ? process.env[name] : undefined);
  };
  const touched: string[] = [];
  for (const folder of folders) fs.chmodSync(folder, 0o000);
  const spies = CALLS.map((name) => {
    const real = fs[name] as (...args: unknown[]) => unknown;
    return spyOn(fs, name).mockImplementation(((path: unknown, ...rest: unknown[]) => {
      if (folders.some((folder) => `${path}/`.startsWith(`${folder}/`))) {
        touched.push(`${name} ${path}`);
        throw new Error(`a decoy store was touched: ${name} ${path}`);
      }
      return real.call(fs, path, ...rest);
    }) as never);
  });
  let result: T;
  try {
    result = await body(env);
  } finally {
    for (const spy of spies) spy.mockRestore();
    for (const folder of folders) fs.chmodSync(folder, 0o700);
  }
  expect([touched, [...asked].filter((name) => ["YIAN_AUTH_FILE", "XDG_CONFIG_HOME"].includes(name))]).toEqual([[], []]);
  return result;
}
