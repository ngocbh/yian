/**
 * The suite's preload: every test starts from built-in yian defaults, an empty private auth
 * store and an empty home, and from an environment that an earlier test's changes no longer
 * reach.
 *
 * At load it clears `XDG_CONFIG_HOME`, every defaults variable, `YIAN_DEFAULT_PROVIDER`,
 * `YIAN_DEFAULT_CONNECTION` and `YIAN_DEFAULT_MODEL` (never `YIAN_TEST_*`, which switch test groups
 * on), and the provider credentials the conformance runner strips too (`*_API_KEY`, `*_BASE_URL`,
 * `*_ENDPOINT`, `*_API_VERSION`) with `AZURE_OPENAI_AD_TOKEN`, so no test resolves a developer's key
 * or endpoint; a test that calls a real provider reads its key from a `YIAN_TEST_*` variable. It keeps that
 * environment as the baseline. Before each test, `process.env` is put back to the baseline, with
 * `YIAN_AUTH_FILE` at `auth.json` (not created) and `HOME` at `home/`, both in a fresh dir inside
 * one per-process `yian-test-*` dir, and the cached defaults are dropped, so the next `current()`
 * reads the built-in ones. `os.userInfo()` gives that `HOME` as the account's home too, which
 * `homeDir` uses for an environment without `HOME`, so no test opens a developer's auth store; a
 * test that still opens a file in the account's own yian folders through `fs.openSync`, as the
 * store and the run log do, fails. A child process doesn't load this module, so it needs a `HOME`
 * or a `YIAN_AUTH_FILE` in the environment it gives yian.
 *
 * It makes syncs do nothing (`helpers/syncs.ts`), but for the files that put them back.
 *
 * On Bun it also gives every test and hook, its own around each test too, a limit of 60 s, as
 * `node_runner.ts` does for tests on Node: Bun's own 5 s is too short for a test that waits on a
 * busy network disk.
 *
 * Node also loads `--import` preloads in each worker thread, such as a CODE body's, which shares
 * the test's environment; there this module does nothing, since a reset would change the
 * environment under the running test and a hook would start a `node:test` run in the worker,
 * whose handlers take the worker's uncaught errors.
 */

import fs from "node:fs";
import os, { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";
import { isMainThread } from "node:worker_threads";

import { afterAll, afterEach, beforeEach } from "bun:test";

import { ENTRIES, forget } from "../src/defaults.ts";
import { runtime } from "../src/platform.ts";
import { skipSyncs } from "./helpers/syncs.ts";

/** The limit of a test or hook on Bun, in milliseconds. */
const LIMIT = 60_000;
const CREDENTIAL_SUFFIXES = ["_API_KEY", "_BASE_URL", "_ENDPOINT", "_API_VERSION"];
const CLEARED = [
  "XDG_CONFIG_HOME",
  ...ENTRIES.map((each) => each.variable),
  "YIAN_DEFAULT_PROVIDER",
  "YIAN_DEFAULT_CONNECTION",
  "YIAN_DEFAULT_MODEL",
  "AZURE_OPENAI_AD_TOKEN",
  ...Object.keys(process.env).filter(
    (name) => !name.startsWith("YIAN_TEST_") && CREDENTIAL_SUFFIXES.some((suffix) => name.endsWith(suffix)),
  ),
];
if (isMainThread) for (const name of CLEARED) delete process.env[name];
const BASELINE: Readonly<Record<string, string | undefined>> = { ...process.env };

/** The per-process parent of the tests' dirs, made on first use. */
let root: string | undefined;
/** The current test's home. */
let home = "";
/** The file in the account's own yian folders the current test tried to open. */
let refused: string | null = null;

/**
 * Put `process.env` back to the baseline, with a fresh empty auth store and home, and drop the
 * cached defaults.
 */
function isolate(): void {
  for (const name of Object.keys(process.env)) {
    if (!Object.hasOwn(BASELINE, name)) delete process.env[name];
  }
  Object.assign(process.env, BASELINE);
  // Lazy: `--rerun-each` runs the preload's `afterAll` before a rerun, so later tests need a new
  // parent.
  root ??= fs.mkdtempSync(join(tmpdir(), "yian-test-"));
  const dir = fs.mkdtempSync(join(root, "test-"));
  home = join(dir, "home");
  fs.mkdirSync(home);
  process.env.YIAN_AUTH_FILE = join(dir, "auth.json");
  process.env.HOME = home;
  forget();
}

/** Return the account's own yian folders; none for a uid without a passwd entry. */
function accountFolders(): string[] {
  try {
    const { homedir } = os.userInfo();
    return [join(homedir, ".yian"), join(homedir, ".config", "yian")];
  } catch {
    return [];
  }
}

/** Fail the test that tried to open a file in the account's own yian folders, even if it caught that. */
function failRefused(): void {
  const path = refused;
  refused = null;
  if (path !== null) throw new Error(`the test opened ${path}, in the account's own home; give its environment a HOME`);
}

/** Remove the per-process parent with every test's dir in it. */
function removeRoot(): void {
  if (root !== undefined) fs.rmSync(root, { recursive: true, force: true });
  root = undefined;
}

// Removed once at the end rather than after each test: Bun and Node order a file's `afterEach`
// hooks differently against the preload's, and a test's own cleanup may still need its dir.
// By default Bun runs every file in one process and never runs `exit` handlers under `bun test`,
// but runs the preload's `afterAll` after the last file's own hooks.
// Node runs each file in its own process and runs the preload's `afterAll` before the file's own,
// so there removal waits for `exit`.
// A killed run, or a Bun run stopped by `--bail` (which runs neither hook), leaves that one dir.
if (isMainThread) {
  // Bun keeps a limit only for the file that sets it, and loads this module for the first file
  // alone, so each test file sets it at its head: on its first line, so that line numbers stay.
  if (runtime === "bun") {
    Bun.plugin({
      name: "test limit",
      setup: (build) =>
        void build.onLoad({ filter: /\.test\.ts$/ }, ({ path }) => ({
          contents: `import { setDefaultTimeout as limitTests } from "bun:test"; limitTests(${LIMIT}); ${fs.readFileSync(path, "utf8")}`,
          loader: "ts",
        })),
    });
  }

  skipSyncs();
  const folders = accountFolders();
  const { userInfo } = os;
  const { openSync } = fs;
  os.userInfo = (() => ({ ...userInfo(), homedir: home })) as typeof userInfo;
  fs.openSync = (path, ...rest) => {
    if (folders.some((folder) => `${path}/`.startsWith(`${folder}/`))) {
      refused = String(path);
      throw new Error(`refused to open ${refused}`);
    }
    return openSync(path, ...rest);
  };
  // No limit: a full run's dirs can take minutes to remove on a busy network disk. Bun can't stop
  // the synchronous removal, so a limit would only fail a run once its removal was done.
  if (runtime === "bun") afterAll(removeRoot, 0);
  else process.on("exit", removeRoot);

  // Module-level code and `beforeAll` hooks run before any `beforeEach`. Bun loads the preload
  // once per process, so this call covers only the first test file; later files start with the
  // previous test's store and home, which are temp dirs but not necessarily empty.
  isolate();
  beforeEach(isolate, LIMIT);
  afterEach(failRefused, LIMIT);
}
