/**
 * The preload's temp dirs and environment: a run puts every test's dir inside one `yian-test-*`
 * dir under `$TMPDIR`, a test file's own `afterAll` still sees its test's home, and the run
 * removes that dir when it ends; a test never sees the developer's provider credentials or home. A
 * fixture file runs in a child of the same runtime with the preload and its own `TMPDIR`.
 */

import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, sep } from "node:path";
import process from "node:process";

import { homeDir, runtime } from "../src/platform.ts";
import { realSyncs, skipSyncs } from "./helpers/syncs.ts";

const FIXTURE = `import { afterAll, test } from "bun:test";
import fs from "node:fs";

let home = "";
afterAll(() => console.log(\`AFTERALL_HOME_EXISTS=\${fs.existsSync(home)}\`));
test("first", () => {
  home = process.env.HOME ?? "";
  console.log(\`HOME=\${home}\`);
});
test("second", () => {
  home = process.env.HOME ?? "";
  console.log(\`HOME=\${home}\`);
});
`;

/**
 * Run the test file `fixture` in `work` under the preload, after the modules `first`, in a child of
 * this runtime with `TMPDIR` at `tmp` and `extra` added to this process's environment; expect it to
 * exit with `status` and return what it printed.
 */
function runFixture(
  work: string,
  tmp: string,
  fixture: string,
  extra: Record<string, string> = {},
  status = 0,
  first: readonly string[] = [],
): string {
  fs.writeFileSync(join(work, "fixture.test.ts"), fixture);
  const conftest = join(import.meta.dirname, "conftest.ts");
  // Run outside the package root, so Bun's `bunfig.toml` doesn't load the preload a second time.
  const args =
    runtime === "bun"
      ? ["test", ...first.flatMap((path) => ["--preload", path]), "--preload", conftest, "./fixture.test.ts"]
      : [
          ...first.flatMap((path) => ["--import", path]),
          ...["--import", join(import.meta.dirname, "node_runner.ts"), "--import", conftest, "--test", "fixture.test.ts"],
        ];
  // Without `NODE_TEST_CONTEXT` removed, a nested `node --test` reports to this runner and runs
  // no tests.
  const env: Record<string, string | undefined> = { ...process.env, TMPDIR: tmp, ...extra };
  delete env.NODE_TEST_CONTEXT;
  // Its own timeout, since Node's test timeout can't interrupt a sync spawn.
  const result = spawnSync(process.execPath, args, { cwd: work, env, encoding: "utf8", timeout: 50_000 });
  const output = `${result.stdout}\n${result.stderr}`;
  expect(result.status, `status ${result.status}, signal ${result.signal}, error ${result.error}\n${output}`).toBe(status);
  return output;
}

test("a run keeps its tests' dirs in one yian-test dir and removes it at the end", () => {
  const work = fs.mkdtempSync(join(tmpdir(), "yian-conftest-"));
  try {
    const tmp = join(work, "tmp");
    fs.mkdirSync(tmp);
    const output = runFixture(work, tmp, FIXTURE);

    // Unanchored: Node's TAP reporter prints a test's output as `# HOME=...`.
    const homes = [...output.matchAll(/HOME=(\S+)/g)].map((match) => relative(tmp, match[1]!).split(sep));
    expect(homes).toHaveLength(2);
    for (const parts of homes) {
      expect(parts).toHaveLength(3);
      expect(parts[0]).toStartWith("yian-test-");
      expect(parts[2]).toBe("home");
    }
    expect(homes[1]![0]).toBe(homes[0]![0]);
    expect(output).toContain("AFTERALL_HOME_EXISTS=true");
    expect(fs.readdirSync(tmp).filter((name) => name.startsWith("yian-test-"))).toEqual([]);
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
}, 60_000);

test("a run whose removal is slower than a hook's limit still passes, and leaves no dir", () => {
  const work = fs.mkdtempSync(join(tmpdir(), "yian-conftest-"));
  try {
    const tmp = join(work, "tmp");
    fs.mkdirSync(tmp);
    const removed = join(work, "removed");
    // Longer than Bun's own limit for a hook, 5 s, as a busy network disk can be.
    const slow = `import fs from "node:fs";
const { rmSync } = fs;
fs.rmSync = (path, options) => {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 6_000);
  rmSync(path, options);
  fs.appendFileSync(${JSON.stringify(removed)}, path + "\\n");
};
`;
    fs.writeFileSync(join(work, "slow.mjs"), slow);
    const fixture = `import { test } from "bun:test";
test("one", () => {});
`;
    runFixture(work, tmp, fixture, {}, 0, [join(work, "slow.mjs")]);
    const roots = fs.readFileSync(removed, "utf8").trim().split("\n");
    expect(roots.length).toBeGreaterThan(0);
    for (const root of roots) expect(relative(tmp, root)).toStartWith("yian-test-");
    expect(fs.readdirSync(tmp)).toEqual([]);
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
}, 60_000);

test("an environment without HOME finds the test's home, not the account's", () => {
  const home = process.env.HOME!;
  expect(home.split(sep).at(-3)).toStartWith("yian-test-");
  for (const value of [undefined, ""]) expect(homeDir(() => value)).toBe(home);
});

test("a sync does nothing until a file asks for the real one", () => {
  const syncMissing = () => fs.fsyncSync(2 ** 30);
  syncMissing();
  realSyncs();
  try {
    expect(syncMissing).toThrow("EBADF");
  } finally {
    skipSyncs();
  }
  syncMissing();
});

test("a test that opens a file in the account's own yian folders fails, though it caught the error", () => {
  const work = fs.mkdtempSync(join(tmpdir(), "yian-conftest-"));
  try {
    const tmp = join(work, "tmp");
    fs.mkdirSync(tmp);
    // The named import is the account's own home. No such file exists there, should the guard fail.
    const fixture = `import { expect, test } from "bun:test";
import fs from "node:fs";
import { userInfo } from "node:os";
import { join } from "node:path";
for (const folder of [".yian", ".config/yian"]) {
  test(folder, () => {
    expect(() => fs.openSync(join(userInfo().homedir, folder, "yian-conftest-none"), "r")).toThrow();
  });
}
test("after", () => {});
`;
    const output = runFixture(work, tmp, fixture, {}, 1);
    const opened = [...output.matchAll(/rror: .*the test opened \S+(\/\.\S+\/)yian-conftest-none/g)].map((match) => match[1]);
    expect(new Set(opened)).toEqual(new Set(["/.yian/", "/.config/yian/"]));
    expect(output).toMatch(/^(?:#| *) (?:pass 1|1 pass)$/m);
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
}, 60_000);

// Node's limit comes from `node_runner.ts`. `--timeout` stands in for Bun's own default, 5 s.
test.if(runtime === "bun")("every file's tests and hooks get the preload's limit, and a test's own limit still counts", () => {
  const work = fs.mkdtempSync(join(tmpdir(), "yian-conftest-"));
  try {
    const fixture = `import { afterAll, afterEach, beforeEach, test } from "bun:test";
const nap = () => new Promise((resolve) => setTimeout(resolve, 300));
beforeEach(nap);
afterEach(nap);
afterAll(nap);
test("slow", nap);
test("limited", nap, 20);
test("thrown", () => { throw new Error("at line " + new Error().stack?.match(/test\\.ts:(\\d+)/)?.[1]); });
`;
    for (const name of ["a", "b", "c"]) fs.writeFileSync(join(work, `${name}.test.ts`), fixture);
    // The preload's own hook makes each test's dir, which a busy network disk can slow down.
    const slow = `import fs from "node:fs";
const { mkdtempSync } = fs;
fs.mkdtempSync = (prefix) => {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 300);
  return mkdtempSync(prefix);
};
`;
    fs.writeFileSync(join(work, "slow.mjs"), slow);
    const preloads = ["--preload", join(work, "slow.mjs"), "--preload", join(import.meta.dirname, "conftest.ts")];
    const args = ["test", "--timeout", "100", ...preloads, "."];
    const result = spawnSync(process.execPath, args, { cwd: work, encoding: "utf8", timeout: 50_000 });
    const failed = [...result.stderr.matchAll(/^\(fail\) (.*) \[/gm)].map((match) => match[1]);
    expect(failed).toEqual(["limited", "thrown", "limited", "thrown", "limited", "thrown"]);
    // An error still names the line in the file as written.
    expect([...result.stderr.matchAll(/error: at line (.*)/g)].map((match) => match[1])).toEqual(["8", "8", "8"]);
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
});

// The variables the conformance runner strips too, and Azure's AD token.
const CREDENTIALS = {
  OPENAI_API_KEY: "sk-dev-real",
  OPENAI_BASE_URL: "https://dev.example/v1",
  AZURE_OPENAI_ENDPOINT: "https://dev.openai.azure.com/",
  AZURE_OPENAI_API_VERSION: "2025-01-01",
  AZURE_OPENAI_AD_TOKEN: "dev-ad-token",
  YIAN_DEFAULT_CONNECTION: "dev-login",
};

test("a test sees none of the developer's provider credentials or default login, and keeps the YIAN_TEST_ gates", () => {
  const work = fs.mkdtempSync(join(tmpdir(), "yian-conftest-"));
  try {
    const tmp = join(work, "tmp");
    fs.mkdirSync(tmp);
    const names = JSON.stringify([...Object.keys(CREDENTIALS), "YIAN_TEST_LIVE"]);
    const fixture = `import { test } from "bun:test";
test("env", () => {
  for (const name of ${names}) console.log(\`ENV \${name}=\${process.env[name] ?? "unset"}\`);
});
`;
    const output = runFixture(work, tmp, fixture, { ...CREDENTIALS, YIAN_TEST_LIVE: "1" });
    const seen = Object.fromEntries([...output.matchAll(/ENV (\w+)=(\S+)/g)].map((match) => [match[1], match[2]]));
    const unset = Object.fromEntries(Object.keys(CREDENTIALS).map((name) => [name, "unset"]));
    expect(seen).toEqual({ ...unset, YIAN_TEST_LIVE: "1" });
  } finally {
    fs.rmSync(work, { recursive: true, force: true });
  }
}, 60_000);
