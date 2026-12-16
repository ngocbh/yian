/**
 * The start-up steps `yian run` and `yian chat` share: reading and loading the flow file, the
 * `--connection`/`--provider`/`--model` layer, the key preflight and a fresh run's log path
 * (`defaultRunLogPath`).
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  truncateSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { PassThrough } from "node:stream";

import {
  cliLayer,
  defaultRunLogPath,
  flowFileOptions,
  freshLog,
  holeFiller,
  loadFlowFile,
  type ModelFlags,
  preflightKeys,
  readFlowText,
} from "../../src/cli/startup.ts";
import { type CliIo, CommandEnv } from "../../src/cli/utils.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { inspectTemplate, type LoadOptions, loadFlow } from "../../src/compose/loader.ts";
import { Diagnostic } from "../../src/diagnostics.ts";
import { ApiKeyCredentials, AuthError, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { aroundOpen } from "../helpers/around_open.ts";
import { folderSyncs } from "../helpers/folder_syncs.ts";
import { NO_ENV } from "../helpers/run_state_fixtures.ts";

const GREET = `id: greet
name: greet
nodes:
  hello:
    kind: code
    output: !str
    code: |
      return "hi";
output: \${hello.output}
`;

const BROKEN = `id: f
name: f
nodes:
  b:
    kind: code
    input:
      x: \${frame_typo.output}
    output: !str
    code: |
      return "hi";
output: \${b.output}
`;

let tmp: string;

const mode = (path: string) => statSync(path).mode & 0o777;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-cli-startup-"));
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** Write `content` to `tmp/flow.yaml` and return its path. */
function flowFile(content: string | Uint8Array): string {
  const path = join(tmp, "flow.yaml");
  writeFileSync(path, content);
  return path;
}

/** A non-TTY io whose stderr is collected. */
function collectingIo() {
  const chunks: string[] = [];
  const io: CliIo = {
    stdout: { write: async () => {} },
    stderr: { write: async (chunk) => void chunks.push(chunk) },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: NO_ENV,
  };
  return { io, stderr: () => chunks.join("") };
}

describe("loadFlowFile", () => {
  test("returns the loaded flow of a valid file", async () => {
    const { io, stderr } = collectingIo();
    const loaded = await loadFlowFile(flowFile(GREET), io, { engineTrace: false });
    expect(loaded).not.toBeInstanceOf(Diagnostic);
    if (loaded instanceof Diagnostic) return;
    expect(loaded.name).toBe("greet");
    expect(stderr()).toBe("");
  });

  test("a load error returns the located diagnostic, printed with no stack", async () => {
    const { io, stderr } = collectingIo();
    const loaded = await loadFlowFile(flowFile(BROKEN), io, { engineTrace: false });
    expect(loaded).toBeInstanceOf(Diagnostic);
    expect((loaded as Diagnostic).code).toBe("compose.load");
    expect(stderr()).toContain("flow.yaml:");
    expect(stderr()).toContain("frame_typo");
    expect(stderr()).not.toContain("    at ");
  });

  test("a load error with engineTrace also prints the stack", async () => {
    const { io, stderr } = collectingIo();
    const loaded = await loadFlowFile(flowFile(BROKEN), io, { engineTrace: true });
    expect(loaded).toBeInstanceOf(Diagnostic);
    expect(stderr()).toContain("flow.yaml:");
    expect(stderr()).toContain("LoadError");
    expect(stderr()).toContain("    at ");
  });

  test("a file that isn't UTF-8 returns a diagnostic naming it", async () => {
    const { io, stderr } = collectingIo();
    const path = flowFile(new Uint8Array([0x69, 0x64, 0x3a, 0x20, 0xff, 0x0a]));
    const loaded = await loadFlowFile(path, io, { engineTrace: false });
    expect(loaded).toBeInstanceOf(Diagnostic);
    expect((loaded as Diagnostic).code).toBe("compose.load");
    expect(stderr()).toBe(`can't read ${path}: not UTF-8 text\n`);
  });
});

describe("cliLayer", () => {
  test("holds only the flags that are set, and reads no store for them", () => {
    const unread = new ConnectionStore(join(tmp, "auth.json"));
    unread.read = () => {
      throw new Error("read");
    };
    const layer = (flags: ModelFlags) => cliLayer(flags, NO_ENV, unread);
    expect(layer({ provider: "x" })).toEqual({ provider: "x" });
    expect(layer({ provider: "x", model: "m" })).toEqual({ provider: "x", model: "m" });
    expect(layer({ provider: undefined, model: "" })).toEqual({});
  });

  test("a connection comes with its provider, when it is there and --provider gives none", async () => {
    const store = new ConnectionStore(join(tmp, "auth.json"));
    await store.add("work", { provider: "xai", credentials: new ApiKeyCredentials("saved-key-of-work"), model: "m" });
    const env = (name: string) => (name === "OPENAI_API_KEY" ? "env-key-of-openai" : undefined);
    const layer = (flags: ModelFlags) => cliLayer(flags, env, store);
    expect(layer({ connection: "work", model: "n" })).toEqual({ connection: "work", provider: "xai", model: "n" });
    expect(layer({ connection: "env:OPENAI_API_KEY" })).toEqual({ connection: "env:OPENAI_API_KEY", provider: "openai" });
    expect(layer({ connection: "ghost" })).toEqual({ connection: "ghost" });
    expect(layer({ connection: "work", provider: "openai" })).toEqual({ connection: "work", provider: "openai" });
    for (const key of ["saved-key-of-work", "env-key-of-openai"]) {
      expect(() => layer({ connection: key })).toThrow(/^Invalid value for --connection: A connection name can't look like an API key/);
    }
  });
});

describe("preflightKeys", () => {
  const AGENT = "id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi}\noutput: ${a.output}\n";
  const agentFlow = (): Promise<ComposedFlow> => loadFlow(AGENT, { env: NO_ENV });
  const layer = { provider: "openai", model: "gpt-5.5" };
  const noKeys = () => new CommandEnv(NO_ENV);

  test("passes when every key is set", async () => {
    const { io, stderr } = collectingIo();
    const env = new CommandEnv((name) => (name === "OPENAI_API_KEY" ? "sk-test" : NO_ENV(name)));
    expect(await preflightKeys(await agentFlow(), layer, {}, io, { env, terminal: null })).toBeNull();
    expect(stderr()).toBe("");
  });

  test("a missing key returns a run.setup diagnostic and prints its message", async () => {
    const { io, stderr } = collectingIo();
    const failed = await preflightKeys(await agentFlow(), layer, {}, io, { env: noKeys(), terminal: null });
    expect(failed).toBeInstanceOf(Diagnostic);
    expect(failed?.code).toBe("run.setup");
    expect(stderr()).toStartWith("provider 'openai' needs an API key but $OPENAI_API_KEY is not set");
  });

  test("a failed login returns a diagnostic and prints its message", async () => {
    const { io, stderr } = collectingIo();
    const terminal = {
      askText: async () => {
        throw new AuthError("login refused");
      },
    };
    const failed = await preflightKeys(await agentFlow(), layer, {}, io, { env: noKeys(), terminal });
    expect(failed?.message).toBe("login refused");
    expect(stderr()).toBe("login refused\n");
  });

  test("any other error is thrown", async () => {
    const { io } = collectingIo();
    const terminal = {
      askText: async () => {
        throw new TypeError("a bug");
      },
    };
    const checking = preflightKeys(await agentFlow(), layer, {}, io, { env: noKeys(), terminal });
    await expect(checking).rejects.toThrow("a bug");
  });

  test("a stop that closed the key prompt is thrown, not reported", async () => {
    const { io, stderr } = collectingIo();
    const stop = new AbortController();
    stop.abort(new RangeError("stopped"));
    const terminal = { askText: async () => null };
    const checking = preflightKeys(await agentFlow(), layer, {}, io, {
      env: noKeys(),
      terminal,
      signal: stop.signal,
    });
    await expect(checking).rejects.toThrow("stopped");
    expect(stderr()).toBe("");
  });
});

describe("readFlowText", () => {
  /** A sparse file of `size` bytes, which takes no room on the disk. */
  function sparse(size: number): string {
    const path = join(tmp, "large.yaml");
    writeFileSync(path, "");
    truncateSync(path, size);
    return path;
  }
  const MIB = 1024 * 1024;

  test("refuses a file larger than 511 MiB by its size, reading none of it", async () => {
    const path = sparse(5 * 1024 * MIB);
    const before = process.resourceUsage().maxRSS;
    await expect(readFlowText(path)).rejects.toThrow(`${path} is larger than 511 MiB`);
    // In KiB: the most memory the process has held grew by less than a tenth of what the limit lets in.
    expect(process.resourceUsage().maxRSS - before).toBeLessThan(50 * 1024);
  });

  test("reads a file of 511 MiB, about the longest text Node holds", async () => {
    expect((await readFlowText(sparse(511 * MIB))).length).toBe(511 * MIB);
  }, 60_000);

  test("stops at 511 MiB in a file that grows once its size is checked", async () => {
    const path = sparse(0);
    const message = aroundOpen(path, { before: () => truncateSync(path, 5 * 1024 * MIB) }, () =>
      readFlowText(path).catch((error: Error) => error.message),
    );
    expect(await message).toBe(`${path} is larger than 511 MiB`);
  }, 60_000);
});

describe("defaultRunLogPath", () => {
  test("creates the private directories and the run's folder, and not the file", () => {
    const path = defaultRunLogPath("run-1", (name) => (name === "HOME" ? tmp : undefined));
    expect(path).toBe(join(tmp, ".yian", "runs", "run-1", "log.jsonl"));
    expect(mode(join(tmp, ".yian"))).toBe(0o700);
    expect(mode(join(tmp, ".yian", "runs"))).toBe(0o700);
    expect(mode(join(tmp, ".yian", "runs", "run-1"))).toBe(0o700);
    expect(existsSync(path)).toBe(false);
  });

  test("syncs the folder above each folder it makes, and the runs folder once per run", () => {
    const env = (name: string) => (name === "HOME" ? tmp : undefined);
    const home = realpathSync(tmp);
    expect(folderSyncs(() => defaultRunLogPath("run-1", env))).toEqual([
      home,
      join(home, ".yian"),
      join(home, ".yian", "runs"),
    ]);
    expect(folderSyncs(() => defaultRunLogPath("run-2", env))).toEqual([join(home, ".yian", "runs")]);
  });

  test("makes a missing home, and the folders above it, private and synced too", () => {
    const home = join(realpathSync(tmp), "gone", "home");
    const env = (name: string) => (name === "HOME" ? home : undefined);
    const folders = [dirname(home), home, join(home, ".yian"), join(home, ".yian", "runs")];
    const synced = folderSyncs(() => defaultRunLogPath("run-1", env));
    expect(folders.map(mode)).toEqual([0o700, 0o700, 0o700, 0o700]);
    expect([...synced].sort()).toEqual([realpathSync(tmp), ...folders]);
  });

  test("forces existing directories to 0700", () => {
    mkdirSync(join(tmp, ".yian", "runs"), { recursive: true });
    chmodSync(join(tmp, ".yian"), 0o755);
    chmodSync(join(tmp, ".yian", "runs"), 0o755);
    defaultRunLogPath("run-2", (name) => (name === "HOME" ? tmp : undefined));
    expect(mode(join(tmp, ".yian"))).toBe(0o700);
    expect(mode(join(tmp, ".yian", "runs"))).toBe(0o700);
  });

  test("a state path that is a file is an error", () => {
    writeFileSync(join(tmp, ".yian"), "");
    expect(() => defaultRunLogPath("run-3", (name) => (name === "HOME" ? tmp : undefined))).toThrow(/EEXIST/);
  });

  test("a run folder path that is a file is an error", () => {
    mkdirSync(join(tmp, ".yian", "runs"), { recursive: true });
    writeFileSync(join(tmp, ".yian", "runs", "run-4"), "");
    expect(() => defaultRunLogPath("run-4", (name) => (name === "HOME" ? tmp : undefined))).toThrow(/EEXIST/);
  });
});

describe("freshLog", () => {
  test("without a log, a new run folder under ~/.yian/runs", () => {
    const fresh = freshLog(undefined, (name) => (name === "HOME" ? tmp : undefined));
    expect(fresh.path).toBe(join(tmp, ".yian", "runs", fresh.runId, "log.jsonl"));
    expect(fresh.runDir).toBe(dirname(fresh.path));
    expect(existsSync(fresh.runDir!)).toBe(true);
  });

  test("a given log is used as is, with no run folder", () => {
    const fresh = freshLog("p", (name) => (name === "HOME" ? tmp : undefined));
    expect({ path: fresh.path, runDir: fresh.runDir }).toEqual({ path: "p", runDir: null });
    expect(fresh.runId).not.toBe("");
    expect(existsSync(join(tmp, ".yian"))).toBe(false);
  });
});

describe("holeFiller", () => {
  /** A flow template with two holes, `who` before `n`. */
  const GREET2 = 'id: g\nname: g\nnodes:\n  v: !str "{{who}} {{n}}"\noutput: ${v.output}\n';

  /** Who filled each hole of the flow file at `path`, inspected as `yian check` inspects it, by name. */
  async function fillers(path: string, options: LoadOptions = {}) {
    const real = realpathSync(tmp);
    const report = await inspectTemplate(readFileSync(path, "utf8"), { ...flowFileOptions(path, NO_ENV), ...options });
    const shown = report.holes.map((hole) => [hole.name, holeFiller(report, hole, path)]);
    return JSON.parse(JSON.stringify(shown).replaceAll(real, "<tmp>"));
  }

  test("a chain file whose label is the flow's own is told apart by its place in the chain", async () => {
    // The flow's own label is `a/x.yaml` (from tmp); the file it fills, `a/a/x.yaml`, is `a/x.yaml` from `a/`.
    mkdirSync(join(tmp, "a/a"), { recursive: true });
    writeFileSync(join(tmp, "a/base.yaml"), GREET2);
    writeFileSync(join(tmp, "a/a/x.yaml"), "id: mid\ntemplate: ../base\nfill:\n  who: Mid\n");
    writeFileSync(join(tmp, "a/x.yaml"), "id: top\ntemplate: ./a/x\nfill:\n  n: Top\n");
    const report = await inspectTemplate(readFileSync(join(tmp, "a/x.yaml"), "utf8"), {
      sourceLabel: "a/x.yaml",
      baseDir: join(tmp, "a"),
      env: NO_ENV,
    });
    expect(report.chain.slice(0, 2)).toEqual(["a/x.yaml", "a/x.yaml"]);
    const path = join(realpathSync(tmp), "a/x.yaml");
    expect(report.holes.map((hole) => holeFiller(report, hole, path))).toEqual([
      { file: join(realpathSync(tmp), "a/a/x.yaml"), line: 4 },
      { file: path, line: 4 },
    ]);
  });

  test("a host's value from code is --fill, and fill text labelled <fill> is still the fill text", async () => {
    writeFileSync(join(tmp, "g.yaml"), GREET2);
    const fillText = { text: "# Acme\nn: two\n", label: "<fill>" };
    expect(await fillers(join(tmp, "g.yaml"), { fill: { who: "Ada" }, fillText })).toEqual([
      ["who", { file: "--fill", line: null }],
      ["n", { file: "<fill>", line: 2 }],
    ]);
  });

  test("a flow file reached through a symlink names its chain from its real folder", async () => {
    mkdirSync(join(tmp, "real/a"), { recursive: true });
    mkdirSync(join(tmp, "real/b"));
    writeFileSync(join(tmp, "real/b/greet2.yaml"), GREET2);
    writeFileSync(join(tmp, "real/b/mid.yaml"), "id: mid\ntemplate: ./greet2\nfill:\n  n: two\n");
    writeFileSync(join(tmp, "real/a/top.yaml"), "id: top\ntemplate: ../b/mid\nfill:\n  who: Ada\n");
    mkdirSync(join(tmp, "links"));
    symlinkSync(join(tmp, "real/a/top.yaml"), join(tmp, "links/top.yaml"));
    expect(await fillers(join(tmp, "links/top.yaml"))).toEqual([
      ["who", { file: "<tmp>/links/top.yaml", line: 4 }],
      ["n", { file: "<tmp>/real/b/mid.yaml", line: 4 }],
    ]);
  });

  test("an open hole has no filler", async () => {
    writeFileSync(join(tmp, "g.yaml"), GREET2);
    expect(await fillers(join(tmp, "g.yaml"))).toEqual([
      ["who", null],
      ["n", null],
    ]);
  });
});
