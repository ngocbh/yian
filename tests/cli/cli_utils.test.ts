// The key prompt, with a fake terminal standing in for a TTY; the argument parser, the usage text
// and `printJson`; and startup.ts's `ensureProviderKeys`, which also resolves a saved login without
// a prompt (kept here for the private home and auth store these tests share).
// The provider-key rows load the hello-agent seed from its harvested case,
// `load-core/seed_00_hello_agent`, and set a default provider and model where they rely on one.

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Writable } from "node:stream";

import { agentConnections, ensureProviderKeys } from "../../src/cli/startup.ts";
import {
  CommandEnv,
  type CommandSpec,
  ensureEnvKey,
  flush,
  forTerminal,
  helpText,
  holdForRefresh,
  HostStop,
  JSON_FORMAT,
  MissingKeyError,
  type OptionSpec,
  type ParsedArgs,
  parseCommand,
  printJson,
  STOP_SIGNALS,
  stopOnSignals,
  streamWriter,
  stripControls,
  UsageError,
  usageError,
  type Writer,
} from "../../src/cli/utils.ts";
import { type Env, forget } from "../../src/defaults.ts";
import { refreshSent, watchRefreshes } from "../../src/llm_clients/auth/refreshes.ts";
import { ConnectionUnavailable } from "../../src/llm_clients/connection.ts";
import { reprText } from "../../src/diagnostics.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { caseText } from "../helpers/declarations.ts";
import { seedLogin } from "../helpers/seed_login.ts";

// Each test's environment: a private home and auth store, so no real login is read.
let home: string;
let vars: Map<string, string>;
const base: Env = (name) => vars.get(name);

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "yian-cli-utils-"));
  vars = new Map([
    ["HOME", home],
    ["YIAN_AUTH_FILE", join(home, "auth.json")],
  ]);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

interface Prompt {
  label: string;
  initial?: string;
  secret?: boolean;
}

/** A fake terminal answering `askText` from `answers` (one per prompt) or with one answer always. */
function fakeTerminal(answers: (string | null)[] | string | null) {
  const prompts: Prompt[] = [];
  const queue = Array.isArray(answers) ? [...answers] : null;
  return {
    prompts,
    askText: async (label: string, options: { initial?: string; secret?: boolean } = {}) => {
      prompts.push({ label, ...options });
      if (queue === null) return answers as string | null;
      if (queue.length === 0) throw new Error("no answer left");
      return queue.shift()!;
    },
  };
}

/** Return the error `promise` rejects with. */
async function rejection(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

/** Return the error `run` throws. */
function thrown(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a throw");
}

describe("ensureEnvKey", () => {
  test("returns an existing value", async () => {
    vars.set("OPENAI_API_KEY", "sk-oai");
    expect(await ensureEnvKey("openai", { env: new CommandEnv(base), terminal: null })).toBe("sk-oai");
  });

  test("keyless and unknown providers give null", async () => {
    const env = new CommandEnv(base);
    expect(await ensureEnvKey("ollama", { env, terminal: null })).toBeNull();
    expect(await ensureEnvKey("totally-made-up", { env, terminal: null })).toBeNull();
  });

  test("matches the provider case-insensitively", async () => {
    vars.set("OPENAI_API_KEY", "sk-oai");
    expect(await ensureEnvKey("OPENAI", { env: new CommandEnv(base), terminal: null })).toBe("sk-oai");
  });

  test("a saved login is not consulted", async () => {
    await seedLogin(base, { provider: "anthropic", key: "saved-k", model: "m" });
    const error = await rejection(ensureEnvKey("anthropic", { env: new CommandEnv(base), terminal: null }));
    expect(error.message).toMatch(/ANTHROPIC_API_KEY.*run `yian connection add anthropic`/);
  });

  test("without a terminal the message names the variable and the login command", async () => {
    const error = await rejection(ensureEnvKey("OpenAI", { env: new CommandEnv(base), terminal: null }));
    expect(error.message).toBe(
      "provider 'OpenAI' needs an API key but $OPENAI_API_KEY is not set (set it in the environment, " +
        "or run interactively to be prompted). Or run `yian connection add openai` to save a connection",
    );
  });

  test("prompts with a secret field, strips, sets and returns the key", async () => {
    const env = new CommandEnv(base);
    const terminal = fakeTerminal([" sk-new "]);
    expect(await ensureEnvKey("openai", { env, terminal })).toBe("sk-new");
    expect(terminal.prompts).toEqual([{ label: "Enter OPENAI_API_KEY for provider 'openai':", secret: true }]);
    expect(env.read("OPENAI_API_KEY")).toBe("sk-new");
    expect(vars.has("OPENAI_API_KEY")).toBe(false);
  });

  test("empty answers end after the attempts", async () => {
    const terminal = fakeTerminal(["", " ", ""]);
    const error = await rejection(ensureEnvKey("openai", { env: new CommandEnv(base), terminal }));
    expect(error.message).toBe("no API key provided for 'openai' ($OPENAI_API_KEY) after 3 attempts");
  });

  test("the last attempt can succeed", async () => {
    const terminal = fakeTerminal(["  ", "", "sk-typed"]);
    expect(await ensureEnvKey("anthropic", { env: new CommandEnv(base), terminal })).toBe("sk-typed");
    expect(terminal.prompts).toHaveLength(3);
  });

  test("a cancel throws at once", async () => {
    const terminal = fakeTerminal([null]);
    const error = await rejection(ensureEnvKey("openai", { env: new CommandEnv(base), terminal }));
    expect(error.message).toBe("no API key provided for 'openai' ($OPENAI_API_KEY)");
    expect(terminal.prompts).toHaveLength(1);
  });

  test("accepts Google's later key variable, as the Google client does", async () => {
    vars.set("GEMINI_API_KEY", "sk-gemini");
    expect(await ensureEnvKey("google", { env: new CommandEnv(base), terminal: null })).toBe("sk-gemini");
    vars.set("GOOGLE_API_KEY", "sk-google");
    expect(await ensureEnvKey("google", { env: new CommandEnv(base), terminal: null })).toBe("sk-google");
  });

  test("names every key variable when none is set, and prompts for the first", async () => {
    const error = await rejection(ensureEnvKey("google", { env: new CommandEnv(base), terminal: null }));
    expect(error.message).toBe(
      "provider 'google' needs an API key but $GOOGLE_API_KEY or $GEMINI_API_KEY is not set (set it in the " +
        "environment, or run interactively to be prompted). Or run `yian connection add google` to save a connection",
    );
    const env = new CommandEnv(base);
    const terminal = fakeTerminal(["sk-typed"]);
    expect(await ensureEnvKey("google", { env, terminal })).toBe("sk-typed");
    expect(terminal.prompts).toEqual([{ label: "Enter GOOGLE_API_KEY for provider 'google':", secret: true }]);
    expect(env.read("GOOGLE_API_KEY")).toBe("sk-typed");
  });

  test("skips an unset optional key", async () => {
    const terminal = fakeTerminal("typed");
    expect(await ensureEnvKey("vllm", { env: new CommandEnv(base), terminal })).toBeNull();
    expect(terminal.prompts).toEqual([]);
    vars.set("VLLM_API_KEY", "sk-vllm");
    expect(await ensureEnvKey("vllm", { env: new CommandEnv(base), terminal: null })).toBe("sk-vllm");
  });
});

describe("agentConnections / ensureProviderKeys pre-flight", () => {
  // `caseText` applies the case's env to the process's defaults.
  afterEach(() => forget());

  // The hello-agent seed: one agent, `note`, that sets no provider or model.
  const helloAgent = () =>
    loadFlow(caseText("load-core/seed_00_hello_agent").text, { env: base });

  /** Each connection the agent requests as `[provider, the name requested, whether it is there]`. */
  async function connectionsOf(cliCfg: Record<string, string>): Promise<[string, string | null, boolean][]> {
    const connections = agentConnections(await helloAgent(), cliCfg, { env: base });
    return connections.map(({ provider, name, connection }) => [provider, name, connection !== null]);
  }

  /** Set a default connection and model. */
  function conftestDefaults(): void {
    vars.set("YIAN_DEFAULT_CONNECTION", "env:OPENAI_API_KEY");
    vars.set("YIAN_DEFAULT_MODEL", "gpt-5.5");
  }

  test("fails when nothing sets a provider", async () => {
    const flow = await helloAgent();
    const error = thrown(() => agentConnections(flow, {}, { env: base }));
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toMatch(/^Agent 'note' has no provider or model; .*--provider\/--model/);
  });

  test("use the environment then the saved default", async () => {
    vars.set("YIAN_DEFAULT_CONNECTION", "env:ANTHROPIC_API_KEY");
    vars.set("YIAN_DEFAULT_MODEL", "env-model");
    vars.set("ANTHROPIC_API_KEY", "sk-present");
    expect(await connectionsOf({})).toEqual([["anthropic", "env:ANTHROPIC_API_KEY", true]]);
    vars.delete("YIAN_DEFAULT_CONNECTION");
    vars.delete("YIAN_DEFAULT_MODEL");
    await seedLogin(base, { provider: "xai", key: "key", model: "saved-model" });
    expect(await connectionsOf({})).toEqual([["xai", "xai", true]]);
  });

  test("the CLI layer fills the gap", async () => {
    vars.set("YIAN_DEFAULT_MODEL", "gpt-5.5");
    vars.set("OPENAI_API_KEY", "sk-present");
    // The agent sets no provider, so the CLI layer fills it.
    expect(await connectionsOf({ provider: "openai" })).toEqual([["openai", "env:OPENAI_API_KEY", true]]);
    // A provider with no connection at all requests none yet: its key is asked for.
    expect(await connectionsOf({ provider: "xai", model: "m" })).toEqual([["xai", null, false]]);
  });

  /** An agent whose model is known only when it runs, so a run's start leaves its connection to it; `asks` is the rest of its `llm_config`. */
  const lateAgent = (asks = "") =>
    loadFlow(
      "id: f\nname: f\nnodes:\n  pick: {kind: code, output: !str , code: \"return 'm'\"}\n" +
        `  a: {kind: agent, prompt: hi, llm_config: {${asks}model: '\${pick.output}'}}\noutput: \${a.output}\n`,
      { env: base },
    );

  test("a default connection that is missing is said to be the default", async () => {
    vars.set("YIAN_DEFAULT_CONNECTION", "team");
    const flow = await lateAgent();
    const error = thrown(() => agentConnections(flow, {}, { env: base }));
    expect(error).toBeInstanceOf(ConnectionUnavailable);
    expect(error).toMatchObject({ reason: "no_default", connection: null, provider: null });
    expect(error.message).toStartWith("the default connection 'team' is missing");
  });

  test("a connection it names that isn't saved is refused as the run's start refuses it", async () => {
    const flow = await lateAgent("connection: ghost, provider: xai, ");
    const error = thrown(() => agentConnections(flow, {}, { env: base }));
    expect(error).toBeInstanceOf(ConnectionUnavailable);
    expect(error).toMatchObject({ reason: "no_such_connection", connection: "ghost", provider: "xai" });
    expect(error.message).toBe(
      "there is no connection 'ghost' to use; add it with `yian connection add ghost --provider xai`, or pick one " +
        "`yian connection list` lists",
    );
  });

  test("no key is asked for an agent whose provider isn't known before it runs", async () => {
    const flow = await lateAgent();
    expect(agentConnections(flow, {}, { env: base })).toEqual([]);
    const terminal = fakeTerminal("typed");
    await ensureProviderKeys(flow, {}, {}, { env: new CommandEnv(base), terminal });
    expect(terminal.prompts).toEqual([]);
  });

  test("ensureProviderKeys passes when the key is present", async () => {
    conftestDefaults();
    vars.set("OPENAI_API_KEY", "sk-present");
    await ensureProviderKeys(await helloAgent(), {}, {}, { env: new CommandEnv(base), terminal: null });
  });

  test("ensureProviderKeys throws when the key is missing", async () => {
    const flow = await helloAgent();
    const context = { env: new CommandEnv(base), terminal: null };
    const error = await rejection(ensureProviderKeys(flow, { provider: "openai", model: "gpt-5.5" }, {}, context));
    expect(error).toBeInstanceOf(MissingKeyError);
    expect(error.message).toContain("OPENAI_API_KEY");
  });

  test("a saved login is resolved without a key prompt", async () => {
    await seedLogin(base, { provider: "anthropic", key: "saved-k", model: "m" });
    const terminal = fakeTerminal("typed");
    await ensureProviderKeys(await helloAgent(), {}, {}, { env: new CommandEnv(base), terminal });
    expect(terminal.prompts).toEqual([]);
  });
});

describe("CommandEnv", () => {
  test("a set name shadows the base; others fall through", () => {
    vars.set("A", "base-a");
    vars.set("B", "base-b");
    const env = new CommandEnv(base);
    env.set("A", "set-a");
    const read = env.read;
    expect(read("A")).toBe("set-a");
    expect(read("B")).toBe("base-b");
    expect(read("C")).toBeUndefined();
  });
});

const RUN: CommandSpec = {
  name: "run",
  summary: "Start or recover a durable flow run and print its terminal output.",
  positionals: [{ name: "flow", help: "Path to a flow .yaml", path: { exists: true, dir: false, readable: true } }],
  options: [
    { name: "input", short: "i", type: "string", multiple: true, help: "An input as k=v (repeatable)." },
    {
      name: "resume",
      type: "string",
      path: { exists: true, dir: false, readable: true, writable: true },
      help: "Recover the run recorded at PATH.",
    },
    { name: "log", type: "string", path: { dir: false }, help: "Create a fresh durable run log at PATH." },
    { name: "work-dir", type: "string", path: { dir: true }, metavar: "DIR", help: "Keep scratch files under DIR." },
    { name: "quiet", short: "q", type: "boolean", help: "Suppress per-node progress." },
    { name: "num-workers", short: "w", type: "int", min: 0, help: "Worker pool size." },
    { name: "json", type: "boolean", help: "Print one yian.cli.v1 JSON document on stdout." },
  ],
};

const CHECK: CommandSpec = {
  name: "check",
  summary: "Load each flow without running it and report whether it loads.",
  positionals: [{ name: "flows", help: "Paths to flow .yaml files.", variadic: true }],
  options: [
    { name: "json", type: "boolean", help: "Print one yian.cli.v1 JSON document on stdout." },
    { name: "root", type: "string", path: { exists: true, dir: true }, help: "Load flows only from here." },
  ],
};

describe("parseCommand", () => {
  let flow: string;
  beforeEach(() => {
    flow = join(home, "flow.yaml");
    writeFileSync(flow, "flow: {}\n");
  });

  /** Return the usage error message `argv` gives for `spec`. */
  function usage(spec: CommandSpec, argv: string[]): string {
    const error = thrown(() => parseCommand(spec, argv));
    expect(error).toBeInstanceOf(UsageError);
    return error.message;
  }

  test("long and short options, --opt=value, repeatable options, ints and booleans", () => {
    expect(parseCommand(RUN, ["-i", "a=1", "--input=b=2", "--input", "c=3", "-w", "0", "-q", "--json", flow])).toEqual({
      help: false,
      args: { flow },
      options: { input: ["a=1", "b=2", "c=3"], "num-workers": 0, quiet: true, json: true },
    });
    expect(parseCommand(RUN, [flow, "--num-workers=12"])).toEqual({
      help: false,
      args: { flow },
      options: { input: [], "num-workers": 12, quiet: false, json: false },
    });
  });

  test("int options are checked", () => {
    expect(usage(RUN, [flow, "-w", "x"])).toBe("Invalid value for '--num-workers' / '-w': 'x' is not a valid integer.");
    // Past 2^53 a Number loses digits, and 309 digits or more read as Infinity.
    for (const text of ["9007199254740992", "99999999999999999999", "9".repeat(400)]) {
      expect(usage(RUN, [flow, "-w", text])).toBe(
        `Invalid value for '--num-workers' / '-w': '${text}' is not a valid integer.`,
      );
    }
    expect(parseCommand(RUN, [flow, "-w", "9007199254740991"])).toMatchObject({
      options: { "num-workers": 9007199254740991 },
    });
    for (const argv of [["--num-workers=-1"], ["-w-1"]]) {
      expect(usage(RUN, [flow, ...argv])).toBe("Invalid value for '--num-workers' / '-w': -1 is not in the range x>=0.");
    }
  });

  test("a value-taking option takes the next word even when it starts with -, as Click does", () => {
    const range = "Invalid value for '--num-workers' / '-w': -1 is not in the range x>=0.";
    for (const argv of [["-w", "-1"], ["--num-workers", "-1"], ["-qw", "-1"]]) {
      expect(usage(RUN, [flow, ...argv])).toBe(range);
    }
    expect(parseCommand(RUN, [flow, "-i", "-x=1", "--input", "--json", "-q"])).toEqual({
      help: false,
      args: { flow },
      options: { input: ["-x=1", "--json"], quiet: true, json: false },
    });
    // A flag takes no value, so a flag before a dash word stays two flags.
    const verbose: OptionSpec = { name: "verbose", short: "v", type: "boolean", help: "Show node outputs." };
    const withVerbose: CommandSpec = { ...RUN, options: [...RUN.options, verbose] };
    expect(parseCommand(withVerbose, [flow, "--quiet", "-v"])).toMatchObject({
      options: { quiet: true, verbose: true },
    });
    // After a bare `--`, an option name is a positional and takes nothing.
    expect(parseCommand(CHECK, ["a.yaml", "--", "--root", "-x"])).toMatchObject({
      args: { flows: ["a.yaml", "--root", "-x"] },
    });
    expect(usage(RUN, [flow, "--input"])).toBe("Option '--input' requires an argument.");
  });

  test("float options accept signs, underscores, exponents and inf", () => {
    const timeout: OptionSpec = { name: "timeout", type: "float", metavar: "FLOAT", help: "Seconds." };
    const spec: CommandSpec = { name: "models", summary: "Models.", positionals: [], options: [timeout] };
    const value = (text: string) => (parseCommand(spec, [`--timeout=${text}`]) as ParsedArgs).options["timeout"];
    const accepted: [string, number][] = [
      ["0.5", 0.5],
      [" 2 ", 2],
      [".5", 0.5],
      ["5.", 5],
      ["+1.5", 1.5],
      ["1_0.5", 10.5],
      ["1e3", 1000],
      ["1E3", 1000],
      ["1e1_0", 1e10],
      ["\t.5\n", 0.5],
      ["-1", -1],
      ["inf", Infinity],
      ["-Infinity", -Infinity],
      ["nan", NaN],
      ["NaN", NaN],
      ["+nan", NaN],
    ];
    for (const [text, expected] of accepted) expect(value(text)).toBe(expected);
    expect(parseCommand(spec, ["--timeout", "8"])).toEqual({ help: false, args: {}, options: { timeout: 8 } });
    expect(parseCommand(spec, [])).toEqual({ help: false, args: {}, options: {} });
    for (const text of ["x", "", "1__0", "_1", "1_", "1_.5", "1._5", "1e", "0x10", "infinit", "\x1c1"]) {
      expect(usage(spec, [`--timeout=${text}`])).toBe(`Invalid value for '--timeout': ${reprText(text)} is not a valid float.`);
    }
    expect(usage(spec, ["--timeout", "x"])).toBe("Invalid value for '--timeout': 'x' is not a valid float.");
    expect(helpText(spec)).toContain("  --timeout FLOAT  Seconds.\n");
    const { metavar: _, ...bare } = timeout;
    expect(helpText({ ...spec, options: [bare] })).toContain("  --timeout FLOAT  Seconds.\n");
  });

  test("variadic positionals, and -- ends the options", () => {
    expect(parseCommand(CHECK, ["a.yaml", "b.yaml", "--", "--json"])).toEqual({
      help: false,
      args: { flows: ["a.yaml", "b.yaml", "--json"] },
      options: { json: false },
    });
  });

  test("an optional positional, given and omitted", () => {
    const chat: CommandSpec = {
      name: "chat",
      summary: "Chat.",
      positionals: [{ name: "flow", help: "Flow.", optional: true }],
      options: [],
    };
    expect(parseCommand(chat, ["a.yaml"])).toEqual({ help: false, args: { flow: "a.yaml" }, options: {} });
    expect(parseCommand(chat, [])).toEqual({ help: false, args: {}, options: {} });
    expect(helpText(chat).startsWith("Usage: yian chat [OPTIONS] [FLOW]\n")).toBe(true);
  });

  test("a missing positional", () => {
    expect(usage(RUN, ["-q"])).toBe("Missing argument 'FLOW'.");
    expect(usage(CHECK, ["--json"])).toBe("Missing argument 'FLOWS...'.");
  });

  test("an extra positional", () => {
    expect(usage(RUN, [flow, "x"])).toBe("Got unexpected extra argument(s) (x)");
    expect(usage(RUN, [flow, "x", "y"])).toBe("Got unexpected extra argument(s) (x y)");
    const hidden = "Got an unexpected extra argument; a key is never read from the command line";
    expect(usage({ ...RUN, hidesExtra: true }, [flow, "x", "y"])).toBe(hidden);
    const some: CommandSpec = { ...RUN, hidesExtra: ["log"] };
    expect(usage(some, [flow, "x"])).toBe("Got unexpected extra argument(s) (x)");
    expect(usage(some, [flow, "x", "--log", "y"])).toBe(hidden);
    // Nor is one that looks like a key shown, or a path that isn't there.
    const key = "sk-proj-AbCdEf0123456789";
    expect(usage(RUN, [flow, key])).toBe(hidden);
    expect(usage(RUN, [flow, `x=${key}`])).toBe(hidden);
    const none = "there is no such file; a key is never read from the command line";
    expect(usage(RUN, [key])).toBe(`Invalid value for 'FLOW': ${none}`);
    expect(usage(RUN, [flow, "--resume", key])).toBe(`Invalid value for '--resume': ${none}`);
  });

  test("an unknown option, a missing value, a value on a boolean", () => {
    expect(usage(RUN, [flow, "--nope"])).toBe("No such option: --nope");
    expect(usage(RUN, [flow, "-x"])).toBe("No such option: -x");
    expect(usage(RUN, [flow, "--input"])).toBe("Option '--input' requires an argument.");
    expect(usage(RUN, [flow, "--json=1"])).toBe("Option '--json' does not take a value.");
    expect(usage(RUN, [flow, "--quiet=1"])).toBe("Option '--quiet' does not take a value.");
  });

  test("--help returns help before any other check", () => {
    expect(parseCommand(RUN, ["--help"])).toEqual({ help: true });
    expect(parseCommand(RUN, ["missing.yaml", "--help"])).toEqual({ help: true });
  });

  test("file checks", () => {
    const missing = join(home, "missing.yaml");
    expect(usage(RUN, [missing])).toBe(`Invalid value for 'FLOW': File '${missing}' does not exist.`);
    expect(usage(RUN, [home])).toBe(`Invalid value for 'FLOW': File '${home}' is a directory.`);
    expect(usage(RUN, [flow, "--log", home])).toBe(`Invalid value for '--log': File '${home}' is a directory.`);
    expect(parseCommand(RUN, [flow, "--log", missing])).toMatchObject({ options: { log: missing } });
    // Declared order: the positional is checked before `--resume`.
    expect(usage(RUN, ["--resume", missing, missing])).toContain("Invalid value for 'FLOW'");
  });

  test.skipIf(process.getuid?.() === 0)("readable and writable checks", () => {
    const locked = join(home, "locked.yaml");
    writeFileSync(locked, "");
    chmodSync(locked, 0o000);
    expect(usage(RUN, [locked])).toBe(`Invalid value for 'FLOW': File '${locked}' is not readable.`);
    const readOnly = join(home, "run.jsonl");
    writeFileSync(readOnly, "");
    chmodSync(readOnly, 0o444);
    expect(usage(RUN, [flow, "--resume", readOnly])).toBe(
      `Invalid value for '--resume': File '${readOnly}' is not writable.`,
    );
  });

  test("directory checks", () => {
    const missing = join(home, "nodir");
    expect(usage(CHECK, ["--root", missing, "x.yaml"])).toBe(`Invalid value for '--root': Directory '${missing}' does not exist.`);
    expect(usage(CHECK, ["--root", flow, "x.yaml"])).toBe(`Invalid value for '--root': Directory '${flow}' is a file.`);
    expect(usage(RUN, [flow, "--work-dir", flow])).toBe(`Invalid value for '--work-dir': Directory '${flow}' is a file.`);
    const work = join(home, "work");
    mkdirSync(work);
    expect(parseCommand(CHECK, ["--root", work, "x.yaml"])).toMatchObject({ options: { root: work } });
  });
});

describe("helpText and usageError", () => {
  test("help starts with the usage line and lists every parameter", () => {
    const text = helpText(RUN);
    expect(text.startsWith("Usage: yian run [OPTIONS] FLOW\n")).toBe(true);
    expect(text).toContain(RUN.summary);
    expect(text).toContain("Path to a flow .yaml");
    expect(text).toContain("-w, --num-workers INTEGER");
    expect(text).toContain("--work-dir DIR");
    expect(text).toContain("--help");
    expect(helpText(CHECK).startsWith("Usage: yian check [OPTIONS] FLOWS...\n")).toBe(true);
  });

  test("a usage error names the command, its help and the error", () => {
    expect(usageError(RUN, new UsageError("Missing argument 'FLOW'."))).toBe(
      "Usage: yian run [OPTIONS] FLOW\nTry 'yian run --help' for help.\n\nError: Missing argument 'FLOW'.\n",
    );
  });
});

describe("printJson", () => {
  test("writes format first, the rest key-sorted as a run-log line", async () => {
    const chunks: string[] = [];
    const out: Writer = { write: async (text) => void chunks.push(text) };
    await printJson({ z: 2n, a: 2, inf: Infinity, nested: { b: 1n, a: "x" } }, out);
    expect(chunks).toEqual([
      `{"format":"${JSON_FORMAT}","a":2.0,"inf":{"$float":"inf"},"nested":{"a":"x","b":1},"z":2}\n`,
    ]);
    chunks.length = 0;
    await printJson({}, out);
    expect(chunks).toEqual(['{"format":"yian.cli.v1"}\n']);
    chunks.length = 0;
    // A one-key document isn't escaped: with `format` it has two keys.
    await printJson({ $record: 1n }, out);
    expect(chunks).toEqual(['{"format":"yian.cli.v1","$record":1}\n']);
  });

  test("resolves after the write's callback", async () => {
    let release!: () => void;
    const out: Writer = { write: () => new Promise<void>((resolve) => (release = resolve)) };
    let done = false;
    const printed = printJson({ ok: true }, out).then(() => (done = true));
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(done).toBe(false);
    release();
    await printed;
    expect(done).toBe(true);
  });
});

describe("streamWriter", () => {
  test("flush waits for the last write", async () => {
    const written: string[] = [];
    const callbacks: (() => void)[] = [];
    const stream = new Writable({
      highWaterMark: 1,
      write(chunk, _encoding, callback) {
        written.push(String(chunk));
        callbacks.push(() => callback());
      },
    });
    const writer = streamWriter(stream);
    void writer.write("a");
    void writer.write("b");
    let flushed = false;
    const io = { stdout: writer, stderr: writer, stdin: process.stdin, stderrStream: process.stderr, env: base };
    const done = flush(io).then(() => (flushed = true));
    while (callbacks.length > 0 || written.length < 2) {
      await new Promise((resolve) => setTimeout(resolve, 1));
      expect(flushed).toBe(false);
      callbacks.shift()?.();
    }
    await done;
    expect(written).toEqual(["a", "b"]);
  });

  test("a write to a closed pipe resolves quietly", async () => {
    const stream = new Writable({
      write(_chunk, _encoding, callback) {
        callback(Object.assign(new Error("write EPIPE"), { code: "EPIPE" }));
      },
    });
    const writer = streamWriter(stream);
    await writer.write("lost");
    await writer.write("after");
  });

  test("another write error rejects", async () => {
    const stream = new Writable({
      write(_chunk, _encoding, callback) {
        callback(Object.assign(new Error("write EIO"), { code: "EIO" }));
      },
    });
    const error = await rejection(streamWriter(stream).write("x"));
    expect(error.message).toBe("write EIO");
  });
});

describe("stopOnSignals", () => {
  const SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;
  const listeners = (target: EventEmitter) => SIGNALS.map((name) => target.listenerCount(name));

  test("each signal aborts with a HostStop naming it and removes all three listeners", () => {
    for (const name of SIGNALS) {
      const target = new EventEmitter();
      const controller = new AbortController();
      stopOnSignals(controller, target);
      expect(listeners(target)).toEqual([1, 1, 1]);
      target.emit(name);
      expect(controller.signal.reason).toBeInstanceOf(HostStop);
      expect(controller.signal.reason.signal).toBe(name);
      expect(listeners(target)).toEqual([0, 0, 0]);
    }
  });

  test("what listens for the abort runs before the listeners go", () => {
    const target = new EventEmitter();
    const controller = new AbortController();
    const during: number[][] = [];
    controller.signal.addEventListener("abort", () => during.push(listeners(target)));
    stopOnSignals(controller, target);
    target.emit("SIGINT");
    expect(during).toEqual([[1, 1, 1]]);
    expect(listeners(target)).toEqual([0, 0, 0]);
  });

  test("with `finishes`, they stay until the disposer runs, and the first signal is the reason", () => {
    const target = new EventEmitter();
    const controller = new AbortController();
    const dispose = stopOnSignals(controller, target, { finishes: true });
    for (const name of ["SIGTERM", "SIGTERM", "SIGINT"]) target.emit(name);
    expect(controller.signal.reason.signal).toBe("SIGTERM");
    expect(listeners(target)).toEqual([1, 1, 1]);
    dispose();
    expect(listeners(target)).toEqual([0, 0, 0]);
  });

  test("the disposer removes the listeners", () => {
    const target = new EventEmitter();
    const controller = new AbortController();
    const dispose = stopOnSignals(controller, target);
    dispose();
    expect(listeners(target)).toEqual([0, 0, 0]);
    expect(controller.signal.aborted).toBe(false);
  });

  test("an already aborted controller keeps its reason and still removes them", () => {
    const target = new EventEmitter();
    const controller = new AbortController();
    const first = new HostStop("SIGINT");
    controller.abort(first);
    stopOnSignals(controller, target);
    target.emit("SIGTERM");
    expect(controller.signal.reason).toBe(first);
    expect(listeners(target)).toEqual([0, 0, 0]);
  });
});

describe("holdForRefresh", () => {
  /** A guard over a fake process, whose second passes when `second` is called. */
  function guarded() {
    const target = new EventEmitter();
    const [ends, lines]: [string[], string[]] = [[], []];
    const sleeps: PromiseWithResolvers<void>[] = [];
    const sleep = (ms: number, signal?: AbortSignal) => {
      expect(ms).toBe(1_000);
      const slept = Promise.withResolvers<void>();
      signal!.addEventListener("abort", () => slept.reject(signal!.reason));
      sleeps.push(slept);
      return slept.promise;
    };
    const { saved, refreshWait, off } = holdForRefresh({
      target,
      end: (signal) => void ends.push(signal),
      say: (line) => void lines.push(line),
      scheduler: { now: () => 0, sleep },
    });
    const second = async () => {
      for (const slept of sleeps.splice(0)) slept.resolve();
      await Promise.resolve();
      await new Promise((resolve) => setTimeout(resolve, 0));
    };
    return { target, ends, lines, saved, refreshWait, off, second, sleeps };
  }
  const names = (target: EventEmitter) => target.eventNames().length;

  test("a signal nobody takes waits for the save, then ends the process as it would have", async () => {
    const { target, ends, lines, second, off } = guarded();
    try {
      expect(names(target)).toBe(0);
      const [first, other] = [refreshSent(), refreshSent()];
      target.emit("SIGTERM");
      target.emit("SIGINT");
      await second();
      first();
      first();
      expect([ends, lines]).toEqual([[], ["Waiting for a token's refresh, so the new token is saved; it can take up to a minute after the last one goes out"]]);
      other();
      // The first that came, once, and with no listener left to take it.
      expect([ends, names(target)]).toEqual([["SIGTERM"], 0]);
      refreshSent()();
      expect([ends, lines.length]).toEqual([["SIGTERM"], 1]);
    } finally {
      off();
    }
  });

  test("a guard made while a refresh is out holds a signal until the save", () => {
    const done = refreshSent();
    const { target, ends, off } = guarded();
    try {
      target.emit("SIGTERM");
      expect([ends, names(target)]).toEqual([[], 3]);
      done();
      expect([ends, names(target)]).toEqual([["SIGTERM"], 0]);
    } finally {
      off();
      done();
    }
  });

  test("a guard made as a refresh goes out holds the signals once, until the save", () => {
    const made: { guard: ReturnType<typeof guarded> | null } = { guard: null };
    const off = watchRefreshes((out) => {
      if (out) made.guard ??= guarded();
    });
    try {
      const [first, second] = [refreshSent(), refreshSent()];
      expect(made.guard!.target.listenerCount("SIGINT")).toBe(1);
      first();
      second();
      expect(names(made.guard!.target)).toBe(0);
    } finally {
      off();
      made.guard?.off();
    }
  });

  test.each(STOP_SIGNALS)("%s waits for the save", (signal) => {
    const { target, ends, off } = guarded();
    try {
      const done = refreshSent();
      target.emit(signal);
      expect(ends).toEqual([]);
      done();
      expect(ends).toEqual([signal]);
    } finally {
      off();
    }
  });

  test.each<[string, (guard: ReturnType<typeof guarded>) => unknown, number]>([
    ["a signal ends the process", ({ target }) => target.emit("SIGINT"), 1],
    ["a command that a signal stopped ends", ({ target }) => target.on("SIGINT", () => {}).emit("SIGINT"), 1],
    ["the process waits for it at its end", ({ saved }) => saved(), 1],
    ["nothing waits for it: its caller says so", () => {}, 0],
  ])("a token that isn't saved is said when %s", (_, wait, said) => {
    const guard = guarded();
    try {
      const [first, other] = [refreshSent(), refreshSent()];
      wait(guard);
      first(new Error("the disk is full\x1b[2J"));
      expect(guard.lines).toEqual([]);
      other();
      const line = "The new token couldn't be saved (the disk is full); you may need to sign in again";
      expect(guard.lines).toEqual(Array(said).fill(line));
      // The next one is saved.
      const next = refreshSent();
      wait(guard);
      next();
      expect(guard.lines).toHaveLength(said);
    } finally {
      guard.off();
    }
  });

  test("one a command takes is the command's: only the second waits", async () => {
    const { target, ends, off } = guarded();
    try {
      const controller = new AbortController();
      stopOnSignals(controller, target);
      const done = refreshSent();
      target.emit("SIGINT");
      expect(controller.signal.aborted).toBe(true);
      done();
      expect(ends).toEqual([]);
      const again = refreshSent();
      target.emit("SIGINT");
      again();
      expect(ends).toEqual(["SIGINT"]);
    } finally {
      off();
    }
  });

  test("it says what it waits for a second after a stop, taken or not, and only while a refresh is out", async () => {
    const { target, lines, second, off, sleeps } = guarded();
    try {
      target.on("SIGINT", () => {});
      const done = refreshSent();
      expect(sleeps).toEqual([]);
      target.emit("SIGINT");
      target.emit("SIGINT");
      expect(sleeps).toHaveLength(1);
      done();
      await second();
      expect(lines).toEqual([]);
      target.emit("SIGINT");
      expect(sleeps).toEqual([]);
    } finally {
      off();
    }
  });

  test("a command prints the line its own way until it is over, and says it is ending", async () => {
    const { target, lines, saved, refreshWait, second, off, sleeps } = guarded();
    try {
      target.on("SIGINT", () => {});
      const drawn: string[] = [];
      const ending = refreshWait((line) => void drawn.push(line));
      const first = refreshSent();
      expect(sleeps).toEqual([]);
      target.emit("SIGINT");
      await second();
      ending();
      await second();
      expect([lines.length, drawn.length]).toEqual([0, 1]);
      first();
      // A refresh sent while it ends counts as well.
      const next = refreshSent();
      await second();
      expect([lines.length, drawn.length]).toEqual([0, 2]);
      next(new Error("the disk is full"));
      expect([lines.length, drawn.splice(2)]).toEqual([0, [expect.stringContaining("the disk is full")]]);
      ending();
      expect(sleeps).toEqual([]);
      // A chat that goes on from another calls it again: it isn't ending yet.
      refreshWait((line) => void drawn.push(line));
      const last = refreshSent();
      expect(sleeps).toEqual([]);
      const waited = saved();
      await second();
      expect([lines.length, drawn.length]).toEqual([1, 2]);
      last();
      await waited;
    } finally {
      off();
    }
  });

  test("`saved` waits for what is out, and says so after a second", async () => {
    const { lines, saved, second, off, sleeps } = guarded();
    try {
      await saved();
      expect(sleeps).toEqual([]);
      const done = refreshSent();
      let over = false;
      const waited = saved().then(() => (over = true));
      await second();
      expect([over, lines.length]).toEqual([false, 1]);
      done();
      await waited;
    } finally {
      off();
    }
  });
});

describe("stripControls", () => {
  test.each<[string, string, string]>([
    ["an OSC 52 clipboard write ended by BEL", "a\x1b]52;c;aGk=\x07b", "ab"],
    ["an OSC 8 hyperlink ended by ST", "\x1b]8;;https://x.example\x1b\\link\x1b]8;;\x1b\\", "link"],
    ["an OSC ended by C1 ST", "\x9d0;title\x9cok", "ok"],
    ["a CSI cursor move and colour", "\x1b[2J\x1b[1;31mred\x1b[0m\x1b[?25l", "red"],
    ["a C1 CSI", "a\x9b2Jb", "ab"],
    ["a DCS string", "a\x1bPq#0\x1b\\b", "ab"],
    ["two-byte ESC sequences", "\x1b7a\x1b(Bb\x1bc", "ab"],
    ["an unended OSC, leaving its text", "a\x1b]8;;x", "a8;;x"],
    ["C0, DEL and C1 controls, a lone CR among them", "a\x00\x07\x08\rb\x7f\x85c", "abc"],
    ["kept newlines and tabs, CRLF read as LF", "a\tb\r\nc\n", "a\tb\nc\n"],
    ["plain text with non-ASCII", "héllo — 世界", "héllo — 世界"],
  ])("drops %s", (_, text, expected) => {
    expect(stripControls(text)).toBe(expected);
  });

  test.each<[string, string]>([
    ["OSC", "\x9d"],
    ["DCS", "\x90"],
    ["mixed 7-bit and C1", "\x1b]\x9d\x90\x1bP"],
  ])("takes linear time on a megabyte of unended %s introducers", (_, introducer) => {
    const text = introducer.repeat(Math.ceil(1_000_000 / introducer.length));
    const start = performance.now();
    const stripped = stripControls(text);
    expect(performance.now() - start).toBeLessThan(1000);
    // No control survives, nor anything else: an unended introducer is a control on its own.
    expect(stripped).toBe("");
  });
});

describe("forTerminal", () => {
  const text = "a\x1b]52;c;aGk=\x07b";

  test("strips text written to a TTY", () => {
    expect(forTerminal(text, { write: async () => {}, isTTY: true })).toBe("ab");
  });

  test("keeps text written elsewhere exactly", () => {
    expect(forTerminal(text, { write: async () => {}, isTTY: false })).toBe(text);
    expect(forTerminal(text, { write: async () => {} })).toBe(text);
  });

  // The BIDI embeddings, overrides and isolates: each can make a line read in another order.
  const BIDI = ["\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069"];

  test.each(BIDI.map((char) => [char.codePointAt(0)!.toString(16), char]))(
    "shows U+%s on a TTY as its code point",
    (hex, char) => {
      const line = `rm -rf ${char}safe${char}.txt`;
      expect(forTerminal(line, { write: async () => {}, isTTY: true })).toBe(`rm -rf \\u{${hex}}safe\\u{${hex}}.txt`);
    },
  );

  test("keeps the BIDI characters off a TTY, and the marks and joiners on one", () => {
    const line = BIDI.join("x");
    expect(forTerminal(line, { write: async () => {}, isTTY: false })).toBe(line);
    // Joiners (a family emoji's) and marks (a right-to-left mark) are neither, and stay.
    const kept = "👨\u200d👩\u200d👧 \u200fשלום";
    expect(forTerminal(kept, { write: async () => {}, isTTY: true })).toBe(kept);
  });
});
