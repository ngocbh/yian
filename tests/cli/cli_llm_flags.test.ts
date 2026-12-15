/**
 * `yian run --connection/--provider/--model` build the outermost cascade layer (`llmConfig`). What the
 * run was given is read from the run log's `RunStarted` record, and a fake `fetch` answers as the
 * provider; a lone `--model` keeps the default provider.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";

import { main } from "../../src/cli/index.ts";
import type { CliIo } from "../../src/cli/utils.ts";
import { ApiKeyCredentials, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { readRunLog, RunStartedRecord } from "../../src/runtime/log.ts";

const FLOW = "id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi}\noutput: ${a.output}\n";

let tmp: string;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-cli-llm-flags-"));
  // Keeps default run logs and saved logins away from the developer's real home.
  mkdirSync(join(tmp, "home"));
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** A one-word ("ok") chat-completions stream. */
const OK = [
  { choices: [{ index: 0, delta: { role: "assistant", content: "ok" }, finish_reason: null }] },
  { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
]
  .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
  .join("") + "data: [DONE]\n\n";

/** Run `yian run f.yaml <args>` against a fake model; return its code and agent `a`'s config. */
async function runWith(args: readonly string[], vars: Record<string, string>) {
  const flow = join(tmp, "f.yaml");
  writeFileSync(flow, FLOW);
  const log = join(tmp, "run.jsonl");
  const env: Record<string, string> = { HOME: join(tmp, "home"), XAI_API_KEY: "test-xai-key", ...vars };
  const io: CliIo = {
    stdout: { write: async () => {} },
    stderr: { write: async () => {} },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(env, name) ? env[name] : undefined),
  };
  const send = globalThis.fetch;
  const answer = async () => new Response(OK, { headers: { "content-type": "text/event-stream" } });
  globalThis.fetch = answer as unknown as typeof fetch;
  let code: number;
  try {
    code = await main(["run", flow, "-q", "--log", log, ...args], io);
  } finally {
    globalThis.fetch = send;
  }
  const record = readRunLog(log)[0]!.record;
  if (!(record instanceof RunStartedRecord)) throw new Error("the log doesn't start with RunStarted");
  const { provider, model } = record.effectiveLlmByStaticPath["a"]!;
  return { code, provider, model };
}

const CONFTEST = {
  YIAN_DEFAULT_CONNECTION: "env:OPENAI_API_KEY",
  YIAN_DEFAULT_MODEL: "gpt-5.5",
  OPENAI_API_KEY: "sk-test",
};

test("the CLI flags build the LLM config", async () => {
  const { code, provider, model } = await runWith(["--provider", "xai", "--model", "grok-4.3"], CONFTEST);
  expect(code).toBe(0);
  expect({ provider, model }).toEqual({ provider: "xai", model: "grok-4.3" });
});

test("with no CLI flags the defaults decide", async () => {
  const defaults = { YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };
  const { code, provider, model } = await runWith([], defaults);
  expect(code).toBe(0);
  // No CLI layer: the defaults decide.
  expect({ provider, model }).toEqual({ provider: "xai", model: "grok-4.3" });
});

test("a lone --model keeps the default provider", async () => {
  const defaults = { YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-old" };
  const { code, provider, model } = await runWith(["--model", "grok-4.3"], defaults);
  expect(code).toBe(0);
  expect({ provider, model }).toEqual({ provider: "xai", model: "grok-4.3" });
});

describe("--connection", () => {
  const ENDPOINT = "http://127.0.0.1:9/v1";

  /** The flow at `tmp/f.yaml` holding `nodes`. */
  function flowOf(nodes: string): string {
    const path = join(tmp, "f.yaml");
    writeFileSync(path, `id: f\nname: f\nnodes:\n${nodes}output: x\n`);
    return path;
  }

  /** The environment: an xai key as the default, and `vars`. */
  const environment = (vars: Record<string, string> = {}): Record<string, string> => ({
    HOME: join(tmp, "home"),
    YIAN_AUTH_FILE: join(tmp, "auth", "auth.json"),
    YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY",
    YIAN_DEFAULT_MODEL: "grok-4.3",
    XAI_API_KEY: "test-xai-key",
    ...vars,
  });

  /** Save the deepseek API key connection `name`, whose calls go to a path of its own. */
  async function save(name: string, vars: Record<string, string>): Promise<void> {
    const store = new ConnectionStore(null, { env: (each) => vars[each] });
    await store.add(name, {
      provider: "deepseek",
      credentials: new ApiKeyCredentials(`key-of-${name}`),
      endpoint: `${ENDPOINT}/${name}`,
      model: "local-model",
    });
  }

  /** Run `yian run <flow> <args>` in `vars`; return its outcome, its log and each request's key and URL. */
  async function runOn(flow: string, args: readonly string[], vars: Record<string, string>) {
    const log = join(tmp, "run.jsonl");
    const [out, err, requests]: [string[], string[], string[][]] = [[], [], []];
    const io: CliIo = {
      stdout: { write: async (text) => void out.push(text) },
      stderr: { write: async (text) => void err.push(text) },
      stdin: new PassThrough(),
      stderrStream: new PassThrough(),
      env: (name) => (Object.hasOwn(vars, name) ? vars[name] : undefined),
    };
    const send = globalThis.fetch;
    const answer = async (input: string, init?: RequestInit) => {
      const request = new Request(input, init);
      requests.push([request.headers.get("authorization") ?? "", new URL(request.url).pathname]);
      return new Response(OK, { headers: { "content-type": "text/event-stream" } });
    };
    globalThis.fetch = answer as unknown as typeof fetch;
    try {
      const code = await main(["run", flow, "-q", "-w", "0", "--log", log, ...args], io);
      const bound = !existsSync(log) ? [] : readFileSync(log, "utf8").match(/"_connection":\{[^}]*\}/g) ?? [];
      const names = bound.map((each) => JSON.parse(each.slice('"_connection":'.length)).name as string);
      return { code, out: out.join(""), err: err.join(""), requests, names, logged: existsSync(log) };
    } finally {
      globalThis.fetch = send;
    }
  }

  test("an agent that sets no connection or provider runs on it, with its model", async () => {
    const vars = environment();
    await save("work", vars);
    const run = await runOn(flowOf("  a: {kind: agent, prompt: hi}\n"), ["--connection", "work"], vars);
    expect([run.code, run.names, run.requests], run.err).toEqual([0, ["work"], [["Bearer key-of-work", "/v1/work/chat/completions"]]]);
  });

  test("an agent on another provider, or on a connection of its own, keeps it", async () => {
    const vars = environment();
    await save("work", vars);
    await save("home", vars);
    const nodes =
      "  a: {kind: agent, prompt: hi, llm_config: {provider: xai}}\n" +
      "  b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: home}}\n" +
      "  c: {kind: agent, prompt: hi, depends_on: [b], llm_config: {model: another-model}}\n";
    const run = await runOn(flowOf(nodes), ["--connection", "work"], vars);
    expect([run.code, run.names], run.err).toEqual([0, ["env:XAI_API_KEY", "home", "work"]]);
    expect(run.requests.map(([key]) => key)).toEqual(["Bearer test-xai-key", "Bearer key-of-home", "Bearer key-of-work"]);
  });

  test("it takes a key of the environment by its env: name", async () => {
    const vars = environment({ DEEPSEEK_API_KEY: "key-of-env", DEEPSEEK_BASE_URL: `${ENDPOINT}/env` });
    const args = ["--connection", "env:DEEPSEEK_API_KEY", "--model", "local-model"];
    const run = await runOn(flowOf("  a: {kind: agent, prompt: hi}\n"), args, vars);
    expect([run.code, run.names, run.requests.map(([key]) => key)], run.err).toEqual([0, ["env:DEEPSEEK_API_KEY"], ["Bearer key-of-env"]]);
  });

  test.each([
    ["one that isn't saved", ["--connection", "ghost"], "there is no connection 'ghost' to use; add it with `yian connection add ghost`"],
    ["a variable that isn't set", ["--connection", "env:DEEPSEEK_API_KEY"], "DEEPSEEK_API_KEY"],
    ["one of another provider than --provider", ["--connection", "work", "--provider", "xai"], "connection 'work' is a connection of provider deepseek, not xai"],
  ])("%s stops the run before its log", async (_, args, says) => {
    const vars = environment();
    await save("work", vars);
    const run = await runOn(flowOf("  a: {kind: agent, prompt: hi}\n"), [...args, "--json"], vars);
    expect([run.code, run.logged, run.requests], run.err).toEqual([1, false, []]);
    expect(run.err).toContain(says);
    expect(JSON.parse(run.out).error).toMatchObject({ code: "run.setup", message: expect.stringContaining(says) });
  });

  test("a connection an agent that resolves as it runs names, which isn't saved, stops the run before its log", async () => {
    const vars = environment();
    const nodes =
      "  pick: {kind: code, output: !str , code: \"return 'local-model'\"}\n" +
      "  a: {kind: agent, prompt: hi, depends_on: [pick], llm_config: {connection: ghost, model: '${pick.output}'}}\n";
    const run = await runOn(flowOf(nodes), ["--json"], vars);
    const says = "there is no connection 'ghost' to use; add it with `yian connection add ghost`";
    expect([run.code, run.logged, run.requests], run.err).toEqual([1, false, []]);
    expect(run.err).toContain(says);
    expect(JSON.parse(run.out).error).toMatchObject({ code: "run.setup", message: expect.stringContaining(says) });
  });

  test.each([
    ["a key", "sk-proj-0123456789abcdef0123456789abcdef"],
    ["the value of a key variable", "plain-looking-key"],
    ["no name", ""],
    ["a name none can have", "My Login"],
    ["a variable no connection is read from", "env:HOME"],
  ])("%s given as the name is a usage error that doesn't show it", async (_, name) => {
    const vars = environment({ XAI_API_KEY: "plain-looking-key" });
    const run = await runOn(flowOf("  a: {kind: agent, prompt: hi}\n"), ["--connection", name, "--json"], vars);
    expect([run.code, run.out, run.logged, run.requests], run.err).toEqual([2, "", false, []]);
    expect(run.err).toContain("Error: Invalid value for --connection: ");
    if (name !== "") expect(run.err).not.toContain(name);
  });
});
