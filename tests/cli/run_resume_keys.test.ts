/**
 * `yian run --resume` checks the recorded provider keys before it writes: environment keys, saved
 * logins and keys typed at a prompt. The model is a fake `fetch`.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { main } from "../../src/cli/index.ts";
import { type CliIo, HostStop } from "../../src/cli/utils.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { type RunEvent, NodeStarted } from "../../src/events.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { lockFile, realScheduler } from "../../src/platform.ts";
import { runFlow } from "../../src/run.ts";
import { seedLogin } from "../helpers/seed_login.ts";
import { EXPIRED, slowRefresh } from "../helpers/slow_refresh.ts";
import { FakeInput, FakeOutput } from "./terminal_both_runtimes.ts";

const ANSI = /\x1b\[[0-9;?]*[A-Za-z]/g;

const FLOW = `id: resume_key
name: resume_key
input:
  topic: !str
nodes:
  prep:
    kind: code
    input:
      topic: \${input.topic}
    output: !str
    code: |
      return inputs["topic"]
  write:
    kind: agent
    input:
      text: \${prep.output}
    prompt: "Write about \${text}"
    output: !str
output: \${write.output}
llm_config: {provider: PROVIDER, model: offline-model}
`;

let tmp: string;
let vars: Record<string, string>;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-resume-keys-"));
  // No provider key, default or saved login.
  vars = {
    HOME: join(tmp, "home"),
    YIAN_AUTH_FILE: join(tmp, "auth", "auth.json"),
    XDG_CONFIG_HOME: join(tmp, "xdg"),
  };
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** The command's environment, as a store reads it. */
const env = (name: string) => (Object.hasOwn(vars, name) ? vars[name] : undefined);

/** Server-Sent Events, one per `[event, data]`. */
function sse(events: [string, Record<string, unknown>][]): string {
  return events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify({ type: event, ...data })}\n\n`).join("");
}

const MESSAGE = {
  id: "msg_1",
  type: "message",
  role: "assistant",
  content: [{ type: "output_text", text: "written offline" }],
};

/** A Responses stream answering "written offline". */
const RESPONSES_REPLY = sse([
  ["response.output_item.added", { output_index: 0, item: { ...MESSAGE, content: [] } }],
  ["response.output_text.delta", { output_index: 0, content_index: 0, item_id: "msg_1", delta: "written offline" }],
  ["response.completed", { response: { id: "resp_1", status: "completed", output: [MESSAGE] } }],
]);

/** A chat-completions stream answering "written offline". */
const CHAT_REPLY =
  [
    { choices: [{ index: 0, delta: { role: "assistant", content: "written offline" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ]
    .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
    .join("") + "data: [DONE]\n\n";

/** The `Authorization` header of each model request. */
let authorizations: (string | null)[];

/** Answer the AGENT locally. */
async function fakeModel(input: string | URL | Request, init?: RequestInit): Promise<Response> {
  const request = new Request(input as string, init);
  authorizations.push(request.headers.get("authorization"));
  const body = request.url.endsWith("/responses") ? RESPONSES_REPLY : CHAT_REPLY;
  return new Response(body, { headers: { "content-type": "text/event-stream" } });
}

/** Each request the failing model got. */
let reached: string[];

/** Record that the run reached a model, and fail the call. */
async function noModel(input: string | URL | Request): Promise<Response> {
  reached.push(input instanceof Request ? input.url : String(input));
  throw new Error("the resumed run must not reach a model");
}

type FakeFetch = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

/** Run `body` with `fake` as `fetch`. */
async function withFetch<T>(fake: FakeFetch, body: () => Promise<T>): Promise<T> {
  const send = globalThis.fetch;
  authorizations = [];
  reached = [];
  globalThis.fetch = fake as unknown as typeof fetch;
  try {
    return await body();
  } finally {
    globalThis.fetch = send;
  }
}

/** Write the flow for `provider` under `dir`; return its path. */
function flowFile(dir = tmp, provider = "openai", text = FLOW): string {
  const path = join(dir, "flow.yaml");
  writeFileSync(path, text.replace("PROVIDER", provider));
  return path;
}

/**
 * Record a run interrupted at `prep`, with `envVar` set to `key` only in its own env.
 */
async function unfinishedLog(
  flow: string,
  { envVar = "OPENAI_API_KEY", key = "sk-fake" }: { envVar?: string | null; key?: string } = {},
): Promise<string> {
  const dir = join(flow, "..");
  const loaded = await loadFlow(readFileSync(flow, "utf8"), { searchPaths: [dir] });
  const log = join(dir, "unfinished.jsonl");
  const runVars: Record<string, string> = { ...vars, ...(envVar === null ? {} : { [envVar]: key }) };
  const interrupt = (event: RunEvent) => {
    if (event instanceof NodeStarted && event.nodeId === "prep") throw new Error("host interruption");
  };
  const run = runFlow(loaded, { topic: "x" }, {
    log,
    onEvent: interrupt,
    env: (name) => (Object.hasOwn(runVars, name) ? runVars[name] : undefined),
  });
  await expect(run).rejects.toThrow("host interruption");
  return log;
}

/** Run `yian run --resume <log> --quiet`, stdin a fake TTY given `keys` when set. */
function resume(log: string, keys?: (input: FakeInput) => void) {
  return command(["run", "--resume", log, "--quiet"], keys);
}

/** Run the CLI with `args`, stdin a fake TTY given `keys` when set, until `stop`. */
async function command(args: string[], keys?: (input: FakeInput) => void, stop?: AbortSignal) {
  const chunks: string[] = [];
  const stdout: string[] = [];
  const output = new FakeOutput();
  const input = new FakeInput({ tty: keys !== undefined });
  // Typed ahead: the terminal reads them once it prompts.
  keys?.(input);
  const io: CliIo = {
    stdout: { write: async (text) => void (chunks.push(text), stdout.push(text)) },
    stderr: { write: async (text) => void chunks.push(text) },
    stdin: input,
    stderrStream: output,
    env,
    stop,
  };
  const code = await main(args, io);
  // Each prompt takes the terminal once, setting raw mode on and then off.
  const prompts = input.rawCalls.filter((mode) => mode).length;
  return { code, output: plain(chunks.join("")), stdout: stdout.join(""), prompts };
}

/** Remove styling and collapse whitespace, so wrapping can't split a message. */
function plain(text: string): string {
  return text.replace(ANSI, "").split(/\s+/).filter(Boolean).join(" ");
}

/** Assert the log is still recoverable and unlocked. */
async function resumesWithTheKey(flow: string, log: string): Promise<void> {
  vars["OPENAI_API_KEY"] = "sk-fake";
  const result = await withFetch(fakeModel, () => resume(log));
  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
}

test("resume without the key exits before writing", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    "provider 'openai' needs an API key but $OPENAI_API_KEY is not set; set it and resume again",
  );
  expect(readFileSync(log)).toEqual(before);
  expect(reached).toEqual([]);
  await resumesWithTheKey(flow, log);
});

test("resume with a changed key exits before writing", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);
  vars["OPENAI_API_KEY"] = "sk-other";

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    "$OPENAI_API_KEY is not the key this run started with; set it to that key and resume again",
  );
  expect(readFileSync(log)).toEqual(before);
  expect(reached).toEqual([]);
});

test.each(["a run", "its resume"])("a stop ends %s whose key check waits on another process's refresh", async (which) => {
  const tokens = { accessToken: "access", refreshToken: "refresh", expiresAt: 1, accountId: "account" };
  const id = await seedLogin(env, { provider: "openai", tokens, model: "gpt-5.5" });
  const flow = flowFile();
  const log = await unfinishedLog(flow, { envVar: null });
  const before = readFileSync(log);
  const args = which === "a run" ? ["run", flow, "--log", join(tmp, "new.jsonl"), "--input", "topic=x"] : ["run", "--resume", log];
  // As another process holds it while its refresh request is out.
  const holder = lockFile(`${vars["YIAN_AUTH_FILE"]}.${id}.lock`, { private: true });
  const stop = new AbortController();
  try {
    const result = withFetch(noModel, () => command([...args, "--quiet"], undefined, stop.signal));
    // Long enough for the check to find the lock held and wait for its next try.
    await realScheduler.sleep(500);
    const stopped = performance.now();
    stop.abort(new HostStop("SIGINT"));
    const { code, output } = await result;
    expect(code, output).toBe(130);
    expect(output).toContain("cancelled by user");
    // The wait for the lock would last 30 s.
    expect(performance.now() - stopped).toBeLessThan(5_000);
  } finally {
    holder.release();
  }
  expect(reached).toEqual([]);
  expect(existsSync(join(tmp, "new.jsonl"))).toBe(false);
  expect(readFileSync(log)).toEqual(before);
}, 10_000);

test.each(["a run", "its resume"])("a stop ends %s once the refresh its key check sent is saved", async (which) => {
  await seedLogin(env, { provider: "openai", tokens: EXPIRED, model: "gpt-5.5" });
  const flow = flowFile();
  const log = await unfinishedLog(flow, { envVar: null });
  const before = readFileSync(log);
  const args = which === "a run" ? ["run", flow, "--log", join(tmp, "new.jsonl"), "--input", "topic=x"] : ["run", "--resume", log];
  const server = slowRefresh();
  const stop = new AbortController();
  const { code, output } = await withFetch(server.fetch, async () => {
    const result = command([...args, "--quiet"], undefined, stop.signal);
    await server.asked;
    stop.abort(new HostStop("SIGINT"));
    await realScheduler.sleep(50);
    server.answer();
    return result;
  });

  expect(code, output).toBe(130);
  expect(output).toContain("cancelled by user");
  // The old token is spent: only the new one can sign in again.
  expect(readFileSync(vars["YIAN_AUTH_FILE"]!, "utf8")).toContain('"rt-new"');
  expect(existsSync(join(tmp, "new.jsonl"))).toBe(false);
  expect(readFileSync(log)).toEqual(before);
});

test("resume prompts for a missing key on a tty", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);

  const result = await withFetch(fakeModel, () => resume(log, (keys) => keys.write("sk-fake\r")));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
  expect(result.prompts).toBe(1);
  // The typed key is the one the run's model call sends.
  expect(authorizations).toEqual(["Bearer sk-fake"]);
});

test("a run prompts for a missing key on a tty, and its calls send it", async () => {
  const args = ["run", flowFile(), "-i", "topic=x", "--log", join(tmp, "fresh.jsonl"), "--quiet"];

  const result = await withFetch(fakeModel, () => command(args, (keys) => keys.write("sk-fake\r")));

  expect([result.code, result.prompts], result.output).toEqual([0, 1]);
  expect(authorizations).toEqual(["Bearer sk-fake"]);
});

test("resume of a run that started without a connection asks for no key, which it couldn't use", async () => {
  const log = await unfinishedLog(flowFile(), { envVar: null });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.write("sk-fake\r")));

  expect([result.code, result.prompts, reached], result.output).toEqual([1, 0, []]);
  expect(result.output).toContain("No OpenAI connection was selected");
  expect(readFileSync(log)).toEqual(before);
});

test("resume rejects a typed key that does not match", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.write("sk-other\r")));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    "the key entered is not the one this run started with; set $OPENAI_API_KEY to that key and resume again",
  );
  expect(readFileSync(log)).toEqual(before);
  expect(reached).toEqual([]);
});

test("resume reprompts on empty answers then gives up", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.write("\r  \r\r")));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("no API key provided for 'openai' ($OPENAI_API_KEY); set it and resume again");
  expect(result.prompts).toBe(3);
  expect(readFileSync(log)).toEqual(before);
});

test("resume checks other providers by env var", async () => {
  const flow = flowFile(tmp, "anthropic");
  const log = await unfinishedLog(flow, { envVar: "ANTHROPIC_API_KEY", key: "sk-ant" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    "provider 'anthropic' needs an API key but $ANTHROPIC_API_KEY is not set; set it and resume again",
  );
  expect(readFileSync(log)).toEqual(before);
});

test("resume accepts Google's later key variable, as the Google client does", async () => {
  const flow = flowFile(tmp, "google");
  const log = await unfinishedLog(flow, { envVar: "GEMINI_API_KEY", key: "sk-gemini" });
  vars["GEMINI_API_KEY"] = "sk-gemini";

  const result = await withFetch(noModel, () => resume(log));

  // Past the key check, the run calls the model, which fails.
  expect(result.output).not.toContain("needs an API key");
  expect(reached.length).toBeGreaterThan(0);
});

test("resume on a saved api key login needs no environment key", async () => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });

  // Not a TTY: a prompt can't be answered.
  const result = await withFetch(fakeModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
});

test("agents sharing one connection get one prompt", async () => {
  const text = FLOW.replace(
    "output: ${write.output}",
    "  again:\n    kind: agent\n    input:\n      text: ${write.output}\n" +
      '    prompt: "Rewrite ${text}"\n    output: !str\noutput: ${again.output}',
  );
  const flow = flowFile(tmp, "openai", text);
  const log = await unfinishedLog(flow);

  const result = await withFetch(fakeModel, () => resume(log, (keys) => keys.write("sk-fake\r")));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
  expect(result.prompts).toBe(1);
});

test("resume goes on with the saved login's new key", async () => {
  const login = { provider: "openai", model: "gpt-5.5" };
  await seedLogin(env, { ...login, key: "saved-key" });
  const log = await unfinishedLog(flowFile(), { envVar: null });
  await seedLogin(env, { ...login, key: "saved-key-2" });

  const result = await withFetch(fakeModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(authorizations).toEqual(["Bearer saved-key-2"]);
});

test.each([
  ["in another folder, with a login of its own", join("other", "auth.json"), "other-key"],
  ["in another folder, with no login", join("other", "auth.json"), null],
  ["in the same folder", "other.json", "other-key"],
])("resume under another auth file, %s, says to use the run's, and the run goes on there", async (_, other, key) => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const own = vars["YIAN_AUTH_FILE"]!;
  vars["YIAN_AUTH_FILE"] = join(own, "..", other);
  if (key !== null) await seedLogin(env, { provider: "openai", key, model: "gpt-5.5" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    "This run started with another auth file. Resume it with that file, as YIAN_AUTH_FILE or `connections`; " +
      "if its login is gone, start a new run",
  );
  expect(result.output).not.toContain("yian connection");
  expect(result.output).not.toContain(own);
  expect(readFileSync(log)).toEqual(before);

  vars["YIAN_AUTH_FILE"] = own;
  const resumed = await withFetch(fakeModel, () => resume(log));
  expect([resumed.code, resumed.stdout], resumed.output).toEqual([0, "written offline\n"]);
  expect(authorizations).toEqual(["Bearer saved-key"]);
});

test("resume refuses a login saved since for another account", async () => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  await seedLogin(env, { provider: "openai", key: "saved-key-2", model: "gpt-5.5", organization: "org-2" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("The saved openai connection this run uses changed; restore it to resume this run, or start a new run");
  expect(readFileSync(log)).toEqual(before);
});

test.each([
  ["a damaged", '{"version": 2, "conne', "is malformed; restore it, or remove it with"],
  [
    "a version 1",
    '{"version": 1, "default_provider": null, "providers": {}}',
    "holds version 1 logins, which this yian can't read; remove it with",
  ],
])("resume on %s store says how to sign in again, and that it then takes a new run", async (_, text, problem) => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const auth = vars["YIAN_AUTH_FILE"]!;
  const saved = readFileSync(auth);
  writeFileSync(auth, text);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(`Credential storage at ${auth} ${problem}`);
  // A login saved in a new file gets another id, which the resume refuses.
  expect(result.output).toContain(
    "This run resumes only on the login it started with, from a restored file; after signing in again, start a new run",
  );
  expect(result.output).not.toContain("Resume again");
  expect(readFileSync(log)).toEqual(before);

  writeFileSync(auth, saved);
  const restored = await withFetch(fakeModel, () => resume(log));
  expect(restored.code, restored.output).toBe(0);
  expect(restored.stdout).toContain("written offline");
});

test("a run on a version 1 store prints how to sign in again, and uses no key of the environment", async () => {
  const auth = vars["YIAN_AUTH_FILE"]!;
  const text = '{"version": 1, "default_provider": null, "providers": {}}';
  mkdirSync(join(tmp, "auth"), { mode: 0o700 });
  writeFileSync(auth, text, { mode: 0o600 });
  vars["OPENAI_API_KEY"] = "sk-fake";
  const log = join(tmp, "refused.jsonl");

  const result = await withFetch(noModel, () => command(["run", flowFile(), "-i", "topic=x", "--log", log, "--quiet"]));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(
    `Credential storage at ${auth} holds version 1 logins, which this yian can't read; remove it with ` +
      `\`yian connection remove --all --auth-file ${auth}\` and sign in again with ` +
      `\`yian connection add NAME --auth-file ${auth}\``,
  );
  expect([reached, existsSync(log), readFileSync(auth, "utf8")]).toEqual([[], false, text]);
});

test("resume on a store folder others can read says to resume once it is fixed", async () => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const folder = join(tmp, "auth");
  chmodSync(folder, 0o755);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(`fix it with: chmod 700 ${folder}. Resume again once it is fixed`);
  expect(result.output).not.toContain("start a new run");

  chmodSync(folder, 0o700);
  const fixed = await withFetch(fakeModel, () => resume(log));
  expect(fixed.code, fixed.output).toBe(0);
});

test("resume key prompt eof leaves the log unchanged", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.end()));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("run cancelled");
  expect(readFileSync(log)).toEqual(before);
  await resumesWithTheKey(flow, log);
});

test("resume key prompt ctrl c leaves the log unchanged", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.write("\x03")));

  expect(result.code, result.output).toBe(130);
  expect(result.output).toContain("cancelled by user");
  expect(readFileSync(log)).toEqual(before);
  await resumesWithTheKey(flow, log);
});

test("resume of a login saved again with other settings fails", async () => {
  const flow = flowFile();
  const login = { provider: "openai", key: "saved-key", model: "gpt-5.5" };
  await seedLogin(env, { ...login, headers: { "X-Gateway": "gw-1" }, organization: "org-a" });
  const log = await unfinishedLog(flow, { envVar: null });
  await seedLogin(env, { ...login, headers: { "X-Other": "gw-2" }, organization: "org-b" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("The saved openai connection this run uses changed; restore it to resume this run, or start a new run");
  expect(readFileSync(log)).toEqual(before);
});

test("terminal resume of an agent run skips the key check", async () => {
  const flow = flowFile();
  const loaded = await loadFlow(readFileSync(flow, "utf8"), { searchPaths: [tmp] });
  const log = join(tmp, "finished.jsonl");
  const runVars: Record<string, string> = { ...vars, OPENAI_API_KEY: "sk-fake" };
  await withFetch(fakeModel, () =>
    runFlow(loaded, { topic: "x" }, { log, env: (name) => (Object.hasOwn(runVars, name) ? runVars[name] : undefined) }),
  );
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
  expect(readFileSync(log)).toEqual(before);
});

test("resume checks saved login of non openai provider", async () => {
  await seedLogin(env, { provider: "xai", key: "saved-xai", model: "m", makeDefault: false });
  const firstDir = join(tmp, "first");
  mkdirSync(firstDir);
  let flow = flowFile(firstDir, "xai");
  let log = await unfinishedLog(flow, { envVar: null });

  let result = await withFetch(fakeModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");

  const secondDir = join(tmp, "second");
  mkdirSync(secondDir);
  flow = flowFile(secondDir, "xai");
  log = await unfinishedLog(flow, { envVar: null });
  // A login for another endpoint gets another id, so the pinned one is gone.
  await seedLogin(env, { provider: "xai", key: "saved-xai-2", model: "m", endpoint: "https://gw.example/v1" });
  let before = readFileSync(log);

  result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("The saved xai connection this run uses changed; restore it to resume this run, or start a new run");
  expect(readFileSync(log)).toEqual(before);

  await new ConnectionStore(null, { env }).remove("xai");
  const thirdDir = join(tmp, "third");
  mkdirSync(thirdDir);
  flow = flowFile(thirdDir, "xai");
  log = await unfinishedLog(flow, { envVar: "XAI_API_KEY", key: "sk-xai" });
  before = readFileSync(log);

  result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("$XAI_API_KEY is not set");
  expect(readFileSync(log)).toEqual(before);
});

test("resume of keyless vllm run needs no key", async () => {
  const flow = flowFile(tmp, "vllm");
  const log = await unfinishedLog(flow, { envVar: null });

  const result = await withFetch(fakeModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(result.stdout).toContain("written offline");
});

describe("a run and its resume check the environment's connection as its calls use it", () => {
  const AZURE = { AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com", OPENAI_API_VERSION: "2024-10-21" };
  const azureFlow = FLOW.replace("{provider: PROVIDER,", `{provider: azure, base_url: "${AZURE.AZURE_OPENAI_ENDPOINT}",`);

  test("azure's token needs no key", async () => {
    Object.assign(vars, AZURE);
    const flow = flowFile(tmp, "azure", azureFlow);
    const log = await unfinishedLog(flow, { envVar: "AZURE_OPENAI_AD_TOKEN", key: "ad-token" });
    vars["AZURE_OPENAI_AD_TOKEN"] = "ad-token";
    for (const args of [["run", flow, "--input", "topic=x", "--log", join(tmp, "fresh.jsonl")], ["run", "--resume", log]]) {
      const result = await withFetch(fakeModel, () => command(args, () => {}));
      expect([result.code, result.prompts], result.output).toEqual([0, 0]);
      expect(authorizations).toEqual(["Bearer ad-token"]);
    }
  });

  test.each([
    ["from an input", "provider: '${input.topic}', ", [], "not a known provider"],
    ["from --provider", "", ["--provider", "nope"], 'Input should be "openai"'],
  ])("a provider yian doesn't know, %s, is refused for that alone", async (_, provider, flags, says) => {
    const flow = flowFile(tmp, "", FLOW.replace("provider: PROVIDER, ", provider));
    const args = ["run", flow, "--input", "topic=nope", "--log", join(tmp, "fresh.jsonl"), ...flags];
    const result = await withFetch(noModel, () => command(args));
    expect([result.code, result.output]).toEqual([1, expect.stringContaining(says)]);
    expect(result.output).not.toContain("connection");
  });

  test.each([
    ["a key beside plain http", "anthropic", { ANTHROPIC_API_KEY: "sk-ant" }, { ANTHROPIC_BASE_URL: "http://gw.example" }, "env:ANTHROPIC_API_KEY"],
    ["a local server's URL", "vllm", {}, { VLLM_BASE_URL: "not a url" }, "env:VLLM_BASE_URL"],
    ["azure's key alone", "azure", { ...AZURE, AZURE_OPENAI_API_KEY: "k" }, { AZURE_OPENAI_ENDPOINT: "" }, "env:AZURE_OPENAI_API_KEY"],
  ])("%s is refused before anything is written", async (_, provider, good, bad, name) => {
    const flow = flowFile(tmp, provider, provider === "azure" ? azureFlow : FLOW);
    Object.assign(vars, good);
    const log = await unfinishedLog(flow, { envVar: null });
    const before = readFileSync(log);
    Object.assign(vars, bad);
    for (const args of [["run", flow, "--input", "topic=x", "--log", join(tmp, "fresh.jsonl")], ["run", "--resume", log]]) {
      const result = await withFetch(noModel, () => command(args));
      expect([args[1], result.code, reached]).toEqual([args[1], 1, []]);
      expect(result.output).toContain(`The environment connection ${name} can't be used: `);
    }
    expect(readFileSync(log)).toEqual(before);
    expect(existsSync(join(tmp, "fresh.jsonl"))).toBe(false);
  });

  test("a resume of an agent whose resource AZURE_OPENAI_ENDPOINT no longer names writes nothing", async () => {
    Object.assign(vars, AZURE, { AZURE_OPENAI_API_KEY: "k" });
    const log = await unfinishedLog(flowFile(tmp, "azure", azureFlow), { envVar: null });
    const before = readFileSync(log);
    vars["AZURE_OPENAI_ENDPOINT"] = "https://other.openai.azure.com";

    const moved = await withFetch(noModel, () => resume(log));

    expect([moved.code, reached], moved.output).toEqual([1, []]);
    expect(moved.output).toContain("llm_config.base_url names another Azure resource than AZURE_OPENAI_ENDPOINT");
    expect(readFileSync(log)).toEqual(before);

    // The same resource in another spelling goes on.
    vars["AZURE_OPENAI_ENDPOINT"] = "https://R.openai.azure.com:443/openai/v1/";
    const result = await withFetch(fakeModel, () => resume(log));
    expect(result.code, result.output).toBe(0);
  });
});

const CALL_TIME_FLOW = FLOW.replace(
  '    prompt: "Write about ${text}"\n',
  "    prompt: \"Write about ${text}\"\n    llm_config: {model: '${prep.output}'}\n",
).replace("llm_config: {provider: PROVIDER, model: offline-model}", "llm_config: {provider: openai}");

// A run recorded when hosts still passed their keys: its configs marked, with no connection, or
// the key named by the selection its call-time agent would use.
test.each([
  ["an agent", FLOW, /"_connection":\{[^}]*\}/, '"_host_key":true'],
  ["a call time agent", CALL_TIME_FLOW, '"host":null', '"host":{"provider":"openai"}'],
])("resume of a run whose host passed the key of %s is refused before any key is asked for", async (_, text, found, marked) => {
  const log = await unfinishedLog(flowFile(tmp, "openai", text));
  const recorded = readFileSync(log, "utf8");
  const before = recorded.replace(found, marked);
  expect(before).not.toBe(recorded);
  writeFileSync(log, before);

  const result = await withFetch(noModel, () => resume(log, (keys) => keys.write("sk-fake\r")));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("this run used a provider key its host passed (llm_config.api_key)");
  expect(result.output).toContain("start a new run");
  expect(result.prompts).toBe(0);
  expect(readFileSync(log, "utf8")).toBe(before);
});

test("resume of a call time agent's run asks for its key and runs", async () => {
  const flow = flowFile(tmp, "openai", CALL_TIME_FLOW);
  const log = await unfinishedLog(flow);
  expect(readFileSync(log, "utf8")).toContain('"call_time_llm"');
  await resumesWithTheKey(flow, log);
});

/** An agent, then a search of a VectorDB memory. */
const RECALL = `id: recall
name: recall
input:
  cases: !VectorDBMemory
nodes:
  write: {kind: agent, prompt: hi, output: !str}
  found: {kind: call, depends_on: [write], call: {cases: search}, input: {query: bravo, k: 1}}
output: \${write.output}
`;

/**
 * Let the environment name the test's store when it is first asked, and another login's afterwards:
 * a command that asks twice uses two accounts.
 */
async function nameTheStoreOnce(): Promise<void> {
  const other = join(tmp, "other", "auth.json");
  await seedLogin(other, { provider: "openai", key: "other-key", model: "gpt-5.5" });
  const own = vars["YIAN_AUTH_FILE"]!;
  let asked = false;
  Object.defineProperty(vars, "YIAN_AUTH_FILE", {
    configurable: true,
    get: () => {
      if (asked) return other;
      asked = true;
      return own;
    },
  });
}

test("a run and its resume each check, run and embed on the store the environment named first", async () => {
  const flow = flowFile(tmp, "openai", RECALL);
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const own = vars["YIAN_AUTH_FILE"]!;
  await new ConnectionStore(own).setDefaultEmbedding("openai/small");
  const keys: (string | null)[] = [];
  const model: FakeFetch = async (input, init) => {
    const request = new Request(input as string, init);
    keys.push(request.headers.get("authorization"));
    if (!request.url.endsWith("/embeddings")) return fakeModel(input, init);
    return Response.json({ data: [{ index: 0, embedding: [1, 0] }] });
  };
  const log = join(tmp, "run.jsonl");
  await nameTheStoreOnce();
  const fresh = await withFetch(model, () => command(["run", flow, "--log", log, "--quiet"]));
  expect([fresh.code, fresh.stdout], fresh.output).toEqual([0, "written offline\n"]);
  expect(keys).toEqual(["Bearer saved-key", "Bearer saved-key"]);

  // The same run, cut off before its first node.
  const cut = join(tmp, "cut.jsonl");
  const lines = readFileSync(log, "utf8").split("\n");
  const started = lines.findIndex((line) => line !== "" && JSON.parse(line).kind === "node_started");
  expect(started).toBeGreaterThan(0);
  writeFileSync(cut, `${lines.slice(0, started).join("\n")}\n`, { mode: 0o600 });
  keys.length = 0;
  Object.defineProperty(vars, "YIAN_AUTH_FILE", { value: own, configurable: true });
  await nameTheStoreOnce();
  const resumed = await withFetch(model, () => resume(cut));
  expect([resumed.code, resumed.stdout], resumed.output).toEqual([0, "written offline\n"]);
  expect(keys).toEqual(["Bearer saved-key", "Bearer saved-key"]);
});
