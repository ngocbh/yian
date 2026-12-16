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
import { ModelCallStarted, NodeStarted, type RunEvent } from "../../src/events.ts";
import { ApiKeyCredentials, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { lockFile, realScheduler } from "../../src/platform.ts";
import { advance, inspectRun, interrupt, type RunFlowOptions, runFlow, send } from "../../src/run.ts";
import { pending } from "../../src/tools/context.ts";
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

/** A subscription's expiry the tests don't reach, in epoch seconds. */
const LATER = 4_102_444_800;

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
 * Record a run interrupted as the node `at` starts, or once its agent bound its connection for its first
 * call (`"call"`), with `envVar` set to `key` only in its own env.
 */
async function unfinishedLog(
  flow: string,
  { envVar = "OPENAI_API_KEY", key = "sk-fake", at = "call" }: { envVar?: string | null; key?: string; at?: string } = {},
): Promise<string> {
  const dir = join(flow, "..");
  const loaded = await loadFlow(readFileSync(flow, "utf8"), { searchPaths: [dir] });
  const log = join(dir, "unfinished.jsonl");
  const runVars: Record<string, string> = { ...vars, ...(envVar === null ? {} : { [envVar]: key }) };
  const interrupt = (event: RunEvent) => {
    const reached = at === "call" ? event instanceof ModelCallStarted : event instanceof NodeStarted && event.nodeId === at;
    if (reached) throw new Error("host interruption");
  };
  const run = runFlow(loaded, { topic: "x" }, {
    log,
    onEvent: interrupt,
    env: (name) => (Object.hasOwn(runVars, name) ? runVars[name] : undefined),
  });
  await expect(run).rejects.toThrow("host interruption");
  return log;
}

/** Let the saved subscription's token expire, as time passing does. */
function expire(): void {
  const auth = vars["YIAN_AUTH_FILE"]!;
  const saved = readFileSync(auth, "utf8");
  writeFileSync(auth, saved.replace(String(LATER), "1"));
  expect(readFileSync(auth, "utf8")).not.toBe(saved);
}

/** Save the API key connection `name` of `provider`, its key `key-of-<name>`, by default where the command reads it. */
async function saveNamed(name: string, provider = "openai", store = new ConnectionStore(null, { env })): Promise<void> {
  await store.add(name, { provider, credentials: new ApiKeyCredentials(`key-of-${name}`), model: "gpt-5.5" });
}

/** The flow, its agent asking for the connection `work`. */
const ON_WORK = FLOW.replace("provider: PROVIDER", "connection: work");

/** Run `yian run --resume <log> --quiet`, stdin a fake TTY given `keys` when set. */
function resume(log: string, keys?: (input: FakeInput) => void) {
  return command(["run", "--resume", log, "--quiet"], keys);
}

/**
 * Type `answers` one a prompt, as it starts, as a person does: the keys typed ahead with a hidden prompt's Enter are
 * dropped as it ends.
 */
function eachPrompt(...answers: string[]): (input: FakeInput) => void {
  return (input) => {
    const setRawMode = input.setRawMode!;
    input.setRawMode = (mode) => {
      setRawMode(mode);
      const answer = mode ? answers.shift() : undefined;
      if (answer !== undefined) setImmediate(() => input.write(answer));
      return input;
    };
  };
}

/** Run the CLI with `args`, stdin a fake TTY given `keys` when set, until `stop`; `said` hears each text of its stderr. */
async function command(
  args: string[],
  keys?: (input: FakeInput) => void,
  stop?: AbortSignal,
  said?: (text: string) => Promise<void>,
) {
  const chunks: string[] = [];
  const stdout: string[] = [];
  const output = new FakeOutput();
  const input = new FakeInput({ tty: keys !== undefined });
  // Typed ahead: the terminal reads them once it prompts.
  keys?.(input);
  const io: CliIo = {
    stdout: { write: async (text) => void (chunks.push(text), stdout.push(text)) },
    stderr: { write: async (text) => (chunks.push(text), said?.(text)) },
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
  const resumes = `yian run --resume ${log}`;
  expect(result.output).toEndWith(
    "run stopped: connection 'env:OPENAI_API_KEY' this run uses is gone; set OPENAI_API_KEY and its endpoint as they " +
      `were, or rebind it to another connection continue with: ${resumes} or on another connection: ${resumes} ` +
      "--rebind env:OPENAI_API_KEY=CONNECTION",
  );
  expect(readFileSync(log)).toEqual(before);
  expect(reached).toEqual([]);
  await resumesWithTheKey(flow, log);
});

test("resume off a terminal names the key an agent that hasn't started lacks", async () => {
  const log = await unfinishedLog(flowFile(), { envVar: null, at: "prep" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => command(["run", "--resume", log, "--quiet", "--json"]));

  const message = "provider 'openai' needs an API key but $OPENAI_API_KEY is not set; set it and resume again";
  expect(result.code, result.output).toBe(1);
  expect(JSON.parse(result.stdout)).toEqual({ format: "yian.cli.v1", error: { code: "run.setup", message } });
  expect(readFileSync(log)).toEqual(before);
});

test("resume with a changed key exits before writing", async () => {
  const flow = flowFile();
  const log = await unfinishedLog(flow);
  const before = readFileSync(log);
  vars["OPENAI_API_KEY"] = "sk-other";

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("run stopped: connection 'env:OPENAI_API_KEY' this run uses changed since the run bound it; ");
  expect(readFileSync(log)).toEqual(before);
  expect(reached).toEqual([]);
});

test.each(["a run", "its resume"])("a stop ends %s whose key check waits on another process's refresh", async (which) => {
  const tokens = { accessToken: "access", refreshToken: "refresh", expiresAt: LATER, accountId: "account" };
  const id = await seedLogin(env, { provider: "openai", tokens, model: "gpt-5.5" });
  const flow = flowFile();
  const log = await unfinishedLog(flow, { envVar: null });
  expire();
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
  await seedLogin(env, { provider: "openai", tokens: { ...EXPIRED, expiresAt: LATER }, model: "gpt-5.5" });
  const flow = flowFile();
  const log = await unfinishedLog(flow, { envVar: null });
  expire();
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

test("resume before the agent started asks for the key its provider lacks, and its calls send it", async () => {
  const log = await unfinishedLog(flowFile(), { envVar: null, at: "prep" });

  const result = await withFetch(fakeModel, () => resume(log, (keys) => keys.write("sk-fake\r")));

  expect([result.code, result.prompts], result.output).toEqual([0, 1]);
  expect(authorizations).toEqual(["Bearer sk-fake"]);
});

test("resume before the agent started takes whichever key is set now", async () => {
  const log = await unfinishedLog(flowFile(), { at: "prep" });
  vars["OPENAI_API_KEY"] = "sk-other";

  const result = await withFetch(fakeModel, () => resume(log));

  expect(result.code, result.output).toBe(0);
  expect(authorizations).toEqual(["Bearer sk-other"]);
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

  const result = await withFetch(noModel, () => resume(log, eachPrompt("\r", "  \r", "\r")));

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
  expect(result.output).toContain("connection 'env:ANTHROPIC_API_KEY' this run uses is gone; set ANTHROPIC_API_KEY ");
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
  ["with a login of that name", "other-key", "changed since the run bound it; put back the login file that held it"],
  ["with no login", null, "is gone; put back the login file that held it"],
])("resume under another auth file, %s, is refused, and the run goes on under its own", async (_, key, problem) => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const own = vars["YIAN_AUTH_FILE"]!;
  vars["YIAN_AUTH_FILE"] = join(own, "..", "other", "auth.json");
  if (key !== null) await seedLogin(env, { provider: "openai", key, model: "gpt-5.5" });
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(`connection 'openai' this run uses ${problem}`);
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
  expect(result.output).toContain("connection 'openai' this run uses changed since the run bound it; put back the login file that held it");
  expect(readFileSync(log)).toEqual(before);
});

test.each([
  ["a damaged", '{"version": 2, "conne', "is malformed; restore it, or remove it with"],
  [
    "a version 1",
    '{"version": 1, "default_provider": null, "providers": {}}',
    "holds version 1 logins, which this yian can't read; remove it with",
  ],
])("resume on %s store says how to sign in again, and to rebind then, or goes on once it is restored", async (_, text, problem) => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const auth = vars["YIAN_AUTH_FILE"]!;
  const saved = readFileSync(auth);
  writeFileSync(auth, text);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(`run stopped: Credential storage at ${auth} ${problem}`);
  const resumes = `yian run --resume ${log}`;
  expect(result.output).toEndWith(
    `continue with: ${resumes} or, after signing in again: ${resumes} --rebind NAME=CONNECTION`,
  );
  expect(readFileSync(log)).toEqual(before);

  // As told: the login saved in a new file is another connection, under the same name.
  const copy = join(tmp, "copy");
  mkdirSync(copy);
  for (const name of ["flow.yaml", "unfinished.jsonl"]) writeFileSync(join(copy, name), readFileSync(join(tmp, name)), { mode: 0o600 });
  expect((await command(["connection", "remove", "--all", "--auth-file", auth])).code).toBe(0);
  await seedLogin(env, { provider: "openai", key: "new-key", model: "gpt-5.5" });
  const args = ["run", "--resume", join(copy, "unfinished.jsonl"), "--quiet", "--rebind", "openai=openai"];
  const signedIn = await withFetch(fakeModel, () => command(args));
  expect([signedIn.code, authorizations], signedIn.output).toEqual([0, ["Bearer new-key"]]);

  writeFileSync(auth, saved);
  const restored = await withFetch(fakeModel, () => resume(log));
  expect(restored.code, restored.output).toBe(0);
  expect(restored.stdout).toContain("written offline");
});

test("resume on a store a newer yian wrote says to update yian, and keeps the store and the log", async () => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const auth = vars["YIAN_AUTH_FILE"]!;
  const saved = readFileSync(auth, "utf8");
  const text = saved.replace('"version": 2', '"version": 3');
  expect(text).not.toBe(saved);
  writeFileSync(auth, text);
  const before = readFileSync(log);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain(`run stopped: Credential storage at ${auth} was written by a newer yian; update yian to use it`);
  expect(result.output).toEndWith(`continue with: yian run --resume ${log}`);
  expect(result.output).not.toContain("signing in again");
  expect([readFileSync(auth, "utf8"), readFileSync(log)]).toEqual([text, before]);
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

test("resume on a store folder others can read says how to fix it and go on", async () => {
  const flow = flowFile();
  await seedLogin(env, { provider: "openai", key: "saved-key", model: "gpt-5.5" });
  const log = await unfinishedLog(flow, { envVar: null });
  const folder = join(tmp, "auth");
  chmodSync(folder, 0o755);

  const result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toEndWith(`fix it with: chmod 700 ${folder} continue with: yian run --resume ${log}`);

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
  expect(result.output).toContain("connection 'openai' this run uses changed since the run bound it; put back the login file that held it");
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
  expect(result.output).toContain("connection 'xai' this run uses changed since the run bound it; put back the login file that held it");
  expect(readFileSync(log)).toEqual(before);

  await new ConnectionStore(null, { env }).remove("xai");
  const thirdDir = join(tmp, "third");
  mkdirSync(thirdDir);
  flow = flowFile(thirdDir, "xai");
  log = await unfinishedLog(flow, { envVar: "XAI_API_KEY", key: "sk-xai" });
  before = readFileSync(log);

  result = await withFetch(noModel, () => resume(log));

  expect(result.code, result.output).toBe(1);
  expect(result.output).toContain("connection 'env:XAI_API_KEY' this run uses is gone; set XAI_API_KEY ");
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

  test("azure's token, named by the flow, needs no key", async () => {
    Object.assign(vars, AZURE);
    const flow = flowFile(tmp, "", FLOW.replace("provider: PROVIDER", 'connection: "env:AZURE_OPENAI_AD_TOKEN"'));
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
    const flow = flowFile(tmp, provider);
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
    const log = await unfinishedLog(flowFile(tmp, "azure"), { envVar: null });
    const before = readFileSync(log);
    vars["AZURE_OPENAI_ENDPOINT"] = "https://other.openai.azure.com";

    const moved = await withFetch(noModel, () => resume(log));

    expect([moved.code, reached], moved.output).toEqual([1, []]);
    expect(moved.output).toContain("connection 'env:AZURE_OPENAI_API_KEY' this run uses changed since the run bound it");
    expect(readFileSync(log)).toEqual(before);

    Object.assign(vars, AZURE);
    const result = await withFetch(fakeModel, () => resume(log));
    expect(result.code, result.output).toBe(0);
  });
});

const CALL_TIME_FLOW = FLOW.replace(
  '    prompt: "Write about ${text}"\n',
  "    prompt: \"Write about ${text}\"\n    llm_config: {model: '${prep.output}'}\n",
).replace("llm_config: {provider: PROVIDER, model: offline-model}", "llm_config: {provider: openai}");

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
  const fresh = (path: string) => withFetch(model, () => command(["run", flow, "--log", path, "--quiet"]));
  await fresh(log);
  // The same run, cut off before its first node.
  const cut = join(tmp, "cut.jsonl");
  const lines = readFileSync(log, "utf8").split("\n");
  const started = lines.findIndex((line) => line !== "" && JSON.parse(line).kind === "node_started");
  expect(started).toBeGreaterThan(0);
  writeFileSync(cut, `${lines.slice(0, started).join("\n")}\n`, { mode: 0o600 });

  keys.length = 0;
  await nameTheStoreOnce();
  const again = await fresh(join(tmp, "again.jsonl"));
  expect([again.code, again.stdout], again.output).toEqual([0, "written offline\n"]);
  expect(keys).toEqual(["Bearer saved-key", "Bearer saved-key"]);

  keys.length = 0;
  Object.defineProperty(vars, "YIAN_AUTH_FILE", { value: own, configurable: true });
  await nameTheStoreOnce();
  const resumed = await withFetch(model, () => resume(cut));
  expect([resumed.code, resumed.stdout], resumed.output).toEqual([0, "written offline\n"]);
  expect(keys).toEqual(["Bearer saved-key", "Bearer saved-key"]);
});

/** The flow, with a second agent after the first on the connection `connection`. */
const twoAgents = (connection: string, after: string) =>
  ON_WORK.replace(
    "output: ${write.output}",
    `  again:\n    kind: agent\n    depends_on: [${after}]\n    prompt: hi\n    output: !str\n` +
      `    llm_config: {connection: ${connection}, model: offline-model}\noutput: \${again.output}`,
  );

/** The document `code` and `message` make. */
const errorDocument = (code: string, message: unknown) => ({ format: "yian.cli.v1", error: { code, message } });

describe("a run that a lost connection stops", () => {
  test.each([["", []], [", under --json", ["--json"]]])("says how it goes on, and goes on as told%s", async (_, json) => {
    await saveNamed("work");
    await saveNamed("work-2");
    const log = join(tmp, "run.jsonl");
    // Gone once the first agent has its answer, so the second one can't start.
    const losing: FakeFetch = async (input, init) => {
      await new ConnectionStore(null, { env }).remove("work");
      return fakeModel(input, init);
    };
    const args = ["run", flowFile(tmp, "", twoAgents("work", "write")), "-i", "topic=x", "--log", log, "--quiet", ...json];
    const stopped = await withFetch(losing, () => command(args));

    const message = expect.stringContaining("connection 'work' this run uses is gone; ");
    expect([stopped.code, authorizations], stopped.output).toEqual([1, ["Bearer key-of-work"]]);
    if (json.length === 0) expect(stopped.stdout).toBe("");
    else expect(JSON.parse(stopped.stdout)).toEqual(errorDocument("run.connection", message));
    const said = /run stopped: connection 'work' this run uses is gone; .* continue with: (.*) or on another connection: (.*CONNECTION)/.exec(
      stopped.output,
    )!;
    expect(said[1]).toBe(`yian run --resume ${log}`);

    const state = await command(["status", log, "--json"]);
    expect(JSON.parse(state.stdout)).toMatchObject({
      status: "stopped",
      stop: { reason: "connection", connection: "work", code: "provider.connection_missing" },
    });

    const again = said[2]!.replace("CONNECTION", "work-2").split(" ").slice(1);
    const result = await withFetch(fakeModel, () => command([...again, "--quiet"]));
    expect([result.code, result.stdout, authorizations], result.output).toEqual([0, "written offline\n", ["Bearer key-of-work-2"]]);
  });

  test("is told each rebind it needs, when several names are lost", async () => {
    for (const name of ["work", "home", "work-2", "home-2"]) await saveNamed(name);
    const log = await unfinishedLog(flowFile(tmp, "", twoAgents("home", "prep")), { envVar: null, at: "write" });
    for (const name of ["work", "home"]) await new ConnectionStore(null, { env }).remove(name);
    const before = readFileSync(log);

    const first = await withFetch(noModel, () => command(["run", "--resume", log, "--quiet", "--rebind", "work=work-2"]));

    expect(first.code, first.output).toBe(1);
    const resumes = `yian run --resume ${log} --rebind work=work-2`;
    expect(first.output).toEndWith(`continue with: ${resumes} or on another connection: ${resumes} --rebind home=CONNECTION`);
    expect(readFileSync(log)).toEqual(before);

    const both = ["run", "--resume", log, "--quiet", "--rebind", "work=work-2", "--rebind", "home=home-2"];
    const result = await withFetch(fakeModel, () => command(both));
    expect([result.code, authorizations.sort()], result.output).toEqual([0, ["Bearer key-of-home-2", "Bearer key-of-work-2"]]);
  });

  test("is told to put another in its place, not the one it was rebound to, when that is lost as well", async () => {
    for (const name of ["work", "work-2"]) await saveNamed(name);
    const log = await unfinishedLog(flowFile(tmp, "", twoAgents("work", "write")), { envVar: null, at: "write" });
    const losing: FakeFetch = async (input, init) => {
      await new ConnectionStore(null, { env }).remove("work-2");
      return fakeModel(input, init);
    };

    const stopped = await withFetch(losing, () => command(["run", "--resume", log, "--quiet", "--rebind", "work=work-2"]));

    expect([stopped.code, authorizations], stopped.output).toEqual([1, ["Bearer key-of-work-2"]]);
    const resumes = `yian run --resume ${log}`;
    expect(stopped.output).toEndWith(`continue with: ${resumes} or on another connection: ${resumes} --rebind work=CONNECTION`);
  });

  test.each([
    ["a connection gone", "'work'", () => new ConnectionStore(null, { env }).remove("work")],
    ["logins that can't be read", "is malformed", async () => writeFileSync(vars["YIAN_AUTH_FILE"]!, "not json")],
  ] as const)("has nothing to go on with when its log isn't there yet: %s", async (_, says, lose) => {
    await saveNamed("work");
    const log = join(tmp, "run.jsonl");
    // After the check of its connections, as the run starts.
    const losing = async (text: string) => {
      if (text.includes("Run log:")) await lose();
    };
    const args = ["run", flowFile(tmp, "", ON_WORK), "-i", "topic=x", "--log", log, "--quiet", "--json"];

    const result = await withFetch(noModel, () => command(args, undefined, undefined, losing));

    expect([result.code, existsSync(log)], result.output).toEqual([1, false]);
    expect(JSON.parse(result.stdout)).toEqual(errorDocument("run.setup", expect.stringContaining(says)));
    expect(result.output).not.toContain("continue with");
  });

  test.each([
    ["its login gone, a static agent", "connection: work", () => new ConnectionStore(null, { env }).remove("work")],
    ["the saved logins unreadable, a static agent", "connection: work", async () => writeFileSync(vars["YIAN_AUTH_FILE"]!, "not json")],
    ["its login gone, a call time agent", 'connection: "${pick.output}"', () => new ConnectionStore(null, { env }).remove("work")],
    ["the saved logins unreadable, a call time agent", 'connection: "${pick.output}"', async () => writeFileSync(vars["YIAN_AUTH_FILE"]!, "not json")],
    ["its key unset, a static agent on the environment's connection", 'connection: "env:OPENAI_API_KEY", model: gpt-x', async () => delete vars["OPENAI_API_KEY"]],
  ] as const)("goes on, its agent interrupted after its model call ending with no connection: %s", async (_, asks, lose) => {
    await saveNamed("work");
    vars["OPENAI_API_KEY"] = "sk-fake";
    const text = `id: steered
name: steered
input:
  notes: !Inbox(str)
nodes:
  pick: {kind: code, output: !str , code: "return 'work'"}
  write:
    kind: agent
    depends_on: [pick]
    prompt: Write
    steer_inbox: \${input.notes}
    tools: [ask_user]
    llm_config: {${asks}}
    output: !Optional(str)
output: \${write.output}
`;
    const log = join(tmp, "run.jsonl");
    const item = { type: "function_call", id: "fc_1", call_id: "c1", name: "ask_user", arguments: '{"question": "Which?"}' };
    const asking = async () =>
      new Response(
        sse([
          ["response.output_item.added", { output_index: 0, item: { ...item, arguments: "" } }],
          ["response.function_call_arguments.delta", { output_index: 0, item_id: "fc_1", delta: item.arguments }],
          ["response.output_item.done", { output_index: 0, item }],
          ["response.completed", { response: { id: "resp_1", status: "completed", output: [item] } }],
        ]),
        { headers: { "content-type": "text/event-stream" } },
      );
    // Run by a program, which waits for the answer; then the person interrupts the agent, and its login goes.
    const flow = await loadFlow(text, { searchPaths: [tmp] });
    expect((await withFetch(asking, () => runFlow(flow, {}, { log, env, tools: { ask: () => pending() } }))).status).toBe("waiting");
    await interrupt(log, "notes");
    await lose();

    const result = await withFetch(noModel, () => command(["run", "--resume", log, "--quiet", "--json"]));

    expect([result.code, reached, JSON.parse(result.stdout)], result.output).toMatchObject([0, [], { status: "succeeded", output: null }]);
    expect(inspectRun(log).status).toBe("succeeded");
  });

  test("goes on without it while the agent on it only waits for an answer", async () => {
    vars["OPENAI_API_KEY"] = "sk-fake";
    const text = ON_WORK.replace("connection: work", '"connection": "env:OPENAI_API_KEY"').replace(
      "    prompt: ",
      "    tools: [ask_user]\n    prompt: ",
    );
    const log = join(tmp, "run.jsonl");
    const item = { type: "function_call", id: "fc_1", call_id: "c1", name: "ask_user", arguments: '{"question": "Which?"}' };
    const asks = sse([
      ["response.output_item.added", { output_index: 0, item: { ...item, arguments: "" } }],
      ["response.function_call_arguments.delta", { output_index: 0, item_id: "fc_1", delta: item.arguments }],
      ["response.output_item.done", { output_index: 0, item }],
      ["response.completed", { response: { id: "resp_1", status: "completed", output: [item] } }],
    ]);
    const asking = async () => new Response(asks, { headers: { "content-type": "text/event-stream" } });
    // Run by a program, which answers later; the command would ask at its terminal.
    const flow = await loadFlow(text, { searchPaths: [tmp] });
    expect((await withFetch(asking, () => runFlow(flow, { topic: "x" }, { log, env, tools: { ask: () => pending() } }))).status).toBe(
      "waiting",
    );

    // Another worker count is recorded, so the resume moves.
    for (const key of ["", "sk-other"]) {
      vars["OPENAI_API_KEY"] = key;
      const before = readFileSync(log, "utf8");
      const result = await withFetch(noModel, () => command(["run", "--resume", log, "--quiet", "-w", key === "" ? "3" : "4"]));
      expect([result.code, reached], result.output).toEqual([0, []]);
      expect(result.output).toContain("run waiting: write (ask_user)");
      expect(readFileSync(log, "utf8").slice(before.length)).toContain('"kind":"run_resumed"');
    }
  });
});

/** An agent, which may wait an hour in its tool, beside a search of a VectorDB memory once a line comes. */
const SEARCHES = `id: searches
name: searches
input:
  lines: !Inbox(str)
  cases: !VectorDBMemory
defs:
  slow:
    description: Waits.
    nodes:
      nap: {kind: call, call: sleep, input: {for: 1h}}
      woke: {kind: code, depends_on: [nap], output: !str , code: return "slept"}
    output: \${woke.output}
nodes:
  write: {kind: agent, prompt: hi, tools: [slow], output: !str , llm_config: LLM_CONFIG}
  heard: {kind: call, call: take, input: {from: "\${input.lines}"}}
  found: {kind: call, depends_on: [heard], call: {cases: search}, input: {query: bravo, k: 1}}
output: \${write.output}
`;

describe("a resume without the login of an agent", () => {
  const ON_KEY = '{connection: "env:OPENAI_API_KEY", model: offline-model}';
  const ON_LOGIN = "{connection: work}";
  /** The last a run, or a `chat`, prints as the search of `cases` finds no login: why, and how the run in `log` goes on. */
  const atSearch = (log: string, chat: boolean) =>
    `${chat ? "chat failed" : "run stopped"}: ` +
    "memory `cases`: API key for provider 'openai' is not set. Please set the OPENAI_API_KEY environment " +
    "variable (e.g. add OPENAI_API_KEY=your_key to your .env file), or run `yian connection add NAME --provider " +
    "openai --method api_key`. An embedding uses openai's default connection; make another one the default with " +
    `\`yian connection default NAME --provider-only\` ${chat ? `chat stopped; the run is in ${log} ` : ""}continue with: ` +
    `yian run --resume ${log}`;

  /** A model whose agent finishes, or waits in its tool, and which embeds each text; `searches` counts those. */
  function searching(waits: boolean) {
    const slow = { type: "function_call", id: "fc_1", call_id: "c1", name: "slow", arguments: "{}" };
    const calls = sse([
      ["response.output_item.added", { output_index: 0, item: { ...slow, arguments: "" } }],
      ["response.output_item.done", { output_index: 0, item: slow }],
      ["response.completed", { response: { id: "resp_1", status: "completed", output: [slow] } }],
    ]);
    const made = { searches: 0, model: null as unknown as FakeFetch };
    made.model = async (input, init) => {
      if (String(input instanceof Request ? input.url : input).endsWith("/embeddings")) {
        made.searches++;
        return Response.json({ data: [{ index: 0, embedding: [1, 0] }] });
      }
      return waits ? new Response(calls, { headers: { "content-type": "text/event-stream" } }) : fakeModel(input, init);
    };
    return made;
  }

  test.each([
    ["waits, on a key", true, ON_KEY],
    ["has finished, on a key", false, ON_KEY],
    ["waits, on a saved login", true, ON_LOGIN],
    ["has finished, on a saved login", false, ON_LOGIN],
  ])("that %s goes on, and stops at a memory's search that needs it as well, with nothing lost", async (_, waits, llm) => {
    if (llm === ON_LOGIN) await saveNamed("work");
    else vars["OPENAI_API_KEY"] = "sk-fake";
    const embeds = searching(waits);
    const log = join(tmp, "run.jsonl");
    const flow = flowFile(tmp, "", SEARCHES.replace("LLM_CONFIG", llm));
    const first = await withFetch(embeds.model, () => command(["run", flow, "--embedding", "openai/small", "--log", log, "--quiet"]));
    expect(first.output).toContain("run waiting: ");
    await send(log, "lines", "a", { env });
    const saved = existsSync(vars["YIAN_AUTH_FILE"]!) ? readFileSync(vars["YIAN_AUTH_FILE"]!) : null;
    if (llm === ON_LOGIN) await new ConnectionStore(null, { env }).remove("work");
    else delete vars["OPENAI_API_KEY"];

    // At a terminal it goes on as a chat, which asks for the key an agent still waits with: none is typed.
    for (const keys of [undefined, (input: FakeInput) => void input.write("\x04")]) {
      const before = readFileSync(log);
      const stopped = await withFetch(noModel, () => command(["run", "--resume", log], keys));
      expect([stopped.code, reached], stopped.output).toEqual([1, []]);
      if (keys !== undefined && waits && llm === ON_KEY) {
        expect(stopped.output).toContain("chat stopped");
        expect(readFileSync(log)).toEqual(before);
        continue;
      }
      expect(stopped.output).toEndWith(atSearch(log, keys !== undefined));
      expect(inspectRun(log)).toMatchObject({ status: "stopped", stop: { reason: "connection", memory: "cases" } });
    }

    if (saved === null) vars["OPENAI_API_KEY"] = "sk-fake";
    else writeFileSync(vars["YIAN_AUTH_FILE"]!, saved);
    const result = await withFetch(embeds.model, () => resume(log));
    expect([result.code, embeds.searches], result.output).toEqual([0, 1]);
    if (waits) expect(result.output).toContain("run waiting: write");
    else expect(result.stdout).toBe("written offline\n");
  });

  test.each(["a new chat", "a resumed chat"])("%s whose memory loses its login ends at the next search, and says how it goes on", async (which) => {
    await saveNamed("work");
    const embeds = searching(false);
    const log = join(tmp, "run.jsonl");
    const start = ["run", flowFile(tmp, "", SEARCHES.replace("LLM_CONFIG", ON_LOGIN)), "--embedding", "openai/small", "--log", log];
    let stdin: FakeInput | null = null;
    const chatting = withFetch(embeds.model, async () => {
      if (which === "a resumed chat") await command([...start, "--quiet"]);
      return command(which === "a resumed chat" ? ["run", "--resume", log] : start, (input) => void (stdin = input));
    });
    // Once the agent has finished, the chat waits for a line.
    const waits = () => stdin !== null && existsSync(log) && inspectRun(log).status === "waiting";
    while (!waits()) await new Promise((resolve) => setTimeout(resolve, 10));
    const saved = readFileSync(vars["YIAN_AUTH_FILE"]!);
    await new ConnectionStore(null, { env }).remove("work");
    stdin!.write("a\r");

    const stopped = await chatting;
    expect([stopped.code, embeds.searches], stopped.output).toEqual([1, 0]);
    expect(stopped.output).toEndWith(atSearch(log, true));
    expect(inspectRun(log)).toMatchObject({ status: "stopped", stop: { reason: "connection", memory: "cases" } });

    writeFileSync(vars["YIAN_AUTH_FILE"]!, saved);
    const result = await withFetch(embeds.model, () => resume(log));
    expect([result.code, result.stdout, embeds.searches], result.output).toEqual([0, "written offline\n", 1]);
  });

  test("a memory whose provider's default can't embed stops the run, says to change the default, and offers no rebind", async () => {
    await saveNamed("work");
    const embeds = searching(false);
    const log = join(tmp, "run.jsonl");
    const flow = flowFile(tmp, "", SEARCHES.replace("LLM_CONFIG", ON_LOGIN));
    const first = await withFetch(embeds.model, () => command(["run", flow, "--embedding", "openai/small", "--log", log, "--quiet"]));
    expect(first.output).toContain("run waiting: ");
    // The agent has finished. Its login goes, and OpenAI's only one left, so its default, is a subscription.
    await new ConnectionStore(null, { env }).remove("work");
    await seedLogin(env, { provider: "openai", tokens: { ...EXPIRED, expiresAt: LATER }, model: "gpt-5.5" });
    await send(log, "lines", "a", { env });

    const stopped = await withFetch(noModel, () => command(["run", "--resume", log, "--quiet"]));
    expect([stopped.code, embeds.searches], stopped.output).toEqual([1, 0]);
    expect(stopped.output).toContain("memory `cases`: connection 'openai' is a ChatGPT subscription, which can't embed");
    expect(stopped.output).toEndWith(`default NAME --provider-only\` continue with: yian run --resume ${log}`);
    expect(stopped.output).not.toContain("--rebind");
    expect(inspectRun(log)).toMatchObject({ status: "stopped", stop: { reason: "connection", connection: "openai", memory: "cases" } });
  });

  test("that has finished, or that a branch left out, goes on and asks for none", async () => {
    await saveNamed("work");
    const on = (connection: string) => `output: !str , llm_config: {connection: "${connection}", model: offline-model}`;
    const text = `id: leaves
name: leaves
input:
  topic: !str
nodes:
  first: {kind: agent, prompt: hi, ${on("env:OPENAI_API_KEY")}}
  pick: {kind: case, runs_after: [first], cases: [{when: input.topic == "no", then: left}], else: write}
  left: {kind: agent, prompt: hi, ${on("env:XAI_API_KEY")}}
  write: {kind: agent, prompt: hi, ${on("work")}}
output: \${write.output}
`;
    vars["XAI_API_KEY"] = "sk-xai";
    const log = await withFetch(fakeModel, () => unfinishedLog(flowFile(tmp, "", text), { at: "write" }));
    delete vars["XAI_API_KEY"];
    expect(authorizations).toEqual(["Bearer sk-fake"]);

    for (const keys of [undefined, () => {}]) {
      const copy = join(tmp, `copy-${keys === undefined}.jsonl`);
      writeFileSync(copy, readFileSync(log), { mode: 0o600 });
      const result = await withFetch(fakeModel, () => resume(copy, keys));
      expect([result.code, result.prompts, result.stdout], result.output).toEqual([0, 0, "written offline\n"]);
      expect(authorizations).toEqual(["Bearer key-of-work"]);
    }
  });
});

test("resume on a sign-in that was revoked says to sign in again, before it writes", async () => {
  await seedLogin(env, { provider: "openai", tokens: { ...EXPIRED, expiresAt: LATER }, model: "gpt-5.5" });
  const log = await unfinishedLog(flowFile(), { envVar: null });
  expire();
  const before = readFileSync(log);
  const revoked = async () => Response.json({ error: "invalid_grant" }, { status: 400 });

  const result = await withFetch(revoked, () => command(["run", "--resume", log, "--quiet", "--json"]));

  expect(result.code, result.output).toBe(1);
  const again = expect.stringContaining("Run `yian connection add openai --provider openai --method subscription` to sign in again");
  expect(JSON.parse(result.stdout)).toEqual(errorDocument("run.setup", again));
  expect(readFileSync(log)).toEqual(before);
});

describe("--rebind", () => {
  const rebound = (log: string, pairs: string[], ...more: string[]) =>
    command(["run", "--resume", log, "--quiet", ...pairs.flatMap((pair) => ["--rebind", pair]), ...more]);

  test("a run whose connection is gone goes on on another one", async () => {
    await saveNamed("work");
    await saveNamed("work-2");
    const log = await unfinishedLog(flowFile(tmp, "", ON_WORK), { envVar: null });
    await new ConnectionStore(null, { env }).remove("work");

    const result = await withFetch(fakeModel, () => rebound(log, ["work=work-2"]));

    expect([result.code, result.stdout], result.output).toEqual([0, "written offline\n"]);
    expect(authorizations).toEqual(["Bearer key-of-work-2"]);
  });

  test("a key of the environment can give way to a saved login, with no prompt for it, and the other way round", async () => {
    // Before the login is saved, which its provider's agents would then ask for.
    const onKey = await unfinishedLog(flowFile());
    await saveNamed("work");
    const saved = await withFetch(fakeModel, () =>
      command(["run", "--resume", onKey, "--quiet", "--rebind", "env:OPENAI_API_KEY=work"], () => {}),
    );
    expect([saved.code, saved.prompts, authorizations], saved.output).toEqual([0, 0, ["Bearer key-of-work"]]);

    mkdirSync(join(tmp, "two"));
    const onWork = await unfinishedLog(flowFile(join(tmp, "two"), "", ON_WORK), { envVar: null });
    vars["OPENAI_API_KEY"] = "sk-fake";
    const keyed = await withFetch(fakeModel, () => rebound(onWork, ["work=env:OPENAI_API_KEY"]));
    expect([keyed.code, authorizations], keyed.output).toEqual([0, ["Bearer sk-fake"]]);
  });

  test("a connection that can't stand in is a usage error with its code, in a document too under --json", async () => {
    await saveNamed("work");
    await saveNamed("claude", "anthropic");
    const log = await unfinishedLog(flowFile(tmp, "", ON_WORK), { envVar: null });
    const before = readFileSync(log);
    for (const [pair, code, why] of [
      ["work=claude", "rebind.provider", "is in the middle of its work on a connection of provider openai, and that one's is anthropic"],
      ["work=ghost", "rebind.target", "there is no such connection"],
      ["work=", "rebind.target", "there is no such connection"],
      ["home=work", "rebind.unknown_name", "it can rebind 'work'"],
    ] as const) {
      const said = await withFetch(noModel, () => rebound(log, [pair]));
      expect([said.code, said.stdout, reached], said.output).toEqual([2, "", []]);
      expect(said.output).toContain("Usage: yian run");
      expect(said.output).toMatch(new RegExp(`Error: Invalid value for --rebind: .* \\(${code}\\)$`));
      expect(said.output).toContain(why);

      const json = await withFetch(noModel, () => rebound(log, [pair], "--json"));
      expect(json.code).toBe(2);
      expect(JSON.parse(json.stdout)).toEqual({ format: "yian.cli.v1", error: { code, message: expect.stringContaining(why) } });
    }
    expect(readFileSync(log)).toEqual(before);
  });

  test.each([
    ["a key as the connection", (key: string) => [`work=${key}`], "rebind.target"],
    ["a key as the name", (key: string) => [`${key}=work`], "rebind.name"],
    ["a key and no =", (key: string) => [key], null],
    ["a key as a name given twice", (key: string) => [`${key}=work`, `${key}=work`], null],
  ])("%s is never shown", async (_, pairs, code) => {
    await saveNamed("work");
    const log = await unfinishedLog(flowFile(tmp, "", ON_WORK), { envVar: null });
    const before = readFileSync(log);
    vars["XAI_API_KEY"] = "a-plain-looking-key";
    // Shaped like a key, one the environment has, and one a saved login has.
    for (const key of ["sk-proj-0123456789abcdef0123456789abcdef", "a-plain-looking-key", "key-of-work"]) {
      for (const json of [[], ["--json"]]) {
        const result = await withFetch(noModel, () => rebound(log, pairs(key), ...json));
        expect([result.code, reached], result.output).toEqual([2, []]);
        expect(result.output).not.toContain(key);
        expect(result.output).toContain("--rebind");
        if (code !== null) expect(result.output).toContain(code);
        expect(result.stdout === "").toBe(json.length === 0 || code === null);
      }
    }
    expect(readFileSync(log)).toEqual(before);
  });

  test("a key given as the connection isn't shown either when the saved logins can't be read", async () => {
    await saveNamed("work");
    const log = await unfinishedLog(flowFile(tmp, "", ON_WORK), { envVar: null });
    writeFileSync(vars["YIAN_AUTH_FILE"]!, "{");
    const result = await withFetch(noModel, () => rebound(log, ["work=a-plain-looking-key"], "--json"));
    expect(JSON.parse(result.stdout)).toEqual(errorDocument("run.storage", expect.stringContaining("is malformed")));
    expect([result.code, reached], result.output).toEqual([1, []]);
    expect(result.output).not.toContain("a-plain-looking-key");
    // So the command to go on with leaves it out, and says so.
    const resumes = `yian run --resume ${log}`;
    expect(result.output).toContain(
      `continue with: ${resumes} or, after signing in again: ${resumes} --rebind NAME=CONNECTION give your \`--rebind\` again`,
    );
  });

  test("a rebind that met a login folder open to others is to be given again, once that is put right", async () => {
    for (const name of ["work", "work-2"]) await saveNamed(name);
    const log = await unfinishedLog(flowFile(tmp, "", ON_WORK), { envVar: null });
    const folder = join(tmp, "auth");
    chmodSync(folder, 0o755);
    const refused = await withFetch(noModel, () => rebound(log, ["work=work-2"]));
    expect(refused.output).toEndWith(`continue with: yian run --resume ${log} give your \`--rebind\` again`);
    chmodSync(folder, 0o700);
    const result = await withFetch(fakeModel, () => rebound(log, ["work=work-2"]));
    expect([result.code, authorizations], result.output).toEqual([0, ["Bearer key-of-work-2"]]);
  });

  test("it goes with --resume only", async () => {
    const log = join(tmp, "fresh.jsonl");
    for (const keys of [undefined, () => {}]) {
      const result = await command(["run", flowFile(), "--log", log, "--rebind", "work=home"], keys);
      expect([result.code, result.stdout, existsSync(log)]).toEqual([2, "", false]);
      expect(result.output).toContain("Error: Invalid value: --rebind goes with --resume; for a fresh run, give --connection");
    }
  });

  test("a run that has ended prints its result, whatever it is given", async () => {
    const log = join(tmp, "done.jsonl");
    vars["OPENAI_API_KEY"] = "sk-fake";
    const fresh = await withFetch(fakeModel, () => command(["run", flowFile(), "-i", "topic=x", "--log", log, "--quiet"]));
    expect(fresh.code, fresh.output).toBe(0);
    const result = await withFetch(noModel, () => rebound(log, ["work=home"]));
    expect([result.code, result.stdout, reached], result.output).toEqual([0, "written offline\n", []]);
  });
});

/** A flow whose agent, on the connection `work`, waits for a line first. */
const HEARS = `id: hears
name: hears
input:
  lines: !Inbox(str)
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.lines}"}}
  write: {kind: agent, runs_after: [heard], prompt: go, output: !str , llm_config: {connection: work}}
output: \${write.output}
`;

/** What `run_started` and `run_resumed` hold only for a program's run. */
const MARKS = /"(gated|own_connections|limited_connections)"/;

describe("a run that belongs to a program", () => {
  /** The program's own saved connections. */
  const own = () => new ConnectionStore(join(tmp, "own", "auth.json"));

  /** Record a run of `HEARS` that waits for its line, started with `given`. The person has a `work` of their own. */
  async function programRun(given: Partial<RunFlowOptions>): Promise<string> {
    await saveNamed("work");
    await saveNamed("work", "openai", own());
    const log = join(tmp, "program.jsonl");
    const result = await runFlow(await loadFlow(HEARS), {}, { log, env, ...given });
    expect(result.status).toBe("waiting");
    expect(readFileSync(log, "utf8")).toMatch(MARKS);
    return log;
  }

  const gate = () => undefined;
  test.each<[string, () => Partial<RunFlowOptions>]>([
    ["checks its tool calls", () => ({ beforeToolCall: gate })],
    ["gave it its own connections", () => ({ connections: own() })],
    ["limits the connections it may use", () => ({ allowConnections: ["work"] })],
    [
      "checks its tool calls, and gave it its own connections, and limits the connections it may use",
      () => ({ beforeToolCall: gate, connections: own(), allowConnections: ["work"] }),
    ],
  ])("that %s isn't resumed, whatever is asked, and keeps its log", async (what, given) => {
    const log = await programRun(given());
    const before = readFileSync(log);
    const refusal = `this run belongs to a program, which ${what}; resume it from that program`;
    const calls: [string[], ((input: FakeInput) => void)?][] = [
      [["--quiet"]],
      [["--quiet", "--rebind", "work=work"]],
      // Where another run would open a chat.
      [[], (input) => void input.write("hi\r")],
    ];
    for (const [args, keys] of calls) {
      const result = await withFetch(noModel, () => command(["run", "--resume", log, ...args], keys));
      expect([result.code, result.prompts, reached]).toEqual([1, 0, []]);
      expect(result.output).toEndWith(`resume failed: ${refusal}`);
    }
    const json = await withFetch(noModel, () => command(["run", "--resume", log, "--json"]));
    expect([json.code, JSON.parse(json.stdout)]).toEqual([1, errorDocument("run.setup", refusal)]);
    expect(readFileSync(log)).toEqual(before);
  });

  test.each<[string, string, () => Pick<Partial<RunFlowOptions>, "connections" | "allowConnections">]>([
    ["limited it", "limits the connections it may use", () => ({ allowConnections: ["work"] })],
    ["given it its own connections", "gave it its own connections", () => ({ connections: own() })],
  ])("isn't resumed either once a program's advance has %s, and gives its result once it has ended", async (_, what, given) => {
    await saveNamed("work");
    await saveNamed("work", "openai", own());
    const log = join(tmp, "program.jsonl");
    await runFlow(await loadFlow(HEARS), {}, { log, env });
    expect(readFileSync(log, "utf8")).not.toMatch(MARKS);
    await send(log, "lines", "a", { env });
    const lost = { log, env, ...given(), onEvent: (event: RunEvent) => {
      if (event instanceof ModelCallStarted) throw new Error("host interruption");
    } };
    await expect(withFetch(fakeModel, () => advance(lost))).rejects.toThrow("host interruption");
    const refused = await withFetch(noModel, () => resume(log));
    expect([refused.code, refused.output]).toEqual([1, expect.stringContaining(`which ${what};`)]);

    expect((await withFetch(fakeModel, () => advance({ log, env, ...given() }))).status).toBe("succeeded");
    const ended = await withFetch(noModel, () => resume(log));
    expect([ended.code, ended.stdout]).toEqual([0, "written offline\n"]);
  });

  test.each([true, false])("is never one that `yian run` started, also with YIAN_AUTH_FILE set: %p", async (set) => {
    if (!set) delete vars["YIAN_AUTH_FILE"];
    await saveNamed("work");
    const log = join(tmp, "own.jsonl");
    const flow = flowFile(tmp, "openai", HEARS);
    const marks = () => readFileSync(log, "utf8").match(MARKS);
    const started = await command(["run", flow, "--connection", "work", "--log", log, "--quiet"]);
    expect([started.code, marks()], started.output).toEqual([0, null]);
    await send(log, "lines", "a", { env });
    // Once as it would go on, and once from a stop, which writes `run_resumed`.
    rmSync(new ConnectionStore(null, { env }).path!);
    expect((await withFetch(noModel, () => resume(log))).code).toBe(1);
    await saveNamed("work");
    const resumed = await withFetch(fakeModel, () => command(["run", "--resume", log, "--rebind", "work=work", "--quiet"]));
    expect([resumed.code, resumed.stdout, marks()], resumed.output).toEqual([0, "written offline\n", null]);
    expect(authorizations).toEqual(["Bearer key-of-work"]);
  });
});
