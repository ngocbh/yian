/**
 * Named connections end to end, on the runtime's own model access and `fetch`: two stub providers on
 * 127.0.0.1, connections saved in a store of the test's own, and one of the environment. A run uses two at
 * once and switches between them, follows a rotated key, stops on a lost one and goes on rebound, is held
 * to a list, stops when its memory has no login to embed with, and keeps the keys out of its errors and its log.
 */

import { afterAll, beforeAll, beforeEach, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inspect } from "node:util";

import { ChildFlows, type ChildStatus } from "../../src/child_flows.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { ApiKeyCredentials, ConnectionFault } from "../../src/llm_clients/auth/index.ts";
import { defaultEmbed } from "../../src/llm_clients/factory.ts";
import { REDACTED } from "../../src/llm_clients/redact.ts";
import { VectorDBMemory } from "../../src/memory/vectordb.ts";
import { realScheduler } from "../../src/platform.ts";
import { advance, complete, inspectRun, RebindRefused, runFlow, send } from "../../src/run.ts";
import { pending } from "../../src/tools/context.ts";
import { anthropicStream, textBlock } from "../helpers/anthropic_stub.ts";
import { ConnectionRig } from "../helpers/connection_rig.ts";
import { rejected, responsesText, toolReply } from "../helpers/run_state_fixtures.ts";
import { type StubProvider, type StubReply, stubProvider } from "../helpers/stub_provider.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-connections-e2e-"));

/** The keys, each long enough to count as a secret. */
const KEY = {
  a: "sk-a-1f2e3d4c5b",
  rotated: "sk-a-rotated-6a7988",
  again: "sk-a-again-0c1d2e3f",
  a2: "sk-a2-9e8d7c6b5a",
  b: "sk-ant-b-4e5f6a7b8c",
  c: "sk-c-0a1b2c3d4e",
  env: "sk-env-7c8d9e0f1a",
};

let A: StubProvider;
let B: StubProvider;
/** What each stub answers next, before its own `from <stub>`. */
const queued: Record<"A" | "B", StubReply[]> = { A: [], B: [] };

/**
 * `text` as the stream a request to `path` takes: OpenAI's Responses or Anthropic's Messages; to `/embeddings`, a
 * vector for each text of `body`.
 */
function said(path: string, body: Record<string, unknown>, text: string): StubReply {
  if (path.endsWith("/embeddings")) {
    const data = (body["input"] as string[]).map((_, index) => ({ index, embedding: [1, index] }));
    return { status: 200, body: JSON.stringify({ data }) };
  }
  return path.endsWith("/responses") ? responsesText(text).join("") : anthropicStream("end_turn", textBlock(text));
}

beforeAll(async () => {
  A = await stubProvider(["gpt-x"], ({ path, body }) => queued.A.shift() ?? said(path, body, "from A"));
  B = await stubProvider(["claude-x", "gpt-x"], ({ path, body }) => queued.B.shift() ?? said(path, body, "from B"));
});

beforeEach(() => {
  for (const stub of [A, B]) stub.calls.length = 0;
  queued.A = [];
  queued.B = [];
});

afterAll(async () => {
  await Promise.all([A.close(), B.close()]);
  rmSync(dir, { recursive: true, force: true });
});

let rigs = 0;

/**
 * A store with `a` (OpenAI's, on stub A) and `b` (Anthropic's, on stub B), and an environment whose
 * `env:OPENAI_API_KEY` is on stub A too; the ids of `a` and `b`.
 */
async function setUp() {
  const rig = new ConnectionRig(join(dir, String(rigs++)), { OPENAI_API_KEY: KEY.env, OPENAI_BASE_URL: `${A.url}/v1` });
  const ids = {
    a: await rig.save("a", KEY.a, { endpoint: `${A.url}/v1` }),
    b: await rig.save("b", KEY.b, { provider: "anthropic", endpoint: B.url, model: "claude-x" }),
  };
  return { rig, ids };
}

/** Each request a stub got for a reply, as its path and key. */
const replies = (stub: StubProvider) =>
  stub.calls.filter(({ body }) => body !== null).map(({ path, auth }) => [path, auth]);

/** The flow of one agent that asks for `connection`. */
const asksFor = (connection: string) =>
  loadFlow(
    `id: one\nname: one\nnodes:\n  w: {kind: agent, prompt: hi, llm_config: {connection: "${connection}"}}\n` +
      "output: ${w.output}\n",
  );

/** The flow of one agent that asks for the connection a node before it names `connection`: known only as it runs. */
const asksLater = (connection: string) =>
  loadFlow(
    `id: later\nname: later\nnodes:\n  pick: {kind: code, output: !str , code: "return '${connection}'"}\n` +
      `  w: {kind: agent, prompt: hi, llm_config: {connection: "\${pick.output}"}}\noutput: \${w.output}\n`,
  );

test("a run uses two connections at once, each with its key at its endpoint, and its log says which", async () => {
  const { rig, ids } = await setUp();
  const flow = await loadFlow(`
id: two
name: two
input:
  who: !str
nodes:
  writer: {kind: agent, prompt: write, llm_config: {connection: a}}
  reviewer: {kind: agent, prompt: review, llm_config: {connection: "\${input.who}"}}
output:
  writer: \${writer.output}
  reviewer: \${reviewer.output}
`);
  const result = await runFlow(flow, { who: "b" }, { log: rig.log, env: rig.env });
  const output = { writer: "from A", reviewer: "from B" };
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", output]);
  expect(replies(A)).toEqual([["/v1/responses", `Bearer ${KEY.a}`]]);
  expect(replies(B)).toEqual([["/v1/messages", KEY.b]]);
  const used = new Map(rig.bound().map(([name, , id]) => [name, id]));
  expect(used).toEqual(new Map([["a", ids.a], ["b", ids.b]]));
  const calls = rig.steps("model_call").map(({ connection }) => connection);
  expect(calls).toHaveLength(2);
  expect(calls).toEqual(expect.arrayContaining([{ name: "a", id: ids.a }, { name: "b", id: ids.b }]));
});

test("a run switches connections between turns: a new one, the environment's, and one whose key was rotated", async () => {
  const { rig, ids } = await setUp();
  const flow = await loadFlow(`
id: chat
name: chat
typedefs:
  Turn: {text: str, connection: str}
input:
  said: !Inbox(Turn)
nodes:
  turns:
    kind: loop
    input: {said: "\${input.said}", last: !str none}
    times: 4
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.said}"}}
      turn: {kind: code, input: {events: "\${heard.output.events}"}, output: !Turn , code: "return inputs.events[0]"}
      reply:
        kind: agent
        input: {text: "\${turn.output.text}"}
        prompt: "\${text}"
        llm_config: {connection: "\${turn.output.connection}", model: gpt-x}
        output: !str
    output: {last: "\${reply.output}"}
output: \${turns.output.last}
`);
  const options = { log: rig.log, env: rig.env };
  expect((await runFlow(flow, {}, options)).status).toBe("waiting");
  const turn = async (connection: string) => {
    await send(rig.log, "said", { text: "hi", connection });
    return advance(options);
  };
  expect((await turn("a")).status).toBe("waiting");
  // Added while the run waits.
  const c = await rig.save("c", KEY.c, { endpoint: `${B.url}/v1` });
  expect((await turn("c")).status).toBe("waiting");
  expect((await turn("env:OPENAI_API_KEY")).status).toBe("waiting");
  const rotated = await rig.store.add("a", {
    provider: "openai",
    credentials: new ApiKeyCredentials(KEY.rotated),
    model: "gpt-x",
    endpoint: `${A.url}/v1`,
  });
  expect([rotated.keptId, rotated.keyChanged]).toEqual([true, true]);
  const result = await turn("a");
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "from A"]);

  expect(replies(A)).toEqual([
    ["/v1/responses", `Bearer ${KEY.a}`],
    ["/v1/responses", `Bearer ${KEY.env}`],
    ["/v1/responses", `Bearer ${KEY.rotated}`],
  ]);
  expect(replies(B)).toEqual([["/v1/responses", `Bearer ${KEY.c}`]]);
  const env = rig.steps("model_call")[2]!["connection"];
  expect(rig.steps("model_call").map(({ connection }) => connection)).toEqual([
    { name: "a", id: ids.a },
    { name: "c", id: c },
    env,
    { name: "a", id: ids.a },
  ]);
  expect(env).toMatchObject({ name: "env:OPENAI_API_KEY" });
});

/** Start a run whose agent, on `a`, asks a question, and answer it; the options that move the run on. */
async function asking(rig: ConnectionRig) {
  queued.A.push(toolReply("ask_user", JSON.stringify({ question: "Go on?" })).join(""));
  const flow = await loadFlow(
    "id: ask\nname: ask\nnodes:\n  w: {kind: agent, prompt: hi, tools: [ask_user], llm_config: {connection: a}}\n" +
      "output: ${w.output}\n",
  );
  const options = { log: rig.log, env: rig.env, tools: { ask: async () => pending() } };
  const started = await runFlow(flow, {}, options);
  expect(started.status, started.failure?.message).toBe("waiting");
  await complete(rig.log, started.waits[0]!.callId!, { output: "yes" });
  return options;
}

/** See `advance(options)` refused twice with the fault `code` for `a`, writing nothing and sending nothing. */
async function stops(rig: ConnectionRig, options: Parameters<typeof advance>[0], code: string): Promise<void> {
  const [before, sent] = [rig.text(), A.calls.length + B.calls.length];
  for (let i = 0; i < 2; i++) {
    const error = await rejected(advance(options));
    expect(error).toBeInstanceOf(ConnectionFault);
    expect(error).toMatchObject({ code, connection: "a" });
  }
  expect(rig.text()).toBe(before);
  expect(A.calls.length + B.calls.length).toBe(sent);
  expect(inspectRun(rig.log).status).toBe("waiting");
}

test("a login removed and added again stops the run until a rebind to it, which goes on at its endpoint", async () => {
  const { rig } = await setUp();
  const options = await asking(rig);
  await rig.store.remove("a");
  const again = await rig.save("a", KEY.again, { endpoint: `${B.url}/v1` });
  await stops(rig, options, "provider.connection_changed");
  const result = await advance({ ...options, rebind: { a: "a" } });
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "from B"]);
  expect(replies(B)).toEqual([["/v1/responses", `Bearer ${KEY.again}`]]);
  expect(rig.bound().at(-1)).toEqual(["a", "a", again]);
});

test("a login removed stops the run until a rebind to another of its provider and method; another provider's is refused", async () => {
  const { rig } = await setUp();
  const options = await asking(rig);
  await rig.store.remove("a");
  await stops(rig, options, "provider.connection_missing");
  const before = rig.text();
  const error = await rejected(advance({ ...options, rebind: { a: "b" } }));
  expect(error).toBeInstanceOf(RebindRefused);
  expect(error).toMatchObject({ code: "rebind.provider" });
  expect(rig.text()).toBe(before);
  const a2 = await rig.save("a2", KEY.a2, { endpoint: `${B.url}/v1` });
  const result = await advance({ ...options, rebind: { a: "a2" } });
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "from B"]);
  expect(replies(B)).toEqual([["/v1/responses", `Bearer ${KEY.a2}`]]);
  expect(rig.bound().at(-1)).toEqual(["a", "a2", a2]);
});

test("a login renamed goes on under its new name, with no rebind", async () => {
  const { rig, ids } = await setUp();
  const options = await asking(rig);
  await rig.store.rename("a", "renamed");
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "from A"]);
  expect(replies(A)).toEqual([
    ["/v1/responses", `Bearer ${KEY.a}`],
    ["/v1/responses", `Bearer ${KEY.a}`],
  ]);
  expect(rig.bound().at(-1)).toEqual(["a", "renamed", ids.a]);
});

test("a run held to a list doesn't start on a connection it leaves out, or stops as it reaches one, and sends nothing there", async () => {
  const { rig } = await setUp();
  const held = { env: rig.env, allowConnections: ["b"] };
  const refused = await rejected(runFlow(await asksFor("a"), {}, { ...held, log: rig.log }));
  expect(refused).toBeInstanceOf(RangeError);
  const unlisted = "connection 'a' isn't one the host allows here";
  expect((refused as Error).message).toBe(`Agent 'w': ${unlisted} (its \`allowConnections\`)`);
  const later = join(dir, `later-${rigs}.jsonl`);
  const error = await rejected(runFlow(await asksLater("a"), {}, { ...held, log: later }));
  expect(error).toBeInstanceOf(ConnectionFault);
  expect(error).toMatchObject({ code: "provider.connection_missing", connection: "a" });
  expect((error as Error).message).toContain(unlisted);
  const stop = { code: "provider.connection_missing", connection: "a" };
  expect(inspectRun(later)).toMatchObject({ status: "stopped", stop });
  expect(A.calls).toEqual([]);
  const result = await runFlow(await asksLater("b"), {}, { ...held, log: join(dir, `allowed-${rigs}.jsonl`) });
  expect(result.output).toBe("from B");
});

test("a child flow held to its driver's list doesn't start on a connection it leaves out, or is stopped as it reaches one", async () => {
  const { rig } = await setUp();
  const driver = new ChildFlows({
    codeRoot: dir,
    logDir: join(dir, `children-${rigs}`),
    env: rig.env,
    llmConfig: {},
    scheduler: realScheduler,
    skillsFor: () => null,
    preflight: () => {},
    memories: { bind: () => ({}), drift: (drift) => `${drift.input} changed`, scrub: (error) => error },
    connections: rig.auth,
    allowConnections: ["b"],
  });
  try {
    const owner = driver.owner({ runId: "host", group: "flows", label: "host", people: [] });
    /** Wait until the child `id` no longer runs. */
    const settled = async (id: string): Promise<ChildStatus> => {
      let status = driver.status(id);
      while (status.status === "running") status = await driver.next(id, status.seq);
      return status;
    };
    const refused = await rejected(owner.start(await asksFor("a"), {}));
    expect((refused as Error).message).toContain("connection 'a' isn't one the host allows here");
    const held = await owner.start(await asksLater("a"), {});
    const stop = { code: "provider.connection_missing", connection: "a" };
    expect(await settled(held.id)).toMatchObject({ status: "stopped", stop });
    const allowed = await owner.start(await asksLater("b"), {});
    expect(await settled(allowed.id)).toMatchObject({ status: "succeeded", output: "from B" });
    expect(A.calls).toEqual([]);
    expect(replies(B)).toEqual([["/v1/messages", KEY.b]]);
  } finally {
    await driver.dispose();
  }
});

/** A flow that adds a case to its memory, asks whether to go on, and then finds the case. */
const RECALLS = `id: recalls
name: recalls
input: {cases: !VectorDBMemory}
nodes:
  added: {kind: call, call: {cases: add}, input: {text: bravo}}
  go: {kind: call, depends_on: [added], call: ask, input: {prompt: "Go on?"}, output: !str}
  found: {kind: call, depends_on: [go], call: {cases: search}, input: {query: bravo, k: 1}}
output: \${found.output}
`;

/** The memory `cases` of `rig`, as each process that uses it binds it: it embeds with OpenAI's default connection. */
const cases = (rig: ConnectionRig, allow?: string[]) =>
  new VectorDBMemory({
    path: join(rig.log, "..", "cases.db"),
    id: "recalls/cases",
    embedding: { provider: "openai", model: "embed-x" },
    embed: defaultEmbed(rig.env, allow === undefined ? {} : { allow }),
  });

test("a memory whose login is gone stops the run by its name, and goes on with another default, at its endpoint", async () => {
  const { rig } = await setUp();
  // `a` is OpenAI's only login, and so the memory's.
  delete rig.vars["OPENAI_API_KEY"];
  const flow = await loadFlow(RECALLS);
  const options = { log: rig.log, env: rig.env, tools: { ask: async () => pending() } };
  const started = await runFlow(flow, { cases: cases(rig) }, options);
  expect(started.status, started.failure?.message).toBe("waiting");
  await rig.store.remove("a");
  await complete(rig.log, started.waits[0]!.callId!, { output: "yes" });

  const resume = (rebind?: Record<string, string>) => advance({ ...options, memory: { cases: cases(rig) }, rebind });
  const fault = await rejected(resume());
  expect(fault).toBeInstanceOf(ConnectionFault);
  expect(fault).toMatchObject({ code: "provider.connection_missing", connection: "env:OPENAI_API_KEY", memory: "cases" });
  expect((fault as Error).message).toEndWith("make another one the default with `yian connection default NAME --provider-only`");
  const stop = { reason: "connection", connection: "env:OPENAI_API_KEY", code: "provider.connection_missing", memory: "cases" };
  expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop });

  // Of two logins saved since, the memory takes the one made OpenAI's default, as the fault says.
  await rig.save("a2", KEY.a2, { endpoint: `${B.url}/v1` });
  await rig.save("a3", KEY.c, { endpoint: `${B.url}/v1` });
  await rig.store.setDefault("a3", { providerOnly: true });
  const result = await resume();
  expect([result.status, inspect(result.output)], result.failure?.message).toEqual(["succeeded", expect.stringContaining("bravo")]);
  expect(inspectRun(rig.log).stop).toBeNull();
  expect(A.calls.map(({ path, auth }) => [path, auth])).toEqual([["/v1/embeddings", `Bearer ${KEY.a}`]]);
  expect(B.calls.map(({ path, auth }) => [path, auth])).toEqual([["/v1/embeddings", `Bearer ${KEY.c}`]]);
});

test("a run held to a list stops where its memory's default connection is left out, and sends nothing there", async () => {
  const { rig } = await setUp();
  const flow = await loadFlow(RECALLS);
  const held = { log: rig.log, env: rig.env, allowConnections: ["b"], tools: { ask: async () => pending() } };
  // Its memory must embed held to the same list.
  const refused = await rejected(runFlow(flow, { cases: cases(rig) }, held));
  expect(refused).toBeInstanceOf(RangeError);
  expect((refused as Error).message).toStartWith("memory `cases` has a defaultEmbed made without `allow`");
  const fault = await rejected(runFlow(flow, { cases: cases(rig, ["b"]) }, held));
  expect(fault).toMatchObject({ code: "provider.connection_missing", connection: "a", memory: "cases" });
  expect((fault as Error).message).toContain("connection 'a' isn't one the host allows here");
  expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: { connection: "a", memory: "cases" } });
  expect([A.calls, B.calls]).toEqual([[], []]);
});

test("a key a provider echoes in its refusal is redacted", async () => {
  const { rig } = await setUp();
  const refusal = { type: "error", error: { type: "authentication_error", message: `invalid x-api-key: ${KEY.b}` } };
  queued.B.push({ status: 401, body: JSON.stringify(refusal) });
  const result = await runFlow(await asksFor("b"), {}, { log: rig.log, env: rig.env });
  expect(result.status).toBe("failed");
  expect(result.failure?.code).toBe("provider.auth");
  expect(result.failure?.message).toContain(REDACTED);
  expect(result.failure?.message).not.toContain(KEY.b);
  expect(readFileSync(rig.log, "utf8")).toContain(REDACTED);
});

test("no log of these runs holds a key, a key's digest or a store's path", () => {
  const logs = readdirSync(dir, { recursive: true, encoding: "utf8" }).filter((name) => name.endsWith(".jsonl"));
  // The twelve the tests above write.
  expect(logs).toHaveLength(12);
  for (const log of logs) {
    const text = readFileSync(join(dir, log), "utf8");
    for (const key of Object.values(KEY)) {
      expect(text).not.toContain(key);
      expect(text).not.toContain(createHash("sha256").update(key).digest("hex").slice(0, 16));
    }
    expect(text).not.toContain("auth.json");
  }
});
