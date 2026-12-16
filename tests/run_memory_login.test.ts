/**
 * The login a memory's own model embeds with may be lost during a run. The run then stops where it is, as it
 * does for an agent's connection, and goes on once the login is back: no write is made twice.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { loadFlow } from "../src/compose/loader.ts";
import { ModelCallFinished, NodeSucceeded, type RunEvent, ToolCallFinished } from "../src/events.ts";
import type { Embed } from "../src/llm/embeddings.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { ConnectionFault, OAuthCredentials } from "../src/llm_clients/auth/index.ts";
import { StorageError } from "../src/llm_clients/auth/store.ts";
import { defaultEmbed } from "../src/llm_clients/factory.ts";
import { VectorDBMemory } from "../src/memory/vectordb.ts";
import { advance, inspectRun, runFlow } from "../src/run.ts";
import { FunctionTool } from "../src/tools/function_tools.ts";
import { answers, ConnectionRig, keyOf } from "./helpers/connection_rig.ts";
import { callReply, recorder, recording, rejected, serving, textReply, toolReply } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-memory-login-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;

/** A memory `cases` that embeds with the saved login `home`, OpenAI's default, and the log of a run that uses it. */
class Rig extends ConnectionRig {
  /** The connections an embedding may use; `null` for all. */
  allow: string[] | null = null;
  /** How often the memory asked for an embedding, sent or not. */
  asked = 0;
  /** The requests for embeddings that were sent. */
  readonly embedded;
  readonly #send;

  private constructor() {
    super(join(dir, String(rigs++)));
    const { requests, send } = recorder(({ body }) =>
      Response.json({ data: (body["input"] as string[]).map((_, index) => ({ index, embedding: [index + 1, 1] })) }),
    );
    this.embedded = requests;
    this.#send = send;
  }

  static async open(): Promise<Rig> {
    const rig = new Rig();
    await rig.save("home", "sk-home");
    return rig;
  }

  /** The memory, as each process that uses it binds it. */
  memory(): VectorDBMemory {
    const embeds = defaultEmbed(this.env, { send: this.#send, allow: this.allow });
    const embed: Embed = (texts, config) => {
      this.asked++;
      return embeds(texts, config);
    };
    const path = join(this.log, "..", "cases.db");
    return new VectorDBMemory({ path, id: "t/cases", embedding: { provider: "openai", model: "small" }, embed });
  }

  /** Return what removes the login `home` at once, which returns what puts it back. */
  async losing(): Promise<() => () => void> {
    const saved = readFileSync(this.auth);
    await this.store.remove("home");
    const without = readFileSync(this.auth);
    const write = (logins: Uint8Array) => () => writeFileSync(this.auth, logins, { mode: 0o600 });
    write(saved)();
    return () => {
      write(without)();
      return write(saved);
    };
  }

  /** How many changes the memory holds. */
  async changes(): Promise<number> {
    const session = await this.memory().open({ create: false, itemType: null, signal: new AbortController().signal });
    try {
      return (await session.history({ limit: 10 })).length;
    } finally {
      await session.close();
    }
  }
}

/** A flow that adds a case and then finds it, each in a TOOL node with retries. */
const TOOL = `id: t
name: t
input: {cases: !VectorDBMemory}
nodes:
  added: {kind: call, call: {cases: add}, input: {text: bravo}, retries: 2}
  found: {kind: call, depends_on: [added], call: {cases: search}, input: {query: bravo, k: 1}, retries: 2}
output: \${found.output}
`;

/** The same, by an agent, which has the tool `pay` as well. */
const AGENT = `id: a
name: a
llm_config: {provider: anthropic, model: claude-test}
input: {cases: !VectorDBMemory}
nodes:
  work: {kind: agent, prompt: go, tools: [cases, pay], output: !str }
output: \${work.output}
`;

const ADD = callReply(["cases_add", { text: "bravo" }, "c1"]);
const SEARCH = callReply(["cases_search", { query: "bravo", k: 1n }, "c2"]);

const scripted = (...replies: ReturnType<typeof textReply>[]) =>
  new ScriptedModel(replies, { provider: "anthropic", model: "claude-test" });

/** A payment, which must not be sent twice: `sent` counts them. Each is under way until the run stops. */
function payments(): { sent: number; pay: FunctionTool } {
  const made = { sent: 0, pay: null as unknown as FunctionTool };
  made.pay = new FunctionTool({
    name: "pay",
    description: "Pays.",
    parametersJsonSchema: { type: "object", properties: {} },
    isConcurrencySafe: () => true,
    execute: (_, { signal }) => {
      made.sent++;
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    },
  });
  return made;
}

const MISSING = "provider.connection_missing";
/** What `inspectRun` says of a run that stopped as `cases` found no login to embed with. */
const stopAt = (connection: string) => ({ reason: "connection", connection, code: MISSING, memory: "cases" });

const DEFAULTS = "An embedding uses openai's default connection; make another one the default with `yian connection default NAME --provider-only`";

/** Each way a memory has no login to embed with: the name it then asks for, why, and what loses it and puts it back. */
const LOST: [string, string, string, (rig: Rig) => Promise<() => unknown>][] = [
  ["its login was removed", "env:OPENAI_API_KEY", "API key for provider 'openai' is not set.", async (rig) => (await rig.losing())()],
  [
    "the host's list leaves its login out",
    "home",
    "connection 'home' isn't one the host allows here",
    async (rig) => {
      rig.allow = ["work"];
      return () => void (rig.allow = ["home"]);
    },
  ],
  [
    "its provider's default is a subscription now",
    "me",
    "connection 'me' is a ChatGPT subscription, which can't embed; one with an API key can " +
      "(`yian connection add NAME --provider openai --method api_key`). ",
    async (rig) => {
      const credentials = new OAuthCredentials({ accessToken: "a", refreshToken: "r", expiresAt: 4_102_444_800, accountId: "acct" });
      await rig.store.add("me", { provider: "openai", credentials, model: "gpt-x" }, { makeDefault: true });
      return () => rig.store.setDefault("home", { providerOnly: true });
    },
  ],
];

describe.each([
  ["an agent", AGENT],
  ["a TOOL node with retries", TOOL],
])("a memory's call by %s", (_, text) => {
  /** What starts the flow on `rig`, and what resumes it, over one model. */
  async function running(rig: Rig) {
    const flow = await loadFlow(text, { env: rig.env });
    const model = scripted(ADD, SEARCH, textReply("done"));
    const options = { log: rig.log, env: rig.env, models: serving(model), tools: { pay: payments().pay } };
    const start = (onEvent?: (event: RunEvent) => void) => runFlow(flow, { cases: rig.memory() }, { ...options, onEvent });
    const resume = () => advance({ ...options, memory: { cases: rig.memory() } });
    return { start, resume, model };
  }

  test.each(LOST)("stops the run when %s, and is made once it is back", async (_, connection, why, lose) => {
    const rig = await Rig.open();
    const mend = await lose(rig);
    const { start, resume, model } = await running(rig);

    // A resume that is still without it stops there too, with the log as good as it was.
    for (const move of [start, resume, resume]) {
      const fault = (await rejected(move())) as ConnectionFault;
      expect(fault).toBeInstanceOf(ConnectionFault);
      expect(fault).toMatchObject({ code: MISSING, connection, memory: "cases" });
      expect(fault.message).toStartWith(`memory \`cases\`: ${why}`);
      expect(fault.message).toEndWith(`. ${DEFAULTS}`);
      expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: stopAt(connection) });
    }
    // Once each: no retry is spent on it.
    expect([rig.asked, rig.embedded]).toEqual([3, []]);

    await mend();
    const result = await resume();
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(inspectRun(rig.log).stop).toBeNull();
    expect([await rig.changes(), rig.asked, model.requests.length]).toEqual([1, 5, text === AGENT ? 3 : 0]);
  });

  test("stops the run when the saved logins can't be read, and is made once they can", async () => {
    const rig = await Rig.open();
    const mend = rig.spoil();
    const { start, resume } = await running(rig);
    for (const move of [start, resume]) {
      expect(await rejected(move())).toBeInstanceOf(StorageError);
      expect(inspectRun(rig.log)).toMatchObject({ status: "crashed", stop: null });
    }
    mend();
    expect((await resume()).status).toBe("succeeded");
    expect(await rig.changes()).toBe(1);
  });

  test("isn't made again when it landed before the login was lost", async () => {
    const rig = await Rig.open();
    const lose = await rig.losing();
    const { start, resume } = await running(rig);
    let mend: (() => void) | null = null;
    const landed = (event: RunEvent) => {
      if (event instanceof ToolCallFinished || (event instanceof NodeSucceeded && event.nodeId === "added")) mend ??= lose();
    };
    expect(await rejected(start(landed))).toBeInstanceOf(ConnectionFault);
    expect(await rig.changes()).toBe(1);
    expect(await rejected(resume())).toBeInstanceOf(ConnectionFault);
    mend!();
    expect((await resume()).status).toBe("succeeded");
    expect([await rig.changes(), rig.embedded.map(({ body }) => body["input"])]).toEqual([1, [["bravo"], ["bravo"]]]);
  });
});

test("a search that stops the run beside a payment closes it as any stop does: it isn't sent again", async () => {
  const rig = await Rig.open();
  const mend = (await rig.losing())();
  const payment = payments();
  const model = scripted(callReply(["pay", {}, "c1"], ["cases_search", { query: "bravo", k: 1n }, "c2"]), textReply("done"));
  const options = { log: rig.log, env: rig.env, models: serving(model), tools: { pay: payment.pay } };
  const resume = () => advance({ ...options, memory: { cases: rig.memory() } });
  const flow = await loadFlow(AGENT, { env: rig.env });
  expect(await rejected(runFlow(flow, { cases: rig.memory() }, options))).toMatchObject({ memory: "cases" });
  expect(await rejected(resume())).toMatchObject({ memory: "cases" });
  mend();
  expect(await resume()).toMatchObject({ status: "succeeded", output: "done" });
  expect([payment.sent, rig.embedded.length]).toEqual([1, 1]);
  const read = JSON.stringify(model.requests.at(-1)!.messages, (_, value) => (typeof value === "bigint" ? String(value) : value));
  expect(read.split("its outcome is unknown")).toHaveLength(2);
});

describe("a memory bound to two inputs", () => {
  const TWO = "input: {cases: !VectorDBMemory, notes: !VectorDBMemory}\nllm_config: {provider: anthropic, model: claude-test}\nnodes:\n";
  const NOTES = callReply(["notes_add", { text: "bravo" }, "c1"]);

  test.each([
    ["the input an agent calls it through", "  work: {kind: agent, prompt: go, tools: [notes], output: !str }\n", "notes"],
    ["the input a TOOL node calls it through", "  work: {kind: call, call: {notes: add}, input: {text: bravo}}\n", "notes"],
    [
      "the run's input, not a def's own name for it",
      "  work: {kind: call, call: keep, input: {store: \"${input.cases}\"}}\n" +
        "defs:\n  keep:\n    input: {store: !VectorDBMemory}\n    nodes:\n" +
        "      added: {kind: call, call: {store: add}, input: {text: bravo}}\n",
      "cases",
    ],
  ])("names %s", async (_, nodes, input) => {
    const rig = await Rig.open();
    const mend = (await rig.losing())();
    const flow = await loadFlow(`id: two\nname: two\n${TWO}${nodes}`, { env: rig.env });
    const options = { log: rig.log, env: rig.env, models: serving(scripted(NOTES, textReply("done"))) };
    const memory = rig.memory();
    const fault = (await rejected(runFlow(flow, { cases: memory, notes: memory }, options))) as ConnectionFault;
    // The provider the flow writes is its agents', not the memory's.
    expect(fault).toMatchObject({ code: MISSING, memory: input, writtenProvider: null });
    expect(fault.message).toStartWith(`memory \`${input}\`: `);
    expect(inspectRun(rig.log).stop).toMatchObject({ reason: "connection", memory: input });
    mend();
    const again = rig.memory();
    expect((await advance({ ...options, memory: { cases: again, notes: again } })).status).toBe("succeeded");
    expect(await rig.changes()).toBe(1);
  });
});

describe("a memory beside agents on the same login", () => {
  /** An agent on the connection `home`, whose search, or one after it, embeds with the same login. */
  const flowOf = (nodes: string) =>
    loadFlow(`id: f\nname: f\ninput: {cases: !VectorDBMemory}\nllm_config: {connection: home}\nnodes:\n${nodes}output: \${work.output}\n`);

  test("stops the run though each agent has ended, and the resume asks for none of their logins", async () => {
    const rig = await Rig.open();
    const lose = await rig.losing();
    const flow = await flowOf(
      "  work: {kind: agent, prompt: hi}\n  found: {kind: call, depends_on: [work], call: {cases: search}, input: {query: bravo, k: 1}}\n",
    );
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) };
    let mend: (() => void) | null = null;
    const ended = (event: RunEvent) => {
      if (event instanceof NodeSucceeded && event.nodeId === "work") mend = lose();
    };
    expect(await rejected(runFlow(flow, { cases: rig.memory() }, { ...options, onEvent: ended }))).toMatchObject({ memory: "cases" });
    const resume = () => advance({ ...options, memory: { cases: rig.memory() } });
    expect(await rejected(resume())).toMatchObject({ memory: "cases" });
    expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: stopAt("env:OPENAI_API_KEY") });
    mend!();
    expect(await resume()).toMatchObject({ status: "succeeded", output: "done" });
    expect(options.models.requests.map(keyOf)).toEqual(["sk-home"]);
  });

  test("goes on with another default, as the fault says: a rebind is the agent's alone", async () => {
    const rig = await Rig.open();
    await rig.save("other", "sk-other");
    const lose = await rig.losing();
    const models = recording(rig.env, (sent, count) =>
      count === 1 ? toolReply("cases_add", '{"text": "bravo"}') : answers("done")(sent, count),
    );
    const options = { log: rig.log, env: rig.env, models };
    const flow = await flowOf("  work: {kind: agent, prompt: hi, tools: [cases]}\n");
    // Once the agent has its first reply.
    const onEvent = (event: RunEvent) => {
      if (event instanceof ModelCallFinished) lose();
    };
    const resume = (rebind?: Record<string, string>) => advance({ ...options, memory: { cases: rig.memory() }, rebind });
    expect(await rejected(runFlow(flow, { cases: rig.memory() }, { ...options, onEvent }))).toMatchObject({ memory: "cases" });
    // The agent needs it as well, and says so first.
    expect(await rejected(resume())).toMatchObject({ connection: "home", memory: null });
    expect(await rejected(resume({ home: "other" }))).toMatchObject({ memory: "cases" });
    await rig.store.setDefault("other", { providerOnly: true });
    expect(await resume()).toMatchObject({ status: "succeeded", output: "done" });
    expect([models.requests, rig.embedded].map((sent) => sent.map(keyOf))).toEqual([["sk-home", "sk-other"], ["sk-other"]]);
    expect(await rig.changes()).toBe(1);
  });

  test("isn't moved by a rebind of the name to a ChatGPT login, which its agents go on with", async () => {
    const rig = await Rig.open();
    const models = recording(rig.env, answers("done"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await flowOf(
      "  work: {kind: agent, prompt: hi}\n  added: {kind: call, depends_on: [work], call: {cases: add}, input: {text: bravo}}\n" +
        "  again: {kind: agent, depends_on: [added], prompt: hi}\n",
    );
    const onEvent = (event: RunEvent) => {
      if (event instanceof NodeSucceeded && event.nodeId === "work") throw new Error("host stopped");
    };
    await rejected(runFlow(flow, { cases: rig.memory() }, { ...options, onEvent }));
    await rig.store.remove("home");
    const credentials = new OAuthCredentials({ accessToken: "at-home", refreshToken: "r", expiresAt: 4_102_444_800, accountId: "acct" });
    await rig.store.add("home", { provider: "openai", credentials, model: "gpt-x" }, { makeDefault: true });
    const resume = (rebind?: Record<string, string>) => advance({ ...options, memory: { cases: rig.memory() }, rebind });
    // The agent that ended holds the name to nothing. The memory asks for its provider's default, which can't embed now.
    expect(await rejected(resume({ home: "home" }))).toMatchObject({ connection: "home", memory: "cases" });
    await rig.save("other", "sk-other");
    await rig.store.setDefault("other", { providerOnly: true });
    expect(await resume()).toMatchObject({ status: "succeeded", output: "done" });
    expect([models.requests, rig.embedded].map((sent) => sent.map(keyOf))).toEqual([["sk-home", "at-home"], ["sk-other"]]);
    expect(await rig.changes()).toBe(1);
  });
});
