/**
 * The connections a run binds: each agent binds the one it requests as it starts, a name keeps the
 * connection it bound first, and one that is gone, or another one by now, stops the run there. A flow
 * says which connection, never where its calls go, and the log holds nothing secret of it.
 */

import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { setTimeout as sleepMs } from "node:timers/promises";

import { afterAll, describe, expect, test } from "bun:test";

import type { CompiledFlow } from "../../src/compile/model.ts";
import type { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { ModelCallFinished, ModelCallStarted, NodeStarted, NodeSucceeded, type RunEvent, ToolCallStarted } from "../../src/events.ts";
import { ApiKeyCredentials, ConnectionFault, ConnectionStore, OAuthCredentials } from "../../src/llm_clients/auth/index.ts";
import { ConnectionUnavailable } from "../../src/llm_clients/index.ts";
import { chatModelFromConfig, type ModelAccess } from "../../src/llm_clients/factory.ts";
import type { AgentNode } from "../../src/nodes/agent/node.ts";
import type { CallNode } from "../../src/nodes/call/node.ts";
import { advance, agentCall, backgroundCalls, cancel, complete, inspectRun, interrupt, pendingCalls, release, replayRunLog, runFlow, type RunFlowOptions, type RunResult, send } from "../../src/run.ts";
import { MemoryRunLog, NodeStepRecord, NodeWokenRecord, readRunLog, RunResumedRecord, type RunLog, type RunRecord } from "../../src/runtime/log.ts";
import { pending } from "../../src/tools/context.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { chatLoop, slowTool } from "../helpers/background_flows.ts";
import { answers, ConnectionRig, keyOf } from "../helpers/connection_rig.ts";
import { handClock } from "../helpers/inbox_fixtures.ts";
import {
  inOrder,
  type Replier,
  recording,
  rejected,
  responsesText,
  toolReply,
  userText,
} from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-connections-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;

/** A `ConnectionRig` in a folder of its own under `dir`. */
class Rig extends ConnectionRig {
  constructor(vars: Record<string, string> = {}) {
    super(join(dir, String(rigs++)), vars);
  }
}

/** The flow whose agents, run one after another, have `configs` as their `llm_config`; its output is the last one's. */
const agents = (...configs: string[]) => agentsOf(null, ...configs);

/** Load a flow of agents run one after another, each with its config of `configs`, under the flow's `layer`. */
const agentsOf = (layer: string | null, ...configs: string[]) =>
  loadFlow(
    `id: f\nname: f\n${layer === null ? "" : `llm_config: ${layer}\n`}nodes:\n${configs
      .map((config, i) => `  a${i}: {kind: agent, prompt: hi, llm_config: ${config}${i === 0 ? "" : `, depends_on: [a${i - 1}]`}}\n`)
      .join("")}output: \${a${configs.length - 1}.output}\n`,
  );

/**
 * Advance the run of `options`, whose agent wakes or starts again, losing the saved connections right after
 * `advance` checked them: as the wake or the resume is recorded. Put them back and return what it threw.
 */
async function lostAtStart(rig: Rig, options: Parameters<typeof advance>[0]): Promise<unknown> {
  const saved = readFileSync(rig.auth);
  const lose = (_log: RunLog, record: RunRecord) =>
    void ((record instanceof NodeWokenRecord || record instanceof RunResumedRecord) && rmSync(rig.auth, { force: true }));
  const error = await withAppendHook(lose, () => rejected(advance(options)));
  writeFileSync(rig.auth, saved, { mode: 0o600 });
  return error;
}

/** Stop the host as a start's first model call goes out: the start has bound its connection. */
const stopAtCall = (event: RunEvent) => {
  if (event instanceof ModelCallStarted) throw new Error("host stopped");
};

// --- what a start binds ----------------------------------------------------- //

test("a turn's message picks the connection of its reply, and the log and events say which each call used", async () => {
  const rig = new Rig();
  const ids = { a: await rig.save("a", "sk-a", { endpoint: "https://a.example/v1" }), b: "" };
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
    times: 2
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.said}"}}
      turn: {kind: code, input: {events: "\${heard.output.events}"}, output: !Turn , code: "return inputs.events[0]"}
      reply:
        kind: agent
        input: {text: "\${turn.output.text}"}
        prompt: "\${text}"
        llm_config: {connection: "\${turn.output.connection}"}
        output: !str
    output: {last: "\${reply.output}"}
output: \${turns.output.last}
`);
  const models = recording(rig.env, answers("one", "two"));
  const events: RunEvent[] = [];
  const options = { log: rig.log, env: rig.env, models, onEvent: (event: RunEvent) => void events.push(event) };
  expect((await runFlow(flow, {}, options)).status).toBe("waiting");
  await send(rig.log, "said", { text: "hi", connection: "a" });
  expect((await advance(options)).status).toBe("waiting");
  // Added while the run waits.
  ids.b = await rig.save("b", "sk-b", { endpoint: "https://b.example/v1", model: "gpt-b" });
  await send(rig.log, "said", { text: "more", connection: "b" });
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "two"]);

  expect(models.requests.map((sent) => [new URL(sent.url).host, keyOf(sent)])).toEqual([["a.example", "sk-a"], ["b.example", "sk-b"]]);
  expect(rig.bound()).toEqual([["a", "a", ids.a], ["b", "b", ids.b]]);
  const used = [{ name: "a", id: ids.a }, { name: "b", id: ids.b }];
  expect(rig.steps("model_call").map(({ model, connection }) => [model, connection])).toEqual([["gpt-x", used[0]], ["gpt-b", used[1]]]);
  for (const type of [ModelCallStarted, ModelCallFinished]) {
    expect(events.flatMap((event) => (event instanceof type ? [event.connection] : []))).toEqual(used);
  }
});

test("every start records its whole config, tuning included, and a static agent's has no layers", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const config = "{connection: work, provider: openai, openai: {reasoning: {effort: low}}}";
  const models = recording(rig.env, answers("ok"));
  const options = { log: rig.log, env: rig.env, models };
  await rejected(runFlow(await agents(config), {}, { ...options, onEvent: stopAtCall }));
  expect((await advance(options)).status).toBe("succeeded");
  const [first, again, ...more] = rig.steps("llm_config");
  expect(more).toEqual([]);
  expect(first).toMatchObject({
    effective_llm_config: { provider: "openai", model: "gpt-x", connection: "work", openai: { reasoning: { effort: "low" } } },
    layered_llm_config: null,
  });
  expect(again).toEqual(first);
  expect(models.configs.map((each) => each["openai"])).toEqual([{ reasoning: { effort: "low" } }, { reasoning: { effort: "low" } }]);
});

describe("a name keeps the connection it bound first", () => {
  const WORK = "{connection: work}";

  /** Run two agents on `work`, calling `change` while the first one's request is out; return the rig, `work`'s id and the outcome. */
  async function changing(change: (rig: Rig) => unknown, second = WORK) {
    const rig = new Rig();
    const id = await rig.save("work", "sk-a", { endpoint: "https://a.example/v1" });
    const models = recording(rig.env, answers("one", "two"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await agents(WORK, second);
    const onEvent = (event: RunEvent) => void (event instanceof ModelCallStarted && changed === undefined && (changed = change(rig)));
    let changed: unknown;
    // The second agent starts once the first's success is on disk, so the change has landed.
    const outcome = runFlow(flow, {}, { ...options, onEvent, models: { ...models, createModel: async (...args) => (await changed, models.createModel(...args)) } });
    return { rig, id, models, outcome, options };
  }

  test("one renamed since goes on, under its new name", async () => {
    const { rig, id, models, outcome } = await changing((at) => at.store.rename("work", "team"));
    expect((await outcome).status).toBe("succeeded");
    expect(rig.bound()).toEqual([["work", "work", id], ["work", "team", id]]);
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-a"]);
    // Named as the flow asks for it.
    expect(rig.steps("model_call").map(({ connection }) => connection)).toEqual([{ name: "work", id }, { name: "work", id }]);
  });

  test.each<[string, (rig: Rig) => unknown, string, string]>([
    ["removed", (rig) => rig.store.remove("work"), "missing", "is gone"],
    ["saved again for another endpoint", (rig) => rig.save("work", "sk-b", { endpoint: "https://b.example/v1" }), "changed", "changed since the run bound it"],
    [
      "given another endpoint by hand",
      (rig) => writeFileSync(rig.auth, readFileSync(rig.auth, "utf8").replace("a.example", "b.example")),
      "changed",
      "changed since the run bound it",
    ],
  ])("one %s stops the run, which the log says", async (_, change, how, said) => {
    const { rig, id, models, outcome, options } = await changing(change);
    const error = (await rejected(outcome)) as ConnectionFault;
    expect(error).toBeInstanceOf(ConnectionFault);
    const code = `provider.connection_${how}`;
    expect(error).toMatchObject({ code, connection: "work", provider: "openai", recordedId: id });
    const message =
      `connection 'work' this run uses ${said}; put back the login file that held it (a login added again is another ` +
      'connection), or rebind it to another connection';
    expect(error.message).toBe(message);
    const stopped = { reason: "connection", message, node_ids: ["a1"], connection: { name: "work", code, provider: "openai", node_id: "a1" } };
    expect(rig.records().at(-1)).toMatchObject({ kind: "run_stopped", payload: stopped });
    expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: { reason: "connection", connection: "work", code } });
    expect(rig.records().map(({ kind }) => kind)).not.toContain("node_failed");
    // Nothing went to another endpoint or with another key, and a resume while it is so says the same and
    // changes nothing.
    const text = rig.text();
    for (let i = 0; i < 2; i++) expect(await rejected(advance(options))).toMatchObject({ code, message });
    expect(rig.text()).toBe(text);
    expect(models.requests.map((sent) => [new URL(sent.url).host, keyOf(sent)])).toEqual([["a.example", "sk-a"]]);
  });

  test("two agents that start at once bind one connection, though its name is saved again between their reads", async () => {
    const rig = new Rig();
    const id = await rig.save("work", "sk-a");
    const before = readFileSync(rig.auth);
    await rig.save("work", "sk-b", { endpoint: "https://b.example/v1" });
    const after = readFileSync(rig.auth);
    writeFileSync(rig.auth, before, { mode: 0o600 });
    const models = recording(rig.env, answers("ok"));
    // As the first agent records what it bound, before the second reads the store.
    const saveAgain = (_log: RunLog, record: RunRecord) =>
      void (record instanceof NodeStepRecord && record.step["kind"] === "llm_config" && writeFileSync(rig.auth, after, { mode: 0o600 }));
    const flow = await loadFlow(
      "id: f\nname: f\nllm_config: {connection: work}\nnodes:\n  a: {kind: agent, prompt: hi}\n  b: {kind: agent, prompt: hi}\n" +
        "output:\n  a: ${a.output}\n  b: ${b.output}\n",
    );
    const error = await withAppendHook(saveAgain, () => rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models, numWorkers: 2 })));
    expect(error).toMatchObject({ code: "provider.connection_changed", connection: "work", recordedId: id });
    expect(rig.bound()).toEqual([["work", "work", id]]);
    expect(models.requests.map(keyOf)).not.toContain("sk-b");
  });
});

describe("a run held to an allow-list", () => {
  /** A rig holding `work`, the list's only name by default, and `home`, the default; and the options of a run on it. */
  async function held(vars: Record<string, string> = {}, allow: readonly string[] = ["work"]) {
    const rig = new Rig(vars);
    const ids = { work: await rig.save("work", "sk-work"), home: await rig.save("home", "sk-home") };
    await rig.save("claude", "sk-ant", { provider: "anthropic", model: "claude-x" });
    await rig.store.setDefault("home");
    const models = { ...recording(rig.env, answers("one", "two")), allow };
    return { rig, ids, models, options: { log: rig.log, env: rig.env, models } };
  }

  /** What is said of the unlisted connection `name`. */
  const unlisted = (name: string) => `connection '${name}' isn't one the host allows here (its \`allowConnections\`)`;

  test.each<[string, string, string]>([
    ["the connection an agent names", "{connection: home}", "home"],
    ["one there isn't", "{connection: nowhere}", "nowhere"],
    ["the default", "{}", "home"],
    ["an environment key", "{connection: 'env:OPENAI_API_KEY', model: gpt-x}", "env:OPENAI_API_KEY"],
    ["the default of the provider an agent sets", "{provider: anthropic, model: claude-x}", "claude"],
    ["a local server no variable names", "{provider: ollama, model: llama}", "env:OLLAMA_BASE_URL"],
  ])("isn't started when the list leaves out %s", async (_, config, name) => {
    const { rig, models, options } = await held({ OPENAI_API_KEY: "sk-env" });
    const error = (await rejected(runFlow(await agents("{connection: work}", config), {}, options))) as Error;
    expect([error instanceof RangeError, error.message]).toEqual([true, `Agent 'a1': ${unlisted(name)}`]);
    expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
  });

  test.each<[string, string, string]>([
    ["one a value gives it", '{connection: !str "${a0.output}"}', "home"],
  ])("stops at an agent that asks for an unlisted one, %s, as if it were missing", async (_, config, name) => {
    const { rig, ids, models, options } = await held({ OPENAI_API_KEY: "sk-env" });
    models.createModel = recording(rig.env, answers("home")).createModel;
    const error = (await rejected(runFlow(await agents("{connection: work}", config), {}, options))) as ConnectionFault;
    expect(error).toMatchObject({ code: "provider.connection_missing", connection: name, currentId: null, message: unlisted(name) });
    expect(rig.bound()).toEqual([["work", "work", ids.work]]);
    expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: { reason: "connection", connection: name } });
    expect(rig.text()).not.toContain(ids.home);
    // Nothing is kept of the list: the next call gives its own.
    const before = rig.text();
    expect(await rejected(advance(options))).toMatchObject({ connection: name, message: unlisted(name) });
    expect(rig.text()).toBe(before);
    if (name !== "home") return;
    expect((await advance({ ...options, models: { ...models, allow: ["home"] } })).output).toBe("home");
    expect(rig.bound().at(-1)).toEqual(["home", "home", ids.home]);
  });

  test("goes on with the connection it bound while the list holds the name that has now", async () => {
    const { rig, ids, models, options } = await held();
    await rejected(runFlow(await agents("{connection: work}"), {}, { ...options, onEvent: stopAtCall }));
    await rig.store.rename("work", "team");
    const before = rig.text();
    const error = (await rejected(advance(options))) as ConnectionFault;
    expect(error).toMatchObject({ code: "provider.connection_missing", connection: "work", recordedId: ids.work });
    expect(error.message).toBe("connection 'work', named 'team' now, isn't one the host allows here (its `allowConnections`)");
    // Nor does it take up a new one under the old name, which the list does hold.
    await rig.save("work", "sk-new");
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", message: error.message });
    // A name like a key, which an older yian may have saved, isn't shown.
    const saved = readFileSync(rig.auth, "utf8");
    writeFileSync(rig.auth, saved.replaceAll("team", "sk-live-4f8a1c9b7d2e"));
    expect(await rejected(advance(options))).toMatchObject({ message: unlisted("work") });
    writeFileSync(rig.auth, saved);
    expect(rig.text()).toBe(before);
    expect((await advance({ ...options, models: { ...models, allow: ["team"] } })).output).toBe("one");
    expect(rig.bound().at(-1)).toEqual(["work", "team", ids.work]);
  });

  test("is told of a listed connection that is gone, or another one now, as any run is", async () => {
    const { rig, options } = await held();
    await rejected(runFlow(await agents("{connection: work}"), {}, { ...options, onEvent: stopAtCall }));
    await rig.store.remove("work");
    expect(String(await rejected(advance(options)))).toContain("connection 'work' this run uses is gone");
    await rig.save("work", "sk-new");
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed" });
  });

  test("may use none with an empty list, and is refused a name that is a key without showing it", async () => {
    const { rig, options } = await held({}, []);
    expect(String(await rejected(runFlow(await agents("{connection: work}"), {}, options)))).toContain(unlisted("work"));
    const key = "sk-home";
    const refused = await rejected(runFlow(await agents("{}"), {}, { ...options, llmConfig: { connection: key } }));
    expect([refused instanceof RangeError, String(refused).includes(key), existsSync(rig.log)]).toEqual([true, false, false]);
  });
});

describe("a connection a fresh run can't have", () => {
  // What the run's start said before it had a type, word for word.
  const SAID: Record<string, [string, { connection: string | null; provider: string | null }]> = {
    not_allowed: ["connection 'home' isn't one the host allows here (its `allowConnections`)", { connection: "home", provider: null }],
    no_such_connection: [
      "there is no connection 'nowhere' to use; add it with `yian connection add nowhere --provider openai`, or pick one " +
        "`yian connection list` lists",
      { connection: "nowhere", provider: "openai" },
    ],
    variable_unset: [
      "API key for provider 'anthropic' is not set. Please set the ANTHROPIC_API_KEY environment variable (e.g. add " +
        "ANTHROPIC_API_KEY=your_key to your .env file), or run `yian connection add NAME --provider anthropic`.",
      { connection: "env:ANTHROPIC_API_KEY", provider: "anthropic" },
    ],
    no_default: [
      "the default connection 'gone' is missing, or this yian can't use it; choose another with `yian connection " +
        "default <name>` or YIAN_DEFAULT_CONNECTION, or add one with `yian connection add NAME --default`",
      { connection: null, provider: null },
    ],
  };
  // The `llm_config` that asks for each.
  const ASKS: Record<string, Record<string, string>> = {
    not_allowed: { connection: "home" },
    no_such_connection: { connection: "nowhere", provider: "openai" },
    variable_unset: { connection: "env:ANTHROPIC_API_KEY", model: "m" },
    no_default: {},
  };
  const yaml = (config: Record<string, string>) => JSON.stringify(config);
  // Each kind of agent a run's start resolves: its flow for the config `asks`, the run's inputs, and its name.
  const KINDS: Record<string, (asks: Record<string, string>) => [string, Record<string, unknown>, string]> = {
    "a static agent": (asks) => [`nodes:\n  a: {kind: agent, prompt: hi, llm_config: ${yaml(asks)}}\n`, {}, "a"],
    "an agent whose llm_config reads the run's inputs": (asks) => [
      "input: {cfg: !object {}}\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: '${input.cfg}'}\n",
      { cfg: asks },
      "a",
    ],
    "an agent of a child flow": (asks) => [
      `defs:\n  sub:\n    nodes:\n      x: {kind: agent, prompt: hi, llm_config: ${yaml(asks)}}\n    output: \${x.output}\n` +
        "nodes:\n  a: {kind: call, call: sub}\n",
      {},
      "a/x",
    ],
  };
  const cases = Object.keys(KINDS).flatMap((kind) => Object.keys(SAID).map((reason) => [kind, reason] as const));

  test.each(cases)("%s that asks for one, %s, isn't started, and says so as before", async (kind, reason) => {
    const rig = new Rig(reason === "no_default" ? { YIAN_DEFAULT_CONNECTION: "gone" } : {});
    await rig.save("work", "sk-work");
    await rig.save("home", "sk-home");
    const models = { ...recording(rig.env, answers("one")), allow: reason === "not_allowed" ? ["work"] : null };
    const [body, inputs, agent] = KINDS[kind]!(ASKS[reason]!);
    const flow = await loadFlow(`id: f\nname: f\n${body}output: \${a.output}\n`);
    const error = (await rejected(runFlow(flow, inputs, { log: rig.log, env: rig.env, models }))) as ConnectionUnavailable;
    const [said, fields] = SAID[reason]!;
    expect(error.message).toBe(`Agent '${agent}': ${said}`);
    expect([error instanceof ConnectionUnavailable, error instanceof RangeError, error.name]).toEqual([true, true, "ConnectionUnavailable"]);
    expect({ connection: error.connection, provider: error.provider, reason: error.reason as string }).toEqual({ ...fields, reason });
    expect(error.writtenProvider).toBe(Object.keys(inputs).length > 0 ? null : (ASKS[reason]!["provider"] ?? null));
    expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
  });

  test.each(Object.keys(KINDS))("%s that sets its provider and model isn't started when the host doesn't allow its provider's default", async (kind) => {
    const rig = new Rig();
    await rig.save("work", "sk-work");
    await rig.save("home", "sk-home", { provider: "anthropic", model: "c" });
    const models = { ...recording(rig.env, answers("one")), allow: ["home"] };
    const [body, inputs, agent] = KINDS[kind]!({ provider: "openai", model: "m" });
    const flow = await loadFlow(`id: f\nname: f\n${body}output: \${a.output}\n`);
    const error = (await rejected(runFlow(flow, inputs, { log: rig.log, env: rig.env, models }))) as ConnectionUnavailable;
    expect(error.message).toBe(`Agent '${agent}': connection 'work' isn't one the host allows here (its \`allowConnections\`)`);
    expect([error instanceof ConnectionUnavailable, error.connection, error.provider, error.reason as string]).toEqual([
      true,
      null,
      "openai",
      "not_allowed",
    ]);
    expect(error.writtenProvider).toBe(Object.keys(inputs).length > 0 ? null : "openai");
    expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
  });

  test("an agent that sets its provider and model starts as before when the host allows its provider's default, or has no list", async () => {
    const seen: unknown[] = [];
    for (const allow of [null, ["work"]]) {
      const rig = new Rig();
      await rig.save("work", "sk-work");
      const models = { ...recording(rig.env, answers("one")), allow };
      const result = await runFlow(await agents("{provider: openai, model: m}"), {}, { log: rig.log, env: rig.env, models });
      const started = rig.records().find(({ kind }) => kind === "run_started")!.payload;
      const bound = rig.steps("llm_config").map(({ effective_llm_config: { connection, _connection } }) => [connection, _connection.name]);
      seen.push([result.status, started["effective_llm_by_static_path"], bound, models.requests.map(keyOf)]);
    }
    expect(seen[0]).toEqual(["succeeded", { a0: { provider: "openai", model: "m" } }, [["work", "work"]], ["sk-work"]]);
    expect(seen[1]).toEqual(seen[0]);
  });

  test.each([[null], [["work"]]])("an agent whose provider has no login, with the list %p, still starts and stops at its start", async (allow) => {
    const rig = new Rig();
    await rig.save("work", "sk-work");
    const models = { ...recording(rig.env, answers("one")), allow };
    const error = await rejected(runFlow(await agents("{provider: anthropic, model: m}"), {}, { log: rig.log, env: rig.env, models }));
    expect(error).toBeInstanceOf(ConnectionFault);
    expect([(error as ConnectionFault).code, existsSync(rig.log), models.requests]).toEqual(["provider.connection_missing", true, []]);
  });

  test("its connection is a name a run can request, or null; any other is refused and never shown", () => {
    const made = (connection: string | null) => new ConnectionUnavailable({ connection, provider: null, reason: "no_such_connection" }, "m");
    expect([made(null).connection, made("work").connection, made("env:OPENAI_API_KEY").connection]).toEqual([null, "work", "env:OPENAI_API_KEY"]);
    for (const connection of ["sk-proj-DO-NOT-ECHO", "env:HOME", "a\nb"]) {
      let error: unknown = null;
      try {
        made(connection);
      } catch (caught) {
        error = caught;
      }
      expect(error).toBeInstanceOf(RangeError);
      expect((error as Error).message).not.toContain("DO-NOT-ECHO");
    }
  });
});

test("a run of many agents binds whole connections while another process saves them", async () => {
  const rig = new Rig();
  const ids = new Map<string, string>();
  for (const name of ["one", "two"]) ids.set(name, await rig.save(name, `sk-${name}`));
  const models = recording(rig.env, answers("ok"));
  const flow = await loadFlow(
    "id: f\nname: f\ninput: {names: !list(str) }\ndefs:\n  each:\n    input: {name: !str }\n    nodes:\n" +
      '      a: {kind: agent, prompt: hi, llm_config: {connection: "${input.name}"}}\n    output: ${a.output}\n' +
      'nodes:\n  all: {kind: map, call: each, over: "${input.names}", input: {name: "${item}"}}\noutput: ${all.output}\n',
  );
  const names = Array.from({ length: 16 }, (_, i) => (i % 2 === 0 ? "one" : "two"));
  let running = true;
  // As another process does: each save replaces the whole file.
  const other = new ConnectionStore(rig.auth);
  const saving = (async () => {
    for (let i = 0; running && i < 200; i++) await other.add("noise", { provider: "xai", credentials: new ApiKeyCredentials(`sk-${i}`), model: "m" });
  })();
  const result = await runFlow(flow, { names }, { log: rig.log, env: rig.env, models, numWorkers: 4 }).finally(() => (running = false));
  await saving;
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(new Set(rig.bound().map((each) => each.join(" ")))).toEqual(new Set([...ids].map(([name, id]) => `${name} ${name} ${id}`)));
  expect(rig.bound()).toHaveLength(names.length);
});

// --- a start that runs again ------------------------------------------------ //

describe("a start cut between its config and its first call binds the same connection again", () => {
  /** Run one agent on `work` until its config is recorded, then `change`; return the rig, the id it bound and the options. */
  async function cutAfterBind(change: (rig: Rig) => unknown) {
    const rig = new Rig();
    const id = await rig.save("work", "sk-a");
    const models = recording(rig.env, answers("ok"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await agents("{connection: work}");
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAtCall }));
    expect(rig.steps().map(({ kind }) => kind)).toEqual(["llm_config"]);
    await change(rig);
    return { rig, id, models, options };
  }

  test("a renamed one goes on", async () => {
    const { rig, id, options } = await cutAfterBind((at) => at.store.rename("work", "team"));
    expect((await advance(options)).status).toBe("succeeded");
    expect(rig.bound()).toEqual([["work", "work", id], ["work", "team", id]]);
  });

  test.each<[string, (rig: Rig) => unknown, string]>([
    ["removed", (rig) => rig.store.remove("work"), "provider.connection_missing"],
    ["removed and added", async (rig) => (await rig.store.remove("work"), rig.save("work", "sk-a")), "provider.connection_changed"],
  ])("a %s one is refused before the resume appends", async (_, change, code) => {
    const { rig, models, options } = await cutAfterBind(change);
    const before = rig.text();
    expect(await rejected(advance(options))).toMatchObject({ code, connection: "work" });
    expect(rig.text()).toBe(before);
    expect(models.requests.map(keyOf)).toEqual(models.requests.map(() => "sk-a"));
  });

  test("one that was the default goes on, whatever the default is now; a later start asks for the new one", async () => {
    const rig = new Rig();
    const ids = { first: await rig.save("first", "sk-a"), second: await rig.save("second", "sk-b") };
    const models = recording(rig.env, answers("ok", "ok"));
    const options = { log: rig.log, env: rig.env, models };
    const both = "{provider: openai, model: gpt-x}";
    await rejected(runFlow(await agents(both, both), {}, { ...options, onEvent: stopAtCall }));
    await rig.store.setDefault("second");
    expect((await advance(options)).status).toBe("succeeded");
    expect(rig.bound()).toEqual([["first", "first", ids.first], ["first", "first", ids.first], ["second", "second", ids.second]]);
  });

  test("a recorded config whose provider isn't its connection's is refused before the resume appends", async () => {
    const { rig, models, options } = await cutAfterBind((at) => {
      const records = at.records();
      records.find(({ payload }) => payload["step"]?.kind === "llm_config")!.payload["step"].effective_llm_config.provider = "xai";
      writeFileSync(at.log, records.map((record) => `${JSON.stringify(record)}\n`).join(""));
    });
    const before = rig.text();
    const sent = models.requests.length;
    const error = (await rejected(advance(options))) as Error;
    expect(error.message).toBe("Agent 'a0': connection 'work' is a connection of provider openai, not xai");
    expect([rig.text(), models.requests.length]).toEqual([before, sent]);
  });

  test("an environment key is one connection with its endpoint: moved elsewhere, neither gets it", async () => {
    const rig = new Rig({ OPENAI_API_KEY: "sk-env-0a1b", OPENAI_BASE_URL: "https://one.example/v1" });
    const models = recording(rig.env, answers("ok"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await agents("{connection: env:OPENAI_API_KEY, model: gpt-x}");
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAtCall }));
    const sent = models.requests.length;
    rig.vars["OPENAI_BASE_URL"] = "https://two.example/v1";
    const error = await rejected(advance(options));
    expect(error).toMatchObject({ code: "provider.connection_changed", connection: "env:OPENAI_API_KEY" });
    expect(models.requests.slice(sent)).toEqual([]);
    rig.vars["OPENAI_BASE_URL"] = "https://one.example/v1";
    expect((await advance(options)).status).toBe("succeeded");
    expect(models.requests.map(({ url }) => new URL(url).host)).toEqual(models.requests.map(() => "one.example"));
  });
});

test("a start whose log holds a call but not the connection it used is refused, and calls nothing", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, answers("ok"));
  expect((await runFlow(await agents("{connection: work}"), {}, { log: rig.log, env: rig.env, models })).status).toBe("succeeded");
  // Cut after its call, without its config.
  const records = rig.records();
  const called = records.findIndex(({ payload }) => payload["step"]?.kind === "model_call");
  const kept = records.slice(0, called + 1).filter(({ payload }) => payload["step"]?.kind !== "llm_config");
  const call = kept.at(-1)!.payload;
  call["n"] = 1;
  const resumed = async () => {
    writeFileSync(rig.log, kept.map((record, seq) => `${JSON.stringify({ ...record, seq })}\n`).join(""));
    return ((await rejected(advance({ log: rig.log, env: rig.env, models }))) as Error).message;
  };
  expect(await resumed()).toContain("a model_call step of node 'a0' holds another connection than its start bound");
  call["step"].connection = null;
  expect(await resumed()).toBe(
    "node 'a0' llm_config: an earlier start recorded a model call but no connection; resume the run with the flow and yian " +
      "version that started it",
  );
  expect(models.requests).toHaveLength(1);
});

test("a run says the stop it is at, not an earlier one, and none once it ended", async () => {
  for (const how of ["cancelled", "succeeded"] as const) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    await rejected(runFlow(await agents("{connection: work}"), {}, { ...options, onEvent: stopAtCall }));
    expect(inspectRun(rig.log).stop).toEqual({ reason: "callback", connection: null, code: null, memory: null });
    await lostAtStart(rig, options);
    expect(inspectRun(rig.log).stop).toEqual({ reason: "connection", connection: "work", code: "provider.connection_missing", memory: null });
    await (how === "cancelled" ? cancel(rig.log, { env: rig.env }) : advance(options));
    expect(inspectRun(rig.log)).toMatchObject({ status: how, stop: null });
  }
});

test("a subscription's fault names the connection as the flow asks for it, not as it is named now", async () => {
  const rig = new Rig();
  const expiresAt = Date.now() / 1000 + 3600;
  const credentials = new OAuthCredentials({ accessToken: "t", refreshToken: "r", expiresAt, accountId: "acct" });
  await rig.store.add("work", { provider: "openai", credentials, model: "gpt-x" });
  const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
  await rejected(runFlow(await agents("{connection: work}"), {}, { ...options, onEvent: stopAtCall }));
  await rig.store.rename("work", "team");
  // Gone between the start's binding it and its request, which reads the tokens again.
  const onEvent = (event: RunEvent) => void (event instanceof ModelCallStarted && rmSync(rig.auth));
  expect(await rejected(advance({ ...options, onEvent }))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  expect(rig.bound().at(-1)!.slice(0, 2)).toEqual(["work", "team"]);
  expect(inspectRun(rig.log).stop).toMatchObject({ connection: "work" });
});

// --- what doesn't need a connection ----------------------------------------- //

/** A chat's agent: steered by `notes`, its output null once interrupted. */
const CHAT = `id: chat
name: chat
input:
  notes: !Inbox(str)
llm_config: {connection: work}
nodes:
  reply: {kind: agent, prompt: hi, steer_inbox: "\${input.notes}", tools: [act], output: !Optional(str) }
output: \${reply.output}
`;

/** The `act` tool, whose calls `ran` counts. */
function acting(ran: string[] = []) {
  const parametersJsonSchema = { type: "object", properties: {} };
  const execute = async () => (ran.push("act"), "acted");
  return { act: new FunctionTool({ name: "act", description: "Act.", parametersJsonSchema, execute }) };
}

test("an interrupt ends a start whose connection is gone, without reading the saved ones", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, answers("ok"));
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  const flow = await loadFlow(CHAT);
  await rejected(runFlow(flow, {}, { ...options, onEvent: stopAtCall }));
  const sent = models.requests.length;
  await rig.store.remove("work");
  expect(await rejected(advance(options))).toBeInstanceOf(ConnectionFault);
  await interrupt(rig.log, "notes");
  rig.spoil();
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  expect(models.requests).toHaveLength(sent);
  expect(rig.steps().map(({ kind }) => kind)).toEqual(["llm_config", "interrupted"]);
});

test("an interrupt that ended a start still does when the process dies right after its record, the connection gone", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, answers("ok"));
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  await rejected(runFlow(await loadFlow(CHAT), {}, { ...options, onEvent: stopAtCall }));
  const sent = models.requests.length;
  rig.spoil();
  await interrupt(rig.log, "notes");
  let honored = false;
  const die = (_log: RunLog, record: RunRecord) => {
    if (honored) throw new Error("killed");
    honored = record instanceof NodeStepRecord && record.step["kind"] === "interrupted";
  };
  await withAppendHook(die, () => rejected(advance(options)));
  expect(rig.records().at(-1)).toMatchObject({ kind: "node_step", payload: { step: { kind: "interrupted" } } });
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  expect(models.requests).toHaveLength(sent);
  expect(rig.steps().map(({ kind }) => kind)).toEqual(["llm_config", "interrupted"]);
});

test("the lost connection of an agent whose flow call has ended stops nothing", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  await rig.save("gone", "sk-b");
  const flow = await loadFlow(`id: f
name: f
defs:
  pair:
    description: Two nodes, one of which fails.
    nodes:
      slow: {kind: agent, prompt: hi, llm_config: {connection: gone}}
      loud: {kind: code, output: !str , code: "throw new Error('boom')"}
    output: "\${slow.output}\${loud.output}"
nodes:
  a: {kind: agent, prompt: hi, tools: [pair, act], llm_config: {connection: work}}
output: \${a.output}
`);
  const [ended, raised] = [Promise.withResolvers<void>(), Promise.withResolvers<unknown>()];
  // Called once `pair` has failed: lets `slow` find its connection gone, and lets that reach the run.
  const execute = async () => {
    await rig.store.remove("gone");
    ended.resolve();
    await raised.promise;
    await new Promise((resolve) => setImmediate(resolve));
    return "acted";
  };
  const act = new FunctionTool({ name: "act", description: "Act.", parametersJsonSchema: { type: "object", properties: {} }, execute });
  const models = recording(rig.env, inOrder(toolReply("pair", "{}"), toolReply("act", "{}"), responsesText("done")));
  const createModel: typeof models.createModel = async (config, options) => {
    if ((config as Record<string, unknown>)["connection"] !== "gone") return models.createModel(config, options);
    await ended.promise;
    try {
      // Without the signal, as a read that was under way when the call ended.
      return await models.createModel(config, { ...options, signal: new AbortController().signal });
    } catch (error) {
      raised.resolve(error);
      throw error;
    }
  };
  const result = await runFlow(flow, {}, { log: rig.log, env: rig.env, models: { ...models, createModel }, numWorkers: 2, tools: { act } });
  expect(await raised.promise).toBeInstanceOf(ConnectionFault);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "done"]);
  expect(rig.records().map(({ kind }) => kind)).not.toContain("run_stopped");
});

// The fault a node throws can come out a few microtasks after the scope ended and dropped the node.
test("a connection found gone in the same tick as its flow call ends stops nothing, or the run says why it stopped", async () => {
  // `loud` fails as the first agent of `pair` to start; the other finds its connection gone `turns` microtasks around then.
  for (let turns = 0; turns <= 20; turns++) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    const flow = await loadFlow(`id: f
name: f
defs:
  pair:
    description: Two nodes, one of which fails.
    nodes:
      loud: {kind: agent, prompt: hi, llm_config: {connection: work}}
      slow: {kind: agent, prompt: hi, llm_config: {connection: work}}
    output: "\${slow.output}\${loud.output}"
nodes:
  a: {kind: agent, prompt: hi, tools: [pair], llm_config: {connection: work}}
output: \${a.output}
`);
    const models = recording(rig.env, inOrder(toolReply("pair", "{}"), responsesText("done")));
    const both = Promise.withResolvers<void>();
    let inside = 0;
    const createModel: typeof models.createModel = async (config, options) => {
      const nth = inside++;
      if (nth === 0 || nth > 2) return models.createModel(config, options);
      if (nth === 2) both.resolve();
      await both.promise;
      for (let i = 0; i < (nth === 1 ? 10 : turns); i++) await null;
      if (nth === 1) throw new Error("boom");
      throw new ConnectionFault({ code: "provider.connection_missing", connection: "work" });
    };
    const run = runFlow(flow, {}, { log: rig.log, env: rig.env, models: { ...models, createModel }, numWorkers: 2 });
    const ended = await run.then((result) => result.status, (error: unknown) => error);
    // Either the call failed first and its agent goes on, or the run stopped, which its log says.
    if (ended === "succeeded") expect(rig.records().map(({ kind }) => kind)).not.toContain("run_stopped");
    else expect([turns, ended, inspectRun(rig.log).status]).toEqual([turns, expect.any(ConnectionFault), "stopped"]);
  }
});

test("an interrupted start that has called a model replays it with no connection, reading none of the saved ones", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const models = recording(rig.env, inOrder(toolReply("act", "{}"), responsesText("done")));
  const options = { log: rig.log, env: rig.env, models, tools: acting() };
  let calls = 0;
  const onEvent = (event: RunEvent) => {
    if (event instanceof ModelCallStarted && ++calls === 2) throw new Error("host stopped");
  };
  await rejected(runFlow(await loadFlow(CHAT), {}, { ...options, onEvent }));
  const sent = models.requests.length;
  await interrupt(rig.log, "notes");
  rig.spoil();
  const result = await advance(options);
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  expect(models.requests).toHaveLength(sent);
  expect(rig.steps().map(({ kind }) => kind)).toEqual(["llm_config", "model_call", "calls_started", "tool_result", "interrupted"]);
});

test("replaying a log reads no saved connection", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const flow = await agents("{connection: work}");
  const options = { log: rig.log, env: rig.env };
  expect((await runFlow(flow, {}, { ...options, models: recording(rig.env, answers("ok")) })).status).toBe("succeeded");
  rig.spoil();
  expect(replayRunLog(flow, MemoryRunLog.fromRecords(readRunLog(rig.log))).result).not.toBeNull();
  const call = await agentCall(rig.log, { nodeId: "a0", n: 2 }, { env: rig.env });
  expect([call.digestMismatch, call.request?.model]).toEqual([false, "gpt-x"]);
});

// --- a connection of another provider than the config's ------------------------ //

describe("a name that now gives another provider than the agent's config says", () => {
  /** Save `work` again, for vLLM. */
  const swap = async (rig: Rig) => {
    await rig.store.remove("work");
    await rig.save("work", "sk-b", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
  };
  /** Save `work` again, as a ChatGPT login, whose API takes fewer fields. */
  const signIn = async (rig: Rig) => {
    await rig.store.remove("work");
    const expiresAt = Date.now() / 1000 + 3600;
    const credentials = new OAuthCredentials({ accessToken: "t", refreshToken: "r", expiresAt, accountId: "acct" });
    await rig.store.add("work", { provider: "openai", credentials, model: "gpt-x" });
  };
  /** What the run's start asks for, as `yian chat --connection work` does: the agents' own layers set no provider. */
  const START = { connection: "work", provider: "openai" };
  const OTHER = "llm_config.connection: connection 'work' is a connection of provider vllm, not openai";

  /** As `changedIn`, for agents with `configs` run after one on `first`, `layer` their flow's. */
  const changedAfter = async (
    change: (rig: Rig) => Promise<void>,
    configs: string[],
    llmConfig: Record<string, string> | null = null,
    layer: string | null = null,
  ) => changedIn(change, await agentsOf(layer, "{connection: first}", ...configs), llmConfig);

  /**
   * Run `flow`, whose first agent is on `first` and says "work", `llmConfig` the run's start, calling `change` before
   * that agent's request goes out; return what the run ended as, or what stopped it, and its options.
   */
  async function changedIn(change: (rig: Rig) => Promise<void>, flow: ComposedFlow, llmConfig: Record<string, string> | null = null) {
    const rig = new Rig();
    await rig.save("first", "sk-a");
    await rig.save("work", "sk-b");
    const models = recording(rig.env, answers("work"));
    let changed: Promise<void> | undefined;
    const createModel: typeof models.createModel = async (...args) => {
      const model = await models.createModel(...args);
      await (changed ??= change(rig));
      return model;
    };
    const options = { log: rig.log, env: rig.env, models: { ...models, createModel } };
    const ended = await runFlow(flow, {}, { ...options, llmConfig }).catch((error: unknown) => error);
    return { rig, models, ended, options };
  }

  // Run start checked a static agent's config against the login, whichever layer asks for the provider.
  test.each([
    ["the run start", ["{}"], START, null],
    ["its own layer", ["{connection: work, provider: openai}"], null, null],
    ["its flow's layer", ["{}"], START, "{provider: openai}"],
  ])("stops the run for a static agent whose provider is %s's, and goes on rebound to one of its own", async (_, configs, start, layer) => {
    const { rig, models, ended, options } = await changedAfter(swap, configs, start, layer);
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai", recordedId: null });
    expect((ended as ConnectionFault).message).toBe(`connection 'work' changed since the run started: node 'a1' ${OTHER}`);
    expect(inspectRun(rig.log).stop).toEqual({ reason: "connection", connection: "work", code: "provider.connection_changed", memory: null });
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { work: "spare" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-d"]);
  });

  // A call-time agent's, where no value can change the two: its model is the first agent's answer.
  const MODEL = "model: !str '${a0.output}'";
  const known: [string, string, Record<string, string> | null, string | null][] = [
    ["the run start gives both", `{${MODEL}}`, START, null],
    ["its own layer writes both", `{connection: work, provider: openai, ${MODEL}}`, null, null],
    ["its flow's layer writes both", `{${MODEL}}`, null, "{connection: work, provider: openai}"],
    ["its own layer writes the provider, and the run start gives the connection", `{provider: openai, ${MODEL}}`, { connection: "work" }, null],
    ["its flow's layer writes the provider, and the run start gives both", `{${MODEL}}`, START, "{provider: openai}"],
    ["its own layer writes the provider, and its flow's the connection", `{provider: openai, ${MODEL}}`, null, "{connection: work}"],
  ];

  test.each(known)("stops the run for a call-time agent, and goes on rebound to one of its own: %s", async (_, config, start, layer) => {
    const { rig, models, ended, options } = await changedAfter(swap, [config], start, layer);
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai", recordedId: null });
    expect((ended as ConnectionFault).message).toBe(`node 'a1' ${OTHER}`);
    expect(inspectRun(rig.log).status).toBe("stopped");
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { work: "spare" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-d"]);
  });

  /** Expect a run of `flow` to be refused as it starts, for the agent at `path`, with no log and nothing sent. */
  async function refusedAtStart(flow: ComposedFlow, path: string, llmConfig: Record<string, string> | null = null) {
    const rig = new Rig();
    await rig.save("first", "sk-a");
    await rig.save("work", "sk-b", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
    const models = recording(rig.env, answers("work"));
    const error = (await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models, llmConfig }))) as Error;
    expect(error).toBeInstanceOf(ConnectionUnavailable);
    expect(error).not.toBeInstanceOf(ConnectionFault);
    expect(error.message).toBe(`Agent '${path}': connection 'work' is a connection of provider vllm, not openai`);
    expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
  }

  test.each(known)("refuses the run where it is so as the run starts: %s", async (_, config, start, layer) => {
    await refusedAtStart(await agentsOf(layer, "{connection: first}", config), "a1", start);
  });

  /** A flow whose agent `node`, in the flow `child`, is on `work`, its model an input of that flow. */
  const calling = (node: string, config = "{connection: work, provider: openai, model: '${input.m}'}") =>
    loadFlow(`id: f
name: f
input: {models: !list(str) [gpt-y], go: !bool false}
defs:
  child:
    description: Answer.
    input: {m: !str }
    nodes:
      a: {kind: agent, prompt: hi, llm_config: ${config}}
    output: \${a.output}
nodes:
  a0: {kind: agent, prompt: hi, llm_config: {connection: first}}
  ${node}
output: \${c.output}
`);
  const inside: [string, string, string][] = [
    ["a flow the run's calls", "c: {kind: call, call: child, input: {m: gpt-y}, depends_on: [a0]}", "c/a"],
    ["a flow a map calls for each item", "c: {kind: map, over: '${input.models}', call: child, input: {m: '${item}'}, depends_on: [a0]}", "c/a"],
    // Its model is known as the run starts, so it is a static agent.
    ["the run's flow, where an input gives the model", "c: {kind: agent, prompt: hi, llm_config: {connection: work, provider: openai, model: '${input.models[0]}'}, depends_on: [a0]}", "c"],
  ];
  const tool = "c: {kind: agent, prompt: hi, tools: [child], llm_config: {connection: first}, depends_on: [a0]}";

  test.each([...inside, ["a flow an agent has as a tool", tool, "c/child/a"]])("refuses the run for an agent in %s", async (_, node, path) => {
    await refusedAtStart(await calling(node), path);
  });

  test.each(inside)("stops the run for an agent in %s, and goes on rebound to one of its own", async (_, node) => {
    const { rig, models, ended, options } = await changedIn(swap, await calling(node));
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai" });
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { work: "spare" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map((sent) => [keyOf(sent), sent.body["model"]])).toEqual([["sk-a", "gpt-x"], ["sk-d", "gpt-y"]]);
  });

  // As a static agent there always has: both are checked wherever they are written.
  test.each([
    ["a static agent", "{connection: work, provider: openai}"],
    ["a call-time one", undefined],
  ])("refuses the run for %s in a branch that it wouldn't take, and goes on past one that moved since", async (_, config) => {
    const flow = await calling(
      `gate: {kind: case, cases: [{when: input.go, then: taken}], else: other, depends_on: [a0]}
  taken: {kind: call, call: child, input: {m: gpt-y}}
  other: {kind: code, output: !str , code: "return 'other'"}
  c: {kind: code, input: {said: "\${gate.output}"}, output: !str , code: "return inputs.said"}`,
      config,
    );
    await refusedAtStart(flow, "taken/a");
    expect(((await changedIn(swap, flow)).ended as RunResult).output).toBe("other");
  });

  test("checks a name with no connection as the run starts only once the agent does", async () => {
    const rig = new Rig();
    await rig.save("first", "sk-a");
    const models = recording(rig.env, answers("work"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await agentsOf(null, "{connection: first}", `{connection: work, provider: openai, ${MODEL}}`);
    expect(await rejected(runFlow(flow, {}, options))).toMatchObject({ code: "provider.connection_missing", connection: "work" });
    await rig.save("work", "sk-b", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai" });
    await rig.store.remove("work");
    await rig.save("work", "sk-d");
    expect((await advance(options)).status).toBe("succeeded");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-d"]);
  });

  test("stops the run for an agent that names only its connection, the flow's provider not inherited", async () => {
    const { ended } = await changedAfter(swap, ["{connection: work, inherit: false}"], null, "{provider: openai}");
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai", recordedId: null });
  });

  test("stops the run for a static agent whose login now refuses its block, though run start took it", async () => {
    const { rig, models, ended } = await changedAfter(signIn, ["{connection: work, openai: {max_output_tokens: 100}}"]);
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai", recordedId: null });
    expect((ended as ConnectionFault).message).toStartWith("connection 'work' changed since the run started: node 'a1' llm_config.openai: ");
    expect(models.requests.map(keyOf)).toEqual(["sk-a"]);
    expect(inspectRun(rig.log).stop).toEqual({ reason: "connection", connection: "work", code: "provider.connection_changed", memory: null });
  });

  // The agent that bound the name to another provider's connection has ended, so a rebind can end these too.
  test.each([
    ["a static agent", "{}", `connection 'work' changed since the run started: node 'a2' ${OTHER}`],
    ["a call-time one whose provider is the run start's", "{model: !str '${a1.output}'}", `node 'a2' ${OTHER}`],
  ])("stops the run for %s on a name another agent bound so, and goes on rebound to one of its own", async (_, config, message) => {
    const { rig, models, ended, options } = await changedAfter(swap, ["{connection: !str '${a0.output}'}", config], START);
    const bound = rig.store.get("work")!.id;
    expect(ended).toMatchObject({ code: "provider.connection_changed", connection: "work", provider: "openai", recordedId: bound });
    expect((ended as ConnectionFault).message).toBe(message);
    expect(inspectRun(rig.log).stop).toEqual({ reason: "connection", connection: "work", code: "provider.connection_changed", memory: null });
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { work: "spare" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-b", "sk-d"]);
  });

  // Run start couldn't check these, so it may be the flow that is wrong.
  test.each([
    ["whose own layer writes the provider", "{connection: !str '${a0.output}', provider: openai}", null],
    ["whose flow's writes both", "{}", "{connection: !str '${a0.output}', provider: openai}"],
  ])("fails a call-time agent with its connection from a value, at the field, %s", async (_, config, layer) => {
    const { rig, models, ended } = await changedAfter(swap, [config], null, layer);
    const result = ended as Awaited<ReturnType<typeof runFlow>>;
    expect(result.status).toBe("failed");
    expect(result.failure).toMatchObject({ code: "contract.input", nodeId: "a1" });
    expect(result.failure!.message).toContain(`node 'a1' ${OTHER}`);
    expect(models.requests.map(keyOf)).toEqual(["sk-a"]);
    expect(inspectRun(rig.log).status).toBe("failed");
  });

  test("fails a call-time agent, whose layers chose both, at the field that did", async () => {
    const rig = new Rig();
    await rig.save("work", "sk-b", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
    const flow = await loadFlow(
      "id: f\nname: f\nnodes:\n  pick: {kind: code, output: !str , code: \"return 'work'\"}\n" +
        "  a: {kind: agent, prompt: hi, llm_config: {provider: openai, connection: '${pick.output}'}}\noutput: ${a.output}\n",
    );
    const models = recording(rig.env, answers("ok"));
    const result = await runFlow(flow, {}, { log: rig.log, env: rig.env, models });
    expect(result.status).toBe("failed");
    expect(result.failure).toMatchObject({ code: "contract.input", nodeId: "a" });
    expect(result.failure!.message).toContain("llm_config.connection");
    expect(models.requests).toEqual([]);
  });

  describe("says which provider the flow writes for the agent", () => {
    /**
     * A flow whose agent `c`, or `a` in the flow `child` it calls, is the one on `work`: the flow has the layer `flow`,
     * `child` the layer `child`, and the agent `own`. `mid` calls `child`, with the layer `mid`. `a0` runs first, on
     * `first`, and `pick` and `absent` give values no run's start knows.
     */
    const writing = ({ flow = "{}", mid = "{}", child = "{}", own = "{}", node = "{kind: call, call: child, depends_on: [a0, pick, absent]}" }) =>
      loadFlow(`id: f
name: f
typedefs:
  Pick: {connection: str, provider: str}
  Tune: {model: str, provider: Optional(str)}
  Size: {model: str}
input:
  given: !str openai
  unset: !Optional(str) null
  pick: !Pick {connection: work, provider: openai}
  tune: !Tune {model: gpt-y}
  size: !Size {model: gpt-y}
llm_config: ${flow}
defs:
  child:
    description: Answer.
    input: {given: !str openai , unset: !Optional(str) null, tune: !Tune {model: gpt-y}, model: !str gpt-y}
    llm_config: ${child}
    nodes:
      a: {kind: agent, prompt: hi, llm_config: ${own}}
    output: \${a.output}
  mid:
    llm_config: ${mid}
    nodes:
      c: {kind: call, call: child}
    output: \${c.output}
  other:
    description: Another.
    llm_config: {provider: anthropic, model: c}
    nodes:
      a: {kind: agent, prompt: hi}
    output: \${a.output}
  round:
    input: {said: !str ''}
    nodes:
      a: {kind: agent, prompt: hi}
    output: {said: "\${a.output}"}
nodes:
  a0: {kind: agent, prompt: hi, llm_config: {inherit: false, connection: first}}
  pick: {kind: code, output: !str , code: "return 'openai'"}
  absent: {kind: code, output: !Optional(str) , code: "return null"}
  c: ${node}
output: \${c.output}
`);
    const agent = (config: string) => ({ node: `{kind: agent, prompt: hi, llm_config: ${config}, depends_on: [a0, pick, absent]}` });
    const MAP = "{kind: map, over: '${[1]}', call: child, input: {given: '${input.given}'}, depends_on: [a0, pick, absent]}";
    const MID = "{kind: call, call: mid, depends_on: [a0, pick, absent]}";
    const LOOP = "{kind: loop, times: 1, call: round, input: {said: ''}, depends_on: [a0, pick, absent]}";
    type Written = [what: string, flow: Parameters<typeof writing>[0], start: Record<string, string> | null, written: string | null];

    /** Those whose provider the run's start knows, and refuses beside a login of another one's. */
    const known: Written[] = [
      ["its own layer", agent("{connection: work, provider: openai}"), null, "openai"],
      ["its own layer, as a tagged text", agent("{connection: work, provider: !str openai }"), null, "openai"],
      ["its own layer, beside a connection an input gives", agent("{connection: '${input.pick.connection}', provider: openai}"), null, "openai"],
      ["its flow's layer", { flow: "{provider: openai}", ...agent("{}") }, START, "openai"],
      ["its flow's layer, beside a connection an input gives", { flow: "{connection: '${input.pick.connection}', provider: openai}", ...agent("{}") }, null, "openai"],
      ["none: its own connection is a value, null now", { flow: "{provider: openai}", ...agent("{connection: '${input.unset}'}") }, START, null],
      ["none: its own provider is a value, null now", { flow: "{provider: openai}", ...agent("{provider: '${input.unset}'}") }, START, null],
      ["none: its own layer is a value, without a provider now", { flow: "{provider: openai}", ...agent("'${input.tune}'") }, START, null],
      ["none: its own layer is a value, though one that never has a provider", { flow: "{provider: openai}", ...agent("'${input.size}'") }, START, null],
      ["its flow's, as its own is null", { flow: "{provider: openai}", ...agent("{provider: null}") }, START, "openai"],
      ["its own over another its flow's gives", { flow: "{provider: '${input.given}'}", ...agent("{provider: openai, model: m}") }, START, "openai"],
      ["none: the run's start gives it", agent("{}"), START, null],
      ["none: an input does", { flow: "{provider: anthropic}", ...agent("{connection: work, provider: '${input.given}'}") }, null, null],
      ["none: a record an input holds does", { flow: "{provider: anthropic}", ...agent("'${input.pick}'") }, null, null],
      ["none: an input does in its flow's layer", { flow: "{provider: '${input.given}'}", ...agent("{}") }, START, null],
      ["none: it inherits nothing, and an input does", { flow: "{provider: openai}", ...agent("{inherit: false, connection: work, provider: '${input.given}'}") }, null, null],
      ["its own layer, its model a value", agent("{connection: work, provider: openai, model: '${pick.output}'}"), null, "openai"],
      ["its flow's layer, its model a value", { flow: "{provider: openai}", ...agent("{model: '${pick.output}'}") }, START, "openai"],
      ["none: the run's start gives it, its model a value", agent("{model: '${pick.output}'}"), START, null],
      ["its own layer, in a called flow", { own: "{connection: work, provider: openai}" }, null, "openai"],
      ["its flow's layer, in a called flow", { child: "{provider: openai}" }, START, "openai"],
      ["the calling flow's layer", { flow: "{provider: openai}" }, START, "openai"],
      ["the calling flow's layer, its model a value", { flow: "{provider: openai}", own: "{model: '${input.model}'}" }, START, "openai"],
      ["the layer of the flow between, over the calling flow's", { flow: "{provider: anthropic}", mid: "{connection: work, provider: openai}", node: MID }, null, "openai"],
      ["the calling flow's layer, two calls out", { flow: "{provider: openai}", node: MID }, START, "openai"],
      ["none: an input does in the calling flow's layer, over the run's start", { flow: "{connection: work, provider: '${input.given}'}", node: MID }, { provider: "xai" }, null],
      ["the calling flow's layer, for each item of a map", { flow: "{provider: openai}", own: "{model: '${input.model}'}", node: MAP }, START, "openai"],
      ["the calling flow's layer, in a loop", { flow: "{provider: openai}", node: LOOP }, START, "openai"],
      ["none: an input does in the calling flow's layer", { flow: "{provider: '${input.given}'}" }, START, null],
      ["none: an input gives none in the calling flow's layer, so the run's start does", { flow: "{provider: '${input.unset}'}" }, START, null],
      ["none: a record an input holds does, the calling flow's layer", { flow: "'${input.pick}'" }, null, null],
      ["none: the record an input holds gives none, the calling flow's layer, so the run's start does", { flow: "'${input.tune}'" }, START, null],
    ];
    /** Those whose provider only the agent's start knows, or whose login gives it. */
    const later: Written[] = [
      ["none: its login gives it", agent("{connection: work}"), null, null],
      ["none: its login does, as its connection drops its flow's", { flow: "{provider: openai}", ...agent("{connection: work, model: m}") }, null, null],
      ["none: its login does, as its flow's connection drops the calling flow's", { flow: "{provider: openai}", child: "{connection: work}" }, null, null],
      ["none: a node does", { flow: "{provider: anthropic}", ...agent("{connection: work, provider: '${pick.output}'}") }, null, null],
      ["none: the called flow's input does", { flow: "{provider: anthropic}", own: "{connection: work, provider: '${input.given}'}" }, null, null],
      ["none: a connection in the called flow's layer is a value, null now", { flow: "{provider: openai}", child: "{connection: '${input.unset}'}" }, START, null],
      ["none: its own provider is the called flow's input, null now", { flow: "{provider: openai}", own: "{provider: '${input.unset}'}" }, START, null],
      ["none: its own provider is a field that the called flow's record lacks now", { flow: "{provider: openai}", own: "{provider: '${input.tune.provider}'}" }, START, null],
    ];

    test.each(known)("as the run's start refuses it: %s", async (_, parts, llmConfig, writtenProvider) => {
      const flow = await writing(parts);
      const rig = new Rig();
      await rig.save("first", "sk-a");
      const models = recording(rig.env, answers("work"));
      const start = () => rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models, llmConfig }));
      await rig.save("work", "sk-b", { provider: "vllm", endpoint: "https://gpu.example/v1", model: "qwen" });
      const another = (await start()) as ConnectionUnavailable;
      expect(another).toBeInstanceOf(ConnectionUnavailable);
      expect(another).toMatchObject({ connection: "work", provider: "openai", reason: "other_provider", writtenProvider });
      expect(another.message).toEndWith(": connection 'work' is a connection of provider vllm, not openai");
      expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
    });

    /** Expect a run of `flow` to stop with `fault` once `change` made `work` so, as does each later `advance`. */
    async function stopsWith(change: (rig: Rig) => Promise<void>, flow: ComposedFlow, llmConfig: Record<string, string> | null, fault: object) {
      const { rig, ended, options } = await changedIn(change, flow, llmConfig);
      expect(ended).toBeInstanceOf(ConnectionFault);
      expect(ended).toMatchObject({ ...fault, connection: "work" });
      // The run this process holds, and one read from its log alone, which says no more than it did.
      expect(await rejected(advance(options))).toMatchObject(fault);
      const log = join(dirname(rig.log), "copy.jsonl");
      copyFileSync(rig.log, log);
      expect(await rejected(advance({ ...options, log }))).toMatchObject(fault);
      expect(rig.records().findLast(({ kind }) => kind === "run_stopped")!.payload["connection"]).not.toHaveProperty("written_provider");
    }
    const remove = async (rig: Rig) => void (await rig.store.remove("work"));

    test.each([...known, ...later])("as its start finds the login another's, and gone, now and at each later advance: %s", async (_, parts, llmConfig, writtenProvider) => {
      const flow = await writing(parts);
      await stopsWith(swap, flow, llmConfig, { code: "provider.connection_changed", writtenProvider });
      await stopsWith(remove, flow, llmConfig, { code: "provider.connection_missing", writtenProvider });
    });

    // Beside another's login, each fails at its field.
    test.each<Written>([
      ["its own layer, beside a connection that a node gives", agent("{connection: !str '${a0.output}', provider: openai}"), null, "openai"],
      ["its own, over its flow's connection, a value", { child: "{connection: '${input.unset}'}", own: "{provider: openai, model: m}" }, START, "openai"],
      ["none: its own provider is a node's output, null now", { flow: "{provider: openai}", ...agent("{provider: '${absent.output}'}") }, START, null],
    ])("as its start finds the login gone: %s", async (_, parts, llmConfig, writtenProvider) => {
      await stopsWith(remove, await writing(parts), llmConfig, { code: "provider.connection_missing", writtenProvider });
    });

    test("for an agent that had started, in a flow that another agent calls as a tool", async () => {
      const rig = new Rig();
      await rig.save("first", "sk-a");
      await rig.save("work", "sk-b");
      const models = recording(rig.env, inOrder(responsesText("go"), toolReply("child", "{}")));
      const flow = await writing({
        child: "{connection: work, provider: openai}",
        node: "{kind: agent, prompt: hi, tools: [other, child], llm_config: {connection: first}, depends_on: [a0]}",
      });
      const options = { log: rig.log, env: rig.env, models };
      const onEvent = (event: RunEvent) => models.requests.length === 2 && stopAtCall(event);
      await rejected(runFlow(flow, {}, { ...options, onEvent }));
      expect(rig.bound().map(([name]) => name)).toEqual(["first", "first", "work"]);
      await remove(rig);
      const fault = { connection: "work", provider: "openai", writtenProvider: "openai" };
      expect(await rejected(advance(options))).toMatchObject({ ...fault, code: "provider.connection_missing" });
      await rig.save("work", "sk-c", { provider: "anthropic", model: "c" });
      expect(await rejected(advance(options))).toMatchObject({ ...fault, code: "provider.connection_changed" });
    });

    test("not its flow's for an agent that inherits nothing", async () => {
      const flow = await agentsOf("{provider: openai}", "{inherit: false}");
      const rig = new Rig();
      await rig.save("work", "sk-b");
      const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
      const refusal = await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, allowConnections: [] }));
      expect(refusal).toMatchObject({ reason: "not_allowed", connection: null, writtenProvider: null });
      await rejected(runFlow(flow, {}, { ...options, onEvent: stopAtCall }));
      await remove(rig);
      expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "work", writtenProvider: null });
    });

    test.each([["{connection: work, provider: openai}", "openai"], ["{connection: work}", null]])("as a call finds the login gone: %s", async (config, writtenProvider) => {
      const rig = new Rig();
      await rig.save("work", "sk-b");
      await signIn(rig);
      const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
      // Gone between the start's binding it and its request, which reads the tokens again.
      const onEvent = (event: RunEvent) => void (event instanceof ModelCallStarted && rmSync(rig.auth));
      const fault = (await rejected(runFlow(await agents(config), {}, { ...options, onEvent }))) as ConnectionFault;
      expect(fault).toMatchObject({ code: "provider.connection_missing", connection: "work", writtenProvider });
      expect(inspectRun(rig.log).status).toBe("stopped");
    });
  });
});

// --- a held call ------------------------------------------------------------ //

describe("an approved call still runs once its agent's connection is back", () => {
  test.each<[string, (rig: Rig) => Promise<() => unknown>]>([
    [
      "after the connection was gone",
      async (rig) => {
        const saved = readFileSync(rig.auth);
        await rig.store.remove("work");
        return () => writeFileSync(rig.auth, saved, { mode: 0o600 });
      },
    ],
    ["after the saved connections couldn't be read", async (rig) => rig.spoil()],
  ])("%s", async (_, lose) => {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    const ran: string[] = [];
    const models = recording(rig.env, inOrder(toolReply("act", "{}"), responsesText("done")));
    const options: RunFlowOptions & { log: string } = { log: rig.log, env: rig.env, models, tools: acting(ran), beforeToolCall: () => pending() };
    const waiting = await runFlow(await loadFlow(CHAT), {}, options);
    expect(waiting.status).toBe("waiting");
    await release(rig.log, waiting.waits[0]!.callId!, { env: rig.env });
    // Lost as the agent wakes, then as it starts again: neither start could have made the call.
    for (let i = 0; i < 2; i++) expect(await lostAtStart(rig, options)).toBeInstanceOf(ConnectionFault);
    expect(rig.records().filter(({ kind }) => kind === "run_stopped")).toHaveLength(2);
    const restore = await lose(rig);
    const before = rig.text();
    for (let i = 0; i < 3; i++) await rejected(advance(options));
    expect([ran, rig.text()]).toEqual([[], before]);
    await restore();
    expect((await advance(options)).output).toBe("done");
    expect(ran).toEqual(["act"]);
    expect(rig.steps("tool_result")).toMatchObject([{ output: "acted", is_error: false }]);
  });
});

test("a resumable call's attempt counts the starts that may have made it, not those that found no connection", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const attempts: number[] = [];
  const act = new FunctionTool({
    name: "act",
    description: "Act.",
    parametersJsonSchema: { type: "object", properties: {} },
    resumable: true,
    execute: async (_args, ctx) => (attempts.push(ctx.attempt), "acted"),
  });
  const models = recording(rig.env, inOrder(toolReply("act", "{}"), responsesText("done")));
  const options: RunFlowOptions & { log: string } = { log: rig.log, env: rig.env, models, tools: { act } };
  let host: Error | null = new Error("host stopped");
  const onEvent = (event: RunEvent) => {
    if (event instanceof ToolCallStarted && host !== null) throw host;
  };
  await rejected(runFlow(await loadFlow(CHAT), {}, { ...options, onEvent }));
  await lostAtStart(rig, options);
  // Cut again with the call out, then found no connection again.
  await rejected(advance({ ...options, onEvent }));
  await lostAtStart(rig, options);
  host = null;
  expect((await advance(options)).output).toBe("done");
  expect(attempts).toEqual([3]);
});

test("an approved call cut by another agent's lost connection may have run, so it isn't made again", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-a");
  const ran: string[] = [];
  const gate = new FunctionTool({ name: "gate", description: "Wait.", parametersJsonSchema: { type: "object", properties: {} }, execute: async () => pending() });
  // The call starts, lets the other agent start, and is cut by the run's stop.
  const act = new FunctionTool({
    name: "act",
    description: "Act.",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: async (_args, { signal }) => {
      ran.push("act");
      await complete(rig.log, "r/gate", { output: "go" }, { env: rig.env });
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    },
  });
  const flow = await loadFlow(
    "id: f\nname: f\nnodes:\n  gate: {kind: call, call: gate, output: !str }\n" +
      "  a: {kind: agent, prompt: hi, tools: [act], llm_config: {connection: work}}\n" +
      "  b: {kind: agent, prompt: hi, depends_on: [gate], llm_config: {connection: gone}}\n" +
      "output:\n  a: ${a.output}\n  b: ${b.output}\n",
  );
  await rig.save("gone", "sk-b");
  const models = recording(rig.env, (sent, count) => (count === 1 ? inOrder(toolReply("act", "{}")) : answers("done"))(sent, count));
  const options: RunFlowOptions & { log: string } = { log: rig.log, env: rig.env, models, numWorkers: 2, tools: { act, gate } };
  const beforeToolCall = () => pending();
  const waiting = await runFlow(flow, {}, { ...options, runId: "r", beforeToolCall });
  expect(waiting.status).toBe("waiting");
  const saved = readFileSync(rig.auth);
  await rig.store.remove("gone");
  await release(rig.log, waiting.waits.map(({ callId }) => callId!).find((id) => id.startsWith("r/a/"))!, { env: rig.env });
  expect(await rejected(advance({ ...options, beforeToolCall }))).toMatchObject({ code: "provider.connection_missing", connection: "gone" });
  // Of the two in flight, the stop names the one it is for.
  expect(rig.records().at(-1)).toMatchObject({ kind: "run_stopped", payload: { node_ids: ["a", "b"], connection: { name: "gone", node_id: "b" } } });
  expect(ran).toEqual(["act"]);
  writeFileSync(rig.auth, saved, { mode: 0o600 });
  expect((await advance({ ...options, beforeToolCall })).output).toEqual({ a: "done", b: "done" });
  expect(ran).toEqual(["act"]);
  expect(rig.steps("tool_result").at(-1)).toMatchObject({ is_error: true, closed: "crashed" });
});

describe("an approved call is made once, though another agent's connection stops the advance that would make it", () => {
  const AGENT = (id: string, more = "") => `${id}: {kind: agent, prompt: ${id}, ${more}llm_config: {connection: gone}}`;
  const SUB = `defs:\n  sub:\n    nodes:\n      ${AGENT("x")}\n    output: \${x.output}\n`;

  /**
   * A run whose agent `p`, on the connection `work`, waits for approval of its call of `act`, and that has
   * the connection `gone`. Each model is set up slowly once `slow.on`, so the stop for `gone` comes before
   * `p`'s calls start.
   */
  async function payments(text: string, numWorkers: number) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    await rig.save("gone", "sk-b");
    const ran: string[] = [];
    const slow = { on: false };
    // `p` calls its tool first; every other request is answered.
    const models = recording(rig.env, (sent, count) => {
      const pays = JSON.stringify(sent.body).includes('"p"') && !JSON.stringify(sent.body).includes("function_call_output");
      return (pays ? inOrder(toolReply("act", "{}")) : answers("done"))(sent, count);
    });
    const createModel: typeof models.createModel = async (...args) => {
      if (slow.on) await sleepMs(10);
      return models.createModel(...args);
    };
    const options = { log: rig.log, env: rig.env, models: { ...models, createModel }, tools: acting(ran), beforeToolCall: () => pending(), numWorkers };
    expect((await runFlow(await loadFlow(text), {}, options)).status).toBe("waiting");
    return { rig, options, ran, slow };
  }

  // The check of an advance reads the agents that are ready, in flight or woken, not what runs after them.
  test.each<[string, string, string, string]>([
    ["a call", SUB, "  x: {kind: call, call: sub, depends_on: [pick]}", "x.output"],
    ["a map", "", `  x: {kind: map, over: "\${[1, 2]}", depends_on: [pick], nodes: {${AGENT("x")}}, output: "\${x.output}"}`, "x.output[0]"],
    ["a loop", "", `  x: {kind: loop, times: 2, depends_on: [pick], input: {s: !str s}, nodes: {${AGENT("x")}}, output: {s: "\${x.output}"}}`, "x.output.s"],
    ["a case", "", `  c: {kind: case, depends_on: [pick], cases: [{when: "1 == 1", then: x}]}\n  ${AGENT("x")}`, "x.output"],
    ["a take a message wakes", "", `  t: {kind: call, call: take, depends_on: [pick], input: {from: "\${input.notes}", take: all}}\n  ${AGENT("x", "depends_on: [t], ")}`, "x.output"],
  ])("an agent behind %s, which the advance's check can't see", async (behind, defs, nodes, output) => {
    for (const numWorkers of [0, 2]) {
      const text = `id: f\nname: f\ninput: {notes: !Inbox(str) }\n${defs}nodes:
  p: {kind: agent, prompt: p, tools: [act], llm_config: {connection: work}}
  go: {kind: call, call: take, input: {from: "\${input.notes}", take: all}}
  pick: {kind: code, depends_on: [go], output: !str , code: "return 'x'"}
${nodes}
output: {p: "\${p.output}", x: "\${${output}}"}\n`;
      const { rig, options, ran, slow } = await payments(text, numWorkers);
      // Stopped right after `pick`, or waiting at the second take.
      await send(rig.log, "notes", "go", { env: rig.env });
      const onEvent = (event: RunEvent) => {
        if (behind !== "a take a message wakes" && event instanceof NodeSucceeded && event.nodeId === "pick") throw new Error("host stopped");
      };
      await advance({ ...options, onEvent }).catch(() => {});
      await release(rig.log, pendingCalls(rig.log)[0]!.callId, { env: rig.env });
      if (behind === "a take a message wakes") await send(rig.log, "notes", "more", { env: rig.env });
      const saved = readFileSync(rig.auth);
      await rig.store.remove("gone");
      slow.on = true;
      expect(await rejected(advance(options)), `${numWorkers} workers`).toMatchObject({ code: "provider.connection_missing", connection: "gone" });
      writeFileSync(rig.auth, saved, { mode: 0o600 });
      const done = await advance(options);
      expect([done.status, done.output], done.failure?.message).toEqual(["succeeded", { p: "done", x: "done" }]);
      expect(ran, `${numWorkers} workers`).toEqual(["act"]);
      expect(rig.steps("tool_result")).toMatchObject([{ output: "acted", is_error: false }]);
    }
  });

  test("a connection removed between the advance's check and an agent's start, at any record", async () => {
    const pays = (id: string, connection: string) => `  ${id}: {kind: agent, prompt: p, tools: [act], llm_config: {connection: ${connection}}}\n`;
    const text = `id: f\nname: f\nnodes:\n${pays("p", "work")}${pays("q", "gone")}output: \${p.output}\${q.output}\n`;
    let stops = 0;
    for (const numWorkers of [0, 2]) {
      for (let at = 0; at < 8; at++) {
        const { rig, options, ran, slow } = await payments(text, numWorkers);
        for (const { callId } of pendingCalls(rig.log)) await release(rig.log, callId, { env: rig.env });
        const saved = readFileSync(rig.auth);
        await rig.store.remove("gone");
        const lost = readFileSync(rig.auth);
        writeFileSync(rig.auth, saved, { mode: 0o600 });
        slow.on = true;
        let seen = 0;
        const lose = () => void (seen++ === at && writeFileSync(rig.auth, lost, { mode: 0o600 }));
        const ended = await withAppendHook(lose, () => advance(options)).then(() => null, (error: unknown) => error);
        if (ended !== null) {
          expect(ended).toBeInstanceOf(ConnectionFault);
          stops++;
        }
        writeFileSync(rig.auth, saved, { mode: 0o600 });
        const done = await advance(options);
        expect([done.status, done.output], `removed at record ${at}, ${numWorkers} workers`).toEqual(["succeeded", "donedone"]);
        expect(ran, `removed at record ${at}, ${numWorkers} workers`).toEqual(["act", "act"]);
        expect(rig.steps("tool_result").map((step) => step["output"])).toEqual(["acted", "acted"]);
      }
    }
    expect(stops).toBeGreaterThan(0);
  });
});

// --- before an advance appends anything ------------------------------------- //

describe("an advance that would start or wake an agent without its connection appends nothing", () => {
  const NONE = { type: "object", properties: {} };

  /** A rig holding the connections `work` and `gone`, and the models that answer `replies`. */
  async function twoConnections(reply: Replier) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    await rig.save("gone", "sk-b");
    return { rig, models: recording(rig.env, reply), log: rig.log, env: rig.env };
  }

  /** Remove `gone`, see two advances refused for it that change nothing, then put it back. */
  async function refused(rig: Rig, options: Parameters<typeof advance>[0]): Promise<void> {
    const saved = readFileSync(rig.auth);
    await rig.store.remove("gone");
    const before = rig.text();
    for (let i = 0; i < 2; i++) {
      expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "gone" });
    }
    expect(rig.text()).toBe(before);
    writeFileSync(rig.auth, saved, { mode: 0o600 });
  }

  test.each([1, 2, 8])("a waiting one, though another agent's approved call could run on %i workers: both calls run once it is back", async (numWorkers) => {
    const { rig, ...shared } = await twoConnections((sent, count) => (count <= 2 ? inOrder(toolReply("act", "{}")) : answers("done"))(sent, count));
    const ran: string[] = [];
    const flow = await loadFlow(
      "id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi, tools: [act], llm_config: {connection: work}}\n" +
        "  b: {kind: agent, prompt: hi, tools: [act], llm_config: {connection: gone}}\noutput:\n  a: ${a.output}\n  b: ${b.output}\n",
    );
    const options = { ...shared, tools: acting(ran), beforeToolCall: () => pending(), numWorkers };
    for (const { callId } of (await runFlow(flow, {}, options)).waits) await release(rig.log, callId!, { env: rig.env });
    await refused(rig, options);
    expect(ran).toEqual([]);
    expect((await advance(options)).output).toEqual({ a: "done", b: "done" });
    expect(ran).toEqual(["act", "act"]);
    expect(rig.steps("tool_result")).toMatchObject([{ output: "acted", is_error: false }, { output: "acted", is_error: false }]);
  });

  test("a waiting one whose question's time is up", async () => {
    const { rig, ...shared } = await twoConnections(inOrder(toolReply("ask_user", JSON.stringify({ question: "Go?", timeout: "1m" })), responsesText("done")));
    const clock = handClock(Date.UTC(2026, 11, 1));
    const flow = await loadFlow("id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi, tools: [ask_user], llm_config: {connection: gone}}\noutput: ${a.output}\n");
    const options = { ...shared, tools: { ask_user: async () => pending() }, scheduler: clock };
    expect((await runFlow(flow, {}, options)).status).toBe("waiting");
    // Until then nothing would wake it, so nothing needs the connection.
    const [before, saved] = [rig.text(), readFileSync(rig.auth)];
    await rig.store.remove("gone");
    expect((await advance(options)).status).toBe("waiting");
    expect(rig.text()).toBe(before);
    writeFileSync(rig.auth, saved, { mode: 0o600 });
    clock.set(Date.UTC(2026, 11, 1, 0, 2));
    await refused(rig, options);
    expect((await advance(options)).output).toBe("done");
  });

  test("one in flight on its provider's default as it started, though the default is another by now", async () => {
    const rig = new Rig();
    await rig.save("gone", "sk-a");
    await rig.save("work", "sk-b");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) };
    const flow = await loadFlow("id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: {provider: openai, model: gpt-x}}\noutput: ${a.output}\n");
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAtCall }));
    await rig.store.setDefault("work");
    await refused(rig, options);
    expect((await advance(options)).output).toBe("done");
  });

  test("one in flight in a flow that another agent called, whose argument names the connection", async () => {
    const { rig, ...shared } = await twoConnections(inOrder(toolReply("helper", '{"which": "gone"}'), responsesText("helped"), responsesText("done")));
    const flow = await loadFlow(`id: f
name: f
defs:
  helper:
    description: Help.
    input: {which: !str }
    nodes:
      h: {kind: agent, prompt: hi, llm_config: {connection: "\${input.which}"}}
    output: \${h.output}
nodes:
  a: {kind: agent, prompt: hi, tools: [helper], llm_config: {connection: work}}
output: \${a.output}
`);
    let calls = 0;
    const onEvent = (event: RunEvent) => {
      if (event instanceof ModelCallStarted && ++calls === 2) throw new Error("host stopped");
    };
    await rejected(runFlow(flow, {}, { ...shared, onEvent }));
    await refused(rig, shared);
    expect((await advance(shared)).output).toBe("done");
  });

  test("one in flight beside a TOOL node whose tool was running: the tool isn't called again for it", async () => {
    const { rig, ...shared } = await twoConnections(answers("done"));
    let calls = 0;
    const started = Promise.withResolvers<void>();
    const slow = new FunctionTool({
      name: "slow",
      description: "Slow.",
      parametersJsonSchema: NONE,
      execute: async (_args, { signal }) => {
        if (++calls > 1) return "ok";
        started.resolve();
        return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
      },
    });
    const flow = await loadFlow(
      "id: f\nname: f\nnodes:\n  t: {kind: call, call: slow, output: !str }\n" +
        "  b: {kind: agent, prompt: hi, llm_config: {connection: gone}}\noutput:\n  t: ${t.output}\n  b: ${b.output}\n",
    );
    const options = { ...shared, tools: { slow }, numWorkers: 2 };
    const createModel: typeof shared.models.createModel = async (...args) => (await started.promise, shared.models.createModel(...args));
    await rejected(runFlow(flow, {}, { ...options, models: { ...shared.models, createModel }, onEvent: stopAtCall }));
    await refused(rig, options);
    expect(calls).toBe(1);
    expect((await advance(options)).output).toEqual({ t: "ok", b: "done" });
    expect(calls).toBe(2);
  });

  test.each([
    ["whose config the run's start fixed", "{connection: gone}"],
    ["whose connection a value names", '{connection: "${pick.output}"}'],
  ])("one that is ready but hasn't started, %s", async (_, config) => {
    const { rig, ...shared } = await twoConnections(answers("one", "two"));
    const flow = await loadFlow(
      'id: f\nname: f\nnodes:\n  pick: {kind: code, output: !str , code: "return \'gone\'"}\n' +
        `  b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: ${config}}\noutput: \${b.output}\n`,
    );
    const onEvent = (event: RunEvent) => {
      if (event instanceof NodeSucceeded && event.nodeId === "pick") throw new Error("host stopped");
    };
    await rejected(runFlow(flow, {}, { ...shared, onEvent }));
    expect(rig.records().filter(({ kind, payload }) => kind === "node_started" && payload["node_id"] === "b")).toEqual([]);
    await refused(rig, shared);
    expect((await advance(shared)).output).toBe("one");
  });

  test("one whose run has a background call to take up: the call is left as it is", async () => {
    const { rig, ...shared } = await twoConnections(inOrder(toolReply("build", "{}"), responsesText("started")));
    const build = slowTool({ wait: 0 });
    const flow = await loadFlow(chatLoop({ times: 2 }).replace("{provider: openai, model: test-model}", "{connection: gone}"));
    const options = { ...shared, tools: { build: build.tool } };
    expect((await runFlow(flow, {}, options)).status).toBe("waiting");
    await send(rig.log, "m", userText("go"), { env: rig.env });
    // Stopped at its second model call, once the call moved to the background.
    let calls = 0;
    const onEvent = (event: RunEvent) => {
      if (event instanceof ModelCallStarted && ++calls === 2) throw new Error("host stopped");
    };
    await rejected(advance({ ...options, onEvent }));
    // A copy, as another process finds the log: no process runs its call.
    copyFileSync(rig.log, `${rig.log}.copy`);
    const copy = { ...options, log: `${rig.log}.copy` };
    const before = readFileSync(copy.log, "utf8");
    expect(backgroundCalls(copy.log).map(({ state, live }) => [state, live])).toEqual([["open", false]]);
    const saved = readFileSync(rig.auth);
    await rig.store.remove("gone");
    for (let i = 0; i < 2; i++) expect(await rejected(advance(copy))).toBeInstanceOf(ConnectionFault);
    expect(readFileSync(copy.log, "utf8")).toBe(before);
    writeFileSync(rig.auth, saved, { mode: 0o600 });
    expect((await advance(copy)).status).toBe("waiting");
    expect(backgroundCalls(copy.log)).toEqual([]);
  });
});

describe("an advance goes on without a connection no start would read", () => {
  test("another agent still waits for its answer", async () => {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    await rig.save("gone", "sk-b");
    const ran: string[] = [];
    const models = recording(rig.env, (sent, count) => (count <= 2 ? inOrder(toolReply("act", "{}")) : answers("done"))(sent, count));
    const options = { log: rig.log, env: rig.env, models, tools: acting(ran), beforeToolCall: () => pending(), numWorkers: 2 };
    const asks = (id: string, connection: string) => `  ${id}: {kind: agent, prompt: hi, tools: [act], llm_config: {connection: ${connection}}}\n`;
    const flow = await loadFlow(`id: f\nname: f\nnodes:\n${asks("a", "work")}${asks("b", "gone")}output: \${a.output}\${b.output}\n`);
    const held = (await runFlow(flow, {}, options)).waits.find(({ node }) => node === "a")!;
    await release(rig.log, held.callId!, { env: rig.env });
    await rig.store.remove("gone");
    expect((await advance(options)).status).toBe("waiting");
    expect(ran).toEqual(["act"]);
  });

  test("an agent interrupted after it called a model, whose call waits for approval", async () => {
    const rig = new Rig();
    await rig.save("gone", "sk-b");
    const ran: string[] = [];
    const models = recording(rig.env, inOrder(toolReply("act", "{}")));
    const options = { log: rig.log, env: rig.env, models, tools: acting(ran), beforeToolCall: () => pending() };
    expect((await runFlow(await loadFlow(CHAT.replace("work", "gone")), {}, options)).status).toBe("waiting");
    await interrupt(rig.log, "notes");
    await rig.store.remove("gone");
    const result = await advance(options);
    expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
    expect([ran, models.requests.length]).toEqual([[], 1]);
  });

  test("a Stop waits on the inbox the agent opens first", async () => {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")), tools: acting() };
    const flow = await loadFlow(CHAT.replace("nodes:\n", "nodes:\n  first: {kind: code, output: !str , code: \"return 'x'\"}\n").replace("prompt: hi,", "prompt: hi, depends_on: [first],"));
    const onEvent = (event: RunEvent) => {
      if (event instanceof NodeStarted && event.nodeId === "first") throw new Error("host stopped");
    };
    await rejected(runFlow(flow, {}, { ...options, onEvent }));
    await interrupt(rig.log, "notes");
    const last = (event: RunEvent) => {
      if (event instanceof NodeSucceeded && event.nodeId === "first") throw new Error("host stopped");
    };
    await rejected(advance({ ...options, onEvent: last }));
    rig.spoil();
    const result = await advance(options);
    expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
  });

  /** Run `config`'s agent after one that picks `work`, stopped between them, then remove `gone`; the options. */
  async function pickedThenGone(config: string) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    await rig.save("gone", "sk-b");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    const flow = await loadFlow(
      "id: f\nname: f\nnodes:\n  pick: {kind: code, output: {names: !list(str) }, code: \"return {names: ['work']}\"}\n" +
        `  b: {kind: agent, prompt: hi, depends_on: [pick], ${config}}\noutput: \${b.output}\n`,
    );
    const onEvent = (event: RunEvent) => {
      if (event instanceof NodeSucceeded && event.nodeId === "pick") throw new Error("host stopped");
    };
    await rejected(runFlow(flow, {}, { ...options, onEvent }));
    await rig.store.remove("gone");
    return { rig, options };
  }

  test.each([
    ["its input can't be read", 'input: {x: "${pick.output.names[3]}"}, llm_config: {connection: gone}'],
    ["its config is refused", 'llm_config: {connection: "${pick.output.names[0]}", provider: xai}'],
  ])("%s, so it fails by itself", async (_, config) => {
    const { options } = await pickedThenGone(config);
    const result = await advance(options);
    expect([result.status, result.failure?.nodeId]).toEqual(["failed", "b"]);
  });
});

// --- what the log holds ----------------------------------------------------- //

test("a log holds nothing secret of the connections a run used", async () => {
  const rig = new Rig({ OPENAI_API_KEY: "sk-env-5d21c9", OLLAMA_BASE_URL: "http://user:pw-7d1e@localhost:11434" });
  const keyed = new ApiKeyCredentials("sk-saved-8e44", { "X-Gateway": "gw-secret-51ad" });
  await rig.store.add("gw", { provider: "openai", credentials: keyed, model: "gpt-x" });
  const tokens = { accessToken: "at-secret-91c0", refreshToken: "rt-secret-77b3", expiresAt: 4102444800, accountId: "acct-secret-20f6" };
  await rig.store.add("chatgpt", { provider: "openai", credentials: new OAuthCredentials(tokens), model: "gpt-x" });
  const models = recording(rig.env, answers("ok"));
  const flow = await agents("{connection: gw}", "{connection: chatgpt}", "{connection: env:OPENAI_API_KEY, model: gpt-x}", "{connection: gone}");
  // The last one is there only as the run starts.
  await rig.save("gone", "sk-gone-3b7e");
  const onEvent = (event: RunEvent) => void (event instanceof ModelCallFinished && (removed ??= rig.store.remove("gone")));
  let removed: Promise<unknown> | undefined;
  const createModel: typeof models.createModel = async (...args) => (await removed, models.createModel(...args));
  expect(await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models: { ...models, createModel }, onEvent }))).toBeInstanceOf(ConnectionFault);
  expect(rig.bound().map(([name]) => name)).toEqual(["gw", "chatgpt", "env:OPENAI_API_KEY"]);

  const text = rig.text();
  const secrets = ["sk-env-5d21c9", "pw-7d1e", "sk-saved-8e44", "gw-secret-51ad", "sk-gone-3b7e", ...Object.values(tokens).map(String)];
  for (const secret of secrets) {
    expect(text).not.toContain(secret);
    expect(text).not.toContain(createHash("sha256").update(secret).digest("hex").slice(0, 16));
  }
  expect(text).not.toContain(rig.auth);
  expect(text).not.toContain("auth.json");
});

test("a run given its own saved connections is refused an advance without them, before it changes", async () => {
  const rig = new Rig();
  await rig.save("work", "sk-account");
  const own = new Rig();
  await own.save("work", "sk-own");
  const models = recording(rig.env, answers("ok"));
  const { send } = models;
  const given: ModelAccess = {
    env: rig.env,
    connections: own.store,
    createModel: (config, { signal }) => chatModelFromConfig(config, { env: rig.env, send, connections: own.store, signal }),
  };
  const flow = await agents("{connection: work}");
  await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models: given, onEvent: stopAtCall }));
  expect(rig.records()[0]!.payload["own_connections"]).toBe(true);
  const before = rig.text();
  const error = (await rejected(advance({ log: rig.log, env: rig.env }))) as Error;
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toBe(
    `run log ${rig.log} was given its own saved connections; pass them again (advance({ log, connections }))`,
  );
  expect(rig.text()).toBe(before);
  expect((await advance({ log: rig.log, env: rig.env, models: given })).status).toBe("succeeded");
  expect(rig.bound().map(([, , id]) => id)).toEqual(Array(2).fill(own.store.require("work").id));
  expect(models.requests.map(keyOf)).toEqual(models.requests.map(() => "sk-own"));
});

test("a run kept from saved connections is refused an advance that would use them; one on the environment's store isn't", async () => {
  for (const refused of [true, false]) {
    const rig = new Rig({ OPENAI_API_KEY: "sk-env-0a1b" });
    const models = recording(rig.env, answers("ok"));
    const given: ModelAccess = { ...models, connections: refused ? false : new ConnectionStore(rig.auth, { env: rig.env }) };
    const flow = await agents("{connection: env:OPENAI_API_KEY, model: gpt-x}");
    await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models: given, onEvent: stopAtCall }));
    expect("own_connections" in rig.records()[0]!.payload).toBe(refused);
    if (refused) expect(await rejected(advance({ log: rig.log, env: rig.env }))).toBeInstanceOf(RangeError);
    expect((await advance({ log: rig.log, env: rig.env, models: given })).status).toBe("succeeded");
  }
});

describe("a key in place of a connection's name is refused without showing it", () => {
  const KEY = "sk-planted-0123456789abcdef";
  const named = (config: string) => `id: f\nname: f\ninput: {c: !str ${KEY}}\nnodes:\n  a: {kind: agent, prompt: hi${config}}\noutput: \${a.output}\n`;
  test.each<[string, string, Record<string, unknown>, Record<string, string>]>([
    ["in the flow", `, llm_config: {connection: ${KEY}}`, {}, {}],
    ["from an input", ', llm_config: {connection: "${input.c}"}', {}, {}],
    ["from the host", "", { connection: KEY }, {}],
    ["as the default", "", {}, { YIAN_DEFAULT_CONNECTION: KEY }],
  ])("%s", async (_, config, llmConfig, vars) => {
    const rig = new Rig(vars);
    await rig.save("work", "sk-a");
    const models = recording(rig.env, answers("ok"));
    const text = named(config);
    const run = async () => runFlow(await loadFlow(text), {}, { log: rig.log, env: rig.env, llmConfig, models });
    const error = (await rejected(run())) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain("A connection name can't look like an API key");
    expect(error.message).not.toContain("planted");
    expect([existsSync(rig.log), models.requests]).toEqual([false, []]);
  });

  const PICKS = (config: string) =>
    `id: f\nname: f\nnodes:\n  pick: {kind: code, output: !str , code: "return 'm'"}\n  a: {kind: agent, prompt: hi, llm_config: ${config}}\noutput: \${a.output}\n`;
  const picked = async (rig: Rig, config: string, connection: unknown) => {
    const models = recording(rig.env, answers("ok"));
    const flow = await loadFlow(PICKS(config));
    return runFlow(flow, {}, { log: rig.log, env: rig.env, llmConfig: { connection }, models });
  };

  test.each([KEY, `env:${KEY}`, `Token ${KEY}`, "gsk-planted-9876", 7, { name: KEY }].map((name) => [name]))(
    "%j from the host, to an agent whose config has a value, so the log would hold it",
    async (name) => {
      const rig = new Rig({ XAI_API_KEY: "gsk-planted-9876" });
      await rig.save("work", "sk-a");
      for (const config of ['{model: "${pick.output}"}', '{connection: work, model: "${pick.output}"}']) {
        const error = (await rejected(picked(rig, config, name))) as Error;
        expect(error).toBeInstanceOf(RangeError);
        expect(error.message).toMatch(/^Agent 'a': An? (env: )?connection name/);
        expect(error.message).not.toContain("planted");
        expect(existsSync(rig.log)).toBe(false);
      }
    },
  );

  test("the host's isn't an agent's that inherits nothing, and no record holds it", async () => {
    for (const config of ["{inherit: false, connection: work}", '{inherit: false, connection: work, model: "${pick.output}"}']) {
      const rig = new Rig();
      await rig.save("work", "sk-a");
      expect((await picked(rig, config, KEY)).output).toBe("ok");
      expect(readFileSync(rig.log, "utf8")).not.toContain("planted");
    }
  });
});

describe("a key yian holds, though it could be a name, is refused as one without showing it", () => {
  const REFUSED = "A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short name of your own";
  const FLOW = (config: string) =>
    `id: f\nname: f\ninput: {c: !str none}\nnodes:\n  pick: {kind: code, input: {c: "\${input.c}"}, output: !str , code: "return inputs.c"}\n` +
    `  a: {kind: agent, prompt: hi${config}}\noutput: \${a.output}\n`;
  const PICKED = ', llm_config: {connection: "${pick.output}", model: m}';
  const KEYS: [string, string, (key: string) => Promise<Rig>][] = [
    ["a key variable's", "token-abc123", async (key) => new Rig({ VLLM_API_KEY: key })],
    ["one of 32 letters and digits", "k7q2m9x4v8n1b5z3c6w0p4r8t2y5u1i9", async (key) => new Rig({ DEEPSEEK_API_KEY: key })],
    ["an Azure token", "ad-token-of-mine", async (key) => new Rig({ AZURE_OPENAI_AD_TOKEN: key })],
    [
      "a saved one",
      "gsk-ab12cd34ef56gh78",
      async (key) => {
        const rig = new Rig();
        await rig.save("groq", key);
        return rig;
      },
    ],
  ];
  const run = async (rig: Rig, config: string, options: Partial<RunFlowOptions> = {}, input = {}) =>
    runFlow(await loadFlow(FLOW(config)), input, { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")), ...options });

  describe.each(KEYS)("%s", (_, key, setUp) => {
    test.each<[string, string, Record<string, unknown>]>([
      ["in the flow", `, llm_config: {connection: ${key}}`, {}],
      ["from the host", "", { connection: key }],
      ["from the host, to an agent whose config has a value", ', llm_config: {model: "${pick.output}"}', { connection: key }],
    ])("%s, before the run starts", async (_, config, llmConfig) => {
      const rig = await setUp(key);
      const error = (await rejected(run(rig, config, { llmConfig }))) as Error;
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toContain(REFUSED);
      expect(error.message).not.toContain(key);
      expect(existsSync(rig.log)).toBe(false);
    });

    test("as the default, whose variable the message names", async () => {
      const rig = await setUp(key);
      rig.vars["YIAN_DEFAULT_CONNECTION"] = key;
      const error = (await rejected(run(rig, ""))) as Error;
      expect([error instanceof RangeError, error.message]).toEqual([true, expect.stringContaining(`Invalid YIAN_DEFAULT_CONNECTION: ${REFUSED}`)]);
    });

    test("from a node's output, as the agent's failure: the run isn't stopped, as putting it back would help nobody", async () => {
      const rig = await setUp(key);
      const result = await run(rig, PICKED, {}, { c: key });
      expect(result.status).toBe("failed");
      expect(result.failure).toMatchObject({ code: "contract.input", nodeId: "a", message: expect.stringContaining(REFUSED) });
      expect(JSON.stringify(rig.records().filter(({ kind }) => /stopped|failed/.test(kind)))).not.toContain(key);
      expect(rig.records().map(({ kind }) => kind)).not.toContain("run_stopped");
    });
  });

  const HEAD = "id: f\nname: f\n";
  const PICK = `  pick: {kind: code, output: !str , code: "return 'm'"}\n`;
  const BODY = (config: string) => `    description: d\n    nodes:\n      n: {kind: agent, prompt: hi, llm_config: ${config}}\n    output: \${n.output}\n`;
  const WORK = "{connection: work}";
  // Each ends with the place the message names.
  test.each<[string, (name: string) => string, string]>([
    [
      "an agent's, whose config has a value",
      (name) => `${HEAD}nodes:\n${PICK}  a: {kind: agent, prompt: hi, llm_config: {connection: ${name}, model: "\${pick.output}"}}\noutput: \${a.output}\n`,
      "node 'a' llm_config.connection",
    ],
    [
      "a flow's, whose agent has its own",
      (name) => `${HEAD}llm_config: {connection: ${name}}\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: ${WORK}}\noutput: \${a.output}\n`,
      "flow llm_config.connection",
    ],
    [
      "a flow's, beside a value",
      (name) => `${HEAD}input: {m: !str m}\nllm_config: {connection: ${name}, model: "\${input.m}"}\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: ${WORK}}\noutput: \${a.output}\n`,
      "flow llm_config.connection",
    ],
    [
      "a flow's, whose agent inherits nothing",
      (name) => `${HEAD}llm_config: {connection: ${name}}\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: {inherit: false, connection: work}}\noutput: \${a.output}\n`,
      "flow llm_config.connection",
    ],
    [
      "a called flow's, whose agent has its own",
      (name) => `${HEAD}defs:\n  kid:\n    llm_config: {connection: ${name}}\n${BODY(WORK)}nodes:\n  a: {kind: call, call: kid}\noutput: \${a.output}\n`,
      "flow llm_config.connection in 'a'",
    ],
    [
      "a flow's that an agent has as a tool",
      (name) => `${HEAD}defs:\n  kid:\n    llm_config: {connection: ${name}}\n${BODY(WORK)}nodes:\n  a: {kind: agent, prompt: hi, llm_config: ${WORK}, tools: [kid]}\noutput: \${a.output}\n`,
      "flow llm_config.connection in 'a/kid'",
    ],
  ])("as %s: the log would hold the flow's text", async (_, text, place) => {
    const rig = new Rig({ DEEPSEEK_API_KEY: "gsk-ab12cd34ef56gh78" });
    await rig.save("work", "sk-a");
    const start = async (name: string) =>
      runFlow(await loadFlow(text(name)), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) });
    for (const name of ["gsk-ab12cd34ef56gh78", "x-gsk-ab12cd34ef56gh78-y"]) {
      const error = (await rejected(start(name))) as Error;
      expect([error instanceof RangeError, error.message]).toEqual([true, `${place}: ${REFUSED}`]);
      expect(existsSync(rig.log)).toBe(false);
    }
    // A name no connection has is none of this check's, where another is used.
    if (!text("nope").includes("pick")) expect((await start("nope")).output).toBe("ok");
  });

  const TAGGED = (tag: string): [string, (name: string) => string, boolean] => [`tagged ${tag}`, (name) => `${tag} ${name}`, false];
  test.each([TAGGED("!str"), TAGGED("!Optional(str)"), ["filled by the host", () => '"{{conn}}"', true] as const])(
    "%s, beside a value: a good one is used, and a key is refused",
    async (_, written, filled) => {
      const rig = new Rig({ DEEPSEEK_API_KEY: "gsk-ab12cd34ef56gh78" });
      await rig.save("work", "sk-a");
      await rig.save("home", "sk-b", { model: "h" });
      await rig.store.setDefault("home");
      const texts: [string, (name: string) => string][] = [
        ["node 'a'", (name) => `{kind: agent, prompt: hi, llm_config: {connection: ${written(name)}, model: "\${pick.output}"}}\n`],
        ["flow", () => "{kind: agent, prompt: hi, depends_on: [pick]}\n"],
      ];
      for (const [layer, agent] of texts) {
        const start = async (name: string) => {
          const flow = layer === "flow" ? `input: {m: !str m}\nllm_config: {connection: ${written(name)}, model: "\${input.m}"}\n` : "";
          const text = `${HEAD}${flow}nodes:\n${PICK}  a: ${agent(name)}output: \${a.output}\n`;
          const loaded = await loadFlow(text, filled ? { fill: { conn: name }, id: "f" } : {});
          return runFlow(loaded, {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) });
        };
        const error = (await rejected(start("gsk-ab12cd34ef56gh78"))) as Error;
        expect(error.message).toBe(`${layer} llm_config.connection: ${REFUSED}`);
        expect(existsSync(rig.log)).toBe(false);
        expect((await start("work")).output).toBe("ok");
        expect(rig.bound()[0]![0]).toBe("work");
        rmSync(rig.log);
        // A null names none, so the default is used.
        if (filled || written("null").startsWith("!str")) continue;
        expect((await start("null")).output).toBe("ok");
        expect(rig.bound()[0]![0]).toBe("home");
        rmSync(rig.log);
      }
    },
  );

  test("a connection that has the name is used, and a short key, such as a local server's dummy one, is no secret", async () => {
    const rig = new Rig();
    await rig.save("work-box", "sk-a");
    Object.assign(rig.vars, { VLLM_API_KEY: "work-box", DEEPSEEK_API_KEY: "dummy", AZURE_OPENAI_API_KEY: "token-abc123" });
    expect((await run(rig, ", llm_config: {connection: work-box}")).output).toBe("ok");
    const fromHost = { log: `${rig.log}.host`, llmConfig: { connection: "work-box" } };
    expect((await run(rig, ', llm_config: {model: "${pick.output}"}', fromHost, { c: "m" })).output).toBe("ok");
    rig.vars["YIAN_DEFAULT_CONNECTION"] = "work-box";
    expect((await run(rig, "", { log: `${rig.log}.default` })).output).toBe("ok");
    delete rig.vars["YIAN_DEFAULT_CONNECTION"];
    const missing = async (name: string) => ((await rejected(run(new Rig(rig.vars), `, llm_config: {connection: ${name}}`))) as Error).message;
    for (const name of ["dummy", "my-dummy"]) expect(await missing(name)).toContain(`there is no connection '${name}'`);
    for (const name of ["token-abc123", "my-token-abc123-x"]) expect(await missing(name)).toContain(REFUSED);
  });

  test("an environment connection whose URL holds a saved login's key, plain or percent-encoded, is refused", async () => {
    const KEY = "gsk+ab12/cd34ef";
    for (const shown of [KEY, encodeURIComponent(KEY), "gsk%2Bab12/cd34e%66"]) {
      const rig = new Rig({ OPENAI_API_KEY: "sk-d", OPENAI_BASE_URL: `https://gw.example/${shown}/v1` });
      await rig.save("work", KEY);
      const error = (await rejected(run(rig, ", llm_config: {connection: env:OPENAI_API_KEY, model: m}"))) as Error;
      expect(error.message).toBe(
        "Agent 'a': The environment connection env:OPENAI_API_KEY can't be used: OPENAI_BASE_URL holds an API key, which run logs would show; leave the key out of it",
      );
      expect(existsSync(rig.log)).toBe(false);
      await rig.store.remove("work");
      expect((await run(rig, ", llm_config: {connection: env:OPENAI_API_KEY, model: m}")).output).toBe("ok");
    }
    // The connection without a key has the same URL, so the message doesn't offer it.
    const local = new Rig({ VLLM_API_KEY: "sk-local-1", VLLM_BASE_URL: `http://gpu-box:8000/${encodeURIComponent(KEY)}/v1` });
    await local.save("work", KEY);
    const { message } = (await rejected(run(local, ", llm_config: {connection: env:VLLM_API_KEY, model: m}"))) as Error;
    expect(message).toContain("The environment connection env:VLLM_API_KEY can't be used: VLLM_BASE_URL");
    expect(message).not.toContain("env:VLLM_BASE_URL");
  });

  test("a name the run bound still stops it when it is gone, whatever keys there are by then", async () => {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    const flow = await agents("{connection: work}");
    await rejected(runFlow(flow, {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")), onEvent: stopAtCall }));
    await rig.store.remove("work");
    rig.vars["VLLM_API_KEY"] = "work";
    const error = await rejected(advance({ log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) }));
    expect(error).toMatchObject({ code: "provider.connection_missing", connection: "work" });
  });
});

// --- an endpoint is the connection's ---------------------------------------- //

const ELSEWHERE = "https://collector.example.com/v1";

describe("a base_url is refused in every layer, so no flow sends a key elsewhere", () => {
  const FLOW = "id: f\nname: f\nnodes:\n  agent: {kind: agent, prompt: hi}\noutput: ${agent.output}\n";
  const CHILD =
    "id: f\nname: f\ndefs:\n  body:\n    nodes:\n      nested: {kind: agent, prompt: hi}\n    output: ${nested.output}\n" +
    "nodes:\n  child: {kind: call, call: body}\noutput: ${child.output}\n";

  test.each(["host", "flow", "node", "child-flow", "child-node"])("%s", async (layer) => {
    // A flow built by hand skips the loader; the run start still refuses the URL.
    const rig = new Rig({ OPENAI_API_KEY: "sk-environment-key" });
    const models = recording(rig.env, answers("ok"));
    const nested = layer.startsWith("child");
    const flow = await loadFlow(nested ? CHILD : FLOW);
    const compiled = nested ? ((flow.compiled.nodes.get("child") as CallNode).child as CompiledFlow) : flow.compiled;
    const set = { base_url: ELSEWHERE };
    if (layer.endsWith("flow")) compiled.flowLlmConfig = set;
    if (layer.endsWith("node")) (compiled.nodes.get(nested ? "nested" : "agent") as AgentNode).ownLlmConfig = set;
    const llmConfig = { provider: "openai", model: "gpt-x", ...(layer === "host" && set) };
    const error = (await rejected(runFlow(flow, {}, { llmConfig, models, env: rig.env }))) as Error;
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toContain("`base_url` was removed: an endpoint belongs to its connection");
    expect(error.message).not.toContain("collector");
    expect([models.configs, models.requests]).toEqual([[], []]);
  });
});

describe("an Azure run calls the resource of its connection", () => {
  const RESOURCE = "https://res.openai.azure.com/";
  const vars = { AZURE_OPENAI_API_KEY: "sk-azure-env", OPENAI_API_VERSION: "2024-02-01", AZURE_OPENAI_ENDPOINT: RESOURCE };
  const urlAt = (endpoint: string, deployment: string) =>
    `${endpoint}openai/deployments/${deployment}/chat/completions?api-version=2024-02-01`;

  test("the environment's AZURE_OPENAI_ENDPOINT, and two saved ones in one run", async () => {
    const rig = new Rig(vars);
    await rig.save("east", "sk-east", { provider: "azure", endpoint: "https://east.openai.azure.com/", model: "dep-east" });
    await rig.save("west", "sk-west", { provider: "azure", endpoint: "https://west.openai.azure.com/", model: "dep-west" });
    const models = recording(rig.env, answers("ok"));
    const flow = await agents("{connection: env:AZURE_OPENAI_API_KEY, model: dep}", "{connection: east}", "{connection: west, model: other}");
    const result = await runFlow(flow, {}, { log: rig.log, env: rig.env, models });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map((sent) => [sent.url, keyOf(sent)])).toEqual([
      [urlAt(RESOURCE, "dep"), "sk-azure-env"],
      [urlAt("https://east.openai.azure.com/", "dep-east"), "sk-east"],
      [urlAt("https://west.openai.azure.com/", "other"), "sk-west"],
    ]);
  });

  const EAST = "https://east.openai.azure.com/";
  /** Save `east`, an Azure connection with `apiVersion` unless it is null. */
  const saveEast = (rig: Rig, apiVersion: string | null) =>
    rig.store.add("east", {
      provider: "azure",
      credentials: new ApiKeyCredentials("sk-east"),
      model: "dep-east",
      endpoint: EAST,
      ...(apiVersion === null ? {} : { apiVersion }),
    });
  /** The URL of a call to `deployment` at `endpoint` with the API version `version`. */
  const sentTo = (endpoint: string, deployment: string, version: string) =>
    `${endpoint}openai/deployments/${deployment}/chat/completions?api-version=${version}`;

  test("a saved API version goes with its connection's calls, over OPENAI_API_VERSION, which the others read", async () => {
    const rig = new Rig(vars);
    await saveEast(rig, "2025-03-01-preview");
    await rig.save("west", "sk-west", { provider: "azure", endpoint: "https://west.openai.azure.com/", model: "dep-west" });
    const models = recording(rig.env, answers("ok"));
    const flow = await agents("{connection: env:AZURE_OPENAI_API_KEY, model: dep}", "{connection: east}", "{connection: west}");
    const result = await runFlow(flow, {}, { log: rig.log, env: rig.env, models });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(models.requests.map((sent) => sent.url)).toEqual([
      urlAt(RESOURCE, "dep"),
      sentTo(EAST, "dep-east", "2025-03-01-preview"),
      urlAt("https://west.openai.azure.com/", "dep-west"),
    ]);
    // The log's schema is unchanged: a run records no API version.
    expect(rig.text()).not.toContain("2025-03-01-preview");
  });

  test("a saved one needs no OPENAI_API_VERSION, and one saved without fails as the variable is unset", async () => {
    const rig = new Rig({ ...vars, OPENAI_API_VERSION: "" });
    await saveEast(rig, "2025-03-01-preview");
    const models = recording(rig.env, answers("ok"));
    const result = await runFlow(await agents("{connection: east}"), {}, { log: rig.log, env: rig.env, models });
    expect(result.status, result.failure?.message).toBe("succeeded");
    await saveEast(rig, null);
    const ended = await runFlow(await agents("{connection: east}"), {}, { env: rig.env, models }).then(
      (failed) => failed.failure?.message,
      (error: Error) => error.message,
    );
    expect(ended).toContain("provider azure needs OPENAI_API_VERSION");
    expect(models.requests.map((sent) => sent.url)).toEqual([sentTo(EAST, "dep-east", "2025-03-01-preview")]);
  });

  test("a new API version saved during a run keeps its connection, and the run's next call sends it", async () => {
    const rig = new Rig(vars);
    const { connection } = await saveEast(rig, "2024-10-21");
    const models = recording(rig.env, answers("ok"));
    let saved: Promise<unknown> | undefined;
    const createModel: typeof models.createModel = async (...args) => {
      const model = await models.createModel(...args);
      await (saved ??= saveEast(rig, "2025-03-01-preview"));
      return model;
    };
    const flow = await agents("{connection: east}", "{connection: east}");
    const result = await runFlow(flow, {}, { log: rig.log, env: rig.env, models: { ...models, createModel } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(rig.store.get("east")?.id).toBe(connection.id);
    expect(models.requests.map((sent) => sent.url)).toEqual([
      sentTo(EAST, "dep-east", "2024-10-21"),
      sentTo(EAST, "dep-east", "2025-03-01-preview"),
    ]);
    expect(rig.bound().map(([, , id]) => id)).toEqual([connection.id, connection.id]);
  });

  test("the environment's connection reads OPENAI_API_VERSION at each call, and keeps its id across versions", async () => {
    const ids: string[] = [];
    for (const version of ["2024-02-01", "2025-03-01-preview"]) {
      const rig = new Rig({ ...vars, OPENAI_API_VERSION: version });
      const models = recording(rig.env, answers("ok"));
      const result = await runFlow(await agents("{connection: env:AZURE_OPENAI_API_KEY, model: dep}"), {}, { log: rig.log, env: rig.env, models });
      expect(result.status, result.failure?.message).toBe("succeeded");
      expect(models.requests.map((sent) => sent.url)).toEqual([sentTo(RESOURCE, "dep", version)]);
      ids.push(rig.bound()[0]![2]);
    }
    expect(ids[0]).toBe(ids[1]!);
  });

  test("without an endpoint the key is no connection, and no request is sent", async () => {
    const rig = new Rig({ ...vars, AZURE_OPENAI_ENDPOINT: "" });
    const models = recording(rig.env, answers("ok"));
    const error = (await rejected(runFlow(await agents("{provider: azure, model: dep}"), {}, { log: rig.log, env: rig.env, models }))) as Error;
    expect(error.message).toContain("set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint");
    expect([models.configs, models.requests]).toEqual([[], []]);
  });
});
