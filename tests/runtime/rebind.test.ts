/**
 * `advance`'s `rebind`: a name a run asks for stands for another connection from then on. It is refused,
 * with the log as it was, unless everything of the run that asks for the name can go on there.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { ComposedFlow } from "../../src/compose/build/pipeline.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { ModelCallStarted, NodeRouted, NodeSucceeded, ReplayDegraded, type RunEvent } from "../../src/events.ts";
import { ConnectionFault, OAuthCredentials } from "../../src/llm_clients/auth/index.ts";
import { chatModelTarget, type ModelAccess } from "../../src/llm_clients/factory.ts";
import { AgentNode } from "../../src/nodes/agent/node.ts";
import { advance, type AdvanceOptions, agentCall, agentCalls, cancel, complete, inspectRun, interrupt, replayRunLog, runFlow, send } from "../../src/run.ts";
import { MemoryRunLog, NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import { type RebindRefusal, RebindRefused } from "../../src/runtime/rebind.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import type { Response } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { pending } from "../../src/tools/context.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { answers, ConnectionRig, keyOf } from "../helpers/connection_rig.ts";
import { anthropicText, callReply, crashAfter, graph, recording, type Replier, rejected, serving, sse, textReply, toolReply } from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-rebind-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;

/** A `ConnectionRig` in a folder of its own under `dir`. */
class Rig extends ConnectionRig {
  constructor(vars: Record<string, string> = {}) {
    super(join(dir, String(rigs++)), vars);
  }

  /** Save the ChatGPT subscription `name`, its token `at-<name>`; return its id. */
  async subscribe(name: string): Promise<string> {
    const credentials = new OAuthCredentials({ accessToken: `at-${name}`, refreshToken: "rt", expiresAt: 4_102_444_800, accountId: `acct-${name}` });
    const { connection } = await this.store.add(name, { provider: "openai", credentials, model: "gpt-x" });
    return connection.id;
  }

  /** The connections each resume recorded as rebound, by name: each one's name and id. */
  rebound(): Record<string, [string, string]>[] {
    return this.records().flatMap(({ kind, payload }) =>
      kind === "run_resumed" && payload["rebound"] !== undefined
        ? [Object.fromEntries(Object.entries<any>(payload["rebound"]).map(([name, { name: now, id }]) => [name, [now, id]]))]
        : [],
    );
  }
}

/** Stop the host as a start's first model call goes out: the start has bound its connection. */
const stopAtCall = (event: RunEvent) => {
  if (event instanceof ModelCallStarted) throw new Error("host stopped");
};

/** Stop the host as the node `nodeId` ends, before anything after it starts. */
const stopAfter = (nodeId: string) => (event: RunEvent) => {
  if ((event instanceof NodeSucceeded || event instanceof NodeRouted) && event.nodeId === nodeId) throw new Error("host stopped");
};

/** The flow of `nodes`, its output the last one's. */
const flowOf = (...nodes: string[]) =>
  loadFlow(`id: f\nname: f\nnodes:\n${nodes.map((node) => `  ${node}\n`).join("")}output: \${${nodes.at(-1)!.split(":")[0]}.output}\n`);

/** An agent that can ask the user, on `config`. */
const asking = (id: string, config: string) => `${id}: {kind: agent, prompt: hi, tools: [ask_user], llm_config: ${config}}`;

/** An Anthropic block with manual thinking. */
const MANUAL = "anthropic: {max_tokens: 4096, thinking: {type: enabled, budget_tokens: 1024}}";

const QUESTION = JSON.stringify({ question: "Go?" });

/** A Responses reply that asks the user, after reasoning only its own account reads. */
function asksAfterReasoning(): string[] {
  const output = [
    { id: "rs_1", type: "reasoning", summary: [], encrypted_content: "reasoning-of-work" },
    { id: "fc_1", type: "function_call", name: "ask_user", arguments: QUESTION, call_id: "call_1", status: "completed" },
  ];
  return sse([
    ...output.map((item, i): [string, Record<string, unknown>] => ["response.output_item.done", { output_index: i, item }]),
    ["response.completed", { response: { id: "resp_1", status: "completed", output } }],
  ]);
}

/**
 * Run `nodes` until the agent `a` has asked the user on the connection `work`, and answer it; `change` then
 * changes the saved connections, as a person does between. `saved` are the others there are as the run starts.
 */
async function answered(nodes: string[], change: (rig: Rig) => unknown = () => {}, saved: string[] = []) {
  const rig = new Rig();
  const first = await rig.save("work", "sk-a");
  for (const name of saved) await rig.save(name, `sk-${name}`);
  const models = recording(rig.env, (sent, count) => (count === 1 ? asksAfterReasoning() : answers("done")(sent, count)));
  const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
  const flow = await flowOf(...nodes);
  const { waits } = await runFlow(flow, {}, options);
  await change(rig);
  await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
  return { rig, first, models, options, flow };
}

/** The refusal of `advance` with `rebind`, which leaves the log as it was. */
async function refusal(options: Parameters<typeof advance>[0], rebind: Record<string, string>): Promise<RebindRefused> {
  const before = readFileSync(options.log, "utf8");
  const error = await rejected(advance({ ...options, rebind }));
  expect(error).toBeInstanceOf(RebindRefused);
  expect(error).toBeInstanceOf(RangeError);
  expect(readFileSync(options.log, "utf8")).toBe(before);
  return error as RebindRefused;
}

/** Expect `advance` with `rebind` to be refused with `code`, the log as it was and no value of `rebind` in the message; return that. */
async function refused(
  rig: Rig,
  options: Parameters<typeof advance>[0],
  rebind: Record<string, string>,
  code: RebindRefusal,
  // The name whose entry is refused: none for a name no run can ask for, or for the whole rebind.
  name = code === "rebind.name" || code === "rebind.models" ? null : Object.keys(rebind)[0]!,
): Promise<string> {
  const { message, code: given, connection, atWork } = await refusal(options, rebind);
  expect([given, message, connection]).toEqual([code, message, name]);
  // One at work that the message names is among those listed.
  for (const [, node] of message.matchAll(/node '([^']+)' is in the middle of/g)) expect(atWork).toContain(node!);
  return message;
}

test("a run whose connection was added again goes on once its name is rebound to the new one", async () => {
  let second = "";
  const { rig, first, models, options, flow } = await answered([asking("a", "{connection: work}")], async (at) => {
    await at.store.remove("work");
    second = await at.save("work", "sk-b");
  });
  const before = rig.text();
  const fault = (await rejected(advance(options))) as ConnectionFault;
  expect(fault).toMatchObject({ code: "provider.connection_changed", connection: "work" });
  expect(fault.message).toContain("or rebind it to another connection");
  expect(rig.text()).toBe(before);

  const degraded: string[] = [];
  const onEvent = (event: RunEvent) => void (event instanceof ReplayDegraded && degraded.push(event.reason));
  const result = await advance({ ...options, onEvent, rebind: { work: "work" } });
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "done"]);
  expect(rig.rebound()).toEqual([{ work: ["work", second] }]);
  expect(rig.bound()).toEqual([["work", "work", first], ["work", "work", second]]);
  // The recorded call is replayed, not made again, and its reasoning goes to no other account.
  expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-b"]);
  expect(JSON.stringify(models.requests[1]!.body)).not.toContain("reasoning-of-work");
  expect(degraded).toEqual(["other_account"]);
  const calls = agentCalls(rig.log);
  expect(calls).toHaveLength(2);
  for (const call of calls) expect((await agentCall(rig.log, call, { env: rig.env })).digestMismatch).toBe(false);
  // A replay gives the same table.
  const replayed = replayRunLog(flow, MemoryRunLog.fromRecords(readRunLog(rig.log)));
  expect([...replayed.connections]).toMatchObject([["work", { name: "work", id: second }]]);
});

test("an agent that starts later and asks for the name gets the connection it stands for now", async () => {
  const later = "b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: work}}";
  const { rig, first, models, options } = await answered([asking("a", "{connection: work}"), later], async (at) => {
    await at.save("work-2", "sk-b", { endpoint: "https://b.example/v1" });
    await at.store.remove("work");
  });
  expect((await advance({ ...options, rebind: { work: "work-2" } })).output).toBe("done");
  const second = rig.store.get("work-2")!.id;
  expect(rig.rebound()).toEqual([{ work: ["work-2", second] }]);
  expect(rig.bound()).toEqual([["work", "work", first], ["work", "work-2", second], ["work", "work-2", second]]);
  expect(models.requests.map((sent) => [new URL(sent.url).host, keyOf(sent)]).slice(1)).toEqual([["b.example", "sk-b"], ["b.example", "sk-b"]]);
});

test("a name is rebound while its connection is still there", async () => {
  // The block is for a provider the agent isn't on, so it holds nothing up.
  const config = `{connection: work, ${MANUAL}}`;
  const { rig, models, options } = await answered([asking("a", config)], (at) => at.save("work-2", "sk-b"));
  expect((await advance({ ...options, rebind: { work: "work-2" } })).output).toBe("done");
  expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-b"]);
  expect(Object.keys(rig.rebound()[0]!)).toEqual(["work"]);
});

test("the saved connection under another name by now, or the same one, is no rebind", async () => {
  for (const target of ["team", "work"]) {
    const { rig, first, options } = await answered([asking("a", "{connection: work}")], (at) => (target === "team" ? at.store.rename("work", "team") : null));
    expect((await advance({ ...options, rebind: { work: target } })).output).toBe("done");
    expect(rig.rebound()).toEqual([]);
    expect(rig.bound().map(([name, , id]) => [name, id])).toEqual([["work", first], ["work", first]]);
  }
});

test("a connection edited by hand is taken as it is now, which a rebind to it says", async () => {
  const { rig, first, models, options } = await answered([asking("a", "{connection: work}")], (at) =>
    writeFileSync(at.auth, readFileSync(at.auth, "utf8").replace("api.openai.com", "gateway.example")),
  );
  expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed" });
  expect((await advance({ ...options, rebind: { work: "work" } })).output).toBe("done");
  expect(rig.rebound()).toEqual([{ work: ["work", first] }]);
  expect(models.requests.map(({ url }) => new URL(url).host)).toEqual(["api.openai.com", "gateway.example"]);
});

test("a key variable set to another key, which the flow names", async () => {
  const name = "env:OPENAI_API_KEY";
  const rig = new Rig({ OPENAI_API_KEY: "sk-old" });
  const models = recording(rig.env, answers("ok"));
  const options = { log: rig.log, env: rig.env, models };
  await rejected(runFlow(await flowOf(`a: {kind: agent, prompt: hi, llm_config: {connection: "${name}", model: gpt-x}}`), {}, { ...options, onEvent: stopAtCall }));
  rig.vars["OPENAI_API_KEY"] = "sk-new";
  const fault = (await rejected(advance(options))) as ConnectionFault;
  expect(fault.message).toContain("or rebind it to another connection");
  expect((await advance({ ...options, rebind: { [name]: name } })).output).toBe("ok");
  expect(models.requests.map(keyOf).at(-1)).toBe("sk-new");
  expect(rig.text()).not.toContain("sk-new");
});

test.each([
  ["env:OPENAI_API_KEY", "work", "sk-work"],
  ["work", "env:OPENAI_API_KEY", "sk-env"],
  ["chatgpt", "chatgpt-2", "at-chatgpt-2"],
])("a key variable, a saved key and a login of the same kind take each other's place: %s to %s", async (from, to, key) => {
  const rig = new Rig({ OPENAI_API_KEY: "sk-env" });
  await rig.save("work", "sk-work");
  for (const name of ["chatgpt", "chatgpt-2"]) await rig.subscribe(name);
  const models = recording(rig.env, answers("ok"));
  const options = { log: rig.log, env: rig.env, models };
  await rejected(runFlow(await flowOf(`a: {kind: agent, prompt: hi, llm_config: {connection: "${from}", model: gpt-x}}`), {}, { ...options, onEvent: stopAtCall }));
  if (from.startsWith("env:")) delete rig.vars["OPENAI_API_KEY"];
  else await rig.store.remove(from);
  expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: from });
  const result = await advance({ ...options, rebind: { [from]: to } });
  expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "ok"]);
  expect(models.requests.map(keyOf).at(-1)).toBe(key);
});

describe("a run that waits, with nothing to start", () => {
  /** As `answered`, its question still open. */
  async function waiting(...more: string[]) {
    const rig = new Rig();
    await rig.save("work", "sk-a");
    await rig.save("work-2", "sk-b");
    const models = recording(rig.env, (sent, count) => (count === 1 ? asksAfterReasoning() : answers("done")(sent, count)));
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const { waits } = await runFlow(await flowOf(asking("a", "{connection: work}"), ...more), {}, options);
    return { rig, models, options, callId: waits[0]!.callId! };
  }

  test("records the rebind once, and its agent wakes on the new connection", async () => {
    const { rig, models, options, callId } = await waiting();
    const rebind = { work: "work-2" };
    expect((await advance({ ...options, rebind })).status).toBe("waiting");
    expect(rig.records().slice(-2).map(({ kind }) => kind)).toEqual(["run_resumed", "run_waiting"]);
    expect(rig.rebound()).toHaveLength(1);
    const before = rig.text();
    expect((await advance({ ...options, rebind })).status).toBe("waiting");
    expect(rig.text()).toBe(before);
    await complete(rig.log, callId, { output: "yes" }, { env: rig.env });
    expect((await advance(options)).output).toBe("done");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-b"]);
  });

  test("is checked from then on by the connections its names stand for", async () => {
    const { rig, options, callId } = await waiting("b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: work}}");
    const checked: unknown[] = [];
    // What the CLI checks the keys of: the agent that started by its connection, the other by its name.
    const checkLlmConfigs: AdvanceOptions["checkLlmConfigs"] = (configs) =>
      void checked.push(Object.entries<any>(configs).map(([id, { connection, _connection }]) => [id, connection, _connection?.name]));
    await advance({ ...options, checkLlmConfigs, rebind: { work: "work-2" } });
    await rig.store.remove("work");
    await complete(rig.log, callId, { output: "yes" }, { env: rig.env });
    expect((await advance({ ...options, checkLlmConfigs })).output).toBe("done");
    expect(checked).toEqual(Array(2).fill([["a", "work", "work-2"], ["b", "work-2", undefined]]));
  });

  test("writes nothing for one that changes nothing, and refuses the rest as any run does", async () => {
    const { rig, options } = await waiting();
    const before = rig.text();
    const nothing: (Record<string, string> | null)[] = [{ work: "work" }, {}, null];
    // Nor does it need what only a run that moves does, such as the tools.
    for (const rebind of nothing) expect((await advance({ ...options, tools: {}, rebind })).status).toBe("waiting");
    expect(rig.text()).toBe(before);
    await refused(rig, options, { work: "nope" }, "rebind.target");
    await refused(rig, options, { other: "work" }, "rebind.unknown_name");
  });
});

describe("under a host's allow-list", () => {
  const FLOW = [asking("a", "{connection: work}")];

  test("a connection the list leaves out isn't one to rebind to", async () => {
    const { rig, models, options } = await answered(FLOW, () => {}, ["work-2"]);
    const held = { ...options, models: { ...models, allow: ["work"] } };
    expect(await refused(rig, held, { work: "work-2" }, "rebind.target")).not.toContain("work-2");
  });

  test("a rebind made under a wide list doesn't carry into a call whose list leaves out the new connection", async () => {
    const { rig, models, options } = await answered(FLOW, () => {}, ["work-2"]);
    const wide = { ...models, allow: ["work", "work-2"] };
    // The call that rebinds ends before the agent has called its model.
    const stop = { onEvent: stopAtCall, rebind: { work: "work-2" } };
    await rejected(advance({ ...options, models: wide, ...stop }));
    expect(rig.rebound().map((each) => each["work"]![0])).toEqual(["work-2"]);
    const before = rig.text();
    const narrow = { ...options, models: { ...models, allow: ["work"] } };
    const error = (await rejected(advance(narrow))) as ConnectionFault;
    expect(error).toMatchObject({ code: "provider.connection_missing", connection: "work" });
    expect(error.message).toContain("connection 'work', named 'work-2' now, isn't one the host allows here");
    expect(rig.text()).toBe(before);
    // A list is judged by the new one's name too once that one is gone, so it isn't to blame then.
    const saved = readFileSync(rig.auth);
    await rig.store.remove("work-2");
    const listed = { ...options, models: { ...models, allow: ["work-2"] } };
    expect(await rejected(advance(listed))).toMatchObject({ message: expect.stringContaining("which stands for 'work-2', is gone") });
    writeFileSync(rig.auth, saved, { mode: 0o600 });
    // Back to the one the list holds, or on with a list that holds the new one.
    expect((await advance({ ...narrow, rebind: { work: "work" } })).output).toBe("done");
    expect(models.requests.map(keyOf)).toEqual(["sk-a", "sk-a"]);
  });
});

describe("a name no agent has bound yet", () => {
  const first = 'pick: {kind: code, output: !str , code: "return \'gone\'"}';

  test.each([
    ["the flow gives it", "{connection: gone}"],
    ["a value gives it", '{connection: "${pick.output}"}'],
    ["a default gave it", "{}"],
  ])("is rebound when the agent about to start asks for it: %s", async (_, config) => {
    const rig = new Rig();
    await rig.save("gone", "sk-a");
    await rig.save("work", "sk-b");
    if (config === "{}") rig.vars["YIAN_DEFAULT_CONNECTION"] = "gone";
    const models = recording(rig.env, answers("ok"));
    const options = { log: rig.log, env: rig.env, models };
    await rejected(runFlow(await flowOf(first, `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: ${config}}`), {}, { ...options, onEvent: stopAfter("pick") }));
    await rig.store.remove("gone");
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_missing", connection: "gone" });
    expect((await advance({ ...options, rebind: { gone: "work" } })).output).toBe("ok");
    expect(rig.bound().map(([name, now]) => [name, now])).toEqual([["gone", "work"]]);
    expect(models.requests.map(keyOf)).toEqual(["sk-b"]);
  });

  test("is refused while only a later agent asks for it: the run says which names it can take", async () => {
    const later = "b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: later}}";
    const { rig, options } = await answered([asking("a", "{connection: work}"), later], (at) => at.store.remove("later"), ["later", "work-2"]);
    const message = await refused(rig, options, { later: "work-2" }, "rebind.unknown_name");
    expect(message).toBe("the run can't rebind 'later': no agent has bound it or is about to; it can rebind 'work'");
  });
});

// --- what is refused -------------------------------------------------------- //

describe("refused, with the log as it was", () => {
  const on = (config = "{connection: work}") => [asking("a", config)];

  test("a target that isn't there, or a key in its place, which no message shows", async () => {
    const { rig, options } = await answered(on());
    for (const target of ["nope", "sk-live-4f8a1c9b7d2e", "env:XAI_API_KEY", "two words", ""]) {
      const message = await refused(rig, options, { work: target }, "rebind.target");
      if (target !== "") expect(message).not.toContain(target);
    }
  });

  test("a target an older yian saved under a name like a key", async () => {
    const { rig, options } = await answered(on(), (at) => at.save("work-2", "qk-b"));
    const name = "sk-live-4f8a1c9b7d2e";
    writeFileSync(rig.auth, readFileSync(rig.auth, "utf8").replaceAll("work-2", name));
    expect(rig.store.get(name)).not.toBeNull();
    expect(await refused(rig, options, { work: name }, "rebind.target")).not.toContain(name);
  });

  test("a target whose variables are refused: the message says why", async () => {
    const { rig, options } = await answered(on());
    Object.assign(rig.vars, { OPENAI_API_KEY: "sk-env", OPENAI_BASE_URL: "http://gateway.example" });
    expect(await refused(rig, options, { work: "env:OPENAI_API_KEY" }, "rebind.target")).toContain("OPENAI_BASE_URL");
  });

  test("a name no run can ask for, or that is a key yian has", async () => {
    const { rig, options } = await answered(on(), (at) => at.save("work-2", "qk-planted-71c3"));
    for (const name of ["sk-live-4f8a1c9b7d2e", "two words", "qk-planted-71c3"]) {
      expect(await refused(rig, options, { [name]: "work-2" }, "rebind.name")).not.toContain(name);
    }
  });

  test("another provider's connection, or one that logs in another way, for an agent in the middle of its tool calls", async () => {
    const { rig, options } = await answered(on(), async (at) => {
      await at.save("claude", "sk-b", { provider: "anthropic" });
      await at.subscribe("chatgpt");
    });
    expect(await refused(rig, options, { work: "claude" }, "rebind.provider")).toBe(
      "the run can't rebind 'work' there: node 'a' is in the middle of its work on a connection of provider openai, and that one's is anthropic. Interrupt its turn first, or cancel the run",
    );
    expect(await refused(rig, options, { work: "chatgpt" }, "rebind.method")).toBe(
      "the run can't rebind 'work' there: node 'a' is in the middle of its work on a connection whose method is api_key, and that one's is subscription. Interrupt its turn first, or cancel the run",
    );
  });

  /** The name `gone`, as the flow gives it and as a value does. */
  const names = ["gone", '"${pick.output}"'];
  const picks = 'pick: {kind: code, output: !str , code: "return \'gone\'"}';

  test.each(names)("a provider the agent about to start sets, though nothing bound the name: connection %s", async (name) => {
    const rig = new Rig();
    await rig.save("gone", "sk-a");
    await rig.save("work", "sk-b", { provider: "anthropic" });
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    const flow = await flowOf(picks, `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: {connection: ${name}, provider: openai, model: gpt-x}}`);
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("pick") }));
    await rig.store.remove("gone");
    expect(await refused(rig, options, { gone: "work" }, "rebind.provider")).toContain("node 'b'");
  });

  test("a provider block the target's API refuses, of the agent about to start or of one that starts later", async () => {
    for (const [asks, name] of [["b", names[0]], ["b", names[1]], ["c", names[0]]] as const) {
      const rig = new Rig();
      await rig.subscribe("chatgpt");
      await rig.save("gone", "sk-a");
      const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
      const config = (id: string) => (id === asks ? `{connection: ${name}, openai: {temperature: 0.5}}` : "{connection: gone}");
      const flow = await flowOf(
        picks,
        `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: ${config("b")}}`,
        `c: {kind: agent, prompt: hi, depends_on: [b], llm_config: ${config("c")}}`,
      );
      await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("pick") }));
      await rig.store.remove("gone");
      const message = await refused(rig, options, { gone: "chatgpt" }, "rebind.block");
      expect(message).toContain(`node '${asks}' llm_config.openai: \`openai.temperature\``);
    }
  });

  /** A run about to start an agent whose model may come from its connection, `gone`, which is gone, and that sets a Chat block. */
  async function chatBlock(model = "") {
    const rig = new Rig();
    for (const name of ["gone", "work"]) await rig.save(name, `sk-${name}`, { provider: "openrouter" });
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    const config = `{connection: ${names[1]}, openrouter: {temperature: 0.5}${model}}`;
    await rejected(runFlow(await flowOf(picks, `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: ${config}}`), {}, { ...options, onEvent: stopAfter("pick") }));
    await rig.store.remove("gone");
    return { rig, options };
  }

  test("a provider block the model of the new connection doesn't take, its own or the default one", async () => {
    const { rig, options } = await chatBlock();
    await rig.save("codex", "sk-c", { provider: "openrouter", model: "codex-x" });
    Object.assign(rig.vars, { OPENROUTER_API_KEY: "sk-d", YIAN_DEFAULT_MODEL: "codex-y" });
    expect(await refused(rig, options, { gone: "codex" }, "rebind.block")).toContain("codex-x");
    expect(await refused(rig, options, { gone: "env:OPENROUTER_API_KEY" }, "rebind.block")).toContain("codex-y");
    expect((await advance({ ...options, rebind: { gone: "work" } })).output).toBe("ok");
  });

  test("not for a provider block the agent's own model doesn't take: that agent fails by itself", async () => {
    const { rig, options } = await chatBlock(', model: !str "${pick.output}-codex"');
    const result = await advance({ ...options, rebind: { gone: "work" } });
    expect([result.status, result.failure?.message]).toEqual(["failed", expect.stringContaining("gone-codex")]);
    expect(rig.rebound()).toHaveLength(1);
  });

  test("the names a run can take leave out one a value gives that is a key yian has", async () => {
    const rig = new Rig();
    const key = "qk-planted-71c3";
    await rig.save("work", key);
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    const pick = `pick: {kind: code, output: !str , code: "return '${key}'"}`;
    const flow = await flowOf(pick, `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: {connection: ${names[1]}}}`);
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("pick") }));
    expect(await refused(rig, options, { other: "work" }, "rebind.unknown_name")).not.toContain(key);
  });

  test("a connection with no model, for an agent about to start that has none of its own", async () => {
    const rig = new Rig({ OPENAI_API_KEY: "sk-b" });
    for (const name of ["gone", "work"]) await rig.save(name, `sk-${name}`);
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
    const flow = await flowOf(picks, `b: {kind: agent, prompt: hi, depends_on: [pick], llm_config: {connection: ${names[1]}}}`);
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("pick") }));
    await rig.store.remove("gone");
    expect(await refused(rig, options, { gone: "env:OPENAI_API_KEY" }, "rebind.model")).toBe(
      "the run can't rebind 'gone' there: node 'b' sets no model, and that one has none; set YIAN_DEFAULT_MODEL, or the model of a saved connection",
    );
    const other = rig.text();
    expect((await advance({ ...options, rebind: { gone: "work" } })).output).toBe("ok");
    writeFileSync(rig.log, other);
    rig.vars["YIAN_DEFAULT_MODEL"] = "gpt-y";
    expect((await advance({ ...options, rebind: { gone: "env:OPENAI_API_KEY" } })).output).toBe("ok");
    expect(options.models.requests.map(({ body }) => (body as Record<string, unknown>)["model"])).toEqual(["gpt-x", "gpt-y"]);
  });

  test("models that bind no connections", async () => {
    const { rig, options, models } = await answered(on());
    const { connections: _, ...own } = models;
    await refused(rig, { ...options, models: own }, { work: "work" }, "rebind.models");
  });

  test("a rebind of another form is the caller's mistake, which shows no value", async () => {
    const { rig, options } = await answered(on());
    const before = rig.text();
    for (const rebind of [["work"], "work", { work: 7 }, { work: null }, new Map([["work", "sk-live-4f8a1c9b7d2e"]])]) {
      const error = (await rejected(advance({ ...options, rebind: rebind as never }))) as Error;
      expect(error).toBeInstanceOf(TypeError);
      expect(error.message).not.toContain("sk-live");
    }
    expect(rig.text()).toBe(before);
  });
});

test("one entry that is refused stops them all, and a lost connection no entry covers is still lost", async () => {
  const { rig, options } = await answered([asking("a", "{connection: work}")], (at) => at.save("work-2", "sk-b"));
  await refused(rig, options, { work: "work-2", other: "work-2" }, "rebind.unknown_name", "other");
  const two = new Rig();
  for (const name of ["a", "b", "c"]) await two.save(name, `sk-${name}`);
  const models = recording(two.env, answers("ok"));
  const shared = { log: two.log, env: two.env, models };
  const agent = (id: string) => `${id}: {kind: agent, prompt: hi, llm_config: {connection: ${id}}}`;
  await rejected(runFlow(await flowOf(agent("a"), agent("b")), {}, { ...shared, numWorkers: 0, onEvent: stopAtCall }));
  for (const name of ["a", "b"]) await two.store.remove(name);
  const before = two.text();
  expect(await rejected(advance({ ...shared, rebind: { a: "c" } }))).toMatchObject({ code: "provider.connection_missing", connection: "b" });
  expect(two.text()).toBe(before);
  expect((await advance({ ...shared, rebind: { a: "c", b: "c" } })).status).toBe("succeeded");
});

// --- agents of a child flow ------------------------------------------------- //

describe("an agent inside a node that has begun", () => {
  /** A flow whose helper `sub` has `nodes`, its output `output`, and whose node \`c\` runs it as `run` says. */
  const helper = (nodes: string[], run: string, output = "!str ${y.output}") =>
    loadFlow(
      `id: f\nname: f\ndefs:\n  sub:\n    description: a helper\n    input: {v: !str }\n    nodes:\n` +
        `${nodes.map((node) => `      ${node}\n`).join("")}    output: ${output}\nnodes:\n  c: ${run}\noutput: \${c.output}\n`,
    );
  const pick = "pick: {kind: code, output: !str , code: \"return 'gone'\"}";
  const x = "x: {kind: agent, prompt: hi, depends_on: [pick], llm_config: {connection: gone}}";
  const y = "y: {kind: agent, prompt: hi, depends_on: [x], llm_config: {connection: gone, openai: {temperature: 0.5}}}";

  /** Run `flow` until the node `after` ended and its agents' connection, `gone`, was removed, with others saved. */
  async function begun(flow: Awaited<ReturnType<typeof helper>>, after: string, replies = answers("ok")) {
    const rig = new Rig();
    await rig.subscribe("chatgpt");
    await rig.save("claude", "sk-c", { provider: "anthropic" });
    for (const name of ["gone", "work"]) await rig.save(name, `sk-${name}`);
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, replies) };
    expect(await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter(after) }))).toMatchObject({ message: "host stopped" });
    await rig.store.remove("gone");
    return { rig, options };
  }

  test.each([
    ["a call", "{kind: call, call: sub, input: {v: z}}", "c/pick", "c/y"],
    ["a map", '{kind: map, over: [p, q], parallel: false, call: sub, input: {v: "${item}"}}', "c#0/pick", "c/y"],
    ["a loop", "{kind: loop, call: sub, input: {v: z}, times: 2}", "c#0/pick", "c/y"],
    ["an agent whose tool is the flow", "{kind: agent, prompt: hi, tools: [sub], llm_config: {connection: work}}", "c/sub#0/pick", "c/sub/y"],
  ])("%s is checked too, though it starts later", async (_, run, after, node) => {
    const output = run.includes("loop") ? '{v: "${y.output}"}' : undefined;
    const tool = run.includes("tools");
    const { rig, options } = await begun(await helper([pick, x, y], run, output), after, (sent, count) =>
      tool && count === 1 ? toolReply("sub", '{"v":"z"}') : answers("ok")(sent, count),
    );
    expect(await refused(rig, options, { gone: "chatgpt" }, "rebind.block")).toContain(`node '${node}'`);
    const result = await advance({ ...options, rebind: { gone: "work" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
  });

  test("one a later turn of a loop starts again, though this turn skipped it", async () => {
    const gated = [
      "pick: {kind: code, output: !bool , code: return true}",
      "gate: {kind: case, cases: [{when: pick.output, then: x}], else: y}",
      "x: {kind: agent, prompt: hi, llm_config: {connection: gone}}",
      "y: {kind: agent, prompt: hi, llm_config: {connection: gone, openai: {temperature: 0.5}}}",
    ];
    const either = "${x.output :- y.output}";
    const loop = await begun(await helper(gated, "{kind: loop, call: sub, input: {v: z}, times: 2}", `{v: "${either}"}`), "c#0/gate");
    expect(await refused(loop.rig, loop.options, { gone: "chatgpt" }, "rebind.block")).toContain("node 'c/y'");
    // In a call nothing starts it any more.
    const call = await begun(await helper(gated, "{kind: call, call: sub, input: {v: z}}", `!str "${either}"`), "c/gate");
    expect((await advance({ ...call.options, rebind: { gone: "chatgpt" } })).output).toBe("ok");
  });

  test("has the provider it sets checked, as one outside is", async () => {
    const nodes = [
      pick,
      'x: {kind: agent, prompt: hi, llm_config: {connection: "${pick.output}"}}',
      "y: {kind: agent, prompt: hi, depends_on: [x], llm_config: {connection: gone, provider: openai, model: gpt-x}}",
    ];
    const { rig, options } = await begun(await helper(nodes, "{kind: call, call: sub, input: {v: z}}"), "c/pick");
    expect(await refused(rig, options, { gone: "claude" }, "rebind.provider")).toContain("node 'c/y' asks for provider openai");
    expect((await advance({ ...options, rebind: { gone: "work" } })).output).toBe("ok");
  });
});

test("an agent the run skipped no longer asks for the name", async () => {
  const rig = new Rig();
  await rig.save("gone", "sk-a");
  const id = await rig.subscribe("chatgpt");
  const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")) };
  const flow = await flowOf(
    "pick: {kind: code, output: !bool , code: return true}",
    "gate: {kind: case, cases: [{when: pick.output, then: b}], else: c}",
    "c: {kind: agent, prompt: hi, llm_config: {connection: gone, openai: {temperature: 0.5}}}",
    "b: {kind: agent, prompt: hi, llm_config: {connection: gone}}",
  );
  await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("gate") }));
  await rig.store.remove("gone");
  expect((await advance({ ...options, rebind: { gone: "chatgpt" } })).output).toBe("ok");
  expect(rig.bound()).toEqual([["gone", "chatgpt", id]]);
});

// --- reasoning a turn still needs ------------------------------------------- //

describe("an Anthropic agent in the middle of its tool calls", () => {
  const asksUser = callReply(["ask_user", { question: "Go?" }, "call_1"]);

  /** The agent's run on `thinking`, its question open and its connection added again. */
  async function thinking(type: string) {
    const rig = new Rig();
    await rig.save("work", "sk-a", { provider: "anthropic", model: "claude-test" });
    const model = new ScriptedModel([asksUser, textReply("done")], { provider: "anthropic", model: "claude-test" });
    const models = { env: rig.env, connections: rig.store, createModel: async () => model };
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const budget = type === "enabled" ? ", budget_tokens: 1024" : "";
    const config = `{connection: work, anthropic: {max_tokens: 4096, thinking: {type: ${type}${budget}}}}`;
    const flow = await loadFlow(
      `id: f\nname: f\ninput:\n  notes: !Inbox(str)\nnodes:\n  a: {kind: agent, prompt: hi, steer_inbox: "\${input.notes}", tools: [ask_user], llm_config: ${config}, output: !Optional(str) }\noutput: \${a.output}\n`,
    );
    const { waits } = await runFlow(flow, {}, options);
    await rig.store.remove("work");
    await rig.save("work", "sk-b", { provider: "anthropic", model: "claude-test" });
    return { rig, options, callId: waits[0]!.callId! };
  }

  test("with manual thinking can't go on elsewhere, unless it was interrupted", async () => {
    const { rig, options, callId } = await thinking("enabled");
    const message = await refused(rig, options, { work: "work" }, "rebind.thinking");
    expect(message).toContain("node 'a'");
    expect(message).toContain("Once that turn is interrupted it can be rebound, though Anthropic may still refuse its next one");
    await complete(rig.log, callId, { output: "yes" }, { env: rig.env });
    await refused(rig, options, { work: "work" }, "rebind.thinking");
    await interrupt(rig.log, "notes", { env: rig.env });
    const result = await advance({ ...options, rebind: { work: "work" } });
    expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
    expect(rig.rebound()).toHaveLength(1);
  });

  test("may have its connection edited, and doesn't hold up the rebind of another name", async () => {
    const rig = new Rig();
    await rig.save("work", "sk-a", { provider: "anthropic", model: "claude-test" });
    for (const name of ["other", "other-2"]) await rig.save(name, `sk-${name}`);
    const model = new ScriptedModel([asksUser, textReply("done")], { provider: "anthropic", model: "claude-test" });
    const own = recording(rig.env, answers("ok"));
    const createModel: typeof own.createModel = async (config, given) => (config["provider"] === "anthropic" ? model : own.createModel(config, given));
    const options = { log: rig.log, env: rig.env, models: { ...own, createModel }, tools: { ask_user: async () => pending() } };
    const flow = await flowOf("b: {kind: agent, prompt: hi, llm_config: {connection: other}}", asking("a", `{connection: work, ${MANUAL}}`));
    const { waits } = await runFlow(flow, {}, options);
    writeFileSync(rig.auth, readFileSync(rig.auth, "utf8").replace("api.anthropic.com", "gateway.example"));
    await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
    expect((await advance({ ...options, rebind: { work: "work", other: "other-2" } })).output).toBe("done");
    expect(Object.keys(rig.rebound()[0]!).sort()).toEqual(["other", "work"]);
  });

  /** A crash as the agent's `calls`th model call is recorded, before anything follows. */
  const crashAtCall = (calls: number, run: () => Promise<unknown>) => {
    let seen = 0;
    return rejected(withAppendHook((_, record) => {
      if (seen === calls) throw new Error("crashed");
      if (record instanceof NodeStepRecord && record.step["kind"] === "model_call") seen++;
    }, run));
  };
  const acts = callReply(["act", {}, "call_1"]);
  const act = new FunctionTool({ name: "act", description: "Act.", parametersJsonSchema: { type: "object" }, execute: () => "acted" });

  test.each<[string, (Response | ProviderError)[], boolean]>([
    ["its final reply came", [textReply("done")], true],
    ["its final reply came after its tool calls", [acts, textReply("done")], true],
    ["a call after its tool calls failed, to be made again", [acts, new ProviderError("rate_limit", "slow down", { status: 429 })], false],
  ])("crashed as %s", async (_, replies, goesOn) => {
    const rig = new Rig();
    await rig.save("work", "sk-a", { provider: "anthropic", model: "claude-test" });
    await rig.save("work-2", "sk-b", { provider: "anthropic", model: "claude-test" });
    const model = new ScriptedModel(replies, { provider: "anthropic", model: "claude-test" });
    const models = { env: rig.env, connections: rig.store, createModel: async () => model };
    const options = { log: rig.log, env: rig.env, models, tools: { act } };
    const flow = await flowOf(`a: {kind: agent, prompt: hi, tools: [act], llm_config: {connection: work, ${MANUAL}}}`);
    await crashAtCall(replies.length, () => runFlow(flow, {}, options));
    if (goesOn) expect((await advance({ ...options, rebind: { work: "work-2" } })).output).toBe("done");
    else await refused(rig, options, { work: "work-2" }, "rebind.thinking");
  });

  test("with adaptive thinking goes on", async () => {
    const { rig, options, callId } = await thinking("adaptive");
    await complete(rig.log, callId, { output: "yes" }, { env: rig.env });
    expect((await advance({ ...options, rebind: { work: "work" } })).output).toBe("done");
    expect(rig.rebound()).toHaveLength(1);
  });
});

// --- another provider or login method between turns ------------------------- //

/** An agent's `llm_config` that takes its connection from the turn it answers. */
const PICKED = '{connection: "${turn.output.connection}"}';

/** One that takes each field of the turn's pick, and one that is the pick. */
const PICK_FIELDS = '{connection: "${turn.output.pick?.connection}", provider: "${turn.output.pick?.provider}", model: "${turn.output.pick?.model}"}';
const PICK = '"${turn.output.pick}"';

/**
 * A chat of three turns, each read from `said` and answered by `reply` on `config`, with the history so far; an
 * interrupt of `notes` ends a turn. An agent with an `output` that isn't text is a structured one.
 */
const chatOn = (config: string, output = "!Optional(str)") =>
  loadFlow(`id: chat
name: chat
typedefs:
  Pick: {connection: str, provider: Optional(str), model: str}
  Turn: {text: str, connection: str, pick: Optional(Pick)}
  Answer: {city: str}
input:
  said: !Inbox(Turn)
  notes: !Inbox(str)
nodes:
  turns:
    kind: loop
    input: {said: "\${input.said}", notes: "\${input.notes}", history: !list(Message) []}
    times: 3
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.said}"}}
      turn: {kind: code, input: {events: "\${heard.output.events}"}, output: !Turn , code: "return inputs.events[0]"}
      reply:
        kind: agent
        input: {history: "\${input.history}", text: "\${turn.output.text}"}
        prompt: ["\${history}", {user: "\${text}"}]
        llm_config: ${config}
        steer_inbox: \${input.notes}
        tools: [ask_user]
        output: ${output}
    output: {history: "\${input.history + reply.new_messages}"}
output: \${turns.output.history}
`);

/** A Responses reply that answers `text` after reasoning only its own account reads. */
function answersAfterReasoning(text: string): string[] {
  const output = [
    { id: "rs_1", type: "reasoning", summary: [], encrypted_content: "reasoning-of-office" },
    { id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text }] },
  ];
  return sse([
    ...output.map((item, i): [string, Record<string, unknown>] => ["response.output_item.done", { output_index: i, item }]),
    ["response.completed", { response: { id: "resp_1", status: "completed", output } }],
  ]);
}

/** Answer a request to Anthropic `text`, and any other as `reply` does. */
const orClaude = (reply: Replier, text = "from claude"): Replier => (sent, count) =>
  new URL(sent.url).host === "api.anthropic.com" ? anthropicText(text) : reply(sent, count);

/** A chat on `config` that waits for its first turn, `office` an OpenAI key; `say` sends a turn and moves the run. */
async function chatting(config: string, reply: Replier, more: { output?: string; llmConfig?: Record<string, string> } = {}) {
  const rig = new Rig();
  const first = await rig.save("office", "sk-a");
  const models = recording(rig.env, reply);
  const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
  const flow = await chatOn(config, more.output);
  expect((await runFlow(flow, {}, { ...options, llmConfig: more.llmConfig ?? null })).status).toBe("waiting");
  const say = async (text: string, rebind: Record<string, string> | null = null, pick: Record<string, string | null> | null = null) => {
    await send(rig.log, "said", { text, connection: "office", pick }, { env: rig.env });
    return advance({ ...options, rebind });
  };
  return { rig, first, models, options, flow, say };
}

/** Save `office` again, as a ChatGPT login or a key of another provider; return its id. */
const replaced: Record<"a ChatGPT login" | "another provider's key", (rig: Rig) => Promise<string>> = {
  "a ChatGPT login": async (rig) => {
    await rig.store.remove("office");
    return rig.subscribe("office");
  },
  "another provider's key": async (rig) => {
    await rig.store.remove("office");
    return rig.save("office", "sk-c", { provider: "anthropic", model: "claude-test" });
  },
};

/** The host and key of each request. */
const sentTo = ({ requests }: ReturnType<typeof recording>) => requests.map((sent) => [new URL(sent.url).host, keyOf(sent) ?? sent.headers.get("x-api-key")]);

describe("a chat whose connection is another by its next turn", () => {
  test.each([
    ["fixed by the flow", "{connection: office}"],
    ["taken from the turn", PICKED],
  ])("goes on with a ChatGPT login where it had a key, its connection %s", async (_, config) => {
    const { rig, first, models, options, flow, say } = await chatting(config, (sent, count) =>
      count === 1 ? answersAfterReasoning("from the key") : answers("from the login")(sent, 1),
    );
    expect((await say("one")).status).toBe("waiting");
    const second = await replaced["a ChatGPT login"](rig);
    expect(await rejected(say("two"))).toMatchObject({ code: "provider.connection_changed", connection: "office" });
    const degraded: string[] = [];
    const onEvent = (event: RunEvent) => void (event instanceof ReplayDegraded && degraded.push(event.reason));
    const moved = await advance({ ...options, onEvent, rebind: { office: "office" } });
    expect(moved.status, moved.failure?.message).toBe("waiting");
    expect(rig.rebound()).toEqual([{ office: ["office", second] }]);
    // The next turn reads what the first said, and not its thinking, which is the key's.
    const sent = JSON.stringify(models.requests[1]!.body);
    expect([sent.includes("from the key"), sent.includes("reasoning-of-office")]).toEqual([true, false]);
    expect(degraded).toEqual(["other_account"]);
    expect(rig.steps("model_call").map((step) => step["reasoning_left_out"]?.map((each: any) => each.reason) ?? null)).toEqual([null, ["other_account"]]);
    // A later turn needs no rebind.
    const result = await say("three");
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-a"], ["chatgpt.com", "at-office"], ["chatgpt.com", "at-office"]]);
    expect(rig.bound()).toEqual([["office", "office", first], ["office", "office", second], ["office", "office", second]]);
    expect(rig.rebound()).toHaveLength(1);
    // Each call still says the connection it used, and its request is rebuilt as it was sent.
    const views = await Promise.all(agentCalls(rig.log).map((call) => agentCall(rig.log, call, { env: rig.env })));
    expect(views.map(({ connection, digestMismatch }) => [connection?.method, digestMismatch])).toEqual([["api_key", false], ["subscription", false], ["subscription", false]]);
    const replayed = replayRunLog(flow, MemoryRunLog.fromRecords(readRunLog(rig.log)));
    expect([...replayed.connections]).toMatchObject([["office", { id: second, method: "subscription" }]]);
  });

  test("goes on with another provider, when neither its flow nor its start asks for one", async () => {
    const { rig, models, options, say } = await chatting(PICKED, orClaude(answers("from the key")));
    expect((await say("one")).status).toBe("waiting");
    const second = await replaced["another provider's key"](rig);
    await rejected(say("two"));
    expect((await advance({ ...options, rebind: { office: "office" } })).status).toBe("waiting");
    const result = await say("three");
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-a"], ["api.anthropic.com", "sk-c"], ["api.anthropic.com", "sk-c"]]);
    expect(models.requests[1]!.body["model"]).toBe("claude-test");
    expect(JSON.stringify(models.requests[2]!.body)).toContain("from claude");
    expect(rig.bound().map(([, , id]) => id).slice(1)).toEqual([second, second]);
    const views = await Promise.all(agentCalls(rig.log).map((call) => agentCall(rig.log, call, { env: rig.env })));
    expect(views.map(({ connection, digestMismatch }) => [connection?.provider, digestMismatch])).toEqual([["openai", false], ["anthropic", false], ["anthropic", false]]);
  });

  // Run start fixes a provider and a model for each agent whose `llm_config` takes no value, its login's where the flow
  // sets none, so such an agent asks for that provider at each turn.
  test.each([
    ["that its flow sets", "{connection: office, provider: openai, model: gpt-x}", true, "openai"],
    ["that run start took from its login", "{connection: office}", true, null],
    ["that its flow sets beside a value", '{connection: "${turn.output.connection}", provider: openai}', false, "openai"],
  ])("is refused another provider than the one %s, and nothing but that", async (_, config, fixed, writtenProvider) => {
    const { rig, models, options, say } = await chatting(config, answers("from the key"));
    await say("one");
    await replaced["another provider's key"](rig);
    const asks = (node: string) => `the run can't rebind 'office' there: node '${node}' asks for provider openai, and that one's is anthropic`;
    // Before the turn comes too, when run start knew the config.
    if (fixed) expect(await refused(rig, options, { office: "office" }, "rebind.provider")).toBe(asks("turns/reply"));
    await rejected(say("two"));
    expect(await refused(rig, options, { office: "office" }, "rebind.provider")).toBe(asks("turns#1/reply"));
    expect(await refusal(options, { office: "office" })).toMatchObject({ writtenProvider });
    await rig.subscribe("plan");
    expect((await advance({ ...options, rebind: { office: "plan" } })).status).toBe("waiting");
    expect(sentTo(models).at(-1)).toEqual(["chatgpt.com", "at-plan"]);
  });

  test("is rebound while it waits for that turn, and asks for nothing the new one can't give", async () => {
    const { rig, models, options, say } = await chatting(PICKED, orClaude(answers("from the key")));
    await say("one");
    await replaced["another provider's key"](rig);
    expect((await advance({ ...options, rebind: { office: "office" } })).status).toBe("waiting");
    expect(rig.records().slice(-2).map(({ kind }) => kind)).toEqual(["run_resumed", "run_waiting"]);
    expect((await say("two")).status).toBe("waiting");
    expect(sentTo(models).at(-1)).toEqual(["api.anthropic.com", "sk-c"]);
  });

  // Only the model takes a value, and a rebind doesn't look at such an agent before it is about to start.
  test.each([
    ["the run's start", "", { connection: "office", provider: "openai" }],
    ["its flow, which names no connection", "provider: openai, ", undefined],
  ])("stops at a turn that asks for the old provider after all, until a rebind gives it one: as %s says", async (_, provider, llmConfig) => {
    const { rig, models, options, say } = await chatting(`{${provider}model: !str "\${'gpt-' + turn.output.text}"}`, answers("from the key"), { llmConfig });
    await say("one");
    await rig.save("claude", "sk-c", { provider: "anthropic", model: "claude-test" });
    expect((await advance({ ...options, rebind: { office: "claude" } })).status).toBe("waiting");
    const fault = (await rejected(say("two"))) as ConnectionFault;
    expect(fault).toBeInstanceOf(ConnectionFault);
    expect(fault).toMatchObject({ code: "provider.connection_changed", connection: "office", standsFor: "claude", provider: "openai" });
    expect(fault.message).toBe(
      "node 'turns/reply' llm_config.connection: connection 'office' is a connection of provider anthropic, not openai",
    );
    expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop: { reason: "connection", connection: "office" } });
    // A rebind to what the name stands for changes nothing, so it stops there again, writing nothing.
    const before = rig.text();
    expect(await rejected(advance({ ...options, rebind: { office: "claude" } }))).toBeInstanceOf(ConnectionFault);
    expect(rig.text()).toBe(before);
    expect((await advance({ ...options, rebind: { office: "office" } })).status).toBe("waiting");
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-a"], ["api.openai.com", "sk-a"]]);
  });
});

describe("an agent whose provider a value gives, or its flow writes beside the connection", () => {
  /** What a person picked: `office`, while it was an OpenAI key. */
  const OPENAI = { connection: "office", provider: "openai", model: "gpt-x" };
  const CLAUDE = { connection: "office", provider: "anthropic", model: "claude-test" };
  const now = (has: string, asked: string) =>
    `node 'turns/reply' llm_config.connection: connection 'office' is a connection of provider ${has}, not ${asked}`;

  /** Expect `run` to stop the run for `office`, which the pick of `provider` needs, with nothing more sent or bound. */
  async function stops(chat: Awaited<ReturnType<typeof chatting>>, run: () => Promise<unknown>, provider: string): Promise<ConnectionFault> {
    const { rig, models, options } = chat;
    const before = [models.requests.length, rig.bound().length];
    const fault = (await rejected(run())) as ConnectionFault;
    expect(fault).toBeInstanceOf(ConnectionFault);
    expect(fault).toMatchObject({ code: "provider.connection_changed", connection: "office", provider });
    expect([models.requests.length, rig.bound().length]).toEqual(before);
    const stop = { reason: "connection", connection: "office", code: "provider.connection_changed", memory: null };
    expect(inspectRun(rig.log)).toMatchObject({ status: "stopped", stop });
    // Tried again, it stops there, and the log is as it was.
    const text = rig.text();
    for (const _ of [1, 2]) expect(((await rejected(advance(options))) as Error).message).toBe(fault.message);
    expect(rig.text()).toBe(text);
    return fault;
  }

  /** The chat stopped on `office`, bound to nothing yet, or to an OpenAI key, or rebound to an Anthropic one. */
  const stopped: Record<string, (config: string) => Promise<Awaited<ReturnType<typeof chatting>>>> = {
    "the run never bound": async (config) => {
      const chat = await chatting(config, orClaude(answers("from the key")));
      await replaced["another provider's key"](chat.rig);
      expect((await stops(chat, () => chat.say("one", null, OPENAI), "openai")).message).toBe(now("anthropic", "openai"));
      return chat;
    },
    "the run bound": async (config) => {
      const chat = await chatting(config, orClaude(answers("from the key")));
      expect((await chat.say("one", null, OPENAI)).status).toBe("waiting");
      await replaced["another provider's key"](chat.rig);
      await stops(chat, () => chat.say("two", null, OPENAI), "openai");
      return chat;
    },
    "the run rebound": async (config) => {
      const chat = await chatting(config, orClaude(answers("from the key")));
      expect((await chat.say("one", null, OPENAI)).status).toBe("waiting");
      await replaced["another provider's key"](chat.rig);
      expect((await advance({ ...chat.options, rebind: { office: "office" } })).status).toBe("waiting");
      expect((await stops(chat, () => chat.say("two", null, OPENAI), "openai")).message).toBe(now("anthropic", "openai"));
      return chat;
    },
  };
  /** One that takes only its model from the pick. */
  const WRITTEN = '{connection: office, provider: openai, model: "${turn.output.pick?.model}"}';
  const names = Object.keys(stopped);
  const cases = names.flatMap((name) => [[name, "each field", PICK_FIELDS], [name, "the whole config", PICK]] as const);
  const written = names.map((name) => [name, "only the model", WRITTEN] as const);

  test.each([...cases, ...written])("stops the run on a name %s that is another provider's now, and goes on rebound to one of its own: %s", async (name, _, config) => {
    const chat = await stopped[name]!(config);
    const { rig, models, options, flow } = chat;
    // The name stands for that connection already once the run rebound it.
    if (name !== "the run rebound") await refused(rig, options, { office: "office" }, "rebind.provider");
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { office: "spare" } });
    expect(result.status, result.failure?.message).toBe("waiting");
    expect(sentTo(models).at(-1)).toEqual(["api.openai.com", "sk-d"]);
    expect(sentTo(models).filter(([host]) => host === "api.anthropic.com")).toEqual([]);
    const views = await Promise.all(agentCalls(rig.log).map((call) => agentCall(rig.log, call, { env: rig.env })));
    expect(views.map(({ digestMismatch }) => digestMismatch)).toEqual(views.map(() => false));
    const replayed = replayRunLog(flow, MemoryRunLog.fromRecords(readRunLog(rig.log)));
    expect([...replayed.connections]).toMatchObject([["office", { name: "spare", provider: "openai" }]]);
  });

  test.each(cases)("ends on an interrupt of that stop, binding nothing, and the next turn's pick goes on: on a name %s, %s", async (name, _, config) => {
    const chat = await stopped[name]!(config);
    const { rig, models, options, say } = chat;
    const before = [models.requests.length, rig.bound().length];
    await interrupt(rig.log, "notes", { env: rig.env });
    expect((await advance(options)).status).toBe("waiting");
    expect([models.requests.length, rig.bound().length]).toEqual(before);
    const result = await say("again", name === "the run bound" ? { office: "office" } : null, CLAUDE);
    expect(["waiting", "succeeded"]).toContain(result.status);
    expect(sentTo(models).at(-1)).toEqual(["api.anthropic.com", "sk-c"]);
  });

  test.each(names)("ends on an interrupt of that stop, and the next turn stops too, until a rebind: the flow writes both, on a name %s", async (name) => {
    const chat = await stopped[name]!(WRITTEN);
    const { rig, models, options, say } = chat;
    const before = [models.requests.length, rig.bound().length];
    await interrupt(rig.log, "notes", { env: rig.env });
    expect((await advance(options)).status).toBe("waiting");
    expect([models.requests.length, rig.bound().length]).toEqual(before);
    await stops(chat, () => say("again", null, OPENAI), "openai");
    await rig.save("spare", "sk-d");
    const result = await advance({ ...options, rebind: { office: "spare" } });
    expect(["waiting", "succeeded"]).toContain(result.status);
    expect(sentTo(models).at(-1)).toEqual(["api.openai.com", "sk-d"]);
  });

  test.each([["the pick gives it", PICK], ["the flow writes it", WRITTEN]])("goes on once the name is back with the provider, and can be cancelled: %s", async (_, config) => {
    const chat = await stopped["the run never bound"]!(config);
    const { rig, models, options } = chat;
    await rig.store.remove("office");
    await rig.save("office", "sk-e");
    expect((await advance(options)).status).toBe("waiting");
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-e"]]);
    const other = await stopped["the run never bound"]!(config);
    await cancel(other.rig.log, { env: other.rig.env });
    expect((await advance(other.options)).status).toBe("cancelled");
    expect(other.models.requests).toEqual([]);
  });

  test("stops on a connection with no model of its own too, where the pick gives none", async () => {
    const chat = await chatting(PICK_FIELDS.replace(/, model: "[^"]*"/, ""), orClaude(answers("from the key")));
    const { rig, models, options } = chat;
    expect((await chat.say("one", null, OPENAI)).status).toBe("waiting");
    rig.vars["ANTHROPIC_API_KEY"] = "sk-env";
    expect((await advance({ ...options, rebind: { office: "env:ANTHROPIC_API_KEY" } })).status).toBe("waiting");
    expect((await stops(chat, () => chat.say("two", null, OPENAI), "openai")).message).toBe(now("anthropic", "openai"));
    expect((await advance({ ...options, rebind: { office: "office" } })).status).toBe("waiting");
    expect(sentTo(models)).toEqual(Array(2).fill(["api.openai.com", "sk-a"]));
  });

  test("stops again after a restart in the middle of its call, until a rebind to its provider", async () => {
    const chat = await chatting(PICK, orClaude(answers("from the key")));
    const { rig, models, options } = chat;
    await send(rig.log, "said", { text: "one", connection: "office", pick: OPENAI }, { env: rig.env });
    await rejected(advance({ ...options, onEvent: stopAtCall }));
    await replaced["another provider's key"](rig);
    const text = rig.text();
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed", connection: "office", provider: "openai" });
    expect(rig.text()).toBe(text);
    await refused(rig, options, { office: "office" }, "rebind.provider");
    await rig.save("spare", "sk-d");
    expect((await advance({ ...options, rebind: { office: "spare" } })).status).toBe("waiting");
    expect(sentTo(models).at(-1)).toEqual(["api.openai.com", "sk-d"]);
  });

  test("goes to whatever provider the name has when the pick gives none", async () => {
    const { rig, models, say } = await chatting(PICK, orClaude(answers("from the key")));
    await replaced["another provider's key"](rig);
    expect((await say("one", null, { ...CLAUDE, provider: null })).status).toBe("waiting");
    expect(sentTo(models)).toEqual([["api.anthropic.com", "sk-c"]]);
  });

  test("stops there again after a crash at any record of it, and goes on rebound", async () => {
    const chat = await chatting(WRITTEN, orClaude(answers("from the key")));
    const { rig, models, options, flow } = chat;
    await replaced["another provider's key"](rig);
    await rig.save("spare", "sk-d");
    const before = rig.records().length;
    await stops(chat, () => chat.say("one", null, OPENAI), "openai");
    const lines = rig.text().trimEnd().split("\n");
    expect(rig.records().slice(-2).map(({ kind }) => kind)).toEqual(["node_started", "run_stopped"]);
    // From the one that holds the message.
    for (let k = before + 1; k <= lines.length; k++) {
      writeFileSync(rig.log, `${lines.slice(0, k).join("\n")}\n`);
      const fault = { code: "provider.connection_changed", connection: "office", provider: "openai", message: now("anthropic", "openai") };
      expect([k, await rejected(advance(options))]).toMatchObject([k, fault]);
      expect([k, models.requests.length]).toEqual([k, k - before - 1]);
      const result = await advance({ ...options, rebind: { office: "spare" } });
      expect([k, result.status, result.failure?.message]).toEqual([k, "waiting", undefined]);
      expect(sentTo(models).at(-1)).toEqual(["api.openai.com", "sk-d"]);
      const replayed = replayRunLog(flow, MemoryRunLog.fromRecords(readRunLog(rig.log)));
      expect([...replayed.connections]).toMatchObject([["office", { name: "spare", provider: "openai" }]]);
    }
  });

  test("fails at the field when the flow writes the provider, and the connection comes from the pick", async () => {
    const config = PICK_FIELDS.replace(/provider: "[^"]*"/, "provider: openai");
    const { rig, models, say } = await chatting(config, orClaude(answers("from the key")));
    await replaced["another provider's key"](rig);
    const result = await say("one", null, OPENAI);
    expect(result.failure).toMatchObject({ code: "contract.input" });
    expect(result.failure!.message).toContain("connection 'office' is a connection of provider anthropic, not openai");
    expect(models.requests).toEqual([]);
  });
});

describe("an agent still at work on the connection", () => {
  const cut = { "a ChatGPT login": "rebind.method", "another provider's key": "rebind.provider" } as const;
  const kinds = Object.keys(cut) as (keyof typeof cut)[];
  const why = {
    "a ChatGPT login": "a connection whose method is api_key, and that one's is subscription",
    "another provider's key": "a connection of provider openai, and that one's is anthropic",
  };
  const asksFirst: Replier = orClaude((sent, count) => (count === 1 ? asksAfterReasoning() : answers("from the key")(sent, 1)));

  test.each(kinds)("holds the name to its provider and method, until it is interrupted: %s", async (kind) => {
    const { rig, first, models, options, say } = await chatting(PICKED, asksFirst);
    const { waits } = await say("one");
    const second = await replaced[kind](rig);
    const held = `the run can't rebind 'office' there: node 'turns#0/reply' is in the middle of its work on ${why[kind]}. Interrupt its turn first, or cancel the run`;
    const rebind = { office: "office" };
    // While its question is open, and once it is answered.
    expect(await refused(rig, options, rebind, cut[kind])).toBe(held);
    await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
    expect(await refused(rig, options, rebind, cut[kind])).toBe(held);
    await interrupt(rig.log, "notes", { env: rig.env });
    expect((await advance({ ...options, rebind })).status).toBe("waiting");
    expect(rig.rebound()).toEqual([{ office: ["office", second] }]);
    // It ended there, on what its own start recorded: it sent nothing, and bound nothing.
    expect(models.requests).toHaveLength(1);
    expect(rig.bound()).toEqual([["office", "office", first]]);
    const [call] = agentCalls(rig.log);
    const view = await agentCall(rig.log, call!, { env: rig.env });
    expect([view.connection?.provider, view.connection?.method, view.interrupted, view.digestMismatch]).toEqual(["openai", "api_key", true, false]);
    // The next turn binds the new one.
    expect((await say("two")).status).toBe("waiting");
    expect(sentTo(models).at(-1)).toEqual(kind === "a ChatGPT login" ? ["chatgpt.com", "at-office"] : ["api.anthropic.com", "sk-c"]);
    expect(rig.bound().at(-1)).toEqual(["office", "office", second]);
  });

  test.each(kinds)("lets go of it once interrupted, though run start fixed its provider: %s", async (kind) => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const models = recording(rig.env, asksFirst);
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const flow = await loadFlow(
      'id: f\nname: f\ninput:\n  notes: !Inbox(str)\nnodes:\n  a: {kind: agent, prompt: hi, steer_inbox: "${input.notes}", tools: [ask_user], ' +
        'llm_config: {connection: office, provider: openai, model: gpt-x}, output: !Optional(str) }\noutput: ${a.output}\n',
    );
    expect((await runFlow(flow, {}, options)).status).toBe("waiting");
    const second = await replaced[kind](rig);
    expect(await refused(rig, options, { office: "office" }, cut[kind])).toContain("node 'a' is in the middle of its work on");
    await interrupt(rig.log, "notes", { env: rig.env });
    const result = await advance({ ...options, rebind: { office: "office" } });
    expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", null]);
    expect(rig.rebound()).toEqual([{ office: ["office", second] }]);
    expect([models.requests.length, rig.bound().length]).toEqual([1, 1]);
  });

  describe("a structured agent that was interrupted", () => {
    /** It asked the user on the key, then was interrupted, and `office` is of `kind` now; `telling` are models that say how they ask for its answer. */
    async function structured(kind: (typeof kinds)[number], config = PICKED) {
      const { rig, options, say } = await chatting(config, asksFirst, { output: "!Optional(Answer)" });
      await say("one");
      await replaced[kind](rig);
      await interrupt(rig.log, "notes", { env: rig.env });
      const structuredTarget: ModelAccess["structuredTarget"] = (config) => chatModelTarget(config, { env: rig.env, connections: rig.store });
      return { rig, options, telling: { ...options, models: { ...options.models, structuredTarget } } };
    }

    test.each(kinds)("holds it on a host's own models, which don't say how they ask for its answer: %s", async (kind) => {
      const { rig, options, telling } = await structured(kind);
      const message = await refused(rig, options, { office: "office" }, cut[kind]);
      expect(message).toContain(`node 'turns#0/reply' is in the middle of its work on ${why[kind]}`);
      expect((await advance({ ...telling, rebind: { office: "office" } })).status).toBe("waiting");
    });

    test.each(kinds)("that such models take up after a rebind may go back to a connection like the one it started on: %s", async (kind) => {
      const { rig, options, telling } = await structured(kind);
      // The rebind is recorded, and the host dies before the agent ends.
      await crashAfter(rig.records().length + 1, () => advance({ ...telling, rebind: { office: "office" } }));
      expect(rig.rebound()).toHaveLength(1);
      await rig.save("spare", "sk-b");
      const result = await advance({ ...options, rebind: { office: "spare" } });
      expect(result.status, result.failure?.message).toBe("waiting");
      expect(rig.rebound().map((each) => each["office"]![0])).toEqual(["office", "spare"]);
      expect(options.models.requests).toHaveLength(1);
    });

    test("that such models take up after a rebind stops, and may go back, though it sets its provider", async () => {
      const { rig, options, telling } = await structured("another provider's key", '{connection: "${turn.output.connection}", provider: openai}');
      await crashAfter(rig.records().length + 1, () => advance({ ...telling, rebind: { office: "office" } }));
      expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed", connection: "office", provider: "openai" });
      expect(inspectRun(rig.log).failure ?? null).toBeNull();
      await rig.save("spare", "sk-b");
      const result = await advance({ ...options, rebind: { office: "spare" } });
      expect(result.status, result.failure?.message).toBe("waiting");
      expect(options.models.requests).toHaveLength(1);
    });
  });

  test.each(kinds)("holds it beside one that ended, and no longer once both did: %s", async (kind) => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const models = recording(rig.env, orClaude((sent, count) => (count === 2 ? asksAfterReasoning() : answers("office")(sent, 1)), "done"));
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const flow = await flowOf(
      "a: {kind: agent, prompt: hi, llm_config: {connection: office}}",
      "b: {kind: agent, prompt: hi, depends_on: [a], tools: [ask_user], llm_config: {connection: office}}",
      'c: {kind: agent, prompt: hi, depends_on: [b], llm_config: {connection: !str "${a.output}"}}',
    );
    const { waits } = await runFlow(flow, {}, options);
    const key = rig.store;
    const before = readFileSync(rig.auth);
    await replaced[kind](rig);
    const message = await refused(rig, options, { office: "office" }, cut[kind]);
    expect(message).toContain("node 'b' is in the middle of its work on");
    const after = readFileSync(rig.auth);
    // The key is back for the second to end on.
    writeFileSync(rig.auth, before, { mode: 0o600 });
    expect((await key.list()).map(({ name }) => name)).toEqual(["office"]);
    await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
    await rejected(advance({ ...options, onEvent: stopAfter("b") }));
    writeFileSync(rig.auth, after, { mode: 0o600 });
    const result = await advance({ ...options, rebind: { office: "office" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(sentTo(models).at(-1)).toEqual(kind === "a ChatGPT login" ? ["chatgpt.com", "at-office"] : ["api.anthropic.com", "sk-c"]);
  });

  test("holds it in one item of a map; with none at work, the next item starts on the new one", async () => {
    const items = (tools: string) =>
      loadFlow(
        "id: f\nname: f\ndefs:\n  sub:\n    description: a helper\n    input: {v: !str }\n    nodes:\n" +
          `      x: {kind: agent, prompt: hi, tools: [${tools}], llm_config: {connection: office}}\n    output: !str \${x.output}\n` +
          'nodes:\n  c: {kind: map, over: [p, q], call: sub, input: {v: "${item}"}}\noutput: ${c.output}\n',
      );
    const begun = async () => {
      const rig = new Rig();
      await rig.save("office", "sk-a");
      await rig.subscribe("plan");
      const models = recording(rig.env, (sent, count) => (count === 1 ? asksAfterReasoning() : answers("done")(sent, 1)));
      return { rig, models, options: { log: rig.log, env: rig.env, models, numWorkers: 1, tools: { ask_user: async () => pending() } } };
    };
    // The first item waits for its answer, the second has ended.
    const held = await begun();
    expect((await runFlow(await items("ask_user"), {}, held.options)).waits.map(({ node }) => node)).toEqual(["c#0/x"]);
    expect(await refused(held.rig, held.options, { office: "plan" }, "rebind.method")).toContain("node 'c#0/x' is in the middle of its work on");

    const { rig, options } = await begun();
    const models = recording(rig.env, answers("done"));
    await rejected(runFlow(await items(""), {}, { ...options, models, onEvent: stopAfter("c#0/x") }));
    const result = await advance({ ...options, models, rebind: { office: "plan" } });
    expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", ["done", "done"]]);
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-a"], ["chatgpt.com", "at-plan"]]);
  });
});

describe("the agents at work on the name, which a refusal lists", () => {
  const asksUser = callReply(["ask_user", { question: "Go?" }, "call_1"]);
  /** An agent that asks the user on the connection `name`, steered by `inbox`. */
  const asks = (id: string, name: string, inbox = "one", more = "model: m-x") =>
    `${id}: {kind: agent, prompt: hi, tools: [ask_user], steer_inbox: "\${input.${inbox}}", llm_config: {connection: ${name}, ${more}}, output: !Optional(str) }`;

  /**
   * A run of `nodes`, with the inboxes `one` and `two`, until nothing more can move. Each agent asks the user once,
   * and one whose model is named `ends` just ends. `add` saves the connections it starts with.
   */
  async function asked(nodes: string[], add: (rig: Rig) => unknown) {
    const rig = new Rig();
    await add(rig);
    const createModel: ModelAccess["createModel"] = async ({ provider, model }) =>
      new ScriptedModel([model === "ends" ? textReply("done") : asksUser], { provider: provider as string, model: model as string });
    const options = { log: rig.log, env: rig.env, models: { env: rig.env, connections: rig.store, createModel }, tools: { ask_user: async () => pending() } };
    const flow = await loadFlow(
      `id: f\nname: f\ninput:\n  one: !Inbox(str)\n  two: !Inbox(str)\nnodes:\n${nodes.map((node) => `  ${node}\n`).join("")}output: !str done\n`,
    );
    const { waits } = await runFlow(flow, {}, options);
    const answer = (node: string) => complete(rig.log, waits.find((each) => each.node === node)!.callId!, { output: "yes" }, { env: rig.env });
    /** The code and the list of the refusal of `rebind`. */
    const atWork = async (rebind: Record<string, string>, models: ModelAccess = options.models) => {
      const { code, atWork: listed } = await refusal({ ...options, models }, rebind);
      expect(Object.isFrozen(listed)).toBe(true);
      return [code, ...listed];
    };
    return { rig, options, answer, atWork };
  }

  test("are all that are, whatever the code: not one that has ended, one on another name, or one yet to start", async () => {
    const { rig, options, answer, atWork } = await asked(
      [
        "ended: {kind: agent, prompt: hi, llm_config: {connection: office, model: ends}}",
        asks("a", "office"),
        asks("other", "spare"),
        asks("b", "office", "two"),
        "go: {kind: call, call: ask, input: {prompt: now?}, output: !str }",
        'pick: {kind: code, depends_on: [go], output: !str , code: "return \'office\'"}',
        'next: {kind: agent, prompt: hi, llm_config: {connection: !str "${pick.output}", openrouter: {temperature: 0.5}}}',
      ],
      async (at) => {
        for (const name of ["office", "spare"]) await at.save(name, `sk-${name}`, { provider: "openrouter" });
      },
    );
    await rig.save("claude", "sk-c", { provider: "anthropic" });
    await rig.save("codex", "sk-d", { provider: "openrouter", model: "codex-x" });
    rig.vars["OPENROUTER_API_KEY"] = "sk-e";
    await answer("go");
    await rejected(advance({ ...options, onEvent: stopAfter("pick") }));
    expect(await atWork({ office: "claude" })).toEqual(["rebind.provider", "a", "b"]);
    expect(await atWork({ office: "nope" })).toEqual(["rebind.target", "a", "b"]);
    expect(await atWork({ office: "codex" })).toEqual(["rebind.block", "a", "b"]);
    expect(await atWork({ office: "env:OPENROUTER_API_KEY" })).toEqual(["rebind.model", "a", "b"]);
    expect(await atWork({ spare: "claude" })).toEqual(["rebind.provider", "other"]);
    // The entry that is refused is the one whose agents are listed.
    expect(await atWork({ office: "office", spare: "claude" })).toEqual(["rebind.provider", "other"]);
    expect(await atWork({ never: "office" })).toEqual(["rebind.unknown_name"]);
    expect(await atWork({ "two words": "office" })).toEqual(["rebind.name"]);
    const { connections: _, ...own } = options.models;
    expect(await atWork({ office: "claude" }, own)).toEqual(["rebind.models"]);
  });

  test("are the rest once one is to end on its interrupt, and the rebind goes through once each is", async () => {
    const { rig, options, atWork } = await asked([asks("a", "office"), asks("b", "office", "two")], (at) => at.save("office", "sk-a"));
    await rig.subscribe("plan");
    const rebind = { office: "plan" };
    expect(await atWork(rebind)).toEqual(["rebind.method", "a", "b"]);
    await interrupt(rig.log, "one", { env: rig.env });
    expect(await atWork(rebind)).toEqual(["rebind.method", "b"]);
    await interrupt(rig.log, "two", { env: rig.env });
    expect((await advance({ ...options, rebind })).status).toBe("succeeded");
    expect(rig.rebound()).toHaveLength(1);
  });

  test("have those beside the one in the middle of its tool calls with manual thinking", async () => {
    const add = (at: Rig) => at.save("office", "sk-a", { provider: "anthropic", model: "m-x" });
    const { rig, options, atWork } = await asked([asks("a", "office"), asks("b", "office", "two", `model: m-x, ${MANUAL}`)], add);
    await rig.save("spare", "sk-b", { provider: "anthropic" });
    expect(await atWork({ office: "spare" })).toEqual(["rebind.thinking", "a", "b"]);
    await interrupt(rig.log, "two", { env: rig.env });
    expect((await advance({ ...options, rebind: { office: "spare" } })).status).toBe("waiting");
  });

  test("have one inside another's tool call, which the other's interrupt ends too", async () => {
    const rig = new Rig();
    for (const name of ["work", "office"]) await rig.save(name, `sk-${name}`);
    const models = recording(rig.env, (sent, count) => (count === 1 ? toolReply("sub", '{"v":"z"}') : asksAfterReasoning()));
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const flow = await loadFlow(
      "id: f\nname: f\ninput:\n  notes: !Inbox(str)\ndefs:\n  sub:\n    description: a helper\n    input: {v: !str }\n    nodes:\n" +
        `      ${asking("x", "{connection: office}")}\n    output: !str \${x.output}\n` +
        'nodes:\n  c: {kind: agent, prompt: hi, tools: [sub], steer_inbox: "${input.notes}", llm_config: {connection: work}, output: !Optional(str) }\noutput: ${c.output}\n',
    );
    await runFlow(flow, {}, options);
    await replaced["a ChatGPT login"](rig);
    expect(await refusal(options, { office: "office" })).toMatchObject({ code: "rebind.method", atWork: ["c/sub#0/x"] });
    await interrupt(rig.log, "notes", { env: rig.env });
    expect((await advance({ ...options, rebind: { office: "office" } })).status).toBe("succeeded");
  });
});

describe("a refusal that lists no agent at work", () => {
  const none = { code: "rebind.provider", atWork: [] };
  const rebind = { office: "office" };

  // So a host can't take an empty list to mean that no interrupt helps.
  test("doesn't last when an interrupt ends the turn that stopped on the old provider", async () => {
    const { rig, models, options, say } = await chatting(PICK, orClaude(answers("from the key")));
    const pick = { connection: "office", provider: "openai", model: "gpt-x" };
    await say("one", null, pick);
    await replaced["another provider's key"](rig);
    expect(await rejected(say("two", null, pick))).toBeInstanceOf(ConnectionFault);
    const refused = await refusal(options, rebind);
    expect(refused).toMatchObject(none);
    expect(refused.message).toContain("node 'turns#1/reply' asks for provider openai");
    expect((await interrupt(rig.log, "notes", { env: rig.env, until: "now" })).nodes).toEqual(["turns#1/reply"]);
    expect((await advance({ ...options, rebind })).status).toBe("waiting");
    expect((await say("three", null, { connection: "office", provider: "anthropic", model: "claude-test" })).status).toBe("succeeded");
    expect(sentTo(models)).toEqual([["api.openai.com", "sk-a"], ["api.anthropic.com", "sk-c"]]);
  });

  test("doesn't last when a branch leaves out the agent that asks for the old provider", async () => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const models = recording(rig.env, orClaude(answers("office")));
    const options = { log: rig.log, env: rig.env, models, tools: { ask: async () => pending() } };
    const flow = await flowOf(
      "a: {kind: agent, prompt: hi, llm_config: {connection: office}}",
      "go: {kind: call, call: ask, depends_on: [a], input: {prompt: now?}, output: !str }",
      "gate: {kind: case, cases: [{when: \"go.output == 'yes'\", then: fixed}], else: free}",
      "fixed: {kind: agent, prompt: hi, llm_config: {connection: office}}",
      'free: {kind: agent, prompt: hi, llm_config: {connection: !str "${a.output}"}}',
    );
    const { waits } = await runFlow(flow, {}, options);
    await replaced["another provider's key"](rig);
    const refused = await refusal(options, rebind);
    expect(refused).toMatchObject(none);
    expect(refused.message).toContain("node 'fixed' asks for provider openai");
    await complete(rig.log, waits[0]!.callId!, { output: "no" }, { env: rig.env });
    expect(await rejected(advance(options))).toBeInstanceOf(ConnectionFault);
    expect((await advance({ ...options, rebind })).output).toBe("from claude");
  });

  test("lasts for a chat whose provider run start fixed, once its turn is interrupted", async () => {
    const { rig, options, say } = await chatting("{connection: office}", asksAfterReasoning);
    await say("one");
    await replaced["another provider's key"](rig);
    expect(await refusal(options, rebind)).toMatchObject({ code: "rebind.provider", atWork: ["turns#0/reply"] });
    await interrupt(rig.log, "notes", { env: rig.env });
    expect(await refusal(options, rebind)).toMatchObject(none);
    expect((await advance(options)).status).toBe("waiting");
    const refused = await refusal(options, rebind);
    expect(refused).toMatchObject(none);
    expect(refused.message).toContain("node 'turns/reply' asks for provider openai");
  });
});

// --- the provider the flow writes -------------------------------------------- //

describe("the provider the flow writes for an agent, which a refusal holds", () => {
  /** A flow whose `a` asks the user on `config`, before its `nodes`. Its def `sub`, with the layer `layer`, has an agent on `x`. */
  const then = (config: string, nodes: string[], { flow = "{}", layer = "{}", x = "{}" } = {}) =>
    loadFlow(`id: f
name: f
llm_config: ${flow}
defs:
  sub:
    description: a helper
    input: {v: !str z}
    llm_config: ${layer}
    nodes:
      x: {kind: agent, prompt: hi, llm_config: ${x}}
    output: {v: "\${x.output}"}
nodes:
  ${asking("a", config)}
${nodes.map((node) => `  ${node}\n`).join("")}output: \${a.output}
`);
  const agent = (config: string, id = "b") => `${id}: {kind: agent, prompt: hi, depends_on: [a], llm_config: ${config}}`;
  const CALL = "c: {kind: call, call: sub, depends_on: [a]}";
  const ITEMS = 'c: {kind: map, over: [p, q], call: sub, input: {v: "${item}"}, depends_on: [a]}';
  const TURNS = "c: {kind: loop, times: 2, call: sub, input: {v: z}, depends_on: [a]}";
  const TOOL = "c: {kind: agent, prompt: hi, tools: [sub], depends_on: [a]}";
  const OWN = { x: "{provider: openai}" };

  /** How a new run of `flow`, its log beside the run's, is refused, or stopped at its first call. */
  const anew = (flow: Awaited<ReturnType<typeof then>>, options: Parameters<typeof runFlow>[2] & { log: string }) =>
    rejected(runFlow(flow, {}, { ...options, log: `${options.log}2`, onEvent: stopAtCall }));
  const unavailable = { name: "ConnectionUnavailable", reason: "other_provider", writtenProvider: "openai" };

  type Written = [what: string, flow: Parameters<typeof then>, written: "openai" | null];
  // Each run starts on the connection `office`, an OpenAI key, and stays at `a`, which is at work there and is named.
  test.each<Written>([
    ["a later agent's, though the one at work takes any", ["{}", [agent("{provider: openai}")]], "openai"],
    ["that of the agent at work", ["{provider: openai}", []], "openai"],
    ["a later agent's, its model a value", ["{}", [agent('{provider: openai, model: !str "${a.output}"}')]], "openai"],
    ["its flow's", ["{}", [], { flow: "{provider: openai}" }], "openai"],
    ["none: none writes one", ["{}", [agent("{}")]], null],
    ["none: a value gives it", ["{}", [agent('{provider: !str "${a.output}"}')]], null],
    ["none: the later agent's connection is a value, so it may ask for another", ["{}", [agent('{connection: !str "${a.output}", provider: openai}')]], null],
    ["none: the agent that writes one is on another name", ["{}", [agent("{connection: spare, provider: openai}")]], null],
    ["none: those it is written for inherit nothing", ["{inherit: false, connection: office}", [agent("{inherit: false, connection: office}")], { flow: "{provider: openai}" }], null],
    ["an agent's of a flow called later", ["{}", [CALL], OWN], "openai"],
    ["that of a flow called later", ["{}", [CALL], { layer: "{provider: openai}" }], "openai"],
    ["an agent's of a flow called later, its model a value", ["{}", [CALL], { x: '{provider: openai, model: "${input.v}"}' }], "openai"],
    ["none: that flow's connection is a value", ["{}", [CALL], { layer: "{provider: openai}", x: '{connection: "${input.v}"}' }], null],
    ["an agent's of a later map", ["{}", [ITEMS], OWN], "openai"],
    ["an agent's of a later loop", ["{}", [TURNS], OWN], "openai"],
    ["an agent's of a flow that a later agent has as a tool", ["{}", [TOOL], OWN], "openai"],
  ])("%s: just when a new run can't start on that connection either", async (_, parts, written) => {
    const rig = new Rig();
    for (const name of ["office", "spare"]) await rig.save(name, `sk-${name}`);
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, asksAfterReasoning), tools: { ask_user: async () => pending() } };
    const flow = await then(...parts);
    const start = { ...options, llmConfig: { connection: "office" } };
    expect((await runFlow(flow, {}, start)).status).toBe("waiting");
    await replaced["another provider's key"](rig);
    const error = await refusal(options, { office: "office" });
    expect(error).toMatchObject({ code: "rebind.provider", atWork: ["a"], writtenProvider: written });
    expect(error.message).toContain("node 'a' is in the middle of its work on a connection of provider openai");
    expect(rig.text()).not.toContain("written_provider");
    expect(await anew(flow, start)).toMatchObject(written === null ? { message: "host stopped" } : unavailable);
  });

  /** The provider that the refusal of `rebind` holds, with its code and the node its message names. */
  const says = async (options: Parameters<typeof advance>[0], rebind: Record<string, string>) => {
    const { code, message, writtenProvider } = await refusal(options, rebind);
    return [code, /node '([^']+)'/.exec(message)?.[1] ?? null, writtenProvider];
  };

  const WRITES = "b: {kind: agent, prompt: hi, llm_config: {connection: office, provider: openai}}";
  test.each<[string, string[], number]>([
    ["has ended", [WRITES, "a: {kind: agent, prompt: hi, depends_on: [b], tools: [ask_user], llm_config: {connection: office}}"], 2],
    [
      "a branch left out",
      ["pick: {kind: code, output: !bool , code: return true}", "gate: {kind: case, cases: [{when: pick.output, then: a}], else: b}", WRITES, asking("a", "{connection: office}")],
      1,
    ],
  ])("is also that of an agent that %s, as a new run checks it", async (_, nodes, call) => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const models = recording(rig.env, (sent, count) => (count === call ? asksAfterReasoning() : answers("ok")(sent, count)));
    const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
    const flow = await flowOf(...nodes);
    expect((await runFlow(flow, {}, options)).waits.map(({ node }) => node)).toEqual(["a"]);
    await replaced["another provider's key"](rig);
    expect(await says(options, { office: "office" })).toEqual(["rebind.provider", "a", "openai"]);
    expect(await anew(flow, options)).toMatchObject(unavailable);
  });

  test.each([
    ["at work there, in an item of a map", "map, over: [p, q]", '{provider: openai, connection: !str "${pick.output}"}', "{connection: office}", "c#0/x"],
    ["that starts there later, in a call", "call", "{connection: office}", '{connection: office, provider: openai, model: !str "${x.output}"}', "c/x"],
  ])("is that of an agent in a flow that has begun: %s", async (_, kind, x, y, named) => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, asksAfterReasoning), tools: { ask_user: async () => pending() } };
    const flow = await loadFlow(
      "id: f\nname: f\ndefs:\n  sub:\n    input: {v: !str }\n    nodes:\n" +
        `      pick: {kind: code, output: !str , code: "return 'office'"}\n      ${asking("x", x)}\n` +
        `      y: {kind: agent, prompt: hi, depends_on: [x], llm_config: ${y}}\n    output: !str \${y.output}\n` +
        `nodes:\n  c: {kind: ${kind}, call: sub, input: {v: z}}\noutput: \${c.output}\n`,
    );
    expect((await runFlow(flow, {}, options)).status).toBe("waiting");
    await replaced["another provider's key"](rig);
    expect(await says(options, { office: "office" })).toEqual(["rebind.provider", named, "openai"]);
  });

  test("is there whatever the code, and only for the entry refused", async () => {
    /** The name `office`, as a value gives it. */
    const value = '{connection: !str "${a.output}"';
    // `a` ended on `office`, of `provider`; `b` is about to start, and `c`, which writes `provider`, starts after it.
    const before = async (provider: string, b: string, c = `{connection: office, provider: ${provider}}`) => {
      const rig = new Rig({ XAI_API_KEY: "sk-x" });
      await rig.save("office", "sk-a", { provider });
      for (const name of ["spare", "later"]) await rig.save(name, `sk-${name}`);
      const options = { log: rig.log, env: rig.env, models: recording(rig.env, orClaude(answers("office"), "office")) };
      const nodes = ["a: {kind: agent, prompt: hi, llm_config: {connection: office}}", agent(b), agent(c, "c").replace("[a]", "[b]")];
      await rejected(runFlow(await flowOf(...nodes), {}, { ...options, onEvent: stopAfter("a") }));
      await rig.save("claude", "sk-c", { provider: "anthropic", model: "claude-test" });
      await rig.subscribe("plan");
      return options;
    };
    const given = await before("openai", `${value}, provider: openai, model: gpt-x}`, "{connection: spare}");
    expect(await says(given, { office: "claude" })).toEqual(["rebind.provider", "b", "openai"]);
    const model = await before("openai", `${value}}`);
    expect(await says(model, { office: "env:XAI_API_KEY" })).toEqual(["rebind.model", "b", "openai"]);
    const block = await before("anthropic", `${value}, openai: {temperature: 0.5}}`);
    expect(await says(block, { office: "plan" })).toEqual(["rebind.block", "b", "anthropic"]);
    // One that fits is no reason, nor is one that asks for another name.
    const fits = await before("openai", `${value}, openai: {temperature: 0.5}}`);
    expect(await says(fits, { office: "plan" })).toEqual(["rebind.block", "b", null]);
    expect(await says(fits, { office: "claude", spare: "claude" })).toEqual(["rebind.provider", "c", "openai"]);
    // Only a later agent asks for this name, so it can't be rebound yet, and that connection wouldn't do either.
    const later = await before("openai", `${value}}`, "{connection: later, provider: openai}");
    expect(await says(later, { later: "claude" })).toEqual(["rebind.unknown_name", null, "openai"]);
    for (const target of ["spare", "nope"]) expect(await says(later, { later: target })).toEqual(["rebind.unknown_name", null, null]);
    expect(await says(later, { never: "claude" })).toEqual(["rebind.unknown_name", null, null]);
    // There is no connection to compare with.
    expect(await says(model, { office: "nope" })).toEqual(["rebind.target", null, null]);
    expect(await says(model, { "two words": "claude" })).toEqual(["rebind.name", null, null]);
    const { connections: _, ...own } = model.models;
    expect(await says({ ...model, models: own }, { office: "claude" })).toEqual(["rebind.models", null, null]);
  });

  test("may be there though a new run works, as that agent finds another login of its provider", async () => {
    const rig = new Rig();
    // Saved first, so it is OpenAI's default login.
    for (const name of ["spare", "office"]) await rig.save(name, `sk-${name}`);
    const models = recording(rig.env, orClaude(answers("ok"), "ok"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await flowOf("a: {kind: agent, prompt: hi}", agent("{provider: openai}"));
    await rejected(runFlow(flow, {}, { ...options, llmConfig: { connection: "office", provider: "openai" }, onEvent: stopAfter("a") }));
    await replaced["another provider's key"](rig);
    expect(await says(options, { office: "office" })).toEqual(["rebind.provider", "b", "openai"]);
    // `b` writes another provider than it inherits, so it asks for that provider's default login.
    const llmConfig = { connection: "office", provider: "anthropic" };
    expect((await runFlow(flow, {}, { ...options, log: `${rig.log}2`, llmConfig })).status).toBe("succeeded");
    expect(sentTo(models).slice(1)).toEqual([["api.anthropic.com", "sk-c"], ["api.openai.com", "sk-spare"]]);
  });

  test.each(["b/x", "b#1"])("is that of an agent with an id only code can give, %s, also in a fault", async (id) => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const nodes = [["a", { connection: "office" }], [id, { connection: "office", provider: "openai" }]] as const;
    const flow = new ComposedFlow(graph(nodes.map(([each, llmConfig]) => new AgentNode(each, { prompt: "hi", llmConfig })), [["__start__", "a"], ["a", id], [id, "__end__"]]));
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, answers("ok")), flow };
    const { flow: _, ...start } = options;
    await rejected(runFlow(flow, {}, { ...start, onEvent: stopAfter("a") }));
    await replaced["another provider's key"](rig);
    expect(await says(options, { office: "office" })).toEqual(["rebind.provider", id, "openai"]);
    expect(await rejected(advance(options))).toMatchObject({ code: "provider.connection_changed", writtenProvider: "openai" });
  });

  test("is none for another login method, which every provider written fits", async () => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const options = { log: rig.log, env: rig.env, models: recording(rig.env, asksAfterReasoning), tools: { ask_user: async () => pending() } };
    await runFlow(await then("{connection: office, provider: openai}", []), {}, options);
    await replaced["a ChatGPT login"](rig);
    expect(await says(options, { office: "office" })).toEqual(["rebind.method", "a", null]);
  });
});

test("an agent in flight that started on a host's own model holds the name to its provider alone", async () => {
  const rig = new Rig();
  const own = new ScriptedModel([callReply(["ask_user", { question: "Go?" }, "call_1"])], { provider: "openai", model: "gpt-x" });
  const options = { log: rig.log, env: rig.env, tools: { ask_user: async () => pending() } };
  const { waits } = await runFlow(await flowOf(asking("a", "{connection: office, provider: openai, model: gpt-x}")), {}, { ...options, models: serving(own) });
  expect(rig.steps("llm_config").map((step) => step["effective_llm_config"]["_connection"])).toEqual([null]);
  // Nothing has bound the name, and while its question is open the agent doesn't ask for it again.
  const bindable = { ...options, models: recording(rig.env, answers("done")) };
  expect(await refusal(bindable, { office: "office" })).toMatchObject({ code: "rebind.unknown_name", atWork: ["a"] });
  await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
  await rig.subscribe("plan");
  await rig.save("claude", "sk-c", { provider: "anthropic", model: "claude-test" });
  const models = recording(rig.env, answers("done"));
  expect(await refused(rig, { ...options, models }, { office: "claude" }, "rebind.provider")).toContain(
    "node 'a' is in the middle of its work on a connection of provider openai, and that one's is anthropic",
  );
  expect((await advance({ ...options, models, rebind: { office: "plan" } })).output).toBe("done");
  expect(sentTo(models)).toEqual([["chatgpt.com", "at-plan"]]);
});

test.each([
  ["the name", 'connection: !str "${pick.output}", provider: openai, model: gpt-x'],
  ["its provider's default", 'provider: openai, model: !str "${pick.output}"'],
])("an agent that waits since a start on a host's own model, asking for %s, holds it to its provider alone", async (_, config) => {
  const rig = new Rig();
  await rig.save("office", "sk-a");
  const own = new ScriptedModel([callReply(["ask_user", { question: "Go?" }, "call_1"])], { provider: "openai", model: "gpt-x" });
  const options = { log: rig.log, env: rig.env, tools: { ask_user: async () => pending() } };
  const flow = await flowOf(
    'pick: {kind: code, output: !str , code: "return \'office\'"}',
    `a: {kind: agent, prompt: hi, tools: [ask_user], llm_config: {${config}}}`,
    "go: {kind: call, call: ask, input: {prompt: now?}, output: !str }",
    'b: {kind: agent, prompt: hi, depends_on: [go], llm_config: {connection: !str "${pick.output}"}}',
  );
  const { waits } = await runFlow(flow, {}, { ...options, llmConfig: { provider: "openai" }, models: serving(own) });
  const answer = (node: string) => complete(rig.log, waits.find((each) => each.node === node)!.callId!, { output: "yes" }, { env: rig.env });
  // Another agent binds the name, while `a` still waits.
  const models = recording(rig.env, orClaude(answers("done")));
  await answer("go");
  expect((await advance({ ...options, models })).status).toBe("waiting");
  expect(rig.steps("llm_config").map((step) => step["effective_llm_config"]["_connection"]?.name ?? null)).toEqual([null, "office"]);
  await rig.save("claude", "sk-c", { provider: "anthropic", model: "claude-test" });
  expect(await refused(rig, { ...options, models }, { office: "claude" }, "rebind.provider")).toContain(
    "node 'a' is in the middle of its work on a connection of provider openai, and that one's is anthropic",
  );
  await rig.subscribe("plan");
  expect((await advance({ ...options, models, rebind: { office: "plan" } })).status).toBe("waiting");
  await answer("a");
  const result = await advance({ ...options, models });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(sentTo(models).at(-1)).toEqual(["chatgpt.com", "at-plan"]);
});

describe("what the next agent asks for, on another provider", () => {
  /** A run whose agent `a` ended on `office`, of `provider`, and whose `nodes` start after it. */
  async function ended(provider: string, ...nodes: string[]) {
    const rig = new Rig();
    await rig.save("office", "sk-a", { provider });
    const models = recording(rig.env, orClaude(answers("office"), "office"));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await flowOf("a: {kind: agent, prompt: hi, llm_config: {connection: office}}", ...nodes);
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("a") }));
    return { rig, models, options };
  }

  test("a provider option the new connection's API refuses, though the old one was another provider's", async () => {
    const { rig, options } = await ended(
      "anthropic",
      'b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: !str "${a.output}", openai: {temperature: 0.5}}}',
    );
    await rig.subscribe("plan");
    expect(await refused(rig, options, { office: "plan" }, "rebind.block")).toContain("node 'b' llm_config.openai");
    await rig.save("key", "sk-b");
    expect((await advance({ ...options, rebind: { office: "key" } })).output).toBe("office");
  });

  test("a provider option that did nothing on the old provider, and that no connection of the new one takes", async () => {
    const { rig, models, options } = await ended(
      "openai",
      'b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: !str "${a.output}", model: codex-x, openrouter: {temperature: 0.5}}}',
    );
    await rig.save("router", "sk-b", { provider: "openrouter" });
    expect(await refused(rig, options, { office: "router" }, "rebind.block")).toContain("node 'b' llm_config.openrouter");
    expect((await advance(options)).output).toBe("office");
    expect(sentTo(models)).toEqual(Array(2).fill(["api.openai.com", "sk-a"]));
  });

  test("a later agent that names only the provider gets its default connection, so it holds that one to it", async () => {
    const { rig, options } = await ended(
      "openai",
      'b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: !str "${a.output}"}}',
      "c: {kind: agent, prompt: hi, depends_on: [b], llm_config: {provider: openai, model: gpt-x}}",
    );
    await rig.save("claude", "sk-c", { provider: "anthropic", model: "claude-test" });
    expect(await refused(rig, options, { office: "claude" }, "rebind.provider")).toContain("node 'c' asks for provider openai");
    // With another default for the provider, nothing later asks for the name.
    await rig.save("spare", "sk-b");
    await rig.store.setDefault("spare", { providerOnly: true });
    const result = await advance({ ...options, rebind: { office: "claude" } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    expect(rig.bound().map(([name, now]) => [name, now])).toEqual([["office", "office"], ["office", "claude"], ["spare", "spare"]]);
  });

  test("an agent that has ended, its provider set, asks for nothing more", async () => {
    const rig = new Rig();
    await rig.save("office", "sk-a");
    const models = recording(rig.env, orClaude(answers("office")));
    const options = { log: rig.log, env: rig.env, models };
    const flow = await flowOf(
      "a: {kind: agent, prompt: hi, llm_config: {connection: office, provider: openai, model: gpt-x}}",
      'b: {kind: agent, prompt: hi, depends_on: [a], llm_config: {connection: !str "${a.output}"}}',
    );
    await rejected(runFlow(flow, {}, { ...options, onEvent: stopAfter("a") }));
    await replaced["another provider's key"](rig);
    expect((await advance({ ...options, rebind: { office: "office" } })).output).toBe("from claude");
  });
});

// --- crashes ---------------------------------------------------------------- //

test("a crash at any record of a rebound resume: the same rebind goes on, recorded once", async () => {
  const { rig, options } = await answered([asking("a", "{connection: work}")], async (at) => {
    await at.store.remove("work");
    await at.save("work", "sk-b");
  });
  const start = rig.text();
  const rebind = { work: "work" };
  expect((await advance({ ...options, rebind })).output).toBe("done");
  const [from, to] = [start.trimEnd().split("\n").length, rig.records().length];
  for (let k = from; k < to; k++) {
    writeFileSync(rig.log, start);
    await crashAfter(k, () => advance({ ...options, rebind }));
    const result = await advance({ ...options, rebind });
    expect([k, result.status, result.output]).toEqual([k, "succeeded", "done"]);
    expect([k, rig.rebound().length]).toEqual([k, 1]);
  }
});

test.each([
  ["a turn that starts on a ChatGPT login where the last had a key", false, "a ChatGPT login"],
  ["a turn that ends on its interrupt, its connection another provider's now", true, "another provider's key"],
] as const)("a crash at any record of it: %s", async (_, cut, kind) => {
  const reply: Replier = orClaude((sent, count) => (cut && count === 1 ? asksAfterReasoning() : answers("done")(sent, 1)));
  const { rig, options, say } = await chatting(PICKED, reply);
  await say("one");
  await replaced[kind](rig);
  if (cut) await interrupt(rig.log, "notes", { env: rig.env });
  else await rejected(say("two"));
  const start = rig.text();
  const rebind = { office: "office" };
  expect((await advance({ ...options, rebind })).status).toBe("waiting");
  const [from, to] = [start.trimEnd().split("\n").length, rig.records().length];
  const outcome = () => [rig.rebound().length, rig.steps("model_call").length, rig.steps("interrupted").length];
  const whole = outcome();
  for (let k = from; k < to; k++) {
    // Once the rebind is recorded, the resume needs none; given again, it changes nothing.
    for (const again of k === from ? [rebind] : [rebind, null]) {
      writeFileSync(rig.log, start);
      await crashAfter(k, () => advance({ ...options, rebind }));
      const result = await advance({ ...options, rebind: again });
      expect([k, result.status, result.failure?.message]).toEqual([k, "waiting", undefined]);
      expect([k, ...outcome()]).toEqual([k, ...whole]);
    }
  }
});

test("a finished run has nothing to rebind: it gives its result, however it ended", async () => {
  for (const end of ["succeeded", "cancelled"] as const) {
    const { rig, options } = await answered([asking("a", "{connection: work}")]);
    if (end === "cancelled") await cancel(rig.log, { env: rig.env });
    else await advance(options);
    const before = rig.text();
    for (const rebind of [{ work: "work" }, { work: "nope" }] as Record<string, string>[]) {
      expect((await advance({ ...options, rebind })).status).toBe(end);
    }
    // A form no run takes is still the caller's mistake.
    expect(await rejected(advance({ ...options, rebind: ["work"] as never }))).toBeInstanceOf(TypeError);
    expect(rig.text()).toBe(before);
    expect(inspectRun(rig.log)).toMatchObject({ status: end, stop: null });
  }
});

test.each([
  ["a saved one", "work-2", "put back the login file that held it (a login added again is another connection)"],
  ["a key variable", "env:OPENAI_API_KEY", "set OPENAI_API_KEY and its endpoint as they were"],
])("a connection lost after a rebind, %s: the message names it too, and what puts it back", async (_, target, fix) => {
  const { rig, options } = await answered([asking("a", "{connection: work}")], (at) => {
    at.vars["OPENAI_API_KEY"] = "sk-env";
    return at.save("work-2", "sk-b");
  });
  await crashAfter(rig.records().length + 1, () => advance({ ...options, rebind: { work: target } }));
  expect(rig.rebound()).toHaveLength(1);
  delete rig.vars["OPENAI_API_KEY"];
  await rig.store.remove("work-2");
  // `work` is still there, and isn't what is missing.
  expect(await rejected(advance(options))).toMatchObject({
    code: "provider.connection_missing",
    connection: "work",
    standsFor: target,
    message:
      `connection 'work', which stands for '${target}', is gone; ${fix}, or rebind it to another connection`,
  });
  if (target !== "work-2") return;
  await rig.save("work-2", "sk-c");
  expect(await rejected(advance(options))).toMatchObject({
    code: "provider.connection_changed",
    message: expect.stringContaining("connection 'work', which stands for 'work-2', changed since the run bound it; put back"),
  });
});

test("a connection lost between a rebound start and its call is named as it is at a start", async () => {
  const { rig, options, models } = await answered([asking("a", "{connection: work}")], (at) => at.save("work-2", "sk-b"));
  const createModel: typeof models.createModel = async (config, given) => {
    await rig.store.remove("work-2");
    return models.createModel(config, given);
  };
  expect(await rejected(advance({ ...options, models: { ...models, createModel }, rebind: { work: "work-2" } }))).toMatchObject({
    code: "provider.connection_missing",
    connection: "work",
    message: expect.stringContaining("connection 'work', which stands for 'work-2', is gone"),
  });
  expect((await advance({ ...options, rebind: { work: "work" } })).output).toBe("done");
});
