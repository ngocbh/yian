/**
 * `agentCalls` and `agentCall` say which connection each AGENT model call used, as the start before it
 * recorded it: the log's record, whatever the saved connections hold now, and never a key or a header's value.
 */

import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, expect, test } from "bun:test";

import { loadFlow } from "../src/compose/loader.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { ApiKeyCredentials } from "../src/llm_clients/auth/index.ts";
import { advance, type AgentCallConnection, agentCall, agentCalls, complete, runFlow } from "../src/run.ts";
import { pending } from "../src/tools/context.ts";
import { answers, ConnectionRig } from "./helpers/connection_rig.ts";
import { recording, responsesText, serving, textReply, toolReply } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-agent-call-connection-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;
const newRig = (vars: Record<string, string> = {}) => new ConnectionRig(join(dir, String(rigs++)), vars);

/** A flow whose agent answers on `config`, after it asks the user when `asks`; `output` is its type, when it isn't text. */
const flowOn = (config: string, asks = false, output = "str") =>
  loadFlow(`id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi${asks ? ", tools: [ask_user]" : ""}, output: !${output} , llm_config: ${config}}\noutput: \${a.output}\n`);

/** Save `name` to OpenAI at `endpoint`, with an organization, a project and a header; return its id. */
async function saveFull(rig: ConnectionRig, name: string, endpoint: string): Promise<string> {
  const credentials = new ApiKeyCredentials(`sk-${name}-5a1f`, { "X-Gateway": `gw-${name}-77b2` });
  const fields = { provider: "openai", credentials, model: "gpt-x", endpoint, organization: "org-a", project: "proj-a" };
  return (await rig.store.add(name, fields)).connection.id;
}

/** What a view shows of the saved connection `name` with `id`, as `saveFull` saved it. */
const fullView = (name: string, id: string, endpoint: string): AgentCallConnection => ({
  name,
  id,
  provider: "openai",
  method: "api_key",
  endpoint,
  organization: "org-a",
  project: "proj-a",
  headerNames: ["X-Gateway"],
});

/** Each call's connection, as `agentCalls` lists it and as `agentCall` shows it. */
async function connections(rig: ConnectionRig): Promise<[(AgentCallConnection | null)[], (AgentCallConnection | null)[]]> {
  const listed = agentCalls(rig.log);
  const views = await Promise.all(listed.map((call) => agentCall(rig.log, call, { env: rig.env })));
  return [listed.map(({ connection }) => connection), views.map(({ connection }) => connection)];
}

test("a call on a saved connection shows it as the log recorded it, with no key or header value, though the store changed since", async () => {
  const rig = newRig();
  const id = await saveFull(rig, "work", "https://a.example/v1");
  const result = await runFlow(await flowOn("{connection: work}"), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) });
  expect(result.status, result.failure?.message).toBe("succeeded");

  await rig.store.remove("work");
  await saveFull(rig, "work", "https://b.example/v1");
  const shown = fullView("work", id, "https://a.example/v1");
  expect(await connections(rig)).toEqual([[shown], [shown]]);
  const views = [agentCalls(rig.log), await agentCall(rig.log, agentCalls(rig.log)[0]!, { env: rig.env })];
  const text = JSON.stringify(views, (_, value) => (typeof value === "bigint" ? String(value) : value));
  for (const secret of ["sk-work-5a1f", "gw-work-77b2"]) expect(text).not.toContain(secret);
});

test.each([
  ["a saved connection", "{connection: work}", toolReply("ScalarWrapper", '{"value": 3}')],
  ["a saved connection, asked in the prompt", "{connection: work, structured_output: prompt}", responsesText('{"value": 3}')],
  ["the environment's key", "{provider: openai, model: gpt-x}", toolReply("ScalarWrapper", '{"value": 3}')],
])("a structured call on %s shows its request with the login there, replaced, gone and unreadable", async (_, config, reply) => {
  const rig = newRig({ OPENAI_API_KEY: "sk-env-3c9d" });
  await saveFull(rig, "work", "https://a.example/v1");
  const models = recording(rig.env, reply);
  const result = await runFlow(await flowOn(config, false, "int"), {}, { log: rig.log, env: rig.env, models });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const [call] = agentCalls(rig.log);
  expect(call!.purpose).not.toBe("chat");
  const text = async () => {
    const view = await agentCall(rig.log, call!, { env: rig.env });
    expect([view.unrebuilt, view.digestMismatch]).toEqual([null, false]);
    return JSON.stringify(view, (_key, value) => (typeof value === "bigint" ? String(value) : value));
  };

  const shown = await text();
  for (const secret of ["sk-work-5a1f", "gw-work-77b2", "sk-env-3c9d"]) expect(shown).not.toContain(secret);
  await rig.store.remove("work");
  await rig.save("work", "sk-b", { provider: "anthropic", model: "claude-test" });
  rig.vars["OPENAI_API_KEY"] = "sk-other";
  expect(await text()).toBe(shown);
  await rig.store.remove("work");
  delete rig.vars["OPENAI_API_KEY"];
  expect(await text()).toBe(shown);
  rig.spoil();
  expect(await text()).toBe(shown);
  expect(models.requests).toHaveLength(1);
});

test("a call on the environment's key shows that connection", async () => {
  const rig = newRig({ OPENAI_API_KEY: "sk-env-3c9d" });
  const result = await runFlow(await flowOn("{provider: openai, model: gpt-x}"), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const [[listed], [viewed]] = await connections(rig);
  expect(listed).toEqual({
    name: "env:OPENAI_API_KEY",
    id: expect.stringMatching(/^env_[0-9a-f]{32}$/),
    provider: "openai",
    method: "api_key",
    endpoint: "https://api.openai.com/v1",
    organization: null,
    project: null,
    headerNames: [],
  });
  expect(viewed).toEqual(listed!);
  expect(JSON.stringify(agentCalls(rig.log))).not.toContain("sk-env-3c9d");
});

test("a call on a test's own model has no connection", async () => {
  const rig = newRig();
  const model = new ScriptedModel([textReply("done")], { provider: "anthropic", model: "claude-test" });
  const result = await runFlow(await flowOn("{provider: anthropic, model: claude-test}"), {}, { log: rig.log, env: rig.env, models: serving(model) });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect(await connections(rig)).toEqual([[null], [null]]);
});

test.each([
  ["resumed on the same connection", null],
  ["resumed with its name rebound to another", "work-2"],
])("a run %s: each call shows the connection its own start bound", async (_, rebound) => {
  const rig = newRig();
  const first = await saveFull(rig, "work", "https://a.example/v1");
  const models = recording(rig.env, (sent, count) => (count === 1 ? toolReply("ask_user", '{"question": "Go?"}') : answers("done")(sent, count)));
  const options = { log: rig.log, env: rig.env, models, tools: { ask_user: async () => pending() } };
  const { waits } = await runFlow(await flowOn("{connection: work}", true), {}, options);
  await complete(rig.log, waits[0]!.callId!, { output: "yes" }, { env: rig.env });
  const second = rebound === null ? first : await saveFull(rig, rebound, "https://b.example/v1");

  const result = await advance({ ...options, ...(rebound === null ? {} : { rebind: { work: rebound } }) });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const shown = [fullView("work", first, "https://a.example/v1"), fullView(rebound ?? "work", second, rebound === null ? "https://a.example/v1" : "https://b.example/v1")];
  expect(await connections(rig)).toEqual([shown, shown]);
});

test.each([
  ["a field of its own", (text: string) => text.replace('"_connection":{', '"_connection":{"api_key":"sk-planted-0e4b",')],
  ["header names that aren't text", (text: string) => text.replace('"header_names":["X-Gateway"]', '"header_names":[{"X-Gateway":"sk-planted-0e4b"}]')],
  ["an organization that isn't text", (text: string) => text.replace('"organization":"org-a"', '"organization":{"api_key":"sk-planted-0e4b"}')],
  ["an endpoint with a password", (text: string) => text.replace('"endpoint":"https://a.example/v1"', '"endpoint":"https://u:sk-planted-0e4b@a.example/v1"')],
  ["an endpoint with a query", (text: string) => text.replace('"endpoint":"https://a.example/v1"', '"endpoint":"https://a.example/v1?key=sk-planted-0e4b"')],
])("a log whose connection record holds %s shows none, and agentCall refuses it as a replay does", async (_, edit) => {
  const rig = newRig();
  await saveFull(rig, "work", "https://a.example/v1");
  await runFlow(await flowOn("{connection: work}"), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) });
  const edited = edit(rig.text());
  expect(edited).toContain("sk-planted-0e4b");
  writeFileSync(rig.log, edited);
  const [entry] = agentCalls(rig.log);
  expect(entry!.connection).toBeNull();
  expect(JSON.stringify(entry)).not.toContain("sk-planted-0e4b");
  const refused = await agentCall(rig.log, entry!, { env: rig.env }).catch((error) => error);
  expect(refused).toBeInstanceOf(RangeError);
  expect(refused.message).toMatch(/Invalid recorded connection \w+$/);
  expect(refused.message).not.toContain("sk-planted-0e4b");
});

// An earlier yian saved such endpoints, which no client can open, and recorded them as a run's.
test.each(["https://10.0.0.300:8000/v1", "https://gpu.123/v1", "https://xn--a.example/v1"])("a log an earlier yian recorded with the endpoint %s still replays and shows it", async (endpoint) => {
  const rig = newRig();
  const id = await saveFull(rig, "work", "https://a.example/v1");
  await runFlow(await flowOn("{connection: work}"), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) });
  writeFileSync(rig.log, rig.text().replaceAll('"endpoint":"https://a.example/v1"', `"endpoint":${JSON.stringify(endpoint)}`));
  const shown = [fullView("work", id, endpoint)];
  expect(await connections(rig)).toEqual([shown, shown]);
});

test("each attempt of a call says its own connection: one that failed, then one after a resume rebound its name", async () => {
  const rig = newRig({ YIAN_MODEL_RETRIES: "1" });
  const first = await saveFull(rig, "work", "https://a.example/v1");
  const spare = await saveFull(rig, "spare", "https://b.example/v1");
  const busy = () => new Response('{"error": {"message": "slow down"}}', { status: 429, headers: { "retry-after": "0" } });
  const models = recording(rig.env, (sent, count) => (count === 1 ? busy() : answers("done")(sent, 1)));
  await runFlow(await flowOn("{connection: work}"), {}, { log: rig.log, env: rig.env, models });
  // Cut right after the failed attempt's step, as a crash there leaves the log.
  const lines = rig.text().split("\n").filter(Boolean);
  const failed = lines.findIndex((line) => line.includes('"kind":"model_call"') && line.includes('"retry_in"'));
  expect(failed).toBeGreaterThan(0);
  writeFileSync(rig.log, `${lines.slice(0, failed + 1).join("\n")}\n`);

  const result = await advance({ log: rig.log, env: rig.env, models: recording(rig.env, answers("done")), rebind: { work: "spare" } });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const [entry] = agentCalls(rig.log);
  const view = await agentCall(rig.log, entry!, { env: rig.env });
  const [before, after] = [fullView("work", first, "https://a.example/v1"), fullView("spare", spare, "https://b.example/v1")];
  expect([entry!.attempts, entry!.connection, view.connection]).toEqual([2, after, after]);
  expect(view.attempts.map(({ error, connection }) => [error === null, connection])).toEqual([[false, before], [true, after]]);
});
