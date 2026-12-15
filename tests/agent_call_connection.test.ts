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
import { recording, serving, textReply, toolReply } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-agent-call-connection-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let rigs = 0;
const newRig = (vars: Record<string, string> = {}) => new ConnectionRig(join(dir, String(rigs++)), vars);

/** A flow whose agent answers on `config`, after it asks the user when `asks`. */
const flowOn = (config: string, asks = false) =>
  loadFlow(`id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi${asks ? ", tools: [ask_user]" : ""}, llm_config: ${config}}\noutput: \${a.output}\n`);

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

test("a field a log's connection record shouldn't hold isn't shown", async () => {
  const rig = newRig();
  await saveFull(rig, "work", "https://a.example/v1");
  await runFlow(await flowOn("{connection: work}"), {}, { log: rig.log, env: rig.env, models: recording(rig.env, answers("done")) });
  const edited = rig.text().replace('"_connection":{', '"_connection":{"api_key":"sk-planted-0e4b",');
  expect(edited).toContain("sk-planted-0e4b");
  writeFileSync(rig.log, edited);
  const [entry] = agentCalls(rig.log);
  expect(Object.keys(entry!.connection!).sort()).toEqual(["endpoint", "headerNames", "id", "method", "name", "organization", "project", "provider"]);
  expect(JSON.stringify(entry)).not.toContain("sk-planted-0e4b");
});
