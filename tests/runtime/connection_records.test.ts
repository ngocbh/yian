/**
 * The records of the connections a run binds: the `llm_config` step an agent's start writes, the fault a
 * `connection` stop names, the connections a resume puts in their place and the run start's
 * `own_connections`; and the reducer's table, where a name keeps the connection it bound first.
 */

import { describe, expect, test } from "bun:test";

import type { Connection } from "../../src/llm_clients/connection.ts";
import { AgentNode } from "../../src/nodes/agent/node.ts";
import {
  decodeRecord,
  encodeRecord,
  RecordEnvelope,
  type RunLog,
  RunResumedRecord,
  type RunRecord,
  RunStartedRecord,
  RunStoppedRecord,
  SCHEMA_VERSION,
  type StoppedConnection,
} from "../../src/runtime/log.ts";
import {
  commitPrepared,
  prepareNodeFailed,
  prepareNodeStarted,
  prepareNodeStep,
  prepareRunResumed,
  prepareRunStopped,
  type RunState,
} from "../../src/runtime/state.ts";
import { paramFlow, started, tool } from "../helpers/waits_fixtures.ts";

/** The connection `name` as a start records it; `digit` tells its id from another's. */
const connection = (digit: string, fields: Partial<Connection> = {}): Connection => ({
  name: "work",
  id: `c_${digit.repeat(32)}`,
  provider: "openai",
  method: "api_key",
  endpoint: "https://api.openai.com/v1",
  organization: null,
  project: null,
  header_names: [],
  ...fields,
});

/** An agent's `llm_config` step that requested `name` and bound `bound`. */
const configStep = (bound: unknown, name: unknown = "work", fields: Record<string, unknown> = {}) => ({
  kind: "llm_config",
  effective_llm_config: { provider: "openai", model: "m", ...(bound === null ? {} : { connection: name }), _connection: bound },
  layered_llm_config: null,
  ...fields,
});

/** A run whose agents `a` and `b` started, and a tool `t` beside them. */
function running(): { log: RunLog; state: RunState } {
  const agents = ["a", "b"].map((id) => new AgentNode(id, { prompt: "go" }));
  const { log, state } = started(paramFlow([], ...agents, tool("t", "lookup")));
  for (const id of ["a", "b", "t"]) commitPrepared(log, state, prepareNodeStarted(state, id));
  return { log, state };
}

/** The payload `record` encodes to, as the log holds it. */
const payloadOf = (record: RunRecord) =>
  (JSON.parse(encodeRecord(new RecordEnvelope(SCHEMA_VERSION, "r", 0, record))) as { payload: Record<string, unknown> }).payload;

/** The start of a run with no agent and `fields`. */
const runStarted = (fields: { ownConnections?: boolean; limitedConnections?: boolean } = {}) =>
  new RunStartedRecord({
    flowFingerprint: "a".repeat(64),
    startWiringOverride: {},
    effectiveLlmByStaticPath: {},
    numWorkers: 0,
    ...fields,
  });

/** Decode the line of `record` with `change` made to its payload. */
function decoded<T extends RunRecord>(record: T, change: (payload: Record<string, any>) => void = () => {}): T {
  const line = JSON.parse(encodeRecord(new RecordEnvelope(SCHEMA_VERSION, "r", 0, record)));
  change(line.payload);
  return decodeRecord(JSON.stringify(line)).record as T;
}

describe("an llm_config step", () => {
  test("binds its name for the run, and a later start of the name must bind that connection", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(connection("1"))));
    expect([...state.connections]).toEqual([["work", connection("1")]]);

    // Renamed in the store since: the same connection, and the name it was bound by stays.
    const renamed = connection("1", { name: "office" });
    commitPrepared(log, state, prepareNodeStep(state, "b", configStep(renamed)));
    expect([...state.connections]).toEqual([["work", connection("1")]]);
  });

  test.each<[string, Partial<Connection>]>([
    ["id", { id: connection("2").id }],
    ["provider", { provider: "xai" }],
    ["method", { method: "subscription" }],
    ["endpoint", { endpoint: "https://elsewhere.example/v1" }],
    ["organization", { organization: "org-1" }],
    ["project", { project: "proj-1" }],
    ["header names", { header_names: ["X-Team"] }],
  ])("is refused when the connection of its name has another %s than the run bound", (_, fields) => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(connection("1"))));
    expect(() => prepareNodeStep(state, "b", configStep(connection("1", fields)))).toThrow(
      new RangeError("an llm_config step binds 'work' to another connection than the run bound it to"),
    );
    // Under another name it is a connection of its own.
    commitPrepared(log, state, prepareNodeStep(state, "b", configStep(connection("1", fields), "play")));
    expect([...state.connections.keys()]).toEqual(["work", "play"]);
  });

  test("of a model that binds no connection binds no name", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(null)));
    expect(state.connections.size).toBe(0);
  });

  test.each<[string, string, Record<string, unknown>, string]>([
    ["of a node that isn't an agent", "t", configStep(null), "a llm_config step on node 't', which isn't an agent"],
    ["with a key of its own", "a", configStep(null, "", { note: "x" }), "holds only kind, effective_llm_config and layered_llm_config"],
    ["without its layers", "a", { kind: "llm_config", effective_llm_config: { _connection: null } }, "holds only kind"],
    ["whose config isn't an object", "a", configStep(null, "", { effective_llm_config: null }), "must be an object with _connection"],
    ["whose config doesn't say what it bound", "a", configStep(null, "", { effective_llm_config: {} }), "must be an object with _connection"],
    ["whose layers aren't an object", "a", configStep(null, "", { layered_llm_config: [] }), "layered_llm_config must be an object or null"],
    ["whose connection has a field of its own", "a", configStep({ ...connection("1"), store_path: "/x" }), "Invalid recorded connection fields"],
    ["whose connection has no id", "a", configStep(connection("1", { id: "work" })), "Invalid recorded connection id"],
    ["that doesn't say what it requested", "a", configStep(null, "", { effective_llm_config: { _connection: connection("1") } }), "connection name"],
    ["that requests what no flow can", "a", configStep(connection("1"), "env:HOME"), "An env: connection names a provider key variable"],
  ])("%s is refused", (_, nodeId, step, problem) => {
    const { state } = running();
    expect(() => prepareNodeStep(state, nodeId, step)).toThrow(problem);
  });
});

describe("a model_call step", () => {
  const [work, play] = [connection("1"), connection("2", { name: "play" })];
  const call = (called: unknown) => ({ kind: "model_call", purpose: "chat", connection: called });
  const CALLED = { name: "work", id: work.id };

  test("names the connection its start bound, as the start requested it, or none", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep({ ...work, name: "office" })));
    for (const called of [CALLED, null, CALLED]) commitPrepared(log, state, prepareNodeStep(state, "a", call(called)));
    // The next start of the node bound another one.
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(play, "play")));
    expect(() => prepareNodeStep(state, "a", call(CALLED))).toThrow("another connection than its start bound");
    commitPrepared(log, state, prepareNodeStep(state, "a", call({ name: "play", id: play.id })));
  });

  test.each<[string, unknown]>([
    ["another name", { ...CALLED, name: "play" }],
    ["another id", { ...CALLED, id: play.id }],
    ["no id", { name: "work" }],
    ["a field of its own", { ...CALLED, endpoint: work.endpoint }],
    ["a text", "work"],
  ])("with %s is refused", (_, called) => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(work)));
    const refused = new RangeError("a model_call step of node 'a' holds another connection than its start bound");
    expect(() => prepareNodeStep(state, "a", call(called))).toThrow(refused);
    commitPrepared(log, state, prepareNodeStep(state, "a", call(CALLED)));
    expect(() => prepareNodeStep(state, "a", call(called))).toThrow(refused);
  });

  test("names none when its start bound none", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(null)));
    expect(() => prepareNodeStep(state, "a", call(CALLED))).toThrow("another connection than its start bound");
    commitPrepared(log, state, prepareNodeStep(state, "a", call(null)));
    expect(() => prepareNodeStep(state, "b", call(CALLED))).toThrow("another connection than its start bound");
  });
});

describe("a stop for a connection", () => {
  const fault: StoppedConnection = { name: "work", code: "provider.connection_changed", provider: "openai", nodeId: "a" };

  test("names it, the fault, the provider and the node, and the state keeps it until a resume", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareRunStopped(state, "connection", "it changed", fault));
    const record = state.lastStop!;
    expect(record).toBeInstanceOf(RunStoppedRecord);
    expect(payloadOf(record)).toEqual({
      reason: "connection",
      message: "it changed",
      node_ids: ["a", "b", "t"],
      connection: { name: "work", code: "provider.connection_changed", provider: "openai", node_id: "a" },
    });
    expect(decoded(record).connection).toEqual(fault);
    expect(Object.isFrozen(decoded(record).connection)).toBe(true);

    commitPrepared(log, state, prepareRunResumed(state, { numWorkers: 0 }));
    expect(state.lastStop).toBeNull();
  });

  test("names the memory whose own model needed it, when one did", () => {
    const record = new RunStoppedRecord("connection", "", ["a"], { ...fault, memory: "cases" });
    expect(payloadOf(record)["connection"]).toEqual({ name: "work", code: fault.code, provider: "openai", node_id: "a", memory: "cases" });
    expect(decoded(record).connection).toEqual({ ...fault, memory: "cases" });
    // An agent's leaves it out, as every record of an older yian does.
    const bare = new RunStoppedRecord("connection", "", ["a"], fault);
    expect(payloadOf(bare)["connection"]).not.toHaveProperty("memory");
    expect(decoded(bare).connection).not.toHaveProperty("memory");
    for (const memory of ["", null, 1]) {
      expect(() => decoded(record, (payload) => void (payload["connection"].memory = memory))).toThrow("RunStopped connection memory");
    }
  });

  test("any other stop leaves it out", () => {
    expect(payloadOf(new RunStoppedRecord("signal", "", ["a"]))).toEqual({ reason: "signal", message: "", node_ids: ["a"] });
  });

  const ONLY = "a RunStopped holds connection for the reason connection, and only then";
  test.each<[string, () => unknown, string]>([
    ["no fault", () => new RunStoppedRecord("connection", "", ["a"]), ONLY],
    ["a fault of another stop", () => new RunStoppedRecord("signal", "", ["a"], fault), ONLY],
    ["a node not in flight", () => new RunStoppedRecord("connection", "", ["b"], fault), "node_id must be one of node_ids"],
    ["an unknown code", () => new RunStoppedRecord("connection", "", ["a"], { ...fault, code: "x" as never }), "code is unknown"],
    ["no name a flow can request", () => new RunStoppedRecord("connection", "", ["a"], { ...fault, name: "Wörk" }), "connection name"],
  ])("is refused with %s", (_, make, problem) => {
    expect(make).toThrow(problem);
  });

  test("a recorded one is read exactly", () => {
    const record = new RunStoppedRecord("connection", "", ["a"], fault);
    expect(() => decoded(record, (payload) => void delete payload["connection"])).toThrow(ONLY);
    expect(() => decoded(record, (payload) => void delete payload["connection"].node_id)).toThrow("node_id");
    expect(() => decoded(record, (payload) => void (payload["connection"].key = "k"))).toThrow("key");
  });
});

describe("a resume that rebinds", () => {
  test("puts a connection in the place of the one a name bound, which later starts of the name bind", () => {
    const { log, state } = running();
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(connection("1"))));
    commitPrepared(log, state, prepareRunStopped(state, "signal", ""));
    const rebound = { work: connection("2", { name: "play" }) };
    const resumed = prepareRunResumed(state, { numWorkers: 0, rebound });
    expect(payloadOf(resumed.record)["rebound"]).toEqual(rebound);
    expect(decoded(resumed.record as RunResumedRecord).rebound).toEqual(rebound);
    commitPrepared(log, state, resumed);
    expect([...state.connections]).toEqual([["work", connection("2", { name: "play" })]]);

    commitPrepared(log, state, prepareNodeStarted(state, "a"));
    expect(() => prepareNodeStep(state, "a", configStep(connection("1")))).toThrow("binds 'work' to another connection");
    commitPrepared(log, state, prepareNodeStep(state, "a", configStep(connection("2"))));
  });

  test("any other leaves it out, and an empty one is refused", () => {
    const record = new RunResumedRecord([], 0);
    expect(payloadOf(record)).not.toHaveProperty("rebound");
    expect(record.rebound).toEqual({});
    expect(() => decoded(record, (payload) => void (payload["rebound"] = {}))).toThrow("a resume that rebinds none leaves it out");
  });

  test("is refused for a name no flow can request, or what isn't a recorded connection", () => {
    expect(() => new RunResumedRecord([], 0, [], { rebound: { "env:HOME": connection("1") } })).toThrow("An env: connection");
    expect(() => new RunResumedRecord([], 0, [], { rebound: { work: { name: "work" } as never } })).toThrow("recorded connection fields");
    expect(() => new RunResumedRecord([], 0, [], { rebound: [] as never })).toThrow("rebound must be an object");
  });
});

describe.each([
  ["own_connections", "ownConnections", "a run on the environment's saved connections"],
  ["limited_connections", "limitedConnections", "a run that may use any connection"],
] as const)("%s", (key, field, absent) => {
  test("is recorded for a run whose host gave it that, and left out for any other", () => {
    expect(payloadOf(runStarted({ [field]: true }))[key]).toBe(true);
    expect(decoded(runStarted({ [field]: true }))[field]).toBe(true);
    expect(payloadOf(runStarted())).not.toHaveProperty(key);
    expect(decoded(runStarted())[field]).toBe(false);
  });

  test("is read as true alone", () => {
    const given = (value: unknown) => () => decoded(runStarted(), (payload) => void (payload[key] = value));
    expect(given(false)).toThrow(`${key} must be true; ${absent} leaves it out`);
    expect(given("/path/auth.json")).toThrow(`${key} must be a boolean`);
  });
});

describe.each([
  ["own_connections", "ownConnections", "a resume on the environment's saved connections"],
  ["limited_connections", "limitedConnections", "a resume that may use any connection"],
] as const)("%s of a resume", (key, field, absent) => {
  test("is recorded for one whose host gave it that, left out for any other, and read as true alone", () => {
    const given = new RunResumedRecord([], 0, [], { [field]: true });
    const not = new RunResumedRecord([], 0);
    expect([payloadOf(given)[key], decoded(given)[field]]).toEqual([true, true]);
    expect(payloadOf(not)).not.toHaveProperty(key);
    expect(decoded(not)[field]).toBe(false);
    expect(() => decoded(not, (payload) => void (payload[key] = false))).toThrow(`${key} must be true; ${absent} leaves it out`);
    expect(() => new RunResumedRecord([], 0, [], { [field]: 1 as never })).toThrow(`${key} must be a boolean`);
  });

  test("holds for the rest of the run: a later resume without it doesn't undo it", () => {
    const { log, state } = running();
    expect(state[field]).toBe(false);
    for (const given of [true, false]) {
      commitPrepared(log, state, prepareRunResumed(state, { numWorkers: 0, [field]: given }));
      expect(state[field]).toBe(true);
    }
  });
});
