/**
 * `llm_config_steps.ts` on hand-made pairs: a file and the one it becomes once every agent start
 * records its `llm_config` step compare as the same, and each planted change is named.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { describe, expect, test } from "bun:test";
import { parse, stringify } from "yaml";

import { SCHEMA_VERSION } from "../../src/runtime/log.ts";
import { logJson } from "../../src/typesys/json.ts";
import { difference, main } from "./llm_config_steps.ts";

type Json = Record<string, unknown>;
type Line = [kind: string, payload: Json];

const WORK = {
  endpoint: "https://api.openai.com/v1", header_names: ["X-Team"], id: "c_00000000000000000000000000000001", method: "api_key",
  name: "work", organization: null, project: null, provider: "openai",
};
const SAVED = { credential_id: WORK.id, endpoint: WORK.endpoint, method: "api_key", source: "store", store_path: "/tmp/auth.json" };
const CALL = { id: WORK.id, name: "work" };
const CHAT = { model: "gpt-5.5", provider: "openai" };
const TUNE = { model: "gpt-5.5-mini", provider: "openai" };
const moved = (handle: string) => `Still running as \`build 1\` (handle \`${handle}\`).`;

const step = (node: string, n: number, fields: Json): Line => ["node_step", { n, node_id: node, step: fields }];
const reply = (text: string, more: Json = {}) => ({ kind: "model_call", model: "gpt-5.5", output: text, request_sha256: "5d41", ...more });
const bound = (config: Json, layered: Json | null) => ({
  kind: "llm_config", effective_llm_config: { ...config, _connection: WORK, connection: "work" }, layered_llm_config: layered,
});

/**
 * A run of a static agent, `chat`, whose call moves to the background and which a crash cuts, and
 * of a call-time one, `tune`, which waits for a call.
 */
const OLD: Line[] = [
  ["run_started", { call_time_llm: { agents: { tune: {} } }, effective_llm_by_static_path: { chat: { ...CHAT, _connection: SAVED } }, num_workers: 0 }], // 0
  ["pool_commit", { key: "__start__", node_id: "__start__", value: { q: "x" } }], // 1
  ["node_started", { node_id: "chat" }], // 2
  step("chat", 1, reply("calls build")), // 3
  step("chat", 2, { kind: "tool_result", background: { handle: "r1/chat/1/0" }, call_id: "c1", output: moved("r1/chat/1/0") }), // 4
  ["pool_commit", { key: "__start__.notes", node_id: "__start__", value: "also this" }], // 5
  step("chat", 3, { kind: "steer", from: [5] }), // 6
  ["run_resumed", { num_workers: 0, retry_node_ids: ["chat"] }], // 7
  ["node_started", { node_id: "chat" }], // 8
  step("chat", 4, reply("done")), // 9
  ["pool_commit", { key: "chat", node_id: "chat", value: "done" }], // 10
  ["pool_commit", { key: "chat.new_messages", node_id: "chat", steps: [3, 4, 6, 9] }], // 11
  ["node_succeeded", { commit: 10, messages: 11, node_id: "chat" }], // 12
  ["node_started", { node_id: "tune" }], // 13
  step("tune", 1, { kind: "llm_config", effective_llm_config: { ...TUNE, _connection: SAVED } }), // 14
  step("tune", 2, reply("asks")), // 15
  step("tune", 3, { kind: "pending", call_id: "r1/tune/2/0", index: 0, reply: 2 }), // 16
  ["node_waiting", { call_ids: ["r1/tune/2/0"], node_id: "tune" }], // 17
  ["interrupted", { inbox: "notes", nodes: ["tune"] }], // 18
  ["node_woken", { node_id: "tune" }], // 19
  step("tune", 4, { kind: "interrupted", by: 18 }), // 20
  ["inbox_withdrawn", { events: [5], inbox: "notes" }], // 21
  ["pool_commit", { background: { again: 5, handle: "r1/chat/1/0" }, key: "__start__.notes", node_id: "__start__", value: "built" }], // 22
  ["pool_commit", { events: [22], inbox: "notes", key: "heard", node_id: "heard" }], // 23
  ["pool_commit", { from: { chat: 10 }, key: "__end__", node_id: "__end__" }], // 24
];

const NEW: Line[] = [
  ["run_started", { call_time_llm: { agents: { tune: {} } }, effective_llm_by_static_path: { chat: { ...CHAT, connection: "work" } }, num_workers: 0 }], // 0
  ["pool_commit", { key: "__start__", node_id: "__start__", value: { q: "x" } }], // 1
  ["node_started", { node_id: "chat" }], // 2
  step("chat", 1, bound(CHAT, null)), // 3
  step("chat", 2, reply("calls build", { connection: CALL })), // 4
  step("chat", 3, { kind: "tool_result", background: { handle: "r1/chat/2/0" }, call_id: "c1", output: moved("r1/chat/2/0") }), // 5
  ["pool_commit", { key: "__start__.notes", node_id: "__start__", value: "also this" }], // 6
  step("chat", 4, { kind: "steer", from: [6] }), // 7
  ["run_resumed", { num_workers: 0, retry_node_ids: ["chat"] }], // 8
  ["node_started", { node_id: "chat" }], // 9
  step("chat", 5, bound(CHAT, null)), // 10
  step("chat", 6, reply("done", { connection: CALL })), // 11
  ["pool_commit", { key: "chat", node_id: "chat", value: "done" }], // 12
  ["pool_commit", { key: "chat.new_messages", node_id: "chat", steps: [4, 5, 7, 11] }], // 13
  ["node_succeeded", { commit: 12, messages: 13, node_id: "chat" }], // 14
  ["node_started", { node_id: "tune" }], // 15
  step("tune", 1, bound(TUNE, { model: "gpt-5.5-mini" })), // 16
  step("tune", 2, reply("asks", { connection: CALL })), // 17
  step("tune", 3, { kind: "pending", call_id: "r1/tune/2/0", index: 0, reply: 2 }), // 18
  ["node_waiting", { call_ids: ["r1/tune/2/0"], node_id: "tune" }], // 19
  ["interrupted", { inbox: "notes", nodes: ["tune"] }], // 20
  ["node_woken", { node_id: "tune" }], // 21
  step("tune", 4, { kind: "interrupted", by: 20 }), // 22
  ["inbox_withdrawn", { events: [6], inbox: "notes" }], // 23
  ["pool_commit", { background: { again: 6, handle: "r1/chat/2/0" }, key: "__start__.notes", node_id: "__start__", value: "built" }], // 24
  ["pool_commit", { events: [24], inbox: "notes", key: "heard", node_id: "heard" }], // 25
  ["pool_commit", { from: { chat: 12 }, key: "__end__", node_id: "__end__" }], // 26
];

/** Return `value` with its whole numbers as ints, which a log's are. */
function ints(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(ints);
  if (typeof value === "object" && value !== null) {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, ints(item)]));
  }
  return Number.isInteger(value) ? BigInt(value as number) : value;
}

/** The records of `lines`, each with the schema number `schema`. */
const records = (lines: readonly Line[], schema: number): Json[] =>
  lines.map(([kind, payload]) => ({ at: "<masked>", kind, payload, run_id: "r1", schema }));
/** The text of a log of `records`, each with its place as its `seq`. */
const written = (records: readonly Json[]) => records.map((record, seq) => `${logJson(ints({ ...record, seq }))}\n`).join("");
const log = (lines: readonly Line[], schema: number) => written(records(lines, schema));

/**
 * Every copy of `value` with one thing in it changed: a value, a key added or taken out, an item taken
 * out or repeated, or two neighbours that changed places. `what` says where and how.
 */
function* changes(value: unknown, at = ""): Generator<[what: string, changed: unknown]> {
  if (Array.isArray(value)) {
    for (const [i, item] of value.entries()) {
      for (const [what, changed] of changes(item, `${at}[${i}]`)) yield [what, value.with(i, changed)];
      yield [`${at}[${i}] taken out`, value.toSpliced(i, 1)];
      yield [`${at}[${i}] twice`, value.toSpliced(i, 0, item)];
      if (i > 0 && JSON.stringify(item) !== JSON.stringify(value[i - 1])) yield [`${at}[${i}] before ${i - 1}`, value.toSpliced(i - 1, 2, item, value[i - 1])];
    }
  } else if (typeof value === "object" && value !== null) {
    for (const [key, item] of Object.entries(value)) {
      for (const [what, changed] of changes(item, `${at}.${key}`)) yield [what, { ...value, [key]: changed }];
      yield [`${at}.${key} taken out`, Object.fromEntries(Object.entries(value).filter(([name]) => name !== key))];
    }
    yield [`${at} with a key more`, { ...value, zz: 1 }];
  } else if (typeof value === "number") yield [`${at} one more`, value + 1];
  else yield [`${at} another value`, typeof value === "string" ? `${value}x` : value === null ? "x" : !value];
}

/** Whether the texts compare as the same; a text the script can't read isn't. */
function same(...args: Parameters<typeof difference>): boolean {
  try {
    return difference(...args) === null;
  } catch {
    return false;
  }
}

const LOG = "run-agent/a_case.log.jsonl";
const oldLog = log(OLD, SCHEMA_VERSION - 1);

/** What the script says of the new log with `change` made to a copy of its lines. */
function planted(change: (lines: Line[]) => void, schema: number = SCHEMA_VERSION): string | null {
  const lines = structuredClone(NEW);
  change(lines);
  return difference(LOG, oldLog, log(lines, schema), [WORK]);
}

const stepOf = (line: Line) => line[1]["step"] as Json;
const configOf = (line: Line) => stepOf(line)["effective_llm_config"] as Json;

describe("a golden log", () => {
  test("with only its inserted steps, connection fields and numbers changed is the same", () => {
    expect(planted(() => {})).toBeNull();
  });

  test("on no connection holds nulls", () => {
    const unbound = structuredClone(NEW);
    delete ((unbound[0]![1]["effective_llm_by_static_path"] as Json)["chat"] as Json)["connection"];
    for (const line of unbound) {
      if (line[0] !== "node_step") continue;
      if (stepOf(line)["kind"] === "model_call") stepOf(line)["connection"] = null;
      if (stepOf(line)["kind"] === "llm_config") {
        configOf(line)["_connection"] = null;
        delete configOf(line)["connection"];
        // No connection fills anything in, so the layers gave the whole config.
        if (line[1]["node_id"] === "tune") stepOf(line)["layered_llm_config"] = TUNE;
      }
    }
    expect(difference(LOG, oldLog, log(unbound, SCHEMA_VERSION))).toBeNull();
    // A connection the caller doesn't list is a difference.
    expect(difference(LOG, oldLog, log(NEW, SCHEMA_VERSION))).toContain('["effective_llm_by_static_path"]["chat"]["connection"]');
  });

  test.each<[what: string, change: (lines: Line[]) => void, at: string]>([
    // Records.
    ["an added record", (lines) => lines.splice(14, 0, ["run_waiting", { node_ids: [] }]), '[12]["kind"] = "run_waiting"'],
    ["an added record at the end", (lines) => lines.push(["run_waiting", { node_ids: [] }]), "[25]"],
    ["a dropped record", (lines) => lines.splice(8, 1), '[7]["kind"] = "node_started"'],
    ["a dropped last record", (lines) => lines.pop(), "[24]"],
    ["two records that changed places", (lines) => lines.splice(5, 2, lines[6]!, lines[5]!), '[4]["kind"] = "pool_commit"'],
    ["a second step at a start", (lines) => lines.splice(4, 0, structuredClone(lines[3]!)), '["payload"]["n"] = 5'],
    ["a step after the call it is for", (lines) => lines.splice(3, 2, lines[4]!, lines[3]!), '[3]["payload"] comes first after a start of chat, which records no llm_config step'],
    ["a start without its step", (lines) => lines.splice(10, 1), '[10]["payload"] comes first after a start of chat, which records no llm_config step'],
    ["a call-time start without its step", (lines) => lines.splice(16, 1), '- [16]["payload"]["step"]["connection"] = null'],
    // Fields inside the inserted step.
    ["the step's model", (lines) => (configOf(lines[3]!)["model"] = "gpt-5.5-pro"), '["model"] = "gpt-5.5-pro"'],
    ["the step's provider", (lines) => (configOf(lines[3]!)["provider"] = "xai"), '["provider"] = "xai"'],
    ["a setting the step adds", (lines) => (configOf(lines[10]!)["openai"] = { effort: "high" }), '["openai"]'],
    ["a setting the step lacks", (lines) => delete configOf(lines[3]!)["provider"], '- [3]["payload"]["step"]["effective_llm_config"]["provider"] = "openai"'],
    ["a field the step adds", (lines) => (stepOf(lines[3]!)["note"] = "x"), '["note"] = "x"'],
    ["a static step with layers", (lines) => (stepOf(lines[3]!)["layered_llm_config"] = {}), '["layered_llm_config"] = {}'],
    ["a static step without layers", (lines) => delete stepOf(lines[3]!)["layered_llm_config"], '- [3]["payload"]["step"]["layered_llm_config"] = null'],
    ["a layer the config doesn't hold", (lines) => (stepOf(lines[16]!)["layered_llm_config"] = { model: "other" }), '["layered_llm_config"]["model"] = "other"'],
    ["a call-time step without layers", (lines) => delete stepOf(lines[16]!)["layered_llm_config"], '[16]["payload"]["step"]["layered_llm_config"] is missing'],
    ["a call-time step's model", (lines) => (configOf(lines[16]!)["model"] = "gpt-5.5"), '["model"] = "gpt-5.5"'],
    // Fields inside a connection field.
    ["a connection's endpoint", (lines) => (configOf(lines[3]!)["_connection"] = { ...WORK, endpoint: "https://other.example/v1" }), '["endpoint"] = "https://other.example/v1"'],
    ["a connection's headers", (lines) => (configOf(lines[10]!)["_connection"] = { ...WORK, header_names: [] }), '["header_names"] = []'],
    ["a key in a connection", (lines) => (configOf(lines[16]!)["_connection"] = { ...WORK, key: "sk-1" }), '["key"] = "sk-1"'],
    ["a connection in the old shape", (lines) => (configOf(lines[16]!)["_connection"] = SAVED), '["_connection"]["credential_id"]'],
    ["a start on no connection", (lines) => (configOf(lines[3]!)["_connection"] = null), '["_connection"] = null'],
    ["a step without its connection", (lines) => delete configOf(lines[3]!)["_connection"], '[3]["payload"]["step"]["effective_llm_config"]["_connection"] is missing'],
    ["a call-time step without its connection", (lines) => delete configOf(lines[16]!)["_connection"], '[16]["payload"]["step"]["effective_llm_config"]["_connection"] is missing'],
    ["the requested name", (lines) => (configOf(lines[3]!)["connection"] = "home"), '["connection"] = "home"'],
    ["a call's connection id", (lines) => (stepOf(lines[4]!)["connection"] = { ...CALL, id: "c_2" }), '["connection"]["id"] = "c_2"'],
    ["a call on no connection", (lines) => (stepOf(lines[11]!)["connection"] = null), '["connection"] = null'],
    ["a call that names no connection", (lines) => delete stepOf(lines[11]!)["connection"], '[11]["payload"]["step"]["connection"] is missing'],
    ["the run start's connection", (lines) => (((lines[0]![1]["effective_llm_by_static_path"] as Json)["chat"] as Json)["connection"] = "home"), '["connection"] = "home"'],
    ["a run start that still records the bound connection", (lines) => (((lines[0]![1]["effective_llm_by_static_path"] as Json)["chat"] as Json)["_connection"] = WORK), '["_connection"]'],
    // Any other field.
    ["the run start's model", (lines) => (((lines[0]![1]["effective_llm_by_static_path"] as Json)["chat"] as Json)["model"] = "gpt-5.5-pro"), '["model"] = "gpt-5.5-pro"'],
    ["a reply", (lines) => (stepOf(lines[4]!)["output"] = "calls deploy"), '["output"] = "calls deploy"'],
    ["a request's digest", (lines) => (stepOf(lines[11]!)["request_sha256"] = "aaaa"), '["request_sha256"] = "aaaa"'],
    ["a value's kind", (lines) => (lines[0]![1]["num_workers"] = 0.5), '["num_workers"] = 0.5'],
    ["a value", (lines) => (lines[12]![1]["value"] = "gone"), '["value"] = "gone"'],
    // Numbers.
    ["a step's number", (lines) => (lines[5]![1]["n"] = 2), '[4]["payload"]["n"]'],
    ["a success's commit", (lines) => (lines[14]![1]["commit"] = 10), '["commit"]'],
    ["a success's messages", (lines) => (lines[14]![1]["messages"] = 12), '["messages"] = 10'],
    ["the steps of a messages commit", (lines) => (lines[13]![1]["steps"] = [3, 5, 7, 11]), '["steps"][0] = "3, an llm_config step"'],
    ["a take's events", (lines) => (lines[25]![1]["events"] = [23]), '["events"][0] = 21'],
    ["a derived commit's source", (lines) => (lines[26]![1]["from"] = { chat: 11 }), '["from"]["chat"] = 9'],
    ["a steer's sends", (lines) => (stepOf(lines[7]!)["from"] = [5]), '["from"][0] = 4'],
    ["the interrupt a step honors", (lines) => (stepOf(lines[22]!)["by"] = 18), '["by"] = 16'],
    ["a withdrawn send", (lines) => (lines[23]![1]["events"] = [5]), '["events"][0] = 4'],
    ["the send a note goes again for", (lines) => (lines[24]![1]["background"] = { again: 5, handle: "r1/chat/2/0" }), '["again"] = 4'],
    ["the reply of a pending call", (lines) => (stepOf(lines[18]!)["reply"] = 3), '["reply"] = 3'],
    ["a handle", (lines) => ((stepOf(lines[5]!)["background"] as Json)["handle"] = "r1/chat/3/0"), '["handle"] = "r1/chat/2/0"'],
    ["a handle with its old number", (lines) => (stepOf(lines[5]!)["output"] = moved("r1/chat/1/0")), "an llm_config step"],
    ["another call's handle", (lines) => (stepOf(lines[5]!)["output"] = moved("r1/chat/2/1")), "r1/chat/1/1"],
  ])("with %s isn't", (_, change, at) => {
    expect(planted(change)).toContain(at);
  });

  test("with any one thing in its records changed isn't", () => {
    const all = [...changes(records(NEW, SCHEMA_VERSION))];
    expect(all.length).toBeGreaterThan(400);
    expect(all.filter(([, records]) => same(LOG, oldLog, written(records as Json[]), [WORK])).map(([what]) => what)).toEqual([
      // A run start names only the connection it took a default from, and a start's connection may have given its model.
      "[0].payload.effective_llm_by_static_path.chat.connection taken out",
      "[16].payload.step.layered_llm_config.model taken out",
    ]);
  });

  test("may start an agent without its step when its inputs fail, or a wake honors an interrupt", () => {
    const run = (chat: Json): Line => ["run_started", { effective_llm_by_static_path: { chat }, num_workers: 0 }];
    const started: Line = ["node_started", { node_id: "chat" }];
    const failed: Line = ["node_failed", { failure: { code: "x" }, node_id: "chat" }];
    const woken: Line = ["node_woken", { node_id: "chat" }];
    const unbound = { kind: "llm_config", effective_llm_config: { ...CHAT, _connection: null }, layered_llm_config: null };
    const call = { connection: null };
    const verdict = (old: Line[], now: Line[]) => difference(LOG, log(old, SCHEMA_VERSION - 1), log(now, SCHEMA_VERSION));

    expect(verdict([run(CHAT), started, failed], [run(CHAT), started, failed])).toBeNull();
    const waited = [
      run(CHAT), started, step("chat", 1, reply("asks")), step("chat", 2, { kind: "pending", reply: 1 }), woken,
    ];
    const bindsFirst = [
      run(CHAT), started, step("chat", 1, unbound), step("chat", 2, reply("asks", call)), step("chat", 3, { kind: "pending", reply: 2 }), woken,
    ];
    const honored = (n: number) => step("chat", n, { kind: "interrupted", by: 0 });
    expect(verdict([...waited, honored(3)], [...bindsFirst, honored(4)])).toBeNull();
    // The reply a pending call is of is counted as its own step is.
    const stale = bindsFirst.with(4, step("chat", 3, { kind: "pending", reply: 1 }));
    expect(verdict([...waited, honored(3)], [...stale, honored(4)])).toContain('["reply"] = "1, an llm_config step"');
    // Inputs are read once, so a later start that fails has recorded its step.
    expect(verdict([...waited, failed], [...bindsFirst, failed])).toContain('[6]["payload"] comes first after a start of chat');
  });

  test("binds an agent to a connection of its own provider", () => {
    const on = (provider: string, lines: readonly Line[]) =>
      (JSON.parse(JSON.stringify(lines).replaceAll('"model":"gpt-5.5","provider":"openai"', `"model":"gpt-5.5","provider":"${provider}"`)) as Line[]);
    const verdict = (provider: string) =>
      difference(LOG, log(on(provider, OLD), SCHEMA_VERSION - 1), log(on(provider, NEW), SCHEMA_VERSION), [WORK]);
    expect(verdict("openai")).toBeNull();
    expect(verdict("anthropic")).toContain('["connection"] = "work"');
  });

  test("holds a start's step before the resume of the run that crash cut there", () => {
    const chat: Line = ["run_started", { effective_llm_by_static_path: { chat: CHAT }, num_workers: 0 }];
    const started: Line = ["node_started", { node_id: "chat" }];
    const resumed: Line = ["run_resumed", { num_workers: 0, retry_node_ids: ["chat"] }];
    const bind = (n: number) => step("chat", n, { kind: "llm_config", effective_llm_config: { ...CHAT, _connection: null }, layered_llm_config: null });
    const cut = log([chat, started, resumed, started, step("chat", 1, reply("ok"))], SCHEMA_VERSION - 1);
    const now = (lines: Line[]) => log([...lines, started, bind(2), step("chat", 3, reply("ok", { connection: null }))], SCHEMA_VERSION);
    expect(difference(LOG, cut, now([chat, started, bind(1), resumed]))).toBeNull();
    expect(difference(LOG, cut, now([chat, started, resumed, bind(1)]))).not.toBeNull();
  });

  test("holds this yian's schema number, in every record", () => {
    expect(planted(() => {}, SCHEMA_VERSION - 1)).toContain(`["schema"] = ${SCHEMA_VERSION - 1}`);
    const lines = log(NEW, SCHEMA_VERSION).split("\n");
    lines[9] = lines[9]!.replace(`"schema":${SCHEMA_VERSION}`, '"schema":99');
    expect(difference(LOG, oldLog, lines.join("\n"), [WORK])).toContain('[9]["schema"] = 99');
  });

  test("holds each record on its line, as the log writes it", () => {
    const text = log(NEW, SCHEMA_VERSION);
    expect(() => difference(LOG, oldLog, text.replace('"seq":9}', '"seq":8}'), [WORK])).toThrow("record 9 holds seq 8");
    expect(() => difference(LOG, oldLog, text.replace('{"at":', '{ "at":'), [WORK])).toThrow("record 0 doesn't encode back to its line");
  });
});

const oldCase = `# A chat whose call moves to the background.
kind: resume
flow: |
  id: f
  nodes:
    chat: {kind: agent, prompt: Go.}
run: {run_id: r1, num_workers: 0}
host:
  crash_after_record: 3
  models:
    chat:
      agent:
      - reply: first
      - request: {messages: ["Still running (handle \`r1/chat/1/0\`)."]}
        reply: ok
  sends:
  - {release: r1/chat/1/0}
expect:
  output: {status: succeeded, output: ok}
  trace:
  - - run_started
    - null
    - effective_llm_by_static_path:
        chat:
          _connection: {endpoint: null, method: api_key, source: environment}
          model: gpt-5.5
          provider: openai
      num_workers: 0
  - [node_started, chat]
  - [node_step, chat, {n: 1, step: {kind: model_call, model: gpt-5.5, request_sha256: 5d41}}]
  - [node_step, chat, {n: 2, step: {kind: tool_result, output: "Still running (handle \`r1/chat/1/0\`)."}}]
  - [run_resumed, null, {retry_node_ids: [chat]}]
  - [node_started, chat]
  - [node_step, chat, {n: 3, step: {kind: model_call, model: gpt-5.5, request_sha256: 7d79}}]
  - [pool_commit, chat, {value: ok}]
  - [pool_commit, chat, {key: chat.new_messages, steps: [2, 3, 6]}]
  - [node_succeeded, chat, {commit: 7, messages: 8}]
  events:
  - [InboxReceived, {inbox: notes, seq: 7}]
  - [ModelCallStarted, {model: gpt-5.5, n: 3, node_id: chat, provider: openai}]
  - [ModelCallFinished, {model: gpt-5.5, n: 3, node_id: chat, provider: openai}]
  - [NodeSucceeded, {node_id: chat, output: ok}]
  stream:
  - {chunk: ok, final: false, index: 0, key: text, n: 3, node_id: chat}
  tool_calls:
    build:
    - {args: {}, attempt: 1, call_id: r1/chat/1/0, node: chat}
  background:
  - {handle: r1/chat/1/0, state: settled}
`;

const newCase = `# A chat whose call moves to the background.
kind: resume
flow: |
  id: f
  nodes:
    chat: {kind: agent, prompt: Go.}
run: {run_id: r1, num_workers: 0}
host:
  crash_after_record: 4
  models:
    chat:
      agent:
      - reply: first
      - request: {messages: ["Still running (handle \`r1/chat/2/0\`)."]}
        reply: ok
  sends:
  - {release: r1/chat/2/0}
expect:
  output: {status: succeeded, output: ok}
  trace:
  - - run_started
    - null
    - effective_llm_by_static_path:
        chat:
          model: gpt-5.5
          provider: openai
      num_workers: 0
  - [node_started, chat]
  - [node_step, chat, {n: 1, step: {kind: llm_config, effective_llm_config: {model: gpt-5.5, provider: openai}, layered_llm_config: null}}]
  - [node_step, chat, {n: 2, step: {kind: model_call, model: gpt-5.5, connection: null, request_sha256: 5d41}}]
  - [node_step, chat, {n: 3, step: {kind: tool_result, output: "Still running (handle \`r1/chat/2/0\`)."}}]
  - [run_resumed, null, {retry_node_ids: [chat]}]
  - [node_started, chat]
  - [node_step, chat, {n: 4, step: {kind: llm_config, effective_llm_config: {model: gpt-5.5, provider: openai}, layered_llm_config: null}}]
  - [node_step, chat, {n: 5, step: {kind: model_call, model: gpt-5.5, connection: null, request_sha256: 7d79}}]
  - [pool_commit, chat, {value: ok}]
  - [pool_commit, chat, {key: chat.new_messages, steps: [3, 4, 8]}]
  - [node_succeeded, chat, {commit: 9, messages: 10}]
  events:
  - [InboxReceived, {inbox: notes, seq: 9}]
  - [ModelCallStarted, {model: gpt-5.5, n: 5, node_id: chat, provider: openai}]
  - [ModelCallFinished, {model: gpt-5.5, n: 5, node_id: chat, provider: openai}]
  - [NodeSucceeded, {node_id: chat, output: ok}]
  stream:
  - {chunk: ok, final: false, index: 0, key: text, n: 5, node_id: chat}
  tool_calls:
    build:
    - {args: {}, attempt: 1, call_id: r1/chat/2/0, node: chat}
  background:
  - {handle: r1/chat/2/0, state: settled}
`;
const CASE = "resume/a_case.yaml";

describe("a case", () => {
  test("with only its inserted steps, connection fields and numbers changed is the same", () => {
    expect(difference(CASE, oldCase, newCase)).toBeNull();
  });

  test.each<[what: string, from: string, to: string, at: string]>([
    // Requests and the rest of the host.
    ["a request's message", "messages: [\"Still", "messages: [\"Also", '["request"]["messages"][0] = "Also running'],
    ["a request it adds", "      - reply: first\n", "      - reply: first\n        request: {messages: []}\n", '[0]["request"]["messages"] = []'],
    ["a request it lacks", "request: {messages: [\"Still running (handle `r1/chat/2/0`).\"]}\n        ", "", '[1]["reply"]'],
    ["a request's digest", "request_sha256: 7d79", "request_sha256: 7d80", '["request_sha256"] = "7d80"'],
    ["a release of the old number", "release: r1/chat/2/0", "release: r1/chat/1/0", '["release"]'],
    ["a cut one record later", "crash_after_record: 4", "crash_after_record: 5", '["crash_after_record"] = 4'],
    ["a cut one record earlier", "crash_after_record: 4", "crash_after_record: 3", '["crash_after_record"] = 2'],
    ["its run arguments", "run: {run_id: r1, num_workers: 0}", "run: {run_id: r1, num_workers: 0, llm_config: {model: x}}", '["run"]["llm_config"]'],
    ["its flow", "prompt: Go.", "prompt: Stop.", '["flow"]'],
    // Events and the stream.
    ["an added event", "  - [NodeSucceeded,", "  - [RunSucceeded]\n  - [NodeSucceeded,", '["events"][3][0] = "RunSucceeded"'],
    ["a dropped event", "  - [ModelCallFinished, {model: gpt-5.5, n: 5, node_id: chat, provider: openai}]\n", "", '["events"][2][0] = "NodeSucceeded"'],
    ["two events that changed places",
      "[ModelCallStarted, {model: gpt-5.5, n: 5, node_id: chat, provider: openai}]\n  - [ModelCallFinished,",
      "[ModelCallFinished, {model: gpt-5.5, n: 5, node_id: chat, provider: openai}]\n  - [ModelCallStarted,",
      '["events"][1][0] = "ModelCallFinished"',
    ],
    ["an event's model", "[ModelCallStarted, {model: gpt-5.5", "[ModelCallStarted, {model: gpt-5", '["model"] = "gpt-5"'],
    ["an event's connection", "[ModelCallStarted, {model: gpt-5.5,", "[ModelCallStarted, {model: gpt-5.5, connection: {name: work, id: c_1},", '["connection"]["id"] = "c_1"'],
    ["an event's number", "[ModelCallStarted, {model: gpt-5.5, n: 5", "[ModelCallStarted, {model: gpt-5.5, n: 4", '["n"] = "4, an llm_config step"'],
    ["an event's seq", "seq: 9", "seq: 10", '["seq"] = 8'],
    ["a chunk", "{chunk: ok", "{chunk: no", '["chunk"] = "no"'],
    ["a chunk's number", "key: text, n: 5", "key: text, n: 3", '["stream"][0]["n"] = 2'],
    // Results.
    ["its output", "output: {status: succeeded, output: ok}", "output: {status: succeeded, output: no}", '["output"]["output"] = "no"'],
    ["a tool call", "call_id: r1/chat/2/0", "call_id: r1/chat/5/0", '["call_id"]'],
    ["a background call", "state: settled", "state: open", '["state"] = "open"'],
    ["a result it lacks", "  background:\n  - {handle: r1/chat/2/0, state: settled}\n", "", '["background"]'],
    ["a start without its step", "  - [node_step, chat, {n: 1, step: {kind: llm_config, effective_llm_config: {model: gpt-5.5, provider: openai}, layered_llm_config: null}}]\n", "", '["expect"]["trace"][2][2] comes first after a start of chat, which records no llm_config step'],
  ])("with %s changed isn't", (_, from, to, at) => {
    expect(newCase.split(from).length).toBeGreaterThan(1);
    expect(difference(CASE, oldCase, newCase.replace(from, to))).toContain(at);
  });

  test("may cut the run before or after a start's inserted step", () => {
    const cutAtStart = oldCase.replace("crash_after_record: 3", "crash_after_record: 1");
    const cutAt = (record: number) => newCase.replace("crash_after_record: 4", `crash_after_record: ${record}`);
    expect(difference(CASE, cutAtStart, cutAt(1))).toBeNull();
    expect(difference(CASE, cutAtStart, cutAt(2))).toBeNull();
    expect(difference(CASE, cutAtStart, cutAt(3))).toContain('["crash_after_record"] = 2');
  });

  test("with any one thing in it changed isn't", () => {
    const all = [...changes(parse(newCase))];
    expect(all.length).toBeGreaterThan(300);
    expect(all.filter(([, value]) => same(CASE, oldCase, stringify(value))).map(([what]) => what)).toEqual([]);
  });

  test("an event names the connection of its call", () => {
    const named = newCase
      .replace(/ {10}model: gpt-5.5\n/, "          connection: work\n$&")
      .replaceAll("effective_llm_config: {", `effective_llm_config: {_connection: ${JSON.stringify(WORK)}, connection: work, `)
      .replaceAll("connection: null", `connection: ${JSON.stringify(CALL)}`)
      .replaceAll(/(\[ModelCall\w+, \{)/g, `$1connection: ${JSON.stringify(CALL)}, `);
    expect(difference(CASE, oldCase, named, [WORK])).toBeNull();
    const without = named.replace(`[ModelCallStarted, {connection: ${JSON.stringify(CALL)}, `, "[ModelCallStarted, {");
    expect(difference(CASE, oldCase, without, [WORK])).toContain('["events"][1][1]["connection"] is missing');
    const other = named.replace(`[ModelCallStarted, {connection: ${JSON.stringify(CALL)}, `, "[ModelCallStarted, {connection: {name: home, id: c_1}, ");
    expect(difference(CASE, oldCase, other, [WORK])).toContain('["connection"]["id"] = "c_1"');
  });

  test("grouped by node keeps the seqs it names", () => {
    const grouped = (text: string) => text.replace("num_workers: 0}\nhost", "num_workers: 2}\nhost").replace(/ {2}crash_after_record: .\n/, "");
    const [before, after] = [grouped(oldCase), grouped(newCase)];
    // Its trace's places aren't seqs, so a seq it holds can't be renumbered.
    expect(difference(CASE, before, after)).toContain('["seq"] = 9');
  });

  test("of a log it gives the command compares the log", () => {
    const text = (lines: readonly Line[], schema: number) =>
      `kind: cli\nfiles:\n  run.jsonl: |\n${log(lines, schema).replace(/^(?=.)/gm, "    ")}args: [status, run.jsonl]\nexpect: {exit: 0}\n`;
    const before = text(OLD, SCHEMA_VERSION - 1);
    expect(difference("cli/a_case.yaml", before, text(NEW, SCHEMA_VERSION), [WORK])).toBeNull();
    const lines = structuredClone(NEW);
    lines[12]![1]["value"] = "gone";
    expect(difference("cli/a_case.yaml", before, text(lines, SCHEMA_VERSION), [WORK])).toContain('["value"] = "gone"');
  });
});

test("the command compares each case a commit's checkout changed, and names the added and deleted ones", () => {
  const root = mkdtempSync(join(tmpdir(), "yian-llm-config-steps-"));
  try {
    const git = (...args: string[]) =>
      execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "init.defaultBranch=main", ...args], {
        cwd: root, encoding: "utf8", env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" },
      });
    const write = (path: string, text: string) => {
      const file = join(root, "tests", "conformance", "cases", path);
      mkdirSync(dirname(file), { recursive: true });
      writeFileSync(file, text);
    };
    git("init", "-q");
    write(CASE, oldCase);
    write(LOG, oldLog);
    write("resume/kept.yaml", oldCase);
    write("resume/gone.yaml", oldCase);
    git("add", ".");
    git("commit", "-qm", "old");
    const base = git("rev-parse", "HEAD").trim();
    write(CASE, newCase);
    write(LOG, log(NEW, SCHEMA_VERSION));
    write("resume/added.yaml", newCase);
    rmSync(join(root, "tests", "conformance", "cases", "resume", "gone.yaml"));
    git("add", "tests/conformance/cases/resume/added.yaml");

    const lines: string[] = [];
    expect(main([base], { root, write: (line) => lines.push(line) })).toBe(1);
    expect(lines).toEqual([
      "same resume/a_case.yaml",
      "added resume/added.yaml",
      "deleted resume/gone.yaml",
      'DIFFERS run-agent/a_case.log.jsonl\n  - [0]["payload"]["effective_llm_by_static_path"]["chat"]["connection"] is missing\n' +
        '  + [0]["payload"]["effective_llm_by_static_path"]["chat"]["connection"] = "work"',
      "2 changed: 1 same, 1 differs",
    ]);

    rmSync(join(root, "tests", "conformance", "cases", LOG));
    write(LOG, oldLog);
    lines.length = 0;
    expect(main([base], { root, write: (line) => lines.push(line) })).toBe(0);
    expect(lines.at(-1)).toBe("1 changed: 1 same, 0 differ");

    write(LOG, "not a log\n");
    expect(main([base], { root, write: (line) => lines.push(line) })).toBe(1);
    expect(lines.at(-2)).toStartWith("DIFFERS run-agent/a_case.log.jsonl\n  can't be compared: ");
    expect(main([], { root, write: (line) => lines.push(line) })).toBe(2);
    expect(lines.at(-1)).toContain("usage:");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
