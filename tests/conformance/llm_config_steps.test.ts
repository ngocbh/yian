/**
 * `llm_config_steps.ts` on hand-made pairs: a file and the one it becomes once every agent start
 * records its `llm_config` step, and a `calls_started` step comes before tool calls start, compare as
 * the same, and each planted change is named.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { parse, stringify } from "yaml";

import { SCHEMA_VERSION } from "../../src/runtime/log.ts";
import { logJson } from "../../src/typesys/json.ts";
import { compare, main } from "./llm_config_steps.ts";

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

/** A request's digest. */
const digest = (start: string) => start.padEnd(64, "0");
const step = (node: string, n: number, fields: Json): Line => ["node_step", { n, node_id: node, step: fields }];
const reply = (text: string, more: Json = {}) => ({ kind: "model_call", model: "gpt-5.5", output: text, request_sha256: digest("5d41"), ...more });
const bound = (config: Json, layered: Json | null) => ({
  kind: "llm_config", effective_llm_config: { ...config, _connection: WORK, connection: "work" }, layered_llm_config: layered,
});

/**
 * A run of a static agent, `chat`, whose call moves to the background and which a crash cuts, and
 * of a call-time one, `tune`, which waits for a call.
 */
const OLD: Line[] = [
  ["run_started", { call_time_llm: { agents: { tune: {} }, selection: { defaults: {} } }, effective_llm_by_static_path: { chat: { ...CHAT, _connection: SAVED } }, num_workers: 0 }], // 0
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
  ["run_started", { call_time_llm: { tune: {} }, effective_llm_by_static_path: { chat: { ...CHAT, connection: "work" } }, num_workers: 0 }], // 0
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

/** The first way in which the texts differ, or `null`. */
const difference = (...args: Parameters<typeof compare>) => compare(...args).differs;

/** Whether the texts compare as the same; texts the script can't read or judge don't. */
function same(...args: Parameters<typeof compare>): boolean {
  try {
    const { differs, unclear } = compare(...args);
    return differs === null && unclear === null;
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
    expect(same(LOG, oldLog, log(NEW, SCHEMA_VERSION), [WORK])).toBe(true);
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
    ["a digest no changed call id comes before", (lines) => (stepOf(lines[4]!)["request_sha256"] = digest("aaaa")), `["request_sha256"] = "${digest("aaaa")}"`],
    ["a digest that isn't one", (lines) => (stepOf(lines[11]!)["request_sha256"] = "aaaa"), '["request_sha256"] = "aaaa"'],
    ["a call without its digest", (lines) => delete stepOf(lines[11]!)["request_sha256"], '["request_sha256"] is missing'],
    ["the call-time agents in their old form", (lines) => (lines[0]![1]["call_time_llm"] = { agents: { tune: {} } }), '["call_time_llm"]["tune"]'],
    ["a call-time agent's base", (lines) => (lines[0]![1]["call_time_llm"] = { tune: { model: "x" } }), '["call_time_llm"]["tune"]["model"] = "x"'],
    ["a value's kind", (lines) => (lines[0]![1]["num_workers"] = 0.5), '["num_workers"] = 0.5'],
    ["a value", (lines) => (lines[12]![1]["value"] = "gone"), '["value"] = "gone"'],
    // Numbers.
    ["a step's number", (lines) => (lines[5]![1]["n"] = 2), '[4]["payload"]["n"]'],
    ["a success's commit", (lines) => (lines[14]![1]["commit"] = 10), '["commit"]'],
    ["a success's messages", (lines) => (lines[14]![1]["messages"] = 12), '["messages"] = 10'],
    ["the steps of a messages commit", (lines) => (lines[13]![1]["steps"] = [3, 5, 7, 11]), '["steps"][0] = "3, an inserted step"'],
    ["a take's events", (lines) => (lines[25]![1]["events"] = [23]), '["events"][0] = 21'],
    ["a derived commit's source", (lines) => (lines[26]![1]["from"] = { chat: 11 }), '["from"]["chat"] = 9'],
    ["a steer's sends", (lines) => (stepOf(lines[7]!)["from"] = [5]), '["from"][0] = 4'],
    ["the interrupt a step honors", (lines) => (stepOf(lines[22]!)["by"] = 18), '["by"] = 16'],
    ["a withdrawn send", (lines) => (lines[23]![1]["events"] = [5]), '["events"][0] = 4'],
    ["the send a note goes again for", (lines) => (lines[24]![1]["background"] = { again: 5, handle: "r1/chat/2/0" }), '["again"] = 4'],
    ["the reply of a pending call", (lines) => (stepOf(lines[18]!)["reply"] = 3), '["reply"] = 3'],
    ["a handle", (lines) => ((stepOf(lines[5]!)["background"] as Json)["handle"] = "r1/chat/3/0"), '["handle"] = "r1/chat/2/0"'],
    ["a handle with its old number", (lines) => (stepOf(lines[5]!)["output"] = moved("r1/chat/1/0")), "an inserted step"],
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

  test("may change a request's digest after a call id whose number changed, where its text can reach", () => {
    const other = (at: number) => planted((lines) => (stepOf(lines[at]!)["request_sha256"] = digest("7d79")));
    // The agent's own handle, then a commit that may carry it to another agent.
    expect(other(11)).toBeNull();
    expect(other(17)).toBeNull();

    // Two agents run side by side, and only one of them starts a background call.
    const beside = (inserted: boolean, sha: string): Line[] => {
      const bind = (node: string): Line[] => (inserted ? [step(node, 1, { kind: "llm_config", effective_llm_config: { ...CHAT, _connection: null }, layered_llm_config: null })] : []);
      const by = inserted ? 1 : 0;
      const more = inserted ? { connection: null } : {};
      return [
        ["run_started", { effective_llm_by_static_path: { chat: CHAT, side: CHAT }, num_workers: 0 }],
        ["node_started", { node_id: "chat" }], ...bind("chat"),
        ["node_started", { node_id: "side" }], ...bind("side"),
        step("chat", 1 + by, reply("calls build", more)),
        step("chat", 2 + by, { kind: "tool_result", call_id: "c1", output: moved(`r1/chat/${1 + by}/0`) }),
        step("side", 1 + by, reply("ok", { ...more, request_sha256: sha })),
      ];
    };
    const verdict = (sha: string) =>
      difference(LOG, log(beside(false, digest("5d41")), SCHEMA_VERSION - 1), log(beside(true, sha), SCHEMA_VERSION));
    expect(verdict(digest("5d41"))).toBeNull();
    expect(verdict(digest("7d79"))).toContain(`["request_sha256"] = "${digest("7d79")}"`);
  });

  test("records each call-time agent's base, and no selection", () => {
    const none = (agents: unknown): Line[] => [["run_started", { call_time_llm: agents, effective_llm_by_static_path: {} }]];
    const verdict = (old: unknown, now: unknown) => difference(LOG, log(none(old), SCHEMA_VERSION - 1), log(none(now), SCHEMA_VERSION));
    expect(verdict(null, null)).toBeNull();
    expect(verdict({ agents: { tune: {} }, selection: {} }, { tune: {} })).toBeNull();
    expect(verdict(null, { tune: {} })).not.toBeNull();
    expect(verdict({ agents: { tune: {} }, selection: {}, extra: 1 }, { tune: {} })).not.toBeNull();
  });

  describe("at a start", () => {
    const run = (workers = 0): Line => ["run_started", { effective_llm_by_static_path: { chat: CHAT }, num_workers: workers }];
    const started: Line = ["node_started", { node_id: "chat" }];
    const failed: Line = ["node_failed", { failure: { code: "x" }, node_id: "chat" }];
    const woken: Line = ["node_woken", { node_id: "chat" }];
    const resumed: Line = ["run_resumed", { num_workers: 0, retry_node_ids: ["chat"] }];
    const interrupt: Line = ["interrupted", { inbox: "notes", nodes: ["chat"] }];
    const other: Line = ["pool_commit", { key: "notes", node_id: "__start__", value: "x" }];
    const bind = (n: number) =>
      step("chat", n, { kind: "llm_config", effective_llm_config: { ...CHAT, _connection: null }, layered_llm_config: null });
    const asks = (n: number, now = true) => step("chat", n, reply("asks", now ? { connection: null } : {}));
    const honors = (n: number, by: number) => step("chat", n, { kind: "interrupted", by });
    const verdict = (old: Line[], now: Line[]) => {
      const { differs, unclear } = compare(LOG, log(old, SCHEMA_VERSION - 1), log(now, SCHEMA_VERSION));
      return differs ?? (unclear === null ? "same" : `READ ${unclear}`);
    };

    test("an interrupt that waits for an agent with no model call comes before its step", () => {
      const old = [run(), started, interrupt, honors(1, 2)];
      expect(verdict(old, [run(), started, interrupt, honors(1, 2)])).toBe("same");
      expect(verdict(old, [run(), started, interrupt, bind(1), honors(2, 2)])).toContain(
        '[4]["payload"] honors an interrupt that waited when the start of chat bound its config',
      );
      // One that came once it had bound didn't wait.
      expect(verdict(old, [run(), started, bind(1), interrupt, honors(2, 3)])).toBe("same");
      // A cut start's step isn't a model call.
      expect(verdict([run(), started, resumed, interrupt, started, honors(1, 3)], [run(), started, bind(1), resumed, interrupt, started, honors(2, 4)])).toBe("same");
      expect(
        verdict([run(), started, resumed, interrupt, started, honors(1, 3)], [run(), started, bind(1), resumed, interrupt, started, bind(2), honors(3, 4)]),
      ).toContain('[7]["payload"] honors an interrupt that waited when the start of chat bound its config');
    });

    test("once the agent recorded a model call, its step comes before the interrupt", () => {
      const old = [run(), started, asks(1, false), interrupt, woken, honors(2, 3)];
      expect(verdict(old, [run(), started, bind(1), asks(2), interrupt, woken, bind(3), honors(4, 4)])).toBe("same");
      expect(verdict(old, [run(), started, bind(1), asks(2), interrupt, woken, honors(3, 4)])).toContain(
        '[6]["payload"] comes first after a start of chat, which records no llm_config step',
      );
    });

    test("grouped by node, an interrupt after the step may have waited", () => {
      const text = (entries: Json[][]) => `kind: run\nrun: {num_workers: 2}\nexpect: {trace: ${JSON.stringify(entries)}}\n`;
      const first = ["run_started", null, run(2)[1]] as unknown as Json[];
      const entry = (line: Line) => [line[0], "chat", Object.fromEntries(Object.entries(line[1]).filter(([key]) => key !== "node_id"))] as unknown as Json[];
      const honor = (n: number, by: number) => entry(honors(n, by));
      const old = text([first, ["node_started", "chat"] as unknown as Json[], honor(1, 9)]);
      const bindOne = entry(step("chat", 1, { kind: "llm_config", effective_llm_config: CHAT, layered_llm_config: null }));
      expect(compare(CASE, old, text([first, ["node_started", "chat"] as unknown as Json[], honor(1, 9)]))).toEqual({ differs: null, unclear: null });
      const bound = compare(CASE, old, text([first, ["node_started", "chat"] as unknown as Json[], bindOne, honor(2, 9)]));
      expect(bound.differs).toBeNull();
      expect(bound.unclear).toBe('["expect"]["trace"][3][2] honors an interrupt that may have waited when the start of chat bound its config');
    });

    test("a first start that fails is one to read, with or without its step", () => {
      const why = 'READ [2]["payload"] fails chat at its first start, which may or may not have bound its config';
      expect(verdict([run(), started, failed], [run(), started, failed])).toBe(why);
      expect(verdict([run(), started, failed], [run(), started, bind(1), failed])).toBe(why.replace("[2]", "[3]"));
      // One that called its model bound first, and inputs are read once, so a later start records its step.
      expect(verdict([run(), started, asks(1, false), failed], [run(), started, bind(1), asks(2), failed])).toBe("same");
      const old = [run(), started, asks(1, false), woken, failed];
      expect(verdict(old, [run(), started, bind(1), asks(2), woken, bind(3), failed])).toBe("same");
      expect(verdict(old, [run(), started, bind(1), asks(2), woken, failed])).toContain('[5]["payload"] comes first after a start of chat');
    });

    test("with nothing recorded after it, it is one to read, unless the run was cut right there", () => {
      const why = "is the last record of a start of chat, which may or may not have bound its config";
      expect(verdict([run(), started, other], [run(), started, other])).toBe(`READ [1]["payload"] ${why}`);
      expect(verdict([run(), started, other], [run(), started, bind(1), other])).toBe(`READ [2]["payload"] ${why}`);
      const after = [started, bind(1), asks(2)];
      const old = [started, asks(1, false)];
      expect(verdict([run(), started, other, resumed, ...old], [run(), started, other, resumed, ...after])).toBe(`READ [1]["payload"] ${why}`);
      expect(verdict([run(), started, resumed, ...old], [run(), started, resumed, ...after])).toBe("same");
      expect(verdict([run(), started], [run(), started, bind(1)])).toBe("same");
      // A resumed run may end without starting the node again.
      expect(verdict([run(), started, resumed, other], [run(), started, resumed, other])).toBe("same");
      expect(verdict([run(), started, resumed, other], [run(), started, bind(1), resumed, other])).toBe("same");
    });

    test("without workers the step comes straight after it, or a host's send did", () => {
      const old = [run(), started, other, asks(1, false)];
      expect(verdict(old, [run(), started, other, bind(1), asks(2)])).toBe(`READ [3]["payload"] doesn't come straight after the start of chat`);
      expect(verdict(old, [run(), started, bind(1), other, asks(2)])).toBe("same");
      expect(verdict([run(2), ...old.slice(1)], [run(2), started, other, bind(1), asks(2)])).toBe("same");
    });

    test("the reply a pending call is of is counted as its own step is", () => {
      const pending = (n: number, of: number) => step("chat", n, { kind: "pending", reply: of });
      const old = [run(), started, asks(1, false), pending(2, 1)];
      expect(verdict(old, [run(), started, bind(1), asks(2), pending(3, 2)])).toBe("same");
      expect(verdict(old, [run(), started, bind(1), asks(2), pending(3, 1)])).toContain('["reply"] = "1, an inserted step"');
    });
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
  - [node_step, chat, {n: 1, step: {kind: model_call, model: gpt-5.5, request_sha256: ${digest("5d41")}}}]
  - [node_step, chat, {n: 2, step: {kind: tool_result, output: "Still running (handle \`r1/chat/1/0\`)."}}]
  - [run_resumed, null, {retry_node_ids: [chat]}]
  - [node_started, chat]
  - [node_step, chat, {n: 3, step: {kind: model_call, model: gpt-5.5, request_sha256: ${digest("7d79")}}}]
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
  - [node_step, chat, {n: 2, step: {kind: model_call, model: gpt-5.5, connection: null, request_sha256: ${digest("5d41")}}}]
  - [node_step, chat, {n: 3, step: {kind: tool_result, output: "Still running (handle \`r1/chat/2/0\`)."}}]
  - [run_resumed, null, {retry_node_ids: [chat]}]
  - [node_started, chat]
  - [node_step, chat, {n: 4, step: {kind: llm_config, effective_llm_config: {model: gpt-5.5, provider: openai}, layered_llm_config: null}}]
  - [node_step, chat, {n: 5, step: {kind: model_call, model: gpt-5.5, connection: null, request_sha256: ${digest("7d79")}}}]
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
    ["the first request's digest", digest("5d41"), digest("5d42"), `["request_sha256"] = "${digest("5d42")}"`],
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
    ["an event's number", "[ModelCallStarted, {model: gpt-5.5, n: 5", "[ModelCallStarted, {model: gpt-5.5, n: 4", '["n"] = "4, an inserted step"'],
    ["an int made a float", "final: false, index: 0,", "final: false, index: 0.0,", '["stream"][0]["index"] = 0.0'],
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

  test("may change the digest of a request that holds a changed call id", () => {
    expect(difference(CASE, oldCase, newCase.replace(digest("7d79"), digest("7d80")))).toBeNull();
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

/** What a run of `chat` records, whose reply calls three tools, one of which pends, with the calls' starts or without. */
function callsLog(starts: boolean, configs = true): Line[] {
  const calls = { parts: ["c1", "c2", "c3"].map((id) => ({ arguments: {}, id, name: "look", type: "tool_call" })), role: "assistant" };
  const config: Json = configs ? { kind: "llm_config", effective_llm_config: { ...CHAT, _connection: null }, layered_llm_config: null } : {};
  const on = configs ? { connection: null } : {};
  const result = (id: string, startedAt: string | null) => ({ kind: "tool_result", call_id: id, output: id, started_at: startedAt });
  let n = 0;
  const own = (fields: Json, there = true) => (there ? [step("chat", ++n, fields)] : []);
  const at = (name: number) => lines.findIndex(([kind, { step: each }]) => kind === "node_step" && (each as Json)["call_id"] === `c${name}`);
  const lines: Line[] = [
    ["run_started", { effective_llm_by_static_path: { chat: CHAT }, num_workers: 0 }],
    ["node_started", { node_id: "chat" }],
    ...own(config, configs),
    ...own(reply("", { output: calls, ...on })),
  ];
  const asked = n;
  lines.push(
    ...own({ kind: "calls_started", calls: [0, 1], reply: asked }, starts),
    ...own(result("c1", "<masked>")),
    ...own({ kind: "pending", call_id: `r1/chat/${asked}/1`, index: 1, reply: asked }),
    ...own({ kind: "calls_started", calls: [2], reply: asked }, starts),
  );
  lines.push(...own(result("c3", "<masked>")), ["node_waiting", { call_ids: [`r1/chat/${asked}/1`], node_id: "chat" }], ...own(result("c2", null)));
  lines.push(["node_woken", { node_id: "chat" }], ...own(config, configs), ...own(reply("done", on)));
  const steps = [...[1, 3, 2].map(at), lines.length - 1];
  return [...lines, ["pool_commit", { key: "chat.new_messages", node_id: "chat", steps }]];
}

describe("a log whose calls' starts are recorded", () => {
  const now = log(callsLog(true), SCHEMA_VERSION);
  const before = log(callsLog(false), SCHEMA_VERSION);

  test("is the same as one at a commit that records configs, and as one at a commit that records neither", () => {
    expect(compare(LOG, before, now, [], SCHEMA_VERSION)).toEqual({ differs: null, unclear: null });
    expect(compare(LOG, log(callsLog(false, false), 45), now)).toEqual({ differs: null, unclear: null });
    // The commit's schema says which it is.
    expect(difference(LOG, before, now)).not.toBeNull();
  });

  test("with any one thing in its records changed isn't", () => {
    const left = [];
    const all = [...changes(callsLog(true))];
    expect(all.length).toBeGreaterThan(200);
    for (const [what, lines] of all) {
      const text = log((lines as Line[]).filter((line) => Array.isArray(line) && line.length === 2), SCHEMA_VERSION);
      if (text !== now && same(LOG, before, text, [], SCHEMA_VERSION)) left.push(what);
    }
    expect(left).toEqual([]);
  });
});

describe("the command", () => {
  let root: string;
  let base: string;
  const git = (...args: string[]) =>
    execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "init.defaultBranch=main", ...args], {
      cwd: root, encoding: "utf8", env: { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" },
    });
  const at = (path: string) => join(root, "tests", "conformance", "cases", path);
  const write = (path: string, text: string) => {
    mkdirSync(dirname(at(path)), { recursive: true });
    writeFileSync(at(path), text);
  };
  /** Say in the repository that its logs have the schema `version`. */
  const schema = (version: number) => {
    mkdirSync(join(root, "src", "runtime"), { recursive: true });
    writeFileSync(join(root, "src", "runtime", "log.ts"), `export const SCHEMA_VERSION = ${version};\n`);
  };
  /** The exit code and the lines of the command with `read` files named, run in `cwd`. */
  const run = (read: readonly string[] = [], cwd = root): [code: number, ...lines: string[]] => {
    const lines: string[] = [];
    const code = main([base, ...read], { cwd, write: (line) => lines.push(line) });
    return [code, ...lines];
  };

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "yian-llm-config-steps-"));
    git("init", "-q");
    schema(45);
    for (const path of [CASE, "resume/b_case.yaml", "resume/kept.yaml"]) write(path, oldCase);
    write(LOG, oldLog);
    git("add", ".");
    git("commit", "-qm", "old");
    base = git("rev-parse", "HEAD").trim();
    write(CASE, newCase);
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  test("compares each case a commit's checkout changed, from any folder", () => {
    expect(run()).toEqual([0, `same ${CASE}`, "1 changed: 1 same, 0 read, 0 left to read"]);
    expect(run([], dirname(at(LOG)))).toEqual(run());
    expect(run([], join(root, "tests"))).toEqual(run());
  });

  test("fails for a file that differs or that it can't read, until the caller read it", () => {
    write(LOG, log(NEW, SCHEMA_VERSION));
    const differs = `${LOG}\n  - [0]["payload"]["effective_llm_by_static_path"]["chat"]["connection"] is missing\n` +
      '  + [0]["payload"]["effective_llm_by_static_path"]["chat"]["connection"] = "work"';
    expect(run()).toEqual([1, `same ${CASE}`, `DIFFERS ${differs}`, "2 changed: 1 same, 0 read, 1 left to read"]);
    expect(run([LOG])).toEqual([0, `same ${CASE}`, `DIFFERS (read) ${differs}`, "2 changed: 1 same, 1 read, 0 left to read"]);
    write(LOG, "not a log\n");
    expect(run()[2]).toStartWith(`DIFFERS ${LOG}\n  can't be compared: `);
    expect(run()[0]).toBe(1);
  });

  test("fails for a file it can't judge, until the caller read it", () => {
    const fails = (schema: number) =>
      log([["run_started", { effective_llm_by_static_path: { chat: CHAT }, num_workers: 0 }], ["node_started", { node_id: "chat" }], ["node_failed", { node_id: "chat" }]], schema);
    write(LOG, fails(SCHEMA_VERSION - 1));
    git("commit", "-qam", "older");
    base = git("rev-parse", "HEAD").trim();
    write(LOG, fails(SCHEMA_VERSION));
    const why = `${LOG}\n  [2]["payload"] fails chat at its first start, which may or may not have bound its config`;
    expect(run()).toEqual([1, `READ ${why}`, "1 changed: 0 same, 0 read, 1 left to read"]);
    expect(run([LOG])).toEqual([0, `READ (read) ${why}`, "1 changed: 0 same, 1 read, 0 left to read"]);
  });

  test("fails for an added, deleted, renamed or replaced file, until the caller read it", () => {
    write("resume/added.yaml", newCase);
    git("mv", "tests/conformance/cases/resume/b_case.yaml", "tests/conformance/cases/resume/c_case.yaml");
    rmSync(at(LOG));
    rmSync(at("resume/kept.yaml"));
    symlinkSync("a_case.yaml", at("resume/kept.yaml"));
    const left = ["resume/added.yaml", "resume/b_case.yaml", "resume/c_case.yaml", "resume/kept.yaml", LOG];
    const why = ["is new", "is gone", "is new", "is now a link, or no longer one", "is gone"];
    expect(run()).toEqual([1, `same ${CASE}`, ...left.map((name, i) => `READ ${name}\n  ${why[i]}`), "6 changed: 1 same, 0 read, 5 left to read"]);
    expect(run(left).at(0)).toBe(0);
    for (const name of left) expect(run(left.filter((other) => other !== name)).at(0)).toBe(1);
  });

  test("fails when nothing changed, or when the caller read a file that needed no reading", () => {
    expect(run([CASE])).toEqual([1, `same ${CASE}`, `${CASE} was read, but it is the same`, "1 changed: 1 same, 0 read, 0 left to read"]);
    write(CASE, oldCase);
    expect(run()).toEqual([1, "0 changed: 0 same, 0 read, 0 left to read"]);
    expect(run([CASE])).toEqual([1, `${CASE} was read, but it didn't change`, "0 changed: 0 same, 0 read, 0 left to read"]);
  });

  test("reads from the commit whether its runs recorded their configs", () => {
    schema(SCHEMA_VERSION);
    write(CASE, oldCase);
    write(LOG, log(callsLog(false), SCHEMA_VERSION));
    git("add", ".");
    git("commit", "-qm", "newer");
    base = git("rev-parse", "HEAD").trim();
    write(LOG, log(callsLog(true), SCHEMA_VERSION));
    expect(run()).toEqual([0, `same ${LOG}`, "1 changed: 1 same, 0 read, 0 left to read"]);
  });

  test("needs a commit", () => {
    const lines: string[] = [];
    expect(main([], { cwd: root, write: (line) => lines.push(line) })).toBe(2);
    expect(main([base, "--all"], { cwd: root, write: (line) => lines.push(line) })).toBe(2);
    expect(lines[0]).toContain("usage:");
    expect(() => main(["nope"], { cwd: root, write: () => {} })).toThrow();
  });
});
