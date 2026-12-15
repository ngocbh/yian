/**
 * Compares conformance files with their text at an older commit, up to what two changes make of
 * them: every agent start records an `llm_config` step, and runs record connections in a new form;
 * and an agent records a `calls_started` step right before tool calls start. So a reviewer reads only
 * the files that changed in some other way:
 *
 *     bun tests/conformance/llm_config_steps.ts <commit> [<file>...]
 *
 * The files it names are those the caller read: the ones that changed in another way, and the ones this
 * can't judge. It fails for any other that isn't the same, and for one that didn't need reading.
 *
 * It brings both texts to one form, and names the first line that still differs. In the new text it
 * checks each thing the changes add against what the rest of the run says, then leaves it out:
 *
 * - the `llm_config` step that comes first at each start of a static agent, which must hold the
 *   config the run start recorded for the agent. Only a start that finds an interrupt waiting has
 *   none, when the agent has recorded no model call;
 * - the connection fields: an `llm_config` step's `_connection` and `connection` and a call-time
 *   one's `layered_llm_config`, the run start's `connection`, and the `connection` of a `model_call`
 *   step and of its events, which must be the one its start is on;
 * - each `calls_started` step, which must name calls of the agent's latest reply, in order, that have
 *   no result and didn't start since the agent did. A result with a start time, or a tool's `pending`
 *   step, must follow one that names its call;
 * - a log's schema number, which must be this yian's.
 *
 * Then it counts the steps and records the new text names (an `n`, a seq, a call id) without the
 * inserted ones. A request's digest may differ only where the request can hold a call id so
 * renumbered; the runner checks what it is. In the old text it leaves out the old `_connection`s, the
 * schema number, and all but the agents of `call_time_llm`, which are now the whole of it; at a
 * commit that records the configs already (`CONFIG_SCHEMA`), it leaves out what it does in the new
 * one. A case's comments and layout aren't compared.
 */

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { staticPathOf } from "../../src/nodes/ids.ts";
import { SCHEMA_VERSION } from "../../src/runtime/log.ts";
import { logJson, parseJson } from "../../src/typesys/json.ts";
import { type Case, readCase, type Value } from "./runner.ts";

/** One record of a run, from a log or a case's trace. */
interface Entry {
  readonly kind: string;
  readonly node: string | null;
  /** Its fields, which `normalRun` changes in place. */
  readonly data: Case;
  /** Where `data` is in the file. */
  readonly at: string;
}

/** The first log schema whose agents record their config at each start. */
const CONFIG_SCHEMA = 46;

/** The text of one side of a comparison. */
interface Side {
  /** Whether its runs record a config at each start: the new text, and one at `CONFIG_SCHEMA` or later. */
  readonly isNew: boolean;
  /** The connections the new text's runs may bind, each as an `llm_config` step records it. */
  readonly connections: readonly Case[];
  /** What the checks of the new text found. */
  readonly problems: string[];
  /** What in the new text could be right or wrong, and the text doesn't show which. */
  readonly unclear: string[];
  /** The digest of each request, taken out of its `model_call` step, in the text's order. */
  readonly digests: Digest[];
}

/** A request's digest. */
interface Digest {
  readonly at: string;
  readonly value: Value | undefined;
  /** Whether the request can hold a call id whose number the inserted steps changed. */
  readonly moved: boolean;
}

const isRecord = (value: Value | undefined): value is Case =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** Return `value` as a line for each scalar and empty collection in it: its place, then its text. */
function flat(at: string, value: Value | undefined): string[] {
  if (value === undefined) return [`${at} is missing`];
  if (Array.isArray(value) && value.length > 0) return value.flatMap((item, index) => flat(`${at}[${index}]`, item));
  if (isRecord(value) && Object.keys(value).length > 0) {
    return Object.entries(value).flatMap(([key, item]) => flat(`${at}[${JSON.stringify(key)}]`, item));
  }
  // An int is a bigint and a float a number: `1` and `1.0`.
  if (typeof value === "bigint") return [`${at} = ${value}`];
  if (typeof value === "number") return [`${at} = ${Number.isInteger(value) ? value.toFixed(1) : value}`];
  return [`${at} = ${JSON.stringify(value)}`];
}

/** Return the first line in which `actual` isn't `wanted`, with both; `null` when they are the same. */
function firstDifference(wanted: readonly string[], actual: readonly string[]): string | null {
  for (let i = 0; i < Math.max(wanted.length, actual.length); i++) {
    if (wanted[i] !== actual[i]) return `- ${wanted[i] ?? "(the end)"}\n+ ${actual[i] ?? "(the end)"}`;
  }
  return null;
}

/** Note a problem unless `actual`, at `at`, is `wanted` (`undefined` for nothing). */
function check(side: Side, at: string, actual: Value | undefined, wanted: Value | undefined): void {
  const found = firstDifference(flat(at, sorted(wanted)), flat(at, sorted(actual)));
  if (found !== null) side.problems.push(found);
}

/** Take the field `name` out of `holder`, at `at`, and check that it was `wanted`. */
function take(side: Side, at: string, holder: Case, name: string, wanted: Value | undefined): void {
  check(side, `${at}[${JSON.stringify(name)}]`, holder[name], wanted);
  delete holder[name];
}

/** Return `value` with every mapping's keys sorted. */
function sorted<T extends Value | undefined>(value: T): T {
  if (Array.isArray(value)) return value.map(sorted) as T;
  if (!isRecord(value)) return value;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sorted(value[key])])) as T;
}

/** What a run's inserted steps did to its numbers. */
interface Numbers {
  /** The seqs of the inserted steps. */
  readonly inserted: ReadonlySet<number>;
  /** Return seq `value` counted without them; any other value as it is. */
  seq(value: Value): Value;
  /** Return `value`, the number of a step of `node`, counted without them. */
  n(node: Value | undefined, value: Value): Value;
  /** The connection each `model_call` step is on, by `<node> <n>`. */
  readonly calls: ReadonlyMap<string, Value>;
}

/** Return `value` less how many of the `inserted` numbers are below it; a text that says so for one of them. */
function without(inserted: readonly number[], value: Value): Value {
  if (typeof value !== "bigint") return value;
  if (inserted.includes(Number(value))) return `${value}, an inserted step`;
  return value - BigInt(inserted.filter((number) => number < value).length);
}

/**
 * Check what the change added to the run of `entries`, take it out of their data (in the old text,
 * the old connection records) and return the numbers of its inserted steps.
 *
 * @param options.nulls Whether the text shows a `null` field of a config, as a log does and a trace doesn't.
 * @param options.ordered Whether `entries` are in log order, so an entry's place is its seq.
 * @param options.serial Whether the run has no workers, so only a host's sends and interrupts come
 *   between a node's start and its first record.
 */
function normalRun(
  entries: readonly Entry[],
  side: Side,
  { nulls, ordered, serial }: { nulls: boolean; ordered: boolean; serial: boolean },
): Numbers {
  const inserted = new Set<number>();
  const steps = new Map<string, number[]>();
  const calls = new Map<string, Value>();
  const started = entries.find(({ kind }) => kind === "run_started");
  const configs = (started?.data["effective_llm_by_static_path"] ?? {}) as Case;
  // The connection of each agent's latest start, the starts that have recorded nothing yet, and those
  // that have recorded only their config, each with the place of that.
  const on = new Map<string, Case | null>();
  const fresh = new Map<string, number>();
  const bound = new Map<string, number>();
  // Each node's last step so far, and the nodes that have recorded a model call.
  const last = new Map<string, bigint>();
  const called = new Set<string>();
  // Each node's latest reply: its step, its calls' ids, those with a result, and those started since the
  // node's latest start or wake.
  const replies = new Map<string, { n: bigint; ids: Value[]; done: Set<Value>; started: Set<Value> }>();
  // Nothing more is recorded of these starts. A cut right there says why; other records after it don't.
  const ended = (starts: ReadonlyMap<string, number>, end: number) => {
    for (const [node, seq] of starts) {
      if (!Object.hasOwn(configs, staticPathOf(node)) || (ordered && seq === end - 1)) continue;
      side.unclear.push(`${entries[seq]!.at} is the last record of a start of ${node}, which may or may not have bound its config`);
    }
  };
  // A connection serves only the agents of its provider.
  const named = (name: Value | undefined, { provider }: Case) =>
    side.connections.find((known) => known["name"] === name && known["provider"] === provider) ?? null;
  if (side.isNew) {
    for (const [path, config] of Object.entries(configs) as [string, Case][]) {
      const pinned = named(config["connection"], config);
      const where = `${started!.at}["effective_llm_by_static_path"][${JSON.stringify(path)}]`;
      if (pinned === null) take(side, where, config, "connection", undefined);
    }
  } else {
    for (const config of Object.values(configs) as Case[]) delete config["_connection"];
    const callTime = started?.data["call_time_llm"];
    if (isRecord(callTime)) {
      delete callTime["selection"];
      if (Object.keys(callTime).join() === "agents") started!.data["call_time_llm"] = callTime["agents"]!;
    }
  }
  for (const [seq, { kind, node, data, at }] of entries.entries()) {
    // A resume starts each node again that was running, so no step after it belongs to a start before it.
    if (kind === "run_resumed") {
      for (const starts of [fresh, bound]) {
        ended(starts, seq);
        starts.clear();
      }
    }
    if (node === null) continue;
    if (kind === "node_started" || kind === "node_woken") {
      fresh.set(node, seq);
      bound.delete(node);
      replies.get(node)?.started.clear();
      continue;
    }
    const startedAt = fresh.get(node);
    const isFirst = fresh.delete(node);
    const configAt = bound.get(node);
    bound.delete(node);
    const path = staticPathOf(node);
    const recorded = Object.hasOwn(configs, path) ? (configs[path] as Case) : null;
    const step = kind === "node_step" ? (data["step"] as Case) : null;
    // An agent's first start may fail on its inputs, before it records its config, or on its prompt, after.
    const failed = kind === "node_failed" && (isFirst ? !last.has(node) : configAt !== undefined && last.get(node) === 1n);
    if (failed && recorded !== null) side.unclear.push(`${at} fails ${node} at its first start, which may or may not have bound its config`);
    // An interrupt that waits for an agent with no model call is honored before anything else.
    const honored = step?.["kind"] === "interrupted" && !called.has(node);
    if (side.isNew && isFirst && recorded !== null && step?.["kind"] !== "llm_config" && !failed && !honored) {
      side.problems.push(`+ ${at} comes first after a start of ${node}, which records no llm_config step`);
    }
    if (side.isNew && honored && configAt !== undefined) {
      if (!ordered) side.unclear.push(`${at} honors an interrupt that may have waited when the start of ${node} bound its config`);
      else if ((step["by"] as bigint) < configAt) side.problems.push(`+ ${at} honors an interrupt that waited when the start of ${node} bound its config`);
    }
    if (step === null) continue;
    const n = (last.get(node) ?? 0n) + 1n;
    last.set(node, n);
    if (step["kind"] === "model_call") called.add(node);
    if (step["kind"] === "llm_config") bound.set(node, seq);
    const where = `${at}["step"]`;
    if (step["kind"] === "calls_started") {
      const reply = replies.get(node);
      const places = (step["calls"] as Value[]).map(Number);
      const named = places.map((place) => reply?.ids[place]);
      const wrong = named.some((id, i) => id === undefined || reply!.done.has(id) || reply!.started.has(id) || (i > 0 && places[i]! <= places[i - 1]!));
      if (places.length === 0 || wrong) side.problems.push(`+ ${where} names calls that can't start: ${logJson(step["calls"]!)}`);
      for (const id of named) if (id !== undefined) reply!.started.add(id);
      take(side, at, data, "step", { kind: "calls_started", reply: reply?.n ?? null, calls: places.map(BigInt) });
      take(side, at, data, "n", n);
      inserted.add(seq);
      steps.set(node, [...(steps.get(node) ?? []), Number(n)]);
      continue;
    }
    if (step["kind"] === "model_call") {
      const parts = (isRecord(step["output"]) ? (step["output"]["parts"] ?? []) : []) as Case[];
      const ids = parts.flatMap((part) => (part["type"] === "tool_call" ? [part["id"]!] : []));
      replies.set(node, { n, ids, done: new Set(), started: new Set() });
    }
    const reply = replies.get(node);
    const starts =
      step["kind"] === "tool_result"
        ? (step["started_at"] ?? null) !== null && step["call_id"]
        : step["kind"] === "pending" && step["held"] !== true && step["flow"] !== true && reply?.ids[Number(step["index"])];
    if (typeof starts === "string" && reply?.started.has(starts) === false) {
      side.problems.push(`+ ${where} is of a call that started, and no calls_started step names it`);
    }
    if (step["kind"] === "tool_result") reply?.done.add(step["call_id"]!);
    if (!side.isNew) {
      if (step["kind"] === "llm_config") delete (step["effective_llm_config"] as Case)["_connection"];
      continue;
    }
    if (step["kind"] === "llm_config") {
      const config = step["effective_llm_config"] as Case;
      const connection = named(recorded?.["connection"] ?? config["connection"], recorded ?? config);
      on.set(node, connection);
      take(side, `${where}["effective_llm_config"]`, config, "_connection", connection ?? (nulls ? null : undefined));
      take(side, `${where}["effective_llm_config"]`, config, "connection", connection?.["name"]);
      if (recorded === null) {
        // A bound connection may fill in what no layer set. The rest is the config the layers gave.
        const layers = (step["layered_llm_config"] ?? {}) as Case;
        const held: Case = connection === null ? { ...config } : { ...config, connection: connection["name"]! };
        for (const key of ["provider", "model", "connection"]) {
          if (connection !== null && !Object.hasOwn(layers, key)) delete held[key];
        }
        take(side, where, step, "layered_llm_config", held);
      } else if (isFirst) {
        const { connection: _, ...wanted }: Case = recorded;
        take(side, at, data, "step", { kind: "llm_config", effective_llm_config: wanted, layered_llm_config: null });
        take(side, at, data, "n", n);
        inserted.add(seq);
        steps.set(node, [...(steps.get(node) ?? []), Number(n)]);
        if (serial && startedAt !== seq - 1) side.unclear.push(`${at} doesn't come straight after the start of ${node}`);
      }
      continue;
    }
    if (step["kind"] === "model_call") {
      const connection = on.get(node) ?? null;
      const call = connection === null ? null : { id: connection["id"]!, name: connection["name"]! };
      calls.set(`${node} ${data["n"]}`, call);
      take(side, where, step, "connection", call);
    }
  }
  for (const starts of [fresh, bound]) ended(starts, entries.length);
  if (side.isNew) for (const config of Object.values(configs) as Case[]) delete config["connection"];
  const seqs = [...inserted];
  return {
    inserted,
    calls,
    seq: (value) => without(seqs, value),
    n: (node, value) => without(steps.get(node as string) ?? [], value),
  };
}

/** Write every number `entries` name their records and steps by as `numbers` counts it. */
function renumber(entries: readonly Entry[], numbers: Numbers): void {
  const each = (value: Value) => (Array.isArray(value) ? value.map(numbers.seq) : value);
  const change = (holder: Case, name: string, to: (value: Value) => Value) => {
    if (Object.hasOwn(holder, name)) holder[name] = to(holder[name]!);
  };
  for (const { kind, node, data } of entries) {
    if (kind === "node_succeeded") for (const name of ["commit", "messages"]) change(data, name, numbers.seq);
    if (kind === "inbox_withdrawn") change(data, "events", each);
    if (kind === "pool_commit") {
      for (const name of ["events", "steps"]) change(data, name, each);
      const from = data["from"];
      if (isRecord(from)) for (const name of Object.keys(from)) change(from, name, numbers.seq);
      if (isRecord(data["background"])) change(data["background"], "again", numbers.seq);
    }
    if (kind !== "node_step") continue;
    change(data, "n", (n) => numbers.n(node, n));
    const step = data["step"] as Case;
    if (step["kind"] === "steer") change(step, "from", each);
    if (step["kind"] === "interrupted") change(step, "by", numbers.seq);
    if (step["kind"] === "pending") change(step, "reply", (n) => numbers.n(node, n));
  }
}

/** Return `value` with the step number in each of run `runId`'s agent call ids in its text as `numbers` counts it. */
function renumberCalls(value: Value, runId: string, numbers: Numbers): Value {
  // `<run id>/<node id>/<the reply's step>/<the call's place in it>`.
  const calls = new RegExp(`(?<![\\w/])(${runId.replace(/\W/g, "\\$&")})/([\\w/#~]+?)/(\\d+)/(\\d+)(?![\\w/])`, "g");
  const replace = (item: Value): Value => {
    if (typeof item === "string") {
      return item.replace(calls, (_, run, node, n, index) => `${run}/${node}/${numbers.n(node, BigInt(n))}/${index}`);
    }
    if (Array.isArray(item)) return item.map(replace);
    if (isRecord(item)) return Object.fromEntries(Object.entries(item).map(([key, inner]) => [key, replace(inner)]));
    return item;
  };
  return replace(value);
}

/**
 * Take each request's digest out of `entries`, which `renumber` has counted. A call id reaches a
 * request from the agent's own steps, or from another node's through a commit after it.
 */
function takeDigests(entries: readonly Entry[], runId: string, numbers: Numbers, side: Side): void {
  const own = new Set<string | null>();
  let [anywhere, committed] = [false, false];
  for (const { kind, node, data, at } of entries) {
    const step = data["step"];
    if (isRecord(step) && step["kind"] === "model_call") {
      side.digests.push({ at: `${at}["step"]["request_sha256"]`, value: step["request_sha256"], moved: own.has(node) || committed });
      delete step["request_sha256"];
    }
    if (firstDifference(flat("", data), flat("", renumberCalls(data, runId, numbers))) !== null) {
      if (kind === "node_step") own.add(node);
      anywhere = true;
    }
    if (kind === "pool_commit") committed ||= anywhere;
  }
}

/** Return the first digest in `now` that isn't `old`'s, and may not be another; `null` for none. */
function digestDifference(old: readonly Digest[], now: readonly Digest[]): string | null {
  const isDigest = (value: Value | undefined) => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
  for (const [index, { at, value, moved }] of now.entries()) {
    const wanted = old[index]!.value;
    if (value !== wanted && !(moved && isDigest(value) && isDigest(wanted))) {
      return firstDifference(flat(at, wanted), flat(at, value));
    }
  }
  return null;
}

/** Return the records of the run log `text`, which a reader finds at `at`, in the form both sides share. */
function normalLog(text: string, side: Side, at: string): Value {
  const records = text
    .split("\n")
    .filter((line) => line !== "")
    .map((line, seq) => {
      const record = parseJson(line, "codec") as Case;
      if (logJson(record) !== line) throw new Error(`record ${seq} doesn't encode back to its line`);
      if (record["seq"] !== BigInt(seq)) throw new Error(`record ${seq} holds seq ${record["seq"]}`);
      delete record["seq"];
      if (side.isNew) take(side, `${at}[${seq}]`, record, "schema", BigInt(SCHEMA_VERSION));
      delete record["schema"];
      return record;
    });
  const entries = records.map((record, seq): Entry => {
    const data = record["payload"] as Case;
    const node = (data["node_id"] ?? (data["failure"] as Case | undefined)?.["node_id"] ?? null) as string | null;
    return { kind: record["kind"] as string, node, data, at: `${at}[${seq}]["payload"]` };
  });
  const serial = entries.every(({ data }) => (data["num_workers"] ?? 0n) === 0n);
  const numbers = normalRun(entries, side, { nulls: true, ordered: true, serial });
  for (const seq of numbers.inserted) {
    // A golden log masks every time, so the rest of a record is what the one before it holds.
    const rest = { ...records[seq - 1], kind: "node_step", payload: { node_id: entries[seq]!.node } };
    check(side, `${at}[${seq}]`, records[seq], rest);
  }
  const runId = records[0]!["run_id"] as string;
  const rest = entries.filter((_, seq) => !numbers.inserted.has(seq));
  renumber(rest, numbers);
  takeDigests(rest, runId, numbers, side);
  return renumberCalls(records.filter((_, seq) => !numbers.inserted.has(seq)), runId, numbers);
}

/** Return the case `text` in the form both sides share. */
function normalCase(text: string, side: Side): Value {
  const value = readCase(text);
  const files = value["files"];
  if (isRecord(files)) {
    for (const [name, file] of Object.entries(files)) {
      if (name.endsWith(".jsonl")) files[name] = normalLog(file as string, side, `["files"][${JSON.stringify(name)}]`);
    }
  }
  // The order of a result's keys means nothing: `same` doesn't read it.
  const expect = (value["expect"] = sorted(value["expect"]!)) as Case;
  if (!Array.isArray(expect["trace"])) return value;
  const trace = expect["trace"] as Value[][];
  const entries = trace.map(([kind, node, data], seq): Entry => {
    return { kind: kind as string, node: node as string | null, data: (data ?? {}) as Case, at: `["expect"]["trace"][${seq}][2]` };
  });
  const args = { ...(value["run"] as Case | undefined), ...(value["resume"] as Case | undefined) };
  // Without workers a trace is in log order, so an entry's place is its seq. With them it is grouped
  // by node, and a seq it holds can't be counted from it.
  const serial = args["num_workers"] === 0n;
  const run = normalRun(entries, side, { nulls: false, ordered: serial, serial });
  for (const seq of run.inserted) {
    check(side, `["expect"]["trace"][${seq}]`, trace[seq], ["node_step", entries[seq]!.node, {}]);
  }
  const numbers: Numbers = serial ? run : { ...run, seq: (seq) => seq };
  const rest = entries.filter((_, seq) => !run.inserted.has(seq));
  const runId = (args["run_id"] ?? "<id:1>") as string;
  renumber(rest, numbers);
  takeDigests(rest, runId, numbers, side);
  expect["trace"] = trace.filter((_, seq) => !run.inserted.has(seq));
  for (const [index, event] of ((expect["events"] ?? []) as Value[][]).entries()) {
    const data = event[1] as Case | undefined;
    if (data === undefined) continue;
    const at = `["expect"]["events"][${index}][1]`;
    if (side.isNew && /^ModelCall/.test(event[0] as string)) {
      take(side, at, data, "connection", run.calls.get(`${data["node_id"]} ${data["n"]}`) ?? undefined);
    }
    if (Object.hasOwn(data, "n")) data["n"] = numbers.n(data["node_id"], data["n"]!);
    if (Object.hasOwn(data, "seq")) data["seq"] = numbers.seq(data["seq"]!);
  }
  for (const chunk of (expect["stream"] ?? []) as Case[]) {
    if (Object.hasOwn(chunk, "n")) chunk["n"] = numbers.n(chunk["node_id"], chunk["n"]!);
  }
  const host = value["host"];
  const cut = isRecord(host) ? host["crash_after_record"] : undefined;
  if (isRecord(host) && typeof cut === "bigint") {
    // A cut after inserted steps is one after the record before them.
    let at = cut;
    while (run.inserted.has(Number(at))) at -= 1n;
    host["crash_after_record"] = numbers.seq(at);
  }
  return renumberCalls(value, runId, numbers);
}

/** What `compare` found: the first way in which the texts differ, and what it can't judge; `null` for none. */
interface Comparison {
  readonly differs: string | null;
  readonly unclear: string | null;
}

/**
 * Compare `current`, the text of the conformance file `path` (a case or a golden log), with `old`, its
 * text before the changes, up to them. A line of the first difference counts records without the
 * inserted ones, and a line of a check with them.
 *
 * @param connections The connections `current`'s runs may bind, each as an `llm_config` step
 *   records it (its `_connection`); by default none, so every connection it records must be `null`.
 * @param oldSchema The log schema of `old`'s commit (default: one before `CONFIG_SCHEMA`).
 * @throws Error when a text can't be read: a case's YAML, or a log whose records aren't in order.
 */
export function compare(
  path: string,
  old: string,
  current: string,
  connections: readonly Case[] = [],
  oldSchema: number = CONFIG_SCHEMA - 1,
): Comparison {
  const normal = (text: string, side: Side) => {
    return flat("", path.endsWith(".jsonl") ? normalLog(text, side, "") : normalCase(text, side));
  };
  // What the old text's own checks find isn't a change: only the new text's count.
  const before: Side = { isNew: oldSchema >= CONFIG_SCHEMA, connections, problems: [], unclear: [], digests: [] };
  const after: Side = { isNew: true, connections, problems: [], unclear: [], digests: [] };
  const found = firstDifference(normal(old, before), normal(current, after));
  // With nothing else different, the two texts hold the same requests.
  const differs = after.problems[0] ?? found ?? digestDifference(before.digests, after.digests);
  return { differs, unclear: after.unclear[0] ?? null };
}

/** The folder the command compares, from the repository's root. */
const CASES = "tests/conformance/cases/";

/** The file that says which log schema a commit writes. */
const SCHEMA_FILE = "src/runtime/log.ts";

/** What a file is that isn't a changed one, by git's letter for it. */
const OTHER: Readonly<Record<string, string>> = { A: "is new", D: "is gone", T: "is now a link, or no longer one" };

/**
 * Compare each case and golden log that differs from its text at a commit, writing a line for each:
 * `same`, `DIFFERS` or, for one it can't judge, `READ`. An added, deleted or replaced file is one to
 * read; a renamed one is both.
 *
 * @param args The commit, then the files under `cases/` the caller read.
 * @param options.cwd A folder in the repository (default the process's).
 * @returns The exit code: 0 when every changed file is the same but for the changes, or was read; 1 when one
 *   is neither, when nothing changed, or when the caller names a file that is the same or didn't change;
 *   2 for wrong usage.
 */
export function main(
  args: readonly string[],
  { cwd = process.cwd(), write = console.log }: { cwd?: string; write?: (line: string) => void } = {},
): number {
  const [commit, ...read] = args;
  if (commit === undefined || args.some((arg) => arg.startsWith("-"))) {
    write("usage: bun tests/conformance/llm_config_steps.ts <commit> [<file read>...]");
    return 2;
  }
  const git = (folder: string, ...command: string[]) =>
    execFileSync("git", command, { cwd: folder, encoding: "utf8", maxBuffer: 2 ** 28 });
  const root = git(cwd, "rev-parse", "--show-toplevel").replace(/\n$/, "");
  const listed = (...command: string[]) => git(root, ...command, "-z", "--", CASES).split("\0").slice(0, -1);
  const changed = new Map(listed("ls-files", "--others", "--exclude-standard").map((path) => [path, "A"]));
  const fields = listed("diff", "--name-status", "--no-renames", commit);
  for (let i = 0; i < fields.length; i += 2) changed.set(fields[i + 1]!, fields[i]!);

  const oldSchema = Number(/SCHEMA_VERSION = (\d+)/.exec(git(root, "show", `${commit}:${SCHEMA_FILE}`))![1]);
  const unread = new Set(read);
  const count = { same: 0, read: 0, left: 0 };
  for (const [path, status] of [...changed].sort(([a], [b]) => (a < b ? -1 : 1))) {
    const name = path.slice(CASES.length);
    let found: Comparison;
    if (status !== "M") found = { differs: null, unclear: OTHER[status] ?? `has git's status ${status}` };
    else {
      try {
        found = compare(name, git(root, "show", `${commit}:${path}`), readFileSync(join(root, path), "utf8"), [], oldSchema);
      } catch (error) {
        found = { differs: `can't be compared: ${(error as Error).message}`, unclear: null };
      }
    }
    const why = found.differs ?? found.unclear;
    if (why === null) {
      count.same += 1;
      write(`same ${name}`);
      continue;
    }
    const wasRead = unread.delete(name);
    count[wasRead ? "read" : "left"] += 1;
    write(`${found.differs === null ? "READ" : "DIFFERS"}${wasRead ? " (read)" : ""} ${name}\n  ${why.replaceAll("\n", "\n  ")}`);
  }
  for (const name of unread) write(`${name} was read, but it ${changed.has(CASES + name) ? "is the same" : "didn't change"}`);
  write(`${changed.size} changed: ${count.same} same, ${count.read} read, ${count.left} left to read`);
  return changed.size > 0 && count.left === 0 && unread.size === 0 ? 0 : 1;
}

// True when Bun or Node runs this file; false under a test runner.
if (import.meta.main) process.exitCode = main(process.argv.slice(2));
