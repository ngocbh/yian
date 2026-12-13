/**
 * Compares conformance files with their text at an older commit, up to what one change makes of
 * them: every agent start records an `llm_config` step, and runs record connections in a new form.
 * So a reviewer reads only the files that changed in some other way:
 *
 *     bun tests/conformance/llm_config_steps.ts <commit>
 *
 * It brings both texts to one form, and names the first line that still differs. In the new text it
 * checks each thing the change adds against what the rest of the run says, then leaves it out:
 *
 * - the `llm_config` step that comes first at each start of a static agent, which must hold the
 *   config the run start recorded for the agent;
 * - the connection fields: an `llm_config` step's `_connection` and `connection` and a call-time
 *   one's `layered_llm_config`, the run start's `connection`, and the `connection` of a `model_call`
 *   step and of its events, which must be the one its start is on;
 * - a log's schema number, which must be this yian's.
 *
 * Then it counts the steps and records the new text names (an `n`, a seq, a call id) without the
 * inserted ones. In the old text it leaves out the old `_connection`s and the schema number. A case's
 * comments and layout aren't compared.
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

/** The text of one side of a comparison. */
interface Side {
  readonly isNew: boolean;
  /** The connections the new text's runs may bind, each as an `llm_config` step records it. */
  readonly connections: readonly Case[];
  /** What the checks of the new text found. */
  readonly problems: string[];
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
  if (inserted.includes(Number(value))) return `${value}, an llm_config step`;
  return value - BigInt(inserted.filter((number) => number < value).length);
}

/**
 * Check what the change added to the run of `entries`, take it out of their data (in the old text,
 * the old connection records) and return the numbers of its inserted steps. `nulls` is whether the
 * text shows a `null` field of a config, as a log does and a trace doesn't.
 */
function normalRun(entries: readonly Entry[], side: Side, nulls: boolean): Numbers {
  const inserted = new Set<number>();
  const steps = new Map<string, number[]>();
  const calls = new Map<string, Value>();
  const started = entries.find(({ kind }) => kind === "run_started");
  const configs = (started?.data["effective_llm_by_static_path"] ?? {}) as Case;
  // The connection of each agent's latest start, and the starts that have recorded no step yet.
  const on = new Map<string, Case | null>();
  const fresh = new Set<string>();
  // Each node's last step so far.
  const last = new Map<string, bigint>();
  // A connection serves only the agents of its provider.
  const named = (name: Value | undefined, { provider }: Case) =>
    side.connections.find((known) => known["name"] === name && known["provider"] === provider) ?? null;
  if (side.isNew) {
    for (const [path, config] of Object.entries(configs) as [string, Case][]) {
      const pinned = named(config["connection"], config);
      const where = `${started!.at}["effective_llm_by_static_path"][${JSON.stringify(path)}]`;
      if (pinned === null) take(side, where, config, "connection", undefined);
    }
  } else for (const config of Object.values(configs) as Case[]) delete config["_connection"];
  for (const [seq, { kind, node, data, at }] of entries.entries()) {
    // A resume starts each node again that was running, so no step after it belongs to a start before it.
    if (kind === "run_resumed") fresh.clear();
    if (node === null) continue;
    if (kind === "node_started" || kind === "node_woken") {
      fresh.add(node);
      continue;
    }
    const isFirst = fresh.delete(node);
    const path = staticPathOf(node);
    const recorded = Object.hasOwn(configs, path) ? (configs[path] as Case) : null;
    const step = kind === "node_step" ? (data["step"] as Case) : null;
    // An agent's first start may fail on its inputs, and one that finds an interrupt waiting may
    // honor it, before it records its config.
    const excused = (kind === "node_failed" && !last.has(node)) || step?.["kind"] === "interrupted";
    if (side.isNew && isFirst && recorded !== null && step?.["kind"] !== "llm_config" && !excused) {
      side.problems.push(`+ ${at} comes first after a start of ${node}, which records no llm_config step`);
    }
    if (step === null) continue;
    const n = (last.get(node) ?? 0n) + 1n;
    last.set(node, n);
    const where = `${at}["step"]`;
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
  const numbers = normalRun(entries, side, true);
  for (const seq of numbers.inserted) {
    // A golden log masks every time, so the rest of a record is what the one before it holds.
    const rest = { ...records[seq - 1], kind: "node_step", payload: { node_id: entries[seq]!.node } };
    check(side, `${at}[${seq}]`, records[seq], rest);
  }
  renumber(entries.filter((_, seq) => !numbers.inserted.has(seq)), numbers);
  const kept = records.filter((_, seq) => !numbers.inserted.has(seq));
  return renumberCalls(kept, records[0]!["run_id"] as string, numbers);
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
  const run = normalRun(entries, side, false);
  for (const seq of run.inserted) {
    check(side, `["expect"]["trace"][${seq}]`, trace[seq], ["node_step", entries[seq]!.node, {}]);
  }
  const args = { ...(value["run"] as Case | undefined), ...(value["resume"] as Case | undefined) };
  // Without workers a trace is in log order, so an entry's place is its seq. With them it is grouped
  // by node, and a seq it holds can't be counted from it.
  const serial = args["num_workers"] === 0n;
  const numbers: Numbers = serial ? run : { ...run, seq: (seq) => seq };
  renumber(entries.filter((_, seq) => !run.inserted.has(seq)), numbers);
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
    // A cut after an inserted step is one after the record before it.
    host["crash_after_record"] = numbers.seq(run.inserted.has(Number(cut)) ? cut - 1n : cut);
  }
  return renumberCalls(value, (args["run_id"] ?? "<id:1>") as string, numbers);
}

/**
 * Return the first way in which `current`, the text of the conformance file `path` (a case or a
 * golden log), differs from `old`, its text before the change, but for the change; `null` for none.
 * A line it names counts records without the inserted ones, and the line of a failed check with them.
 *
 * @param connections The connections `current`'s runs may bind, each as an `llm_config` step records
 *   it (its `_connection`); by default none, so every connection it records must be `null`.
 * @throws Error when a text can't be read: a case's YAML, or a log whose records aren't in order.
 */
export function difference(path: string, old: string, current: string, connections: readonly Case[] = []): string | null {
  const normal = (text: string, side: Side) => {
    return flat("", path.endsWith(".jsonl") ? normalLog(text, side, "") : normalCase(text, side));
  };
  const problems: string[] = [];
  const sides = [
    normal(old, { isNew: false, connections, problems: [] }),
    normal(current, { isNew: true, connections, problems }),
  ] as const;
  return problems[0] ?? firstDifference(...sides);
}

/** The folder the command compares, from the repository's root. */
const CASES = "tests/conformance/cases/";

/**
 * Compare each case and golden log that differs from its text at the commit `args` names, writing a
 * line for each, and for an added or deleted one, which it can't compare. Return the exit code: 0
 * when each compared file is the same but for the change, 1 when one differs, 2 for wrong usage.
 */
export function main(
  args: readonly string[],
  { root = process.cwd(), write = console.log }: { root?: string; write?: (line: string) => void } = {},
): number {
  if (args.length !== 1 || args[0]!.startsWith("-")) {
    write("usage: bun tests/conformance/llm_config_steps.ts <commit>");
    return 2;
  }
  const git = (...command: string[]) => execFileSync("git", command, { cwd: root, encoding: "utf8", maxBuffer: 2 ** 28 });
  const changed = git("diff", "--name-status", "--no-renames", args[0]!, "--", CASES).split("\n").filter((line) => line !== "");
  let [compared, differing] = [0, 0];
  for (const line of changed) {
    const [status, path] = line.split("\t") as [string, string];
    const name = path.slice(CASES.length);
    if (status !== "M") {
      write(`${status === "A" ? "added" : "deleted"} ${name}`);
      continue;
    }
    let found: string | null;
    try {
      found = difference(name, git("show", `${args[0]}:${path}`), readFileSync(join(root, path), "utf8"));
    } catch (error) {
      found = `can't be compared: ${(error as Error).message}`;
    }
    compared += 1;
    if (found !== null) differing += 1;
    write(found === null ? `same ${name}` : `DIFFERS ${name}\n  ${found.replaceAll("\n", "\n  ")}`);
  }
  write(`${compared} changed: ${compared - differing} same, ${differing} ${differing === 1 ? "differs" : "differ"}`);
  return differing === 0 ? 0 : 1;
}

// True when Bun or Node runs this file; false under a test runner.
if (import.meta.main) process.exitCode = main(process.argv.slice(2));
