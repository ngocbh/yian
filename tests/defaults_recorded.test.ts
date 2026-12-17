/**
 * Recorded defaults: the `RunStartedRecord.defaults` a run starts with, its codec, and resume and
 * replay checking them against the process's `YIAN_*` values.
 */

import { existsSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";

import { buildGrow } from "../src/compile/expand.ts";
import { flowFingerprint } from "../src/compile/manifest.ts";
import { copyGraph } from "../src/compile/model.ts";
import { ComposedFlow } from "../src/compose/build/pipeline.ts";
import { LoadError } from "../src/compose/helpers/errors.ts";
import { loadFlow } from "../src/compose/loader.ts";
import {
  BUILTIN,
  DefaultsError,
  DefaultsMismatchError,
  forget,
  install,
  processEnv,
  withEnv,
} from "../src/defaults.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { advance, foldRunLog, loadRecordedFlow, runFlow } from "../src/run.ts";
import { NodeExpandedRecord, readRunLog } from "../src/runtime/log.ts";
import { RunState, replayRecords } from "../src/runtime/state.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { rejected, serving, textReply } from "./helpers/run_state_fixtures.ts";

import {
  decodeRecord,
  encodeRecord,
  RecordEnvelope,
  RunStartedRecord,
  SCHEMA_VERSION,
} from "../src/runtime/log.ts";
import { type JsonObject, logJson, parseJson } from "../src/typesys/json.ts";
import { thrownClass } from "./helpers/own_errors.ts";

// Start each test from the built-in values, whatever `YIAN_*` variables the shell sets.
beforeEach(() => install(BUILTIN));
afterEach(forget);

const dir = mkdtempSync(join(tmpdir(), "yian-defaults-recorded-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

/** Assert `fn` throws an error of exactly class `cls` with exactly `message`. */
function expectError(fn: () => unknown, cls: new (...args: never[]) => Error, message: string): void {
  let caught: unknown;
  try {
    fn();
  } catch (error) {
    caught = error;
  }
  expect((caught as Error | undefined)?.constructor).toBe(thrownClass(cls));
  expect((caught as Error).message).toBe(message);
}

/** Return a run-start record with the given recorded defaults. */
function runStarted(defaults?: unknown): RunStartedRecord {
  return new RunStartedRecord({
    flowFingerprint: "a".repeat(64),
    startWiringOverride: {},
    effectiveLlmByStaticPath: {},
    numWorkers: 0,
    defaults: defaults as Record<string, bigint>,
  });
}

const NOT_AN_INT = "RunStarted defaults value for 'MAX_TOTAL_NODES' must be an int";

test.each<[string, unknown, new (...args: never[]) => Error, string]>([
  ["string", { MAX_TOTAL_NODES: "5000" }, TypeError, NOT_AN_INT],
  ["bool", { MAX_TOTAL_NODES: true }, TypeError, NOT_AN_INT],
  ["float", { MAX_TOTAL_NODES: 5000 }, TypeError, NOT_AN_INT],
  ["empty-name", { "": 1n }, RangeError, "RunStarted defaults names must be non-empty strings"],
])("the record rejects a bad recorded value: %s", (_name, recorded, cls, message) => {
  expectError(() => runStarted(recorded), cls, message);
});

test("the record rejects a list of pairs as a type error", () => {
  expectError(() => runStarted([["MAX_TOTAL_NODES", 5000n]]), TypeError, "RunStarted defaults must be a mapping");
  expectError(
    () => runStarted(new Map([["MAX_TOTAL_NODES", 5000n]])),
    TypeError,
    "RunStarted defaults must be a mapping",
  );
});

test("the record keeps its own copy of the values", () => {
  const recorded = { MAX_TOTAL_NODES: 5000n };
  const record = runStarted(recorded);

  recorded.MAX_TOTAL_NODES = 6000n;

  expect(record.defaults).toEqual({ MAX_TOTAL_NODES: 5000n });
  expect(Object.isFrozen(record.defaults)).toBe(true);
  expect(runStarted().defaults).toEqual({});
});

/** Encode `record` as the first line of run `direct-engine-test`. */
function encode(record: RunStartedRecord): string {
  return encodeRecord(new RecordEnvelope(SCHEMA_VERSION, "direct-engine-test", 0, record));
}

/** The decoded payload of `line`, ints as `bigint`s. */
function payloadOf(line: string): JsonObject {
  return (parseJson(line, "codec") as JsonObject)["payload"] as JsonObject;
}

test("recorded values encode and decode", () => {
  const encoded = encode(runStarted({ MAX_TOTAL_NODES: 5000n }));

  expect(payloadOf(encoded)["defaults"]).toEqual({ MAX_TOTAL_NODES: 5000n });
  expect((decodeRecord(encoded).record as RunStartedRecord).defaults).toEqual({ MAX_TOTAL_NODES: 5000n });
});

test("recorded values are sorted by name", () => {
  const encoded = encode(runStarted({ MAX_TOTAL_NODES: 5000n, AGENT_RETRIES: 0n }));

  expect(Object.keys(payloadOf(encoded)["defaults"] as JsonObject)).toEqual(["AGENT_RETRIES", "MAX_TOTAL_NODES"]);
  expect(encoded).toContain('"defaults":{"AGENT_RETRIES":0,"MAX_TOTAL_NODES":5000}');
});

test.each<[string, unknown, new (...args: never[]) => Error, string]>([
  ["string", { MAX_TOTAL_NODES: "5000" }, TypeError, NOT_AN_INT],
  ["bool", { MAX_TOTAL_NODES: true }, TypeError, NOT_AN_INT],
  // A JS number is written as a float token, `5.0`.
  ["float", { MAX_TOTAL_NODES: 5 }, TypeError, NOT_AN_INT],
  ["empty-name", { "": 1n }, RangeError, "RunStarted defaults names must be non-empty strings"],
])("decode rejects a bad recorded value: %s", (_name, recorded, cls, message) => {
  const envelope = parseJson(encode(runStarted()), "codec") as { payload: Record<string, unknown> };
  envelope.payload["defaults"] = recorded;
  expectError(() => decodeRecord(logJson(envelope)), cls, message);
});

test("the default run log writes empty defaults", () => {
  const encoded = encode(runStarted());
  const decoded = decodeRecord(encoded);

  expect(encoded).toContain('"defaults":{}');
  expect((decoded.record as RunStartedRecord).defaults).toEqual({});
  expect(encodeRecord(decoded)).toBe(encoded);
});

// --- runs and resumes --- //

const TWO_STEPS = `
id: two
name: two
nodes:
  first:
    kind: code
    code: |
      return {n: 1}
  second:
    kind: code
    input:
      n: \${first.output.n}
    code: |
      return {n: inputs["n"] + 1}
output: \${second.output}
`;

const MAP = `
id: fan
name: fan
input:
  xs: !list(int)
defs:
  one:
    input:
      v: !int
    nodes:
      echo:
        kind: code
        input:
          v: \${input.v}
        code: |
          return {v: inputs["v"]}
    output: \${echo.output}
nodes:
  each:
    kind: map
    over: \${input.xs}
    call: one
    input:
      v: \${item}
output: \${each.output}
`;

const AGENT = `
id: talk
name: talk
nodes:
  ask:
    kind: agent
    prompt: say hi
output: \${ask.output}
`;

/** An environment holding only the test's credential store and `vars`. */
const envWith = (vars: Readonly<Record<string, string>> = {}) => hostEnv(dir, vars);
const AT_5000 = { YIAN_MAX_TOTAL_NODES: "5000" };

let logs = 0;
/** A fresh log path. */
const freshLog = () => join(dir, `run-${++logs}.jsonl`);

/** The lines of `path`, each with its newline. */
const linesOf = (path: string) => readFileSync(path, "utf8").split(/(?<=\n)/);

/** The `run_started` payload of the log at `path`. */
const runStartedPayload = (path: string) => JSON.parse(linesOf(path)[0]!).payload;

/** Apply `edit` to the `run_started` payload of the log at `path` and write it back canonically. */
function rewriteRunStarted(path: string, edit: (payload: Record<string, unknown>) => void): void {
  const lines = linesOf(path);
  const envelope = parseJson(lines[0]!, "codec") as { payload: Record<string, unknown> };
  edit(envelope.payload);
  lines[0] = encodeRecord(decodeRecord(logJson(envelope))) + "\n";
  writeFileSync(path, lines.join(""));
}

/** Run the two-step flow in `env` into `path`, then keep only the log up to START's success. */
async function interruptedRun(path: string, env = envWith()): Promise<void> {
  const result = await runFlow(await loadFlow(TWO_STEPS), {}, { log: path, env });
  expect(result.status).toBe("succeeded");
  // The run start (RunStarted and four commits), then START's start, commit and success.
  writeFileSync(path, linesOf(path).slice(0, 8).join(""));
}

test("the default run log writes empty defaults (run)", async () => {
  const path = freshLog();
  expect((await runFlow(await loadFlow(TWO_STEPS), {}, { log: path, env: envWith() })).status).toBe("succeeded");
  expect(runStartedPayload(path).defaults).toEqual({});
});

test("resume with a different value fails", async () => {
  const path = freshLog();
  await interruptedRun(path, envWith(AT_5000));
  const before = readFileSync(path);

  const error = await rejected(
    advance({ log: path, env: envWith({ YIAN_MAX_TOTAL_NODES: "6000" }) }),
  );

  expect(error).toBeInstanceOf(DefaultsMismatchError);
  expect((error as Error).message).toContain("YIAN_MAX_TOTAL_NODES is 6000 here");
  expect((error as Error).message).toContain("started with 5000");
  expect(readFileSync(path).equals(before)).toBe(true);
});

test("resume without the variable fails", async () => {
  const path = freshLog();
  await interruptedRun(path, envWith(AT_5000));

  const error = await rejected(advance({ log: path, env: envWith() }));

  expect(error).toBeInstanceOf(DefaultsMismatchError);
  expect((error as Error).message).toContain("set YIAN_MAX_TOTAL_NODES=5000");
});

test("resume of a default run with a variable set fails", async () => {
  const path = freshLog();
  await interruptedRun(path);

  const error = await rejected(advance({ log: path, env: envWith(AT_5000) }));

  expect(error).toBeInstanceOf(DefaultsMismatchError);
  expect((error as Error).message).toContain("unset YIAN_MAX_TOTAL_NODES");
});

test("an old log resumes as all defaults: a plain log", async () => {
  const plain = freshLog();
  await interruptedRun(plain);
  expect((await advance({ log: plain, env: envWith() })).output).toEqual({ n: 2n });
});

test("an old log resumes as all defaults: a stripped log is refused (Changed)", async () => {
  const stripped = freshLog();
  await interruptedRun(stripped, envWith(AT_5000));
  // Written raw: the codec would refuse the stripped record.
  const lines = linesOf(stripped);
  const envelope = parseJson(lines[0]!, "codec") as { payload: Record<string, unknown> };
  delete envelope.payload.defaults;
  lines[0] = logJson(envelope) + "\n";
  writeFileSync(stripped, lines.join(""));
  const before = readFileSync(stripped);

  const error = await rejected(advance({ log: stripped, env: envWith() }));

  expect(error).toBeInstanceOf(RangeError);
  expect((error as Error).message).toContain('invalid run_started payload fields; missing=["defaults"]');
  expect(readFileSync(stripped).equals(before)).toBe(true);
});

test("a mismatch is reported before the fingerprint", async () => {
  const path = freshLog();
  const zeroRetriesEnv = envWith({ YIAN_AGENT_RETRIES: "0" });
  const zeroRetries = await withEnv(zeroRetriesEnv, () => loadFlow(AGENT));
  const result = await runFlow(zeroRetries, {}, {
    log: path,
    env: zeroRetriesEnv,
    llmConfig: { provider: "anthropic", model: "claude-test" },
    models: serving(new ScriptedModel([textReply("hi")])),
  });
  expect(result.status, result.failure?.message).toBe("succeeded");
  const defaultRetries = await loadFlow(AGENT);
  expect(flowFingerprint(defaultRetries.compiled)).not.toBe(flowFingerprint(zeroRetries.compiled));

  // Resuming a finished run is enough: the check runs before anything else in replay.
  const error = await rejected(advance({ log: path, env: envWith() }));

  expect(error).toBeInstanceOf(DefaultsMismatchError);
  expect((error as Error).message).toContain("YIAN_AGENT_RETRIES");
  expect((error as Error).message).not.toContain("fingerprint");
});

test("an unknown recorded name fails", async () => {
  const path = freshLog();
  await interruptedRun(path);
  rewriteRunStarted(path, (payload) => {
    payload.defaults = { MAX_NOT_A_THING: 1n };
  });

  const error = await rejected(advance({ log: path, env: envWith() }));

  expect(error).toBeInstanceOf(DefaultsMismatchError);
  expect((error as Error).message).toContain("YIAN_MAX_NOT_A_THING");
});

/** Run `fn` with `process.env[name]` set to `value`, restoring it after. */
async function withProcessVariable<T>(name: string, value: string, fn: () => Promise<T>): Promise<T> {
  const had = Object.hasOwn(process.env, name);
  const old = process.env[name];
  process.env[name] = value;
  try {
    return await fn();
  } finally {
    if (had) process.env[name] = old;
    else delete process.env[name];
  }
}

test("a variable changed after the first read is ignored", async () => {
  // The process's values are already read (installed); the later variable is never read.
  const path = freshLog();
  await withProcessVariable("YIAN_MAX_TOTAL_NODES", "5000", async () => {
    expect((await runFlow(await loadFlow(TWO_STEPS), {}, { log: path, env: processEnv })).status).toBe("succeeded");
  });
  expect(runStartedPayload(path).defaults).toEqual({});
});

test("a bad variable fails before load", async () => {
  const flow = await loadFlow(TWO_STEPS);
  await withProcessVariable("YIAN_MAX_TOTAL_NODES", "abc", async () => {
    forget();
    const error = await rejected(loadFlow(TWO_STEPS));
    expect(error).toBeInstanceOf(DefaultsError);
    expect((error as Error).message).toContain("YIAN_MAX_TOTAL_NODES");
  });
  forget();

  const path = freshLog();
  const error = await rejected(runFlow(flow, {}, { log: path, env: envWith({ YIAN_MAX_TOTAL_NODES: "abc" }) }));
  expect(error).toBeInstanceOf(DefaultsError);
  expect((error as Error).message).toContain("YIAN_MAX_TOTAL_NODES");
  expect(existsSync(path)).toBe(false);
});

test("a node budget over the limit fails live", async () => {
  const result = await runFlow(await loadFlow(MAP), { xs: [1, 2, 3, 4, 5] }, {
    env: envWith({ YIAN_MAX_TOTAL_NODES: "3" }),
  });

  expect(result.status).toBe("failed");
  expect(result.failure!.message).toContain("expansion exceeded node budget (3)");
});

test("replay takes the node budget from the record", async () => {
  const flow = await loadFlow(MAP);
  const path = freshLog();
  expect((await runFlow(flow, { xs: [1, 2, 3, 4, 5] }, { log: path, env: envWith() })).status).toBe("succeeded");
  const envelopes = readRunLog(path);
  expect(envelopes.some((envelope) => envelope.record instanceof NodeExpandedRecord)).toBe(true);
  install({ ...BUILTIN, maxTotalNodes: 2 });

  const state = replayRecords(new RunState(copyGraph(flow.compiled)), envelopes, { growBuilder: buildGrow });

  expect(state.flow.nodes.size).toBeGreaterThan(2);
  expect(state.runDefaults).toEqual(BUILTIN);
});

test("replay takes a recorded node budget from the record", async () => {
  const flow = await loadFlow(MAP);
  const path = freshLog();
  expect((await runFlow(flow, { xs: [1, 2, 3, 4, 5] }, { log: path, env: envWith(AT_5000) })).status).toBe(
    "succeeded",
  );
  const envelopes = readRunLog(path);
  install({ ...BUILTIN, maxTotalNodes: 2 });

  const state = replayRecords(new RunState(copyGraph(flow.compiled)), envelopes, { growBuilder: buildGrow });

  expect(state.runDefaults.maxTotalNodes).toBe(5000);
});

describe("runFlow and a flow loaded under other YIAN_* values", () => {
  const AGENT = `
id: agent
name: agent
llm_config: {provider: openai, model: test-model}
nodes:
  first: {kind: agent, prompt: go, output: !str}
output: \${first.output}
`;
  const set = (settings: Readonly<Record<string, string>>) => hostEnv(dir, settings);
  const raised = set({ YIAN_AGENT_RETRIES: "4", YIAN_MODEL_RETRIES: "1" });
  let runs = 0;

  /** Run `flow` under `env` at a fresh log, or at none with `log: null`; return what to expect of it. */
  async function ran(flow: ComposedFlow, env: ReturnType<typeof set>, at: { log: string | null } = { log: join(dir, `settings-${runs++}.jsonl`) }) {
    const model = new ScriptedModel([textReply("done")], { provider: "openai", model: "test-model" });
    const result = await runFlow(flow, {}, { env, log: at.log, models: serving(model) });
    expect(result.status, result.failure?.message).toBe("succeeded");
    return at.log!;
  }

  /** Expect a run of `flow` under `env` to be refused with `message` before it makes anything; return the error. */
  async function refused(flow: ComposedFlow, env: ReturnType<typeof set>, message: string): Promise<Error> {
    const log = join(mkdtempSync(join(dir, "refused-")), "log.jsonl");
    const error = (await rejected(runFlow(flow, {}, { env, log, models: serving(new ScriptedModel([])) }))) as Error;
    expect(error).toBeInstanceOf(DefaultsMismatchError);
    expect(error.message).toBe(message);
    expect(readdirSync(dirname(log))).toEqual([]);
    return error;
  }

  const OTHER = "this flow was loaded under other YIAN_* values, so nothing could read or resume a log of its run: ";
  const WAYS = "load the flow under this env, or run it under the one it was loaded with";

  test("is refused before it makes a log, naming both values, and each way out works", async () => {
    const flow = await loadFlow(AGENT, { env: raised });
    await refused(flow, set({}), `${OTHER}YIAN_AGENT_RETRIES was 4 and is 2 here, YIAN_MODEL_RETRIES was 1 and is 6 here; ${WAYS}`);
    for (const env of [set({}), raised]) {
      const log = await ran(await loadFlow(AGENT, { env }), env);
      expect((await foldRunLog(log)).records.at(-1)!.entry.kind).toBe("node_succeeded");
    }
  });

  test("is refused when an earlier run recorded it", async () => {
    const recorded = await loadRecordedFlow(await ran(await loadFlow(AGENT, { env: raised }), raised));
    await refused(recorded!, set({ YIAN_MODEL_RETRIES: "1" }), `${OTHER}YIAN_AGENT_RETRIES was 4 and is 2 here; ${WAYS}`);
    await foldRunLog(await ran(recorded!, raised));
  });

  test("is refused when it doesn't load under the run's, saying why", async () => {
    const env = set({ YIAN_MAX_FLOW_NODES: "1" });
    const over = (await rejected(loadFlow(AGENT, { env }))) as Error;
    expect(over).toBeInstanceOf(LoadError);
    const why = `YIAN_MAX_FLOW_NODES was 100000 and is 1 here, where it doesn't load (${over.message})`;
    const error = await refused(await loadFlow(AGENT, { env: set({}) }), env, `${OTHER}${why}; ${WAYS}`);
    expect((error.cause as Error).message).toBe(over.message);
  });

  /** A flow loaded under `env` that calls `child`, which its `childResolver` gives as it is. */
  function calling(child: ComposedFlow, env: ReturnType<typeof set>): Promise<ComposedFlow> {
    const text = "id: parent\nname: parent\nuses: {child: child}\nnodes:\n  one: {kind: call, call: child}\noutput: ${one.output}\n";
    return loadFlow(text, { env, childResolver: async () => child });
  }

  test("is refused for a flow its childResolver gave, loaded under others, and loading each under the run's works", async () => {
    const why = (changed: string) =>
      `this flow, or one its childResolver gave, was loaded under other YIAN_* values, so nothing could read or resume a log of its run: ${changed}; load each of them under this env`;
    const child = await loadFlow(AGENT, { env: set({ YIAN_AGENT_RETRIES: "4" }) });
    const retries = "YIAN_AGENT_RETRIES was 4 and is 2 here";
    await refused(await calling(child, set({})), set({}), why(retries));
    // One further down counts too.
    await refused(await calling(await calling(child, set({})), set({})), set({}), why(retries));
    // Its settings keep each set of values once, however many children were loaded under it.
    const twice = "id: twice\nname: twice\nuses: {a: a, b: b}\nnodes:\n  one: {kind: call, call: a}\n  two: {kind: call, call: b}\noutput: ${one.output}\n";
    const childResolver = () => loadFlow(AGENT, { env: set({ YIAN_AGENT_RETRIES: "4" }) });
    expect((await loadFlow(twice, { env: set({}), childResolver })).settings).toHaveLength(2);
    // Running it under its own values is no way out: they aren't the child's.
    const other = set({ YIAN_MODEL_RETRIES: "1" });
    const mixed = await calling(child, other);
    await refused(mixed, set({}), why(`YIAN_MODEL_RETRIES was 1 and is 6 here, ${retries}`));
    await refused(mixed, other, why(`${retries}, YIAN_MODEL_RETRIES was 6 and is 1 here`));
    await foldRunLog(await ran(await calling(await loadFlow(AGENT, { env: set({}) }), set({})), set({})));
    // A value that isn't part of the child may differ.
    await foldRunLog(await ran(await calling(await loadFlow(AGENT, { env: other }), set({})), set({})));
  });

  /** A flow whose input is nested deeper than 8. */
  const DEEP = `id: deep\nname: deep\nnodes:\n  one: {kind: code, input: {x: ${"[".repeat(9)}1${"]".repeat(9)}}, code: return 1, output: !int}\noutput: \${one.output}\n`;

  test("is refused when only the flow its childResolver gave doesn't load under the run's, saying why", async () => {
    const env = set({ YIAN_MAX_YAML_NESTING: "8" });
    const flow = await calling(await loadFlow(DEEP, { env: set({}) }), env);
    const error = (await rejected(runFlow(flow, {}, { env, log: join(dir, "deep.jsonl") }))) as Error;
    expect(error.message).toMatch(/YIAN_MAX_YAML_NESTING was 200 and is 8 here, where it doesn't load \(.*\); load each of them under this env$/);
    expect(existsSync(join(dir, "deep.jsonl"))).toBe(false);
  });

  test("is refused when it and the flow its childResolver gave each need a limit the other wasn't loaded under", async () => {
    const child = await loadFlow(DEEP, { env: set({ YIAN_MAX_FLOW_NODES: "4" }) });
    const nodes = Array.from({ length: 6 }, (_, i) => `  n${i}: {kind: code, code: return 1, output: !int}\n`).join("");
    const text = `id: wide\nname: wide\nuses: {child: child}\nnodes:\n  one: {kind: call, call: child}\n${nodes}output: \${one.output}\n`;
    const flow = await loadFlow(text, { env: set({ YIAN_MAX_YAML_NESTING: "8" }), childResolver: async () => child });
    const env = set({ YIAN_MAX_FLOW_NODES: "4", YIAN_MAX_YAML_NESTING: "8" });
    const error = (await rejected(runFlow(flow, {}, { env, log: join(dir, "wide.jsonl") }))) as Error;
    expect(error).toBeInstanceOf(DefaultsMismatchError);
    expect(error.message).toContain("YIAN_MAX_FLOW_NODES was 100000 and is 4 here, YIAN_MAX_YAML_NESTING was 200 and is 8 here, where it doesn't load (");
    expect(existsSync(join(dir, "wide.jsonl"))).toBe(false);
  });

  test("runs when a CODE file it doesn't reach is gone for now, unless it is over a limit of the run's too", async () => {
    const file = join(dir, "away.ts");
    const text = `
id: away
name: away
nodes:
  one: {kind: code, code: return 1, output: !int}
  pick:
    kind: case
    cases:
      - {when: "\${one.output > 0}", then: here}
    else: gone
  here: {kind: code, code: return 2, output: !int}
  gone: {kind: code, code: "./away.ts:f", output: !int}
output: \${here.output :- gone.output}
`;
    writeFileSync(file, "export const f = () => 1;\n");
    const flow = await loadFlow(text, { env: set({ YIAN_MODEL_RETRIES: "1" }), baseDir: dir });
    renameSync(file, `${file}.away`);
    const log = await ran(flow, set({}));
    const error = (await rejected(runFlow(flow, {}, { env: set({ YIAN_MAX_FLOW_NODES: "1" }), log: join(dir, "over.jsonl") }))) as Error;
    expect(error.message).toContain("YIAN_MAX_FLOW_NODES was 100000 and is 1 here");
    expect(existsSync(join(dir, "over.jsonl"))).toBe(false);
    renameSync(`${file}.away`, file);
    expect((await foldRunLog(log)).records.at(-1)!.entry.kind).toBe("node_succeeded");
  });

  test("runs when no value that differs is part of it, and its log reads", async () => {
    const flow = await loadFlow(AGENT, { env: set({ YIAN_MODEL_RETRIES: "1" }) });
    const { flow: read } = await foldRunLog(await ran(flow, set({ YIAN_MAX_EVENT_BYTES: "4096" })));
    expect(flowFingerprint(read.compiled)).toBe(flowFingerprint(flow.compiled));
  });

  test("runs when it was built in code, as its readers take the flow itself, or when the run keeps no log", async () => {
    const flow = await loadFlow(AGENT, { env: raised });
    const built = new ComposedFlow(flow.compiled);
    await foldRunLog(await ran(built, set({})), { flow: built });
    await ran(flow, set({}), { log: null });
  });
});
