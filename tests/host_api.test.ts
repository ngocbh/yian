/**
 * The host calls on a run log: `send`, `complete`, `close`, `cancel` and `pendingCalls`, live
 * through this process's engine or offline under the log's lock, with their typed refusals and
 * `RunBusyError`; and a memory a host binds through the package root.
 */
import { afterAll, describe, expect, spyOn, test } from "bun:test";
import { type ChildProcess, spawn } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  unlinkSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import type { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

import { FlowOutput, START_ID } from "../src/compile/model.ts";
import { ComposedFlow } from "../src/compose/build/pipeline.ts";
import type { Node } from "../src/nodes/base.ts";
import { Parameter, ValueContract } from "../src/nodes/contracts.ts";
import { StartNode } from "../src/nodes/start/node.ts";
import { ToolNode } from "../src/nodes/tool/node.ts";
import { FileLockError, lockFile, sqliteErrorCode, withWarnings } from "../src/platform.ts";
import { LoadError } from "../src/compose/helpers/errors.ts";
import { loadFlow } from "../src/compose/loader.ts";
import { DefaultsMismatchError, ENTRIES, withEnv } from "../src/defaults.ts";
import { CallClosed, NodeStarted, NodeSucceeded, NodeWaiting, type RunEvent, RunStarted, RunWaiting } from "../src/events.ts";
import * as yian from "../src/index.ts";
import type { Embed } from "../src/llm/embeddings.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { ENV_CONNECTION_VARIABLES, PROVIDER_BASE_URL_ENV } from "../src/llm_clients/api_key_env.ts";
import {
  chatModelFromConfig,
  chatModelTakesImages,
  ConnectionFault,
  ConnectionStore,
  defaultEmbed,
  defaultModelAccess,
  embedderFromConfig,
  isStorageError,
} from "../src/llm_clients/index.ts";
import { chatModelTarget } from "../src/llm_clients/factory.ts";
import {
  advance,
  agentCall,
  agentCalls,
  cancel,
  cancelBackground,
  close,
  complete,
  DeliveryRefused,
  type DeliveryRefusal,
  inspectRun,
  interrupt,
  type PendingCall,
  pendingCalls,
  release,
  replayCompiledRunLog,
  replayRunLog,
  RunBusyError,
  runFlow,
  send,
  withdraw,
  type WithdrawnEvent,
} from "../src/run.ts";
import { JsonlRunLog, MemoryRunLog, PoolCommitRecord, readRunLog, RunCancelledRecord } from "../src/runtime/log.ts";
import { pending } from "../src/tools/context.ts";
import type { AskRequest } from "../src/tools/registry.ts";
import { FunctionTool } from "../src/tools/function_tools.ts";
import * as json from "../src/typesys/json.ts";
import { inboxType, Type, TypeCheckError, ValueKind } from "../src/typesys/values.ts";
import { gateTool, handClock } from "./helpers/inbox_fixtures.ts";
import { wordEmbed } from "./helpers/memory_fakes.ts";
import { processChatFlow, processEnv } from "./helpers/yian-host-api-child-hold.ts";
import { besideDecoys } from "./helpers/decoy_store.ts";
import { movingCwd } from "./helpers/moving_cwd.ts";
import {
  anthropicText,
  callReply,
  graph,
  NO_ENV,
  rejected,
  type Replier,
  responsesText,
  serving,
  textReply,
  toolReply,
  withFetch,
} from "./helpers/run_state_fixtures.ts";
import { seedLogin } from "./helpers/seed_login.ts";
import { EXPIRED, slowRefresh } from "./helpers/slow_refresh.ts";

const ROOT = mkdtempSync(join(tmpdir(), "host-api-"));
afterAll(() => rmSync(ROOT, { recursive: true, force: true }));
let logs = 0;

/** A new log path in the test folder. */
function freshLog(): string {
  logs += 1;
  return join(ROOT, `run-${logs}.jsonl`);
}

const env = NO_ENV;

/**
 * START with an `Inbox(str)` input `m` -> a TOOL `take: all` from it, `heard` -> END, which
 * returns `heard`'s output; `extra` nodes hang off START, wired from `extraWiring` by id.
 */
function chatFlow(extra: readonly Node[] = [], extraWiring: Record<string, Record<string, unknown>> = {}): ComposedFlow {
  const str = Type.scalar(ValueKind.STRING);
  const start = new StartNode(START_ID, { params: [new Parameter("m", { contract: new ValueContract(inboxType(str)) })] });
  const heard = new ToolNode("heard", { toolId: "take" });
  heard.params = [new Parameter("from"), new Parameter("take")];
  const wiring: Record<string, Record<string, unknown>> = { heard: { from: "${input.m}", take: "all" } };
  for (const node of extra) wiring[node.id] = extraWiring[node.id] ?? {};
  return new ComposedFlow(
    graph(
      [start, heard, ...extra],
      [[START_ID, "heard"], ...extra.map((node) => [START_ID, node.id] as const)],
      { wiring, outputs: [new FlowOutput("heard", "${heard.output}")] },
    ),
  );
}

/** A waiting run of `chatFlow()` at a fresh log, under `runEnv` (default `env`). */
async function waitingChat(runEnv: typeof env = env) {
  const log = freshLog();
  const flow = chatFlow();
  const result = await runFlow(flow, {}, { log, env: runEnv });
  expect(result.status).toBe("waiting");
  return { log, flow, runId: result.runId };
}

test("send to an idle run appends one send; advance consumes it", async () => {
  const { log, flow } = await waitingChat();
  const seq = await send(log, "m", "hi", { env, flow });
  const record = readRunLog(log)[seq]!.record as PoolCommitRecord;
  expect(record).toBeInstanceOf(PoolCommitRecord);
  expect(record.key).toBe(`${START_ID}.m`);
  expect((await advance({ log, flow, env })).output).toEqual({ events: ["hi"], closed: false });
});

test("a send while another writer holds the lock is RunBusyError and appends nothing", async () => {
  const { log, flow } = await waitingChat();
  const before = readFileSync(log);
  const holder = lockFile(`${realpathSync(log)}.lock`);
  try {
    const error = (await rejected(send(log, "m", "hi", { env, flow }))) as RunBusyError;
    expect(error).toBeInstanceOf(RunBusyError);
    expect([error.log, error.cause instanceof FileLockError]).toEqual([resolve(log), true]);
    expect(error.message).toBe(`run log ${resolve(log)} is locked by another writer (is the run still active?)`);
  } finally {
    holder.release();
  }
  expect(readFileSync(log).equals(before)).toBe(true);
});

test("advance while another writer holds the lock is RunBusyError with the lock error as cause", async () => {
  const { log, flow } = await waitingChat();
  const holder = lockFile(`${realpathSync(log)}.lock`);
  try {
    const error = (await rejected(advance({ log, flow, env }))) as RunBusyError;
    expect(error).toBeInstanceOf(RunBusyError);
    expect(error.cause).toBeInstanceOf(FileLockError);
  } finally {
    holder.release();
  }
});

/**
 * Make `call` while another holder has the lock of `log`, which lets go once `call` found it busy
 * `busy` times; return `call`'s outcome and how many times it tried the lock. `between` runs once, as
 * the holder lets go, or after the first busy try when the holder never does (`Infinity`).
 */
async function whileHeld(
  log: string,
  busy: number,
  call: () => Promise<unknown>,
  between: () => void = () => {},
): Promise<{ outcome: unknown; tries: number }> {
  const holder = lockFile(`${join(realpathSync(dirname(log)), basename(log))}.lock`);
  let tries = 0;
  const { create, resume } = JsonlRunLog;
  const tried = <A extends unknown[]>(real: (...args: A) => JsonlRunLog) =>
    (...args: A): JsonlRunLog => {
      tries += 1;
      try {
        return Reflect.apply(real, JsonlRunLog, args);
      } finally {
        if (tries === busy) holder.release();
        if (tries === (busy === Infinity ? 1 : busy)) between();
      }
    };
  const spies = [
    spyOn(JsonlRunLog, "create").mockImplementation(tried(create)),
    spyOn(JsonlRunLog, "resume").mockImplementation(tried(resume)),
  ];
  try {
    const outcome = await call().catch((error: unknown) => error);
    return { outcome, tries };
  } finally {
    for (const spy of spies) spy.mockRestore();
    if (tries < busy) holder.release();
  }
}

test("a host call that finds the lock held for a moment, as by another process's probe, tries again and lands", async () => {
  const { log, flow } = await waitingChat();
  expect(await whileHeld(log, 1, () => send(log, "m", "hi", { env, flow }))).toEqual({ outcome: expect.any(Number), tries: 2 });
  expect(await whileHeld(log, 3, () => close(log, "m", { env, flow }))).toEqual({ outcome: expect.any(Number), tries: 4 });
  const advanced = await whileHeld(log, 2, () => advance({ log, flow, env }));
  expect([(advanced.outcome as { output: unknown }).output, advanced.tries]).toEqual([{ events: ["hi"], closed: true }, 3]);
  const other = await waitingChat();
  expect(await whileHeld(other.log, 1, () => cancel(other.log, { flow }))).toEqual({ outcome: [], tries: 2 });
  const started = freshLog();
  const run = await whileHeld(started, 3, () => runFlow(chatFlow(), {}, { log: started, env }));
  expect([(run.outcome as { status: string }).status, run.tries]).toEqual(["waiting", 4]);
  // The others, on a run they have nothing to do for: each still tries the lock again.
  const idle = await waitingChat();
  for (const call of [
    () => complete(idle.log, "nope", { output: "x" }, { env, flow }),
    () => release(idle.log, "nope", { env, flow }),
    () => interrupt(idle.log, "m", { env, flow }),
    () => withdraw(idle.log, "m", { env, flow }),
    () => cancelBackground(idle.log, "m", { env, flow }),
  ]) {
    const { outcome, tries } = await whileHeld(idle.log, 1, call);
    expect([outcome instanceof RunBusyError, tries]).toEqual([false, 2]);
  }
});

test("a call whose linked folder points elsewhere once it has the lock uses that run's state, and keeps none for the first", async () => {
  const folder = join(ROOT, `linked-${(logs += 1)}`);
  const [a, b, link] = ["a", "b", "link"].map((name) => join(folder, name)) as [string, string, string];
  mkdirSync(a, { recursive: true });
  mkdirSync(b);
  symlinkSync(a, link);
  const [first, second, through] = [a, b, link].map((at) => join(at, "run.jsonl")) as [string, string, string];
  const flow = chatFlow();
  await runFlow(flow, {}, { log: first, env });
  // The same run at the same seq, so only the file tells the two apart.
  copyFileSync(first, second);
  await send(first, "m", "one", { env, flow });
  await send(second, "m", "two", { env, flow });
  const { outcome } = await whileHeld(
    through,
    1,
    () => withdraw(through, "m", { env, flow }),
    () => {
      rmSync(link);
      symlinkSync(b, link);
    },
  );
  expect((outcome as WithdrawnEvent[]).map((event) => event.value)).toEqual(["two"]);
  const seq = await send(first, "m", "three", { env, flow });
  expect(readRunLog(first).map((each) => each.seq)).toEqual(Array.from({ length: seq! + 1 }, (_, i) => i));
});

test("a log replaced while its run advances gets the state of neither run", async () => {
  const flow = await yian.loadFlow(`
id: f
name: f
input:
  m: !Inbox(str)
nodes:
  loop:
    kind: loop
    input: {m: "\${input.m}", closed: !bool false}
    until: "\${closed}"
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.m}", take: all}}
    output: {closed: "\${heard.output.closed}"}
output: \${loop.output.closed}
`);
  const [log, other] = [freshLog(), freshLog()];
  for (const at of [log, other]) expect((await runFlow(flow, {}, { log: at, env })).status).toBe("waiting");
  await send(log, "m", "hi", { env });
  const replace = () => existsSync(other) && renameSync(other, log);
  expect((await advance({ log, env, onEvent: replace })).status).toBe("waiting");
  const seq = await send(log, "m", "later", { env });
  expect(readRunLog(log).map((each) => each.seq)).toEqual(Array.from({ length: seq! + 1 }, (_, i) => i));
});

test("a lock that stays held is reported after four tries, within a second, and leaves nothing behind", async () => {
  const { log, flow } = await waitingChat();
  const before = readFileSync(log);
  const fresh = freshLog();
  for (const [at, call] of [
    [log, () => send(log, "m", "hi", { env, flow })],
    [log, () => cancel(log, { flow })],
    [log, () => advance({ log, flow, env })],
    [fresh, () => runFlow(flow, {}, { log: fresh, env })],
  ] as const) {
    const started = performance.now();
    const { outcome, tries } = await whileHeld(at, Infinity, call);
    expect(performance.now() - started).toBeLessThan(1000);
    expect([(outcome as Error).message, tries]).toEqual([`run log ${at} is locked by another writer (is the run still active?)`, 4]);
    expect([(outcome as Error).cause instanceof FileLockError, outcome instanceof RunBusyError]).toEqual([true, true]);
  }
  expect(readFileSync(log).equals(before)).toBe(true);
  // So the run can be started at its path once the lock is free.
  expect(existsSync(fresh)).toBe(false);
  expect((await runFlow(flow, {}, { log: fresh, env })).status).toBe("waiting");
});

test("an abort ends a run call's wait for the lock at once, even as the lock is let go", async () => {
  const { log, flow } = await waitingChat();
  const before = readFileSync(log);
  const fresh = freshLog();
  for (const busy of [1, Infinity]) {
    for (const [at, call] of [
      [log, (signal: AbortSignal) => advance({ log, flow, env, signal })],
      [fresh, (signal: AbortSignal) => runFlow(flow, {}, { log: fresh, env, signal })],
    ] as const) {
      const stop = new AbortController();
      const reason = new Error("stop");
      expect(await whileHeld(at, busy, () => call(stop.signal), () => stop.abort(reason))).toEqual({ outcome: reason, tries: 1 });
    }
  }
  expect(readFileSync(log).equals(before)).toBe(true);
  expect(existsSync(fresh)).toBe(false);
});

test("a call this process makes while another waits for the lock goes after it", async () => {
  const { log, flow } = await waitingChat();
  let sent: Promise<number> = Promise.resolve(-1);
  const first = await whileHeld(log, 2, () => {
    const a = send(log, "m", "a", { env, flow });
    sent = send(log, "m", "b", { env, flow });
    return a;
  });
  expect(first.outcome).toEqual(expect.any(Number));
  expect(await sent).toBe((first.outcome as number) + 1);
});

test("a send made as a run's log is created, by another path, goes to the run, not to its lock", async () => {
  const log = freshLog();
  const link = join(ROOT, `linked-${(logs += 1)}`);
  symlinkSync(ROOT, link);
  const { create } = JsonlRunLog;
  let sent: Promise<unknown> = Promise.resolve(null);
  const spy = spyOn(JsonlRunLog, "create").mockImplementation((...args) => {
    const created = Reflect.apply(create, JsonlRunLog, args);
    queueMicrotask(() => void (sent = send(log, "m", "hi", { env, flow }).catch((error: unknown) => error)));
    return created;
  });
  const opens = spyOn(JsonlRunLog, "resume");
  const flow = chatFlow();
  try {
    const result = await runFlow(flow, {}, { log: join(link, basename(log)), env });
    expect(await sent).toEqual(expect.any(Number));
    // Even a send that waits for the lock would land once the run returns, so it must not have opened the log.
    expect(opens).not.toHaveBeenCalled();
    const output = result.status === "waiting" ? (await advance({ log, flow, env })).output : result.output;
    expect(output).toEqual({ events: ["hi"], closed: false });
  } finally {
    spy.mockRestore();
    opens.mockRestore();
  }
});

test("a codeRoot is checked again on a log that was replaced while a host call waited for the lock", async () => {
  const { dir, flow } = await codeTakeFlow(true);
  const { flow: other } = await codeTakeFlow(true);
  const [log, replacement] = [freshLog(), freshLog()];
  for (const [at, each] of [[log, flow], [replacement, other]] as const) {
    expect((await runFlow(each, {}, { log: at, env })).status).toBe("waiting");
  }
  const bytes = readFileSync(replacement);
  const { outcome } = await whileHeld(
    log,
    1,
    () => send(log, "m", "hi", { env, codeRoot: join(dir, "..") }),
    () => renameSync(replacement, log),
  );
  expect((outcome as Error).message).toContain("isn't the run's code root");
  expect(readFileSync(log).equals(bytes)).toBe(true);
});

test("send and advance on a log whose lock file holds foreign data throw FileLockError naming it", async () => {
  const { log, flow } = await waitingChat();
  const lockPath = `${realpathSync(log)}.lock`;
  writeFileSync(lockPath, "garbage-not-sqlite-".padEnd(4096, "0"));
  const before = readFileSync(log);
  for (const call of [() => send(log, "m", "hi", { env, flow }), () => advance({ log, flow, env })]) {
    const error = (await rejected(call())) as FileLockError;
    expect(error).toBeInstanceOf(FileLockError);
    expect([error.path, error.reason]).toEqual([lockPath, "unsafe"]);
    expect(error.message).toBe(
      `lock file ${lockPath} holds data yian didn't write; remove it if nothing holds the lock`,
    );
    expect(sqliteErrorCode(error.cause)).toBe(26);
  }
  expect(readFileSync(log).equals(before)).toBe(true);
});

test("send takes a whole JS number for an Inbox(int), and a take reads it as an int", async () => {
  const flow = await yian.loadFlow(`
id: f
name: f
input:
  box: !Inbox(int)
nodes:
  heard:
    kind: call
    call: take
    input:
      from: \${input.box}
      take: all
output: \${heard.output.events}
`);
  const log = freshLog();
  expect((await runFlow(flow, {}, { log, env })).status).toBe("waiting");
  expect(typeof (await send(log, "box", 1, { env }))).toBe("number");
  const half = (await rejected(send(log, "box", 2.5, { env }))) as DeliveryRefused;
  expect([half.constructor, half.reason]).toEqual([DeliveryRefused, "invalid_value"]);
  await close(log, "box", { env });
  const done = await advance({ log, env });
  expect([done.status, done.output]).toEqual(["succeeded", [1n]]);
});

/** Make the next `JsonlRunLog.close` close the log, then throw; return the spy to restore. */
function failNextClose() {
  const close = JsonlRunLog.prototype.close;
  return spyOn(JsonlRunLog.prototype, "close").mockImplementationOnce(function (this: JsonlRunLog) {
    close.call(this);
    throw new Error("close failed");
  });
}

test("a send whose log close fails after the append returns its seq, with a warning", async () => {
  const { log, flow } = await waitingChat();
  const warnings: string[] = [];
  const spy = failNextClose();
  let seq: number;
  try {
    seq = await withWarnings((message) => warnings.push(message), () => send(log, "m", "hi", { env, flow }));
  } finally {
    spy.mockRestore();
  }
  expect(warnings).toEqual([`run log ${resolve(log)} holds this call's records, but closing it failed: close failed`]);
  expect(readRunLog(log).map((entry) => entry.seq).at(-1)).toBe(seq);
  expect((await advance({ log, flow, env })).output).toEqual({ events: ["hi"], closed: false });
});

test("a close failure after a refused or no-op delivery is not a warning: nothing landed", async () => {
  const { log, flow } = await waitingChat();
  const spy = failNextClose();
  try {
    const refused = (await rejected(send(log, "other", "hi", { env, flow }))) as DeliveryRefused;
    expect(refused).toBeInstanceOf(DeliveryRefused);
    expect((refused as DeliveryRefused & { notes?: string[] }).notes).toEqual(["run-log close also raised Error: close failed"]);
  } finally {
    spy.mockRestore();
  }
  expect(await close(log, "m", { env, flow })).not.toBeNull();
  const again = failNextClose();
  try {
    expect(((await rejected(close(log, "m", { env, flow }))) as Error).message).toBe("close failed");
  } finally {
    again.mockRestore();
  }
});

/** A flow that counts the notes it takes one at a time, waiting on its inbox between them. */
const COLLECT = `
id: collect
name: collect
input:
  notes: !Inbox(str)
nodes:
  gather:
    kind: loop
    input: {notes: "\${input.notes}", count: 0, closed: false}
    while: not closed
    nodes:
      heard:
        kind: call
        call: take
        input: {from: "\${input.notes}", take: one}
    output:
      count: \${input.count + len(heard.output.events)}
      closed: \${heard.output.closed}
output: \${gather.output.count}
`;

/** The characters `parseJson` reads while `call` runs. */
async function parsedDuring(call: () => Promise<unknown>): Promise<number> {
  const parse = spyOn(json, "parseJson");
  try {
    await call();
    return parse.mock.calls.reduce((total, [text]) => total + text.length, 0);
  } finally {
    parse.mockRestore();
  }
}

// `parsedDuring` spies on `parseJson` through its module, which only Bun lets a test replace.
test.if(process.versions.bun !== undefined)("a warm send and advance on a waiting run read none of the records it already holds", async () => {
  const log = freshLog();
  expect((await runFlow(await yian.loadFlow(COLLECT), {}, { log, env })).status).toBe("waiting");
  for (let i = 0; i < 40; i++) {
    await send(log, "notes", `note ${i}`, { env });
    await advance({ log, env });
  }
  const size = statSync(log).size;
  // Each call parses what it appends, a few times over, but none of the log before it.
  expect(await parsedDuring(() => send(log, "notes", "one more", { env }))).toBeLessThan(size / 10);
  expect(await parsedDuring(() => advance({ log, env }))).toBeLessThan(size / 10);
  // A rewrite that keeps the size but moves the mtime is read again, and gives the same state.
  const later = new Date(Date.now() + 5000);
  writeFileSync(log, readFileSync(log));
  utimesSync(log, later, later);
  expect(await parsedDuring(() => send(log, "notes", "after", { env }))).toBeGreaterThan(size);
  await close(log, "notes", { env });
  expect((await advance({ log, env })).output).toBe(42n);
});

test("a keyed send lands once: a repeat returns its seq and appends nothing, after a replay too", async () => {
  const { log, flow } = await waitingChat();
  const seq = await send(log, "m", "hi", { env, flow, key: "msg-1" });
  const after = readFileSync(log);
  expect(await send(log, "m", "hi", { env, flow, key: "msg-1" })).toBe(seq);
  expect(readFileSync(log).equals(after)).toBe(true);
  const reused = await refusedWith(log, () => send(log, "m", "bye", { env, flow, key: "msg-1" }), "key_reused");
  expect(reused.message).toBe(`send key 'msg-1' was used by send ${seq} with another value, inbox or by`);
  // A copy of the log has no state in this process, so the call replays it and knows the key.
  const copy = freshLog();
  copyFileSync(log, copy);
  expect(await send(copy, "m", "hi", { env, flow, key: "msg-1" })).toBe(seq);
  expect(readFileSync(copy).equals(after)).toBe(true);
  expect((await advance({ log, flow, env })).output).toEqual({ events: ["hi"], closed: false });
  for (const key of [3, ""]) {
    const error = await rejected(send(log, "m", "x", { env, flow, key: key as never }));
    expect(error).toBeInstanceOf(key === "" ? RangeError : TypeError);
  }
});

/** Expect `call` to reject with `DeliveryRefused` for `reason` and leave the file at `log` unchanged; return the error. */
async function refusedWith(log: string, call: () => Promise<unknown>, reason: DeliveryRefusal): Promise<DeliveryRefused> {
  const before = readFileSync(log);
  const error = (await rejected(call())) as DeliveryRefused;
  expect(error).toBeInstanceOf(DeliveryRefused);
  expect(error.reason).toBe(reason);
  expect(readFileSync(log).equals(before)).toBe(true);
  return error;
}

test("send refusals append nothing: unknown inbox, invalid value, closed inbox, ended run", async () => {
  const { log, flow } = await waitingChat();
  await refusedWith(log, () => send(log, "nope", "hi", { env, flow }), "unknown_inbox");
  const invalid = await refusedWith(log, () => send(log, "m", 3, { env, flow }), "invalid_value");
  expect(invalid.cause).toBeInstanceOf(TypeCheckError);
  expect(typeof (await close(log, "m", { env, flow }))).toBe("number");
  await refusedWith(log, () => send(log, "m", "hi", { env, flow }), "inbox_closed");
  expect((await advance({ log, flow, env })).status).toBe("succeeded");
  await refusedWith(log, () => send(log, "m", "hi", { env, flow }), "ended");
});

test("a send over the run's YIAN_MAX_EVENT_BYTES is too_large", async () => {
  const small = (name: string) => (name === "YIAN_MAX_EVENT_BYTES" ? "16" : env(name));
  const { log, flow } = await waitingChat(small);
  await refusedWith(log, () => send(log, "m", "a much longer event than sixteen bytes", { env: small, flow }), "too_large");
});

test("close twice: a seq, then null; a take waiting on the closed empty inbox gets closed: true", async () => {
  const { log, flow } = await waitingChat();
  expect(typeof (await close(log, "m", { env, flow }))).toBe("number");
  const before = readFileSync(log);
  expect(await close(log, "m", { env, flow })).toBeNull();
  expect(readFileSync(log).equals(before)).toBe(true);
  expect((await advance({ log, flow, env })).output).toEqual({ events: [], closed: true });
});

/** An ask handler that returns `pending()`. */
const pendingAsk = () => () => pending();

/** START -> a TOOL `ask` named `ask` with prompt "Ship?" (and `timeout` when given) -> END. */
function askFlow(timeout: string | null = null, extra: readonly Node[] = []): ComposedFlow {
  const ask = new ToolNode("ask", { toolId: "ask" });
  const wiring: Record<string, Record<string, unknown>> = { ask: { prompt: "Ship?", ...(timeout === null ? {} : { timeout }) } };
  ask.params = Object.keys(wiring.ask!).map((name) => new Parameter(name));
  for (const node of extra) wiring[node.id] = {};
  return new ComposedFlow(
    graph([ask, ...extra], [[START_ID, "ask"], ...extra.map((node) => [START_ID, node.id] as const)], {
      wiring,
      outputs: [new FlowOutput("answer", "${ask.output}")],
    }),
  );
}

/** A waiting run of `askFlow(timeout)` at a fresh log. */
async function waitingAsk(options: { timeout?: string | null; scheduler?: ReturnType<typeof handClock> } = {}) {
  const log = freshLog();
  const flow = askFlow(options.timeout ?? null);
  const tools = { ask: pendingAsk() };
  const result = await runFlow(flow, {}, { log, env, tools, scheduler: options.scheduler ?? null });
  expect(result.status).toBe("waiting");
  return { log, flow, tools, callId: `${result.runId}/ask` };
}

/** An agent whose tool call waits with nested arguments, which its run holds in the recorded reply, beside a call of `gate`. */
const AGENT_HOLD = `
id: agent-hold
name: agent-hold
llm_config: {provider: openai, model: test-model}
nodes:
  reply: {kind: agent, prompt: go, tools: [hold]}
  gate: {kind: call, call: gate}
output: \${reply.output}
`;

/** `AGENT_HOLD` loaded, with the tools and model its run takes to wait on `hold`. */
async function agentHold() {
  const hold = new FunctionTool({
    name: "hold",
    description: "holds",
    parametersJsonSchema: { type: "object", properties: { at: {} } },
    execute: () => pending(),
  });
  const gate = new FunctionTool({ name: "gate", description: "opens", parametersJsonSchema: { type: "object", properties: {} }, execute: () => "open" });
  const model = new ScriptedModel([callReply(["hold", { at: [[["deep"]]] }, "c1"])], { provider: "openai", model: "test-model" });
  return { flow: await loadFlow(AGENT_HOLD, { env }), tools: { hold, gate }, models: serving(model) };
}

test("pendingCalls lists an open ask; complete answers it and it leaves the list", async () => {
  const { log, flow, tools, callId } = await waitingAsk();
  const pendingSeq = readRunLog(log).findIndex((envelope) => envelope.kind === "node_step");
  expect(pendingCalls(log)).toEqual([
    {
      callId,
      node: "ask",
      tool: "ask",
      arguments: { prompt: "Ship?" },
      pendingSeq,
      deadline: null,
      ask: { question: "Ship?", questions: null, answerSchema: null, title: null },
      held: false,
      source: null,
      target: null,
    },
  ]);
  const seq = await complete(log, callId, { output: "yes" }, { env, flow });
  expect(readRunLog(log)[seq!]!.kind).toBe("node_step");
  expect(pendingCalls(log)).toEqual([]);
  expect((await advance({ log, flow, tools, env })).output).toBe("yes");
});

test("pendingCalls gives an ask's question as its handler got it, so a restarted host shows the same card", async () => {
  const flow = await yian.loadFlow(`
id: f
name: f
nodes:
  pick:
    kind: call
    call: ask
    node_name: Pick a plan
    input:
      questions:
        - question: Which plan?
          header: plan
          options: [{label: basic}, {label: pro, description: more seats}]
        - question: Why?
          header: why
    output:
      plan: !str
      why: !str
output: \${pick.output}
`);
  const log = freshLog();
  let seen: AskRequest | undefined;
  const ask = (request: AskRequest) => {
    seen = request;
    return pending();
  };
  expect((await runFlow(flow, {}, { log, env, tools: { ask } })).status).toBe("waiting");
  const { question, questions, answerSchema, title } = seen!;
  expect([questions?.length, answerSchema?.length, title]).toEqual([2, 2, "Pick a plan"]);
  // A host restarted mid-question has only the log.
  const [call] = pendingCalls(log);
  expect(call!.ask).toEqual({ question, questions, answerSchema, title });
  // The calls cancel closes are listed the same way.
  expect((await cancel(log))[0]!.ask).toEqual(call!.ask);
});

test("an identical repeat complete is a no-op; a different one is call_settled", async () => {
  const { log, flow, callId } = await waitingAsk();
  await complete(log, callId, { output: "yes" }, { env, flow });
  const before = readFileSync(log);
  expect(await complete(log, callId, { output: "yes" }, { env, flow })).toBeNull();
  expect(readFileSync(log).equals(before)).toBe(true);
  const error = await refusedWith(log, () => complete(log, callId, { output: "no" }, { env, flow }), "call_settled");
  expect(error.callState).toBe("answered");
});

test("complete refuses an unknown id and a take's id", async () => {
  const log = freshLog();
  const ask = new ToolNode("ask", { toolId: "ask" });
  ask.params = [new Parameter("prompt")];
  const flow = chatFlow([ask], { ask: { prompt: "Ship?" } });
  const result = await runFlow(flow, {}, { log, env, tools: { ask: pendingAsk() } });
  expect(result.status).toBe("waiting");
  await refusedWith(log, () => complete(log, "nope", { output: "x" }, { env, flow }), "unknown_call");
  await refusedWith(log, () => complete(log, `${result.runId}/heard`, { output: "x" }, { env, flow }), "not_host_call");
});

const T0 = Date.UTC(2026, 9, 24, 9, 0, 0);

test("a complete after an ask timed out and its node settled is ended", async () => {
  const { log, flow, tools, callId } = await waitingAsk({ timeout: "1s", scheduler: handClock(T0) });
  expect(pendingCalls(log)[0]!.deadline).toBe("2026-10-24T09:00:01.000Z");
  const advanced = await advance({ log, flow, tools, env, scheduler: handClock(T0 + 2000) });
  // The ask declares no `output:`, which reads as `str`, so its timeout fails it.
  expect([advanced.status, advanced.failure?.code]).toEqual(["failed", "tool.timeout"]);
  await refusedWith(log, () => complete(log, callId, { output: "late" }, { env, flow }), "ended");
});

test("cancel returns the open host calls and ends the run; later calls are ended", async () => {
  const { log, flow, tools, callId } = await waitingAsk();
  const open = pendingCalls(log);
  expect(await cancel(log, { flow })).toEqual(open);
  expect(readRunLog(log).at(-1)!.record).toBeInstanceOf(RunCancelledRecord);
  expect(pendingCalls(log)).toEqual([]);
  await refusedWith(log, () => complete(log, callId, { output: "yes" }, { env, flow }), "ended");
  await refusedWith(log, () => cancel(log, { flow }), "ended");
  expect((await advance({ log, flow, tools, env })).status).toBe("cancelled");
});

/** A copy of `log` at a fresh path: no idle state of this process is the file it left. */
function freshCopy(log: string, lines: number | null = null): string {
  const copy = freshLog();
  if (lines === null) copyFileSync(log, copy);
  else writeFileSync(copy, readFileSync(log, "utf8").split("\n").slice(0, lines).join("\n") + "\n");
  return copy;
}

test("cancel ends a run whose flow no longer loads, from its records alone", async () => {
  const { dir, flow } = await codeAskFlow();
  const log = freshLog();
  const result = await runFlow(flow, {}, { log, env, tools: { ask: pendingAsk() } });
  expect(result.status).toBe("waiting");
  unlinkSync(join(dir, "fn.ts"));
  const copy = freshCopy(log);
  const open = pendingCalls(copy);
  expect(open.map((call) => call.callId)).toEqual([`${result.runId}/ask`]);
  expect(await cancel(copy)).toEqual(open);
  expect(readRunLog(copy).at(-1)!.record).toBeInstanceOf(RunCancelledRecord);
  expect(pendingCalls(copy)).toEqual([]);
  await refusedWith(copy, () => cancel(copy), "ended");
});

test("cancel of a run built in code needs no flow", async () => {
  const { log } = await waitingAsk();
  const copy = freshCopy(log);
  expect((await cancel(copy)).map((call) => call.tool)).toEqual(["ask"]);
  expect(readRunLog(copy).at(-1)!.record).toBeInstanceOf(RunCancelledRecord);
});

test("cancel of a log cut inside its run start is refused, appending nothing", async () => {
  const { log } = await waitingAsk();
  const cut = freshCopy(log, 3);
  await refusedWith(cut, () => cancel(cut), "not_started");
});

test("cancel of an ended run read from its records is refused, appending nothing", async () => {
  const { log, flow, tools, callId } = await waitingAsk();
  await complete(log, callId, { output: "yes" }, { env, flow });
  expect((await advance({ log, flow, tools, env })).status).toBe("succeeded");
  const copy = freshCopy(log);
  await refusedWith(copy, () => cancel(copy), "ended");
});

/** An environment with every setting at a value that isn't its default. */
const changed = (name: string) => {
  const setting = ENTRIES.find((each) => each.variable === name);
  if (setting === undefined) return env(name);
  return String(setting.default === setting.minimum ? setting.default + 1 : setting.minimum);
};

describe("cancel ends a run whatever the YIAN_* values are", () => {
  const by = { kind: "user", name: "Ada" } as const;

  /** Cancel the run at `log` as a host with every setting changed, and expect its open call back and the run ended. */
  async function expectCancelled(log: string, options: Parameters<typeof cancel>[1] = {}): Promise<void> {
    const open = pendingCalls(log);
    expect(open).toHaveLength(1);
    expect(await withEnv(changed, () => cancel(log, { by, ...options }))).toEqual(open);
    expect(readRunLog(log).at(-1)!.record).toEqual(new RunCancelledRecord({ by }));
    expect(inspectRun(log).status).toBe("cancelled");
  }

  test("the host's, when the run waits in this process or was left by another", async () => {
    const { log, flow } = await waitingAsk();
    await expectCancelled(freshCopy(log));
    await expectCancelled(freshCopy(log), { flow });
    await expectCancelled(log, { flow });
  });

  test("the host's, when the open call's arguments nest deeper than the host takes", async () => {
    const log = freshLog();
    const { flow, ...options } = await agentHold();
    expect((await runFlow(flow, {}, { log, env, ...options })).status).toBe("waiting");
    await expectCancelled(freshCopy(log));
    await expectCancelled(log);
  });

  test.each(['{"AGENT_RETRIES":4}', '{"NO_SUCH":5}', '{"MAX_VALUE_NESTING":100000,"NO_SUCH":5}'])(
    "the run's, also one this yian can't take, with its flow gone: %s",
    async (defaults) => {
      const { dir, flow } = await codeAskFlow();
      const ran = freshLog();
      await runFlow(flow, {}, { log: ran, env, tools: { ask: pendingAsk() } });
      unlinkSync(join(dir, "fn.ts"));
      const log = freshLog();
      const text = readFileSync(ran, "utf8");
      expect(text).toContain('"defaults":{}');
      writeFileSync(log, text.replace('"defaults":{}', `"defaults":${defaults}`));
      await expectCancelled(log);
    },
  );

  test("it refuses env, whatever it is, and the run goes on", async () => {
    const { log } = await waitingAsk();
    const before = readFileSync(log);
    for (const given of [env, null, undefined]) {
      const error = await rejected(cancel(log, { env: given } as object));
      expect(error).toBeInstanceOf(RangeError);
      expect((error as Error).message).toBe("env was removed here: a run is cancelled whatever the YIAN_* values are; drop the option");
    }
    expect(readFileSync(log).equals(before)).toBe(true);
    // Never called: the typecheck finds an `env` in options built elsewhere too.
    const options = { codeRoot: null, env };
    // @ts-expect-error env is refused
    expect(typeof (() => cancel(log, options))).toBe("function");
  });
});

test("a node failure while an ask waits leaves pendingCalls empty", async () => {
  const log = freshLog();
  const boom = new ToolNode("boom", { toolId: "boom" });
  const flow = askFlow(null, [boom]);
  const failing = new FunctionTool({
    name: "boom",
    description: "fails",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => {
      throw new Error("boom");
    },
  });
  const result = await runFlow(flow, {}, { log, env, tools: { ask: pendingAsk(), boom: failing }, numWorkers: 0 });
  expect(result.status).toBe("failed");
  expect(readRunLog(log).some((envelope) => envelope.kind === "node_waiting")).toBe(true);
  expect(pendingCalls(log)).toEqual([]);
});

/**
 * Write, in a fresh folder, a YAML flow whose CODE node runs `./fn.ts:up`, then a TOOL `ask`;
 * loaded under the code root `<dir>/..` when `confined`.
 */
async function codeAskFlow(confined = false): Promise<{ dir: string; flow: ComposedFlow }> {
  const dir = join(mkdtempSync(join(ROOT, "code-")), "flows");
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "fn.ts"), "export function up(inputs: Record<string, any>): string {\n  return `up:${inputs.q}`;\n}\n");
  const text = [
    "id: root",
    "name: root",
    "nodes:",
    "  up:",
    "    kind: code",
    "    code: ./fn.ts:up",
    "    input:",
    "      q: hi",
    "    output: !str",
    "  ask:",
    "    kind: call",
    "    call: ask",
    "    input:",
    "      prompt: ${up.output}",
    "output: ${ask.output}",
    "",
  ].join("\n");
  writeFileSync(join(dir, "flow.yaml"), text);
  const codeRoot = confined ? join(dir, "..") : null;
  return { dir, flow: await loadFlow(text, { searchPaths: [dir], sourceLabel: "flow.yaml", codeRoot }) };
}

test("a refused delivery keeps the idle state: the next one needs no recompile", async () => {
  const { dir, flow } = await codeAskFlow();
  const log = freshLog();
  const result = await runFlow(flow, {}, { log, env, tools: { ask: pendingAsk() } });
  expect(result.status).toBe("waiting");
  unlinkSync(join(dir, "fn.ts"));
  await refusedWith(log, () => complete(log, "nope", { output: "x" }, { env }), "unknown_call");
  // Still a hit: nothing recompiles, so the missing CODE file isn't read.
  expect(typeof (await complete(log, `${result.runId}/ask`, { output: "yes" }, { env }))).toBe("number");
});

test("an offline delivery leaves an entry the next delivery reuses", async () => {
  const { dir, flow } = await codeAskFlow();
  const log = freshLog();
  const result = await runFlow(flow, {}, { log, env, tools: { ask: pendingAsk() } });
  await complete(log, `${result.runId}/ask`, { output: "yes" }, { env });
  unlinkSync(join(dir, "fn.ts"));
  // The entry the complete left is reused: the log is the file it left, so nothing recompiles.
  expect(await complete(log, `${result.runId}/ask`, { output: "yes" }, { env })).toBeNull();
});

test("a delivery leaves an entry the next advance reuses", async () => {
  const { dir, flow } = await codeAskFlow();
  const log = freshLog();
  const tools = { ask: pendingAsk() };
  const result = await runFlow(flow, {}, { log, env, tools });
  await complete(log, `${result.runId}/ask`, { output: "yes" }, { env });
  unlinkSync(join(dir, "fn.ts"));
  // A hit: nothing recompiles, so the missing CODE file isn't read.
  expect((await advance({ log, env, tools })).status).toBe("succeeded");
});

describe("a host can't pass a key or connection settings", () => {
  const SECRET = "sk-sentinel-removed-option";

  /** Return `base` holding `name` in each way a JavaScript caller can: own, inherited, `undefined`, `null`. */
  function holding(name: string, base: Record<string, unknown>): [way: string, held: Record<string, unknown>][] {
    const value = name === "headers" ? { "x-team": SECRET } : SECRET;
    return [
      ["own", { ...base, [name]: value }],
      ["inherited", Object.assign(Object.create({ [name]: value }), base)],
      ["undefined", { ...base, [name]: undefined }],
      ["null", { ...base, [name]: null }],
    ];
  }

  const FIELDS: Record<string, string> = {
    api_key:
      "llm_config.api_key is not accepted: save the key with `yian connection add NAME`, or set the provider's key variable " +
      "(such as OPENAI_API_KEY) in the run's environment",
    base_url:
      "`base_url` was removed: an endpoint belongs to its connection (`yian connection add NAME --endpoint URL`)",
    organization: "llm_config.organization is not accepted: save it with the key by `yian connection add NAME --organization ID`",
    project: "llm_config.project is not accepted: save it with the key by `yian connection add NAME --project ID`",
    headers: "llm_config.headers is not accepted: save them with the key by `yian connection add NAME --header HEADER=VARIABLE`",
  };
  for (const [field, message] of Object.entries(FIELDS)) {
    test(`runFlow refuses llmConfig.${field} however it is given, creating no log`, async () => {
      for (const provider of [undefined, "openai"]) {
        for (const [way, llmConfig] of holding(field, provider === undefined ? {} : { provider })) {
          const log = freshLog();
          const error = await rejected(runFlow(chatFlow(), {}, { log, env, llmConfig }));
          expect(error, way).toBeInstanceOf(RangeError);
          expect((error as Error).message, way).toBe(message);
          expect(existsSync(log), way).toBe(false);
        }
      }
    });
  }

  const OPTIONS: Record<string, string> = {
    apiKey:
      "apiKey was removed: save the key with `yian connection add NAME`, or set the provider's key variable (such as " +
      "OPENAI_API_KEY) in env",
    headers: "headers was removed: save them with the key by `yian connection add NAME --header HEADER=VARIABLE`",
  };
  const calls: Record<string, (log: string, options: Record<string, unknown>) => Promise<unknown>> = {
    runFlow: (_log, options) => runFlow(chatFlow(), {}, options),
    advance: (log, options) => advance(Object.assign(options, { log })),
    send: (log, options) => send(log, "m", "hi", options),
    complete: (log, options) => complete(log, "x", { output: "x" }, options),
    release: (log, options) => release(log, "x", options),
    close: (log, options) => close(log, "m", options),
    withdraw: (log, options) => withdraw(log, "m", options),
    cancel: (log, options) => cancel(log, options),
    cancelBackground: (log, options) => cancelBackground(log, "m", options),
    interrupt: (log, options) => interrupt(log, "m", options),
    agentCall: (log, options) => agentCall(log, { nodeId: "heard", n: 1 }, options),
  };
  for (const [name, call] of Object.entries(calls)) {
    test(`${name} refuses apiKey and headers however they are given, appending nothing`, async () => {
      const { log, flow } = await waitingChat();
      const before = readFileSync(log);
      for (const [option, message] of Object.entries(OPTIONS)) {
        for (const [way, options] of holding(option, { env, flow })) {
          const error = await rejected(call(log, options));
          expect(error, way).toBeInstanceOf(RangeError);
          expect((error as Error).message, way).toBe(message);
        }
      }
      expect(readFileSync(log).equals(before)).toBe(true);
    });
  }

  test("advance refuses llmConfig however it is given, appending nothing", async () => {
    const { log, flow } = await waitingChat();
    const before = readFileSync(log);
    for (const [way, options] of holding("llmConfig", { env, flow })) {
      const error = await rejected(advance(Object.assign(options, { log })));
      expect(error, way).toBeInstanceOf(RangeError);
      expect((error as Error).message, way).toBe(
        "advance takes no llmConfig: a run keeps the model settings its log recorded, and its provider's key comes " +
          "from the saved login or from env",
      );
    }
    expect(readFileSync(log).equals(before)).toBe(true);
  });

  test("a replay refuses them however they are given", async () => {
    const { log, flow } = await waitingChat();
    const records = MemoryRunLog.fromRecords(readRunLog(log));
    for (const [option, message] of Object.entries(OPTIONS)) {
      for (const [way, options] of holding(option, {})) {
        expect(() => replayRunLog(flow, records, options), way).toThrow(new RangeError(message));
        expect(() => replayCompiledRunLog(flow.compiled, records, options), way).toThrow(new RangeError(message));
      }
    }
    expect(replayRunLog(flow, records).runId).toBe(records.runId);
  });

  test("a delivery to a running run refuses them too", async () => {
    const log = freshLog();
    const refused: unknown[] = [];
    const onEvent = (event: RunEvent) => {
      if (event instanceof RunStarted) refused.push(rejected(send(log, "m", "hi", { env, apiKey: SECRET } as never)));
    };
    expect((await runFlow(chatFlow(), {}, { log, env, onEvent })).status).toBe("waiting");
    expect(((await refused[0]) as Error).message).toBe(OPTIONS["apiKey"]!);
  });
});

describe("bad arguments and logs, for every host call", () => {
  const calls = {
    send: (log: string, options = {}) => send(log, "m", "hi", options),
    complete: (log: string, options = {}) => complete(log, "x", { output: "x" }, options),
    close: (log: string, options = {}) => close(log, "m", options),
    cancel: (log: string) => cancel(log),
    pendingCalls: async (log: string) => pendingCalls(log),
  };

  for (const [name, call] of Object.entries(calls)) {
    test(`${name}: a missing log is ENOENT`, async () => {
      const error = (await rejected(call(join(ROOT, "missing.jsonl"), { env }))) as NodeJS.ErrnoException;
      expect(error.code).toBe("ENOENT");
    });

    test(`${name}: an empty log, or one not starting with run_started, is RangeError`, async () => {
      const empty = freshLog();
      writeFileSync(empty, "");
      expect(await rejected(call(empty, { env }))).toBeInstanceOf(RangeError);
      const { log } = await waitingChat();
      const headless = freshLog();
      writeFileSync(headless, readFileSync(log, "utf8").split("\n").slice(1).join("\n"));
      const before = readFileSync(headless);
      expect(await rejected(call(headless, { env }))).toBeInstanceOf(RangeError);
      expect(readFileSync(headless).equals(before)).toBe(true);
    });
  }

  for (const name of ["send", "complete", "close"] as const) {
    test(`${name}: an offline env with another YIAN_* value is DefaultsMismatchError`, async () => {
      const { log, flow } = await waitingChat();
      const other = (key: string) => (key === "YIAN_MAX_EVENT_BYTES" ? "4096" : env(key));
      const before = readFileSync(log);
      expect(await rejected(calls[name](log, { env: other, flow }))).toBeInstanceOf(DefaultsMismatchError);
      expect(readFileSync(log).equals(before)).toBe(true);
    });
  }

  test("a non-string inbox or call id is TypeError", async () => {
    const { log, flow } = await waitingChat();
    expect(await rejected(send(log, 3 as never, "hi", { env, flow }))).toBeInstanceOf(TypeError);
    expect(await rejected(close(log, null as never, { env, flow }))).toBeInstanceOf(TypeError);
    expect(await rejected(complete(log, 3 as never, { output: "x" }, { env, flow }))).toBeInstanceOf(TypeError);
    expect(await rejected(complete(log, "x", "yes" as never, { env, flow }))).toBeInstanceOf(TypeError);
  });
});

test("runFlow: a send from onEvent(RunStarted) reaches the engine", async () => {
  const log = freshLog();
  let sent: Promise<number> | null = null;
  const result = await runFlow(chatFlow(), {}, {
    log,
    env,
    onEvent: (event: RunEvent) => {
      if (event instanceof RunStarted) sent = send(log, "m", "hi");
    },
  });
  expect([result.status, result.output]).toEqual(["succeeded", { events: ["hi"], closed: false }]);
  const seq = await sent!;
  expect(readRunLog(log)[seq]!.record).toBeInstanceOf(PoolCommitRecord);
});

test("a send during a live run wakes the take while another node runs", async () => {
  const log = freshLog();
  const gate = gateTool();
  let sent: Promise<number> | null = null;
  const result = await runFlow(chatFlow([new ToolNode("gate", { toolId: "gate" })]), {}, {
    log,
    env,
    numWorkers: 2,
    tools: { gate: gate.tool },
    onEvent: (event: RunEvent) => {
      if (event instanceof NodeWaiting && event.nodeId === "heard") sent = send(log, "m", "hi");
      // The gate is held until the take has woken and committed.
      if (event instanceof NodeSucceeded && event.nodeId === "heard") gate.release();
    },
  });
  expect([result.status, result.output]).toEqual(["succeeded", { events: ["hi"], closed: false }]);
  const kinds = readRunLog(log).map((envelope) => envelope.kind);
  expect(kinds).toContain("node_woken");
  expect(kinds).not.toContain("run_waiting");
  expect(typeof (await sent!)).toBe("number");
});

test("cancel during a live run returns the open call and cancels the run, whatever the caller's YIAN_* values are", async () => {
  const log = freshLog();
  const { flow, tools, models } = await agentHold();
  const waiting = Promise.withResolvers<void>();
  let open = null as readonly PendingCall[] | null;
  const canceller = new FunctionTool({
    name: "gate",
    description: "cancels the run once the agent waits",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: async () => {
      await waiting.promise;
      open = await withEnv(changed, () => cancel(log));
      return "done";
    },
  });
  const result = await runFlow(flow, {}, {
    log,
    env,
    models,
    tools: { ...tools, gate: canceller },
    onEvent: (event: RunEvent) => {
      if (event instanceof NodeWaiting && event.nodeId === "reply") waiting.resolve();
    },
  });
  expect(result.status).toBe("cancelled");
  expect(open).toEqual([expect.objectContaining({ node: "reply", tool: "hold", arguments: { at: [[["deep"]]] } })]);
  expect(result.events.filter((event) => event instanceof CallClosed)).toEqual([
    new CallClosed({ callId: open![0]!.callId, reason: "cancelled" }),
  ]);
});

test("pendingCalls reads a log another writer holds", async () => {
  const { log, callId } = await waitingAsk();
  const holder = lockFile(`${realpathSync(log)}.lock`);
  try {
    expect(pendingCalls(log).map((call) => call.callId)).toEqual([callId]);
  } finally {
    holder.release();
  }
});

test("codeRoot: an offline call refuses a CODE file outside the recorded root before any append; inside, it appends", async () => {
  const { dir, flow } = await codeAskFlow(true);
  const out = mkdtempSync(join(ROOT, "out-"));
  const ran = freshLog();
  const result = await runFlow(flow, {}, { log: ran, env, tools: { ask: pendingAsk() } });
  // A copy has no registry entry, so each call recompiles the recorded flow.
  const log = freshLog();
  copyFileSync(ran, log);
  const code = readFileSync(join(dir, "fn.ts"));
  renameSync(join(dir, "fn.ts"), join(out, "fn.ts"));
  symlinkSync(join(out, "fn.ts"), join(dir, "fn.ts"));
  const callId = `${result.runId}/ask`;
  const options = { env };
  const before = readFileSync(log);
  // A cancel reads only the records, so it compiles no CODE file (see "cancel ends a run whose
  // flow no longer loads").
  for (const call of [
    () => send(log, "m", "hi", options),
    () => complete(log, callId, { output: "yes" }, options),
    () => close(log, "m", options),
  ]) {
    const error = await rejected(call());
    expect(error).toBeInstanceOf(LoadError);
    expect((error as Error).message).toEndWith(" is outside the code root");
    expect(readFileSync(log).equals(before)).toBe(true);
  }
  unlinkSync(join(dir, "fn.ts"));
  writeFileSync(join(dir, "fn.ts"), code);
  expect(typeof (await complete(log, callId, { output: "yes" }, options))).toBe("number");
  expect((await cancel(log)).map((call) => call.callId)).toEqual([]);
  expect(readRunLog(log).at(-1)!.record).toBeInstanceOf(RunCancelledRecord);
});

const HOLD_SCRIPT = fileURLToPath(new URL("./helpers/yian-host-api-child-hold.ts", import.meta.url));
const SEND_SCRIPT = fileURLToPath(new URL("./helpers/yian-host-api-child-send.ts", import.meta.url));
const CHECK_SCRIPT = fileURLToPath(new URL("./helpers/yian-host-api-child-check.ts", import.meta.url));
const PROBE_SCRIPT = fileURLToPath(new URL("./helpers/yian-host-api-child-probe.ts", import.meta.url));
// Without `--no-install`, Bun may try to install the script's imports from the network.
const FLAGS = process.versions.bun === undefined ? [] : ["--no-install"];

/** Spawn the child `script` with `args`, piping its stdio, killed after 20 seconds. */
function child(script: string, args: readonly string[]): ChildProcess {
  return spawn(process.execPath, [...FLAGS, script, ...args], { stdio: ["pipe", "pipe", "pipe"], timeout: 20_000 });
}

/** The first line `stream` writes; rejects if it closes or errors first. */
function firstLine(stream: Readable): Promise<string> {
  return new Promise((resolve, reject) => {
    let text = "";
    const onData = (chunk: Buffer) => {
      text += chunk.toString("utf8");
      const end = text.indexOf("\n");
      if (end >= 0) {
        stream.off("data", onData);
        resolve(text.slice(0, end));
      }
    };
    stream.on("data", onData);
    stream.once("close", () => reject(new Error(`the stream closed before a line: ${JSON.stringify(text)}`)));
    stream.once("error", reject);
  });
}

/** The child's exit code, once it closes (resolves on `close`; rejects on `error`). */
function exited(proc: ChildProcess): Promise<number | null> {
  return new Promise((resolve, reject) => {
    if (proc.exitCode !== null || proc.signalCode !== null) {
      resolve(proc.exitCode);
      return;
    }
    proc.once("close", (code) => resolve(code));
    proc.once("error", reject);
  });
}

/** Kill `proc` unless it has exited. */
function reap(proc: ChildProcess): void {
  if (proc.exitCode === null && proc.signalCode === null) proc.kill("SIGKILL");
}

test("a send while another process moves the run is RunBusyError; after it ends, the send lands", async () => {
  const log = freshLog();
  const proc = child(HOLD_SCRIPT, [log]);
  try {
    expect(await firstLine(proc.stdout!)).toBe("locked");
    const flow = processChatFlow();
    expect(await rejected(send(log, "m", "hi", { env: processEnv, flow }))).toBeInstanceOf(RunBusyError);
    proc.stdin!.end("go\n");
    // Its run ended waiting on the take.
    expect(await exited(proc)).toBe(0);
    expect(typeof (await send(log, "m", "hi", { env: processEnv, flow }))).toBe("number");
    expect((await advance({ log, flow, env: processEnv, tools: { gate: openGate() } })).output).toEqual({
      events: ["hi"],
      closed: false,
    });
  } finally {
    reap(proc);
  }
}, 30_000);

test("sends to a waiting run never fail busy while other processes probe its lock", async () => {
  const { log, flow } = await waitingChat();
  const probes = [child(PROBE_SCRIPT, [log]), child(PROBE_SCRIPT, [log])];
  try {
    for (const probe of probes) expect(await firstLine(probe.stdout!)).toBe("probing");
    for (let i = 0; i < 50; i++) expect(typeof (await send(log, "m", `m${i}`, { env, flow }))).toBe("number");
    for (const probe of probes) probe.stdin!.end();
    for (const probe of probes) expect(await exited(probe)).toBe(0);
  } finally {
    for (const probe of probes) reap(probe);
  }
}, 30_000);

/** A `gate` tool that opens at once. */
function openGate(): FunctionTool {
  return new FunctionTool({
    name: "gate",
    description: "opens at once",
    parametersJsonSchema: { type: "object", properties: {} },
    execute: () => "opened",
  });
}

test("a send from another process to a run this one left waiting: advance rebuilds and reads it", async () => {
  const log = freshLog();
  const flow = processChatFlow();
  const tools = { gate: openGate() };
  expect((await runFlow(flow, {}, { log, env: processEnv, tools })).status).toBe("waiting");
  const proc = child(SEND_SCRIPT, [log, "send"]);
  try {
    proc.stdin!.end();
    const line = firstLine(proc.stdout!);
    expect(await exited(proc)).toBe(0);
    expect(typeof JSON.parse(await line)).toBe("number");
    const advanced = await advance({ log, flow, env: processEnv, tools });
    expect([advanced.status, advanced.output]).toEqual(["succeeded", { events: ["from child"], closed: false }]);
  } finally {
    reap(proc);
  }
}, 30_000);

test("registry hit: after advance waits, a call needs no recompile until another process appends", async () => {
  const { dir, flow } = await codeAskFlow();
  const log = freshLog();
  const tools = { ask: pendingAsk() };
  const result = await runFlow(flow, {}, { log, env, tools });
  expect((await advance({ log, env, tools })).status).toBe("waiting");
  const code = readFileSync(join(dir, "fn.ts"));
  unlinkSync(join(dir, "fn.ts"));
  // A hit: nothing recompiles, so the missing CODE file isn't read.
  expect(typeof (await complete(log, `${result.runId}/ask`, { output: "yes" }, { env }))).toBe("number");
  writeFileSync(join(dir, "fn.ts"), code);
  const proc = child(SEND_SCRIPT, [log, "cancel"]);
  try {
    proc.stdin!.end();
    const line = firstLine(proc.stdout!);
    expect(await exited(proc)).toBe(0);
    expect(JSON.parse(await line)).toEqual([]);
  } finally {
    reap(proc);
  }
  unlinkSync(join(dir, "fn.ts"));
  // The other process changed the log: the miss recompiles, and the CODE file is gone.
  expect(await rejected(complete(log, `${result.runId}/ask`, { output: "yes" }, { env }))).toBeInstanceOf(LoadError);
}, 30_000);

/**
 * Write, in a fresh folder, a YAML flow whose CODE node runs `./fn.ts:up` beside a take from inbox
 * `m`; loaded under the code root `<dir>/..` when `confined`.
 */
async function codeTakeFlow(confined = false): Promise<{ dir: string; flow: ComposedFlow }> {
  const dir = join(mkdtempSync(join(ROOT, "code-take-")), "flows");
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "fn.ts"), "export function up(): string {\n  return \"up\";\n}\n");
  const text = [
    "id: root",
    "name: root",
    "input:",
    "  m: !Inbox(str)",
    "nodes:",
    "  up:",
    "    kind: code",
    "    code: ./fn.ts:up",
    "    output: !str",
    "  heard:",
    "    kind: call",
    "    call: take",
    "    input:",
    "      from: ${input.m}",
    "      take: all",
    "output:",
    "  up: ${up.output}",
    "  heard: ${heard.output}",
    "",
  ].join("\n");
  writeFileSync(join(dir, "flow.yaml"), text);
  const codeRoot = confined ? join(dir, "..") : null;
  return { dir, flow: await loadFlow(text, { searchPaths: [dir], sourceLabel: "flow.yaml", codeRoot }) };
}

test("YAML: a refused send keeps the idle state, so a good send needs no recompile", async () => {
  const { dir, flow } = await codeTakeFlow();
  const log = freshLog();
  expect((await runFlow(flow, {}, { log, env })).status).toBe("waiting");
  unlinkSync(join(dir, "fn.ts"));
  await refusedWith(log, () => send(log, "nope", "hi", { env }), "unknown_inbox");
  // Still a hit: nothing recompiles, so the missing CODE file isn't read.
  expect(typeof (await send(log, "m", "hi", { env }))).toBe("number");
  expect(typeof (await close(log, "m", { env }))).toBe("number");
});

test("YAML codeRoot: send and close append once the CODE file is inside the recorded root", async () => {
  const { dir, flow } = await codeTakeFlow(true);
  const root = join(dir, "..");
  const out = mkdtempSync(join(ROOT, "out-"));
  const ran = freshLog();
  expect((await runFlow(flow, {}, { log: ran, env })).status).toBe("waiting");
  // A copy has no registry entry, so a call recompiles the recorded flow.
  const log = freshLog();
  copyFileSync(ran, log);
  const code = readFileSync(join(dir, "fn.ts"));
  renameSync(join(dir, "fn.ts"), join(out, "fn.ts"));
  symlinkSync(join(out, "fn.ts"), join(dir, "fn.ts"));
  const before = readFileSync(log);
  for (const call of [() => send(log, "m", "hi", { env }), () => close(log, "m", { env, codeRoot: root })]) {
    expect(await rejected(call())).toBeInstanceOf(LoadError);
    expect(readFileSync(log).equals(before)).toBe(true);
  }
  unlinkSync(join(dir, "fn.ts"));
  writeFileSync(join(dir, "fn.ts"), code);
  expect(typeof (await send(log, "m", "hi", { env, codeRoot: root }))).toBe("number");
  expect(typeof (await close(log, "m", { env, codeRoot: root }))).toBe("number");
  expect((await advance({ log, env, codeRoot: root })).output).toEqual({ up: "up", heard: { events: ["hi"], closed: true } });
});

test("a host call passing another codeRoot than the recorded one is refused before any append", async () => {
  const { dir, flow } = await codeTakeFlow(true);
  const log = freshLog();
  expect((await runFlow(flow, {}, { log, env })).status).toBe("waiting");
  const before = readFileSync(log);
  const recorded = realpathSync(join(dir, ".."));
  for (const call of [() => send(log, "m", "hi", { env, codeRoot: dir }), () => close(log, "m", { env, codeRoot: dir })]) {
    const error = await rejected(call());
    expect(error).toBeInstanceOf(RangeError);
    expect((error as Error).message).toBe(
      `run log ${log}: codeRoot '${realpathSync(dir)}' isn't the run's code root (the run recorded '${recorded}'); ` +
        "leave out codeRoot",
    );
    expect(readFileSync(log).equals(before)).toBe(true);
  }
  expect(typeof (await send(log, "m", "hi", { env, codeRoot: join(dir, "..") }))).toBe("number");
});

test("a send to a running run passing another codeRoot than the recorded one is refused too", async () => {
  const { dir, flow } = await codeTakeFlow(true);
  const log = freshLog();
  let wrong: Promise<unknown> | null = null;
  const result = await runFlow(flow, {}, {
    log,
    env,
    onEvent: (event: RunEvent) => {
      if (event instanceof NodeStarted && event.nodeId === "up") wrong = rejected(send(log, "m", "hi", { env, codeRoot: dir }));
    },
  });
  expect(result.status).toBe("waiting");
  const error = await wrong!;
  expect(error).toBeInstanceOf(RangeError);
  expect((error as Error).message).toContain("isn't the run's code root");
  // Nothing was sent: no record holds the event.
  expect(readFileSync(log, "utf8")).not.toContain('"hi"');
});

test("a relative codeRoot resolves before a call waits on another holder, so a directory change can't move it", async () => {
  const cwd = process.cwd();
  for (const call of [
    (log: string) => send(log, "m", "late", { env, codeRoot: ".." }),
    (log: string) => advance({ log, env, codeRoot: ".." }),
  ]) {
    // The run records `dir/..` as its code root; `out/..` is ROOT, another folder.
    const { dir, flow } = await codeTakeFlow(true);
    const out = mkdtempSync(join(ROOT, "out-"));
    const log = freshLog();
    expect((await runFlow(flow, {}, { log, env })).status).toBe("waiting");
    process.chdir(dir);
    try {
      const first = send(log, "m", "hi", { env });
      const second = call(log);
      process.chdir(out);
      expect(typeof (await first)).toBe("number");
      await second;
    } finally {
      process.chdir(cwd);
    }
  }
});

for (const numWorkers of [0, 2]) {
  test(`numWorkers ${numWorkers}: a send as the run starts waiting lands, and is read live or by the next advance`, async () => {
    const log = freshLog();
    const flow = chatFlow();
    let sent: Promise<number> | null = null;
    const result = await runFlow(flow, {}, {
      log,
      env,
      numWorkers,
      onEvent: (event: RunEvent) => {
        if (event instanceof NodeWaiting && event.nodeId === "heard") sent = send(log, "m", "hi", { env, flow });
      },
    });
    const seq = await sent!;
    expect(readRunLog(log)[seq]!.record).toBeInstanceOf(PoolCommitRecord);
    const done = result.status === "waiting" ? await advance({ log, flow, env }) : result;
    expect([done.status, done.output]).toEqual(["succeeded", { events: ["hi"], closed: false }]);
  });

  test(`numWorkers ${numWorkers}: a send and an advance just after the loop ended wait for the run's close, then the advance reads the send`, async () => {
    const log = freshLog();
    const flow = chatFlow();
    let sent: Promise<number> | null = null;
    let advanced: Promise<Awaited<ReturnType<typeof advance>>> | null = null;
    const result = await runFlow(flow, {}, {
      log,
      env,
      numWorkers,
      onEvent: (event: RunEvent) => {
        if (event instanceof RunWaiting) {
          // A microtask later the loop has ended, but runFlow hasn't closed the run yet.
          const gap = Promise.resolve();
          sent = gap.then(() => send(log, "m", "hi", { env, flow }));
          advanced = gap.then(() => advance({ log, flow, env }));
        }
      },
    });
    expect(result.status).toBe("waiting");
    await sent!;
    const done = await advanced!;
    expect([done.status, done.output]).toEqual(["succeeded", { events: ["hi"], closed: false }]);
  });
}

test("complete refuses {output: undefined}", async () => {
  const { log, flow, callId } = await waitingAsk();
  expect(await rejected(complete(log, callId, { output: undefined }, { env, flow }))).toBeInstanceOf(TypeError);
});

test("a host binds a FileMemory from the package root, and a run through the root reads and writes it", async () => {
  const folder = mkdtempSync(join(ROOT, "memory-"));
  writeFileSync(join(folder, "MEMORY.md"), "Prefer short answers.");
  const lessons = new yian.FileMemory({ root: folder, id: "host/lessons" });
  expect(lessons).toBeInstanceOf(yian.MemoryBase);
  expect(yian.isMemory(lessons)).toBe(true);
  const flow = await yian.loadFlow(`
id: f
name: f
llm_config: {provider: anthropic, model: claude-test}
input:
  lessons: !FileMemory
nodes:
  answer:
    kind: agent
    input:
      lessons: \${input.lessons}
    tools: [{lessons: [append]}]
    prompt: "\${lessons} go"
    output: !str
output: \${answer.output}
`);
  const model = new ScriptedModel(
    [callReply(["lessons_append", { path: "a.md", text: "Cite sources." }, "c1"]), textReply("done")],
    { provider: "anthropic", model: "claude-test" },
  );
  const result = await yian.runFlow(flow, { lessons }, { models: serving(model), env, log: freshLog() });
  expect([result.status, result.output]).toEqual(["succeeded", "done"]);
  expect(JSON.stringify(model.requests[0])).toContain("Prefer short answers.");
  expect(readFileSync(join(folder, "a.md"), "utf8")).toBe("Cite sources.");
});

test("a host binds a VectorDBMemory from the package root; an agent adds an item and a TOOL node finds it", async () => {
  const cases = new yian.VectorDBMemory({
    path: join(mkdtempSync(join(ROOT, "vector-")), "cases.db"),
    id: "host/cases",
    embedding: { provider: "openai", model: "small" },
    embed: wordEmbed(),
  });
  expect(yian.isMemory(cases)).toBe(true);
  const flow = await yian.loadFlow(`
id: f
name: f
llm_config: {provider: anthropic, model: claude-test}
input:
  cases: !VectorDBMemory
nodes:
  keep:
    kind: agent
    input:
      cases: \${input.cases}
    tools: [{cases: [add]}]
    prompt: "\${cases} keep it"
    output: !str
  found:
    kind: call
    depends_on: [keep]
    call: {cases: search}
    input:
      query: bravo
      k: 1
output: \${found.output}
`);
  const model = new ScriptedModel([callReply(["cases_add", { text: "bravo outage" }, "c1"]), textReply("kept")], {
    provider: "anthropic",
    model: "claude-test",
  });
  const result = await yian.runFlow(flow, { cases }, { models: serving(model), env, log: freshLog() });
  expect(result.status, result.failure?.message).toBe("succeeded");
  expect((result.output as { items: { text: string }[] }).items.map((item) => item.text)).toEqual(["bravo outage"]);
});

describe("connections: the saved connections a host passes", () => {
  const OWN_KEY = "sk-own-2c9d4e6f";
  const REFUSED = "omit `connections` for the environment's store, or pass `false` for none";
  /** Not stores: what a host passes whose lookup of its own store found nothing. */
  const NONE = [null, undefined] as unknown as readonly false[];

  /** A folder for one store, as private as the store asks. */
  const ownPath = () => join(mkdtempSync(join(ROOT, "own-")), "auth.json");

  /** The key a request sent. */
  const keyOf = (sent: { headers: Headers }) =>
    sent.headers.get("x-api-key") ?? sent.headers.get("authorization")?.replace(/^Bearer /, "");

  /** Answer an embeddings request with one vector, a Messages request and a Responses request with text. */
  const answer: Replier = ({ url }) => {
    if (url.endsWith("/embeddings")) return globalThis.Response.json({ data: [{ index: 0, embedding: [1, 0] }] });
    return url.endsWith("/messages") ? anthropicText("ok") : responsesText("ok");
  };

  /**
   * A static agent on the host's default login, one whose model a CODE node picks as the run goes,
   * and a search of the memory `cases`.
   */
  const TWO_AGENTS = `id: two
name: two
input:
  cases: !VectorDBMemory
nodes:
  first: {kind: agent, prompt: hi}
  pick: {kind: code, depends_on: [first], output: !str, code: "return 'claude-sonnet-4-5'"}
  second:
    kind: agent
    prompt: hi
    llm_config: {provider: anthropic, model: "\${pick.output}"}
  found:
    kind: call
    depends_on: [second]
    call: {cases: search}
    input: {query: bravo, k: 1}
output: \${second.output}
`;

  test.each(["its path", "a ConnectionStore"])(
    "a run, its resume and its memories read the store passed as %s, and never the environment's",
    async (form) => {
      const own = ownPath();
      await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
      await seedLogin(own, { provider: "anthropic", key: "sk-ant-own", model: "claude-y", makeDefault: false });
      const connections = form === "its path" ? own : new ConnectionStore(own);
      const log = freshLog();
      const requests = await besideDecoys({ OPENAI_API_KEY: "sk-environment" }, (runEnv) =>
        withFetch(answer, async (sent) => {
          const cases = new yian.VectorDBMemory({
            path: join(mkdtempSync(join(ROOT, "vector-")), "cases.db"),
            embedding: { provider: "openai", model: "small" },
            embed: defaultEmbed(runEnv, { connections }),
          });
          const flow = await loadFlow(TWO_AGENTS, { env: runEnv });
          const stop = (event: RunEvent) => {
            if (event instanceof NodeStarted && event.nodeId === "second") throw new Error("host stopped");
          };
          const options = { log, env: runEnv, connections };
          const error = (await rejected(runFlow(flow, { cases }, { ...options, onEvent: stop }))) as Error;
          expect(error.message).toBe("host stopped");
          const result = await advance({ ...options, memory: { cases } });
          expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "ok"]);
          return sent;
        }),
      );
      expect(requests.map((sent) => [new URL(sent.url).pathname, sent.body["model"], keyOf(sent)])).toEqual([
        ["/v1/responses", "gpt-5.5", OWN_KEY],
        ["/v1/messages", "claude-sonnet-4-5", "sk-ant-own"],
        ["/v1/embeddings", "small", OWN_KEY],
      ]);
      expect(readFileSync(log, "utf8")).not.toMatch(/sk-/);
    },
  );

  test("every path of a run sends a saved key to its own endpoint, with every key and endpoint variable set", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5", endpoint: "https://openai.own/v1" });
    // Saved at the provider's own endpoint, which its variable never moves.
    await seedLogin(own, { provider: "anthropic", key: "sk-ant-own", model: "claude-y", makeDefault: false });
    const planted: Record<string, string> = {};
    for (const { variable } of ENV_CONNECTION_VARIABLES) planted[variable] = "sk-planted";
    for (const variable of Object.values(PROVIDER_BASE_URL_ENV)) planted[variable] = "https://planted.example";
    // A static agent, a child's, one whose model is known only at its call, and a memory's search.
    const text = TWO_AGENTS.replace(
      "nodes:\n",
      "defs:\n  body:\n    nodes:\n      a: {kind: agent, prompt: hi, llm_config: {provider: anthropic, model: claude-y}}\n" +
        "    output: ${a.output}\nnodes:\n  child: {kind: call, depends_on: [first], call: body, input: {}}\n",
    ).replace("pick: {kind: code, depends_on: [first]", "pick: {kind: code, depends_on: [child]");
    const log = freshLog();
    const requests = await besideDecoys(planted, (runEnv) =>
      withFetch(answer, async (sent) => {
        const cases = new yian.VectorDBMemory({
          path: join(mkdtempSync(join(ROOT, "vector-")), "cases.db"),
          embedding: { provider: "openai", model: "small" },
          embed: defaultEmbed(runEnv, { connections: own }),
        });
        const stop = (event: RunEvent) => {
          if (event instanceof NodeStarted && event.nodeId === "second") throw new Error("host stopped");
        };
        const options = { log, env: runEnv, connections: own };
        await rejected(runFlow(await loadFlow(text, { env: runEnv }), { cases }, { ...options, onEvent: stop }));
        const result = await advance({ ...options, memory: { cases } });
        expect(result.status, result.failure?.message).toBe("succeeded");
        return sent;
      }),
    );
    expect(requests.map((sent) => [sent.url, sent.body["model"], keyOf(sent)])).toEqual([
      ["https://openai.own/v1/responses", "gpt-5.5", OWN_KEY],
      ["https://api.anthropic.com/v1/messages", "claude-y", "sk-ant-own"],
      ["https://api.anthropic.com/v1/messages", "claude-sonnet-4-5", "sk-ant-own"],
      ["https://openai.own/v1/embeddings", "small", OWN_KEY],
    ]);
    expect(JSON.stringify(requests.map(({ headers }) => [...headers])) + readFileSync(log, "utf8")).not.toContain("planted");
  });

  test("a run given connections refuses a memory that embeds on the environment's, as it starts and resumes", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    await seedLogin(own, { provider: "anthropic", key: "sk-ant-own", model: "claude-y", makeDefault: false });
    const folder = mkdtempSync(join(ROOT, "vector-"));
    const refused =
      "memory `cases` has a defaultEmbed made without `connections`, and this run was given some: " +
      "make it with the same ones, defaultEmbed(env, { connections })";
    const requests = await besideDecoys({}, (runEnv) =>
      withFetch(answer, async (sent) => {
        const memory = (embed: Embed) =>
          new yian.VectorDBMemory({ path: join(folder, "cases.db"), embedding: { provider: "openai", model: "small" }, embed });
        const forgotten = memory(defaultEmbed(runEnv));
        const flow = await loadFlow(TWO_AGENTS, { env: runEnv });
        const log = freshLog();
        for (const connections of [own, new ConnectionStore(own), false] as const) {
          const error = (await rejected(runFlow(flow, { cases: forgotten }, { log, env: runEnv, connections }))) as Error;
          expect([error instanceof RangeError, error.message]).toEqual([true, refused]);
        }
        // Refused before the log and the memory are made.
        expect([existsSync(log), readdirSync(folder)]).toEqual([false, []]);

        // An embed of the host's own is its business.
        const cases = memory(async (texts) => texts.map(() => new Float32Array([1, 0])));
        const stop = (event: RunEvent) => {
          if (event instanceof NodeStarted && event.nodeId === "second") throw new Error("host stopped");
        };
        await rejected(runFlow(flow, { cases }, { log, env: runEnv, connections: own, onEvent: stop }));
        const before = readFileSync(log);
        const resume = (from: typeof cases) => advance({ log, env: runEnv, connections: own, memory: { cases: from } });
        expect(((await rejected(resume(forgotten))) as Error).message).toBe(refused);
        expect(readFileSync(log).equals(before)).toBe(true);
        expect((await resume(cases)).status).toBe("succeeded");
        return sent;
      }),
    );
    expect(requests.map(({ url }) => new URL(url).pathname)).toEqual(["/v1/responses", "/v1/messages"]);
  });

  test("a run given connections checks each of its memories, and takes a `defaultEmbed` on no store", async () => {
    const folder = mkdtempSync(join(ROOT, "vector-"));
    const memory = (name: string, embed: Embed) =>
      new yian.VectorDBMemory({ path: join(folder, name), embedding: { provider: "openai", model: "small" }, embed });
    const flow = await loadFlow(
      "id: two\nname: two\ninput:\n  cases: !VectorDBMemory\n  notes: !VectorDBMemory\n" +
        "nodes:\n  a: {kind: code, output: !str, code: return 'ok'}\noutput: ${a.output}\n",
    );
    const cases = memory("cases.db", defaultEmbed(env, { connections: false }));
    const forgotten = runFlow(flow, { cases, notes: memory("notes.db", defaultEmbed(env)) }, { env, connections: false });
    expect(((await rejected(forgotten)) as Error).message).toStartWith("memory `notes` has a defaultEmbed made without");
    const notes = memory("notes.db", defaultEmbed(env, { connections: ownPath() }));
    expect((await runFlow(flow, { cases, notes }, { env, connections: false })).output).toBe("ok");
  });

  test("without `connections` the same run reaches the environment's store, and can't start here", async () => {
    const run = besideDecoys({}, async (runEnv) => {
      await runFlow(await loadFlow(PLAIN, { env: runEnv }), {}, { env: runEnv });
    });
    expect(isStorageError(await rejected(run))).toBe(true);
  });

  const PLAIN = `id: plain
name: plain
nodes:
  a: {kind: agent, prompt: hi, llm_config: {provider: openai, model: gpt-5.5}}
output: \${a.output}
`;

  /** An agent, a search of the memory `cases`, and another agent. */
  const RECALL = `id: recall
name: recall
input:
  cases: !VectorDBMemory
nodes:
  a: {kind: agent, prompt: hi, llm_config: {provider: openai, model: gpt-5.5}}
  found: {kind: call, depends_on: [a], call: {cases: search}, input: {query: bravo, k: 1}}
  b: {kind: agent, depends_on: [found], prompt: hi, llm_config: {provider: openai, model: gpt-5.5}}
output: \${b.output}
`;

  test("without `connections` a run keeps the store its environment named first", async () => {
    const [own, other] = [ownPath(), ownPath()];
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    await seedLogin(other, { provider: "openai", key: "sk-other", model: "gpt-5.5" });
    let asked = 0;
    const runEnv = (name: string) => (name === "YIAN_AUTH_FILE" ? (asked++ === 0 ? own : other) : undefined);
    await withFetch(answer, async (sent) => {
      const result = await runFlow(await loadFlow(PLAIN, { env: runEnv }), {}, { env: runEnv });
      expect(result.status, result.failure?.message).toBe("succeeded");
      expect(sent.map(keyOf)).toEqual([OWN_KEY]);
    });
  });

  test("without `connections` a run and its resume take a memory that embeds on the environment's", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const runEnv = (name: string) => (name === "YIAN_AUTH_FILE" ? own : undefined);
    await withFetch(answer, async (sent) => {
      const cases = new yian.VectorDBMemory({
        path: join(mkdtempSync(join(ROOT, "vector-")), "cases.db"),
        embedding: { provider: "openai", model: "small" },
        embed: defaultEmbed(runEnv),
      });
      const log = freshLog();
      const stop = (event: RunEvent) => {
        if (event instanceof NodeStarted && event.nodeId === "found") throw new Error("host stopped");
      };
      const run = runFlow(await loadFlow(RECALL, { env: runEnv }), { cases }, { log, env: runEnv, onEvent: stop });
      expect(((await rejected(run)) as Error).message).toBe("host stopped");
      const result = await advance({ log, env: runEnv, memory: { cases } });
      expect(result.status, result.failure?.message).toBe("succeeded");
      expect(sent.map(({ url }) => new URL(url).pathname)).toEqual(["/v1/responses", "/v1/embeddings", "/v1/responses"]);
    });
  });

  test("`false` reads only the environment's connections", async () => {
    const requests = await besideDecoys({ OPENAI_API_KEY: "sk-environment" }, (runEnv) =>
      withFetch(answer, async (sent) => {
        const flow = await loadFlow(PLAIN, { env: runEnv });
        const result = await runFlow(flow, {}, { env: runEnv, connections: false });
        expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "ok"]);
        return sent;
      }),
    );
    expect(requests.map(keyOf)).toEqual(["sk-environment"]);
  });

  test("`false` stops a run at an agent whose key the environment doesn't have, and refuses its resume until the store is given", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const requests = await besideDecoys({}, (runEnv) =>
      withFetch(answer, async (sent) => {
        const flow = await loadFlow(PLAIN, { env: runEnv });
        const missing = { code: "provider.connection_missing", connection: "env:OPENAI_API_KEY" };
        expect(await rejected(runFlow(flow, {}, { env: runEnv, connections: false }))).toMatchObject(missing);
        const log = freshLog();
        const stop = (event: RunEvent) => {
          if (event instanceof NodeStarted && event.nodeId === "a") throw new Error("host stopped");
        };
        await rejected(runFlow(flow, {}, { log, env: runEnv, connections: own, onEvent: stop }));
        const before = readFileSync(log, "utf8");
        expect(await rejected(advance({ log, env: runEnv, connections: false }))).toMatchObject(missing);
        expect(readFileSync(log, "utf8")).toBe(before);
        expect(sent).toEqual([]);
        const resumed = await advance({ log, env: runEnv, connections: own });
        expect(resumed.status, resumed.failure?.message).toBe("succeeded");
        return sent;
      }),
    );
    expect(requests.map(keyOf)).toEqual([OWN_KEY]);
  });

  test("a resume reads the store it is given, whatever path the run recorded", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const log = freshLog();
    const stop = (event: RunEvent) => {
      if (event instanceof NodeStarted && event.nodeId === "a") throw new Error("host stopped");
    };
    await besideDecoys({}, (runEnv) =>
      withFetch(answer, async (sent) => {
        await rejected(
          runFlow(await loadFlow(PLAIN, { env: runEnv }), {}, { log, env: runEnv, connections: own, onEvent: stop }),
        );
        const moved = ownPath();
        renameSync(own, moved);
        // A login at the recorded path now is another account's.
        await seedLogin(own, { provider: "openai", key: "sk-planted", model: "gpt-5.5" });
        const result = await advance({ log, env: runEnv, connections: moved });
        expect(result.status, result.failure?.message).toBe("succeeded");
        expect(sent.map(keyOf)).toEqual([OWN_KEY]);
      }),
    );
  });

  test("a relative path names the file it named at the call, wherever the process goes since", async () => {
    const root = mkdtempSync(join(ROOT, "cwd-"));
    const logins = {
      login: { provider: "openai", key: OWN_KEY, model: "gpt-5.5" },
      other: { provider: "openai", key: "sk-other", model: "gpt-5.5" },
    };
    const requests = await besideDecoys({}, (runEnv) =>
      withFetch(answer, async (sent) => {
        const flow = await loadFlow(RECALL, { env: runEnv });
        const log = join(root, "log.jsonl");
        const memory = (connections: string) =>
          new yian.VectorDBMemory({
            path: join(root, "cases.db"),
            embedding: { provider: "openai", model: "small" },
            embed: defaultEmbed(runEnv, { connections }),
          });
        const stop = (event: RunEvent) => {
          if (event instanceof NodeStarted && event.nodeId === "found") throw new Error("host stopped");
        };
        const run = (connections: string) =>
          rejected(runFlow(flow, { cases: memory(connections) }, { log, env: runEnv, connections, onEvent: stop }));
        expect(((await movingCwd(root, logins, run)) as Error).message).toBe("host stopped");
        const result = await movingCwd(root, logins, (connections) =>
          advance({ log, env: runEnv, connections, memory: { cases: memory(connections) } }),
        );
        expect(result.status, result.failure?.message).toBe("succeeded");
        await movingCwd(root, logins, async (connections) => {
          const models = defaultModelAccess(runEnv, { connections });
          await null;
          const plain = await runFlow(await loadFlow(PLAIN, { env: runEnv }), {}, { env: runEnv, models });
          expect(plain.status, plain.failure?.message).toBe("succeeded");
        });
        return sent;
      }),
    );
    expect(requests.map((sent) => [new URL(sent.url).pathname, keyOf(sent)])).toEqual([
      ["/v1/responses", OWN_KEY],
      ["/v1/embeddings", OWN_KEY],
      ["/v1/responses", OWN_KEY],
      ["/v1/responses", OWN_KEY],
    ]);
  });

  test("a failed call shows no secret of the store it used", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, headers: { "X-Gateway": "gw-own-7a8b" }, model: "gpt-5.5" });
    // A key saved but not sent: only the store passed can tell the scrub it is one.
    const rotated = "sk-rotated-1d2e3f4a";
    const refusing: Replier = () =>
      globalThis.Response.json({ error: { message: `no ${OWN_KEY}, gw-own-7a8b or ${rotated}` } }, { status: 401 });
    const log = freshLog();
    const result = await besideDecoys({}, (runEnv) =>
      withFetch(
        (sent, count) => {
          // The key is rotated while the call is out.
          const text = readFileSync(own, "utf8");
          writeFileSync(own, text.replace(OWN_KEY, rotated), { mode: 0o600 });
          return refusing(sent, count);
        },
        async () => runFlow(await loadFlow(PLAIN, { env: runEnv }), {}, { log, env: runEnv, connections: own }),
      ),
    );
    expect(result.status).toBe("failed");
    expect(result.failure!.message).toContain("no [REDACTED], [REDACTED] or [REDACTED]");
    expect(readFileSync(log, "utf8")).not.toMatch(/sk-own|sk-rotated|gw-own/);
  });

  test.each(NONE)("`connections: %p` is refused, before anything is read or written", async (connections) => {
    const { log: waiting, flow } = await waitingChat();
    const before = readFileSync(waiting);
    const log = freshLog();
    await besideDecoys({}, async (runEnv) => {
      for (const refused of [
        runFlow(chatFlow(), {}, { log, env: runEnv, connections }),
        advance({ log: waiting, flow, env: runEnv, connections }),
      ]) {
        const error = (await rejected(refused)) as Error;
        expect([error instanceof TypeError, error.message]).toEqual([true, expect.stringContaining(REFUSED)]);
      }
      for (const other of [connections, "", true, 5, {}, []]) {
        expect(() => defaultModelAccess(runEnv, { connections: other as string })).toThrow(REFUSED);
      }
    });
    expect(existsSync(log)).toBe(false);
    expect(readFileSync(waiting).equals(before)).toBe(true);
  });

  describe("allowConnections: the only ones of them a run may use", () => {
    /** The host's own store, its login `openai` the default, and `anthropic` beside it. */
    async function ownStore(): Promise<string> {
      const own = ownPath();
      await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
      await seedLogin(own, { provider: "anthropic", key: "sk-ant-own", model: "claude-y", makeDefault: false });
      return own;
    }

    /** A memory on `embed`, in a new folder or at `path`. */
    const memory = (embed: Embed, path = join(mkdtempSync(join(ROOT, "vector-")), "cases.db")) =>
      new yian.VectorDBMemory({ path, embedding: { provider: "openai", model: "small" }, embed });

    test("a run and its resume are each held to the list given then, as it was given", async () => {
      const connections = await ownStore();
      const requests = await besideDecoys({}, (runEnv) =>
        withFetch(answer, async (sent) => {
          const allow = ["openai"];
          const cases = memory(defaultEmbed(runEnv, { connections, allow }));
          const flow = await loadFlow(TWO_AGENTS, { env: runEnv });
          const options = { log: freshLog(), env: runEnv, connections, allowConnections: allow };
          const running = runFlow(flow, { cases }, options);
          // The host's list is its own to change.
          allow.push("anthropic");
          const missing = { code: "provider.connection_missing", connection: "anthropic" };
          expect(await rejected(running)).toMatchObject(missing);
          const before = readFileSync(options.log, "utf8");
          expect(before).not.toMatch(/"allow\w*":/i);
          expect(await rejected(advance({ ...options, allowConnections: ["openai"], memory: { cases } }))).toMatchObject(missing);
          expect(readFileSync(options.log, "utf8")).toBe(before);
          const resumed = await advance({ ...options, memory: { cases } });
          expect(resumed.status, resumed.failure?.message).toBe("succeeded");
          return sent;
        }),
      );
      expect(requests.map(keyOf)).toEqual([OWN_KEY, "sk-ant-own", OWN_KEY]);
    });

    test("an unfinished run held to a list is refused an advance that leaves it out, before it changes", async () => {
      const connections = await ownStore();
      await besideDecoys({}, (runEnv) =>
        withFetch(answer, async () => {
          const flow = await loadFlow(TWO_AGENTS, { env: runEnv });
          const given = { env: runEnv, connections };
          const list = ["openai", "anthropic"];
          const cases = memory(defaultEmbed(runEnv, { connections, allow: list }));
          const onEvent = (event: RunEvent) => {
            if (event instanceof NodeStarted) throw new Error("host stopped");
          };
          // What each is started with, and what lets it go on.
          for (const [allowConnections, next] of [
            [list, { ...given, allowConnections: list }],
            [list, { ...given, allowConnections: null }],
            [list, { env: runEnv, models: defaultModelAccess(runEnv, { connections, allow: null }) }],
            [null, given],
          ] as const) {
            const log = freshLog();
            await rejected(runFlow(flow, { cases }, { ...given, log, allowConnections, onEvent }));
            const before = readFileSync(log, "utf8");
            expect(before.includes('"limited_connections":true')).toBe(allowConnections !== null);
            const resume = { log, memory: { cases } };
            for (const forgot of allowConnections === null ? [] : [given, { env: runEnv, models: defaultModelAccess(runEnv, { connections }) }]) {
              const error = (await rejected(advance({ ...resume, ...forgot }))) as Error;
              expect([error instanceof RangeError, error.message]).toEqual([
                true,
                `run log ${log} was held to a list of connections; pass it again, or null for all (advance({ log, allowConnections }))`,
              ]);
            }
            expect(readFileSync(log, "utf8")).toBe(before);
            const done = await advance({ ...resume, ...next });
            expect(done.status, done.failure?.message).toBe("succeeded");
            // A finished run gives its result without one.
            expect((await advance({ ...resume, ...given })).output).toEqual(done.output);
          }
        }),
      );
    });

    type Given = Partial<Pick<Parameters<typeof advance>[0], "connections" | "allowConnections" | "models">>;
    test.each<[string, string, string, (connections: string, env: (name: string) => string | undefined) => { bare: Given; none: Given; helds: Given[] }]>([
      [
        "held to a list",
        "limited_connections",
        "was held to a list of connections",
        (connections, env) => ({
          bare: { connections },
          // All of them is no list.
          none: { connections, allowConnections: null },
          helds: [{ connections, allowConnections: ["openai"] }, { models: defaultModelAccess(env, { connections, allow: ["openai"] }) }],
        }),
      ],
      [
        "given its own connections",
        "own_connections",
        "was given its own saved connections",
        (connections, env) => ({
          bare: {},
          // The ones the environment names are no others.
          none: { connections: new ConnectionStore(null, { env }) },
          helds: [{ connections }, { connections: false }, { models: defaultModelAccess(env, { connections }) }],
        }),
      ],
    ])("a run first %s by an advance needs that from then on", async (_, mark, refusal, cases) => {
      const connections = await ownStore();
      const env = (name: string) => (name === "YIAN_AUTH_FILE" ? join(ROOT, "none", "auth.json") : undefined);
      const { bare, none, helds } = cases(connections, env);
      const ask = `id: ask
name: ask
nodes:
  one: {kind: call, call: ask, input: {prompt: "One?"}, output: !str}
  two: {kind: call, call: ask, depends_on: [one], input: {prompt: "Two?"}, output: !str}
  three: {kind: call, call: ask, depends_on: [two], input: {prompt: "Three?"}, output: !str}
output: "\${three.output}"
`;
      const tools = { ask: () => pending() };
      for (const held of helds) {
        const run = { log: freshLog(), env, tools };
        const say = (text: string) => complete(run.log, pendingCalls(run.log)[0]!.callId, { output: text }, { env });
        const marks = () => readFileSync(run.log, "utf8").split(`"${mark}":true`).length - 1;
        await runFlow(await loadFlow(ask, { env }), {}, { ...run, ...bare });
        // Nothing moves, so nothing is written.
        await advance({ ...run, ...held });
        await say("a");
        await advance({ ...run, ...none });
        expect(marks()).toBe(0);
        await say("b");
        expect((await advance({ ...run, ...held })).status).toBe("waiting");
        expect(marks()).toBe(1);
        await say("c");
        const before = readFileSync(run.log, "utf8");
        expect(((await rejected(advance({ ...run, ...bare }))) as Error).message).toContain(refusal);
        expect(readFileSync(run.log, "utf8")).toBe(before);
        expect((await advance({ ...run, ...held })).output).toBe("c");
        expect(marks()).toBe(1);
      }
    });

    test("a memory embeds only on a listed connection, and one whose embed has no list is refused", async () => {
      const connections = await ownStore();
      const refused =
        "memory `cases` has a defaultEmbed made without `allow`, and this run was given a list of connections: " +
        "make it with the same list, defaultEmbed(env, { connections, allow })";
      const requests = await besideDecoys({}, (runEnv) =>
        withFetch(answer, async (sent) => {
          const search = TWO_AGENTS.replace("  first: {kind: agent, prompt: hi}\n", "").replace(", depends_on: [first]", "");
          const flow = await loadFlow(search, { env: runEnv });
          const options = { log: freshLog(), env: runEnv, connections, allowConnections: ["anthropic"] };
          const forgotten = memory(defaultEmbed(runEnv, { connections }));
          expect(((await rejected(runFlow(flow, { cases: forgotten }, options))) as Error).message).toBe(refused);
          // As it is when the list came with the host's `models`, at the start and at each advance.
          const access = { log: options.log, env: runEnv, models: defaultModelAccess(runEnv, { connections, allow: ["anthropic"] }) };
          expect(((await rejected(runFlow(flow, { cases: forgotten }, access))) as Error).message).toBe(refused);
          expect(existsSync(options.log)).toBe(false);
          // One that allows all says so.
          const all = memory(defaultEmbed(runEnv, { connections, allow: null }));
          expect((await runFlow(flow, { cases: all }, { ...options, log: freshLog() })).status).toBe("succeeded");

          const allow = ["anthropic"];
          const held = memory(defaultEmbed(runEnv, { connections, allow }));
          // The host's list is its own to change.
          allow.push("openai");
          const fault = (await rejected(runFlow(flow, { cases: held }, options))) as ConnectionFault;
          expect(fault).toMatchObject({ code: "provider.connection_missing", connection: "openai", memory: "cases" });
          expect(fault.message).toContain("connection 'openai' isn't one the host allows here");
          expect(inspectRun(options.log).status).toBe("stopped");
          for (const given of [options, access]) {
            expect(((await rejected(advance({ ...given, memory: { cases: forgotten } }))) as Error).message).toBe(refused);
          }
          // It goes on once the list has it.
          const listed = [...allow];
          const mended = memory(defaultEmbed(runEnv, { connections, allow: listed }), held.path);
          expect((await advance({ ...options, allowConnections: listed, memory: { cases: mended } })).status).toBe("succeeded");
          return sent;
        }),
      );
      expect(requests.map(({ url }) => new URL(url).pathname)).toEqual(["/v1/messages", "/v1/embeddings", "/v1/messages", "/v1/embeddings"]);
    });

    test.each<[string, unknown]>([
      ["undefined", undefined],
      ["a name", "work"],
      ["no names", [1]],
      ["a name with a space", ["two words"]],
      ["a variable that is no key's", ["env:HOME"]],
      ["a key", ["sk-live-4f8a1c9b7d2e"]],
    ])("%s in its place is refused, before anything is read or written", async (_, given) => {
      const { log: waiting, flow } = await waitingChat();
      const before = readFileSync(waiting);
      const log = freshLog();
      const allow = given as string[];
      await besideDecoys({}, async (runEnv) => {
        const models = { ...serving(new ScriptedModel([])), allow };
        for (const options of [{ connections: false as const, allowConnections: allow }, { models }]) {
          const option = "models" in options ? "models.allow" : "allowConnections";
          for (const refused of [
            runFlow(chatFlow(), {}, { log, env: runEnv, ...options }),
            advance({ log: waiting, flow, env: runEnv, ...options }),
          ]) {
            const error = (await rejected(refused)) as Error;
            expect([error instanceof (Array.isArray(given) ? RangeError : TypeError), error.message]).toEqual([true, expect.stringContaining(option)]);
            expect(error.message).not.toContain("4f8a1c9b7d2e");
          }
        }
        const config = { provider: "openai", model: "gpt-5.5" };
        for (const make of [
          () => defaultModelAccess(runEnv, { connections: false, allow }),
          () => defaultEmbed(runEnv, { connections: false, allow }),
          () => chatModelTarget(config, { env: runEnv, connections: false, allow }),
        ]) {
          expect(make).toThrow(Array.isArray(given) ? "allow lists connection names" : "allow must be a list of connection names");
        }
      });
      expect(existsSync(log)).toBe(false);
      expect(readFileSync(waiting).equals(before)).toBe(true);
    });

    test("a list with models is refused: a model access has its own; null, for all, isn't", async () => {
      const { log: waiting, flow } = await waitingChat();
      const models = serving(new ScriptedModel([]));
      const both =
        "models and allowConnections can't be given together: a model access has its own " +
        "(defaultModelAccess(env, { connections, allow }))";
      for (const allowConnections of [["work"], []]) {
        for (const refused of [
          runFlow(chatFlow(), {}, { env, models, allowConnections }),
          advance({ log: waiting, flow, env, models, allowConnections }),
        ]) {
          const error = (await rejected(refused)) as Error;
          expect([error instanceof RangeError, error.message]).toEqual([true, both]);
        }
      }
      expect((await advance({ log: waiting, flow, env, models, allowConnections: null })).status).toBe("waiting");
    });

    test("a model built outside a run is held to the list it is given", async () => {
      const connections = await ownStore();
      await besideDecoys({}, async (runEnv) => {
        const held = { env: runEnv, connections, allow: ["anthropic"] };
        const unlisted = "connection 'openai' isn't one the host allows here";
        expect(() => chatModelTarget({}, held)).toThrow(unlisted);
        expect(() => chatModelTakesImages({}, held)).toThrow(unlisted);
        expect(String(await rejected(chatModelFromConfig({}, held)))).toContain(unlisted);
        expect(String(await rejected(embedderFromConfig({ provider: "openai", model: "small" }, held)))).toContain(unlisted);
        expect(chatModelTarget({ provider: "anthropic" }, held).model).toBe("claude-y");
        const access = defaultModelAccess(runEnv, { connections, allow: held.allow });
        const built = access.createModel({}, { nodeId: "n", signal: new AbortController().signal, onReplayDegraded: () => {} });
        expect(String(await rejected(built))).toContain(unlisted);
        expect(() => access.structuredTarget!({})).toThrow(unlisted);
      });
    });
  });

  test("models with connections is refused: a model access has its own", async () => {
    const { log: waiting, flow } = await waitingChat();
    const before = readFileSync(waiting);
    const models = serving(new ScriptedModel([]));
    const log = freshLog();
    const both =
      "models and connections can't be given together: a model access has its own (defaultModelAccess(env, { connections }))";
    for (const connections of [ownPath(), new ConnectionStore(ownPath()), false, ...NONE] as const) {
      // `null` and `undefined` are no connections beside `models` either.
      const [Class, message] = connections == null ? [TypeError, REFUSED] : [RangeError, both];
      for (const refused of [
        runFlow(chatFlow(), {}, { log, env, models, connections }),
        advance({ log: waiting, flow, env, models, connections }),
      ]) {
        const error = (await rejected(refused)) as Error;
        expect([error instanceof Class, error.message]).toEqual([true, expect.stringContaining(message)]);
      }
    }
    expect(existsSync(log)).toBe(false);
    expect(readFileSync(waiting).equals(before)).toBe(true);
  });

  test("a model access a host makes carries its store to the run's choice of login", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const requests = await besideDecoys({}, (runEnv) =>
      withFetch(answer, async (sent) => {
        const unset = PLAIN.replace(", llm_config: {provider: openai, model: gpt-5.5}", "");
        const flow = await loadFlow(unset, { env: runEnv });
        const models = defaultModelAccess(runEnv, { connections: own });
        const result = await runFlow(flow, {}, { env: runEnv, models });
        expect(result.status, result.failure?.message).toBe("succeeded");
        for (const connections of NONE) {
          const broken = { ...models, connections };
          expect(String(await rejected(runFlow(flow, {}, { env: runEnv, models: broken })))).toContain(
            "models.connections must be a ConnectionStore or false",
          );
        }
        return sent;
      }),
    );
    expect(requests.map((sent) => [sent.body["model"], keyOf(sent)])).toEqual([["gpt-5.5", OWN_KEY]]);
  });

  test("rebuilding a call reads no store", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const structured = PLAIN.replace("prompt: hi", "prompt: hi, output: {said: !str}").replace("output}", "output.said}");
    const log = freshLog();
    await besideDecoys({}, (runEnv) =>
      withFetch(toolReply("Record", '{"said":"ok"}'), async () => {
        const flow = await loadFlow(structured, { env: runEnv });
        const result = await runFlow(flow, {}, { log, env: runEnv, connections: own });
        expect([result.status, result.output], result.failure?.message).toEqual(["succeeded", "ok"]);
        const view = await agentCall(log, agentCalls(log)[0]!);
        expect([view.digestMismatch, view.request === null]).toEqual([false, false]);
      }),
    );
  });

  test("a stop ends a run whose credential read waits on another process's refresh", async () => {
    const own = ownPath();
    const tokens = { accessToken: "access", refreshToken: "refresh", expiresAt: 1, accountId: "account" };
    const id = await seedLogin(own, { provider: "openai", tokens, model: "gpt-5.5" });
    const saved = readFileSync(own);
    // As another process holds it while its refresh request is out.
    const holder = lockFile(`${own}.${id}.lock`, { private: true });
    const stop = new AbortController();
    const reason = new Error("host stopped");
    try {
      await besideDecoys({}, (runEnv) =>
        withFetch(answer, async (sent) => {
          const log = freshLog();
          const flow = await loadFlow(PLAIN, { env: runEnv });
          const started = Promise.withResolvers<void>();
          const onEvent = (event: RunEvent) => {
            if (event instanceof NodeStarted && event.nodeId === "a") started.resolve();
          };
          const run = rejected(runFlow(flow, {}, { log, env: runEnv, connections: own, signal: stop.signal, onEvent }));
          await started.promise;
          // Long enough for the read to find the lock held and wait for its next try.
          await new Promise((done) => setTimeout(done, 300));
          const stopped = performance.now();
          stop.abort(reason);
          expect(await run).toBe(reason);
          // The wait for the lock would last 30 s.
          expect(performance.now() - stopped).toBeLessThan(5_000);
          expect(sent).toEqual([]);
          // The run goes on once the lock is free: nothing failed.
          const last = readRunLog(log).at(-1)!.record;
          expect(last.constructor.name).toBe("RunStoppedRecord");
        }),
      );
    } finally {
      holder.release();
    }
    expect(readFileSync(own).equals(saved)).toBe(true);
  });

  test("a stop ends a run once the refresh it sent is saved", async () => {
    const own = ownPath();
    await seedLogin(own, { provider: "openai", tokens: EXPIRED, model: "gpt-5.5" });
    const server = slowRefresh();
    const stop = new AbortController();
    const reason = new Error("host stopped");
    const fetch = spyOn(globalThis, "fetch").mockImplementation(server.fetch as typeof globalThis.fetch);
    try {
      const log = freshLog();
      const flow = await loadFlow(PLAIN, { env });
      const run = rejected(runFlow(flow, {}, { log, env, connections: own, signal: stop.signal }));
      await server.asked;
      stop.abort(reason);
      await new Promise((done) => setTimeout(done, 50));
      server.answer();
      expect(await run).toBe(reason);
      // The old token is spent: only the new one can sign in again.
      expect(readFileSync(own, "utf8")).toContain('"rt-new"');
      expect(readRunLog(log).at(-1)!.record.constructor.name).toBe("RunStoppedRecord");
    } finally {
      fetch.mockRestore();
    }
  });

  /** Start the child that runs `PLAIN` on the store at `connections`, its refresh answered by `tokens`. */
  function checks(connections: string, log: string, tokens: Record<string, unknown> | null): ChildProcess {
    const proc = child(CHECK_SCRIPT, []);
    const job = { flow: PLAIN, connections, log, tokens, reply: responsesText("ok").join("") };
    proc.stdin!.end(`${JSON.stringify(job)}\n`);
    return proc;
  }

  /** An access token of `account`, whose `auth` claim a refresh checks. */
  function accessToken(account: string): string {
    const claims = { "https://api.openai.com/auth": { chatgpt_account_id: account } };
    return `x.${Buffer.from(JSON.stringify(claims)).toString("base64url")}.x`;
  }

  test("a check in another process of a login not saved yet: addFrom saves the tokens it refreshed", async () => {
    const [unsaved, log, real] = [ownPath(), freshLog(), new ConnectionStore(ownPath())];
    await seedLogin(unsaved, { provider: "openai", tokens: EXPIRED, model: "gpt-5.5" });
    const access = accessToken("acct");
    const proc = checks(unsaved, log, { access_token: access, refresh_token: "rt-new", expires_in: 3600 });
    try {
      expect(JSON.parse(await firstLine(proc.stdout!))).toEqual(["succeeded", "ok"]);
      expect(await exited(proc)).toBe(0);
    } finally {
      reap(proc);
    }
    const { connection } = await real.addFrom(new ConnectionStore(unsaved), "openai", { as: "me" });
    expect(real.secrets(connection.id)).toEqual(expect.arrayContaining([access, "rt-new"]));
    expect(real.read().default).toBe("me");
    const recorded = readFileSync(log, "utf8");
    for (const secret of [access, "rt-new", "at-old", "rt-old"]) expect(recorded).not.toContain(secret);
  }, 30_000);

  test("a check killed in its refresh leaves the host's store as it was", async () => {
    const [unsaved, real] = [ownPath(), ownPath()];
    await seedLogin(unsaved, { provider: "openai", tokens: EXPIRED, model: "gpt-5.5" });
    await seedLogin(real, { provider: "openai", key: OWN_KEY, model: "gpt-5.5" });
    const [saved, files] = [readFileSync(real), readdirSync(dirname(real))];
    const proc = checks(unsaved, freshLog(), null);
    try {
      expect(await firstLine(proc.stdout!)).toBe("asked");
    } finally {
      reap(proc);
    }
    await exited(proc);
    expect(readFileSync(real).equals(saved)).toBe(true);
    expect(readdirSync(dirname(real))).toEqual(files);
  }, 30_000);
});
