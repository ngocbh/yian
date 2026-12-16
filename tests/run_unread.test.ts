/**
 * TS-only: `RunResult.unread`, the messages an ended run leaves for a host that replaces it: those
 * still queued, and those given to a take whose node the run never saw succeed.
 */
import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { loadFlow } from "../src/compose/loader.ts";
import { ScriptedModel } from "../src/llm/testing.ts";
import { advance, cancel, runFlow, type RunFlowOptions, send, withdraw } from "../src/run.ts";
import { readRunLog } from "../src/runtime/log.ts";
import { FunctionTool } from "../src/tools/index.ts";
import { hostEnv } from "./helpers/mcp_helpers.ts";
import { callReply, crashAfter, PLAIN_CONFIG, sentTexts, serving } from "./helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-run-unread-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

let logs = 0;
const env = hostEnv(dir);

/** Run `text` to its first wait; return its log and the options `advance` takes. */
async function waiting(text: string, extra: Omit<RunFlowOptions, "log" | "runId" | "env"> = {}) {
  const log = join(dir, `run-${++logs}.jsonl`);
  const options = { env, log, runId: "r", ...extra };
  const result = await runFlow(await loadFlow(text), {}, options);
  expect(result.status, result.failure?.message).toBe("waiting");
  return { log, options };
}

/** Cancel the run `options` advance, and return its result's `unread`. */
async function unreadOnceCancelled(options: { log: string; env: typeof env }) {
  await cancel(options.log, { env });
  const ended = await advance(options);
  expect(ended.status).toBe("cancelled");
  return ended.unread;
}

/** One take of inboxes `m` and `later`, as `take` says. */
const takeOf = (take: "one" | "all", event = "str") => `
id: taken
name: taken
input:
  m: !Inbox(${event})
  later: !Inbox(${event})
nodes:
  heard:
    kind: call
    call: take
    input:
      from:
        - \${input.m}
        - \${input.later}
      take: ${take}
output: \${heard.output.events}
`;

test("a message given to a waiting take is unread once the run is cancelled, however often the log is replayed", async () => {
  const { log, options } = await waiting(takeOf("one"));
  const seq = await send(log, "m", "hi", { env });
  expect(await unreadOnceCancelled(options)).toEqual(new Map([["m", [seq]]]));
  const ended = readFileSync(log, "utf8");
  expect((await advance(options)).unread).toEqual(new Map([["m", [seq]]]));
  expect(readFileSync(log, "utf8")).toBe(ended);
});

test("a take of several inboxes gives back each one's messages, in send order with those still queued", async () => {
  const all = await waiting(takeOf("all"));
  const [m1, l1, m2] = [await send(all.log, "m", "m1", { env }), await send(all.log, "later", "l1", { env }), await send(all.log, "m", "m2", { env })];
  expect(await unreadOnceCancelled(all.options)).toEqual(new Map([["m", [m1, m2]], ["later", [l1]]]));

  // `take: one` was given the first message; the others are queued behind it.
  const one = await waiting(takeOf("one"));
  const [first, other, second] = [await send(one.log, "later", "l1", { env }), await send(one.log, "m", "m1", { env }), await send(one.log, "later", "l2", { env })];
  expect(await unreadOnceCancelled(one.options)).toEqual(new Map([["m", [other]], ["later", [first, second]]]));
});

test("a take given only an action leaves it unread, and a message taken back is gone", async () => {
  const action = { role: "user", author: "Ada", parts: [{ type: "action", tool: "wait", summary: "Ada typed into the job" }] };
  const { log, options } = await waiting(takeOf("all", "Message"));
  const back = await send(log, "later", { role: "user", parts: [{ type: "text", text: "never mind" }] }, { env });
  const seq = await send(log, "m", action, { env });
  expect((await withdraw(log, "later", { env })).map((sent) => sent.seq)).toEqual([back]);
  expect(await unreadOnceCancelled(options)).toEqual(new Map([["m", [seq]]]));
});

test("a message is unread until the success of the node that took it is recorded, and is read after", async () => {
  // Every point the process can die at, from the wake of the take to the run's end.
  const whole = await waiting(takeOf("one"));
  await send(whole.log, "m", "hi", { env });
  expect((await advance(whole.options)).status).toBe("succeeded");
  const kinds = readRunLog(whole.log).map(({ kind }) => kind);
  const [woken, end] = [kinds.indexOf("node_woken"), kinds.length];
  expect(kinds.slice(woken, woken + 3)).toEqual(["node_woken", "pool_commit", "node_succeeded"]);
  for (let kept = woken + 1; kept < end; kept++) {
    const { log, options } = await waiting(takeOf("one"));
    const seq = await send(log, "m", "hi", { env });
    await crashAfter(kept, () => advance(options));
    const succeeded = kept > woken + 2;
    expect([kept, await unreadOnceCancelled(options)]).toEqual([kept, succeeded ? new Map() : new Map([["m", [seq]]])]);
  }
});

/** `heard` waits on `m` beside a branch that takes `go`, then calls the tool `work`; END needs both. */
const BRANCHES = `
id: branches
name: branches
input:
  m: !Inbox(str)
  go: !Inbox(str)
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.m}"}}
  other: {kind: call, call: take, input: {from: "\${input.go}"}}
  work: {kind: call, call: work, runs_after: [other]}
output: \${heard.output.events}
`;

/** A `work` tool that runs `body`. */
const workTool = (body: () => Promise<string>) => ({
  work: new FunctionTool({ name: "work", description: "Work.", parametersJsonSchema: { type: "object", properties: {} }, execute: body }),
});

test("a message given to a waiting take as another branch fails the run is unread; the one that branch's take read isn't", async () => {
  let log = "";
  let seq = -1;
  const tools = workTool(async () => {
    seq = await send(log, "m", "hi", { env });
    throw new Error("no work");
  });
  // One node at a time, so `heard` isn't woken before `work` fails.
  const run = await waiting(BRANCHES, { tools, numWorkers: 0 });
  log = run.log;
  await send(log, "go", "now", { env });
  const failed = await advance(run.options);
  expect([failed.status, failed.failure?.nodeId, failed.unread]).toEqual(["failed", "work", new Map([["m", [seq]]])]);
  const again = await advance(run.options);
  expect([again.status, again.unread]).toEqual(["failed", failed.unread]);
});

test("a run that succeeds leaves only what no take was given; one that waits lists nothing yet", async () => {
  const { log, options } = await waiting(BRANCHES, { tools: workTool(async () => "done") });
  await send(log, "m", "read", { env });
  const queued = await send(log, "m", "left", { env });
  const still = await advance(options);
  expect([still.status, still.unread]).toEqual(["waiting", new Map()]);
  await send(log, "go", "now", { env });
  const done = await advance(options);
  expect([done.status, done.output, done.unread]).toEqual(["succeeded", ["read"], new Map([["m", [queued]]])]);
});

/** An agent that reads `notes` as steers beside `heard`, a take of `m`. */
const STEERED = `
id: steered
name: steered
llm_config: {provider: openai, model: test-model}
input:
  m: !Inbox(str)
  notes: !Inbox(str)
nodes:
  first: {kind: call, call: take, input: {from: "\${input.notes}"}}
  heard: {kind: call, call: take, input: {from: "\${input.m}"}}
  chat:
    kind: agent
    runs_after: [first]
    steer_inbox: \${input.notes}
    tools: [work]
    prompt: Help the user.
    output: !str
output: \${chat.output}
`;

test("a steer an agent read before the run failed stays out; the message a take still waits with is in", async () => {
  const model = new ScriptedModel([callReply(["work", {}, "c1"]), new Error("no answer")], PLAIN_CONFIG);
  let log = "";
  let seq = -1;
  const tools = workTool(async () => {
    seq = await send(log, "m", "hi", { env });
    await send(log, "notes", "and cite", { env });
    return "done";
  });
  // One node at a time, so `heard` isn't woken before `chat` fails.
  const run = await waiting(STEERED, { models: serving(model), tools, numWorkers: 0 });
  log = run.log;
  await send(log, "notes", "start", { env });
  const failed = await advance(run.options);
  expect([failed.status, failed.failure?.nodeId, sentTexts(model).includes("and cite")]).toEqual(["failed", "chat", true]);
  expect(failed.unread).toEqual(new Map([["m", [seq]]]));
});
