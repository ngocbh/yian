/**
 * The run reducer's rules for an AGENT's `calls_started` steps: what one may name, and what the records
 * after it may say of a call that one names, or that none does.
 */

import { describe, expect, test } from "bun:test";

import { AgentNode, STEER_INBOX_KEY } from "../../src/nodes/agent/node.ts";
import { Binding } from "../../src/nodes/contracts.ts";
import type { RunLog } from "../../src/runtime/log.ts";
import {
  commitPrepared,
  prepareInterrupt,
  prepareNodeStarted,
  prepareNodeStep,
  prepareNodeWaiting,
  prepareNodeWoken,
  prepareRelease,
  type RunState,
} from "../../src/runtime/state.ts";
import { RUN_ID } from "../helpers/run_state_fixtures.ts";
import { MSGS, paramFlow, started, tool } from "../helpers/waits_fixtures.ts";

const AT = "2026-10-20T14:02:11.123Z";
const ID = (n: number, index: number) => `${RUN_ID}/a/${n}/${index}`;

/** A recorded chat reply calling `lookup` once per id of `ids`. */
const reply = (...ids: string[]) => ({
  kind: "model_call", purpose: "chat", model: "m", request_sha256: "0".repeat(64), started_at: AT, first_token_at: null,
  output: { format: "yian.message.v1", role: "assistant", parts: ids.map((id) => ({ type: "tool_call", id, name: "lookup", arguments: {} })) },
  response_id: null, finish: "tool_calls", usage: null,
});
const calls = (n: number, ...indexes: number[]) => ({ kind: "calls_started", reply: BigInt(n), calls: indexes.map(BigInt) });
const pends = (n: number, index: number, id: string) => ({ kind: "pending", call_id: ID(n, index), tool: "lookup", tool_call_id: id, reply: BigInt(n), index: BigInt(index) });
const holds = (n: number, index: number, id: string, end = index) => ({
  ...pends(n, index, id), held: true, source: { kind: "host", group: null, tool: "lookup" }, group_end: BigInt(end),
});
const result = (id: string, extra: Record<string, unknown> = {}) => ({ kind: "tool_result", call_id: id, started_at: null, output: "x", is_error: false, ...extra });
const closes = (id: string, closed: string) => result(id, { is_error: true, closed });

/** A gated run whose agent `a`, which reads the inbox `msgs`, has started and recorded `steps`. */
function run(...steps: Record<string, unknown>[]): { log: RunLog; state: RunState; step: (body: Record<string, unknown>) => void; refused: (body: Record<string, unknown>) => string } {
  const agent = new AgentNode("a", { prompt: "go", tools: ["lookup"], steerInbox: true });
  const wiring = new Map([["a", new Map([[STEER_INBOX_KEY, new Binding("${input.msgs}")]])]]);
  const { log, state } = started(paramFlow([MSGS], { wiring }, agent, tool("t", "ask")), { gated: true });
  commitPrepared(log, state, prepareNodeStarted(state, "a"));
  const step = (body: Record<string, unknown>) => commitPrepared(log, state, prepareNodeStep(state, "a", body));
  for (const body of steps) step(body);
  const refused = (body: Record<string, unknown>): string => {
    try {
      prepareNodeStep(state, "a", body);
    } catch (error) {
      expect(error).toBeInstanceOf(RangeError);
      return (error as Error).message;
    }
    return "taken";
  };
  return { log, state, step, refused };
}

/** Wait on calls `callIds` of `a`, and wake it once each is settled or released. */
function waits({ log, state }: ReturnType<typeof run>, ...callIds: string[]): { wake: () => void } {
  commitPrepared(log, state, prepareNodeWaiting(state, "a", { callIds, steerInbox: "msgs" }));
  return { wake: () => commitPrepared(log, state, prepareNodeWoken(state, "a")) };
}

describe("a calls_started step", () => {
  test("holds only the latest reply's step and the places of calls in it, ascending", () => {
    const { step, refused } = run();
    expect(refused(calls(1, 0))).toBe("a calls_started step's reply must be node 'a''s latest model_call step (none), got 1");
    step(reply("c0", "c1", "c2"));
    for (const odd of [{ ...calls(1, 0), by: "me" }, { kind: "calls_started", reply: 1n }]) {
      expect(refused(odd)).toBe("a calls_started step holds only kind, reply and calls");
    }
    for (const given of [2n, 0n, "1", null]) expect(refused({ ...calls(1, 0), reply: given })).toContain("latest model_call step 1, got");
    for (const given of [[], null, [0n, 0n], [1n, 0n], [3n], [-1n], ["0"], [0.5]]) {
      expect(refused({ ...calls(1, 0), calls: given })).toContain("calls must be places among its reply's 3 tool calls, ascending, got");
    }
    expect(refused(calls(1, 0, 2))).toBe("taken");
    step(reply("d0"));
    expect(refused(calls(1, 1))).toContain("latest model_call step 2, got 1");
  });

  test("names no call with a result, open, undecided or settled; a released hold, or one cut since it started, it may", () => {
    const one = run(reply("c0", "c1", "c2"), calls(1, 0), result("c0"));
    expect(one.refused(calls(1, 0, 1))).toBe("a calls_started step names call 0 of node 'a''s reply 1, which has a result");
    one.step(calls(1, 1));
    // A resume sends it again.
    expect(one.refused(calls(1, 1))).toBe("taken");
    one.step(pends(1, 1, "c1"));
    expect(one.refused(calls(1, 1))).toBe("a calls_started step names call 1 of node 'a''s reply 1, which is open");

    const two = run(reply("c0", "c1"), holds(1, 0, "c0"), holds(1, 1, "c1"));
    expect(two.refused(calls(1, 0))).toContain("which is open");
    const { wake } = waits(two, ID(1, 0), ID(1, 1));
    commitPrepared(two.log, two.state, prepareRelease(two.state, ID(1, 0))!);
    wake();
    expect(two.refused(calls(1, 0))).toBe("taken");
    commitPrepared(two.log, two.state, prepareInterrupt(two.state, "msgs", ["a"])!);
    expect(two.refused(calls(1, 1))).toContain("which is already closed (interrupted)");
  });
});

describe("what a call's records say agrees with whether a calls_started step names it", () => {
  test("one that none names has no started_at, isn't closed crashed and its tool never pended", () => {
    const { step, refused } = run(reply("c0", "c1"), calls(1, 1));
    const none = "no calls_started step names it";
    expect(refused(result("c0", { started_at: AT }))).toBe(`tool_result for call c0 of node 'a' has a started_at, but ${none}`);
    expect(refused(closes("c0", "crashed"))).toBe(`tool_result for call c0 of node 'a' closes it crashed, but ${none}, so it never ran`);
    expect(refused(pends(1, 0, "c0"))).toBe(`an agent's pending step registers '${ID(1, 0)}', but ${none}`);
    // It may be held, skipped or refused, and an error result says nothing of a start.
    for (const body of [holds(1, 0, "c0"), closes("c0", "skipped"), closes("c0", "refused"), result("c0", { is_error: true })]) {
      expect(refused(body)).toBe("taken");
    }
    // The step that names its sibling says nothing of it, nor does one of an earlier reply.
    step(result("c1", { started_at: AT }));
    step(reply("c1"));
    expect(refused(result("c1", { started_at: AT }))).toContain(none);
  });

  test("one that a step names isn't closed skipped or refused", () => {
    const { refused } = run(reply("c0"), calls(1, 0));
    const why = (word: string) => `tool_result for call c0 of node 'a' closes it ${word}, but a calls_started step names it, so it may have run`;
    for (const word of ["skipped", "refused"]) expect(refused(closes("c0", word))).toBe(why(word));
    for (const body of [closes("c0", "crashed"), result("c0", { started_at: AT }), result("c0"), pends(1, 0, "c0")]) expect(refused(body)).toBe("taken");
  });

  test("a released hold is one that none names until it starts: its hold's pending step isn't its tool's", () => {
    const held = run(reply("c0"), holds(1, 0, "c0"));
    const { wake } = waits(held, ID(1, 0));
    commitPrepared(held.log, held.state, prepareRelease(held.state, ID(1, 0))!);
    wake();
    expect(held.refused(closes("c0", "crashed"))).toContain("so it never ran");
    expect(held.refused(closes("c0", "skipped"))).toBe("taken");
    held.step(calls(1, 0));
    expect(held.refused(closes("c0", "crashed"))).toBe("taken");
    expect(held.refused(closes("c0", "skipped"))).toContain("so it may have run");
  });

  test("a release after the agent woke takes its call's start and its result", () => {
    const held = run(reply("c0", "c1"), holds(1, 0, "c0"), holds(1, 1, "c1"));
    const { wake } = waits(held, ID(1, 0), ID(1, 1));
    commitPrepared(held.log, held.state, prepareRelease(held.state, ID(1, 0))!);
    wake();
    commitPrepared(held.log, held.state, prepareRelease(held.state, ID(1, 1))!);
    for (const body of [calls(1, 0, 1), result("c0", { started_at: AT }), result("c1", { started_at: AT })]) held.step(body);
    expect([...held.state.waits.calls.values()].map(({ state }) => state)).toEqual(["answered", "answered"]);
  });
});
