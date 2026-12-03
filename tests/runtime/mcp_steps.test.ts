/**
 * An agent's steps about the MCP servers its run opens on first use: `mcp_tools`, which the
 * reducer keeps as the run's listing of the server, and `mcp_unavailable`; and their refusals.
 */
import { expect, test } from "bun:test";

import { Node, NodeKind, Output } from "../../src/nodes/base.ts";
import { commitPrepared, prepareNodeStarted, prepareNodeStep, type RunState } from "../../src/runtime/state.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { expectUnchanged, FINGERPRINT, FuncNode, snapshot } from "../helpers/run_state_fixtures.ts";
import { paramFlow, started } from "../helpers/waits_fixtures.ts";

/** An AGENT that records steps; the reducer only sees its kind and traits. */
class AgentNode extends Node {
  readonly kind = NodeKind.AGENT;
  override readonly needsSteps = true;

  override forward(): Output {
    return new Output("ok");
  }
}

/** A CODE node that records steps. */
class StepNode extends FuncNode {
  override readonly needsSteps = true;
}

/** A run with the agent `a` and the CODE node `f` started. */
function running() {
  const run = started(paramFlow([], new AgentNode("a"), new StepNode("f", () => "ok")), { fingerprint: FINGERPRINT });
  commitPrepared(run.log, run.state, prepareNodeStarted(run.state, "a"));
  commitPrepared(run.log, run.state, prepareNodeStarted(run.state, "f"));
  return run;
}

/** Return the RangeError message `prepare` throws, after checking it changed nothing. */
function refusal(state: RunState, prepare: () => unknown): string {
  const before = snapshot(state);
  let caught: unknown;
  try {
    prepare();
  } catch (error) {
    caught = error;
  }
  expect(caught).toBeInstanceOf(RangeError);
  expectUnchanged(state, before);
  return (caught as Error).message;
}

const echo = { name: "echo", description: "Return text.", parameters: { type: "object", properties: {} } };
const listing = (server: string, tools: unknown[] = [echo]): JsonObject => ({ kind: "mcp_tools", server, tools } as JsonObject);

test("the run keeps the first listing of each server, and an unavailable server's step changes nothing else", () => {
  const { log, state } = running();
  commitPrepared(log, state, prepareNodeStep(state, "a", listing("github")));
  commitPrepared(log, state, prepareNodeStep(state, "a", { kind: "mcp_unavailable", server: "files", error: "didn't start" }));
  expect(state.listedServers).toEqual({ github: [echo] });
  expect(refusal(state, () => prepareNodeStep(state, "a", listing("github")))).toBe(
    "an mcp_tools step for MCP server 'github', whose tools the run already recorded",
  );
});

test("only an agent records a step about an MCP server", () => {
  const { state } = running();
  expect(refusal(state, () => prepareNodeStep(state, "f", listing("github")))).toBe("an mcp_tools step on node 'f', which isn't an agent");
});

test.each<[string, JsonObject, string]>([
  ["an extra key", { ...listing("github"), note: "x" }, "an mcp_tools step holds only kind, server and tools"],
  ["an empty server", listing(""), "an mcp_tools step's server must be a non-empty text"],
  [
    "a tool named twice",
    listing("github", [echo, echo]),
    "an mcp_tools step's tools must be a list of {name, description, parameters}, each named once",
  ],
  [
    "a tool without parameters",
    listing("github", [{ name: "echo", description: "" }]),
    "an mcp_tools step's tools must be a list of {name, description, parameters}, each named once",
  ],
  ["an unavailable step without its error", { kind: "mcp_unavailable", server: "github" }, "an mcp_unavailable step holds only kind, server and error"],
  ["an error that isn't text", { kind: "mcp_unavailable", server: "github", error: 1n }, "an mcp_unavailable step's error must be a text"],
])("a step with %s is refused", (_label, step, message) => {
  const { state } = running();
  expect(refusal(state, () => prepareNodeStep(state, "a", step))).toBe(message);
});
