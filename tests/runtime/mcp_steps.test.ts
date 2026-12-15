/**
 * An agent's steps about the tool groups it binds when it starts: `tools_listed`, which the
 * reducer keeps as one of the run's listings, and `tools_offered`, what one invocation was
 * offered; and their refusals.
 */
import { expect, test } from "bun:test";

import { Node, NodeKind, Output } from "../../src/nodes/base.ts";
import { commitPrepared, prepareNodeStarted, prepareNodeStep, type RunState } from "../../src/runtime/state.ts";
import { listingDigest, listingId, recordedListing, reuseId } from "../../src/tools/mcp.ts";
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

/** A run with the agents `a` and `b` and the CODE node `f` started. */
function running() {
  const run = started(paramFlow([], new AgentNode("a"), new AgentNode("b"), new StepNode("f", () => "ok")), { fingerprint: FINGERPRINT });
  for (const node of ["a", "b", "f"]) commitPrepared(run.log, run.state, prepareNodeStarted(run.state, node));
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

const tool = (name: string, extra: JsonObject = {}): JsonObject => ({
  name,
  description: `The ${name} tool.`,
  parameters: { type: "object", properties: {} },
  resumable: false,
  background: null,
  ...extra,
});
const BACKGROUND: JsonObject = { wait_s: 1, max_wait_s: 60, time_limit_s: 3600, label: "job", on_yield: false };
const ECHO = [tool("echo")];
const ADD = [tool("echo"), tool("add")];
const digestOf = (tools: JsonObject[]) => listingDigest(tools as never);

/** A `tools_listed` step of `group` with `tools`, its digest theirs unless given. */
function listing(group: string, tools: JsonObject[] | null, fields: JsonObject = {}): JsonObject {
  const digest = fields["digest"] ?? digestOf(tools ?? ECHO);
  return { kind: "tools_listed", group, source: "mcp", version: null, allow: null, deny: null, tools, ...fields, digest };
}

/** A `tools_offered` step. */
function offer(groups: JsonObject[], left_out: JsonObject[] = [], sets: JsonObject = {}): JsonObject {
  return { kind: "tools_offered", sets, groups, left_out };
}

/** An offered group's entry for `tools`' listing. */
const offered = (group: string, tools = ECHO, source = "mcp", place: string | null = null): JsonObject => ({
  group,
  place,
  source,
  digest: digestOf(tools),
});

/** A left-out group's entry. */
const leftOut = (
  group: string,
  reason: string,
  error: string | null = null,
  source: string | null = "mcp",
  place: string | null = null,
): JsonObject => ({ group, place, source, reason, error });

/** A group's entry left out at `place`, its key held by another. */
const clashing = (group: string, place: string | null) => leftOut(group, "name_clash", null, "mcp", place);

/** Record `step` on `node`. */
function record(run: ReturnType<typeof running>, node: string, step: JsonObject): void {
  commitPrepared(run.log, run.state, prepareNodeStep(run.state, node, step));
}

test("a listing with tools is kept under its group, source and digest, and an MCP one under its version and filter too", () => {
  const run = running();
  record(run, "a", listing("github", ECHO, { version: "r7", deny: ["merge"] }));
  expect(run.state.listings.tools).toEqual({ [listingId("github", "mcp", digestOf(ECHO))]: ECHO as never });
  expect(run.state.listings.reuse).toEqual({ [reuseId("github", "r7", { allow: null, deny: ["merge"] })]: digestOf(ECHO) });
});

test("a new version or filter whose tools the run holds records no tools again, and each key names the listing", () => {
  const run = running();
  record(run, "a", listing("github", ECHO));
  record(run, "b", listing("github", null, { version: "v2" }));
  record(run, "b", listing("github", null, { allow: [] }));
  expect(Object.keys(run.state.listings.tools)).toEqual([listingId("github", "mcp", digestOf(ECHO))]);
  expect(Object.values(run.state.listings.reuse)).toEqual([digestOf(ECHO), digestOf(ECHO), digestOf(ECHO)]);
});

const REFUSED = [{ tool: "twin", error: "the server lists it twice" }];
/** A `tools_listed` step of `group` with `tools` and those `refused`, its digest theirs. */
const refusing = (group: string, tools: JsonObject[], refused: unknown = REFUSED, fields: JsonObject = {}): JsonObject => ({
  ...listing(group, tools, { digest: listingDigest(tools as never, refused as never), ...fields }),
  refused: refused as never,
});

test("a listing's refused tools are kept with it, count in its digest, and are another listing than the same tools without them", () => {
  const run = running();
  record(run, "a", refusing("github", ECHO));
  const id = listingId("github", "mcp", listingDigest(ECHO as never, REFUSED));
  expect(run.state.listings.refused).toEqual({ [id]: REFUSED });
  expect(run.state.listings.tools).toEqual({ [id]: ECHO as never });
  record(run, "b", listing("github", ECHO, { version: "v2" }));
  expect(Object.keys(run.state.listings.tools)).toEqual([id, listingId("github", "mcp", digestOf(ECHO))]);
  expect(Object.keys(run.state.listings.refused)).toEqual([id]);
  // A version whose listing the run holds gives neither again.
  record(run, "b", listing("github", null, { version: "v3", digest: listingDigest(ECHO as never, REFUSED) }));
  expect(recordedListing(run.state.listings, "github", "mcp", run.state.listings.reuse[reuseId("github", "v3", { allow: null, deny: null })]!)).toEqual({
    tools: ECHO as never,
    refused: REFUSED,
  });
  // A listing without any is what it was before: its digest is its tools' alone.
  expect(listingDigest(ECHO as never, [])).toBe(digestOf(ECHO));
});

test("two host listings of one group with different digests are both kept", () => {
  const run = running();
  record(run, "a", listing("notes", ECHO, { source: "host" }));
  record(run, "b", listing("notes", ADD, { source: "host" }));
  expect(Object.keys(run.state.listings.tools)).toEqual([
    listingId("notes", "host", digestOf(ECHO)),
    listingId("notes", "host", digestOf(ADD)),
  ]);
  expect(run.state.listings.reuse).toEqual({});
});

test("an mcp and a host listing of one group with equal digests are both kept, and an offer names either", () => {
  const run = running();
  record(run, "a", listing("notes", ECHO));
  record(run, "b", listing("notes", ECHO, { source: "host" }));
  expect(Object.keys(run.state.listings.tools)).toHaveLength(2);
  record(run, "a", offer([offered("notes")]));
  record(run, "b", offer([offered("notes", ECHO, "host")]));
});

test("an offer with sets, a group named directly at another place and each reason is kept", () => {
  const run = running();
  record(run, "a", listing("github", ECHO));
  record(run, "a", listing("notes", ADD, { source: "host" }));
  record(run, "a", listing("lone", ECHO));
  const reasons = ["didnt_start", "not_passed", "name_clash", "reserved_name", "bad_name", "refused_label"];
  const left = reasons.map((reason, index) =>
    leftOut(`g${index}`, reason, reason === "didnt_start" ? "MCP server 'g0' didn't start: x" : null, reason === "not_passed" ? null : "mcp"),
  );
  left.push(leftOut("g6", "name_clash", null, "host"));
  const groups = [offered("github", ECHO, "mcp", "mcp"), offered("notes", ADD, "host", "mcp"), offered("lone", ECHO, "mcp", "other")];
  record(run, "a", offer(groups, left, { mcp: ["github", "notes"], empty: [] }));
});

test.each<[string, JsonObject]>([
  ["a set's member left out, as a server passed directly has its key", offer([offered("github")], [clashing("github", "mcp")], { mcp: [] })],
  [
    "a key two sets hold, left out of the second",
    offer([offered("github", ECHO, "mcp", "one")], [clashing("github", "two")], { one: ["github"], two: [] }),
  ],
  [
    "a group with too many tools that still gives those a grant names, in no set",
    offer([offered("github", ECHO, "mcp", "mcp")], [leftOut("github", "too_many_tools", "why", "mcp", "mcp")], { mcp: [] }),
  ],
  ["a group with too many tools", offer([], [leftOut("github", "too_many_tools", "why")])],
  ["a key another tool has, left out of two sets", offer([], [clashing("github", "one"), clashing("github", "two")], { one: [], two: [] })],
])("an offer with %s is kept", (_label, step) => {
  const run = running();
  record(run, "a", listing("github", ECHO));
  record(run, "a", step);
  expect(run.state.nodeSteps.get("a")!.at(-1)!["kind"]).toBe("tools_offered");
});

test("only an agent records either step", () => {
  const { state } = running();
  expect(refusal(state, () => prepareNodeStep(state, "f", listing("github", ECHO)))).toBe("a tools_listed step on node 'f', which isn't an agent");
  expect(refusal(state, () => prepareNodeStep(state, "f", offer([])))).toBe("a tools_offered step on node 'f', which isn't an agent");
});

const LISTED_FIELDS = "a tools_listed step holds only kind, group, source, version, allow, deny, digest, tools and refused";
const TOOLS = "a tools_listed step's tools must be null or a list of recorded tools, each named once";
const REFUSED_LIST = "a tools_listed step's refused must be a non-empty list of {tool, error}";
const REFUSED_ONLY = "a tools_listed step gives refused only with an MCP server's tools";
const HOST = "a tools_listed step of a host group has no version, allow or deny";

test.each<[string, JsonObject, string]>([
  ["an extra key", { ...listing("github", ECHO), note: "x" }, LISTED_FIELDS],
  ["no version", (({ version: _version, ...rest }) => rest)(listing("github", ECHO)), LISTED_FIELDS],
  ["an empty group", listing("", ECHO), "a tools_listed step's group must be a non-empty text"],
  ["another source", listing("github", ECHO, { source: "flow" }), "a tools_listed step's source must be mcp or host"],
  ["a version off the pattern", listing("github", ECHO, { version: "r 7" }), "a tools_listed step's version must be null or a server's version"],
  ["an unsorted filter", listing("github", ECHO, { deny: ["b", "a"] }), "a tools_listed step's deny must be null or a sorted list of distinct tool names"],
  ["a repeated name in a filter", listing("github", ECHO, { allow: ["a", "a"] }), "a tools_listed step's allow must be null or a sorted list of distinct tool names"],
  ["a digest that isn't one", listing("github", ECHO, { digest: "abc" }), "a tools_listed step's digest must be 64 lowercase hex digits"],
  ["a wrong digest", listing("github", ECHO, { digest: digestOf(ADD) }), "a tools_listed step's digest differs from its tools' for group 'github'"],
  ["a tool named twice", listing("github", [tool("echo"), tool("echo")]), TOOLS],
  ["a tool without parameters", listing("github", [{ name: "echo", description: "", resumable: false, background: null }]), TOOLS],
  ["tools that aren't a list", listing("github", ECHO, { tools: "echo", digest: "0".repeat(64) }), TOOLS],
  ["a resumable MCP tool", listing("github", [tool("echo", { resumable: true })]), "a tools_listed step's MCP tool 'echo' must be neither resumable nor background"],
  ["a background MCP tool", listing("github", [tool("echo", { background: BACKGROUND })]), "a tools_listed step's MCP tool 'echo' must be neither resumable nor background"],
  ["a host listing with a version", listing("notes", ECHO, { source: "host", version: "r7" }), HOST],
  ["a host listing with a filter", listing("notes", ECHO, { source: "host", deny: ["x"] }), HOST],
  ["a host listing without its tools", listing("notes", null, { source: "host" }), "a tools_listed step of a host group records its tools"],
  ["a digest without its refused tools", refusing("github", ECHO, REFUSED, { digest: digestOf(ECHO) }), "a tools_listed step's digest differs from its tools' for group 'github'"],
  ["no refused tool in its list", refusing("github", ECHO, []), REFUSED_LIST],
  ["refused tools that aren't a list", refusing("github", ECHO, "twin"), REFUSED_LIST],
  ["a refused tool without why", refusing("github", ECHO, [{ tool: "twin", error: "" }]), REFUSED_LIST],
  ["a refused tool with an extra key", refusing("github", ECHO, [{ ...REFUSED[0], parameters: {} }]), REFUSED_LIST],
  ["refused tools of a host group", refusing("notes", ECHO, REFUSED, { source: "host" }), REFUSED_ONLY],
  ["refused tools without its tools", { ...listing("github", null), refused: REFUSED }, REFUSED_ONLY],
  ["no tools for a listing the run doesn't hold", listing("github", null), "a tools_listed step without tools for group 'github', whose listing the run doesn't hold"],
])("a tools_listed step with %s is refused", (_label, step, message) => {
  const { state } = running();
  expect(refusal(state, () => prepareNodeStep(state, "a", step))).toBe(message);
});

test("a listing's tools given again, or an MCP server's version and filter listed again, are refused", () => {
  const run = running();
  record(run, "a", listing("github", ECHO, { deny: ["x"] }));
  const { state } = run;
  expect(refusal(state, () => prepareNodeStep(state, "b", listing("github", ECHO, { version: "v2" })))).toBe(
    "a tools_listed step gives the tools of group 'github' again, whose listing the run holds",
  );
  for (const tools of [null, ADD]) {
    expect(refusal(state, () => prepareNodeStep(state, "b", listing("github", tools, { deny: ["x"] })))).toBe(
      "a tools_listed step for MCP server 'github' lists a version and filter the run listed already",
    );
  }
});

const OFFERED_FIELDS = "a tools_offered step holds only kind, sets, groups and left_out";
const GROUPS = "a tools_offered step's groups must be a list of {group, place, source, digest}";
const LEFT_OUT = "a tools_offered step's left_out must be a list of {group, place, source, reason, error}";
const SETS = "a tools_offered step's sets must map each set to the distinct members it offers";

test.each<[string, JsonObject, string]>([
  ["an extra key", { ...offer([]), note: "x" }, OFFERED_FIELDS],
  ["no sets", { kind: "tools_offered", groups: [], left_out: [] }, OFFERED_FIELDS],
  ["a group entry with an extra key", offer([{ ...offered("github"), tools: [] }]), GROUPS],
  ["a group entry with an empty place", offer([offered("github", ECHO, "mcp", "")]), GROUPS],
  ["a group entry of another source", offer([offered("github", ECHO, "flow")]), GROUPS],
  ["an unknown listing", offer([offered("github", ADD)]), `a tools_offered step offers group 'github' (mcp ${digestOf(ADD)}), a listing the run doesn't hold`],
  ["a listing of the other source", offer([offered("github", ECHO, "host")]), `a tools_offered step offers group 'github' (host ${digestOf(ECHO)}), a listing the run doesn't hold`],
  ["a group twice", offer([offered("github"), offered("github", ECHO, "mcp", "mcp")]), "a tools_offered step offers group 'github' twice"],
  ["a group both offered and left out, in no set", offer([offered("github")], [clashing("github", null)]), "a tools_offered step both offers and leaves out group 'github' at one place"],
  [
    "a group both offered and left out of one set",
    offer([offered("github", ECHO, "mcp", "mcp")], [clashing("github", "mcp")], { mcp: ["github"] }),
    "a tools_offered step both offers and leaves out group 'github' at one place",
  ],
  ["a group left out twice, in no set", offer([], [leftOut("x", "not_passed"), clashing("x", null)]), "a tools_offered step leaves out group 'x' twice at one place"],
  ["a group left out of one set twice", offer([], [clashing("x", "mcp"), clashing("x", "mcp")]), "a tools_offered step leaves out group 'x' twice at one place"],
  ["a left-out entry without its error", offer([], [{ group: "x", place: null, source: null, reason: "not_passed" }]), LEFT_OUT],
  ["a left-out entry with an empty group", offer([], [leftOut("", "not_passed")]), LEFT_OUT],
  ["an unknown reason", offer([], [leftOut("x", "flaky")]), "a tools_offered step leaves out group 'x' for an unknown reason 'flaky'"],
  ["a server that didn't start without its error", offer([], [leftOut("x", "didnt_start")]), "a tools_offered step leaves out group 'x' as didnt_start without its error"],
  ["a group with too many tools without its counts", offer([], [leftOut("x", "too_many_tools")]), "a tools_offered step leaves out group 'x' as too_many_tools without its error"],
  [
    "a group with too many tools that its set still offers",
    offer([offered("github", ECHO, "mcp", "mcp")], [leftOut("github", "too_many_tools", "why", "mcp", "mcp")], { mcp: ["github"] }),
    "a tools_offered step's set 'mcp' names 'github', which it leaves out there",
  ],
  ["sets that aren't a mapping", offer([], [], ["mcp"] as never), SETS],
  ["a set listing a member twice", offer([offered("github", ECHO, "mcp", "mcp")], [], { mcp: ["github", "github"] }), SETS],
  ["a set member it doesn't offer", offer([], [], { mcp: ["github"] }), "a tools_offered step's set 'mcp' names 'github', which it doesn't offer at place 'mcp'"],
  ["a set member offered at another place", offer([offered("github")], [], { mcp: ["github"] }), "a tools_offered step's set 'mcp' names 'github', which it doesn't offer at place 'mcp'"],
])("a tools_offered step with %s is refused", (_label, step, message) => {
  const run = running();
  record(run, "a", listing("github", ECHO));
  expect(refusal(run.state, () => prepareNodeStep(run.state, "a", step))).toBe(message);
});

test("an offer after a model call is refused", () => {
  const run = running();
  record(run, "a", { kind: "model_call" });
  expect(refusal(run.state, () => prepareNodeStep(run.state, "a", offer([])))).toBe(
    "a tools_offered step on node 'a', whose invocation has called its model already",
  );
});

test("a second offer in one invocation is refused", () => {
  const run = running();
  record(run, "a", offer([], [leftOut("x", "not_passed", null, null)]));
  expect(refusal(run.state, () => prepareNodeStep(run.state, "a", offer([])))).toBe(
    "a tools_offered step on node 'a', whose invocation recorded its offer already",
  );
});
