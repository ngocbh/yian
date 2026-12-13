/**
 * The tool groups an AGENT binds when it starts: the MCP servers its grants name, or reach through a
 * tool set they name, that its run opens on first use or holds in a set (`RunServers`). One key names
 * one group, so a set's member under a name another entry of the call or the agent's grants use is
 * left out (`perStartGroups`). A fresh invocation takes each one's listing
 * the run recorded under the server's version and filter, or lists it now; a server that doesn't
 * start is left out, and a line of the system prompt says so. An invocation in progress keeps its
 * offer, and a call of a tool that is gone is refused.
 *
 * Two steps record this (`TOOLS_LISTED_STEP`, `TOOLS_OFFERED_STEP`). `tools_listed` holds one
 * listing, the first time the run takes it; the reducer keeps every listing for the rest of the
 * run. `tools_offered` holds what one invocation was offered: each group by its listing, and each
 * one left out with why, for the host: the model reads only yian's note. A later start of the
 * invocation, and a rebuilt request, read the offer back.
 *
 * Knows about: diagnostics, nodes/base, nodes/contracts, tools (the run's servers, their listings,
 * grants, sources and reserved names) and typesys.
 */

import { reprText } from "../../diagnostics.ts";
import type { FunctionTool, RecordedTool } from "../../tools/function_tools.ts";
import type { ToolSource } from "../../tools/gate.ts";
import { asToolGrant, expandGrants, grantName, isCallableName, nodeScopeKey, type ToolGrant, visibleToolName } from "../../tools/grants.ts";
import { canonicalListing, McpSdkMissingError, notOfferedText, type ToolListing } from "../../tools/mcp.ts";
import { reservedShownError, type ToolSet } from "../../tools/registry.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import type { ValueRecord } from "../../typesys/values.ts";
import { CapabilityFault } from "../base.ts";
import {
  type LeftOutGroup,
  type LeftOutReason,
  type NodeSteps,
  type OfferedGroup,
  type ToolOffer,
  TOOLS_LISTED_STEP,
  TOOLS_OFFERED_STEP,
} from "../contracts.ts";

/** The groups an invocation bound: each one's tools by key, their sources, and the groups left out. */
export interface BoundGroups {
  readonly groups: ReadonlyMap<string, readonly FunctionTool[]>;
  readonly sources: ReadonlyMap<string, ToolSource>;
  /** The tool sets the agent grants, each with its members that are offered, in the set's order. */
  readonly sets: ReadonlyMap<string, readonly string[]>;
  /**
   * The offered tools this call of the run can't reach, by `nodeScopeKey`, each with the text the
   * model reads for a call of it.
   */
  readonly unavailable: ReadonlyMap<string, string>;
  /** The groups left out, in the offer's order. */
  readonly leftOut: readonly LeftOutGroup[];
  /** The servers an interrupt left unlisted, which the agent honors before any model call. */
  readonly unlisted: ReadonlySet<string>;
}

/** A group an agent's grants reach that the run resolves at each agent start, as a fresh start finds it. */
interface PerStartGroup {
  readonly key: string;
  /** Where its server sits in the call's `tools`: `null` at the top level, else its set's key. */
  readonly place: string | null;
  /** Whether a grant names the group itself, not only a tool set that holds it. */
  readonly direct: boolean;
  /** The grants the loop expands for it: those that name it, and its own name for a set that holds it. */
  readonly grants: ToolGrant[];
  /** Why it is left out, whatever its tools are; its server then never opens. */
  readonly left: "not_passed" | "name_clash" | null;
}

/**
 * The groups `grants` reach that the run resolves at each agent start, once each: those they name
 * (`ToolSet.perStart`), in grant order, then the members of each tool set they name, the sets in
 * grant order; with those sets' keys, and the other grants, of the agent's own tools and the run's.
 *
 * One key names one group. A set's member is left out when its key names another entry of the call,
 * a top-level one or an earlier set's member, whether or not the agent grants it; or when one of
 * the agent's grants uses the name for anything else: a tool of its own (`own`), or a static group's
 * tool by its bare name. Its tools, which come first when grants expand, would answer that grant.
 */
function perStartGroups(
  grants: readonly ToolGrant[],
  tools: ToolSet,
  own: ReadonlySet<string>,
): { groups: PerStartGroup[]; sets: string[]; others: ToolGrant[] } {
  const servers = tools.servers!;
  const host = grants.filter((grant) => !own.has(grantName(grant)));
  const direct = new Map<string, PerStartGroup>();
  for (const grant of host) {
    const key = grantName(grant);
    const now = tools.perStart(key, grant.kind === "name");
    if (now === null) continue;
    const left = now === "passed" ? null : "not_passed";
    if (!direct.has(key)) direct.set(key, { key, place: servers.place(key) ?? null, direct: true, grants: [], left });
    direct.get(key)!.grants.push(grant);
  }
  const sets = host.map(grantName).filter((name) => tools.isSet(name));
  const used = new Set([...own, ...host.map(grantName)]);
  const members: PerStartGroup[] = [];
  for (const set of sets) {
    for (const key of servers.members(set)) {
      const holder = servers.place(key) === set;
      const named = holder ? direct.get(key) : undefined;
      if (named !== undefined) named.grants.push(asToolGrant(key));
      else members.push({ key, place: set, direct: false, grants: [asToolGrant(key)], left: holder && !used.has(key) ? null : "name_clash" });
    }
  }
  const others = grants.filter((grant) => !direct.has(grantName(grant)) && !sets.includes(grantName(grant)));
  return { groups: [...direct.values(), ...members], sets, others };
}

/** The offer an invocation's steps record, or `null` for a fresh invocation. */
export function recordedOffer(steps: readonly Readonly<Record<string, unknown>>[]): ToolOffer | null {
  const step = steps.find((each) => each["kind"] === TOOLS_OFFERED_STEP);
  return step === undefined ? null : (step as unknown as ToolOffer);
}

/**
 * `grants` as the loop expands them: each tool set's as its offered members' names, and none naming a
 * group left out or left unlisted. A grant names its key's holder, which may be another group than
 * one left out under the key at another place: so it stays when the key is offered, and when the one
 * left out was so for its names, as only a tool set's member is that no grant names
 * (`checkShownNames` fails the start for one a grant names).
 */
export function offeredGrants(
  grants: readonly ToolGrant[],
  bound: Pick<BoundGroups, "sets" | "leftOut" | "unlisted"> & { readonly groups: { has(key: string): boolean } },
): ToolGrant[] {
  const dropped = new Set(bound.unlisted);
  for (const { group, reason } of bound.leftOut) {
    if ((reason === "didnt_start" || reason === "not_passed") && !bound.groups.has(group)) dropped.add(group);
  }
  return grants.flatMap((grant) => {
    const members = grant.kind === "name" ? bound.sets.get(grant.name) : undefined;
    if (members !== undefined) return members.map(asToolGrant);
    return dropped.has(grantName(grant)) ? [] : [grant];
  });
}

/**
 * `prompt` followed by a paragraph for each group left out, in yian's words only: its tools aren't
 * offered, and why in short. The rest of why stays in the step, for the host, as does a member whose
 * key names a group that is offered: a note would say that group isn't.
 */
export function offerNotes(
  prompt: string,
  { groups, leftOut }: Pick<BoundGroups, "leftOut"> & { readonly groups: { has(key: string): boolean } },
): string {
  const notes = leftOut.filter(({ group }) => !groups.has(group)).map(({ group, source, reason }) => {
    const what = source === "mcp" ? `MCP server ${reprText(group)}` : `tool group ${reprText(group)}`;
    return `The tools of ${what} aren't offered: ${NOTES[reason]}.`;
  });
  return [prompt, ...notes].join("\n\n");
}

/** Why a group's tools aren't offered, as a model reads it. */
const NOTES: Readonly<Record<LeftOutReason, string>> = {
  didnt_start: "it didn't start",
  not_passed: "it isn't available now",
  name_clash: "their names can't be used here",
  reserved_name: "their names can't be used here",
  bad_name: "their names can't be used here",
  refused_label: "their names can't be used here",
};

/**
 * Refuse grants whose bare name reaches a static group's tool while another names the group of that
 * key in `groups`: the group, bound first, would answer the bare name with its whole listing. Run
 * start refuses a flow that says so (`checkSplitNames`).
 *
 * @throws RangeError naming the agent, the group and the tool.
 */
function checkSplitGrants(
  grants: readonly ToolGrant[],
  groups: readonly PerStartGroup[],
  tools: ToolSet,
  nodeId: string,
): void {
  const named = new Set(groups.filter(({ direct }) => direct).map(({ key }) => key));
  for (const grant of grants) {
    if (grant.kind !== "name" || !named.has(grant.name) || tools.perStart(grant.name, true) !== null) continue;
    const { name } = grant;
    const group = tools.scope().groupsHolding(name)[0]!;
    throw new YianRangeError(
      `agent node ${reprText(nodeId)} grants \`${name}\` as \`${group}\`'s tool and as a tool group of its own; ` +
        `grant \`{${group}: [${name}]}\``,
    );
  }
}

/**
 * Bind the groups `grants` reach of the run's servers, top-level or in a tool set, and return their
 * tools. An invocation in progress keeps its recorded offer, and nothing opens: a tool of a server
 * the call doesn't pass, or passes at another place or with a filter that drops it, is offered as
 * before, but `unavailable`. A fresh one takes, for each server (`perStartGroups`), the listing the
 * run recorded under the server's version and filter, or else opens the server now, together with the
 * others, and records its listing (`tools_listed`), or, when it doesn't start, leaves it out (naming
 * it by its key), as it does one the call doesn't pass, and a set's member whose key or tools' names
 * the agent can't be shown; then records its offer (`tools_offered`), unless it names no server and
 * no set. A server whose open failed earlier in the segment isn't started again: the start reads
 * that failure. A host interrupt ends the wait: the servers not listed yet are left unlisted, and
 * nothing more is recorded.
 *
 * @param grants The agent's grants.
 * @param tools The run's tool set, bound to the run, with the agent's own tools as its node scope;
 *   its servers are those it holds.
 * @param steps This invocation's steps; absent, nothing is read back or recorded.
 * @param options.nodeId The agent, which a refusal names.
 * @param options.own The names the agent's grants give its own tools (memories, flows, libraries,
 *   tool modules), which come before any group of the run.
 * @param options.interrupt The agent's steer inbox's interrupt, when it reads one.
 * @throws RangeError naming the agent when a tool of a server its grants name would show under a name
 *   yian reserves, or as `checkSplitGrants` throws.
 * @throws CapabilityFault carrying the `McpSdkMissingError` when the MCP SDK isn't installed, or
 *   carrying a RangeError when the invocation was offered an array of the host's tools, which only
 *   a later version binds.
 * @throws The run's stop reason once it stops; what `steps.record` throws.
 */
export async function bindToolGroups(
  grants: readonly ToolGrant[],
  tools: ToolSet,
  steps: NodeSteps | undefined,
  options: { nodeId: string; own?: ReadonlySet<string>; interrupt?: AbortSignal | undefined },
): Promise<BoundGroups> {
  const groups = new Map<string, readonly FunctionTool[]>();
  const sources = new Map<string, ToolSource>();
  const unavailable = new Map<string, string>();
  const unlisted = new Set<string>();
  const { servers, signal } = tools;
  const offer = recordedOffer(steps?.prior ?? []);
  const sets = new Map(Object.entries(offer?.sets ?? {}));
  const leftOut: LeftOutGroup[] = [...(offer?.left_out ?? [])];
  const bound = { groups, sources, sets, unavailable, leftOut, unlisted };
  // A missing SDK found by a call's open is the host's setup, which rejects the run.
  const hostFault = (error: unknown) => (error instanceof McpSdkMissingError ? new CapabilityFault(error) : error);
  const offerGroup = (key: string, place: string | null, specs: readonly RecordedTool[]) => {
    const own = servers!.tools(key, specs, { place, signal, hostFault });
    groups.set(key, own);
    for (const { name } of own) sources.set(nodeScopeKey(key, name), { kind: "mcp", server: key, tool: name });
  };
  if (offer !== null) {
    for (const { group, place, source, digest } of offer.groups) {
      if (source !== "mcp") {
        throw new CapabilityFault(
          new YianRangeError(
            `agent node ${reprText(options.nodeId)} was offered tool group ${reprText(group)}, an array of the host's ` +
              "tools, which this version of yian can't offer again; resume the run with the version that started it",
          ),
        );
      }
      // The reducer refuses an offer that names no listing.
      const specs = servers!.listed(group, source, digest)!;
      checkShownNames(group, specs, options.nodeId);
      offerGroup(group, place, specs);
      // A server of that name at another place, as a top-level one now in a set, isn't the one offered.
      const passed = servers!.place(group) === place;
      for (const { name } of specs) {
        if (passed && servers!.keeps(group, name)) continue;
        const text = passed ? notOfferedText(group, name) : `MCP server ${reprText(group)} isn't available now`;
        unavailable.set(nodeScopeKey(group, name), text);
      }
    }
    return bound;
  }
  if (servers === null) return bound;
  const ownNames = options.own ?? new Set<string>();
  const reached = perStartGroups(grants, tools, ownNames);
  checkSplitGrants(grants, reached.groups, tools, options.nodeId);
  if (reached.groups.length === 0 && reached.sets.length === 0) return bound;
  // The servers the run hasn't listed under their version and filter open together, unless an
  // interrupt is pending already.
  const opened =
    options.interrupt?.aborted === true
      ? null
      : await untilInterrupted(
          Promise.allSettled(
            reached.groups.map(({ key, left }) => (left === null && servers.listing(key) === null ? servers.list(key, signal) : null)),
          ),
          options.interrupt,
        );
  signal?.throwIfAborted();
  const offered: OfferedGroup[] = [];
  // The names the agent's other tools show under, which a set's member leaves to them.
  const shown = new Set(reached.sets.length === 0 ? [] : expandGrants(reached.others, tools.scopes()).map(({ visible }) => visible));
  // The names the agent grants or reaches that show tools as `<name>_<tool>`, offered or not. Of its
  // own, only a memory left null has no grant here.
  const names = grants.map(grantName);
  const isGroup = (name: string) => tools.scopes().some((scope) => scope.group(name) !== null);
  const unbound = [...ownNames].filter((name) => !names.includes(name));
  const prefixes = [...names.filter(isGroup), ...unbound, ...reached.groups.map(({ key }) => key)];
  for (const [index, { key, place, direct, grants: named, left }] of reached.groups.entries()) {
    const leaveOut = (reason: LeftOutReason, error: string | null = null) => {
      leftOut.push({ group: key, place, source: reason === "not_passed" ? servers.listedSource(key) : "mcp", reason, error });
    };
    if (left !== null) {
      leaveOut(left);
      continue;
    }
    // Another agent of the run may have recorded the listing while this one waited.
    let listing = servers.listing(key);
    const listed = listing !== null;
    if (listing === null) {
      const outcome = opened?.[index];
      if (outcome === undefined) {
        unlisted.add(key);
        continue;
      }
      if (outcome.status === "rejected") {
        if (outcome.reason instanceof McpSdkMissingError) throw new CapabilityFault(outcome.reason);
        leaveOut("didnt_start", outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason));
        continue;
      }
      listing = canonicalListing(outcome.value!);
    }
    if (direct) checkShownNames(key, listing.tools, options.nodeId);
    if (!listed) {
      const step: ToolListing = {
        ...servers.reuseKey(key),
        source: "mcp",
        digest: listing.digest,
        // A new version or filter that lists the same tools records them once.
        tools: servers.listed(key, "mcp", listing.digest) === null ? listing.tools : null,
      };
      steps?.record({ kind: TOOLS_LISTED_STEP, ...step } as unknown as ValueRecord);
      servers.noteListing(step);
    }
    const clash = direct ? null : refusedNames(key, listing.tools, shown, prefixes);
    if (clash !== null) {
      leaveOut(clash);
      continue;
    }
    for (const grant of named) {
      for (const name of grant.kind === "group" ? grant.tools : listing.tools.map((tool) => tool.name)) shown.add(visibleToolName(key, name));
    }
    offered.push({ group: key, place, source: "mcp", digest: listing.digest });
    offerGroup(key, place, listing.tools);
  }
  for (const set of reached.sets) {
    sets.set(set, servers.members(set).filter((key) => servers.place(key) === set && groups.has(key)));
  }
  // An interrupt the agent honors before any model call leaves the invocation fresh.
  if (unlisted.size === 0) {
    const offer: ToolOffer = { sets: Object.fromEntries(sets), groups: offered, left_out: leftOut };
    steps?.record({ kind: TOOLS_OFFERED_STEP, ...offer } as unknown as ValueRecord);
  }
  return bound;
}

/**
 * Wait for `listing`, but no longer than `interrupt`.
 *
 * @returns The listing's outcomes; `null` once `interrupt` aborted first.
 */
function untilInterrupted<T>(listing: Promise<T>, interrupt: AbortSignal | undefined): Promise<T | null> {
  if (interrupt === undefined) return listing;
  if (interrupt.aborted) return Promise.resolve(null);
  return new Promise((resolve) => {
    const cut = () => resolve(null);
    interrupt.addEventListener("abort", cut, { once: true });
    void listing.then((outcomes) => {
      interrupt.removeEventListener("abort", cut);
      resolve(outcomes);
    });
  });
}

/**
 * Why a tool set's member `key` can't be offered for the names its tools `specs` would show under:
 * one yian reserves, one a model can't call, one in `shown`, which another of the agent's tools has,
 * or one under a longer name of `prefixes`, as `git`'s `hub_search` is under `git_hub`: were that
 * group left out, `git` would answer for it. `null` when it can.
 */
function refusedNames(
  key: string,
  specs: readonly RecordedTool[],
  shown: ReadonlySet<string>,
  prefixes: readonly string[],
): LeftOutReason | null {
  const longer = prefixes.filter((prefix) => prefix.startsWith(`${key}_`));
  for (const { name } of specs) {
    const visible = visibleToolName(key, name);
    if (reservedShownError("tool", key, name) !== null) return "reserved_name";
    if (!isCallableName(visible)) return "bad_name";
    if (shown.has(visible) || longer.some((prefix) => visible.startsWith(`${prefix}_`))) return "name_clash";
  }
  return null;
}

/**
 * Refuse a server's tool a model would see under a name yian reserves, as a built-in would take
 * its calls.
 *
 * @throws RangeError naming the agent, the server and the tool.
 */
function checkShownNames(key: string, specs: readonly RecordedTool[], nodeId: string): void {
  for (const { name } of specs) {
    const reserved = reservedShownError("tool", key, name);
    if (reserved !== null) throw new YianRangeError(`agent node ${reprText(nodeId)}: ${reserved}`);
  }
}
