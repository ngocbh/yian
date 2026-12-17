/**
 * The tool groups an AGENT binds when it starts (`RunServers`): the MCP servers its run opens on
 * first use that its grants name, and the tool sets' members, servers and arrays of the host's
 * tools, that they name or reach through a set. One key names one group, so a set's member under a
 * name another entry of the call or the agent's grants use is left out (`perStartGroups`). A fresh
 * invocation takes an array's tools as they are, and a server's listing the run recorded under its
 * version and filter, or lists it now; a server that doesn't start is left out, and a line of the
 * system prompt says so. An invocation in progress keeps its offer, and a call of a tool that is
 * gone, or that an array holds changed, is refused (`offeredGroups`).
 *
 * Two steps record this (`TOOLS_LISTED_STEP`, `TOOLS_OFFERED_STEP`). `tools_listed` holds one
 * listing, the first time the run takes it; the reducer keeps every listing for the rest of the
 * run. `tools_offered` holds what one invocation was offered: each group by its listing, and each
 * one left out with why, for the host: the model reads only yian's note. A later start of the
 * invocation, and a rebuilt request, read the offer back.
 *
 * Knows about: defaults, diagnostics, how many tools a provider takes and whether a connection calls
 * it, nodes/base, nodes/contracts, tools (the run's groups, their listings, grants, sources, reserved
 * names and background labels) and typesys.
 */

import { current, type Defaults } from "../../defaults.ts";
import { reprText } from "../../diagnostics.ts";
import { maxRequestTools } from "../../llm/capabilities.ts";
import { atProviderEndpoint, type Connection } from "../../llm_clients/connection.ts";
import { type BackgroundLabels, toolLabelRefusal } from "../../tools/background.ts";
import { withModelText } from "../../tools/errors.ts";
import { FunctionTool, type RecordedTool, recordedTool } from "../../tools/function_tools.ts";
import type { GatedSource } from "../../tools/gate.ts";
import {
  asToolGrant,
  expandGrants,
  grantName,
  isCallableName,
  nodeScopeKey,
  type SourcedNodeScope,
  type ToolGrant,
  visibleToolName,
} from "../../tools/grants.ts";
import {
  canonicalListing,
  groupText,
  type ListedTools,
  listingDigest,
  type ListingSource,
  McpSdkMissingError,
  notOfferedText,
  type RefusedTool,
  refusedCount,
  type RunServers,
  sourceOfGroup,
  type ToolListing,
} from "../../tools/mcp.ts";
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
  readonly sources: ReadonlyMap<string, GatedSource>;
  /** The tool sets the agent grants, each with its members that are offered, in the set's order. */
  readonly sets: ReadonlyMap<string, readonly string[]>;
  /**
   * The offered tools this call of the run can't reach, by `nodeScopeKey`, each with the text the
   * model reads for a call of it.
   */
  readonly unavailable: ReadonlyMap<string, string>;
  /** The groups left out, in the offer's order. */
  readonly leftOut: readonly LeftOutGroup[];
  /** The tools no model is offered of each bound group that has any, in the offer's order. */
  readonly refused: ReadonlyMap<string, readonly RefusedTool[]>;
  /** The servers an interrupt left unlisted, which the agent honors before any model call. */
  readonly unlisted: ReadonlySet<string>;
}

/** A group an agent's grants reach that the run resolves at each agent start, as a fresh start finds it. */
interface PerStartGroup {
  readonly key: string;
  /** Where it sits in the call's `tools`: `null` at the top level, else its set's key. */
  readonly place: string | null;
  /** Where its tools come from; for one the call doesn't pass, as the run last listed it, `null` when it never did. */
  readonly source: ListingSource | null;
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
    const [source, left] = now === "passed" ? [servers.source(key), null] : [servers.listedSource(key), "not_passed" as const];
    if (!direct.has(key)) direct.set(key, { key, place: servers.place(key) ?? null, source, direct: true, grants: [], left });
    direct.get(key)!.grants.push(grant);
  }
  const sets = host.map(grantName).filter((name) => tools.isSet(name));
  const used = new Set([...own, ...host.map(grantName)]);
  const members: PerStartGroup[] = [];
  for (const set of sets) {
    for (const { key, group, holder } of servers.members(set)) {
      const named = holder ? direct.get(key) : undefined;
      const left = holder && !used.has(key) ? null : "name_clash";
      if (named !== undefined) named.grants.push(asToolGrant(key));
      else members.push({ key, place: set, source: sourceOfGroup(group), direct: false, grants: [asToolGrant(key)], left });
    }
  }
  const others = grants.filter((grant) => !direct.has(grantName(grant)) && !sets.includes(grantName(grant)));
  return { groups: [...direct.values(), ...members], sets, others };
}

/** The tools that `grants` name, as `{git: [search]}` does. */
function namedTools(grants: readonly ToolGrant[]): Set<string> {
  return new Set(grants.flatMap((grant) => (grant.kind === "group" ? grant.tools : [])));
}

/** The most tools an agent may offer its model, and whose number that is, as a text gives it. */
export interface ToolLimit {
  readonly most: number;
  readonly whose: string;
}

/**
 * How many tools an agent on `config`, bound to its connection (`bindStart`), may offer its model:
 * `YIAN_MAX_AGENT_TOOLS` when it is set, else as many as its provider takes (`maxRequestTools`).
 * `null` for no limit: the provider publishes none, or the connection calls another server, whose
 * limit isn't known. A host's own models, which bind no connection, get their provider's number.
 */
export function toolLimit(config: Readonly<Record<string, unknown>>): ToolLimit | null {
  const own = current().maxAgentTools;
  if (own > 0) return { most: own, whose: `YIAN_MAX_AGENT_TOOLS (${own})` };
  const provider = config["provider"] as string;
  const connection = config["_connection"] as Connection | null;
  const most = connection === null || atProviderEndpoint(connection) ? maxRequestTools(provider) : null;
  return most === null ? null : { most, whose: `the ${most} that ${provider} takes in a request` };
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
 * (`checkShownNames` fails the start for one a grant names). Of a group with too many tools, the
 * tools that a grant names stay.
 */
export function offeredGrants(
  grants: readonly ToolGrant[],
  bound: Pick<BoundGroups, "sets" | "leftOut" | "unlisted"> & { readonly groups: { has(key: string): boolean } },
): ToolGrant[] {
  const dropped = new Set(bound.unlisted);
  const named = new Set<string>();
  for (const { group, reason } of bound.leftOut) {
    if (reason === "too_many_tools") named.add(group);
    if ((reason === "didnt_start" || reason === "not_passed") && !bound.groups.has(group)) dropped.add(group);
  }
  return grants.flatMap((grant) => {
    const members = grant.kind === "name" ? bound.sets.get(grant.name) : undefined;
    if (members !== undefined) return members.map(asToolGrant);
    return dropped.has(grantName(grant)) || (grant.kind === "name" && named.has(grant.name)) ? [] : [grant];
  });
}

/**
 * `prompt` followed by a paragraph for each group left out, in yian's words only: its tools aren't
 * offered, and why in short. The rest of why stays in the step, for the host, as does a member whose
 * key names a group that is offered: a note would say that group isn't. A group with too many tools
 * that still offers those a grant names gets a note that says so. Then one for each server that one
 * of `grants` offers whole, less the tools no model is offered: how many they are.
 */
export function offerNotes(
  prompt: string,
  grants: readonly ToolGrant[],
  bound: Pick<BoundGroups, "sets" | "leftOut" | "refused" | "unlisted"> & { readonly groups: { has(key: string): boolean } },
): string {
  const left = bound.leftOut.flatMap(({ group, source, reason }) => {
    if (!bound.groups.has(group)) return [`The tools of ${groupText(source, group)} aren't offered: ${NOTES[reason]}.`];
    return reason === "too_many_tools" ? [`Not all tools of ${groupText(source, group)} are offered: ${NOTES[reason]}.`] : [];
  });
  const whole = new Set(offeredGrants(grants, bound).flatMap((grant) => (grant.kind === "name" ? [grant.name] : [])));
  const some = [...bound.refused].filter(([key]) => whole.has(key)).map(([key, refused]) => {
    return `Not all tools of ${groupText("mcp", key)} are offered: ${refusedCount(refused)} can't be used here.`;
  });
  return [prompt, ...left, ...some].join("\n\n");
}

/** Why a group's tools aren't offered, as a model reads it. */
const NOTES: Readonly<Record<LeftOutReason, string>> = {
  didnt_start: "it didn't start",
  not_passed: "it isn't available now",
  name_clash: "their names can't be used here",
  reserved_name: "their names can't be used here",
  bad_name: "their names can't be used here",
  refused_label: "their names can't be used here",
  too_many_tools: "there are too many",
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

/** The groups a start binds, as they are added; `offer`'s sets and the groups it left out to begin with. */
function newBinding(offer: ToolOffer | null) {
  return {
    groups: new Map<string, readonly FunctionTool[]>(),
    sources: new Map<string, GatedSource>(),
    sets: new Map<string, readonly string[]>(Object.entries(offer?.sets ?? {})),
    unavailable: new Map<string, string>(),
    leftOut: [...(offer?.left_out ?? [])],
    refused: new Map<string, readonly RefusedTool[]>(),
    unlisted: new Set<string>(),
  } satisfies BoundGroups;
}

/** Add the group `key` of `source` to `bound`, with `own`, its tools. */
function addGroup(bound: ReturnType<typeof newBinding>, key: string, source: ListingSource, own: readonly FunctionTool[]): void {
  bound.groups.set(key, own);
  for (const { name } of own) {
    const from: GatedSource = source === "mcp" ? { kind: "mcp", server: key, tool: name } : { kind: "host", group: key, tool: name };
    bound.sources.set(nodeScopeKey(key, name), from);
  }
}

/** A missing SDK found by a call's open is the host's setup, which rejects the run. */
const hostFault = (error: unknown) => (error instanceof McpSdkMissingError ? new CapabilityFault(error) : error);

/** `own`, a node's scope, with the groups `bound` holds. */
export function withBoundGroups(own: SourcedNodeScope<FunctionTool>, bound: BoundGroups): SourcedNodeScope<FunctionTool> {
  return {
    ...own,
    groups: new Map([...own.groups, ...bound.groups]),
    sources: new Map([...own.sources, ...bound.sources]),
    unavailable: bound.unavailable,
  };
}

/**
 * Return the groups a recorded `offer` names, with the tools of their recorded listings, as this
 * call of the run passes them; nothing opens. An array's tool is the live one while the array holds
 * one tool of its name, of the recorded spec. Every other tool this call can't reach is a stand-in
 * of the recorded spec, `unavailable`: one of a group the call doesn't pass, or passes at another
 * place or as the other kind, one a server's filter drops, and one its array holds changed, twice
 * or no longer.
 *
 * @param tools The run's tool set, bound to the run.
 * @param defaults The run's settings, which an array's recorded tools resolved theirs against.
 */
export function offeredGroups(offer: ToolOffer, tools: ToolSet, defaults: Defaults): BoundGroups {
  const bound = newBinding(offer);
  const servers = tools.servers!;
  for (const { group, place, source, digest } of offer.groups) {
    // The reducer refuses an offer that names no listing.
    const { tools: specs, refused } = servers.listed(group, source, digest)!;
    if (refused.length > 0) bound.refused.set(group, refused);
    // A group of that name at another place, as a top-level server now in a set, isn't the one offered.
    const passed = servers.place(group) === place && servers.source(group) === source;
    const lose = (name: string, why: string) =>
      bound.unavailable.set(nodeScopeKey(group, name), passed ? why : `${groupText(source, group)} isn't available now`);
    if (source === "mcp") {
      addGroup(bound, group, source, servers.tools(group, specs, { place, signal: tools.signal, hostFault }));
      for (const { name } of specs) if (!passed || !servers.keeps(group, name)) lose(name, notOfferedText(source, group, name));
      continue;
    }
    const live = passed ? servers.hostTools(group) : [];
    const own = specs.map((spec) => {
      const [now, ...others] = live.filter(({ name }) => name === spec.name);
      if (now !== undefined && others.length === 0 && listingDigest([recordedTool(now, defaults)]) === listingDigest([spec])) return now;
      lose(spec.name, `tool ${reprText(visibleToolName(group, spec.name))} isn't available now: its group changed`);
      return goneTool(spec);
    });
    addGroup(bound, group, source, own);
  }
  return bound;
}

/** A stand-in for the array's tool `spec` records, which this call doesn't pass: the model is shown it as before. */
function goneTool({ name, description, parameters, resumable, background }: RecordedTool): FunctionTool {
  return new FunctionTool({
    name,
    description,
    parametersJsonSchema: parameters,
    resumable,
    background:
      background === null
        ? null
        : {
            wait: background.wait_s,
            maxWait: background.max_wait_s,
            timeLimit: background.time_limit_s,
            label: background.label,
            onYield: background.on_yield ? () => ({}) : null,
          },
    // The agent's loop refuses a call of it before it gets here.
    execute: () => {
      throw new YianRangeError(`tool ${reprText(name)} isn't available now`);
    },
  });
}

/**
 * Bind the groups `grants` reach that the run resolves at each agent start, its unopened servers
 * and its tool sets' members, and return their tools. An invocation in progress keeps its recorded
 * offer (`offeredGroups`). A fresh one takes each group's listing (`perStartGroups`): an array's
 * tools as this call passes them; or, for a server, the listing the run recorded under its version
 * and filter, or else the one it gives now, opened together with the others. A server that doesn't
 * start is left out (naming it by its key), as are a group the call doesn't pass, a set's member
 * whose key, tools' names or labels the agent can't be shown, and, past `limit`, a group granted
 * whole. Groups are counted in the order they are offered, so after one that doesn't fit a smaller
 * one may. The agent's own tools, the run's static ones, yian's and those that a grant names count
 * first and are never left out, though they alone may be past the limit. The start records each
 * listing the run doesn't hold (`tools_listed`), then its offer (`tools_offered`), unless it names no
 * such group and no set. A server whose open failed earlier in the segment isn't started again: the
 * start reads that failure. A host interrupt ends the wait: the servers not listed yet are left
 * unlisted, and nothing more is recorded.
 *
 * @param grants The agent's grants.
 * @param tools The run's tool set, bound to the run, with the agent's own tools as its node scope;
 *   its servers are those it holds.
 * @param steps This invocation's steps; absent, nothing is read back or recorded.
 * @param options.nodeId The agent, which a refusal names.
 * @param options.own The names the agent's grants give its own tools (memories, flows, libraries,
 *   tool modules), which come before any group of the run.
 * @param options.interrupt The agent's steer inbox's interrupt, when it reads one.
 * @param options.labels Whom the agent's background calls may not sign as; absent for an agent that
 *   runs every call to its end.
 * @param options.limit The most tools the agent may offer (`toolLimit`); `null` or absent, no limit.
 * @param options.added How many tools yian adds to its requests, as `load_skill`; default 0.
 * @throws RangeError naming the agent as `checkShownNames` and `checkNamedTools` throw for a group
 *   its grants name, and as `checkSplitGrants` throws.
 * @throws CapabilityFault carrying the `McpSdkMissingError` when the MCP SDK isn't installed.
 * @throws The run's stop reason once it stops; what `steps.record` throws.
 */
export async function bindToolGroups(
  grants: readonly ToolGrant[],
  tools: ToolSet,
  steps: NodeSteps | undefined,
  options: {
    nodeId: string;
    own?: ReadonlySet<string>;
    interrupt?: AbortSignal | undefined;
    labels?: BackgroundLabels | undefined;
    limit?: ToolLimit | null;
    added?: number;
  },
): Promise<BoundGroups> {
  const { servers, signal } = tools;
  const { nodeId, labels, limit = null, added = 0 } = options;
  const offer = recordedOffer(steps?.prior ?? []);
  if (offer !== null) {
    const bound = offeredGroups(offer, tools, current());
    for (const [key, own] of bound.groups) checkShownNames(key, own, nodeId);
    return bound;
  }
  const bound = newBinding(null);
  if (servers === null) return bound;
  const ownNames = options.own ?? new Set<string>();
  const reached = perStartGroups(grants, tools, ownNames);
  checkSplitGrants(grants, reached.groups, tools, nodeId);
  if (reached.groups.length === 0 && reached.sets.length === 0) return bound;
  // The servers the run hasn't listed under their version and filter open together, unless an
  // interrupt is pending already.
  const unread = ({ key, source, left }: PerStartGroup) => left === null && source === "mcp" && servers.listing(key) === null;
  const opened =
    options.interrupt?.aborted === true
      ? null
      : await untilInterrupted(
          Promise.allSettled(reached.groups.map((group) => (unread(group) ? servers.list(group.key, signal) : null))),
          options.interrupt,
        );
  signal?.throwIfAborted();
  const offered: OfferedGroup[] = [];
  // The names the agent's other tools show under, which a set's member leaves to them.
  const others = reached.sets.length === 0 && limit === null ? [] : expandGrants(reached.others, tools.scopes());
  const shown = new Set(others.map(({ visible }) => visible));
  // The tools it offers whatever is left out below: those, yian's, and the ones a grant names.
  let count = added + others.length;
  for (const [index, group] of reached.groups.entries()) {
    const starts = !unread(group) || opened?.[index]?.status === "fulfilled";
    if (group.left === null && starts) count += namedTools(group.grants).size;
  }
  // The names the agent grants or reaches that show tools as `<name>_<tool>`, offered or not. Of its
  // own, only a memory left null has no grant here.
  const names = grants.map(grantName);
  const isGroup = (name: string) => tools.scopes().some((scope) => scope.group(name) !== null);
  const unbound = [...ownNames].filter((name) => !names.includes(name));
  const prefixes = [...names.filter(isGroup), ...unbound, ...reached.groups.map(({ key }) => key)];
  for (const [index, { key, place, source, direct, grants: ofGroup, left }] of reached.groups.entries()) {
    const leaveOut = (reason: LeftOutReason, error: string | null = null) => bound.leftOut.push({ group: key, place, source, reason, error });
    if (left !== null || source === null) {
      leaveOut(left ?? "not_passed");
      continue;
    }
    // Another agent of the run may have recorded the listing while this one waited.
    const reused = servers.listing(key);
    let listing = source === "mcp" ? reused : canonicalListing(servers.hostTools(key).map((tool) => recordedTool(tool, current())));
    if (listing === null) {
      const outcome = opened?.[index];
      if (outcome === undefined) {
        bound.unlisted.add(key);
        continue;
      }
      if (outcome.status === "rejected") {
        if (outcome.reason instanceof McpSdkMissingError) throw new CapabilityFault(outcome.reason);
        leaveOut("didnt_start", outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason));
        continue;
      }
      listing = canonicalListing(outcome.value!.tools, outcome.value!.refused);
    }
    const { digest, tools: specs, refused: dropped } = listing;
    const named = namedTools(ofGroup);
    const whole = ofGroup.some(({ kind }) => kind === "name");
    const granted = whole ? new Set([...named, ...specs.map(({ name }) => name)]) : named;
    if (direct) {
      checkShownNames(key, specs, nodeId);
      checkNamedTools(key, specs, nodeId, granted, labels);
      checkNotRefused(key, listing, nodeId, granted, servers);
    }
    const refused = direct ? null : refusedNames(key, specs, shown, prefixes, labels);
    const more = granted.size - named.size;
    const tooMany = refused === null && limit !== null && more > 0 && count + more > limit.most;
    const out = refused !== null || (tooMany && named.size === 0);
    const held = servers.listed(key, source, digest) !== null;
    // A server's listing is kept though it is left out, so it isn't opened again; an array is read at each start.
    if (source === "mcp" ? reused === null : !out && !held) {
      // A new version or filter that lists the same tools records them once.
      const step: ToolListing = {
        ...servers.reuseKey(key),
        source,
        digest,
        tools: held ? null : specs,
        ...(held || dropped.length === 0 ? {} : { refused: dropped }),
      };
      steps?.record({ kind: TOOLS_LISTED_STEP, ...step } as unknown as ValueRecord);
      servers.noteListing(step);
    }
    if (refused !== null) leaveOut(refused);
    else if (tooMany) leaveOut("too_many_tools", `its ${more} tools, added to the agent's ${count}, are more than ${limit.whose}`);
    else count += more;
    if (out) continue;
    for (const name of tooMany ? named : granted) shown.add(visibleToolName(key, name));
    offered.push({ group: key, place, source, digest });
    if (dropped.length > 0) bound.refused.set(key, dropped);
    addGroup(bound, key, source, source === "mcp" ? servers.tools(key, specs, { place, signal, hostFault }) : servers.hostTools(key));
  }
  const past = new Set(bound.leftOut.filter(({ reason }) => reason === "too_many_tools").map(({ group }) => group));
  for (const set of reached.sets) {
    const members = servers.members(set).filter(({ key, holder }) => holder && bound.groups.has(key) && !past.has(key));
    bound.sets.set(set, members.map(({ key }) => key));
  }
  // An interrupt the agent honors before any model call leaves the invocation fresh.
  if (bound.unlisted.size === 0) {
    const offer: ToolOffer = { sets: Object.fromEntries(bound.sets), groups: offered, left_out: bound.leftOut };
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

/** Why a tool shown as `visible` can't sign its background calls, or `null` when it can, or moves none. */
function labelRefusal(visible: string, background: RecordedTool["background"], labels: BackgroundLabels | undefined): string | null {
  return labels === undefined || background === null ? null : toolLabelRefusal(background.label ?? visible, visible, labels);
}

/**
 * Why a tool set's member `key` can't be offered for what its tools `specs` would show under: a
 * name yian reserves, one a model can't call (of an array, or for `key` itself: a server's listing
 * has dropped the others, `RunServers.list`), one in `shown`, which another of the agent's tools
 * has, one that two of them share, or one under a longer name of `prefixes`, as `git`'s `hub_search`
 * is under `git_hub`: were that group left out, `git` would answer for it; or for a label its
 * background calls can't sign. `null` when it can.
 */
function refusedNames(
  key: string,
  specs: readonly RecordedTool[],
  shown: ReadonlySet<string>,
  prefixes: readonly string[],
  labels: BackgroundLabels | undefined,
): LeftOutReason | null {
  const taken = new Set(shown);
  const longer = prefixes.filter((prefix) => prefix.startsWith(`${key}_`));
  for (const { name, background } of specs) {
    const visible = visibleToolName(key, name);
    if (reservedShownError("tool", key, name) !== null) return "reserved_name";
    if (!isCallableName(visible)) return "bad_name";
    if (taken.has(visible) || longer.some((prefix) => visible.startsWith(`${prefix}_`))) return "name_clash";
    if (labelRefusal(visible, background, labels) !== null) return "refused_label";
    taken.add(visible);
  }
  return null;
}

/**
 * Refuse a group's tool a model would see under a name yian reserves, as a built-in would take
 * its calls.
 *
 * @throws RangeError naming the agent, the group and the tool.
 */
function checkShownNames(key: string, specs: readonly { readonly name: string }[], nodeId: string): void {
  for (const { name } of specs) {
    const reserved = reservedShownError("tool", key, name);
    if (reserved !== null) throw new YianRangeError(`agent node ${reprText(nodeId)}: ${reserved}`);
  }
}

/**
 * Refuse a group an agent's grants name that holds two tools of one name, as an array may, or a
 * tool in `granted` whose background calls would sign with a label the run refuses, as run start
 * refuses one of the run's own (`checkBackgroundLabels`).
 *
 * @throws RangeError naming the agent and the tool.
 */
function checkNamedTools(
  key: string,
  specs: readonly RecordedTool[],
  nodeId: string,
  granted: ReadonlySet<string>,
  labels: BackgroundLabels | undefined,
): void {
  const names = new Set<string>();
  for (const { name, background } of specs) {
    const twice = names.has(name) ? `tool group ${reprText(key)} holds two tools named ${reprText(name)}` : null;
    const why = twice ?? (granted.has(name) ? labelRefusal(visibleToolName(key, name), background, labels) : null);
    if (why !== null) throw new YianRangeError(`agent node ${reprText(nodeId)}: ${why}`);
    names.add(name);
  }
}

/**
 * Refuse a tool in `granted` that the server `key` lists and no model can be offered.
 *
 * @throws RangeError naming the agent and the tool; its message alone says why.
 */
function checkNotRefused(key: string, { tools, refused }: ListedTools, nodeId: string, granted: ReadonlySet<string>, servers: RunServers): void {
  if (refused.length === 0) return;
  const offered = new Set(tools.map(({ name }) => name));
  const lost = new Set([...granted].filter((name) => !offered.has(name)).map((name) => servers.refusedName(key, name)));
  const named = refused.find(({ tool }) => lost.has(tool));
  if (named === undefined) return;
  const text = `agent node ${reprText(nodeId)} grants the tool ${reprText(named.tool)} of ${groupText("mcp", key)}, which can't be offered to a model`;
  throw withModelText(new YianRangeError(`${text}: ${named.error}`), text);
}
