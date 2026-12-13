/**
 * The tool groups an AGENT binds when it starts: the MCP servers its grants name that its run opens
 * on first use or holds in a tool set (`RunServers`). A fresh invocation takes each one's listing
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
import { grantName, nodeScopeKey, type ToolGrant } from "../../tools/grants.ts";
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

/**
 * The groups `grants` name that the run resolves at each agent start (`ToolSet.perStart`), once
 * each, in grant order, with whether this call passes each.
 */
function perStartGroups(grants: readonly ToolGrant[], tools: ToolSet): Map<string, "passed" | "absent"> {
  const named = new Map<string, "passed" | "absent">();
  for (const grant of grants) {
    const name = grantName(grant);
    const now = tools.perStart(name, grant.kind === "name");
    if (now !== null) named.set(name, now);
  }
  return named;
}

/** The offer an invocation's steps record, or `null` for a fresh invocation. */
export function recordedOffer(steps: readonly Readonly<Record<string, unknown>>[]): ToolOffer | null {
  const step = steps.find((each) => each["kind"] === TOOLS_OFFERED_STEP);
  return step === undefined ? null : (step as unknown as ToolOffer);
}

/**
 * `grants` without those naming a group left out or left unlisted. A grant names its key's holder,
 * which may be another group than one left out under the key at another place: so it stays when the
 * key is offered, and when the one left out was so for its names, as only a tool set's member is
 * that no grant names (`checkShownNames` fails the start for one a grant names).
 */
export function offeredGrants(
  grants: readonly ToolGrant[],
  bound: Pick<BoundGroups, "leftOut" | "unlisted"> & { readonly groups: { has(key: string): boolean } },
): ToolGrant[] {
  const dropped = new Set(bound.unlisted);
  for (const { group, reason } of bound.leftOut) {
    if ((reason === "didnt_start" || reason === "not_passed") && !bound.groups.has(group)) dropped.add(group);
  }
  return grants.filter((grant) => !dropped.has(grantName(grant)));
}

/**
 * `prompt` followed by a paragraph for each group `leftOut` holds, in yian's words only: its tools
 * aren't offered, and why in short. The rest of why stays in the step, for the host.
 */
export function offerNotes(prompt: string, leftOut: readonly LeftOutGroup[]): string {
  const notes = leftOut.map(({ group, source, reason }) => {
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
 * Refuse grants whose bare name reaches a static group's tool while another names the group
 * `named` holds of that key: the group, bound first, would answer the bare name with its whole
 * listing. Run start refuses a flow that says so (`checkSplitNames`).
 *
 * @throws RangeError naming the agent, the group and the tool.
 */
function checkSplitGrants(
  grants: readonly ToolGrant[],
  named: ReadonlyMap<string, unknown>,
  tools: ToolSet,
  nodeId: string,
): void {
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
 * Bind the groups `grants` name of the run's servers, top-level or in a tool set, and return their
 * tools. An invocation in progress keeps its recorded offer, and nothing opens: a tool of a server
 * the call doesn't pass, or passes at another place or with a filter that drops it, is offered as
 * before, but `unavailable`. A fresh one takes, for each server in grant order, the listing the run
 * recorded under the server's version and filter, or else opens the server now, together with the
 * others, and records its listing (`tools_listed`), or, when it doesn't start, leaves it out (naming
 * it by its key), as it does one the call doesn't pass; then records its offer (`tools_offered`),
 * unless it names no server. A server whose open failed earlier in the segment isn't started again:
 * the start reads that failure. A host interrupt ends the wait: the servers not listed yet are left
 * unlisted, and nothing more is recorded.
 *
 * @param grants The agent's grants of host tools and groups (`Node.grantedTools`).
 * @param tools The run's tool set, bound to the run; its servers are those it holds.
 * @param steps This invocation's steps; absent, nothing is read back or recorded.
 * @param options.nodeId The agent, which a refusal names.
 * @param options.interrupt The agent's steer inbox's interrupt, when it reads one.
 * @throws RangeError naming the agent when a server's tool would show under a name yian reserves, or
 *   as `checkSplitGrants` throws.
 * @throws CapabilityFault carrying the `McpSdkMissingError` when the MCP SDK isn't installed, or
 *   carrying a RangeError when the invocation was offered an array of the host's tools, which only
 *   a later version binds.
 * @throws The run's stop reason once it stops; what `steps.record` throws.
 */
export async function bindToolGroups(
  grants: readonly ToolGrant[],
  tools: ToolSet | null,
  steps: NodeSteps | undefined,
  options: { nodeId: string; interrupt?: AbortSignal | undefined },
): Promise<BoundGroups> {
  const groups = new Map<string, readonly FunctionTool[]>();
  const sources = new Map<string, ToolSource>();
  const unavailable = new Map<string, string>();
  const unlisted = new Set<string>();
  const servers = tools?.servers ?? null;
  const offer = recordedOffer(steps?.prior ?? []);
  const leftOut: LeftOutGroup[] = [...(offer?.left_out ?? [])];
  const bound = { groups, sources, unavailable, leftOut, unlisted };
  // A missing SDK found by a call's open is the host's setup, which rejects the run.
  const hostFault = (error: unknown) => (error instanceof McpSdkMissingError ? new CapabilityFault(error) : error);
  const offerGroup = (key: string, place: string | null, specs: readonly RecordedTool[]) => {
    const own = servers!.tools(key, specs, { place, signal: tools!.signal, hostFault });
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
  const signal = tools!.signal;
  const groupsNamed = perStartGroups(grants, tools!);
  checkSplitGrants(grants, groupsNamed, tools!, options.nodeId);
  const named = [...groupsNamed];
  if (named.length === 0) return bound;
  // The servers the run hasn't listed under their version and filter open together, unless an
  // interrupt is pending already.
  const opened =
    options.interrupt?.aborted === true
      ? null
      : await untilInterrupted(
          Promise.allSettled(
            named.map(([key, now]) => (now === "passed" && servers.listing(key) === null ? servers.list(key, signal) : null)),
          ),
          options.interrupt,
        );
  signal?.throwIfAborted();
  const offered: OfferedGroup[] = [];
  for (const [index, [key, now]] of named.entries()) {
    const place = servers.place(key) ?? null;
    if (now === "absent") {
      leftOut.push({ group: key, place, source: servers.listedSource(key), reason: "not_passed", error: null });
      continue;
    }
    // Another agent of the run may have recorded the listing while this one waited.
    let listing = servers.listing(key);
    if (listing === null) {
      const outcome = opened?.[index];
      if (outcome === undefined) {
        unlisted.add(key);
        continue;
      }
      if (outcome.status === "rejected") {
        if (outcome.reason instanceof McpSdkMissingError) throw new CapabilityFault(outcome.reason);
        const error = outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason);
        leftOut.push({ group: key, place, source: "mcp", reason: "didnt_start", error });
        continue;
      }
      listing = canonicalListing(outcome.value!);
      checkShownNames(key, listing.tools, options.nodeId);
      const step: ToolListing = {
        ...servers.reuseKey(key),
        source: "mcp",
        digest: listing.digest,
        // A new version or filter that lists the same tools records them once.
        tools: servers.listed(key, "mcp", listing.digest) === null ? listing.tools : null,
      };
      steps?.record({ kind: TOOLS_LISTED_STEP, ...step } as unknown as ValueRecord);
      servers.noteListing(step);
    } else {
      checkShownNames(key, listing.tools, options.nodeId);
    }
    offered.push({ group: key, place, source: "mcp", digest: listing.digest });
    offerGroup(key, place, listing.tools);
  }
  // An interrupt the agent honors before any model call leaves the invocation fresh.
  if (unlisted.size === 0) {
    const offer: ToolOffer = { sets: {}, groups: offered, left_out: leftOut };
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
