/**
 * An AGENT's tools of the MCP servers its run opens on first use (`RunServers`). When the agent
 * starts, it lists each one its grants name, unless the run recorded that server's tools already;
 * a server that doesn't start is left out, and a line of the system prompt says so.
 *
 * Two steps record this (`MCP_TOOLS_STEP`, `MCP_UNAVAILABLE_STEP`). `mcp_tools` holds a server's
 * tools, the first time the run lists it; the reducer keeps them for the rest of the run.
 * `mcp_unavailable` holds why a server didn't start for this invocation, for the host: the model
 * reads only that it didn't. A later start of the invocation, and a rebuilt request, read both back.
 *
 * Knows about: diagnostics, nodes/base, nodes/contracts, tools (the run's servers, grants, sources
 * and reserved names) and typesys.
 */

import { reprText } from "../../diagnostics.ts";
import type { FunctionTool } from "../../tools/function_tools.ts";
import type { ToolSource } from "../../tools/gate.ts";
import { nodeScopeKey, type ToolGrant } from "../../tools/grants.ts";
import { McpSdkMissingError, type ServerToolSpec } from "../../tools/mcp.ts";
import { reservedShownError, type ToolSet } from "../../tools/registry.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import { CapabilityFault } from "../base.ts";
import { MCP_TOOLS_STEP, MCP_UNAVAILABLE_STEP, type NodeSteps } from "../contracts.ts";

/** An invocation's tools of the run's servers: each server's tools by key, their sources, and the servers left out. */
export interface ServerTools {
  readonly groups: ReadonlyMap<string, readonly FunctionTool[]>;
  readonly sources: ReadonlyMap<string, ToolSource>;
  /** Why each server that didn't start was left out, by key, in step order. */
  readonly unavailable: ReadonlyMap<string, string>;
  /** The servers an interrupt left unlisted, which the agent honors before any model call. */
  readonly unlisted: ReadonlySet<string>;
}

/** The names `grants` give that `isServer` takes, once each, in grant order: a group grant's group, or a name. */
export function grantedServers(grants: readonly ToolGrant[], isServer: (name: string) => boolean): string[] {
  const named: string[] = [];
  for (const grant of grants) {
    const name = grant.kind === "group" ? grant.group : grant.name;
    if (isServer(name) && !named.includes(name)) named.push(name);
  }
  return named;
}

/** The servers an invocation's steps record as unavailable, each with why, in step order. */
export function unavailableServers(steps: readonly Readonly<Record<string, unknown>>[]): Map<string, string> {
  const found = steps.filter((step) => step["kind"] === MCP_UNAVAILABLE_STEP);
  return new Map(found.map((step) => [step["server"] as string, step["error"] as string]));
}

/** `grants` without those naming a server in `servers`. */
export function withoutServers(grants: readonly ToolGrant[], servers: { has(key: string): boolean }): ToolGrant[] {
  return grants.filter((grant) => !servers.has(grant.kind === "group" ? grant.group : grant.name));
}

/**
 * `prompt` followed by a paragraph for each server in `unavailable`, in yian's words only: its
 * tools aren't offered as it didn't start. Why stays in the step, for the host.
 */
export function withServerNotes(prompt: string, unavailable: ReadonlyMap<string, string>): string {
  const notes = [...unavailable.keys()].map((server) => `The tools of MCP server ${reprText(server)} aren't offered: it didn't start.`);
  return [prompt, ...notes].join("\n\n");
}

/**
 * List the run's servers that `grants` name and return their tools: a server this invocation
 * recorded as unavailable stays so; else the tools the run recorded of it are taken without
 * opening it; else it opens now, together with the others, and its tools are recorded
 * (`mcp_tools`), or, when it doesn't start, why (`mcp_unavailable`, naming the server by its key),
 * in grant order. A server whose open failed earlier in the segment isn't started again: the
 * start reads that failure. A host interrupt ends the wait: the servers not listed yet are left
 * unlisted, and nothing is recorded of them.
 *
 * @param tools The run's tool set, bound to the run; its servers are those it holds.
 * @param steps This invocation's steps; absent, nothing is read back or recorded.
 * @param options.nodeId The agent, which a refusal names.
 * @param options.interrupt The agent's steer inbox's interrupt, when it reads one.
 * @throws RangeError naming the agent when a server's tool would show under a name yian reserves.
 * @throws CapabilityFault carrying the `McpSdkMissingError` when the MCP SDK isn't installed.
 * @throws The run's stop reason once it stops; what `steps.record` throws.
 */
export async function listServers(
  grants: readonly ToolGrant[],
  tools: ToolSet | null,
  steps: NodeSteps | undefined,
  options: { nodeId: string; interrupt?: AbortSignal | undefined },
): Promise<ServerTools> {
  const unavailable = unavailableServers(steps?.prior ?? []);
  const groups = new Map<string, readonly FunctionTool[]>();
  const sources = new Map<string, ToolSource>();
  const unlisted = new Set<string>();
  const servers = tools?.servers ?? null;
  if (servers === null) return { groups, sources, unavailable, unlisted };
  const signal = tools!.signal;
  const keys = grantedServers(grants, (name) => servers.has(name) && !unavailable.has(name));
  // The servers the run hasn't listed yet open together, unless an interrupt is pending already.
  const opened =
    options.interrupt?.aborted === true
      ? null
      : await untilInterrupted(
          Promise.allSettled(keys.map((key) => (servers.listed(key) === null ? servers.list(key, signal) : null))),
          options.interrupt,
        );
  signal?.throwIfAborted();
  for (const [index, key] of keys.entries()) {
    // Another agent of the run may have recorded the tools while this one waited.
    let specs = servers.listed(key);
    if (specs === null) {
      const outcome = opened?.[index];
      if (outcome === undefined) {
        unlisted.add(key);
        continue;
      }
      if (outcome.status === "rejected") {
        if (outcome.reason instanceof McpSdkMissingError) throw new CapabilityFault(outcome.reason);
        const why = outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason);
        steps?.record({ kind: MCP_UNAVAILABLE_STEP, server: key, error: why });
        unavailable.set(key, why);
        continue;
      }
      specs = outcome.value!;
      checkShownNames(key, specs, options.nodeId);
      const recorded = specs.map(({ name, description, parameters }) => ({ name, description, parameters }));
      steps?.record({ kind: MCP_TOOLS_STEP, server: key, tools: recorded });
      servers.noteListed(key, specs);
    } else {
      checkShownNames(key, specs, options.nodeId);
    }
    // A missing SDK found by a call's open is the host's setup, which rejects the run.
    const own = servers.tools(key, specs, signal, (error) => (error instanceof McpSdkMissingError ? new CapabilityFault(error) : error));
    groups.set(key, own);
    for (const { name } of own) sources.set(nodeScopeKey(key, name), { kind: "mcp", server: key, tool: name });
  }
  return { groups, sources, unavailable, unlisted };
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
function checkShownNames(key: string, specs: readonly ServerToolSpec[], nodeId: string): void {
  for (const { name } of specs) {
    const reserved = reservedShownError("tool", key, name);
    if (reserved !== null) throw new YianRangeError(`agent node ${reprText(nodeId)}: ${reserved}`);
  }
}
