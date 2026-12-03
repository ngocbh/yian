/**
 * An AGENT's tools of the MCP servers its run opens on first use (`RunServers`). When the agent
 * starts, it lists each one its grants name, unless the run recorded that server's tools already;
 * a server that doesn't start is left out, and a line of the system prompt says why.
 *
 * Two steps record this. `mcp_tools` holds a server's tools, the first time the run lists it; the
 * reducer keeps them for the rest of the run. `mcp_unavailable` holds why a server didn't start for
 * this invocation. A later start of the invocation, and a rebuilt request, read both back.
 *
 * Knows about: diagnostics, nodes/contracts, tools (the run's servers, grants and sources) and
 * typesys.
 */

import { reprText } from "../../diagnostics.ts";
import type { FunctionTool } from "../../tools/function_tools.ts";
import type { ToolSource } from "../../tools/gate.ts";
import { nodeScopeKey, type ToolGrant } from "../../tools/grants.ts";
import type { ServerToolSpec } from "../../tools/mcp.ts";
import type { ToolSet } from "../../tools/registry.ts";
import type { NodeSteps } from "../contracts.ts";

/** The step that records a server's tools, the first time a run lists it. */
export const TOOLS_STEP = "mcp_tools";

/** The step that records why a server didn't start for an invocation. */
export const UNAVAILABLE_STEP = "mcp_unavailable";

/** An invocation's tools of the run's servers: each server's tools by key, their sources, and the servers left out. */
export interface ServerTools {
  readonly groups: ReadonlyMap<string, readonly FunctionTool[]>;
  readonly sources: ReadonlyMap<string, ToolSource>;
  /** Why each server that didn't start was left out, by key, in step order. */
  readonly unavailable: ReadonlyMap<string, string>;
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
  const found = steps.filter((step) => step["kind"] === UNAVAILABLE_STEP);
  return new Map(found.map((step) => [step["server"] as string, step["error"] as string]));
}

/** `grants` without those naming a server in `unavailable`. */
export function withoutServers(grants: readonly ToolGrant[], unavailable: ReadonlyMap<string, unknown>): ToolGrant[] {
  return grants.filter((grant) => !unavailable.has(grant.kind === "group" ? grant.group : grant.name));
}

/** `prompt` followed by a paragraph for each server in `unavailable`: its tools aren't offered, and why. */
export function withServerNotes(prompt: string, unavailable: ReadonlyMap<string, string>): string {
  const notes = [...unavailable].map(([server, why]) => `The tools of MCP server ${reprText(server)} aren't offered: ${why}`);
  return [prompt, ...notes].join("\n\n");
}

/**
 * List the run's servers that `grants` name and return their tools: a server this invocation
 * recorded as unavailable stays so; else the tools the run recorded of it are taken without
 * opening it; else it opens now, together with the others, and its tools are recorded
 * (`mcp_tools`), or, when it doesn't start, why (`mcp_unavailable`), in grant order.
 *
 * @param tools The run's tool set, bound to the run; its servers are those it holds.
 * @param steps This invocation's steps; absent, nothing is read back or recorded.
 * @throws The run's stop reason once it stops; what `steps.record` throws.
 */
export async function listServers(
  grants: readonly ToolGrant[],
  tools: ToolSet | null,
  steps: NodeSteps | undefined,
): Promise<ServerTools> {
  const unavailable = unavailableServers(steps?.prior ?? []);
  const groups = new Map<string, readonly FunctionTool[]>();
  const sources = new Map<string, ToolSource>();
  const servers = tools?.servers ?? null;
  if (servers === null) return { groups, sources, unavailable };
  const signal = tools!.signal;
  const keys = grantedServers(grants, (name) => servers.has(name) && !unavailable.has(name));
  // The servers the run hasn't listed yet open together.
  const opened = await Promise.allSettled(keys.map((key) => (servers.listed(key) === null ? servers.list(key, signal) : null)));
  signal?.throwIfAborted();
  for (const [index, key] of keys.entries()) {
    // Another agent of the run may have recorded the tools while this one waited.
    let specs = servers.listed(key);
    if (specs === null) {
      const outcome = opened[index]!;
      if (outcome.status === "rejected") {
        const why = outcome.reason instanceof Error ? outcome.reason.message : String(outcome.reason);
        steps?.record({ kind: UNAVAILABLE_STEP, server: key, error: why });
        unavailable.set(key, why);
        continue;
      }
      specs = outcome.value!;
      const recorded = specs.map(({ name, description, parameters }) => ({ name, description, parameters }));
      steps?.record({ kind: TOOLS_STEP, server: key, tools: recorded });
      servers.noteListed(key, specs);
    }
    const own = servers.tools(key, specs, signal);
    groups.set(key, own);
    for (const { name } of own) sources.set(nodeScopeKey(key, name), { kind: "mcp", server: key, tool: name });
  }
  return { groups, sources, unavailable };
}
