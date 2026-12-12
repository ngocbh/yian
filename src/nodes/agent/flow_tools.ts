/**
 * Flow tools: the `defs:` entries, `uses:` aliases and library defs an AGENT grants as tools.
 *
 * Compose bakes each granted flow onto the agent, with the description and argument schema the
 * model sees for it, as a CALL bakes its child. In the tool loop each is a local tool whose call
 * records a `pending` step holding its arguments (`flowCall`), so the run grows the flow's scope
 * and answers the call with the flow's output (`flowResultText`). Arguments that hold a message
 * only a host signs (`signedMessageAt`) or only a run makes (`forgedMessageAt`) are refused.
 *
 * Knows about: defaults, diagnostics, tools (the function tool, its errors, the node scope, tool
 * sources), typesys, and the peer AGENT modules `messages` and `results`.
 */

import { current } from "../../defaults.ts";
import { type Failure, reprText } from "../../diagnostics.ts";
import { ReportedToolError } from "../../tools/errors.ts";
import { FunctionTool } from "../../tools/function_tools.ts";
import type { ToolSource } from "../../tools/gate.ts";
import { nodeScopeKey, type SourcedNodeScope, visibleToolName } from "../../tools/grants.ts";
import { YianRangeError, YianTypeError } from "../../typesys/errors.ts";
import type { JsonObject } from "../../typesys/json.ts";
import { cutText, fromHost, isRecord, renderValuePath, type ValueRecord } from "../../typesys/values.ts";
import { FORGED_MESSAGE, forgedMessageAt, SIGNED_MESSAGE, signedMessageAt } from "./messages.ts";
import { toolText } from "./results.ts";

/** The brand a flow call's marker carries. */
const FLOW_CALL: unique symbol = Symbol("yian.flowCall") as never;

/** What a flow tool's call returns to its loop: the checked arguments the flow's scope starts with. */
export interface FlowCall {
  readonly [FLOW_CALL]: true;
  /** The arguments as yian values, as a flow's own inputs are taken: a whole number is an int. */
  readonly arguments: ValueRecord;
}

/** Whether `value` is a flow call's marker. */
export function isFlowCall(value: unknown): value is FlowCall {
  return typeof value === "object" && value !== null && (value as Record<symbol, unknown>)[FLOW_CALL] === true;
}

/**
 * Return flow tool `tool` as a local tool named `name`: it takes the flow's description and schema,
 * and a call returns its arguments as a `FlowCall`. A call does nothing but record them, so a
 * resume that finds it cut off sends it again (`resumable`). Arguments that hold a message only a
 * host signs, one with an author or an action part, or one only a run makes, an assistant, tool or
 * system turn or a tool call or tool result part, are the call's error, which the model reads: the
 * flow's agents would read it as another user's turn or as their own.
 */
export function flowToolFunction({ description, parameters }: FlowTool, name: string): FunctionTool {
  return new FunctionTool({
    name,
    description,
    parametersJsonSchema: parameters,
    // A tool gets its arguments in host form, where an int is a JS number; taken back as yian
    // values, the model's whole number fits an `int` input, as it does for a flow's own inputs.
    execute: (args): FlowCall => {
      const values = fromHost(args, `flow ${reprText(name)} arguments`) as ValueRecord;
      // Each argument on its own, read as deep as the run takes it: the record of them is no message.
      // A signed message first, as `signInputs` refuses it.
      for (const [walk, why] of [[signedMessageAt, SIGNED_MESSAGE], [forgedMessageAt, FORGED_MESSAGE]] as const) {
        for (const [key, value] of Object.entries(values)) {
          const at = walk(value, current().maxValueNesting, [key]);
          if (at !== null) throw new ReportedToolError(`${why} (at ${renderValuePath(at)})`);
        }
      }
      return Object.freeze({ [FLOW_CALL]: true as const, arguments: values });
    },
    resumable: true,
  });
}

/**
 * Return `tools` as a node scope holds them, each entry built by `make` under the name the scope
 * knows it by: a library's defs as a group under its alias, each by its def's name, so the model
 * sees `<alias>_<def>`; every other flow as a top-level tool by its name. Each entry's source is
 * its flow, by that name, and the library's alias (`null` for a flow of the file).
 */
export function flowToolScope<T extends { readonly name: string }>(
  tools: readonly FlowTool[],
  make: (tool: FlowTool, name: string) => T,
): SourcedNodeScope<T> {
  const groups = new Map<string, T[]>();
  const top: T[] = [];
  const sources = new Map<string, ToolSource>();
  for (const tool of tools) {
    if (tool.library === null) {
      top.push(make(tool, tool.name));
      sources.set(nodeScopeKey(null, tool.name), { kind: "flow", flow: tool.name, library: null });
      continue;
    }
    const { alias, def } = tool.library;
    groups.set(alias, [...(groups.get(alias) ?? []), make(tool, def)]);
    sources.set(nodeScopeKey(alias, def), { kind: "flow", flow: def, library: alias });
  }
  return { groups, tools: top, sources };
}

/**
 * Return the error text the model reads for flow tool `name`'s call that failed: the node of the
 * flow that failed (its id inside the call's `scope`), the failure's code and its model text, else
 * its message; for a call whose scope couldn't grow, why it didn't start.
 */
export function flowFailureText(name: string, scope: string | null, failure: Failure): string {
  const prefix = scope === null ? null : `${scope}/`;
  const node = failure.nodeId;
  const text = failure.modelText ?? failure.message;
  if (prefix === null || node === null || !node.startsWith(prefix)) {
    return `Flow ${name} didn't start (${failure.code}): ${text}`;
  }
  return `Flow ${name} failed at node ${node.slice(prefix.length)} (${failure.code}): ${text}`;
}

/**
 * Return the text the model reads for flow tool `name`'s output: text as itself, any other value
 * as its JSON (`toolText`), cut to its first `maxChars` characters (`cutText`) with a note that the
 * run log holds all of it.
 *
 * @throws TypeCheckError when the output is not a yian value.
 */
export function flowResultText(name: string, output: unknown, maxChars: number): string {
  const text = toolText(name, output);
  const cut = cutText(text, maxChars);
  return cut === text ? text : `${cut}; the run log holds the whole output`;
}

/** One flow an AGENT grants as a tool. Frozen. */
export interface FlowTool {
  /**
   * The name the model sees: the `defs:` entry or `uses:` alias granted, or `<alias>_<def>` for a
   * library's def.
   */
  readonly name: string;
  /** The flow's `description:`, which the model reads to choose the tool. */
  readonly description: string;
  /** The JSON Schema of the tool's arguments, one property per input of the flow. */
  readonly parameters: JsonObject;
  /** The baked compiled flow, as a CALL's `child` holds one. */
  readonly child: unknown;
  /** The library def this tool runs, granted through the library's alias; `null` for a flow. */
  readonly library: { readonly alias: string; readonly def: string } | null;
}

/**
 * Return a frozen copy of `tools`, checked.
 *
 * @throws TypeError when an entry isn't a record with a non-empty `name`, a non-empty
 *   `description`, an object `parameters`, a `child` and a `library` that is `null` or a non-empty
 *   `alias` and `def` the tool is named `<alias>_<def>` by.
 * @throws RangeError when two entries share a name.
 */
export function checkedFlowTools(nodeId: string, tools: readonly FlowTool[]): readonly FlowTool[] {
  const names = new Set<string>();
  const checked = tools.map((tool) => {
    const { name, description, parameters, child, library = null } = isRecord(tool) ? tool : ({} as Partial<FlowTool>);
    if (typeof name !== "string" || name === "" || typeof description !== "string" || description === "") {
      throw new YianTypeError(`AGENT node ${reprText(nodeId)}: a flow tool needs a name and a description`);
    }
    if (!isRecord(parameters) || child === undefined || child === null) {
      throw new YianTypeError(`AGENT node ${reprText(nodeId)}: flow tool ${reprText(name)} needs its parameters and flow`);
    }
    if (library !== null) {
      const { alias, def } = isRecord(library) ? library : ({} as Record<string, unknown>);
      if (typeof alias !== "string" || alias === "" || typeof def !== "string" || def === "" || name !== visibleToolName(alias, def)) {
        throw new YianTypeError(`AGENT node ${reprText(nodeId)}: flow tool ${reprText(name)} needs a library alias and def it is named by`);
      }
    }
    if (names.has(name)) throw new YianRangeError(`AGENT node ${reprText(nodeId)} grants flow ${reprText(name)} twice`);
    names.add(name);
    const def = library === null ? null : Object.freeze({ alias: library.alias, def: library.def });
    return Object.freeze({ name, description, parameters, child, library: def });
  });
  return Object.freeze(checked);
}
