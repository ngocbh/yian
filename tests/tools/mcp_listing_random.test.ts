/**
 * Random `tools/list` replies of one server of a tool set, malformed ones too: whatever its names,
 * descriptions, schemas and other fields hold, the run succeeds, the agent keeps the server's good
 * tool and the set's other server, and the log reads back.
 */

import { afterAll, afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { leftOutServers } from "../../src/cli/mcp_config.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { Message, Response, TextPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { advance, agentCall, agentCalls, runFlow } from "../../src/run.ts";
import { NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import { mcpServer, type ToolListing } from "../../src/tools/mcp.ts";
import { toolGroups } from "../../src/tools/registry.ts";
import { hostEnv, namedOptions, strayProcesses } from "../helpers/mcp_helpers.ts";

/** How many listings the test runs. */
const RUNS = 80;
const SECRET = "ENVSECRET-abcdef123456";
const [HIGH, LOW] = ["\ud83d", "\ude00"];

let dir: string;
let files = 0;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-mcp-random-"));
});

afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

/** A number from 0 to 1, the same ones in each run of the test (mulberry32). */
let seed = 11;
function random(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)]!;

const TEXTS = [
  "a", "ok", "a b", "", "a.b", "😀", HIGH!, LOW!, "x\ud800y", " ", "\u001b[31m", "‮", "\u0000", "__proto__", "constructor",
  SECRET, `${SECRET}${HIGH}`, "😀".repeat(8200), `x${"😀".repeat(9000)}`, "n".repeat(17_000), "'\"\\", "MCP server 'other'",
];
const KEYS = [
  "type", "properties", "items", "$ref", "$id", "$anchor", "$defs", "anyOf", "required", "enum", "pattern", "maximum", "default", "const",
  "description", "$schema", "additionalProperties", "minLength", "dependencies",
];

function randomValue(depth: number): unknown {
  const roll = random();
  if (depth > 0 && roll < 0.4) return randomSchema(depth - 1);
  if (depth > 0 && roll < 0.5) return [randomSchema(depth - 1)];
  if (depth > 0 && roll < 0.65) return { [pick(TEXTS)]: randomSchema(depth - 1) };
  return pick<unknown>([true, null, 0, -0.0, 1.5, 1e300, "string", "object", "#", "#/properties/a", ...TEXTS, [], ["a"]]);
}

function randomSchema(depth: number): Record<string, unknown> {
  return Object.fromEntries(Array.from({ length: Math.floor(random() * 4) }, () => [pick(KEYS), randomValue(depth)]));
}

/** A schema deeper than yian reads, whose refusal shows the way to it. */
function tooDeep(): unknown {
  let schema: unknown = { type: "string" };
  for (let depth = 0; depth < 105; depth++) schema = { [pick(["not", "items"])]: schema };
  return schema;
}

const FIELDS = ["name", "title", "description", "inputSchema", "outputSchema", "annotations", "_meta"];

/**
 * A listed tool: an object's schema whose `properties` is an object and `required` a list of names, but
 * for a field in ten, which holds anything, as one entry in ten does.
 */
function randomTool(): unknown {
  if (random() < 0.1) return randomValue(1);
  const { properties, required, ...rest } = random() < 0.5 ? randomSchema(2) : {};
  const inputSchema: Record<string, unknown> = { ...rest, type: "object" };
  if (random() < 0.5) inputSchema["properties"] = { [pick(TEXTS)]: random() < 0.3 ? tooDeep() : randomSchema(2) };
  else if (typeof properties === "object" && properties !== null && !Array.isArray(properties)) inputSchema["properties"] = properties;
  if (Array.isArray(required) && required.every((name) => typeof name === "string")) inputSchema["required"] = required;
  const tool = { name: pick(TEXTS), ...(random() < 0.5 ? { description: pick(TEXTS) } : {}), inputSchema };
  return { ...tool, ...Object.fromEntries(FIELDS.flatMap((field) => (random() < 0.1 ? [[field, randomValue(2)]] : []))) };
}

/** An unopened server that lists `tools`. */
function listing(label: string, tools: readonly unknown[]) {
  const file = join(dir, `listing-${(files += 1)}`);
  writeFileSync(file, JSON.stringify({ "tools/list": `"result":${JSON.stringify({ tools })}` }));
  return mcpServer({ ...namedOptions("--replies", file), label, env: { TOKEN: SECRET } });
}

const object = (name: string) => ({ name, inputSchema: { type: "object" } });

test("a server's listing never fails the run, its set or the log, whatever it holds", async () => {
  const flow = await loadFlow(`
id: random
name: random
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [mcp]}
output: \${worker.output}
`);
  let refusals = 0;
  for (let run = 0; run < RUNS; run++) {
    const listed = [object("fine"), ...Array.from({ length: 1 + Math.floor(random() * 4) }, randomTool)];
    const shown = `listing ${run}: ${JSON.stringify(listed).slice(0, 500)}`;
    const tools = () => ({ mcp: toolGroups({ evil: listing("evil", listed), other: listing("other", [object("ok")]) }) });
    const log = join(dir, `run-${run}.jsonl`);
    const env = hostEnv(dir);
    const model = new ScriptedModel([new Response({ message: new Message({ role: "assistant", parts: [new TextPart("done")] }), finishReason: "stop" })]);
    const models = { env, createModel: () => model };
    const said: string[] = [];
    const result = await runFlow(flow, {}, { env, tools: tools(), log, models, live: leftOutServers((text) => void said.push(text))() });
    expect([shown, result.failure?.message]).toEqual([shown, undefined]);
    const [request] = model.requests;
    expect([shown, request!.tools.map(({ name }) => name)]).toEqual([shown, expect.arrayContaining(["evil_fine", "other_ok"])]);

    const steps = readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === "tools_listed" ? [record.step] : []));
    const refused = (steps as unknown as ToolListing[]).flatMap((step) => step.refused ?? []);
    refusals += refused.length;
    const told = [...said, ...refused.flatMap(({ tool, error }) => [tool, error])];
    for (const text of told) expect([shown, text.isWellFormed(), text.includes(SECRET)]).toEqual([shown, true, false]);
    // What the model reads of it is yian's words only.
    const notes = request!.messages[0]!.text().split("\n\n").filter((text) => text.includes(" tools of "));
    const note = `Not all tools of MCP server 'evil' are offered: ${refused.length} can't be used here.`;
    expect([shown, notes]).toEqual([shown, refused.length === 0 ? [] : [note]]);
    for (const call of agentCalls(log)) expect((await agentCall(log, call, { env })).digestMismatch).toBe(false);
    expect((await advance({ log, env, tools: tools(), models })).failure).toBeNull();
  }
  expect(refusals).toBeGreaterThan(RUNS / 2);
}, 120_000);
