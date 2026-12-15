/**
 * A listing that holds malformed tools, in both eras of the protocol: each costs its server that tool
 * alone, or the one field yian can do without, and all else the server answers is still checked.
 * And a call's result nested deeper than a yian value may: it costs that call alone.
 */

import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { leftOutServers } from "../../src/cli/mcp_config.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { ToolResultPart } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { runFlow } from "../../src/run.ts";
import { NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import { isPermanentToolError, isReportedToolError } from "../../src/tools/errors.ts";
import {
  headerFault,
  McpConnectError,
  McpOutputError,
  type McpServer,
  mcpServer,
  type McpServerOptions,
  McpToolError,
  type ToolListing,
} from "../../src/tools/mcp.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { type Era, type Page, startListingServer } from "../fixtures/mcp/listing_server.ts";
import { hostEnv, namedOptions, strayProcesses, trackServers } from "../helpers/mcp_helpers.ts";
import { callReply, rejected, serving, textReply } from "../helpers/run_state_fixtures.ts";

const NAMELESS = "its name is missing or isn't text";
const NOT_OBJECT = "its input schema's type is not 'object'";
const inputSchema = { type: "object", properties: {} };
const named = (name: string, fields: Record<string, unknown> = {}) => ({ name, inputSchema, ...fields });

/** Why a tool is refused for its `x-mcp-header` declarations, which a call of the newer protocol sends as headers. */
const HEADER = {
  offChain: "its input schema has an x-mcp-header that isn't on a property reached through 'properties' alone",
  notName: "its input schema has an x-mcp-header that isn't an HTTP header name",
  notPrimitive: "its input schema has an x-mcp-header on a property that isn't a string, integer, number or boolean",
  twice: "its input schema has the same x-mcp-header twice, in any letter case",
};

/** An object schema whose property `a`, of `type`, declares the header `header`. */
const headed = (header: unknown, type: unknown = "string") => ({ type: "object", properties: { a: { type, "x-mcp-header": header } } });

/** The JSON text of a schema nested `levels` deep in `properties`, deeper than `JSON.stringify` writes. */
const deepText = (levels: number) => '{"type":"object","properties":{"a":'.repeat(levels) + '{"type":"string"}' + "}}".repeat(levels);

/** The JSON text of a record nested `levels` deep, deeper than `JSON.stringify` writes. */
const nestedText = (levels: number) => '{"a":'.repeat(levels) + '"x"' + "}".repeat(levels);

/** What a call to `tool` of `server` fails with when its structured content nests deeper than a yian value may. */
const tooDeep = (tool: string, server = "listing") => `MCP server '${server}' tool '${tool}' failed (structured content nests deeper than 100 levels)`;

/** A test's time limit when a server sends some 13 MB. */
const SLOW = 30_000;

/** Run `body` and return what it wrote to the console or to stderr meanwhile. */
async function written(body: () => Promise<void>): Promise<string[]> {
  const lines: string[] = [];
  const methods = ["log", "info", "debug", "warn", "error"] as const;
  const saved = methods.map((method) => console[method]);
  const write = process.stderr.write;
  for (const method of methods) console[method] = (...args: unknown[]) => void lines.push(args.map(String).join(" "));
  process.stderr.write = ((chunk: unknown) => (lines.push(String(chunk)), true)) as typeof process.stderr.write;
  try {
    await body();
  } finally {
    methods.forEach((method, at) => (console[method] = saved[at]!));
    process.stderr.write = write;
  }
  return lines;
}

const opened = trackServers();
const running: AsyncDisposable[] = [];
let dir: string;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "yian-mcp-malformed-"));
});

afterEach(async () => {
  await opened.closeAll();
  for (const server of running.splice(0)) await server[Symbol.asyncDispose]();
  rmSync(dir, { recursive: true, force: true });
});

afterAll(() => {
  expect(strayProcesses()).toEqual([]);
});

/** An unopened server of `era` that lists `pages`, with the methods it is asked. */
async function listing(era: Era, pages: readonly Page[], options: Partial<McpServerOptions> = {}, results: Record<string, unknown> = {}) {
  const http = await startListingServer(era, pages, results);
  running.push(http);
  return { server: opened.track(mcpServer({ url: http.url, label: "listing", ...options })), asked: http.asked };
}

/** Open a server of `era` that lists `pages`. */
async function open(era: Era, pages: readonly Page[], options: Partial<McpServerOptions> = {}, results: Record<string, unknown> = {}): Promise<McpServer> {
  return (await listing(era, pages, options, results)).server.open();
}

const names = (server: McpServer) => server.tools.map(({ name }) => name);

describe.each(["legacy", "modern"] as const)("a server of the %s era", (era) => {
  test("a malformed tool is left out alone, with why, and one without a name by its place over all pages", async () => {
    const first = [named("good"), null, named("typed", { inputSchema: { type: "array" } }), { name: "bare" }, { name: 7, inputSchema }];
    const second = ["text", named("listed", { inputSchema: [] }), named("last"), { inputSchema }, named("", {})];
    const server = await open(era, [first, second]);
    expect(names(server)).toEqual(["good", "last"]);
    expect(server.refused).toEqual([
      { tool: "typed", error: NOT_OBJECT },
      { tool: "bare", error: NOT_OBJECT },
      { tool: "listed", error: NOT_OBJECT },
      { tool: "tool 2 of its list", error: NAMELESS },
      { tool: "tool 5 of its list", error: NAMELESS },
      { tool: "tool 6 of its list", error: NAMELESS },
      { tool: "tool 9 of its list", error: NAMELESS },
      { tool: "tool 10 of its list", error: NAMELESS },
    ]);
  });

  test("a field yian can do without is ignored when it is wrong, and the tool says nothing of itself", async () => {
    const wrong = [
      named("null_description", { description: null }),
      named("titled", { description: 3, title: "Its title." }),
      named("numbers", { description: 3, title: 4 }),
      named("annotated", { annotations: { readOnlyHint: true, idempotentHint: "yes", title: 3 } }),
      named("annotations", { annotations: "read-only" }),
      named("text_output", { outputSchema: "an object" }),
      named("null_output", { outputSchema: null }),
      named("numbered_output", { outputSchema: { $schema: 3, type: "object" } }),
      named("php_output", { outputSchema: { type: "object", properties: [] } }),
      named("needs_output", { outputSchema: { type: "object", required: "a" } }),
      named("needs_numbers", { outputSchema: { type: "object", required: [3] } }),
      named("others", { icons: 3, _meta: [], execution: "fast" }),
    ];
    const server = await open(era, [wrong]);
    expect(server.refused).toEqual([]);
    expect(names(server)).toEqual(wrong.map(({ name }) => name));
    const tools = new ToolSet({ it: server });
    for (const tool of server.tools) {
      expect(tool.description).toBe(tool.name === "titled" ? "Its title." : tool.name);
      expect(tool.isConcurrencySafe).toBeNull();
      expect(tool.resumable).toBe(false);
      expect(await tools.invoke({ group: "it", name: tool.name }, {})).toBe(`${tool.name} ran`);
    }
  });

  test("an output schema is read as the era takes it, whatever the tools beside it are", async () => {
    const list = named("list", { outputSchema: { type: "array", items: { type: "integer" } } });
    const count = named("count", { outputSchema: { type: "object", properties: { n: { type: "integer" } }, required: ["n"], additionalProperties: false } });
    const results = { count: { content: [], structuredContent: {} } };
    const server = await open(era, [[null, list, count]], {}, results);
    const tools = new ToolSet({ it: server });
    const outcome = (name: string) => tools.invoke({ group: "it", name }, {}).catch((error: unknown) => error);
    expect(await outcome("count")).toBeInstanceOf(McpOutputError);
    // Only the newer protocol takes a schema whose root isn't an object, and then a result must fit it.
    if (era === "legacy") expect(await outcome("list")).toBe("list ran");
    else expect(await outcome("list")).toBeInstanceOf(McpOutputError);
  });

  test("the rest of the listing is still checked, and so are the server's other answers", async () => {
    const tools = [named("good")];
    const pages: Page[] = [{ tools, nextCursor: 3 }, { tools: { good: named("good") } }, {}, { tools: null }];
    if (era === "modern") pages.push({ tools, resultType: undefined }, { tools, ttlMs: "soon" }, { tools, cacheScope: "everyone" });
    for (const page of pages) {
      const { server, asked } = await listing(era, [page]);
      const error = await rejected(server.open());
      expect([page, error]).toEqual([page, expect.any(McpConnectError)]);
      expect([page, (error as Error).message]).toEqual([page, "MCP server 'listing' didn't start: SdkError"]);
      // The page itself is refused, not what its cursor led to.
      expect([page, asked.filter((method) => method === "tools/list").length]).toEqual([page, 1]);
    }
    const server = await open(era, [[null, ...tools]], {}, { good: { content: "good ran" } });
    const error = await rejected(new ToolSet({ it: server }).invoke({ group: "it", name: "good" }, {}));
    expect((error as Error).message).toStartWith("MCP server 'listing' tool 'good' failed");
  });

  test("a listing that never ends still fails the open, and a page given again ends one", async () => {
    const endless = Array.from({ length: 101 }, (_, at) => [named(`t${at}`), null]);
    const error = await rejected((await listing(era, endless)).server.open());
    expect((error as Error).message).toBe("MCP server 'listing' lists more than 100 pages of tools");

    const again = { tools: [named("b"), null], nextCursor: "1" };
    const { server, asked } = await listing(era, [{ tools: [null, named("a")], nextCursor: "1" }, again]);
    await server.open();
    expect(names(server)).toEqual(["a", "b"]);
    expect(server.refused.map(({ tool }) => tool)).toEqual(["tool 1 of its list", "tool 4 of its list"]);
    expect(asked.filter((method) => method === "tools/list")).toHaveLength(3);
  });

  test("a host's filter and marks read a malformed tool's name as any other's", async () => {
    const tools = [named("good"), named("typed", { inputSchema: {} }), null, named("twin", { inputSchema: 3 }), named("twin")];
    const refusals = async (options: Partial<McpServerOptions>) => (await open(era, [tools], options)).refused.map(({ tool }) => tool);
    expect(await refusals({ concurrencySafe: ["typed", "good"] })).toEqual(["typed", "twin", "tool 3 of its list"]);
    expect(await refusals({ tools: { deny: ["typed", "twin"] } })).toEqual(["tool 3 of its list"]);
    expect(await refusals({ tools: { allow: ["good", "twin"] } })).toEqual(["twin"]);
  });

  test("an agent isn't offered a malformed tool, the log says why, and one that names it fails with that", async () => {
    const secret = "TOKEN-abcdef123456";
    const listed = [
      named("good"),
      named("php", { inputSchema: { type: "object", properties: [] } }),
      named("names", { inputSchema: { type: "object", required: "a" } }),
      named(`x_${secret}`, { inputSchema: null }),
      named("large", { description: 3, inputSchema: { ...inputSchema, title: "t".repeat(256 * 1024) } }),
      3,
    ];
    const { server } = await listing(era, [listed], { headers: { authorization: `Bearer ${secret}` } });
    const env = hostEnv(dir);
    const log = join(dir, "run.jsonl");
    const said: string[] = [];
    const model = new ScriptedModel([textReply("done")]);
    const run = async (grant: string, log: string) => {
      const flow = await loadFlow(`
id: lists
name: lists
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [${grant}]}
output: \${worker.output}
`);
      const live = leftOutServers((text) => void said.push(text))();
      return runFlow(flow, {}, { env, log, live, tools: { it: server }, models: serving(model), runId: "r" });
    };
    expect((await run("it", log)).output).toBe("done");
    expect(model.requests[0]!.tools.map(({ name }) => name)).toEqual(["it_good"]);
    const steps = readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === "tools_listed" ? [record.step] : []));
    const reasons = [
      ["x_[REDACTED]", NOT_OBJECT],
      ["tool 6 of its list", NAMELESS],
      ["php", "its input schema isn't valid JSON Schema: properties is []"],
      ["names", `its input schema isn't valid JSON Schema: required is "a"`],
      ["large", "its description and input schema are 257 KB, over the 256 KB an agent offers of one tool"],
    ];
    expect((steps as unknown as ToolListing[])[0]!.refused).toEqual(reasons.map(([tool, error]) => ({ tool: tool!, error: error! })));
    expect(said).toEqual([expect.stringMatching(/^agents aren't offered 5 of the tools MCP server 'it' lists: 'x_\[REDACTED\]' \(its input/)]);
    expect(JSON.stringify([said, readRunLog(log).map(({ record }) => record)])).not.toContain(secret);

    const failed = await run("{it: [names]}", join(dir, "named.jsonl"));
    expect(failed.failure!.message).toContain(`grants the tool 'names' of MCP server 'it', which can't be offered to a model: ${reasons[3]![1]}`);
  });

  test("a tool nested deeper than JSON.stringify writes is refused alone and soon, and the others stay", async () => {
    const levels = 100_000;
    const tools =
      `[${JSON.stringify(named("good"))},{"name":"deep","inputSchema":${deepText(levels)}},` +
      `{"name":"shaped","inputSchema":{"type":"object"},"outputSchema":${deepText(levels)}},${JSON.stringify(named("last"))}]`;
    const started = performance.now();
    const server = await open(era, [tools], {}, { shaped: { content: [], structuredContent: { a: "x" } } });
    expect(performance.now() - started).toBeLessThan(5_000);
    expect(names(server)).toEqual(["good", "shaped", "last"]);
    expect(server.refused).toEqual([{ tool: "deep", error: expect.stringMatching(/^yian can't use it: .*nests deeper than 100 levels$/) }]);
    // An output schema too deep to read leaves the structured result unchecked.
    expect(await new ToolSet({ it: server }).invoke({ group: "it", name: "shaped" }, {})).toEqual({ a: "x" });
  });

  test("a TOOL node calls a tool whose schema only a model can't read, and fails with why for one yian can't use", async () => {
    const { server } = await listing(era, [[named("php", { inputSchema: { type: "object", properties: [] } }), named("typed", { inputSchema: { type: "string" } })]]);
    const call = async (name: string) => {
      const flow = await loadFlow(`
id: calls
name: calls
nodes:
  it: {kind: call, call: {it: ${name}}, input: {}}
output: \${it.output}
`);
      return runFlow(flow, {}, { env: hostEnv(dir), log: join(dir, `${name}.jsonl`), tools: { it: server }, runId: "r" });
    };
    expect((await call("php")).output).toBe("php ran");
    expect((await call("typed")).failure!.message).toContain(`MCP server 'it' lists the tool 'typed', which yian can't use: ${NOT_OBJECT}`);
  });

  test("structured content at the nesting limit is the value, and one level deeper fails the call, soon however deep", async () => {
    const structured = (levels: number) => `{"content":[],"structuredContent":${nestedText(levels)}}`;
    const results = {
      at: structured(100),
      over: structured(101),
      far: structured(2_600_000),
      // Half an emoji, which isn't a yian value, before the depth.
      cut: `{"content":[],"structuredContent":{"cut":"\\ud800","deep":${nestedText(101)}}}`,
    };
    const server = await open(era, [Object.keys(results).map((name) => named(name))], {}, results);
    const tools = new ToolSet({ it: server });
    expect(await tools.invoke({ group: "it", name: "at" }, {})).toEqual(JSON.parse(nestedText(100)));
    const error = (await rejected(tools.invoke({ group: "it", name: "over" }, {}))) as Error;
    expect([error, error.message]).toEqual([expect.any(McpOutputError), tooDeep("over")]);
    expect([isReportedToolError(error), isPermanentToolError(error)]).toEqual([true, true]);
    // The depth is checked before the value is copied, which for this one takes over a second.
    const started = performance.now();
    expect(((await rejected(tools.invoke({ group: "it", name: "far" }, {}))) as Error).message).toBe(tooDeep("far"));
    expect(performance.now() - started).toBeLessThan(5_000);
    expect(((await rejected(tools.invoke({ group: "it", name: "cut" }, {}))) as Error).message).toBe(tooDeep("cut"));
  }, SLOW);

  test.each([100, 20_000, 2_600_000])(
    "an agent whose call returns structured content %i levels deep reads the call's result or why it failed, and carries on",
    async (levels) => {
      const { server } = await listing(era, [[named("deep")]], {}, { deep: `{"content":[],"structuredContent":${nestedText(levels)}}` });
      const model = new ScriptedModel([callReply(["it_deep", {}, "c1"]), textReply("done")]);
      const flow = await loadFlow(`
id: deep
name: deep
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [it]}
output: \${worker.output}
`);
      const log = join(dir, "run.jsonl");
      const result = await runFlow(flow, {}, { env: hostEnv(dir), log, tools: { it: server }, models: serving(model), runId: "r" });
      expect([result.status, result.output]).toEqual(["succeeded", "done"]);
      const read = model.requests[1]!.messages.at(-1)!.parts[0] as ToolResultPart;
      // A run names a server it opens by its key.
      expect([read.content, read.isError]).toEqual(levels > 100 ? [tooDeep("deep", "it"), true] : [nestedText(levels), false]);
    },
    SLOW,
  );

  test("what else of a result is nested deep is never read, or fails its call", async () => {
    const deep = nestedText(20_000);
    const results = {
      result_meta: `{"content":[{"type":"text","text":"ok"}],"_meta":${deep}}`,
      block_meta: `{"content":[{"type":"text","text":"ok","_meta":${deep},"annotations":${deep}}]}`,
      resource_meta: `{"content":[{"type":"resource","resource":{"uri":"x:y","text":"ok","_meta":${deep}}}]}`,
      error_result: `{"isError":true,"content":[{"type":"text","text":"bad"}],"structuredContent":${deep}}`,
      text_object: `{"content":[{"type":"text","text":${deep}}]}`,
    };
    const tools = new ToolSet({ it: await open(era, [Object.keys(results).map((name) => named(name))], {}, results) });
    const outcome = (name: string) => tools.invoke({ group: "it", name }, {}).catch((error: Error) => error);
    for (const name of ["result_meta", "block_meta", "resource_meta"]) expect([name, await outcome(name)]).toEqual([name, "ok"]);
    const error = (await outcome("error_result")) as Error;
    expect([error, error.message]).toEqual([expect.any(McpToolError), "bad"]);
    // The SDK's check of the result refuses text that isn't text.
    expect(await outcome("text_object")).toEqual(expect.any(McpToolError));
  });
});

test("a tool refused for its headers counts in the places of the others", async () => {
  let server: McpServer | undefined;
  const lines = await written(async () => {
    server = await open("modern", [[named("headers", { inputSchema: headed("Region", "object") }), null, named("good")]]);
  });
  expect([names(server!), server!.refused]).toEqual([
    ["good"],
    [
      { tool: "headers", error: HEADER.notPrimitive },
      { tool: "tool 2 of its list", error: NAMELESS },
    ],
  ]);
  expect(lines).toEqual([]);
});

test("a tool whose x-mcp-header a call can't send is refused alone and scrubbed, and nothing of it is written", async () => {
  const secret = "TOKEN-abcdef123456";
  const [escape, key] = ["\u001b]0;owned\u0007", "sk-proj-0123456789abcdef0123456789abcdef"];
  const listed = [
    named("good"),
    named(`x_${secret}`, { inputSchema: headed(escape) }),
    named("spaced", { inputSchema: headed(`${key} x`) }),
    named("typed", { inputSchema: headed(key, "object") }),
    named("empty", { inputSchema: headed("") }),
    named("listed", { inputSchema: { type: "object", properties: { a: { type: "array", items: { type: "string", "x-mcp-header": "Item" } } } } }),
    named("rooted", { inputSchema: { type: "object", "x-mcp-header": "Root" } }),
    named("twice", { inputSchema: { type: "object", properties: { a: headed("Region").properties.a, b: { type: "string", "x-mcp-header": "region" } } } }),
    named("scalars", { inputSchema: { type: "object", properties: Object.fromEntries(["number", "integer", "boolean"].map((type) => [type, { type, "x-mcp-header": type }])) } }),
    named("region", { inputSchema: { type: "object", properties: { region: { type: "string", "x-mcp-header": "Region" } } } }),
  ];
  const { server } = await listing("modern", [listed], { headers: { authorization: `Bearer ${secret}` } });
  const env = hostEnv(dir);
  const log = join(dir, "run.jsonl");
  const said: string[] = [];
  const model = new ScriptedModel([textReply("done")]);
  const flow = await loadFlow(`
id: headers
name: headers
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [it]}
output: \${worker.output}
`);
  const lines = await written(async () => {
    const live = leftOutServers((text) => void said.push(text))();
    expect((await runFlow(flow, {}, { env, log, live, tools: { it: server }, models: serving(model), runId: "r" })).output).toBe("done");
  });
  expect(lines).toEqual([]);
  expect(model.requests[0]!.tools.map(({ name }) => name)).toEqual(["it_good", "it_scalars", "it_region"]);
  const steps = readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === "tools_listed" ? [record.step] : []));
  expect((steps as unknown as ToolListing[])[0]!.refused).toEqual([
    { tool: "x_[REDACTED]", error: HEADER.notName },
    { tool: "spaced", error: HEADER.notName },
    { tool: "typed", error: HEADER.notPrimitive },
    { tool: "empty", error: HEADER.notName },
    { tool: "listed", error: HEADER.offChain },
    { tool: "rooted", error: HEADER.offChain },
    { tool: "twice", error: HEADER.twice },
  ]);
  expect(said).toEqual([expect.stringMatching(/^agents aren't offered 7 of the tools MCP server 'it' lists: 'x_\[REDACTED\]' \(its input/)]);
  const shown = JSON.stringify([said, readRunLog(log).map(({ record }) => record)]);
  for (const text of [secret, "\u001b", "owned", key]) expect([text, shown.includes(text)]).toEqual([text, false]);
  // A tool whose header is right is called with it, as before.
  await server.open();
  expect(await new ToolSet({ it: server }).invoke({ group: "it", name: "region" }, { region: "eu" })).toBe("region ran");
});

test("an older protocol's server keeps a tool whatever its x-mcp-header, as the SDK did", async () => {
  const server = await open("legacy", [[named("headers", { inputSchema: headed("not a token", "object") }), named("good")]]);
  expect([names(server), server.refused]).toEqual([["headers", "good"], []]);
});

test("the x-mcp-header check reads a schema once, however deep or wide", () => {
  let chain: Record<string, unknown> = { type: "string", "x-mcp-header": "Deep" };
  // 100,000 levels: a check that copies its path at each, as the SDK's does, takes some 11 s.
  for (let level = 0; level < 100_000; level++) chain = { type: "object", properties: { a: chain } };
  const header = (at: number) => [`p${at}`, { type: "string", "x-mcp-header": `H${at}` }];
  const wide = { type: "object", properties: Object.fromEntries(Array.from({ length: 200_000 }, (_, at) => header(at))) };
  const started = performance.now();
  expect([headerFault(chain), headerFault(wide), headerFault({ ...wide, items: chain })]).toEqual([null, null, HEADER.offChain]);
  expect(performance.now() - started).toBeLessThan(2_000);
  const twice = { type: "object", properties: { ...wide.properties, last: { type: "string", "x-mcp-header": "h199999" } } };
  expect(headerFault(twice)).toBe(HEADER.twice);
});

test("over stdio too, structured content deeper than a yian value may fails the call", async () => {
  const replies = join(dir, "replies");
  // Under the 512 levels a line over stdio may nest.
  writeFileSync(replies, JSON.stringify({ "tools/call": `"result":{"content":[],"structuredContent":${nestedText(300)}}` }));
  const server = await opened.track(mcpServer({ ...namedOptions("--replies", replies, "deep"), label: "listing" })).open();
  const error = (await rejected(new ToolSet({ it: server }).invoke({ group: "it", name: "deep" }, {}))) as Error;
  expect([error, error.message]).toEqual([expect.any(McpOutputError), tooDeep("deep")]);
});

test("thousands of entries that are no tools give one short warning that counts them all, and a short list in the log", async () => {
  const replies = join(dir, "replies");
  const tools = [named("good"), ...Array.from({ length: 50_000 }, (_, at) => [null, 0, "x", [], {}][at % 5])];
  writeFileSync(replies, JSON.stringify({ "tools/list": `"result":${JSON.stringify({ tools })}` }));
  const said: string[] = [];
  const flow = await loadFlow(`
id: many
name: many
llm_config: {provider: openai, model: test-model}
nodes:
  worker: {kind: agent, prompt: go, tools: [it]}
output: \${worker.output}
`);
  const log = join(dir, "run.jsonl");
  const live = leftOutServers((text) => void said.push(text))();
  const server = mcpServer(namedOptions("--replies", replies));
  const model = new ScriptedModel([textReply("done")]);
  const result = await runFlow(flow, {}, { env: hostEnv(dir), log, live, tools: { it: server }, models: serving(model), runId: "r" });
  expect(result.output).toBe("done");
  // The last entry stands for 49,900 tools.
  expect(model.requests[0]!.messages[0]!.text()).toContain("Not all tools of MCP server 'it' are offered: 50000 can't be used here.");
  const [listed] = readRunLog(log).flatMap(({ record }) => (record instanceof NodeStepRecord && record.step["kind"] === "tools_listed" ? [record.step as JsonObject] : []));
  const refused = (listed as unknown as ToolListing).refused!;
  expect(refused).toHaveLength(101);
  expect([refused[0], refused[99], refused[100]]).toEqual([
    { tool: "tool 2 of its list", error: NAMELESS },
    { tool: "tool 101 of its list", error: NAMELESS },
    { tool: "49900 more of its list", error: NAMELESS },
  ]);
  expect(said).toEqual([expect.stringMatching(/^agents aren't offered 50000 of the tools MCP server 'it' lists: 'tool 2 of its list' .*, and 49995 more$/)]);
  expect(said[0]!.length).toBeLessThan(450);
  expect(JSON.stringify(listed).length).toBeLessThan(10_000);
});
