/**
 * `McpServer` tools call the server and map its results to yian values, over stdio and HTTP. An
 * integer past 2^53 reads as a `number` over HTTP (the SDK parses with `JSON.parse`) and is
 * refused in the arguments, where a safe `bigint` is sent as a `number`.
 */

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, beforeAll, describe, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { type RunResult, runFlow } from "../../src/run.ts";
import { ToolContext } from "../../src/tools/context.ts";
import { isPermanentToolError, isReportedToolError, ToolCheckError } from "../../src/tools/errors.ts";
import {
  isMcpError,
  McpOutputError,
  type McpServer,
  mcpServer,
  McpToolError,
  resultValue,
} from "../../src/tools/mcp.ts";
import { ToolSet } from "../../src/tools/registry.ts";
import { TypeCheckError } from "../../src/typesys/values.ts";
import { type HttpServer, PNG_BASE64, startHttpServer } from "../fixtures/mcp/fake_server.ts";
import { killMarkers, stdioOptions, strayProcesses } from "../helpers/mcp_helpers.ts";

// Opening a server spawns a process or opens sockets; the default 5 s is too tight on a loaded machine.
const SLOW = 15_000;
const dir = mkdtempSync(join(tmpdir(), "yian-mcp-calls-"));
const markers: string[] = [];

/** Open the fake server with `flags` and a fresh marker file, which `afterAll` kills by pid. */
async function openFake(flags: string[], label?: string): Promise<McpServer> {
  const file = join(dir, `marker-${markers.length + 1}`);
  markers.push(file);
  return await mcpServer({ ...stdioOptions(...flags, "--marker", file), label }).open();
}

/** The error `promise` rejects with; fails the test when it resolves. */
async function rejection(promise: unknown): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

/** A context for calling a tool's `execute` directly. */
function context(toolName: string): ToolContext {
  return new ToolContext({
    callId: "c-1",
    attempt: 1,
    toolName,
    runId: "",
    node: "",
    context: undefined,
    signal: new AbortController().signal,
  });
}

afterAll(() => {
  killMarkers(markers);
  rmSync(dir, { recursive: true, force: true });
  expect(strayProcesses()).toEqual([]);
});

describe("calls to the fake server", () => {
  let server: McpServer;
  const tools = () => new ToolSet({ fake: [...server.tools] });

  beforeAll(async () => {
    server = await openFake([]);
  }, SLOW);

  afterAll(async () => {
    await server?.close();
  }, SLOW);

  test("echo returns the text", async () => {
    expect(await tools().invoke("echo", { text: "hi" })).toBe("hi");
  });

  test("structured content is the value", async () => {
    const value = await tools().invoke("add", { a: 1, b: 2 });
    expect(value).toEqual({ result: 3 });
    expect(typeof (value as { result: unknown }).result).toBe("number");
  });

  test("the call meta carries the call id and attempt", async () => {
    const bound = tools().forRun("run-1");
    expect(await bound.invoke("whoami", {}, { node: "n", attempt: 2 })).toBe("run-1/n 2");
  });

  test("media blocks become one line markers", async () => {
    const size = Buffer.from(PNG_BASE64, "base64").length;
    expect(await tools().invoke("picture", {})).toBe(`[image "image/png", ${size} B]\n\ncaption`);
    expect(await tools().invoke("resource", {})).toBe('note body\n\n[resource "file:///a.png" "image/png"]');
  });

  test("bad arguments fail before the server is called", async () => {
    const before = await tools().invoke("calls", {});
    expect(await rejection(tools().invoke("add", { a: "x", b: 1 }))).toBeInstanceOf(TypeCheckError);
    expect(await tools().invoke("calls", {})).toEqual(before as Record<string, unknown>);
  });

  test("nested arguments reach the server", async () => {
    const item = { name: "p", point: { x: 1, y: 2 } };
    expect(await tools().invoke("nested", { item })).toBe('{"name":"p","point":{"x":1,"y":2}}');
  });

  test("an error result raises a reported mcp tool error", async () => {
    const error = await rejection(tools().invoke("fail", { message: "no luck" }));
    expect(error).toBeInstanceOf(McpToolError);
    expect(error.message).toContain("no luck");
    expect(isMcpError(error)).toBe(true);
    expect(isReportedToolError(error)).toBe(true);
    expect(isPermanentToolError(error)).toBe(false);
  });

  test(
    "concurrent calls run at once",
    async () => {
      const set = tools();
      const results = await Promise.all(Array.from({ length: 8 }, () => set.invoke("gate", { seconds: 0.3 })));
      expect(results).toEqual(Array(8).fill("done"));
      expect(((await set.invoke("peak", {})) as { result: number }).result).toBeGreaterThan(1);
    },
    SLOW,
  );

  test("an integer past 2^53 in structured content stays exact", async () => {
    const big = server.tools.find((tool) => tool.name === "big")!;
    expect(await big.execute({}, context("big"))).toEqual({ n: 18446744073709552000n });
    const value = (await tools().invoke("big", {})) as { n: unknown };
    expect(typeof value.n).toBe("bigint");
    expect(value.n).toBe(18446744073709552000n);
  });

  test("Infinity in the arguments is refused before the server is called", async () => {
    const before = await tools().invoke("calls", {});
    const error = await rejection(tools().invoke("slow", { seconds: Infinity }));
    expect(error).toBeInstanceOf(ToolCheckError);
    expect(error.message).toBe("tool call 'slow' arguments at seconds: Infinity can't be sent to an MCP server");
    const negative = await rejection(tools().invoke("gate", { seconds: -Infinity }));
    expect(negative.message).toBe("tool call 'gate' arguments at seconds: Infinity can't be sent to an MCP server");
    expect(await tools().invoke("calls", {})).toEqual(before as Record<string, unknown>);
  });

  test("Infinity reachable through a cycle is refused, and the walk ends", async () => {
    const slow = server.tools.find((tool) => tool.name === "slow")!;
    const args: Record<string, unknown> = { seconds: 1 };
    args.self = args;
    args.deep = { back: args, bad: Infinity };
    const error = await rejection(slow.execute(args, context("slow")));
    expect(error).toBeInstanceOf(ToolCheckError);
    expect(error.message).toBe("tool call 'slow' arguments at deep.bad: Infinity can't be sent to an MCP server");
  });
});

for (const mode of ["auto", "legacy"] as const) {
  describe(`calls over HTTP (${mode})`, () => {
    let http: HttpServer;
    let server: McpServer;
    const tools = () => new ToolSet({ fake: [...server.tools] });

    beforeAll(async () => {
      http = await startHttpServer();
      server = mcpServer({ url: http.url });
      (server as unknown as { mode: string }).mode = mode;
      await server.open();
    }, SLOW);

    afterAll(async () => {
      await server?.close();
      await http?.stop();
    }, SLOW);

    test("echo returns the text", async () => {
      expect(await tools().invoke("echo", { text: "hi" })).toBe("hi");
    }, SLOW);

    test("structured content is the value", async () => {
      expect(await tools().invoke("add", { a: 1, b: 2 })).toEqual({ result: 3 });
    }, SLOW);

    test("the call meta carries the call id and attempt", async () => {
      const bound = tools().forRun("run-1");
      expect(await bound.invoke("whoami", {}, { node: "n", attempt: 2 })).toBe("run-1/n 2");
    }, SLOW);

    test("media blocks become one line markers", async () => {
      const size = Buffer.from(PNG_BASE64, "base64").length;
      expect(await tools().invoke("picture", {})).toBe(`[image "image/png", ${size} B]\n\ncaption`);
      expect(await tools().invoke("resource", {})).toBe('note body\n\n[resource "file:///a.png" "image/png"]');
    }, SLOW);

    test("concurrent calls run at once", async () => {
      const set = tools();
      const start = performance.now();
      const results = await Promise.all(Array.from({ length: 8 }, () => set.invoke("gate", { seconds: 0.3 })));
      expect(results).toEqual(Array(8).fill("done"));
      // One after another they would take 2.4 s; `peak` is shared with the other mode's server.
      expect(performance.now() - start).toBeLessThan(2000);
      expect(((await set.invoke("peak", {})) as { result: number }).result).toBeGreaterThan(1);
    }, SLOW);

    test("an integer past 2^53 in structured content is a number over HTTP", async () => {
      const value = (await tools().invoke("big", {})) as { n: unknown };
      expect(value).toEqual({ n: 18446744073709552000 });
      expect(typeof value.n).toBe("number");
    }, SLOW);

    test("a tool with an x-mcp-header parameter answers", async () => {
      expect(await tools().invoke("region", { region: "eu" })).toBe("eu");
    }, SLOW);

    test("a safe bigint in the arguments is sent as a number, leaving the caller's arguments alone", async () => {
      const find = (name: string) => server.tools.find((tool) => tool.name === name)!;
      const args = { a: 2n, b: -3n };
      expect(await find("add").execute(args, context("add"))).toEqual({ result: -1 });
      expect(args).toEqual({ a: 2n, b: -3n });
      const item = { name: "p", point: { x: 1n, y: 2 } };
      expect(await find("nested").execute({ item }, context("nested"))).toBe('{"name":"p","point":{"x":1,"y":2}}');
      expect(item.point.x).toBe(1n);
      const extra = [1n, [2n ** 53n - 1n]];
      expect(await find("slow").execute({ seconds: 0, extra }, context("slow"))).toBe("done");
      expect(extra).toEqual([1n, [2n ** 53n - 1n]]);
    }, SLOW);

    test("a bigint in a sub-object the arguments hold twice is sent as a number", async () => {
      const slow = server.tools.find((tool) => tool.name === "slow")!;
      const shared = { x: 1n };
      expect(await slow.execute({ seconds: 0, extra: [shared, { again: shared }] }, context("slow"))).toBe("done");
      expect(shared).toEqual({ x: 1n });
    }, SLOW);

    test("an integer past 2^53 in the arguments is refused before the server is called", async () => {
      const before = await tools().invoke("calls", {});
      const slow = server.tools.find((tool) => tool.name === "slow")!;
      const message = (path: string) =>
        `tool call 'slow' arguments at ${path}: an integer beyond ±(2^53-1) can't be sent to an MCP HTTP server`;
      const error = await rejection(slow.execute({ seconds: 2n ** 60n }, context("slow")));
      expect(error).toBeInstanceOf(ToolCheckError);
      expect(error.message).toBe(message("seconds"));
      const nested = await rejection(slow.execute({ seconds: 1, extra: [1, -(2n ** 53n)] }, context("slow")));
      expect(nested.message).toBe(message("extra[1]"));
      expect(await tools().invoke("calls", {})).toEqual(before as Record<string, unknown>);
    }, SLOW);
  });
}

describe("tools that break their output schema", () => {
  let server: McpServer;
  const tools = () => new ToolSet({ fake: [...server.tools] });

  beforeAll(async () => {
    server = await openFake(["--bad-output"], "bad");
  }, SLOW);

  afterAll(async () => {
    await server?.close();
  }, SLOW);

  test("structured content failing the output schema is a tool error", async () => {
    const error = await rejection(tools().invoke("bad_output", {}));
    expect(error).toBeInstanceOf(McpOutputError);
    expect(error).toBeInstanceOf(McpToolError);
    expect(error.message).toBe("MCP server 'bad' tool 'bad_output' failed (TypeCheckError)");
    expect(error.cause).toBeInstanceOf(TypeCheckError);
    expect(isReportedToolError(error)).toBe(true);
    // A check yian runs is never retried: another call would run the tool again.
    expect(isPermanentToolError(error)).toBe(true);
  });

  test("a result without structured content fails, also after the tool list changed", async () => {
    const message = "MCP server 'bad' tool 'no_structured' failed (no structured content)";
    const error = await rejection(tools().invoke("no_structured", {}));
    expect(error).toBeInstanceOf(McpOutputError);
    expect(error.message).toBe(message);
    expect(isReportedToolError(error)).toBe(true);
    expect(isPermanentToolError(error)).toBe(true);
    expect(await tools().invoke("add_tool", {})).toBe("added");
    // The notification arrived before the response; this gives the SDK's async cache eviction time
    // to finish, so the next call runs after it.
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect((await rejection(tools().invoke("no_structured", {}))).message).toBe(message);
  });
});

describe("results holding a lone surrogate, from a tool with no output schema", () => {
  let server: McpServer;
  const tools = () => new ToolSet({ cut: [...server.tools] });

  beforeAll(async () => {
    server = await openFake(["--lone-surrogate"], "cut");
  }, SLOW);

  afterAll(async () => {
    await server?.close();
  }, SLOW);

  test("text, a text resource and an error result's text arrive with U+FFFD for the broken character", async () => {
    expect(await tools().invoke("cut_text", {})).toBe("Hi \ufffd");
    expect(await tools().invoke("cut_resource", {})).toBe("Hi \ufffd");
    const error = await rejection(tools().invoke("cut_error", {}));
    expect(error).toBeInstanceOf(McpToolError);
    expect(error.message).toBe("Hi \ufffd");
  });

  test("structured content that isn't a yian value is a reported, permanent output error naming the server", async () => {
    const error = await rejection(tools().invoke("cut_structured", {}));
    expect(error).toBeInstanceOf(McpOutputError);
    expect(error.message).toBe("MCP server 'cut' tool 'cut_structured' failed (TypeCheckError)");
    expect(error.cause).toBeInstanceOf(TypeCheckError);
    expect(isReportedToolError(error)).toBe(true);
    expect(isPermanentToolError(error)).toBe(true);
  });
});

describe("resultValue", () => {
  /** `size` zero bytes in base64. */
  const b64 = (size: number) => Buffer.alloc(size).toString("base64");

  test("result value renders each kind of content", () => {
    const result = {
      content: [
        { type: "text", text: "one" },
        { type: "audio", data: b64(1023), mimeType: "audio/wav" },
        { type: "image", data: b64(2048), mimeType: "image/png" },
        {
          type: "resource",
          resource: { uri: "file:///b.bin", blob: b64((3 * 1024 * 1024) / 2), mimeType: "application/octet-stream" },
        },
        { type: "resource", resource: { uri: "file:///c.bin", blob: b64(10) } },
        { type: "resource", resource: { uri: "text://t", text: "two" } },
        { type: "resource_link", name: "d", uri: "file:///d" },
      ],
    };
    expect(resultValue(result)).toBe(
      [
        "one",
        '[audio "audio/wav", 1023 B]',
        '[image "image/png", 2.0 KB]',
        '[resource "file:///b.bin" "application/octet-stream", 1.5 MB]',
        '[resource "file:///c.bin", 10 B]',
        "two",
        '[resource "file:///d"]',
      ].join("\n\n"),
    );
  });

  test("result value prefers structured content and renders empty content as empty", () => {
    expect(resultValue({ content: [], structuredContent: [1, 2] })).toEqual([1, 2]);
    expect(resultValue({ content: [{ type: "text", text: "x" }], structuredContent: 0 })).toBe(0);
    expect(resultValue({ content: [] })).toBe("");
  });

  test("rendered text repairs a lone surrogate, and structured content is returned as sent", () => {
    const cut = "Hi \ud83d";
    expect(resultValue({ content: [{ type: "text", text: cut }] })).toBe("Hi \ufffd");
    expect(resultValue({ content: [{ type: "resource", resource: { uri: "text://t", text: cut } }] })).toBe("Hi \ufffd");
    expect(resultValue({ content: [{ type: "resource_link", uri: cut }] })).toBe('[resource "Hi \ufffd"]');
    expect(resultValue({ content: [], structuredContent: { k: cut } })).toEqual({ k: cut });
  });

  test("an error result throws its rendered content", () => {
    const error = (() => {
      try {
        resultValue({ content: [{ type: "text", text: "bad" }], isError: true, structuredContent: { a: 1 } });
      } catch (caught) {
        return caught as Error;
      }
      throw new Error("expected a throw");
    })();
    expect(error).toBeInstanceOf(McpToolError);
    expect(error.message).toBe("bad");
  });

  test("sizes decode base64 leniently, and round to one decimal half to even", () => {
    const sizeOf = (data: string) => resultValue({ content: [{ type: "image", data, mimeType: "m" }] });
    // Characters outside the alphabet are skipped, and decoding stops where padding ends a quad.
    expect(sizeOf("aGk=\n")).toBe('[image "m", 2 B]');
    expect(sizeOf("aGk=aGk=")).toBe('[image "m", 2 B]');
    // Malformed input is estimated from its length.
    expect(sizeOf("aGk")).toBe('[image "m", 2 B]');
    expect(sizeOf("aGkhaGkha")).toBe('[image "m", 6 B]');
    // 1280 bytes are 1.25 KB, which rounds half to even.
    expect(sizeOf(b64(1280))).toBe('[image "m", 1.2 KB]');
    expect(sizeOf(b64(1331))).toBe('[image "m", 1.3 KB]');
  });
});

describe("runs", () => {
  test(
    "a tool node calls a host opened server",
    async () => {
      const flow = await loadFlow(`
id: mcp_echo
name: mcp_echo
nodes:
  say:
    kind: call
    call: echo
    input:
      text: hi
output: \${say.output}
`);
      const env = new Map([["YIAN_AUTH_FILE", join(dir, "auth.json")]]);
      let result: RunResult;
      {
        const server = await openFake(["--only", "echo"]);
        try {
          result = await runFlow(flow, {}, { tools: { fake: [...server.tools] }, env: (name) => env.get(name) });
          expect(server.isOpen).toBe(true);
        } finally {
          await server[Symbol.asyncDispose]();
        }
      }
      expect(result.failure).toBeNull();
      expect(result.status).toBe("succeeded");
      expect(result.output).toBe("hi");
    },
    SLOW,
  );
});
