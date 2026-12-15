/**
 * An in-process MCP server over HTTP that lists tools as given, malformed ones too, in either era of
 * the protocol. The fake server's own SDK would refuse to list them.
 */

import { createServer, type IncomingMessage } from "node:http";
import type { AddressInfo } from "node:net";

/** The protocol's era a server speaks: before the 2026-07-28 revision, or from it on. */
export type Era = "legacy" | "modern";

const VERSION = "2026-07-28";

/**
 * A page of `tools/list`: its tools; the JSON text of its tools, for one deeper than `JSON.stringify`
 * writes; or the whole result.
 */
export type Page = readonly unknown[] | string | Readonly<Record<string, unknown>>;

/** What stands in a reply for a part given as text, which replaces it as it is. */
const RAW = "raw text of the reply";

/** A running server: its URL, the methods it was asked, and its stop. */
export interface ListingServer extends AsyncDisposable {
  readonly url: string;
  readonly asked: readonly string[];
}

/**
 * Serve `pages`, one for each `tools/list` request of a listing, and answer a call of the tool `name`
 * with `results[name]`, or the text `<name> ran`. A result given as text is the JSON text of a
 * non-empty object, for one deeper than `JSON.stringify` writes.
 */
export async function startListingServer(era: Era, pages: readonly Page[], results: Readonly<Record<string, unknown>> = {}): Promise<ListingServer> {
  const asked: string[] = [];
  // The text of the tools or the result the reply being built holds, if given as text.
  let raw: string | null = null;
  const answer = (method: string, params: Record<string, unknown>): unknown => {
    const capabilities = { tools: {} };
    const complete = era === "modern" ? { resultType: "complete" } : {};
    const cached = era === "modern" ? { ...complete, ttlMs: 0, cacheScope: "private" } : {};
    if (method === "server/discover" && era === "modern") return { ...cached, supportedVersions: [VERSION], capabilities };
    if (method === "initialize" && era === "legacy") {
      return { protocolVersion: params["protocolVersion"], capabilities, serverInfo: { name: "listing", version: "1" } };
    }
    if (method === "tools/list") {
      const at = Number(params["cursor"] ?? 0);
      const page = pages[at]!;
      if (typeof page !== "string" && !Array.isArray(page)) return { ...cached, ...page };
      raw = typeof page === "string" ? page : null;
      const tools = raw === null ? page : RAW;
      return { ...cached, tools, ...(at + 1 < pages.length ? { nextCursor: String(at + 1) } : {}) };
    }
    if (method !== "tools/call") return undefined;
    const name = String(params["name"]);
    const result = results[name];
    if (typeof result !== "string") return { ...complete, ...(result ?? { content: [{ type: "text", text: `${name} ran` }] }) };
    raw = era === "modern" ? `{"resultType":"complete",${result.slice(1)}` : result;
    return RAW;
  };
  const server = createServer(async (request, response) => {
    if (request.method !== "POST") return void response.writeHead(405).end();
    const message = JSON.parse(await body(request)) as { id?: number; method: string; params?: Record<string, unknown> };
    asked.push(message.method);
    if (message.id === undefined) return void response.writeHead(202).end();
    raw = null;
    const result = answer(message.method, message.params ?? {});
    const reply = result === undefined ? { error: { code: -32601, message: "no such method" } } : { result };
    const text = JSON.stringify({ jsonrpc: "2.0", id: message.id, ...reply });
    // A function, so a `$` in the text is no pattern.
    const given = raw;
    response.writeHead(200, { "content-type": "application/json" }).end(given === null ? text : text.replace(JSON.stringify(RAW), () => given));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/mcp`,
    asked,
    [Symbol.asyncDispose]: async () => {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

async function body(request: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString("utf8");
}
