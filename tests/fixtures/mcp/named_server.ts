/**
 * A minimal MCP server over stdio whose tools are named by its arguments, for names the fake
 * server doesn't list: `bun --no-install tests/fixtures/mcp/named_server.ts wait list`. Each tool
 * takes no argument and answers `<name> ran`. After `--replies FILE`, a request whose method FILE,
 * a JSON object, holds is answered with that text as its `result` or `error` member, byte for byte:
 * `{"tools/list": "\"error\":{…}"}`. It exits when its stdin ends.
 */

import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";

const args = process.argv.slice(2);
const given = args[0] === "--replies" ? args.splice(0, 2)[1]! : null;
const replies = (given === null ? {} : JSON.parse(readFileSync(given, "utf8"))) as Record<string, string>;
const names = args;
const send = (message: unknown) => process.stdout.write(JSON.stringify(message) + "\n");
const lines = createInterface({ input: process.stdin });
lines.on("line", (line) => {
  if (line.trim() === "") return;
  const message = JSON.parse(line) as { id?: number; method?: string; params?: Record<string, unknown> };
  if (message.id === undefined) return;
  const reply = replies[message.method!];
  if (reply !== undefined) {
    process.stdout.write(`{"jsonrpc":"2.0","id":${message.id},${reply}}\n`);
  } else if (message.method === "initialize") {
    const serverInfo = { name: "named", version: "1" };
    send({ jsonrpc: "2.0", id: message.id, result: { protocolVersion: message.params?.["protocolVersion"], capabilities: { tools: {} }, serverInfo } });
  } else if (message.method === "tools/list") {
    const tools = names.map((name) => ({ name, description: `the ${name} tool`, inputSchema: { type: "object", properties: {} } }));
    send({ jsonrpc: "2.0", id: message.id, result: { tools } });
  } else if (message.method === "tools/call") {
    send({ jsonrpc: "2.0", id: message.id, result: { content: [{ type: "text", text: `${String(message.params?.["name"])} ran` }] } });
  } else {
    send({ jsonrpc: "2.0", id: message.id, error: { code: -32601, message: "no such method" } });
  }
});
lines.on("close", () => process.exit(0));
