/**
 * The other process of `host_api.test.ts`'s check of a connection that isn't saved yet.
 *
 * Run as `bun --no-install tests/helpers/yian-host-api-child-check.ts` (or with Node), with one JSON
 * line on stdin: `flow`, the flow to run; `connections`, the store's path; `log`, the run's; `tokens`,
 * the token endpoint's answer, or `null` to leave its request open; and `reply`, the model's stream.
 * It runs the flow with that store, its `fetch` giving these answers, and prints one line: `asked`
 * once the token endpoint is asked with `tokens: null`, else the run's status and output as JSON. It
 * exits 2 after 20 seconds in any case.
 */
import { createInterface } from "node:readline";

import { loadFlow, runFlow } from "../../src/index.ts";

// A bound, so a stuck run can't outlive its test.
setTimeout(() => process.exit(2), 20_000);
const lines = createInterface({ input: process.stdin });
const line = await new Promise<string>((resolve) => lines.once("line", resolve));
lines.close();
const { flow, connections, log, tokens, reply } = JSON.parse(line);

globalThis.fetch = (async (input: unknown) => {
  const url = String(input);
  if (url.startsWith("https://auth.openai.com/")) {
    if (tokens !== null) return Response.json(tokens);
    console.log("asked");
    return new Promise<Response>(() => {});
  }
  if (!url.startsWith("https://chatgpt.com/")) throw new Error(`an unexpected request to ${url}`);
  return new Response(reply, { headers: { "content-type": "text/event-stream" } });
}) as typeof globalThis.fetch;

const env = () => undefined;
const { status, output, failure } = await runFlow(await loadFlow(flow, { env }), {}, { log, env, connections });
console.log(JSON.stringify([status, output ?? failure?.message]));
process.exit(0);
