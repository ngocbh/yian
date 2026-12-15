/**
 * A stub model provider that answers over HTTP on 127.0.0.1, for a test of which host a login's calls reach
 * on the runtime's own `fetch`: OpenAI's Responses API and Anthropic's Messages API, with their model lists.
 */

import * as http from "node:http";
import type { AddressInfo } from "node:net";

/** One request a stub got. */
export interface StubCall {
  path: string;
  /** Its `authorization` or `x-api-key` header, whichever it had. */
  auth: string | undefined;
  /** Its JSON body; null for a listing. */
  body: Record<string, unknown> | null;
}

/** A stub that listens. */
export interface StubProvider {
  /** Its URL, without a path. */
  readonly url: string;
  /** Each request so far, in order. */
  readonly calls: StubCall[];
  /** Drop every connection and stop listening. */
  close(): Promise<void>;
}

/** What a stub answers a request with: an event stream, sent 200, or an error's status and JSON body. */
export type StubReply = string | { status: number; body: string };

/**
 * Start a stub that lists `models` at `GET .../models` and answers each `POST` as `reply` says for it: with
 * an event stream in the format its path (`/responses` or `/v1/messages`) takes, or an error.
 */
export async function stubProvider(
  models: readonly string[],
  reply: (call: StubCall & { body: Record<string, unknown> }) => StubReply,
): Promise<StubProvider> {
  const calls: StubCall[] = [];
  const server = http.createServer(async (request, response) => {
    const path = request.url!.split("?")[0]!;
    const key = request.headers["x-api-key"];
    const auth = request.headers.authorization ?? (typeof key === "string" ? key : undefined);
    if (request.method === "GET" && path.endsWith("/models")) {
      calls.push({ path, auth, body: null });
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ data: models.map((id) => ({ id })), has_more: false }));
      return;
    }
    let sent = "";
    for await (const chunk of request.setEncoding("utf8")) sent += chunk;
    const call = { path, auth, body: JSON.parse(sent) as Record<string, unknown> };
    calls.push(call);
    const answer = reply(call);
    if (typeof answer === "string") {
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.end(answer);
    } else {
      response.writeHead(answer.status, { "content-type": "application/json" });
      response.end(answer.body);
    }
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}`,
    calls,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}
