/** Reasoning that came over a connection goes back over that connection alone, whatever its provider. */

import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { collect } from "../../src/llm/events.ts";
import { type LeftOutReason, Message, Request, TextPart } from "../../src/llm/messages.ts";
import {
  ApiKeyCredentials,
  ConnectionStore,
  type Credentials,
  OAuthCredentials,
} from "../../src/llm_clients/auth/index.ts";
import { SUPPORTED_LLM_PROVIDERS } from "../../src/llm_clients/config.ts";
import { CHAT_APIS, takesApi } from "../../src/llm_clients/endpoints.ts";
import { chatModelFromConfig } from "../../src/llm_clients/factory.ts";
import { hostEnv } from "../helpers/mcp_helpers.ts";
import { recorder, type Sent, sse } from "../helpers/run_state_fixtures.ts";

const dir = mkdtempSync(join(tmpdir(), "yian-replay-connection-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const REASONING = "reasoning-of-work";

/** A reply in the format of the API `sent` went to: a text, after reasoning that only its sender may get back. */
function reply({ url }: Sent): string[] {
  const { pathname } = new URL(url);
  if (pathname.endsWith("/responses")) {
    const output = [
      { id: "rs_1", type: "reasoning", summary: [], encrypted_content: REASONING },
      { id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text: "Hi." }] },
    ];
    return sse([
      ...output.map((item, i): [string, Record<string, unknown>] => ["response.output_item.done", { output_index: i, item }]),
      ["response.completed", { response: { id: "resp_1", status: "completed", output } }],
    ]);
  }
  if (pathname.endsWith("/messages")) {
    const usage = { input_tokens: 1, output_tokens: 1 };
    const block = (index: number, start: object, delta: object): [string, Record<string, unknown>][] => [
      ["content_block_start", { index, content_block: start }],
      ["content_block_delta", { index, delta }],
      ["content_block_stop", { index }],
    ];
    return sse([
      ["message_start", { message: { id: "msg_1", type: "message", role: "assistant", model: "m", content: [], usage } }],
      ...block(0, { type: "thinking", thinking: "", signature: "" }, { type: "signature_delta", signature: REASONING }),
      ...block(1, { type: "text", text: "" }, { type: "text_delta", text: "Hi." }),
      ["message_delta", { delta: { stop_reason: "end_turn" }, usage }],
      ["message_stop", {}],
    ]);
  }
  if (pathname.endsWith(":streamGenerateContent")) {
    const content = { role: "model", parts: [{ text: "Hi.", thoughtSignature: REASONING }] };
    return [`data: ${JSON.stringify({ candidates: [{ index: 0, content, finishReason: "STOP" }] })}\n\n`];
  }
  if (pathname.endsWith("/api/chat")) {
    const message = { role: "assistant", content: "Hi.", thinking: REASONING };
    return [`${JSON.stringify({ model: "m", message, done: true, done_reason: "stop" })}\n`];
  }
  const delta = { role: "assistant", reasoning_content: REASONING, content: "Hi." };
  const chunk = { id: "c", object: "chat.completion.chunk", created: 0, model: "m", choices: [{ index: 0, delta, finish_reason: "stop" }] };
  return [`data: ${JSON.stringify(chunk)}\n\n`, "data: [DONE]\n\n"];
}

/** Each provider, with the API its call goes to where it serves two, and the subscription. */
const ROUTES: { provider: string; api?: string; method: "api_key" | "none" | "subscription" }[] = [
  ...SUPPORTED_LLM_PROVIDERS.flatMap((provider) => {
    const route = { provider, method: provider === "ollama" ? "none" : "api_key" } as const;
    return takesApi(provider) ? CHAT_APIS.map((api) => ({ ...route, api })) : [route];
  }),
  { provider: "openai", method: "subscription" },
];
/** The providers whose Chat Completions API takes a reply's reasoning back; every other API does. */
const CHAT_ECHOES = new Set(["deepseek"]);

const user = (text: string) => new Message({ role: "user", parts: [new TextPart(text)] });
let homes = 0;

describe.each(ROUTES)("$provider $api $method", ({ provider, api, method }) => {
  const model = provider === "openai" ? "gpt-5.5" : "m";

  /** Save the connections `work` and `home`, ask `work`, then ask `second` with its reply in the chat. */
  async function replayed(second: string) {
    const root = join(dir, String(homes++));
    // The store refuses a folder others can read.
    mkdirSync(root, { mode: 0o700 });
    const env = hostEnv(root, { OPENAI_API_VERSION: "2025-03-01-preview" });
    const store = new ConnectionStore(null, { env });
    for (const name of ["work", "home"]) {
      const token = { accessToken: `access-${name}`, refreshToken: `refresh-${name}`, expiresAt: 4_102_444_800, accountId: name };
      const credentials: Record<typeof method, Credentials | null> = {
        api_key: new ApiKeyCredentials(`sk-${name}`),
        subscription: new OAuthCredentials(token),
        none: null,
      };
      const endpoint = method === "subscription" ? undefined : `https://${name}.example`;
      await store.add(name, { provider, model, endpoint, credentials: credentials[method] });
    }
    const { requests, send } = recorder(reply);
    const degraded: LeftOutReason[] = [];
    const ask = async (connection: string, messages: Message[]) => {
      const config = { connection, provider, model, ...(api !== undefined && { api }) };
      const onReplayDegraded = (reason: LeftOutReason) => void degraded.push(reason);
      const built = await chatModelFromConfig(config, { env, connections: store, send, onReplayDegraded, onWarning: () => {} });
      return collect(built.stream(new Request({ messages })));
    };
    const { message } = await ask("work", [user("Hello.")]);
    await ask(second, [user("Hello."), message, user("Go on.")]);
    return { degraded, body: JSON.stringify(requests[1]!.body) };
  }
  const echoes = api !== "chat" || CHAT_ECHOES.has(provider);

  test("its own connection gets its reasoning back", async () => {
    const { degraded, body } = await replayed("work");
    expect(body.includes(REASONING)).toBe(echoes);
    expect(degraded).toEqual(echoes ? [] : ["unsupported"]);
  });

  test("another one never does", async () => {
    const { degraded, body } = await replayed("home");
    expect(body).toContain("Hi.");
    expect(body).not.toContain(REASONING);
    expect(degraded).toEqual(echoes ? ["other_account"] : ["unsupported"]);
  });
});
