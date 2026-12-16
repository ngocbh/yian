/**
 * A failed model call fails its AGENT with one code, however the node learns of it: from the HTTP
 * reply, from an error inside the stream, or, after a crash, from the `{kind, message}` its
 * `model_call` step recorded.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, describe, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import type { Env } from "../../src/defaults.ts";
import type { FailureCode } from "../../src/diagnostics.ts";
import { ERROR_KINDS, type ErrorKind, errorFromResponse, ProviderError } from "../../src/llm/errors.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { markModelFailure, modelFailureCode } from "../../src/nodes/agent/live.ts";
import { virtualScheduler } from "../../src/platform.ts";
import { advance, inspectRun, runFlow, type RunFlowOptions, type RunResult } from "../../src/run.ts";
import { NodeFailedRecord, NodeStepRecord, readRunLog } from "../../src/runtime/log.ts";
import type { JsonObject } from "../../src/typesys/json.ts";
import { crashAfter, serving, textReply } from "../helpers/run_state_fixtures.ts";
import { stubProvider, type StubReply } from "../helpers/stub_provider.ts";

const root = mkdtempSync(join(tmpdir(), "yian-failure-codes-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const CONFIG = { provider: "vllm", model: "m" };
const FLOW = `
id: codes
name: codes
nodes:
  writer: {kind: agent, prompt: hi, output: !str}
output: \${writer.output}
`;

/** The status each kind usually comes with, `null` for one no HTTP reply gives, and the code it fails its node with. */
const KINDS: Record<ErrorKind, [status: number | null, code: FailureCode]> = {
  auth: [401, "provider.auth"],
  permission: [403, "provider.auth"],
  not_found: [404, "node.execute"],
  rate_limit: [429, "provider.rate_limit"],
  quota: [402, "provider.quota"],
  overloaded: [529, "provider.unavailable"],
  bad_request: [400, "node.execute"],
  context_length: [400, "provider.context_length"],
  refused: [403, "provider.refused"],
  server: [500, "provider.unavailable"],
  timeout: [408, "provider.unavailable"],
  connection: [null, "provider.unavailable"],
  redirect: [307, "node.execute"],
  incomplete: [null, "provider.unavailable"],
  protocol: [200, "node.execute"],
};

/** An environment with no model retry, a private home and `vars`. */
function envOf(vars: Record<string, string> = {}): Env {
  const all = new Map(Object.entries({ YIAN_MODEL_RETRIES: "0", YIAN_AUTH_FILE: join(root, "auth.json"), ...vars }));
  return (name) => all.get(name);
}

/** What `result` says of its failure, but the traceback, which says where the error was made. */
function shown({ status, failure }: RunResult): unknown {
  return { status, failure: { ...failure!, traceback: null } };
}

/** The seq after the failed `model_call` step of the log at `log`, where its node's failure is. */
function afterFailedCall(log: string): number {
  const found = readRunLog(log).find(
    ({ record }) => record instanceof NodeStepRecord && record.step["kind"] === "model_call" && record.step["error"] !== undefined,
  );
  expect(readRunLog(log)[found!.seq + 1]!.record).toBeInstanceOf(NodeFailedRecord);
  return found!.seq + 1;
}

/**
 * Run `FLOW` with the options `host` makes, then run it again cut right after the failed model
 * call's step and resume it; return both results and the logs.
 */
async function liveAndResumed(
  host: () => Partial<RunFlowOptions>,
): Promise<{ live: RunResult; resumed: RunResult; log: string; cutLog: string }> {
  const dir = mkdtempSync(join(root, "run-"));
  const [log, cutLog] = [join(dir, "live.jsonl"), join(dir, "cut.jsonl")];
  const run = async (path: string) =>
    runFlow(await loadFlow(FLOW), {}, { llmConfig: CONFIG, env: envOf(), runId: "r", numWorkers: 0, ...host(), log: path } as RunFlowOptions);
  const live = await run(log);
  await crashAfter(afterFailedCall(log), () => run(cutLog));
  const { models, env = envOf(), scheduler } = host();
  const resumed = await advance({ log: cutLog, env, ...(models && { models }), ...(scheduler && { scheduler }) });
  return { live, resumed, log, cutLog };
}

describe("a failed call's code", () => {
  test.each(ERROR_KINDS.map((kind) => [kind, ...KINDS[kind]] as const))(
    "of kind %s is the same live and from its record",
    async (kind, status, code) => {
      const models: ScriptedModel[] = [];
      const host = () => {
        // A resume that called the model again would succeed.
        const model = new ScriptedModel([new ProviderError(kind, "It failed.", { status }), textReply("again")], CONFIG);
        models.push(model);
        return { models: serving(model), scheduler: virtualScheduler(0) };
      };
      const { live, resumed } = await liveAndResumed(host);
      expect([live.status, live.failure?.code, live.failure?.message]).toEqual(["failed", code, "It failed."]);
      expect(resumed.status).toBe("failed");
      expect(shown(resumed)).toEqual(shown(live));
      // The resume read the failure from the log.
      expect(models.at(-1)!.requests).toHaveLength(0);
    },
  );

  test("never depends on the status, so a record without one gives it too", () => {
    const bodies = [
      "",
      '{"error": {"message": "API_KEY_INVALID"}}',
      '{"error": {"message": "insufficient_quota overloaded context_length_exceeded"}}',
      '{"error": {"code": "content_filter", "message": "api_key_invalid"}}',
      '{"error": {"code": 403, "message": "No.", "metadata": {"error_type": "refusal"}}}',
      '{"error": {"code": 403, "message": "No.", "metadata": {"limit_source": "openrouter_key_limit"}}}',
    ];
    for (let status = 300; status < 600; status += 1) {
      for (const body of bodies) {
        const live = errorFromResponse(status, new Headers(), body, { provider: "p" });
        const recorded = new ProviderError(live.kind, live.message, { provider: "p" });
        for (const error of [live, recorded]) markModelFailure(error);
        expect([status, body, modelFailureCode(recorded)]).toEqual([status, body, modelFailureCode(live)]);
      }
    }
  });
});

describe("a provider's 403", () => {
  const CASES: [name: string, error: JsonObject & { message: string }, code: FailureCode][] = [
    ["a missing permission", { code: 403, message: "This key can't use the model." }, "provider.auth"],
    ["a spent budget", { code: 403, message: "Spent.", metadata: { limit_source: "openrouter_key_limit" } }, "provider.quota"],
    ["a refusal", { code: 403, message: "No.", metadata: { error_type: "refusal" } }, "provider.refused"],
  ];
  const WAYS: [how: string, reply: (error: JsonObject) => StubReply][] = [
    ["over HTTP", (error) => ({ status: 403, body: JSON.stringify({ error }) })],
    ["inside a stream", (error) => `data: ${JSON.stringify({ choices: [], error })}\n\n`],
  ];

  test.each(CASES.flatMap(([name, error, code]) => WAYS.map(([how, reply]) => ({ name, how, reply: reply(error), error, code }))))(
    "for $name, $how, has the same code live and after a crash",
    async ({ reply, error, code }) => {
      const stub = await stubProvider(["m"], () => reply);
      try {
        const env = envOf({ VLLM_BASE_URL: `${stub.url}/v1`, VLLM_API_KEY: "sk-stub-0123" });
        const { live, resumed } = await liveAndResumed(() => ({ env }));
        expect([live.failure?.code, resumed.failure?.code]).toEqual([code, code]);
        expect(live.failure!.message).toEndWith(error.message);
        expect(shown(resumed)).toEqual(shown(live));
        // One request for the live run and one for the cut one; the resume sent none.
        expect(stub.calls).toHaveLength(2);
      } finally {
        await stub.close();
      }
    },
  );
});

test("a log whose 403 failed its node as node.execute, as older yian wrote, keeps that code", async () => {
  const host = () => ({
    models: serving(new ScriptedModel([new ProviderError("permission", "Forbidden.")], CONFIG)),
    scheduler: virtualScheduler(0),
  });
  const { log } = await liveAndResumed(host);
  const text = readFileSync(log, "utf8").replaceAll('"code":"provider.auth"', '"code":"node.execute"');
  expect(text.split('"code":"node.execute"')).toHaveLength(2);
  writeFileSync(log, text);
  // Read from the records alone, then replayed with the flow.
  for (const options of [{}, { flow: await loadFlow(FLOW), env: envOf() }]) {
    const { status, failure } = inspectRun(log, options);
    expect([status, failure?.code]).toEqual(["failed", "node.execute"]);
  }
  expect((await advance({ log, env: envOf(), ...host() })).failure?.code).toBe("node.execute");
  expect(readFileSync(log, "utf8")).toBe(text);
});
