/**
 * Process-local context for one AGENT invocation, the steps it records, and the run files its
 * replies' media go to.
 *
 * Knows about: diagnostics, events, llm capabilities, llm errors, llm events, llm executor, llm
 *              messages, llm_clients factory, nodes/base, nodes/contracts, platform, skills,
 *              tools, typesys, peer AGENT modules, node's crypto and node's fs.
 */

import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import { readFile, realpath } from "node:fs/promises";
import { join, resolve, sep } from "node:path";

import { reprText } from "../../diagnostics.ts";
import type { CalledConnection, ModelCallPurpose } from "../../events.ts";
import { modelProfile } from "../../llm/capabilities.ts";
import { ProviderError } from "../../llm/errors.ts";
import type { ChatModel } from "../../llm/events.ts";
import { RouteModel } from "../../llm/executor.ts";
import {
  type LeftOutReason,
  MediaPart,
  Message,
  NamedTool,
  type OnReplayDegraded,
  type Part,
  ReasoningPart,
  Request,
  Response,
  TextPart,
  Usage,
} from "../../llm/messages.ts";
import type { Connection } from "../../llm_clients/connection.ts";
import type { ModelAccess } from "../../llm_clients/factory.ts";
import { isSystemError, type Scheduler, syncFolder, warn } from "../../platform.ts";
import type { Skill } from "../../skills/catalog.ts";
import { type GatedSource, recordedSource } from "../../tools/gate.ts";
import type { ToolGrant } from "../../tools/grants.ts";
import type { ToolSet } from "../../tools/registry.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import { eventBytes, type JsonObject, logJson, oneLineJson } from "../../typesys/json.ts";
import { FileRef, jsonSafeText, type Type, type ValueRecord } from "../../typesys/values.ts";
import { type BackgroundMove, CapabilityFault, type NodeBackground, type NodeCaps, type ShownEnd, type SteerInbox } from "../base.ts";
import { CALLS_STARTED_STEP, type NodeSteps } from "../contracts.ts";
import type { CloserReason } from "./results.ts";
import { foldSteps, type NumberedStep, type SteerRender, type StepExchange, steerValues } from "./messages.ts";

/** The system prompt of an AGENT that authors none. */
export const DEFAULT_SYSTEM =
  "You are an analysis agent inside a larger workflow. Follow the instructions " +
  "precisely, use the available tools to gather any facts you need, and return " +
  "a clear, self-contained answer. Ask the user only through an explicitly granted tool.";

/**
 * The AGENT tool loop could not go on: a tool returned `pending()` outside a durable run, or the
 * host's `beforeToolCall` couldn't be asked about a call.
 */
export class AgentLoopError extends Error {
  override name = "AgentLoopError";
}

/** What the AGENT loop receives to run one invocation. */
export interface AgentRunContext {
  readonly nodeId: string;
  /** The rendered prompt's messages, after the system message; the last is the user's. */
  readonly messages: readonly Message[];
  /**
   * The tool grants, a text read as a name grant; the model sees a group's tools as
   * `<group>_<tool>`.
   */
  readonly tools: readonly (string | ToolGrant)[];
  /** The effective model config, or `null`. */
  readonly llmConfig: Readonly<Record<string, unknown>> | null;
  /**
   * Whether the start only replays: it opened interrupted after an earlier start called a model, so it binds
   * no connection and builds no model (`ReplayModel`), and `llmConfig` is the one that start recorded.
   */
  readonly replayOnly?: boolean;
  /** The node's declared output type; `null` passes the reply's text through. */
  readonly outputType: Type | null;
  /** The structured-reply corrections allowed after the first call. */
  readonly retries: number;
  /**
   * The model turns with tool calls that run; -1 means no cap. The reply at the cap runs none of
   * its calls, and one more model call answers.
   */
  readonly maxToolIterations: number;
  /** The host's stop; absent for direct loop tests. */
  readonly signal?: AbortSignal;
  /** The run's tools and groups, which `tools` grants from. */
  readonly toolset: ToolSet | null;
  /** The transient text sink; absent means no streaming. */
  readonly emitStream?: NodeCaps["emitStream"];
  /** The transient model and tool call observer sink. */
  readonly emitEvent?: NodeCaps["emitEvent"];
  /** The authored or default system text plus the skill listing. */
  readonly systemPrompt: string;
  /** The granted skills served by `load_skill`, sorted by name. */
  readonly skills: readonly Skill[];
  /** The steer inbox this invocation reads, and its interrupt signal; absent without `steer_inbox`. */
  readonly steerInbox?: SteerInbox;
  /** Renders each steer event to text (the agent's `render:`); absent for the default rendering. */
  readonly renderSteer?: SteerRender;
  /** The run's environment and model builder. */
  readonly models: ModelAccess;
  /** The credentials the built model's route sends, for scrubbing; `() => []` until it is built. */
  sent: () => readonly string[];
  /** This start's durable steps; absent for direct loop tests, which record nothing. */
  readonly steps?: NodeSteps;
  /** The clock model-retry waits run on; the real one when absent. */
  readonly scheduler?: Scheduler;
  /** A draw in [0, 1) for model-retry backoff jitter; `Math.random` when absent. */
  readonly random?: () => number;
  /** The run's folder, where its media files go (`writeRunFile`); `null` or absent without a log. */
  readonly runDir?: string | null;
  /** What calls in background mode reach this process through; absent outside a run that has it. */
  readonly background?: NodeBackground;
  /** Whether granted tools that declare `background:` may move a call to the background (`background_tools:`). */
  readonly backgroundTools?: boolean;
}

/** Return the credentials `ctx`'s model sends, or none when the read fails. */
export function sentCredentials(ctx: AgentRunContext): readonly string[] {
  try {
    return ctx.sent();
  } catch {
    // A failing read must not replace the error being scrubbed.
    return [];
  }
}

/** How one model call retries: the clock and jitter of its waits. */
export interface RetrySettings {
  readonly scheduler?: Scheduler;
  readonly random?: () => number;
}

/** The token counts a model call step records. */
type UsageCounts = Pick<Usage, "inputTokens" | "outputTokens" | "cacheReadTokens" | "cacheCreationTokens" | "reasoningTokens">;

/** What every `model_call` step records. Times are epoch milliseconds. */
interface CallFields {
  readonly purpose: ModelCallPurpose;
  readonly model: string;
  /** The request's digest (`requestSha256`). */
  readonly requestSha256: string;
  /** When the attempt started. */
  readonly startedAt: number;
  /** When the attempt's first event arrived; `null` before one did. */
  readonly firstTokenAt: number | null;
}

/** What a `model_call` step records of a call whose reply arrived. */
export interface ModelCallFields extends CallFields {
  /** The reply, its media in file form (`inlineToFile`). */
  readonly output: Message;
  readonly responseId: string | null;
  /** The provider's finish reason, or `interrupted` for a reply a host interrupt cut. */
  readonly finish: string | null;
  readonly usage: UsageCounts | null;
}

/** What a `model_call` step records of a failed attempt. */
export interface FailedCallFields extends CallFields {
  /** What arrived before the failure, or `null` before anything did. */
  readonly output: Message | null;
  /** The usage the provider reported before the failure, or `null`. */
  readonly usage: UsageCounts | null;
  /** Seconds until the retry, or `null` when the call is not retried. */
  readonly retryIn: number | null;
}

/** What a `tool_result` step records of one tool call. */
export interface ToolResultFields {
  /** The id of the call's `tool_call` part. */
  readonly callId: string;
  /** When the call started (epoch milliseconds); `null` for a call that never ran. */
  readonly startedAt: number | null;
  /** The text the model reads, exactly as its `ToolResultPart` holds it. */
  readonly output: string;
  readonly isError: boolean;
  /**
   * Set only on a result yian wrote in place of running the call: `skipped` for one a host
   * interrupt skipped, `refused` for one the host's `beforeToolCall` refused, `crashed` for one a
   * resume closed because its run was cut off before its result, `timed_out` for an `ask_user`
   * whose deadline passed, `interrupted` for a pending call a host interrupt closed.
   */
  readonly closed?: "skipped" | "refused" | CloserReason;
  /** The host's audit note on the call it let run (`beforeToolCall`); the model never reads it. */
  readonly note?: string | null;
  /**
   * The full message of the call's reported error, for the host, when the model read another
   * text in its place (`MODEL_TEXT`), such as an MCP server's stderr; the model never reads it.
   */
  readonly detail?: string | null;
  /** Set only on a call's yield: the facts of its move to the background, which open its handle. */
  readonly background?: YieldFields | null;
  /** The background calls whose ends the call's result shows (`BackgroundClaim.show`), which it settles. */
  readonly shows?: readonly ShownEnd[];
}

/** What a yield records of a call that moved to the background, which its record opens. */
export interface YieldFields {
  /** The call id, `<run>/<node>/<n>/<index>`. */
  readonly handle: string;
  /** The steer inbox the call's notes go to. */
  readonly inbox: string;
  /** The tool's name, as the model sees it. */
  readonly tool: string;
  /** The label the call's messages are signed with, such as `build 1`. */
  readonly label: string;
  /** The id of the process that runs the call. */
  readonly owner: string;
  readonly moved: BackgroundMove;
  /** Whether the call was cancelled as it moved; its yield then settles it. */
  readonly cancelled: boolean;
  /** The call's attempt as it moved: 1, or more for a call sent again after a cut. */
  readonly attempt: number;
}

/** A pending call as its `pending` step records it (`AgentSteps.pending`). */
export interface PendingFields {
  readonly callId: string;
  readonly tool: string;
  readonly toolCallId: string;
  readonly reply: number;
  readonly index: number;
  readonly deadline: string | null;
  /** A flow call's arguments; `null` or absent for any other call. */
  readonly flowArguments?: ValueRecord | null;
  /** The host's audit note on the call it let run (`beforeToolCall`); the model never reads it. */
  readonly note?: string | null;
}

/** A held call as its hold's `pending` step records it (`AgentSteps.hold`), before its tool runs. */
export interface HoldFields {
  readonly callId: string;
  readonly tool: string;
  readonly toolCallId: string;
  readonly reply: number;
  readonly index: number;
  /** Where its tool comes from, as the host's check was asked about it; the step keeps `recordedSource` of it. */
  readonly source: GatedSource;
  /** What the call acts on, as the host's check saw it (`GatedCall.target`); `null` for none. */
  readonly target: Readonly<JsonObject> | null;
  /** The last call of its concurrency group: the reply's calls after it wait until the hold is answered. */
  readonly groupEnd: number;
}

/** A tool call's result as an earlier start recorded it. */
export interface RecordedResult {
  readonly output: string;
  readonly isError: boolean;
  /** `skipped`, `crashed`, `timed_out` or `interrupted` for a result yian wrote in place of running the call, else `null`. */
  readonly closed: string | null;
}

/**
 * A model call an earlier start recorded, as `takeRecorded` gives it back: its reply, or the
 * error (`{kind, message}`, as recorded) it failed with, and the `n` of that step.
 */
export type RecordedCall =
  | { readonly n: number; readonly response: Response }
  | { readonly n: number; readonly failure: { readonly kind: string; readonly message: string } };

/** A steer read an earlier start recorded, as `takeRecordedSteers` gives it back: its step's `n` and the values it read. */
export interface RecordedSteer {
  readonly n: number;
  readonly values: readonly unknown[];
}

/** Attempts of a model call that an earlier start made and lost: their count, and the last one's wait. */
export interface PriorAttempts {
  readonly attempts: number;
  /** Seconds to wait before the next attempt. */
  readonly retryIn: number;
}

/**
 * Writes one AGENT start's steps through the engine's `NodeSteps`, each as a JSON object with a
 * `kind`: `model_call` for a model call that returned or an attempt that failed, `tool_result`
 * for a tool call's result. Each write returns the step's `n`, as the engine committed it. Without
 * engine steps (direct loop tests) it records nothing and numbers the steps itself.
 *
 * It also replays what earlier starts recorded (`NodeSteps.prior`), in order, grouped as
 * `foldSteps` groups them: each logical call is taken back (`takeRecorded`) in place of
 * calling the model, and the retried attempts after the last one are the next live call's
 * (`priorAttempts`). Each `tool_result` is found by its reply and its call id (`recordedResult`),
 * each hold and each host's `released` step by its call id (`recordedHold`, `recordedRelease`), and
 * how often a call started by its reply and its place in it (`recordedStarts`).
 * The `steer` steps before a logical call are handed back (`takeRecordedSteers`), in order, before
 * it, with the values the engine attached to each copy; those after the last call are handed back
 * after it. An `interrupted` step, the honor of a host interrupt, ends the replay where it was
 * written (`honored`). Steps of any other kind (`llm_config`, or a kind this version doesn't know)
 * are not the loop's and are skipped.
 */
export class AgentSteps {
  /** The run's folder, where reply media is stored; `null` without a log. */
  readonly runDir: string | null;
  readonly #steps: NodeSteps | undefined;
  readonly #clock: () => number;
  readonly #scrub: (error: unknown) => unknown;
  readonly #nodeId: string;
  #count = 0;
  /** The recorded logical calls, each its failed attempts then its reply or its last failure. */
  readonly #calls: readonly (readonly NumberedStep[])[];
  /** How many of `#calls` were taken. */
  #taken = 0;
  /** The retried failed attempts recorded after the last logical call. */
  #trailing: readonly NumberedStep[];
  /** The recorded tool results, by the `n` of the reply they answer, then by call id. */
  readonly #results: ReadonlyMap<number, StepExchange["results"]>;
  /** The `group_end` of each recorded hold, by its yian call id. */
  readonly #holds: ReadonlyMap<string, number>;
  /** The yian call ids the recorded `released` steps release. */
  readonly #released: ReadonlySet<string>;
  /** How many recorded `calls_started` steps name a call, by `<reply>/<index>`. */
  readonly #starts = new Map<string, number>();
  /** The `n` of the latest reply this start took or recorded, which its `tool_result` steps answer. */
  #reply: number | null = null;
  /** The result keys (`call_id`) of the `tool_result` steps this start wrote for `#reply`. */
  readonly #answered = new Set<string>();
  /** How many flow calls the node recorded, by flow: the next one's scope number. */
  readonly #flowCalls = new Map<string, number>();
  /** The recorded steer steps, by the index in `#calls` of the logical call they preceded. */
  readonly #steers: Map<number, readonly NumberedStep[]>;
  /** The `by` of a recorded `interrupted` step: the interrupt an earlier start honored, else `null`. */
  readonly #honored: number | null;
  /** The connection this start's calls use (`calledConnection`). */
  readonly #connection: CalledConnection | null;
  /** The messages of the current attempt's request, and what it went without, as `leftOut` was told. */
  #attempt: { messages: readonly Message[]; leftOut: Parameters<OnReplayDegraded>[] } = { messages: [], leftOut: [] };

  /**
   * @param steps This start's engine steps, or `undefined` to record nothing.
   * @param clock Epoch milliseconds, read for each recorded time.
   * @param runDir The run's folder, or `null`.
   * @param scrub Returns an error with every credential the call may have sent redacted.
   * @param nodeId The node, which a replay mismatch names.
   * @param connection The connection this start's calls use (`calledConnection`).
   */
  constructor(
    steps: NodeSteps | undefined,
    clock: () => number,
    runDir: string | null,
    scrub: (error: unknown) => unknown,
    nodeId: string,
    connection: CalledConnection | null = null,
  ) {
    this.#steps = steps;
    this.#connection = connection;
    this.#clock = clock;
    this.runDir = runDir;
    this.#scrub = scrub;
    this.#nodeId = nodeId;
    // Steps are numbered densely from 1 across the node's starts, so a step's `n` is its place.
    const { exchanges, open, honored } = foldSteps(steps?.prior ?? []);
    this.#calls = exchanges.map((exchange) => exchange.attempts);
    this.#trailing = open.attempts;
    this.#results = new Map(exchanges.map((exchange) => [exchange.attempts.at(-1)!.n, exchange.results]));
    const prior = steps?.prior ?? [];
    const holds = prior.filter((step) => step["kind"] === "pending" && step["held"] === true);
    this.#holds = new Map(holds.map((step) => [step["call_id"] as string, Number(step["group_end"])]));
    this.#released = new Set(prior.filter((step) => step["kind"] === "released").map((step) => step["call_id"] as string));
    for (const step of prior) {
      if (step["kind"] !== CALLS_STARTED_STEP) continue;
      for (const index of step["calls"] as readonly unknown[]) {
        const key = `${step["reply"]}/${index}`;
        this.#starts.set(key, (this.#starts.get(key) ?? 0) + 1);
      }
    }
    for (const step of prior) {
      if (step["kind"] !== "pending" || step["flow"] !== true) continue;
      const tool = step["tool"] as string;
      this.#flowCalls.set(tool, (this.#flowCalls.get(tool) ?? 0) + 1);
    }
    this.#steers = new Map(
      [...exchanges, open].flatMap((exchange, index) => (exchange.steers.length > 0 ? [[index, exchange.steers]] : [])),
    );
    this.#honored = honored === null ? null : Number(honored.step["by"]);
  }

  /**
   * Take the steer reads recorded before the next logical call, oldest first, once.
   *
   * @returns Each one's step `n` and the values the engine attached to the step's copy; empty when
   *   none was recorded there, or they were taken.
   * @throws CapabilityFault carrying a RangeError naming the node and the step when a step's copy
   *   has no values (`steerValues`): the steps came from somewhere other than the engine.
   */
  takeRecordedSteers(): RecordedSteer[] {
    const recorded = this.#steers.get(this.#taken) ?? [];
    this.#steers.delete(this.#taken);
    return recorded.map(({ n, step }) => {
      try {
        return { n, values: steerValues(step) };
      } catch (error) {
        const message = `node ${reprText(this.#nodeId)} step ${n}: ${(error as RangeError).message}; resume through the engine`;
        throw new CapabilityFault(new YianRangeError(message, { cause: error }));
      }
    });
  }

  /** Whether a steer read was recorded before the next logical call, which `takeRecordedSteers` would hand back. */
  hasRecordedSteer(): boolean {
    return this.#steers.has(this.#taken);
  }

  /**
   * Whether replay is over and recorded failed attempts continue the next call, so it retries a
   * recorded request and no steer joins it.
   */
  continuesCall(): boolean {
    return !this.replaying() && this.#trailing.length > 0;
  }

  /** Whether a recorded call is still to be taken, so the loop is replaying. */
  replaying(): boolean {
    return this.#taken < this.#calls.length;
  }

  /** The `by` of the `interrupted` step an earlier start wrote, or `null`: the loop ends there once replay is over. */
  honored(): number | null {
    return this.#honored;
  }

  /**
   * Take the next recorded call, in place of a model call for `purpose` whose request has digest
   * `digest`.
   *
   * @returns The reply as recorded (media in file form) or the recorded error of a call that
   *   failed, and its step's `n`; `null` once every recorded call was taken.
   * @throws CapabilityFault carrying a RangeError when the reply or an attempt before it recorded
   *   another purpose or digest: the host or the yian version rebuilds a different request, so
   *   the recorded reply doesn't answer it. Nothing is taken or written; the run stays resumable.
   */
  takeRecorded(purpose: string, digest: string): RecordedCall | null {
    const call = this.#calls[this.#taken];
    if (call === undefined) return null;
    this.#check(call, purpose, digest);
    this.#taken += 1;
    const { n, step } = call.at(-1)!;
    if (!Object.hasOwn(step, "error")) {
      this.#replied(n);
      return { n, response: recordedResponse(step) };
    }
    const { kind, message } = step["error"] as { kind: string; message: string };
    return { n, failure: { kind, message } };
  }

  /**
   * Take the failed attempts recorded after the last logical call, each to be retried, for the
   * first live call (`purpose`, digest `digest`) to continue: their count, and the last one's
   * `retry_in`.
   *
   * @returns `null` while replaying, without such attempts, or once they were taken.
   * @throws CapabilityFault as `takeRecorded`.
   */
  priorAttempts(purpose: string, digest: string): PriorAttempts | null {
    if (this.replaying() || this.#trailing.length === 0) return null;
    const trailing = this.#trailing;
    this.#check(trailing, purpose, digest);
    this.#trailing = [];
    // A whole number of seconds reads back from the log as an int.
    return { attempts: trailing.length, retryIn: Number(trailing.at(-1)!.step["retry_in"]) };
  }

  /**
   * Return the result an earlier start recorded for tool call `callId` of the reply whose
   * `model_call` step is `n`, or `null`.
   */
  recordedResult(n: number, callId: string): RecordedResult | null {
    const recorded = this.#results.get(n)?.get(callId);
    if (recorded === undefined) return null;
    const { step } = recorded;
    const closed = step["closed"];
    return {
      output: step["output"] as string,
      isError: step["is_error"] === true,
      closed: typeof closed === "string" ? closed : null,
    };
  }

  /**
   * Return how many times earlier starts started call `index` of the reply whose `model_call` step is
   * `n`: the `calls_started` steps naming it. A call with none never started.
   */
  recordedStarts(n: number, index: number): number {
    return this.#starts.get(`${n}/${index}`) ?? 0;
  }

  /**
   * Return the last call of the group of the hold an earlier start recorded for yian call
   * `callId` (its `group_end`), or `null` when none did.
   */
  recordedHold(callId: string): number | null {
    return this.#holds.get(callId) ?? null;
  }

  /** Whether a host recorded its release of yian call `callId`. */
  recordedRelease(callId: string): boolean {
    return this.#released.has(callId);
  }

  /**
   * Whether tool call `callId` of the reply whose `model_call` step is `n` has a result: one an
   * earlier start recorded, or one this start wrote.
   */
  hasResult(n: number, callId: string): boolean {
    return this.recordedResult(n, callId) !== null || (n === this.#reply && this.#answered.has(callId));
  }

  /** Throw the replay mismatch fault unless each of `steps` recorded `purpose` and `digest`. */
  #check(steps: readonly NumberedStep[], purpose: string, digest: string): void {
    for (const { n, step } of steps) {
      for (const [field, rebuilt] of [
        ["purpose", purpose],
        ["request_sha256", digest],
      ] as const) {
        const recorded = step[field];
        if (recorded === rebuilt) continue;
        throw new CapabilityFault(
          new YianRangeError(
            `node ${reprText(this.#nodeId)} step ${n}: recorded ${field} ${String(recorded)}, rebuilt ${rebuilt}; ` +
              "resume with the host that started the run",
          ),
        );
      }
    }
  }

  /**
   * Return the `n` the next step this start writes gets, so a call in flight can name its step
   * before writing it.
   */
  nextN(): number {
    return this.#steps === undefined ? this.#count + 1 : this.#steps.next;
  }

  /** Note that an attempt starts that sends `messages`, so `leftOut` is about them. */
  attempt(messages: readonly Message[]): void {
    this.#attempt = { messages, leftOut: [] };
  }

  /** Note what the current attempt's protocol left out of its messages, for the attempt's step. */
  leftOut(...said: Parameters<OnReplayDegraded>): void {
    this.#attempt.leftOut.push(said);
  }

  /** Return the clock's reading, in epoch milliseconds. */
  now(): number {
    return this.#clock();
  }

  /**
   * Write a call whose reply arrived as a `model_call` step: `purpose`, `model`, `connection`,
   * `request_sha256`, `started_at`, `first_token_at`, `reasoning_left_out` when the request went without
   * some, `output` (`yian.message.v1`), `response_id`, `finish` and `usage`.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  modelCall(call: ModelCallFields, options?: { settled?: boolean }): number {
    // The reducer rebuilds new_messages purely, so it can't warn; the drop is reported here, live.
    // Without steps the engine writes no messages commit, so nothing is dropped.
    if (this.#steps !== undefined && call.purpose === "chat") {
      const media = call.output.parts.filter((part): part is MediaPart => part instanceof MediaPart && part.file === null);
      if (media.some((part) => part.data !== null)) {
        warn(
          `node ${reprText(this.#nodeId)} replied with media given inline, not as a run-folder file ` +
            "(a run without a log keeps a reply's media inline); new_messages leaves it out",
        );
      }
      if (media.some((part) => part.url !== null)) {
        warn(
          `node ${reprText(this.#nodeId)} replied with media given by URL, not as a run-folder file; ` +
            "new_messages leaves it out",
        );
      }
    }
    const n = this.#record(
      {
        ...this.#callStep(call),
        output: call.output.toJSON(),
        response_id: call.responseId,
        finish: call.finish,
        usage: usageStep(call.usage),
      },
      options,
    );
    this.#replied(n);
    return n;
  }

  /** Note that the reply of `model_call` step `n` is the one later `tool_result` steps answer. */
  #replied(n: number): void {
    this.#reply = n;
    this.#answered.clear();
  }

  /**
   * Write a failed attempt as a `model_call` step: the fields `modelCall` writes up to
   * `reasoning_left_out`, `output` (what arrived, media stored as run files; `null` when nothing did
   * or it can't be stored), `usage`, `error` (`{kind, message}`: a `ProviderError`'s kind, else
   * the error's name; the message scrubbed) and `retry_in`.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  failedModelCall(call: FailedCallFields, error: unknown): number {
    let output: JsonObject | null = null;
    try {
      output = call.output === null ? null : inlineToFile(call.output, this.runDir).toJSON();
    } catch {
      // Media that can't be stored must not replace the call's own error.
    }
    return this.#record({
      ...this.#callStep(call),
      output,
      usage: usageStep(call.usage),
      error: errorStep(this.#scrub(error)),
      retry_in: call.retryIn,
    });
  }

  /**
   * Write that `calls`, places among the tool calls of the reply whose `model_call` step is `n`,
   * start now, together, as a `calls_started` step. It is on disk when this returns.
   *
   * @throws Whatever `NodeSteps.record` throws: then none of them may start.
   */
  callsStarted(n: number, calls: readonly number[]): void {
    this.#record({ kind: CALLS_STARTED_STEP, reply: BigInt(n), calls: calls.map(BigInt) });
  }

  /**
   * Write a tool call's result as a `tool_result` step: `call_id`, `started_at`, `output`,
   * `is_error`, and `closed`, `note`, `detail`, a yield's `background` and the ends it `shows`
   * when given.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  toolResult(result: ToolResultFields, options?: { settled?: boolean }): number {
    const step: ValueRecord = {
      kind: "tool_result",
      call_id: result.callId,
      started_at: result.startedAt === null ? null : recordTime(result.startedAt),
      output: result.output,
      is_error: result.isError,
    };
    if (result.closed !== undefined) step["closed"] = result.closed;
    if (result.note != null) step["note"] = result.note;
    if (result.detail != null) step["detail"] = result.detail;
    // An int is written as one.
    if (result.background != null) step["background"] = { ...result.background, attempt: BigInt(result.background.attempt) };
    if (result.shows !== undefined && result.shows.length > 0) step["shows"] = result.shows.map(({ handle, outcome }) => ({ handle, outcome }));
    const n = this.#record(step, options);
    this.#answered.add(result.callId);
    return n;
  }

  /**
   * Write a call whose handler returned `pending()` as a `pending` step: `call_id` (the yian call
   * id), `tool`, `tool_call_id`, `reply` (the reply's `model_call` step `n`), `index` (the call's
   * place among the reply's tool calls), `deadline` (a record time) for an `ask_user` with a
   * timeout, and the host's `note` when given. A flow tool's call adds `flow: true`, its
   * `arguments`, which its scope starts with, and that `scope`'s callsite, `<node>/<flow>#<k>`, `k`
   * counting the node's calls of the flow.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  pending(call: PendingFields): number {
    const step = this.#pendingStep(call);
    const n = this.#record(step, { settled: true });
    if (step["flow"] === true) this.#flowCalls.set(call.tool, (this.#flowCalls.get(call.tool) ?? 0) + 1);
    return n;
  }

  /**
   * Write a call the host's check held as a hold's `pending` step: `call_id`, `tool`,
   * `tool_call_id`, `reply` and `index`, as `pending` writes them, then `held: true`, its `source`,
   * its `target` when it has one, and `group_end`. It is written before the call's tool runs, so it
   * isn't settled: once the run stops it isn't written.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  hold(call: HoldFields): number {
    return this.#record(this.#holdStep(call));
  }

  /**
   * Return why `call`'s hold can't be recorded: its step is over the run's `YIAN_MAX_EVENT_BYTES`,
   * as a large target can make it; `null` when it fits.
   */
  holdTooLarge(call: HoldFields): string | null {
    const max = this.#steps?.maxEventBytes;
    const size = eventBytes(this.#holdStep(call));
    if (max === undefined || size <= max) return null;
    return `its target makes a hold of ${size} bytes, over the run's limit of ${max} (YIAN_MAX_EVENT_BYTES)`;
  }

  /** The hold's `pending` step `hold` writes for `call`. */
  #holdStep(call: HoldFields): ValueRecord {
    const { callId, tool, toolCallId, reply, index, source, target, groupEnd } = call;
    return {
      kind: "pending",
      call_id: callId,
      tool,
      tool_call_id: toolCallId,
      reply: BigInt(reply),
      index: BigInt(index),
      held: true,
      source: recordedSource(source),
      ...(target === null ? {} : { target: target as ValueRecord }),
      group_end: BigInt(groupEnd),
    };
  }

  /**
   * Return why `call`'s `pending` step can't be recorded: it is over the run's
   * `YIAN_MAX_EVENT_BYTES`, as a flow call's large arguments can make it; `null` when it fits. The
   * size counts the host's note, which the text says, so the model knows it isn't all its own.
   */
  pendingTooLarge(call: PendingFields): string | null {
    const max = this.#steps?.maxEventBytes;
    const size = eventBytes(this.#pendingStep(call));
    if (max === undefined || size <= max) return null;
    const note = call.note == null ? "" : ` with the host's ${new TextEncoder().encode(call.note).length}-byte note on it`;
    return `Arguments for ${call.tool} make a call of ${size} bytes${note}, over the run's limit of ${max} (YIAN_MAX_EVENT_BYTES); send less.`;
  }

  /** The `pending` step `pending` writes for `call`. */
  #pendingStep(call: PendingFields): ValueRecord {
    const { callId, tool, toolCallId, reply, index, deadline, flowArguments = null, note } = call;
    const step: ValueRecord = {
      kind: "pending",
      call_id: callId,
      tool,
      tool_call_id: toolCallId,
      reply: BigInt(reply),
      index: BigInt(index),
    };
    if (deadline !== null) step["deadline"] = deadline;
    if (note != null) step["note"] = note;
    if (flowArguments === null) return step;
    step["flow"] = true;
    step["arguments"] = flowArguments;
    step["scope"] = `${this.#nodeId}/${tool}#${this.#flowCalls.get(tool) ?? 0}`;
    return step;
  }

  /**
   * Write the honor of a host interrupt as an `interrupted` step: `by`, the seq of the
   * `interrupted` record.
   *
   * @returns The step's `n`.
   * @throws Whatever `NodeSteps.record` throws.
   */
  interrupted(by: number): number {
    return this.#record({ kind: "interrupted", by: BigInt(by) });
  }

  /** The fields every `model_call` step starts with. */
  #callStep(call: CallFields): ValueRecord {
    const leftOut = this.#reasoningLeftOut();
    return {
      kind: "model_call",
      purpose: call.purpose,
      model: call.model,
      connection: this.#connection === null ? null : { ...this.#connection },
      request_sha256: call.requestSha256,
      started_at: recordTime(call.startedAt),
      first_token_at: call.firstTokenAt === null ? null : recordTime(call.firstTokenAt),
      ...(leftOut.length > 0 && { reasoning_left_out: leftOut }),
    };
  }

  /**
   * The `reasoning_left_out` of the current attempt's step: for each reason, the messages that hold
   * `reasoning` parts and went without some, numbered from 0 after the system prompt, or `null` for
   * every one. A message without reasoning that loses other replay state, such as a text's id, isn't listed.
   */
  #reasoningLeftOut(): { reason: LeftOutReason; messages: bigint[] | null }[] {
    const { messages, leftOut } = this.#attempt;
    const every = leftOut.find(([, place]) => place === null);
    if (every !== undefined) return [{ reason: every[0], messages: null }];
    const first = messages[0]?.role === "system" ? 1 : 0;
    const listed = new Map<LeftOutReason, bigint[]>();
    for (const [reason, place] of leftOut) {
      if (!messages[place!]?.parts.some((part) => part instanceof ReasoningPart)) continue;
      if (!listed.has(reason)) listed.set(reason, []);
      listed.get(reason)!.push(BigInt(place! - first));
    }
    return [...listed].map(([reason, places]) => ({ reason, messages: places }));
  }

  #record(step: ValueRecord, options?: { settled?: boolean }): number {
    return this.#steps === undefined ? ++this.#count : this.#steps.record(step, options);
  }
}

/** Return the connection an agent start's bound `config` calls through (`bindStart`), or `null` for none. */
export function calledConnection(config: Readonly<Record<string, unknown>> | null): CalledConnection | null {
  const bound = config?.["_connection"] as Connection | null | undefined;
  return bound == null ? null : { name: config!["connection"] as string, id: bound.id };
}

/** Return epoch milliseconds `ms` as a record time, such as `2026-10-20T14:02:11.123Z`. */
function recordTime(ms: number): string {
  return new Date(ms).toISOString();
}

/** Return the recorded token counts of `usage` (ints; `null` where unreported), or `null`. */
function usageStep(usage: UsageCounts | null): ValueRecord | null {
  if (usage === null) return null;
  const count = (value: number | null) => (value === null ? null : BigInt(value));
  return {
    input_tokens: count(usage.inputTokens),
    output_tokens: count(usage.outputTokens),
    cache_read_tokens: count(usage.cacheReadTokens),
    cache_creation_tokens: count(usage.cacheCreationTokens),
    reasoning_tokens: count(usage.reasoningTokens),
  };
}

/**
 * Return a failed call's recorded error: its kind (a `ProviderError`'s kind, else the error's name) and
 * message, lone surrogates as `?`.
 */
function errorStep(error: unknown): { kind: string; message: string } {
  const kind = error instanceof ProviderError ? error.kind : error instanceof Error ? error.name : typeof error;
  const message = error instanceof Error ? error.message : String(error);
  return { kind: jsonSafeText(kind), message: jsonSafeText(message) };
}

/** Return the reply a successful `model_call` step recorded, as a `Response`. */
export function recordedResponse(step: ValueRecord): Response {
  const usage = step["usage"] as ValueRecord | null;
  const count = (value: unknown) => (value == null ? null : Number(value));
  return new Response({
    message: Message.fromJSON(step["output"]),
    usage:
      usage === null
        ? null
        : new Usage({
            inputTokens: Number(usage["input_tokens"]),
            outputTokens: Number(usage["output_tokens"]),
            // The step doesn't record the total; the provider's is the sum of these two.
            totalTokens: Number(usage["input_tokens"]) + Number(usage["output_tokens"]),
            cacheReadTokens: count(usage["cache_read_tokens"]),
            // Absent from a step an older version wrote.
            cacheCreationTokens: count(usage["cache_creation_tokens"]),
            reasoningTokens: count(usage["reasoning_tokens"]),
          }),
    finishReason: step["finish"] as string | null,
    responseId: step["response_id"] as string | null,
  });
}

/** Unwind before starting another external effect once the host stopped the invocation. */
export function checkStopped(ctx: Pick<AgentRunContext, "signal">): void {
  ctx.signal?.throwIfAborted();
}

// --------------------------------------------------------------------------------------- //
// The host interrupt on replay. A replaying loop never reads the interrupt: the recorded calls
// already happened. A recorded honor step ends it at the same point.
// --------------------------------------------------------------------------------------- //

/**
 * Whether the loop is to honor a host interrupt now, as it reads it between effects: never while
 * `steps` is replaying, since the recorded calls already happened; once replay is over, when an
 * earlier start recorded its honor or the interrupt signal aborted.
 */
export function interruptRequested(interrupt: AbortSignal | undefined, steps: AgentSteps): boolean {
  return !steps.replaying() && (steps.honored() !== null || interrupt?.aborted === true);
}

/**
 * Return the digest a `model_call` step records for `request`: the SHA-256 of the `logJson` text
 * (canonical layout; ints of any size, so a long int argument hashes) of its messages, tools,
 * tool choice, parallel tool calls and output format. Media is hashed in the form the request
 * holds it, the file form for a reply.
 */
export function requestSha256(request: Request): string {
  return new RequestDigest().digest(request);
}

// The log JSON of a request opens with its messages: `logJson` sorts keys, and the other keys sort
// after `messages`. A message object has three keys or more, so none is written escaped.
const MESSAGES_OPEN = '{"messages":[';

/**
 * Takes the digests of a series of requests, each the one `requestSha256` gives.
 *
 * A request whose messages start with the last request's messages, the same objects, hashes only
 * the messages it adds, so a growing tool loop serializes each message once; any other request
 * hashes all of its messages.
 */
export class RequestDigest {
  /** The messages hashed so far, the last request's. */
  #messages: readonly Message[] = [];
  /** The hash of `MESSAGES_OPEN` and the log JSON of `#messages`, comma separated. */
  #hash = createHash("sha256").update(MESSAGES_OPEN, "utf8");

  /** Return the digest a `model_call` step records for `request`. */
  digest(request: Request): string {
    const { messages } = request;
    const extending =
      messages.length >= this.#messages.length && this.#messages.every((message, i) => messages[i] === message);
    const from = extending ? this.#messages.length : 0;
    // All new messages are serialized before any is hashed, so one that can't be leaves the state as it was.
    const texts = messages.slice(from).map((message, i) => {
      const text = logJson(message.toJSON());
      return from + i === 0 ? text : `,${text}`;
    });
    if (!extending) this.#hash = createHash("sha256").update(MESSAGES_OPEN, "utf8");
    for (const text of texts) this.#hash.update(text, "utf8");
    this.#messages = messages;
    const choice = request.toolChoice;
    const format = request.outputFormat;
    const rest = logJson({
      tools: request.tools.map((tool) => ({
        name: tool.name,
        description: tool.description,
        parameters: tool.parameters,
        strict: tool.strict,
      })),
      tool_choice: choice instanceof NamedTool ? { name: choice.name } : choice,
      parallel_tool_calls: request.parallelToolCalls,
      output_format: format === null ? null : { name: format.name, schema: format.schema, strict: format.strict },
    });
    // `rest` without its opening brace continues the request's object after its messages.
    return this.#hash.copy().update(`],${rest.slice(1)}`, "utf8").digest("hex");
  }
}

// --------------------------------------------------------------------------------------- //
// Media files
// --------------------------------------------------------------------------------------- //

// The extensions of the media types models send; any other type is stored as `.bin`.
const MEDIA_EXTENSIONS: ReadonlyMap<string, string> = new Map([
  ["image/png", "png"],
  ["image/jpeg", "jpg"],
  ["image/gif", "gif"],
  ["image/webp", "webp"],
  ["image/svg+xml", "svg"],
  ["audio/wav", "wav"],
  ["audio/mpeg", "mp3"],
  ["application/pdf", "pdf"],
  ["text/plain", "txt"],
]);

/**
 * Store `bytes` as a file of the run in folder `dir` and return its reference.
 *
 * The file is `<dir>/media/<sha256>.<ext>`, mode 0600, in a `media` folder made with mode 0700
 * (`dir` must exist); `ext` follows `mime` (`.bin` when unknown). The same bytes of the same type
 * keep one file. The file and the folder are synced before this returns, so a record naming the
 * file can be written next.
 *
 * @returns The file's reference: its path relative to the run folder (`media/<sha256>.<ext>`) as
 *   `uri`, so it still holds when the folder is copied elsewhere; `mime`; and its file name as `name`.
 * @throws Error, writing no file, when `media` exists but isn't a folder (a symlink included), or,
 *   on POSIX, is another user's or its group or others can write it.
 */
export function writeRunFile(dir: string, bytes: Uint8Array, mime: string): FileRef {
  const media = resolve(dir, "media");
  try {
    fs.mkdirSync(media, { mode: 0o700 });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
  }
  // A `media` already there may not be ours (a log in a shared folder such as /tmp): a symlink
  // would lead writes out, which `fileToInline` then refuses to read, and another writer could
  // swap the bytes a step names.
  const info = fs.lstatSync(media);
  const refused = (why: string) => new Error(`the run's media folder ${media} ${why}; give the run a folder of its own`);
  if (!info.isDirectory()) throw refused("is not a folder");
  // Owner and mode are checked only on POSIX: Windows has no `getuid`, and its modes read 0o666.
  const uid = process.getuid?.();
  if (uid !== undefined && (info.uid !== uid || (info.mode & 0o022) !== 0)) {
    throw refused("is another user's or others can write it");
  }
  // A new `media` entry is durable only once the run folder holding it is synced. Synced every
  // time: a crash after an earlier call made `media` may have left the folder unsynced.
  syncFolder(resolve(dir));
  const ext = MEDIA_EXTENSIONS.get(mime.split(";")[0]!.trim().toLowerCase()) ?? "bin";
  const name = `${createHash("sha256").update(bytes).digest("hex")}.${ext}`;
  const path = join(media, name);
  // Two writers of the same bytes are harmless: each renames its own complete copy into place.
  if (!fs.existsSync(path)) {
    // Written under a temporary name and renamed, so a crash never leaves a short file at `path`.
    const temporary = join(media, `.${name}.${randomBytes(8).toString("hex")}`);
    try {
      const fd = fs.openSync(temporary, "wx", 0o600);
      try {
        let offset = 0;
        while (offset < bytes.length) offset += fs.writeSync(fd, bytes, offset);
        fs.fsyncSync(fd);
      } finally {
        fs.closeSync(fd);
      }
      fs.renameSync(temporary, path);
    } finally {
      if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
    }
  }
  syncFolder(media);
  return new FileRef({ uri: `media/${name}`, mime, name });
}

/**
 * Return the bytes of a media part's base64 `data`.
 *
 * @throws RangeError when `data` isn't base64 (padding may be left out; url-safe letters,
 *   whitespace and line breaks are refused), since decoding it anyway would store, and later
 *   send, different bytes.
 */
function base64Bytes(data: string, mime: string): Buffer {
  const bytes = Buffer.from(data, "base64");
  if (bytes.toString("base64").replace(/=+$/, "") !== data.replace(/=+$/, "")) {
    throw new YianRangeError(`${mime} media data isn't base64`);
  }
  return bytes;
}

/** Return `message` with `parts` in place of its parts, everything else kept. */
function withParts(message: Message, parts: readonly Part[]): Message {
  return new Message({
    role: message.role,
    parts,
    author: message.author,
    protocol: message.protocol,
    providerPayload: message.providerPayload,
  });
}

/**
 * Return `message` with each inline (`data`) media part stored as a run file under `dir` and
 * given in its file form; its type, name and payload stay.
 *
 * A message without inline media, or any message when `dir` is `null` (a run without a log), is
 * returned as is.
 *
 * @throws RangeError when a part's `data` isn't base64; nothing is stored then.
 */
export function inlineToFile(message: Message, dir: string | null): Message {
  if (dir === null || !message.parts.some((part) => part instanceof MediaPart && part.data !== null)) return message;
  // Every part is decoded before any file is written.
  const decoded = message.parts.map((part) =>
    part instanceof MediaPart && part.data !== null ? base64Bytes(part.data, part.mime) : null,
  );
  const parts = message.parts.map((part, index) => {
    const bytes = decoded[index];
    if (!(part instanceof MediaPart) || bytes == null) return part;
    return new MediaPart({
      mime: part.mime,
      file: writeRunFile(dir, bytes, part.mime),
      name: part.name,
      providerPayload: part.providerPayload,
    });
  });
  return withParts(message, parts);
}

/**
 * Read the media file `uri` names, resolved against the run folder `runDir`.
 *
 * @returns The file's bytes.
 * @throws RangeError (as a rejection) when `uri`, as written or with symlinks followed, names no
 *   path inside the run's `media` folder (an absolute path elsewhere, a `..` escape, the log, a
 *   symlink out, or a `media` folder that is itself a symlink).
 * @throws Error (as a rejection, code `ENOENT`) when the file doesn't exist.
 * @throws Error (as a rejection) naming the path for any other failed read.
 */
export async function readRunFile(runDir: string, uri: string): Promise<Buffer> {
  const path = resolve(runDir, uri);
  const outside = new YianRangeError(`media file ${uri} is not inside the run's media folder`);
  // Checked on the path as written first, so an escaping uri is refused whether or not it exists.
  if (!path.startsWith(resolve(runDir, "media") + sep)) throw outside;
  try {
    // Then on real paths, with only the run folder resolved, so neither a symlinked `media`
    // folder nor a symlink inside it can lead a read out of the folder.
    const media = join(await realpath(runDir), "media");
    const real = await realpath(path);
    if (!real.startsWith(media + sep)) throw outside;
    return await readFile(real);
  } catch (error) {
    if (error instanceof RangeError) throw error;
    const wrapped = new Error(`media file ${path} can't be read: ${error instanceof Error ? error.message : String(error)}`, {
      cause: error,
    });
    throw isSystemError(error) && error.code === "ENOENT" ? Object.assign(wrapped, { code: "ENOENT" }) : wrapped;
  }
}

/**
 * Return `request` with each file media part given its bytes inline (`data`, read from the
 * file's `uri` resolved against the run folder `runDir`); its type, name and payload stay. This
 * is the form sent to a provider, so provider adapters never see a file reference.
 *
 * A request without file media is returned as is.
 *
 * @throws RangeError (as a rejection) when a `uri`, as written or with symlinks followed, names
 *   no path inside the run's `media` folder (an absolute path elsewhere, a `..` escape, the log, a
 *   symlink out, or a `media` folder that is itself a symlink).
 * @throws Error (as a rejection) naming the path when a file can't be read.
 */
export async function fileToInline(request: Request, runDir: string): Promise<Request> {
  const filed = (part: Part): part is MediaPart => part instanceof MediaPart && part.file !== null;
  if (!request.messages.some((message) => message.parts.some(filed))) return request;
  const messages: Message[] = [];
  for (const message of request.messages) {
    if (!message.parts.some(filed)) {
      messages.push(message);
      continue;
    }
    const parts: Part[] = [];
    for (const part of message.parts) {
      if (!filed(part)) {
        parts.push(part);
        continue;
      }
      const bytes = await readRunFile(runDir, part.file!.uri);
      parts.push(
        new MediaPart({
          mime: part.mime,
          data: bytes.toString("base64"),
          name: part.name,
          providerPayload: part.providerPayload,
        }),
      );
    }
    messages.push(withParts(message, parts));
  }
  return new Request({
    messages,
    tools: request.tools,
    toolChoice: request.toolChoice,
    parallelToolCalls: request.parallelToolCalls,
    outputFormat: request.outputFormat,
  });
}

/**
 * Return `request` with each image replaced by a note naming it when `model` is a `RouteModel`
 * whose profile takes no image input; every other part and message field stays. The note names
 * the part's own name, else its file's, else just "image". A model that isn't a `RouteModel`, such
 * as a host's own, and a request with no image get `request` as is.
 */
export function noteUnreadImages(request: Request, model: ChatModel): Request {
  if (!(model instanceof RouteModel) || modelProfile(model.protocol.name, model.model).imageInput) return request;
  const isImage = (part: Part): part is MediaPart => part instanceof MediaPart && part.mime.toLowerCase().startsWith("image/");
  if (!request.messages.some((message) => message.parts.some(isImage))) return request;
  const note = (part: MediaPart) => {
    const name = part.name ?? part.file?.name ?? null;
    const shown = name === null ? "image" : oneLineJson(JSON.stringify(name));
    return new TextPart(`ERROR: Cannot read ${shown} (this model does not support image input). Inform the user.`);
  };
  const messages = request.messages.map((message) =>
    message.parts.some(isImage) ? withParts(message, message.parts.map((part) => (isImage(part) ? note(part) : part))) : message,
  );
  return new Request({
    messages,
    tools: request.tools,
    toolChoice: request.toolChoice,
    parallelToolCalls: request.parallelToolCalls,
    outputFormat: request.outputFormat,
  });
}

/** The text an image too old for a request's image budget is replaced with (`boundImages`). */
export const IMAGE_REMOVED =
  "[An image was removed here to keep the request under its size budget. The model no longer sees it: " +
  "don't describe it from memory; ask for it again if it is needed.]";

/**
 * Return `request` with its oldest inline images replaced by `IMAGE_REMOVED` once their base64
 * bytes pass `most`, until at most `target` (capped at `most`) remain; every other part and
 * message field stays. URL images and media that isn't an image never count and stay.
 *
 * The images are replayed in order and the cut moves only when the kept bytes pass `most`, so
 * a new image moves it every `most - target` bytes, not on every request: the replaced prefix,
 * and with it a provider's prompt cache, stays the same between cuts.
 *
 * A request whose images stay within `most` is returned as is.
 */
export function boundImages(request: Request, most: number, target: number): Request {
  const counted = (part: Part): part is MediaPart =>
    part instanceof MediaPart && part.data !== null && part.mime.toLowerCase().startsWith("image/");
  const sizes = request.messages.flatMap((message) => message.parts.filter(counted).map((part) => part.data!.length));
  const low = Math.min(target, most);
  let cut = 0;
  let kept = 0;
  for (const size of sizes) {
    kept += size;
    if (kept <= most) continue;
    while (kept > low) kept -= sizes[cut++]!;
  }
  if (cut === 0) return request;
  let index = 0;
  const messages = request.messages.map((message) => {
    if (index >= cut || !message.parts.some(counted)) return message;
    const parts = message.parts.map((part) => (counted(part) && index++ < cut ? new TextPart(IMAGE_REMOVED) : part));
    return withParts(message, parts);
  });
  return new Request({
    messages,
    tools: request.tools,
    toolChoice: request.toolChoice,
    parallelToolCalls: request.parallelToolCalls,
    outputFormat: request.outputFormat,
  });
}
