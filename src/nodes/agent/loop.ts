/**
 * The AGENT loop: drive only newly returned model calls using current grants.
 *
 * A structured agent without tools or skills makes a single structured call; any other agent runs
 * the chat loop until the model answers (without tools or skills, every reply is an answer).
 *
 * A reply's tool calls run in groups: consecutive calls that are safe to run together
 * start together, an unsafe call runs alone, and results commit in call order whatever order the
 * calls finish in. Every call gets a result. The model's mistakes (unparsed arguments, a name it
 * wasn't granted, arguments that fail their check) never reach a tool: each gets an error result
 * the model reads, and the loop goes on. At `maxToolIterations`, a reply that still calls tools
 * runs none of them: each call gets the cap's error result (`toolLimitText`), and the model answers
 * once more, reading no steer. That reply is the last: calls it still makes get the same result,
 * and its text is the answer. A host interrupt pending when such a reply arrives skips its calls
 * instead, as it does any reply's. A reply the provider cut off at the token limit with no call
 * whose arguments parsed is no answer: the node fails with `OutputTruncatedError`.
 *
 * Each model call is written as a `model_call` step before anything acts on its reply, and each
 * tool result as a `tool_result` step as soon as that call finishes, before the next model call
 * (`AgentSteps`). Right before calls start, a `calls_started` step names them, so a call none names
 * never started. A resumed start replays them: each recorded reply is taken in place of its model
 * call, and each tool call with a recorded result gets it without running. A replayed call with no
 * result waits on while the run still holds it open, or is closed with the word of the record that
 * closed it. Else, one that never started runs as live, and one that did, which a crash or a stop cut
 * off, is sent again when its tool is resumable, or closed `crashed`: its outcome is unknown. A
 * capped reply's calls get the cap's result, or skips, as its first recorded result shows. Live
 * calls follow the last recorded one.
 *
 * A tool call whose handler returns `pending()` is written as a `pending` step, which registers it
 * with the run under its call id `<run>/<node>/<n>/<index>`; the reply's other calls still run, and
 * then the loop returns `Pending` naming every call of the reply that pended. A host's `complete`
 * writes the call's `tool_result`; the woken agent replays and calls the model with every result.
 * A call the host's check holds (`beforeToolCall` gives `pending()`) is registered the same way, by
 * a hold step written before its tool runs, and its tool never runs: `complete` gives the model
 * its result. The calls before it and in its group run; the reply's later calls wait until every
 * hold is answered, then run as live, checked and asked about again. An interrupt closes a hold,
 * whose closer reads as skipped, and skips the waiting calls. A hold the host releases runs as the
 * model asked it, checked again but never asked about again, under its call id. An interrupt before
 * it starts skips it.
 *
 * An agent with a steer inbox reads it at the top of each iteration (a recorded `steer` step) and
 * stops at a host interrupt of that inbox between effects, while a model call waits for its reply
 * to start (aborting the request), or before a later chunk of a streamed reply: the cut reply keeps
 * its text so far, calls not started are skipped, the reply's pending calls get `interrupted`
 * closers, and the loop writes `interrupted {by}` and returns `Interrupted`. An interrupt never
 * aborts a running tool call's signal: it aborts the call's own `ToolContext.interrupted`, and the
 * loop honors it once the call returns, its result recorded as usual. A steer queued while a call
 * runs, or before it started, aborts the call's own `ToolContext.steered`. A call in background
 * mode moves to the background on either instead (`background.ts`), so the loop honors an
 * interrupt once its yield is written, and its `ToolContext.interrupted` and `steered` never
 * abort. In the chat loop, a steer queued when the model gives its final answer gets one more
 * model call, within `maxToolIterations`; a structured agent without tools or skills reads its
 * steers once, before its single call.
 *
 * Knows about: diagnostics, events, llm, llm_clients auth, connection and factory, platform, nodes/base,
 *              nodes/contracts, skills, tools, typesys, peer AGENT modules.
 */

import { escapeText, reprText } from "../../diagnostics.ts";
import { ReplayDegraded } from "../../events.ts";
import type { ChatModel } from "../../llm/events.ts";
import { RouteModel } from "../../llm/executor.ts";
import { AuthError } from "../../llm_clients/auth/common.ts";
import { connectionsOption, scrubCallCredentials } from "../../llm_clients/connection.ts";
import { chatModelTarget } from "../../llm_clients/factory.ts";
import {
  type LeftOutReason,
  Message,
  type OnReplayDegraded,
  Request,
  type Response,
  TextPart,
  ToolCallPart,
  ToolResultPart,
  ToolSpec,
} from "../../llm/messages.ts";
import { realScheduler, warn } from "../../platform.ts";
import { type Skill, SkillError } from "../../skills/catalog.ts";
import { invokeLoadSkill, LOAD_SKILL, loadSkillTool } from "../../skills/tool.ts";
import { BACKGROUND_LIST, BACKGROUND_TOOL_NAMES, readWait } from "../../tools/background.ts";
import { ASK_USER, type BackgroundContext, isPending } from "../../tools/context.ts";
import { isReportedToolError, isToolCheckError, ownModelText, ReportedToolError } from "../../tools/errors.ts";
import {
  type BeforeToolCall,
  type FlowCallScope,
  gateFailedText,
  type GatedCall,
  gatedCall as gatedView,
  type GateRuling,
  type GatedSource,
  gateRuling,
  isThenable,
} from "../../tools/gate.ts";
import {
  asToolGrant,
  checkVisibleNames,
  expandGrants,
  GrantError,
  type GrantedTool,
  requestToolSpecs,
} from "../../tools/grants.ts";
import { type CheckedCall, ToolSet } from "../../tools/registry.ts";
import { YianRangeError } from "../../typesys/errors.ts";
import type { JsonObject } from "../../typesys/json.ts";
import { formatRecordTime, parseDuration } from "../../typesys/temporal.ts";
import { newMessagesType } from "../../typesys/types.ts";
import { buildValueAs, type Type, TypeCheckError, type TypedValue, type ValueRecord } from "../../typesys/values.ts";
import {
  CapabilityFault,
  credentialFault,
  Output,
  Pending,
  type RebuiltRequest,
  type RebuiltRequests,
  type UnrebuiltReason,
  type ShownEnd,
  type SteerInbox,
  storageFault,
} from "../base.ts";
import { CALLS_STARTED_STEP, type CallView } from "../contracts.ts";
import {
  AgentLoopError,
  type AgentRunContext,
  AgentSteps,
  calledConnection,
  checkStopped,
  type HoldFields,
  interruptRequested,
  type ToolResultFields,
  type YieldFields,
  recordedResponse,
  RequestDigest,
  sentCredentials,
} from "./context.ts";
import {
  backgroundCallsOf,
  type CallClaims,
  capRefusal,
  link,
  Moved,
  runBuiltin,
  shownBackground,
  shownBuiltins,
  shownParameters,
  type WindowPlan,
  windowed,
  windowPlan,
} from "./background.ts";
import { flowFailureText, isFlowCall } from "./flow_tools.ts";
import { Interrupted, ReplyInterrupted } from "./interrupts.ts";
import {
  CAPPED_TOOL_ERROR,
  callModel,
  type LiveSinks,
  liveSinks,
  markModelFailure,
  observeFlowCallFinished,
  observeSkippedToolCall,
  observeToolCall,
  REFUSED_TOOL_ERROR,
  ReplayModel,
  type ToolCallIdentity,
} from "./live.ts";
import {
  type CloserReason,
  closerResult,
  refusedArgumentsText,
  reportedText,
  SKIPPED_TOOL_RESULT,
  TOOL_INTERRUPTED_OUTCOME,
  TOOL_OUTCOME_UNKNOWN,
  TOOL_STEERED_OUTCOME,
  toolLimitText,
  toolText,
  unavailableText,
  UNFINISHED_TOOL_RESULT,
} from "./results.ts";
import {
  CUT_OFF_MARKER,
  FAILED_MARKER,
  foldSteps,
  INTERRUPTED_MARKER,
  markerMessage,
  messageSteps,
  type Message as NewMessage,
  rebuildMessages,
  type SteerRender,
  steerMessages,
  steerValues,
} from "./messages.ts";
import { keepsSentTools, type StructuredTarget } from "../../llm/structured.ts";
import { generateStructured, OutputTruncatedError, rebuildStructuredRequests, typeToSchema } from "./structured.ts";

/**
 * Run one AGENT invocation.
 *
 * A structured agent without tools or skills reads its queued steers once and makes one structured
 * call. Any other agent runs the chat loop until the model answers; while the model answers with
 * steers queued it reads them and calls again (each reply, late steers included, counts toward
 * `maxToolIterations`; at the cap the answer stands and the steers stay queued). A reply at the
 * cap that still calls tools runs none: its calls get the cap's error result, and one more model
 * call, with no steer read, gives the answer (its text even when it calls tools again). Sets
 * `ctx.sent` to the built model's route credentials once the model is built. A start that only
 * replays (`ctx.replayOnly`) builds none: its model is a `ReplayModel`, which answers nothing the
 * log doesn't. A reply cut off at
 * the token limit (`finishReason` `length`) with no call whose arguments parsed fails the node,
 * once any late steer it gets was read; a cut reply with a parsed call runs it. Each reason the
 * model gives for leaving out replay state reaches `ctx.emitEvent` once, as `ReplayDegraded`. With
 * `ctx.steps`, each model call and failed attempt is recorded as a `model_call` step and each
 * tool result as a `tool_result` step, a failed attempt's error scrubbed of every credential the
 * call may have sent; the steps earlier starts recorded are replayed first (`callModel`,
 * `runToolCalls`), and the host's interrupt is read only once they end, a late steer recorded
 * after the last recorded call included (a recorded honor step ends the loop there); recorded
 * steers are fed back as replay reaches them.
 *
 * The model reads the system prompt, the prompt's messages, then each iteration's steers, replies
 * and tool results; a final structured call after tools reads them all.
 *
 * @returns The checked structured value, or the final reply's visible text; `Interrupted` once it
 *   honored a host interrupt (`honor`); or `Pending` naming the calls of the latest reply whose
 *   handler returned `pending()`, once the reply's other calls ran.
 * @throws RangeError when a grant names no tool of the run (`ToolSet.resolve`).
 * @throws TypeCheckError when a reply repeats a tool call id.
 * @throws AgentLoopError when a tool returns `pending()` outside a durable run, or when the host's
 *   `beforeToolCall` would be asked about a call outside a run.
 * @throws OutputTruncatedError when a reply was cut off at the token limit with no runnable call.
 * @throws CapabilityFault when a recorded call doesn't match the rebuilt request
 *   (`AgentSteps.takeRecorded`), or the loop was cut with no pending interrupt.
 * @throws Whatever building or calling the model throws (marked by `markModelFailure`), as a
 *   `CapabilityFault` when only the host can put its credentials right (`credentialFault`), a stop's
 *   reason, a tool's own error other than a reported one, what a parameters validator throws
 *   other than its issues, a result `toolText` refuses, or `generateStructured`'s
 *   `OutputInvalidError`. The host inbox's faults pass through.
 */
export async function runAgent(ctx: AgentRunContext): Promise<Output | Pending | Interrupted> {
  const system = new Message({ role: "system", parts: [new TextPart(ctx.systemPrompt)] });
  const live = liveSinks(ctx);
  checkStopped(ctx);
  const steps = new AgentSteps(
    ctx.steps,
    () => (ctx.scheduler ?? realScheduler).now(),
    ctx.runDir ?? null,
    (error) => {
      const { env, connections } = ctx.models;
      return scrubCallCredentials(error, ctx.llmConfig, { ...connectionsOption(connections), env, sent: sentCredentials(ctx) });
    },
    ctx.nodeId,
    calledConnection(ctx.llmConfig),
  );
  // Each turn's request replays every earlier one, so a reason would otherwise repeat per turn.
  const degraded = new Set<LeftOutReason>();
  const onReplayDegraded: OnReplayDegraded = (reason, place) => {
    steps.leftOut(reason, place);
    // These two are how the provider works, not something that changed.
    if (reason === "unusable" || reason === "unsupported" || degraded.has(reason)) return;
    degraded.add(reason);
    ctx.emitEvent?.(new ReplayDegraded({ nodeId: ctx.nodeId, reason }));
  };
  const schema = ctx.outputType !== null ? typeToSchema(ctx.outputType) : null;
  let model: ChatModel;
  try {
    model =
      ctx.replayOnly === true
        ? new ReplayModel(ctx.nodeId, replayTarget(ctx, schema !== null))
        : await ctx.models.createModel(ctx.llmConfig ?? {}, {
            nodeId: ctx.nodeId,
            signal: ctx.signal ?? new AbortController().signal,
            onReplayDegraded,
          });
  } catch (error) {
    // Building the model resolves its credentials, which can fail as refused ones.
    const fault = credentialFault(error);
    markModelFailure(fault);
    throw fault;
  }
  ctx.sent = () => (model instanceof RouteModel ? model.route.auth.credentials() : []);
  checkStopped(ctx);
  const retry = { scheduler: ctx.scheduler, random: ctx.random };
  const messages = [system, ...ctx.messages];
  const interrupt = ctx.steerInbox?.interrupt;
  const structuredOptions = {
    retries: ctx.retries,
    live,
    signal: ctx.signal,
    interrupt,
    retry,
    steps,
  };
  /**
   * The structured call's checked value, or the honor of an interrupt that cut it. `tools` are the
   * tools the earlier requests sent.
   */
  const structured = async (tools: readonly ToolSpec[]): Promise<Output | Interrupted> => {
    try {
      return new Output(await generateStructured(model, messages, ctx.outputType!, { ...structuredOptions, tools }));
    } catch (error) {
      if (error instanceof ReplyInterrupted) return honor(ctx, steps);
      throw error;
    }
  };
  // The events are already consumed, so a render that fails for one sends its default text instead.
  const onFallback = (event: number, error: unknown) =>
    warn(
      `node ${reprText(ctx.nodeId)}: steer event ${event} didn't render (${error instanceof Error ? error.message : String(error)}); ` +
        "sent as is",
    );
  const steerOptions = { render: ctx.renderSteer ?? null, onFallback };
  const toolset = ctx.toolset ?? new ToolSet();
  // A grant may name a host-filled group, whose tools the model sees as `<group>_<tool>`.
  let granted: GrantedTool[];
  try {
    granted = expandGrants(ctx.tools.map(asToolGrant), toolset.scopes());
    // A server the run opens on first use lists its tools only now.
    checkVisibleNames(granted);
  } catch (error) {
    if (!(error instanceof GrantError)) throw error;
    throw new YianRangeError(`agent node ${reprText(ctx.nodeId)} ${error.message}`, { cause: error });
  }
  if (granted.length === 0 && ctx.skills.length === 0 && schema !== null) {
    // One structured request: steers join it as they would a loop's first call, and an interrupt
    // before it is honored, leaving the steers queued.
    if (interruptRequested(interrupt, steps)) return honor(ctx, steps);
    for (const values of steerReads(steps, ctx.steerInbox)) messages.push(...steerMessages(values, steerOptions));
    return await structured([]);
  }

  const skills = new Map(ctx.skills.map((skill) => [skill.name, skill]));
  // The schema goes out as the host gave it; each protocol adapter lowers it for its provider.
  const specOf = (each: GrantedTool) => {
    const tool = toolset.resolve([{ group: each.group, name: each.tool }])[0]!;
    const { name, description } = tool;
    return new ToolSpec({ name, description, parameters: shownParameters(ctx, tool) });
  };
  const bound = requestToolSpecs(granted, specOf, skills.size > 0 ? loadSkillTool() : null, shownBuiltins(ctx))!;
  // A tool built by an older copy of yian has no `resumable` field, and isn't resumable. The
  // background built-ins are: a cut call of one is sent again.
  const resumable = new Set([
    ...granted.filter((each) => toolset.resolve([{ group: each.group, name: each.tool }])[0]!.resumable === true).map((each) => each.visible),
    ...(ctx.backgroundTools === true ? BACKGROUND_TOOL_NAMES : []),
  ]);
  let iterations = 0;
  // Set once the reply at the cap had its calls answered: the next reply is the last.
  let capped = false;
  let reply: Message | null = null;
  const digests = new RequestDigest();
  /** The answer: the structured call's value, or the last reply's visible text. */
  const answer = async (): Promise<Output | Interrupted> =>
    schema !== null ? await structured(bound) : new Output(reply!.text());

  while (true) {
    checkStopped(ctx);
    // Before the steer read, so an interrupt leaves queued steers for the next reader.
    if (interruptRequested(interrupt, steps)) return honor(ctx, steps);
    // Steers join only here, never between a reply's tool calls and their results. The read is
    // synchronous, so neither a stop nor an interrupt lands between it and the model call. The
    // call after the cap reads none: queued steers stay queued, as for an answer at the cap.
    if (!capped) {
      for (const values of steerReads(steps, ctx.steerInbox)) messages.push(...steerMessages(values, steerOptions));
    }
    const request = new Request({ messages, tools: bound });
    let called: { response: Response; n: number };
    try {
      called = await callModel(live, model, request, {
        purpose: "chat",
        signal: ctx.signal,
        interrupt,
        retry,
        record: { steps, digest: digests.digest(request) },
      });
    } catch (error) {
      // The cut reply's text is recorded; its calls, partial or not, never run. A stop that lands
      // after the cut, before this catch runs, still wins (`honor`).
      if (error instanceof ReplyInterrupted) return honor(ctx, steps);
      throw error;
    }
    // With `record`, `n` is the reply's `model_call` step.
    const { response, n } = called;
    // A stop that lands during the call wins over its reply.
    checkStopped(ctx);
    rejectInvalidReply(response.message);
    reply = response.message;
    iterations += 1;
    messages.push(reply);
    // Every call gets a result, one whose arguments were refused included: a provider refuses a
    // conversation that leaves a call unanswered.
    const calls = reply.parts.filter((part): part is ToolCallPart => part instanceof ToolCallPart);
    if (calls.length === 0) {
      // A late steer an earlier start recorded here was its choice to continue, made before any
      // interrupt or cap check of this start: replay follows it, and the loop top honors an
      // interrupt that cut the next call or its retry wait. A resume runs with the run's recorded
      // settings and flow files, so a recorded steer never sits at the cap.
      if (steps.hasRecordedSteer()) continue;
      // A final answer that arrived before the loop saw an interrupt stands: nothing is left to
      // cut. An interrupt seen now beats a late steer: the answer stands as if it never came (no
      // steer, no honor step), and queued steers stay for the next reader. At the cap the answer
      // stands too: the cap is checked before anything is read, so nothing is consumed that won't
      // be sent. A structured agent's trailing call is cut like any model call, and never starts
      // once an interrupt is seen (an earlier start's honor included).
      const late = !capped && !interruptRequested(interrupt, steps) && iterations !== ctx.maxToolIterations;
      if (late && queuedSteer(steps, ctx.steerInbox)) continue;
      if (response.finishReason === "length") throw new OutputTruncatedError(model);
      return await answer();
    }
    // The cut arguments would only earn error results; a parsed call still runs.
    if (response.finishReason === "length" && calls.every((call) => call.arguments === null)) {
      throw new OutputTruncatedError(model);
    }

    const pended = new Map<number, string>();
    const texts = new Map<number, CallText>();
    const turn: ToolTurn = { ctx, toolset, granted, resumable, skills, live, n, steps, calls, interrupt, pended, texts };
    // At the cap the model reads why its calls didn't run, then gives its answer.
    const atCap: boolean = capped || iterations === ctx.maxToolIterations;
    if (atCap ? answerAtCap(turn, ctx.maxToolIterations) : await runToolCalls(turn)) return honor(ctx, steps);
    if (pended.size > 0) return new Pending([...pended].sort(([a], [b]) => a - b).map(([, callId]) => callId));
    for (const [index, call] of calls.entries()) messages.push(toolMessage(call, texts.get(index)!));
    if (capped) return await answer();
    capped = atCap;
  }
}

/**
 * What a start that only replays reads off its model (`ReplayModel`), from the config its calls were made with.
 * A structured agent's comes from the access (`ModelAccess.structuredTarget`), as its structured calls planned
 * their requests. Any other's comes from the config itself (`chatModelTarget`, which reads nothing of a config a
 * run recorded, and no saved login of one an access without connections bound): only a recorded failure and a
 * reply cut at the token limit read it, so a config it can't describe gives its provider and model as they are.
 */
function replayTarget(ctx: AgentRunContext, structured: boolean): StructuredTarget {
  const config = ctx.llmConfig ?? {};
  if (structured) return ctx.models.structuredTarget!(config);
  try {
    return chatModelTarget(config, { env: ctx.models.env, connections: false });
  } catch (error) {
    if (!(error instanceof RangeError || error instanceof AuthError)) throw error;
    const named = (key: string) => (typeof config[key] === "string" ? (config[key] as string) : "");
    return { provider: named("provider"), model: named("model"), protocol: null, block: null, subscription: false };
  }
}

/**
 * Whether a live steer joins after a final answer: once replay is over and no recorded attempt
 * continues the call, the inbox has events queued now besides actions, which never cause a call.
 * The loop top reads them; nothing awaits between this check and that read.
 */
function queuedSteer(steps: AgentSteps, inbox: SteerInbox | undefined): boolean {
  return inbox !== undefined && !steps.replaying() && !steps.continuesCall() && inbox.queuedBesidesActions();
}

/**
 * Honor a host interrupt: once a stop is ruled out, write `interrupted {by}` (unless an earlier
 * start wrote it, which replay reached) and return `Interrupted`. `by` is the seq of the
 * `interrupted` record the node holds pending.
 *
 * @throws The stop's reason when the node stopped: a stop wins over an interrupt.
 * @throws CapabilityFault carrying a RangeError when no interrupt is pending: the loop was cut by
 *   a signal no `interrupted` record backs.
 */
function honor(ctx: InterruptedStart, steps: AgentSteps): Interrupted {
  checkStopped(ctx);
  const recorded = steps.honored();
  const by = recorded ?? ctx.steerInbox?.interruptedBy() ?? null;
  if (by === null) {
    throw new CapabilityFault(new YianRangeError(`node ${reprText(ctx.nodeId)} was cut with no pending interrupt`));
  }
  if (recorded === null) steps.interrupted(by);
  return new Interrupted(by);
}

/** What ending a start on a host interrupt reads of it. */
type InterruptedStart = Pick<AgentRunContext, "nodeId" | "signal" | "steerInbox" | "steps">;

/**
 * Honor the host interrupt a start holds before it does anything else, and return whether it did:
 * before it binds a connection or reads a credential, so an interrupt can end a start whose
 * connection is gone. Queued steers stay queued. A start whose earlier ones recorded a model call
 * replays it first, and `runAgent` honors the interrupt.
 *
 * @throws As `honor`.
 */
export function honorUnstarted(start: InterruptedStart): boolean {
  if (start.steps === undefined) return false;
  const steps = new AgentSteps(start.steps, () => realScheduler.now(), null, (error) => error, start.nodeId);
  if (!interruptRequested(start.steerInbox?.interrupt, steps)) return false;
  honor(start, steps);
  return true;
}

/**
 * Write the agent's record of registered call `index`, which the run settled (`view`) and which
 * has no result: its `settledResult`, a hold's as a skipped call's. A flow call's end is announced.
 *
 * @returns The text the model reads; `null` when the record isn't the agent's to write here.
 */
function recordSettled(turn: ToolTurn, call: ToolCallPart, index: number, view: CallView): CallText | null {
  const result = settledResult(call.name, view, SKIPPED_TOOL_RESULT);
  if (result === null) return null;
  const { output, isError, closed } = result;
  turn.steps.toolResult({ callId: call.id, startedAt: null, ...result });
  if (view.scope !== null) {
    observeFlowCallFinished(turn.live, identityOf(turn, call, index), closed === undefined ? { result: output } : { error: closed });
  }
  return { content: output, reported: isError };
}

/** What a call's `tool_result` step holds for the model, and the `closed` word of one yian writes in its place. */
type SettledResult = Pick<ToolResultFields, "output" | "isError" | "closed">;

/**
 * Return the result of registered call `name`, which the run settled (`view`): the answer its
 * flow's scope gave, or the closer of the record that closed it, with that record's word. A failed
 * flow call's closer gives its failure. A hold never ran, so the model reads `notRun`.
 *
 * @returns `null` when the run doesn't give the result: the call is open, a host answered it, or it
 *   is released, for the agent to run.
 */
function settledResult(name: string, view: CallView, notRun: string): SettledResult | null {
  // A host's answer is its own record; the agent records the answer the run shaped for a flow call.
  if (view.state === "answered" && view.scope !== null && view.result !== null) {
    return { output: view.result["output"] as string, isError: view.result["is_error"] === true };
  }
  if (view.state !== "closed") return null;
  if (view.closedReason === "failed" && view.failure !== null) {
    return { output: flowFailureText(name, view.scope, view.failure), isError: true, closed: "failed" };
  }
  const { output, closed } = closerResult(closerReason(view.closedReason));
  return { output: view.held ? notRun : output, isError: true, closed };
}

/** The closer word for a call closed for `reason`: a deadline's or an interrupt's, else `crashed` (its outcome is unknown). */
function closerReason(reason: string | null): CloserReason {
  return reason === "timed_out" || reason === "interrupted" ? reason : "crashed";
}

/**
 * Return the steer reads that join the next model call, oldest first: each recorded before it,
 * then, once replay is over and no recorded attempt continues the call, a live read of everything
 * queued (a send made while the run was down joins the first live call).
 */
function steerReads(steps: AgentSteps, inbox: SteerInbox | undefined): (readonly unknown[])[] {
  const reads: (readonly unknown[])[] = steps.takeRecordedSteers().map((recorded) => recorded.values);
  if (inbox !== undefined && !steps.replaying() && !steps.continuesCall()) {
    const read = inbox.read();
    if (read !== null) reads.push(read.values);
  }
  return reads;
}

/**
 * Rebuild each request one AGENT invocation sent from the steps it recorded, as `runAgent` builds
 * it, checked against the recorded digest.
 *
 * Replies and tool results join the conversation in step order, as the live loop added them; a
 * `skipped` result is sent too. Steer steps add their messages where they were read; a steer step
 * without its values fails the check. Structured calls are rebuilt by
 * `rebuildStructuredRequests`, with the chat requests' tools when chat calls came before them. The
 * steps are grouped as `foldSteps` groups them; steps of another kind are skipped.
 *
 * @param steps The invocation's steps across its starts.
 * @param options `messages` are the system message and the prompt's messages; `tools` the specs
 *   every chat request carries, or why they can't be rebuilt (no chat request then matches,
 *   nor a structured one after them on a model that keeps them, `keepsSentTools`);
 *   `structured` gives what the structured calls read their plan off (`structuredTarget`) and the
 *   output type, or `null` when it can't (no structured request then matches); `renderSteer` is the
 *   agent's steer render, which steer steps render through as the live loop did.
 * @returns Each `model_call` step's rebuilt request, or why it has none, by its index in `steps` (one
 *   after a reply that failed the node, or after a steer step without its values, has none); and
 *   whether every recorded request matched.
 */
export async function rebuildStepRequests(
  steps: readonly ValueRecord[],
  options: {
    messages: readonly Message[];
    tools: readonly ToolSpec[] | "tool" | "offer";
    structured: () => Promise<{ target: StructuredTarget; typ: Type } | null>;
    renderSteer?: SteerRender | null;
  },
): Promise<RebuiltRequests> {
  const { tools } = options;
  const messages = [...options.messages];
  const digests = new RequestDigest();
  const requests = new Map<number, RebuiltRequest>();
  let digestOk = true;
  const { exchanges, open } = foldSteps(steps);
  const turns = [...exchanges, open];
  // Whether a chat call came before: the structured call then sent its tools.
  let chatted = false;
  /** Give no request to the attempts from `at` of the turn `turn` on. */
  const stopAt = (turn: number, at: number, why: UnrebuiltReason): RebuiltRequests => {
    const rest = turns.slice(turn).flatMap(({ attempts }, index) => (index === 0 ? attempts.slice(at) : attempts));
    for (const { n } of rest) requests.set(n - 1, { request: null, unrebuilt: why, digestOk: false });
    return { requests, digestOk: digestOk && rest.length === 0 };
  };
  for (const [turn, exchange] of turns.entries()) {
    for (const { step } of exchange.steers) {
      let values: readonly unknown[];
      try {
        values = steerValues(step);
      } catch (error) {
        if (!(error instanceof RangeError)) throw error;
        return { ...stopAt(turn, 0, "steps"), digestOk: false };
      }
      messages.push(...steerMessages(values, { render: options.renderSteer ?? null }));
    }
    // The call's reply's tool calls, which its results answer.
    let calls: ToolCallPart[] = [];
    for (const [at, { n, step }] of exchange.attempts.entries()) {
      if (step["purpose"] !== "chat") {
        const rest = [...exchange.attempts.slice(at), ...turns.slice(turn + 1).flatMap((later) => later.attempts)];
        const structured = await options.structured();
        if (structured === null) return stopAt(turn, at, "settings");
        // A structured call after chat calls sent their tools on a model that keeps them, so it
        // can't be rebuilt without them; an agent with only a structured call sent none.
        const unknown = typeof tools === "string";
        if (chatted && unknown && keepsSentTools(structured.target)) return stopAt(turn, at, tools);
        const sent = chatted && !unknown ? tools : [];
        const rebuilt = rebuildStructuredRequests(
          structured.target,
          messages,
          structured.typ,
          sent,
          rest.map((later) => later.step),
        );
        rebuilt.requests.forEach((request, index) => requests.set(rest[index]!.n - 1, request));
        return { requests, digestOk: digestOk && rebuilt.digestOk };
      }
      chatted = true;
      let matched = false;
      if (typeof tools === "string") requests.set(n - 1, { request: null, unrebuilt: tools, digestOk: false });
      else {
        const request = new Request({ messages, tools });
        matched = step["request_sha256"] === digests.digest(request);
        requests.set(n - 1, { request, unrebuilt: null, digestOk: matched });
      }
      if (!matched) digestOk = false;
      if (Object.hasOwn(step, "error")) continue;
      const reply = recordedResponse(step).message;
      messages.push(reply);
      if (step["finish"] === "interrupted") continue;
      try {
        rejectInvalidReply(reply);
      } catch (error) {
        // The run failed the node at this reply before acting on it.
        if (error instanceof TypeCheckError) return stopAt(turn, at + 1, "steps");
        throw error;
      }
      calls = reply.parts.filter((part): part is ToolCallPart => part instanceof ToolCallPart);
    }
    for (const call of calls) {
      const result = exchange.results.get(call.id)?.step;
      if (result === undefined) continue;
      const content = result["output"] as string;
      const isError = result["is_error"] === true;
      const part = new ToolResultPart({ callId: call.id, name: call.name, content, isError });
      messages.push(new Message({ role: "tool", parts: [part] }));
    }
  }
  return { requests, digestOk };
}

/**
 * Rebuild what an AGENT that failed, or never ended, had done from the steps it recorded: its new
 * messages as an interrupt there would leave them (`rebuildMessages`), then a note of how it ended.
 *
 * Each call of its last reply that has no result gets one (`unfinishedResult`). Left out are a
 * structured reply, which the agent hadn't accepted, and a reply it refuses whole
 * (`rejectInvalidReply`).
 *
 * @param steps The agent's steps across its starts, each steer step with its values.
 * @param options `calls` are the agent's registered calls; `interrupted` is whether the run holds an
 *   interrupt of the agent, which then ends as an interrupted one does, as once it honored one;
 *   `failed` is whether the agent failed, else it was cut off; `renderSteer` is the agent's steer render.
 * @returns The `list(Message)` value: the note alone when the agent read no steer and got no reply.
 */
export function rebuildUnfinished(
  steps: readonly ValueRecord[],
  options: { calls: readonly CallView[]; interrupted: boolean; failed: boolean; renderSteer?: SteerRender | null },
): TypedValue {
  const { exchanges, honored } = foldSteps(steps);
  const interrupted = options.interrupted || honored !== null;
  const last = exchanges.at(-1);
  const reply = last?.attempts.at(-1);
  const calls = reply === undefined ? [] : runnableCalls(reply.step);
  const refused = new Set(calls.map(({ id }) => id)).size < calls.length;
  const leftOut = (step: ValueRecord): boolean =>
    step === honored?.step || (step["kind"] === "model_call" && (step["purpose"] !== "chat" || (refused && step === reply!.step)));
  const kept = messageSteps(steps)
    .map((n) => steps[n - 1]!)
    .filter((step) => !leftOut(step));
  if (!refused) {
    const notRun = interrupted ? SKIPPED_TOOL_RESULT : UNFINISHED_TOOL_RESULT;
    for (const [index, { id, name }] of calls.entries()) {
      if (last!.results.has(id)) continue;
      const { output, isError } = unfinishedResult(name, { steps, reply: reply!.n, index, calls: options.calls, notRun });
      kept.push({ kind: "tool_result", call_id: id, output, is_error: isError });
    }
  }
  const messages = rebuildMessages(kept, null, options.renderSteer ?? null).value as unknown as NewMessage[];
  const marker = interrupted ? INTERRUPTED_MARKER : options.failed ? FAILED_MARKER : CUT_OFF_MARKER;
  return buildValueAs(newMessagesType(), [...messages, markerMessage(marker)]);
}

/** The tool calls of a `model_call` step the agent acts on: none of a failed attempt or a structured reply. */
function runnableCalls(step: ValueRecord): ToolCallPart[] {
  if (Object.hasOwn(step, "error") || step["purpose"] !== "chat") return [];
  return recordedResponse(step).message.parts.filter((part) => part instanceof ToolCallPart);
}

/**
 * Return the result of a call of an agent that won't give it one, call `index` of the reply of step
 * `reply`, by the rules `runToolCalls` and `closeRest` close it: the run's, when the run settled it
 * (`settledResult`); else an unknown outcome, when it started or waits for its answer; else `notRun`.
 */
function unfinishedResult(
  name: string,
  of: { steps: readonly ValueRecord[]; reply: number; index: number; calls: readonly CallView[]; notRun: string },
): SettledResult {
  const { index, notRun } = of;
  const steps = of.steps.filter((step) => Number(step["reply"]) === of.reply);
  const pended = steps.findLast((step) => step["kind"] === "pending" && Number(step["index"]) === index);
  const view = pended === undefined ? undefined : of.calls.find(({ callId }) => callId === pended["call_id"]);
  const settled = view === undefined ? null : settledResult(name, view, notRun);
  if (settled !== null) return settled;
  const started = steps.some(
    (step) => step["kind"] === CALLS_STARTED_STEP && (step["calls"] as unknown[]).some((each) => Number(each) === index),
  );
  const waits = view?.state === "open" && !view.held;
  return { output: started || waits ? TOOL_OUTCOME_UNKNOWN : notRun, isError: true };
}

/** What running one reply's tool calls reads and appends to. */
interface ToolTurn {
  readonly ctx: AgentRunContext;
  readonly toolset: ToolSet;
  /** The granted tools, groups expanded, each under the name the model sees. */
  readonly granted: readonly GrantedTool[];
  /** The names the model sees of the granted tools that are resumable. */
  readonly resumable: ReadonlySet<string>;
  readonly skills: ReadonlyMap<string, Skill>;
  readonly live: LiveSinks | null;
  /** The `n` of the reply's `model_call` step, which each call's idempotency key and brackets hold. */
  readonly n: number;
  /** Where each call's `tool_result` step is written. */
  readonly steps: AgentSteps;
  /** The reply's tool calls, in call order, unparsed ones included. */
  readonly calls: readonly ToolCallPart[];
  /** The host's interrupt signal, or `undefined` for an agent without a steer inbox. */
  readonly interrupt: AbortSignal | undefined;
  /** The calls whose handler returned `pending()`, or that the host's check held: each one's yian call id by its index. */
  readonly pended: Map<number, string>;
  /** What the model reads for each call that has its result, by index: every call, once the reply's calls ended. */
  readonly texts: Map<number, CallText>;
}

/**
 * How one tool call ended: the model reads `content` (a reported error's text when `reported`), or
 * it threw `error`, or its result had no text; or its handler returned `pending()`, so the call
 * `pending` waits for a later answer.
 */
type ToolOutcome = CallText | { readonly error: unknown } | { readonly pending: string };

/** The text the model reads for one call's result, a reported error's when `reported`. */
interface CallText {
  readonly content: string;
  readonly reported: boolean;
}

/** One started call of a group and how it ended. */
interface SettledCall {
  readonly planned: PlannedCall;
  readonly outcome: ToolOutcome;
}

/** One call whose check passed, ready to start. */
interface PlannedCall {
  readonly call: ToolCallPart;
  readonly index: number;
  /**
   * The call's yian id, which a `pending` step names; `undefined` outside a run, for `load_skill`,
   * or for a call refused before its tool.
   */
  readonly callId: string | undefined;
  /** When an `ask_user` call times out (a record time), from the model's `timeout`; else `null`. */
  readonly deadline: string | null;
  /** The error it was refused with before its tool, which the model reads, so it never starts; else `null`. */
  readonly refused: { readonly error: unknown } | null;
  /** Whether it calls a flow: no code of it runs before its `pending` step, which starts the flow. */
  readonly flow: boolean;
  /**
   * Where its tool comes from, which the host's `beforeToolCall` is asked about it with
   * (`ToolSet.sourceOf`); `null` when the hook isn't asked about it: `load_skill`, the run's
   * `ask_user`, a call refused before its tool, one the host released, and any call of a run without
   * the hook.
   */
  readonly source: GatedSource | null;
  /** What the call acts on, as its tool says, for the hook; `null` when the hook isn't asked about it. */
  readonly target: GateTarget | null;
  /** Which start of the call this is: 1, or more when a crash or a stop cut it off after it started. */
  readonly attempt: number;
  /**
   * The call's own interrupt, which its tool reads as `ToolContext.interrupted`, but for a call in
   * background mode, whose move it starts instead: made when the call is planned, and aborted by
   * the agent's interrupt from before the host is asked about it until it settles.
   */
  readonly interrupted: AbortController;
  /**
   * The call's own steer signal: made when the call is planned, and aborted once the agent's steer
   * inbox holds a steer (`watchSteers`), from before the host is asked about it until it settles.
   * Its tool reads it as `ToolContext.steered`, but for a call in background mode, whose move it
   * starts instead.
   */
  readonly steered: AbortController;
  /** How it runs in background mode (`windowPlan`); `null` for a call that runs to its end. */
  readonly window: WindowPlan | null;
  /** Run the call under `signal`, with `background` as its `ToolContext.background`. */
  readonly invoke: (signal: AbortSignal, background?: BackgroundContext | null) => Promise<unknown>;
  /** What the model reads for a call in background mode refused at the cap (`capRefusal`). */
  readonly capped?: string;
  /** The agent's background calls as the call reaches them, whose claims lapse as it settles; `null` without. */
  readonly claims?: CallClaims | null;
}

/** What a call the hook is asked about acts on, as its tool says, and what it reads when that fails. */
interface GateTarget {
  /** Return what its tool's `gateTarget` gives (`ToolSet.gateTarget`), unchecked; `null` for none. */
  readonly read: () => unknown;
  /** The text the model reads when the target fails: the tool's `refuseUngated`, else `gateFailedText`. */
  readonly failed: string;
}

/** The outcome of checking one call before it may start. */
type CallCheck = { readonly planned: PlannedCall; readonly safe: boolean } | { readonly error: unknown };

/**
 * Give each of the reply's tool calls its result, live and after a crash or a stop alike, by what the
 * log shows of it as the evaluation began:
 * - One with a result keeps it.
 * - One the run holds open is waited for (`ToolTurn.pended`): its tool or its flow pends, or its hold
 *   is undecided. One another record settled gets its record (`recordSettled`).
 * - One a `calls_started` step names started, and has no result: `settleCut` settles it.
 * - Any other never started: it is checked (`checkCall`) and runs, as live; a host interrupt skips
 *   it; and one after the group of an undecided hold waits for its answer, unchecked.
 *
 * Calls are checked in call order. Consecutive calls that are safe to run together (a
 * `load_skill` call, or a tool whose `isConcurrencySafe` says so) form a group; an unsafe call
 * runs alone, after the group before it, as does a call refused before its tool, which gets its
 * error result. A check that faults ends the calls before it as their own group, which runs and
 * commits; then the node fails at it. Once a group holds a call (`runGroup` gives `held`), no later
 * call starts: a check that faulted is made again once the hold is answered.
 *
 * A running group always finishes, its calls told of an interrupt through
 * `ToolContext.interrupted`. An interrupt ends the reply when a call of it didn't start or pended:
 * each call with no result is then skipped, or closed by the record that closed it (`closeRest`).
 *
 * @returns Whether a host interrupt ended the reply. `false` when every call has its text
 *   (`ToolTurn.texts`) or one pended.
 * @throws A stop's reason, the first failing call's error, a result `toolText` refuses, or a
 *   faulted check's error.
 * @throws CapabilityFault carrying a RangeError for a call the run settled with no record the agent
 *   can write for it, such as a host's answer its steps don't hold.
 */
async function runToolCalls(turn: ToolTurn): Promise<boolean> {
  const { calls, steps, texts } = turn;
  const views = new Map((turn.ctx.steps?.calls ?? []).map((view) => [view.callId, view]));
  let group: PlannedCall[] = [];
  let skipping = false;
  // The last call of the group of the first undecided hold: none after it starts.
  let waitAfter = Infinity;
  const runNext = async (): Promise<void> => {
    const next = group;
    group = [];
    if (next.length === 0) return;
    const end = await runGroup(turn, next);
    if (end === "skipped") skipping = true;
    if (end === "held") waitAfter = next.at(-1)!.index;
  };
  /** Whether call `index`, which hasn't started, doesn't start now: an interrupt skips it, or it waits for a hold. */
  const passedOver = (index: number): boolean => {
    // Not `checkStopped(ctx)`: without a context signal, the tools run under the tool set's bound
    // run signal, so a stop on it must stop the calls too. A stop wins over an interrupt.
    checkNodeStopped(turn);
    if (turn.interrupt?.aborted) skipping = true;
    return skipping || index > waitAfter;
  };
  for (const [index, call] of calls.entries()) {
    const result = steps.recordedResult(turn.n, call.id);
    if (result !== null) {
      // An interrupt ended the reply, and a cut can land among its skips.
      if (result.closed === "skipped") skipping = true;
      texts.set(index, { content: result.output, reported: result.isError });
      continue;
    }
    const view = views.get(agentCallId(turn, index) ?? "");
    if (view?.state === "open") {
      turn.pended.set(index, view.callId);
      if (view.held) waitAfter = Math.min(waitAfter, steps.recordedHold(view.callId)!);
      continue;
    }
    if (view !== undefined && view.state !== "released") {
      const settled = recordSettled(turn, call, index, view);
      if (settled === null) {
        const what = `node ${reprText(turn.ctx.nodeId)}'s call ${reprText(view.callId)} is ${view.state} with no result recorded`;
        throw new CapabilityFault(new YianRangeError(what));
      }
      texts.set(index, settled);
      continue;
    }
    if (steps.recordedStarts(turn.n, index) > 0) {
      await runNext();
      checkNodeStopped(turn);
      await settleCut(turn, call, index);
      continue;
    }
    if (passedOver(index)) continue;
    const check = await checkCall(turn, call, index, group);
    if (!("error" in check) && check.safe) {
      group.push(check.planned);
      continue;
    }
    await runNext();
    if (passedOver(index)) continue;
    if ("error" in check) return await faultCall(turn, call, index, check.error);
    group.push(check.planned);
    await runNext();
  }
  await runNext();
  if (!skipping && !(turn.pended.size > 0 && turn.interrupt?.aborted)) return false;
  closeRest(turn);
  return true;
}

/**
 * Settle call `index`, which a `calls_started` step names but no result follows: a crash or a stop
 * cut it off, and it may have had its effect. It is sent again alone (`runGroup` with `resend`) when
 * its tool is resumable, though not under the host's check once the agent holds an interrupt. Else
 * it is closed `crashed`, its outcome unknown, as is one whose check refuses it now
 * (`closeCrashed`).
 *
 * @throws As `runGroup`, or a faulted check's error.
 */
async function settleCut(turn: ToolTurn, call: ToolCallPart, index: number): Promise<void> {
  const stopped = () => turn.interrupt?.aborted === true && turn.toolset.gate !== null;
  if (!turn.resumable.has(call.name) || stopped()) return closeCrashed(turn, call, index);
  const check = await checkCall(turn, call, index);
  if ("error" in check) {
    checkNodeStopped(turn);
    if (turn.interrupt?.aborted) return closeCrashed(turn, call, index);
    return await faultCall(turn, call, index, check.error);
  }
  const { refused } = check.planned;
  if (refused !== null) return closeCrashed(turn, call, index, reportedText(call.name, refused.error));
  await runGroup(turn, [check.planned], { resend: true });
}

/**
 * Close call `index`, which may have run before a cut, `crashed`: the model reads that its outcome is
 * unknown, then `why` it isn't sent again, when something refused that.
 */
function closeCrashed(turn: ToolTurn, call: ToolCallPart, index: number, why: string | null = null): void {
  const { output: unknown, closed } = closerResult("crashed");
  const output = why === null ? unknown : `${unknown} ${why}`;
  turn.steps.toolResult({ callId: call.id, startedAt: null, output, isError: true, closed });
  turn.texts.set(index, { content: output, reported: true });
}

/**
 * Answer each call of a reply at the tool-call cap with the cap's error result (`toolLimitText`),
 * in call order: none is checked, run or pended. A call an earlier start recorded a result for
 * keeps it; each other gets a `tool_result` step, then started and finished events
 * (`CAPPED_TOOL_ERROR`), as a skipped call does. A stop wins first; then a host interrupt skips
 * every call (`closeRest`), as it would any reply's. The first call's recorded result shows which
 * an earlier start chose, so a replay finishes what it began.
 *
 * @returns Whether a host interrupt skipped the calls.
 */
function answerAtCap(turn: ToolTurn, cap: number): boolean {
  checkNodeStopped(turn);
  const first = turn.steps.recordedResult(turn.n, turn.calls[0]!.id);
  if (first === null ? turn.interrupt?.aborted === true : first.closed === "skipped") {
    closeRest(turn);
    return true;
  }
  const output = toolLimitText(cap);
  for (const [index, call] of turn.calls.entries()) {
    const recorded = turn.steps.recordedResult(turn.n, call.id);
    if (recorded === null) {
      turn.steps.toolResult({ callId: call.id, startedAt: null, output, isError: true });
      observeSkippedToolCall(turn.live, identityOf(turn, call, index), CAPPED_TOOL_ERROR);
    }
    turn.texts.set(index, recorded === null ? { content: output, reported: true } : { content: recorded.output, reported: recorded.isError });
  }
  return false;
}

/** Return the tool message the model reads for `call`'s result, `text`. */
function toolMessage(call: ToolCallPart, { content, reported }: CallText): Message {
  return new Message({ role: "tool", parts: [new ToolResultPart({ callId: call.id, name: call.name, content, isError: reported })] });
}

/**
 * Give each of the reply's calls that has no result its own as a host interrupt ends the reply, in
 * call order. One the run registered keeps the host's answer, or takes its flow's answer or the
 * closer of the record that closed it (`recordSettled`). Any other never started, a hold the host
 * released included: it is skipped (`skipCall`).
 */
function closeRest(turn: ToolTurn): void {
  const views = turn.ctx.steps?.currentCalls() ?? [];
  for (const [index, call] of turn.calls.entries()) {
    if (turn.steps.hasResult(turn.n, call.id)) continue;
    const callId = agentCallId(turn, index);
    const view = views.find((each) => each.callId === callId);
    if (view !== undefined && view.state !== "released") recordSettled(turn, call, index, view);
    else skipCall(turn, call, index);
  }
}

/** Write `call`'s `skipped` `tool_result` step (`SKIPPED_TOOL_RESULT`, an error) and its skipped events. */
function skipCall(turn: ToolTurn, call: ToolCallPart, index: number): void {
  turn.steps.toolResult({ callId: call.id, startedAt: null, output: SKIPPED_TOOL_RESULT, isError: true, closed: "skipped" });
  observeSkippedToolCall(turn.live, identityOf(turn, call, index));
}

/**
 * Check one call before it may start: that its arguments parsed, its grant, then its arguments and
 * whether it is safe to run beside others. A check the stop cut short throws the stop's reason.
 * The model's mistakes plan a call refused before its tool (`refused`), whose error result the
 * model reads: arguments that didn't parse or nest too deep, a name it wasn't granted, a bad
 * `ask_user` timeout or `wait` (`readWait`), and arguments the schema or the validator refuses (the
 * check's message, or that of a `ReportedToolError` the validator threw). So is a call in background mode once
 * `YIAN_BACKGROUND_MAX_OPEN` calls are open, those before it in its group counted with them; it
 * joins that group, which writes its refusal first (`runGroup`). The cap never refuses a call that
 * passed it before: one the host released, or one that started.
 *
 * @param group The planned calls that start together with it if it is safe to.
 * @returns The planned call, or the error of a check that failed otherwise (a validator that threw).
 */
async function checkCall(turn: ToolTurn, call: ToolCallPart, index: number, group: readonly PlannedCall[] = []): Promise<CallCheck> {
  const { ctx, toolset, skills } = turn;
  const args = call.arguments;
  if (args === null) {
    return refused(call, index, new ReportedToolError(refusedArgumentsText(call.name, call.rawArguments!)));
  }
  if (skills.size > 0 && call.name === LOAD_SKILL) {
    // `load_skill` only reads the granted skills. Every `SkillError` it throws refuses the
    // model's arguments, so the model reads it as the call's result; any other error is a fault.
    const invoke = async () => {
      try {
        return invokeLoadSkill(skills, args);
      } catch (error) {
        if (error instanceof SkillError) throw new ReportedToolError(error.message, { cause: error });
        throw error;
      }
    };
    const planned = { call, index, callId: undefined, deadline: null, refused: null, flow: false, window: null };
    const gate = { source: null, target: null, attempt: 1, interrupted: new AbortController(), steered: new AbortController() };
    return { planned: { ...planned, ...gate, invoke }, safe: true };
  }
  if (ctx.backgroundTools === true && BACKGROUND_TOOL_NAMES.has(call.name)) return builtinCall(turn, call, index);
  const grant = turn.granted.find((each) => each.visible === call.name);
  // The model sees the granted tools in the request, so the name is all it needs.
  if (grant === undefined) return refused(call, index, new ReportedToolError(unavailableText(call.name)));
  // The call names the tool as the model saw it; the grant names it in its group.
  const ref = { group: grant.group, name: grant.tool };
  const gone = toolset.unavailable(ref);
  if (gone !== null) return refused(call, index, new ReportedToolError(gone));
  const resolved = toolset.resolve([ref])[0]!;
  // `??`: a tool built by an older copy of yian has no `refuseUngated` field.
  const refusal = resolved.refuseUngated ?? null;
  // A tool that must never run unchecked doesn't run without the hook, whatever its arguments.
  if (refusal !== null && toolset.gate === null) return refused(call, index, new ReportedToolError(refusal));
  // The model saw yian's `wait` for the tool: it is checked, and the tool never gets it.
  const shown = shownBackground(ctx, resolved);
  const read = shown === null ? null : readWait(args, shown);
  if (read !== null && "error" in read) return refused(call, index, new ReportedToolError(read.error));
  const given = read?.args ?? args;
  // An ask's deadline is fixed before its handler runs, which gets it; the pending step records it.
  let deadline: string | null = null;
  if (call.name === ASK_USER && typeof args["timeout"] === "string") {
    try {
      deadline = formatRecordTime((ctx.scheduler ?? realScheduler).now() + parseDuration(args["timeout"]) * 1000);
    } catch (error) {
      if (!(error instanceof RangeError || error instanceof TypeError)) throw error;
      return refused(call, index, new ReportedToolError(`ask_user timeout: ${error.message}`));
    }
  }
  const inputs = deadline === null ? given : { ...given, deadline };
  try {
    // The schema check first, on its own: it reads only the model's arguments, so its failure is
    // the model's to read. The tool was resolved when the request was built, so it is there.
    toolset.checkArguments(ref, inputs, { trusted: deadline !== null });
  } catch (error) {
    return refused(call, index, new ReportedToolError((error as Error).message, { cause: error }));
  }
  let checked: CheckedCall;
  try {
    checked =
      deadline === null
        ? await toolset.validate(ref, inputs, { signal: ctx.signal })
        : await toolset.validateTrusted(ref, inputs, { signal: ctx.signal });
  } catch (error) {
    // A check the stop cut short is the stop, not a failed check.
    checkNodeStopped(turn);
    // The arguments are checked as part of the call, so the validator's issues and a reported
    // error are the call's result.
    if (isReportedToolError(error)) return refused(call, index, error);
    if (isToolCheckError(error)) return refused(call, index, new ReportedToolError((error as Error).message, { cause: error }));
    return { error };
  }
  // The key names the reply's `model_call` step and the call's place in it. Steps outlive a start
  // and a resumed start numbers its steps after the recorded ones, so a key never names two
  // calls that ran: a reply a crash cut before its `model_call` was written ran no tool. Outside a
  // run (no run id) the tool set gives each call a fresh id.
  const callId = agentCallId(turn, index);
  const attempt = 1 + turn.steps.recordedStarts(turn.n, index);
  // The host's release stands until the call has a result: one sent again isn't asked about.
  const released = callId !== undefined && turn.steps.recordedRelease(callId);
  const interrupted = new AbortController();
  const steered = new AbortController();
  // A steer or an interrupt moves a call in background mode instead of stopping it, so its tool's
  // signals for them never abort; `ask`, its `onYield`, reads them only once the call moves.
  let signals = { interrupted: interrupted.signal, steered: steered.signal };
  const ask = (signal: AbortSignal, background: BackgroundContext) =>
    toolset.askYield(checked, { node: ctx.nodeId, callId, attempt, signal, ...signals, background });
  const window = windowPlan(ctx, resolved, call.name, callId, read?.waitS ?? null, ask);
  // Before the hook is asked about it.
  if (window !== null && !released && attempt === 1) {
    const open = ctx.background!.calls(ctx.steerInbox!.inbox).filter((each) => each.state === "open").length;
    const capped = capRefusal(open + group.filter((each) => each.window !== null).length);
    if (capped !== null) return { planned: { ...refused(call, index, new ReportedToolError(capped)).planned, capped }, safe: true };
  }
  if (window !== null) {
    const never = new AbortController().signal;
    signals = { interrupted: never, steered: never };
  }
  const backgroundCalls = backgroundCallsOf(ctx, callId ?? `${ctx.nodeId}/${turn.n}/${index}`);
  const invoke = (signal: AbortSignal, background: BackgroundContext | null = null) =>
    toolset.invoke(checked, { node: ctx.nodeId, callId, attempt, signal, ...signals, background, backgroundCalls });
  // Under the hook, every call is asked about but an `ask_user` call of the run's ask handler,
  // which waits for a person already. The tool the name resolves to decides, not the name: a
  // node's own tool comes first, under any name.
  const origin = toolset.sourceOf(ref);
  const source = toolset.gate === null || released || asksUser(origin) ? null : origin;
  const options = { node: ctx.nodeId, callId, attempt, signal: nodeSignal(turn), ...signals };
  const failed = refusal ?? gateFailedText(attempt);
  const target = source === null ? null : { read: () => toolset.gateTarget(checked, options), failed };
  const gate = { source, target, attempt };
  const planned = { call, index, callId, deadline, refused: null, flow: origin.kind === "flow", ...gate, interrupted, steered, window, invoke };
  return { planned: { ...planned, claims: backgroundCalls }, safe: toolset.isConcurrencySafe(checked) };
}

/**
 * Plan a call of a background built-in (`runBuiltin`): never asked about, as `load_skill` isn't,
 * and sent again after a cut. `background_list` may run beside other calls; the other two run alone.
 */
function builtinCall(turn: ToolTurn, call: ToolCallPart, index: number): CallCheck {
  const [interrupted, steered] = [new AbortController(), new AbortController()];
  const claims = backgroundCallsOf(turn.ctx, agentCallId(turn, index) ?? `${turn.ctx.nodeId}/${turn.n}/${index}`);
  const invoke = (signal: AbortSignal) =>
    runBuiltin(turn.ctx, call.name, call.arguments!, { claims, signal, steered: steered.signal, interrupted: interrupted.signal });
  const planned = { call, index, callId: undefined, deadline: null, refused: null, flow: false, window: null, claims };
  const gate = { source: null, target: null, attempt: 1, interrupted, steered };
  return { planned: { ...planned, ...gate, invoke }, safe: call.name === BACKGROUND_LIST };
}

/**
 * Whether `source` is the run's ask handler's: reserved names keep any other host, group, MCP or
 * registry tool from the top-level name `ask_user`.
 */
function asksUser(source: GatedSource): boolean {
  return source.kind === "host" && source.group === null && source.tool === ASK_USER;
}

/**
 * Plan a call refused before it reaches its tool: one that rejects with `error`, a reported error
 * the model reads as the call's error result, and runs alone.
 */
function refused(call: ToolCallPart, index: number, error: unknown): { planned: PlannedCall; safe: boolean } {
  const invoke = () => Promise.reject(error);
  const planned = { call, index, callId: undefined, deadline: null, refused: { error }, flow: false, window: null };
  const gate = { source: null, target: null, attempt: 1, interrupted: new AbortController(), steered: new AbortController() };
  return { planned: { ...planned, ...gate, invoke }, safe: false };
}

/**
 * Fail the node at a call whose check faulted (its validator threw): publish the brackets of a call that
 * threw, since the arguments are checked as part of the call, then throw `error`.
 */
async function faultCall(turn: ToolTurn, call: ToolCallPart, index: number, error: unknown): Promise<never> {
  // Rejects with the check's error once its brackets are published.
  await observeToolCall(turn.live, () => Promise.reject(error), identityOf(turn, call, index), {
    signal: nodeSignal(turn),
    text: (value) => toolText(call.name, value),
  });
  throw error;
}

/**
 * Run one group's calls together and commit their results in call order.
 *
 * With the host's check (`ToolSet.gate`), the hook is asked about each call with a source
 * (`PlannedCall.source`), in call order, before any of the group's calls starts (`askGate`). Once
 * every answer is in, or the node stops or the agent takes an interrupt, nothing awaits until the
 * calls start: a stop or an interrupt ends the group (`caught`), writing nothing else. Then each
 * decision is written in call order: a refusal, or an answer that isn't a valid decision
 * (`decide`), as a `refused` result with its brackets; a hold (`pending()`) as its hold step,
 * whose `group_end` is the group's last call. A stop or an interrupt a host delivered while those
 * steps committed ends the group the same way. Then the holds pend and the other calls start, each
 * allowed call's note going on its first record. A held call doesn't start. A hold outside a durable
 * run fails the group before anything of it is written.
 *
 * A `calls_started` step names the calls that start, but a flow's, whose `pending` step starts it:
 * once that step is on disk, nothing awaits until each has started. So a call that started is named,
 * and only a failure of the host's, or a stop, as they start leaves one named that didn't.
 *
 * The calls share one child signal of the node's, and each call's own interrupt
 * (`PlannedCall.interrupted`) follows the agent's, and its steer signal (`PlannedCall.steered`)
 * watches the agent's steer inbox, from before the hook is asked until the call settles. Each
 * starts in call order; the first to fail (in time; a `ReportedToolError` is the call's error
 * result, not a failure, and so is a rejection with the abort of the call's own interrupt, which
 * the model reads as `TOOL_INTERRUPTED_OUTCOME`, or of its steer signal, read as
 * `TOOL_STEERED_OUTCOME`; a result `toolText` refuses is a failure) aborts the group's signal, and
 * no further call starts. As each call finishes with a result, its text is computed and written as
 * a `tool_result` step at once, in finish order, unless the node has stopped by then; a call whose
 * handler returned `pending()` is written as a `pending` step instead and gets no tool message (the
 * loop returns `Pending`). An agent outside a durable run can't pend: that fails the group. Every
 * started call is awaited; then a stop wins, else the first failure is thrown with nothing of the
 * group committed. A stop, then a host interrupt, is checked before the group starts.
 *
 * With `resend`, the group is one call that started before a cut (`settleCut`). So it is never
 * skipped, held or refused: it is closed `crashed` when the hook holds or refuses it, or the agent
 * takes an interrupt before the hook let it run. Without the hook an interrupt doesn't keep it from
 * being sent again, with its own interrupt aborted.
 *
 * @returns How the group ended (`GroupEnd`).
 * @throws AgentLoopError, before anything of the group is asked or written, when the host checks
 *   a call outside a run (`gatedCall`), or holds one outside a durable run.
 */
async function runGroup(turn: ToolTurn, group: readonly PlannedCall[], { resend = false }: { resend?: boolean } = {}): Promise<GroupEnd> {
  const { live } = turn;
  const hook = turn.toolset.gate;
  const groupEnd = group.at(-1)!.index;
  if (resend && hook === null) checkNodeStopped(turn);
  else if (caught(turn)) return caughtEnd(turn, group, resend);
  const asking = hook === null ? [] : group.filter(isAsked).map((planned) => gatedCall(turn, planned, groupEnd));
  const capped = new Map(group.flatMap((planned) => (planned.capped === undefined ? [] : [[planned, planned.capped] as const])));
  for (const [planned, text] of capped) refuse(turn, planned, text);
  const unlinks = new Map(group.map((planned) => [planned, linkCall(turn, planned)]));
  let refusals: ReadonlyMap<PlannedCall, string> = capped;
  let notes: ReadonlyMap<PlannedCall, string> = NO_RULINGS;
  let holds: ReadonlySet<AskedCall> = NO_HOLDS;
  /** Whether `planned` is held. */
  const held = (planned: PlannedCall) => isAsked(planned) && holds.has(planned);
  const signal = nodeSignal(turn);
  const controller = new AbortController();
  const relay = () => controller.abort(signal!.reason);
  // Set in a callback, so declared wide: a `null` initializer would narrow it for good.
  let failure = null as { error: unknown } | null;
  /** The ends each call's written result showed. */
  const written = new Map<PlannedCall, readonly ShownEnd[]>();
  const fail = (error: unknown) => {
    // Only the first failure in time is kept and aborts; aborting again changes nothing.
    failure ??= { error };
    controller.abort(error);
  };
  /**
   * Take the text the model reads for one call's result and write its step, with the host's
   * note, as the call finishes; a result with no text, or a write that throws, fails the group. A
   * pended call writes its `pending` step.
   */
  const settle = (planned: PlannedCall, startedAt: number | null, value: unknown, reported: boolean): ToolOutcome => {
    const { call, index, callId, deadline } = planned;
    const note = notes.get(planned) ?? null;
    // A moved call's yield is written already.
    if (value instanceof Moved) return { content: value.text, reported: false };
    try {
      // A flow call pends without a host: the run grows the flow's scope and answers it, so it
      // needs no durable log.
      if (!reported && isFlowCall(value)) {
        if (callId === undefined || turn.ctx.steps === undefined) {
          throw new AgentLoopError(`agent node ${reprText(turn.ctx.nodeId)}: flow tool ${reprText(call.name)} runs only in a run`);
        }
        if (signal?.aborted) return { pending: callId };
        const fields = {
          callId, tool: call.name, toolCallId: call.id, reply: turn.n, index, deadline, flowArguments: value.arguments, note,
        };
        // Arguments too large to record are the model's to fix, as its result.
        const tooLarge = turn.steps.pendingTooLarge(fields);
        if (tooLarge !== null) {
          turn.steps.toolResult({ callId: call.id, startedAt, output: tooLarge, isError: true, note }, { settled: true });
          observeFlowCallFinished(live, identityOf(turn, call, index), { error: "failed" });
          return { content: tooLarge, reported: true };
        }
        turn.steps.pending(fields);
        turn.pended.set(index, callId);
        return { pending: callId };
      }
      if (!reported && isPending(value)) {
        if (callId === undefined || turn.ctx.steps === undefined || !turn.ctx.steps.durable) {
          throw new AgentLoopError(
            `agent node ${reprText(turn.ctx.nodeId)}: tool ${reprText(call.name)} returned pending() outside a durable run; ` +
              "give the run a log",
          );
        }
        if (!signal?.aborted) {
          turn.steps.pending({ callId, tool: call.name, toolCallId: call.id, reply: turn.n, index, deadline, note });
          turn.pended.set(index, callId);
        }
        return { pending: callId };
      }
      const content = reported ? reportedText(call.name, value) : toolText(call.name, value);
      // Once the node stopped, the stop may be what ended the call, so its result isn't written.
      if (!signal?.aborted) {
        // Only a result the model reads as the call's own shows the ends it claimed.
        const shows = reported ? [] : (planned.claims?.shows() ?? []);
        // What the model doesn't read of the error stays for the host.
        const detail = reported && ownModelText(value) !== null ? (value as Error).message : null;
        const result = { callId: call.id, startedAt, output: content, isError: reported, note, shows, detail };
        turn.steps.toolResult(result, { settled: true });
        written.set(planned, shows);
      }
      return { content, reported };
    } catch (error) {
      fail(error);
      return { error };
    }
  };
  try {
    if (hook !== null && asking.length > 0) {
      const { answers, wait } = askGate(turn, hook, asking);
      if (wait !== null) await wait;
      // From here to the starts nothing awaits, so no stop or interrupt lands between the last
      // check and a start.
      if (caught(turn)) return caughtEnd(turn, group, resend);
      const ruled = decide(turn, asking, answers);
      ({ notes, holds } = ruled);
      refusals = new Map([...capped, ...ruled.refusals]);
      if (holds.size > 0 && turn.ctx.steps?.durable !== true) {
        const name = reprText([...holds][0]!.call.name);
        throw new AgentLoopError(
          `agent node ${reprText(turn.ctx.nodeId)}: beforeToolCall held tool ${name} outside a durable run; give the run a log`,
        );
      }
      if (resend && ruled.refusals.size + holds.size > 0) {
        const { call, index } = group[0]!;
        // A hold says its call's tool never ran.
        const where = `node ${reprText(turn.ctx.nodeId)}: beforeToolCall held tool ${reprText(call.name)}`;
        if (holds.size > 0) warn(`${where}, sent again after a cut; it may have run, so it is closed crashed`);
        closeCrashed(turn, call, index, ruled.refusals.get(group[0]!));
        return "ran";
      }
      for (const planned of group) {
        const text = ruled.refusals.get(planned);
        if (text !== undefined) refuse(turn, planned, text);
        else if (isAsked(planned) && holds.has(planned)) {
          hold(turn, planned, asking.find((each) => each.planned === planned)!.call.target, groupEnd);
        }
      }
      // A host's `onEvent` can deliver while those steps commit.
      if (caught(turn)) return "skipped";
      for (const planned of holds) turn.pended.set(planned.index, planned.callId!);
    }
    // Before the step below, whose append can stop the run. Removed once the group settles, so a
    // long loop leaves no listeners on the node's signal.
    signal?.addEventListener("abort", relay, { once: true });
    const starting = group.filter((planned) => !refusals.has(planned) && !held(planned) && planned.refused === null && !planned.flow);
    if (starting.length > 0) turn.steps.callsStarted(turn.n, starting.map((planned) => planned.index));
    const settling: Promise<SettledCall>[] = [];
    for (const planned of group) {
      if (refusals.has(planned) || held(planned)) continue;
      if (controller.signal.aborted) break;
      const { call, index } = planned;
      let started = false;
      let startedAt: number | null = null;
      const running = observeToolCall(
        live,
        async () => {
          // The host may have stopped the run as it got the started event.
          signal?.throwIfAborted();
          started = true;
          if (planned.refused === null && !planned.flow) startedAt = turn.steps.now();
          try {
            if (planned.window === null) return await planned.invoke(controller.signal);
            return await runInWindow(turn, planned, startedAt!, controller.signal);
          } catch (error) {
            throw storageFault(error);
          } finally {
            // A call that returned never learns of a later interrupt or steer.
            unlinks.get(planned)!();
          }
        },
        identityOf(turn, call, index),
        { signal, text: (value) => (value instanceof Moved ? value.text : toolText(call.name, value)) },
      );
      const outcome = running.then(
        (value): ToolOutcome => settle(planned, startedAt, value, false),
        (error): ToolOutcome => {
          // A call whose started event threw or stopped the run never ran: what was thrown is the host's.
          if (started && isReportedToolError(error)) return settle(planned, startedAt, error, true);
          // A tool that passed its interrupt or its steer signal on (to a timer, `fetch`, `spawn`)
          // rejects with its abort: the user's act, which the model reads, not the tool's failure.
          // A call in background mode never gets either signal.
          const foreground = started && planned.window === null;
          if (foreground && abortOf(planned.interrupted.signal, error)) {
            return settle(planned, startedAt, new ReportedToolError(TOOL_INTERRUPTED_OUTCOME), true);
          }
          if (foreground && abortOf(planned.steered.signal, error)) {
            return settle(planned, startedAt, new ReportedToolError(TOOL_STEERED_OUTCOME), true);
          }
          fail(error);
          return { error };
        },
      );
      // As the call settles, however it ended, the claims its result didn't show lapse.
      void outcome.then(() => planned.claims?.settle(written.get(planned) ?? []));
      settling.push(outcome.then((ended) => ({ planned, outcome: ended })));
      // `invoke` runs synchronously unless publishing the started event threw or stopped the run;
      // its rejection is seen only later, so the next call must not start in the meantime.
      if (!started) break;
    }
    const settled = await Promise.all(settling);
    // A stop pending when the calls settle wins over the first failure and over their results.
    checkNodeStopped(turn);
    if (failure !== null) throw failure.error;
    const outcomes = new Map(settled.map(({ planned, outcome }) => [planned, outcome]));
    for (const planned of group) {
      // A held call has no result yet; the loop returns before the model reads any.
      if (held(planned)) continue;
      const refusal = refusals.get(planned);
      const outcome = refusal === undefined ? outcomes.get(planned)! : { content: refusal, reported: true };
      // Neither has a pended call. No outcome is an error: a failure was thrown above.
      if ("content" in outcome) turn.texts.set(planned.index, outcome);
    }
  } finally {
    signal?.removeEventListener("abort", relay);
    for (const unlink of unlinks.values()) unlink();
  }
  return holds.size > 0 ? "held" : "ran";
}

/**
 * How a group ended: a host interrupt caught it before its calls started, so they and every later
 * call that didn't start are skipped; it held a call, so the reply's later calls wait until the hold
 * is answered; or each of its calls has its result or pended.
 */
type GroupEnd = "skipped" | "held" | "ran";

/** What the hook answered about one call: its value, or what it threw or rejected with. */
type GateAnswer = { readonly value: unknown } | { readonly fault: unknown };

/**
 * A valid decision of the hook: run the call, with its note (`null` for none), refuse it with the
 * text the model reads, or hold it.
 */

/**
 * One call the hook is asked about and what it sees of it, with why its target failed, which
 * refuses it before the hook is asked (`null` when it didn't).
 */
interface Asked {
  readonly planned: AskedCall;
  readonly call: GatedCall;
  readonly fault: string | null;
}

/** A planned call the hook is asked about: one with a source and a target. */
type AskedCall = PlannedCall & { readonly source: GatedSource; readonly target: GateTarget };

/** Whether the hook is asked about `planned` (`PlannedCall.source`). */
function isAsked(planned: PlannedCall): planned is AskedCall {
  return planned.source !== null;
}

/** No refusals or notes: a group the hook isn't asked about. */
const NO_RULINGS: ReadonlyMap<PlannedCall, string> = new Map();

/** No holds: a group the hook isn't asked about. */
const NO_HOLDS: ReadonlySet<AskedCall> = new Set();

/**
 * Whether the agent holds an interrupt before a group's calls start.
 *
 * @throws The node's stop reason: a stop wins.
 */
function caught(turn: ToolTurn): boolean {
  checkNodeStopped(turn);
  return turn.interrupt?.aborted === true;
}

/** How `group` ends once `caught`: its calls are skipped, but a `resend`, which may have run. */
function caughtEnd(turn: ToolTurn, group: readonly PlannedCall[], resend: boolean): GroupEnd {
  if (!resend) return "skipped";
  closeCrashed(turn, group[0]!.call, group[0]!.index);
  return "ran";
}

/**
 * Ask `hook` about each of `asking`, in call order, before any await, until the group is stopped
 * or interrupted: once it is, the later calls aren't asked, nor is a call whose target failed.
 * Every call is asked with one signal, which aborts once the node stops or the agent takes an
 * interrupt. A thenable answer becomes a Promise, whose rejection is a fault.
 *
 * @returns The answers by call, and `wait`, which resolves once every answer is in or the signal
 *   aborts; `null` when no answer is out. An answer still out then is ignored when it comes; there
 *   is no timeout.
 */
function askGate(
  turn: ToolTurn,
  hook: BeforeToolCall,
  asking: readonly Asked[],
): { readonly answers: ReadonlyMap<PlannedCall, GateAnswer>; readonly wait: Promise<void> | null } {
  const answers = new Map<PlannedCall, GateAnswer>();
  const stop = new AbortController();
  const unlinks = [link(nodeSignal(turn), stop), link(turn.interrupt, stop)];
  const ctx = Object.freeze({ runId: turn.toolset.runId, signal: stop.signal });
  const waits: Promise<void>[] = [];
  let open = true;
  const answer = (planned: PlannedCall, given: GateAnswer) => {
    if (open) answers.set(planned, given);
  };
  for (const { planned, call, fault } of asking) {
    if (stop.signal.aborted) break;
    if (fault !== null) continue;
    try {
      const value: unknown = hook(call, ctx);
      if (!isThenable(value)) answer(planned, { value });
      else {
        const given = Promise.resolve(value);
        waits.push(given.then((later) => answer(planned, { value: later }), (fault) => answer(planned, { fault })));
      }
    } catch (fault) {
      answer(planned, { fault });
    }
  }
  const close = () => {
    open = false;
    for (const unlink of unlinks) unlink();
  };
  if (waits.length === 0 || stop.signal.aborted) {
    close();
    return { answers, wait: null };
  }
  const stopped = new Promise<void>((resolve) => {
    stop.signal.addEventListener("abort", () => resolve(), { once: true });
  });
  return { answers, wait: Promise.race([Promise.all(waits), stopped]).then(close) };
}

/** The `scopes` of a call outside a run's steps, which no flow call encloses. */
const NO_SCOPES: readonly FlowCallScope[] = Object.freeze([]);

/**
 * Return what the hook sees of `planned`, in a group whose last call is `groupEnd`, deep-frozen:
 * its arguments are a copy of the model's, so the hook can't change what the tool gets; its target
 * is what its tool says it acts on (`checkGateTarget`), whose hold the run's event bound must fit;
 * and its scopes are the flow calls enclosing the agent (`NodeSteps.flowCalls`). A target that
 * fails is `null`, beside why.
 *
 * @throws AgentLoopError when `planned` has no call id: outside a run.
 */
function gatedCall(turn: ToolTurn, planned: AskedCall, groupEnd: number): Asked {
  const { call, callId, source, attempt } = planned;
  if (callId === undefined) {
    throw new AgentLoopError(`agent node ${reprText(turn.ctx.nodeId)}: beforeToolCall checks tool calls only in a run`);
  }
  const scopes = turn.ctx.steps?.flowCalls() ?? NO_SCOPES;
  const fields = { callId, node: turn.ctx.nodeId, tool: call.name, source, arguments: call.arguments!, scopes, attempt };
  const fits = (target: Readonly<JsonObject>) => turn.steps.holdTooLarge(holdFields(turn, planned, target, groupEnd));
  return { planned, ...gatedView(fields, () => planned.target.read(), fits) };
}

/**
 * Return the hook's answers about `asking` as the group's refusals, notes and holds, in call order.
 * An answer that threw or rejected, or that isn't a valid decision (`checkDecision`), refuses its
 * call with `gateFailedText` and warns with its error, which the model never reads. A call whose
 * target failed has no answer: it is refused with its target's failure text, with a warning.
 */
function decide(
  turn: ToolTurn,
  asking: readonly Asked[],
  answers: ReadonlyMap<PlannedCall, GateAnswer>,
): {
  refusals: ReadonlyMap<PlannedCall, string>;
  notes: ReadonlyMap<PlannedCall, string>;
  holds: ReadonlySet<AskedCall>;
} {
  const refusals = new Map<PlannedCall, string>();
  const notes = new Map<PlannedCall, string>();
  const holds = new Set<AskedCall>();
  for (const { planned, fault } of asking) {
    let ruling: GateRuling;
    if (fault !== null) {
      const where = `node ${reprText(turn.ctx.nodeId)}: tool ${reprText(planned.call.name)}'s gateTarget failed`;
      warn(`${where}: ${fault}; the call is refused`);
      refusals.set(planned, planned.target.failed);
      continue;
    }
    const where = `node ${reprText(turn.ctx.nodeId)}: beforeToolCall failed for tool ${reprText(planned.call.name)}`;
    ruling = gateRuling(answers.get(planned)!, planned.attempt, where, warn);
    if ("refuse" in ruling) refusals.set(planned, ruling.refuse);
    else if ("hold" in ruling) holds.add(planned);
    else if (ruling.note !== null) notes.set(planned, ruling.note);
  }
  return { refusals, notes, holds };
}

/** Write `planned`'s refusal, `text`, as its `refused` result, then its brackets. */
function refuse(turn: ToolTurn, { call, index }: PlannedCall, text: string): void {
  turn.steps.toolResult({ callId: call.id, startedAt: null, output: text, isError: true, closed: "refused" });
  observeSkippedToolCall(turn.live, identityOf(turn, call, index), REFUSED_TOOL_ERROR);
}

/**
 * Write `planned`'s hold, with the `target` the hook saw, in a group whose last call is
 * `groupEnd`; it publishes no brackets.
 */
function hold(turn: ToolTurn, planned: AskedCall, target: Readonly<JsonObject> | null, groupEnd: number): void {
  turn.steps.hold(holdFields(turn, planned, target, groupEnd));
}

/** The fields of `planned`'s hold, with `target`, in a group whose last call is `groupEnd`. */
function holdFields(turn: ToolTurn, planned: AskedCall, target: Readonly<JsonObject> | null, groupEnd: number): HoldFields {
  const { call, index, callId, source } = planned;
  return { callId: callId!, tool: call.name, toolCallId: call.id, reply: turn.n, index, source, target, groupEnd };
}

/** Run `planned`, a call in background mode that started at `startedAt`, in its window under `group` (`windowed`). */
function runInWindow(turn: ToolTurn, planned: PlannedCall, startedAt: number, group: AbortSignal): Promise<unknown> {
  const { ctx } = turn;
  const { window: plan, callId: handle, call, steered, interrupted, invoke } = planned;
  const write = (output: string, background: YieldFields) => {
    turn.steps.toolResult({ callId: call.id, startedAt, output, isError: false, background }, { settled: true });
  };
  const inbox = ctx.steerInbox!.inbox;
  const signals = { steered: steered.signal, interrupted: interrupted.signal };
  const replySeq = ctx.steps!.seqOf(turn.n);
  const facts = { plan: plan!, handle: handle!, tool: call.name, inbox, node: ctx.nodeId, replySeq, startedAt, attempt: planned.attempt, ...signals };
  return windowed(facts, group, { background: ctx.background!, scheduler: ctx.scheduler ?? realScheduler, invoke, write });
}

/**
 * Link `planned`'s own interrupt to the agent's (`link`) and its steer signal to the agent's steer
 * inbox (`watchSteers`); return a function that undoes both.
 */
function linkCall(turn: ToolTurn, planned: PlannedCall): () => void {
  const unlinks = [link(turn.interrupt, planned.interrupted), watchSteers(turn.ctx.steerInbox, planned.steered)];
  return () => {
    for (const unlink of unlinks) unlink();
  };
}

/**
 * Abort `to` once `inbox` holds a steer, a message besides an action (`queuedBesidesActions`), which
 * the agent's next model call reads: at once when one is queued, else after the send that queues
 * one. Return a function that stops watching. Without `inbox` it does nothing.
 */
function watchSteers(inbox: SteerInbox | undefined, to: AbortController): () => void {
  if (inbox === undefined) return () => {};
  if (inbox.queuedBesidesActions()) {
    to.abort();
    return () => {};
  }
  const stop = inbox.onSend(() => {
    if (!inbox.queuedBesidesActions()) return;
    stop();
    to.abort();
  });
  return stop;
}

/**
 * Whether a call's rejection `error` is the abort of its aborted `signal` (its interrupt or its
 * steer signal): the signal's reason, or an `AbortError`, which an API given the signal rejects
 * with and which a module tool's thread sends back by name.
 */
function abortOf(signal: AbortSignal, error: unknown): boolean {
  if (!signal.aborted) return false;
  try {
    return error === signal.reason || (error instanceof Error && error.name === "AbortError");
  } catch {
    // A thrown Proxy whose traps throw is no abort.
    return false;
  }
}

/** The yian id of call `index` of the turn's reply, `<run>/<node>/<n>/<index>`; `undefined` outside a run. */
function agentCallId(turn: ToolTurn, index: number): string | undefined {
  const runId = turn.toolset.runId;
  return runId ? `${runId}/${turn.ctx.nodeId}/${turn.n}/${index}` : undefined;
}

/** The node's stop signal: the context's, else the tool set's run signal. */
function nodeSignal(turn: ToolTurn): AbortSignal | undefined {
  return turn.ctx.signal ?? turn.toolset.signal;
}

/** Throw the node's stop reason if it stopped, whichever signal carries the stop. */
function checkNodeStopped(turn: ToolTurn): void {
  nodeSignal(turn)?.throwIfAborted();
}

/** One call's identity on its brackets. */
function identityOf(turn: ToolTurn, call: ToolCallPart, index: number): ToolCallIdentity {
  const { id: toolCallId, name } = call;
  return { n: turn.n, callIndex: index, toolCallId, name, arguments: call.arguments };
}

/**
 * @internal Throw `TypeCheckError` if two of a reply's tool calls share an id.
 *
 * Results are paired with their calls by id, so calls sharing one couldn't be told apart (the
 * conversation sent next, a replay and an AGENT's new messages would all give each the last
 * result).
 */
export function rejectInvalidReply(reply: Message): void {
  const names = new Map<string, string>();
  for (const part of reply.parts) {
    if (!(part instanceof ToolCallPart)) continue;
    const first = names.get(part.id);
    if (first !== undefined) {
      throw new TypeCheckError(
        `the reply has two tool calls with id ${reprText(part.id)} (${escapeText(first)} and ${escapeText(part.name)}); ` +
          "each tool call in a reply needs its own id",
      );
    }
    names.set(part.id, part.name);
  }
}
