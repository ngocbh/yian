/**
 * `yian chat`: a terminal host that sends each typed line to a flow's `Inbox(str)` or
 * `Inbox(Message)` input and advances the run. Driven in process on a scripted stdin (a fake TTY where keys matter), the
 * run's clock virtual and its signals a test emitter, so no model, timer or real signal is needed.
 */
import { afterAll, afterEach, beforeEach, describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import {
  existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  inboxChat,
  inboxDrained,
  type InboxChatDeps,
  type InboxChatHost,
  type InboxChatOptions,
  type InboxNews,
  runOrChat,
  type RunOrChatOptions,
} from "../../src/cli/inbox_chat.ts";
import { ChatView } from "../../src/cli/chat_view.ts";
import { main } from "../../src/cli/index.ts";
import { type CliIo, holdForRefresh, HostStop, UsageError, type Writer } from "../../src/cli/utils.ts";
import { ModelCallStarted, type RunEvent } from "../../src/events.ts";
import { type ChatModel, EventStream, Finish, PartDone, TextDelta } from "../../src/llm/events.ts";
import { Message, type Request as ModelRequest, TextPart, ToolResultPart } from "../../src/llm/messages.ts";
import { ApiKeyCredentials, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { refreshSent } from "../../src/llm_clients/auth/refreshes.ts";
import { FileLockError, lockFile, virtualScheduler } from "../../src/platform.ts";
import {
  advance,
  backgroundCalls,
  cancel,
  disposeBackground,
  inspectRun,
  readRunIndex,
  runFlow,
  send,
  withdraw,
} from "../../src/run.ts";
import {
  InboxClosedRecord,
  InboxWithdrawnRecord,
  InterruptedRecord,
  NodeStartedRecord,
  NodeStepRecord,
  NodeWaitingRecord,
  PoolCommitRecord,
  readRunLog,
  RunCancelledRecord,
  type RunRecord,
  RunStoppedRecord,
  RunWaitingRecord,
} from "../../src/runtime/log.ts";
import type { ToolContext } from "../../src/tools/context.ts";
import { defaultIdentity, defaultLocation } from "../../src/cli/memory_bind.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { FunctionTool } from "../../src/tools/function_tools.ts";
import { McpSdkMissingError, McpServer, mcpServer } from "../../src/tools/mcp.ts";
import { type ToolEntry, toolGroups } from "../../src/tools/registry.ts";
import { ToolModuleThread } from "../../src/tools/module_thread.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { backgroundModule } from "../helpers/background_module.ts";
import {
  callReply,
  chatServing,
  chatText,
  NO_ENV,
  recording,
  serving,
  SUMMARIZER_FIRST_LINE,
  textReply,
  withFetch,
  writeSmallBudgetChat,
} from "../helpers/run_state_fixtures.ts";
import { toHost } from "../../src/typesys/values.ts";
import { withAppendHook } from "../helpers/append_hook.ts";
import { childAlive, killMarkers, pids, stdioOptions, strayProcesses, waitFor } from "../helpers/mcp_helpers.ts";
import { heldScheduler } from "../helpers/schedulers.ts";
import { seedLogin } from "../helpers/seed_login.ts";
import { EXPIRED } from "../helpers/slow_refresh.ts";
import {
  CTRL_C,
  CTRL_D,
  CTRL_U,
  ENTER,
  ESCAPE,
  FakeInput,
  FakeOutput,
  PASTE_END,
  PASTE_START,
  screen,
} from "./terminal_both_runtimes.ts";

const TIMEOUT = 10_000;
const INTERRUPTING = "(interrupting the reply; Ctrl-C again within 2 s to cancel the run)";
const STOPPING = "(stopping the reply)";

let tmp: string;
let stdin: FakeInput | undefined;
let release: (() => void) | undefined;
let signals: EventEmitter;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-cli-chat-"));
  signals = new EventEmitter();
});

afterEach(async () => {
  release?.();
  release = undefined;
  stdin?.end();
  stdin = undefined;
  signals.removeAllListeners();
  // No test leaves a background call, or the module thread it runs on, behind.
  await disposeBackground();
  rmSync(tmp, { recursive: true, force: true });
});

/** Write `text` to `tmp/<name>` and return its path. */
function flowFile(text: string, name = "chat.yaml"): string {
  const path = join(tmp, name);
  writeFileSync(path, text);
  return path;
}

/** A writer collecting what it is given. */
function sink() {
  const chunks: string[] = [];
  const out: Writer = { write: async (text) => void chunks.push(text) };
  return { out, text: () => chunks.join("") };
}

/**
 * A fresh io over a scripted stdin (a fake TTY when `tty`), its outputs collected and marked TTYs
 * when `outTty`.
 */
function chatIo({
  tty = false,
  outTty = false,
  env = {},
}: { tty?: boolean; outTty?: boolean; env?: Record<string, string> } = {}) {
  stdin = new FakeInput({ tty });
  const out = sink();
  const err = sink();
  // A TTY chat draws on a TTY stderr; a piped one on a plain one.
  const stderrStream = new FakeOutput({ tty });
  const io: CliIo = {
    stdout: { ...out.out, isTTY: outTty },
    stderr: { ...err.out, isTTY: outTty },
    stdin,
    stderrStream,
    env: (name) => (Object.hasOwn(env, name) ? env[name] : NO_ENV(name)),
  };
  return { io, stdin, stdout: out.text, stderr: err.text };
}

/**
 * `chat` on `flow` with a fresh log, the virtual clock and the test's signals; `extra` holds test
 * seams and what a host supplies, split between the two.
 */
async function runChat(
  flow: string,
  io: CliIo,
  options: Partial<InboxChatOptions> = {},
  extra: InboxChatDeps & InboxChatHost = {},
): Promise<{ code: number; log: string }> {
  const log = join(tmp, "run.jsonl");
  const { tools, callTools, news, onInterrupt, by, inputs, skills, runId, flow: loaded, queue, ...deps } = extra;
  const code = await inboxChat(
    flow,
    { inputValues: [], engineTrace: false, log, ...options },
    io,
    { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals, ...deps },
    { tools, ...(callTools ? { callTools } : {}), news, onInterrupt, by, inputs, skills, runId, flow: loaded, queue },
  );
  return { code, log };
}

/** The records of the log at `log`. */
function records(log: string) {
  return readRunLog(log).map((envelope) => envelope.record);
}

/** Resolve once `check` holds, polling each turn of the event loop. */
async function until(check: () => boolean): Promise<void> {
  while (!check()) await new Promise((resolve) => setTimeout(resolve, 1));
}

/** Wait past readline's escape timeout, so a lone Escape written before arrives as the Escape key. */
function pastEscapeTimeout(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 600));
}

/** A chat turn per line: take everything sent, reply with `reply` (YAML lines, 6 spaces in). */
function turnFlow(reply: string, { input = "", nodes = "" } = {}): string {
  return `id: echo_chat
name: echo_chat
input:
  messages: !Inbox(str)
${input}defs:
  turn:
    input:
      said: !list(str)
      closed: !bool
      messages: !Inbox(str)
${input.replace(/^ {2}/gm, "      ")}    nodes:
      heard:
        kind: call
        call: take
        input:
          from: \${input.messages}
          take: all
${nodes}${reply}    output:
      said: \${input.said + heard.output.events}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input:
      said: []
      closed: false
      messages: \${input.messages}
${input.replace(/^ {2}(\w+):.*$/gm, "      $1: ${input.$1}")}    while: not closed
output: \${chat.output.said}
`;
}

const ECHO_REPLY = `      reply:
        kind: code
        input:
          events: \${heard.output.events}
        output: !str
        code: |
          return "echo: " + inputs["events"].join(" | ");
`;

const ECHO = turnFlow(ECHO_REPLY);

/** ECHO over an `Inbox(Message)`, echoing each message's text. */
const MESSAGE_ECHO = turnFlow(ECHO_REPLY.replace('inputs["events"]', 'inputs["events"].map((m) => m.parts[0].text)'))
  .replaceAll("Inbox(str)", "Inbox(Message)")
  .replace("said: !list(str)", "said: !list(Message)");

/** One turn: take a line, ask about it, reply. */
const ASK_ONCE = `id: once
name: once
input:
  messages: !Inbox(str)
nodes:
  heard:
    kind: call
    call: take
    input:
      from: \${input.messages}
  question:
    kind: code
    input:
      events: \${heard.output.events}
    output: !str
    code: |
      return "Sure about " + inputs["events"].join(" ") + "?";
  sure:
    kind: call
    call: ask
    input:
      prompt: \${question.output}
    output: !str
  reply:
    kind: code
    input:
      events: \${heard.output.events}
      sure: \${sure.output}
    output: !str
    code: |
      return "echo: " + inputs["events"].join(" | ") + " (" + inputs["sure"] + ")";
output: \${reply.output}
`;

/** A chat turn that sleeps 60 s after taking the lines, then replies. */
const NAP_NODES = `      delay:
        kind: code
        input:
          events: \${heard.output.events}
        output: !str
        code: |
          return "60s";
      nap:
        kind: call
        call: sleep
        input:
          for: \${delay.output}
`;
const NAP_REPLY = `      reply:
        kind: code
        input:
          events: \${heard.output.events}
          napped: \${nap.output}
        output: !str
        code: |
          return "echo: " + inputs["events"].join(" | ");
`;
const NAP = turnFlow(NAP_REPLY, { nodes: NAP_NODES });

describe("yian chat", () => {
  test(
    "each line is sent and answered; /exit closes the inbox and the run succeeds",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.write("hi\nthere\n/exit\n");
      const { code, log } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(0);
      // The closing turn takes nothing and still replies.
      expect(stdout()).toBe("echo: hi\necho: there\necho: \n");
      expect(stderr()).toContain(`Run log: ${log}`);
      expect(stderr()).toContain("session ended");
      const sent = records(log).filter(
        (record) => record instanceof PoolCommitRecord && record.key === "__start__.messages",
      );
      expect(sent.length).toBe(2);
      expect(records(log).filter((record) => record instanceof InboxClosedRecord).length).toBe(1);
      expect(inspectRun(log).status).toBe("succeeded");
      // Off a TTY the prompt is plain: no escape codes or carriage returns on stderr.
      expect((io.stderrStream as FakeOutput).text).toBe("> You: \n".repeat(3));
    },
    TIMEOUT,
  );

  test(
    "a memory input gets its default, said once it is made, and is bound again for each turn",
    async () => {
      const home = join(tmp, "home");
      const keep = `id: keep
name: keep
input:
  messages: !Inbox(str)
  lessons: !FileMemory
nodes:
  heard:
    kind: call
    call: take
    input:
      from: \${input.messages}
  add:
    kind: call
    call: {lessons: append}
    depends_on: [heard]
    input: {path: MEMORY.md, text: kept}
output: \${add.output.path}
`;
      const { io, stdin, stderr } = chatIo({ env: { HOME: home } });
      stdin.write("hi\n");
      const { code } = await runChat(flowFile(keep), io);
      expect(code, stderr()).toBe(0);
      const projects = readdirSync(join(home, ".yian", "memory"));
      expect(projects).toHaveLength(1);
      const location = join(realpathSync(home), ".yian", "memory", projects[0]!, "keep", "lessons");
      expect(stderr()).toContain(`memory lessons: ${projects[0]}/keep/lessons at ${location} (new)\n`);
      expect(readFileSync(join(location, "MEMORY.md"), "utf8")).toBe("kept");
      expect(stderr()).toContain("session ended");
    },
    TIMEOUT,
  );

  test(
    "a memory that refuses to open fails the chat with its reason, before the run starts",
    async () => {
      const home = join(tmp, "home");
      const flow = flowFile(
        "id: keep\nname: keep\ninput:\n  messages: !Inbox(str)\n  lessons: !FileMemory\nnodes:\n  heard:\n" +
          "    kind: call\n    call: take\n    input:\n      from: ${input.messages}\noutput: done\n",
      );
      const location = defaultLocation(home, defaultIdentity(realpathSync(tmp), "keep", "lessons"), "FileMemory");
      mkdirSync(join(location, ".yian", "tmp"), { recursive: true });
      writeFileSync(join(location, ".yian", "identity"), "someone/else");
      const { io, stdin, stderr } = chatIo({ env: { HOME: home } });
      stdin.write("hi\n");
      const { code, log } = await runChat(flow, io);
      expect(code).toBe(1);
      expect(stderr()).toContain("chat failed: memory `lessons`: this memory is");
      expect(existsSync(log)).toBe(false);
    },
    TIMEOUT,
  );

  test(
    "/quit closes the inbox too",
    async () => {
      const { io, stdin, stdout } = chatIo();
      stdin.write("hi\n/quit\n");
      const { code } = await runChat(flowFile(ECHO), io);
      expect([code, stdout()]).toEqual([0, "echo: hi\necho: \n"]);
    },
    TIMEOUT,
  );

  test(
    "the end of input is /exit",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.end("hi\n");
      const { code, log } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(0);
      expect(stdout()).toBe("echo: hi\necho: \n");
      expect(stderr()).toContain("session ended");
      expect(inspectRun(log).status).toBe("succeeded");
    },
    TIMEOUT,
  );

  test(
    "Ctrl-C at the prompt cancels the run",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo({ tty: true });
      stdin.write(CTRL_C);
      const { code, log } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(130);
      expect(stderr()).toContain("chat cancelled");
      expect(stderr()).not.toContain("Ctrl-C again");
      expect(stdout()).toBe("");
      expect(records(log).at(-1)).toBeInstanceOf(RunCancelledRecord);
    },
    TIMEOUT,
  );

  test(
    "SIGINT twice within 2 s while a turn runs cancels it through the live engine",
    async () => {
      const { started, tools } = holdTool();
      const { io, stdin, stderr } = chatIo();
      stdin.write("hi\n");
      const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
      const chatting = runChat(flowFile(HOLD), io, {}, { tools, scheduler });
      await started;
      signals.emit("SIGINT");
      await until(() => stderr().includes(INTERRUPTING));
      await scheduler.sleep(1_000);
      signals.emit("SIGINT");
      const { code, log } = await chatting;
      expect(code).toBe(130);
      expect(stderr()).toContain("chat cancelled");
      expect(records(log).at(-1)).toBeInstanceOf(RunCancelledRecord);
    },
    TIMEOUT,
  );

  test(
    "two SIGINTs 3 s apart during one turn both interrupt; with no agent to cut, the first records an empty Stop and the second nothing",
    async () => {
      const { started, tools } = holdTool();
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.write("hi\n");
      const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
      const chatting = runChat(flowFile(HOLD), io, {}, { tools, scheduler });
      await started;
      const log = join(tmp, "run.jsonl");
      signals.emit("SIGINT");
      await until(() => stderr().includes(INTERRUPTING));
      await scheduler.sleep(3_000);
      signals.emit("SIGINT");
      await until(() => stderr().split(INTERRUPTING).length - 1 === 2);
      // Give the second interrupt time to settle before the turn ends.
      await new Promise((resolve) => setTimeout(resolve, 50));
      const first = release!;
      first();
      await until(() => stdout().includes("released"));
      // The closing turn calls `hold` again; release that call too.
      stdin.write("/exit\n");
      await until(() => release !== first);
      release!();
      const { code } = await chatting;
      expect(code).toBe(0);
      expect(stderr()).not.toContain("chat cancelled");
      const stops = records(log).filter((record) => record instanceof InterruptedRecord);
      expect(stops.map((record) => [...(record as InterruptedRecord).nodes])).toEqual([[]]);
    },
    TIMEOUT,
  );

  test(
    "SIGTERM stops the run and leaves its log",
    async () => {
      const { started, tools } = holdTool();
      const { io, stdin, stderr } = chatIo();
      stdin.write("hi\n");
      const chatting = runChat(flowFile(HOLD), io, {}, { tools });
      await started;
      signals.emit("SIGTERM");
      const { code, log } = await chatting;
      expect(code).toBe(130);
      expect(stderr()).toContain(`chat stopped; the run is in ${log}`);
      expect(records(log).at(-1)).toBeInstanceOf(RunStoppedRecord);
      expect(signals.listenerCount("SIGTERM") + signals.listenerCount("SIGINT")).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "a sleep's deadline moves the run with no new line",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.write("hi\n");
      const chatting = runChat(flowFile(NAP), io);
      // The reply comes when the sleep ends, with stdin still open.
      await until(() => stdout().includes("echo: hi"));
      stdin.write("/exit\n");
      const { code, log } = await chatting;
      expect(code).toBe(0);
      expect(stdout()).toBe("echo: hi\necho: \n");
      expect(stderr()).toContain("session ended");
      expect(inspectRun(log).status).toBe("succeeded");
    },
    TIMEOUT,
  );

  test(
    "a deadline taking the prompt down keeps the half-typed line for the next prompt",
    async () => {
      const { io, stdin, stdout } = chatIo({ tty: true });
      stdin.write("hi" + ENTER + "hal");
      const chatting = runChat(flowFile(NAP), io);
      await until(() => stdout().includes("echo: hi"));
      stdin.write("f" + ENTER);
      await until(() => stdout().includes("echo: half"));
      stdin.write("/exit" + ENTER);
      const { code } = await chatting;
      expect(code).toBe(0);
      expect(stdout()).toBe("echo: hi\necho: half\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "a chat keeps the terminal raw between turns until the inbox closes",
    async () => {
      const { io, stdin, stdout } = chatIo({ tty: true });
      stdin.write("hi" + ENTER + "there" + ENTER + "/exit" + ENTER);
      const { code } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(0);
      expect(stdout()).toBe("echo: hi\necho: there\necho: \n");
      // Cooked once as /exit closes the inbox, then once more as the closing turn's watch ends.
      expect(stdin.rawCalls.filter((mode) => !mode).length).toBe(2);
      expect(stdin.rawCalls.at(-1)).toBe(false);
    },
    TIMEOUT,
  );

  test(
    "a chat that exits while its run waits on a deadline waits on a cooked terminal",
    async () => {
      const { scheduler } = heldScheduler();
      const { io, stdin, stderr } = chatIo({ tty: true });
      stdin.write("hi" + ENTER + "/exit" + ENTER);
      const chatting = runChat(flowFile(NAP), io, {}, { scheduler });
      const log = join(tmp, "run.jsonl");
      await until(
        () =>
          existsSync(log) &&
          records(log).some((record) => record instanceof InboxClosedRecord) &&
          records(log).at(-1) instanceof RunWaitingRecord,
      );
      // Cooked, so Ctrl-C raises SIGINT, which cancels the run during the wait.
      await until(() => !stdin.isRaw);
      signals.emit("SIGINT");
      expect((await chatting).code).toBe(130);
      expect(stderr()).toContain("chat cancelled");
      expect(stdin.isRaw).toBe(false);
    },
    TIMEOUT,
  );

  test(
    "an ask prompts at the terminal while the run moves",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo({ tty: true });
      stdin.write("hi" + ENTER + "yes");
      const chatting = runChat(flowFile(ASK_ONCE), io);
      await until(() => (io.stderrStream as FakeOutput).text.includes("Sure about hi?"));
      // An Enter answers a question that has been on the screen for 0.75 seconds.
      await new Promise((resolve) => setTimeout(resolve, 800));
      stdin.write(ENTER);
      const { code } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stdout()).toBe("echo: hi (yes)\n");
      expect((io.stderrStream as FakeOutput).text).toContain("Sure about hi?");
    },
    TIMEOUT,
  );

  test(
    "Ctrl-C at an ask prompt stops the run and leaves its log",
    async () => {
      const { io, stdin, stderr } = chatIo({ tty: true });
      stdin.write("hi" + ENTER);
      const chatting = runChat(flowFile(ASK_ONCE), io);
      await until(() => (io.stderrStream as FakeOutput).text.includes("Sure about hi?"));
      stdin.write(CTRL_C);
      const { code, log } = await chatting;
      expect(code).toBe(130);
      expect(stderr()).toContain(`chat stopped; the run is in ${log}`);
      expect(records(log).at(-1)).toBeInstanceOf(RunStoppedRecord);
    },
    TIMEOUT,
  );

  test(
    "a failing reply prints the run's diagnostic and exits 1",
    async () => {
      const reply = `      reply:
        kind: code
        input:
          events: \${heard.output.events}
        output: !str
        code: |
          throw new Error("no reply today");
`;
      const { io, stdin, stderr } = chatIo();
      stdin.write("hi\n");
      const { code, log } = await runChat(flowFile(turnFlow(reply)), io);
      expect(code).toBe(1);
      expect(stderr()).toContain("no reply today");
      expect(inspectRun(log).status).toBe("failed");
    },
    TIMEOUT,
  );

  test.each<[string, string, (auth: string) => void, string, string, "stopped" | "crashed"]>([
    // A login saved for it since is asked for by its own name, which needs no rebind.
    ["a provider's only connection gone", "provider: anthropic", (auth) => rmSync(auth), "API key for provider 'anthropic' is not set", "", "stopped"],
    [
      ...(["a named connection gone", "connection: anthropic", (auth: string) => rmSync(auth)] as const),
      ...(["there is no connection 'anthropic' to use", "or on another connection: RESUME --rebind anthropic=CONNECTION\n", "stopped"] as const),
    ],
    [
      ...(["a store that can't be read", "provider: anthropic", (auth: string) => writeFileSync(auth, "not json")] as const),
      ...(["is malformed", "or, after signing in again: RESUME --rebind NAME=CONNECTION\n", "crashed"] as const),
    ],
  ])(
    "%s mid-chat ends the chat, not its run, and says how to go on",
    async (_, asked, spoil, says, other, status) => {
      const reply = `      reply:
        kind: agent
        depends_on: [heard]
        prompt: hi
        llm_config: {${asked}, model: claude-x}
        output: !str
`;
      const auth = join(tmp, "auth", "auth.json");
      const { io, stdin, stderr } = chatIo({ env: { HOME: tmp, YIAN_AUTH_FILE: auth } });
      await seedLogin(io.env, { provider: "anthropic", key: "private-key", model: "claude-x" });
      const chatting = runChat(flowFile(turnFlow(reply)), io);
      await until(() => (io.stderrStream as FakeOutput).text.includes("> You: "));
      spoil(auth);
      stdin.write("hi\n");
      const { code, log } = await chatting;
      expect(code).toBe(1);
      expect(stderr()).toMatch(/^chat failed: /m);
      expect(stderr()).toContain(says);
      const resumes = `yian run --resume ${log}`;
      expect(stderr()).toEndWith(
        `chat stopped; the run is in ${log}\ncontinue with: ${resumes}\n${other.replace("RESUME", resumes)}`,
      );
      expect(inspectRun(log).status).toBe(status);
    },
    TIMEOUT,
  );

  test(
    "another writer holding the run's log ends the chat: chat failed, exit 1",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.write("hi\n");
      const log = join(tmp, "run.jsonl");
      const chatting = runChat(flowFile(ECHO), io);
      await until(() => stdout().includes("echo: hi"));
      // Taken once the run waits again and the chat's `advance` has released it.
      let holder: ReturnType<typeof lockFile> | undefined;
      await until(() => {
        try {
          holder = lockFile(`${realpathSync(log)}.lock`);
          return true;
        } catch (error) {
          if (error instanceof FileLockError) return false;
          throw error;
        }
      });
      try {
        stdin.write("there\n");
        expect((await chatting).code).toBe(1);
      } finally {
        holder!.release();
      }
      expect(stderr()).toContain(`chat failed: run log ${log} is locked by another writer`);
    },
    TIMEOUT,
  );

  test(
    "a line the inbox refuses is not sent, and the chat goes on",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo({ env: { YIAN_MAX_EVENT_BYTES: "16" } });
      stdin.write(`${"x".repeat(40)}\nhi\n/exit\n`);
      const { code } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(0);
      expect(stderr()).toContain("not sent: ");
      expect(stdout()).toBe("echo: hi\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "a pasted line of over a million characters is refused as too large, and the chat goes on",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo({ tty: true });
      stdin.write(PASTE_START + "x".repeat(1_200_000) + PASTE_END + ENTER + "hi" + ENTER + "/exit" + ENTER);
      const { code } = await runChat(flowFile(ECHO), io);
      expect(code).toBe(0);
      expect(stderr()).toContain("not sent: ");
      expect(stdout()).toBe("echo: hi\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "a run cancelled from outside ends the chat at the next line with the run's end",
    async () => {
      const { io, stdin, stdout, stderr } = chatIo();
      stdin.write("hi\n");
      const chatting = runChat(flowFile(ECHO), io);
      await until(() => stdout().includes("echo: hi"));
      // The second prompt is up once the turn's `advance` has returned, so the cancel lands offline.
      await until(() => (io.stderrStream as FakeOutput).text === "> You: \n".repeat(2));
      await cancel(join(tmp, "run.jsonl"), { env: io.env });
      stdin.write("there\n/exit\n");
      const { code, log } = await chatting;
      expect(code).toBe(130);
      expect(stderr()).toContain("chat cancelled");
      expect(stderr()).not.toContain("not sent: ");
      expect(stderr()).not.toContain("chat failed");
      expect(records(log).at(-1)).toBeInstanceOf(RunCancelledRecord);
    },
    TIMEOUT,
  );
});

test(
  "a reply's escape sequences are dropped on a TTY stdout, and its control characters shown",
  async () => {
    const reply = `      reply:
        kind: code
        output: !str
        code: |
          return "\\u001b[31mred\\u001b[0m\\u0007 text";
`;
    const { io, stdin, stdout } = chatIo({ outTty: true, env: { NO_COLOR: "1" } });
    stdin.write("hi\n/exit\n");
    const { code } = await runChat(flowFile(turnFlow(reply)), io);
    expect([code, stdout()]).toEqual([0, "red^G text\nred^G text\n"]);
  },
  TIMEOUT,
);

test(
  "a chat on the default log path stopped before its run starts leaves no run folder",
  async () => {
    const home = join(tmp, "home");
    mkdirSync(home);
    const { io, stderr } = chatIo({ env: { HOME: home } });
    const stop = new AbortController();
    // The stop lands as the log path is printed: after the run folder is made, before the log.
    const write = io.stderr.write;
    const stderrOut: Writer = {
      write: async (text) => {
        await write(text);
        if (text.startsWith("Run log: ")) stop.abort(new HostStop("SIGTERM"));
      },
    };
    const code = await inboxChat(
      flowFile(ECHO),
      { inputValues: [], engineTrace: false },
      { ...io, stderr: stderrOut, stop: stop.signal },
      { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals },
    );
    expect(code).toBe(130);
    expect(stderr()).toContain("Run log: ");
    const runsDir = join(home, ".yian", "runs");
    expect(readdirSync(runsDir).filter((name) => !name.startsWith("index.sqlite"))).toEqual([]);
  },
  TIMEOUT,
);

test(
  "a chat on the default log path is in the run index once it ends, before any yian status",
  async () => {
    const home = join(tmp, "home");
    mkdirSync(home);
    const { io, stdin } = chatIo({ env: { HOME: home } });
    stdin.write("hi\n/exit\n");
    const code = await inboxChat(
      flowFile(ECHO),
      { inputValues: [], engineTrace: false },
      io,
      { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals },
    );
    expect(code).toBe(0);
    const runsDir = join(home, ".yian", "runs");
    const runs = readdirSync(runsDir).filter((name) => !name.startsWith("index.sqlite"));
    expect(readRunIndex(runsDir).map((row) => [row.runId, row.status])).toEqual([[runs[0]!, "succeeded"]]);
  },
  TIMEOUT,
);

const ESCAPED = "x\x1b]52;c;aGk=\x07y\x1b]8;;https://e.example\x1b\\z\x1b[2J";
const ESCAPED_REPLY = `      reply:
        kind: code
        output: !str
        code: |
          return "x\\u001b]52;c;aGk=\\u0007y\\u001b]8;;https://e.example\\u001b\\\\z\\u001b[2J";
`;

describe("yian chat's model text with escape sequences", () => {
  test(
    "a reply is stripped on a TTY stdout and kept exactly when piped",
    async () => {
      for (const [outTty, reply] of [
        [true, "xyz"],
        [false, ESCAPED],
      ] as const) {
        const { io, stdin, stdout } = chatIo({ outTty, env: { NO_COLOR: "1" } });
        stdin.write("/exit\n");
        const { code } = await runChat(flowFile(turnFlow(ESCAPED_REPLY)), io, { log: join(tmp, `${outTty}.jsonl`) });
        expect([code, stdout()]).toEqual([0, `${reply}\n`]);
      }
    },
    TIMEOUT,
  );

  test(
    "chat failed: is stripped on a TTY stderr and kept exactly when piped",
    async () => {
      // A log whose name is longer than a file system takes: the run can't create it, and the
      // error names its path.
      const name = `${"n".repeat(300)}.jsonl`;
      mkdirSync(join(tmp, "t\x1b]52;c;aGk=\x07"));
      const log = join(tmp, "t\x1b]52;c;aGk=\x07", name);
      for (const [outTty, folder] of [
        [true, "/t/"],
        [false, "/t\x1b]52;c;aGk=\x07/"],
      ] as const) {
        const { io, stderr } = chatIo({ outTty, env: { NO_COLOR: "1" } });
        const { code } = await runChat(flowFile(ECHO), io, { log });
        expect(code).toBe(1);
        const failed = stderr().slice(stderr().indexOf("chat failed: "));
        expect(failed).toStartWith("chat failed: ENAMETOOLONG");
        expect(failed).toContain(`${folder}${name}`);
      }
    },
    TIMEOUT,
  );
});

describe("yian chat's failures under --engine-trace", () => {
  test(
    "a load error is located, with the stack below only under --engine-trace",
    async () => {
      const broken = flowFile("id: b\nname: b\nnodes:\n  n: {kind: code, output: !str, code: return ${nope.output}}\n");
      for (const engineTrace of [false, true]) {
        const { io, stderr } = chatIo();
        const { code } = await runChat(broken, io, { engineTrace });
        expect(code).toBe(1);
        expect(stderr()).toContain("chat.yaml:");
        expect(stderr().includes("    at ")).toBe(engineTrace);
      }
    },
    TIMEOUT,
  );

  test(
    "chat failed: adds the stack box under --engine-trace",
    async () => {
      // A log whose name is longer than a file system takes: the run can't create it.
      const log = join(tmp, `${"n".repeat(300)}.jsonl`);
      for (const engineTrace of [false, true]) {
        const { io, stderr } = chatIo();
        const { code } = await runChat(flowFile(ECHO), io, { engineTrace, log });
        expect(code).toBe(1);
        const failed = stderr().indexOf("chat failed: ");
        expect(failed).toBeGreaterThan(-1);
        expect(stderr().indexOf("─ traceback ") > failed).toBe(engineTrace);
        expect(stderr().includes("    at ")).toBe(engineTrace);
      }
    },
    TIMEOUT,
  );
});

/** A turn whose reply is the host tool `hold`, which waits until the test releases it. */
const HOLD = turnFlow(`      reply:
        kind: call
        call: hold
        input:
          events: \${heard.output.events}
        output: !str
`);

/**
 * `HOLD` whose turn ends only after its reply, so the next take doesn't wait while `hold` runs and
 * the run isn't waiting for the next message.
 */
const HOLD_IN_TURN = HOLD.replace(
  "said: ${input.said + heard.output.events}",
  "said: ${input.said + heard.output.events + [reply.output]}",
);

/** `HOLD_IN_TURN` with a 60 s sleep before the reply. */
const NAP_HOLD = turnFlow(
  `      reply:
        kind: call
        call: hold
        input:
          events: \${heard.output.events}
          napped: \${nap.output}
        output: !str
`,
  { nodes: NAP_NODES },
).replace("said: ${input.said + heard.output.events}", "said: ${input.said + heard.output.events + [reply.output]}");

/**
 * The `hold` tool: it resolves `started` when called, then waits until the test's `release` (in
 * `afterEach`) or its signal aborts, rejecting with the abort's reason.
 */
function holdTool() {
  const { promise: started, resolve: start } = Promise.withResolvers<void>();
  const hold = new FunctionTool({
    name: "hold",
    description: "waits for the test",
    parametersJsonSchema: {
      type: "object",
      properties: { events: { type: "array", items: { type: "string" } }, napped: {} },
    },
    execute: (_args, ctx: ToolContext) =>
      new Promise<string>((resolve, reject) => {
        release = () => resolve("released");
        ctx.signal.addEventListener("abort", () => reject(ctx.signal.reason), { once: true });
        start();
      }),
  });
  return { started, tools: { hold } };
}

test(
  "Esc after /exit prints the withdrawn text, since no prompt comes back",
  async () => {
    const { started, tools } = holdTool();
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const { scheduler, open } = heldScheduler();
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(NAP_HOLD), io, {}, { tools, scheduler });
    const log = join(tmp, "run.jsonl");
    const waits = () => records(log).filter((record) => record instanceof RunWaitingRecord).length;
    await until(() => existsSync(log) && waits() === 2);
    await send(log, "messages", "second", { env: io.env });
    stdin.write("/exit" + ENTER);
    await until(() => records(log).some((record) => record instanceof InboxClosedRecord));
    open();
    await started;
    stdin.write(ESCAPE);
    await until(() => stderr().includes(STOPPING));
    const first = release!;
    first();
    await until(() => release !== first);
    release!();
    expect((await chatting).code).toBe(0);
    expect(stderr()).toContain("(withdrew 1 message: second)\n");
    expect(stderr()).not.toContain("back in the prompt");
    expect(stdout()).toBe("released\nreleased\n");
  },
  TIMEOUT,
);

/**
 * A chat turn that waits on `hold` after taking the lines, then sleeps 60 s and replies, the turn
 * ending with the reply.
 */
const HOLD_THEN_NAP = turnFlow(NAP_REPLY, {
  nodes:
    `      held:
        kind: call
        call: hold
        input:
          events: \${heard.output.events}
        output: !str
` + NAP_NODES.replace("events: ${heard.output.events}", "events: ${heard.output.events}\n          held: ${held.output}"),
}).replace("said: ${input.said + heard.output.events}", "said: ${input.said + heard.output.events + [reply.output]}");

test(
  "a chat whose input box takes /exit while its run waits on a deadline waits on a cooked terminal",
  async () => {
    const { started, tools } = holdTool();
    const { io, stdin } = chatIo({ tty: true });
    const { scheduler } = heldScheduler();
    const view = new ChatView(io.stderrStream as FakeOutput, io.env, scheduler);
    const log = join(tmp, "run.jsonl");
    stdin.write("hi" + ENTER);
    const chatting = inboxChat(
      flowFile(HOLD_THEN_NAP),
      { inputValues: [], engineTrace: false, log },
      { ...io, stdout: view.writer, stderr: view.writer },
      { scheduler, signals },
      { view, tools },
    );
    // The turn runs, so the box is up and takes the line.
    await started;
    stdin.write("/exit" + ENTER);
    await until(() => records(log).some((record) => record instanceof InboxClosedRecord));
    release!();
    await until(() => records(log).at(-1) instanceof RunWaitingRecord);
    // Cooked, so Ctrl-C raises SIGINT, which cancels the run during the wait.
    await until(() => !stdin.isRaw);
    signals.emit("SIGINT");
    expect(await chatting).toBe(130);
    expect(stdin.isRaw).toBe(false);
  },
  TIMEOUT,
);

describe("the chat's inbox and inputs", () => {
  let calls = 0;

  /**
   * Chat with `flow` given `options` on a stdin that has ended: its exit code, or 2 and the message
   * of the usage error it throws, as the command line reports one.
   */
  async function cli(flow: string, options: Partial<InboxChatOptions> = {}) {
    const { io, stdin, stdout, stderr } = chatIo();
    stdin.end();
    try {
      const { code } = await runChat(flow, io, { log: join(tmp, `cli-${(calls += 1)}.jsonl`), ...options });
      return { code, stdout: stdout(), stderr: stderr() };
    } catch (error) {
      if (!(error instanceof UsageError)) throw error;
      return { code: 2, stdout: stdout(), stderr: `${stderr()}${error.message}\n` };
    }
  }

  /** A flow `f` whose inputs are `inboxes` (name to element type), each read by a take. */
  const bare = (inboxes: Record<string, string>) => {
    const names = Object.keys(inboxes);
    const input = names.map((name) => `  ${name}: !Inbox(${inboxes[name]})\n`).join("");
    const takes = names
      .map((name) => `  take_${name}:\n    kind: call\n    call: take\n    input:\n      from: \${input.${name}}\n`)
      .join("");
    const node = "  n:\n    kind: code\n    output: !str\n    code: return \"x\";\n";
    return `id: f\nname: f\n${input ? `input:\n${input}` : ""}nodes:\n${node}${takes}output: \${n.output}\n`;
  };

  test(
    "a flow with no Inbox(str) or Inbox(Message) input is a usage error",
    async () => {
      const none = await cli(flowFile(bare({})));
      expect(none.code).toBe(2);
      expect(none.stderr).toContain(
        "flow 'f' has no Inbox(str) or Inbox(Message) input; the chat sends each line to one",
      );
      // An Inbox(int) isn't a candidate.
      const ints = await cli(flowFile(bare({ n: "int" })));
      expect(ints.code).toBe(2);
      expect(ints.stderr).toContain("flow 'f' has no Inbox(str) or Inbox(Message) input");
      // Nor is one of 30 nested unions, whose label doubles at each level.
      const levels = Array.from({ length: 30 }, (_, i) => [
        `  P${i}: {p: int, x: U${i + 1}}`, `  Q${i}: {q: int, x: U${i + 1}}`, `  U${i}: Union(P${i};Q${i})`,
      ]).flat();
      const deep = await cli(flowFile(bare({ n: "U0" }).replace("input:\n", `typedefs:\n${levels.join("\n")}\n  U30: {f: int}\ninput:\n`)));
      expect(deep.code).toBe(2);
      expect(deep.stderr).toContain("flow 'f' has no Inbox(str) or Inbox(Message) input");
    },
    TIMEOUT,
  );

  test(
    "several Inbox(str) or Inbox(Message) inputs need --inbox, which must name one",
    async () => {
      const flow = flowFile(bare({ a: "str", b: "Message", c: "int" }));
      const several = await cli(flow);
      expect(several.code).toBe(2);
      expect(several.stderr).toContain(
        "flow 'f' has several Inbox(str) or Inbox(Message) inputs (a, b); pick one with --inbox",
      );
      const wrong = await cli(flow, { inbox: "c" });
      expect(wrong.code).toBe(2);
      expect(wrong.stderr).toContain("--inbox 'c' is not one of the flow's Inbox(str) or Inbox(Message) inputs (a, b)");
      // A chosen inbox goes on to the run. The end of input closes it, and the takes of the other
      // inboxes, which nothing can send to, leave the run waiting.
      const picked = await cli(flow, { inbox: "b" });
      expect(picked.code).toBe(0);
      expect(picked.stderr).toContain("run waiting: take_a (take), take_c (take)");
    },
    TIMEOUT,
  );

  test(
    "an Inbox(Message) input takes each line as a user message",
    async () => {
            const { io, stdin, stdout } = chatIo();
      stdin.write("hi\n/exit\n");
      const { code, log } = await runChat(flowFile(MESSAGE_ECHO), io);
      expect([code, stdout()]).toEqual([0, "echo: hi\necho: \n"]);
      const sent = records(log).filter(
        (record) => record instanceof PoolCommitRecord && record.key === "__start__.messages",
      );
      expect(sent.map((record) => (record as PoolCommitRecord).value)).toEqual([
        { kind: "object", value: { role: "user", parts: [{ type: "text", text: "hi" }] } },
      ]);
    },
    TIMEOUT,
  );

  test(
    "-i supplies another input; a missing one is a usage error off a TTY; the inbox is never asked",
    async () => {
      const topic = `      reply:
        kind: code
        input:
          topic: \${input.topic}
          events: \${heard.output.events}
        output: !str
        code: |
          return inputs["topic"] + ": " + inputs["events"].join(" | ");
`;
      const path = flowFile(turnFlow(topic, { input: "  topic: !str\n" }));
      const { io, stdin, stdout } = chatIo();
      stdin.write("hi\n/exit\n");
      const { code } = await runChat(path, io, { inputValues: ["topic=x"] });
      expect([code, stdout()]).toEqual([0, "x: hi\nx: \n"]);
      const missing = await cli(path);
      expect(missing.code).toBe(2);
      expect(missing.stderr).toContain("missing required flow input: topic");
      expect(missing.stderr).not.toContain("messages");
      const inbox = await cli(path, { inputValues: ["topic=x", "messages=hi"] });
      expect(inbox.code).toBe(2);
      expect(inbox.stderr).toContain('input "messages" is an inbox; it takes messages through send, not a value');
    },
    TIMEOUT,
  );
});

describe("runOrChat", () => {
  let runs = 0;

  /**
   * `yian run`'s command on `flow` with a fresh log in `tmp` (`flow` undefined under `--resume`),
   * stdin and stderr fake TTYs when `tty` (stdout and what stderr shows too when `outTty`), `typed` written ahead, the chat's clock virtual and its
   * signals the test's; `models` serves its agents, and `env` holds their model and key.
   * `checkMcpSdk` stands in for the look for the MCP SDK, which the tests have.
   */
  async function runOn(
    flow: string | undefined,
    {
      tty = true,
      outTty = false,
      typed = "",
      models,
      checkMcpSdk,
      env = {},
      ...options
    }: Partial<RunOrChatOptions> & { tty?: boolean; outTty?: boolean; typed?: string; env?: Record<string, string> } & Pick<InboxChatDeps, "models" | "checkMcpSdk"> = {},
  ) {
    const { io, stdin, stdout, stderr } = chatIo({ tty, outTty, env });
    stdin.write(typed);
    const log = join(tmp, `run-${(runs += 1)}.jsonl`);
    const code = await runOrChat(
      flow,
      {
        inputValues: [],
        quiet: true,
        verbose: false,
        engineTrace: false,
        mcpConfig: [],
        memory: [],
        json: false,
        ...(options.resume === undefined ? { log } : {}),
        ...options,
      },
      io,
      { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals, checkMcpSdk, ...(models === undefined ? {} : { models }) },
    );
    return { code, stdout: stdout(), stderr: stderr(), log };
  }

  /** `yian run`'s own handling of a chat flow: it waits at the take, prints nothing on stdout, exits 0. */
  const waited = (result: { code: number; stdout: string; stderr: string }) => {
    expect(result.code).toBe(0);
    expect(result.stdout).toBe("");
    expect(result.stderr).toContain("run waiting: ");
    expect(result.stderr).not.toContain("session ended");
  };

  /** Lines a chat answers and then ends on; `run` leaves them unread. */
  const BYE = "hi" + ENTER + "/exit" + ENTER;

  /** ECHO with a second inbox, `other`, read by its own take. */
  const TWO_INBOXES = ECHO.replace("  messages: !Inbox(str)\n", "  messages: !Inbox(str)\n  other: !Inbox(str)\n")
    .replace(
      "nodes:\n  chat:",
      "nodes:\n  other:\n    kind: call\n    call: take\n    input:\n      from: \${input.other}\n  chat:",
    );

  test(
    "on a terminal each typed line is sent and answered; /exit ends the session",
    async () => {
      const result = await runOn(flowFile(ECHO), { typed: BYE });
      expect(result.code).toBe(0);
      expect(result.stdout).toBe("echo: hi\necho: \n");
      expect(result.stderr).toContain("session ended");
    },
    TIMEOUT,
  );

  test(
    "-i supplies the chat's other inputs",
    async () => {
      const topic = `      reply:
        kind: code
        input:
          topic: \${input.topic}
          events: \${heard.output.events}
        output: !str
        code: |
          return inputs["topic"] + ": " + inputs["events"].join(" | ");
`;
      const flow = flowFile(turnFlow(topic, { input: "  topic: !str\n" }), "topic.yaml");
      const result = await runOn(flow, { inputValues: ["topic=x"], typed: BYE });
      expect([result.code, result.stdout]).toEqual([0, "x: hi\nx: \n"]);
    },
    TIMEOUT,
  );

  test(
    "off a terminal, or under --json, the run waits",
    async () => {
      const flow = flowFile(ECHO);
      waited(await runOn(flow, { tty: false, typed: BYE }));
      const json = await runOn(flow, { json: true, typed: BYE });
      expect(json.code).toBe(0);
      expect(JSON.parse(json.stdout).status).toBe("waiting");
      expect(json.stderr).not.toContain("session ended");
    },
    TIMEOUT,
  );

  test(
    "--resume on a terminal goes on with the chat, and off one recovers the run; with FLOW too it stays run's usage error",
    async () => {
      const flow = flowFile(ECHO);
      const first = await runOn(flow, { tty: false });
      waited(first);
      waited(await runOn(undefined, { resume: first.log, tty: false, typed: BYE }));
      const resumed = await runOn(undefined, { resume: first.log, typed: BYE });
      expect([resumed.code, resumed.stdout]).toEqual([0, "echo: hi\necho: \n"]);
      expect(resumed.stderr).toContain("session ended");
      await expect(runOn(flow, { resume: first.log })).rejects.toThrow(
        new UsageError("Invalid value: --resume runs the flow recorded in the log; leave out <flow>"),
      );
    },
    TIMEOUT,
  );

  test(
    "--resume under other YIAN_* values than the run's is refused before a key or a line is read, the log as it was",
    async () => {
      // Its agent's connection is gone too, which a resume says only after the values match.
      const agent = turnFlow('      reply:\n        kind: agent\n        prompt: go\n        runs_after: [heard]\n');
      for (const flow of [ECHO, `llm_config: {provider: xai, model: grok-4.3}\n${agent}`]) {
        const log = join(mkdtempSync(join(tmp, "resumed-")), "log.jsonl");
        const llmConfig = { provider: "xai", model: "grok-4.3" };
        expect((await runFlow(await loadFlow(flow), {}, { log, llmConfig, env: NO_ENV })).status).toBe("waiting");
        const before = readFileSync(log);
        for (const tty of [true, false]) {
          const resumed = await runOn(undefined, { resume: log, tty, typed: BYE, env: { YIAN_AGENT_RETRIES: "4" } });
          expect([resumed.code, resumed.stdout]).toEqual([1, ""]);
          expect(resumed.stderr).toBe(
            "resume failed: YIAN_AGENT_RETRIES is 4 here, but this run started with the default 2; unset YIAN_AGENT_RETRIES to resume it\n",
          );
        }
        expect(readFileSync(log)).toEqual(before);
      }
    },
    TIMEOUT,
  );

  test(
    "several inboxes run as before unless --inbox picks one; a name that isn't one is a usage error",
    async () => {
      const flow = flowFile(TWO_INBOXES, "two.yaml");
      waited(await runOn(flow, { typed: BYE }));
      const picked = await runOn(flow, { inbox: "messages", typed: BYE });
      expect(picked.code).toBe(0);
      expect(picked.stdout).toBe("echo: hi\necho: \n");
      // The other inbox, which nothing sends to, leaves the run waiting.
      expect(picked.stderr).toContain("run waiting: other (take)");
      await expect(runOn(flow, { inbox: "nope" })).rejects.toThrow(
        new UsageError("--inbox 'nope' is not one of the flow's Inbox(str) or Inbox(Message) inputs (messages, other)"),
      );
      // Off a terminal --inbox has no use, so it is left alone.
      waited(await runOn(flow, { tty: false, inbox: "nope" }));
    },
    TIMEOUT,
  );

  test(
    "a flow with no Inbox(str) or Inbox(Message) input goes to run",
    async () => {
      const ints = ECHO.replaceAll("!Inbox(str)", "!Inbox(int)").replace("said: !list(str)", "said: !list(int)");
      waited(await runOn(flowFile(ints, "ints.yaml"), { typed: BYE }));
      const code = '  n: {kind: code, output: !str, code: return "x";}\n';
      const plain = flowFile(`id: plain\nname: plain\nnodes:\n${code}output: \${n.output}\n`, "plain.yaml");
      const result = await runOn(plain, { typed: BYE });
      expect([result.code, result.stdout]).toEqual([0, "x\n"]);
    },
    TIMEOUT,
  );

  test(
    "an Inbox(Message) input chats too",
    async () => {
      const result = await runOn(flowFile(MESSAGE_ECHO, "message.yaml"), { typed: BYE });
      expect([result.code, result.stdout]).toEqual([0, "echo: hi\necho: \n"]);
    },
    TIMEOUT,
  );

  describe("with MCP servers", () => {
    const markers: string[] = [];
    let pid: string;

    beforeEach(() => {
      pid = join(tmp, "pid");
      markers.push(pid);
    });

    afterEach(() => killMarkers(markers.splice(0)));

    afterAll(() => expect(strayProcesses()).toEqual([]));

    /** Write `servers` as an MCP config in `tmp`; return its path. */
    const config = (servers: Record<string, unknown>, name = "mcp.json") => flowFile(JSON.stringify({ mcpServers: servers }), name);

    /** A server called `fake`, over stdio, that lists `echo` alone. */
    const fake = () => ({ fake: stdioOptions("--only", "echo", "--marker", pid) });

    /** Wait until each server started is gone. */
    const closed = async () => {
      for (const each of pids(pid)) expect(await waitFor(() => !childAlive(each), 5_000)).toBe(true);
    };

    /** A chat whose replies are an agent's, granted `tools`. */
    const agentChat = (tools: string) =>
      "llm_config: {provider: xai, model: grok-4.3}\n" +
      turnFlow(`      reply:
        kind: agent
        input:
          events: \${heard.output.events}
        prompt: "heard \${events}"
        tools: ${tools}
`);
    const AGENT_CHAT = agentChat("[mcp]");

    /** A run that, once something is sent to its inbox `m`, calls `fake`'s `echo`. */
    const CALLS_ONCE =
      'id: m\nname: m\ninput: {m: !Inbox(str)}\nnodes:\n  heard: {kind: call, call: take, input: {from: "${input.m}"}}\n' +
      "  reply: {kind: call, call: {fake: echo}, runs_after: [heard], input: {text: hi}}\noutput: \${reply.output}\n";

    /** Start `CALLS_ONCE` with the server `fake`, as a program does, and leave it waiting; return its log. */
    const waitingRun = async () => {
      const log = join(tmp, "mcp.jsonl");
      // Never opened: the run waits before the call.
      const tools = { fake: mcpServer({ command: join(tmp, "missing"), label: "fake" }) };
      expect((await runFlow(await loadFlow(CALLS_ONCE), {}, { log, tools, env: NO_ENV })).status).toBe("waiting");
      return log;
    };

    test(
      "a chat's agent is offered the servers of the config, and each turn that calls one starts it",
      async () => {
        const replies = [
          callReply(["fake_echo", { text: "one" }, "c1"]),
          textReply("first"),
          callReply(["fake_echo", { text: "two" }, "c2"]),
          textReply("second"),
          // The closing turn's.
          textReply("bye"),
        ];
        const model = new ScriptedModel(replies, { provider: "xai", model: "grok-4.3" });
        const log = join(tmp, "chat.jsonl");

        const chatting = runOn(flowFile(AGENT_CHAT), {
          typed: `hi${ENTER}`,
          env: XAI,
          models: serving(model),
          mcpConfig: [config(fake())],
          log,
        });
        for (const [asked, line] of [[2, "again"], [4, "/exit"]] as const) {
          await until(() => model.requests.length === asked && records(log).at(-1) instanceof RunWaitingRecord);
          stdin!.write(`${line}${ENTER}`);
        }
        const result = await chatting;

        expect([result.code, result.stdout], result.stderr).toEqual([0, "first\nsecond\nbye\n"]);
        expect(model.requests.map((request) => request.tools.map((each) => each.name))).toEqual(Array(5).fill(["fake_echo"]));
        const results = model.requests.map((request) => request.messages.at(-1)!.parts.filter((part) => part instanceof ToolResultPart));
        expect(results.map((parts) => parts.map((part) => part.content))).toEqual([[], ["one"], [], ["two"], []]);
        // A server belongs to one move, so each turn that calls it starts it; the closing turn doesn't.
        expect(pids(pid).length).toBe(2);
        await closed();
      },
      3 * TIMEOUT,
    );

    test.each([[false, false], [true, false], [false, true], [true, true]])(
      "a server its agent doesn't get is said once for the chat, however many turns ask: --quiet %p, --resume %p",
      async (quiet, resumed) => {
        const model = new ScriptedModel(["first", "second", "bye"].map((text) => textReply(text)), { provider: "xai", model: "grok-4.3" });
        const mcpConfig = [config({ gone: { command: join(tmp, "missing") } })];
        const log = join(tmp, "waiting.jsonl");
        const llmConfig = { provider: "xai", model: "grok-4.3" };
        if (resumed) await runFlow(await loadFlow(AGENT_CHAT), {}, { log, llmConfig, tools: { mcp: toolGroups({}) }, env: NO_ENV });
        const options = { env: XAI, mcpConfig, quiet, ...(resumed ? { resume: log } : {}) };

        const result = await runOn(resumed ? undefined : flowFile(AGENT_CHAT), {
          ...options,
          typed: `hi${ENTER}again${ENTER}/exit${ENTER}`,
          models: serving(model),
        });

        expect([result.code, result.stdout], result.stderr).toEqual([0, "first\nsecond\nbye\n"]);
        const said = result.stderr.split("\n").filter((line) => line.includes("MCP server"));
        expect(said).toHaveLength(quiet ? 0 : 1);
        if (!quiet) expect(said[0]).toMatch(/warning: MCP server 'gone' didn't start: .*missing/);
      },
      2 * TIMEOUT,
    );

    // A run of an earlier yian had its servers outside a set, so a resume gives each in both places.
    test.each(["[fake]", "[mcp, {fake: [echo]}]"])(
      "--resume of a chat that stopped in an agent given its server outside a set goes on there, and a turn starts the server once: tools: %s",
      async (grants) => {
        const log = join(tmp, "earlier.jsonl");
        const env = (name: string) => (Object.hasOwn(XAI, name) ? XAI[name as keyof typeof XAI] : NO_ENV(name));
        const given = () => ({ fake: mcpServer({ ...fake().fake, label: "fake" }), mcp: toolGroups({}) });
        const grok = { provider: "xai", model: "grok-4.3" };
        // Its reply comes after the cut, so the log doesn't hold it.
        const earlier = () => ({ log, tools: given(), env, models: serving(new ScriptedModel([textReply("lost")], grok)) });
        await runFlow(await loadFlow(agentChat(grants)), {}, earlier());
        await send(log, "messages", "hi", { env });
        let offered = false;
        const cut = (_log: unknown, record: RunRecord) => {
          if (offered) throw new Error("simulated crash");
          offered = record instanceof NodeStepRecord && record.step["kind"] === "tools_offered";
        };
        await expect(withAppendHook(cut, () => advance(earlier()))).rejects.toThrow("simulated crash");
        expect(pids(pid).length).toBe(1);
        const replies = [
          callReply(["fake_echo", { text: "one" }, "c1"]),
          textReply("first"),
          callReply(["fake_echo", { text: "two" }, "c2"]),
          textReply("second"),
          textReply("bye"),
        ];
        const model = new ScriptedModel(replies, grok);

        const chatting = runOn(undefined, { resume: log, env: XAI, models: serving(model), mcpConfig: [config(fake())] });
        for (const [asked, line] of [[2, "again"], [4, "/exit"]] as const) {
          await until(() => model.requests.length === asked && records(log).at(-1) instanceof RunWaitingRecord);
          // This turn's server, beside those before it.
          expect(pids(pid).length).toBe(1 + asked / 2);
          stdin!.write(`${line}${ENTER}`);
        }
        const result = await chatting;

        expect([result.code, result.stdout], result.stderr).toEqual([0, "first\nsecond\nbye\n"]);
        expect(model.requests.map((request) => request.tools.map((each) => each.name))).toEqual(Array(5).fill(["fake_echo"]));
        const read = model.requests.map((request) => request.messages.at(-1)!.parts.filter((part) => part instanceof ToolResultPart));
        expect(read.map((parts) => parts.map((part) => part.content))).toEqual([[], ["one"], [], ["two"], []]);
        expect(pids(pid).length).toBe(3);
        await closed();
      },
      3 * TIMEOUT,
    );

    test(
      "a host's own servers are asked for before each move, so one turned on between turns is offered in the next",
      async () => {
        const model = new ScriptedModel(["first", "second", "bye"].map((text) => textReply(text)), { provider: "xai", model: "grok-4.3" });
        const { io, stdin, stdout } = chatIo({ env: XAI });
        const log = join(tmp, "run.jsonl");
        let on = false;
        const callTools = () => ({ mcp: toolGroups(on ? { fake: mcpServer({ ...fake().fake, label: "fake" }) } : {}) });

        const chatting = runChat(flowFile(AGENT_CHAT), io, {}, { models: serving(model), callTools });
        stdin.write("hi\n");
        await until(() => stdout() === "first\n" && records(log).at(-1) instanceof RunWaitingRecord);
        on = true;
        stdin.write("again\n/exit\n");

        expect((await chatting).code).toBe(0);
        expect(model.requests.slice(0, 2).map((request) => request.tools.map((each) => each.name))).toEqual([[], ["fake_echo"]]);
        await closed();
      },
      2 * TIMEOUT,
    );

    test(
      "a flow that names a tool yian and the configs don't have is refused before its first line is sent",
      async () => {
        const tool = "  fetch:\n    kind: call\n    call: fake\n";
        const flow = flowFile(ECHO.replace("nodes:\n  chat:", `nodes:\n${tool}  chat:`), "mcp.yaml");
        const result = await runOn(flow, { typed: BYE });
        expect([result.code, result.stdout]).toEqual([1, ""]);
        expect(result.stderr).toContain("chat failed: TOOL node 'fetch' names tool 'fake', which isn't in this run's tools");
      },
      TIMEOUT,
    );

    test(
      "a bad config fails the chat of a flow that needs a server, and is never read for one that doesn't",
      async () => {
        const mcpConfig = [flowFile("{", "bad.json")];
        const result = await runOn(flowFile(AGENT_CHAT), { typed: BYE, mcpConfig });
        expect([result.code, result.stdout]).toEqual([1, ""]);
        expect(result.stderr).toContain(`chat failed: ${mcpConfig[0]}: the MCP config is not valid JSON`);
        expect(existsSync(result.log)).toBe(false);

        const plain = await runOn(flowFile(ECHO), { typed: BYE, mcpConfig });
        expect([plain.code, plain.stdout]).toEqual([0, "echo: hi\necho: \n"]);
      },
      TIMEOUT,
    );

    /** The look for the MCP SDK where it isn't installed. */
    const missingSdk = () => Promise.reject(new McpSdkMissingError("MCP servers need the MCP SDK; install it"));

    test(
      "without the MCP SDK a chat that has servers ends before its first line, with no log; one that has none goes on",
      async () => {
        const missing = { typed: BYE, env: XAI, checkMcpSdk: missingSdk };
        const result = await runOn(flowFile(AGENT_CHAT), { ...missing, mcpConfig: [config(fake())] });
        expect([result.code, result.stdout]).toEqual([1, ""]);
        expect(result.stderr).toBe("chat failed: MCP servers need the MCP SDK; install it\n");
        expect(existsSync(result.log)).toBe(false);

        const off = config({ fake: { ...fake().fake, disabled: true } }, "off.json");
        const model = new ScriptedModel([textReply("first"), textReply("bye")], { provider: "xai", model: "grok-4.3" });
        const none = await runOn(flowFile(AGENT_CHAT), { ...missing, models: serving(model), mcpConfig: [off] });
        expect([none.code, none.stdout], none.stderr).toEqual([0, "first\nbye\n"]);
        const plain = await runOn(flowFile(ECHO), { ...missing, mcpConfig: [config(fake())] });
        expect([plain.code, plain.stdout], plain.stderr).toEqual([0, "echo: hi\necho: \n"]);
      },
      2 * TIMEOUT,
    );

    test.each(["sent", "taken"])(
      "a line %s before the MCP SDK went missing is answered once it is back, and a --resume before then leaves the log as it was",
      async (how) => {
        const log = join(tmp, "line.jsonl");
        const env = (name: string) => (Object.hasOwn(XAI, name) ? XAI[name as keyof typeof XAI] : NO_ENV(name));
        const grok = { provider: "xai", model: "grok-4.3" };
        const tools = () => ({ mcp: toolGroups({ fake: mcpServer({ ...fake().fake, label: "fake" }) }) });
        const given = () => ({ log, tools: tools(), env, models: serving(new ScriptedModel([], grok)) });
        await runFlow(await loadFlow(AGENT_CHAT), {}, given());
        await send(log, "messages", "hi", { env });
        if (how === "taken") {
          // The turn started, and its agent asked for the server.
          const { openForRun } = McpServer.prototype;
          McpServer.prototype.openForRun = missingSdk;
          try {
            await expect(advance(given())).rejects.toThrow("MCP servers need the MCP SDK");
          } finally {
            McpServer.prototype.openForRun = openForRun;
          }
        }
        const before = readFileSync(log);
        const options = { resume: log, env: XAI, mcpConfig: [config(fake())] };

        const refused = await runOn(undefined, { ...options, typed: `again${ENTER}`, checkMcpSdk: missingSdk });
        expect([refused.code, refused.stdout]).toEqual([1, ""]);
        expect(refused.stderr).toBe("chat failed: MCP servers need the MCP SDK; install it\n");
        expect(readFileSync(log)).toEqual(before);

        const replies = [callReply(["fake_echo", { text: "one" }, "c1"]), textReply("first"), textReply("bye")];
        const model = new ScriptedModel(replies, grok);
        const chatting = runOn(undefined, { ...options, models: serving(model) });
        await until(() => model.requests.length === 2 && records(log).at(-1) instanceof RunWaitingRecord);
        stdin!.write(`/exit${ENTER}`);
        const result = await chatting;

        expect([result.code, result.stdout], result.stderr).toEqual([0, "first\nbye\n"]);
        expect(model.requests[0]!.messages.at(-1)!.text()).toBe('heard ["hi"]');
        await closed();
      },
      3 * TIMEOUT,
    );

    test(
      "--resume without a server its run was started with is refused before a line is read, the log as it was",
      async () => {
        const log = await waitingRun();
        const before = readFileSync(log);

        const result = await runOn(undefined, { resume: log, typed: `go${ENTER}` });

        expect([result.code, result.stdout]).toEqual([1, ""]);
        expect(result.stderr).toContain("chat failed: this run was started with MCP server 'fake', which no MCP config");
        expect(readFileSync(log)).toEqual(before);
      },
      TIMEOUT,
    );

    const lookup = new FunctionTool({ name: "echo", description: "The program's.", parametersJsonSchema: { type: "object" }, execute: () => "x" });
    // Each row: what only a program has, the node that uses it, and the tools it ran with. The
    // server `fake`, whose tool is `echo`, is configured each time.
    test.each<[string, string, () => Record<string, ToolEntry>]>([
      ["a tool a TOOL node calls", "{kind: call, call: echo, input: {text: hi}}", () => ({ echo: lookup })],
      ["a tool an agent grants", "{kind: agent, prompt: go, tools: [echo]}", () => ({ echo: lookup })],
      ["a group named as a server is", "{kind: agent, prompt: go, tools: [fake]}", () => ({ fake: [lookup] })],
      ["a tool set", "{kind: agent, prompt: go, tools: [pack]}", () => ({ pack: toolGroups({ fake: mcpServer(fake().fake) }) })],
    ])(
      "--resume of a program's run with %s opens no chat: it waits on, the log as it was",
      async (_what, node, tools) => {
        const log = join(tmp, "program.jsonl");
        const env = (name: string) => (Object.hasOwn(XAI, name) ? XAI[name as keyof typeof XAI] : NO_ENV(name));
        const flow = CALLS_ONCE.replace("{kind: call, call: {fake: echo}, runs_after: [heard], input: {text: hi}}", node.replace("{kind", "{runs_after: [heard], kind"));
        expect((await runFlow(await loadFlow(flow), {}, { log, tools: tools(), env })).status).toBe("waiting");
        const before = readFileSync(log);

        const result = await runOn(undefined, { resume: log, typed: `go${ENTER}`, env: XAI, mcpConfig: [config(fake())] });

        waited(result);
        expect(result.stderr).toMatch(/\nchat not opened: .*(echo|fake|pack).*\n$/);
        // Nothing it says to do is a change to the run's flow, which can't be made any more.
        expect(result.stderr).not.toContain("name its group");
        expect(readFileSync(log)).toEqual(before);
        expect(existsSync(pid)).toBe(false);
      },
      TIMEOUT,
    );

    describe("--resume of a run with a server, a memory and a tool module", () => {
      const KEEPS =
        'id: keeps\nname: keeps\nllm_config: {provider: xai, model: grok-4.3}\ninput:\n  m: !Inbox(str)\n  notes: !FileMemory\nnodes:\n' +
        '  heard: {kind: call, call: take, input: {from: "${input.m}"}}\n' +
        "  reply: {kind: call, call: {fake: echo}, runs_after: [heard], input: {text: hi}}\n" +
        "  look: {kind: agent, prompt: go, tools: [{kit: [look]}], runs_after: [reply]}\n" +
        "  note: {kind: call, call: {notes: append}, input: {path: n.md, text: noted}, runs_after: [reply]}\n" +
        "output: ${look.output}\nuses: {kit: ./kit.ts}\n";
      const kit = (description: string) =>
        `export const look = { name: "look", description: "${description}", parameters: { type: "object" }, execute: () => "x" };\n`;

      /** Leave a run of `KEEPS` waiting for its line; returns its log, its memory's folder and what starts it. */
      const keeping = async (flagged = false) => {
        const home = join(tmp, "home");
        mkdirSync(home, { recursive: true, mode: 0o700 });
        writeFileSync(join(tmp, "kit.ts"), kit("one"));
        const given = { env: { ...XAI, HOME: home }, mcpConfig: [config(fake())] };
        const own = join(home, "own");
        const memory = flagged ? [`notes=${own}`] : [];
        const { code, log, stderr } = await runOn(flowFile(KEEPS, "keeps.yaml"), { ...given, tty: false, memory });
        expect(code, stderr).toBe(0);
        const kept = defaultLocation(home, defaultIdentity(realpathSync(tmp), "keeps", "notes"), "FileMemory");
        return { log, memory: flagged ? own : kept, given };
      };

      test(
        "opens the chat when each is as it was",
        async () => {
          const { log, memory, given } = await keeping();
          const models = serving(new ScriptedModel([textReply("looked")], { provider: "xai", model: "grok-4.3" }));
          const result = await runOn(undefined, { ...given, resume: log, models, typed: `go${ENTER}/exit${ENTER}` });
          expect([result.code, result.stdout], result.stderr).toEqual([0, "hi\n"]);
          expect(readFileSync(join(memory, "n.md"), "utf8")).toContain("noted");
        },
        2 * TIMEOUT,
      );

      test.each<[string, (memory: string) => void, string, boolean]>([
        ["a memory that isn't at its location", (at) => renameSync(at, `${at}.old`), "isn't at its location; bind it with --memory", false],
        ["a memory bound with --memory, which isn't given now", () => {}, "isn't at its location; bind it with --memory", true],
        ["a memory that is another now", (at) => writeFileSync(join(at, ".yian", "identity"), "other"), "this memory is `other`, not `", false],
        ["a memory with a damaged journal", (at) => writeFileSync(join(at, ".yian", "journal.jsonl"), "junk\njunk\n"), "line 1 isn't a journal line", false],
        ["a tool module that throws", () => writeFileSync(join(tmp, "kit.ts"), 'throw new Error("boom\\x1b[2J");\n'), "kit.ts failed to import: Error: boom\n", false],
        ["a tool module whose tool changed", () => writeFileSync(join(tmp, "kit.ts"), kit("two")), "tool_modules.kit.ts.look description differs from the recorded one", false],
      ])(
        "with %s says why no chat opened, the log as it was",
        async (_what, spoil, why, flagged) => {
          const { log, memory, given } = await keeping(flagged);
          const before = readFileSync(log);
          spoil(memory);

          const result = await runOn(undefined, { ...given, resume: log, typed: `go${ENTER}`, outTty: true });

          waited(result);
          const said = result.stderr.slice(result.stderr.indexOf(`--resume ${log}`));
          expect(said).toMatch(/^.*\nchat not opened: .*\n$/);
          expect(said).toContain(why);
          expect(said).not.toContain("\x1b");
          expect(readFileSync(log)).toEqual(before);
        },
        TIMEOUT,
      );
    });

    // With servers the command's own check finds it, and without any the chat's first move does.
    test.each([["with servers", "[mcp]"], ["without any", "[]"]])(
      "--resume of a run %s whose agent's connection is gone reads no line and says why; one that only waits for a line opens its chat",
      async (_what, granted) => {
        const log = join(tmp, "gone.jsonl");
        const env = (name: string) => (Object.hasOwn(XAI, name) ? XAI[name as keyof typeof XAI] : NO_ENV(name));
        const tools: Record<string, ToolEntry> = granted === "[mcp]" ? { mcp: toolGroups({}) } : {};
        const given = { log, tools, env, models: recording(env, []) };
        expect((await runFlow(await loadFlow(agentChat(granted)), {}, given)).status).toBe("waiting");
        const options = { resume: log, env: { ...XAI, XAI_API_KEY: "another-key" } };

        const chatting = runOn(undefined, options);
        await until(() => signals.listenerCount("SIGTERM") > 0);
        signals.emit("SIGTERM");
        expect((await chatting).code).toBe(130);

        await send(log, "messages", "hi", { env });
        const cut = (event: RunEvent) => {
          if (event instanceof ModelCallStarted) throw new Error("cut");
        };
        await expect(advance({ ...given, onEvent: cut })).rejects.toThrow("cut");
        const before = readFileSync(log);
        const { code, stdout, stderr } = await runOn(undefined, { ...options, typed: `again${ENTER}` });
        expect([code, stdout]).toEqual([1, ""]);
        expect(stderr).toContain("connection 'env:XAI_API_KEY' this run uses changed since the run bound it; set XAI_API_KEY ");
        expect(stderr).toEndWith(
          `continue with: yian run --resume ${log}\n` +
            `or on another connection: yian run --resume ${log} --rebind env:XAI_API_KEY=CONNECTION\n`,
        );
        expect(readFileSync(log)).toEqual(before);
      },
      TIMEOUT,
    );

    // With servers the command's own check advances the run first.
    test.each([["with servers", "[mcp]"], ["without any", "[]"]])(
      "--resume --rebind of a run %s goes on as a chat on the other connection, and one that is refused opens none",
      async (_what, granted) => {
        const log = join(tmp, "rebound.jsonl");
        const tools: Record<string, ToolEntry> = granted === "[mcp]" ? { mcp: toolGroups({}) } : {};
        const env = { ...XAI, HOME: join(tmp, "home"), YIAN_AUTH_FILE: join(tmp, "auth", "auth.json") };
        const read = (name: string) => (Object.hasOwn(env, name) ? env[name as keyof typeof env] : undefined);
        const given = { log, tools, env: read, models: recording(read, []) };
        expect((await runFlow(await loadFlow(agentChat(granted)), {}, given)).status).toBe("waiting");
        await send(log, "messages", "hi", { env: read });
        const cut = (event: RunEvent) => {
          if (event instanceof ModelCallStarted) throw new Error("cut");
        };
        await expect(advance({ ...given, onEvent: cut })).rejects.toThrow("cut");
        const store = new ConnectionStore(null, { env: read });
        await store.add("work", { provider: "xai", credentials: new ApiKeyCredentials("key-of-work"), model: "grok-work" });
        await store.add("gpt", { provider: "openai", credentials: new ApiKeyCredentials("key-of-gpt"), model: "gpt-5.5" });
        const before = readFileSync(log);
        const options = { resume: log, env: { ...env, XAI_API_KEY: "" } };

        for (const connection of ["gpt", "ghost"]) {
          const refused = runOn(undefined, { ...options, rebind: [`env:XAI_API_KEY=${connection}`], typed: `again${ENTER}` });
          await expect(refused).rejects.toThrow(/^Invalid value for --rebind: .* \(rebind\.(provider|target)\)$/);
          expect(readFileSync(log)).toEqual(before);
        }

        const models = chatServing(new ScriptedModel([textReply("hello"), textReply("bye")]), read);
        const typed = `/exit${ENTER}`;
        const result = await runOn(undefined, { ...options, models, rebind: ["env:XAI_API_KEY=work"], typed });
        expect([result.code, result.stdout], result.stderr).toEqual([0, "hello\nbye\n"]);
        expect(models.configs.map((config) => (config["_connection"] as { name: string }).name)).toEqual(["work", "work"]);
      },
      TIMEOUT,
    );

    test(
      "--resume with its servers configured goes on with the chat",
      async () => {
        const log = await waitingRun();

        const result = await runOn(undefined, { resume: log, typed: `go${ENTER}/exit${ENTER}`, mcpConfig: [config(fake())] });

        expect([result.code, result.stdout], result.stderr).toEqual([0, "hi\n"]);
        expect(pids(pid).length).toBe(1);
        await closed();
      },
      2 * TIMEOUT,
    );
  });

  test(
    "the command to go on with names the --mcp-config files given, of a chat that ends waiting or is stopped, resumed or not",
    async () => {
      const mcpConfig = [join(tmp, "a.json"), join(tmp, "my servers.json")];
      const named = `--mcp-config ${mcpConfig[0]} --mcp-config '${mcpConfig[1]}'`;
      const flow = flowFile(TWO_INBOXES, "two.yaml");
      const ended = await runOn(flow, { inbox: "messages", typed: BYE, mcpConfig });
      expect(ended.stderr).toEndWith(`run waiting: other (take)\ncontinue with: yian run --resume ${ended.log} ${named}\n`);

      /** Stop the chat with SIGTERM at its first prompt. */
      const stopped = async (log: string, chatting: ReturnType<typeof runOn>) => {
        await until(() => existsSync(log) && records(log).at(-1) instanceof RunWaitingRecord && signals.listenerCount("SIGTERM") > 0);
        signals.emit("SIGTERM");
        const { code, stderr } = await chatting;
        expect(code).toBe(130);
        expect(stderr).toEndWith(`continue with: yian run --resume ${log} ${named} --inbox messages\n`);
      };
      const log = join(tmp, `run-${runs + 1}.jsonl`);
      await stopped(log, runOn(flow, { inbox: "messages", mcpConfig }));
      await stopped(log, runOn(undefined, { resume: log, inbox: "messages", mcpConfig }));
    },
    TIMEOUT,
  );

  test(
    "a flow that doesn't load prints its diagnostic once",
    async () => {
      const result = await runOn(flowFile(ECHO.replace("kind: loop", "kind: lop"), "bad.yaml"));
      expect(result.code).toBe(1);
      expect(result.stderr.split("unknown kind 'lop'").length - 1).toBe(1);
    },
    TIMEOUT,
  );

  test.each(["a fresh run", "--resume"])(
    "yian run's chat (%s) signs its lines, and Esc never takes back or boxes a tool's note",
    async (how) => {
      const flow = flowFile(NAP);
      // `--resume` goes on with a log `run` left waiting at its take.
      const waiting = how === "--resume" ? (await runOn(flow, { tty: false })).log : null;
      const log = waiting ?? join(tmp, "fresh.jsonl");
      const { io, stdin, stdout, stderr } = chatIo({ tty: true });
      const { scheduler, open } = heldScheduler();
      stdin.write("first line" + ENTER);
      const options = { inputValues: [], quiet: true, verbose: false, engineTrace: false, mcpConfig: [], memory: [], json: false };
      const where = waiting === null ? { log } : { resume: waiting };
      const chatting = runOrChat(waiting === null ? flow : undefined, { ...options, ...where }, io, { scheduler, signals });
      // The turn naps on the held clock, having taken the line.
      await until(() => existsSync(log) && records(log).some((record) => record instanceof NodeWaitingRecord && record.nodeId.endsWith("/nap")));
      const runId = readRunLog(log)[0]!.runId;
      const sends = { env: io.env };
      const second = await send(log, "messages", "second", { ...sends, by: { kind: "user", name: "the user" } });
      const note = await send(log, "messages", "exit 0", { ...sends, key: "background:h:end", by: { kind: "tool", name: "build", run: runId, node: "x" } });
      stdin.write(ESCAPE);
      await until(() => records(log).some((record) => record instanceof InboxWithdrawnRecord));
      const withdrawn = records(log).filter((record) => record instanceof InboxWithdrawnRecord);
      expect(withdrawn.map((record) => [record.events, record.by])).toEqual([[[second], { kind: "user", name: "the user" }]]);
      const sent = records(log).find((record) => record instanceof PoolCommitRecord && record.value?.value === "first line");
      expect((sent as PoolCommitRecord).by).toEqual({ kind: "user", name: "the user" });
      open();
      await until(() => stdout().includes("echo: first line"));
      // Only the user's own line came back, into the box: clear it, then end the chat.
      expect(stderr()).toContain("(withdrew 1 message; back in the prompt)");
      stdin.write(CTRL_U + "/exit" + ENTER);
      expect(await chatting).toBe(0);
      // The note stayed sent: the next turn read it.
      expect(records(log).some((record) => record instanceof PoolCommitRecord && record.take?.events.includes(note))).toBe(true);
      expect(stdout()).toContain("echo: exit 0");
    },
    TIMEOUT,
  );

  /**
   * A chat whose `reply` agent may move `build`, from `./build.ts`, to the background: a turn per
   * take of `m`, until it closes. `other`'s take never gets anything, so the run still waits once
   * the chat closes `m`.
   */
  const MODULE_CHAT = `id: module_chat
name: module_chat
llm_config: {provider: xai, model: grok-4.3}
input:
  m: !Inbox(Message)
  other: !Inbox(str)
uses:
  build: ./build.ts:build
defs:
  turn:
    input:
      closed: !bool
      m: !Inbox(Message)
    nodes:
      heard: {kind: call, call: take, input: {from: "\${input.m}", take: all}}
      reply:
        kind: agent
        input: {got: "\${heard.output.events}"}
        prompt: "heard \${got}"
        tools: [build]
        steer_inbox: \${input.m}
        background_tools: true
        output: !Optional(str)
    output:
      closed: \${heard.output.closed}
nodes:
  other: {kind: call, call: take, input: {from: "\${input.other}"}}
  chat:
    kind: loop
    call: turn
    input:
      closed: false
      m: \${input.m}
    while: not closed
output: done
`;

  /**
   * `yian run`'s chat on MODULE_CHAT, at its prompt after `started`: the agent called `build`,
   * which moved at once and runs until `flag` exists. Its model answers `replies` after that.
   */
  async function moduleChatWithAMovedCall(replies = [textReply("it built"), textReply("bye")], flow = MODULE_CHAT) {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const flag = join(tmp, "done");
    writeFileSync(join(tmp, "build.ts"), backgroundModule(flag));
    const model = new ScriptedModel([callReply(["build", {}, "c1"]), textReply("started"), ...replies], { provider: "xai", model: "grok-4.3" });
    const log = join(tmp, "module-chat.jsonl");
    const options = { inputValues: [], quiet: true, verbose: false, engineTrace: false, mcpConfig: [], memory: [], json: false, log };
    const threads = ToolModuleThread.counts().open;
    const running = runOrChat(flowFile(flow), { ...options, inbox: "m" }, io, { signals, models: serving(model) });
    stdin.write("build it" + ENTER);
    await until(() => stdout().includes("started"));
    return { log, flag, stdin, stdout, stderr, model, running, threads };
  }

  test(
    "yian run's chat moves the run when a module tool's background note lands, with no line typed",
    async () => {
      const { flag, stdin, stdout, model, running } = await moduleChatWithAMovedCall();

      writeFileSync(flag, "");
      await until(() => stdout().includes("it built"));

      // The note's turn took it, signed by the call's label.
      expect(model.requests).toHaveLength(3);
      expect((model.requests[2]!.messages.at(-1)!.parts[0] as TextPart).text).toContain('"author":"build 1"');
      stdin.write("/exit" + ENTER);
      expect(await running).toBe(0);
    },
    TIMEOUT,
  );

  test.each([
    ["/exit", "/exit" + ENTER],
    ["the end of input", null],
  ])(
    "yian run's chat left by %s while the run still waits detaches its background call",
    async (_name, keys) => {
      const { log, stdin, running, threads } = await moduleChatWithAMovedCall([textReply("bye")]);

      if (keys === null) stdin.end();
      else stdin.write(keys);
      await running;

      // `other` still waits: the call stays open for a resume, run by no process here.
      expect(inspectRun(log).status).toBe("waiting");
      expect(backgroundCalls(log).map((call) => [call.state, call.live])).toEqual([["open", false]]);
      expect(ToolModuleThread.counts().open).toBe(threads);
      expect(readdirSync(tmp).filter((name) => name.includes(".bg-"))).toEqual([]);
    },
    TIMEOUT,
  );

  /** MODULE_CHAT with one inbox, as a chat usually is: closing it ends the run. */
  const ONE_INBOX = MODULE_CHAT.replace("  other: !Inbox(str)\n", "").replace('  other: {kind: call, call: take, input: {from: "${input.other}"}}\n', "");

  test.each([
    ["/exit", "/exit" + ENTER, "succeeded"],
    ["the end of input", null, "succeeded"],
    ["Ctrl-C at the prompt", CTRL_C, "cancelled"],
  ])(
    "yian run's chat on one inbox, left by %s, ends the run, whose end cancels its background call",
    async (_name, keys, status) => {
      const { log, stdin, running, threads } = await moduleChatWithAMovedCall([textReply("bye")], ONE_INBOX);

      if (keys === null) stdin.end();
      else stdin.write(keys);
      await running;

      const { status: ended, background } = inspectRun(log);
      expect(ended as string).toBe(status);
      expect(background.map((call) => [call.state, call.outcome])).toEqual([["settled", "cancelled"]]);
      expect(backgroundCalls(log)).toEqual([]);
      expect(ToolModuleThread.counts().open).toBe(threads);
      expect(readdirSync(tmp).filter((name) => name.includes(".bg-"))).toEqual([]);
    },
    TIMEOUT,
  );
});

/** The chat example (an `Inbox(Message)`): one model call per turn, the history carried by bindings. */
const EXAMPLE_CHAT = fileURLToPath(new URL("../../examples/chat.yaml", import.meta.url));

/** A one-word ("7") chat-completions stream. */
const SEVEN =
  [
    { choices: [{ index: 0, delta: { role: "assistant", content: "7" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ]
    .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
    .join("") + "data: [DONE]\n\n";

test(
  "examples/chat.yaml replies to each line through the provider",
  async () => {
    const env = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };
    const { io, stdin, stdout, stderr } = chatIo({ env });
    stdin.write("hi\nhow are you?\n/exit\n");
    let calls = 0;
    const original = globalThis.fetch;
    globalThis.fetch = (async () => {
      calls += 1;
      return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
    }) as unknown as typeof fetch;
    try {
      const { code, log } = await runChat(EXAMPLE_CHAT, io);
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stdout()).toBe("7\n7\n");
      expect(calls).toBe(2);
      expect(inspectRun(log).status).toBe("succeeded");
    } finally {
      globalThis.fetch = original;
    }
  },
  TIMEOUT,
);

/** An expiry (epoch seconds) far from now. */
const LATER = 4_102_444_800;

/** A reply to the first message. */
const ASKING = `id: asking
name: asking
input:
  m: !Inbox(str)
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.m}", take: one}}
  reply: {kind: agent, depends_on: [heard], prompt: hi, output: !str}
output: \${reply.output}
`;

test.each(["a chat", "its resume"])(
  "a stop ends %s whose key check waits on another process's refresh",
  async (which) => {
    const auth = join(tmp, "own", "auth.json");
    const resumed = which === "its resume";
    const tokens = resumed ? { ...EXPIRED, expiresAt: LATER } : EXPIRED;
    const id = await seedLogin(auth, { provider: "openai", tokens, model: "gpt-5.5" });
    const { io, stderr } = chatIo({ env: { HOME: join(tmp, "home"), YIAN_AUTH_FILE: auth } });
    const log = join(tmp, "run.jsonl");
    // Cut as its agent's first call goes out; its token expires before the resume.
    if (resumed) {
      expect((await runFlow(await loadFlow(ASKING), {}, { log, env: io.env })).status).toBe("waiting");
      await send(log, "m", "hi");
      const cut = (event: RunEvent) => {
        if (event instanceof ModelCallStarted) throw new Error("cut");
      };
      await expect(advance({ log, env: io.env, onEvent: cut })).rejects.toThrow("cut");
      writeFileSync(auth, readFileSync(auth, "utf8").replace(String(LATER), "1"));
    }
    const before = resumed ? readFileSync(log, "utf8") : null;
    // As another process holds it while its refresh request is out.
    const holder = lockFile(`${auth}.${id}.lock`, { private: true });
    try {
      const options = { inputValues: [], engineTrace: false, ...(resumed ? { resume: log } : { log }) };
      const chatting = inboxChat(resumed ? undefined : flowFile(ASKING), options, io, { signals });
      // Long enough for the check to find the lock held and wait for its next try.
      await new Promise((done) => setTimeout(done, 500));
      const stopped = performance.now();
      signals.emit("SIGTERM");
      expect(await chatting, stderr()).toBe(130);
      // The wait for the lock would last 30 s.
      expect(performance.now() - stopped).toBeLessThan(5_000);
    } finally {
      holder.release();
    }
    expect(existsSync(log) ? readFileSync(log, "utf8") : null).toBe(before);
  },
  TIMEOUT,
);

/** A reply to the first message, and what the memory holds like it. */
const RECALLING_CHAT = `id: recalling_chat
name: recalling_chat
input:
  m: !Inbox(str)
  cases: !VectorDBMemory
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.m}", take: one}}
  reply: {kind: agent, depends_on: [heard], prompt: hi, output: !str}
  found: {kind: call, depends_on: [reply], call: {cases: search}, input: {query: bravo, k: 1}}
output: \${reply.output}
`;

test(
  "a chat and its resume each check, run and embed on the store their environment named first",
  async () => {
    const [own, other] = [join(tmp, "own", "auth.json"), join(tmp, "other", "auth.json")];
    for (const [path, key] of [[own, "own-key"], [other, "other-key"]] as const) {
      await seedLogin(path, { provider: "openrouter", key, model: "m" });
      await new ConnectionStore(path).setDefaultEmbedding(`openrouter/${key}`);
    }
    /** An io whose environment names `own` when it is first asked, and `other` afterwards. */
    const opened = () => {
      const chat = chatIo({ env: { HOME: join(tmp, "home") } });
      const { env } = chat.io;
      let asked = 0;
      chat.io.env = (name) => (name === "YIAN_AUTH_FILE" ? (asked++ === 0 ? own : other) : env(name));
      return chat;
    };
    const sent = await withFetch(
      ({ url }) =>
        url.endsWith("/embeddings")
          ? globalThis.Response.json({ data: [{ index: 0, embedding: [1, 0] }] })
          : chatText("7"),
      async (requests) => {
        const flow = join(tmp, "recalling.yaml");
        writeFileSync(flow, RECALLING_CHAT);
        const fresh = opened();
        fresh.stdin.write("hi\n/exit\n");
        const { code, log } = await runChat(flow, fresh.io);
        expect([code, fresh.stdout()], fresh.stderr()).toEqual([0, "7\n"]);

        // The same chat, cut off before its reply.
        const cut = join(tmp, "cut.jsonl");
        const lines = readFileSync(log, "utf8").split("\n");
        const at = records(log).findIndex((record) => record instanceof NodeStartedRecord && record.nodeId === "reply");
        expect(at).toBeGreaterThan(0);
        writeFileSync(cut, `${lines.slice(0, at).join("\n")}\n`, { mode: 0o600 });
        const resumed = opened();
        const options = { inputValues: [], engineTrace: false, resume: cut };
        const clock = { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals };
        expect([await inboxChat(undefined, options, resumed.io, clock), resumed.stdout()], resumed.stderr()).toEqual([0, "7\n"]);
        return requests;
      },
    );
    const asked = [["m", "Bearer own-key"], ["own-key", "Bearer own-key"]];
    expect(sent.map(({ body, headers }) => [body["model"], headers.get("authorization")])).toEqual([...asked, ...asked]);
  },
  TIMEOUT,
);

/** A chat-completions stream of `text`, built like `SEVEN`. */
const stream = (text: string) =>
  [
    { choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: null }] },
    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ]
    .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
    .join("") + "data: [DONE]\n\n";

/**
 * Mock `fetch` with a chat-completions stream that sends "Once upon", resolves `started`, and
 * finishes once the test's `release` is called; `restore` puts `fetch` back.
 */
function gatedStream() {
  const { promise: started, resolve: start } = Promise.withResolvers<void>();
  const { promise: gate, resolve: open } = Promise.withResolvers<void>();
  release = open;
  const chunk = (delta: Record<string, unknown>, finish: string | null) =>
    `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const counter = { calls: 0 };
  const original = globalThis.fetch;
  globalThis.fetch = (async () => {
    counter.calls += 1;
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      async start(controller) {
        controller.enqueue(encoder.encode(chunk({ role: "assistant", content: "Once upon" }, null)));
        start();
        await gate;
        controller.enqueue(encoder.encode(chunk({ content: " a time" }, null) + chunk({}, "stop") + "data: [DONE]\n\n"));
        controller.close();
      },
    });
    return new Response(body, { headers: { "content-type": "text/event-stream" } });
  }) as unknown as typeof fetch;
  return { started, counter, restore: () => (globalThis.fetch = original) };
}

const XAI = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };

/**
 * Mock `fetch` with a chat-completions stream that sends all of "Once upon a time", resolves
 * `read` once the reader asks for more (so the text has been taken), and sends the finish once
 * the test's `release` is called; `restore` puts `fetch` back.
 */
function streamHeldAtFinish() {
  const { promise: read, resolve: asked } = Promise.withResolvers<void>();
  const { promise: gate, resolve: open } = Promise.withResolvers<void>();
  release = open;
  const chunk = (delta: Record<string, unknown>, finish: string | null) =>
    `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const original = globalThis.fetch;
  globalThis.fetch = (async () => {
    const encoder = new TextEncoder();
    let pulls = 0;
    const body = new ReadableStream<Uint8Array>(
      {
        async pull(controller) {
          pulls += 1;
          if (pulls === 1) {
            controller.enqueue(encoder.encode(chunk({ role: "assistant", content: "Once upon a time" }, null)));
            return;
          }
          asked();
          await gate;
          controller.enqueue(encoder.encode(chunk({}, "stop") + "data: [DONE]\n\n"));
          controller.close();
        },
      },
      { highWaterMark: 0 },
    );
    return new Response(body, { headers: { "content-type": "text/event-stream" } });
  }) as unknown as typeof fetch;
  return { read, restore: () => (globalThis.fetch = original) };
}

test(
  "Ctrl-C while the example's reply streams interrupts it; the chat goes on to the next line",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ env: XAI });
    stdin.write("tell me a story\n");
    const { started, counter, restore } = gatedStream();
    try {
      const chatting = runChat(EXAMPLE_CHAT, io);
      const log = join(tmp, "run.jsonl");
      await started;
      signals.emit("SIGINT");
      // The live engine takes the interrupt before the stream goes on.
      await until(() => records(log).some((record) => record instanceof InterruptedRecord));
      release!();
      await until(() => stderr().includes("(interrupted)"));
      stdin.write("/exit\n");
      const { code } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stderr()).toContain(`${INTERRUPTING}\n`);
      expect(stderr().indexOf(INTERRUPTING)).toBeLessThan(stderr().indexOf("(interrupted)"));
      expect(stdout()).toBe("");
      expect(counter.calls).toBe(1);
      const interrupted = records(log).find((record) => record instanceof InterruptedRecord) as InterruptedRecord;
      expect([interrupted.inbox, interrupted.nodes]).toEqual(["owner_messages", ["chat#0/answered/reply"]]);
      const cut = records(log).find(
        (record) => record instanceof NodeStepRecord && record.step["kind"] === "model_call",
      ) as NodeStepRecord;
      expect(cut.step["finish"]).toBe("interrupted");
      const output = inspectRun(log);
      expect(output.status).toBe("succeeded");
    } finally {
      restore();
    }
  },
  TIMEOUT,
);

test(
  "Ctrl-C after the reply's last text, before its stream ends, still cuts it",
  async () => {
    const { io, stdin, stderr } = chatIo({ env: XAI });
    stdin.write("tell me a story\n");
    const { read, restore } = streamHeldAtFinish();
    try {
      const chatting = runChat(EXAMPLE_CHAT, io);
      const log = join(tmp, "run.jsonl");
      await read;
      signals.emit("SIGINT");
      await until(() => records(log).some((record) => record instanceof InterruptedRecord));
      release!();
      await until(() => stderr().includes("(interrupted)"));
      stdin.write("/exit\n");
      expect((await chatting).code).toBe(0);
      expect(stderr()).toContain(`${INTERRUPTING}\n(interrupted)\n`);
      const cut = records(log).find(
        (record) => record instanceof NodeStepRecord && record.step["kind"] === "model_call",
      ) as NodeStepRecord;
      expect(cut.step["finish"]).toBe("interrupted");
      expect(Message.fromJSON(cut.step["output"]).text()).toBe("Once upon a time");
    } finally {
      restore();
    }
  },
  TIMEOUT,
);

test(
  "Esc while the example's reply streams stops it; the chat goes on",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    stdin.write("tell me a story" + ENTER);
    const { started, counter, restore } = gatedStream();
    try {
      const chatting = runChat(EXAMPLE_CHAT, io);
      const log = join(tmp, "run.jsonl");
      await started;
      stdin.write(ESCAPE);
      await until(() => records(log).some((record) => record instanceof InterruptedRecord));
      release!();
      await until(() => stderr().includes("(interrupted)"));
      stdin.write("/exit" + ENTER);
      const { code } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stderr()).toContain(`${STOPPING}\n`);
      expect(stderr()).not.toContain("chat cancelled");
      expect(stderr()).not.toContain(INTERRUPTING);
      expect(stderr()).not.toContain("withdrew");
      expect(stdout()).toBe("");
      expect(counter.calls).toBe(1);
      const stops = records(log).filter((record) => record instanceof InterruptedRecord) as InterruptedRecord[];
      expect(stops.map((record) => [record.inbox, [...record.nodes]])).toEqual([
        ["owner_messages", ["chat#0/answered/reply"]],
      ]);
      expect(inspectRun(log).status).toBe("succeeded");
    } finally {
      restore();
    }
  },
  TIMEOUT,
);

test(
  "Esc twice while a turn's hold tool runs records one empty Stop and never cancels",
  async () => {
    const { started, tools } = holdTool();
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(HOLD_IN_TURN), io, {}, { tools });
    await started;
    const log = join(tmp, "run.jsonl");
    stdin.write(ESCAPE);
    await until(() => stderr().includes(STOPPING));
    // Within 2 s on the chat's clock, which no Esc reads: the second is already stopping.
    stdin.write(ESCAPE);
    await pastEscapeTimeout();
    await new Promise((resolve) => setTimeout(resolve, 50));
    const first = release!;
    first();
    await until(() => stdout().includes("released"));
    stdin.write("/exit" + ENTER);
    await until(() => release !== first);
    release!();
    const { code } = await chatting;
    expect(code).toBe(0);
    expect(stderr()).not.toContain("chat cancelled");
    expect(stderr()).not.toContain(INTERRUPTING);
    expect(stderr().split(STOPPING).length - 1).toBe(1);
    const stops = records(log).filter((record) => record instanceof InterruptedRecord);
    expect(stops.map((record) => [...(record as InterruptedRecord).nodes])).toEqual([[]]);
    expect(records(log).some((record) => record instanceof RunCancelledRecord)).toBe(false);
  },
  TIMEOUT,
);

test(
  "Ctrl-C keys while a turn runs keep the SIGINT rule: the first interrupts, a second within 2 s cancels",
  async () => {
    const { started, tools } = holdTool();
    const { io, stdin, stderr } = chatIo({ tty: true });
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(HOLD_IN_TURN), io, {}, { tools });
    await started;
    stdin.write(CTRL_C);
    await until(() => stderr().includes(INTERRUPTING));
    stdin.write(CTRL_C);
    const { code, log } = await chatting;
    expect(code).toBe(130);
    expect(stderr()).toContain("chat cancelled");
    expect(records(log).filter((record) => record instanceof InterruptedRecord).length).toBe(1);
    expect(records(log).at(-1)).toBeInstanceOf(RunCancelledRecord);
  },
  TIMEOUT,
);

/** Mock `fetch` with the `SEVEN` stream, counting its calls; `restore` puts `fetch` back. */
function sevenStream() {
  const counter = { calls: 0 };
  const original = globalThis.fetch;
  globalThis.fetch = (async () => {
    counter.calls += 1;
    return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
  }) as unknown as typeof fetch;
  return { counter, restore: () => (globalThis.fetch = original) };
}

/** The text of a sent inbox value: a `str` as it is, a message's first part. */
function sentText(value: unknown): unknown {
  return typeof value === "string" ? value : (value as { parts: { text: string }[] }).parts[0]!.text;
}

/**
 * A `send` that holds each send whose text `holds` matches until the test's `release`; `reached`
 * settles once the first is held.
 */
function heldSend(holds: (text: unknown) => boolean) {
  const { promise: reached, resolve: reach } = Promise.withResolvers<void>();
  const { promise: gate, resolve: open } = Promise.withResolvers<void>();
  release = open;
  const held: typeof send = async (log, inbox, value, options) => {
    if (holds(sentText(value))) {
      reach();
      await gate;
    }
    return send(log, inbox, value, options);
  };
  return { reached, send: held };
}

/** The example chat's log after a press stopped its first reply: the Stop comes after the line, and nothing cancels. */
function expectStoppedAfterTheLine(log: string): void {
  const all = readRunLog(log).map((envelope) => envelope.record);
  const line = all.findIndex((record) => record instanceof PoolCommitRecord && record.key === "__start__.owner_messages");
  const stop = all.findIndex((record) => record instanceof InterruptedRecord);
  expect(line).toBeGreaterThan(-1);
  expect(stop).toBeGreaterThan(line);
  expect(all.some((record) => record instanceof RunCancelledRecord)).toBe(false);
}

test(
  "Ctrl-C in the same read as Enter stops the reply that line starts and never cancels",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const { counter, restore } = sevenStream();
    try {
      stdin.write("hi" + ENTER + CTRL_C);
      const chatting = runChat(EXAMPLE_CHAT, io);
      await until(() => stderr().includes("(interrupted)") || stderr().includes("chat cancelled"));
      stdin.write("/exit" + ENTER);
      const { code, log } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stderr()).not.toContain("chat cancelled");
      expect(stderr().indexOf(INTERRUPTING)).toBeLessThan(stderr().indexOf("(interrupted)"));
      // Stopped before its model call.
      expect(counter.calls).toBe(0);
      expect(stdout()).toBe("");
      expectStoppedAfterTheLine(log);
    } finally {
      restore();
    }
  },
  TIMEOUT,
);

test(
  "SIGINT while the line is still being sent stops the reply that line starts; the turn has the terminal raw already",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const { counter, restore } = sevenStream();
    const held = heldSend((text) => text === "hi");
    try {
      stdin.write("hi" + ENTER);
      const chatting = runChat(EXAMPLE_CHAT, io, {}, { send: held.send });
      await held.reached;
      // Raw, a Ctrl-C typed now is a key the turn reads, not a SIGINT that cancels.
      const raw = stdin.isRaw;
      signals.emit("SIGINT");
      release!();
      await until(() => stderr().includes("(interrupted)") || stderr().includes("chat cancelled"));
      stdin.write("/exit" + ENTER);
      const { code, log } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stderr()).not.toContain("chat cancelled");
      expect(counter.calls).toBe(0);
      expect(stdout()).toBe("");
      expectStoppedAfterTheLine(log);
      expect(raw).toBe(true);
    } finally {
      restore();
    }
  },
  TIMEOUT,
);

test(
  "Esc while the line is still being sent takes it back to the prompt and never cancels",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const held = heldSend((text) => text === "hi");
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(ECHO), io, {}, { send: held.send });
    await held.reached;
    stdin.write(ESCAPE);
    await pastEscapeTimeout();
    release!();
    await until(() => stderr().includes("(withdrew 1 message; back in the prompt)") || stdout() !== "");
    expect(stdout()).toBe("");
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You: hi");
    stdin.write(ENTER);
    await until(() => stdout().includes("echo: hi"));
    stdin.write("/exit" + ENTER);
    const { code, log } = await chatting;
    expect(code).toBe(0);
    expect(stdout()).toBe("echo: hi\necho: \n");
    expect(stderr()).not.toContain("chat cancelled");
    expect(records(log).filter((record) => record instanceof InboxWithdrawnRecord).length).toBe(1);
  },
  TIMEOUT,
);

/** Who a host's news is sent by in these tests: a child run. */
const REPORTER = { kind: "run", name: "flow r1", run: "x-r1" } as const;

/** The text of a value sent to an inbox: a string, or a message's text parts. */
function textOf(value: unknown): string {
  if (typeof value === "string") return value;
  return ((value as { parts: { text: string }[] }).parts ?? []).map((part) => part.text).join("");
}

/**
 * A host's news for the `messages` inbox of the run at `log`, each made of its text by `value`, as
 * a child-run driver's reports are, all from one child: `report(text)` sends it and tells the
 * chat, or, while the host holds the news, keeps it and tells the chat it is held. A hold takes
 * back the news the inbox holds unread; a release sends that again, runs `hooks.duringRelease`,
 * still holding, then sends what was held.
 */
function hostNews(log: string, value: (text: string) => unknown = (text) => text) {
  const child = REPORTER.run;
  let listener: ((news: InboxNews) => void) | null = null;
  let held = false;
  let taken: string[] = [];
  const kept: string[] = [];
  const counts = { holds: 0, releases: 0 };
  const hooks = { duringRelease: null as (() => Promise<void>) | null };
  const sendNow = async (text: string) => {
    const seq = await send(log, "messages", value(text), { env: NO_ENV, by: REPORTER });
    listener?.({ seq, from: child, text });
  };
  const news: NonNullable<InboxChatHost["news"]> = {
    subscribe: (heard) => {
      listener = heard;
      return () => void (listener = null);
    },
    hold: async () => {
      counts.holds += 1;
      held = true;
      const back = await withdraw(log, "messages", { env: NO_ENV, by: REPORTER });
      taken = back.map((event) => textOf(event.value));
      return back.map((event) => ({ seq: null, from: `${child}:${event.seq}`, text: textOf(event.value) }));
    },
    release: async () => {
      counts.releases += 1;
      for (const text of taken.splice(0)) await sendNow(text);
      await hooks.duringRelease?.();
      held = false;
      for (const text of kept.splice(0)) await sendNow(text);
    },
  };
  const report = async (text: string) => {
    if (!held) return sendNow(text);
    kept.push(text);
    listener?.({ seq: null, from: child, text });
  };
  return { news, report, counts, hooks };
}

test(
  "SIGINT between two moves the chat runs for one line doesn't cancel; the terminal stays raw",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const { news, report } = hostNews(join(tmp, "run.jsonl"));
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    release = open;
    const { promise: moved, resolve: move } = Promise.withResolvers<void>();
    let moves = 0;
    const step: typeof advance = async (options) => {
      // The move news made after the line's: held until the test lets it go.
      if (++moves === 2) {
        move();
        await gate;
      }
      const result = await advance(options);
      // Once the line's move has ended, so the chat moves the run again.
      if (moves === 1) await report("run r1 was cancelled");
      return result;
    };
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(ECHO), io, {}, { news, advance: step });
    await moved;
    const raw = stdin.isRaw;
    signals.emit("SIGINT");
    await until(() => stderr().includes(INTERRUPTING) || stderr().includes("chat cancelled"));
    release!();
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You:" || stderr().includes("chat cancelled"));
    stdin.write("/exit" + ENTER);
    const { code, log } = await chatting;
    expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
    expect(stderr()).not.toContain("chat cancelled");
    expect(stdout()).toStartWith("echo: hi\n");
    expect(records(log).some((record) => record instanceof RunCancelledRecord)).toBe(false);
    expect(raw).toBe(true);
  },
  TIMEOUT,
);

test(
  "Ctrl-C with a line the inbox refuses has no reply to stop and never cancels",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: { YIAN_MAX_EVENT_BYTES: "16" } });
    stdin.write("x".repeat(40) + ENTER + CTRL_C);
    const chatting = runChat(flowFile(ECHO), io);
    await until(() => stderr().includes("not sent: ") && stderr().includes(INTERRUPTING));
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You:" || stderr().includes("chat cancelled"));
    stdin.write("hi" + ENTER + "/exit" + ENTER);
    const { code, log } = await chatting;
    expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
    expect(stderr()).not.toContain("chat cancelled");
    expect(stdout()).toBe("echo: hi\necho: \n");
    expect(records(log).some((record) => record instanceof InterruptedRecord)).toBe(false);
  },
  TIMEOUT,
);

test(
  "with the framed box, a line typed in the same read as Enter is sent after it",
  async () => {
    const { io, stdin } = chatIo({ tty: true });
    const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
    const view = new ChatView(io.stderrStream as FakeOutput, io.env, scheduler);
    const held = heldSend((text) => text === "hi");
    const log = join(tmp, "run.jsonl");
    stdin.write("hi" + ENTER + "there" + ENTER);
    const chatting = inboxChat(
      flowFile(ECHO),
      { inputValues: [], engineTrace: false, log },
      { ...io, stdout: view.writer, stderr: view.writer },
      { scheduler, signals, send: held.send },
      { view },
    );
    await held.reached;
    // Long enough for a line sent out of order to land first.
    await new Promise((resolve) => setTimeout(resolve, 50));
    release!();
    const sent = () =>
      records(log).flatMap((record) =>
        record instanceof PoolCommitRecord && record.key === "__start__.messages"
          ? [(record.value as { value: unknown }).value]
          : [],
      );
    await until(() => sent().length === 2);
    stdin.write(CTRL_U + "/exit" + ENTER);
    expect(await chatting).toBe(0);
    expect(sent().slice(0, 2)).toEqual(["hi", "there"]);
  },
  TIMEOUT,
);

test(
  "with the framed box, a line typed while the move runs, whose send lands after the move ended, is read before the prompt",
  async () => {
    const { io, stdin } = chatIo({ tty: true });
    const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
    let moves = 0;
    let returned = 0;
    // The moves made each time a prompt takes the terminal.
    const prompts: number[] = [];
    class Watched extends ChatView {
      override active(active: boolean, printed = false): void {
        if (active) prompts.push(moves);
        super.active(active, printed);
      }
    }
    const view = new Watched(io.stderrStream as FakeOutput, io.env, scheduler);
    const held = heldSend((text) => text === "there");
    const { promise: started, resolve: start } = Promise.withResolvers<void>();
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    const step: typeof advance = async (options) => {
      const n = ++moves;
      if (n === 1) {
        start();
        await gate;
      }
      const result = await advance(options);
      returned = n;
      return result;
    };
    const log = join(tmp, "run.jsonl");
    const chatting = inboxChat(
      flowFile(ECHO),
      { inputValues: [], engineTrace: false, log },
      { ...io, stdout: view.writer, stderr: view.writer },
      { scheduler, signals, send: held.send, advance: step },
      { view },
    );
    stdin.write("hi" + ENTER);
    await started;
    stdin.write("there" + ENTER);
    await held.reached;
    open();
    await until(() => returned === 1);
    // Past the move, while the chat looks for the lines it sent that the run hasn't read.
    await new Promise((resolve) => setTimeout(resolve, 20));
    release!();
    await until(() => prompts.some((made) => made > 0));
    const all = records(log);
    const there = all.findIndex(
      (record) =>
        record instanceof PoolCommitRecord &&
        record.key === "__start__.messages" &&
        (record.value as { value: unknown }).value === "there",
    );
    const lastWaiting = all.findLastIndex((record) => record instanceof RunWaitingRecord);
    stdin.write(CTRL_U + "/exit" + ENTER);
    expect(await chatting).toBe(0);
    expect(there).toBeGreaterThan(-1);
    expect({ moves: prompts.find((made) => made > 0), read: lastWaiting > there }).toEqual({ moves: 2, read: true });
  },
  TIMEOUT,
);

/**
 * Chat ECHO in the framed box with a 16-byte event limit, enter a line the inbox refuses, and a
 * box line ("hi") typed with it (`oneRead`) or while its send is held. Returns the moves made
 * before the second prompt, and whether a move read "hi" by then.
 */
async function boxLineAfterRefusedLine(oneRead: boolean) {
  const { io, stdin } = chatIo({ tty: true, env: { YIAN_MAX_EVENT_BYTES: "16" } });
  const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
  let moves = 0;
  // The moves made each time a prompt takes the terminal.
  const prompts: number[] = [];
  class Watched extends ChatView {
    override active(active: boolean, printed = false): void {
      if (active) prompts.push(moves);
      super.active(active, printed);
    }
  }
  const view = new Watched(io.stderrStream as FakeOutput, io.env, scheduler);
  const big = "x".repeat(40);
  const held = heldSend((text) => !oneRead && text === big);
  const step: typeof advance = async (options) => {
    moves++;
    return advance(options);
  };
  const log = join(tmp, "run.jsonl");
  const chatting = inboxChat(
    flowFile(ECHO),
    { inputValues: [], engineTrace: false, log },
    { ...io, stdout: view.writer, stderr: view.writer },
    { scheduler, signals, send: held.send, advance: step },
    { view },
  );
  await until(() => prompts.length >= 1);
  if (oneRead) {
    stdin.write(big + ENTER + "hi" + ENTER);
  } else {
    stdin.write(big + ENTER);
    await held.reached;
    stdin.write("hi" + ENTER);
    // Long enough for the box line to be sent while the refused one is held.
    await new Promise((resolve) => setTimeout(resolve, 50));
    release!();
  }
  await until(() => prompts.length >= 2);
  const all = records(log);
  const hi = all.findIndex(
    (record) =>
      record instanceof PoolCommitRecord &&
      record.key === "__start__.messages" &&
      (record.value as { value: unknown }).value === "hi",
  );
  const lastWaiting = all.findLastIndex((record) => record instanceof RunWaitingRecord);
  stdin.write(CTRL_U + "/exit" + ENTER);
  expect(await chatting).toBe(0);
  return { moves: prompts[1], read: hi > -1 && lastWaiting > hi };
}

test(
  "with the framed box, a line typed while a refused line is sent is read before the prompt comes back",
  async () => {
    expect(await boxLineAfterRefusedLine(false)).toEqual({ moves: 1, read: true });
  },
  TIMEOUT,
);

test(
  "with the framed box, a line typed in the same read as a refused line is read before the prompt comes back",
  async () => {
    expect(await boxLineAfterRefusedLine(true)).toEqual({ moves: 1, read: true });
  },
  TIMEOUT,
);

test(
  "Ctrl-C while news at the prompt moves the run takes it back before the reply reads it, and never cancels",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const { news, report } = hostNews(join(tmp, "run.jsonl"));
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    release = open;
    const { promise: moved, resolve: move } = Promise.withResolvers<void>();
    const step: typeof advance = async (options) => {
      move();
      await gate;
      return advance(options);
    };
    const chatting = runChat(flowFile(ECHO), io, {}, { news, advance: step });
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You:");
    // Takes the prompt down, for a turn that reads it.
    await report("run r1 was cancelled");
    await moved;
    stdin.write(CTRL_C);
    await until(() => stderr().includes(INTERRUPTING) || stderr().includes("chat cancelled"));
    release!();
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You:" || stderr().includes("chat cancelled"));
    expect(stdout()).toBe("");
    // The next line reads it.
    stdin.write("hi" + ENTER + "/exit" + ENTER);
    const { code, log } = await chatting;
    expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
    expect(stderr()).not.toContain("chat cancelled");
    expect(stdout()).toBe("echo: run r1 was cancelled | hi\necho: \n");
    expect(records(log).some((record) => record instanceof RunCancelledRecord)).toBe(false);
  },
  TIMEOUT,
);

/**
 * A chat turn that takes the lines, sleeps 60 s, then replies with an agent reading the inbox as
 * its steer inbox; the turn ends after the reply.
 */
const NAP_AGENT = `id: nap_agent
name: nap_agent
input:
  messages: !Inbox(str)
defs:
  turn:
    input:
      said: !list(str)
      closed: !bool
      messages: !Inbox(str)
    nodes:
      heard:
        kind: call
        call: take
        input:
          from: \${input.messages}
          take: all
${NAP_NODES}      reply:
        kind: agent
        input:
          events: \${heard.output.events}
          napped: \${nap.output}
        steer_inbox: \${input.messages}
        output: !Optional(str)
        prompt: "Reply to: \${events}"
    output:
      said: \${input.said + heard.output.events + [reply.output :- ""]}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input:
      said: []
      closed: false
      messages: \${input.messages}
    while: not closed
output: \${chat.output.said}
`;

test(
  "Esc at the prompt during a mid-turn sleep records the Stop; the reply after the sleep stops",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const { scheduler, open } = heldScheduler();
    let calls = 0;
    const original = globalThis.fetch;
    globalThis.fetch = (async () => {
      calls += 1;
      return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
    }) as unknown as typeof fetch;
    try {
      stdin.write("hi" + ENTER);
      const chatting = runChat(flowFile(NAP_AGENT), io, {}, { scheduler });
      const log = join(tmp, "run.jsonl");
      // The turn sleeps: the run waits again, with the prompt up.
      const waits = () => records(log).filter((record) => record instanceof RunWaitingRecord).length;
      await until(() => existsSync(log) && waits() === 2);
      stdin.write(ESCAPE);
      await until(() => stderr().includes(STOPPING));
      open();
      await until(() => stderr().includes("(interrupted)"));
      stdin.write("/exit" + ENTER);
      const { code } = await chatting;
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stderr()).not.toContain("chat cancelled");
      expect(stderr().split(STOPPING).length - 1).toBe(1);
      const stops = records(log).filter((record) => record instanceof InterruptedRecord) as InterruptedRecord[];
      expect(stops.map((record) => [...record.nodes])).toEqual([[], ["chat#0/reply"]]);
      // Stopped before its first model call; only the closing turn's reply calls the model.
      expect(calls).toBe(1);
      expect(stdout()).toBe("7\n");
    } finally {
      globalThis.fetch = original;
    }
  },
  TIMEOUT,
);

test(
  "Esc at the prompt while the chat waits at the take appends nothing and keeps the draft",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    stdin.write("hal");
    const chatting = runChat(flowFile(ECHO), io);
    await new Promise((resolve) => setTimeout(resolve, 50));
    stdin.write(ESCAPE);
    await pastEscapeTimeout();
    stdin.write("f" + ENTER);
    await until(() => stdout().includes("echo: half"));
    stdin.write("/exit" + ENTER);
    const { code, log } = await chatting;
    expect(code).toBe(0);
    expect(stdout()).toBe("echo: half\necho: \n");
    expect(stderr()).not.toContain(STOPPING);
    expect(stderr()).not.toContain("withdrew");
    const kept = records(log).filter(
      (record) => record instanceof InterruptedRecord || record instanceof InboxWithdrawnRecord,
    );
    expect(kept).toEqual([]);
  },
  TIMEOUT,
);

/**
 * A chat turn whose reply is the host tool `sender`; the turn ends after it. `T` is the inbox's
 * element type.
 */
const SENDER = (element: string) => `id: sender_chat
name: sender_chat
input:
  messages: !Inbox(${element})
defs:
  turn:
    input:
      said: !list(str)
      closed: !bool
      messages: !Inbox(${element})
    nodes:
      heard:
        kind: call
        call: take
        input:
          from: \${input.messages}
          take: all
      reply:
        kind: call
        call: sender
        input:
          events: \${heard.output.events}
        output: !str
    output:
      said: \${input.said + [reply.output]}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input:
      said: []
      closed: false
      messages: \${input.messages}
    while: not closed
output: \${chat.output.said}
`;

for (const message of [false, true]) {
  test(
    `Esc puts a message the run hasn't read back in the prompt (Inbox(${message ? "Message" : "str"}))`,
    async () => {
      const { io, stdin, stdout, stderr } = chatIo({ tty: true });
      const log = join(tmp, "run.jsonl");
      const text = (event: unknown) => (message ? (event as { parts: { text: string }[] }).parts[0]!.text : event);
      const { promise: started, resolve: start } = Promise.withResolvers<void>();
      let calls = 0;
      // Its first call sends a line no take will read before Esc, then waits for the test.
      const sender = new FunctionTool({
        name: "sender",
        description: "sends a second line once",
        parametersJsonSchema: { type: "object", properties: { events: { type: "array" } } },
        execute: async (args: { events?: unknown[] }) => {
          const got = `got: ${(args.events ?? []).map(text).join(" ")}`;
          if (calls++ > 0) return got;
          const second = message ? { role: "user", parts: [{ type: "text", text: "second" }] } : "second";
          await send(log, "messages", second, { env: io.env });
          const { promise: held, resolve } = Promise.withResolvers<void>();
          release = resolve;
          start();
          await held;
          return got;
        },
      });
      stdin.write("hi" + ENTER);
      const chatting = runChat(flowFile(SENDER(message ? "Message" : "str")), io, {}, { tools: { sender } });
      await started;
      stdin.write(ESCAPE);
      await until(() => stderr().includes(STOPPING));
      release!();
      await until(() => stdout().includes("got: hi"));
      // The withdrawn line is the next prompt's text: ENTER sends it.
      await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You: second");
      stdin.write(ENTER);
      await until(() => stdout().includes("got: second"));
      stdin.write("/exit" + ENTER);
      const { code } = await chatting;
      expect(code).toBe(0);
      expect(stdout()).toBe("got: hi\ngot: second\ngot: \n");
      expect(stderr()).toContain("(withdrew 1 message; back in the prompt)\n");
      // The text is back before the interrupt, so a refused interrupt can't lose it.
      expect(stderr().indexOf("(withdrew")).toBeLessThan(stderr().indexOf(STOPPING));
      const all = readRunLog(log);
      const sends = all.filter(
        (envelope) => envelope.record instanceof PoolCommitRecord && envelope.record.key === "__start__.messages",
      );
      expect(sends.length).toBe(3);
      const withdrawn = all.flatMap((envelope) =>
        envelope.record instanceof InboxWithdrawnRecord ? [[envelope.record.inbox, [...envelope.record.events]]] : [],
      );
      expect(withdrawn).toEqual([["messages", [sends[1]!.seq]]]);
    },
    TIMEOUT,
  );
}

test(
  "Esc at the prompt puts the withdrawn text before the draft",
  async () => {
    const { io, stdin, stderr } = chatIo({ tty: true, env: XAI });
    const { scheduler, open } = heldScheduler();
    const original = globalThis.fetch;
    globalThis.fetch = (async () =>
      new Response(SEVEN, { headers: { "content-type": "text/event-stream" } })) as unknown as typeof fetch;
    try {
      stdin.write("hi" + ENTER);
      const chatting = runChat(flowFile(NAP_AGENT), io, {}, { scheduler });
      const log = join(tmp, "run.jsonl");
      const waits = () => records(log).filter((record) => record instanceof RunWaitingRecord).length;
      await until(() => existsSync(log) && waits() === 2);
      // Sent while the turn sleeps: nothing reads it before Esc.
      await send(log, "messages", "second", { env: io.env });
      stdin.write("draft");
      await new Promise((resolve) => setTimeout(resolve, 50));
      stdin.write(ESCAPE);
      await until(() => stderr().includes("(withdrew 1 message; back in the prompt)"));
      await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You: second draft");
      stdin.write(CTRL_U);
      open();
      await until(() => stderr().includes("(interrupted)"));
      stdin.write("/exit" + ENTER);
      expect((await chatting).code).toBe(0);
    } finally {
      globalThis.fetch = original;
    }
  },
  TIMEOUT,
);

/** MESSAGE_ECHO, echoing an action by its tool. */
const ACTION_ECHO = MESSAGE_ECHO.replace("m.parts[0].text", "m.parts[0].text ?? m.parts[0].tool");

test(
  "Esc sends an action it took back again, under a new key and its by, and puts back only the lines",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const chatting = runChat(flowFile(ACTION_ECHO), io);
    const log = join(tmp, "run.jsonl");
    const sends = () =>
      records(log).filter(
        (record): record is PoolCommitRecord => record instanceof PoolCommitRecord && record.key === "__start__.messages",
      );
    await until(() => existsSync(log) && records(log).some((record) => record instanceof RunWaitingRecord));
    // A person's press, recorded while the prompt is up, then a line no take has read either.
    const by = { kind: "user", name: "Ada" } as const;
    const action = { role: "user", author: "Ada", parts: [{ type: "action", tool: "shell_type", summary: "Ada typed" }] };
    await send(log, "messages", action, { env: io.env, by, key: "press-1" });
    await send(log, "messages", { role: "user", parts: [{ type: "text", text: "later" }] }, { env: io.env });
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You:");
    stdin.write(ESCAPE);
    await until(() => stderr().includes("(withdrew 1 message; back in the prompt)"));
    await until(() => screen((io.stderrStream as FakeOutput).text).rows.at(-1) === "> You: later");
    // The press already happened: it is sent again, not put back.
    const again = sends().at(-1)!;
    expect(toHost(again.value!.value)).toEqual(action);
    expect(again.by).toEqual(by);
    expect(again.sendKey).not.toBeNull();
    expect(again.sendKey).not.toBe("press-1");
    stdin.write(ENTER);
    await until(() => stdout().includes("echo: "));
    stdin.write("/exit" + ENTER);
    expect((await chatting).code).toBe(0);
    expect(stdout()).toStartWith("echo: shell_type | later\n");
    expect(sends().map((record) => record.sendKey)).toEqual(["press-1", null, again.sendKey, null]);
  },
  TIMEOUT,
);

/** Each turn takes every line of `messages` and `queued`, and `reply`, steered by `messages`, answers them. */
const QUEUE_CHAT = `id: queue_chat
name: queue_chat
llm_config: {provider: xai, model: grok-4.3}
input:
  messages: !Inbox(str)
  queued: !Inbox(str)
defs:
  turn:
    input:
      closed: !bool
      said: !str
      messages: !Inbox(str)
      queued: !Inbox(str)
    nodes:
      heard:
        kind: call
        call: take
        input:
          from: ["\${input.messages}", "\${input.queued}"]
          take: all
      reply:
        kind: agent
        steer_inbox: \${input.messages}
        input: {got: "\${heard.output.events}"}
        prompt: "answer \${got}"
        output: !Optional(str)
    output:
      closed: \${heard.output.closed}
      said: '\${reply.output :- "-"}'
nodes:
  chat:
    kind: loop
    call: turn
    input:
      closed: false
      said: ""
      messages: \${input.messages}
      queued: \${input.queued}
    while: not closed
output: done
`;

/** A model whose n-th reply streams `reply `, then ends `reply n` once the test opens gate n; a cut ends it. */
class GatedReplies implements ChatModel {
  readonly provider = "xai";
  readonly model = "grok-4.3";
  readonly requests: ModelRequest[] = [];
  readonly #gates = Array.from({ length: 3 }, () => Promise.withResolvers<void>());
  open(n: number): void {
    this.#gates[n - 1]!.resolve();
  }
  stream(request: ModelRequest, options: { signal?: AbortSignal } = {}): EventStream {
    this.requests.push(request);
    const n = this.requests.length;
    const gate = this.#gates[n - 1]!.promise;
    const cut = new Promise((resolve) => options.signal?.addEventListener("abort", resolve, { once: true }));
    async function* events() {
      yield new TextDelta(0, "reply ");
      await Promise.race([gate, cut]);
      yield new TextDelta(0, `${n}`);
      yield new PartDone(0, new TextPart(`reply ${n}`));
      yield new Finish({ reason: "stop" });
    }
    return new EventStream(events());
  }
}

test(
  "Esc that lands after the next turn took a queued line appends nothing, and that turn answers it",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const log = join(tmp, "run.jsonl");
    const model = new GatedReplies();
    // Esc waits for the host's hold before it acts: the test lets it go once the next turn runs.
    const holding = Promise.withResolvers<void>();
    const news = { subscribe: () => () => {}, hold: () => holding.promise.then(() => []), release: async () => {} };
    stdin.write("hi" + ENTER);
    const options = { inbox: "messages" };
    const chatting = runChat(flowFile(QUEUE_CHAT), io, options, { models: serving(model), news, queue: "queued" });
    await until(() => model.requests.length === 1);
    await send(log, "queued", "second", { env: io.env });
    stdin.write(ESCAPE);
    // The press saw turn 1; the next turn takes the queued line before the Esc lands.
    await pastEscapeTimeout();
    model.open(1);
    await until(() => model.requests.length === 2);
    holding.resolve();
    await until(() => stdout().includes("reply 1"));
    model.open(2);
    await until(() => stdout().includes("reply 2") || stderr().includes("(interrupted)"));
    stdin.write("/exit" + ENTER);
    model.open(3);
    expect((await chatting).code).toBe(0);
    expect(stdout()).toBe("reply 1\nreply 2\nreply 3\n");
    expect(records(log).filter((record) => record instanceof InterruptedRecord)).toEqual([]);
    expect(stderr()).not.toContain(STOPPING);
    expect(model.requests[1]!.messages.at(-1)!.text()).toContain("second");
  },
  TIMEOUT,
);

test(
  "a Ctrl-C whose turn was over cuts nothing, so a second within 2 s interrupts the next turn instead of cancelling",
  async () => {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true, env: XAI });
    const log = join(tmp, "run.jsonl");
    const model = new GatedReplies();
    // The press waits for the host's hold before it acts: the test lets it go once the next turn runs.
    const holding = Promise.withResolvers<void>();
    const news = { subscribe: () => () => {}, hold: () => holding.promise.then(() => []), release: async () => {} };
    stdin.write("hi" + ENTER);
    const chatting = runChat(flowFile(QUEUE_CHAT), io, { inbox: "messages" }, { models: serving(model), news, queue: "queued" });
    await until(() => model.requests.length === 1);
    await send(log, "queued", "second", { env: io.env });
    stdin.write(CTRL_C);
    await until(() => stderr().includes(INTERRUPTING));
    model.open(1);
    await until(() => model.requests.length === 2);
    holding.resolve();
    // Time for the first press's interrupt to land, cutting nothing.
    await new Promise((resolve) => setTimeout(resolve, 300));
    stdin.write(CTRL_C);
    const cut = () => records(log).some((record) => record instanceof InterruptedRecord);
    await until(() => cut() || stderr().includes("chat cancelled"));
    // The reply honors the cut at its next chunk.
    model.open(2);
    await until(() => stderr().includes("(interrupted)") || stderr().includes("chat cancelled"));
    stdin.write("/exit" + ENTER);
    model.open(3);
    expect((await chatting).code).toBe(0);
    expect(stderr()).not.toContain("chat cancelled");
    expect(stderr().split(INTERRUPTING).length - 1).toBe(2);
    expect(stdout()).toBe("reply 1\nreply 3\n");
    const stops = records(log).filter((record) => record instanceof InterruptedRecord);
    expect(stops.map((record) => [...(record as InterruptedRecord).nodes])).toEqual([["chat#1/reply"]]);
  },
  TIMEOUT,
);

test("an inbox is drained while a take on it waits, unsettled", () => {
  const wait = (tool: string, inbox: string | readonly string[] | null, settled = false) => ({
    node: "chat/turn/heard",
    callId: "c1",
    tool,
    inbox,
    deadline: null,
    settled,
    held: false,
  });
  expect(inboxDrained([wait("take", "messages")], "messages")).toBe(true);
  expect(inboxDrained([wait("take", "messages", true)], "messages")).toBe(false);
  expect(inboxDrained([wait("take", "other")], "messages")).toBe(false);
  expect(inboxDrained([wait("take", ["messages", "queued"])], "messages")).toBe(true);
  expect(inboxDrained([wait("sleep", null)], "messages")).toBe(false);
  expect(inboxDrained([], "messages")).toBe(false);
});

test(
  "Esc at the framed prompt puts two pasted lines sent there back as tokens #1 and #2",
  async () => {
    const { io, stdin } = chatIo({ tty: true, env: XAI });
    const { scheduler, open } = heldScheduler();
    const output = io.stderrStream as FakeOutput;
    const view = new ChatView(output, io.env, scheduler);
    const rows = () => screen(output.text).rows;
    const lines = (count: number) => Array.from({ length: count }, (_, i) => `l${i}\r`).join("");
    const bodies: string[] = [];
    const original = globalThis.fetch;
    globalThis.fetch = (async (_: unknown, init?: { body?: unknown }) => {
      bodies.push(String(init?.body));
      return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
    }) as unknown as typeof fetch;
    try {
      const log = join(tmp, "run.jsonl");
      const chatting = inboxChat(
        flowFile(NAP_AGENT),
        { inputValues: [], engineTrace: false, log },
        { ...io, stdout: view.writer, stderr: view.writer },
        { scheduler, signals },
        { view },
      );
      stdin.write("hi" + ENTER);
      const waiting = (record: unknown) => record instanceof RunWaitingRecord;
      await until(() => existsSync(log) && records(log).filter(waiting).length === 2);
      // The prompt is back, empty, after the line it echoes.
      const empty = `│ >${" ".repeat(76)}│`;
      const back = (echo: string) =>
        rows().includes(echo) && rows().at(-3) === empty && !rows().join().includes("Thinking");
      // Sent at the prompt while the turn sleeps: nothing reads them before Esc.
      stdin.write(PASTE_START + lines(40) + PASTE_END + ENTER);
      await until(() => back("> [Pasted text #1 +40 lines]"));
      stdin.write(PASTE_START + lines(5) + PASTE_END + ENTER);
      await until(() => back("> [Pasted text #1 +5 lines]"));
      stdin.write(ESCAPE);
      await until(() => rows().includes("(withdrew 2 messages; back in the prompt)"));
      const box = "> [Pasted text #1 +40 lines] [Pasted text #2 +5 lines]";
      await until(() => rows().some((row) => row.includes(box)));
      stdin.write(ENTER);
      open();
      // The model reads the pasted text, not the tokens.
      await until(() => bodies.length === 1);
      expect(bodies[0]).toContain("l39");
      expect(bodies[0]).not.toContain("Pasted text");
      stdin.write(CTRL_U + "/exit" + ENTER);
      expect(await chatting).toBe(0);
    } finally {
      globalThis.fetch = original;
    }
  },
  TIMEOUT,
);

test(
  "the summary a fold writes is never printed",
  async () => {
    const path = writeSmallBudgetChat(tmp);
    const env = { XAI_API_KEY: "test-xai-key", YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY", YIAN_DEFAULT_MODEL: "grok-4.3" };
    const { io, stdin, stdout, stderr } = chatIo({ env });
    // Five turns of 51 characters (a 50-character line and the reply "7") pass 200 and keep 4,
    // so the closing turn folds once.
    stdin.write(`${["a", "b", "c", "d", "e"].map((c) => c.repeat(50)).join("\n")}\n/exit\n`);
    let calls = 0;
    const original = globalThis.fetch;
    globalThis.fetch = (async (input: Request | string | URL, init?: RequestInit) => {
      calls += 1;
      const body = input instanceof Request ? await input.text() : String(init?.body);
      const text = body.includes(SUMMARIZER_FIRST_LINE) ? "SUMMARY-TEXT" : "7";
      return new Response(stream(text), { headers: { "content-type": "text/event-stream" } });
    }) as unknown as typeof fetch;
    try {
      const { code, log } = await runChat(path, io);
      expect([code, stderr()]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stdout()).toBe("7\n".repeat(5));
      expect(stdout()).not.toContain("SUMMARY-TEXT");
      expect(stderr()).not.toContain("SUMMARY-TEXT");
      expect(calls).toBe(6);
      expect(inspectRun(log).status).toBe("succeeded");
    } finally {
      globalThis.fetch = original;
    }
  },
  TIMEOUT,
);

describe("a chat in its own process, signalled", () => {
  const SRC = fileURLToPath(new URL("../../src/cli/", import.meta.url));

  /**
   * Start a chat on `flow` with its log at `log` in a child on a piped stdin, as the command line
   * runs it (`yian run` hands a chat over only on a terminal), collecting its streams.
   */
  function spawnChat(flow: string, log: string) {
    const script = join(tmp, "chat-entry.ts");
    writeFileSync(
      script,
      `import { inboxChat } from ${JSON.stringify(join(SRC, "inbox_chat.ts"))};\n` +
        `import { flush, processIo } from ${JSON.stringify(join(SRC, "utils.ts"))};\n` +
        "const [flow, log] = process.argv.slice(2);\n" +
        "const io = processIo();\n" +
        "const code = await inboxChat(flow!, { inputValues: [], engineTrace: false, log }, io);\n" +
        "await flush(io);\n" +
        "process.exit(code);\n",
    );
    const runtime = process.versions.bun !== undefined ? ["--no-install", "--no-env-file"] : [];
    const child = spawn(process.execPath, [...runtime, script, flow, log], {
      cwd: tmp,
      env: { HOME: tmp, PATH: process.env.PATH ?? "" },
    });
    const streams = { out: "", err: "" };
    child.stdout.setEncoding("utf8").on("data", (text: string) => (streams.out += text));
    child.stderr.setEncoding("utf8").on("data", (text: string) => (streams.err += text));
    const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve) => {
      child.on("close", (code, signal) => resolve({ code, signal }));
    });
    return { child, streams, closed };
  }

  /** Resolve once `check` holds, or fail after five seconds. */
  async function soon(check: () => boolean, what: string): Promise<void> {
    for (let i = 0; i < 250 && !check(); i++) await new Promise((resolve) => setTimeout(resolve, 20));
    if (!check()) throw new Error(`timed out waiting for ${what}`);
  }

  test(
    "SIGINT at the prompt cancels the run: exit 130",
    async () => {
      const log = join(tmp, "signalled.jsonl");
      const { child, streams, closed } = spawnChat(flowFile(ECHO), log);
      try {
        child.stdin.write("hi\n");
        await soon(() => streams.out.includes("echo: hi"), "the reply");
        // The prompt comes back once the turn is over: the chat is idle.
        await soon(() => streams.err.split("You:").length - 1 >= 2, "the next prompt");
        child.kill("SIGINT");
        expect(await closed).toEqual({ code: 130, signal: null });
        expect(streams.err).not.toContain("Ctrl-C again");
        expect(streams.err).toContain("chat cancelled");
        expect(records(log).at(-1)).toBeInstanceOf(RunCancelledRecord);
      } finally {
        child.kill("SIGKILL"); // a no-op once it has exited
      }
    },
    30_000,
  );

  test(
    "SIGTERM at the prompt ends the chat and leaves the run waiting: exit 130",
    async () => {
      const log = join(tmp, "terminated.jsonl");
      const { child, streams, closed } = spawnChat(flowFile(ECHO), log);
      try {
        // The prompt is drawn on stderr once the run waits.
        await soon(() => streams.err.includes("You:"), "the prompt");
        child.kill("SIGTERM");
        expect(await closed).toEqual({ code: 130, signal: null });
        expect(streams.err).toContain(`chat stopped; the run is in ${log}`);
        expect(inspectRun(log).status).toBe("waiting");
      } finally {
        child.kill("SIGKILL");
      }
    },
    30_000,
  );
});

describe("yian chat's skills", () => {
  // Restores the cwd and `fetch` even when a test times out, before the outer `afterEach` removes `tmp`.
  let restore: (() => void) | null = null;
  afterEach(() => {
    restore?.();
    restore = null;
  });

  /** A chat whose `reply` agent grants `code-review`. */
  const SKILLED = turnFlow(`      reply:
        kind: agent
        input:
          events: \${heard.output.events}
        skills: [code-review]
        output: !str
        prompt: "Reply to: \${events}"
`);

  /** Write a skill `name` under `root`, or a broken one when `description` is null. */
  function skill(root: string, name: string, description: string | null): void {
    mkdirSync(join(root, name), { recursive: true });
    const text = description === null ? "no frontmatter\n" : `---\ndescription: ${description}\n---\nBody.\n`;
    writeFileSync(join(root, name, "SKILL.md"), text);
  }

  /** Chat on `flow` from `project` with `lines` typed and a model answering "7"; also return each system prompt. */
  async function chatIn(project: string, flow: string, lines: string) {
    const { io, stdin, stdout, stderr } = chatIo({ env: { ...XAI, HOME: join(tmp, "home") } });
    stdin.write(lines);
    const systems: string[] = [];
    const original = globalThis.fetch;
    const before = process.cwd();
    globalThis.fetch = (async (input: Request | string | URL, init?: RequestInit) => {
      const body = JSON.parse(input instanceof Request ? await input.text() : String(init?.body)) as {
        messages: { role: string; content: unknown }[];
      };
      const system = body.messages.find((message) => message.role === "system");
      systems.push(typeof system?.content === "string" ? system.content : JSON.stringify(system?.content));
      return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
    }) as unknown as typeof fetch;
    process.chdir(project);
    restore = () => {
      process.chdir(before);
      globalThis.fetch = original;
    };
    const { code, log } = await runChat(flow, io);
    return { code, log, stdout: stdout(), stderr: stderr(), systems };
  }

  test(
    "a flow that grants skills reads the user and project skill folders once, as yian run does",
    async () => {
      const project = realpathSync(tmp);
      mkdirSync(join(project, ".git"));
      skill(join(project, ".claude", "skills"), "code-review", "Project review.");
      skill(join(project, ".claude", "skills"), "broken", null);
      skill(join(tmp, "home", ".claude", "skills"), "code-review", "Personal review.");
      const { code, log, stdout, stderr, systems } = await chatIn(project, flowFile(SKILLED), "hi\nthere\n/exit\n");
      expect([code, stderr]).toEqual([0, expect.stringContaining("session ended")]);
      expect(stdout).toBe("7\n7\n7\n");
      expect(stderr.split("warning: skipped skill: ").length - 1).toBe(1);
      expect(stderr).toContain("broken");
      expect(systems.length).toBe(3);
      for (const system of systems) expect(system).toEndWith("- code-review: Personal review.");
      expect(inspectRun(log).status).toBe("succeeded");
    },
    TIMEOUT,
  );

  test(
    "a flow that grants a skill no folder has fails before it starts",
    async () => {
      mkdirSync(join(tmp, ".git"));
      const { code, log, stderr } = await chatIn(realpathSync(tmp), flowFile(SKILLED), "/exit\n");
      expect(code).toBe(1);
      expect(stderr).toContain("grants skills not supplied to this run");
      expect(existsSync(log)).toBe(false);
    },
    TIMEOUT,
  );

  test(
    "a flow without grants reads no skill folders",
    async () => {
      const project = realpathSync(tmp);
      mkdirSync(join(project, ".git"));
      skill(join(project, ".claude", "skills"), "broken", null);
      const flow = flowFile(SKILLED.replace("        skills: [code-review]\n", ""));
      const { code, stdout, stderr } = await chatIn(project, flow, "hi\n/exit\n");
      expect([code, stdout]).toEqual([0, "7\n7\n"]);
      expect(stderr).not.toContain("skipped skill");
    },
    TIMEOUT,
  );
});

describe("the inbox chat's resume (yian run --resume on a terminal)", () => {
  /** `inboxChat` resuming `log` with the virtual clock and the test's signals. */
  function resumeChat(log: string, io: CliIo, options: Partial<InboxChatOptions> = {}, host: InboxChatHost = {}) {
    return inboxChat(
      undefined,
      { inputValues: [], engineTrace: false, resume: log, ...options },
      io,
      { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals },
      host,
    );
  }

  /** A `hold` tool that answers at once, for the resumed side of a `HOLD` chat. */
  const instantHold = {
    hold: new FunctionTool({
      name: "hold",
      description: "answers at once",
      parametersJsonSchema: { type: "object", properties: { events: { type: "array", items: { type: "string" } } } },
      execute: async () => "released",
    }),
  };

  test(
    "a chat stopped mid-reply continues: the cut reply prints, then lines go on as usual",
    async () => {
      const { started, tools } = holdTool();
      const first = chatIo();
      first.stdin.write("hi\n");
      const chatting = runChat(flowFile(HOLD), first.io, {}, { tools });
      await started;
      signals.emit("SIGTERM");
      const { code, log } = await chatting;
      expect(code).toBe(130);
      expect(first.stderr()).toContain(
        `chat stopped; the run is in ${log}\ncontinue with: yian run --resume ${log}\n`,
      );

      const second = chatIo();
      second.stdin.write("again\n/exit\n");
      expect(await resumeChat(log, second.io, {}, { tools: instantHold })).toBe(0);
      // The stopped turn's reply, then one per line; the closing turn replies too.
      expect(second.stdout()).toBe("released\nreleased\nreleased\n");
      expect(second.stderr()).toContain(`Run log: ${log}`);
      expect(second.stderr()).toContain("session ended");
      expect(inspectRun(log).status).toBe("succeeded");
    },
    TIMEOUT,
  );

  test(
    "a chat stopped at the prompt continues with no reply printed twice",
    async () => {
      const first = chatIo();
      first.stdin.write("hi\n");
      const chatting = runChat(flowFile(ECHO), first.io);
      await until(() => first.stdout().includes("echo: hi"));
      await until(() => (first.io.stderrStream as FakeOutput).text.split("You:").length - 1 >= 2);
      signals.emit("SIGTERM");
      const { code, log } = await chatting;
      expect(code).toBe(130);

      const second = chatIo();
      second.stdin.write("there\n/exit\n");
      expect(await resumeChat(log, second.io)).toBe(0);
      expect(second.stdout()).toBe("echo: there\necho: \n");
      expect(inspectRun(log).status).toBe("succeeded");
    },
    TIMEOUT,
  );

  test(
    "a resumed chat whose inbox was closed shows no prompt and waits only for deadlines",
    async () => {
      const { scheduler } = heldScheduler();
      const first = chatIo();
      first.stdin.write("hi\n/exit\n");
      const chatting = runChat(flowFile(NAP), first.io, {}, { scheduler });
      const log = join(tmp, "run.jsonl");
      await until(
        () =>
          existsSync(log) &&
          records(log).some((record) => record instanceof InboxClosedRecord) &&
          records(log).at(-1) instanceof RunWaitingRecord,
      );
      signals.emit("SIGTERM");
      expect((await chatting).code).toBe(130);

      const second = chatIo();
      expect(await resumeChat(log, second.io)).toBe(0);
      expect(second.stdout()).toBe("echo: hi\necho: \n");
      expect(second.stderr()).toContain("session ended");
      expect((second.io.stderrStream as FakeOutput).text).not.toContain("You:");
    },
    TIMEOUT,
  );

  test(
    "the printed command quotes the log path and names the inbox when the flow has several",
    async () => {
      const flow = flowFile(`id: two
name: two
input:
  messages: !Inbox(str)
  other: !Inbox(str)
nodes:
  heard:
    kind: call
    call: take
    input:
      from: \${input.messages}
  side:
    kind: call
    call: take
    input:
      from: \${input.other}
  reply:
    kind: code
    input:
      events: \${heard.output.events}
    output: !str
    code: |
      return "echo: " + inputs["events"].join(" | ");
output: \${reply.output}
`);
      mkdirSync(join(tmp, "my runs"));
      const log = join(tmp, "my runs", "run.jsonl");
      const first = chatIo();
      const chatting = runChat(flow, first.io, { inbox: "messages", log });
      await until(() => existsSync(log) && records(log).at(-1) instanceof RunWaitingRecord);
      signals.emit("SIGTERM");
      expect((await chatting).code).toBe(130);
      expect(first.stderr()).toContain(`continue with: yian run --resume '${log}' --inbox messages\n`);

      const second = chatIo();
      second.stdin.write("hi\n/exit\n");
      expect(await resumeChat(log, second.io, { inbox: "messages" })).toBe(0);
      expect(second.stdout()).toBe("echo: hi\n");
    },
    TIMEOUT,
  );

  test(
    "a finished run is refused and nothing is appended",
    async () => {
      const first = chatIo();
      first.stdin.write("/exit\n");
      const { code, log } = await runChat(flowFile(ECHO), first.io);
      expect(code).toBe(0);
      const before = records(log).length;

      const second = chatIo();
      expect(await resumeChat(log, second.io)).toBe(1);
      expect(second.stderr()).toContain(`chat failed: the run in ${log} has already ended (succeeded)`);
      expect(records(log).length).toBe(before);
    },
    TIMEOUT,
  );

  test(
    "a log cut inside its run start is refused with what to do, and nothing is appended",
    async () => {
      const first = chatIo();
      first.stdin.write("/exit\n");
      const { code, log } = await runChat(flowFile(ECHO), first.io);
      expect(code).toBe(0);
      // `run_started` and two of the system values' commits.
      writeFileSync(log, `${readFileSync(log, "utf8").split("\n").slice(0, 3).join("\n")}\n`);
      const before = readFileSync(log, "utf8");

      const second = chatIo();
      expect(await resumeChat(log, second.io)).toBe(1);
      expect(second.stderr()).toContain(
        `chat failed: the run in ${log} ended inside its run start, before its inputs were recorded; ` +
          "delete its log and start a new chat",
      );
      expect(readFileSync(log, "utf8")).toBe(before);
    },
    TIMEOUT,
  );

  test(
    "the recorded keys are checked before the run moves; with them the queued line gets its reply first",
    async () => {
      const first = chatIo({ env: XAI });
      const chatting = runChat(EXAMPLE_CHAT, first.io);
      const log = join(tmp, "run.jsonl");
      await until(() => existsSync(log) && records(log).at(-1) instanceof RunWaitingRecord);
      signals.emit("SIGTERM");
      expect((await chatting).code).toBe(130);

      const { XAI_API_KEY: _, ...keyless } = XAI;
      const second = chatIo({ env: keyless });
      second.stdin.write("hi\n");
      expect(await resumeChat(log, second.io)).toBe(1);
      expect(second.stderr()).toContain("$XAI_API_KEY is not set; set it and resume again");

      let calls = 0;
      const original = globalThis.fetch;
      globalThis.fetch = (async () => {
        calls += 1;
        return new Response(SEVEN, { headers: { "content-type": "text/event-stream" } });
      }) as unknown as typeof fetch;
      try {
        const third = chatIo({ env: XAI });
        third.stdin.write("/exit\n");
        expect(await resumeChat(log, third.io)).toBe(0);
        // "hi" was sent before the refused move; it is answered before the prompt shows.
        expect(third.stdout()).toBe("7\n");
        expect(calls).toBe(1);
        expect(inspectRun(log).status).toBe("succeeded");
      } finally {
        globalThis.fetch = original;
      }
    },
    TIMEOUT,
  );

  test(
    "yian run --resume on a terminal chats only with no FLOW or fresh flags, which stay run's usage errors",
    async () => {
      const first = chatIo();
      first.stdin.write("/exit\n");
      const { log } = await runChat(flowFile(ECHO), first.io);
      /** Run `yian run <args>` through `main` on a terminal whose stdin has ended. */
      const cli = async (args: readonly string[]) => {
        const { io, stdin, stderr } = chatIo({ tty: true });
        stdin.end();
        return { code: await main(["run", ...args], io), stderr: stderr() };
      };
      const withFlow = await cli([flowFile(ECHO, "other.yaml"), "--resume", log]);
      expect([withFlow.code, withFlow.stderr]).toEqual([2, expect.stringContaining("leave out <flow>")]);
      const fresh = await cli(["--resume", log, "-i", "x=1", "--model", "m", "--log", join(tmp, "new.jsonl")]);
      expect(fresh.code).toBe(2);
      expect(fresh.stderr).toContain("--resume cannot be combined with --input, --model, --log");
    },
    TIMEOUT,
  );
});

describe("news a host sends to the chat's inbox", () => {
  /** Each turn takes every message and replies through the `echo` tool, once that returns. */
  const NEWS_CHAT = `id: news_chat
name: news_chat
input:
  messages: !Inbox(Message)
defs:
  turn:
    input:
      closed: !bool
      said: !str
      messages: !Inbox(Message)
    nodes:
      heard:
        kind: call
        call: take
        input:
          from: \${input.messages}
          take: all
      reply:
        kind: call
        call: echo
        input:
          events: \${heard.output.events}
        output: !str
    output:
      closed: \${heard.output.closed}
      said: \${reply.output}
nodes:
  chat:
    kind: loop
    call: turn
    input:
      closed: false
      said: ""
      messages: \${input.messages}
    while: not closed
output: done
`;
  /** Who the typed lines are from. */
  const PERSON = { kind: "user", name: "the user" } as const;
  const WAITING = (text: string) => `(waiting for your next message: ${text})\n`;

  /**
   * The `echo` tool: it says each message it got (`author: text`); the call numbered `held` (from
   * 1) waits until `open`. `started` settles when that call begins.
   */
  function echoTool(held: number | null = null) {
    const { promise: started, resolve: start } = Promise.withResolvers<void>();
    const { promise: gate, resolve: open } = Promise.withResolvers<void>();
    let calls = 0;
    const echo = new FunctionTool({
      name: "echo",
      description: "echoes the messages",
      parametersJsonSchema: { type: "object", properties: { events: { type: "array" } } },
      execute: async (args: { events?: { author?: string; parts: { text: string }[] }[] }) => {
        calls += 1;
        if (calls === held) {
          start();
          await gate;
        }
        const said = (args.events ?? []).map((m) => `${m.author === undefined ? "" : `${m.author}: `}${m.parts[0]!.text}`);
        return `echo: ${said.join(" | ")}`;
      },
    });
    return { echo, started, open };
  }

  /**
   * A chat on NEWS_CHAT over a fake TTY, its lines from PERSON, with the `echo` tool (its call
   * `held` held), `step` for the turns after the first, and a host's news (`hostNews`), each a
   * message signed `flow r1`.
   */
  function newsChat({ held = null as number | null, step = advance } = {}) {
    const { io, stdin, stdout, stderr } = chatIo({ tty: true });
    const log = join(tmp, "run.jsonl");
    const host = hostNews(log, (text) => ({ role: "user", author: "flow r1", parts: [{ type: "text", text }] }));
    let interrupts = 0;
    const { echo, started, open } = echoTool(held);
    const done = runChat(flowFile(NEWS_CHAT), io, {}, {
      advance: step,
      tools: { echo },
      by: PERSON,
      onInterrupt: () => void (interrupts += 1),
      news: host.news,
    });
    const lastRow = () => screen((io.stderrStream as FakeOutput).text).rows.at(-1);
    const { report, counts, hooks } = host;
    return { stdin, done, log, report, counts, hooks, started, open, lastRow, stdout, stderr, interrupts: () => interrupts };
  }

  /** The senders of the sends `log`'s withdraws took back, in order. */
  const withdrawnBy = (log: string) =>
    records(log).flatMap((record) => (record instanceof InboxWithdrawnRecord ? [record.by] : []));

  test(
    "news at the prompt takes it down and moves the run in a turn of its own; the draft comes back",
    async () => {
      const c = newsChat();
      await until(() => c.lastRow() === "> You:");
      c.stdin.write("draft");
      await until(() => c.lastRow() === "> You: draft");
      await c.report("run r1 was cancelled");
      await until(() => c.stdout().includes("echo: flow r1: run r1 was cancelled\n"));
      await until(() => c.lastRow() === "> You: draft");
      c.stdin.write(ENTER);
      await until(() => c.stdout().includes("echo: draft\n"));
      c.stdin.write("/exit" + ENTER);
      const { code, log } = await c.done;
      expect(code).toBe(0);
      expect(c.stdout()).toBe("echo: flow r1: run r1 was cancelled\necho: draft\necho: \n");
      // The typed lines are the person's.
      const lines = records(log).filter((record) => record instanceof PoolCommitRecord && record.key === "__start__.messages");
      expect(lines.map((record) => (record as PoolCommitRecord).by)).toEqual([REPORTER, PERSON]);
    },
    TIMEOUT,
  );

  test(
    "news sent after the engine's loop ended has the run advanced again in the same turn",
    async () => {
      let moves = 0;
      let report: ((text: string) => Promise<void>) | null = null;
      const c = newsChat({
        step: async (options) => {
          const result = await advance(options);
          // Once the loop has ended but before the turn does: the send is appended offline.
          if (++moves === 1) await report!("run r1 was cancelled");
          return result;
        },
      });
      report = c.report;
      c.stdin.write("hi" + ENTER);
      await until(() => c.stdout().includes("run r1"));
      expect(moves).toBe(2);
      c.stdin.write("/exit" + ENTER);
      expect((await c.done).code).toBe(0);
      expect(c.stdout()).toBe("echo: hi\necho: flow r1: run r1 was cancelled\necho: \n");
      expect(moves).toBe(3);
    },
    TIMEOUT,
  );

  test(
    "Esc mid-turn holds the news before the interrupt: what the inbox held and what comes wait for the next line, sent first",
    async () => {
      const c = newsChat({ held: 1 });
      c.stdin.write("hi" + ENTER);
      await c.started;
      // Unread in the inbox as the user presses Esc, beside a line of theirs.
      await c.report("run r1 was cancelled");
      await send(c.log, "messages", { role: "user", parts: [{ type: "text", text: "second" }] }, { env: NO_ENV, by: PERSON });
      c.stdin.write(ESCAPE);
      await until(() => c.stderr().includes("(withdrew 1 message; back in the prompt)"));
      expect([c.interrupts(), c.counts.holds]).toEqual([1, 1]);
      // Comes once the hold is taken.
      await c.report("run r2 was cancelled");
      c.open();
      await until(() => c.lastRow() === "> You: second");
      expect(c.stderr()).toContain(WAITING("run r1 was cancelled"));
      expect(c.stderr()).toContain(WAITING("run r2 was cancelled"));
      // The interrupted turn's loop read none of it.
      expect(c.stdout()).toBe("echo: hi\n");
      c.stdin.write(ENTER);
      await until(() => c.stdout().includes("second"));
      c.stdin.write("/exit" + ENTER);
      const { code, log } = await c.done;
      expect(code).toBe(0);
      expect(c.counts.releases).toBe(1);
      expect(c.stdout()).toBe(
        "echo: hi\necho: flow r1: run r1 was cancelled | flow r1: run r2 was cancelled | second\necho: \n",
      );
      expect(withdrawnBy(log).sort((a, b) => a!.kind.localeCompare(b!.kind))).toEqual([REPORTER, PERSON]);
    },
    TIMEOUT,
  );

  test(
    "after Esc at the prompt, news waits for the next line: each is announced above the prompt, the draft kept",
    async () => {
      const c = newsChat();
      await until(() => c.lastRow() === "> You:");
      c.stdin.write(ESCAPE);
      await pastEscapeTimeout();
      c.stdin.write("draft");
      await until(() => c.lastRow() === "> You: draft");
      await c.report("run r1 was cancelled");
      await until(() => c.stderr().includes(WAITING("run r1 was cancelled")));
      await until(() => c.lastRow() === "> You: draft");
      await c.report("run r2 was cancelled");
      await until(() => c.stderr().includes(WAITING("run r2 was cancelled")));
      expect(c.stderr().split("waiting for your next message").length).toBe(3);
      expect(c.stdout()).toBe("");
      await until(() => c.lastRow() === "> You: draft");
      c.stdin.write(ENTER);
      await until(() => c.stdout().includes("draft"));
      c.stdin.write("/exit" + ENTER);
      expect((await c.done).code).toBe(0);
      expect(c.stdout()).toBe("echo: flow r1: run r1 was cancelled | flow r1: run r2 was cancelled | draft\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "Ctrl-C during a turn calls onInterrupt and holds the news for the next line",
    async () => {
      const c = newsChat({ held: 1 });
      c.stdin.write("hi" + ENTER);
      await c.started;
      signals.emit("SIGINT");
      expect(c.interrupts()).toBe(1);
      await until(() => c.counts.holds === 1);
      await c.report("run r1 was cancelled");
      c.open();
      await until(() => c.stderr().includes(WAITING("run r1 was cancelled")));
      c.stdin.write("next" + ENTER);
      await until(() => c.stdout().includes("next"));
      c.stdin.write("/exit" + ENTER);
      expect((await c.done).code).toBe(0);
      expect(c.stdout()).toBe("echo: hi\necho: flow r1: run r1 was cancelled | next\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "/exit keeps the hold for good: what was held is printed as not sent and never read",
    async () => {
      const c = newsChat();
      await until(() => c.lastRow() === "> You:");
      c.stdin.write(ESCAPE);
      await pastEscapeTimeout();
      await c.report("run r1 was cancelled");
      await until(() => c.stderr().includes(WAITING("run r1 was cancelled")));
      c.stdin.write("/exit" + ENTER);
      const { code } = await c.done;
      expect(code).toBe(0);
      expect(c.stderr()).toContain("(not sent: run r1 was cancelled)\n");
      expect(c.stdout()).toBe("echo: \n");
      expect(c.counts.releases).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "news held as the hold is let go isn't said to wait: the line's turn reads it",
    async () => {
      const c = newsChat({ held: 1 });
      c.stdin.write("hi" + ENTER);
      await c.started;
      await c.report("run r1 said a");
      c.stdin.write(ESCAPE);
      await until(() => c.counts.holds === 1);
      c.open();
      await until(() => c.stderr().includes(WAITING("run r1 said a")));
      await until(() => c.lastRow() === "> You:");
      // The child settles again while the release sends the first back, the host still holding.
      c.hooks.duringRelease = () => c.report("run r1 said b");
      c.stdin.write("next" + ENTER);
      await until(() => c.stdout().includes("next"));
      c.stdin.write("/exit" + ENTER);
      expect((await c.done).code).toBe(0);
      expect(c.stdout()).toContain("flow r1: run r1 said a | flow r1: run r1 said b | next\n");
      expect(c.stderr()).not.toContain("run r1 said b");
    },
    TIMEOUT,
  );

  test(
    "a report taken back and its run's news held after it are each said to wait, and each printed as not sent",
    async () => {
      const c = newsChat({ held: 1 });
      c.stdin.write("hi" + ENTER);
      await c.started;
      await c.report("run r1 asks which region");
      c.stdin.write(ESCAPE);
      await until(() => c.counts.holds === 1);
      await c.report("run r1 said b");
      c.open();
      await until(() => c.stderr().includes(WAITING("run r1 asks which region")));
      await until(() => c.stderr().includes(WAITING("run r1 said b")));
      c.stdin.write("/exit" + ENTER);
      expect((await c.done).code).toBe(0);
      expect(c.stderr()).toContain("(not sent: run r1 asks which region)\n");
      expect(c.stderr()).toContain("(not sent: run r1 said b)\n");
      expect(c.stdout()).toBe("echo: hi\necho: \n");
    },
    TIMEOUT,
  );

  test(
    "each hold is paired with one release: an Esc while a box line still lets the last hold go waits for it",
    async () => {
      const { io, stdin } = chatIo({ tty: true });
      const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
      const view = new ChatView(io.stderrStream as FakeOutput, io.env, scheduler);
      // A host whose holds are taken only when the test lets each go, as the driver's are once a
      // report being sent lands.
      const host = { outstanding: 0, asked: [] as (() => void)[] };
      const news: NonNullable<InboxChatHost["news"]> = {
        subscribe: () => () => {},
        hold: async () => {
          await new Promise<void>((resolve) => host.asked.push(resolve));
          host.outstanding += 1;
          return [];
        },
        release: async () => void (host.outstanding -= 1),
      };
      const { echo, started, open } = echoTool(1);
      release = open;
      stdin.write("hi" + ENTER);
      const chatting = inboxChat(
        flowFile(NEWS_CHAT),
        { inputValues: [], engineTrace: false, log: join(tmp, "run.jsonl") },
        { ...io, stdout: view.writer, stderr: view.writer },
        { scheduler, signals, advance },
        { view, tools: { echo }, by: PERSON, news },
      );
      await started;
      signals.emit("SIGINT");
      await until(() => host.asked.length === 1);
      // A line from the box lets the hold go once it is taken; Esc takes the next after that.
      stdin.write("line" + ENTER);
      await new Promise((resolve) => setTimeout(resolve, 50));
      stdin.write(ESCAPE);
      await pastEscapeTimeout();
      expect(host.asked).toHaveLength(1);
      host.asked.shift()!();
      await until(() => host.asked.length === 1);
      host.asked.shift()!();
      open();
      const rows = () => screen((io.stderrStream as FakeOutput).text).rows;
      await until(() => !rows().some((row) => row.includes("Thinking")));
      // The draft Esc put back goes, and the next line lets the second hold go.
      stdin.write(CTRL_U + "again" + ENTER);
      await until(() => host.outstanding === 0);
      await until(() => !rows().some((row) => row.includes("Thinking")));
      expect(host.asked).toHaveLength(0);
      // /exit takes a hold for good.
      stdin.write(CTRL_U + "/exit" + ENTER);
      await until(() => host.asked.length === 1);
      host.asked.shift()!();
      expect(await chatting).toBe(0);
      expect(host.outstanding).toBe(1);
    },
    TIMEOUT,
  );

  test(
    "news that comes while the chat closes is printed as not sent, before the session ends",
    async () => {
      let closing = false;
      let report: ((text: string) => Promise<void>) | null = null;
      const c = newsChat({
        step: async (options) => {
          // A run ends during the turn that reads the close.
          if (closing) await report!("run r1 succeeded");
          return advance(options);
        },
      });
      report = c.report;
      await until(() => c.lastRow() === "> You:");
      closing = true;
      c.stdin.write("/exit" + ENTER);
      const { code } = await c.done;
      expect(code).toBe(0);
      expect(c.stderr()).toContain("(not sent: run r1 succeeded)\nsession ended\n");
      expect(c.stdout()).toBe("echo: \n");
    },
    TIMEOUT,
  );

  test(
    "/exit with no hold takes it, and prints the news the inbox held unread as not sent",
    async () => {
      const c = newsChat();
      await until(() => c.lastRow() === "> You:");
      const message = { role: "user", author: "flow r1", parts: [{ type: "text", text: "run r1 was cancelled" }] };
      // Unread, as a send another process made while the prompt was up would be.
      await send(c.log, "messages", message, { env: NO_ENV, by: REPORTER });
      c.stdin.write("/exit" + ENTER);
      const { code } = await c.done;
      expect(code).toBe(0);
      expect(c.counts.holds).toBe(1);
      expect(c.stderr()).toContain("(not sent: run r1 was cancelled)\n");
      expect(c.stdout()).toBe("echo: \n");
    },
    TIMEOUT,
  );
});

describe("a chat that closes while a token is refreshed", () => {
  const WAITING = "Waiting for a token's refresh, so the new token is saved; it can take up to a minute after the last one goes out\n";
  /** Once a line comes, an agent answers it while the flow asks the user a question. */
  const ASK_BESIDE_REPLY = `id: beside
name: beside
llm_config: {provider: xai, model: grok-4.3}
input:
  messages: !Inbox(str)
nodes:
  heard: {kind: call, call: take, input: {from: "\${input.messages}"}}
  sure: {kind: call, call: ask, depends_on: [heard], input: {prompt: "Sure?"}, output: !str}
  reply: {kind: agent, depends_on: [heard], prompt: hi, output: !str}
output: \${sure.output}
`;

  /**
   * A chat on a terminal as the command's entry runs it, over a held refresh guard: `second` passes a second of the
   * guard's, `answer` ends the refresh that the chat's first model call sends and waits for, whatever stops the call.
   * `byEntry` is what the guard printed itself.
   */
  function refreshingChat(framed = false, flow = QUEUE_CHAT) {
    const { io, stdin, stderr } = chatIo({ tty: true, env: XAI });
    const sleeps: (() => void)[] = [];
    const sleep = (_ms: number, signal?: AbortSignal) =>
      new Promise<void>((resolve, reject) => {
        signal!.addEventListener("abort", () => reject(signal!.reason), { once: true });
        sleeps.push(resolve);
      });
    const byEntry: string[] = [];
    const entry = holdForRefresh({
      target: signals,
      end: () => {},
      say: (line) => void byEntry.push(line),
      scheduler: { now: () => 0, sleep },
    });
    const [asked, answered] = [Promise.withResolvers<void>(), Promise.withResolvers<void>()];
    const replies = new ScriptedModel([textReply("hello"), textReply("bye")], { provider: "xai", model: "grok-4.3" });
    const model: ChatModel = {
      provider: "xai",
      model: "grok-4.3",
      stream(request, options) {
        async function* events() {
          if (replies.requests.length === 0) {
            const saved = refreshSent();
            asked.resolve();
            await answered.promise;
            saved();
          }
          yield* replies.stream(request, options);
        }
        return new EventStream(events());
      },
    };
    const view = framed ? new ChatView(io.stderrStream as FakeOutput, io.env, virtualScheduler(0)) : null;
    const drawn = view === null ? io : { ...io, stdout: view.writer, stderr: view.writer };
    const log = join(tmp, "run.jsonl");
    const chatting = inboxChat(
      flowFile(flow),
      { inputValues: [], engineTrace: false, log, inbox: "messages" },
      { ...drawn, refreshWait: entry.refreshWait },
      { scheduler: virtualScheduler(Date.parse("2026-01-01T00:00:00Z")), signals, models: serving(model) },
      { view, queue: flow === QUEUE_CHAT ? "queued" : null },
    ).finally(entry.off);
    const shown = () => screen((io.stderrStream as FakeOutput).text).rows.join("\n");
    const seen = () => (framed ? shown() : stderr());
    const turn = async () => {
      for (let i = 0; i < 5; i++) await new Promise((resolve) => setTimeout(resolve, 10));
    };
    const second = async () => {
      await turn();
      for (const resolve of sleeps.splice(0)) resolve();
      await turn();
    };
    return { stdin, chatting, seen, shown, second, turn, asked: asked.promise, answer: answered.resolve, byEntry };
  }
  type Chat = ReturnType<typeof refreshingChat>;
  const twoPresses = async ({ stdin, turn }: Chat) => {
    stdin.write(CTRL_C);
    await turn();
    stdin.write(CTRL_C);
  };

  test.each<[string, boolean, (chat: Chat) => unknown, number]>([
    ["two Ctrl-C in yian run's chat", false, twoPresses, 130],
    ["SIGTERM in yian run's chat", false, () => signals.emit("SIGTERM"), 130],
    ["two Ctrl-C in yian chat", true, twoPresses, 130],
    ["/exit in yian chat's box", true, ({ stdin }) => stdin.write("/exit" + ENTER), 0],
    ["SIGHUP in yian chat", true, () => signals.emit("SIGHUP"), 130],
  ])(
    "%s during a turn: a second later it says what it waits for, once, among its own notes",
    async (_, framed, leave, code) => {
      const chat = refreshingChat(framed);
      const { stdin, chatting, seen, second, asked, answer, byEntry } = chat;
      stdin.write("hi" + ENTER);
      await asked;
      await leave(chat);
      await chat.turn();
      expect(seen()).not.toContain("Waiting for");
      await second();
      await second();
      expect(seen().split("Waiting for a token's refresh")).toHaveLength(2);
      answer();
      expect(await chatting, seen()).toBe(code);
      expect(byEntry).toEqual([]);
      if (!framed) expect(seen()).toContain(WAITING);
    },
    TIMEOUT,
  );

  test(
    "Ctrl-C at a flow's question, while an agent beside it refreshes the token: it says what it waits for",
    async () => {
      const { stdin, chatting, seen, shown, second, asked, answer } = refreshingChat(false, ASK_BESIDE_REPLY);
      stdin.write("hi" + ENTER);
      await asked;
      await until(() => shown().includes("Sure?"));
      stdin.write(CTRL_C);
      await second();
      expect(seen().split(WAITING)).toHaveLength(2);
      answer();
      expect(await chatting).toBe(130);
    },
    TIMEOUT,
  );

  test(
    "one Ctrl-C only interrupts the reply: nothing is said of the refresh",
    async () => {
      const { stdin, chatting, seen, second, turn, asked, answer } = refreshingChat();
      stdin.write("hi" + ENTER);
      await asked;
      stdin.write(CTRL_C);
      await turn();
      await second();
      expect(seen()).toContain(INTERRUPTING);
      expect(seen()).not.toContain("Waiting for");
      answer();
      await until(() => seen().includes("(interrupted)"));
      stdin.write("/exit" + ENTER);
      expect(await chatting).toBe(0);
      expect(seen()).not.toContain("Waiting for");
    },
    TIMEOUT,
  );

  test.each([
    ["/exit", "/exit" + ENTER],
    ["Ctrl-D", CTRL_D],
  ])(
    "%s at the prompt, whose last turn refreshes the token: it says what it waits for",
    async (_, keys) => {
      const { stdin, chatting, seen, second, asked, answer, byEntry } = refreshingChat();
      stdin.write(keys);
      await asked;
      expect(seen()).not.toContain("Waiting for");
      await second();
      expect(seen().split(WAITING)).toHaveLength(2);
      answer();
      expect(await chatting).toBe(0);
      expect(byEntry).toEqual([]);
    },
    TIMEOUT,
  );
});
