/**
 * `yian chat`'s look on a terminal (`chat_view.ts`): its pieces on their own, and the chat drawn
 * on a fake TTY 60 columns wide, read back as the screen shows it, in colour and with `NO_COLOR`
 * (the plain lines).
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { type ChildReport, type ChildStatus, childEvent, type HeardSend, type LiveChild } from "../../src/child_flows.ts";
import { chat, type ChatDeps } from "../../src/cli/chat.ts";
import {
  chatBanner,
  ChatView,
  homePath,
  loginLabel,
  richChat,
  runRows,
  shortArgs,
  summary,
} from "../../src/cli/chat_view.ts";
import { LineEditor, Terminal } from "../../src/cli/terminal.ts";
import { cells } from "../../src/cli/cells.ts";
import { liveRows, SYNC_OFF, SYNC_ON } from "../../src/cli/live_rows.ts";
import type { CliIo, Writer } from "../../src/cli/utils.ts";
import type { Env } from "../../src/defaults.ts";
import {
  ModelCallFinished,
  ModelCallStarted,
  NodeSucceeded,
  StreamChunk,
  ToolCallFinished,
  ToolCallStarted,
} from "../../src/events.ts";
import type { Scheduler } from "../../src/platform.ts";
import { type ChatModel, EventStream } from "../../src/llm/events.ts";
import type { Request, Response } from "../../src/llm/messages.ts";
import { Finish, PartDone, TextDelta } from "../../src/llm/events.ts";
import { TextPart } from "../../src/llm/messages.ts";
import { ScriptedModel, type ScriptedReply } from "../../src/llm/testing.ts";
import { ActionPart } from "../../src/llm/messages.ts";
import {
  InboxClosedRecord,
  InboxWithdrawnRecord,
  InterruptedRecord,
  NodeStepRecord,
  PoolCommitRecord,
  readRunLog,
  RunCancelledRecord,
} from "../../src/runtime/log.ts";
import { TypedValue } from "../../src/typesys/values.ts";
import { ApiKeyCredentials, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { ModelListError } from "../../src/llm_clients/model_list.ts";
import { type Kind, ResizingOutput } from "../helpers/resizing_screen.ts";
import { seedLogin } from "../helpers/seed_login.ts";
import {
  callReply,
  chatServing,
  namingRequest,
  textReply,
} from "../helpers/run_state_fixtures.ts";
import {
  CTRL_C,
  CTRL_L,
  CTRL_U,
  CTRL_X,
  DOWN,
  ENTER,
  ESCAPE,
  FakeInput,
  FakeOutput,
  PASTE_END,
  PASTE_START,
  screen,
  tick,
  UP,
} from "./terminal_both_runtimes.ts";

const TIMEOUT = 20_000;
const COLUMNS = 60;

let tmp: string;
let home: string;
let root: string;
let stdin: FakeInput | undefined;

beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-chat-view-")));
  home = join(tmp, "home");
  root = join(home, "proj");
  mkdirSync(root, { recursive: true });
});

afterEach(() => {
  stdin?.end();
  stdin = undefined;
  rmSync(tmp, { recursive: true, force: true });
});

/** The chat's environment: a provider, model and key for the assistant, the home, and `extra`. */
function envWith(extra: Record<string, string> = {}): Env {
  const values: Record<string, string> = {
    HOME: home,
    XAI_API_KEY: "test-xai-key",
    YIAN_DEFAULT_CONNECTION: "env:XAI_API_KEY",
    YIAN_DEFAULT_MODEL: "grok-4.3",
    ...extra,
  };
  return (name) => values[name];
}

/**
 * An io on one fake TTY 60 columns wide: stdout and stderr are written where the terminal draws,
 * each `\n` as `\r\n` as a cooked terminal shows it. With `noColor`, `NO_COLOR` is set; `extra`
 * adds variables.
 */
function terminalIo({ noColor = false, extra = {} as Record<string, string> } = {}) {
  stdin = new FakeInput({ tty: true });
  const output = Object.assign(new FakeOutput({ columns: COLUMNS }), { isTTY: true });
  const writer: Writer = {
    write: async (text) => void output.write(text.replaceAll("\n", "\r\n")),
    isTTY: true,
    columns: COLUMNS,
  };
  const env = envWith({ ...extra, ...(noColor ? { NO_COLOR: "1" } : {}) });
  const io: CliIo = { stdout: writer, stderr: writer, stdin, stderrStream: output, env };
  return { io, stdin, output, rows: () => screen(output.text, COLUMNS).rows };
}

/**
 * A model answering each request with `answer` of it and its count (from 1). The call naming the
 * chat is kept apart (`named`) and answered `A chat`.
 */
class AnsweringModel implements ChatModel {
  readonly provider = "xai";
  readonly model = "grok-4.3";
  readonly requests: Request[] = [];
  readonly named: Request[] = [];
  readonly #answer: (request: Request, count: number) => ScriptedReply;

  constructor(answer: (request: Request, count: number) => ScriptedReply) {
    this.#answer = answer;
  }

  stream(request: Request, options: { signal?: AbortSignal } = {}): EventStream {
    if (namingRequest(request)) {
      this.named.push(request);
      return new ScriptedModel([textReply("A chat")], this).stream(request, options);
    }
    this.requests.push(request);
    return new ScriptedModel([this.#answer(request, this.requests.length)], this).stream(request, options);
  }
}

/** Wait until the question or card that just showed has been on the screen long enough for an Enter to count. */
const readable = () => new Promise((resolve) => setTimeout(resolve, 800));

/** Run `yian chat` in `root`, its log in `tmp`. */
function runChat(io: CliIo, model: ChatModel, flow?: string, deps: ChatDeps = {}): Promise<number> {
  return chat(flow, { engineTrace: false, log: join(tmp, "chat.jsonl") }, io, {
    root,
    models: chatServing(model, io.env),
    signals: new EventEmitter(),
    ...deps,
  });
}

/** Resolve once `check` holds, polling each turn of the event loop. */
async function until(check: () => boolean): Promise<void> {
  while (!check()) await new Promise((resolve) => setTimeout(resolve, 5));
}

/** A box row 60 columns wide holding `text` of one-cell characters. */
const row = (text: string) => `│ ${text.padEnd(COLUMNS - 4)} │`;
const TOP = `╭${"─".repeat(COLUMNS - 2)}╮`;
const BOTTOM = `╰${"─".repeat(COLUMNS - 2)}╯`;
const HINT = "  /exit to leave · ctrl-c interrupts · esc withdraws";

/** The report of `status`, signed `label`, which heard `heard`. */
function reported(status: ChildStatus, label = "hello r1", heard: readonly HeardSend[] = []): ChildReport {
  return { outcome: "sent", seq: 1, runId: "chat-1-r1", label, event: childEvent(status, heard)! };
}

describe("the banner's pieces", () => {
  test("loginLabel says a connection's login, and its provider when its name doesn't", () => {
    expect(loginLabel({ name: "openai", provider: "openai", method: "subscription" })).toBe("ChatGPT login");
    expect(loginLabel({ name: "work", provider: "openai", method: "api_key" })).toBe("openai, API key");
    expect(loginLabel({ name: "local", provider: "vllm", method: "none" })).toBe("vllm");
    expect(loginLabel({ name: "vllm", provider: "vllm", method: "none" })).toBeNull();
    expect(loginLabel(null)).toBeNull();
  });

  test("homePath shows the home as ~", () => {
    expect(homePath("/home/ada/radev/yian", "/home/ada")).toBe("~/radev/yian");
    expect(homePath("/home/ada", "/home/ada/")).toBe("~");
    expect(homePath("/home/adam", "/home/ada")).toBe("/home/adam");
    expect(homePath("/srv", undefined)).toBe("/srv");
    expect(homePath("/srv", "/")).toBe("/srv");
  });

  test("homePath also shows the home's real path as ~, for a home reached through a symlink", () => {
    expect(homePath("/real/ada/proj", "/home/ada", "/real/ada")).toBe("~/proj");
    expect(homePath("/home/ada/proj", "/home/ada", "/real/ada")).toBe("~/proj");
    expect(homePath("/real/adam", "/home/ada", "/real/ada")).toBe("/real/adam");
  });

  test("a long value wraps under its label, and the text is sanitized", () => {
    const output = Object.assign(new FakeOutput({ columns: COLUMNS }), { isTTY: true });
    const info = { model: "openai/gpt\x1b[31m", login: "ChatGPT login", cwd: `~/${"deep/".repeat(12)}x`, focus: null };
    output.write(chatBanner(info, output, () => undefined).replaceAll("\n", "\r\n"));
    expect(screen(output.text, COLUMNS).rows).toEqual([
      TOP,
      row("✻ yian chat"),
      row("  model   openai/gpt (ChatGPT login)"),
      // A word wider than the column is folded by characters.
      row("  cwd     ~/deep/deep/deep/deep/deep/deep/deep/deep/deep"),
      row("          /deep/deep/deep/x"),
      BOTTOM,
    ]);
  });
});

describe("yian chat on a terminal", () => {
  test(
    "draws the banner box and the framed prompt with its hint",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const chatting = runChat(io, new AnsweringModel(() => textReply("hello")));
      await until(() => rows().includes(HINT));
      const shown = rows();
      expect(shown.slice(0, 5)).toEqual([
        TOP,
        row("✻ yian chat"),
        row("  model   env:XAI_API_KEY/grok-4.3 (xai, API key)"),
        row("  cwd     ~/proj"),
        BOTTOM,
      ]);
      expect(shown.slice(-4)).toEqual([TOP, row(">"), BOTTOM, HINT]);
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      expect(rows()).toContain("> /exit");
    },
    TIMEOUT,
  );

  test(
    "names the folder from ~ when the home is a symlink to where the folder really is",
    async () => {
      const real = join(tmp, "real");
      renameSync(home, real);
      symlinkSync(real, home);
      root = join(real, "proj");
      const { io, stdin, rows } = terminalIo();
      const chatting = runChat(io, new AnsweringModel(() => textReply("hello")));
      await until(() => rows().includes(HINT));
      expect(rows()[3]).toBe(row("  cwd     ~/proj"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "names the folder as the shell reached it ($PWD), through a symlink under the home",
    async () => {
      const real = join(tmp, "elsewhere");
      mkdirSync(join(real, "proj"), { recursive: true });
      symlinkSync(real, join(home, "radev"));
      root = join(real, "proj");
      const { io, stdin, rows } = terminalIo({ extra: { PWD: join(home, "radev", "proj") } });
      const chatting = runChat(io, new AnsweringModel(() => textReply("hello")));
      await until(() => rows().includes(HINT));
      expect(rows()[3]).toBe(row("  cwd     ~/radev/proj"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "with NO_COLOR prints today's plain lines",
    async () => {
      const { io, stdin, output, rows } = terminalIo({ noColor: true });
      const chatting = runChat(io, new AnsweringModel(() => textReply("hello")));
      await until(() => rows().some((line) => line.startsWith("> You:")));
      expect(rows()[0]).toBe("yian chat · env:XAI_API_KEY/grok-4.3");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      expect(rows()).not.toContain(TOP);
      expect(output.text).not.toContain("╭");
    },
    TIMEOUT,
  );
});

/** A clock that moves only when the test advances it. */
function manualClock(): Scheduler & { advance(ms: number): Promise<void> } {
  let now = 0;
  let sleepers: { at: number; wake: () => void }[] = [];
  return {
    now: () => now,
    sleep(ms, signal) {
      return new Promise<void>((resolve, reject) => {
        if (signal?.aborted) return reject(signal.reason);
        const sleeper = { at: now + ms, wake: resolve };
        sleepers.push(sleeper);
        signal?.addEventListener(
          "abort",
          () => {
            sleepers = sleepers.filter((other) => other !== sleeper);
            reject(signal.reason);
          },
          { once: true },
        );
      });
    },
    async advance(ms) {
      const until = now + ms;
      while (true) {
        const due = sleepers.filter((sleeper) => sleeper.at <= until).sort((a, b) => a.at - b.at)[0];
        if (due === undefined) break;
        sleepers = sleepers.filter((other) => other !== due);
        now = due.at;
        due.wake();
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
      now = until;
    },
  };
}

/** A view on a fake TTY 60 columns wide, its clock, and the rows the screen shows. */
function viewOn(rows?: number) {
  const output = Object.assign(new FakeOutput({ columns: COLUMNS }), { isTTY: true, rows });
  const clock = manualClock();
  const view = new ChatView(output, () => undefined, clock);
  return { view, clock, output, rows: () => screen(output.text, COLUMNS).rows };
}

const REPLY = "chat/answered/reply";
const chunk = (n: number, text: string) => new StreamChunk({ nodeId: REPLY, key: "text", chunk: text, n, index: 0 });
const started = (n: number) => new ModelCallStarted({ nodeId: REPLY, n, purpose: "chat", startedAt: 0 });
const finished = (n: number, error: string | null = null) =>
  new ModelCallFinished({ nodeId: REPLY, n, purpose: "chat", error });

describe("the chat's view", () => {
  test("a reply streams after ⏺, rendered as Markdown line by line, and isn't printed again", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onEvent(started(1));
    view.onStream(chunk(1, "hello ran and "));
    expect(rows()).toEqual(["", "⏺ hello ran and", "· Thinking… (0s · esc to interrupt)"]);
    view.onStream(chunk(1, "returned **Hi Ada**.\n- one"));
    expect(rows()).toEqual([
      "",
      "⏺ hello ran and returned Hi Ada.",
      "  - one",
      "· Thinking… (0s · esc to interrupt)",
    ]);
    view.onEvent(finished(1));
    view.onEvent(new NodeSucceeded({ nodeId: REPLY, output: "..." }));
    view.reply("hello ran and returned **Hi Ada**.\n- one");
    view.turn(false);
    expect(rows()).toEqual(["", "⏺ hello ran and returned Hi Ada.", "  • one"]);
  });

  test("the spinner names the model the view is given", () => {
    const { view, rows } = viewOn();
    view.model("openai/gpt-5.5");
    view.turn(true);
    expect(rows()).toEqual(["· Thinking… (0s · esc to interrupt · openai/gpt-5.5)"]);
    view.model(null);
    expect(rows()).toEqual(["· Thinking… (0s · esc to interrupt)"]);
    view.turn(false);
  });

  test("a failed attempt's text is replaced by (retrying) once the next starts, in a new block", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onStream(chunk(1, "first try\nmore"));
    view.onEvent(finished(1, "ProviderError"));
    // Not known to be retried yet: the text is gone and nothing stands in for it.
    expect(rows()).toEqual(["", "· Thinking… (0s · esc to interrupt)"]);
    view.onEvent(started(2));
    view.onStream(chunk(2, "second"));
    view.onEvent(finished(2));
    view.turn(false);
    expect(rows()).toEqual(["", "  (retrying)", "", "⏺ second"]);
  });

  test("a failed attempt that isn't retried shows (failed) when the turn ends", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onStream(chunk(1, "half a rep"));
    view.onEvent(finished(1, "ProviderError"));
    view.turn(false);
    expect(rows()).toEqual(["", "  (failed)"]);
  });

  test("a \\r\\n split across chunks ends one line, and a tab in the line coming is expanded", () => {
    const { view, rows } = viewOn();
    view.onStream(chunk(1, "one\r"));
    view.onStream(chunk(1, "\ntwo\tx"));
    expect(rows()).toEqual(["", "⏺ one", "  two    x"]);
    view.onEvent(finished(1));
    expect(rows()).toEqual(["", "⏺ one", "  two    x"]);
  });

  test("a long line still streaming prints its top for good, so the live rows fit the screen", () => {
    const { view, output, rows } = viewOn(10);
    view.turn(true);
    view.onStream(chunk(1, "word ".repeat(400)));
    // Every move up the live rows take stays within the screen: at most rows - 1 rows drawn.
    const ups = [...output.text.matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(Math.max(0, ...ups)).toBeLessThanOrEqual(8);
    view.onEvent(finished(1));
    view.turn(false);
    const text = rows().join(" ").replace(/[⏺\s]+/g, " ").trim();
    expect(text).toBe("word ".repeat(400).trim());
  });

  test("each live row is cut to the width: a fence's long label, a deep bullet, the spinner", () => {
    const { view, rows } = viewOn();
    const narrow = viewOn();
    view.turn(true);
    view.onStream(chunk(1, `\`\`\`${"x".repeat(80)}\n${" ".repeat(70)}- deep\nmore`));
    for (const row of rows()) expect(cells(row)).toBeLessThanOrEqual(COLUMNS);
    narrow.output.columns = 20;
    narrow.view.turn(true);
    expect(narrow.rows()).toEqual(["· Thinking… (0s · es"]);
  });

  test("on a resize, the live rows are erased from as high as they were drawn, and drawn at the new width", () => {
    const { view, output } = viewOn();
    view.turn(true);
    const before = output.text.length;
    output.columns = 20;
    output.emit("resize");
    // One row was drawn: the cursor never goes up past it, whatever the terminal did to it.
    const spin = "\x1b[36m·\x1b[0m \x1b[2mThinking… (0s · es\x1b[0m";
    expect(output.text.slice(before)).toBe(`${SYNC_ON}\r\x1b[K\x1b[2G\x1b[J\r\r${spin}${SYNC_OFF}`);
    view.turn(false);
    // It listens only while a turn draws live rows, and not at all once closed.
    expect(output.listenerCount("resize")).toBe(0);
    view.turn(true);
    view.close();
    expect(output.listenerCount("resize")).toBe(0);
  });

  test("a resize while a reply streams keeps the live rows within the smaller screen", () => {
    const { view, output, rows } = viewOn(30);
    view.turn(true);
    view.onStream(chunk(1, "1\n2\n3\n4\n5\n6\n7\n8\n9\nten"));
    output.rows = 8;
    output.emit("resize");
    // Four rows stay live, above the spinner; the rest are printed for good.
    expect(rows().slice(-5)).toEqual(["  7", "  8", "  9", "  ten", "· Thinking… (0s · esc to interrupt)"]);
    const before = output.text.length;
    view.onStream(chunk(1, "!"));
    // Only the row that changed is written again: the cursor goes up from the spinner to it.
    const ups = [...output.text.slice(before).matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(ups).toEqual([1]);
    view.turn(false);
    expect(rows()).toEqual(["", "⏺ 1", "  2", "  3", "  4", "  5", "  6", "  7", "  8", "  9", "  ten!"]);
  });

  describe.each(["text", "bottom", "cut"] satisfies Kind[])("a lower window while a reply streams (%s)", (kind) => {
    const box = ["╭────╮", "│ >  │", "╰────╯", "  hint"];
    const line = (i: number) => `line ${i}`;

    /** A turn whose reply is streaming above a box, in a window 20 rows high. */
    function streaming(text: string, typed = 1, rows = 20, columns = COLUMNS) {
      const output = new ResizingOutput(columns, rows, kind);
      const view = new ChatView(output, () => undefined, manualClock());
      const lines = box.flatMap((row, i) => (i === 1 ? Array<string>(typed).fill(row) : [row]));
      view.input({ lines: () => lines, cursor: () => ({ row: typed, before: "│ > " }) });
      view.turn(true);
      view.onStream(chunk(1, text));
      const all = () => [...output.screen.scrollback, ...output.screen.rows];
      return { view, output, all };
    }

    test("no row of the reply shows twice and none is lost", () => {
      const { view, output, all } = streaming(Array.from({ length: 10 }, (_, i) => `${line(i + 1)}\n`).join(""));
      for (const [height, next] of [[12, 11], [8, 12], [16, 13], [7, 14]] as const) {
        output.resize(COLUMNS, height);
        const reply = Array.from({ length: next - 1 }, (_, i) => `${i === 0 ? "⏺ " : "  "}${line(i + 1)}`);
        expect(all()).toEqual(["", ...reply, "· Thinking… (0s · esc to interrupt)", ...box]);
        expect(output.screen.cursor.col).toBe(4);
        expect(output.screen.rows[output.screen.cursor.row]).toBe(box[1]!);
        view.onStream(chunk(1, `${line(next)}\n`));
      }
      view.input(null);
      view.turn(false);
      expect(all()).toEqual(["", ...Array.from({ length: 14 }, (_, i) => `${i === 0 ? "⏺ " : "  "}${line(i + 1)}`)]);
    });

    test("nor is a row lost that was drawn while another screen was up", () => {
      const { view, output, all } = streaming(Array.from({ length: 3 }, (_, i) => `${line(i + 1)}\n`).join(""));
      view.active(true, false, true);
      view.onStream(chunk(1, Array.from({ length: 9 }, (_, i) => `${line(i + 4)}\n`).join("")));
      output.resize(COLUMNS, 9);
      view.active(false, false, true);
      // Those the lower window has no room for are printed at once.
      const reply = Array.from({ length: 12 }, (_, i) => `${i === 0 ? "⏺ " : "  "}${line(i + 1)}`);
      expect(all().slice(0, 13)).toEqual(["", ...reply]);
      view.input(null);
      view.turn(false);
      expect(all()).toEqual(["", ...reply]);
    });

    test("nor one that a very low window had no room for", () => {
      const { view, output, all } = streaming(Array.from({ length: 10 }, (_, i) => `${line(i + 1)}\n`).join(""));
      for (const height of [5, 4, 3, 2]) output.resize(COLUMNS, height);
      view.onStream(chunk(1, `${line(11)}\n`));
      output.resize(COLUMNS, 20);
      view.input(null);
      view.turn(false);
      expect(all()).toEqual(["", ...Array.from({ length: 11 }, (_, i) => `${i === 0 ? "⏺ " : "  "}${line(i + 1)}`)]);
    });

    test("nor one cut off above a tall box, which was never on the screen", () => {
      const { view, output, all } = streaming("one\ntwo\n", 9, 14);
      expect(all().join()).not.toContain("two");
      output.resize(COLUMNS, 8);
      view.input(null);
      view.turn(false);
      expect(all().filter((row) => /one|two/.test(row))).toEqual(["⏺ one", "  two"]);
    });

    test("nor the end of a row drawn cut, as the window had got narrower before", () => {
      // The last window gets wider again as it gets lower.
      for (const [width, height, last] of [[70, 9, 70], [60, 12, 60], [40, 9, 40], [40, 9, 80]] as const) {
        const { view, output, all } = streaming("", 1, 24, 80);
        const text = (i: number) => `line ${i} ${"word ".repeat(11)}end ${i}.`;
        // The first line sets the reply's width.
        view.onStream(chunk(1, `${text(1)}\n`));
        output.resize(width, 24);
        for (let i = 2; i <= 12; i++) view.onStream(chunk(1, `${text(i)}\n`));
        output.resize(last, height);
        for (let i = 13; i <= 14; i++) view.onStream(chunk(1, `${text(i)}\n`));
        view.input(null);
        view.turn(false);
        const shown = all().map((row) => row.trim()).join("").replaceAll(" ", "");
        const ends = Array.from({ length: 14 }, (_, i) => `end${i + 1}.`);
        expect(ends.filter((end) => !shown.includes(end)), `${width}, then ${last}x${height}`).toEqual([]);
      }
    });

    test("nor the end of one that the same resize makes too wide", () => {
      const { view, output, all } = streaming("", 1, 20, 40);
      const text = (i: number) => `line ${i} ${"x".repeat(24)} end ${i}.`;
      view.onStream(chunk(1, Array.from({ length: 8 }, (_, i) => `${text(i + 1)}\n`).join("")));
      output.resize(30, 8);
      view.input(null);
      view.turn(false);
      const shown = all().map((row) => row.trim()).join("").replaceAll(" ", "");
      for (let i = 1; i <= 8; i++) expect(shown).toContain(`end${i}.`);
    });

    test("a reply of which every row scrolled off goes on after them, or ends with its blank line", () => {
      for (const last of ["two\n", "two"]) {
        const { view, output, all } = streaming(`one\n${last}`, 9);
        output.resize(COLUMNS, 6);
        view.onStream(chunk(1, " more"));
        view.input(null);
        view.turn(false);
        view.print("next\n");
        const end = last === "two" ? "two more" : " more";
        expect(all().slice(0, 2)).toEqual(["", "⏺ one"]);
        expect(all().slice(-3)).toEqual([`  ${end}`.trimEnd(), "", "next"]);
      }
      const { view, output, all } = streaming("one\n", 9);
      output.resize(COLUMNS, 6);
      view.input(null);
      view.turn(false);
      view.print("next\n");
      expect(all().filter((row) => !/[│╭╰·]|hint/.test(row))).toEqual(["", "⏺ one", "", "next"]);
    });

    test("nor does a row of the line still coming, whose rows go on", () => {
      const word = (i: number) => `word${String(i).padStart(2, "0")}`;
      const words = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => `${word(from + i)} `).join("");
      const { view, output, all } = streaming(words(0, 90));
      output.resize(COLUMNS, 9);
      view.onStream(chunk(1, words(90, 99)));
      view.input(null);
      view.turn(false);
      const seen = [...all().join(" ").matchAll(/word\d\d/g)].map(([each]) => each);
      expect(seen).toEqual(Array.from({ length: 99 }, (_, i) => word(i)));
    });
  });

  describe.each(["text", "bottom", "cut"] satisfies Kind[])("a run's view over a reply that streams (%s)", (kind) => {
    const line = (i: number) => `line ${i}: ${"word ".repeat(11)}end ${i}.`;

    /** A turn whose reply streams `count` lines, in a window of 80 columns and 24 rows. */
    function streaming(count: number) {
      const input = new FakeInput();
      const output = new ResizingOutput(80, 24, kind);
      const view = new ChatView(output, () => undefined, manualClock());
      const terminal = new Terminal({ input, output, onActive: (...told) => view.active(...told) });
      view.print("an earlier line\n");
      view.input({ lines: () => ["╭────╮", "│ >  │", "╰────╯"], cursor: () => ({ row: 1, before: "│ > " }) });
      view.turn(true);
      let last = 0;
      const say = (lines: number) => {
        for (const end = last + lines; last < end; ) view.onStream(chunk(1, `${line(++last)}\n`));
      };
      say(count);
      /** Opens a run's view, which "q" closes. */
      const open = () => terminal.showScreen({ draw: () => ["a run's view"] });
      /**
       * Ends the turn: the earlier line, `answer` and each line of the reply show once, in order.
       * They are whole, though one printed in a narrow window may take two rows; with `cut`, only
       * their starts count, as the terminal may have cut them once they were printed.
       */
      const check = ({ answer = "", cut = false } = {}) => {
        view.input(null);
        view.turn(false);
        const shown = [...output.screen.scrollback, ...output.screen.rows].join("").replaceAll(" ", "");
        const reply = Array.from({ length: last }, (_, i) => line(i + 1)).join("");
        const all = `an earlier line${answer}⏺${reply}`.replaceAll(" ", "");
        const seen = (text: string) => (cut ? text.match(/earlier|Name|line\d+:/g) : text);
        expect(seen(shown)).toEqual(seen(all));
      };
      return { input, output, view, terminal, say, open, check };
    }

    test("no line is lost in a window narrower for a time, and nothing is written meanwhile", () => {
      for (const columns of [60, 40]) {
        for (const count of [0, 3, 10]) {
          const { output, view, say, check } = streaming(count);
          view.active(true, false, true);
          const before = output.writes;
          say(2);
          output.resize(columns, 24);
          say(15);
          output.resize(80, 24);
          say(1);
          expect(output.writes).toBe(before);
          view.active(false, false, true);
          // All of it comes in one frame, for the window as it is.
          expect(output.writes).toBe(before + 1);
          say(1);
          check();
        }
      }
    });

    test("nor is one that comes as the view opens, or as the turn ends under it", async () => {
      const { input, output, view, say, open, check } = streaming(10);
      const closed = open();
      say(3);
      await tick();
      output.resize(60, 24);
      say(10);
      view.input(null);
      view.turn(false);
      output.resize(80, 24);
      input.write("q");
      await closed;
      check();
    });

    test("nor one that comes under two views in a row", async () => {
      const { input, output, say, open, check } = streaming(10);
      const views = [open(), open()];
      for (const closed of views) {
        await tick();
        output.resize(60, 24);
        say(8);
        output.resize(80, 24);
        say(1);
        input.write("q");
        await closed;
        say(1);
      }
      check({ cut: kind === "cut" });
    });

    test("nor one that comes while the view waits behind a prompt", async () => {
      const { input, output, terminal, say, open, check } = streaming(10);
      const answer = terminal.askText("Name:");
      await tick();
      const closed = open();
      say(4);
      output.resize(60, 24);
      say(4);
      output.resize(80, 24);
      input.write(`ada${ENTER}`);
      expect(await answer).toBe("ada");
      await tick();
      output.resize(60, 24);
      say(4);
      output.resize(80, 24);
      input.write("q");
      await closed;
      say(1);
      check({ answer: "? Name: ada", cut: kind === "cut" });
    });
  });

  test("a resize while a prompt is up leaves the drawing to the prompt", () => {
    const { view, output } = viewOn(20);
    view.turn(true);
    view.active(true);
    liveRows(output).draw(["? Run hello.yaml", " » Approve"], null);
    const before = output.text.length;
    output.columns = 40;
    output.emit("resize");
    expect(output.text.slice(before)).toBe("");
  });

  test("a prompt opening while a reply streams draws over it, and gives it back", () => {
    const { view, output, rows } = viewOn();
    view.turn(true);
    view.onStream(chunk(1, "a\nb"));
    view.active(true);
    // The prompt draws on the same live rows, over the reply's.
    const live = liveRows(output);
    live.draw(["? Run hello.yaml Approve (Use arrow keys)", " » Approve"], null);
    expect(rows()).toEqual(["", "? Run hello.yaml Approve (Use arrow keys)", " » Approve"]);
    live.stage(["? Run hello.yaml Approve"]);
    live.set([], null);
    view.active(false);
    expect(rows()).toEqual(["", "? Run hello.yaml Approve", "⏺ a", "  b", "· Thinking… (0s · esc to interrupt)"]);
  });

  test("the cursor is hidden while a turn runs and shown after it, a prompt or close", () => {
    const { view, output } = viewOn();
    const modes = () => screen(output.text, COLUMNS).modes;
    view.turn(true);
    expect(modes()).toEqual(["?25l"]);
    view.active(true);
    view.active(false);
    // A prompt shows the cursor as it ends; the turn hides it again.
    expect(modes().at(-1)).toBe("?25l");
    view.turn(false);
    expect(modes().at(-1)).toBe("?25h");
    view.turn(true);
    view.close();
    expect(modes().at(-1)).toBe("?25h");
  });

  test("a report between two chunks of a reply prints above it, and the reply goes on as it was", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onEvent(started(1));
    view.onStream(chunk(1, "Here:\n```py\nx = 1\ny = "));
    const status = { run: "r1", seq: 1, log: "r1.jsonl", status: "succeeded" as const, output: "ok" };
    view.report(reported(status));
    view.onStream(chunk(1, "2\n```\nDone **now**.\n"));
    view.onEvent(finished(1));
    view.turn(false);
    const frame = (text: string) => `  │ ${text.padEnd(54)} │`;
    expect(rows()).toEqual([
      "",
      "⏺ Here:",
      `  ╭─ py ${"─".repeat(51)}╮`,
      frame("x = 1"),
      "",
      "⏺ hello r1 succeeded",
      '  ⎿  with output "ok"',
      frame("y = 2"),
      `  ╰${"─".repeat(56)}╯`,
      "  Done now.",
    ]);
  });

  test("a line printed in pieces is printed once whole", () => {
    const { view, rows } = viewOn();
    view.print("partial ");
    expect(rows()).toEqual([]);
    view.print("rest\nnext\n");
    expect(rows()).toEqual(["partial rest", "next"]);
    view.print("left");
    view.close();
    expect(rows()).toEqual(["partial rest", "next", "left"]);
  });

  test("a long line printed in part keeps its raw tail: a sequence or a \\r\\n split across chunks", () => {
    const { view, output, rows } = viewOn(10);
    view.onStream(chunk(1, `${"word ".repeat(100)}\x1b[3`));
    view.onStream(chunk(1, "1mred\x1b[0m end\r"));
    view.onStream(chunk(1, "\nnext"));
    view.onEvent(finished(1));
    expect(output.text).not.toContain("^[");
    expect(rows().slice(-2)).toEqual([expect.stringMatching(/word red end$/), "  next"]);
  });

  test("one long chunk with no newline is split in time, whatever its characters", () => {
    for (const [unit, size] of [["a", 128 * 1024], ["ab\tc", 32 * 1024], ["y\u00e9\u202e", 16 * 1024]] as const) {
      const { view } = viewOn(24);
      const start = performance.now();
      view.onStream(chunk(1, unit.repeat(size / unit.length)));
      expect(performance.now() - start).toBeLessThan(1000);
    }
  });

  test("a long chunk of tabs or BIDI characters is printed in rows as it was drawn", () => {
    const tabs = viewOn(6);
    tabs.view.onStream(chunk(1, "ab\tc".repeat(40)));
    expect(tabs.rows()).toEqual([
      "",
      "⏺ ab    cab    cab    cab    cab    cab    cab    cab    cab",
      "  cab    cab    cab    cab    cab    cab    cab    cab",
      "  cab    cab    cab    cab    cab    cab    cab    cab",
      "  cab    cab    cab    cab    cab    cab    cab    cab",
      "  cab    cab    cab    cab    cab    cab    cab    c",
    ]);
    const bidi = viewOn(6);
    bidi.view.onStream(chunk(1, "y\u00e9\u202e".repeat(40)));
    expect(bidi.rows()).toEqual([
      "",
      "⏺ yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202",
      "  e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{2",
      "  02e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u",
      "  {202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé",
      "  \\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}",
      "  yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202",
      "  e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}yé\\u{202e}",
    ]);
  });

  test("a long chunk printed in part is cut where its rows were drawn, a sequence across the cut included", () => {
    // Drawn, each is 290 characters: five rows of 58, of which the top three are printed for good.
    const link = "\x1b]8;;https://e.example\x1b\\link\x1b]8;;\x1b\\";
    const cases = [
      [`${"x".repeat(170)}${link}${"y".repeat(116)}`, `${"x".repeat(170)}link${"y".repeat(116)}`],
      [`${"x".repeat(172)}\x1b7${"y".repeat(115)}`, `${"x".repeat(172)}^[7${"y".repeat(115)}`],
    ];
    for (const [raw, drawn] of cases) {
      const { view, rows } = viewOn(6);
      view.onStream(chunk(1, raw!));
      const shown = rows().slice(1);
      expect(shown.length).toBeGreaterThan(3);
      expect(shown.map((row) => row.slice(2)).join("")).toBe(drawn!);
    }
  });

  test("streamed text is sanitized", () => {
    const { view, output, rows } = viewOn();
    view.onStream(chunk(1, "a\x1b[2Jb\x1b]52;c;eA==\x07 \u202e"));
    view.onEvent(finished(1));
    expect(rows()).toEqual(["", "⏺ ab \\u{202e}"]);
    expect(output.text).not.toContain("\x1b[2J");
    expect(output.text).not.toContain("\x1b]52");
  });

  test("a reply that didn't stream is printed as a block", () => {
    const { view, rows } = viewOn();
    view.onEvent(started(1));
    view.reply("# Done\nall `good`");
    expect(rows()).toEqual(["", "⏺ Done", "  all good"]);
  });

  test("a tool call is a ⏺ line with short arguments and a ⎿ result of at most two rows", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    const call = { nodeId: REPLY, n: 1, callIndex: 0, toolCallId: "c1" };
    view.onEvent(new ToolCallStarted({ ...call, name: "check_flow", arguments: { path: "examples/hello.yaml" } }));
    const checked = "ok\nname: hello\ninputs:\n  name: str\n";
    view.onEvent(new ToolCallFinished({ ...call, name: "check_flow", result: checked }));
    const start = { ...call, callIndex: 1, toolCallId: "c2", name: "start_flow" };
    const args = { path: "examples/hello.yaml", inputs: { name: "Ada" } };
    view.onEvent(new ToolCallStarted({ ...start, arguments: args }));
    view.onEvent(new ToolCallFinished({ ...start, result: `invalid: \x1b[31m${"word ".repeat(40)}` }));
    view.onEvent(new ToolCallStarted({ ...call, toolCallId: "c3", name: "wait_flow", arguments: { run: "r1" } }));
    view.onEvent(new ToolCallFinished({ ...call, toolCallId: "c3", name: "wait_flow", error: "interrupted" }));
    view.turn(false);
    expect(rows()).toEqual([
      "",
      "⏺ check_flow(examples/hello.yaml)",
      "  ⎿  ok · name: hello · inputs: name: str",
      '⏺ start_flow(examples/hello.yaml, {name: "Ada"})',
      "  ⎿  invalid: word word word word word word word word word",
      "     word word word word word word word word word word word…",
      "⏺ wait_flow(r1)",
      "  ⎿  interrupted",
    ]);
  });

  test("a report is a card signed by its run's label, coloured by its status", () => {
    const { view, output, rows } = viewOn();
    const status = (fields: object) => ({ run: "r1", seq: 1, log: "r1.jsonl", status: "waiting" as const, ...fields });
    view.report(reported(status({ status: "succeeded", output: "Hi Ada" })));
    view.report(reported(status({ asks: [{ call: "c1", question: "Which region?" }] })));
    const failure = { code: "code.error", message: "kaboom", node: "x" };
    view.report(reported(status({ status: "failed", failure })));
    view.report(reported(status({ held: [{ call: "c2", tool: "shout", arguments: { text: "hi" } }] })));
    const heard = [{ inbox: "messages", author: "Bob", by: null, text: "stop" }];
    view.report(reported(status({}), "shell 1", heard));
    expect(rows()).toEqual([
      "",
      "⏺ hello r1 succeeded",
      '  ⎿  with output "Hi Ada"',
      "⏺ hello r1 asks",
      '  ⎿  (call c1): "Which region?"',
      "⏺ hello r1 failed",
      '  ⎿  (code.error at x): "kaboom"',
      "⏺ hello r1 holds for approval",
      '  ⎿  (call c2): shout {"text":"hi"}',
      "⏺ shell 1 heard",
      '  ⎿  from "Bob" on inbox "messages": "stop"',
    ]);
    expect(output.text).toContain("\x1b[32m⏺");
    expect(output.text).toContain("\x1b[31m⏺");
  });

  test("the spinner ticks on its own clock, keeps clear of lines printed, and goes when the turn ends", async () => {
    const { view, clock, output, rows } = viewOn();
    view.turn(true);
    expect(rows()).toEqual(["· Thinking… (0s · esc to interrupt)"]);
    await clock.advance(3_000);
    // Twelve frames of six: back at the first.
    expect(rows()).toEqual(["· Thinking… (3s · esc to interrupt)"]);
    await clock.advance(250);
    expect(rows()).toEqual(["✢ Thinking… (3s · esc to interrupt)"]);
    await view.writer.write("warning: a skill didn't load\n");
    expect(rows()).toEqual(["warning: a skill didn't load", rows()[1]!]);
    expect(rows()[1]).toContain("Thinking… (3s");
    // A prompt has the terminal: it draws over the spinner, which comes back once it is given back.
    view.active(true);
    liveRows(output).draw(["? Pick"], null);
    await clock.advance(250);
    expect(rows()).toEqual(["warning: a skill didn't load", "? Pick"]);
    liveRows(output).set([], null);
    view.active(false);
    expect(rows()[1]).toContain("Thinking…");
    view.turn(false);
    expect(rows()).toEqual(["warning: a skill didn't load"]);
  });

  test("a reply that streams only blank lines, or whose text is blank, draws no ⏺ line", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onEvent(started(1));
    view.onStream(chunk(1, "\n\n  \n"));
    const call = { nodeId: REPLY, n: 1, callIndex: 0, toolCallId: "c1" };
    view.onEvent(new ToolCallStarted({ ...call, name: "answer_flow", arguments: { run: "r1" } }));
    view.onEvent(new ToolCallFinished({ ...call, name: "answer_flow", result: "ok" }));
    view.onEvent(started(2));
    view.onEvent(finished(2));
    view.onEvent(new NodeSucceeded({ nodeId: REPLY, output: "" }));
    view.reply("\n");
    view.turn(false);
    expect(rows()).toEqual(["", "⏺ answer_flow(r1)", "  ⎿  ok"]);
  });

  test("a reply's blank lines before its text are dropped, and so are those after it", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onStream(chunk(1, "\n\nStarted it (r1).\n\n"));
    view.onEvent(finished(1));
    view.turn(false);
    expect(rows()).toEqual(["", "⏺ Started it (r1)."]);
  });

  test("a turn of a report after a reply's turn leaves one blank line between them, not two", () => {
    const { view, rows } = viewOn();
    view.turn(true);
    view.onStream(chunk(1, "Started it (r1)."));
    view.onEvent(finished(1));
    view.turn(false);
    // The prompt went up and was taken down for the report, leaving nothing on the screen.
    view.active(true);
    view.active(false, false);
    view.turn(true);
    const status = { run: "r1", seq: 2, log: "r1.jsonl", status: "succeeded" as const, output: "ok" };
    view.report(reported(status));
    view.turn(false);
    expect(rows()).toEqual(["", "⏺ Started it (r1).", "", "⏺ hello r1 succeeded", '  ⎿  with output "ok"']);
  });

  test("a block longer than the screen prints its top for good", () => {
    const { view, rows } = viewOn(8);
    view.onStream(chunk(1, "1\n2\n3\n4\n5\n6\n"));
    view.onEvent(finished(1, "ProviderError"));
    view.onEvent(started(2));
    // Its top is gone by: the block stays as it was, and (retrying) follows it.
    expect(rows()).toEqual(["", "⏺ 1", "  2", "  3", "  4", "  5", "  6", "  (retrying)"]);
  });
});

describe("the input box during a turn", () => {
  /** A box row 60 columns wide holding `text`, as the prompt draws it. */
  const boxed = (text: string) => `│ ${text.padEnd(COLUMNS - 4)} │`;
  const SPIN = "· Thinking… (0s · esc to interrupt)";

  test("stays under the spinner, below a reply streaming, with the cursor in it", () => {
    const { view, output, rows } = viewOn();
    const editor = new LineEditor({ columns: () => COLUMNS, hint: HINT.trim() });
    view.turn(true);
    view.input(editor);
    view.onStream(chunk(1, "Once upon\na"));
    expect(rows()).toEqual(["", "⏺ Once upon", "  a", SPIN, TOP, boxed(">"), BOTTOM, HINT]);
    editor.set("also blue");
    view.refresh();
    expect(rows().slice(-4)).toEqual([TOP, boxed("> also blue"), BOTTOM, HINT]);
    // The cursor is after the text, on the box's row, and shown there.
    expect(screen(output.text, COLUMNS).cursor).toEqual({ row: 5, col: 13 });
    expect(screen(output.text, COLUMNS).modes.at(-1)).toBe("?25h");
    // A line printed for good lands above the live rows, which come back whole.
    view.echo("also blue");
    expect(rows()).toEqual(["", "⏺ Once upon", "> also blue", "  a", SPIN, TOP, boxed("> also blue"), BOTTOM, HINT]);
    view.turn(false);
    // The box stays as the turn ends, where the prompt coming next draws the same box.
    const box = [TOP, boxed("> also blue"), BOTTOM, HINT];
    expect(rows()).toEqual(["", "⏺ Once upon", "> also blue", "  a", "", ...box]);
    expect(screen(output.text, COLUMNS).modes.at(-1)).toBe("?25h");
  });

  test("goes while a prompt has the terminal and comes back after it", () => {
    const { view, output, rows } = viewOn();
    const editor = new LineEditor({ columns: () => COLUMNS, hint: HINT.trim() });
    view.turn(true);
    view.input(editor);
    view.active(true);
    const live = liveRows(output);
    live.draw(["? Run color.yaml Approve (Use arrow keys)"], null);
    expect(rows()).toEqual(["? Run color.yaml Approve (Use arrow keys)"]);
    live.stage(["? Run color.yaml Approve"]);
    live.set([], null);
    view.active(false, true);
    expect(rows()).toEqual(["? Run color.yaml Approve", SPIN, TOP, boxed(">"), BOTTOM, HINT]);
    view.turn(false);
  });

  test("leaves the reply room on a short screen: the box and spinner stay, the block's top is printed", () => {
    const { view, output, rows } = viewOn(12);
    const editor = new LineEditor({ columns: () => COLUMNS, hint: HINT.trim() });
    view.turn(true);
    view.input(editor);
    view.onStream(chunk(1, "1\n2\n3\n4\n5\n6\n7\n8\nnine"));
    const ups = [...output.text.matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(Math.max(0, ...ups)).toBeLessThanOrEqual(11);
    expect(rows().slice(-7)).toEqual(["  8", "  nine", SPIN, TOP, boxed(">"), BOTTOM, HINT]);
    view.turn(false);
  });

  test("keeps within the screen with a paste taller than it, the box cut around its cursor", () => {
    const { view, output, rows } = viewOn(12);
    const editor = new LineEditor({ columns: () => COLUMNS, rows: () => 12, hint: HINT.trim() });
    // Typed, not pasted: a draft's text never collapses into a token.
    editor.set(["word ".repeat(300)]);
    view.turn(true);
    view.input(editor);
    view.onStream(chunk(1, "1\n2\n3\n4\nfive"));
    const ups = [...output.text.matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(Math.max(0, ...ups)).toBeLessThanOrEqual(11);
    expect(rows().at(-8)).toStartWith("╭─ ↑ ");
    expect(rows().slice(-2)).toEqual([BOTTOM, HINT]);
    view.turn(false);
  });

  test("keeps its live rows within the screen when the box alone is taller, dropping its top", () => {
    const { view, output } = viewOn(12);
    // No height given: the box folds onto every row it needs.
    const editor = new LineEditor({ columns: () => COLUMNS, hint: HINT.trim() });
    // Typed, not pasted: a draft's text never collapses into a token.
    editor.set(["word ".repeat(300)]);
    view.turn(true);
    view.input(editor);
    const ups = [...output.text.matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(Math.max(0, ...ups)).toBeLessThanOrEqual(10);
    view.refresh();
    const later = [...output.text.matchAll(/\x1b\[(\d+)A/g)].map((match) => Number(match[1]));
    expect(Math.max(0, ...later)).toBeLessThanOrEqual(10);
    view.turn(false);
  });

  test("behind another screen nothing is written; once it is gone, all of it is, in order", () => {
    const { view, output, rows } = viewOn();
    view.turn(true);
    view.active(true, false, true);
    const before = output.text;
    view.print("a child said hi\n");
    view.turn(false);
    expect(output.text).toBe(before);
    view.active(false, false, true);
    expect(rows()).toEqual(["a child said hi"]);
  });

  test("what a long time behind another screen printed goes out in one write, each row once", () => {
    const { view, output } = viewOn();
    view.active(true, false, true);
    for (let i = 0; i < 200_000; i++) view.print(`${i}\n`);
    expect(output.writes).toBe(0);
    view.active(false, false, true);
    expect(output.writes).toBe(1);
    const shown = [...output.text.matchAll(/\d+(?=\x1b\[K)/g)].map(([row]) => row);
    expect(shown).toEqual(Array.from({ length: 200_000 }, (_, i) => `${i}`));
  });
});

describe("the live rows' frames", () => {
  const SPIN = "· Thinking… (0s · esc to interrupt)";
  const boxed = (text: string) => `│ ${text.padEnd(COLUMNS - 4)} │`;
  /** What each write from here on writes, as `output` collects it. */
  const recorder = (output: FakeOutput) => {
    const writes: string[] = [];
    const write = output.write.bind(output);
    output.write = ((chunk: unknown, ...rest: unknown[]) => {
      writes.push(String(chunk));
      return (write as (...args: unknown[]) => boolean)(chunk, ...rest);
    }) as typeof output.write;
    return writes;
  };

  test("each frame is one write, wrapped in synchronized output, and each call draws one", () => {
    const { view, output } = viewOn();
    const writes = recorder(output);
    view.turn(true);
    view.onStream(chunk(1, "one\ntw"));
    view.onStream(chunk(1, "o"));
    const status = { run: "r1", seq: 1, log: "l", status: "succeeded" as const, output: "ok" };
    view.report(reported(status));
    expect(writes).toHaveLength(4);
    for (const write of writes) {
      expect(write.startsWith(SYNC_ON)).toBe(true);
      expect(write.endsWith(SYNC_OFF)).toBe(true);
    }
  });

  test("a spinner tick rewrites only the spinner row, and clears nothing below", async () => {
    const { view, clock, output } = viewOn();
    const editor = new LineEditor({ columns: () => COLUMNS, hint: HINT.trim() });
    view.input(editor);
    view.turn(true);
    view.onStream(chunk(1, "Once upon\na time"));
    const writes = recorder(output);
    await clock.advance(250);
    expect(writes).toHaveLength(1);
    const tick = writes[0]!.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
    // Up to the spinner's row, the row, and down again to the box's cursor.
    expect(tick.trimEnd()).toBe("\r✢ Thinking… (0s · esc to interrupt)");
    expect(writes[0]).not.toContain("\x1b[J");
  });

  test("a long reply streamed in 200 pieces never clears below, and writes each line once", () => {
    const { view, output, rows } = viewOn(16);
    const editor = new LineEditor({ columns: () => COLUMNS, rows: () => 16, hint: HINT.trim() });
    view.input(editor);
    view.turn(true);
    const lines = Array.from({ length: 40 }, (_, i) => `line ${String(i + 1).padStart(3, "0")}`);
    const text = `${lines.join("\n")}\n`;
    const writes = recorder(output);
    const size = Math.ceil(text.length / 200);
    for (let at = 0; at < text.length; at += size) {
      view.onStream(chunk(1, text.slice(at, at + size)));
    }
    expect(writes.length).toBeGreaterThan(150);
    for (const write of writes) expect(write).not.toContain("\x1b[J");
    // A line is written whole once: as it ends, where it was streaming. Printed for good as the
    // reply outgrows the screen, it stays where it is.
    const all = writes.join("");
    for (const line of lines) expect(all.split(line).length - 1).toBe(1);
    view.onEvent(finished(1));
    view.turn(false);
    expect(rows().filter((row) => row.includes("line ")).map((row) => row.slice(2))).toEqual(lines);
  });

  test("the box, its hint and the run list are the same at the prompt and mid-reply", async () => {
    const { view, output, rows } = viewOn();
    const input = new FakeInput({ tty: true });
    stdin = input;
    const onActive = (active: boolean, printed: boolean) => view.active(active, printed);
    const terminal = new Terminal({ input, output, onActive });
    const row = { key: "r1", text: "r1  color.yaml  ● running · 3s" };
    const list = { rows: () => [row], hint: "↓ runs" };
    const editor = terminal.lineEditor({ hint: view.hint, list });
    // Between turns the view keeps the box, as the chat leaves it.
    view.input(editor);
    const read = terminal.readLine("You:", { frame: true, escape: true, editor });
    await tick();
    const atPrompt = rows();
    expect(atPrompt).toEqual([TOP, boxed(">"), BOTTOM, HINT, "  r1  color.yaml  ● running · 3s"]);
    const before = output.text.length;
    input.write("hi\r");
    expect(await read).toEqual({ value: "hi" });
    view.turn(true);
    expect(rows()).toEqual(["> hi", SPIN, ...atPrompt]);
    // Neither the prompt ending nor the turn starting cleared the screen below.
    expect(output.text.slice(before)).not.toContain("\x1b[J");
    view.turn(false);
    expect(rows()).toEqual(["> hi", ...atPrompt]);
  });
});

describe("Ctrl-L", () => {
  const SPIN = "· Thinking… (0s · esc to interrupt)";
  const boxed = (text: string) => `│ ${text.padEnd(COLUMNS - 4)} │`;

  test("at the prompt and mid-reply draws each live row again in place, once", async () => {
    const { view, output, rows } = viewOn();
    const input = new FakeInput({ tty: true });
    stdin = input;
    const onActive = (active: boolean, printed: boolean) => view.active(active, printed);
    const terminal = new Terminal({ input, output, onActive });
    const list = { rows: () => [{ key: "r1", text: "r1  color.yaml" }], hint: "↓ runs" };
    const editor = terminal.lineEditor({ hint: view.hint, list });
    view.print("earlier\n");
    view.input(editor);
    /**
     * Press Ctrl-L, and check it wrote one frame that goes up to the live rows' top, clears below
     * and holds each row of `live` once, the transcript above it left where it was.
     */
    const press = async (live: string[]) => {
      const shown = rows();
      expect(shown[0]).toBe("earlier");
      expect(shown.slice(-live.length)).toEqual(live);
      const before = { text: output.text.length, writes: output.writes };
      input.write(CTRL_L);
      await tick();
      const text = output.text.slice(before.text);
      expect(output.writes).toBe(before.writes + 1);
      expect(text.startsWith(SYNC_ON)).toBe(true);
      expect(text.endsWith(SYNC_OFF)).toBe(true);
      expect(text).toMatch(/^\x1b\[\?2026h\x1b\[\?25l\x1b\[\d+A\r\x1b\[K\x1b\[2G\x1b\[J/);
      expect(text).not.toContain("\x1b[2J");
      expect(text).not.toContain("\x1b[3J");
      const plain = text.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
      expect(plain).not.toContain("earlier");
      for (const row of live) expect(plain.split(row.trim())).toHaveLength(2);
      expect(rows()).toEqual(shown);
      expect(screen(output.text, COLUMNS).scrollback).toEqual([]);
    };
    const read = terminal.readLine("You:", { frame: true, escape: true, editor });
    input.write("hi");
    await tick();
    await press([TOP, boxed("> hi"), BOTTOM, HINT, "  r1  color.yaml"]);
    input.write(ENTER);
    expect(await read).toEqual({ value: "hi" });
    // Mid-reply, as the chat runs a turn: the box under the spinner takes the keys.
    const keys = new AbortController();
    terminal.watchKeys(keys.signal, () => {}, (key) => {
      editor.key(key);
      view.refresh();
      return true;
    });
    view.turn(true);
    view.onStream(chunk(1, "Once upon\na dragon"));
    input.write("more");
    await tick();
    const reply = ["⏺ Once upon", "  a dragon", SPIN];
    await press([...reply, TOP, boxed("> more"), BOTTOM, HINT, "  r1  color.yaml"]);
    // In the box, below the transcript that stayed above the reply.
    const top = rows().indexOf(reply[0]!);
    expect(screen(output.text, COLUMNS).cursor).toEqual({ row: top + 4, col: 8 });
    // The next frame goes on from there, rewriting only what changed.
    view.onStream(chunk(1, " slept"));
    const slept = ["⏺ Once upon", "  a dragon slept", SPIN];
    expect(rows().slice(0, top + 3)).toEqual(["earlier", "> hi", "", ...slept]);
    keys.abort();
    view.turn(false);
  });
});

describe("the user's lines", () => {
  test("are on a gray band across the width, the > bold, wrapped rows banded too", () => {
    const { view, output, rows } = viewOn();
    view.echo(`${"word ".repeat(15)}end`);
    const band = "\x1b[48;5;237;38;5;252m";
    const written = output.text.split("\r\n").filter((row) => row.includes(band));
    expect(written).toHaveLength(2);
    expect(written[0]).toContain(`${band}\x1b[1m>\x1b[22m word word`);
    for (const row of written) expect(cells(row.slice(row.indexOf(band)))).toBe(COLUMNS);
    expect(rows()).toEqual([`> ${"word ".repeat(11).trim()}`, `${"word ".repeat(4)}end`]);
  });

  test("are plain `> text` with NO_COLOR", () => {
    const output = Object.assign(new FakeOutput({ columns: COLUMNS }), { isTTY: true });
    const env = (name: string) => (name === "NO_COLOR" ? "1" : undefined);
    const view = new ChatView(output, env, manualClock());
    view.echo("hello there");
    expect(output.text).toContain("> hello there\x1b[K");
    expect(output.text.replace(/\x1b\[\?[0-9]+[hl]|\x1b\[K|\r|\n/g, "")).toBe("> hello there");
  });
});

describe("the run list", () => {
  const status = (fields: Partial<ChildStatus>): ChildStatus => ({ run: "r1", seq: 1, log: "l", status: "running", ...fields });
  const children: LiveChild[] = [
    { id: "r1", name: "color.yaml", since: 0, status: status({}), inboxes: [], hostOnly: [] },
    { id: "r2", name: "ask.yaml", since: 5_000, status: status({ status: "waiting", asks: [{ call: "c", question: "?" }] }), inboxes: [], hostOnly: [] },
    { id: "r10", name: "notes.yaml", since: 0, status: status({ status: "waiting", waits: [{ tool: "take", settled: false }] }), inboxes: ["m"], hostOnly: [] },
    { id: "r11", name: "nap.yaml", since: 0, status: status({ status: "waiting", waits: [{ tool: "sleep", settled: false }] }), inboxes: [], hostOnly: [] },
  ];

  test("has a row per run, its columns lined up, coloured by what the run does", () => {
    const out = { isTTY: true };
    const rows = runRows(children, 72_000, 60, out, () => undefined);
    expect(rows.map((row) => row.replace(/\x1b\[[0-9;]*m/g, ""))).toEqual([
      "r1   color.yaml  ● running · 1m12s",
      "r2   ask.yaml    ● asks · 1m07s",
      "r10  notes.yaml  ● waits for a message · 1m12s",
      "r11  nap.yaml    ● waits · 1m12s",
    ]);
    expect(rows[0]).toContain("\x1b[36m● running");
    expect(rows[1]).toContain("\x1b[33m● asks");
    expect(rows[3]).toContain("\x1b[2m● waits");
  });

  test("is plain with NO_COLOR, and each row is cut to the width", () => {
    const rows = runRows(children.slice(0, 1), 0, 20, { isTTY: true }, (name) => (name === "NO_COLOR" ? "1" : undefined));
    expect(rows).toEqual(["r1  color.yaml  ● ru"]);
  });
});

describe("the view's helpers", () => {
  test("richChat needs stdin, stdout and stderr on a TTY and NO_COLOR unset", () => {
    const io = (stdout: boolean, noColor = false): CliIo => ({
      stdin: new FakeInput({ tty: true }),
      stderrStream: Object.assign(new FakeOutput(), { isTTY: true }),
      stdout: { write: async () => {}, isTTY: stdout },
      stderr: { write: async () => {}, isTTY: true },
      env: envWith(noColor ? { NO_COLOR: "1" } : {}),
    });
    expect(richChat(io(true))).toBe(true);
    expect(richChat(io(false))).toBe(false);
    expect(richChat(io(true, true))).toBe(false);
  });

  test("shortArgs shows a path, flow or run bare and other values short", () => {
    expect(shortArgs({ path: "a.yaml", inputs: { n: 1, tags: ["x"] } })).toBe('a.yaml, {n: 1, tags: ["x"]}');
    expect(shortArgs({ flow: "a.yaml", run: "r1", text: "hi" })).toBe('a.yaml, r1, "hi"');
    expect(shortArgs({ content: "y".repeat(60) })).toBe(`"${"y".repeat(38)}…"`);
    expect(shortArgs(null)).toBe("");
  });

  test("summary joins lines and keeps to two rows", () => {
    expect(summary("ok\ninputs:\n  a: int\n  b: str\n\nnext", 60)).toEqual(["ok · inputs: a: int, b: str · next"]);
    expect(summary("x ".repeat(50), 20)).toEqual(["x x x x x x x x x x", "x x x x x x x x x x…"]);
  });

  test("summary shows a JSON record's fields, a null one and an empty list left out", () => {
    const written = JSON.stringify({ written: true, path: "a.yaml", reason: null, run_start_tools: [] });
    expect(summary(written, 60)).toEqual(["written: true · path: a.yaml"]);
  });

  test("summary leaves out a check's template: false, and shows a flow template's holes", () => {
    const check = { ok: true, name: "hello", inputs: [], run_start_tools: [], error: null };
    expect(summary(JSON.stringify({ ...check, template: false, holes: [] }), 60)).toEqual(["ok: true · name: hello"]);
    const template = { ...check, name: null, template: true, holes: [{ name: "who", filled_by: null }] };
    expect(summary(JSON.stringify(template), 80)).toEqual(['ok: true · template: true · holes: [{name: "who", filled_by: null}]']);
    expect(summary(JSON.stringify({ written: false, path: "a.yaml" }), 60)).toEqual(["written: false · path: a.yaml"]);
  });
});

/** A reply streamed in `chunks`. */
function streamed(...chunks: string[]): ScriptedReply {
  const text = chunks.join("");
  const deltas = chunks.map((chunk) => new TextDelta(0, chunk));
  return [...deltas, new PartDone(0, new TextPart(text)), new Finish({ reason: "stop" })];
}

const HELLO = `id: hello
name: hello
input:
  name: !str
nodes:
  greet:
    kind: code
    input:
      name: \${input.name}
    output: !str
    code: |
      return "Hi " + inputs["name"];
output: \${greet.output}
`;

describe("a session on a terminal", () => {
  /** Run the hello session: check, start once approved, wait, and a streamed reply. */
  async function hello(noColor: boolean): Promise<{ rows: string[]; text: string }> {
    writeFileSync(join(root, "hello.yaml"), HELLO);
    const { io, stdin, output, rows } = terminalIo({ noColor });
    const script: ScriptedReply[] = [
      callReply(["check_flow", { path: "hello.yaml" }, "c1"]),
      callReply(["flows_start", { flow: "hello.yaml", inputs: { name: "Ada" } }, "c2"]),
      callReply(["flows_wait", { run: "r1", seconds: 30 }, "c3"]),
      streamed("hello ran and ", "returned **Hi Ada**."),
    ];
    const model = new AnsweringModel((_, count) => script[count - 1] ?? textReply("noted"));
    const chatting = runChat(io, model, undefined, { ticker: manualClock() });
    const prompt = noColor ? "> You:" : "│ >";
    await until(() => rows().some((line) => line.startsWith(prompt)));
    stdin.write(`run hello for Ada${ENTER}`);
    await until(() => output.text.includes("Run hello.yaml"));
    await readable();
    stdin.write(ENTER);
    // The turn ends once the chat has named itself, its spinner gone.
    const ended = () =>
      model.named.length === 1 && !rows().some((line) => line.includes("Thinking…"));
    await until(() => ended() && rows().some((line) => line.startsWith(prompt)));
    stdin.write(`/exit${ENTER}`);
    expect(await chatting).toBe(0);
    const shown = rows();
    return { rows: shown.slice(shown.findIndex((line) => line.includes("run hello for Ada"))), text: output.text };
  }

  /** The text of the approval card. */
  const CARD = [
    "Starts hello.yaml in the background.",
    'inputs: {"name":"Ada"}',
    "node kinds: code",
    "runs code on this machine (CODE nodes)",
    "an approval for this chat doesn't cover changes to the files the code imports",
  ];

  test(
    "draws tool lines, the approval, and the streamed reply in colour",
    async () => {
      const { rows } = await hello(false);
      expect(rows).toEqual([
        "> run hello for Ada",
        "",
        "⏺ check_flow(hello.yaml)",
        `  ⎿  ok: true · name: hello · inputs: [{name: "name", ty…`,
        '⏺ flows_start(hello.yaml, {name: "Ada"})',
        `╭─ Run hello.yaml ${"─".repeat(41)}╮`,
        ...CARD.slice(0, 4).map(row),
        row("an approval for this chat doesn't cover changes to the"),
        row("  files the code imports"),
        BOTTOM,
        "? Run hello.yaml Approve",
        // Of several fields, each takes at most half the row: the log's path is cut.
        expect.stringMatching(/^ {2}⎿ {2}run: r1 · status: running · log: \S+…$/),
        "⏺ flows_wait(r1, 30)",
        expect.stringMatching(/^ {2}⎿ {2}run: r1 · log: \S+… · at: \d+ ·$/),
        "     status: succeeded · output: Hi Ada",
        "",
        "⏺ hello ran and returned Hi Ada.",
        "",
        "> /exit",
        "session ended",
      ]);
    },
    TIMEOUT,
  );

  test(
    "a line being typed as an approval opens, or text typed into one, starts nothing",
    async () => {
      writeFileSync(join(root, "hello.yaml"), HELLO);
      const { io, stdin, output, rows } = terminalIo();
      const start = (id: string) => callReply(["flows_start", { flow: "hello.yaml", inputs: { name: "Ada" } }, id]);
      const gate = Promise.withResolvers<void>();
      const script: (ScriptedReply | Promise<ScriptedReply>)[] = [
        gate.promise.then(() => start("c1")),
        textReply("Not started."),
        start("c2"),
        textReply("Not started either."),
      ];
      const requests: Request[] = [];
      const model = new StepModel((request) => {
        if (namingRequest(request)) return textReply("A chat");
        requests.push(request);
        return script[requests.length - 1] ?? textReply("noted");
      });
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`run hello${ENTER}`);
      await until(() => rows().some((line) => line.includes("Thinking")));
      // The box holds a line as the card opens: what is left of the line answers nothing.
      stdin.write("and say whe");
      await until(() => rows().some((line) => line.startsWith("│ > and say whe ")));
      gate.resolve();
      const bare = ["   Approve", "   Always approve this flow in this chat", "   Reject"];
      await until(() => rows().includes("? Run hello.yaml (Use arrow keys)"));
      expect(rows().slice(-3)).toEqual(bare);
      await readable();
      stdin.write(`re it ran${ENTER}`);
      await until(() => rows().at(-1) === "Nothing is selected: move to a choice with the arrow keys");
      expect(rows().slice(-4, -1)).toEqual(bare);
      stdin.write(UP + ENTER);
      await until(() => rows().includes("⏺ Not started.") && rows().some((line) => line.startsWith("│ > and say whe ")));
      // With nothing typed as it opens, its first choice is selected until a letter comes.
      stdin.write(`n try again${ENTER}`);
      await until(() => rows().includes("? Run hello.yaml (Type a choice or use arrow keys)"));
      expect(rows().slice(-3)).toEqual([" » Approve", ...bare.slice(1)]);
      await readable();
      stdin.write(`no, wait${ENTER}`);
      await until(() => rows().some((line) => line.startsWith("Nothing is selected: type a choice")));
      expect(rows()).toContain("? Run hello.yaml no, wait");
      stdin.write(`${CTRL_U}rej${ENTER}`);
      await until(() => rows().includes("⏺ Not started either."));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      expect(requests[2]!.messages.filter((message) => message.role === "user").at(-1)!.text()).toContain("and say when try again");
      const results = requests[3]!.messages.filter((message) => message.role === "tool");
      for (const result of results) expect(JSON.stringify(result.parts)).toContain("rejected");
      expect(readdirSync(tmp).filter((name) => name.includes("-r1"))).toEqual([]);
      expect(output.text).not.toContain("status: running");
    },
    TIMEOUT,
  );

  test(
    "prints today's plain lines with NO_COLOR",
    async () => {
      const { rows, text } = await hello(true);
      expect(rows).toEqual([
        "> You: run hello for Ada",
        ...CARD.slice(0, 4),
        "an approval for this chat doesn't cover changes to the",
        "  files the code imports",
        "? Run hello.yaml Approve",
        "hello ran and returned **Hi Ada**.",
        "> You: /exit",
        "session ended",
      ]);
      expect(text).not.toContain("⏺");
      expect(text).not.toContain("╭");
    },
    TIMEOUT,
  );
});

/**
 * A model whose first reply streams "Once upon", then waits for `open` before it ends; each later
 * reply is "Short.". The call naming the chat is kept apart (`named`) and answered `A chat`, so
 * `requests` holds only the replies, whenever the naming call comes.
 */
class GatedModel implements ChatModel {
  readonly provider = "xai";
  readonly model = "grok-4.3";
  readonly requests: Request[] = [];
  readonly named: Request[] = [];
  readonly #gate = Promise.withResolvers<void>();
  readonly open = () => this.#gate.resolve();

  stream(request: Request, options: { signal?: AbortSignal } = {}): EventStream {
    if (namingRequest(request)) {
      this.named.push(request);
      return new ScriptedModel([textReply("A chat")], this).stream(request, options);
    }
    this.requests.push(request);
    const first = this.requests.length === 1;
    const gate = this.#gate.promise;
    async function* events() {
      if (first) {
        yield new TextDelta(0, "Once upon");
        await gate;
        yield new TextDelta(0, " a time.");
      }
      const text = first ? "Once upon a time." : "Short.";
      if (!first) yield new TextDelta(0, text);
      yield new PartDone(0, new TextPart(text));
      yield new Finish({ reason: "stop" });
    }
    return new EventStream(events());
  }
}

/** Whether a request's messages hold `text` in a user message. */
const asked = (request: Request, text: string) =>
  request.messages.some((message) => message.role === "user" && message.text().includes(text));

/** Wait past readline's escape timeout, so a lone Escape written before arrives as the Escape key. */
const pastEscape = () => new Promise((resolve) => setTimeout(resolve, 600));

describe("the input box while a reply runs", () => {
  test(
    "draws a chunk of keys typed into it once, not once per key",
    async () => {
      const { io, stdin, output, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      const before = output.writes;
      // 37 full rows of 54, then the last two.
      stdin.write("x".repeat(2000));
      await until(() => rows().includes(row("  xx")));
      expect(output.writes - before).toBeLessThan(5);
      model.open();
      await until(() => rows().at(-1) === HINT && !rows().some((line) => line.includes("Thinking")));
      stdin.write(`\x15/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "stays up under the spinner, and a line entered there steers the reply at once",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      // The box is under the spinner, which names the model, ready for a line.
      const spinner = "· Thinking… (0s · esc to interrupt · env:XAI_API_KEY/grok-4.";
      expect(rows().slice(-5)).toEqual([spinner, TOP, row(">"), BOTTOM, HINT]);
      stdin.write("make it short");
      await until(() => rows().includes(row("> make it short")));
      stdin.write(ENTER);
      await until(() => rows().includes("> make it short"));
      // The reply hasn't ended: the line went to the inbox while it ran, and it reads it next.
      expect(model.requests.length).toBe(1);
      model.open();
      await until(() => model.requests.length === 2 && rows().includes("⏺ Short."));
      expect(asked(model.requests[1]!, "make it short")).toBe(true);
      await until(() => rows().at(-1) === HINT && !rows().some((line) => line.includes("Thinking")));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      const shown = rows();
      expect(shown.slice(shown.indexOf("> tell me a story"))).toEqual([
        "> tell me a story",
        "",
        // Printed for good above the reply's line still streaming, which goes on below it.
        "> make it short",
        "⏺ Once upon a time.",
        "",
        "⏺ Short.",
        "",
        "> /exit",
        "session ended",
      ]);
    },
    TIMEOUT,
  );

  test(
    "a line entered while the assistant waits on a run ends the wait early, and its next model call reads it",
    async () => {
      const gate = join(tmp, "gate");
      writeFileSync(join(root, "slow.yaml"), slowFlow(gate));
      const { io, stdin, output, rows } = terminalIo();
      const script: ScriptedReply[] = [
        callReply(["flows_start", { flow: "slow.yaml", inputs: {} }, "c1"]),
        callReply(["flows_wait", { run: "r1", seconds: 60 }, "c2"]),
        textReply("Stopped waiting."),
      ];
      const model = new AnsweringModel((_, count) => script[count - 1] ?? textReply("noted"));
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`start slow${ENTER}`);
      await until(() => output.text.includes("Run slow.yaml"));
      await readable();
      stdin.write(ENTER);
      await until(() => rows().includes("⏺ flows_wait(r1, 60)"));
      stdin.write(`never mind${ENTER}`);
      await until(() => rows().includes("⏺ Stopped waiting."));
      // The run still runs: the wait ended for the line, which the next call reads after its result.
      const read = model.requests[2]!;
      const results = read.messages.filter((message) => message.role === "tool");
      const waited = JSON.parse((results[1]!.parts[0] as unknown as { content: string }).content);
      expect(waited).toMatchObject({ run: "r1", status: "running" });
      expect(read.messages.at(-1)!.text()).toBe("never mind");
      writeFileSync(gate, "");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

/** A flow whose one CODE node returns once the file `gate` exists, after 10 seconds at most. */
const slowFlow = (gate: string) => `id: slow
name: slow
nodes:
  nap:
    kind: code
    output: !str
    code: |
      const fs = await import("node:fs");
      const cap = Date.now() + 10000;
      while (!fs.existsSync(${JSON.stringify(gate)}) && Date.now() < cap) await new Promise((wake) => setTimeout(wake, 5));
      return "rested";
output: \${nap.output}
`;

describe("the first line of a chat", () => {
  test(
    "repaints the box in place from Enter through the reply's start, clearing nothing below",
    async () => {
      const { io, stdin, output, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      const before = output.text.length;
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      expect(output.text.slice(before)).not.toContain("\x1b[J");
      model.open();
      const idle = () => rows().at(-1) === HINT && !rows().some((line) => line.includes("Thinking"));
      await until(idle);
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      // /exit at the prompt takes the box down: what the chat prints after it draws no box.
      expect(output.text.slice(output.text.lastIndexOf("session ended"))).not.toContain("╭");
      expect(rows().at(-1)).toBe("session ended");
    },
    TIMEOUT,
  );
});

describe("the command menu", () => {
  /** The menu's row for `name` and its description, without its styles. */
  const menuRow = (name: string, description: string) => `  ${name.padEnd(11)}${description}`;
  const MODEL = menuRow("/model", "Choose the model for the next replies");
  const QUIT = menuRow("/quit", "Leave the chat");

  test(
    "/ lists the chat's commands at the prompt, and Enter runs the highlighted one",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const offered = async () => ({ models: [{ connection: "env:XAI_API_KEY", provider: "xai", model: "grok-4" }], failed: [] });
      const chatting = runChat(io, new GatedModel(), undefined, {
        ticker: manualClock(),
        modelChoices: offered,
      });
      await until(() => rows().includes(HINT));
      stdin.write("/");
      await until(() => rows().includes(QUIT));
      // Above the box, its hint under it.
      expect(rows().slice(-9)).toEqual([
        MODEL,
        menuRow("/provider", "Add a connection, or pick one by its provider"),
        menuRow("/resume", "Go on from an earlier chat in this folder"),
        menuRow("/exit", "Leave the chat"),
        QUIT,
        TOP,
        row("> /"),
        BOTTOM,
        HINT,
      ]);
      stdin.write(ENTER);
      await until(() => rows().some((line) => line.includes("Model for the next replies")));
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().includes(HINT));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "/ opens it while a reply runs: Esc closes it without withdrawing, and /exit typed whole runs",
    async () => {
      const { io, stdin, output, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write("/");
      await until(() => rows().includes(QUIT));
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows().includes(QUIT));
      expect(rows()).toContain(row("> /"));
      expect(output.text).not.toContain("withdrew");
      expect(output.text).not.toContain("stopping the reply");
      // Typed whole, Enter runs /exit as typed; it takes the box down once sent.
      stdin.write(`exit${ENTER}`);
      await until(() => rows().includes("> /exit") && !rows().includes(HINT));
      model.open();
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

describe("the command menu over the box", () => {
  const SPIN = "· Thinking… (0s · esc to interrupt)";
  const boxed = (text: string) => `│ ${text.padEnd(COLUMNS - 4)} │`;
  const COMMANDS = [
    { name: "/model", description: "Choose the model" },
    { name: "/exit", description: "Leave the chat" },
  ];
  const MENU = ["  /model  Choose the model", "  /exit   Leave the chat"];

  test("sits above the box at the prompt and mid-reply, the run list under it", async () => {
    const { view, output, rows } = viewOn();
    const input = new FakeInput({ tty: true });
    stdin = input;
    const onActive = (active: boolean, printed: boolean) => view.active(active, printed);
    const terminal = new Terminal({ input, output, onActive });
    const run = "  r1  color.yaml  ● running · 3s";
    const list = { rows: () => [{ key: "r1", text: run.trim() }], hint: "↓ runs" };
    const editor = terminal.lineEditor({ hint: view.hint, list, commands: COMMANDS });
    view.input(editor);
    const read = terminal.readLine("You:", { frame: true, escape: true, editor });
    input.write("/");
    await tick();
    expect(rows()).toEqual([...MENU, TOP, boxed("> /"), BOTTOM, HINT, run]);
    expect(screen(output.text, COLUMNS).cursor).toEqual({ row: 3, col: 5 });
    // The typed slash is bold in each name.
    expect(editor.lines()[1]).toContain("\x1b[1m/\x1b[22mexit");
    input.write(ESCAPE);
    await pastEscape();
    input.write("\x15hi\r");
    expect(await read).toEqual({ value: "hi" });
    // Mid-reply, as the chat runs a turn: the menu goes between the spinner and the box.
    const keys = new AbortController();
    terminal.watchKeys(keys.signal, () => {}, (key) => {
      editor.key(key);
      view.refresh();
      return true;
    });
    view.turn(true);
    input.write("/");
    await tick();
    expect(rows()).toEqual(["> hi", SPIN, ...MENU, TOP, boxed("> /"), BOTTOM, HINT, run]);
    expect(screen(output.text, COLUMNS).cursor).toEqual({ row: 5, col: 5 });
    // Ctrl-L draws the menu again with the rest, in place.
    const before = output.text.length;
    input.write(CTRL_L);
    await tick();
    const again = output.text.slice(before).replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
    for (const each of MENU) expect(again).toContain(each.trim());
    expect(rows()).toEqual(["> hi", SPIN, ...MENU, TOP, boxed("> /"), BOTTOM, HINT, run]);
    keys.abort();
    view.turn(false);
  });
  test("capped to a short screen mid-reply, it leaves the spinner and reply drawn", async () => {
    const { view, output, rows } = viewOn(16);
    const input = new FakeInput({ tty: true });
    stdin = input;
    const onActive = (active: boolean, printed: boolean) => view.active(active, printed);
    const terminal = new Terminal({ input, output, onActive });
    const many = Array.from({ length: 12 }, (_, i) => ({ name: `/c${i}`, description: "" }));
    const list = { rows: () => [{ key: "r1", text: "r1  color.yaml" }], hint: "↓ runs" };
    const editor = terminal.lineEditor({ hint: view.hint, list, commands: many });
    view.input(editor);
    const keys = new AbortController();
    terminal.watchKeys(keys.signal, () => {}, (key) => {
      editor.key(key);
      view.refresh();
      return true;
    });
    view.turn(true);
    view.onStream(chunk(1, "Once upon"));
    input.write("/");
    await tick();
    // Sixteen rows: the menu keeps `LIST_MARGIN` rows free, for the reply and the spinner.
    const menu = [...Array.from({ length: 6 }, (_, i) => `  /c${i}`), "  +6 more"];
    const box = [TOP, boxed("> /"), BOTTOM, HINT, "  r1  color.yaml"];
    expect(rows().slice(-14)).toEqual(["⏺ Once upon", SPIN, ...menu, ...box]);
    // The reply's line is still live, not printed for good above the live rows.
    expect(output.text.split("Once upon").length - 1).toBe(1);
    keys.abort();
    view.turn(false);
  });
});

describe("the input box after a line is entered while a reply runs", () => {
  test(
    "/exit there takes the box down, and keys after it go nowhere",
    async () => {
      const { io, stdin, output, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`/exit${ENTER}`);
      await until(() => rows().includes("> /exit") && !rows().includes(HINT));
      stdin.write(`abc${ENTER}`);
      await new Promise((resolve) => setTimeout(resolve, 50));
      model.open();
      expect(await chatting).toBe(0);
      expect(output.text).not.toContain("abc");
      expect(rows().at(-1)).toBe("session ended");
    },
    TIMEOUT,
  );

  test(
    "Esc takes a line just entered back into the box, and the reply never reads it",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`make it short${ENTER}${ESCAPE}`);
      await until(() => rows().includes("(withdrew 1 message; back in the prompt)"));
      expect(rows()).toContain(row("> make it short"));
      model.open();
      await until(() => rows().at(-1) === HINT && !rows().some((line) => line.includes("Thinking")));
      expect(model.requests.some((request) => asked(request, "make it short"))).toBe(false);
      stdin.write(`\x15/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

describe("a line queued in the input box while a reply runs", () => {
  const SPINNER = "· Thinking… (0s · esc to interrupt · env:XAI_API_KEY/grok-4.";
  /** Alt+Enter, as a terminal sends it: Enter merged with an Escape. */
  const ALT_ENTER = `${ESCAPE}${ENTER}`;
  const queuedRow = (text: string) => `  queued: ${text}`;
  /** The texts of a request's user messages. */
  const userTexts = (request: Request) =>
    request.messages.filter((message) => message.role === "user").map((message) => message.text());
  const chatRecords = () => readRunLog(join(tmp, "chat.jsonl")).map((envelope) => envelope.record);

  /** Start a chat on a GatedModel and have its first reply streaming, the box under it. */
  async function replying() {
    const { io, stdin, rows } = terminalIo();
    const model = new GatedModel();
    const chatting = runChat(io, model, undefined, { ticker: manualClock() });
    await until(() => rows().includes(HINT));
    stdin.write(`tell me a story${ENTER}`);
    await until(() => rows().includes("⏺ Once upon"));
    return { stdin, rows, model, chatting };
  }

  /** A model whose n-th reply streams `part n`, then ends once `open(n)` or a cut lets it. */
  class Gates implements ChatModel {
    readonly provider = "xai";
    readonly model = "grok-4.3";
    readonly requests: Request[] = [];
    readonly #gates = Array.from({ length: 4 }, () => Promise.withResolvers<void>());
    open(n: number) {
      this.#gates[n - 1]!.resolve();
    }
    stream(request: Request, options: { signal?: AbortSignal } = {}): EventStream {
      if (namingRequest(request)) return new ScriptedModel([textReply("A chat")], this).stream(request, options);
      this.requests.push(request);
      const n = this.requests.length;
      const gate = this.#gates[n - 1]!.promise;
      const cut = new Promise((resolve) => options.signal?.addEventListener("abort", resolve, { once: true }));
      async function* events() {
        yield new TextDelta(0, `part ${n}`);
        await Promise.race([gate, cut]);
        yield new PartDone(0, new TextPart(`part ${n}`));
        yield new Finish({ reason: "stop" });
      }
      return new EventStream(events());
    }
  }

  test(
    "waits above the box, and the next turn reads every one in order, after the reply",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      // Alt+Enter, and Ctrl-X then Enter for a terminal without Alt.
      stdin.write(`then a poem${ALT_ENTER}and a joke${CTRL_X}${ENTER}`);
      await until(() => rows().includes(queuedRow("and a joke")));
      const box = [TOP, row(">"), BOTTOM, HINT];
      expect(rows().slice(-7)).toEqual([SPINNER, queuedRow("then a poem"), queuedRow("and a joke"), ...box]);
      model.open();
      await until(() => model.requests.length === 2 && prompting(rows()));
      // The reply never read them as steers: its one call is all it made.
      expect(userTexts(model.requests[0]!)).toEqual(["tell me a story"]);
      expect(userTexts(model.requests[1]!).slice(-2)).toEqual(["then a poem", "and a joke"]);
      const shown = rows();
      expect(shown.some((line) => line.startsWith("  queued:"))).toBe(false);
      expect(shown.slice(shown.indexOf("⏺ Once upon a time."), shown.indexOf("⏺ Short."))).toEqual([
        "⏺ Once upon a time.",
        "",
        "> then a poem",
        "> and a joke",
        "",
      ]);
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "leaves Enter steering the reply, and waits for the turn after it",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      stdin.write(`make it short${ENTER}`);
      await until(() => rows().includes("> make it short"));
      model.open();
      await until(() => model.requests.length === 3 && prompting(rows()));
      // The reply's next step reads the steer, and only the next turn the queued line.
      expect(asked(model.requests[1]!, "make it short")).toBe(true);
      expect(asked(model.requests[1]!, "add a moral")).toBe(false);
      expect(userTexts(model.requests[2]!).at(-1)).toBe("add a moral");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "comes back into the box with Up from its first row, a line each before what it holds, and Enter then steers it",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`use rhymes${ALT_ENTER}add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      stdin.write(`now${UP}`);
      await until(() => rows().includes(row("> use rhymes⏎add a moral⏎now")));
      expect(rows().some((line) => line.startsWith("  queued:"))).toBe(false);
      const withdrawn = chatRecords().filter((record) => record instanceof InboxWithdrawnRecord);
      const taken = withdrawn.map((record) => [record.inbox, record.events.length, record.chosen]);
      expect(taken).toEqual([["queued", 2, true]]);
      stdin.write(ENTER);
      model.open();
      await until(() => model.requests.length === 2 && prompting(rows()));
      expect(lastSaid(model.requests[1]!)).toBe("use rhymes\nadd a moral\nnow");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      // No turn read them from the queue.
      expect(model.requests).toHaveLength(2);
    },
    TIMEOUT,
  );

  test(
    "is deleted by taking it back with Up and clearing the box: no turn reads it",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`use rhymes${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("use rhymes")));
      stdin.write(UP);
      await until(() => rows().includes(row("> use rhymes")));
      stdin.write(CTRL_U);
      await until(() => rows().includes(row(">")));
      model.open();
      await until(() => prompting(rows()));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      expect(model.requests).toHaveLength(1);
      expect(model.requests.some((request) => asked(request, "use rhymes"))).toBe(false);
    },
    TIMEOUT,
  );

  test(
    "stays queued on Enter on an empty box, which sends nothing",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`use rhymes${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("use rhymes")));
      stdin.write(`${ENTER}${ENTER}`);
      await readable();
      expect(rows()).toContain(queuedRow("use rhymes"));
      expect(chatRecords().some((record) => record instanceof InboxWithdrawnRecord)).toBe(false);
      model.open();
      await until(() => model.requests.length === 2 && prompting(rows()));
      expect(asked(model.requests[0]!, "use rhymes")).toBe(false);
      expect(userTexts(model.requests[1]!).at(-1)).toBe("use rhymes");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "is refused while a command waits for the reply's end, staying in the box; one queued before has its turn first",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`/resume${ENTER}`);
      await until(() => rows().includes("(/resume once the reply ends)"));
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes("(not queued: /resume runs first; the line stays in the box)"));
      expect(rows()).toContain(row("> add a moral"));
      expect(rows().some((line) => line.startsWith("  queued:"))).toBe(false);
      model.open();
      await until(() => rows().includes("(no earlier yian chat in this folder to resume)") && prompting(rows()));
      expect(model.requests).toHaveLength(1);
      expect(rows()).toContain(row("> add a moral"));
      stdin.write(`\x15/exit${ENTER}`);
      expect(await chatting).toBe(0);
      const sent = chatRecords().filter((record) => record instanceof PoolCommitRecord && record.key === "__start__.queued");
      expect(sent).toEqual([]);
    },
    TIMEOUT,
  );

  test(
    "typed before a command, has its turn before the command runs, as the command's note says",
    async () => {
      const model = new Gates();
      const { io, stdin, rows } = terminalIo();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ part 1"));
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      stdin.write(`/resume${ENTER}`);
      await until(() => rows().includes("(/resume once the reply and the queued lines' turn end)"));
      model.open(1);
      await until(() => model.requests.length === 2);
      model.open(2);
      await until(() => rows().includes("(no earlier yian chat in this folder to resume)") && prompting(rows()));
      const shown = rows();
      expect(shown.indexOf("⏺ part 2")).toBeLessThan(shown.indexOf("(no earlier yian chat in this folder to resume)"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "is taken back by Esc too, with the lines sent, in the order sent: no turn starts on it",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`add a moral${ALT_ENTER}make it short${ENTER}`);
      await until(() => rows().includes("> make it short"));
      stdin.write(ESCAPE);
      await until(() => rows().includes("(withdrew 2 messages; back in the prompt)"));
      expect(rows()).toContain(row("> add a moral make it short"));
      expect(rows().some((line) => line.startsWith("  queued:"))).toBe(false);
      model.open();
      await until(() => prompting(rows()));
      expect(model.requests).toHaveLength(1);
      stdin.write(`\x15/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "is left by Ctrl-C, which stops the reply, for the next turn to read",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      stdin.write(CTRL_C);
      await until(() => rows().some((line) => line.startsWith("(interrupting the reply")));
      // It takes nothing back: the line still waits above the box.
      expect(rows()).toContain(queuedRow("add a moral"));
      expect(chatRecords().some((record) => record instanceof InboxWithdrawnRecord)).toBe(false);
      model.open();
      await until(() => model.requests.length === 2 && prompting(rows()));
      expect(userTexts(model.requests[1]!).at(-1)).toBe("add a moral");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "lets a second Ctrl-C soon after stop the turn it starts, rather than end the chat",
    async () => {
      const model = new Gates();
      const { io, stdin, rows } = terminalIo();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ part 1"));
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      const interrupting = () => rows().filter((line) => line.startsWith("(interrupting the reply")).length;
      stdin.write(CTRL_C);
      await until(() => interrupting() === 1);
      model.open(1);
      await until(() => model.requests.length === 2 && rows().includes("> add a moral"));
      // The queued turn starts as a line sent does: this press interrupts it.
      stdin.write(CTRL_C);
      await until(() => interrupting() === 2);
      model.open(2);
      await until(() => prompting(rows()));
      expect(rows()).not.toContain("chat cancelled");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "/exit takes it back and prints it as not sent, closes both inboxes, and no turn reads it",
    async () => {
      const { stdin, rows, model, chatting } = await replying();
      stdin.write(`add a moral${ALT_ENTER}`);
      await until(() => rows().includes(queuedRow("add a moral")));
      stdin.write(`/exit${ENTER}`);
      await until(() => rows().includes("(not sent: add a moral)"));
      model.open();
      expect(await chatting).toBe(0);
      const records = chatRecords();
      const closed = records.filter((record) => record instanceof InboxClosedRecord);
      expect(closed.map((record) => record.inbox)).toEqual(["owner_messages", "queued"]);
      expect(records.filter((record) => record instanceof InboxWithdrawnRecord).map((record) => record.inbox)).toEqual(["queued"]);
      expect(model.requests).toHaveLength(1);
      expect(rows().at(-1)).toBe("session ended");
    },
    TIMEOUT,
  );
});

describe("a paste into the input box while a reply runs", () => {
  test(
    "is one line, sent once on Enter, even when it holds /exit",
    async () => {
      const { io, stdin, output, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      // Bracketed paste is on while the box is up under the spinner.
      expect(screen(output.text, COLUMNS).modes.filter((mode) => mode.startsWith("?2004")).at(-1)).toBe("?2004h");
      stdin.write(`${PASTE_START}one\r/exit\rthree${PASTE_END}`);
      await until(() => rows().includes(row("> one⏎/exit⏎three")));
      expect(output.text).not.toContain("> one");
      stdin.write(ENTER);
      await until(() => rows().includes("> one⏎/exit⏎three"));
      model.open();
      await until(() => model.requests.length === 2 && rows().at(-1) === HINT);
      const said = model.requests[1]!.messages.filter((message) => message.role === "user").at(-1)!.text();
      expect(said).toBe("one\n/exit\nthree");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

/** A paste of `count` lines, as a terminal sends it, and the text it reaches the chat as. */
const pastedLines = (count: number) =>
  Array.from({ length: count }, (_, i) => `line ${i + 1}\r`).join("");
const pastedText = (count: number) =>
  Array.from({ length: count }, (_, i) => `line ${i + 1}\n`).join("");

/** Whether the chat waits at its prompt again, the reply done. */
const prompting = (rows: string[]) =>
  rows.at(-1) === HINT && !rows.some((line) => line.includes("Thinking"));

/** The text of the last user message of `request`. */
const lastSaid = (request: Request) =>
  request.messages.filter((message) => message.role === "user").at(-1)!.text();

describe("a long paste in the input box", () => {
  test(
    "is a token at the prompt, echoed as the token, and the model gets the whole text",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new AnsweringModel(() => textReply("got it"));
      const chatting = runChat(io, model);
      await until(() => rows().includes(HINT));
      stdin.write(`look ${PASTE_START}${pastedLines(40)}${PASTE_END}`);
      await until(() => rows().includes(row("> look [Pasted text #1 +40 lines]")));
      stdin.write(ENTER);
      await until(() => rows().includes("⏺ got it") && rows().at(-1) === HINT);
      expect(rows()).toContain("> look [Pasted text #1 +40 lines]");
      expect(lastSaid(model.requests[0]!)).toBe(`look ${pastedText(40)}`);
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "is a token in the box while a reply runs, sent whole on Enter and echoed as the token",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`count the lines of this paste, then say its last one: `);
      stdin.write(`${PASTE_START}${pastedLines(40)}${PASTE_END}`);
      await until(() => rows().includes(row("  [Pasted text #1 +40 lines]")));
      stdin.write(ENTER);
      // The echo wraps rather than cutting the token.
      await until(() => rows().includes("> count the lines of this paste, then say its last one:"));
      expect(rows()).toContain("[Pasted text #1 +40 lines]");
      model.open();
      await until(() => model.requests.length === 2 && rows().at(-1) === HINT);
      expect(lastSaid(model.requests[1]!)).toBe(
        `count the lines of this paste, then say its last one: ${pastedText(40)}`,
      );
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "leaves a typed line as long as a long paste as text when Esc withdraws it",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`${"x".repeat(900)}${ENTER}${ESCAPE}`);
      await until(() => rows().includes("(withdrew 1 message; back in the prompt)"));
      expect(rows()).toContain(row(`> ${"x".repeat(54)}`));
      expect(rows().join("\n")).not.toContain("[Pasted text");
      model.open();
      await until(() => prompting(rows()));
      stdin.write(`\x15/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "is printed as the token when Esc withdraws it after /exit",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`${PASTE_START}${pastedLines(40)}${PASTE_END}${ENTER}/exit${ENTER}${ESCAPE}`);
      await until(() => rows().includes("(withdrew 1 message: [Pasted text #1 +40 lines])"));
      model.open();
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "comes back as the token when Esc withdraws it, and is sent whole from there",
    async () => {
      const { io, stdin, rows } = terminalIo();
      const model = new GatedModel();
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`tell me a story${ENTER}`);
      await until(() => rows().includes("⏺ Once upon"));
      stdin.write(`see ${PASTE_START}${pastedLines(40)}${PASTE_END}${ENTER}${ESCAPE}`);
      await until(() => rows().includes("(withdrew 1 message; back in the prompt)"));
      expect(rows()).toContain(row("> see [Pasted text #1 +40 lines]"));
      model.open();
      await until(() => prompting(rows()));
      expect(rows()).toContain(row("> see [Pasted text #1 +40 lines]"));
      stdin.write(ENTER);
      await until(() => model.requests.some((request) => asked(request, "line 40")));
      expect(lastSaid(model.requests.at(-1)!)).toBe(`see ${pastedText(40)}`);
      await until(() => prompting(rows()));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

const COLOR_FLOW = `id: color
name: color
nodes:
  pick:
    kind: call
    call: ask
    input:
      prompt: "Which colour?"
    output: !str
output: \${pick.output}
`;

describe("the run list under the input box", () => {
  test(
    "lists a run waiting on its question; Down moves into it, Esc back, and Enter opens its view",
    async () => {
      writeFileSync(join(root, "color.yaml"), COLOR_FLOW);
      const { io, stdin, output, rows } = terminalIo();
      const script: ScriptedReply[] = [
        callReply(["flows_start", { flow: "color.yaml", inputs: {} }, "c1"]),
        textReply("Started color.yaml (r1)."),
        textReply("r1 asks which colour you want."),
      ];
      const model = new AnsweringModel((_, count) => script[count - 1] ?? textReply("noted"));
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`pick a colour${ENTER}`);
      await until(() => output.text.includes("Run color.yaml"));
      await readable();
      stdin.write(ENTER);
      const listed = /^ {2}r1 {2}color\.yaml {2}● asks · \d+s$/;
      // The turn ends once the chat has named itself, its spinner gone.
      await until(
        () =>
          model.named.length === 1 &&
          !rows().some((line) => line.includes("Thinking…")) &&
          rows().at(-1)!.match(listed) !== null,
      );
      const before = rows();
      // At 60 columns the list's hint doesn't fit after the box's.
      expect(before.slice(-5, -1)).toEqual([TOP, row(">"), BOTTOM, HINT]);
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      // Esc in the list goes back to the box and withdraws nothing.
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.match(listed) !== null);
      expect(output.text).not.toContain("withdrew");
      expect(output.text).not.toContain("stopping the reply");
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(ENTER);
      await until(() => rows()[0] === "r1  color.yaml  ● asks");
      const view = rows();
      expect(view[1]).toMatch(/^log {2}\/\S+$/);
      expect(view).toContainEqual(expect.stringMatching(/^◷ pick \[\d+s\] waiting$/));
      // The question it waits on is in the strip, and the box answers it.
      const titled = `╭─ Which colour? ${"─".repeat(COLUMNS - 18)}╮`;
      expect(view.slice(-6)).toEqual(["questions  [Which colour?]", titled, row(">"), BOTTOM, "  enter answers · /stop", "esc to go back to the chat"]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      // The chat comes back as it was, the row still in focus.
      expect(rows().slice(0, -1)).toEqual(before.slice(0, -1));
      // A typed character goes back to the box.
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      expect(rows()).toContain("> /exit");
    },
    TIMEOUT,
  );
});

/**
 * A model answering by what a request holds: `answer` gets the request and the call's signal and
 * gives a reply, or a promise of one, so a test can hold a reply back.
 */
class StepModel implements ChatModel {
  readonly provider = "xai";
  readonly model = "grok-4.3";
  readonly requests: Request[] = [];
  readonly #answer: (request: Request, signal?: AbortSignal) => ScriptedReply | Promise<ScriptedReply>;

  constructor(answer: (request: Request, signal?: AbortSignal) => ScriptedReply | Promise<ScriptedReply>) {
    this.#answer = answer;
  }

  stream(request: Request, options: { signal?: AbortSignal } = {}): EventStream {
    this.requests.push(request);
    const reply = this.#answer(request, options.signal);
    const model = this;
    async function* events() {
      yield* new ScriptedModel([await reply], model).stream(request);
    }
    return new EventStream(events());
  }
}

/** Whether a request's last message is a tool's result. */
const afterTool = (request: Request) => request.messages.at(-1)?.role === "tool";

const BLUE = `id: blue
name: blue
nodes:
  say: !str blue
output: \${say.output}
`;

const NAP_FLOW = `id: nap
name: nap
nodes:
  nap:
    kind: call
    call: sleep
    input:
      for: "2s"
  done:
    kind: code
    input:
      slept: \${nap.output}
    output: !str
    code: |
      return "rested";
output: \${done.output}
`;

describe("a run's view while the chat goes on", () => {
  test(
    "opens from the list while a reply runs; Esc in the list withdraws nothing; an approval behind it is said",
    async () => {
      writeFileSync(join(root, "color.yaml"), COLOR_FLOW);
      const { io, stdin, output, rows } = terminalIo();
      const gate = Promise.withResolvers<void>();
      let started = false;
      let wrote = false;
      const model = new StepModel((request) => {
        if (afterTool(request)) return textReply("done.");
        if (!started && asked(request, "pick a colour")) {
          started = true;
          return callReply(["flows_start", { flow: "color.yaml", inputs: {} }, "c1"]);
        }
        if (!wrote && asked(request, "write it")) {
          wrote = true;
          return gate.promise.then(() => callReply(["write_flow", { path: "blue.yaml", content: BLUE }, "c2"]));
        }
        return textReply("noted.");
      });
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      const idle = () => rows().at(-1)!.includes("● asks") && !rows().some((line) => line.includes("Thinking"));
      await until(() => rows().includes(HINT));
      stdin.write(`pick a colour${ENTER}`);
      await until(() => output.text.includes("Run color.yaml"));
      await readable();
      stdin.write(ENTER);
      await until(idle);
      stdin.write(`write it${ENTER}`);
      await until(() => wrote && rows().some((line) => line.includes("Thinking")));
      // While the reply runs, Down moves into the list, and Esc there only comes back.
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1  color.yaml"));
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("  r1  color.yaml"));
      expect(output.text).not.toContain("withdrew");
      expect(output.text).not.toContain("stopping the reply");
      expect(rows().some((line) => line.includes("Thinking"))).toBe(true);
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(ENTER);
      await until(() => rows()[0] === "r1  color.yaml  ● asks");
      expect(rows().at(-1)).toBe("esc to go back to the chat");
      // The reply asks to write a file: its approval waits behind the view, which says so.
      gate.resolve();
      await until(() => rows().at(-1) === "the chat waits on you · ctrl-c to answer");
      expect(rows()[0]).toBe("r1  color.yaml  ● asks");
      stdin.write(CTRL_C);
      await until(() => rows().includes("? Write blue.yaml (Type a choice or use arrow keys)"));
      // What the chat drew while the view was up is printed above the card, not after it.
      const shown = rows();
      const call = shown.findIndex((line) => line.startsWith("⏺ write_flow(blue.yaml"));
      expect(call).toBeGreaterThan(-1);
      expect(call).toBeLessThan(shown.findIndex((line) => line.startsWith("╭─ Write blue.yaml")));
      await readable();
      stdin.write(ENTER);
      await until(() => rows().includes("⏺ done.") && idle());
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "Esc in a run's view while a reply runs goes back to the chat, and the reply goes on uncut",
    async () => {
      writeFileSync(join(root, "color.yaml"), COLOR_FLOW);
      const { io, stdin, output, rows } = terminalIo();
      const gate = Promise.withResolvers<void>();
      let started = false;
      let held = false;
      const model = new StepModel((request) => {
        if (afterTool(request)) return textReply("Started.");
        if (!started && asked(request, "pick a colour")) {
          started = true;
          return callReply(["flows_start", { flow: "color.yaml", inputs: {} }, "c1"]);
        }
        if (!held && asked(request, "take your time")) {
          held = true;
          return gate.promise.then(() => textReply("all done."));
        }
        return textReply("noted.");
      });
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      const thinking = () => rows().some((line) => line.includes("Thinking"));
      await until(() => rows().includes(HINT));
      stdin.write(`pick a colour${ENTER}`);
      await until(() => output.text.includes("Run color.yaml"));
      await readable();
      stdin.write(ENTER);
      await until(() => rows().at(-1)!.includes("● asks") && !thinking());
      stdin.write(`take your time${ENTER}`);
      await until(() => held && thinking());
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(ENTER);
      await until(() => rows()[0] === "r1  color.yaml  ● asks");
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      // The key reached the view only: nothing was taken back or stopped, and the reply runs on.
      expect(output.text).not.toContain("withdrew");
      expect(output.text).not.toContain("stopping the reply");
      expect(thinking()).toBe(true);
      gate.resolve();
      await until(() => rows().includes("⏺ all done.") && !thinking());
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      const log = readRunLog(join(tmp, "chat.jsonl")).map((envelope) => envelope.record);
      expect(log.filter((record) => record instanceof InterruptedRecord || record instanceof InboxWithdrawnRecord)).toEqual([]);
    },
    TIMEOUT,
  );

  test(
    "opened from the prompt, lets the chat take a run's report in a turn of its own before Esc",
    async () => {
      writeFileSync(join(root, "nap.yaml"), NAP_FLOW);
      const { io, stdin, output, rows } = terminalIo();
      let started = false;
      const model = new StepModel((request) => {
        if (afterTool(request)) return textReply("Started.");
        if (!started && asked(request, "start nap")) {
          started = true;
          return callReply(["flows_start", { flow: "nap.yaml", inputs: {} }, "c1"]);
        }
        return asked(request, "run r1 succeeded") ? textReply("r1 is done.") : textReply("noted.");
      });
      const chatting = runChat(io, model, undefined, { ticker: manualClock() });
      await until(() => rows().includes(HINT));
      stdin.write(`start nap${ENTER}`);
      await until(() => output.text.includes("Run nap.yaml"));
      await readable();
      stdin.write(ENTER);
      await until(() => rows().at(-1)!.includes("● waits") && !rows().some((line) => line.includes("Thinking")));
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(ENTER);
      await until(() => rows()[0]?.startsWith("r1  nap.yaml") === true);
      // The run ends while its view is up, and the chat's turn for that runs meanwhile.
      await until(() => model.requests.some((request) => asked(request, "run r1 succeeded")));
      expect(rows()[0]).toStartWith("r1  nap.yaml");
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().includes("⏺ r1 is done.") && rows().at(-1) === HINT);
      expect(rows()).toContain("⏺ nap r1 succeeded");
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
    },
    TIMEOUT,
  );
});

/** A flow that reads one message from each of two inboxes, `notes` and `extra`, in any order. */
const TWO = `id: two
name: two
input:
  notes: !Inbox(Message)
  extra: !Inbox(Message)
nodes:
  read_notes: {kind: call, call: take, input: {from: "\${input.notes}", take: all}}
  read_extra: {kind: call, call: take, input: {from: "\${input.extra}", take: all}}
output: \${[read_notes.output.events, read_extra.output.events]}
`;

/** A turn per message on `notes`: take one, then reply with an agent that reads the rest as steers. */
const STEER = `id: steer
name: steer
llm_config: {provider: xai, model: grok-4.3}
input:
  notes: !Inbox(Message)
defs:
  turn:
    input:
      closed: !bool
      notes: !Inbox(Message)
    nodes:
      heard:
        kind: call
        call: take
        input: {from: "\${input.notes}", take: one}
      reply:
        kind: agent
        steer_inbox: \${input.notes}
        input: {said: "\${heard.output.events}"}
        prompt:
          - \${said}
        output: !Optional(str)
    output:
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input: {closed: false, notes: "\${input.notes}"}
    while: not closed
output: done
`;

/** Two loops, a turn per message: A takes from `notes`, B from `extra`, each replying with an agent that reads the rest as steers. */
const PAIR = `id: pair
name: pair
llm_config: {provider: xai, model: grok-4.3}
input:
  notes: !Inbox(Message)
  extra: !Inbox(Message)
defs:
  turn:
    input:
      closed: !bool
      box: !Inbox(Message)
    nodes:
      heard:
        kind: call
        call: take
        input: {from: "\${input.box}", take: one}
      reply:
        kind: agent
        steer_inbox: \${input.box}
        input: {said: "\${heard.output.events}"}
        prompt:
          - \${said}
        output: !Optional(str)
    output:
      closed: \${heard.output.closed}
nodes:
  a:
    kind: loop
    call: turn
    input: {closed: false, box: "\${input.notes}"}
    while: not closed
  b:
    kind: loop
    call: turn
    input: {closed: false, box: "\${input.extra}"}
    while: not closed
output: done
`;

describe("a run's view presses the assistant's tools as the user", () => {
  /** Whether `request` is the chat's, which offers the flows group, not a run's. */
  const chatting = (request: Request) => request.tools.some((tool) => tool.name === "flows_start");
  /** The records of the run log at `log`. */
  const records = (log: string) => readRunLog(log).map((envelope) => envelope.record);
  /** The values sent to `inbox` in the log at `log`, with who sent each. */
  const sends = (log: string, inbox: string) =>
    records(log)
      .filter((record): record is PoolCommitRecord => record instanceof PoolCommitRecord && record.key.endsWith(`.${inbox}`))
      .map((record) => ({ value: TypedValue.fromWire(record.value).toObject(), by: record.by }));
  /** The actions sent to the chat's inbox, in order. */
  const actions = () =>
    sends(join(tmp, "chat.jsonl"), "owner_messages")
      .map(({ value }) => value as { author?: string; parts: { type: string; tool?: string; summary?: string; result?: string }[] })
      .filter((value) => value.parts.every((part) => part.type === "action"));
  /** The user, as the run hears their words relayed by the assistant of the chat run `chat-1`. */
  const relayed = { kind: "user", name: "the user", run: "chat-1" } as const;
  /** The box's top edge, naming `title`. */
  const titled = (title: string) => `╭─ ${title} ${"─".repeat(COLUMNS - 5 - title.length)}╮`;

  /**
   * Start `file` (holding `text`) through the assistant, then open its view from the list once its
   * row says `listed`; `answer` answers the requests past the start. Returns the chat, the model,
   * the screen and the run's log.
   */
  async function viewOf(
    file: string,
    text: string,
    answer: (request: Request, signal?: AbortSignal) => ScriptedReply | Promise<ScriptedReply>,
    listed = "● waits",
  ) {
    writeFileSync(join(root, file), text);
    const tty = terminalIo();
    const { stdin, output, rows } = tty;
    let started = false;
    const model = new StepModel((request, signal) => {
      if (namingRequest(request)) return textReply("A chat");
      if (chatting(request) && afterTool(request) && !started) {
        started = true;
        return textReply("Started.");
      }
      if (chatting(request) && asked(request, `start ${file}`) && !started) {
        return callReply(["flows_start", { flow: file, inputs: {} }, "c1"]);
      }
      return answer(request, signal);
    });
    const done = runChat(tty.io, model, undefined, { ticker: manualClock(), runId: "chat-1" });
    await until(() => rows().includes(HINT));
    stdin.write(`start ${file}${ENTER}`);
    await until(() => output.text.includes(`Run ${file}`));
    await readable();
    stdin.write(ENTER);
    await until(() => started && rows().at(-1)!.includes(listed) && !rows().some((line) => line.includes("Thinking")));
    const open = async () => {
      stdin.write(DOWN);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(ENTER);
      await until(() => rows()[0]?.startsWith(`r1  ${file}`) === true);
    };
    await open();
    return { ...tty, model, done, open, log: join(home, ".yian", "runs", "chat-1-r1", "log.jsonl") };
  }

  test(
    "an inbox that can't hold a signed message takes only the host's: Enter keeps the words and sends nothing",
    async () => {
      const plain = TWO.replaceAll("Inbox(Message)", "Inbox(str)");
      const { stdin, rows, done, log } = await viewOf("plain.yaml", plain, () => textReply("noted."));
      expect(rows().at(-2)).toBe("  only the host sends here · tab picks · /close · /stop");
      stdin.write(`hi${ENTER}`);
      await until(() => rows().includes("only the host sends to notes: it can't tell who wrote this"));
      expect(rows()).toContain(row("> hi"));
      expect([sends(log, "notes"), actions()]).toEqual([[], []]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows()[0]!.startsWith("r1  plain.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "a send is the user's words as they are, signed as relayed by the assistant; it adds one action, read with the next line",
    async () => {
      const { stdin, rows, model, done, open, log } = await viewOf("two.yaml", TWO, () => textReply("noted."));
      expect(rows().slice(-6)).toEqual([
        "inboxes  [notes]  extra",
        `╭─ notes ${"─".repeat(50)}╮`,
        row(">"),
        BOTTOM,
        "  enter sends · tab picks · /close · /stop",
        "esc to go back to the chat",
      ]);
      const turns = () => model.requests.filter(chatting);
      const before = turns().length;
      stdin.write(`  look: *this*  ${ENTER}`);
      await until(() => rows().includes("sent to notes"));
      await until(() => rows().includes('› notes  the user, via yian-chat: "  look: *this*  "'));
      expect(sends(log, "notes")).toEqual([
        {
          value: { role: "user", author: "the user, via yian-chat", parts: [{ type: "text", text: "  look: *this*  " }] },
          by: relayed,
        },
      ]);
      const pressed = {
        role: "user",
        author: "the user",
        parts: [{ type: "action", tool: "flows_message", arguments: { run: "r1", inbox: "notes", text: "  look: *this*  " }, result: "sent" }],
      };
      expect(actions()).toEqual([pressed]);
      // The action starts no turn: the assistant reads it with the next line.
      await until(() => rows()[0] === "r1  two.yaml  ● waits for a message");
      await new Promise((resolve) => setTimeout(resolve, 300));
      expect(turns().length).toBe(before);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(`what now${ENTER}`);
      await until(() => turns().length > before);
      const read = (request: Request) => request.messages.flatMap((message) => message.parts).filter((part) => part instanceof ActionPart);
      expect(read(turns()[before]!).map((part) => (part as ActionPart).tool)).toEqual(["flows_message"]);
      await until(() => rows().includes("⏺ noted.") && rows().at(-1)!.includes("● waits"));
      // Tab and Shift-Tab pick the inbox the box sends to.
      await open();
      stdin.write("\t");
      await until(() => rows().includes(`╭─ extra ${"─".repeat(50)}╮`));
      stdin.write("\x1b[Z");
      await until(() => rows().includes("inboxes  [notes]  extra"));
      stdin.write(`\thi${ENTER}`);
      await until(() => rows().includes("sent to extra"));
      expect(sends(log, "extra").map(({ value }) => value)).toEqual([
        { role: "user", author: "the user, via yian-chat", parts: [{ type: "text", text: "hi" }] },
      ]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows()[0]!.startsWith("r1  two.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "Esc during the run's turn interrupts the run only, while the assistant's own reply goes on",
    async () => {
      const gate = Promise.withResolvers<void>();
      let cut = false;
      let working = false;
      let held = false;
      const { stdin, rows, done, open, log } = await viewOf("steer.yaml", STEER, (request, signal) => {
        if (!chatting(request)) {
          working = true;
          // The run's agent works until it is interrupted.
          return new Promise((_, reject) => signal?.addEventListener("abort", () => ((cut = true), reject(signal.reason)), { once: true }));
        }
        if (held || !asked(request, "take your time")) return textReply("noted.");
        held = true;
        return gate.promise.then(() => textReply("all done."));
      });
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(`take your time${ENTER}`);
      await until(() => rows().some((line) => line.includes("Thinking")));
      await open();
      stdin.write(`ping the run${ENTER}`);
      await until(() => working && rows()[0] === "r1  steer.yaml  ● running");
      expect(rows().at(-1)).toBe("esc interrupts notes · ctrl-c goes back to the chat");
      stdin.write(ESCAPE);
      await until(() => rows().includes("interrupted chat#0/reply"));
      expect(cut).toBe(true);
      const interrupted = records(log).filter((record) => record instanceof InterruptedRecord);
      expect(interrupted.map((record) => [record.inbox, record.by])).toEqual([["notes", relayed]]);
      expect(actions().map((action) => action.parts[0]!.tool)).toEqual(["flows_message", "flows_interrupt"]);
      // Back at rest, Esc goes back to the chat, whose reply was never cut.
      await until(() => rows()[0] === "r1  steer.yaml  ● waits for a message");
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      expect(rows().some((line) => line.includes("Thinking"))).toBe(true);
      gate.resolve();
      await until(() => rows().includes("⏺ all done."));
      const chatLog = records(join(tmp, "chat.jsonl"));
      expect(chatLog.filter((record) => record instanceof InterruptedRecord || record instanceof InboxWithdrawnRecord)).toEqual([]);
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "Esc on an inbox the run waits to take from interrupts nothing, and the view and the action say so",
    async () => {
      let working = false;
      const { stdin, rows, done, log } = await viewOf("pair.yaml", PAIR, (request, signal) => {
        if (chatting(request)) return textReply("noted.");
        working = true;
        // B's agent works until it is cut; A waits on its take of `notes`.
        return new Promise((_, reject) => signal?.addEventListener("abort", () => reject(signal.reason), { once: true }));
      });
      stdin.write(`\tto b${ENTER}`);
      await until(() => working && rows()[0] === "r1  pair.yaml  ● running");
      stdin.write("\x1b[Z");
      await until(() => rows().at(-1) === "esc interrupts notes · ctrl-c goes back to the chat");
      stdin.write(ESCAPE);
      const said = "nothing to interrupt on notes now: its next step runs; /stop ends it";
      await until(() => rows().slice(-8, -5).join(" ").includes(said));
      expect(records(log).filter((record) => record instanceof InterruptedRecord)).toEqual([]);
      expect(actions().map((action) => action.parts[0]!.result)).toEqual(["sent", "nothing to interrupt (took back 0 messages)"]);
      stdin.write(CTRL_C);
      await until(() => !rows()[0]!.startsWith("r1  pair.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "Esc at rest and Ctrl-C go back to the chat, pressing nothing",
    async () => {
      const { stdin, rows, done, open, log } = await viewOf("two.yaml", TWO, () => textReply("noted."));
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      await open();
      stdin.write(CTRL_C);
      await until(() => rows().at(-1)!.startsWith("» r1"));
      const cancels = (path: string) =>
        records(path).filter((record) => record instanceof InterruptedRecord || record instanceof InboxWithdrawnRecord || record instanceof RunCancelledRecord);
      expect(cancels(log)).toEqual([]);
      expect(cancels(join(tmp, "chat.jsonl"))).toEqual([]);
      expect(actions()).toEqual([]);
      // The chat goes on.
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "/close closes the inbox picked, a refused send says why, and /stop stops the run once confirmed",
    async () => {
      const { stdin, rows, done, log } = await viewOf("two.yaml", TWO, () => textReply("noted."));
      stdin.write(`/close${ENTER}`);
      await until(() => rows().includes("close notes? nothing more can be sent to it (y/N)"));
      stdin.write("y");
      await until(() => rows().includes("closed notes"));
      expect(records(log).filter((record) => record instanceof InboxClosedRecord).map((record) => [record.inbox, record.by])).toEqual([["notes", relayed]]);
      stdin.write(`late${ENTER}`);
      await until(() => rows().includes("inbox 'notes' is closed"));
      // The words the run refused come back to the box.
      await until(() => rows().includes(row("> late")));
      stdin.write("\x7f".repeat(4));
      await until(() => rows().includes(row(">")));
      stdin.write(`/stop${ENTER}`);
      await until(() => rows().includes("stop r1? its run ends (y/N)"));
      stdin.write("n");
      await until(() => !rows().includes("stop r1? its run ends (y/N)"));
      stdin.write(`/stop${ENTER}`);
      await until(() => rows().includes("stop r1? its run ends (y/N)"));
      stdin.write("y");
      await until(() => rows().includes("stopped r1") && rows()[0] === "r1  two.yaml  ● cancelled");
      expect(records(log).filter((record) => record instanceof RunCancelledRecord).map((record) => record.by)).toEqual([relayed]);
      const summaries = actions().map((action) => action.parts[0]);
      expect(summaries).toEqual([
        expect.objectContaining({ tool: "flows_close_inbox", result: "closed" }),
        expect.objectContaining({ tool: "flows_message", summary: "the user's message to r1 was refused (inbox_closed)" }),
        expect.objectContaining({ tool: "flows_stop", result: "stopped" }),
      ]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows()[0]!.startsWith("r1  two.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );
  test(
    "an answer typed in the view is the user's, relayed by the assistant, and one action; the question then leaves the strip",
    async () => {
      const { stdin, rows, done, log } = await viewOf("color.yaml", COLOR_FLOW, () => textReply("noted."), "● asks");
      expect(rows().slice(-6)).toEqual([
        "questions  [Which colour?]",
        titled("Which colour?"),
        row(">"),
        BOTTOM,
        "  enter answers · /stop",
        "esc to go back to the chat",
      ]);
      await readable();
      stdin.write(`blue${ENTER}`);
      await until(() => rows().includes("answered: Which colour?") && rows().at(-1) === "the run has ended · esc to go back");
      expect(rows().some((line) => line.startsWith("questions"))).toBe(false);
      const decided = records(log).flatMap((record) => (record instanceof NodeStepRecord && record.by !== null ? [record.by] : []));
      expect(decided).toEqual([relayed]);
      const action = { type: "action", tool: "flows_answer", arguments: { run: "r1", call: "chat-1-r1/pick", answer: "blue" }, result: "answered" };
      const pressed = { role: "user", author: "the user", parts: [action] };
      expect(actions()).toEqual([pressed]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows()[0]!.startsWith("r1  color.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "a form question opens the chat's question card, and its answers go as one",
    async () => {
      const { stdin, rows, done } = await viewOf("trip.yaml", TRIP, () => textReply("noted."), "● asks");
      expect(rows().slice(-6, -4)).toEqual(["questions  [Plan the trip]", titled("Plan the trip")]);
      expect(rows().at(-2)).toBe("  enter opens the form · /stop");
      stdin.write(ENTER);
      await until(() => rows().includes("? Which city?"));
      expect(rows().at(-1)).toBe("esc closes the form");
      await readable();
      stdin.write(`Paris${ENTER}`);
      await until(() => rows().includes("? How many nights? (Type a choice or use arrow keys)"));
      await readable();
      stdin.write(`5${ENTER}`);
      await until(() => rows().includes("answered: Plan the trip"));
      const answer = { city: "Paris", nights: "5" };
      expect(actions().map((value) => (value.parts[0] as { arguments?: unknown }).arguments)).toEqual([
        { run: "r1", call: "chat-1-r1/plan", answer },
      ]);
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => !rows()[0]!.startsWith("r1  trip.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );

  test(
    "the assistant answering first while the view is open: the question leaves the strip, the next takes its place, and the view says so",
    async () => {
      const gate = Promise.withResolvers<void>();
      let answering = false;
      const { stdin, rows, done, open } = await viewOf("asks.yaml", ASKS, (request) => {
        if (afterTool(request)) return textReply("answered.");
        if (answering || !asked(request, "answer it for me")) return textReply("noted.");
        answering = true;
        return gate.promise.then(() => callReply(["flows_answer", { run: "r1", call: "chat-1-r1/colour", answer: "red" }, "c2"]));
      }, "● asks");
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().at(-1)!.startsWith("» r1"));
      stdin.write(`answer it for me${ENTER}`);
      await until(() => answering && rows().some((line) => line.includes("Thinking")));
      await open();
      expect(rows().slice(-6, -4)).toEqual(["questions  [Which colour?]", titled("Which colour?")]);
      gate.resolve();
      await until(() => rows().includes("questions  [How big, in red?]"));
      expect(rows().slice(-7, -4)).toEqual([
        "questions  [How big, in red?]",
        'the question "Which colour?" is no longer open',
        titled("How big, in red?"),
      ]);
      expect(actions()).toEqual([]);
      stdin.write(CTRL_C);
      await until(() => !rows()[0]!.startsWith("r1  asks.yaml"));
      stdin.write(`/exit${ENTER}`);
      expect(await done).toBe(0);
    },
    TIMEOUT,
  );
});

/** Two questions one after the other: a colour, then how big. */
const ASKS = `id: asks
name: asks
nodes:
  colour: {kind: call, call: ask, input: {prompt: "Which colour?"}, output: !str}
  size: {kind: call, call: ask, input: {prompt: "How big, in \${colour.output}?"}, output: !str}
output: \${size.output}
`;

/** A form: a city, typed, and how many nights, picked. */
const TRIP = `id: trip
name: trip
nodes:
  plan:
    kind: call
    call: ask
    node_name: Plan the trip
    input:
      questions:
        - {question: "Which city?", header: city}
        - {question: "How many nights?", header: nights, options: [{label: "2"}, {label: "5"}]}
    output: {city: !str, nights: !str}
output: \${plan.output}
`;

/** Every file under `dir`, read as text. */
function filesUnder(dir: string): string[] {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => readFileSync(join(entry.parentPath, entry.name), "utf8"));
}

/** The models the fake deepseek listing gives. */
const DEEPSEEK_MODELS = ["deepseek-chat", "deepseek-reasoner"];

describe("/provider", () => {
  test(
    "/provider adds a provider's first connection under its name, its model picked once; a cancel keeps the model",
    async () => {
      const key = "sk-deepseek-typed-secret";
      const sentKeys: (string | null)[] = [];
      const listModels = async (_: unknown, options: { apiKey?: string | null } = {}) => {
        sentKeys.push(options.apiKey ?? null);
        return DEEPSEEK_MODELS;
      };
      const { io, stdin, output, rows } = terminalIo();
      const screen = () => output.text;
      const model = new AnsweringModel(() => textReply("noted"));
      const access = chatServing(model, io.env);
      const log = join(tmp, "chat.jsonl");
      const chatting = chat(undefined, { engineTrace: false, log }, io, {
        root,
        models: access,
        signals: new EventEmitter(),
        ticker: manualClock(),
        auth: { listModels },
      });
      const shownSince = (from: number, text: string) => screen().slice(from).includes(text);
      await until(() => rows().includes(HINT));
      let from = screen().length;
      stdin.write(`/provider${ENTER}`);
      await until(() => shownSince(from, "Provider for the next replies"));
      // A searchable picker, on the current provider, each one's connections dim after its name.
      await until(() => rows().includes("» xai  env:XAI_API_KEY (current)"));
      expect(rows()).toContain("  deepseek  no connection");
      stdin.write("deeps");
      await until(() => rows().at(-1) === "» deepseek  no connection");
      stdin.write(ENTER);
      await until(() => shownSince(from, "deepseek API key:"));
      stdin.write(key + ENTER);
      // The chat's model picker stands for the sign-in's "Model:": the login is saved with its pick.
      await until(() => shownSince(from, "Model for the next replies"));
      stdin.write(DOWN + ENTER);
      const chosen = "(model: deepseek/deepseek-reasoner, from the next reply)";
      await until(() => shownSince(from, chosen));
      expect(screen()).toContain("Saved connection deepseek: deepseek, api_key, model deepseek-reasoner");
      expect(screen()).not.toContain("Model:");
      // There is one now: picking it again goes straight to its models.
      from = screen().length;
      stdin.write(`/provider${ENTER}`);
      await until(() => rows().includes("» deepseek  deepseek (current)"));
      stdin.write(ENTER);
      await until(() => rows().includes("» deepseek (current)  API key"));
      expect(rows().at(-1)).toBe("  Add a connection");
      stdin.write(ENTER);
      await until(() => rows().includes("» deepseek/deepseek-reasoner (current)"));
      expect(rows().at(-1)).toBe("  deepseek/deepseek-chat");
      expect(screen().slice(from)).not.toContain("API key:");
      stdin.write(ESCAPE);
      await new Promise((resolve) => setTimeout(resolve, 600));
      // A cancel during a sign-in keeps the model.
      from = screen().length;
      stdin.write(`/provider${ENTER}`);
      await until(() => shownSince(from, "Provider for the next replies"));
      stdin.write(`openai${ENTER}`);
      await until(() => shownSince(from, "OpenAI authentication method:"));
      stdin.write(ESCAPE);
      await until(() => shownSince(from, "the model is unchanged"));
      stdin.write(`hello${ENTER}`);
      await until(() => screen().includes("noted"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      const built = access.configs.map((config) => `${config["connection"]}/${config["model"]}`);
      expect(built).toEqual(["deepseek/deepseek-reasoner"]);
      expect(sentKeys).toContain(key);
      // The key went to the saved login, and nowhere the chat writes.
      const authFile = join(home, ".config", "yian", "auth.json");
      expect(readFileSync(authFile, "utf8")).toContain(key);
      const written = [screen(), readFileSync(log, "utf8"), ...filesUnder(join(home, ".yian"))];
      for (const text of written) expect(text).not.toContain(key);
    },
    TIMEOUT,
  );

  test(
    "a browser sign-in waiting in /provider is cancelled by Esc or Ctrl-C, and the model kept",
    async () => {
      const opened: string[] = [];
      // A browser login that never completes: it ends only when its signal aborts.
      const openAIAuth = ({ signal }: { signal?: AbortSignal }) =>
        ({
          browserLogin: async (open: (url: string) => Promise<void> | void) => {
            await open("https://auth.example/login");
            return new Promise<never>((_, reject) =>
              signal!.addEventListener("abort", () => reject(signal!.reason), { once: true }),
            );
          },
        }) as unknown as ReturnType<NonNullable<NonNullable<ChatDeps["auth"]>["openAIAuth"]>>;
      const { io, stdin, output, rows } = terminalIo();
      const model = new AnsweringModel(() => textReply("noted"));
      const access = chatServing(model, io.env);
      const chatting = chat(undefined, { engineTrace: false, log: join(tmp, "chat.jsonl") }, io, {
        root,
        models: access,
        signals: new EventEmitter(),
        ticker: manualClock(),
        auth: { openAIAuth, openUrl: (url) => void opened.push(url) },
      });
      const shownSince = (from: number, text: string) => output.text.slice(from).includes(text);
      await until(() => rows().includes(HINT));
      for (const key of [ESCAPE, CTRL_C]) {
        const from = output.text.length;
        stdin.write(`/provider${ENTER}`);
        await until(() => shownSince(from, "Provider for the next replies"));
        // openai: a subscription, signed in in the browser.
        stdin.write(`openai${ENTER}`);
        await until(() => shownSince(from, "OpenAI authentication method:"));
        stdin.write(ENTER);
        await until(() => shownSince(from, "Subscription sign-in:"));
        stdin.write(ENTER);
        await until(() => shownSince(from, "(Esc or Ctrl-C cancels the sign-in)"));
        stdin.write(key);
        await until(() => shownSince(from, "(sign-in cancelled; the model is unchanged)"));
        await until(() => rows().includes(HINT));
      }
      expect(opened).toEqual(["https://auth.example/login", "https://auth.example/login"]);
      stdin.write(`hello${ENTER}`);
      await until(() => output.text.includes("noted"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      const built = access.configs.map((config) => `${config["provider"]}/${config["model"]}`);
      expect(built).toEqual(["xai/grok-4.3"]);
    },
    TIMEOUT,
  );

  /** Chat with `extra` in the environment and deepseek's listing faked, and what its screen shows. */
  function deepseekChat(extra: Record<string, string> = {}, auth: ChatDeps["auth"] = {}) {
    const { io, stdin, output, rows } = terminalIo({ extra });
    const access = chatServing(new AnsweringModel(() => textReply("noted")), io.env);
    const log = join(mkdtempSync(join(tmp, "log-")), "chat.jsonl");
    const sentKeys: (string | null)[] = [];
    const listModels = async (_: unknown, options: { apiKey?: string | null } = {}) => {
      sentKeys.push(options.apiKey ?? null);
      return DEEPSEEK_MODELS;
    };
    const signals = new EventEmitter();
    const chatting = chat(undefined, { engineTrace: false, log }, io, {
      root,
      models: access,
      signals,
      ticker: manualClock(),
      auth: { listModels, ...auth },
    });
    const shownSince = (from: number, text: string) => output.text.slice(from).includes(text);
    /** Pick deepseek in /provider and wait for its connections; where the screen was before. */
    const connections = async (): Promise<number> => {
      await until(() => rows().includes(HINT));
      const from = output.text.length;
      stdin.write(`/provider${ENTER}`);
      await until(() => shownSince(from, "Provider for the next replies"));
      stdin.write(`deepseek${ENTER}`);
      await until(() => shownSince(from, "Connection for the next replies"));
      return from;
    };
    /** Leave the chat; the models its replies used, as `connection/model`. */
    const leave = async () => {
      await until(() => rows().includes(HINT));
      stdin.write(`hello${ENTER}`);
      await until(() => output.text.includes("noted"));
      stdin.write(`/exit${ENTER}`);
      expect(await chatting).toBe(0);
      return access.configs.map((config) => `${config["connection"]}/${config["model"]}`);
    };
    return { stdin, output, rows, log, sentKeys, shownSince, connections, leave, signals, chatting };
  }

  test(
    "another connection of a provider gets a name of its own: one that is taken or like a key is refused, and asked for again",
    async () => {
      const path = join(home, ".config", "yian", "auth.json");
      await seedLogin(path, { provider: "deepseek", key: "key-of-first", model: "deepseek-chat" });
      const { stdin, rows, sentKeys, shownSince, connections, leave } = deepseekChat();
      const label = "Name for the new connection (Enter for deepseek-2):";
      const asksName = async (): Promise<number> => {
        const from = await connections();
        stdin.write(`Add${ENTER}`);
        await until(() => shownSince(from, label));
        return from;
      };
      await asksName();
      // Esc leaves the name, and the model as it is.
      stdin.write(ESCAPE);
      await pastEscape();
      const from = await asksName();
      const refused = (text: string) => rows().some((row) => row.startsWith(text));
      // A name taken, then the shape of a key, and the key of the first: refused, and cleared from the prompt.
      const pasted = ["sk-0123456789abcdef", "key-of-first"];
      for (const each of pasted) {
        stdin.write(`deepseek${ENTER}`);
        await until(() => refused("There is a connection 'deepseek' already"));
        stdin.write(each + ENTER);
        await until(() => refused("A connection name can't look like an API key"));
        expect(rows().filter((row) => row.startsWith("? Name")).at(-1)).toBe(`? ${label}`);
      }
      stdin.write(`work${ENTER}`);
      await until(() => shownSince(from, "deepseek API key:"));
      // No refused name stays on the screen as an answer.
      const answered = rows().filter((row) => row.startsWith(`? ${label}`));
      expect(answered).toEqual([`? ${label}`, `? ${label} work`]);
      for (const each of pasted) expect(rows().join("\n")).not.toContain(each);
      stdin.write(`key-of-second${ENTER}`);
      await until(() => shownSince(from, "work/deepseek-reasoner"));
      stdin.write(DOWN + ENTER);
      await until(() => shownSince(from, "(model: work/deepseek-reasoner, from the next reply)"));
      // Picked again, the provider starts on the connection in use.
      await connections();
      await until(() => rows().includes("» work (current)  deepseek, API key"));
      stdin.write(ESCAPE);
      await pastEscape();
      expect(sentKeys).toEqual(["key-of-second"]);
      expect(await leave()).toEqual(["work/deepseek-reasoner"]);
      const saved = new ConnectionStore(path).read();
      expect(saved.connections.map(({ name, model }) => [name, model])).toEqual([
        ["deepseek", "deepseek-chat"],
        ["work", "deepseek-reasoner"],
      ]);
      // The chat's own choice: every other run stays on the default.
      expect(saved.default).toBe("deepseek");
    },
    TIMEOUT,
  );

  test(
    "a key from the environment serves the chat unsaved; adding a connection asks for a key, and never saves that one",
    async () => {
      const key = "sk-deepseek-env-secret";
      const { stdin, output, rows, log, sentKeys, shownSince, connections, leave } = deepseekChat({ DEEPSEEK_API_KEY: key });
      const authFile = join(home, ".config", "yian", "auth.json");
      let from = await connections();
      expect(rows().slice(-2)).toEqual(["» env:DEEPSEEK_API_KEY  deepseek, API key", "  Add a connection"]);
      // Esc changes nothing.
      stdin.write(ESCAPE);
      await pastEscape();
      await until(() => rows().includes(HINT));
      expect(output.text.slice(from)).not.toContain("Model for the next replies");
      from = await connections();
      stdin.write(ENTER);
      await until(() => shownSince(from, "Model for the next replies"));
      stdin.write(DOWN + ENTER);
      await until(() => shownSince(from, "(model: env:DEEPSEEK_API_KEY/deepseek-reasoner, from the next reply)"));
      expect(sentKeys).toEqual([key]);
      expect(existsSync(authFile)).toBe(false);
      expect(await leave()).toEqual(["env:DEEPSEEK_API_KEY/deepseek-reasoner"]);

      const again = deepseekChat({ DEEPSEEK_API_KEY: key });
      from = await again.connections();
      again.stdin.write(`Add${ENTER}`);
      await until(() => again.shownSince(from, "deepseek API key:"));
      again.stdin.write(`sk-typed-secret${ENTER}`);
      await until(() => again.shownSince(from, "Model for the next replies"));
      again.stdin.write(ENTER);
      await until(() => again.shownSince(from, "Saved connection deepseek: deepseek, api_key, model deepseek-chat"));
      expect(again.sentKeys).toEqual(["sk-typed-secret"]);
      expect(await again.leave()).toEqual(["deepseek/deepseek-chat"]);
      expect(readFileSync(authFile, "utf8")).toContain("sk-typed-secret");
      for (const text of [output.text, again.output.text, readFileSync(log, "utf8"), readFileSync(authFile, "utf8")]) {
        expect(text).not.toContain(key);
      }
    },
    TIMEOUT,
  );

  test(
    "a provider's first connection is asked a name too when another provider's has that one, Enter taking the next free",
    async () => {
      const path = join(home, ".config", "yian", "auth.json");
      const credentials = new ApiKeyCredentials("key-of-xai");
      await new ConnectionStore(path).add("deepseek", { provider: "xai", credentials, model: "grok-4.3" });
      const { stdin, output, rows, shownSince, leave } = deepseekChat();
      await until(() => rows().includes(HINT));
      const from = output.text.length;
      stdin.write(`/provider${ENTER}`);
      await until(() => rows().includes("  deepseek  no connection"));
      stdin.write(`deepseek${ENTER}`);
      await until(() => shownSince(from, "Name for the new connection (Enter for deepseek-2):"));
      stdin.write(ENTER);
      await until(() => shownSince(from, "deepseek API key:"));
      stdin.write(`key-of-deepseek${ENTER}`);
      await until(() => shownSince(from, "Model for the next replies"));
      stdin.write(ENTER);
      expect(await leave()).toEqual(["deepseek-2/deepseek-chat"]);
    },
    TIMEOUT,
  );

  test(
    "a SIGTERM ends the chat while /provider shows a picker, or asks for a name or a model",
    async () => {
      await seedLogin(join(home, ".config", "yian", "auth.json"), { provider: "deepseek", key: "key-of-first", model: "deepseek-chat" });
      const listModels = async () => {
        throw new ModelListError("refused", { status: 500 });
      };
      for (const [choice, label] of [
        [null, "Add a connection"],
        ["Add", "Name for the new connection"],
        ["env:", "Model:"],
      ]) {
        const { stdin, rows, connections, signals, chatting } = deepseekChat({ DEEPSEEK_API_KEY: "sk-env" }, { listModels });
        await connections();
        if (choice !== null) stdin.write(`${choice}${ENTER}`);
        await until(() => rows().at(-1)!.includes(label!));
        signals.emit("SIGTERM");
        expect(await chatting).toBe(130);
      }
    },
    TIMEOUT,
  );

  test(
    "a provider's first connection never replaces one another program saved under its name meanwhile",
    async () => {
      const path = join(home, ".config", "yian", "auth.json");
      const precious = { provider: "deepseek", key: "key-PRECIOUS-999", model: "deepseek-chat", makeDefault: false };
      for (const when of ["the list is up", "the key is asked for"]) {
        const { stdin, rows, shownSince, leave } = deepseekChat();
        const from = 0;
        await until(() => rows().includes(HINT));
        stdin.write(`/provider${ENTER}`);
        await until(() => shownSince(from, "Provider for the next replies"));
        if (when === "the list is up") await seedLogin(path, precious);
        stdin.write(`deepseek${ENTER}`);
        if (when === "the key is asked for") {
          await until(() => shownSince(from, "deepseek API key:"));
          await seedLogin(path, precious);
          stdin.write(`key-of-second${ENTER}`);
          await until(() => shownSince(from, "Model for the next replies"));
          stdin.write(ENTER);
        }
        await until(() => shownSince(from, "(There is a connection 'deepseek' already; the model is unchanged)"));
        expect(await leave()).toEqual(["env:XAI_API_KEY/grok-4.3"]);
        const saved = new ConnectionStore(path);
        expect(saved.get("deepseek")).toMatchObject({ model: "deepseek-chat" });
        expect(readFileSync(path, "utf8")).toContain("key-PRECIOUS-999");
        rmSync(path);
      }
    },
    TIMEOUT,
  );

  test(
    "with the saved logins unreadable as /provider opens, a new connection's name is asked for",
    async () => {
      const path = join(home, ".config", "yian", "auth.json");
      await seedLogin(path, { provider: "deepseek", key: "key-PRECIOUS-999", model: "deepseek-chat" });
      const saved = readFileSync(path);
      const { stdin, output, rows, leave, shownSince } = deepseekChat();
      await until(() => rows().includes(HINT));
      writeFileSync(path, "not json");
      const from = output.text.length;
      stdin.write(`/provider${ENTER}`);
      await until(() => shownSince(from, "(couldn't read the saved logins)"));
      await until(() => shownSince(from, "Provider for the next replies"));
      stdin.write(`deepseek${ENTER}`);
      await until(() => shownSince(from, "Name for the new connection (Enter for deepseek):"));
      writeFileSync(path, saved);
      stdin.write(ENTER);
      await until(() => shownSince(from, "There is a connection 'deepseek' already"));
      stdin.write(`mine${ENTER}`);
      await until(() => shownSince(from, "deepseek API key:"));
      stdin.write(`key-of-mine-4567${ENTER}`);
      await until(() => shownSince(from, "Model for the next replies"));
      stdin.write(ENTER);
      expect(await leave()).toEqual(["mine/deepseek-chat"]);
      expect(new ConnectionStore(path).get("deepseek")).toMatchObject({ model: "deepseek-chat" });
      expect(readFileSync(path, "utf8")).toContain("key-PRECIOUS-999");
    },
    TIMEOUT,
  );

  test(
    "a connection whose models can't be listed takes a typed one, and Esc keeps the model",
    async () => {
      const listModels = async () => {
        throw new ModelListError("refused", { status: 500 });
      };
      const key = "envkey-of-deepseek-1";
      const { stdin, rows, shownSince, connections, leave } = deepseekChat({ DEEPSEEK_API_KEY: key }, { listModels });
      for (const typed of [ESCAPE, `my-model${ENTER}`]) {
        const from = await connections();
        stdin.write(ENTER);
        await until(() => shownSince(from, "(couldn't list the models of env:DEEPSEEK_API_KEY; type a model name)"));
        await until(() => rows().at(-1)!.includes("Model:"));
        if (typed !== ESCAPE) {
          // A key, the connection's own or one shaped so, is refused unshown and cleared.
          for (const each of [key, "sk-proj-AbCdEf0123456789XyZq"]) {
            const before = rows().length;
            stdin.write(each + ENTER);
            await until(() => rows().some((row, i) => i >= before - 2 && row.includes("A model name can't look like an API key")));
            expect(rows().join("\n")).not.toContain(each);
          }
        }
        stdin.write(typed);
        if (typed === ESCAPE) await pastEscape();
      }
      expect(await leave()).toEqual(["env:DEEPSEEK_API_KEY/my-model"]);
    },
    TIMEOUT,
  );
});

describe("a chat whose connection is lost", () => {
  const STUCK = "the chat can't go on";

  /**
   * `yian chat` on the screen, on its default login `xai`, once it has answered `hello`: each line is answered
   * `re: <line>`. `lose` removes that login, saves `name` of `provider` and sends a line, which the chat can't answer.
   */
  async function chatOnXai() {
    const store = new ConnectionStore(join(home, ".config", "yian", "auth.json"));
    const save = (name: string, provider: string, model: string) =>
      store.add(name, { provider, credentials: new ApiKeyCredentials(`key-of-${name}`), model });
    await save("xai", "xai", "grok-4.3");
    const unset = { XAI_API_KEY: "", YIAN_DEFAULT_CONNECTION: "", YIAN_DEFAULT_MODEL: "" };
    const { io, stdin, output, rows } = terminalIo({ extra: unset });
    const model = new AnsweringModel((request) => textReply(`re: ${lastSaid(request)}`));
    const models = chatServing(model, io.env);
    const signals = new EventEmitter();
    const deps: ChatDeps = { root, models, signals, ticker: manualClock(), auth: { listModels: async () => null } };
    const chatting = chat(undefined, { engineTrace: false }, io, deps);
    await until(() => rows().includes(HINT));
    stdin.write(`hello${ENTER}`);
    await until(() => output.text.includes("re: hello") && model.named.length === 1 && rows().includes(HINT));
    const lose = async (name: string, provider: string, served: string) => {
      await store.remove("xai");
      await save(name, provider, served);
      stdin.write(`one${ENTER}`);
      await until(() => output.text.includes(STUCK) && rows().includes(HINT));
    };
    const used = () => models.configs.map((config) => `${(config["_connection"] as { name: string }).name}/${config["model"]}`);
    return { stdin, output, rows, model, signals, chatting, lose, used };
  }

  /** Type `lines` in the chat's box, which keeps them back. */
  async function typeHeld({ stdin, output }: { stdin: FakeInput; output: FakeOutput }, lines: readonly string[]) {
    for (const line of lines) {
      const before = output.text.length;
      stdin.write(line + ENTER);
      await until(() => output.text.includes("(not sent: ", before));
    }
  }

  test.each([
    ["one of its provider finishes the turn", "spare", "xai", "grok-4.3", "two⏎three"],
    ["another's goes on in a new run", "other", "deepseek", "deepseek-chat", "one⏎two⏎three"],
  ])(
    "%s, and each line kept back is in the box again, not sent",
    async (_name, name, provider, served, back) => {
      const c = await chatOnXai();
      await c.lose(name, provider, served);
      await typeHeld(c, ["two", "three"]);
      c.stdin.write(`/model${ENTER}`);
      const row = `» ${name}/${served}  ${provider === "xai" ? "finishes this turn · " : ""}${provider}`;
      await until(() => c.rows().includes(row));
      c.stdin.write(ENTER);
      await until(() => c.rows().some((each) => each.startsWith(`│ > ${back} `)) && c.rows().includes(HINT));
      const kept = provider === "xai";
      expect(c.model.requests).toHaveLength(kept ? 2 : 1);
      c.stdin.write(ENTER);
      await until(() => c.model.requests.length === (kept ? 3 : 2));
      expect(lastSaid(c.model.requests.at(-1)!)).toBe(back.replaceAll("⏎", "\n"));
      await until(() => c.rows().includes(HINT));
      c.stdin.write(`/exit${ENTER}`);
      expect(await c.chatting).toBe(0);
      expect([...new Set(c.used())]).toEqual(["xai/grok-4.3", `${name}/${served}`]);
    },
    TIMEOUT,
  );

  test(
    "a SIGTERM while /model asks ends it, what it kept back printed",
    async () => {
      const c = await chatOnXai();
      await c.lose("spare", "xai", "grok-4.3");
      await typeHeld(c, ["two"]);
      c.stdin.write(`/model${ENTER}`);
      await until(() => c.rows().some((each) => each.startsWith("» spare/")));
      c.signals.emit("SIGTERM");
      expect(await c.chatting).toBe(130);
      expect(c.rows()).toContain("(not sent: two)");
    },
    TIMEOUT,
  );
});
