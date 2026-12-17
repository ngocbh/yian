/**
 * The earlier chats `/resume` lists (`chatSessions`) and what a new chat takes from one
 * (`sessionSeed`): bundled chat runs made in a temporary runs folder with a scripted model.
 */

import { afterEach, beforeEach, expect, test } from "bun:test";
import { cpSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { FLOWS } from "../../src/cli/bundled.ts";
import { loadChatFlow } from "../../src/cli/chat.ts";
import {
  chatOf,
  chatSessions,
  chosenModel,
  type ModelChoice,
  modelMessage,
  sessionChoice,
  sessionSeed,
  spokenCount,
  timeAgo,
} from "../../src/cli/chat_sessions.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { withEnv } from "../../src/defaults.ts";
import type { Request } from "../../src/llm/messages.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { ConnectionFault } from "../../src/llm_clients/auth/index.ts";
import { advance, close, runFlow, runLogPath, send, withdraw } from "../../src/run.ts";
import { Skill } from "../../src/skills/catalog.ts";
import { tool } from "../../src/tools/function_tools.ts";
import { toolGroups } from "../../src/tools/registry.ts";
import { callReply, keyServing, NO_ENV, serving, SUMMARIZER_FIRST_LINE, textReply } from "../helpers/run_state_fixtures.ts";

const TIMEOUT = 20_000;

let tmp: string;
let runsDir: string;
let root: string;

beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-chat-sessions-")));
  runsDir = join(tmp, "runs");
  root = join(tmp, "project");
  mkdirSync(runsDir);
  mkdirSync(root);
});

afterEach(() => rmSync(tmp, { recursive: true, force: true }));

/** A stand-in for each tool the reply agent is granted, its `flows` group and its empty set `mcp`. */
function stubs() {
  const names = [
    "list_flows", "read_flow", "check_flow", "write_flow", "read_docs", "report_issue", "author_flow", "review_flow",
  ];
  const parameters = { type: "object", properties: {} };
  const stub = (name: string) => tool({ name, description: name, parameters, execute: () => "" });
  return { ...Object.fromEntries(names.map((name) => [name, stub(name)])), flows: [stub("start"), stub("status")], mcp: toolGroups({}) };
}

const SKILL = new Skill({ name: "composing-agents", description: "Compose.", instructions: "." });

/** A user's line. */
const line = (text: string) => ({ role: "user", parts: [{ type: "text", text }] });

/**
 * Run a chat `runId` in `folder`: send each of `sent` (a line, or a message), then each line of
 * `queued` to its queue, and advance after each, the model replying `re: <n>` to the n-th, and
 * naming the chat `name` after its first reply; queue each of `withdrawn` and take it back; close
 * it when `end`. `inputs` go to its start. Returns its log. A run named as a chat's flow
 * (`<chat>-r<n>`) stands in for one the chat started.
 */
async function chatRun(
  runId: string,
  folder: string,
  sent: readonly (string | Record<string, unknown>)[],
  {
    end = true,
    name = "A named chat",
    inputs = {},
    queued = [],
    withdrawn = [],
  }: {
    end?: boolean;
    name?: string;
    inputs?: Record<string, unknown>;
    queued?: readonly string[];
    withdrawn?: readonly string[];
  } = {},
): Promise<string> {
  const replies = [...sent, ...queued].flatMap((each, i) => {
    if (typeof each !== "string" && chosenModel(each, "the user") !== null) return [];
    return [textReply(`re: ${i + 1}`)];
  });
  // The first reply has the chat named after it, unless it starts with a name.
  if (replies.length > 0 && inputs["title"] == null) replies.splice(1, 0, textReply(name));
  const model = new ScriptedModel(replies, { provider: "xai", model: "grok-4.3" });
  const llmConfig = { provider: "xai", model: "grok-4.3" };
  const options = {
    env: NO_ENV,
    tools: stubs(),
    skills: new Map([[SKILL.name, SKILL]]),
    models: keyServing(model),
  };
  const log = runLogPath(runsDir, runId);
  const flow = await loadChatFlow(NO_ENV, folder);
  await runFlow(flow, { flow: null, focus: null, ...inputs }, { ...options, llmConfig, log, runId });
  for (const each of sent) {
    await send(log, "owner_messages", typeof each === "string" ? line(each) : each);
    await advance({ ...options, log });
  }
  for (const each of queued) {
    await send(log, "queued", line(each));
    await advance({ ...options, log });
  }
  for (const each of withdrawn) {
    const seq = await send(log, "queued", line(each));
    await withdraw(log, "queued", { events: [seq] });
  }
  if (end) {
    await close(log, "owner_messages");
    await close(log, "queued");
    expect((await advance({ ...options, log })).status).toBe("succeeded");
  }
  return log;
}

test("a model message is the person's /model action, reads back as its choice, and no other message does", () => {
  const choice = { connection: "work", provider: "openai", model: "gpt-5.5" };
  expect(modelMessage(choice, "Ada")).toEqual({
    role: "user",
    author: "Ada",
    parts: [{ type: "action", tool: "/model", arguments: choice }],
  });
  expect(chosenModel(modelMessage(choice, "Ada"), "Ada")).toEqual(choice);
  // Only the person's: another signer's, or an unsigned one, chooses nothing.
  expect(chosenModel(modelMessage(choice, "review_flow r1"), "Ada")).toBeNull();
  const { author: _, ...unsigned } = modelMessage(choice, "Ada");
  expect(chosenModel(unsigned, "Ada")).toBeNull();
  // A user's line isn't a choice, even one written as one, nor is a message authored yian.
  expect(chosenModel(line('/model {"connection":"a","model":"b"}'), "Ada")).toBeNull();
  expect(chosenModel({ ...line('/model {"connection":"a","model":"b"}'), author: "yian" }, "Ada")).toBeNull();
  // Another action, or a /model action without both a connection and a model, chooses nothing.
  const action = (part: Record<string, unknown>) => ({ role: "user", author: "Ada", parts: [{ type: "action", ...part }] });
  expect(chosenModel(action({ tool: "flows_message", arguments: choice }), "Ada")).toBeNull();
  expect(chosenModel(action({ tool: "/model", arguments: { connection: "a" } }), "Ada")).toBeNull();
  expect(chosenModel(action({ tool: "/model", arguments: { provider: "a", model: "b" } }), "Ada")).toBeNull();
  expect(chosenModel(action({ tool: "/model" }), "Ada")).toBeNull();
  // An older chat's log has no provider; one that isn't text is none.
  const older = { connection: "work", model: "gpt-5.5" };
  expect(modelMessage(older, "Ada")["parts"]).toEqual([{ type: "action", tool: "/model", arguments: older }]);
  for (const provider of [undefined, null, 7]) {
    expect(chosenModel(action({ tool: "/model", arguments: { ...older, provider } }), "Ada")).toEqual(older);
  }
  // A name with a space or a newline goes through whole.
  const odd = { connection: "local", model: "my model\nv2" };
  expect(chosenModel(modelMessage(odd, "Ada"), "Ada")).toEqual(odd);
});

test(
  "the folder's chats are listed newest first, with their first line and model",
  async () => {
    await chatRun("s1", root, ["first chat", modelMessage({ connection: "env:OPENAI_API_KEY", model: "gpt-5" }, "the user")]);
    await chatRun("s2", join(tmp), ["another folder"]);
    await chatRun("s3", root, [], { end: true });
    await chatRun("s4", root, ["second chat", "more"], { end: false });
    const sessions = chatSessions(runsDir, root);
    // A chat shows the model it chose, else the one its last reply used; only a choice carries.
    const gpt = { connection: "env:OPENAI_API_KEY", model: "gpt-5" };
    expect(sessions.map((each) => [each.runId, each.firstLine, each.model, each.chosen])).toEqual([
      ["s4", "second chat", { connection: "env:XAI_API_KEY", provider: "xai", model: "grok-4.3" }, null],
      ["s1", "first chat", gpt, gpt],
    ]);
    expect(chatSessions(runsDir, join(tmp, "nowhere"))).toEqual([]);
  },
  TIMEOUT,
);

test(
  "an older chat's pick takes its provider from the last reply on its connection, and one of its own stands",
  async () => {
    const gpt = { connection: "env:OPENAI_API_KEY", model: "gpt-5" };
    const pick = (choice: ModelChoice) => modelMessage(choice, "the user");
    await chatRun("answered", root, [pick(gpt), "hi"]);
    await chatRun("seeded", root, ["hi"], { inputs: { model: gpt } });
    await chatRun("unanswered", root, ["hi", pick(gpt)]);
    await chatRun("known", root, ["hi", pick({ connection: "env:XAI_API_KEY", provider: "openrouter", model: "m" })]);
    expect(Object.fromEntries(chatSessions(runsDir, root).map((each) => [each.runId, each.chosen]))).toEqual({
      answered: { ...gpt, provider: "openai" },
      seeded: { ...gpt, provider: "openai" },
      unanswered: gpt,
      known: { connection: "env:XAI_API_KEY", provider: "openrouter", model: "m" },
    });
  },
  TIMEOUT,
);

test(
  "a chat is named once, from its log, and lists its messages; until then its first line stands in",
  async () => {
    await chatRun("named", root, ["fix my parser", "and its tests"], { name: "Fixing the parser" });
    // A name that's empty once its quotes and invisible characters go leaves the chat unnamed,
    // and named once: the next turn makes no naming call, which the script would run out on.
    await chatRun("unnamed", root, ["hello", "again"], { name: '"\u200b"' });
    await chatRun("seeded", root, ["go on"], { inputs: { title: "Fixing the parser" } });
    await chatRun("queued", root, ["fix my parser"], { queued: ["and its tests"], withdrawn: ["never mind"] });
    const sessions = chatSessions(runsDir, root);
    const shown = sessions.map((each) => [each.runId, each.title, each.firstLine, each.messages]);
    expect(shown).toEqual([
      // A line queued for the next turn counts as one the user typed; one taken back doesn't.
      ["queued", "A named chat", "fix my parser", 4],
      // A chat going on from a named one keeps its name, with no call to name it.
      ["seeded", "Fixing the parser", "go on", 2],
      ["unnamed", "", "hello", 4],
      // The user's two lines and the two replies.
      ["named", "Fixing the parser", "fix my parser", 4],
    ]);
    const seed = await sessionSeed(sessions[3]!, runsDir);
    expect(seed.title).toBe("Fixing the parser");
    expect(seed.messages).toBe(4);
    // The same whatever this process's YIAN_* values are.
    const raised = (name: string) => (name === "YIAN_AGENT_RETRIES" ? "4" : undefined);
    expect(await withEnv(raised, () => sessionSeed(sessions[3]!, runsDir))).toEqual(seed);
    // A chat that tried keeps its empty name, so the one going on from it isn't named either.
    expect((await sessionSeed(sessions[2]!, runsDir)).title).toBe("");
  },
  TIMEOUT,
);

test("a run's chat is its run id less the -r<n> of each flow below the chat, and a chat's is its own", () => {
  expect(["4f1c", "chat-r1", "chat-r2-r3", "chat-1", "chat-1-r1", "chat-r", "chat-r1x", "chat-r1-x"].map(chatOf)).toEqual([
    "4f1c", "chat", "chat", "chat-1", "chat-1", "chat-r", "chat-r1x", "chat-r1-x",
  ]);
});

test(
  "the folder's chats leave out the runs of the flows they started, and theirs, by run id",
  async () => {
    await chatRun("chat", root, ["a chat"]);
    // Runs of the chat flow in the same folder, named as the chat's flow and its flow's try.
    await chatRun("chat-r1", root, ["a flow of it"]);
    await chatRun("chat-r1-r2", root, ["a try of that"]);
    expect(chatSessions(runsDir, root).map((each) => each.runId)).toEqual(["chat"]);
  },
  TIMEOUT,
);

test("a transcript's spoken messages are the user's and assistant's with text", () => {
  const tool = { role: "assistant", parts: [{ type: "tool_call", name: "read_docs" }] };
  const result = { role: "tool", parts: [{ type: "tool_result", content: "docs" }] };
  const reply = { role: "assistant", parts: [{ type: "text", text: "use map" }] };
  expect(spokenCount([[line("how?"), tool, result, reply], [line("thanks")]])).toBe(3);
  expect(spokenCount(null)).toBe(0);
});

test(
  "a chat going on from another counts the messages it started with",
  async () => {
    const reply = { role: "assistant", parts: [{ type: "text", text: "sure" }] };
    const transcript = { summary: "", history: [[line("earlier"), reply]] };
    await chatRun("on", root, ["and now"], { inputs: { transcript, title: "Earlier" } });
    expect(chatSessions(runsDir, root).map((each) => each.messages)).toEqual([4]);
  },
  TIMEOUT,
);

test("a time ago counts seconds, minutes, hours and days, then gives the UTC date", () => {
  const at = Date.parse("2026-10-31T12:00:00.000Z");
  const ago = (seconds: number) => timeAgo("2026-10-31T12:00:00.000Z", at + seconds * 1000);
  expect([ago(0), ago(59), ago(60), ago(3599), ago(3600), ago(86_399), ago(86_400)]).toEqual([
    "0s ago", "59s ago", "1m ago", "59m ago", "1h ago", "23h ago", "1d ago",
  ]);
  expect(ago(29 * 86_400)).toBe("29d ago");
  expect(ago(30 * 86_400)).toBe("2026-10-31");
  // A start a skewed clock puts ahead of now is just now.
  expect(ago(-5)).toBe("0s ago");
  expect(timeAgo("not a time", at)).toBe("not a time");
});

test("a session's picker choice is its name, then when, its messages and model", () => {
  const session = {
    runId: "r",
    log: "/runs/r/log.jsonl",
    startedAt: "2026-10-31T10:00:00.000Z",
    firstLine: "fix my\nparser",
    title: "Fixing the parser",
    messages: 4,
    model: { connection: "work", model: "grok-4" },
    chosen: null,
  };
  const now = Date.parse("2026-10-31T12:00:00.000Z");
  expect(sessionChoice(session, now)).toEqual({
    title: "Fixing the parser",
    detail: "2h ago · 4 messages · work/grok-4",
    also: "fix my parser",
  });
  // Unnamed, its first line stands in; one message, and no model the log names.
  const first = { ...session, title: null, messages: 1, model: null };
  const unnamed = { title: "fix my parser", detail: "2h ago · 1 message" };
  expect(sessionChoice(first, now)).toEqual(unnamed);
  expect(sessionChoice({ ...first, title: "" }, now)).toEqual(unnamed);
  // Invisible and control characters show as escapes, never drawn as they are.
  const hidden = { ...first, firstLine: "fix\u202e me\x07" };
  expect(sessionChoice(hidden, now).title).toBe("fix\\u{202e} me^G");
});

test(
  "a seed holds a chat's transcript, from a finished one or one left waiting, and its model",
  async () => {
    await chatRun("done", root, ["remember 7", modelMessage({ connection: "env:OPENAI_API_KEY", model: "gpt-5" }, "the user")]);
    await chatRun("left", root, ["remember 9"], { end: false });
    const [left, done] = chatSessions(runsDir, root);
    const finished = await sessionSeed(done!, runsDir);
    expect(finished.model).toEqual({ connection: "env:OPENAI_API_KEY", model: "gpt-5" });
    expect(finished.transcript.summary).toBe("");
    // Turn by turn: an action no reply read joins the last turn, as a turn of its own would use
    // up one that compaction keeps.
    const texts = (seed: typeof finished) =>
      seed.transcript.history.map((turn) =>
        turn.map((m) => {
          const [part] = (m as { parts: { text?: string; tool?: string }[] }).parts;
          return part!.text ?? part!.tool;
        }),
      );
    expect(texts(finished)).toEqual([["remember 7", "re: 1", "/model"]]);
    const waiting = await sessionSeed(left!, runsDir);
    expect(texts(waiting)).toEqual([["remember 9", "re: 1"]]);
    // It ran on the defaults, which a chat going on from it uses too.
    expect(waiting.model).toBeNull();
  },
  TIMEOUT,
);

/** A chat loop whose turn state is as it was before the chat noted actions: no `noted`. */
const OLD_STATE_CHAT = `id: old_chat
name: old_chat
input:
  owner_messages: !Inbox(str)
defs:
  turn:
    input:
      summary: !str
      history: !list(list(str))
      closed: !bool
      owner_messages: !Inbox(str)
    nodes:
      heard:
        kind: call
        call: take
        input: {from: "\${input.owner_messages}", take: all}
    output:
      summary: \${input.summary}
      history: \${input.history + [heard.output.events]}
      closed: \${heard.output.closed}
nodes:
  chat:
    kind: loop
    call: turn
    input:
      summary: ""
      history: !list(list(str)) []
      closed: false
      owner_messages: \${input.owner_messages}
    while: not closed
`;

test(
  "a seed from a chat whose turn state has no noted actions holds its turns as they were",
  async () => {
    const log = runLogPath(runsDir, "old");
    const flow = await loadFlow(OLD_STATE_CHAT);
    await runFlow(flow, {}, { env: NO_ENV, log, runId: "old" });
    await send(log, "owner_messages", "hi");
    await close(log, "owner_messages");
    expect((await advance({ env: NO_ENV, log })).status).toBe("succeeded");
    const session = { runId: "old", log, startedAt: "", firstLine: "hi", title: null, messages: 1, model: null, chosen: null };
    const seed = await sessionSeed(session, runsDir);
    expect(seed.transcript).toEqual({ summary: "", history: [["hi"]] });
  },
  TIMEOUT,
);

test(
  "a chat an older yian started goes on with its recorded flows, and a new chat from it with this yian's",
  async () => {
    const write = 'return { role: "user", parts };';
    expect(FLOWS["compact_history.yaml"]).toContain(write);
    const older = FLOWS["compact_history.yaml"]!.replace(
      write,
      'return { role: "user", parts: [{ type: "text", text: "an older transcript" }] };',
    );
    const compaction = await loadFlow(older, { sourceLabel: "compact_history.yaml", env: NO_ENV });
    expect(FLOWS["chat.yaml"]!.includes("- ${recap}\n")).toBe(true);
    const chat = await loadFlow(FLOWS["chat.yaml"]!.replace("- ${recap}\n", "- user: an older summary\n"), {
      sourceLabel: "chat.yaml",
      env: NO_ENV,
      baseDir: root,
      childResolver: async () => compaction,
    });
    const llmConfig = { provider: "xai", model: "grok-4.3" };
    const options = (model: ScriptedModel) => ({
      env: NO_ENV,
      tools: stubs(),
      skills: new Map([[SKILL.name, SKILL]]),
      models: serving(model),
    });
    const folds = (request: Request) => request.messages[0]!.text().startsWith(SUMMARIZER_FIRST_LINE);
    /** What each compaction `model` ran for read. */
    const folded = (model: ScriptedModel) => model.requests.filter(folds).map((request) => request.messages[1]!.text());
    /** The first message each reply `model` gave read. */
    const opened = (model: ScriptedModel) =>
      model.requests.filter((request) => !folds(request)).map((request) => request.messages[1]!.text());
    // Four turns, as many as compaction keeps, any three of them over its budget: each turn that
    // answers past them folds the oldest first.
    const turn = (n: number) => [{ ...line(`${n}${"x".repeat(11_000)}`), author: "review r1" }];
    const inputs = { flow: null, focus: null, title: "A chat" };

    const started = runLogPath(runsDir, "started");
    const transcript = { summary: "", history: [1, 2, 3, 4].map(turn) };
    const waits = new ScriptedModel([], llmConfig);
    await runFlow(chat, { ...inputs, transcript }, { ...options(waits), llmConfig, log: started, runId: "started" });
    // In another folder, going on reads the flow from the log, as another process does.
    const log = runLogPath(runsDir, "moved");
    cpSync(join(started, ".."), join(log, ".."), { recursive: true });
    const old = new ScriptedModel(["ok", "S1", "ok"].map(textReply), llmConfig);
    for (const each of ["go on", "and on"]) {
      await send(log, "owner_messages", line(each));
      expect((await advance({ ...options(old), log })).status).toBe("waiting");
    }
    expect(folded(old)).toEqual(["an older transcript"]);
    expect(opened(old)).toEqual(["an older summary", "an older summary"]);

    const session = {
      runId: "moved", log, startedAt: "", firstLine: "go on", title: null, messages: 4, model: null, chosen: null,
    };
    const seed = await sessionSeed(session, runsDir);
    expect(seed.transcript.summary).toBe("S1");
    const model = new ScriptedModel(["S3", "ok"].map(textReply), llmConfig);
    const next = runLogPath(runsDir, "next");
    await runFlow(await loadChatFlow(NO_ENV, root), { ...inputs, transcript: seed.transcript }, {
      ...options(model),
      llmConfig,
      log: next,
      runId: "next",
    });
    await send(next, "owner_messages", line("where were we?"));
    await advance({ ...options(model), log: next });
    const [oldest] = turn(2);
    expect(folded(model).map((text) => text.split("\n").map((entry) => JSON.parse(entry)))).toEqual([
      [{ previous_summary: "S1" }, { role: "user", author: "review r1", text: oldest!.parts[0]!.text }],
    ]);
    expect(opened(model)).toEqual([expect.stringMatching(/^A model, not the user, wrote this summary .*: "S3"$/)]);
  },
  TIMEOUT,
);

test(
  "a seed lists the earlier chat's children, and theirs, left waiting, not those that ended",
  async () => {
    await chatRun("chat", root, ["hi"]);
    const waiting = await chatRun("chat-r1", tmp, ["child"], { end: false });
    await chatRun("chat-r2", tmp, ["child"], { end: true });
    // A run a child started, as an authoring run starts its tries.
    const nested = await chatRun("chat-r2-r3", tmp, ["try"], { end: false });
    // Another chat's, and a chat whose id only starts with this one's.
    await chatRun("other-r4", tmp, ["x"], { end: false });
    await chatRun("chat-1-r5", tmp, ["x"], { end: false });
    const [session] = chatSessions(runsDir, root);
    const seed = await sessionSeed(session!, runsDir);
    expect(seed.waiting.sort((a, b) => a.run.localeCompare(b.run))).toEqual([
      { run: "chat-r1", kind: "inbox", log: waiting },
      { run: "chat-r2-r3", kind: "inbox", log: nested },
    ]);
  },
  TIMEOUT,
);

/**
 * A chat started with `inputs`, its connection there for each AGENT for which `there` holds, the model answering with
 * `replies`. `move` sends `text` to its inbox, or its queue, and advances it; returns whether its connection stopped it.
 */
async function losingChat(
  there: (nodeId: string) => boolean,
  replies: ConstructorParameters<typeof ScriptedModel>[0],
  { inputs = {}, tools = {} }: { inputs?: Record<string, unknown>; tools?: Record<string, unknown> } = {},
) {
  const models = keyServing(new ScriptedModel(replies, { provider: "xai", model: "grok-4.3" }));
  const build = models.createModel;
  models.createModel = (config, options) => {
    if (there(options.nodeId)) return build(config, options);
    throw new ConnectionFault({ code: "provider.connection_missing", connection: "env:XAI_API_KEY" });
  };
  const options = { env: NO_ENV, tools: { ...stubs(), ...tools }, skills: new Map([[SKILL.name, SKILL]]), models };
  const log = runLogPath(runsDir, "losing");
  await runFlow(await loadChatFlow(NO_ENV, root), { flow: null, focus: null, ...inputs }, {
    ...options,
    llmConfig: { provider: "xai", model: "grok-4.3" },
    log,
    runId: "losing",
  });
  const move = async (text: string | Record<string, unknown>, inbox = "owner_messages"): Promise<boolean> => {
    await send(log, inbox, typeof text === "string" ? line(text) : text);
    try {
      await advance({ ...options, log });
      return false;
    } catch (error) {
      if (!(error instanceof ConnectionFault)) throw error;
      return true;
    }
  };
  const seed = () => sessionSeed({ runId: "losing", log, title: null, chosen: null }, runsDir);
  return { log, move, seed };
}

test(
  "the seed of a chat that its connection stopped has its transcript so far, and the lines that had no reply",
  async () => {
    let there = false;
    const transcript = { summary: "S", history: [[line("before"), { role: "assistant", parts: [{ type: "text", text: "re: before" }] }]] };
    const { log, move, seed } = await losingChat(() => there, [textReply("re: all")], { inputs: { transcript, title: "Old name" } });
    expect(await move("one")).toBe(true);
    expect(await move("two", "queued")).toBe(true);
    const taken = await send(log, "queued", line("three"));
    await withdraw(log, "queued", { events: [taken] });
    // No turn ended: it is what the chat started with.
    expect(await seed()).toMatchObject({ transcript, title: "Old name", messages: 2, unanswered: ["one", "two"] });
    there = true;
    expect(await move("four")).toBe(false);
    const answered = await seed();
    // What was queued waits for a turn of its own.
    expect(answered).toMatchObject({ title: "Old name", unanswered: ["two"] });
    expect(answered.transcript.history).toHaveLength(2);
  },
  TIMEOUT,
);

test(
  "the seed of a chat that its connection stopped has the reports no reply read in its last turn, and those it read once",
  async () => {
    let there = true;
    const replies = [textReply("re: one"), textReply("re: two")];
    const { log, move, seed } = await losingChat(() => there, replies, { inputs: { title: "Named" } });
    const report = (text: string) => ({ role: "user", author: "f (r1)", parts: [{ type: "text", text }] });
    const said = async () =>
      (await seed()).transcript.history.map((turn) => turn.map((each) => (each as { parts: { text?: string }[] }).parts[0]!.text));
    expect(await move("one")).toBe(false);
    there = false;
    // One a turn read before it stopped, and one no move read.
    expect(await move(report("first result"))).toBe(true);
    await send(log, "owner_messages", report("second result"));
    expect(await said()).toEqual([["one", "re: one", "first result", "second result"]]);
    expect((await seed()).unanswered).toEqual([]);
    there = true;
    expect(await move("two")).toBe(false);
    expect(await said()).toEqual([
      ["one", "re: one"],
      ["first result", "second result", "two", "re: two"],
    ]);
  },
  TIMEOUT,
);

test(
  "a turn stopped after its reply, as the chat is named, has that reply in the seed, and a line it read meanwhile no more",
  async () => {
    let log = "";
    const list_flows = tool({
      name: "list_flows",
      description: "list_flows",
      parameters: { type: "object", properties: {} },
      execute: async () => {
        await send(log, "owner_messages", line("and this"));
        return "none";
      },
    });
    const replies = [callReply(["list_flows", {}, "c1"]), textReply("re: both")];
    const chat = await losingChat((nodeId) => !nodeId.endsWith("/naming"), replies, { tools: { list_flows } });
    log = chat.log;
    expect(await chat.move("one")).toBe(true);
    await send(log, "owner_messages", line("later"));
    const { transcript, title, messages, unanswered } = await chat.seed();
    const said = transcript.history.map((turn) => turn.map((each) => (each as { parts: { text?: string }[] }).parts[0]!.text ?? null));
    expect(said).toEqual([["one", null, null, "and this", "re: both"]]);
    expect([title, messages, unanswered]).toEqual([null, 3, ["later"]]);
  },
  TIMEOUT,
);
