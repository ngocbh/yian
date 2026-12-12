/**
 * How the command line binds memory inputs: the default identity of an unbound input
 * (`<project key>/<flow id>/<input>`) and its location under `~/.yian/memory`, confined there;
 * `--memory NAME=PATH`; and memory inputs refused as values. Runs go through `main`, with `HOME`
 * a temporary folder.
 */
import { spawnSync } from "node:child_process";
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { PassThrough } from "node:stream";

import { main } from "../../src/cli/index.ts";
import {
  bindMemories,
  checkDefaultLocation,
  defaultIdentity,
  defaultLocation,
  projectKey,
  withoutLocations,
} from "../../src/cli/memory_bind.ts";
import type { CliIo } from "../../src/cli/utils.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import type { Embed } from "../../src/llm/embeddings.ts";
import type { FileMemory } from "../../src/memory/file.ts";
import { VectorDBMemory } from "../../src/memory/vectordb.ts";
import { runtime } from "../../src/platform.ts";
import { parseJson } from "../../src/typesys/json.ts";
import { foreignHotJournal, foreignWal } from "../helpers/memory_fakes.ts";
import { loadSchema, type Schema, validate } from "../helpers/schema.ts";

let tmp: string;
let home: string;

beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-memory-bind-")));
  home = join(tmp, "home");
  mkdirSync(join(home, ".yian", "memory"), { recursive: true });
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

describe("default identities", () => {
  test("a project key is the cleaned folder name and 8 hex digits of its real path", () => {
    expect(projectKey("/home/ada/My Project!")).toMatch(/^My-Project--[0-9a-f]{8}$/);
    expect(projectKey("/home/ada/...")).toMatch(/^project-[0-9a-f]{8}$/);
    expect(projectKey("/home/ada/.-x")).toMatch(/^x-[0-9a-f]{8}$/);
    expect(projectKey(`/x/${"a".repeat(40)}`)).toMatch(/^a{32}-[0-9a-f]{8}$/);
    // The hash tells two folders of one name apart.
    expect(projectKey("/a/proj")).not.toBe(projectKey("/b/proj"));
    expect(projectKey("/a/proj")).toBe(projectKey("/a/proj"));
  });

  test("a default identity needs a plain flow id", () => {
    expect(defaultIdentity("/p/proj", "answer-questions", "lessons")).toMatch(
      /^proj-[0-9a-f]{8}\/answer-questions\/lessons$/,
    );
    const refusal =
      "give the flow a plain `id:` of at most 100 characters (letters, digits, `.`, `_`, `-`) " +
      "or bind `lessons` with --memory";
    expect(() => defaultIdentity("/p/proj", "Answer questions", "lessons")).toThrow(refusal);
    expect(() => defaultIdentity("/p/proj", ".hidden", "lessons")).toThrow(refusal);
    expect(() => defaultIdentity("/p/proj", null, "lessons")).toThrow(refusal);
    // A host without --memory doesn't suggest it.
    expect(() => defaultIdentity("/p/proj", ".hidden", "lessons", false)).toThrow(
      "give the flow a plain `id:` of at most 100 characters (letters, digits, `.`, `_`, `-`) " +
        "so `lessons` gets a default memory",
    );
  });
});

describe("withoutLocations", () => {
  test("takes out the memory's folder, ~/.yian/memory and ~/.yian wherever they point, then the home", () => {
    const elsewhere = join(tmp, "elsewhere");
    mkdirSync(join(elsewhere, "mem"), { recursive: true });
    mkdirSync(join(home, ".yian"), { recursive: true });
    rmSync(join(home, ".yian", "memory"), { recursive: true });
    symlinkSync(join(elsewhere, "mem"), join(home, ".yian", "memory"));
    const root = join(elsewhere, "mem", "p", "f", "lessons");
    const message =
      `EACCES '${join(elsewhere, "mem", "p")}' '${root}/x.md' '${join(home, ".yian", "runs")}' ` +
      `'${join(home, "notes")}' '${home}2'`;
    const scrubbed = (withoutLocations(Object.assign(new Error(message), { code: "EACCES" }), home, [root]) as Error)
      .message;
    expect(scrubbed).toBe(
      "EACCES '~/.yian/memory/p' 'the memory's folder/x.md' '~/.yian/runs' '~/notes' " + `'${home}2'`,
    );
  });

  test("one pass: a replacement isn't matched again, and a path before `.` or `]` is replaced", () => {
    // `~/.yian/memory` holds this home's text, which a second pass would replace again.
    const scrub = (message: string) => (withoutLocations(new Error(message), "/memory", []) as Error).message;
    expect(scrub("EACCES '/memory/.yian/memory/p'")).toBe("EACCES '~/.yian/memory/p'");
    expect(scrub("at /memory/notes.")).toBe("at ~/notes.");
    expect(scrub("[/memory]")).toBe("[~]");
    expect(scrub("/memory2 stays")).toBe("/memory2 stays");
  });

  test("a home of / is left in place, so no path turns into ~", () => {
    const message = "EACCES: permission denied, mkdir '/srv/x'";
    expect((withoutLocations(new Error(message), "/", []) as Error).message).toBe(message);
  });
});

describe("default locations", () => {
  test("a FileMemory default is a folder; a VectorDBMemory default is <identity>.db", () => {
    const root = join(home, ".yian", "memory");
    expect(defaultLocation(home, "proj-1234abcd/f/lessons", "FileMemory")).toBe(join(root, "proj-1234abcd/f/lessons"));
    expect(defaultLocation(home, "proj-1234abcd/f/cases", "VectorDBMemory")).toBe(
      join(root, "proj-1234abcd/f/cases.db"),
    );
  });

  test("a symlinked component under ~/.yian/memory, or a path leaving it, is refused", () => {
    const outside = join(tmp, "outside");
    mkdirSync(outside);
    symlinkSync(outside, join(home, ".yian/memory/proj-1234abcd"));
    // Written from `~`: the message names no location.
    expect(() => checkDefaultLocation(home, "proj-1234abcd/f/lessons")).toThrow(
      "~/.yian/memory/proj-1234abcd is a symlink",
    );
    expect(() => checkDefaultLocation(home, "../x/f/lessons")).toThrow("leaves ~/.yian/memory");
    expect(() => checkDefaultLocation(home, "a/../../x")).toThrow("leaves ~/.yian/memory");
    expect(() => checkDefaultLocation(home, ".")).toThrow("leaves ~/.yian/memory");
  });

  test("a file where a folder of the location should be is refused", () => {
    const root = join(home, ".yian", "memory");
    mkdirSync(join(root, "proj-1234abcd"));
    writeFileSync(join(root, "proj-1234abcd", "f"), "");
    expect(() => checkDefaultLocation(home, "proj-1234abcd/f/lessons")).toThrow(
      "~/.yian/memory/proj-1234abcd/f isn't a folder",
    );
  });

  test("a location that doesn't exist yet, or under a ~/.yian/memory that doesn't, passes", () => {
    expect(checkDefaultLocation(home, "proj-1234abcd/f/lessons")).toBe(
      join(home, ".yian", "memory", "proj-1234abcd/f/lessons"),
    );
    const bare = join(tmp, "bare");
    expect(checkDefaultLocation(bare, "proj-1234abcd/f/lessons")).toBe(
      join(bare, ".yian", "memory", "proj-1234abcd/f/lessons"),
    );
  });

  test("~/.yian/memory itself may be a symlink: the location stays under where it points", () => {
    const elsewhere = join(tmp, "elsewhere");
    mkdirSync(elsewhere);
    const other = join(tmp, "other-home");
    mkdirSync(join(other, ".yian"), { recursive: true });
    symlinkSync(elsewhere, join(other, ".yian", "memory"));
    expect(checkDefaultLocation(other, "p/f/lessons")).toBe(join(other, ".yian", "memory", "p/f/lessons"));
  });
});

/**
 * Run `yian` with `args`, `HOME` the temporary home, `vars` added to its environment and `extra`
 * to its io; return the exit code and both streams.
 */
async function yian(args: readonly string[], vars: Record<string, string> = {}, extra: Partial<CliIo> = {}) {
  const out: string[] = [];
  const err: string[] = [];
  const env: Record<string, string> = { HOME: home, ...vars };
  const io: CliIo = {
    stdout: { write: async (text) => void out.push(text) },
    stderr: { write: async (text) => void err.push(text) },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(env, name) ? env[name] : undefined),
    // The system's own record of the home folder is never read in a test.
    accountHome: () => null,
    ...extra,
  };
  const code = await main([...args], io);
  return { code, stdout: out.join(""), stderr: err.join("") };
}

/** Write `text` as `<tmp>/proj/<name>` (the project folder made if missing); return its path. */
function flowFile(text: string, name = "flow.yaml"): string {
  const dir = join(tmp, "proj");
  mkdirSync(dir, { recursive: true });
  const path = join(dir, name);
  writeFileSync(path, text);
  return path;
}

/** A flow that appends a line to its memory's index. */
const APPEND = `id: answer
name: answer
input:
  lessons: !FileMemory
nodes:
  add:
    kind: call
    call: {lessons: append}
    input:
      path: MEMORY.md
      text: Check sums twice.
output: \${add.output.path}
`;

/** A flow whose two memory inputs each append a file. */
const TWO = `id: two
name: two
input:
  lessons: !FileMemory
  notes: !FileMemory
nodes:
  a:
    kind: call
    call: {lessons: append}
    input: {path: a.md, text: from lessons}
  b:
    kind: call
    call: {notes: append}
    depends_on: [a]
    input: {path: b.md, text: from notes}
output: \${b.output.path}
`;

/** The run folders under the temporary home. */
function runFolders(): string[] {
  const runs = join(home, ".yian", "runs");
  return existsSync(runs) ? readdirSync(runs).filter((name) => name !== "index.sqlite") : [];
}

describe("--memory", () => {
  test("binds a memory input to a folder, which the run creates", async () => {
    const notes = join(tmp, "notes");
    const result = await yian(["run", flowFile(APPEND), "--quiet", "--memory", `lessons=${notes}`]);
    expect(result.code, result.stderr).toBe(0);
    expect(result.stdout).toBe("MEMORY.md\n");
    expect(readFileSync(join(notes, "MEMORY.md"), "utf8")).toContain("Check sums twice.");
    // A memory given a path and no identity takes one from its real path, never the path itself.
    expect(readFileSync(join(notes, ".yian", "identity"), "utf8")).toMatch(/^at-[0-9a-f]{16}$/);
  });

  test("a path starting ~/ is under the home, as the shell would expand it", async () => {
    const result = await yian(["run", flowFile(APPEND), "--quiet", "--memory=lessons=~/notes"]);
    expect(result.code, result.stderr).toBe(0);
    expect(readFileSync(join(home, "notes", "MEMORY.md"), "utf8")).toContain("Check sums twice.");
  });

  test("spaces around the name and the path are dropped", async () => {
    const notes = join(tmp, "notes");
    const result = await yian(["run", flowFile(APPEND), "--quiet", "--memory", ` lessons = ${notes} `]);
    expect(result.code, result.stderr).toBe(0);
    expect(readFileSync(join(notes, "MEMORY.md"), "utf8")).toContain("Check sums twice.");
  });

  test("two inputs given one path, however spelled, share one memory", async () => {
    const shared = join(tmp, "shared");
    const args = ["--memory", `lessons=${shared}`, "--memory", `notes=${join(tmp, "proj", "..", "shared")}/`];
    const result = await yian(["run", flowFile(TWO), "--quiet", ...args]);
    expect(result.code, result.stderr).toBe(0);
    expect(readFileSync(join(shared, "a.md"), "utf8")).toContain("from lessons");
    expect(readFileSync(join(shared, "b.md"), "utf8")).toContain("from notes");
  });

  test("a flag naming another input's default memory is a usage error, whichever input comes first", async () => {
    const flow = flowFile(TWO);
    const project = realpathSync(join(tmp, "proj"));
    for (const [flagged, other] of [
      ["notes", "lessons"],
      ["lessons", "notes"],
    ] as const) {
      const location = defaultLocation(home, defaultIdentity(project, "two", other), "FileMemory");
      const result = await yian(["run", flow, "--quiet", "--memory", `${flagged}=${location}`]);
      expect(result.code, result.stderr).toBe(2);
      expect(result.stderr).toContain(
        `Invalid value for --memory: \`${flagged}=${location}\` points at \`${other}\`'s default memory`,
      );
    }
    expect(runFolders()).toEqual([]);
  });

  test("/, the home folder, or a folder holding ~/.yian can't be a memory, however it is reached", async () => {
    const flow = flowFile(APPEND);
    symlinkSync(home, join(tmp, "home-link"));
    for (const [path, refusal] of [
      ["/", "`/` can't be a memory: it holds the whole file system"],
      [home, "`~` can't be a memory: it holds your home's files"],
      [join(tmp, "home-link"), "`~` can't be a memory: it holds your home's files"],
      [tmp, `\`${tmp}\` can't be a memory: it holds ~/.yian`],
      [join(home, ".yian"), `\`${join(home, ".yian")}\` can't be a memory: it holds ~/.yian`],
    ] as const) {
      const result = await yian(["run", flow, "--quiet", "--memory", `lessons=${path}`]);
      expect(result.code, path).toBe(2);
      expect(result.stderr).toContain(`Invalid value for --memory: ${refusal}`);
    }
    expect(existsSync(join(home, ".yian", "identity"))).toBe(false);
    expect(existsSync(join(home, ".yian", ".yian"))).toBe(false);
    expect(runFolders()).toEqual([]);
  });

  test("the account's own home, and a folder holding its .yian, can't be a memory when HOME is elsewhere", async () => {
    const flow = flowFile(APPEND);
    const account = join(tmp, "account");
    mkdirSync(join(account, ".yian"), { recursive: true });
    symlinkSync(account, join(tmp, "account-link"));
    const accountHome = () => account;
    for (const [path, refusal] of [
      [account, `\`${account}\` can't be a memory: it holds your home's files`],
      [join(tmp, "account-link"), `\`${join(tmp, "account-link")}\` can't be a memory: it holds your home's files`],
      [join(account, ".yian"), `\`${join(account, ".yian")}\` can't be a memory: it holds ${join(account, ".yian")}`],
    ] as const) {
      const result = await yian(["run", flow, "--quiet", "--memory", `lessons=${path}`], {}, { accountHome });
      expect(result.code, path).toBe(2);
      expect(result.stderr).toContain(`Invalid value for --memory: ${refusal}`);
    }
    expect(readdirSync(account)).toEqual([".yian"]);
    expect(readdirSync(join(account, ".yian"))).toEqual([]);
    expect(runFolders()).toEqual([]);

    // When the system can't say, HOME alone is checked.
    const flag = `lessons=${account}`;
    const unknown = await yian(["run", flow, "--quiet", "--memory", flag], {}, { accountHome: () => null });
    expect(unknown.code, unknown.stderr).toBe(0);
  });

  test("accountHome is the account's own home on both runtimes, whatever HOME the process starts with", () => {
    const source = JSON.stringify(new URL("../../src/cli/memory_bind.ts", import.meta.url).href);
    const flags = runtime === "bun" ? ["--no-install"] : ["--input-type=module"];
    const shown = (script: string, env: Record<string, string>) => {
      const child = spawnSync(process.execPath, [...flags, "-e", script], { env, encoding: "utf8", timeout: 20_000 });
      expect(child.stderr).toBe("");
      return child.stdout.trim();
    };
    // Without `HOME`, both runtimes ask the system.
    const own = shown('import { userInfo } from "node:os"; console.log(userInfo().homedir);', {});
    expect(own).toStartWith("/");
    expect(own).not.toBe(home);
    const script = `const { accountHome } = await import(${source}); console.log(accountHome());`;
    expect(shown(script, { HOME: home })).toBe(own);
  });

  test("a flag naming no memory input, a .db for a FileMemory, a repeat or a bad form is a usage error", async () => {
    const flow = flowFile(TWO);
    const cases: [string[], string][] = [
      [["--memory", "nope=x"], "the flow has no memory input `nope`"],
      [["--memory", "lessons=x.db"], "`lessons` is a FileMemory, a folder, not a .db file"],
      [["--memory", "lessons=a", "--memory", "lessons=b"], "`lessons` is given twice"],
      [["--memory", "lessons"], "--memory must be NAME=PATH (got 'lessons')"],
      [["--memory", "lessons="], "`lessons` needs a path"],
    ];
    for (const [flags, message] of cases) {
      const result = await yian(["run", flow, "--quiet", ...flags]);
      expect(result.code, result.stderr).toBe(2);
      expect(result.stderr).toContain("--memory");
      expect(result.stderr).toContain(message);
    }
    expect(runFolders()).toEqual([]);
  });

  test("a flag naming an input that isn't a memory is a usage error", async () => {
    const flow = flowFile(APPEND.replace("  lessons: !FileMemory\n", "  lessons: !FileMemory\n  topic: !str\n"));
    const result = await yian(["run", flow, "--quiet", "--input", "topic=x", "--memory", "topic=x"]);
    expect(result.code).toBe(2);
    expect(result.stderr).toContain("Invalid value for --memory: input `topic` isn't a memory");
  });

  test("a memory input given as a value is refused: bind it with --memory", async () => {
    const flow = flowFile(APPEND);
    const given = await yian(["run", flow, "--quiet", "--input", "lessons=x"]);
    expect(given.code).toBe(2);
    expect(given.stderr).toContain("`lessons` is a memory; bind it with --memory");
    const inputs = join(tmp, "inputs.json");
    writeFileSync(inputs, '{"lessons": 1}');
    const fromFile = await yian(["run", flow, "--quiet", "--inputs", inputs]);
    expect(fromFile.code).toBe(2);
    expect(fromFile.stderr).toContain("`lessons` is a memory; bind it with --memory");
    expect(runFolders()).toEqual([]);
  });
});

/** The one project folder under `~/.yian/memory`, and the project key it is named by. */
function projectFolder(): { key: string; path: string } {
  const root = join(home, ".yian", "memory");
  const keys = readdirSync(root);
  expect(keys).toHaveLength(1);
  expect(keys[0]).toMatch(/^proj-[0-9a-f]{8}$/);
  return { key: keys[0]!, path: join(root, keys[0]!) };
}

/** Server-Sent Events of an OpenAI Responses stream answering "ok". */
const RESPONSES_REPLY = (() => {
  const message = { id: "msg_1", type: "message", role: "assistant", content: [{ type: "output_text", text: "ok" }] };
  const events: [string, Record<string, unknown>][] = [
    ["response.output_item.added", { output_index: 0, item: { ...message, content: [] } }],
    ["response.output_text.delta", { output_index: 0, content_index: 0, item_id: "msg_1", delta: "ok" }],
    ["response.completed", { response: { id: "resp_1", status: "completed", output: [message] } }],
  ];
  const lines = events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify({ type: event, ...data })}\n\n`);
  return lines.join("");
})();

/** Run `body` with a `fetch` that answers every model request "ok", recording each body sent. */
async function withModel<T>(body: (sent: string[]) => Promise<T>): Promise<T> {
  const original = globalThis.fetch;
  const sent: string[] = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    sent.push(await new Request(input as string, init).text());
    return new Response(RESPONSES_REPLY, { headers: { "content-type": "text/event-stream" } });
  }) as typeof fetch;
  try {
    return await body(sent);
  } finally {
    globalThis.fetch = original;
  }
}

/** A flow whose agent reads the memory's recall, then appends the question to its index. */
const RECALL = `id: answer
name: answer
llm_config: {provider: openai, model: offline-model}
input:
  question: !str
  lessons: !FileMemory
nodes:
  reply:
    kind: agent
    input:
      lessons: \${input.lessons}
      question: \${input.question}
    prompt:
      - user: |-
          <memory name="lessons">
          \${lessons}
          </memory>
      - user: \${question}
    output: !str
  keep:
    kind: call
    call: {lessons: append}
    depends_on: [reply]
    input:
      path: MEMORY.md
      text: \${input.question}
output: \${reply.output}
`;

describe("a default location changed between the bind and the open", () => {
  /** Bind `APPEND`'s `lessons` to its default under the temporary home, the project folder made. */
  async function bound() {
    const flow = await loadFlow(APPEND, { searchPaths: [join(tmp, "proj")], sourceLabel: "flow.yaml" });
    const created: unknown[] = [];
    const note = (each: unknown) => void created.push(each);
    const { lessons } = bindMemories(flow, [], { home, note, project: realpathSync(join(tmp, "proj")) });
    return { lessons: lessons!, created };
  }
  const open = (memory: { open: FileMemory["open"] }) =>
    memory.open({ create: true, itemType: null, signal: new AbortController().signal });

  test("a folder swapped for a symlink after the bind is refused at the open, and nothing is made", async () => {
    mkdirSync(join(tmp, "proj"));
    const key = projectKey(join(tmp, "proj"));
    mkdirSync(join(home, ".yian", "memory", key));
    const { lessons, created } = await bound();
    // yian run prompts for inputs and keys between the bind and the open.
    const outside = join(tmp, "outside");
    mkdirSync(outside);
    rmSync(join(home, ".yian", "memory", key), { recursive: true });
    symlinkSync(outside, join(home, ".yian", "memory", key));
    await expect(open(lessons)).rejects.toThrow(`~/.yian/memory/${key} is a symlink`);
    expect(readdirSync(outside)).toEqual([]);
    expect(created).toEqual([]);
  });

  test("~/.yian/memory moved elsewhere after the bind is refused at the open", async () => {
    mkdirSync(join(tmp, "proj"));
    const { lessons } = await bound();
    const elsewhere = join(tmp, "elsewhere");
    mkdirSync(elsewhere);
    rmSync(join(home, ".yian", "memory"), { recursive: true });
    symlinkSync(elsewhere, join(home, ".yian", "memory"));
    await expect(open(lessons)).rejects.toThrow("changed after it was checked");
    expect(readdirSync(elsewhere)).toEqual([]);
  });
});

describe("a memory that fails to start", () => {
  test("another memory at the default location refuses the run: a setup failure, as text and --json", async () => {
    const flow = flowFile(APPEND);
    const identity = defaultIdentity(realpathSync(join(tmp, "proj")), "answer", "lessons");
    const location = defaultLocation(home, identity, "FileMemory");
    mkdirSync(join(location, ".yian", "tmp"), { recursive: true });
    writeFileSync(join(location, ".yian", "identity"), "someone/else");
    const text = await yian(["run", flow, "--quiet"]);
    expect(text.code).toBe(1);
    expect(text.stderr).toContain(`run failed: memory \`lessons\`: this memory is`);
    // Reported, not thrown: no stack.
    expect(text.stderr).not.toContain("    at ");
    const json = await yian(["run", flow, "--quiet", "--json"]);
    expect(json.code).toBe(1);
    const { error } = JSON.parse(json.stdout);
    expect(error.code).toBe("run.setup");
    expect(error.message).toStartWith("memory `lessons`: this memory is");
  });

  test("a file where the memory's folder goes refuses the run: a setup failure", async () => {
    const flow = flowFile(APPEND);
    const identity = defaultIdentity(realpathSync(join(tmp, "proj")), "answer", "lessons");
    const location = defaultLocation(home, identity, "FileMemory");
    mkdirSync(dirname(location), { recursive: true });
    writeFileSync(location, "");
    const json = await yian(["run", flow, "--quiet", "--json"]);
    expect(json.code).toBe(1);
    expect(json.stderr).not.toContain("    at ");
    expect(JSON.parse(json.stdout).error).toMatchObject({
      code: "run.setup",
      message: expect.stringContaining("isn't a folder"),
    });
  });

  test("a flow id longer than 100 characters isn't plain: refused before anything is written", async () => {
    const plain =
      "give the flow a plain `id:` of at most 100 characters (letters, digits, `.`, `_`, `-`) " +
      "or bind `lessons` with --memory";
    expect(() => defaultIdentity("/p/proj", "x".repeat(101), "lessons")).toThrow(plain);
    expect(defaultIdentity("/p/proj", "x".repeat(100), "lessons")).toEndWith(`/${"x".repeat(100)}/lessons`);
    const long = flowFile(APPEND.replace("id: answer", `id: ${"x".repeat(300)}`));
    const result = await yian(["run", long, "--quiet", "--json"]);
    expect(result.code).toBe(1);
    expect(JSON.parse(result.stdout).error.message).toBe(plain);
    expect(runFolders()).toEqual([]);
    expect(readdirSync(join(home, ".yian", "memory"))).toEqual([]);
  });
});

describe("default memories", () => {
  test("an unbound memory input gets its project's default, and the run says it created it", async () => {
    const result = await yian(["run", flowFile(APPEND), "--quiet"]);
    expect(result.code, result.stderr).toBe(0);
    const { key, path } = projectFolder();
    const location = join(path, "answer", "lessons");
    expect(readFileSync(join(location, "MEMORY.md"), "utf8")).toContain("Check sums twice.");
    expect(readFileSync(join(location, ".yian", "identity"), "utf8")).toBe(`${key}/answer/lessons`);
    expect(result.stderr).toContain(`memory lessons: ${key}/answer/lessons at ${location} (new)\n`);
    // Private, as the run folders are.
    for (const folder of [path, join(path, "answer"), location]) expect(statSync(folder).mode & 0o777).toBe(0o700);
  });

  test("yian status --json lists each run's memory identities", async () => {
    expect((await yian(["run", flowFile(APPEND), "--quiet"])).code).toBe(0);
    const { key } = projectFolder();
    const status = await yian(["status", "--json"]);
    expect(status.code, status.stderr).toBe(0);
    const schema = loadSchema("cli.schema.json");
    const runsDocument = (schema.$defs as Record<string, Schema>).runs_document!;
    expect(validate(schema, runsDocument, parseJson(status.stdout, "plain"))).toEqual([]);
    const [run] = JSON.parse(status.stdout).runs;
    expect(run.memories).toEqual([{ input: "lessons", identity: `${key}/answer/lessons`, type: "FileMemory" }]);
    // Identities only: the folder is nowhere in the listing.
    expect(status.stdout).not.toContain(join(home, ".yian", "memory"));
  });

  test("a second run says nothing about the memory, and its prompt holds what the first appended", async () => {
    const vars = {
      OPENAI_API_KEY: "sk-fake",
      YIAN_AUTH_FILE: join(tmp, "auth.json"),
      XDG_CONFIG_HOME: join(tmp, "xdg"),
    };
    const flow = flowFile(RECALL);
    await withModel(async (sent) => {
      const first = await yian(["run", flow, "--quiet", "--input", "question=What is 2+2?"], vars);
      expect(first.code, first.stderr).toBe(0);
      expect(first.stderr).toContain("(new)");
      expect(sent).toHaveLength(1);
      expect(sent[0]).not.toContain("What is 2+2?\\n</memory>");
      const second = await yian(["run", flow, "--quiet", "--input", "question=And 3+3?"], vars);
      expect(second.code, second.stderr).toBe(0);
      expect(second.stderr).not.toMatch(/^memory /m);
      expect(sent).toHaveLength(2);
      expect(sent[1]).toContain("What is 2+2?\\n</memory>");
    });
  });

  test("a --memory folder that holds files is adopted: one (new) line, and none on the next run", async () => {
    const notes = join(tmp, "notes");
    mkdirSync(notes);
    writeFileSync(join(notes, "old.md"), "Kept.\n");
    const flow = flowFile(APPEND);
    const first = await yian(["run", flow, "--quiet", "--memory", `lessons=${notes}`]);
    expect(first.code, first.stderr).toBe(0);
    const identity = readFileSync(join(notes, ".yian", "identity"), "utf8");
    expect(first.stderr.match(/\(new\)/g)).toHaveLength(1);
    expect(first.stderr).toContain(`memory lessons: ${identity} at ${notes} (new)\n`);
    expect(readFileSync(join(notes, "old.md"), "utf8")).toBe("Kept.\n");
    const second = await yian(["run", flow, "--quiet", "--memory", `lessons=${notes}`]);
    expect(second.code, second.stderr).toBe(0);
    expect(second.stderr).not.toMatch(/^memory /m);
  });

  test("an Optional memory input left unbound stays null: no default is made for it", async () => {
    const optional = "  lessons: !FileMemory\n  notes: !Optional(FileMemory)\n";
    const flow = flowFile(APPEND.replace("  lessons: !FileMemory\n", optional));
    const result = await yian(["run", flow, "--quiet"]);
    expect(result.code, result.stderr).toBe(0);
    expect(readdirSync(join(projectFolder().path, "answer"))).toEqual(["lessons"]);
    expect(result.stderr).not.toContain("memory notes");
  });

  test("a flow whose id isn't plain is refused before any log or memory is written", async () => {
    const result = await yian(["run", flowFile(APPEND.replace("id: answer", 'id: "Answer questions"')), "--quiet"]);
    expect(result.code).toBe(1);
    expect(result.stderr).toContain(
      "give the flow a plain `id:` of at most 100 characters (letters, digits, `.`, `_`, `-`) " +
        "or bind `lessons` with --memory",
    );
    expect(runFolders()).toEqual([]);
    expect(readdirSync(join(home, ".yian", "memory"))).toEqual([]);
    // --memory binds it instead.
    const unnamed = flowFile(APPEND.replace("id: answer", 'id: "Answer questions"'));
    const bound = await yian(["run", unnamed, "--quiet", "--memory", `lessons=${join(tmp, "n")}`]);
    expect(bound.code, bound.stderr).toBe(0);
  });
});

/** An embedder that never calls a provider: a 4-dimension vector from each text's length. */
const fakeEmbed: Embed = async (texts) => texts.map((text) => Float32Array.of((text.length % 7) + 1, 1, 0, 0));

/** A flow that adds an item to its VectorDB memory. */
const ADD_CASE = `id: cases
name: cases
input:
  cases: !VectorDBMemory
nodes:
  add:
    kind: call
    call: {cases: add}
    input: {text: Check sums twice.}
output: \${add.output.id}
`;

describe("VectorDBMemory inputs", () => {
  const embedding = ["--embedding", "openai/test-embedding"];

  test("--memory NAME=PATH.db binds a VectorDBMemory there, made with --embedding's model", async () => {
    const store = join(tmp, "cases.db");
    const args = ["run", flowFile(ADD_CASE), "--quiet", "--memory", `cases=${store}`, ...embedding];
    const result = await yian(args, {}, { embed: fakeEmbed });
    expect(result.code, result.stderr).toBe(0);
    expect(result.stdout).toBe("1\n");
    expect(result.stderr).toMatch(new RegExp(`memory cases: at-[0-9a-f]{16} at ${store} \\(new\\)`));
    // Inputs given one store share it.
    const again =
      "  again:\n    kind: call\n    call: {more: add}\n    depends_on: [add]\n" +
      "    input: {text: Carry the one.}\noutput: ${again.output.id}";
    const two = ADD_CASE.replace("  cases: !VectorDBMemory\n", "  cases: !VectorDBMemory\n  more: !VectorDBMemory\n")
      .replace("output: ${add.output.id}", again);
    const shared = await yian(
      ["run", flowFile(two, "two.yaml"), "--quiet", "--memory", `cases=${store}`, "--memory", `more=${store}`],
      {},
      { embed: fakeEmbed },
    );
    expect(shared.code, shared.stderr).toBe(0);
    expect(shared.stdout).toBe("3\n");
  });

  test("a .db that is another program's WAL database is refused, its bytes and -wal as they were", async () => {
    const foreign = foreignWal(tmp, "app.db");
    const before = [readFileSync(foreign), readFileSync(`${foreign}-wal`)];
    const args = ["run", flowFile(ADD_CASE), "--quiet", "--memory", `cases=${foreign}`, ...embedding];
    const result = await yian(args, {}, { embed: fakeEmbed });
    expect(result.code).toBe(1);
    expect(result.stderr).toContain(`\`${foreign}\` isn't a VectorDBMemory store: it is a database in WAL mode`);
    expect([readFileSync(foreign), readFileSync(`${foreign}-wal`)]).toEqual(before);
    expect(readdirSync(tmp).filter((name) => name.startsWith("app.db")).sort()).toEqual(["app.db", "app.db-wal"]);
  });

  test("--embedding makes only the stores that don't exist yet; one that does keeps its own model", async () => {
    const old = join(tmp, "old.db");
    const two = ADD_CASE.replace("  cases: !VectorDBMemory\n", "  cases: !VectorDBMemory\n  old: !VectorDBMemory\n");
    const flow = flowFile(two, "two.yaml");
    const store = join(tmp, "cases.db");
    const first = ["run", flow, "--quiet", "--memory", `old=${old}`, "--memory", `cases=${join(tmp, "first.db")}`];
    expect((await yian([...first, "--embedding", "openai/a"], {}, { embed: fakeEmbed })).code).toBe(0);
    const args = ["run", flow, "--quiet", "--memory", `old=${old}`, "--memory", `cases=${store}`];
    const result = await yian([...args, "--embedding", "openai/b"], {}, { embed: fakeEmbed });
    expect(result.code, result.stderr).toBe(0);
    const signal = new AbortController().signal;
    expect((await new VectorDBMemory({ path: old }).stored({ signal }))?.embedding.model).toBe("a");
    expect((await new VectorDBMemory({ path: store }).stored({ signal }))?.embedding.model).toBe("b");
  });

  test("an empty store file is a store not made yet: it takes the default model", async () => {
    const store = join(tmp, "empty.db");
    writeFileSync(store, "", { mode: 0o600 });
    const args = ["run", flowFile(ADD_CASE), "--quiet", "--memory", `cases=${store}`];
    const result = await yian(args, { YIAN_DEFAULT_EMBEDDING: "openai/default" }, { embed: fakeEmbed });
    expect(result.code, result.stderr).toBe(0);
    const stored = await new VectorDBMemory({ path: store }).stored({ signal: new AbortController().signal });
    expect(stored?.embedding).toEqual({ provider: "openai", model: "default" });
  });

  test("a .db that is another program's database with a hot journal is refused, nothing rolled back", async () => {
    const foreign = foreignHotJournal(tmp, "app.db");
    const before = [readFileSync(foreign), readFileSync(`${foreign}-journal`)];
    const args = ["run", flowFile(ADD_CASE), "--quiet", "--memory", `cases=${foreign}`, ...embedding];
    const result = await yian(args, {}, { embed: fakeEmbed });
    expect(result.code).toBe(1);
    expect(result.stderr).toContain("it has a rollback journal and no lock file");
    expect([readFileSync(foreign), readFileSync(`${foreign}-journal`)]).toEqual(before);
    expect(existsSync(`${foreign}.lock`)).toBe(false);
  });

  test("a VectorDB input given a folder is a usage error", async () => {
    const args = ["run", flowFile(ADD_CASE), "--quiet", "--memory", `cases=${join(tmp, "c")}`, ...embedding];
    const result = await yian(args);
    expect(result.code).toBe(2);
    expect(result.stderr).toContain(
      "Invalid value for --memory: `cases` is a VectorDBMemory, a .db file, not a folder",
    );
  });

  test("a new store with no --embedding (and no saved default) is refused, saying what to set", async () => {
    const result = await yian(["run", flowFile(ADD_CASE), "--quiet"], {}, { embed: fakeEmbed });
    expect(result.code).toBe(1);
    expect(result.stderr).toContain(
      "`cases` needs an embedding model: pass --embedding provider/model or run `yian config embedding provider/model`",
    );
    expect(runFolders()).toEqual([]);
  });

  test("--embedding must be provider/model, of a provider with an embeddings API", async () => {
    for (const [value, message] of [
      ["openai", "Invalid value for --embedding: give it as provider/model"],
      ["anthropic/claude", "Invalid value for --embedding: provider `anthropic` has no embeddings API yian supports"],
    ]) {
      const result = await yian(["run", flowFile(ADD_CASE), "--quiet", "--embedding", value!]);
      expect(result.code, value).toBe(2);
      expect(result.stderr).toContain(message!);
    }
  });

  test("an unbound VectorDB input gets its default <input>.db store; later runs need no model", async () => {
    const flow = flowFile(ADD_CASE);
    const first = await yian(["run", flow, "--quiet", ...embedding], {}, { embed: fakeEmbed });
    expect(first.code, first.stderr).toBe(0);
    const { key, path } = projectFolder();
    const store = join(path, "cases", "cases.db");
    expect(existsSync(store)).toBe(true);
    expect(first.stderr).toContain(`memory cases: ${key}/cases/cases at ${store} (new)\n`);
    // The store keeps its model, so a later run binds it with none given.
    const second = await yian(["run", flow, "--quiet"], {}, { embed: fakeEmbed });
    expect(second.code, second.stderr).toBe(0);
    expect(second.stdout).toBe("2\n");
    expect(second.stderr).not.toMatch(/^memory /m);
  });
});
