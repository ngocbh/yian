// The chat assistant's file tools, confined to the folder the chat started in.

import { execFileSync } from "node:child_process";
import fs, {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";

import {
  type ChatToolHost,
  chatFileTools,
  checkFocus,
  type FlowCheck,
  type FlowWrite,
  confine,
  listFlows,
  ToolRefused,
} from "../../src/cli/chat_tools.ts";
import type { ApproveRequest } from "../../src/cli/terminal.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { runFlow } from "../../src/run.ts";
import { ToolContext } from "../../src/tools/context.ts";
import { isReportedToolError } from "../../src/tools/errors.ts";
import { NO_ENV } from "../helpers/run_state_fixtures.ts";

const FLOW = "id: f\nname: f\ninput:\n  n: !int\nnodes: {}\noutput: ${input.n}\n";

/** A flow calling the flow `ref` through a `uses:` alias. */
function parentFlow(ref: string): string {
  return (
    "id: main\nname: main\ninput:\n  n: !int\nnodes:\n  work:\n    kind: call\n    call: child\n" +
    `    input:\n      n: \${input.n}\noutput: \${work.output}\nuses:\n  child: ${ref}\n`
  );
}

/** A flow taking `n` whose one node `a` runs the CODE reference `ref`. */
function codeFlowText(ref: string): string {
  return `id: c\nname: c\ninput:\n  n: !int\nnodes:\n  a: {kind: code, code: ${ref}, input: {n: "\${input.n}"}}\noutput: \${a.output}\n`;
}

let tmp: string;
let root: string;

beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-chat-tools-")));
  root = join(tmp, "root");
  mkdirSync(join(root, "sub"), { recursive: true });
  writeFileSync(join(root, "sub", "a.yaml"), "id: a\n");
  writeFileSync(join(tmp, "outside.yaml"), "id: out\n");
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** A host over `root` whose approvals `approve` answers; no docs unless given. */
function host(fields: Partial<ChatToolHost> = {}): ChatToolHost {
  return {
    root,
    approve: async () => {
      throw new Error("not expected to ask");
    },
    env: NO_ENV,
    docs: new Map(),
    ...fields,
  };
}

/** Call the tool `name` of `chatFileTools(chatHost)` with `args`, returning its result. */
async function call(name: string, args: Record<string, unknown>, chatHost: ChatToolHost = host()): Promise<unknown> {
  const found = chatFileTools(chatHost).find((each) => each.name === name);
  if (found === undefined) throw new Error(`no tool ${name}`);
  const ctx = new ToolContext({
    callId: "run-1/chat",
    attempt: 1,
    toolName: name,
    runId: "run-1",
    node: "chat",
    context: undefined,
    signal: new AbortController().signal,
  });
  return found.execute(args, ctx);
}

/** What `promise` rejected with. */
async function rejection(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

/** The error of the check `checking` gives, which must not be ok. */
async function failed(checking: Promise<unknown>): Promise<string> {
  const check = (await checking) as FlowCheck;
  expect(check).toMatchObject({ ok: false, name: null, inputs: [] });
  return check.error!;
}

/** What `action` threw. */
function thrown(action: () => unknown): unknown {
  try {
    action();
  } catch (error) {
    return error;
  }
  throw new Error("expected a throw");
}

describe("confine", () => {
  test("accepts a path inside the root", () => {
    expect(confine(root, "sub/a.yaml")).toBe(join(root, "sub", "a.yaml"));
    expect(confine(root, join(root, "sub"))).toBe(join(root, "sub"));
    expect(confine(root, ".")).toBe(root);
  });

  test("refuses a path that leaves the root", () => {
    const error = thrown(() => confine(root, "../outside.yaml"));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(isReportedToolError(error)).toBe(true);
    expect((error as Error).message).toContain("../outside.yaml");
  });

  test("refuses an absolute path outside the root", () => {
    const path = join(tmp, "outside.yaml");
    const error = thrown(() => confine(root, path));
    expect(error).toBeInstanceOf(ToolRefused);
    expect((error as Error).message).toContain(path);
  });

  test("refuses a path through a file", () => {
    const error = thrown(() => confine(root, "sub/a.yaml/x.yaml"));
    expect(error).toBeInstanceOf(ToolRefused);
    expect((error as Error).message).toBe("sub/a.yaml/x.yaml goes through a file, not a folder");
  });

  test("refuses a symlink pointing out of the root", () => {
    symlinkSync(join(tmp, "outside.yaml"), join(root, "link.yaml"));
    symlinkSync(tmp, join(root, "up"));
    expect(thrown(() => confine(root, "link.yaml"))).toBeInstanceOf(ToolRefused);
    expect(thrown(() => confine(root, "up/new.yaml"))).toBeInstanceOf(ToolRefused);
  });

  test("refuses a dangling symlink", () => {
    symlinkSync(join(tmp, "missing.yaml"), join(root, "dangling.yaml"));
    expect(thrown(() => confine(root, "dangling.yaml"))).toBeInstanceOf(ToolRefused);
  });

  test("a symlink loop is an error the model reads", () => {
    symlinkSync(join(root, "loop.yaml"), join(root, "loop.yaml"));
    expect(isReportedToolError(thrown(() => confine(root, "loop.yaml")))).toBe(true);
  });

  test("refuses a path with a control character or a line break, naming it", () => {
    for (const path of ["a\x00.yaml", "a\x1b[2J.yaml", "a\x7f.yaml", "a\x9b.yaml", "a\n.yaml", "a\u2028.yaml", "a\u2029.yaml"]) {
      const error = thrown(() => confine(root, path));
      expect(error).toBeInstanceOf(ToolRefused);
      expect((error as Error).message).not.toMatch(/[\x00-\x1f\x7f-\x9f\u2028\u2029]/);
    }
    expect((thrown(() => confine(root, "a\x00.yaml")) as Error).message).toContain("'a\\x00.yaml'");
  });

  test("refuses a path through a symlink to a missing folder", () => {
    symlinkSync(join(tmp, "newdir"), join(root, "dl"));
    const error = thrown(() => confine(root, "dl/x.yaml"));
    expect(error).toBeInstanceOf(ToolRefused);
    expect((error as Error).message).toContain("goes through a symlink to a missing folder");
    expect(thrown(() => confine(root, "dl/deeper/x.yaml"))).toBeInstanceOf(ToolRefused);
  });

  test("accepts a new file whose nearest existing folder is inside", () => {
    expect(confine(root, "sub/new/b.yaml")).toBe(join(root, "sub", "new", "b.yaml"));
  });
});

describe("list_flows", () => {
  test("lists the YAML files under the root, sorted, skipping node_modules and dot-folders", async () => {
    mkdirSync(join(root, "node_modules", "x"), { recursive: true });
    mkdirSync(join(root, ".git"));
    mkdirSync(join(root, "B"));
    writeFileSync(join(root, "node_modules", "x", "f.yaml"), "");
    writeFileSync(join(root, ".git", "f.yaml"), "");
    writeFileSync(join(root, "B", "c.yml"), "");
    writeFileSync(join(root, "b.yaml"), "");
    writeFileSync(join(root, "notes.txt"), "");
    writeFileSync(join(root, ".env"), "");
    expect(await call("list_flows", {})).toBe(["B/c.yml", "b.yaml", "sub/a.yaml"].join("\n"));
  });

  test("lists one folder, paths still relative to the root", async () => {
    writeFileSync(join(root, "b.yaml"), "");
    expect(await call("list_flows", { dir: "sub" })).toBe("sub/a.yaml");
  });

  test("says when there are none", async () => {
    mkdirSync(join(root, "empty"));
    expect(await call("list_flows", { dir: "empty" })).toBe("no flows");
  });

  test("stops at the limit with a note", async () => {
    mkdirSync(join(root, "many"));
    for (let i = 0; i < 501; i++) writeFileSync(join(root, "many", `${String(i).padStart(3, "0")}.yaml`), "");
    const lines = String(await call("list_flows", { dir: "many" })).split("\n");
    expect(lines).toHaveLength(501);
    expect(lines[0]).toBe("many/000.yaml");
    expect(lines[499]).toBe("many/499.yaml");
    expect(lines[500]).toBe("(1 more not shown; pass dir to list one folder)");
  });

  test("cuts after sorting, so the first flows in order are shown", () => {
    mkdirSync(join(root, "a"));
    writeFileSync(join(root, "a", "x.yaml"), "");
    writeFileSync(join(root, "a-b.yaml"), "");
    // The walk reaches a/x.yaml first; in code-unit order a-b.yaml comes first.
    expect(listFlows(root, root, { flows: 1, entries: 100 })).toBe(
      "a-b.yaml\n(2 more not shown; pass dir to list one folder)",
    );
  });

  test("a tree of exactly the entry limit is listed whole, with no note", () => {
    // The root holds sub/ and sub/a.yaml: two entries.
    expect(listFlows(root, root, { flows: 10, entries: 2 })).toBe("sub/a.yaml");
    mkdirSync(join(root, "empty"));
    expect(listFlows(root, join(root, "empty"), { flows: 10, entries: 0 })).toBe("no flows");
  });

  test("keeps a name with a line break on its line", () => {
    writeFileSync(join(root, "a\nb.yaml"), "");
    expect(listFlows(root, root, { flows: 10, entries: 100 }).split("\n")).toContain("'a\\nb.yaml'");
    // A path may lead there through a symlink, which `confine` takes.
    symlinkSync(join(root, "a\nb.yaml"), join(root, "link"));
    expect((thrown(() => listFlows(root, confine(root, "link"))) as Error).message).toStartWith("can't read 'a\\nb.yaml': ");
  });

  test("stops walking after the entry limit, with a note", () => {
    for (const name of ["a.yaml", "b.yaml", "c.yaml"]) writeFileSync(join(root, name), "");
    expect(listFlows(root, root, { flows: 10, entries: 2 })).toBe(
      "a.yaml\nb.yaml\n(stopped after 2 files and folders; pass dir to list one folder)",
    );
    expect(listFlows(root, join(root, "sub"), { flows: 10, entries: 0 })).toBe(
      "(stopped after 0 files and folders; pass dir to list one folder)",
    );
  });

  test("refuses a folder outside the root", async () => {
    expect(await rejection(call("list_flows", { dir: ".." }))).toBeInstanceOf(ToolRefused);
  });
});

describe("read_flow", () => {
  test("returns a flow's text", async () => {
    expect(await call("read_flow", { path: "sub/a.yaml" })).toBe("id: a\n");
  });

  test("reads only YAML files", async () => {
    writeFileSync(join(root, ".env"), "KEY=secret\n");
    symlinkSync(join(root, ".env"), join(root, "env.yaml"));
    for (const path of [".env", "env.yaml"]) {
      const error = await rejection(call("read_flow", { path }));
      expect(error).toBeInstanceOf(ToolRefused);
      expect(error.message).not.toContain("secret");
    }
  });

  test("refuses a file over the size cap", async () => {
    writeFileSync(join(root, "big.yaml"), "#".repeat(256 * 1024 + 1));
    const error = await rejection(call("read_flow", { path: "big.yaml" }));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(error.message).toContain("262144");
  });

  test("refuses a folder", async () => {
    mkdirSync(join(root, "d.yaml"));
    const error = await rejection(call("read_flow", { path: "d.yaml" }));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(error.message).toBe("d.yaml is not a file");
  });

  test("a missing file is an error the model reads", async () => {
    const error = await rejection(call("read_flow", { path: "missing.yaml" }));
    expect(isReportedToolError(error)).toBe(true);
    expect(error.message).toContain("missing.yaml");
  });

  test("refuses a path outside the root", async () => {
    expect(await rejection(call("read_flow", { path: "../outside.yaml" }))).toBeInstanceOf(ToolRefused);
  });
});

/** What check_flow says of `parentFlow`'s flow `main`, which takes `n`. */
const MAIN_CHECK = {
  ok: true,
  name: "main",
  inputs: [{ name: "n", type: "int" }],
  run_start_tools: [],
  error: null,
  template: false,
  holes: [],
};

/** A flow template with two holes, `who` before `greeting` in the file. */
const GREET2 = 'id: greet2\nname: greet2\nnodes:\n  v: !str "{{who}}, {{greeting}}"\noutput: ${v.output}\n';

/** A flow template with one hole, `who`. */
const GREET = 'id: greet\nname: greet\nnodes:\n  v: !str "Hello {{who}}"\noutput: ${v.output}\n';

describe("check_flow", () => {
  test("a flow that loads is ok, with its name and inputs", async () => {
    writeFileSync(join(root, "main.yaml"), parentFlow("sub/child"));
    writeFileSync(join(root, "sub", "child.yaml"), FLOW);
    expect(await call("check_flow", { path: "main.yaml" })).toEqual(MAIN_CHECK);
  });

  test("lists the tools left for run start, with the closest name the flow defines", async () => {
    writeFileSync(
      join(root, "typo.yaml"),
      'id: r\nname: r\ndefs:\n  greet: {kind: code, code: "return 1", output: !int}\n' +
        "nodes:\n  n: {kind: call, call: gret}\n  m: {kind: call, call: search}\n",
    );
    expect(((await call("check_flow", { path: "typo.yaml" })) as FlowCheck).run_start_tools).toEqual([
      { node: "n", site: null, name: "gret", hint: { what: "def", name: "greet" } },
      { node: "m", site: null, name: "search", hint: null },
    ]);
  });

  test("lists the tools a library's defs leave for run start", async () => {
    writeFileSync(
      join(root, "lib.yaml"),
      'id: lib\nname: lib\ndefs:\n  quote: {kind: code, code: "return 1", output: !int}\n' +
        "  price:\n    nodes:\n      n: {kind: call, call: quot}\n    output: ${n.output}\n",
    );
    expect(((await call("check_flow", { path: "lib.yaml" })) as FlowCheck).run_start_tools).toEqual([
      { node: "price/n", site: null, name: "quot", hint: { what: "def", name: "quote" } },
    ]);
  });

  test("a flow that doesn't load shows the diagnostic as yian check does, without colour", async () => {
    writeFileSync(join(root, "bad.yaml"), "id: [\n");
    const text = await failed(call("check_flow", { path: "bad.yaml" }));
    expect(text).toContain("bad.yaml");
    expect(text).not.toContain("\x1b");
  });

  test("a uses: child outside the root is refused", async () => {
    writeFileSync(join(tmp, "child.yaml"), FLOW);
    writeFileSync(join(root, "main.yaml"), parentFlow("../child"));
    const text = await failed(call("check_flow", { path: "main.yaml" }));
    expect(text).toContain(`${join("..", "child.yaml")} is outside the root`);
  });

  test("a CODE reference outside the root is refused", async () => {
    writeFileSync(join(tmp, "helpers.ts"), "export function fn(inputs) { return 1 }\n");
    writeFileSync(join(root, "code.yaml"), codeFlowText("../helpers.ts:fn"));
    const text = await failed(call("check_flow", { path: "code.yaml" }));
    expect(text).toContain("`code:` reference '../helpers.ts:fn' is outside the code root");
  });

  test("a missing file is an error the model reads", async () => {
    const error = await rejection(call("check_flow", { path: "missing.yaml" }));
    expect(isReportedToolError(error)).toBe(true);
    expect(error.message).toBe("can't read missing.yaml: No such file or directory");
  });

  test("checks only YAML files inside the root", async () => {
    writeFileSync(join(root, ".env"), "KEY: [secret\n");
    expect(await rejection(call("check_flow", { path: ".env" }))).toBeInstanceOf(ToolRefused);
    expect(await rejection(call("check_flow", { path: "../outside.yaml" }))).toBeInstanceOf(ToolRefused);
  });

  test("checks given content as the file at the path, without writing it", async () => {
    writeFileSync(join(root, "sub", "child.yaml"), FLOW);
    const ok = await call("check_flow", { path: "draft.yaml", content: parentFlow("sub/child") });
    expect(ok).toEqual(MAIN_CHECK);
    const bad = await failed(call("check_flow", { path: "sub/a.yaml", content: "id: [\n" }));
    expect(bad).toContain("a.yaml");
    expect(existsSync(join(root, "draft.yaml"))).toBe(false);
    expect(readFileSync(join(root, "sub", "a.yaml"), "utf8")).toBe("id: a\n");
  });

  test("a flow template is ok, with its holes in name order, and no name, inputs or tools", async () => {
    writeFileSync(join(root, "greet2.yaml"), GREET2);
    expect(await call("check_flow", { path: "greet2.yaml" })).toEqual({
      ok: true,
      name: null,
      inputs: [],
      run_start_tools: [],
      error: null,
      template: true,
      holes: [
        { name: "greeting", filled_by: null },
        { name: "who", filled_by: null },
      ],
    });
  });

  test("a filled flow's check lists who filled each hole, each file from the chat's folder", async () => {
    writeFileSync(join(root, "sub", "greet2.yaml"), GREET2);
    writeFileSync(join(root, "sub", "half.yaml"), "id: half\ntemplate: ./greet2\nfill:\n  greeting: Hi\n");
    writeFileSync(join(root, "ada.yaml"), "id: ada\ntemplate: ./sub/half\nfill:\n  who: Ada\n");
    expect(((await call("check_flow", { path: "ada.yaml" })) as FlowCheck).holes).toEqual([
      { name: "greeting", filled_by: { file: "sub/half.yaml", line: 4 } },
      { name: "who", filled_by: { file: "ada.yaml", line: 4 } },
    ]);
  });

  test("a chain file whose label is the flow's own is named by its place in the chain", async () => {
    // From root/sub, `sub/half.yaml` names root/sub/sub/half.yaml, a file the flow's own label also names.
    mkdirSync(join(root, "sub", "sub"), { recursive: true });
    writeFileSync(join(root, "sub", "greet2.yaml"), GREET2);
    writeFileSync(join(root, "sub", "sub", "half.yaml"), "id: mid\ntemplate: ../greet2\nfill:\n  who: Mid\n");
    writeFileSync(join(root, "sub", "half.yaml"), "id: top\ntemplate: ./sub/half\nfill:\n  greeting: Hi\n");
    expect(((await call("check_flow", { path: "sub/half.yaml" })) as FlowCheck).holes).toEqual([
      { name: "greeting", filled_by: { file: "sub/half.yaml", line: 4 } },
      { name: "who", filled_by: { file: "sub/sub/half.yaml", line: 4 } },
    ]);
  });

  test("a flow template that sets system.paths is refused, as a flow is", async () => {
    writeFileSync(join(root, "paths.yaml"), `system:\n  paths: [lib]\n${GREET}`);
    const text = await failed(call("check_flow", { path: "paths.yaml" }));
    expect(text).toContain("system.paths is not supported when loading confined to a folder");
  });

  test("the tool's description names the new fields, last", () => {
    const description = chatFileTools(host()).find((each) => each.name === "check_flow")!.description;
    expect(description).toContain("{ok, name, inputs, run_start_tools, error, template, holes}");
  });

  test("content is held to the same paths and size as a file", async () => {
    const outside = call("check_flow", { path: "../draft.yaml", content: FLOW });
    expect(await rejection(outside)).toBeInstanceOf(ToolRefused);
    const text = call("check_flow", { path: "a.txt", content: FLOW });
    expect(await rejection(text)).toBeInstanceOf(ToolRefused);
    const huge = call("check_flow", { path: "big.yaml", content: "#".repeat(256 * 1024 + 1) });
    expect(await rejection(huge)).toBeInstanceOf(ToolRefused);
    const typed = await rejection(call("check_flow", { path: "d.yaml", content: 1 }));
    expect(typed.message).toBe("content must be a string");
  });
});

describe("checkFocus", () => {
  test("checks a flow outside the chat's root against its own folder", async () => {
    mkdirSync(join(tmp, "elsewhere", "lib"), { recursive: true });
    const path = join(tmp, "elsewhere", "main.yaml");
    writeFileSync(path, parentFlow("lib/child"));
    writeFileSync(join(tmp, "elsewhere", "lib", "child.yaml"), FLOW);
    expect(await checkFocus(path, NO_ENV)).toEqual({
      text: parentFlow("lib/child"),
      check: MAIN_CHECK,
      inbox: false,
    });
  });

  test("names the built-in Message type rather than spelling out its record", async () => {
    const path = join(root, "messages.yaml");
    writeFileSync(
      path,
      "id: talk\nname: talk\ninput:\n  messages: !Inbox(Message)\n  seen: !Optional(list(Message))\n" +
        "nodes:\n  heard:\n    kind: call\n    call: take\n    input:\n      from: ${input.messages}\noutput: done\n",
    );
    expect((await checkFocus(path, NO_ENV)).check.inputs).toEqual([
      { name: "messages", type: "Inbox(Message)" },
      { name: "seen", type: "Optional(list(Message))" },
    ]);
  });

  test("says whether the flow has an Inbox input", async () => {
    const path = join(root, "inbox.yaml");
    writeFileSync(
      path,
      "id: talk\nname: talk\ninput:\n  messages: !Inbox(str)\nnodes:\n  heard:\n    kind: call\n" +
        "    call: take\n    input:\n      from: ${input.messages}\noutput: done\n",
    );
    expect((await checkFocus(path, NO_ENV)).inbox).toBe(true);
  });

  test.skipIf(process.platform === "win32")("a pipe or a device gives no text, and why, without a wait", async () => {
    const fifo = join(root, "fifo.yaml");
    execFileSync("mkfifo", [fifo]);
    for (const path of [fifo, "/dev/zero"]) {
      const { text, check } = await checkFocus(path, NO_ENV);
      expect([text, check.error]).toEqual(["", `can't read ${path}: not a regular file`]);
    }
  }, 10_000);

  test("cuts a long flow's text, with a note, but checks all of it", async () => {
    const path = join(root, "long.yaml");
    writeFileSync(path, FLOW + `# ${"x".repeat(40 * 1024)}\n`);
    const focus = await checkFocus(path, NO_ENV);
    expect(focus.text).toStartWith(FLOW);
    expect(focus.text).toEndWith("\n(cut at 32768 bytes)");
    expect(Buffer.byteLength(focus.text)).toBeLessThan(33 * 1024);
    expect(focus.check).toEqual({ ...MAIN_CHECK, name: "f" });
  });

  test("a flow that doesn't load gives its diagnostic", async () => {
    const path = join(root, "bad.yaml");
    writeFileSync(path, "id: [\n");
    const focus = await checkFocus(path, NO_ENV);
    expect(focus.text).toBe("id: [\n");
    expect(focus.check.ok).toBe(false);
    expect(focus.check.error).toContain("bad.yaml");
    expect(focus.inbox).toBe(false);
  });
});

/**
 * A host whose approvals `answer` gives, after running `during` (to change the files meanwhile);
 * `requests` collects each approval asked for.
 */
function approving(answer: string | null, during: () => void = () => {}) {
  const requests: ApproveRequest[] = [];
  const chatHost = host({
    approve: async (request) => {
      requests.push(request);
      during();
      return answer;
    },
  });
  return { chatHost, requests };
}

describe("write_flow", () => {
  test("a flow template passes check_flow, so an approved one is written", async () => {
    const { chatHost } = approving("Approve");
    expect(await call("write_flow", { path: "g.yaml", content: GREET }, chatHost)).toEqual({ written: true, path: "g.yaml", reason: null });
    expect(readFileSync(join(root, "g.yaml"), "utf8")).toBe(GREET);
    const description = chatFileTools(host()).find((each) => each.name === "write_flow")!.description;
    expect(description).toContain("a flow template, with {{name}} holes still open, passes");
  });

  test("content that doesn't load is not written, with its diagnostic, and never asks", async () => {
    const { chatHost, requests } = approving("Approve");
    const result = (await call("write_flow", { path: "a.yaml", content: "id: [\n" }, chatHost)) as FlowWrite;
    expect(result).toMatchObject({ written: false, path: "a.yaml" });
    expect(result.reason).toStartWith("it doesn't load:\n");
    expect(result.reason).toContain("a.yaml");
    expect(requests).toEqual([]);
    expect(existsSync(join(root, "a.yaml"))).toBe(false);
  });

  test("a new file is not written where the system says ENOENT of its folder though the one above exists, as in /proc", async () => {
    const { chatHost } = approving("Approve");
    const mkdir = spyOn(fs, "mkdirSync").mockImplementation(() => {
      throw Object.assign(new Error("ENOENT: no such file or directory, mkdir"), { code: "ENOENT", syscall: "mkdir", errno: -2 });
    });
    try {
      const result = await call("write_flow", { path: "new/a.yaml", content: FLOW }, chatHost);
      expect(result).toEqual({ written: false, path: "new/a.yaml", reason: "No such file or directory" });
    } finally {
      mkdir.mockRestore();
    }
    expect(existsSync(join(root, "new"))).toBe(false);
  });

  test("an approved new file is written, its folders created", async () => {
    const { chatHost, requests } = approving("Approve");
    expect(await call("write_flow", { path: "a.yaml", content: FLOW }, chatHost)).toEqual({ written: true, path: "a.yaml", reason: null });
    expect(readFileSync(join(root, "a.yaml"), "utf8")).toBe(FLOW);
    expect(requests).toHaveLength(1);
    expect(requests[0]!.title).toBe("Write a.yaml");
    expect(requests[0]!.choices).toEqual(["Approve", "Reject"]);
    expect(requests[0]!.diff).toStartWith("--- /dev/null\n+++ a.yaml\n@@ -0,0 +1,6 @@\n+id: f\n");
    const deep = await call("write_flow", { path: "new/deep/b.yaml", content: FLOW }, chatHost);
    expect(deep).toEqual({ written: true, path: "new/deep/b.yaml", reason: null });
    expect(readFileSync(join(root, "new", "deep", "b.yaml"), "utf8")).toBe(FLOW);
    mkdirSync(join(root, "plain"));
    const modes = ["new", "new/deep", "plain"].map((folder) => statSync(join(root, folder)).mode);
    expect(new Set(modes).size).toBe(1);
  });

  test("a rejected write is not written", async () => {
    const { chatHost } = approving("Reject");
    expect(await call("write_flow", { path: "a.yaml", content: FLOW }, chatHost)).toMatchObject({ written: false, reason: "rejected" });
    expect(existsSync(join(root, "a.yaml"))).toBe(false);
  });

  test("an overwrite shows the diff and replaces the file, leaving no temporary file", async () => {
    writeFileSync(join(root, "sub", "f.yaml"), FLOW.replace("name: f", "name: old"));
    const { chatHost, requests } = approving("Approve");
    const content = FLOW.replace("name: f", "name: new");
    expect(await call("write_flow", { path: "sub/f.yaml", content }, chatHost)).toEqual({ written: true, path: "sub/f.yaml", reason: null });
    expect(requests[0]!.diff).toContain("\n-name: old\n+name: new\n");
    expect(readFileSync(join(root, "sub", "f.yaml"), "utf8")).toBe(content);
    expect(readdirSync(join(root, "sub")).toSorted()).toEqual(["a.yaml", "f.yaml"]);
  });

  test("a file changed during approval is not written", async () => {
    const path = join(root, "sub", "f.yaml");
    writeFileSync(path, FLOW);
    const { chatHost } = approving("Approve", () => writeFileSync(path, FLOW + "# edited\n"));
    const content = FLOW.replace("name: f", "name: new");
    const result = await call("write_flow", { path: "sub/f.yaml", content }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "changed during approval" });
    expect(readFileSync(path, "utf8")).toBe(FLOW + "# edited\n");
  });

  test("a file created during approval is not overwritten", async () => {
    const path = join(root, "a.yaml");
    const { chatHost } = approving("Approve", () => writeFileSync(path, "theirs\n"));
    const result = await call("write_flow", { path: "a.yaml", content: FLOW }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "changed during approval" });
    expect(readFileSync(path, "utf8")).toBe("theirs\n");
  });

  test("the same bytes under a new file are a change", async () => {
    const path = join(root, "sub", "f.yaml");
    writeFileSync(path, FLOW);
    // Written beside it and renamed over it, as an editor saves, so the old inode isn't reused.
    const { chatHost } = approving("Approve", () => {
      writeFileSync(`${path}.new`, FLOW);
      renameSync(`${path}.new`, path);
    });
    const result = await call("write_flow", { path: "sub/f.yaml", content: FLOW + "# new\n" }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "changed during approval" });
    expect(readFileSync(path, "utf8")).toBe(FLOW);
  });

  /**
   * A host whose approval swaps `sub` for a symlink to an outside folder holding `f.yaml`; the
   * outside folder's path.
   */
  function swappingSub(): { chatHost: ChatToolHost; outside: string } {
    writeFileSync(join(root, "sub", "f.yaml"), FLOW);
    const outside = join(tmp, "out");
    mkdirSync(outside);
    writeFileSync(join(outside, "f.yaml"), FLOW);
    const { chatHost } = approving("Approve", () => {
      renameSync(join(root, "sub"), join(root, "moved"));
      symlinkSync(outside, join(root, "sub"));
    });
    return { chatHost, outside };
  }

  test("a folder swapped for a symlink out during approval leaves an existing file alone", async () => {
    const { chatHost, outside } = swappingSub();
    const result = await call("write_flow", { path: "sub/f.yaml", content: FLOW + "# new\n" }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "sub/f.yaml is outside the folder the chat started in" });
    expect(readdirSync(outside)).toEqual(["f.yaml"]);
    expect(readFileSync(join(outside, "f.yaml"), "utf8")).toBe(FLOW);
  });

  test("a folder swapped for a symlink out during approval creates no new file", async () => {
    const { chatHost, outside } = swappingSub();
    const result = await call("write_flow", { path: "sub/new.yaml", content: FLOW }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "sub/new.yaml is outside the folder the chat started in" });
    expect(readdirSync(outside)).toEqual(["f.yaml"]);
  });

  test("a file swapped for a symlink out during approval is not written", async () => {
    const path = join(root, "sub", "f.yaml");
    writeFileSync(path, FLOW);
    writeFileSync(join(tmp, "out.yaml"), FLOW);
    const { chatHost } = approving("Approve", () => {
      rmSync(path);
      symlinkSync(join(tmp, "out.yaml"), path);
    });
    const result = await call("write_flow", { path: "sub/f.yaml", content: FLOW + "# new\n" }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "sub/f.yaml is outside the folder the chat started in" });
    expect(readFileSync(join(tmp, "out.yaml"), "utf8")).toBe(FLOW);
  });

  test("a path through a file is refused before asking", async () => {
    writeFileSync(join(root, "f.yaml"), FLOW);
    const { chatHost, requests } = approving("Approve");
    const error = await rejection(call("write_flow", { path: "f.yaml/x.yaml", content: FLOW }, chatHost));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(error.message).toBe("f.yaml/x.yaml goes through a file, not a folder");
    expect(requests).toEqual([]);
  });

  test("content over the size cap is refused before asking", async () => {
    const { chatHost, requests } = approving("Approve");
    const content = FLOW + `# ${"x".repeat(256 * 1024)}\n`;
    expect(await rejection(call("write_flow", { path: "a.yaml", content }, chatHost))).toBeInstanceOf(ToolRefused);
    expect(requests).toEqual([]);
  });

  test("a file over the size cap is not replaced, and never asked about", async () => {
    writeFileSync(join(root, "big.yaml"), "#".repeat(256 * 1024 + 1));
    const { chatHost, requests } = approving("Approve");
    const error = await rejection(call("write_flow", { path: "big.yaml", content: FLOW }, chatHost));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(error.message).toContain("262144");
    expect(requests).toEqual([]);
  });

  test("a folder is refused before asking", async () => {
    mkdirSync(join(root, "d.yaml"));
    const { chatHost, requests } = approving("Approve");
    const error = await rejection(call("write_flow", { path: "d.yaml", content: FLOW }, chatHost));
    expect(error).toBeInstanceOf(ToolRefused);
    expect(error.message).toBe("d.yaml is not a file");
    expect(requests).toEqual([]);
  });

  test("a replaced file keeps its mode", async () => {
    const path = join(root, "sub", "f.yaml");
    writeFileSync(path, FLOW);
    chmodSync(path, 0o640);
    const { chatHost } = approving("Approve");
    expect(await call("write_flow", { path: "sub/f.yaml", content: FLOW + "# new\n" }, chatHost)).toEqual({ written: true, path: "sub/f.yaml", reason: null });
    expect(statSync(path).mode & 0o777).toBe(0o640);
  });

  // Root reads and writes a read-only folder anyway.
  test.skipIf(process.getuid?.() === 0)("a folder that can't be written is reported, not thrown", async () => {
    const folder = join(root, "ro");
    mkdirSync(folder);
    writeFileSync(join(folder, "a.yaml"), FLOW);
    chmodSync(folder, 0o555);
    try {
      const { chatHost } = approving("Approve");
      const overwrite = await call("write_flow", { path: "ro/a.yaml", content: FLOW + "# x\n" }, chatHost);
      expect(overwrite).toMatchObject({ written: false, reason: "Permission denied" });
      expect(await call("write_flow", { path: "ro/b.yaml", content: FLOW }, chatHost)).toMatchObject({ written: false, reason: "Permission denied" });
      expect(await call("write_flow", { path: "ro/deep/c.yaml", content: FLOW }, chatHost)).toMatchObject({ written: false, reason: "Permission denied" });
      expect(readdirSync(folder)).toEqual(["a.yaml"]);
    } finally {
      chmodSync(folder, 0o755);
    }
  });

  test("a folder at the temporary file's name is reported and left alone", async () => {
    writeFileSync(join(root, "t.yaml"), FLOW);
    const temporary = join(root, `.t.yaml.yian-tmp-${process.pid}`);
    mkdirSync(temporary);
    const { chatHost } = approving("Approve");
    const result = await call("write_flow", { path: "t.yaml", content: FLOW + "# y\n" }, chatHost);
    expect(result).toMatchObject({ written: false, path: "t.yaml" });
    expect(readFileSync(join(root, "t.yaml"), "utf8")).toBe(FLOW);
    expect(existsSync(temporary)).toBe(true);
  });

  test("a leftover temporary file is replaced and removed", async () => {
    writeFileSync(join(root, "t.yaml"), FLOW);
    writeFileSync(join(root, `.t.yaml.yian-tmp-${process.pid}`), "stale\n");
    const { chatHost } = approving("Approve");
    expect(await call("write_flow", { path: "t.yaml", content: FLOW + "# y\n" }, chatHost)).toEqual({ written: true, path: "t.yaml", reason: null });
    expect(readFileSync(join(root, "t.yaml"), "utf8")).toBe(FLOW + "# y\n");
    expect(readdirSync(root).toSorted()).toEqual(["sub", "t.yaml"]);
  });

  test("without a terminal to approve, nothing is written", async () => {
    const { chatHost } = approving(null);
    const result = await call("write_flow", { path: "a.yaml", content: FLOW }, chatHost);
    expect(result).toMatchObject({ written: false, reason: "not approved (no terminal, or the prompt ended)" });
    expect(existsSync(join(root, "a.yaml"))).toBe(false);
  });

  test("refuses a path outside the root or not a YAML file, without asking", async () => {
    const { chatHost, requests } = approving("Approve");
    expect(await rejection(call("write_flow", { path: "../x.yaml", content: FLOW }, chatHost))).toBeInstanceOf(
      ToolRefused,
    );
    expect(await rejection(call("write_flow", { path: ".env", content: FLOW }, chatHost))).toBeInstanceOf(ToolRefused);
    expect(requests).toEqual([]);
    expect(existsSync(join(tmp, "x.yaml"))).toBe(false);
  });
});

describe("read_docs", () => {
  const docs = new Map([
    ["writing-flows", "# Writing flows\n"],
    ["agents", "# Agents\n"],
  ]);

  test("without a page, lists the page names, sorted", async () => {
    expect(await call("read_docs", {}, host({ docs }))).toBe("agents\nwriting-flows");
  });

  test("returns a page's text", async () => {
    expect(await call("read_docs", { page: "agents" }, host({ docs }))).toBe("# Agents\n");
  });

  test("an unknown page is an error naming the known ones", async () => {
    const error = await rejection(call("read_docs", { page: "nope" }, host({ docs })));
    expect(isReportedToolError(error)).toBe(true);
    expect(error.message).toBe("no docs page 'nope'; the pages are: agents, writing-flows");
  });
});

describe("arguments and the root", () => {
  test("a required argument that isn't a string is an error the model reads", async () => {
    for (const [name, args, message] of [
      ["read_flow", {}, "path must be a string"],
      ["check_flow", { path: 1 }, "path must be a string"],
      ["write_flow", { path: "a.yaml" }, "content must be a string"],
      ["write_flow", { content: FLOW }, "path must be a string"],
    ] as const) {
      const error = await rejection(call(name, args));
      expect(isReportedToolError(error)).toBe(true);
      expect(error.message).toBe(message);
    }
  });

  test("an optional argument given but not a string is an error the model reads", async () => {
    for (const [name, args, message] of [
      ["list_flows", { dir: 3 }, "dir must be a string"],
      ["read_docs", { page: null }, "page must be a string"],
    ] as const) {
      const error = await rejection(call(name, args));
      expect(isReportedToolError(error)).toBe(true);
      expect(error.message).toBe(message);
    }
  });

  test("read_docs without pages says so", async () => {
    expect(await call("read_docs", {})).toBe("no docs pages");
  });

  test("a root that has gone is an error the model reads", async () => {
    rmSync(root, { recursive: true });
    for (const [name, args] of [
      ["list_flows", {}],
      ["read_flow", { path: "a.yaml" }],
      ["write_flow", { path: "a.yaml", content: FLOW }],
    ] as const) {
      const error = await rejection(call(name, args));
      expect(isReportedToolError(error)).toBe(true);
      expect(error.message).toStartWith(`the chat's folder ${root} can't be used: `);
    }
  });
});

/** `author_flow.yaml`'s typedefs, so the flow below types check_flow's result as the bundled author flow does. */
const AUTHOR_TYPEDEFS = (
  // Its tags are yian's, so YAML's warnings about them are off.
  parseYaml(readFileSync(new URL("../../src/cli/flows/author_flow.yaml", import.meta.url), "utf8"), { logLevel: "error" }) as {
    typedefs: Record<string, unknown>;
  }
).typedefs;

/** A flow that calls check_flow on `path` with `output: !Check`, as `author_flow.yaml`'s `checked` node does. */
const CHECKED = [
  "id: checked",
  "name: checked",
  "input:",
  "  path: !str",
  "typedefs:",
  ...stringifyYaml(AUTHOR_TYPEDEFS).trimEnd().split("\n").map((line) => `  ${line}`),
  "nodes:",
  "  c:",
  "    kind: call",
  "    call: check_flow",
  "    input:",
  "      path: ${input.path}",
  "    output: !Check",
  "output: ${c.output}",
  "",
].join("\n");

describe("check_flow through author_flow.yaml's Check record", () => {
  /** Run `CHECKED` on `path` with the chat's real check_flow tool. */
  async function checked(path: string) {
    const tool = chatFileTools(host()).find((each) => each.name === "check_flow")!;
    const flow = await loadFlow(CHECKED, { env: NO_ENV });
    const result = await runFlow(flow, { path }, { env: NO_ENV, numWorkers: 0, tools: { check_flow: tool } });
    expect(result.status, result.failure?.message).toBe("succeeded");
    return result.output as Record<string, unknown>;
  }

  test("a plain flow's check fits the record", async () => {
    writeFileSync(join(root, "f.yaml"), FLOW);
    expect((await checked("f.yaml"))["template"]).toBe(false);
  });

  test("a flow template's check fits the record", async () => {
    writeFileSync(join(root, "greet.yaml"), GREET);
    expect(await checked("greet.yaml")).toEqual({
      ok: true,
      name: null,
      inputs: [],
      run_start_tools: [],
      error: null,
      template: true,
      holes: [{ name: "who", filled_by: null }],
    });
  });

  test("a filled flow's check fits it too, a hole filled by file and line", async () => {
    writeFileSync(join(root, "greet.yaml"), GREET);
    writeFileSync(join(root, "ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    // The run's output is yian values: `line` is the int `4n`.
    expect((await checked("ada.yaml"))["holes"]).toEqual([{ name: "who", filled_by: { file: "ada.yaml", line: 4n } }]);
  });
});
