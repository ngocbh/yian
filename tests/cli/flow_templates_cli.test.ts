/**
 * Flow templates on the command line: `yian run` refuses one, naming its holes, and runs a filling
 * or a flow template filled by its fill flags; `yian check` reports one without loading it, and
 * lists who filled each hole of a filled flow.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";

import { EventEmitter } from "node:events";

import { runOrChat, type RunOrChatOptions } from "../../src/cli/inbox_chat.ts";
import { main } from "../../src/cli/index.ts";
import { defaultIdentity, defaultLocation, projectFolder } from "../../src/cli/memory_bind.ts";
import type { CliIo, Writer } from "../../src/cli/utils.ts";
import { FLOW_TEMPLATE } from "../../src/index.ts";
import { virtualScheduler } from "../../src/platform.ts";
import { testPipe } from "../helpers/pipes.ts";
import { NO_ENV } from "../helpers/run_state_fixtures.ts";
import { ENTER, FakeInput, FakeOutput } from "./terminal_both_runtimes.ts";

let tmp: string;
beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-templates-cli-")));
});
afterEach(() => rmSync(tmp, { recursive: true, force: true }));

/** A `Writer` that keeps what it is given. */
function sink() {
  const chunks: string[] = [];
  const out: Writer = { write: async (text) => void chunks.push(text) };
  return { out, text: () => chunks.join("") };
}

/** A `CliIo` over `env` whose streams are collected, with HOME in the temp folder. */
function testIo(env: Record<string, string> = {}) {
  const out = sink();
  const err = sink();
  const io: CliIo = {
    stdout: out.out,
    stderr: err.out,
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(env, name) ? env[name] : name === "HOME" ? join(tmp, "home") : NO_ENV(name)),
  };
  return { io, stdout: out.text, stderr: err.text };
}

/** A flow template with no agent, so a run needs no model. */
const GREET = 'id: greet\nname: greet\nnodes:\n  msg: !str "Hello {{who}}"\noutput: ${msg.output}\n';

test("yian run refuses a flow template, naming its holes", async () => {
  writeFileSync(join(tmp, "greet.yaml"), GREET);
  const { io, stderr } = testIo();
  expect(await main(["run", join(tmp, "greet.yaml"), "-w", "0", "--log", join(tmp, "run.jsonl")], io)).toBe(1);
  expect(stderr()).toContain("greet.yaml is a flow template; fill who");
  expect(FLOW_TEMPLATE).toBe("compose.flow_template");
});

test("yian check --json reports a bad {{ holding a lone surrogate as a clean diagnostic", async () => {
  // `\ud83d` in double quotes decodes to a lone surrogate, which the message shows escaped.
  writeFileSync(join(tmp, "s.yaml"), 'id: s\nname: s\nnodes:\n  v: !str "{{\\ud83d}}"\noutput: ${v.output}\n');
  const { io, stdout } = testIo();
  expect(await main(["check", "--json", join(tmp, "s.yaml")], io)).toBe(1);
  const [diagnostic] = JSON.parse(stdout()).flows[0].diagnostics;
  expect(diagnostic.code).toBe("compose.load");
  expect(diagnostic.message).toStartWith("'{{\\ud83d}}' is not a hole");
});

test("yian run runs a filling that fills every hole, and its log records the chain", async () => {
  writeFileSync(join(tmp, "greet.yaml"), GREET);
  writeFileSync(join(tmp, "ada.yaml"), "id: ada\ntemplate: ./greet\nfill: {who: Ada}\n");
  const { io, stdout, stderr } = testIo();
  const code = await main(["run", join(tmp, "ada.yaml"), "-w", "0", "--log", join(tmp, "run.jsonl")], io);
  expect(code).toBe(0);
  // The filling names no flow, so the run takes the flow template's name.
  expect(stderr()).toContain("Running flow: greet");
  expect(stdout()).toContain("Hello Ada");
  const started = JSON.parse(readFileSync(join(tmp, "run.jsonl"), "utf8").split("\n")[0]!);
  expect(started.payload.flow.files["ada.yaml"].refs).toEqual({ "template:./greet": "greet.yaml" });
});

/** Run `greet.yaml` (written fresh) quietly with `args`, each run to its own log, under `env`. */
async function runWith(env: Record<string, string>, ...args: string[]) {
  writeFileSync(join(tmp, "greet.yaml"), GREET);
  const { io, stdout, stderr } = testIo(env);
  const code = await main(["run", join(tmp, "greet.yaml"), "-q", "-w", "0", "--log", join(tmp, `r${Math.random()}.jsonl`), ...args], io);
  return { code, stdout: stdout(), stderr: stderr() };
}

/** `runWith` under no extra env. */
const run = (...args: string[]) => runWith({}, ...args);

/** The rule a `--fill-id` breaks, after its value. */
const NOT_PLAIN = "isn't a plain id: letters, digits, '.', '_' and '-', starting with a letter or digit, at most 100 characters";

describe("the fill flags", () => {
  test.each([
    [["--fill", "who"], "Invalid value: --fill must be k=v (got 'who')"],
    [["--fill", "who=A", "--fill", "who=B"], "Invalid value: --fill gives 'who' twice"],
    [["--fill-id", "acme"], "Invalid value: --fill-id names a filled flow; give --fill or --fill-file too"],
    [["--fill", "who=A", "--fill-id", "acme cli"], `Invalid value for --fill-id: 'acme cli' ${NOT_PLAIN}`],
    [["--fill", "who=A", "--fill-id", "x".repeat(101)], `Invalid value for --fill-id: '${"x".repeat(101)}' ${NOT_PLAIN}`],
  ])("%j is a usage error at its flag, never a stack trace", async (args, message) => {
    const { code, stderr } = await run(...args);
    expect(code).toBe(2);
    expect(stderr).toContain(message);
    expect(stderr).not.toContain("    at ");
  });

  test.each([[[]], [["--fill-id", "acme"]], [["--fill", "who=A"]]])(
    "a --fill-file that fills nothing (comments only) is a usage error at its flag, with %j too",
    async (more) => {
      writeFileSync(join(tmp, "none.yaml"), "# no fills yet\n");
      const { code, stderr } = await run("--fill-file", join(tmp, "none.yaml"), ...more);
      expect(code).toBe(2);
      expect(stderr).toContain(`Invalid value for --fill-file: '${join(tmp, "none.yaml")}' fills no hole; give at least one fill`);
      expect(stderr).not.toContain("    at ");
    },
  );

  test("a --fill-file that is no regular file is a usage error, read without waiting on it", async () => {
    execFileSync("mkfifo", [join(tmp, "fifo")]);
    for (const path of [join(tmp, "fifo"), "/dev/zero"]) {
      const { code, stderr } = await run("--fill-file", path);
      expect(code).toBe(2);
      expect(stderr).toContain(`Invalid value for --fill-file: '${path}' is not a regular file`);
    }
  });
});

describe("yian run with fills", () => {
  const ok = async (...args: string[]) => {
    const { code, stdout, stderr } = await run("--json", ...args);
    expect(code, stderr).toBe(0);
    return JSON.parse(stdout).output;
  };

  test("--fill k=v is text, taken as given", async () => {
    expect(await ok("--fill", "who=Ada ($5, ${x})")).toBe("Hello Ada ($5, ${x})");
  });

  test("--fill-file is YAML typed in", async () => {
    writeFileSync(join(tmp, "acme.yaml"), "who: Acme\n");
    expect(await ok("--fill-file", join(tmp, "acme.yaml"))).toBe("Hello Acme");
  });

  test("a --fill-file that isn't UTF-8 is a usage error", async () => {
    writeFileSync(join(tmp, "bad.yaml"), new Uint8Array([0xff, 0xfe, 0x00]));
    const { code, stderr } = await run("--fill-file", join(tmp, "bad.yaml"));
    expect(code).toBe(2);
    expect(stderr).toContain(`Invalid value for --fill-file: '${join(tmp, "bad.yaml")}' is not UTF-8 text`);
  });

  test("a --fill-file over YIAN_MAX_INCLUDE_BYTES is a usage error at its flag, never a stack trace", async () => {
    writeFileSync(join(tmp, "big.yaml"), `who: ${"x".repeat(40)}\n`);
    const { code, stderr } = await runWith({ YIAN_MAX_INCLUDE_BYTES: "16" }, "--fill-file", join(tmp, "big.yaml"));
    expect(code).toBe(2);
    expect(stderr).toContain(`Invalid value for --fill-file: '${join(tmp, "big.yaml")}' is larger than 16 bytes (YIAN_MAX_INCLUDE_BYTES)`);
    expect(stderr).not.toContain("    at ");
  });

  test("a --fill-file that names a hole twice fails at the second, never last-wins", async () => {
    writeFileSync(join(tmp, "dup.yaml"), "who: A\nwho: B\n");
    const { code, stderr } = await run("--fill-file", join(tmp, "dup.yaml"));
    expect(code).toBe(1);
    expect(stderr).toContain("duplicate key 'who' (first at line 1)");
  });

  test("a name in both --fill and --fill-file is a load error, shown at its line in the file", async () => {
    writeFileSync(join(tmp, "acme.yaml"), "# Acme\nwho: B\n");
    const { code, stderr } = await run("--fill", "who=A", "--fill-file", join(tmp, "acme.yaml"));
    expect(code).toBe(1);
    expect(stderr).toContain(`{{who}} is given both in ${join(tmp, "acme.yaml")} and from code or --fill; give it once`);
    expect(stderr).toContain(`${join(tmp, "acme.yaml")}:2 `);
    expect(stderr).toContain("❱ 2 who: B");
  });

  test("a --fill-file that is no mapping names the file", async () => {
    writeFileSync(join(tmp, "list.yaml"), "- who\n");
    const { code, stderr } = await run("--fill-file", join(tmp, "list.yaml"));
    expect(code).toBe(1);
    expect(stderr).toContain(`${join(tmp, "list.yaml")} is a YAML mapping of hole names to values`);
  });

  test("--fill values past YIAN_MAX_INCLUDE_BYTES are a load error, rendered, never a stack trace", async () => {
    const { code, stderr } = await runWith({ YIAN_MAX_INCLUDE_BYTES: "40" }, "--fill", `who=${"x".repeat(60)}`);
    expect(code).toBe(1);
    expect(stderr).toContain("the host layer's fills are larger than 40 bytes (YIAN_MAX_INCLUDE_BYTES)");
    expect(stderr).not.toContain("    at ");
  });
});

describe("resuming a filled run", () => {
  test("--resume refuses --fill and --fill-file, and checks --fill-id against the run's id", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    writeFileSync(join(tmp, "acme.yaml"), "who: Acme\n");
    const log = join(tmp, "filled.jsonl");
    const first = testIo();
    expect(await main(["run", join(tmp, "greet.yaml"), "-w", "0", "--log", log, "--fill", "who=A", "--fill-id", "acme_cli"], first.io)).toBe(0);

    const refused = testIo();
    expect(await main(["run", "--resume", log, "--fill", "who=B", "--fill-file", join(tmp, "acme.yaml")], refused.io)).toBe(2);
    expect(refused.stderr()).toContain("Invalid value: --resume cannot be combined with --fill, --fill-file");

    const other = testIo();
    expect(await main(["run", "--resume", log, "--fill-id", "other"], other.io)).toBe(1);
    expect(other.stderr()).toContain("resume failed: --fill-id other doesn't match this run's flow id acme_cli; leave out --fill-id");

    const same = testIo();
    expect(await main(["run", "--resume", log, "--fill-id", "acme_cli"], same.io), same.stderr()).toBe(0);
    expect(same.stdout()).toContain("Hello A");
  });
});

test("--fill-id names the default memory folder", async () => {
  const path = join(tmp, "notes.yaml");
  writeFileSync(path, 'id: notes\nname: notes\ninput:\n  notes: !FileMemory\nnodes:\n  v: !str "{{who}}"\noutput: ${v.output}\n');
  const { io, stderr } = testIo();
  expect(await main(["run", path, "-w", "0", "--log", join(tmp, "m.jsonl"), "--fill", "who=A", "--fill-id", "acme_cli"], io), stderr()).toBe(0);
  const location = defaultLocation(join(tmp, "home"), defaultIdentity(projectFolder(path), "acme_cli", "notes", false), "FileMemory");
  expect(existsSync(location), stderr()).toBe(true);
});

test("yian memory erase lists a --fill run among the runs that used the memory", async () => {
  const path = join(tmp, "notes.yaml");
  writeFileSync(
    path,
    "id: notes\nname: notes\ninput:\n  notes: !FileMemory\nnodes:\n  add:\n    kind: call\n    call: {notes: append}\n" +
      '    input: {path: MEMORY.md, text: "{{line}}"}\noutput: ${add.output.path}\n',
  );
  mkdirSync(join(tmp, "home"));
  const run = testIo();
  expect(await main(["run", path, "-w", "0", "--quiet", "--fill", "line=my PIN 4321"], run.io), run.stderr()).toBe(0);
  const location = defaultLocation(join(tmp, "home"), defaultIdentity(projectFolder(path), "notes", "notes", false), "FileMemory");
  const erase = testIo();
  expect(await main(["memory", "erase", "--at", location, "MEMORY.md", "--yes", "--json"], erase.io), erase.stderr()).toBe(0);
  expect(JSON.parse(erase.stdout()).runs).toEqual([expect.objectContaining({ status: "succeeded" })]);
});

describe("yian run's chat with fills", () => {
  /** A chat flow template: each turn replies `{{greeting}}: ` and the lines it took. */
  const CHAT =
    "id: echo_chat\nname: echo_chat\ninput:\n  messages: !Inbox(str)\ndefs:\n  turn:\n    input:\n      said: !list(str)\n" +
    "      closed: !bool\n      messages: !Inbox(str)\n    nodes:\n      heard:\n        kind: call\n        call: take\n" +
    "        input:\n          from: ${input.messages}\n          take: all\n      prefix: !str \"{{greeting}}\"\n" +
    "      reply:\n        kind: code\n        input:\n          events: ${heard.output.events}\n          prefix: ${prefix.output}\n" +
    '        output: !str\n        code: |\n          return inputs["prefix"] + ": " + inputs["events"].join(" | ");\n' +
    "    output:\n      said: ${input.said + heard.output.events}\n      closed: ${heard.output.closed}\n" +
    "nodes:\n  chat:\n    kind: loop\n    call: turn\n    input:\n      said: []\n      closed: false\n" +
    "      messages: ${input.messages}\n    while: not closed\noutput: ${chat.output.said}\n";
  const BYE = `hi${ENTER}/exit${ENTER}`;
  const signals = new EventEmitter();
  let stdin: FakeInput | undefined;
  afterEach(() => {
    stdin?.end();
    signals.removeAllListeners();
  });

  /** Run `yian run`'s chat (`runOrChat`) on `flow` with `options`, typing `typed`, at a terminal when `tty`. */
  async function chat(flow: string | undefined, options: Partial<RunOrChatOptions>, typed = BYE, tty = true) {
    stdin = new FakeInput({ tty });
    const out = sink();
    const err = sink();
    const io: CliIo = {
      stdout: { ...out.out, isTTY: false },
      stderr: { ...err.out, isTTY: false },
      stdin,
      stderrStream: new FakeOutput({ tty }),
      env: (name) => (name === "HOME" ? join(tmp, "home") : NO_ENV(name)),
    };
    stdin.write(typed);
    const base = { inputValues: [], quiet: true, verbose: false, engineTrace: false, mcpConfig: [], memory: [], json: false };
    const scheduler = virtualScheduler(Date.parse("2026-01-01T00:00:00Z"));
    const code = await runOrChat(flow, { ...base, ...options }, io, { scheduler, signals });
    return { code, stdout: out.text(), stderr: err.text() };
  }

  test("a fresh chat loads with --fill and --fill-file", async () => {
    writeFileSync(join(tmp, "chat.yaml"), CHAT);
    writeFileSync(join(tmp, "f.yaml"), "greeting: Hey\n");
    const filled = await chat(join(tmp, "chat.yaml"), { log: join(tmp, "a.jsonl"), fill: ["greeting=Yo $5 ${x}"], fillId: "acme_chat" });
    expect(filled.code, filled.stderr).toBe(0);
    expect(filled.stdout).toContain("Yo $5 ${x}: hi");
    const fromFile = await chat(join(tmp, "chat.yaml"), { log: join(tmp, "b.jsonl"), fillFile: join(tmp, "f.yaml") });
    expect(fromFile.code, fromFile.stderr).toBe(0);
    expect(fromFile.stdout).toContain("Hey: hi");
  }, 20_000);

  test("a chat's resume checks --fill-id, and the fill flags go to yian run, which refuses them", async () => {
    writeFileSync(join(tmp, "chat.yaml"), CHAT);
    const log = join(tmp, "w.jsonl");
    // Off a terminal the run waits on its inbox, so the log holds a chat a resume goes on with.
    await chat(join(tmp, "chat.yaml"), { log, fill: ["greeting=Yo"], fillId: "acme_chat" }, "", false);
    const other = await chat(undefined, { resume: log, fillId: "other" });
    expect(other.code).toBe(1);
    expect(other.stderr).toContain("chat failed: --fill-id other doesn't match this run's flow id acme_chat; leave out --fill-id");
    await expect(chat(undefined, { resume: log, fill: ["greeting=B"] })).rejects.toThrow(
      "Invalid value: --resume cannot be combined with --fill",
    );
    const same = await chat(undefined, { resume: log, fillId: "acme_chat" });
    expect(same.code, same.stderr).toBe(0);
    expect(same.stdout).toContain("Yo: hi");
  }, 30_000);
});

/** A flow template with two holes, `who` before `greeting` in the file. */
const GREET2 = 'id: greet2\nname: greet2\nnodes:\n  v: !str "{{who}}, {{greeting}}"\noutput: ${v.output}\n';

/** Run `yian check` on `argv`; return the exit code and both streams. */
async function check(...argv: string[]) {
  const { io, stdout, stderr } = testIo();
  const code = await main(["check", ...argv], io);
  return { code, stdout: stdout(), stderr: stderr() };
}

describe("yian check, flow templates", () => {
  test("a flow template is ok, with its open holes in name order", async () => {
    writeFileSync(join(tmp, "greet2.yaml"), GREET2);
    expect(await check(join(tmp, "greet2.yaml"))).toEqual({
      code: 0,
      stdout: `${join(tmp, "greet2.yaml")}: ok, a flow template; open holes: greeting, who\n`,
      stderr: "",
    });
  });

  test("a flow template with a hole in a refused place still fails", async () => {
    writeFileSync(join(tmp, "bad.yaml"), "id: b\nname: b\nnodes: {{n}}\n");
    const { code, stderr } = await check(join(tmp, "bad.yaml"));
    expect([code, stderr]).toEqual([1, expect.stringContaining("a hole can't be the whole `nodes:`")]);
  });

  test("a filling that leaves a hole open is a flow template, its chain checked", async () => {
    writeFileSync(join(tmp, "greet2.yaml"), GREET2);
    writeFileSync(join(tmp, "half.yaml"), "id: half\ntemplate: ./greet2\nfill:\n  who: Ada\n");
    expect((await check(join(tmp, "half.yaml"))).stdout).toBe(`${join(tmp, "half.yaml")}: ok, a flow template; open holes: greeting\n`);
    writeFileSync(join(tmp, "typo.yaml"), "id: typo\ntemplate: ./greet2\nfill:\n  wh: Ada\n");
    const typo = await check(join(tmp, "typo.yaml"));
    expect([typo.code, typo.stderr]).toEqual([1, expect.stringContaining("greet2.yaml has no hole {{wh}}; did you mean {{who}}?")]);
  });
});

describe("yian check, filled flows", () => {
  test("a filled flow is checked in full, and each hole listed with the file and line that filled it", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    writeFileSync(join(tmp, "ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    const ada = join(tmp, "ada.yaml");
    expect(await check(ada)).toEqual({ code: 0, stdout: `${ada}: ok\n  who  ${ada}:4\n`, stderr: "" });
  });

  test("the listing is in name order, the names padded to one width, each file named from the flow's folder", async () => {
    mkdirSync(join(tmp, "t"));
    writeFileSync(join(tmp, "t/greet2.yaml"), GREET2);
    writeFileSync(join(tmp, "t/half.yaml"), "id: half\ntemplate: ./greet2\nfill:\n  greeting: Hi\n");
    writeFileSync(join(tmp, "both.yaml"), "id: both\ntemplate: ./t/half\nfill:\n  who: Ada\n");
    const both = join(tmp, "both.yaml");
    expect((await check(both)).stdout).toBe(`${both}: ok\n  greeting  ${join(tmp, "t/half.yaml")}:4\n  who       ${both}:4\n`);
  });

  test("a filled flow that doesn't compile fails as a flow does", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET.replace("${msg.output}", "${nope.output}"));
    writeFileSync(join(tmp, "ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    expect((await check(join(tmp, "ada.yaml"))).code).toBe(1);
  });
});

describe("yian check --json, flow templates", () => {
  test("a flow template's entry is template: true with its holes in name order; a flow's lists template: false", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    writeFileSync(join(tmp, "greet2.yaml"), GREET2);
    writeFileSync(join(tmp, "ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    const { io, stdout } = testIo();
    expect(await main(["check", "--json", join(tmp, "greet2.yaml"), join(tmp, "ada.yaml")], io)).toBe(0);
    const [template, filled] = JSON.parse(stdout()).flows;
    expect(template).toEqual({
      path: join(tmp, "greet2.yaml"),
      ok: true,
      template: true,
      holes: [
        { name: "greeting", filled_by: null },
        { name: "who", filled_by: null },
      ],
    });
    expect([filled.template, filled.id, filled.holes]).toEqual([false, "ada", [{ name: "who", filled_by: { file: join(tmp, "ada.yaml"), line: 4 } }]]);
  });

  test("a --fill value is filled by --fill, with no line", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    const { io, stdout } = testIo();
    expect(await main(["check", "--json", join(tmp, "greet.yaml"), "--fill", "who=Ada"], io)).toBe(0);
    expect(JSON.parse(stdout()).flows[0].holes).toEqual([{ name: "who", filled_by: { file: "--fill", line: null } }]);
  });
});

describe("yian check, the fill flags", () => {
  test("yian check --fill checks one filled flow, and lists the fill", async () => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    expect(await check(join(tmp, "greet.yaml"), "--fill", "who=Ada", "--fill-id", "ada_cli")).toEqual({
      code: 0,
      stdout: `${join(tmp, "greet.yaml")}: ok\n  who  --fill\n`,
      stderr: "",
    });
  });

  test("a --fill-file fill is listed at its own line", async () => {
    writeFileSync(join(tmp, "greet2.yaml"), GREET2);
    writeFileSync(join(tmp, "values.yaml"), "# Acme\ngreeting: Hi\n");
    const values = join(tmp, "values.yaml");
    expect((await check(join(tmp, "greet2.yaml"), "--fill-file", values, "--fill", "who=Ada")).stdout).toBe(
      `${join(tmp, "greet2.yaml")}: ok\n  greeting  ${values}:2\n  who       --fill\n`,
    );
  });

  test.each([
    [["--fill", "who=Ada"], "Invalid value: --fill, --fill-file and --fill-id check one flow"],
    [["--fill-id", "a b"], "Invalid value for --fill-id: 'a b' isn't a plain id"],
    [["--fill", "who"], "Invalid value: --fill must be k=v (got 'who')"],
  ])("%j is a usage error", async (flags, message) => {
    writeFileSync(join(tmp, "greet.yaml"), GREET);
    const flows = flags[0] === "--fill" && flags[1] === "who=Ada" ? [join(tmp, "greet.yaml"), join(tmp, "greet.yaml")] : [join(tmp, "greet.yaml")];
    const { code, stderr } = await check(...flows, ...flags);
    expect([code, stderr]).toEqual([2, expect.stringContaining(message)]);
  });
});

describe("yian check --root, flow templates", () => {
  test("a filling with a hole open is a flow template, its template inside the root", async () => {
    mkdirSync(join(tmp, "t"));
    writeFileSync(join(tmp, "t/greet.yaml"), 'id: greet\nname: greet\nnodes:\n  v: !str "{{who}} {{n}}"\noutput: ${v.output}\n');
    writeFileSync(join(tmp, "t/ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    expect((await check("--root", tmp, join(tmp, "t/ada.yaml"))).stdout).toBe(`${join(tmp, "t/ada.yaml")}: ok, a flow template; open holes: n\n`);
  });

  test("a filled flow lists who filled each hole, the flow's own layer by its path", async () => {
    mkdirSync(join(tmp, "t"));
    writeFileSync(join(tmp, "t/greet.yaml"), GREET);
    writeFileSync(join(tmp, "t/ada.yaml"), "id: ada\ntemplate: ./greet\nfill:\n  who: Ada\n");
    const ada = join(tmp, "t/ada.yaml");
    expect(await check("--root", tmp, ada)).toEqual({ code: 0, stdout: `${ada}: ok\n  who  ${ada}:4\n`, stderr: "" });
  });

  test("a flow template outside the root, or one that sets system.paths, is refused as a flow is", async () => {
    mkdirSync(join(tmp, "r"));
    writeFileSync(join(tmp, "out.yaml"), GREET);
    const outside = await check("--root", join(tmp, "r"), join(tmp, "out.yaml"));
    expect([outside.code, outside.stdout, outside.stderr]).toEqual([1, "", expect.stringContaining("../out.yaml is outside the root")]);
    writeFileSync(join(tmp, "r/paths.yaml"), `system:\n  paths: [lib]\n${GREET}`);
    const paths = await check("--root", join(tmp, "r"), join(tmp, "r/paths.yaml"));
    expect([paths.code, paths.stdout, paths.stderr]).toEqual([
      1,
      "",
      expect.stringContaining("system.paths is not supported when loading confined to a folder"),
    ]);
  });

  test("a filling whose flow template sets system.paths is refused, though a hole is open", async () => {
    mkdirSync(join(tmp, "r"));
    writeFileSync(join(tmp, "r/two.yaml"), `system:\n  paths: [lib]\n${GREET2}`);
    writeFileSync(join(tmp, "r/half.yaml"), "id: half\ntemplate: ./two\nfill:\n  who: Ada\n");
    const half = await check("--root", join(tmp, "r"), join(tmp, "r/half.yaml"));
    expect([half.code, half.stderr]).toEqual([1, expect.stringContaining("system.paths is not supported when loading confined to a folder")]);
  });

  test("a flow outside the root is refused before it is read: a FIFO never blocks, a missing file is outside", async () => {
    mkdirSync(join(tmp, "r"));
    execFileSync("mkfifo", [join(tmp, "fifo.yaml")]);
    for (const path of [join(tmp, "fifo.yaml"), join(tmp, "missing.yaml")]) {
      const { code, stdout, stderr } = await check("--root", join(tmp, "r"), path);
      expect([code, stdout]).toEqual([1, ""]);
      expect(stderr).toContain(`../${path.slice(tmp.length + 1)} is outside the root`);
    }
  });

  test("inside the root, a pipe is refused without a wait, though its writer has it open", async () => {
    mkdirSync(join(tmp, "r"));
    const pipe = testPipe(join(tmp, "r/pipe.yaml"));
    const { code, stdout, stderr } = await check("--root", join(tmp, "r"), pipe.path);
    pipe.close();
    expect([code, stdout, stderr]).toEqual([1, "", `${pipe.path}:\ncan't read ${pipe.path}: not a regular file\n`]);
  }, 10_000);

  test("a chain file whose label is the flow's own, from the root, is named by its place in the chain", async () => {
    mkdirSync(join(tmp, "a/a"), { recursive: true });
    writeFileSync(join(tmp, "a/base.yaml"), GREET2);
    writeFileSync(join(tmp, "a/a/x.yaml"), "id: mid\ntemplate: ../base\nfill:\n  who: Mid\n");
    writeFileSync(join(tmp, "a/x.yaml"), "id: top\ntemplate: ./a/x\nfill:\n  greeting: Hi\n");
    const top = join(tmp, "a/x.yaml");
    expect((await check("--root", tmp, top)).stdout).toBe(`${top}: ok\n  greeting  ${top}:4\n  who       ${join(tmp, "a/a/x.yaml")}:4\n`);
  });

  test("a --fill-file outside --root is read: it is input, as --inputs is, never confined", async () => {
    mkdirSync(join(tmp, "r/t"), { recursive: true });
    writeFileSync(join(tmp, "r/t/greet.yaml"), GREET);
    writeFileSync(join(tmp, "values.yaml"), "who: Ada\n");
    const values = join(tmp, "values.yaml");
    const result = await check("--root", join(tmp, "r"), join(tmp, "r/t/greet.yaml"), "--fill-file", values);
    expect(result).toEqual({ code: 0, stdout: `${join(tmp, "r/t/greet.yaml")}: ok\n  who  ${values}:1\n`, stderr: "" });
  });
});
