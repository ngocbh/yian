/**
 * Flow templates end to end, through the public API and the `yian` command run as a process: a
 * shared flow template, a company's filling and a person's over it, a host's fills, the fill flags,
 * `yian check` and `inspectTemplate`, the run index and `yian memory --fill-id`, resumes and replays.
 * No flow here has an agent, so no model runs.
 */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { type ChildProcess, spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { flowFingerprint } from "../../src/compile/manifest.ts";
import { FileMemory, FLOW_TEMPLATE, inspectTemplate, LoadError, loadFlow } from "../../src/index.ts";
import { advance, loadRecordedFlow, readRunIndex, runFlow, runLogPath, updateRunIndex } from "../../src/run_entry.ts";
import { writeTree } from "../helpers/fillings_example.ts";

let tmp: string;
/** The API's environment: only a home, in the test's folder. */
const env = (name: string): string | undefined => (name === "HOME" ? join(tmp, "home") : undefined);
beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-flow-templates-e2e-")));
  writeTree(tmp, FILES);
});
afterEach(() => rmSync(tmp, { recursive: true, force: true }));

/** The shared flow template: `times` after a tag, `env` a whole value, `company` text beside `${input.n}`. */
const GREET =
  'id: greet\nname: Greet\nversion: "1"\ninput:\n  n: !int 1\n  times: !int {{times}}\n  notes: !FileMemory\n' +
  'env: {{env}}\nnodes:\n  v: !str "Hello {{company}}, ${input.n}"\noutput: {text: "${v.output}", times: "${input.times}"}\n';

/** The flow template of probe p5: a plain `call(...)` binding whose argument is a hole. */
const CALLS =
  "id: calls\nname: calls\ndefs:\n  helper:\n    input:\n      a: !str\n      b: !str ''\n    nodes:\n      v:\n" +
  "        kind: code\n        input:\n          a: ${input.a}\n          b: ${input.b}\n        output: !str\n" +
  "        code: return `a=${inputs.a} b=${inputs.b}`\n    output: ${v.output}\n" +
  "nodes:\n  n:\n    kind: code\n    input:\n      x: call(helper, a={{v}})\n    output: !str\n    code: return inputs.x\n" +
  "output: ${n.output}\n";

/** The tree every test starts from, by path from `tmp`. */
const FILES: Readonly<Record<string, string>> = {
  "shared/sops/greet.yaml": GREET,
  "shared/sops/calls.yaml": CALLS,
  // The company pins the flow template's version and fills all but `company`.
  "acme/sops/greet.yaml":
    'id: acme_greet\nname: Acme greet\nversion: "1"\ntemplate: ../../shared/sops/greet@1\nfill:\n' +
    "  env: {max_tool_iterations: 3}\n  times: 2\n",
  // The person fills the last hole over the company's filling.
  "acme/people/kai/sops/greet.yaml": "id: kai_greet\ntemplate: ../../../sops/greet@1\nfill:\n  company: Kai's team\n",
  // `--fill` is text, as `--input` is, so the typed fills come from a file.
  "fills.yaml": "env: {max_tool_iterations: 3}\ntimes: 2\n",
  "values.yaml": 'company: "#${input.n}"\n',
  "twice.yaml": "times: 2\ntimes: 3\n",
};

const KAI = "acme/people/kai/sops/greet.yaml";
const SHARED = "shared/sops/greet.yaml";

/** A value with a `{{`, a `${...}` and a `$`, which a host's fill and `--fill` keep as given. */
const VERBATIM = "Acme ($5, ${x}, {{ y }})";

/** `fills.yaml` as a host's fill text. */
const FILLS = { text: FILES["fills.yaml"]!, label: "fills.yaml" };

describe("through the API", () => {
  /** `loadFlow`'s options for `path` (from `tmp`), as `yian run` gives them, and `more`. */
  const at = (path: string, more: Parameters<typeof loadFlow>[1] = {}) => ({
    baseDir: dirname(join(tmp, path)),
    sourceLabel: "greet.yaml",
    env,
    ...more,
  });
  /** The text of `path`, from `tmp`. */
  const text = (path: string) => readFileSync(join(tmp, path), "utf8");
  /** Load `path` as `yian run` does, under `more`. */
  const load = (path: string, more: Parameters<typeof loadFlow>[1] = {}) => loadFlow(text(path), at(path, more));

  /**
   * Run `flow` as `runId` in `tmp/runs`, its `notes` a FileMemory of identity `memory`; give back
   * the result and the log.
   */
  async function run(flow: Awaited<ReturnType<typeof loadFlow>>, runId: string, memory: string) {
    const notes = new FileMemory({ root: join(tmp, "memory", runId), id: memory });
    const log = runLogPath(join(tmp, "runs"), runId);
    return { result: await runFlow(flow, { notes }, { log, runId, env, numWorkers: 0 }), log };
  }

  test("a flow template doesn't load, naming its holes, and inspects with each hole open", async () => {
    const error = await load(SHARED).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(LoadError);
    expect([(error as LoadError).diagnostic.code, (error as LoadError).message]).toEqual([
      FLOW_TEMPLATE,
      "greet.yaml is a flow template; fill company, env, times",
    ]);
    const report = await inspectTemplate(text(SHARED), at(SHARED));
    expect(report.holes.map((hole) => [hole.name, hole.filledBy])).toEqual([
      ["times", null],
      ["env", null],
      ["company", null],
    ]);
    expect(report.inputs).toEqual([
      { name: "n", tag: "int" },
      { name: "times", tag: "int" },
      { name: "notes", tag: "FileMemory" },
    ]);
  });

  test("a person's filling over a company's runs under its own id, inspects with who filled each hole, and replays", async () => {
    const flow = await load(KAI);
    expect([flow.compiled.flowId, flow.name]).toEqual(["kai_greet", "Acme greet"]);
    const { result, log } = await run(flow, "kai", "kai/notes");
    expect([result.status, result.output]).toEqual(["succeeded", { text: "Hello Kai's team, 1", times: 2n }]);

    const report = await inspectTemplate(text(KAI), at(KAI));
    // Each label is the file's path from the person's folder.
    const chain = ["greet.yaml", "../../../sops/greet.yaml", "../../../../shared/sops/greet.yaml"];
    expect([report.chain, report.host, report.id]).toEqual([chain, false, "kai_greet"]);
    const filled = report.holes.map((hole) => [hole.name, [hole.filledBy!.layer, hole.filledBy!.line], hole.verbatim]);
    expect(filled).toEqual([
      ["times", [1, 7], false],
      ["env", [1, 6], false],
      ["company", [0, 4], false],
    ]);
    // The source the run recorded inspects the same.
    expect((await inspectTemplate(flow.source!, { env })).holes).toEqual(report.holes);

    // A replay compiles the recorded files to the run's fingerprint and gives the run's result.
    rmSync(join(tmp, "shared"), { recursive: true });
    const recorded = await loadRecordedFlow(log, { env });
    expect(flowFingerprint(recorded!.compiled)).toBe(flowFingerprint(flow.compiled));
    const again = await advance({ log, env });
    expect([again.status, again.output]).toEqual([result.status, result.output]);
  });

  test("a host's fills are data, fill text is typed in, the host's id names the flow, and a replay reads them back", async () => {
    const host = await load(SHARED, { fill: { company: VERBATIM }, fillText: FILLS, id: "acme_api" });
    expect(host.compiled.flowId).toBe("acme_api");
    const { result, log } = await run(host, "host", "acme_api/notes");
    expect(result.output).toEqual({ text: `Hello ${VERBATIM}, 1`, times: 2n });

    const report = await inspectTemplate(host.source!, { env });
    expect([report.chain, report.host, report.id]).toEqual([["<fill>", "greet.yaml"], true, "acme_api"]);
    expect(report.holes.map((hole) => [hole.name, hole.filledBy!.layer, hole.verbatim])).toEqual([
      ["times", 0, false],
      ["env", 0, false],
      ["company", 0, true],
    ]);

    const recorded = await loadRecordedFlow(log, { env });
    expect(flowFingerprint(recorded!.compiled)).toBe(flowFingerprint(host.compiled));
    expect((await advance({ log, env })).output).toEqual(result.output);

    // Fill text is read as typed into the flow template, so its `${...}` is read where it lands.
    const fillText = { text: FILES["values.yaml"]!, label: "values.yaml" };
    const typed = await load(SHARED, { fill: { env: { max_tool_iterations: 3 }, times: 2 }, fillText });
    expect((await run(typed, "typed", "typed/notes")).result.output).toEqual({ text: "Hello #1, 1", times: 2n });
  });

  test("the run index lists a filling's memories and a host-filled run's, under the file each fills", async () => {
    await run(await load(KAI), "kai", "kai/notes");
    await run(await load(SHARED, { fill: { company: "A" }, fillText: FILLS, id: "acme_api" }), "host", "acme_api/notes");
    const runs = join(tmp, "runs");
    updateRunIndex(runs);
    const notes = (identity: string) => [{ input: "notes", identity, type: "FileMemory" }];
    expect(Object.fromEntries(readRunIndex(runs).map((row) => [row.runId, [row.flow, row.memories]]))).toEqual({
      kai: [join(tmp, KAI), notes("kai/notes")],
      host: [join(tmp, SHARED), notes("acme_api/notes")],
    });
  });
});

/** The `yian` entry script. */
const BIN = fileURLToPath(new URL("../../src/cli/bin.ts", import.meta.url));

/**
 * Run `yian args` in `tmp` as a process of its own, with only a home, a `TMPDIR` and a `PATH` in
 * its environment, as `env -i` gives, and `vars`; give back its exit code and both streams. A run
 * that outlives 30 s is killed.
 */
async function yian(args: readonly string[], vars: Record<string, string> = {}) {
  const childEnv = { HOME: join(tmp, "home"), PATH: "/usr/bin:/bin", TMPDIR: join(tmp, "tmpdir"), ...vars };
  for (const folder of [childEnv.HOME, childEnv.TMPDIR]) mkdirSync(folder, { recursive: true });
  // Bun would otherwise install packages or read a `.env` it finds.
  const runtime = process.versions.bun !== undefined ? ["--no-install", "--no-env-file"] : [];
  const child: ChildProcess = spawn(process.execPath, [...runtime, BIN, ...args], {
    cwd: tmp,
    env: childEnv,
    stdio: ["ignore", "pipe", "pipe"],
  });
  let stdout = "";
  let stderr = "";
  child.stdout!.setEncoding("utf8").on("data", (chunk: string) => void (stdout += chunk));
  child.stderr!.setEncoding("utf8").on("data", (chunk: string) => void (stderr += chunk));
  const killer = setTimeout(() => child.kill("SIGKILL"), 30_000);
  const code = await new Promise<number | null>((resolve) => child.once("close", (exitCode) => resolve(exitCode)));
  clearTimeout(killer);
  expect(`${stdout}${stderr}`).not.toContain("    at ");
  return { code, stdout, stderr };
}

/** The one JSON document a `--json` command printed. */
const json = (stdout: string) => JSON.parse(stdout) as Record<string, unknown>;

/** The run folders `yian run` made under the home, without `--log`. */
const runFolders = () =>
  readdirSync(join(tmp, "home/.yian/runs"), { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name);

/** The rule a `--fill-id` breaks, after its value. */
const NOT_PLAIN =
  "isn't a plain id: letters, digits, '.', '_' and '-', starting with a letter or digit, at most 100 characters";

/** `yian run` of the shared flow template with `args`, as one process. */
const runShared = (args: readonly string[], vars: Record<string, string> = {}) =>
  yian(["run", SHARED, "-w", "0", ...args], vars);

/** The fill flags of the company's run from the command line: a verbatim `--fill`, typed fills, an id. */
const ACME_CLI = ["--fill", `company=${VERBATIM}`, "--fill-file", "fills.yaml", "--fill-id", "acme_cli"];

/** Expect `ran` to have exited with `code`, its stderr holding `words`. */
function failed(ran: { code: number | null; stderr: string }, code: number, words: string): void {
  expect([ran.code, ran.stderr]).toEqual([code, expect.stringContaining(words)]);
}

describe("through the yian command", () => {
  test(
    "yian check reports a flow template and a partial filling with their open holes, and who filled each hole",
    async () => {
      const text = await yian(["check", SHARED, "acme/sops/greet.yaml", KAI]);
      expect([text.code, text.stdout]).toEqual([
        0,
        `${SHARED}: ok, a flow template; open holes: company, env, times\n` +
          "acme/sops/greet.yaml: ok, a flow template; open holes: company\n" +
          `${KAI}: ok\n  company  ${KAI}:4\n  env      acme/sops/greet.yaml:6\n  times    acme/sops/greet.yaml:7\n`,
      ]);
      const flags = await yian(["check", SHARED, "--fill", `company=${VERBATIM}`, "--fill-file", "fills.yaml"]);
      expect([flags.code, flags.stdout]).toEqual([
        0,
        `${SHARED}: ok\n  company  --fill\n  env      fills.yaml:1\n  times    fills.yaml:2\n`,
      ]);
      const checked = await yian(["check", "--json", KAI]);
      expect(json(checked.stdout)["flows"]).toEqual([
        expect.objectContaining({
          ok: true,
          id: "kai_greet",
          template: false,
          holes: [
            { name: "company", filled_by: { file: KAI, line: 4 } },
            { name: "env", filled_by: { file: "acme/sops/greet.yaml", line: 6 } },
            { name: "times", filled_by: { file: "acme/sops/greet.yaml", line: 7 } },
          ],
        }),
      ]);
    },
    60_000,
  );

  test(
    "yian run refuses a flow template and runs a filling and a --fill run; yian status lists each with its memory",
    async () => {
      failed(await runShared(["--log", "r0.jsonl"]), 1, "greet.yaml is a flow template; fill company, env, times");

      const kai = await yian(["run", KAI, "-w", "0", "-q", "--json"]);
      expect([kai.code, json(kai.stdout)["output"]]).toEqual([0, { text: "Hello Kai's team, 1", times: 2 }]);
      const filled = await runShared(["-q", "--json", ...ACME_CLI]);
      expect([filled.code, json(filled.stdout)["output"]]).toEqual([0, { text: `Hello ${VERBATIM}, 1`, times: 2 }]);

      const status = await yian(["status", "--json"]);
      type Row = { flow: string; memories: { input: string; identity: string }[] };
      // An identity starts with the project's folder, named from a hash of its path.
      const rows = (json(status.stdout)["runs"] as Row[])
        .map((row) => [row.flow, row.memories.map(({ input, identity }) => [input, identity.replace(/^[^/]*\//, "")])])
        .sort();
      // The --fill run is listed under the flow template it fills, never as `<fill>`.
      expect(rows).toEqual([
        [join(tmp, KAI), [["notes", "kai_greet/notes"]]],
        [join(tmp, SHARED), [["notes", "acme_cli/notes"]]],
      ]);
    },
    60_000,
  );

  test(
    "--fill-id names the memory, yian memory finds it, and a resume holds to the recorded fills",
    async () => {
      const both = await runShared(["--log", "r1.jsonl", "--fill", `company=${VERBATIM}`, "--fill-file", "values.yaml"]);
      failed(both, 1, "{{company}} is given both in values.yaml and from code or --fill; give it once");

      const filled = await runShared(["-q", "--json", ...ACME_CLI]);
      expect(filled.code).toBe(0);
      const log = join(tmp, "home/.yian/runs", runFolders()[0]!, "log.jsonl");

      const memory = await yian(["memory", "show", SHARED, "notes", "--fill-id", "acme_cli"]);
      expect([memory.code, memory.stdout]).toEqual([0, expect.stringContaining("/acme_cli/notes")]);

      // The resume compiles the recorded files, host layer included, to the run's fingerprint.
      const resumed = await yian(["run", "--resume", log, "--fill-id", "acme_cli", "-q", "--json"]);
      expect([resumed.code, json(resumed.stdout)["output"]]).toEqual([0, json(filled.stdout)["output"]]);
      failed(await yian(["run", "--resume", log, "--fill", "company=B"]), 2, "--resume cannot be combined with --fill");
      failed(
        await yian(["run", "--resume", log, "--fill-id", "other"]),
        1,
        "--fill-id other doesn't match this run's flow id acme_cli; leave out --fill-id",
      );
    },
    60_000,
  );

  test(
    "a bad fill stops at its flag or its line, never with a stack trace",
    async () => {
      const badId = ["--fill", "company=A", "--fill-file", "fills.yaml", "--fill-id", "a b"];
      failed(await runShared(["--log", "r2.jsonl", ...badId]), 2, `Invalid value for --fill-id: 'a b' ${NOT_PLAIN}`);
      failed(
        await runShared(["--log", "r3.jsonl", "--fill-file", "values.yaml"], { YIAN_MAX_INCLUDE_BYTES: "16" }),
        2,
        "Invalid value for --fill-file: 'values.yaml' is larger than 16 bytes",
      );
      const twice = await runShared(["--log", "r4.jsonl", "--fill", "company=A", "--fill-file", "twice.yaml"]);
      failed(twice, 1, "duplicate key 'times' (first at line 1)");
      // A --fill value is data, so it can't write a call's arguments.
      const call = await yian(["run", "shared/sops/calls.yaml", "-w", "0", "--log", "r5.jsonl", "--fill", "v=one, b=two"]);
      failed(call, 1, "{{v}} sits in an unquoted `call(...)`");
      const memory = await yian(["memory", "show", SHARED, "notes", "--fill-id", "a b"]);
      failed(memory, 2, `Invalid value for --fill-id: 'a b' ${NOT_PLAIN}`);
    },
    60_000,
  );
});
