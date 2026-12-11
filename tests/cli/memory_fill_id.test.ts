/** `yian memory FLOW NAME --fill-id ID` names a filled flow's default memory; a flow template FLOW is read, not loaded. */

import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";

import { main } from "../../src/cli/index.ts";
import { defaultIdentity, projectFolder } from "../../src/cli/memory_bind.ts";
import { memoryTagType, resolveTarget } from "../../src/cli/memory_cmd.ts";
import type { CliIo } from "../../src/cli/utils.ts";

let tmp: string;
let home: string;
let project: string;
beforeEach(() => {
  tmp = realpathSync(mkdtempSync(join(tmpdir(), "yian-mem-fill-id-")));
  home = join(tmp, "home");
  project = join(tmp, "proj");
  mkdirSync(home);
  mkdirSync(project);
});
afterEach(() => rmSync(tmp, { recursive: true, force: true }));

/** An io over the temporary home whose streams are collected, as `tests/cli/memory_cmd.test.ts`'s. */
function testIo() {
  const out: string[] = [];
  const err: string[] = [];
  const values: Record<string, string> = { HOME: home, USER: "ada" };
  const io: CliIo = {
    stdout: { write: async (text) => void out.push(text) },
    stderr: { write: async (text) => void err.push(text) },
    stdin: new PassThrough(),
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(values, name) ? values[name] : undefined),
    accountHome: () => null,
  };
  return { io, stdout: () => out.join(""), stderr: () => err.join("") };
}

/** A flow template with a FileMemory input, `notes`. */
const NOTES = 'id: notes\nname: notes\ninput:\n  notes: !FileMemory\nnodes:\n  v: !str "{{who}}"\noutput: ${v.output}\n';

describe("memoryTagType", () => {
  test.each([
    ["FileMemory", { memory: "FileMemory", nullable: false }],
    ["Optional(FileMemory)", { memory: "FileMemory", nullable: true }],
    ["VectorDBMemory(Case)", { memory: "VectorDBMemory", nullable: false }],
    ["str", null],
    ["list(", null],
    [null, null],
  ])("the tag %j names %j", (tag, want) => {
    expect(memoryTagType(tag)).toEqual(want);
  });
});

describe("resolveTarget", () => {
  test("a flow template FLOW names its memory by fillId, else by its own id", async () => {
    const path = join(project, "notes.yaml");
    writeFileSync(path, NOTES);
    const { io } = testIo();
    const filled = await resolveTarget({ flow: path, name: "notes", fillId: "acme_cli" }, io);
    expect("identity" in filled && filled.identity).toBe(defaultIdentity(projectFolder(path), "acme_cli", "notes", false));
    const own = await resolveTarget({ flow: path, name: "notes" }, io);
    expect("identity" in own && own.identity).toBe(defaultIdentity(projectFolder(path), "notes", "notes", false));
  });

  test("a filling with a hole open names its memory by the filling's id", async () => {
    writeFileSync(join(project, "notes.yaml"), NOTES.replace('"{{who}}"', '"{{who}} {{n}}"'));
    const path = join(project, "acme.yaml");
    writeFileSync(path, "id: acme_notes\ntemplate: ./notes\nfill:\n  who: Acme\n");
    const target = await resolveTarget({ flow: path, name: "notes" }, testIo().io);
    expect("identity" in target && target.identity).toBe(defaultIdentity(projectFolder(path), "acme_notes", "notes", false));
  });

  test("a flow template's Optional memory has no default, as a loaded flow's", async () => {
    const path = join(project, "maybe.yaml");
    writeFileSync(path, NOTES.replace("!FileMemory", "!Optional(FileMemory)"));
    await expect(resolveTarget({ flow: path, name: "notes" }, testIo().io)).rejects.toThrow(
      "`notes` is Optional, so it has no default memory",
    );
  });

  test("a flow template's input that is no memory is refused, as a loaded flow's", async () => {
    const path = join(project, "notes.yaml");
    writeFileSync(path, NOTES);
    await expect(resolveTarget({ flow: path, name: "who" }, testIo().io)).rejects.toThrow(
      "Invalid value: the flow has no memory input `who`",
    );
  });

  test("a --fill-id that isn't a plain id is a usage error naming the flag, as yian run's is", async () => {
    const path = join(project, "notes.yaml");
    writeFileSync(path, NOTES);
    await expect(resolveTarget({ flow: path, name: "notes", fillId: "a b" }, testIo().io)).rejects.toThrow(
      "Invalid value for --fill-id: 'a b' isn't a plain id",
    );
  });

  test("--fill-id with a FLOW that has no hole open is a usage error: no --fill-id run could make it", async () => {
    const path = join(project, "plain.yaml");
    writeFileSync(path, "id: plain\nname: plain\ninput:\n  notes: !FileMemory\nnodes: {}\noutput: x\n");
    await expect(resolveTarget({ flow: path, name: "notes", fillId: "acme" }, testIo().io)).rejects.toThrow(
      "Invalid value: --fill-id names a filled flow template's memory, and FLOW has no hole open",
    );
  });

  test("--fill-id with --at is a usage error: it names a FLOW NAME memory", async () => {
    await expect(resolveTarget({ at: join(tmp, "m"), fillId: "acme" }, testIo().io)).rejects.toThrow(
      "Invalid value: --fill-id names the memory of FLOW NAME, not of --at",
    );
  });

  test("a flow template with a hole in a refused place prints its diagnostic and gives it back", async () => {
    const path = join(project, "bad.yaml");
    writeFileSync(path, "id: b\nname: b\nnodes: {{n}}\n");
    const { io, stderr } = testIo();
    const target = await resolveTarget({ flow: path, name: "notes" }, io);
    expect("code" in target && target.code).toBe("compose.load");
    expect(stderr()).toContain("a hole can't be the whole `nodes:`");
  });
});

describe("yian memory --fill-id", () => {
  test("yian memory show names the filled flow's memory: its location holds the fill id", async () => {
    writeFileSync(join(project, "notes.yaml"), NOTES);
    const { io, stderr } = testIo();
    expect(await main(["memory", "show", join(project, "notes.yaml"), "notes", "--fill-id", "acme_cli"], io)).toBe(2);
    expect(stderr()).toContain("no memory at ");
    expect(stderr()).toContain("/acme_cli/notes");
  });

  test.each(["history", "reset", "compact", "reembed", "edit"])("yian memory %s takes --fill-id", async (command) => {
    writeFileSync(join(project, "notes.yaml"), NOTES);
    const { io, stderr } = testIo();
    await main(["memory", command, join(project, "notes.yaml"), "notes", "--fill-id", "acme_cli"], io);
    expect(stderr()).not.toContain("No such option");
  });

  test.each([
    ["undo", ["c1"]],
    ["erase", ["MEMORY.md", "--yes"]],
  ])("yian memory %s takes --fill-id after its own argument", async (command, rest) => {
    writeFileSync(join(project, "notes.yaml"), NOTES);
    const { io, stderr } = testIo();
    await main(["memory", command, join(project, "notes.yaml"), "notes", ...rest, "--fill-id", "acme_cli"], io);
    expect(stderr()).toContain("/acme_cli/notes");
  });

  test("a --fill-id that isn't a plain id is a usage error at the flag, exit 2", async () => {
    writeFileSync(join(project, "notes.yaml"), NOTES);
    const { io, stderr } = testIo();
    expect(await main(["memory", "show", join(project, "notes.yaml"), "notes", "--fill-id", "a b"], io)).toBe(2);
    expect(stderr()).toContain("Invalid value for --fill-id: 'a b' isn't a plain id");
  });
});
