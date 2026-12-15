/**
 * No `AuthError` but a `StorageError` names a file: a host shows a plain one to anyone, and checks
 * `isStorageError` first for one that may name the auth file.
 *
 * A scan of every `new AuthError(...)` in `src`. Its message may use no name that holds a path or
 * makes text with one, and may take a caught error's `message` only where that error can't be a
 * `StorageError`: a `RangeError` the same line checks for, or a site listed below with why. A name used
 * whole is followed to the value its declaration in scope gives it, so `const at = shellQuote(path)`
 * counts. It reads names, not values: a path passed in as an argument, returned by a function or taken
 * apart from an object, such as a model check's problem, isn't seen. The CLI's and the store's own tests
 * show those.
 */

import { describe, expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { blank, closing } from "../helpers/source_scan.ts";

const SRC = fileURLToPath(new URL("../../src/", import.meta.url));

/** A name that holds a path, or makes text with one. */
const PATH_NAME = /[\w$]*(?:path|file|folder)[\w$]*|\b(?:shellQuote|named|signInAgain|connectionCommands)\b/gi;

/** A caught error's message: `name.message`, not a call's (`keyNameError().message`). */
const CAUGHT_MESSAGE = /(?<![\w$.)\]])[A-Za-z_$][\w$]*\.message\b/g;

/** The sites that take a caught error's message, as `file: argument`, with why it can't be a storage error's. */
const REVIEWED: Record<string, string> = {
  "cli/connection.ts: redactKeys(error.message, [key, ...Object.values(values)])":
    "the OpenAI model listing's own error, which reads no store",
  "llm_clients/connection.ts: `${error.message}. Run \\`yian connection add ${current} --provider ${provider} --method subscription\\` to sign in again`, { cause: error, status: error.status ?? undefined }":
    "its `if` lets no StorageError in",
};

/** One `new AuthError(...)` that breaks the rule: where, its argument as written, and why. */
interface Finding {
  at: string;
  argument: string;
  why: string;
}

/** One `new AuthError(...)` in a file: where, its arguments as written, its message as code and where that starts. */
interface Call {
  at: string;
  argument: string;
  message: string;
  start: number;
  lines: string;
}

/** Each `new AuthError(...)` in the source `text` of the file `path`, below `src`. */
function calls(path: string, text: string, code = blank(text)): Call[] {
  return [...code.matchAll(/(?<![\w$])new AuthError\(/g)].map((call) => {
    const open = call.index + call[0].length - 1;
    const close = closing(code, open);
    return {
      at: `${path}:${text.slice(0, call.index).split("\n").length}`,
      // On one line, without a multi-line call's trailing comma.
      argument: text
        .slice(open + 1, close)
        .trim()
        .replace(/\s*\n\s*/g, " ")
        .replace(/,$/, ""),
      message: code.slice(open + 1, until(code, open + 1, ",")),
      start: open + 1,
      lines: text.slice(text.lastIndexOf("\n", call.index) + 1, text.indexOf("\n", close)),
    };
  });
}

/** Where, from `start`, `code` reaches one of `ends` outside brackets, or a bracket that closes one before `start`. */
function until(code: string, start: number, ends: string): number {
  let at = start;
  for (let depth = 0; at < code.length; at += 1) {
    const char = code.charAt(at);
    if ("([{".includes(char)) depth += 1;
    else if (")]}".includes(char) && --depth < 0) break;
    else if (depth === 0 && ends.includes(char)) break;
  }
  return at;
}

/** A name's `const`, `let` or `var`: where its value starts and ends, and the block it is seen in. */
interface Declaration {
  start: number;
  end: number;
  block: readonly [number, number];
}

/** Each name `code` declares, with every declaration of it. */
function declarations(code: string): Map<string, Declaration[]> {
  const found = new Map<string, Declaration[]>();
  const open: number[] = [];
  let at = 0;
  for (const match of code.matchAll(/\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::(?:=>|[^=;])*?)?=(?![=>])/g)) {
    for (; at < match.index; at += 1) {
      if (code.charAt(at) === "{") open.push(at);
      else if (code.charAt(at) === "}") open.pop();
    }
    const inner = open.at(-1);
    const start = match.index + match[0].length;
    const block = inner === undefined ? ([0, code.length] as const) : ([inner, closing(code, inner)] as const);
    const name = match[1] as string;
    found.set(name, [...(found.get(name) ?? []), { start, end: until(code, start, ";"), block }]);
  }
  return found;
}

/**
 * The matches of `pattern` in `used`, a part of `code` from `start`. A name used whole, not as `x.y` or `x(...)`,
 * is followed to the value of its declaration in scope there.
 */
function uses(code: string, used: string, start: number, pattern: RegExp, declared: Map<string, Declaration[]>): string[] {
  const found = [...used.matchAll(pattern)].map((match) => match[0]);
  for (const name of used.matchAll(/(?<![\w$.#])[A-Za-z_$][\w$]*(?![\w$]|\s*(?:\?\.|[.([]))/g)) {
    const at = start + name.index;
    const seen = (declared.get(name[0]) ?? []).filter(({ start, block }) => start < at && block[0] < at && at < block[1]);
    const value = seen.sort((a, b) => a.start - b.start).at(-1);
    if (value === undefined) continue;
    const inner = uses(code, code.slice(value.start, value.end), value.start, pattern, declared);
    if (inner.length > 0) found.push(`${name[0]} (${inner.join(", ")})`);
  }
  return found;
}

/** Return the findings in the source `text` of the file `path`, below `src`. */
function findings(path: string, text: string): Finding[] {
  const code = blank(text);
  const declared = declarations(code);
  const found: Finding[] = [];
  for (const { at, argument, message, start, lines } of calls(path, text, code)) {
    const names = uses(code, message, start, PATH_NAME, declared);
    if (names.length > 0) found.push({ at, argument, why: `uses ${names.join(", ")}` });
    const caught = uses(code, message, start, CAUGHT_MESSAGE, declared);
    if (caught.length > 0 && !/instanceof RangeError/.test(lines) && !(`${path}: ${argument}` in REVIEWED)) {
      found.push({ at, argument, why: `takes ${caught.join(", ")}, which may be a storage error's` });
    }
  }
  return found;
}

describe("the scan", () => {
  test("finds a path or a helper that makes text with one", () => {
    const text = [
      "throw new AuthError(`No login at ${this.path}`);",
      "throw new AuthError(`run ${command} --auth-file ${shellQuote(authFile)}`);",
      'throw new AuthError(named("file", where));',
    ].join("\n");
    expect(findings("a.ts", text).map(({ at, why }) => [at, why])).toEqual([
      ["a.ts:1", "uses path"],
      ["a.ts:2", "uses shellQuote, authFile"],
      ["a.ts:3", "uses named"],
    ]);
  });

  test("follows a name used whole to its value in scope, and reads only the message", () => {
    const text = [
      "function found() {",
      "  const at: string = this.#isDefault ? \"\" : ` --auth-file ${shellQuote(this.path)}`;",
      "  throw new AuthError(`run \\`yian connection list${at}\\``);",
      "}",
      "function checked(error) {",
      "  const problem = error.message;",
      "  const said = `saved`;",
      "  throw new AuthError(`${said}: ${problem}`);",
      "}",
      "function other(at, file) {",
      "  throw new AuthError(`${at}, ${saved.name}`, { cause: file });",
      "}",
    ].join("\n");
    expect(findings("a.ts", text).map(({ at, why }) => [at, why])).toEqual([
      ["a.ts:3", "uses at (shellQuote, path)"],
      ["a.ts:8", "takes problem (error.message), which may be a storage error's"],
    ]);
  });

  test("finds a caught error's message, unless the line checks for a RangeError or the site is reviewed", () => {
    const text = [
      "if (error instanceof AuthError) throw new AuthError(`Done, but then: ${error.message}`);",
      "if (error instanceof RangeError) throw new AuthError(error.message);",
      "throw new AuthError(redactKeys(error.message, [key, ...Object.values(values)]));",
      "throw new AuthError(keyNameError().message);",
    ].join("\n");
    expect(findings("cli/connection.ts", text).map(({ at, why }) => [at, why])).toEqual([
      ["cli/connection.ts:1", "takes error.message, which may be a storage error's"],
    ]);
  });

  test("leaves what a string says, a StorageError and other errors alone", () => {
    const text = [
      'throw new AuthError("--auth-file needs a path");',
      "throw new StorageError(`${named(\"file\", path)} must be private`);",
      "throw new UsageError(`no file ${path}`);",
    ].join("\n");
    expect(findings("a.ts", text)).toEqual([]);
  });
});

test("no plain AuthError in src names a file", () => {
  const files = readdirSync(SRC, { recursive: true, encoding: "utf8" })
    .filter((name) => name.endsWith(".ts") && name !== join("cli", "bundled.ts"))
    .sort();
  const texts = files.map((name) => [name.split(sep).join("/"), readFileSync(join(SRC, name), "utf8")] as const);
  expect(texts.flatMap(([path, text]) => findings(path, text))).toEqual([]);
  // Each reviewed site is still there.
  const sites = texts.flatMap(([path, text]) => calls(path, text).map(({ argument }) => `${path}: ${argument}`));
  for (const site of Object.keys(REVIEWED)) expect(sites).toContain(site);
});
