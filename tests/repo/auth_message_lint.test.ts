/**
 * A lint over the messages of `AuthError` and `ConnectionFault`: none may name a file. A host shows
 * them to anyone; only a `StorageError`'s may name the auth file, and a host checks `isStorageError`
 * first.
 *
 * It reads the message of each `new AuthError(...)`, of each class in `src` that extends it but
 * `StorageError` (a `ConnectionFault`'s `message:`), and of each `.saying(...)`, and finds:
 * - a name that holds a path or makes one: any with `path`, `file`, `folder`, `dir`, `home`, `root` or
 *   `location` in it, and `shellQuote`, `named`, `signInAgain`, `connectionCommands`, `resolve`,
 *   `relative` and `cwd`;
 * - a caught error's text: `e.message`, `e?.message`, `(e as Error).message`, or a `catch` clause's or
 *   a `.catch(...)` callback's name used whole, as in `${e}`, `String(e)` or `reason(e)`, and not only
 *   tested (`instanceof`, `typeof`, `===`). A line whose condition is `instanceof RangeError` alone (a
 *   validator's error) is let through, and so is a site listed below with why.
 * A name used whole is followed to each value it is given in scope: its declaration, a destructuring
 * one too, and each assignment in that block.
 *
 * What it can't see: it reads names and shapes, not values. A path passed in as an argument (a
 * parameter's, or a local helper's, such as `fault(code, id, message)`'s), returned by a function the
 * message calls, or held under a name with none of those words, gets through. So does an error under
 * another name than a `catch`'s, such as a parameter's. The CLI's and the store's own tests show those.
 */

import { describe, expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { blank, closing } from "../helpers/source_scan.ts";

const SRC = fileURLToPath(new URL("../../src/", import.meta.url));

/** Each source file below `src`, by its path there, with its text. */
const TEXTS = new Map(
  readdirSync(SRC, { recursive: true, encoding: "utf8" })
    .filter((name) => name.endsWith(".ts") && name !== join("cli", "bundled.ts"))
    .sort()
    .map((name) => [name.split(sep).join("/"), readFileSync(join(SRC, name), "utf8")] as const),
);

/** A name that holds a path, or makes text with one. */
const PATH_NAME =
  /[\w$]*(?:path|file|folder|dir|home|root|location)[\w$]*|\b(?:shellQuote|named|signInAgain|connectionCommands|resolve|relative|cwd)\b/gi;

/** A caught error's message, `name.message` or `name?.message`: not a call's (`keyNameError().message`). */
const CAUGHT_MESSAGE = /(?<![\w$.)\]])[A-Za-z_$][\w$]*\??\.message\b/g;

/** A name used whole: not `x.y`, `x?.y`, `x[...]` or `x(...)`. */
const WHOLE_NAME = /(?<![\w$.#])[A-Za-z_$][\w$]*(?![\w$]|\s*(?:\?\.|[.([]))/g;

/** A line whose condition is only that the error is a `RangeError`. */
const RANGE_ONLY = /\bif\s*\(\s*[\w$.]+\s+instanceof\s+RangeError\s*\)/;

/** The sites that take a caught error's text, as `file: argument`, with why it can't be a storage error's. */
const REVIEWED: Record<string, string> = {
  "cli/connection.ts: redactKeys(error.message, [key, ...Object.values(values)])":
    "the OpenAI model listing's own error, which reads no store",
  "llm_clients/connection.ts: `${error.message}. Run \\`yian connection add ${current} --provider ${provider} --method subscription\\` to sign in again`, { cause: error, status: error.status ?? undefined }":
    "its `if` lets no StorageError in",
  "cli/inbox_chat.ts: { code, connection: error.connection, message: error.message }":
    "a RebindRefused's, which holds yian's own text or a RangeError's, never a StorageError's",
};

/** One message that breaks the rule: where, its call's argument as written, and why. */
interface Finding {
  at: string;
  argument: string;
  why: string;
}

/** `AuthError`, and each class `texts` declare that extends it, but `StorageError` and its own. */
function plainClasses(texts: Iterable<string>): Set<string> {
  const parents = new Map<string, string>();
  for (const text of texts) {
    for (const [, child = "", parent = ""] of blank(text).matchAll(/\bclass\s+([\w$]+)\s+extends\s+([\w$]+)/g)) {
      parents.set(child, parent);
    }
  }
  const found = new Set(["AuthError"]);
  for (let grew = true; grew; ) {
    grew = false;
    for (const [child, parent] of parents) {
      if (child === "StorageError" || found.has(child) || !found.has(parent)) continue;
      found.add(child);
      grew = true;
    }
  }
  return found;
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

/** Where the bracket that `close` closes opens. */
function opening(code: string, close: number): number {
  let at = close - 1;
  for (let depth = 0; at >= 0; at -= 1) {
    const char = code.charAt(at);
    if (")]}".includes(char)) depth += 1;
    else if ("([{".includes(char) && --depth < 0) break;
  }
  return at;
}

/** A span of code: a value a name is given, or a message. */
interface Span {
  start: number;
  end: number;
}

/** What a file's names are given, and where a name is a caught error. */
interface Scope {
  declared: Map<string, (Span & { block: readonly [number, number] })[]>;
  assigned: Map<string, Span[]>;
  caught: Map<string, (readonly [number, number])[]>;
}

function add<T>(map: Map<string, T[]>, name: string, value: T): void {
  map.set(name, [...(map.get(name) ?? []), value]);
}

/** The names a destructuring pattern binds, from its bracket at `open`. */
function bound(code: string, open: number): string[] {
  const names: string[] = [];
  const close = closing(code, open);
  for (let at = open + 1; at < close; ) {
    const stop = Math.min(until(code, at, ","), close);
    const name = /^\s*(?:\.\.\.)?\s*(?:[\w$]+\s*:\s*)?([A-Za-z_$][\w$]*)\s*(?:=|$)/.exec(code.slice(at, stop))?.[1];
    if (name !== undefined) names.push(name);
    at = stop + 1;
  }
  return names;
}

/** Read what each name in `code` is given, and the names its `catch` clauses and `.catch(...)` callbacks bind. */
function scopeOf(code: string): Scope {
  const scope: Scope = { declared: new Map(), assigned: new Map(), caught: new Map() };
  const open: number[] = [];
  let at = 0;
  const value = /^\s*(?::(?:=>|[^=;])*?)?=(?![=>])/;
  for (const match of code.matchAll(/\b(?:const|let|var)\s+(?:([A-Za-z_$][\w$]*)|([{[]))/g)) {
    for (; at < match.index; at += 1) {
      if (code.charAt(at) === "{") open.push(at);
      else if (code.charAt(at) === "}") open.pop();
    }
    const inner = open.at(-1);
    const block = inner === undefined ? ([0, code.length] as const) : ([inner, closing(code, inner)] as const);
    const pattern = match[2] === undefined ? null : match.index + match[0].length - 1;
    const after = pattern === null ? match.index + match[0].length : closing(code, pattern) + 1;
    const given = value.exec(code.slice(after));
    if (given === null) continue;
    const start = after + given[0].length;
    const span = { start, end: until(code, start, ";"), block };
    for (const name of pattern === null ? [match[1] as string] : bound(code, pattern)) add(scope.declared, name, span);
  }
  for (const match of code.matchAll(/(?<![\w$.#])([A-Za-z_$][\w$]*)\s*(?:\+|\?\?|\|\||&&)?=(?![=>])/g)) {
    const start = match.index + match[0].length;
    add(scope.assigned, match[1] as string, { start, end: until(code, start, ";") });
  }
  for (const match of code.matchAll(/\bcatch\s*\(\s*([A-Za-z_$][\w$]*)/g)) {
    const brace = code.indexOf("{", closing(code, code.indexOf("(", match.index)));
    add(scope.caught, match[1] as string, [brace, closing(code, brace)] as const);
  }
  for (const match of code.matchAll(/\.catch\(\s*(?:async\s*)?\(?\s*([A-Za-z_$][\w$]*)/g)) {
    const paren = match.index + ".catch".length;
    add(scope.caught, match[1] as string, [paren, closing(code, paren)] as const);
  }
  return scope;
}

/** The values a name used at `at` is given: its declaration in scope there, and each assignment in that block. */
function values(scope: Scope, name: string, at: number): Span[] {
  const seen = (scope.declared.get(name) ?? []).filter(({ start, block }) => start < at && block[0] < at && at < block[1]);
  const declared = seen.sort((a, b) => a.start - b.start).at(-1);
  if (declared === undefined) return [];
  const [from, to] = declared.block;
  return [declared, ...(scope.assigned.get(name) ?? []).filter(({ start }) => from < start && start < to)];
}

/** A rule: what it finds in a span of a file's code. */
type Rule = (code: string, span: Span, scope: Scope) => string[];

const pathNames: Rule = (code, { start, end }) => [...code.slice(start, end).matchAll(PATH_NAME)].map(([name]) => name);

const caughtText: Rule = (code, { start, end }, scope) => {
  const used = code.slice(start, end);
  const found = [...used.matchAll(CAUGHT_MESSAGE)].map(([text]) => text);
  // `(error as Error).message`, not a call's `f().message`.
  for (const match of used.matchAll(/\)\s*\??\.message\b/g)) {
    const close = start + match.index;
    const open = opening(code, close);
    if (!/[\w$)\]]$/.test(code.slice(0, open).trimEnd())) found.push(`(${code.slice(open + 1, close).trim()}).message`);
  }
  for (const match of used.matchAll(WHOLE_NAME)) {
    const at = start + match.index;
    // Only tested: its kind, or whether it is another value, says nothing it holds.
    const tested = /^\s*(?:instanceof\b|[!=]==?)/.test(code.slice(at + match[0].length)) || /(?:\btypeof|[!=]==?)\s*$/.test(code.slice(0, at));
    if (!tested && (scope.caught.get(match[0]) ?? []).some(([from, to]) => from < at && at < to)) found.push(`${match[0]}, caught`);
  }
  return found;
};

/** What `rule` finds in `span`, with each name used whole followed to the values it is given. */
function uses(code: string, span: Span, rule: Rule, scope: Scope, seen = new Set<number>()): string[] {
  const found = rule(code, span, scope);
  for (const match of code.slice(span.start, span.end).matchAll(WHOLE_NAME)) {
    for (const value of values(scope, match[0], span.start + match.index)) {
      if (seen.has(value.start)) continue;
      seen.add(value.start);
      const inner = uses(code, value, rule, scope, seen);
      if (inner.length > 0) found.push(`${match[0]} (${inner.join(", ")})`);
    }
  }
  return found;
}

/** A message a host may show: where, its call's argument as written, its span, and its call's lines. */
interface Message extends Span {
  at: string;
  argument: string;
  lines: string;
}

/** Each message in the source `text` of the file `path`, below `src`: of one of `classes`, or of `.saying(...)`. */
function messages(path: string, text: string, classes: ReadonlySet<string>, code = blank(text)): Message[] {
  const found: Message[] = [];
  const call = new RegExp(String.raw`(?<![\w$])new (?:${[...classes].join("|")})\(|\.saying\(`, "g");
  for (const match of code.matchAll(call)) {
    const open = match.index + match[0].length - 1;
    const close = closing(code, open);
    let start = open + 1;
    let end = until(code, start, ",");
    const brace = start + code.slice(start, end).search(/\S/);
    if (code.charAt(brace) === "{") {
      // A `ConnectionFault`'s fields: its message is their `message`, or the fault's own when there is none.
      const fields = closing(code, brace);
      let entry: Span | undefined;
      for (let at = brace + 1; at < fields && entry === undefined; at = until(code, at, ",") + 1) {
        const span = { start: at, end: Math.min(until(code, at, ","), fields) };
        if (/^\s*message\s*(?::|$)/.test(code.slice(span.start, span.end))) entry = span;
      }
      if (entry === undefined) continue;
      const key = /^\s*message\s*:?/.exec(code.slice(entry.start, entry.end))?.[0] ?? "";
      [start, end] = key.endsWith(":") ? [entry.start + key.length, entry.end] : [entry.start, entry.end];
    }
    found.push({
      at: `${path}:${text.slice(0, match.index).split("\n").length}`,
      // On one line, without a multi-line call's trailing comma.
      argument: text
        .slice(open + 1, close)
        .trim()
        .replace(/\s*\n\s*/g, " ")
        .replace(/,$/, ""),
      start,
      end,
      lines: text.slice(text.lastIndexOf("\n", match.index) + 1, text.indexOf("\n", close)),
    });
  }
  return found;
}

/** Return the findings in the source `text` of the file `path`, below `src`, for the messages of `classes`. */
function findings(path: string, text: string, classes: ReadonlySet<string>): Finding[] {
  const code = blank(text);
  const scope = scopeOf(code);
  const found: Finding[] = [];
  for (const message of messages(path, text, classes, code)) {
    const { at, argument, lines } = message;
    const names = uses(code, message, pathNames, scope);
    if (names.length > 0) found.push({ at, argument, why: `uses ${names.join(", ")}` });
    const caught = uses(code, message, caughtText, scope);
    if (caught.length > 0 && !RANGE_ONLY.test(lines) && !(`${path}: ${argument}` in REVIEWED)) {
      found.push({ at, argument, why: `takes ${caught.join(", ")}, which may be a storage error's` });
    }
  }
  return found;
}

/** The reasons the lint gives for the snippet `text`, beside `src`'s classes. */
function said(text: string, path = "a.ts"): string[] {
  return findings(path, text, plainClasses([...TEXTS.values(), text])).map(({ why }) => why);
}

describe("the lint", () => {
  test("finds a path or a helper that makes text with one", () => {
    const text = [
      "throw new AuthError(`No login at ${this.path}`);",
      "throw new AuthError(`run ${command} --auth-file ${shellQuote(authFile)}`);",
      'throw new AuthError(named("file", where));',
    ].join("\n");
    expect(said(text)).toEqual(["uses path", "uses shellQuote, authFile", "uses named"]);
  });

  test("finds a caught error's message, unless the line's condition is a RangeError alone or the site is reviewed", () => {
    const text = [
      "if (error instanceof AuthError) throw new AuthError(`Done, but then: ${error.message}`);",
      "if (error instanceof RangeError) throw new AuthError(error.message);",
      "throw new AuthError(redactKeys(error.message, [key, ...Object.values(values)]));",
      "throw new AuthError(keyNameError().message);",
    ].join("\n");
    expect(said(text, "cli/connection.ts")).toEqual(["takes error.message, which may be a storage error's"]);
  });

  test("leaves what a string says, a StorageError, other errors and a fault's own message alone", () => {
    const text = [
      'throw new AuthError("--auth-file needs a path");',
      'throw new StorageError(`${named("file", path)} must be private`);',
      "throw new UsageError(`no file ${path}`);",
      "throw new ConnectionFault({ code, connection: name, recordedId: id, currentId });",
    ].join("\n");
    expect(said(text)).toEqual([]);
  });

  test("follows a name used whole to its value in scope, and reads only the message", () => {
    const text = [
      "function found() {",
      '  const at: string = this.#isDefault ? "" : ` --auth-file ${shellQuote(this.path)}`;',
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
    expect(said(text)).toEqual(["uses at (shellQuote, path)", "takes problem (error.message), which may be a storage error's"]);
  });

  // The shapes a review planted: each is found, or is out of the lint's reach.
  const caught = (body: string) => `try {\n  read();\n} catch (error) {\n  ${body}\n}`;
  const storage = (text: string) => `takes ${text}, which may be a storage error's`;
  test.each<[string, string, string[]]>([
    ["a folder's name", "throw new AuthError(`Couldn't read the logins in ${dir}`);", ["uses dir"]],
    ["a home's name", "throw new AuthError(`No login under ${home}/.yian`);", ["uses home"]],
    ["a location's name", "throw new AuthError(`No login at ${location}`);", ["uses location"]],
    ["String() of a caught error", caught("throw new AuthError(`Couldn't read: ${String(error)}`);"), [storage("error, caught")]],
    ["a caught error in a template", caught("throw new AuthError(`Couldn't read: ${error}`);"), [storage("error, caught")]],
    ["a cast error's message", "throw new AuthError(`Couldn't read: ${(error as Error).message}`);", [storage("(error as Error).message")]],
    ["an optional message", "throw new AuthError(`Couldn't read: ${error?.message}`);", [storage("error?.message")]],
    ["a message taken apart", caught("const { message } = error;\n  throw new AuthError(message);"), [storage("message (error, caught)")]],
    ["a helper given a caught error", caught("throw new AuthError(osReason(error));"), [storage("error, caught")]],
    [
      "a RangeError or more on the line",
      "if (error instanceof RangeError || error instanceof AuthError) throw new AuthError(error.message);",
      [storage("error.message")],
    ],
    ["a ConnectionFault's message", "throw new ConnectionFault({ code, connection: name, message: `gone from ${this.path}` });", ["uses path"]],
    ["a subclass in src", "class LoginError extends AuthError {}\nthrow new LoginError(`No login at ${this.path}`);", ["uses path"]],
    ["a fault said again", "throw fault.saying(`gone from ${shellQuote(this.path)}`);", ["uses shellQuote, path"]],
    ["a path resolved", "throw new AuthError(`see ${resolve(where)}`);", ["uses resolve"]],
    ["a name assigned later", "let at = '';\nat = shellQuote(this.path);\nthrow new AuthError(`run list${at}`);", ["uses at (shellQuote, path)"]],
    ["a path itself", "throw new AuthError(`No login at ${this.path}`);", ["uses path"]],
    [
      "a caught error only tested",
      caught("const failure = error instanceof ProviderError ? KINDS[error.kind] : typeof error;\n  throw new AuthError(`failed (${failure})`);"),
      [],
    ],
    // Out of reach: a value passed in, under a name with none of the words.
    ["out of reach: a parameter holding a path", "function f(at: string) { throw new AuthError(`No login at ${at}`); }", []],
    ["out of reach: an error that is a parameter", "function f(error) { throw new AuthError(`Couldn't read: ${error}`); }", []],
    ["out of reach: a helper given a parameter", "function f(error) { throw new AuthError(osReason(error)); }", []],
  ])("%s", (_, text, why) => {
    expect(said(text)).toEqual(why);
  });
});

test("no AuthError or ConnectionFault message in src names a file, as far as the lint sees", () => {
  const classes = plainClasses(TEXTS.values());
  expect([...classes].sort()).toEqual(["AuthError", "ConnectionFault"]);
  expect([...TEXTS].flatMap(([path, text]) => findings(path, text, classes))).toEqual([]);
  // Each reviewed site is still there.
  const sites = [...TEXTS].flatMap(([path, text]) => messages(path, text, classes).map(({ argument }) => `${path}: ${argument}`));
  for (const site of Object.keys(REVIEWED)) expect(sites).toContain(site);
});
