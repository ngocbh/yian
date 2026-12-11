/**
 * A `${...}` string is a text template, and a flow template is a file with `{{...}}` holes, so the
 * docs pages and the `composing-agents` skill never say "template" alone for either. Code spans
 * and fenced blocks hold names (`template:`, `check=template`, a JSON field), not words, so they
 * aren't read, and neither is a link's target.
 */

import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const PAGES = fileURLToPath(new URL("../../docs/src/content/docs", import.meta.url));
const SKILL = fileURLToPath(new URL("../../.claude/skills/composing-agents", import.meta.url));

/** "template" with no "text" or "flow" before it, a line break between them allowed. */
const BARE = /(?<!\b(?:text|flow)[\s-]+)\btemplates?\b/gi;

/** `text` with its fenced blocks, code spans and link targets blanked, each line kept in place. */
function prose(text: string): string {
  let fence: string | null = null;
  const lines = text.split("\n").map((line) => {
    const open = /^\s*(`{3,}|~{3,})/.exec(line)?.[1];
    if (fence === null && open !== undefined) fence = open;
    else if (fence !== null && line.trim().startsWith(fence)) fence = null;
    else if (fence === null) return line;
    return " ".repeat(line.length);
  });
  const blank = (span: string) => span.replace(/[^\n]/g, " ");
  return lines
    .join("\n")
    .replace(/(`+)[\s\S]*?\1/g, blank)
    .replace(/\]\([^)\s]*\)/g, blank);
}

/** Each `file:line` of `dir`'s `.md` files where a bare "template" stands, with its line. */
function bareTemplates(dir: string): string[] {
  return readdirSync(dir)
    .filter((name) => name.endsWith(".md"))
    .sort()
    .flatMap((name) => {
      const text = readFileSync(join(dir, name), "utf8");
      return [...prose(text).matchAll(BARE)].map((match) => {
        const line = text.slice(0, match.index).split("\n").length;
        return `${name}:${line}: ${text.split("\n")[line - 1]!.trim()}`;
      });
    });
}

test("no docs page says a bare template", () => {
  expect(bareTemplates(PAGES)).toEqual([]);
});

test("the composing-agents skill says no bare template", () => {
  expect(bareTemplates(SKILL)).toEqual([]);
});

test("code spans, fences and link targets aren't read; a qualifier may end the line before", () => {
  const page = [
    "A text template, a flow\ntemplate and Text Templates.",
    "`template:` and [flow templates](/flows/#flow-templates).",
    '```json\n{"template": false}\n```',
  ].join("\n");
  expect([...prose(page).matchAll(BARE)]).toEqual([]);
  expect([...prose("Its prompt is a template.").matchAll(BARE)].map((match) => match.index)).toEqual([16]);
});
