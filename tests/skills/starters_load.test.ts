/**
 * Every `composing-agents` skill starter loads, and the skill names its starters. The starters are
 * part of the authoring contract, so one that no longer loads is a bug.
 */

import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { loadFlow } from "../../src/compose/loader.ts";

const SKILL_DIR = fileURLToPath(new URL("../../.claude/skills/composing-agents", import.meta.url));
const STARTERS = join(SKILL_DIR, "starters");
const NAMES = readdirSync(STARTERS)
  .filter((name) => name.endsWith(".yaml"))
  .sort();

test.each(NAMES)("starter %s loads", async (name) => {
  const flow = await loadFlow(readFileSync(join(STARTERS, name), "utf8"), { searchPaths: [STARTERS] });
  expect(flow.compiled).toBeDefined();
});

test("the core starters are among those loaded", () => {
  for (const name of [
    "chat.yaml",
    "compact_history.yaml",
    "human-in-loop.yaml",
    "human-questions.yaml",
    "inline-code.yaml",
    "loop.yaml",
    "pipeline.yaml",
    "sleep-until.yaml",
  ]) {
    expect(NAMES).toContain(name);
  }
});

test("the skill names its starters, never a template folder", () => {
  const skill = ["SKILL.md", "reference.md"].map((name) => readFileSync(join(SKILL_DIR, name), "utf8")).join("\n");
  expect(skill).not.toContain("templates/");
  expect(skill).not.toContain("Start from a template");
  expect(skill).toContain("Start from a starter");
});
