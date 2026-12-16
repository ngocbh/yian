/**
 * A mapping key can hold a lone surrogate (YAML's `"\ud83d"` escape writes one). A load message
 * that shows such a key, or the node id or name it becomes, escapes it as `reprText` does, so the
 * diagnostic is well-formed text that `yian check --json` can write. A name or a text that a run,
 * a request or `yian check --json` would have to write is refused where it is written: a node input,
 * a flow output, a flow's `id:`, `name:` and `description:`, a callable, a variable and a tool.
 */

import { expect, test } from "bun:test";

import { loadConformanceFlow, loadErrorAsync } from "../helpers/declarations.ts";

/** The key every case writes, as YAML text. */
const KEY = '"\\ud83d"';
/** That key as a message shows it. */
const SHOWN = "\\ud83d";

/** Return a flow `f` whose body is `lines`, each `@` written as the key. */
const flow = (...lines: string[]) => ["id: f", "name: f", ...lines].join("\n").replaceAll("@", KEY) + "\n";

/** Return a flow whose agent declares the key as a variable, written as `written`. */
const variable = (written: string) =>
  flow("nodes:", `  a: {kind: agent, prompt: Go., variables: {@: ${written}}}`, "output: ${a.output}");

/** The rows with the key as a right-to-left override, which is well-formed and unprintable too. */
const hidden = (rows: [string, string, string][]) =>
  rows.map((row) => row.map((text) => text.replaceAll(SHOWN, "\\u202e")) as typeof row);

const NOT_A_VALUE = `'${SHOWN}': text holding a lone surrogate is not a yian value`;

test.each([
  ["a node id", flow("nodes:", "  @: !str y", "output: null"), `\${${SHOWN}.output}`],
  ["a flow input", flow("input:", "  @: !str", "nodes:", "  a: !str y", "output: ${a.output}"), `\${input.${SHOWN}}`],
  [
    "a node input",
    flow("nodes:", "  c: {kind: code, code: return 1, input: {@: 1}, output: !int}", "output: ${c.output}"),
    `node 'c' input ${NOT_A_VALUE}`,
  ],
  [
    "a loop's carried field",
    flow(
      "defs:",
      "  bump: {input: {n: !int}, nodes: {s: !int '${input.n + 1}'}, output: {n: '${s.output}'}}",
      "nodes:",
      "  l: {kind: loop, call: bump, input: {n: 0, @: x}, times: 2}",
      "output: ${l.output}",
    ),
    `node 'l' input ${NOT_A_VALUE}`,
  ],
  ["a flow output", flow("nodes:", "  a: !str y", "output: {@: '${a.output}'}"), `flow output ${NOT_A_VALUE}`],
  [
    "an untagged node output field",
    flow("nodes:", "  c: {kind: code, code: return 1, output: {@: str}}", "output: ${c.output}"),
    `\`${SHOWN}: !str\``,
  ],
  [
    "an empty tool group grant",
    flow("nodes:", "  a: {kind: agent, prompt: Go., tools: [{@: []}]}", "output: ${a.output}"),
    `{${SHOWN}: [read]}`,
  ],
  [
    "a map call group that isn't text",
    flow("nodes:", "  a: {kind: map, over: [1], call: {@: 1}}", "output: ${a.output}"),
    `\`call: {${SHOWN}: ...}\``,
  ],
  [
    "a case value in an llm_config field",
    flow(
      "input:",
      "  big: !bool",
      "nodes:",
      "  gate: {kind: case, cases: [{when: input.big, then: slow}], else: fast}",
      "  slow: !str big",
      "  fast: !str small",
      "  a:",
      "    kind: agent",
      "    prompt: Go.",
      "    llm_config:",
      "      provider: openai",
      `      @: !str '\${gate.output :- "m"}'`,
      "output: ${a.output}",
    ),
    `llm_config.${SHOWN}: `,
  ],
  [
    "an unknown llm_config key",
    flow("llm_config: {provider: openai, @: 1}", "nodes:", "  a: {kind: agent, prompt: Go.}", "output: ${a.output}"),
    `\n${SHOWN}\n`,
  ],
  [
    "an unknown llm_config block field",
    flow("llm_config: {provider: openai, openai: {@: 1}}", "nodes:", "  a: {kind: agent, prompt: Go.}", "output: 1"),
    `\`openai.${SHOWN}\``,
  ],
  // Such a name is refused itself, so these show one of another unprintable character.
  ...hidden([
    ["a variable's quoting hint", variable("!str 30"), `\`${SHOWN}: !str "30"\``],
    ["a variable's null hint", variable("!Any null"), `\`${SHOWN}: !Optional(Any) null\``],
    ["a path inside a variable's value", variable("!list(bool) [true, no]"), `\`${SHOWN}[1]\``],
    ["a variable's spaced tag", variable("!str (x) y"), `\`${SHOWN}: !str "(x) y"\``],
    ["a variable with no default", variable("!int"), `\`${SHOWN}: !int <default>\``],
    ["an untagged variable", variable("4"), `\`${SHOWN}: !int 4\``],
    ["an untagged record variable", variable("{a: 1}"), `\`${SHOWN}: !`],
    [
      "a call group with a list",
      flow("nodes:", "  a: {kind: call, call: {@: [search]}}", "output: ${a.output}"),
      `\`call: {${SHOWN}: ...}\``,
    ],
    [
      "a call group naming a built-in",
      flow("nodes:", "  a: {kind: call, call: {@: take}}", "output: ${a.output}"),
      `\`call: {${SHOWN}: take}\``,
    ],
    [
      "a map's call group naming take",
      flow(
        "input:",
        "  ib: !Inbox(str)",
        "nodes:",
        "  a: {kind: map, over: [1], call: {@: take}, input: {from: '${input.ib}'}}",
        "output: ${a.output}",
      ),
      `\`call: {${SHOWN}: take}\``,
    ],
    [
      "a def a call group names",
      flow(
        "defs:",
        "  @: {nodes: {x: !str y}, output: '${x.output}'}",
        "nodes:",
        "  a: {kind: call, call: {@: read}}",
        "output: ${a.output}",
      ),
      `\`${SHOWN}\` is a flow, not a library`,
    ],
  ]),
])("%s", async (_, text, shown) => {
  const { diagnostic } = await loadErrorAsync(loadConformanceFlow(text));
  const texts = [diagnostic.message, ...diagnostic.notes];
  for (const each of texts) expect(each.isWellFormed()).toBe(true);
  expect(texts.join("\n")).toContain(shown);
});

/** A flow of one value, with `lines` before its nodes. */
const around = (...lines: string[]) => flow(...lines, "nodes:", "  a: !str y", "output: ${a.output}");
/** A flow whose agent `a` holds `fields`. */
const agent = (fields: string, ...lines: string[]) =>
  flow(...lines, "nodes:", `  a: {kind: agent, prompt: Go., ${fields}}`, "output: ${a.output}");
const REFUSED = "text holding a lone surrogate is not a yian value";

test.each([
  ["a flow's id", 'id: "f\\ud83d"\nname: f\nnodes:\n  a: !str y\noutput: null\n', "flow field 'id'", [1, 5]],
  ["a flow's name", 'id: f\nname: "f\\ud83d"\nnodes:\n  a: !str y\noutput: null\n', "flow field 'name'", [2, 7]],
  ["a flow's description", around("description: @"), "flow field 'description'", [3, 14]],
  [
    "a compact flow's description",
    flow("description: @", "kind: code", "code: return 1", "output: !int"),
    "flow field 'description'",
    [3, 14],
  ],
  ["a def", around("defs:", "  @: {nodes: {x: !str y}, output: '${x.output}'}"), `defs entry '${SHOWN}'`, [4, 3]],
  ["a def of one node", around("defs:", "  @: {kind: code, code: return 1, output: !int}"), `defs entry '${SHOWN}'`, [4, 3]],
  ["an alias", around("uses:", "  @: ./other"), `uses: alias '${SHOWN}'`, [4, 3]],
  [
    "a def's description",
    around("defs:", "  d: {description: @, nodes: {x: !str y}, output: '${x.output}'}"),
    "defs entry 'd' field 'description'",
    [4, 20],
  ],
  [
    "the description of a def of one node",
    around("defs:", "  d: {description: @, kind: code, code: return 1, output: !int}"),
    "defs entry 'd' field 'description'",
    [4, 20],
  ],
  ["a variable", agent("variables: {@: !int 3}"), `variable '${SHOWN}'`, [4, 45]],
  ["a granted tool", agent("tools: [search, @]"), "node 'a' field 'tools[1]'", [4, 49]],
  ["a granted group", agent("tools: [{@: [read]}]"), "node 'a' field 'tools[0]'", [4, 41]],
  ["a granted group's tool", agent("tools: [{lessons: [read, @]}]"), "node 'a' field 'tools[0]' at lessons[1]", [4, 41]],
  ["a called tool", flow("nodes:", "  a: {kind: call, call: @}", "output: ${a.output}"), "node 'a' field 'call'", [4, 25]],
  [
    "a called tool's group",
    flow("nodes:", "  a: {kind: call, call: {@: read}}", "output: ${a.output}"),
    "node 'a' field 'call'",
    [4, 25],
  ],
  [
    "a called group's tool",
    flow("nodes:", "  a: {kind: call, call: {lessons: @}}", "output: ${a.output}"),
    "node 'a' field 'call' at lessons",
    [4, 25],
  ],
  [
    "a map's tool",
    flow("nodes:", "  a: {kind: map, over: [1], call: {lessons: @}}", "output: ${a.output}"),
    "node 'a' field 'call' at lessons",
    [4, 35],
  ],
  [
    "a prompt list's item",
    flow("nodes:", "  a: {kind: agent, prompt: [@]}", "output: ${a.output}"),
    "node 'a' field 'prompt[0]'",
    [4, 29],
  ],
  ["a steer inbox", agent("steer_inbox: @"), "node 'a' field 'steer_inbox'", [4, 46]],
  [
    "a steer's render",
    agent("steer_inbox: {from: '${input.news}', render: @}", "input:", "  news: !Inbox(str)"),
    "node 'a' field 'steer_inbox' at render",
    [6, 46],
  ],
])("%s holding a lone surrogate is refused where it is written", async (_, text, where, at) => {
  const { diagnostic } = await loadErrorAsync(loadConformanceFlow(text));
  expect(diagnostic.message).toBe(`${where}: ${REFUSED}`);
  expect(diagnostic.message.isWellFormed()).toBe(true);
  const { startLine, startCol } = diagnostic.frames[0]!.range;
  expect([startLine, startCol]).toEqual(at);
});

test("a name no run writes may hold one: a version, a node_name and an x- key", async () => {
  const loaded = await loadConformanceFlow(
    flow("version: @", "x-@: {@: 1}", "nodes:", "  a: {kind: code, node_name: @, code: return 1, output: !int}", "output: ${a.output}"),
  );
  expect(loaded.compiled.flowId).toBe("f");
});

/** An agent node whose `llm_config:`, or none, is `layer`. */
const go = (layer = "") => `a: {kind: agent, prompt: Go.${layer && `, llm_config: ${layer}`}}`;
const MODEL = "{provider: xai, model: @}";

test.each([
  ["a flow's", flow("llm_config: " + MODEL, "nodes:", `  ${go()}`, "output: ${a.output}"), "flow: llm_config at model", [3, 36]],
  ["a node's", flow("nodes:", `  ${go(MODEL)}`, "output: ${a.output}"), "node 'a': llm_config at model", [4, 68]],
  [
    "a def's",
    flow("defs:", "  d:", "    llm_config: " + MODEL, `    nodes: {${go()}}`, "    output: ${a.output}", "nodes:", "  c: {kind: call, call: d}", "output: ${c.output}"),
    "defs entry 'd': llm_config at model",
    [5, 40],
  ],
  [
    "an adaptive_questions block's",
    flow("nodes:", `  a: {kind: call, call: ask, adaptive_questions: {prompt: Go., llm_config: ${MODEL}}}`, "output: ${a.output}"),
    "node 'a' adaptive_questions.llm_config at model",
    [4, 99],
  ],
  [
    "a model beside a value",
    flow("input: {p: !str xai}", `llm_config: {provider: "\${input.p}", model: @}`, "nodes:", `  ${go()}`, "output: ${a.output}"),
    "flow: llm_config at model",
    [4, 45],
  ],
  [
    "a tagged text with a value in it",
    flow("input: {p: !str m}", 'llm_config: {provider: xai, model: !str "\\ud83d${input.p}"}', "nodes:", `  ${go()}`, "output: ${a.output}"),
    "flow: llm_config at model",
    [4, 36],
  ],
  [
    "a provider block's text",
    flow("llm_config: {provider: anthropic, model: m, anthropic: {inference_geo: @}}", "nodes:", `  ${go()}`, "output: ${a.output}"),
    "flow: llm_config at anthropic.inference_geo",
    [3, 72],
  ],
  [
    "a list in a provider block",
    flow("llm_config: {provider: openrouter, model: m, openrouter: {provider: {order: [x, @]}}}", "nodes:", `  ${go()}`, "output: ${a.output}"),
    "flow: llm_config at openrouter.provider.order[1]",
    [3, 77],
  ],
  [
    "a free-form key in a provider block",
    flow("llm_config: {provider: openai, model: m, openai: {metadata: {@: v}}}", "nodes:", `  ${go()}`, "output: ${a.output}"),
    "flow: llm_config at openai.metadata",
    [3, 61],
  ],
])("%s llm_config text holding a lone surrogate is refused at the text", async (_, text, where, at) => {
  const { diagnostic } = await loadErrorAsync(loadConformanceFlow(text));
  expect(diagnostic.message).toBe(`${where}: ${REFUSED}`);
  const { startLine, startCol } = diagnostic.frames[0]!.range;
  expect([startLine, startCol]).toEqual(at);
});
