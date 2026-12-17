/**
 * An AGENT's prompts get the expression checks of a condition at load: the builtin arguments, the
 * subscripts, and the field reads after one. The sites are a text `prompt:`, a message of a list
 * prompt, the `system_prompt:` and a steer inbox's `render:`. Each reads the agent's own names, typed
 * as the run types them.
 */

import { describe, expect, test } from "bun:test";

import { loadFlow } from "../../src/compose/loader.ts";
import { ScriptedModel } from "../../src/llm/testing.ts";
import { runFlow } from "../../src/run.ts";
import type { ValueRecord } from "../../src/typesys/values.ts";
import { loadErrorAsync } from "../helpers/declarations.ts";
import { NO_ENV, serving, textReply } from "../helpers/run_state_fixtures.ts";

const NAMES = ["n", "s", "xs", "rec", "os", "m", "any", "w"];
const HEAD = `id: p
name: p
llm_config: {provider: anthropic, model: claude-test}
typedefs:
  R: {a: int, d: "dict(str, int)"}
  A: {kind: Literal(a), m: "dict(str, int)"}
  B: {kind: Literal(b), m: Any}
  W: Union(A, B)
input:
  n: !int 3
  s: !str hi
  xs: !list(int) [1, 2]
  rec: !R {a: 1, d: {a: 2}}
  os: !list(Optional(R)) [{a: 1, d: {a: 2}}, null]
  m: !dict(str;int) {a: 2}
  any: !Any {a: 2}
  w: !W {kind: a, m: {a: 2}}
`;
/** A flow whose agent reads every input under its own name; `fields` are its prompts. */
const agentFlow = (fields: string, inputs: Readonly<Record<string, string>> = {}) => `${HEAD}nodes:
  ask:
    kind: agent
    input: {${NAMES.map((name) => `${name}: ${inputs[name] ?? `"\${input.${name}}"`}`).join(", ")}}
    variables: {vs: !list(int) [7], vd: !dict(str;int) {a: 8}, table: !dict(str;R) {a: {a: 9, d: {}}}}
    output: !str
    ${fields}
output: \${ask.output}
`;
const quoted = (expression: string) => JSON.stringify(`Say \${${expression}}.`);

/** Each place a prompt is written, and how an error names it. */
const SITES: Readonly<Record<string, readonly [fields: (expression: string) => string, where: string]>> = {
  "a text prompt": [(text) => `prompt: ${quoted(text)}`, "node 'ask' prompt"],
  "a message of a list prompt": [(text) => `prompt: [{user: Hi}, {user: ${quoted(text)}}]`, "node 'ask' prompt[1]"],
  "a system prompt": [(text) => `system_prompt: ${quoted(text)}\n    prompt: Hi`, "node 'ask' system_prompt"],
};

/** What an error adds where a text key is read on a value of unknown kind. */
const DECLARE = "; to read a dict's key, declare the value as a dict, such as `!dict(str;int)`";

const loadError = async (text: string) => await loadErrorAsync(loadFlow(text));
/** Run `text` on `inputs` and return all the text its one model request holds. */
async function sent(text: string, inputs: ValueRecord = {}): Promise<string> {
  const model = new ScriptedModel([textReply("ok")]);
  const result = await runFlow(await loadFlow(text), inputs, { models: serving(model), env: NO_ENV });
  expect(result.failure).toBeNull();
  return model.requests[0]!.messages.map((message) => message.text()).join("\n");
}

describe.each(Object.entries(SITES))("in %s", (_name, [fields, where]) => {
  test.each([
    ["xs['a']", "an index takes int, got Literal(a)"],
    ["n[0]", "indexing takes a list or text, got int"],
    ["n[1:]", "slicing takes a list or text, got int"],
    ["m[0]", "a dict's keys are text; got int(0..0)"],
    ["s if 1 in m else ''", "a dict's keys are text; got int(1..1)"],
    ["any['a']", `an index takes int, got Literal(a)${DECLARE}`],
    ["vs['a']", "an index takes int, got Literal(a)"],
    ["vd[0]", "a dict's keys are text; got int(0..0)"],
    ["upper(n)", "upper() takes str, got int"],
    ["upper(vs[0])", "upper() takes str, got int"],
    ["join([x['a'] for x in xs])", "indexing takes a list or text, got int"],
    ["xs[0].f", "reference ${xs[...].f} reads field 'f' on type int, which has no fields"],
    ["os[0].f", "reference ${os[...].f} reads unknown field 'f' on record"],
    ["rec.d['a'].f", "reference ${rec.d[...].f} reads field 'f' on type int, which has no fields"],
    ["(os[0] :- table['a']).f", "reference ${(...).f} reads unknown field 'f' on record"],
  ])("${%s} is a load error, as in a binding", async (expression, problem) => {
    const text = agentFlow(fields(expression));

    const error = await loadError(text);

    expect(error.message).toBe(`${where}: ${problem}`);
    const line = error.diagnostic.frames[0]!.range.startLine;
    expect(text.split("\n")[line - 1]).toContain(quoted(expression));
  });

  test.each([
    ["xs[0]", "1"],
    ["xs[0:1]", "[1]"],
    ["m['a']", "2"],
    ["rec.d['a']", "2"],
    ["any.a", "2"],
    ["vs[0]", "7"],
    ["vd['a']", "8"],
    ["upper(s[0])", "H"],
    ["os[0]?.a", "1"],
    ["os[0].a", "1"],
    ["table['a'].a", "9"],
    ["table['a'].a if 'a' in table else 'none'", "9"],
    ["os[1].a if os[1] != null else 'none'", "none"],
    ["os[1].a if os[1] else 'none'", "none"],
    ["os[0]?.f :- 'none'", "none"],
    ["xs[5]?.f :- 'none'", "none"],
    ["m.b['a'] :- 'none'", "none"],
    ["(os[1] :- os[0]).a", "1"],
    ["join([x.a for x in os if x != null], ', ')", "1"],
    ["w.m['a']", "2"],
  ])("${%s} loads and gives %s", async (expression, value) => {
    expect(await sent(agentFlow(fields(expression)))).toContain(`Say ${value}.`);
  });
});

test("the run reports a read after a subscript of a value that is null", async () => {
  const model = new ScriptedModel([textReply("ok")]);
  const flow = await loadFlow(agentFlow(`prompt: ${quoted("os[1].a")}`));
  const result = await runFlow(flow, {}, { models: serving(model), env: NO_ENV });
  expect(result.failure!.message).toContain("null");
  expect(model.requests).toEqual([]);
});

test("a value that may be null, as one that a \`case\` may skip, takes what a null takes", async () => {
  const flow = (binding: string, expression: string) => `id: p
name: p
llm_config: {provider: anthropic, model: claude-test}
input: {go: !bool false, opt: !Optional(list(int)) null}
nodes:
  pick: {kind: case, cases: [{when: input.go, then: x}], else: e}
  x: {kind: code, code: "return [1]", output: !list(int) }
  e: {kind: code, code: return 1}
  ask: {kind: agent, input: {v: "\${${binding}}"}, output: !str , prompt: ${quoted(expression)}}
output: \${ask.output}
`;
  for (const binding of ["x.output :- null", "input.opt", "input.opt[1:]"]) {
    for (const expression of ["v['k'] :- 'none'", "v[0][1] :- 'none'", "(v)?.f :- 'none'", "(v)?.f['k'] :- 'none'", "strip(' none ', v)"]) {
      expect(await sent(flow(binding, expression))).toContain("Say none.");
    }
    expect((await loadError(flow(binding, "v[0].f if v != null else 'none'"))).message).toBe(
      "node 'ask' prompt: reference ${v[...].f} reads field 'f' on type int, which has no fields",
    );
  }
});

test.each([
  ["n", "null", "upper(n) if n != null else 'none'"],
  ["n", "null", "n[0:9] if n != null else 'none'"],
  ["n", "null", "n['a'].b if n != null else 'none'"],
  ["n", "null", "join([x['a'] for x in n], ', ') if n != null else 'none'"],
  ["n", "[]", "join([x['a'] for x in n], ', ') if n else 'none'"],
  ["n", "{}", "n['a'] if 'a' in n else 'none'"],
])("an input `%s: %s` that holds nothing may be of any kind: %s", async (name, value, expression) => {
  expect(await sent(agentFlow(`prompt: ${quoted(expression)}`, { [name]: value }))).toContain("Say none.");
});

test("an input named `output` is read by its own type, not by the agent's", async () => {
  const flow = (type: string, value: string, output: string, expression: string) => `id: p
name: p
llm_config: {provider: anthropic, model: claude-test}
typedefs:
  R: {a: int}
nodes:
  ask: {kind: agent, input: {output: !${type} ${value}}, output: !${output} , prompt: ${quoted(expression)}}
output: 1
`;
  for (const output of ["int", "R", "dict(str;int)"]) {
    /** What the agent asks its model; its reply doesn't matter. */
    const said = async (type: string, value: string, expression: string) => {
      const model = new ScriptedModel([textReply("ok")]);
      const loaded = await loadFlow(flow(type, value, output, expression));
      await runFlow(loaded, {}, { models: serving(model), env: NO_ENV });
      return model.requests[0]?.messages.map((message) => message.text()).join("\n");
    };
    expect(await said("str", "hi", "upper(output)")).toContain("Say HI.");
    expect(await said("list(int)", "[7]", "output[0]")).toContain("Say 7.");
    expect(await said("dict(str;int)", "{b: 6}", "output['b']")).toContain("Say 6.");
    expect((await loadError(flow("str", "hi", output, "output['a']"))).message).toBe(
      "node 'ask' prompt: an index takes int, got Literal(a)",
    );
  }
});

test("an input named `event` beside a steer inbox is read by its own type", async () => {
  const flow = (type: string, expression: string) => `id: p
name: p
llm_config: {provider: anthropic, model: claude-test}
input:
  event: ${type}
  notes: !Inbox(int)
nodes:
  u: {kind: code, input: {e: "\${input.event}"}, code: return inputs.e}
  ask:
    kind: agent
    steer_inbox: \${input.notes}
    input: {event: "\${${type === "!str" ? "input.event" : "u.output"}}"}
    output: !str
    prompt: ${quoted(expression)}
output: \${ask.output}
`;
  for (const type of ["!str", "!Any"]) {
    expect(await sent(flow(type, "upper(event)"), { event: "hi" })).toContain("Say HI.");
  }
  expect((await loadError(flow("!str", "event['a']"))).message).toBe(
    "node 'ask' prompt: an index takes int, got Literal(a)",
  );
});

test("a steer inbox's `render:` is checked by the inbox's element type", async () => {
  const flow = (render: string) => `id: p
name: p
typedefs:
  Note: {tags: list(str), by: "dict(str, str)"}
input:
  notes: !Inbox(Note)
  tags: !Optional(list(str)) null
nodes:
  ask:
    kind: agent
    # An input of the event's name, which the render: doesn't read, may be null.
    input: {event: {tags: "\${input.tags[1:]}"}}
    steer_inbox:
      from: \${input.notes}
      render: ${quoted(render)}
    output: !str
    prompt: Hi
output: \${ask.output}
`;
  const where = "node 'ask' steer_inbox render";
  expect((await loadError(flow("event.tags['a']"))).message).toBe(`${where}: an index takes int, got Literal(a)`);
  expect((await loadError(flow("event.by[0]"))).message).toBe(`${where}: a dict's keys are text; got int(0..0)`);
  expect((await loadError(flow("event.tags[0].f"))).message).toBe(
    `${where}: reference \${event.tags[...].f} reads field 'f' on type str, which has no fields`,
  );
  await loadFlow(flow("event.by['a'] if event.tags[0] == 'x' else upper(event.tags[0])"));
});
