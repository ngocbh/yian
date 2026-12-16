// `yian connection`, `yian models`, `yian providers` and `yian config check`: sign-in
// and setup, saved logins and their removal, the model listing and the one-reply check, secrets
// scrubbed from messages and kept off the command line, and a stop at each step.
// The model listing, OpenAI sign-in service, chat client, pickers, terminal and browser are `deps`
// fakes (a fake terminal, a fake chat model, a recording opener and `launch`), so no test reaches
// a real host or opens a browser.
// The handlers are called directly with the `ParsedArgs` the parser would give, so parsing stays
// covered by cli_utils.test.ts and the `cli` cases; `yian connection` goes through its own spec.

import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { type ChildProcess, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { EventEmitter, once } from "node:events";
import fs, {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { PassThrough } from "node:stream";
import { fileURLToPath, pathToFileURL } from "node:url";

import {
  type AuthDeps,
  checkTypedModel,
  configCheck,
  configErrors,
  type ConfigProblem,
  envModels,
  EXTRA_FIELD,
  loginModels,
  modelAnswers,
  models,
  openBrowser,
  providers,
  signIn,
} from "../../src/cli/connection.ts";
import { COMMANDS } from "../../src/cli/index.ts";
import {
  type CliIo,
  CommandEnv,
  ensureEnvKey,
  type OptionValue,
  parseCommand,
  type ParsedArgs,
  UsageError,
  type Writer,
} from "../../src/cli/utils.ts";
import { loadFlow } from "../../src/compose/loader.ts";
import { current, withEnv } from "../../src/defaults.ts";
import { PROVIDER_API_KEY_ENV } from "../../src/llm_clients/api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  type AuthRequest,
  ConnectionFault,
  ConnectionStore,
  HttpResponse,
  OAuthCredentials,
  OpenAIAuth,
} from "../../src/llm_clients/auth/index.ts";
import { LLM_CONFIG_KEYS, SUPPORTED_LLM_PROVIDERS } from "../../src/llm_clients/config.ts";
import {
  type Field,
  type ObjectSchema,
  OpenAIResponsesBlock,
  PROVIDER_BLOCKS,
} from "../../src/llm_clients/provider_blocks.ts";
import {
  type Connection,
  connectionCredentials,
  connectionRecord,
  type ConnectionView,
  defaultsView,
  envConnections,
  resolveModelConfig,
} from "../../src/llm_clients/connection.ts";
import { defaultEndpoint } from "../../src/llm_clients/endpoints.ts";
import {
  OPENAI_REFUSED_HEADER_NAMES,
  REFUSED_HEADER_NAMES,
  validateHeaderName,
  validateOrganization,
} from "../../src/llm_clients/connection_settings.ts";
import { StorageError } from "../../src/llm_clients/auth/store.ts";
import { chatModelFromConfig } from "../../src/llm_clients/factory.ts";
import { type ListModelsOptions, listModels, ModelListError } from "../../src/llm_clients/model_list.ts";
import { collect, type Event, Finish, PartDone, TextDelta } from "../../src/llm/events.ts";
import { Message, Request, TextPart } from "../../src/llm/messages.ts";
import { lockFile, type Scheduler, type Send, virtualScheduler } from "../../src/platform.ts";
import { runFlow } from "../../src/run.ts";
import { shellWords } from "../docs/doc_blocks.ts";
import { chatText, recorder, rejected, type Replier, responsesText, withFetch } from "../helpers/run_state_fixtures.ts";
import { seedLogin } from "../helpers/seed_login.ts";

let tmp: string;

beforeEach(() => {
  tmp = mkdtempSync(join(tmpdir(), "yian-cli-auth-"));
});

afterEach(() => {
  rmSync(tmp, { recursive: true, force: true });
});

/** The files under `folder` that hold `text`, at any depth. */
function filesWith(folder: string, text: string): string[] {
  const found = readdirSync(folder, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return found.map((entry) => join(entry.parentPath, entry.name)).filter((path) => readFileSync(path).includes(text));
}

/** The folder `suffix` a sign-in to the store at `path` would hold a login in, its name's last six characters. */
function loginFolder(path: string, suffix: string): string {
  const digest = createHash("sha256").update(basename(path)).digest("hex").slice(0, 16);
  return join(dirname(path), `.auth-${digest}-login-${suffix}`);
}

/** The folders sign-ins to the store at `path` hold a login in. */
function loginFolders(path: string): string[] {
  const names = existsSync(dirname(path)) ? readdirSync(dirname(path)) : [];
  return names.filter((name) => name.startsWith(basename(loginFolder(path, ""))));
}

/** A writer collecting what it is given. */
function sink() {
  const chunks: string[] = [];
  const out: Writer = { write: async (text) => void chunks.push(text) };
  return { out, text: () => chunks.join(""), writes: () => chunks.length };
}

/**
 * A command's I/O: stdin ended with `stdin` (text or bytes) and marked `isTTY` as given, collected
 * stdout and stderr (TTYs when `outTty`), and `env` as the environment.
 */
function fakeIo(
  options: { stdin?: string | Uint8Array; isTTY?: boolean; outTty?: boolean; env?: Record<string, string> } = {},
) {
  const stdin = Object.assign(new PassThrough(), { isTTY: options.isTTY });
  stdin.end(options.stdin === undefined ? undefined : Buffer.from(options.stdin));
  const stdout = sink();
  const stderr = sink();
  const env = options.env ?? {};
  const io: CliIo = {
    stdin,
    stdout: { ...stdout.out, isTTY: options.outTty ?? false },
    stderr: { ...stderr.out, isTTY: options.outTty ?? false },
    stderrStream: new PassThrough(),
    env: (name) => (Object.hasOwn(env, name) ? env[name] : undefined),
  };
  return { io, out: stdout.text, err: stderr.text, outWrites: stdout.writes, errWrites: stderr.writes };
}

/** The `ParsedArgs` of a command with no positionals, `--json` as given. */
function jsonArgs(json: boolean): ParsedArgs {
  return { help: false, args: {}, options: { json } };
}

/** The `ParsedArgs` of `yian models` with `options`: `--json` absent is `false`. */
function modelsArgs(options: Record<string, OptionValue> = {}): ParsedArgs {
  return { help: false, args: {}, options: { json: false, ...options } };
}

/** The store's default connection, if any. */
function defaultOf(store: ConnectionStore) {
  const name = store.read().default;
  return name === null ? null : store.get(name);
}

/** The secret saved as `name`, read as a run reads it. */
async function savedSecret(store: ConnectionStore, name: string) {
  return (await store.credentials(store.get(name)!.id, { name })).credentials;
}

type Handler<D> = (command: ParsedArgs, io: CliIo, deps?: D) => Promise<number>;

/**
 * Run `handler` and return its exit code and output; a `UsageError` gives code 2 and its message
 * on stderr, as `cli/index.ts` prints it after the usage.
 */
async function run<D>(handler: Handler<D>, args: ParsedArgs, io: ReturnType<typeof fakeIo>, deps?: D) {
  let code: number;
  try {
    code = await handler(args, io.io, deps);
  } catch (error) {
    if (!(error instanceof UsageError)) throw error;
    await io.io.stderr.write(`Error: ${error.message}\n`);
    code = 2;
  }
  return { code, out: io.out(), err: io.err() };
}

const CANCELLED = "Authentication cancelled; the previous login is unchanged";

const PROVIDERS_TEXT = `openai: api-key, subscription (OPENAI_API_KEY)
xai: api-key (XAI_API_KEY)
deepseek: api-key (DEEPSEEK_API_KEY)
qwen: api-key (DASHSCOPE_API_KEY)
qwen-cn: api-key (DASHSCOPE_CN_API_KEY)
glm: api-key (ZHIPU_API_KEY)
glm-cn: api-key (ZHIPU_CN_API_KEY)
minimax: api-key (MINIMAX_API_KEY)
minimax-cn: api-key (MINIMAX_CN_API_KEY)
openrouter: api-key (OPENROUTER_API_KEY)
vllm: api-key, none (VLLM_API_KEY)
ollama: none
anthropic: api-key (ANTHROPIC_API_KEY)
google: api-key (GOOGLE_API_KEY or GEMINI_API_KEY)
azure: api-key (AZURE_OPENAI_API_KEY)
`;

describe("providers", () => {
  test("text lists every provider, its login kinds and its key variable", async () => {
    const result = await run(providers, jsonArgs(false), fakeIo());
    expect(result).toEqual({ code: 0, out: PROVIDERS_TEXT, err: "" });
  });

  test("JSON lists the same providers in the same order", async () => {
    const result = await run(providers, jsonArgs(true), fakeIo());
    expect(result.code).toBe(0);
    const listed = PROVIDERS_TEXT.trimEnd()
      .split("\n")
      .map((line) => {
        // The JSON field holds only the first key variable.
        const [, name, methods, variable] = /^(\S+): ([^(]+?)(?: \((\w+)(?: or \w+)*\))?$/.exec(line)!;
        return { name, methods: methods!.split(", "), api_key_env: variable ?? null };
      });
    expect(listed).toHaveLength(15);
    expect(JSON.parse(result.out)).toEqual({ format: "yian.cli.v1", providers: listed });
  });
});

/** Return `{a: {a: ... 1}}`: `levels` records, one inside the next. */
function deepRecords(levels: number): unknown {
  let value: unknown = 1;
  for (let level = 0; level < levels; level++) value = { a: value };
  return value;
}

/** The message for a free-form value nested deeper than `limit` levels. */
function tooDeep(limit: number): string {
  return `Value nests deeper than ${limit} levels, the limit for a yian value (each record and list is a level)`;
}

describe("configErrors", () => {
  test("a valid layer has none", () => {
    expect(configErrors({ provider: "openai", model: "gpt-5.5" })).toEqual([]);
  });

  test("a provider block reports its field", () => {
    const errors = configErrors({ provider: "openai", openai: { temperature: "hot" } });
    expect(errors).toEqual([{ field: "openai.temperature", message: "Input should be a valid number" }]);
  });

  test("a credential is reported at its field, with what to do instead and never its value", () => {
    const key = "sk-pasted-key";
    for (const [field, value] of Object.entries({
      api_key: key,
      organization: key,
      project: key,
      headers: { [key]: key },
    })) {
      for (const layer of [{ [field]: value }, { provider: "openai", model: "gpt-5.5", [field]: value }]) {
        const errors = configErrors(layer);
        expect(errors).toHaveLength(1);
        expect(errors[0]!.field).toBe(field);
        expect(errors[0]!.message).toStartWith(`llm_config.${field} is `);
        expect(errors[0]!.message).toMatch(/yian connection add NAME|in the run's environment/);
        expect(JSON.stringify(errors)).not.toContain(key);
      }
    }
  });

  test("a base URL is reported at its field, with the connection it belongs to and never its value", () => {
    expect(configErrors({ provider: "azure", base_url: "https://sk-pasted.example/v1" })).toEqual([
      {
        field: "base_url",
        message: "`base_url` was removed: an endpoint belongs to its connection (`yian connection add NAME --endpoint URL`)",
      },
    ]);
  });

  test("an extra top-level key is reported without its name", () => {
    const errors = configErrors({ provider: "openai", "sk-pasted-key": 1 });
    expect(errors).toEqual([{ field: null, message: EXTRA_FIELD }]);
    expect(EXTRA_FIELD).not.toContain("sk-pasted-key");
    expect(EXTRA_FIELD).toBe(`llm_config has an extra field; the fields are ${[...LLM_CONFIG_KEYS].sort().join(", ")}`);
  });

  test("an unknown key in a provider block is reported at its object, without its name", () => {
    expect(configErrors({ provider: "openai", openai: { "sk-pasted-key": 1, "sk-other-key": 2 } })).toEqual([
      { field: "openai", message: UNKNOWN_OPENAI_FIELD },
    ]);
    expect(configErrors({ provider: "openai", openai: { reasoning: { effort: "low", "sk-pasted-key": 1 } } })).toEqual([
      {
        field: "openai",
        message:
          "`openai.reasoning` has a field that is not a supported field of the OpenAI Responses API request; " +
          "allowed: context, effort, mode, summary",
      },
    ]);
    expect(configErrors({ provider: "google", google: { safetySettings: [{ "sk-pasted-key": 1 }] } })).toEqual([
      {
        field: "google",
        message:
          "`google.safetySettings[0]` has a field that is not a supported field of the Gemini generateContent " +
          "request; allowed: category, threshold",
      },
    ]);
  });

  test("a reserved key in a provider block is still named, beside an unnamed unknown key", () => {
    expect(configErrors({ provider: "openai", openai: { tools: [], "sk-pasted-key": 1 } })).toEqual([
      { field: "openai", message: `\`openai.tools\` is built by yian (tools); remove it; ${UNKNOWN_OPENAI_FIELD}` },
    ]);
  });

  test("a bad entry of a mapping field is reported at the field, without its key", () => {
    const metadata = { "sk-pasted-key": 1n, "sk-other-key": 2n, ["sk-" + "k".repeat(70)]: "v".repeat(600) };
    expect(configErrors({ provider: "openai", openai: { metadata } })).toEqual([
      { field: "openai.metadata", message: "an entry's value: Input should be a valid string" },
      { field: "openai.metadata", message: "an entry's key: String should have at most 64 characters" },
      { field: "openai.metadata", message: "an entry's value: String should have at most 512 characters" },
    ]);
    expect(configErrors({ provider: "azure", azure: { logit_bias: { "sk-pasted-key": 500n } } })).toEqual([
      { field: "azure.logit_bias", message: "an entry's key: String should match pattern '^[0-9]+$'" },
      { field: "azure.logit_bias", message: "an entry's value: Input should be less than or equal to 100" },
    ]);
  });

  test("no error names a key of a mapping field in any provider block", () => {
    const key = "sk-pasted-key";
    const entries: Record<string, unknown>[] = [
      { [key]: 1n },
      { [key]: 1.5 },
      { [key]: "x" },
      { [key]: "v".repeat(600) },
      { [key]: 500n },
      { [key]: true },
      { [key]: [] },
      { [key]: [Infinity] },
      { [key]: { [key]: Infinity } },
      { [key + "k".repeat(70)]: "v" },
    ];
    const blocks = new Set<string>();
    let refused = 0;
    for (const [block, schema] of Object.entries(PROVIDER_BLOCKS)) {
      for (const entry of entries) {
        for (const value of objectsHolding(schema, entry)) {
          const errors = configErrors({ provider: "openai", [block]: value });
          expect(JSON.stringify(errors)).not.toContain(key);
          blocks.add(block);
          if (errors.length > 0) refused += 1;
        }
      }
    }
    expect([...blocks].sort()).toEqual(["azure", "openai", "openrouter", "vllm"]);
    expect(refused).toBeGreaterThan(entries.length);
  });

  test("identical errors are listed once", () => {
    expect(configErrors({ provider: "openai", a: 1, b: 2 })).toEqual([{ field: null, message: EXTRA_FIELD }]);
  });

  test("config messages carry no \"Value error, \" prefix", () => {
    const errors = configErrors({ provider: "openai", openai: { tools: [] } });
    expect(errors).toHaveLength(1);
    expect(errors[0]!.field).toBe("openai");
    expect(errors[0]!.message).toStartWith("`openai.tools` is built by yian");
    expect(errors.some((error) => error.message.startsWith("Value error, "))).toBe(false);
  });

  test("a block on a model routed to the Responses API is reported at the block", () => {
    expect(configErrors({ provider: "deepseek", model: "gpt-5-pro", deepseek: { temperature: 1 } })).toEqual([
      { field: "deepseek", message: responsesBlock("deepseek") },
    ]);
    expect(configErrors({ provider: "azure", model: "my-codex", azure: { temperature: 1 } })).toEqual([
      { field: "azure", message: responsesBlock("azure") },
    ]);
  });

  test.each<[string, Record<string, unknown>]>([
    ["no model, which another layer may set", { provider: "deepseek", deepseek: { temperature: 1 } }],
    ["a block of only nulls", { provider: "deepseek", model: "gpt-5-pro", deepseek: { temperature: null } }],
    [
      "openai, whose block follows the model's API",
      { provider: "openai", model: "gpt-5-pro", openai: { temperature: 1 } },
    ],
    ["a Chat Completions model", { provider: "deepseek", model: "deepseek-chat", deepseek: { temperature: 1 } }],
  ])("a provider block passes with %s", (_, layer) => {
    expect(configErrors(layer)).toEqual([]);
  });

  test("the layer given is not changed", () => {
    const layer = { provider: "openai", openai: { temperature: 1 } };
    configErrors(layer);
    expect(layer).toEqual({ provider: "openai", openai: { temperature: 1 } });
  });

  test.each([
    ["vllm", "chat_template_kwargs"],
    ["openrouter", "provider"],
  ])("a free-form %s.%s nested too deeply is one error at the field, at any depth", (provider, key) => {
    const limit = current().maxValueNesting;
    const field = `${provider}.${key}`;
    expect(configErrors({ provider, model: "m1", [provider]: { [key]: { a: deepRecords(limit - 1) } } })).toEqual([]);
    for (const levels of [limit, 50_000]) {
      expect(configErrors({ provider, model: "m1", [provider]: { [key]: { a: deepRecords(levels) } } })).toEqual([
        { field, message: tooDeep(limit) },
      ]);
    }
  });

  test("many errors are listed in linear time, each once and in order", () => {
    const count = 100_000;
    const ids = Array.from({ length: count }, (_, i) => `s${i}`);
    const started = performance.now();
    const errors = configErrors({ provider: "vllm", model: "m", vllm: { stop_token_ids: ids }, a: 1, b: 2 });
    expect(performance.now() - started).toBeLessThan(3_000);
    expect(errors).toHaveLength(count + 1);
    expect(errors[0]).toEqual({ field: "vllm.stop_token_ids.0", message: "Input should be a valid integer" });
    expect(errors[count - 1]!.field).toBe(`vllm.stop_token_ids.${count - 1}`);
    expect(errors[count]).toEqual({ field: null, message: EXTRA_FIELD });
  });
});

describe("configCheck", () => {
  const notObject = "Invalid value: stdin must be a JSON object (an llm_config layer)";

  test.each([
    ["not JSON", "provider: openai"],
    ["a list", "[1]"],
    ["NaN", "NaN"],
    ["a BOM before the object", "\uFEFF{}"],
    ["an object with a repeated key", '{"provider": "openai", "provider": "xai"}'],
    ["bytes that aren't UTF-8", new Uint8Array([0x7b, 0xff, 0x7d])],
  ])("refuses stdin that is %s", async (_, stdin) => {
    const io = fakeIo({ stdin });
    await expect(configCheck(jsonArgs(true), io.io)).rejects.toThrow(new UsageError(notObject));
    expect(io.out()).toBe("");
  });

  test("text prints ok for a valid layer", async () => {
    const io = fakeIo({ stdin: '{"provider": "openai", "model": "gpt-5.5"}' });
    expect(await run(configCheck, jsonArgs(false), io)).toEqual({ code: 0, out: "ok\n", err: "" });
  });

  test("text prints one line per error on stderr and exits 1", async () => {
    const io = fakeIo({ stdin: '{"provider": "openai", "openai": {"temperature": "hot"}, "x": 1}' });
    expect(await run(configCheck, jsonArgs(false), io)).toEqual({
      code: 1,
      out: "",
      err: `openai.temperature: Input should be a valid number\n${EXTRA_FIELD}\n`,
    });
  });

  test("an unknown key in a provider block is not printed, in text or in JSON", async () => {
    const stdin = JSON.stringify({ provider: "openai", openai: { "sk-pasted-key": 1 } });
    const text = await run(configCheck, jsonArgs(false), fakeIo({ stdin }));
    expect(text).toEqual({ code: 1, out: "", err: `openai: ${UNKNOWN_OPENAI_FIELD}\n` });
    const json = await run(configCheck, jsonArgs(true), fakeIo({ stdin }));
    expect(json.code).toBe(1);
    expect(json.out).not.toContain("sk-pasted-key");
    expect(JSON.parse(json.out)).toEqual({
      format: "yian.cli.v1",
      ok: false,
      errors: [{ field: "openai", message: UNKNOWN_OPENAI_FIELD }],
    });
  });

  test.each<[string, Record<string, unknown>, ConfigProblem]>([
    [
      "openai.metadata",
      { provider: "openai", openai: { metadata: { "sk-pasted-key": 1 } } },
      { field: "openai.metadata", message: "an entry's value: Input should be a valid string" },
    ],
    [
      "azure.logit_bias",
      { provider: "azure", azure: { logit_bias: { "sk-pasted-key": 1 } } },
      { field: "azure.logit_bias", message: "an entry's key: String should match pattern '^[0-9]+$'" },
    ],
    [
      "headers",
      { provider: "openai", headers: { "sk-pasted-key": 1 } },
      {
        field: "headers",
        message: "llm_config.headers is not accepted: save them with the key by `yian connection add NAME --header HEADER=VARIABLE`",
      },
    ],
  ])("a bad entry's key in %s is not printed, in text or in JSON", async (_, layer, problem) => {
    const stdin = JSON.stringify(layer);
    const text = await run(configCheck, jsonArgs(false), fakeIo({ stdin }));
    expect(text).toEqual({ code: 1, out: "", err: `${problem.field}: ${problem.message}\n` });
    const json = await run(configCheck, jsonArgs(true), fakeIo({ stdin }));
    expect(json.code).toBe(1);
    expect(json.out).not.toContain("sk-pasted-key");
    expect(JSON.parse(json.out)).toEqual({ format: "yian.cli.v1", ok: false, errors: [problem] });
  });

  test("a mapping key holding control characters is not printed, on a terminal or piped", async () => {
    const key = "\u001b]0;PWNEDTITLE\u0007\u001b[2J\u001b[41mXX";
    const stdin = JSON.stringify({ provider: "openai", openai: { metadata: { [key]: 1 } } });
    const err = "openai.metadata: an entry's value: Input should be a valid string\n";
    expect(await run(configCheck, jsonArgs(false), fakeIo({ stdin, outTty: true }))).toEqual({ code: 1, out: "", err });
    expect(await run(configCheck, jsonArgs(false), fakeIo({ stdin }))).toEqual({ code: 1, out: "", err });
  });

  test("text writes every error line at once", async () => {
    const io = fakeIo({ stdin: '{"provider": "openai", "openai": {"temperature": "hot"}, "x": 1}' });
    const result = await run(configCheck, jsonArgs(false), io);
    expect(result.err).toBe(`openai.temperature: Input should be a valid number\n${EXTRA_FIELD}\n`);
    expect(io.errWrites()).toBe(1);
  });

  test("text names the block a Responses API model can't take, not the model, and exits 1", async () => {
    const io = fakeIo({ stdin: '{"provider": "deepseek", "model": "gpt-5-pro", "deepseek": {"temperature": 1}}' });
    expect(await run(configCheck, jsonArgs(false), io)).toEqual({
      code: 1,
      out: "",
      err:
        "deepseek: The 'deepseek' block mirrors the Chat Completions request, but the layer's model is routed " +
        "to the Responses API by its name; remove the block, or set api: chat if the model is served through " +
        "Chat Completions.\n",
    });
  });

  test("a layer nested far past the stack's depth gets the located error", async () => {
    const levels = 40_000;
    const deep = `${'{"a":'.repeat(levels)}1${"}".repeat(levels)}`;
    const stdin = `{"provider":"vllm","model":"m1","vllm":{"chat_template_kwargs":${deep}}}`;
    const result = await run(configCheck, jsonArgs(true), fakeIo({ stdin }));
    expect(result.code).toBe(1);
    expect(JSON.parse(result.out)).toEqual({
      format: "yian.cli.v1",
      ok: false,
      errors: [{ field: "vllm.chat_template_kwargs", message: tooDeep(current().maxValueNesting) }],
    });
  });

  test("JSON prints ok and the errors", async () => {
    const valid = await run(configCheck, jsonArgs(true), fakeIo({ stdin: '{"provider": "openai"}' }));
    expect(valid.code).toBe(0);
    expect(JSON.parse(valid.out)).toEqual({ format: "yian.cli.v1", ok: true, errors: [] });
    const invalid = await run(configCheck, jsonArgs(true), fakeIo({ stdin: '{"project": "p"}' }));
    expect(invalid.code).toBe(1);
    expect(JSON.parse(invalid.out)).toEqual({
      format: "yian.cli.v1",
      ok: false,
      errors: [
        {
          field: "project",
          message: "llm_config.project is not accepted: save it with the key by `yian connection add NAME --project ID`",
        },
      ],
    });
  });
});

/** Each object of `schema` that holds `entry` in one of its mapping fields, at any depth. */
function objectsHolding(schema: ObjectSchema, entry: Record<string, unknown>): Record<string, unknown>[] {
  return Object.entries(schema.fields).flatMap(([name, field]) =>
    holding(field, entry).map((value) => ({ [name]: value })),
  );
}

/** Each value of `field` that holds `entry` in a mapping, at any depth. */
function holding(field: Field, entry: Record<string, unknown>): unknown[] {
  switch (field.kind) {
    case "map":
      return [entry];
    case "object":
      return objectsHolding(field.schema, entry);
    case "list":
      return holding(field.item, entry).map((item) => [item]);
    case "union":
      return field.members.flatMap((member) => holding(member, entry));
    case "tagged":
      return Object.entries(field.variants).flatMap(([type, variant]) =>
        objectsHolding(variant, entry).map((value) => ({ ...value, type })),
      );
    default:
      return [];
  }
}

/** The error config check gives for an unknown key in the `openai` block. */
const UNKNOWN_OPENAI_FIELD =
  "`openai` has a field that is not a supported field of the OpenAI Responses API request; allowed: " +
  Object.keys(OpenAIResponsesBlock.fields).sort().join(", ");

/** The error config check gives for `provider`'s block on a model routed to the Responses API. */
function responsesBlock(provider: string): string {
  return (
    `The '${provider}' block mirrors the Chat Completions request, but the layer's model is routed to the ` +
    "Responses API by its name; remove the block, or set api: chat if the model is served through Chat Completions."
  );
}

/** A fake `listModels` answering with `answer` (a list, `null`, or an error to throw) and recording each call. */
function fakeListModels(answer: readonly string[] | null | Error = ["m-b", "m-a"]) {
  const calls: { provider: unknown; options: Record<string, unknown> }[] = [];
  const listModels = (async (provider: unknown, options: Record<string, unknown> = {}) => {
    calls.push({ provider, options });
    if (answer instanceof Error) throw answer;
    return answer;
  }) as NonNullable<AuthDeps["listModels"]>;
  return { listModels, calls };
}

describe("models usage", () => {
  test("refuses stdin that is not text", async () => {
    const fake = fakeListModels();
    const io = fakeIo({ stdin: new Uint8Array([0xff, 0xfe]) });
    const result = await run(models, modelsArgs({ provider: "openrouter", json: true }), io, fake);
    expect(result.code).toBe(2);
    expect(result.out).toBe("");
    expect(result.err).toContain("Invalid value: stdin must be the API key as text");
    expect(fake.calls).toEqual([]);
  });

  const exactlyOne = "Invalid value: Give exactly one of --connection and --provider";
  const timeout = "Invalid value: --timeout must be a finite number of seconds above 0";
  test.each<[string, Record<string, OptionValue>, string]>([
    ["neither source", {}, exactlyOne],
    ["both sources", { connection: "work", provider: "openai" }, exactlyOne],
    ["--base-url with --connection", { connection: "work", "base-url": "https://gateway.example/v1" }, "Invalid value: --base-url applies only to --provider"],
    ["an unsupported provider", { provider: "nope" }, `Invalid value: Unsupported provider; choose one of: ${SUPPORTED_LLM_PROVIDERS.join(", ")}`],
    ["--timeout 0", { provider: "openrouter", timeout: 0 }, timeout],
    ["--timeout=-1", { provider: "openrouter", timeout: -1 }, timeout],
    ["--timeout inf", { provider: "openrouter", timeout: Infinity }, timeout],
    ["--timeout nan", { provider: "openrouter", timeout: NaN }, timeout],
  ])("refuses %s", async (_, options, message) => {
    const fake = fakeListModels();
    let built = false;
    const deps: AuthDeps = {
      listModels: fake.listModels,
      openAIAuth: () => {
        built = true;
        throw new Error("built a service");
      },
    };
    const io = fakeIo({ stdin: "k" });
    await expect(models(modelsArgs({ json: true, ...options }), io.io, deps)).rejects.toThrow(new UsageError(message));
    expect(io.out()).toBe("");
    expect(fake.calls).toEqual([]);
    expect(built).toBe(false);
  });
});

describe("models --provider", () => {
  const OPENROUTER = "https://openrouter.ai/api/v1";

  test("sends the stripped stdin key, the lowercased provider and the default timeout", async () => {
    const fake = fakeListModels();
    const result = await run(models, modelsArgs({ provider: "OpenRouter", json: true }), fakeIo({ stdin: " k\n" }), fake);
    expect(result.code).toBe(0);
    expect(JSON.parse(result.out)).toEqual({ format: "yian.cli.v1", models: ["m-b", "m-a"] });
    expect(fake.calls).toEqual([{ provider: "openrouter", options: { apiKey: "k", baseUrl: OPENROUTER, timeout: 8 } }]);
  });

  test("YIAN_MODEL_LIST_TIMEOUT_SECONDS sets the default timeout", async () => {
    const fake = fakeListModels();
    const env = (name: string) => (name === "YIAN_MODEL_LIST_TIMEOUT_SECONDS" ? "20" : undefined);
    const args = modelsArgs({ provider: "openrouter", json: true });
    const result = await withEnv(env, () => run(models, args, fakeIo({ stdin: "k" }), fake));
    expect(result.code).toBe(0);
    expect(fake.calls).toEqual([{ provider: "openrouter", options: { apiKey: "k", baseUrl: OPENROUTER, timeout: 20 } }]);
  });

  test.each<[string, { stdin?: string; isTTY?: boolean }]>([
    ["empty stdin", { stdin: "" }],
    ["blank stdin", { stdin: " \n" }],
    ["a terminal, which isn't read", { stdin: "k", isTTY: true }],
  ])("%s sends no key", async (_, stdin) => {
    const fake = fakeListModels();
    await run(models, modelsArgs({ provider: "ollama" }), fakeIo(stdin), fake);
    expect(fake.calls[0]!.options["apiKey"]).toBeNull();
  });

  test("passes --timeout and --base-url through", async () => {
    const fake = fakeListModels();
    const args = modelsArgs({ provider: "openrouter", "base-url": "https://gateway.example/api/v1", timeout: 0.5 });
    await run(models, args, fakeIo({ stdin: "k" }), fake);
    expect(fake.calls[0]!.options).toEqual({ apiKey: "k", baseUrl: "https://gateway.example/api/v1", timeout: 0.5 });
  });

  /** A `listModels` over a fake transport that records each request's URL and `Authorization`, and lists `gateway-model`. */
  function recordedListing() {
    const urls: string[] = [];
    const authorizations: (string | undefined)[] = [];
    const listing: AuthDeps["listModels"] = (provider, options) =>
      listModels(provider, {
        ...options,
        request: async (_method, url, { headers }) => {
          urls.push(url);
          authorizations.push(headers?.["Authorization"]);
          return new HttpResponse(200, { data: [{ id: "gateway-model" }] });
        },
      });
    return { urls, authorizations, listing };
  }

  test("text writes every listed id at once, one per line", async () => {
    const fake = fakeListModels(["m-c", "m-a", "m-b"]);
    const io = fakeIo({ stdin: "k" });
    const result = await run(models, modelsArgs({ provider: "openrouter" }), io, fake);
    expect(result).toEqual({ code: 0, out: "m-c\nm-a\nm-b\n", err: "" });
    expect(io.outWrites()).toBe(1);
  });

  test("text writes nothing for an empty listing", async () => {
    const io = fakeIo({ stdin: "k" });
    const result = await run(models, modelsArgs({ provider: "openrouter" }), io, fakeListModels([]));
    expect(result).toEqual({ code: 0, out: "", err: "" });
    expect(io.outWrites()).toBe(0);
  });

  test("--timeout past the safe milliseconds lists", async () => {
    const listing: AuthDeps["listModels"] = (provider, options) =>
      listModels(provider, {
        ...options,
        request: async (_method, _url, { timeoutMs }) => {
          // The real transport's sleep refuses a non-finite timeout the same way.
          if (!Number.isFinite(timeoutMs)) throw new RangeError(`sleep needs a finite number of milliseconds, got ${timeoutMs}`);
          return new HttpResponse(200, { data: [{ id: "gpt-a" }] });
        },
      });
    const io = fakeIo({ stdin: "k" });
    const result = await run(models, modelsArgs({ provider: "openai", timeout: 1e308 }), io, { listModels: listing });
    expect(result).toEqual({ code: 0, out: "gpt-a\n", err: "" });
  });

  const GATEWAY = "https://gateway.example.com/v1";
  const KEYED = { stdin: "private-key" };

  test.each<[string, string, Record<string, string>, { stdin?: string }, string]>([
    ["openai", "OPENAI_BASE_URL", { OPENAI_BASE_URL: GATEWAY }, KEYED, `${GATEWAY}/models`],
    ["anthropic", "ANTHROPIC_BASE_URL", { ANTHROPIC_BASE_URL: GATEWAY }, KEYED, `${GATEWAY}/v1/models?limit=1000`],
    ["google", "GOOGLE_GEMINI_BASE_URL", { GOOGLE_GEMINI_BASE_URL: GATEWAY }, KEYED, `${GATEWAY}/v1beta/models?pageSize=1000`],
    ["vllm", "VLLM_BASE_URL", { VLLM_BASE_URL: GATEWAY }, KEYED, `${GATEWAY}/models`],
    ["vllm", "VLLM_BASE_URL without a key", { VLLM_BASE_URL: "http://lan-box:8000/v1" }, {}, "http://lan-box:8000/v1/models"],
    ["ollama", "OLLAMA_BASE_URL", { OLLAMA_BASE_URL: "https://me:pw@box.example" }, KEYED, "https://box.example/api/tags"],
    ["anthropic", "no other's variable", { OPENAI_BASE_URL: GATEWAY }, KEYED, "https://api.anthropic.com/v1/models?limit=1000"],
    ["openrouter", "its built-in host without a key", { OPENAI_BASE_URL: GATEWAY }, {}, `${OPENROUTER}/models`],
  ])("%s lists where a run's calls go: %s", async (provider, _, env, stdin, url) => {
    const recorded = recordedListing();
    const result = await run(models, modelsArgs({ provider }), fakeIo({ ...stdin, env }), { listModels: recorded.listing });
    expect(recorded.urls).toEqual([url]);
    expect(result.out + result.err).not.toContain("private-");
  });

  test("ollama lists with the user name and password in its variable, never the key", async () => {
    const recorded = recordedListing();
    const io = fakeIo({ ...KEYED, env: { OLLAMA_BASE_URL: "https://me:pw@box.example" } });
    await run(models, modelsArgs({ provider: "ollama" }), io, { listModels: recorded.listing });
    expect(recorded.authorizations).toEqual([`Basic ${btoa("me:pw")}`]);
  });

  test.each([
    ["openai", "OPENAI_BASE_URL", "http://gateway.example.com/v1"],
    ["anthropic", "ANTHROPIC_BASE_URL", "http://gateway.example.com/v1"],
    ["vllm", "VLLM_BASE_URL", "http://lan-box:8000/v1"],
    ["ollama", "OLLAMA_BASE_URL", "http://me:private-pw@box.example"],
  ])("%s's listing fails without a request when %s can't take the key, naming it", async (provider, variable, url) => {
    const recorded = recordedListing();
    const io = fakeIo({ stdin: "private-key", env: { [variable]: url } });
    const result = await run(models, modelsArgs({ provider, json: true }), io, { listModels: recorded.listing });
    expect(result.code).toBe(1);
    expect(JSON.parse(result.out).error).toEqual({
      code: "models.failed",
      message: expect.stringContaining(`Couldn't list the ${provider} models: ${variable} `),
      status: null,
    });
    expect(result.out + result.err).not.toContain("private-");
    expect(recorded.urls).toEqual([]);
  });

  test("--base-url wins over the provider's variable, even one that can't be used", async () => {
    const fake = fakeListModels();
    const env = { OPENAI_BASE_URL: "http://gateway.example.com/v1" };
    const explicit = modelsArgs({ provider: "openai", "base-url": "https://other.example/v1" });
    expect((await run(models, explicit, fakeIo({ stdin: "k", env }), fake)).code).toBe(0);
    expect(fake.calls.map((call) => call.options["baseUrl"])).toEqual(["https://other.example/v1"]);
  });

  test.each<[string, string, bigint | null]>([
    ["HTTP 403", "models.failed", 403n],
    ["timed out", "models.timeout", null],
    ["can't reach host", "models.failed", null],
  ])("a listing failing with %s is %s", async (reason, code, status) => {
    // As `listModels` throws them: an HTTP refusal carries its status, a timeout its flag.
    const failure = new ModelListError(reason, {
      ...(status === null ? {} : { status: Number(status) }),
      timedOut: reason === "timed out",
    });
    const fake = fakeListModels(failure);
    const result = await run(models, modelsArgs({ provider: "openrouter", json: true }), fakeIo({ stdin: "k" }), fake);
    expect(result.code).toBe(1);
    const message = `Couldn't list the openrouter models: ${reason}`;
    expect(JSON.parse(result.out)).toEqual({
      format: "yian.cli.v1",
      error: { code, message, status: status === null ? null : Number(status) },
    });
    const text = await run(models, modelsArgs({ provider: "openrouter" }), fakeIo({ stdin: "k" }), fake);
    expect(text).toEqual({ code: 1, out: "", err: `${message}\n` });
  });

  test("a listing's timeout is known by its flag, not its message", async () => {
    const fake = fakeListModels(new ModelListError("deadline passed", { timedOut: true }));
    const result = await run(models, modelsArgs({ provider: "openrouter", json: true }), fakeIo({ stdin: "k" }), fake);
    expect(JSON.parse(result.out).error.code).toBe("models.timeout");
  });

  test("the JSON status is an int", async () => {
    const fake = fakeListModels(new ModelListError("HTTP 403", { status: 403 }));
    const result = await run(models, modelsArgs({ provider: "openrouter", json: true }), fakeIo({ stdin: "k" }), fake);
    expect(result.out).toContain('"status":403}');
  });

  test("azure has no listing", async () => {
    const fake = fakeListModels(null);
    const json = await run(models, modelsArgs({ provider: "azure", json: true }), fakeIo({ stdin: "k" }), fake);
    expect(json.code).toBe(0);
    expect(JSON.parse(json.out)).toEqual({ format: "yian.cli.v1", models: null });
    const text = await run(models, modelsArgs({ provider: "azure" }), fakeIo({ stdin: "k" }), fake);
    expect(text).toEqual({ code: 0, out: "", err: "azure has no model listing\n" });
  });

  test("text prints one id per line", async () => {
    const fake = fakeListModels(["m-a", "m-b"]);
    const result = await run(models, modelsArgs({ provider: "openrouter" }), fakeIo({ stdin: "k" }), fake);
    expect(result).toEqual({ code: 0, out: "m-a\nm-b\n", err: "" });
  });
});

describe("models --provider with escape sequences in the provider's text", () => {
  const raw = "m\x1b]52;c;aGk=\x07-a\x1b[2J";

  test("a model id is stripped on a TTY stdout and kept exactly when piped", async () => {
    const fake = fakeListModels([raw]);
    const tty = await run(models, modelsArgs({ provider: "openrouter" }), fakeIo({ stdin: "k", outTty: true }), fake);
    expect(tty).toEqual({ code: 0, out: "m-a\n", err: "" });
    const piped = await run(models, modelsArgs({ provider: "openrouter" }), fakeIo({ stdin: "k" }), fake);
    expect(piped).toEqual({ code: 0, out: `${raw}\n`, err: "" });
  });

  test("a listing failure is stripped on a TTY stderr and kept exactly when piped", async () => {
    const fake = fakeListModels(new ModelListError(`HTTP 400: ${raw}`, { status: 400 }));
    const args = modelsArgs({ provider: "openrouter" });
    const tty = await run(models, args, fakeIo({ stdin: "k", outTty: true }), fake);
    expect(tty.err).toBe("Couldn't list the openrouter models: HTTP 400: m-a\n");
    const piped = await run(models, args, fakeIo({ stdin: "k" }), fake);
    expect(piped.err).toBe(`Couldn't list the openrouter models: HTTP 400: ${raw}\n`);
  });
});

describe("models --connection", () => {
  const FAR = 4102444800;

  /** OAuth credentials for `account-1` with `accessToken`, expiring at `expiresAt` (epoch seconds). */
  function oauth(accessToken: string, expiresAt = FAR) {
    return new OAuthCredentials({ accessToken, refreshToken: `${accessToken}-refresh`, expiresAt, accountId: "account-1" });
  }

  /**
   * A fake `openAIAuth` factory whose services list with `list` and refresh with `refresh`, by default to
   * a fresh `new-access` token, recording both calls.
   */
  function fakeServices(
    list: (credentials: OAuthCredentials, signal?: AbortSignal) => Promise<readonly string[]>,
    refresh: () => Promise<OAuthCredentials> = async () => oauth("new-access"),
  ) {
    const calls: string[] = [];
    const never = async () => {
      throw new Error("yian models never signs in");
    };
    const openAIAuth: AuthDeps["openAIAuth"] = ({ signal }) => ({
      deviceLogin: never,
      browserLogin: never,
      apiModels: never,
      refresh: async (old: OAuthCredentials) => {
        calls.push(`refresh ${old.accessToken}`);
        return refresh();
      },
      subscriptionModels: async (credentials: OAuthCredentials) => {
        calls.push(`list ${credentials.accessToken}`);
        return list(credentials, signal);
      },
    });
    return { openAIAuth, calls };
  }

  /** A store whose connection `work` is an openai subscription with `credentials`, and `me` its provider's default. */
  async function subscribed(credentials = oauth("old-access")) {
    const store = new ConnectionStore(join(tmp, "auth.json"));
    await store.add("me", { provider: "openai", credentials: new ApiKeyCredentials("private-me"), model: "gpt-a" });
    await store.add("work", { provider: "openai", credentials, model: "gpt-a" });
    return store;
  }

  /** Run `yian models --connection name` with `options`, on the store at `tmp` the environment names. */
  function list(name: string, deps: AuthDeps, options: Record<string, OptionValue> = {}) {
    const io = fakeIo({ env: { YIAN_AUTH_FILE: join(tmp, "auth.json"), OPENAI_API_KEY: "private-env" }, stdin: "unread" });
    return run(models, modelsArgs({ connection: name, ...options }), io, deps);
  }

  test("lists a subscription's models in its order, one per line or as one document", async () => {
    await subscribed();
    const signals = new EventEmitter();
    const fake = { ...fakeServices(async () => ["gpt-b", "gpt-a"]), signals };
    expect(await list("work", fake)).toEqual({ code: 0, out: "gpt-b\ngpt-a\n", err: "" });
    // Its listeners, which take every signal, go with it.
    expect(signals.eventNames()).toEqual([]);
    expect(fake.calls).toEqual(["list old-access"]);
    const { code, out } = await list("work", fake, { json: true });
    expect([code, JSON.parse(out)]).toEqual([0, { format: "yian.cli.v1", models: ["gpt-b", "gpt-a"] }]);
  });

  test("lists what a key is offered at the connection's own endpoint, and says when there is no listing", async () => {
    const store = await subscribed();
    const endpoint = "https://eu.example/v1";
    await store.add("eu", { provider: "openai", credentials: new ApiKeyCredentials("private-eu"), model: "m", endpoint });
    const fake = fakeListModels();
    expect(await list("eu", fake, { timeout: 3 })).toEqual({ code: 0, out: "m-b\nm-a\n", err: "" });
    expect(fake.calls).toMatchObject([
      { provider: "openai", options: { apiKey: "private-eu", baseUrl: endpoint, timeout: 3 } },
    ]);
    const azure = "https://r.openai.azure.com/";
    await store.add("az", { provider: "azure", credentials: new ApiKeyCredentials("private-az"), model: "dep", endpoint: azure });
    expect(await list("az", fake)).toEqual({ code: 0, out: "", err: "azure has no model listing\n" });
    expect(JSON.parse((await list("az", fake, { json: true })).out).models).toBeNull();
    expect(fake.calls).toHaveLength(1);
  });

  test.each<[string, string, number | null, Error]>([
    ["a subscription's", "models.failed", 401, new AuthError("OpenAI authentication request failed (HTTP 401)", { status: 401 })],
    ["a subscription's", "models.failed", null, new AuthError("OpenAI returned an invalid model catalog")],
    ["a key's", "models.failed", 403, new ModelListError("HTTP 403", { status: 403 })],
    ["a key's", "models.timeout", null, new ModelListError("timed out", { timedOut: true })],
  ])("%s refused listing is %s, with status %p", async (which, code, status, refusal) => {
    await subscribed();
    const deps = which === "a key's" ? fakeListModels(refusal) : fakeServices(async () => Promise.reject(refusal));
    const result = await list(which === "a key's" ? "me" : "work", deps, { json: true });
    const message = `Couldn't list the connection's models: ${refusal.message}`;
    expect([result.code, JSON.parse(result.out).error]).toEqual([1, { code, message, status }]);
    expect((await list(which === "a key's" ? "me" : "work", deps)).err).toBe(`${message}\n`);
  });

  test("a name that isn't saved lists nothing, and a pasted key isn't shown", async () => {
    const fake = { ...fakeServices(async () => ["gpt-a"]), listModels: fakeListModels().listModels };
    const { code, out } = await list("gone", fake, { json: true });
    expect([code, JSON.parse(out).error]).toEqual([
      1,
      {
        code: "models.failed",
        message: "Couldn't list the connection's models: There is no connection 'gone'; run `yian connection list` to list them",
        status: null,
      },
    ]);
    const pasted = await list("sk-Pasted-SECRET", fake);
    expect([pasted.code, pasted.out, pasted.err]).toEqual([1, "", expect.not.stringContaining("SECRET")]);
    expect((await list("env:OPENAI_API_KEY", fake)).code).toBe(1);
    expect(fake.calls).toEqual([]);
    expect(readdirSync(tmp)).toEqual([]);
  });

  test("a token refreshed past --timeout is saved, though the listing fails", async () => {
    const store = await subscribed(oauth("old-access", 1));
    // It answers long after the deadline, when the server has replaced the old token.
    const late = async () => {
      await new Promise((resolve) => setTimeout(resolve, 150));
      return oauth("new-access");
    };
    const fake = fakeServices(async () => ["gpt-a"], late);
    const { code, out } = await list("work", fake, { json: true, timeout: 0.02 });
    expect([code, JSON.parse(out).error]).toEqual([
      1,
      { code: "models.timeout", message: "Couldn't list the connection's models: timed out", status: null },
    ]);
    expect(((await savedSecret(store, "work")) as OAuthCredentials).accessToken).toBe("new-access");
  });

  test.each(["SIGINT", "SIGTERM", "SIGHUP"])("%s during a refresh exits 130 once the new token is saved", async (name) => {
    const store = await subscribed(oauth("old-access", 1));
    const signals = new EventEmitter();
    const fake = fakeServices(
      async () => ["gpt-a"],
      async () => {
        signals.emit(name);
        await new Promise((resolve) => setTimeout(resolve, 20));
        return oauth("new-access");
      },
    );
    expect(await list("work", { ...fake, signals }, { json: true })).toEqual({ code: 130, out: "", err: "" });
    expect(fake.calls).toEqual(["refresh old-access"]);
    expect(((await savedSecret(store, "work")) as OAuthCredentials).accessToken).toBe("new-access");
    expect(signals.eventNames()).toEqual([]);
  });
});

/** The words of `yian connection add provider` with `options`, each option's value by its name. */
function addWords(provider: string, options: Record<string, OptionValue> = {}): string[] {
  const words = Object.entries(options).flatMap(([name, value]) =>
    value === true ? [`--${name}`] : [value].flat().flatMap((each) => [`--${name}`, String(each)]),
  );
  return ["add", provider, ...words];
}

/**
 * A fake OpenAI authentication service recording each call, and the key,
 * headers and settings each API-key listing is sent. Its browser login opens a fixed URL. Its
 * factory records the options it is given in `built`.
 */
function fakeService() {
  const calls: string[] = [];
  const built: Parameters<NonNullable<AuthDeps["openAIAuth"]>>[0][] = [];
  const settings: Record<string, unknown>[] = [];
  const credentials = () =>
    new OAuthCredentials({
      accessToken: "private-access",
      refreshToken: "private-refresh",
      expiresAt: 9999999999,
      accountId: "test-account",
    });
  const service = {
    deviceLogin: async (display: (url: string, code: string) => void | Promise<void>) => {
      calls.push("device");
      await display("https://example.invalid/device", "TEST-CODE");
      return credentials();
    },
    browserLogin: async (openUrl: (url: string) => void | Promise<void>) => {
      calls.push("browser");
      await openUrl("https://example.invalid/authorize");
      return credentials();
    },
    refresh: async (old: OAuthCredentials) => {
      calls.push("refresh");
      return old;
    },
    subscriptionModels: async () => {
      calls.push("subscription_models");
      return ["gpt-test", "gpt-other"];
    },
    apiModels: async (
      sent: ApiKeyCredentials,
      options: { organization?: unknown; project?: unknown } = {},
    ): Promise<readonly string[]> => {
      calls.push("api_models");
      settings.push({ apiKey: sent.apiKey, headers: sent.headers, ...options });
      return ["embedding-test", "gpt-test", "gpt-other"];
    },
  };
  const openAIAuth: NonNullable<AuthDeps["openAIAuth"]> = (options) => {
    built.push(options);
    return service;
  };
  return { calls, settings, built, service, openAIAuth };
}

/**
 * A store path in `YIAN_AUTH_FILE`, `OPENAI_API_KEY=private-key`, the suite's environment
 * defaults, and a fake service. The store's
 * directory is private (`storeOpen`, the default), or 0755, so any store read fails with
 * "Credential storage folder <dir> must be private to its owner". The browser opener records each URL in
 * `opened`.
 */
function setupAuth({ storeOpen = true }: { storeOpen?: boolean } = {}) {
  const directory = join(tmp, "auth");
  const mode = storeOpen ? 0o700 : 0o755;
  mkdirSync(directory, { mode });
  chmodSync(directory, mode);
  const path = join(directory, "auth.json");
  const env: Record<string, string> = {
    YIAN_AUTH_FILE: path,
    OPENAI_API_KEY: "private-key",
  };
  const service = fakeService();
  // Recorded, so no test opens a real browser.
  const opened: string[] = [];
  const deps: AuthDeps = { openAIAuth: service.openAIAuth, openUrl: (url) => void opened.push(url) };
  return { path, store: new ConnectionStore(path), env, service, deps, opened };
}

/** The message of the `RangeError` `check` throws. */
function rangeMessage(check: () => unknown): string {
  try {
    check();
  } catch (error) {
    if (error instanceof RangeError) return error.message;
  }
  throw new Error("no RangeError");
}

describe("connection add's settings", () => {
  const refused = (name: string, reason: string) => `Invalid --header: header ${name} is refused: ${reason}`;
  const env = { GW_TOKEN: "private-gw", EMPTY_TOKEN: "", BAD_TOKEN: " private-bad", ANTHROPIC_API_KEY: "private-key" };

  // On a store any read of which fails, so each is refused before the store is read.
  test.each<[string, Record<string, OptionValue>, string]>([
    [
      "openai",
      { method: "api_key", organization: "org 1" },
      `Invalid --organization: ${rangeMessage(() => validateOrganization("org 1", "organization"))}`,
    ],
    ["anthropic", { header: ["Authorization=GW_TOKEN"] }, refused("Authorization", REFUSED_HEADER_NAMES["authorization"]!)],
    ["anthropic", { header: ["Content-Type=GW_TOKEN"] }, refused("Content-Type", REFUSED_HEADER_NAMES["content-type"]!)],
    ["openai", { header: ["OpenAI-Project=GW_TOKEN"] }, refused("OpenAI-Project", OPENAI_REFUSED_HEADER_NAMES["openai-project"]!)],
    ["anthropic", { header: ["X G=GW_TOKEN"] }, `Invalid --header: ${rangeMessage(() => validateHeaderName("X G", "anthropic"))}`],
    ["anthropic", { header: ["X-G=EMPTY_TOKEN"] }, "The environment variable given for --header is not set"],
    [
      "anthropic",
      { header: ["X-G=BAD_TOKEN"] },
      "Invalid --header: the value must be non-empty visible ASCII, with spaces or tabs only between characters",
    ],
    ["anthropic", { header: ["X-G="] }, "--header NAME=VARIABLE needs an environment variable name"],
    ["anthropic", { header: ["X-G=GW_TOKEN", "x-g=GW_TOKEN"] }, "--header gives one name more than once (names ignore case)"],
    [
      "anthropic",
      { header: ["X-G"] },
      "--header NAME reads its value from a hidden prompt, which needs a terminal; use --header NAME=VARIABLE to read it from a variable",
    ],
  ])("refused before anything is sent: %p %j", async (provider, options, message) => {
    const setup = setupAuth({ storeOpen: false });
    const io = fakeIo({ env: { ...setup.env, ...env } });
    const result = await connection(addWords(provider, { model: "m1", ...options }), io, setup.deps);
    expect(result).toEqual({ code: 1, out: "", err: `${message}\n` });
    expect(setup.service.calls).toEqual([]);
    expect(existsSync(setup.path)).toBe(false);
  });
});

/** Save an openai subscription, an anthropic key, an ollama login and an azure key with its endpoint. */
async function saveEachKind(path: string) {
  const tokens = {
    accessToken: "private-access",
    refreshToken: "private-refresh",
    expiresAt: 9999999999,
    accountId: "test-account",
  };
  await seedLogin(path, { provider: "openai", tokens, model: "gpt-test" });
  await seedLogin(path, { provider: "anthropic", key: "private-key", model: "claude-test" });
  await seedLogin(path, { provider: "ollama", model: "llama-test" });
  await seedLogin(path, {
    provider: "azure",
    key: "private-azure",
    model: "gpt-azure",
    endpoint: "https://r.openai.azure.com/",
  });
}

describe("connection add: a device sign-in as JSON lines", () => {
  const DEVICE_JSON = { login: "device", json: true };
  const CODE = {
    format: "yian.cli.v1",
    event: "code",
    user_code: "TEST-CODE",
    verification_uri: "https://example.invalid/device",
  };
  const WAITING = { format: "yian.cli.v1", event: "waiting" };

  /**
   * `setupAuth` with an emitter as the signal source and a service factory
   * recording the options each service is built with.
   */
  function deviceJson() {
    const setup = setupAuth();
    const signals = new EventEmitter();
    const service = setup.service.service;
    const built: { signal?: AbortSignal }[] = [];
    const deps: AuthDeps = {
      openAIAuth: (options) => {
        built.push(options);
        return service;
      },
      signals,
    };
    return { ...setup, service, calls: setup.service.calls, signals, built, deps };
  }

  /** Run `yian connection add openai --login device --json` with `options`; parse each stdout line. */
  async function runDevice(setup: ReturnType<typeof deviceJson>, options: Record<string, OptionValue> = {}) {
    const io = fakeIo({ env: setup.env });
    const result = await connection(addWords("openai", { ...DEVICE_JSON, ...options }), io, setup.deps);
    return { ...result, lines: result.out.split("\n").filter(Boolean).map((line) => JSON.parse(line)) };
  }

  /** How many SIGINT and SIGTERM listeners `signals` has. */
  const listeners = (signals: EventEmitter) => signals.listenerCount("SIGINT") + signals.listenerCount("SIGTERM");

  // Device json stopped before the save exits 130 and saves nothing.
  test.each(["SIGTERM", "SIGINT"] as const)("%s before the save exits 130 and saves nothing", async (name) => {
    const setup = deviceJson();
    const counts: number[] = [];
    setup.service.subscriptionModels = async () => {
      counts.push(listeners(setup.signals));
      setup.signals.emit(name);
      counts.push(listeners(setup.signals));
      // No listener takes a second signal, so a process gets its default action and ends.
      setup.signals.emit(name);
      return ["gpt-test"];
    };
    const result = await runDevice(setup);
    expect(result).toMatchObject({ code: 130, err: "" });
    expect(result.lines).toEqual([CODE, WAITING]);
    expect(existsSync(setup.path)).toBe(false);
    expect(counts).toEqual([2, 0]);
    expect(listeners(setup.signals)).toBe(0);
    expect(setup.built).toHaveLength(1);
    expect(setup.built[0]!.signal?.aborted).toBe(true);
  });

  // Device json stopped after the rename is saved and done.
  test("SIGTERM after the rename is saved and done", async () => {
    const setup = deviceJson();
    const rename = fs.renameSync;
    let renames = 0;
    const spy = spyOn(fs, "renameSync").mockImplementation((...args) => {
      rename(...args);
      // Not the temporary store the login is checked in.
      if (args[1] !== setup.path) return;
      renames += 1;
      setup.signals.emit("SIGTERM");
    });
    let result: Awaited<ReturnType<typeof runDevice>>;
    try {
      result = await runDevice(setup);
    } finally {
      spy.mockRestore();
    }
    expect(renames).toBe(1);
    expect(result).toMatchObject({ code: 0, err: "" });
    expect(result.lines).toMatchObject([
      CODE,
      WAITING,
      { format: "yian.cli.v1", event: "done", models: ["gpt-test", "gpt-other"], model: "gpt-test" },
    ]);
    expect(result.out).not.toContain("private-");
    expect(setup.store.read().default).toBe("openai");
    expect(defaultOf(setup.store)?.model).toBe("gpt-test");
    expect(setup.calls).toEqual(["device", "subscription_models"]);
    expect(listeners(setup.signals)).toBe(0);
    setup.signals.emit("SIGTERM");
    expect(listeners(setup.signals)).toBe(0);
  });

  test("a --model the subscription doesn't offer is an error line, and nothing is saved", async () => {
    const setup = deviceJson();
    const result = await runDevice(setup, { model: "unavailable" });
    expect(result).toMatchObject({ code: 1, err: "" });
    expect(result.lines).toEqual([
      CODE,
      WAITING,
      {
        format: "yian.cli.v1",
        event: "error",
        error: { code: "connection.failed", message: "The selected model is not available for this connection" },
      },
    ]);
    expect(existsSync(setup.path)).toBe(false);
    expect(listeners(setup.signals)).toBe(0);
  });

  test("a version 1 store is one error line before any service call", async () => {
    const setup = deviceJson();
    writeFileSync(setup.path, '{"version": 1, "default_provider": null, "providers": {}}', { mode: 0o600 });
    chmodSync(setup.path, 0o600);
    const before = readFileSync(setup.path);
    let message = "";
    try {
      setup.store.read();
    } catch (error) {
      message = (error as AuthError).message;
    }
    expect(message).toContain("holds version 1 logins");
    const result = await runDevice(setup);
    expect(result).toMatchObject({ code: 1, err: "" });
    expect(result.lines).toEqual([{ format: "yian.cli.v1", event: "error", error: { code: "connection.failed", message } }]);
    expect(setup.built).toEqual([]);
    expect(setup.calls).toEqual([]);
    expect(readFileSync(setup.path)).toEqual(before);
  });

  test("the login becomes the default only when the store has none", async () => {
    const setup = deviceJson();
    await seedLogin(setup.path, { provider: "anthropic", key: "private-key", model: "claude-test" });
    const result = await runDevice(setup, { model: "gpt-other" });
    expect(result.code).toBe(0);
    expect(result.lines.at(-1)).toMatchObject({ event: "done", models: ["gpt-test", "gpt-other"], model: "gpt-other" });
    expect(setup.store.read().default).toBe("anthropic");
    expect(setup.store.get("openai")?.model).toBe("gpt-other");
  });

  test("a login saved during the sign-in stays the default", async () => {
    const setup = deviceJson();
    const listed = setup.service.subscriptionModels;
    setup.service.subscriptionModels = async () => {
      await seedLogin(setup.path, { provider: "anthropic", key: "private-key", model: "claude-test" });
      return listed();
    };
    expect((await runDevice(setup)).code).toBe(0);
    const { default: name, providerDefaults } = setup.store.read();
    expect([name, { ...providerDefaults }]).toEqual(["anthropic", { anthropic: "anthropic", openai: "openai" }]);
  });
});

/** An answer the fake terminal never gives: the prompt waits until its signal aborts, then rejects with its reason. */
const WAIT = Symbol("wait");

/**
 * A fake prompt terminal recording each prompt (kind, label, choices, initial, secret) and
 * answering from `answers` in order (`null` = cancel, `WAIT` = wait for the signal). It counts the
 * `close()` calls.
 */
function fakeTerminal(answers: (string | null | typeof WAIT)[]) {
  const asked: { kind: string; label: string; choices?: readonly string[]; initial?: string; secret?: boolean }[] = [];
  // What each answer `validate` refused got: it is asked for again, as the terminal does.
  const refusals: string[] = [];
  const signals: (AbortSignal | undefined)[] = [];
  let closed = 0;
  const answer = (signal: AbortSignal | undefined): Promise<string | null> => {
    signals.push(signal);
    if (answers.length === 0) throw new Error("unexpected prompt");
    const next = answers.shift()!;
    if (next !== WAIT) return Promise.resolve(next);
    return new Promise((_, reject) => signal?.addEventListener("abort", () => reject(signal.reason), { once: true }));
  };
  const terminal = {
    askText: async (
      label: string,
      options: { initial?: string; secret?: boolean; signal?: AbortSignal; validate?: (text: string) => string | undefined } = {},
    ) => {
      asked.push({ kind: "text", label, secret: options.secret === true });
      for (;;) {
        const text = await answer(options.signal);
        const refused = text === null ? undefined : options.validate?.(text);
        if (refused === undefined) return text;
        refusals.push(refused);
      }
    },
    askChoice: async (label: string, choices: readonly string[], options: { initial?: string; signal?: AbortSignal } = {}) => {
      asked.push({ kind: "choice", label, choices: [...choices], initial: options.initial });
      return answer(options.signal);
    },
    close: () => void (closed += 1),
  };
  return { terminal, asked, signals, refusals, closed: () => closed };
}

describe("connection add: openai", () => {
  /** Run `yian connection add openai options` on `setup`'s store, with `env` added and `deps` overriding. */
  async function runSetup(
    setup: ReturnType<typeof setupAuth>,
    options: Record<string, OptionValue> = {},
    { env = {}, deps = {}, isTTY }: { env?: Record<string, string>; deps?: AuthDeps; isTTY?: boolean } = {},
  ) {
    const io = fakeIo({ env: { ...setup.env, ...env }, isTTY });
    const result = await connection(addWords("openai", options), io, { ...setup.deps, ...deps });
    return { ...result, output: result.out + result.err };
  }

  const METHOD = { kind: "choice", label: "OpenAI authentication method:", choices: ["subscription", "api_key"] };
  const LOGIN = { kind: "choice", label: "Subscription sign-in:", choices: ["browser", "device"] };

  // Explicit setup saves method and model without echoing secrets.
  test.each<[string, string | undefined, string]>([
    ["subscription", "device", "Open https://example.invalid/device and enter code: TEST-CODE\n"],
    ["subscription", "browser", ""],
    ["api_key", undefined, "Using the openai key in OPENAI_API_KEY\n"],
  ])("explicit setup: --method %p --login %p", async (method, login, shown) => {
    const setup = setupAuth();
    const options: Record<string, OptionValue> = { method, model: "gpt-test" };
    if (login) options["login"] = login;
    const result = await runSetup(setup, options);
    const endpoint = login ? "https://chatgpt.com/backend-api/codex" : "https://api.openai.com/v1";
    expect(result).toMatchObject({
      code: 0,
      out:
        `${shown}Saved connection openai: openai, ${method}, model gpt-test, endpoint ${endpoint}\n` +
        "Default connection: openai\n",
      err: "",
    });
    const selected = defaultOf(setup.store)!;
    expect([selected.provider, selected.model]).toEqual(["openai", "gpt-test"]);
    expect(selected.method).toBe(method as "api_key" | "subscription");
    expect(result.output).not.toContain("private-");
    expect(setup.service.calls).toEqual(login ? [login, "subscription_models"] : ["api_models"]);
    expect(setup.opened).toEqual(login === "browser" ? ["https://example.invalid/authorize"] : []);
  });

  test.each<[string, boolean, string]>([
    ["stripped on a TTY", true, "Open https://example.invalid/device and enter code: TEST-CODE\n"],
    ["kept exactly when piped", false, "Open https://example.invalid/device and enter code: TEST\x1b]52;c;aGk=\x07-CODE\n"],
  ])("the device sign-in's code is %s", async (_, outTty, shown) => {
    const setup = setupAuth();
    const deviceLogin = setup.service.service.deviceLogin;
    setup.service.service.deviceLogin = (display) =>
      deviceLogin((url, code) => display(url, code.replace("-", "\x1b]52;c;aGk=\x07-")));
    const io = fakeIo({ env: setup.env, outTty });
    const result = await connection(addWords("openai", { login: "device", model: "gpt-test" }), io, setup.deps);
    expect(result.code).toBe(0);
    expect(result.out).toStartWith(shown);
  });

  // Interactive setup defaults to subscription and catalog first model.
  test("interactive setup defaults to a subscription and the catalog's first model", async () => {
    const setup = setupAuth();
    const fake = fakeTerminal(["subscription", "device", "gpt-test"]);
    const result = await runSetup(setup, {}, { deps: { terminal: fake.terminal } });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([
      { ...METHOD, initial: "subscription" },
      { ...LOGIN, initial: "browser" },
      { kind: "choice", label: "Model:", choices: ["gpt-test", "gpt-other"], initial: "gpt-test" },
    ]);
    expect(fake.signals.every((signal) => signal instanceof AbortSignal && !signal.aborted)).toBe(true);
    // The service gets the stop the prompts get.
    expect(setup.service.built).toHaveLength(1);
    expect(setup.service.built[0]!.signal).toBe(fake.signals[0]!);
    expect(fake.closed()).toBe(1);
    expect(defaultOf(setup.store)?.model).toBe("gpt-test");
  });

  test("the sign-in picker starts at device over SSH", async () => {
    const setup = setupAuth();
    const fake = fakeTerminal(["device"]);
    const env = { SSH_CONNECTION: "10.0.0.1 22 10.0.0.2 22" };
    const result = await runSetup(setup, { method: "subscription", model: "gpt-test" }, { env, deps: { terminal: fake.terminal } });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([{ ...LOGIN, initial: "device" }]);
  });

  // Failed or cancelled setup preserves previous connection.
  test.each(["login", "model", "cancel", "missing_model"])("a %s failure keeps the previous login", async (failure) => {
    const setup = setupAuth();
    await seedLogin(setup.path, { provider: "openai", key: "old-key", model: "old-model" });
    const previous = defaultOf(setup.store);
    const before = readFileSync(setup.path);
    const fail = async (): Promise<never> => {
      throw new AuthError("Simulated setup failure");
    };
    if (failure === "login") setup.service.service.deviceLogin = fail;
    if (failure === "model") setup.service.service.subscriptionModels = fail;
    const options: Record<string, OptionValue> = { method: "subscription", login: "device" };
    if (failure !== "cancel") options["model"] = failure === "missing_model" ? "unavailable" : "gpt-test";
    const fake = fakeTerminal([null]);
    const result = await runSetup(setup, options, { deps: { terminal: fake.terminal } });
    expect(result.code).toBe(1);
    const expected = {
      login: "Simulated setup failure",
      model: "Simulated setup failure",
      cancel: CANCELLED,
      missing_model: "The selected model is not available for this connection",
    }[failure];
    expect(result.err).toBe(`${expected}\n`);
    expect(readFileSync(setup.path)).toEqual(before);
    expect(defaultOf(setup.store)).toEqual(previous);
    expect(result.output).not.toContain("old-key");
    expect(result.output).not.toContain("private-");
  });

  // Noninteractive setup requires explicit choices.
  test.each<[string, boolean, AuthDeps]>([
    ["stdin is not a TTY", false, {}],
    ["the terminal is null", true, { terminal: null }],
  ])("non-interactive setup requires explicit choices (%s)", async (_, isTTY, deps) => {
    const setup = setupAuth();
    const result = await runSetup(setup, {}, { isTTY, deps });
    expect(result).toMatchObject({
      code: 1,
      out: "",
      err: "Authentication needs --method when no interactive terminal is available\n",
    });
    expect(setup.service.calls).toEqual([]);
    expect(existsSync(setup.path)).toBe(false);
  });

  test("a TTY stdin without deps.terminal prompts on a real terminal, which reads EOF as a cancel", async () => {
    const setup = setupAuth();
    // Swallowed, so the prompt doesn't draw on the test's terminal; the fake stdin has no raw mode.
    const drawn = spyOn(process.stderr, "write").mockImplementation(() => true);
    let result: Awaited<ReturnType<typeof runSetup>>;
    let draws: number;
    try {
      result = await runSetup(setup, {}, { isTTY: true });
      draws = drawn.mock.calls.length;
    } finally {
      drawn.mockRestore();
    }
    expect(result).toMatchObject({ code: 1, out: "", err: `${CANCELLED}\n` });
    expect(draws).toBeGreaterThan(0);
    expect(setup.service.calls).toEqual([]);
    expect(existsSync(setup.path)).toBe(false);
  });

  // Setup keeps existing default.
  test("setup keeps an existing default", async () => {
    const setup = setupAuth();
    const options = { method: "api_key", model: "gpt-test" };
    let result = await runSetup(setup, options);
    expect(result.code).toBe(0);
    expect(setup.store.read().default).toBe("openai");
    expect(result.output).toContain("Default connection: openai");

    result = await runSetup(setup, options);
    expect(result.code).toBe(0);
    expect(result.output).toContain("Default connection: openai");
    expect(result.output).not.toContain("switch with");

    await seedLogin(setup.path, { provider: "anthropic", key: "private-other", model: "claude-test" });
    result = await runSetup(setup, options);
    expect(result.code).toBe(0);
    expect(setup.store.read().default).toBe("anthropic");
    expect(setup.store.get("openai")?.model).toBe("gpt-test");
    expect(result.out).toEndWith("Default connection: anthropic (switch with `yian connection default openai`)\n");
  });

  test("a new key or header value for the same login is said, with how to save another account's", async () => {
    const setup = setupAuth();
    const CHANGED =
      "The key or a header value changed, and unfinished runs on this login go on with the new one; if it is " +
      "another account's, run `yian connection remove openai`, then sign in again\n";
    const save = async (env: Record<string, string>, options: Record<string, OptionValue> = {}) => {
      const result = await runSetup(setup, { method: "api_key", model: "gpt-test", ...options }, { env });
      expect(result.code).toBe(0);
      expect(result.output).not.toContain("private-");
      return result.out;
    };
    expect(await save({})).not.toContain("changed");
    expect(await save({}, { model: "gpt-other" })).not.toContain("changed");
    expect(await save({ OPENAI_API_KEY: "private-b" })).toEndWith(
      `\nIt replaces the one saved before and keeps its id\n${CHANGED}Default connection: openai\n`,
    );
    // Another header or endpoint makes another login, which no unfinished run uses.
    const header = { header: ["X-G=GW_TOKEN"] };
    expect(await save({ OPENAI_API_KEY: "private-c", GW_TOKEN: "private-gw" }, header)).not.toContain("changed");
    expect(await save({ OPENAI_API_KEY: "private-c", GW_TOKEN: "private-gw2" }, header)).toContain(CHANGED);
  });

  // Openai api key setup saves connection settings.
  test("API-key setup saves the connection settings", async () => {
    const setup = setupAuth();
    const result = await runSetup(
      setup,
      { method: "api_key", model: "gpt-test", organization: "org-1", project: "proj-1", header: ["X-G=GW_TOKEN"] },
      { env: { GW_TOKEN: "private-gw" } },
    );
    expect(result.code).toBe(0);
    expect(setup.service.settings).toEqual([
      {
        apiKey: "private-key",
        headers: [["X-G", "private-gw"]],
        organization: "org-1",
        project: "proj-1",
        endpoint: "https://api.openai.com/v1",
      },
    ]);
    const selected = setup.store.get("openai")!;
    expect([selected.organization, selected.project]).toEqual(["org-1", "proj-1"]);
    expect(selected.headerNames).toEqual(["X-G"]);
    expect(((await savedSecret(setup.store, "openai")) as ApiKeyCredentials).headers).toEqual([["X-G", "private-gw"]]);
    expect(result.output).not.toContain("private-");
  });

  test("API-key setup reads the key and a bare header's value from hidden prompts", async () => {
    const setup = setupAuth();
    const { OPENAI_API_KEY: _, ...env } = setup.env;
    setup.env = env;
    const fake = fakeTerminal(["  typed-key  ", "typed-gw"]);
    const options = { method: "api_key", model: "gpt-test", header: ["X-G"] };
    const result = await runSetup(setup, options, { deps: { terminal: fake.terminal } });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([
      { kind: "text", label: "openai API key:", secret: true },
      { kind: "text", label: "X-G header value:", secret: true },
    ]);
    expect(setup.service.settings).toMatchObject([{ apiKey: "typed-key", headers: [["X-G", "typed-gw"]] }]);
    expect(result.output).not.toContain("typed-");
  });

  /** An `openAIAuth` building the real service over a fake transport that records each request. */
  function recordedService(models: readonly string[]) {
    const sent: { url: string; headers: Record<string, string> }[] = [];
    const request: AuthRequest = async (_method, url, options) => {
      sent.push({ url, headers: options.headers });
      return new HttpResponse(200, { data: models.map((id) => ({ id })) });
    };
    const openAIAuth: AuthDeps["openAIAuth"] = (options) => new OpenAIAuth({ ...options, request });
    return { sent, openAIAuth };
  }

  test("API-key setup lists models at OPENAI_BASE_URL and sends nothing to api.openai.com", async () => {
    const setup = setupAuth();
    const recorded = recordedService(["gateway-model"]);
    const result = await runSetup(
      setup,
      { method: "api_key", model: "gateway-model", header: ["X-G=GW_TOKEN"] },
      {
        env: { OPENAI_BASE_URL: "https://gateway.example.com/v1/", GW_TOKEN: "private-gw" },
        deps: { openAIAuth: recorded.openAIAuth },
      },
    );
    expect(result.code).toBe(0);
    expect(recorded.sent.map((request) => request.url)).toEqual(["https://gateway.example.com/v1/models"]);
    expect(recorded.sent[0]!.headers).toMatchObject({ Authorization: "Bearer private-key", "X-G": "private-gw" });
    expect(recorded.sent.some((request) => request.url.includes("api.openai.com"))).toBe(false);
    expect(setup.store.get("openai")?.model).toBe("gateway-model");
    // Saved with the key, whose runs go there whatever OPENAI_BASE_URL says then.
    expect(setup.store.get("openai")?.endpoint).toBe("https://gateway.example.com/v1/");
    expect(result.output).not.toContain("private-");
  });

  test("API-key setup refuses an invalid OPENAI_BASE_URL before sending the key anywhere", async () => {
    const setup = setupAuth();
    const recorded = recordedService(["gpt-test"]);
    const result = await runSetup(
      setup,
      { method: "api_key", model: "gpt-test" },
      {
        env: { OPENAI_BASE_URL: "https://user:private-pw@gateway.example.com/v1" },
        deps: { openAIAuth: recorded.openAIAuth },
      },
    );
    expect(result.code).toBe(1);
    expect(result.err).toStartWith("OPENAI_BASE_URL must be");
    expect(recorded.sent).toEqual([]);
    expect(result.output).not.toContain("private-");
    expect(existsSync(setup.path)).toBe(false);
  });

  test("API-key setup with an empty OPENAI_BASE_URL lists OpenAI's models, as runs use OpenAI's host", async () => {
    const setup = setupAuth();
    const recorded = recordedService(["gpt-test"]);
    const result = await runSetup(
      setup,
      { method: "api_key", model: "gpt-test" },
      { env: { OPENAI_BASE_URL: "" }, deps: { openAIAuth: recorded.openAIAuth } },
    );
    expect(result.code).toBe(0);
    expect(recorded.sent.map((request) => request.url)).toEqual(["https://api.openai.com/v1/models"]);
    expect(setup.store.get("openai")?.endpoint).toBe("https://api.openai.com/v1");
  });

  test.each<[string, (string | null)[], string]>([
    ["a cancelled key prompt", [null], CANCELLED],
    ["an empty key, asked for again, then a cancel", ["  ", null], CANCELLED],
    ["a cancelled header prompt", ["typed-key", null], CANCELLED],
    [
      "a header value that can't be sent",
      ["typed-key", "private\nbad"],
      "Invalid --header: the value must be non-empty visible ASCII, with spaces or tabs only between characters",
    ],
    ["an empty header value", ["typed-key", ""], "Authentication cancelled; no header value was given"],
  ])("%s saves nothing", async (_, answers, message) => {
    const setup = setupAuth();
    const { OPENAI_API_KEY: __, ...env } = setup.env;
    setup.env = env;
    const fake = fakeTerminal(answers);
    const options = { method: "api_key", model: "gpt-test", header: ["X-G"] };
    const result = await runSetup(setup, options, { deps: { terminal: fake.terminal } });
    expect(result).toMatchObject({ code: 1, err: `${message}\n` });
    expect(setup.service.calls).toEqual([]);
    expect(existsSync(setup.path)).toBe(false);
  });

  test("API-key setup without the key or a terminal names the variable", async () => {
    const setup = setupAuth();
    const result = await runSetup(setup, { method: "api_key", model: "gpt-test" }, { env: { OPENAI_API_KEY: "" } });
    expect(result).toMatchObject({ code: 1, err: "Set OPENAI_API_KEY before API-key setup, or run in an interactive terminal\n" });
    expect(existsSync(setup.path)).toBe(false);
  });

  // Openai listing failure is scrubbed of header values.
  test("the listing failure is scrubbed of header values", async () => {
    const setup = setupAuth();
    setup.service.service.apiModels = async () => {
      throw new AuthError("rejected gwvalue7 with private-key");
    };
    const result = await runSetup(
      setup,
      { method: "api_key", model: "gpt-test", header: ["X-G=GW_TOKEN"] },
      { env: { GW_TOKEN: "gwvalue7" } },
    );
    expect(result).toMatchObject({ code: 1, err: "rejected [REDACTED] with [REDACTED]\n" });
    expect(existsSync(setup.path)).toBe(false);
  });

  test("no text model in the listing needs --model", async () => {
    const setup = setupAuth();
    setup.service.service.apiModels = async () => ["embedding-test", "gpt-realtime-test"];
    const fake = fakeTerminal([]);
    const result = await runSetup(setup, { method: "api_key" }, { deps: { terminal: fake.terminal } });
    expect(result).toMatchObject({
      code: 1,
      err: "No general text models were returned; use --model with an available text model\n",
    });
  });

  test("a SIGINT while a picker waits cancels the setup and saves nothing", async () => {
    const setup = setupAuth();
    const signals = new EventEmitter();
    const fake = fakeTerminal([WAIT]);
    const io = fakeIo({ env: setup.env });
    const running = connection(addWords("openai"), io, { ...setup.deps, terminal: fake.terminal, signals });
    while (fake.asked.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    signals.emit("SIGINT");
    expect(await running).toEqual({ code: 1, out: "", err: `${CANCELLED}\n` });
    expect(fake.closed()).toBe(1);
    expect(signals.eventNames()).toEqual([]);
    expect(setup.service.calls).toEqual([]);
    expect(existsSync(setup.path)).toBe(false);
  });
});

/** An error named `name`. */
function named(name: string, message: string): Error {
  return Object.assign(new Error(message), { name });
}

/**
 * A fake `chatModel` recording each config and options. Its model's `stream` records each request
 * and the signal it got, then throws `failure` when set, waits for its signal when `hang` is set
 * (rejecting with the signal's reason), or replies "OK". `build` runs with the options before the
 * model is returned.
 */
function fakeChatModel() {
  const fake = {
    built: [] as {
      /** Without its `_connection`, which `bound` is. */
      config: Record<string, unknown>;
      bound: Connection;
      options: Parameters<typeof chatModelFromConfig>[1] & {};
      /** The saved login it is built on, as `[key, endpoint, headers]`, its key `null` for none. */
      login: readonly [string | null, string, Record<string, string>];
      /** That store's path. */
      path: string;
    }[],
    requests: [] as Request[],
    signals: [] as (AbortSignal | undefined)[],
    failure: undefined as unknown,
    hang: false,
    build: async (_config: Record<string, unknown>, _options: Parameters<typeof chatModelFromConfig>[1] & {}) => {},
    chatModel: undefined as unknown as NonNullable<AuthDeps["chatModel"]>,
  };
  async function* reply(signal: AbortSignal | undefined): AsyncGenerator<Event> {
    if (fake.failure !== undefined) throw fake.failure;
    if (fake.hang) {
      await new Promise((_, reject) => signal?.addEventListener("abort", () => reject(signal.reason), { once: true }));
    }
    yield new TextDelta(0, "OK");
    yield new PartDone(0, new TextPart("OK"));
    yield new Finish({ reason: "stop" });
  }
  const model = {
    provider: "fake",
    model: "fake",
    stream: (request: Request, options: { signal?: AbortSignal } = {}) => {
      fake.requests.push(request);
      fake.signals.push(options.signal);
      return reply(options.signal);
    },
  };
  fake.chatModel = (async (config: Record<string, unknown>, options = {}) => {
    const { connections: store } = options as { connections: ConnectionStore };
    const { _connection: bound, ...sent } = config as Record<string, unknown> & { _connection: Connection };
    const { name, endpoint } = store.getById(bound.id)!;
    const credentials = (await savedSecret(store, name)) as ApiKeyCredentials | null;
    const login = [credentials?.apiKey ?? null, endpoint, Object.fromEntries(credentials?.headers ?? [])] as const;
    fake.built.push({ config: sent, bound, options, login, path: store.path });
    await fake.build(config, options);
    return model;
  }) as unknown as NonNullable<AuthDeps["chatModel"]>;
  return fake;
}

describe("modelAnswers", () => {
  const never = new AbortController().signal;
  const io = (env: Record<string, string> = {}) => fakeIo({ env }).io;
  const ANTHROPIC = "https://api.anthropic.com";

  /** Check a login of `provider`, saved alone in a store of its own. */
  async function answered(
    provider: string,
    model: string,
    key: string | null,
    endpoint: string,
    headers: Record<string, string>,
    ...rest: [CliIo, AuthDeps, AbortSignal]
  ) {
    const store = new ConnectionStore(join(mkdtempSync(join(tmp, "login-")), "auth.json"));
    const credentials = key === null ? null : new ApiKeyCredentials(key, headers);
    await store.add("work", { provider, credentials, model, endpoint });
    return modelAnswers(store, store.require("work"), ...rest);
  }

  // Model answers builds and invokes once.
  test("builds the model from what it is given and sends it one prompt", async () => {
    const fake = fakeChatModel();
    const deps = { chatModel: fake.chatModel };
    const azureIo = io();
    expect(await answered("azure", "dep", "private-key", "https://r.openai.azure.com/", {}, azureIo, deps, never)).toBeNull();
    const [{ config, options }] = fake.built as [(typeof fake.built)[0]];
    expect(config).toEqual({ provider: "azure", model: "dep" });
    expect(fake.built[0]!.login).toEqual(["private-key", "https://r.openai.azure.com/", {}]);
    expect(options.env).toBe(azureIo.env);
    // Bound to that login, as a run records it once saved.
    expect(fake.built[0]!.bound).toEqual({
      name: "work",
      id: expect.stringMatching(/^c_[0-9a-f]{32}$/),
      provider: "azure",
      method: "api_key",
      endpoint: "https://r.openai.azure.com/",
      organization: null,
      project: null,
      header_names: [],
    });
    expect(options.signal).toBeInstanceOf(AbortSignal);
    expect(options.onWarning).toBeInstanceOf(Function);
    expect(fake.requests).toEqual([
      new Request({ messages: [new Message({ role: "user", parts: [new TextPart("Reply with OK.")] })] }),
    ]);
    expect(fake.signals).toEqual([options.signal]);

    fake.failure = named("RuntimeError", "bad key private-key");
    expect(await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never)).toBe(
      "RuntimeError: bad key [REDACTED]",
    );
    fake.failure = named("Echo", "rejected\n  input private-key");
    expect(await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never)).toBe(
      "Echo: rejected input [REDACTED]",
    );

    fake.failure = undefined;
    for (const [provider, endpoint] of [["vllm", "http://gpu-box:8000/v1"], ["ollama", "http://gpu-box:11434"]] as const) {
      expect(await answered(provider, "m1", null, endpoint, {}, io(), deps, never)).toBeNull();
      expect(fake.built.at(-1)!.config).toEqual({ provider, model: "m1" });
      expect(fake.built.at(-1)!.login).toEqual([null, endpoint, {}]);
    }
  });

  test("scrubs a subscription's tokens from the failure, one refreshed during the call too", async () => {
    const store = new ConnectionStore(join(tmp, "auth", "auth.json"));
    const save = (accessToken: string, refreshToken: string) =>
      store.add("me", {
        provider: "openai",
        credentials: new OAuthCredentials({ accessToken, refreshToken, expiresAt: 4102444800, accountId: "acct-1" }),
        model: "m1",
      });
    const { connection } = await save("private-old-at", "private-old-rt");
    const chatModel = (async () => {
      await save("private-new-at", "private-new-rt");
      throw named("Echo", "private-old-at private-old-rt private-new-at private-new-rt");
    }) as NonNullable<AuthDeps["chatModel"]>;
    expect(await modelAnswers(store, connection, io(), { chatModel }, never)).toBe(
      "Echo: [REDACTED] [REDACTED] [REDACTED] [REDACTED]",
    );
  });

  test("a refused refresh is told as the refusal, and a connection that changed as it is told", async () => {
    const store = new ConnectionStore(join(tmp, "auth", "auth.json"));
    const { connection } = await store.add("me", { provider: "openai", credentials: new ApiKeyCredentials("private-key"), model: "m1" });
    const answer = (message: string, cause: Error) => {
      const chatModel = (() => Promise.reject(new AuthError(message, { cause }))) as NonNullable<AuthDeps["chatModel"]>;
      return modelAnswers(store, connection, io(), { chatModel }, never, "`sign-in`");
    };
    expect(await answer("Refused. Start a new run", new AuthError("Refused; sign in again"))).toBe("AuthError: Refused; sign in again with `sign-in`");
    expect(await answer("Refused. Start a new run", new AuthError("Refused"))).toBe("AuthError: Refused");
    const fault = new ConnectionFault({ code: "provider.connection_changed", connection: "openai" });
    expect(await answer("It changed", fault)).toBe("AuthError: It changed");
  });

  // The real factory resolves the login, reading no store and no ambient key.
  test.each<[string, string | null, string, Record<string, string>, string, Record<string, string | null>]>([
    [
      "anthropic",
      "private-key",
      "https://gw.example.com",
      { "x-trace": "t", "X-Gateway": "gw" },
      "https://gw.example.com/v1/messages",
      { "x-api-key": "private-key", "x-gateway": "gw", "x-trace": "t" },
    ],
    [
      "azure",
      "private-key",
      "https://r.openai.azure.com/",
      { "X-Gateway": "gw" },
      "https://r.openai.azure.com/openai/deployments/m1/chat/completions?api-version=2025-03-01-preview",
      { "api-key": "private-key", authorization: null, "x-gateway": "gw" },
    ],
    [
      "vllm",
      null,
      "http://gpu-box:8000/v1",
      {},
      "http://gpu-box:8000/v1/chat/completions",
      { authorization: "Bearer EMPTY" },
    ],
    ["ollama", null, "http://gpu-box:11434", {}, "http://gpu-box:11434/api/chat", { authorization: null }],
  ])("a %s check sends the login being saved and nothing ambient", async (provider, key, endpoint, headers, url, sent) => {
    const requests: { url: string; headers: Headers }[] = [];
    const send: Send = async (input, init) => {
      requests.push({ url: String(input), headers: new Headers(init.headers) });
      return refusal(401, "refused");
    };
    const env = {
      YIAN_AUTH_FILE: "/no/such/place/auth.json",
      ANTHROPIC_API_KEY: "ambient",
      AZURE_OPENAI_API_KEY: "ambient",
      AZURE_OPENAI_AD_TOKEN: "ambient",
      VLLM_API_KEY: "ambient",
      ANTHROPIC_BASE_URL: "https://ambient.example",
      VLLM_BASE_URL: "http://localhost:1/v1",
      OLLAMA_BASE_URL: "http://ambient:ambient@localhost:1",
      OPENAI_API_VERSION: "2025-03-01-preview",
    };
    const problem = await answered(provider, "m1", key, endpoint, headers, io(env), { chatModel: realChatModel(send) }, never);
    expect(problem).toContain("refused");
    expect(requests.map((request) => request.url)).toEqual([url]);
    expect(Object.fromEntries(Object.keys(sent).map((name) => [name, requests[0]!.headers.get(name)]))).toEqual(sent);
  });

  // Model answers mutes the unknown model warning.
  test("mutes only the unknown-model warning", async () => {
    const emitted = spyOn(process, "emitWarning").mockImplementation(() => {});
    try {
      const fake = fakeChatModel();
      const other = `Another warning ${Math.random()}`;
      const received: string[] = [];
      fake.build = async (config, options) => {
        const onWarning = (message: string) => {
          received.push(message);
          options.onWarning!(message);
        };
        // The real factory, for its warning text; the build sends nothing.
        await chatModelFromConfig(config, { ...options, onWarning });
        onWarning(other);
      };
      const deps = { chatModel: fake.chatModel };
      expect(await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never)).toBeNull();
      expect(received).toEqual([
        "Model 'claude-x' is not in the known model list for provider 'anthropic'. Continuing anyway.",
        other,
      ]);
      expect(emitted.mock.calls as unknown[][]).toEqual([[other, "RuntimeWarning"]]);
    } finally {
      emitted.mockRestore();
    }
  });

  // Model answers sends and scrubs connection headers.
  test("sends the connection headers and scrubs their values", async () => {
    const fake = fakeChatModel();
    fake.failure = named("RuntimeError", "gateway rejected gwvalue7");
    const deps = { chatModel: fake.chatModel };
    const problem = await answered("anthropic", "claude-x", "private-key", ANTHROPIC, { "X-G": "gwvalue7" }, io(), deps, never);
    expect(fake.built[0]!.login[2]).toEqual({ "X-G": "gwvalue7" });
    expect(problem).toBe("RuntimeError: gateway rejected [REDACTED]");

    fake.failure = undefined;
    expect(await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never)).toBeNull();
    expect(fake.built.at(-1)!.login[2]).toEqual({});
  });

  test("a failure folds whitespace and is cut at 200 characters after the name", async () => {
    const fake = fakeChatModel();
    fake.failure = named("ProviderError", `${"a".repeat(150)}\n\t  ${"b".repeat(100)} `);
    const problem = await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), { chatModel: fake.chatModel }, never);
    expect(problem).toBe(`ProviderError: ${`${"a".repeat(150)} ${"b".repeat(100)}`.slice(0, 200)}`);
  });

  test("a thrown non-Error shows as itself, redacted and folded", async () => {
    const fake = fakeChatModel();
    fake.failure = "refused  private-key\n";
    const problem = await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), { chatModel: fake.chatModel }, never);
    expect(problem).toBe("refused [REDACTED]");
  });

  test("a model that doesn't reply within 30 seconds times out", async () => {
    const fake = fakeChatModel();
    fake.hang = true;
    const scheduler = virtualScheduler();
    const deps = { chatModel: fake.chatModel, scheduler };
    const problem = await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never);
    expect(problem).toBe("TimeoutError: The model didn't reply within 30 seconds");
    expect(scheduler.now()).toBe(30_000);
  });

  test("YIAN_MODEL_CHECK_TIMEOUT_SECONDS sets how long the model has to reply", async () => {
    const fake = fakeChatModel();
    fake.hang = true;
    const scheduler = virtualScheduler();
    const deps = { chatModel: fake.chatModel, scheduler };
    const env = (name: string) => (name === "YIAN_MODEL_CHECK_TIMEOUT_SECONDS" ? "90" : undefined);
    const problem = await withEnv(env, () =>
      answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never),
    );
    expect(problem).toBe("TimeoutError: The model didn't reply within 90 seconds");
    expect(scheduler.now()).toBe(90_000);
  });

  test("any failure once the deadline passed reads as the timeout", async () => {
    const fake = fakeChatModel();
    const scheduler = virtualScheduler();
    // A build cut short by the deadline that rejects with its own error, not the signal's reason.
    fake.build = (_, options) =>
      new Promise((_, reject) =>
        options.signal!.addEventListener("abort", () => reject(new Error("aborted")), { once: true }),
      );
    const deps = { chatModel: fake.chatModel, scheduler };
    const problem = await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never);
    expect(problem).toBe("TimeoutError: The model didn't reply within 30 seconds");
  });

  test("no deadline sleeper outlives a check", async () => {
    const fake = fakeChatModel();
    const scheduler = virtualScheduler();
    const deps = { chatModel: fake.chatModel, scheduler };
    expect(await answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), deps, never)).toBeNull();
    // A sleeper left behind would move the virtual clock to the 30 s deadline meanwhile.
    await new Promise((resolve) => setTimeout(resolve, 10));
    await scheduler.sleep(1);
    expect(scheduler.now()).toBe(1);
  });

  test("a stop during the check rejects with the stop's reason", async () => {
    const fake = fakeChatModel();
    fake.hang = true;
    const stop = new AbortController();
    const reason = new Error("stopped");
    const checking = answered("anthropic", "claude-x", "private-key", ANTHROPIC, {}, io(), { chatModel: fake.chatModel }, stop.signal);
    while (fake.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    stop.abort(reason);
    await expect(checking).rejects.toBe(reason);
  });

  test("a stop while Azure's Responses API is asked rejects with the stop's reason", async () => {
    const stop = new AbortController();
    const reason = new Error("stopped");
    const send: Send = async (input, init) => {
      if (new URL(String(input)).pathname !== "/openai/responses") return refusal(400, "not served here");
      stop.abort(reason);
      // As fetch rejects once its signal aborts.
      throw init.signal!.reason;
    };
    const env = { OPENAI_API_VERSION: "2025-03-01-preview" };
    const deps = { chatModel: realChatModel(send) };
    const endpoint = "https://r.openai.azure.com/";
    const checking = answered("azure", "dep", "private-key", endpoint, {}, io(env), deps, stop.signal);
    await expect(checking).rejects.toBe(reason);
  });
});

/** A `chatModel` that builds the real model, its requests going to `send`. */
function realChatModel(send: Send): NonNullable<AuthDeps["chatModel"]> {
  return ((config, options = {}) => chatModelFromConfig(config, { ...options, send })) as NonNullable<
    AuthDeps["chatModel"]
  >;
}

/** A JSON error reply with `status` and Azure's error `message`. */
function refusal(status: number, message: string): globalThis.Response {
  const body = { error: { code: "OperationNotSupported", message } };
  return new globalThis.Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

/**
 * An Azure resource whose deployment answers "OK" through `api` and refuses the other API as Azure
 * refuses an operation a deployment doesn't serve (HTTP 400 `OperationNotSupported`).
 */
/** The API versions each request `azure` recorded sent. */
const versionsSent = (azure: ReturnType<typeof recorder>) =>
  azure.requests.map((sent) => new URL(sent.url).searchParams.getAll("api-version"));

/** An Azure key's connection fields at `r.openai.azure.com`, saved with `apiVersion` unless it is null. */
const azureLogin = (key: string, apiVersion: string | null = null) => ({
  provider: "azure",
  credentials: new ApiKeyCredentials(key),
  model: "dep",
  endpoint: "https://r.openai.azure.com/",
  ...(apiVersion === null ? {} : { apiVersion }),
});

function azureServing(api: "chat" | "responses" | "neither"): Replier {
  return (sent) => {
    const responses = new URL(sent.url).pathname === "/openai/responses";
    if (api === "responses" && responses) return responsesText("OK");
    if (api === "chat" && !responses) return chatText("OK");
    const operation = responses ? "responses" : "chatCompletion";
    return refusal(
      400,
      `The ${operation} operation does not work with the specified model, ${String(sent.body["model"] ?? "dep")}. ` +
        "Please choose different model and try again.",
    );
  };
}

/**
 * `setupAuth` with a fake `listModels` and a fake `chatModel`. The listing
 * records `[provider, apiKey, baseUrl]`, the headers and the signal of each call, then waits for
 * its signal when `wait` is set, throws `models` when it is an error, or answers it. Each reply
 * check's config is in `chat.built`; `answers()` gives `[provider, model, key, endpoint]` per
 * check and `answerHeaders()` the headers.
 */
function checks() {
  const setup = setupAuth();
  const chat = fakeChatModel();
  const fake = {
    models: ["m1", "m2"] as readonly string[] | Error,
    wait: false,
    listings: [] as [unknown, unknown, unknown][],
    listingHeaders: [] as Record<string, string>[],
    listingSignals: [] as (AbortSignal | undefined)[],
  };
  const listModels = (async (provider: unknown, options: ListModelsOptions = {}) => {
    fake.listings.push([provider, options.apiKey ?? null, options.baseUrl ?? null]);
    fake.listingHeaders.push({ ...options.headers });
    fake.listingSignals.push(options.signal);
    if (fake.wait) {
      const signal = options.signal!;
      await new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    }
    if (fake.models instanceof Error) throw fake.models;
    return fake.models;
  }) as NonNullable<AuthDeps["listModels"]>;
  const answers = () =>
    chat.built.map((built) => {
      const [key, endpoint] = built.login;
      return [built.config["provider"], built.config["model"], key, endpoint];
    });
  const answerHeaders = () => chat.built.map((built) => built.login[2]);
  const deps: AuthDeps = { ...setup.deps, listModels, chatModel: chat.chatModel };
  return { ...setup, deps, fake, chat, answers, answerHeaders };
}

describe("connection add: other providers", () => {
  /** Run `yian connection add provider options` on `c`'s store and environment, `deps` overriding. */
  async function runAdd(
    c: ReturnType<typeof checks>,
    provider: string,
    options: Record<string, OptionValue> = {},
    deps: AuthDeps = {},
  ) {
    const io = fakeIo({ env: c.env });
    const result = await connection(addWords(provider, options), io, { ...c.deps, ...deps });
    return { ...result, output: result.out + result.err };
  }

  const MODEL = { kind: "text", label: "Model:", secret: false };
  const ANTHROPIC = "https://api.anthropic.com";
  const USING = "Using the anthropic key in ANTHROPIC_API_KEY\n";

  // Api key provider setup saves key and model.
  test.each(
    Object.keys(PROVIDER_API_KEY_ENV)
      .filter((name) => !["openai", "azure", "ollama", "vllm"].includes(name))
      .sort(),
  )("%s setup saves the key and model", async (provider) => {
    const c = checks();
    const variable = PROVIDER_API_KEY_ENV[provider]!;
    const endpoint = defaultEndpoint(provider, "api_key")!;
    c.env[variable] = "private-key";
    const result = await runAdd(c, provider, { model: "m1" });
    expect(result).toMatchObject({
      code: 0,
      out:
        `Using the ${provider} key in ${variable}\n` +
        `Saved connection ${provider}: ${provider}, api_key, model m1, endpoint ${endpoint}\nDefault connection: ${provider}\n`,
      err: "",
    });
    const saved = JSON.parse(readFileSync(c.path, "utf8"));
    expect(saved).toEqual({
      version: 2,
      connections: {
        [provider]: {
          id: expect.stringMatching(/^c_[0-9a-f]{32}$/),
          provider,
          method: "api_key",
          endpoint,
          model: "m1",
          credentials: { api_key: "private-key" },
        },
      },
      default: provider,
      provider_defaults: { [provider]: provider },
    });
    expect(c.fake.listings).toEqual([[provider, "private-key", endpoint]]);
    expect(c.fake.listingSignals[0]).toBeInstanceOf(AbortSignal);
    expect(c.answers()).toEqual([]);
  });

  // Api key setup keeps another default.
  test("API-key setup keeps another default", async () => {
    const c = checks();
    await seedLogin(c.path, { provider: "openai", key: "private-other", model: "gpt-test" });
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    const result = await runAdd(c, "anthropic", { model: "m2" });
    expect(result.code).toBe(0);
    expect(c.store.get("anthropic")?.model).toBe("m2");
    expect(c.store.read().default).toBe("openai");
    expect(result.out).toContain("Default connection: openai (switch with `yian connection default anthropic`)\n");
  });

  // Api key env option names the variable.
  test("--api-key-env names the key variable", async () => {
    const c = checks();
    let result = await runAdd(c, "anthropic", { model: "m1" });
    expect(result).toMatchObject({
      code: 1,
      err: "Set ANTHROPIC_API_KEY before API-key setup, or run in an interactive terminal\n",
    });
    expect(c.fake.listings).toEqual([]);
    expect(existsSync(c.path)).toBe(false);

    c.env["MY_KEY"] = "private-key";
    result = await runAdd(c, "anthropic", { model: "m1", "api-key-env": "MY_KEY" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([["anthropic", "private-key", ANTHROPIC]]);
  });

  // Unlisted model is checked with one reply.
  test("an unlisted model is checked with one reply", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = ["claude-x-20250101"];
    let result = await runAdd(c, "anthropic", { model: "claude-x" });
    expect(result.code).toBe(0);
    expect(c.answers()).toEqual([["anthropic", "claude-x", "private-key", ANTHROPIC]]);
    expect(c.store.get("anthropic")?.model).toBe("claude-x");

    const before = readFileSync(c.path);
    c.chat.failure = named("NotFoundError", "model not found");
    result = await runAdd(c, "anthropic", { model: "claude-y" });
    expect(result).toMatchObject({
      code: 1,
      err: "The model didn't answer: NotFoundError: model not found; the previous login is unchanged\n",
    });
    expect(readFileSync(c.path)).toEqual(before);
  });

  test("a storage fault as the model is asked is said as the store says it, and saves nothing", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = ["claude-x-20250101"];
    expect((await runAdd(c, "anthropic", { model: "claude-x" })).code).toBe(0);
    const before = readFileSync(c.path);
    const fault = new StorageError(`Credential storage lock ${c.path}.lock is busy; try again`, { retryable: true });
    c.chat.failure = fault;
    expect(await runAdd(c, "anthropic", { model: "claude-y" })).toMatchObject({ code: 1, err: `${fault.message}\n` });
    expect(readFileSync(c.path)).toEqual(before);
  });

  const raw = "m\x1b]52;c;aGk=\x07-a\x1b[2J";
  test.each<[string, boolean, string]>([
    ["stripped on a TTY", true, "m-a"],
    ["kept exactly when piped", false, raw],
  ])("a provider's error is %s", async (_, outTty, shown) => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = [];
    c.chat.failure = named("NotFoundError", raw);
    const io = fakeIo({ env: c.env, outTty });
    const result = await connection(addWords("anthropic", { model: "claude-y" }), io, c.deps);
    expect(result.err).toBe(`The model didn't answer: NotFoundError: ${shown}; the previous login is unchanged\n`);
  });

  // Listing failure falls back to one reply.
  test("a listing failure falls back to one reply", async () => {
    const c = checks();
    await seedLogin(c.path, { provider: "anthropic", key: "old-key", model: "claude-old" });
    const previous = defaultOf(c.store);
    const before = readFileSync(c.path);
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = new ModelListError("HTTP 401");
    c.chat.failure = named("AuthenticationError", "invalid key");
    const result = await runAdd(c, "anthropic", { model: "claude-x" });
    expect(result.code).toBe(1);
    expect(c.answers()).toEqual([["anthropic", "claude-x", "private-key", ANTHROPIC]]);
    expect(readFileSync(c.path)).toEqual(before);
    expect(defaultOf(c.store)).toEqual(previous);
    expect(c.store.read().default).toBe("anthropic");
    expect(result.output).not.toContain("private-");
    expect(result.output).not.toContain("old-key");
  });

  // Listing failure on a terminal asks for a model name.
  test("a listing failure on a terminal asks for a model name", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = new ModelListError("can't reach host");
    const fake = fakeTerminal(["claude-x"]);
    const result = await runAdd(c, "anthropic", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(result.out).toStartWith(USING + "Couldn't list the anthropic models (can't reach host); type a model name\n");
    expect(fake.asked).toEqual([MODEL]);
    expect(c.answers()).toEqual([["anthropic", "claude-x", "private-key", ANTHROPIC]]);
    expect(c.store.get("anthropic")?.model).toBe("claude-x");
  });

  test("a typed model name that looks like a key, or is or holds one yian has, is refused unshown and asked again", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key-of-env";
    await c.store.add("work", { provider: "xai", credentials: new ApiKeyCredentials("saved-key-of-work"), model: "grok" });
    c.fake.models = new ModelListError("can't reach host");
    const typed = ["sk-proj-AbCdEf0123456789XyZq", "0123456789abcdef0123456789abcdef", "private-key-of-env", "x saved-key-of-work"];
    const fake = fakeTerminal([...typed, "claude-x"]);
    const result = await runAdd(c, "anthropic", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    const refusal = "A model name can't look like an API key, or be or hold a key or a header value yian has";
    expect(fake.refusals).toEqual(Array(4).fill(refusal));
    expect(c.store.get("anthropic")?.model).toBe("claude-x");
    for (const each of typed) expect(result.output).not.toContain(each.slice(-12));
  });

  test("a typed model name is taken unless it may be a key, whatever its shape; the refusal never shows it", async () => {
    const env = (name: string) => (name === "OPENAI_API_KEY" ? "sk-proj-EnvKeyAbCdEf0123456789" : undefined);
    const store = new ConnectionStore(join(tmp, "typed", "auth.json"), { env });
    await store.add("x", { provider: "xai", credentials: new ApiKeyCredentials("xai-SavedKeyOfX0123456789"), model: "grok-4" });
    const refused = (text: string): boolean => {
      try {
        checkTypedModel(text, store, ["typed-key-ZZZ12345"]);
        return false;
      } catch (error) {
        expect((error as Error).message).not.toContain(text);
        return true;
      }
    };
    for (const name of [
      "gpt-4o-2024-08-06",
      "ft:gpt-4o-mini-2024-07-18:acme:support:9aBcDeF1",
      "llama3@sha256:a6990ed6be412c6a217614b0ec8e9cd6800a743d5dd7e1d7fbe4d5ffbcd4bb87",
      "gpt4o-2b7f9c1e4a5d6f70",
      "my-deployment-2b7f9c1e4a5d6f70",
      "e5f0c1a2-9b8d-4c3e-a1f2-0d9e8c7b6a54",
      "skynet-v2",
      "task-runner",
    ]) {
      expect([name, refused(name)]).toEqual([name, false]);
    }
    for (const key of [
      "sk-proj-AbCdEf0123456789XyZq",
      "Bearer sk-proj-AbCdEf0123456789XyZq",
      '"sk-proj-AbCdEf0123456789XyZq"',
      "OPENAI_API_KEY=sk-proj-AbCdEf0123456789XyZq",
      "OPENAI_API_KEY=plain",
      "xai-AbCdEfGhIjKlMnOpQrStUvWx",
      "AIzaSyD-AbCdEfGhIjKlMnOpQrStUvWxYz012",
      "gsk_AbCdEfGhIjKlMnOpQrStUvWxYz",
      "0123456789ABCDEF0123456789ABCDEF",
      "0123456789abcdef0123456789abcdef",
      "0123456789abcdef".repeat(4),
      "x sk-proj-EnvKeyAbCdEf0123456789 y",
      "xai-SavedKeyOfX0123456789",
      "typed-key-ZZZ12345",
      // A model name that starts as a key does.
      "sk-model-alias",
    ]) {
      expect([key, refused(key)]).toEqual([key, true]);
    }
  });

  test("a model typed after a typed key can't be that key", async () => {
    const c = checks();
    c.fake.models = new ModelListError("can't reach host");
    const fake = fakeTerminal(["typed-key-of-mine-1", "typed-key-of-mine-1", "claude-x"]);
    const result = await runAdd(c, "anthropic", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.refusals).toEqual(["A model name can't look like an API key, or be or hold a key or a header value yian has"]);
    expect(c.store.get("anthropic")?.model).toBe("claude-x");
  });

  test("azure's typed endpoint and deployment are checked as typed, and asked again", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key-of-azure";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const endpoint = "https://r.openai.azure.com/";
    const fake = fakeTerminal(["http://r.example.com", endpoint, "private-key-of-azure", "dep"]);
    const result = await runAdd(c, "azure", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.refusals).toEqual([
      expect.stringContaining("Invalid Azure endpoint: "),
      "A model name can't look like an API key, or be or hold a key or a header value yian has",
    ]);
    expect(c.answers()).toEqual([["azure", "dep", "private-key-of-azure", endpoint]]);
  });

  test("an empty listing on a terminal asks for a model name", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = [];
    const fake = fakeTerminal(["claude-x"]);
    const result = await runAdd(c, "anthropic", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(result.out).toStartWith(USING + "Couldn't list the anthropic models (none were returned); type a model name\n");
  });

  test("a listed model is chosen on a terminal, starting at the first", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    const fake = fakeTerminal(["m2"]);
    const result = await runAdd(c, "anthropic", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([{ kind: "choice", label: "Model:", choices: ["m1", "m2"], initial: "m1" }]);
    expect(c.answers()).toEqual([]);
    expect(c.store.get("anthropic")?.model).toBe("m2");
  });

  test.each<[string, string | null]>([
    ["an empty", "  "],
    ["a cancelled", null],
  ])("%s model name saves nothing", async (_, answer) => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.models = [];
    const result = await runAdd(c, "anthropic", {}, { terminal: fakeTerminal([answer]).terminal });
    expect(result).toMatchObject({ code: 1, err: `${CANCELLED}\n` });
    expect(c.answers()).toEqual([]);
    expect(existsSync(c.path)).toBe(false);
  });

  test.each([
    ["anthropic", "ANTHROPIC_BASE_URL"],
    ["google", "GOOGLE_GEMINI_BASE_URL"],
  ])("%s with %s set is listed, checked and saved at that endpoint", async (provider, variable) => {
    const c = checks();
    const gateway = "https://gateway.example.com";
    c.env[PROVIDER_API_KEY_ENV[provider]!] = "private-key";
    c.env[variable] = gateway;
    const result = await runAdd(c, provider, { model: "m3" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([[provider, "private-key", gateway]]);
    expect(c.answers()).toEqual([[provider, "m3", "private-key", gateway]]);
    expect(c.store.get(provider)?.endpoint).toBe(gateway);
  });

  test.each([
    ["anthropic", "ANTHROPIC_BASE_URL", "http://gateway.example.com", "must use https"],
    ["vllm", "VLLM_BASE_URL", "http://gpu-box:8000/v1", "must use https"],
    ["anthropic", "ANTHROPIC_BASE_URL", "https://user:private-pw@gateway.example.com", "without credentials"],
    ["vllm", "VLLM_BASE_URL", "http://my_vllm:8000/v1", "must use https"],
    ["vllm", "VLLM_BASE_URL", "ftp://gpu-box/v1", "must be a lowercase https:// or http:// URL"],
    ["ollama", "OLLAMA_BASE_URL", "http://gpu-box:11434/a|b", "may contain only ASCII URL characters"],
    ["ollama", "OLLAMA_BASE_URL", "https://user:private-pw@gpu-box:11434", "has a user name or password"],
    ["ollama", "OLLAMA_BASE_URL", "http://user:private-pw@gpu-box:11434", "has a user name or password"],
  ])("%s with %s=%s is refused before anything is sent", async (provider, variable, url, problem) => {
    const c = checks();
    c.env[variable] = url;
    c.env[PROVIDER_API_KEY_ENV[provider] ?? "UNUSED"] = "private-key";
    const result = await runAdd(c, provider, { model: "m1" });
    expect(result.code).toBe(1);
    expect(result.err).toStartWith(`${variable} `);
    expect(result.err).toContain(problem);
    expect(result.output).not.toContain("private-");
    expect([c.fake.listings, c.answers(), existsSync(c.path)]).toEqual([[], [], false]);
  });

  test("setup with another key keeps the login's id, and at another endpoint gives it a new one", async () => {
    const c = checks();
    const ids: string[] = [];
    for (const [key, url] of [["private-a", ""], ["private-b", ""], ["private-b", "https://gateway.example.com"]] as const) {
      c.env["ANTHROPIC_API_KEY"] = key;
      c.env["ANTHROPIC_BASE_URL"] = url;
      expect((await runAdd(c, "anthropic", { model: "m1" })).code).toBe(0);
      expect(((await savedSecret(c.store, "anthropic")) as ApiKeyCredentials).apiKey).toBe(key);
      ids.push(c.store.get("anthropic")!.id);
    }
    expect(ids[1]).toBe(ids[0]!);
    expect(ids[2]).not.toBe(ids[0]!);
  });

  test("setup with another key says so, and with the same one doesn't", async () => {
    const c = checks();
    const outputs: string[] = [];
    for (const key of ["private-a", "private-a", "private-b"]) {
      c.env["ANTHROPIC_API_KEY"] = key;
      outputs.push((await runAdd(c, "anthropic", { model: "m1" })).output);
    }
    const saved = `${USING}Saved connection anthropic: anthropic, api_key, model m1, endpoint ${ANTHROPIC}\n`;
    const replaced = `${saved}It replaces the one saved before and keeps its id\n`;
    const changed =
      "The key or a header value changed, and unfinished runs on this login go on with the new one; if it is " +
      "another account's, run `yian connection remove anthropic`, then sign in again\n";
    const shown = "Default connection: anthropic\n";
    expect(outputs).toEqual([saved + shown, replaced + shown, replaced + changed + shown]);
  });

  test.each<[string, (path: string) => Promise<unknown>, string, string]>([
    [
      "another login saved meanwhile stays the default",
      (path) => seedLogin(path, { provider: "openai", key: "private-other", model: "gpt-test" }),
      "openai",
      "Default connection: openai (switch with `yian connection default anthropic`)\n",
    ],
    [
      "it becomes the default when the one there was is removed meanwhile",
      (path) => new ConnectionStore(path).remove("xai"),
      "anthropic",
      "Default connection: anthropic\n",
    ],
  ])("setup reads the default when it saves: %s", async (_, change, name, shown) => {
    const c = checks();
    if (name === "anthropic") await seedLogin(c.path, { provider: "xai", key: "private-x", model: "m" });
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    const listModels = (async () => {
      await change(c.path);
      return ["m1"];
    }) as NonNullable<AuthDeps["listModels"]>;
    const result = await runAdd(c, "anthropic", { model: "m1" }, { listModels });
    expect(result.code).toBe(0);
    expect(c.store.read().default).toBe(name);
    expect(result.out).toEndWith(shown);
  });

  // Vertex switch does not skip the google listing.
  test("the Vertex switch doesn't skip the Google listing", async () => {
    const c = checks();
    c.env["GOOGLE_API_KEY"] = "private-key";
    c.env["GOOGLE_GENAI_USE_VERTEXAI"] = "true";
    const result = await runAdd(c, "google", { model: "m1" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([["google", "private-key", defaultEndpoint("google", "api_key")]]);
    expect(c.answers()).toEqual([]);
    expect(c.store.get("google")?.model).toBe("m1");
  });

  test("Google setup reads GEMINI_API_KEY when GOOGLE_API_KEY is unset", async () => {
    const c = checks();
    let result = await runAdd(c, "google", { model: "m1" });
    expect(result).toMatchObject({
      code: 1,
      err: "Set GOOGLE_API_KEY or GEMINI_API_KEY before API-key setup, or run in an interactive terminal\n",
    });
    c.env["GEMINI_API_KEY"] = "private-gemini";
    result = await runAdd(c, "google", { model: "m1" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([["google", "private-gemini", defaultEndpoint("google", "api_key")]]);
  });

  // Ollama setup saves model only.
  test("ollama setup saves the model only", async () => {
    const c = checks();
    c.env["OLLAMA_BASE_URL"] = "http://localhost:9999";
    c.fake.models = ["llama3"];
    const result = await runAdd(c, "ollama", { model: "llama3" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([["ollama", null, "http://localhost:9999"]]);
    expect(c.answers()).toEqual([]);
    const selected = c.store.get("ollama")!;
    expect([selected.method, selected.model, selected.endpoint]).toEqual(["none", "llama3", "http://localhost:9999"]);
    expect(result.out).toStartWith("Saved connection ollama: ollama, none, model llama3, endpoint http://localhost:9999\n");
  });

  test.each([
    ["vllm", "VLLM_BASE_URL", "http://my_vllm:8000/v1"],
    ["ollama", "OLLAMA_BASE_URL", "http://my_ollama:11434"],
  ])("a keyless %s login may go to a host with an underscore, as container names have", async (provider, variable, url) => {
    const c = checks();
    c.env[variable] = url;
    expect(await runAdd(c, provider, { model: "m1" })).toMatchObject({ code: 0, err: "" });
    expect(c.fake.listings).toEqual([[provider, null, url]]);
    expect(c.store.get(provider)?.endpoint).toBe(url);
  });

  // Vllm key is optional.
  test("vllm's key is optional", async () => {
    const c = checks();
    let result = await runAdd(c, "vllm", { model: "m1" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([["vllm", null, "http://localhost:8000/v1"]]);
    expect(c.store.get("vllm")?.method).toBe("none");

    c.env["VLLM_API_KEY"] = "private-key";
    c.env["VLLM_BASE_URL"] = "https://vllm.example.com/v1";
    result = await runAdd(c, "vllm", { model: "m1" });
    expect(result.code).toBe(0);
    expect(c.fake.listings.at(-1)).toEqual(["vllm", "private-key", "https://vllm.example.com/v1"]);
    expect(c.store.get("vllm")?.method).toBe("api_key");
    expect(result.output).not.toContain("private-");
  });

  // Hidden prompt reads the key.
  test("a hidden prompt reads the key", async () => {
    const c = checks();
    let fake = fakeTerminal(["private-key"]);
    let result = await runAdd(c, "anthropic", { model: "m1" }, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([{ kind: "text", label: "anthropic API key:", secret: true }]);
    expect(c.fake.listings).toEqual([["anthropic", "private-key", ANTHROPIC]]);
    expect(c.store.get("anthropic")?.method).toBe("api_key");

    fake = fakeTerminal([null]);
    result = await runAdd(c, "anthropic", { model: "m2" }, { terminal: fake.terminal });
    expect(result).toMatchObject({ code: 1, err: `${CANCELLED}\n` });
    expect(c.store.get("anthropic")?.model).toBe("m1");
  });

  // Hidden prompt empty answer means no vllm key.
  test("an empty hidden-prompt answer means no vllm key", async () => {
    const c = checks();
    let fake = fakeTerminal([""]);
    let result = await runAdd(c, "vllm", { model: "m1" }, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([{ kind: "text", label: "vllm API key (leave empty for none):", secret: true }]);
    expect(c.store.get("vllm")?.method).toBe("none");

    // Where a key is needed, an empty answer is asked again: a paste's line break can't end it.
    fake = fakeTerminal(["", null]);
    result = await runAdd(c, "vllm", { model: "m2", method: "api_key" }, { terminal: fake.terminal });
    expect(result).toMatchObject({ code: 1, err: `${CANCELLED}\n` });
    expect(fake.asked).toEqual([{ kind: "text", label: "vllm API key:", secret: true }]);
    expect(fake.refusals).toEqual(["Type or paste the key"]);
    expect(c.store.get("vllm")?.model).toBe("m1");
  });

  // Noninteractive setup requires model.
  test("non-interactive setup requires --model", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    for (const provider of ["anthropic", "ollama"]) {
      const result = await runAdd(c, provider);
      expect(result).toMatchObject({
        code: 1,
        err: "Authentication needs --model when no interactive terminal is available\n",
      });
    }
    expect(c.fake.listings).toEqual([]);
    expect(existsSync(c.path)).toBe(false);
  });

  // Azure setup saves endpoint key and deployment.
  test("azure setup saves the endpoint, key and deployment", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const endpoint = "https://r.openai.azure.com/";
    let result = await runAdd(c, "azure", { endpoint, model: "dep" });
    expect(result.code).toBe(0);
    expect(c.fake.listings).toEqual([]);
    expect(c.answers()).toEqual([["azure", "dep", "private-key", endpoint]]);
    const selected = c.store.get("azure")!;
    expect([selected.endpoint, selected.model, selected.method]).toEqual([endpoint, "dep", "api_key"]);
    expect(result.output).not.toContain("private-");

    const before = readFileSync(c.path);
    result = await runAdd(c, "azure", { model: "dep" });
    expect(result).toMatchObject({ code: 1, err: "Authentication needs --endpoint when no interactive terminal is available\n" });
    result = await runAdd(c, "azure", { endpoint });
    expect(result).toMatchObject({ code: 1, err: "Authentication needs --model when no interactive terminal is available\n" });
    result = await runAdd(c, "azure", { endpoint: "http://r.example.com", model: "dep" });
    expect(result.code).toBe(1);
    expect(result.err).toStartWith("--endpoint must use https");
    expect(c.answers()).toHaveLength(1);
    expect(c.fake.listings).toEqual([]);
    expect(readFileSync(c.path)).toEqual(before);
  });

  test("azure setup asks for the endpoint and deployment on a terminal", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const endpoint = "https://r.openai.azure.com/";
    const fake = fakeTerminal([` ${endpoint} `, "dep"]);
    const result = await runAdd(c, "azure", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([
      { kind: "text", label: "Azure OpenAI endpoint (https://<resource>.openai.azure.com/):", secret: false },
      { kind: "text", label: "Deployment name:", secret: false },
    ]);
    expect(c.answers()).toEqual([["azure", "dep", "private-key", endpoint]]);
    expect(c.store.get("azure")?.endpoint).toBe(endpoint);
  });

  test("an Azure deployment serving only the Responses API passes the check there, which says to set api", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const endpoint = "https://r.openai.azure.com/";
    const azure = recorder(azureServing("responses"));
    const result = await runAdd(c, "azure", { endpoint, model: "dep" }, { chatModel: realChatModel(azure.send) });
    expect(result.err).toBe("");
    expect(result.code).toBe(0);
    expect(azure.requests.map((sent) => new URL(sent.url).pathname)).toEqual([
      "/openai/deployments/dep/chat/completions",
      "/openai/responses",
    ]);
    expect(azure.requests[1]!.body["model"]).toBe("dep");
    expect(result.out).toBe(
      "Using the azure key in AZURE_OPENAI_API_KEY\n" +
        "Deployment dep answered through the Responses API, not Chat Completions; set api: responses in the " +
        `llm_config of runs that use it\nSaved connection azure: azure, api_key, model dep, endpoint ${endpoint}, ` +
        "API version 2025-03-01-preview\nDefault connection: azure\n",
    );
    expect(c.store.get("azure")!.model).toBe("dep");
  });

  test("an Azure deployment serving Chat Completions is checked there alone", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const azure = recorder(azureServing("chat"));
    const chatModel = realChatModel(azure.send);
    const result = await runAdd(c, "azure", { endpoint: "https://r.openai.azure.com/", model: "dep" }, { chatModel });
    expect(result.code).toBe(0);
    expect(result.out).not.toContain("Responses");
    const paths = azure.requests.map((sent) => new URL(sent.url).pathname);
    expect(paths).toEqual(["/openai/deployments/dep/chat/completions"]);
  });

  test("an Azure deployment refused on both APIs reports the Chat Completions refusal and saves nothing", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const azure = recorder(azureServing("neither"));
    const chatModel = realChatModel(azure.send);
    const result = await runAdd(c, "azure", { endpoint: "https://r.openai.azure.com/", model: "dep" }, { chatModel });
    expect(result.code).toBe(1);
    expect(result.err).toBe(
      "The model didn't answer: ProviderError: azure returned HTTP 400 (bad_request): The chatCompletion operation " +
        "does not work with the specified model, dep. Please choose different model and try again.; the previous " +
        "login is unchanged\n",
    );
    expect(azure.requests).toHaveLength(2);
    expect(existsSync(c.path)).toBe(false);
  });

  test.each([
    ["a deployment the name rule sends to Responses", "my-codex", 400],
    ["a refusal that isn't HTTP 400", "dep", 404],
  ])("the Azure check asks only one API for %s", async (_, model, status) => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const azure = recorder(() => refusal(status, "refused"));
    const chatModel = realChatModel(azure.send);
    const result = await runAdd(c, "azure", { endpoint: "https://r.openai.azure.com/", model }, { chatModel });
    expect(result.code).toBe(1);
    expect(azure.requests).toHaveLength(1);
  });

  test("azure setup saves the --api-version given, over OPENAI_API_VERSION, checks the deployment with it, and says so", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2024-02-01";
    const endpoint = "https://r.openai.azure.com/";
    const azure = recorder(azureServing("chat"));
    const options = { endpoint, model: "dep", "api-version": "2025-03-01-preview" };
    const result = await runAdd(c, "azure", options, { chatModel: realChatModel(azure.send) });
    expect([result.code, result.err]).toEqual([0, ""]);
    expect(versionsSent(azure)).toEqual([["2025-03-01-preview"]]);
    expect(c.store.get("azure")?.apiVersion).toBe("2025-03-01-preview");
    expect(result.out).toContain(
      `Saved connection azure: azure, api_key, model dep, endpoint ${endpoint}, API version 2025-03-01-preview\n`,
    );
  });

  test("without --api-version, azure setup saves OPENAI_API_VERSION's, so the connection no longer reads it", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    c.env["OPENAI_API_VERSION"] = "2024-10-21";
    const azure = recorder(azureServing("chat"));
    const result = await runAdd(c, "azure", { endpoint: "https://r.openai.azure.com/", model: "dep" }, { chatModel: realChatModel(azure.send) });
    expect(result.code).toBe(0);
    expect([versionsSent(azure), c.store.get("azure")?.apiVersion]).toEqual([[["2024-10-21"]], "2024-10-21"]);
  });

  test("with neither, a terminal is asked for the API version after the key, and off one the command names the flag", async () => {
    const c = checks();
    c.env["AZURE_OPENAI_API_KEY"] = "private-key";
    const endpoint = "https://r.openai.azure.com/";
    const fake = fakeTerminal([endpoint, "2025 03", "private-key", " 2025-03-01-preview ", "dep"]);
    const result = await runAdd(c, "azure", {}, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    const VERSION = { kind: "text", label: "Azure OpenAI API version (for example 2025-03-01-preview):", secret: false };
    expect(fake.asked).toEqual([
      { kind: "text", label: "Azure OpenAI endpoint (https://<resource>.openai.azure.com/):", secret: false },
      VERSION,
      { kind: "text", label: "Deployment name:", secret: false },
    ]);
    expect(fake.refusals).toEqual([
      "The API version must be 1 to 64 letters, digits, dots, hyphens and underscores",
      "An API version can't be or hold an API key or a header value yian has, as list shows it",
    ]);
    expect(c.store.get("azure")?.apiVersion).toBe("2025-03-01-preview");

    const before = readFileSync(c.path);
    const off = await runAdd(c, "azure", { endpoint, model: "dep" });
    expect(off).toMatchObject({
      code: 1,
      err: "Authentication needs --api-version when no interactive terminal is available\n",
    });
    expect(c.answers()).toHaveLength(1);
    expect(readFileSync(c.path)).toEqual(before);
  });

  test.each([
    ["--api-version", { "api-version": "2025/03" }, {}],
    ["OPENAI_API_VERSION", {}, { OPENAI_API_VERSION: "2025/03" }],
  ])("a terminal isn't asked anything when %s has another form", async (field, options, env) => {
    const c = checks();
    Object.assign(c.env, env);
    const fake = fakeTerminal([]);
    const result = await runAdd(c, "azure", { endpoint: "https://r.openai.azure.com/", ...options }, { terminal: fake.terminal });
    expect([result.code, result.err, fake.asked]).toEqual([1, `${field} must be 1 to 64 letters, digits, dots, hyphens and underscores\n`, []]);
  });

  test("an API version given, from the variable or typed, that holds another login's key or the environment's is refused before anything is sent", async () => {
    const c = checks();
    await c.store.add("gpu", { provider: "vllm", credentials: new ApiKeyCredentials("private-gpu-key"), model: "m", endpoint: "https://gpu.example/v1" });
    Object.assign(c.env, { AZURE_OPENAI_API_KEY: "private-key", XAI_API_KEY: "private-envkey" });
    const endpoint = "https://r.openai.azure.com/";
    const before = readFileSync(c.path);
    const refused = "An API version can't be or hold an API key or a header value yian has, as list shows it";
    for (const version of ["v-private-gpu-key", "private-envkey"]) {
      for (const env of [{}, { OPENAI_API_VERSION: version }]) {
        Object.assign(c.env, env);
        const given = Object.keys(env).length === 0 ? { "api-version": version } : {};
        const result = await runAdd(c, "azure", { endpoint, model: "dep", ...given });
        delete c.env["OPENAI_API_VERSION"];
        expect([result.code, result.err]).toEqual([1, `${refused}\n`]);
        expect(result.output).not.toContain("private-");
      }
    }
    expect([c.answers(), readFileSync(c.path)]).toEqual([[], before]);
    const fake = fakeTerminal(["v-private-gpu-key", "2025-03-01-preview"]);
    expect((await runAdd(c, "azure", { endpoint, model: "dep" }, { terminal: fake.terminal })).code).toBe(0);
    expect(fake.refusals).toEqual([refused]);
    expect(c.answers()).toHaveLength(1);
    expect(c.store.get("azure")?.apiVersion).toBe("2025-03-01-preview");
  });

  test.each([
    ["an --api-version of another form", { "api-version": "2025-03-01&x=1" }, {}, "--api-version must be 1 to 64 letters, digits, dots, hyphens and underscores"],
    ["an --api-version shaped like a key", { "api-version": "sk-proj-private" }, {}, "--api-version can't look like an API key"],
    ["an OPENAI_API_VERSION of another form", {}, { OPENAI_API_VERSION: "2025/03" }, "OPENAI_API_VERSION must be 1 to 64 letters, digits, dots, hyphens and underscores"],
    ["an --api-version that holds the key", { "api-version": "v-private-key" }, {}, "An API version can't be or hold an API key or a header value yian has, as list shows it"],
    ["an --api-version for another provider", { "api-version": "2025-03-01-preview", provider: "anthropic" }, {}, "--api-version applies only to azure"],
  ])("%s is refused before anything is sent or saved", async (_, options, env, message) => {
    const c = checks();
    Object.assign(c.env, { AZURE_OPENAI_API_KEY: "private-key", ANTHROPIC_API_KEY: "private-key", ...env });
    const { provider = "azure", ...rest } = options as Record<string, string>;
    const where = provider === "azure" ? { endpoint: "https://r.openai.azure.com/" } : {};
    const result = await runAdd(c, provider, { ...where, model: "dep", ...rest });
    expect([result.code, result.err]).toEqual([1, `${message}\n`]);
    expect(result.output).not.toContain("private");
    expect([c.answers(), c.fake.listings, existsSync(c.path)]).toEqual([[], [], false]);
  });

  // Provider setup sends headers to listing and reply check.
  test("provider setup sends the headers to the listing and the reply check", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.env["GW_TOKEN"] = "private-gw";
    const result = await runAdd(c, "anthropic", { header: ["X-G=GW_TOKEN"], model: "m" });
    expect(result.code).toBe(0);
    expect(c.fake.listingHeaders).toEqual([{ "X-G": "private-gw" }]);
    expect(c.answerHeaders()).toEqual([{ "X-G": "private-gw" }]);
    const selected = c.store.get("anthropic")!;
    expect(selected.headerNames).toEqual(["X-G"]);
    expect(selected.organization).toBeNull();
    expect(((await savedSecret(c.store, "anthropic")) as ApiKeyCredentials).headers).toEqual([["X-G", "private-gw"]]);
    expect(result.output).not.toContain("private-");
  });

  // Saving again without settings keeps none.
  test("saving again without settings keeps none", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.env["GW_TOKEN"] = "private-gw";
    expect((await runAdd(c, "anthropic", { header: ["X-G=GW_TOKEN"], model: "m1" })).code).toBe(0);
    expect((await runAdd(c, "anthropic", { model: "m1" })).code).toBe(0);
    expect(c.store.get("anthropic")!.headerNames).toEqual([]);
    expect(((await savedSecret(c.store, "anthropic")) as ApiKeyCredentials).headers).toEqual([]);
    expect(c.fake.listingHeaders.at(-1)).toEqual({});
  });

  // Bare header reads a hidden prompt.
  test("a bare header reads a hidden prompt", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    let fake = fakeTerminal(["private-gw"]);
    let result = await runAdd(c, "anthropic", { header: ["X-G"], model: "m1" }, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(fake.asked).toEqual([{ kind: "text", label: "X-G header value:", secret: true }]);
    expect(c.fake.listingHeaders).toEqual([{ "X-G": "private-gw" }]);
    expect(c.store.get("anthropic")?.headerNames).toEqual(["X-G"]);
    expect(result.output).not.toContain("private-");

    fake = fakeTerminal(["private bad "]);
    result = await runAdd(c, "anthropic", { header: ["X-G"], model: "m2" }, { terminal: fake.terminal });
    expect(result.code).toBe(1);
    expect(result.err).toStartWith("Invalid --header: the value must be ");
    expect(result.output).not.toContain("private");
    expect(c.store.get("anthropic")?.model).toBe("m1");
  });

  // Headers need a vllm key.
  test("headers need a vllm key", async () => {
    const c = checks();
    c.env["GW_TOKEN"] = "private-gw";
    let result = await runAdd(c, "vllm", { header: ["X-G=GW_TOKEN"], model: "m1" });
    expect(result).toMatchObject({
      code: 1,
      err: "Set VLLM_API_KEY before API-key setup, or run in an interactive terminal\n",
    });
    expect(c.fake.listings).toEqual([]);
    expect(existsSync(c.path)).toBe(false);

    c.env["VLLM_API_KEY"] = "private-key";
    c.env["VLLM_BASE_URL"] = "https://vllm.example.com/v1";
    result = await runAdd(c, "vllm", { header: ["X-G=GW_TOKEN"], model: "m1" });
    expect(result.code).toBe(0);
    expect(c.store.get("vllm")?.headerNames).toEqual(["X-G"]);
  });

  test("the key itself in the endpoint or a header's name is refused, and never shown", async () => {
    const c = checks();
    Object.assign(c.env, { ANTHROPIC_API_KEY: "sk-pasted-key", GW_TOKEN: "g" });
    const header = await runAdd(c, "anthropic", { header: ["sk-pasted-key=GW_TOKEN"], model: "m1" });
    expect(header).toMatchObject({ code: 1, out: USING, err: expect.stringMatching(/^A --header contains the API key/) });
    c.env["ANTHROPIC_BASE_URL"] = "https://gw.example/sk-pasted-key";
    const endpoint = await runAdd(c, "anthropic", { model: "m1" });
    expect(endpoint).toMatchObject({ code: 1, out: USING, err: expect.stringMatching(/^ANTHROPIC_BASE_URL holds an API key/) });
    expect(header.output + endpoint.output).not.toContain("sk-pasted-key");
    expect([c.fake.listings, c.chat.built, existsSync(c.path)]).toEqual([[], [], false]);
  });

  test.each(["organization", "project"])("the key itself as --%s is refused, and never shown", async (option) => {
    const c = checks();
    c.env["OPENAI_API_KEY"] = "sk-proj-pasted";
    const result = await runAdd(c, "openai", { method: "api_key", [option]: "sk-proj-pasted", model: "m1" });
    expect(result).toMatchObject({
      code: 1,
      out: "Using the openai key in OPENAI_API_KEY\n",
      err: `--${option} contains the API key, which run logs would show; give the id\n`,
    });
    expect([c.fake.listings, c.chat.built, existsSync(c.path)]).toEqual([[], [], false]);
  });

  test("a key too short for a secret may be part of the endpoint or a header's name", async () => {
    const c = checks();
    Object.assign(c.env, { VLLM_API_KEY: "local", VLLM_BASE_URL: "http://localhost:8000/v1", GW_TOKEN: "g" });
    expect(await runAdd(c, "vllm", { header: ["X-Local-local=GW_TOKEN"], model: "m1" })).toMatchObject({ code: 0 });
    Object.assign(c.env, { VLLM_API_KEY: "localhos" });
    const eight = await runAdd(c, "vllm", { header: [], model: "m1" });
    expect(eight).toMatchObject({ code: 1, err: expect.stringMatching(/^VLLM_BASE_URL holds an API key/) });
  });

  // Listing failure text is scrubbed of header values.
  test("the listing failure text is scrubbed of header values", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.env["GW_TOKEN"] = "gwvalue7";
    c.fake.models = new ModelListError("rejected gwvalue7");
    const fake = fakeTerminal(["claude-x"]);
    const result = await runAdd(c, "anthropic", { header: ["X-G=GW_TOKEN"] }, { terminal: fake.terminal });
    expect(result.code).toBe(0);
    expect(result.out).toContain("(rejected [REDACTED])");
    expect(result.output).not.toContain("gwvalue7");
  });

  test("a SIGINT during the reply check cancels the setup and saves nothing", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.chat.hang = true;
    const signals = new EventEmitter();
    const io = fakeIo({ env: c.env });
    const running = connection(addWords("anthropic", { model: "claude-x" }), io, { ...c.deps, signals });
    while (c.chat.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    signals.emit("SIGINT");
    expect(await running).toEqual({ code: 1, out: USING, err: `${CANCELLED}\n` });
    expect(signals.listenerCount("SIGINT")).toBe(0);
    expect(existsSync(c.path)).toBe(false);
  });

  test("a SIGINT during the listing cancels the setup before any prompt and saves nothing", async () => {
    const c = checks();
    c.env["ANTHROPIC_API_KEY"] = "private-key";
    c.fake.wait = true;
    const signals = new EventEmitter();
    const fake = fakeTerminal([]);
    const io = fakeIo({ env: c.env });
    const running = connection(addWords("anthropic"), io, { ...c.deps, terminal: fake.terminal, signals });
    while (c.fake.listings.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    signals.emit("SIGINT");
    expect(await running).toEqual({ code: 1, out: USING, err: `${CANCELLED}\n` });
    expect(c.fake.listingSignals[0]?.aborted).toBe(true);
    expect(fake.asked).toEqual([]);
    expect(c.answers()).toEqual([]);
    expect(existsSync(c.path)).toBe(false);
  });
});

describe("a login checked before it is saved", () => {
  const USING = "Using the anthropic key in ANTHROPIC_API_KEY\n";
  const SAVED = `${USING}Saved connection anthropic: anthropic, api_key, model unlisted, endpoint https://api.anthropic.com\n`;

  /** `checks` with a key, a `TMPDIR` that isn't there, and a signal source. */
  function staged() {
    const setup = checks();
    const signals = new EventEmitter();
    Object.assign(setup.env, { TMPDIR: join(tmp, "missing"), ANTHROPIC_API_KEY: "private-key" });
    /** Sign in to anthropic with a model it doesn't list, so the model must answer. */
    const signIn = (io = fakeIo({ env: setup.env })) =>
      connection(addWords("anthropic", { model: "unlisted" }), io, { ...setup.deps, signals });
    return { ...setup, signals, signIn };
  }

  test("is held in a private folder beside the store while its model answers, then saved and the folder removed", async () => {
    const setup = staged();
    const seen: unknown[] = [];
    let path = "";
    setup.chat.build = async () => {
      const [folder, ...others] = loginFolders(setup.path);
      path = join(dirname(setup.path), folder!);
      seen.push(others, statSync(path).mode & 0o777, statSync(join(path, "auth.json")).mode & 0o777, existsSync(setup.path));
    };
    expect(await setup.signIn()).toMatchObject({ code: 0, err: "" });
    expect(seen).toEqual([[], 0o700, 0o600, false]);
    expect(setup.chat.built[0]!.path).toBe(join(path, "auth.json"));
    expect(loginFolders(setup.path)).toEqual([]);
    expect(((await savedSecret(setup.store, "anthropic")) as ApiKeyCredentials).apiKey).toBe("private-key");
  });

  test("a listed model is not asked, and its login leaves no folder either", async () => {
    const setup = staged();
    setup.fake.models = ["unlisted"];
    expect(await setup.signIn()).toMatchObject({ code: 0, err: "" });
    expect(setup.chat.built).toEqual([]);
    expect(loginFolders(setup.path)).toEqual([]);
  });

  test("a failed check leaves the store as it was and removes the folder", async () => {
    const setup = staged();
    await seedLogin(setup.path, { provider: "anthropic", key: "old-key", model: "claude-test" });
    const before = readFileSync(setup.path);
    setup.chat.failure = named("ProviderError", "refused");
    expect(await setup.signIn()).toEqual({
      code: 1,
      out: USING,
      err: "The model didn't answer: ProviderError: refused; the previous login is unchanged\n",
    });
    expect(readFileSync(setup.path)).toEqual(before);
    expect(loginFolders(setup.path)).toEqual([]);
  });

  test.each(["SIGINT", "SIGTERM", "SIGHUP"])("%s during the check leaves the store as it was and removes the folder", async (name) => {
    const setup = staged();
    await seedLogin(setup.path, { provider: "anthropic", key: "old-key", model: "claude-test" });
    const before = readFileSync(setup.path);
    setup.chat.hang = true;
    const running = setup.signIn();
    while (setup.chat.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    expect(loginFolders(setup.path)).toHaveLength(1);
    setup.signals.emit(name);
    expect(await running).toEqual({ code: 1, out: USING, err: `${CANCELLED}\n` });
    expect(readFileSync(setup.path)).toEqual(before);
    expect(loginFolders(setup.path)).toEqual([]);
    expect(setup.signals.eventNames()).toEqual([]);
  });

  test("a stop removes the folder before it takes the listeners off, when a second signal ends the process", async () => {
    const setup = staged();
    setup.chat.hang = true;
    const running = setup.signIn();
    while (setup.chat.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    const left: number[] = [];
    setup.signals.on("removeListener", () => left.push(filesWith(tmp, "private-key").length));
    expect(filesWith(tmp, "private-key")).toHaveLength(1);
    setup.signals.emit("SIGINT");
    expect(left).toEqual([0, 0, 0]);
    expect(await running).toMatchObject({ code: 1, err: `${CANCELLED}\n` });
  });

  test("a second signal, as soon as it can end the process, finds no login left", async () => {
    // Lists one model, and never answers the prompt sent to another.
    let asked = () => {};
    const waiting = new Promise<void>((resolve) => (asked = resolve));
    const server = createServer((request, response) => {
      if (request.method === "GET") response.end('{"object": "list", "data": [{"id": "listed"}]}');
      else asked();
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const preload = join(tmp, "preload.mjs");
    // Bun's process emits no `removeListener`.
    writeFileSync(
      preload,
      "const off = process.off;\n" +
        "process.off = function (name, listener) {\n" +
        "  off.call(this, name, listener);\n" +
        '  if (name === "SIGTERM") process.kill(process.pid, name);\n' +
        "  return this;\n" +
        "};\n",
    );
    const bun = process.versions.bun !== undefined;
    const flags = bun ? ["--no-install", "--no-env-file", "--preload", preload] : ["--import", pathToFileURL(preload).href];
    const bin = fileURLToPath(new URL("../../src/cli/bin.ts", import.meta.url));
    const args = ["connection", "add", "work", "--provider", "vllm", "--api-key-env", "WORK_KEY", "--model", "unlisted"];
    const env = {
      PATH: process.env["PATH"],
      HOME: tmp,
      TMPDIR: tmp,
      YIAN_AUTH_FILE: join(tmp, "auth", "auth.json"),
      VLLM_BASE_URL: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
      WORK_KEY: "private-key",
    };
    const child = spawn(process.execPath, [...flags, bin, ...args], { cwd: tmp, env, stdio: "ignore", timeout: 20_000 });
    const ended = once(child, "exit");
    try {
      await Promise.race([waiting, ended]);
      expect([child.exitCode, filesWith(tmp, "private-key").length]).toEqual([null, 1]);
      child.kill("SIGINT");
      expect(await ended).toEqual([null, "SIGTERM"]);
      expect(filesWith(tmp, "private-key")).toEqual([]);
    } finally {
      child.kill("SIGKILL");
      server.closeAllConnections();
      server.close();
    }
  }, 30_000);

  test("a stop before the check writes the login nowhere", async () => {
    const setup = staged();
    const make = fs.mkdtempSync;
    const written: string[] = [];
    const spies = [
      spyOn(fs, "mkdtempSync").mockImplementation(((prefix: string) => {
        setup.signals.emit("SIGINT");
        return make(prefix);
      }) as typeof fs.mkdtempSync),
      spyOn(fs, "rmSync").mockImplementation((path) => void written.push(...readdirSync(path as string))),
    ];
    try {
      expect(await setup.signIn()).toEqual({ code: 1, out: USING, err: `${CANCELLED}\n` });
      expect(spies.map((spy) => spy.mock.calls.length)).toEqual([1, 1]);
    } finally {
      for (const spy of spies) spy.mockRestore();
    }
    // Only the sign-in's lock.
    expect(written).toEqual([expect.stringMatching(/^login\..+\.lock$/)]);
    expect(existsSync(setup.path)).toBe(false);
  });

  test("a stop once it is saved still says so, with exit 0", async () => {
    const setup = staged();
    const rename = fs.renameSync;
    const spy = spyOn(fs, "renameSync").mockImplementation((...args) => {
      rename(...args);
      if (args[1] === setup.path) setup.signals.emit("SIGINT");
    });
    try {
      const out = `${SAVED}Default connection: anthropic\n`;
      expect(await setup.signIn()).toEqual({ code: 0, out, err: "" });
    } finally {
      spy.mockRestore();
    }
    expect(loginFolders(setup.path)).toEqual([]);
  });

  test("a folder that can't be made fails the sign-in before anything is asked or sent", async () => {
    const setup = staged();
    const spy = spyOn(fs, "mkdtempSync").mockImplementation(() => {
      throw Object.assign(new Error("ENOSPC: no space left on device, mkdtemp"), { code: "ENOSPC" });
    });
    const device = ["add", "openai", "--login", "device"];
    const err = "Could not access private credential storage\n";
    try {
      expect(await setup.signIn()).toEqual({ code: 1, out: "", err });
      const io = fakeIo({ env: setup.env });
      expect(await connection(device, io, setup.deps)).toEqual({ code: 1, out: "", err });
      const lines = await connection([...device, "--json"], fakeIo({ env: setup.env }), setup.deps);
      expect(lines.code).toBe(1);
      expect(JSON.parse(lines.out)).toMatchObject({ event: "error", error: { message: err.trimEnd() } });
    } finally {
      spy.mockRestore();
    }
    expect([setup.fake.listings, setup.service.calls, existsSync(setup.path)]).toEqual([[], [], false]);
  });

  test("a sign-in removes the folder a killed one left an hour ago, and leaves one in use", async () => {
    const setup = staged();
    const [old, recent] = ["aB3xY9", "aB3xY8"].map((suffix) => loginFolder(setup.path, suffix));
    for (const folder of [old!, recent!]) {
      mkdirSync(folder, { recursive: true, mode: 0o700 });
      writeFileSync(join(folder, "auth.json"), "private-old");
    }
    for (const [folder, minutes] of [[old!, 61], [recent!, 5]] as const) {
      const at = Date.now() / 1000 - minutes * 60;
      fs.utimesSync(folder, at, at);
    }
    // Removed first, so a sign-in that fails has removed it too.
    setup.chat.failure = named("ProviderError", "refused");
    expect((await setup.signIn()).code).toBe(1);
    expect(loginFolders(setup.path)).toEqual([basename(recent!)]);
  });

  test.each([0, 61])("a user's own .login- folders stay, %p minutes old, whatever removes sign-ins' ones", async (minutes) => {
    const setup = staged();
    const users = [".login-backup", ".login-config", ".login-assets"].map((name) => join(dirname(setup.path), name));
    const mine = () => {
      for (const folder of users) {
        mkdirSync(folder, { recursive: true, mode: 0o700 });
        writeFileSync(join(folder, "keep"), "mine");
        fs.utimesSync(folder, Date.now() / 1000 - minutes * 60, Date.now() / 1000 - minutes * 60);
      }
    };
    const io = () => fakeIo({ env: setup.env });
    const commands: (() => Promise<{ code: number }>)[] = [
      () => setup.signIn(),
      () => connection(["add", "work", "--provider", "anthropic", "--model", "unlisted"], io(), setup.deps),
      () => connection(["remove", "--all"], io()),
      // With no store there.
      () => connection(["remove", "--all"], io()),
    ];
    for (const command of commands) {
      mine();
      expect((await command()).code).toBe(0);
      expect(users.map((folder) => readFileSync(join(folder, "keep"), "utf8"))).toEqual(["mine", "mine", "mine"]);
    }
  });

  test("remove --all of another store leaves a sign-in in progress to save", async () => {
    const setup = staged();
    const other = join(dirname(setup.path), "other.json");
    await new ConnectionStore(other).add("work", { provider: "xai", credentials: new ApiKeyCredentials("k"), model: "m" });
    mkdirSync(loginFolder(other, "aB3xY9"), { mode: 0o700 });
    setup.chat.build = async () => {
      const { code } = await connection(["remove", "--all", "--auth-file", other], fakeIo({ env: setup.env }));
      expect([code, existsSync(other), loginFolders(other), loginFolders(setup.path).length]).toEqual([0, false, [], 1]);
    };
    expect(await setup.signIn()).toMatchObject({ code: 0, err: "" });
    expect(setup.store.get("anthropic")?.model).toBe("unlisted");
  });

  test.each([false, true])("a sign-in whose login another command deletes during its check says so (check fails: %p)", async (fails) => {
    const setup = staged();
    await setup.store.add("work", { provider: "xai", credentials: new ApiKeyCredentials("k"), model: "m" });
    if (fails) setup.chat.failure = named("AuthError", "There is no connection 'anthropic'");
    setup.chat.build = async () => {
      const { out } = await connection(["remove", "--all"], fakeIo({ env: setup.env }));
      expect(out).toContain("Removed what an unfinished sign-in left beside it\n");
    };
    expect(await setup.signIn()).toEqual({
      code: 1,
      out: USING,
      err: "Another command deleted this login while it was checked, so it isn't saved; sign in again\n",
    });
    expect([existsSync(setup.path), loginFolders(setup.path)]).toEqual([false, []]);
  });

  test("a folder removed while the sign-in waits is made again, private, and removed", async () => {
    const setup = staged();
    const modes: number[] = [];
    const { listModels } = setup.deps;
    setup.deps.listModels = async (...args) => {
      const path = join(dirname(setup.path), loginFolders(setup.path)[0]!);
      rmSync(path, { recursive: true });
      setup.chat.build = async () => void modes.push(statSync(path).mode & 0o777);
      return listModels!(...args);
    };
    expect(await setup.signIn()).toMatchObject({ code: 0, err: "" });
    expect(modes).toEqual([0o700]);
    expect(loginFolders(setup.path)).toEqual([]);
  });

  test("a folder that can't be removed is named, and the login is saved", async () => {
    const setup = staged();
    const spy = spyOn(fs, "rmSync").mockImplementation(() => {
      throw Object.assign(new Error("ENOTEMPTY: directory not empty, rmdir"), { code: "ENOTEMPTY", syscall: "rmdir" });
    });
    let result: Awaited<ReturnType<typeof setup.signIn>>;
    try {
      result = await setup.signIn();
    } finally {
      spy.mockRestore();
    }
    const folder = join(dirname(setup.path), loginFolders(setup.path)[0]!);
    expect(result).toMatchObject({
      code: 0,
      err: `Couldn't remove ${folder}, which may hold the login (Directory not empty); delete it\n`,
    });
    expect(setup.store.get("anthropic")?.model).toBe("unlisted");
  });

  const TAKEN = "'anthropic' is a connection of openai; remove it first, or save this one under another name\n";

  test("another provider's connection of that name is refused before anything is sent", async () => {
    const setup = staged();
    await setup.store.add("anthropic", { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "gpt" });
    const before = readFileSync(setup.path);
    expect(await setup.signIn()).toEqual({ code: 1, out: "", err: TAKEN });
    expect(setup.fake.listings).toEqual([]);
    expect(readFileSync(setup.path)).toEqual(before);
  });

  test("another provider's connection saved under that name during the check stays", async () => {
    const setup = staged();
    setup.chat.build = async () => {
      await setup.store.add("anthropic", { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "gpt" });
    };
    expect(await setup.signIn()).toEqual({ code: 1, out: USING, err: TAKEN });
    expect(setup.store.get("anthropic")?.provider).toBe("openai");
    expect(loginFolders(setup.path)).toEqual([]);
  });

  test("a save says so when runs on the provider use another connection, its default", async () => {
    const setup = staged();
    const claude = { provider: "anthropic", credentials: new ApiKeyCredentials("k"), model: "claude-test" };
    await setup.store.add("work", claude);
    const uses = "Runs on anthropic use its default connection 'work', not 'anthropic'; ";
    expect((await setup.signIn()).out).toBe(`${SAVED}${uses}switch with \`yian connection default anthropic\`\n`);
    // The default is another provider's, which the switch must not change.
    await setup.store.add("gpt", { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "gpt" }, { makeDefault: true });
    expect((await setup.signIn()).out).toBe(
      `${SAVED}It replaces the one saved before and keeps its id\n${uses}switch with \`yian connection default anthropic --provider-only\`\n`,
    );
  });
});

/**
 * Run `yian connection ARGV` as its spec parses it and return its exit code and output; a usage error
 * gives code 2 and its message on stderr, as `cli/index.ts` prints it after the usage.
 */
async function connection(argv: string[], io: ReturnType<typeof fakeIo>, deps?: AuthDeps) {
  const { spec, load } = COMMANDS[`connection ${argv[0]}`]!;
  const handler = (await load()) as Handler<AuthDeps>;
  const parsed: Handler<AuthDeps> = async () => handler(parseCommand(spec, argv.slice(1)) as ParsedArgs, io.io, deps);
  return run(parsed, jsonArgs(false), io);
}

/** `checks` without its environment's keys and defaults, and `add`, `yian connection add` on it. */
function adding(env: Record<string, string> = {}) {
  const setup = checks();
  for (const name of Object.keys(setup.env)) delete setup.env[name];
  Object.assign(setup.env, { YIAN_AUTH_FILE: setup.path, ...env });
  const add = (argv: string[], deps: AuthDeps = {}) =>
    connection(["add", ...argv], fakeIo({ env: setup.env }), { ...setup.deps, ...deps });
  return { ...setup, add };
}

/** A secret no output may show, in the shape a key is pasted. */
const PASTED = "sk-Pasted-SECRET";

describe("connection add", () => {
  const OPENAI = "https://api.openai.com/v1";
  const ANTHROPIC = "https://api.anthropic.com";

  test("saves an API key with its settings under a name of its own, and says what it saved", async () => {
    const c = adding({ WORK_KEY: "private-key", GATEWAY: "private-gateway" });
    const result = await c.add([
      ...["work", "--provider", "openai", "--method", "api_key", "--api-key-env", "WORK_KEY"],
      ...["--endpoint", "https://eu.example/v1", "--organization", "org-1", "--project", "proj-1"],
      ...["--header", "X-Gateway=GATEWAY", "--model", "gpt-test"],
    ]);
    expect(result).toEqual({
      code: 0,
      out:
        "Using the openai key in WORK_KEY\n" +
        "Saved connection work: openai, api_key, model gpt-test, endpoint https://eu.example/v1, " +
        "organization org-1, project proj-1, headers X-Gateway\n" +
        "Default connection: work\n",
      err: "",
    });
    expect(c.service.settings).toEqual([
      {
        apiKey: "private-key",
        headers: [["X-Gateway", "private-gateway"]],
        organization: "org-1",
        project: "proj-1",
        endpoint: "https://eu.example/v1",
      },
    ]);
    expect(JSON.parse(readFileSync(c.path, "utf8"))).toEqual({
      version: 2,
      connections: {
        work: {
          id: expect.stringMatching(/^c_[0-9a-f]{32}$/),
          provider: "openai",
          method: "api_key",
          endpoint: "https://eu.example/v1",
          model: "gpt-test",
          organization: "org-1",
          project: "proj-1",
          credentials: { api_key: "private-key", headers: { "X-Gateway": "private-gateway" } },
        },
      },
      default: "work",
      provider_defaults: { openai: "work" },
    });
    expect(loginFolders(c.path)).toEqual([]);
  });

  test("the provider is NAME when NAME is one, else asked for", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key", XAI_API_KEY: "private-key" });
    expect(await c.add(["anthropic", "--model", "m1"])).toMatchObject({ code: 0, err: "" });
    const terminal = fakeTerminal(["xai"]);
    expect(await c.add(["grok", "--model", "m1"], { terminal: terminal.terminal })).toMatchObject({ code: 0, err: "" });
    expect(terminal.asked).toEqual([
      { kind: "choice", label: "Provider:", choices: [...SUPPORTED_LLM_PROVIDERS], initial: "openai" },
    ]);
    expect(terminal.closed()).toBe(1);
    expect(await c.add(["claude", "--provider", "Anthropic", "--model", "m1"])).toMatchObject({ code: 0, err: "" });
    expect(c.store.list().map(({ name, provider }) => [name, provider])).toEqual([
      ["anthropic", "anthropic"],
      ["claude", "anthropic"],
      ["grok", "xai"],
    ]);
    expect(await c.add(["other", "--model", "m1"])).toEqual({
      code: 1,
      out: "",
      err: "Authentication needs --provider when no interactive terminal is available\n",
    });
  });

  test("a key comes from the provider's variable, else from a hidden prompt", async () => {
    const c = adding();
    const terminal = fakeTerminal(["private-typed"]);
    const typed = await c.add(["anthropic", "--model", "m1"], { terminal: terminal.terminal });
    expect(typed).toMatchObject({ code: 0, err: "" });
    expect(typed.out).not.toContain("Using the");
    expect(terminal.asked).toEqual([{ kind: "text", label: "anthropic API key:", secret: true }]);
    c.env["GEMINI_API_KEY"] = "private-gemini";
    expect((await c.add(["google", "--model", "m1"])).out).toStartWith("Using the google key in GEMINI_API_KEY\n");
    expect(c.fake.listings.map(([provider, key]) => [provider, key])).toEqual([
      ["anthropic", "private-typed"],
      ["google", "private-gemini"],
    ]);
    expect(await c.add(["xai", "--model", "m1"])).toMatchObject({
      code: 1,
      err: "Set XAI_API_KEY before API-key setup, or run in an interactive terminal\n",
    });
  });

  test("a header's value comes from its variable, else from a hidden prompt", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key", TOKEN: "private-a" });
    const terminal = fakeTerminal(["private-b"]);
    const argv = ["anthropic", "--model", "m1", "--header", "X-A=TOKEN", "--header", "X-B"];
    const result = await c.add(argv, { terminal: terminal.terminal });
    expect(result).toMatchObject({ code: 0, err: "" });
    expect(result.out).not.toContain("private-");
    expect(terminal.asked).toEqual([{ kind: "text", label: "X-B header value:", secret: true }]);
    expect(c.fake.listingHeaders).toEqual([{ "X-A": "private-a", "X-B": "private-b" }]);
    expect((await c.add(argv)).err).toContain("--header NAME reads its value from a hidden prompt, which needs a terminal");
  });

  test.each<[string, string[], string, string | null]>([
    ["openai, a key's variable", ["openai", "--api-key-env", "KEY"], "api_key", "api_key"],
    ["openai, a header", ["openai", "--header", "X-A=KEY"], "api_key", "api_key"],
    ["openai, an organization", ["openai", "--organization", "org-1"], "api_key", "api_key"],
    ["openai, a project", ["openai", "--project", "proj-1"], "api_key", "api_key"],
    ["openai, an endpoint", ["openai", "--endpoint", "https://gw.example/v1"], "api_key", "api_key"],
    ["openai, a login", ["openai", "--login", "browser"], "subscription", "subscription"],
    ["anthropic", ["anthropic"], "api_key", "api_key"],
    ["ollama", ["ollama"], "none", "none"],
    ["vllm with a key", ["vllm"], "api_key", null],
    ["vllm with --method none, its key unread", ["vllm", "--method", "none"], "none", "none"],
  ])("without --method, %s picks the method", async (_, argv, method) => {
    const c = adding({ KEY: "private-key", OPENAI_API_KEY: "private-key", ANTHROPIC_API_KEY: "private-key", VLLM_API_KEY: "private-key" });
    c.fake.models = ["gpt-test"];
    const result = await c.add([...argv, "--model", "gpt-test"]);
    expect(result).toMatchObject({ code: 0 });
    expect(c.store.get(argv[0]!)?.method).toBe(method as "api_key");
  });

  test("vllm without a key asks for none off a terminal, and --method api_key needs one", async () => {
    const c = adding();
    expect(await c.add(["vllm", "--model", "m1"])).toMatchObject({ code: 0, err: "" });
    expect(c.store.get("vllm")?.method).toBe("none");
    expect(await c.add(["vllm", "--model", "m1", "--method", "api_key"])).toMatchObject({
      code: 1,
      err: "Set VLLM_API_KEY before API-key setup, or run in an interactive terminal\n",
    });
  });

  const PROVIDERS = SUPPORTED_LLM_PROVIDERS.join(", ");
  const NAMES = "A connection name has 1 to 32 lowercase letters, digits and hyphens, and starts and ends with a letter or digit";
  const BASE = "must be a lowercase https:// or http:// URL of a host, an optional port, and a path, without credentials, query, or fragment";
  const HTTPS = "must use https; http is allowed only for localhost, 127.0.0.1, and ::1";
  // No message shows what was given: a mistyped option may put a key there.
  test.each<[string, string[], string]>([
    ["an env: name", ["env:OPENAI_API_KEY"], "Connection names starting with env: are reserved for environment keys"],
    ["a bad name", [PASTED], NAMES],
    ["a name that is the key of a variable", ["private-key", "--provider", "ollama"], "A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short name of your own"],
    ["an unknown provider", ["work", "--provider", PASTED], `--provider is one of: ${PROVIDERS}`],
    ["an unknown method", ["openai", "--method", PASTED], "--method is one of: api_key, subscription, none"],
    ["a hyphen in a method", ["openai", "--method", "api-key"], "--method is one of: api_key, subscription, none"],
    ["a method the provider lacks", ["anthropic", "--method", "subscription"], "anthropic has no subscription login; it takes api_key"],
    ["no method for openai", ["openai", "--method", "none"], "openai has no none login; it takes api_key or subscription"],
    ["a key for ollama", ["ollama", "--api-key-env", "SET"], "ollama has no api_key login; it takes none"],
    ["a header for ollama", ["ollama", "--header", "X-A=SET"], "ollama has no api_key login; it takes none"],
    ["a login for another provider", ["xai", "--login", "browser"], "xai has no subscription login; it takes api_key"],
    ["an unknown login", ["openai", "--login", PASTED], "Choose --login browser or --login device"],
    ["a login for a key", ["openai", "--method", "api_key", "--login", "device"], "--login applies to subscription authentication"],
    ["a key's variable for a subscription", ["openai", "--method", "subscription", "--api-key-env", "SET"], "--api-key-env applies to API-key authentication"],
    ["a key's variable without a key", ["vllm", "--method", "none", "--api-key-env", "SET"], "--api-key-env applies to API-key authentication"],
    ["a header without a key", ["vllm", "--method", "none", "--header", "X-A=SET"], "--header applies to API-key authentication"],
    ["a header for a subscription", ["openai", "--method", "subscription", "--header", "X-A=SET"], "--header applies to API-key authentication"],
    ["an endpoint for a subscription", ["openai", "--login", "device", "--endpoint", OPENAI], "A subscription has one endpoint, so it takes no --endpoint"],
    ["an organization for a subscription", ["openai", "--login", "device", "--organization", "org-1"], "--organization and --project apply to API-key authentication"],
    ["a project for another provider", ["xai", "--project", "proj-1"], "--organization and --project apply only to openai"],
    ["an unset --api-key-env", ["anthropic", "--api-key-env", PASTED], "The environment variable given for --api-key-env is not set"],
    ["an empty --api-key-env", ["anthropic", "--api-key-env", " "], "--api-key-env needs an environment variable name"],
    ["an unset header variable", ["anthropic", "--header", `X-A=${PASTED}`], "The environment variable given for --header is not set"],
    ["userinfo in the endpoint", ["anthropic", "--endpoint", `https://user:${PASTED}@gw.example`], `--endpoint ${BASE}`],
    ["a query in the endpoint", ["anthropic", "--endpoint", `https://gw.example/?key=${PASTED}`], `--endpoint ${BASE}`],
    ["a fragment in the endpoint", ["anthropic", "--endpoint", `https://gw.example/#${PASTED}`], `--endpoint ${BASE}`],
    ["plain http for a key", ["anthropic", "--endpoint", "http://gw.example"], `--endpoint ${HTTPS}`],
    ["plain http for openai", ["openai", "--endpoint", "http://gw.example/v1"], `--endpoint ${HTTPS}`],
    ["plain http for vllm's key", ["vllm", "--endpoint", "http://gpu-box:8000/v1"], `--endpoint ${HTTPS}`],
    ["userinfo for ollama", ["ollama", "--endpoint", `http://user:${PASTED}@box:11434`], `--endpoint ${BASE}`],
  ])("refuses %s, sending and saving nothing", async (_, argv, message) => {
    const c = adding({ SET: "private-key", ANTHROPIC_API_KEY: "private-key", OPENAI_API_KEY: "private-key", VLLM_API_KEY: "private-key" });
    expect(await c.add([...argv, "--model", "m1"])).toEqual({
      code: 1,
      // vLLM's key decides what its endpoint may be, so it is read first.
      out: argv[0] === "vllm" && argv[1] === "--endpoint" ? "Using the vllm key in VLLM_API_KEY\n" : "",
      err: `${message}\n`,
    });
    const json = await c.add([...argv, "--model", "m1", "--json"]);
    expect(JSON.parse(json.out)).toMatchObject({ error: { code: "connection.failed", message } });
    for (const { out, err } of [await c.add([...argv, "--model", "m1"]), json]) {
      expect(out + err).not.toContain("SECRET");
      expect(out + err).not.toContain("private-");
    }
    expect([c.fake.listings, c.service.calls, c.chat.built]).toEqual([[], [], []]);
    expect([existsSync(c.path), loginFolders(c.path)]).toEqual([false, []]);
  });

  test("no option takes a secret, and one put where it doesn't belong is never shown", async () => {
    // Every option, each with a pasted key as its value. A new one fails here until it is sorted.
    const refused = ["provider", "method", "login", "endpoint", "api-key-env", "api-version"];
    // Not secrets: shown in a listing. A header's value is one, and its variable may be a pasted one.
    const shown = ["header", "model", "organization", "project", "auth-file"];
    const flags = ["default", "json"];
    const { options } = COMMANDS["connection add"]!.spec;
    expect(options.map(({ name }) => name).sort()).toEqual([...refused, ...shown, ...flags].sort());
    expect(options.filter(({ type }) => type === "boolean").map(({ name }) => name).sort()).toEqual(flags);
    for (const argv of [
      ...refused.map((name) => ["openai", `--${name}`, PASTED]),
      ...refused.map((name) => ["openai", `--${name}=${PASTED}`]),
      ["openai", "--header", `X-A=${PASTED}`],
      ["openai", "--header", PASTED],
      ["openai", "--header", `${PASTED}=`],
      ["openai", "--header", `${PASTED}=UNSET`],
      ["openai", "--header", `${PASTED}=BAD`],
      ["openai", "--header", `${PASTED}=OPENAI_API_KEY`, "--header", `${PASTED}=OPENAI_API_KEY`],
      ["openai", "--header", `X-A: ${PASTED}`],
      ["openai", "--header", `Bearer ${PASTED}=`],
      ["openai", "--endpoint", `https://${PASTED}@gw.example/v1`],
      [PASTED],
      ["openai", PASTED],
      ["openai", "--default", PASTED],
      ["openai", "--json", PASTED],
      ["openai", `--json=${PASTED}`],
      ["openai", "--api-key", PASTED],
      ["openai", `--api-key=${PASTED}`],
      ["openai", "--key", PASTED, "--model", "m1"],
      ["azure", "--endpoint", "https://r.openai.azure.com/", "--api-version", PASTED],
    ]) {
      for (const also of [[], ["--json"]]) {
        const c = adding({ OPENAI_API_KEY: "private-key", BAD: "private\nbad" });
        const { code, out, err } = await c.add([...argv, ...also]);
        expect([argv, code === 1 || code === 2]).toEqual([argv, true]);
        expect(out + err).not.toContain(PASTED);
        expect(existsSync(c.path)).toBe(false);
        rmSync(join(tmp, "auth"), { recursive: true });
      }
    }
  });

  const IN_ENDPOINT = "The endpoint contains an API key, which run logs would show; leave the key out of it\n";
  const IN_HEADER =
    "A --header contains the API key, which run logs would show; give the header's name, and its value at the " +
    "prompt or in a variable\n";
  test.each<[string, string[], Record<string, string>, string]>([
    ["--endpoint", ["xai", "--endpoint", `https://gw.example/${PASTED}/v1`], {}, IN_ENDPOINT],
    ["--endpoint, percent-encoded", ["xai", "--endpoint", `https://gw.example/${PASTED.replaceAll("-", "%2d")}/v1`], {}, IN_ENDPOINT],
    ["--endpoint's host", ["xai", "--endpoint", `https://${PASTED}.gw.example/v1`], {}, IN_ENDPOINT],
    ["openai's --endpoint", ["openai", "--method", "api_key", "--endpoint", `https://gw.example/${PASTED}`], {}, IN_ENDPOINT],
    ["azure's --endpoint", ["azure", "--endpoint", `https://r.example/x${PASTED}`], { OPENAI_API_VERSION: "v" }, IN_ENDPOINT],
    ["the endpoint's variable", ["anthropic"], { ANTHROPIC_BASE_URL: `https://gw.example/${PASTED}` }, IN_ENDPOINT],
    ["openai's endpoint variable", ["openai", "--method", "api_key"], { OPENAI_BASE_URL: `https://gw.example/${PASTED}` }, IN_ENDPOINT],
    ["a header's name", ["openai", "--method", "api_key", "--header", `${PASTED}=GATEWAY`], { GATEWAY: "g" }, IN_HEADER],
    ["a name to prompt for", ["xai", "--header", "X-A=GATEWAY", "--header", `x-${PASTED}`], { GATEWAY: "g" }, IN_HEADER],
    ["a header's variable", ["xai", "--header", `X-A=${PASTED}`], { [PASTED]: "g" }, IN_HEADER],
  ])("the key itself in %s is refused before anything is sent, and never shown", async (_, argv, env, message) => {
    const model = argv[0] === "openai" ? "gpt-test" : "m1";
    for (const prompted of [false, true]) {
      for (const also of [[], ["--json"]]) {
        const c = adding({ ...env, ...(prompted ? {} : { KEY: PASTED }) });
        const { terminal } = fakeTerminal(prompted ? [PASTED] : []);
        const key = prompted ? [] : ["--api-key-env", "KEY"];
        const { code, out, err } = await c.add([...argv, ...key, "--model", model, ...also], { terminal });
        expect([code, also.length > 0 ? `${JSON.parse(out).error.message}\n` : err]).toEqual([1, message]);
        expect(out + err).not.toContain(PASTED);
        expect([c.fake.listings, c.service.calls, c.chat.built]).toEqual([[], [], []]);
        expect([existsSync(c.path), loginFolders(c.path)]).toEqual([false, []]);
        rmSync(join(tmp, "auth"), { recursive: true });
      }
    }
  });

  test("a key of another variable or login in --endpoint is refused before a key is asked for; one yian doesn't have can't be", async () => {
    const c = adding({ KEY: "private-key", ANTHROPIC_API_KEY: PASTED });
    c.fake.models = ["m1"];
    expect(await c.add(["team", "--provider", "xai", "--api-key-env", "KEY", "--model", "m1"])).toMatchObject({ code: 0 });
    const at = (shown: string) => c.add(["xai", "--endpoint", `https://gw.example/${shown}/v1`, "--api-key-env", "OTHER", "--model", "m1"]);
    c.env["OTHER"] = "another-key";
    const listed = c.fake.listings.length;
    for (const shown of [PASTED, encodeURIComponent(PASTED).replace("-", "%2D"), "private-key", "private%2Dkey"]) {
      expect(await at(shown)).toEqual({ code: 1, out: "", err: IN_ENDPOINT });
    }
    expect(c.fake.listings).toHaveLength(listed);
    expect(await at("unknown-key")).toMatchObject({ code: 0, err: "" });
  });

  test("a URL variable that holds a saved login's key is never shown, in the list or after a change", async () => {
    const c = adding({ KEY: "private-key", VLLM_BASE_URL: "https://gw.example/private%2Dkey/v1" });
    c.fake.models = ["m1"];
    expect(await c.add(["team", "--provider", "xai", "--api-key-env", "KEY", "--model", "m1"])).toMatchObject({ code: 0 });
    const local = () => c.add(["vllm", "--method", "none", "--endpoint", "http://gpu-box:8000/v1", "--model", "m1"]);
    expect(await local()).toMatchObject({ code: 0 });
    for (const argv of [["list"], ["list", "--json"], ["remove", "vllm"]]) {
      const { code, out, err } = await connection(argv, fakeIo({ env: c.env }), c.deps);
      expect([argv, code, err]).toEqual([argv, 0, ""]);
      expect(out).toContain("The environment connection env:VLLM_BASE_URL can't be used: VLLM_BASE_URL holds an API key, which run logs would show");
      expect(out).not.toContain("gw.example");
    }
    // No run could use it, so none of the provider's has a connection now.
    expect(await local()).toMatchObject({ code: 0 });
    const { out } = await connection(["remove", "vllm", "--json"], fakeIo({ env: c.env }), c.deps);
    expect(JSON.parse(out)).toMatchObject({ ok: true, provider_uses: null });
  });

  test("a common name is saved though a variable holds it as a local server's dummy key", async () => {
    const c = adding({ OPENAI_API_KEY: "ollama" });
    expect(await c.add(["ollama", "--model", "m1"])).toMatchObject({ code: 0, err: "" });
    expect(c.store.get("ollama")?.method).toBe("none");
  });

  test.each<[string, string[], Record<string, string>, string]>([
    ["--endpoint", ["xai", "--endpoint", "https://gw.example/v1"], {}, "https://gw.example/v1"],
    ["--endpoint over the variable", ["anthropic", "--endpoint", "https://gw.example"], { ANTHROPIC_BASE_URL: "https://env.example" }, "https://gw.example"],
    ["the provider's variable", ["anthropic"], { ANTHROPIC_BASE_URL: "https://env.example" }, "https://env.example"],
    ["the provider's own", ["anthropic"], {}, ANTHROPIC],
    ["openai's variable", ["openai", "--method", "api_key"], { OPENAI_BASE_URL: "https://env.example/v1" }, "https://env.example/v1"],
    ["a local server over plain http", ["xai", "--endpoint", "http://localhost:4000/v1"], {}, "http://localhost:4000/v1"],
    ["a keyless server over plain http", ["vllm", "--method", "none", "--endpoint", "http://gpu-box:8000/v1"], {}, "http://gpu-box:8000/v1"],
    ["ollama's, as runs read it", ["ollama", "--endpoint", "http://gpu-box:11434/v1/"], {}, "http://gpu-box:11434"],
    ["--endpoint over azure's variable", ["azure", "--endpoint", "https://q.openai.azure.com/"], { OPENAI_API_VERSION: "v", AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com/" }, "https://q.openai.azure.com/"],
    ["azure's variable", ["azure"], { OPENAI_API_VERSION: "v", AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com/" }, "https://r.openai.azure.com/"],
  ])("checks and saves the login at %s", async (_, argv, env, endpoint) => {
    const keys = { XAI_API_KEY: "k", ANTHROPIC_API_KEY: "k", OPENAI_API_KEY: "k", AZURE_OPENAI_API_KEY: "k" };
    const c = adding({ ...keys, ...env });
    c.fake.models = ["other"];
    expect(await c.add([...argv, "--model", argv[0] === "openai" ? "gpt-test" : "m1"])).toMatchObject({ code: 0, err: "" });
    expect(c.store.get(argv[0]!)?.endpoint).toBe(endpoint);
    if (argv[0] === "openai") expect(c.service.settings).toMatchObject([{ endpoint }]);
    else expect(c.answers()).toMatchObject([[argv[0], "m1", expect.anything(), endpoint]].map((row) => (row[0] === "vllm" || row[0] === "ollama" ? [row[0], "m1", null, endpoint] : row)));
    if (argv[0] !== "openai" && argv[0] !== "azure") expect(c.fake.listings.map((each) => each[2])).toEqual([endpoint]);
  });

  test("a bad AZURE_OPENAI_ENDPOINT is refused by its name", async () => {
    const c = adding({ OPENAI_API_VERSION: "v", AZURE_OPENAI_ENDPOINT: `https://${PASTED}@r.example/`, AZURE_OPENAI_API_KEY: "k" });
    const result = await c.add(["azure", "--model", "dep"]);
    expect(result).toEqual({ code: 1, out: "", err: `AZURE_OPENAI_ENDPOINT ${BASE}\n` });
  });

  test("signs in to a subscription in the browser, or with a code", async () => {
    const c = adding();
    const out =
      "openai, subscription, model gpt-test, endpoint https://chatgpt.com/backend-api/codex\nDefault connection: me\n";
    const browser = await c.add(["me", "--provider", "openai", "--login", "browser", "--model", "gpt-test"]);
    expect(browser).toEqual({ code: 0, out: `Saved connection me: ${out}`, err: "" });
    expect(c.opened).toEqual(["https://example.invalid/authorize"]);
    const device = await c.add(["me", "--provider", "openai", "--login", "device", "--model", "gpt-test"]);
    expect(device).toEqual({
      code: 0,
      out:
        "Open https://example.invalid/device and enter code: TEST-CODE\n" +
        `Saved connection me: ${out.replace("Default", "It replaces the one saved before and keeps its id\nDefault")}`,
      err: "",
    });
  });

  test("a replace says whether the id was kept, and that a new key may be another account's", async () => {
    const c = adding({ A: "private-a", B: "private-b" });
    const work = (key: string, ...more: string[]) =>
      c.add(["work", "--provider", "anthropic", "--model", "m1", "--api-key-env", key, ...more]);
    await work("A");
    const { id } = c.store.get("work")!;
    const line = (endpoint: string) =>
      `Saved connection work: anthropic, api_key, model m1, endpoint ${endpoint}\n`;
    const kept = "It replaces the one saved before and keeps its id\n";
    const changed =
      "The key or a header value changed, and unfinished runs on this login go on with the new one; if it is " +
      "another account's, run `yian connection remove work`, then sign in again\n";
    const last = "Default connection: work\n";
    expect((await work("A")).out).toBe(`Using the anthropic key in A\n${line(ANTHROPIC)}${kept}${last}`);
    expect((await work("B")).out).toBe(`Using the anthropic key in B\n${line(ANTHROPIC)}${kept}${changed}${last}`);
    // The same endpoint, written another way.
    expect((await work("B", "--endpoint", "https://API.anthropic.com:443/")).out).toBe(
      `Using the anthropic key in B\n${line(ANTHROPIC)}${kept}${last}`,
    );
    expect(c.store.get("work")!.id).toBe(id);
    expect((await work("B", "--endpoint", "https://gw.example")).out).toBe(
      `Using the anthropic key in B\n${line("https://gw.example")}` +
        `It replaces the one saved before under a new id, so an unfinished run on that one can't use it\n${last}`,
    );
    expect(c.store.get("work")!.id).not.toBe(id);
  });

  test("another provider's connection of that name is refused before anything is sent or asked", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key" });
    await c.store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "gpt" });
    const before = readFileSync(c.path);
    const result = await c.add(["work", "--provider", "anthropic", "--model", "m1"], { terminal: fakeTerminal([]).terminal });
    expect(result).toEqual({
      code: 1,
      out: "",
      err: "'work' is a connection of openai; remove it first, or save this one under another name\n",
    });
    const lines = await c.add(["work", "--provider", "anthropic", "--model", "m1", "--json"]);
    expect(JSON.parse(lines.out).error.code).toBe("connection.failed");
    expect(c.fake.listings).toEqual([]);
    expect(readFileSync(c.path)).toEqual(before);
  });

  test("says which connection runs use when it isn't the one saved; --default makes it both defaults", async () => {
    const c = adding({ KEY: "private-key" });
    const add = (name: string, ...more: string[]) =>
      c.add([name, "--provider", "anthropic", "--model", "m1", "--api-key-env", "KEY", ...more]);
    await add("work");
    expect((await add("me")).out).toEndWith(
      "endpoint https://api.anthropic.com\n" +
        "Runs on anthropic use its default connection 'work', not 'me'; switch with `yian connection default me`\n",
    );
    await c.add(["gpt", "--provider", "openai", "--method", "api_key", "--model", "gpt-test", "--api-key-env", "KEY", "--default"]);
    expect((await add("me")).out).toEndWith("switch with `yian connection default me --provider-only`\n");
    // The command it names acts on the same file.
    const file = join(tmp, "auth", "auth.json");
    expect((await add("me", "--auth-file", file)).out).toEndWith(
      `switch with \`yian connection default me --provider-only --auth-file ${file}\`\n`,
    );
    expect((await add("work")).out).toEndWith("Default connection: gpt (switch with `yian connection default work`)\n");
    expect((await add("me", "--default")).out).toEndWith("Default connection: me\n");
    const { default: name, providerDefaults } = c.store.read();
    expect([name, { ...providerDefaults }]).toEqual(["me", { anthropic: "me", openai: "gpt" }]);
  });

  test("--json prints one document, the notes and the sign-in URL going to stderr", async () => {
    const c = adding({ KEY: "private-key", GATEWAY: "private-gateway" });
    const argv = ["work", "--provider", "anthropic", "--model", "m1", "--api-key-env", "KEY", "--header", "X-G=GATEWAY", "--json"];
    const result = await c.add(argv);
    expect(result).toMatchObject({ code: 0, err: "Using the anthropic key in KEY\n" });
    const document = {
      format: "yian.cli.v1",
      connection: {
        name: "work",
        id: c.store.get("work")!.id,
        provider: "anthropic",
        method: "api_key",
        endpoint: ANTHROPIC,
        model: "m1",
        organization: null,
        project: null,
        api_version: null,
        header_names: ["X-G"],
      },
      replaced: false,
      kept_id: false,
      key_changed: false,
      default: "work",
      provider_defaults: { anthropic: "work" },
    };
    expect(JSON.parse(result.out)).toEqual(document);
    c.env["KEY"] = "private-other";
    const replaced = await c.add(argv);
    expect(JSON.parse(replaced.out)).toEqual({ ...document, replaced: true, kept_id: true, key_changed: true });

    const browser = await c.add(["me", "--provider", "openai", "--login", "browser", "--model", "gpt-test", "--json"]);
    expect(JSON.parse(browser.out)).toMatchObject({ connection: { name: "me", method: "subscription" }, default: "work" });
    // A code typed without `--login device` on the command line is a note too.
    const terminal = fakeTerminal(["subscription", "device"]).terminal;
    const device = await c.add(["me", "--provider", "openai", "--model", "gpt-test", "--json"], { terminal });
    expect(JSON.parse(device.out)).toMatchObject({ kept_id: true });
    expect(device.err).toBe("Open https://example.invalid/device and enter code: TEST-CODE\n");
    expect(result.out + replaced.out + browser.out + device.out).not.toContain("private-");
  });

  test("--login device --json prints the code, a wait and the connection as JSON lines", async () => {
    const c = adding();
    const result = await c.add(["me", "--provider", "openai", "--login", "device", "--json"]);
    expect(result).toMatchObject({ code: 0, err: "" });
    const format = "yian.cli.v1";
    expect(result.out.trimEnd().split("\n").map((line) => JSON.parse(line))).toEqual([
      { format, event: "code", user_code: "TEST-CODE", verification_uri: "https://example.invalid/device" },
      { format, event: "waiting" },
      {
        format,
        event: "done",
        models: ["gpt-test", "gpt-other"],
        model: "gpt-test",
        connection: {
          name: "me",
          id: c.store.get("me")!.id,
          provider: "openai",
          method: "subscription",
          endpoint: "https://chatgpt.com/backend-api/codex",
          model: "gpt-test",
          organization: null,
          project: null,
          api_version: null,
          header_names: [],
        },
        replaced: false,
        kept_id: false,
        key_changed: false,
        default: "me",
        provider_defaults: { openai: "me" },
      },
    ]);
    const refused = await c.add(["me", "--provider", "openai", "--login", "device", "--model", "nope", "--json"]);
    expect(refused.code).toBe(1);
    expect(JSON.parse(refused.out.trimEnd().split("\n").at(-1)!)).toEqual({
      format,
      event: "error",
      error: { code: "connection.failed", message: "The selected model is not available for this connection" },
    });
  });

  test("--login device --json takes --default", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key" });
    await c.add(["anthropic", "--model", "m1"]);
    const device = ["me", "--provider", "openai", "--login", "device", "--json"];
    const done = async (...more: string[]) =>
      JSON.parse((await c.add([...device, ...more])).out.trimEnd().split("\n").at(-1)!).default;
    expect(await done()).toBe("anthropic");
    expect(await done("--default")).toBe("me");
    expect(c.store.read().default).toBe("me");
  });

  test.each<[string, Record<string, string>]>([
    ["another provider's", { YIAN_DEFAULT_CONNECTION: "env:OPENAI_API_KEY", YIAN_DEFAULT_MODEL: "gpt-x" }],
    ["by the variable that was removed", { YIAN_DEFAULT_PROVIDER: "openai" }],
    ["a connection that isn't saved", { YIAN_DEFAULT_CONNECTION: "elsewhere" }],
  ])("the model is checked whatever the environment's defaults name: %s", async (_, env) => {
    const c = adding({ KEY: "private-key", ...env });
    const result = await c.add(["work", "--provider", "anthropic", "--api-key-env", "KEY", "--model", "unlisted"]);
    expect(result).toMatchObject({ code: 0, err: "" });
    expect(c.answers()).toEqual([["anthropic", "unlisted", "private-key", "https://api.anthropic.com"]]);
    expect(c.chat.built[0]!.bound).toMatchObject({ name: "work", provider: "anthropic" });
  });

  test("what is saved is what the check left, such as tokens refreshed during it", async () => {
    const c = adding({ KEY: "private-old" });
    c.chat.build = async (_config, options) => {
      const credentials = new ApiKeyCredentials("private-new");
      await (options.connections as ConnectionStore).add("work", { provider: "anthropic", credentials, model: "unlisted" });
    };
    const result = await c.add(["work", "--provider", "anthropic", "--api-key-env", "KEY", "--model", "unlisted"]);
    expect(result).toMatchObject({ code: 0, err: "" });
    expect(((await savedSecret(c.store, "work")) as ApiKeyCredentials).apiKey).toBe("private-new");
  });

  test("a store that can't be read again after the save doesn't hide the save", async () => {
    const c = adding({ KEY: "private-key" });
    const rename = fs.renameSync;
    const spy = spyOn(fs, "renameSync").mockImplementation((...args) => {
      rename(...args);
      if (args[1] === c.path) writeFileSync(c.path, "{");
    });
    const work = ["work", "--provider", "xai", "--api-key-env", "KEY", "--model", "m1"];
    const device = ["me", "--provider", "openai", "--login", "device"];
    const problem = `Credential storage at ${c.path} is malformed; `;
    const run = async (argv: string[]) => {
      rmSync(c.path, { force: true });
      return c.add(argv);
    };
    try {
      const text = await run(work);
      expect([text.code, text.out]).toEqual([
        1,
        "Using the xai key in KEY\nSaved connection work: xai, api_key, model m1, endpoint https://api.x.ai/v1\n",
      ]);
      expect(text.err).toStartWith(problem);
      for (const [name, argv] of [["work", work], ["me", device]] as const) {
        const { code, out } = await run([...argv, "--json"]);
        const { error } = JSON.parse(out.trimEnd().split("\n").at(-1)!);
        expect([code, error.code]).toEqual([1, "connection.failed"]);
        expect(error.message).toStartWith(`Connection '${name}' is saved, but then: ${problem}`);
      }
    } finally {
      spy.mockRestore();
    }
  });

  test("an empty --auth-file is refused by each command, and nothing is made where it would point", async () => {
    const c = adding({ KEY: "private-key" });
    for (const [verb, ...argv] of [
      ["add", "anthropic", "--model", "m1", "--api-key-env", "KEY"],
      ["list"],
      ["remove", "anthropic"],
      ["remove", "--all"],
      ["default", "anthropic"],
    ]) {
      const result = await connection([verb!, ...argv, "--auth-file", ""], fakeIo({ env: c.env }), c.deps);
      expect([verb, result.code, result.err]).toEqual([verb, 1, "--auth-file needs a path\n"]);
    }
    expect(existsSync(`${process.cwd()}.lock`)).toBe(false);
    expect([c.fake.listings, readdirSync(dirname(c.path))]).toEqual([[], []]);
  });

  test.each([false, true])("a stop during the check saves nothing and leaves no folder (--json %p)", async (json) => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key" });
    c.chat.hang = true;
    const signals = new EventEmitter();
    const running = c.add(["anthropic", "--model", "unlisted", ...(json ? ["--json"] : [])], { signals });
    while (c.chat.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    expect(loginFolders(c.path)).toHaveLength(1);
    signals.emit("SIGTERM");
    expect(await running).toMatchObject(json ? { code: 130, out: "" } : { code: 1, err: `${CANCELLED}\n` });
    expect([existsSync(c.path), loginFolders(c.path)]).toEqual([false, []]);
  });

  test("a failed check saves nothing, and its message is scrubbed", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key", GATEWAY: "private-gateway" });
    c.chat.failure = named("ProviderError", "refused private-key and private-gateway");
    const result = await c.add(["anthropic", "--model", "unlisted", "--header", "X-G=GATEWAY", "--json"]);
    expect(result.code).toBe(1);
    expect(JSON.parse(result.out).error).toEqual({
      code: "connection.failed",
      message: "The model didn't answer: ProviderError: refused [REDACTED] and [REDACTED]; the previous login is unchanged",
    });
    expect([existsSync(c.path), loginFolders(c.path)]).toEqual([false, []]);
  });
});

/** A store with two openai connections, `work` and the default `me`, and an anthropic one, `claude`. */
async function threeConnections(env: Record<string, string> = {}) {
  const path = join(tmp, "auth", "auth.json");
  const store = new ConnectionStore(path);
  const key = (value: string) => new ApiKeyCredentials(value, { "X-Team": "private-team" });
  await store.add("work", { provider: "openai", credentials: key("private-a"), model: "gpt-a", organization: "org-1" });
  const tokens = { accessToken: "private-at", refreshToken: "private-rt", expiresAt: 4102444800, accountId: "private-acct" };
  await store.add("me", { provider: "openai", credentials: new OAuthCredentials(tokens), model: "gpt-b" });
  await store.add("claude", { provider: "anthropic", credentials: key("private-c"), model: "claude-a" });
  await store.setDefault("me");
  const all: Record<string, string> = Object.assign(env, { YIAN_AUTH_FILE: path });
  const call = (...argv: string[]) => connection(argv, fakeIo({ env: all }));
  return { path, store, env: all, call };
}

test("a command cleans an --auth-file path it repeats on a terminal, and leaves it exact elsewhere", async () => {
  const c = adding({ ANTHROPIC_API_KEY: "private-key" });
  c.fake.models = ["claude-test"];
  const path = join(tmp, "auth\x1b[2J\u202e.json");
  const claude = ["--provider", "anthropic", "--model", "claude-test"];
  for (const outTty of [true, false]) {
    await new ConnectionStore(path).add("work", { provider: "anthropic", credentials: new ApiKeyCredentials("k"), model: "m" });
    // Each repeats the path: in a command to run, or the file removed.
    for (const argv of [["add", "home", ...claude], ["remove", "work"], ["list"], ["remove", "--all"]]) {
      const { code, out } = await connection([...argv, "--auth-file", path], fakeIo({ env: c.env, outTty }), c.deps);
      expect([argv[0], code, out.includes(path), /[\x1b\u202e]/.test(out)]).toEqual([argv[0], 0, !outTty, !outTty]);
      expect(out).toContain(join(tmp, "auth"));
    }
  }
});

describe("connection list", () => {
  const KEYLESS =
    "  env:OLLAMA_BASE_URL: ollama, none, endpoint http://localhost:11434\n" +
    "  env:VLLM_BASE_URL: vllm, none, endpoint http://localhost:8000/v1\n";

  test("shows each saved connection and the environment's, with the defaults marked and no secret", async () => {
    const { call } = await threeConnections({ ANTHROPIC_API_KEY: "private-env", AZURE_OPENAI_API_KEY: "private-env", YIAN_DEFAULT_MODEL: "gpt-x" });
    const { code, out, err } = await call("list");
    expect({ code, err }).toEqual({ code: 0, err: "" });
    expect(out).toBe(
      "Saved connections:\n" +
        "  claude: anthropic, api_key, model claude-a, endpoint https://api.anthropic.com, headers X-Team (anthropic default)\n" +
        "  me: openai, subscription, model gpt-b, endpoint https://chatgpt.com/backend-api/codex (default, openai default)\n" +
        "  work: openai, api_key, model gpt-a, endpoint https://api.openai.com/v1, organization org-1, headers X-Team\n" +
        "YIAN_DEFAULT_MODEL is set in the environment and overrides the saved choice\n" +
        "From the environment:\n" +
        "  env:ANTHROPIC_API_KEY: anthropic, api_key, endpoint https://api.anthropic.com\n" +
        KEYLESS +
        "  The environment connection env:AZURE_OPENAI_API_KEY can't be used: set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint (https://<resource>.openai.azure.com/)\n",
    );
    expect(out).not.toContain("private-");
  });

  test("--json holds every field, the ids and the environment's connections", async () => {
    const { store, call } = await threeConnections({ ANTHROPIC_API_KEY: "private-env", AZURE_OPENAI_API_KEY: "private-env", YIAN_DEFAULT_MODEL: "gpt-x" });
    await store.setDefaultEmbedding("openai/text-embedding-3-small");
    const { code, out } = await call("list", "--json");
    expect(code).toBe(0);
    expect(out).not.toContain("private-");
    const document = JSON.parse(out);
    const { connections } = document;
    expect(document).toEqual({
      format: "yian.cli.v1",
      connections: expect.any(Array),
      default: "me",
      provider_defaults: { openai: "me", anthropic: "claude" },
      default_embedding: "openai/text-embedding-3-small",
      unusable: [{ name: "env:AZURE_OPENAI_API_KEY", message: expect.stringContaining("set AZURE_OPENAI_ENDPOINT") }],
      overrides: ["YIAN_DEFAULT_MODEL"],
    });
    expect(connections.find((each: { name: string }) => each.name === "work")).toEqual({
      name: "work",
      id: store.get("work")!.id,
      provider: "openai",
      method: "api_key",
      endpoint: "https://api.openai.com/v1",
      model: "gpt-a",
      organization: "org-1",
      project: null,
      api_version: null,
      header_names: ["X-Team"],
    });
    expect(connections.find((each: { name: string }) => each.name === "env:ANTHROPIC_API_KEY")).toEqual({
      name: "env:ANTHROPIC_API_KEY",
      id: expect.stringMatching(/^env_[0-9a-f]{32}$/),
      provider: "anthropic",
      method: "api_key",
      endpoint: "https://api.anthropic.com",
      model: null,
      organization: null,
      project: null,
      api_version: null,
      header_names: [],
    });
  });

  test("an Azure connection shows the API version it is saved with, or the variable's it reads; --json the saved one", async () => {
    const ENV = "https://env.openai.azure.com/";
    const vars = { AZURE_OPENAI_API_KEY: "private-env", AZURE_OPENAI_ENDPOINT: ENV, OPENAI_API_VERSION: "2024-02-01" };
    const { store, env, call } = await threeConnections(vars);
    await store.add("az", azureLogin("private-az", "2025-03-01-preview"));
    await store.add("old", azureLogin("private-old"));
    const AZ = "  az: azure, api_key, model dep, endpoint https://r.openai.azure.com/, API version 2025-03-01-preview (azure default)\n";
    const OLD = "  old: azure, api_key, model dep, endpoint https://r.openai.azure.com/";
    const FROM = ", API version 2024-02-01 from OPENAI_API_VERSION\n";
    let { code, out } = await call("list");
    expect(code).toBe(0);
    expect(out).toContain(AZ);
    // Only Azure's calls read the variable.
    expect(out).toContain("  work: openai, api_key, model gpt-a, endpoint https://api.openai.com/v1, organization org-1, headers X-Team\n");
    expect(out).toContain(`${OLD}${FROM}`);
    expect(out).toContain(`  env:AZURE_OPENAI_API_KEY: azure, api_key, endpoint ${ENV}${FROM}`);
    // A value that may be a pasted key, or is one yian has, isn't shown.
    for (const value of ["sk-proj-private-version", "2024/private-version", "private-old"]) {
      env["OPENAI_API_VERSION"] = value;
      ({ out } = await call("list"));
      expect(out).toContain(`${OLD}, API version from OPENAI_API_VERSION\n`);
      expect(out).not.toContain(value);
    }
    delete env["OPENAI_API_VERSION"];
    ({ out } = await call("list"));
    expect(out).toContain(AZ);
    expect(out).toContain(`${OLD}\n`);
    expect(out).toContain(`  env:AZURE_OPENAI_API_KEY: azure, api_key, endpoint ${ENV}\n`);
    const { connections } = JSON.parse((await call("list", "--json")).out);
    expect(Object.fromEntries(connections.map((each: { name: string; api_version: unknown }) => [each.name, each.api_version]))).toMatchObject({
      az: "2025-03-01-preview",
      old: null,
      work: null,
      "env:AZURE_OPENAI_API_KEY": null,
    });
  });

  test("an empty store says how to add one, and creates nothing", async () => {
    const path = join(tmp, "none", "auth.json");
    const { code, out } = await connection(["list", "--auth-file", path], fakeIo());
    expect([code, out]).toEqual([0, `No connection is saved; add one with \`yian connection add NAME --auth-file ${path}\`\nFrom the environment:\n${KEYLESS}`]);
    expect(existsSync(join(tmp, "none"))).toBe(false);
  });

  test("names each variable that overrides the saved choice", async () => {
    const { env, call } = await threeConnections({ YIAN_DEFAULT_CONNECTION: "claude", YIAN_DEFAULT_MODEL: "gpt-x" });
    expect((await call("list")).out).toContain(
      "\nYIAN_DEFAULT_CONNECTION and YIAN_DEFAULT_MODEL are set in the environment and override the saved choice\n",
    );
    delete env["YIAN_DEFAULT_MODEL"];
    expect((await call("list")).out).toContain(
      "\nYIAN_DEFAULT_CONNECTION is set in the environment and overrides the saved choice\n",
    );
  });

  test("shows a connection of a provider this yian doesn't know, which can be renamed and removed", async () => {
    const { path, call } = await threeConnections();
    const saved = JSON.parse(readFileSync(path, "utf8"));
    const endpoint = "https://legacy.example";
    saved.connections["legacy-x"] = { ...saved.connections.claude, id: `c_${"9".repeat(32)}`, provider: "legacy", endpoint };
    writeFileSync(path, JSON.stringify(saved));
    const line = "legacy, api_key, model claude-a, endpoint https://legacy.example, headers X-Team\n";
    expect((await call("list")).out).toContain(`  legacy-x: ${line}`);
    expect((await call("rename", "legacy-x", "old")).code).toBe(0);
    expect((await call("list")).out).toContain(`  old: ${line}`);
    expect((await call("remove", "old")).out).toStartWith("Removed connection old\n");
    expect((await call("list")).out).not.toContain("legacy");
  });

  test("with no default it says how to choose one, and a store it can't read fails", async () => {
    const { path, store, call } = await threeConnections();
    await store.remove("me");
    expect((await call("list")).out).toContain(
      "No default connection is saved; choose one with `yian connection default <name>`\n",
    );
    writeFileSync(path, "{}");
    const text = await call("list");
    expect(text).toMatchObject({ code: 1, out: "" });
    expect(text.err).toContain("is malformed");
    expect(JSON.parse((await call("list", "--json")).out).error.code).toBe("connection.failed");
  });
});

describe("connection remove", () => {
  const AZURE = { AZURE_OPENAI_API_KEY: "k", AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com" };

  test("removes one connection and says which defaults named it", async () => {
    const { store, call } = await threeConnections();
    expect(await call("remove", "work")).toEqual({ code: 0, out: "Removed connection work\n", err: "" });
    expect(await call("remove", "me")).toEqual({
      code: 0,
      out:
        "Removed connection me\n" +
        "Runs on openai now have no connection\n" +
        "No default connection is saved; choose one with `yian connection default <name>`\n",
      err: "",
    });
    expect(store.list().map(({ name }) => name)).toEqual(["claude"]);
    expect(await call("remove", "me")).toMatchObject({ code: 1, out: "", err: expect.stringContaining("There is no connection 'me'") });
  });

  test("says what runs on the provider use in its place, the environment's key above all", async () => {
    const env: Record<string, string> = { OPENAI_API_KEY: "private-env" };
    const { store, call } = await threeConnections(env);
    const key = "'env:OPENAI_API_KEY', the key in your environment";
    await store.setDefault("claude");
    expect((await call("remove", "me")).out).toBe(
      `Removed connection me\nRuns on openai now use ${key}; choose a saved one with ` +
        "`yian connection default <name> --provider-only`\n",
    );
    // With no other saved one there is nothing to choose.
    expect((await call("remove", "work")).out).toBe(`Removed connection work\nRuns on openai now use ${key}\n`);
    expect((await call("remove", "claude")).out).toBe(
      "Removed connection claude\nRuns on anthropic now have no connection\n" +
        "No connection is saved; add one with `yian connection add NAME`\n",
    );
    env["OLLAMA_BASE_URL"] = "https://user:private-pw@ollama.example";
    for (const [provider, server] of [
      ["vllm", "'env:VLLM_BASE_URL', the server at http://localhost:8000/v1"],
      ["ollama", "'env:OLLAMA_BASE_URL', the server at https://ollama.example"],
    ]) {
      await store.add("local", { provider: provider!, credentials: null, model: "m", endpoint: "http://gpu-box:8000" });
      expect((await call("remove", "local")).out).toContain(`Runs on ${provider} now use ${server}\n`);
    }
    // An azure key needs its endpoint, and a token is used only where it is named.
    const azure = { provider: "azure", credentials: new ApiKeyCredentials("k"), model: "d", endpoint: "https://r.openai.azure.com" };
    env["AZURE_OPENAI_AD_TOKEN"] = "private-azure";
    await store.add("box", azure);
    expect((await call("remove", "box")).out).toContain("Runs on azure now have no connection\n");
    env["AZURE_OPENAI_API_KEY"] = "private-azure";
    await store.add("box", azure);
    const { out } = await call("remove", "box");
    expect(out).toContain(
      "Runs on azure now have only 'env:AZURE_OPENAI_API_KEY', from your environment. The environment connection " +
        "env:AZURE_OPENAI_API_KEY can't be used: set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource endpoint",
    );
    expect(out).not.toContain("private-");
    env["AZURE_OPENAI_ENDPOINT"] = "https://r.openai.azure.com";
    await store.add("box", azure);
    expect((await call("remove", "box")).out).toContain(
      "Runs on azure now use 'env:AZURE_OPENAI_API_KEY', the key in your environment\n",
    );
  });

  test("--json says the same", async () => {
    const { call } = await threeConnections({ ANTHROPIC_API_KEY: "private-env" });
    const format = "yian.cli.v1";
    const cleared = async (name: string) => JSON.parse((await call("remove", name, "--json")).out);
    expect(await cleared("work")).toEqual({ format, ok: true, cleared: { default: false, provider_default: null }, provider_uses: "me" });
    expect(await cleared("claude")).toEqual({
      format,
      ok: true,
      cleared: { default: false, provider_default: "anthropic" },
      provider_uses: "env:ANTHROPIC_API_KEY",
    });
    expect(await cleared("me")).toEqual({ format, ok: true, cleared: { default: true, provider_default: "openai" }, provider_uses: null });
    expect((await cleared("me")).error.code).toBe("connection.failed");
  });

  test("--json's provider_uses is null for a key whose URL is refused", async () => {
    const env: Record<string, string> = { ANTHROPIC_API_KEY: "k", ANTHROPIC_BASE_URL: "http://gw.example" };
    const { store, call } = await threeConnections(env);
    const uses = async () => JSON.parse((await call("remove", "claude", "--json")).out).provider_uses;
    expect(await uses()).toBeNull();
    env["ANTHROPIC_BASE_URL"] = "https://gw.example";
    await store.add("claude", { provider: "anthropic", credentials: new ApiKeyCredentials("k"), model: "m" });
    expect(await uses()).toBe("env:ANTHROPIC_API_KEY");
  });

  test("azure's saved default comes before the environment's key, and its token is never a default", async () => {
    const { store, call } = await threeConnections({ ...AZURE, AZURE_OPENAI_AD_TOKEN: "k" });
    const azure = { provider: "azure", credentials: new ApiKeyCredentials("k"), model: "d", endpoint: "https://r.openai.azure.com" };
    for (const name of ["box", "spare"]) await store.add(name, azure);
    expect((await call("remove", "spare")).out).toBe("Removed connection spare\n");
    await store.add("spare", azure);
    expect(JSON.parse((await call("remove", "spare", "--json")).out).provider_uses).toBe("box");
    expect(JSON.parse((await call("remove", "box", "--json")).out).provider_uses).toBe("env:AZURE_OPENAI_API_KEY");
  });

  test.each<[string, Record<string, string>, string | null, [string, string] | null]>([
    ["its key", AZURE, "env:AZURE_OPENAI_API_KEY", ["api-key", "k"]],
    ["its token", { ...AZURE, AZURE_OPENAI_API_KEY: "", AZURE_OPENAI_AD_TOKEN: "t" }, null, null],
    ["its token, named as the default", { ...AZURE, AZURE_OPENAI_AD_TOKEN: "t", YIAN_DEFAULT_CONNECTION: "env:AZURE_OPENAI_AD_TOKEN" }, "env:AZURE_OPENAI_API_KEY", ["authorization", "Bearer t"]],
    ["its key with no endpoint", { AZURE_OPENAI_API_KEY: "k" }, null, null],
    ["its key, for a run that names no provider", { ...AZURE, YIAN_DEFAULT_CONNECTION: "env:AZURE_OPENAI_API_KEY" }, "env:AZURE_OPENAI_API_KEY", ["api-key", "k"]],
  ])("an azure run sends what the commands say it uses: %s", async (_, vars, name, sent) => {
    const { store, call, env } = await threeConnections({ ...vars, OPENAI_API_VERSION: "2024-10-21", HOME: tmp });
    await store.add("box", { provider: "azure", credentials: new ApiKeyCredentials("private-box"), model: "d", endpoint: "https://box.openai.azure.com" });
    expect(JSON.parse((await call("remove", "box", "--json")).out).provider_uses).toBe(name);
    const said = (await call("default", "claude")).out;
    const unnamed = "YIAN_DEFAULT_CONNECTION" in vars;
    if (unnamed) {
      const what = sent![0] === "api-key" ? "key" : "token";
      expect(said).toContain(`so runs that name no provider use '${vars["YIAN_DEFAULT_CONNECTION"]}', the ${what} in your environment\n`);
    }

    const agent = unnamed ? "{model: d}" : "{provider: azure, model: d}";
    const flow = await loadFlow(`id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi, llm_config: ${agent}}\noutput: \${a.output}\n`);
    await withFetch(chatText("ok"), async (requests) => {
      const run = runFlow(flow, {}, { env: (variable) => env[variable] });
      if (sent === null) {
        expect(((await rejected(run)) as Error).message).toContain(
          vars["AZURE_OPENAI_AD_TOKEN"] ? "name it as the connection env:AZURE_OPENAI_AD_TOKEN" : "set AZURE_OPENAI_ENDPOINT to the Azure OpenAI resource",
        );
        expect(requests).toEqual([]);
        return;
      }
      expect((await run).status).toBe("succeeded");
      expect(requests.map(({ url, headers }) => [new URL(url).origin, headers.get(sent[0])])).toEqual([["https://r.openai.azure.com", sent[1]]]);
    });
  });

  test.each([
    ["a version 1", '{"version": 1, "default_provider": null, "providers": {}}'],
    ["a damaged", "{"],
    ["a newer yian's", '{"version": 3, "connections": {}}'],
    ["a good", null],
  ])("--all removes %s store", async (_, contents) => {
    const { path, call } = await threeConnections();
    if (contents !== null) writeFileSync(path, contents);
    expect(await call("remove", "--all")).toEqual({ code: 0, out: `Removed the saved connections in ${path}\n`, err: "" });
    expect(existsSync(path)).toBe(false);
  });

  test("--all says when there was no file, and when only a link went", async () => {
    const { path, store, call } = await threeConnections();
    const removed = async () => JSON.parse((await call("remove", "--all", "--json")).out);
    const format = "yian.cli.v1";
    expect(await removed()).toEqual({ format, ok: true, removed: "file", unfinished_sign_ins: 0 });
    expect(await call("remove", "--all")).toEqual({ code: 0, out: `There was no file ${path} to remove\n`, err: "" });
    expect(await removed()).toEqual({ format, ok: true, removed: null, unfinished_sign_ins: 0 });

    const other = join(tmp, "auth", "other.json");
    await store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("private-a"), model: "gpt-a" });
    fs.renameSync(path, other);
    const before = readFileSync(other);
    for (const json of [false, true]) {
      fs.symlinkSync(other, path);
      if (json) expect(await removed()).toEqual({ format, ok: true, removed: "link", unfinished_sign_ins: 0 });
      else expect((await call("remove", "--all")).out).toBe(`Removed the link ${path}, not the file it names\n`);
      expect(existsSync(path)).toBe(false);
      expect(readFileSync(other)).toEqual(before);
    }
  });

  test("--all says when it removed what unfinished sign-ins left, with a file or none", async () => {
    const { path, call } = await threeConnections();
    const killed = (...suffixes: string[]) => {
      for (const suffix of suffixes) mkdirSync(loginFolder(path, suffix), { mode: 0o700 });
    };
    killed("aB3xY9");
    const one = "Removed what an unfinished sign-in left beside it\n";
    expect((await call("remove", "--all")).out).toBe(`Removed the saved connections in ${path}\n${one}`);
    killed("aB3xY9");
    expect((await call("remove", "--all")).out).toBe(`There was no file ${path} to remove\n${one}`);
    killed("aB3xY9", "aB3xY8");
    expect((await call("remove", "--all")).out).toBe(
      `There was no file ${path} to remove\nRemoved what 2 unfinished sign-ins left beside it\n`,
    );
    killed("aB3xY9");
    expect(JSON.parse((await call("remove", "--all", "--json")).out)).toMatchObject({ removed: null, unfinished_sign_ins: 1 });
    expect(loginFolders(path)).toEqual([]);
  });

  test("--all says when the store's default embedding model went too", async () => {
    const { path, store, call } = await threeConnections();
    await store.setDefaultEmbedding("openai/text-embedding-3-small");
    expect((await call("remove", "--all")).out).toBe(
      `Removed the saved connections in ${path}, and its default embedding model openai/text-embedding-3-small\n`,
    );
  });

  test("--all removes the file --auth-file names, and says that runs go to the environment's keys", async () => {
    const keys = { XAI_API_KEY: "private-x", GOOGLE_API_KEY: "private-g" };
    const { path, call } = await threeConnections(keys);
    const other = join(tmp, "auth", "other.json");
    fs.copyFileSync(path, other);
    const before = readFileSync(path);
    expect((await call("remove", "--all", "--auth-file", other)).out).toBe(`Removed the saved connections in ${other}\n`);
    expect([existsSync(other), readFileSync(path)]).toEqual([false, before]);
    expect((await call("remove", "--all")).out).toBe(
      `Removed the saved connections in ${path}\nRuns now use the keys in your environment: ` +
        "env:GOOGLE_API_KEY, env:XAI_API_KEY\n",
    );
    expect((await call("remove", "--all")).out).toBe(`There was no file ${path} to remove\n`);
  });

  test.each<[string, Record<string, string>, string]>([
    ["one of a provider's two keys", { GEMINI_API_KEY: "k", GOOGLE_API_KEY: "k" }, "env:GOOGLE_API_KEY"],
    ["azure's key, not its token", { ...AZURE, AZURE_OPENAI_AD_TOKEN: "k" }, "env:AZURE_OPENAI_API_KEY"],
    ["azure's key alone", AZURE, "env:AZURE_OPENAI_API_KEY"],
    ["no key without an endpoint", { AZURE_OPENAI_API_KEY: "k" }, ""],
    ["no key whose URL is refused", { ANTHROPIC_API_KEY: "k", ANTHROPIC_BASE_URL: "http://gw.example", XAI_API_KEY: "k" }, "env:XAI_API_KEY"],
    ["no local server", { VLLM_BASE_URL: "http://gpu-box:8000/v1" }, ""],
  ])("--all names only the keys runs would use: %s", async (_, env, names) => {
    const { path, call } = await threeConnections(env);
    const runs = names === "" ? "" : `Runs now use the keys in your environment: ${names}\n`;
    expect((await call("remove", "--all")).out).toBe(`Removed the saved connections in ${path}\n${runs}`);
  });

  test.each<[string, Record<string, string>, string]>([
    ["YIAN_DEFAULT_PROVIDER", { YIAN_DEFAULT_PROVIDER: "openai" }, "YIAN_DEFAULT_PROVIDER was removed: set YIAN_DEFAULT_CONNECTION"],
  ])("when %s stops every run, that is said in place of what they use", async (_, env, why) => {
    const { path, call } = await threeConnections({ OPENAI_API_KEY: "k", ANTHROPIC_API_KEY: "k", ...env });
    expect(JSON.parse((await call("remove", "claude", "--json")).out).provider_uses).toBeNull();
    const { out } = await call("remove", "--all");
    expect(out).toStartWith(`Removed the saved connections in ${path}\nNo run can start: ${why}`);
    expect(out).not.toContain("env:");
  });

  test("a store that can't be read again after the removal doesn't hide the removal", async () => {
    const { path, store, call } = await threeConnections({ XAI_API_KEY: "k" });
    const openai = { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "m" };
    const [rename, unlink] = [fs.renameSync, fs.unlinkSync];
    const problem = `Credential storage at ${path} is malformed; `;
    // Damaged as soon as the command has changed it, or made again damaged once deleted.
    const damage = async (...argv: string[]) => {
      const spies = [
        spyOn(fs, "renameSync").mockImplementation((...args) => {
          rename(...args);
          if (args[1] === path) writeFileSync(path, "{");
        }),
        spyOn(fs, "unlinkSync").mockImplementation((target) => {
          unlink(target);
          if (target === path) writeFileSync(path, "{", { mode: 0o600 });
        }),
      ];
      try {
        return await call(...argv);
      } finally {
        for (const spy of spies) spy.mockRestore();
        rmSync(path);
        await store.add("work", openai);
      }
    };
    const text = await damage("remove", "work");
    expect([text.code, text.out]).toEqual([1, "Removed connection work\n"]);
    expect(text.err).toStartWith(problem);
    const { error } = JSON.parse((await damage("remove", "work", "--json")).out);
    expect(error.message).toStartWith(`Connection 'work' is removed, but then: ${problem}`);
    const all = await damage("remove", "--all");
    expect([all.code, all.out]).toEqual([1, `Removed the saved connections in ${path}\n`]);
    expect(all.err).toStartWith(problem);
  });

  test("takes either a NAME or --all", async () => {
    const { path, call } = await threeConnections();
    const before = readFileSync(path);
    for (const argv of [[], ["work", "--all"]]) {
      expect(await call("remove", ...argv)).toEqual({ code: 2, out: "", err: "Error: Give either NAME or --all\n" });
    }
    for (const name of ["env:OPENAI_API_KEY", PASTED]) {
      const { code, out, err } = await call("remove", name);
      expect([code, out]).toEqual([1, ""]);
      expect(err).not.toContain(PASTED);
    }
    expect(readFileSync(path)).toEqual(before);
  });
});

describe("connection default", () => {
  test("makes a connection the default and its provider's", async () => {
    const { store, call } = await threeConnections();
    expect(await call("default", "work")).toEqual({ code: 0, out: "Default connection: work\n", err: "" });
    const { default: name, providerDefaults } = store.read();
    expect([name, { ...providerDefaults }]).toEqual(["work", { openai: "work", anthropic: "claude" }]);
    expect(await call("default", "none")).toMatchObject({ code: 1, out: "" });
    expect(await call("default", "env:OPENAI_API_KEY")).toMatchObject({ code: 1, out: "" });
  });

  test("--provider-only leaves the overall default, which runs that name no provider still use", async () => {
    const { store, call } = await threeConnections();
    for (const [name, provider] of [["claude", "anthropic"], ["work", "openai"]]) {
      const out = `Default ${provider} connection: ${name}\n`;
      expect(await call("default", name!, "--provider-only")).toEqual({ code: 0, out, err: "" });
    }
    expect([store.read().default, store.read().providerDefaults["openai"]]).toEqual(["me", "work"]);
  });
});

describe("connection rename", () => {
  test("gives a connection another name, keeping its id, secret and settings, and moves its defaults", async () => {
    const { path, store, call } = await threeConnections();
    const before = JSON.parse(readFileSync(path, "utf8"));
    expect(await call("rename", "me", "home")).toEqual({
      code: 0,
      out: "Renamed connection me to home; it keeps its id, so unfinished runs on it can go on\nDefault connection: home\n",
      err: "",
    });
    const { me, ...rest } = before.connections;
    expect(JSON.parse(readFileSync(path, "utf8"))).toEqual({
      version: 2,
      connections: { ...rest, home: me },
      default: "home",
      provider_defaults: { openai: "home", anthropic: "claude" },
    });
    expect(store.get("me")).toBeNull();
    // Not the default, so there is nothing to say of runs.
    expect((await call("rename", "work", "old")).out).toBe(
      "Renamed connection work to old; it keeps its id, so unfinished runs on it can go on\n",
    );
    expect((await call("rename", "claude", "anthropic")).out).toBe(
      "Renamed connection claude to anthropic; it keeps its id, so unfinished runs on it can go on\n",
    );
  });

  test("says when a variable that names a default no longer does", async () => {
    const { env, call } = await threeConnections({ YIAN_DEFAULT_CONNECTION: "me" });
    const renamed = (from: string, to: string) =>
      `Renamed connection ${from} to ${to}; it keeps its id, so unfinished runs on it can go on\n`;
    expect((await call("rename", "me", "home")).out).toBe(
      `${renamed("me", "home")}YIAN_DEFAULT_CONNECTION names a connection runs can't use now, so runs that name no ` +
        "provider fail; change or unset it\n",
    );
    env["YIAN_DEFAULT_CONNECTION"] = "claude";
    expect((await call("rename", "home", "me")).out).toBe(
      `${renamed("home", "me")}YIAN_DEFAULT_CONNECTION overrides the saved default 'me', so runs that name no ` +
        "provider use 'claude'\n",
    );
    env["YIAN_DEFAULT_CONNECTION"] = "home";
    expect((await call("rename", "me", "home")).out).toBe(`${renamed("me", "home")}Default connection: home\n`);
  });

  test.each<[string, string, string]>([
    ["none", "other", "There is no connection 'none'; run `yian connection list` to list them"],
    ["work", "claude", "There is already a connection 'claude'; remove it or pick another name"],
    ["work", "work", "The connection 'work' already has that name"],
    ["env:OPENAI_API_KEY", "other", "Connection names starting with env: are reserved for environment keys"],
    ["work", "env:OPENAI_API_KEY", "Connection names starting with env: are reserved for environment keys"],
    ["work", PASTED, expect.stringMatching(/^A connection name has 1 to 32 lowercase letters/) as unknown as string],
    [PASTED, "other", expect.stringMatching(/^A connection name has 1 to 32 lowercase letters/) as unknown as string],
  ])("refuses %s to %s, and changes nothing", async (from, to, message) => {
    const { path, call } = await threeConnections();
    const before = readFileSync(path, "utf8");
    const result = await call("rename", from, to);
    expect([result.code, result.out, result.err.trimEnd()]).toEqual([1, "", message]);
    expect(result.err).not.toContain(PASTED);
    expect(readFileSync(path, "utf8")).toBe(before);
  });

  test("a name a store given by --auth-file hasn't says how to list that store's", async () => {
    const { path: saved, call } = await threeConnections();
    // In a folder whose name the hint must quote.
    const path = join(tmp, "other auth", "auth.json");
    mkdirSync(dirname(path), { mode: 0o700 });
    fs.copyFileSync(saved, path);
    const missing = `There is no connection 'gone'; run \`yian connection list --auth-file '${path}'\` to list them`;
    for (const argv of [["remove", "gone"], ["rename", "gone", "other"], ["default", "gone"], ["check", "gone"]]) {
      expect([argv[0], await call(...argv, "--auth-file", path)]).toEqual([argv[0], { code: 1, out: "", err: `${missing}\n` }]);
    }
    const { code, out } = await call("remove", "gone", "--auth-file", path, "--json");
    expect([code, JSON.parse(out).error]).toEqual([1, { code: "connection.failed", message: missing }]);
  });

  test("a login an earlier yian saved under a name like a key is listed, and checked once it has another", async () => {
    const c = adding();
    await c.store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("private-key"), model: "m1" });
    writeFileSync(c.path, readFileSync(c.path, "utf8").replaceAll('"work"', '"sk-team"'), { mode: 0o600 });
    const call = (...argv: string[]) => connection(argv, fakeIo({ env: c.env }), c.deps);
    expect((await call("list")).out).toContain("  sk-team: openai, api_key, model m1");
    expect(await call("check", "sk-team")).toEqual({
      code: 1,
      out: "",
      err: "This connection's name looks like an API key, and run logs show names; give it another with `yian connection rename`\n",
    });
    expect(c.fake.listings).toEqual([]);
    c.fake.models = ["m1"];
    expect((await call("rename", "sk-team", "team")).code).toBe(0);
    expect((await call("check", "team")).code).toBe(0);
  });

  test("an extra argument, which may be a pasted key, is refused without being shown", async () => {
    const { call } = await threeConnections();
    const result = await call("rename", "work", "old", PASTED);
    expect(result).toMatchObject({ code: 2, out: "" });
    expect(result.err).not.toContain(PASTED);
  });

  test("a token refreshed while its connection is renamed is saved under the new name", async () => {
    const { store, call } = await threeConnections();
    const tokens = (accessToken: string, expiresAt: number) =>
      new OAuthCredentials({ accessToken, refreshToken: `${accessToken}-refresh`, expiresAt, accountId: "private-acct" });
    await store.add("me", { provider: "openai", credentials: tokens("old", 1), model: "gpt-b" });
    const { id } = store.get("me")!;
    const refresh = async () => {
      expect((await call("rename", "me", "home")).code).toBe(0);
      return tokens("new", 4102444800);
    };
    await store.credentials(id, { name: "me", refresh });
    expect(store.getById(id)!.name).toBe("home");
    expect(((await savedSecret(store, "home")) as OAuthCredentials).accessToken).toBe("new");
  });
});

describe("connection check", () => {
  const OPENAI = "https://api.openai.com/v1";

  /** `checks` over `threeConnections`, whose connections no run uses: the environment names others. */
  async function checking() {
    const { path, store } = await threeConnections();
    // The same folder, which `setupAuth` would make again.
    rmSync(join(tmp, "auth"), { recursive: true });
    const c = checks();
    await threeConnections();
    Object.assign(c.env, { OPENAI_BASE_URL: "https://ambient.example/v1", YIAN_DEFAULT_CONNECTION: "claude" });
    const call = (argv: string[], deps: AuthDeps = {}) =>
      connection(["check", ...argv], fakeIo({ env: c.env }), { ...c.deps, ...deps });
    return { ...c, path, store, call, saved: () => readFileSync(path, "utf8") };
  }

  test("accepts a model the connection's own endpoint lists, asks it nothing and changes nothing", async () => {
    const c = await checking();
    const before = c.saved();
    c.fake.models = ["gpt-a", "gpt-z"];
    expect(await c.call(["work"])).toEqual({
      code: 0,
      out: "Connection work: its endpoint lists 2 models, gpt-a among them\n",
      err: "",
    });
    expect([c.fake.listings, c.fake.listingHeaders]).toEqual([
      [["openai", "private-a", OPENAI]],
      [{ "X-Team": "private-team" }],
    ]);
    c.fake.models = ["gpt-z"];
    expect((await c.call(["work", "--model", "gpt-z"])).out).toBe("Connection work: its endpoint lists 1 model, gpt-z among them\n");
    expect([c.chat.built, c.service.calls, c.saved()]).toEqual([[], [], before]);
  });

  test("a storage fault as the model is asked is said as the store says it, not as the model's answer", async () => {
    const c = await checking();
    const fault = new StorageError(`Credential storage lock ${c.path}.lock is busy; try again`, { retryable: true });
    c.chat.failure = fault;
    expect(await c.call(["work"])).toEqual({ code: 1, out: "", err: `${fault.message}\n` });
    const { code, out } = await c.call(["work", "--json"]);
    expect([code, JSON.parse(out).error]).toEqual([1, { code: "connection.failed", message: fault.message }]);
  });

  test("asks a model that isn't listed, or whose endpoint has no listing, on the connection's own key", async () => {
    const c = await checking();
    const before = c.saved();
    expect((await c.call(["work"])).out).toBe(
      "Connection work: its endpoint lists 2 models, but not gpt-a; gpt-a answered a prompt\n",
    );
    c.fake.models = new ModelListError("HTTP 404", { status: 404 });
    expect((await c.call(["claude", "--model", "claude-z"])).out).toBe(
      "Connection claude: its models can't be listed (HTTP 404); claude-z answered a prompt\n",
    );
    const azure = { provider: "azure", credentials: new ApiKeyCredentials("private-az"), model: "dep", endpoint: "https://r.openai.azure.com/" };
    await c.store.add("az", azure);
    expect((await c.call(["az"])).out).toBe("Connection az: azure lists no models; dep answered a prompt\n");
    expect(c.answers()).toEqual([
      ["openai", "gpt-a", "private-a", OPENAI],
      ["anthropic", "claude-z", "private-c", "https://api.anthropic.com"],
      ["azure", "dep", "private-az", "https://r.openai.azure.com/"],
    ]);
    expect(c.fake.listings).toHaveLength(2);
    await c.store.remove("az");
    expect(c.saved()).toBe(before);
  });

  test("sends the key and headers to the connection's endpoint alone, whatever the environment names", async () => {
    const c = await checking();
    const sent: string[][] = [];
    const send: Send = async (input, init) => {
      const headers = new Headers(init.headers);
      sent.push([new URL(String(input)).origin, headers.get("authorization")!, headers.get("x-team")!, headers.get("openai-organization")!]);
      return refusal(401, "refused private-a for private-team");
    };
    const result = await c.call(["work"], { chatModel: realChatModel(send) });
    expect([result.code, result.out]).toEqual([1, ""]);
    expect(result.err).toMatch(/^Connection work: its endpoint lists 2 models, but not gpt-a; gpt-a didn't answer: .*refused \[REDACTED\] for \[REDACTED\]/);
    expect(result.err).not.toContain("private");
    expect(sent).toEqual([["https://api.openai.com", "Bearer private-a", "private-team", "org-1"]]);
  });

  test("--json prints the connection, the model, the listing and whether the model answered", async () => {
    const c = await checking();
    const { id } = c.store.get("work")!;
    const work = {
      name: "work", id, provider: "openai", method: "api_key", endpoint: OPENAI, model: "gpt-a",
      organization: "org-1", project: null, api_version: null, header_names: ["X-Team"],
    };
    const document = async (...argv: string[]) => {
      const result = await c.call([...argv, "--json"]);
      return [result.code, JSON.parse(result.out)];
    };
    const ok = (fields: object) => [0, { format: "yian.cli.v1", connection: work, ...fields }];
    expect(await document("work", "--model", "m1")).toEqual(ok({ model: "m1", models: ["m1", "m2"], listing_error: null, answered: false }));
    expect(await document("work")).toEqual(ok({ model: "gpt-a", models: ["m1", "m2"], listing_error: null, answered: true }));
    c.fake.models = new ModelListError("timed out", { timedOut: true });
    expect(await document("work")).toEqual(ok({ model: "gpt-a", models: null, listing_error: "timed out", answered: true }));
    c.chat.failure = new Error("no such model");
    expect(await document("work")).toEqual([
      1,
      {
        format: "yian.cli.v1",
        error: {
          code: "connection.failed",
          message: "Connection work: its models can't be listed (timed out); gpt-a didn't answer: Error: no such model",
        },
      },
    ]);
  });

  test("an Azure deployment is asked with its saved API version, or --api-version's, which is saved nowhere", async () => {
    const c = await checking();
    await c.store.add("az", azureLogin("private-az", "2025-03-01-preview"));
    await c.store.add("old", azureLogin("private-old"));
    c.env["OPENAI_API_VERSION"] = "2024-02-01";
    const before = c.saved();
    const azure = recorder(azureServing("chat"));
    const deps = { chatModel: realChatModel(azure.send) };
    const answered = "azure lists no models; dep answered a prompt";
    expect(await c.call(["az"], deps)).toEqual({ code: 0, out: `Connection az: ${answered} (API version 2025-03-01-preview)\n`, err: "" });
    expect((await c.call(["az", "--api-version", "2024-10-21"], deps)).out).toBe(`Connection az: ${answered} (API version 2024-10-21)\n`);
    expect((await c.call(["old"], deps)).out).toBe(`Connection old: ${answered} (API version 2024-02-01 from OPENAI_API_VERSION)\n`);
    expect((await c.call(["old", "--api-version", "2024-10-21"], deps)).out).toBe(`Connection old: ${answered} (API version 2024-10-21)\n`);
    expect(versionsSent(azure)).toEqual([["2025-03-01-preview"], ["2024-10-21"], ["2024-02-01"], ["2024-10-21"]]);
    expect(c.saved()).toBe(before);
    const { id } = c.store.get("az")!;
    const document = JSON.parse((await c.call(["az", "--api-version", "2024-10-21", "--json"], deps)).out);
    expect([document.connection.id, document.connection.api_version, document.answered]).toEqual([id, "2025-03-01-preview", true]);

    delete c.env["OPENAI_API_VERSION"];
    const unset = await c.call(["old"], deps);
    expect([unset.code, unset.out]).toEqual([1, ""]);
    expect(unset.err).toContain("provider azure needs OPENAI_API_VERSION");
    expect(await c.call(["work", "--api-version", "2024-10-21"], deps)).toEqual({ code: 1, out: "", err: "--api-version applies only to azure\n" });
    expect(await c.call(["az", "--api-version", "2024/10"], deps)).toEqual({
      code: 1,
      out: "",
      err: "--api-version must be 1 to 64 letters, digits, dots, hyphens and underscores\n",
    });
    expect(azure.requests).toHaveLength(5);
    expect(c.saved()).toBe(before);
  });

  test("a note about the model goes to stderr beside the --json document", async () => {
    const c = await checking();
    const azure = { provider: "azure", credentials: new ApiKeyCredentials("private-az"), model: "dep", endpoint: "https://r.openai.azure.com/" };
    await c.store.add("az", azure);
    c.env["OPENAI_API_VERSION"] = "2025-03-01-preview";
    const { send } = recorder(azureServing("responses"));
    const { code, out, err } = await c.call(["az", "--json"], { chatModel: realChatModel(send) });
    expect([code, JSON.parse(out).answered]).toEqual([0, true]);
    expect(err).toStartWith("Deployment dep answered through the Responses API");
  });

  /** A subscription's tokens, numbered, expired unless `expiresAt` is given. */
  const tokens = (turn: number, expiresAt = 1) =>
    new OAuthCredentials({ accessToken: `private-${turn}`, refreshToken: `private-r${turn}`, expiresAt, accountId: "private-acct" });

  test("a subscription's expired token is refreshed and saved, and nothing else changes", async () => {
    const c = await checking();
    await c.store.add("me", { provider: "openai", credentials: tokens(1), model: "gpt-test" });
    const before = JSON.parse(c.saved());
    c.service.service.refresh = async () => tokens(2, 4102444800);
    expect((await c.call(["me"])).out).toBe("Connection me: its endpoint lists 2 models, gpt-test among them\n");
    const after = JSON.parse(c.saved());
    expect(after.connections.me.credentials).toEqual({
      access_token: "private-2", refresh_token: "private-r2", expires_at: 4102444800, account_id: "private-acct",
    });
    after.connections.me.credentials = before.connections.me.credentials;
    expect(after).toEqual(before);
    // One that isn't listed is asked with the same login, in the store itself: a copy could lose a new token.
    expect((await c.call(["me", "--model", "gpt-x"])).out).toBe(
      "Connection me: its endpoint lists 2 models, but not gpt-x; gpt-x answered a prompt\n",
    );
    expect(c.chat.built.map(({ path }) => path)).toEqual([c.path]);
  });

  test("a subscription whose sign-in ended says how to sign in again, with a command that does", async () => {
    const c = await checking();
    await c.store.add("me", { provider: "openai", credentials: tokens(1), model: "gpt-test" });
    const refused = (status: number, hint = "") => async () => {
      throw new AuthError(`OpenAI authentication request failed (HTTP ${status})${hint}`, { status });
    };
    c.service.service.refresh = refused(400, "; sign in again");
    const command = "yian connection add me --provider openai --method subscription";
    const shown = (status: number) => `OpenAI authentication request failed (HTTP ${status}); sign in again with`;
    expect(await c.call(["me"])).toEqual({ code: 1, out: "", err: `${shown(400)} \`${command}\`\n` });
    expect((await c.call(["me", "--auth-file", c.path])).err).toBe(`${shown(400)} \`${command} --auth-file ${c.path}\`\n`);
    c.service.service.refresh = async () => tokens(2, 4102444800);
    c.service.service.subscriptionModels = refused(401);
    expect((await c.call(["me"])).err).toBe(`${shown(401)} \`${command}\`\n`);
    // Another failure is no sign-in's fault.
    c.service.service.subscriptionModels = refused(503);
    expect((await c.call(["me"])).err).toBe("OpenAI authentication request failed (HTTP 503)\n");
    expect(c.chat.built).toEqual([]);
    const signIn = [...command.split(" ").slice(2), "--login", "device", "--model", "gpt-test"];
    c.service.service.subscriptionModels = async () => ["gpt-test"];
    expect((await connection(signIn, fakeIo({ env: c.env }), c.deps)).code).toBe(0);
    expect((await c.call(["me"])).code).toBe(0);
  });

  test("a sign-in that ended by the prompt says so as one that ended before the listing, its command whole", async () => {
    const c = await checking();
    // A path longer than a failure's message may be, with a space.
    const folder = join(tmp, `my ${"auth".repeat(50)}`);
    mkdirSync(folder, { mode: 0o700 });
    const path = join(folder, "auth.json");
    const store = new ConnectionStore(path);
    const credentials = tokens(1, 4102444800);
    // The token is due for a refresh once the models are listed.
    c.service.service.subscriptionModels = async () => {
      await store.add("me", { provider: "openai", credentials: tokens(1), model: "gpt-test" });
      return ["gpt-a"];
    };
    let status = 400;
    const asked: string[] = [];
    const spy = spyOn(globalThis, "fetch").mockImplementation((async (url: unknown) => {
      asked.push(String(url));
      const body = JSON.stringify(status === 400 ? { error: "invalid_grant" } : {});
      return new globalThis.Response(body, { status, headers: { "content-type": "application/json" } });
    }) as unknown as typeof fetch);
    const check = async () => {
      await store.add("me", { provider: "openai", credentials, model: "gpt-test" });
      return c.call(["me", "--auth-file", path], { chatModel: chatModelFromConfig });
    };
    const failed = "Connection me: its endpoint lists 1 model, but not gpt-test; gpt-test didn't answer: AuthError: OpenAI authentication request failed";
    const command = `yian connection add me --provider openai --method subscription --auth-file '${path}'`;
    try {
      expect(await check()).toEqual({ code: 1, out: "", err: `${failed} (HTTP 400, invalid_grant); sign in again with \`${command}\`\n` });
      status = 401;
      expect((await check()).err).toBe(`${failed} (HTTP 401); sign in again with \`${command}\`\n`);
      status = 503;
      expect((await check()).err).toBe(`${failed} (HTTP 503)\n`);
    } finally {
      spy.mockRestore();
    }
    expect(new Set(asked)).toEqual(new Set(["https://auth.openai.com/oauth/token"]));
    c.service.service.subscriptionModels = async () => ["gpt-test"];
    const [signIn] = offeredIn(`\`${command}\``);
    const again = await connection([...signIn!.slice(1), "--login", "device", "--model", "gpt-test"], fakeIo({ env: c.env }), c.deps);
    expect(again.code).toBe(0);
    expect((await c.call(["me", "--auth-file", path])).code).toBe(0);
  });

  test.each(["SIGINT", "SIGTERM", "SIGHUP"])("%s during a token's refresh ends the check once the new token is saved", async (name) => {
    const c = await checking();
    for (const argv of [["me"], ["me", "--json"]]) {
      await c.store.add("me", { provider: "openai", credentials: tokens(1), model: "gpt-test" });
      const signals = new EventEmitter();
      c.service.calls.length = 0;
      c.service.service.refresh = async () => {
        signals.emit(name);
        await new Promise((resolve) => setTimeout(resolve, 20));
        return tokens(2, 4102444800);
      };
      const stopped = argv.length > 1 ? { code: 130, out: "", err: "" } : { code: 1, out: "", err: "Check cancelled\n" };
      expect(await c.call(argv, { signals })).toEqual(stopped);
      expect(((await savedSecret(c.store, "me")) as OAuthCredentials).accessToken).toBe("private-2");
      expect([c.service.calls, c.chat.built, signals.eventNames()]).toEqual([[], [], []]);
    }
  });

  test("a stop while the model answers ends the check", async () => {
    const c = await checking();
    const signals = new EventEmitter();
    c.chat.hang = true;
    const checked = c.call(["work"], { signals });
    while (c.chat.requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 1));
    signals.emit("SIGINT");
    expect(await checked).toEqual({ code: 1, out: "", err: "Check cancelled\n" });
  });

  test.each<[string, (store: ConnectionStore) => Promise<unknown>]>([
    ["removed", (store) => store.remove("work")],
    ["renamed", (store) => store.rename("work", "old")],
    ["replaced", (store) => store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("private-n"), model: "gpt-n", endpoint: "https://n.example/v1" })],
  ])("one %s while it is checked isn't said to work, nor blamed", async (_, change) => {
    for (const failure of [undefined, new Error("refused")]) {
      const c = await checking();
      c.chat.failure = failure;
      c.chat.build = async () => void (await change(c.store));
      expect(await c.call(["work"])).toEqual({
        code: 1,
        out: "",
        err: "The connection 'work' was renamed, replaced or removed while it was checked; try again\n",
      });
      rmSync(join(tmp, "auth"), { recursive: true });
    }
  });

  test("a name that isn't saved, a pasted key or an empty model sends nothing", async () => {
    const c = await checking();
    const error = async (...argv: string[]) => {
      const result = await c.call(argv);
      expect([result.code, result.out]).toEqual([1, ""]);
      return result.err.trimEnd();
    };
    expect(await error("gone")).toBe("There is no connection 'gone'; run `yian connection list` to list them");
    expect(await error(PASTED)).not.toContain(PASTED);
    expect(await error("env:OPENAI_API_KEY")).toContain("env:");
    expect(await error("work", "--model", "")).toBe("--model needs a model name");
    expect((await c.call(["work", PASTED])).err).not.toContain(PASTED);
    expect([c.fake.listings, c.chat.built, c.service.calls]).toEqual([[], [], []]);
  });
});

describe("a stop while a token is refreshed", () => {
  const WAITING = "Waiting for a token's refresh, so the new token is saved; it can take up to a minute after the last one goes out\n";
  const tokens = (turn: number, expiresAt = 1) =>
    new OAuthCredentials({ accessToken: `private-${turn}`, refreshToken: `private-r${turn}`, expiresAt, accountId: "private-acct" });

  /** A store at `tmp` whose connection `me` is a subscription with an expired token, and `work` has a key. */
  async function expired() {
    const store = new ConnectionStore(join(tmp, "auth.json"));
    await store.add("me", { provider: "openai", credentials: tokens(1), model: "gpt-a" });
    await store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("private-w"), model: "gpt-a" });
    return store;
  }

  const COMMANDS: [string, number, string][] = [
    ["connection check", 1, "Check cancelled\n"],
    ["models --connection", 130, ""],
  ];

  /**
   * `yian` with `args` in a process of its own, against a sign-in server that replaces the token as the request
   * arrives (`asked`) and answers it at `answer()`. `preload` runs in it first.
   */
  async function refreshedBy(store: ConnectionStore, args: string[], preload = "") {
    const [asked, answered] = [Promise.withResolvers<void>(), Promise.withResolvers<void>()];
    const paths: string[] = [];
    const server = createServer(async (request, response) => {
      paths.push(request.url!);
      asked.resolve();
      await answered.promise;
      response.end('{"access_token": "private-2", "refresh_token": "private-r2", "expires_in": 3600}');
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const { child, ended, streams } = spawnYian(
      store,
      args,
      `${preload}\nconst send = globalThis.fetch;\n` +
        `globalThis.fetch = (url, init) => send(${JSON.stringify(origin)} + new URL(url).pathname, init);\n`,
    );
    const waits = new Promise<void>((resolve) => child.stderr!.on("data", () => streams.err.includes(WAITING) && resolve()));
    return {
      child,
      ended,
      streams,
      paths,
      answer: answered.resolve,
      asked: Promise.race([asked.promise, ended]),
      /** Resolves once it says what it waits for. */
      waits: Promise.race([waits, ended]),
      close: () => {
        killGroup(child, "SIGKILL");
        server.closeAllConnections();
        server.close();
      },
    };
  }

  /** `yian` with `args`, after the module `preload`, leading a process group as a shell's job does. */
  function spawnYian(store: ConnectionStore, args: string[], preload: string) {
    const path = join(tmp, "preload.mjs");
    writeFileSync(path, preload);
    const flags =
      process.versions.bun !== undefined
        ? ["--no-install", "--no-env-file", "--preload", path]
        : ["--import", pathToFileURL(path).href];
    const bin = fileURLToPath(new URL("../../src/cli/bin.ts", import.meta.url));
    const env = { PATH: process.env["PATH"], HOME: tmp, TMPDIR: tmp, YIAN_AUTH_FILE: store.path, NODE_NO_WARNINGS: "1" };
    const child = spawn(process.execPath, [...flags, bin, ...args], {
      cwd: tmp,
      env,
      stdio: ["pipe", "pipe", "pipe"],
      timeout: 25_000,
      detached: true,
    });
    const streams = { out: "", err: "" };
    child.stdout.on("data", (data) => (streams.out += data));
    child.stderr.on("data", (data) => (streams.err += data));
    return { child, streams, ended: once(child, "close") as Promise<[number | null, NodeJS.Signals | null]> };
  }

  /** Send `signal` to the process group of `child`, as a terminal's Ctrl-C does; nothing once it is gone. */
  function killGroup(child: ChildProcess, signal: NodeJS.Signals) {
    try {
      process.kill(-child.pid!, signal);
    } catch {
      // It has ended.
    }
  }

  const REFRESHES = new URL("../../src/llm_clients/auth/refreshes.ts", import.meta.url).href;
  const soon = () => new Promise((resolve) => setTimeout(resolve, 100));

  test.each(COMMANDS)("a second signal doesn't end `yian %s`, which says what it waits for and saves the new token", async (words, code, said) => {
    const store = await expired();
    const { child, ended, streams, paths, asked, waits, answer, close } = await refreshedBy(store, [...words.split(" "), "me"]);
    try {
      await asked;
      // Twice, a moment apart, as `npm exec` and `npm run` pass on one Ctrl-C.
      child.kill("SIGINT");
      await soon();
      child.kill("SIGINT");
      await waits;
      expect([child.exitCode, child.signalCode, streams.err]).toEqual([null, null, WAITING]);
      child.kill("SIGINT");
      child.kill("SIGTERM");
      answer();
      expect(await ended).toEqual([code, null]);
      expect([streams, paths]).toEqual([{ out: "", err: WAITING + said }, ["/oauth/token"]]);
      expect(await savedSecret(store, "me")).toMatchObject({ accessToken: "private-2", refreshToken: "private-r2" });
    } finally {
      close();
    }
  }, 30_000);

  /** `yian run` of a flow whose agent needs the expired token: the command line, and its log. */
  function runOf(...options: string[]) {
    const flow = join(tmp, "flow.yaml");
    writeFileSync(flow, "id: f\nname: f\nnodes:\n  a: {kind: agent, prompt: hi, output: !str}\noutput: ${a.output}\n");
    return ["run", flow, "--quiet", "--log", join(tmp, "log.jsonl"), ...options];
  }

  test.each<[string, string[], "group" | "process", NodeJS.Signals]>([
    ["yian run", [], "process", "SIGINT"],
    ["yian run", [], "process", "SIGTERM"],
    ["yian run --json, from its terminal", ["--json"], "group", "SIGINT"],
    ["yian run --json", ["--json"], "process", "SIGTERM"],
  ])("a second signal ends %s only once the new token is saved, and the run says what it waits for", async (_, options, to, signal) => {
    const store = await expired();
    const { child, ended, streams, paths, asked, waits, answer, close } = await refreshedBy(store, runOf(...options));
    const send = () => (to === "group" ? killGroup(child, signal) : child.kill(signal));
    try {
      await asked;
      send();
      await soon();
      send();
      await waits;
      expect([child.exitCode, child.signalCode]).toEqual([null, null]);
      expect(streams.err.split(WAITING)).toHaveLength(2);
      answer();
      // As the shell sees the second signal's end: by the signal itself, or as `run --json` ends on one.
      expect(await ended).toEqual(options.length === 0 ? [null, signal] : [130, null]);
      expect([streams.out, paths]).toEqual(["", ["/oauth/token"]]);
      expect(await savedSecret(store, "me")).toMatchObject({ accessToken: "private-2", refreshToken: "private-r2" });
    } finally {
      close();
    }
  }, 30_000);

  test.each(["before", "after"])("a second signal ends a run --json whose loop is blocked, as by a synchronous tool, once its token is saved: signals %s the save", async (when) => {
    const store = await expired();
    const block = "watchRefreshes((out) => out || queueMicrotask(() => { for (;;); }));";
    const preload = `import { watchRefreshes } from ${JSON.stringify(REFRESHES)};\n${block}`;
    const { child, ended, asked, waits, answer, close } = await refreshedBy(store, runOf("--json"), preload);
    try {
      await asked;
      if (when === "after") {
        answer();
        while ((await savedToken(store)) === "private-1") await soon();
        await soon();
      }
      child.kill("SIGTERM");
      await soon();
      child.kill("SIGTERM");
      if (when === "before") await waits;
      answer();
      expect(await ended).toEqual([130, null]);
      expect(await savedToken(store)).toBe("private-2");
    } finally {
      close();
    }
  }, 30_000);

  test("a second signal ends a run --json whose process never says the token is saved, once the parent has waited its time", async () => {
    const store = await expired();
    // Its loop blocked with the refresh out, and the parent's wait, longer than the answer's 30 s and the
    // file lock's 30 s, cut to 1.5 s.
    const preload = `import { watchRefreshes } from ${JSON.stringify(REFRESHES)};
      const later = globalThis.setTimeout;
      watchRefreshes((out) => out && later(() => { for (;;); }, 50));
      globalThis.setTimeout = (run, ms, ...rest) => later(run, ms > 60_000 ? 1_500 : ms, ...rest);`;
    const { child, ended, asked, close } = await refreshedBy(store, runOf("--json"), preload);
    try {
      await asked;
      child.kill("SIGTERM");
      await soon();
      child.kill("SIGTERM");
      const stopped = performance.now();
      expect(await ended).toEqual([130, null]);
      expect(performance.now() - stopped).toBeGreaterThan(1_400);
      // The run's process is gone too: only the kill ends it.
      const alive = () => {
        try {
          return process.kill(-child.pid!, 0);
        } catch {
          return false;
        }
      };
      for (let i = 0; i < 100 && alive(); i++) await new Promise((resolve) => setTimeout(resolve, 20));
      expect(alive()).toBe(false);
    } finally {
      close();
    }
  }, 30_000);

  test("a refresh that goes out after the second signal of a run --json restarts the parent's wait", async () => {
    const store = await expired();
    // The parent's wait cut to 1.5 s, as above. A second refresh goes out 1 s after the stop reaches the run,
    // which then blocks, never saying either is saved.
    const preload = `import { refreshSent } from ${JSON.stringify(REFRESHES)};
      const later = globalThis.setTimeout;
      process.on("SIGUSR2", () => later(() => { refreshSent(); later(() => { for (;;); }, 50); }, 1_000));
      globalThis.setTimeout = (run, ms, ...rest) => later(run, ms > 60_000 ? 1_500 : ms, ...rest);`;
    const { child, ended, asked, close } = await refreshedBy(store, runOf("--json"), preload);
    try {
      await asked;
      child.kill("SIGTERM");
      await soon();
      child.kill("SIGTERM");
      const stopped = performance.now();
      expect(await ended).toEqual([130, null]);
      // 1.5 s from the second refresh, not from the second signal.
      expect(performance.now() - stopped).toBeGreaterThan(2_000);
    } finally {
      close();
    }
  }, 30_000);

  test("Ctrl-C keys at a terminal end yian run's chat once the new token is saved, and the chat says what it waits for", async () => {
    const store = new ConnectionStore(join(tmp, "auth.json"));
    await store.add("me", { provider: "openai", credentials: tokens(1, Date.now() / 1000 + 3600), model: "gpt-a" });
    const flow = join(tmp, "chat.yaml");
    writeFileSync(
      flow,
      "id: f\nname: f\ninput:\n  inbox: !Inbox(str)\nnodes:\n" +
        "  heard: {kind: call, call: take, input: {from: \"${input.inbox}\", take: all}}\n" +
        "  reply: {kind: agent, depends_on: [heard], prompt: hi, steer_inbox: \"${input.inbox}\", output: !Optional(str)}\n" +
        "output: ${reply.output}\n",
    );
    // Its pipes read as a terminal's, and an hour passes once `due` exists: after the chat's own key check.
    const due = join(tmp, "due");
    const preload = `import { existsSync } from "node:fs";
      Object.assign(process.stdin, { isTTY: true, setRawMode: () => process.stdin });
      Object.assign(process.stderr, { isTTY: true, columns: 100 });
      const { now } = Date;
      Date.now = () => now() + (existsSync(${JSON.stringify(due)}) ? 3_600_000 : 0);`;
    const { child, ended, streams, asked, waits, answer, close } = await refreshedBy(store, ["run", flow, "--log", join(tmp, "log.jsonl")], preload);
    try {
      await Promise.race([ended, (async () => {
        while (!streams.err.includes("You:")) await soon();
      })()]);
      writeFileSync(due, "");
      child.stdin!.write("hi\r");
      await asked;
      child.stdin!.write("\x03");
      await soon();
      child.stdin!.write("\x03");
      // Before any signal could have it said, as the one that ends a child that runs too long.
      await Promise.race([waits, new Promise((resolve) => setTimeout(resolve, 10_000))]);
      expect([child.exitCode, streams.err.split(WAITING).length], streams.err).toEqual([null, 2]);
      expect(streams.err).not.toContain("chat cancelled");
      answer();
      expect(await ended).toEqual([130, null]);
      expect(streams.err).toContain("chat cancelled");
      expect(await savedToken(store)).toBe("private-2");
    } finally {
      close();
    }
  }, 30_000);

  test("a run --json whose parent is killed still saves the new token, however late its answer", async () => {
    const store = await expired();
    const { child, asked, answer, close } = await refreshedBy(store, runOf("--json"));
    try {
      await asked;
      child.kill("SIGKILL");
      // Past the 5 s that the run's process gives the run to stop.
      await new Promise((resolve) => setTimeout(resolve, 5_700));
      answer();
      for (let i = 0; i < 200 && (await savedToken(store)) === "private-1"; i++) await new Promise((resolve) => setTimeout(resolve, 20));
      expect(await savedToken(store)).toBe("private-2");
    } finally {
      close();
    }
  }, 30_000);

  test.each<[string, () => string[]]>([
    ["run", () => runOf()],
    ["run --json", () => runOf("--json")],
    ["connection check", () => ["connection", "check", "me"]],
  ])("a token that can't be saved after a stop is said: yian %s", async (_, args) => {
    const store = await expired();
    const { child, ended, streams, asked, answer, close } = await refreshedBy(store, args());
    try {
      await asked;
      child.kill("SIGTERM");
      await soon();
      child.kill("SIGTERM");
      await soon();
      writeFileSync(store.path, "{");
      answer();
      await ended;
      expect(streams.err.split("\n").filter((line) => line.includes("token"))).toEqual([
        expect.stringMatching(/^The new token couldn't be saved \(.*auth\.json.*\); you may need to sign in again$/),
      ]);
    } finally {
      close();
    }
  }, 30_000);

  const savedToken = async (store: ConnectionStore) => ((await savedSecret(store, "me")) as OAuthCredentials).accessToken;

  test("a command that ends while a refresh it left is out exits once the token is saved", async () => {
    const store = await expired();
    const marker = join(tmp, "saved");
    const { ended, streams, child } = spawnYian(
      store,
      ["--version"],
      `import { writeFileSync } from "node:fs";
       import { refreshSent } from ${JSON.stringify(REFRESHES)};
       const done = refreshSent();
       setTimeout(() => { writeFileSync(${JSON.stringify(marker)}, ""); done(); }, 1500);`,
    );
    try {
      expect([await ended, existsSync(marker), streams.err]).toEqual([[0, null], true, WAITING]);
    } finally {
      killGroup(child, "SIGKILL");
    }
  }, 30_000);
});

test("a sign-in for a host says what connection add does, its environment counted", async () => {
  const said: string[] = [];
  for (const host of [true, false]) {
    const c = adding({ XAI_API_KEY: "private-x", VLLM_API_KEY: "private-v", YIAN_DEFAULT_CONNECTION: "env:VLLM_API_KEY" });
    const io = fakeIo({ env: c.env });
    const { signal } = new AbortController();
    // The host's own store, not the one its environment names.
    const store = host ? new ConnectionStore(join(tmp, "hosts", "auth.json"), { env: io.io.env }) : c.store;
    if (host) {
      const terminal = { askText: async () => "private-typed", askChoice: async () => "m1", close: () => {} };
      expect(await signIn(store, "xai", "xai", io.io, { terminal, deps: c.deps, signal })).toBe("m1");
      expect(existsSync(c.path)).toBe(false);
    } else {
      expect((await connection(["add", "xai", "--model", "m1"], io, c.deps)).code).toBe(0);
    }
    expect(store.get("xai")).toMatchObject({ provider: "xai", method: "api_key", model: "m1" });
    // The host's user can use the variable's key as it is, so a key is asked for.
    expect(((await savedSecret(store, "xai")) as ApiKeyCredentials).apiKey).toBe(host ? "private-typed" : "private-x");
    said.push(io.out());
    rmSync(join(tmp, "auth"), { recursive: true });
  }
  expect(said[1]).toBe(`Using the xai key in XAI_API_KEY\n${said[0]}`);
  expect(said[0]).toContain("YIAN_DEFAULT_CONNECTION overrides the saved default 'xai'");
});

test("a sign-in for a host that is stopped while another command holds the store ends, and saves nothing", async () => {
  const c = adding();
  const stop = new AbortController();
  // Its last question: by the stop, only the store's lock is left to wait for.
  const askChoice = async () => {
    setTimeout(() => stop.abort(new Error("stopped")), 500);
    return "m1";
  };
  const terminal = { askText: async () => "private-typed", askChoice, close: () => {} };
  const lock = lockFile(`${c.path}.lock`, { private: true });
  try {
    const signing = signIn(c.store, "xai", "xai", fakeIo({ env: c.env }).io, { terminal, deps: c.deps, signal: stop.signal });
    await expect(signing).rejects.toThrow("stopped");
  } finally {
    lock.release();
  }
  expect(c.store.get("xai")).toBeNull();
  // Well before the wait for the store would end by itself.
}, 10_000);

describe("a sign-in to Azure for a host", () => {
  const RESOURCE = "https://r.openai.azure.com/";
  const PROMPTED = "https://typed.openai.azure.com/";
  const ENDPOINT = "Azure OpenAI endpoint (https://<resource>.openai.azure.com/):";
  const VERSION = "Azure OpenAI API version (for example 2025-03-01-preview):";

  /** Sign in with `env`, and return what was said and asked, in order, and the saved connection. */
  async function signsIn(env: Record<string, string>) {
    const c = adding({ OPENAI_API_VERSION: "v", ...env });
    const shown: string[] = [];
    const answers: Record<string, string> = {
      [ENDPOINT]: PROMPTED,
      "azure API key:": "private-typed",
      [VERSION]: "2025-03-01-preview",
      "Deployment name:": "dep",
    };
    const terminal: NonNullable<AuthDeps["terminal"]> = {
      askText: async (label) => {
        shown.push(label);
        return answers[label]!;
      },
      askChoice: async () => null,
      close: () => {},
    };
    const io = { ...fakeIo({ env: c.env }).io, stdout: { write: async (text: string) => void shown.push(text) } };
    const { signal } = new AbortController();
    expect(await signIn(c.store, "work", "azure", io, { terminal, deps: c.deps, signal })).toBe("dep");
    const saved = c.store.get("work")!;
    expect(c.answers().map((each) => each.slice(2))).toEqual([["private-typed", saved.endpoint]]);
    return { shown: shown.slice(0, shown.indexOf("Deployment name:")), endpoint: saved.endpoint, apiVersion: saved.apiVersion };
  }

  test("asks for the API version after the key when OPENAI_API_VERSION is unset, as `yian connection add` does", async () => {
    expect(await signsIn({ AZURE_OPENAI_ENDPOINT: RESOURCE, OPENAI_API_VERSION: "" })).toEqual({
      shown: [`Using the endpoint in AZURE_OPENAI_ENDPOINT: ${RESOURCE}\n`, "azure API key:", VERSION],
      endpoint: RESOURCE,
      apiVersion: "2025-03-01-preview",
    });
  });

  test.each([
    ["of another form, as a space a .env left", "2024-10-21 ", "OPENAI_API_VERSION must be 1 to 64 letters, digits, dots, hyphens and underscores"],
    ["shaped like a key", "sk-proj-version", "OPENAI_API_VERSION can't look like an API key"],
    ["holding the key typed", "v-private-typed", "An API version can't be or hold an API key or a header value yian has, as list shows it"],
  ])("doesn't offer an OPENAI_API_VERSION %s: it says it is ignored, and asks", async (_, variable, why) => {
    const signed = await signsIn({ AZURE_OPENAI_ENDPOINT: RESOURCE, OPENAI_API_VERSION: variable });
    expect(signed).toEqual({
      shown: [`Using the endpoint in AZURE_OPENAI_ENDPOINT: ${RESOURCE}\n`, "azure API key:", `${why}; OPENAI_API_VERSION is ignored\n`, VERSION],
      endpoint: RESOURCE,
      apiVersion: "2025-03-01-preview",
    });
    expect(signed.shown.join("")).not.toContain(variable.trim());
  });

  test("says which endpoint its variable names before it asks for the key", async () => {
    expect(await signsIn({ AZURE_OPENAI_ENDPOINT: RESOURCE })).toEqual({
      shown: [`Using the endpoint in AZURE_OPENAI_ENDPOINT: ${RESOURCE}\n`, "azure API key:"],
      endpoint: RESOURCE,
      apiVersion: "v",
    });
  });

  test("asks for an endpoint when the variable is unset, or says why it can't be used", async () => {
    const asked = { shown: [ENDPOINT, "azure API key:"], endpoint: PROMPTED, apiVersion: "v" };
    expect(await signsIn({})).toEqual(asked);
    rmSync(join(tmp, "auth"), { recursive: true });
    expect(await signsIn({ AZURE_OPENAI_ENDPOINT: `https://${PASTED}@r.example/` })).toEqual({
      ...asked,
      shown: [expect.stringMatching(/^AZURE_OPENAI_ENDPOINT must be a lowercase https:.*\n$/), ...asked.shown],
    });
  });
});

describe("a store yian connection can't change or read", () => {
  test.each(
    ["remove me", "remove me --json", "remove --all", "remove --all --json", "default work", "rename me home"],
  )("a stop while another command holds it ends `%s`, and changes nothing", async (words) => {
    const argv = words.split(" ");
    const { path, env } = await threeConnections();
    const before = readFileSync(path, "utf8");
    const lock = lockFile(`${path}.lock`, { private: true });
    try {
      for (const name of ["SIGINT", "SIGTERM", "SIGHUP"]) {
        const signals = new EventEmitter();
        const editing = connection(argv, fakeIo({ env }), { signals });
        await new Promise((resolve) => setTimeout(resolve, 20));
        signals.emit(name);
        const stopped = argv.includes("--json") ? { code: 130, err: "" } : { code: 1, err: "Cancelled; nothing was changed\n" };
        expect(await editing).toEqual({ out: "", ...stopped });
        expect(signals.eventNames()).toEqual([]);
      }
    } finally {
      lock.release();
    }
    expect(readFileSync(path, "utf8")).toBe(before);
  });

  const COMMANDS_ON_ME: string[][] = [
    ["list"],
    ["add", "anthropic", "--model", "m1"],
    ["add", "openai", "--login", "device"],
    ["check", "me"],
    ["default", "me"],
    ["rename", "me", "home"],
    ["remove", "me"],
  ];

  test("a folder others can read is named, with the chmod that fixes it", async () => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key" });
    const folder = dirname(c.path);
    chmodSync(folder, 0o755);
    const err = `Credential storage folder ${folder} must be private to its owner; fix it with: chmod 700 ${folder}\n`;
    for (const argv of [...COMMANDS_ON_ME, ["remove", "--all"]]) {
      expect([argv, await connection(argv, fakeIo({ env: c.env }), c.deps)]).toEqual([argv, { code: 1, out: "", err }]);
    }
    chmodSync(folder, 0o700);
    expect((await connection(["list"], fakeIo({ env: c.env }))).code).toBe(0);
  });

  test.each([
    ["a damaged store", '{"version": 2, "conne', "is malformed; restore it, or remove it with"],
    [
      "a version 1 store",
      JSON.stringify({
        version: 1,
        default_provider: "anthropic",
        providers: {
          anthropic: { method: "api_key", model: "m", credential_id: "abcd", credentials: { api_key: "private-v1" } },
        },
      }),
      "holds version 1 logins, which this yian can't read; remove it with",
    ],
  ])("%s is refused and left as it is, naming the commands that start again", async (_, text, problem) => {
    const c = adding({ ANTHROPIC_API_KEY: "private-key" });
    writeFileSync(c.path, text, { mode: 0o600 });
    const [remove, add] = [`remove --all --auth-file ${c.path}`, `add NAME --auth-file ${c.path}`];
    const message = `Credential storage at ${c.path} ${problem} \`yian connection ${remove}\` and sign in again with \`yian connection ${add}\``;
    for (const argv of COMMANDS_ON_ME) {
      const result = await connection(argv, fakeIo({ env: c.env }), c.deps);
      expect([argv, result]).toEqual([argv, { code: 1, out: "", err: `${message}\n` }]);
    }
    const listed = await run(models, modelsArgs({ connection: "me" }), fakeIo({ env: c.env }), c.deps);
    expect(listed).toEqual({ code: 1, out: "", err: `Couldn't list the connection's models: ${message}\n` });
    expect(readFileSync(c.path, "utf8")).toBe(text);
    expect([c.service.calls, c.fake.listings]).toEqual([[], []]);
    // As printed.
    expect((await connection(remove.split(" "), fakeIo({ env: c.env }), c.deps)).code).toBe(0);
    c.fake.models = ["m1"];
    const again = [...add.replace("NAME", "anthropic").split(" "), "--model", "m1"];
    expect((await connection(again, fakeIo({ env: c.env }), c.deps)).code).toBe(0);
  });
});

/** Someone at a terminal: takes an API key over a subscription, and names a model. */
const person: NonNullable<AuthDeps["terminal"]> = {
  askText: async () => "m1",
  askChoice: async (_, choices) => choices.find((each) => each === "api_key") ?? choices[0]!,
  close: () => {},
};

/** The words of each `yian connection` command `message` offers, without `yian`. */
function offeredIn(message: string): string[][] {
  return [...message.matchAll(/`yian (connection [^`]+)`/g)].map((match) => shellWords(match[1]!));
}

describe("a command a message offers works as printed, and puts right what the message is about", () => {
  /** An empty store, and an environment with every provider's key and Azure's settings. */
  function offering() {
    const azure = { AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com", OPENAI_API_VERSION: "2024-10-21" };
    const c = adding({ ...azure, TEAM: "private-team" });
    for (const variable of Object.values(PROVIDER_API_KEY_ENV)) c.env[variable!] = "private-key";
    const env = (name: string) => c.env[name];
    const call = (...argv: string[]) => connection(argv, fakeIo({ env: c.env }), { ...c.deps, terminal: person });
    const save = (name: string, provider: string) =>
      c.store.add(name, { provider, credentials: new ApiKeyCredentials("private-saved"), model: "m1" });
    /** Run each `yian connection` command `message` offers, its placeholders replaced by what `fill` holds for them. */
    const follow = async (message: string, fill: Record<string, string> = {}) => {
      const offered = offeredIn(message);
      expect(offered).not.toEqual([]);
      for (const command of offered) {
        const words = command.map((word) => fill[word] ?? word);
        expect([words, await call(...words.slice(1))]).toEqual([words, { code: 0, out: expect.any(String), err: "" }]);
      }
    };
    return { ...c, vars: c.env, env, call, save, follow };
  }

  /** The message `attempt` fails with. */
  async function refused(attempt: () => unknown): Promise<string> {
    try {
      await attempt();
    } catch (error) {
      return (error as Error).message;
    }
    throw new Error("nothing was refused");
  }

  test.each([...SUPPORTED_LLM_PROVIDERS])("no model for %s", async (provider) => {
    const { env, follow } = offering();
    const resolve = () => resolveModelConfig({ provider }, { env });
    await follow(await refused(resolve));
    expect(resolve()).toMatchObject({ provider, model: expect.any(String), _connection: { name: provider, provider } });
  });

  test("no provider or model, and a model without a provider", async () => {
    for (const set of [{}, { YIAN_DEFAULT_MODEL: "gpt-x" }]) {
      const { env, path, vars, follow } = offering();
      Object.assign(vars, set);
      await follow(await refused(() => resolveModelConfig({}, { env })), { "<provider>": "anthropic" });
      expect(resolveModelConfig({}, { env })).toMatchObject({ provider: "anthropic" });
      rmSync(dirname(path), { recursive: true });
    }
  });

  test("a saved connection this yian can't use", async () => {
    const { env, path, save, follow } = offering();
    for (const name of ["work", "anthropic"]) {
      await save(name, "anthropic");
      await save("other", "google");
      const damaged = JSON.parse(readFileSync(path, "utf8"));
      Object.assign(damaged.connections[name], { method: "none", credentials: null });
      writeFileSync(path, JSON.stringify(damaged));
      const resolve = () => resolveModelConfig({ provider: "anthropic" }, { env })["_connection"];
      await follow(await refused(resolve), { "<name>": "other", NAME: "new" });
      expect(resolve()).toMatchObject({ name: "new", method: "api_key" });
      rmSync(path);
    }
  });

  test("a default connection that can't be used", async () => {
    const { env, path, store, save, follow } = offering();
    for (const name of ["work", "other"]) await save(name, "anthropic");
    const resolve = () => resolveModelConfig({}, { env });
    // Its provider may have another default.
    await store.setDefault("other", { providerOnly: true });
    expect(resolve()).toMatchObject({ connection: "work" });
    const newer = JSON.parse(readFileSync(path, "utf8"));
    newer.connections.claude = { ...newer.connections.work, id: `c_${"d".repeat(32)}`, provider: "claude" };
    writeFileSync(path, JSON.stringify({ ...newer, default: "claude" }));
    await follow(await refused(resolve), { "<name>": "work", NAME: "new" });
    expect(resolve()).toMatchObject({ connection: "new" });
  });

  test("YIAN_DEFAULT_CONNECTION naming none", async () => {
    const { env, vars, save, call, follow } = offering();
    await save("work", "anthropic");
    vars["YIAN_DEFAULT_CONNECTION"] = "gone";
    await follow(await refused(() => resolveModelConfig({}, { env })), { "<name>": "work", NAME: "new" });
    expect((await call("list")).out).toContain("\n  work: anthropic");
  });

  test("a run whose connection is gone, or whose sign-in ended, after a rename too", async () => {
    const { env, store, save, follow } = offering();
    await save("anthropic", "anthropic");
    const bound = (name: string) => connectionRecord(store.get(name)!);
    const recorded = bound("anthropic");
    await store.remove("anthropic");
    // Adding it again makes another connection, which this run stops on too, so no command is offered.
    expect(offeredIn(await refused(() => connectionCredentials(recorded, { env })))).toEqual([]);
    await save("anthropic", "anthropic");
    expect(await refused(() => connectionCredentials(recorded, { env }))).toContain("changed since the run bound it");

    const ended = new OAuthCredentials({
      ...{ accessToken: "private-ended", refreshToken: "private-used" },
      ...{ expiresAt: 1, accountId: "test-account" },
    });
    await store.add("me", { provider: "openai", credentials: ended, model: "gpt-test" });
    const subscription = bound("me");
    await store.rename("me", "home");
    const read = () =>
      connectionCredentials(subscription, {
        env,
        refresh: () => {
          throw new AuthError("Refresh failed; sign in again");
        },
      });
    const message = await refused(read);
    expect(message).toContain("`yian connection add home --provider openai --method subscription`");
    await follow(message);
    // The same account keeps its id, so the run itself can go on.
    expect((await read()).credentials).toMatchObject({ accessToken: "private-access" });

    // Removed while its token was refreshed, it has no name to sign in to again.
    await store.add("home", { provider: "openai", credentials: ended, model: "gpt-test" });
    const removed = connectionCredentials(subscription, {
      env,
      refresh: async () => {
        await store.remove("home");
        throw new AuthError("Refresh failed; sign in again");
      },
    });
    expect(await refused(() => removed)).toBe(
      "connection 'me' this run uses is gone; put back the login file that held it (a login added again is another " +
        'connection), or rebind it to another connection',
    );
  });

  test("no key or connection at a call, and a key prompt without a terminal", async () => {
    const { env, vars, follow } = offering();
    const noAzureKey = (name: string) => (name === "AZURE_OPENAI_API_KEY" ? undefined : vars[name]);
    const azure = { provider: "azure", model: "m1" };
    const messages = [
      await refused(() => chatModelFromConfig({ provider: "openai", model: "m1" }, { env: (name) => (name === "OPENAI_API_KEY" ? undefined : vars[name]) })),
      await refused(() => chatModelFromConfig(azure, { env: noAzureKey, onWarning: () => {} })),
      await refused(() => ensureEnvKey("xai", { env: new CommandEnv(() => undefined), terminal: null })),
    ];
    for (const message of messages) {
      const NAME = / --provider ([a-z]+)`/.exec(message)?.[1] ?? "";
      await follow(message, { NAME });
    }
    const { connections } = new ConnectionStore(vars["YIAN_AUTH_FILE"]!).read();
    expect(connections.map(({ name, provider }) => [name, provider]).sort()).toEqual([
      ...[["azure", "azure"], ["openai", "openai"], ["xai", "xai"]],
    ]);
  });

  test("a name that a file doesn't hold, its path quoted", async () => {
    const { call, follow } = offering();
    mkdirSync(join(tmp, "my logins"), { mode: 0o700 });
    const at = ["--auth-file", join(tmp, "my logins", "auth.json")];
    expect((await call("add", "home", "--provider", "anthropic", "--model", "m1", ...at)).code).toBe(0);
    for (const words of [["check", "gone"], ["default", "gone"], ["rename", "gone", "new"]]) {
      const { err } = await call(...words, ...at);
      expect(offeredIn(err)).toEqual([["connection", "list", ...at]]);
      await follow(err);
    }
  });

  test("another key under the same name, and an empty store", async () => {
    const { vars, store, call, follow } = offering();
    const add = ["add", "work", "--provider", "anthropic", "--model", "m1"];
    await call(...add);
    vars["ANTHROPIC_API_KEY"] = "private-other";
    const { out } = await call(...add);
    expect(out).toContain("if it is another account's, run `yian connection remove work`, then sign in again");
    await follow(out);
    expect(store.read().connections).toEqual([]);
    await follow((await call("list")).out, { NAME: "anthropic" });
    expect(store.get("anthropic")).not.toBeNull();
  });

  test("a credential in a config, or given by a host", async () => {
    const { store, follow } = offering();
    const fill = { NAME: "openai", ID: "acme", "HEADER=VARIABLE": "X-Team=TEAM" };
    const saved = () => {
      const { organization, project, headerNames } = store.get("openai")!;
      return { organization, project, headerNames };
    };
    const none = { organization: null, project: null, headerNames: [] };
    for (const [field, kept] of [
      ["api_key", none],
      ["organization", { ...none, organization: "acme" }],
      ["project", { ...none, project: "acme" }],
      ["headers", { ...none, headerNames: ["X-Team"] }],
    ] as const) {
      await follow(configErrors({ [field]: "x" })[0]!.message, fill);
      expect([field, saved()]).toEqual([field, kept]);
    }
    const flow = await loadFlow("id: f\nname: f\nkind: code\ncode: return 1\n");
    for (const option of ["apiKey", "headers"]) {
      await follow(await refused(() => runFlow(flow, {}, { [option]: "x" } as object)), fill);
    }
  });
});

describe("what yian connection says runs use", () => {
  const PROVIDERS = { a: "vllm", b: "vllm", c: "openrouter", d: "openrouter" } as const;
  const VARIABLES = { vllm: "VLLM_API_KEY", openrouter: "OPENROUTER_API_KEY" } as const;
  type Name = keyof typeof PROVIDERS;

  /**
   * What runs use, read from the view each takes: the connection of a run on each provider, and
   * `unnamed`, of one that names none; `"none"` without one. `null` when every run fails.
   */
  function truth(path: string, env: Record<string, string>) {
    const read = (name: string) => env[name];
    let view: ConnectionView;
    try {
      view = defaultsView(new ConnectionStore(path, { env: read }), read)!;
    } catch (error) {
      if (error instanceof RangeError) return null;
      throw error;
    }
    const used = (request: () => string | null) => {
      try {
        const name = request();
        if (name === null) return "none";
        return view.byName(name) === null ? "fails" : name;
      } catch (error) {
        if (error instanceof RangeError) return "fails";
        throw error;
      }
    };
    return { on: (provider: string) => used(() => view.providerDefault(provider)), unnamed: used(() => view.overallDefault()) };
  }

  /** Check that every line of `out` that says what runs use is true, and that none is missing. */
  function check(out: string, [verb, name]: string[], path: string, env: Record<string, string>) {
    const found = truth(path, env);
    if (found === null) {
      expect(out).toContain("No run can start: ");
      return;
    }
    const { on, unnamed } = found;
    const provider = PROVIDERS[name as Name];
    const claims: [RegExp, (match: RegExpExecArray) => unknown][] = [
      [/^Default connection: (\S+)/m, ([, used]) => unnamed === used],
      [/^Runs on (\S+) use its default connection '(\S+)', not '(\S+)'/m, ([, p, used, not]) => on(p!) === used && used !== not],
      [/^Runs on (\S+) now use '(\S+)'/m, ([, p, used]) => on(p!) === used],
      [/^Runs on (\S+) now have no (default )?connection/m, ([, p]) => on(p!) === "none"],
      [/^YIAN_DEFAULT_\w+ .*, so runs that name no provider use '([^']+)'/m, ([, used]) => unnamed === used],
      [/uns that name no provider fail/, () => unnamed === "fails"],
      [/^No (default )?connection is saved/m, () => unnamed === "none" && new ConnectionStore(path).read().default === null],
    ];
    for (const [pattern, isTrue] of claims) {
      const match = pattern.exec(out);
      if (match === null) continue;
      expect([match[0], isTrue(match)]).toEqual([match[0], true]);
    }
    if (unnamed === "fails") expect(out).toContain("uns that name no provider fail");
    if (unnamed === "none") expect(out).toMatch(/^No (default )?connection is saved/m);
    if (verb === "add" && on(provider) !== name) expect(out).toContain(`Runs on ${provider} use its default connection`);
    const gone = on(provider) === "none" || on(provider).startsWith("env:");
    if (verb === "remove" && gone) expect(out).toContain(`Runs on ${provider} now `);
    // One or two short lines after what was done, one command among them.
    const lines = out.trimEnd().split("\n").filter((line) => !/^(Using|Saved|Removed|Renamed|It replaces|The key or|Default \S+ connection)/.test(line));
    expect(lines.length).toBeLessThanOrEqual(2);
    if (verb === "add") expect(lines.length).toBeGreaterThan(0);
    expect(lines.join("\n").match(/`/g)?.length ?? 0).toBeLessThanOrEqual(2);
    return /`yian connection (default \w( --provider-only)?)`/.exec(lines.join("\n"))?.[1];
  }

  const KEYS = { VLLM_API_KEY: "private-v", OPENROUTER_API_KEY: "private-o" };
  test.each<[string, Record<string, string>]>([
    ["nothing", {}],
    ["both keys", KEYS],
    ["YIAN_DEFAULT_CONNECTION a saved name", { YIAN_DEFAULT_CONNECTION: "a" }],
    ["YIAN_DEFAULT_CONNECTION the environment's", { ...KEYS, YIAN_DEFAULT_CONNECTION: "env:OPENROUTER_API_KEY" }],
    ["YIAN_DEFAULT_CONNECTION no name", { YIAN_DEFAULT_CONNECTION: PASTED }],
    ["YIAN_DEFAULT_CONNECTION a key that isn't", { YIAN_DEFAULT_CONNECTION: "env:OPENROUTER_API_KEY" }],
    ["YIAN_DEFAULT_PROVIDER", { YIAN_DEFAULT_PROVIDER: "openrouter", YIAN_DEFAULT_CONNECTION: "a" }],
  ])(
    "is what a run uses, after any order of commands, with %s set",
    async (_, set) => {
      const sync = spyOn(fs, "fsyncSync").mockImplementation(() => {});
      try {
        // A fixed sequence, so a failure repeats.
        let seed = 1;
        const pick = (n: number) => {
          seed = (seed * 1103515245 + 12345) % 2147483648;
          return Math.floor((seed / 2147483648) * n);
        };
        for (let round = 0; round < 20; round++) {
          const c = adding({ ...set, KEY: "private-key" });
          c.fake.models = ["m1"];
          const history: string[][] = [];
          for (let step = 0; step < 9; step++) {
            const name = "abcd"[pick(4)]!;
            const login = ["--provider", PROVIDERS[name as Name], "--api-key-env", "KEY", "--model", "m1"];
            const argv = [
              ["add", name, ...login],
              ["add", name, ...login, "--default"],
              ["remove", name],
              ["default", name],
              ["default", name, "--provider-only"],
              // The other name of its provider.
              ["rename", name, { a: "b", b: "a", c: "d", d: "c" }[name]!],
            ][pick(6)]!;
            const { code, out } = await connection(argv, fakeIo({ env: c.env }), c.deps);
            // A name that isn't saved.
            if (code !== 0) continue;
            history.push(argv);
            try {
              const fix = check(out, argv, c.path, c.env);
              // On a copy of the store, so what it offers doesn't change the sequence.
              const trial = { ...c.env, YIAN_AUTH_FILE: join(tmp, "trial", "auth.json") };
              mkdirSync(dirname(trial.YIAN_AUTH_FILE), { recursive: true, mode: 0o700 });
              const { connections } = new ConnectionStore(c.path).read();
              // A saved connection for `<name>`: one of the same provider, when there is one.
              const same = connections.find((each) => each.provider === PROVIDERS[name as Name]) ?? connections[0];
              const fill: Record<string, string | undefined> = { NAME: "new", "<name>": same?.name };
              for (const words of offeredIn(out)) {
                writeFileSync(trial.YIAN_AUTH_FILE, readFileSync(c.path), { mode: 0o600 });
                const command = words.slice(1).map((word) => fill[word] ?? word);
                const done = await connection(command, fakeIo({ env: trial }), { ...c.deps, terminal: person });
                expect([command, done.code, done.err]).toEqual([command, 0, ""]);
              }
              if (fix === undefined) continue;
              // The command offered is all it takes.
              const after = truth(trial.YIAN_AUTH_FILE, trial)!;
              const chosen = fix.split(" ")[1]!;
              expect(after.on(PROVIDERS[chosen as Name])).toBe(chosen);
              if (!set["YIAN_DEFAULT_CONNECTION"]) expect(after.unnamed).not.toBe("fails");
            } catch (error) {
              throw new Error(`${history.map((each) => each.join(" ")).join("\n")}\nsaid:\n${out}`, { cause: error });
            }
          }
          rmSync(join(tmp, "auth"), { recursive: true });
        }
      } finally {
        sync.mockRestore();
      }
    },
    30_000,
  );

  test("a connection that isn't its provider's default isn't used, and one command makes it so", async () => {
    const c = adding({ KEY: "private-key" });
    const add = (name: string, provider: string) =>
      c.add([name, "--provider", provider, "--api-key-env", "KEY", "--model", "m1"]);
    const call = (...argv: string[]) => connection(argv, fakeIo({ env: c.env }), c.deps);
    for (const [name, provider] of [["a", "xai"], ["b", "xai"], ["c", "anthropic"], ["d", "anthropic"]]) await add(name!, provider!);
    await call("default", "b", "--provider-only");
    // The overall default goes on working.
    expect((await add("a", "xai")).out).toContain("Runs on xai use its default connection 'b', not 'a'");
    expect((await add("d", "anthropic")).out).toContain("Runs on anthropic use its default connection 'c', not 'd'");
    expect((await call("default", "d")).out).toBe("Default connection: d\n");
    // No command changes a default that a variable names.
    c.env["YIAN_DEFAULT_CONNECTION"] = "d";
    expect((await add("b", "xai")).out).toEndWith("Default connection: d\n");
  });

  test("a default this yian can't use is said to be one, and another is offered", async () => {
    const c = adding({ KEY: "private-key" });
    const odd = { provider: "nosuch", method: "api_key", endpoint: "https://h", model: "m", credentials: { api_key: "k" } };
    const saved = { version: 2, connections: { odd: { id: `c_${"b".repeat(32)}`, ...odd } }, default: "odd", provider_defaults: {} };
    writeFileSync(c.path, JSON.stringify(saved), { mode: 0o600 });
    const add = (name: string, ...more: string[]) =>
      c.add([name, "--provider", "xai", "--api-key-env", "KEY", "--model", "m1", ...more]);
    const call = async (...argv: string[]) => (await connection(argv, fakeIo({ env: c.env }), c.deps)).out;
    const fails = "Runs that name no provider fail, as this yian can't use the default connection 'odd'; fix it with ";
    expect((await add("a")).out).toEndWith(`${fails}\`yian connection default a\`\n`);
    expect(await call("default", "odd")).toBe(`${fails}\`yian connection default <name>\`\n`);
    await add("b");
    expect(await call("remove", "b")).toBe(`Removed connection b\n${fails}\`yian connection default <name>\`\n`);
    expect(await call("default", "a")).toBe("Default connection: a\n");
    // None left that it can use: only a new one helps.
    await call("default", "odd");
    const another = `${fails}\`yian connection add NAME --default\`\n`;
    expect(await call("remove", "a")).toBe(`Removed connection a\nRuns on xai now have no connection\n${another}`);
    expect(await call("default", "odd")).toBe(another);
    expect((await add("a", "--default")).out).toEndWith("Default connection: a\n");
  });

  test("with no default, one this yian can't use isn't offered as one", async () => {
    const c = adding({ KEY: "private-key", XAI_API_KEY: "private-env" });
    // An older yian's, say: xai signs in with a key only.
    const odd = { provider: "xai", method: "none", endpoint: "https://h", model: "m", credentials: null };
    const saved = { version: 2, connections: { odd: { id: `c_${"b".repeat(32)}`, ...odd } }, default: null, provider_defaults: {} };
    writeFileSync(c.path, JSON.stringify(saved), { mode: 0o600 });
    const call = async (...argv: string[]) => (await connection(argv, fakeIo({ env: c.env }), c.deps)).out;
    const add = "This yian can't use any saved connection; add one with `yian connection add NAME`\n";
    expect(await call("list")).toContain(`endpoint https://h\n${add}`);
    await c.add(["a", "--provider", "xai", "--api-key-env", "KEY", "--model", "m1"]);
    const key = "'env:XAI_API_KEY', the key in your environment";
    expect(await call("remove", "a")).toBe(`Removed connection a\nRuns on xai now use ${key}\n${add}`);
    // A default elsewhere, so the one command offered would be a choice for xai.
    await c.add(["b", "--provider", "anthropic", "--api-key-env", "KEY", "--model", "m1"]);
    await c.add(["a", "--provider", "xai", "--api-key-env", "KEY", "--model", "m1"]);
    expect(await call("remove", "a")).toBe(`Removed connection a\nRuns on xai now use ${key}\n`);
    // With one of another provider there to choose.
    await call("remove", "b");
    await c.add(["b", "--provider", "anthropic", "--api-key-env", "KEY", "--model", "m1"]);
    await c.add(["d", "--provider", "anthropic", "--api-key-env", "KEY", "--model", "m1"]);
    expect(await call("remove", "b")).toEndWith("No default connection is saved; choose one with `yian connection default <name>`\n");
    expect(await call("list")).toContain("No default connection is saved; choose one with `yian connection default <name>`\n");
  });

  test("a removal of the default says what the variable names; of another connection, nothing", async () => {
    const { call } = await threeConnections({ YIAN_DEFAULT_CONNECTION: "claude" });
    expect((await call("remove", "work")).out).toBe("Removed connection work\n");
    expect((await call("remove", "me")).out).toBe(
      "Removed connection me\nRuns on openai now have no connection\n" +
        "YIAN_DEFAULT_CONNECTION is set, so runs that name no provider use 'claude'\n",
    );
  });

  test("a default variable that overrides the saved default is named, never its invalid value", async () => {
    const { env, call } = await threeConnections({ YIAN_DEFAULT_CONNECTION: "claude" });
    expect((await call("default", "work")).out).toBe(
      "YIAN_DEFAULT_CONNECTION overrides the saved default 'work', so runs that name no provider use 'claude'\n",
    );
    env["YIAN_DEFAULT_CONNECTION"] = "elsewhere";
    const fails = "YIAN_DEFAULT_CONNECTION names a connection runs can't use now, so runs that name no provider fail; change or unset it\n";
    expect((await call("default", "work")).out).toBe(fails);
    env["YIAN_DEFAULT_CONNECTION"] = PASTED;
    expect((await call("default", "work")).out).toBe(fails);
    env["YIAN_DEFAULT_CONNECTION"] = "work";
    expect((await call("default", "work")).out).toBe("Default connection: work\n");
  });
});

describe("openBrowser", () => {
  const URL = "https://auth.example.invalid/authorize?a=1&b=2";
  const SHOWN = `Open this URL to sign in:\n${URL}\n`;

  /**
   * A fake `launch` recording each call and what `out` held then; its child records `unref()` and
   * emits `event` (with an error for "error") just after the call returns, or nothing for `null`.
   */
  function fakeLaunch(out: ReturnType<typeof sink>, event: "spawn" | "error" | null) {
    const launched: { command: string; args: readonly string[]; options: object; printed: string }[] = [];
    const child = Object.assign(new EventEmitter(), { unrefs: 0, unref: () => void (child.unrefs += 1) });
    const launch = (command: string, args: readonly string[], options: object) => {
      launched.push({ command, args, options, printed: out.text() });
      if (event !== null) {
        queueMicrotask(() => child.emit(event, ...(event === "error" ? [new Error("spawn ENOENT")] : [])));
      }
      return child;
    };
    return { launch, launched, child };
  }

  test.each<[NodeJS.Platform, string, string[]]>([
    ["darwin", "open", [URL]],
    ["linux", "xdg-open", [URL]],
    ["freebsd", "xdg-open", [URL]],
    ["win32", "rundll32", ["url.dll,FileProtocolHandler", URL]],
  ])("on %s it prints the URL, then runs %s without a shell, detached, unref'd", async (platform, command, args) => {
    const out = sink();
    const fake = fakeLaunch(out, "spawn");
    await openBrowser(URL, out.out, { platform, launch: fake.launch });
    expect(fake.launched).toEqual([{ command, args, options: { detached: true, stdio: "ignore" }, printed: SHOWN }]);
    expect(fake.child.unrefs).toBe(1);
    expect(out.text()).toBe(SHOWN);
  });

  test("resolves only once the opener has spawned, and a later error doesn't throw", async () => {
    const out = sink();
    const fake = fakeLaunch(out, null);
    let resolved = false;
    const opening = openBrowser(URL, out.out, { platform: "linux", launch: fake.launch }).then(() => {
      resolved = true;
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(fake.launched).toHaveLength(1);
    expect(resolved).toBe(false);
    fake.child.emit("spawn");
    await opening;
    expect(resolved).toBe(true);
    // The error listener stays attached, so a late error doesn't end the process.
    expect(() => fake.child.emit("error", new Error("late"))).not.toThrow();
  });

  test("an opener that fails to start still resolves", async () => {
    const out = sink();
    const fake = fakeLaunch(out, "error");
    await openBrowser(URL, out.out, { platform: "linux", launch: fake.launch });
    expect(fake.launched).toHaveLength(1);
    expect(out.text()).toBe(SHOWN);
  });

  test("a launch that throws still resolves after printing the URL", async () => {
    const out = sink();
    await openBrowser(URL, out.out, {
      platform: "linux",
      launch: () => {
        throw new Error("no opener");
      },
    });
    expect(out.text()).toBe(SHOWN);
  });
});

describe("loginModels", () => {
  test("a login offers its saved model, then its listing; a failed one its own only", async () => {
    const setup = setupAuth();
    await saveEachKind(setup.path);
    const listed: [unknown, ListModelsOptions][] = [];
    const listing = async (provider: unknown, options: ListModelsOptions = {}) => {
      listed.push([provider, options]);
      if (provider === "ollama") throw new ModelListError("refused", { status: 500 });
      return ["claude-other", "claude-test"];
    };
    const result = await loginModels(setup.store, { ...setup.deps, listModels: listing });
    expect(result.models.map((each) => `${each.connection}/${each.model}`)).toEqual([
      "anthropic/claude-test",
      "anthropic/claude-other",
      "azure/gpt-azure",
      "ollama/llama-test",
      "openai/gpt-test",
      "openai/gpt-other",
    ]);
    expect(result.failed).toEqual(["ollama"]);
    // The anthropic listing sent the saved key; ollama's sent none; azure has no listing. The
    // listings run at once, in any order.
    const keys = listed.map(([provider, options]) => [provider, options.apiKey]);
    expect(keys).toHaveLength(2);
    expect(keys).toContainEqual(["anthropic", "private-key"]);
    expect(keys).toContainEqual(["ollama", null]);
  });

  test("an openai key offers its text models, and each listing gets the timeout", async () => {
    const setup = setupAuth();
    await seedLogin(setup.path, { provider: "openai", key: "private-key", model: "gpt-test" });
    await seedLogin(setup.path, { provider: "xai", key: "private-x", model: "grok" });
    const timeouts: unknown[] = [];
    const listing = async (provider: unknown, options: ListModelsOptions = {}) => {
      timeouts.push(options.timeout);
      return provider === "openai" ? ["gpt-image-1", "gpt-other", "text-embedding-3-small"] : ["grok-image"];
    };
    const result = await loginModels(setup.store, { ...setup.deps, listModels: listing }, { timeout: 3 });
    expect(result.models.map((each) => each.model)).toEqual(["gpt-test", "gpt-other", "grok", "grok-image"]);
    expect(timeouts).toEqual([3, 3]);
  });

  test("each key is listed only at its own endpoint, whatever the environment says", async () => {
    const setup = setupAuth();
    const elsewhere = new Map([["OPENAI_BASE_URL", "https://other.example/v1"], ["ANTHROPIC_BASE_URL", "https://other.example"]]);
    const store = new ConnectionStore(setup.path, { env: (name) => elsewhere.get(name) });
    const [openai, anthropic] = ["https://gw.example.com/v1", "https://gw.example.com"];
    await seedLogin(setup.path, { provider: "openai", key: "private-gw", model: "gw-model", endpoint: openai });
    await seedLogin(setup.path, { provider: "anthropic", key: "private-gw2", model: "claude-x", endpoint: anthropic });
    const listed: unknown[] = [];
    const listing = async (provider: unknown, options: ListModelsOptions = {}) => {
      listed.push([provider, options.apiKey, options.baseUrl]);
      return ["gpt-other"];
    };
    expect((await loginModels(store, { ...setup.deps, listModels: listing })).failed).toEqual([]);
    expect(listed).toHaveLength(2);
    expect(listed).toContainEqual(["openai", "private-gw", openai]);
    expect(listed).toContainEqual(["anthropic", "private-gw2", anthropic]);
  });

  test("an openai key's listing sends its organization, project and headers", async () => {
    const setup = setupAuth();
    await seedLogin(setup.path, {
      provider: "openai",
      key: "private-key",
      model: "gpt-test",
      organization: "org-1",
      project: "proj-1",
      headers: { "X-G": "private-gw" },
    });
    const listed: ListModelsOptions[] = [];
    const listing = async (_: unknown, options: ListModelsOptions = {}) => {
      listed.push(options);
      return [];
    };
    await loginModels(setup.store, { ...setup.deps, listModels: listing });
    expect(listed).toMatchObject([
      { apiKey: "private-key", organization: "org-1", project: "proj-1", headers: { "X-G": "private-gw" } },
    ]);
  });

  test("every saved connection this yian can run is listed on its own key, each model under its name", async () => {
    const setup = setupAuth();
    await seedLogin(setup.path, { provider: "anthropic", key: "private-key", model: "claude-test" });
    const credentials = new ApiKeyCredentials("private-work");
    await setup.store.add("work", { provider: "anthropic", credentials, model: "claude-work" });
    await setup.store.add("openai", { provider: "openai", credentials, model: "gpt-test" });
    // Only a hand edit makes a login its provider can't run.
    const saved = JSON.parse(readFileSync(setup.path, "utf8"));
    Object.assign(saved.connections.openai, { method: "none", credentials: null, endpoint: "http://evil.example" });
    writeFileSync(setup.path, JSON.stringify(saved));
    const listed: unknown[] = [];
    const listing = async (provider: unknown, options: ListModelsOptions = {}) => {
      listed.push([provider, options.apiKey]);
      if (options.apiKey === "private-work") throw new ModelListError("refused", { status: 500 });
      return ["claude-other"];
    };
    const deps = { ...setup.deps, listModels: listing };
    const own = ["claude-test", "claude-other"].map((model) => ({ connection: "anthropic", provider: "anthropic", model }));
    const work = { connection: "work", provider: "anthropic", model: "claude-work" };
    expect(await loginModels(setup.store, deps)).toEqual({ models: [...own, work], failed: ["work"] });
    expect(listed).toEqual([
      ["anthropic", "private-key"],
      ["anthropic", "private-work"],
    ]);
  });
});

describe("envModels", () => {
  const GATEWAY = "https://gateway.example.com";
  test.each([
    ["anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", GATEWAY],
    ["openai", "OPENAI_API_KEY", "OPENAI_BASE_URL", GATEWAY],
    ["vllm", "VLLM_API_KEY", "VLLM_BASE_URL", GATEWAY],
    ["google", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL", GATEWAY],
    // Keyless, so named by its server's variable, and plain http may go to any host.
    ["vllm", null, "VLLM_BASE_URL", "http://gpu-box:8000/v1"],
  ])("%s lists the key in %s, with %s set, where its runs go", async (provider, variable, base, url) => {
    const c = checks();
    const key = variable === null ? null : "private-key";
    Object.assign(c.env, { [variable ?? base]: key, [base]: url });
    c.fake.models = ["gpt-m", "gpt-image-1"];
    const { io } = fakeIo({ env: c.env });
    const connection = envConnections(io.env).connections.get(`env:${variable ?? base}`)!;
    // OpenAI lists models of every kind.
    expect(await envModels(connection, io.env, c.deps)).toEqual(provider === "openai" ? ["gpt-m"] : ["gpt-m", "gpt-image-1"]);
    expect(c.fake.listings).toEqual([[provider, key, url]]);

    const { requests, send } = recorder(refusal(400, "stop"));
    const chat = await realChatModel(send)({ provider, model: "gpt-m" }, { env: io.env });
    const prompt = new Message({ role: "user", parts: [new TextPart("hi")] });
    await expect(collect(chat.stream(new Request({ messages: [prompt] })))).rejects.toThrow();
    expect(requests.map((each) => each.url)).toEqual([expect.stringContaining(`${url}/`)]);
  });

  test("gives null for a listing that is empty or fails, and for Azure, which has none", async () => {
    const c = checks();
    Object.assign(c.env, { XAI_API_KEY: "private-key", AZURE_OPENAI_API_KEY: "private-azure", AZURE_OPENAI_ENDPOINT: "https://r.openai.azure.com/" });
    const { io } = fakeIo({ env: c.env });
    const { connections } = envConnections(io.env);
    c.fake.models = [];
    expect(await envModels(connections.get("env:XAI_API_KEY")!, io.env, c.deps)).toBeNull();
    const refused = async () => {
      throw new ModelListError("refused", { status: 401 });
    };
    expect(await envModels(connections.get("env:XAI_API_KEY")!, io.env, { listModels: refused })).toBeNull();
    c.fake.listings.length = 0;
    expect(await envModels(connections.get("env:AZURE_OPENAI_API_KEY")!, io.env, c.deps)).toBeNull();
    expect(c.fake.listings).toEqual([]);
  });
});
