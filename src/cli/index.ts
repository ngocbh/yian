/**
 * The `yian` command line: the command table and `main`, which routes the arguments to a command.
 *
 * `COMMANDS` holds one entry per command: its `spec`, plain data the parser and the help text read,
 * and a `load` that imports the handler's module on demand, so `yian --help` or a usage error loads
 * no command module. A two-word key (`skills check`) is a command in a group (`skills`).
 *
 * `COMMANDS` and `GROUPS` are exported for the docs test, which checks command lines against them.
 *
 * Before a command parses its arguments, `main` checks the `YIAN_<NAME>` defaults in the command's
 * environment.
 *
 * Run as the entry script, `yian run ... --json` runs in a child of this runtime whose fd 1 goes to
 * stderr and whose `stdout` writer is fd 3, so stdout holds only the document even when a CODE body
 * or a tool writes to fd 1 (Node and Bun have no `dup2` to point fd 1 at stderr in-process).
 */

import { type IOType, spawn, type StdioOptions } from "node:child_process";
import { createWriteStream, existsSync, writeSync } from "node:fs";
import type { Socket } from "node:net";
import { constants } from "node:os";

import { DefaultsError, type Env, read, withEnv } from "../defaults.ts";
import { REFRESH_LIMIT_MS, watchRefreshes } from "../llm_clients/auth/refreshes.ts";
import { compiled, onPipeEnd, VERSION, withWarnings } from "../platform.ts";
import { showForTerminal } from "./sanitize.ts";
import {
  type CliIo,
  type CommandSpec,
  abortOnSignal,
  checkPath,
  ExtraArguments,
  flush,
  forTerminal,
  helpText,
  HIDDEN_EXTRA,
  holdForRefresh,
  HostStop,
  mayBeKey,
  type OptionSpec,
  type ParsedArgs,
  type ParsedCommand,
  parseCommand,
  type PositionalSpec,
  printJson,
  processIo,
  relay,
  STOP_SIGNALS,
  streamWriter,
  UsageError,
  usageError,
} from "./utils.ts";

/** A command's handler: it takes the parsed command line and returns the exit code. */
type Handler = (command: ParsedArgs, io: CliIo) => Promise<number>;

/** A command: its spec, and a loader importing its handler. */
interface Command {
  spec: CommandSpec;
  load: () => Promise<Handler>;
}

const JSON_HELP = "Print one yian.cli.v1 JSON document on stdout.";
const JSON_OPTION: OptionSpec = { name: "json", type: "boolean", help: JSON_HELP };
const AUTH_FILE_OPTION: OptionSpec = {
  name: "auth-file",
  type: "string",
  help: "Auth file to use instead of $YIAN_AUTH_FILE or ~/.config/yian/auth.json.",
};

/** `yian memory`'s two ways to name a memory: `FLOW NAME`, an input's default, or `--at PATH`. */
const MEMORY_FLOW: PositionalSpec = {
  name: "flow",
  help: "A flow file; with NAME, that input's default memory.",
  optional: true,
  path: { exists: true, dir: false, readable: true },
};
const MEMORY_NAME: PositionalSpec = { name: "name", help: "A memory input of FLOW.", optional: true };
const MEMORY_AT: OptionSpec = {
  name: "at",
  type: "string",
  metavar: "PATH",
  help: "The memory's folder or .db store, instead of FLOW NAME.",
};

const MEMORY_YES: OptionSpec = { name: "yes", type: "boolean", help: "Don't ask first." };

/** `--fill-id` on a memory command: the id a filled flow ran under, for its default memory. */
const MEMORY_FILL_ID: OptionSpec = {
  name: "fill-id",
  type: "string",
  metavar: "ID",
  help: "The id a filled flow ran under (yian run --fill-id), for its default memory.",
};

/**
 * The positionals of a `yian memory` command with an argument of its own after the memory:
 * `FLOW NAME <last>`, or with `--at` `<last>` alone. All are optional, as the parser fills them in
 * order; the command reads them as one list. The command checks FLOW, which may be `<last>`.
 */
function memoryThen(last: { name: string; help: string }): PositionalSpec[] {
  const { path: _, ...flow } = MEMORY_FLOW;
  return [flow, MEMORY_NAME, { ...last, optional: true }];
}

/**
 * Check the FLOW of `yian run` and `yian chat`, which the parser leaves to them: the parser would show a word
 * that isn't there, and beside a flag that names a connection (`named`) it may be a key that a space split off,
 * as may any that may be a key of `env` (`mayBeSecret`).
 *
 * @throws {UsageError} `flow` isn't a file that can be read.
 */
async function checkFlowFile(flow: string | undefined, named: boolean, env: Env): Promise<void> {
  if (flow === undefined) return;
  if (!existsSync(flow) && (named || (await mayBeSecret([flow], env)))) {
    throw new UsageError("Invalid value for 'FLOW': there is no such file; a key is never read from the command line");
  }
  checkPath("'FLOW'", flow, { exists: true, dir: false, readable: true });
}

/** The fill flags `yian run` and `yian check` take. */
const FILL_OPTIONS: readonly OptionSpec[] = [
  {
    name: "fill",
    type: "string",
    multiple: true,
    metavar: "K=V",
    help: "Fill a flow template's hole with text, taken as given (repeatable).",
  },
  {
    name: "fill-file",
    type: "string",
    path: { exists: true, dir: false, readable: true },
    help: "A YAML file of fills for a flow template's holes.",
  },
  {
    name: "fill-id",
    type: "string",
    metavar: "ID",
    help: "The filled flow's id, for its default memory; needs a fill.",
  },
];

/** The commands by name, in the order the root help lists them. */
export const COMMANDS: Readonly<Record<string, Command>> = {
  run: {
    spec: {
      name: "run",
      summary: "Start or recover a durable flow run and print its terminal output.",
      positionals: [
        {
          name: "flow",
          help: "Path to a flow .yaml; left out with --resume, which runs the flow the log recorded",
          optional: true,
        },
      ],
      hidesExtra: ["connection", "rebind"],
      options: [
        { name: "input", short: "i", type: "string", multiple: true, help: "An input as k=v (repeatable)." },
        {
          name: "inputs",
          type: "string",
          path: { exists: true, dir: false, readable: true },
          help: "A JSON file of inputs.",
        },
        ...FILL_OPTIONS,
        {
          name: "inbox",
          type: "string",
          help:
            "The Inbox(str) or Inbox(Message) input to send typed lines to, when the flow has " +
            "several (on a terminal).",
        },
        {
          name: "log",
          type: "string",
          path: { dir: false },
          help: "Create a fresh durable run log at PATH instead of the default location.",
        },
        {
          name: "resume",
          type: "string",
          path: { exists: true, dir: false, readable: true, writable: true },
          help:
            "Recover the run recorded at PATH with the flow it recorded; FLOW and fresh input, " +
            "--fill/--fill-file, connection/provider/model, and log flags are forbidden.",
        },
        {
          name: "rebind",
          type: "string",
          multiple: true,
          metavar: "NAME=CONNECTION",
          help:
            "With --resume, the connection that NAME, the one the run asks for, stands for from now on " +
            "(repeatable).",
        },
        { name: "quiet", short: "q", type: "boolean", help: "Suppress per-node progress." },
        { name: "verbose", short: "v", type: "boolean", help: "Also print each node's output as it finishes." },
        {
          name: "num-workers",
          short: "w",
          type: "int",
          min: 0,
          help:
            "Worker pool size. Omitted means 8 for a fresh run and preserves the recorded value on " +
            "resume. Use 0 for serial execution.",
        },
        {
          name: "connection",
          type: "string",
          metavar: "NAME",
          help:
            "The connection of agents that set no connection or provider: a saved one's name, or env: and the " +
            "name of a key variable (cascade).",
        },
        {
          name: "provider",
          type: "string",
          help: "Override the LLM provider for agents that set none (cascade).",
        },
        { name: "model", type: "string", help: "Override the LLM model for agents that set none (cascade)." },
        {
          name: "engine-trace",
          type: "boolean",
          help:
            "On a compile, run-log, or runtime node failure, also print the engine traceback; by " +
            "default only the concise or located error is shown.",
        },
        {
          name: "mcp-config",
          type: "string",
          multiple: true,
          path: { exists: true, dir: false, readable: true },
          metavar: "FILE",
          help:
            "Read MCP servers from FILE (mcpServers JSON; repeatable). ~/.yian/mcp.json is read " +
            "first when it exists.",
        },
        {
          name: "memory",
          type: "string",
          multiple: true,
          metavar: "NAME=PATH",
          help: "Bind memory input NAME to the folder or .db store PATH (repeatable); inputs given one path share it.",
        },
        {
          name: "embedding",
          type: "string",
          metavar: "PROVIDER/MODEL",
          help: "The embedding model a new VectorDB memory is made with; `yian config embedding`'s when absent.",
        },
        {
          name: "json",
          type: "boolean",
          help: "Print one yian.cli.v1 JSON document on stdout: the run's result, or the error that stopped it.",
        },
      ],
    },
    load: async () => {
      const { runOrChat } = await import("./inbox_chat.ts");
      return async ({ args, options: o }, io) => {
        const flow = args["flow"] as string | undefined;
        // Beside --resume it is refused, whatever it is.
        if (o["resume"] === undefined) {
          await checkFlowFile(flow, o["connection"] !== undefined || (o["rebind"] as string[]).length > 0, io.env);
        }
        return runOrChat(
          flow,
          {
            inbox: o["inbox"] as string | undefined,
            inputValues: o["input"] as string[],
            inputs: o["inputs"] as string | undefined,
            log: o["log"] as string | undefined,
            resume: o["resume"] as string | undefined,
            rebind: o["rebind"] as string[],
            quiet: o["quiet"] === true,
            verbose: o["verbose"] === true,
            numWorkers: o["num-workers"] as number | undefined,
            connection: o["connection"] as string | undefined,
            provider: o["provider"] as string | undefined,
            model: o["model"] as string | undefined,
            engineTrace: o["engine-trace"] === true,
            mcpConfig: o["mcp-config"] as string[],
            memory: o["memory"] as string[],
            embedding: o["embedding"] as string | undefined,
            json: o["json"] === true,
            fill: o["fill"] as string[],
            fillFile: o["fill-file"] as string | undefined,
            fillId: o["fill-id"] as string | undefined,
          },
          io,
        );
      };
    },
  },
  chat: {
    spec: {
      name: "chat",
      summary:
        "Chat with Yian, yian's assistant: it runs, writes, edits and improves the flows in this " +
        "folder with you. With FLOW, the chat is about that flow.",
      positionals: [
        {
          name: "flow",
          help: "A flow .yaml you want help with; the assistant reads and checks it first",
          optional: true,
        },
      ],
      hidesExtra: ["connection"],
      options: [
        {
          name: "log",
          type: "string",
          path: { dir: false },
          help: "Create the chat's run log at PATH instead of the default location.",
        },
        {
          name: "connection",
          type: "string",
          metavar: "NAME",
          help:
            "Connection for the assistant and the flows it runs: a saved one's name, or env: and the name of a key " +
            "variable (cascade).",
        },
        { name: "provider", type: "string", help: "Provider for the assistant and the flows it runs (cascade)." },
        { name: "model", type: "string", help: "Model for the assistant and the flows it runs (cascade)." },
        { name: "resume", type: "boolean", help: "Pick an earlier chat here to go on from." },
        { name: "continue", type: "boolean", help: "Go on from the latest chat in this folder." },
        { name: "engine-trace", type: "boolean", help: "On a failure, also print the engine traceback." },
      ],
    },
    load: async () => {
      const { chat } = await import("./chat.ts");
      return async ({ args, options: o }, io) => {
        const flow = args["flow"] as string | undefined;
        await checkFlowFile(flow, o["connection"] !== undefined, io.env);
        return chat(
          flow,
          {
            log: o["log"] as string | undefined,
            connection: o["connection"] as string | undefined,
            provider: o["provider"] as string | undefined,
            model: o["model"] as string | undefined,
            resume: o["resume"] === true,
            continue: o["continue"] === true,
            engineTrace: o["engine-trace"] === true,
          },
          io,
        );
      };
    },
  },
  "connection add": {
    spec: {
      name: "connection add",
      summary: "Sign in to a provider and save the login as a named connection.",
      positionals: [{ name: "name", help: "The connection's name: lowercase letters, digits and hyphens." }],
      hidesExtra: true,
      options: [
        { name: "provider", type: "string", help: "Provider to sign in to; defaults to NAME when it is one." },
        {
          name: "method",
          type: "string",
          help: "api_key, subscription (openai) or none (ollama and vllm); prompts when openai needs one.",
        },
        { name: "login", type: "string", help: "Subscription sign-in: browser or device (for SSH)." },
        {
          name: "model",
          type: "string",
          help: "Default model (azure: the deployment name); prompts when omitted.",
        },
        {
          name: "endpoint",
          type: "string",
          help: "URL its calls go to; defaults to the provider's base-URL variable, else its own endpoint.",
        },
        { name: "organization", type: "string", help: "OpenAI API key only: organization id sent with each request." },
        { name: "project", type: "string", help: "OpenAI API key only: project id sent with each request." },
        {
          name: "api-version",
          type: "string",
          help: "Azure only: the API version its calls send; defaults to OPENAI_API_VERSION, else prompts.",
        },
        {
          name: "header",
          type: "string",
          multiple: true,
          help:
            "Extra request header, such as a gateway token, saved with the key; repeatable. " +
            "NAME=VARIABLE reads the value from that environment variable, NAME alone from a hidden prompt.",
        },
        {
          name: "api-key-env",
          type: "string",
          help: "Environment variable holding the API key; defaults to the provider's own, else a hidden prompt.",
        },
        { name: "default", type: "boolean", help: "Make it the default connection, and its provider's." },
        AUTH_FILE_OPTION,
        {
          name: "json",
          type: "boolean",
          help: "Print yian.cli.v1 JSON on stdout: one document, or JSON lines with --login device.",
        },
      ],
    },
    load: async () => {
      const { connectionAdd } = await import("./connection.ts");
      return connectionAdd;
    },
  },
  "connection list": {
    spec: {
      name: "connection list",
      summary: "List the saved connections and the ones the environment's keys make, with the defaults marked.",
      positionals: [],
      hidesExtra: true,
      options: [AUTH_FILE_OPTION, JSON_OPTION],
    },
    load: async () => {
      const { connectionList } = await import("./connection.ts");
      return connectionList;
    },
  },
  "connection check": {
    spec: {
      name: "connection check",
      summary: "Check that a saved connection works: its endpoint lists its model, or the model answers a short prompt.",
      positionals: [{ name: "name", help: "The connection to check." }],
      hidesExtra: true,
      options: [
        { name: "model", type: "string", help: "Model to check. Default: the connection's." },
        {
          name: "api-version",
          type: "string",
          help: "Azure only: the API version to check with, which is saved nowhere. Default: the connection's.",
        },
        AUTH_FILE_OPTION,
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { connectionCheck } = await import("./connection.ts");
      return connectionCheck;
    },
  },
  "connection remove": {
    spec: {
      name: "connection remove",
      summary: "Remove a saved connection, or the whole store.",
      positionals: [{ name: "name", help: "The connection to remove.", optional: true }],
      hidesExtra: true,
      options: [
        {
          name: "all",
          type: "boolean",
          help: "Remove the whole store file, every connection in it, even one that can't be read.",
        },
        AUTH_FILE_OPTION,
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { connectionRemove } = await import("./connection.ts");
      return connectionRemove;
    },
  },
  "connection default": {
    spec: {
      name: "connection default",
      summary: "Make a saved connection the default, and its provider's.",
      positionals: [{ name: "name", help: "The connection to make the default." }],
      hidesExtra: true,
      options: [
        { name: "provider-only", type: "boolean", help: "Make it only its provider's default." },
        AUTH_FILE_OPTION,
      ],
    },
    load: async () => {
      const { connectionDefault } = await import("./connection.ts");
      return connectionDefault;
    },
  },
  "connection rename": {
    spec: {
      name: "connection rename",
      summary: "Rename a saved connection. It keeps its id, so a run that uses it can go on.",
      positionals: [
        { name: "from", help: "The connection to rename." },
        { name: "to", help: "Its new name: lowercase letters, digits and hyphens." },
      ],
      hidesExtra: true,
      options: [AUTH_FILE_OPTION],
    },
    load: async () => {
      const { connectionRename } = await import("./connection.ts");
      return connectionRename;
    },
  },
  check: {
    spec: {
      name: "check",
      summary:
        "Load each flow without running it and report whether it loads; a flow template is reported " +
        "with its holes, without loading it.",
      // No path check: a missing flow is a `compose.load` result, not a usage error.
      positionals: [{ name: "flows", help: "Paths to flow .yaml files.", variadic: true }],
      options: [
        JSON_OPTION,
        {
          name: "root",
          type: "string",
          path: { exists: true, dir: true },
          help: "Load each flow, its uses: children and its CODE files only from inside this directory.",
        },
        ...FILL_OPTIONS,
      ],
    },
    load: async () => {
      const { check } = await import("./run.ts");
      return ({ args, options: o }, io) =>
        check(
          args["flows"] as string[],
          {
            root: o["root"] as string | undefined,
            json: o["json"] === true,
            fill: o["fill"] as string[],
            fillFile: o["fill-file"] as string | undefined,
            fillId: o["fill-id"] as string | undefined,
          },
          io,
        );
    },
  },
  status: {
    spec: {
      name: "status",
      summary: "Report the run recorded in a run log, or list the runs in ~/.yian/runs.",
      positionals: [
        {
          name: "log",
          help: "Path to a run log, such as ~/.yian/runs/<run_id>/log.jsonl; left out, list the runs in ~/.yian/runs",
          optional: true,
          path: { exists: true, dir: false },
        },
      ],
      options: [JSON_OPTION],
    },
    load: async () => {
      const { status } = await import("./run.ts");
      return ({ args, options }, io) =>
        status(args["log"] as string | undefined, { json: options["json"] === true }, io);
    },
  },
  providers: {
    spec: {
      name: "providers",
      summary: "List the supported providers, the login kinds each takes, and its API-key variable.",
      positionals: [],
      options: [JSON_OPTION],
    },
    load: async () => {
      const { providers } = await import("./connection.ts");
      return providers;
    },
  },
  models: {
    spec: {
      name: "models",
      summary: "List the models a saved connection or a provider's key is offered.",
      positionals: [],
      hidesExtra: true,
      options: [
        { name: "connection", type: "string", metavar: "NAME", help: "Saved connection whose models are listed." },
        { name: "provider", type: "string", help: "Provider whose host is listed, with the key on stdin." },
        { name: "base-url", type: "string", help: "Host to list instead of the provider's own; --provider only." },
        { name: "timeout", type: "float", metavar: "FLOAT", help: "Seconds for the whole listing." },
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { models } = await import("./connection.ts");
      return models;
    },
  },
  "config check": {
    spec: {
      name: "config check",
      summary: "Check the host llm_config layer given as a JSON object on stdin.",
      positionals: [],
      options: [JSON_OPTION],
    },
    load: async () => {
      const { configCheck } = await import("./connection.ts");
      return configCheck;
    },
  },
  "config embedding": {
    spec: {
      name: "config embedding",
      summary: "Save the embedding model a new VectorDB memory is made with when --embedding is absent.",
      positionals: [
        {
          name: "model",
          help: "The model as provider/model, such as openai/text-embedding-3-small; without it, show the default.",
          optional: true,
        },
      ],
      options: [],
    },
    load: async () => {
      const { configEmbedding } = await import("./connection.ts");
      return configEmbedding;
    },
  },
  "memory list": {
    spec: {
      name: "memory list",
      summary: "List the memories under ~/.yian/memory: each one's identity, type and folder or store.",
      positionals: [],
      options: [JSON_OPTION],
    },
    load: async () => {
      const { memoryList } = await import("./memory_cmd.ts");
      return memoryList;
    },
  },
  "memory show": {
    spec: {
      name: "memory show",
      summary: "Show a memory: where it is, its counts and the recall a prompt shows each run.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [
        MEMORY_AT,
        MEMORY_FILL_ID,
        { name: "all", type: "boolean", help: "Also print every file, or a store's every item." },
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { memoryShow } = await import("./memory_cmd.ts");
      return memoryShow;
    },
  },
  "memory history": {
    spec: {
      name: "memory history",
      summary: "List a memory's changes, newest first, with who made each.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [
        MEMORY_AT,
        MEMORY_FILL_ID,
        { name: "limit", type: "int", min: 0, help: "The most changes to list (20)." },
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { memoryHistory } = await import("./memory_cmd.ts");
      return memoryHistory;
    },
  },
  "memory undo": {
    spec: {
      name: "memory undo",
      summary: "Undo one change to a memory: FLOW NAME CHANGE, or --at PATH CHANGE.",
      positionals: memoryThen({ name: "change", help: "The change's id, as history lists it." }),
      options: [MEMORY_AT, MEMORY_FILL_ID, JSON_OPTION],
    },
    load: async () => {
      const { memoryUndo } = await import("./memory_cmd.ts");
      return memoryUndo;
    },
  },
  "memory edit": {
    spec: {
      name: "memory edit",
      summary: "Edit a file of a memory in $EDITOR, or add, change or delete a store's item.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [
        MEMORY_AT,
        MEMORY_FILL_ID,
        { name: "file", type: "string", metavar: "FILE", help: "The file to edit (the memory's index by default)." },
        { name: "add", type: "string", metavar: "TEXT", help: "VectorDBMemory: add an item holding TEXT." },
        { name: "id", type: "int", min: 1, metavar: "N", help: "VectorDBMemory: the item whose text --text replaces." },
        { name: "text", type: "string", metavar: "TEXT", help: "VectorDBMemory: item N's new text." },
        {
          name: "fields",
          type: "string",
          metavar: "JSON",
          help: "VectorDBMemory: the fields, a JSON object, of the item --add adds or --id changes.",
        },
        { name: "delete", type: "int", min: 1, metavar: "N", help: "VectorDBMemory: delete item N, after asking." },
        {
          name: "if-version",
          type: "int",
          min: 1,
          metavar: "V",
          help: "VectorDBMemory: change or delete item N only while its version is V, as show gave it.",
        },
        MEMORY_YES,
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { memoryEdit } = await import("./memory_cmd.ts");
      return memoryEdit;
    },
  },
  "memory erase": {
    spec: {
      name: "memory erase",
      summary: "Erase a file, text in it, or an item from a memory and its history.",
      positionals: memoryThen({ name: "target", help: "The file to erase from, or a VectorDBMemory's item id." }),
      options: [
        MEMORY_AT,
        MEMORY_FILL_ID,
        { name: "text", type: "string", help: "Erase only this text from the file." },
        MEMORY_YES,
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { memoryErase } = await import("./memory_cmd.ts");
      return memoryErase;
    },
  },
  "memory reset": {
    spec: {
      name: "memory reset",
      summary: "Empty a memory, keeping its identity.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [MEMORY_AT, MEMORY_FILL_ID, MEMORY_YES, JSON_OPTION],
    },
    load: async () => {
      const { memoryReset } = await import("./memory_cmd.ts");
      return memoryReset;
    },
  },
  "memory reembed": {
    spec: {
      name: "memory reembed",
      summary: "Embed every item of a VectorDB store again with another model.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [
        MEMORY_AT,
        MEMORY_FILL_ID,
        { name: "embedding", type: "string", metavar: "PROVIDER/MODEL", help: "The model to embed with." },
        JSON_OPTION,
      ],
    },
    load: async () => {
      const { memoryReembed } = await import("./memory_cmd.ts");
      return memoryReembed;
    },
  },
  "memory compact": {
    spec: {
      name: "memory compact",
      summary: "Rebuild a VectorDB store's file, giving back the space deleted items took.",
      positionals: [MEMORY_FLOW, MEMORY_NAME],
      options: [MEMORY_AT, MEMORY_FILL_ID, JSON_OPTION],
    },
    load: async () => {
      const { memoryCompact } = await import("./memory_cmd.ts");
      return memoryCompact;
    },
  },
  "skills check": {
    spec: {
      name: "skills check",
      summary: "Load each skill directory and report whether it holds a valid SKILL.md.",
      positionals: [{ name: "dirs", help: "Paths to skill directories.", variadic: true }],
      options: [JSON_OPTION],
    },
    load: async () => {
      const { skillsCheck } = await import("./run.ts");
      return ({ args, options }, io) => skillsCheck(args["dirs"] as string[], { json: options["json"] === true }, io);
    },
  },
};

/** The groups by name, each with its one-line summary. */
export const GROUPS: Readonly<Record<string, string>> = {
  config: "Check an llm_config layer, or set the default embedding model.",
  connection: "Add, list, check, rename, choose the default among, or remove named provider logins.",
  memory: "List the memories flows keep, and show or change one.",
  skills: "Check skill directories.",
};

const APP_HELP = "Yian - The Agent Composer. Run agent flows from the command line.";
const HELP_HELP = "Show this message and exit.";
const LICENSES_HELP = "Show the licenses of yian and of what its binaries bundle, and exit.";
const VERSION_HELP = "Show the version and exit.";

/** Return the `Usage:` line of the root (`group` undefined) or of `group`. */
function groupUsage(group?: string): string {
  return `Usage: yian ${group === undefined ? "" : `${group} `}[OPTIONS] COMMAND [ARGS]...`;
}

/**
 * Return the help text of the root (`group` undefined) or of `group`: usage, summary, options and
 * commands.
 */
function groupHelp(group?: string): string {
  const prefix = group === undefined ? "" : `${group} `;
  const rows = new Map<string, string>();
  for (const [key, { spec }] of Object.entries(COMMANDS)) {
    if (!key.startsWith(prefix)) continue;
    const [word, sub] = key.slice(prefix.length).split(" ") as [string, string?];
    if (!rows.has(word)) rows.set(word, sub === undefined ? spec.summary : GROUPS[word]!);
  }
  const width = Math.max(...[...rows.keys()].map((word) => word.length));
  const commands = [...rows].map(([word, summary]) => `  ${word.padEnd(width)}  ${summary}`).join("\n");
  const summary = group === undefined ? APP_HELP : GROUPS[group];
  // Only the root takes `--licenses` and `--version`.
  const options =
    group === undefined
      ? `  --licenses  ${LICENSES_HELP}\n  --version   ${VERSION_HELP}\n  --help      ${HELP_HELP}`
      : `  --help  ${HELP_HELP}`;
  return `${groupUsage(group)}\n\n  ${summary}\n\nOptions:\n${options}\n\nCommands:\n${commands}\n`;
}

/**
 * Run the `yian` command line `argv` (the arguments after `yian`) and return its exit code.
 *
 * No arguments print the root help and return 2, `--help` prints it and returns 0, and
 * `--licenses` prints `LICENSES` and `--version` the version, each returning 0. The command name is
 * resolved first (an unknown one is a usage error, 2), then the `YIAN_<NAME>` defaults in `io.env`
 * are checked (a bad value is reported on stderr, and as a `defaults.invalid` document when `argv`
 * holds `--json`, 1); the command runs under them. A group without its command prints the group's
 * help and returns 2. `auth`, which `connection` replaced, says so and returns 2, with `--json` in a
 * document too. A command line its spec refuses, or a `UsageError` from the handler, prints
 * the usage and the error and returns 2; any other error is a crash: it prints its stack and
 * returns 70, with no document. A warning yian raises while the command runs prints as a
 * `warning: <message>` line on stderr.
 */
export async function main(argv: readonly string[], io: CliIo = processIo()): Promise<number> {
  const [first, ...rest] = argv;
  if (first === undefined || first === "--help") {
    await io.stdout.write(groupHelp());
    return first === undefined ? 2 : 0;
  }
  if (first === "--version") {
    await io.stdout.write(`${VERSION}\n`);
    return 0;
  }
  if (first === "--licenses") {
    // Imported here only: the text is long, and no other command needs it.
    const { LICENSES } = await import("./licenses.ts");
    await io.stdout.write(LICENSES);
    return 0;
  }
  const fail = async (group: string | undefined, message: string) => {
    const name = group === undefined ? "yian" : `yian ${group}`;
    // The message quotes what was typed.
    const shown = showForTerminal(message, io.stderr);
    await io.stderr.write(`${groupUsage(group)}\nTry '${name} --help' for help.\n\nError: ${shown}\n`);
    return 2;
  };
  if (first.startsWith("-")) return fail(undefined, `No such option: ${first}`);
  if (first === "auth") {
    // Its arguments, which may hold a key, are neither read nor shown.
    const message = "`yian auth` was replaced by `yian connection add`";
    await io.stderr.write(`${message}\n`);
    if (rest.includes("--json")) await printJson({ error: { code: "connection.failed", message } }, io.stdout);
    return 2;
  }
  const inGroup = Object.hasOwn(GROUPS, first);
  if (!inGroup && !Object.hasOwn(COMMANDS, first)) return fail(undefined, `No such command '${first}'.`);

  try {
    read(io.env);
  } catch (error) {
    if (!(error instanceof DefaultsError)) throw error;
    await io.stderr.write(`${error.message}\n`);
    // The defaults come before any command parses its options, so `--json` is looked for in the
    // raw arguments; a `--json` after `--` matches too.
    if (argv.includes("--json")) {
      await printJson({ error: { code: "defaults.invalid", message: error.message } }, io.stdout);
    }
    return 1;
  }

  let key = first;
  let args = rest;
  if (inGroup) {
    const [sub, ...subRest] = rest;
    if (sub === undefined || sub === "--help") {
      await io.stdout.write(groupHelp(first));
      return sub === undefined ? 2 : 0;
    }
    // Not what follows a `=`, as a command's options are refused.
    if (sub.startsWith("-")) return fail(first, `No such option: ${sub.split("=", 1)[0]}`);
    key = `${first} ${sub}`;
    if (!Object.hasOwn(COMMANDS, key)) {
      // As `hidesExtra` says of these commands, it may be a pasted key.
      return fail(first, first === "connection" ? "No such command." : `No such command '${sub}'.`);
    }
    args = subRest;
  }

  const { spec, load } = COMMANDS[key]!;
  try {
    const parsed = await parse(spec, args, io.env);
    if (parsed.help) {
      await io.stdout.write(helpText(spec));
      return 0;
    }
    const handler = await load();
    // The CLI is the host, so yian's warnings print as its own lines; a library host keeps
    // `process.emitWarning`. The defaults in effect are `io.env`'s, checked above.
    return await withEnv(io.env, () =>
      withWarnings(
        (message) => void io.stderr.write(`warning: ${forTerminal(message, io.stderr)}\n`).catch(() => {}),
        () => handler(parsed, io),
      ),
    );
  } catch (error) {
    if (error instanceof UsageError) {
      // A usage error can quote what it was given, or a memory's identity: only text reaches a terminal.
      await io.stderr.write(forTerminal(usageError(spec, error), io.stderr));
      return 2;
    }
    await io.stderr.write(`${forTerminal((error instanceof Error && error.stack) || String(error), io.stderr)}\n`);
    // EX_SOFTWARE from sysexits.h: apart from 1, a reported problem, whose --json document is out.
    return 70;
  }
}

/**
 * Parse `args` for `spec`. An error shows no argument that may be a key of `env`: one `mayBeKey` finds, and an
 * extra one that `mayBeSecret` finds.
 */
async function parse(spec: CommandSpec, args: readonly string[], env: Env): Promise<ParsedCommand> {
  try {
    return parseCommand(spec, args, (text) => mayBeKey(text, env));
  } catch (error) {
    if (error instanceof ExtraArguments && (await mayBeSecret(error.shown, env))) throw new UsageError(HIDDEN_EXTRA);
    throw error;
  }
}

/**
 * Whether one of `texts` may be a key of `env` (`mayBeKey`), or is or holds a key or a header value of the saved
 * logins, which are read only here; logins that can't be read may hold any.
 */
async function mayBeSecret(texts: readonly string[], env: Env): Promise<boolean> {
  if (texts.some((each) => mayBeKey(each, env))) return true;
  const { AuthError, ConnectionStore } = await import("../llm_clients/auth/index.ts");
  try {
    const store = new ConnectionStore(null, { env });
    return texts.some((each) => store.showsKey(each));
  } catch (error) {
    if (!(error instanceof AuthError)) throw error;
    return true;
  }
}

/**
 * The internal first argument the entry re-runs itself with for `run --json`: the child it marks
 * writes the document on fd 3. Users never pass it, and `main` never sees it.
 */
const JSON_CHILD = "--yian-json-child";

/**
 * Return the arguments the entry re-runs itself with to run `args` as the `run --json` child. A
 * compiled binary (`binary`) is its own runtime and script: its `argv[1]` is a file inside it and
 * its `execArgv` only `BUN_OPTIONS`, which the inherited environment passes on, so it gets the
 * marker and `args` only.
 */
export function childCommand(args: readonly string[], binary: boolean): string[] {
  if (binary) return [JSON_CHILD, ...args];
  return [...process.execArgv, process.argv[1]!, JSON_CHILD, ...args];
}

/** Whether `args` is a `run` command with `--json` before any `--`. */
function isRunJson(args: readonly string[]): boolean {
  const end = args.indexOf("--");
  return args[0] === "run" && args.slice(0, end === -1 ? undefined : end).includes("--json");
}

/**
 * Exported for tests. The `run --json` child's descriptors: its fd 3 and fd 4 are pipes, and one that FLOW or
 * `--inputs` names in `args`, as the shell does for `<(command)`, keeps its number. Bun passes a child no
 * descriptor it isn't told of.
 */
export function childStdio(args: readonly string[]): StdioOptions {
  const stdio: (IOType | number)[] = ["inherit", 2, "inherit", "pipe", "pipe"];
  const valued = COMMANDS["run"]!.spec.options.filter((option) => option.type !== "boolean" && option.name !== "inputs");
  for (const [i, arg] of args.entries()) {
    const fd = Number(/^(?:--inputs=)?\/dev\/fd\/(\d+)$/.exec(arg)?.[1] ?? 0);
    if (fd <= LIFELINE_FD || !existsSync(`/dev/fd/${fd}`)) continue;
    // The value of another option, such as `--log`.
    if (valued.some(({ name, short }) => [`--${name}`, `-${short}`].includes(args[i - 1]!))) continue;
    while (stdio.length <= fd) stdio.push("ignore");
    stdio[fd] = fd;
  }
  return stdio;
}

/**
 * Run `args` in a child of this runtime marked `JSON_CHILD`, whose fd 1 is this process's fd 2,
 * copy its fd 3 to stdout, and exit as it did. The child's fd 4 is a pipe this process holds open
 * and never writes to, so its end tells the child this process died without forwarding a stop; the
 * child writes `REFRESHING` to it as it sends a token's refresh, and `SAVED` once the new token is saved.
 *
 * The first SIGINT, SIGTERM or SIGHUP is forwarded as SIGUSR2 (except on Windows), a signal no
 * terminal sends, so a group Ctrl-C (which the child gets too) and the forwarded stop are one
 * stop; the second kills the child and exits 130, once the child has saved a token's refresh it has
 * out, as it says on its fd 4. A child that died by SIGUSR2, before its listener was on, exits 130.
 * When the child can't start, or stdout fails other than by a closed pipe (once the child has ended),
 * it prints the error and exits 1.
 */
async function runJsonParent(args: readonly string[]): Promise<never> {
  const io = processIo();
  let stops = 0;
  let refreshing = false;
  let waiting: ReturnType<typeof setTimeout> | undefined;
  // The wait for the refresh out to be saved, from the last that went out.
  const wait = () => {
    clearTimeout(waiting);
    waiting = setTimeout(end, REFRESH_MS);
  };
  // A run whose synchronous tool blocks its loop never takes the forwarded stop.
  const end = () => {
    child.kill("SIGKILL");
    process.exit(130);
  };
  // Listeners run from the event loop, after the synchronous `spawn` below has set `child`.
  const onStop = () => {
    stops += 1;
    if (stops === 1) {
      // Windows has no SIGUSR2 (`kill` throws `ERR_UNKNOWN_SIGNAL`); there the console's Ctrl-C
      // reaches the child itself, which takes SIGINT, and a second stop still kills it.
      if (process.platform !== "win32") child.kill("SIGUSR2");
      return;
    }
    if (stops > 2) return;
    // A turn later, once what the child wrote before this signal is read.
    setTimeout(() => (refreshing ? wait() : end()), 0);
  };
  const signals = ["SIGINT", "SIGTERM", "SIGHUP"] as const;
  // On before the spawn, so a stop during it isn't the default action; it reaches the child after.
  for (const name of signals) process.on(name, onStop);
  const command = childCommand(args, compiled);
  const child = spawn(process.execPath, command, { stdio: childStdio(args) });
  const lifeline = child.stdio[LIFELINE_FD] as Socket | null;
  // A process the run started may hold the lifeline's other end; the child's exit is its end.
  child.once("exit", () => lifeline?.destroy());
  lifeline?.on("data", (bytes) => {
    refreshing = bytes.at(-1) === REFRESHING;
    if (stops > 1 && refreshing) wait();
    else if (stops > 1) end();
  });
  // A child killed as it writes resets it; the child's exit is what counts.
  lifeline?.on("error", () => {});
  child.on("error", (error) => {
    // Once started, only a failed `kill` errors, and the run goes on.
    if (child.pid !== undefined) return;
    // Synchronous, so it exits before the `close` that can follow a failed start.
    writeSync(2, `Error: cannot start the run: ${error.message}\n`);
    process.exit(1);
  });
  const closed = new Promise<[number | null, NodeJS.Signals | null]>((resolve) => {
    child.on("close", (code, signal) => resolve([code, signal]));
  });
  // Ending the relay early destroys the pipe, so the child's later writes end quietly too.
  const relayed = relay(child.stdio[3] as NodeJS.ReadableStream, io.stdout).then(
    () => undefined,
    (error: unknown) => error,
  );
  const [[code, signal], failed] = await Promise.all([closed, relayed]);
  if (failed !== undefined) {
    const reason = failed instanceof Error ? failed.message : String(failed);
    await io.stderr.write(`Error: cannot write to stdout: ${reason}\n`);
    await flush(io);
    process.exit(1);
  }
  if (code !== null) process.exit(code);
  // After a second stop, it is the child that took it first.
  if (signal === "SIGUSR2" || stops > 1) process.exit(130);
  for (const name of signals) process.off(name, onStop);
  process.kill(process.pid, signal!);
  // Reached only when the signal doesn't end this process.
  process.exit(128 + constants.signals[signal!]);
}

/** The `run --json` child's descriptor whose end means the parent died, and where it says it refreshes a token. */
const LIFELINE_FD = 4;
/** What the child writes there as a token's refresh goes out, and once no new token is unsaved. */
const REFRESHING = 1;
const SAVED = 0;
/**
 * How long a second stop waits for the child's refresh, from the last that went out: its answer, then the save's
 * wait for the store's lock, and 5 s more. One that starts as another is saved, as no run does, may be lost: the parent ends the child at `SAVED`.
 */
const REFRESH_MS = REFRESH_LIMIT_MS + 5_000;
/** How long the child of a dead parent waits for its run to stop before it exits anyway. */
const ORPHAN_EXIT_MS = 5000;

/**
 * Run `args` as the `run --json` child: `main` with `stdout` writing to fd 3, and `CliIo.stop`
 * aborted with a `HostStop("SIGINT")` by the SIGUSR2 the parent forwards, or by the end of fd 4
 * when the parent died without forwarding one (SIGKILL, say). Then, as a second signal would, a
 * run that hasn't stopped within `ORPHAN_EXIT_MS` is ended by exiting, after a token's refresh that is
 * out. Return the exit code.
 */
async function runJsonChild(args: readonly string[]): Promise<number> {
  // First, so a stop during start-up is kept until `run` links it.
  const forwarded = abortOnSignal("SIGUSR2", new HostStop("SIGINT"));
  const { saved } = holdForRefresh({ signals: [...STOP_SIGNALS, "SIGUSR2"] });
  watchRefreshes((out) => {
    try {
      writeSync(LIFELINE_FD, Uint8Array.of(out ? REFRESHING : SAVED));
    } catch {
      // The parent is gone.
    }
  });
  const orphaned = new AbortController();
  onPipeEnd(LIFELINE_FD, () => {
    orphaned.abort(new HostStop("SIGINT"));
    setTimeout(() => void saved().then(() => process.exit(130)), ORPHAN_EXIT_MS).unref();
  });
  const stop = AbortSignal.any([forwarded, orphaned.signal]);
  const stdout = streamWriter(createWriteStream("", { fd: 3 }));
  const io: CliIo = { ...processIo(), stdout, stop };
  const code = await main(args, io);
  await flush(io);
  await saved();
  return code;
}

/**
 * Run the process's arguments as the `yian` command and exit with its code. The `yian` bin
 * (`bin.ts`) calls it after checking the runtime.
 */
export async function runEntry(): Promise<never> {
  const args = process.argv.slice(2);
  // The explicit exits end a run whose tool left a timer pending.
  if (args[0] === JSON_CHILD) process.exit(await runJsonChild(args.slice(1)));
  if (isRunJson(args)) await runJsonParent(args);
  const { saved, refreshWait } = holdForRefresh();
  const io = { ...processIo(), refreshWait };
  const code = await main(args, io);
  await flush(io);
  // A chat that stops at once leaves its flows' runs, which may be refreshing a token.
  await saved();
  process.exit(code);
}

// True for the script Bun or Node (22.18 and later) runs and for a compiled binary's entry; false
// under a test runner, whose entry is the test file, and when `bin.ts` imports this module.
if (import.meta.main) await runEntry();
