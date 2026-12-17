---
title: "Reference"
description: "Defaults and limits, diagnostic and error codes, and run log records."
---

This page collects the values you look up: defaults and limits, environment variables, where
yian keeps its files, failure and error codes, and the records of a run log.

## Defaults and limits

Every default and limit yian builds in can be changed with an environment variable: `YIAN_` plus
the entry's name. `YIAN_MAX_TOTAL_NODES=20000` raises the node budget from 10,000 to 20,000.

```sh
YIAN_MAX_TOTAL_NODES=20000 yian run brief.yaml --input topic=climate
```

Each entry is in one of three groups:

| Group | What it bounds |
|---|---|
| limit | A safety limit of the language, such as how deep a value may nest, or how much of a value an error message shows |
| setting | How a node behaves when the flow says nothing. Where a flow can set it (an AGENT's or TOOL's `retries:`), the flow's value wins |
| input cap | The largest input yian reads from a file, a server or the user |

### Setting a value

- A value is a plain decimal integer: `0`, or digits with no leading zero and an optional leading `-`.
  Spaces, `_`, `+`, leading zeros, `-0` and exponents are refused.
- An empty variable counts as unset.
- An entry with no maximum takes values up to 9,007,199,254,740,991.
- yian reads the variables once per process, the first time it needs a value. Changing the
  environment after that has no effect. A host can pass its own environment per load or run
  instead (see [Embedding yian](/embedding/)).

A bad value is an error that names the variable, the value and the range. The CLI prints it and
exits 1, before the command does anything else:

```text
YIAN_MAX_VALUE_NESTING="abc" is not an integer; use an integer from 1 to 100, or unset it
YIAN_MAX_VALUE_NESTING="150" is out of range; use an integer from 1 to 100, or unset it
```

### Runs keep the values they started with

A run records, in its `run_started` record, the values that differ from the built-in ones.
Resuming the run needs the same values. A difference stops the resume with
one line per variable, saying what to set:

```text
YIAN_MAX_TOTAL_NODES is 20000 here, but this run started with 5000; set YIAN_MAX_TOTAL_NODES=5000 to resume it
YIAN_AGENT_RETRIES is 4 here, but this run started with the default 2; unset YIAN_AGENT_RETRIES to resume it
```

A log that recorded a variable this version doesn't know, or a value outside its range, can't be
resumed.

Reading a run needs no such match: it is read under the values it recorded. So you can look at a run, or
go on from an earlier chat in a new one, after you change a value. A host can also
[cancel](/embedding/#interrupt-and-cancel) a run whatever the values are.

Some values, such as the retries, become part of a flow when it is loaded. `runFlow` refuses a flow loaded
under others than its `env` sets when nothing could read or resume its log, before it makes one:

```text
this flow was loaded under other YIAN_* values, so nothing could read or resume a log of its run: YIAN_AGENT_RETRIES was 4 and is 2 here; load the flow under this env, or run it under the one it was loaded with
```

A flow from `loadRecordedFlow` was loaded under its run's values, so to start a new run of it after a change, run
it under those, or load its files again. A flow your `childResolver` returns counts too: load it under the same
`env`, or without one, which takes the caller's.

### All defaults and limits

An entry whose valid values say "can only be lowered" has its default as its maximum.

| Variable | Group | Default | Valid values | Meaning |
| --- | --- | ---: | --- | --- |
| `YIAN_MAX_VALUE_NESTING` | limit | 100 | 1 to 100 (can only be lowered) | Deepest nesting a value may have; also bounds expression nesting |
| `YIAN_MAX_TYPE_NESTING` | limit | 100 | 1 to 125 | Deepest nesting a type may have (each record, dict and list is a level) |
| `YIAN_MAX_AGENT_OUTPUT_NESTING` | limit | 16 | 1 to 16 (can only be lowered) | Deepest nesting an AGENT `output:` type may have (each record, dict and list is a level) |
| `YIAN_MAX_YAML_NESTING` | limit | 200 | 1 to 200 (can only be lowered) | Deepest nesting of a YAML document yian reads |
| `YIAN_MAX_YAML_NODES` | limit | 100,000 | 1 or more | Most nodes a YAML document yian reads may expand to, counting each alias as a copy; also the most types and Literal values a JSON Schema or an ask's answer schema may hold, counting each use of a typedef as a copy |
| `YIAN_MAX_CALL_NESTING` | limit | 50 | 1 to 50 (can only be lowered) | Deepest chain of call, map, and loop bodies a flow may nest, of uses: files it may import, and of fillings over a flow template |
| `YIAN_MAX_FLOW_NODES` | limit | 100,000 | 1 or more | Most nodes a loaded flow may expand to, counting each call of a def or uses: flow as a copy |
| `YIAN_MAX_TOTAL_NODES` | limit | 10,000 | 1 or more | Most live nodes a run's graph may grow to |
| `YIAN_MAX_SKIP_WORLDS` | limit | 10,000 | 1 or more | Most branch combinations the skip check explores before giving up |
| `YIAN_MAX_COMPREHENSION_ITEMS` | limit | 1,000,000 | 1 or more | Most items the comprehensions of one expression may bind, counting every `for` clause |
| `YIAN_MAX_INT_DIGITS` | limit | 4,300 | 640 or more | Most decimal digits an int that an operator or a builtin gives may have |
| `YIAN_MAX_JSON_INDENT` | limit | 10 | 2 or more | Largest indent `render_as_json` takes |
| `YIAN_MAX_TEXT_CHARS` | limit | 10,000,000 | 1 or more | Most characters a text that an operator or a builtin gives may have |
| `YIAN_MAX_SHOWN_VALUE_CHARS` | limit | 200 | 2 or more | Longest rendering of a value or key an error message shows |
| `YIAN_MAX_FAILURE_CHARS` | limit | 10,000 | 1 or more | Longest message or traceback a failure records, and longest type a message names; a longer one is cut and says how much was cut |
| `YIAN_AGENT_RETRIES` | setting | 2 | 0 or more | Extra attempts an AGENT gets to correct an invalid structured reply when the node sets none |
| `YIAN_AGENT_MAX_TOOL_ITERATIONS` | setting | 50 | 1 or more, or -1 for no cap | AGENT tool-call turns when the node sets none; -1 is no cap |
| `YIAN_MAX_AGENT_TOOLS` | setting | 0 | 0 or more | Most tools an AGENT offers its model, past which a whole MCP server or array of a tool set is left out; 0 is the number published by the provider it calls, if any |
| `YIAN_MAX_FLOW_RESULT_CHARS` | setting | 20,000 | 1 or more | Most characters of a flow tool's output an AGENT's model reads; a longer one is cut |
| `YIAN_TOOL_RETRIES` | setting | 0 | 0 or more | Extra attempts a TOOL node gets after a failed tool call when the node sets none |
| `YIAN_TOOL_RETRY_DELAY_SECONDS` | setting | 1 | 0 or more | Base wait in seconds before a TOOL node's first retry; each later wait doubles, up to the cap |
| `YIAN_TOOL_RETRY_MAX_DELAY_SECONDS` | setting | 30 | 0 or more | Longest wait in seconds before a TOOL node retries a failed tool call |
| `YIAN_BACKGROUND_WAIT_SECONDS` | setting | 5 | 0 or more | Seconds an agent's background-capable tool call runs before it moves to the background, when the tool and the call set no `wait` |
| `YIAN_BACKGROUND_MAX_WAIT_SECONDS` | setting | 120 | 1 or more | Longest wait in seconds a call may ask for before it moves to the background, when its tool sets no `maxWait`; also caps `background_wait` |
| `YIAN_BACKGROUND_TIME_LIMIT_SECONDS` | setting | 1,800 | 1 or more, or -1 for no cap | Longest a background tool call runs, in seconds from its start, when its tool sets no `timeLimit`; -1 is no limit |
| `YIAN_BACKGROUND_YIELD_GRACE_SECONDS` | setting | 2 | 0 or more | Longest wait in seconds for a tool's `onYield` hook when its call moves to the background, and for a stopped background call of a tool module to return before its kept thread ends |
| `YIAN_BACKGROUND_MAX_OPEN` | setting | 8 | 1 or more | Most background tool calls open at once per run and steer inbox; a call past it is refused |
| `YIAN_BACKGROUND_NOTE_CHARS` | setting | 16,000 | 1 or more | Most characters of a background call's note the agent reads; a longer one is cut |
| `YIAN_BACKGROUND_MAX_NOTES` | setting | 20 | 0 or more | Most notes one background call may send while it runs, besides its end note |
| `YIAN_BACKGROUND_WATCH_SECONDS` | setting | 1 | 1 or more | Seconds between a process's checks of a run log for records that settle its background calls |
| `YIAN_MEMORY_LOCK_TIMEOUT_SECONDS` | setting | 30 | 0 or more | Longest wait in seconds for a memory's lock |
| `YIAN_MEMORY_MAX_CHANGE_IDS` | setting | 10,000 | 1 or more | Most change ids a memory keeps to answer a repeated change |
| `YIAN_MEMORY_MAX_UNDO` | setting | 100 | 0 or more | Most changes a memory can undo |
| `YIAN_FILE_MEMORY_MAX_FILE_CHARS` | setting | 100,000 | 1 or more | Most characters one file of a FileMemory may hold |
| `YIAN_FILE_MEMORY_MAX_TOTAL_CHARS` | setting | 1,000,000 | 1 or more | Most characters all files of a FileMemory may hold |
| `YIAN_FILE_MEMORY_MAX_FILES` | setting | 1,000 | 1 or more | Most files a FileMemory may hold |
| `YIAN_FILE_MEMORY_MAX_DEPTH` | setting | 4 | 0 or more | Most folders deep a FileMemory file may sit |
| `YIAN_FILE_MEMORY_MAX_RECALL_CHARS` | setting | 8,000 | 1 or more | Most characters of a FileMemory's recall |
| `YIAN_FILE_MEMORY_MAX_READ_CHARS` | setting | 20,000 | 1 or more | Most characters one FileMemory list, read or search result shows |
| `YIAN_FILE_MEMORY_MAX_RESULTS` | setting | 100 | 1 or more | Most entries a FileMemory's `list` shows, and lines its `search` shows |
| `YIAN_VECTOR_MEMORY_MAX_ITEMS` | setting | 20,000 | 1 or more | Most items a VectorDBMemory may hold |
| `YIAN_VECTOR_MEMORY_MAX_K` | setting | 50 | 1 or more | Most items a VectorDBMemory's `search` returns and its `list` shows |
| `YIAN_VECTOR_MEMORY_MAX_TEXT_CHARS` | setting | 8,000 | 1 or more | Most characters of one VectorDBMemory item's text and fields, of a retire's reason, or of a query |
| `YIAN_VECTOR_MEMORY_MAX_RECALL_CHARS` | setting | 4,000 | 1 or more | Most characters of a VectorDBMemory's recall |
| `YIAN_MCP_CONNECT_TIMEOUT_SECONDS` | setting | 30 | 1 or more | Longest wait in seconds for an MCP server to start and list its tools |
| `YIAN_MCP_CALL_TIMEOUT_SECONDS` | setting | 300 | 1 or more | Longest wait in seconds for one MCP tool call |
| `YIAN_TOOL_MODULE_START_TIMEOUT_SECONDS` | setting | 30 | 1 or more | Longest wait in seconds for a tool module's thread to import it and list its tools |
| `YIAN_MODEL_RETRIES` | setting | 6 | 0 or more | Extra attempts a model call gets after a transport failure (a network error, 5xx, 429 or timeout) |
| `YIAN_MODEL_FIRST_RESPONSE_TIMEOUT_SECONDS` | setting | 240 | 1 or more | Longest wait in seconds from sending a model request to the first bytes of its response |
| `YIAN_MODEL_IDLE_TIMEOUT_SECONDS` | setting | 240 | 1 or more | Longest wait in seconds between bytes of a streamed model response |
| `YIAN_MODEL_MAX_IMAGE_BYTES` | setting | 26,214,400 | 0 or more | Most inline image bytes (base64) one model request carries; past it the oldest images become a short note |
| `YIAN_MODEL_IMAGE_TARGET_BYTES` | setting | 15,728,640 | 0 or more | Inline image bytes a model request is cut down to once it passes MODEL_MAX_IMAGE_BYTES; at most that value |
| `YIAN_MODEL_CHECK_TIMEOUT_SECONDS` | setting | 30 | 1 or more | Longest wait in seconds for the reply `yian connection` checks a model with |
| `YIAN_MODEL_LIST_TIMEOUT_SECONDS` | setting | 8 | 1 or more | Longest wait in seconds for a whole model listing given no timeout (`yian models`, `/model`) |
| `YIAN_REQUEST_TIMEOUT_SECONDS` | setting | 30 | 1 or more | Longest wait in seconds for a short request (model listing, sign-in calls) |
| `YIAN_EMBEDDING_TIMEOUT_SECONDS` | setting | 60 | 1 or more | Longest wait in seconds for one embeddings request |
| `YIAN_EMBEDDING_BATCH_ITEMS` | setting | 64 | 1 or more | Most texts sent in one embeddings request; more go in several requests |
| `YIAN_MAX_AUTH_RESPONSE_BYTES` | input cap | 1,048,576 | 1 or more | Largest response body read from a sign-in server |
| `YIAN_MAX_AUTH_STORE_BYTES` | input cap | 1,048,576 | 1 or more | Largest auth store file read or written |
| `YIAN_MAX_OAUTH_CALLBACK_BYTES` | input cap | 16,384 | 1 or more | Largest request header block read from the sign-in callback |
| `YIAN_MAX_MODEL_LIST_BYTES` | input cap | 16,777,216 | 1 or more | Largest model listing read from a provider |
| `YIAN_MAX_MODEL_LIST_PAGES` | input cap | 100 | 1 or more | Most pages read from a provider's model listing |
| `YIAN_MAX_MCP_MESSAGE_BYTES` | input cap | 16,777,216 | 1 or more | Largest message read from an MCP server: a stdio line, an SSE event or an HTTP reply body |
| `YIAN_MAX_MODEL_EVENT_BYTES` | input cap | 16,777,216 | 1 or more | Largest event read from a model's reply stream: an SSE event's data or one NDJSON line |
| `YIAN_MAX_MODEL_RESPONSE_BYTES` | input cap | 67,108,864 | 1 or more | Largest reply body read from one model call |
| `YIAN_MAX_EMBEDDING_REPLY_BYTES` | input cap | 33,554,432 | 1 or more | Largest reply read from an embeddings request |
| `YIAN_MAX_RECEIVED_JSON_VALUES` | input cap | 1,000,000 | 1 or more | Most values in one JSON text from a provider or MCP server: an event, a line, a reply, a tool call's arguments or an MCP message |
| `YIAN_MAX_EVENT_BYTES` | input cap | 1,048,576 | 1 or more | Largest event sent to a run's inbox, host call's pending step or completed answer, in run-log JSON bytes |
| `YIAN_MAX_BASE_URL_CHARS` | input cap | 2,048 | 1 or more | Longest provider base URL accepted |
| `YIAN_MAX_CONNECTION_HEADERS` | input cap | 32 | 1 or more | Most extra request headers a provider connection may send |
| `YIAN_MAX_HEADER_VALUE_CHARS` | input cap | 8,192 | 1 or more | Longest connection header name or value accepted |
| `YIAN_MAX_ORGANIZATION_CHARS` | input cap | 256 | 1 or more | Longest OpenAI organization or project id accepted |
| `YIAN_MAX_INCLUDE_BYTES` | input cap | 262,144 | 1 or more | Largest file a flow's `!include` reads |
| `YIAN_MAX_SKILL_FILE_BYTES` | input cap | 262,144 | 1 or more | Largest SKILL.md or bundled skill file returned to a model |
| `YIAN_MAX_SKILL_NAME_CHARS` | input cap | 64 | 1 or more | Longest skill name accepted |
| `YIAN_MAX_SKILL_DESCRIPTION_CHARS` | input cap | 1,024 | 2 or more | Longest skill description shown in the skill listing |
| `YIAN_MAX_QUESTIONS` | input cap | 4 | 1 or more | Most questions an `ask` may put to the user at once |
| `YIAN_MAX_QUESTION_OPTIONS` | input cap | 6 | 1 or more | Most options a question to the user may offer |
| `YIAN_MAX_QUESTION_OPTION_CHARS` | input cap | 80 | 2 or more | Longest question option shown to the user |
| `YIAN_MAX_KEY_PROMPTS` | input cap | 3 | 1 or more | Times the CLI asks for an API key before giving up |

- TOOL retries wait `YIAN_TOOL_RETRY_DELAY_SECONDS`, then twice that, and so on, up to
  `YIAN_TOOL_RETRY_MAX_DELAY_SECONDS`. Each wait is picked at random between half and all of its
  step.
- A JSON text from a provider or MCP server past `YIAN_MAX_RECEIVED_JSON_VALUES`, or nested more
  than 512 levels, is refused as it is read. A model call then fails with a `protocol` error and is
  not retried; an MCP server over stdio is closed, and its call fails naming the bound. Tool-call
  arguments or a structured reply with more values than that count as text that isn't JSON, and
  their nesting is held to `YIAN_MAX_VALUE_NESTING`: past either, the agent's model reads an error
  and tries again.

## Environment variables

yian reads these variables:

| Variable | What it does |
|---|---|
| `YIAN_<NAME>` | Changes one default or limit; there is one per row of the [table above](#all-defaults-and-limits) |
| `YIAN_DEFAULT_CONNECTION` | The [connection](/models/#connections) for agents that set no connection or provider, ahead of the saved default: a saved login's name, or `env:<VAR>` for a key variable, `OLLAMA_BASE_URL` or `VLLM_BASE_URL`, such as `env:ANTHROPIC_API_KEY`. `YIAN_DEFAULT_PROVIDER`, which named a provider, was removed: a run refuses to start with it set |
| `YIAN_DEFAULT_MODEL` | The model for agents that set none and whose connection has none saved |
| `YIAN_DEFAULT_EMBEDDING` | The embedding model, as `provider/model`, a new VectorDB memory is made with when `yian run` gets no `--embedding`, ahead of the one `yian config embedding` saved |
| `YIAN_AUTH_FILE` | The saved-logins file to use (see [Files and folders](#files-and-folders)) |
| `HOME` | Your home folder, for `~/.yian`, `~/.config` and the skill folders. When unset or empty, yian asks the system |
| `XDG_CONFIG_HOME` | The folder that holds `yian/auth.json`, in place of `~/.config` |
| `NO_COLOR` | Set to anything but empty, the CLI prints no colour |
| `SSH_CONNECTION` | When set, `yian connection add` offers device sign-in first for a ChatGPT subscription |

Provider API keys and base URLs, such as `ANTHROPIC_API_KEY`, are listed on
[Models and providers](/models/). `yian providers` prints each provider's key variable.

## Files and folders

| Path | What it holds |
|---|---|
| `~/.config/yian/auth.json` | Your saved provider logins and default embedding model. `$YIAN_AUTH_FILE`, or `$XDG_CONFIG_HOME/yian/auth.json`, takes its place. Written with mode `0600`, beside a `.lock` file, in a folder that is yours with mode `0700` and not a symbolic link |
| `~/.yian/mcp.json` | MCP servers: `yian run` reads it when a flow needs a tool yian doesn't have, `yian chat` as it opens |
| `~/.yian/runs/<run_id>/log.jsonl` | A run's log, written by `yian run` and `yian chat` |
| `~/.yian/runs/<run_id>/log.jsonl.lock` | The lock the process writing the log holds |
| `~/.yian/runs/<run_id>/media/` | Media files the run keeps, named by their SHA-256 |
| `~/.yian/runs/index.sqlite` | The run index `yian status` lists. It is rebuilt from the logs, so you can delete it; yian rebuilds a damaged one itself |
| `~/.yian/memory/<project>/<flow id>/<input>` | The default memory `yian run` keeps for a flow's memory input: a folder, or `<input>.db` for a VectorDBMemory (see [CLI](/cli/#memory)) |
| `~/.claude/skills`, `~/.agents/skills` | Your skills, read when an agent grants skills |
| `.claude/skills`, `.agents/skills` | Project skills, from the current folder up to the git root |
| `<memory folder>/.yian/` | A FileMemory's identity, journal, lock and temp files (see [Memory](/memory/#filememory)) |
| `<store path>`, `<store path>.lock` | A VectorDBMemory's SQLite store and its lock, with mode `0600` (see [Memory](/memory/#vectordbmemory)) |

`~/.yian`, `~/.yian/runs` and each run folder have mode `0700`; a log has mode `0600`. Logs are
not encrypted and can hold prompts, replies and tool data, so keep them private.

## Failure codes

A failed run has one failure, and its `code` is one of these. A failed run is final: resuming its
log prints the same failure, so "retry" below means a new run.

| Code | When | What to do |
|---|---|---|
| `binding.evaluate` | A node input's `${...}` binding or default can't be evaluated, or a required input is unbound | Fix the flow or its inputs |
| `binding.type` | A tagged binding (`!int ${...}`) holds a value that breaks its tag | Fix the flow or its inputs |
| `contract.input` | A value given to a node input breaks its declared type, or a MAP `over:`, a `sleep`'s `until:` or an AGENT's `llm_config` value has the wrong shape | Fix the flow or its inputs |
| `assertion.failed` | An `asserts:` condition is false | Treat the result as rejected |
| `condition.evaluate` | A LOOP `while:` or `until:`, a CASE `when:`, or an `asserts:` condition can't be evaluated | Fix the flow or its inputs |
| `node.execute` | A node's body failed and no finer code fits: a CODE error, a tool error, a model error such as a bad request or an unknown model | Read the message; a retry can help with a passing error |
| `contract.node_result` | A node returned something that isn't an output, a route or a growth | Report a bug in that node |
| `contract.output` | A node's or the flow's output doesn't match its declared type | Fix the flow, or the code or tool that made the value |
| `contract.route` | A node returned a route handle that isn't a non-empty string | Report a bug in that node |
| `contract.growth` | A CALL, MAP or LOOP would grow the graph past `YIAN_MAX_TOTAL_NODES` | Bound the fan-out, or raise the limit |
| `graph.terminal_unreachable` | A route skipped every path to the flow's output | Fix the graph |
| `loop.max_exceeded` | A `while:` or `until:` LOOP with `max: M` would start its body run M+1 | Raise `max:`, or set `on_max_exceeded: output` to end the loop with its last record |
| `agent.output_invalid` | An AGENT's structured reply still breaks its `output:` type after its `retries:` | Loosen the type, or improve the prompt |
| `agent.interrupted` | An AGENT was interrupted and its output type doesn't allow null | Declare `output: !Optional(...)` and route on null |
| `agent.output_truncated` | The provider cut an AGENT's reply off at the output token limit: an answer with no call whose arguments parsed, or the last invalid structured reply | Raise the limit the message names, or ask for a shorter answer |
| `tool.timeout` | An `ask` timed out with no answer and its output type doesn't allow null | Declare `output: !Optional(...)`, or give it longer |
| `tool.module_exited` | A tool module's thread exited (`process.exit` or an uncaught error) during a call. A TOOL node never retries it, since its outcome is unknown; an AGENT's model reads the error, unless the thread exited while checking the result | Fix the module; the next call starts a fresh thread |
| `tool.module_restart` | After a tool module's thread exited, a fresh thread couldn't take over: the import failed or outlasted `YIAN_TOOL_MODULE_START_TIMEOUT_SECONDS`, or the module's tools changed since the run imported it | Fix the module, and leave its tools as they are while a run uses them |
| `provider.auth` | The provider refused the agent's credentials or what they may do, a subscription's sign-in ended, the run started with no OpenAI login or key, or an OpenRouter guardrail blocked the request | Save the login again (`yian connection add`), or fix the key; for a guardrail, change the input or the guardrail |
| `provider.auth_storage` | Only in logs of older yian versions: the saved-login file couldn't be used. It is a [host fault](#host-faults) | Start a new run |
| `provider.rate_limit` | The provider's rate limit (HTTP 429) outlasted yian's model-call retries | Retry later, or run fewer calls at once |
| `provider.quota` | The account's quota or credit is used up, or an OpenRouter budget or key limit is spent | Add credit, change plan or raise the limit |
| `provider.unavailable` | The provider was unreachable or failing (a 5xx, a timeout, a dropped connection) past yian's retries. Gemini can also answer a very long input with a 500 | Retry later, switch provider, or shorten the input |
| `provider.context_length` | The request is longer than the model's context window, or than the account's whole limit of tokens per minute (OpenAI's "Request too large") | Shorten the input, or pick a larger model. For the account's limit, ask for less output or have it raised |
| `provider.refused` | The model or the provider's content filter declined to answer | Change the input |

A `loop.max_exceeded` failure is on the LOOP node. A failure inside a loop body keeps its own
code, and a `times:` loop never raises it.

## Host faults

A fault only you can put right doesn't fail the run. `runFlow` or `advance` rejects with it,
and `yian run` prints it and exits 1. Once you put it right, resume the run; the nodes it cut run again
and reuse their recorded steps. A TOOL node whose tool was running beside the fault calls it again at the
next `advance`, [as after a crash](/how-it-works/#crash-recovery).

A resume checks the connection of each agent it would start or wake before it records anything. Until you put
it right, it rejects with the same fault and changes nothing, so the run still reads as it did.

A connection's fault that is met later, by an agent that starts midway or by a memory's search or write, is
recorded as a `run_stopped` whose `reason` is `connection`, and the run reads `stopped`. The stop is the whole run's: an agent on a healthy
connection is cut too, mid-call or mid-tool. A tool call cut after it started, even one you had
approved, then reads as [one whose outcome is unknown](/how-it-works/#what-runs-again), and isn't made
again unless its tool is resumable. One that hadn't started is made once the run goes on. Background
calls go on. Of any other fault the log records nothing, and the run reads `crashed`.

| Error | When | What to do |
|---|---|---|
| A `ConnectionFault` with `code` `provider.connection_missing` | The connection an agent asks for isn't there: its saved login was removed, its key variable isn't set, its endpoint variable can't be used, or the host doesn't [allow it](/embedding/#limit-the-connections) | Put back the login's file, fix the variable, or [rebind the name](/embedding/#rebind-a-connection). Before any agent used that name, adding a login under it works too |
| A `ConnectionFault` with `code` `provider.connection_changed` | The name an agent asks for is another [connection](/models/#connections) than the run bound it to: a login removed and added again, or saved with another provider, endpoint, organization, project, account or header names; or another value of a key variable or its endpoint variable. Also a name that now gives another provider than an agent asks for, as one that another agent or a rebind moved there. Where the connection comes from a value, so that the run's start can't check it, and the provider is written out in the agent's `llm_config` or its flow's, the agent fails at the field as it first starts instead (`contract.input`) | Put back the login's file or the variable, or [rebind the name](/embedding/#rebind-a-connection) |
| A `ConnectionFault` with a `memory` | The [VectorDB memory](/memory/#vectordbmemory) of that input has no login to embed with: its provider has no default connection, or that one isn't allowed or is a ChatGPT subscription | Put the login back, or make another the default with `yian connection default NAME --provider-only`. No rebind helps |
| An error `isStorageError` recognizes | The saved-login file, its folder or its lock can't be used (its mode, owner or contents) | Fix the file the message names; logging in again reads the same file. When its `retryable` is `true`, only a wait for the file's lock timed out: try again later |

An agent meets them as it starts, or, on a ChatGPT subscription, at any model call. A memory meets them at
any search or write that embeds.

An agent's `ConnectionFault` has a `writtenProvider`: the provider the flow itself writes for the agent, or `null`.
It tells you [what can help](/embedding/#a-connection-the-run-cant-have).

A connection the run's start knows it can't have is not a fault: the run never starts, and `runFlow` rejects
with a [`ConnectionUnavailable`](/embedding/#a-connection-the-run-cant-have).

## CLI error codes

A `--json` command that fails without its own result prints an error document whose
`error.code` is one of these. `yian check` and `yian skills check` use some of them for each item.

| Code | When |
|---|---|
| `compose.load` | The flow doesn't load, or its file can't be read, or a file it reads with `!include` or `!include(T)` is missing, unreadable, not a regular file, too large, not UTF-8 text or outside the root, or, for `!include(T)`, isn't one plain YAML value or doesn't fit `T` |
| `compose.flow_template` | The flow is a [flow template](/flows/#flow-templates): a hole is still open. The message names every open hole |
| `expr.nullable_field_read` | The flow doesn't load because it reads a field of a value that may be null. The message names the fix |
| `compose.outside_root` | `yian check --root`: a flow or a `uses:` import is outside the root |
| `defaults.invalid` | A `YIAN_*` variable holds a value it doesn't take (any command) |
| `run.setup` | The run couldn't start or resume: a library file, skills or MCP setup, a missing provider key, a login that no longer signs in, the run log (missing, damaged, locked), or an input that fails its check. Also a log or index `yian status` can't read |
| `run.connection` | `yian run` stopped on a [connection](/models/#connections) that is gone or is another one now, or on a memory with no login to embed with. Its log can [go on](/cli/#when-a-connection-is-lost) |
| `run.storage` | `yian run` stopped as the saved logins can't be read. Its log can go on once they can |
| `rebind.*` | `yian run --resume --rebind`: the rebind can't be done, for the reason [its code](/embedding/#rebind-a-connection) says. Exits 2 |
| `run.cancelled` | You cancelled the run at a prompt, input ended there, or the host cancelled the run |
| `connection.failed` | `yian connection` failed: options that don't go together, a name another provider's connection has, an unusable file, a connection that isn't saved, or a failed sign-in or model check |
| `models.failed` | `yian models` couldn't list the models. `error.status` is the HTTP status, or `null` |
| `models.timeout` | The listing took longer than `--timeout`. `error.status` is `null` |
| `skill.invalid` | `yian skills check`: a directory holds no valid `SKILL.md` |
| `memory.conflict` | `yian memory`: a file or item changed since it was read, so the edit or undo changed nothing |
| `memory.refused` | `yian memory`: the change isn't allowed, such as an item that doesn't exist, an undo of a change no longer kept, or a reset while a run is running |
| `memory.cancelled` | `yian memory erase`, `reset` or `edit --delete`: you said no |
| `memory.failed` | `yian memory` failed: the memory can't be read or isn't one, or the editor failed. A memory that isn't there yet is a usage error, with no document |

## Run log records

A run log is a JSON Lines file: one record per line, appended and never rewritten. Each line is
compact JSON with its keys sorted:

```json
{"at":"2026-10-27T08:47:40.404Z","kind":"node_started","payload":{"node_id":"greet"},"run_id":"31fc75ac4c0640de867d47f59f928ea3","schema":48,"seq":8}
```

| Key | What it holds |
|---|---|
| `schema` | The record format, `48`. yian reads only this one. A log of schema 10 to 47 reads as `run log schema N predates schema 48 and is not supported`, any other as `unsupported run-record schema: N` |
| `run_id` | The run's id |
| `seq` | The record's place in the log, from 0 |
| `at` | When the record was appended, in UTC with milliseconds. Use `seq`, not `at`, for order |
| `kind` | The record kind, below |
| `payload` | The record's data |

| Kind | What it records |
|---|---|
| `run_started` | The run begins: its flow files and code root, settings, model choices, granted tools and skills, the tools agents reach in tool modules (`tool_modules`, by file), and the `YIAN_*` values that differ from the built-in ones. `gated: true` when the host checks each agent tool call before it runs. `per_start` names the tool sets agents grant (`sets`), and the MCP servers the run opens on first use and the groups in a tool set that agents grant or TOOL nodes call (`groups`), when there are any. `own_connections: true` when the host gave the run its [own connections](/embedding/#pass-your-own-connections), and `limited_connections: true` when it [held the run to a list](/embedding/#limit-the-connections), which isn't recorded |
| `run_resumed` | A resume begins: the unfinished nodes it retries, and its worker count. `gated: true` when the host checks agent tool calls; once a run is gated, every resume is. `rebound` holds the connections a host put in place of the run's ([rebind](/embedding/#rebind-a-connection)), by the name agents ask for. `own_connections` and `limited_connections` as in `run_started`, for the host that resumed it |
| `run_stopped` | The run stopped while nodes were running, and can be resumed. `reason` is `signal`, `callback` (a host's callback threw) or `connection`. For the last, `connection` holds the `name` that was asked for, the [fault's](#host-faults) `code`, the `provider`, when known, the `node_id` that needed it, and the `memory` input, when its own login was lost |
| `run_waiting` | Every unfinished node waits, and the run holds no worker |
| `run_cancelled` | The host cancelled the run. It is over |
| `run_failed` | The run failed: nodes still wait, but nothing can reach its output |
| `node_started` | A node starts |
| `node_step` | One step a running node recorded, such as a model call, which a retry of the node reads back. An agent's first step at each start is `llm_config`: its whole config (`effective_llm_config`) with the `connection` it asked for and, as `_connection`, the one it got, or `null` for a host's own models; and, for an agent whose config comes from values, the layers as they resolved (`layered_llm_config`). A start that an interrupt ends [without its connection](/embedding/#keep-runs-on-disk) records none. Each `model_call` step's `connection` holds that `name` and `id`, and its `reasoning_left_out`, when there is some, the history's reasoning that [didn't go to the model, and why](/embedding/#inspect-runs). An agent's `calls_started` step is written right before tool calls start: `reply` is the number of the `model_call` step whose reply asked for them, and `calls` their places in it. A call that no such step names never started; a flow call starts at its own `pending` step. An agent's `tools_listed` step records a listing of a group it binds at its start, an MCP server's or a tool set's array's: the group's key and `source` (`mcp` or `host`), a server's `version` and `tools` filter, and the digest of its tools, with the tools the first time the run lists them, and, when there are any, those [no agent is offered](/embedding/#tools-and-skills), each with why (`refused`, of `{tool, error}`). Its `tools_offered` step records what the invocation was offered: each group by its `place` (its tool set's key, or `null` at the top level) and its listing's digest, the groups each tool set it grants gave it (`sets`), and each one left out with its `place`, a `reason` (`didnt_start`; `not_passed` when the resume leaves it out, its `place` then `null`; or, for a set's member, `name_clash`, `reserved_name`, `bad_name` or `refused_label` when [its names can't be used](/embedding/#tool-sets); or `too_many_tools` when the agent would offer more than its provider takes, the group then also offered if a grant names some of its tools) and, for one that didn't start or has too many tools, an `error` only the host reads. A `tool_result`'s `detail` keeps the full message of an error whose model read a shorter text |
| `node_waiting` | A node waits on calls: host calls, a take or a sleep |
| `node_woken` | A waiting node runs again, naming the calls that timed out |
| `pool_commit` | A value written to the run: an input, a node's output, or a message an inbox received |
| `node_succeeded` | A node succeeded, naming the `pool_commit` that holds its output |
| `node_routed` | A node, such as a CASE, chose a route |
| `node_expanded` | A CALL, MAP or LOOP added its child nodes to the graph, or an AGENT's flow call (`call_id`) its flow's |
| `node_failed` | A node failed, with its failure. The run is over, unless the node is inside an AGENT's flow call (`call_id`, `scope`): that call fails and its scope's other nodes end. A failure's `model_text`, when there is one, is what an AGENT's model reads of it in place of its `message` |
| `inbox_closed` | An inbox was closed; it takes no more messages |
| `inbox_withdrawn` | Messages nobody had read yet were taken back from an inbox; `events` lists them. With `by`, they were sent with that `by`. `chosen: true` when the host named them, else they were all the unread ones |
| `interrupted` | The agents reading an inbox were interrupted. With `nodes` empty, the first agent to open the inbox before the next take is |

A record a host call made holds `by` when the call passed one: who made it, as
`{kind, name, run?, node?}`, its kind `user` (a person), `agent`, `tool`, `host` or `run`. These are
a send's `pool_commit`, the `node_step` of a `complete` or `release` (beside its `step`),
`inbox_closed`, `inbox_withdrawn`, `interrupted` and `run_cancelled`. An `interrupted` record that
stops the agent opening the inbox after an empty one copies that one's `by`. No model reads it. The
payload's `by` is an author; an agent's `interrupted` step holds a different `by`, the seq of the
`interrupted` record it honors.

A call that moves to the background is recorded by its yield: the call's `tool_result` step, whose
`output` is what the model reads, holding `background: {handle, inbox, tool, label, owner, moved,
attempt, cancelled}`. `handle` is the call id, `inbox` the steer inbox its notes go to, `tool` the
name the model sees, `owner` the id of the process that runs it, `moved` one of `window`, `steer`,
`at_once` or `interrupt`, and `attempt` the call's attempt as it moved (above 1 for a call sent
again after a cut). The yield opens the call. A replay reads it as the call's result, so the
tool never runs again.

A background call's end note is a send to its agent's steer inbox, keyed `background:<handle>:end`,
by `{kind: tool, name, run, node}` (the tool, as the model sees it, and the call's run and node).
Its `pool_commit` also holds `background: {handle, outcome, result}`: `outcome` is `done`, `failed`
or `timed_out` (stopped at its time limit), and `result` is the call's whole result, cut only to fit `YIAN_MAX_EVENT_BYTES`. That
send settles the call. A second one for a settled call is refused `settled`. A note the call sends
while it runs is keyed `background:<handle>:<n>` and holds `background: {handle, note: n}`; it
settles nothing. When the run refuses the end note, `background_settled` (`handle`, `outcome`,
`delivered: refused`, `result`) settles the call instead, as `delivered: held` does a call that
ends while the host holds notes. A hold withdraws a note by its call's own `by`, so it is owed, and
its release sends it again, keyed `background:<handle>:end:again:<seq>` and holding `background:
{handle, again: seq}`, where `seq` is that of the withdrawn send or of the `held` settle. A
withdraw by any other `by` that takes the send of a call's end leaves it `delivered: withdrawn`.
A `held` settle is refused `inbox_closed` once the steer inbox is closed. A `refused` settle of a
settled call's own outcome drops what it owes, whose notes can never go; a held end reads
`delivered: refused`, and an end that reached the agent keeps `delivered: note`.

After a restart, a call no live process runs gets a quiet lost note, keyed
`background:<handle>:lost` and holding `background: {handle, lost: true}`, which settles it
`outcome: lost`; a `background_settled` may hold `outcome: lost` too, when that note is held or
refused. A call re-attached after a restart is recorded by `background_attached` (`handle`,
`owner`, `attempt`): the owner that runs it now, and its attempt, one more than its last (the
yield's, or the last re-attach's).

`background_cancelled` (`inbox`, `handles`, `by`, `why`) settles each call it names `cancelled`, in
one record. `why` is `model` (`background_cancel`, by the agent), `host` (`cancelBackground`, or
an interrupt that cancels whose turn was over), `interrupt` (an interrupt that cancels, when it
appends no `interrupted`) or `stop` (a host stop, whose record names every open call and no inbox).
An `interrupted` record with `cancel_background: true` settles every open call of its inbox
`cancelled`. Every cancel but the model's drops what a call owed and owes its quiet cancel note
under the record's seq: a send keyed `background:<handle>:cancelled` (or
`background:<handle>:end:again:<seq>`, sent later) holding `background: {handle, again: seq}`.
When it can never go, `background_settled` (`outcome: cancelled`, `delivered: refused`, no
`result`) drops it; a claimer's result that shows the cancel (below) pays it. No other record names
`outcome: cancelled`. A yield whose agent such an interrupt named, or an earlier `interrupted` of its inbox
named, after its reply's `model_call` holds `cancelled: true`: it opens and settles the call at
once. One that names no agent, or a `background_cancelled` by an interrupt, does this for every
reader of its inbox.

A call's `tool_result` that shows background calls' ends (a tool's `claim(handle).show()`) holds
`shows: [{handle, outcome}]`, each `outcome` `done`, `failed` or `timed_out`. It settles each call
it names `delivered: shown`, and no end note is sent; its `output` is what the model reads. An
entry with `outcome: cancelled` shows the cancel of a call that still owes its cancel note: the call
reads `delivered: shown`, and the note is owed no more. The run refuses an entry with no outcome,
one that names no open call of the agent's steer inbox (for `cancelled`, no call of it owing its
cancel note), and `shows` on an error result.

`yian status` reads these records to say where a run stands. See [How yian works](/how-it-works/)
for how yian replays a log to recover a run.
