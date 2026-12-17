---
title: "CLI"
description: "Every yian command and flag."
---

This page lists every `yian` command and flag, what each command prints, and its exit codes.
`yian <command> --help` shows the same flags in your terminal.

## Commands

| Command | What it does |
|---|---|
| [`yian run`](#yian-run) | Start a flow run, or resume one from its run log, and print its output |
| [`yian chat`](#yian-chat) | Chat with yian's assistant, which finds, reads, checks, writes and runs flows for you |
| [`yian check`](#yian-check) | Load flows without running them and report whether they load |
| [`yian status`](#yian-status) | Report where a run stands, or list your runs |
| [`yian memory`](#yian-memory) | List the memories runs keep, and show, undo, edit, erase, reset, re-embed or compact one |
| [`yian connection`](#yian-connection) | Add, list, check, rename or remove saved provider logins, and choose the default |
| [`yian providers`](#yian-providers) | List the supported providers and their API-key variables |
| [`yian models`](#yian-models) | List the models a saved connection or an API key offers |
| [`yian config check`](#yian-config-check) | Check an `llm_config` layer read from stdin |
| [`yian config embedding`](#yian-config-embedding) | Save the embedding model new VectorDB memories are made with |
| [`yian skills check`](#yian-skills-check) | Check skill directories |

`yian` on its own also takes these options:

| Option | What it does |
|---|---|
| `--help` | Show the commands and exit |
| `--version` | Show the version and exit |
| `--licenses` | Show the licenses of yian and of what its binaries bundle, and exit |

Before a command reads its flags, yian checks every `YIAN_*` variable in the environment (see
[Defaults and limits](/reference/#defaults-and-limits)). A bad value prints its error and exits 1.

## yian run

`yian run` loads a flow, asks for any inputs still missing, runs it, and prints its output. Every
run writes a durable run log, so you can resume a run that stopped. On a terminal, a flow with an
inbox input becomes a chat (see [Chatting on a terminal](#chatting-on-a-terminal)).

```sh
yian run brief.yaml --input topic=climate
yian run brief.yaml --inputs inputs.json --input words=200 --quiet
yian run --resume ~/.yian/runs/4f1c/log.jsonl
```

| Flag | Value | What it does |
|---|---|---|
| `FLOW` | path | The flow `.yaml` to run. Leave it out with `--resume` |
| `-i`, `--input` | `k=v` | One input. Repeat it for more |
| `--inputs` | file | A JSON file of inputs |
| `--fill` | `k=v` | Fill a flow template's hole with text. Repeat it for more (see [Filling a flow template](#filling-a-flow-template)) |
| `--fill-file` | file | A YAML file of fills for a flow template's holes |
| `--fill-id` | id | The filled flow's id, for its default memory |
| `--inbox` | name | On a terminal, the inbox input to send typed lines to, when the flow has several (see [Chatting on a terminal](#chatting-on-a-terminal)) |
| `--log` | path | Write the run log here instead of the default location. The path must not exist, and its folder must |
| `--resume` | path | Resume the run recorded in this run log, with the flow it recorded |
| `--rebind` | `NAME=CONNECTION` | With `--resume`: go on with another connection in place of `NAME`. Repeat it for more (see [Run logs and resuming](#run-logs-and-resuming)) |
| `-q`, `--quiet` | | Print no banner, no per-node progress, and no line for an [MCP server that doesn't start](#skills-and-mcp-servers) |
| `-v`, `--verbose` | | Also print each node's output as it finishes |
| `-w`, `--num-workers` | int | How many nodes may run at once. Default 8 for a fresh run; `0` runs nodes one at a time |
| `--connection` | name | [Connection](/models/#connections) for agents that set no connection and no other provider: a saved one's name, or an `env:` one, such as `env:OPENAI_API_KEY` |
| `--provider` | name | Provider for agents that set none |
| `--model` | name | Model for agents that set none |
| `--mcp-config` | file | Read MCP servers from this file too. Repeat it for more |
| `--memory` | `NAME=PATH` | Bind memory input `NAME` to this folder, or `.db` store. Repeat it for more (see [Memory](#memory)) |
| `--embedding` | `provider/model` | The embedding model a new VectorDB memory is made with (see [Memory](#memory)) |
| `--engine-trace` | | On a failure, also print the engine's stack trace |
| `--json` | | Print one JSON document on stdout (see [Machine-readable output](#machine-readable-output)) |

`--connection`, `--provider` and `--model` fill a gap: an agent's own `llm_config` and the flow's win
over them. `--connection` brings its provider with it, so an agent set to another provider keeps its own;
a `--provider` that disagrees stops the run before it starts. See [Models and providers](/models/) for the
whole order.

### Inputs

Inputs come from three places, later ones winning:

1. `--inputs FILE`: a JSON object of input names to values. Use it for lists, records and
   `null`. FILE may be a pipe of at most 64 MiB, such as `--inputs <(jq '{topic: .title}' post.json)`.
2. `--input k=v`: one value as text. yian reads the text as the input's declared type, so
   `--input times=2` fills an `int` input. An `Any` input keeps the text as is.
3. A prompt, for each input still missing, when stdin is a terminal.

A name the flow doesn't declare is a usage error that lists the declared inputs; so is a value for
an inbox input. Off a terminal, missing optional inputs stay unset (their defaults apply), and
missing required inputs are a usage error that names them all.

<!-- yian-test {"replies": ["Hi Ada! Hi Ada!"]} -->
```yaml check=runnable title="greet.yaml"
id: greet
name: greet
input:
  name: !str
  times: !int
output: !str
kind: agent
prompt: Greet ${name} ${times} times, in one line.
```

```console
$ yian run greet.yaml --input name=Ada --input times=2
Hi Ada! Hi Ada!
```

Each input prompt shows the type and whether it is required or has a default, such as
`topic (str) *` or `window (int) [default: 30]`. A list or record opens a JSON editor; a nullable
input offers `Set null`. Ctrl-C or the end of input cancels: `run cancelled`, exit 1.

### Filling a flow template

A [flow template](/flows/#flow-templates) runs once every hole is filled. A
[filling](/flows/#fillings) file fills it, and so can `yian run`:

```sh
yian run shared/sops/triage.yaml --fill-id acme_cli \
  --fill 'company=Acme ($5 plan)' --fill-file acme.yaml --input issue="Login fails"
```

- `--fill k=v` fills one hole with text, taken as given: neither `${...}` nor `{{` in it is read.
  `--fill v=1.10` is the text `1.10`, and `--fill x=` is `""`. Such a value can't fill a hole in a
  condition, a `code:` field, a `uses:` entry or a `call:` target, nor sit inside `${...}`, after
  a lone `$`, or in an unquoted `call(...)`.
- `--fill-file` is a YAML mapping of hole names to values, typed in as a filling's `fill:` is: a
  number, list or mapping stays one, and a `${...}` in it is read where it lands. One document, no
  tag, each name once.
- `--fill-id` is the filled flow's id, which keys its default memory: letters, digits, `.`, `_`
  and `-`, starting with a letter or digit, at most 100 characters. It needs a fill. Without it,
  the run takes the id of the file it fills: the flow template's, or a filling's own.
  [`yian memory`](#yian-memory) names that memory with the same `--fill-id`.
- A `--fill` name given twice, a malformed `--fill-id`, and a `--fill-file` that is larger than
  `YIAN_MAX_INCLUDE_BYTES`, isn't a regular file, can't be read, isn't UTF-8 or fills no hole are
  usage errors (exit 2). A name given twice in `--fill-file`, or in both flags, is a load error
  (exit 1), shown at its line in the file.

The run records the fills as one more layer, which, its header included, must fit in
`YIAN_MAX_INCLUDE_BYTES`. A resume runs with them.

### Run logs and resuming

A fresh run writes its log to `~/.yian/runs/<run_id>/log.jsonl`, in a folder of its own, and
prints `Run log: PATH` on stderr before it starts, even with `--quiet`. With `--log PATH`, choose a
path in a folder no other run uses: the run keeps its lock file and media files beside the log.

The log holds the run's inputs, node outputs, model replies and errors. Treat it as private data.
yian creates `~/.yian` and the run folders with mode `0700` and the log with mode `0600`.

`--resume PATH` continues the run recorded in that log. It runs the flow files the run started
with, not the files on disk now, so an edited flow needs a new run. It takes no `FLOW`, `--input`,
`--inputs`, `--fill`, `--fill-file`, `--connection`, `--provider`, `--model`, `--embedding` or `--log`:
the log holds all of those. It does take `-w`, `--rebind`, `--mcp-config` and `--memory`, and a `--fill-id`
that matches the run's flow id.

- A finished run prints its recorded result again and runs nothing.
- An unfinished run retries the nodes that started but never finished. A model call or tool call
  that was cut off may run twice.
- Before it appends anything, the resume checks the [connection](/models/#connections) of each agent it would
  start or wake now. A changed key, an unset key the agent has used, an endpoint variable the key can't go to,
  or a login that was removed or now has another account or endpoint [stops it](#when-a-connection-is-lost)
  and leaves the log as it was. So does another auth file: resume with the `YIAN_AUTH_FILE` the run started with.
- An unset key that an agent needs, now or further on, stops the resume too; one that only finished agents used doesn't.
  In a terminal the resume asks for an unset key.
- The login a [VectorDB memory](/memory/#vectordbmemory) embeds with isn't checked first: a search without it
  [stops the run](#when-a-connection-is-lost) again.
- A run keeps the connections it started with. When one is gone for good, `--rebind NAME=CONNECTION` puts
  another in its place from then on, such as `--rebind work=work-2`. `NAME` is the one the run asks for, and
  either may be an `env:` one. For a login you removed and added again as `work`, give `--rebind work=work`.
  While an agent is at work on the old one, the new one must be of its provider and
  [log in the same way](/embedding/#rebind-a-connection). A rebind that can't be done is a usage error (exit 2)
  with its code, and leaves the log as it was.
- The `YIAN_*` values must match the ones the run started with. Each one that differs is named,
  with the setting to use (see [Defaults and limits](/reference/#defaults-and-limits)).
- Without `-w`, a resume keeps the recorded worker count.
- Give the same `--memory` flags again: an input without one is bound to the default memory the run
  recorded. A missing memory, or another one, stops the resume. A crash resume that finds a memory
  changed since the run started says so, and the run keeps the recall it started with.
- Give the same `--mcp-config` flags again, or keep the servers in `~/.yian/mcp.json`. When a run
  with work left was started with an MCP server its flow names, and no config enables it now, the
  resume names it, stops with exit 1 and leaves the log as it was. Servers the flow reaches only
  through `mcp` may come and go: an agent that starts after the resume is offered those read then.
- A run that belongs to a program goes on only there: one whose program checks its tool calls with
  [`beforeToolCall`](/embedding/#gate-tool-calls), gave it
  [its own connections](/embedding/#pass-your-own-connections) or
  [limits the ones](/embedding/#limit-the-connections) it may use. `--resume` stops with exit 1, also when it
  would resume as a terminal chat, and leaves the log as it was. Once the run has ended, it prints the result.
  A program's run with none of the three can't be told from yours, so it goes on with your logins.

### Waiting runs

A run can end waiting: on an inbox `take`, a `sleep` whose time hasn't come, or a host call. Then
`yian run` prints what it waits on and exits 0:

```text
run waiting: review (take)
continue with: yian run --resume /home/ada/.yian/runs/4f1c/log.jsonl
```

The command repeats the `--mcp-config` flags you gave. `--resume` moves a waiting run on once a
call it waits on is answered or past its deadline; otherwise it appends nothing and prints the same
lines again. It doesn't wait for a deadline itself. An `ask` never waits in `yian run`: it prompts
at the terminal. See [Inboxes and waiting](/inboxes/).

### Answering questions

At a terminal, options and a `Literal`'s tags are a menu with nothing selected. Type one or move to
it with the arrow keys, then press Enter. For several answers, Space ticks an option and Enter
answers; tick `None of these` for none.

Enter answers once the question has been on the screen for 0.75 seconds. One pressed sooner only asks
you to press it again, so a line typed ahead stays for you to read and change. A script that drives a
terminal waits for the question and then at least a second, or pipes the answers, which needs no wait.

When stdin or stderr isn't a terminal, as in `yian run trip.yaml 2>&1 | tee trip.txt`, each question
of an `ask`, or of an agent's `ask_user`, is printed on stderr and takes one line of stdin:

```sh
printf 'Rome\n2\n' | yian run plan_trip.yaml
```

| Question | Its line |
|---|---|
| No options | The answer: text, or JSON for a list or a record |
| No options, for a `Literal` | A tag, or its number in the printed list |
| Options | An option's text, or its number in the printed list. Anything else is your own answer |
| Options, for several answers | Any of those, separated by commas, or `None of these` |

An option's text goes before another option's number. When an option or a tag starts with a number,
as `2 nights` or `$5` does, the list has no numbers and the line is only text.

A question takes several answers when its field in `output:` is a list. Where `output:` gives it no
type, it does with `multi_select:`.

A line that doesn't fit the answer's type is refused. For options and tags, so is a blank one, and one
with a key that isn't text, such as an arrow key. At a terminal you are asked again; from a pipe the
run reads no more lines, as if stdin had ended. A question left without an answer stops the run: it
prints `run cancelled` and exits 1, and `yian run --resume LOG` asks again, a set of `questions:` from
its first. A last line without a newline isn't read.

When `output:` is a union of records, each answer to `questions:` narrows the records the next ones are
for, so ask first for the field that tells them apart. The answers are also checked together, and asked
for again from the first when no record takes them.

### When a connection is lost

An agent may need a [connection](/models/#connections) that is gone or is another one now, or your saved logins
may not be readable. Then `yian run` stops the run, prints why and how to go on, and exits 1:

```text
run stopped: connection 'work' this run uses is gone; ...
continue with: yian run --resume /home/ada/.yian/runs/4f1c/log.jsonl
or on another connection: yian run --resume /home/ada/.yian/runs/4f1c/log.jsonl --rebind work=CONNECTION
```

The first command works once the connection is back. A [VectorDB memory](/memory/#vectordbmemory) with no
login to embed with stops the run too. No rebind helps there, so only the first command is printed: put the
login back, or make another its provider's default with `yian connection default NAME --provider-only`.

With `--json`, the error's code is `run.connection` or
`run.storage`. A run that stops before its log exists has nothing to resume: its code is `run.setup`.

### Chatting on a terminal

On a terminal, `yian run FLOW` chats with a flow that has an `Inbox(str)` or `Inbox(Message)`
input: each line you type goes to the inbox, and each node named `reply` prints its output. It
chats when stdin and stderr are a terminal, the flow has one such input (or `--inbox NAME` picks
one), and there is no `--json`. Otherwise a `take` on the inbox leaves the run waiting; from a
script, use [`send` and `advance`](/embedding/#inbox-calls).

```sh
yian run chat.yaml
```

| Key | What it does |
|---|---|
| Enter | Sends the line |
| Esc | Takes back the lines you typed that the flow hasn't read yet, and stops the reply you saw: once the flow has taken your next message, that turn runs on. Anything else sent to the inbox, such as a person's [action](/agents/#steering-and-interrupts) a host sent or a tool's note, stays sent |
| Ctrl-C | Stops the reply you saw, as Esc does. A second Ctrl-C within 2 seconds, or one at the prompt, cancels the run |
| `/exit`, `/quit` or Ctrl-D | Ends the chat once the flow has read your lines |

Lines you type or paste while the flow replies wait, in order, for the next prompt.

A tool call that moves to the [background](/agents/#background-calls) reports back on its own: when
its note comes, the flow moves as it would for a line, and its reply prints with nothing typed.
Ending the chat (`/exit`, Ctrl-D, or Ctrl-C at the prompt) ends a chat loop's run, and the run's
end cancels the calls still running. A chat that stops while its run still waits (on a signal, a
failure, or another input the run waits on) detaches them instead: `yian run --resume LOG` then
gives each one a note that its outcome is unknown, or picks a resumable one back up. Without a
chat, `yian run` exits once the run returns, and the calls still running end with the process; the
next resume treats them the same way.

A chat that stops prints `continue with: yian run --resume LOG`; run it on a terminal to go on.
When the run can't go on, say because one of its memories was moved, the command says why.

### Memory

`yian run` binds each [memory](/memory/) input. An input with no `--memory` flag gets its default
memory, kept per project: `~/.yian/memory/<project>/<flow id>/<input>`, a folder, or a `.db` file
for a VectorDBMemory. `<project>` is the flow file's folder name and a hash of its path, so each
project keeps its own. The first run makes the memory and says so on stderr:

```text
memory lessons: support-29f8843f/answer/lessons at /home/ada/.yian/memory/support-29f8843f/answer/lessons (new)
```

- `--memory NAME=PATH` binds input `NAME` to a folder of your own, or a VectorDBMemory input to a
  `.db` file. Inputs given one path share one memory.
- A default needs the flow's `id:` to be a plain name; otherwise bind each memory with `--memory`.
  An `Optional` memory input stays unbound without a flag.
- A FileMemory folder can't be `/`, your home folder, or a folder that holds `~/.yian`: binding
  adopts a folder's files, and a reset deletes them.
- A new VectorDBMemory needs an embedding model: `--embedding provider/model`, else
  `YIAN_DEFAULT_EMBEDDING`, else the one [`yian config embedding`](#yian-config-embedding) saved.
  An existing store keeps its own; [`yian memory reembed`](#yian-memory) changes it.
- `yian chat` binds the memories of the flows its assistant runs to their defaults, and takes no
  `--memory`.

### Skills and MCP servers

When an agent in the flow grants skills, `yian run` reads skill folders, and the first folder that
has a name wins:

1. `~/.claude/skills`, then `~/.agents/skills`;
2. `.claude/skills`, then `.agents/skills`, in the current folder and each parent up to the git
   root.

An invalid skill is skipped with a `warning:` line. A flow that grants a skill none of the folders
has fails before it starts.

When a flow names a tool that isn't built in, `yian run` reads MCP servers from
`~/.yian/mcp.json`, when it exists, then from each `--mcp-config` file; a later entry with the same
name replaces an earlier one. An agent grants every server with `tools: [mcp]`, or one by its name.
A server starts when an agent or a TOOL node first uses it, and stops when the run ends or waits, as
a chat does after each turn. See [Agents](/agents/#mcp-servers) for the file format.

A server that doesn't start doesn't stop the run: its agents go on without its tools. `yian run`
says so on stderr, once per server, unless you pass `--quiet`:

```
warning: MCP server 'notes' didn't start: SdkError: Connection closed; server stderr: NOTES_TOKEN is not set
```

It is what the [run log](/reference/#run-log-records) holds of the failure, on one line and with
control characters shown (`^[` for ESC); a long one is cut in the middle. A server whose tools
clash with other tools by name, or are more than the model's provider takes, gets a line too, with
what to change, and so do the tools that no agent can be offered. A chat prints each line once, and
again if the server fails after it had worked.

### Output and progress

- The output goes to stdout: a string as it is, any other value in text form (`true`, `[1,"a"]`,
  `{"k":"v"}`).
- The banner (the flow's name, version and description) and per-node progress go to stderr. Each
  node shows a spinner, then `✓ node` or `✗ node` with the error below. Each line ends with how
  long the node has run (`✓ frame [5s]`). Off a terminal, only the finished lines print. When more
  nodes run than the screen has rows, the last spinner line counts the rest (`… and 17 more
  running`). A `console` line from a CODE body prints on its own line above the spinners.
- Warnings print as `warning: <message>` lines on stderr.
- Colour is used only on a terminal, and never when `NO_COLOR` is set.
- On a terminal, escape sequences and control characters other than newlines and tabs
  are dropped from model, tool and run output, and BIDI embeddings, overrides and isolates show as
  their code points (`\u{202e}`). In text from a flow file, a file name or a run log (the banner, a
  flow's source in an error, paths, run and node ids, `yian config check` lines) control
  characters show instead (`^[` for ESC, `^G` for BEL), and BIDI and other invisible characters
  as their code points. A CODE body's `console` output prints as it is. Piped or redirected output
  keeps every byte.

A load error shows where the flow broke: the lines around it, the line marked `❱`, and the message
below. A span of more than 10 lines shows its first and last 4 lines around a `⋮ N lines` row, and
a line wider than the terminal (200 columns when stderr isn't one) is cut with `…` around the error.
A runtime error points at the line it came from the same way. Add `--engine-trace` only to debug
yian itself.

### Stopping a run

A signal (SIGINT, SIGTERM, SIGHUP) or Ctrl-C at an `ask` prompt stops a run: `cancelled by user`,
exit 130. Once the log exists, `yian run --resume` continues it. A second signal ends at once.
With `--json`, killing `yian` in a way it can't catch (SIGKILL, an out-of-memory kill) stops the
run too; if it hasn't stopped 5 seconds later, its process ends and the run reads `crashed`.

While an OpenAI sign-in's token is being refreshed, the process ends only once the new token is
saved, as losing it would lose the sign-in. That can take up to a minute after the last refresh went
out, and a line on stderr says so. If the new token can't be saved, another line says why; you may need to sign in again. This
holds for every command, `yian chat` among them.

## yian chat

`yian chat` opens a chat with yian's assistant. It finds, reads, checks, writes and runs the flows
in the folder you start it in, and answers questions from these docs. Give it a flow to talk about
that flow; start it from the flow's folder, since it reaches no file outside it.

```sh
yian chat
yian chat hello.yaml
```

| Flag | Value | What it does |
|---|---|---|
| `FLOW` | path | A flow `.yaml` you want help with |
| `--log` | path | Where to write the chat's run log. The path must not exist, and its folder must |
| `--connection` | name | [Connection](/models/#connections) for the assistant and its flows, when they set no connection and no other provider |
| `--provider` | name | Provider for the assistant and its flows, when they set none |
| `--model` | name | Model for the assistant and its flows, when they set none |
| `--resume` | | Picks an earlier chat in this folder and goes on from it |
| `--continue` | | Goes on from the latest chat in this folder |
| `--engine-trace` | | On a failure, also print the engine's stack trace |

It needs a model: set one with `yian connection add`, or pass `--connection`, or `--provider` and `--model`.
A chat going on from an earlier one keeps the connection and model that chat chose with `/model` or `/provider`, unless you
pass one of those flags, and puts the lines that chat had no reply to in the box. A chat stays on the connection it starts with: a default you change meanwhile is for the
next chat, and for the flows the assistant starts from then on. A resumed chat also keeps the earlier chat's images: yian copies them into the new chat's run folder, and
if one can't be read, it stops with `chat failed` before the chat starts. A chat whose `--log` is
outside `~/.yian/runs` can't be resumed. After its first
reply that isn't stopped, a new chat names itself in a few words with one more call to the reply's model, its input
cut to 2,000 characters; `/resume` lists the chats by
name and searches their names and first lines as you type, as `/model` and `/provider` search
theirs. Off a terminal, or with `NO_COLOR`, it prints plain lines and numbered lists.

| Key | What it does |
|---|---|
| Enter | Sends the line. During a reply, the assistant reads it before its next step |
| Alt+Enter, or Ctrl-X then Enter | During a reply, queues the line for the next turn. Elsewhere, sends it as Enter does. On macOS, Terminal.app and iTerm2 send Option+Enter as a plain Enter unless Option is set to act as Meta (or Esc+), and Windows Terminal takes Alt+Enter for full screen: use Ctrl-X then Enter there |
| ↑ on the box's first row | Takes the queued lines back into the box, each on a line of its own, before what it holds |
| Esc | Takes back the lines you sent or queued that the assistant hasn't read yet, and stops the reply. What you did yourself, such as a `/model` choice, stays sent, and the flows' reports wait for your next line |
| Ctrl-C | Stops the reply, and the flows' reports wait for your next line; the lines you queued start the next turn. A second Ctrl-C within 2 seconds, or one at the prompt, ends the chat |
| `/` | Lists the commands |
| `/model` | Picks the model of the next replies, and of the flows the assistant starts after it, from those of your saved [connections](/models/#connections), each shown as `connection/model` |
| `/provider` | Picks a provider, then one of its connections, saved or from the environment (`env:...`), then a model. Or adds a connection, as `yian connection add NAME --provider P` does, on a terminal. A provider's first is named after it when the saved logins can be read; any other asks for a name, and never replaces a saved one. Its key is always typed: one in the provider's variable serves as its `env:...` connection and is never saved. An `OPENAI_API_VERSION` it can't save is ignored, saying why, and the version is asked for |
| `/resume` | Ends this chat, as `/exit` does, and goes on from an earlier chat in this folder in a new one; its waiting flows stay as they are |
| `/exit`, `/quit` or Ctrl-D | Leaves the chat. The lines you queued are taken back and printed as `(not sent: ...)` |
| Ctrl-L | Rerenders the screen |
| ↓, ↑ | Move between the box and the list of running flows under it |
| Enter on a flow | Opens its view (see [A flow's view](#a-flows-view)) |
| Esc in the list | Goes back to the box |

A long paste shows as a token such as `[Pasted text #1 +40 lines]`; the assistant gets all of it.

A queued line shows above the box as `queued: ...` until a turn reads it. Once the reply ends, the
next turn reads every queued line, in the order you sent them, with any lines the reply didn't
read. To move one into the running reply, take it back with ↑ and press Enter; to delete one, take
it back and delete its line. A command such as `/model` entered during a reply runs once the reply
and the queued lines' turn end, and a line can't be queued after it until it has run.

Esc and a key typed within 50 ms of it read as Alt and that key, as a terminal sends Alt+key. Under
tmux, an `escape-time` of 500 ms (the default before tmux 3.5) merges them before yian sees them,
so a quick Esc then Enter queues the line: add `set -sg escape-time 10` to `~/.tmux.conf`.

What you do yourself, such as choosing a model with `/model`, reaches the assistant as your action,
signed `the user`. It starts no reply: the assistant reads it with your next message, and a
compaction keeps who said and did what.

### When the chat's connection is lost

When the assistant's [connection](/models/#connections) is gone or is another one now, another provider's than
when you picked its model included, or your saved logins can't be read, even as its run starts, a chat at a terminal
sends nothing, says so and stays open:

- Enter tries again, for when you have put it right.
- `/model` offers the models of every connection, the environment's too, and `/provider` can add one. A model marked
  `finishes this turn` answers the line the chat stopped at: its connection has the lost one's provider and login
  method, and it is the turn's model, or, when the chat chose none, the lost one's own and that connection's. Another
  model of such a connection finishes the turn too, with the turn's model, then answers your next lines. With any
  other, the chat goes on in a new run, as `/resume` does, with what your flows reported, and your lines that had
  no reply are in the box again for you to send; an image in one isn't kept. A new run ends the flows still
  working and leaves those that wait with no chat to answer them, so the chat names them and asks first. With the
  saved logins unreadable, `/model` and `/provider` only say so.
- A line you type isn't sent. It is in the box again once the chat goes on.
- Esc stops the reply and ends the turn there, without the lost login, even after the reply called its model and
  tools, and the chat isn't named on it. Your next line needs a connection again: pick one with `/model` first.

Once a connection has finished the turn, it stands in for the lost name in that run. Picking a model of a login
you add again under that name later moves the name to it, from your next line, even if it is another provider's or
logs in another way. If the login is removed before your next line, the chat stops there, as above; `/exit` then
leaves the name where it was, saying why.

`/exit` leaves the chat. `yian chat --resume` goes on from it later, on the connections you have by then, unless it
stopped as it started. Off a terminal, the chat ends at once. Logins `yian chat` can't read before its run starts
end it with `chat failed`.

### What the assistant can do

| Tool | What it does |
|---|---|
| `list_flows`, `read_flow`, `read_docs` | Lists the flows in the folder, reads one, or reads a page of these docs |
| `check_flow` | Loads a flow or a draft without running it, as `yian check` does, a flow template included |
| `write_flow` | Writes a flow that passes `check_flow`, a flow template included, once you approve |
| `flows_start` | Starts a flow or a draft in the background, once you approve |
| `flows_status`, `flows_wait`, `flows_answer`, `flows_message`, `flows_interrupt`, `flows_close_inbox`, `flows_stop` | Follows, answers, messages, interrupts or cancels a flow it started |
| `flows_approve` | Approves or refuses a tool call a flow it started holds for approval. Nothing checks its approvals here, so it is always refused and asks you instead |
| `report_issue` | Reports a problem with yian (see [Reporting a problem](#reporting-a-problem)) |
| `author_flow` | Builds or reworks a flow with you (see [Building and reviewing flows](#building-and-reviewing-flows)) |
| `review_flow` | Reviews a flow for security, reliability, cost and clarity |
| Your MCP servers' tools, `<server>_<tool>` | Every server enabled in `~/.yian/mcp.json`. Nothing asks you before each call |

It also has the `composing-agents` skill, yian's guide to writing flows.

`yian chat` reads `~/.yian/mcp.json` once, as it opens. If the file has an error, or the
[package MCP needs](/agents/#mcp-servers) isn't installed, the chat prints a warning and goes on
without your servers. A server that doesn't start, or is named like one of the assistant's own
tools, is left out: the chat prints [a warning](#skills-and-mcp-servers), and the assistant gets a
note. The chat also warns of a server that an agent of a flow it starts doesn't get, unless it has
said so already.

### Approvals

A write shows its diff on a card, and a start shows the inputs and what the flow can do; each
waits for you. "Always approve this flow in this chat" lets it start again without asking until the flow
or its code changes. Off a terminal nothing is approved. `report_issue`, `author_flow` and
`review_flow` start without a card, but anything they write, run or file asks on its own.

A card opens with a choice selected, which Enter takes once the card has been on the screen for 0.75
seconds; one pressed sooner starts that time again. Text moves to the choice it begins, and one that
begins none, or several, selects nothing: `no, wait` and Enter approves nothing.

When a card opens over a line you are typing or a row of the run list, or you press any other key in
its first 0.75 seconds, nothing is selected. Only the arrow keys then choose, and the first one goes to
the last choice, which rejects. The line stays in the box as it was, and the rest of it is ignored.

`yian chat` has no approval for each tool call: the assistant's MCP calls run without one. To narrow
what a server offers, give its `mcp.json` entry a `"tools"` list, `{"allow": [...]}` or
`{"deny": [...]}`; `"disabled": true` keeps it from every run.

The flows the assistant starts get the same servers as the tool set `mcp`, and nothing asks before
their calls either. So the start's card is where you control them: it names the MCP servers the flow
can reach.

### Flows the assistant runs

A flow the assistant starts runs in the background. Each time it pauses or ends, it reports to the
assistant in a message signed by its label, `<flow> r<n>`: what it asks, the tool calls it holds
for approval, what it said or heard from someone else, and how it ended. The chat shows each report
as a card, and the assistant reads it at once.

From your Esc or Ctrl-C until your next line, the reports wait. The ones the assistant hadn't read
yet are taken back, so the stopped reply doesn't start again on them, and each one that waits is
shown as `(waiting for your next message: ...)`. Your next line sends them first, and the
assistant reads them with it. `/exit` holds them too, and never lets them go: it prints each as
`(not sent: ...)`, as it does a report that comes while the chat closes. Esc never puts a report
in the prompt.

The flow loads with the chat's folder as its code root, so its CODE steps and tool modules import
only files inside it ([Imports under a code root](/code-and-tools/#imports-under-a-code-root)).
The assistant relays a flow's questions to you and sends your answers back, or you answer them in
the flow's view. Its messages to the flow are signed `yian-chat`, so it sends them only to an
input that can hold a `Message`, such as `Inbox(Message)`: an `Inbox(str)` input couldn't tell who
wrote them, and the assistant is told so. The keys the flow's agents need must already be
set, and its memory inputs get their default memories (see [Memory](#memory)). Its log is
`~/.yian/runs/<chat run id>-r<n>/log.jsonl`. It reports to the chat's inbox, signed `<flow> r<n>`,
and records each message, answer, interrupt, close and stop as the assistant's. A try that
`author_flow` runs is that run's own child, so its log is
`~/.yian/runs/<chat run id>-r<n>-r<m>/log.jsonl`; it reports to the assistant too. These names are
how `yian chat` tells a chat from its flows: `/resume` lists only runs whose id has no `-r<n>`
ending, and a chat's flows are the runs whose id is the chat's with `-r<n>` endings.

When you ask the assistant to stop what a flow is doing, it interrupts the flow on an inbox: it
takes back its own messages the flow hasn't read, then cuts the steps reading the inbox now. When
no step reads it, as when the flow waits for a message there, there is nothing to interrupt, and
the flow's next step runs as it would have. The flow goes on; to end it, ask the assistant to stop
it.

When a connection a flow uses is gone or was replaced, or your saved connections can't be read, the flow is
`stopped`, and its view says why. Once that is put right, a message to the flow has it try again; for a flow
that takes none, leave the chat and resume it from its log.

### A flow's view

Enter on a flow in the list opens its view: its progress, each message sent to it and who sent it,
its log, and a box under a strip of its inboxes, the questions it waits on and the tool calls it
holds for approval. There you use the assistant's own tools (`flows_message`, `flows_answer`,
`flows_interrupt`, `flows_close_inbox`, `flows_stop`, `flows_approve`) yourself. The flow gets your
words as you typed them, signed `the user, via yian-chat`, so only on an inbox that can hold a
`Message`, and its log records each as yours, relayed by the chat. The assistant gets each as your
action, signed `the user`, that starts no reply: it reads them in its next turn, whatever starts it.
The view shows what each did, or why it was refused, and a refused message goes back in the box. A
question or held call leaves the strip once it is settled, and when one you picked was settled
elsewhere, the view says so. What you had typed for it stays in the box, and takes a second Enter to go
to the next one. While the flow works, the one you picked stays picked, and Enter on it waits until the
flow does. Once the flow has ended, the view says so in place of the box.

| Key | What it does |
|---|---|
| Tab, Shift-Tab | Picks what the box goes to: an inbox, a question or a held call |
| Enter on an inbox | Sends the box's text to it. An inbox that can't hold your signed words, such as an `Inbox(str)`, takes only the host's: the view says so and keeps the text |
| Enter on a question | Answers a `prompt:` ask with the box's text, read by the type in its `output:`, which the box names: a number, `yes` or `no`, a date, or JSON for a list or a record. Text that doesn't fit stays in the box, and the view says why. As in [`yian run`](#answering-questions), Enter counts once the question has been there for 0.75 seconds |
| Enter on a form (`questions:`), a question that wants a `Literal`, or an agent's question with options | Opens the chat's question card in place of the box. Esc closes it and brings the box's text back. Its menus work as [those of `yian run`](#answering-questions), and it asks again for an answer that doesn't fit |
| Enter on a held call | Shows the whole call on a card in place of the box: what it acts on, as its tool tells the check, else its arguments, then your reason, the box's text. `a` approves it and `r` refuses it; any other key leaves it held. A card too big for the screen approves nothing, nor does an `a` typed as the card opens, or just after Esc or a resize. A host that gates its runs shows held calls here; `yian chat` doesn't |
| `/close` | Closes the inbox picked once you press `y`: the flow reads no more from it |
| `/stop` | Stops the flow once you press `y`: its run ends |
| Esc while the flow runs | Interrupts it on the inbox picked: takes back your messages it hasn't read, which return to the box, then cuts the steps reading the inbox now. When no step reads it, there is nothing to interrupt |
| Esc at rest, or Ctrl-C | Goes back to the chat |

Keys in the view reach only the flow: Esc there never stops the assistant's reply. While an
approval or a question of the chat waits behind the view, the view says so, and Ctrl-C goes back
to it.

### Building and reviewing flows

For a new flow or a major change the assistant runs `author_flow`, which asks you through the
assistant and goes step by step; small edits it makes with `write_flow`.

1. **Goal**: what the flow is for, its inputs and output, and what "done" means.
2. **Contract**: types, nodes in outline, sample inputs and the path, which you confirm.
3. **Draft**: written with the `composing-agents` skill.
4. **Check**: fixes load errors, and each `call:` name the check finds close to one the flow
   defines (`gret` for the def `greet`); three tries at most.
5. **Review**: runs `review_flow`.
6. **Try**: runs the draft on the samples once you approve; skipped after a high-severity security
   finding or for a flow with an inbox input.
7. **Refine**: you refine again (five rounds at most), write it, or stop.
8. **Write**: `write_flow`, with its card.

`review_flow` lists findings, most severe first, each with a severity, the node, the problem and a
fix, in four areas: security, reliability, cost and clarity.

### Reporting a problem

When yian does something unexpected, the assistant offers to report it. `report_issue` drafts the
report, asks you for what's missing, and replaces what looks like a secret with `[redacted]`. A
card then shows the report and the ways to file it that work on your machine:

| Choice | What it does |
|---|---|
| File it with gh | Runs `gh issue create` |
| File it with GITHUB_TOKEN | Files it with your `GITHUB_TOKEN`; the assistant never sees it |
| Open a prefilled link in the browser | Gives a filled-in link to GitHub's new-issue page |
| Save it only | Saves the report only |
| Cancel | Files and saves nothing |

Save it only is preselected. Every choice but Cancel saves the report to
`~/.yian/reports/<time>.md`. Never paste a password or token into the chat: the model reads it
and the run log keeps it. If you did, revoke it.

### Leaving the chat

When the chat ends, running flows are cancelled. A flow left waiting or stopped prints its log:

- waiting on a timer (a `sleep` or a timeout): `yian run --resume LOG` continues it;
- waiting on an answer or a message: it can't be continued outside the chat;
- stopped: `yian run --resume LOG` continues it once its connection works again, or, for an agent's
  connection, on another one with [`--rebind`](#when-a-connection-is-lost).

The chat itself can't be resumed.

## yian check

`yian check` loads each flow and runs none of its code. Use it in CI or before you run a flow.

```console
$ yian check brief.yaml review.yaml
brief.yaml: ok
review.yaml: ok
```

| Flag | Value | What it does |
|---|---|---|
| `FLOWS...` | paths | The flow files to check |
| `--root` | dir | Load each flow, its `uses:` imports, its CODE files and the files it includes only from inside this folder |
| `--fill`, `--fill-file`, `--fill-id` | | Fill one flow template, as [`yian run`](#filling-a-flow-template) does |
| `--json` | | Print one JSON document |

A flow that doesn't load prints its path and the located error on stderr, and the command exits 1.
A [library](/flows/#library-files) is ok when every def loads.

A [flow template](/flows/#flow-templates), a file with a hole still open, is ok when its YAML, its
holes and their places, and its chain of fillings check: each file found, pins, each hole filled
once, each name a hole. Nothing is compiled. Its open holes are listed in name order:

```console
$ yian check shared/sops/triage.yaml
shared/sops/triage.yaml: ok, a flow template; open holes: company, llm, tools
```

A filled flow is checked in full, then each hole is listed in name order with the file and line
that filled it, `--fill` for a `--fill` value:

```console
$ yian check acme/people/kai/sops/triage.yaml
acme/people/kai/sops/triage.yaml: ok
  company  acme/sops/triage.yaml:7
  llm      acme/sops/triage.yaml:6
  tools    acme/people/kai/sops/triage.yaml:4
```

The fill flags check one flow; with several, they are a usage error.

A host or MCP tool is looked up only when a run starts, so a misspelled `call:` name loads. The
ok line lists the tools its `call:` names leave for run start, each with its node (a `call(...)`
by its site, a library's node under its def's name) and the closest name the flow defines, if
one is close. Each name and hint shows once, tools with a hint come first, and past five the rest
are counted:

```console
$ yian check flow.yaml
flow.yaml: ok; checked at run start: gret (node 'n'; did you mean the def greet?), {github: search} (node 'm')
```

With `--root DIR`, each flow and each `uses:` import must be inside `DIR` (`compose.outside_root`
otherwise), a `uses:` ref loads only from the importing file's folder, resolved as `yian run`
resolves it (an absolute ref too), and a flow that sets
`system.paths` is refused. Each `./file.ts:fn` CODE reference and each file an
[`!include`](/agents/#prompts-in-files) reads must resolve inside `DIR` too, symlinks followed, as
with `loadFlow`'s `codeRoot`; one outside fails with `compose.load`. A flow template is held to the
same rules: each file of its chain of fillings must be inside `DIR`, and a flow template that sets
`system.paths` is refused. A `--fill-file` is input, as `--inputs` is, so `--root` doesn't
confine it.

With `--json`, `flows` holds one result per argument, in order. A flow that loads gives its `id`,
`name`, `description`, `inputs`, each input with its `type` (cut when very long), `required` and
`has_default`, and `run_start_tools`, each with its `node` path, `site`, `name` and `hint`. `site`
names the call when it isn't the node at `node`: a `call(...)`'s site, or the `map` or `loop` that
runs the tool (`map node 'm'`, and `node` is the map's path); otherwise it is `null`. `hint` is
`{what, name}`, such as `{"what": "def", "name": "greet"}`, or `null` when nothing is close. Every
ok result has `template` and `holes`: `holes` lists each hole in name order as `{name, filled_by}`,
where `filled_by` is `{file, line}`, `{"file": "--fill", "line": null}` for a `--fill` value, or
`null` while the hole is open. A flow template's result is only `path`, `ok`, `template: true` and
`holes`. A flow that doesn't load gives `diagnostics`:

```json
{"format":"yian.cli.v1","flows":[{"description":null,"holes":[],"id":"brief","inputs":[{"has_default":false,"name":"topic","required":true,"type":"str"}],"name":"brief","ok":true,"path":"brief.yaml","run_start_tools":[],"template":false}]}
```

## yian status

`yian status LOG` reports where the run in a run log stands. It only reads the log, so it works
while the run is going.

```console
$ yian status ~/.yian/runs/4f1c/log.jsonl
status: crashed
in flight: draft
crashed attempts: draft=1
unread: notes 14 from user Ada, notes 15
```

| Status | Meaning |
|---|---|
| `running` | A process is writing the log now |
| `succeeded`, `failed`, `cancelled` | The run ended |
| `waiting` | Every unfinished node waits on a take, a sleep or a host call |
| `stopped` | A signal or the host stopped the run, or a [connection](/models/#connections) an agent or a memory needs was gone; `--resume` continues it, once the connection is back or, for an agent's, with `--rebind` |
| `crashed` | The process ended mid-run; `--resume` continues it |
| `unstarted` | The process ended before the run's inputs were recorded; `--resume` refuses it, so delete the log and start the run again |

`unread` lists the messages no take or agent has read yet, which `withdraw` would take back: each
one's inbox, seq and who sent it, when its send said. An ended run has none.

For a `stopped` run, `stopped by` says what stopped it: `signal`, `callback` (a host's own code), or
the connection and how it failed, such as `connection work (provider.connection_missing)`; `work` is the name
`--rebind` takes. A line that ends with `, for memory cases` is that memory's, which no rebind helps.

With `--json`, the document has `unread` as `[{inbox, seq, by}]`, `stop` as
`{reason, connection, code, memory}` (`null` for a run that isn't stopped), and also `ready` and `wake_at`.
`ready` is `true` when a waiting node can wake now: every call it waits on is settled, a call a
host's [`beforeToolCall`](/embedding/#gate-tool-calls) held is answered, closed or released, or an
interrupt stops it. `wake_at` is the earliest deadline a waiting node waits on, or `null`. Once
`wake_at` has passed, `--resume` runs on too, though `ready` stays `false`. A log it can't read
exits 1.

`yian status` with no `LOG` lists the runs in `~/.yian/runs`, oldest first: run id, status, start
time and flow file. It first updates the run index, `~/.yian/runs/index.sqlite`, which is rebuilt
from the logs and safe to delete; a damaged one is rebuilt with a warning. While another `yian`
holds the index longer than 5 seconds, it lists what the index holds, after `warning: run index is
being updated; listing may be stale`. `yian run` adds only its own run to the index. With `--json`,
each run also has its end time, result (`null` unless it succeeded), token counts and `memories`,
each memory it was bound to by input, identity and type.

A run whose log yian can't read from record N on shows `unreadable at seq N`; `yian status LOG`
says what is wrong. So does a run folder named for another run, such as a copy of one. With
`--json`, it has `unreadable: {seq, reason}` (`null` for other runs).

## yian memory

`yian memory` reads and changes the memories `yian run` keeps. Name a memory as `FLOW NAME`, the
default memory of input `NAME` of the flow file `FLOW`, or with `--at PATH`, a memory's folder or
`.db` file. A change it makes is yours: history shows it as `user` and your user name.

For a flow run with `--fill-id ID`, add the same `--fill-id ID` to `FLOW NAME`; as with `yian run`,
`FLOW` must have a hole open. A `FLOW` that is a [flow template](/flows/#flow-templates) is read,
not filled: its id, or the `--fill-id`, and `NAME`'s type name the memory.

```sh
yian memory list
yian memory show answer.yaml lessons
yian memory history answer.yaml lessons --limit 5
yian memory undo answer.yaml lessons 2001c567d78a491facd383297e13fc6b/add
yian memory edit --at ./memory/lessons --file notes/math.md
yian memory erase answer.yaml lessons MEMORY.md --text 555-0100
yian memory edit triage.yaml cases --add "Ask for the order id first." --fields '{"title": "refunds", "tags": ["billing"]}'
yian memory reembed triage.yaml cases --embedding openai/text-embedding-3-large
yian memory show shared/sops/triage.yaml notes --fill-id acme_cli
```

| Command | What it does |
|---|---|
| `list` | Lists the memories under `~/.yian/memory`, each with its identity, type and location |
| `show` | Shows where a memory is, its size and its recall. `--all` also prints every file, or every item |
| `history` | Lists the last changes (`--limit`, 20 by default), newest first, each with its id and author |
| `undo CHANGE` | Undoes the change with that id |
| `edit` | Opens a file (`--file`, the index by default) in `$EDITOR`, and applies what you save. A VectorDBMemory takes `--add TEXT`, `--id N` with `--text TEXT`, or `--delete N` instead; `--fields JSON` gives a typed item's fields |
| `erase TARGET` | Erases a file, or with `--text` that text in it, or a VectorDBMemory's item `TARGET`, from the memory and its history |
| `reset` | Empties a memory and its history, keeping its identity |
| `reembed` | Embeds a VectorDBMemory's items again with the `--embedding` model, which the store then keeps |
| `compact` | Rebuilds a VectorDBMemory's file, giving back the space deleted items took |

- `erase` and `edit --delete` first list the runs on this machine that used the memory, and `reset`
  the unfinished ones; then each asks. `--yes` doesn't ask, and off a terminal it is required. A
  `no` exits 1.
- `edit --id N` and `--delete N` take `--if-version V`, the item's version as `show` gave it; a
  newer one is a conflict.
- An erase doesn't reach run logs, which can hold copies of the text: delete those yourself.
- `reset` refuses while a run is running on the memory. A waiting, stopped or crashed run resumes
  with the emptied memory.
- An edit or undo that conflicts with a change made meanwhile changes nothing and exits 1; a
  FileMemory edit keeps your text in a copy and says where.
- Every command takes `--json`.

## yian connection

A connection is a saved login with a name of its own, so one provider can have several: a work key
and a personal one, say. Each has its provider, endpoint and default model.

```sh
yian connection add work --provider openai --api-key-env WORK_OPENAI_KEY --model gpt-5.5
yian connection add me --provider openai --login device
yian connection list
yian connection check work
yian connection default me
yian connection rename me home
yian connection remove work
```

### Add a connection

```console
$ yian connection add work --provider openai --api-key-env WORK_OPENAI_KEY --model gpt-5.5
Using the openai key in WORK_OPENAI_KEY
Saved connection work: openai, api_key, model gpt-5.5, endpoint https://api.openai.com/v1
Default connection: work
```

A name is 1 to 32 lowercase letters, digits and hyphens. One that looks like an API key, or is or holds
a [key or a header value yian has](/models/#connections), is refused, as run logs show names. A provider's name needs no `--provider`:
`yian connection add anthropic`. Off a terminal, give every value the command would ask for.

| Flag | Value | What it does |
|---|---|---|
| `--provider` | name | The provider. Default: `NAME` when it is a provider's, else a prompt |
| `--method` | `api_key`, `subscription` or `none` | How it signs in: a ChatGPT `subscription` is OpenAI's, and `none` is for `ollama` and `vllm`. Default: what the other flags need, or the provider's only one, else a prompt |
| `--login` | `browser` or `device` | How to sign in to a subscription. `device` works over SSH |
| `--api-key-env` | name | The variable holding the API key. Default: the provider's own, such as `ANTHROPIC_API_KEY`, else a hidden prompt |
| `--model` | name | The default model (for azure, the deployment name). Prompts when left out |
| `--endpoint` | URL | Where its calls go. Default: the provider's base-URL variable, such as `ANTHROPIC_BASE_URL`, else its own endpoint |
| `--organization`, `--project` | id | OpenAI API key only: the ids sent with each request |
| `--api-version` | version | Azure only: the API version its calls send, such as `2025-03-01-preview`. Default: `OPENAI_API_VERSION`, else a prompt |
| `--header` | `NAME=VARIABLE` or `NAME` | An extra request header saved with the key, its value read from `VARIABLE` or a hidden prompt. Repeat it for more |
| `--default` | | Make it the default connection, and its provider's |
| `--auth-file` | path | Use this file instead of `$YIAN_AUTH_FILE` or the default (see [Files and folders](/reference/#files-and-folders)). Its folder must be yours, mode `0700` |
| `--json` | | Print one document, or JSON lines with `--login device` |

- No flag takes a key or a header's value: they come from a variable or a hidden prompt. An endpoint or
  a `--header` that contains the key is refused, as run logs show both.
- The model is checked before anything is saved: the endpoint lists it, or it answers one short
  prompt. Until then the login is in a private folder beside the saved file, which is removed even
  when the check fails or is stopped. If the process is killed, the next sign-in or change to the saved
  logins removes it. On some disks, such as a network one or a container's own root, that works only until
  the machine restarts, and only from that machine: otherwise [it goes an hour
  later](/embedding/#pass-your-own-connections). `yian connection remove --all` removes it at once.
- A connection keeps the endpoint it is saved with: runs call that one whatever the provider's
  variable says later, so a key goes only where it was checked.
- An endpoint sent a key must use `https`; plain `http` works only for `localhost`, `127.0.0.1` and
  `[::1]`. Without a key, it works for any host. No endpoint can have a user name, a query or a
  fragment, or a host no URL can hold, such as `10.0.0.300`. For an Ollama server behind a password, don't save a connection: set `OLLAMA_BASE_URL`,
  and give runs `--provider ollama` and `--model`.
- Adding a name again replaces its connection, if the provider is the same. It keeps its id, so
  unfinished runs on it can go on, unless its endpoint, organization, project, header names or
  subscription account changed. If you put in another account's key, remove the connection first.
- An Azure connection saves its API version, also one from `OPENAI_API_VERSION`: 1 to 64 letters,
  digits, dots, hyphens and underscores, not shaped like a key, with no 16 hex digits in a row. Another
  one keeps the id, and unfinished runs send it from their next call. A key or a header value that another
  connection's API version holds is refused, as `list` shows it. A yian older than this calls a file that
  holds one malformed: keep the file. From this yian on, a file a later yian wrote is refused as
  `Credential storage at F was written by a newer yian`.

### Check a connection

```console
$ yian connection check work
Connection work: its endpoint lists 84 models, gpt-5.5 among them
```

`check` asks the connection's endpoint, with its saved key or sign-in, for its models. If they don't
include the connection's model, or can't be listed, the model must answer one short prompt. A listed
model isn't asked, so a host that lists its models to anyone, such as OpenRouter, doesn't show that a
key works. `--model` checks another model, and for Azure, `--api-version` another API version, which
isn't saved; the line names the version asked with. A failed check exits 1.

It saves nothing, except the new token when an OpenAI sign-in is due for a refresh. If you press
Ctrl-C during the refresh, `check` ends once the new token is saved, which can take up to a
minute. A second Ctrl-C doesn't end it sooner. `check` takes `--auth-file` and `--json` too.

### The default connection

The first connection you add is the default, and each provider's first is that provider's default.
An agent that names a provider uses its default, and one that names neither a
[connection](/models/#connections) nor a provider uses the default.

`yian connection default NAME` makes `NAME` both. With `--provider-only` it becomes its provider's
default alone.

`add`, `default`, `rename` and `remove` each say which connection runs use now. They count your environment:
`YIAN_DEFAULT_CONNECTION` overrides the saved default.

### List, rename and remove

`yian connection list` shows the saved connections, then the environment's: one for each provider key
that is set, and the local `ollama` and `vllm` servers. Each is named `env:` and its variable. No
secret is printed. An Azure connection shows its API version, or the one `OPENAI_API_VERSION` gives it
when it has none. `--json` adds each connection's id. An `env:` connection's id is derived from its
key, so use a long random key, not a password you chose.

`yian connection rename FROM TO` changes only the name: the defaults follow, and unfinished runs on
the connection can go on. Change `YIAN_DEFAULT_CONNECTION` yourself if it holds the old name.

After `yian connection remove NAME`, no other saved connection becomes a default in its place. Runs
on its provider then use the provider's key in your environment, if one is set, and `remove` says so.
`yian connection remove --all` deletes the whole file, its default embedding model included, and
works on a file yian can't read. If the path is a symbolic link, only the link goes. It also deletes
what unfinished sign-ins to that file left. `list`, `rename` and `remove` take `--auth-file`, and all but
`rename` take `--json`.

## yian providers

`yian providers` lists each supported provider, the login kinds `yian connection add` can save for
it (`api-key` is its `--method api_key`), and the variable its API key is read from.

```console
$ yian providers
openai: api-key, subscription (OPENAI_API_KEY)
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
```

With `--json`, `providers` holds each one's `name`, `methods` and `api_key_env` (`null` for none).

## yian models

`yian models` lists the models a saved connection or a key offers.

```sh
yian models --connection work
printf '%s' "$OPENROUTER_API_KEY" | yian models --provider openrouter
```

| Flag | Value | What it does |
|---|---|---|
| `--connection` | name | List the models this saved connection's endpoint offers it |
| `--provider` | name | List the models this provider's host offers for the key on stdin |
| `--base-url` | URL | With `--provider`: list this host instead of the provider's own |
| `--timeout` | seconds | Time for the whole listing, above 0 (default 8, or `YIAN_MODEL_LIST_TIMEOUT_SECONDS`) |
| `--json` | | Print one JSON document |

Give exactly one of `--connection` and `--provider`. With `--provider`, the key comes from stdin,
never from the command line or the environment; an empty stdin, or a terminal, sends none. Without
`--base-url`, it asks the host that a run with the key calls: the provider's endpoint variable, such as
`OPENAI_BASE_URL`, when it is set. Azure has no model listing. A failed listing exits 1.

`--connection` refreshes an OpenAI sign-in as [`check`](#check-a-connection) does: past `--timeout` or
after Ctrl-C, it still waits for the new token and saves it.

## yian config check

`yian config check` reads an `llm_config` layer as a JSON object on stdin, and checks it as a run
would if no flow or agent overrides its provider or model. Values never appear in its
messages, and of keys only the names yian knows do, since a pasted key could be any other. A field
it doesn't know is reported at the object that holds it, with the fields that object takes; a bad
entry of a mapping, such as `openai.metadata`, is reported at the mapping.

```console
$ cat layer.json | yian config check --json
{"format":"yian.cli.v1","errors":[{"field":"openai.temperature","message":"Input should be a valid number"}],"ok":false}
```

Without `--json` it prints `ok`, or one `FIELD: MESSAGE` line per error on stderr. It exits 0 when
the layer is valid, 1 when it has errors, and 2 when stdin isn't a JSON object.

## yian config embedding

`yian config embedding` saves the embedding model a new VectorDB memory is made with when
`yian run` gets no `--embedding`. It goes in the saved-logins file, beside your logins.

```console
$ yian config embedding openai/text-embedding-3-small
saved the default embedding model openai/text-embedding-3-small
```

The provider must be `openai` or an OpenAI-compatible one, such as `openrouter` or `vllm`; its
calls use your saved API-key login or key. `YIAN_DEFAULT_EMBEDDING=provider/model` takes the saved
model's place. With no model, the command prints the default and where it comes from. yian versions
from before this command can't read a saved-logins file that holds a default embedding model.

## yian skills check

`yian skills check` loads the `SKILL.md` in each directory.

```console
$ yian skills check skills/brief skills/review
skills/brief: ok (brief)
skills/review: ok (review)
```

An invalid skill prints its error on stderr, and the command exits 1. With `--json`, `skills` holds
one result per directory, in order. See [Agents](/agents/) for the skill format.

## Machine-readable output

With `--json`, a command prints one JSON object and a newline on stdout, and nothing else there.
Prompts, the banner, progress and warnings still go to stderr. `yian connection add --login device`
is the one exception: it prints JSON lines (`code`, `waiting`, then `error`, or `done` with the
command's keys).

| Command | Document keys |
|---|---|
| `yian run` | `status`, then `output` (succeeded), `failure` (failed), or `waits` and `wake_at` (waiting) |
| `yian check` | `flows` |
| `yian status LOG` | `status`, `in_flight`, `crashed_attempts`, `ready`, `wake_at`, `stop`, `unread` |
| `yian status` | `runs` |
| `yian memory list` | `memories` |
| `yian memory show` | `identity`, `type`, `location`, `version`, `recall`, then `characters` and `files`, or a store's `count`, `retired` and, with `--all`, `items` |
| `yian memory history` | `changes` |
| `yian memory undo`, `yian memory edit` | `change`, `version`, a store edit's `item`, and a `--delete`'s `runs` |
| `yian memory erase` | `runs`, `version`, `disabled_undos` |
| `yian memory reset` | `identity`, `runs` |
| `yian memory reembed`, `yian memory compact` | `identity`, and `embedding` for `reembed` |
| `yian skills check` | `skills` |
| `yian config check` | `ok`, `errors` |
| `yian providers` | `providers` |
| `yian models` | `models` (`null` for azure) |
| `yian connection add` | `connection`, `replaced`, `kept_id`, `key_changed`, `default`, `provider_defaults` |
| `yian connection list` | `connections`, `default`, `provider_defaults`, `default_embedding`, `unusable`, `overrides` |
| `yian connection check` | `connection`, `model`, `models` and `listing_error` (one of them `null`, both for azure), `answered` |
| `yian connection remove` | `ok`, then `cleared` and `provider_uses`, or with `--all` `removed` and `unfinished_sign_ins` |

- Every document has `"format": "yian.cli.v1"`, and its keys are snake_case.
- Keys and codes are only ever added within `yian.cli.v1`. Ignore keys you don't know, and treat an
  unknown error code as a generic error.
- Message text can change; codes and keys don't.
- A float always has a fraction or an exponent (`2.0`); an int never does.
- During `yian run --json`, anything else a node writes to stdout goes to stderr.
- `yian memory show --all --json` writes its items as it reads them. If a read fails part way,
  the unfinished document's line ends, and the error document follows on the last line.

```json
{"format":"yian.cli.v1","failure":{"code":"node.execute","frames":[{"label":"fail.yaml","range":[12,7,12,57]}],"message":"Error: no greeting for Ada","node":"greet"},"status":"failed"}
```

A `failure` is a diagnostic plus `node`, the failing node or `null`. A diagnostic is `code`,
`message`, `frames` and `notes`; a frame is `label`, `range` and `note`, and `range` is
`[start_line, start_col, end_line, end_col]`, 1-based with an exclusive end column. Empty
`frames`, `notes` and `note` are left out. See [Failure codes](/reference/#failure-codes).

A command that fails without its own result prints `{"format": "yian.cli.v1", "error": ...}`
instead. `error.code` is one of the [CLI error codes](/reference/#cli-error-codes).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. Also a run that ends waiting, and `yian status` whatever the status |
| `1` | A reported problem: a failed run, a flow that doesn't load, a setup error, a bad `YIAN_*` value, a cancelled input prompt, a failed check, login or listing. With `--json`, its document is on stdout |
| `2` | A usage error: an unknown flag, a missing argument, an undeclared input or a value for an inbox input, missing required inputs off a terminal, flags that don't go together, or a `--rebind` that can't be done. The message is on stderr. With `--json`, only a refused `--rebind` and the removed `yian auth` print a document |
| `70` | A crash: an internal error, a bug in yian. Its stack is on stderr and there is no document |
| `130` | Stopped by a signal, or by Ctrl-C during the run. There is no document |

Any other exit prints no document; treat it as an internal error.

## Troubleshooting

| Problem | Try |
|---|---|
| A flow won't load | `yian check FLOW` shows the located error without running anything |
| A run stopped or crashed | `yian status LOG` shows where it stands; `yian run --resume LOG` continues it |
| A run waits | `yian status LOG --json` shows `ready` and `wake_at`; resume once it is ready or due |
| You lost a log path | `yian status` lists every run in `~/.yian/runs` |
| A memory input needs an embedding model | Pass `--embedding provider/model`, or save one with `yian config embedding` |
| An agent wrote a wrong note | `yian memory history FLOW NAME` lists the changes; `yian memory undo` takes one back |
| A model setting is refused | Check the layer with `yian config check` before you pass it to a run |
| A skill isn't found | `yian skills check DIR` shows why it doesn't load |
| A resume names a `YIAN_*` variable | Set or unset it as the message says, then resume again |
| `Credential storage at F is malformed` | Restore F from a backup, or delete it with `yian connection remove --all --auth-file F` and sign in again. An unfinished run that used F resumes once F is restored, or with `--rebind` after signing in again |
| `Credential storage at F was written by a newer yian` | Update yian. Keep F: the yian that wrote it reads it, and an unfinished run that used F resumes once yian is updated |
| `Credential storage at F holds version 1 logins` | An older yian wrote F. Delete it with `yian connection remove --all --auth-file F` and sign in again. An unfinished run that used F can't be resumed: start a new one |
