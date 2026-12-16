---
title: "Models and providers"
description: "Log in, pick a provider and model, and set connection options."
---

This page explains how yian reaches a model: saving a login, choosing a provider and model for
each agent, and setting request and connection options. yian has no built-in provider or
model.

## Log in once

Save a login for each provider you use. `yian connection add` checks the model and stores the
credential, its endpoint and the model together, as a connection with the name you give:

```sh
yian connection add anthropic --model claude-sonnet-4-5
yian connection add openai
yian connection add work --provider openai --api-key-env WORK_OPENAI_KEY
yian connection add ollama --model llama3.2:3b
```

The first one you save becomes the default, and each provider's first is that provider's default. In a
terminal, the command asks for anything you leave out; for an API key it reads the provider's key
variable or asks with a hidden prompt. `/provider` in [`yian chat`](/cli/#yian-chat) adds one too, its key
always typed.

| Command | What it does |
|---|---|
| `yian connection list` | List the saved logins and the defaults; never prints a secret |
| `yian connection add NAME` | Save or replace the login `NAME` |
| `yian connection check NAME` | Check that a saved login works |
| `yian connection default NAME` | Make a saved login the default, and its provider's |
| `yian connection remove NAME` | Delete a saved login |
| `yian providers` | List every provider, the login kinds it takes and its key variables |
| `yian models --connection NAME` | List the models a saved login is offered (not for Azure) |
| `yian models --provider P` | List the models P offers to the key read from stdin (not for Azure) |

Logins live in `~/.config/yian/auth.json` (or `$XDG_CONFIG_HOME/yian/auth.json`), a file only
you can read. Set `YIAN_AUTH_FILE`, or pass `--auth-file F`, to use another file. Its folder must
be yours too: mode `0700` and not a symbolic link. yian creates a missing folder that way. Logins
an older yian saved (version 1) aren't read: sign in again, as the error says. The [CLI](/cli/) page
lists every flag.

## Providers

| Provider | Key variable | Login kinds |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | API key, or a ChatGPT subscription |
| `anthropic` | `ANTHROPIC_API_KEY` | API key |
| `google` | `GOOGLE_API_KEY`, else `GEMINI_API_KEY` | API key |
| `azure` | `AZURE_OPENAI_API_KEY` | API key |
| `xai`, `deepseek`, `openrouter` | `XAI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY` | API key |
| `qwen`, `qwen-cn` | `DASHSCOPE_API_KEY`, `DASHSCOPE_CN_API_KEY` | API key |
| `glm`, `glm-cn` | `ZHIPU_API_KEY`, `ZHIPU_CN_API_KEY` | API key |
| `minimax`, `minimax-cn` | `MINIMAX_API_KEY`, `MINIMAX_CN_API_KEY` | API key |
| `vllm` | `VLLM_API_KEY` (optional) | API key, or none |
| `ollama` | none | none |

The `-cn` providers are the China-region services; their keys don't work on the international
ones. For Google, runs, `yian run` and `yian connection add` read `GEMINI_API_KEY` when `GOOGLE_API_KEY` is
unset, and ask for `GOOGLE_API_KEY` when neither is set. An agent that names no
[connection](#connections) uses its provider's default saved login, else the key variable. `yian run`
asks for a missing key before the run starts when it can prompt, and fails early when it can't.

## Choosing a connection and model

Each agent picks its connection, provider, model and request settings field by field. A field takes
the first value set in this order:

1. the agent's own `llm_config:`;
2. the enclosing flow's top-level `llm_config:`, then each parent flow's, outward;
3. `yian run --connection/--provider/--model`, or the `llm_config` a host passes to the run;
4. the connection: that of the provider (its default saved login, else its key variable), and with no
   provider either, the one `YIAN_DEFAULT_CONNECTION` names, else the saved default;
5. the provider: its connection's;
6. the model: its connection's, else `YIAN_DEFAULT_MODEL`.

<!-- yian-test {"replies": ["Ship it.", "Approved."]} -->

```yaml title="review.yaml" check=runnable
id: review
name: review
llm_config:
  provider: anthropic
  model: claude-sonnet-4-5
input:
  change: !str
nodes:
  draft:
    kind: agent
    input:
      change: ${input.change}
    prompt: Write a one-line review of ${change}.
  grade:
    kind: agent
    input:
      review: ${draft.output}
    llm_config:
      provider: openai
      model: gpt-5.5
      inherit: false
    prompt: Approve or reject this review. ${review}
output: ${grade.output}
```

```console
$ yian run review.yaml --input change="Fix the login timeout"
Approved.
```

- `draft` takes both fields from the flow. `grade` sets its own, and `inherit: false` makes it
  skip the flow, parent flows and CLI layers; only its own config and the defaults apply.
  `inherit:` goes only in an agent's `llm_config:`, written as `true` or `false`.
- `--connection`, `--provider` and `--model` fill gaps only. They never override a value the flow sets.
  `--connection` also gives its provider, so it reaches no agent that sets another.
- Each field resolves on its own, except that a layer that sets `connection:` drops the provider and
  model of the layers outside it, and one that sets another `provider:` drops their connection and
  model. A model from outer layers that name no provider, such as `--model` alone, is kept beside a
  `provider:`.
- An agent that ends up with no provider or model fails the run before any node runs:

```text
Agent 'draft' has no provider or model; set llm_config.provider/model, pass --provider/--model, or run `yian connection add <provider>`
```

A field may also come from a value, such as `model: ${input.model}`; a value that resolves to
null leaves the field unset. A value in a flow's `llm_config:` that an agent in a child flow
would inherit must read the root flow's input, or the load fails; pass it to the child as an
input instead. A `provider:` value reaches even an agent that sets its own, since it decides which
connection and model that agent inherits; give an agent the value comes from `inherit: false`. Every
`llm_config:` is checked at load: an unknown key, an unknown provider or a bad setting fails there.

## Request settings

Everything about the request other than the provider and model goes in a block named after a
provider. A block mirrors the request body of the API yian calls, with the same names and
values, and yian sends it as written. An agent uses only the block of the provider it resolves
to, so one flow can carry settings for several providers.

```yaml check=fragment
llm_config:
  provider: openai
  model: gpt-5.5
  openai:
    reasoning: {effort: high}
    max_output_tokens: 4096
  anthropic:
    max_tokens: 16000
    thinking: {type: adaptive}
```

| Block | API it mirrors |
|---|---|
| `openai` | OpenAI Responses |
| `anthropic` | Anthropic Messages |
| `google` | Gemini `generateContent` (camelCase keys, such as `generationConfig`) |
| `ollama` | Ollama `/api/chat` (`think`, `options`, `keep_alive`, ...) |
| `azure`, `xai`, `deepseek`, `qwen`, `glm`, `minimax`, `openrouter`, `vllm` and the `-cn` ones | that provider's Chat Completions |

- A node's block and its flow's block of the same name merge field by field; the node wins.
  A field's value is replaced whole.
- Fields yian builds itself, such as the messages, tools, the output format and streaming, can't
  be set. Setting one fails at load and says why.
- A free-form field, such as `vllm.chat_template_kwargs` or `openrouter.provider`, nests at most
  `YIAN_MAX_VALUE_NESTING` levels (100 by default), its own mapping the first, like any yian value.
- `openai: {store: false}` makes the agent's requests stateless, so OpenAI stores no response.
  yian then sends the system prompt as `instructions`, asks for `reasoning.encrypted_content`,
  and replays the model's reasoning from that encrypted content, which the run log records. A
  resumed run sends the same requests. Without `store`, OpenAI's default stores responses.
- On Azure and the Chat Completions providers, `api: responses` or `api: chat` in `llm_config:`
  picks the API a call goes to. Unset, a model whose name starts with `gpt-5-pro`, `gpt-5.2-pro`,
  `gpt-5.4-pro`, `gpt-5.5-pro` or `gpt-5.6-sol`, or contains `codex`, goes to the Responses API,
  and any other to Chat Completions. Other providers refuse `api`.
- On these providers the block mirrors Chat Completions, so a call to the Responses API takes an
  empty one. A block there fails at load, or before the agent runs when the provider, model or
  `api` is set elsewhere. `yian config check` refuses a layer that sets the provider and such a
  model with a block, as if no flow or agent overrides them.
- A setting one model doesn't accept passes the load check; the provider's error then fails the
  node.
- The output token limit is `openai.max_output_tokens`, `anthropic.max_tokens`,
  `google.generationConfig.maxOutputTokens`, `ollama.options.num_predict`, and `max_tokens` in the
  other blocks. A reply cut off at it fails the agent with `agent.output_truncated`.

## Connections

A connection is where requests go and the credentials sent with them. `yian connection list` shows
each one and its name: a saved login's is the one you gave it, and a key variable's is `env:` and the
variable. An agent asks for one by its name:

```yaml check=fragment
llm_config:
  connection: work
```

- The connection gives the provider, and its saved model unless a `model:` is set. A `provider:` beside
  it must be its own, or the run doesn't start. Where either is a value the run gives, such as a node's
  output, the two are checked as the agent starts.
- The name may be a value, such as `connection: ${input.choice}`. A chat whose next message says which
  one to use switches from one turn to the next, between providers too.
- A name a flow or a run's start sets must be there as the run starts. For an agent whose `llm_config:`
  also has a value the run gives, such as a node's output, `yian run` checks the name then, and
  a [host's](/embedding/) run as the agent starts.
- An agent that sets a provider and a model but no connection asks for its provider's default as it
  first starts, not as the run does.
- A name stands for one connection during a run: the one its first agent found. Renaming that one, or
  giving it a new key or model, changes nothing for the run. If it is gone by a later agent's start, or the
  name is another connection's by then, the run stops, as a [host fault](/reference/#host-faults). A resume
  that would need it is refused and leaves the log as it was. Either way the run goes on once the connection
  is back, or you rebind the name to another, with [`--rebind`](/cli/#run-logs-and-resuming) or
  [in code](/embedding/#rebind-a-connection). An agent the host [interrupted](/agents/#steering-and-interrupts)
  needs it no more: it ends on what its log holds (see [Keep runs on disk](/embedding/#keep-runs-on-disk)).
- The run log records each connection an agent used: its name, id, provider, endpoint, organization,
  project and header names, never a secret.
- Messages and the log show names, so one that looks like an API key, or is or holds a key or a header value
  yian has, saved or in a key variable, is refused without being shown. One under 8 characters, such as a
  local server's dummy key, is no secret. The log holds the flow's text too, so each `connection` a flow
  writes is checked before the run starts, also where another is used. One in a def that nothing calls
  isn't, nor is a name written inside an expression, as in `"${'work' if input.x else 'home'}"`, and a key
  yian doesn't have can look like any other name. So never put a key where a name goes.

None of a connection's settings go in an `llm_config`, a flow's or a
[host's](/embedding/#runflow-options): `api_key`, `base_url`, `organization`, `project` and `headers`
are refused.

| Setting | How to set it |
|---|---|
| OpenAI organization and project | `yian connection add openai --method api_key --organization ID --project ID` |
| Extra headers, such as a gateway token | `yian connection add anthropic --header NAME=VARIABLE` (the value is read from that variable) |
| Another endpoint | `yian connection add work --provider openai --endpoint URL`, or for a key from the environment `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`, `VLLM_BASE_URL` or `OLLAMA_BASE_URL` |

A key goes only to its own connection's endpoint. A saved login is sent to the endpoint it was saved
with, whatever the environment says when a flow runs (see [yian connection](/cli/#yian-connection)).
A key from the environment is sent to its provider's endpoint variable, read when the agent starts, else
to the provider's own endpoint. Key and endpoint are one connection: if either changes during a run,
the run stops. Beside a key, or the user name and password of an Ollama URL, the URL
must use `https`; plain `http` works only for `localhost`, `127.0.0.1` and `[::1]`, so a key never
crosses the network in cleartext. A URL that holds a key yian has, as written or percent-encoded, is
refused, as run logs show it.

Header values are secrets: run logs record only the header names, and a value a provider echoes
in an error is replaced with `[REDACTED]`. Each save replaces these settings, so
`yian connection add NAME` without them saves a login with none.

### Keys from a host

A [host](/embedding/) with a key of its own gives it to one run in the function it passes as
`env`, as the provider's key variable. It passes `connections: false` too, since a saved login on the
machine wins over the variable:

```ts check=fragment
const own: Record<string, string> = { OPENAI_API_KEY: key };
const env = (name: string) => own[name] ?? process.env[name];
const llmConfig = { provider: "openai", model: "gpt-5.5" };
await runFlow(flow, inputs, { log, env, connections: false, llmConfig });
```

A host that saves logins passes [a store of its own](/embedding/#pass-your-own-connections) instead.

A variable that still comes from `process.env` can change which key is sent, or where:
`GOOGLE_API_KEY` wins over `GEMINI_API_KEY`, and `OPENAI_BASE_URL` and the other endpoint variables say
where such a key goes. To hide one, set it to `""` in `own`.

Pass the same `env` and `connections` to `advance`, since the key is never recorded. Without the
key, or with another key or endpoint, the run stops as a [host fault](/reference/#host-faults) and goes
on once `env` is right or you [rebind the name](/embedding/#rebind-a-connection).

The log tells one key from another by an id made from it, so a short password you chose could be guessed
from the log. Use a long random key.

### Azure and local models

**Azure.** `model` is the deployment name, and the connection says which resource it is on. A
deployment's name is yours, so set `api: responses` for one served only through the Responses API, such
as `gpt-5-pro`. Each connection saves its resource's API version, which its calls send. Save a
connection for each resource, and name it in the flow:

```sh
yian connection add east --provider azure --endpoint https://my-east.openai.azure.com/ \
  --api-version 2025-03-01-preview --model my-deployment
```

```yaml check=fragment
llm_config:
  connection: east
  model: my-other-deployment
```

`yian connection add` checks the deployment where a run with no `api` sends it. If Chat
Completions refuses it with HTTP 400 and the Responses API answers, the login is saved, and it says
to set `api: responses`.

Without a saved login, a run sends `AZURE_OPENAI_API_KEY` to the resource in `AZURE_OPENAI_ENDPOINT`,
which must be set. `AZURE_OPENAI_AD_TOKEN`, a bearer token, is sent there only for an agent that names
it, as `connection: env:AZURE_OPENAI_AD_TOKEN`. Those, and a connection saved without an API version,
send `OPENAI_API_VERSION`'s.

**Local models.** Ollama takes no key and is called at `OLLAMA_BASE_URL` (default
`http://localhost:11434`). vLLM is called at `VLLM_BASE_URL` (default `http://localhost:8000/v1`)
and needs `VLLM_API_KEY` only when its server was started with a key. Beside that key, `VLLM_BASE_URL`
must use `https`, or `http` to `localhost`, `127.0.0.1` or `[::1]`. A server that takes no key is the
connection `env:VLLM_BASE_URL`, which a run uses when `VLLM_API_KEY` is unset. A saved login keeps the
address it was saved with.

Some models served by vLLM, such as Mistral's and Gemma's, refuse two user messages in a row, so
yian sends vLLM user messages in a row as one, with a blank line between them. They also refuse a
user message right after a tool's result, as when you send one while a tool runs.

## ChatGPT subscription

`provider: openai` can run on a ChatGPT subscription instead of a billed API key. Sign in with a
browser, or with a device code when you work over SSH:

```sh
yian connection add me --provider openai --login device --model gpt-5.5
```

The login refreshes its token by itself and, as OpenAI's default, wins over an `OPENAI_API_KEY` in the
environment.
Its requests are always stateless, as with `store: false`, so the `openai` block can't set
`store`; the subscription endpoint also refuses `temperature` and `max_output_tokens`. A run that
sets any of them for such an agent fails before its first node. List the models the
subscription offers with `yian models --connection me`.

A run records which login each agent used, never the key. Saving that login again with a new key,
new header values or another model keeps it, and so do renaming it and signing in again to the same
ChatGPT account: an unfinished run resumes with what is saved now. If you remove the login, or save it with
another endpoint, organization, project, ChatGPT account or other header names, the run stops as a
[host fault](/reference/#host-faults): put the login's file back to resume it, or resume it on another login with
[`--rebind`](/cli/#run-logs-and-resuming).
An agent reads an API key once, as it starts, and finishes with it; a subscription's tokens are read
for each model call.

yian can't tell a new API key from another account's, so `yian connection add` says when the key or a
header value changed. For another account, remove the login before you save it, so no unfinished run
switches to it.
