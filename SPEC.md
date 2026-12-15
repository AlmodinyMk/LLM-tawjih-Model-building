# Tawjih specification (Tawjih AI 0.04.0; Tawjih 0.20.0 without the assistant)

This is the contract the program and the tests follow.

## File

Each node is a folder `files/<id>/` (the id is 6 hexadecimal digits) with
four UTF-8 files that share its code, number and title:

| File | Holds |
|---|---|
| `head.json` | the header below, as a JSON object; empty fields left out; `links` is a list of `[id, type]`, `tags` and `aliases` lists |
| `human.md` | the human face: the `human` section |
| `machine.md` | the machine face: `=== instructions ===`, `=== code ===` and, when there are any, `=== examples ===`; a machine.md without these marker lines is all instructions |
| `science.md` | the science face: the `reading` section |

A face file may start with a line `<!-- tawjih ID FACE: TITLE -->`, which
the program writes and ignores when reading. A missing face file is an
empty face. The id in `head.json` must equal the folder name. The type
words for the faces are `human`, `machine`, `science` (Arabic `بشري`,
`آلي`, `علمي`; `reading` is accepted for `science`).

A node may instead be one file `files/<id>.md` (the form before 0.15),
which holds the same header and sections in one text, shown below. It is
read as it is and becomes a folder the next time the program saves it, or
with `migrate --yes`; a node present both ways is an error. Releases,
packs, backups and the archive keep each node as this one text.

```
---
id: e1d13b            stable, never changes
title: ...
level: 5              1 general, 2 section, 3 chapter, 4 topic, 5 branch, 6 part
parent: 15d0c1        empty for the root of a tree
order: 1              position among siblings
links: de5595:uses    optional, comma separated
model: ...            optional, the model this file's step uses
expects: json(a, b)   optional, contract on the step's input
produces: json(x)     optional, contract on the step's output
built_sha: ...        optional, written by the program (see Staleness)
tags: a, b            optional, cross-tree labels
retries: 2            optional, see Failures
fallback: 3c2a91      optional, see Failures
approve: after        optional, see Failures
split: train          optional, see Examples
weight: 1             optional, see Examples
examples_sha: ...     optional, written by the program
locked: yes           optional, see Governance
aliases: quad, q      optional, other names usable as REF
each: yes             optional, FOR EACH: yes or the key of a list
reviewed_sha: ...     optional, written by review --ok
reviewed_on: date     optional, written by review --ok
reviewed_by: N (id)   optional, written by review --ok (see Identity)
---
=== human ===         the expressive human concept
=== instructions ===  machine side, part 1: text addressed to the model
=== code ===          machine side, part 2: Python
=== reading ===       passages filtered from deposited books
=== examples ===      optional: worked questions (see Examples)
```

`model`, `expects` and `produces` are set with `contract REF [--expects S]
[--produces S] [--model M]`, which validates the contract, keeps the previous
version in `history/`, and warns about saved paths it now breaks.

A **tree** is a root file (empty parent) and everything below it. A child's
level must be deeper than its parent's. Files without the optional header
lines are read as before.

## Machine side and staleness

The machine side of a file is its `instructions` and `code` sections, with
leading and trailing blank lines removed. Its **digest** is the first 16 hex
characters of the SHA-256 of `instructions + "\n=== code ===\n" + code`.
A file with both parts empty has no machine side and cannot be a step.

Whenever the machine side is written through `open`, `edit` or the Linux
windows, `built_sha` records a digest of the `human` and `reading` sides.
If either changes later, the file is **stale**: `!` in `tree`, a warning in
`check` and `produce`, and a mark in `graph`. A file without `built_sha` is
never stale. `confirm REF` records the current digest without changing the
machine side (it was reviewed and still fits); so does `edit` on
`instructions` or `code` when the model returns the side unchanged.

## Contracts

A contract is `json`, `json(key, ...)`, `schema(NAME)` or `text`. Any other value is an
error reported by `check` and at run time, so a typo cannot switch the check
off.

- `text` accepts any output.
- `json(...)` accepts an answer that is a JSON object, or that contains one
  inside a code fence, or between its first `{` and last `}`. The keys
  listed must be present. The bare JSON, without the fence or the sentences
  around it, is what the step passes on.
- `schema(NAME)` accepts what `json` accepts, when the JSON value also
  conforms to the JSON Schema in `schemas/NAME.json` (NAME: letters, digits,
  `_` and `-`). The supported keywords are `$schema`, `$id`, `$comment`,
  `title`, `description`, `default`, `examples`, `type` (one or a list of
  object, array, string, number, integer, boolean, null), `properties`,
  `required`, `additionalProperties` (false or a schema), `items` (a schema),
  `enum`, `const`, `minimum`, `maximum`, `exclusiveMinimum`,
  `exclusiveMaximum`, `minLength`, `maxLength`, `pattern` (Python `re`,
  searched), `minItems`, `maxItems`, `uniqueItems`, `minProperties` and
  `maxProperties`. A schema with any other keyword is an error, as is a
  missing or unreadable schema file: `check` reports both. At most ten
  violations are reported, each with its JSON location. For `check`, a
  produced schema promises the keys of its `properties`, and an expected one
  needs the keys in its `required`.
- `expects` is checked on the step's input before the step runs; `produces`
  on its output. A model answer that breaks `produces` stops the run and is
  not kept in the cache.
- `check` compares the contracts of connected files: an output going to a
  step that expects `text` always fits; otherwise the kinds must match and,
  when both list keys, the keys expected must be among those produced.

## Model

The model of a step is, in order: `--model` on the command line, the path's
`USING`, the file's `model` header, the provider's `model` in
`providers.json`, the `TAWJIH_MODEL` environment variable. A `USING` that
names a provider sends the step to that provider (its model, unless
`--model`), so one path can use several servers.

## Providers

`--backend NAME` names a built-in kind (`dry`, `manual`, `ollama`, `openai`,
`anthropic`, `gemini`) or a provider in `providers.json`; without it, the file's
`default`, else `dry`. An unknown name is an error.

```
{"default": "local",
 "providers": {"local": {"kind": "ollama", "base_url": "http://localhost:11434",
                         "model": "llama3.2"},
               "cloud": {"kind": "openai", "base_url": "https://...",
                         "api_key_env": "EXAMPLE_KEY", "model": "m",
                         "timeout": 600, "retries": 2,
                         "retry_status": [429, 500, 502, 503, 504],
                         "backoff": "exponential", "backoff_seconds": 2}},
 "fallback": {"local": ["cloud"]}}
```

A provider's settings come before the environment variables of its kind
(`OLLAMA_HOST`, `TAWJIH_BASE_URL`, `ANTHROPIC_BASE_URL`, `GEMINI_BASE_URL`);
its key is read from the variable named by `api_key_env`, else the kind's
usual variable (`TAWJIH_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`
then `GOOGLE_API_KEY`).
No key is ever written to a file. A built-in kind without an entry uses the
defaults shown. A call that fails with no connection, a timeout or a status
in `retry_status` is made again up to `retries` times; the wait is
`backoff_seconds`, times 2 to the number of tries before with `exponential`,
or the server's `Retry-After` in seconds; never more than 60 seconds. Any
other failure, or the last try, moves to the next provider in
`fallback[NAME]` (each tried once in the chain, with its own retries). The
first provider gets the step's model, or its own when the step names none; a
fallback gets its own model, else the step's. When every provider fails, the
step fails as for any model call (and its `fallback:` file runs). Usage
records `provider` and `attempts`.

`rate` (`"N/UNIT"`, UNIT `s`, `min`, `h` or `day`, optionally with a count
of them: `5/10s`) holds each call of that provider until fewer than N calls
were made in the last window. The window is kept per process: the steps of
a run share it, separate processes do not.

`breaker` (`N`, or `{"failures": N, "cooldown": SECONDS}`, cooldown 60)
counts the provider's failed calls in a row, each after its retries, in
`history/breakers.json`. At N it opens: until `open_until` the provider is
skipped in every chain (a failure `breaker open` that moves on to the next
provider; usage lists it in `breaker_skipped`). After the cooldown one call
goes through: success removes the entry, failure opens it again for the
cooldown. `provider breaker [NAME] [--reset]` shows the entries (closed,
OPEN, half-open) or removes them.

`--chaos RULE` (on `run` and `path`, repeatable) injects trouble before a
model call, ahead of the provider's own call: `fail[=STATUS]@TARGET` raises
a provider error with STATUS (503 by default), which is retried, counted by
breakers and moved past in chains like a real one; `slow=Ns|Nms@TARGET`
waits first. TARGET is a step's number, id or title, `step:N` (its place in
the run), `provider:NAME`, or `*`. The run record has `chaos` (the rules)
and each step's usage the rules that acted; `--resume` reuses no kept
answer while rules are given. The rules hold for that command only.

`tawjih health [--local] [--json]` (`صحة`) reports, with `ok`, `warn`,
`FAIL` or `-` on each line:
- the policy, and whether redaction is on;
- each provider, as above. Its key variable is checked; a key is required
  for `anthropic`, `gemini`, and remote `openai`. The policy is checked
  too. The provider's model list is asked for (`/api/tags`, `/models`,
  `/v1/models`, `models?key=`), and the model it names must be among them
  for `ollama` and `openai`. Its rate and breaker are shown. `--local`
  skips addresses not on this computer;
- each server's health and process;
- the GPUs from `nvidia-smi`, and AMD and Intel GPUs from
  `/sys/class/drm` (as `GPU A0`, `GPU I0`); the project disk's free space
  (`warn` under 5 GiB); and Python;
- the libraries of the nine layers that can be imported, with versions.

It exits 1 when a line is `FAIL`.

`options` is an object sent to the server as it is: for `ollama` in the
request's `options` (`temperature`, `num_predict` ...), for `openai`,
`anthropic` and `gemini` in the request itself (`top_p`, `max_tokens`,
`chat_template_kwargs`, Gemini's `generationConfig` ...), never over
`model`, `messages` or `stream`.

`gemini` calls Google's Gemini API: `POST
{base}/models/MODEL:generateContent` (base
`https://generativelanguage.googleapis.com/v1beta`), with the key in the
`x-goog-api-key` header and never in the address. The answer is the text of
the first candidate without its thought parts; usage counts
`promptTokenCount` in, and `candidatesTokenCount` plus `thoughtsTokenCount`
out; `served` is `modelVersion`. A prompt blocked (`promptFeedback.
blockReason`), no candidate, or a stop other than `STOP` with no text fails
the call with the reason.
`num_ctx` (or `$TAWJIH_NUM_CTX`) is Ollama's context in tokens. Ollama keeps
only that many tokens of a prompt and drops the rest without an error, and
its default is 4096 on GPUs with less than 24 GiB; so a prompt of more than
4 characters per token of that context is warned about on stderr, once per
provider and size. `provider add|set` takes `--num-ctx N` (0 removes it) and
`--option KEY=VALUE` (repeatable; the value is read as JSON when it is
JSON, an empty value removes the key). An option whose name looks like a key
or password is refused.

## Policy

`tawjih.policy.json` restricts the project; nothing in it can allow what the
command line does not.

| Key | Values (default first) | Effect |
|---|---|---|
| `allow_code` | `true`, `false` | `false`: `--allow-code` and `sandbox` are refused, and a run asked to run code fails |
| `allow_network` | `true`, `"local"`, `false` | `false`: only `dry` and `manual` (and other non-network kinds); `"local"`: network providers only at `localhost`, `127.0.0.1` or `::1`, fallbacks included |
| `sandbox` | `false`, `true` | `true`: code steps always run in the sandbox |
| `human_approval` | `"never"`, `"run"`, `"always"` | the least `--human-approval` an MCP server may start with |
| `allow_hardware_control` | `false`, `true` | `true`: `hw affinity --run` may bind a process to cores and NUMA nodes |
| `allow_firmware_update` | `false`, `true` | `true`: `hw firmware update --run --yes` may update firmware through fwupd |
| `sandbox_isolation` | `"process"`, `"strict"`, `"none"` | what an agent may read of files tagged private: `"strict"` nothing, `"process"` only with a provider on this computer, `"none"` as any file |
| `max_agent_turns` | `12`, any whole number 1 to 100 | the most executor turns of an agent run; `--max-turns` can ask fewer, never more |

An unknown key or value is an error. `policy set` changes keys and needs
`--yes` for a looser value; `policy reset --yes` removes the file.

## Path language

A path is saved as `paths/<name>.path`, one statement per line, files given
by id. On the command line files may also be given by number, and statements
are separated by `,` or `/`. Words are case-insensitive; Arabic equivalents
in brackets.

| Statement | Meaning |
|---|---|
| `A TO B` [إلى] | A's output is B's input |
| `A TO B AND C` [و] | A's output goes to both B and C |
| `B AND C TO D` | D receives the outputs of B and C together |
| `A TO B IF word` [إذا] | the connection is active only if `word` holds for A's output: when the output is a JSON object with `word` as a top-level key (case-insensitive), its value is true, non-zero and non-empty (the strings `false`, `no`, `0`, `none`, `null`, `لا` and `خطأ` count as false); otherwise the output contains `word` (case-insensitive). `IF NOT word` [ليس] for the opposite. `IF key = value` (also written `key=value`, `key= value` or `key =value`; the word after `=` is always the value, even one spelled like a keyword, such as `pass`): the output is a JSON object whose top-level `key` (case-insensitive) equals `value`; `true` and `false` compare with booleans and with those strings, `null` and `none` with null, a number numerically, anything else as case-insensitive text; no JSON object or no such key: false. `IF tokens > N` (also `>=`, `<`, `<=`, spaces optional; `chars`, `lines`; Arabic `الرموز`، `الأحرف`، `الأسطر`): the size of A's output, tokens estimated as one per 4 characters (a model's own count differs, more for Arabic), characters and lines counted; it works with `UNTIL` and `ITERATE ... UNTIL` too |
| `A AMONG B C D` [بين] | A decides: the candidate named first in A's output (by number, id or title) is the only one that runs; if none is named and exactly one candidate's `expects` accepts the output, that one runs |
| `A AMONG B C D BY key` [حسب] | A's output must be a JSON object; the value of its top-level `key` (case-insensitive) must equal, ignoring case, a candidate's id, number, title or alias, and that one runs. Otherwise the step fails with the reason; nothing is guessed from the rest of the text |
| `A TO D THROUGH B C` [عبر] | A → B → C → D |
| `A TO B IF word ELSE C` [وإلا، والا] | also `A TO C IF NOT word` |
| `A LINK B` [ارتبط، اربط] | an order-only connection: B runs after A, is skipped if A is, and does not receive A's output; a file fed only by LINKs receives the original request. LINK takes no `IF` or `THROUGH` |
| `A PASS B` [مرر] | `A TO B` |
| `CALL name` [نفذ] | in place of a file: the saved path `name` is built (from its file, every time) and spliced in. Connections into it go to its files that nothing feeds; connections out of it leave from its final files. A file may not be both in the path and in the called path; a path may not call itself, directly or not. `AMONG` chooses among files only |
| `EACH A` [لكل] | A's `each` is `yes` in this path |
| `APPROVE A` [اعتمد] | A is approved before it runs in this path (with `approve: after` in the file: both) |
| `A USING m` [بواسطة] | A's model in this path: `--model` > `USING` > `model:` > `TAWJIH_MODEL`. When m is a provider of the project, A is sent to that provider, with its model unless `--model` is given; a run with `--backend dry` or `manual` stays a preview and calls none |
| `A RETRY n` [أعد، اعد] | n from 1 to 20: A's retries in this path (`--retries` wins) |
| `A UNTIL [NOT] w` [حتى] | needs `RETRY n` on A: while the condition (as for `IF`, including `key = value`) does not hold for A's output, A runs again, at most n more times, with its previous answer and the reason appended to its prompt; then the step fails (and its fallback, if any, runs) |
| `A PICK k` [انتق] | after A's contract and approval, only the value of key `k` of A's JSON object output is kept and passed on (a string as is, anything else as JSON); without that key the step fails. Contract checks skip connections out of A |

Statements chain left to right: `A TO B AND C TO D` connects A to B and C,
and both to D. `IF` applies to the connections of the `TO` just before it;
`A TO B IF w ELSE C TO D` continues from both B and C. `EACH` and `APPROVE`
come before a file, `USING`, `RETRY`, `UNTIL` and `PICK` after it, in any
order; they are saved with the path and belong to that file in that path
only, and the same setting given twice differently is an error. A path whose
statements hold settings or `CALL` but no connecting word is a sequence.
Statements are separated by `,`, `/`, `؛` or `،`; the Arabic tatweel (ـ) is
ignored in words. A statement `ITERATE n [UNTIL [NOT] word | key = value]`
[كرر، حتى، ليس] (n from 1 to 50, at most once in a path, never in a path
that is CALLed) makes the whole path run up to n times: round 1 on the
request, each later round with the previous round's result in place of the
request for the files nothing feeds (the original request is still given
to every model call); it stops when the result meets the condition, as
for `IF`, and fails after round n if it never does; without `UNTIL` it
runs exactly n rounds. Each round is a run of its own, with its own log
and record. `ITERATE` inside another statement is an error naming the
comma. `PARALLEL` [توازي، بالتوازي] and `CACHE` [مخزن] are
reserved and refused with the reason. An alias cannot be one of these
words.
A file listed without any connecting word in a file that has none is the
old form: a plain sequence, one file per line.

A path must not contain a loop, and a file appears in it once. `check` and
`generate` note an `IF` word that is not one of the keys its source file
promises in a `json(...)` contract, since it will be looked for in the text.

## Production

1. Files run one at a time, each after every file that feeds it. With
   `--max-workers N` (1 by default, at most 32), the files whose feeders
   have all finished (done, skipped or failed) run at the same time, up to
   N, in threads; a file whose step runs code (with `--allow-code`, its
   fallback included) or asks for approval on the terminal runs alone
   first. The log lists the steps in the plan's order. Outputs, the
   choices of `AMONG` and the skipping rule are the same as one at a time.
2. A file nothing feeds receives the original request. A file fed by one
   active connection receives that output. Fed by several, it receives them
   together, each under a `## from: <title> [id]` line.
3. A file none of whose connections is active is **skipped**, and so
   passes nothing on.
4. Only the machine side is extracted. The human and reading sides are
   never sent to the model or exposed to code.
5. If the file has code, it runs first with:
   - `input`, `origin` (the original request), `vars` (shared by all steps);
   - `steps`: outputs of the files **upstream** of this one (those whose
     output can reach it through the path), by id or number. Asking for any
     other file is an error, because its output might not exist yet. An
     upstream file that was skipped has no entry;
   - `meta`: this file's id, title, number and tree;
   - `linked(type="")`: the files this one links to, each with its output
     when that file is upstream, else `None`;

   and sets `output`. Code that runs longer than the limit (`--code-timeout`,
   60 seconds by default, `0` for none; checked between Python lines) fails
   with `CodeTimeout`. Code that sets no `output` and prints nothing passes
   its input on unchanged; code that sets `output` to an empty value has
   produced an empty output. If the file has instructions, the model
   receives the instructions, the code result if any, the original request
   and the input; its answer is the output.
6. Contracts are checked as described above.
7. A connection between files of different trees is a **handoff**.
8. The result is the output of the files that feed nothing and did run;
   several are joined, each under its title.
9. A failing step stops the production. A step that produces no output is
   a failing step. When a kept model answer may be the cause, the error
   names the step to ask again with `--resume --redo`. With `--on-failure
   continue`, a step that fails and has no fallback is recorded as failed,
   passes nothing on (the files that need it are skipped), and the run goes
   on; the record's `status` is `partial` and `failed_steps` lists them.

## Answer cache

Each answer from a model is kept in `cache/`, in a file named by the
SHA-256 of the provider name, the step's model and the exact prompt. With
`--resume`, a step whose file exists takes its answer from it and the model
is not called; any change to the instructions, the input, the provider or
the model gives another name. Code always runs again. Without `--resume`
the model is always called. `--no-cache` keeps nothing, and the `dry` back
end is never kept. `--resume --redo REF` asks the named step again and
replaces its kept answer.

## The network

`graph` draws the network as Mermaid, Markdown (Mermaid inside a
`mermaid` code block, which GitHub shows as a picture) or Graphviz DOT.
Without `--format` the format follows the `-o` extension: `.mmd` and
`.mermaid` give Mermaid, `.dot` and `.gv` DOT, anything else Markdown.

- Without `--path`: the trees, parent to child, optionally one branch.
- With `--path NAME`: the path's files grouped by tree, each with its
  machine side and contracts. Connections carry their `IF` condition;
  `AMONG` choices are dashed; handoffs between trees are thick.
- Files with a machine side are outlined; stale files are marked.

`generate NAME` proposes a path and runs nothing:

- In the proposal each statement is followed by a comment that repeats it
  with titles in place of ids.
- `--start REF --end REF`: the shortest chain of files with a machine side
  in which each file's `produces` fits the next file's `expects`. Both
  contracts must be declared; no model is used.
- `--goal TEXT --backend B`: a model receives the path language, the files
  with a machine side (id, number, tree, title, contracts) and the goal, and
  replies with statements.
- `--scope REF` limits either to one branch.

The proposal is written to `paths/NAME.proposed` with any problem found
(unknown file, loop, a file without a machine side, a contract mismatch)
listed in it. `generate NAME --accept` checks it again and only then saves
it as `paths/NAME.path`, refusing to replace an existing path without
`--replace`.

## Search and tangle

- `search QUERY [--branch REF] [--side S] [--tag T]` searches titles, ids
  and sides across all trees or one branch, literally; `--rank` and
  `--semantic` are described under Managing a project.
- `tangle [--branch REF | --path NAME] [-o FILE]` exports the code sides as
  a Python module: one function `step_<id>(input, origin="", vars=None,
  steps=None, meta=None, linked=None)` per file, returning its output, with
  the human side as its docstring, and a `STEPS` list in tree or execution
  order. Instructions sides are not included, and the module does not run
  the path.

## Records

- `runs/<name>-<time>.md`: every prompt and output, step by step.
- `runs/<name>-<time>.result.txt`: the final output (successful runs only).
- `runs/<name>-<time>.state.json`: the outputs of the steps that ran, by
  id, written for failed runs too.
- `history/production-<name>-<time>.json`: the operation itself: trees,
  connections, handoffs, each step's id, number, tree, machine digest,
  status and the files it received from, the model, the backend, the
  input and its digest, and where the log and result are; `by`, who ran
  it (see Identity), and per step `approvals`: `when` (before, after),
  `mode` (ask, auto, deny), `approved`, `at`, `edited` when a person typed
  a replacement, and `by` when the mode was ask.
- `cache/<hash>.json`: one kept model answer, with its prompt.
- `runs/eval-<name>-<time>.json`: an evaluation, case by case.
- `state.json`: the digests used by `sync` and `status`.
- `index/embeddings.json`: the semantic search index.
- `history/<id>-<time>.md`: the previous version of a file, saved whenever
  a command or the Linux windows change it (see Versions).
- `paths/<name>.proposed`: a path proposed by `generate`, until accepted.

## Identity

The first time a record needs one, `first_identity` writes
`{id, name, record: "name", from, created}` (from: `git` when the name is
`git config user.name`, else `system`, the computer's user name; no email),
creating the file exclusively and with mode 600, and says the id once on
standard error. `whoami` with no action does the same. Before that, when a
command other than `whoami` or `mcp` starts with no identity file and both
standard input and standard error are terminals (and `TAWJIH_NO_SETUP` is
not set), `setup_identity` asks: the name (required; `git config
user.name` offered), the email and the id (optional, checked as by `whoami
set`) and `record`; the answers are saved before the command runs, and
end-of-input or an interrupt stops the command. `whoami setup` asks
again. `whoami set` keeps
`{id, name, email, record}` in `identity.json` in the
person's settings folder (`$XDG_CONFIG_HOME/tawjih`, `%APPDATA%\tawjih` on
Windows, else `~/.config/tawjih`; `TAWJIH_IDENTITY` names another file),
never in the project. `id` is the one given (letters, digits, `. - _ :`,
up to 64) or `u-` and eight random hex digits, kept across changes.

Records note `by`: with `record` `name`, `{id, name}`; `id`, `{id}`;
`email`, `{id, name, email}`; `none`, nothing (`null`). When the file
cannot be written, `{name, from: "git"}` from `git config user.name`, else
`{name, from: "system"}`; an email is never taken from git or the system.
`whoami clear` removes the file, and the next record makes a new id.
`by` is in run records, evaluation records, dataset manifests, release
manifests, schedules and triggers, runtime `job.json`, and as
`decided_by` in decided assistant requests. `reviewed_by` in a file's
header is `name (id)`, `name` or `id`. A trace's
`langfuse.user.id` is `by.id`, else `by.name`, and never the email.

## Failures, approval, redaction and usage

Three optional header lines, set with `contract`:

- `retries: N` (0-9): a model answer that is empty or breaks `produces` is
  asked for again, up to N more times, with the prompt followed by a section
  "Your previous answer was rejected" that gives the reason. `--retries N`
  on `produce`, `run`, `eval` or `serve` overrides every file's value. Only
  an accepted answer is cached, under the original prompt.
- `fallback: ID`: when the step fails (input contract, code, model call,
  contract, no output), the fallback file's machine side runs on the same
  input, and its output, checked against the step's `produces`, is the
  step's output. A failure of the fallback stops the run. `check` reports a
  fallback that is missing, has no machine side, or whose `produces` does
  not fit the step's.
- `approve: before | after | both`: before the step, a person allows it to
  run; after it, a person allows its output to pass on, or types a
  replacement (checked against `produces`). The mode is `--approve ask`
  (read the answer from standard input), `auto` or `deny`. The default is
  `ask` when standard input is a terminal, otherwise `deny`; `eval` and
  `serve` default to `deny`. Refusal stops the run.

**Redaction**: when the project has `redact.txt`, every model call
(production, `edit`, `filter`, `generate`) passes through it. Lines are `@`
and a built-in pattern (email, phone, card, iban, national_id, ip), a word
or name (case-insensitive), or `re:` and a regular expression; `#` starts a
comment. Words and expressions apply first, then iban, card, email, ip,
national_id, phone; a card number must pass the Luhn check. Each distinct
match becomes `[LABEL_k]`; the placeholders found in the answer are
replaced by the originals. Logs and the cache keep the original text, since
they stay on the computer.

**Served model**: when the provider's answer names the model that
answered (`model` in Ollama, OpenAI-compatible and Anthropic answers), it
is kept as `served`: per step in `steps[].usage.served`, the distinct
names in the run's `usage.served`, in evaluation records, and as
`gen_ai.response.model` in traces.

**Usage**: each model call records the input and output tokens the provider
reports (Ollama `prompt_eval_count`/`eval_count`, OpenAI `usage`, Anthropic
`usage`), the seconds waited, and the characters sent and received. The run
record holds them per step (`steps[].usage`) and in total (`usage`: in, out,
seconds, calls, retries, fallbacks, redacted). `stats` sums records per path
and multiplies tokens by `prices.json` (per million, per model) when it has
the model.

## Examples

An optional fifth section, `=== examples ===` (a section marked
`=== anti_examples ===` is read into it), is written only when it has
content. It holds blocks: a line `Q:` (also `س:`, `question:`) starts one;
`A:` (`ج:`, `answer:`) the answer, `E:` (`expect:`, `متوقع:`) a text a
correct answer must contain (`;` separates several), `BAD:` (`خطأ:`) a wrong
answer, repeatable; a line without a key continues the previous field.
Every example needs `A:` or `E:`. It is build material: never sent at run
time.

Header lines: `split: train | eval | ignore` (absent means train);
`weight: W` (a number of 0 or more, absent means 1); `examples_sha`, the
digest of the human and reading sides when the examples were written through
`edit --side examples`, `eval promote` or `confirm --examples`; when the
digest differs the examples are old.

`check` reports unreadable blocks and a question (compared by its words,
case-insensitively) found in a `train` and an `eval` file as errors; the
same question with different answers, and duplicates, as warnings. Files
with `split: ignore` are left out of these checks and of data.

`dataset --source examples` writes one line per example of the files of a
split (default train): prompt the question (after the file's instructions
with `--with-rules`), answer `A:`; `--repeat-by-weight` repeats a line
round(W) times; `--dpo F` writes `{prompt, chosen: A, rejected: BAD}` per
`BAD:`. Every dataset is written with `F.manifest.json`: version, time,
source, split, counts, the SHA-256 of the data, and of each file or
evaluation record it came from.

## Evaluation

`eval NAME` runs the cases (see Managing a project) and records, per case,
the output, pass, the reason, the run's log and record, seconds and tokens.
`match: judge` asks the `--judge MODEL` (through `--judge-backend`, default
the run's backend) with a fixed grading prompt; the first word PASS or FAIL
decides; without `--judge` such a case is skipped and not counted.
`--direct` sends each input to the model without the path and records
`mode: direct`. `--repeat N` runs each case N times (never from the
answer cache, so not with `--resume`) and `--min-pass K` (1 to N, default
N) sets how many must pass; such a case records `passes` and `runs` (each
run's output, pass, reason, log, record, seconds and tokens), its `pass`
is `passes >= K`, and the record has `repeat`, `min_pass` and `served`,
the model names the provider reported. When `paths/NAME.baseline.json` exists, a case that passed
there and fails now is a regression, and the exit status is 1. Actions:

- `init NAME`: writes a commented template cases file; refuses to replace.
- `extract NAME [--branch REF] [--split eval]`: appends a case per example
  of the files of that split whose question is not already a case: expect
  the `E:` texts, or `A:` with `match: judge`.
- `synthesize NAME --backend B [--count N] [--branch REF]`: sends the human
  sides and examples of the path's files (never of `eval` files) and asks
  for N cases as JSON lines; readable lines go to
  `paths/NAME.cases.proposed.jsonl`; `--accept` appends them.
- `compare NAME [A B]`: A and B are record files or `path`, `direct`,
  `baseline` (default `path` and `direct`), case by case by name.
- `baseline NAME [--save]`: shows or saves the latest path evaluation.
- `diff NAME [--baseline]`: the latest against the one before (or the
  baseline): cases now failing and now passing; exit 1 if any fails.
- `blame NAME [--case C]`: per failed case, its run's steps with status,
  cache and whether each output holds all expected texts; then the failed
  step, or the first step that held them, or none.
- `promote NAME --to REF [--case C]`: appends `Q:` input, `A:`/`E:`
  expected, `BAD:` output to REF's examples (refused for an `eval` file),
  and moves those cases to `paths/NAME.promoted.jsonl`.
- `report NAME [-o F]`: Markdown summary of the latest evaluation, with the
  direct and baseline results when present.

## Managing a project

**Restructuring** never changes an id, so paths stay valid; positional
numbers change. Each changed file is first saved to `history/`.

- `move REF (--to REF | --root [--level L]) [--position N | --before REF |
  --after REF]`: the file and its branch get the new parent; every level in
  the branch shifts by the same amount, which must keep them within 1-6; a
  file cannot move into its own branch. Siblings are renumbered 1, 2, ...
- `rename REF TITLE`: files that choose REF with `AMONG` in a saved path
  have each case-insensitive occurrence of the old title in their
  instructions replaced (`--no-update` leaves them); other machine sides
  that mention it are reported.
- `copy REF (--to REF | --root) [--branch] [--title T]`: new ids; sides,
  contracts, model, tags, `built_sha` and links are copied; links to files
  inside the copied set point to the copies.
- `rm REF [--branch] [--unlink] [--yes]`: refused while a saved path names
  the file (or a file of the branch), while it has children (without
  `--branch`), or while other files link to it (without `--unlink`, which
  removes those links). Without `--yes` nothing is removed.
- `split REF --passages SPEC --title T`: the reading side's passages are
  its blocks starting with `## `; those listed (`2,4-6`) move to a new file
  of the same level placed right after REF, which keeps the rest.
- `merge A B [--keep]`: B's human side (after a comment line naming B) and
  reading side are appended to A's, its links and tags added; without
  `--keep` B must have no children, no machine side and no path, links to it
  are moved to A, and it is removed.

**Versions**: `history/<id>-<YYYYMMDD-HHMMSS>[-k].md`, numbered newest first
from 1.

- `log REF` lists them with the sides and header fields that changed after
  each.
- `diff REF [--version K] [--side S]` prints changed header fields and a
  unified diff per changed side.
- `revert REF [--version K] [--side S] [--header]` saves the current file,
  then copies the chosen sides (default all four) and with `--header` the
  title, links, model, contracts and tags. When the instructions or code
  come back, `built_sha` comes back with them. A removed file (an id with
  versions but no file) is restored whole under its old parent.

**State**: `state.json` holds, per file, digests of the human side, the
machine side and the reading side as Tawjih last wrote them. A difference
is an edit made outside Tawjih. Projects older than 0.7 start without it.

- `sync` reports such edits, then records the current state;
  `--confirm-machine` sets `built_sha` for files whose machine side was
  edited; `--clean-work` removes `work/` leftovers; `--watch S` repeats.
- `status` lists: stale files; files in a saved path without a machine side;
  machine sides without contracts; machine sides no saved path uses; empty
  human sides; edits outside Tawjih; folders left in `work/`.
- `tag REF WORD...`, `untag REF WORD...`: the header line `tags: a, b`.
  A tag is one word of letters, digits, `-`, `_` or `.`.
- `refs REF`: parent, children, links out and in, each saved path with the
  files it receives from and gives to, shared tags, and machine sides that
  mention the title.
- `clean [--runs DAYS] [--yes]`: `work/` folders, run records older than
  DAYS, and links to missing files are removed with `--yes`; files with a
  missing parent and unreadable paths are reported only.
- `audit [REF | --path NAME]` parses each code side and reports, with line
  numbers, imports of process, network, file-system and code-loading
  modules and calls that run programs, delete, move or write files, open
  files for writing, use the network or turn text into code. Exit status 1
  when there is a finding marked danger. `produce` and `run` print these
  findings before running code. It reads what is written; it is not a
  sandbox.

**Search**: `--rank` scores the title, each reading passage and each
paragraph of the other sides with Okapi BM25 (k1 1.5, b 0.75) over words
of two or more letters. `index --backend ollama|openai [--model M]` writes
`index/embeddings.json`: provider, model and, per piece of the human and
reading sides, its digest and vector; pieces whose digest is already there
are not embedded again. `--semantic` embeds the query with the same provider
and ranks pieces by cosine similarity.

**Outputs**

- `export` writes, per file in tree order, a heading at its depth with its
  number and title, its tags, its human side, with `--machine` its
  instructions and code, and unless `--no-reading` its reading passages as
  quotations. HTML escapes all text, marks every block `dir="auto"`, and
  loads MathJax 3 from jsDelivr when it finds `$...$` (`--no-mathjax`).
- `pack` writes a zip holding `manifest.json` (version, files, roots,
  paths), `files/<id>.md` for the branch or the paths' files, and
  `paths/<name>.path` for the named paths and every saved path whose files
  are all in the pack. `unpack` accepts only those entry names, refuses
  existing ids unless `--new-ids` (which renames them in files and paths),
  attaches the roots under `--parent` (levels shifted) or as new trees, and
  renames a clashing path `NAME-2`, `NAME-3`, ...
- `ingest [--with TOOL]` writes Markdown. `auto` takes the first installed
  of: for `.pdf` docling, marker (`marker_single`), pdftotext; for `.docx`
  pandoc when the document holds Office Math, else the built-in reader;
  for `.epub` pandoc, the built-in reader; `.odt` and `.rtf` pandoc;
  `.pptx` docling. Pandoc writes Markdown without spans, divs or
  attributes and formulas as `$...$`. The built-in `.docx` reader takes
  headings from the style's outline level or a style named "heading N" (or
  "عنوان N"), list paragraphs as `- `, tables as `| a | b |`, Office Math
  as its flattened text between `$`; the built-in `.epub` reader uses the
  HTML reader in spine order.
- `serve` answers `GET /health`; with `Authorization: Bearer TOKEN`,
  `GET /paths` (name, steps, whether it has code) and `POST /paths/NAME`
  with `{"input": "..."}`, which runs the path and returns `{"result",
  "messages"}`; 401 without the token, 403 for a path with code unless
  started with `--allow-code`, 404, 400 for a bad body, 413 above 1 MB, 500
  when the run fails. Runs are serialised.
- `eval NAME` reads `paths/NAME.cases.jsonl` (or `--cases`): per line
  `{"input", "expect", "match", "name"}`. `contains` (default for text) and
  `not-contains` compare case-insensitively with each expected string;
  `equals` compares the trimmed output; `regex` searches; `json` (default
  when `expect` is an object) requires every expected key with an equal
  value. The record is `runs/eval-NAME-<time>.json`; exit status 1 if a
  case fails.
- `dataset -o F --source eval|runs|steps` writes one JSON object per line,
  `{"messages": [user, assistant]}` or with `--format prompt` `{"prompt",
  "completion"}`; `--meta` adds where it came from. `eval`: passed cases
  (`--include-failed` for all); `runs`: finished productions, from the
  input kept in their record; `steps`: each cached model answer with its
  prompt. Duplicates and empty answers are skipped.

## Library

`deposit FILE [--part N|TITLE ...]` converts the source to text with `#`
headings, by extension: `.txt` as is; `.md` (setext headings, code fences
protected); `.tex` (in this order: `\input`/`\include` read in except
when commented out; code environments and `\verb` protected; comments
removed; the document's own commands and `\newtheorem` environments read
and expanded; the body taken after `\begin{document}` only when
`\documentclass` opens the file, up to the last `\end{document}`;
mathematics protected; then sectioning commands, labelled theorem-like
environments, `- ` items, `[footnote: …]`, `[ref: …]`, `[cite: …]`,
accents and special characters; a remaining command keeps its arguments,
separated by spaces, or its name; mathematics and code put back last); `.html` (`h1`-`h6`,
MathML replaced by its TeX annotation or `alttext`); `.xml`/`.ptx`
(PreTeXt: divisions, `xi:include`, `<m>` → `$…$`, `<me>`/`<md>` → `$$…$$`,
blocks numbered per chapter with one shared counter, `xref` replaced by the
target's label; Sage, index and images left out; other XML gives its text).
PDF, Word, EPUB, ODT and RTF are refused. A body line that would start with
`#` is indented by one space. `--part` keeps the top-level divisions named
by position or title. The index records the format.

`filter` splits a book on its `#` headings. Each passage is titled with the
headings above it, joined by ` > ` (`Chapter 3 > 3.3 Subgroups > Definitions
and Examples`), since two sections may share a title. A book without
headings is cut into passages of about `--size` characters.

## Governance

**Lock.** `locked: yes` makes `save` refuse any change to a file's content
key: title, sides, examples, contracts, model, retries, fallback, approve,
split, weight, each, tags and links. Parent, level and order may change, so
a locked file can be moved. `rm`, `archive` and `rollback` (without
`--force`) refuse locked files. Only `unlock` writes a locked file.

**Aliases.** `resolve` takes an id, then a number, then an alias
(case-insensitive, one match). An alias is one word, not an id and not a
number, and unique in the project.

**Review.** `reviewed_sha` is the SHA-256 of the content key when the file
was reviewed; a file is "changed since reviewed" when the two differ.

**Stage.** `stage/<id>.<side>.json` holds `id`, `side`, `text`, `base` (the
side when staged), `why` and `staged`. `--apply` writes `text` as `edit`
would (a version in `history/`, `built_sha` or `examples_sha` updated) only
when the side still equals `base`.

**Mounts.** `mounts.json` maps a name to a project folder, relative to this
one. Mounted files are loaded with `mount` set, are never saved, recorded in
`state.json` or removed, and their roots sort after the project's own. An id
used in both projects is an error.

**FOR EACH.** A step with `each` takes a JSON list: the input when `each`
is `yes`, else the list under that key of the input object. Its machine
side runs once per item (an item that is not a string is passed as JSON);
`expects` and `produces` apply to each item. Its output is
`{"items": [...]}`, each answer parsed as JSON when it is JSON.

**Sandbox.** With `--sandbox` a code side runs in `python -I` with a
temporary working folder and only `PATH` and `PYTHONIOENCODING` in its
environment; it receives `code`, `input`, `origin`, `vars`, `steps`,
`meta`, `linked` (as data) and limits as JSON on standard input and returns
`output` and `vars` on standard output. On POSIX it sets `RLIMIT_AS`
(memory, default 512 MB), `RLIMIT_CPU` (the timeout) and `RLIMIT_FSIZE`
(16 MB).

**Releases.** `releases/NAME.zip` holds `release.json` (`name`, `created`,
`tawjih`, `note`, `files`: path → SHA-256, `digest`: SHA-256 of the sorted
`path digest` lines) and the files of `files/`, `paths/`, `redact.txt`,
`prices.json` and `mounts.json`. `verify` recomputes both levels.
`rollback` saves `before-rollback-<time>` first, deletes files of `files/`
and `paths/` not in the release, writes the release's files, and records the
state. `snapshot` is `release create snapshot-<time>`. `seal.json` has the
same `files` and `digest`; `seal --sign` writes `seal.json.asc` with
`gpg --detach-sign --armor`.

**Archive.** `archive/` holds the files of archived branches unchanged;
nothing reads them. `--restore ID` brings back ID and the archived files
below it, under its old parent when that still exists, else as a new tree.

**Templates.** `templates/NAME.json` holds `from` and `files`: for each, the
index of its parent in the list, its level relative to the first, and its
text. `scaffold` gives every file a new id.

**gc.** Versions in `history/` are grouped by id and sorted newest first;
those beyond `--keep` (or older than `--days`) are removed, except the
newest version of a file no longer in the project.

**format.** Each side: trailing spaces removed, three or more newlines
reduced to two, leading and trailing blank lines removed; examples
separated by one blank line; the title's spaces collapsed; repeated tags
removed.

**Schedules.** `schedules.json` maps a name to a job: `kind` (`every` with
`seconds`, `at` with `HH:MM`, or `change` with `files` and `seen`, the digest
of their content keys), `path`, `input` or `input_file`, `backend`, `model`,
`allow_code`, `paused`, `last_run`, `last_run_ts`, `last_status`.
`schedule --run-due` runs each job that is due once, with approval denied,
and records the outcome. An `at` job is due once a day, after its time.

## Management statements

`do` reads statements separated by new lines, `/`, `;` or `؛` (outside
quotes, which shlex rules govern; a line starting with `#` is skipped).
Each starts with a verb and becomes one command:

| Statement | Command |
|---|---|
| `CREATE t [UNDER\|INTO r] [FROM tpl]` [أنشئ، انشئ؛ تحت، في؛ من] | `new t --parent r`, or `scaffold tpl --title t --parent r` |
| `EDIT r SIDE s [USING x] request` [عدّل، عدل؛ جانب؛ بواسطة] | `edit r --side s --ask request --backend B [--model x] --stage` (`--yes` instead of `--stage` with `do --yes`). x names a provider when it is one, else a model. s: HUMAN [بشري], MACHINE or INSTRUCTIONS [آلي، الي، تعليمات], CODE [كود], READING [قرائي], EXAMPLES [أمثلة] |
| `MOVE r UNDER\|INTO d`, `COPY r UNDER\|INTO d` [انقل، انسخ] | `move r --to d`, `copy r --to d` |
| `MERGE b INTO a` [ادمج] | `merge a b` |
| `DELETE r` [احذف] | `rm r` (`--yes` with `do --yes`) |
| `CHECK [r]` [افحص] | `check [--branch r]` |
| `GC` [نظّف، نظف] | `gc` (`--yes` with `do --yes`) |
| `PATH name ...` [مسار] | `path name ...` |

Every statement is translated before any runs; one that is not understood
stops all. Without `--run` only the translation is shown. With it, the
commands run in order and the first failure stops the rest; `MERGE` is
skipped without `--yes`. These words are a vocabulary of their own, not
reserved in the path language.

## MCP server

`mcp` speaks JSON-RPC 2.0, one message per line, over standard input and
output (MCP stdio transport; protocol versions 2025-06-18, 2025-03-26 and
2024-11-05, the client's choice when supported). Methods: `initialize`,
`ping`, `tools/list`, `tools/call`; notifications get no reply; a batch, an
unknown method or a malformed message gets a JSON-RPC error. A tool that is
not allowed is a JSON-RPC error (-32602); a refused or failed call is a
result with `isError: true` and the reason as text.

Tools take only the arguments of their `inputSchema`: strings with a
pattern and length, enums and booleans. A file is a string matching
`^\w[\w.\-]{0,63}$`, resolved as `resolve` does. Free text is set on the
command's arguments after parsing, never parsed itself. Commands run with
standard input empty, standard output and error captured, and approval
`deny`. Before serving, the process duplicates its standard output for the
protocol and points file descriptor 1 at standard error.

**Approval.** With `--human-approval always` (the default) every tool of
the write level except `tawjih_propose`, and every tool of the run level,
needs a person; with `run` only the run level; with `never` none. First the
arguments are checked and the action is tested for a sure refusal (an
unknown file in `ref`, `parent`, `to`, `src`, `dst` or `fallback`; an
existing path without `replace`; a missing path; a path with code steps
when the server has no `--allow-code`), which is returned at once. Then,
when the client declared the `elicitation` capability at `initialize`, the
server sends `elicitation/create` with a message describing the action
(for runs: provider, model, steps with instructions, characters, a token
estimate of characters / 4, model calls from steps x (1 + retries), and
code) and the schema `{approve: boolean}`; only `action: accept` with
`approve: true` runs it. Messages arriving meanwhile are handled after the
answer. Without elicitation, or when the client answers it with an error,
the action is written to `requests/rYYYYMMDD-HHMMSS-XXXX.json` (`tool`,
`args`, `summary`, `status: pending`, `backend`, `model`, `allow_code`) and
the tool returns `PENDING` with the id. `approve ID --yes` runs it with
those settings and stores `result` and `status` (`done` or `failed`);
`--no` sets `declined`; `tawjih_request` reads it.

**Data notice.** `tawjih_show`, `tawjih_search`, `tawjih_staged` and the
result of `tawjih_request` begin with a notice that the text is data;
lines matching `INJECTION_RE` (phrases such as "ignore previous
instructions", "تجاهل التعليمات") are listed in a warning.

`tawjih_propose` calls `stage_change` (Governance, Stage) with `why`
prefixed `(proposed through MCP)`; it refuses locked and mounted files.
`tawjih_run` and `tawjih_eval` use `--backend` and `--model` from the
command line, `allow_code` and `sandbox` both equal to `--allow-code`.
`manual` is refused as a backend, and `--allow-code` needs `--allow-run`.
**Durable runs.** `tawjih_run` with `key` (matching `[\w.:-]{1,128}`)
and `wait` (0-600 seconds, default 30): the key's fingerprint is the
SHA-256 of the path, input, backend, model and `allow_code`. A key file
`mcp-runs/keys/<sha256(key)[:32]>.json` (`{run, fingerprint}`) is created
exclusively, so two clients cannot start two runs. Then
`mcp-runs/<id>.json` (id `mYYYYMMDD-HHMMSS-XXXXXXXX`) is written with
`status: working`, before the id is returned, and a separate process
(its own session, or a detached process on Windows) sets `pid` and
`started`, runs the path once as `tawjih_run` would, and replaces the file
with `status: completed` and `output`, or `failed` and `error`. Files are
replaced in one step. A key already used with the same fingerprint
returns its run (`existing: true`), with no approval and no new run; with
another, the error `idempotency_conflict` (with the key's `run`), and
nothing starts. A request refused by the checks (an unknown path, code
without `--allow-code`) is `invalid_request` and leaves the key unused.
Answers are JSON: `{"run": {id, status, path, key, created, started,
finished, ttl_seconds, expires, poll_seconds (while working), existing,
output and notice (completed), error}}`, or `{"error": {code, message}}`
with `not_found` for an unknown or expired id; the tool result is an
error for `failed` runs and for errors. `tawjih_run_status` (listed with
the run level, but read-only and never approved) reads a run; a run whose
process has ended while `working` becomes `failed`, and so does one whose
process never started within 120 seconds. `tawjih_run_cancel` (never
approved: it can only stop work) marks a working run `cancelled` and stops
its process and what it started (its process group, or `taskkill /T` on
Windows); an ended run is returned as it is. The first end of a run
stays: a worker that finishes after a cancel or an expiry does not
overwrite it. `mcp --run-ttl HOURS` (default 24) sets `ttl_seconds`: on
every keyed call and status read, a working run older than that is
stopped and marked `failed`, and a run ended longer ago than that is
deleted with its key file, so the key is free again. Without `key`,
`tawjih_run` is unchanged.

Each call appends `{time, tool, args, status}` to
`history/mcp-YYYYMMDD.jsonl`, with `title`, `text`, `input`,
`statements`, `why` and `query` replaced by `<N characters>`.

## Architectures

An architecture is a node tagged `architecture` whose machine face's
instructions hold a JSON object, the specification:

| Key | Value |
|---|---|
| `schema` | 1 |
| `family` | `decoder` |
| `layers`, `hidden`, `heads`, `kv_heads`, `ffn_hidden`, `vocab`, `context` | whole numbers above 0 |
| `ffn` | `swiglu`, `gelu` or `relu` |
| `norm` | `rmsnorm` or `layernorm` |
| `positions` | `rope` (with `rope_theta` above 0), `learned` or `none` |
| `tie_embeddings`, `bias` | true or false |
| `moe` | null, or `{"experts": E, "top_k": K}` with 2 ≤ E and 1 ≤ K ≤ E, and optionally `"router_loss": C`, 0 ≤ C ≤ 1 (default 0.001), and `"router_jitter": J`, 0 ≤ J < 1 (default 0) |
| `dropout` | from 0 up to, not including, 1 |
| `name`, `notes`, `derived_from` | optional; `derived_from` is the id of the source |

Any other key is an error. `hidden` must divide by `heads`; `kv_heads` must
divide `heads` (equal: MHA, 1: MQA, else GQA); with `rope` the head size
`hidden / heads` must be even. Parameters, with h = hidden, d = h / heads,
k = kv_heads · d, f = ffn_hidden, b = 1 with bias else 0:

- embedding: vocab · h, plus context · h with learned positions;
- attention per layer: 2h² + 2hk + b(2h + 2k);
- MLP per layer: 3hf + b(2f + h) for swiglu, 2hf + b(f + h) otherwise; with
  `moe`, E times that plus h · E for the router (per token: K times plus
  the router);
- norms: h each for rmsnorm, 2h for layernorm; two per layer and one final;
- head: vocab · h unless `tie_embeddings`.

`arch derive` and `arch mutate --yes` make the new node a child of the
source (its level plus one, at most 6) with a `derived-from` link.
`arch export` maps rmsnorm + swiglu + rope to a Llama configuration
(Mixtral with `moe`, which allows no bias; `router_aux_loss_coef` is the
router loss C and `output_router_logits` is true when C > 0, so that the
load-balancing loss is part of the training loss; `router_jitter_noise` is
J), and layernorm + gelu + learned
positions with bias, tied embeddings and MHA to GPT-2; any other
combination is refused. `arch build` writes a job (see Runtimes) whose
`out/validation.json` holds the parameters counted by the library, the
logits' shape and the loss for two random sequences, whether the count
matches, and for MoE `router_loss` (the load-balancing loss, which must be
finite when it is used), `router_loss_in_training`, and `expert_load`: per
layer, the share of the top-K choices each expert received on the random
sequences; it is kept in `models/architectures/ID/`.

## Runtimes

Runtimes are read from `$TAWJIH_RUNTIMES`, else
`$XDG_CONFIG_HOME/tawjih/runtimes.json`, `%APPDATA%\tawjih\runtimes.json`
on Windows, or `~/.config/tawjih/runtimes.json`, never from a project:
`{"default": NAME, "runtimes": {NAME: {"kind": ..., ...}}}`. `local` exists
without an entry. Kinds: `local`; `ssh` with `host` (user@machine),
optional `python` and `workdir` (default `tawjih-jobs`); `command` with
`submit` and optional `status`, `logs`, `cancel`, `collect`, `check`
command lines, in which `{job}` is the job folder (quoted), `{id}` its id,
`{name}` its name and `{workdir}` the setting. A setting that looks like a
key or password is refused.

A job is `models/jobs/ID/` in the project: `run.sh` (it changes to its own
folder, writes `pid`, runs the command with output to `log.txt`, then
writes its exit status to `exit`), the files the command needs at relative
paths, `out/` for its results, and `job.json` (id, name, runtime, command,
where results go, status). A local job runs here and is waited for; an ssh
job is copied with scp to `workdir/ID` and started with nohup; a command
job runs `submit`. A status of `0` is done and another number failed.
`collect` brings `out/` back (scp, or the `collect` command) and copies it
to where the job's results go. Starting a job whose runtime is not this
computer needs `--yes`, and is refused when the project's policy has
`allow_network` other than true.

## Model servers

`tawjih server` (`خادم`) starts, watches and stops the programs that serve
models. They are not part of Tawjih: it writes their command line, runs it
in the background and reads their HTTP addresses. Servers are kept in the
project's `servers.json`; a running server's process id, its log and
`started.json` (command, time, who) are in `servers/NAME/`, and each start,
stop, prepare and api call is a line of `history/servers-DATE.jsonl` with
`by`.

| Engine | Program | Common settings it takes | KV cache |
|---|---|---|---|
| `vllm` | `vllm serve` | tp, pp, context, mem, served-name; key in `VLLM_API_KEY` | fp8, fp8_e4m3, fp8_e5m2 |
| `sglang` | `python -m sglang.launch_server --enable-metrics` | tp, pp, context, mem, served-name; `--api-key` | fp8, fp8_e5m2, fp8_e4m3 |
| `lmdeploy` | `lmdeploy serve api_server` | tp, context, mem, served-name; `--api-keys` | int8, int4 (`--quant-policy`) |
| `trtllm` | `trtllm-serve` | tp, pp, context, mem | |
| `triton` | `tritonserver` (the model repository) | | |
| `aphrodite` | `aphrodite run` | tp, pp, context, mem, served-name; `--api-keys` | fp8 |
| `tabby` | `python main.py` in `--dir` | context | fp16, q8, q6, q4 |
| `litellm` | `litellm --config` | key in `LITELLM_MASTER_KEY` | |
| `ollama` | `ollama serve` (`OLLAMA_HOST`, `OLLAMA_CONTEXT_LENGTH`, `OLLAMA_KV_CACHE_TYPE`) | context | f16, q8_0, q4_0 |
| `llamacpp` | `llama-server --metrics` | context, served-name; `--api-key` | f16, q8_0, q4_0 |
| `custom` | `--command "PROG ARGS"`, `{model}` `{host}` `{port}` filled in | | |

A setting an engine does not take is refused; any argument of the engine
goes to it as it is with `--pass ARG` (repeatable), and a variable with
`--env KEY=VALUE` (not for keys). `--gpus 0,1` sets `CUDA_VISIBLE_DEVICES`
and `HIP_VISIBLE_DEVICES`; `--gpus auto` chooses, when the server starts,
as many GPUs as tp x pp with the most free memory and at least `--min-free`
MiB, from `nvidia-smi`; without it, or without enough GPUs, nothing starts.
A key is read from the variable named by `--api-key-env` when the server
starts and is never written or shown. The host is `127.0.0.1` unless
`--host` says otherwise.

| Action | Does |
|---|---|
| `engines`, `gpus` | the engines and what they take; the GPUs and their free memory |
| `add NAME`, `set NAME` | keep a server's settings (`--provider`: also a provider) |
| `list`, `show NAME`, `rm NAME` | the servers; one's command line and addresses |
| `start NAME [--wait S]`, `stop`, `restart` | run it in its own session, its output to its log; refused when its port is used (with the process that holds it); `--wait` waits for its health; `stop` ends it and what it started |
| `status [NAME]` | running or not, health, models, GPU memory of its processes |
| `logs NAME [--lines N] [--follow]`, `metrics NAME [--grep W]` | its log; its Prometheus metrics |
| `api NAME METHOD PATH [--data JSON]` | any request to it (flush a cache, load a model, reload a config, make a key), with `--key-env VAR` and `--key-header NAME` |
| `provider NAME [PROVIDER]` | a provider of this project at its address |
| `prepare NAME [STEP] --out DIR [--tool-arg ARG]` | lmdeploy `awq` (`lmdeploy lite auto_awq`), trtllm `build` (`trtllm-build`), run once before serving |
| `bench NAME` | `--requests N` at `--concurrency C`, with `--prompt`, `--prompt-file` or `--from-file REF` (a file's machine side as it is sent), `--max-tokens`, `--vary` (each prompt different, so none is answered from a cache); time per request (median, 95th percentile), output tokens per second; `history/bench-NAME-STAMP.json` with the GPUs, settings and `by` |
| `unit NAME [--docker --image IMG]` | a systemd unit (written to `servers/NAME/`) or a `docker run` command, to start it with the computer; not with `--gpus auto` |
| `unit --all` | a unit for every server (those with `--gpus auto` left out) and `tawjih-servers.target`, which starts, restarts and stops them together, in `servers/units/` |
| `tune NAME --set KEY=VALUE [--restart]` | change settings by name: a common one (`mem`, `tp`, `pp`, `context`, `kv_cache`, `served_name`) or the engine's own flag without dashes, in its spelling (`schedule-policy=lpm`; trtllm's with underscores); the engine's own name of a common setting changes that setting; `true` is the flag alone, `false` or empty removes it. Engines read these when they start: `--restart` restarts a running server. Ollama is tuned with `--env` |
| `kill PID` / `kill --port-of PORT` | a process Tawjih did not start (one holding a port): shows its command line; stops it only with `--yes` (never process 1 or Tawjih itself), noted with `by` |

## Hardware

`tawjih hw ACTION` (`عتاد`) works under `hardware/`. Every action prints its
plan; `--run` executes it.

- `probe [--deep] [--save] [--json]`: the profile `tawjih.hardware.v1`. It
  holds the processor's name, logical CPUs, instruction sets of interest
  (from `/proc/cpuinfo` flags), caches, memory, NUMA nodes, GPUs and the
  toolchains on PATH. `--deep` asks `numactl` and `hwloc`; `--save` writes
  `hardware/profile.json`.
- `affinity --cores LIST [--numa N] [--name NAME] -- COMMAND`: writes a
  launcher to `hardware/affinity/NAME.sh` (or `.ps1`). It uses `hwloc-bind`,
  else `numactl`, else `os.sched_setaffinity`, or ProcessorAffinity on
  Windows. Cores outside 0..CPUs−1 are refused. `--run` needs the policy's
  `allow_code` and `allow_hardware_control`.
- `compile SOURCE|REF [--name] [--mca]`: compiles with `-O3 -march=native`
  by default; a file's code side is written to a source file first.
  `hardware/builds/NAME/build.json` records the commands, `node_or_label`
  and the `NAME_mca.txt` report. `--run` submits the build as a job on a
  runtime.
- `mlir INPUT [--pipeline] [--target cpu|cuda|rocm|tpu] [--emit-llvm]`:
  writes `mlir-opt` (and `mlir-translate`) commands and
  `hardware/mlir/NAME/NAME_pjrt.json` with the target's PJRT environment.
- `route REF [--apply --yes]`: a backend, compiler flags and core pinning
  for the file, from its words and the profile. `--apply` adds the tag
  `hw:BACKEND` and records it in `hardware/routes.json`.
- `firmware list|check|update`: the `fwupdmgr` commands. `update --run`
  needs the policy's `allow_firmware_update` and `--yes`, and is noted in
  `history/servers-DATE.jsonl`.
- `bios [--save] [--json]`: `tawjih.firmware.v1`, with `firmware` (the
  readings) and `findings` (what they mean). Nothing is written to the
  firmware.
  - On Linux the readings come from:
    - `/sys/class/dmi/id` (vendor, product, board, BIOS vendor, version,
      date and release, chassis type);
    - `/sys/firmware/efi`, whose presence means UEFI, else `legacy`;
    - the EFI global variables `SecureBoot`, `SetupMode`, `BootCurrent`,
      `BootOrder` and `Boot####` (`EFI_LOAD_OPTION`: attribute bit 0 is
      active, then a UTF-16 description);
    - `/sys/class/tpm/tpm*/tpm_version_major`.
  - On Windows they come from `HKLM\HARDWARE\DESCRIPTION\System\BIOS`,
    `PEFirmwareType` (1 legacy, 2 UEFI) and `UEFISecureBootEnabled`. The TPM
    and the boot entries are null there.
  - Each finding has `topic`, `value`, `meaning`, `advice` and `level`
    (`info`, `note` or `warn`). Notes are given for:
    - a BIOS date three or more years old, except on a virtual machine;
    - placeholder fields;
    - legacy mode;
    - Secure Boot off;
    - no TPM.

    Setup mode on is a warning. A virtual machine is recognised by its
    vendor, product or BIOS strings. `--save` writes `hardware/bios.json`.
- `sensors [--save] [--json]`: `tawjih.sensors.v1`.
  - `sensors`: hwmon `temp*` (°C, with `_max` and `_crit`), `power*` (W)
    and `fan*` (RPM), plus RAPL package power from two `energy_uj`
    readings 0.5 s apart.
  - `gpus`: from `nvidia-smi`: temperature, power and its limit, SM clock
    and its maximum, fan and use; then AMD and Intel GPUs from
    `/sys/class/drm` with their temperature, power and use where shown.
  - `warnings`: a temperature within 5 °C of its critical or high limit; a
    GPU at 85 °C or more; a GPU drawing 97% or more of its power limit.
  - `notes`: what could not be read.
- `vram [REF | --params N] [--precision] [--kv-precision] [--context]
  [--batch] [--layers --kv-heads --head-dim] [--train] [--json]`: an
  estimate, `tawjih.vram.v1`.
  - weights: parameters × bytes of the precision (fp32 4; bf16 and fp16 2;
    fp8 and int8 1; int4 0.5).
  - KV cache: 2 × layers × KV heads × head size × bytes × context × batch,
    in bf16 for quantised weights unless `--kv-precision`.
  - `--train`: brings the total to 16 bytes a parameter.
  - overhead: 10% of the sum, plus 512 MiB on each GPU.
  - An architecture file gives the parameters (by `arch`'s count), the
    layers, the KV heads, the head size and the context.
  - `fit`: the GPUs with enough free memory alone, and the smallest k for
    which the k GPUs with the most free memory each hold total/k + 512 MiB.
- **GPUs.** NVIDIA GPUs come from `nvidia-smi --query-gpu=index,name,
  memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,
  power.draw,power.limit,pci.bus_id`, with the NUMA node from
  `/sys/bus/pci/devices/ADDR/numa_node`. AMD (`0x1002`) and Intel (`0x8086`)
  GPUs come from `/sys/class/drm/cardN/device`:
  - `mem_info_vram_total` and `mem_info_vram_used`, `gpu_busy_percent` and
    `numa_node`;
  - `hwmon*/temp1_input` and `power1_average`;
  - a name from `pci.ids` when installed.

  They are indexed per maker in PCI order, which is the order ROCm and
  Level Zero usually number them. The variable that selects them is
  `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `ZE_AFFINITY_MASK`.
- `plan NAME (--params N | --arch REF) [model options] [--strategy S]
  [--preserve-cores N] [--gpus LIST --cores LIST] [--save] [--run]
  [--json] [-- COMMAND]`: `tawjih.plan.v1`. It uses the GPUs whose free
  memory is known, per maker, never mixing makers.
  - Order of the GPUs, by strategy:
    - `balanced` and `memory-priority`: free memory, descending;
    - `gpu-priority` and `performance-priority`: use, then free memory;
    - `energy-efficient`: power drawn, then free memory.
  - The set is the smallest prefix whose GPUs each hold total/k + 512 MiB
    (`vram`'s estimate), and the maker with the smallest such set wins.
    `performance-priority` takes only k that are powers of two.
    `memory-priority` adds one GPU when under 10% of the first GPU's free
    memory would be left. `cpu-priority` takes no GPU.
  - With no set, the plan is on the processor when RAM available holds the
    total (for every strategy but `gpu-priority` and
    `performance-priority`); else it is not feasible.
  - NUMA node: the one all chosen GPUs report, else the first node when
    there are several. Cores: that node's CPUs (or all of them), less the
    lowest `--preserve-cores`. `OMP_NUM_THREADS` is the number of cores.
  - `--save` writes `hardware/plans/NAME.json`. An earlier one becomes
    `NAME.previous.json`. With a command, `NAME.sh` or `NAME.ps1` exports
    the variables and binds the cores.
  - `--run` needs `allow_code`, and `allow_hardware_control` when fewer
    cores than the machine's are bound. It is noted in history.
- `bench NAME [--try SPEC ...] [--repeat N] [--warmup N] [--timeout S]
  [--run] [--json] -- COMMAND`; `bench NAME --approve RUN [--candidate
  LABEL]`.
  - SPEC is `KEY=VALUE` words: `cores=`, `numa=`, `gpus=` (the maker's
    selecting variable), `threads=` (`OMP_NUM_THREADS` and
    `MKL_NUM_THREADS`), `label=`, or an upper-case variable name.
  - The baseline runs the command as it is. Warm-ups run first and are not
    counted; then each repetition runs every candidate once, in order.
  - A run records its seconds, exit code, `ru_maxrss` from `wait4`
    (POSIX), RAPL joules (when `energy_uj` is readable) and the highest
    hwmon temperature after it.
  - Summary: median, p95, mean, stdev, min and max of the passing runs,
    failures, the highest temperature, the median joules and the peak
    memory.
  - A candidate holds when it had no failures, `--repeat` ≥ 3, speedup
    (baseline median / its median) ≥ 1.03, its p95 < the baseline's
    median, and no run came within 5 °C of the lowest hwmon limit. The
    winner is the holding candidate with the largest speedup.
  - Records: `hardware/bench/NAME-STAMP.json` (`tawjih.bench.v1`) and
    `.md`. `--run` needs `allow_code`, and `allow_hardware_control` with
    `cores=` or `numa=`.
  - `--approve` writes the candidate's variables, cores and node to
    `hardware/plans/NAME.json` (an earlier one becomes
    `NAME.previous.json`), marks the run `approved` and notes it. It never
    changes a system setting.
- `report inventory|sensors|bench|plans|audit [--format md|csv|json]
  [-o FILE] [--run-id RUN]`:
  - `audit`: the `hw ...` entries of `history/servers-*.jsonl`;
  - `bench`: the latest run unless `--run-id` names one.

  CSV columns are the union of the rows' keys. Lists and objects are
  written as text.

## Routing

`tawjih route explain REF [--prefer local|cloud] [--json] [--apply --yes]`
(`موجه`) estimates the file's work. Its tokens are counted from its title,
human side, instructions and code, at four Latin characters or 4/3 of a
non-Latin character a token. It is heavy at more than 6000 tokens or when
tagged `complex` or `heavy`.

A provider's tier is `local` for kinds that send nothing (`dry`,
`manual`) or an address on this computer, else `cloud`. Providers are
rejected, with the reason recorded, when:
- the file is tagged `private`, `local-only` or `no-cloud` and the provider
  is in the cloud;
- the policy's `allow_network` is not `true` and the provider is in the
  cloud;
- the provider's breaker is open.

The rest are ordered with the preferred tier first (light work: local;
heavy: cloud), the default provider first within a tier. The first is
selected. `--apply --yes` sets the file's `model:` to the provider's name;
a run then calls that provider, with its own model.

`route status` lists every provider's breaker: closed, open, or half-open
when the cooldown has passed. `route trip NAME [--cooldown S]` opens a
breaker, and `route reset [NAME]` closes them. Breakers live in
`history/breakers.json`, shared with `provider set --breaker`. A model call
skips a provider whose breaker is open, whether or not it sets
`--breaker`.

## Agents

`tawjih agent run GOAL [--execute] [--max-turns N] [--no-verify]
[--provider NAME] [--json]` (`وكيل`). Without `--execute` it records the
run's plan (`planned`) and asks no model.

With `--execute`, the agent works in three stages:
1. **Planner.** It gets the goal and the files' numbers, ids and titles,
   and answers with `{"summary", "target_nodes", "steps"}`.
2. **Executor.** It works in turns, at most `min(--max-turns,
   max_agent_turns)`. Each answer is `{"thought", "tool", "args"}`, and the
   tools are:
   - `list_nodes`;
   - `read_node {ref}`;
   - `search {text}`;
   - `propose_stage {ref, instructions?, code?, human?, why?}`: staged in
     `stage/ID.SIDE.json` as `edit --stage` does, after code is compiled to
     check it;
   - `finish {summary}`.
3. **Verifier.** It gets the staged text and answers with `{"approved",
   "issues", "notes"}`.

Private files (tagged as for routing) are refused to `read_node`,
`propose_stage` and `search`'s sides under `sandbox_isolation` `strict`.
Under `process` they are refused when the provider is in the cloud.

A run's status is one of:
- `completed`: finished, and verified or not asked to be;
- `needs_review`: the verifier did not approve;
- `aborted_loop`: the same tool and arguments as the turn before;
- `turn_limit`, `no_answer` or `no_plan`.

The trace, with every turn and its observation, the staged files and `by`,
is written to `history/agents/ID.json`. `agent list` and `agent show ID`
read the traces.

## Optimizing instructions

`tawjih optimize run REF --cases FILE [--execute] [--propose N]
[--candidate-file FILE ...] [--holdout F] [--seed S] [--provider NAME]
[--opt-model M] [--judge MODEL [--judge-backend NAME]] [--max-calls N]
[--json]` (`تحسين`); `optimize list`; `optimize show RUN [--json]`;
`optimize approve RUN [--candidate ID]` (`اعتمد`); `optimize reject RUN`
(`ارفض`).

- **Cases.** The format of `eval`'s cases. Names must differ.
- **Split.** Cases are ordered by `sha256(seed + JSON of the case)`, and the
  first `round(n × holdout)` of them, at least 1 and at most `n - 2`, are
  held out. `holdout` is between 0 and 0.5, and 0.3 by default. Under four
  cases, or with `--holdout 0`, nothing is held out, and the record has a
  note saying so.
- **Candidates.** `baseline` is the instructions as they are. The others:
  - `constraints`: the baseline plus a section asking for the answer alone,
    in Arabic when the instructions have more Arabic than Latin letters,
    else in English;
  - `examples`: the baseline plus up to three train cases, not those with
    match `judge`, and only when some cases are held out;
  - `model-K`: the provider's answer to a request showing the baseline and
    up to six failed train cases, and the earlier proposals;
  - `file:NAME`: a file's text.

  Empty candidates and candidates identical to another are skipped, with a
  note.
- **Measurement.** Each case's prompt is the run-time prompt of the file
  (`build_prompt`), with these instructions and the case's input. It is
  sent through `call_model`. A provider error counts as a failed case. The
  code side is not run.
- **Recommendation.** A candidate qualifies when it passes more train cases
  than the baseline and no fewer held-out ones. Among those that qualify,
  the most held-out passes wins, then the most train passes, then the fewest
  tokens.
- **Limits.** Before anything is asked, the planned calls are counted:
  `(candidates + 1) × (cases + judged cases) + N`. A run over `--max-calls`
  (200 by default) is refused. A file whose tags include a private tag (as
  for routing) is refused under `sandbox_isolation` `strict`, and with a
  cloud provider under `process`.
- **Record.** `history/optimize/RUN.json` has the schema
  `tawjih.optimize.v1`. It holds:
  - `by`, the file, the provider and the cases file with its sha256;
  - the split;
  - the baseline's sha256;
  - every candidate's text, diff, train and holdout tallies, tokens, p95
    seconds, and its result on every case;
  - `recommended` and the notes;
  - `status`, which is `planned` (not written), `pending`, `staged` or
    `rejected`, and `decision` with `by` and `at`.

  `history/optimize/log.md` gets a table for each run and a line for each
  decision.
- **Approval.** It needs a `pending` run, and a candidate (the recommended
  one unless `--candidate` names another, never `baseline`). The file must
  exist, must not be locked, and its instructions' sha256 must equal the
  run's baseline. Then `stage_change(..., "instructions", text, why)`
  writes `stage/ID.instructions.json`, and `stage --apply` writes the file.

## The assistant

- **One tool, checked in Tawjih.** `assistant.check_args` takes a command
  line as a list and either refuses it (`Refused`) or returns what runs:
  the command must be in `ALLOW`, each option in that command's own list,
  none in `NEVER`; `show` gets `--type human --type science` when it names
  none; `edit` gets `--stage`; `report` takes only project, deps, history,
  flow, errors. A command naming a file refuses one tagged private when
  `sandbox_isolation` is strict, or process and the model is not local.
- **`propose REF --side human|reading --text T [--why W]`** is the
  assistant's own: it writes `stage/ID.SIDE.json` through `stage_change`,
  with why `assistant: W`.
- **Running.** `run_tool(root, args, runner, tier)` runs the checked line in
  this process (`captured(rerun)`: output caught, stdin empty, a `die`
  turned into an exit code); a refusal is exit 2.
- **The built-in loop** (`Assistant`): each turn the model gets the rules,
  the conversation and the tool results, and answers one JSON object,
  `{"tawjih": [...]}` or `{"answer": "..."}`; text that is neither is an
  answer. At most `max_agent_turns` calls a message; the same call twice in
  a row stops. Each conversation is `history/assistant/assist-*.json`
  (`tawjih.assist.v1`: by, provider, tier, messages with their calls).
- **Agent Zero Lite.** `assist install` writes
  `A0LITE_HOME/config/<project path>/.a0lite/plugins/tawjih/assistant/`
  (plugin.json, `extensions/tawjih.py`): A0 Lite's per-folder root, so it
  loads only in the project. When `TAWJIH_ASSIST=1` (set by
  `assist --a0lite`), the extension registers the tool `tawjih` (which runs
  `tawjih -p PROJECT assist tool -- ARGS` with the Python that installed
  it), removes every other tool after `extensions.tools.list_tools`, and
  puts the rules in place of A0 Lite's `system.md` after
  `extensions.agent.system_prompt`. An outside assistant counts as a cloud
  model for private files.

## Tasks, research and MCP servers

- **tasks.json** (`tawjih.tasks.v1`): `next`, and `tasks`, each with `id`
  (T1, T2 ...), `title`, `status` (todo, doing, blocked, done, dropped),
  `priority`, `due`, `files` (stable ids), `tags`, `notes`, `created`, `by`
  and `history` (`at`, `by`, `action`, and `from`/`to`, `note`,
  `changed`). `by` carries `via: assistant (built-in|a0lite)` when the
  assistant made the change. Written whole, through a temporary file.
- **Policy.** `allow_web` and `allow_mcp`, false by default; making either
  true loosens the policy and needs `--yes`. research also needs
  `allow_network` true.
- **What leaves.** `research.private_leak(st, *texts)` takes every file
  tagged private (`router.PRIVATE_TAGS`) and refuses when what would be sent
  (URL-unquoted, folded) holds one of its runs of five words (24 characters
  or more), its id, or its title of 12 characters or more. `check_url`
  takes http and https only, and refuses a host that resolves to a private,
  loopback, link-local, reserved or multicast address
  (`TAWJIH_RESEARCH_ALLOW_LOCAL=1` lifts this, for tests or a local mirror).
- **Sources.** Each lookup writes `history/research/R-*.json`
  (`tawjih.research.v1`: id, kind fetch|web|papers|cite|mcp, asked, at, by,
  sources [{title, url, doi}], and per kind engine, failed, chars, status).
  `reports` reads them (kind `research`) and the task histories (kind
  `task`).
- **Services.** Wikipedia's search API, SearXNG (`/search?format=json`),
  Brave, Tavily; arXiv (Atom), Crossref (`/works`, `/works/DOI`), OpenAlex
  (`/works`). Each address moves with `TAWJIH_<NAME>_URL`. Papers from
  several sources are kept once per DOI, else per title.
- **MCP client.** `tawjih.mcp.json`: `servers` (or `mcpServers`), each
  `command`, `args`, `env`, and optionally `tools`. A call starts the
  server, sends `initialize` (2025-06-18) and `notifications/initialized`,
  then `tools/list` or `tools/call`, one JSON-RPC message a line, and waits
  at most 120 s an answer. Text content is printed; URLs in it are the
  record's sources.
- **The assistant** checks `task` (not rm), `research`, `mcpc list|tools|
  call`, `review` (not `--ok`), `refs`, `trace`, `init`, `doctor`,
  `health`, `provider list|add|set|default|test|fallback`, `schedule` (to
  list) and `runtime list|jobs|status`. `do STATEMENTS [--run]` is
  translated with `script.translate_script`; each command is checked, and a
  destructive statement refuses the whole script.
- **A0 Lite commands.** The plugin registers each Tawjih command (but
  `NOT_TYPED`) as an A0 Lite command, `/NAME`, or `/t-NAME` when A0 Lite
  already has the name or alias, and `/tawjih` (`/t`, `/توجيه`) for any.
  They run as the person typed them. `tawjih a0 [COMMAND]` runs A0 Lite's
  own commands in the project with the plugin on; with no command it lists
  them and the names both have.

## Controlling runs

- **The control file.** A run's id is its log's stem (`runs/ID.md`), kept
  as `run` in its record. Before each step (in every worker, with
  `--max-workers`), the run reads `history/live/control-ID.json`:
  `{"action": "pause"|"resume"|"stop"|"cancel", "skip": {file id: output
  or null}, "by", "at"}`.
- **Pause** sets the run's status to `paused` and looks again every 0.3 s,
  until the action is `resume` or the file is gone. Then the status is
  `running` again.
- **Stop and cancel.**
  - Steps not started are marked `stopped` or `cancelled`; steps already
    running finish.
  - The log and state are written, and the record gets status `stopped` or
    `cancelled` and `steps_done`. The control file is removed, and the
    program exits with status 3.
  - Each request handled is listed in the record's `control` (action, by,
    at, `before_step`).
- **Skip.**
  - A skip in the control file applies to a step that has not started.
  - `--skip REF=OUTPUT` passes OUTPUT on: the step's status is `skipped`,
    `skip` is `given`, and PICK and AMONG apply to OUTPUT.
  - `--skip REF` leaves the step out (`skip`: `left out`), so the steps fed
    by it have no active connection and are skipped.
  - The record's `skip` maps file ids to `given` or `left out`.
- **`--input-from RUN`** takes the input kept in that run's record. RUN is
  a record id, a run id, `last` (this path's last run), or a path's name.
  It cannot go with `--input`.
- **Carrying.** With `--resume`, the steps done in that run are carried:
  their output is taken from its `runs/ID.state.json` when the machine
  side's sha is the same now, the step is not redone, and every step
  feeding it is carried too. A carried step is `done` with `carried`: the
  run id. The record's `carried` (`{from, steps}`) and `resumed_from` say so.
- **`--from REF`** sets `--resume` and adds REF and every step reachable
  from it through the path's connections to `--redo`.
- **`ctl ACTION RUN [STEP] [--with OUTPUT] [--wait [S]] [--yes]`.**
  - It finds a running run by id, path name or `last` (newest), and
    updates the control file. `--wait` waits until the run shows the
    status.
  - `skip` refuses a step that has started.
  - `cancel` needs `--yes`.
  - On a run that is not running: `resume` starts a `stopped` run again as
    `run NAME --resume --input-from ID`, with its backend, `--allow-code`,
    `--max-workers`, `--on-failure` and the steps it left out; `cancel`
    marks a `stopped` record `cancelled`. Anything else is an error.
- **`ps [--days N] [--json]`** lists:
  - runs with a live file (their status, or `gone` when the process has
    ended);
  - the records of the last N days (1) that are `stopped`, `cancelled`,
    `failed` or `partial`, unless a later record resumed them;
  - runtime jobs not finished;
  - servers (running when their pid is alive);
  - schedules (`paused` or `active`).
- **`hw plan NAME --restore`** swaps `NAME.json` and `NAME.previous.json`.
- **In `do`:** `PAUSE`, `RESUME`, `CANCEL`, `STOP`, `SKIP`, `ROLLBACK`,
  `RESTART` and `STATUS`, with their Arabic words. Targets are `RUN`
  (default), `SCHEDULE`, `JOB`, `SERVER`, `FILE`, `RELEASE` and `PLAN`.
  `CANCEL` and `ROLLBACK` are skipped without `--yes`.

## Reports

`tawjih report KIND [--run RUN] [--path NAME] [--since DATE | --days N]
[--only KINDS] [--format md|json|csv|html] [-o FILE]` (`تقرير`); `report
compare RUN RUN`; `report events` (JSON lines).

- **Events.** Each record becomes one or more events of the shape
  `tawjih.event.v1`: `time`, `epoch` (to order events in the same second),
  `kind`, `name`, `status`, `by` (a name), `ref` (the run or record id),
  `files` (file ids), `seconds`, `calls`, `tokens_in`, `tokens_out`,
  `provider`, `model`, `error`, `source` (the record's path) and `details`.
- **Kinds of event and their record:**
  - `run` and one `step` per step: `history/production-ID.json`. A step's
    details hold its number, title, tree, `from` (the files it received
    from), cached, stale and `machine_sha`.
  - `eval`: `runs/eval-*.json`, `passed` when every case passed.
  - `version`: `history/ID-STAMP.md`.
  - `server`, and `hardware` for `hw ...` actions: `history/servers-*.jsonl`.
  - `mcp`: `history/mcp-*.jsonl`.
  - `provider-test`: `runs/provider-tests.jsonl`.
  - `agent`: `history/agents/`.
  - `optimize`: `history/optimize/`.
  - `server-bench`: `history/bench-*.json`.
  - `bench`, `plan` and `build`: `hardware/bench/`, `hardware/plans/` and
    `hardware/builds/*/build.json`.
  - `release`: the `release.json` inside `releases/*.zip`.
  - `job`: `models/jobs/*/job.json`.
  - `staged`: `stage/`.

  Unreadable records are skipped. Events are ordered by time, then epoch.
- **Runs** are named by id, by a path's name (its last run), or `last`.
  `--run` goes with `flow` (that run's steps), `errors`, `history` and `ai`
  (that run's events only), and `compare`.
- **The reports:**
  - `project`: counts of files, trees, files with a machine side, paths,
    runs and failed runs; events by kind.
  - `flow`: each path's runs, and how many times an output went from file
    A to file B (and failed there).
  - `deps`:
    - each path's files and trees;
    - files with a machine side that no path uses;
    - files in a path with no machine side;
    - the ends of paths (files whose output goes nowhere further);
    - links between files;
    - `check`'s errors and warnings.
  - `build`: `hw compile` builds; releases (files, bytes, digest, version);
    runtime jobs.
  - `hardware`: `bench`, `plan`, `hw` and `server-bench` events; and each
    file's step times across runs (median, maximum).
  - `ai`:
    - per provider and model: calls, tokens, seconds, cached steps;
    - `where`: `local` or `cloud`, as `route` decides;
    - cost from `prices.json`;
    - each path's latest evaluation;
    - agent, optimize, provider-test and mcp events.
  - `errors`: failed runs, steps, jobs and provider tests; evaluations with
    a failed case; mcp calls whose status is not ok; `check`'s problems.
  - `history`: every event but steps (`--only` filters by kind).
  - `full`: all of the above.
  - `compare`:
    - the conditions of both runs (path, input sha, provider, model,
      version, resumed, status, seconds, calls, tokens, cached steps), each
      marked same or not;
    - each step side by side, with its machine side `same` or `changed`;
    - notes naming what differs.

    The two must be different runs.
- **Output.** Markdown, HTML, JSON and CSV start from the same sections. A
  CSV with several tables gets a `section` column. Markdown and HTML start
  with when and from what the report was made. A report writes only the
  file `-o` names.
- **In `do`:**
  - `REPORT KIND [FOR path] [FROM run] [FORMAT f] [TO file]`, where FOR
    `project` (`المشروع`) means the whole project;
  - `REPORT COMPARE run run`;
  - `last_run`, `آخر` and `الأخير` mean `last`;
  - `FORMAT PDF` is refused, pointing to HTML.

## Clusters and fleets

`tawjih k8s ACTION [NAME]` (`عنقود`) and `tawjih ansible ACTION NAME`
(`أنسبل`) take a server from `servers.json`.

`k8s manifest` writes a Deployment and a Service named `tawjih-NAME`,
labelled `app.kubernetes.io/name: tawjih-NAME` and
`app.kubernetes.io/managed-by: tawjih`:
- the container: the engine's `image` (only vLLM has one; else `--image`
  is required), its command (the server's argv with host `0.0.0.0`) and
  `containerPort`;
- the key: with `api_key_env`, `TAWJIH_SERVER_KEY` comes first from the
  Secret `tawjih-NAME-key`, key `api-key`; the engine's key argument is
  `$(TAWJIH_SERVER_KEY)` and its key variable has that value. The name of
  the variable on this computer is not written;
- environment: the server's environment without `CUDA_VISIBLE_DEVICES` and
  `HIP_VISIBLE_DEVICES`;
- resources: `nvidia.com/gpu` limits from `--gpus N` or the count in the
  server's `gpus`;
- a readiness `httpGet` on the health path;
- volumes: `/dev/shm` as memory, and with `--claim` a claim mounted at the
  model's path (or `/models`);
- `--replicas` and `--namespace`.

All strings are double-quoted YAML.

The other actions run `$KUBECTL` (else `kubectl` on PATH) with
`--context` and `--namespace` when given:
- `status`: `get deployment,service,pod -l` the name, or `managed-by=tawjih`
  without one, read as JSON;
- `logs`: `logs deployment/tawjih-NAME --tail N`;
- `forward`: `port-forward service/tawjih-NAME LOCAL:PORT`;
- `apply`: `apply -f -`. Without `--yes` it runs `--dry-run=server` instead;
- `scale --replicas N`, `rollback` (`rollout undo`) and `delete` (by the
  label) need `--yes`, and only say what they would do without it.

Changes are noted in `history/servers-DATE.jsonl` (`k8s apply`, `by`,
`namespace`, `context`).

`ansible playbook` writes one play for the group (`--group`, `tawjih`), with
`become`. Its tasks:
- `pip` the engine's package (`--install`; known for vllm, sglang,
  lmdeploy, aphrodite and litellm);
- create `/var/lib/tawjih`;
- with `api_key_env`, `/etc/tawjih/NAME.env` (0600, `no_log`) holding
  `TAWJIH_SERVER_KEY` and the engine's key variable, each
  `lookup('env', tawjih_key_env)` on the controller (`tawjih_key_env` is
  a play variable); the unit passes `${TAWJIH_SERVER_KEY}` as the key
  argument;
- the unit `/etc/systemd/system/tawjih-NAME.service`: `ExecStart=/usr/bin/env`
  and the argv, listening on `--listen` or the server's host, `User=--user`;
- `systemd` with `daemon_reload`, `enabled` unless stopped, and `state`
  (`--state started|restarted|stopped`);
- unless stopped, `uri` on the health path, retried 60 times every 10 s.

`ansible run` writes the playbook to `servers/ansible/NAME.yml`, the
inventory from `--hosts` to `servers/ansible/hosts.ini` (`user@host` gives
`ansible_user`), or takes `-i`. It runs `$ANSIBLE_PLAYBOOK` (else
`ansible-playbook`) with `--limit`, adding `--check --diff` without
`--yes`. Done runs are noted as `ansible STATE`.

`k8s` actions other than `manifest`, and `ansible run`, are refused unless
the policy's `allow_network` is `true`.

## Batches

`tawjih batch NAME --inputs-dir DIR --backends P1,P2 [--pattern GLOB]
[--per-backend N] [--out DIR]` (`دفعة`) runs the saved path once for each
matching file of the folder, as `run NAME --input-file FILE --backend P` in
a process of its own. The providers share the inputs: each takes the next
when it is free (`--per-backend` at a time), so one server per GPU works
through a batch together. Each run writes its ordinary record; its answer
and messages go to `FILE.out` and `FILE.log` in `--out` (default
`runs/batch-NAME-STAMP/`), and `batch.json` lists every run (provider,
status, seconds), the time and `by`. Steps marked `approve` are not asked:
`--approve deny` (default) or `auto`. Exit status 1 when a run failed.

## Program layout

`tawjih.py` adds its folder to `sys.path`, imports the package `tawjihlib`,
copies every name of its modules into its own namespace and runs `main()`.
The modules, in order: `core`, `providers`, `tracing`, `engine`, `commands`,
`library`, `manage`, `outputs`, `evaluate`, `governance`, `runtimes`,
`serving`, `arch`, `script`, `mcpserver`, `home`, `monitor`, `cli`. A module
imports only from those before it, by name, and only the standard library
from outside; each lists its names in `__all__`.

## Live runs

While a path runs, the run keeps `history/live/PID-NAME-STAMP.json`: the
record that goes to `history/` at the end, without the input text. It is
written when the run starts, when each step starts and when each step
ends, by replacing the file whole, and removed when the run ends (done,
partial or failed). Each step carries `status` (`waiting`, `running`,
`done`, `failed`, `skipped`, or `stopped` if the step was interrupted),
`started_at` (seconds since the epoch) and `seconds` (its wall time). The
record carries `pid`, `t0` and, at the end, `seconds`. A live file whose
process no longer exists belongs to a run that was stopped. `tawjih top`
reads these files, the records in `history/`, `models/jobs/` and the
project's servers (`servers.json`, `servers/NAME/`; each server's health
asked at most every 5 seconds, and the CPU, memory and GPU memory of its
process group: it and what it started), and each GPU's model, use and
memory from `nvidia-smi` (its use beside the cores as GPU0, GPU1, …; its
memory as VRAM0, VRAM1, … with what is free, red under `--min-free` MiB, default 8000; the GPUs at or above
it are those `--gpus auto` could take). AMD and Intel GPUs from
`/sys/class/drm` follow, tagged A0, A1 … and I0, I1 … (GPUA0, VRAMA0).
Their use is `—` and their memory "not shown" where the driver does not
show it. They are never counted as free for `--gpus auto`. It writes nothing unless a key
asks: on a chosen server `s` starts it, `x` stops and `r` restarts it
(each pressed twice), `t` reads `KEY=VALUE ...` on the last line and tunes
it as `server tune`, `f` empties SGLang's cache (`POST /flush_cache`), `d`
shows the `batch` command for the running servers that are providers;
each is noted in `history/servers-DATE.jsonl` with `by`. `L` switches
English and Arabic (`--lang ar` starts in Arabic): Arabic words, the two
columns swapped. `top --json` lists the servers too.

## Dashboard

`tawjih dashboard [--lang ar|en] [--min-free MIB] [--interval S]
[--read-only]` (`لوحة`) shows the board of `top` in a Tkinter window on this
computer. There is no browser, HTTP server, port or connection: the window
reads the project and the computer as `top` does, and only a server's
health check talks to that server.

Panels: the system (the processor's name and each GPU's model; CPU and each
core, memory, disk, each GPU's memory as VRAM N and its use as GPU N; the
GPUs at or above `--min-free`), the servers, the trees with each file's runs, the
runs (and jobs and servers), the details of the chosen row (a run's steps,
or a server's health, settings, CPU, RAM, command and log) and the last
servers' actions. The data is read in a thread at most once a second and
every `--interval` seconds (2 by default; `+`/`-` change it).

Keys: `↑↓` choose; `s`, `x`, `r`, `t`, `f`, `d` act on the chosen server as
in `top` (`x` and `r` ask first; `t` asks for `KEY=VALUE ...`); `L` switches
the language; `q` quits. Each action is noted in
`history/servers-DATE.jsonl` with `by`. With `--read-only` no key acts.

The window is Arabic (right to left, the columns mirrored) or English;
`--lang` chooses it at the start, Arabic by default. Where Tk does not
shape text (`tk windowingsystem` is `x11`), the board joins Arabic letters
itself (Arabic Presentation Forms-B, lam-alef ligatures) and orders each
line right to left: Arabic runs reversed with brackets mirrored, Latin
letters and digits kept left to right, neutral characters taking the
direction of their neighbours. Without `tkinter` the command stops with
the package to install (`python3-tk`, `python3-tkinter`). `top` takes
`--lang ar|en` too (English by default; `--arabic` is `--lang ar`).

## Traces

With `--trace`, a run is sent at its end as one OTLP/HTTP JSON request to
`LANGFUSE_HOST` + `/api/public/otel/v1/traces` (Basic authentication with
`LANGFUSE_PUBLIC_KEY:LANGFUSE_SECRET_KEY`, `x-langfuse-ingestion-version:
4`), or to `TAWJIH_OTLP_ENDPOINT` with `TAWJIH_OTLP_HEADERS`. Spans:

- the root, `path NAME`, `langfuse.observation.type` `chain`, with the input
  and the result;
- one per step that ran, under the root: `NUMBER TITLE`, type `span` (or
  `tool` for a step with code), level `ERROR` when it failed and `WARNING`
  when skipped or stopped, metadata `file_id`, `number`, `tree`,
  `machine_sha`, `status`;
- one per model call, under its step: type `generation`, with
  `langfuse.observation.model.name`, the input and output as sent and
  received (after redaction), and `langfuse.observation.usage_details`
  `{"input", "output"}` when the provider reports tokens.

Every span carries `langfuse.trace.name`, `langfuse.trace.tags` (`tawjih`
and the trees), `langfuse.release` and, when there is one,
`langfuse.session.id`. Texts are cut at 100,000 characters. A request that
fails is written to `history/traces-pending/` as it would have been sent.
