# tawjih — توجيه أوامر الآلة

**Direct a language model through small text files that you write and
review yourself, join them into paths, and know where every answer came
from.** Knowledge is kept in trees of small files; each file has a human
side, a machine side (instructions for a model and optional Python code), a
reading side with its sources, and optional worked examples. When a path
runs, only the machine side is sent; every run is saved and can be traced.

Python 3.11 or later, standard library only, Linux and Windows.
**Experimental:** the test suite passes, but no real AI provider has been
used with it yet.

The first command on a terminal asks who you are (your name, and if you
like an email or an ORCID); runs, approvals and reviews are recorded under
that permanent id. It stays on your computer.

```
pip install tawjih
tawjih                 # who you are (the first time), then the home screen
tawjih home start      # your first project, step by step
tawjih init
tawjih new "Mathematics"
tawjih new "Algebra" --parent 1
tawjih tree
```

## Tawjih AI 0.04.0 (a separate product)

Tawjih 0.20.0 is unchanged. Tawjih AI is numbered on its own, in the repository only: it is not uploaded to PyPI (publish.yml refuses it), and is used from its folder.

- **The assistant: `tawjih assist`** (مساعد). Files, books, human language, tasks, reports, search, reviews, references, setting up and research advice. Its one tool is a tawjih command that Tawjih checks; what it writes to a human or reading side is staged for you. Built in on Linux, macOS and Windows; with `--a0lite`, Agent Zero Lite (`pip install a0lite`, Linux and macOS) with a plugin that leaves it only that tool.
- **Tasks: `tawjih task`.** Status, priority, due dates, files and notes, with history in reports.
- **Research: `tawjih research`.** The web (Wikipedia, SearXNG, Brave, Tavily), papers (arXiv, Crossref, OpenAlex), a page, a DOI, with sources recorded. Off until the policy says `allow_web: true`; text of private files is never sent.
- **MCP servers: `tawjih mcpc`.** Tawjih as an MCP client, behind `allow_mcp`.
- **Commands side by side.** Tawjih's commands inside Agent Zero Lite (`/tree`, `/task` ...), and A0 Lite's in Tawjih (`tawjih a0 ...`); names both have are kept apart, not merged.

## What's new in 0.20.0

- **This machine's hardware: `tawjih hw`.**
  - `probe`, `affinity`, `compile` (with `llvm-mca`), `mlir` (PJRT), `route`, and firmware updates through fwupd.
  - `bios`: reads the firmware (BIOS or UEFI, board, Secure Boot, TPM, boot entries) and explains each reading. It never writes.
  - `sensors`: temperatures, power and fans.
  - `vram`: the GPU memory a model needs, and which GPUs it fits on.
  - `plan`: GPUs, a NUMA node and cores for a model, by strategy.
  - `bench`: settings measured round-robin against a baseline; the winner's settings are kept.
  - `report`: inventory, sensors, bench runs, plans and the audit trail.
  - NVIDIA, AMD and Intel GPUs are read, also in `top`, `dashboard` and `health`.
- **Providers and changes.** `tawjih route` picks a provider per file and explains why. `tawjih agent` plans, reads files and stages changes for review, and never writes a file. `tawjih optimize` measures other wordings of a file's instructions on held-out cases and stages the better one.
- **Reports.** `tawjih report` reads every record Tawjih keeps into one list of events, and reports on the project, flows between files, dependencies, builds, hardware, AI use, errors and history. It also compares two runs. Formats: Markdown, CSV, JSON and HTML.
- **Run control.** `tawjih ctl` pauses, resumes, stops (resumable without redoing finished steps), cancels or skips a step of a running run, between its steps. `tawjih ps` shows every run, job, server and schedule. `run --from REF`, `--skip REF[=OUTPUT]` and `--input-from RUN` do the same from the start.
- **In `do`.** `REPORT`, `PAUSE`, `RESUME`, `STOP`, `CANCEL`, `SKIP`, `ROLLBACK`, `RESTART` and `STATUS`, in English and Arabic.
- **New policy keys.** `allow_hardware_control`, `allow_firmware_update`, `sandbox_isolation` and `max_agent_turns`.

## Features

- A path language in English and Arabic: `TO`, `AND`, `IF … ELSE` (also
  `IF key = value`, and `IF tokens > N` on the size of a step's output),
  `AMONG … BY key`, `THROUGH`, `LINK`, `CALL`, with per-step `EACH`,
  `APPROVE`, `USING` (a provider for one step), `RETRY … UNTIL`, `PICK`.
- Contracts between steps (keys or a JSON Schema), staleness when sources
  change, a cache to resume.
- Named providers (`providers.json`): Ollama (with `num_ctx`), any
  OpenAI-compatible server, Anthropic and Google Gemini, with options sent
  as given, retries, backoff and fallback chains; keys stay in environment
  variables.
- Model servers (`tawjih server`): vLLM, SGLang, LMDeploy, TensorRT-LLM,
  Triton, Aphrodite, TabbyAPI, LiteLLM, Ollama, llama.cpp or any command;
  start, stop, health, logs, metrics, tuning, GPUs by free memory
  (`--gpus auto`), AWQ and TensorRT-LLM builds, benchmarks, systemd and
  Docker units. `tawjih batch` shares a folder of inputs among servers.
  `tawjih k8s` runs a server on Kubernetes (its manifest, apply, status,
  scale, rollback, through kubectl) and `tawjih ansible` on your own
  machines as a systemd service (through ansible-playbook); nothing
  changes without `--yes`.
- Rate limits (`--rate 60/min`) and circuit breakers (`--breaker 5/60`) per
  provider, `run --chaos` to test retries, fallbacks and breakers with
  injected failures, and `tawjih health`: keys, providers, breakers,
  servers, GPUs and installed libraries in one report.
- Each file is a folder of three faces under one code, number and title:
  human, machine and science (`show REF --type machine`).
- Steps at the same time (`--max-workers`), going on past a failed branch,
  and `ITERATE` to run a whole path again on its result.
- An architecture lab (`tawjih arch`): model architectures as files, exact
  parameter counts, variants, mixture-of-experts routers (load-balancing
  loss, jitter, expert shares), a Hugging Face configuration, and a build
  check with transformers; runtimes (`tawjih runtime`) for long jobs here,
  over ssh, or on a service you drive.
- A home screen in the terminal (`tawjih` alone): the project at a glance,
  the commands as cards, and `tawjih home TOPIC` explanations.
- `tawjih top`: a live board like btop, the runs of paths and the files of
  the trees beside every counter of the computer: each core, memory, disk,
  network, each GPU's use and memory (VRAM), and the processor and GPU
  models; model servers with their health, CPU, RAM and GPU memory, and
  keys to start, stop, restart, tune and flush them. Arabic or English.
- `tawjih dashboard`: the same board in a window on this computer
  (Tkinter), with no browser, web server or network; Arabic (right to left,
  letters joined on Linux) or English.
- `run --trace`: each run as a trace in Langfuse or any OpenTelemetry
  collector (OTLP/JSON, no extra library), texts after redaction.
- A project policy that can only restrict: no code, local providers only,
  always sandboxed, a least level of human approval.
- Evaluation: cases from the examples, a path compared with the model asked
  directly, `--repeat N --min-pass K` for a model that does not always
  answer the same, baselines, datasets with SHA-256 manifests, lineage with
  `trace`; records keep the model version the provider reports.
- Governance: locks, review, staged proposals, sealed releases, schedules.
- `tawjih mcp`: an MCP server for AI assistants, where a person approves
  every write and every run; with a key, a run is durable (it survives a
  disconnect, can be cancelled, and is never started twice).
- `tawjih whoami`: everyone has a permanent id, and records say who ran,
  approved and reviewed.
- Checked on every change with CodeQL, fuzzed with ClusterFuzzLite, and
  released with Sigstore signatures.
- `tawjih do`: management statements in English or Arabic, including
  `REPORT` and run control (`PAUSE`, `STOP`, `RESTART FROM` …).
- `tawjih report`: one view of every record, and two runs compared.
- `tawjih ctl` and `tawjih ps`: control a run between its steps, and see
  every operation's state.
- `tawjih hw`: the processor, memory, GPUs of every maker, sensors and the
  firmware (read only), GPU-memory estimates, placement and measured
  settings.

Full documentation, the example project, the Linux windows and the optional
training bridge are in the repository. The bridge (`plugins/neural_bridge.py`:
SFT and DPO with LoRA, QLoRA, DoRA, PiSSA, LoHa, IA3, VeRA, OFT, prompt
tuning and other PEFT methods, here or on a rented GPU over ssh) is one
file that works beside this package; it takes any TRL or `TrainingArguments`
setting (`--train-arg`), `from_pretrained` settings (`--model-arg`) and
several GPUs (`--gpus N`):
<https://github.com/AlmodinyMk/LLM-tawjih-Model-building>
([العربية](https://github.com/AlmodinyMk/LLM-tawjih-Model-building/blob/main/readme_ar.md)).

![How Tawjih is built](https://raw.githubusercontent.com/AlmodinyMk/LLM-tawjih-Model-building/main/docs/images/architecture-en.png)

![tawjih dashboard: each core, RAM, each GPU's memory and use, the model servers, the trees, the runs and the actions](https://raw.githubusercontent.com/AlmodinyMk/LLM-tawjih-Model-building/main/docs/images/dashboard-en-0.17.png)

Licensed CC BY-NC-SA 4.0: noncommercial use with credit and the same
license for adaptations; commercial use needs permission from the author.
