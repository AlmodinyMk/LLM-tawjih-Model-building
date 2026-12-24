# Platforms that work with Tawjih

[العربية](platforms.ar.md)

Tawjih 0.20.0 works with these platforms as released, with no plugin: a
provider is a name in `providers.json` (`tawjih.py provider add`), and traces
go wherever the environment says. Keys stay in environment variables and are
never written to disk.

> **Disclosure.** Some links below are the author's referral links. Where a
> platform gives the new user something for signing up through one, it says
> so; where it gives the new user nothing, it says that too. The author may
> receive credits or a commission from what you spend. Tawjih works the same
> whether or not you use them.

## Inference APIs (OpenAI-compatible)

Each one is the `openai` kind with its own address. Pick the model from the
platform's own model list; the names below are only examples.

| Platform | `--base-url` | Key variable (your choice of name) |
|---|---|---|
| Together AI | `https://api.together.ai/v1` | `TOGETHER_API_KEY` |
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| Fireworks AI | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` |

```
export GROQ_API_KEY=...
tawjih.py provider add groq --kind openai --base-url https://api.groq.com/openai/v1 \
    --api-key-env GROQ_API_KEY --model llama-3.3-70b-versatile
tawjih.py provider test groq
tawjih.py provider fallback local groq      # local first, Groq when it fails
```

None of these four has a public discount code for new users today.

## GPU clouds (your own model server)

On RunPod, Lambda or Vast.ai you rent a machine, run a model server on it
(Ollama, or vLLM, SGLang, llama.cpp ...), and point Tawjih at it.

The safe way is an SSH tunnel, so the server is never open to the internet:

```
# on the rented machine
ollama serve &            # listens on 127.0.0.1:11434
ollama pull qwen2.5:7b

# on your computer
ssh -N -L 11434:localhost:11434 USER@HOST -p PORT     # from the platform's SSH line
tawjih.py provider add gpu --kind ollama --base-url http://localhost:11434 --model qwen2.5:7b
tawjih.py provider set gpu --num-ctx 32768
tawjih.py provider test gpu
```

A vLLM server started with `--api-key` is the `openai` kind instead, at
`http://localhost:8000/v1` through the tunnel. Do not expose an Ollama port
publicly: Ollama has no keys of its own.

| Platform | What a new user gets | Link |
|---|---|---|
| RunPod | Credits between $5 and $500, once you spend your first $10 (RunPod's referral program; the author gets the same and a commission paid in credits) | https://runpod.io?ref=yja8yq2j |
| Lambda | Nothing through a link. Researchers can apply for Lambda's research grant themselves. | https://lambda.ai |
| Vast.ai | Nothing extra: Vast's referral program gives the new user no bonus | https://vast.ai |

Stop or delete the machine when you are done: these platforms charge while
it runs, and some charge for storage while it is stopped.

## Traces and observability

| Platform | With Tawjih 0.20.0 |
|---|---|
| Langfuse (cloud or self-hosted) | Built in. Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`, then `run --trace` (or `TAWJIH_TRACE=1`). |
| Helicone | As a provider: its AI Gateway is OpenAI-compatible. `provider add helicone --kind openai --base-url https://ai-gateway.helicone.ai/v1 --api-key-env HELICONE_API_KEY --model ...`. Helicone then logs each call. |
| Weights & Biases (Weave) | **Not yet.** Weave takes OpenTelemetry traces as protobuf only; Tawjih sends OTLP as JSON (standard library only). |
| Any other OTLP/HTTP collector that accepts JSON | `TAWJIH_OTLP_ENDPOINT` (the full traces URL) and `TAWJIH_OTLP_HEADERS` (`name=value,name=value`). |

Nothing is traced unless you ask, the project's policy is obeyed, and
`TAWJIH_TRACE_CONTENT=0` sends only names, times, models and counts.

The terms of each platform's programs change. This page was checked on
2026-12-24; check the platform's own page before you rely on an offer.
