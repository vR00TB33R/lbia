# LBIA: benchmark any local LLM

One command to measure a local model's **speed**, **coding** and **tool calling** with
well-known community benchmarks, so you can pick the best model for your hardware.

- **Speed** with [llama-benchy](https://github.com/eugr/llama-benchy): prompt reading and
  generation tokens/second, as the conversation grows from 0 to 16K tokens.
- **Code** with [Inspect AI](https://inspect.aisi.org.uk/)'s HumanEval: 164 Python problems;
  each answer is tested inside a Docker sandbox.
- **Tools** with Inspect AI's [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html)
  (Berkeley Function Calling Leaderboard): 1,698 tool-calling samples, from single calls
  to multi-step tasks, plus knowing when *not* to call a tool.

It works with any server that speaks the OpenAI API: llama.cpp, Ollama, LM Studio, vLLM,
Strata, KoboldCpp and others. It can also start llama.cpp for you from a Hugging Face model.

## Requirements

- **Linux or macOS** (on Windows, use WSL2).
- **Python 3.10+** with the `venv` module. On Debian and Ubuntu: `sudo apt install python3-venv`.
  To use a Python other than `python3`: `PYTHON=python3.12 ./bench doctor`.
- **Docker**, for the code suite only: it runs each answer in a sandbox.
- **Internet access** on first use: Python packages, the benchmark datasets, the sandbox image
  and tokenizers from Hugging Face. `.venv/` is reinstalled whenever `requirements.txt` changes.
- **llama.cpp**, only if bench should start the model for you (`--hf`, `--gguf`). It looks for
  `llama-server`, then `llama serve`; set `LLAMA_SERVER` to use another command.

## Quick start

```bash
./bench doctor                                   # what's installed, which servers are running
./bench run --url http://127.0.0.1:8080/v1 --quick   # ~10 minutes: a first look
./bench run --url http://127.0.0.1:8080/v1           # ~1 hour: the full run
./bench report                                   # compare every model you've run
```

No server running? Let bench start llama.cpp, benchmark, and stop it:

```bash
./bench run --hf unsloth/Qwen3-8B-GGUF:Q4_K_M --quick
./bench run --gguf ~/models/my-model.gguf --server-args "--n-cpu-moe 8"
```

## Commands

| Command | What it does |
|---|---|
| `./bench doctor` | Checks Python, Docker, llama.cpp and your GPU, and lists model servers answering on common ports. |
| `./bench run [speed] [code] [tools]` | Benchmarks one model. Without suite names it runs all three. |
| `./bench report [NAME...]` | One table of every run in `results/`. |
| `./bench view` | Opens Inspect's log viewer to read each question, the model's answer and its score. |
| `./bench stop [NAME...]` | Stops running benchmarks (default: all of them). Finished samples are kept. Ctrl+C does the same. |
| `./bench resume NAME` | Continues a stopped run with its original settings: finished suites are skipped, a stopped suite picks up at the next sample. |

Useful `run` options (`./bench run --help` lists all):

| Option | Meaning |
|---|---|
| `--url URL` / `--hf REPO:QUANT` / `--gguf FILE` | Which model: a running server, or one for bench to start with llama.cpp. |
| `--model ID` | Model id to request. Required when a server lists several (Ollama, LM Studio). |
| `--name NAME` | Results folder name (default: from the model). bench refuses to mix two models in one folder. |
| `--quick` | 20 HumanEval + 100 BFCL samples and a short speed sweep. |
| `--thinking` | Let reasoning models think. Off by default: faster and comparable across models. |
| `--tokenizer REPO` | Hugging Face repo with the model's tokenizer, for exact speed prompt sizes. Guessed if omitted. |
| `--parallel N` | Concurrent requests (default 1). When bench starts llama.cpp, also its number of slots. |
| `--ctx N`, `--server-args "..."` | Context per request and extra llama.cpp flags when bench starts the server. |
| `--api-key KEY` | For servers that require one (or set `BENCH_API_KEY`). The speed tool takes it on its command line, so other users of the machine can see it in `ps`. |

### Notes for some servers

- **Context size.** BFCL needs 16K tokens of context per request. llama.cpp reports its context
  and bench warns when it is too small. Ollama doesn't report it, and silently cuts long prompts
  short, which lowers scores without errors: start it with `OLLAMA_CONTEXT_LENGTH=16384` or more.
- **Thinking off.** bench turns thinking off with `chat_template_kwargs`, which llama.cpp and
  vLLM honor. Ollama and LM Studio ignore it, so reasoning models there may still think; their
  scores and speed are then not comparable with thinking-off runs.

## Reading the results

```
Run                    Gen tok/s  Gen @deep  Prompt tok/s  Code (HumanEval)  Tools (BFCL)                      Date
gemma-4-26b-a4b-iq4xs  -          -          -             94.5% of 164      80.1% of 186, stopped (186/1698)  2026-12-08
```

- **Gen tok/s**: how fast answers appear. Above ~30 feels fluid for chat.
- **Gen @deep**: the same, with a long conversation already in context: 16K tokens in a full
  run, 4K in a quick one, less if the server's context is smaller (the column says which).
- **Prompt tok/s**: how fast it reads input. This decides how long coding agents wait on big files.
- **Code / Tools**: share of samples passed, and how many ran. Only compare runs with the same N.
  An unfinished suite shows its score so far, then `running (done/total)` or `stopped (done/total)`;
  finish a stopped one with `./bench resume NAME`. Treat partial scores as a preview: samples come
  in a fixed order (BFCL one category at a time), so the final score can differ a lot.

Every run uses temperature 0 and, unless you pass `--parallel`, one request at a time, so results
are repeatable and fair. Everything for a run is in `results/<name>/`: `speed.json`, `inspect/`
(full logs) and `target.json` (the model, settings, GPU, llama.cpp build and tool versions).
Speed depends on what else uses the GPU, so note other running servers before comparing.

## Always-on servers (optional)

[`serve/`](serve/README.md) sets up three llama.cpp servers as systemd user services, for
editor completion, chat and embeddings (made for [llama-vscode](https://github.com/ggml-org/llama.vscode)).
It is independent of `bench`, which can benchmark those servers like any other.

## For AI agents

[`AGENTS.md`](AGENTS.md) tells coding agents how to help someone set this up and choose a model.
Claude Code also picks up the skill in `.claude/skills/benchmark-local-model/`.

## Layout

```
bench               entry point: sets up .venv, then runs bench.py
bench.py            the whole CLI in one file
requirements.txt    pinned Inspect AI, inspect_evals and llama-benchy
tests/              unit tests: python3 -m unittest discover -s tests
serve/              optional always-on llama.cpp servers (systemd)
results/            one folder per benchmarked model (git-ignored: stays on your machine)
AGENTS.md           instructions for AI coding agents
```

## License

MIT: see [LICENSE](LICENSE).
