# LBIA: llama-benchy + Inspect AI

Find the best local LLM for your own computer, and keep checking as new ones come out. lbia
measures a model's **speed**, **coding**, **tool calling** and **long-context recall** with
well-known community benchmarks, through the server you actually run it on: llama.cpp, Ollama,
LM Studio, vLLM, Strata, KoboldCpp or anything else that speaks the OpenAI API. It can also start
llama.cpp for you from a Hugging Face model.

## Why lbia

- **Set up in minutes, with help.** A general framework such as EleutherAI's
  lm-evaluation-harness asks you to choose and configure tasks. lbia is one install and one
  command. It is made for people moving their AI work onto their own hardware for privacy, often
  with a frontier assistant such as Claude doing the setup: [`AGENTS.md`](AGENTS.md) and a Claude
  Code skill tell the assistant how to run lbia, read the results and recommend a model.
- **Built to repeat.** New local models come out every week. Benchmark versions are locked and
  every run uses the same samples, so a run today and a run next month are measured the same way,
  on your hardware, and the comparison holds.
- **Speed and quality in one table.** Speed-only tools such as llama.cpp's `llama-bench` don't
  score answers, and quality frameworks don't measure speed. lbia puts both side by side, so
  trade-offs like "8 points better at code, 35% slower" are visible at a glance.
- **It tests what you actually serve.** Requests go through your server's API, so results include
  your quantization, chat template, context size and server flags.
- **Made for the computer you use.** On a gaming desktop or workstation, the GPU also runs your
  other work. Benchmark while you 3D-model or play, compare with an idle run, and see what the
  model really delivers. Each run records the GPU and its memory in use, and a run can stop and
  resume at any time without losing finished samples.
- **Honest numbers.** Every score comes with its 95% confidence interval, so you can tell a real
  difference from noise.

## Suites

| Suite | Benchmark | Measures |
|---|---|---|
| `speed` | [llama-benchy](https://github.com/eugr/llama-benchy) | Prompt reading and generation tokens/second, as the conversation grows from 0 to 16K tokens. |
| `code` | [LiveCodeBench Pro](https://arxiv.org/abs/2506.11928), easy and medium | Competitive programming problems (Codeforces style), answered in C++ and judged in a Docker sandbox. New problems are added every quarter, so models are less likely to have seen them in training. Hard: expect low scores from local models. |
| `tools` | [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) | Tool calling, from single calls to multi-step tasks, plus knowing when *not* to call a tool. |
| `long` | Needle in a haystack | Finding one fact hidden in a long text, at several lengths up to the server's context. Graded by the model itself on a 1 to 10 scale. |
| `ifeval` | [IFEval](https://arxiv.org/abs/2311.07911) | Following formatting and length instructions ("answer in 3 bullet points"). Scored by rules. |
| `mmlu_pro` | [MMLU-Pro](https://arxiv.org/abs/2406.01574) | Knowledge and reasoning in 14 subjects; 10-choice questions. Full runs use a fixed 1,000 of its 12,000. |
| `gpqa` | [GPQA Diamond](https://arxiv.org/abs/2311.12022) | 198 graduate-level science questions. Chance is 25%. |
| `aime` | AIME 2026 | 30 competition math problems. Meaningful only with `--thinking`. |

`lbia run` runs `speed`, `code`, `tools` and `long`. Name suites to choose
(`lbia run --url URL ifeval gpqa`), or add `--all` for every one.

## Install

You need **Linux or macOS** (on Windows, use WSL2) and [**uv**](https://docs.astral.sh/uv/getting-started/installation/).
uv fetches Python 3.11+ itself if your system lacks it.

```bash
git clone https://github.com/vR00TB33R/llama-cpp.git lbia
cd lbia
./install.sh
```

This installs the `lbia` command (in `~/.local/bin`) with the exact dependency versions in
`uv.lock`, so everyone runs the same benchmark code, and Tab completion for bash, zsh and fish:
commands, options, suite names, your saved runs and `.gguf` files. Open a new terminal afterwards.

- **Update:** `git pull && ./install.sh`
- **Uninstall:** `./install.sh --uninstall` (your saved runs are kept)

Also needed:

- **Docker**, for the code suite only: it runs each answer in a sandbox.
- **A Hugging Face login**, for the code suite only: LiveCodeBench Pro's problems are in a gated
  dataset. Accept its terms at <https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro>
  (free account, access is immediate), then run `uvx --from huggingface_hub hf auth login` or set
  `HF_TOKEN`. `lbia doctor` checks it; without it, lbia skips the code suite and says why.
- **About 15 GB of disk**, for the code suite only: its test cases, downloaded once to the Hugging
  Face cache (`~/.cache/huggingface`) and reused by every later run. lbia warns first (and asks, at
  a terminal), then fetches 16 files at a time: minutes on a fast connection. `lbia doctor` shows
  how much is left to download.
- **llama.cpp**, only if lbia should start the model for you (`--hf`, `--gguf`). It looks for
  `llama-server`, then `llama serve`; set `LLAMA_SERVER` to use another command.
- **Internet access** on first use of each suite: the benchmark datasets, the sandbox image and
  tokenizers from Hugging Face.

## Quick start

```bash
lbia doctor                                       # what's installed, which servers are running
lbia run --url http://127.0.0.1:8080/v1 --quick   # a first look, in minutes (no slow suites)
lbia run --url http://127.0.0.1:8080/v1           # numbers worth comparing (hours)
lbia report                                       # compare every model you've run
```

No server running? Let lbia start llama.cpp, benchmark, and stop it:

```bash
lbia run --hf unsloth/Qwen3-8B-GGUF:Q4_K_M --quick
lbia run --gguf ~/models/my-model.gguf --server-args "--n-cpu-moe 8"
```

## Commands

| Command | What it does |
|---|---|
| `lbia doctor` | Checks Python, Docker, llama.cpp and your GPU, and lists model servers answering on common ports. |
| `lbia run [SUITE...]` | Benchmarks one model: the default suites, the ones you name, or `--all`. |
| `lbia report [NAME...]` | One table of every saved run. |
| `lbia view` | Opens Inspect's log viewer to read each question, the model's answer and its score. |
| `lbia stop [NAME...]` | Stops running benchmarks (default: all of them). Finished samples are kept. Ctrl+C does the same. |
| `lbia resume NAME` | Continues a stopped run with its original settings: finished suites are skipped, a stopped suite picks up at the next sample. |
| `lbia completion bash\|zsh\|fish` | Prints the Tab completion script (`install.sh` installs it for you). |

Useful `run` options (`lbia run --help` lists all):

| Option | Meaning |
|---|---|
| `--url URL` / `--hf REPO:QUANT` / `--gguf FILE` | Which model: a running server, or one for lbia to start with llama.cpp. |
| `--model ID` | Model id to request. Required when a server lists several (Ollama, LM Studio). |
| `--name NAME` | Name of the run (default: from the model). lbia refuses to mix two models under one name. |
| `--all` | Every suite, not only the defaults. |
| `--quick` | A small, fixed sample of each suite and a short speed sweep. Leaves out the slow suites (code, gpqa, aime) unless you name them, as in `--quick code`. |
| `--thinking` | Let reasoning models think (see below). The run's name gets `-thinking`. |
| `--tokenizer REPO` | Hugging Face repo with the model's tokenizer, for exact speed prompt sizes. Guessed if omitted. |
| `--parallel N` | Concurrent requests (default 1). When lbia starts llama.cpp, also its number of slots. |
| `--ctx N`, `--server-args "..."` | Context per request and extra llama.cpp flags when lbia starts the server. |
| `--api-key KEY` | For servers that require one (or set `LBIA_API_KEY`). The speed tool takes it on its command line, so other users of the machine can see it in `ps`. |

### Notes for some servers

- **Context size.** BFCL needs 16K tokens of context per request. llama.cpp reports its context
  and lbia warns when it is too small. Ollama doesn't report it, and silently cuts long prompts
  short, which lowers scores without errors: start it with `OLLAMA_CONTEXT_LENGTH=16384` or more.
- **Thinking.** Reasoning models think before they answer, which raises scores on math and code
  but makes answers much slower. lbia turns thinking off by default, so runs are fast and
  comparable across models; `--thinking` turns it on (and allows longer answers: 16K tokens
  instead of 4K). The switch is `chat_template_kwargs`, which llama.cpp and vLLM honor; Ollama and
  LM Studio may ignore it. lbia checks what the model actually does before each run and warns you;
  the report's Think column shows `on*` when thinking was requested off but happened anyway.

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
  finish a stopped one with `lbia resume NAME`. Treat partial scores as a preview: samples come
  in a fixed order (BFCL one category at a time), so the final score can differ a lot.

Every run uses temperature 0 and, unless you pass `--parallel`, one request at a time, so results
are repeatable and fair. Speed depends on what else uses the GPU, so note other running servers
before comparing.

Runs are saved in `~/.local/share/lbia/results/<name>/` (set `LBIA_RESULTS` to use another
folder): `speed.json`, `inspect/` (full logs) and `target.json` (the model, settings, GPU,
llama.cpp build and tool versions).

## Always-on servers (optional)

[`serve/`](serve/README.md) sets up three llama.cpp servers as systemd user services, for
editor completion, chat and embeddings (made for [llama-vscode](https://github.com/ggml-org/llama.vscode)).
It is independent of `lbia`, which can benchmark those servers like any other.

## For AI agents

[`AGENTS.md`](AGENTS.md) tells coding agents how to help someone set this up and choose a model.
Claude Code also picks up the skill in `.claude/skills/benchmark-local-model/`.

## Development

Run from the source folder without installing, with the locked dependencies:

```bash
uv run lbia doctor
uv run python -m unittest discover -s tests     # the tests need only the standard library
```

To change a dependency, edit `pyproject.toml`, run `uv lock`, and run `lbia run --quick`
against a live server before committing.

```
lbia.py             the whole CLI in one file
pyproject.toml      package metadata and the pinned benchmark tools
uv.lock             every dependency version, as install.sh installs them
install.sh          installs lbia with uv, plus Tab completion
tests/              unit tests
serve/              optional always-on llama.cpp servers (systemd)
AGENTS.md           instructions for AI coding agents
```

## License

MIT: see [LICENSE](LICENSE).
