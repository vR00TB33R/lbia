# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, Aider, ...) helping someone
benchmark local LLMs with this repo. Read README.md for the user-facing overview.

## What this repo is

- `./bench` benchmarks any OpenAI-compatible local model server with community tools:
  llama-benchy (speed), Inspect AI HumanEval (code) and Inspect AI BFCL (tool calling).
- `bench.py` is the whole CLI, in one file, standard library only, except `report`, which
  imports `inspect_ai`. The `bench` shell script installs `requirements.txt` into `.venv/`
  on first use and then runs `bench.py` with it.
- `serve/` is an optional, separate systemd setup for always-on llama.cpp servers.
- `results/<name>/` (git-ignored) holds each run: `target.json` (what was tested), `speed.json`
  (llama-benchy) and `inspect/*.eval` (Inspect logs).

## Helping a user benchmark a model

1. **Look first.** Run `./bench doctor`. It reports Python, Docker, llama.cpp, the GPU and
   every model server answering on common ports (llama.cpp 8080, Ollama 11434,
   LM Studio 1234, vLLM 8000, KoboldCpp 5001, Strata 8090, this repo's 9931, 8012 and 8010).
   Only chat models can be benchmarked; `run` refuses embedding-only servers with a clear message.
2. **Pick the target.**
   - A server is running: `./bench run --url http://127.0.0.1:PORT/v1 [--model ID]`.
     `--model` is required when the server lists several models (Ollama, LM Studio).
   - Only a model name or file: `./bench run --hf ORG/REPO-GGUF:QUANT` or `--gguf FILE`.
     bench starts llama.cpp on a free port, then stops it.
3. **Start with `--quick`** (about 10 minutes) to catch setup problems. Then run without it
   (about an hour at ~70 tok/s) for numbers worth comparing.
4. **Show `./bench report`** and explain it (see "Reading results" below).
5. Point the user to `./bench view` to read individual answers.

Each run takes minutes to hours. Run it in the background or tell the user how long to expect,
and never start two benchmarks against the same single-slot server at once: they would slow
each other and corrupt the speed numbers.

To pause, use `./bench stop [NAME]` (or Ctrl+C), never `kill` or `pkill`: bench passes the stop to
Inspect, which saves finished samples. `./bench resume NAME` continues with the run's saved
settings (`target.json` → `settings`): finished suites are skipped, and Inspect retries only the
samples a stopped log lacks. A run in progress holds a lock on `results/<name>/running.pid`;
a leftover file without the lock means nothing is running.

## Reading results

- Compare Code and Tools scores only between runs with the same sample count ("of N").
  Quick runs use 20 HumanEval and 100 BFCL samples, full runs 164 and 1,698.
- Thinking is off by default (`chat_template_kwargs.enable_thinking=false`), so reasoning
  models answer directly. Use `--thinking` for their best scores; it is much slower.
- Speed depends on what else is using the GPU. Note other running servers before comparing.
- "X% of N, stopped (N/M)" in a score column: a partial score, on the samples finished so far.
  Don't compare it with finished runs: BFCL runs one category at a time, so early samples cover
  only some categories. Finish it with `./bench resume NAME`.
- "error" or "running" in a score column: open `./bench view`, or read the log with
  `inspect_ai.log.read_eval_log(path, header_only=True).error`.

## Common problems

| Symptom | Cause and fix |
|---|---|
| Code suite skipped, "Docker is not reachable" | Start Docker, or add the user to the `docker` group. Never run HumanEval answers outside the sandbox. |
| Some BFCL samples error, smaller "of N" | Prompt longer than the server's context. Use 16K+ context (`--ctx` with `--hf`/`--gguf`). |
| `No module named ...` in `.venv` | A broken install. Delete `.venv` and run `./bench` again (it also reinstalls by itself when `requirements.txt` changes). |
| "serves several models; choose one with --model" | Ollama and LM Studio list every downloaded model. Pass `--model ID` from the list. |
| "holds an earlier run of another model" | The default folder name (from the model id or alias) is taken. Pass `--name`. |
| Ollama scores far below other servers for the same model | Ollama cut prompts to its default context. Restart it with `OLLAMA_CONTEXT_LENGTH=16384` or more. |
| Speed suite: "Could not find this model's tokenizer" | Harmless (a stand-in sizes the prompts). Pass `--tokenizer ORG/REPO` for exact sizes. |
| `llama.cpp exited before it was ready` | Usually out of GPU memory. For MoE models add `--server-args "--n-cpu-moe N"`, use a smaller quant, or stop other servers. |
| Reasoning model scores near zero | Its template may ignore `enable_thinking`; try `--thinking`. |

## Rules for changing this repo

- Run `python3 -m unittest discover -s tests` and `shellcheck bench serve/*.sh serve/llama-role`
  before committing; CI runs both.
- Keep `bench.py` a single readable file with no dependencies beyond `requirements.txt`.
- Pin versions in `requirements.txt`. If you bump one, run `./bench run --quick` against a
  live server before committing.
- Results are data: never edit files under `results/` by hand.
- `serve/` changes affect a live system once installed. Do not run `serve/install.sh` or restart
  `llama@*` services without the user's go-ahead.
