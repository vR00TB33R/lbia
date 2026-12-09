# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, Aider, ...) helping someone
benchmark local LLMs with this repo. Read README.md for the user-facing overview.

## What this repo is

- `lbia` (llama-benchy + Inspect AI) benchmarks any OpenAI-compatible local model server with
  community tools. Default suites: `speed` (llama-benchy), `code` (LiveCodeBench Pro, easy and
  medium), `tools` (BFCL) and `long` (needle in a haystack). Opt-in: `ifeval`, `mmlu_pro`, `gpqa`
  and `aime` (AIME 2026), or `--all`. The README's Suites table says what each measures.
- Most users are moving to local models for privacy and rely on you to set things up: do the
  work, explain results in plain words, and recommend a model for their goal.
- `lbia.py` is the whole CLI, in one file, standard library only, except `report`, which
  imports `inspect_ai`. `./install.sh` installs it as the `lbia` command with uv, using the
  versions in `uv.lock`, plus Tab completion.
- If `lbia` is not on PATH, run `./install.sh`, or use `uv run lbia` in the source folder.
- `serve/` is an optional, separate systemd setup for always-on llama.cpp servers.
- Runs are saved in `$LBIA_RESULTS` (default `~/.local/share/lbia/results`), one folder per run:
  `target.json` (what was tested, on what machine), `speed.json` (llama-benchy) and
  `inspect/*.eval` (Inspect logs).

## Helping a user benchmark a model

1. **Look first.** Run `lbia doctor`. It reports Python, Docker, llama.cpp, the GPU and
   every model server answering on common ports (llama.cpp 8080, Ollama 11434,
   LM Studio 1234, vLLM 8000, KoboldCpp 5001, Strata 8090, `serve/`'s 9931, 8012 and 8010).
   Only chat models can be benchmarked; `run` refuses embedding-only servers with a clear message.
2. **Pick the target.**
   - A server is running: `lbia run --url http://127.0.0.1:PORT/v1 [--model ID]`.
     `--model` is required when the server lists several models (Ollama, LM Studio).
   - Only a model name or file: `lbia run --hf ORG/REPO-GGUF:QUANT` or `--gguf FILE`.
     lbia starts llama.cpp on a free port, then stops it.
3. **Start with `--quick`** to catch setup problems in minutes; it leaves out the slow suites
   (code, gpqa, aime) unless they are named. Then run without it for numbers worth comparing; a
   full run takes hours. Add suites for the user's goal: `ifeval` for assistants and agents,
   `mmlu_pro`/`gpqa` for knowledge, `aime` with `--thinking` for math.
   Before the first run with the code suite, tell the user it downloads about 15 GB of test cases
   once (`lbia doctor` shows what is left). lbia warns and asks at a terminal; a run in the
   background goes ahead without asking, after checking there is enough disk space.
4. **Show `lbia report`** and explain it (see "Reading results" below).
5. Point the user to `lbia view` to read individual answers.

Each run takes minutes to hours. Run it in the background or tell the user how long to expect,
and never start two benchmarks against the same single-slot server at once: they would slow
each other and corrupt the speed numbers.

To pause, use `lbia stop [NAME]` (or Ctrl+C), never `kill` or `pkill`: lbia passes the stop to
Inspect, which saves finished samples. `lbia resume NAME` continues with the run's saved
settings (`target.json` → `settings`): finished suites are skipped, and Inspect retries only the
samples a stopped log lacks. A run in progress holds a lock on `<results>/<name>/running.pid`;
a leftover file without the lock means nothing is running.

## Reading results

- Scores read "62.5% ±7.0 of 40": share of samples passed, a 95% confidence interval, and the
  sample count. Treat differences smaller than the ± as noise, and say so to the user.
- Compare scores only between runs with the same "of N": quick runs use a small fixed sample of
  each suite.
- LiveCodeBench Pro is hard: low code scores are normal for local models; compare between models.
- Thinking is off by default (`chat_template_kwargs.enable_thinking=false`), so reasoning
  models answer directly. `--thinking` gives their best scores (AIME needs it) but is much slower.
  The Think column shows `on*` when the server ignored the request to turn thinking off: those
  scores are with thinking, so don't compare them with thinking-off runs.
- Speed depends on what else is using the GPU. Note other running servers before comparing.
- "X% of N, stopped (N/M)" in a score column: a partial score, on the samples finished so far.
  Don't compare it with finished runs: BFCL runs one category at a time, so early samples cover
  only some categories. Finish it with `lbia resume NAME`.
- "error" or "running" in a score column: open `lbia view`, or read the log with
  `inspect_ai.log.read_eval_log(path, header_only=True).error`.

## Common problems

| Symptom | Cause and fix |
|---|---|
| Code suite skipped, "test cases are not downloaded" or "the disk has N GB free" | The user declined the one-time ~15 GB download, or the disk is too full. Free space (or set `HF_HOME` to a bigger disk), then `lbia resume NAME`. |
| Code suite skipped, "Docker is not reachable" | Start Docker, or add the user to the `docker` group. Never run generated code outside the sandbox. |
| Some BFCL samples error, smaller "of N" | Prompt longer than the server's context. Use 16K+ context (`--ctx` with `--hf`/`--gguf`). |
| `long` scores drop at the longest lengths | Normal: models lose track of facts deep in long texts. The test only goes up to 3/4 of the server's context. |
| `No module named ...` | A broken install. Run `./install.sh` again in the source folder. |
| "serves several models; choose one with --model" | Ollama and LM Studio list every downloaded model. Pass `--model ID` from the list. |
| "holds an earlier run of another model" | The default folder name (from the model id or alias) is taken. Pass `--name`. |
| Ollama scores far below other servers for the same model | Ollama cut prompts to its default context. Restart it with `OLLAMA_CONTEXT_LENGTH=16384` or more. |
| Speed suite: "Could not find this model's tokenizer" | Harmless (a stand-in sizes the prompts). Pass `--tokenizer ORG/REPO` for exact sizes. |
| `llama.cpp exited before it was ready` | Usually out of GPU memory. For MoE models add `--server-args "--n-cpu-moe N"`, use a smaller quant, or stop other servers. |
| AIME near zero | Expected without `--thinking`. |
| Think column shows `on*` | The server ignores the thinking switch. Use llama.cpp or vLLM for thinking-off runs, or compare with `--thinking` runs. |

## Rules for changing this repo

- Run `python3 -m unittest discover -s tests` and
  `shellcheck install.sh serve/install.sh serve/llama-role serve/status.sh` before committing;
  CI runs both, plus `uv lock --check` and `./install.sh`.
- Keep `lbia.py` a single readable file with no dependencies beyond those in `pyproject.toml`.
- Pin versions in `pyproject.toml` and run `uv lock`. If you change one, run `lbia run --quick`
  against a live server before committing.
- Results are data: never edit saved runs by hand.
- `serve/` changes affect a live system once installed. Do not run `serve/install.sh` or restart
  `llama@*` services without the user's go-ahead.
