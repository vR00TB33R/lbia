---
name: benchmark-local-model
description: Benchmark a local LLM (llama.cpp, Ollama, LM Studio, vLLM, Strata or a Hugging Face GGUF) for speed, coding (LiveCodeBench Pro), tool calling (BFCL), long context and more with this repo's lbia, then help the user choose a model. Use when asked to test, compare, benchmark or pick a local model, or to set up this repo.
---

# Benchmark a local model

Use this repo's `lbia` command (llama-benchy + Inspect AI). AGENTS.md has the details; this is
the workflow. If `lbia` is not on PATH, run `./install.sh` first, or use `uv run lbia` here.

## 1. See what the user has

```bash
lbia doctor
```

Summarize for the user: GPU and its memory, whether Docker works (needed for the code suite),
and which model servers answer. If Docker fails, stop and help fix that first, or run only
`speed tools`.

## 2. Agree on the target

Ask only what you cannot see. Usually it is one of:

- a running server from the doctor output: `--url http://127.0.0.1:PORT/v1 [--model ID]`
- a Hugging Face GGUF: `--hf ORG/REPO-GGUF:QUANT`. Check that the file fits in GPU memory
  plus RAM; for mixture-of-experts models, llama.cpp can keep experts in RAM with
  `--server-args "--n-cpu-moe N"`.

Name runs clearly with `--name` (model and quant, for example `qwen3-8b-q4km`) so
`lbia report` reads well.

## 3. Quick run, then full run

```bash
lbia run --url URL --quick --name NAME-quick     # minutes; catches setup problems
lbia run --url URL --name NAME                   # hours; numbers worth comparing
```

`--quick` leaves out the slow suites (code, gpqa, aime) unless they are named. The first run
with the code suite downloads about 15 GB of test cases, once: tell the user before starting it
(`lbia doctor` shows how much is left).

The defaults are speed, code, tools and long context. Add suites for the user's goal:
`ifeval` (assistants, agents), `mmlu_pro` and `gpqa` (knowledge), `aime` with `--thinking`
(math), or `--all`.

Run long jobs in the background and tell the user the expected time. Don't benchmark two
models on the same server at once.

If the user needs the GPU back, `lbia stop NAME` stops cleanly and keeps finished samples;
`lbia resume NAME` continues later. Don't kill lbia or Inspect processes directly.

## 4. Explain the results

```bash
lbia report
```

Explain in plain words:
- Gen tok/s is answer speed (above ~30 feels fluid). Prompt tok/s is how fast it reads input,
  which matters for agents that send whole files.
- Scores are pass rates with a 95% confidence interval ("62.5% ±7.0 of 40"). Only compare rows
  with the same "of N", and call differences smaller than the ± a tie.
- Low code scores are normal: LiveCodeBench Pro is competitive programming.
- `on*` in the Think column: the server ignored the request to turn thinking off.
- Recommend based on the user's goal (chat, coding agent, autocomplete) and name the trade-off
  (for example: "8 points better at code, 35% slower").

For a closer look at a failure, use `lbia view` or read the `.eval` log with
`inspect_ai.log.read_eval_log`.
