---
name: benchmark-local-model
description: Benchmark a local LLM (llama.cpp, Ollama, LM Studio, vLLM, Strata or a Hugging Face GGUF) for speed, coding (HumanEval) and tool calling (BFCL) with this repo's ./bench, then help the user choose a model. Use when asked to test, compare, benchmark or pick a local model, or to set up this repo.
---

# Benchmark a local model

Use this repo's `./bench`. AGENTS.md has the details; this is the workflow.

## 1. See what the user has

```bash
./bench doctor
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
`./bench report` reads well.

## 3. Quick run, then full run

```bash
./bench run --url URL --quick --name NAME-quick     # ~10 min; catches setup problems
./bench run --url URL --name NAME                   # ~1 hour; numbers worth comparing
```

Run long jobs in the background and tell the user the expected time. Don't benchmark two
models on the same server at once.

If the user needs the GPU back, `./bench stop NAME` stops cleanly and keeps finished samples;
`./bench resume NAME` continues later. Don't kill bench or Inspect processes directly.

## 4. Explain the results

```bash
./bench report
```

Explain in plain words:
- Gen tok/s is answer speed (above ~30 feels fluid). Prompt tok/s is how fast it reads input,
  which matters for agents that send whole files.
- Code and Tools are pass rates. Only compare rows with the same "of N".
- Recommend based on the user's goal (chat, coding agent, autocomplete) and name the trade-off
  (for example: "8 points better at code, 35% slower").

For a closer look at a failure, use `./bench view` or read the `.eval` log with
`inspect_ai.log.read_eval_log`.
