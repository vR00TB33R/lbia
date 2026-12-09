# TODO

Review findings for making this repo safe and usable for people other than its author.
Numbers match the original review. Ticked items are done and verified (unit tests, shellcheck,
and live runs against local servers).

## Bugs

- [x] 1. A stale `results/<name>/running.pid` can send SIGINT to an unrelated process after a
  crash or reboot (PID reuse). Hold an `flock` on the pid file for the life of the run.
- [x] 2. llama.cpp started by `--hf`/`--gguf` is orphaned (holding GPU memory) if startup times out
  or a second Ctrl+C arrives while it loads: `with` does not call `__exit__` when `__enter__` raises.
- [x] 3. The "already running" check happens after bench truncates the live run's `server.log`
  and starts a second llama.cpp. Check (and lock) before starting the server.
- [x] 4. `resume` of a `--url` run started without `--model` uses whatever the server lists first
  now, possibly another model. Resume with the saved model and refuse if the server lacks it.
- [x] 5. Default run names collide for servers that report an alias (`chat`): a different model
  lands in the same folder and the report mixes them. Refuse when the folder holds another model.
- [x] 6. Changing `requirements.txt` never reaches existing users: `.venv` is only reinstalled when
  an import fails. Reinstall when the file's hash changes.
- [x] 7. The API key is printed with the llama-benchy command. Mask it. (llama-benchy only takes
  the key as an argument, so it still shows in `ps`; documented in the README.)

## Generalization

- [x] 8. Multi-model servers (Ollama, LM Studio) list models in no useful order, embedding models
  included. Require `--model` when a server lists more than one.
- [x] 9. No warning when the server does not report its context size; Ollama silently truncates
  long prompts. Warn, and document Ollama's context setting.
- [x] 10. `chat_template_kwargs.enable_thinking=false` is ignored by Ollama and LM Studio. Document it.
- [x] 11. `--parallel` is not passed to a llama.cpp that bench starts. Pass `-np`, and make `--ctx`
  the context per request.
- [x] 12. `target.json` does not record the GPU, the llama.cpp build or tool versions.
- [x] 13. Platform needs are undocumented: Linux/macOS only, `python3-venv` on Debian/Ubuntu,
  Python 3.10+ (checked only after the install fails), network access on first run.
- [x] 14. `serve/` is tuned to one machine:
  - [x] ports hard-coded in five places; make them configurable in `models.conf`
  - [x] CPU thread counts for one CPU in `llama-role`; move per-machine flags to `models.conf`
  - [x] `models.conf.example` points to the git-ignored `results/`
  - [x] `install.sh` always enables all three roles; take roles as arguments
  - [x] `LLAMA_SERVER` (bench) vs `LLAMA_BIN` (serve) with different detection rules; unify
    (`LLAMA_SERVER` everywhere)
  - [x] user services stop at logout without `loginctl enable-linger`; document
  - [x] `install.sh` writes `LLAMA_BIN` unquoted; paths with spaces break

## Repo and docs

- [x] 15. No LICENSE. (MIT added; change it if you prefer another license.)
- [ ] 16. Branch is behind `origin/main` (727905e edits old README lines that this branch removes).
  Rebase once this work is committed; resolve README.md by keeping this branch's version.
- [ ] 17. The first commit (already on GitHub) contains logs with home-directory paths and old
  results. Removing them from history needs a rewrite and force push: owner's decision.
- [ ] 18. README:
  - [ ] "LBIA" in the title is never spelled out: needs the owner's expansion (or a new title).
  - [x] "Gen @deep" says 16K though quick runs use 4K.
  - [x] "one request at a time" is only the default.
- [ ] 19. Tests and CI:
  - [x] unit tests for helpers, locking, model choice, folder check and llama.cpp cleanup (`tests/`)
  - [x] GitHub Actions: tests on Linux and macOS, Python 3.10 and 3.13; shellcheck
  - [ ] lock transitive dependencies. Deferred: a `pip freeze` from one Python version pins
    packages that may not install on others (3.10 to 3.14), so it needs a per-version lock
    (for example `uv pip compile --python-version`), tested on each.

## Code cleanups (bench.py)

- [x] `SETTINGS` defined after `main()`, which uses it.
- [x] Resume-skip condition mixes `and`/`or` without parentheses; use a helper.
- [x] Speed prompt sizes (2048/128) duplicated.
- [x] `docker info` runs twice in `doctor`; no timeouts on `docker info` / GPU tools.
- [x] `fmt` shows 0.0 as missing; unused loop variable; dead `if gen else 0`.
- [x] `--model` silently ignored with `--hf`/`--gguf`; make it an error.
- [x] `python3 bench.py` outside the venv crashes with a traceback; say to use `./bench`.
