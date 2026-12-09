"""bench: benchmark any local LLM with community tools.

    ./bench doctor                      what is installed, what servers are running
    ./bench run --url URL [SUITES]      benchmark a server that is already running
    ./bench run --hf REPO:QUANT         start llama.cpp with a Hugging Face model, benchmark it, stop it
    ./bench run --gguf FILE.gguf        same, with a local GGUF file
    ./bench report                      one table with every run in results/
    ./bench view                        browse every question and answer (Inspect's log viewer)
    ./bench stop [NAME]                 stop a running benchmark, keeping what it finished
    ./bench resume NAME                 continue a stopped benchmark where it left off

Suites (default: all three):
    speed   llama-benchy: prompt reading and generation speed at growing context
    code    Inspect AI HumanEval: Python problems, answers tested in a Docker sandbox
    tools   Inspect AI BFCL: Berkeley Function Calling Leaderboard (tool calling)

Run `./bench run --help` for every option. Results go to results/<name>/.
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import pathlib
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS = ROOT / "results"
VENV_BIN = pathlib.Path(sys.executable).parent

# Ports that local model servers use by default, probed by `doctor`.
KNOWN_PORTS = {
    8080: "llama.cpp (default)",
    11434: "Ollama",
    1234: "LM Studio",
    8000: "vLLM / SGLang",
    5001: "KoboldCpp",
    9931: "this repo: chat",
    8012: "this repo: completion",
    8010: "this repo: embeddings (not benchmarked: bench measures chat models)",
    8090: "Strata",
}

# What each suite runs. "quick" trades coverage for minutes instead of an hour.
BFCL_CATEGORIES = "simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,multi_turn_base"
SUITES = {
    "speed": "llama-benchy speed sweep",
    "code": "HumanEval (Inspect AI)",
    "tools": "BFCL function calling (Inspect AI)",
}
FULL = {"depths": [0, 4096, 8192, 16384], "runs": 3, "code_limit": None, "tools_limit": None}
QUICK = {"depths": [0, 4096], "runs": 1, "code_limit": 20, "tools_limit": 100}

# One speed request: tokens of prompt to read, tokens to generate.
PROMPT_TOKENS, GEN_TOKENS = 2048, 128

FALLBACK_TOKENIZER = "Qwen/Qwen3-0.6B"  # public; only used to size speed prompts

# Everything `run` was given (except the API key), saved in target.json so
# `resume` can repeat the run exactly.
SETTINGS = ("url", "hf", "gguf", "model", "name", "quick", "thinking", "tokenizer", "parallel", "ctx", "server_args")

# What target.json records about the model and the machine it ran on.
TARGET_KEYS = ("name", "url", "model", "model_path", "tokenizer", "source", "n_ctx", "thinking", "environment")

# Commands that describe the GPUs, tried in order (Apple silicon and CPU-only have none).
GPU_QUERIES = (
    ("nvidia-smi", ["--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"]),
    ("rocm-smi", ["--showproductname", "--showmeminfo", "vram"]),
)


# --------------------------------------------------------------------------- helpers


def say(text=""):
    print(text, flush=True)


# --------------------------------------------------------------------------- stopping
#
# Ctrl+C or `./bench stop` sends SIGINT to bench. bench passes it on once to the tool
# that is running (Inspect saves finished samples and marks the log "cancelled";
# llama-benchy just stops), runs no further suites, and stops any llama.cpp it started.
# Tools run in their own session, so a terminal Ctrl+C reaches them only through bench.

STOP = {"requested": False, "child": None}


def on_interrupt(signum, frame):
    child = STOP["child"]
    if STOP["requested"]:  # second Ctrl+C: stop now
        if child and child.poll() is None:
            child.kill()
        raise KeyboardInterrupt
    STOP["requested"] = True
    say("\nStopping: saving what is finished (Ctrl+C again to stop at once)...")
    if child and child.poll() is None:
        child.send_signal(signal.SIGINT)


def pid_file(name):
    return RESULTS / name / "running.pid"


def running_pid(name):
    """The pid of the bench process benchmarking `name`, or None.

    A running bench holds a lock on running.pid (see run_lock). A file left behind by a
    crash or reboot is unlocked, so it reads as not running even if its pid now belongs
    to another process.
    """
    try:
        with open(pid_file(name)) as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return int(f.read().strip())
            return None
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def run_lock(name):
    """Mark `name` as being benchmarked by this process until the block ends."""
    path = pid_file(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:  # not "w": that would wipe a running bench's pid
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{name} is already being benchmarked. Stop it with: ./bench stop {name}")
        f.truncate(0)
        f.write(str(os.getpid()))
        f.flush()
        try:
            yield
        finally:
            path.unlink(missing_ok=True)


def get_json(url, api_key=None, timeout=3):
    request = urllib.request.Request(url)
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def server_root(url):
    """http://host:port/v1 -> http://host:port"""
    return re.sub(r"/v1/?$", "", url.rstrip("/"))


def list_models(url, api_key=None):
    """Model ids a server reports at /v1/models, or None if nothing answers."""
    try:
        data = get_json(server_root(url) + "/v1/models", api_key)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return [m.get("id") for m in data.get("data", []) if m.get("id")]


def model_meta(url, model, api_key=None):
    """Context size, model file and server build, where the server says (llama.cpp does)."""
    meta = {"n_ctx": None, "model_path": None, "build_info": None}
    try:
        for entry in get_json(server_root(url) + "/v1/models", api_key).get("data", []):
            if entry.get("id") == model:
                meta["n_ctx"] = (entry.get("meta") or {}).get("n_ctx")
    except (urllib.error.URLError, OSError, ValueError):
        pass
    try:
        props = get_json(server_root(url) + "/props", api_key)
        meta["model_path"] = props.get("model_path")
        meta["build_info"] = props.get("build_info")
        if not meta["n_ctx"]:
            meta["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return meta


def chat_check(url, model, api_key=None):
    """None if the server answers a one-token chat request, else the reason it didn't."""
    body = json.dumps({"model": model, "max_tokens": 1,
                       "messages": [{"role": "user", "content": "Hi"}]}).encode()
    request = urllib.request.Request(server_root(url) + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=600):
            return None
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}"
    except (urllib.error.URLError, OSError) as error:
        return str(error)


def hf_tokenizer_repo(name, depth=0):
    """`name` if that Hugging Face repo has a public tokenizer.json, else the
    first base model of it that does (GGUF repos list their base_model)."""
    try:
        info = get_json(f"https://huggingface.co/api/models/{name}", timeout=5)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    files = {s.get("rfilename") for s in info.get("siblings", [])}
    if "tokenizer.json" in files and not info.get("gated"):
        return name
    base = (info.get("cardData") or {}).get("base_model") or []
    for parent in [base] if isinstance(base, str) else base:
        if depth < 3:
            found = hf_tokenizer_repo(parent, depth + 1)
            if found:
                return found
    return None


def guess_tokenizer(model, hf=None, model_path=None):
    """A Hugging Face repo with a tokenizer for llama-benchy.

    llama-benchy only uses it to build prompts of about the right length and
    corrects the size from the server's own token counts, so a close match is enough.
    """
    candidates = []
    if hf:
        candidates.append(hf.split(":")[0])
    if model_path:  # .../hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/...
        match = re.search(r"models--([^/]+?)--([^/]+)", model_path)
        if match:
            candidates.append(f"{match.group(1)}/{match.group(2)}")
    if "/" in model:
        candidates.append(model.split(":")[0])

    for repo in candidates:
        found = hf_tokenizer_repo(repo)
        if found:
            return found
    say(f"Could not find this model's tokenizer; using {FALLBACK_TOKENIZER} to size speed prompts "
        "(close enough; pass --tokenizer for exact sizes).")
    return FALLBACK_TOKENIZER


def slug(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-").lower()[:80] or "model"


def free_port(start=8099):
    for port in range(start, start + 100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free port found for the temporary llama.cpp server.")


def shown(command):
    """A command as a copyable line, with any API key masked."""
    words = [str(c) for c in command]
    for i, word in enumerate(words[:-1]):
        if word == "--api-key":
            words[i + 1] = "***"
    return shlex.join(words)


def run(command, env=None):
    say("$ " + shown(command))
    STOP["child"] = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        return STOP["child"].wait()
    finally:
        STOP["child"] = None


# --------------------------------------------------------------------------- llama.cpp


def llama_server_command():
    """The llama.cpp server command: $LLAMA_SERVER (shell-quoted), llama-server, or `llama serve`."""
    if os.environ.get("LLAMA_SERVER"):
        return shlex.split(os.environ["LLAMA_SERVER"])
    if shutil.which("llama-server"):
        return ["llama-server"]
    for candidate in (shutil.which("llama"), str(pathlib.Path.home() / ".local/bin/llama")):
        if candidate and os.access(candidate, os.X_OK):
            return [candidate, "serve"]
    return None


class LlamaServer:
    """Start llama.cpp for one benchmark and always stop it afterwards."""

    def __init__(self, source, ctx, parallel, extra_args, log_path):
        command = llama_server_command()
        if not command:
            raise SystemExit(
                "llama.cpp was not found. Install it (llama-server on PATH), or set "
                "LLAMA_SERVER to its command, or start your own server and use --url."
            )
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1"
        flag = ["-hf", source] if not source.endswith(".gguf") else ["-m", source]
        # One slot per concurrent request, each with `ctx` tokens of context.
        self.command = command + flag + [
            "--host", "127.0.0.1", "--port", str(self.port), "--alias", "bench",
            "-c", str(ctx * parallel), "-np", str(parallel), "--jinja", *extra_args,
        ]
        self.log_path = log_path
        self.log = None
        self.process = None

    def __enter__(self):
        say("Starting llama.cpp (a first download can take a while): " + shown(self.command))
        self.log = open(self.log_path, "w")
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        # `with` calls __exit__ only after __enter__ returns, and the server runs in its own
        # session, out of reach of the terminal's Ctrl+C: stop it here if waiting fails.
        try:
            self.wait_until_ready()
        except BaseException:
            self.__exit__()
            raise
        say(f"llama.cpp is ready on {self.url} (log: {self.log_path})")
        return self

    def wait_until_ready(self, seconds=3600):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if STOP["requested"]:
                raise SystemExit("Stopped before the benchmark started.")
            if self.process.poll() is not None:
                self.log.flush()
                tail = pathlib.Path(self.log_path).read_text(errors="replace")[-2000:]
                raise SystemExit(f"llama.cpp exited before it was ready. Last log lines:\n{tail}")
            try:
                get_json(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(1)
        raise SystemExit(f"llama.cpp did not become ready within {seconds // 60} minutes.")

    def __exit__(self, *exc):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.log:
            self.log.close()


# --------------------------------------------------------------------------- suites


def run_speed(target, plan, out_dir):
    depths = plan["depths"]
    if target["n_ctx"]:  # skip depths the server's context cannot hold
        fits = [d for d in depths if d + PROMPT_TOKENS + GEN_TOKENS <= target["n_ctx"]]
        if fits != depths:
            say(f"Context is {target['n_ctx']} tokens: testing depths {fits} only.")
        depths = fits or [0]

    command = [
        VENV_BIN / "llama-benchy",
        "--base-url", target["url"], "--model", target["model"],
        "--tokenizer", target["tokenizer"],
        "--pp", str(PROMPT_TOKENS), "--tg", str(GEN_TOKENS),
        "--depth", *map(str, depths), "--runs", str(plan["runs"]),
        "--no-cache", "--latency-mode", "generation",
        "--save-result", out_dir / "speed.json", "--format", "json",
    ]
    if target["api_key"]:
        command += ["--api-key", target["api_key"]]
    if target["extra_body"]:
        command += ["--extra-body", json.dumps(target["extra_body"])]
    return run(command)


def inspect_env(target, log_model="openai-api/local/x"):
    """Inspect finds an OpenAI-compatible server through <SERVICE>_BASE_URL."""
    service = log_model.split("/")[1].upper() if log_model.count("/") >= 2 else "LOCAL"
    return dict(os.environ, **{f"{service}_BASE_URL": target["url"],
                               f"{service}_API_KEY": target["api_key"] or "local"})


def run_inspect(task, target, out_dir, limit, task_args=()):
    env = inspect_env(target)
    command = [
        VENV_BIN / "inspect", "eval", task,
        "--model", f"openai-api/local/{target['model']}",
        "--log-dir", out_dir / "inspect",
        "--tags", target["name"],
        "--max-connections", str(target["parallel"]),
        "--temperature", "0",
        # A few samples may be too long for a small context; skip them (they
        # show as a smaller "of N" in the report) instead of losing the run.
        "--fail-on-error", "0.1",
        *task_args,
    ]
    if target["extra_body"]:
        command += ["--extra-body", json.dumps(target["extra_body"])]
    if limit:
        command += ["--limit", str(limit), "--sample-shuffle", "42"]
    return run(command, env)


def suite_done(suite, out_dir, latest):
    """Whether a resumed run already finished `suite`."""
    if suite == "speed":
        return (out_dir / "speed.json").exists()
    log = latest.get(suite)
    return bool(log) and log[1].status == "success"


def run_suites(target, suites, plan, settings, resume=False):
    name = target["name"]
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        (out_dir / "target.json").write_text(json.dumps(
            {k: target[k] for k in TARGET_KEYS}
            | {"date": datetime.datetime.now().isoformat(timespec="seconds"), "settings": settings},
            indent=2,
        ))
    latest = latest_logs(out_dir / "inspect") if resume else {}

    failed = []
    for suite in suites:
        if STOP["requested"]:
            break
        if resume and suite_done(suite, out_dir, latest):
            say(f"{suite}: already finished, skipping.")
            continue
        log = latest.get(suite)
        say(f"\n=== {name}: {suite} ({SUITES[suite]}) ===")
        if suite == "speed":
            code = run_speed(target, plan, out_dir)
        elif suite == "code" and not docker_ok():
            say("Skipping code: HumanEval runs answers in Docker, and Docker is not reachable. See `./bench doctor`.")
            code = 1
        elif log:  # resume: Inspect re-runs only the samples the stopped log lacks
            code = run([VENV_BIN / "inspect", "eval-retry", log[0].name,
                        "--log-dir", out_dir / "inspect"], inspect_env(target, log[1].eval.model))
        elif suite == "code":
            code = run_inspect("inspect_evals/humaneval", target, out_dir, plan["code_limit"])
        else:
            code = run_inspect("inspect_evals/bfcl", target, out_dir, plan["tools_limit"],
                               ["-T", f"categories={BFCL_CATEGORIES}"])
        if code:
            failed.append(suite)

    say()
    report([name])
    if STOP["requested"]:
        raise SystemExit(f"Stopped. Continue later with: ./bench resume {name}")
    if failed:
        raise SystemExit(f"These suites did not finish: {', '.join(failed)}. "
                         f"Retry them with: ./bench resume {name}")


# --------------------------------------------------------------------------- report


def speed_summary(path):
    """Generation and prompt tok/s at the shallowest and deepest context."""
    try:
        rows = json.loads(path.read_text()).get("benchmarks", [])
    except (OSError, ValueError, AttributeError):
        return None
    gen, prompt = {}, {}
    for row in rows:
        if row.get("is_context_prefill_phase") or row.get("concurrency", 1) != 1:
            continue
        depth = row.get("context_size", 0)
        gen[depth] = (row.get("tg_throughput") or {}).get("mean")
        prompt[depth] = (row.get("pp_throughput") or {}).get("mean")
    if not gen:
        return None
    deep = max(gen)
    return {
        "gen": gen.get(0), "gen_deep": gen.get(deep), "deep": deep,
        "prompt": prompt.get(0), "prompt_deep": prompt.get(deep),
    }


def latest_logs(log_dir):
    """The newest Inspect log per suite: {"code": (info, header), "tools": ...}."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    found = {}
    if not log_dir.is_dir():
        return found
    for info in sorted(list_eval_logs(str(log_dir)), key=lambda i: i.mtime or 0):
        header = read_eval_log(info, header_only=True)
        suite = {"humaneval": "code", "bfcl": "tools"}.get(header.eval.task.split("/")[-1])
        if suite:
            found[suite] = (info, header)
    return found


def inspect_summary(log_dir, is_running=False):
    """Latest result per suite: {"code": "92.1% of 164", "tools": "80.1% of 186, stopped (186/1698)", ...}."""
    from inspect_ai.log import read_eval_log_sample_summaries
    from inspect_ai.scorer import value_to_float

    found = {}
    for suite, (info, header) in latest_logs(log_dir).items():
        if header.status == "success" and header.results and header.results.scores:
            accuracy = header.results.scores[0].metrics.get("accuracy")
            found[suite] = f"{100 * accuracy.value:.1f}% of {header.results.completed_samples}" if accuracy else "done"
            continue
        # Not finished: score the samples done so far and show how far it got.
        # "started" with no bench process alive means it was killed; resume
        # continues it either way.
        to_float = value_to_float()
        scored = [to_float(next(iter(s.scores.values())).value)
                  for s in read_eval_log_sample_summaries(info) if s.scores]
        total = header.eval.config.limit or header.eval.dataset.samples or "?"
        state = {"started": "running" if is_running else "stopped", "cancelled": "stopped"}.get(header.status, header.status)
        partial = f"{100 * sum(scored) / len(scored):.1f}% of {len(scored)}, " if scored else ""
        found[suite] = f"{partial}{state} ({len(scored)}/{total})"
    return found


def report(names=None):
    if not RESULTS.is_dir():
        say("No results yet. Run `./bench run --url ...` first.")
        return
    folders = sorted(p for p in RESULTS.iterdir() if p.is_dir())
    if names:
        folders = [p for p in folders if p.name in names]

    def fmt(value):
        return "-" if value is None else f"{value:.1f}"

    headers = ["Run", "Gen tok/s", "Gen @deep", "Prompt tok/s", "Code (HumanEval)", "Tools (BFCL)", "Date"]
    rows = []
    for folder in folders:
        info = {}
        try:
            info = json.loads((folder / "target.json").read_text())
        except (OSError, ValueError):
            pass
        speed = speed_summary(folder / "speed.json") or {}
        scores = inspect_summary(folder / "inspect", is_running=bool(running_pid(folder.name)))
        rows.append([
            folder.name,
            fmt(speed.get("gen")),
            f"{fmt(speed['gen_deep'])} @{speed['deep'] // 1024}k" if speed.get("deep") else "-",
            fmt(speed.get("prompt")),
            scores.get("code") or "-",
            scores.get("tools") or "-",
            (info.get("date") or "")[:10],
        ])

    if not rows:
        say("No runs match.")
        return
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    for row in [headers, ["-" * w for w in widths]] + rows:
        say("  ".join(str(v).ljust(widths[n]) for n, v in enumerate(row)))
    say("\nScores are the share of samples passed; \"of N\" is how many were run (quick runs use fewer).")
    if any("(" in str(v) for row in rows for v in row[4:6]):
        say("Unfinished suites are scored on the samples done so far. Their questions come in a fixed order "
            "(BFCL one category at a time), so the final score can differ a lot.")


# --------------------------------------------------------------------------- doctor


def docker_ok():
    if not shutil.which("docker"):
        return False
    try:  # a stuck Docker daemon would otherwise hang bench
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def gpu_info():
    """A few lines describing the GPUs and their memory use, or [] if there is no tool to ask."""
    for tool, query in GPU_QUERIES:
        if shutil.which(tool):
            try:
                output = subprocess.run([tool, *query], capture_output=True, text=True, timeout=30).stdout
            except subprocess.TimeoutExpired:
                return [f"{tool} did not answer"]
            lines = [line.strip() for line in output.splitlines()]
            return [line for line in lines if line.strip("=")][:6]
    return []


def environment(meta):
    """The machine and software a run used, so its numbers can be compared later."""
    from importlib import metadata

    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    return {
        "gpu": gpu_info(),
        "server_build": meta.get("build_info"),
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("inspect-ai", "inspect-evals", "llama-benchy")},
    }


def doctor(args):
    def ok(good, text):
        say(f"  [{'ok' if good else '!!'}] {text}")

    say("Tools")
    ok(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}")
    for package in ("inspect_ai", "inspect_evals", "llama_benchy"):
        try:
            __import__(package)
            ok(True, f"{package} installed")
        except ImportError:
            ok(False, f"{package} missing: run bench as ./bench, or delete .venv and run ./bench again")
    docker = docker_ok()
    ok(docker, "Docker reachable (needed by the code suite)" if docker
       else "Docker not reachable: the code suite needs it (install Docker, start it, add yourself to the docker group)")
    server = llama_server_command()
    ok(bool(server), f"llama.cpp: {' '.join(server)}" if server
       else "llama.cpp not found: only needed for --hf / --gguf (set LLAMA_SERVER to its command)")

    say("\nGPU")
    for line in gpu_info() or ["no nvidia-smi or rocm-smi found (Apple silicon or CPU-only is fine too)"]:
        say(f"  {line}")

    say("\nModel servers on this computer")
    urls = [args.url] if args.url else [f"http://127.0.0.1:{p}/v1" for p in KNOWN_PORTS]
    found = False
    for url in urls:
        models = list_models(url, args.api_key)
        if models is not None:
            found = True
            port = int(re.search(r":(\d+)", url).group(1)) if re.search(r":(\d+)", url) else None
            label = KNOWN_PORTS.get(port, "")
            say(f"  {url}  {label}\n      models: {', '.join(models) or '(none listed)'}")
    if not found:
        say("  none answered. Start one, or use --hf / --gguf to let bench start llama.cpp.")


# --------------------------------------------------------------------------- run


def run_name(s, model):
    """The results folder for a run: --name, or one made from the model."""
    if s["name"]:
        return s["name"]
    base = s["hf"] or (pathlib.Path(s["gguf"]).stem if s["gguf"] else model)
    return slug(base + ("-quick" if s["quick"] else ""))


def pick_model(url, wanted, api_key, resume=False):
    """The model id to benchmark on the server at `url`."""
    models = list_models(url, api_key)
    if models is None:
        raise SystemExit(f"No OpenAI-compatible server answers at {url}. Try `./bench doctor`.")
    if wanted:
        if resume and wanted not in models:
            raise SystemExit(f"This run benchmarked {wanted}, which {url} no longer serves. "
                             "Start that model again to resume, or start a new run with another --name.")
        return wanted
    if len(models) == 1:
        return models[0]
    if not models:
        raise SystemExit(f"{url} lists no models; pass --model.")
    raise SystemExit(f"{url} serves several models; choose one with --model:\n  " + "\n  ".join(models))


def check_folder(name, target):
    """Refuse to mix another model's results into an existing results folder.

    Servers often report an alias (llama.cpp's --alias, such as "chat") rather than the
    model, so the default name alone cannot tell two models apart.
    """
    try:
        saved = json.loads((RESULTS / name / "target.json").read_text())
    except (OSError, ValueError):
        return
    changed = [k for k in ("source", "model") if k in target and saved.get(k) and saved[k] != target[k]]
    old, new = saved.get("model_path"), target.get("model_path")
    if old and new and pathlib.PurePath(old).name != pathlib.PurePath(new).name:
        changed.append("model file")
    if changed:
        earlier = pathlib.PurePath(old).name if old else f"{saved.get('model')} from {saved.get('source')}"
        raise SystemExit(
            f"results/{name}/ holds an earlier run of another model: {earlier} ({', '.join(changed)} differ).\n"
            f"Choose a new folder with --name, or continue that run with ./bench resume {name}."
        )


def execute(settings, api_key, resume=False):
    """Benchmark what `settings` describe, starting llama.cpp first for --hf / --gguf."""
    s = settings
    source = s["hf"] or s["gguf"]
    if not source:
        model = pick_model(s["url"], s["model"], api_key, resume)
        name = run_name(s, model)
        with run_lock(name):
            benchmark(s["url"], model, name, s, api_key, resume)
        return

    name = run_name(s, None)
    with run_lock(name):  # before starting llama.cpp: a running benchmark keeps its server and log
        if not resume:
            check_folder(name, {"source": source})
        log_path = RESULTS / name / "server.log"
        with LlamaServer(source, s["ctx"], s["parallel"], shlex.split(s["server_args"]), log_path) as server:
            benchmark(server.url, pick_model(server.url, None, api_key), name, s, api_key, resume)


def benchmark(url, model, name, s, api_key, resume):
    problem = chat_check(url, model, api_key)
    if problem:
        raise SystemExit(
            f"{model} at {url} did not answer a chat request ({problem}).\n"
            "bench measures chat models; embedding-only or completion-only servers can't be benchmarked."
        )
    meta = model_meta(url, model, api_key)
    target = {
        "name": name,
        "url": server_root(url) + "/v1", "model": model, "model_path": meta["model_path"], "api_key": api_key,
        "source": s["hf"] or s["gguf"] or url, "n_ctx": meta["n_ctx"], "parallel": s["parallel"],
        "thinking": s["thinking"],
        "extra_body": None if s["thinking"] else {"chat_template_kwargs": {"enable_thinking": False}},
        "tokenizer": None,
        "environment": environment(meta),
    }
    if not resume:
        check_folder(name, target)
    suites, plan = s["suites"], QUICK if s["quick"] else FULL
    if "speed" in suites:
        target["tokenizer"] = s["tokenizer"] or guess_tokenizer(model, s["hf"], meta["model_path"])
        say(f"Tokenizer for speed prompts: {target['tokenizer']}")
    if not meta["n_ctx"]:
        say("Note: this server does not report its context size. BFCL needs 16K tokens or more per request; "
            "with less, some samples fail, or on servers that cut long prompts short (Ollama does) the "
            "score quietly drops. For Ollama, set OLLAMA_CONTEXT_LENGTH=16384 or more.")
    elif meta["n_ctx"] < 16384:
        say(f"Note: the server gives each request {meta['n_ctx']} tokens of context. Some BFCL "
            "samples need more and will be skipped; 16K or more is recommended.")
    say(f"Benchmarking {model} at {target['url']} -> results/{name}/")
    say(f"Stop any time with Ctrl+C or `./bench stop {name}`; finished work is kept.")
    run_suites(target, suites, plan, s, resume)


def stop(names):
    if not names:
        names = [p.parent.name for p in RESULTS.glob("*/running.pid") if running_pid(p.parent.name)]
    running = []
    for name in names:
        pid = running_pid(name)
        if pid:
            os.kill(pid, signal.SIGINT)
            running.append(name)
            say(f"Stopping {name}: saving finished samples...")
        else:
            say(f"{name} is not running.")
    if not running:
        return say("Nothing to stop: no benchmark started by ./bench is running.")
    for _ in range(120):  # Inspect takes a few seconds to save and close its log
        if not any(running_pid(n) for n in running):
            break
        time.sleep(1)
    report(running)
    say("\nContinue later with: " + "  ".join(f"./bench resume {n}" for n in running))


def resume(name, api_key):
    try:
        saved = json.loads((RESULTS / name / "target.json").read_text())
    except (OSError, ValueError):
        raise SystemExit(f"No run called {name!r} in results/. See ./bench report for names.")
    if "settings" not in saved:
        raise SystemExit(f"results/{name}/target.json has no saved settings. Start it again with ./bench run --name {name}")
    settings = dict(saved["settings"], name=name)
    if settings.get("url") and not settings.get("model"):
        settings["model"] = saved.get("model")  # the model it ran, not whatever the server lists first now
    say(f"Resuming {name}: finished suites are skipped, stopped ones continue where they left off.")
    execute(settings, api_key, resume=True)


# --------------------------------------------------------------------------- main


def need_venv():
    if not (VENV_BIN / "inspect").exists():
        raise SystemExit("Inspect AI is not installed for this Python. Run bench as ./bench, "
                         "which sets up its own environment in .venv/.")


def main():
    parser = argparse.ArgumentParser(prog="bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="check tools, GPU and running model servers")
    p_doctor.add_argument("--url", help="check only this server")
    p_doctor.add_argument("--api-key")

    p_run = sub.add_parser("run", help="benchmark a model", formatter_class=argparse.RawDescriptionHelpFormatter,
                           description="Benchmark a model. Give exactly one of --url, --hf or --gguf.")
    p_run.add_argument("suites", nargs="*", help="speed, code, tools (default: all)")
    where = p_run.add_mutually_exclusive_group(required=True)
    where.add_argument("--url", help="a running OpenAI-compatible server, e.g. http://127.0.0.1:8080/v1")
    where.add_argument("--hf", help="Hugging Face GGUF for llama.cpp, e.g. unsloth/Qwen3-8B-GGUF:Q4_K_M")
    where.add_argument("--gguf", help="a local .gguf file for llama.cpp")
    p_run.add_argument("--model", help="model id to request with --url (needed when the server lists several)")
    p_run.add_argument("--name", help="results folder name (default: from the model)")
    p_run.add_argument("--quick", action="store_true",
                       help="minutes instead of an hour: 20 HumanEval, 100 BFCL, short speed sweep")
    p_run.add_argument("--thinking", action="store_true",
                       help="let reasoning models think (default: off, for speed and comparability)")
    p_run.add_argument("--tokenizer", help="Hugging Face repo with the model's tokenizer (default: guessed)")
    p_run.add_argument("--parallel", type=int, default=1,
                       help="concurrent requests (default 1); with --hf/--gguf also the server's slots")
    p_run.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"))
    p_run.add_argument("--ctx", type=int, default=32768,
                       help="context per request for --hf/--gguf (default 32768)")
    p_run.add_argument("--server-args", default="",
                       help='extra llama.cpp flags for --hf/--gguf, e.g. "--n-cpu-moe 8"')

    sub.add_parser("report", help="table of every run").add_argument("names", nargs="*")
    sub.add_parser("view", help="open Inspect's log viewer for every run")
    sub.add_parser("stop", help="stop running benchmarks, keeping finished work").add_argument(
        "names", nargs="*", help="which runs (default: every running one)")
    p_resume = sub.add_parser("resume", help="continue a stopped benchmark where it left off")
    p_resume.add_argument("name", help="the run's results folder name, as shown by ./bench report")
    p_resume.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY"))

    args = parser.parse_args()

    if args.command == "run":
        if args.model and not args.url:
            parser.error("--model works with --url only; bench serves --hf/--gguf models under the name 'bench'")
        if args.parallel < 1:
            parser.error("--parallel must be 1 or more")
        unknown = [s for s in args.suites if s not in SUITES]
        if unknown:
            parser.error(f"unknown suite {', '.join(unknown)}; choose from {', '.join(SUITES)}")

    if args.command == "doctor":
        return doctor(args)
    if args.command == "stop":
        return stop(args.names)
    need_venv()
    if args.command == "report":
        return report(args.names)
    if args.command == "view":
        return run([VENV_BIN / "inspect", "view", "--log-dir", RESULTS])

    signal.signal(signal.SIGINT, on_interrupt)
    if args.command == "resume":
        return resume(args.name, args.api_key)

    settings = {k: getattr(args, k) for k in SETTINGS}
    settings["suites"] = args.suites or list(SUITES)
    if settings["gguf"]:
        settings["gguf"] = str(pathlib.Path(settings["gguf"]).resolve())
    execute(settings, args.api_key)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Stopped at once; the interrupted suite may be incomplete. ./bench resume NAME continues it.")
