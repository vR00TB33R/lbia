"""lbia (llama-benchy + Inspect AI): benchmark any local LLM with community tools.

    lbia doctor                         what is installed, what servers are running
    lbia run --url URL [SUITES]         benchmark a server that is already running
    lbia run --hf REPO:QUANT            start llama.cpp with a Hugging Face model, benchmark it, stop it
    lbia run --gguf FILE.gguf           same, with a local GGUF file
    lbia report                         one table with every run
    lbia view                           browse every question and answer (Inspect's log viewer)
    lbia stop [NAME]                    stop a running benchmark, keeping what it finished
    lbia resume NAME                    continue a stopped benchmark where it left off

Suites (default: speed code tools long; --all adds the rest; --quick leaves out code, gpqa
and aime unless they are named):
    speed     llama-benchy: prompt reading and generation speed at growing context
    code      LiveCodeBench Pro: competitive programming in C++, judged in a Docker sandbox
    tools     BFCL: Berkeley Function Calling Leaderboard (tool calling)
    long      needle in a haystack: finding a fact in a long text, up to the server's context
    ifeval    IFEval: following formatting and length instructions
    mmlu_pro  MMLU-Pro: knowledge and reasoning in 14 subjects
    gpqa      GPQA Diamond: graduate-level science questions
    aime      AIME 2026: competition math (use --thinking)

Run `lbia run --help` for every option. Runs are saved in $LBIA_RESULTS
(default: ~/.local/share/lbia/results).
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import math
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



def results_dir():
    """Where runs are saved: $LBIA_RESULTS, or lbia/results in the user's data folder."""
    if os.environ.get("LBIA_RESULTS"):
        return pathlib.Path(os.environ["LBIA_RESULTS"]).expanduser()
    data = os.environ.get("XDG_DATA_HOME") or pathlib.Path.home() / ".local" / "share"
    return pathlib.Path(data) / "lbia" / "results"


RESULTS = results_dir()
VENV_BIN = pathlib.Path(sys.executable).parent

# Ports that local model servers use by default, probed by `doctor`.
KNOWN_PORTS = {
    8080: "llama.cpp (default)",
    11434: "Ollama",
    1234: "LM Studio",
    8000: "vLLM / SGLang",
    5001: "KoboldCpp",
    9931: "lbia serve/: chat",
    8012: "lbia serve/: completion",
    8010: "lbia serve/: embeddings (not benchmarked: lbia measures chat models)",
    8090: "Strata",
}

# The Inspect AI suites. quick / full: how many samples a run uses (None: all), always the
# same ones (shuffled with a fixed seed). score_key: the part of a dict score to report.
# docker: the suite runs code in a Docker sandbox. gated: its Hugging Face dataset needs a login.
# slow: --quick leaves it out unless it is named. testcases: it needs LiveCodeBench Pro's test
# cases, a one-time download of about 15 GB (see testcase_download).
BFCL_CATEGORIES = "simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,multi_turn_base"
INSPECT_SUITES = {
    "code": {"task": "inspect_evals/livecodebench_pro", "column": "Code (LCB Pro)",
             "title": "LiveCodeBench Pro, easy and medium problems (C++ competitive programming)",
             "args": {"difficulty": "[easy,medium]"}, "quick": 20, "full": None, "docker": True,
             "gated": "QAQAQAQAQ/LiveCodeBench-Pro", "testcases": True, "slow": True},
    "tools": {"task": "inspect_evals/bfcl", "column": "Tools (BFCL)",
              "title": "BFCL function calling",
              "args": {"categories": BFCL_CATEGORIES}, "quick": 30, "full": None},
    "long": {"task": "inspect_evals/niah", "column": "Long (NIAH)",
             "title": "needle in a haystack, up to the server's context",
             "quick": None, "full": None},  # size set from the server's context: see niah_args
    "ifeval": {"task": "inspect_evals/ifeval", "column": "IFEval",
               "title": "IFEval instruction following (prompt-level, strict)",
               "quick": 20, "full": None, "score_key": "prompt_level_strict"},
    "mmlu_pro": {"task": "inspect_evals/mmlu_pro", "column": "MMLU-Pro",
                 "title": "MMLU-Pro knowledge and reasoning", "quick": 50, "full": 1000},
    "gpqa": {"task": "inspect_evals/gpqa_diamond", "column": "GPQA",
             "title": "GPQA Diamond science questions",
             "quick": 40, "full": None, "epochs": 1, "slow": True},  # epochs: the task repeats each question 4 times
    "aime": {"task": "inspect_evals/aime2026", "column": "AIME",
             "title": "AIME 2026 competition math", "quick": 10, "full": None, "slow": True},
}
SUITES = {"speed": "llama-benchy speed sweep"} | {name: s["title"] for name, s in INSPECT_SUITES.items()}
DEFAULT_SUITES = ["speed", "code", "tools", "long"]

# Speed sweep depths and repetitions; "quick" trades coverage for minutes instead of hours.
FULL = {"quick": False, "depths": [0, 4096, 8192, 16384], "runs": 3}
QUICK = {"quick": True, "depths": [0, 4096], "runs": 1}

# Longest answer, in tokens, without and with thinking: room for reasoning, but a model stuck
# repeating itself can't spend many minutes on one question.
MAX_TOKENS = {False: 4096, True: 16384}

# Parallel downloads for LiveCodeBench Pro's test cases (measured: 4x faster than one at a time).
DOWNLOAD_WORKERS = 16

# One speed request: tokens of prompt to read, tokens to generate.
PROMPT_TOKENS, GEN_TOKENS = 2048, 128

FALLBACK_TOKENIZER = "Qwen/Qwen3-0.6B"  # public; only used to size speed prompts

# Everything `run` was given (except the API key), saved in target.json so
# `resume` can repeat the run exactly.
SETTINGS = ("url", "hf", "gguf", "model", "name", "quick", "thinking", "tokenizer", "parallel", "ctx", "server_args")

# What target.json records about the model and the machine it ran on.
TARGET_KEYS = ("name", "url", "model", "model_path", "tokenizer", "source", "n_ctx", "thinking", "thinking_seen",
               "environment")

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
# Ctrl+C or `lbia stop` sends SIGINT to lbia. lbia passes it on once to the tool
# that is running (Inspect saves finished samples and marks the log "cancelled";
# llama-benchy just stops), runs no further suites, and stops any llama.cpp it started.
# Tools run in their own session, so a terminal Ctrl+C reaches them only through lbia.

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

    A running lbia holds a lock on running.pid (see run_lock). A file left behind by a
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
    with open(path, "a+") as f:  # not "w": that would wipe a running lbia's pid
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{name} is already being benchmarked. Stop it with: lbia stop {name}")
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


def chat(url, body, api_key=None, timeout=600):
    """POST a chat completion request and return the parsed answer."""
    request = urllib.request.Request(server_root(url) + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def chat_check(url, model, api_key=None):
    """None if the server answers a one-token chat request, else the reason it didn't."""
    try:
        chat(url, {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "Hi"}]}, api_key)
        return None
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}"
    except (urllib.error.URLError, OSError, ValueError) as error:
        return str(error)


def thinking_seen(url, model, extra_body, api_key=None):
    """Whether the model reasons before it answers, with the request settings a run uses.

    Servers return reasoning in its own field (reasoning_content or reasoning) or inside
    <think> tags. None if the server did not answer.
    """
    body = {"model": model, "max_tokens": 1024, "temperature": 0,
            "messages": [{"role": "user", "content": "What is 12 + 30? Reply with only the number."}]}
    try:
        answer = chat(url, body | (extra_body or {}), api_key)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    message = ((answer.get("choices") or [{}])[0]).get("message") or {}
    return bool(message.get("reasoning_content") or message.get("reasoning")
                or "<think>" in (message.get("content") or ""))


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


def hf_token():
    """The Hugging Face token the datasets library will use, if any."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    home = pathlib.Path(os.environ.get("HF_HOME") or pathlib.Path.home() / ".cache" / "huggingface")
    try:
        return pathlib.Path(os.environ.get("HF_TOKEN_PATH") or home / "token").read_text().strip() or None
    except OSError:
        return None


def hf_dataset_access(repo):
    """None if this machine can download Hugging Face dataset `repo`, else how to get access."""
    how = (f"its dataset is gated on Hugging Face. Accept the terms at https://huggingface.co/datasets/{repo} "
           "(a free account; access is granted at once), then log in: `uvx --from huggingface_hub hf auth login`, "
           "or set HF_TOKEN.")
    try:
        info = get_json(f"https://huggingface.co/api/datasets/{repo}", timeout=10)
    except (urllib.error.URLError, OSError, ValueError):
        return None  # offline: the suite reports its own error
    data = [f["rfilename"] for f in info.get("siblings", []) if not f["rfilename"].endswith(".md")]
    if not info.get("gated") or not data:
        return None
    token = hf_token()
    if not token:
        return how
    request = urllib.request.Request(f"https://huggingface.co/datasets/{repo}/resolve/main/{data[0]}",
                                     method="HEAD", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=10):
            return None
    except urllib.error.HTTPError as error:
        return how if error.code in (401, 403) else None
    except (urllib.error.URLError, OSError):
        return None


def hf_hub_cache():
    """The folder where Hugging Face downloads are kept, as huggingface_hub chooses it."""
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    home = os.environ.get("HF_HOME") or pathlib.Path(os.environ.get("XDG_CACHE_HOME") or
                                                       pathlib.Path.home() / ".cache") / "huggingface"
    return pathlib.Path(home).expanduser() / "hub"


def testcase_download():
    """What the code suite still has to download: (repo, revision, files, bytes), or None if unknown.

    inspect_evals fetches LiveCodeBench Pro's test cases one file at a time, all 707 (about
    15 GB) whatever the difficulty, before the first question. lbia fetches them in parallel
    first, into the same cache at the same revision, so Inspect finds them there.
    """
    try:
        from inspect_evals.livecodebench_pro.dataset import DATASET_TESTCASES, DATASET_TESTCASES_REVISION
    except ImportError:
        return None
    repo, revision = DATASET_TESTCASES, DATASET_TESTCASES_REVISION
    try:
        info = get_json(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true",
                        hf_token(), timeout=10)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    snapshot = hf_hub_cache() / f"datasets--{repo.replace('/', '--')}" / "snapshots" / revision
    missing = [f for f in info.get("siblings", []) if not (snapshot / f["rfilename"]).exists()]
    return repo, revision, len(missing), sum(f.get("size") or 0 for f in missing)


def free_bytes(path):
    """Free space on the disk that holds `path`, which may not exist yet."""
    path = pathlib.Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def gigabytes(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"


def confirm_testcases(need):
    """Warn before the test-case download; True to go ahead. At a terminal, ask first."""
    repo, revision, files, size = need
    say(f"Warning: the code suite needs {gigabytes(size)} of LiveCodeBench Pro test cases ({files} files), "
        f"downloaded once to {hf_hub_cache()} and reused by every later run. lbia fetches them, "
        f"{DOWNLOAD_WORKERS} at a time, just before the code suite starts.")
    free = free_bytes(hf_hub_cache())
    if free < size + 2e9:
        say(f"Skipping code: the disk has {gigabytes(free)} free. Free up space (or set HF_HOME to a "
            "bigger disk) and resume the run.")
        return False
    if not sys.stdin.isatty():
        return True
    try:
        answer = input("Download them? [Y/n] ").strip().lower()
    except EOFError:
        answer = "n"
    if answer in ("n", "no"):
        say("Skipping code for now: the other suites run. Resume the run to download them later.")
        return False
    return True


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
            "--host", "127.0.0.1", "--port", str(self.port), "--alias", "lbia",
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


def niah_args(n_ctx, quick):
    """Needle-in-a-haystack sizes that fit the server's context.

    niah measures texts in OpenAI's tokenizer, and other models' tokenizers can need more
    tokens for the same text: keep the longest text to three quarters of the context, less
    room for the question and answer.
    """
    longest = max(2048, int((n_ctx or 16384) * 0.75) - 1024)
    if quick:
        longest = min(longest, 16384)
    steps = 3 if quick else 5
    return {"min_context": min(1024, longest // 2), "max_context": longest,
            "n_contexts": steps, "n_positions": steps}


def run_inspect(suite, target, out_dir, quick):
    spec = INSPECT_SUITES[suite]
    limit = spec["quick"] if quick else spec["full"]
    args = dict(spec.get("args", {}))
    if suite == "long":
        args |= niah_args(target["n_ctx"], quick)
    env = inspect_env(target)
    command = [
        VENV_BIN / "inspect", "eval", spec["task"],
        "--model", f"openai-api/local/{target['model']}",
        "--log-dir", out_dir / "inspect",
        "--tags", target["name"],
        "--max-connections", str(target["parallel"]),
        "--temperature", "0",
        # A few samples may be too long for a small context; skip them (they
        # show as a smaller "of N" in the report) instead of losing the run.
        "--fail-on-error", "0.1",
        "--max-tokens", str(MAX_TOKENS[target["thinking"]]),
    ]
    for key, value in args.items():
        command += ["-T", f"{key}={value}"]
    if "epochs" in spec:
        command += ["--epochs", str(spec["epochs"])]
    if target["extra_body"]:
        command += ["--extra-body", json.dumps(target["extra_body"])]
    if limit:
        command += ["--limit", str(limit), "--sample-shuffle", "42"]
    return run(command, env)


def download_testcases(need):
    """Fetch LiveCodeBench Pro's test cases in parallel into the Hugging Face cache."""
    repo, revision, files, size = need
    say(f"Downloading {files} test-case files ({gigabytes(size)}), {DOWNLOAD_WORKERS} at a time...")
    return run([VENV_BIN / "hf", "download", repo, "--repo-type", "dataset", "--revision", revision,
                "--max-workers", str(DOWNLOAD_WORKERS)], dict(os.environ, HF_HUB_DISABLE_UPDATE_CHECK="1"))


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

    # Ask about the big test-case download now, before hours of other suites, not when it starts.
    todo = [s for s in suites if not (resume and suite_done(s, out_dir, latest))]
    testcases, declined = None, False
    needs = [s for s in todo if INSPECT_SUITES.get(s, {}).get("testcases")]
    if needs and docker_ok() and not hf_dataset_access(INSPECT_SUITES[needs[0]]["gated"]):
        testcases = testcase_download()
        declined = bool(testcases and testcases[2]) and not confirm_testcases(testcases)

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
        elif INSPECT_SUITES[suite].get("docker") and not docker_ok():
            say(f"Skipping {suite}: it runs answers in Docker, and Docker is not reachable. See `lbia doctor`.")
            code = 1
        elif INSPECT_SUITES[suite].get("gated") and (problem := hf_dataset_access(INSPECT_SUITES[suite]["gated"])):
            say(f"Skipping {suite}: {problem}")
            code = 1
        elif INSPECT_SUITES[suite].get("testcases") and declined:
            say(f"Skipping {suite}: its test cases are not downloaded.")
            code = 1
        elif INSPECT_SUITES[suite].get("testcases") and testcases and testcases[2] and (
                code := download_testcases(testcases)):
            say(f"Skipping {suite}: the test-case download did not finish. Resume the run to continue it.")
        elif log:  # resume: Inspect re-runs only the samples the stopped log lacks
            code = run([VENV_BIN / "inspect", "eval-retry", log[0].name,
                        "--log-dir", out_dir / "inspect"], inspect_env(target, log[1].eval.model))
        else:
            code = run_inspect(suite, target, out_dir, plan["quick"])
        if code:
            failed.append(suite)

    say()
    report([name])
    if STOP["requested"]:
        raise SystemExit(f"Stopped. Continue later with: lbia resume {name}")
    if failed:
        raise SystemExit(f"These suites did not finish: {', '.join(failed)}. "
                         f"Retry them with: lbia resume {name}")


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

    task_suites = {spec["task"].split("/")[-1]: name for name, spec in INSPECT_SUITES.items()}
    found = {}
    if not log_dir.is_dir():
        return found
    for info in sorted(list_eval_logs(str(log_dir)), key=lambda i: i.mtime or 0):
        header = read_eval_log(info, header_only=True)
        suite = task_suites.get(header.eval.task.split("/")[-1])
        if suite:
            found[suite] = (info, header)
    return found


def sample_scores(info, suite):
    """Each finished sample's score, from 0 to 1."""
    from inspect_ai.log import read_eval_log_sample_summaries
    from inspect_ai.scorer import value_to_float

    to_float = value_to_float()
    key = INSPECT_SUITES[suite].get("score_key")
    values = []
    for sample in read_eval_log_sample_summaries(info):
        if not sample.scores:  # failed sample, or not scored yet
            continue
        value = next(iter(sample.scores.values())).value
        if isinstance(value, dict):
            value = value.get(key)
        if value is not None:
            values.append(to_float(value))
    return values


def mean_and_margin(values):
    """The mean score and the half-width of its 95% confidence interval.

    Pass/fail scores use the Wilson interval, which stays honest on small samples and at
    0% or 100%; partial-credit scores use the normal approximation.
    """
    n, z = len(values), 1.96
    mean = sum(values) / n
    if all(v in (0, 1) for v in values):
        return mean, z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    if n < 2:
        return mean, None
    spread = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, z * spread / math.sqrt(n)


def score_text(values):
    """Like "62.5% ±7.0 of 40"."""
    mean, margin = mean_and_margin(values)
    plus = f" ±{100 * margin:.1f}" if margin is not None else ""
    return f"{100 * mean:.1f}%{plus} of {len(values)}"


def inspect_summary(log_dir, is_running=False):
    """Latest result per suite: {"code": "31.2% ±4.1 of 480", "tools": "80.1% ±5.7 of 186, stopped (186/1698)"}."""
    found = {}
    for suite, (info, header) in latest_logs(log_dir).items():
        values = sample_scores(info, suite)
        if header.status == "success":
            found[suite] = score_text(values) if values else "done"
            continue
        # Not finished: score the samples done so far and show how far it got.
        # "started" with no lbia process alive means it was killed; resume
        # continues it either way.
        total = header.eval.config.limit or header.eval.dataset.samples or "?"
        state = {"started": "running" if is_running else "stopped", "cancelled": "stopped"}.get(header.status, header.status)
        partial = f"{score_text(values)}, " if values else ""
        found[suite] = f"{partial}{state} ({len(values)}/{total})"
    return found


def report(names=None):
    if not RESULTS.is_dir():
        say("No results yet. Run `lbia run --url ...` first.")
        return
    folders = sorted(p for p in RESULTS.iterdir() if p.is_dir())
    if names:
        folders = [p for p in folders if p.name in names]

    def fmt(value):
        return "-" if value is None else f"{value:.1f}"

    def thinking(info):
        if not info:
            return "-"
        if info.get("thinking"):
            return "on"
        return "on*" if info.get("thinking_seen") else "off"

    runs = []
    for folder in folders:
        info = {}
        try:
            info = json.loads((folder / "target.json").read_text())
        except (OSError, ValueError):
            pass
        speed = speed_summary(folder / "speed.json") or {}
        scores = inspect_summary(folder / "inspect", is_running=bool(running_pid(folder.name)))
        runs.append((folder.name, info, speed, scores))
    if not runs:
        say("No runs match.")
        return

    # A column for each suite that some run has, in the usual order.
    suites = [s for s in INSPECT_SUITES if any(s in scores for *_, scores in runs)] or DEFAULT_SUITES[1:]
    headers = ["Run", "Think", "Gen tok/s", "Gen @deep", "Prompt tok/s"]
    headers += [INSPECT_SUITES[s]["column"] for s in suites] + ["Date"]
    rows = []
    for name, info, speed, scores in runs:
        rows.append([
            name,
            thinking(info),
            fmt(speed.get("gen")),
            f"{fmt(speed['gen_deep'])} @{speed['deep'] // 1024}k" if speed.get("deep") else "-",
            fmt(speed.get("prompt")),
            *[scores.get(s) or "-" for s in suites],
            (info.get("date") or "")[:10],
        ])

    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    for row in [headers, ["-" * w for w in widths]] + rows:
        say("  ".join(str(v).ljust(widths[n]) for n, v in enumerate(row)))
    say("\nScores: share of samples passed, ± a 95% confidence interval, \"of N\" samples (quick runs use fewer).\n"
        "Differences smaller than the ± are mostly noise.")
    if any("(" in str(v) for row in rows for v in row[5:-1]):
        say("Unfinished suites are scored on the samples done so far. Their questions come in a fixed order "
            "(BFCL one category at a time), so the final score can differ a lot.")
    if any(row[1] == "on*" for row in rows):
        say("on*: thinking was requested off, but the model thought anyway (the server ignores the switch).")


# --------------------------------------------------------------------------- doctor


def docker_ok():
    if not shutil.which("docker"):
        return False
    try:  # a stuck Docker daemon would otherwise hang lbia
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
    ok(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}")
    for package in ("inspect_ai", "inspect_evals", "llama_benchy"):
        try:
            __import__(package)
            ok(True, f"{package} installed")
        except ImportError:
            ok(False, f"{package} missing: reinstall lbia (./install.sh in its source folder)")
    docker = docker_ok()
    ok(docker, "Docker reachable (needed by the code suite)" if docker
       else "Docker not reachable: the code suite needs it (install Docker, start it, add yourself to the docker group)")
    for suite, spec in INSPECT_SUITES.items():
        if spec.get("gated"):
            problem = hf_dataset_access(spec["gated"])
            ok(not problem, f"{suite} suite: Hugging Face dataset access" if not problem else f"{suite} suite: {problem}")
        if spec.get("testcases") and (need := testcase_download()):
            ok(not need[2], f"{suite} suite: test cases downloaded" if not need[2] else
               f"{suite} suite: {gigabytes(need[3])} of test cases left to download before its first run "
               f"({need[2]} files, once, to {hf_hub_cache()}; {gigabytes(free_bytes(hf_hub_cache()))} free)")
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
        say("  none answered. Start one, or use --hf / --gguf to let lbia start llama.cpp.")


# --------------------------------------------------------------------------- run


def run_name(s, model):
    """The results folder for a run: --name, or one made from the model."""
    if s["name"]:
        return s["name"]
    base = s["hf"] or (pathlib.Path(s["gguf"]).stem if s["gguf"] else model)
    return slug(base + ("-thinking" if s["thinking"] else "") + ("-quick" if s["quick"] else ""))


def pick_model(url, wanted, api_key, resume=False):
    """The model id to benchmark on the server at `url`."""
    models = list_models(url, api_key)
    if models is None:
        raise SystemExit(f"No OpenAI-compatible server answers at {url}. Try `lbia doctor`.")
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
            f"{RESULTS / name} holds an earlier run of another model: {earlier} ({', '.join(changed)} differ).\n"
            f"Choose a new folder with --name, or continue that run with lbia resume {name}."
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
            "lbia measures chat models; embedding-only or completion-only servers can't be benchmarked."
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
    target["thinking_seen"] = thinking_seen(url, model, target["extra_body"], api_key)
    if target["thinking_seen"] and not s["thinking"]:
        say("Note: thinking was requested off, but the model reasoned anyway: this server ignores the switch "
            "(chat_template_kwargs). Scores measure the model with thinking on; the report marks the run on*.")
    elif target["thinking_seen"] is False and s["thinking"]:
        say("Note: --thinking is on, but the model answered without reasoning; it may not be a reasoning model.")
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
    say(f"Benchmarking {model} at {target['url']} -> {RESULTS / name}")
    say(f"Stop any time with Ctrl+C or `lbia stop {name}`; finished work is kept.")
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
        return say("Nothing to stop: no benchmark started by lbia is running.")
    for _ in range(120):  # Inspect takes a few seconds to save and close its log
        if not any(running_pid(n) for n in running):
            break
        time.sleep(1)
    report(running)
    say("\nContinue later with: " + "  ".join(f"lbia resume {n}" for n in running))


def resume(name, api_key):
    try:
        saved = json.loads((RESULTS / name / "target.json").read_text())
    except (OSError, ValueError):
        raise SystemExit(f"No run called {name!r} in {RESULTS}. See lbia report for names.")
    if "settings" not in saved:
        raise SystemExit(f"{RESULTS / name / 'target.json'} has no saved settings. Start it again with lbia run --name {name}")
    settings = dict(saved["settings"], name=name)
    if settings.get("url") and not settings.get("model"):
        settings["model"] = saved.get("model")  # the model it ran, not whatever the server lists first now
    say(f"Resuming {name}: finished suites are skipped, stopped ones continue where they left off.")
    execute(settings, api_key, resume=True)


# --------------------------------------------------------------------------- shell completion
#
# The scripts are thin: on Tab they run `lbia __complete WORD...` with the words after `lbia`
# (the last is the one being completed) and offer what it prints, one per line; the shell
# filters by what was typed. A first line of FILES_GGUF asks the shell for .gguf files instead.

FILES_GGUF = "__files_gguf__"

COMPLETION_SCRIPTS = {
    "bash": r'''# bash completion for lbia. Install: lbia completion bash > ~/.local/share/bash-completion/completions/lbia
_lbia() {
    local cur="${COMP_WORDS[COMP_CWORD]}" IFS=$'\n'
    local -a words items
    local i
    # A loop, not "${COMP_WORDS[@]:1:COMP_CWORD}": bash 3.2 (macOS) joins a sliced array into
    # one word when IFS is changed.
    for ((i = 1; i <= COMP_CWORD; i++)); do words+=("${COMP_WORDS[i]}"); done
    items=($(command lbia __complete "${words[@]}" 2>/dev/null))
    if [[ "${items[0]-}" == __files_gguf__ ]]; then
        compopt -o filenames 2>/dev/null
        COMPREPLY=($(compgen -f -X '!*.gguf' -- "$cur") $(compgen -d -- "$cur"))
    else
        COMPREPLY=($(compgen -W "${items[*]-}" -- "$cur"))
    fi
}
complete -F _lbia lbia
''',
    "zsh": r'''#compdef lbia
# zsh completion for lbia. Install: lbia completion zsh > _lbia, in a folder on $fpath
_lbia() {
    local -a items
    items=(${(f)"$(command lbia __complete "${(@)words[2,CURRENT]}" 2>/dev/null)"})
    if [[ "${items[1]}" == __files_gguf__ ]]; then
        _files -g '*.gguf'
    else
        compadd -a items
    fi
}
if [[ "${funcstack[1]}" == _lbia ]]; then
    _lbia "$@"
else
    compdef _lbia lbia
fi
''',
    "fish": r'''# fish completion for lbia. Install: lbia completion fish > ~/.config/fish/completions/lbia.fish
function __lbia_complete
    set -l words (commandline -opc)
    set -e words[1]
    set -l current (commandline -ct)
    set -l items (command lbia __complete $words "$current" 2>/dev/null)
    if test "$items[1]" = __files_gguf__
        __fish_complete_suffix .gguf
    else
        printf '%s\n' $items
    end
end
complete -c lbia -f -a '(__lbia_complete)'
''',
}


def run_names(running_only=False):
    """Names of the saved runs, for completion."""
    if not RESULTS.is_dir():
        return []
    names = sorted(p.name for p in RESULTS.iterdir() if p.is_dir())
    return [n for n in names if running_pid(n)] if running_only else names


def complete(parser, words):
    """What can come next on an lbia command line: `words` follow `lbia`, the last being typed."""
    words = words or [""]
    current, before = words[-1], words[:-1]
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    if not before:
        return list(commands) if not current.startswith("-") else ["--help", "--version"]
    command = commands.get(before[0])
    if command is None:
        return []
    options = [o for a in command._actions for o in a.option_strings]
    takes_value = {o for a in command._actions if a.nargs != 0 for o in a.option_strings}
    if before[-1] in takes_value:
        return [FILES_GGUF] if before[-1] == "--gguf" else []
    if current.startswith("-"):
        return [o for o in options if o not in before]
    given = [w for prev, w in zip(before, before[1:]) if not w.startswith("-") and prev not in takes_value]
    if before[0] == "run":
        return [s for s in SUITES if s not in given]
    if before[0] == "report":
        return [n for n in run_names() if n not in given]
    if before[0] == "stop":
        return [n for n in run_names(running_only=True) if n not in given]
    if before[0] in ("resume", "completion") and not given:
        return run_names() if before[0] == "resume" else list(COMPLETION_SCRIPTS)
    return []


# --------------------------------------------------------------------------- main


def need_venv():
    if not (VENV_BIN / "inspect").exists():
        raise SystemExit("Inspect AI is not installed for this Python. Install lbia with ./install.sh, "
                         "or run it from its source folder with: uv run lbia")


def version():
    from importlib import metadata

    try:
        return metadata.version("lbia")
    except metadata.PackageNotFoundError:
        return "(not installed)"


def build_parser():
    parser = argparse.ArgumentParser(prog="lbia", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"lbia {version()}")
    sub = parser.add_subparsers(dest="command", required=True)
    api_key = {"default": os.environ.get("LBIA_API_KEY"), "help": "for servers that need one (default: $LBIA_API_KEY)"}

    p_doctor = sub.add_parser("doctor", help="check tools, GPU and running model servers")
    p_doctor.add_argument("--url", help="check only this server")
    p_doctor.add_argument("--api-key", **api_key)

    p_run = sub.add_parser("run", help="benchmark a model", formatter_class=argparse.RawDescriptionHelpFormatter,
                           description="Benchmark a model. Give exactly one of --url, --hf or --gguf.")
    p_run.add_argument("suites", nargs="*",
                       help=f"any of {', '.join(SUITES)} (default: {' '.join(DEFAULT_SUITES)})")
    p_run.add_argument("--all", action="store_true", help="run every suite")
    where = p_run.add_mutually_exclusive_group(required=True)
    where.add_argument("--url", help="a running OpenAI-compatible server, e.g. http://127.0.0.1:8080/v1")
    where.add_argument("--hf", help="Hugging Face GGUF for llama.cpp, e.g. unsloth/Qwen3-8B-GGUF:Q4_K_M")
    where.add_argument("--gguf", help="a local .gguf file for llama.cpp")
    p_run.add_argument("--model", help="model id to request with --url (needed when the server lists several)")
    p_run.add_argument("--name", help="results folder name (default: from the model)")
    p_run.add_argument("--quick", action="store_true",
                       help="a first look in minutes: fewer samples per suite, a short speed sweep, "
                            "and the slow suites (code, gpqa, aime) only when named")
    p_run.add_argument("--thinking", action="store_true",
                       help="let reasoning models think (default: off, for speed and comparability); "
                            "the run name gets -thinking")
    p_run.add_argument("--tokenizer", help="Hugging Face repo with the model's tokenizer (default: guessed)")
    p_run.add_argument("--parallel", type=int, default=1,
                       help="concurrent requests (default 1); with --hf/--gguf also the server's slots")
    p_run.add_argument("--api-key", **api_key)
    p_run.add_argument("--ctx", type=int, default=32768,
                       help="context per request for --hf/--gguf (default 32768)")
    p_run.add_argument("--server-args", default="",
                       help='extra llama.cpp flags for --hf/--gguf, e.g. "--n-cpu-moe 8"')

    sub.add_parser("report", help="table of every run").add_argument("names", nargs="*")
    sub.add_parser("view", help="open Inspect's log viewer for every run")
    sub.add_parser("stop", help="stop running benchmarks, keeping finished work").add_argument(
        "names", nargs="*", help="which runs (default: every running one)")
    p_resume = sub.add_parser("resume", help="continue a stopped benchmark where it left off")
    p_resume.add_argument("name", help="the run's name, as shown by lbia report")
    p_resume.add_argument("--api-key", **api_key)
    sub.add_parser("completion", help="print the shell completion script (install.sh installs it)").add_argument(
        "shell", choices=list(COMPLETION_SCRIPTS))
    return parser


def pick_suites(named, every, quick):
    """The suites a run does: the ones named, or all, or the defaults; --quick drops slow ones not named."""
    suites = list(SUITES) if every else (named or DEFAULT_SUITES)
    slow = [s for s in suites if INSPECT_SUITES.get(s, {}).get("slow") and s not in named]
    if quick and slow:
        say(f"--quick leaves out the slow suites: {', '.join(slow)}. Name a suite to include it "
            f"(lbia run ... --quick {slow[0]}).")
        suites = [s for s in suites if s not in slow]
    return suites


def cli(argv):
    parser = build_parser()
    if argv[:1] == ["__complete"]:  # called by the completion scripts, on Tab
        for item in complete(parser, argv[1:]):
            print(item)
        return
    args = parser.parse_args(argv)

    if args.command == "run":
        if args.model and not args.url:
            parser.error("--model works with --url only; lbia serves --hf/--gguf models under the name 'lbia'")
        if args.parallel < 1:
            parser.error("--parallel must be 1 or more")
        unknown = [s for s in args.suites if s not in SUITES]
        if unknown:
            parser.error(f"unknown suite {', '.join(unknown)}; choose from {', '.join(SUITES)}")
        if args.all and args.suites:
            parser.error("give suite names or --all, not both")

    if args.command == "completion":
        return print(COMPLETION_SCRIPTS[args.shell], end="")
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
    settings["suites"] = pick_suites(args.suites, args.all, args.quick)
    if settings["gguf"]:
        settings["gguf"] = str(pathlib.Path(settings["gguf"]).resolve())
    execute(settings, args.api_key)


def main():
    """The `lbia` command."""
    try:
        cli(sys.argv[1:])
    except KeyboardInterrupt:
        raise SystemExit("Stopped at once; the interrupted suite may be incomplete. lbia resume NAME continues it.")
    except BrokenPipeError:  # output piped into a command that stopped reading, such as head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(1)


if __name__ == "__main__":
    main()
