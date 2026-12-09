"""Unit tests for lbia.py. Standard library only, no model server or GPU needed:

    python3 -m unittest discover -s tests -v
"""

import contextlib
import http.server
import io
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import lbia  # noqa: E402


class StubServer:
    """A tiny OpenAI-compatible server that lists `models` and answers chat requests.

    With `thinks`, it reasons unless a request turns thinking off with chat_template_kwargs,
    like llama.cpp; with `thinks="always"`, it ignores the switch, like some other servers.
    """

    def __init__(self, models, thinks=False):
        outer = self
        self.models = models
        self.thinks = thinks

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    self.reply({"data": [{"id": m} for m in outer.models]})
                else:
                    self.send_error(404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                think_off = body.get("chat_template_kwargs", {}).get("enable_thinking") is False
                message = {"content": "42"}
                if outer.thinks == "always" or (outer.thinks and not think_off):
                    message["reasoning_content"] = "12 plus 30 is 42."
                self.reply({"choices": [{"message": message}]})

            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class TempResults(unittest.TestCase):
    """Point lbia at an empty results folder for each test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(lbia, "RESULTS", pathlib.Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)


class Helpers(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(lbia.slug("unsloth/Qwen3-8B-GGUF:Q4_K_M"), "unsloth-qwen3-8b-gguf-q4_k_m")
        self.assertEqual(lbia.slug("///"), "model")
        self.assertEqual(len(lbia.slug("x" * 200)), 80)

    def test_server_root(self):
        for url in ("http://h:1/v1", "http://h:1/v1/", "http://h:1", "http://h:1/"):
            self.assertEqual(lbia.server_root(url), "http://h:1")

    def test_shown_masks_api_key(self):
        line = lbia.shown(["llama-benchy", "--api-key", "secret", "--model", "a b"])
        self.assertNotIn("secret", line)
        self.assertEqual(line, "llama-benchy --api-key '***' --model 'a b'")

    def test_run_name(self):
        s = {"name": None, "hf": "org/Repo-GGUF:Q4_K_M", "gguf": None, "quick": True, "thinking": False}
        self.assertEqual(lbia.run_name(s, None), "org-repo-gguf-q4_k_m-quick")
        s = {"name": None, "hf": None, "gguf": "/m/My.Model.gguf", "quick": False, "thinking": False}
        self.assertEqual(lbia.run_name(s, None), "my.model")
        s = {"name": "mine", "hf": None, "gguf": None, "quick": True}
        self.assertEqual(lbia.run_name(s, "x"), "mine")

    def test_run_name_marks_thinking(self):
        s = {"name": None, "hf": None, "gguf": None, "quick": True, "thinking": True}
        self.assertEqual(lbia.run_name(s, "qwen3:8b"), "qwen3-8b-thinking-quick")

    def test_niah_fits_the_context(self):
        full = lbia.niah_args(32768, quick=False)
        self.assertEqual(full["max_context"], 23552)  # 3/4 of the context, less room for the answer
        self.assertEqual((full["n_contexts"], full["n_positions"]), (5, 5))
        self.assertEqual(lbia.niah_args(65536, quick=True)["max_context"], 16384)
        self.assertEqual(lbia.niah_args(None, quick=False)["max_context"], 11264)  # unknown: assume 16K
        small = lbia.niah_args(4096, quick=False)
        self.assertLessEqual(small["min_context"], small["max_context"])

    def test_tokenizer_guess_from_model_path(self):
        path = "/home/u/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/abc/f.gguf"
        with mock.patch.object(lbia, "hf_tokenizer_repo", side_effect=lambda repo: repo) as lookup:
            self.assertEqual(lbia.guess_tokenizer("chat", model_path=path), "unsloth/gemma-4-26B-A4B-it-GGUF")
        lookup.assert_called_once_with("unsloth/gemma-4-26B-A4B-it-GGUF")

    def test_tokenizer_fallback(self):
        with mock.patch.object(lbia, "hf_tokenizer_repo", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(lbia.guess_tokenizer("qwen3:8b"), lbia.FALLBACK_TOKENIZER)


class SpeedSummary(TempResults):
    def write(self, rows):
        path = pathlib.Path(self.tmp.name) / "speed.json"
        path.write_text(json.dumps({"benchmarks": rows}))
        return path

    def test_shallow_and_deep(self):
        def row(depth, gen, prompt, **extra):
            return {"context_size": depth, "tg_throughput": {"mean": gen}, "pp_throughput": {"mean": prompt}} | extra

        path = self.write([
            row(0, 70.0, 1500.0),
            row(4096, 0, 0, is_context_prefill_phase=True),  # ignored
            row(4096, 99.0, 9.0, concurrency=2),  # ignored
            row(4096, 60.0, 1200.0),
        ])
        self.assertEqual(lbia.speed_summary(path), {
            "gen": 70.0, "gen_deep": 60.0, "deep": 4096, "prompt": 1500.0, "prompt_deep": 1200.0})

    def test_missing_or_empty(self):
        self.assertIsNone(lbia.speed_summary(pathlib.Path(self.tmp.name) / "nope.json"))
        self.assertIsNone(lbia.speed_summary(self.write([])))


class RunLock(TempResults):
    def test_lock_marks_running_and_cleans_up(self):
        self.assertIsNone(lbia.running_pid("m"))
        with lbia.run_lock("m"):
            self.assertEqual(lbia.running_pid("m"), os.getpid())
            with self.assertRaises(SystemExit):
                with lbia.run_lock("m"):
                    pass
        self.assertIsNone(lbia.running_pid("m"))
        self.assertFalse(lbia.pid_file("m").exists())

    def test_stale_pid_file_is_not_running(self):
        # Left by a crash or reboot: the pid belongs to a live process (this one) but
        # nobody holds the lock, so nothing may be signalled.
        lbia.pid_file("m").parent.mkdir(parents=True)
        lbia.pid_file("m").write_text(str(os.getpid()))
        self.assertIsNone(lbia.running_pid("m"))
        with mock.patch.object(lbia.os, "kill") as kill, contextlib.redirect_stdout(io.StringIO()):
            lbia.stop([])
            lbia.stop(["m"])
        kill.assert_not_called()

    def test_lock_does_not_wipe_a_running_pid(self):
        with lbia.run_lock("m"):
            with self.assertRaises(SystemExit):
                with lbia.run_lock("m"):
                    pass
            self.assertEqual(lbia.pid_file("m").read_text(), str(os.getpid()))


class CheckFolder(TempResults):
    def save(self, **target):
        folder = pathlib.Path(self.tmp.name) / "chat"
        folder.mkdir()
        (folder / "target.json").write_text(json.dumps(target))

    def test_new_folder_is_fine(self):
        lbia.check_folder("chat", {"source": "x", "model": "chat"})

    def test_same_model_is_fine(self):
        self.save(source="http://h:1/v1", model="chat", model_path="/a/snap1/m.gguf")
        lbia.check_folder("chat", {"source": "http://h:1/v1", "model": "chat", "model_path": "/a/snap2/m.gguf"})

    def test_other_model_behind_same_alias_is_refused(self):
        self.save(source="http://h:1/v1", model="chat", model_path="/a/old.gguf")
        with self.assertRaises(SystemExit):
            lbia.check_folder("chat", {"source": "http://h:1/v1", "model": "chat", "model_path": "/a/new.gguf"})

    def test_other_source_is_refused(self):
        self.save(source="org/A-GGUF:Q4", model="lbia")
        with self.assertRaises(SystemExit):
            lbia.check_folder("chat", {"source": "org/B-GGUF:Q4"})


class PickModel(unittest.TestCase):
    def test_single_model(self):
        with StubServer(["only"]) as server:
            self.assertEqual(lbia.pick_model(server.url, None, None), "only")

    def test_several_models_need_choice(self):
        with StubServer(["a", "embed"]) as server:
            with self.assertRaises(SystemExit) as error:
                lbia.pick_model(server.url, None, None)
            self.assertIn("--model", str(error.exception.code))
            self.assertEqual(lbia.pick_model(server.url, "embed", None), "embed")

    def test_resume_refuses_missing_model(self):
        with StubServer(["new"]) as server:
            with self.assertRaises(SystemExit):
                lbia.pick_model(server.url, "old", None, resume=True)

    def test_no_server(self):
        with StubServer([]) as server:
            url = server.url
        with self.assertRaises(SystemExit):
            lbia.pick_model(url, None, None)

    def test_chat_check(self):
        with StubServer(["m"]) as server:
            self.assertIsNone(lbia.chat_check(server.url, "m"))


class SuiteDone(TempResults):
    def test_speed_and_logs(self):
        out = pathlib.Path(self.tmp.name)
        self.assertFalse(lbia.suite_done("speed", out, {}))
        (out / "speed.json").write_text("{}")
        self.assertTrue(lbia.suite_done("speed", out, {}))

        def log(status):
            return (None, mock.Mock(status=status))

        self.assertFalse(lbia.suite_done("code", out, {}))
        self.assertFalse(lbia.suite_done("code", out, {"code": log("cancelled")}))
        self.assertTrue(lbia.suite_done("code", out, {"code": log("success")}))


class LlamaServerCleanup(TempResults):
    def test_server_is_stopped_when_startup_fails(self):
        """A failed or interrupted start must not leave llama.cpp running."""
        fake = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(600)'"
        log = pathlib.Path(self.tmp.name) / "server.log"
        with mock.patch.dict(os.environ, {"LLAMA_SERVER": fake}), \
                mock.patch.dict(lbia.STOP, {"requested": True}), \
                contextlib.redirect_stdout(io.StringIO()):
            server = lbia.LlamaServer("org/M-GGUF:Q4", 4096, 2, [], log)
            self.assertIn("-np", server.command)
            self.assertEqual(server.command[server.command.index("-np") - 1], "8192")
            with self.assertRaises(SystemExit):
                with server:
                    self.fail("the benchmark must not start")
        self.assertIsNotNone(server.process.poll(), "llama.cpp process left running")
        self.assertTrue(server.log.closed)

    def test_llama_server_env_is_shell_quoted(self):
        with mock.patch.dict(os.environ, {"LLAMA_SERVER": "'/my path/llama' serve"}):
            self.assertEqual(lbia.llama_server_command(), ["/my path/llama", "serve"])


class Cli(unittest.TestCase):
    def run_lbia(self, *args):
        return subprocess.run([sys.executable, str(pathlib.Path(lbia.__file__)), *args],
                              capture_output=True, text=True)

    def test_model_needs_url(self):
        result = self.run_lbia("run", "--hf", "org/M-GGUF:Q4", "--model", "x")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--model works with --url only", result.stderr)

    def test_all_and_suites_conflict(self):
        result = self.run_lbia("run", "--url", "http://x/v1", "--all", "code")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not both", result.stderr)

    def test_version(self):
        result = self.run_lbia("--version")
        self.assertEqual(result.returncode, 0)
        self.assertTrue(result.stdout.startswith("lbia "))


class Scores(unittest.TestCase):
    def test_pass_fail_uses_wilson_interval(self):
        mean, margin = lbia.mean_and_margin([1] * 20)
        self.assertEqual(mean, 1.0)
        self.assertAlmostEqual(margin, 0.0805, places=3)  # not ±0: 20 of 20 is still uncertain
        mean, margin = lbia.mean_and_margin([1] * 145 + [0] * 19)  # 88% of 164
        self.assertAlmostEqual(margin, 0.049, places=3)

    def test_partial_credit_uses_normal_interval(self):
        mean, margin = lbia.mean_and_margin([0.5, 1.0, 0.7, 0.9])
        self.assertAlmostEqual(mean, 0.775)
        self.assertAlmostEqual(margin, 1.96 * 0.2217 / 2, places=3)
        self.assertEqual(lbia.mean_and_margin([0.5]), (0.5, None))

    def test_score_text(self):
        self.assertEqual(lbia.score_text([1, 1, 0, 1]), "75.0% ±32.7 of 4")


class HuggingFaceAccess(unittest.TestCase):
    GATED = {"gated": "auto", "siblings": [{"rfilename": "README.md"}, {"rfilename": "data/a.parquet"}]}

    def access(self, info, token, status=200):
        def urlopen(request, timeout):
            self.assertEqual(request.get_method(), "HEAD")
            self.assertTrue(request.full_url.endswith("/resolve/main/data/a.parquet"))
            if status != 200:
                raise urllib.error.HTTPError(request.full_url, status, "denied", {}, None)
            return contextlib.nullcontext()

        with mock.patch.object(lbia, "get_json", return_value=info), \
                mock.patch.object(lbia, "hf_token", return_value=token), \
                mock.patch.object(lbia.urllib.request, "urlopen", side_effect=urlopen):
            return lbia.hf_dataset_access("org/data")

    def test_public_dataset(self):
        self.assertIsNone(self.access({"gated": False, "siblings": self.GATED["siblings"]}, None))

    def test_gated_without_login(self):
        self.assertIn("hf auth login", self.access(self.GATED, None))

    def test_gated_with_access(self):
        self.assertIsNone(self.access(self.GATED, "token"))

    def test_gated_without_accepted_terms(self):
        self.assertIn("Accept the terms", self.access(self.GATED, "token", status=403))


class QuickSuites(unittest.TestCase):
    def pick(self, named=(), every=False, quick=True):
        with contextlib.redirect_stdout(io.StringIO()):
            return lbia.pick_suites(list(named), every, quick)

    def test_quick_leaves_out_slow_suites(self):
        self.assertEqual(self.pick(), ["speed", "tools", "long"])
        self.assertNotIn("code", self.pick(every=True))
        self.assertIn("ifeval", self.pick(every=True))

    def test_named_slow_suite_runs(self):
        self.assertEqual(self.pick(["code", "long"]), ["code", "long"])

    def test_full_runs_keep_everything(self):
        self.assertEqual(self.pick(quick=False), lbia.DEFAULT_SUITES)
        self.assertEqual(self.pick(every=True, quick=False), list(lbia.SUITES))


class TestcaseDownload(unittest.TestCase):
    REVISION = "abc123"

    def setUp(self):
        self.cache = tempfile.TemporaryDirectory()
        self.addCleanup(self.cache.cleanup)
        dataset = mock.Mock(DATASET_TESTCASES="org/cases", DATASET_TESTCASES_REVISION=self.REVISION)
        for patcher in (mock.patch.dict(sys.modules, {"inspect_evals": mock.Mock(),
                                                      "inspect_evals.livecodebench_pro": mock.Mock(),
                                                      "inspect_evals.livecodebench_pro.dataset": dataset}),
                        mock.patch.dict(os.environ, {"HF_HUB_CACHE": self.cache.name})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_counts_files_missing_from_the_cache(self):
        snapshot = pathlib.Path(self.cache.name, "datasets--org--cases", "snapshots", self.REVISION)
        snapshot.mkdir(parents=True)
        (snapshot / "1.zip").write_bytes(b"x")
        siblings = [{"rfilename": "1.zip", "size": 5}, {"rfilename": "2.zip", "size": 7},
                    {"rfilename": "3.zip", "size": 11}]
        with mock.patch.object(lbia, "get_json", return_value={"siblings": siblings}) as get_json:
            self.assertEqual(lbia.testcase_download(), ("org/cases", self.REVISION, 2, 18))
        self.assertIn(f"/revision/{self.REVISION}", get_json.call_args[0][0])

    def test_offline_is_unknown(self):
        with mock.patch.object(lbia, "get_json", side_effect=urllib.error.URLError("offline")):
            self.assertIsNone(lbia.testcase_download())

    def confirm(self, free=10**12, tty=False, answer="y"):
        stdin = mock.Mock(isatty=mock.Mock(return_value=tty))
        with mock.patch.object(lbia, "free_bytes", return_value=free), \
                mock.patch.object(lbia.sys, "stdin", stdin), \
                mock.patch("builtins.input", return_value=answer), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            return lbia.confirm_testcases(("org/cases", self.REVISION, 700, 15 * 10**9)), out.getvalue()

    def test_warns_and_goes_ahead_when_not_at_a_terminal(self):
        go, out = self.confirm()
        self.assertTrue(go)
        self.assertIn("15.0 GB", out)

    def test_asks_at_a_terminal(self):
        self.assertTrue(self.confirm(tty=True, answer="")[0])
        self.assertFalse(self.confirm(tty=True, answer="n")[0])

    def test_skips_when_the_disk_is_too_full(self):
        go, out = self.confirm(free=10 * 10**9)
        self.assertFalse(go)
        self.assertIn("10.0 GB free", out)


class Thinking(unittest.TestCase):
    OFF = {"chat_template_kwargs": {"enable_thinking": False}}

    def test_seen_when_on(self):
        with StubServer(["m"], thinks=True) as server:
            self.assertTrue(lbia.thinking_seen(server.url, "m", None))

    def test_not_seen_when_switched_off(self):
        with StubServer(["m"], thinks=True) as server:
            self.assertFalse(lbia.thinking_seen(server.url, "m", self.OFF))

    def test_seen_when_server_ignores_the_switch(self):
        with StubServer(["m"], thinks="always") as server:
            self.assertTrue(lbia.thinking_seen(server.url, "m", self.OFF))

    def test_unknown_without_server(self):
        with StubServer([]) as server:
            url = server.url
        self.assertIsNone(lbia.thinking_seen(url, "m", None))


class Completion(TempResults):
    def setUp(self):
        super().setUp()
        self.parser = lbia.build_parser()
        for name in ("alpha", "beta"):
            (pathlib.Path(self.tmp.name) / name).mkdir()

    def complete(self, *words):
        return lbia.complete(self.parser, list(words))

    def test_commands_and_options(self):
        self.assertEqual(self.complete(""), ["doctor", "run", "report", "view", "stop", "resume", "completion"])
        self.assertIn("--quick", self.complete("run", "--"))
        self.assertNotIn("--quick", self.complete("run", "--quick", "--"))

    def test_values(self):
        self.assertEqual(self.complete("run", "speed", ""), [s for s in lbia.SUITES if s != "speed"])
        self.assertEqual(self.complete("run", "--url", "http://x", ""), list(lbia.SUITES))
        self.assertEqual(self.complete("run", "--gguf", ""), [lbia.FILES_GGUF])
        self.assertEqual(self.complete("run", "--name", ""), [])
        self.assertEqual(self.complete("resume", ""), ["alpha", "beta"])
        self.assertEqual(self.complete("resume", "alpha", ""), [])
        self.assertEqual(self.complete("report", "alpha", ""), ["beta"])
        self.assertEqual(self.complete("completion", ""), ["bash", "zsh", "fish"])

    def test_stop_offers_running_runs_only(self):
        self.assertEqual(self.complete("stop", ""), [])
        with lbia.run_lock("beta"):
            self.assertEqual(self.complete("stop", ""), ["beta"])

    def shell(self, shell, script):
        """Run `script` in `shell` with an `lbia` command that uses this lbia.py and results."""
        if not shutil.which(shell):
            self.skipTest(f"{shell} is not installed")
        bindir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, bindir)
        wrapper = pathlib.Path(bindir) / "lbia"
        wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(lbia.__file__)} "$@"\n')
        wrapper.chmod(0o755)
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", LBIA_RESULTS=self.tmp.name)
        result = subprocess.run([shell, "-c", script], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.split()

    def test_bash_script(self):
        script = '''eval "$(lbia completion bash)"
            COMP_WORDS=(lbia resume ""); COMP_CWORD=2; _lbia; printf '%s\\n' "${COMPREPLY[@]}"'''
        self.assertEqual(self.shell("bash", script), ["alpha", "beta"])

    def test_zsh_script(self):
        script = '''compdef() { :; }
            compadd() { [[ $1 == -a ]] && print -l -- ${(P)2}; }
            eval "$(lbia completion zsh)"
            words=(lbia resume ""); CURRENT=3; _lbia'''
        self.assertEqual(self.shell("zsh", script), ["alpha", "beta"])

    def test_fish_script(self):
        script = 'lbia completion fish | source; complete -C "lbia resume "'
        self.assertEqual(self.shell("fish", script), ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
