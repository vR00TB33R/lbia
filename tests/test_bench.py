"""Unit tests for bench.py. Standard library only, no model server or GPU needed:

    python3 -m unittest discover -s tests -v
"""

import contextlib
import http.server
import io
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bench  # noqa: E402


class StubServer:
    """A tiny OpenAI-compatible server that lists `models` and answers chat requests."""

    def __init__(self, models):
        outer = self
        self.models = models

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    self.reply({"data": [{"id": m} for m in outer.models]})
                else:
                    self.send_error(404)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.reply({"choices": [{"message": {"content": "Hi"}}]})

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
    """Point bench at an empty results/ folder for each test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(bench, "RESULTS", pathlib.Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)


class Helpers(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(bench.slug("unsloth/Qwen3-8B-GGUF:Q4_K_M"), "unsloth-qwen3-8b-gguf-q4_k_m")
        self.assertEqual(bench.slug("///"), "model")
        self.assertEqual(len(bench.slug("x" * 200)), 80)

    def test_server_root(self):
        for url in ("http://h:1/v1", "http://h:1/v1/", "http://h:1", "http://h:1/"):
            self.assertEqual(bench.server_root(url), "http://h:1")

    def test_shown_masks_api_key(self):
        line = bench.shown(["llama-benchy", "--api-key", "secret", "--model", "a b"])
        self.assertNotIn("secret", line)
        self.assertEqual(line, "llama-benchy --api-key '***' --model 'a b'")

    def test_run_name(self):
        s = {"name": None, "hf": "org/Repo-GGUF:Q4_K_M", "gguf": None, "quick": True}
        self.assertEqual(bench.run_name(s, None), "org-repo-gguf-q4_k_m-quick")
        s = {"name": None, "hf": None, "gguf": "/m/My.Model.gguf", "quick": False}
        self.assertEqual(bench.run_name(s, None), "my.model")
        s = {"name": "mine", "hf": None, "gguf": None, "quick": True}
        self.assertEqual(bench.run_name(s, "x"), "mine")

    def test_tokenizer_guess_from_model_path(self):
        path = "/home/u/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/abc/f.gguf"
        with mock.patch.object(bench, "hf_tokenizer_repo", side_effect=lambda repo: repo) as lookup:
            self.assertEqual(bench.guess_tokenizer("chat", model_path=path), "unsloth/gemma-4-26B-A4B-it-GGUF")
        lookup.assert_called_once_with("unsloth/gemma-4-26B-A4B-it-GGUF")

    def test_tokenizer_fallback(self):
        with mock.patch.object(bench, "hf_tokenizer_repo", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.guess_tokenizer("qwen3:8b"), bench.FALLBACK_TOKENIZER)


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
        self.assertEqual(bench.speed_summary(path), {
            "gen": 70.0, "gen_deep": 60.0, "deep": 4096, "prompt": 1500.0, "prompt_deep": 1200.0})

    def test_missing_or_empty(self):
        self.assertIsNone(bench.speed_summary(pathlib.Path(self.tmp.name) / "nope.json"))
        self.assertIsNone(bench.speed_summary(self.write([])))


class RunLock(TempResults):
    def test_lock_marks_running_and_cleans_up(self):
        self.assertIsNone(bench.running_pid("m"))
        with bench.run_lock("m"):
            self.assertEqual(bench.running_pid("m"), os.getpid())
            with self.assertRaises(SystemExit):
                with bench.run_lock("m"):
                    pass
        self.assertIsNone(bench.running_pid("m"))
        self.assertFalse(bench.pid_file("m").exists())

    def test_stale_pid_file_is_not_running(self):
        # Left by a crash or reboot: the pid belongs to a live process (this one) but
        # nobody holds the lock, so nothing may be signalled.
        bench.pid_file("m").parent.mkdir(parents=True)
        bench.pid_file("m").write_text(str(os.getpid()))
        self.assertIsNone(bench.running_pid("m"))
        with mock.patch.object(bench.os, "kill") as kill, contextlib.redirect_stdout(io.StringIO()):
            bench.stop([])
            bench.stop(["m"])
        kill.assert_not_called()

    def test_lock_does_not_wipe_a_running_pid(self):
        with bench.run_lock("m"):
            with self.assertRaises(SystemExit):
                with bench.run_lock("m"):
                    pass
            self.assertEqual(bench.pid_file("m").read_text(), str(os.getpid()))


class CheckFolder(TempResults):
    def save(self, **target):
        folder = pathlib.Path(self.tmp.name) / "chat"
        folder.mkdir()
        (folder / "target.json").write_text(json.dumps(target))

    def test_new_folder_is_fine(self):
        bench.check_folder("chat", {"source": "x", "model": "chat"})

    def test_same_model_is_fine(self):
        self.save(source="http://h:1/v1", model="chat", model_path="/a/snap1/m.gguf")
        bench.check_folder("chat", {"source": "http://h:1/v1", "model": "chat", "model_path": "/a/snap2/m.gguf"})

    def test_other_model_behind_same_alias_is_refused(self):
        self.save(source="http://h:1/v1", model="chat", model_path="/a/old.gguf")
        with self.assertRaises(SystemExit):
            bench.check_folder("chat", {"source": "http://h:1/v1", "model": "chat", "model_path": "/a/new.gguf"})

    def test_other_source_is_refused(self):
        self.save(source="org/A-GGUF:Q4", model="bench")
        with self.assertRaises(SystemExit):
            bench.check_folder("chat", {"source": "org/B-GGUF:Q4"})


class PickModel(unittest.TestCase):
    def test_single_model(self):
        with StubServer(["only"]) as server:
            self.assertEqual(bench.pick_model(server.url, None, None), "only")

    def test_several_models_need_choice(self):
        with StubServer(["a", "embed"]) as server:
            with self.assertRaises(SystemExit) as error:
                bench.pick_model(server.url, None, None)
            self.assertIn("--model", str(error.exception.code))
            self.assertEqual(bench.pick_model(server.url, "embed", None), "embed")

    def test_resume_refuses_missing_model(self):
        with StubServer(["new"]) as server:
            with self.assertRaises(SystemExit):
                bench.pick_model(server.url, "old", None, resume=True)

    def test_no_server(self):
        with StubServer([]) as server:
            url = server.url
        with self.assertRaises(SystemExit):
            bench.pick_model(url, None, None)

    def test_chat_check(self):
        with StubServer(["m"]) as server:
            self.assertIsNone(bench.chat_check(server.url, "m"))


class SuiteDone(TempResults):
    def test_speed_and_logs(self):
        out = pathlib.Path(self.tmp.name)
        self.assertFalse(bench.suite_done("speed", out, {}))
        (out / "speed.json").write_text("{}")
        self.assertTrue(bench.suite_done("speed", out, {}))

        def log(status):
            return (None, mock.Mock(status=status))

        self.assertFalse(bench.suite_done("code", out, {}))
        self.assertFalse(bench.suite_done("code", out, {"code": log("cancelled")}))
        self.assertTrue(bench.suite_done("code", out, {"code": log("success")}))


class LlamaServerCleanup(TempResults):
    def test_server_is_stopped_when_startup_fails(self):
        """A failed or interrupted start must not leave llama.cpp running."""
        fake = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(600)'"
        log = pathlib.Path(self.tmp.name) / "server.log"
        with mock.patch.dict(os.environ, {"LLAMA_SERVER": fake}), \
                mock.patch.dict(bench.STOP, {"requested": True}), \
                contextlib.redirect_stdout(io.StringIO()):
            server = bench.LlamaServer("org/M-GGUF:Q4", 4096, 2, [], log)
            self.assertIn("-np", server.command)
            self.assertEqual(server.command[server.command.index("-np") - 1], "8192")
            with self.assertRaises(SystemExit):
                with server:
                    self.fail("the benchmark must not start")
        self.assertIsNotNone(server.process.poll(), "llama.cpp process left running")
        self.assertTrue(server.log.closed)

    def test_llama_server_env_is_shell_quoted(self):
        with mock.patch.dict(os.environ, {"LLAMA_SERVER": "'/my path/llama' serve"}):
            self.assertEqual(bench.llama_server_command(), ["/my path/llama", "serve"])


class Cli(unittest.TestCase):
    def run_bench(self, *args):
        return subprocess.run([sys.executable, str(pathlib.Path(bench.__file__)), *args],
                              capture_output=True, text=True)

    def test_model_needs_url(self):
        result = self.run_bench("run", "--hf", "org/M-GGUF:Q4", "--model", "x")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--model works with --url only", result.stderr)


if __name__ == "__main__":
    unittest.main()
