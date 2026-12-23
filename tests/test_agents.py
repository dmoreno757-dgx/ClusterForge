"""Offline tests of the CLI, prompts, privacy boundaries and conditional readers."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant import agents, cli, desk
import monitor


class Profiles(unittest.TestCase):
    def test_builtin_profiles(self):
        for name in ("batch", "lab", "queue", "gpu", "pods"):
            self.assertIn("read", agents.load(name))

    def test_user_profile(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(agents, "USER_DIR", Path(tmp)):
            agents.create("my-helper", "queue")
            self.assertEqual(agents.load("my-helper"), agents.load("queue"))
            with self.assertRaises(FileExistsError):
                agents.create("my-helper", "queue")
            for bad in ("queue", "../other", "wrong/name", "X", "foo.json", "-command"):
                with self.assertRaises(ValueError):
                    agents.create(bad, "queue")

    def test_no_arbitrary_tools(self):
        for invalid in ({"read": ["shell"]}, {"command": "run"}, {"read": ["gpu", "gpu"]},
                        {"read": ["gpu"], "when_pending": ["jobs"]}, {"read": "gpu"},
                        {"read": ["jobs"], "when_pending": ["jobs"]}, {"instructions": ""}):
            with self.assertRaises(ValueError):
                agents.validate({**agents.load("batch"), **invalid})

    def test_only_follow_up_when_pending(self):
        profile = agents.load("queue")
        for raw, waiting in [(None, False), ("", False), ("PENDING|Resources", True)]:
            readers = {key: Mock() for key in monitor.READERS}
            readers["jobs"].return_value = monitor.queue(raw)
            used = []
            with patch.object(monitor, "READERS", readers):
                agents.observe(profile, "live", used)
            self.assertEqual(used, ["jobs"] + (profile["when_pending"] if waiting else []))
            for key, reader in readers.items():
                self.assertEqual(reader.call_count, int(key in used))

    def test_stale_and_missing(self):
        with patch.dict(monitor.READERS, {"namespaces": lambda: "expired data"}), \
                patch.object(agents.time, "time", side_effect=[0, 101]):
            self.assertEqual(agents.observe(agents.load("pods"), "live", []), {"source": "expired"})
        self.assertEqual(agents.observe(agents.load("batch"), "live", []), {"source": "none"})
        self.assertEqual(agents.observe(agents.load("lab"), "none", []), {"source": "none"})

    def test_fractional_sensor(self):
        self.assertEqual(monitor.gpu("12288, 11040, 2, 41.25")["temperature_C"], 41.25)
        self.assertIsNone(monitor.gpu("12288, 11040, 2, 1.0e999"))


class Terminal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.args = argparse.Namespace(agent="queue", backend="desk", context="demo",
                                       preview=False, langsmith=False, model=None)
        self.profile = agents.load("queue")
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        for cm in (contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr),
                   patch.object(cli, "STATE", self.state)):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)

    def test_shell_entrypoint_offline(self):
        env = dict(os.environ, XDG_STATE_HOME=str(self.state), XDG_CONFIG_HOME=str(self.state))
        for args in (["agents", "new", "my-agent", "--from", "queue"],
                     ["ask", "--agent", "my-agent", "--context", "demo", "--preview"]):
            result = subprocess.run([str(cli.LAB), *args], text=True, env=env, cwd=self.state,
                                    capture_output=True, check=True, timeout=10)
        self.assertEqual(json.loads(result.stdout)["evidence"]["jobs"]["states"]["PENDING"], 1)
        self.assertTrue((self.state / "omarchy-hpc/agent-audit.jsonl").is_file())

    def test_messages_travel_via_stdin_and_no_shared_snapshot(self):
        question = "private question with $()"
        with patch.object(cli.subprocess, "run") as run, patch.object(cli, "trace") as export:
            run.return_value.stdout = "\x1b[1mprivate answer"
            cli.turn(self.args, self.profile, [], question)
            self.assertEqual(run.call_args.args[0], monitor.DESK + ["ask"])
            messages = json.loads(run.call_args.kwargs["input"])
            self.assertEqual(messages[-1]["content"], question)
            self.assertNotIn("namespaces", messages[0]["content"])
            export.assert_not_called()
        raw = (self.state / "agent-audit.jsonl").read_text()
        self.assertNotIn("private", raw)
        self.assertNotIn("11040", raw)
        self.assertEqual(json.loads(raw)["status"], "ok")
        self.assertNotIn("\x1b", self.stdout.getvalue())

    def test_interactive_history_and_clear(self):
        with patch.object(sys, "argv", ["cli", "llm", "--backend", "ollama"]), \
                patch("builtins.input", side_effect=["1", "2", "3", "4", "/clear", "5", "/exit"]), \
                patch.object(cli, "complete", return_value="ok") as complete, \
                patch.object(cli.subprocess, "run") as run:
            cli.main()
            run.assert_not_called()
        self.assertEqual([len(c.args[1]) for c in complete.call_args_list], [2, 4, 6, 6, 2])

    def test_no_control_fields_inside_chat(self):
        messages = cli.messages_for(self.profile, {"source": "none"}, [], "test")
        with patch.object(desk, "infer", return_value="ok") as infer:
            self.assertEqual(desk.cli_request(json.dumps(messages)), "ok")
            infer.assert_called_once_with(messages)
        for bad in ([], messages[::-1], [messages[0], {**messages[1], "tools": []}]):
            with self.assertRaises(ValueError):
                desk.cli_request(json.dumps(bad))

    def test_switchyard_loopback_only(self):
        self.args.backend = "switchyard"
        self.args.model = "quick"
        with patch.object(desk.LOCAL, "open") as send:
            send.return_value.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
            self.assertEqual(cli.complete(self.args, []), "ok")
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:4000/v1/chat/completions")
            self.assertEqual(json.loads(req.data)["model"], "quick")
        self.assertIsNone(desk.NoRedirect().redirect_request("https://elsewhere.invalid"))

    def test_vllm_chat_defaults_and_audit(self):
        with patch.object(sys, "argv", ["cli", "ask", "--backend", "vllm", "private question"]), \
                patch.object(desk.LOCAL, "open") as send, patch.object(cli.subprocess, "run") as run:
            send.return_value.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
            cli.main()
            run.assert_not_called()
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:18000/v1/chat/completions")
            self.assertEqual(json.loads(request.data)["model"], "clusterforge-qwen")
        record = (self.state / "agent-audit.jsonl").read_text()
        self.assertNotIn("private question", record)
        self.assertEqual(json.loads(record)["backend"], "vllm")
        self.assertEqual(json.loads(record)["context"], "none")

    def test_stdin_to_host_ollama(self):
        with patch.object(sys, "argv", ["cli", "ask", "--backend", "ollama", "--model", "local", "-"]), \
                patch.object(sys, "stdin", io.StringIO("Explain GRES\n")), \
                patch.object(desk.LOCAL, "open") as send, patch.object(cli.subprocess, "run") as run:
            send.return_value.__enter__.return_value.read.return_value = b'{"message":{"content":"ok"}}'
            cli.main()
        run.assert_not_called()
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "local")
        self.assertEqual(payload["messages"][-1]["content"], "Explain GRES")
        self.assertEqual(self.stdout.getvalue(), "ok\n")
        self.assertEqual(self.stderr.getvalue(), "")

    def test_cluster_check_failure_stops_live_readers(self):
        with patch.object(sys, "argv", ["cli", "ask", "--context", "live", "Help"]), \
                patch.object(cli.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "check")), \
                patch.object(agents, "observe") as observe:
            with self.assertRaisesRegex(ValueError, "enrolled"):
                cli.main()
            observe.assert_not_called()

    def test_langsmith_minimal_failure_trace(self):
        self.args.langsmith = True
        module = Mock()
        with patch.dict(sys.modules, {"langsmith": module}), \
                patch.object(cli, "complete", side_effect=OSError("private exception")):
            with self.assertRaisesRegex(ValueError, "Inference failed"):
                cli.turn(self.args, self.profile, [], "private question")
        sent = module.Client.return_value.create_run.call_args.kwargs
        self.assertEqual(sent["outputs"], {"status": "failed"})
        self.assertNotIn("private", str(sent))
        self.assertEqual(set(sent["inputs"]), {"backend", "readers", "context"})
        self.assertEqual(sent["id"], json.loads((self.state / "agent-audit.jsonl").read_text())["id"])
