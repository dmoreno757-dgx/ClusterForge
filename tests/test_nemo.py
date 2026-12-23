"""Exercise the optional GPU model and sandbox locally, without Docker or a GPU."""
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant import inference_bridge as bridge, nemo, vllm


class Job(unittest.TestCase):
    def test_enrolled_cluster_and_pyxis_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "omarchy-hpc"
            state.mkdir()
            (state / "config").write_text("fixture")
            (state / "cluster-id").write_text("this-lab\n")
            kubectl = Path(tmp) / "kubectl"
            kubectl.write_text("""#!/bin/bash
case "$*" in
  *"config view"*) echo https://127.0.0.1:6443 ;;
  *"get namespace kube-system"*) echo "$CLUSTER_ID" ;;
  *"get pod slurm-worker-gpu-0"*) echo ghcr.io/slinkyproject/"$WORKER":test ;;
  *"slurm-controller-0 -c slurmctld -- sbatch") cat ;;
  *"port-forward --address 127.0.0.1 pod/slurm-worker-gpu-0 18000:18000") echo loopback ;;
  *) exit 42 ;;
esac
""")
            kubectl.chmod(0o700)
            env = dict(os.environ, XDG_STATE_HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"],
                       CLUSTER_ID="other", WORKER="slurmd")
            env.pop("LAB_KUBECONFIG", None)

            def invoke(action):
                return subprocess.run([str(ROOT / "lab"), "vllm", action], env=env, timeout=10,
                                      text=True, capture_output=True)

            self.assertIn("identity changed", invoke("connect").stderr)
            env["CLUSTER_ID"] = "this-lab"
            self.assertIn("Pyxis", invoke("start").stderr)
            env["WORKER"] = "slurmd-pyxis"
            job = invoke("start").stdout
            self.assertEqual(job, (ROOT / "examples/vllm.sbatch").read_text())
            for arg in ("#SBATCH --gres=gpu:1", "--served-model-name " + vllm.MODEL,
                        f"--host {vllm.HOST} --port {vllm.PORT}", "--time=01:30:00"):
                self.assertIn(arg, job)
            self.assertEqual(invoke("connect").stdout, "loopback\n")

    def test_model_check_requires_correct_alias(self):
        with patch.object(vllm.desk.LOCAL, "open") as send:
            read = send.return_value.__enter__.return_value.read
            read.return_value = b'{"data":[{"id":"other"}]}'
            with self.assertRaisesRegex(ValueError, "Expected"):
                vllm.check()
            read.return_value = b'{"data":[{"id":"clusterforge-qwen"}]}'
            vllm.check()
            self.assertEqual(send.call_args.args[0], vllm.URL + "/models")


class Deployment(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name, path in (("ROOT", self.root), ("CONFIG", self.root / "deployment.yaml"),
                           ("STATE", self.root / "state"), ("RESULT", self.root / "apply.json")):
            item = patch.object(nemo, name, path)
            item.start()
            self.addCleanup(item.stop)

    def test_config_offline(self):
        env = dict(os.environ, XDG_STATE_HOME=str(self.root))
        command = [str(ROOT / "lab"), "nemo", "config"]
        first = subprocess.check_output(command, text=True, env=env)
        self.assertEqual(first, subprocess.check_output(command, text=True, env=env))
        self.assertIn("tier: isolated", first)
        self.assertIn("model: " + vllm.MODEL, first)
        self.assertIn(f"endpoint: http://{bridge.NETWORK[1]}:18001/v1", first)
        self.assertNotIn("mounts:", first)
        self.assertFalse((self.root / "omarchy-hpc/nemoclaw/key").exists())

    def test_checksum_before_extraction(self):
        def fake(args, **kwargs):
            if args[0] == "curl":
                Path(args[args.index("-o") + 1]).write_bytes(b"wrong archive")
            self.assertNotIn(args[0], ("tar", "nemoclaw"))

        with patch.object(nemo, "BIN", self.root / "missing"), \
                patch.object(subprocess, "run", side_effect=fake), \
                self.assertRaisesRegex(ValueError, "checksum mismatch"):
            nemo.install()

    def test_review_and_invoke(self):
        applied = {"outcome": "succeeded", "agents": {"assistant": {"agent": "main", "runtimeId": "rt"}}}
        reply = {"status": "succeeded", "result": {"status": "succeeded", "output": {"response": "hi\x07"}}}
        with patch.object(subprocess, "run") as run, patch.object(vllm, "check") as ready, \
                patch.object(bridge, "serve") as serve, redirect_stdout(io.StringIO()) as output:
            with redirect_stderr(io.StringIO()):
                nemo.deployment("plan")
            key = run.call_args.kwargs["env"]["FORGE_INFERENCE_KEY"]
            self.assertNotIn(key, nemo.CONFIG.read_text())
            self.assertEqual((self.root / "key").stat().st_mode & 0o777, 0o600)
            run.return_value.stdout = json.dumps(applied)
            nemo.deployment("apply")
            self.assertEqual(run.call_args.kwargs["env"]["FORGE_INFERENCE_KEY"], key)
            run.return_value.stdout = json.dumps(reply)
            nemo.ask("private question")
            ready.assert_called_once()
            serve.assert_called_once_with(key)
            args = run.call_args.args[0]
            self.assertIn("fabric-agent-ctl", args)
            self.assertEqual(args[-6:], ["--agent", "main", "--runtime-id", "rt", "--input", "-"])
            self.assertNotIn("private question", args)
            self.assertNotIn("FORGE_INFERENCE_KEY", run.call_args.kwargs["env"])
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), "private question")
            self.assertTrue(output.getvalue().endswith("hi\n"))
            reply["result"]["status"] = "failed"
            run.return_value.stdout = json.dumps(reply)
            with self.assertRaisesRegex(ValueError, "invocation failed"):
                nemo.ask("hello")
            nemo.CONFIG.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed deployment"):
                nemo.deployment("apply")


class Relay(unittest.TestCase):
    def test_local_request_filter_and_stream(self):
        received = []

        class FakeModel(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, self.headers, self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: hello\n\ndata: [DONE]\n\n")

            def log_message(self, *args):
                pass

        self.assertFalse(bridge.Bridge.verify_request(None, None, ("203.0.113.2", 0)))
        with ThreadingHTTPServer(("127.0.0.1", 0), FakeModel) as upstream:
            worker = threading.Thread(target=upstream.serve_forever, daemon=True)
            worker.start()
            try:
                with patch.object(bridge, "NETWORK", ipaddress.ip_network("127.0.0.0/8")), \
                        patch.object(bridge, "ADDRESS", ("127.0.0.1", 0)), \
                        patch.object(vllm, "PORT", upstream.server_port), bridge.serve("test") as address:

                    def request(path="/v1/chat/completions", key="test", model=vllm.MODEL):
                        conn = HTTPConnection(*address, timeout=3)
                        try:
                            conn.request("POST", path, json.dumps({"model": model, "stream": True}),
                                         {"Authorization": "Bearer " + key, "Cookie": "private"})
                            with conn.getresponse() as response:
                                return response.status, response.read()
                        finally:
                            conn.close()

                    self.assertEqual(request(key="wrong")[0], 401)
                    self.assertEqual(request("/invocations")[0], 404)
                    self.assertEqual(request("/v1/../invocations")[0], 404)
                    self.assertEqual(request(model="other")[0], 400)
                    self.assertEqual(request(), (200, b"data: hello\n\ndata: [DONE]\n\n"))
                    self.assertEqual(len(received), 1)
                    path, headers, body = received[0]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertNotIn("Authorization", headers)
                    self.assertNotIn("Cookie", headers)
                    self.assertEqual(json.loads(body)["model"], vllm.MODEL)
                with self.assertRaises(OSError):
                    request()
            finally:
                upstream.shutdown()
                worker.join()
