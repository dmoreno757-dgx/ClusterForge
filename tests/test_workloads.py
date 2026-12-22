"""Offline checks of rendered jobs, metric semantics and the loopback endpoint."""
import http.client
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import metrics
import monitor
from examples import workload


class Training(unittest.TestCase):
    def test_same_code_on_both_schedulers(self):
        script = workload.slurm(60)
        subprocess.run(["bash", "-n"], input=script, check=True, text=True)
        self.assertIn("#SBATCH --gres=gpu:1", script)
        job = workload.runai(60, "runai-demo")
        self.assertEqual(job["metadata"]["namespace"], "runai-demo")
        spec = job["spec"]["template"]["spec"]
        self.assertEqual(spec["schedulerName"], "runai-scheduler")
        self.assertFalse(spec["automountServiceAccountToken"])
        container = spec["containers"][0]
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], 1)
        code = container["command"][2]
        compile(code, "train.py", "exec")
        self.assertIn(code, script)
        self.assertIn(container["image"].replace("docker.io/", "docker.io#"), script)

    def test_reject_bad_workloads(self):
        for args in (["runai"], ["runai", "--namespace", "bad/path"],
                     ["slurm", "--model", "remote:cloud"], ["slurm", "--model", "bad;tag"],
                     ["slurm", "--model", "--seconds", "2"], ["slurm", "--prompt", "unused"],
                     ["slurm", "--model", "--prompt", "one\ntwo"],
                     ["slurm", "--seconds", "0"], ["slurm", "--seconds", "601"]):
            result = subprocess.run([str(ROOT / "lab"), "workload", *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")

    def test_model_renderers(self):
        prompt = "What's a GPU? $(echo test) \"quote\""
        model = workload.DEFAULT_MODEL
        script = workload.slurm(60, model, prompt)
        subprocess.run(["bash", "-n"], input=script, check=True, text=True)
        command = next(line for line in script.splitlines() if line.startswith("srun "))
        self.assertEqual(shlex.split(command.split(" <<")[0])[-2:], [model, prompt])
        job = workload.runai(60, "runai-lab", model, prompt)
        pod = job["spec"]["template"]["spec"]
        self.assertEqual(pod["schedulerName"], "runai-scheduler")
        self.assertFalse(pod["automountServiceAccountToken"])
        container = pod["containers"][0]
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], 1)
        self.assertEqual(container["command"][-2:], [model, prompt])
        self.assertIn(container["command"][2], script)
        self.assertEqual(container["image"], workload.OLLAMA)
        self.assertNotIn("ports", container)

    def test_gpu_placement_required(self):
        fake = """
ollama() {
    case "$1" in
        serve) exec sleep 10 ;;
        list|pull) return 0 ;;
        run) cat ;;
        ps) echo "qwen3 abc 3 GB $PLACEMENT 5 minutes" ;;
        *) exit 2 ;;
    esac
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            for placement in ("100% GPU", "100% CPU", "20%/80% CPU/GPU"):
                result = subprocess.run(["sh", "-s", "--", workload.DEFAULT_MODEL, "Test prompt"],
                                        input=fake + workload.INFER, text=True, timeout=4,
                                        env=dict(os.environ, TMPDIR=tmp, PLACEMENT=placement),
                                        capture_output=True)
                self.assertIn("Test prompt", result.stdout)
                self.assertEqual(result.returncode == 0, placement == "100% GPU", result.stderr)
                self.assertEqual("PASS" in result.stdout, placement == "100% GPU")


class Exporter(unittest.TestCase):
    def setUp(self):
        self.data = {"time": int(time.time()), "worker": None, "slurm_gpus_allocated": 1,
                     "jobs": monitor.queue("PENDING|Resources"), "gpu": monitor.gpu("12288, 1024, 8, 42.25")}

    def test_absent_is_not_zero(self):
        sample = metrics.render(self.data).decode()
        self.assertIn("clusterforge_gpu_free_bytes 1073741824", sample)
        self.assertIn("clusterforge_jobs_running 0", sample)
        self.assertIn("clusterforge_jobs_pending 1", sample)
        self.assertNotIn("worker_responding", sample)
        self.assertNotIn("failed_jobs", sample)
        self.assertNotIn("jobs_pending", metrics.render(dict(self.data, jobs=None)).decode())

    def test_dashboard_queries(self):
        dashboard = json.loads((ROOT / "observability/dashboard.json").read_text())
        self.data["worker"] = monitor.worker("idle|gpu:1")
        output = metrics.render(self.data, 0).decode()
        for panel in dashboard["panels"]:
            for query in panel["targets"]:
                name = query["expr"].split("{")[0]
                if name != "up":
                    self.assertIn("# TYPE " + name + " gauge", output)

    def test_accounting(self):
        with patch.object(monitor, "read", side_effect=[None, "", "COMPLETED\nFAILED\nTIMEOUT\nRUNNING"]):
            self.assertIsNone(metrics.failed_jobs())
            self.assertEqual(metrics.failed_jobs(), 0)
            self.assertEqual(metrics.failed_jobs(), 2)

    def test_cached_endpoint(self):
        self.assertEqual(metrics.ADDRESS[0], "127.0.0.1")
        with metrics.HTTPServer((metrics.ADDRESS[0], 0), metrics.Metrics) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            try:
                for path, age, expected in [("/metrics", 101, 503), ("/metrics", 0, 200), ("/", 0, 404)]:
                    server.cached = (time.time() - age, metrics.render(self.data))
                    conn = http.client.HTTPConnection(*server.server_address, timeout=3)
                    conn.request("GET", path)
                    response = conn.getresponse()
                    self.assertEqual(response.status, expected)
                    if expected == 200:
                        self.assertIn(b"clusterforge_jobs_pending 1", response.read())
                    conn.close()
            finally:
                server.shutdown()
                thread.join()
