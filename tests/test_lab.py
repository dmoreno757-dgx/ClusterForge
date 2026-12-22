"""Run with python3 -B -m unittest discover -s tests -v. No cluster required."""
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant import desk
import monitor

class DiagnosticTests(unittest.TestCase):
    def test_queue(self):
        q = monitor.queue("PENDING|Resources\nPENDING|Priority\nRUNNING|None")
        self.assertEqual(q["states"]["PENDING"], 2)
        self.assertEqual(q["pending_reasons"]["Resources"], 1)
        self.assertIsNone(monitor.queue(None))
        self.assertEqual(monitor.queue("")["states"], {})

    def test_untrusted_text_dropped(self):
        private = "sensitive stuff"
        self.assertNotIn(private, json.dumps(monitor.queue("PENDING|" + private)))
        self.assertNotIn(private, json.dumps(monitor.worker("idle|gpu:" + private)))
        self.assertNotIn(private, json.dumps(monitor.pods(json.dumps({"items":[
            {"metadata":{"name":private}, "status":{"containerStatuses":[
                {"state":{"waiting":{"reason":private}}}]}}]}))))

    def test_worker_and_gpu(self):
        self.assertEqual(monitor.gpu("12288, 9278, 6, 42")["free_MiB"], 9278)
        self.assertIsNone(monitor.gpu("N/A, 7, 0, 0"))
        self.assertTrue(monitor.worker("idle|gpu:1")["advertises_gpu"])
        self.assertFalse(monitor.worker("down*|(null)")["responding"])

    def test_diagnosis(self):
        s = {"worker": monitor.worker("drained|gpu:1"), "jobs": monitor.queue("PENDING|Resources"),
             "gpu": monitor.gpu("12000, 700, 99, 60"), "namespaces": {}}
        result = " ".join(monitor.triage(s))
        for word in ["sinfo", "VRAM", "waiting"]:
            self.assertIn(word, result)

    def test_gpu_allocation(self):
        self.assertEqual(monitor.allocation("NodeName=x AllocTRES=cpu=1,gres/gpu=1,mem=1G Other=x"), 1)
        self.assertEqual(monitor.allocation("NodeName=x AllocTRES=cpu=8,mem=400M"), 0)
        self.assertEqual(monitor.allocation("NodeName=x AllocTRES= Other=y"), 0)
        self.assertIsNone(monitor.allocation(None))
        self.assertIsNone(monitor.allocation("NodeName=x CfgTRES=gres/gpu=1"))

    def test_ops_schema(self):
        review = desk.render_review('{"observed":"A","interpretation":"B","unknown":"C"}')
        self.assertEqual(review.splitlines(),["Observed  A","Interpretation  B","Unknown  C"])

    def test_missing_data(self):
        with mock.patch.object(monitor, "read", return_value=None):
            d = monitor.collect()
        self.assertIsNone(d["jobs"])
        self.assertIn("Queue data unavailable", " ".join(d["checks"]))

class WebTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = desk.STATE
        desk.STATE = Path(tmp.name)
        self.addCleanup(setattr, desk, "STATE", old)
        self.server = desk.ThreadingHTTPServer(("127.0.0.1", 0), desk.Desk)
        self.server.key = "test"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, body=None, key="test", host="127.0.0.1:8787", origin="http://127.0.0.1:8787"):
        c = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        headers = {"Authorization": "Bearer "+key, "Content-Type": "application/json", "Host":host, "Origin":origin}
        c.request("GET" if body is None else "POST", path, body, headers)
        r = c.getresponse()
        result = r.status, r.read()
        c.close()
        return result

    def test_access(self):
        self.assertEqual(self.request("/")[0], 200)
        self.assertEqual(self.request("/status", key="wrong")[0], 403)
        self.assertEqual(self.request("/status", origin="https://example.org")[0], 403)
        self.assertEqual(self.request("/status", host="invalid")[0], 403)
        self.assertEqual(self.request("/exec", "{}")[0], 404)
        self.assertEqual(self.request("/ask", "{}")[0], 400)

    def test_fresh_only(self):
        desk.ingest(json.dumps({"time":int(time.time())-200, "example":"expired"}))
        raw = self.request("/status")[1]
        self.assertNotIn(b"expired", raw)
        self.assertFalse(json.loads(raw)["fresh"])
        desk.ingest(json.dumps({"time":int(time.time())}))
        self.assertTrue(json.loads(self.request("/status")[1])["fresh"])

    def test_ask(self):
        with mock.patch.object(desk,"answer",return_value="gpu:1") as f:
            status, raw = self.request("/ask",json.dumps({"question":"Where?", "command":"ignored"}))
            f.assert_called_once_with("Where?")
        self.assertEqual(status,200)
        self.assertEqual(json.loads(raw)["answer"],"gpu:1")

    def test_ollama_payload(self):
        with mock.patch.object(desk.LOCAL, "open") as send:
            send.return_value.__enter__.return_value.read.return_value = b'{"message":{"content":"ok"}}'
            self.assertEqual(desk.answer("help"), "ok")
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
            body = json.loads(req.data)
            self.assertEqual(body["options"]["num_gpu"],0)
            self.assertNotIn("tools",body)
            self.assertEqual(body["messages"][-1]["role"],"user")
