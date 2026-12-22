"""Expose a cached, aggregate lab sample to local Prometheus."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

import monitor

ADDRESS = ("127.0.0.1", 9789)

def failed_jobs():
    raw = monitor.read(monitor.SL + ["sacct", "-nXP", "--starttime=now-1hour", "--format=State"])
    if raw is None:
        return None
    failures = {"FAILED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL"}
    return sum(state.strip().rstrip("+") in failures for state in raw.splitlines())

def render(snapshot, failures=None):
    values = {"sample_timestamp_seconds": snapshot["time"],
              "slurm_gpus_allocated": snapshot["slurm_gpus_allocated"],
              "failed_jobs_last_hour": failures}
    jobs = snapshot["jobs"]
    if jobs is not None:
        for state in ("PENDING", "RUNNING"):
            values["jobs_" + state.lower()] = jobs["states"].get(state, 0)
    gpu = snapshot["gpu"]
    if gpu:
        values.update(gpu_utilization_percent=gpu["utilization_pct"],
                      gpu_free_bytes=gpu["free_MiB"] * 1024**2,
                      gpu_temperature_celsius=gpu["temperature_C"])
    if snapshot["worker"]:
        values["worker_responding"] = int(snapshot["worker"]["responding"])
    lines = []
    for name, value in values.items():
        if value is not None:
            lines.extend([f"# TYPE clusterforge_{name} gauge", f"clusterforge_{name} {value}"])
    return ("\n".join(lines) + "\n").encode("ascii")

def sample(server, accounting):
    while True:
        snapshot = monitor.collect()
        failures = failed_jobs() if accounting else None
        server.cached = (snapshot["time"], render(snapshot, failures))
        time.sleep(15)

class Metrics(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/metrics":
            return self.send_error(404)
        timestamp, body = self.server.cached
        if not 0 <= time.time() - timestamp <= 100:
            return self.send_error(503, "Waiting for a current sample")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def main():
    parser = argparse.ArgumentParser(prog="./lab metrics")
    parser.add_argument("--accounting", action="store_true", help="also sample sacct when SlurmDBD is enabled")
    args = parser.parse_args()
    with HTTPServer(ADDRESS, Metrics) as server:
        server.cached = (0, b"")
        threading.Thread(target=sample, args=(server, args.accounting), daemon=True).start()
        print("Serving http://127.0.0.1:9789/metrics · Ctrl+C to stop", flush=True)
        server.serve_forever()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
