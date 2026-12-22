"""Local operator's fixed diagnostic commands. No path from model text to this process."""
import collections
import json
import math
import os
import re
import subprocess
import sys
import time

K = ["kubectl", "--kubeconfig", os.environ.get("KUBECONFIG", "")]
SL = [*K, "-n", "slurm", "exec", "slurm-controller-0", "-c", "slurmctld", "--"]
DESK = [*K, "-n", "hpc-chat", "exec", "-i", "deployment/desk", "-c", "desk",
        "--", "python3", "-B", "/app/desk.py"]
STATES = {"idle", "mixed", "allocated", "drained", "draining", "down", "unknown",
          "reserved", "completing", "maint", "planned", "power_down", "powered_down"}
REASONS = {"Priority", "Resources", "Dependency", "JobHeldUser", "JobHeldAdmin",
           "PartitionTimeLimit", "PartitionDown", "PartitionInactive", "BeginTime",
           "ReqNodeNotAvail", "BadConstraints", "NodeDown", "None"}
JOBS = {"PENDING", "RUNNING", "SUSPENDED", "COMPLETING", "CONFIGURING", "STOPPED"}
WAIT = {"ImagePullBackOff", "ErrImagePull", "CrashLoopBackOff", "CreateContainerConfigError",
        "ContainerCreating", "RunContainerError", "CreateContainerError"}
def read(cmd):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=9, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

def queue(raw):
    if raw is None:
        return None
    counts, reasons = collections.Counter(), collections.Counter()
    for line in raw.splitlines():
        state, sep, why = line.partition("|")
        if not sep:
            return None
        state, why = state.strip(), why.strip().split(",")[0]
        counts[state if state in JOBS else "OTHER"] += 1
        if state == "PENDING":
            reasons[why if why in REASONS else "Other"] += 1
    return {"states": dict(counts), "pending_reasons": dict(reasons)}

def worker(raw):
    if not raw:
        return None
    state, _, gres = raw.splitlines()[0].partition("|")
    state = state.strip().lower()
    reachable = "*" not in state
    state = state.rstrip("*~#%$@^!+-")
    return {"state": state if state in STATES else "unknown",
            "responding": reachable, "advertises_gpu": "gpu:" in gres}

def allocation(raw):
    """Take only the total GPU count from the single worker's AllocTRES."""
    if not raw or len(raw.splitlines()) != 1:
        return None
    allocated = re.search(r"(?:^|\s)AllocTRES=(\S*)", raw)
    if not allocated:
        return None
    m = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", allocated.group(1))
    if m:
        return int(m.group(1))
    return None if "gres/gpu" in allocated.group(1) else 0

def pods(raw):
    if not raw:
        return None
    try:
        items = json.loads(raw)["items"]
        unhealthy, issues, restarts = 0, collections.Counter(), 0
        for pod in items:
            s = pod.get("status", {})
            if s.get("phase") == "Succeeded":
                continue
            ready = any(c.get("type") == "Ready" and c.get("status") == "True"
                        for c in s.get("conditions", []))
            if not ready:
                unhealthy += 1
            if s.get("phase") == "Pending":
                issues["Pending"] += 1
            for c in s.get("containerStatuses", []):
                restarts += int(c.get("restartCount", 0))
                why = c.get("state", {}).get("waiting", {}).get("reason")
                if why in WAIT:
                    issues[why] += 1
        return {"pods": len(items), "unready": unhealthy, "restarts": restarts, "issues": dict(issues)}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None

def gpu(raw):
    if not raw:
        return None
    try:
        values = [float(v) if "." in v else int(v) for v in raw.splitlines()[0].split(",")]
        if len(values) != 4 or not all(math.isfinite(v) for v in values):
            return None
        return dict(zip(("total_MiB", "free_MiB", "utilization_pct", "temperature_C"), values))
    except ValueError:
        return None

def namespace_status():
    return {ns: pods(read(K+["get", "pods", "-n", ns, "-o", "json"]))
            for ns in ("slinky", "slurm", "nvidia-device-plugin")}

# Only these fixed readers may be selected by an agent profile.
READERS = {
    "jobs": lambda: queue(read(SL+["squeue", "-h", "-r", "-o", "%T|%r"])),
    "worker": lambda: worker(read(SL+["sinfo", "-N", "-h", "-p", "gpu", "-o", "%T|%G"])),
    "slurm_gpus_allocated": lambda: allocation(read(SL+["scontrol", "-o", "show", "nodes"])),
    "gpu": lambda: gpu(read(["nvidia-smi", "--query-gpu=memory.total,memory.free,utilization.gpu,temperature.gpu",
                             "--format=csv,noheader,nounits"])),
    "namespaces": namespace_status,
}

def collect():
    data = {"time": int(time.time())}
    data.update({name: read_value() for name, read_value in READERS.items()})
    data["checks"] = triage(data)
    return data

def triage(s):
    notes = []
    for ns, stats in s["namespaces"].items():
        if stats is None or not stats["pods"]:
            notes.append(f"No pod data for {ns}. Verify the namespace and Kubernetes API.")
        elif stats["unready"]:
            notes.append(f"{ns} has unready pods. Review ./lab status before changing the worker.")
    w, g, q = s["worker"], s["gpu"], s["jobs"]
    if not w:
        notes.append("Worker state unavailable. Verify the controller and gpu partition.")
    elif not w["responding"] or w["state"] in {"drained", "draining", "down", "unknown"}:
        notes.append("Worker unavailable. Use ./lab slurm sinfo -R to review the reason before resuming.")
    elif not w["advertises_gpu"]:
        notes.append("Slurm reports no GPU. Check GresTypes, gres.conf and the worker resource allocation.")
    if s.get("slurm_gpus_allocated") == 1:
        notes.append("Slurm has allocated the only GPU. New one-GPU jobs must wait even when VRAM is free.")
    if not g:
        notes.append("GPU metrics unavailable. Check host nvidia-smi.")
    elif g["free_MiB"] < 2048:
        notes.append("Less than 2 GiB VRAM free. Check desktop and running job usage before starting more work.")
    if q is None:
        notes.append("Queue data unavailable. A missing response does not mean an empty queue.")
    elif q["pending_reasons"].get("Resources"):
        notes.append("Work is waiting for resources. Compare requested GPUs, CPU and RAM with the worker's free capacity.")
    return notes or ["No immediate issue detected by the available checks."]

def push(data):
    subprocess.run(DESK+["ingest"], input=json.dumps(data), text=True, check=True, timeout=15)

def main(cmd):
    if cmd == "health":
        print(json.dumps(collect(), indent=2))
    elif cmd == "ops":
        data = collect()
        print(json.dumps(data, indent=2), flush=True)
        push(data)
        subprocess.run(DESK+["ops"], check=True, timeout=260)
        print("\nOperator checks")
        print("  ./lab status                    Check pod readiness and pending reasons")
        print("  ./lab slurm scontrol show nodes Compare configured and allocated resources")
        print("  ./lab slurm sinfo -R            Look up drain or failure reasons")
        print("Human review is required for changes. No remediation was performed.")
    elif cmd == "chat":
        push(collect())
        key = read(K+["-n", "hpc-chat", "exec", "deployment/desk", "-c", "desk", "--", "cat", "/state/key"])
        if not key:
            raise SystemExit("Could not read the session key. Check ./lab status.")
        proc = subprocess.Popen(K+["-n", "hpc-chat", "port-forward", "--address", "127.0.0.1",
                                   "deployment/desk", "8787:8080"])
        try:
            time.sleep(1.5)
            if proc.poll() is not None:
                raise SystemExit("Could not forward port 8787. Check for another session.")
            print("Open this private link locally. Keep it secret. Ctrl+C stops access and monitoring.\n"
                  "http://127.0.0.1:8787/#"+key, flush=True)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        push(collect())
                    except subprocess.SubprocessError:
                        print("Refresh failed. The desk will flag stale data.", file=sys.stderr)
            raise SystemExit("Port forward stopped. Re-run ./lab chat.")
        finally:
            proc.terminate()
            proc.wait()
    else:
        raise SystemExit("Use ./lab health, ./lab ops or ./lab chat.")

if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except KeyboardInterrupt:
        pass
    except subprocess.SubprocessError:
        raise SystemExit("Desk command failed. Check ./lab status and ./lab assistant.")
