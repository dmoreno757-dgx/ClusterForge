"""Declarative, read-only profiles for the workstation owner."""
import json
import os
from pathlib import Path
import re
import time

import monitor

BUILTINS = Path(__file__).resolve().parents[1] / "agents"
USER_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "clusterforge/agents"
NAME = re.compile(r"[a-z][a-z0-9_-]{0,39}")

# A GPU can be allocated while utilization stays low. No real cluster data here.
DEMO = {
    "jobs": monitor.queue("RUNNING|None\nPENDING|Resources"),
    "worker": monitor.worker("mixed|gpu:1"),
    "slurm_gpus_allocated": 1,
    "gpu": monitor.gpu("12288, 11040, 2, 41.25"),
    "namespaces": {"slurm": {"pods": 3, "unready": 0, "restarts": 0, "issues": {}}},
}

def validate(profile):
    if not isinstance(profile, dict) or profile.keys() - {"instructions", "read", "when_pending"}:
        raise ValueError("Use only instructions, read and optional when_pending.")
    instructions = profile.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip() or len(instructions) > 800:
        raise ValueError("Use 1–800 characters of instructions.")
    for group in (profile.get("read"), profile.get("when_pending", [])):
        if (not isinstance(group, list)
                or any(not isinstance(key, str) or key not in monitor.READERS for key in group)
                or len(group) != len(set(group))):
            raise ValueError("Choose unique readers from " + ", ".join(monitor.READERS))
    if profile.get("when_pending") and ("jobs" not in profile["read"]
                                        or set(profile["read"]).intersection(profile["when_pending"])):
        raise ValueError("when_pending requires jobs in read and only additional readers.")
    return profile

def filename(name):
    if not NAME.fullmatch(name):
        raise ValueError("Use a lowercase name starting with a letter, up to 40 letters, digits, _ or -.")
    return name + ".json"

def load(name):
    path = BUILTINS / filename(name)
    if not path.exists():
        path = USER_DIR / path.name
    if not path.is_file() or path.is_symlink():
        raise ValueError("Unknown agent. Run ./lab agents list.")
    with path.open(encoding="utf-8") as stream:
        raw = stream.read(8193)
        if len(raw) > 8192:
            raise ValueError("Agent files may contain up to 8,192 characters.")
        return validate(json.loads(raw))

def create(name, source):
    file = filename(name)
    if (BUILTINS / file).exists():
        raise ValueError("Choose a name different from a built-in agent.")
    profile = load(source)
    USER_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    path = USER_DIR / file
    with path.open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return path

def observe(profile, context, used):
    """Run only the chosen readers. A conditional follow-up is allowed once."""
    if context == "none" or not profile["read"]:
        return {"source": "none"}
    start = time.time()
    data = {"source": context}
    def sample(keys):
        for key in keys:
            used.append(key)
            data[key] = DEMO[key] if context == "demo" else monitor.READERS[key]()
    sample(profile["read"])
    if (data.get("jobs") or {}).get("states", {}).get("PENDING", 0):
        sample(profile.get("when_pending", []))
    if context == "live":
        data["age_seconds"] = int(time.time() - start)
        if not 0 <= data["age_seconds"] <= 100:
            return {"source": "expired"}
    return data
