"""Render training or batch inference for Slurm/Pyxis or a Run:ai project."""
import argparse
import json
from pathlib import Path
import re
import shlex

IMAGE = "docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
TRAIN = Path(__file__).with_name("train.py").read_text(encoding="utf-8")
OLLAMA = "docker.io/ollama/ollama:0.40.25"
INFER = Path(__file__).with_name("infer.sh").read_text(encoding="utf-8")
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_PROMPT = "In one sentence, explain what a GPU does during inference."

def slurm(seconds, model=None, prompt=DEFAULT_PROMPT):
    image = (OLLAMA if model else IMAGE).replace("docker.io/", "docker.io#", 1)
    if model:
        command = ("--no-container-entrypoint --no-container-mount-home --container-writable "
                   + shlex.join(["sh", "-s", "--", model, prompt]))
    else:
        command = f"python - {seconds}"
    return f"""#!/bin/bash
#SBATCH --job-name=forge-{'infer' if model else 'train'}
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --chdir=/work
#SBATCH --output=/work/gpu-%j.out
set -eu
srun -n 1 --gres=gpu:1 --container-image='{image}' --container-workdir=/tmp {command} <<'FORGE_SCRIPT'
{INFER if model else TRAIN}
FORGE_SCRIPT"""

def runai(seconds, namespace, model=None, prompt=DEFAULT_PROMPT):
    container = {
        "name": "train", "image": IMAGE,
        "command": ["python", "-c", TRAIN, str(seconds)],
        "env": [{"name": "HOME", "value": "/tmp"}],
        "resources": {"requests": {"cpu": "2", "memory": "6Gi"},
                      "limits": {"nvidia.com/gpu": 1, "cpu": "2", "memory": "6Gi"}},
        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
    }
    if model:
        container.update(name="infer", image=OLLAMA,
                         command=["sh", "-c", INFER, "forge-infer", model, prompt])
    pod = {"schedulerName": "runai-scheduler", "restartPolicy": "Never",
           "automountServiceAccountToken": False, "containers": [container],
           "securityContext": {"runAsNonRoot": True, "runAsUser": 10001,
                               "seccompProfile": {"type": "RuntimeDefault"}}}
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"generateName": "forge-" + container["name"] + "-", "namespace": namespace},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": 2700, "template": {"spec": pod}}}

def main():
    parser = argparse.ArgumentParser(prog="./lab workload")
    parser.add_argument("target", choices=("slurm", "runai"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seconds", type=int, default=60, help="PyTorch training duration (default 60)")
    mode.add_argument("--model", nargs="?", const=DEFAULT_MODEL, metavar="TAG",
                      help="run one Ollama GPU inference instead (default Qwen3 4B)")
    parser.add_argument("--prompt", help="public test input for --model, visible in the job and logs")
    parser.add_argument("--namespace", help="existing Run:ai project namespace")
    args = parser.parse_args()
    if args.model is not None:
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}:[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", args.model)
                or args.model.lower().endswith((":cloud", "-cloud"))):
            parser.error("Choose a local Ollama name:tag, e.g. qwen3:4b-instruct-2507-q4_K_M.")
    if args.prompt is not None and (not args.model or not args.prompt.strip()
                                    or not args.prompt.isprintable() or len(args.prompt) > 500):
        parser.error("--prompt requires --model and 1–500 printable characters on one line.")
    prompt = args.prompt or DEFAULT_PROMPT
    if not 1 <= args.seconds <= 600:
        parser.error("Choose 1–600 seconds.")
    if args.target == "slurm":
        if args.namespace:
            parser.error("--namespace is only for Run:ai.")
        print(slurm(args.seconds, args.model, prompt))
    else:
        if not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?", args.namespace or ""):
            parser.error("Specify the Run:ai project namespace with --namespace.")
        print(json.dumps(runai(args.seconds, args.namespace, args.model, prompt), indent=2))

if __name__ == "__main__":
    main()
