"""Render the same training job for Slurm/Pyxis or an existing Run:ai project."""
import argparse
import json
from pathlib import Path
import re

IMAGE = "docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
TRAIN = Path(__file__).with_name("train.py").read_text(encoding="utf-8")

def slurm(seconds):
    image = IMAGE.replace("docker.io/", "docker.io#", 1)
    return f"""#!/bin/bash
#SBATCH --job-name=forge-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --chdir=/work
#SBATCH --output=/work/gpu-%j.out
set -eu
srun -n 1 --gres=gpu:1 --container-image='{image}' --container-workdir=/tmp python - {seconds} <<'FORGE_PY'
{TRAIN}
FORGE_PY"""

def runai(seconds, namespace):
    container = {
        "name": "train", "image": IMAGE,
        "command": ["python", "-c", TRAIN, str(seconds)],
        "env": [{"name": "HOME", "value": "/tmp"}],
        "resources": {"requests": {"cpu": "2", "memory": "6Gi"},
                      "limits": {"nvidia.com/gpu": 1, "cpu": "2", "memory": "6Gi"}},
        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
    }
    pod = {"schedulerName": "runai-scheduler", "restartPolicy": "Never",
           "automountServiceAccountToken": False, "containers": [container],
           "securityContext": {"runAsNonRoot": True, "runAsUser": 10001,
                               "seccompProfile": {"type": "RuntimeDefault"}}}
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"generateName": "forge-train-", "namespace": namespace},
            "spec": {"backoffLimit": 0, "activeDeadlineSeconds": 2700, "template": {"spec": pod}}}

def main():
    parser = argparse.ArgumentParser(prog="./lab workload")
    parser.add_argument("target", choices=("slurm", "runai"))
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--namespace", help="existing Run:ai project namespace")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600:
        parser.error("Choose 1–600 seconds.")
    if args.target == "slurm":
        if args.namespace:
            parser.error("--namespace is only for Run:ai.")
        print(slurm(args.seconds))
    else:
        if not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?", args.namespace or ""):
            parser.error("Specify the Run:ai project namespace with --namespace.")
        print(json.dumps(runai(args.seconds, args.namespace), indent=2))

if __name__ == "__main__":
    main()
