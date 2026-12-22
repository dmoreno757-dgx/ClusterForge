#!/bin/bash
#SBATCH --job-name=torch-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --chdir=/work
#SBATCH --output=/work/gpu-%j.out
# Requires optional Pyxis worker overlay and a compatible NVIDIA driver.
# The nested srun executes on the worker where the Pyxis client is installed.
set -eu
srun -n 1 --gres=gpu:1 --container-image='docker.io#pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime' \
  --container-workdir=/tmp python -c '
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
x = torch.arange(1024, device="cuda", dtype=torch.float64)
assert (x @ x).item() == float(sum(i*i for i in range(1024)))
print("PASS", torch.cuda.get_device_name(0), torch.__version__)
'
