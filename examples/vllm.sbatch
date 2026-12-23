#!/bin/bash
#SBATCH --job-name=forge-vllm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --chdir=/work
#SBATCH --output=/work/gpu-%j.out
# Pyxis runs inside the allocated worker. Keep weights between jobs on hpc-work.
set -eu
umask 077
mkdir -p /work/forge-vllm
exec srun -n 1 --gres=gpu:1 \
  --container-image='docker.io#vllm/vllm-openai:v0.35.0' \
  --container-workdir=/tmp --no-container-entrypoint --no-container-mount-home \
  --container-writable --container-mounts=/work/forge-vllm:/forge-cache \
  sh -ec '
    export HF_HOME=/forge-cache HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
    export XDG_CACHE_HOME=/tmp/forge-cache VLLM_HOST_IP=127.0.0.1
    export OMP_NUM_THREADS=4 HOME=/tmp
    exec vllm serve Qwen/Qwen3-4B-Instruct-2507-FP8 \
      --revision 8591804019c8b22094c3b5b4454e0edc05dffc98 \
      --served-model-name clusterforge-qwen --host 127.0.0.1 --port 18000 \
      --gpu-memory-utilization 0.80 --enforce-eager \
      --max-model-len 32768 --kv-cache-dtype fp8 \
      --max-num-seqs 1 --max-num-batched-tokens 1024 \
      --enable-auto-tool-choice --tool-call-parser hermes
  '
