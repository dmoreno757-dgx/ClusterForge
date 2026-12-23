# GPU workloads

Run from the project root on the enrolled Omarchy workstation. Start with `./lab status` and an idle queue. These commands reserve the lab's single GPU. Watch `./lab health` or [the metrics dashboard](../observability/README.md) in another terminal.

## Sustained CUDA

```bash
./lab cuda
./lab burn 60
```

`cuda` checks 256 squares. `burn` repeatedly launches a larger kernel for 1–600 seconds (default 60) and verifies the final 1,048,576 unsigned 32-bit squares, including wraparound. Look for `PASS`, elapsed time and launches per second. The elapsed time excludes compilation and scheduling. This exercises the driver and memory writes. Use it for repeatable comparisons on this machine. It does not measure peak training performance. Stop if you observe cooling or stability problems.

Compare the graph with the [sleeping GPU experiment](../README.md#run-the-two-job-experiment). Slurm can report one GPU allocated in both cases. Only active work should sustain meaningful utilization. The desktop may also use the card.

## Model inference

For interactive GPU chat, [run vLLM through Slurm](../docs/nemoclaw.md). `./lab vllm start` submits [vllm.sbatch](vllm.sbatch) to the Pyxis worker. The same model can serve the optional NemoClaw agent in OpenShell.

Use `./lab workload slurm --model` or `./lab workload runai --namespace runai-lab --model` to preview a one-prompt GPU job using Ollama. [The RTX 4070 guide](../docs/runai.md) covers Pyxis, Run:ai prerequisites, releasing the GPU and checking the result. Each scheduler needs exclusive use of the one GPU during its experiment.

## Compare schedulers

[train.py](train.py) trains a small linear model on fixed synthetic data for 1–600 seconds. Both renderers embed the same code and use the same PyTorch image. The script checks for exactly one CUDA device and finite, decreasing loss. Compare examples per second, elapsed time and peak PyTorch memory. Record submission time, actual start time and completion separately. Cold image pulls and queue time are excluded from training throughput.

**Slurm** requires the [optional Pyxis worker](../README.md#4--optional-ai-job-with-nvidia-pyxis-and-enroot). First test `./lab submit examples/torch.sbatch`. Then preview the rendered script and submit the reviewed version.

```bash
./lab workload slurm --seconds 120
./lab workload slurm --seconds 120 | ./lab slurm sbatch
./lab slurm squeue
./lab result JOB_ID
```

Replace `JOB_ID` with the number returned by `sbatch`. The result should end in `PASS`. A 45-minute Slurm time limit allows for container setup. The worker must be able to pull and unpack the image.

**NVIDIA Run:ai** needs an existing [Run:ai project with third-party scheduling enabled](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/tutorials/pipeline-tutorials/osmo-on-runai), a working NVIDIA runtime and available GPU quota. Use a separate cluster or dedicated GPU pool. The Slinky worker holds the only Kubernetes GPU in the default lab even when `squeue` is empty. A second namespace alone cannot free that GPU.

The command below only prints a Kubernetes Job. Replace `runai-lab` with the actual project namespace. Use an explicitly chosen Run:ai kubeconfig for the server validation. Do not use the lab admin config here.

```bash
./lab workload runai --namespace runai-lab --seconds 120
./lab workload runai --namespace runai-lab --seconds 120 |
  kubectl --kubeconfig /path/to/runai.yaml create --dry-run=server -f -
```

When ready to consume a GPU, submit once. Each create uses a generated name.

```bash
./lab workload runai --namespace runai-lab --seconds 120 |
  kubectl --kubeconfig /path/to/runai.yaml create -f -
kubectl --kubeconfig /path/to/runai.yaml -n runai-lab get pods -o wide
kubectl --kubeconfig /path/to/runai.yaml -n runai-lab logs job/JOB_NAME
```

Verify scheduling by `runai-scheduler` and project quota usage in Run:ai. The 45-minute Job deadline includes time waiting for a pod. For a fair comparison, match the card, driver, duration and image cache state, run at least three times and compare the medians. Do not interpret a comparison across different GPU models as a scheduler speedup. Fractional GPU policies and preemption are separate experiments.
