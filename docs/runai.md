# Run a model on one GPU

The [recorded workstation](../README.md#verified-run-on-an-rtx-4070) has one GeForce RTX 4070 with 12 GB VRAM. NVIDIA's [MIG hardware list](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) excludes this card. A driver update cannot enable hardware partitions. [Ollama supports the RTX 4070](https://docs.ollama.com/gpu) for CUDA inference. Both examples here request **one whole GPU** and need no MIG configuration.

The [workload renderer](../examples/workload.py) prints a file for the scheduler you choose. Review it before submitting. **Use one route at a time** on this workstation. Both examples below run a single Ollama prompt. For interactive vLLM, see the [model routing diagram](architecture.md#models-and-agents).

```mermaid
flowchart TB
  accTitle: Choose one scheduler for a one-prompt GPU job
  accDescr: The renderer can produce a Slurm batch script or a Kubernetes Job. Each requires a separate submission. The Run:ai project can use the card only after the Slurm worker releases it.
  render["./lab workload<br/>One Ollama prompt"] -->|slurm| script["Slurm batch script"]
  render -.->|runai| job["Kubernetes Job manifest"]
  script -->|sbatch| slurm["K3s · Slinky worker<br/>Pyxis + Enroot"]
  job -.->|kubectl create| runai["Separate Run:ai project<br/>runai-scheduler"]
  slurm -->|Ollama| gpu["One RTX 4070<br/>One scheduler at a time"]
  runai -.->|Ollama| gpu

  classDef base fill:#e0efff,stroke:#377db4,color:#113a60
  classDef other fill:#f0e9ff,stroke:#8460ba,color:#46287a
  classDef card fill:#dcfce7,stroke:#168357,color:#134e36
  class render,script,slurm base
  class job,runai other
  class gpu card
```

## Try the model with the current lab

Run the following in ClusterForge on the Omarchy host. The first command confirms the card and reports the MIG mode, typically `N/A` on the 4070. The second command prints a script for review without submitting anything.

```bash
nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv
./lab workload slurm --model --prompt "What is a GPU queue?"
```

For execution, first enable and verify the [optional Pyxis worker](../README.md#4--optional-ai-job-with-nvidia-pyxis-and-enroot). With enough temporary disk space, registry access and an idle GPU, submit the job. Replace `JOB_ID` with the returned number.

```bash
./lab workload slurm --model --prompt "What is a GPU queue?" | ./lab slurm sbatch
./lab slurm squeue
./lab result JOB_ID
```

The default is [Qwen3 4B Instruct Q4](https://ollama.com/library/qwen3%3A4b-instruct-2507-q4_K_M). To try a different locally runnable tag, pass it after `--model`, for example `--model qwen3:1.7b`. Each job downloads its own weights (about 2.5 GB for the default), uses a 4,096-token context and runs one prompt. The server listens on pod loopback while the job runs. Look for a response followed by `100% GPU` in [Ollama's processor column](https://docs.ollama.com/faq) and `PASS`. This describes model placement, not GPU utilization. Partial or CPU placement fails the check. The existing `./lab llm` desk stays on CPU.

Use public test prompts only. Command history, the rendered script or Job, and output logs can contain your data. The weight cache is temporary, so budget for downloads and image extraction on each clean run.

## Try NVIDIA Run:ai on the 4070

This is an experimental development setup. The [Run:ai 3.0 support matrix](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/installation-and-configuration/support-matrix) covers supported data center GPUs. It does not establish support for this GeForce card or K3s. The [standard deployment](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/installation-and-configuration/system-requirements/infrastructure-requirements) budgets 12 GB RAM for control-plane services plus 20 GB for cluster services before worker capacity. Do not layer that installation on the 32 GB Slurm lab.

The [NVIDIA local development guide](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/development/local-development) describes a separate Kind cluster. Linux prerequisites include at least four CPUs, 16 GB RAM and 100 GB free in container storage. Real GPU mode needs Docker with the containerd image store, NVIDIA Container Toolkit and a working host driver. The installer can change Docker and toolkit settings, restart Docker (stopping running containers), install tools and update host name resolution. Review these changes and back up the relevant configuration before starting. An isolated Linux boot on this workstation keeps these changes separate from Omarchy.

### Reserve the card for one scheduler

A new namespace cannot release the GPU reserved by [Slinky's worker](../config/slurm.yaml). Two clusters can advertise the same physical card without coordinating. Use one scheduler at a time.

If using a separate boot with the Slurm lab offline, skip the scale commands. If sharing the same Linux installation, schedule downtime, back up `/work`, stop submissions and check the queue and [NodeSet](https://github.com/SlinkyProject/slurm-operator/blob/v1.3.0/docs/usage/autoscaling.md) first.

```bash
./lab check
./lab slurm squeue
kubectl --kubeconfig "$(./lab config)" -n slurm get nss
```

Only if the queue is empty, the GPU NodeSet is `slurm-worker-gpu` with one replica, and you are ready to pause Slurm, scale that worker down. Leave the controller and its volumes intact.

```bash
kubectl --kubeconfig "$(./lab config)" -n slurm scale nss/slurm-worker-gpu --current-replicas=1 --replicas=0
kubectl --kubeconfig "$(./lab config)" -n slurm wait --for=delete pod/slurm-worker-gpu-0 --timeout=5m
nvidia-smi
```

Stop if the worker remains, any other scheduler can launch GPU work, or unexpected GPU processes are active. Desktop applications may still use VRAM.

### Set up the development cluster

Use a separate terminal without the lab `KUBECONFIG` override. On the Linux machine with the 4070, review [NVIDIA's development setup](https://github.com/dsx-ai-factory/run-ai/blob/main/local-dev.md) and the checked-out script. The default setup simulates GPUs. The flag below requests real devices and keeps your host driver.

```bash
git clone https://github.com/dsx-ai-factory/run-ai.git
cd run-ai
./local-dev.sh --gpu-operator --parallel 2
```

Use `https://runai.local` and the locally generated login information. Confirm that the GPU worker shows **one real RTX 4070**. Simulated A10s do not prove the model can execute. If the GPU Operator fails to expose the card, stop the experiment and restore Slurm. Avoid changing display drivers to force compatibility.

Create a project with quota for one GPU and [Run:ai scheduling for third-party workloads](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/tutorials/pipeline-tutorials/osmo-on-runai). Confirm its actual namespace and that the GPU node is eligible for the project. The example below assumes `runai-lab` and the default Kind cluster name `runai-local`. Verify both and replace them if needed.

### Submit one inference job

Back in ClusterForge, check the context and validate the manifest first. The renderer works offline. Server dry-run checks admission only. Neither step runs the model.

```bash
kubectl config get-contexts
kubectl --context kind-runai-local get nodes -o 'custom-columns=NODE:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu'
./lab workload runai --namespace runai-lab --model |
  kubectl --context kind-runai-local create --dry-run=server -f -
```

After validation, submit once and use the generated job name in the logs command.

```bash
./lab workload runai --namespace runai-lab --model |
  kubectl --context kind-runai-local create -f -
kubectl --context kind-runai-local -n runai-lab get pods -o 'custom-columns=NAME:.metadata.name,SCHEDULER:.spec.schedulerName,NODE:.spec.nodeName'
kubectl --context kind-runai-local -n runai-lab logs -f job/JOB_NAME
```

Verify `runai-scheduler`, project GPU allocation in Run:ai, the model reply and the GPU placement check. This is a Kubernetes batch Job scheduled by Run:ai. It ends after one answer. [Native online inference](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/workloads-in-nvidia-run-ai/using-inference/quick-starts/inference-quickstart) is a separate service setup.

### Return to Slurm

Finish the inference job and take the development cluster offline before returning the card. Check that no Run:ai GPU worker can restart or admit jobs. If you scaled the original NodeSet down, restore its previous single replica from the ClusterForge directory.

```bash
./lab check
kubectl --kubeconfig "$(./lab config)" -n slurm scale nss/slurm-worker-gpu --current-replicas=0 --replicas=1
./lab status
```

Wait for the GPU worker to become ready, then run `./lab test`. Scaling the worker back up does not undo Docker or toolkit configuration changes.
