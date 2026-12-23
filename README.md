# ClusterForge · A Slurm and AI lab for Omarchy

This is a single-owner workstation pilot for one NVIDIA GPU with 12 GB VRAM, 32 GB of system RAM and 24 logical CPUs. The goal is to submit real Slurm jobs, see which layer is holding up a job, and ask a small local language model for help during GPU work.

**First milestone** — a job started by Slurm computes 256 squares on the GPU and verifies every result. You can then ask the local assistant why a second GPU job has to wait.

[Architecture diagram](#3--architecture-and-sizing) · [Tools and data flows](docs/architecture.md) · [Open the dashboard from a laptop](#open-the-dashboard-from-a-laptop) · [Check the assistant’s answer](#check-the-queue-answer) · [Run the two-job experiment](#run-the-two-job-experiment) · [Plan the next experiments](#what-to-try-next)

## New commands and guides

Open a terminal at the root of this repository. You can try the queue agent on a Mac or Linux machine with Python 3.10+ and Bash. This preview uses simulated readings and makes no model request.

```bash
./lab help
./lab agents list
./lab ask --agent queue --context demo --preview
```

On an **existing Omarchy lab**, update the project files and run `./lab assistant` once to refresh the deployed desk. This can restart the desk and rotate the browser key. Then try a one-line question or start a conversation.

```bash
./lab ask --agent queue "Why is my GPU job waiting?"
./lab llm
```

| What you want to do | Command or guide |
|---|---|
| Chat on a laptop with a running Ollama server and a downloaded model | `./lab llm --backend ollama --model MODEL_TAG` |
| Build a personal agent | `./lab agents new my-helper --from queue` · [Edit and test a profile](agents/README.md) |
| Switch models or trace requests | [Terminal guide, NVIDIA NeMo Switchyard and LangSmith](assistant/README.md) |
| Exercise the GPU through Slurm | `./lab burn 60` · [Workloads and verification](examples/README.md) |
| Run Qwen3 on one GPU | `./lab workload slurm --model` · [RTX 4070 inference and experimental Run:ai setup](docs/runai.md) |
| Chat with Qwen3 on the RTX 4070 | `./lab vllm start` · [Start the Slurm job and connect the CLI](docs/nemoclaw.md#3-start-vllm) |
| Run an OpenClaw agent in OpenShell | `./lab nemo --help` · [Set up NemoClaw with local vLLM](docs/nemoclaw.md) |
| Compare PyTorch training under Slurm and NVIDIA Run:ai | [Render both workloads](examples/README.md#compare-schedulers) |
| Graph queue depth, GPU ownership and utilization | `./lab metrics` · [Prometheus, Grafana and optional DCGM](observability/README.md) |
| Enable job history and review access | [Slurm accounting, security and auditing](config/README.md) |
| Review what is implemented and what still needs a live test | [Project checklist](docs/README.md) |

`./lab chat` opens the browser workflow. `./lab llm` stays in the terminal. Both default to the CPU desk. The optional vLLM job reserves the GPU for up to 90 minutes. The separate OpenClaw agent can use tools within its sandbox. All additional services and overlays are opt-in.

## 1 · First run

Use a current Omarchy installation and a normal user account with sudo access. Allow roughly 30 GB of free space under /var/lib/rancher for this lab, including room for image unpacking and outputs. The optional PyTorch exercise needs substantially more. Use a trusted network. Check for VPN or LAN overlap with the K3s defaults 10.42.0.0/16 and 10.43.0.0/16. Keep your firewall on.

If you cloned the GitHub repository, start in `ClusterForge`. If using the original kit archive, extract it and start in `omarchy-hpc`. Use the current repository for the new commands.

```bash
./lab doctor
nvidia-smi
```

Check for **one** NVIDIA GPU, a working driver and the expected free VRAM. If nvidia-smi fails, fix the Omarchy driver or reboot after a kernel update before attempting installation. Do not replace a working display driver. The optional kernel example targets Turing or newer (compute capability 7.5+). Check with `nvidia-smi --query-gpu=name,compute_cap --format=csv` on recent drivers.

If your system is behind on Arch updates, use the normal Omarchy update workflow first and reboot if needed. Install the host prerequisites from Arch's repositories. Avoid partial upgrades.

```bash
sudo pacman -S --needed nvidia-container-toolkit kubectl helm python curl gcc
./lab doctor
./lab up
```

The first run downloads several gigabytes. It installs the K3s systemd service with its own containerd, registers the NVIDIA plugin, installs Slinky, tests GPU visibility, loads the assistant and runs the CUDA test. It requires sudo for the new K3s service and private configuration copy. Read `lab` before running it. The K3s installer is pinned and checksum-checked. The script leaves your default kubectl configuration, Docker configuration, NVIDIA driver and UFW rules alone. K3s itself creates interfaces, manipulates routing and packet-filter rules, and runs at boot. Its API and kubelet can listen on host network interfaces. Keep inbound connections from untrusted networks blocked. No external login, web ingress or service load balancer is installed.

For staged setup run `./lab core`, `./lab cuda`, then `./lab assistant`. These are also useful for retrying a specific failed stage. A successful release at the pinned version is kept on rerun. Editing Helm values after installation requires an explicit Helm upgrade. The installer performs no automatic deletion or rollback of user data.

| Check | What to look for |
|---|---|
| `./lab status` | One allocatable Kubernetes GPU, ready pods and a worker in partition gpu with a GPU GRES |
| `./lab test` | The scheduled task prints the NVIDIA GPU name and UUID |
| `./lab cuda` | The program prints PASS and confirms all 256 calculations |
| `./lab assistant` | A model answer followed by Ollama reporting 100% CPU |
| `./lab chat` | A private localhost link with the latest worker, VRAM and queue information |

### Verified run on an RTX 4070

On December 22, 2026, this Omarchy workstation ran a CUDA job through Slurm and answered a local model query on CPU. The host reported 24 logical CPUs, 31,888 MiB of RAM and NVIDIA driver 620.85.02. These excerpts come from the installation and follow-up checks.

```console
pod/slurm-controller-0 condition met
pod/slurm-worker-gpu-0 condition met

==> Compiling and scheduling a 256-thread CUDA calculation
PASS  One scheduled CUDA device. All 256 squares verified.
```

The GPU partition came back idle after the test. The asterisk marks the default partition.

```console
$ ./lab slurm sinfo
PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
gpu*         up    2:00:00      1   idle gpu-0
```

Ollama reported `100% CPU` and a 4,096-token context for Qwen3 4B. The assistant gave the following answer during setup.

```console
==> Testing one local inference request
Use the `gpu` partition with `--gres=gpu:1`.
```

### Verify GPU monitoring

Run `./lab health`. If it shows `"gpu": null` even though the CUDA check passed, compare the monitor with the host reading. This driver reported a fractional temperature.

```console
$ nvidia-smi --query-gpu=memory.total,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
12282, 11167, 0, 32.15
```

The collector accepts decimal temperatures such as `32.15`. Unsupported fields such as `N/A` still produce a missing GPU sample.

After the fix, all six monitored pods were ready with zero restarts. The following excerpt shows the idle worker and its available GPU. Free memory, utilization and temperature will vary.

```json
{
  "gpu": {
    "total_MiB": 12282,
    "free_MiB": 11167,
    "utilization_pct": 0,
    "temperature_C": 32.15
  },
  "worker": {
    "state": "idle",
    "responding": true,
    "advertises_gpu": true
  },
  "slurm_gpus_allocated": 0,
  "checks": [
    "No immediate issue detected by the available checks."
  ]
}
```

## 2 · Use it

### Submit a job and read its output

Use the ID printed by `sbatch` when retrieving the output. In the workstation run, Slurm assigned job 3.

```console
$ ./lab submit examples/gpu.sbatch
Submitted batch job 3
```

Check the queue with `./lab slurm squeue`. While a job is pending (`PD`), its output file may not exist yet. Once the job starts, use `./lab result 3` for this example, substituting your own ID. The command reads `/work/gpu-3.out` on the worker for job 3.

### Check the lab and start chat

```bash
./lab health
./lab ops
./lab chat
```

Leave `./lab chat` running. On the workstation, open the entire private link it prints, including the part after `#`. For a second computer, [set up the SSH tunnel](#open-the-dashboard-from-a-laptop) first. Keep the link out of screenshots, logs and shared messages.

![Slurm desk shows an idle GPU worker, 10.9 GiB of free VRAM, no running or pending jobs, and the local Qwen3 assistant.][desk-home]

*The RTX 4070 workstation at rest.* The dashboard shows 10.9 GiB free and an empty queue. The green timestamp tells you how old the measurements are. Qwen3 4B runs on the CPU, so it can answer questions during a GPU job.

The web client sends one question at a time and keeps no conversation history on the server. Ask for a one-GPU batch script, the difference between Priority and Resources, or a review of a redacted error. Review generated commands before using them.

- **Health checks** collect namespace readiness, pod restart counts, worker state, the Slurm GPU allocation count, queue totals, common pending reasons and host GPU measurements. They work without inference.
- **Operations assistant** combines the same evidence with a structured model review and a fixed list of read-only commands. It cannot drain nodes, restart services, submit jobs or change manifests. The model can still misunderstand a symptom.
- **User assistant** receives aggregated data plus your question. It cannot identify another user's job or estimate a start time from that data. No model output is passed to a shell. Only the trusted host collector runs scheduled diagnostic commands. Its Kubernetes credential stays on the host.
- During chat, the collector refreshes about every 30 seconds. Missing values are unknown. Snapshots older than 100 seconds are withheld. Ctrl+C closes the local forwarding and collection loop. The model pod stays available in the cluster and normally unloads the weights after five idle minutes. The access key lasts for the web process lifetime. Restart the desk deployment to rotate it.

### Open the dashboard from a laptop

The address `127.0.0.1` always refers to the computer running the browser. If the browser is on a laptop and Slurm is on the workstation, an SSH tunnel connects the laptop’s local port 8787 to the workstation’s local port 8787. Leave the dashboard bound to loopback.

**On the workstation**, run `./lab chat` from the kit directory. If it is already running, leave it open. Wait for the forwarding message and private link.

```console
Forwarding from 127.0.0.1:8787 -> 8080
```

**On the laptop**, open a new local terminal. Replace `admin@WORKSTATION_IP` with the same user and host or SSH alias you normally use to reach Omarchy. Run this in the laptop’s shell, outside any existing remote session.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8787:127.0.0.1:8787 admin@WORKSTATION_IP
```

**In the laptop browser**, paste the full private link printed by the workstation. Keep `127.0.0.1:8787` in the address. The tunnel can stay silent while connected. Keep both terminals open. Press Ctrl+C in the tunnel terminal to disconnect the laptop.

| Symptom | Check |
|---|---|
| Browser reports connection refused | Confirm both terminals are still running. Run `curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8787/` on the workstation, then the laptop. HTTP 200 on both means the page is reachable. |
| SSH reports “Address already in use” | Check for an existing tunnel or another program using local port 8787. The dashboard expects this port. |
| Page loads but status is unavailable | Reopen the full private link, including its key. If the snapshot is stale, check the workstation’s `./lab chat` process and `./lab health`. |

**If the private link was shared**, stop `./lab chat` with Ctrl+C. From the workstation’s kit directory, restart just the desk deployment to rotate the key. This interrupts chat briefly. Slurm jobs continue running.

```bash
kubectl --kubeconfig "$(./lab config)" -n hpc-chat rollout restart deployment/desk &&
kubectl --kubeconfig "$(./lab config)" -n hpc-chat rollout status deployment/desk &&
./lab chat
```

Use the new link in the browser. Restarting the port-forward alone keeps the existing key.

### Check the queue answer

The second screenshot captures the question **“Why might jobs be waiting?”** The dashboard shows **zero pending jobs**. A useful answer starts with that observation, then explains what to check if a job later waits.

![Qwen3 answers a general queue question while the dashboard shows an idle worker and zero pending jobs. The response includes an incorrect one-CPU claim.][desk-answer]

**A better answer for this snapshot**

> No jobs are waiting in this sample. The GPU worker is idle and has 10.9 GiB of VRAM free. If you expected a job to appear, check the job ID returned by `sbatch` and run `./lab slurm squeue`. A short job may have finished between samples.

**How to verify the model’s claims**

- `slurm_gpus_allocated: 0` means Slurm has assigned zero GPUs to jobs. Free VRAM measures physical memory. These values answer different questions.
- The kit does not set the one-CPU partition maximum claimed in the answer. The [sample job](examples/gpu.sbatch) requests **one CPU**. The [worker configuration](config/slurm.yaml) sets a Kubernetes container limit of **8 CPU units and 12 GiB of system RAM**. Slurm’s registered resources and partition rules are separate settings.
- A pending reason of `Resources` means a requested resource is unavailable. That code alone cannot tell you whether the constraint is a GPU, CPU or memory. Check the job request and current allocations before diagnosing a bottleneck.

Compare the queue, Slurm’s node and partition records, and the running container’s limits on the workstation.

```bash
./lab slurm squeue -o "%.18i %.10T %.10M %R"
./lab slurm scontrol show node gpu-0
./lab slurm scontrol show partition gpu
kubectl --kubeconfig "$(./lab config)" -n slurm get pod slurm-worker-gpu-0 \
  -o 'jsonpath={.spec.containers[?(@.name=="slurmd")].resources.limits}{"\n"}'
```

### Run the two-job experiment

Start with an empty queue and leave chat open. The first job reserves the only GPU for two minutes while using almost no GPU memory. Watch what happens when a second job asks for the same GPU.

**Workstation terminal A** — request the GPU and hold the allocation with a sleeping task.

```bash
./lab slurm srun -p gpu --gres=gpu:1 --mem=256M -t 00:03:00 --chdir=/tmp sleep 120
```

**Workstation terminal B** — run `./lab slurm squeue` and confirm that the first job is running. Then submit a second one-GPU job from the kit directory and record the new ID.

```bash
./lab submit examples/gpu.sbatch
./lab slurm squeue -o "%.18i %.10T %.10M %R"
./lab health
```

**In the dashboard**, wait for a new sample. Ask “How many jobs are pending, what reason did Slurm report, and what evidence is missing?” Compare the answer with the commands above.

| Phase | Expected observation |
|---|---|
| Before submission | Worker idle, no pending jobs, zero GPUs allocated. |
| While the first job sleeps | One GPU allocated and the second job pending. The reason can briefly be `None` before Slurm evaluates it. Check again for `Resources`. GPU utilization may stay near zero. |
| After the first job exits | The second job can run and may finish between dashboard refreshes. Use `./lab result JOB_ID` with the recorded ID to confirm it printed the RTX 4070 details. |

If the second job stays pending, inspect `./lab slurm scontrol show job JOB_ID` with its actual ID. Check the current reason before deciding what to change.

### What to try next

| Priority | Exercise | How to tell it worked |
|---|---|---|
| 1 | Test the assistant with an empty queue, a busy GPU and an unavailable snapshot. Have the application display measured counts and reason codes directly before requesting a model explanation. | The answer reports zero waiting jobs when idle, distinguishes an allocation from memory usage, and marks missing readings as unknown. |
| 2 | Run the optional PyTorch job in section 4 through Slurm. Back up the work volume and wait for an idle worker before switching images. | The job output includes `PASS`, the GPU name and the PyTorch version. |
| 3 | [Start the metrics exporter](observability/README.md) and repeat the sleeping allocation followed by `./lab burn 120`. | Compare ownership with GPU utilization over several samples. |
| 4 | [Try the SlurmDBD overlay](config/README.md) and submit a successful job and one that exits with a known error. | After both jobs leave `squeue`, `sacct` shows the correct state and exit code for each ID. |

Before accepting other users’ jobs, test the identity and isolation controls in [Multi-user evolution](#multi-user-evolution). Keep the assistant read-only while evaluating its diagnoses.

## 3 · Architecture and sizing

**One workstation, one GPU.** Slurm schedules work on the RTX 4070. The default assistant runs on CPU, so you can ask why a job is waiting even while another job uses the card. Solid arrows show the base lab. Dotted arrows show optional paths.

```mermaid
flowchart TB
  accTitle: ClusterForge on a single Omarchy workstation
  accDescr: Slurm schedules GPU jobs on the RTX 4070. The CLI and browser share a CPU desk. Optional CLI and OpenClaw requests reach one Slurm vLLM job. The host collector also supplies optional dashboards.
  lab(["Omarchy workstation · ./lab"])
  lab -->|submit| ctl["K3s · Slinky<br/>Slurm controller"]
  lab -.->|nemo ask| box["NemoClaw · OpenShell<br/>OpenClaw agent"]
  lab -->|ask or llm| cli["Terminal assistant<br/>Agent profiles"]
  lab -->|monitoring| host["Host collector<br/>monitor.py"]

  ctl -->|schedules| worker["Slurm worker<br/>RTX 4070 · 12 GB"]
  worker --> cuda["CUDA jobs"]
  worker -.->|Pyxis + Enroot| model["vLLM job<br/>Qwen3 on GPU"]
  box -.->|private relay| tunnel["kubectl tunnel<br/>127.0.0.1:18000"]
  cli -.->|--backend vllm| tunnel
  tunnel -.-> model
  cli -->|default| desk["Private desk<br/>Ollama · Qwen3 on CPU"]
  host -->|chat snapshot| desk
  desk -->|serves| browser["Browser dashboard<br/>127.0.0.1:8787"]
  host -.->|metrics| prom["Prometheus"]
  prom -.->|data source| graphs["Grafana"]

  classDef entry fill:#173552,stroke:#5586ae,color:#fff
  classDef gpu fill:#dcfce7,stroke:#168357,color:#134e36
  classDef chat fill:#e0efff,stroke:#377db4,color:#113a60
  classDef agent fill:#f0e9ff,stroke:#8460ba,color:#46287a
  classDef data fill:#fff1cd,stroke:#b47a10,color:#633901
  class lab entry
  class ctl,worker,cuda,model gpu
  class cli,desk,browser chat
  class box,tunnel agent
  class host,prom,graphs data
```

[GPU scheduling and storage](docs/architecture.md#gpu-scheduling-and-storage) · [Models and agents](docs/architecture.md#models-and-agents) · [Monitoring and audit](docs/architecture.md#monitoring-and-audit)

The terminal and sandbox share the same [vLLM job](docs/nemoclaw.md). It holds the GPU for up to 90 minutes. [NVIDIA Run:ai](docs/runai.md) is a separate scheduling experiment that requires releasing the card from Slurm first.

K3s owns pod placement. The NVIDIA Container Toolkit makes the host driver accessible to the NVIDIA runtime, and the NVIDIA device plugin advertises one GPU. Slinky's operator manages the Slurm controller, REST component and a single worker. The worker requests one nvidia.com/gpu, and Slurm schedules it as one GRES. Jobs use `-p gpu --gres=gpu:1`. Users retain sinfo, squeue, srun and sbatch semantics.

| Workload | CPU request / limit | System memory request / limit | GPU |
|---|---|---|---|
| Slurm worker including daemons | 4 / 8 | 6 / 12 GiB | 1 |
| Ollama with Qwen3 4B Instruct Q4 | 1 / 6 | 3 / 6 GiB | 0 |
| Python web service | 0.025 / 0.5 | 48 / 192 MiB | 0 |
| Omarchy, K3s, controller, operator, REST and other apps | Share the remaining capacity | Leave several GiB free | Desktop may use VRAM |

These are Kubernetes limits in CPU units, without core pinning. The worker's 12 GiB is host RAM. Leave headroom for the daemon and start small with GPU jobs. A 12 GB graphics card provides less than that to most jobs because of desktop processes, driver overhead and framework allocations. A Slurm GPU allocation does not evict host applications. Keep other host inference processes off this GPU. The cluster has no time slicing, MIG or competing Kubernetes GPU workloads. To accelerate the chat model later, add a separate inference GPU or schedule short inference runs through Slurm.

The kit uses K3s v1.36.8+k3s1, NVIDIA device plugin 0.20.0, Slinky charts 1.3.0 with Slurm 26.05, a chart-generated webhook certificate, Ollama 0.40.25 and qwen3:4b-instruct-2507-q4_K_M. The model is about 2.5 GB on disk. The context is capped at 4,096 tokens. Kubernetes requests local-path storage for the controller (2 GiB), worker /work (8 GiB) and model cache (6 GiB). These requests are sizing hints on local-path, not enforced disk quotas or backups. Images and the model are pulled on the workstation. Some upstream tags can change.

**Trust boundary.** Slinky's slurmd container runs privileged. The owner command wrapper enters the controller using the local administrator credential and is appropriate only for trusted scripts. Never give this wrapper, kubeconfig or privileged job access to untrusted users. The two containers in the chat pod run without a Kubernetes service account token, as a non-root user, with no host mounts. The model and web process listen on pod loopback. After the pull, a NetworkPolicy denies network traffic to and from that pod where the network policy controller enforces it. The only browser path is a loopback port-forward with a shared bearer key. Do not publish it to a LAN.

### Multi-user evolution

1. Add an authenticated user gateway with TLS, OIDC, individual sessions and request limits. Separate user Q&A from the operator view. Expose only read-only, owner-filtered Slurm queries via a broker. Authorize each query against the logged-in identity before returning job information. Keep model and cluster credentials outside prompts.
2. Introduce Slinky LoginSets with consistent UID/GID resolution and managed SSH access, a shared filesystem, SlurmDBD plus MariaDB, and accounts and QoS. Apply limits, fair share, audit trails and backups. Use separate compute hosts and validate workload isolation before accepting other people's code. No accounting history, sacct database, high availability or production tenant isolation is configured here.
3. For monitoring, test NVIDIA DCGM Exporter on your exact card before deploying Prometheus and Grafana. Consumer cards may expose fewer counters. Keep the lightweight host sampler as a fallback. On a supported fleet, evaluate GPU Operator for driver and device lifecycle management. Avoid installing a second device plugin.
4. If you need several agent frameworks, evaluate NVIDIA NeMo Fabric for adapters and telemetry. Use a separate policy-enforcing service for changes. A diagnostic agent can draft a change for review. Require an operator to approve the exact action, record the decision and verify the result. Never give an LLM cluster-admin.

## 4 · Optional AI job with NVIDIA Pyxis and Enroot

The default worker exercises CUDA directly. The optional Helm overlay switches the worker image so a batch script can launch a PyTorch container with srun. The overlay was rendered and schema-checked. Its runtime still needs testing on your driver and kernel. The example uses the CUDA 12.8 PyTorch runtime. Check that your driver and GPU support it. Allow substantial temporary space for image extraction on the worker, roughly 30 GiB extra as a starting budget. The image has about 4.45 GB of compressed layers.

Only switch when the queue is empty and after backing up /work. The change can recreate the worker and controller. The examples below assume the base lab. If you enabled [accounting](config/README.md), include `-f config/accounting.yaml` on both upgrades. Retain any other custom values. From the kit directory, in a dedicated terminal

```bash
export KUBECONFIG="$(./lab config)"
./lab slurm squeue
helm upgrade slurm oci://ghcr.io/slinkyproject/charts/slurm -n slurm \
  --version 1.3.0 -f config/slurm.yaml -f config/pyxis.yaml
./lab status
kubectl -n slurm get pod slurm-worker-gpu-0 -o 'jsonpath={.spec.containers[?(@.name=="slurmd")].image}'
```

Wait for the worker image to show slurmd-pyxis and the GPU node to return to idle. Submit `./lab submit examples/torch.sbatch` and retrieve the result with `./lab result JOB_ID`. The batch script runs its nested srun in the Pyxis-enabled worker. Enroot may require additional namespace or filesystem support. Avoid weakening workstation security settings to force compatibility. To return to the original worker after jobs finish, run

```bash
helm upgrade slurm oci://ghcr.io/slinkyproject/charts/slurm -n slurm \
  --version 1.3.0 --reset-values -f config/slurm.yaml
```

## 5 · Troubleshooting and removal

Use a dedicated terminal for administration. The private file printed by `./lab config` gives full cluster access. Do not paste its contents, tokens, private links or secrets into chat.

```bash
export KUBECONFIG="$(./lab config)"
sudo systemctl status k3s --no-pager
kubectl get nodes
kubectl get pods -A
kubectl get storageclass
kubectl get events -n slurm --sort-by=.metadata.creationTimestamp
kubectl describe pod -n slurm slurm-worker-gpu-0
kubectl logs -n slurm slurm-worker-gpu-0 -c slurmd --tail=60
```

| Symptom | First checks |
|---|---|
| K3s fails to start | Inspect `sudo journalctl -u k3s -n 80 --no-pager`. Check cgroup v2, working kernel modules after Arch upgrades, free disk space and address overlap. If installation stopped before copying credentials, resolve the cause, then use the existing cluster instructions. |
| DNS, webhooks or API requests time out | Inspect `sudo ufw status verbose` and `sudo journalctl -k --grep='UFW BLOCK' -n 30`. Check cni0 traffic and default pod/service ranges. Use scoped firewall rules matching observed drops. Do not expose the API or VXLAN port publicly. |
| Missing GPU runtime | Check `command -v nvidia-container-runtime`, then `sudo grep nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml`. K3s detects the runtime at startup. Restart K3s only when idle after fixing the toolkit. |
| Zero GPUs advertised | Check `kubectl -n nvidia-device-plugin logs ds/nvidia-device-plugin -c nvidia-device-plugin-ctr --tail=60` and host nvidia-smi. Check for an existing GPU plugin or stale driver. |
| Slurm worker pending or drained | Inspect pod events, PVC binding, GPU availability and `./lab slurm sinfo -R`. Compare `./lab slurm scontrol show nodes` with the advertised GPU. Diagnose before resuming. |
| GPU test fails with a busy queue | The tests wait up to 45 seconds to obtain the GPU. Rerun after scheduled work finishes. If nvidia-smi passes but CUDA fails, check architecture, driver, libcuda and /tmp execution permissions. |
| Assistant does not start | Check `kubectl -n hpc-chat logs deployment/desk -c model --tail=60`, available RAM, DNS and disk. If model storage was cleared after the network lock, review the manifest before temporarily removing only the local-only policy, then rerun `./lab assistant` to pull and restore the lock. |
| Private link stopped working | Rerun `./lab chat` after a pod restart. Check port 8787 and use the new full link. |
| Copied K3s credentials expired | Run `./lab refresh` after K3s renews its administrator credentials. This is only for an installer-created cluster. |

**Existing cluster.** The default setup is for a fresh host. Only if you already have a clean dedicated local K3s instance, create a private mode-600 copy of its kubeconfig and export `LAB_KUBECONFIG` with that absolute path in every lab session. The kit expects a loopback API, one node, local-path, the nvidia runtime, Kubernetes 1.35–1.37 and no pre-existing GPU or Slurm installation. It records the kube-system UID in the user's XDG state directory. Do not point it at a shared cluster or remote tunnel.

**Stop or remove.** End chat with Ctrl+C. To stop only the assistant, use `kubectl -n hpc-chat scale deployment/desk --replicas=0` in the dedicated admin terminal. Rerun `./lab assistant` to start it. To pause a dedicated cluster after checking the queue, stop the K3s service. K3s may leave containers running. Its `k3s-killall.sh` utility stops containers and resets K3s networking, so use it only on an idle dedicated installation. Start again with `sudo systemctl start k3s`.

For permanent removal, copy /work off the cluster and verify the backup first. For example, use `kubectl -n slurm cp -c slurmd slurm-worker-gpu-0:/work ./work-backup` if the container has tar. Preserve any controller state you require. On a dedicated service created here, the official `sudo /usr/local/bin/k3s-uninstall.sh` **deletes the local cluster and its local storage**. Never use that command on an existing or shared cluster. Remove the corresponding private state directory (normally ~/.local/state/omarchy-hpc) only after verifying the old cluster is gone. Host prerequisites are left installed.

## Validation and references

Run `python3 -B -m unittest discover -s tests -v` from the kit directory for offline checks. The build was checked with published Helm charts, Kubernetes schemas, Slinky CRD schemas, ShellCheck, a C compiler and NVIDIA's PTX assembler. The web client was tested with synthetic Slurm status. The two screenshots in section 2 show the live dashboard and a model response on the workstation. The [RTX 4070 run](#verified-run-on-an-rtx-4070) confirmed installation, Slurm-scheduled CUDA execution, CPU inference and GPU telemetry on Omarchy. The two-job experiment and the optional PyTorch exercise still need a live run on this workstation.

- [K3s NVIDIA runtime configuration](https://docs.k3s.io/advanced) and [network requirements](https://docs.k3s.io/installation/requirements)
- [Arch package for NVIDIA Container Toolkit](https://archlinux.org/packages/extra/x86_64/nvidia-container-toolkit/) and [NVIDIA Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin)
- [Slinky 1.3.0 installation guide](https://github.com/SlinkyProject/slurm-operator/blob/v1.3.0/docs/installation.md), [worker builder](https://github.com/SlinkyProject/slurm-operator/blob/v1.3.0/internal/builder/workerbuilder/worker_app.go) and [Pyxis guide](https://slinky.schedmd.com/slurm-operator/main/usage/pyxis.html)
- [OpenSSH local forwarding](https://man.openbsd.org/ssh.1#L), [kubectl port-forward](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_port-forward/) and [Kubernetes CPU and memory limits](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)
- [Slurm GRES](https://slurm.schedmd.com/gres.html), [queue reasons](https://slurm.schedmd.com/job_reason_codes.html), [squeue fields](https://slurm.schedmd.com/squeue.html) and [job accounting](https://slurm.schedmd.com/accounting.html)
- [Qwen3 4B quantized model](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M) and [Ollama local mode](https://docs.ollama.com/faq)
- [NVIDIA GPU Operator support matrix](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/platform-support.html), [DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter) and [NeMo Fabric](https://github.com/NVIDIA/NeMo-Fabric)

[desk-home]: docs/images/slurm-desk.webp
[desk-answer]: docs/images/queue-answer.webp
