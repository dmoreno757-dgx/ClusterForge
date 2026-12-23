# ClusterForge architecture and tools

[Workstation overview](../README.md#3--architecture-and-sizing) · [GPU scheduling](#gpu-scheduling-and-storage) · [Models and agents](#models-and-agents) · [Monitoring and audit](#monitoring-and-audit)

**Solid arrows** follow the base lab. **Dotted arrows** require an optional service, overlay or command flag. These diagrams describe the repository configuration. See the [workstation results](../README.md#verified-run-on-an-rtx-4070) and [validation checklist](README.md) for what has run on the RTX 4070.

## GPU scheduling and storage

Kubernetes assigns the card to one worker pod. Inside that pod, Slurm decides which job can use the card. This explains how a job can be waiting even when `nvidia-smi` shows plenty of free memory.

```mermaid
flowchart TB
  accTitle: How a job reaches the RTX 4070
  accDescr: Slinky manages the Slurm controller and worker on K3s. Kubernetes allocates one GPU to the worker. The controller schedules one GPU job at a time. The worker can run CUDA directly or launch a container using Pyxis and Enroot.
  submit["./lab submit<br/>kubectl exec"] -->|sbatch| ctl["Slurm controller<br/>slurmctld"]
  helm["Helm"] -->|installs| op["Slinky operator"]
  helm -->|installs| plugin
  plugin["NVIDIA device plugin"] -->|advertises one GPU| k3s["K3s · containerd"]
  op -->|manages| ctl
  op -->|manages| worker["Slurm worker pod<br/>slurmd"]
  k3s -->|allocates one GPU| worker
  ctl -->|schedules job| worker
  worker -->|CUDA| card["GeForce RTX 4070<br/>12 GB VRAM"]
  worker -->|reads and writes| work[("/work · hpc-work<br/>Logs and weights")]
  worker -.->|srun| pyxis["Pyxis + Enroot<br/>PyTorch · Ollama · vLLM"]

  classDef infra fill:#e0efff,stroke:#377db4,color:#113a60
  classDef gpu fill:#dcfce7,stroke:#168357,color:#134e36
  classDef data fill:#fff1cd,stroke:#b47a10,color:#633901
  class helm,op,plugin,k3s,submit infra
  class ctl,worker,card,pyxis gpu
  class work data
```

| Tools | Role on Omarchy | Inspect or try |
|---|---|---|
| Bash, Python, kubectl and Helm | The [lab wrapper](../lab) checks the enrolled cluster, installs charts and runs operator commands. | `./lab doctor` and `./lab status` |
| K3s, containerd, NVIDIA Container Toolkit and device plugin | The toolkit connects containers to the host driver. The [plugin](../config/device.yaml) advertises the card to Kubernetes. | `./lab test` |
| Slinky and Slurm | The [operator](../config/operator.yaml) maintains the [controller and worker](../config/slurm.yaml). Slurm tracks the GPU as one resource, `gpu:1`. | `./lab slurm squeue` and `./lab slurm sinfo` |
| CUDA, Pyxis and Enroot | The base worker runs [CUDA](../examples/cuda.c). The [optional overlay](../config/pyxis.yaml) lets `srun` launch [container workloads](../examples/README.md). | `./lab cuda` or `./lab burn 60` |
| K3s local-path storage | Separate volumes hold controller state, worker files and CPU model weights. The vLLM job caches weights in `/work/forge-vllm`. | `./lab result JOB_ID` |

**Separate experiment — NVIDIA Run:ai.** The [workload renderer](../examples/workload.py) can also produce a Kubernetes Job for `runai-scheduler`. That requires a [separate Run:ai setup](runai.md) and a project. Release the GPU from Slurm before using it there. An idle Slurm queue still leaves the card assigned to the worker pod.

## Models and agents

Follow one request from the terminal. The `--backend` flag selects one route. OpenClaw has its own workspace and tools, and shares the serving job with the vLLM CLI route.

```mermaid
flowchart TB
  accTitle: Model selection and the OpenShell sandbox
  accDescr: The CLI defaults to the CPU desk. It can select host Ollama directly or through Switchyard, or use a local tunnel to vLLM. NemoClaw invokes OpenClaw in a Docker-hosted OpenShell sandbox. Its temporary authenticated relay uses the same vLLM tunnel.
  terminal["./lab ask or ./lab llm"] -->|--agent| profile["Built-in or personal<br/>JSON profile"]
  profile -->|instructions and evidence| cli["assistant/cli.py<br/>Model selection"]
  cli -->|desk| desk["K3s · hpc-chat<br/>Python desk"]
  desk --> cpu["Pod Ollama<br/>Qwen3 4B Q4 · CPU"]
  cli -.->|switchyard| router["NeMo Switchyard<br/>127.0.0.1:4000"]
  router -.->|clusterforge or quick| local["Host Ollama<br/>127.0.0.1:11434"]
  cli -.->|ollama| local
  cli -.->|vllm| tunnel["kubectl port-forward<br/>127.0.0.1:18000"]
  nemo["./lab nemo ask<br/>NemoClaw"] -.->|Fabric invocation| box["Docker · OpenShell<br/>OpenClaw sandbox"]
  box -.->|model request| relay["Temporary relay<br/>172.30.110.1:18001"]
  relay -.-> tunnel
  tunnel -.-> gpu["Slurm · vLLM<br/>Qwen3 4B FP8 · GPU"]

  classDef chat fill:#e0efff,stroke:#377db4,color:#113a60
  classDef agent fill:#f0e9ff,stroke:#8460ba,color:#46287a
  classDef compute fill:#dcfce7,stroke:#168357,color:#134e36
  class terminal,profile,cli,desk,cpu,local,router chat
  class nemo,box,relay agent
  class tunnel,gpu compute
```

| Choose this path | What it uses | Command |
|---|---|---|
| Default CPU desk | [Python and Ollama](../config/chat.yaml) share a pod. The CLI sends messages through `kubectl exec`. | `./lab llm` |
| Personal assistant | A [JSON profile](../agents/README.md) picks instructions and read-only measurements. Use `--preview` to see what would be sent. | `./lab agents new my-helper --from queue` |
| Local model comparison | [Switchyard](../config/switchyard.toml) selects a model on the host Ollama server. Direct host access uses `--backend ollama`. | `./lab llm --backend switchyard --model quick` |
| Interactive GPU inference | [vLLM](../examples/vllm.sbatch) serves `clusterforge-qwen` over the [worker tunnel](nemoclaw.md#3-start-vllm). The job reserves the whole card until it ends. | `./lab llm --backend vllm` |
| Isolated agent | [NemoClaw](../assistant/nemo.py) provisions [OpenShell and OpenClaw](../config/nemoclaw.yaml.in). The [relay](../assistant/inference_bridge.py) listens only during a question. | `./lab nemo ask "Say hello"` |

**What the model receives.** The desk defaults to live evidence. The other CLI backends default to no readings. Use `--context demo` for a fictional queue or `--context live` to send selected measurements. The sandbox receives no ClusterForge snapshot, kubeconfig or host directory. It can retain its own files and history.

## Monitoring and audit

The host reads three sources independently. Compare GPU ownership from Slurm with actual use from `nvidia-smi`. For example, an idle vLLM server can hold the only GPU while utilization is close to zero.

```mermaid
flowchart TB
  accTitle: Measurements, dashboards and audit records
  accDescr: Slurm, Kubernetes and NVIDIA readings feed the local monitor, which provides desk snapshots and optional Prometheus metrics. Grafana queries Prometheus. CLI turns produce local audit metadata with optional LangSmith export. Slurm accounting can supply recent failure counts.
  slurm["Slurm<br/>squeue · sinfo · scontrol"] --> readers["monitor.py<br/>Filtered readings"]
  pods["K3s · kubectl<br/>Pod health"] --> readers
  smi["nvidia-smi<br/>VRAM · load · temperature"] --> readers
  readers -->|chat and ops| desk["Private CPU desk"]
  desk -->|kubectl port-forward| browser["Browser dashboard<br/>127.0.0.1:8787"]
  readers -->|selected evidence| cli["CLI profiles<br/>ask and llm"]
  cli --> audit[("Local metadata<br/>agent-audit.jsonl")]
  cli -.->|--langsmith| smith["LangSmith<br/>Run metadata"]
  readers -.->|./lab metrics| export["metrics.py<br/>127.0.0.1:9789"]
  history["SlurmDBD · MariaDB<br/>sacct"] -.->|failure count| export
  export -.->|scraped by| prom["Prometheus<br/>Rules and time series"]
  dcgm["DCGM Exporter"] -.->|extra counters| prom
  prom -.->|data source| graf["Grafana dashboard"]

  classDef chat fill:#e0efff,stroke:#377db4,color:#113a60
  classDef data fill:#fff1cd,stroke:#b47a10,color:#633901
  classDef record fill:#f0e9ff,stroke:#8460ba,color:#46287a
  class desk,browser,cli chat
  class slurm,pods,smi,readers,export,prom,dcgm,graf data
  class audit,smith,history record
```

| Question | Tool and data | Where to look |
|---|---|---|
| What is happening now? | [Host readers](../monitor.py) gather job counts, worker state, pod health and GPU readings. The browser uses a private `kubectl port-forward`. A laptop can use an SSH tunnel. | `./lab health` or [open the dashboard](../README.md#open-the-dashboard-from-a-laptop) |
| How did usage change? | [Prometheus](../observability/prometheus.yml) scrapes the [exporter](../metrics.py) and evaluates [alerts](../observability/alerts.yml). [Grafana](../observability/dashboard.json) plots those measurements. DCGM is optional where counters are available. | [Set up metrics](../observability/README.md) |
| Did a job finish? | With [accounting enabled](../config/README.md#slurm-job-history), SlurmDBD stores job records in MariaDB. The exporter can count recent failures using `sacct`. | `./lab slurm sacct` or `./lab metrics --accounting` |
| Which CLI requests ran? | [Local audit and optional LangSmith](../assistant/README.md#audit-and-optional-langsmith-tracing) record metadata for `ask` and `llm`. They omit prompts and answers. Browser and OpenClaw sessions are outside this log. | `./lab ask --help` |
| Which Kubernetes calls occurred? | The optional [API audit policy](../config/audit-policy.yaml) records selected Kubernetes events. The [reader Role](../config/desk-reader.yaml) is a separate permissions template for a human operator. | [Review access and audit settings](../config/README.md#security-and-auditing) |
