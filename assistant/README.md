# Terminal assistant

Run all `./lab` examples from the repository root. The terminal client uses Python 3.10+ and the standard library. LangSmith is optional.

## On the Omarchy workstation

For a new cluster, follow [first run](../README.md#1--first-run). On an existing installation, run `./lab assistant` after updating the checkout so the pod understands terminal requests. Reopen browser links if the deployment restarts. The CPU model can answer while Slurm owns the GPU.

```bash
./lab ask "What does --gres=gpu:1 mean?"
./lab ask --agent queue "Why is the second job waiting?"
./lab llm --agent gpu
```

Use `/clear` to forget prior questions and `/exit` or Ctrl+D to leave. Chat includes excerpts from the last two exchanges in memory. Each turn samples fresh evidence. `./lab ask` starts fresh, writes the answer to stdout and evidence to stderr. For private questions, prefer interactive input to a command that may enter shell history. To send a **reviewed and redacted** file via stdin, use `./lab ask --agent batch - < reviewed-script.txt`. Questions are limited to 1,800 characters.

| Command | Purpose |
|---|---|
| `./lab ask --help` | List terminal options |
| `./lab agents list` | See built-in and personal profiles |
| `./lab ask --context none "Explain Slurm GRES"` | Skip measurements, still use the in-cluster desk |
| `./lab ask --context demo --agent queue --preview` | Inspect a fictional example without any cluster or LLM |
| `./lab ask --agent pods --preview` | Inspect the live aggregate data before inference |
| `./lab health` / `./lab ops` | Run rules alone or add a structured model review |
| `./lab chat` | Start the existing browser dashboard |

[Create a profile](../agents/README.md) to select readers and conditional follow-ups. Terminal profiles are separate from the browser. The desk accepts messages via a fixed `kubectl exec` command with JSON on stdin. It has no facility to execute model output. Only the trusted workstation owner should use this wrapper.

## On a Mac or another laptop

Start a trusted [Ollama](https://docs.ollama.com/api/chat) service on `127.0.0.1:11434`, then use a model from `ollama list`. To use the default model, download it once. It requires several GB of disk space.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
./lab llm --backend ollama
./lab ask --backend ollama --context demo --agent queue "Why is there a wait?"
```

For a different installed model, add `--model MODEL_TAG`. The direct Ollama request asks for CPU inference. Host backends default to `--context none`. To include real lab data, run on the enrolled host with `--context live`. An SSH session into that host can also use the default desk. No cluster is required on the laptop.

## Optional vLLM and OpenShell

Follow the [Omarchy setup and shutdown guide](../docs/nemoclaw.md) to start the Slurm job and leave `./lab vllm connect` running on the workstation. Then use a second terminal.

```bash
./lab vllm check
./lab llm --backend vllm
./lab ask --backend vllm --agent queue --context demo "Why is this job waiting?"
```

The vLLM backend uses `clusterforge-qwen` on `127.0.0.1:18000` and defaults to no live evidence. It supports personal profiles and optional metadata tracing. The CPU desk remains the default.

After the optional NemoClaw setup, `./lab nemo ask "Reply with a short greeting."` invokes OpenClaw inside OpenShell. This separate agent can retain history and use sandbox tools. It has no ClusterForge evidence readers or CLI tracing.

## Optional NVIDIA NeMo Switchyard

Use an isolated local evaluation environment with [Switchyard's server](https://docs.nvidia.com/nemo/switchyard/reference/runner-configuration-toml) and an Ollama instance you control. [The example TOML](../config/switchyard.toml) maps `clusterforge` and `quick` to two local models via [Ollama's compatible endpoint](https://docs.ollama.com/api/openai-compatibility). Edit the target IDs to match `ollama list` or pull both models first. Serve the router on loopback in a separate terminal.

```bash
ollama pull qwen3:1.7b
switchyard-server --config config/switchyard.toml --dry-run
switchyard-server --config config/switchyard.toml --host 127.0.0.1 --port 4000
```

Run the same case through both routes.

```bash
./lab ask --backend switchyard --context demo --agent queue "Why is there a wait?"
./lab ask --backend switchyard --model quick --context demo --agent queue "Why is there a wait?"
```

Compare latency and whether each answer distinguishes Slurm ownership from memory. These are explicit route choices. There is no automatic fallback or external provider in the sample. Switchyard can forward data to its configured upstreams. Verify those upstreams and logging before enabling live context. Keep host inference off the lab GPU while doing comparisons. The isolated desk never connects to the host router.

## Audit and optional LangSmith tracing

Every `./lab ask` or `./lab llm` turn and preview that reaches evidence collection writes a JSON line to `${XDG_STATE_HOME:-$HOME/.local/state}/omarchy-hpc/agent-audit.jsonl`. It includes a run ID, timestamps, profile name, backend, context, reader names and outcome. Treat names as metadata and avoid secrets in them. No prompt, response, raw evidence or API key goes in this file. Rotate it according to your retention needs. It is editable by its owner and excludes setup errors, browser chat, `./lab nemo`, shell commands and direct Kubernetes activity.

For optional [LangSmith tracing](https://reference.langchain.com/python/langsmith/client/Client/create_run), use a virtual environment with `python3 -m pip install langsmith` and set `LANGSMITH_API_KEY` through your secret manager. Verify the SDK destination and workspace first. Only `--langsmith` requests an export.

```bash
./lab ask --agent queue --context demo --langsmith "What does Resources mean?"
```

Look for `ClusterForge CLI` in the `ClusterForge` project. Match its ID to the local record. The explicit payload includes timing, backend, context, reader names and outcome. The SDK may add runtime metadata. Export failure prints a warning and preserves the local answer. Use [Kubernetes audit logging](../config/README.md) for API activity. The CLI never automatically submits, cancels or changes a job.
