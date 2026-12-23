# Run vLLM and an OpenShell agent on the RTX 4070

[See how CLI and OpenClaw requests reach vLLM](architecture.md#models-and-agents)

Run these commands from the ClusterForge root on **Omarchy x86_64** as the workstation owner. The default `./lab llm` and web desk still run on CPU. The new paths share one time-limited Slurm job.

| To use | What to run after connecting | What reaches the model |
|---|---|---|
| Interactive GPU chat | `./lab llm --backend vllm` | Your messages, the profile and short chat history |
| A read-only ClusterForge profile | `./lab ask --backend vllm --agent queue --context live "Why is my job waiting?"` | Your question and the selected aggregate readings |
| OpenClaw in an OpenShell sandbox | `./lab nemo ask "Reply with a short greeting."` | The sandbox agent's conversation and tool context |

You can use vLLM alone. For the sandbox too, do the one-time NemoClaw setup **before** reserving GPU time. This path uses local inference with no hosted model key, Run:ai installation or Dynamo service. The GPU, Pyxis runtime and first agent reply still need verification on the workstation.

If you copied the prepared archive to `~/Downloads`, extract it in a fresh directory. An existing checkout with these changes can skip extraction.

```bash
tar -xzf ~/Downloads/ClusterForge-nemoclaw-vllm.tar.gz
cd ClusterForge-nemoclaw-vllm
./lab help
```

## 1. Check the worker

```bash
./lab status
./lab slurm squeue
nvidia-smi
df -h /var/lib/rancher
```

Use the [Pyxis and Enroot instructions](../README.md#4--optional-ai-job-with-nvidia-pyxis-and-enroot) if your worker is still on the stock image. Switching overlays can restart the worker. Back up `/work`, wait for an empty queue and preserve any existing Helm overrides, including accounting. Verify `./lab submit examples/torch.sbatch` produces `PASS` with `./lab result JOB_ID` before continuing.

Allow extra space for the vLLM image, Enroot extraction, model weights and Docker images. Start with **50 GiB or more of extra free space** as an estimate and check the filesystems holding both runtimes. The [model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507-FP8) alone uses about 5.2 GB. Ensure the `hpc-work` volume has room. Close other host GPU inference processes. The display still consumes some VRAM.

## 2. Optional one-time NemoClaw setup

Skip to [start vLLM](#3-start-vllm) for CLI chat only. To inspect the proposed YAML on a Mac or Linux machine, run `./lab nemo config`. This saves a per-machine deployment UUID locally. It makes no network requests.

On Omarchy, use the local **Docker Engine** at `unix:///var/run/docker.sock`. K3s uses containerd and does not provide this Docker socket. If Docker is missing on an up-to-date Omarchy system, install it with `sudo pacman -S --needed docker` and start it with `sudo systemctl start docker.service`. Check that your normal account can access the daemon. [Docker socket access is equivalent to root](https://docs.docker.com/engine/install/linux-postinstall/). Keep it limited to the trusted operator. Do not give the sandbox the socket.

```bash
docker --host unix:///var/run/docker.sock version
ip route
./lab nemo install
./lab nemo config
./lab nemo plan
```

Check that `172.30.110.0/24` is free before the first plan. The wrapper uses this private Docker subnet for the gateway and the model connection. Check LAN, VPN and Docker networks for overlap. If needed, change `NETWORK` in [inference_bridge.py](../assistant/inference_bridge.py) to a free private IPv4 `/24` before the first plan. The generated YAML and listener will both use its first host address.

`install` downloads the [NemoClaw v0.1.1 Linux bundle](https://github.com/NVIDIA/NemoClaw/releases/tag/v0.1.1), checks its SHA-256 before extraction, and pulls the corresponding OpenClaw image by digest. It uses the bundled OpenShell client. There is no global CLI install. If GHCR requires authentication, use your existing Docker credential manager and retry.

Review the saved YAML and the plan, especially deferred checks, advisories and proposed replacements. A fresh gateway can defer checks until apply. Resolve unexpected changes or failures first. The [template](../config/nemoclaw.yaml.in) requests a managed gateway and one isolated `assistant` sandbox with two CPU cores and 4 GiB of RAM. It specifies an external model endpoint served by this workstation.

```bash
./lab nemo apply
./lab nemo status
```

Expect the `assistant` sandbox in the OpenShell listing. A successful apply confirms provisioning. Verify the model and agent separately below. Subsequent sessions can reuse the deployment.

## 3. Start vLLM

In terminal 1, submit the [batch job](../examples/vllm.sbatch). Copy the numeric job ID from the output.

```bash
./lab vllm start
./lab slurm squeue
```

Once the job runs, replace `JOB_ID` with that number. The initial download can take several minutes. Check the log again until vLLM reports application startup complete.

```bash
./lab result JOB_ID
./lab vllm connect
```

**Leave terminal 1 open.** The tunnel forwards `127.0.0.1:18000` to the worker's loopback listener. Other local processes on the workstation can access it. Keep the lab single-owner. Do not publish the vLLM port on the LAN.

The job runs [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) with a pinned Qwen3-4B-Instruct-2507-FP8 revision under the name `clusterforge-qwen`. It requests one GPU for up to **90 minutes**, including startup. It budgets 80% of the card for vLLM, uses eager mode, an FP8 KV cache, a 32,768-token context window and one active sequence. These are starting settings for the 12 GB card. Slurm holds the **whole GPU** for the job even between questions. Weights persist under `/work/forge-vllm`.

## 4. Verify a reply

In terminal 2, from the same repository on Omarchy, first check the served model name and then ask a real question.

```bash
./lab vllm check
./lab ask --backend vllm "What is a Slurm job?"
./lab llm --backend vllm
```

Use `/exit` to leave chat. For an agent comparison, run these one at a time.

```bash
./lab ask --backend vllm --agent queue --context demo "Why is this GPU job waiting?"
./lab nemo ask "Reply with a short greeting."
```

The first question uses a fictional queue. Replace `demo` with `live` for the current lab. The second command needs step 2. A successful short reply verifies the full OpenShell path. Try `./lab nemo ask -` to read a single reviewed prompt from stdin, finishing with Ctrl+D. Use short inputs, up to 1,800 characters.

### What the sandbox can reach

- ClusterForge CLI profiles use the usual [metadata audit and optional LangSmith export](../assistant/README.md#audit-and-optional-langsmith-tracing). They default to no lab readings on vLLM. No model response is executed by the CLI.
- OpenClaw is a separate agent. It can use its own sandbox tools and retain files and conversation history. The configuration gives it no host directory, Kubernetes credentials, Slurm client access or general internet grant. `./lab nemo ask` does not send a ClusterForge snapshot or use the CLI's LangSmith integration. Keep secrets out of questions.
- During `nemo ask`, a temporary HTTP listener on `172.30.110.1:18001` accepts the configured Docker subnet and checks a random bearer credential. [OpenShell substitutes the credential](https://github.com/NVIDIA/NemoClaw/blob/v0.1.1/docs/agents-inference/inference.md). The relay forwards only `GET /v1/models` and `POST /v1/chat/completions` to the loopback tunnel without forwarding client credentials. The bridge uses plaintext HTTP. Use it only with trusted local infrastructure. The listener closes when the invocation ends.
- Keep `${XDG_STATE_HOME:-$HOME/.local/state}/omarchy-hpc/nemoclaw` private. It holds the bundle, deployment identity, generated key, YAML, apply result and gateway state. Preserve the entire directory for [recovery](https://github.com/NVIDIA/NemoClaw/blob/v0.1.1/docs/build-deploy/usage.md#updates-and-recovery). Keep it out of Git.

## 5. Stop or troubleshoot

Press Ctrl+C in terminal 1 to close the tunnel. **Cancel the job separately** to release the GPU before the time limit.

```bash
./lab slurm scancel JOB_ID
./lab slurm squeue
```

| Symptom | First check |
|---|---|
| Job stays pending | Check `./lab slurm squeue` and `./lab slurm sinfo -N -l`. Check available CPUs and memory as well as the GPU. |
| Image import or model download fails | Inspect `./lab result JOB_ID`, disk space, worker egress to Docker Hub and Hugging Face, and the Pyxis smoke test. |
| vLLM runs out of memory | Check desktop VRAM and worker RAM. Try `--max-model-len 16384` in the batch file for a shorter context and submit a new job. Large sandbox prompts may then exceed the context window. |
| Model check fails | Confirm the job is still running and listening before restarting `./lab vllm connect`. Make sure port 18000 is unused before starting the tunnel. |
| CLI works but OpenClaw fails | Check `./lab nemo status`, `ip route`, the private bridge address, port 18001 and local firewall rules. Keep the firewall enabled. Check [native diagnostics](https://github.com/NVIDIA/NemoClaw/blob/v0.1.1/docs/observability/troubleshooting.md) before repeating a prompt that could have changed files. |

You can keep the sandbox between jobs. To retire it, save any needed sandbox files first. Run `./lab nemo plan --destroy` and review a complete preview. Only then run `./lab nemo destroy --confirm`. This removes the sandbox, workspace, conversation history and managed gateway. It leaves local state, cached images, retained gateway storage and the Slurm model cache. See [NVIDIA's removal guide](https://github.com/NVIDIA/NemoClaw/blob/v0.1.1/docs/get-started/first-deployment.md#previewing-and-removing-the-deployment).
