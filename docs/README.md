# ClusterForge progress

[Architecture diagram](../README.md#3--architecture-and-sizing) · [Tools, model routes and monitoring](architecture.md) · [Slurm and Run:ai comparison](runai.md)

The original [workstation report](../README.md#verified-run-on-an-rtx-4070) covers K3s, Slinky, NVIDIA GPU visibility, CUDA calculations, monitoring, CPU inference and the browser dashboard. The following checklist separates code you can try now from live validation.

| Available in the repository | Next check on your equipment |
|---|---|
| [Terminal chat and custom agents](../agents/README.md) | Compare demo and live evidence. Ask about an idle queue, a pending job and missing telemetry. |
| [Sustained CUDA](../examples/README.md) | Run `./lab burn 120` and compare GPU activity with the sleeping allocation. |
| [One-GPU model inference](runai.md) | Verify Ollama reports full GPU placement under Pyxis, then test Run:ai in an isolated development setup. |
| [Slurm vLLM and NemoClaw with OpenShell](nemoclaw.md) | Check Qwen3 startup on the RTX 4070, a direct CLI reply, then a sandbox reply. Confirm the GPU is released after cancellation. |
| [Prometheus exporter and Grafana dashboard](../observability/README.md) | Review alerts, retention and which DCGM counters the card exposes. |
| [PyTorch training and Run:ai Job renderer](../examples/README.md#compare-schedulers) | Verify loss decreases under Pyxis. Compare with a separate Run:ai project using the same GPU type. |
| [SlurmDBD overlay](../config/README.md) | Prepare MariaDB, check both exit codes and test restoring job history. |
| [Switchyard and LangSmith](../assistant/README.md) | Compare both local routes and check a metadata trace with synthetic input. |
| [Audit policy and reader Role](../config/README.md#security-and-auditing) | Check access, API audit events and retention on a dedicated lab. |

## Later experiments

- Compare Run:ai project quotas, priorities and fair sharing. Evaluate fractional allocation and preemption only on compatible dedicated resources.
- Score agent answers against known cases, then test automatic routing and fallback policies with synthetic input. Consider LangGraph when a workflow needs persistent steps or approval checkpoints.
- Add centralized logs, image and dependency scanning, policy enforcement, secret rotation and correlated event IDs before expanding access. Any future cluster write action needs a separate permission check, human approval of the exact action and an audit record. ClusterForge profiles are read-only. OpenClaw can change its own sandbox files.
