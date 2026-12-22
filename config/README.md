# Optional accounting and audit settings

Run examples from the repository root on the dedicated workstation. The default `./lab up` keeps Slurm accounting disabled. It does not install MariaDB, Run:ai, Switchyard, LangSmith or a separate monitoring stack.

## Slurm job history

Before changing Helm values, check `./lab check`, wait for an idle queue, back up the worker and controller volumes and record the current Helm revision and values. Treat values and backups as private. Changing the controller or worker can disrupt jobs.

1. Prepare a compatible MariaDB service in `slurm` following the [Slinky installation guide](https://github.com/SlinkyProject/slurm-operator/blob/v1.3.0/docs/installation.md). The [overlay](accounting.yaml) expects service `mariadb` on port 3306, database `slurm_acct_db`, user `slurm` and Secret `mariadb-password` with key `password`. Provide persistent storage and test a backup restore. Use a dedicated database user. Keep credentials out of Git and Helm command lines.
2. Check the active release and render the [1.3.0 chart](https://raw.githubusercontent.com/SlinkyProject/slurm-operator/v1.3.0/helm/slurm/values.yaml). Retain any existing overrides, including `-f config/pyxis.yaml` if you already use Pyxis. Include `-f config/accounting.yaml` on future upgrades to keep accounting enabled.
3. After checking the service, Secret and overrides, apply the upgrade in an idle maintenance window.

```bash
export KUBECONFIG="$(./lab config)"
./lab check
./lab slurm squeue
helm history slurm -n slurm
kubectl -n slurm get service mariadb
kubectl -n slurm get secret mariadb-password -o name
helm template slurm oci://ghcr.io/slinkyproject/charts/slurm --version 1.3.0 \
  -n slurm -f config/slurm.yaml -f config/accounting.yaml | grep -E '^kind:|accountingRef:'
```

The following example assumes the **base** worker and no custom overrides.

```bash
helm upgrade slurm oci://ghcr.io/slinkyproject/charts/slurm --version 1.3.0 \
  -n slurm -f config/slurm.yaml -f config/accounting.yaml
./lab status
```

Wait for SlurmDBD and the controller to be ready. Submit a known success and a deliberate exit code 7. Check both IDs after they leave the queue.

```bash
./lab submit examples/gpu.sbatch
./lab slurm sbatch -p gpu --chdir=/work --output=/work/gpu-%j.out --wrap='exit 7'
./lab slurm sacct -X -S today -o JobID,State,ExitCode,Elapsed,AllocTRES
```

Expect `COMPLETED 0:0` and `FAILED 7:0`. Use [sacct](https://slurm.schedmd.com/sacct.html) to review job records. Start `./lab metrics --accounting` for recent failure counts. To disable accounting, review saved values and restore the prior configuration during another idle window. Preserve the database and its Secret.

## Security and auditing

The lab is intended for a single owner. The wrapper uses administrator credentials and the Slurm worker is privileged. Never grant other users access to the wrapper, the model endpoint, or the kubeconfig. The desk runs without a service account token and uses a [network policy](lock.yaml) after model download. Check that your cluster actually enforces it.

- [desk-reader.yaml](desk-reader.yaml) defines a namespace Role for a trusted human to inspect pods and the desk deployment. It has no binding. Review pod metadata exposure before granting it. It excludes Secret access, logs, exec and port-forward. Keep it separate from the assistant.
- [audit-policy.yaml](audit-policy.yaml) is a **Kubernetes API server file**. Do not apply it through kubectl. It records metadata for the lab namespaces and selected changes elsewhere. Metadata may contain request URIs, including exec arguments. Keep secrets out of commands and restrict access to audit logs.
- [CLI audit and LangSmith](../assistant/README.md#audit-and-optional-langsmith-tracing) capture a different layer. Job history, Kubernetes requests and CLI traces have separate identifiers. Compare UTC timestamps and actor information where available. There is no automatic cross-system identity correlation.

For K3s, review the [hardening guide](https://docs.k3s.io/security/hardening-guide) and [Kubernetes audit levels](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/). Have the administrator install the policy at `/var/lib/rancher/k3s/server/audit.yaml` with restrictive permissions and a private logs directory. Merge the following into the existing K3s server configuration, preserving existing arguments. This example rotates locally with a seven-day age limit and a maximum of five backups.

```yaml
kube-apiserver-arg:
  - audit-policy-file=/var/lib/rancher/k3s/server/audit.yaml
  - audit-log-path=/var/lib/rancher/k3s/server/logs/audit.log
  - audit-log-maxage=7
  - audit-log-maxbackup=5
  - audit-log-maxsize=50
```

After a planned K3s restart, run `./lab status` and verify a recent metadata event for a pod list in `slurm`. Check that the event omits response bodies. Forward logs to access-controlled storage if you need tamper resistance. CLI audit files require a separate rotation policy. LangSmith data follows your workspace's retention settings.
