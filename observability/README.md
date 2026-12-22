# Prometheus and Grafana

The exporter uses the existing filtered collector and works without a model. The example assumes Prometheus and Grafana are already installed on the workstation and listening on loopback. In a container, loopback points to that container. Keep these endpoints private.

## Collect and graph

From the repository root on the enrolled host, run `./lab metrics`. With [Slurm accounting](../config/README.md) configured, use `./lab metrics --accounting` instead to include failed jobs. Keep this terminal open. Use Ctrl+C to stop the collector.

In another terminal, wait for the first sample, then run

```bash
curl --fail http://127.0.0.1:9789/metrics
promtool check config observability/prometheus.yml
promtool check rules observability/alerts.yml
prometheus --config.file=observability/prometheus.yml \
  --web.listen-address=127.0.0.1:9090 \
  --storage.tsdb.path="${XDG_STATE_HOME:-$HOME/.local/state}/omarchy-hpc/prometheus" \
  --storage.tsdb.retention.time=7d
```

If you already run [Prometheus](https://prometheus.io/docs/prometheus/latest/configuration/configuration/), merge the scrape job and rule file into your configuration. Visit the targets page and check that `up{job="clusterforge"}` is 1. Configure a Grafana Prometheus data source pointing to `http://127.0.0.1:9090`. In Grafana, [import](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/import-dashboards/) [dashboard.json](dashboard.json) and select that source.

Try `./lab burn 120` while watching the GPU allocation, utilization, queue depth, memory and temperature. Compare with the [sleeping allocation](../README.md#run-the-two-job-experiment). A failed or missing sensor produces a gap. A successful empty queue reports zero. The exporter waits 15 seconds between collection cycles and returns HTTP 503 until it has a sample within 100 seconds. Requests only read the cached data.

[Alert rules](alerts.yml) cover exporter downtime, a continuous backlog, low utilization while allocated and recent failures. A backlog can involve several different jobs. Check the Prometheus Alerts page. Sending notifications requires separate Alertmanager configuration. The optional failures panel counts failed, out-of-memory, timed-out, node-failed or boot-failed job allocations from `sacct` over the previous hour. Without accounting it stays empty.

## Optional NVIDIA DCGM Exporter

Use the [NVIDIA setup guide](https://docs.nvidia.com/datacenter/dcgm/latest/learn/getting-started-for-system-administrators/configure-prometheus-for-dcgm-exporter.html) on a supported host. Bind it to loopback, verify `curl --fail http://127.0.0.1:9400/metrics` and check for usable `DCGM_FI_DEV_GPU_UTIL` readings. Uncomment the `dcgm` job in [prometheus.yml](prometheus.yml), check the file again and reload Prometheus. Compare that series with `clusterforge_gpu_utilization_percent`. The dashboard uses host readings so it still works when the card lacks DCGM counters. Installing a second GPU device plugin is unnecessary.
