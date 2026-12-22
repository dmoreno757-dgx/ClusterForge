# Create your own ClusterForge agent

Start with the queue investigator. It checks job counts, then reads worker state and GPU data only if it finds pending work. That is a useful pattern for building your own diagnostics without giving a model a shell.

```bash
./lab agents list
./lab agents show queue
./lab agents new my-helper --from queue
```

The last command prints the file to open in VS Code. It lives under `$XDG_CONFIG_HOME/clusterforge/agents` or `~/.config/clusterforge/agents`. Existing files and built-in names are protected. Pick a lowercase name starting with a letter, up to 40 letters, digits, underscores or hyphens.

## Example task

Suppose your teammate thinks free VRAM guarantees their job can start. Replace the contents of your new profile with this JSON and save it.

```json
{
  "instructions": "Explain the queue in three short lines. Give the observed reason, compare GPU ownership with free VRAM, and point out one missing fact. Never estimate a start time.",
  "read": ["jobs"],
  "when_pending": ["slurm_gpus_allocated", "gpu"]
}
```

First check what the agent would read. The demo should show one waiting job, one allocated GPU and 11,040 MiB free. You should see no worker or namespace records.

```bash
./lab agents show my-helper
./lab ask --agent my-helper --context demo --preview
```

With the [desk installed](../README.md#1--first-run), ask the model to interpret the same fictional case. Then try a live question.

```bash
./lab ask --agent my-helper --context demo "Can the waiting job start now?"
./lab ask --agent my-helper "What is blocking the queue?"
./lab llm --agent my-helper
```

For a laptop, add `--backend ollama --model MODEL_TAG` and use `--context demo`. [Terminal setup](../assistant/README.md) explains model selection.

## Which agent to start from

| Profile | Good first question | Evidence |
|---|---|---|
| `queue` | Why is the job waiting? | `jobs` then `worker`, `slurm_gpus_allocated` and `gpu` when pending |
| `gpu` | Is this memory pressure or an allocation? | Physical readings, allocation, worker |
| `batch` | Can you review a one-GPU script? | No live reads |
| `pods` | Which namespace has a problem? | Pod readiness counts and recognized issues by namespace |
| `lab` | What should I check first? | All five readers |

`read` is a list of unique names from `jobs`, `worker`, `slurm_gpus_allocated`, `gpu` and `namespaces`. `when_pending` is optional, requires `jobs` in `read` and can only add new readers. An unavailable queue skips that step. `instructions` accepts up to 800 characters. The profile cannot add commands, URLs or tool definitions. The host controls the steps and runs at most one follow-up. The model only explains the result.

For a second project, build a script reviewer from `batch` that checks memory, wall time and output paths. Test it with an intentionally incomplete sample. A good reviewer identifies the missing fields, asks for the workload size and leaves submission to you. Keep real user data and secrets out of profiles.
