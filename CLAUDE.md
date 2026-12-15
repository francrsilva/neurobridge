# NeuroBridge AI — Claude Code Context

Read `AGENTS.md` for the full project specification, stack constraints, experimental conventions, and week schedule. Consult the reference documents below before making changes involving datasets, infrastructure, or deployment.

| Topic | Reference |
|---|---|
| Dataset shapes, filename offset, loading conventions | [docs/dataset_layout.md](docs/dataset_layout.md) |
| Windows/Vulpix workflow, sync, SLURM, MLflow | [docs/development_environment.md](docs/development_environment.md) |
| Milestones, evaluation metrics, model comparison order | [AGENTS.md](AGENTS.md) |

---

## Non-negotiable project rules

### Environment boundaries

- Claude operates **exclusively on the local Windows project**. Never SSH into Vulpix, read its files, or execute commands there.
- Vulpix is a separate execution server (`vulpix-1`, user `far.silva`). It receives code via manual transfer (scp/rsync) initiated by the user — never by Claude.
- Git is managed on Windows. Do not recommend initializing a git repo on Vulpix.
- The full EEG dataset (≈18 GB) exists only on Vulpix. It cannot be accessed locally.
- The previous thesis project at `/home/far.silva/projects/wbcic` must not be modified.

### Synchronization discipline

When giving instructions, label each step clearly:

- **[Windows]** — run in local PowerShell or Git Bash
- **[Vulpix]** — run in Vulpix Bash after the user transfers files

Never assume a local code change is visible on Vulpix until the user confirms the transfer. Never claim a test has passed without actual terminal output returned by the user.

Always distinguish between: (1) implemented locally, (2) transferred to Vulpix, (3) executed on Vulpix.

### Dataset integrity

- The two representations (`2C_dataset_processeddata` and `2C_dataset_processeddata_transformed`) must never be mixed in a single experiment.
- For `2C_dataset_processeddata`, **the containing subject directory is the canonical subject ID, not the filename**. Folder `sub-011` contains files named `sub-012_*`. This is a known offset, not corruption. It continues from sub-011 through sub-051. See [docs/dataset_layout.md](docs/dataset_layout.md).
- Never generate placeholder labels. Use actual labels from the `.mat` files.
- Never claim a variable trial count is an error. Recordings of 195, 199, and 200 trials are all valid.

### Experiment hygiene

- Subject-level splits are strictly partitioned: each subject appears in exactly one of train/val/test/fewshot.
- Preprocessing normalization is fitted on training subjects only. Never fit on val, test, or fewshot data.
- Test subjects must not be seen before the final evaluation. Do not run evaluation scripts against test subjects during development.
- Few-shot calibration subjects are disjoint from val and test.

### GPU constraints

- Maximum GPU: one A100 `1g.10g` MIG instance. Target ≤ 8 GiB peak reserved GPU memory.
- Never submit GPU jobs automatically. The user approves and executes all SLURM jobs.
- Do not respond to OOM errors by requesting a larger GPU allocation.
