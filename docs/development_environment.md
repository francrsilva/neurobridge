# Development Environment — NeuroBridge AI

## Two environments, one project

All source code lives on Windows. All compute runs on Vulpix. They are separate machines. Code does not sync automatically.

---

## Windows — development

**Project root:**
```
C:\Users\I588591\OneDrive - SAP SE\Documents\Documents\DOCS_Alocacao_pdfs_cvs\Integration\sideDishes\NeuroBridge AI
```

**Responsibilities:**
- Claude Code runs here and only here.
- Source code implementation, refactoring, test development.
- Model architecture design and configuration management.
- Git version control and GitHub pushes.
- Documentation.

**Constraints:**
- PyTorch may not be installed locally. Tests requiring torch are skipped with `pytest.importorskip("torch")`.
- The EEG dataset is not stored locally. Loader tests use synthetic `.mat` fixtures.
- The Windows project is inside corporate OneDrive. Do not copy research datasets or university-controlled resources into it.

**Running local tests:**
```powershell
# [Windows] from project root
python -m pytest -v
# Expected: 69 passed, 1 skipped (torch-dependent model tests skip locally)
```

---

## Vulpix — training and evaluation

**Host:** `vulpix-1`  
**User:** `far.silva`  
**Project directory:** `/home/far.silva/projects/neurobrdg`  
**Virtual environment:** `/home/far.silva/projects/neurobrdg/neurobrdg`

**Activate:**
```bash
# [Vulpix]
source ~/projects/neurobrdg/neurobrdg/bin/activate
cd ~/projects/neurobrdg
```

**Responsibilities:**
- Stores EEG datasets (≈18 GB) under `datasets/`.
- Runs the full scientific Python and PyTorch test suite (86 tests with torch).
- Executes preprocessing, training, and evaluation scripts.
- Stores MLflow runs, checkpoints, and processed `.npy` files.
- Provides GPU access through SLURM.

**Do not touch:** `/home/far.silva/projects/wbcic` — the previous thesis project.

---

## File transfer — Windows → Vulpix

There is no automated sync. The user transfers specific files manually after Claude implements changes locally.

**Preferred method (from a local terminal that can reach vulpix-1):**
```bash
# [Windows — local terminal with Vulpix network access]
scp scripts/train.py far.silva@vulpix-1:~/projects/neurobrdg/scripts/
scp neurobridge/data/loaders.py far.silva@vulpix-1:~/projects/neurobrdg/neurobridge/data/
```

If `vulpix-1` is not resolvable from Windows directly (SAP network boundary), use the full hostname or IP. Alternatively push to GitHub and pull on Vulpix:

```powershell
# [Windows]
git add <files>
git commit -m "..."
git push origin main
```
```bash
# [Vulpix]
git pull origin main
```

Vulpix does not need its own git repository. If git is not initialized there, use scp or rsync from within the SAP network.

**When reporting what was done, always state:**
1. Which files were changed locally.
2. Which files need to be transferred.
3. Which commands to run on Vulpix after transfer.

---

## Git — Windows only

The repository is initialized on Windows. All commits and pushes happen there.

```powershell
# [Windows]
git add <specific files>   # never git add -A without reviewing
git commit -m "..."
git push origin main
```

**What belongs in git:**
- All source code under `neurobridge/`, `scripts/`, `tests/`, `configs/`
- `CLAUDE.md`, `AGENTS.md`, `docs/`
- `pyproject.toml`, `.dvcignore`, `.dvc/config`, `.dvc/.gitignore`

**What does not belong in git:**
- EEG datasets (tracked by DVC, stored on Vulpix)
- Python virtual environments (`neurobrdg/`, `.venv/`)
- MLflow artifacts (`experiments/mlruns*`, `experiments/checkpoints/`)
- Processed `.npy` files (`data/processed/`)
- Split manifests are committed (`data/splits/subject_splits.json`)
- Secrets, `.env` files, SAP credentials

---

## MLflow

**Backend:** SQLite (file-based backend is deprecated in the version on Vulpix).

**Configured tracking URI:** `sqlite:///experiments/mlruns.db`  
This resolves relative to the working directory when scripts are run from the project root on Vulpix.

**Start the UI on Vulpix:**
```bash
# [Vulpix]
mlflow ui \
    --backend-store-uri sqlite:///experiments/mlruns.db \
    --port 5000
```

**Migrate existing file-based runs** (if any were created before the sqlite switch):
```bash
# [Vulpix]
MLFLOW_ALLOW_FILE_STORE=true mlflow migrate-filestore \
    --backend-store-uri experiments/mlruns \
    --new-backend-store-uri sqlite:///experiments/mlruns.db
```

---

## GPU — SLURM on Vulpix

**Allocation:** one A100 `1g.10g` MIG instance (10 GB physical, ≈10 GB VRAM).  
**Memory target:** ≤ 8 GiB peak reserved GPU memory.  
**Never use:** a full A100 or multiple GPUs.

**Typical SLURM job header:**
```bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100_1g.10gb:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
```

**Rules:**
- The user approves and submits all SLURM jobs. Claude never submits them.
- Do not respond to OOM errors by requesting more GPU memory or a larger allocation. Investigate the memory footprint first (gradient accumulation, batch size, mixed precision).
- Record actual peak reserved memory from training logs (`torch.cuda.max_memory_reserved()`), not estimates.

---

## Typical change cycle

1. **[Windows]** Claude implements and tests changes locally.
2. **[Windows]** User reviews the diff.
3. **[Windows]** User runs `git add / commit / push` or uses scp to transfer specific files.
4. **[Vulpix]** User transfers files and runs validation commands provided by Claude.
5. **[Vulpix]** User returns terminal output.
6. **[Windows]** Claude reads the output and implements any fixes locally.
7. Repeat from step 3 for fixes.
8. **[Vulpix]** User approves and submits GPU training job via SLURM.
