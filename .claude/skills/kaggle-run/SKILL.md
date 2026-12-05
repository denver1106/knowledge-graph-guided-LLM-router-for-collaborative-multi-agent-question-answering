---
name: kaggle-run
description: Run the AgentRouter pipeline on Kaggle CPU with the Kaggle CLI. Use to upload the repo as a private dataset, push/re-run the runner notebook, watch its status (queued/running/error), re-run on failure, and download outputs (cache/answers.jsonl, runs/*/report.md).
---

# Run AgentRouter on Kaggle (CLI)

Kaggle account/CLI: `kaggle` is installed and authenticated (`~/.kaggle`). Never print or copy credentials, and never put `GEMINI_API_KEY` in a file or cell.
Slugs: dataset `ixora78/agentrouter` (private), kernel `ixora78/agentrouter-pilot`. Check `kaggle datasets list --mine` first.

## 1. Update the dataset (the repo code)
Stage a clean copy (no `.venv`, `.git`, `cache`, `runs`, `__pycache__`, and **never `.env`** or any other secret file; verify with `find <stage_dir> -name '.env*'` and `kaggle datasets files ixora78/agentrouter` after upload), add `dataset-metadata.json`
(`{"title":"agentrouter","id":"ixora78/agentrouter","licenses":[{"name":"other"}]}`), then:
```
kaggle datasets version -p <stage_dir> -m "<message>" --dir-mode zip     # first time: datasets create -p <dir> --dir-mode zip
kaggle datasets status ixora78/agentrouter                                # wait for "ready"
```
`--dir-mode zip` is required or sub-folders are skipped. Kaggle extracts them under `/kaggle/input/agentrouter/`.

## 2. Push and run the notebook
Source of truth: `notebooks/kaggle_runner.ipynb` (generated). Copy it into a kernel dir with `kernel-metadata.json`:
`id`, `code_file`, `kernel_type: notebook`, `is_private: "true"`, `enable_gpu: "false"`, `enable_internet: "true"`, `dataset_sources: ["ixora78/agentrouter"]`.
```
kaggle kernels push -p <kernel_dir>          # pushing a new version starts a run
kaggle kernels status ixora78/agentrouter-pilot
```
Statuses: QUEUED/NEW (waiting for a worker), RUNNING, COMPLETE, ERROR, CANCEL_ACKNOWLEDGED.

## 3. Watch, and re-run when queued/failed
Poll in the background (do not busy-wait): loop `kaggle kernels status` every ~30 s until it leaves QUEUED/RUNNING.
- If it stays QUEUED far too long or ends in ERROR for a transient reason (worker/pip/network), push the same kernel dir again to re-run.
- If ERROR comes from our code, fix it, update the dataset (step 1), then push again. Read the log first (step 4).

## 4. Outputs and logs
```
kaggle kernels output ixora78/agentrouter-pilot -p <out_dir>     # log (.log), cache/, runs/
```
Read `<out_dir>/*.log` for errors. `runs/<preset>/report.md` is the result. Copy `cache/answers.jsonl` back to restore the answer cache (see the notebook's restore cell).

## Gotchas
- Secrets (`GEMINI_API_KEY`) cannot be set via CLI: attach in the Kaggle UI (notebook -> Add-ons -> Secrets), then set `BACKEND = 'gemini'` in the notebook. Default `BACKEND = 'synthetic'` is the offline environment pilot.
- Gemma quota: 30 RPM / 16K TPM / 14.4K RPD; the dev preset takes hours. Sessions can end: the answer cache makes runs resumable.
- Internet must be on for HotpotQA download, spaCy model and pip.
- CPU only: no GPU is needed.
