# Kaggle CLI setup and private run handoff

TASK 03 cloud results are recorded in the [synthetic Kaggle preflight](KAGGLE_PREFLIGHT.md). The verification below describes TASK 02A.

## Verified on 4 December 2026

- Created an isolated CLI environment at `$env:LOCALAPPDATA/AIE332/kaggle-cli` using the installed Python 3.12.7. Installed the official `kaggle==2.2.5`. Its first invocation failed with a missing `six` module. Installing `six==1.17.0` in the same CLI environment fixed startup. The research environment was unchanged.
- The user completed official browser OAuth via `kaggle auth login`. Login exited zero. A fresh CLI process returned zero for `kaggle kernels list --mine --page-size 1`; output was suppressed. Credentials were neither inspected nor printed.
- The authenticated `kaggle quota` response reported 30.00/30.00 GPU hours and 20.00/20.00 TPU hours remaining, with 0 used, and a reset at 02:00 Cairo time on December 5 (00:00 UTC). This is a point-in-time account reading. It does not verify account restrictions, accelerator type or assignment, queue time, session duration, disk, network policy, runtime performance or persistence.

The official CLI documents browser OAuth, notebook operations and account quota. The installed CLI exposed `kernels push --no-run`, `kernels status`, `kernels logs --follow`, `kernels output`, and private-by-default dataset creation. [CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) · [Notebook operations](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Quota](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/quota.md)

## Local preparation

```powershell
$cli = Join-Path $env:LOCALAPPDATA 'AIE332/kaggle-cli/Scripts/kaggle.exe'
& $cli --version
& $cli kernels list --mine --page-size 1 *> $null
& $cli quota
$commit = git rev-parse HEAD
python scripts/prepare_kaggle.py --commit $commit --output 'run-artifacts/kaggle-stage' --kernel 'OWNER/PRIVATE-NOTEBOOK' --source-dataset 'OWNER/PRIVATE-SOURCE'
```

Replace the two placeholder slugs with the approved lowercase IDs. The script stages locally only, reads allowlisted regular blobs directly from the exact Git commit, and prepares a deterministic source archive with per-file SHA-256 digests. It generates a private notebook with internet and GPU disabled. That notebook checks the mounted source bundle and does no training. No source, notebook, data or checkpoint was uploaded during TASK 02A.

## Workflow after the respective approvals

1. Upload only approved source into a private input. Add the official dataset metadata file in the staged source folder using the team's approved source licensing terms. Run `kaggle datasets create -p <source-folder>` for a new private input or `kaggle datasets version -p <source-folder> -m <commit-sha>` for a new revision of the verified private input. Never pass `--public`. Inspect privacy, access and the committed version before attaching. Use the verified Kaggle input version in the notebook. The setup script embeds the expected bundle hash, so a slug that serves a different version fails closed. [Dataset metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md) · [Kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)
2. Confirm `is_private=true` in staged notebook metadata, then use `kaggle kernels push -p <notebook-folder> --no-run` to save setup without execution. Verify resulting privacy, mounted input and precise version through Kaggle before submitting any run. Approve account preflight separately. Only then check actual GPU options, network and disk, runtime build, CUDA, and synthetic saved output recovery as in the [compute plan](COMPUTE_PLAN.md).
3. After explicit pilot approval, prepare a reviewed launcher for the authorized train/validation inputs, pinned commit, config and bounded epoch segment. The currently staged setup notebook and CLI are synthetic-only. An approved experiment launch uses `kaggle kernels push -p <approved-launch-folder> --accelerator <verified-type> --timeout <verified-seconds>`. Check access, quota, time and private inputs before launch. Full runs and locked target scoring have separate gates. Record notebook version and source and input digests before monitoring.
4. Track a run with `kaggle kernels status <owner/notebook/version>` and `kaggle kernels logs <owner/notebook/version>`, using `--follow` for live logs as needed. For completed, authorized output, use `kaggle kernels output <owner/notebook/version> -p <private-output-folder> --file-pattern <approved-pattern>`. Inspect status and log faults before retrying. Keep notebook outputs and checkpoints private. Verify output manifests and best/last checkpoint digests, retain the previous durable generation, and reattach the approved version in a fresh private session. A saved file on the running notebook's disk is not evidence of durable persistence. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

No account GPU eligibility beyond reported quota, account verification status, notebook deployment, protected-data access, session persistence, or GPU execution was tested. No browser login secrets, URLs with callback codes or tokens belong in the repository.
