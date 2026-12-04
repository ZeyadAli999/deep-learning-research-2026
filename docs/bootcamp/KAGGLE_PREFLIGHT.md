# TASK 03 synthetic Kaggle preflight

**Scope.** Generated fixtures only. The branch starts at reviewed PR #4 commit `0ecfa58ab9f0a2f28aac67df733a7026204777b3`. No CIFAR files or official test data were accessed. No Kaggle dependencies were installed. The approved scientific protocol is unchanged. [PR #4 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/4)

## Environment and bounds

An authenticated Kaggle CLI 2.2.5 quota query initially showed 0.00 of 30.00 GPU hours used. The reset was reported as December 5 at 00:00 UTC (02:00 Cairo). Quota is a rounded account reading. The first passing start requested `NvidiaL4X1`. The runtime exposed two CUDA devices and reported **Tesla T4, 15,360 MiB** on `cuda:0`, the only device the code used. The driver was 580.178.04. Working disk showed 20,940,546,048 bytes free of 20,957,446,144.

The passing start had Python 3.13.16, NumPy 2.1.3, PyTorch 2.11.0+cu130, CUDA build 13.0, and cuDNN 92700. It used FP32, deterministic algorithms, deterministic cuDNN, cuDNN benchmarking disabled, both TF32 flags disabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The launcher did not install or override Kaggle image dependencies. The earlier 360 s notebook cap was visible in the provider's Papermill command. The corrected pair requests 180 s per job and also limits the launcher subprocess to 180 s. The provider-wide maximum, interactive idle limit and persistence capacity beyond the retrieved artifacts remain unverified.

## Execution and fixes

| Private notebook version | Outcome |
|---|---|
| `aie332-t03-start-d313f74/2` | Failed before cell execution. The notebook lacked a Python kernelspec. |
| `aie332-t03-start-d313f74/4` | Failed at source mount discovery. Kaggle expanded `source.zip` under `source/`. The verifier now accepts the expanded layout only if the pinned manifest and every source file match. |
| `aie332-t03-start-d313f74/6` | Completed. CUDA training, frozen evaluation BatchNorm, 360 logical passes for each matched policy and 600 actual cache forwards passed. The launcher took 11.300 s. Local artifact staging and hashing took 0.028 s. Authenticated retrieval and hash checks succeeded, with 9.363 s spent in the CLI retrieval. |
| `aie332-t03-resume-d313f74/2` | A separate runtime mounted the verified recovery generation and executed resumed training. Comparison failed because live optimizer tensors were on CUDA and the loaded reference tensors were on CPU. Commit `4b94555` normalizes both to CPU before comparison, preserving the numerical tolerances and checkpoint checks. |

The preliminary start was pinned to Git commit `d313f74367b73e99cde622cddec68f93d1b84fb0` and bundle digest `88755d679cfacee6dc91a8b11b537240a74b9b3f1255a416f921bf2d63012cc5`. Its checkpoint and reference digests were verified before attachment. The private recovery input took 16.656 s from upload to ready status. The account reported 0.03 GPU hours used after the preliminary runs.

| Retrieved preliminary artifact | SHA-256 |
|---|---|
| Epoch-one resumable checkpoint | `be245ddfc08ed7cf1ac6d74c6e3ee33ca61380dc17b9e51290dca574a211fd9c` |
| Epoch-one best checkpoint | `a0a16e8eb84e4aca8b786d9c2af1033c719a8516db74f7a9acfcd588225c8f33` |
| Uninterrupted reference checkpoint | `b7a4d1538b7ba482b15f2c7a9585de2a13699a0b5d2d8905bf00d403bc8f0deb` |
| Raw epoch log | `0500961f8cfd003d74bd6a47b29379174e7e9d429dc182ef00696644525de66c` |
| Launcher evidence | `576f836bc25623cd02f62244df6e1d4ea215d0f4d2b51b3d34ced5b67ccab84e` |

The corrected start was submitted at 18:08 Cairo time as `aie332-t03-start-4b94555/2` with source commit `4b945559d27fb5b7c7f40ad3aba50fc0897a9291` and bundle SHA-256 `2f57bc4e3372cb488c2c47aee236fd0fdbb475a141efe06f21c8e995abcb2c08`. Read-only monitoring encountered intermittent API timeouts. Successful calls still reported the same queued version at 18:22 Cairo time. No duplicate was submitted. The corrected recovery will require the corrected start's completed and verified output. Cross-session numerical equivalence remains open. The preliminary checkpoints cannot be loaded under a different source identity.

## TASK 03R follow-up

On December 4 at 18:30:56 Cairo time, `kaggle kernels status zeyadsaid777/aie332-t03-start-4b94555/2` still returned `KernelWorkerStatus.QUEUED`. The authenticated `kaggle quota` call reported 0.03 GPU hours used and 29.97 remaining on the account, the same rounded reading as at the end of TASK 03. No cloud job was submitted in TASK 03R. The queue has produced no corrected runtime, artifact hashes or numerical differences to report. The account quota is separate from the original 30-minute authorization.

The existing job must finish successfully before attaching its hash-verified epoch-one and uninterrupted-reference checkpoints to one private corrected resume. Use source identity `4b945559d27fb5b7c7f40ad3aba50fc0897a9291`, even after this documentation and pilot code are committed. Confirm compatible runtime, quota and elapsed usage before launching. Retain `atol=1e-7` and `rtol=1e-6` for floating comparisons and exact checks for integer and RNG state. Verify model, best model, optimizer, scheduler, RNG and metrics history, with wall-clock durations excluded from numerical equality. Record the corrected runtime, observed differences and artifact hashes once available.

`python -m pytest -q` passed **33 local tests in 12.79 s** after adding the separate pilot continuation, phase timings and runtime-profile check. This CPU result leaves the corrected Kaggle recovery gate open. The proposed private data route and its unresolved permission requirement are in [pilot readiness](PILOT_READINESS.md).

## Commands and privacy

The CLI used the existing OAuth session. These are the command forms used with the exact private version identifiers above and in the final verification below. Staged files, provider logs and checkpoints remain in the private cloud resources and local artifact folders outside Git.

```powershell
python scripts/prepare_kaggle.py --commit $sha --output $stage --kernel $kernel --source-dataset "$source/1" --preflight
& $cli datasets create -p $sourceFolder --keep-tabular --quiet
& $cli datasets status $source
& $cli datasets metadata $source -p $metadataFolder
& $cli datasets files $source
& $cli kernels push -p $notebookFolder --no-run
& $cli kernels get $kernel -p $remoteFolder -m
& $cli kernels push -p $notebookFolder --accelerator NvidiaTeslaT4 --timeout 180
& $cli kernels status "$kernel/2"
& $cli kernels logs "$kernel/2"
& $cli kernels output "$kernel/2" -p $privateOutput --file-pattern $approvedPattern --quiet
Get-FileHash -Algorithm SHA256 -LiteralPath $artifact
& $cli quota
```

Recovery staging also passes `--recovery-dataset "$recovery/1" --recovery-proof $firstEvidence`. The recovery input contains only the two hash-verified checkpoint files. Authenticated remote metadata confirmed private source and recovery datasets, private notebooks, offline settings, and intended mount identifiers before execution. The CLI's read-back reports dataset slugs without version suffixes. The launcher verifies expected bytes on every mount, including the exact checkpoint digests in the resume session.

## Local review checks

`python -m pytest -q` reported **31 passed in 17.74 s**. Archive tests cover safe known skips, absent members, links, duplicate destinations, unknown files and oversized skips. The pilot tests require ten balanced classes at the locked size and reject unapproved manifests and extra members. The notebook verifier passed local fixtures for both zipped and unpacked source layouts and rejected a changed file. Train accuracy and validation loss reuse logits already computed by training and validation.

## TASK 04 status

On December 4 at 18:43 Cairo time, the authenticated CLI reported the existing corrected version `aie332-t03-start-4b94555/2` still `QUEUED`. The account reported 0.03 GPU hours used and 29.97 remaining. No job was submitted, and no corrected output was available for recovery. The comparison remains pending under the original source identity and tolerances above.

The user reported instructor approval for the project, CIFAR-10/CIFAR-10-C and Kaggle cloud training. Source and platform clearance and explicit pilot approval remain separate. See the [CIFAR route](CIFAR_DATA_ROUTE.md) and [pilot readiness notes](PILOT_READINESS.md). Final submission is December 20, 2026 in IEEEtran conference format, with a December 18 internal target.

At 19:07 Cairo time on December 4, one status check of the existing corrected version `aie332-t03-start-4b94555/2` returned `QUEUED`. No duplicate was submitted. Corrected artifacts and fresh-session numerical differences remain unavailable. The recovery uses source `4b945559d27fb5b7c7f40ad3aba50fc0897a9291` and the existing tolerances.

## TASK 05 status

At 19:17:54 Cairo time on December 4, the CLI reported the same corrected version `QUEUED`. Account GPU quota remained 0.03 hours used and 29.97 hours available. The corrected checkpoints could not be retrieved. No duplicate was submitted. The [scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/5#pullrequestreview-6193407353) calls for a queue review after 20:08 Cairo time if the run has yet to start, and requires confirmed termination before considering a replacement.

## Corrected start and recovery

At 20:08:20 Cairo time on December 4, the CLI reported `aie332-t03-start-4b94555/2` complete. The corrected start ran in 9.797 s on one Tesla T4 (15,360 MiB) with Python 3.13.16, NumPy 2.1.3, PyTorch 2.11.0+cu130, CUDA 13.0 and cuDNN 92700. Peak allocated and reserved VRAM were 102,164,480 and 121,634,816 bytes. Finite training, frozen inference BatchNorm and four matched costs of 360 passes each passed. Actual cache work was 600 forwards. Retrieval took 8.853 s and every declared artifact hash matched.

| Corrected start artifact | SHA-256 |
|---|---|
| `start-last.ckpt` | `9a4fdc715eeb189787c2004c2a374ac6c39bb01faf0c36914f59e59cfd5adafa` |
| `start-best.ckpt` | `e37b61f93ea8e4c34ab1f50efa6405f27be4349dac2bf307e4f3b1047b7bc107` |
| `reference-last.ckpt` | `31026eedc297dd2163140b4f6efc925c2ac438ad685e2de6c01dd29fd9ffecc2` |
| `start-epochs.jsonl` | `9e42b54edda4ea2add27aebc32bfadeec7cca846760537783231111952516409` |
| `evidence.json` | `ddc28d7c5d7a7a9e76601704cd0bee38075282331dbfdb3796ee0a875b31a446` |

The two verified recovery checkpoints were the only files in the private recovery input version 1. Upload and ready status took 20.876 s. Read-back metadata confirmed private inputs, a private notebook and internet disabled. The recovery verifier uses source `4b945559d27fb5b7c7f40ad3aba50fc0897a9291` and the original bundle digest `2f57bc4e3372cb488c2c47aee236fd0fdbb475a141efe06f21c8e995abcb2c08`. The single GPU recovery version `aie332-t03-resume-4b94555/2` was submitted at 20:10:08 Cairo time with a 180 s cap and unchanged tolerances. Version 1 was saved with `--no-run` to verify configuration. Account GPU usage after the corrected start was 0.04 hours, with 29.96 available.

At 20:28:01 Cairo time the exact recovery version was still `QUEUED`, with no files or logs available and 0.04 GPU hours used on the account. The numerical recovery comparison is pending. No duplicate GPU job was submitted.

At 21:17 Cairo time on December 4 the exact recovery version reported `COMPLETE`. Recovery ran in 9.273 s on the same Tesla T4 runtime profile. The artifact retrieval took 6.871 s. All downloaded hashes matched. The cloud comparison and an independent comparison of the downloaded checkpoints both found a maximum absolute tensor difference of **0.0** at `atol=1e-7`, `rtol=1e-6`. The final and best model, optimizer, scheduler, scaler, RNG and training history passed, excluding wall-clock durations. Epoch order digests matched exactly. Inference again preserved BatchNorm and counted 360 logical passes per matched policy and 600 actual cached forwards. Account quota showed 0.05 GPU hours used and 29.95 available.

| Corrected recovery artifact | SHA-256 |
|---|---|
| `resumed-last.ckpt` | `b0d65ee02fe6f47f95f6ffcc44b813886d3907f797d6589026033ed039dfd566` |
| `resumed-best.ckpt` | `e37b61f93ea8e4c34ab1f50efa6405f27be4349dac2bf307e4f3b1047b7bc107` |
| `resumed-epochs.jsonl` | `f1f10455a4d250f2d29cc8892d247a4b3756abfefba233d8eaf670335c27eddc` |
| `evidence.json` | `6076f404b80cf3fa81b7700ded0d6930153afb391c70c329d5708425de3190e9` |
