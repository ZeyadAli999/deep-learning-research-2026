# Task 15R steward recovery decision

**Authenticated snapshot: December 10, 2026, 01:58–02:01 Cairo.** All six inference checkpoint versions remain complete. Their six retained receipts cover 450 unique conditions and 16,200,000 actual image-view forwards. Both local supervisors have exited and no Task 15 runner was detected. The seal-verifier version `zeyadsaid777/aie332-t15-seal-verifier/2` reports `CANCEL_ACKNOWLEDGED` with a maximum execution duration failure. A status query for version 3 returned 404. The owned-notebook search and local ledger yielded no exact scorer entry. Direct scorer status returned an access error rather than an authenticated execution state.

The local accepted verifier receipt, labels staging, score receipt and aggregate release are absent. This report records a verified scientific artifact from a terminal attempt, **not acceptance of that attempt**. Task 15R performed only read-only cloud queries and local verification. It did not submit further jobs, promote the receipt, stage labels or score.

## Reviewed Option A decision record

The project owner selected Option A after reviewing Draft PR #15 at `2551eb13500b40370fdf1d3c4ca9fae4d5ca3bc3`, conditional on approval by the responsible human steward. The proposed one-time operational exception applies only to `zeyadsaid777/aie332-t15-seal-verifier/2`. Its original terminal status remains **`CANCEL_ACKNOWLEDGED`** for exceeding the notebook execution cap. The exact timeout phase is unresolved. The rationale is the worker's atomic final scientific write, authenticated exact-version retrieval and independent label-free verification of the output and its inputs. The original notebook, launch ledger, logs and receipt bytes are retained.

| Binding | SHA-256 |
|---|---|
| Authenticated receipt | `c26423a0633c8dbd7a43b653f56ed26baac8b667ac17a5dc5eb893c66e36e638` |
| Frozen lock | `2244d1e37be130e5345f1c38ad9660f263aa3537fae79aa9864f085784d11d62` |
| Staged matrix | `e9cd7a3c803adcba5479020fee784558bac3815f57adc0c067496708907adffe` |

The fresh independent programmatic audit completed at **02:06:33 Cairo on December 10, 2026** in 15.91 seconds on local CPU. It verified all 450 unique sealed shards and archived copies, all 7,200 independently reconstructed IDs in order, all 594,000 label-free logical budget checks, 75 condition inputs, six checkpoint files and six predictor files binding 12 fits. The lock, matrix, receipt, seals and ID-order hashes matched. The frozen scientific source matched the approved release. No official labels were staged or read. This was an automated verification, with human approval still pending.

The authenticated meter recheck at **02:04:40 Cairo** found 31.8 primary and 25.8 collaborator Task 15 GPU minutes used, or **57.6 of 90 minutes** combined. With the 34-minute collaborator reservation replacing its measured use and the 11-minute scorer cap plus 0.6-minute rounding allowance, the conservative prospective total was **77.4 minutes**, leaving **12.6 minutes**. The primary and collaborator accounts had 28.25 and 29.57 quota hours remaining, respectively. The authenticated verifier version remained terminal and version 3 returned 404. The full 62-entry owned-notebook inventory contained the verifier and no exact scorer. The 30-entry owned-dataset inventory contained the seal input and no exact steward label input. Direct scorer and label-input lookups returned permission errors. The local launch ledger contained no score submission, and both execution supervisors had exited.

**Human steward approval: `2026-12-10T02:14:13.352+02:00` (Cairo).** In the project chat, the project owner explicitly confirmed their capacity as responsible human steward and approved Option A for the exact version and receipt above. The timestamp comes from the approval message record. The steward acknowledged `CANCEL_ACKNOWLEDGED` and the unresolved precise cause of the timeout. The approval applies once to the verifier receipt and retains the original notebook status and all frozen scientific procedures.

The renewed authenticated checks at **02:15:22 Cairo** confirmed the same 57.6 minutes used and 77.4-minute conservative bound, terminal verifier state and no scorer or label input. The renewed pre-staging audit at **02:15:23 Cairo** reproduced the complete label-free results and confirmed that the receipt was still separate from the live workflow. This approval record predates receipt promotion, official label staging and scoring. Scoring still requires genuine `COMPLETE` and an independent audit of the registered results before release.

## What the notebook finished

The exact saved execution version contains a single code cell. It matches the retained setup preview and staged source byte for byte. Metadata confirms private offline Tesla T4, with the three expected source, offline dependency and seal-matrix datasets and no label, model or other notebook mounts. Kaggle's read-back omits dataset version suffixes. The local metadata specifies version 1 for the inputs, and the executed cell independently checks the bound file bytes, source archive or object digests and source identity.

The cell verifies and copies the registered source, installs the two prevalidated offline wheels, then verifies the lock and matrix, hashes and extracts the sealed ZIP and copies the six hash-bound predictor files into its temporary workspace. It runs the exact embedded frozen steward script with CUDA hidden and checked subprocess exit. The qualification, deterministic replay and matrix verification happen inside that child process. Only after verifying the complete matrix and common ID order does `verify_only` write the receipt as its final scientific operation. The writer flushes and fsyncs a temporary file before replacing the output path atomically. The notebook still has to return from its checked subprocess, clean up the temporary tree, and finish Kaggle's notebook conversion and artifact handling.

| Notebook-relative evidence | Observation |
|---|---|
| 8.11–8.74 s | Standard frozen-module debugger warnings. |
| 14.08–19.30 s | Offline installation of SciPy 1.17.1 and threadpoolctl 3.6.0 reported success. |
| 19.30–414.36 s | No retained timing markers for archive hashing, extraction, worker start/return, receipt wall time or temporary cleanup. |
| 109.3758 s, child monotonic timer | The scientific verification path through all 450 shards and the common ID order. The recorded duration starts inside `verify_only`, after Python imports, and ends just before the atomic receipt write. |
| 414.36–418.79 s | Converter warnings and notebook and HTML export messages. The last retained line reports writing the HTML. |
| 420 s launch cap | Terminal timeout reported by Kaggle. No separate worker exit-code or successful notebook-completion marker appears in the retained log. |

The independent worker finished the scientific checks it certifies. The remote logs are consistent with the overall notebook deadline being reached around conversion, teardown or finalization. They do not establish whether conversion was normal shutdown or a response to cancellation, or which uninstrumented outer phase used the elapsed time. There is no evidence that matrix verification itself exhausted its time. The 109.38 s figure cannot be compared with 420 s as like-for-like wall time. The CLI documents `--timeout` as a maximum run time, not a bound on the verification function alone. [Official Kaggle CLI options](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push)

The status reader explains the workflow halt. `Wait-ForCompletion` accepts only `COMPLETE` and terminates for any status other than queued, running or complete. `Start-Steward` calls it before retrieval. `complete_v2_evaluation.ps1` invokes label staging only after that function returns and a canonical local receipt is available. The verifier stage always follows version 2 and uses a 420 s launch cap. Its inference-segment and earlier qualification recovery paths do not apply to this verifier. The downstream `labels` command's receipt checks do not independently grant permission to skip the orchestration gate. [Runner](../../scripts/run_v2_kaggle.ps1) · [Coordinator](../../scripts/complete_v2_evaluation.ps1) · [Frozen worker](../../scripts/steward_v2_evaluation.py)

## Independent receipt and input audit

The authored audit took 19.83 seconds on local CPU. It read no official labels or scored outputs. It reconstructed the screened order from the independently pinned duplicate metadata and the hashed V1 exposure ID order. It matched all 7,200 IDs, the binary ID file digest and the receipt's canonical order digest. All 450 local shards and their 450 staged ZIP members were individually rehashed against independently retained seals. The six seal maps matched the staged matrix exactly, with no omissions, overlaps or duplicate seals. For each shard the audit inspected only its ID and logical-cost arrays, confirming the same 60 chunk positions and all **594,000** registered chunk-policy budgets. These are label-free checks, not scored result cells. All six staged predictor files matched the lock. Runtime and synthetic replay digests matched both the receipt and the independently retained qualified steward preflight.

The authenticated exact-version output transfer produced the same 645-byte receipt as the prior independent retrieval, with the pinned SHA-256 below. The listing advertises a size of 892 bytes at 20:49 UTC (22:49 Cairo) on December 8. The unexplained listing size differs from the retrieved payload size, so the digest and binding checks use the payload bytes. Both retained log retrieval routes parsed to the same 26 entries. Authenticated log, output, metadata and code copies are preserved privately in the Task 15R read-only evidence directory, outside the live workflow and Git. The original launch ledger and notebook version remain intact.

| Evidence | Verified identity |
|---|---|
| Receipt SHA-256 | `c26423a0633c8dbd7a43b653f56ed26baac8b667ac17a5dc5eb893c66e36e638` |
| Frozen lock SHA-256 | `2244d1e37be130e5345f1c38ad9660f263aa3537fae79aa9864f085784d11d62` |
| Actual staged matrix SHA-256 | `e9cd7a3c803adcba5479020fee784558bac3815f57adc0c067496708907adffe` |
| Staged 747,252,091-byte ZIP SHA-256 | `9e063e442468b22d6b7b7f1bb430e16fc7d4cc4ff18c2f7e82cf77bb9eca048a` |
| Canonical 450-seal map SHA-256 | `b58a4f68eba852377feace108f8e35426bbf5857ff4463bea287abdeec13a945` |
| Canonical ordered ID SHA-256 | `0a0b403ceb4611ccce75020fbd088e9466fa37ddffd0fa3b204cdcb00050664c` |
| Steward profile SHA-256 | `8f6ffe0bc7645edc05f692f924feb153d9e69fe810e5f2f5dbf022522f844508` |
| Synthetic replay SHA-256 | `a6839b537c880034937e8c5625b74d1cd0f8ac025a43287e6e907111854a4823` |
| Approved source commit | `676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7` |
| Exact embedded steward script SHA-256 | `548fc595198b9172db339a5f7762e93d19a687d9cd5d8754929524aa1d883f25` |
| Exact executed code cell SHA-256 | `35113caa7980471febcf33669b59d144da2c5daa55845b696b676533b05799db` |
| Original launch ledger SHA-256 | `051a1a0544e6a366179ca1178c2bea07b6d4afae91ab53e03bffc5e822d986cf` |
| Retained notebook log SHA-256 | `ea479f15ea748164189e039c7c036e5885623d986e51cf6b1615f319584d8d1e` |

The launch ledger records `2026-12-08T17:03:19.6888572+02:00` and the 420-second cap for exact version 2. Version-specific pull and retrieval were both authenticated as the original notebook owner. No evidence suggests a different matrix, runtime, predictor set or source produced this receipt.

## Budget and proposed recovery

The authenticated primary meter reads 1.75 h used, with original Task 15 baseline 1.22 h, for **31.8 minutes**. The most recent pre-verifier ledger read 1.63 h used, or 24.6 Task 15 minutes. The meter advanced **about 7.2 minutes** across the failed verifier attempt. The difference is rounded account-meter evidence, not precise verifier billing or its child runtime. The collaborator meter and completed three-job ledger both end at 0.43 h from a 0.00 h baseline, or **25.8 minutes**. The combined measured usage is **57.6 minutes**, with **32.4 minutes** nominally remaining. Account quota remaining is 28.25 h primary and 29.57 h collaborator.

The original collaborator reservation is **34 minutes**. Keep it in conservative runner accounting. It replaces, rather than adds to, the collaborator's 25.8 measured minutes. The existing steward reservation of 18 minutes already covered the first verifier and scoring. The following totals include the already charged verifier in the primary meter, then bound only prospective work.

| Prospective route | Added verification cap | Scoring cap | Round allowance | Worst case, measured bases | Margin to 90 | Worst case, retained peer reserve | Margin to 90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Explicit one-time acceptance of the existing authenticated receipt | 0 min | 11 min | 0.6 min | 69.2 min | 20.8 min | 77.4 min | 12.6 min |
| One same-lock retry after review | 11 min | 11 min | 0.6 min | 80.2 min | 9.8 min | 88.4 min | 1.6 min |

**Recommended decision: explicitly accept the exact version-2 receipt as a one-time reviewed exception.** Its authenticated provenance, atomic final scientific write and independent byte audit support the conclusion that the registered replay completed. Acceptance should bind the precise version, terminal status, receipt digest, matrix digest and the findings above in the review record. If approved, use a narrow documented operator handoff to the existing canonical receipt input, preserving the original receipt bytes and status. Recheck the authenticated version, receipt pins, matrix and budgets before handing off to the unchanged label-staging and scoring procedures. The routine `COMPLETE` requirement should remain for every other job. This route avoids a second execution and does not reinterpret the notebook's API status.

**Fallback if scientific review requires a COMPLETE verifier:** authorize one version-3 attempt, with its own durable exclusive launch record and a **660 s** whole-notebook cap. This keeps all 420 seconds of the previous attempt plus 240 seconds of cushion for unmeasured source/input preparation, extraction, temporary cleanup, conversion and output finalization. It does not guarantee that Kaggle will finish within the cap. Recheck both live meters, original version-2 terminal state, version-3 absence and the lack of other active verifier/scorer jobs immediately before submission. Verify the identical notebook cell, staged ZIP and lock/predictor hashes, private offline T4 and three mounts. Use only the already-validated matrix and exact qualified profile. A reviewed orchestration-only handoff must record version 3 separately, wait for its actual `COMPLETE`, retrieve and verify the exact receipt and then hand it to the unchanged steward workflow. Preserve the original version-2 ledger and receipt. If submission is ambiguous, follow only that version. If the cap or gates fail, stop. No replacement logic needs to enter the source-bound steward script.

No existing reviewed path accepts a timeout receipt or automatically selects verifier version 3. Neither recovery route was executed or implemented. Scientific review must disposition the version-2 result or authorize the single bounded retry before any label action.

## Completion gate after review

Once the approved verification receipt is canonical, recheck matrix and budget, then run only the existing label-staging and scorer paths. Verify the score receipt and each output digest before reporting. Independently regenerate both registered primary effects and the paired bootstrap, verify all 9,900 aggregate rows and 594,000 scored policy-chunk cells, exact costs and net-flip identities, and report every registered secondary, ablation, calibration and oracle-headroom result. Preserve mixed, null and negative outcomes. No aggregate results exist for this snapshot, and manuscript, presentation and dashboard integration remain pending independent scientific review.

## Executed recovery and scoring

The byte-identical receipt was promoted at **02:16:36 Cairo** on December 10 after the approval record had been committed and pushed. The original label stage verified canonical Toronto and CIFAR-10-C label alignment across all five severity blocks before the steward-only input was staged. The original offline scorer ran with CUDA hidden on the qualified Tesla T4 host. Its saved setup-only version did not increase the account meter. The one executed version, `zeyadsaid777/aie332-t15-locked-steward/2`, reached genuine `COMPLETE`. The first observed `RUNNING` and `COMPLETE` timestamps were 02:19:10 and 02:29:09 Cairo. The final notebook log entry was at 584.97 seconds. The original verifier retained its `CANCEL_ACKNOWLEDGED` status and was not rerun.

Final account-meter usage was **67.2 of 90 GPU minutes**, including a 9.6-minute rounded charge for scoring. The conservative reconciliation retains the 34-minute collaborator reservation and 0.6-minute rounding allowance, bounding the total at **76.0 minutes**. The score receipt SHA-256 is `8ff1de2eb7a7264410ae52437cb055de833fac5abc6b608f298c77f5fbea7b79`. Its approval, label, lock and output bindings were checked against the retained inputs and retrieved output bytes. [Authenticated scoring evidence](evidence/task15/results/authenticated-score-execution.json)

The independent CPU audit reconstructed correctness and flip counts from sealed predictions and the canonical steward label order, reproduced all six seed effects and both sets of intervals, and independently checked the tables. The first audit stopped on a CSV parsing assumption after checking the scored counts. The rerun accepted decimal-form integers such as `0.0` using exact arithmetic and passed without changing outputs or numerical comparison tolerances. The aggregate evidence is pending scientific review. [Independent audit](evidence/task15/results/independent-score-audit.json) · [Scientific results](evidence/task15/results/RESULTS.md)
