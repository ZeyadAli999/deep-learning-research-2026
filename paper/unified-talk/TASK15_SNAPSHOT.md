# Task 15 read-only operational snapshot

Authenticated checks completed at **01:45:24 Cairo, December 10, 2026**. Since December 8 at 00:57:03, all three MobileNetV2 checkpoints finished and the verified shard set grew from 225 to **450 of 450**.

| Exact Kaggle version | API state | Verified shards | Worker time |
|---|---|---:|---:|
| `zeyadsaid777/aie332-t15-resnet20-17/3` | COMPLETE | 75 | 453.39 s |
| `zeyadsaid777/aie332-t15-resnet20-41/2` | COMPLETE | 75 | 409.29 s |
| `zeyadsaid777/aie332-t15-resnet20-83/2` | COMPLETE | 75 | 420.81 s |
| `yousefnaderyn/aie332-t15-mobilenetv2-05-17/2` | COMPLETE | 75 | 464.79 s |
| `yousefnaderyn/aie332-t15-mobilenetv2-05-41/2` | COMPLETE | 75 | 458.05 s |
| `yousefnaderyn/aie332-t15-mobilenetv2-05-83/2` | COMPLETE | 75 | 459.76 s |
| `zeyadsaid777/aie332-t15-seal-verifier/2` | CANCEL_ACKNOWLEDGED | Separate replay stage | 420 s configured notebook cap |

All six inference receipts bind the expected runtime and replay and record 2,700,000 actual forwards each, totaling **16.2 million**. The resumed peer submitter finished the registered sequence. Its retained error log is empty, and no MobileNetV2 execution error is recorded in the completed segment receipts. The primary collection supervisor and collaborator submission supervisor were absent at the snapshot. The former had assembled the full matrix and submitted the verifier. No active inference job was found.

The remote verifier reports a terminal timeout and lists `task15-verified-matrix.json`. For this snapshot, only that receipt was retrieved to an isolated temporary directory. It records 450 verified conditions, 16.2 million accounted forwards and 109.38 seconds in the replay worker. Its lock, matrix, seals, ID order, steward profile and replay hashes matched the retained pins. Receipt SHA-256 is `c26423a0633c8dbd7a43b653f56ed26baac8b667ac17a5dc5eb893c66e36e638`. The receipt's checked contents and the API's terminal timeout are both facts. The authorized runner has no local accepted verifier receipt or recorded transition to label staging. Resolve the timeout disposition within the approved steward workflow before scoring.

**GPU accounting.** Primary meter 1.75 h minus 1.22 h baseline implies 31.8 Task 15 minutes. Peer meter 0.43 h minus 0.00 h implies 25.8. Combined use is approximately **57.6/90 minutes**, compared with 31.8 at the previous snapshot. The rounded remaining balance is **32.4 minutes**. The MobileNetV2 workload is complete within its 34-minute envelope, leaving 8.2 minutes unused in that envelope. Holding the full 18-minute steward budget and 0.6-minute rounding allowance against the measured remainder leaves **13.8 minutes unreserved**. The last recorded runner ledger still holds all 34 peer minutes. Keeping that conservative bound with the latest primary charge and both steward/rounding holds leaves **5.6 minutes** as the equivalent cap margin, with no change to the runner or its ledger.

The full sealed matrix exists. Label staging, a scoring receipt and a reviewed aggregate export are absent. There are no scored V2 results to transfer. This inspection did not launch any GPU jobs, alter the evaluation lock or write into the private run directories.
