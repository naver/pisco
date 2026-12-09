In plain words: two yeses are needed, both inside the budget: (1) a 4th try of the three evals that re-measure the yardstick at a 512-token answer cap (≈ 15 GPU-hours; the first 3 tries died on broken GPU nodes) and (2) the start of the first long-document training run, the test this campaign exists for (≈ 20 GPU-hours, ~16 h).

## May the loop launch the three cap-512 yardstick evals a fourth time, only on nodes not rebooted last night?
In plain words: yes = the two control finetunes and the uncompressed decoder get re-measured at a 512-token answer cap (needed before any training arm is judged); cost ≈ 15 GPU-hours, inside arm C's budget of 15.

**What happened (2026-12-10).** Each of the three evals was launched three times. All nine failed attempts (3 launches × 3 evals) were node faults; none was caused by the code:
| launch | node | what the node did |
|---|---|---|
| 1st (02:26) | homer-011 | killed the job in 1 s before it wrote a log (also killed another user's job) |
| 2nd (02:27) | homer-012 | torch could not start CUDA (`Error 802: system not yet initialized`); the eval fell back to the CPU: 0 MiB GPU memory, 0 rows done after 25 min |
| 3rd (02:54) | homer-013 | same `Error 802`, killed after 2 min |

**Why.** Every gpu-be node rebooted between 2026-12-09 23:49 and 2026-12-10 00:57 is broken or suspect: homer-011, 012, 013, 014, 017, 019 (`scontrol show node … BootTime`). The nodes booted on 2026-12-07 were not touched: homer-010 runs two jobs of the sibling campaign on the GPU now (23 GB and 32 GB in use); homer-016, 018, 020 booted the same day as homer-010 and are untested by our jobs. On 8-GPU A100 SXM nodes, Error 802 usually means the NVSwitch fabric manager service did not start after the reboot ([NVIDIA forum](https://forums.developer.nvidia.com/t/error-802-at-device-access-on-an-a100-node-with-cuda-11-5/193971), [NVIDIA NIM troubleshooting](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/cuda-driver.html)). Only a cluster admin can fix that. Update 2026-12-10 05:51: homer-020 (booted 2026-12-07) ran this campaign's GPU smoke cleanly (job 195790: 58.6 GiB GPU memory, 97% busy), and homer-018 runs the sibling campaign's two finetunes.

**Why the loop cannot just relaunch.** The law allows at most 2 relaunches per cell (CAMPAIGN.md, pre-authorised actions, first row); both are used. The cost is more than the 5 GPU-hours that the standing rule lets the loop accept without the owner.

**Options**
| option | what happens | cost |
|---|---|---|
| A. fourth launch, only on the nodes booted 2026-12-07 (recommended) | the yardstick is measured; results expected about 6 h after start | ≈ 15 GPU-h (house sets ~1.1 h per model; 10-page and 40-page sets ~5 h per control) |
| B. wait until an admin fixes the rebooted nodes, then launch A | same result, later; no risk of a 4th node fault | same, plus an unknown delay |
| C. leave the yardstick for now | the training half (arm F) still goes on; no training arm can be judged until the yardstick exists | 0 now |

**Recommendation: A.** Exactly these three launches, nothing else changed from the recorded launches 195760 / 195761 / 195762. The only differences are the exclude list and the log path (back to `expQ/longread/`; the 3rd launch wrote its logs under `expQ/longdoc/` because the launcher's own `#SBATCH --output` points there):
```
X='homer-[005-009],homer-[011-014],homer-017,homer-019'; E=/beegfs/scratch/user/hdejean/pisco/eval_data; M=/beegfs/scratch/user/hdejean/pisco/expQ/longread
expmon launch --force --exp longread --stage C -p gpu-be --exclude="$X" -c 4 --mem 16G --time 18:30:00 --output=$M/eval_seq_%j.out --error=$M/eval_seq_%j.out --env MNT=512 --env PX=1003520 scripts/longdoc/eval_seq.sbatch $M/ctl_P_s42/model pisco $E/mm_docqa_1500_1m $E/mm_naturalqa_1500 CML=4096 $E/text_mrqa_ood_1500 CML=1024 DML=5612 TOPK=1000 $E/longdoc_pages_1500_p10 $E/longdoc_pages_1500_p40
(same for ctl_P_s43)
expmon launch --force --exp longread --stage C -p gpu-be --exclude="$X" -c 4 --mem 16G --time 12:00:00 --output=$M/eval_seq_%j.out --error=$M/eval_seq_%j.out --env MNT=512 --env PX=1003520 scripts/longdoc/eval_seq.sbatch $M/ctl_P_s42/model base $E/mm_docqa_1500_1m $E/mm_naturalqa_1500 CML=4096 $E/text_mrqa_ood_1500
```
Guard that comes with it: within 15 minutes of start, each log must show no `Error 802` line and `expmon occupancy` must show GPU memory in use; otherwise the loop kills the cell and stops (no 4th launch). Worth telling the cluster admin: homer-011, 012, 013 (and probably 014, 017, 019) need the fabric manager restarted.

## May the loop launch the three cap-512 yardstick evals a third time, only on nodes not rebooted last night?
In plain words: yes = the two control finetunes and the uncompressed decoder get re-measured at a 512-token answer cap (needed before any training arm is judged); cost ≈ 15 GPU-hours, inside arm C's budget of 15.

**This is the SAME question as the one above, kept only because the tool restores it; its heading's count is stale.** It would be the 4th launch (3 launches × 3 evals = 9 failed attempts). A yes to either question is a yes to recommendation A of the question above, nothing more.

**What happened (2026-12-10).** Each of the three evals was launched three times. All nine failed attempts were node faults; none was caused by the code:
| launch | node | what the node did |
|---|---|---|
| 1st (02:26) | homer-011 | killed the job in 1 s before it wrote a log (also killed another user's job) |
| 2nd (02:27) | homer-012 | torch could not start CUDA (`Error 802: system not yet initialized`); the eval fell back to the CPU: 0 MiB GPU memory, 0 rows done after 25 min |
| 3rd (02:54) | homer-013 | same `Error 802`, killed after 2 min |

**Why.** Every gpu-be node rebooted between 2026-12-09 23:49 and 2026-12-10 00:57 is broken or suspect: homer-011, 012, 013, 014, 017, 019 (`scontrol show node … BootTime`). The nodes booted on 2026-12-07 were not touched: homer-010 runs two jobs of the sibling campaign on the GPU now (23 GB and 32 GB in use); homer-016, 018, 020 booted the same day as homer-010 and are untested by our jobs. On 8-GPU A100 SXM nodes, Error 802 usually means the NVSwitch fabric manager service did not start after the reboot ([NVIDIA forum](https://forums.developer.nvidia.com/t/error-802-at-device-access-on-an-a100-node-with-cuda-11-5/193971), [NVIDIA NIM troubleshooting](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/cuda-driver.html)). Only a cluster admin can fix that.

**Why the loop cannot just relaunch.** The law allows at most 2 relaunches per cell (CAMPAIGN.md, pre-authorised actions, first row); both are used. The cost is more than the 5 GPU-hours that the standing rule lets the loop accept without the owner.

**Options**
| option | what happens | cost |
|---|---|---|
| A. fourth launch, only on the nodes booted 2026-12-07 (recommended) | the yardstick is measured; results expected about 6 h after start | ≈ 15 GPU-h (house sets ~1.1 h per model; 10-page and 40-page sets ~5 h per control) |
| B. wait until an admin fixes the rebooted nodes, then launch A | same result, later; no risk of a 4th node fault | same, plus an unknown delay |
| C. leave the yardstick for now | the training half (arm F) still goes on; no training arm can be judged until the yardstick exists | 0 now |

**Recommendation: A.** Exactly these three launches, nothing else changed from the recorded launches 195760 / 195761 / 195762. The only differences are the exclude list and the log path (back to `expQ/longread/`; the 3rd launch wrote its logs under `expQ/longdoc/` because the launcher's own `#SBATCH --output` points there):
```
X='homer-[005-009],homer-[011-014],homer-017,homer-019'; E=/beegfs/scratch/user/hdejean/pisco/eval_data; M=/beegfs/scratch/user/hdejean/pisco/expQ/longread
expmon launch --force --exp longread --stage C -p gpu-be --exclude="$X" -c 4 --mem 16G --time 18:30:00 --output=$M/eval_seq_%j.out --error=$M/eval_seq_%j.out --env MNT=512 --env PX=1003520 scripts/longdoc/eval_seq.sbatch $M/ctl_P_s42/model pisco $E/mm_docqa_1500_1m $E/mm_naturalqa_1500 CML=4096 $E/text_mrqa_ood_1500 CML=1024 DML=5612 TOPK=1000 $E/longdoc_pages_1500_p10 $E/longdoc_pages_1500_p40
(same for ctl_P_s43)
expmon launch --force --exp longread --stage C -p gpu-be --exclude="$X" -c 4 --mem 16G --time 12:00:00 --output=$M/eval_seq_%j.out --error=$M/eval_seq_%j.out --env MNT=512 --env PX=1003520 scripts/longdoc/eval_seq.sbatch $M/ctl_P_s42/model base $E/mm_docqa_1500_1m $E/mm_naturalqa_1500 CML=4096 $E/text_mrqa_ood_1500
```
Guard that comes with it: within 15 minutes of start, each log must show no `Error 802` line and `expmon occupancy` must show GPU memory in use; otherwise the loop kills the cell and stops (no 4th launch). Worth telling the cluster admin: homer-011, 012, 013 (and probably 014, 017, 019) need the fabric manager restarted.

## May the loop start the first long-input finetune (seed 42, ≈ 20 GPU-hours, ~16 h)?
In plain words: yes = the decoder is trained once on document rows of 10 to 40 pages (up to ~4,800 compressed slots per row instead of at most 488 today), the one test this campaign exists for; cost ≈ 20 GPU-hours of the 51 budgeted for training.

**Why the owner is asked.** The law stops the loop before the first full long-input finetune, the step that cannot be undone cheaply (CAMPAIGN.md, Budget and caps, "Owner checkpoint").

**The feasibility checks (arm F) all pass:**
| check | bar | measured | job |
|---|---|---|---|
| compressed-slot count equal on both sides (compressor = decoder) | every row | 3,000 / 3,000 long rows, 0 errors | audit 195788 |
| compressed slots per long row ↑ | median ≥ 1,000, max ≥ 4,000 | median 2,395, max 4,843 (10 / 20 / 40 pages = 1,198 / 2,396 / 4,791) | 195788 |
| decoder prompts over the 6,144-token limit ↓ | 0 | 0 (longest 5,134) | 195788 |
| untouched rows give the control's exact input | 200 / 200 | 200 / 200 (token ids and slot counts) | 195788 |
| depth of the answer page in a long row | each tenth 5-15% | 9.6-10.8% | 195788 |
| GPU memory on one 80 GB A100 ↓ | no out-of-memory | peak 58.6 GiB, GPU 97% busy | 20-step smoke 195790 |
| training loss | finite, no NaN | .555 at step 10 → .522 at step 20 (control .575 → .535 at the same steps) | 195790 |
| projected wall of the full run (437 steps = 28,000 rows = 1 epoch) ↓ | ≤ 18 h | 130.5 s per step (step 10 to 20) × 437 = 15.8 h | 195790 |

**Long-row mix chosen:** the law's starting mix, unchanged: 3,000 of the 20,000 document rows made long (1,000 each at 10 / 20 / 40 pages), the other 25,000 rows exactly as the control saw them. No reason to shrink it: the wall fits under 18 h.

**Two things to know before saying yes:**
1. The yardstick at a 512-token answer cap (arm C) is not measured yet: its 3 evals wait for the question above. The law wants its table in this question; it cannot be there. Training does not need the yardstick; reading the training result does, and the law still forbids reading any training number before the yardstick passes its health checks.
2. The smoke ran on the real row mix, not "the 40-page rows first" as the law's F2 line says: the trainer shuffles its rows and its code (`pisco/**`) may not be edited by the loop. About 46 of the 1,280 smoke rows are expected to be 40-page rows, each its own forward pass at batch size 1, so the worst-case memory was almost surely hit (inferred from the row counts, not counted). A smoke made only of 40-page rows would cost ≈ 5 GPU-hours more (over arm F's 2) and time a run nobody plans.

**Options**
| option | what happens | cost |
|---|---|---|
| A. start seed 42 now (recommended) | trained model in ~16 h; the yardstick evals run beside it if the question above gets a yes | ≈ 20 GPU-h (wall cap 19.8 h) |
| B. measure the yardstick first, then decide | same model, ≥ 6 h later; the owner sees the yardstick before the training spend | same, later |
| C. first a smoke on 40-page rows only (the law's F2 line read literally) | an upper bound on time per step | +≈ 5 GPU-h, then A |

**Recommendation: A.** Exactly this launch (the smoke's partition, constraint and exclude list; `gpucap land a100 1` said yes at 05:51, 10 free nodes):
```
expmon launch --exp longread --stage T -p gpu -C gpu_a100 --exclude='homer-[011-014],homer-017,homer-019' -c 8 --mem 66G --time 20:00:00 scripts/longread/ft_long.sbatch 42
```
`--time` = 130.5 s × 437 steps × 1.25 = 19.8 h; `--mem` = the smoke's peak host memory 42.9 GiB × 1.5 = 64.4 → 66G (both rules of CAMPAIGN.md). The launcher's own config check kills the run on any setting that differs from the control beyond the 3 allowed ones. After this yes, the law pre-authorises seed 43 (only if seed 42 shrinks the 40-page drop by ≥ 1.2 pt) and every arm-T eval.
