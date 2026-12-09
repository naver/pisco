In plain words: the three evals that re-measure the yardstick at a 512-token answer cap died three times on broken GPU nodes (launched 3 times each); saying yes lets the loop launch them a fourth time on nodes known to work (about 15 GPU-hours, already inside this step's budget).

## May the loop launch the three cap-512 yardstick evals a fourth time, only on nodes not rebooted last night?
In plain words: yes = the two control finetunes and the uncompressed decoder get re-measured at a 512-token answer cap (needed before any training arm is judged); cost ≈ 15 GPU-hours, inside arm C's budget of 15.

**What happened (2026-12-10).** Each of the three evals was launched three times. All nine failed attempts (3 launches × 3 evals) were node faults; none was caused by the code:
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
