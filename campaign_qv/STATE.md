# STATE — campaign qv   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Arm F can be paired straight against the recorded control finetune reads: every eval file the law names is
  byte-identical today to the version those reads logged (`eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py`
  ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007, launcher `scripts/longdoc/eval_seq.sbatch`
  a0a2a212 in the logs of jobs 199747 / 199748; `pisco/mm_collator.py` 5a8bb256 = the blob of commit f15c672, clean;
  `scripts/paired_judge.py` b1b5135d clean). **No control re-read is needed — 5 GPU-h released.**
- Head-room before the arm (CPU job 200031, 0 GPU-h, n 360 gold pages of the house document set): the control
  finetune `ft_D_s42` gets 90 of those 360 wrong with the gold answer present in the uncompressed reference
  transcription; **51 of the 90 (14.2% of 360) have the answer in the model's own page rebuild** (the slots hold it,
  the answer step fails it) and **39 (10.8%) do not** (it did not survive compression). Judge accuracy .749 when the
  answer is rebuilt (n 203) vs .418 when it is not (n 67).
- Number recall now has the known positive the question review asked for (CPU job 200032, 0 GPU-h): on the 100 dense
  pages the slotcheck overfit model was trained on, number recall .607 → .922 and the number-minus-other-words
  deficit −11.0 pt [−15.5, −6.6] → −0.6 pt [−2.5, +1.1], n 98 pages. The metric registers a known difference, so it
  may carry a reported claim at gate 1; it still gates nothing.

**Open, and running**
- **Arm QV, the stage 2 with questions and values** (job 199964): 34 of 2,489 steps = about 2,200 of 159,289 pages
  of its single pass, 49 s/step, on track for ~34 h. Healthy: loss 2.329 → 1.96 (ce 1.478, kd 0.965), grad_norm 2.76,
  no NaN; the task mix printed at start-up is `qa` 0.300 = detail questions 0.200 + values 0.100, over 129,285 pages
  with questions and 73,216 pages with a value target. Nothing can be decided from this loss (different tasks from
  the control's) — the law says so.
- Paired form of the number known positive (job 200036) is held until the tick commits this wake's code, then runs.
- The two finetunes (arm F) and the recall reads wait on arm QV. Gate 1 and gate 2 are unread.

## Owned jobs (jobid | arm | state | elapsed | epoch or step/total | eta | note)
- 199964 | QV stage 2 | RUNNING | 0:34 h | 34/2,489 steps = 2,176 of 159,289 pages, 0.014 epoch | ~34 h | launched by the pisco chat 2026-12-16 18:46, adopted by this wake; wall 48 h, ample
- 200031 | CEIL (CPU, 0 GPU-h) | COMPLETED exit 0 | 0:01 | — | — | verdict best, the ceiling read above
- 200032 | NUMKP (CPU, 0 GPU-h) | COMPLETED exit 0 | 0:01 | — | — | verdict best, the number known positive above
- 200036 | NUMKP paired (CPU, 0 GPU-h) | PENDING, held by `--after-commit` | — | — | minutes once released | smoke of the `--pair` option added to `scripts/qgen/recall_by_class.py` this wake

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 199964 (above) — launched under `--exp qv` by the pisco chat before the first wake; adopted, not duplicated.
- Not this campaign's and not touched: 199944 / 199949 / 199950 (exp nested), 199851 (exp lowrate), 195708 (the
  expmon daemon), the `mm_rrk_data` and `mm_bench` jobs of other projects.

## Open arms and the next decision for each
| arm | state | next decision |
|---|---|---|
| **QV** — stage 2 with detail questions (0.2) + values (0.1) | RUNNING, 1% of one pass | health at the end: 2,489/2,489 steps, no NaN, task counts; then gate 1 |
| **gate 1 + manipulation check** — page recall QV − D, and did the new tasks take | waits on QV | recall reads (2 GPU-h, one job per set) + the probe read on `eval_data/qgen_probe_2400` (~1 GPU-h). Finetunes start unless QV − D on the 360 eval gold pages is ≤ −3 pt with its CI below 0, or the arm looks mis-wired |
| **F** — two finetunes from QV, seeds 42 and 43 | waits on gate 1 | 22 GPU-h + 6 of evals; gate 2 = documents ≥ +3 pt, CI above 0, both seeds |
| **the one allowed repeat** | named, not started | no ready set exists (see the law): if arm F lands promising it becomes ONE owner question, never a wake launch |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: 199964 RUNNING OK; no ✗ belonging to this campaign. 11 ✗ lines belong to other campaigns.
- Arm QV loss trace: step 10 → 2.329, step 20 → 2.018, step 30 → 1.96; ce 1.645 → 1.478, kd 1.367 → 0.965; grad_norm
  0.79 / 1.19 / 2.76; no NaN in any logged point. 49–55 s/step, stable.
- Start-up mix lines present and correct: `[mm-qa]` 129,285 pages / 509,818 questions, up to 5 turns, several
  documents p=0.5; `[mm-val]` 73,216 pages (8,473 chart tables + 64,743 number-line targets), target cap 512.
- Both CPU reads exited 0 in under a minute; the first reproduced the shape of firstshot's recorded join.
- Capacity: 2 GPUs free cluster-wide; 4.6 T free disk (floor 200 G). No GPU launch was needed this wake.

## Code changed this wake (the tick commits it)
- `scripts/qgen/recall_by_class.py`: **+35 lines**, one optional flag `--pair NAME_A,NAME_B` that prints the paired
  per-page difference of the two models' recall per word class with a bootstrap 95% CI and a sign test. Off by
  default; without it the output is byte-identical to job 200032's (the law's gate 1 needs a *paired* number-recall
  read and `scripts/longdoc/recall_pair.py`, which pairs, may not be edited and has no word-class filter).
  Smoke: job 200036.
- `campaign_qv/CAMPAIGN.md`: tightened — the md5 result above (spend removed), the number-recall known positive, the
  manipulation check before the finetunes, and the named repeat data. No rule relaxed, no cap raised.
- `docs/qv_results.md`: created, the owner-facing table of the two reads above.

## Blockers / needs the owner
None. No BLOCKED.md. The three pieces of advice in `QUESTION_REVIEW.md` are all answered in the law:
the manipulation check is scheduled before the 22-GPU-h finetunes, number recall has its known positive, and the
repeat data is named (and shown not to exist ready-made, so it will be one owner question *if* arm F lands promising).
