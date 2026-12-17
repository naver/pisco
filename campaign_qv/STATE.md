# STATE — campaign qv   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **The new stage 2 trained to the end and is healthy** (job 199964, verdict best): COMPLETED 0:0 in 1-09:50:53 =
  33.8 GPU-h on one A100, 2,489 of 2,489 steps = 159,289 pages = one pass, 0 NaN / 0 inf in 248 logged loss points,
  0 OOM, 0 traceback, config check against the control stage 2 **5 differences / 0 unexpected** (only the collator
  and its four new settings). Task mix as ordered: `[mm-qa]` 129,285 pages / 509,818 questions, `[mm-val]` 73,216
  pages (8,473 chart tables + 64,743 number-line targets), drawn per worker at 35,002 rows: `qa` 24.7% of rows +
  3.6% `qa_no_question` fallbacks = 28.3%. Held-out rebuild Rouge-L .632 → .751 over the pass. Its loss is NOT
  comparable with the control's (different tasks) — reported, decides nothing.
- **GATE 1 PASSES: the two new tasks did not cost the slots their general content** (job 200735, 2.1 GPU-h, verdict
  best). Page word recall, new − control, paired per page: **−1.8 pt [−4.1, +0.6] on the 360 gold pages of the house
  document set** (145 pages better / 170 worse, sign p 0.18) and **+2.2 pt [−1.8, +6.4] on the 100 held-out dense
  PDF pages** (44/54, p 0.36). The guard needed ≤ −3 pt with the CI wholly below 0 to stop the finetunes; it did not
  fire, so the finetunes started. Per source: InfoVQA −2.9, MP-DocVQA −2.0, SlideVQA −0.5. Pages whose gold answer
  is in the rebuild: 213 of 360 (new) against 208 (control). The nine code md5s and the node exclusion matched the
  control's rebuild job 198524 exactly, so the pairing is the one the law protects.
- **WIRING CHECK PASSES: both new tasks were really learned** (jobs 200734 + 200736, 1.0 GPU-h, verdict best/closed).
  *Questions*, on the 2,400 generated detail questions (SEEN data for the new model, an untrained task for the
  control — favourable by construction, closes nothing): judge **+3.1 pt [+1.6, +4.7]** (.807 vs .776) and exact
  match **+11.5 pt [+9.8, +13.2]** (.642 vs .527), n 2,400 paired, McNemar p < 0.001 both, `judge_unparseable` 0 on
  both sides. *Values*, from gate 1's own rebuilds: number recall **+1.8 pt [−1.2, +4.8]** on the gold pages
  (152 pages up / 89 down, sign p 5.9e-05) and **+4.7 pt [−0.2, +9.4]** on the dense pages (53/29, p 0.011); the
  number-minus-other-words deficit shrinks **−6.4 [−8.7, −4.2] → −2.7 [−5.1, −0.5]** pt (gold) and **−8.0 → −5.5**
  (dense). The law's stop condition (under +10 pt on the probe AND number recall inside ±1.2 pt) did not fire on
  either half.
- **The cost of that detail is paid in ordinary words**: on the gold pages other-word recall is −2.4 pt [−4.7, +0.0]
  (126 pages up / 173 down, sign p 0.008) and name-like words −1.2 pt [−3.7, +1.4] (97/144, p 0.003). At a fixed
  slot budget the new tasks moved *what* the slots keep, they did not add capacity.
- **Number recall is a usable metric, paired** (CPU jobs 200032 + 200036, 0 GPU-h): on the 100 dense pages the
  slotcheck overfit model was trained on, number recall .607 → .922 = **+31.5 pt [+26.8, +36.3]**, 87 pages up / 6
  down, sign p 1.65e-19, n 98; the number-minus-other deficit collapses −11.0 → −0.6 pt. The known positive the
  question review asked for is complete.
- `provisional:` **head-room before the arm** (CPU job 200031, 0 GPU-h, n 360 gold pages): the control finetune
  `ft_D_s42` gets 90 of the 360 wrong with the gold answer present in the uncompressed reference; **51 of the 90
  (14.2%) have the answer in the page rebuild, 39 (10.8%) do not**; judge .749 when the answer is rebuilt (n 203)
  vs .418 when it is not (n 67). Why provisional, both points the verifier raised and kept: (1) the join is
  cross-checkpoint — the answers are the finetune's, the rebuild its stage-2 start model's; (2) the split has no
  known-positive control. It is stable across rebuilding checkpoints (the production stage-2 model gives 49/41 on
  the same 90 questions against 51/39).

**Open, and running**
- **Arm F, the two finetunes that decide the campaign** (jobs 201166 seed 42 on homer-019, 201167 seed 43 on
  homer-012, launched 2026-12-18 06:49): 28,000 rows = 437 steps = one pass each, the control finetune recipe with
  ONE change — the start model `expQ/qgen/QV/model`. Config check inside each job: **3 differences, 0 unexpected**
  (`model_name_or_path` + the two dtype overrides, exactly the control finetune's allow list). ~11 h each
  (the control measured 10:55:48 / 10:52:31), `--time 13:45:00` = the control's own wall.
- **Stage 2 WITHOUT the finetune, new-model side** (job 201168, ~1.5 h): documents, photographs and text read
  straight off the stage-2 model with arm F's eval launcher and settings. Reported, gates nothing. The control side
  (through `expQ/qgen/D_s2/model`) is the next wake's first launch.
- Gate 2 is unread: no answer number for arm F yet.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | eta | note)
- 201166 | F, finetune seed 42 | RUNNING since 06:49 | min | 0/437 steps of 28,000 rows | ~11 h (≈ 2026-12-18 18:00) | config check 3 diffs / 0 unexpected; pairs with `expQ/firstshot/ft_D_s42`
- 201167 | F, finetune seed 43 | RUNNING since 06:49 | min | 0/437 steps of 28,000 rows | ~11 h | same, seed 43; pairs with `ft_D_s43`
- 201168 | stage 2 without the finetune, new model | RUNNING since 06:49 | min | 3 sets × 1,500 questions | ~1.5 h | documents, photos, text; `--time 2:15:00` from the control's 6-set job 1:46:03 × 1.25
- 199964 | QV stage 2 | COMPLETED 0:0 | 33:48 | 2,489/2,489 steps = 1 epoch | — | verdict best, health PASS
- 200735 | gate 1 recall | COMPLETED 0:0 | 2:04 | 360 + 100 pages | — | verdict best, gate 1 passes
- 200736 | wiring check, new model | COMPLETED 0:0 | 28:12 | 2,400 questions | — | verdict best, both tasks took
- 200734 | wiring check, control | COMPLETED 0:0 | 32:39 | 2,400 questions | — | verdict closed (control side)
- 200031 / 200032 / 200036 | ceiling + number known positive (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdicts best

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 199964 — launched under `--exp qv` by the pisco chat before wake 1; adopted at wake 1, finished this wake.
- Not this campaign's and not touched: 201138 (campaign firstshot, arm T frozen finetune seed 43), 195708 (the
  expmon daemon), 198427 (another project).

## Open arms and the next decision for each
| arm | state | next decision |
|---|---|---|
| **QV** — stage 2 with detail questions (0.2) + values (0.1) | DONE, healthy, gates 1 + wiring check passed | nothing left: it feeds arm F |
| **F** — two finetunes from QV, seeds 42 and 43 | both RUNNING, ~11 h | health at the end (437/437 steps, no NaN, last-10 loss beside the control's), then launch their six evals exactly as the control's reads were launched (`scripts/longdoc/eval_seq.sbatch`, `MNT=512 PX=1003520`), then gate 2 |
| **stage 2 without the finetune** | new-model side RUNNING (201168) | launch the control side (`expQ/qgen/D_s2/model`, same 3 sets, same launcher) next wake, then the five-row table |
| **held-out detail questions** (≤ 3 GPU-h, reported) | not started | only useful if gate 2 misses; decide after gate 2 |
| **the one allowed repeat** | named, not started | no ready set exists (see the law): if arm F lands promising it becomes ONE owner question, never a wake launch |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ belonging to this campaign; all four jobs of the wait COMPLETED 0:0.
- Arm QV end of pass: `train_runtime` 1.217e+05 s, 48.9 s/it, last logged loss .840 (ce .722, kd .236) against
  2.329 (ce 1.645, kd 1.367) at step 10; grad_norm finite throughout (two spikes, 50.2 and 14.2, no NaN).
- Held-out eval over the pass: loss 1.121 / .893 / .995 / .946 / .719 / .791 / .518 / .867 / .723 / .827 and
  Rouge-L .632 / .704 / .675 / .672 / .749 / .751 / .773 / .700 / .732 / .751 at 0.1 … 1.0 epoch.
- Gate-1 job: nine code md5s identical to the control's job 198524 header, same `--exclude homer-[005-009]`, both
  passes written (`expQ/firstshot/recall/qv_docqa.json`, `qv_heldout.json`), exit 0.
- Arm F at launch: both jobs past their config check within 3 minutes, 3 differences / 0 unexpected each.
- Capacity at launch: 29 free GPUs cluster-wide, 2.4 T free disk (floor 200 G).

## Budget (law: 80 GPU-h for the campaign, owner checkpoint past 75)
Spent: arm QV **33.8** (of 40 budgeted), gate-1 recall **2.1** (of 2), wiring check **1.0** (of 1), CPU reads 0.
Running: arm F **≈ 22** (two × 11) and the stage-2 read **≈ 1.5** of its 4. Committed total ≈ 60.4 of 80.
Still to come: arm F's six evals (≈ 6, one `eval_seq` job per seed), the control side of the stage-2 read
(≈ 1.5). Cells: **10 of the law's 14** launched under `--exp qv` (the figure is informational, not enforced);
the three jobs still planned bring it to 13, so the optional held-out-detail-question read (4 more cells)
would need the owner to raise the figure — it is only worth asking if gate 2 misses.

## Code changed this wake (the tick commits it)
- None. No source file was edited; no patch was needed. `docs/qv_results.md` rewritten with gate 1, the wiring
  check and the arm-F status; `campaign_qv/known_issues.md` gained one row.

## Deviation from the law to record (no rule relaxed)
- The law's arms table says the recall reads run "QV and D in ONE job per set". The control's rebuilds were produced
  on 2026-12-14 by campaign firstshot (jobs 198524 / 198525), so job 200735 ran the new model's two passes in one
  job and paired against those files; the nine code md5s and the node exclusion match, which is what the rule
  protects. Cheaper (2.1 GPU-h against 2 budgeted, within rounding), not more expensive. Recorded at wake 2, closed
  now that the read is done and the md5s were verified in the job's own header.
- The law's gate-1 line also lists new-type pages (`firstshot_recall_pages`) as "reported beside it, deciding
  nothing". That third pass was not run (the job carried the two gate sets only). Not needed for any decision; it
  can be added later for ≈ 0.8 GPU-h if the gate-2 table wants it.
- The law's state table suggested the CPU-only config check `scripts/qgen/ft_qv.sbatch <seed> cfg` as a cheap step
  before the finetunes. It was skipped: the real launcher runs the same `config_check.py` in the first minutes and
  kills the run on a mismatch, and both runs printed "3 difference(s), 0 unexpected -> OK" within 3 minutes. No
  GPU-hours were at risk and a submission slot was saved for the stage-2 read.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE. The ALERT on file is the verifier's own failed run (max-turns,
2026-12-17 20:01) — it means wake 2's claims were never machine-checked, not that anything is wrong with the
campaign; this wake re-derived every one of them from the job logs and files, and the numbers above are the ones
`expmon grid` now carries as probes on 200735 / 200736.
