# STATE — campaign qv   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **The new stage 2 trained to the end and is healthy** (job 199964, verdict best): COMPLETED 0:0 in 1-09:50:53 =
  33.8 GPU-h on one A100, 2,489 of 2,489 steps = 159,289 pages = one pass, 0 NaN / 0 inf in 248 logged loss points,
  0 OOM, 0 traceback, config check against the control stage 2 **5 differences / 0 unexpected** (only the collator
  and its four new settings). Task mix as ordered: `qa` 24.7% of rows + 3.6% `qa_no_question` fallbacks. Held-out
  rebuild Rouge-L .632 → .751 over the pass. Its loss is NOT comparable with the control's — decides nothing.
- **GATE 1 PASSES: the two new tasks did not cost the slots their general content** (job 200735, 2.1 GPU-h, verdict
  best). Page word recall, new − control, paired per page: **−1.8 pt [−4.1, +0.6] on the 360 gold pages of the
  house document set** (145 better / 170 worse, sign p 0.18) and **+2.2 pt [−1.8, +6.4] on the 100 held-out dense
  PDF pages** (44/54, p 0.36). The guard needed ≤ −3 pt with the CI wholly below 0 to stop the finetunes; it did
  not fire. Per source: InfoVQA −2.9, MP-DocVQA −2.0, SlideVQA −0.5. The nine code md5s and the node exclusion
  matched the control's rebuild job 198524 exactly.
- **WIRING CHECK PASSES: both new tasks were really learned** (jobs 200734 + 200736, 1.0 GPU-h). *Questions*, on
  the 2,400 generated detail questions (SEEN data for the new model, an untrained task for the control — favourable
  by construction, closes nothing): judge **+3.1 pt [+1.6, +4.7]** (.807 vs .776) and exact match **+11.5 pt
  [+9.8, +13.2]** (.642 vs .527), n 2,400 paired, McNemar p < 0.001 both. *Values*, from gate 1's rebuilds: number
  recall **+1.8 pt** on gold pages (152 up / 89 down, sign p 5.9e-05) and **+4.7 pt** on dense pages (53/29,
  p 0.011); the number-minus-other-words deficit shrinks −6.4 → −2.7 pt (gold) and −8.0 → −5.5 (dense).
- **The cost of that detail is paid in ordinary words**: on gold pages other-word recall −2.4 pt [−4.7, +0.0]
  (126/173, p 0.008), name-like words −1.2 pt (97/144, p 0.003). At a fixed slot budget the new tasks moved *what*
  the slots keep; they did not add capacity.
- **Number recall is a usable metric, paired** (CPU jobs 200032 + 200036, 0 GPU-h): on the 100 dense pages the
  slotcheck overfit model was trained on, number recall .607 → .922 = **+31.5 pt [+26.8, +36.3]**, 87 up / 6 down,
  sign p 1.65e-19, n 98; the number-minus-other deficit collapses −11.0 → −0.6 pt.
- **ARM F IS TRAINED AND HEALTHY — both deciding finetunes finished this wake** (jobs 201166 seed 42, 201167 seed
  43, verdicts best): COMPLETED 0:0 in 10:55:14 (homer-019) and 10:59:43 (homer-012) = **21.9 GPU-h together**,
  437/437 steps = 28,000 rows = one pass each, 0 NaN / 0 inf in 63 logged loss points each, 0 OOM, 0 traceback,
  config check **3 differences / 0 unexpected** in both (`model_name_or_path` + the two dtype overrides = the
  control finetune's own allow list). Last-10 training loss .3862 / .3953 beside the control finetunes' .3848 /
  .3892; final held-out eval loss .2996 / .3713 beside .2966 / .3304 — health only, decides nothing. Models at
  `expQ/qgen/ft_QV_s42/model` and `ft_QV_s43/model`.
- **Gate 2's blocking known positive is recovered** (0 GPU-h, files that already existed): the uncompressed decoder
  beats the control finetune `ft_D_s42` on the same 1,500 document questions by **+18.3 pt [+15.9, +20.5]**
  (319 won / 44 lost, McNemar p < 0.001). The law required ≥ +10 before paying for any eval.
- **The eval-code pairing still holds, re-checked this wake**: `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py`
  ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py` b1b5135d, `pisco/model.py` 2a1cc007,
  `pisco/mm_collator.py` 5a8bb256, launcher `scripts/longdoc/eval_seq.sbatch` a0a2a212 — all identical to the
  control reads' logs (jobs 199747 / 199748). Arm F pairs straight against the recorded `ft_D` reads; no control
  re-read is needed.
- **Stage 2 WITHOUT the finetune, new-model side, is read** (job 201168, 1.1 GPU-h, verdict best; reported, gates
  nothing): COMPLETED 0:0 1:07:26, 3 sets × 1,500 rows, `judge_unparseable` 0 on all three, 0 `exceeds`. Judge
  accuracy reading `expQ/qgen/QV/model` straight: **documents .6100, photographs .6747, text (MRQA out-of-domain)
  .6940**. Paired against the control FINETUNE `ft_D_s42` on the same questions (n 1,500 each): documents
  **−3.1 pt [−5.3, −0.8]** (114 won / 160 lost, p 0.006), photographs −1.7 pt [−3.6, +0.3] (p 0.11), text −1.8 pt
  [−3.7, +0.1] (p 0.07). So a model that never saw the finetuning set is within 2–3 pt of a finetuned one.
  **This is not yet attributable to the two new tasks**: the control stage 2 must be read the same way (job 201221,
  launched this wake) before anything is said about the finetune's remaining value.
- `provisional:` **head-room before the arm** (CPU job 200031, 0 GPU-h, n 360 gold pages): the control finetune
  `ft_D_s42` gets 90 of the 360 wrong with the gold answer present in the uncompressed reference; **51 of the 90
  (14.2%) have the answer in the page rebuild, 39 (10.8%) do not**; judge .749 when the answer is rebuilt (n 203)
  vs .418 when it is not (n 67). Still provisional for the two reasons the verifier kept: (1) the join is
  cross-checkpoint — the answers are the finetune's, the rebuild its stage-2 start model's; (2) the split has no
  known-positive control. Stable across rebuilding checkpoints (the production stage-2 model gives 49/41 on the
  same 90 questions against 51/39).

**Open, and running**
- **Gate 2, the reads that decide the campaign** (jobs 201219 seed 42, 201220 seed 43, launched 2026-12-18 18:2x,
  ~1 h 50 m each): the six sets the control finetunes were read on — documents (`mm_docqa_1500_1m`), photographs
  (`mm_naturalqa_1500`), held-out documents, held-out charts, text (`CML=4096 text_mrqa_ood_1500`), HotpotQA
  (`TOPK=10`) — in ONE job per seed, launched byte-for-byte as the control's reads (job 199747 / 199748) with only
  the model path changed. Bar: **documents ≥ +3 pt with the CI above 0 at BOTH seeds, no guard (photographs, text)
  losing ≥ 1 pt with its CI wholly below 0.**
- **The control side of the no-finetune stage-2 read** (job 201221, ~1 h 10 m): `expQ/qgen/D_s2/model` on the same
  three sets, job 201168's launch line with only the model path changed. Completes the five-row table.
- No answer number for arm F yet: gate 2 is unread.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | eta | note)
- 201219 | gate 2, seed 42 | RUNNING since 18:2x | min | 6 sets (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 rows) | ~1 h 50 m | `--time 2:15:00` = the control's six-set wall 1:47:26 × 1.25; pairs with `expQ/firstshot/ft_D_s42/eval/`
- 201220 | gate 2, seed 43 | RUNNING since 18:2x | min | same six sets | ~1 h 50 m | pairs with `expQ/firstshot/ft_D_s43/eval/`
- 201221 | stage 2 without the finetune, control side | RUNNING since 18:2x | min | 3 sets × 1,500 rows | ~1 h 10 m | pairs with job 201168's three files
- 201166 | F, finetune seed 42 | COMPLETED 0:0 | 10:55:14 | 437/437 steps = 28,000 rows = 1 epoch | — | verdict best, health PASS
- 201167 | F, finetune seed 43 | COMPLETED 0:0 | 10:59:43 | 437/437 steps = 28,000 rows = 1 epoch | — | verdict best, health PASS
- 201168 | stage 2 without the finetune, new model | COMPLETED 0:0 | 1:07:26 | 3 × 1,500 questions | — | verdict best, numbers above
- 199964 | QV stage 2 | COMPLETED 0:0 | 33:48 | 2,489/2,489 steps = 1 epoch | — | verdict best, health PASS
- 200735 | gate 1 recall | COMPLETED 0:0 | 2:04 | 360 + 100 pages | — | verdict best, gate 1 passes
- 200736 / 200734 | wiring check, new / control | COMPLETED 0:0 | 28:12 / 32:39 | 2,400 questions each | — | verdicts best / closed
- 200031 / 200032 / 200036 | ceiling + number known positive (CPU, 0 GPU-h) | COMPLETED exit 0 | — | — | — | verdicts best

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- 199964 — launched under `--exp qv` by the pisco chat before wake 1; adopted at wake 1, finished at wake 3.
- Not this campaign's and not touched: 195708 (the expmon daemon), 198427 (another project).

## Open arms and the next decision for each
| arm | state | next decision |
|---|---|---|
| **QV** — stage 2 with detail questions (0.2) + values (0.1) | DONE, healthy, gate 1 + wiring check passed | nothing left: it feeds arm F |
| **F** — two finetunes from QV, seeds 42 and 43 | both TRAINED and healthy; their six-set reads running | when 201219 + 201220 end: run `scripts/paired_judge.py` per set against `expQ/firstshot/ft_D_s4{2,3}/eval/` (stdlib-only, safe in the wake), then GATE 2 — documents ≥ +3 pt, CI above 0, both seeds; guards photographs and text |
| **stage 2 without the finetune** | new-model side read; control side running (201221) | when it ends: the five-row table (new stage 2 / control stage 2 / ft_QV_s42 / ft_D_s42 / uncompressed) and the two paired differences the law names |
| **held-out detail questions** (≤ 3 GPU-h, reported) | not started | only if gate 2 misses — AND it needs 4 more cells, past CAMP_MAX_CELLS=14 (13 used after this wake): it would be an owner question, not a wake launch |
| **the one allowed repeat** | named, not started | no ready set exists (see the law): if arm F lands PROMISING it becomes ONE owner question, never a wake launch |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ belonging to this campaign; all three jobs of the wait COMPLETED 0:0.
- Arm F seed 42: `train_runtime` 3.918e+04 s, `train_loss` .4036 over the pass, last-10 .3862, grad_norm .10–.64 in
  the last ten points, no NaN; seed 43: 3.944e+04 s, `train_loss` .4108, last-10 .3953, one grad_norm spike 1.617,
  no NaN. Both `=== EXIT CODE 0 ===`, both wrote `model/` and `checkpoint-437/`.
- Stage-2 read 201168: three `wrote …json` lines, `unparseable: 0` on each, `=== eval_seq set 3 rc=0`, exit 0.
- Capacity at launch: 36 free GPUs in gpu-be, 2.0 T free disk (floor 200 G).

## Budget (law: 80 GPU-h for the campaign, owner checkpoint past 75)
Spent and measured: arm QV **33.8** (of 40), arm F finetunes **21.9** (of 22), gate-1 recall **2.1** (of 2),
wiring check **1.0** (of 1), stage-2 read new side **1.1** (of 4), CPU reads 0. **Measured total 59.9.**
Running: gate-2 reads ≈ **3.6** (two × 1.8, budgeted 6) and the control stage-2 read ≈ **1.2**.
**Committed total ≈ 64.7 of 80**, which is everything the plan still needs — the campaign will close under budget.
Cells: **13 of CAMP_MAX_CELLS=14** launched under `--exp qv` after this wake.

## Code changed this wake (the tick commits it)
- None. No source file was edited; no patch was needed. `docs/qv_results.md` rewritten (new section 6 with arm F's
  health, the reference/uncompressed table and the recovered known positive; new section 7 with the no-finetune
  stage-2 read). `campaign_qv/known_issues.md` unchanged — no new symptom.

## Deviation from the law to record (no rule relaxed)
- The eval launcher writes its own log to `expQ/longdoc/eval_seq_%j.out` (hard-coded in its `#SBATCH --output`),
  so the three jobs launched this wake have their LOGS outside `expQ/qgen/**` while all their RESULTS land under
  `expQ/qgen/ft_QV_s4{2,3}/eval/` and `expQ/qgen/D_s2/eval/`. Changing `-o/-e` would have made the launch differ
  from the control's, which is what the pairing rule protects; the control's own reads logged to the same place.
  Same choice as wake 3 made for job 201168.
- The law's gate-1 line lists new-type pages (`firstshot_recall_pages`) as "reported beside it, deciding nothing".
  That third pass was never run (job 200735 carried the two gate sets only). Not needed for any decision; ≈ 0.8
  GPU-h if the gate-2 table later wants it.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE. The ALERT on file is the verifier's own failed run of 2026-12-18 06:42
(max-turns): it means wake 3's claims were never machine-checked, not that anything is wrong. Every claim above was
re-derived this wake from the job logs and result files and recorded as probes/verdicts on 201166, 201167, 201168
and 201219, so the next verifier can check them from the grid.
