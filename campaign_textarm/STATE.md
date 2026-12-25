# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 — 2026-12-25 20:15 → 20:40. Woken because the escalation check **returned one of the two owner questions
to this loop**: arm B's ~2 GPU-hour preparation is the law's own gate 0(d), not an owner decision. I took it:
**arm B's teacher labels are launched (job 206036)**. Its 20-step smoke cannot start yet — the campaign's two
training slots are both busy with the seed-43 finetunes. The budget question stays with the owner, now with a
second fact it needs: the campaign's **job counter** runs out before arm B can finish. No gate decided this wake;
both seed-43 finetunes are healthy and on schedule.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **DECIDED BY THIS LOOP (the returned question): arm B's preparation runs now.** The rule the escalation check
  quoted is the law's own gate 0(d) — "a 20-step smoke per new arm … s/step × steps × 1.25 fixes `--time`" — and
  the owner checkpoint in the law guards *"arm B's finetunes and arm S"*, not the preparation that must precede
  them. So: **job 206036** writes the teacher training answers of all 4,000 new page-type rows into
  `data/textarm_pagetype_ft_4k_teacher` (`scripts/textarm/label_check.sbatch label`, `-p gpu-be`,
  `--exclude='homer-[005-009]'`, `--time 2:00:00` sized from **1.09 s/row measured** on job 204974 — 4,000 rows ≈
  73 min plus load and merge, ×1.25). Cost ≈ **1.4 GPU-h** of the 120. The 31 GPU-h of arm B's two finetunes stay
  behind the owner. BLOCKED.md section 3 is deleted, as the escalation rule asks.
- **The 20-step smoke is NOT launched, and this is the reason:** a smoke is a training cell, and
  `CAMP_MAX_TRAIN=2` is saturated by arm W seed 43 (205957) and arm R seed 43 (205959). It is launched in the wake
  that finds a free slot — the same wake that reads gate A at seed 43 (job 205958 lands after 205957 ends).
- **NEW, and the owner needs it: the campaign's job counter, not only its GPU-hours, now binds arm B.**
  `CAMP_MAX_CELLS=30`; **28 are used** with job 206036. Arm B still needs 5 cells (smoke, 2 finetunes, 2 reads) =
  **33**, and arm S would take it to ≈ 40. The counter lives in `campaign.conf`, which this loop may never edit
  (hard rule 3), so the raise is the owner's. Written into BLOCKED.md section 2 beside the budget options, with
  the number asked for explicitly. The last 2 cells are reserved for the law's own pre-authorised relaunch of a
  seed-43 finetune that runs out of wall-clock time, plus its read.
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS, ON BOTH VERSIONS OF THE SET** (unchanged, verifier: supported).
  Paired per question, Qwen3-8B rubric judge, cap 512, PX 1003520, TOPK 4, uncompressed decoder minus the text arm
  `ft_Tfull`: the **600-question** held-out page-type set `data/textarm_pagetype_ft_4k_holdout` **.9167 vs .6917 =
  +22.5 pt** [+18.8, +26.3] (s42) and **.9167 vs .6617 = +25.5 pt** [+21.8, +29.3] (s43); the **450-question**
  annotation style check **.7822 vs .6356 = +14.7 pt** [+10.2, +18.9] (s42) and **.7822 vs .6378 = +14.4 pt**
  [+10.2, +18.7] (s43). Bar ≥ +10 pt at both seeds. Jobs 205960 / 205961 / 205962, 1.07 GPU-h,
  `expQ/textarm/gate_b/precondition.txt`, deliverable table 2d. Headroom sits in tables (+45 to +56 pt), web pages
  (+23 to +25) and diagrams (+19 to +21); app screens are saturated (+1.3 / +5.3, the compressed model already
  reads .940 / .900 there).
- **GATE 0 PASSES ON EVERY CHECK RUN; CLOSED for arms R and W**, 1.2 GPU-h of the 1.5 budgeted (deliverable
  table 1). Load-bearing numbers: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives
  **+0.000** on a self-pair, recovers **+18.3 pt** uncompressed − default finetune on documents (n 1,500 each,
  `expQ/textarm/gate0/instrument.txt` lines 7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows are cut at
  the 256-token limit (1,655 of 4,000, job 204721); arm W's rows are labelled **79.0%** of 12,000 against a 70%
  bar (job 204934), the 8,000 NEW rows alone bounded to **76.2–81.2%**; arm B's four new sets give **0 images
  confirmed by pixels** against all 8 evaluation sets, 32 set pairs (job 204972); arm B's own rows label at
  **86.0%** on 100 sampled rows (job 204974). **Still open for arm B:** the full teacher labels (206036, running)
  and the 20-step smoke (owed).
- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** Multi-hop
  text questions at 10 paragraphs, paired n 1,500: **the 4,000 text rows alone** (arm R − default finetune, both at
  the 256-token cut) = **.6633 vs .5780 = +8.5 pt** [+6.5, +10.6] p .000, 187 won / 59 lost; **the chunk limit
  alone** (T-full − arm R) = **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. They sum to the recorded
  +9.7 pt. Bar for "the rows carry it" met at this seed. Out-of-domain text: the whole effect is +2.3 pt, split
  +1.4 / +0.9, neither attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43
  (205959) must replicate.** Listed second difference: arm R trains 499 optimizer steps against the default
  finetune's 437, so this pair cannot separate "4,000 text rows" from "4,000 more rows of any kind" — that is arm
  S's job, and arm S is the arm proposed for dropping.
- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89 (bar ≥ +2 pt with the
  CI above 0 on either text set). Out-of-domain text +1.1 pt [−0.7, +2.9]. Cost guard holds: documents −1.4 pt
  [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8]. Against the default finetune: +12.9 pt multi-hop, +3.4 pt
  out-of-domain, flat on documents and photographs. All of it in bridge questions (+4.2 pt, n 1,197); comparison
  −0.3 pt (n 303). Job 205797, `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (205957) running.** Watch
  item, deciding nothing: held-out documents −3.8 pt [−8.2, +0.3] (n 365).
- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (204936) 624/624 steps = 39,936 of
  40,000 rows, 13.8 GPU-h, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected -> OK`,
  last-10 training loss mean .354 beside T-full s42's .3673 (health only). Arm R (204810 + 205796) 499/499 steps =
  31,936 rows, 18.3 GPU-h, `5 difference(s), 0 unexpected -> OK`, last-10 loss mean .380.
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so): arm R's seed-42 cell ran 120–148 s/step over steps 21–320
  and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell held 76.9–82.6 s/step across all 29 of
  its twenty-step blocks. The operational consequence stands whatever the cause: `--time` is sized from the
  slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm W seed 43 — job 205957**, at **89 of 624 steps** (≈ 5,700 of 40,000 rows) after 1 h 56, 74.9 s/step
  cumulative → ends ≈ 07:30 on 2026-12-26, inside `--time 18:30:00`. Loss .404–.462 at epoch 0.13, grad norms
  .17–.43, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected -> OK`.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797, `--time 3:00:00`.
- **Arm R seed 43 — job 205959**, at **75 of 499 steps** (≈ 4,800 of 31,936 rows) after 1 h 53, 106.7 s/step
  cumulative → ends ≈ 08:50 on 2026-12-26, inside `--time 26:30:00`. Loss .412–.461 at epoch 0.14, 0 NaN / 0 OOM /
  0 traceback, config check `5 difference(s), 0 unexpected -> OK`.
- **Arm R seed 43's gate-C read — job 205969**, chained `afterok:205959`, mirrors 205804 token for token.
- **Arm B's teacher labels — job 206036, submitted this wake**, 4,000 rows, `--time 2:00:00`, ≈ 1.4 GPU-h.
- **Arm B's 20-step smoke** — owed, waits for a free training slot.
- **Arm B's finetunes and arm S** — behind the owner (BLOCKED.md section 2: the budget AND the job-counter raise).

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206036 | B, teacher labels | PENDING → runs now | — | 4,000 rows | submitted this wake, `--time 2:00:00` from 1.09 s/row (job 204974) |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | 1 h 56 | 89 of 624 steps = 5,700 of 40,000 rows | `--time 18:30:00`; healthy |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | `afterok:205957`, `--time 3:00:00` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 1 h 53 | 75 of 499 steps = 4,800 of 31,936 rows | `--time 26:30:00`; healthy |
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | `afterok:205959`, `--time 1:30:00` |
| 205960 | B precondition, T-full s42 | COMPLETED 0:0, `best` | 00:23:45 | 600 + 450 questions | 0.40 GPU-h; .6917 / .6356 |
| 205961 | B precondition, T-full s43 | COMPLETED 0:0, `best` | 00:23:30 | 600 + 450 questions | 0.39 GPU-h; .6617 / .6378 |
| 205962 | B precondition, uncompressed | COMPLETED 0:0, `best` | 00:16:41 | 600 + 450 questions | 0.28 GPU-h; .9167 / .7822 — precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 of 40,000 rows | 13.8 GPU-h, model at `expQ/textarm/ft_W_s42/model` |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps, completing 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h; model at `expQ/textarm/ft_R_s42/model` |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h, gate A table 2b |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h, gate C table 2a |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; relaunch 1 of the 2 allowed is spent |
| 204972 | B, pages vs every eval set | COMPLETED (exit 3, `--ok-exit 3`), `best` | 26 min | 22,600 images vs 8 eval sets | 0 confirmed matches — PASS, 0 GPU-h |
| 204974 | B, gate 0(d) on the real draw | COMPLETED 0:0, `best` | 4 min | 100 rows, 109 s of generation | 86.0% ≥ 70% — PASS; the s/row that sized 206036 |
| 204973 | B, gate 0(c) on the real sets | COMPLETED 0:0, `best` | 4 min | 800 rows over 4 sets | 0 failing rows — PASS |
| 204963 | B, style-check twin | COMPLETED 0:0, `best` | 2 min | 450 of 600 questions | app screens yield 0; 3 of 4 page types |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0, `best` | seconds | 4,000 rows | 79.6% beside arm W's 79.0% |
| 204935 | W, seed 42, 20-step smoke | COMPLETED 0:0, `best` | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0, `best` | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0, `closed` | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0, `best` | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |
| 204811 / 204723 / 204733 / 204734 / 204721 | G0 prep cells | ended, verdicts recorded | — | — | gate 0 table 1 |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents
  and held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the
  arm-B trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its
  own label with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **PASS on every check run**; arm B's labels running (206036), its smoke owed |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42: the ROWS carry it** (+8.5 vs +1.1 on multi-hop text). Seed 43 training (205959) at 75 of 499 steps, read chained (205969) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 training (205957) at 89 of 624 steps, read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **precondition PASSES at both seeds on both versions**; labels being written (206036); finetunes wait on the owner (budget **and** the job-counter raise) |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes; recommended for dropping so arm B fits inside 120 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- Both seed-43 finetunes read from their own logs, not from a verdict: `grep` for NaN / OOM / traceback returns
  **0** in each; config checks `6 difference(s), 0 unexpected -> OK` (205957) and `5 difference(s), 0 unexpected ->
  OK` (205959); the last three logged losses are .404 / .462 / .412 (205957, epoch 0.13) and .460 / .461 / .412
  (205959, epoch 0.14), all finite, grad norms .17–.74.
- Launch arithmetic for job 206036, from measurement: job 204974 generated 100 labels of the same set in **109 s**
  = 1.09 s/row, so 4,000 rows ≈ 73 min; plus model load (≈ 2.5 min measured) and the merge pass, ×1.25 → 2:00:00.
- Capacity at launch: 4 GPUs free across `gpu` / `gpu-be`; disk 978 G free (floor 200 G). Trainings in flight 2 of
  `CAMP_MAX_TRAIN=2` — which is exactly why the arm-B smoke was not submitted.
- **Spend: about 41.3 GPU-h of 120 done, about 36 more running.** Done: baseline reads 2.4, gate 0 **1.2 (this
  already contains both 20-step smokes, 1.1 — wake 9's line counted them twice and read 42.4; verifier finding,
  fixed here and in the deliverable)**, arm W teacher labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the
  two seed-42 reads 3.0, the precondition read 1.1. Running: arm R seed 43 ≈ 18, arm W seed 43 ≈ 14, arm W's
  seed-43 read ≈ 2, arm R's seed-43 read ≈ 1, arm B's labels ≈ 1.4. **Projection ≈ 110 with arm B and without arm
  S, ≈ 138 with both.**
- **Cells: 28 launched of CAMP_MAX_CELLS=30.** Submissions this wake: 1 of 3.

## Alerts handled this wake
- No ALERT, no GATE, no REQUEST. Woken by the escalation check returning BLOCKED question 3 to this loop.
- The wake-9 verifier found **0 unsupported** of 14 claims (10 supported, 4 provisional) and left three items,
  all fixed this wake: (1) the spend line double-counted the two smokes → 41.3, not 42.4, corrected in STATE and in
  the deliverable; (2) the deliverable's table 1 header said gate 0 was "CLOSED IN FULL … every arm-B check
  included" → rewritten to name the two arm-B checks still owed, each now a row of the table; (3) the law's health
  row said arm W runs 625 steps where the measured run does 624 → corrected in CAMPAIGN.md with the reason.

## Law changes this wake
- `CAMPAIGN.md` health row: arm W's epoch is **624** steps, not 625 (40,000 rows at batch 64, last partial batch
  dropped; measured on job 204936). A correction to a measured number, no rule relaxed, no cap moved.
- Two `known_issues.md` rows added: the job counter (`CAMP_MAX_CELLS`) running out before the law's arms have run;
  and how to handle a wake where one BLOCKED question is returned to the loop while another is restored to the
  owner.

## Deliverable
- `docs/textarm_results.md`: table 1 header rewritten and two rows added (arm B's teacher labels, running; arm B's
  smoke, owed); the spend paragraph corrected to 41.3 GPU-h done / 36 running; table 3's arm-B state refreshed.
- `display_textarm.html` refreshed.
- Nothing new to post to the sibling campaigns: no gate decided this wake.

## Blockers / needs the owner
- **`campaign_textarm/BLOCKED.md`, ONE question, stated twice** (section 2 has the current numbers, section 1 is
  the earlier copy the harness restored; answering either closes both): the **120 GPU-h budget** — ≈ 138 with arms
  B and S, ≈ 110 with arm B alone — recommendation **keep 120, run arm B, drop arm S**; confirm or change gate B's
  **+3 pt** bar on the 600-question set; **and raise the job counter `CAMP_MAX_CELLS` from 30 to ≈ 34** (≈ 40 if
  arm S also runs), which is a counter, not GPU time, and which only the owner can edit.
- Hand-off **`e84bf8`** stays open and blocks nothing here.

## What the next wake does, in order
1. **When job 205958 ends, decide gate A at seed 43**: health first (every row judged, `judge_unparseable` 0, 0
   `exceeds` in the LOG), then pair arm W s43 against `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets — bar
   ≥ +2 pt with the CI above 0 on MRQA or HotpotQA, cost guard documents and photographs ≥ −2 pt or CI not wholly
   below 0. Tee into `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`.
2. **In the same wake, launch arm B's 20-step smoke** `scripts/textarm/ft_ta.sbatch B 42` (job 205957 will have
   freed a training slot and 206036 will have written the teacher set) — but FIRST check that
   `data/textarm_pagetype_ft_4k_teacher/dataset_dict.json` exists and that 206036 ended 0:0, and that cells
   launched is still ≤ 29. The smoke's s/step × 563 × 1.25 fixes arm B's `--time`.
3. **When job 205969 ends, decide gate C at seed 43** against the pre-written thresholds (rows ≥ +6 pt with the CI
   above 0 AND limit inside ±2 pt). Tee into `expQ/textarm/gate_c/armR_s43_pairings.txt`.
4. Rewrite `docs/textarm_results.md` whole when either gate closes, refresh `expmon display`, post the settled
   number to the siblings with `expmon handoff tell`.
5. **Do not start arm B's finetunes or arm S** until a REQUEST answers the budget question — and check it also
   gives the new job-counter number, without which arm B cannot be run to the end.

**NEXT written this wake:** `wake-when job:205958 max 22h` + `full`. The wait is on arm W's seed-43 gate-A read
(chained behind 205957, which is at 89 of 624 steps and on track to end ≈ 07:30, read ≈ 2 h later). That one wake
then does three things at once: gate A at seed 43, the arm-B smoke into the freed training slot, and the verdict on
job 206036. Arm R's seed-43 read (205969) is deliberately NOT in the wait: its cell may use all of its 26:30:00 and
gate A should not sit behind gate C. A failure of 206036 or of either finetune, a new alert, or an owner REQUEST
wakes this loop sooner.
