# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 11 — 2026-12-26 01:45 → 02:10. Woken by the **owner's REQUEST**, by an empty `GATE` that came with it, and by
a `starved util=2%` line on arm R seed 43. **The owner answered the one open question: keep the 120 GPU-hour
budget, run arm B, drop arm S, and the job counter is raised from 30 to 34.** Arm B is therefore authorised and its
20-step start-up test is queued behind the training slot that frees at ~07:25 (job 206202). The starved line is a
known false worry (the cell's steps are advancing). No gate decided this wake; both seed-43 finetunes are healthy
and past half an epoch.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE OWNER'S ANSWER IS IN AND EXECUTED** (`REQUEST` 2026-12-26 01:28, quoted verbatim): *"yes to the textarm
  recommendation: option (ii), keep the 120 GPU-hours, run arm B, drop arm S; raise the job-count limit to about
  34"*. Done this wake: arm **B is authorised** (its 20-step test submitted, job 206202); arm **S is dropped** —
  marked so in `CAMPAIGN.md` (arms table, gate S, the owner-checkpoint rule and the budget paragraph) and in the
  deliverable's table 3; `CAMP_MAX_CELLS=34` is confirmed in `campaign.conf:41` (the owner raised it — the wake may
  never edit that file). `BLOCKED.md`, `REQUEST`, `GATE` and `ALERT` deleted. The campaign now projects to
  **≈ 106 GPU-hours of the 120**.
- **Arm B's 4,000 teacher training answers are written** — job **206036**, COMPLETED 0:0, 00:36:51 on homer-010 =
  **0.61 GPU-h** of the 2 h asked (the 100-row probe's 1.09 s/row over-read the steady 0.52 s/row).
  `data/textarm_pagetype_ft_4k_teacher` holds 4,000 rows in 3 shards; its columns are
  `docs, doc_images, query, answers, gold_positions, source, query_id, gold_label, mistral_label` — one of each, so
  the duplicated-column fault that killed arm W's first label check (job 204827) is absent. The teacher's answer is
  byte-identical to the stored answer on ~1,595 of 4,000 rows (39.9%); the bar that matters was gate 0(d)'s **86.0%
  contains-the-answer** on 100 sampled rows (job 204974, bar 70%).
- **The `starved util=2% over 62m` on arm R seed 43 is not a hang** — `known_issues.md` row 107, the same off-GPU
  bound regime its seed-42 twin showed. Evidence from the cell's own log
  (`expQ/textarm/ft_ta_205959.out`): the step counter moves (`210/499 [7:17:43<11:17:52, 140.73s/it]` → 211 → 212
  at 01:46), loss .4014 / .4093, grad norm .29 / .16, **0** NaN / OOM / traceback. Not killed; the law's cure
  (kill → `expmon optimize` → relaunch) is for a recipe the campaign may change, and arm R's is fixed by the
  comparison.
- **The ALERT "crontab has no 'campaign tick' line — the loop is not armed" is a FALSE ALARM.** The same tick's
  sensors read `cron=16` and that tick wrote this wake's brief 77 minutes later. It is a known expmon defect
  (12 reports across clusters; root cause `campaign.lib.sh:399` turning a failed `crontab -l` into 0). The wake
  cannot verify it directly: the guard refuses `crontab -l` under hard rule 3. ALERT deleted, `+1` on gripe
  `b0093def`, one `known_issues.md` row added.
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS, ON BOTH VERSIONS OF THE SET** (unchanged). Paired per question,
  Qwen3-8B rubric judge, cap 512, PX 1003520, TOPK 4, uncompressed decoder minus the text arm `ft_Tfull`: the
  **600-question** held-out page-type set `data/textarm_pagetype_ft_4k_holdout` **.9167 vs .6917 = +22.5 pt**
  [+18.8, +26.3] (s42) and **.9167 vs .6617 = +25.5 pt** [+21.8, +29.3] (s43); the **450-question** annotation
  style check **.7822 vs .6356 = +14.7 pt** [+10.2, +18.9] (s42) and **.7822 vs .6378 = +14.4 pt** [+10.2, +18.7]
  (s43). Bar ≥ +10 pt at both seeds. Jobs 205960 / 205961 / 205962, 1.07 GPU-h,
  `expQ/textarm/gate_b/precondition.txt`, deliverable table 2d. Headroom sits in tables (+45 to +56 pt), web pages
  (+23 to +25) and diagrams (+19 to +21); app screens are saturated (+1.3 / +5.3 — the compressed model already
  reads .940 / .900 there).
- **GATE 0 PASSES ON EVERY CHECK RUN; CLOSED for arms R and W**, 1.2 GPU-h of the 1.5 budgeted (deliverable
  table 1). Load-bearing numbers: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives
  **+0.000** on a self-pair, recovers **+18.3 pt** uncompressed − default finetune on documents (n 1,500 each,
  `expQ/textarm/gate0/instrument.txt` lines 7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows are cut at
  the 256-token limit (1,655 of 4,000, job 204721); arm W's rows are labelled **79.0%** of 12,000 against a 70%
  bar (job 204934), the 8,000 NEW rows alone bounded to **76.2–81.2%**; arm B's four new sets give **0 images
  confirmed by pixels** against all 8 evaluation sets, 32 set pairs (job 204972); arm B's own rows label at
  **86.0%** on 100 sampled rows (job 204974). **Arm B's remaining gate-0 item is only its 20-step test** (206202,
  queued) — the full teacher labels are now done.
- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** Multi-hop
  text questions at 10 paragraphs, paired n 1,500: **the 4,000 text rows alone** (arm R − default finetune, both at
  the 256-token cut) = **.6633 vs .5780 = +8.5 pt** [+6.5, +10.6] p .000, 187 won / 59 lost; **the chunk limit
  alone** (T-full − arm R) = **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. They sum to the recorded
  +9.7 pt. Bar for "the rows carry it" met at this seed. Out-of-domain text: the whole effect is +2.3 pt, split
  +1.4 / +0.9, neither attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43
  (205959) must replicate.** Listed second difference: arm R trains 499 optimizer steps against the default
  finetune's 437, so this pair cannot separate "4,000 text rows" from "4,000 more rows of any kind" — that was arm
  S's job, and arm S is now dropped, so **that follow-up is parked, not answered**.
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
  and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell held 76.9–82.6 s/step across all of
  its twenty-step blocks. The operational consequence stands whatever the cause: `--time` is sized from the
  slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm W seed 43 — job 205957**, at **344 of 624 steps** (22,016 of 40,000 rows) after 7 h 23, 74.9 s/step
  cumulative, 5 h 41 of steps left → ends ≈ **07:25 on 2026-12-26**, inside `--time 18:30:00` (wall limit ≈ 12:51).
  Loss .342 / .356 at epoch 0.55, grad norm .12 / .21, 0 NaN / 0 OOM / 0 traceback.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797, `--time 3:00:00` on `gpu-be`.
- **Arm R seed 43 — job 205959**, at **212 of 499 steps** (13,568 of 31,936 rows) after 7 h 22, 132.5 s/step
  cumulative, 10 h 34 of steps left → ends ≈ **12:20 on 2026-12-26**, inside `--time 26:30:00` (wall limit ≈ 20:52).
  Loss .401 / .409 at epoch 0.42, 0 NaN / 0 OOM / 0 traceback. Carries the `starved util=2%` line — diagnosed
  above, no action.
- **Arm R seed 43's gate-C read — job 205969**, chained `afterok:205959`, mirrors 205804 token for token.
- **Arm B's 20-step start-up test — job 206202, submitted this wake**, `scripts/textarm/ft_ta.sbatch B 42 20`,
  `-p gpu`, `--time 1:10:00`, held on `--dependency afterany:205957` because `CAMP_MAX_TRAIN=2` is saturated: it
  starts the moment arm W seed 43 ends (≈ 07:25) and finishes ≈ 30 min later, well before its reading wake. Its
  pass conditions, fixed here: config check `0 unexpected`, loss finite, 0 NaN, no OOM; its **per-step deltas**
  (never the tqdm bar's first-ten average — `known_issues.md` row 106) are what size arm B's full `--time`.
- **Arm B's two finetunes (563 steps each) and their two reads** — authorised, not yet submitted: they wait on the
  start-up test and on a free training slot.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206202 | B, seed 42, 20-step test | PENDING (Dependency) | — | 20 steps = 1,280 rows | submitted this wake, `afterany:205957`, `--time 1:10:00` |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | 7 h 23 | 344 of 624 steps = 22,016 of 40,000 rows | `--time 18:30:00`; healthy, ends ≈ 07:25 |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | `afterok:205957`, `--time 3:00:00` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 7 h 22 | 212 of 499 steps = 13,568 of 31,936 rows | `--time 26:30:00`; healthy, ends ≈ 12:20; starved line explained |
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | `afterok:205959`, `--time 1:30:00` |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h; dataset written, columns clean |
| 205960 | B precondition, T-full s42 | COMPLETED 0:0, `best` | 00:23:45 | 600 + 450 questions | 0.40 GPU-h; .6917 / .6356 |
| 205961 | B precondition, T-full s43 | COMPLETED 0:0, `best` | 00:23:30 | 600 + 450 questions | 0.39 GPU-h; .6617 / .6378 |
| 205962 | B precondition, uncompressed | COMPLETED 0:0, `best` | 00:16:41 | 600 + 450 questions | 0.28 GPU-h; .9167 / .7822 — precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 of 40,000 rows | 13.8 GPU-h, model at `expQ/textarm/ft_W_s42/model` |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps, completing 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h; model at `expQ/textarm/ft_R_s42/model` |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h, gate A table 2b |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h, gate C table 2a |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; relaunch 1 of the 2 allowed is spent |
| 204972 | B, pages vs every eval set | COMPLETED (exit 3, `--ok-exit 3`), `best` | 26 min | 22,600 images vs 8 eval sets | 0 confirmed matches — PASS, 0 GPU-h |
| 204974 | B, gate 0(d) on the real draw | COMPLETED 0:0, `best` | 4 min | 100 rows, 109 s of generation | 86.0% ≥ 70% — PASS |
| 204973 | B, gate 0(c) on the real sets | COMPLETED 0:0, `best` | 4 min | 800 rows over 4 sets | 0 failing rows — PASS |
| 204963 | B, style-check twin | COMPLETED 0:0, `best` | 2 min | 450 of 600 questions | app screens yield 0; 3 of 4 page types |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0, `best` | seconds | 4,000 rows | 79.6% beside arm W's 79.0% |
| 204935 | W, seed 42, 20-step test | COMPLETED 0:0, `best` | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0, `best` | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0, `closed` | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, 20-step test | COMPLETED 0:0, `best` | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |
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
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **PASS on every check run**; arm B's labels now done (206036), only its 20-step test owed (206202, queued) |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42: the ROWS carry it** (+8.5 vs +1.1 on multi-hop text). Seed 43 at 212 of 499 steps, read chained (205969) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 at 344 of 624 steps, read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **AUTHORISED by the owner 2026-12-26**; precondition passes at both seeds on both versions; labels written; 20-step test queued (206202); finetunes next |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered — written into `CAMPAIGN.md` and table 3 |

## Health evidence this wake (numbers, not adjectives)
- Both seed-43 finetunes read from their own logs, not from a verdict: `grep -c` for NaN / OOM / traceback returns
  **0** in each; per-step tqdm deltas `344/624 [7:23:34<5:41:02, 73.08s/it]` (205957) and
  `212/499 [7:21:50<10:33:45, 132.49s/it]` (205959); last logged losses .3418 / .3560 (205957) and .4014 / .4093
  (205959), all finite, grad norms .12–.29.
- Job 206036's own output line: `[relabel] 4000/4000  2084s`, then `merged 1 shards -> …/textarm_pagetype_ft_4k_teacher:
  4000 rows`, `=== EXIT CODE 0 ===`.
- Capacity at launch: `gpucap land a100 1` → `VERDICT: yes — 5 free node(s)`, per-user `gpu` cap 8 with 5 in use
  (3 free, shared with the siblings `textslots` and `textonly`); disk 897 G free (floor 200 G).
- **Spend: about 41.9 GPU-h of 120 done, about 34 running.** Done: baseline reads 2.4, gate 0 1.2 (both earlier
  20-step tests included), arm W teacher labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the two seed-42
  reads 3.0, the precondition read 1.1, arm B's teacher labelling 0.6. Running: arm R seed 43 ≈ 17.6, arm W seed 43
  ≈ 13.0, arm W's seed-43 read ≈ 2, arm R's seed-43 read ≈ 1, arm B's 20-step test ≈ 0.5. Still to come: arm B's
  two finetunes ≈ 27 and two reads ≈ 3. **Projection ≈ 106 of 120.**
- **Cells: 29 launched of CAMP_MAX_CELLS=34.** Arm B still needs 4 (2 finetunes, 2 reads) = 33, leaving 1 spare for
  the law's pre-authorised relaunch. Submissions this wake: **1 of 3**.

## Alerts handled this wake
- **REQUEST** (owner, 01:28): executed in full — see the first Settled bullet. File deleted, with `BLOCKED.md`.
- **GATE** (01:28, empty): a by-product of `expmon campaign resolve`, not a second message. Deleted; `+1` on gripe
  `5ed90ed7`; one `known_issues.md` row added.
- **ALERT** (00:27, "crontab has no campaign tick line"): false alarm, see the Settled bullet. Deleted; `+1` on
  gripe `b0093def`; one `known_issues.md` row added.
- **`starved util=2% over 62m` on 205959**: `known_issues.md` row 107, steps advancing, no action. Noted on the job.
- The wake-10 verifier marked 4 claims `provisional` and 0 unsupported; all four are still carried with the
  `provisional:` prefix here (the two one-seed gates, the step-rate reading, and job 206036 — which is now
  COMPLETED and measured, so its line is no longer provisional).

## Law changes this wake
- `CAMPAIGN.md`: the owner's answer written in four places — arm S marked **DROPPED** in the arms table, gate S
  marked **NOT RUN**, the owner checkpoint marked **ANSWERED** (no further checkpoint owed before arm B), and the
  budget paragraph updated (round 2 ≈ 34, campaign projects to ≈ 110, cells ≤ 34, `CAMP_MAX_CELLS=34`). No rule
  relaxed by the wake: the cap was raised by the OWNER in `campaign.conf`, which the wake may never edit.
- `known_issues.md`: three rows added (the false crontab ALERT and why the wake cannot check it; `REQUEST` + an
  empty `GATE` from one `resolve`; a label job's `--time` sized from a 100-row probe finishing in a third of it).

## Deliverable
- `docs/textarm_results.md`: header rewritten with the owner's decision; table 3's arm-B row now reads
  "AUTHORISED", arm S "DROPPED", arms R and W carry their live step counts; the spend paragraph rewritten to
  41.9 done / 34 running / ≈ 106 projected.
- `display_textarm.html` refreshed (29 runs).
- Nothing new to post to the sibling campaigns: no gate decided this wake.

## Blockers / needs the owner
- **None.** `BLOCKED.md` is deleted: the only open question was the budget and the owner answered it.
- Hand-off **`e84bf8`** stays open and blocks nothing here.

## What the next wake does, in order
1. **Read arm B's 20-step test (job 206202) FIRST** — it will have ended by then. Check `config check … 0
   unexpected`, loss finite, 0 NaN, no OOM, and take its **per-step deltas** (`tr '\r' '\n' < log | grep -oE
   '[0-9]+/[0-9]+ \[.*s/it\]' | tail -20`), never the bar's first-ten average.
2. **Decide gate A at seed 43** (job 205958 ends ≈ 09:30): health first (every row judged, `judge_unparseable` 0,
   0 `exceeds` in the LOG), then pair arm W s43 against `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets — bar
   ≥ +2 pt with the CI above 0 on MRQA or HotpotQA, cost guard documents and photographs ≥ −2 pt or CI not wholly
   below 0. Tee into `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`.
3. **Launch arm B seed 42's full finetune** (`scripts/textarm/ft_ta.sbatch B 42`, 563 steps = 36,000 rows) into the
   slot 205957 freed, `--time` from the slowest regime a full cell of this family has shown (arm R's 148 s/step
   gives 563 × 148 × 1.25 ≈ 29 h; over-asking costs queue priority only, never GPU-hours, which are charged on
   elapsed). Chain its read `afterok`. Cells after this: 31 of 34.
4. **Decide gate C at seed 43** when job 205969 ends (≈ 13:50) against the pre-written thresholds (rows ≥ +6 pt with
   the CI above 0 AND limit inside ±2 pt). Tee into `expQ/textarm/gate_c/armR_s43_pairings.txt`.
5. Rewrite `docs/textarm_results.md` whole when either gate closes, refresh `expmon display`, and post the settled
   number to the siblings with `expmon handoff tell`.

**NEXT written this wake:** `wake-when job:205958,206202 max 12h` + `full`. The wait is on arm W's seed-43 gate-A
read and on arm B's 20-step test, both of which start when 205957 ends (≈ 07:25) — the read ends ≈ 09:30, the test
≈ 08:00. The wake they trigger decides gate A at seed 43, reads the test and launches arm B's first finetune, so it
needs the pinned model.
