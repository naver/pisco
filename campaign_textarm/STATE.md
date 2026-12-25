# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 — 2026-12-25 13:44 → 14:05. Woken by the wait this campaign itself set (`wake-when job:204810`): arm R's
seed-42 finetune left the queue. It TIMED OUT at 88% of its epoch, healthy throughout. The wake resumed it from its
own checkpoint for the 99 steps it owes, queued the two reads that turn the next two finishes into gate tables
without another wake, closed gate 0's last open check, and corrected the law's step-rate rule with a measurement
that refutes every earlier version of it, including this campaign's own.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 0 IS NOW CLOSED IN FULL AND PASSES**, 1.2 GPU-h of the 1.5 budgeted. The whole table (every check, its n,
  its number, its bar, its job) is the deliverable `docs/textarm_results.md`. The last check landed this wake:
  **no page arm B would train on, and no page it would be judged on, sits in any evaluation set** — 4,000 training
  + 600 deciding + 600 repeat + 450 style-check rows = 22,600 page images against all 8 evaluation sets, **0 images
  confirmed by pixels, 0 exact hashes, 0 training rows and 0 evaluation rows touched in all 32 set pairs**
  (job 204972, `best`, CPU, 0 GPU-h, `expQ/textarm/gate0/dedup_pagetype/dedup.json`). The hash shortlist alone flags
  399 / 31 / 73 / 24 pages against one screenshot set; every one is rejected at the pixel test (same template,
  different page), and the run's own control recovers 295 of 300 planted copies. `HEALTH FAIL` + exit 3 is the frozen
  tool's accepted line (known_issues row 24, owner 2026-12-11), raised by pre-existing sets, and the job was launched
  `--ok-exit 3`. Reported beside, deciding nothing: the 4,000 training rows share 10 question STRINGS with the
  photographs eval set and the repeat set shares 4 — generic questions on disjoint pages.
- **Arm R seed 42 reached step 439 of 499 = 28,096 of 31,936 rows (88% of its one epoch) and timed out** after
  15:00:24 on homer-008 = 15.0 GPU-h (job 204810, TIMEOUT 0:0, last log line
  `*** JOB 204810 ON homer-008 CANCELLED AT 2026-12-25T13:26:09 DUE TO TIME LIMIT ***`). Healthy to the end: 0 NaN,
  0 OOM, 0 traceback, config check `5 difference(s), 0 unexpected -> OK`, training loss .5858 → .3706 / .3916 / .4023
  on the last three logged points, held-out eval at step 400 loss .5283 Rouge-L .7705.
- **The step rate tracks NEITHER the machine NOR the recipe — one cell shows the whole range.** Arm R's seed-42 cell
  (one node, one recipe, one data stream, restart 0) ran **120–148 s/step over steps 21–320 and 86–94 s/step over
  steps 321–439**, settling at the earlier baseline finetune's **86 s/step** (jobs 200476 / 200697). So the "1.55×
  over T-full is unexplained" of wake 5 has nothing left to explain, and this campaign's two earlier explanations
  ("a busy node", "it tracks the recipe") are both withdrawn, kept and marked in CAMPAIGN.md and known_issues row 105.
  Consistent with, NOT established as, off-GPU contention: `sacct -N homer-008` shows 3–5 jobs of this account from
  other projects (3–4 CPUs each) plus two other users' jobs on that node all night, and expmon's sensor reported
  `starved util=0%` on arm R during the slow phase only. Not chased further — it costs GPU and the operational rule
  absorbs it. Posted to the sibling campaigns (news `na87f38`): they price recipes from two cells and from smokes.
- Still settled from earlier wakes, unchanged: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43)
  within 0.1 pt, gives **+0.000** on a self-pair and recovers **+18.3 pt** uncompressed − default finetune on
  documents (n 1,500 each, `expQ/textarm/gate0/instrument.txt`); **41.4%** of the 4,000 text training rows are cut at
  the 256-token limit (job 204721), so arm R has something to measure; arm W's 12,000 rows read clean through the real
  training collator (job 204828) and are labelled **79.0%** of 12,000 against a 70% bar (job 204934), with the
  8,000 NEW rows alone **derived** — not directly measured, no tool filters that subset — to **76.2–81.2%**, PASS at
  both ends (`expQ/textarm/gate0/new_rows_bound.txt`, known_issues row 108); arm B's rows are built (1,000 per page
  type), labelled 86.0% of 100 (job 204974) and read 0 failing rows of 800 through the real collator (job 204973);
  arm B's style-check twin covers **450 of 600** questions and **0 app screens** (job 204963); the baseline every gate
  reads against is jobs 204646 / 204647 (documents +1.7 / +2.2 pt, photographs −1.1 / −0.3, held-out documents +4.4 /
  +2.2, held-out charts +1.4 / +2.4, all vs the default finetune, `expQ/textarm/gate0/adopted_reads_paired.txt`).

**Open, and running**
- **Arm R (part c), seed 42 — job 205796, RUNNING**, resumed from `expQ/textarm/ft_R_s42/checkpoint-400`
  (log: `Resuming from …/checkpoint-400`, `[pisco] loaded trainable state … (decoder=True, compressor=lora,
  connector=<All keys matched successfully>)`). It owes 99 of 499 steps. `--time 6:00:00` = 99 × 133 s (the SLOW
  regime its own cell measured) × 1.25 + ~0.8 h of load, held-out eval and final save. Relaunch 1 of the 2 the law
  allows for this cell; no code drift (its seven md5s are byte-identical to 204810's).
- **Arm W (part a), seed 42 — job 204936, RUNNING**, step 586 of 624 = 37,504 of 40,000 rows (94% of its epoch),
  76–82 s/step, loss .338 / .353, 0 NaN / 0 OOM / 0 traceback, ~50 min left inside an 18:40 wall.
- **Arm W's gate-A read — job 205797, PENDING on `afterok:204936`.** Six sets in one job, in the order that
  reproduces both baselines' own file names: documents, photographs, held-out documents, held-out charts (MNT=512
  PX=1003520, top-4), then `CML=4096` MRQA, then `TOPK=10` HotpotQA. `--time 3:30:00` = 2.2 h measured × 1.25.
- **Arm R's gate-C read — job 205804, PENDING on `afterok:205796`.** The two sets gate C decides on: `CML=4096`
  MRQA then `TOPK=10` HotpotQA, same settings as both baselines' files on disk. `--time 1:30:00` = 57 min measured
  (jobs 201139 / 201140) × 1.25. Documents and photographs are deliberately NOT read for arm R: gate C decides on the
  two text sets and the law budgets this arm 2 reads for 2 seeds (+1.2 GPU-h per seed if the owner wants them).
- **Arm B's finetunes** — behind the owner checkpoint. Nothing of them runs and nothing may start.
- **Seed 43 of arms R and W** — not launched on purpose. The law lets an arm close at one seed when the seed-42
  difference has its CI wholly below 0 (≈ 13 GPU-h saved), and the campaign is projected over budget, so each seed 43
  waits for its own seed-42 read (jobs 205797 / 205804).

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205796 | R, seed 42, full (resume) | RUNNING homer-008 | 3 min | resumes at step 400 of 499 = 25,600 of 31,936 rows | 99 steps owed; `--time 6:00:00`; relaunch 1 of 2 |
| 204936 | W, seed 42, full | RUNNING homer-008 | 13:02 | 586 of 624 steps = 37,504 of 40,000 rows | 76–82 s/step, ~50 min left, 0 NaN / 0 OOM |
| 205797 | W, seed 42, gate-A read | PENDING (Dependency) | — | 6 sets × up to 1,500 questions | chained `afterok:204936` |
| 205804 | R, seed 42, gate-C read | PENDING (Dependency) | — | 2 text sets × 1,500 questions | chained `afterok:205796` |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, verdict `closed` | 15:00:24 | 439 of 499 steps = 28,096 of 31,936 rows | 15.0 GPU-h, healthy to the last step; superseded by the resume 205796. A further relaunch of this cell (1 left of 2) may need `--force`, since the closed-arm guard refuses a cell marked `closed` |
| 204972 | B, pages vs every eval set | COMPLETED (exit 3, `--ok-exit 3`) | 26 min | 22,600 images vs 8 eval sets | **0 confirmed matches — PASS**, `best`, 0 GPU-h |
| 204974 | B, gate 0(d) on the real draw | COMPLETED 0:0 | 4 min | 100 sampled rows | **86.0% ≥ 70% — PASS**, 0.07 GPU-h |
| 204973 | B, gate 0(c) on the real sets | COMPLETED 0:0 | 4 min | 800 sampled rows over 4 sets | **0 failing rows — PASS**, 0 GPU-h |
| 204963 | B, style-check twin | COMPLETED 0:0 | 2 min | 450 of 600 questions | app screens yield 0; 3 of 4 page types |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0 | seconds | 4,000 rows | 79.6% beside arm W's 79.0% |
| 204935 | W, seed 42, 20-step smoke | COMPLETED 0:0 | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0 | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204828 | W / gate 0(c) | COMPLETED 0:0 | 45 s | 200 sampled rows | 0 failures |
| 204826 | W, teacher labels | COMPLETED 0:0 | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0 | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0 | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED IN FULL, PASS**, 1.2 GPU-h of 1.5. Table in `docs/textarm_results.md` |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | 88% of the epoch done, resuming for the last 99 steps; its gate-C read is queued behind it |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh) | gate A vs T-full, same seed | 94% of the epoch done; its six-set gate-A read is queued behind it |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first.** Every check it owed now passes, the last one this wake (pages vs every eval set) |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- 204810 to its last step: 0 NaN, 0 `CUDA out of memory`, 0 traceback (case-insensitive over the whole log);
  `[config_check] 5 difference(s), 0 unexpected -> OK`; per-step deltas by block: 148, 136, 138, 143, 124, 120, 122,
  143, 131, 134, 140, 126, 123, 140, 100, 91, 86, 87, 94, 86 s (every 20 steps from step 41 to 421).
- 204936 now: `[config_check] 6 difference(s), 0 unexpected -> OK`, 0 NaN / 0 OOM / 0 traceback, 76–82 s/step.
- 205796 at start: resumed from checkpoint-400 with all connector keys matched; the seven md5s it prints
  (ft_mm_4b.sh 2b2a9f00, train.py 6edaec6d, model.py 2a1cc007, mm_collator.py 5a8bb256, mm_utils.py c3ddfd97,
  ft_ta.sbatch 7869f90b, config_check.py 29ad1852) are byte-identical to 204810's, so the resumed cell carries no
  code difference.
- Capacity at launch: `gpucap land a100 1` → 3 free nodes, gpu QOS 6 of 8 in use; disk 1,019 G free (floor 200 G).
- **Spend: about 33 GPU-h of 120** — adopted baseline reads 2.4, gate 0 itself 1.2, teacher labelling 1.53 (inside
  arm W's own 3 h allowance), arm R seed 42 take 1 15.0, arm W seed 42 ≈ 13.0 so far. Committed and not yet spent:
  arm R's last 99 steps ≈ 2.6, arm W's last 38 steps ≈ 0.8, the two queued reads ≈ 3.2.
- **Budget projection, and it is over.** Arm R seed 42 costs 17.6 GPU-h against the 12 the law budgets per seed. If
  seed 43 of each arm costs what seed 42 did, round 1 lands near **71 GPU-h against the 62 budgeted**, and round 2's
  58 would take the campaign past its 120. Nothing is wasted — the overrun is wall-clock time at a rate the campaign
  does not control (see the step-rate finding) — but the owner decides. **This goes to the owner inside the arm-B
  checkpoint**, with the cheapest sound option first, not as a separate question.

## Alerts handled this wake
- The ALERT in the brief says the 2026-12-25_0144 verifier did not run (the checker hit its own turn cap), so wake
  5's claims were UNCHECKED. Nothing for this loop to fix: the verifier retries after this wake. Wake 5's three
  provisional claims are carried forward above, each either re-derived here (the step rate) or kept explicitly marked
  as derived rather than measured (the 8,000 new rows' label rate).

## Law changes this wake (one correction, one tightening, no relaxation)
1. **CAMPAIGN.md "Budget and caps", the `--time` bullet, rewritten** with both earlier versions kept and marked
   wrong: `--time` now comes from **the slowest regime that arm's own FULL cell has shown** (was: "a full cell's
   settled step rate"), because one cell's rate varies 1.55× end to end. The rule is stricter, never looser, and the
   evidence is quoted in it.
2. **known_issues.md row 105 rewritten** to the same effect, and **one new row added**: hundreds of `hash matches`
   from `scripts/dedup/page_hash.py` plus `HEALTH FAIL` exit 3 on a brand-new set is neither a leak nor a failure —
   read `train_images_matching_eval` (confirmed by pixels), launch it `--ok-exit 3`, quote the control's 295/300.

## Deliverable
`docs/textarm_results.md` rewritten this wake: gate 0's table is complete (the page-overlap row now carries its
numbers and a PASS), "what gate 0 means" states that no page of arm B sits in any evaluation set, table 3 carries
each arm's real progress in rows seen, the spend line is re-derived at ~33 GPU-h with the over-budget projection
stated, and the operational note is rewritten around the within-cell step-rate measurement.

## Blockers / needs the owner
- **Nothing waits on the owner today.** The arm-B checkpoint is owed once gate C's table and arm W's seed-42 table
  exist — both are queued behind the two running finetunes (jobs 205797 / 205804). It will carry: arm B's rows built
  and fully checked (1,000 per page type; labels 86.0% of 100 against a 70% bar; 0 failing rows of 800 through the
  real collator; `gold_pages_shared=0`; **0 confirmed page matches against all 8 evaluation sets**), the style check
  covering **450 of 600** questions with no app screens, and the **budget projection above**, cheapest sound option
  first.
- Hand-offs: **`e84bf8`** (a one-line guard so `scripts/relabel_mm_teacher.py` does not die on a set it labelled
  itself) stays open and is not blocking: the calling script already branches around it (commit af757d4).
- Posted to the siblings this wake (`expmon handoff tell`, news `na87f38`): seconds-per-step swings 1.55× within one
  finetune cell, so a "this recipe costs N× per step" figure from two cells or a smoke can be node contention.
- expmon gripe this wake: `+1` on `551e2846` (no `expmon relaunch <jid>`: reconstructing the identical command after
  a TIMEOUT meant grepping the ledger and the job log, and the right `--time` is for the REMAINING steps).

## What the next wake does, in order
1. **Read arm W's six-set result (job 205797) and write gate A at seed 42**: MRQA and HotpotQA against T-full s42
   (the deciding pair, bar ≥ +2 pt with the CI above 0), documents and photographs as the cost guard (≥ −2 pt or the
   CI not wholly below 0), held-out documents and charts reported. Pair with `scripts/paired_judge.py` against
   `expQ/firstshot/ft_Tfull_s42/eval/` and `ft_D_s42/eval/`; health first (every row judged, `judge_unparseable` 0,
   0 `exceeds` in the LOG, ≤ 5% of answers at the cap).
2. **Read arm R's two-set result (job 205804) and write gate C at seed 42**: R − ft_D and T-full − R on both text
   sets, against the gate's pre-written thresholds (rows carry it: R − ft_D ≥ +6 pt and T-full − R inside ±2 pt;
   limit carries it: the mirror; anything else = both matter).
3. **Then, and only then, launch seed 43** of each arm whose seed-42 difference is not wholly below 0 — one launch
   each, `--time` from the SLOWEST regime that arm's own full cell showed (arm R: 499 × 148 s × 1.25 ≈ 25:40; arm W:
   624 × 82 s × 1.25 ≈ 17:45), inside `CAMP_MAX_TRAIN=2` and after `gpucap land a100 1`.
4. **If both seed-42 tables are in hand, write the owner checkpoint** (BLOCKED.md): arm B's checks, the style check's
   450 of 600, gate C's table, arm W's seed-42 table, and the budget projection with the cheapest sound option first.
