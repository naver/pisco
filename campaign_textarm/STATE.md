# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 — 2026-12-26 10:15 → 11:05. Woken by the wait condition (`job:205958,206202` both ended), no ALERT and no
owner REQUEST. **GATE A IS DECIDED AT BOTH SEEDS AND PASSES** — the campaign's first gate read at two seeds. Arm B's
20-step start-up test passed, its seed-42 finetune is training, and its six-set read is now chained behind it
(1 submission of the 3 allowed). Gate C's seed-43 finetune is at 442 of 499 steps with its read chained.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE A PASSES AT BOTH SEEDS: tripling the question finetune's text rows (4,000 → 12,000) buys text accuracy.**
  Arm W minus the text arm `ft_Tfull` at the **same** seed, paired per question, Qwen3-8B rubric judge, cap 512:
  - **multi-hop text (HotpotQA, 10 paragraphs, n 1,500 per seed)** — .7073 vs .6753 = **+3.3 pt [+1.3, +5.2]**
    p .001 (138 won / 89 lost) at seed 42; .7013 vs .6760 = **+2.5 pt [+0.9, +4.3]** p .005 (106 / 68) at seed 43.
    Bar ≥ +2 pt with the interval above 0 at both seeds → **PASS**.
  - **out-of-domain text (MRQA, 6 sources, n 1,500)** — +1.1 pt [−0.7, +2.9] p .252 (s42) and **+2.1 pt
    [+0.6, +3.6]** p .006 (s43). Passes at seed 43 only; the law's "MRQA **or** HotpotQA" does not need it.
  - **Pooled over the two seeds (n 3,000 question-seed pairs; reported, no bar in this law):** multi-hop
    **+2.9 pt [+1.6, +4.2]** p .000 (244 / 157), out-of-domain **+1.6 pt [+0.5, +2.8]** p .007, both seeds positive
    on both sets — so it would also clear the owner's 2026-12-24 mark (pooled ≥ +2 pt, both seeds positive).
  - Jobs **205797** (seed 42) and **205958** (seed 43); artefacts `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`,
    `armW_pooled_vs_Tfull.txt`, `armW_s4{2,3}_vs_ftD.txt`, pooled inputs `gate_a/pool_{W,Tfull}_<set>.json`.
- **THE COST, REPORTED AND NOT HIDDEN: about 1.5 pt of documents, all of it infographics.** The per-seed cost guard
  holds as the law words it (each ≥ −2 pt, or its interval not wholly below 0): documents −1.4 pt [−3.3, +0.3] (s42)
  and −1.6 pt [−3.5, +0.4] (s43); photographs +0.3 and +1.5 pt. **Pooled at n 3,000 the document cost is −1.5 pt
  [−2.8, −0.2] p .027 — an interval wholly below 0** — and it is entirely infographics (−3.0 pt [−5.4, −0.6],
  n 1,000); scanned documents −0.5 and slides −1.0 are inside the noise. The law's own prediction said "cost nothing
  on documents": that half is now **marked WRONG** in `CAMPAIGN.md:154`, its size half (+1 to +3 pt on HotpotQA)
  marked right.
- **AGAINST THE RECIPE A NEW CHAIN WOULD REPLACE (the default finetune `ft_D`), at both seeds:** multi-hop text
  **+12.9 / +11.7 pt**, out-of-domain **+3.4 / +3.1 pt**, documents **+0.3 / +0.6 pt (flat)**, photographs
  −0.8 / +1.1 pt (flat). **Arm W therefore does NOT meet the campaign's headline target of ≥ +3 pt over `ft_D` on
  documents at both seeds (`CAMPAIGN.md:13`)** — it is flat there. More text rows buy text, not documents.
- **Not a length artefact, and both reads healthy.** Arm W writes SHORTER answers than its baseline on every set at
  seed 43 (45.9 vs 49.5 characters multi-hop, 37.2 vs 41.2 out-of-domain, 15.2 vs 16.1 documents, 34.7 vs 39.3
  photographs). Every row judged on all 12 files, `judge_unparseable` 0, 0 `exceeds` in either log, 2 of 13,730
  answers over 1,200 characters (0.01%, bar 5%), 0 empty predictions. The seven eval-code md5s of job 205958 equal
  the frozen reference set (eval_seq a0a2a212, eval_mnt 900ddc3e, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35,
  judge_mm_docqa 02bc8748, model.py 2a1cc007, paired_judge b1b5135d).
- **ARM W SEED 43 TRAINED AND HEALTHY** — job **205957**, COMPLETED 0:0 13:25:20 homer-006 = **13.4 GPU-h**, 624/624
  steps = 39,936 of 40,000 rows = 1 epoch, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected
  -> OK` (`ft_ta_205957.out:98`), last-10 training loss mean **.3498** beside T-full s43's .3676 (health only), final
  eval_loss .5053 Rouge-L .7255, 76–78 s/step throughout. The two seeds train to the same place (.354 / .3498).
- **ARM B MAY TRAIN, AND IS TRAINING: its 20-step start-up test PASSED** — job **206202**, COMPLETED 0:0 00:33:28 =
  0.56 GPU-h, 20/20 steps = 1,280 rows, config check `7 difference(s), 0 unexpected` (the 7th is the smoke's own
  `max_steps`, `known_issues.md` row 96 — read the allow-list, not the count), loss .5181 → .4804, grad_norm .21–.29,
  0 NaN / 0 OOM / 0 traceback, **83.6 s/step** read from the bar's own deltas. Plumbing: it decides nothing.
  **Gate 0 is now CLOSED for all three arms**, 1.8 GPU-h against the 1.5 budgeted.
- **GATE B'S PASS MARK IS UNSOUND AND IS WITH THE OWNER** (unchanged this wake, `BLOCKED.md` 1). The same recipe at
  two seeds moves gate B's own 600-question deciding set by **+3.0 pt [+0.2, +5.8]**, SE 1.5, 49 won / 31 lost,
  McNemar p .057 (job **206329**, CPU, 0 GPU-h) — pure seed noise reproduces the whole written bar at one seed. A
  true +3 passes "+3 at both seeds" about 25% of the time. Recommendation on record: the owner's own 2026-12-24 mark
  (two seeds pooled ≥ +2 pt, both positive) on the same set, 0 extra GPU-hours.
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS ON BOTH VERSIONS OF THE SET** (unchanged). Uncompressed decoder minus
  the text arm: 600-question held-out page-type set **+22.5 pt** [+18.8, +26.3] (s42) and **+25.5 pt** [+21.8, +29.3]
  (s43); the 450-question annotation-style twin **+14.7 pt** (s42) and **+14.4 pt** (s43). Bar ≥ +10 pt at both
  seeds. Jobs 205960 / 205961 / 205962, 1.07 GPU-h, `expQ/textarm/gate_b/precondition.txt`.
- **ARM B'S 4,000 TEACHER TRAINING ANSWERS ARE WRITTEN** — job **206036**, 0.61 GPU-h,
  `data/textarm_pagetype_ft_4k_teacher`, 4,000 rows, one of each column, `[relabel] 4000/4000 2084s`. The quality bar
  that matters is gate 0(d)'s **86.0%** contains-the-answer on 100 sampled rows (job 204974, bar 70%).
- **GATE 0 PASSES ON EVERY CHECK** (table 1 of the deliverable). Load bearing: the pairing tool re-derives +9.7 pt
  (s42) / +9.1 pt (s43), gives +0.000 on a self-pair and recovers +18.3 pt uncompressed − default finetune on
  documents (`expQ/textarm/gate0/instrument.txt` lines 7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows
  are cut at the 256-token limit (204721); arm W's rows label 79.0% of 12,000 and its 8,000 NEW rows 76.2–81.2%
  (204934 / 204960 / `gate0/new_rows_bound.txt`); arm B's four new sets give **0 images confirmed by pixels** against
  all 8 evaluation sets (204972) and label 86.0% (204974).
- **THE BUDGET QUESTION IS CLOSED** (owner REQUEST 2026-12-26 01:28, repeated 03:09): *"option (ii), keep the 120
  GPU-hours, run arm B, drop arm S; the job-count limit is already 34 in campaign.conf"*. Executed at wake 11:
  `CAMPAIGN.md:22` carries the drop, `campaign.conf:41` reads `CAMP_MAX_CELLS=34` (set by the owner — the wake may
  never edit that file).
- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** Multi-hop text,
  paired n 1,500: the 4,000 text rows alone (arm R − default finetune) = **+8.5 pt** [+6.5, +10.6] p .000, 187 / 59;
  the chunk limit alone (T-full − arm R) = **+1.1 pt** [−0.3, +2.6] p .168, 76 / 59. They sum to the recorded +9.7 pt.
  Job 205804. **Seed 43 (205959 → read 205969) must replicate.** Listed second difference: arm R trains 499 optimizer
  steps against the default finetune's 437, so this pair cannot separate "4,000 text rows" from "4,000 more rows of
  any kind" — arm S was to do that and is dropped, so that follow-up is **parked, not answered**.
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so): arm R's seed-42 cell ran 120–148 s/step over steps 21–320 and
  86–94 over 321–439, one node, one recipe, restart 0; arm W's cells hold 75–82 s/step. The operational consequence
  stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm R seed 43 — job 205959**, at **442 of 499 steps** (28,288 of 31,936 rows) after 15 h 57, 125 s/step, ≈ 2 h of
  steps left → ends ≈ **12:20 today**, inside `--time 26:30:00`. Loss .3782, grad norm .14, epoch 0.882, 0 NaN / 0 OOM
  / 0 traceback. Still the off-GPU-bound regime of its seed-42 twin (`known_issues.md` row 107) — not a hang.
- **Arm R seed 43's gate-C read — job 205969**, chained `afterok:205959`, mirrors 205804 token for token. Starts
  ≈ 12:20, ends ≈ 13:20. **It decides gate C.**
- **Arm B seed 42 — job 206259**, at **79 of 562 steps** (5,056 of 35,968 rows) after 1 h 54, 85–88 s/step → ends
  ≈ **21:50 today**, far inside `--time 29:00:00`. Loss .4398, grad norm .17, epoch 0.125, 0 NaN / 0 OOM / 0
  traceback, config check `6 difference(s), 0 unexpected -> OK`.
- **Arm B seed 42's gate-B read — job 206772, submitted this wake**, chained `afterok:206259`, six sets in one job
  with the two DECIDING ones first so a requeue keeps them: `data/textarm_pagetype_ft_4k_holdout` (600),
  `…_holdout_annot` (450), then the four cost guards (documents, photographs, `CML=4096` MRQA, `TOPK=10` HotpotQA).
  `--time 2:45:00` from measurement (the page-type pair took 23:30 for 1,050 questions in job 205961; the four guards
  are job 205958's 1:58:05 less its two held-out sets), `-p gpu-be --exclude='homer-[005-009]'`.
- **Arm B seed 43 is NOT submitted on purpose** — the law's seed order: seed 43 follows only once seed 42's deciding
  read shows its interval is not wholly below 0.
- **Gate B's pass mark is with the owner** (`BLOCKED.md` 1). It blocks nothing until job 206772 lands tonight.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206772 | B, seed 42, gate-B read | PENDING (Dependency) | — | 6 sets: 600 / 450 / 1,500 × 4 | `afterok:206259`, `--time 2:45:00`, submitted this wake |
| 206259 | B, seed 42, full | RUNNING `gpu` homer-006 | 1 h 54 | 79 of 562 steps = 5,056 of 35,968 rows | healthy, ends ≈ 21:50 today |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 15 h 57 | 442 of 499 steps = 28,288 of 31,936 rows | healthy, ends ≈ 12:20 today |
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | `afterok:205959`; decides gate C |
| 206202 | B, seed 42, 20-step test | COMPLETED 0:0, `best` | 00:33:28 | 20 steps = 1,280 rows | 0.56 GPU-h; all pass conditions met |
| 205957 | W, seed 43, full | COMPLETED 0:0, `best` | 13:25:20 | 624 of 624 steps = 39,936 rows | 13.4 GPU-h, `expQ/textarm/ft_W_s43/model` |
| 205958 | W, seed 43, gate-A read | COMPLETED 0:0, `best` | 01:58:05 | 6 sets, 6,865 answers | 2.0 GPU-h; gate A decided |
| 206329 | bar audit, CPU | COMPLETED 0:0, `best` | seconds | 600 paired questions | 0 GPU-h; seed floor on gate B's set +3.0 pt |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h; dataset written, columns clean |
| 205960 / 205961 / 205962 | B precondition | COMPLETED 0:0, `best` | 00:23:45 / 00:23:30 / 00:16:41 | 600 + 450 questions each | 1.07 GPU-h; precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 rows | 13.8 GPU-h |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps = 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; 1 of 2 allowed relaunches spent |
| 204972 / 204974 / 204973 / 204963 / 204962 | B, gate-0 and set builds | ended, `best` | 26 / 4 / 4 / 2 min, 50 s | 22,600 images; 100 rows; 800 rows; 450 Q; 5,200 rows | 0 pixel matches; 86.0%; 0 failing rows; `gold_pages_shared=0` |
| 204960 / 204934 / 204827 | W, gate 0(d) | ended (`best`, `best`, `closed`) | seconds / 10 s / 2:30 | 4,000 / 12,000 rows | 79.6% / 79.0%; 204827 superseded (duplicated column) |
| 204935 / 204809 | 20-step tests, arms W / R | COMPLETED 0:0, `best` | 29:27 / 33:54 | 20 steps = 1,280 rows each | 0.49 GPU-h |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204811 / 204723 / 204733 / 204734 / 204721 | G0 prep cells | ended, verdicts recorded | — | — | gate 0 table 1 |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** — arm B's 20-step test was the last item (206202) |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42: the ROWS carry it** (+8.5 vs +1.1 pt). Seed 43 at 442 of 499 steps, read chained (205969), decides today. Bar audited **sound** |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **DECIDED, PASS at both seeds** (+3.3 / +2.5 pt multi-hop text; pooled +2.9). Flat on documents vs `ft_D`; −1.5 pt pooled on documents vs T-full, all infographics |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **seed 42 TRAINING** (206259, 79 of 562 steps), read chained (206772). Precondition passes at both seeds on both versions; **its bar is the one open owner question** |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- All three training logs read directly, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'` returns **0**
  in each of `ft_ta_205957.out`, `ft_ta_206202.out`, `ft_ta_206259.out`; config check `0 unexpected` in all three
  (lines 98 / 101 / 102); per-step deltas `623 → 624/624 [13:23:09, 77.23s/it]` (205957), `20/20 [31:28, 83.59s/it]`
  (206202), `75 → 79/562 [1:54:24, 87.73s/it]` (206259).
- Gate-A read 205958: six `eval_seq set N rc=0`, `unparseable: 0` six times, **0** matches for `exceeds` in the log,
  6/6 result files with n = 1500/1500/365/500/1500/1500, 2 answers over 1,200 characters of 6,865, 0 empty.
- Pooling checked before it was used: the two pooled files hold **3,000** records each and `paired_judge` reports
  `n: A 3000, B 3000, paired 3000` — the per-seed `#s42` / `#s43` suffix is what keeps the ids from colliding (new
  `known_issues.md` row; a naive concatenation reports 1,500 with no warning).
- **Spend: about 57.9 GPU-h of 120 done, about 34.5 running or queued, ≈ 108 projected** of 120.
- **Cells: 32 launched of CAMP_MAX_CELLS=34.** Exactly the two arm-B seed-43 cells are left, so a pre-authorised
  relaunch of any cell would need a cap raise only the owner can make (flagged below, not yet a question).
  Submissions this wake: **1 of 3**.

## Alerts handled this wake
- None. No ALERT, no REQUEST, no GATE. The verifier marked 5 claims `provisional` and **0 unsupported** at the last
  pass; the two it questioned hardest are restated above with the files they rest on, and the "39.9% teacher-identical"
  denominator it called wrong is replaced by the bar that matters (86.0% contains-the-answer, job 204974).

## Law changes this wake
- **`CAMPAIGN.md:54` corrected:** arm B is **562** steps for one epoch, not 563 — 36,000 rows at batch 64 drop the
  last partial batch, exactly as arm W's 624 (not 625) did. Measured on job 206259's own progress bar. A correction of
  arithmetic, not a relaxed bar.
- **`CAMPAIGN.md:154` prediction marked half WRONG and kept:** "arm W's 12,000 rows … cost nothing on documents or
  photos" — photographs cost nothing, documents do not (pooled −1.5 pt [−2.8, −0.2], all infographics). Its size half
  (+1 to +3 pt on HotpotQA over T-full) is right (+3.3 / +2.5).
- `known_issues.md`: one row added — nothing in expmon pools two seeds, and `paired_judge.py` keys records by
  `query_id`, so concatenating two seeds silently gives 1,500 pairs instead of 3,000 unless each id is suffixed.

## Deliverable
- `docs/textarm_results.md` rewritten whole: **table 2b is now the decided gate A at both seeds**, with the pooled
  column the law asks for, the difference to the default finetune at both seeds, the per-source split
  (bridge +3.4 pooled, comparison +1.0), the infographics cost, mean answer length and the cap share; table 1 closed
  for all three arms; table 3 and the spend updated; one new operational note on pooling.
- `expmon display --exp textarm` refreshed (32 run rows; it still prints "0 results" — `expmon results` has no row for
  this campaign, +1 on gripe `a95163a1`).
- Posted to the siblings (`passes`, `textonly`, `textslots`, all judging on two seeds): news **nce6979** — gate A
  decided at both seeds, with the document cost named, proof jobs 205797 / 205958 and the three pairing artefacts.
- Gripes: +1 on `58298520` (no pooled multi-seed paired read; the concrete suggestion is a per-file id namespace),
  +1 on `a95163a1` (the display page shows no number on the wake a gate decides).

## Blockers / needs the owner
- **`BLOCKED.md` 1 — gate B's pass mark** (unchanged, left byte-for-byte). Recommendation: the owner's own 2026-12-24
  mark (two seeds pooled ≥ +2 pt, both seeds positive) on the same 600-question set, 0 extra GPU-hours. Nothing waits
  on it today: arm B trains until ≈ 21:50 and its read lands tonight.
- **Not a question yet:** the job counter is exactly consumed by the two arm-B seed-43 cells still owed (32 + 2 = 34),
  so any pre-authorised relaunch would need `CAMP_MAX_CELLS` raised — a campaign.conf change only the owner can make.

## What the next wake does, in order
1. **Decide gate C at seed 43** (job 205969, ends ≈ 13:20): health first (every row judged, `judge_unparseable` 0,
   0 `exceeds` in the LOG), then pair arm R s43 against `expQ/firstshot/ft_D_s43/eval/` and against
   `ft_Tfull_s43/eval/` on multi-hop text and out-of-domain text, teeing into
   `expQ/textarm/gate_c/armR_s43_pairings.txt`. Pre-written thresholds: the **rows** carry it if R − `ft_D` ≥ +6 pt
   with the interval above 0 AND T-full − R is inside ±2 pt. If it replicates seed 42, **gate C is decided at both
   seeds** → rewrite `docs/textarm_results.md` whole, refresh the display, post `expmon handoff tell`, and the point
   `gates-read-both-seeds` goes to 2/3.
2. **Check arm B seed 42 (206259)** is still healthy and on track for ≈ 21:50 (per-step deltas, 0 NaN).
3. **When job 206772 lands tonight: read gate B at seed 42** on BOTH versions of the held-out page-type set (the law
   needs them to agree in sign) plus the four cost guards, against `ft_Tfull_s4{2,3}` already on disk. Then **launch
   arm B seed 43** unless the seed-42 interval is wholly below 0 — the last two cells of the campaign.
4. **If the owner answered the gate-B bar question**, write his words into `CAMPAIGN.md` and table 2e *before* any
   arm-B read is paired.

**NEXT written this wake:** `wake-when job:205969 max 6h` + `full`. The wait is on gate C's seed-43 read alone
(ends ≈ 13:20): a `wake-when` on several jobs fires only when ALL of them have left the queue, and arm B's finetune
does not end until ≈ 21:50 — waiting on both would hold the gate-C verdict back by eight hours for nothing. Arm B's
own read (206772) is chained and cannot start before then, so the wake after this one picks it up. The step after
this wait needs the pinned model: a gate verdict at two seeds, and possibly arm B seed 43's launch.
