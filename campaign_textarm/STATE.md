# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 — 2026-12-25 01:14 → 01:40. Woken because the wait on arm W's smoke (`job:204935`) ended.
**The wake's first act was to NOT do what the last wake told it to do.** Wake 3 left a capitalised order to kill
and relaunch arm W's full cell on a step rate of 137 s/step; the campaign's read-only verifier marked that number
unsupported, and re-measuring it confirms the verifier: the cell runs at **79 s/step** and its wall-clock request
has 34% of margin. Nothing was killed. Besides that, the like-for-like label control is done (0 GPU-h) and arm B's
real data sets are built (0 GPU-h).

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 is CLOSED and PASSES for parts (a) and (c)**, at a cost of **1.1 GPU-h of the 1.5 budgeted**. The four
  instrument checks, the chunk-limit count, the collator dry run and the label check are each backed by their own
  output file and job id — the full table is now in the deliverable `docs/textarm_results.md` (written this wake).
  The headline of each: the pairing tool re-derives the recorded **+9.7 pt** (seed 42) and **+9.1 pt** (seed 43)
  within 0.1 pt, gives **+0.000** on a file paired with itself and recovers **+18.3 pt** for the uncompressed
  decoder over the default finetune on documents (n 1,500 pairs each, `expQ/textarm/gate0/instrument.txt`);
  **41.4%** of the 4,000 text training rows are cut at the 256-token text limit, so arm R has something to measure
  (job 204721); the 12,000 new text rows read clean through the real training collator (job 204828); their labels
  contain the reference answer on **79.0%** of all 12,000 rows against a bar of 70% (job 204934).
- **NEW this wake — arm W's 8,000 extra text rows are labelled as well as the 4,000 already in use** (job 204960,
  `best`, CPU 0 GPU-h, `expQ/textarm/gate0/label_agree_text4k.json`): the same check on
  `data/firstshot_text_ft_4k_teacher`, the exact rows T-full trains on, gives **79.6% (n 4,000)** against arm W's
  **79.0% (n 12,000)** — a difference of **−0.6 pt**, with every source agreeing within 3 pt (SQuAD 89.2 vs 89.7,
  HotpotQA bridge 83.8 vs 83.2, comparison 74.9 vs 77.9, SearchQA 79.2 vs 77.4, TriviaQA-web 77.2 vs 75.6,
  NaturalQuestions 75.0 vs 73.7, NewsQA 64.0 vs 62.6). This is the control the law asked for: if arm W comes back
  flat, "the new labels are worse" is no longer an available explanation.
- **NEW this wake — arm B's real data sets exist** (job 204962, `best`, CPU 0 GPU-h, 50 s):
  `data/textarm_pagetype_ft_4k` = **4,000 training rows, exactly 1,000 per page type** (tables, web pages, app
  screens, diagrams), 1.20 GiB; `data/textarm_pagetype_ft_4k_holdout` = **gate B's deciding set, 600 questions,
  150 pages per type**; `data/textarm_pagetype_ft_4k_holdout2` = the repeat set, 600 questions on pages disjoint
  from both. The builder reports **`gold_pages_shared=0`** — no held-out page appears in a training row, gold or
  distractor. The 200-row trial build (job 204733) is superseded. **No arm-B GPU-hour was spent**: the owner
  checkpoint gates arm B's finetunes, and the law keeps the builders running while that checkpoint waits.
- **Arm W's 20-step smoke PASSES** (job 204935, `best`, 0.49 GPU-h): config check 7 differences / **0 unexpected**
  (the 7th is the smoke's own `max_steps`), 20/20 steps = 1,280 rows, loss .520 → .434, grad norm .16–.86,
  0 NaN, 0 OOM, 0 traceback, held-out loss .650 / Rouge-L .681.
- **Arm R's 20-step smoke PASSES** (job 204809, `best`, 0.57 GPU-h): config check 0 unexpected, 20/20 steps,
  loss .543 → .558, 0 NaN / 0 OOM / 0 traceback.
- **Arm W's 12,000-row text set CONTAINS the baseline's 4,000** (job 204916, `expQ/textarm/smoke/contain_chat.json`):
  4,000 of 4,000 question ids present, question text identical 4,000/4,000, document list identical 4,000/4,000,
  0 duplicate ids. One residual difference, written into the law's arms table: **3,803 of those 4,000 labels
  (95.1%) are byte-identical** to T-full's and 4.9% differ, so arm W varies the 8,000 extra rows **plus** a 4.9%
  label refresh. (`provisional:` the claim that the 4.9% differ **in wording only** rests on 25 printed examples,
  at least two of which change content — the verifier's note; it is not needed by any gate.)
- **The baseline every gate reads against** (adopted jobs 204646 / 204647, 1.2 GPU-h each, every row judged,
  `judge_unparseable` 0, 0 `exceeds`): text arm minus default finetune, paired per question —
  documents **+1.7 pt** [−0.1, +3.7] (s42) / **+2.2 pt** [+0.5, +3.9] (s43); photographs −1.1 / −0.3; held-out
  documents (n 365) +4.4 / +2.2; held-out charts (n 500) +1.4 / +2.4
  (`expQ/textarm/gate0/adopted_reads_paired.txt`).

**Corrected this wake — the verifier's one unsupported claim**
- **Arm W's full cell does NOT need killing, and its step rate is 79 s/step, not 137.** Wake 3 read "137 s/it" off
  the progress bar at step 2 of the smoke and concluded that 625 steps needed 23.8 h against a 18:40:00 request.
  That figure is tqdm's **cumulative average**, inflated by a 220-second first step; the same log settles at
  `20/20 [29:27<00:00, 76.41s/it]`. The full cell (job 204936) is now 16 steps in at a measured **79 s/step**, so
  624 steps need **13.9 h** — **34% of margin** inside its wall-clock. Cost of the error avoided: killing a healthy
  cell before its first checkpoint, about 1 GPU-h plus a restart. Recorded as a known_issues row.
- **The explanation wake 3 gave for arm R being slow ("a busy node") is also wrong, and is corrected in the law.**
  `squeue -w homer-008` shows only our two jobs there (16 of 28 CPUs), and on that one uncontended machine, at the
  same minute, **arm R runs 132 s/step while arm W runs 79** — 1.67× apart. The rate tracks the **recipe**: a
  64-row step of arm R draws about 176 page images (87.5% of its rows carry images) against about 141 for arm W
  (70%), which accounts for roughly 1.25× of the 1.67×. The remainder, and arm R's own smoke at 84.3 s/step on
  homer-012 over the identical first 20 rows, is **not explained** and is not worth GPU-hours to chase.

**Open, and running**
- **Arm R (part c: do the rows or the chunk limit carry the gain?), seed 42** — job 204810, **step 80 of 499 =
  5,120 of 31,936 rows (16% of its one epoch)**, loss .586 → .433, grad norm .15–1.20, 0 NaN, 0 OOM, config check
  5 differences / 0 unexpected. **It will hit its 15 h wall at about step 408** and needs one resume relaunch,
  which continues from the checkpoint at step 400 (pre-authorised; costs ~9 steps of recompute, not 400).
  **`expmon check` flags it `starved util=0% over 63m`. Diagnosed, not acted on:** the GPU really is idle — four
  consecutive `expmon occupancy` samples read **0%** while arm W on the same node read **33–100%** in the same
  seconds — but the cell is **not stuck**: it advanced from step 77 to step 80 while this wake ran. Arm R is bound
  **off** the GPU (image decode / data prep). The pre-authorised cure is kill → `expmon optimize` → relaunch the
  best fit, and it does **not** apply: arm R's recipe is fixed by the comparison (it must equal T-full except the
  text chunk limit), and any dataloader or batch-size key falls outside the config-check allow-list, which would
  close the cell as `config`. The same recipe ran at 84.3 s/step on homer-012 as its own smoke and at 86 s/step as
  T-full, so the recipe is not the cause either.
- **Arm W (part a: do more text rows buy more?), seed 42** — job 204936, **step 16 of 624 = 1,024 of 40,000 rows**,
  loss .585, config check 6 differences / 0 unexpected, 79 s/step, finishes in about 13 h well inside its wall.
- **Arm B's annotation twin** — job 204963 building `data/textarm_pagetype_ft_4k_holdout_annot` (the same 600
  held-out pages with the page collections' own annotations as question and answer). Expected to cover 3 of the 4
  page types: app screens carry captions, not questions (smoke 204823: 0 of 20 screen rows, 20/20 for diagrams,
  web pages and tables).
- **Arm B's finetunes** — behind the owner checkpoint; nothing of them is running and nothing may start.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204810 | R, seed 42, full | RUNNING homer-008 | 3:05 | 80 of 499 steps = 5,120 of 31,936 rows | 132 s/step → 18.3 h needed against a 15:00:00 wall; times out near step 408, resumes from checkpoint-400. GPU util 0% and steps still advancing = off-GPU bound, **not** a hang; not killed |
| 204936 | W, seed 42, full | RUNNING homer-008 | 40 min | 16 of 624 steps = 1,024 of 40,000 rows | **79 s/step → 13.9 h, wall 18:40:00, 34% margin. NOT killed — see the correction above** |
| 204963 | B, annotation twin of the held-out set | RUNNING gpu-be | 5 min | — | CPU, `--env HF_HUB_OFFLINE=0`; chained `afterok:204962` |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0 | seconds | 4,000 rows | 79.6% against arm W's 79.0% |
| 204935 | W, seed 42, 20-step smoke | COMPLETED 0:0 | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0 | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204826 | W, teacher labels | COMPLETED 0:0 | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204828 | W / gate 0(c) | COMPLETED 0:0 | 45 s | 200 sampled rows | 0 failures |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0 | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0 | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents
  and held-out charts. Verdicts recorded with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the
  arm-B trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own
  label with outputs under `expQ/textarm/`. Adopted as evidence; most carry no row in `expmon grid textarm`.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS**, 1.1 GPU-h of 1.5. Its table is in `docs/textarm_results.md` |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | training, 15% of its epoch; one resume relaunch owed when it times out |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh) | gate A vs T-full, same seed | training, 3% of its epoch, comfortably inside its wall |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first.** Data now exists (4,000 + 600 + 600 rows); three checks still owed, all cheap |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- Arm R 204810: `[config_check] 5 difference(s), 0 unexpected -> OK`; loss .5858 → .4333 over 4,928 rows; grad
  norm .1465–1.203; 0 NaN, 0 `CUDA out of memory`, 0 traceback (case-insensitive count over the whole log).
- Arm W 204936: `[config_check] 6 difference(s), 0 unexpected -> OK`; loss .5851 at step 10; 0 NaN / 0 OOM /
  0 traceback; per-step deltas 79, 81, 75, 82, 80 s.
- Arm W smoke 204935: `train_runtime` 1,768 s for 20 steps = 88.4 s/step including one mid-run held-out eval;
  final bar `76.41s/it`; held-out loss .6503, Rouge-L .6811.
- Capacity: 25 GPUs free cluster-wide, disk 1.3 T free (floor 200 G), both well clear.
- **Budget risk, named with numbers before it bites.** The law budgets arm R at 24 GPU-h for both seeds
  (2 × 11.9 h, measured on the recorded twins). Seed 42 is on course for **18.6 h alone** (18.3 h of steps plus
  ~0.3 h of recompute after its timeout) — **+6.7 h over its half of the budget**. If seed 43 runs at the same
  rate, arm R costs about 37 h instead of 24 and round 1 lands near **76 GPU-h instead of 62**, which with round 2
  at 58 would pass the campaign's 120. It is **not over yet** and no rule is broken: seed 43 may well land on a
  machine where this recipe runs at 84 s/step, as both earlier runs of it did. The next wake re-derives this from
  arm R seed 42's finished `train_runtime` and writes BLOCKED.md if the projection still passes 120.
- **Spend: about 8.6 GPU-h of 120** — adopted baseline reads 2.4, gate 0 itself 1.1 (two smokes + one crashed
  check), teacher labelling 1.53 (out of arm W's own 3 h label allowance), the two finetunes in flight ≈ 3.5 so
  far. Every CPU cell this wake cost 0. Committed and not yet spent: arm R's remaining ≈ 15.5 h (plus ≈ 0.3 h of
  recompute after its timeout), arm W's remaining ≈ 13 h.

## Alerts handled this wake
- The ALERT of 00:38 ("1 claim in STATE.md is not backed by the grid") is answered: the 137 s/step claim is
  re-measured, corrected to 79 s/step with its log lines, and the action it was driving (kill job 204936) is
  cancelled. ALERT deleted. No new alert.

## Law changes this wake (one correction, no relaxation)
1. The `--time` rule added by wake 3 said "from the SLOWEST step rate this campaign has measured" and blamed a
   busy node. **Corrected, with the wrong version kept and marked:** `--time` comes from a **full cell's settled
   rate — that arm's own where one exists, otherwise the slowest measured** — never from a 20-step smoke and never
   from a progress bar in the first ~10 steps (that is a cumulative average, not a step time).
2. `known_issues.md`: the "busy node" row is corrected in place with the contradicting measurement, and a new row
   records the tqdm cumulative-average trap and the rule "re-measure the number a previous wake's capitalised
   order rests on — a kill is irreversible, a timeout is not".

## Deliverable
`docs/textarm_results.md` written this wake (it did not exist): what the campaign asks in plain words, the full
gate-0 table with n / measured / bar / verdict per check, the per-source label-quality comparison, the baseline
table for gates C / A / B with the bars fixed in advance, and the finetune sets per arm with their steps and
GPU-hours. No gate C / A / B row exists yet — the cells are training.

## Blockers / needs the owner
- **Nothing waits on the owner today.** The arm-B checkpoint is owed once gate C's table and arm W's seed-42 table
  exist (both finetunes must finish and be read first). It will carry three facts already in hand: the rows are
  built (1,000 per page type, 600-question held-out set, `gold_pages_shared=0`), their trial labels passed at
  91.0%, and the annotation version of the test set cannot cover app screens — so the style check the law requires
  would rest on about 450 of its 600 questions.
- Hand-offs: **`d264d6`** (the annotation twin's builder) **closed this wake** — the script was delivered at commit
  632412a and is running as job 204963. **`e84bf8`** (a one-line guard so `scripts/relabel_mm_teacher.py` does not
  die on a set it labelled itself) stays open; the pisco chat has already fixed the calling script
  (`label_check.sbatch`, commit af757d4), which is enough for this campaign.

## What the next wake does, in order
1. **Relaunch arm R seed 42** with the identical command and `--time` from its own measured 132 s/step
   (499 steps × 132 s × 1.25 ≈ 23 h): it resumes from checkpoint-400, it does not restart.
2. **Arm B's three remaining checks**, all cheap, on the real sets: `scripts/dedup/page_hash.py` against every
   evaluation set (CPU), `scripts/textarm/dryrun_ft.py` through the real collator (CPU), and the n-100 label check
   on THIS draw of the rows (GPU, minutes — the trial draw gave 91.0%).
3. Read job 204963's output and record how many of the 600 annotation questions each page type yields.
