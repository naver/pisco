# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 — 2026-12-25 18:14 → 18:55. Woken by the wait this campaign set (`wake-when job:205796,205797,205804`):
arm R's resumed finetune and BOTH seed-42 reads left the queue, all COMPLETED 0:0. **The campaign has its first
two answer numbers.** This wake read them, launched both seed-43 replicates with one read chained, and wrote the
owner checkpoint the law owes before round 2.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 0 CLOSED IN FULL AND PASSES**, 1.2 GPU-h of the 1.5 budgeted. Unchanged from wake 6; the whole table
  (every check, its n, its number, its bar, its job) is `docs/textarm_results.md` table 1. Its four load-bearing
  numbers: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives **+0.000** on a self-pair and
  recovers **+18.3 pt** uncompressed − default finetune on documents (n 1,500 each,
  `expQ/textarm/gate0/instrument.txt`); **41.4%** of the 4,000 text training rows are cut at the 256-token limit
  (job 204721); arm W's rows are labelled **79.0%** of 12,000 against a 70% bar (job 204934), the 8,000 NEW rows
  alone bounded to **76.2–81.2%** (`gate0/new_rows_bound.txt`); arm B's four new sets give **0 images confirmed by
  pixels** against all 8 evaluation sets, 32 set pairs (job 204972).

- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** On multi-hop
  text questions at 10 paragraphs, paired n 1,500, Qwen3-8B rubric judge, cap 512:
  **the 4,000 text rows alone** (arm R − default finetune, both at the 256-token cut) = **.6633 vs .5780 = +8.5 pt**
  [+6.5, +10.6] McNemar p .000, 187 won / 59 lost; **the chunk limit alone** (T-full − arm R, both with the rows) =
  **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. The two sum to the recorded **+9.7 pt** (+8.5 + 1.1 =
  +9.6). The law's pre-written bar for "the rows carry it" — rows ≥ +6 pt with the CI above 0 AND limit inside
  ±2 pt — is met at this seed. On the out-of-domain text set the whole effect is only +2.3 pt and splits into
  +1.4 (rows) / +0.9 (limit), neither attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`.
  **Seed 43 (job 205959) must replicate before gate C is called.**

- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89 (bar ≥ +2 pt with the
  CI above 0, on either text set). Out-of-domain text +1.1 pt [−0.7, +2.9] p .252 — the bar needs only one set.
  **Cost guard holds:** documents −1.4 pt [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8]; neither below −2 pt,
  neither CI wholly below 0. Against the DEFAULT finetune (the recipe a new chain would replace) arm W is
  **+12.9 pt** [+10.6, +15.3] on multi-hop text, **+3.4 pt** [+1.4, +5.3] out-of-domain, and flat on documents
  (+0.3) and photographs (−0.8). The gain is all in bridge questions (+4.2 pt, n 1,197); comparison questions
  −0.3 pt (n 303). Job 205797, `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (job 205957) running.**
  Watch item, deciding nothing by law: held-out documents −3.8 pt [−8.2, +0.3] (n 365), the table's largest
  negative.

- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (job 204936) COMPLETED 0:0 13:50:11 =
  13.8 GPU-h, 624/624 steps = 39,936 of 40,000 rows, 0 NaN / 0 OOM / 0 traceback, config check
  `6 difference(s), 0 unexpected -> OK`, last-10 training loss mean **.354** beside T-full s42's .3673 (health
  only), final held-out eval loss .5199 Rouge-L .7417. Arm R (jobs 204810 + 205796) now 499/499 steps = 31,936 rows
  at **18.3 GPU-h** (15.0 + a 3:20:35 resume), config check `5 difference(s), 0 unexpected -> OK`, last-10 loss
  mean **.380**, held-out eval loss .5281 Rouge-L .7830.

- **Both seed-42 reads are healthy.** 205797 (six sets) COMPLETED 0:0 02:00:19 = 2.0 GPU-h, every row judged
  (1,500 × 4, 365, 500), `judge_unparseable` 0, 0 `exceeds` in the LOG, 0 of 6,865 answers over 1,200 characters.
  205804 (two sets) COMPLETED 0:0 00:58:10 = 1.0 GPU-h, 1,500/1,500 on each, `judge_unparseable` 0, 0 `exceeds`,
  1 of 3,000 answers over 1,200 characters.

- **The step rate tracks neither machine nor recipe** (settled wake 6, unchanged): arm R's seed-42 cell ran
  120–148 s/step over steps 21–320 and 86–94 over 321–439, one node, one recipe, restart 0. Arm W's own cell, by
  contrast, held **76.9–82.6 s/step across all 29 of its twenty-step blocks** — a 1.07× spread against arm R's
  1.72× on the same machine, which is why `--time` is now sized from the slowest regime an arm's OWN full cell has
  shown. Posted to the siblings (news `na87f38`).

**Open, and running**
- **Arm W seed 43 — job 205957**, submitted 18:33, `--time 18:30:00` = 624 steps × 82.6 s/step (the slowest block
  of arm W's own full cell) × 1.25. 624 steps = 40,000 rows = 1 epoch.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`. The same six sets in the same order as
  205797, so every pair is like for like. `--time 3:00:00` against 2:00:19 measured.
- **Arm R seed 43 — job 205959**, submitted 18:36, `--time 26:30:00` = 499 steps × 148 s/step (the slowest regime
  arm R's own full cell showed) × 1.25 + load, eval and save. Its two-set gate-C read is NOT yet submitted:
  CAMP_MAX_SUBMIT_PER_WAKE=3 was spent on these three. It is the next wake's first launch.
- **Arm B's finetunes and arm S** — behind the owner checkpoint written this wake (`BLOCKED.md`). Nothing of them
  runs and nothing may start.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205957 | W, seed 43, full | PENDING/RUNNING `gpu` | just submitted | 624 steps = 40,000 rows = 1 epoch | `--time 18:30:00` from arm W's own slowest block, 82.6 s/step |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets, 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | chained `afterok:205957`, `--time 3:00:00`, `-p gpu-be -x homer-[005-009]` |
| 205959 | R, seed 43, full | PENDING/RUNNING `gpu` | just submitted | 499 steps = 31,936 rows = 1 epoch | `--time 26:30:00` from arm R's own slowest regime, 148 s/step |
| 204936 | W, seed 42, full | COMPLETED 0:0, verdict `best` | 13:50:11 | 624 of 624 steps = 39,936 of 40,000 rows | 13.8 GPU-h, 76.9–82.6 s/step, model at `expQ/textarm/ft_W_s42/model` |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, verdict `best` | 03:20:35 | 400 → 499 steps, completing 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h; model at `expQ/textarm/ft_R_s42/model` |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, verdict `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h, gate A table 2b |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, verdict `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h, gate C table 2a |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, verdict `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; relaunch 1 of the 2 allowed is now spent |
| 204972 | B, pages vs every eval set | COMPLETED (exit 3, `--ok-exit 3`), `best` | 26 min | 22,600 images vs 8 eval sets | 0 confirmed matches — PASS, 0 GPU-h |
| 204974 | B, gate 0(d) on the real draw | COMPLETED 0:0, `best` | 4 min | 100 rows | 86.0% ≥ 70% — PASS |
| 204973 | B, gate 0(c) on the real sets | COMPLETED 0:0, `best` | 4 min | 800 rows over 4 sets | 0 failing rows — PASS |
| 204963 | B, style-check twin | COMPLETED 0:0, `best` | 2 min | 450 of 600 questions | app screens yield 0; 3 of 4 page types |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0, `best` | seconds | 4,000 rows | 79.6% beside arm W's 79.0% |
| 204935 | W, seed 42, 20-step smoke | COMPLETED 0:0, `best` | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0, `best` | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204828 | W / gate 0(c) | COMPLETED 0:0, `best` | 45 s | 200 rows | 0 failures |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0, `closed` | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0, `best` | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |
| 204811 / 204827 / 204723 / 204733 / 204734 / 204721 | G0 prep cells | ended, verdicts recorded | — | — | gate 0 table 1 |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents
  and held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the
  arm-B trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its
  own label with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED IN FULL, PASS**, 1.2 GPU-h of 1.5 |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42 read: the ROWS carry it** (+8.5 vs +1.1 on multi-hop text). Seed 43 running (205959); its read is the next wake's first launch |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 running (205957) with its read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint, BLOCKED.md question 1.** Every check passes; `data/textarm_pagetype_ft_4k_teacher` is not built yet |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes; proposed for dropping in BLOCKED.md question 2 |

## Health evidence this wake (numbers, not adjectives)
- 204936: 0 NaN, 0 `CUDA out of memory`, 0 traceback (case-insensitive, whole log); `[config_check] 6 difference(s),
  0 unexpected -> OK`; per-step s by twenty-step block, all 29 of them: 78.7 78.5 82.6 79.7 79.1 79.0 79.0 80.2 79.5
  79.0 80.2 79.7 80.2 78.3 79.6 80.3 80.2 80.0 78.7 79.5 77.5 80.2 81.4 78.2 78.5 79.2 76.9 79.0 81.0.
- 205796: 0 NaN, 0 OOM, 0 traceback; `[config_check] 5 difference(s), 0 unexpected -> OK`; resumed from
  checkpoint-400 with all connector keys matched. **Its final `train_loss` 0.07608 is NOT the loss** — HF divides
  this run's 99 steps of loss by the 499 total steps; 0.07608 × 499 / 99 = 0.384, matching its per-step lines
  (.331–.404). New known_issues row.
- Reads 205797 / 205804: `judge_unparseable` 0 on all 8 result files, 0 `exceeds` in either LOG, 1 answer of 9,865
  over 1,200 characters. Mean answer length by set: multi-hop text 44 / 45 characters, out-of-domain text 38,
  documents 15, photographs 34, held-out documents 11, held-out charts 20.
- Measured compression at read time: **8 tokens per slot**; 53.3 slots per out-of-domain text question, 177.3 per
  multi-hop question (10 paragraphs), 430.7 per document question = **107.7 slots per document page**. Arms R and W
  read at identical slot counts — the chunk limit is a training-time factor only.
- Capacity at launch: `gpucap land a100 1` → 10 free nodes, gpu QOS 8 per user with 5 in use before these two
  trainings (7 of 8 after, 1 left for the sibling `passes`); disk 977 G free (floor 200 G).
- **Spend: about 41 GPU-h of 120 done, about 35 more running.** Done: baseline reads 2.4, gate 0 1.2, teacher
  labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the two seed-42 reads 3.0, two smokes 1.1. Running: arm R
  seed 43 ≈ 18, arm W seed 43 ≈ 14, arm W's seed-43 read ≈ 2. **Projection ≈ 138 if arms B and S both run, against
  the 120 budgeted** — BLOCKED.md question 2, with "drop arm S" recommended.
- Cells: 23 launched of CAMP_MAX_CELLS=30. Submissions this wake: 3 of 3.

## Alerts handled this wake
- None. The brief carried no ALERT, no REQUEST, no GATE. The wake 6 verifier agreed with both STATE.md claims it
  re-derived (gate 0, and the carried-forward pairing numbers), marking both `provisional` only because they were
  labelled so — both are re-derived here from the same files.

## Law changes this wake
- None. No rule tightened, none relaxed. The wake-6 tightening (`--time` from the slowest regime an arm's own FULL
  cell has shown) was applied for the first time here: arm R seed 43 asks 26:30:00 where seed 42 asked 15:00:00.

## Deliverable
`docs/textarm_results.md` rewritten whole: table 1 gate 0 (unchanged, closed), **new table 2a gate C** (the three
comparisons that split the text arm's +9.7 pt, with the arithmetic), **new table 2b gate A** (six sets, each with
its paired difference, CI, McNemar p, won/lost, the difference to the default finetune, the uncompressed score, the
gap to uncompressed against the owner's 2-pt bar, slots per question, mean answer length and the health count),
table 2c the baseline and the pre-written bars, table 3 the finetune sets with real rows seen and the spend.
`display_textarm.html` refreshed (23 runs). The law's prediction on gate C is resolved in table 2a — direction
right, reason wrong — and kept, marked, not deleted.

## Blockers / needs the owner
- **`campaign_textarm/BLOCKED.md` written this wake, two questions, neither stopping current work:**
  1. **Arm B — train it (34 GPU-h) or not?** Every check it owed passes (labels 86.0% of 100 vs a 70% bar; 0
     failing rows of 800 through the real collator; 0 confirmed page matches against all 8 eval sets;
     `gold_pages_shared=0`; 1,000 rows per page type; style twin 450 of 600 with 0 app screens).
     **Recommended first: a ≈ 1.5 GPU-h read** of T-full (both seeds) and the uncompressed decoder on the
     600-question held-out set and its 450-question style twin — the law already makes "uncompressed − T-full
     ≥ +10 pt on this set at both seeds" a precondition for gate B deciding anything. Under 5 GPU-h, undoable,
     no direction chosen, so the owner's standing rule can take it as a REQUEST; if the gap is absent, 34 GPU-h
     are saved.
  2. **The 120 GPU-h budget is projected to ≈ 138.** Recommended: keep 120 and **drop arm S** (28 GPU-h), which
     answers all three of the owner's questions and parks only the follow-up.
- Hand-offs: **`e84bf8`** (a one-line guard so `scripts/relabel_mm_teacher.py` does not die on a set it labelled
  itself) stays open and is not blocking — `label_check.sbatch` already branches around it. It becomes blocking
  only if arm B is approved, since arm B needs `data/textarm_pagetype_ft_4k_teacher` built by that script.
- Posted to the siblings this wake (news `n696466`): the rows, not the chunk limit, carry the text gain, and
  12,000 rows add +3.3 pt more — both marked seed 42 only.
- expmon gripe this wake: `+1` on `551e2846` (no `expmon relaunch <jid>`: building the seed-43 twin of a six-set
  eval meant grepping the finished job's own log for its positional arguments; the launch row holds none).

## What the next wake does, in order
1. **Launch arm R seed 43's two-set gate-C read** — `CML=4096` MRQA then `TOPK=10` HotpotQA, chained
   `afterok:205959` if 205959 is still running, or straight if it has ended. `--time 1:30:00` (57 min measured).
   This is the one thing this wake could not submit.
2. **When job 205958 ends, write gate A at seed 43** and decide gate A: pair arm W s43 against
   `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets (bar ≥ +2 pt with the CI above 0 on MRQA or HotpotQA;
   cost guard documents and photographs ≥ −2 pt or CI not wholly below 0). Health first.
3. **When arm R s43's read ends, write gate C at seed 43** and decide gate C: R − ft_D and T-full − R on both text
   sets against the pre-written thresholds.
4. **Do not start arm B or arm S** until a REQUEST answers BLOCKED.md. If the owner takes the 1.5 GPU-h
   precondition read, launch it as one `eval_seq` job per model on `data/textarm_pagetype_ft_4k_holdout` and
   `…_holdout_annot`, then report whether uncompressed − T-full ≥ +10 pt at both seeds.
5. **If both gates decide**, rewrite `docs/textarm_results.md` with the pooled two-seed differences, refresh
   `expmon display --exp textarm`, and post the settled lines to the siblings.
