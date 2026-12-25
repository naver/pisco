# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 — 2026-12-25 18:44 → 19:15. Woken by the owner: an empty `GATE` plus a `REQUEST` written by the standing
rule of 2026-11-12 ("i accept all recommended actions"). The REQUEST accepted **my own recommendation on arm B**
— run the 1.5 GPU-hour precondition read BEFORE any arm-B training. **It is launched and running** (three jobs).
Nothing else changed: the three seed-43 jobs of wake 7 are still running, and no gate decided this wake.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 0 CLOSED IN FULL AND PASSES**, 1.2 GPU-h of the 1.5 budgeted. Unchanged; the whole table (every check,
  its n, its number, its bar, its job) is `docs/textarm_results.md` table 1. Its four load-bearing numbers: the
  pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives **+0.000** on a self-pair and recovers
  **+18.3 pt** uncompressed − default finetune on documents (n 1,500 each, `expQ/textarm/gate0/instrument.txt`
  lines 7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows are cut at the 256-token limit (1,655 of
  4,000, job 204721); arm W's rows are labelled **79.0%** of 12,000 against a 70% bar (job 204934), the 8,000 NEW
  rows alone bounded to **76.2–81.2%**; arm B's four new sets give **0 images confirmed by pixels** against all 8
  evaluation sets, 32 set pairs (job 204972).

- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** On multi-hop
  text questions at 10 paragraphs, paired n 1,500, Qwen3-8B rubric judge, cap 512:
  **the 4,000 text rows alone** (arm R − default finetune, both at the 256-token cut) = **.6633 vs .5780 = +8.5 pt**
  [+6.5, +10.6] McNemar p .000, 187 won / 59 lost; **the chunk limit alone** (T-full − arm R, both with the rows) =
  **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. The two sum to the recorded **+9.7 pt**. The law's
  pre-written bar for "the rows carry it" — rows ≥ +6 pt with the CI above 0 AND limit inside ±2 pt — is met at this
  seed. On the out-of-domain text set the whole effect is only +2.3 pt and splits into +1.4 (rows) / +0.9 (limit),
  neither attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43 (job 205959) must
  replicate before gate C is called.**

- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89 (bar ≥ +2 pt with the
  CI above 0, on either text set). Out-of-domain text +1.1 pt [−0.7, +2.9] p .252 — the bar needs only one set.
  **Cost guard holds:** documents −1.4 pt [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8]; neither below −2 pt,
  neither CI wholly below 0. Against the DEFAULT finetune arm W is **+12.9 pt** [+10.6, +15.3] on multi-hop text,
  **+3.4 pt** [+1.4, +5.3] out-of-domain, and flat on documents (+0.3) and photographs (−0.8). The gain is all in
  bridge questions (+4.2 pt, n 1,197); comparison questions −0.3 pt (n 303). Job 205797,
  `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (job 205957) running.** Watch item, deciding nothing by
  law: held-out documents −3.8 pt [−8.2, +0.3] (n 365), the table's largest negative.

- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (job 204936) COMPLETED 0:0 13:50:11 =
  13.8 GPU-h, 624/624 steps = 39,936 of 40,000 rows, 0 NaN / 0 OOM / 0 traceback, config check
  `6 difference(s), 0 unexpected -> OK`, last-10 training loss mean **.354** beside T-full s42's .3673 (health
  only), final held-out eval loss .5199 Rouge-L .7417. Arm R (jobs 204810 + 205796) 499/499 steps = 31,936 rows at
  **18.3 GPU-h** (15.0 + a 3:20:35 resume), config check `5 difference(s), 0 unexpected -> OK`, last-10 loss mean
  **.380**, held-out eval loss .5281 Rouge-L .7830.

- **Both seed-42 reads are healthy.** 205797 (six sets) COMPLETED 0:0 02:00:19 = 2.0 GPU-h, every row judged
  (1,500 × 4, 365, 500), `judge_unparseable` 0, 0 `exceeds` in the LOG, 0 of 6,865 answers over 1,200 characters.
  205804 (two sets) COMPLETED 0:0 00:58:10 = 1.0 GPU-h, 1,500/1,500 on each, `judge_unparseable` 0, 0 `exceeds`,
  1 of 3,000 answers over 1,200 characters.

- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls this an operational
  inference from single uncontrolled cells, and the deliverable says the cause is unproven): arm R's seed-42 cell
  ran 120–148 s/step over steps 21–320 and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell
  held **76.9–82.6 s/step across all 29 of its twenty-step blocks** — a 1.07× spread against arm R's 1.72× on the
  same machine. That is why `--time` is now sized from the slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm B's precondition read — jobs 205960 / 205961 / 205962, launched 19:02–19:04, all RUNNING on homer-010.**
  This is the REQUEST, executed exactly as recommended and nothing wider. Three reads of the SAME two sets, so
  every pair is like for like: the 600-question held-out page-type set `data/textarm_pagetype_ft_4k_holdout`
  (tables, web pages, screens, diagrams, 150 each) then its 450-question annotation twin
  `…_holdout_annot`, both at the documents' settings `MNT=512 PX=1003520 TOPK=4`, judge Qwen3-8B rubric.
  205960 = T-full seed 42, 205961 = T-full seed 43, 205962 = the uncompressed decoder (`MODE=base`).
  `--time 1:00:00` from 1.12 s per answer measured on job 204646 (3,865 answers in 01:11:51): 1,050 answers ×
  1.12 × 1.25 ≈ 25 min. Expect ≈ 0.5 GPU-h each, ≈ 1.5 GPU-h in all.
- **Arm W seed 43 — job 205957**, 624 steps = 40,000 rows = 1 epoch, `--time 18:30:00`.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797. `--time 3:00:00` against 2:00:19 measured.
- **Arm R seed 43 — job 205959**, 499 steps = 31,936 rows = 1 epoch, `--time 26:30:00`. **Its two-set gate-C read
  is still not submitted** — this wake's 3 submissions went to the REQUEST. It costs nothing to wait: 205959 does
  not end for another 12–20 h, so a read chained on it would only sit `PENDING (Dependency)`.
- **Arm B's finetunes and arm S** — still behind the owner. Nothing of them runs and nothing may start.

## The REQUEST of 2026-12-25 18:44 — what was done with it
- Text: apply my own recommendation on BLOCKED question 1 ("read the existing baseline `ft_Tfull`, both seeds, and
  the uncompressed decoder on the 600-question held-out set and its 450-question style twin, **before any arm-B
  training**"), exactly and nothing wider; record it; remove that section.
- Checked against the three refusal conditions before acting: it weakens no judge, guard or hard rule (it only
  READS, with the frozen eval and judge); it is undoable (its only effect is three new result files); it costs
  ≈ 1.5 GPU-h, under `CAMP_AUTO_ACCEPT_GPU_H=5`. So it was executed.
- Executed: jobs 205960 / 205961 / 205962 above. BLOCKED.md question 1 removed; the budget question is now its
  question 1 and stays open. `REQUEST` deleted. `GATE` left in place — the tick removes it after a successful wake
  (`campaign.lib.sh:2671`), the wake does not.
- Checked before launching, so the three submissions were not spent on a crash: the new sets carry the SAME eight
  features with the same dtypes as `eval_data/mm_docqa_1500_1m` (`train/dataset_info.json` of each), and
  `eval_mm_docqa.py:665` only does `load_from_disk(path)["train"]`; `MODE=base` cannot trip the decoder prompt
  limit because `gen_base` never uses `decoder_max_length` (`scripts/eval_mm_docqa.py:531-563`) — the recorded
  uncompressed ceiling (job 195855, documents .824) ran these same settings. Both are new known_issues rows.
- What the read will say, and the pre-written rule it meets (CAMPAIGN.md, gate A/B bullet): the 600-question set
  **decides only if uncompressed − T-full ≥ +10 pt at BOTH seeds**. If it is there, arm B is worth its 34 GPU-h and
  I launch it on the owner's word. If it is not, the set cannot detect a +3 pt training gain either, **arm B is not
  trained** and part (b) closes for 1.5 GPU-h instead of 34.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205960 | B precondition, T-full s42 | RUNNING `gpu-be` homer-010 | just submitted | 600 + 450 questions | `--time 1:00:00`, MNT=512 PX=1003520, writes `expQ/firstshot/ft_Tfull_s42/eval/` |
| 205961 | B precondition, T-full s43 | RUNNING `gpu-be` homer-010 | just submitted | 600 + 450 questions | same, writes `expQ/firstshot/ft_Tfull_s43/eval/` |
| 205962 | B precondition, uncompressed | RUNNING `gpu-be` homer-010 | just submitted | 600 + 450 questions | `MODE=base`; writes `expQ/base_qwen35_4b/eval/` whatever checkpoint is passed (known_issues) |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | ~55 min | 624 steps = 40,000 rows = 1 epoch | `--time 18:30:00` from arm W's own slowest block, 82.6 s/step |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | chained `afterok:205957`, `--time 3:00:00`, `-p gpu-be -x homer-[005-009]` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | ~54 min | 499 steps = 31,936 rows = 1 epoch | `--time 26:30:00` from arm R's own slowest regime, 148 s/step |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 of 40,000 rows | 13.8 GPU-h, model at `expQ/textarm/ft_W_s42/model` |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps, completing 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h; model at `expQ/textarm/ft_R_s42/model` |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h, gate A table 2b |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h, gate C table 2a |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; relaunch 1 of the 2 allowed is spent |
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
| 204811 / 204723 / 204733 / 204734 / 204721 | G0 prep cells | ended, verdicts recorded | — | — | gate 0 table 1 |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents
  and held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
  They are also the precedent this wake followed: launched under THIS label, they wrote their new result files
  into `expQ/firstshot/ft_Tfull_s4x/eval/` — adding a file to a stood-down campaign's model dir, never editing one.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the
  arm-B trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its
  own label with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED IN FULL, PASS**, 1.2 GPU-h of 1.5 |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42 read: the ROWS carry it** (+8.5 vs +1.1 on multi-hop text). Seed 43 training (205959); its read is the next wake's first launch |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 training (205957) with its read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **precondition read RUNNING** (205960/205961/205962). The finetunes still need the owner; `data/textarm_pagetype_ft_4k_teacher` is not built yet |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes; proposed for dropping in BLOCKED.md question 1 |

## Health evidence this wake (numbers, not adjectives)
- No new result file landed this wake, so no new health read. The three precondition jobs were RUNNING 1:15–1:49
  after submission, all on homer-010, none dead at model load.
- Launch arithmetic, from measurement, not a guess: job 204646 judged **3,865 answers in 01:11:51** = 1.12 s per
  answer including judging, on the same four-image-per-question regime; 1,050 answers × 1.12 × 1.25 ≈ 25 min, so
  `--time 1:00:00` carries two model loads and the judge on top. Base mode is cheaper, not dearer: job 195855 did
  4,500 answers in 00:57:53 = 0.77 s per answer.
- Capacity at launch: 46 GPUs free across `gpu` / `gpu-be`; disk 964 G free (floor 200 G). Trainings in flight 2 of
  `CAMP_MAX_TRAIN=2` — the three reads are on `gpu-be` and do not count.
- **Spend: about 41 GPU-h of 120 done, about 36.5 more running.** Done: baseline reads 2.4, gate 0 1.2, teacher
  labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the two seed-42 reads 3.0, two smokes 1.1. Running: arm R
  seed 43 ≈ 18, arm W seed 43 ≈ 14, arm W's seed-43 read ≈ 2, the precondition read ≈ 1.5. **Projection ≈ 139 if
  arms B and S both run, against the 120 budgeted** — BLOCKED.md question 1, with "drop arm S" recommended.
- Cells: 26 launched of CAMP_MAX_CELLS=30. Submissions this wake: 3 of 3, all on the REQUEST.

## Alerts handled this wake
- No ALERT. `GATE` present but empty (the marker the auto-accept writes beside a REQUEST); left for the tick.
- The wake-7 verifier (`VERIFY.md`, 2026-12-25_1814) found **0 unsupported** of 10 claims: 6 supported, 4
  provisional, and every number re-derived from the paired files. Its downgrades are scope, not substance, and are
  carried into this STATE.md as written: gate 0 is closed for arms R and W but **not for arm B** (no 20-step smoke,
  no teacher labels); gates A and C stand at ONE seed; arm W carries the second, listed difference of the 4.9%
  re-worded shared labels; arm R vs the default finetune also differs in optimizer steps (32,000 rows / 499 steps
  against 28,000 / 437) **where `docs/textarm_results.md` table 3 misprints 499 for the default finetune — to fix in
  the next rewrite of that file**; the step-rate claim is now marked `provisional`.

## Law changes this wake
- None. No rule tightened, none relaxed.

## Deliverable
- `docs/textarm_results.md` not rewritten this wake: no gate decided and no new number landed. Two items are
  queued for its next rewrite (when gate A or gate C closes at seed 43): the table-3 misprint the verifier found
  (the default finetune runs 437 steps, not 499), and a new table 2d for arm B's precondition read.
- `display_textarm.html` still shows the 23 runs of wake 7; it is refreshed when an arm decides.

## Blockers / needs the owner
- **`campaign_textarm/BLOCKED.md`, one question left:** the 120 GPU-h budget is projected to ≈ 139.
  Recommended: keep 120 and **drop arm S** (28 GPU-h), which answers all three of the owner's questions and parks
  only the follow-up. (The arm-B question was answered by the standing rule at 18:44 and is executed; the section
  is removed.)
- Hand-offs: **`e84bf8`** (a one-line guard so `scripts/relabel_mm_teacher.py` does not die on a set it labelled
  itself) stays open and is not blocking today — `label_check.sbatch` already branches around it. It becomes
  blocking only if arm B is approved, since arm B needs `data/textarm_pagetype_ft_4k_teacher` built by that script.
- Nothing new posted to the siblings: no new settled claim this wake (the gate-C and gate-A seed-42 lines went out
  as news `n696466`).
- expmon gripe this wake: `+1` on `551e2846` — `.expmon/runs.jsonl` stores `args=null` / `cmd=null` even for runs
  launched by `expmon launch`, so recovering which MODEL a finished base-mode read used meant grepping four other
  campaigns' tick logs.

## What the next wake does, in order
1. **Read the three precondition files and decide the arm-B precondition** (CPU, 0 GPU-h): health first (every row
   judged, `judge_unparseable` 0, 0 `exceeds` in the LOG), then `scripts/paired_judge.py` with the T-full file
   FIRST and the uncompressed second on each set, flipping the sign (known_issues: it prints A − B). The law's bar:
   **uncompressed − T-full ≥ +10 pt on the 600-question set at BOTH seeds**, and the annotation twin reported
   beside. Tee the output into `expQ/textarm/gate_b/precondition.txt` and quote it in STATE.md, so the verifier can
   re-derive it (known_issues: a login-node derivation with no saved file comes back "provisional").
   - **≥ +10 pt at both seeds** → write the result into BLOCKED.md / the deliverable and ask the owner for arm B's
     34 GPU-h, with the teacher-label step (hand-off `e84bf8`) named as its first blocker.
   - **below +10 pt at either seed** → **arm B is not trained**; close part (b) on that read, record the verdict,
     and say so in plain words in `docs/textarm_results.md`.
2. **Launch arm R seed 43's two-set gate-C read** — `CML=4096` MRQA then `TOPK=10` HotpotQA, chained
   `afterok:205959`. `--time 1:30:00` (57:20 measured on job 205804).
3. **When job 205958 ends, write gate A at seed 43** and decide gate A: pair arm W s43 against
   `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets (bar ≥ +2 pt with the CI above 0 on MRQA or HotpotQA; cost
   guard documents and photographs ≥ −2 pt or CI not wholly below 0). Health first.
4. **When arm R s43's read ends, write gate C at seed 43** and decide gate C against the pre-written thresholds.
5. **Do not start arm B or arm S** until a REQUEST answers the budget question and, for arm B, the precondition
   read passes.
