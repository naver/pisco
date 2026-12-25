# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 9 — 2026-12-25 19:45 → 20:10. Woken because the wait I wrote ended: the three arm-B precondition reads
(jobs 205960 / 205961 / 205962) left the queue. **They PASS, with a wide margin** — arm B's deciding set can
measure what arm B is meant to move. The campaign's two seed-43 finetunes keep running, arm R's seed-43 read is
now chained behind its cell, and the owner has two questions (budget; arm B's 2-hour preparation).

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS, ON BOTH VERSIONS OF THE SET** — so arm B is worth training if
  the budget allows it. Paired per question, Qwen3-8B rubric judge, cap 512, PX 1003520, TOPK 4, uncompressed
  decoder minus the text arm `ft_Tfull`:
  - the **600-question** held-out page-type set (tables / web pages / app screens / diagrams, 150 each),
    `data/textarm_pagetype_ft_4k_holdout`: **.9167 vs .6917 = +22.5 pt** [+18.8, +26.3] p .000 at seed 42 and
    **.9167 vs .6617 = +25.5 pt** [+21.8, +29.3] p .000 at seed 43.
  - the **450-question** style check (the same pages, the collections' OWN annotations),
    `…_holdout_annot`: **.7822 vs .6356 = +14.7 pt** [+10.2, +18.9] at seed 42 and **.7822 vs .6378 = +14.4 pt**
    [+10.2, +18.7] at seed 43.
  - Law's bar: ≥ +10 pt at both seeds. Met with 4 to 15 pt of margin, on both versions, so the headroom is not an
    artefact of the question generator's style.
  - **Where the headroom is** (generated questions, uncompressed − text arm, s42 / s43): tables **+45.3 / +55.8**
    (HiTab n 86), **+48.5 / +45.5** (FinQA n 33), **+45.2 / +41.9** (TAT-QA n 31); web pages +23.3 / +25.3
    (n 150); diagrams +19.3 / +20.7 (n 150); **app screens only +1.3 / +5.3** (n 150) — the compressed model
    already reads .940 / .900 there, so those 150 questions can contribute almost nothing and gate B's +3 pt bar
    effectively rests on tables, web pages and diagrams.
  - Jobs 205960 / 205961 / 205962, **1.07 GPU-h** of the 1.5 the recommendation asked for; every number
    re-derivable from `expQ/textarm/gate_b/precondition.txt`; the tables are `docs/textarm_results.md` 2d.
  - Health of all three: 600/600 and 450/450 rows judged each, `judge_unparseable` 0, 0 `exceeds` in any log,
    0 of 3,150 answers over 1,200 characters (longest 987).

- **GATE 0 CLOSED FOR ARMS R AND W AND PASSES**, 1.2 GPU-h of the 1.5 budgeted. The whole table (check, n, number,
  bar, job) is `docs/textarm_results.md` table 1. Its four load-bearing numbers: the pairing tool re-derives
  **+9.7 pt** (s42) / **+9.1 pt** (s43), gives **+0.000** on a self-pair and recovers **+18.3 pt** uncompressed −
  default finetune on documents (n 1,500 each, `expQ/textarm/gate0/instrument.txt` lines 7 / 15 / 23 / 32);
  **41.4%** of the 4,000 text training rows are cut at the 256-token limit (1,655 of 4,000, job 204721); arm W's
  rows are labelled **79.0%** of 12,000 against a 70% bar (job 204934), the 8,000 NEW rows alone bounded to
  **76.2–81.2%**; arm B's four new sets give **0 images confirmed by pixels** against all 8 evaluation sets, 32 set
  pairs (job 204972). **Not closed for arm B:** its teacher labels and its 20-step smoke are not run (BLOCKED.md 3).

- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** On multi-hop
  text questions at 10 paragraphs, paired n 1,500, Qwen3-8B rubric judge, cap 512: **the 4,000 text rows alone**
  (arm R − default finetune, both at the 256-token cut) = **.6633 vs .5780 = +8.5 pt** [+6.5, +10.6] McNemar
  p .000, 187 won / 59 lost; **the chunk limit alone** (T-full − arm R, both with the rows) = **.6753 vs .6633 =
  +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. The two sum to the recorded **+9.7 pt**. The law's pre-written bar for
  "the rows carry it" — rows ≥ +6 pt with the CI above 0 AND limit inside ±2 pt — is met at this seed. On the
  out-of-domain text set the whole effect is only +2.3 pt and splits +1.4 (rows) / +0.9 (limit), neither
  attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43 (job 205959) must replicate.**
  **Second difference, now written into the deliverable:** arm R trains 499 optimizer steps against the default
  finetune's 437 (32,000 rows vs 28,000 at the same batch), so this pair cannot separate "4,000 text rows" from
  "4,000 more rows of any kind" — that is arm S's job, and arm S is the arm proposed for dropping.

- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89 (bar ≥ +2 pt with the
  CI above 0, on either text set). Out-of-domain text +1.1 pt [−0.7, +2.9] p .252. **Cost guard holds:** documents
  −1.4 pt [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8]. Against the DEFAULT finetune arm W is **+12.9 pt**
  [+10.6, +15.3] on multi-hop text, **+3.4 pt** [+1.4, +5.3] out-of-domain, flat on documents (+0.3) and
  photographs (−0.8). All of it is in bridge questions (+4.2 pt, n 1,197); comparison −0.3 pt (n 303). Job 205797,
  `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (job 205957) running.** Watch item, deciding nothing by
  law: held-out documents −3.8 pt [−8.2, +0.3] (n 365), the table's largest negative.

- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (job 204936) COMPLETED 0:0 13:50:11 =
  13.8 GPU-h, 624/624 steps = 39,936 of 40,000 rows, 0 NaN / 0 OOM / 0 traceback, config check
  `6 difference(s), 0 unexpected -> OK`, last-10 training loss mean **.354** beside T-full s42's .3673 (health
  only), held-out eval loss .5199 Rouge-L .7417. Arm R (jobs 204810 + 205796) 499/499 steps = 31,936 rows at
  **18.3 GPU-h**, config check `5 difference(s), 0 unexpected -> OK`, last-10 loss mean **.380**, held-out eval
  loss .5281 Rouge-L .7830.

- **Hand-off `e84bf8` does NOT block arm B** (wake 8 said it did — checked on disk this wake and corrected):
  `scripts/relabel_mm_teacher.py:113` only fails on a source that ALREADY carries a `gold_label` column, and
  `data/textarm_pagetype_ft_4k` has none (its features are answers, doc_images, docs, gold_positions,
  mistral_label, query, query_id, source). `label_check.sbatch label` may run on it the moment arm B is approved.
  New known_issues row.

- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls this an operational
  inference from single uncontrolled cells, and the deliverable says the cause is unproven): arm R's seed-42 cell
  ran 120–148 s/step over steps 21–320 and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell
  held **76.9–82.6 s/step across all 29 of its twenty-step blocks**. That is why `--time` is now sized from the
  slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm W seed 43 — job 205957**, 624 steps = 40,000 rows = 1 epoch, `--time 18:30:00`, started 18:20.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797, `--time 3:00:00`.
- **Arm R seed 43 — job 205959**, 499 steps = 31,936 rows = 1 epoch, `--time 26:30:00`, started 18:20.
- **Arm R seed 43's gate-C read — job 205969, submitted this wake**, chained `afterok:205959`: `CML=4096` MRQA
  then `TOPK=10` HotpotQA, `-p gpu-be -x homer-[005-009]`, `--time 1:30:00` against 57:20 measured on its
  seed-42 twin (job 205804). It mirrors 205804 token for token; only the model path differs (`ft_R_s43`).
- **Arm B's finetunes, its labels and its smoke, and arm S** — behind the owner (BLOCKED.md). Nothing runs.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | submitted this wake, `afterok:205959`, `--time 1:30:00` |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | 1 h 36 | 624 steps = 40,000 rows = 1 epoch | `--time 18:30:00` from arm W's own slowest block, 82.6 s/step |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | `afterok:205957`, `--time 3:00:00` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 1 h 35 | 499 steps = 31,936 rows = 1 epoch | `--time 26:30:00` from arm R's own slowest regime, 148 s/step |
| 205960 | B precondition, T-full s42 | COMPLETED 0:0, `best` | 00:23:45 | 600 + 450 questions | 0.40 GPU-h; .6917 / .6356 |
| 205961 | B precondition, T-full s43 | COMPLETED 0:0, `best` | 00:23:30 | 600 + 450 questions | 0.39 GPU-h; .6617 / .6378 |
| 205962 | B precondition, uncompressed | COMPLETED 0:0, `best` | 00:16:41 | 600 + 450 questions | 0.28 GPU-h; .9167 / .7822 — the precondition PASSES |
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
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **PASS for arms R and W** (1.2 GPU-h of 1.5); arm B's labels + smoke still owed |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42 read: the ROWS carry it** (+8.5 vs +1.1 on multi-hop text). Seed 43 training (205959), its read chained (205969) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 training (205957), read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **precondition PASSES at both seeds on both versions** (+22.5 / +25.5 pt, +14.7 / +14.4 pt). Training waits on the owner |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes; recommended for dropping so arm B fits inside 120 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- The three precondition reads: all COMPLETED 0:0, 00:16:41 to 00:23:45 on homer-010, every row judged
  (600/600 and 450/450 each), `judge_unparseable` 0, `exceeds` count 0 in all three logs, 0 of 3,150 answers over
  1,200 characters (longest 987), mean answer length 12 / 30 / 13 / 29 / 49 characters by file. Judge model and
  prompt identical across all six files (`scripts/judge_mm_docqa.py` md5 02bc8748), so every pair is like for
  like.
- Launch arithmetic for job 205969, from measurement: its seed-42 twin (job 205804) ran the same two sets in
  00:58:10 under `--time 1:30:00`; the same number is asked again.
- Capacity at launch: 40 GPUs free across `gpu` / `gpu-be`; disk 964 G free (floor 200 G). Trainings in flight 2
  of `CAMP_MAX_TRAIN=2` — the chained reads are on `gpu-be` and do not count.
- **Spend: about 42.4 GPU-h of 120 done, about 35 more running.** Done: baseline reads 2.4, gate 0 1.2, teacher
  labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the two seed-42 reads 3.0, two smokes 1.1, the
  precondition read 1.1. Running: arm R seed 43 ≈ 18, arm W seed 43 ≈ 14, arm W's seed-43 read ≈ 2, arm R's
  seed-43 read ≈ 1. **Projection ≈ 110 with arm B and without arm S, ≈ 138 with both.**
- Cells: 27 launched of CAMP_MAX_CELLS=30. Submissions this wake: 1 of 3.

## Alerts handled this wake
- No ALERT, no GATE, no REQUEST. The wait I wrote (`wake-when job:205960,205961,205962 max 3h`) ended on the jobs.
- The wake-8 verifier (`VERIFY.md`) found **0 unsupported** of 11 claims (7 supported, 4 provisional). Both items
  it queued for the deliverable are now done: table 3's misprint is corrected (the default finetune runs **437**
  steps, not 499) and arm R's extra 62 optimizer steps are written into table 2a as a listed second difference.

## Law changes this wake
- None. No rule tightened, none relaxed. One known_issues row added (hand-off `e84bf8` does not block arm B).

## Deliverable
- `docs/textarm_results.md` rewritten: new **table 2d** (arm B's precondition, both versions, per page type),
  table 3's step-count misprint fixed, arm R's second difference written into table 2a's reading, spend refreshed.
- `display_textarm.html` refreshed, 27 runs.
- News `n3cce77` posted to the sibling campaigns: compression costs 22–26 pt on these page types, tables worst
  (+45 to +56 pt), app screens saturated.

## Blockers / needs the owner
- **`campaign_textarm/BLOCKED.md`, two questions.** (2) the 120 GPU-h budget, now projected at ≈ 138 with arms B
  and S or ≈ 110 with arm B alone — recommendation: keep 120, run arm B, **drop arm S**; and confirm or change
  gate B's +3 pt bar. (3) arm B's ≈ 2 GPU-h preparation (teacher labels + 20-step smoke), recommended now so its
  training can start the hour the budget question is answered — under `CAMP_AUTO_ACCEPT_GPU_H=5`, undoable,
  weakens nothing.
- Hand-offs: **`e84bf8`** stays open but is **not** blocking anything here (see Settled).

## What the next wake does, in order
1. **If a REQUEST arrives for BLOCKED question 3**, launch arm B's teacher labels
   (`scripts/textarm/label_check.sbatch label data/textarm_pagetype_ft_4k data/textarm_pagetype_ft_4k_teacher`,
   ≈ 4,000 × 1.1 s, `--time 2:30:00`) and then the 20-step smoke `scripts/textarm/ft_ta.sbatch B 42` — labels
   first, the smoke chained `afterok` on them.
2. **When job 205958 ends, decide gate A at seed 43**: health first (every row judged, `judge_unparseable` 0, 0
   `exceeds` in the LOG), then pair arm W s43 against `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets — bar
   ≥ +2 pt with the CI above 0 on MRQA or HotpotQA, cost guard documents and photographs ≥ −2 pt or CI not wholly
   below 0. Tee into `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`.
3. **When job 205969 ends, decide gate C at seed 43** against the pre-written thresholds (rows ≥ +6 pt with the CI
   above 0 AND limit inside ±2 pt). Tee into `expQ/textarm/gate_c/armR_s43_pairings.txt`.
4. Rewrite `docs/textarm_results.md` whole when either gate closes, refresh `expmon display`, post the settled
   number to the siblings with `expmon handoff tell`.
5. **Do not start arm B's finetunes or arm S** until a REQUEST answers BLOCKED question 2.

**NEXT written this wake:** `wake-when job:205958 max 22h` + `full` — the wait is on arm W's seed-43 gate-A read
(chained behind job 205957, which started 18:20 with `--time 18:30:00`, so the pair lands inside 22 h even in the
worst case; its seed-42 twin took 13:50 + 2:00). Arm R's
seed-43 read (205969) is deliberately NOT in the wait: its cell may use all of its 26:30:00, and gate A should
not sit behind gate C. An owner REQUEST on either BLOCKED question wakes this loop before then.

**Note hygiene:** three junk ledger entries dated 2026-12-25 19:55 (`saw: x`, a line of `x`s, `probe`) came from
probing `expmon note`'s word guard with real calls instead of `--dry-run`. They are flagged in the following
real entry; `expmon note` has no retract, which is now gripe `gap`.
