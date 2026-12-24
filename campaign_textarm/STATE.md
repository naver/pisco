# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 — 2026-12-24 22:14 → 22:35. Woken by an ALERT. The ALERT's crontab line is a false alarm (see
"Alerts handled"); the verifier's three findings are fixed below. Arm R's seed-42 smoke is at step 18 of 20
and the full run is chained behind it; arm W's 12,000 text rows are built and the three-job chain that
prepares them for training is submitted.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 (a), the instrument, PASSES on four checks, 0 GPU-h** (`expQ/textarm/gate0/instrument.txt`,
  commit 08cd209, verifier-confirmed): the paired judge re-derives the text arm minus the default finetune
  on HotpotQA (10 paragraphs) at **+9.7 pt** [+7.6, +11.7] (seed 42) and **+9.1 pt** [+6.9, +11.2]
  (seed 43), both exactly the recorded values; a file paired with itself gives **+0.000** on 1,500 pairs;
  the blocking known positive — the uncompressed decoder minus the default finetune on documents — comes
  back at **+18.3 pt** [+15.9, +20.5] p .000 (bar ≥ +10 pt). The campaign may decide things.
- **Gate 0 (b): the training text cut is live, so arm R is NOT dropped** — **1,655 of the 4,000 text rows
  (41.4%)** have their passage cut at 256 compressor tokens, losing 32.6% of their words; at 1,024 exactly
  one row is cut (job 204721, `expQ/textarm/cpu_204721.out`, EXIT CODE 0). Per source: SearchQA 99.0%,
  TriviaQA 98.2%, NewsQA 97.2%, SQuAD 19.8%, NaturalQuestions 14.2%, HotpotQA bridge 17.9% / comparison
  13.0%. Posted to the sibling campaigns as news `n5a3a24`.
- **Arm W's 12,000-row text set is BUILT and healthy** (job 204811, verdict `best`, CPU, 0 GPU-h,
  `expQ/textarm/cpu_204811.out` EXIT CODE 0): 12,000 rows = 6,000 HotpotQA (4,888 bridge / 1,112
  comparison) + 1,200 each of SQuAD, NaturalQuestions, TriviaQA-web, SearchQA, NewsQA; 35 HotpotQA rows
  dropped as malformed, 172 MRQA rows over the 1,000-token cut; document tokens per row p10 157 / p50 471 /
  p90 884 / max 1,067. **Text duplicate check against the evaluation sets: 0 rows.** The builder blocks the
  questions of `text_hotpotqa_1500`, `text_mrqa_ood_1500`, `longdoc_text_1500`, `mm_docqa_1500_1m` and
  `mm_naturalqa_1500` (`build_text_ft.py:37-41`) and its REPORT shows no `hotpot_in_eval` and no
  `mrqa_skip` counter at all, i.e. zero hits. This is hard rule 8's text-side duplicate check.
- **The baseline of gates A and C on documents, photographs and the two held-out sets is read and healthy**
  (adopted jobs 204646 / 204647, 1.2 GPU-h each, every row judged, `judge_unparseable` 0, 0 `exceeds`):
  text arm minus default finetune, paired, judge, cap 512 — documents **+1.7 pt** [−0.1, +3.7] (s42) /
  **+2.2 pt** [+0.5, +3.9] (s43); photographs −1.1 / −0.3 pt; held-out documents (n 365) +4.4 / +2.2 pt;
  held-out charts (n 500) +1.4 / +2.4 pt. *Correction of wake 1's wording:* these two reads do NOT cover the
  two text sets that actually decide gates A and C — those numbers come from
  `expQ/textarm/gate0/adopted_reads_paired.txt` and the recorded T-full text reads, not from 204646/204647.

**Provisional — not yet backed at the size the law asks**
- `provisional:` **gate 0 (c) and (d) are a working plumbing check, not a finished audit.** What is real:
  the builders run, the real finetune collator reads their rows with **0 rows without a target, 0 decoder
  prompts over 1,024 tokens** (longest 570 page-type / 227 text), **0 slot-count errors**, and
  `gold_pages_shared=0`; the uncompressed decoder's answer contains the stored answer on **91.0% of 100**
  page-type rows (bar ≥ 70%, job 204734). What is missing: (1) the dry run sampled **40** rows where the law
  asks **200** (job 204723) — now running at 200 on arm W's text set (job 204828); (2) the page-type
  evidence comes from a **200-row trial build** (80 + 80 held out, job 204780), not the 4,000-row set arm B
  would train on, which **does not exist**; (3) `scripts/dedup/page_hash.py` has **not** been run on any
  page-type page against the evaluation sets; (4) an earlier label check read **67.5% on 40 rows** (job
  204724) — it failed by design, because that build gave each question three distractor pages of the SAME
  page type, so the uncompressed decoder answered from the wrong page; commit 08cd209 switched the
  distractors to the other types and the rebuilt set passed at the full n 100. All four items belong to arm
  B, which is behind the owner checkpoint; none of them blocks arm R or arm W.
- `provisional:` **arm W's rows should CONTAIN the baseline's 4,000** (law line 31). Reading
  `build_text_ft.py:44-80`, the acceptance of a HotpotQA item and of an MRQA row depends on nothing random,
  and the shuffled index `rng.sample(range(len(hp)), len(hp))` is the same permutation at `--seed 0`, so the
  first 2,000 accepted HotpotQA items and the first 400 of each MRQA subset should be identical in both
  draws. **This is a reading of the code, not a measurement** — the measurement is hand-off `a1438e`, still
  open, and the law requires it before arm W launches.

**Open, and running**
- **Arm R (part c: rows or cut?), seed 42** — the 20-step smoke (job 204809) is at step 18 of 20 on
  homer-012, 86 s/step, training loss .5431 at step 10, grad norm .2041, no NaN, no OOM, config check 6
  differences / **0 unexpected**. The full 499-step run (job 204810) is held behind it on `afterok`,
  `--time` 15:00:00 from T-full's measured 11.9 h.
- **Arm W (part a: do more text rows buy more?)** — teacher answers for the 12,000 rows are running (job
  204826, homer-007, `--time` 2:15:00 from 1,902 s measured on 4,000 rows in job 196440). Chained behind it
  on `afterok`: the 70% label-quality check at n 100 (job 204827, gate 0(d) as tightened at wake 1) and the
  200-row collator dry run (job 204828, gate 0(c) at the size the law asks).
- **Arm B (part b: the missing page types)** — behind the owner checkpoint. Its second,
  annotation-question version of the held-out test set is not on disk;
  `scripts/textarm/build_pagetype_annot.py` now exists in the working tree (written 22:11 by the pisco chat
  against hand-off `d264d6`), but the hand-off is still open and no build has run.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204809 | R, seed 42, 20-step smoke | RUNNING homer-012 | 32 min | 18 of 20 steps = 1,152 of 1,280 rows | 86 s/step; loss .5431 at step 10, grad norm .2041, 0 NaN, config check 0 unexpected |
| 204810 | R, seed 42, full | PENDING (Dependency) | — | 499 steps = 31,936 rows = 1 epoch | released by `afterok:204809`; `--time` 15:00:00 = 499 × 86 s × 1.25 |
| 204826 | W, teacher answers (GPU) | RUNNING homer-007 | 3 min | 12,000 rows | `relabel_text.sbatch data/textarm_text_ft_12k data/textarm_text_ft_12k_teacher`; ≈ 1.6 h expected |
| 204827 | W / gate 0(d), label check | PENDING (Dependency) | — | 100 rows | `afterok:204826`; PASS = stored answer contained in ≥ 70% of the uncompressed decoder's answers |
| 204828 | W / gate 0(c), collator dry run | PENDING (Dependency) | — | 200 rows | `afterok:204826`; 0 rows without a target, 0 prompts > 1,024 tokens, 0 slot-count errors |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seed 42 / 43 on documents, photographs, held-out
  documents and held-out charts, launched under this label by the pisco chat. COMPLETED 0:0, 1:11:51 /
  1:12:26 on homer-006. Verdicts recorded `best` with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780** — the gate-0 prep cells, run by the pisco chat under its own
  label, outputs under `expQ/textarm/`. Adopted as gate-0 evidence. They do not appear in
  `expmon grid textarm`; read `expQ/textarm/*.out` before launching anything (known_issues row).

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0 (a) stops the campaign on failure | (a) and (b) **PASSED**; (c)/(d) partial for arm B only, 0 GPU-h of the 1.5 |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | seed 42 smoke ending, full run chained; read both text sets when it ends |
| W — text rows 4,000 → 12,000 (part a) | the text rows | gate A vs T-full, same seed | rows built; teacher answers + label check + dry run chained; then the smoke, and the containment number (hand-off `a1438e`) before the full cell |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first**; the real set is not built and the annotation version does not exist |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- Arm R smoke 204809: 86 s/step over 18 steps, loss .5431 at step 10 (grad norm .2041, lr 1.158e-05),
  0 NaN, 0 OOM, 0 traceback, `[config_check] 6 difference(s), 0 unexpected -> OK` (the 6th is the smoke's
  own `max_steps: '<absent>' -> 20`; the CPU config cell of the same arm, job 204718, printed 5).
- Arm W row build 204811: EXIT CODE 0, `HEALTH OK`, 12,000 rows, per-source counts as listed above.
- Capacity at launch: `gpucap land a100 1` → yes, 7 free nodes; per-user `gpu` cap 8, 6 in use, 2 free.
  Disk 1.4 T free (floor 200 G).
- Spend: **2.4 GPU-h** (the two adopted reads) + **≈ 0.5** (arm R smoke so far) ≈ **2.9 GPU-h of 120**.
  Committed but not yet spent: up to 15 h (arm R full, job 204810) and up to 2.25 h (teacher answers, job
  204826); gate 0's CPU work costs 0.

## Alerts handled this wake
- **"crontab has no 'campaign tick' line — the loop is not armed" is a FALSE ALARM.** The same tick's sensor
  line reads `cron=14`, and `campaign_textarm/ticks/` holds `2026-12-24_2144.log` and `2026-12-24_2214.log`,
  30 minutes apart, exactly as `CAMP_EVERY=30` asks — the loop ticked twice while the ALERT claimed it was
  not armed. **The wake cannot check the crontab itself:** the wake hook refused `crontab -l` under hard
  rule 3 ("a wake never edits or reads the crontab"). This is a known watchdog defect open since
  2026-09-23; logged as a +1 of gripe `b704deca` (entry `936b91a2`) with the suggestion that the watchdog
  compare its own `crontab -l` result with the sensor's `cron=` count before alerting. One known_issues row
  added. ALERT deleted. **Nothing for the owner here.**
- **The verifier's three findings (VERIFY.md 2026-12-24_2144) are all addressed above:** gate 0(c)/(d) is
  downgraded to `provisional:` with its four missing elements named and the 67.5% check reported beside the
  91.0% one; the "baseline of every gate" claim is corrected to the four sets those two jobs actually read;
  arm W's row build is recorded as finished, with its verdict in the grid.

## Law changes this wake
None. (Wake 1's three tightenings stand: the 70% label check on arm W's new text rows; two separate
candidate sets if both W and B pass; the written prediction marked half wrong.)

## Blockers / needs the owner
- **Nothing waits on the owner today.** The owner checkpoint before arm B is still owed, and is due together
  with gate C's table and arm W's seed-42 table — neither exists before those arms are read.
- Two hand-offs are open with the pisco chats (they own `scripts/textarm/`; this campaign may not write
  code, `CAMP_PATCH_LINES=0`): **`a1438e`** the containment report for arm W's rows (the law requires it
  before arm W's full cell launches), **`d264d6`** the annotation-question version of the held-out
  page-type test set (needed before arm B is trained; the builder file appeared in the tree at 22:11 but
  the hand-off is not closed and nothing has been built).
