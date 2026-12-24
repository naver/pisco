# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 5 — 2026-12-25 01:44 → 02:20. Woken by `expmon check`'s `starved util=0%` line on arm R (job 204810):
a KNOWN symptom, diagnosed last wake and now a known_issues row — the GPU is idle because the cell is bound off
the GPU, and its steps keep advancing (77 → 89 of 499 across the two wakes). Nothing was killed.
The wake's real work: the three checks arm B owed before it could ever train were all launched (one is still
running), and the verifier's two open findings were closed with numbers rather than prose.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 is CLOSED and PASSES for parts (a) and (c)** at 1.2 GPU-h of the 1.5 budgeted. The full table (every
  check with its n, its number, its bar and its job) is the deliverable `docs/textarm_results.md`. Headlines:
  the pairing tool re-derives the recorded **+9.7 pt** (seed 42) / **+9.1 pt** (seed 43) within 0.1 pt, gives
  **+0.000** on a file paired with itself and recovers **+18.3 pt** for the uncompressed decoder over the default
  finetune on documents (n 1,500 pairs each, `expQ/textarm/gate0/instrument.txt`); **41.4%** of the 4,000 text
  training rows are cut at the 256-token limit, so arm R has something to measure (job 204721); the 12,000 new
  text rows read clean through the real training collator (job 204828) and their labels contain the reference
  answer on **79.0%** of 12,000 rows against a bar of 70% (job 204934).
- **NEW this wake — gate 0's three remaining checks on arm B's REAL data, two already back, 0.07 GPU-h in total.**
  - **Labels, the real draw: 86.0% of n=100** sampled rows (bar 70%) — the uncompressed decoder, reading the raw
    pages, reproduces the stored answer (job 204974, `best`, `expQ/textarm/gate0/label_check_pagetype/label_agree.json`).
    It is a floor: several of the 14 misses are wording, not content ("0" for "0 Followers", "12" for "12 soldiers").
    The 200-row trial draw gave 91.0%.
  - **The real collator: 0 failing rows of n=800** (200 sampled rows in each of the four built sets) — 0 rows
    without a target, longest decoder prompt **585** tokens against the 1,024 budget, 0 over, 0 `<MEM>`-consistency
    errors, 319–336 compressed slots per row (job 204973, `best`, `expQ/textarm/gate0/dryrun_pagetype.json`).
  - **Pages against every evaluation set** — job 204972 running (CPU, 0 GPU-h); the bar is 0 confirmed matches.
- **NEW this wake — the law's own gate-0(d) question about arm W's 8,000 NEW text rows is answered exactly, with
  no new job** (`expQ/textarm/gate0/new_rows_bound.txt`). The verifier was right that no file held that number;
  three files pin it to an interval: 9,480 hits of 12,000 (job 204934) minus the shared 4,000's hits, which the
  **95.1% byte-identical labels** (3,803/4,000, job 204916) hold within ±197 of the measured 3,183 (job 204960).
  So the 8,000 new rows contain the reference answer on **76.2% to 81.2%** — **PASS at both ends** of the bar of 70%.
- **NEW this wake — arm B's style-check twin is built and measured**: `data/textarm_pagetype_ft_4k_holdout_annot`
  = **450 of the 600** held-out pages with the page collections' OWN question and answer (job 204963, `best`):
  diagrams 150/150, web pages 150/150, tables 150/150, **app screens 0 of 150** (that collection stores captions,
  not questions — `no_annotation=150`, exactly as the 80-page smoke predicted). The law's style check will
  therefore rest on 450 questions over 3 of the 4 page types; app screens are judged on the generated questions
  alone. This goes to the owner at the arm-B checkpoint.
- **Arm B's real data sets exist** (job 204962): 4,000 training rows, exactly 1,000 per page type; a 600-question
  deciding held-out set; a second, page-disjoint 600-question repeat set; `gold_pages_shared=0`.
- **Arm W's 12,000-row text set CONTAINS the baseline's 4,000** (job 204916): 4,000/4,000 question ids, question
  text identical 4,000/4,000, document list identical 4,000/4,000, labels byte-identical on 3,803/4,000. Arm W
  therefore varies the 8,000 extra rows **plus** a 4.9% label refresh — written into the law's arms table.
  (The earlier reading that those 197 differ "in wording only" is **withdrawn**: it rested on 25 printed examples
  and at least two change content. No gate uses it.)
- **Both smokes passed** — arm R job 204809 (`best`, 0.57 GPU-h, config check 0 unexpected, 20/20 steps,
  0 NaN / 0 OOM / 0 traceback) and arm W job 204935 (`best`, 0.49 GPU-h, loss .520 → .434, held-out loss .650).
- **The baseline every gate reads against** (adopted jobs 204646 / 204647, every row judged, `judge_unparseable` 0,
  0 `exceeds`): text arm minus default finetune, paired per question — documents **+1.7 pt** [−0.1, +3.7] (s42) /
  **+2.2 pt** [+0.5, +3.9] (s43); photographs −1.1 / −0.3; held-out documents (n 365) +4.4 / +2.2; held-out charts
  (n 500) +1.4 / +2.4 (`expQ/textarm/gate0/adopted_reads_paired.txt`).

**Corrected this wake (the verifier's third finding, and it is right)**
- Wake 4 wrote that arm R's slow step rate "tracks the recipe". **Only half of that is backed.** Backed: it does
  NOT track the machine — on homer-008, in the same minutes, arm R runs **133 s/step** and arm W **79**
  (both logs). Not backed: that the image share explains it. That share explains at most **1.25× of the 1.67×**
  between R and W, and arm R has exactly T-full's rows and image share while T-full measured **86 s/step**
  (jobs 200476 / 200697) — **arm R's 1.55× over T-full is unexplained**. Two causes were ruled out this wake at
  0 GPU-h: engine drift (git 08cd209 → a8df25f changes no file under `pisco/`, only other campaigns' scripts) and
  "the 256-token cut makes more chunks" (`chunk_docs` defaults False, `pisco/collator.py:743`, so
  `pisco/mm_collator.py:602-607` truncates — a cut can only remove work). Corrected in CAMPAIGN.md and
  known_issues row 105; not chased further.

**Open, and running**
- **Arm R (part c), seed 42** — job 204810, **step 89 of 499 = 5,696 of 31,936 rows (18% of its one epoch)**,
  133 s/step, loss .586 → .433, 0 NaN / 0 OOM / 0 traceback, config check 5 differences / 0 unexpected. It has
  11.6 h of wall left and needs 15.1 h, so it will TIME OUT near **step 402** and must be relaunched with the
  identical command and `--time 23:00:00` (499 × 133 s × 1.25); `pisco/train.py:249` resumes it from
  checkpoint-400, so the timeout costs ~2 steps of recompute, not 400.
- **Arm W (part a), seed 42** — job 204936, **step 40 of 624 = 2,560 of 40,000 rows**, 79–82 s/step, loss .585,
  0 NaN / 0 OOM / 0 traceback, config check 6 differences / 0 unexpected. 13.0 h of steps left inside 17.7 h of
  wall: it finishes without help.
- **Arm B's page-overlap check** — job 204972 (CPU). Exit code 3 is expected and is NOT a failure: it is the
  accepted health line of the frozen dedup tool (known_issues row 24, owner 2026-12-11); the job was launched
  `--ok-exit 3`.
- **Arm B's finetunes** — behind the owner checkpoint. Nothing of them runs and nothing may start.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204810 | R, seed 42, full | RUNNING homer-008 | 3:31 | 89 of 499 steps = 5,696 of 31,936 rows | 133 s/step; times out near step 402, resumes from checkpoint-400. `starved util=0%` is real but benign (off-GPU bound, steps advancing) |
| 204936 | W, seed 42, full | RUNNING homer-008 | 1:04 | 40 of 624 steps = 2,560 of 40,000 rows | 79–82 s/step → 13.9 h total, 34% of margin inside its wall |
| 204972 | B, pages vs every eval set | RUNNING gpu-be | 5 min | 4,000 + 600 + 600 + 450 rows against 8 eval sets | CPU 0 GPU-h, `--ok-exit 3` (the tool's accepted health line) |
| 204974 | B, gate 0(d) on the real draw | COMPLETED 0:0 | 4 min | 100 sampled rows | **86.0% ≥ 70% — PASS**, 0.07 GPU-h |
| 204973 | B, gate 0(c) on the real sets | COMPLETED 0:0 | 4 min | 800 sampled rows over 4 sets | **0 failing rows — PASS**, 0 GPU-h |
| 204963 | B, style-check twin of the held-out set | COMPLETED 0:0 | 2 min | 450 of 600 questions | app screens yield 0; 3 of 4 page types covered |
| 204962 | B, the real data sets | COMPLETED 0:0 | 50 s | 4,000 + 600 + 600 rows | 1,000 per page type, `gold_pages_shared=0` |
| 204960 | W / gate 0(d) control | COMPLETED 0:0 | seconds | 4,000 rows | 79.6% against arm W's 79.0% |
| 204935 | W, seed 42, 20-step smoke | COMPLETED 0:0 | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0 | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204828 | W / gate 0(c) | COMPLETED 0:0 | 45 s | 200 sampled rows | 0 failures |
| 204826 | W, teacher labels | COMPLETED 0:0 | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0 | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0 | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents
  and held-out charts. Verdicts recorded with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the
  arm-B trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its
  own label with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS**, 1.2 GPU-h of 1.5. Table in `docs/textarm_results.md` |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | training, 18% of its epoch; one resume relaunch owed at its timeout |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh) | gate A vs T-full, same seed | training, 6% of its epoch, inside its wall |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first.** Data built; labels 86.0%, collator clean; only the page-overlap check is still running |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- Arm R 204810: per-step deltas 128, 133, 135 s; loss .5858 → .4333; 0 NaN, 0 `CUDA out of memory`, 0 traceback
  (case-insensitive count over the whole log); `[config_check] 5 difference(s), 0 unexpected -> OK`.
- Arm W 204936: per-step deltas 79, 81, 75, 82, 80 s; `[config_check] 6 difference(s), 0 unexpected -> OK`;
  0 NaN / 0 OOM / 0 traceback.
- No engine drift between the two cells: `git diff 08cd209 a8df25f -- pisco` is empty (checked this wake), so the
  R-vs-W and R-vs-T-full comparisons carry no unlisted code difference.
- Capacity: 22 GPUs free cluster-wide, disk 1.3 T free (floor 200 G).
- **Budget risk, re-derived from 89 measured steps.** Arm R seed 42 will cost **18.4 h of steps + ~0.1 h of
  recompute = 18.5 GPU-h**, against the 12 h the law budgets for each of its two seeds. If seed 43 runs at the
  same rate, arm R costs **37 h instead of 24** and round 1 lands near **76 GPU-h instead of 62**; with round 2 at
  58 the campaign would pass its 120. Nothing is broken yet (spend to date ≈ 10) and seed 43 may land on a machine
  where this recipe runs at the 84–86 s/step both earlier runs of it showed. **This goes to the owner inside the
  arm-B checkpoint**, with the cheapest sound option first, rather than as a separate question.
- **Spend: about 10 GPU-h of 120** — adopted baseline reads 2.4, gate 0 itself 1.2 (two smokes, one crashed check,
  the arm-B label check), teacher labelling 1.53 (inside arm W's own 3 h label allowance), the two finetunes in
  flight ≈ 4.6 so far. Every CPU cell this wake cost 0. Committed and not yet spent: arm R's remaining ≈ 15.0 h,
  arm W's remaining ≈ 12.9 h.

## Alerts handled this wake
- None new. The `starved util=0%` ✗ on arm R is the symptom of known_issues row 107 (real, benign, steps
  advancing); it was diagnosed last wake and nothing about it changed.

## Law changes this wake (one correction, no relaxation)
1. The `--time` bullet in CAMPAIGN.md "Budget and caps" and known_issues row 105 both said the step rate "tracks
   the recipe". **Corrected with the wrong version kept and marked:** what is established is that it does not
   track the machine; what it does track is unknown, and two candidate causes are ruled out with their evidence.
   The operational rule is unchanged and unweakened: `--time` comes from that arm's own full cell.

## Deliverable
`docs/textarm_results.md` rewritten this wake: gate 0's table now carries arm B's real-draw rows (collator 0 of
800, labels 86.0% of 100) and the derived interval for arm W's 8,000 new rows (76.2–81.2%), the gate-B bullet
states the style check covers 450 of 600 questions and no app screens, and the operational note is corrected.

## Blockers / needs the owner
- **Nothing waits on the owner today.** The arm-B checkpoint is owed once gate C's table and arm W's seed-42 table
  exist — both finetunes must finish and be read first. It will carry: the rows are built and checked (1,000 per
  page type; labels 86.0% of 100 against a 70% bar; 0 failing rows of 800 through the real collator;
  `gold_pages_shared=0`; the page-overlap check from job 204972), the style check covers **450 of 600** questions
  and cannot cover app screens, and the **budget projection above**, with the cheapest sound option first.
- Hand-offs: **`e84bf8`** (a one-line guard so `scripts/relabel_mm_teacher.py` does not die on a set it labelled
  itself) stays open and is not blocking: the calling script already branches around it (commit af757d4).
- Posted to the sibling campaigns this wake (`expmon handoff tell`, news `naf4a87`): at
  `compressor_max_length` 256 a document is **truncated, not split into chunks** (`chunk_docs` defaults False),
  which cuts 41.4% of our text finetune rows — campaign `textonly` reads text in 256-token chunks.

## What the next wake does, in order
1. **Relaunch arm R seed 42** the moment job 204810 leaves the queue (TIMEOUT expected near step 402): the
   identical command with `--time 23:00:00`; it resumes from checkpoint-400, it does not restart. Pre-authorised
   (TIMEOUT from a wall-time misestimate, max 2 relaunches per cell).
2. **Record job 204972's verdict** — 0 confirmed page matches against the 8 evaluation sets is the bar; exit 3 is
   the tool's accepted health line, not a failure.
3. When arm W finishes (≈ 13 h), launch its two-seed-42 text read and the cost-guard read, then start seed 43 of
   whichever arm the law lets run next, inside `CAMP_MAX_TRAIN=2`.
