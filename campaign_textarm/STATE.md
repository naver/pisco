# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 — 2026-12-25 00:14 → 00:45. Woken by a finished wait (`job:204827,204828`), a failure and a done hand-off.
The failure is diagnosed and re-done at zero GPU cost; gate 0 is now **complete for parts (a) and (c)**; arm W's
chain (label gate → smoke → full cell) is submitted; the verifier's one unsupported claim is corrected below.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 (a), the instrument, PASSES on four checks, 0 GPU-h** (`expQ/textarm/gate0/instrument.txt`, verifier-
  confirmed): the text arm minus the default finetune on multi-hop text questions comes back at **+9.7 pt**
  [+7.6, +11.7] (seed 42) and **+9.1 pt** [+6.9, +11.2] (seed 43), n 1,500 pairs each, both exactly the recorded
  values; a file paired with itself gives **+0.000**; the blocking known positive, uncompressed decoder minus
  default finetune on documents, comes back at **+18.3 pt** [+15.9, +20.5] p .000 (bar ≥ +10). This campaign can
  decide things.
- **Gate 0 (b): the training text cut is live, so arm R is NOT dropped** — **1,655 of the 4,000 text rows (41.4%)**
  have their document cut at 256 compressor tokens, losing 32.6% of their words; at 1,024 exactly one row is cut
  (job 204721, EXIT CODE 0). Per source: SearchQA 99.0%, TriviaQA 98.2%, NewsQA 97.2%, SQuAD 19.8%,
  NaturalQuestions 14.2%, HotpotQA bridge 17.9% / comparison 13.0%.
- **Arm W's 12,000-row text set is built, labelled and healthy.** Build job 204811 (verdict `best`, 0 GPU-h):
  12,000 rows = 6,000 HotpotQA (4,888 bridge / 1,112 comparison) + 1,200 each of SQuAD, NaturalQuestions,
  TriviaQA-web, SearchQA, NewsQA; 0 rows duplicated from any evaluation set. Teacher labels job 204826 (`best`):
  COMPLETED 0:0 in 1:31:35 = **1.53 GPU-h**, 12,000/12,000 rows answered by the uncompressed decoder from the raw
  documents, merged to `data/textarm_text_ft_12k_teacher`.
- **Gate 0 (c) at the size the law asks PASSES** (job 204828, `best`, 0 GPU-h): 200 sampled rows read through the
  real training collator at text limit 1,024 — **0 rows without a target, longest decoder prompt 311 tokens, 0 over
  1,024, 0 collator errors**, 71.7 `<MEM>` slots per row.
- **Arm W's rows CONTAIN the baseline's 4,000** (law line 31 satisfied; measured, no longer a reading of the code):
  **4,000 of 4,000** question ids present, question text identical on 4,000/4,000, document list identical on
  4,000/4,000, 0 duplicate ids — job **204916** with `expQ/textarm/smoke/contain_chat.json` (run by the pisco chat
  on hand-off `a1438e`, adopted as evidence; it carries no campaign grid row). **One residual difference, now
  written into the law's arms table:** those 4,000 shared rows were re-labelled in the same run, so **3,803 of
  4,000 labels (95.1%) are byte-identical** to T-full's and 4.9% differ in wording only (same teacher model, same
  prompt, greedy). Arm W varies the 8,000 extra rows **plus** that 4.9% wording refresh.
- **Gate 0 (d) PASSES for arm W's text rows, at 120× the n the law asked, 0 GPU-h** (job 204934, `best`): the stored
  training label contains the row's reference answer on **79.0% of all 12,000 rows** (bar ≥ 70%) — SQuAD 89.7%,
  HotpotQA bridge 83.2%, comparison 77.9%, SearchQA 77.4%, TriviaQA-web 75.6%, NaturalQuestions 73.7%, NewsQA
  62.6%. That sits inside the **51–82% band** the finetune's rows already in use show (`expQ/evalcheck/stage_data.json`);
  the exact 4,000-row control is a 2-minute CPU cell still to run. Containment is strict, so 79.0% is a floor:
  of the 12 printed misses, `'six'` vs `'6'` and `'Dangerous album'` vs `'Dangerous'` are normalisation, not bad labels.
- **Arm R's 20-step smoke PASSES** (job 204809, `best`, 0.57 GPU-h): config check 6 differences / **0 unexpected**,
  20/20 steps = 1,280 rows, loss .543 → .558, grad norm .16–.20, 0 NaN, 0 OOM, 0 traceback, 84.3 s/step.
- **The baseline of gates A and C on documents, photographs and the two held-out sets** (adopted jobs 204646 /
  204647, 1.2 GPU-h each, every row judged, `judge_unparseable` 0, 0 `exceeds`): text arm minus default finetune,
  paired — documents **+1.7 pt** [−0.1, +3.7] (s42) / **+2.2 pt** [+0.5, +3.9] (s43); photographs −1.1 / −0.3;
  held-out documents (n 365) +4.4 / +2.2; held-out charts (n 500) +1.4 / +2.4. These two reads do NOT cover the two
  text sets that decide gates A and C; those come from `expQ/textarm/gate0/adopted_reads_paired.txt`.
- **The gate-0(d) crash cost nothing and is understood** (job 204827, FAILED 1:0, 0.04 GPU-h): the check regenerated
  100 answers, then `scripts/relabel_mm_teacher.py:113` raised `ValueError: The table can't have duplicated columns
  but columns ['gold_label'] are duplicated` — the source set already carries `gold_label` because it is itself
  that script's output. The regeneration was redundant anyway, which is why the re-done check is CPU-only.

**Corrected from the last wake (the verifier's unsupported claim)**
- **A build of arm B's second, annotation-question test set HAS run.** Job **204823** (exit 0) built 60 rows from 80
  held-out smoke pages, and job **204824** dry-ran them clean (60 rows, 0 without a target, longest prompt 559
  tokens, 0 over 1,024). **What that smoke shows matters for gate B:** the "screens" collection (screen2words)
  yields **0 annotation rows — 20 of 20 pages have no usable annotation**, while diagrams (ai2d 20/20), tables
  (hitab 12/12, finqa 4/4, tat_qa 4/4) and web pages (visualmrc 20/20) all convert. So the annotation version of
  the 600-question test set would cover **3 of its 4 page types, 450 of 600 questions**. Gate B as written needs
  "the two versions agree in sign": that is now a question for the owner at the arm-B checkpoint, not a surprise
  after the GPU-hours.

**Provisional — not yet backed at the size the law asks (all of it arm B's, all behind the owner checkpoint)**
- `provisional:` **arm B's rows are proven only on a 200-row trial build.** Real: the builders run, the collator
  reads their rows (0 without a target, longest prompt 570 tokens, 0 over 1,024), `gold_pages_shared=0`, and the
  uncompressed decoder's answer contains the stored answer on **91.0% of 100 rows** (job 204734, bar ≥ 70%).
  Missing: the 4,000-row set arm B would train on does not exist; `scripts/dedup/page_hash.py` has never been run
  on a page-type page against the evaluation sets; the held-out 600-question set and its annotation twin exist only
  as 80-page smokes.

**Open, and running**
- **Arm R (part c: rows or cut?), seed 42, full cell** — job 204810, step 49 of 499 = **3,136 of 31,936 rows**,
  loss .586 → .458 over the first 3,200 rows, grad norm .15–.88, 0 NaN, 0 OOM, config check 5 differences / 0
  unexpected. **It will hit its 15 h wall at about step 409 of 499** (see "Health" below) and must be relaunched to
  finish — that relaunch resumes, it does not restart.
- **Arm W (part a: do more text rows buy more?), seed 42** — the 20-step smoke (job 204935) is running, released by
  the label gate; the full cell (job 204936, 625 steps = 40,000 rows = 1 epoch) is held behind it on `afterok`.
- **Arm B (part b)** — behind the owner checkpoint; nothing of it is running.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204810 | R, seed 42, full | RUNNING homer-008 | 1:55 | 49 of 499 steps = 3,136 of 31,936 rows | 132 s/step → 18.3 h needed, `--time` is 15:00:00; resumes from the last 100-step checkpoint when relaunched |
| 204935 | W, seed 42, 20-step smoke | RUNNING homer-008 | 8 min | 2 of 20 steps = 128 of 1,280 rows | released by `afterok:204934`; config check **7 differences / 0 unexpected** (the 7th is the smoke's own `max_steps`); **137 s/step on the same busy node as arm R** |
| 204936 | W, seed 42, full | PENDING (Dependency) | — | 625 steps = 40,000 rows = 1 epoch | **`--time` 18:40:00 is too short**: at the 137 s/step just measured, 625 steps need 23.8 h. THE NEXT WAKE'S FIRST ACT: `expmon kill` this cell and relaunch it with `--time` re-derived from 204935's finished rate (≈ 1-06:00:00 at 137 s/step × 1.25). It could not be done this wake — all 3 submissions of `CAMP_MAX_SUBMIT_PER_WAKE` were used by the chain, and a job's `--time` can only be lowered, never raised |
| 204934 | W / gate 0(d) | COMPLETED 0:0 | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204826 | W, teacher labels | COMPLETED 0:0 | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204828 | W / gate 0(c) | COMPLETED 0:0 | 45 s | 200 sampled rows | 0 failures |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0 | 2:30 | — | duplicated `gold_label`; superseded by 204934 |
| 204809 | R, seed 42, smoke | COMPLETED 0:0 | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own
  label with outputs under `expQ/textarm/`. Adopted as evidence; most carry no row in `expmon grid textarm`.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **(a), (b), (c), (d) all PASS for parts (a) and (c)**; arm B's share still a trial build. 0 GPU-h of the 1.5 budgeted, except the 0.57 h smoke |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | training, 10% of its epoch; needs one resume relaunch to finish |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label wording refresh) | gate A vs T-full, same seed | every precondition met; smoke running, full cell chained |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first**; the annotation twin cannot cover app screens (0 of 20 pages) |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- **Wall-time risk, named before it bites:** arm R's full cell runs at **132 s/step** on homer-008 while its own
  smoke ran at **84.3 s/step** on homer-012 and the recorded twin at 86 — same recipe, both A100-SXM4-80GB, the
  busier node (23 of 28 CPUs allocated) slows the image-decoding data path. 499 steps therefore need **18.3 h**
  against the 15:00:00 asked for. The cost is bounded: `pisco/train.py:249` resumes from `get_last_checkpoint`, and
  `finetune_mm.yaml` saves every 100 steps, so a TIMEOUT loses at most ~100 steps (≈ 3.7 h) and the relaunch of the
  identical command continues from checkpoint-400. Pre-authorised (TIMEOUT from a wall-time misestimate, ≤ 2
  relaunches). The law now says `--time` is derived from the slowest measured rate.
- Arm W smoke 204935 landed on homer-008 too and runs at **137 s/step**, confirming the node effect rather than the recipe (its only extra factor against arm R is 8,000 more text rows and the 1,024-token text limit).
- Arm R full 204810: `[config_check] 5 difference(s), 0 unexpected -> OK`, loss .5858 → .4581 over the first 3,200
  rows, grad norm .1465–.875, 0 NaN, 0 `CUDA out of memory`, 0 traceback.
- Capacity at launch: `gpucap land a100 1` → yes, 6 free nodes; per-user `gpu` cap 8 with 7 in use. Disk 1.3 T free
  (floor 200 G).
- **Spend: 6.5 GPU-h of 120** — adopted reads 2.4, arm R smoke 0.57, teacher labels 1.53, the crashed check 0.04,
  arm R full so far ≈ 2.0. Every gate-0 CPU cell cost 0. Committed and not yet spent: arm R's remaining ≈ 16 h,
  arm W's smoke ≈ 0.5 h and full ≈ 15–23 h.

## Alerts handled this wake
- The ALERT of 22:32 ("1 claim in STATE.md is not backed by the grid") is answered by the correction above and
  deleted. No new alert.

## Law changes this wake (both TIGHTENINGS)
1. The arms table now records the measured containment of arm W's rows **and** the one residual difference it
   found (4.9% of the shared labels differ in wording).
2. Budget section: `--time` for a finetune comes from the **slowest** step rate this campaign has measured, not
   from the arm's own smoke.

## Blockers / needs the owner
- **Nothing waits on the owner today.** The arm-B checkpoint is still owed and is due together with gate C's table
  and arm W's seed-42 table; it will carry one new fact: the annotation version of arm B's test set cannot cover
  app screens (screen2words has no usable annotation on 20 of 20 pages), so the style check would rest on 450 of
  the 600 questions.
- Hand-offs with the pisco chats: **`d264d6`** (the annotation twin of arm B's held-out set) still open — the
  builder exists and its smoke works; **`e84bf8`** filed this wake (one-line guard so
  `scripts/relabel_mm_teacher.py` does not die on a set it labelled itself). **`a1438e`** (containment) is done and
  used.
