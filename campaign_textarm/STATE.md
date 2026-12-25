# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 13 — 2026-12-26 03:15 → 03:50. Woken by an owner `REQUEST` (two of them), not by the wait condition: both
seed-43 finetunes are still training and neither chained read has started. Work done this wake: **both owner
requests executed** — the budget answer recorded (nothing left to do, wake 11 had already executed the same words),
and the **bar audit against the literature and the measured noise**, which found **one bar unsound (gate B) and two
sound (gates A and C)** and put one question to the owner. One CPU cell launched, 0 GPU-h, which measured the
number the audit was missing: **the finetune seed floor on gate B's own deciding set, +3.0 pt**. No gate decided.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE SAME RECIPE AT TWO SEEDS MOVES GATE B'S DECIDING SET BY +3.0 pt — the size of its whole pass mark.**
  Job **206329** (CPU, 0 GPU-h, files already on disk), paired per question, 10,000 bootstrap: T-full seed 42 minus
  T-full seed 43 on the 600-question held-out page-type set = **.692 vs .662 = +3.0 pt [+0.2, +5.8]**, SE 1.5 pt,
  49 won / 31 lost, McNemar p .057, n 600 paired. Not one page type: app screens +4.0, hierarchical tables +10.5,
  web pages +2.0, diagrams +1.3, financial tables −3.0, TAT-QA tables −3.2. So at n 600 the model-vs-model 95%
  half-width is **±2.8 pt** (80 discordant pairs of 600 = 13.3%, beside gate A's 15.1% at n 1,500) and **1.2 pt
  pooled over two seeds**. This is the law's required "finetune seed floor" column for this set, which had none.
- **THE BAR AUDIT (owner REQUEST 2026-12-26 03:09) IS DONE: one bar of three is above what a sound change gains.**
  Full table in `docs/textarm_results.md` table 2e; the question is `BLOCKED.md` 1.
  - **gate B — TOO HIGH.** "+3 pt with the 95% interval above 0 at both seeds" on 600 questions: the interval
    clause needs +2.9 pt and the written bar +3.0 pt, so they are the same number twice, and seed noise alone
    reproduces it (above). A true +3 passes ≈ 25% of the time, a true +4 ≈ 55%, a true +5 ≈ 80%. Published work on
    this kind of change: LayoutLLM 2404.05225 **+1.96 pt on DocVQA** for a layout-aware SFT addition (its ablation
    table), DocR1 **+4.5 / +7.3** on TATDoc / MultiChartQA but with an RL reward *and* a format change
    (`docs/data_review.md:94`), DocSkill 2610.36759 4.5–11.2 pt for removing whole agent skills (not an added-rows
    ablation; our card's "+5.5" is unconfirmed by a search of the paper) — all single runs, no seed replicate, no
    paired interval. Measured in this project at two seeds, on documents: **+3.3 / +2.1** (rebuild, fp32 stage-2
    weights), **+2.6 / +0.7** (qv), **+1.7 / +2.2** (this campaign's own text arm vs the default finetune),
    **−0.9 / 0.0** (firstshot, a whole new 160k-row stage 2). **No training change in this project has ever
    cleared +3 pt at both seeds.**
  - **gate A — SOUND, untouched.** +2 pt with the interval above 0 at both seeds, n 1,500, half-width ±2.0 pt
    (multi-hop text) / ±1.1 to ±1.7 (out-of-domain). The change it judges is worth far more than the bar: the first
    4,000 text rows bought +9.7 / +9.1 pt on multi-hop text, tripling them gives +3.3 pt at seed 42. Published
    comparison: RAFT 2403.10131 +9.7 pt on HotpotQA (25.62 → 35.28) from a label-format change; compression recipe
    knobs 3–4 pt (COCOM 2407.09252, xRAG 2405.13792, DEX-Comp 2609.05152).
  - **gate C — SOUND, untouched.** Its ±2 pt / +6 pt thresholds are an attribution rule between two measured
    differences, three half-widths apart; seed 42 separated them cleanly (+8.5 vs +1.1).
  - Also audited, nothing asked: the four cost guards (guards with an interval clause — a strict −2 pt on
    photographs could never be met, seed floor 1.5 / 3.3 pt); gate 0's 70% label bar (judged, passed: 79.0 / 79.6 /
    86.0%); arm B's 20-step test (pass conditions, not a score bar); the campaign's headline target of +3 pt on
    documents (`CAMPAIGN.md:13`), which decides nothing here because no gate reads documents as a deciding set.
  - **Structural finding, kept in the deliverable:** a bar of the form "the point estimate clears +X at **both**
    seeds" passes a change truly worth exactly +X about **25% of the time at any test size** — each seed's estimate
    falls below its own true value half the time. A bigger test does not fix it; pooling the two seeds does
    (`docs/eval_power_proposal.md:50`).
- **THE BUDGET QUESTION IS CLOSED.** `REQUEST` 2026-12-26 03:09 repeats the 01:28 answer verbatim: *"option (ii),
  keep the 120 GPU-hours, run arm B, drop arm S; the job-count limit is already 34 in campaign.conf"*. Wake 11 had
  already executed exactly that (`CAMPAIGN.md:22` carries "S. same-size twin — DROPPED by the owner, 2026-12-26";
  `campaign.conf:41` reads `CAMP_MAX_CELLS=34`, set by the owner — the wake may never edit that file). Nothing was
  left to do; its `BLOCKED.md` section is now deleted, and `REQUEST` and the empty `GATE` with it.
- **Arm B's 4,000 teacher training answers are written** — job **206036**, COMPLETED 0:0, 00:36:51 on homer-010 =
  **0.61 GPU-h**. `data/textarm_pagetype_ft_4k_teacher` holds 4,000 rows; columns `docs, doc_images, query,
  answers, gold_positions, source, query_id, gold_label, mistral_label`, one of each, in the directory layout arm W
  trained on. Teacher answer byte-identical to the stored answer on ~1,595 of 4,000 rows (39.9%); the bar that
  matters was gate 0(d)'s **86.0% contains-the-answer** on 100 sampled rows (job 204974, bar 70%).
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS, ON BOTH VERSIONS OF THE SET** (unchanged). Paired per question,
  uncompressed decoder minus the text arm: the **600-question** held-out page-type set **.9167 vs .6917 = +22.5 pt**
  [+18.8, +26.3] (s42) and **.9167 vs .6617 = +25.5 pt** [+21.8, +29.3] (s43); the **450-question** annotation
  style check **.7822 vs .6356 = +14.7 pt** (s42) and **.7822 vs .6378 = +14.4 pt** (s43). Bar ≥ +10 pt at both
  seeds. Jobs 205960 / 205961 / 205962, 1.07 GPU-h, `expQ/textarm/gate_b/precondition.txt`, deliverable table 2d.
  Headroom is in tables (+45 to +56 pt), web pages (+23 to +25) and diagrams (+19 to +21); app screens are
  saturated (+1.3 / +5.3).
- **GATE 0 PASSES ON EVERY CHECK RUN; CLOSED for arms R and W**, 1.2 GPU-h of the 1.5 budgeted (table 1). Load
  bearing: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives **+0.000** on a self-pair, and
  recovers **+18.3 pt** uncompressed − default finetune on documents (`expQ/textarm/gate0/instrument.txt` lines
  7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows are cut at the 256-token limit (job 204721); arm W's
  rows label **79.0%** of 12,000 against a 70% bar (204934); arm B's four new sets give **0 images confirmed by
  pixels** against all 8 evaluation sets (204972); arm B's own rows label **86.0%** (204974). **Arm B's last
  gate-0 item is its 20-step test** (206202, queued behind arm W seed 43).
- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** Multi-hop
  text at 10 paragraphs, paired n 1,500: **the 4,000 text rows alone** (arm R − default finetune, both at the
  256-token cut) = **.6633 vs .5780 = +8.5 pt** [+6.5, +10.6] p .000, 187 won / 59 lost; **the chunk limit alone**
  (T-full − arm R) = **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. They sum to the recorded +9.7 pt.
  Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43 (205959) must replicate.** Listed second
  difference: arm R trains 499 optimizer steps against the default finetune's 437, so this pair cannot separate
  "4,000 text rows" from "4,000 more rows of any kind" — that was arm S's job, and arm S is dropped, so **that
  follow-up is parked, not answered**.
- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89. Out-of-domain text
  +1.1 pt [−0.7, +2.9]. Cost guard holds: documents −1.4 pt [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8].
  Against the default finetune: +12.9 pt multi-hop, +3.4 pt out-of-domain, flat on documents and photographs. All
  of it in bridge questions (+4.2 pt, n 1,197); comparison −0.3 pt (n 303). Job 205797,
  `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (205957) running.** Watch item, deciding nothing:
  held-out documents −3.8 pt [−8.2, +0.3] (n 365).
- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (204936) 624/624 steps = 39,936 of
  40,000 rows, 13.8 GPU-h, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected -> OK`,
  last-10 training loss mean .354 beside T-full s42's .3673 (health only). Arm R (204810 + 205796) 499/499 steps =
  31,936 rows, 18.3 GPU-h, `5 difference(s), 0 unexpected -> OK`, last-10 loss mean .380.
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so): arm R's seed-42 cell ran 120–148 s/step over steps 21–320
  and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell holds 75–82 s/step throughout. The
  operational consequence stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full
  cell has shown — which is where arm B's 29 h comes from.
- **The hand-off `e84bf8` is DONE and nothing has to be re-run** (`scripts/relabel_mm_teacher.py` keeps an existing
  `gold_label`; pisco chat, test job 206231, 13/13 checks, committed at HEAD 856ffb7). Arm B's own labelling ran
  before the fix and did not need it: its source `data/textarm_pagetype_ft_4k` carries no `gold_label` column.

**Open, and running**
- **Arm W seed 43 — job 205957**, at **417 of 624 steps** (26,688 of 40,000 rows) after 8 h 57, 75 s/step, ≈ 4 h 20
  of steps left → ends ≈ **07:35 on 2026-12-26**, inside `--time 18:30:00`. Loss .3708, grad norm .33, epoch 0.657,
  0 NaN / 0 OOM / 0 traceback.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797, `--time 3:00:00` on `gpu-be`. Starts ≈ 07:35, ends ≈ 09:35.
- **Arm R seed 43 — job 205959**, at **252 of 499 steps** (16,128 of 31,936 rows) after 8 h 56, 123 s/step, ≈ 8 h 25
  of steps left → ends ≈ **12:20 on 2026-12-26**, inside `--time 26:30:00`. Loss .3829, grad norm .30, epoch 0.501,
  0 NaN / 0 OOM / 0 traceback. Still the off-GPU-bound regime of its seed-42 twin (`known_issues.md` row 107) — not
  a hang, no action.
- **Arm R seed 43's gate-C read — job 205969**, chained `afterok:205959`, mirrors 205804 token for token.
- **Arm B's 20-step start-up test — job 206202**, `--dependency afterany:205957`: starts ≈ 07:35, ends ≈ 08:05.
  Pass conditions, fixed at wake 11: config check `0 unexpected`, loss finite, 0 NaN, no OOM; its **per-step
  deltas** (never the tqdm bar's first-ten average, `known_issues.md` row 106) are read beside arm B's `--time`.
- **Arm B seed 42's full finetune — job 206259**, `scripts/textarm/ft_ta.sbatch B 42`, 563 steps = 36,000 rows,
  `-p gpu`, `--time 29:00:00`, `--dependency afterok:206202`, so a config-check failure (launcher exit 3) or any
  non-zero training exit **blocks** it. Expected start ≈ 08:10, end between 21:30 today and 08:00 tomorrow.
- **Arm B seed 43 is NOT submitted on purpose** — the law's seed order: seed 43 follows only once seed 42's
  deciding read shows its CI is not wholly below 0.
- **Gate B's pass mark is with the owner** (`BLOCKED.md` 1). It blocks nothing today: arm B has not run a step, and
  the bar is needed only at its read, ≈ 24 h away. The owner's REQUEST says in as many words to keep the rest of
  the law running meanwhile, so `NEXT` is a wait on the jobs, not `waiting-owner`.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206329 | bar audit, CPU | COMPLETED 0:0, `best` | seconds | 600 paired questions | **0 GPU-h**; seed floor on gate B's set +3.0 pt [+0.2, +5.8] |
| 206259 | B, seed 42, full | PENDING (Dependency) | — | 563 steps = 36,000 rows | `afterok:206202`, `--time 29:00:00` |
| 206202 | B, seed 42, 20-step test | PENDING (Dependency) | — | 20 steps = 1,280 rows | `afterany:205957`, `--time 1:10:00` |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | 8 h 57 | 417 of 624 steps = 26,688 of 40,000 rows | healthy, ends ≈ 07:35 |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | `afterok:205957`, `--time 3:00:00` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 8 h 56 | 252 of 499 steps = 16,128 of 31,936 rows | healthy, ends ≈ 12:20 |
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | `afterok:205959`, `--time 1:30:00` |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h; dataset written, columns clean |
| 205960 / 205961 / 205962 | B precondition | COMPLETED 0:0, `best` | 00:23:45 / 00:23:30 / 00:16:41 | 600 + 450 questions each | 1.07 GPU-h; precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 rows | 13.8 GPU-h, `expQ/textarm/ft_W_s42/model` |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps = 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h, gate A table 2b |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h, gate C table 2a |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; 1 of the 2 allowed relaunches spent |
| 204972 / 204974 / 204973 / 204963 / 204962 | B, gate-0 and set builds | ended, `best` | 26 / 4 / 4 / 2 min, 50 s | 22,600 images; 100 rows; 800 rows; 450 Q; 5,200 rows | 0 pixel matches; 86.0%; 0 failing rows; `gold_pages_shared=0` |
| 204960 / 204934 / 204827 | W, gate 0(d) | ended (`best`, `best`, `closed`) | seconds / 10 s / 2:30 | 4,000 / 12,000 rows | 79.6% / 79.0%; 204827 superseded (duplicated column) |
| 204935 / 204809 | 20-step tests, arms W / R | COMPLETED 0:0, `best` | 29:27 / 33:54 | 20 steps = 1,280 rows each | 0.49 GPU-h; 84.3 s/step |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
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
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **PASS on every check run**; only arm B's 20-step test is owed (206202, queued) |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42: the ROWS carry it** (+8.5 vs +1.1 pt). Seed 43 at 252 of 499 steps, read chained (205969). Bar audited **sound** |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt). Seed 43 at 417 of 624 steps, read chained (205958). Bar audited **sound** |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | finetune queued (206259 behind the test 206202); precondition passes at both seeds on both versions; **its bar is the one open owner question** — seed noise alone moves this set +3.0 pt |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- Both seed-43 finetunes read from their OWN logs, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'`
  returns **0** in each; per-step tqdm deltas `415 → 416 → 417/624 [8:57:23<4:19:37, 75.26s/it]` (205957) and
  `250 → 251 → 252/499 [8:56:28<8:28:56, 123.63s/it]` (205959); last logged losses `0.3708 / grad_norm 0.3281 /
  epoch 0.6571` (205957) and `0.3829 / 0.3027 / 0.5010` (205959) — all finite.
- Job 206329 before it ran: `expmon launch --dry-run` printed `partition=gpu-be constraint=- exclude=-
  time=0:20:00`; both input files exist and are **different** (md5 `27baee48` vs `cde89ce6`, equal byte size is a
  coincidence of the fixed JSON shape); `scripts/paired_judge.py` md5 **b1b5135d**, unchanged from gate 0(a), so the
  number pairs with every other read of this campaign. Exit code 0, `n: A 600, B 600, paired 600`.
- **Spend: about 41.9 GPU-h of 120 done** (unchanged — this wake's only cell cost 0 GPU-h), **about 47 queued or
  running**, **≈ 106 projected** of 120.
- **Cells: 31 launched of CAMP_MAX_CELLS=34.** Arm B still needs 3 (seed 43 + 2 reads) = 34 exactly, so **the spare
  that covered the law's pre-authorised relaunch is now spent** on 206329. Submissions this wake: **1 of 3**.

## Alerts handled this wake
- **Two owner REQUESTs, both executed, then `REQUEST` and the empty `GATE` deleted** (`known_issues.md`: an empty
  `GATE` written in the same minute as a `REQUEST` is a by-product of `expmon campaign resolve`, not a second owner
  message — open gripes 5ed90ed7 / 8e2c2ac4, already +1'd; not +1'd again this wake, nothing new to add).
- **The answered budget question is deleted from `BLOCKED.md`**, which the owner's REQUEST authorises; earlier wakes
  had to leave it byte-for-byte because the tick restored it unanswered.
- No ALERT. The verifier (12/16) marked 4 claims `provisional` and **0 unsupported**; all four are carried with the
  `provisional:` prefix above, and the one it questioned hardest (the owner's answer being in and executed) is
  restated as the three checkable facts it rests on — `CAMPAIGN.md:22`, `campaign.conf:41`, the 01:28 REQUEST text.

## Law changes this wake
- **None, by design.** A bar may only be changed by the owner (the REQUEST says so in as many words: *"Do NOT
  change a bar yourself"*), so gate B's bar is proposed in `BLOCKED.md`, not edited in `CAMPAIGN.md`.
- `known_issues.md`: one row added — a bar written as "≥ +X pt **with the interval above 0**" is really a bar of
  `max(X, 1.96 × SE)`, which at a smaller-than-usual n is the interval clause, not X; compute the half-width from an
  existing read on that set before the cell runs.

## Deliverable
- `docs/textarm_results.md`: **new table 2e, the bar audit** (each unjudged bar × the noise at its n × the
  published gain for that kind of change × what pisco measured at two seeds × verdict), the structural note that a
  both-seeds point-estimate bar has ≈ 25% power at a true gain equal to the bar, and table 2c's gate-B line
  rewritten (owner checkpoint answered, finetune queued, bar with the owner).
- `BLOCKED.md`: one question, four options with their pass rates, one recommendation costing 0 GPU-hours.
- Posted to the sibling campaigns (`passes`, `textonly`, `textslots`), which all judge on two seeds:
  news `n8fb91e` — the +3.0 pt seed floor at n 600 and the 25%-at-any-n property, proof job 206329.
- `display_textarm.html` not refreshed: no arm decided this wake.

## Blockers / needs the owner
- **`BLOCKED.md` 1 — gate B's pass mark.** Recommendation: the owner's own 2026-12-24 mark (two seeds pooled
  ≥ +2 pt, both seeds positive) on the same 600-question set, 0 extra GPU-hours. Not waiting on it: arms R and W
  keep running and their reads decide gates C and A under bars this audit found sound.
- **Not a question yet, but it will be if a cell dies:** the job counter is now exactly consumed by the three arm-B
  cells still owed (31 + 3 = 34), so a pre-authorised relaunch would need `CAMP_MAX_CELLS` raised — a
  campaign.conf change only the owner can make. Flagged here so it is not a surprise.

## Why the "gates read at both seeds" point still reads 0/3
It cannot move before the two chained reads land: gate A at seed 43 is job 205958 (`afterok` a cell at 417 of 624
steps, ≈ 4 h 20 of steps left) and gate C at seed 43 is job 205969 (`afterok` a cell at 252 of 499). Both are
submitted and both start by themselves. There is no cheaper diagnostic to substitute — the number is a paired judge
read of a finetune that has to finish first.

## What the next wake does, in order
1. **Read arm B's 20-step test (job 206202)** — config check `0 unexpected`, loss finite, 0 NaN, no OOM, and its
   **per-step deltas** (`tr '\r' '\n' < log | grep -oE '[0-9]+/[0-9]+ \[.*s/it\]' | tail -20`). If it FAILED, job
   206259 is blocked by `afterok` and must be cancelled with `expmon kill` and diagnosed before anything else.
2. **Confirm 206259 started** and took the training slot (`expmon runs --running`), 0 NaN in its first steps.
3. **Decide gate A at seed 43** (job 205958): health first (every row judged, `judge_unparseable` 0, 0 `exceeds` in
   the LOG), then pair arm W s43 against `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets — bar ≥ +2 pt with the
   CI above 0 on MRQA or HotpotQA, cost guard documents and photographs ≥ −2 pt or the CI not wholly below 0. Tee
   into `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`. If it passes, **gate A is decided at both seeds**: rewrite
   `docs/textarm_results.md` whole, refresh `expmon display`, post it with `expmon handoff tell`.
4. **Decide gate C at seed 43** when job 205969 ends (≈ 13:20) against the pre-written thresholds (rows ≥ +6 pt with
   the CI above 0 AND limit inside ±2 pt). Tee into `expQ/textarm/gate_c/armR_s43_pairings.txt`.
5. **Launch arm B seed 43** only after gate B's seed-42 read, as the law's seed order requires — not before.
6. **If the owner answered the bar question**, write his words into `CAMPAIGN.md` and table 2e before any arm-B
   read is paired.

**NEXT written this wake:** `wake-when job:205958,206202 max 12h` + `full`. The wait is on arm W's seed-43 gate-A
read and on arm B's 20-step test; both start when 205957 ends (≈ 07:35), the test ending ≈ 08:05 and the read
≈ 09:35. That wake decides gate A at seed 43 and checks the two arm-B jobs, so it needs the pinned model.
