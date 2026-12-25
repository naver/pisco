# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 12 — 2026-12-26 02:44 → 03:15. Woken by a **finished hand-off** (`e84bf8`), not by the wait condition: both
seed-43 finetunes are still training and neither chained read has started. Work done this wake: the two running
cells were read from their own logs and are healthy; **arm B seed 42's full finetune is now submitted and chained
behind its 20-step start-up test** (job 206259 `afterok` 206202), so the training slot that frees at ≈ 08:00 is
used without waiting for a wake. No gate decided.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **ARM B IS AUTHORISED AND ITS FIRST FINETUNE IS QUEUED.** The owner's words, `REQUEST` 2026-12-26 01:28, verbatim:
  *"yes to the textarm recommendation: option (ii), keep the 120 GPU-hours, run arm B, drop arm S; raise the
  job-count limit to about 34"*. Written into the law at wake 11 (`CAMPAIGN.md:22` carries "S. same-size twin —
  DROPPED by the owner, 2026-12-26"; `campaign.conf:41` reads `CAMP_MAX_CELLS=34`, raised by the owner — the wake
  may never edit that file). Queued this wake: **job 206259**, `scripts/textarm/ft_ta.sbatch B 42`, 563 steps =
  36,000 rows = 1 epoch, `--time 29:00:00`, `--dependency afterok:206202`.
- **Arm B's 4,000 teacher training answers are written** — job **206036**, COMPLETED 0:0, 00:36:51 on homer-010 =
  **0.61 GPU-h** of the 2 h asked. `data/textarm_pagetype_ft_4k_teacher` holds 4,000 rows; its columns are
  `docs, doc_images, query, answers, gold_positions, source, query_id, gold_label, mistral_label`, one of each, and
  its directory layout (`dataset_dict.json` + `shard_00` + `train`) is byte-for-byte the shape of the set arm W
  trained on. Teacher answer byte-identical to the stored answer on ~1,595 of 4,000 rows (39.9%); the bar that
  matters was gate 0(d)'s **86.0% contains-the-answer** on 100 sampled rows (job 204974, bar 70%).
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS, ON BOTH VERSIONS OF THE SET** (unchanged). Paired per question,
  Qwen3-8B rubric judge, cap 512, PX 1003520, uncompressed decoder minus the text arm `ft_Tfull`: the
  **600-question** held-out page-type set `data/textarm_pagetype_ft_4k_holdout` **.9167 vs .6917 = +22.5 pt**
  [+18.8, +26.3] (s42) and **.9167 vs .6617 = +25.5 pt** [+21.8, +29.3] (s43); the **450-question** annotation
  style check **.7822 vs .6356 = +14.7 pt** [+10.2, +18.9] (s42) and **.7822 vs .6378 = +14.4 pt** [+10.2, +18.7]
  (s43). Bar ≥ +10 pt at both seeds. Jobs 205960 / 205961 / 205962, 1.07 GPU-h,
  `expQ/textarm/gate_b/precondition.txt`, deliverable table 2d. Headroom sits in tables (+45 to +56 pt), web pages
  (+23 to +25) and diagrams (+19 to +21); app screens are saturated (+1.3 / +5.3 — the compressed model already
  reads .940 / .900 there).
- **GATE 0 PASSES ON EVERY CHECK RUN; CLOSED for arms R and W**, 1.2 GPU-h of the 1.5 budgeted (deliverable
  table 1). Load-bearing numbers: the pairing tool re-derives **+9.7 pt** (s42) / **+9.1 pt** (s43), gives
  **+0.000** on a self-pair, recovers **+18.3 pt** uncompressed − default finetune on documents (n 1,500 each,
  `expQ/textarm/gate0/instrument.txt` lines 7 / 15 / 23 / 32); **41.4%** of the 4,000 text training rows are cut at
  the 256-token limit (1,655 of 4,000, job 204721); arm W's rows label **79.0%** of 12,000 against a 70% bar
  (job 204934); arm B's four new sets give **0 images confirmed by pixels** against all 8 evaluation sets, 32 set
  pairs (job 204972); arm B's own rows label **86.0%** on 100 sampled rows (job 204974). **Arm B's last gate-0
  item is its 20-step test** (206202, queued behind arm W seed 43).
- **provisional (seed 42 only): GATE C SEPARATES THE TEXT ARM'S TWO CHANGES, AND THE ROWS CARRY IT.** Multi-hop
  text questions at 10 paragraphs, paired n 1,500: **the 4,000 text rows alone** (arm R − default finetune, both at
  the 256-token cut) = **.6633 vs .5780 = +8.5 pt** [+6.5, +10.6] p .000, 187 won / 59 lost; **the chunk limit
  alone** (T-full − arm R) = **.6753 vs .6633 = +1.1 pt** [−0.3, +2.6] p .168, 76 / 59. They sum to the recorded
  +9.7 pt. Bar for "the rows carry it" met at this seed. Out-of-domain text: the whole effect is +2.3 pt, split
  +1.4 / +0.9, neither attributable. Job 205804, `expQ/textarm/gate_c/armR_s42_pairings.txt`. **Seed 43 (205959)
  must replicate.** Listed second difference: arm R trains 499 optimizer steps against the default finetune's 437,
  so this pair cannot separate "4,000 text rows" from "4,000 more rows of any kind" — that was arm S's job, and arm
  S is dropped, so **that follow-up is parked, not answered**.
- **provisional (seed 42 only): GATE A CLEARS ITS BAR — 12,000 text rows beat 4,000.** Arm W − T-full, same seed,
  paired n 1,500: multi-hop text **.7073 vs .6753 = +3.3 pt** [+1.3, +5.2] p .001, 138 / 89 (bar ≥ +2 pt with the
  CI above 0 on either text set). Out-of-domain text +1.1 pt [−0.7, +2.9]. Cost guard holds: documents −1.4 pt
  [−3.3, +0.3], photographs +0.3 pt [−1.3, +1.8]. Against the default finetune: +12.9 pt multi-hop, +3.4 pt
  out-of-domain, flat on documents and photographs. All of it in bridge questions (+4.2 pt, n 1,197); comparison
  −0.3 pt (n 303). Job 205797, `expQ/textarm/gate_a/armW_s42_vs_Tfull.txt`. **Seed 43 (205957) running.** Watch
  item, deciding nothing: held-out documents −3.8 pt [−8.2, +0.3] (n 365).
- **Both seed-42 finetunes are complete and healthy, 1 epoch each.** Arm W (204936) 624/624 steps = 39,936 of
  40,000 rows, 13.8 GPU-h, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected -> OK`,
  last-10 training loss mean .354 beside T-full s42's .3673 (health only). Arm R (204810 + 205796) 499/499 steps =
  31,936 rows, 18.3 GPU-h, `5 difference(s), 0 unexpected -> OK`, last-10 loss mean .380.
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so): arm R's seed-42 cell ran 120–148 s/step over steps 21–320
  and 86–94 over 321–439, one node, one recipe, restart 0; arm W's own cell holds 76–82 s/step throughout. The
  operational consequence stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full
  cell has shown — which is where arm B's 29 h comes from.
- **The hand-off `e84bf8` is DONE and nothing has to be re-run.** `scripts/relabel_mm_teacher.py` now keeps an
  existing `gold_label` and replaces only `mistral_label` (pisco chat, test job 206231: 13/13 checks, both paths on
  6 rows); it is **committed** (`git status` clean on that path, HEAD 856ffb7). Arm B's own labelling ran *before*
  the fix (job 206036, 2026-12-25 20:43 → 21:20; the file's mtime is 2026-12-26 02:17) and did not need it: its
  source `data/textarm_pagetype_ft_4k` carries no `gold_label` column, so the old `add_column` path was legal
  (`known_issues.md`, the wake-9 row). The fix matters only for a future relabel of a set that already has one.

**Open, and running**
- **Arm W seed 43 — job 205957**, at **391 of 624 steps** (25,024 of 40,000 rows) after 8 h 24, 76–78 s/step,
  ≈ 4 h 55 of steps left → ends ≈ **08:00 on 2026-12-26**, inside `--time 18:30:00` (wall limit ≈ 12:51).
  Loss .3368 / .3501 at epoch 0.625, grad norm .26 / .12, 0 NaN / 0 OOM / 0 traceback.
- **Arm W seed 43's gate-A read — job 205958**, chained `afterok:205957`, the same six sets in the same order as
  205797, `--time 3:00:00` on `gpu-be`. Starts ≈ 08:00, ends ≈ 10:00.
- **Arm R seed 43 — job 205959**, at **235 of 499 steps** (15,040 of 31,936 rows) after 8 h 22, 124–128 s/step,
  ≈ 9 h 25 of steps left → ends ≈ **12:30 on 2026-12-26**, inside `--time 26:30:00` (wall limit ≈ 20:52).
  Loss .3733 / .3893 at epoch 0.461, grad norm .14 / .26, 0 NaN / 0 OOM / 0 traceback. Still the off-GPU-bound
  regime of its seed-42 twin (`known_issues.md` row 107) — not a hang, no action.
- **Arm R seed 43's gate-C read — job 205969**, chained `afterok:205959`, mirrors 205804 token for token.
- **Arm B's 20-step start-up test — job 206202**, `--dependency afterany:205957`: starts ≈ 08:00, ends ≈ 08:30.
  Pass conditions, fixed at wake 11: config check `0 unexpected`, loss finite, 0 NaN, no OOM; its **per-step
  deltas** (never the tqdm bar's first-ten average, `known_issues.md` row 106) are read beside arm B's `--time`.
- **Arm B seed 42's full finetune — job 206259, submitted this wake**, `scripts/textarm/ft_ta.sbatch B 42`
  (committed, clean in git), 563 steps = 36,000 rows, `-p gpu`, `--time 29:00:00` = 563 × 148 s/step × 1.25 from
  the slowest regime a full cell of this family has shown. `--dependency afterok:206202`, so a config-check failure
  (the launcher exits 3, `scripts/textarm/ft_ta.sbatch:92`) or any non-zero training exit **blocks** it. Because
  206202 is itself `afterany:205957`, trainings in flight never exceed `CAMP_MAX_TRAIN=2` at any instant: arm R
  seed 43 + one arm-B job. Expected start ≈ 08:35, end between 22:00 today and 08:00 tomorrow.
- **Arm B seed 43 is NOT submitted on purpose** — the law's seed order: seed 43 follows only once seed 42's
  deciding read shows its CI is not wholly below 0. Its slot is the one arm R frees at ≈ 12:30 **tomorrow**, not
  today.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206259 | B, seed 42, full | PENDING (Dependency) | — | 563 steps = 36,000 rows | submitted this wake, `afterok:206202`, `--time 29:00:00` |
| 206202 | B, seed 42, 20-step test | PENDING (Dependency) | — | 20 steps = 1,280 rows | `afterany:205957`, `--time 1:10:00` |
| 205957 | W, seed 43, full | RUNNING `gpu` homer-006 | 8 h 24 | 391 of 624 steps = 25,024 of 40,000 rows | `--time 18:30:00`; healthy, ends ≈ 08:00 |
| 205958 | W, seed 43, gate-A read | PENDING (Dependency) | — | 6 sets: 1,500 / 1,500 / 365 / 500 / 1,500 / 1,500 | `afterok:205957`, `--time 3:00:00` |
| 205959 | R, seed 43, full | RUNNING `gpu` homer-008 | 8 h 22 | 235 of 499 steps = 15,040 of 31,936 rows | `--time 26:30:00`; healthy, ends ≈ 12:30 |
| 205969 | R, seed 43, gate-C read | PENDING (Dependency) | — | 2 sets × 1,500 questions | `afterok:205959`, `--time 1:30:00` |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h; dataset written, columns clean |
| 205960 | B precondition, T-full s42 | COMPLETED 0:0, `best` | 00:23:45 | 600 + 450 questions | 0.40 GPU-h; .6917 / .6356 |
| 205961 | B precondition, T-full s43 | COMPLETED 0:0, `best` | 00:23:30 | 600 + 450 questions | 0.39 GPU-h; .6617 / .6378 |
| 205962 | B precondition, uncompressed | COMPLETED 0:0, `best` | 00:16:41 | 600 + 450 questions | 0.28 GPU-h; .9167 / .7822 — precondition PASSES |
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
| 204935 | W, seed 42, 20-step test | COMPLETED 0:0, `best` | 29:27 | 20 steps = 1,280 rows | 0.49 GPU-h, PASS |
| 204934 | W / gate 0(d) | COMPLETED 0:0, `best` | 10 s | 12,000 rows | 79.0% ≥ 70% — PASS |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204827 | W / gate 0(d), take 1 | FAILED 1:0, `closed` | 2:30 | — | duplicated `gold_label` column; superseded by 204934 |
| 204809 | R, seed 42, 20-step test | COMPLETED 0:0, `best` | 33:54 | 20 steps = 1,280 rows | 84.3 s/step |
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
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **seed 42: the ROWS carry it** (+8.5 vs +1.1 pt on multi-hop text). Seed 43 at 235 of 499 steps, read chained (205969) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **seed 42 CLEARS the bar** (+3.3 pt multi-hop text, cost guard holds). Seed 43 at 391 of 624 steps, read chained (205958) |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set, bar +3 pt both seeds | **seed 42's finetune queued this wake** (206259, behind the 20-step test 206202); precondition passes at both seeds on both versions; seed 43 waits for seed 42's read |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- Both seed-43 finetunes read from their OWN logs, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'`
  returns **0** in each; per-step tqdm deltas `390/624 [8:22:21<4:57:36, 76.31s/it]` → `391/624 [8:23:44, 78.18s/it]`
  (205957) and `233 → 234 → 235/499 [8:22:03<9:05:13, 123.92s/it]` (205959); last logged losses
  `{'loss': '0.3368' … '0.3501', 'grad_norm': '0.2559' … '0.1162', 'epoch': '0.625'}` (205957) and
  `{'loss': '0.3733' … '0.3893', 'grad_norm': '0.1445' … '0.2559', 'epoch': '0.4609'}` (205959) — all finite.
- Before submitting 206259: `expmon launch --dry-run` printed `partition=gpu constraint=- exclude=- time=29:00:00`;
  `expQ/textarm/ft_B_s42` does not exist (no overwrite, launcher lines 71–74); `data/textarm_pagetype_ft_4k_teacher`
  is on disk in the layout arm W's set has; `gpucap land a100 1` → **yes, 8 free nodes**, per-user `gpu` QOS 6 of 8
  in use (shared with the siblings `passes`, `textslots`, `textonly`); disk 879 G free (floor 200 G);
  `git status --short scripts/textarm/ft_ta.sbatch` is empty, so the cell runs committed code (no `--after-commit`
  needed). The six eval-code md5s are unchanged from wake 11: `eval_mm_4b.sh b46cb720`, `eval_mm_docqa.py ef3c2b35`,
  `judge_mm_docqa.py 02bc8748`, `paired_judge.py b1b5135d`, `model.py 2a1cc007`, `mm_collator.py 5a8bb256`,
  `eval_seq.sbatch a0a2a212`; git 856ffb7.
- **Spend: about 41.9 GPU-h of 120 done, about 47 queued or running.** Done: baseline reads 2.4, gate 0 1.2
  (both earlier 20-step tests included), arm W teacher labelling 1.5, arm R seed 42 18.3, arm W seed 42 13.8, the
  two seed-42 reads 3.0, the precondition read 1.1, arm B teacher labelling 0.6. Running or queued: arm R seed 43
  ≈ 17.6, arm W seed 43 ≈ 13.0, arm W's seed-43 read ≈ 2, arm R's seed-43 read ≈ 1, arm B's 20-step test ≈ 0.5,
  arm B seed 42 ≈ 13.5. Still to come: arm B seed 43 ≈ 13.5 and its two reads ≈ 3. **Projection ≈ 106 of 120.**
- **Cells: 30 launched of CAMP_MAX_CELLS=34.** Arm B still needs 3 (seed 43 + 2 reads) = 33, leaving 1 spare for
  the law's pre-authorised relaunch. Submissions this wake: **1 of 3**.

## Alerts handled this wake
- **The restored owner question is ALREADY ANSWERED, and is left untouched.** The brief's section "Questions to the
  owner that wake 2026-12-26_0144 removed: put back" holds "1. The campaign is projected past its 120 GPU-hour
  budget" — the question the owner answered at 01:28 and wake 11 executed. Its restored text still projects 139
  GPU-h and asks the owner to choose, which contradicts the amended law (≈ 106, arm S dropped). Per the law and
  `known_issues.md` it is left **byte-for-byte**, is not re-asked, and nothing acts on it; `+1` on gripe
  `a9c70f50` (entry `d7183f92`) with the suggestion that `campaign resolve` stamp the heading it answered, and one
  `known_issues.md` row added.
- **Hand-off `e84bf8` closed by the pisco chat** — see the Settled bullet: fix committed, arm B needs no re-run.
- No ALERT, REQUEST or GATE file this wake.
- The verifier (12/16) marked 4 claims `provisional` and **0 unsupported**; all four are carried with the
  `provisional:` prefix here, and the first ("the owner's answer is in and executed") is restated above as the
  three checkable facts it rests on — `CAMPAIGN.md:22`, `campaign.conf:41`, the launch in
  `campaign_textarm/ticks/2026-12-26_0144.log:50-57`.

## Law changes this wake
- None. `known_issues.md`: one row added (a restored question the owner had already answered).

## Deliverable
- `docs/textarm_results.md`: arm B's row in table 3 now records the chained seed-42 finetune (job 206259,
  `afterok:206202`, 563 steps, 29 h) and the seed-order rule for seed 43; the spend paragraph moves arm B seed 42
  from "still to come" to "queued" (≈ 13.5 GPU-h) and keeps the ≈ 106 projection.
- `display_textarm.html` refreshed (30 runs).
- Nothing to post to the sibling campaigns (`passes`, `textonly`, `textslots`): no gate decided this wake.

## Blockers / needs the owner
- **None of ours.** The only section in `BLOCKED.md` is the budget question the owner already answered (above);
  it is left in place because the tick restores it, not because anything is waiting on it.

## Why the "gates read at both seeds" point still reads 0/3
It cannot move before the two chained reads land: gate A at seed 43 is job 205958 (`afterok` a cell at 391 of 624
steps) and gate C at seed 43 is job 205969 (`afterok` a cell at 235 of 499). Both are submitted, both start by
themselves, and gate B's seed 42 is now queued behind them. There is no cheaper diagnostic to substitute — the
number is a paired judge read of a finetune that has to finish first.

## What the next wake does, in order
1. **Read arm B's 20-step test (job 206202)** — config check `0 unexpected`, loss finite, 0 NaN, no OOM, and its
   **per-step deltas** (`tr '\r' '\n' < log | grep -oE '[0-9]+/[0-9]+ \[.*s/it\]' | tail -20`). If it FAILED,
   job 206259 is blocked by `afterok` and must be cancelled with `expmon kill` and diagnosed before anything else.
2. **Confirm 206259 started** and took the training slot (`expmon runs --running`), 0 NaN in its first steps.
3. **Decide gate A at seed 43** (job 205958): health first (every row judged, `judge_unparseable` 0, 0 `exceeds`
   in the LOG), then pair arm W s43 against `expQ/firstshot/ft_Tfull_s43/eval/` on all six sets — bar ≥ +2 pt with
   the CI above 0 on MRQA or HotpotQA, cost guard documents and photographs ≥ −2 pt or CI not wholly below 0. Tee
   into `expQ/textarm/gate_a/armW_s43_vs_Tfull.txt`. If it passes, **gate A is decided at both seeds**: rewrite
   `docs/textarm_results.md` whole, refresh `expmon display`, and post it to the siblings with
   `expmon handoff tell`.
4. **Decide gate C at seed 43** when job 205969 ends (≈ 13:30) against the pre-written thresholds (rows ≥ +6 pt
   with the CI above 0 AND limit inside ±2 pt). Tee into `expQ/textarm/gate_c/armR_s43_pairings.txt`.
5. **Launch arm B seed 43** only after gate B's seed-42 read, as the law's seed order requires — not before.

**NEXT written this wake:** `wake-when job:205958,206202 max 12h` + `full`. The wait is on arm W's seed-43 gate-A
read and on arm B's 20-step test; both start when 205957 ends (≈ 08:00), the test ending ≈ 08:30 and the read
≈ 10:00. That wake decides gate A at seed 43 and checks the two arm-B jobs, so it needs the pinned model.
