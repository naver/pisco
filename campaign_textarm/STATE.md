# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 15 — 2026-12-26 13:50 → 14:20. Woken by the wait condition (`job:205969` ended), no ALERT and no owner
REQUEST. **GATE C IS DECIDED AT BOTH SEEDS: the 4,000 text rows carry the text arm's gain, the text chunk limit
carries nothing measurable.** Two of the campaign's three gates are now read at two seeds. Nothing launched
(0 of 3 submissions): arm B's seed-42 finetune is half-trained with its read already chained, and the law's seed
order holds arm B seed 43 until that read lands.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE C PASSES AT BOTH SEEDS — OF THE TEXT ARM'S TWO CHANGES, THE 4,000 TEXT ROWS CARRY THE GAIN.** Arm R =
  the text arm's rows with the text chunk limit put back at 256 compressor tokens, one factor off. Qwen3-8B rubric
  judge, cap 512, paired per question, n 1,500 per set per seed:
  - **the ROWS alone** (arm R − the default finetune `ft_D`, both at the 256 limit), multi-hop text (HotpotQA,
    10 paragraphs) — .663 vs .578 = **+8.5 pt [+6.5, +10.6]** p .000 (187 won / 59 lost) at seed 42; .669 vs .585 =
    **+8.5 pt [+6.5, +10.5]** p .000 (197 / 70) at seed 43.
  - **the CHUNK LIMIT alone** (T-full − arm R, both with the 4,000 rows) — .675 vs .663 = **+1.1 pt [−0.3, +2.6]**
    p .168 (76 / 59) at seed 42; .676 vs .669 = **+0.7 pt [−1.1, +2.2]** p .485 (88 / 78) at seed 43.
  - The law's pre-written reading (`CAMPAIGN.md:50`) needs rows ≥ +6 pt with the interval above 0 at BOTH seeds AND
    the limit inside ±2 pt: **both hold at both seeds → the rows carry it.** The two pieces sum to the recorded
    T-full − `ft_D` of +9.7 / +9.1 pt; the rows are 88% / 93% of it.
  - **Pooled over the two seeds** (n 3,000 question-seed pairs, ids suffixed `#s42` / `#s43`; reported, no bar):
    rows **+8.5 pt [+7.0, +10.0]** p .000 (384 / 129), limit **+0.9 pt [−0.2, +2.0]** p .134.
  - **Out-of-domain text (MRQA, 6 sources):** rows +1.4 pt [−0.4, +3.1] (s42) / +1.2 pt [−0.7, +3.0] (s43), pooled
    +1.3 pt [+0.0, +2.5] p .048; limit +0.9 pt [−0.8, +2.5] (s42) / −0.2 pt [−1.9, +1.5] (s43), pooled +0.3 pt. The
    whole effect on this set is +2.3 / +1.0 pt, too small to split — nothing is attributed there.
  - **Inside multi-hop text the gain is a bridge-question effect:** rows +9.9 (s42) / +11.1 (s43) pt on the 1,197
    bridge questions, +3.0 / −2.0 pt on the 303 comparison questions; pooled bridge **+10.5 pt [+8.9, +12.2]** vs
    comparison +0.5 pt [−2.0, +3.0]. The limit moves neither (bridge +1.2 pooled, comparison −0.3).
  - Jobs **205804** (seed-42 read) and **205969** (seed-43 read); finetunes 204810 + 205796 (s42) and 205959 (s43).
    Artefacts `expQ/textarm/gate_c/armR_s42_pairings.txt`, `armR_s43_pairings.txt`, `armR_pooled.txt`, pooled inputs
    `gate_c/pool_{R,ftD}_{mrqa,hotpotqa}.json`.
- **THE MOST USEFUL THING GATE C FOUND: cutting most of a text document away costs almost no answers.** 41.4% of
  the 4,000 text training rows ARE cut at the 256-token limit and the out-of-domain sources lose **59 to 71% of
  their tokens** there (gate 0(b), job 204721) — yet giving all that text back buys **+0.9 pt pooled** on multi-hop
  text and **+0.3 pt pooled** out of domain. The limit is far from inert on the INPUT and near-inert on the ANSWERS,
  so leaving it at 256 is nearly free and makes each training step cheaper. Posted to the siblings as news
  **n937258**.
- **Answer length reported beside, as the law requires:** arm R writes **40.4 / 35.3 characters** (multi-hop /
  out-of-domain), the default finetune **24.2 / 24.2**, the text arm 49.5 / 41.2. Arm R's +8.5 pt therefore comes
  with longer answers than its baseline; the number is reported beside that, not corrected for it. (The same judge
  gave arm W a gain while arm W wrote SHORTER answers than its baseline, so length does not simply track score.)
- **ARM R SEED 43 TRAINED AND HEALTHY** — job **205959**, COMPLETED 0:0 18:08:01 homer-008 = **18.1 GPU-h**,
  499/499 steps = 31,936 of 32,000 rows = 1 epoch, 0 NaN / 0 OOM / 0 traceback, config check `5 difference(s),
  0 unexpected -> OK` (`ft_ta_205959.out:103`), last-10 training loss mean **.3764** beside T-full s43's .3676
  (health only), final eval_loss .4841 Rouge-L .7327, 128–131 s/step throughout — the same off-GPU-bound regime as
  its seed-42 twin (`known_issues.md` row 107), not a hang; `--time 26:30:00` held with 8 h to spare.
- **GATE C'S READ WAS HEALTHY** — job **205969**, COMPLETED 0:0 00:48:34 homer-018 = 0.81 GPU-h, both
  `eval_seq set N rc=0`, every row judged on both files (1,500 + 1,500), `judge_unparseable` 0 twice, **0** matches
  for `exceeds` in the log, 0 empty predictions of 3,000, 1 of 3,000 answers over 1,200 characters (0.03%, bar 5%).
  Eval-code md5s equal the frozen reference set (eval_seq a0a2a212, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35,
  judge_mm_docqa 02bc8748, model.py 2a1cc007, paired_judge b1b5135d).
- **GATE A PASSES AT BOTH SEEDS (wake 14, unchanged): tripling the text rows 4,000 → 12,000 buys text accuracy.**
  Arm W − T-full at the same seed: multi-hop text **+3.3 pt [+1.3, +5.2]** p .001 (s42) and **+2.5 pt [+0.9, +4.3]**
  p .005 (s43); out-of-domain text +1.1 pt (s42) and **+2.1 pt [+0.6, +3.6]** (s43), which the law's "MRQA **or**
  HotpotQA" does not need. Pooled multi-hop +2.9 pt [+1.6, +4.2], out-of-domain +1.6 pt [+0.5, +2.8], both seeds
  positive on both sets. Jobs 205797 / 205958.
- **GATE A'S COST, REPORTED AND NOT HIDDEN (unchanged): about 1.5 pt of documents, all of it infographics.** Per
  seed the guard holds as worded (documents −1.4 pt [−3.3, +0.3] and −1.6 pt [−3.5, +0.4]; photographs +0.3 and
  +1.5), but pooled at n 3,000 documents are **−1.5 pt [−2.8, −0.2]** p .027, an interval wholly below 0, entirely
  infographics (−3.0 pt [−5.4, −0.6], n 1,000).
- **AGAINST THE RECIPE A NEW CHAIN WOULD REPLACE (the default finetune `ft_D`), both seeds, unchanged:** arm W gives
  multi-hop text **+12.9 / +11.7 pt**, out-of-domain **+3.4 / +3.1**, documents **+0.3 / +0.6 (flat)**, photographs
  −0.8 / +1.1. **Arm W does NOT meet the campaign's headline target of ≥ +3 pt over `ft_D` on DOCUMENTS**
  (`CAMPAIGN.md:13`) — more text rows buy text, not documents.
- **ARM W SEED 43 TRAINED AND HEALTHY (unchanged)** — job 205957, 13:25:20 = 13.4 GPU-h, 624/624 steps = 39,936 of
  40,000 rows = 1 epoch, 0 NaN / 0 OOM / 0 traceback, config check 6 differences / 0 unexpected, last-10 loss .3498,
  eval_loss .5053 Rouge-L .7255.
- **ARM B'S 20-STEP START-UP TEST PASSED (unchanged)** — job 206202, 00:33:28 = 0.56 GPU-h, 20/20 steps = 1,280 rows,
  config check 7 differences / 0 unexpected (the 7th is the smoke's own `max_steps`, `known_issues.md` row 96), loss
  .5181 → .4804, grad_norm .21–.29, 83.6 s/step read from the bar's own deltas. Plumbing: it decides nothing.
  **Gate 0 is CLOSED for all three arms**, 1.8 GPU-h against the 1.5 budgeted.
- **GATE B'S PASS MARK IS UNSOUND AND IS WITH THE OWNER** (unchanged, `BLOCKED.md` 1, left byte-for-byte). The same
  recipe at two seeds moves gate B's own 600-question deciding set by **+3.0 pt [+0.2, +5.8]**, SE 1.5, 49 won /
  31 lost, McNemar p .057 (job 206329, CPU, 0 GPU-h): seed noise alone reproduces the whole written bar at one seed.
  Recommendation on record: the owner's own 2026-12-24 mark (two seeds pooled ≥ +2 pt, both positive) on the same
  set, 0 extra GPU-hours.
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS ON BOTH VERSIONS OF THE SET** (unchanged). Uncompressed decoder minus
  the text arm: 600-question held-out page-type set **+22.5 pt** (s42) / **+25.5 pt** (s43); the 450-question
  annotation-style twin **+14.7** / **+14.4 pt**. Bar ≥ +10 pt at both seeds. Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSES ON EVERY CHECK (unchanged).** The pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair and recovers +18.3 pt uncompressed − default finetune on documents; 41.4% of the text rows are cut at
  256; arm W's rows label 79.0% and its 8,000 NEW rows 76.2–81.2%; arm B's four new sets give 0 images confirmed by
  pixels against all 8 evaluation sets and label 86.0%.
- **THE BUDGET QUESTION IS CLOSED (unchanged)** — owner REQUEST 2026-12-26 01:28: keep the 120 GPU-hours, run arm B,
  drop arm S; `CAMPAIGN.md:22` carries the drop, `campaign.conf:41` reads `CAMP_MAX_CELLS=34` (set by the owner).
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so): arm R's seed-42 cell ran 120–148 s/step over steps 21–320
  and 86–94 over 321–439, one node, one recipe, restart 0; its seed-43 twin held 128–131 s/step for 18 h; arm W's
  cells hold 75–82. The operational consequence stands whatever the cause: `--time` is sized from the slowest
  regime an arm's OWN full cell has shown.

**Open, and running**
- **Arm B seed 42 — job 206259**, at **229 of 562 steps** (14,656 of 35,968 rows) after 5 h 27, 84–85 s/step,
  ≈ 7 h 47 of steps left → ends ≈ **21:15 today**, far inside `--time 29:00:00`. Loss .3811, grad norm .31, epoch
  0.392, 0 NaN / 0 OOM / 0 traceback, config check `6 difference(s), 0 unexpected -> OK`.
- **Arm B seed 42's gate-B read — job 206772**, chained `afterok:206259`, six sets in one job with the two DECIDING
  ones first so a requeue keeps them: `data/textarm_pagetype_ft_4k_holdout` (600), `…_holdout_annot` (450), then the
  four cost guards (documents, photographs, `CML=4096` MRQA, `TOPK=10` HotpotQA). `--time 2:45:00` from measurement,
  `-p gpu-be --exclude='homer-[005-009]'`. Starts ≈ 21:15, ends ≈ 24:00. **It decides gate B at seed 42.**
- **Arm B seed 43 is NOT submitted on purpose** — the law's seed order: seed 43 follows only once seed 42's deciding
  read shows its interval is not wholly below 0.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206772 | B, seed 42, gate-B read | PENDING (Dependency) | — | 6 sets: 600 / 450 / 1,500 × 4 | `afterok:206259`, `--time 2:45:00` |
| 206259 | B, seed 42, full | RUNNING `gpu` homer-006 | 5 h 27 | 229 of 562 steps = 14,656 of 35,968 rows | healthy, ends ≈ 21:15 today |
| 205959 | R, seed 43, full | COMPLETED 0:0, `best` | 18:08:01 | 499 of 499 steps = 31,936 rows | 18.1 GPU-h, `expQ/textarm/ft_R_s43/model` |
| 205969 | R, seed 43, gate-C read | COMPLETED 0:0, `best` | 00:48:34 | 2 sets, 3,000 answers | 0.81 GPU-h; **gate C decided** |
| 206202 | B, seed 42, 20-step test | COMPLETED 0:0, `best` | 00:33:28 | 20 steps = 1,280 rows | 0.56 GPU-h; plumbing only |
| 205957 | W, seed 43, full | COMPLETED 0:0, `best` | 13:25:20 | 624 of 624 steps = 39,936 rows | 13.4 GPU-h |
| 205958 | W, seed 43, gate-A read | COMPLETED 0:0, `best` | 01:58:05 | 6 sets, 6,865 answers | 2.0 GPU-h; gate A decided |
| 206329 | bar audit, CPU | COMPLETED 0:0, `best` | seconds | 600 paired questions | 0 GPU-h; seed floor on gate B's set +3.0 pt |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h |
| 205960 / 205961 / 205962 | B precondition | COMPLETED 0:0, `best` | 00:23:45 / 00:23:30 / 00:16:41 | 600 + 450 questions each | 1.07 GPU-h; precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 rows | 13.8 GPU-h |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps = 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; 1 of 2 allowed relaunches spent |
| 204972 / 204974 / 204973 / 204963 / 204962 | B, gate-0 and set builds | ended, `best` | 26 / 4 / 4 / 2 min, 50 s | 22,600 images; 100 rows; 800 rows; 450 Q; 5,200 rows | 0 pixel matches; 86.0%; 0 failing rows; `gold_pages_shared=0` |
| 204960 / 204934 / 204827 | W, gate 0(d) | ended (`best`, `best`, `closed`) | seconds / 10 s / 2:30 | 4,000 / 12,000 rows | 79.6% / 79.0%; 204827 superseded |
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
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit, multi-hop text). Arm closed |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **DECIDED, PASS at both seeds** (+3.3 / +2.5 pt multi-hop text; pooled +2.9). Flat on documents vs `ft_D`; −1.5 pt pooled on documents vs T-full, all infographics |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **seed 42 TRAINING** (206259, 229 of 562 steps), read chained (206772). Precondition passes at both seeds on both versions; **its bar is the one open owner question** |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- Both training logs read directly, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'` returns **0** in
  `ft_ta_205959.out` and `ft_ta_206259.out`; config check `0 unexpected` in both (lines 103 / 102); per-step deltas
  `499/499 [18:05:24, 127.90s/it]` (205959) and `228 → 229/562 [5:26:45, 84.17s/it]` (206259).
- Gate-C read 205969: two `eval_seq set N rc=0`, `unparseable: 0` twice, **0** matches for `exceeds` in the log,
  2/2 result files with n = 1500/1500, every row judged, 0 empty predictions, 1 answer over 1,200 characters of
  3,000.
- Pooling checked before it was used: the four new pooled files hold **3,000** records each with **3,000** distinct
  ids, and `paired_judge` reports `n: A 3000, B 3000, paired 3000` on every pooled call.
- Both baselines of gate C are the files already on disk (`expQ/firstshot/ft_D_s4x/eval/`,
  `ft_Tfull_s4x/eval/`), read with the same judge model and prompt (`Qwen/Qwen3-8B` / `rubric`) as arm R — the tool
  refuses a mismatch and did not complain.
- **Spend: about 77 GPU-h of 120 done, about 15 running or queued, ≈ 107 projected** of 120.
- **Cells: 32 launched of CAMP_MAX_CELLS=34.** Exactly the two arm-B seed-43 cells are left, so a pre-authorised
  relaunch of any cell would need a cap raise only the owner can make (flagged below, not yet a question).
  Submissions this wake: **0 of 3** — nothing was due to launch.

## Alerts handled this wake
- None. No ALERT, no REQUEST, no GATE. The verifier's last pass marked 17 claims supported, 2 provisional, 0
  unsupported; of its two provisional items, **gate C is now read at both seeds and is no longer provisional**, and
  the step-rate reading stays marked provisional here and in the deliverable.

## Law changes this wake
- **`CAMPAIGN.md:154` prediction RESOLVED and marked** for gate C: "the 4,000 ROWS carry HotpotQA's +9 pt" is right
  at both seeds (+8.5 / +8.5 against the limit's +1.1 / +0.7), and the second half ("the chunk limit carries at most
  MRQA's +1 to +2 pt") is right in size with a number attached (+0.9 / −0.2, +0.3 pooled). The reason the law gave
  for its first half stays marked WRONG (the 256-token cut does touch 341 of the multi-hop training rows).
- No rule added, relaxed or removed. `campaign.conf` untouched.

## Deliverable
- `docs/textarm_results.md` rewritten whole: **table 2a is now the decided gate C at both seeds** with the pooled
  column the law asks for, the bridge / comparison split, mean answer length beside every score and the "cutting
  most of a text document away costs almost no answers" reading; the bars block, the parts table, table 3 and the
  spend updated; the pooling note now names the gate-C pooled files too.
- `expmon display --exp textarm` refreshed (32 run rows; it still prints "0 results" — `expmon results` has no row
  for this campaign, gripe `a95163a1` already carries it).
- Posted to the siblings (`passes`, `textonly`, `textslots`): news **n937258** — gate C decided at both seeds, with
  the transferable finding (a 256-token text chunk limit is nearly free), proof jobs 205804 / 205969.
- Gripes: +1 on `58298520` (second gate in two wakes whose pooled two-seed read had to be hand-built; concrete
  suggestion: a `--pool` flag that namespaces record ids per input file).

## Blockers / needs the owner
- **`BLOCKED.md` 1 — gate B's pass mark** (unchanged, left byte-for-byte). Recommendation: the owner's own
  2026-12-24 mark (two seeds pooled ≥ +2 pt, both seeds positive) on the same 600-question set, 0 extra GPU-hours.
  Nothing waits on it today: arm B trains until ≈ 21:15 and its read lands around midnight.
- **Not a question yet:** the job counter is exactly consumed by the two arm-B seed-43 cells still owed (32 + 2 =
  34), so any pre-authorised relaunch would need `CAMP_MAX_CELLS` raised — a campaign.conf change only the owner can
  make.

## What the next wake does, in order
1. **When job 206772 lands (≈ midnight): read gate B at seed 42.** Health first (every row judged,
   `judge_unparseable` 0, 0 `exceeds` in the LOG, answers at the cap), then pair arm B s42 against
   `expQ/firstshot/ft_Tfull_s42/eval/` on BOTH versions of the held-out page-type set — the law needs them to agree
   in sign — plus the four cost guards (documents, photographs, MRQA, HotpotQA), teeing into
   `expQ/textarm/gate_b/armB_s42_pairings.txt`.
2. **Then launch arm B seed 43** (finetune + its chained read, the campaign's last two cells, 32 + 2 = 34) unless
   the seed-42 interval on the deciding set is wholly below 0, in which case the law closes the arm at one seed.
   `--time` for the finetune from arm B's OWN full cell: 206259 is holding 84–88 s/step, so 562 × 88 × 1.25 ≈ 17 h —
   re-read its final `train_runtime` before sizing.
3. **If the owner answered the gate-B bar question**, write his words into `CAMPAIGN.md` and
   `docs/textarm_results.md` table 2e *before* any arm-B read is paired.
4. The point `gates-read-both-seeds` is now **2/3**; gate B is the last third.

**NEXT written this wake:** `wake-when job:206772 max 12h` + `full`. The wait is on arm B's seed-42 read alone: its
finetune cannot finish before ≈ 21:15 and the read takes ≈ 2 h 45, so the condition should fire around midnight; the
12 h ceiling covers a slow queue. If the finetune fails instead, the chained read leaves the queue too and the same
condition fires. The step after this wait needs the pinned model: a gate verdict plus the launch of the campaign's
last two cells.
