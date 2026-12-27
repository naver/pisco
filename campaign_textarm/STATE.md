# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 17 — 2026-12-27 16:14 → 17:05. Woken by the wait condition (`job:206916` ended), no ALERT and no owner
REQUEST. **Gate B is decided at both seeds and it does NOT pass: the 4,000 page-type question rows raise the
generated-question version of the held-out set (+3.1 pt pooled) and raise nothing on the collections' own questions
about the SAME pages (+0.1 pt pooled), so the law's style clause fails.** All three gates are now read at both
seeds, the stop rule (`CAMPAIGN.md:100`) is met, **no cell is running and none is left to launch** (34 of 34 used,
107.0 of 120 GPU-h spent). Arm W went to the pisco chats as the one candidate default set (hand-off 433102) and to
the owner as one question (`BLOCKED.md` 2). Submissions this wake: **0 of 3**.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE B IS DECIDED AT BOTH SEEDS AND FAILS ITS STYLE CHECK.** Arm B = the text arm plus 4,000 question rows on
  tables / web pages / app screens / diagrams (36,000 rows, 562 steps = 1 epoch), against T-full at the same seed.
  Jobs **206259 + 206772** (s42) and **206915 + 206916** (s43), paired per question, Qwen3-8B rubric judge, cap 512:
  - **deciding set** (600 held-out page-type questions, written by the same generator as the training rows):
    **+2.0 pt [−1.2, +5.0]** p .271 (56 / 44) at s42 and **+4.2 pt [+1.5, +7.0]** p .006 (51 / 26) at s43;
    **pooled +3.1 pt [+0.9, +5.2]** p .007 over 1,200 question-seed pairs.
  - **style check** (the SAME 600 pages, the page collections' OWN annotation questions, 450): **+0.7 pt
    [−2.7, +3.8]** p .788 at s42 and **−0.4 pt [−4.2, +3.3]** p .901 at s43; **pooled +0.1 pt [−2.2, +2.4]** p 1.000
    over 900 pairs.
  - `CAMPAIGN.md:51` — *"gate B passes only if the two versions agree in sign at both seeds and the
    generated-question version clears the bar"*. At seed 43 they do not agree in sign → **FAIL**. Under the law's
    written bar (+3 pt with the interval above 0 at both seeds) it also fails at seed 42; under the owner's
    2026-12-24 pooled mark the generated version alone would clear. **The verdict is the same under both bars, so
    the open owner question on the pass mark no longer changes it.**
  - Files `expQ/textarm/gate_b/armB_s42_pairings.txt`, `armB_s43_pairings.txt`, `armB_pooled_vs_Tfull.txt`.
- **ARM B COSTS NOTHING ANYWHERE — all four guards pass at both seeds and pooled.** Documents −0.4 / −0.7 pt
  (pooled −0.6 [−1.8, +0.7]), photographs −0.3 / +0.7 (pooled +0.2), out-of-domain text −0.6 / +1.6 (pooled +0.5),
  multi-hop text +0.7 / −0.1 (pooled +0.3); n 1,500 per seed, 3,000 pooled.
- **THE PAGE TYPE THAT MOVES IS HIERARCHICAL TABLES, AND IT MOVES ONLY ON GENERATED QUESTIONS.** Pooled over both
  seeds: HiTab **+11.0 pt [+2.9, +18.0]** p .007 (n 172) on the generated questions against **+1.7 pt [−4.7, +8.1]**
  on the collections' own questions about those same tables. Web pages +3.3 / −2.0, diagrams +1.7 / +0.0, app
  screens +2.0 (no annotation set exists for that type), TAT-QA tables −9.7 (n 62), FinQA +4.5 / +3.0 (both models
  at 6–9% on the annotation version — a floor). Reported, deciding nothing.
- **THE SEED-42 OUTLIER DID NOT REPEAT.** Inside out-of-domain text the RelationExtraction subset read −6.0 pt
  [−10.4, −2.0] p .008 at seed 42, the only one of 24 per-source rows outside its noise; at seed 43 the same subset
  reads **+1.2 pt [−2.0, +4.4]**. It was chance, as recorded.
- **ARM B SEED 43 TRAINED AND HEALTHY** — job **206915**, COMPLETED 0:0 13:26:55 homer-006 = **13.45 GPU-h**,
  562/562 steps = 35,968 of 36,000 rows = 1 epoch at 85.88 s/it, config check `6 difference(s), 0 unexpected -> OK`
  (`ft_ta_206915.out:104`), 0 NaN / 0 OOM / 0 traceback, last-10 training loss mean .3695 beside T-full s43's .3676
  (health only), train_loss .3911, final held-out eval_loss .3831. Model `expQ/textarm/ft_B_s43/model`.
- **GATE B'S SEED-43 READ WAS HEALTHY** — job **206916**, COMPLETED 0:0 02:06:21 homer-010 = **2.11 GPU-h**, all six
  `eval_seq set N rc=0` (`expQ/longdoc/eval_seq_206916.out:743,1313,3035,4757,6495,8213`), `unparseable: 0` six
  times, **0** matches for `exceeds` in the log, every row judged (600 / 450 / 1,500 × 4 = 7,050 answers), 0 empty
  answers, 1 of 7,050 over 1,200 characters (0.01%, bar 5%). Six eval-code md5s equal the frozen reference set
  (eval_seq a0a2a212, eval_mnt 900ddc3e, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748,
  model.py 2a1cc007). Mean answer length 12.4 / 25.9 characters on the two page-type sets against T-full s43's
  12.4 / 29.2 — the gain is not a length artefact.
- **GATE C PASSES AT BOTH SEEDS — OF THE TEXT ARM'S TWO CHANGES, THE 4,000 TEXT ROWS CARRY THE GAIN** (unchanged).
  Rows alone (arm R − the default finetune `ft_D`) on multi-hop text +8.5 pt [+6.5, +10.6] p .000 (187 / 59) at s42
  and +8.5 pt [+6.5, +10.5] p .000 (197 / 70) at s43; the chunk limit alone (T-full − arm R) +1.1 pt [−0.3, +2.6]
  and +0.7 pt [−1.1, +2.2]. Pooled over 3,000 pairs: rows +8.5 pt [+7.0, +10.0], limit +0.9 pt [−0.2, +2.0]. Jobs
  **205804** / **205969**.
- **GATE A PASSES AT BOTH SEEDS: tripling the text rows 4,000 → 12,000 buys text accuracy** (unchanged). Arm W −
  T-full at the same seed: multi-hop text **+3.3 pt [+1.3, +5.2]** p .001 (s42) and **+2.5 pt [+0.9, +4.3]** p .005
  (s43); out-of-domain text +1.1 (s42) and **+2.1 pt [+0.6, +3.6]** (s43). Pooled multi-hop +2.9 pt [+1.6, +4.2].
  Against `ft_D`: multi-hop +12.9 / +11.7, out-of-domain +3.4 / +3.1, documents +0.3 / +0.6 (flat). Jobs **205797** /
  **205958**.
- **GATE A'S COST, STATED EXACTLY** (wording tightened this wake after the verifier): per seed documents −1.4 and
  −1.6 pt (guard passes as worded); **pooled at n 3,000 documents −1.5 pt [−2.8, −0.2]** p .027, of which
  **infographics are the only source losing more than its own noise** (−3.0 pt [−5.4, −0.6], n 1,000) — scanned
  documents −0.5 pt [−2.9, +2.0] and slides −1.0 pt [−2.8, +0.9] are also negative but inside theirs
  (`expQ/textarm/gate_a/armW_pooled_vs_Tfull.txt`).
- **THE MOST USEFUL THING GATE C FOUND: cutting most of a text document away costs almost no answers.** 41.4% of
  the 4,000 text TRAINING rows are cut at the 256-token limit (`expQ/textarm/cpu_204721.out:12`), yet giving all
  that text back buys +0.9 pt pooled on multi-hop text and +0.3 pt pooled out of domain. *Provisional in one
  respect: the 59–71% token-loss band holds for three of the five out-of-domain training sources, and the test is
  training-side, not inference-side.* Posted to the siblings as news **n937258**.
- **GATE B'S PRECONDITION PASSED AT BOTH SEEDS ON BOTH VERSIONS** (unchanged). Uncompressed decoder minus the text
  arm: 600-question set +22.5 pt (s42) / +25.5 pt (s43); 450-question annotation twin +14.7 / +14.4 pt. Bar ≥ +10 pt.
  Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSED ON EVERY CHECK** (unchanged): the pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair, recovers +18.3 pt uncompressed − default finetune on documents; arm W's rows label 79.0% and its 8,000
  new rows 76.2–81.2%; arm B's four sets give 0 pixel matches against all 8 evaluation sets and label 86.0%.
- **THE BAR AUDIT IS NOW MOOT FOR EVERY VERDICT** (job 206329, CPU, 0 GPU-h): the same recipe at two seeds moves
  gate B's own 600-question set by +3.0 pt [+0.2, +5.8], SE 1.5. The recommendation stands on record, but gate B
  fails on a clause independent of the bar, so no answer to it changes an outcome. `BLOCKED.md` 1 left
  byte-for-byte — only the owner closes a question.
- **provisional: the step rate tracks neither machine nor recipe** (unchanged; the verifier calls the causal reading
  an uncontrolled inference and the deliverable says so). Arm B's two cells held 84.5–86.7 and a steady 85.9 s/step
  end to end while arm R's seed-42 cell ran 120–148 then 86–94 s/step on one node with one recipe. The operational
  consequence stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **Nothing.** No campaign job is running, pending or queued; nothing in this law is left to launch or decide.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206916 | B, seed 43, gate-B read | COMPLETED 0:0, `best` | 02:06:21 | 6 sets, 7,050 answers | 2.11 GPU-h; **decides gate B** |
| 206915 | B, seed 43, full | COMPLETED 0:0, `best` | 13:26:55 | 562 of 562 steps = 35,968 rows | 13.45 GPU-h, `expQ/textarm/ft_B_s43/model` |
| 206772 | B, seed 42, gate-B read | COMPLETED 0:0, `best` | 02:04:36 | 6 sets, 7,050 answers | 2.08 GPU-h |
| 206259 | B, seed 42, full | COMPLETED 0:0, `best` | 13:22:21 | 562 of 562 steps = 35,968 rows | 13.37 GPU-h |
| 205959 / 205796 / 204810 | R, full cells | COMPLETED (`best`, `best`) + TIMEOUT (`closed`) | 18:08 / 03:20 / 15:00 | 499 of 499 steps per seed | 18.1 + 18.3 GPU-h; 204810 superseded by the 205796 resume |
| 205969 / 205804 | R, gate-C reads | COMPLETED 0:0, `best` | 00:48:34 / 00:58:10 | 2 sets, 3,000 answers each | 1.8 GPU-h; **gate C decided** |
| 205957 / 204936 | W, full cells | COMPLETED 0:0, `best` | 13:25:20 / 13:50:11 | 624 of 624 steps = 39,936 rows | 27.2 GPU-h |
| 205958 / 205797 | W, gate-A reads | COMPLETED 0:0, `best` | 01:58:05 / 02:00:19 | 6 sets, 6,865 answers each | 4.0 GPU-h; **gate A decided** |
| 206329 | bar audit, CPU | COMPLETED 0:0, `best` | seconds | 600 paired questions | 0 GPU-h; seed floor on gate B's set +3.0 pt |
| 206036 / 204974 | B, teacher labels + label check | COMPLETED 0:0, `best` | 00:36:51 / 4 min | 4,000 rows / 100 rows | 0.61 GPU-h; 86.0% |
| 205960 / 205961 / 205962 | B precondition | COMPLETED 0:0, `best` | 00:23:45 / 00:23:30 / 00:16:41 | 600 + 450 questions each | 1.07 GPU-h; PASSES |
| 206202 / 204935 / 204809 | 20-step tests, arms B / W / R | COMPLETED 0:0, `best` | 33:28 / 29:27 / 33:54 | 20 steps = 1,280 rows each | 1.05 GPU-h; plumbing only |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204960 / 204934 / 204827 | W, gate 0(d) | ended (`best`, `best`, `closed`) | seconds / 10 s / 2:30 | 4,000 / 12,000 rows | 79.6% / 79.0%; 204827 superseded |
| 204972 / 204973 / 204963 / 204962 / 204811 / 204723 / 204733 / 204734 / 204721 | G0 and set builds | ended, verdicts recorded | 26 min and under | 22,600 images; 800 rows; 450 Q; 5,200 rows | 0 pixel matches; 0 failing rows; `gold_pages_shared=0`; gate 0 table 1 |

**All 34 cells ended with a verdict (32 `best`, 2 `closed`). None is running.**

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C | **CLOSED, DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A | **CLOSED, PASSES AT BOTH SEEDS** (+3.3 / +2.5 pt multi-hop text). The one candidate default set; with the owner as `BLOCKED.md` 2 and with the pisco chats as hand-off **433102** |
| B — +4,000 page-type rows (part b) | the new rows | gate B | **CLOSED, FAILS AT BOTH SEEDS on the style clause** (+3.1 pt pooled on generated questions, +0.1 pt on the collections' own questions about the same pages). Not a candidate default. **The law's "promising, then ONE repeat" rule (`CAMPAIGN.md:68`) does not apply and its repeat is NOT owed:** that rule covers an arm positive but *inside* the 1.2-pt noise band, while arm B's gain is outside it and fails a clause independent of the bar — and arm B's named repeat set `data/textarm_pagetype_ft_4k_holdout2` comes from the SAME generated question file, so it would test the same question style again and could not resolve the failure |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- Both cells read from their own logs, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'` returns
  **0** in `ft_ta_206915.out`; config check at `:104`; final progress line `562/562 [13:24:26, 85.88s/it]`.
- Read 206916: six `eval_seq set N rc=0`, `unparseable: 0` six times, **0** matches for `exceeds`, every row judged,
  0 empty answers of 7,050, 1 over 1,200 characters, six eval-code md5s equal the frozen reference set.
- The baseline of every pairing is a file already on disk (`expQ/firstshot/ft_Tfull_s43/eval/`), read with the same
  judge model and prompt; `paired_judge.py` refuses a mismatch and did not complain, and reported `n: A …, B …,
  paired …` equal on all six sets (600 / 450 / 1,500 × 4).
- The pooled files were rebuilt from the two seeds' records with ids namespaced `…#s42` / `…#s43` and the pair
  counts come back as 1,200 / 900 / 3,000 — not silently collapsed to one seed.
- **Spend: 107.0 GPU-h of 120 (13 under budget). Cells: 34 of 34, exactly consumed, every one with a verdict.**

## Alerts handled this wake
- None. No ALERT, no REQUEST, no GATE. The verifier's last pass marked 0 claims unsupported and 5 provisional; of
  those, the gate-B one-seed item is now resolved by this wake's read, the arm-W "all of it infographics" wording is
  **corrected** here and in the deliverable to name the one source whose interval excludes 0, and the step-rate and
  token-loss items are retained verbatim as provisional.

## Law changes this wake
- None. No rule added, relaxed or removed; `campaign.conf` untouched. `CAMPAIGN.md:154`'s third prediction ("arm B
  moves documents by less than +3 pt because the page types it adds are not in any evaluation set, and its real
  value is the guard reading") is **MARKED RIGHT at both seeds**: documents moved −0.4 and −0.7 pt.
- One row added to `known_issues.md`: a gain on a generated-question eval set with nothing on the annotation twin of
  the same pages is the generator's style, not knowledge — report both, and never spend the repeat on another block
  of the same generated file.

## Deliverable
- `docs/textarm_results.md` rewritten whole: table 2f now carries gate B at both seeds (six sets × two seeds +
  pooled, the two-condition verdict table, the per-page-type split beside the annotation twin, the answer lengths,
  the health of both cells), the header and the parts table close part (b), table 2e records that the bar question
  is moot, table 3 and the spend paragraph are final, and the operational note names the gate-B pooled files.
- `expmon display --exp textarm` refreshed (34 run rows; it still prints "0 results" — gripe `a95163a1`, +1'd this
  wake with the fact that the campaign finished its whole life with the canonical results table empty).
- Posted to the siblings as news **n0ee7cc**: a generated eval set built from the training rows' own question file
  overstates an arm (+3.1 pt generated vs +0.1 pt annotated, same pages).
- Hand-off **433102** to the pisco chats: arm W as the one candidate default finetune set, recipe pinned, with its
  text gains, its document cost and the statement that no cell trained the two additions together.
- Two gripes filed: the pooling gap (+1 of `58298520`) and the empty results table (+1 of `a95163a1`).

## Blockers / needs the owner
- **`BLOCKED.md` 1 — gate B's pass mark** (unchanged, left byte-for-byte). Now **moot for the verdict**: gate B
  fails its style clause, which is independent of the bar, so it fails under the written +3-pt mark and under the
  recommended pooled mark alike. It stays open because only the owner closes a question.
- **`BLOCKED.md` 2 — NEW this wake: adopt or decline arm W's row set.** The law's opt-in rule
  (`CAMPAIGN.md:81`) sends a passing finetune set to the owner as ONE question with its recipe pinned. Options:
  (i) adopt, (ii) decline, (iii) adopt but first read both trained models on the 5,000-question document test
  (≈ 4 GPU-h, no training) because documents are this change's only cost. **Recommended: (iii)** — it needs one
  cell beyond the 34 the owner allowed, so it cannot start without him.
- **Not a question:** the campaign's science is finished and nothing is left to launch. `expmon campaign disarm` is
  the owner's to run when convenient; the wake has not called `standby`, deliberately, because standby makes every
  later tick a no-op and would stop the owner's REQUEST on the two questions above from ever being executed.

## What the next wake does, in order
1. **If the owner answers `BLOCKED.md` 2 with option (iii):** launch the one read of `ft_W_s42` and `ft_W_s43` on
   `eval_data/mm_docqa_5000_bal_1m` (argv for argv the sibling `passes` reads of that set), which needs
   `CAMP_MAX_CELLS` raised by the owner in the same REQUEST — flag it if the REQUEST does not carry the raise.
2. **If the owner answers (i) or (ii), or closes question 1:** record it, then run the close-out the law names
   (`CAMPAIGN.md:184`) — `expmon campaign report`, `retro`, fill its Lessons, the retro gripe, and leave `disarm`
   and the SYNC.md paste to the owner (hard rule 3).
3. **Otherwise: nothing.** No cell is runnable, no gate is undecided, and every number is in
   `docs/textarm_results.md`. A wake that only re-reads this file is a wake the account pays for.

**NEXT written this wake:** `waiting-owner`. Every gate is read at both seeds, the stop rule is met, all 34 cells
are spent and nothing in this law is launchable: the only things outstanding are the two owner questions in
`BLOCKED.md`, and option (iii) of the new one would need a cell-cap raise only the owner can make.
