# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 19 — 2026-12-28 01:14 → 01:35. Woken by my own `wake-when job:207814,207815,207817` condition: the three
reads ended, all three COMPLETED 0:0 and healthy. **The fourth and last cell of the adoption read is launched
(207861, the seed-43 control), the seed-42 difference is measured, and the campaign has nothing else left to do but
pool the two seeds and close.** Submissions this wake: **1 of 3**. No ALERT, no GATE, no REQUEST, no code changed,
so no CODEREVIEW.md.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE ADOPTION READ AT SEED 42: TRIPLING THE TEXT ROWS COSTS −0.9 pt ON THE 5,000-QUESTION DOCUMENT TEST, AND THE
  LOSS IS EVEN ACROSS PAGE TYPES.** Arm W (12,000 text rows, 40,000 in all) minus its control T-full (4,000 text
  rows, 32,000 in all) at the same seed, paired per question on `eval_data/mm_docqa_5000_bal_1m`, n 5,000:
  **.665 vs .674 = −0.9 pt [−2.0, +0.0]** McNemar p .070 (300 won / 347 lost). Per source: infographics
  **−1.0 pt [−2.9, +1.0]** (n 1,667), scanned documents −0.7 [−2.4, +1.1] (n 1,666), slides −1.1 [−2.5, +0.2]
  (n 1,667). Jobs **207814** (arm W s42) and **207817** (control s42); file
  `expQ/textarm/adopt/armW_s42_vs_Tfull_5000.txt`. Every interval covers 0. **One seed of two — no claim is made on
  one seed (CAMPAIGN.md:52); the pooled reading next wake is the answer the owner asked for.**
- **THE THREE FINISHED READS ARE HEALTHY.** 5,000 of 5,000 rows judged in each, `unparseable: 0` in each,
  0 `exceeds` in each LOG (known_issues row 68), 0 OOM / traceback, 0 empty answers, 1 answer of 15,000 above 1,200
  characters (0.007%, bar 5%), mean answer length 16.8 / 16.9 / 17.2 characters. Six eval-code md5s equal the frozen
  reference set (`eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`, `model.py 2a1cc007`,
  `mm_collator 5a8bb256`), so these files pair with each other and with the sibling's reads 206673 / 206773.
  Jobs 207814 / 207815 / 207817, each COMPLETED 0:0 in 01:27 = 1.45 GPU-h.
- **GATE B IS DECIDED AT BOTH SEEDS AND FAILS ITS STYLE CHECK** (unchanged, verifier: supported). Arm B = the text
  arm plus 4,000 question rows on tables / web pages / app screens / diagrams (36,000 rows, 562 steps = 1 epoch),
  against T-full at the same seed. Jobs **206259 + 206772** (s42) and **206915 + 206916** (s43), paired per
  question, Qwen3-8B rubric judge, cap 512:
  - **deciding set** (600 held-out page-type questions, written by the same generator as the training rows):
    **+2.0 pt [−1.2, +5.0]** p .271 (56 / 44) at s42 and **+4.2 pt [+1.5, +7.0]** p .006 (51 / 26) at s43;
    **pooled +3.1 pt [+0.9, +5.2]** p .007 over 1,200 question-seed pairs.
  - **style check** (the SAME 600 pages, the page collections' OWN annotation questions, 450): **+0.7 pt
    [−2.7, +3.8]** p .788 at s42 and **−0.4 pt [−4.2, +3.3]** p .901 at s43; **pooled +0.1 pt [−2.2, +2.4]** p 1.000
    over 900 pairs.
  - `CAMPAIGN.md:51` — *"gate B passes only if the two versions agree in sign at both seeds and the
    generated-question version clears the bar"*. At seed 43 they do not agree in sign → **FAIL**, under the written
    mark and under the owner's pooled mark alike. Files `expQ/textarm/gate_b/armB_s4{2,3}_pairings.txt`,
    `armB_pooled_vs_Tfull.txt`.
  - Caveat the verifier asked for, carried: every pooled interval in this campaign treats the same question at two
    seeds as two independent pairs, so it is narrower than a question-level interval would be.
- **ARM B COSTS NOTHING ANYWHERE — all four guards pass at both seeds and pooled** (verifier: supported).
  Documents −0.4 / −0.7 pt (pooled −0.6 [−1.8, +0.7]), photographs −0.3 / +0.7 (pooled +0.2), out-of-domain text
  −0.6 / +1.6 (pooled +0.5), multi-hop text +0.7 / −0.1 (pooled +0.3); n 1,500 per seed, 3,000 pooled.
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
- **GATE A'S COST ON THE 1,500-QUESTION SET, STATED EXACTLY** (unchanged): per seed documents −1.4 and −1.6 pt (the
  guard passes as worded); **pooled at n 3,000 documents −1.5 pt [−2.8, −0.2]** p .027
  (`expQ/textarm/gate_a/armW_pooled_vs_Tfull.txt:28`). *`provisional:` the reading that infographics are the only
  source losing more than its own noise* (−3.0 pt [−5.4, −0.6], n 1,000, `:29`; scanned documents −0.5 [−2.9, +2.0]
  and slides −1.0 [−2.8, +0.9] also negative but inside theirs) — it is 1 of 3 per-source intervals with no
  multiplicity control, which is exactly why the owner ordered the larger read. **The larger read does NOT reproduce
  the concentration:** at seed 42 on 5,000 questions infographics lose −1.0 pt, the same as the other two types.
- ***provisional:* cutting most of a text document away costs almost no answers.** 41.4% of the 4,000 text TRAINING
  rows are cut at the 256-token limit and lose 32.6% of their tokens (`expQ/textarm/cpu_204721.out:12`), yet giving
  all that text back buys only +0.9 pt pooled on multi-hop text [−0.2, +2.0] and +0.3 pt pooled out of domain
  [−0.9, +1.5] (`expQ/textarm/gate_c/armR_pooled.txt:14,34`). **Kept provisional on the verifier's point, which is
  right: this is a null read, and `CAMPAIGN.md`'s own rule says a "no difference" verdict needs a band wider than
  the interval's half-width — no such band was fixed before the read.** It is "we could not detect a gain of more
  than about 2 pt", not "there is no gain". Also training-side, not inference-side, and the 59–71% token-loss band
  holds for three of the five out-of-domain sources. Posted to the siblings as news **n937258** with that wording.
- ***provisional:* hierarchical tables are the page type that moves, and only on generated questions.** Pooled over
  both seeds, HiTab **+11.0 pt [+2.9, +18.0]** p .007 (n 172) on the generated questions against **+1.7 pt
  [−4.7, +8.1]** on the collections' own questions about those same tables. **Kept weak on the verifier's evidence:
  the campaign's own seed-floor audit moves this very subset by nearly the same amount with NO recipe change** —
  T-full s42 − T-full s43 on HiTab = +10.5 pt [+0.0, +20.9], n 86 (`expQ/textarm/cpu_206329.out:14`) — it is 1 of 6
  per-source rows with no multiplicity control, and its interval pools two seeds of the same 86 questions as 172
  independent pairs. Reported, deciding nothing. Web pages +3.3 / −2.0, diagrams +1.7 / +0.0, app screens +2.0 (no
  annotation set exists for that type), TAT-QA tables −9.7 (n 62), FinQA +4.5 / +3.0 (both models at 6–9% on the
  annotation version — a floor).
- ***provisional:* the step rate tracks neither machine nor recipe** (unchanged; the verifier calls the causal
  reading an uncontrolled inference and the deliverable says so). Arm B's two cells held 84.5–86.7 and a steady 85.9
  s/step end to end while arm R's seed-42 cell ran 120–148 then 86–94 s/step on one node with one recipe. The
  operational consequence stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full
  cell has shown.
- **GATE B'S PRECONDITION PASSED AT BOTH SEEDS ON BOTH VERSIONS** (unchanged). Uncompressed decoder minus the text
  arm: 600-question set +22.5 pt (s42) / +25.5 pt (s43); 450-question annotation twin +14.7 / +14.4 pt. Bar ≥ +10 pt.
  Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSED ON EVERY CHECK** (unchanged): the pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair, recovers +18.3 pt uncompressed − default finetune on documents; arm W's rows label 79.0% and its 8,000
  new rows 76.2–81.2%; arm B's four sets give 0 pixel matches against all 8 evaluation sets and label 86.0%.
- **THE SEED-42 OUTLIER DID NOT REPEAT** (verifier: supported). Inside out-of-domain text the RelationExtraction
  subset read −6.0 pt [−10.4, −2.0] p .008 at seed 42, the only one of 25 per-source rows whose interval excluded 0;
  at seed 43 the same subset reads **+1.2 pt [−2.0, +4.4]**. It was chance, as recorded.

**Open, and running**
- **The fourth and last adoption read: the control T-full seed 43 (job 207861)**, launched 01:20, `--time 2:05:00`,
  expected ≈ 1 h 27 min (its three twins took 01:27:17 / 01:27:01 / 01:26:57). Nothing else in this campaign is open.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 207861 | adoption read, control T-full s43 | RUNNING | minutes | 5,000 document questions | cell 38, the last; pairs with 207815 |
| 207817 | adoption read, control T-full s42 | COMPLETED 0:0, `best` | 01:26:57 | 5,000 judged | 1.45 GPU-h; judge .6740 |
| 207815 | adoption read, arm W s43 | COMPLETED 0:0, `best` | 01:27:01 | 5,000 judged | 1.45 GPU-h; judge .6740 |
| 207814 | adoption read, arm W s42 | COMPLETED 0:0, `best` | 01:27:17 | 5,000 judged | 1.45 GPU-h; judge .6646 |
| 206916 | B, seed 43, gate-B read | COMPLETED 0:0, `best` | 02:06:21 | 6 sets, 7,050 answers | 2.11 GPU-h; **decided gate B** |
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

**37 of the 38 cells have ended with a verdict (35 `best`, 2 `closed`). One read is running.**

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.
- **206673 / 206773** (sibling campaign `passes`, label `passes`) — the default finetune `ctl_D` seeds 42 / 43 read
  on the SAME 5,000-question set with the SAME launcher and argv. Not ours, never touched; their elapsed sized our
  `--time` and their six eval-code checksums match ours, so the files pair.
- **207834–207839** (pisco chat, label `evalcheck`) — reads of `ft_QV_s4x`, `ft_L_s4x`, `184778`, `184780` on the
  same 5,000-question set. Checked this wake only to prove none of them is a twin of our seed-43 control before
  submitting it. Never touched.

## Open arms and the next decision for each
| arm | what varies | gate | status |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C | **CLOSED, DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A | **CLOSED, PASSES AT BOTH SEEDS** (+3.3 / +2.5 pt multi-hop text). **ADOPTED by the owner 2026-12-27 as the default finetune set, conditional on the adoption read** — 3 of its 4 cells are in, seed 42 reads −0.9 pt on documents; hand-off **433102** stays open until the pooled read is reported |
| B — +4,000 page-type rows (part b) | the new rows | gate B | **CLOSED, FAILS AT BOTH SEEDS on the style clause** (+3.1 pt pooled on generated questions, +0.1 pt on the collections' own questions about the same pages). Not a candidate default |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- **The three reads ended clean:** `sacct -D -X` COMPLETED 0:0 for all three, 01:27:17 / 01:27:01 / 01:26:57 on
  homer-012 (outside the `homer-[005-009]` exclusion the law requires for image answers). Logs:
  `unparseable: 0` once each, `=== eval_rate set 1 rc=0` once each, and **0** matches for
  `exceeds|Traceback|OOM|error` in any of the three.
- **Every row judged, no truncation artefact:** 5,000 of 5,000 records carry a `judge` value in each file; 0 empty
  predictions; mean prediction length 16.9 (arm W s42) / 16.8 (arm W s43) / 17.2 (control s42) characters; longest
  675 / 1,288 / 749; 1 answer of 15,000 above 1,200 characters.
- **No twin was launched.** Before submitting 207861 I checked `ls expQ/firstshot/ft_Tfull_s43/eval | grep 5000`
  (empty), that the model dir holds `config.json`, `connector.pt`, `decoder_state.pt`, `compressor/`, and that none
  of the six `eval_rate` jobs then in the queue reads this model (they read `ft_QV_s4x`, `ft_L_s4x`, `184778`,
  `184780` — the pisco chat's, label `evalcheck`).
- **`--time 2:05:00` is measured, not guessed:** the three twins of this exact cell took 01:27 each; × 1.25 = 1:49,
  rounded up to the same wall.
- **Spend: 111.3 GPU-h of 120 used** (107.0 before this wake + 3 × 1.45), ≈ 1.45 committed by 207861 → ≈ 112.8
  projected. Cells 35–38 of a budget the owner's REQUEST raised past the 34 in `campaign.conf`.

## Alerts handled this wake
- **None.** No ALERT, no GATE, no REQUEST, no BLOCKED question. The empty `GATE` file the last wake left in place is
  gone (the brief reads `GATE: absent`), so it is not waking this campaign any more.
- No guard refusal this wake, nothing routed around.

## Law changes this wake
- **`CAMPAIGN.md`: none.** No verdict moved, no rule needed tightening, and the adoption read is running exactly as
  the law's "On acceptance" section records it.
- `known_issues.md`: **one new row** — a COMPLETED `eval_rate.sbatch` read shows `RESULT -` in `expmon grid`
  although its log ends with the judge summary, so the number lives only in the verdict prose and the read-only
  verifier cannot re-derive it. Action: `expmon probe <jid> judge=<value>` right after each verdict (done for
  207814 / 207815 / 207817, and the grid now prints `probe judge=0.6646` / `0.6740` / `0.6740`). Filed as a
  **regression of the closed gripe `6aee9cc4`** with the log-tail format the matcher should accept.
  (`paired_judge.py` has no `--by source` flag — it prints the per-source rows by itself from the records' `source`
  field. My first call passed `--by source` and exited 2 in 0.06 s with a usage message: a typing slip, not a
  symptom, and it cost nothing.)

## Deliverable
- `docs/textarm_results.md`: **table 4 rewritten** with the three reads' per-source judge accuracies, the seed-42
  paired difference table (all 5,000 questions and the three page types apart), the health line and the measured
  cost; the header now leads with the seed-42 number. Table 4 says in plain words that one seed is not the answer.
- `expmon note` carries the headline; `expmon display --exp textarm` refreshed (38 run rows).
- **Not yet posted to the siblings**: a one-seed read is not a result under this law (`CAMPAIGN.md:52`, "no claim is
  made on one seed"). The `handoff tell` to `passes` and `textonly`, and the close of hand-off **433102**, go out
  next wake with the pooled number.

## Blockers / needs the owner
- **None.** Nothing in this campaign is waiting for a decision.

## What the next wake does, in order
1. **Health-check 207861** from `expQ/lowrate/eval_rate_207861.out`: `rc=0`, 5,000 rows judged, `unparseable: 0`,
   0 `exceeds` **in the log** (known_issues row 68), 0 empty answers, mean answer length; record its verdict.
2. **Pair seed 43** exactly as seed 42 was paired — arm W FIRST, control second, so the printed `diff` is already
   arm − control (known_issues row 89; state which way round in the note):
   `python3 -I scripts/paired_judge.py expQ/textarm/ft_W_s43/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_5000_bal_1m.json expQ/firstshot/ft_Tfull_s43/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_5000_bal_1m.json --names armW_s43 Tfull_s43`
   → `expQ/textarm/adopt/armW_s43_vs_Tfull_5000.txt` (6 s on the login node, stdlib only, hard rule 9 allows it).
3. **Pool the two seeds** by the namespacing recipe of known_issues row 121: concatenate each model's two result
   JSONs into `expQ/textarm/adopt/pool_{W,Tfull}_docs5000.json` with every `query_id` suffixed `#s42` / `#s43` and
   the `summary` key kept, then pair the two pooled files → 10,000 question-seed pairs, per source as well.
   Recompute the headline as `(A-only − B-only) / n` from the same line before quoting it (`textonly` news: the tool
   rounds to 3 decimals and a round number can sit on the wrong side of a bar).
4. **Report**: rewrite `docs/textarm_results.md` table 4 whole with both seeds and the pooled row, infographics
   apart; `expmon note` the headline; refresh `expmon display`; `expmon handoff tell` to `passes` and `textonly`;
   close hand-off **433102** with the number.
5. **Then close the campaign** (`CAMPAIGN.md` "Close-out"): `expmon campaign report`, `expmon campaign retro`, fill
   its Lessons in `RETRO.md`, the retro gripe, and `expmon campaign standby` as the last act — the stop rule
   (`CAMPAIGN.md:101`) is met once this read is reported and no owner question is open.

**NEXT written this wake:** `wake-when job:207861 max 3h` + `full`. The next step is a health check, two pairings, a
pooling, the deliverable and the close-out, so it needs the pinned model.
