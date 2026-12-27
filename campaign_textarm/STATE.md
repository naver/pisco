# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 20 — 2026-12-28 02:44 → 03:05. Woken by my own `wake-when job:207861` condition. **The last of the four
adoption reads the owner ordered is in, the two seeds are paired and pooled, the deliverable is rewritten, the
siblings are told and hand-off 433102 is closed — so the stop rule (`CAMPAIGN.md:101`) is met and this wake closes
the campaign.** Submissions this wake: **0 of 3**, 0 GPU-h. No ALERT, no GATE, no REQUEST, no code changed, so no
CODEREVIEW.md.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE ANSWER THE OWNER ASKED FOR — TRIPLING THE QUESTION FINETUNE'S TEXT ROWS COSTS NOTHING MEASURABLE ON
  DOCUMENTS.** Arm W (12,000 text rows, 40,000 rows in all) minus its control T-full (4,000 text rows, 32,000 in
  all) at the same seed, paired per question on the 5,000-question set that decides documents in this project
  (`eval_data/mm_docqa_5000_bal_1m`), **pooled over 10,000 question-seed pairs: .6693 vs .6738 = −0.45 pt
  [−1.1, +0.3]** McNemar p .221 (624 won / 669 lost). Per seed **−0.94 pt** (300 / 347, p .070) and **+0.04 pt**
  (324 / 322, p .969). Jobs **207814 / 207815** (arm W) and **207817 / 207861** (control); files
  `expQ/textarm/adopt/armW_s4{2,3}_vs_Tfull_5000.txt`, `armW_pooled_vs_Tfull_5000.txt`.
- **INFOGRAPHICS ARE THE SMALLEST LOSER, NOT THE LARGEST — the earlier reading does not reproduce.** Pooled per
  source: infographics **−0.21 pt [−1.5, +1.1]** (n 3,334), scanned documents −0.42 [−1.6, +0.7] (n 3,332), slides
  −0.72 [−1.8, +0.3] (n 3,334). The 1,500-question read had infographics at −3.0 pt [−5.4, −0.6], the only source
  outside its own noise and the reason the owner ordered this larger read; it was 1 of 3 per-source intervals with
  no multiplicity control on a set whose pooled standard error is 0.77 pt. **No page type's interval excludes 0.**
- **AGAINST THE TEXT GAIN, THE DOCUMENT COST IS ABOUT A SIXTH.** The same two models buy **+2.9 pt pooled on
  multi-hop text** [+1.6, +4.2] (gate A, jobs 205797 / 205958) for −0.45 pt on documents.
- **THE FOURTH READ IS HEALTHY** (job **207861**, control T-full seed 43): COMPLETED 0:0 in 01:26:18 on homer-012 =
  1.44 GPU-h, judge **.6736** (infographics .5057, scans .7485, slides .7666), 5,000 of 5,000 rows judged,
  `unparseable: 0`, `rc=0`, 0 matches for `exceeds` / `Traceback` / `OOM` **in the log** (known_issues row 68),
  0 empty answers, mean answer 17.6 characters, 1 of 5,000 over 1,200 (2 of 20,000 over the four reads). Its six eval-code md5s equal the other three
  reads and the frozen reference set (`eval_mm_4b b46cb720`, `eval_mm_docqa ef3c2b35`, `judge_mm_docqa 02bc8748`,
  `model.py 2a1cc007`, `mm_collator 5a8bb256`, `eval_rate.sbatch 45f94e82`), so the four files pair.
- **GATE B IS DECIDED AT BOTH SEEDS AND FAILS ITS STYLE CHECK** (unchanged). Arm B = the text arm plus 4,000
  question rows on tables / web pages / app screens / diagrams (36,000 rows, 562 steps = 1 epoch), against T-full at
  the same seed. Deciding set (600 held-out page-type questions, same generator as the training rows): **+2.0 pt
  [−1.2, +5.0]** p .271 at s42 and **+4.2 pt [+1.5, +7.0]** p .006 at s43, **pooled +3.1 pt [+0.9, +5.2]** over
  1,200 pairs. Style check (the SAME 600 pages, the collections' OWN questions, 450): +0.7 pt [−2.7, +3.8] and
  −0.4 pt [−4.2, +3.3], **pooled +0.1 pt [−2.2, +2.4]**. `CAMPAIGN.md:51` requires the two versions to agree in sign
  at both seeds; at seed 43 they do not → **FAIL**, under the written mark and the owner's pooled mark alike. Jobs
  **206259 + 206772** (s42), **206915 + 206916** (s43); files `expQ/textarm/gate_b/armB_s4{2,3}_pairings.txt`,
  `armB_pooled_vs_Tfull.txt`.
- **ARM B COSTS NOTHING ANYWHERE** (unchanged). Documents −0.4 / −0.7 pt (pooled −0.6 [−1.8, +0.7]), photographs
  −0.3 / +0.7 (pooled +0.2), out-of-domain text −0.6 / +1.6 (pooled +0.5), multi-hop text +0.7 / −0.1 (pooled +0.3);
  n 1,500 per seed, 3,000 pooled.
- **GATE C PASSES AT BOTH SEEDS — OF THE TEXT ARM'S TWO CHANGES, THE 4,000 TEXT ROWS CARRY THE GAIN** (unchanged).
  Rows alone (arm R − the default finetune `ft_D`) on multi-hop text +8.5 pt [+6.5, +10.6] p .000 (187 / 59) at s42
  and +8.5 pt [+6.5, +10.5] p .000 (197 / 70) at s43; the chunk limit alone (T-full − arm R) +1.1 pt [−0.3, +2.6]
  and +0.7 pt [−1.1, +2.2]. Pooled over 3,000 pairs: rows **+8.5 pt [+7.0, +10.0]**, limit +0.9 pt [−0.2, +2.0].
  Jobs **205804 / 205969**.
- **GATE A PASSES AT BOTH SEEDS: tripling the text rows buys text accuracy** (unchanged). Arm W − T-full at the
  same seed: multi-hop text **+3.3 pt [+1.3, +5.2]** p .001 (s42) and **+2.5 pt [+0.9, +4.3]** p .005 (s43);
  out-of-domain text +1.1 (s42) and **+2.1 pt [+0.6, +3.6]** (s43). Against `ft_D`: multi-hop +12.9 / +11.7,
  out-of-domain +3.4 / +3.1, documents +0.3 / +0.6 (flat). Jobs **205797 / 205958**.
- **GATE A'S COST ON THE 1,500-QUESTION SET, SUPERSEDED BUT KEPT** (unchanged as a reading): per seed documents
  −1.4 and −1.6 pt, **pooled −1.5 pt [−2.8, −0.2]** p .027 (`expQ/textarm/gate_a/armW_pooled_vs_Tfull.txt:28`). The
  5,000-question read above is the one that decides documents in this project and reads −0.45 pt; the two are
  consistent (the smaller set's interval contains the larger set's point estimate).
- **GATE B'S PRECONDITION PASSED AT BOTH SEEDS ON BOTH VERSIONS** (unchanged). Uncompressed decoder minus the text
  arm: 600-question set +22.5 pt (s42) / +25.5 pt (s43); 450-question annotation twin +14.7 / +14.4 pt. Bar ≥ +10 pt.
  Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSED ON EVERY CHECK** (unchanged): the pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair, recovers +18.3 pt uncompressed − default finetune on documents; arm W's rows label 79.0% and its 8,000
  new rows 76.2–81.2%; arm B's four sets give 0 pixel matches against all 8 evaluation sets and label 86.0%.
- **THE SEED-42 OUTLIER DID NOT REPEAT** (unchanged). Inside out-of-domain text the RelationExtraction subset read
  −6.0 pt [−10.4, −2.0] p .008 at seed 42, the only one of 25 per-source rows whose interval excluded 0; at seed 43
  the same subset reads +1.2 pt [−2.0, +4.4]. Chance, as recorded.
- ***provisional:* cutting most of a text document away costs almost no answers.** 41.4% of the 4,000 text TRAINING
  rows are cut at the 256-token limit and lose 32.6% of their tokens (`expQ/textarm/cpu_204721.out:12`), yet giving
  all that text back buys only +0.9 pt pooled on multi-hop text [−0.2, +2.0] and +0.3 pt pooled out of domain
  [−0.9, +1.5] (`expQ/textarm/gate_c/armR_pooled.txt:14,34`). **Stays provisional:** it is a null read and no
  equivalence band was fixed before it, so it means "we could not detect a gain of more than about 2 pt", not
  "there is no gain". Training-side, not inference-side. Posted to the siblings as news **n937258**.
- ***provisional:* hierarchical tables are the page type that moves, and only on generated questions.** Pooled over
  both seeds, HiTab **+11.0 pt [+2.9, +18.0]** p .007 (n 172) on generated questions against **+1.7 pt [−4.7, +8.1]**
  on the collections' own questions about those same tables. **Stays weak:** the campaign's own seed-floor audit
  moves this very subset by nearly as much with NO recipe change (T-full s42 − T-full s43 on HiTab = +10.5 pt
  [+0.0, +20.9], n 86, `expQ/textarm/cpu_206329.out:14`); it is 1 of 6 per-source rows with no multiplicity control
  and its interval counts the same 86 questions at two seeds as 172 independent pairs.
- ***provisional:* the step rate tracks neither machine nor recipe** (unchanged; an uncontrolled observation, not a
  cause). Arm B's two cells held 84.5–86.7 and a steady 85.9 s/step end to end while arm R's seed-42 cell ran
  120–148 then 86–94 s/step on one node with one recipe. The operational consequence stands whatever the cause:
  `--time` is sized from the slowest regime an arm's OWN full cell has shown.
- **Caveat carried on every pooled interval in this campaign:** pooling treats the same question at two seeds as two
  independent pairs, so a pooled interval is narrower than a question-level interval would be.

**Open, and running**
- **(none).** 38 of 38 cells have ended with a verdict (36 `best`, 2 `closed`). Nothing is queued, nothing is left
  to decide, and the campaign goes to standby this wake.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 207861 | adoption read, control T-full s43 | COMPLETED 0:0, `best` | 01:26:18 | 5,000 judged | cell 38, the last; 1.44 GPU-h; judge .6736 |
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

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.
- **206673 / 206773** (sibling campaign `passes`) — the default finetune `ctl_D` seeds 42 / 43 read on the SAME
  5,000-question set with the SAME launcher and argv. Not ours, never touched; their elapsed sized our `--time` and
  their six eval-code checksums match ours, so the files pair.
- **207834–207839** (pisco chat, label `evalcheck`) — reads of `ft_QV_s4x`, `ft_L_s4x`, `184778`, `184780` on the
  same 5,000-question set. Checked only to prove none was a twin of our seed-43 control. Never touched.

## Open arms and the next decision for each
| arm | what varies | gate | status |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C | **CLOSED, DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A | **CLOSED, PASSES AT BOTH SEEDS** (+3.3 / +2.5 pt multi-hop text). **ADOPTED by the owner 2026-12-27**; the condition he attached — the document cost on the 5,000-question test, infographics apart — is read and reported (−0.45 pt pooled, infographics −0.21). Hand-off **433102 closed** with the number |
| B — +4,000 page-type rows (part b) | the new rows | gate B | **CLOSED, FAILS AT BOTH SEEDS on the style clause** (+3.1 pt pooled on generated questions, +0.1 pt on the collections' own questions about the same pages). Not a candidate default |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- **The last read ended clean:** `sacct -D -X` COMPLETED 0:0, 01:26:18 on homer-012 (outside the `homer-[005-009]`
  exclusion the law requires for image answers), `=== eval_rate set 1 rc=0`, `unparseable: 0`, **0** matches for
  `exceeds|Traceback|OOM|Error` in the log, 5,000 of 5,000 records carrying a `judge` value, 0 empty predictions,
  mean prediction 17.6 characters, longest 1,439, 1 above 1,200.
- **The four files pair:** identical six eval-code md5s in all four logs, identical set, identical argv
  (`scripts/lowrate/eval_rate.sbatch MODEL pisco PX=1003520 SET`, `MNT=512`, `gpu-be`), same judge model and prompt
  (`paired_judge.py` refuses a mismatch and did not complain).
- **Pairing direction stated:** arm W's file was passed FIRST in all three pairings, so the printed `diff` is already
  arm − control (known_issues row 89).
- **Pooling recipe:** the two seeds' JSONs concatenated with every `query_id` suffixed `#s42` / `#s43` and the
  `summary` kept → `expQ/textarm/adopt/pool_{W,Tfull}_docs5000.json`, 10,000 records each (known_issues row 121).
  Headline re-derived by hand from the same line: (624 − 669) / 10,000 = **−0.45 pt**, which the tool prints as
  −0.004.
- **Spend: 112.8 GPU-h of 120** (111.3 before this wake + 1.44 for 207861). **Cells 38 of the 38 the owner's
  REQUEST authorised** (`campaign.conf` still reads `CAMP_MAX_CELLS=34`, which the wake may not edit, hard rule 3).
- **0 submissions this wake**, 0 new GPU-h, 2.5 T disk free.

## Alerts handled this wake
- **None.** No ALERT, no GATE, no REQUEST, no BLOCKED question, no guard refusal, nothing routed around.

## Law changes this wake
- **`CAMPAIGN.md`: none.** No verdict moved and no rule needed tightening; the adoption read ran exactly as "On
  acceptance" records it and the stop rule (`CAMPAIGN.md:101`) is now met.
- **`known_issues.md`: none.** No new symptom appeared — the only operation this wake was a health check, three
  pairings and a pooling, all with recipes already in rows 68, 89 and 121.

## Deliverable
- **`docs/textarm_results.md`: table 4 rewritten whole** with all four cells, the two per-seed difference rows, the
  three pooled rows, per source, the health line, the gap to the uncompressed decoder (81.7% on this set, so arm W
  sits 14.8 pt under it) and the compression rate (8 tokens per slot, **107.10 slots per page** measured on this
  exact set by the sibling `passes`, `expQ/passes/armC_slots_per_page.txt`). The document header now leads with the
  pooled answer.
- **`expmon note`** carries the headline; **`expmon display --exp textarm`** refreshed (38 run rows).
- **Posted to the siblings** `passes` and `textonly` as news **ndb15b3** with its proof; **hand-off 433102 closed**
  with the pooled number and an explicit correction that its detail's −1.5 pt document cost is the 1,500-question
  reading, superseded by −0.45 pt on the deciding set.

## Blockers / needs the owner
- **None.** Nothing in this campaign is waiting for a decision. The one thing for the owner to know, not a question:
  `campaign.conf` still reads `CAMP_MAX_CELLS=34` while his REQUEST of 2026-12-27 authorised the four extra cells
  (38 used), so briefs print "38 of 34"; the wake may not edit that file, and the campaign is now in standby, so it
  no longer matters.

## What a successor does
Nothing is owed. The campaign is closed with `expmon campaign standby`; `RETRO.md` carries the lessons and
`docs/textarm_results.md` the four tables. The open scientific threads it did NOT answer, for whoever picks them up:
1. **Arm S's question is parked, not answered** — whether arm W's gain comes from the extra rows or merely from a
   bigger training set (the owner dropped the same-size twin on 2026-12-26 to save 28 GPU-h).
2. **No cell trained arm W's text rows together with arm B's page-type rows**; a combined set is an untested recipe.
3. **Generated questions flatter the generator**: arm B gained +3.1 pt pooled on questions written by the same
   generator as its training rows and +0.1 pt on the page collections' own questions about the same pages. Any
   future arm whose evaluation set is machine-written needs that twin read beside it.

**NEXT written this wake:** `done` — nothing is left to launch or decide, and the campaign is in standby.
