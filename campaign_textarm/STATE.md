# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 18 — 2026-12-27 23:14 → 23:30. Woken by the owner (`GATE` + `REQUEST`). **The owner answered BOTH open
questions with "do as recommended", and both answers are executed.** Gate B's pass mark is now the pooled
two-seed form (gate B still FAILS, on the style clause, which no bar touches). Arm W's row set is **adopted as the
default finetune set, conditional on one read**, and that read is running: arm W and its control on the
5,000-question document test. Submissions this wake: **3 of 3** (jobs 207814 / 207815 / 207817); the fourth read
needs the next wake. `REQUEST` executed and deleted; `BLOCKED.md` rewritten to "no open question".

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **THE OWNER ADOPTED ARM W'S ROW SET, CONDITIONAL ON ONE READ** (REQUEST 2026-12-27 23:09, option (iii) of the old
  `BLOCKED.md` 2). Arm W = the question finetune's text rows tripled 4,000 → 12,000, 40,000 rows in all. Before it
  is switched on, this campaign reads arm W at both seeds and its control (the text arm T-full) at both seeds on
  `eval_data/mm_docqa_5000_bal_1m` and reports the document cost **with infographics apart**. Written into
  `CAMPAIGN.md` "On acceptance" and `docs/textarm_results.md` table 4. **The owner, not the wake, switches it on.**
- **GATE B'S PASS MARK IS NOW THE POOLED TWO-SEED FORM** (same REQUEST, option (ii) of the old `BLOCKED.md` 1):
  the two seeds pooled at least +2 pt with both seeds positive — the mark he adopted on 2026-12-24 for documents.
  0 GPU-h. **It changes no verdict**: gate B's deciding set clears it (+3.1 pt pooled; +2.0 and +4.2, both
  positive) and gate B still fails the style clause. Written into `CAMPAIGN.md` "Decision gates".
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
  - `CAMPAIGN.md` — *"gate B passes only if the two versions agree in sign at both seeds and the generated-question
    version clears the bar"*. At seed 43 they do not agree in sign → **FAIL**, under the written mark and under the
    owner's new pooled mark alike.
  - Files `expQ/textarm/gate_b/armB_s42_pairings.txt`, `armB_s43_pairings.txt`, `armB_pooled_vs_Tfull.txt`.
  - Caveat the verifier asked for, carried: every pooled interval here treats the same question at two seeds as two
    independent pairs, so it is narrower than a question-level interval would be.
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
- **GATE A'S COST, STATED EXACTLY** (unchanged): per seed documents −1.4 and −1.6 pt (guard passes as worded);
  **pooled at n 3,000 documents −1.5 pt [−2.8, −0.2]** p .027, of which **infographics are the only source losing
  more than its own noise** (−3.0 pt [−5.4, −0.6], n 1,000) — scanned documents −0.5 pt [−2.9, +2.0] and slides
  −1.0 pt [−2.8, +0.9] are also negative but inside theirs (`expQ/textarm/gate_a/armW_pooled_vs_Tfull.txt`).
  **This is the number the running read re-measures four times more precisely.**
- **THE SEED-42 OUTLIER DID NOT REPEAT** (verifier: supported, with one correction applied here). Inside
  out-of-domain text the RelationExtraction subset read −6.0 pt [−10.4, −2.0] p .008 at seed 42, the only one of
  **25** per-source rows (the previous wake wrote 24) whose interval excluded 0; at seed 43 the same subset reads
  **+1.2 pt [−2.0, +4.4]**. It was chance, as recorded.
- **GATE B'S PRECONDITION PASSED AT BOTH SEEDS ON BOTH VERSIONS** (unchanged). Uncompressed decoder minus the text
  arm: 600-question set +22.5 pt (s42) / +25.5 pt (s43); 450-question annotation twin +14.7 / +14.4 pt. Bar ≥ +10 pt.
  Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSED ON EVERY CHECK** (unchanged): the pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair, recovers +18.3 pt uncompressed − default finetune on documents; arm W's rows label 79.0% and its 8,000
  new rows 76.2–81.2%; arm B's four sets give 0 pixel matches against all 8 evaluation sets and label 86.0%.
- **THE MOST USEFUL THING GATE C FOUND: cutting most of a text document away costs almost no answers.** 41.4% of
  the 4,000 text TRAINING rows are cut at the 256-token limit (`expQ/textarm/cpu_204721.out:12`), yet giving all
  that text back buys +0.9 pt pooled on multi-hop text and +0.3 pt pooled out of domain. *Provisional in one
  respect: the 59–71% token-loss band holds for three of the five out-of-domain training sources, and the test is
  training-side, not inference-side.* Posted to the siblings as news **n937258**.
- **provisional: hierarchical tables are the page type that moves, and only on generated questions.** Pooled over
  both seeds, HiTab **+11.0 pt [+2.9, +18.0]** p .007 (n 172) on the generated questions against **+1.7 pt
  [−4.7, +8.1]** on the collections' own questions about those same tables. **Kept weak on the verifier's evidence:
  the campaign's own seed-floor audit moves this very subset by nearly the same amount with NO recipe change** —
  T-full s42 − T-full s43 on HiTab = +10.5 pt [+0.0, +20.9], n 86 (`expQ/textarm/cpu_206329.out:14`) — it is 1 of 6
  per-source rows with no multiplicity control, and its interval pools two seeds of the same 86 questions as 172
  independent pairs. Reported, deciding nothing. Web pages +3.3 / −2.0, diagrams +1.7 / +0.0, app screens +2.0 (no
  annotation set exists for that type), TAT-QA tables −9.7 (n 62), FinQA +4.5 / +3.0 (both models at 6–9% on the
  annotation version — a floor).
- **provisional: the step rate tracks neither machine nor recipe** (unchanged; the verifier calls the causal reading
  an uncontrolled inference and the deliverable says so). Arm B's two cells held 84.5–86.7 and a steady 85.9 s/step
  end to end while arm R's seed-42 cell ran 120–148 then 86–94 s/step on one node with one recipe. The operational
  consequence stands whatever the cause: `--time` is sized from the slowest regime an arm's OWN full cell has shown.

**Open, and running**
- **The adoption read the owner ordered, 3 of its 4 cells.** Arm W seed 42 (**207814**), arm W seed 43 (**207815**)
  and the control T-full seed 42 (**207817**) are reading `eval_data/mm_docqa_5000_bal_1m` (5,000 balanced document
  questions). The fourth, the control T-full seed 43, is the next wake's first act — this wake's three submissions
  are the cap (`CAMP_MAX_SUBMIT_PER_WAKE=3`). Expected ≈ 1:26 each, ≈ 5.7 GPU-h for the four.

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 207814 | adoption read, arm W s42 | RUNNING | minutes | 5,000 document questions | cell 35; `--time 2:05:00`; pairs with 207817 |
| 207815 | adoption read, arm W s43 | RUNNING | minutes | 5,000 document questions | cell 36; pairs with the s43 control, next wake |
| 207817 | adoption read, control T-full s42 | RUNNING | minutes | 5,000 document questions | cell 37 |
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

**All 34 earlier cells ended with a verdict (32 `best`, 2 `closed`). Three of the four new reads are running.**

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.
- **206673 / 206773** (sibling campaign `passes`, label `passes`) — the default finetune `ctl_D` seeds 42 / 43 read
  on the SAME 5,000-question set with the SAME launcher and argv. Not ours, never touched; their elapsed
  (01:25:50) sized this wake's `--time` and their six eval-code checksums match ours, so the files pair.

## Open arms and the next decision for each
| arm | what varies | gate | status |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C | **CLOSED, DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit) |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A | **CLOSED, PASSES AT BOTH SEEDS** (+3.3 / +2.5 pt multi-hop text). **ADOPTED by the owner 2026-12-27 as the default finetune set, conditional on the running document read** (hand-off **433102** to the pisco chats stays open until that read is reported) |
| B — +4,000 page-type rows (part b) | the new rows | gate B | **CLOSED, FAILS AT BOTH SEEDS on the style clause** (+3.1 pt pooled on generated questions, +0.1 pt on the collections' own questions about the same pages). Not a candidate default. The law's "promising, then ONE repeat" rule does not apply: that rule covers an arm positive but *inside* the 1.2-pt noise band, while arm B's gain is outside it and fails a clause independent of the bar — and arm B's named repeat set `data/textarm_pagetype_ft_4k_holdout2` comes from the SAME generated question file, so it would test the same question style again |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- The three reads were submitted only after checking that **no read of these four models on this set exists**
  (`ls expQ/{textarm/ft_W_s4*,firstshot/ft_Tfull_s4*}/eval/ | grep 5000` → none) and that the four model
  directories are complete (`config.json`, `connector.pt`, `decoder_state.pt`, `compressor/`).
- **The files will pair.** `md5sum eval_mm_4b.sh scripts/eval_mm_docqa.py scripts/judge_mm_docqa.py pisco/model.py
  pisco/mm_collator.py` today = `b46cb720 / ef3c2b35 / 02bc8748 / 2a1cc007 / 5a8bb256`, byte for byte the header of
  the sibling's read `expQ/lowrate/eval_rate_206673.out:2-7` and equal to this campaign's frozen reference set on
  the four files both launchers print.
- **`--time 2:05:00` is measured, not guessed:** 206673 took 01:25:50 on the identical set and launcher
  (`sacct -D -X`); × 1.25 = 1:48; rounded up to the wall the sibling used. Decode time follows answer length and
  these models write the same length on documents — mean prediction 16.1 characters for `ctl_D` on the 5,000
  questions against 16.4 (T-full s42), 16.1 (T-full s43), 15.1 (arm W s42), 15.2 (arm W s43) on the 1,500-question
  document set.
- All three jobs were RUNNING on homer-012 within 3 minutes of submission — outside the `homer-[005-009]` exclusion
  the law requires for image answers.
- **Spend: 107.0 GPU-h of 120 spent, ≈ 5.7 committed by the four reads → ≈ 112.7 projected.** Cells 35–38 of a
  budget the owner's REQUEST raised past the 34 in `campaign.conf`.

## Alerts handled this wake
- No ALERT. `REQUEST` executed in full and deleted; its two answers are recorded in `CAMPAIGN.md`,
  `docs/textarm_results.md` and here.
- **An empty `GATE` file (0 bytes, 2026-12-27 23:09) is left in place.** It was written beside the REQUEST, carries
  no instruction, and the same empty file appeared in the two sibling campaign dirs at the same minute. The law
  tells the wake to delete `REQUEST`, not `GATE`, so it is untouched. If it keeps waking this campaign, the owner
  removes it.
- **One guard refusal, as the law expects me to record rather than respell:** `crontab -l` (I was trying to find
  which script writes `GATE`) was refused by the wake hook — *"hard rule 3: a wake never edits or reads the
  crontab"*. Correct refusal, noted, nothing routed around; the GATE question is left to the owner above.

## Law changes this wake (all three record an owner decision, none is the wake's own)
- `CAMPAIGN.md` "Decision gates": **gate B's bar replaced** by the owner's pooled two-seed mark (REQUEST
  2026-12-27 23:09), with the reason and the fact that no verdict moves.
- `CAMPAIGN.md` "On acceptance": **arm W's row set recorded as ADOPTED, conditional on the document read**, with
  infographics to be stated apart; arm B recorded as not adopted.
- `CAMPAIGN.md` "Budget and caps": **cells ≤ 34 → ≤ 38** by the same REQUEST (the recommendation the owner accepted
  said in writing that it needs cells beyond the 34). **`campaign.conf` still reads `CAMP_MAX_CELLS=34` and the
  wake may not edit it**, so every brief will print "38 of 34" until the owner changes the file. The counter is not
  enforced by the tooling.
- `CAMPAIGN.md` "Stop rule": the campaign now closes when this read is reported, not when the three gates were read.
- `known_issues.md`: unchanged — no new symptom this wake.

## Deliverable
- `docs/textarm_results.md`: header rewritten to lead with the owner's two answers; table 2e closed with his
  decision on the bar (the question is answered, not "left open"); **new table 4** = the adoption read, what it is
  for, the four jobs, the set, the regime, the cost and what will be reported; table 3's spend paragraph updated to
  cells 35–38.
- `BLOCKED.md` rewritten to **"no open question"**, recording both answers and the one thing the owner may want to
  know (the cell counter in `campaign.conf`).
- Hand-off **433102** noted: the read is running, with the three job ids and "do NOT launch a twin".
- Posted to the sibling campaigns as news **n66784c** (arm W adopted, conditional on the running read — do not
  retrain on it until this campaign reports) and **n7ad388** (arm B not adopted, and the lesson: build the
  annotation twin of a generated evaluation set BEFORE the arm trains).
- `expmon display --exp textarm` refreshed (37 run rows; it still prints "0 results" — gripe `a95163a1`).
- Two gripes +1'd: `676ec4a6` (an owner REQUEST raised the cell cap, `campaign.conf` cannot follow, briefs will
  read "38 of 34") and `8e3b5dc6` (a REQUEST written in prose carries no `launch:` lines, so its 4 identical reads
  hit `CAMP_MAX_SUBMIT_PER_WAKE=3` and the 4th costs a whole extra wake out of the shared account quota).

## Blockers / needs the owner
- **None.** Nothing in this campaign is waiting for a decision.

## What the next wake does, in order
1. **Launch the fourth read** — the control T-full seed 43 on `eval_data/mm_docqa_5000_bal_1m`, argv for argv the
   three launched here: `expmon launch --exp textarm --stage ADOPT_T_s43 --env MNT=512 --time 2:05:00 -p gpu-be
   --exclude='homer-[005-009]' scripts/lowrate/eval_rate.sbatch
   /beegfs/scratch/user/hdejean/pisco/expQ/firstshot/ft_Tfull_s43/model pisco PX=1003520
   /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_5000_bal_1m`
2. **Health-check 207814 / 207815 / 207817** from their own logs (`expQ/lowrate/eval_rate_<jid>.out`): `rc=0`,
   5,000 rows judged, `unparseable: 0`, 0 `exceeds` **in the log** (known_issues row 68), 0 empty answers, share at
   the cap, mean answer length; record a verdict for each.
3. **When all four exist, pair them** with `scripts/paired_judge.py`, control FIRST and the sign flipped
   (known_issues row 89): arm W − T-full at each seed on all 5,000 questions and per source (infographics apart
   from scanned documents and slides), then pooled over 10,000 question-seed pairs by the namespacing recipe of
   known_issues row 121 (`query_id` suffixed `#s42` / `#s43`, files under `expQ/textarm/adopt/`).
4. **Report**: rewrite `docs/textarm_results.md` table 4 with the numbers, `expmon note` the headline, refresh
   `expmon display`, post `expmon handoff tell` to the siblings and close hand-off **433102**.
5. **Then close the campaign** (`CAMPAIGN.md` "Close-out"): `expmon campaign report`, `retro`, fill its Lessons,
   the retro gripe, and `expmon campaign standby` — only once the read is reported and no owner question is open.

**NEXT written this wake:** `wake-when job:207814,207815,207817 max 4h` + `full`. The next step is a launch, two
health checks and a pairing, so it needs the pinned model.
