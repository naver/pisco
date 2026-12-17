# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 — 2026-12-18 03:09, woken because **jobs 200696 and 200697 left the queue** (the condition this
campaign asked for). **The wake that health-checked the frozen twin and the seed-43 baseline, proved the
freeze bit-for-bit, and launched the last finetune plus the first two reads.** Both finetunes finished
clean. Three cells launched (all 3 submissions used, ≈ 11 GPU-h committed). Nothing needs the owner.

## What this wake did
1. **Health-checked T-frozen seed 42 (job 200696) — PASS.** COMPLETED exit 0, 9:23:26 = **9.4 GPU-h** on
   homer-005, **499/499 steps = 31,936 rows = 1 epoch**, 0 NaN in 69 logged loss points, 0 OOM, 0
   traceback, config check `7 difference(s), 0 unexpected`, last-10 training loss .3652 beside the control
   finetune's .392 (health only), final held-out eval loss .5800 / Rouge-L .7526. Verdict `best`.
2. **Proved the freeze three ways** (the law's extra health bar for the frozen arm, CAMPAIGN.md:55):
   the log prints `freeze_compressor=True: froze 506 compressor + connector tensors`; the run reports
   **Compressor trainable parameters 0** of 155,978,240 total; and the saved `compressor_state.pt`
   (md5 `a5c6bb02…`) and `connector.pt` (md5 `6b8d9d23…`) are **bit-identical** to the start model
   `expQ/firstshot/init_T_s42` — 2 of 2 files. The *unfrozen* T-full s42 connector has a different md5
   (`f39807f0…`), so the check discriminates. Movement is exactly 0.0 %; the decoder did train (loss
   .5187 → .3652 over the epoch, grad norms .03–.09). **See "What is left" — the law also names
   `expQ/freeze/check_module_move.sh`; it is queued for the next wake, 0 GPU-h.**
3. **Health-checked T-full seed 43 (job 200697) — PASS.** COMPLETED exit 0, 11:53:34 = 11.9 GPU-h on
   homer-012 (T-full s42 took 11:53:38 on homer-005 — 4 s apart), 499/499 steps = 31,936 rows = 1 epoch,
   0 NaN in 69 points, 0 OOM, 0 traceback, config check `6 difference(s), 0 unexpected`, last-10 loss
   .3676 beside the control's .400, final held-out eval loss .5678 / Rouge-L .7481. Verdict `best`.
   Closed the frozen smoke 200695 `closed` (PASS, 0.47 GPU-h).
4. **Launched the three remaining cells** (3 of 3 submissions): T-frozen seed 43 (201138, the last
   finetune), the read of T-frozen s42 (201139 = gate 3 at seed 42) and the read of T-full s43 (201140).
5. Rewrote the gate-3 section of `docs/firstshot_results.md`, refreshed `expmon display --exp firstshot`,
   added a +1 to gripe `551e2846` (no `expmon relaunch <jid>`: copying job 200477's launch line onto two
   new checkpoints took three greps).

## TL;DR — where the campaign stands (readable as an email)

**Settled this wake**
- **Both finetunes are healthy 1-epoch runs** (numbers in "What this wake did" 1 and 3). Nothing in either
  log looks like a bug: 0 NaN, 0 OOM, 0 traceback, config check 0 unexpected, 499/499 steps on both.
- **The freeze works exactly as designed, proven bit-for-bit** (point 2 above): compressor and connector
  moved **0.0 %** (2 of 2 weight files md5-identical to the start model), every trainable weight was in
  the decoder (0 of 155,978,240 trainable parameters in the compressor).
- **Freezing the compressor trains 21 % faster**: 9 h 23 m against 11 h 54 m for the identical 31,936
  rows, because no gradient flows back through the compressor (jobs 200696 vs 200476/200697). Operational
  number, gates nothing.
- **No answer number is read yet at seed 42 or 43** — the three reads are queued/running. Gate 3 is still
  open.

**Settled earlier, unchanged (every figure re-derivable from `expmon grid firstshot`)**
- **Gate 3's precondition PASSES at seed 42 — the extra text rows moved text answers.** T-full s42 minus
  arm A s42, paired per question, Qwen3-8B rubric judge, n 1,500 each, 512-token answer cap: **MRQA
  .7347 vs .7120 = +2.3 pt [+0.6, +3.9], McNemar p .014** (107 won / 73 lost); **HotpotQA at 10 paragraphs
  .6747 vs .5780 = +9.7 pt [+7.6, +11.7], p .000** (204 / 59). Job 200477, `best`.
- **Two declared changes sit inside that gain, not one**: 4,000 text-question training rows added
  (28,000 → 32,000 rows, 1 epoch either way) **and** the training text-chunk limit raised 256 → 1,024
  tokens. Both arms of gate 3 carry both, so gate 3 is unaffected; nothing says which bought the +9.7 pt.
- **Gate 3's blocking known positive is recovered**: on the same 1,500 MRQA questions the uncompressed
  decoder is **+7.2 pt [+4.9, +9.4]** above T-full (.8067 vs .7347), bar ≥ +5 pt.
- **Part 1 of the owner's question is answered "no" — GATE 2 FAILED at both seeds** (199747, 199748, both
  `closed`). Arm A minus its control on house documents (`mm_docqa_1500_1m`, n 1,500 per seed): **−0.9 pt
  [−2.9, +1.0] p .391** at seed 42 (.6407 vs .6500) and **0.0 pt [−1.9, +2.0] p 1.000** at seed 43
  (.6460 vs .6460, 115 won / 115 lost). Bar: ≥ +3 pt with the CI above 0 at BOTH seeds. The law's fallback
  PARTIAL is unavailable (held-out charts clear +3 pt only at seed 42: +3.2 [+0.6, +5.8] vs +1.4
  [−1.4, +4.2]).
- **The two named guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). **One set loses:** HotpotQA at
  10 paragraphs, **−2.5 [−4.3, −0.7] p .013** and **−2.4 [−4.2, −0.6] p .011** — recorded beside the gate,
  since the law names MRQA as the text guard.
- **Reported beside the gate:** held-out documents (n 365) **−3.0 [−7.4, +1.6]** / **−0.3 [−4.7, +3.8]**;
  held-out charts (n 500) **+3.2** / **+1.4**.
- **Gate 2's blocking known positive is recovered:** uncompressed − control on the same 1,500 document
  questions **+17.4 pt [+15.1, +19.7]**, McNemar p .000, 309 / 48 (bar ≥ +10 pt).
- **Health PASS on every gate-2 file:** both jobs COMPLETED 0:0 (1:46, 1:47, homer-018), every row judged
  (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500), `judge_unparseable` 0 on all twelve, 0 `exceeds`, at most
  2 of 1,500 answers over 1,200 characters (≤ 0.13 % against a 5 % bar).
- **The law's dedup second cut changes nothing** (`expQ/firstshot/gate2_tools/cut_overlap.txt`): setting
  aside the 5 house-document and 4 held-out-document questions whose gold page has a pixel match among
  the finetune's training pages moves every difference by ≤ 0.3 pt.
- **THE HEADLINE — better page rebuilding did not become better answers.** Gate 1 measured the new slots
  rebuilding **+5.2 pt** more of the very 360 gold pages these questions ask about; gate 2 measures no
  answer gain on them. Split by the sign of the per-page recall change
  (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`): on the **202 pages rebuilt BETTER** the answer
  difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and **+3.0 pt [−2.0, +7.9] p .345** (s43) —
  straddling 0 at both seeds. Known positives on exactly these 360 questions: (1) the uncompressed decoder
  scores **+15.6 pt [+10.8, +20.3]** higher; (2) inside the control model alone the 180 best-rebuilt pages
  are answered **+11.7 pt** better than the 180 worst-rebuilt, **[+2.2, +21.7]** (two-sample bootstrap,
  2,000 draws), **permutation p .027**; (3) the same control without any hand-chosen split: **r = +0.145,
  permutation p .0025** (point-biserial, n 360). At n 202 the interval is ≈ ±5 pt, so a 2–3 pt gain could
  hide; what is excluded is a gain of the size the recall gain would suggest. (Wake-designed metric: stays
  `provisional:`.)
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed
  only** (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt [+2.8, +7.6]**,
  202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out dense PDF pages
  **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported only, n 267: pooled
  **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Arm D and arm A are healthy runs.** D (196755, `best`): 2,489/2,489 steps = 159,296 rows = 1 epoch,
  0 NaN in 278 loss points, last-10 loss .856 vs the control's .840, task mix within 1.7 pt of plan.
  Arm A (199247 / 199248, both `best`): 437/437 steps = 28,000 rows = 1 epoch each, 0 NaN, last-10 loss
  .3848 / .3892 vs the controls' .392 / .400, config check `3 difference(s), 0 unexpected`, 10:55:48 and
  10:52:31 wall = 89.9 s/step. `provisional:` the gate-2 failure is therefore the data's and not the
  run's — the runs are verified healthy; "the data is the cause" is the remaining reading, not a measured
  alternative that was ruled out.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder), arm A seed 42/43
  gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA **23.4 / 22.7**,
  charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set at or near the
  bar. T-full seed 42 narrows two of them: MRQA to **7.2 pt** and HotpotQA to **13.7 pt**.
  `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and were never re-read
  under this campaign's code; **they cannot be upgraded by this campaign** — CAMPAIGN.md:32 forbids
  launching an uncompressed twin on the three house sets. The document ceiling (.8240) was checked
  verdict-for-verdict on 100 of 1,500 rows (196772).

**Open and running now — gate 3, the last finetune and the first two reads**
- **201138 — T-frozen seed 43**, the campaign's LAST finetune. RUNNING on homer-020 since 03:30, 500 steps
  = 32,000 rows = 1 epoch from `expQ/firstshot/init_T_s43` with `freeze_compressor=true`. Wall asked
  12:00:00 = the measured 9:23:26 of T-frozen s42 × 1.28 (law: measured × 1.25). Expected end ≈ 13:00.
- **201139 — the read of T-frozen seed 42 = GATE 3 AT SEED 42.** PENDING on `gpu-be`. MRQA + HotpotQA
  (TOPK 10), pisco mode, MNT 512 / PX 1003520 / CML 4096, launcher `scripts/longdoc/eval_seq.sbatch`,
  `--exclude=homer-[005-009] --time 2:15:00` — job 200477's launch line with only the model path changed,
  so the two files pair on identical eval-code md5s. Expect ≈ 55 min.
- **201140 — the read of T-full seed 43**, gate 3's seed-43 baseline. PENDING, same launch line.
- **What is left after these:** the read of T-frozen s43, and the 0-GPU-h module-move check. **Gate 3
  passes** if T-frozen − T-full ≥ −2 pt on MRQA **and** on HotpotQA, with no interval wholly below 0, at
  **both** seeds.

## What the next wake must do, in order (woken when 201138, 201139 and 201140 leave the queue, ≈ 13:00)
1. **Read gate 3 at seed 42** — `scripts/paired_judge.py` on T-frozen s42 (201139's two files under
   `expQ/firstshot/ft_Tfrozen_s42/eval/`) against T-full s42 (`expQ/firstshot/ft_Tfull_s42/eval/`,
   .7347 MRQA / .6747 HotpotQA). Bar ≥ −2 pt on both, no CI wholly below 0, n 1,500 each. Health of the
   read first: COMPLETED 0:0, 1,500/1,500 judged on both sets, `judge_unparseable` 0, 0 `exceeds` in the
   LOG, ≤ 5 % of answers at the cap.
2. **Read gate 3's precondition at seed 43** — T-full s43 (201140) against arm A s43
   (`expQ/firstshot/ft_D_s43/eval/`, both files already on disk). The law needs the precondition above 0
   with its CI above 0 on MRQA or HotpotQA at this seed too.
3. **Health-check T-frozen s43 (201138)**: 499/499 steps = 31,936 rows = 1 epoch, 0 NaN, config check
   `7 difference(s), 0 unexpected`, the `froze 506 …` line, last-10 loss beside the control's .400.
4. **Launch, within the 3-submission cap**: (a) the read of T-frozen s43 — the same launch line as 201139
   with the model path `expQ/firstshot/ft_Tfrozen_s43/model`; (b) and (c) the law's named module-move
   check, 0 GPU-h, CPU on `gpu-be --gres=gpu:0`, one job per pair:
   `expmon launch --exp firstshot --stage T --parent 200696 --time 0:20:00 expQ/freeze/check_module_move.sh $PWD/expQ/firstshot/init_T_s42 $PWD/expQ/firstshot/ft_Tfrozen_s42/model`
   and the same for `init_T_s43` / `ft_Tfrozen_s43/model`. It must print compressor + connector moved
   0.0 % and the decoder moved > 0. The md5 identity above already establishes the 0.0 % half; this closes
   the letter of CAMPAIGN.md:55.
5. Then `expmon verdict` on every cell, `expmon handoff tell` with gate 3's headline, rewrite the gate-3
   tables in `docs/firstshot_results.md`, refresh `expmon display --exp firstshot`.
6. **When gate 3 is read at both seeds the campaign's stop rule is met** (CAMPAIGN.md:96: gate 2 read at
   both seeds, gate 3 read): run close-out — `expmon campaign report` → `expmon campaign retro` → fill
   RETRO.md Lessons → `expmon gripe -c retro "RETRO firstshot: …"` → `expmon campaign standby "<why>"`.

## Budget — comfortable again
Arm T is authorised **55 GPU-h**. The frozen finetune costing 9.4 h instead of the budgeted ~12 returned
about 5 h of head-room:

| spent or committed | GPU-h |
|---|---|
| T-full s42 chain, finished (smoke 200475 0.57 + finetune 200476 11.9 + reads 200477 0.9) | 13.4 |
| frozen smoke 200695 (0.47) + T-frozen s42 200696 (9.4) + T-full s43 200697 (11.9), all finished | 21.8 |
| launched this wake: T-frozen s43 201138 (≈ 9.4) + two reads 201139 / 201140 (≈ 0.9 each) | ≈ 11.2 |
| still to launch: the read of T-frozen s43 (≈ 0.9) + two CPU module-move checks (0) | ≈ 0.9 |
| **total** | **≈ 47 of 55** |

**Spent so far: 35.1 GPU-h.** There is now room for one failed *read* to be repeated. A failed *finetune*
still cannot be relaunched inside the budget: that goes to BLOCKED.md as an owner checkpoint (a spend past
the budget), as the law requires. Round 1 stands at ≈ 69 of its own 85 GPU-h.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| **201138** | **T-frozen seed 43**, 500 steps = 32,000 rows = 1 epoch | **RUNNING** homer-020 since 03:30 | the campaign's last finetune; wall 12:00:00 from the measured 9:23:26 |
| **201139** | **read of T-frozen s42 = gate 3 at seed 42**, MRQA + HotpotQA | PENDING `gpu-be` | 200477's launch line, model path changed; pairs on identical eval md5s |
| **201140** | **read of T-full s43**, gate 3's seed-43 baseline | PENDING `gpu-be` | same launch line |
| 200697 | T-full seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:34 = 11.9 GPU-h, last-10 loss .3676 vs .400 |
| 200696 | **T-frozen seed 42** | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 9:23:26 = 9.4 GPU-h; freeze proven bit-for-bit (2 of 2 files md5-identical to init) |
| 200695 | T_smoke — 20 steps of the frozen path | COMPLETED 0:0 `closed` | PASS, 0.47 GPU-h, froze 506 tensors, 7 diffs / 0 unexpected |
| 200477 | T — MRQA + HotpotQA read of T-full s42 | COMPLETED 0:0 `best` | **+2.3 pt** MRQA, **+9.7 pt** HotpotQA vs arm A s42 — precondition PASS |
| 200476 | T — T-full seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, 11:53:38 = 11.9 GPU-h, last-10 loss .3673 |
| 200475 | T_smoke — 20 steps of T-full s42 | COMPLETED 0:0 `closed` | PASS: 7 config diffs / 0 unexpected, 0 NaN, no OOM at 1,024-token chunks, 0.57 GPU-h |
| 199747 | gate 2 — arm A seed 42, six sets | COMPLETED 0:0 `closed` | documents **−0.9 pt** [−2.9, +1.0] — MISS; health PASS |
| 199748 | gate 2 — arm A seed 43, six sets | COMPLETED 0:0 `closed` | documents **0.0 pt** [−1.9, +2.0] — **gate 2 FAILS** |
| 199247 | A — first-shot finetune, seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3848 vs .392, 10:55:48 |
| 199248 | A — first-shot finetune, seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3892 vs .400, 10:52:31 |
| 198524 | gate 1, bar set, n 360 | COMPLETED 0:0 `best` | **+5.2 pt [+2.8, +7.6]** — PASS |
| 198525 | gate 1, guard, n 100 | COMPLETED 0:0 `closed` | **−7.8 pt [−11.9, −3.6]** — guard BROKEN |
| 198526 | gate 1, new page types, n 267 | COMPLETED 0:0 `closed` | pooled +3.7 [−0.4, +7.7], not above 0 |
| 198529 / 198530 | ctl `ft_P_s42` / `ft_P_s43`, HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6027** / **.6087**, n 1,500, 0 unparseable |
| 198531 | uncompressed decoder, HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120**; gate 3's known positive under today's code |
| 196755 | D — the new stage 2 | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | 100/100 verdicts identical, .7900 = .7900 |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts | closed | ctl .6301/.6055 and .3340/.3460; ceilings .7918 / .5420 |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 28 of CAMP_MAX_CELLS 35** (25 before this wake, +3 launched). The brief's
"runs under `--exp firstshot`" count also includes the pisco chat's 42 adopted data-build cells.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running, plus the
  four arm-T config cells **200368-200371**, the two hybrid-init builds **200373 / 200382** and the prompt
  audit **200381** (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: `qv` 199964 / 200735 / 200736, another chat's 198427, daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none |
| **gate 2 — the decision for part 1** | **READ at both seeds: FAIL** | none. Part 1 is answered "no"; the new stage 2 is **not** a candidate recipe for the pisco chats |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); photos .7073 / text .8067 stay `provisional:` by law (no twin allowed) | none — not upgradable here |
| **gate 3 step 1 — T-full seed 42** | **READ: precondition PASSES** (+2.3 MRQA, +9.7 HotpotQA) | none |
| **gate 3 step 2 — T-frozen s42, T-full s43** | **trained, health PASS, freeze proven** (200696 / 200697) | the paired reads are running (201139 / 201140) |
| **gate 3 step 2 — T-frozen seed 43** | **training** (201138) | health, then its read next wake |
| gate 3 — the module-move check named by the law | not run; the md5 identity above covers its 0.0 % half | launch the two CPU cells next wake (0 GPU-h) |

## Health evidence this wake (numbers, not adjectives)
- **3 of 3 submissions used; 0 jobs killed; 0 GPU-h spent by the wake itself**, ≈ 11.2 committed by the
  three cells. Trainings in flight **1** of CAMP_MAX_TRAIN 2. `gpucap land a100 1` VERDICT **yes** before
  the training launch: 6 free nodes, personal `gpu` cap 8 with 1 in use by sibling `qv`.
- Disk **2.6 T** free (floor 200 G). Date 2026-12-18, window open to 2027-01-15.
- **No guard refusal this wake.** Nothing outside "## Patchable" / CAMP_COMMIT_PATHS was written:
  `campaign_firstshot/STATE.md`, `campaign_firstshot/NEXT`, `docs/firstshot_results.md`,
  `display_firstshot.html`. No code under `pisco/` or `scripts/` was edited (only run), so no launch
  needed `--after-commit`.
- Two md5 reads on the login node (42 MB and 1.6 GB weight files, 33 s) — file hashing only, no python,
  no model load, within hard rule 9.
- **No CODEREVIEW.md** (no code changed this wake or the previous one).
- **No new symptom for known_issues.md**: nothing failed this wake.

## Verifier (VERIFY.md 2026-12-17_1439: 6 items marked provisional) — what changed
1. **"the extra text rows did move text answers"** — the verifier noted T-full differs from arm A in TWO
   declared factors (4,000 rows AND compressor_max_length 256 → 1,024), so the gain belongs to the pair.
   **Already stated that way** in the TL;DR and in `docs/firstshot_results.md`; no claim separates them.
   Unchanged.
2. **The recall-versus-answer headline** — stays `provisional:` by the law's own rule (a wake-designed
   metric). Unchanged.
3. **The one-seed −10.7 pt** — stays `provisional:`; seed 43 contradicts it. Unchanged.
4. **"the failure is the data's, not the run's"** — the attribution clause stays `provisional:`; the
   health half is fact. Unchanged.
5. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` permanently for this
   campaign (re-reading them is forbidden by CAMPAIGN.md:32). Unchanged.
6. **"Arm T is ≈ 53 of its 55 GPU-h"** — the verifier was right that 25 + 15 were wall-asks, not
   measurements. **Fixed this wake**: the budget table above is now measured for every finished cell
   (35.1 spent) and the total is ≈ 47 of 55, not 53.

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`, 2026-12-16 20:14). The next
  checkpoint in the law is a re-run of a finished cell or a spend past the budget — neither is due.
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's
  usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`), and
  gripes `551e2846` (+1 this wake: no `expmon relaunch <jid>`), `a95163a1` (the display page renders
  "0 results + 70 runs"), `dfeb99ba`, `2608fddf`, `ce8db7f9`, `4043073a`, `2a79f514`, `9a16487b`.
