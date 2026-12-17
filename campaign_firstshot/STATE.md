# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 13 — 2026-12-17 14:40, woken because **job 200477 left the queue** (the condition this campaign
asked for). **The wake that read gate 3's precondition and opened step 2.** The seed-42 arm-T finetune
and its two text reads both finished clean; adding 4,000 text-question rows (with a wider training text
chunk) gains **+2.3 pt on MRQA and +9.7 pt on HotpotQA**, so the frozen-vs-trained comparison has
something to measure and the law authorises step 2. Three cells launched (all 3 submissions used,
≈ 27 GPU-h committed). Nothing needs the owner.

## What this wake did
1. **Health-checked T-full seed 42 (job 200476) — PASS.** COMPLETED exit 0, 11:53:38 = 11.9 GPU-h on
   homer-005, **499/499 steps = 31,936 rows = 1 epoch**, 0 NaN in 69 logged loss points, 0 OOM, 0
   traceback, config check `6 difference(s), 0 unexpected`, last-10 training loss .3673 beside the
   control finetune's .392 (health only: different row stream, 499-step schedule), final held-out eval
   loss .4845 / Rouge-L .7639. Verdict `best`.
2. **Read gate 3's precondition, paired, same judge and same eval code on both sides (job 200477).**
   Verdict `best`. Numbers in the TL;DR below.
3. **Launched step 2** — 3 submissions: a 20-step smoke of the frozen path (200695), the full T-frozen
   seed 42 chained `afterok` on it (200696), and T-full seed 43 (200697).
4. **Posted the result to the sibling campaigns** (`expmon handoff tell` → news `n94cf8e`), rewrote the
   gate-3 section of `docs/firstshot_results.md`, refreshed `expmon display --exp firstshot`, and added a
   +1 to gripe `a95163a1` (the display page still shows "0 results + 67 runs").

## TL;DR — where the campaign stands (readable as an email)

**Settled this wake**
- **Gate 3's precondition PASSES at seed 42 — the extra text rows did move text answers**, so the frozen
  twin is worth training. T-full seed 42 minus arm A seed 42, paired per question, Qwen3-8B rubric judge,
  n 1,500 each, 512-token answer cap: **MRQA .7347 vs .7120 = +2.3 pt [+0.6, +3.9], McNemar p .014**
  (107 won / 73 lost); **HotpotQA at 10 paragraphs .6747 vs .5780 = +9.7 pt [+7.6, +11.7], p .000**
  (204 / 59). Both intervals above 0; the law needed one (job 200477).
- **Two declared changes sit inside that gain, not one**: 4,000 text-question training rows added
  (28,000 → 32,000 rows, 1 epoch either way) **and** the training text-chunk limit raised 256 → 1,024
  tokens. Both arms of gate 3 carry both, so gate 3 is unaffected; nothing says which bought the +9.7 pt.
- **Gate 3's blocking known positive is recovered**: on the same 1,500 MRQA questions the uncompressed
  decoder is **+7.2 pt [+4.9, +9.4]** above T-full (.8067 vs .7347), bar ≥ +5 pt. So the pairing registers
  real differences.
- **Health of the read (job 200477)**: COMPLETED exit 0, 54:08 on homer-010, 1,500/1,500 rows judged on
  both sets, `judge_unparseable` 0 on both, 0 `exceeds` in the log, answers over 1,200 characters 0 of
  1,500 (MRQA) and 1 of 1,500 = 0.07 % (HotpotQA) against a 5 % bar.
- **Reported, not claimed:** on MRQA the string-overlap scores move the *other* way (ANLS .487 for T-full
  against .558 for arm A) while the judge moves up — T-full writes longer, sentence-like answers. This is
  why the campaign decides on the judge, never on ANLS or exact match.

**Settled earlier, unchanged (every figure re-derivable from `expmon grid firstshot`)**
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

**Open and running now — gate 3, step 2 (the frozen twin and seed 43)**
- **200695 — 20-step smoke of the FROZEN path** (the one code path no GPU had run). RUNNING on homer-005
  since 14:44. Already clean at the two places it could have failed: the hybrid start model
  `expQ/firstshot/init_T_s42` loaded, and the log prints
  `[pisco] freeze_compressor=True: froze 506 compressor + connector tensors (eval mode kept)`; config
  check `8 difference(s), 0 unexpected`. Wall asked 1:15.
- **200696 — T-frozen seed 42**, 500 steps = 32,000 rows = 1 epoch, PENDING `afterok:200695`. Wall asked
  15:00:00 = the measured 11:53:38 of the same-size T-full run × 1.25.
- **200697 — T-full seed 43**, the seed-43 baseline, RUNNING on homer-012 since 14:44. Identical recipe to
  T-full seed 42 with the seed changed. Wall asked 15:00:00.
- **What is left after these:** T-frozen seed 43, and three MRQA + HotpotQA reads (T-frozen s42, T-full
  s43, T-frozen s43). **Gate 3 passes** if T-frozen − T-full ≥ −2 pt on MRQA **and** on HotpotQA, with no
  interval wholly below 0, at **both** seeds.

## What the next wake must do, in order (woken when 200696 and 200697 leave the queue, ≈ 06:00 on 2026-12-18)
1. **Health-check both finetunes** (`expmon logs 200696` / `200697`): 499/499 steps = 31,936 rows =
   1 epoch, 0 NaN, config check 0 unexpected, last-10 loss beside the control's .392 / .400. For 200696
   additionally, as the law's health bar demands: the `freeze_compressor=True: froze 506 …` line (already
   seen in the smoke) and `expQ/freeze/check_module_move.sh` showing compressor + connector moved 0.0 %
   and the decoder moved > 0. A finetune failing health is `closed "health"` and relaunched once — but
   see the budget warning below before relaunching anything.
2. **Launch, within the 3-submission cap**, in this order of value: (a) the read of T-frozen seed 42
   (gate 3 at seed 42 — the campaign's remaining scientific question), (b) T-frozen seed 43, (c) the read
   of T-full seed 43. The read command, copied from job 200477 (same eval code md5s as arm A, so the files
   pair):
   `expmon launch --exp firstshot --stage T --parent <train jid> --time 2:15:00 --dependency afterok:<train jid> scripts/longdoc/eval_seq.sbatch <MODEL_DIR>/model pisco CML=4096 $PWD/eval_data/text_mrqa_ood_1500 TOPK=10 $PWD/eval_data/text_hotpotqa_1500`
   with `--env MNT=512 --env PX=1003520`.
3. **Read gate 3 at seed 42 as soon as (a) lands**: `scripts/paired_judge.py` T-frozen s42 against T-full
   s42 (.7347 MRQA / .6747 HotpotQA) on both sets, n 1,500 each. Bar: ≥ −2 pt, no CI wholly below 0.
4. Then `expmon verdict`, one `expmon handoff tell`, rewrite the gate-3 table in
   `docs/firstshot_results.md`, refresh `expmon display --exp firstshot`.
5. **When gate 3 is read at both seeds the campaign's stop rule is met** (gate 2 read at both seeds, gate 3
   read): run close-out — `expmon campaign report` → `expmon campaign retro` → fill RETRO.md Lessons →
   `expmon gripe -c retro "RETRO firstshot: …"` → `expmon campaign standby "<why>"`.

## Budget — the one thing that could bite
Arm T is authorised **55 GPU-h** and the plan now commits essentially all of it:

| spent or committed | GPU-h |
|---|---|
| T-full s42 smoke + finetune + its two reads (200475 / 200476 / 200477, all finished) | 13.4 |
| frozen smoke 200695 (asked 1:15) + T-frozen s42 200696 (≈ 12) + T-full s43 200697 (≈ 12) | ≈ 25 |
| still to launch: T-frozen s43 (≈ 12) + three reads (≈ 1 each) | ≈ 15 |
| **total** | **≈ 53 of 55** |

So **there is no room for a relaunch of a failed finetune**: if one fails for any cause, the next wake
writes BLOCKED.md (a spend past the budget is an owner checkpoint by law) rather than relaunching, even
though a transient relaunch is otherwise pre-authorised. Round 1 stands at ≈ 69 of its own 85 GPU-h.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| **200695** | T — 20-step smoke of the FROZEN path, seed 42 | **RUNNING** since 14:44 | froze 506 compressor + connector tensors; config check 8 diffs / 0 unexpected; init model loaded |
| **200696** | **T-frozen seed 42**, 499 steps = 31,936 rows = 1 epoch | PENDING `afterok:200695` | gate 3's own comparison at seed 42 |
| **200697** | **T-full seed 43**, 499 steps = 31,936 rows = 1 epoch | **RUNNING** since 14:44 | the seed-43 baseline; recipe identical to 200476 |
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

**This campaign's own cells: 25 of CAMP_MAX_CELLS 35** (22 before this wake, +3 launched). The brief's
"runs under `--exp firstshot`" count also includes the pisco chat's 42 adopted data-build cells.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running, plus the
  four arm-T config cells **200368-200371**, the two hybrid-init builds **200373 / 200382** and the prompt
  audit **200381** (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: `qv` 199964, another chat's 198427, daemon 195708.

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
| **gate 3 step 2 — T-frozen s42, T-full s43** | **smoke running, both finetunes launched** (200695 / 200696 / 200697) | health, then the paired read of T-frozen s42 vs T-full s42 |
| gate 3 step 2 — T-frozen seed 43 | not launched (3-submission cap used) | launch next wake with the reads |

## Health evidence this wake (numbers, not adjectives)
- **3 of 3 submissions used; 0 jobs killed; 0 GPU-h spent by the wake itself**, ≈ 27 committed by the three
  cells. Trainings in flight **2** of CAMP_MAX_TRAIN 2 (200695 running + 200697 running; 200696 is held on
  a dependency and starts as the smoke ends). Free A100s at launch: 37 cluster-wide, `gpucap land a100 1`
  VERDICT yes, 11 free nodes, personal `gpu` cap 8 with 1 in use by sibling `qv`.
- Disk **3.3 T** free (floor 200 G). Date 2026-12-17, window open to 2027-01-15.
- **No guard refusal that stopped anything.** One refusal, noted and not routed around: a `find /` for the
  campaign.conf path was refused because the search would have read `~/.ssh`; the caps were taken from the
  brief and CAMPAIGN.md instead (3 submissions, 40 patch lines, CAMP_MAX_TRAIN 2).
- Written this wake: `campaign_firstshot/STATE.md`, `campaign_firstshot/NEXT`,
  `docs/firstshot_results.md`, `display_firstshot.html` — all inside "## Patchable" / CAMP_COMMIT_PATHS.
  No code under `pisco/`, `scripts/` (other than running them), a sibling campaign's dir or `~/.claude`
  was touched, so no `--after-commit` was needed on any launch.
- **No CODEREVIEW.md** (no code changed this wake or the previous one).
- **No new symptom for known_issues.md**: nothing failed this wake.

## Verifier (VERIFY.md 2026-12-17_1439: 4 items marked provisional) — what changed
1. **The recall-versus-answer headline** — stays `provisional:` by the law's own rule (a wake-designed
   metric); every figure reproduces in `expQ/firstshot/gate2_tools/recall_vs_answer.txt` with its n and a
   test, and two known positives fire. Unchanged.
2. **The one-seed −10.7 pt** — stays `provisional:`; seed 43 contradicts it and only a replicate could
   change that. Unchanged.
3. **"the failure is the data's, not the run's"** — the verifier accepted the health half and rejected the
   attribution clause. **Fixed this wake**: the bullet above now states the health as fact and marks the
   attribution `provisional:`.
4. **The "good enough" gap table** — every gap reproduces arithmetically from the recorded scores; the
   photos and text ceilings stay `provisional:` **permanently for this campaign** (re-reading them is
   forbidden by CAMPAIGN.md:32). Unchanged, and two gaps are now improved by T-full seed 42.

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`, 2026-12-16 20:14). The next checkpoint
  in the law is a re-run of a finished cell or a spend past the budget — neither is due, but the budget
  table above shows a failed finetune would trigger one.
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's
  usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`), and
  gripes `a95163a1` (+1 added this wake: the display page still renders "0 results + 67 runs"), `dfeb99ba`,
  `2608fddf`, `ce8db7f9`, `4043073a`, `2a79f514`, `9a16487b`.
