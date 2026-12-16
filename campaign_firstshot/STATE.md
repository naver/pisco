# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 — 2026-12-16 09:10 (the declared wait `job:199747,199748` was met: both gate-2 reads ended
COMPLETED 0:0). **Gate 2 is READ at both seeds and it FAILS: the new stage 2 answers no more document
questions. Part 1 of the owner's question is answered "no". Round 1 is finished; nothing is running;
the owner checkpoint before arm T is written and the campaign is waiting on it.**
Everything below is re-derivable from `expmon grid firstshot`, the job logs named and the saved files named.

## What this wake did
1. **Read gate 2** at both seeds: health first, then `scripts/paired_judge.py` on all twelve files against
   the matching control re-reads, then the blocking known positive, then the law's dedup second cut.
   Verdicts recorded on 199747 and 199748 with their numbers.
2. **Built and ran the diagnostic the failure called for** (zero GPU, stdlib only): joined gate 1's
   per-page recall to gate 2's per-question answers and ran the two known-positive controls the law
   demands of a wake-designed metric. `expQ/firstshot/gate2_tools/recall_vs_answer.{py,txt}`.
3. **Rewrote the deliverable** `docs/firstshot_results.md` whole: the gate-2 table, the headline finding,
   the gate-2 prediction marked against what happened, and the 2-pt-bar column.
4. **Wrote `campaign_firstshot/BLOCKED.md`** — the law's owner checkpoint before arm T, with gate 1's
   table, gate 2's table, three options and one recommendation.
5. Posted the result to the sibling campaigns as news `nfe5f01`; added three rows to `known_issues.md`;
   +1'd two open gripes. **No job launched** (0 of 3 submissions), no code outside
   `expQ/firstshot/gate2_tools/` written, no file of another campaign touched.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 2 FAILS at both seeds (jobs 199747, 199748, both `closed`).** Arm A — the finetune started from
  the new stage 2 — minus its control, paired per question, judge accuracy on house documents
  (`mm_docqa_1500_1m`, n 1,500 each seed): **−0.9 pt [−2.9, +1.0] p .391** at seed 42 (.6407 vs .6500) and
  **0.0 pt [−1.9, +2.0] p 1.000** at seed 43 (.6460 vs .6460, 115 questions won / 115 lost). The bar was
  **≥ +3 pt with the CI above 0 at BOTH seeds**. The law's fallback reading PARTIAL is not available
  either: it needs held-out charts ≥ +3 pt with the CI above 0 at both seeds and no guard broken, and
  charts clear it only at seed 42 (+3.2 [+0.6, +5.8] vs +1.4 [−1.4, +4.2]).
- **The two named guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). A guard breaks only at ≤ −1 pt
  with the CI wholly below 0; neither does.
- **One set does lose: HotpotQA at 10 paragraphs, −2.5 pt [−4.3, −0.7] p .013 and −2.4 pt [−4.2, −0.6]
  p .011** (n 1,500 each). Its CI is wholly below 0 at both seeds, so if HotpotQA counts as a text guard
  the text guard breaks there; the law names `text_mrqa_ood_1500` as the text guard and HotpotQA as a
  reported set, so this is recorded as a loss beside the gate, not as the gate's guard.
- **Reported beside the gate:** held-out documents (n 365) **−3.0 pt [−7.4, +1.6]** / **−0.3 pt
  [−4.7, +3.8]**; held-out charts (n 500) **+3.2** / **+1.4** as above.
- **The blocking known positive is recovered, so the gate decides.** On the same 1,500 document questions
  the uncompressed decoder beats the control by **+17.4 pt [+15.1, +19.7]**, McNemar p 0.000, 309
  uncompressed-only vs 48 control-only (bar ≥ +10 pt).
- **Health PASS on every gate-2 file** (both jobs COMPLETED 0:0, 1 h 46 m and 1 h 47 m, homer-018): every
  row judged on every set (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500), `judge_unparseable` **0** on all
  twelve files, **0** `exceeds` in either log, and at most **2 of 1,500** answers over 1,200 characters
  (≤ 0.13 % near the 512-token cap, bar 5 %; mean answer length 10–36 characters per set).
- **The law's dedup second cut changes nothing** (`expQ/firstshot/gate2_tools/cut_overlap.txt`). Setting
  aside the 5 house-document and 4 held-out-document questions whose gold page has a pixel match among the
  finetune's training pages: house documents −0.9 → **−0.9** (s42) and 0.0 → **−0.1** (s43), held-out
  documents −3.0 → **−3.1** and −0.3 → **−0.6**. Every difference moves by ≤ 0.3 pt.
- **THE HEADLINE — better page rebuilding did not become better answers.** Gate 1 measured the new slots
  rebuilding **+5.2 pt** more of the very 360 gold pages these document questions ask about; gate 2
  measures no answer gain on those questions. Splitting those 360 by the sign of the per-page recall
  change (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`): on the **202 pages the new slots rebuild
  BETTER** the answer difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and **+3.0 pt [−2.0, +7.9]
  p .345** (s43) — straddling 0 at both seeds. **Two known positives recover on exactly these 360
  questions**, as the law requires of a wake-designed metric: the uncompressed decoder scores
  **+15.6 pt [+10.8, +20.3]** higher, and inside the control model alone the 180 pages it rebuilds best
  are answered **+11.7 pt** better than the 180 it rebuilds worst. At n 202 the interval is ≈ ±5 pt, so a
  2–3 pt gain could hide; what is excluded is a gain of the size the recall gain would suggest.
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed
  only** (seed 43 gives −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **The gate-2 prediction on record came out half right** (CAMPAIGN.md:138, written before the finetunes
  reported). It said house documents gain, held-out documents gain less or lose, charts do not gain.
  Held-out documents did land below house documents (−3.0 / −0.3 against −0.9 / 0.0) — but **house
  documents did not gain**, so the main clause is wrong and is kept marked; charts gained slightly, also
  against the prediction.
- **Gate 1 (read 2026-12-15, unchanged).** Bar **PASSED**: eval gold pages, page word recall
  **.749 vs .697 = +5.2 pt [+2.8, +7.6]**, 202 up / 121 down, sign p 7.7e-06, n 360 (job 198524, `best`).
  Guard **BROKEN**: held-out dense PDF pages **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, 30 up / 69 down,
  sign p 1.1e-04, n 100 (198525). New page types, reported only, n 267: pooled **+3.7 pt [−0.4, +7.7]
  p .28 — not above 0**; app screens +19.8 [+10.8, +30.3]; charts −15.7 [−22.8, −8.7] (198526).
- **Arm D and arm A are healthy and that is not in doubt.** Arm D (job 196755, `best`): 2,489/2,489 steps
  = 159,296 rows = 1 epoch, 0 NaN in 278 loss points, last-10 loss .856 vs the control's .840, realised
  task mix within 1.7 pt of plan on every task. Arm A (199247 / 199248, both `best`): 437/437 steps =
  28,000 rows = 1 epoch each, 0 NaN in 63 loss points each, last-10 loss .3848 / .3892 vs the controls'
  .392 / .400, config check `3 difference(s), 0 unexpected`, one key differing in the saved config
  (`image_processor_source`). **The failure is the data's, not the run's.**
- **Against the owner's "good enough" bar (within 2 pt of the uncompressed decoder).** Arm A seed 42 / 43
  gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA **23.4 / 22.7**,
  charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set at or near the
  bar. `provisional:` the photos (.7073) and text (.8067) ceilings were never re-read with today's code;
  the document ceiling (.8240) was, verdict for verdict on 100 of 1,500 rows (job 196772).

**Open, and waiting on the owner**
- **Arm T (gate 3), ≈ 55 GPU-h, at the law's owner checkpoint.** `campaign_firstshot/BLOCKED.md` gives
  gate 1's table, gate 2's table and three options: **A (recommended)** run only gate 3's own first step —
  one T-full finetune at seed 42 from the new stage 2 plus its two text reads against arm A seed 42,
  ≈ 14 GPU-h, which closes arm T there if the 4,000 text rows move text nothing; **B** all four T
  finetunes now, ≈ 55 GPU-h; **C** decline and close the campaign, ≈ 71 of 140 GPU-h unspent.
- The checkpoint carries **no T-launcher smoke numbers**, which the law asks for, because the loop cannot
  write those launchers: `scripts/qafreeze/build_init.sbatch` is 69 lines and `ft_qafreeze.sbatch` 53,
  against `CAMP_PATCH_LINES=40`. On a yes the first step is a hand-off to the pisco chat for the two
  files (it wrote `pt_fs.sbatch` / `ft_fs.sbatch` for the same reason before arming). Stated in
  BLOCKED.md; +1'd on gripe `dfeb99ba`.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 199747 | **gate 2 — arm A seed 42, six sets** | COMPLETED 0:0 `closed` | documents **−0.9 pt** [−2.9, +1.0] — MISS; health PASS |
| 199748 | **gate 2 — arm A seed 43, six sets** | COMPLETED 0:0 `closed` | documents **0.0 pt** [−1.9, +2.0] — MISS; **gate 2 FAILS** |
| 199247 | A — first-shot finetune, seed 42 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3848 vs .392 |
| 199248 | A — first-shot finetune, seed 43 | COMPLETED 0:0 `best` | 1 epoch, 0 NaN, loss .3892 vs .400 |
| 198524 | gate 1, bar set, n 360 | COMPLETED 0:0 `best` | **+5.2 pt [+2.8, +7.6]** — PASS |
| 198525 | gate 1, guard, n 100 | COMPLETED 0:0 `closed` | **−7.8 pt [−11.9, −3.6]** — guard BROKEN |
| 198526 | gate 1, new page types, n 267 | COMPLETED 0:0 `closed` | pooled +3.7 [−0.4, +7.7], not above 0 |
| 198529 / 198530 | ctl `ft_P_s42` / `ft_P_s43`, HotpotQA TOPK=10 | COMPLETED 0:0 `closed` | judge **.6027** / **.6087**, n 1,500, 0 unparseable |
| 198531 | uncompressed decoder, HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120** |
| 196755 | **D — the new stage 2** | COMPLETED 0:0 `best` | 2,489/2,489 steps, health PASS on every bar |
| 196772 | no-compression identity probe, 100 document questions | closed | 100/100 verdicts identical, .7900 = .7900 |
| 196756 / 196757 / 196773 | ctl + uncompressed, held-out documents + charts | closed | ctl .6301/.6055 and .3340/.3460; ceilings .7918 / .5420 |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted, `closed` | no GPU spent; resubmitted as 196772 |

**This campaign's own cells: 19 of CAMP_MAX_CELLS 35** (unchanged — this wake launched nothing). The
brief's "61 runs under `--exp firstshot`" counts the pisco chat's 42 adopted data-build cells.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583). None running.
- Live sibling jobs, never touched: `qmem` 199517, `lowrate` 199776 / 199777, another chat's 198427,
  daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none |
| gate 1 — page word recall | **READ: bar PASS +5.2 pt, guard BROKEN −7.8 pt** | none |
| A — two finetunes from D | **trained, health PASS** (199247 / 199248) | none |
| **gate 2 — the decision for part 1** | **READ at both seeds: FAIL** (−0.9 / 0.0 pt on documents) | none. Part 1 is answered "no"; the new stage 2 is **not** a candidate recipe for the pisco chats |
| control reads | **done**, every set including HotpotQA at the right regime | none |
| no-compression ceiling | documents settled (.824); `provisional:` photos .7073 / text .8067 | nothing blocking |
| **T-full / T-frozen (gate 3)** | **at the owner checkpoint**, nothing launched | the owner answers A / B / C in `BLOCKED.md`; on A or B, hand the two launchers to the pisco chat first |

## Health evidence this wake (numbers, not adjectives)
- **Gate-2 evals:** exit 0:0 on both, 1:46:03 and 1:47:26 on homer-018; 6/6 sets `rc=0` in each log;
  12/12 result files with `judge_unparseable` 0 and the full row count; 0 `exceeds` in either log;
  longest answer 1,938 characters, 2 of 1,500 over 1,200 characters at worst.
- **Code md5s of both reads, identical to every control read:** `eval_mm_4b.sh` b46cb720,
  `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py`
  b1b5135d, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/eval_seq.sbatch`
  a0a2a212, `scripts/longdoc/eval_mnt.sbatch` 900ddc3e. Git `7b5d473` at wake start.
- **Sign convention checked before quoting** (new known-issues row): `paired_judge.py A B` prints
  **A − B**, the control was passed first everywhere here, so every arm-A difference above is the printed
  value with its sign flipped.
- **Submissions this wake: 0 of 3.** Trainings in flight 0 of 2. No kill, no patch, no guard refusal.
  Disk 4.9 T free (floor 200 G). 34 GPUs free.
- **Spend, measured:** arm D 32.0 GPU-h + gate-0 smoke 0.4 + control / ceiling reads 6.2 + gate-1 recall
  4.6 + arm A finetunes 21.8 + gate-2 reads **3.6** (1:46:03 + 1:47:26) = **68.6 of round 1's 85**, inside
  budget and round 1 is now complete. Arm T's 55 is outside round 1 and behind the checkpoint.
- **Deliverable:** `docs/firstshot_results.md` rewritten whole (217 lines): the gate-2 table with every
  column naming its metric and direction, the headline split table with its two controls, the 2-pt-bar
  gaps, and the prediction marked against the outcome. `expmon display --exp firstshot` refreshed — it
  still renders 0 result rows (known gripe `a95163a1`, +1'd this wake), so the markdown is the deliverable.

## Why the brief's efficiency line is still not acted on here
The brief measured this loop losing GPU time to the shared login's usage limit and suggests moving the
loop or its co-tenant chats to a login with room (`cc-team usage`, `cc-team <slot> <folder>`). **The wake
may not do it:** hard rule 3 forbids it touching `~/.claude` or any login configuration. Filed as hand-off
**fec1e9** to the pisco chats with the measurement and the two commands; still open. It delays this
campaign but does not block it.

## Blockers / needs the owner
- **`campaign_firstshot/BLOCKED.md` — one question: should arm T run, and is it worth 55 GPU-h now that
  the data question is answered "no"?** Recommendation inside: option A, ≈ 14 GPU-h, one finetune and one
  decision point. NEXT is `waiting-owner`; nothing else in this law is left to launch or decide.
- The ALERT of 2026-12-16 06:56 (the verifier hit its turn cap and did not check wake 7's STATE.md) is
  superseded: every claim of that file is re-derived or replaced here, and the four claims the earlier
  verifier marked `provisional` stay corrected.
- **Gripes this wake:** no new defect met; +1'd `a95163a1` (display renders 0 result rows for a campaign
  whose grid is full of judge numbers) and `dfeb99ba` (a launcher the law tells the wake to write is
  longer than CAMP_PATCH_LINES). Still open from before: `2608fddf`, `ce8db7f9`, the `expmon loops` hang.
