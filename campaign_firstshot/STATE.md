# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 9 — 2026-12-16 20:40, woken by the owner (`gate,request`). **The owner answered the arm-T
checkpoint: "yes". Arm T is authorised (up to its 55 GPU-h) and starts with ONE finetune — T-full at
seed 42 — exactly as the law's gate-3 order already fixed. Nothing was launched this wake: the two arm-T
launchers do not exist and the loop may not write them (53 and 69 lines against a 40-line patch cap), so
they went to the project's chat as hand-off `aedef7`.** No GPU spent, 0 of 3 submissions used.
Everything below is re-derivable from `expmon grid firstshot`, the jobs named and the saved files named.

## What this wake did
1. **Executed the owner REQUEST** of 2026-12-16 20:14 and 20:15 (two blocks, the same answer twice:
   `yes` to "Should arm T run — and is it still worth 55 GPU-hours?"). Recorded in the ledger
   (`expmon note --exp firstshot`), in `CAMPAIGN.md` ("Owner checkpoint" now reads PASSED with the date
   and the reading), and here; then deleted `REQUEST` and the answered `BLOCKED.md`. The empty `GATE`
   file of the same minute carries no instruction and is left in place (same as sibling lowrate).
2. **Read what "yes" means from the law, not from the options list.** Gate 3 already prescribes the
   order: *T-full seed 42 runs ALONE first* and the other three T finetunes run only if the 4,000 extra
   text rows moved text at all. That is the staging the checkpoint's recommended option A described, so
   there is nothing left to ask: arm T runs, staged, inside 55 GPU-h.
3. **Filed hand-off `aedef7` to the pisco chat** — `scripts/firstshot/ft_T.sbatch`,
   `scripts/firstshot/build_init_fs.sbatch` and the law's zero-GPU prompt-length pre-check of the 32,000
   arm-T rows at `compressor_max_length` 1,024 (the audit script is shared and the campaign may not edit
   it). The hand-off carries the full recipe, the output paths and the config-check allow list.
4. **Amended the law in one place (a clarification, not a relaxation):** the T config-check allow list
   now names `data.samples`. Arm T trains 32,000 rows against the control's 28,000 — a factor the arms
   table already declares — and without the key `config_check.py` would kill every T cell as UNEXPECTED
   minutes after it starts. No other key added.
5. **Repaired the one verifier finding that could be repaired this wake** (see "Verifier" below): the
   headline's second known positive now has an interval and a test, plus a split-free form.
6. Added two rows to `known_issues.md`; rewrote the three affected sections of the deliverable
   `docs/firstshot_results.md`; refreshed `expmon display --exp firstshot`.

## TL;DR — where the campaign stands (readable as an email)

**Settled**
- **Part 1 of the owner's question is answered "no" — GATE 2 FAILED at both seeds** (jobs 199747,
  199748, both `closed`). Arm A (the finetune from the new stage 2) minus its control, paired per
  question, judge accuracy on house documents (`mm_docqa_1500_1m`, n 1,500 per seed): **−0.9 pt
  [−2.9, +1.0] p .391** at seed 42 (.6407 vs .6500) and **0.0 pt [−1.9, +2.0] p 1.000** at seed 43
  (.6460 vs .6460, 115 won / 115 lost). Bar: ≥ +3 pt with the CI above 0 at BOTH seeds. The law's
  fallback PARTIAL is unavailable (held-out charts clear +3 pt only at seed 42: +3.2 [+0.6, +5.8] vs
  +1.4 [−1.4, +4.2]).
- **The two named guards hold.** Photos **+0.5 [−1.1, +2.2]** / **+0.2 [−1.6, +1.9]**; text MRQA at
  CML 4096 **−0.6 [−2.3, +1.1]** / **−0.4 [−2.1, +1.2]** (n 1,500 each). **One set loses:** HotpotQA at
  10 paragraphs, **−2.5 [−4.3, −0.7] p .013** and **−2.4 [−4.2, −0.6] p .011** — recorded as a loss
  beside the gate, since the law names MRQA as the text guard.
- **Reported beside the gate:** held-out documents (n 365) **−3.0 [−7.4, +1.6]** / **−0.3 [−4.7, +3.8]**;
  held-out charts (n 500) **+3.2** / **+1.4**.
- **The blocking known positive is recovered, so the gate decides:** on the same 1,500 document
  questions the uncompressed decoder beats the control by **+17.4 pt [+15.1, +19.7]**, McNemar p 0.000,
  309 uncompressed-only vs 48 control-only (bar ≥ +10 pt).
- **Health PASS on every gate-2 file:** both jobs COMPLETED 0:0 (1 h 46 m, 1 h 47 m, homer-018), every
  row judged on every set (1,500 / 1,500 / 365 / 500 / 1,500 / 1,500), `judge_unparseable` **0** on all
  twelve, **0** `exceeds` in either log, at most 2 of 1,500 answers over 1,200 characters (≤ 0.13 %
  against a 5 % bar).
- **The law's dedup second cut changes nothing** (`expQ/firstshot/gate2_tools/cut_overlap.txt`): setting
  aside the 5 house-document and 4 held-out-document questions whose gold page has a pixel match among
  the finetune's training pages moves every difference by ≤ 0.3 pt.
- **THE HEADLINE — better page rebuilding did not become better answers, and its two known positives are
  now both properly backed.** Gate 1 measured the new slots rebuilding **+5.2 pt** more of the very 360
  gold pages these questions ask about; gate 2 measures no answer gain on them. Split by the sign of the
  per-page recall change (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`, re-run this wake): on the
  **202 pages rebuilt BETTER** the answer difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and
  **+3.0 pt [−2.0, +7.9] p .345** (s43) — straddling 0 at both seeds. Known positives on exactly these
  360 questions: (1) the uncompressed decoder scores **+15.6 pt [+10.8, +20.3]** higher; (2) inside the
  control model alone the 180 best-rebuilt pages are answered **+11.7 pt** better than the 180
  worst-rebuilt, now with **[+2.2, +21.7]** (two-sample bootstrap, 2,000 draws) and **permutation
  p .027**; (3) the same control without any hand-chosen split: **r = +0.145, permutation p .0025**
  (point-biserial, page word recall vs the answer being right, n 360). At n 202 the interval is ≈ ±5 pt,
  so a 2–3 pt gain could hide; what is excluded is a gain of the size the recall gain would suggest.
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed
  only** (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15, unchanged).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt
  [+2.8, +7.6]**, 202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out
  dense PDF pages **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported
  only, n 267: pooled **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Arm D and arm A are healthy; the failure is the data's, not the run's.** D (196755, `best`):
  2,489/2,489 steps = 159,296 rows = 1 epoch, 0 NaN in 278 loss points, last-10 loss .856 vs the
  control's .840, task mix within 1.7 pt of plan. Arm A (199247 / 199248, both `best`): 437/437 steps =
  28,000 rows = 1 epoch each, 0 NaN, last-10 loss .3848 / .3892 vs the controls' .392 / .400, config
  check `3 difference(s), 0 unexpected`.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder), arm A seed 42/43
  gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA **23.4 / 22.7**,
  charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set at or near
  the bar. `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and were
  never re-read under this campaign's code; **they cannot be upgraded by this campaign** — CAMPAIGN.md:32
  forbids launching an uncompressed twin on the three house sets (the file name carries no job id, so a
  re-read would overwrite the recorded file campaign longread cites). The document ceiling (.8240) was
  checked verdict-for-verdict on 100 of 1,500 rows (196772).

**Decided this wake**
- **Owner checkpoint PASSED: arm T runs.** The owner's word is `yes` (REQUEST 20:14 + an identical block
  20:15). Authorised: arm T's 55 GPU-h, on top of round 1's spent ≈ 69 of 85. Executed in the law's
  gate-3 order: step 1 = **T-full seed 42 alone** (≈ 13 GPU-h + ≈ 1 for its two text reads); step 2 (the
  frozen twin and seed 43, ≈ 41 GPU-h) only if T-full − arm A seed 42 is above 0 with its CI above 0 on
  MRQA **or** HotpotQA. If not, gate 3 closes as "no training effect to transfer" and ≈ 41 GPU-h are
  saved.

**Open, and waiting on the project's chat (not on the owner)**
- **Hand-off `aedef7`** — `scripts/firstshot/ft_T.sbatch` (blocking: step 1 cannot start without it),
  `scripts/firstshot/build_init_fs.sbatch` (needed only at step 2) and the law's zero-GPU prompt-length
  pre-check of the 32,000 arm-T rows at CML 1,024. Why not the loop: the frozen originals are 53 and 69
  lines against `CAMP_PATCH_LINES=40` (known_issues row; gripe `dfeb99ba`), and
  `scripts/audit_prompt_lengths.py` is a shared file the law forbids editing.
- **What is already on disk for step 1, checked this wake** (so only the launcher is missing): the start
  model `expQ/firstshot/D/model`; the extra rows `data/firstshot_text_ft_4k_teacher` = **4,000 rows with
  teacher labels**, exit 0 (`expQ/firstshot/relabel_text_196440.out`, "merged 1 shards … 4000 rows");
  arm A seed 42's two text baselines, read in job 199747 under today's code
  (`expQ/firstshot/ft_D_s42/eval/…text_mrqa_ood_1500.json` .7120 and `…k10…text_hotpotqa_1500.json`
  .5780). Gate 3's known positive has a today's-code form on HotpotQA (uncompressed .8120 vs control
  .6027 = **+20.9 pt [+18.3, +23.7]**, job 198531, `best`); its MRQA form (.8067) rests on the older
  file and is quoted `provisional:` for that reason.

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
| 198531 | uncompressed decoder, HotpotQA TOPK=10 | COMPLETED 0:0 `best` | judge **.8120**; gate 3's known positive under today's code |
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
- Live sibling jobs, never touched: `qv` 199964, `lowrate` 200117 / 200118 / 200120, another chat's
  198427 and the `mm_rrk_data` / `mm_bench` cells, daemon 195708.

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
| **T-full seed 42 (gate 3 step 1)** | **authorised, blocked on hand-off `aedef7`** | when `ft_T.sbatch` lands: 20-step smoke (≈ 0.4 GPU-h), then the full cell `--dependency afterok`, `--time` from 500 steps × the measured 89.9 s/step × 1.25 ≈ 16 h, then its MRQA + HotpotQA reads vs arm A seed 42 |
| T-frozen / seed 43 (gate 3 step 2) | **not authorised to launch yet** — behind step 1's precondition | read T-full − arm A on text first |

## Health evidence this wake (numbers, not adjectives)
- **No job submitted, none killed, no GPU spent.** Submissions 0 of 3; trainings in flight 0 of 2.
  Disk 4.5 T free (floor 200 G); 8 GPUs free. No guard refusal this wake.
- **Re-run of the headline diagnostic** (`python3 -I expQ/firstshot/gate2_tools/recall_vs_answer.py`,
  login node, stdlib only, 3.4 s, output saved to `…/recall_vs_answer.txt`): every previously reported
  number reproduced unchanged (202 up / 121 down / 37 flat, mean +5.2 pt; −0.5 / +3.0 on the better
  half), and the two new control lines are the ones quoted above. `random.seed(0)`, 2,000 draws per
  resampling, so the file re-derives exactly.
- **Data check for arm T:** `data/firstshot_text_ft_4k_teacher` exists with one 10.1 MB arrow shard and
  the collator's schema (`docs`, `doc_images`, `query`, `mistral_label`, `query_id`); its build log
  (job 196440) ends "4000 rows", exit 0.
- **Law edits this wake, both in `campaign_firstshot/CAMPAIGN.md`:** the Owner-checkpoint bullet records
  the `yes` and the order it implies; the config-check line adds `data.samples` to arm T's allow list
  with the reason. Nothing was weakened: no cap raised, no bar moved, no guard dropped.
- Code written this wake: `expQ/firstshot/gate2_tools/recall_vs_answer.py` only (+30 lines, inside
  "## Patchable"); nothing under `scripts/`, `pisco/`, a sibling campaign's dir or `~/.claude`.

## Verifier (VERIFY.md 2026-12-16_0909: 12 supported, 3 provisional) — what this wake did about each
1. **The recall-versus-answer headline** — the complaint was its second known positive (+11.7 pt) being
   "an unpaired median split with no interval and no paired per-item test". **Fixed**: the split now
   carries a two-sample bootstrap CI **[+2.2, +21.7]** and a label-permutation **p .027**, and a
   split-free form (**r = +0.145, p .0025**, n 360) is reported beside it. A *paired* test does not
   exist for this control by construction — the two halves are different questions — and the file now
   says so in that line. Both controls exclude 0, so the headline's null at n 202 rests on a subset
   that demonstrably registers real differences.
2. **The one-seed −10.7 pt** — stays `provisional:`, as the verifier agreed; nothing can upgrade it but
   a second seed, and seed 43 already contradicts it.
3. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` **permanently for
   this campaign**: re-reading them is forbidden by CAMPAIGN.md:32 (never a twin of the uncompressed
   house reads; the file name carries no job id, so it would overwrite campaign longread's recorded
   file). Recorded here so the next verifier pass stops re-opening it.

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`), `BLOCKED.md` is deleted, and the
  next owner checkpoint in the law is only a re-run of a finished cell or a spend past the budget.
- Blocked on another chat: hand-off **`aedef7`** (the two arm-T launchers + the CML-1024 prompt-length
  audit). `NEXT` is `wake-when handoff:aedef7 max 24h`, so the loop sleeps until that chat is done.
- Still open from before, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the
  shared login's usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching
  `~/.claude`), and gripes `a95163a1` (display renders 0 result rows), `dfeb99ba` (a launcher the law
  tells the wake to write is longer than the patch cap), `2608fddf`, `ce8db7f9`.
