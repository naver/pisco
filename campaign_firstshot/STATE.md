# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 — 2026-12-17 00:50, woken because hand-off `aedef7` came back **done**. **The two arm-T
launchers now exist, their pre-checks are clean, and arm T step 1 is LAUNCHED as one three-job chain:
20-step smoke → the T-full seed-42 finetune → its two text reads.** 3 of 3 submissions used, ≈ 16 GPU-h
committed out of arm T's authorised 55. Nothing needs the owner. Everything below is re-derivable from
`expmon grid firstshot`, the jobs named and the files named.

## What this wake did
1. **Read the closed hand-off `aedef7`** (done by the pisco chat, 0 GPU-h) and checked its three deliverables
   myself rather than on its word:
   - `scripts/firstshot/ft_T.sbatch` — reviewed as `diff -u scripts/firstshot/ft_fs.sbatch
     scripts/firstshot/ft_T.sbatch`: it is arm A's finetune launcher with **only** the declared factors
     (the third dataset + `data.samples` 28,000 → 32,000, `collator_kwargs.compressor_max_length` 256 →
     1,024, the `full|frozen` start-model switch, the output/log names). No bar, guard or config check is
     weakened; the overwrite guard, the FACTORS line, the md5 block and the in-run config check are intact.
   - config-only proof: jobs **200368-200371** (full / frozen × s42 / s43) exit 0, `[config_check] 6
     difference(s), 0 unexpected` (full) and `7 … 0 unexpected` (frozen) — i.e. every difference from the
     reference finetune is one of this arm's allow-list keys.
   - the law's zero-GPU prompt-length pre-check: job **200381**, all 32,000 rows through the training
     collator at `compressor_max_length` 1,024 → longest decoder prompt **658** of 1,024, p99 617, median
     566, **0 rows over**. So `decoder_max_length` did NOT have to be raised and both T arms keep 1,024.
   - `expQ/firstshot/init_T_s42` and `init_T_s43` (the frozen twin's start model) are already built and
     checked (job 200382, md5 OK ×4 each, 696 keys, 0 shape mismatch). Needed only at step 2.
2. **Checked that T will pair with arm A**: every shared file has the md5 arm A's cells recorded —
   `ft_mm_4b.sh 2b2a9f00`, `pisco/train.py 6edaec6d`, `pisco/model.py 2a1cc007`, `pisco/mm_collator.py
   5a8bb256`, `pisco/mm_utils.py c3ddfd97`, `eval_mm_4b.sh b46cb720`, `scripts/eval_mm_docqa.py ef3c2b35`,
   `scripts/judge_mm_docqa.py 02bc8748`, `scripts/paired_judge.py b1b5135d`. Git 309a1f8.
3. **Launched the chain** (below). The smoke carries `--after-commit` because the three new files are still
   untracked: it waits on hold until the tick commits them, so no GPU hour runs code that is not in git.
4. Added four rows to `known_issues.md`, filed two gripes (+1 of `4043073a`, +1 of `2a79f514`), rewrote the
   "Gate 3 / arm T" section of the deliverable `docs/firstshot_results.md`, refreshed
   `expmon display --exp firstshot`.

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
- **THE HEADLINE — better page rebuilding did not become better answers.** Gate 1 measured the new slots
  rebuilding **+5.2 pt** more of the very 360 gold pages these questions ask about; gate 2 measures no
  answer gain on them. Split by the sign of the per-page recall change
  (`expQ/firstshot/gate2_tools/recall_vs_answer.txt`): on the **202 pages rebuilt BETTER** the answer
  difference is **−0.5 pt [−5.9, +5.0] p 1.000** (s42) and **+3.0 pt [−2.0, +7.9] p .345** (s43) —
  straddling 0 at both seeds. Known positives on exactly these 360 questions: (1) the uncompressed
  decoder scores **+15.6 pt [+10.8, +20.3]** higher; (2) inside the control model alone the 180
  best-rebuilt pages are answered **+11.7 pt** better than the 180 worst-rebuilt, **[+2.2, +21.7]**
  (two-sample bootstrap, 2,000 draws), **permutation p .027**; (3) the same control without any
  hand-chosen split: **r = +0.145, permutation p .0025** (point-biserial, page word recall vs the answer
  being right, n 360). At n 202 the interval is ≈ ±5 pt, so a 2–3 pt gain could hide; what is excluded is
  a gain of the size the recall gain would suggest.
- `provisional:` the **−10.7 pt [−18.2, −4.1] p .007** on the 121 pages rebuilt *worse* is **one seed
  only** (seed 43: −0.8 pt [−7.4, +5.0]) and is not claimed as a result.
- **Gate 1 (read 2026-12-15).** Bar **PASSED**: eval gold pages **.749 vs .697 = +5.2 pt [+2.8, +7.6]**,
  202 up / 121 down, sign p 7.7e-06, n 360 (198524, `best`). Guard **BROKEN**: held-out dense PDF pages
  **.699 vs .777 = −7.8 pt [−11.9, −3.6]**, n 100 (198525). New page types, reported only, n 267: pooled
  **+3.7 pt [−0.4, +7.7]**; app screens +19.8; charts −15.7 (198526).
- **Arm D and arm A are healthy; the failure is the data's, not the run's.** D (196755, `best`):
  2,489/2,489 steps = 159,296 rows = 1 epoch, 0 NaN in 278 loss points, last-10 loss .856 vs the
  control's .840, task mix within 1.7 pt of plan. Arm A (199247 / 199248, both `best`): 437/437 steps =
  28,000 rows = 1 epoch each, 0 NaN, last-10 loss .3848 / .3892 vs the controls' .392 / .400, config
  check `3 difference(s), 0 unexpected`, 10:55:48 and 10:52:31 wall = **89.9 s/step**.
- **Against the owner's "good enough" bar** (within 2 pt of the uncompressed decoder), arm A seed 42/43
  gap: house documents **18.3 / 17.8 pt**, held-out documents **19.2 / 18.9**, HotpotQA **23.4 / 22.7**,
  charts **17.6 / 18.2**, text **9.5 / 9.2**, photos **1.6 / 2.6** — photos is the only set at or near
  the bar. `provisional:` the photos (.7073) and text (.8067) ceilings come from job 195855 and were
  never re-read under this campaign's code; **they cannot be upgraded by this campaign** — CAMPAIGN.md:32
  forbids launching an uncompressed twin on the three house sets. The document ceiling (.8240) was
  checked verdict-for-verdict on 100 of 1,500 rows (196772).

**Open and running now — arm T, gate 3, step 1 (one chain, no wake needed between its links)**
- **200475 — the 20-step smoke** of `ft_T.sbatch full 42` (1,280 of the 32,000 rows, of which ≈ 160 are
  the new text rows). Held until the tick commits (`--after-commit`); `--time 1:15:00` = 20 × 89.9 s +
  10 min model load, × 1.25. It must show: config check lists only arm T's allow-list keys, loss finite,
  no NaN, **no OOM at `compressor_max_length` 1,024** (the one memory-relevant change — a long text
  passage now yields ≈ 129 `<MEM>`s instead of 33).
- **200476 — T-full seed 42**, `--dependency afterok:200475`: 32,000 rows = 500 steps = 1 epoch from
  `expQ/firstshot/D/model`. `--time 16:00:00` = 500 × the measured 89.9 s/step (12.5 h) × 1.25.
- **200477 — its two text reads**, `--dependency afterok:200476`: MRQA then HotpotQA through
  `scripts/longdoc/eval_seq.sbatch`, `MNT=512 PX=1003520 CML=4096`, TOPK 4 then 10, `-p gpu-be
  --exclude=homer-[005-009]`, log redirected into `expQ/firstshot/`. `--time 2:15:00` = the 38 min those
  two sets took inside arm A's six-set read (199747) × 3.
- **What those reads decide.** Arm A seed 42's baselines are already on disk under today's code: MRQA
  **.7120**, HotpotQA **.5780** (job 199747). Step 2 — the frozen twin and both arms at seed 43, ≈ 41
  GPU-h — runs **only if** T-full − arm A is above 0 with its CI above 0 on MRQA **or** HotpotQA.
  Otherwise gate 3 closes as *no training effect to transfer* and those 41 GPU-h are saved.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| **200475** | **T_smoke — 20 steps, T-full s42** | submitted, **held** until the tick commits | proves the CML-1024 GPU path before the 16-h cell |
| **200476** | **T — T-full seed 42, 500 steps = 1 epoch** | submitted, `afterok:200475` | the one finetune gate 3 allows first |
| **200477** | **T — MRQA + HotpotQA read of T-full s42** | submitted, `afterok:200476` | paired against arm A seed 42 (.7120 / .5780) |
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

**This campaign's own cells: 22 of CAMP_MAX_CELLS 35** (19 before this wake + the three above). The
brief's "61 runs under `--exp firstshot`" counts the pisco chat's 42 adopted data-build cells as well.

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), none running, plus the
  four arm-T config cells **200368-200371**, the init build **200382** and the prompt audit **200381** it
  ran tonight for hand-off `aedef7` (all CPU/config, exit 0, 0 GPU-h).
- Live sibling jobs, never touched: `qv` 199964, another chat's 198427 / `pisco_yesno` / `mm_bench` /
  `bright_eval` cells, daemon 195708.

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
| **T-full seed 42 (gate 3 step 1)** | **RUNNING as 200475 → 200476 → 200477** | at the smoke: read config check / loss / memory, verdict the smoke cell, and copy `checkpoint-100` out of the finetune before Trainer rotation deletes it at step 300 (the law's preview read). At the end: paired MRQA + HotpotQA vs arm A seed 42 |
| T-frozen / seed 43 (gate 3 step 2) | **not authorised to launch yet** — behind step 1's precondition | read T-full − arm A on text first |

## Health evidence this wake (numbers, not adjectives)
- **3 of 3 submissions used; 0 jobs killed; 0 GPU-h burned so far this wake** (all three are queued or
  held). Trainings in flight 1 of CAMP_MAX_TRAIN 2 once 200476 starts. `gpucap land a100 1` before
  submitting: **9 free nodes**, personal `gpu` cap 8 with 3 in use by other chats, so the training fits.
  Disk 4.3 T free (floor 200 G).
- **Budget:** round 1 ≈ 69 of 85 GPU-h spent; this chain commits ≈ 16 of arm T's authorised 55. Nothing
  is over its estimate.
- **No guard refusal this wake.** One command was rejected by the shell, not the guard
  (`--exclude=homer-[005-009]` unquoted: zsh read the brackets as a glob) — fixed by quoting, recorded in
  `known_issues.md`.
- **Code written this wake:** none under `scripts/`, `pisco/`, a sibling campaign's dir or `~/.claude`.
  Edited: `campaign_firstshot/STATE.md`, `campaign_firstshot/known_issues.md`,
  `docs/firstshot_results.md` (all inside "## Patchable" / CAMP_COMMIT_PATHS). The three new files the
  chain runs (`scripts/firstshot/ft_T.sbatch`, `build_init_fs.sbatch`, `audit_T.py`) were written by the
  pisco chat and are untracked; `--after-commit` on the first job holds the chain until the tick commits
  them.
- **No CODEREVIEW.md this wake** (the previous wake changed no code under review). The launcher review
  was done here by diff against the frozen original it copies.

## Verifier (VERIFY.md 2026-12-16_0909: 12 supported, 3 provisional) — unchanged, and why
1. **The recall-versus-answer headline** — repaired at wake 9: the +11.7 pt split now carries a two-sample
   bootstrap CI [+2.2, +21.7] and a permutation p .027, and a split-free form (r = +0.145, p .0025,
   n 360) sits beside it. A *paired* test does not exist for that control by construction (the two halves
   are different questions). Nothing further is available; it stays flagged as a wake-designed metric.
2. **The one-seed −10.7 pt** — stays `provisional:`; only a second seed could upgrade it and seed 43
   already contradicts it.
3. **The "good enough" gap table** — the photos and text ceilings stay `provisional:` **permanently for
   this campaign**: re-reading them is forbidden by CAMPAIGN.md:32 (never a twin of the uncompressed
   house reads; the file name carries no job id, so a re-read would overwrite the recorded file campaign
   longread cites). Recorded here so later verifier passes stop re-opening it.

## Blockers / needs the owner
- **Nothing needs the owner.** The arm-T checkpoint is spent (`yes`); the next checkpoint in the law is a
  re-run of a finished cell or a spend past the budget, and neither is due.
- Hand-off **`aedef7` is closed** (all three deliverables checked above).
- Still open, neither blocking: hand-off **`fec1e9`** (this loop lost 18 of 24 h to the shared login's
  usage limit; only a chat may move a login slot — hard rule 3 forbids the wake touching `~/.claude`),
  and gripes `a95163a1` (display renders 0 result rows — still true tonight: "0 results + 64 runs"),
  `dfeb99ba` (a launcher the law tells the wake to write is longer than the patch cap — the cause of
  `aedef7`), `2608fddf`, `ce8db7f9`, plus this wake's two +1s (`4043073a`, `2a79f514`).
