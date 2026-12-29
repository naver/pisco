# STATE — campaign passes   (rewritten WHOLESALE by every LLM wake; never append)

Wake 20 · 2026-12-29 23:25 · model claude-opus-5 · window open until 2027-03-24

## What this wake was for: the campaign's last funded cell landed

Woken on the condition wake 19 wrote (`wake-when job:208640`). That job — the two-pass stage-2 model read with
**no finetune**, the law's gate 1(ii) turned into a report — **COMPLETED 0:0** in 01:31:25 = **1.52 GPU-hours**.
This wake health-listed it, proved it pairs, ran the three pre-registered pairings on CPU at **0 GPU-hours**,
wrote the result into `docs/passes_results.md` section 3(ii), refreshed the display page and posted the news to
the sibling campaigns. **Nothing was launched** (0 of 1 allowed submissions), no code was written or edited, no
job was killed. **Every cell the law funds without the owner is now finished**; the only work left in the campaign
is the owner's answer in `BLOCKED.md`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **THE CAMPAIGN'S QUESTION IS ANSWERED AND THE ANSWER IS YES.** Running the *same* page-pretraining dataset a
  **second** time is worth **+2.08 pt** of document answers pooled over two finetune seeds (10,000 question-seed
  pairs on `eval_data/mm_docqa_5000_bal_1m`, .687 against .667, [+1.37, +2.83], 844 won / 636 lost, McNemar
  p < 0.001; `expQ/passes/gate2_pooled_A_minus_D_10000.txt`, jobs 208587 / 208588 against 206673 / 206773), with
  both seeds positive (**+2.64** and **+1.52**) — the owner's bar of 2026-12-28 is pooled ≥ +1.0 pt with both
  seeds above 0, and it also clears the +2.0-pt reading the law carried until that day.
- **GATE 1(ii), THE NO-FINETUNE READ — THE GAIN IS ALREADY THERE BEFORE THE FINETUNE: +2.9 pt ON DOCUMENTS**
  (job 208640, 1.52 GPU-h; `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`). The two-pass stage-2 model with **no
  finetune at all**, paired question by question against the one-pass control's stored read of the same three sets
  (job 201221, `expQ/qgen/D_s2/eval/`): documents `mm_docqa_1500_1m` **.633 against .603 = +2.9 pt [+0.7, +5.0]**,
  161 won / 117 lost, McNemar p 0.010; photographs `mm_naturalqa_1500` **.616 against .615 = +0.1 pt**
  [−1.6, +1.9], p 0.941; single-passage text `text_mrqa_ood_1500` **.681 against .680 = +0.1 pt** [−1.6, +1.8],
  p 1.000. Per document source: scanned pages +6.2 pt [+1.8, +10.4] (p 0.006), slides +1.8, infographics +0.8.
  Uncompressed decoder on the same questions .824 / .707 / .807, so the gap at two passes is 19.1 / 9.1 / 12.6 pt.
- **THE PRE- AND POST-FINETUNE DIFFERENCES ARE NOT COMPARED BY ANY TEST**, and this STATE does not compare them:
  they are different model pairs (stage-2 models with no finetune, against finetuned models). What is stated is
  that the head start **did not vanish**: the first-shot arm led by +2.3 pt before its finetune and ended at
  −0.9 / 0.0 pt after it (`docs/firstshot_dataset.md`), while here +2.9 pt before the finetune is followed by
  +2.08 pt pooled after it.
- **THAT READ IS HEALTHY AND IT PAIRS** (`expQ/passes/gate1ii_read_health_208640.txt`): 3 of 3 sets `rc=0`, 1,500
  records in each file, every record judged, `judge_unparseable` **0** in all three, 0 traceback / out-of-memory /
  CUDA error in the 369 KB log, longest answer 1,249 / 1,962 / 2,534 chars with **0.07 / 0.07 / 0.27%** of answers
  over 1,200 chars (bar ≤ 5%), judge prompt `rubric` and model `Qwen/Qwen3-8B` on all three. The six eval-code
  md5s its log printed are identical line for line to control read 201221's (`a0a2a212` eval_seq.sbatch,
  `900ddc3e` eval_mnt.sbatch, `b46cb720` eval_mm_4b.sh, `ef3c2b35` eval_mm_docqa.py, `02bc8748` judge_mm_docqa.py,
  `2a1cc007` model.py).
- **COMPRESSION IS IDENTICAL IN THAT PAIR TOO**: documents **646,042 `<MEM>` slots over 6,000 pages = 107.67 per
  page** in the arm's file and in the control's; photographs **79,322 over 1,500 = 52.88** in both; 8 tokens per
  slot. (Recomputed this wake from the two files' `mems_used` / `n_images` fields.)
- **GATE 2 IS COMPLETE AND PASSED IN BOTH HALVES.** (1) Documents, pooled +2.08 pt with both seeds positive.
  (2) Guards — of the twelve whole-set numbers (six sets × two seeds) eleven are positive and the one negative is
  **−0.4 pt** [−2.3, +1.5]; the rule needs a ≥ 1-pt loss with the CI wholly below 0, so it does not fire.
- **SEED 42'S DECIDING READ: +2.64 pt** (job 208587, 1.40 GPU-h; `expQ/passes/gate2_s42_A_minus_D_5000.txt`).
  `ft_A_s42` **.6912** against `ctl_D_s42` **.6648** = **+2.64 pt [+1.59, +3.69]**, SE 0.53, 424 won / 292 lost.
- **SEED 43'S DECIDING READ: +1.52 pt** (job 208588, 1.42 GPU-h; `expQ/passes/gate2_s43_A_minus_D_5000.txt`).
  `ft_A_s43` **.6836** against `ctl_D_s43` **.6684** = **+1.52 pt [+0.48, +2.60]**, SE 0.55, 420 won / 344 lost.
- **COMPRESSION IS HELD CONSTANT IN THE FOUR DECIDING READS AT 107.10 SLOTS PER PAGE** at 8 tokens per slot.
  *Stated as the verifier asked:* the re-derivable artefact `expQ/passes/armC_slots_per_page.txt` computes
  2,141,991 slots over 20,000 pages = 107.10 **from the two control reads**; the arm side's own figure is in the
  two read-health files (`gate2_s42_read_health_208587.txt`, `gate2_s43_read_health_208588.txt`), which report the
  same 107.10 for the arm. None of the gain is bought with more slots.
- **GATE 2'S GUARDS, SEED 42: ALL SIX CLEAR** (job 208589, 1.76 GPU-h): photographs **+0.4 pt** [−1.3, +2.1];
  single-passage text **+0.9** [−0.7, +2.6]; **HotpotQA at 10 paragraphs +3.7** [+2.0, +5.6] (126 won / 70 lost,
  p < 0.001); house documents +4.1; held-out documents +5.2 (n 365); held-out charts +3.2 (n 500).
- **GATE 2'S GUARDS, SEED 43: ALL SIX CLEAR** (job 208600, 1.77 GPU-h): photographs **−0.4 pt** [−2.3, +1.5]
  (n 1,500, 92 won / 98 lost, p 0.717); single-passage text **+1.5** [−0.1, +3.2]; **HotpotQA at 10 paragraphs
  +2.1** [+0.4, +3.8] (p 0.022); house documents +2.7 [+0.7, +4.7]; held-out documents +2.2 [−1.9, +6.6]; charts
  +1.2 [−1.6, +4.4].
- **THE MULTI-PARAGRAPH TEXT GUARD IS POSITIVE AT BOTH SEEDS: +3.7 (s42), +2.1 (s43), +2.9 pooled** (HotpotQA at
  10 paragraphs, n 1,500 per seed, arm A minus control D). The first-shot figure (−2.5 / −2.4 pt) is a **different
  pair** (first-shot stage 2 minus control P) and **no test compares the two**: what can be said is that the guard
  which fired in that campaign does not fire here.
- **THE GUARDS POOLED OVER BOTH SEEDS — reported, deciding nothing** (the law reads the rule per seed;
  `expQ/passes/gate2_pooled_guards_A_minus_D.txt`): photographs **+0.000 pt** [−1.2, +1.2] with 180 won / 180 lost
  of n 3,000; single-passage text +1.2 [−0.0, +2.4]; HotpotQA at 10 paragraphs +2.9 [+1.7, +4.2]; house documents
  +3.4 [+2.0, +4.9]; held-out documents +3.7 [+0.5, +6.7] (n 730); charts +2.2 [+0.3, +4.2] (n 1,000).
- **THE SPLIT THE OWNER ASKS FOR, POOLED, BOTH HALVES POSITIVE** (`expQ/passes/gate2_pooled_splits.txt`): older
  questions (gating + held-out, n 3,730) **+3.49 pt [+2.23, +4.72]**, new questions (n 6,270) **+1.24 pt
  [+0.30, +2.12]**. Per seed: old/new = +4.34 / +1.63 (s42) and +2.63 / +0.86 (s43).
- **Per source, pooled — reporting and deciding nothing** (one source swings 1.8 pt between two seeds of one
  recipe, `expQ/passes/armC_seed_spread_5000.txt`): infographics **+3.45 pt [+2.01, +4.95]**, scanned pages
  **+1.89 [+0.57, +3.15]**, slides **+0.90 [−0.15, +1.98]** (n 3,33x each).
- **THE GAP TO THE UNCOMPRESSED DECODER NARROWS 15.0 → 13.0 pt** on the 5,000 questions: uncompressed .817 against
  .691 (s42) and .684 (s43) = +12.6 [+11.4, +13.8] and +13.3 [+12.2, +14.5]; against the controls it was +15.2 and
  +14.8. The owner's "good enough" bar is within 2 pt, so a second pass closes about an eighth of the distance.
- **ARM A'S TWO FINETUNES ARE TRAINED AND HEALTHY ON EVERY LINE** (`CAMPAIGN.md:40`): seed 42 job 208419
  COMPLETED 0:0 11:09:37 = 11.16 GPU-h, seed 43 job 208456 COMPLETED 0:0 10:58:33 = 10.98 GPU-h; each 437 of 437
  optimizer steps, epoch exactly 1.0, **27,968 of 28,000 rows**, config check **3 differences, 0 unexpected**,
  0 NaN / 0 inf in 43 logged points, 0 traceback / OOM / CUDA error, one segment each.
- **Both finetunes sit below their control's training loss — health only, deciding nothing**: seed 42 last-10 mean
  **0.3651 vs 0.3848**, seed 43 **0.3713 vs 0.3892**.
- **GATE 1(i) — A SECOND PASS MAKES THE SLOTS HOLD MORE OF A PAGE: +4.5 pt** (job 208321, 2.23 GPU-h): share of
  the reference page's words rebuilt from the slots alone, 360 gold document pages, paired page by page, **.794
  against .749 = +4.5 pt [+2.3, +6.7]**, 210 better / 88 worse, sign p 1.2e-12. Per source: infographics +5.4,
  scanned pages +4.3, slides +3.9.
- **THE SAME RISE ON 100 DENSE PDF PAGES NO STAGE 2 EVER TRAINED ON: +12.7 pt** (same job): .826 against .699 =
  **+12.7 pt [+8.9, +16.6]**, 87 better / 13 worse. This is a **page-rebuild** reading the law files as "reported,
  deciding nothing": it argues against the slots merely memorising the 159,353 repeated pages, but it is not an
  answer measurement and cannot rule out that the +2.08-pt answer gain comes from those repeated pages. **The
  proper control — the same number of optimizer steps on NEW pages — has not been run** (`BLOCKED.md` question 2).
  No test compares the +12.7 with the +4.5 on gold pages either.
- **NULL CONTROL AT EXACTLY ZERO** (`expQ/passes/gate1/gate1_null_DvsD.txt`): the control's own rebuild file paired
  against itself gives **+0.000 pt**, 0 better / 0 worse.
- **NUMBERS AND NAMES STAY BOUND TO WHAT THEY REFER TO** (`expQ/passes/gate1/gate1_binding_A_vs_D.txt`, 360 pages,
  reported and deciding nothing): numbers with both neighbours in order **44.9 → 52.8 = +7.9 pt [+5.4, +10.4]**
  (n 330 pages); numbers rebuilt at all +3.5; numbers with their label words +6.7; capitalised names in order
  +6.2. Shuffle floors 7.1% / 7.7%. **Not a comparison with the first-shot dataset's +5.9 pt**: consecutive steps
  of one chain from different baselines, no test between them.
- **ARM A — TWO PASSES — IS TRAINED AND HEALTHY ON EVERY LINE** (job 206620, **63.8 GPU-h**, one segment, no
  preemption): 2 of 2 passes = **318,578 rows seen** (4,978 of 4,978 steps, final epoch exactly 2.0); 0 NaN / inf
  in 527 logged points; 0 OOM; 0 traceback; config check **1 difference, 0 unexpected** (`num_train_epochs` 1 → 2,
  the arm's one knob); saved `config.json` content-identical to the control's.
- **The realised task mix equals the control's to 0.1 pt on all five tasks** (`expQ/passes/armA_taskmix_pooled.txt`):
  text 51.8 / 51.7, page rebuild 20.7 / 20.8, describe 13.7 / 13.7, find 9.1 / 9.2, continuation 4.6 / 4.6. No
  unlisted second difference.
- **THE YARDSTICK IS COMPLETE AND PROVEN TO PAIR AT BOTH SEEDS — arm C is CLOSED** (jobs 206673, 206773,
  1.43 GPU-h each): one-pass control finetunes on the 5,000 document questions, **.6648** and **.6684**; 5,000 of
  5,000 judged, 0 unparseable; the 1,500 gating rows inside the 5,000 give back each model's stored
  1,500-question file with **0 won / 0 lost of 1,500 at both seeds**; known positive uncompressed minus control
  **+15.2** and **+14.8 pt**, bar ≥ +10 → PASS.
- **Two seeds of one recipe are not shown to differ on the deciding set**: seed 43 − seed 42 = **+0.4 pt**, SE 0.5,
  [−0.6, +1.3], 307 won / 289 lost, p 0.486. The pooled +2.08 pt is five times that spread.
- **GATE 0 IS CLOSED IN BOTH PARTS** (206311, 206364): numbers in order 39.0% → 44.9% = **+5.9 pt [+2.8, +9.1]**
  (bar ≥ +2.8), reference against itself 98.7% (bar ≥ 95), shuffled floor 6.0 / 6.2 / 7.2% (bar ≤ 10); plumbing
  printed stride 8 and each pass wrote 360 records.
- **The late-schedule slope decides nothing and says so with numbers**: `checkpoint-2489` − `checkpoint-2250`,
  360 gold pages, page words **+0.2 pt [−1.8, +2.2]** (sign p 0.95), over 239 steps held near 3.1e-6.
- **One replicate is missing by design, and the owner is told so**: both finetune seeds on each side start from ONE
  page-pretraining run (seed 43). The finetune is replicated; the page pretraining is not (`known_issues.md`).

**Open, and running**

- Nothing. No job of this campaign is in the queue.

**Waiting on the owner**

- **`BLOCKED.md` holds exactly two questions.** (1) The law's single owner checkpoint, **arm B, four passes**: two
  costed options with one recommendation — **B1, two more passes continued from arm A, staged, ≤ 96 GPU-h**
  (63.8 train + 3.8 gate-1 + 22.2 finetunes + 6.4 reads), of which only 67.6 is spent if gate 1 stops it; against
  **B2, a fresh 4-pass run at 160 GPU-h**, which needs the budget raised from 200 to ~265; B3 is stop. B1 fits the
  approved budget with ~1 GPU-h to spare, so the recommendation also asks 200 → 210 as margin against one
  preemption. (2) Whether the **new-pages control** campaign (the same number of steps on pages the stage 2 has
  never seen) opens next, and before or after arm B. Both are choices of direction well above 5 GPU-hours, so
  neither returns automatically. The campaign launches nothing toward either until he answers.

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 208640 | **gate 1(ii), no-finetune read (report)** | COMPLETED 0:0 | 01:31:25 | 3/3 sets `rc=0`, all judged | verdict `best`, 1.52 GPU-h; documents **+2.9 pt**, photographs +0.1, text +0.1 |
| 208600 | **gate 2, guards, seed 43** | COMPLETED 0:0 | 01:46:28 | 6/6 sets `rc=0`, all judged | verdict `best`, 1.77 GPU-h; **no set loses**; photographs −0.4, HotpotQA10 +2.1 |
| 208589 | **gate 2, guards, seed 42** | COMPLETED 0:0 | 01:45:25 | 6/6 sets `rc=0`, all judged | verdict `best`, 1.76 GPU-h; **no set loses**; HotpotQA10 +3.7 pt |
| 208588 | **gate 2, deciding read, seed 43** | COMPLETED 0:0 | 01:25:06 | 5,000/5,000 judged, .6836 | verdict `best`, 1.42 GPU-h; **+1.52 pt [+0.48, +2.60]** |
| 208587 | **gate 2, deciding read, seed 42** | COMPLETED 0:0 | 01:24:13 | 5,000/5,000 judged, .6912 | verdict `best`, 1.40 GPU-h; **+2.64 pt [+1.59, +3.69]** |
| 208456 | **A-ft, FULL finetune, seed 43** | COMPLETED 0:0 | 10:58:33 | 437/437 steps = 27,968 rows = 1.0 epoch | verdict `best`, 10.98 GPU-h, health passes on every line |
| 208419 | **A-ft, FULL finetune, seed 42** | COMPLETED 0:0 | 11:09:37 | 437/437 steps = 27,968 rows = 1.0 epoch | verdict `best`, 11.16 GPU-h, health passes on every line |
| 208399 | A-ft, 20-step smoke, seed 42 | COMPLETED 0:0 | 00:35:23 | 20/20 steps, 0 NaN, cfg 4 diffs / 0 unexpected | verdict `best`, 0.59 GPU-h, plumbing only |
| 208321 | **A, gate 1(i): page rebuild** | COMPLETED 0:0 | 02:13:34 | 360 gold + 100 held-out dense pages written | verdict `best`, 2.23 GPU-h; +4.5 pt gold, +12.7 held-out, null 0.0 |
| 206620 | **A, two passes (the main cell)** | COMPLETED 0:0 | 2-15:48:22 | 4,978/4,978 steps = 318,578 rows = 2 of 2 passes | verdict `best`, 63.8 GPU-h; model at `expQ/passes/A/model` |
| 206773 | C, control read seed 43 | COMPLETED 0:0 | 01:25:47 | 5,000/5,000 judged, .6684 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206673 | C, control read seed 42 | COMPLETED 0:0 | 01:25:50 | 5,000/5,000 judged, .6648 | verdict `best`, 1.43 GPU-h, all three control-read checks PASS |
| 206618 | A, 20-step stage-2 smoke | COMPLETED 0:0 | 00:25:11 | 20/20 steps, 0 NaN, task mix = control's | verdict `best`, 0.42 GPU-h, decides nothing |
| 206364 | gate 0(b) | COMPLETED 0:0 | 02:49:20 | 2 × 360 pages written, plumbing cleared | verdict `best`, 2.8 GPU-h |
| 206311 | gate 0(a) | COMPLETED 0:0 | 00:00:31 | 360 pages scored, 4 rebuild sets | verdict `best`, PASS on all three bars, 0 GPU-h |
| 206313 | gate 0(b), first try | CANCELLED at 0 s in wake 1 | 00:00:00 | — | verdict `closed`, 0 GPU-h, nothing written |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
None. The project's other live jobs are the expmon daemon (204808, unlabelled), campaign `textonly`'s 208610 /
208611, campaign `bidi`'s 208679, the `decsize` reads 208642 / 208643 and the Reranking project's 198427. None was
touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED, PASSED in both parts** (206311, 206364) | none |
| **C. control reads on the 5,000 questions** | **CLOSED** — both seeds read, clean, seed spread measured | none |
| **A. two passes** (fresh, one linear schedule) | **TRAINED, health PASSED** (206620); **gate 1(i) PASSED** (208321) | none |
| **A-ft. seed 42** | **TRAINED** (208419); deciding read **+2.64 pt** (208587); guards all clear (208589) | none — complete |
| **A-ft. seed 43** | **TRAINED** (208456); deciding read **+1.52 pt** (208588); guards all clear (208600) | none — complete |
| **gate 2, the decision** | **COMPLETE and PASSED**: documents +2.08 pt pooled, both seeds positive, no guard loses, compression unchanged | none — arm A is decided |
| **gate 1(ii), the no-finetune answer read** | **CLOSED as a report** (208640): documents **+2.9 pt**, photographs and text flat | none — written into `docs/passes_results.md` section 3(ii) |
| **B. four passes** | **at the owner checkpoint**, `BLOCKED.md` section 1 | the owner picks B1 (continued, ≤ 96 GPU-h), B2 (fresh, 160 GPU-h + budget raise) or B3 (stop) |
| follow-up: same training on NEW pages | **at the owner**, `BLOCKED.md` section 2 | its own campaign; the law makes the question due now that arm A passed |

## The submission order from here, and why
**There is none.** Every cell the law funds without the owner has run; both remaining decisions are explicitly
reserved to him (`CAMPAIGN.md`, "Owner checkpoint" and the "Out of scope" line that makes the new-pages control a
question, not an arm). If he picks **B1**, the first cell is `scripts/passes/pt_passes.sbatch cont 2` from
`expQ/passes/A/model` with `--time` re-derived from arm A's measured 46.1 s/step (4,978 steps × 1.25 ≈ 80 h, so the
same segmented submission arm A used), preceded by the law's CPU config check and 20-step smoke; gate 1 then decides
whether its 22 GPU-h of finetunes are paid for. If he picks **B2** or **B3**, the campaign writes its report, retro
and stands down.

## Why no submission this wake
`CAMP_MAX_SUBMIT_PER_WAKE=1` and **0 were used**. Nothing is launchable: the queue holds no job of this campaign,
and the two open items are the owner's.

## Decisions taken by the wake itself this time
- **Job 208640 is verdicted `best` and gate 1(ii) is closed as a report**, on its own evidence: health on every
  line, the six eval-code md5s equal to control 201221's, compression identical to the unit, three pre-registered
  pairings run on CPU at 0 GPU-hours with the arm file first (`known_issues.md` row 92).
- **The pre-finetune and post-finetune differences are reported side by side but explicitly not compared** — no
  test exists between them. The claim kept is the weaker, supportable one: the head start did not vanish.
- **`docs/passes_results.md` section 3(ii) rewritten** from "RUNNING" to the result, with the uncompressed decoder
  and the slots-per-page column the law requires in every table; and the (i-bis) wording on the 100 held-out dense
  pages brought in line with the verifier's finding of wake 19 (the doc still claimed "so it is not memorisation";
  it now states what that reading does and does not settle, and names the unrun control).

## Health evidence this wake (numbers, not adjectives)
- `sacct -j 208640`: `COMPLETED 0:0 01:31:25 homer-011`, partition `gpu-be` → 1.52 GPU-h.
- `expQ/longdoc/eval_seq_208640.out` (368,983 bytes): three `=== eval_seq set N rc=0` lines, `grep -ci` for
  traceback / "out of memory" / "CUDA error" / "exceeds" returns **0** for each.
- The three result files under `expQ/passes/A/eval/`: 1,500 records each, 0 missing judge values, 0
  `judge_unparseable`, judge prompt `rubric`, judge model `Qwen/Qwen3-8B`.
- No GPU compute ran inside the wake; no job was submitted, killed or modified.

## Spend
- **102.7 GPU-h of 200 finished over 16 runs** (101.2 at wake 19 + 1.52 for job 208640). **Nothing in flight.**
  **16 cells of `CAMP_MAX_CELLS=26`**; **0 submissions this wake** of `CAMP_MAX_SUBMIT_PER_WAKE=1`.
- Arm A is decided end to end at ≈ 103 GPU-h, inside the ~106 the law budgeted for it. **≈ 97 GPU-h are left**,
  which is why `BLOCKED.md` states that arm B's cheap form (96) fits and its clean form (160) does not.
- Unspent and no longer needed: the ≤ 4 GPU-h reserved for a control re-read (every pairing matched first time).

## Deviations this wake, stated plainly
- Zero submissions, no code written or edited, no campaign-owned job killed, no `--after-commit` owed.
- Files written: `expQ/passes/gate1ii_read_health_208640.txt`, `expQ/passes/gate1ii_nofinetune_A_minus_D.txt`
  (both inside this campaign's `expQ/passes/**`), `docs/passes_results.md` (in `CAMP_COMMIT_PATHS`),
  `display_passes.html` (refreshed), this file and `NEXT`. Nothing under another label's dir.
- Griped: a +1 on `af99bb93` (expmon has no paired-compare step — three hand-run `paired_judge.py` calls again) and
  a +1 on `2c245dc0` (no `expmon health <jid>` readout — the records / unparseable / longest-answer / slots-per-page
  table was hand-rolled again).
- Posted to the sibling campaigns as news `n3da7a5`: the pre-finetune +2.9 pt and that it survives the finetune.

## Blockers / needs the owner
**`BLOCKED.md` is open with two questions** — arm B's form (the law's single owner checkpoint) and whether to open
the new-pages control campaign. Both are choices of direction above 5 GPU-hours, so neither comes back
automatically. **The campaign now has nothing else to do**: `NEXT` is `waiting-owner`.
