# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 14 — 2026-12-26 08:25, woken by the wait condition (`wake-when job:206245,206247`): both gate-2 reads left
the queue. **GATE 2 IS READ AT BOTH SEEDS AND DOES NOT PASS.** The campaign's question is answered. Two
submissions of two used, on the law's second-line repeat reads, which are read in every case and decide nothing.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 2 — THE DECISION — DOES NOT PASS.** Arm T (a finetune trained on pages that carry their image slots
  **and** the page's own transcribed words as extra slots) minus `ft_P` at the same seed (image slots only), judge
  accuracy, Qwen3-8B rubric judge, cap 512, n **1,500 paired document questions per seed**:
  **seed 42 .6767 vs .6500 = +2.67 pt [+0.4, +4.8]** (McNemar 159 won / 119 lost, p .019) and
  **seed 43 .6947 vs .6453 = +4.93 pt [+2.7, +7.1]** (174 / 100, p .000).
  The PASS mark is **≥ +5 pt with the interval above 0 at BOTH seeds** (`CAMPAIGN.md:66`): seed 42 misses by
  2.33 pt. It also falls **0.33 pt short of the +3 PROMISING floor**, so the arm is neither PASS nor PROMISING as
  this law words it. Jobs 206245 / 206247 (reads) on 205425 / 205426 (finetunes); files
  `expQ/textslots/gate2/gate2_main.txt`, pooled inputs `expQ/textslots/gate2/pool_T_*.json`.
  - **Blocking known positive, run first:** uncompressed .824 − `ft_P_s42` .650 = **+17.4 pt [+15.1, +19.7]**
    (bar ≥ +10), n 1,500.
  - **No guard fails** (bar: a loss counts only at ≥ 2 pt with its interval wholly below 0): photographs
    **−1.27 pt [−2.7, +0.3]** / **+0.47 pt [−1.1, +1.9]**; multi-passage text (MRQA) **+0.27** / **+0.60 pt**;
    HotpotQA at 10 paragraphs **+4.00 pt [+2.0, +6.0]** / **+4.60 pt [+2.6, +6.7]** — both seeds *gain*.
    `expQ/textslots/gate2/gate2_guards.txt`.
- **THE FINDING BEHIND THE NUMBER: the 43 GPU-hours of training bought nothing.** Arm T minus arm P (the same
  text slots read by the untrained reference chain) on the same image+text questions: **−0.60 pt [−2.6, +1.5]**
  p .596 at seed 42 and **+1.27 pt [−0.8, +3.3]** p .244 at seed 43, n 1,500 each. The untrained read already had
  +3.27 / +3.67. `expQ/textslots/gate2/gate2_reported.txt`.
- **AND THE WORDS ARE STILL WORTH NOTHING AT A MATCHED SLOT BUDGET.** Arm T image+text minus the reference read
  with image slots at 5 tokens instead of 8 (687.4 slots against 655.0, no transcription): **−0.07 pt [−2.4, +2.1]**
  p .952 and **+1.53 pt [−0.5, +3.5]** p .171, n 1,500 per seed. Indexing: **+0.317 s/page** for the words
  (0.189 transcribe + 0.128 extra compression) against **+0.002 s/page** for the finer-slot knob.
- **AND TRAINING ON BOTH KINDS OF SLOTS COSTS THE IMAGE-ONLY PATH.** Arm T read on pages with no transcription
  minus `ft_P` on the same input: **−3.73 pt [−5.8, −1.7]** p .000 and **−1.40 pt [−3.5, +0.7]** p .210; pooled
  n 3,000 **−2.57 pt [−4.0, −1.1]** p .001. The trained model does read its text slots — stripping them costs it
  **+6.40 / +6.33 pt** — it has simply become worse without them.
- **Reported, deciding nothing in this law (the owner's second line, `CAMPAIGN.md:70-74`):** pooled over both
  seeds on the law's 1,500 questions, arm T − `ft_P` = **+3.80 pt [+2.2, +5.3]**, 333 / 219, p .000, **both seeds
  positive** — this **passes** the owner's 2026-12-24 future-campaign rule (pooled ≥ +2 pt, both seeds positive)
  and would **not** pass the pooled ≥ +4 the bar audit recommended. Part (b), the 3,135 new questions, is running.
- **Per source**, arm T − `ft_P`, pooled over both seeds (deciding nothing): InfographicVQA **+6.3 pt [+3.6, +9.3]**,
  MP-DocVQA **+6.1 pt [+3.4, +8.8]**, SlideVQA **−1.0 pt [−3.3, +1.3]** — the same shape as the untrained probe.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  arm T image+text **14.7 / 12.9 pt**, arm T image-only 21.1 / 19.3 pt, reference images only 17.4 / 17.9 pt.
- **BOTH FINETUNES ARE COMPLETE AND HEALTHY** (jobs 205425 / 205426, `best`): COMPLETED 0:0 in 21:28:59 (homer-006)
  and 21:40:44 (homer-012) = **43.16 GPU-h for the pair**, **437/437 steps = 28,000 rows = 1 epoch** each, 0 NaN,
  0 OOM, 0 traceback, config check **7 difference(s), 0 unexpected → OK** against each seed's own recorded
  reference, final train_loss **0.3676 / 0.3663**, models written to `expQ/textslots/ft_T_s4{2,3}/model`.
- **BOTH NINE-SET READS ARE COMPLETE AND HEALTHY** (jobs 206245 / 206247, `best`, 5.00 GPU-h over three preemption
  requeues): all nine `eval_seq set N rc=0` per seed, 9/9 result files, **every row judged**, `judge_unparseable`
  **0** on all eighteen files, **0 empty** predictions of 7,500 per seed, **0 `exceeds`** in the log, 3 and 1
  answers of 7,500 above 1,200 characters (bar ≤ 5 % at the cap), slots per question **652.1 / 654.2 / 658.7** on
  the image+text blocks (bar: within 2 % of 654.5). The six eval-code md5s equal the frozen reference (eval_seq
  `a0a2a212`, eval_mnt `900ddc3e`, eval_mm_4b `b46cb720`, eval_mm_docqa `ef3c2b35`, judge_mm_docqa `02bc8748`,
  model.py `2a1cc007`; paired_judge `b1b5135d` and mm_collator `5a8bb256` checked against
  `expQ/passes/g0b_md5_check.txt`).
- **GATE 1 PASSED** (unchanged): (i) image+text − image **+3.27 / +3.67 pt**, n 1,500 per seed, both sides from the
  same job (204964 / 204965), identity check 1500/1500; (ii) the same against image slots at 5 tokens
  **+0.47 / +0.20 pt**, pooled +0.33 [−1.0, +1.7]. **provisional: the SIGN of (ii) is not established** — its two
  sides are different jobs reading different sets, and `docs/batching_diagnosis.md` allows a 0.5–0.7 pt systematic
  between reads of unlike batch shape. Read it as "the words are not worse than the cheaper knob". **The trained
  version of the same contrast, measured this wake inside one model, says the same thing** (−0.07 / +1.53).
- **GATE 0 CLOSED AND PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber (FAIL branch: one
  program on both sides), (c) the nine evaluation sets, (d) the plumbing. Jobs 204834 / 204839 / 204869 / 204887 /
  204888 / 204942, all `closed`.
- **The train-vs-evaluation page overlap is settled from a recorded run, 0 GPU-h:** arm T's 80,000 training pages
  are a subset of the 84,146 measured as `ft_docpages` in `expQ/dedup/run_196450/dedup.json`; against
  `mm_docqa_1500_1m`, **48 pages pixel-confirmed, touching 5 of the 1,500 deciding questions (0.33 %)**,
  `exact_hash` 0 — a ceiling of **0.33 pt** on the headline, against a gate band of ±2 pt.
- **The bar audit of 2026-12-26 03:09 changed no bar and the owner has not answered**, so gate 2 above was judged
  at **+5 at both seeds as written** (the law forbids re-reading a bar after its data). `BLOCKED.md` section 1
  stays open with an update line; the pooled figure is reported beside the verdict, as the law requires.

**Open, and running**
- **THE SECOND-LINE REPEAT READS — jobs 206674 (seed 42) and 206675 (seed 43)**, launched this wake, RUNNING on
  `gpu-be`. One set each: `eval_data/bigeval_docqa_imgtext_new`, **3,135 NEW document questions** with vLLM
  transcriptions, `TOPK=8 CHUNK=1 CML=256 DML=1376`, `--env MNT=512 PX=1003520`, `--exclude='homer-[005-009]'`,
  `--time 2:30:00` (measured 1:48, ×1.39). They are read **in every case** and **decide nothing** — they fill
  parts (b) and (c) of the law's second line. Their control is already on disk and needs no GPU-hour:
  `expQ/lowrate/m_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_5000_1m.json` (jobs 204783 / 204784),
  whose `model` symlink is `expQ/rebuild/ft_P_s4{2,3}/model` = this campaign's reference control; the 3,135
  `query_id`s are a subset of those 5,000. ≈ 3.6 GPU-h projected for the pair.

## This wake's decisions
1. **Read gate 2 as the law words it and recorded that it does not pass.** Health of both finetunes was checked
   before any number was paired, then health of both reads, then the blocking known positive (+17.4 pt), then the
   per-seed pairings, then the guards. No bar was moved, and the open owner question on the *form* of the bar was
   neither removed nor acted on.
2. **Launched the two second-line repeat reads (2 of 2 submissions).** The law says they are read at both seeds in
   every case, so gate 2's outcome does not gate them, and their control reads already exist.
3. **Recommended, in `BLOCKED.md` section 2, that arm N (42 GPU-h) NOT be funded** — the owner checkpoint the law
   puts before it. Reason: arm N exists to separate "the words" from "the extra slots", and the slot-matched image
   read already separates them at **−0.07 / +1.53 pt** for 0 extra GPU-hours. Option C (spend the 42 h on the
   HotpotQA lead instead) is named but needs its own law: it is a different question.
4. **`docs/textslots_results.md` rewritten whole** — the law's four tables (gate 0, the probe + the trained arm,
   the guards, the finetune set) plus the bar audit, every column naming its metric, unit and direction.
   `expmon display --exp textslots` refreshed (21 rows). One `expmon handoff tell` posted to the siblings.
5. **Nothing killed, no code touched, no law relaxed.** `known_issues.md` gained two rows.

## What happens at the next wake
It is woken when **206674 and 206675** leave the queue (`wake-when job:206674,206675 max 6h`), with `full`.
1. **Health of the two reads** (every row judged of 3,135, `judge_unparseable` 0, 0 `exceeds` in the log, slots per
   question within 2 % of 727.6, the six eval-code md5s from each read's own log). A read failing health is
   discarded — no claim.
2. **Parts (b) and (c) of the law's second line, which report and decide nothing**: arm T − the control on the
   3,135 new questions at both seeds, paired per `query_id` against jobs 204783 / 204784 restricted to those ids,
   and the pooled figure over 1,500 + 3,135 = **4,635 questions**, each with its interval, each seed's sign, and an
   explicit "passes / does not pass ≥ +2 pt pooled with both seeds positive".
3. **`docs/textslots_results.md` and `expmon display` updated**, one `expmon handoff tell` with the repeat figure.
4. **Then the campaign has nothing left it may start**: gate 2 is read at both seeds (the law's stop rule), and
   arm N is behind the owner checkpoint of `BLOCKED.md` section 2. NEXT becomes `waiting-owner` unless the owner
   has answered by then.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED 0:0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED 0:0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds` | `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED 0:0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.163 s/page | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 / 204888 / 204942 | gate 0(c) the three 500-question blocks | COMPLETED 0:0, `closed` | 3 × 500 rows each, cut − cut_boundary 0, image + text slots = image+text exactly | `eval_data/slotcheck_docqa_*_500_{vl,r2vl,r3}` |
| 204943 | arm P seed 42, images at 5 tokens per slot | COMPLETED 0:0 in 27:46, `best` | judge .6780 | `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets | COMPLETED 0:0 in 1:18:58, `best` | .6500 / .6827 = **+3.27 pt**; identity 1500/1500 | `expQ/longdoc/eval_seq_204964.out` |
| 204965 | arm P seed 43, six sets | COMPLETED 0:0 in 1:18:52, `best` | .6453 / .6820 = **+3.67 pt**; identity 1500/1500 | `expQ/longdoc/eval_seq_204965.out` |
| 205060 | arm P seed 43, images at 5 tokens per slot | COMPLETED 0:0 in 28:04, `best` | judge .6800 → **gate 1 PASSES** | `expQ/longdoc/eval_mnt_205060.out` |
| 205160 | arm T step 1, finetune-page transcription | COMPLETED 0:0 in 1:18:06, `best` | 19,380 pages, 0 empty, 0.189 s/page, 1.30 GPU-h | `expQ/textslots/tx_ft/part_0.jsonl` |
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h, `closed` | 8 CPUs could not land on `gpu-be` | replaced by 205246 |
| 205246 | arm T step 2, the row build | COMPLETED 0:0 in 23:05, `best` | 20,000 rows, 80,000 pages, 0 empty, dml 1,152, 691.9 slots/row | `data/textslots_ft_imgtext_20k/stats.json` |
| 205247 | arm T seed 42, 20-step smoke, first attempt | FAILED 1:0 in 1:43, `closed` | `concatenate_datasets` on the `doc_images` decode flag | `expQ/textslots/ft_ts_205247.out:120` |
| 205317 | arm T seed 42, 20-step smoke, relaunch | COMPLETED 0:0 in 1:08:50, `best` | 20/20 steps = 1,280 rows, 0 unexpected | `expQ/textslots/ft_ts_205317.out:125` |
| **205425** | **arm T seed 42, FULL** | **COMPLETED 0:0 in 21:28:59, `best`** | 437/437 steps = 28,000 rows = 1 epoch, train_loss .3676, 0 unexpected | `expQ/textslots/ft_T_s42/model` |
| **205426** | **arm T seed 43, FULL** | **COMPLETED 0:0 in 21:40:44, `best`** | 437/437 steps = 28,000 rows = 1 epoch, train_loss .3663, 0 unexpected | `expQ/textslots/ft_T_s43/model` |
| **206245** | **gate-2 read, arm T seed 42**, 9 sets | **COMPLETED 0:0, `best`** (2 requeues, 2.59 GPU-h) | documents .6767 image+text / .6127 image-only; **gate 2 +2.67 pt** | `expQ/longdoc/eval_seq_206245.out` |
| **206247** | **gate-2 read, arm T seed 43**, 9 sets | **COMPLETED 0:0, `best`** (1 requeue, 2.41 GPU-h) | documents .6947 / .6313; **gate 2 +4.93 pt** | `expQ/longdoc/eval_seq_206247.out` |
| **206674** | second-line repeat read, seed 42 | **RUNNING** | 3,135 new questions | `expQ/longdoc/eval_seq_206674.out` |
| **206675** | second-line repeat read, seed 43 | **RUNNING** | 3,135 new questions | `expQ/longdoc/eval_seq_206675.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch`, an 8-row transcription and two real runs of
  `build_ft_imgtext.py`, all exit 0. They satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- **206231** (`textslots_prep`, the pisco chat): the 40-row build that verified hand-off 24e7ef. Not touched.
- Jobs of the live siblings `textarm` (205959, 206259), `passes` (206620) and `textonly` (206228, 206340, 206616)
  share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.27 / +3.67 pt, (ii) +0.47 / +0.20 pt | none |
| **T. the text-slot finetune** (seeds 42, 43) | **CLOSED — GATE 2 DOES NOT PASS**: +2.67 / +4.93 pt against a +5-at-both-seeds bar; no guard fails; training added nothing over the untrained read | only the second-line repeat reads remain (206674 / 206675), and they decide nothing |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) — **recommended NOT to fund** (`BLOCKED.md` section 2) | the owner's answer. The builder hand-off 24e7ef is done, so the twin set can be built the moment he opens the checkpoint — do not resume a half-built output dir made before that fix |

## Health evidence this wake (numbers, not adjectives)
- Finetunes: `sacct` COMPLETED 0:0, 21:28:59 / 21:40:44; `437/437` in both logs; `grep -ci "out of memory\|Traceback"`
  = 0 and 0 NaN in both; `[config_check] 7 difference(s), 0 unexpected -> OK` at `ft_ts_205425.out:123` and
  `ft_ts_205426.out:128`; `{'train_loss': '0.3676', 'epoch': '1'}` and `'0.3663', 'epoch': '1'`.
- Reads: nine `=== eval_seq set N rc=0` lines per job; 18 result files; `judge_unparseable` 0 everywhere; 0 empty
  predictions of 7,500 per seed; `grep -c exceeds` = 0 in both logs; 3 / 1 answers of 7,500 over 1,200 characters;
  slots per question 652.1 / 654.2 / 658.7 (image+text) and 429.8 / 430.4 / 431.9 (image). Both jobs were preempted
  and requeued (`Restarts` 2 and 1) and resumed from their per-set `.done` markers — the short final `Elapsed`
  (36:30 / 36:59) is not the cost; the sum over attempts is 2.59 / 2.41 GPU-h (`known_issues.md`, new row).
- **GPU-hours spent by this campaign: 54.6 of 115** (gate 0 0.41 · probe 3.56 · transcription 1.30 · smokes 1.18 ·
  finetunes 43.16 · gate-2 reads 5.00). **In flight: ≈ 3.6** (the two repeat reads) → ≈ 58 of 115 when they land,
  with arm N's 42 unspent and behind the owner. **Cells used: 21 of 32.** Submissions this wake: **2 of 2.**
  Disk **728 G** free, floor 200 G.

## Law changed this wake
- None. `CAMPAIGN.md` and `campaign.conf` are untouched; no bar was changed, lowered or re-read after its data.
  `known_issues.md` gained two rows: (1) an `eval_seq` read that was preempted and requeued shows a short final
  `Elapsed` and no generation lines for the sets it reused — take health from the result files, cost from `sacct`
  per attempt; (2) how to pool three 500-question blocks into the deciding n-1,500 file before `paired_judge.py`.

## Blockers / needs the owner
- **`BLOCKED.md` section 1 (open, from wake 13): the FORM of a pass mark.** Overtaken for gate 2 — the data landed
  at 08:22 before any answer, so gate 2 was judged at +5 at both seeds as written and failed. Kept open because
  gate 3's mark has the same flaw and because the question outlives this campaign. An update line records the
  outcome. **Nothing waits on it.**
- **`BLOCKED.md` section 2 (NEW this wake): the owner checkpoint before arm N (42 GPU-h).** Recommendation:
  **do not fund it** — the slot-matched image read already separates "the words" from "the extra slots" at
  −0.07 / +1.53 pt for 0 GPU-hours, so arm N would buy a tighter interval around a number already near zero.
  Options A (close, 0 h), B (fund arm N, 42 h), C (spend the 42 h on the HotpotQA lead instead, which needs its
  own law) are laid out with their numbers. **The repeat reads keep running while he decides.**

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 and gate-2 differences. It needs the
  arrow evaluation sets loaded, which may not happen on the login node, so it rides on a later CPU cell.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`.
