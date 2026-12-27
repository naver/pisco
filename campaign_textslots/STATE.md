# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 15 — 2026-12-26 10:30, woken by the wait condition (`wake-when job:206674,206675`): both second-line repeat
reads left the queue, COMPLETED. **Everything this law allows the wake to start is now done.** Gate 2 was read at
both seeds at the previous wake and does not pass; this wake filled the owner's second line on 3,135 document
questions never read before, and the effect **replicates** there. 0 submissions of 2 used. The only thing left is
the owner's checkpoint before arm N (`BLOCKED.md` section 2), so NEXT is `waiting-owner`.

## TL;DR — where this leaves the question (readable as an email)

**Settled**

- **GATE 2 — THE DECISION — DOES NOT PASS** (unchanged, read at the previous wake). Arm T (a finetune trained on
  pages that carry their image slots **and** the page's own transcribed words as extra slots) minus `ft_P` at the
  same seed (image slots only), judge accuracy, Qwen3-8B rubric judge, cap 512, n **1,500 paired document
  questions per seed**: **seed 42 .6767 vs .6500 = +2.67 pt [+0.4, +4.8]** (McNemar 159 won / 119 lost, p .019)
  and **seed 43 .6947 vs .6453 = +4.93 pt [+2.7, +7.1]** (174 / 100, p .000). PASS needs **≥ +5 pt with the
  interval above 0 at BOTH seeds** (`CAMPAIGN.md:66`): seed 42 misses by 2.33 pt, and it is 0.33 pt short of the
  +3 PROMISING floor, so the arm is neither PASS nor PROMISING as this law words it. Jobs 206245 / 206247 on
  finetunes 205425 / 205426; files `expQ/textslots/gate2/gate2_main.txt`.
  - **Blocking known positive, run first:** uncompressed .824 − `ft_P_s42` .650 = **+17.4 pt [+15.1, +19.7]**
    (bar ≥ +10), n 1,500, `expQ/textslots/gate0/instrument.txt:25`.
  - **No guard fails** (a loss counts only at ≥ 2 pt with its interval wholly below 0): photographs
    **−1.27 pt [−2.7, +0.3]** / **+0.47 pt [−1.1, +1.9]**; multi-passage text (MRQA) **+0.27** / **+0.60 pt**;
    HotpotQA at 10 paragraphs **+4.00 pt [+2.0, +6.0]** / **+4.60 pt [+2.6, +6.7]** — both seeds *gain*.
    `expQ/textslots/gate2/gate2_guards.txt`.
- **NEW THIS WAKE — THE OWNER'S SECOND LINE IS FILLED AT BOTH SEEDS AND THE EFFECT REPLICATES** (it REPORTS and
  decides nothing in this law, `CAMPAIGN.md:70-74`). Arm T − `ft_P` at the same seed, judge accuracy, paired per
  `query_id`; all figures in `expQ/textslots/gate2b/second_line.txt`:
  - **(b) the repeat set `eval_data/bigeval_docqa_imgtext_new`, 3,135 document questions never read before**
    (jobs 206674 / 206675; control = the recorded reference reads 204783 / 204784 restricted to the same ids):
    **seed 42 .6510 vs .6191 = +3.19 pt [+1.8, +4.6]** (McNemar 324 / 224, p .000) and
    **seed 43 .6612 vs .6147 = +4.66 pt [+3.3, +6.2]** (344 / 198, p .000); **pooled over both seeds
    +3.92 pt [+2.9, +4.9]**, n 6,270 question-seed pairs.
  - **(c) pooled over the law's 1,500 + these 3,135 = 4,635 questions per seed:** seed 42 **+3.02 pt [+1.9, +4.2]**,
    seed 43 **+4.75 pt [+3.5, +5.9]**; over both seeds (9,270 pairs) **+3.88 pt [+3.1, +4.7]**, p .000.
  - **(a) the law's 1,500 questions, pooled over seeds** (unchanged): **+3.80 pt [+2.2, +5.3]**, 333 / 219.
  - All three **pass** the owner's 2026-12-24 future-campaign rule (pooled ≥ +2 pt, both seeds positive) and all
    three are **below** this campaign's own +5-at-each-seed mark, which is what decided gate 2.
  - Per source on the repeat set, pooled: InfographicVQA **+3.5 pt [+1.8, +5.1]** (n 3,010), MP-DocVQA
    **+4.4 pt [+3.1, +5.6]** (n 3,260). **The repeat set holds no slide questions** — on the law's 1,500,
    SlideVQA was the one source the words did not help (−1.0 pt), so (b) measures the effect where it exists.
  - **Caveat that applies to (a), (b) and (c) alike (verifier correction):** in every one the two sides are
    different jobs. (a) pairs `pool_T_imgtext_s42.json` (job 206245, read 2026-12-26) against
    `gate1/pool_img_s42.json` (job 204964, read 2026-12-25); (b) pairs 206674/206675 against the 2026-12-24
    control reads. Their six evaluation-code md5s are identical, but `docs/batching_diagnosis.md` allows a
    0.5–0.7 pt systematic between reads of unlike batch shape, so treat every interval above as that looser.
- **BOTH REPEAT READS ARE COMPLETE AND HEALTHY** (jobs 206674 / 206675, `best`): COMPLETED 0:0 in **1:29:29**
  (homer-019) and **1:31:08** (homer-012) = **3.01 GPU-h** for the pair, no requeue, `eval_seq set 1 rc=0` in
  both. **3,135 of 3,135 rows judged** per read, `judge_unparseable` **0**, **0 empty** predictions, 0 and 2
  answers above 1,200 characters, **0 `exceeds`** in either log, **slots per question 727.6** (the law's expected
  727.6) against the control's 448.1 = **1.62×**. The six eval-code md5s equal the frozen reference AND the
  control reads' own logs (eval_seq `a0a2a212`, eval_mnt `900ddc3e`, eval_mm_4b `b46cb720`, eval_mm_docqa
  `ef3c2b35`, judge_mm_docqa `02bc8748`, model.py `2a1cc007`; the control logs add mm_collator `5a8bb256`).
  The 3,135 ids are a verified subset of the control files' 5,000 (`subset True`, intersection 3,135 at both seeds).
- **THE FINDING BEHIND THE NUMBER: 43 GPU-hours of training produced no measurable gain over not training.**
  Arm T minus arm P (the same text slots read by the untrained reference chain) on the same image+text questions:
  **−0.60 pt [−2.6, +1.5]** p .596 at seed 42 and **+1.27 pt [−0.8, +3.3]** p .244 at seed 43, n 1,500 each; the
  untrained read already had +3.27 / +3.67. **This is a non-detection, not a proof of zero**: at n 1,500 the
  interval is about ±2 pt, so a true gain up to ≈ 2–3 pt would not have been seen (verifier, `VERIFY.md`
  2026-12-26_0824). `expQ/textslots/gate2/gate2_reported.txt:63,65`.
- **THE WORDS ARE NOT SHOWN TO BEAT A MATCHED SLOT BUDGET.** Arm T image+text minus the reference read with image
  slots at 5 tokens instead of 8 (687.4 slots against 655.0, no transcription at all): **−0.07 pt [−2.4, +2.1]**
  p .952 and **+1.53 pt [−0.5, +3.5]** p .171, n 1,500 per seed — again a non-detection at ±2 pt. Indexing:
  **+0.317 s/page** for the words on the law's sets (**+0.343 s/page** on the repeat set: 0.189 transcribe +
  0.154 extra compression) against **+0.002 s/page** for the finer-slot knob.
- **TRAINING ON BOTH KINDS OF SLOTS COSTS THE IMAGE-ONLY PATH — at one seed and pooled, not at both seeds.**
  Arm T read on pages with no transcription minus `ft_P` on the same input: **−3.73 pt [−5.8, −1.7]** p .000 at
  seed 42 but **−1.40 pt [−3.5, +0.7]** p .210 at seed 43 (its interval includes 0); pooled n 3,000
  **−2.57 pt [−4.0, −1.1]** p .001. The trained model does read its text slots — stripping them costs it
  **+6.40 / +6.33 pt** — it has simply become worse without them.
- **Per source**, arm T − `ft_P` on the law's 1,500, pooled over both seeds: InfographicVQA **+6.3 pt [+3.6, +9.3]**,
  MP-DocVQA **+6.1 pt [+3.4, +8.8]**, SlideVQA **−1.0 pt [−3.3, +1.3]**. Same shape as the untrained probe.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  arm T image+text **14.7 / 12.9 pt**, arm T image-only 21.1 / 19.3 pt, reference images only 17.4 / 17.9 pt.
- **BOTH FINETUNES COMPLETE AND HEALTHY** (205425 / 205426, `best`): COMPLETED 0:0 in 21:28:59 and 21:40:44 =
  **43.16 GPU-h**, **437/437 steps = 28,000 rows = 1 epoch** each, 0 NaN, 0 OOM, 0 traceback, config check
  **7 difference(s), 0 unexpected → OK**, train_loss **0.3676 / 0.3663**, models in `expQ/textslots/ft_T_s4{2,3}/model`.
- **BOTH NINE-SET GATE-2 READS COMPLETE AND HEALTHY** (206245 / 206247, `best`, 5.00 GPU-h over three preemption
  requeues): nine `eval_seq set N rc=0` per seed, 18 result files, every row judged, `judge_unparseable` 0
  everywhere, 0 empty of 7,500 per seed, 0 `exceeds`, 3 and 1 answers over 1,200 characters, slots per question
  652.1 / 654.2 / 658.7 on the image+text blocks (bar: within 2 % of 654.5).
- **GATE 1 PASSED** (unchanged): (i) image+text − image **+3.27 / +3.67 pt**, n 1,500 per seed, both sides from
  the same job (204964 / 204965), identity check 1500/1500; (ii) the same against image slots at 5 tokens
  **+0.47 / +0.20 pt**, pooled +0.33 [−1.0, +1.7]. **provisional: the SIGN of (ii) is not established** — its two
  sides are different jobs reading different sets, and the batching caveat above applies. Read it as "the words
  are not worse than the cheaper knob". The trained version of the same contrast, inside one model, says the same
  (−0.07 / +1.53).
- **GATE 0 CLOSED AND PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber (FAIL branch: one
  program on both sides), (c) the nine evaluation sets, (d) the plumbing. Jobs 204834 / 204839 / 204869 / 204887 /
  204888 / 204942, all `closed`.
- **Train-vs-evaluation page overlap, settled from a recorded run at 0 GPU-h:** against `mm_docqa_1500_1m`,
  **48 pages pixel-confirmed, touching 5 of the 1,500 deciding questions (0.33 %)**, `exact_hash` 0
  (`expQ/dedup/run_196450/dedup.json`) — a ceiling of 0.33 pt on the headline, against a gate band of ±2 pt.

**Open, and running**
- **Nothing.** No job of this campaign is in the queue, and this law leaves the wake nothing it may start.

## This wake's decisions
1. **Filled the law's second line and nothing else.** Health of both reads first (every row judged, 0
   unparseable, 0 empty, 0 `exceeds`, slots 727.6, md5s equal on both sides, the 3,135 ids a verified subset of
   the control's 5,000), then the pairings. No GPU-hour was spent: the controls were already on disk.
2. **Worded the three null findings as non-detections**, as the verifier's `VERIFY.md` asked, and marked that the
   image-only cost holds at seed 42 and pooled but not at seed 43.
3. **Launched nothing** (0 of 2 submissions). Gate 2 is read at both seeds — the law's stop rule — and arm N is
   behind the owner checkpoint.
4. **`docs/textslots_results.md` rewritten** with a new section 3 (the second line, its three figures, its health
   and its two caveats); sections renumbered, the finetune table and the spend line updated.
   `expmon display --exp textslots` refreshed (21 rows). One `expmon handoff tell` posted to the siblings.
5. **`BLOCKED.md` section 2 updated with the repeat figures**; the recommendation (do not fund arm N) is unchanged
   and the question stays open. Nothing killed, no code touched, no bar moved.

## What happens at the next wake
NEXT is **`waiting-owner`**: only the owner's answer on `BLOCKED.md` section 2 can unblock anything.
- **If he takes option A (do not fund arm N, 0 GPU-h):** the next wake writes `RETRO.md` Lessons, journals the
  retro gripe line and calls `expmon campaign standby` — the law's stop rule is already met.
- **If he takes option B (fund arm N, 42 GPU-h):** the twin set is built from `build_ft_imgtext.py --shuffle_text`
  (hand-off 24e7ef is done, so build fresh — never resume a half-built output dir made before that fix), then two
  finetunes at ~21.6 h each and one three-set read per seed, judged at gate 3.
- **If he takes option C (the HotpotQA lead):** that is a different question and needs its own law; this campaign
  would close first.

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
| **206674** | second-line repeat read, seed 42 | **COMPLETED 0:0 in 1:29:29, `best`** (1.49 GPU-h) | 3,135 new questions, judge .6510 vs control .6191 = **+3.19 pt** | `expQ/longdoc/eval_seq_206674.out` |
| **206675** | second-line repeat read, seed 43 | **COMPLETED 0:0 in 1:31:08, `best`** (1.52 GPU-h) | 3,135 new questions, judge .6612 vs control .6147 = **+4.66 pt** | `expQ/longdoc/eval_seq_206675.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch`, an 8-row transcription and two real runs of
  `build_ft_imgtext.py`, all exit 0. They satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- **206231** (`textslots_prep`, the pisco chat): the 40-row build that verified hand-off 24e7ef. Not touched.
- **204783 / 204784** (label `lowrate`): the reference reads over `mm_docqa_5000_1m` used as this wake's control.
  **Read only** — no file of theirs was rewritten.
- Jobs of the live siblings `textarm` (205959, 206259), `passes` (206620) and `textonly` (206228, 206616, 206769)
  share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.27 / +3.67 pt, (ii) +0.47 / +0.20 pt | none |
| **T. the text-slot finetune** (seeds 42, 43) | **CLOSED — GATE 2 DOES NOT PASS**: +2.67 / +4.93 pt against +5 at both seeds; no guard fails; the training added nothing measurable over the untrained read; the second line (3,135 new questions) replicates the effect at +3.19 / +4.66 pt and decides nothing | none |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) — **recommended NOT to fund** (`BLOCKED.md` section 2) | the owner's answer. The builder hand-off 24e7ef is done, so the twin set can be built the moment he opens the checkpoint — do not resume a half-built output dir made before that fix |

## Health evidence this wake (numbers, not adjectives)
- `sacct`: both reads COMPLETED 0:0, Restarts 0, 01:29:29 (homer-019) and 01:31:08 (homer-012).
- Result files `expQ/textslots/ft_T_s4{2,3}/eval/mm_docqa_pisco_k8_px1003520_chunk_cml256_mnt512_bigeval_docqa_imgtext_new.json`:
  `n` 3135, `judge_unparseable` 0, `judge` .65104 / .66124, `judge/infovqa` .5143 / .5243 (n 1,505),
  `judge/mpdocvqa` .7773 / .7877 (n 1,630), `time_compress_mean_s` 1.0467 / 1.0461 against the control's
  0.4323 / 0.4301, mean answer 14.9 / 16.0 characters, 0 empty, 0 and 2 answers over 1,200 characters.
- `grep -c exceeds` = 0 in both logs; the six md5s printed at the head of each log equal those of the control
  reads 204783 / 204784.
- **GPU-hours spent by this campaign: 57.6 of 115** (gate 0 0.41 · probe 3.56 · transcription 1.30 · smokes 1.18 ·
  finetunes 43.16 · gate-2 reads 5.00 · repeat reads 3.01). **In flight: 0.** Arm N's 42 are unspent and behind
  the owner. **Cells used: 21 of 32.** Submissions this wake: **0 of 2.** Disk **718 G** free, floor 200 G.

## Law changed this wake
- None. `CAMPAIGN.md` and `campaign.conf` are untouched; no bar was changed, lowered or re-read after its data.
  `known_issues.md` gained one row (pairing a read against a recorded superset read: let `paired_judge.py` take
  the intersection, but check the subset relation and the judge prompt / model first).

## Blockers / needs the owner
- **`BLOCKED.md` section 2 — the owner checkpoint before arm N (42 GPU-h). This is the only thing left.**
  Recommendation: **option A, do not fund it, 0 GPU-h** — the slot-matched image read already separates "the
  words" from "the extra slots" at −0.07 / +1.53 pt, so arm N would buy a tighter interval around a number
  already near zero. Options B (fund arm N, 42 h) and C (spend the 42 h on the HotpotQA lead, which needs its own
  law) are laid out with their numbers. An update line records that the repeat reads replicate the effect
  (+3.19 / +4.66 pt on 3,135 new questions) and change no recommendation.
- **`BLOCKED.md` section 1 (open since wake 13): the FORM of a pass mark.** Overtaken for gate 2 — the data landed
  before any answer, so gate 2 was judged at +5 at both seeds as written. Kept open because gate 3's mark has the
  same flaw and because the question outlives this campaign. **Nothing waits on it.**

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 and gate-2 differences. It needs the
  arrow evaluation sets loaded (a CPU cell) **and a script this campaign may not write** (`CAMP_PATCH_LINES=0`),
  so it would cost a hand-off to the pisco chat. Not worth one: the campaign's answer does not turn on it.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`.
