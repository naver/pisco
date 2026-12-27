# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 16 — 2026-12-27 23:24, woken by the owner (`GATE` + `REQUEST`). **The owner answered both open questions
and the campaign is CLOSED.** Nothing was launched (0 of 2 submissions), no GPU-hour was spent, no job of this
campaign has been in the queue since 2026-12-26. Final spend **57.6 of 115 GPU-h**, **21 of 32 cells**.

## TL;DR — where this leaves the question (readable as an email)

**The question the campaign was asked is answered, and the answer is no.** A model trained on pages that carry
their own transcribed words as extra `<MEM>` slots does **not** gain 5 points at both seeds on documents. It
gains **+2.67 / +4.93 pt** (pooled +3.80), the gain is real and replicates on 3,135 never-read questions, but the
training bought none of it and a cheaper knob matches it.

**Settled**

- **THE OWNER CLOSED THE CAMPAIGN THIS WAKE** (`REQUEST` 2026-12-27 23:08, his words "do as recommended", twice;
  the file is executed and deleted, its text kept in git and in `/tmp/textslots_BLOCKED_answered_2026-12-27.md`):
  - **Answer 1 — the FORM of a pass mark.** From 2026-12-27 every pass mark of this law is written **pooled over
    the two seeds with both seeds positive**: gate 2 PASS = **pooled ≥ +4 pt**, PROMISING = **pooled +2 to +4 pt**,
    gate 3 (had arm N been funded) = **pooled ≥ +2 pt**. **Gate 2 is NOT re-read** — its data landed before the
    answer and this law forbids re-reading a bar after its data — so its verdict **stays DOES NOT PASS**
    (pooled +3.80 pt), by the owner's own instruction. Recorded and changing nothing: under the pooled wording the
    same +3.80 pt would have fallen in the **PROMISING** band, not PASS. Written into `CAMPAIGN.md` (gate 2
    bullet, gate 3 line) and `docs/textslots_results.md` section 6.
  - **Answer 2 — arm N is NOT funded** (option A, **0 of its 42 GPU-h**). The slot-matched image control had
    already separated "the page's words" from "the extra slots" at **−0.07 / +1.53 pt** for 0 extra GPU-h.
    Gate 3 is never armed; the law's stop rule ("gate 2, and gate 3 if armed, read at both seeds") is MET.
- **GATE 2 — THE DECISION — DOES NOT PASS** (judged 2026-12-26, unchanged). Arm T (a finetune trained on pages
  that carry their image slots **and** the page's own transcribed words as extra slots) minus `ft_P` at the same
  seed (image slots only), judge accuracy, Qwen3-8B rubric judge, cap 512, n **1,500 paired document questions
  per seed**: **seed 42 .6767 vs .6500 = +2.67 pt [+0.4, +4.8]** (McNemar 159 / 119, p .019) and **seed 43
  .6947 vs .6453 = +4.93 pt [+2.7, +7.1]** (174 / 100, p .000); **pooled +3.80 pt [+2.2, +5.3]**, n 3,000,
  333 / 219. The mark it was judged against was **≥ +5 pt with the interval above 0 at BOTH seeds**: seed 42
  misses by 2.33 pt and is 0.33 pt under the then PROMISING floor. Jobs 206245 / 206247 on finetunes
  205425 / 205426; `expQ/textslots/gate2/gate2_main.txt:7,17,27`.
  - **Blocking known positive, run first:** uncompressed .824 − `ft_P_s42` .650 = **+17.4 pt [+15.1, +19.7]**
    (bar ≥ +10), n 1,500, `expQ/textslots/gate0/instrument.txt:25`.
  - **No guard fails** (a loss counts only at ≥ 2 pt with its interval wholly below 0): photographs
    **−1.27 pt [−2.7, +0.3]** / **+0.47 pt [−1.1, +1.9]**; multi-passage text (MRQA) **+0.27** / **+0.60 pt**;
    HotpotQA at 10 paragraphs **+4.00 pt [+2.0, +6.0]** / **+4.60 pt [+2.6, +6.7]** — both seeds *gain*.
    `expQ/textslots/gate2/gate2_guards.txt:7,15,23,33,41,49`.
- **THE OWNER'S SECOND LINE IS FILLED AT BOTH SEEDS AND THE EFFECT REPLICATES** (it REPORTS and decides nothing
  in this law, `CAMPAIGN.md:70-74`). Arm T − `ft_P` at the same seed, paired per `query_id`; all figures in
  `expQ/textslots/gate2b/second_line.txt`:
  - **(b) the repeat set `eval_data/bigeval_docqa_imgtext_new`, 3,135 document questions never read before**
    (jobs 206674 / 206675; control = the recorded reference reads 204783 / 204784 restricted to the same ids):
    **seed 42 .6510 vs .6191 = +3.19 pt [+1.8, +4.6]** (324 / 224, p .000) and **seed 43 .6612 vs .6147 =
    +4.66 pt [+3.3, +6.2]** (344 / 198, p .000); **pooled +3.92 pt [+2.9, +4.9]**, n 6,270 question-seed pairs.
  - **(c) pooled over the law's 1,500 + these 3,135 = 4,635 questions per seed:** seed 42 **+3.02 pt [+1.9, +4.2]**,
    seed 43 **+4.75 pt [+3.5, +5.9]**; over both seeds (9,270 pairs) **+3.88 pt [+3.1, +4.7]**, p .000.
  - All three **pass** the owner's 2026-12-24 future-campaign rule (pooled ≥ +2 pt, both seeds positive) and all
    three are **below** the +5-at-each-seed mark that decided gate 2.
  - Per source on the repeat set, pooled: InfographicVQA **+3.5 pt [+1.8, +5.1]** (n 3,010), MP-DocVQA
    **+4.4 pt [+3.1, +5.6]** (n 3,260). **The repeat set holds no slide questions** — on the law's 1,500,
    SlideVQA was the one source the words did not help (−1.0 pt), so (b) measures the effect where it exists.
  - **Caveat that applies to (a), (b) and (c) alike** (the verifier's one correction of 2026-12-26_1024, applied
    at the 2026-12-27 10:24 wake and re-checked here — **the standing ALERT is spent and was deleted at this wake**): in every one the two
    sides are different jobs. (a) pairs `pool_T_imgtext_s42.json` (job 206245, read 2026-12-26) against
    `gate1/pool_img_s42.json` (job 204964, read 2026-12-25); (b) pairs 206674 / 206675 against the 2026-12-24
    control reads. Their six evaluation-code md5s are identical, but `docs/batching_diagnosis.md` allows a
    0.5–0.7 pt systematic between reads of unlike batch shape, so treat every interval above as that looser.
- **THE FINDING BEHIND THE NUMBER: 43 GPU-hours of training produced no measurable gain over not training.**
  Arm T minus arm P (the same text slots read by the untrained reference chain) on the same image+text questions:
  **−0.60 pt [−2.6, +1.5]** p .596 at seed 42 and **+1.27 pt [−0.8, +3.3]** p .244 at seed 43, n 1,500 each; the
  untrained read already had +3.27 / +3.67. **This is a non-detection, not a proof of zero**: at n 1,500 the
  interval is about ±2 pt, so a true gain up to ≈ 2–3 pt would not have been seen.
  `expQ/textslots/gate2/gate2_reported.txt:63,65`.
- **THE WORDS ARE NOT SHOWN TO BEAT A MATCHED SLOT BUDGET.** Arm T image+text minus the reference read with image
  slots at 5 tokens instead of 8 (687.4 slots against 655.0, no transcription at all): **−0.07 pt [−2.4, +2.1]**
  p .952 and **+1.53 pt [−0.5, +3.5]** p .171, n 1,500 per seed — again a non-detection at ±2 pt. Indexing:
  **+0.317 s/page** for the words on the law's sets (**+0.343 s/page** on the repeat set: 0.189 transcribe +
  0.154 extra compression) against **+0.002 s/page** for the finer-slot knob. This is the control that made
  arm N unnecessary. `gate2_reported.txt:58,60`.
- **TRAINING ON BOTH KINDS OF SLOTS COSTS THE IMAGE-ONLY PATH — at one seed and pooled, not at both seeds.**
  Arm T read on pages with no transcription minus `ft_P` on the same input: **−3.73 pt [−5.8, −1.7]** p .000 at
  seed 42 but **−1.40 pt [−3.5, +0.7]** p .210 at seed 43 (its interval includes 0); pooled n 3,000
  **−2.57 pt [−4.0, −1.1]** p .001. The trained model does read its text slots — stripping them costs it
  **+6.40 / +6.33 pt** — it has simply become worse without them. `gate2_reported.txt:46,48,50,53,55`.
- **Per source**, arm T − `ft_P` on the law's 1,500, pooled over both seeds: InfographicVQA **+6.3 pt [+3.6, +9.3]**,
  MP-DocVQA **+6.1 pt [+3.4, +8.8]**, SlideVQA **−1.0 pt [−3.3, +1.3]** (`gate2_main.txt:28-30`). Same shape as
  the untrained probe.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  arm T image+text **14.7 / 12.9 pt**, arm T image-only 21.1 / 19.3 pt, reference images only 17.4 / 17.9 pt.
- **A LEAD THIS CAMPAIGN CANNOT CLOSE:** multi-paragraph text question answering (HotpotQA at 10 paragraphs)
  **gains +4.0 / +4.6 pt at both seeds**. Arm T's rows hold 8 chunked documents instead of 4 whole ones, and this
  campaign cannot separate that change from the words. It needs its own law — it is **not** a result here.
- **BOTH FINETUNES COMPLETE AND HEALTHY** (205425 / 205426, `best`): COMPLETED 0:0 in 21:28:59 and 21:40:44 =
  **43.16 GPU-h**, **437/437 steps = 28,000 rows = 1 epoch** each, 0 NaN, 0 OOM, 0 traceback, config check
  **7 difference(s), 0 unexpected → OK**, train_loss **0.3676 / 0.3663**, models in `expQ/textslots/ft_T_s4{2,3}/model`.
- **BOTH NINE-SET GATE-2 READS COMPLETE AND HEALTHY** (206245 / 206247, `best`, 5.00 GPU-h over three preemption
  requeues): nine `eval_seq set N rc=0` per seed, 18 result files, every row judged, `judge_unparseable` 0
  everywhere, 0 empty of 7,500 per seed, 0 `exceeds`, 3 and 1 answers over 1,200 characters, slots per question
  652.1 / 654.2 / 658.7 on the image+text blocks (bar: within 2 % of 654.5).
- **BOTH REPEAT READS COMPLETE AND HEALTHY** (206674 / 206675, `best`): COMPLETED 0:0 in 1:29:29 and 1:31:08 =
  **3.01 GPU-h**, no requeue, 3,135 of 3,135 rows judged per read, `judge_unparseable` 0, 0 empty, 0 and 2
  answers above 1,200 characters, 0 `exceeds`, slots per question **727.6** against the control's 448.1 = 1.62×,
  the six eval-code md5s equal the frozen reference and the control logs, the 3,135 ids a verified subset of the
  control files' 5,000.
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
- **Nothing. The campaign is closed** (`STAND-DOWN` written at this wake; the crontab is the owner's to clear
  with `expmon campaign disarm` when convenient). No arm is without a verdict, no job is in the queue, and
  `BLOCKED.md`, `REQUEST` and `GATE` are gone.

## This wake's decisions
1. **Executed the owner's `REQUEST` in full** (both sections), wrote both answers into `CAMPAIGN.md` — the pooled
   pass-mark form on the gate 2 bullet and the gate 3 line, "arm N NOT FUNDED" on the arm table and the owner
   checkpoint, "MET 2026-12-27" on the stop rule — then deleted `REQUEST`, `GATE` and the answered `BLOCKED.md`.
2. **Did NOT re-judge gate 2.** The owner's own words keep it DOES NOT PASS; the pooled reading (+3.80 pt =
   PROMISING under the new wording) is recorded beside it as information for the successor, never as a verdict.
3. **Launched nothing** (0 of 2 submissions), killed nothing, touched no sibling's file, wrote no code
   (`CAMP_PATCH_LINES=0`).
4. **Closed the deliverables:** `docs/textslots_results.md` rewritten (status line, section 6 now carries the
   owner's answer, the closing section replaced by a five-row "what a successor should take from here" table),
   `expmon campaign report` regenerated, `expmon display --exp textslots` refreshed (21 rows), one closing
   `expmon note`, one `expmon handoff tell` to the siblings (news `n6c6bea`).
5. **Verifier:** its single unsupported claim (the batching caveat wrongly exempting (a)) was fixed at the
   2026-12-27 10:24 wake and the corrected wording is re-checked and kept above; nothing else of `VERIFY.md`
   2026-12-26_1024 (19 supported, 1 provisional) needed action. The provisional gate 1(ii) sign stays
   `provisional:` as the verifier asked.
6. **Close-out:** `RETRO.md` with its Lessons, the `retro` journal line, then `expmon campaign standby`.

## What happens at the next wake
**There is no next wake.** `STAND-DOWN` is written, so every tick is a no-op until the owner removes it; `NEXT`
is `done`. What a successor campaign would start from is the five-row table at the end of
`docs/textslots_results.md`, and the one lead this law could not close (HotpotQA +4.0 / +4.6 pt at both seeds,
8 chunked documents per row versus 4 whole ones — a new question, not a result).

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
| — | **arm N, the wrong-words twin** | **NEVER STARTED, 0 of 42 GPU-h** | owner 2026-12-27: not funded | the slot-matched image control answered it at −0.07 / +1.53 pt |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch`, an 8-row transcription and two real runs of
  `build_ft_imgtext.py`, all exit 0. They satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- **206231** (`textslots_prep`, the pisco chat): the 40-row build that verified hand-off 24e7ef. Not touched.
- **204783 / 204784** (label `lowrate`): the reference reads over `mm_docqa_5000_1m` used as the second line's
  control. **Read only** — no file of theirs was rewritten.
- Jobs of the live siblings `textarm`, `passes` and `textonly` share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.27 / +3.67 pt, (ii) +0.47 / +0.20 pt (sign provisional) | none |
| **T. the text-slot finetune** (seeds 42, 43) | **CLOSED — GATE 2 DOES NOT PASS**: +2.67 / +4.93 pt (pooled +3.80) against +5 at both seeds; no guard fails; the training added nothing measurable over the untrained read; the second line replicates the effect on 3,135 new questions at +3.19 / +4.66 pt and decides nothing | none |
| **N. the wrong-words twin** | **CLOSED UNFUNDED** — owner 2026-12-27, 0 of 42 GPU-h | none |

## Health evidence this wake (numbers, not adjectives)
- **No job ran this wake**: `running=0 pending=0` on the tick's three sensor lines, every grid row `ended` with a
  verdict (13 `best`, 8 `closed`), `expmon campaign report` reports **0 arms without a verdict**.
- **GPU-hours spent by this campaign, final: 57.6 of 115** (gate 0 0.41 · probe 3.56 · transcription 1.30 ·
  smokes 1.18 · finetunes 43.16 · gate-2 reads 5.00 · repeat reads 3.01). **In flight 0. Unspent 57.4**, of which
  arm N's 42 are released by the owner's decision. **Cells 21 of 32. Submissions this wake 0 of 2.**
- Disk 2.0 T free under the project root (floor 200 G); 49 free GPUs at the wake, none needed.

## Law changed this wake
- **`CAMPAIGN.md` amended on the owner's authority (REQUEST 2026-12-27 23:08), nowhere else:** the pooled
  pass-mark form (gate 2 bullet), gate 3 marked never armed, the arm table and the owner checkpoint marked
  "arm N NOT FUNDED", the stop rule marked MET. **No bar was relaxed and no judged verdict changed**; gate 2 was
  not re-read. `campaign.conf`, the crontab, hooks and `~/.claude` untouched.
- `known_issues.md` gained one row (an owner answer about a pass mark that arrives after the gate's data).

## Blockers / needs the owner
- **None.** Both questions of `BLOCKED.md` are answered and the file is deleted. The only thing left for the
  owner is the housekeeping the wake may not do: `expmon campaign disarm` to remove the crontab lines (the
  campaign is already a no-op through `STAND-DOWN`), and pasting `SYNC.md` into `~/.claude/SYNC.md` if he wants
  the cross-cluster lesson carried over.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 and gate-2 differences. It needs the
  arrow evaluation sets loaded (a CPU cell) **and a script this campaign may not write** (`CAMP_PATCH_LINES=0`).
  Not worth a hand-off: the campaign's answer does not turn on it.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`;
  `expQ/textslots/` holds the transcriptions. Nothing is deleted by the wake — the owner's call.
