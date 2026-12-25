# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 11 — 2026-12-25 18:25. **Both text-slot finetunes are healthy at 12,800 of 28,000 rows (step 200 of 437,
0.46 epoch) and on schedule to end about 05:30 on 2026-12-26.** This wake launched nothing (0 of 2 submissions),
preserved the mid-training checkpoints before the trainer rotates them away, and **fixed the one claim the
read-only verifier marked unsupported: the page's words cost 2.00× the reference finetune's training time per
step, not the 2.30× wake 10 recorded.**

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 1 PASSES — both halves, both seeds, so arm T is funded.** (Unchanged this wake.)
  - **(i) the page's own words as extra slots, against the same pages as images only** (bar ≥ +3 pt with the
    95 % interval above 0 at both seeds): **seed 42 +3.3 pt [+1.3, +5.0]** (McNemar 119 won / 70 lost, p .000),
    **seed 43 +3.7 pt [+1.9, +5.5]** (125 / 70, p .000), n 1,500 paired per seed, both sides from the same job
    (204964 / 204965, identity check 1500/1500). Pooled n 3,000 question-seed pairs: **+3.47 pt [+2.2, +4.6]**,
    244 / 140, p .000. `expQ/textslots/gate1/gate1_i.txt`, `gate1_pooled.txt`.
  - **(ii) those words against the same slot budget spent on finer image slots** (bar ≥ 0 pt at both seeds with
    the pooled interval not wholly below 0): **seed 42 +0.47 pt [−1.5, +2.5]** (121 / 114, p .696, job 204943),
    **seed 43 +0.20 pt [−1.8, +2.2]** (113 / 110, p .893, job 205060), **pooled +0.33 pt [−1.0, +1.7]**
    (234 / 224, p .674). The bar is cleared on the recorded files. **provisional: the SIGN of this difference is
    not established** — the two sides are different jobs on different nodes reading different sets, and this
    project's `docs/batching_diagnosis.md` allows a 0.5–0.7 pt systematic between reads of unlike batch shape,
    which is the size of the whole difference. Read it as "the words are not worse than the cheaper knob",
    never as "the words are better".
  - The honest reading travels with the gate: of the **+3.47 pt** the words buy, **+3.13 pt [+1.9, +4.4]** is
    bought by the cheaper knob alone (image slots at 5 tokens instead of 8, pooled n 3,000, 237 / 143, p .000)
    at **+0.002 s/page**, while the words cost **+0.31 s/page** of indexing.
- **Per source, pooled over both seeds** (deciding nothing): words − images **InfographicVQA +4.9 pt [+2.5, +7.3]**,
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**; that half also holds per seed
  (InfoVQA +4.2 / +5.6, MP-DocVQA +4.4 / +5.4, SlideVQA +1.2 / 0.0). **provisional for the words − finer-image-slots
  half**: pooled it reads InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt, but per
  seed InfoVQA is **+2.8 [−0.8, +6.4]** and **+2.6 [−1.0, +6.2]** — it clears 0 only by counting two correlated
  seed reads of the same questions as independent pairs. So what may be left after the slot budget is paid for is
  an infographic effect, **not separated from noise at this size**.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  images only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap on 10.2 % of pages
  against the slow one's 5.1 %, bar ±5 pt); "PASS" means the law's answer to that failure — one transcriber on
  both sides — was taken, not that every bar was met.
- **ARM T's data stage is COMPLETE and healthy.** 19,380 distinct finetune pages transcribed (job 205160, `best`,
  1.30 GPU-h of the 12 budgeted; 0 empty, 2,600 = 13.4 % at the 1,024-token cap, 0.189 s/page, same program /
  prompt / 1,003,520 px / 1,024-token cap as the evaluation side, so the campaign's invariant holds). The training
  set (job 205246, `best`, CPU, 0 GPU-h): `data/textslots_ft_imgtext_20k` holds **20,000 of 20,000 rows**, 80,000
  page slots, **0 empty transcriptions**, each page its image **then its own** words; audited row by row through
  the finetune's own collator: decoder tokens max **1,152** (bar ≤ 2,048), **691.9 `<MEM>` slots per row**.
- **THE 20-STEP CHECK PASSED ON THE REAL DATA PATH** (job 205317, `best`, 1.15 GPU-h): 20/20 steps = **1,280 rows**
  at effective batch 64, **0 NaN, 0 OOM, 0 traceback**, config check **0 unexpected**, train_loss **0.4905**
  against the reference finetune's own 20-step smoke **0.5185** (job 194988, same start model).
- **CORRECTED THIS WAKE — the page's words cost 2.00× the reference's training time per step, not 2.30×.**
  Like for like, over the SAME step window and the same eval / save cadence (`eval_steps` and `save_steps` are
  100 in both recipes): arm T **177.3 s/step** (seed 42) and **174.6** (seed 43) over steps 100→200, against
  `ft_P_s42` (job 194989, image slots only) at **88.7 s/step** over its own steps 100→200 (88.0 and 88.8 over the
  next two windows, `train_runtime` 3.875e+04 / 437 = 88.7). **Wake 10's denominator was tqdm's smoothed final
  display (75.02 s/it), not elapsed time** — the read-only verifier caught it (`VERIFY.md` 2026-12-25_0754) and
  the law, `known_issues.md` and the smoke's verdict now carry the corrected number with the wrong one marked.
  The compressor-token argument (document rows go from ~1,760 to ~4,100 tokens = 2.33×) is a **ceiling** on a
  whole cell's ratio, not an explanation of it: 8,000 of the 28,000 rows are one-image photo rows, unchanged in
  both arms, and part of every step is fixed cost. **Nothing about the schedule or the money changes** — arm T's
  own 175 s/step was right, so 21.6 h per seed, `--time 27:00:00` and 43.2 GPU-h for the pair all stand.

**Open, and running**
- **ARM T, BOTH FULL CELLS — the campaign's first trained models, now 46 % through their one epoch.**
  `scripts/textslots/ft_ts.sbatch T <seed>`, 437 steps = **28,000 rows = 1 epoch** each (20,000 image+text
  document rows + the 8,000 unchanged photo rows), bs 1 × accum 64, lr 2e-5, bf16, CML 256, 1,003,520 px, start
  `expQ/rebuild/P/model`, `topk_docs` 4→8, `chunk_docs` false→true, `decoder_max_length` 1024→1152.
  - **seed 42 — job 205425**, RUNNING on homer-006, **12,800 of 28,000 rows seen**, 177.3 s/step.
  - **seed 43 — job 205426**, RUNNING on homer-012, **12,800 of 28,000 rows seen**, 174.6 s/step.
  - **Health at 12,800 rows, both clean**: 0 NaN, 0 OOM, 0 traceback; config check `7 difference(s),
    0 unexpected -> OK` at launch against each seed's OWN recorded reference. Training loss seed 42
    **0.591 → 0.376** (mean 0.366 over steps 110–200), seed 43 **0.561 → 0.319** (mean 0.359); grad norm stays in
    0.10–0.84 with no spike; held-out loss seed 42 0.3100 → 0.3109, seed 43 0.3023 → 0.2932.
    The reference `ft_P_s42` at the same rows seen reads train loss mean 0.4086 and held-out 0.3596 —
    **lower loss here is NOT a result**: the two in-training evaluation sets hold different inputs (text slots
    against none), which is also why arm T's in-training Rouge-L (0.868 / 0.850 against 0.525) says nothing.
    The law is explicit that a training loss decides nothing; the judge read at the end does.
  - Expected to finish about **05:30 on 2026-12-26**, inside `--time 27:00:00` (deadline ~11:00).

## This wake's decisions
1. **Fixed the verifier's one unsupported claim first**, before anything else: `CAMPAIGN.md` "Budget and caps",
   `known_issues.md` and the smoke verdict of job 205317 now state **2.00×** with the like-for-like evidence, and
   keep the wrong 2.30× visible and marked. The corrected figure was also posted to the sibling campaigns
   (`nf80ff1`), because this morning's news line `nec6a5c` told them 2.3×.
2. **Preserved the mid-training checkpoints of BOTH seeds**, 0 GPU-h, 12.4 GB:
   `expQ/textslots/ft_T_s4{2,3}_step100/checkpoint-100` and `…_step200/checkpoint-200` (every file but
   `optimizer.pt` / `scheduler.pt`; file sizes verified equal to the source). `save_total_limit: 2` deletes
   `checkpoint-100` when `checkpoint-300` is written (≈ 22:50 today) and `checkpoint-200` when `checkpoint-400`
   is written (≈ 03:40 tomorrow, before the next wake), and `known_issues.md` records campaign freeze losing its
   reference step-100 exactly this way. Nothing is scheduled to read them: they exist so that **if** gate 2 lands
   low, the question "at which point in training is the untrained head start erased?" can be answered from
   6,400 / 12,800 / 28,000 rows without retraining anything.
3. **No submission** (0 of 2). Nothing in the law is waiting on a cell: arm T's reads come after arm T, arm N is
   behind the owner checkpoint, and gate 1 is closed.

## What happens at the next wake
The next wake is the **gate-2 read**, on `wake-when job:205425,205426` (the tick tests it every few minutes, so
the wake lands within minutes of the second cell ending) with `full` — it launches and decides.
1. **Health first, before a GPU-hour is spent on a read**: 437/437 steps = 28,000 rows = 1 epoch, 0 NaN / OOM /
   traceback, config check 0 unexpected, last-10 loss beside `ft_P`'s, `sacct` COMPLETED 0:0, and
   `expQ/textslots/ft_T_s<seed>/model` written.
2. **Then the reads. Sizing measured this wake, so the next wake does not have to look it up:**
   - **The deciding read, per seed** — `scripts/longdoc/eval_seq.sbatch <model> pisco` with the SAME six-set line
     as jobs 204964 / 204965 (`DML=839` `_img_500_vl`, `DML=834` `_img_500_r2vl`, `DML=833` `_img_500_r3`, then
     `TOPK=8 CHUNK=1 CML=256`, `DML=1361` `_imgtext_500_vl`, `DML=1348` `_imgtext_500_r2vl`, `DML=1344`
     `_imgtext_500_r3`), `--env MNT=512 --env PX=1003520`, `-p gpu-be --exclude='homer-[005-009]'`.
     **Measured 1:18:58** for exactly this line → `--time 2:30:00`, ≈ 1.3 GPU-h. It gives the 1,500 deciding
     image+text questions AND the reported image-only read in one job.
   - **The guards, per seed** — photographs `mm_naturalqa_1500` (defaults), then `CML=4096 text_mrqa_ood_1500`,
     then `TOPK=10 text_hotpotqa_1500`, in that order, which reproduces the control file names exactly.
     **The control side needs NO re-read, found this wake**: `expQ/firstshot/ctl_P_s4{2,3}/eval/` already holds
     ft_P's photographs (.686 / .679), MRQA and HotpotQA-k10 reads written on **today's** md5s
     (`eval_mm_4b.sh b46cb720`, `model.py 2a1cc007`, jobs 196714 / 196715 / 196756 / 198529), so they pair
     directly with arm T. Measured parts: photographs ≈ 30 min, MRQA ≈ 20, HotpotQA-k10 24:35 → `--time 2:00:00`.
   - **The repeat set (law gate 2, second line (b), read at both seeds in every case)** —
     `eval_data/bigeval_docqa_imgtext_new` at `TOPK=8 CHUNK=1 CML=256 DML=1376`, paired against the control reads
     already on disk (jobs 204783 / 204784). Anchor: 1:29:21 for 5,000 questions at 431 slots → ≈ 1.0–1.6 GPU-h.
   - **Sequencing under `CAMP_MAX_SUBMIT_PER_WAKE=2`**: the deciding read for both seeds goes out first (2
     submissions, both on `gpu-be`), guards and the repeat set follow at the next wake; or, if the queue is
     clear, the deciding + guard sets can be one `eval_seq` job per seed (9 sets, ≈ 2:40 of work, `--time
     3:30:00`) — eval_mnt's per-set done markers let a preempted job resume at the set it reached.
3. **Gate 2 is then read as the law words it**: arm T on the three image+text blocks (n 1,500) against
   `ft_P_s<same seed>` on the image blocks, **PASS = ≥ +5 pt with the CI above 0 at BOTH seeds** and no guard
   losing ≥ 2 pt with its CI wholly below 0; **+3 to +5 at both seeds = PROMISING**, which goes to the owner as
   ONE question and starts nothing.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED 0:0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED 0:0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds` | `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED 0:0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.163 s/page, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED 0:0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, answer in text 438/500 | `eval_data/…_500_r3` |
| 204943 | arm P seed 42, images at 5 tokens per slot | COMPLETED 0:0 in 27:46, `best` | judge .6780, +2.80 pt over the same-job image read | `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets (3 image + 3 image+text) | COMPLETED 0:0 in 1:18:58, `best` | .6500 / .6827 = **+3.27 pt [+1.3,+5.0]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204964.out` |
| 204965 | arm P seed 43, the same six sets | COMPLETED 0:0 in 1:18:52, `best` | .6453 / .6820 = **+3.67 pt [+1.9,+5.5]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204965.out` |
| 205060 | arm P seed 43, images at 5 tokens per slot | COMPLETED 0:0 in 28:04, `best` | judge .6800; gate 1(ii) seed 43 **+0.20 pt [−1.8,+2.2]** p .893 → **gate 1 PASSES** | `expQ/longdoc/eval_mnt_205060.out` |
| 205160 | arm T step 1, finetune-page transcription | COMPLETED 0:0 in 1:18:06, `best` | 19,380 pages, 0 empty, 2,600 at cap, 0.189 s/page, 1.30 GPU-h | `expQ/textslots/tx_ft/part_0.jsonl` |
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h, `closed` | 8 CPUs could not land on `gpu-be` | replaced by 205246 |
| 205246 | arm T step 2, the row build | COMPLETED 0:0 in 23:05, `best` | 20,000 rows, 80,000 pages, 0 empty, dml 1,152, 691.9 slots/row | `data/textslots_ft_imgtext_20k/stats.json` |
| 205247 | arm T seed 42, 20-step smoke, first attempt | FAILED 1:0 in 1:43, `closed` | crashed in `concatenate_datasets` on the `doc_images` decode flag; 0 steps | `expQ/textslots/ft_ts_205247.out:120` |
| 205317 | arm T seed 42, 20-step smoke, relaunch | COMPLETED 0:0 in 1:08:50, `best` | 20/20 steps = 1,280 rows, 0 unexpected, loss 0.4905, 175 s/step (**= 2.00× the reference, verdict corrected this wake**) | `expQ/textslots/ft_ts_205317.out:125` |
| 205425 | **arm T seed 42, FULL** | RUNNING homer-006, 12,800 / 28,000 rows | loss .376, held-out .3109, 177.3 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205425.out` |
| 205426 | **arm T seed 43, FULL** | RUNNING homer-012, 12,800 / 28,000 rows | loss .319, held-out .2932, 174.6 s/step, 0 NaN/OOM | `expQ/textslots/ft_ts_205426.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch`, an 8-row transcription and two real runs of
  `build_ft_imgtext.py`, all exit 0. They satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (205957, 205959, 205958), `passes` and `textonly` (205740, 205955, 205956)
  share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.3 / +3.7 pt, (ii) +0.5 / +0.2 pt | none; its numbers are the yardstick arm T must beat by training |
| **T. the text-slot finetune** (seeds 42, 43) | **BOTH FULL CELLS RUNNING, 46 % of one epoch, healthy** | when both end: health, then the gate-2 reads sized above. Gate 2 = **≥ +5 pt at both seeds** with no guard losing ≥ 2 pt with its interval below 0; +3 to +5 = PROMISING, one owner question, nothing started |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) | needs hand-off 24e7ef (the builder's one-line fix) before its set is built; gate 3 only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- Per-step times read from each run's own tqdm cumulative clock, steps 100→200 (one held-out eval and one save
  inside each window, both recipes at `eval_steps`/`save_steps` 100): 205425 17,732 s / 100 = **177.3 s/step**,
  205426 17,464 s / 100 = **174.6**, 194989 (reference) 8,867 s / 100 = **88.7** (and 8,804 / 8,875 over the two
  following windows). Ratio **2.00× / 1.97×**.
- Remaining time: 205425 was at step 210 after 37,348 s, 205426 at step 209 after 37,410 s → ≈ 11.2 h left each,
  ending ≈ 05:30 on 2026-12-26, against a 27 h limit.
- The only `grep -i "nan|out of memory|traceback"` hit in either log is the word "nan" inside a transcribed page
  of a 1956 water-analysis form printed in a debug dump — not a numeric NaN.
- Checkpoint copies: `decoder_state.pt` 1,582,375,739 B, `compressor/` 1,602,371,612 B, `connector.pt`
  41,964,271 B, `config.json` 1,211 B — identical in source and copy for both seeds, both steps.
- md5 at launch, unchanged since gate 1: `eval_mm_4b.sh` b46cb720 · `eval_mm_docqa.py` ef3c2b35 ·
  `judge_mm_docqa.py` 02bc8748 · `paired_judge.py` b1b5135d · `model.py` 2a1cc007 · `mm_collator.py` 5a8bb256.
- **GPU-hours spent by this campaign: 6.45 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31 +
  205060 0.47 + 205160 1.30 + 205247 0.03 + 205317 1.15). **In flight: 43.2 projected.** **Cells used: 17 of 32.**
  Submissions this wake: **0 of 2.** Disk **965 G** free, floor 200 G (down from 977 G at the last tick — the
  filesystem is shared; this campaign added 12.4 G of checkpoint copies).

## Law changed this wake
- `CAMPAIGN.md`, "Budget and caps": the wake-10 cost bullet **rewritten** — the measured ratio is 2.00×, with the
  reference's own steps 100→200 as the denominator, the wrong 2.30× and its cause (tqdm's smoothed display) kept
  and marked, and the compressor-token argument demoted from "explains to within 1%" to "a ceiling". The 24 h
  trigger reading, the 21.6 h projection and `--time 27:00:00` are unchanged. No cap raised, no bar relaxed.
- `known_issues.md`: the s/step row rewritten the same way, with the rule it teaches — take s/step from a steady
  window of a full cell, never a tqdm average or smoothed display, and compare only windows with the same
  eval / save cadence.
- `campaign.conf` unchanged (the wake may not edit it).

## Blockers / needs the owner
- None. Open hand-off **24e7ef** (pisco chat): the one-line builder fix (`ShardWriter(a.out, ds.features, …)`),
  needed before **arm N's** twin set is built, not before arm T is read. The next owner checkpoint is **before
  arm N** (42 GPU-h), after gate 2 is read.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference. It needs the arrow
  evaluation sets loaded, which may not happen on the login node, so it rides on a later CPU cell.
- The train-vs-evaluation page overlap check (`scripts/dedup/page_hash.py`) on `data/textslots_ft_imgtext_20k`.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of builder intermediates beside the 11 GB of `train/`.
- `docs/textslots_results.md` is unchanged this wake: no gate decided. Its fourth table (the finetune set) is
  written when the first full cell reports — 20,000 document rows + 8,000 photo rows, 4 pages per document row,
  691.9 slots per row, 1.30 GPU-h of transcription, 437 steps = 1 epoch, 177 s/step, ≈ 21.5 GPU-h per seed.
