# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 — 2026-12-25 07:55. **The campaign is now TRAINING. The 20-step check passed clean on the real data
path, and both full text-slot finetunes are running — seed 42 (205425, homer-006) and seed 43 (205426,
homer-012), 437 steps = 28,000 rows = 1 epoch each, about 21.6 h apiece.** The check also re-priced the arm:
a page's words cost **2.3× the training time per step**, not the 1.6× this law assumed, and the compressor
token count explains that to within 1 %.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 1 PASSES — both halves, both seeds, so arm T is funded.** (Unchanged this wake; re-derived from the
  files by the read-only verifier of wake 9: 8 claims supported, 2 provisional, 0 unsupported.)
  - **(i) the page's own words as extra slots, against the same pages as images only** (bar ≥ +3 pt with the
    95 % interval above 0 at both seeds): **seed 42 +3.3 pt [+1.3, +5.0]** (McNemar 119 won / 70 lost, p .000),
    **seed 43 +3.7 pt [+1.9, +5.5]** (125 / 70, p .000), n 1,500 paired per seed, both sides from the same job
    (204964 / 204965). Pooled n 3,000 question-seed pairs: **+3.47 pt [+2.2, +4.6]**, 244 / 140, p .000.
    `expQ/textslots/gate1/gate1_i.txt`, `gate1_pooled.txt`.
  - **(ii) those words against the same slot budget spent on finer image slots** (bar ≥ 0 pt at both seeds with
    the pooled interval not wholly below 0): **seed 42 +0.47 pt [−1.5, +2.5]** (121 / 114, p .696, job 204943),
    **seed 43 +0.20 pt [−1.8, +2.2]** (113 / 110, p .893, job 205060), **pooled +0.33 pt [−1.0, +1.7]**
    (234 / 224, p .674). The bar is cleared on the recorded files. **provisional: the SIGN of this difference is
    not established** — the two sides are different jobs on different nodes reading different sets (image+text
    from 204964 / 204965, three 500-question blocks at TOPK 8 chunked; rate-5 from 204943 / 205060,
    `mm_docqa_1500_1m` at TOPK 4), and this project's own `docs/batching_diagnosis.md` allows a 0.5–0.7 pt
    systematic between reads of unlike batch shape, which is the size of the whole measured difference. Read it
    as "the words are not worse than the cheaper knob", never as "the words are better".
  - The honest reading travels with the gate: of the **+3.47 pt** the words buy, **+3.13 pt [+1.9, +4.4]** is
    bought by the cheaper knob alone (image slots at 5 tokens instead of 8, pooled n 3,000, 237 / 143, p .000)
    at **+0.002 s/page**, while the words cost **+0.31 s/page** of indexing.
- **Per source, pooled over both seeds** (deciding nothing): words − images **InfographicVQA +4.9 pt [+2.5, +7.3]**,
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**; that half also holds per seed
  (InfoVQA +4.2 / +5.6, MP-DocVQA +4.4 / +5.4, SlideVQA +1.2 / 0.0). **provisional for the words − finer-image-slots
  half**: pooled it reads InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt, but
  per seed InfoVQA is **+2.8 [−0.8, +6.4]** and **+2.6 [−1.0, +6.2]** — it clears 0 only by counting two
  correlated seed reads of the same questions as independent pairs (verifier, wake 9). So: after the slot budget
  is paid for, what may be left is an infographic effect, **not separated from noise at this size**.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  images only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap on 10.2 % of pages
  against the slow one's 5.1 %, bar ±5 pt); "PASS" means the law's answer to that failure — one transcriber on
  both sides — was taken, not that every bar was met.
- **ARM T's data stage is COMPLETE and healthy.** Step 1, the 19,380 distinct finetune pages transcribed (job
  205160, `best`, 1.30 GPU-h of the 12 budgeted; 0 empty, 2,600 = 13.4 % at the 1,024-token cap, 0.189 s/page,
  same program / prompt / 1,003,520 px / 1,024-token cap as the evaluation side, so the campaign's invariant
  holds). Step 2, the training set (job 205246, `best`, CPU, 0 GPU-h): `data/textslots_ft_imgtext_20k` holds
  **20,000 of 20,000 rows**, 80,000 page slots, **0 empty transcriptions**, `fails []`, each page its image
  **then its own** words. Audited row by row through the finetune's own collator: decoder tokens max **1,152**
  (= `dml.txt`, bar ≤ 2,048), **691.9 `<MEM>` slots per row**, 13.15 compressor chunks per row.
- **THE 20-STEP CHECK PASSES ON THE REAL DATA PATH** (job 205317, `best`, 1.15 GPU-h): 20/20 steps =
  **1,280 rows seen** at effective batch 64, **0 NaN, 0 OOM, 0 traceback**, config check **0 unexpected**
  (`ft_ts_205317.out:125`, 8 allowed differences = the measured count for a smoke), train_loss **0.4905**
  against the reference finetune's own 20-step smoke **0.5185** (job 194988, same start model), held-out
  eval_loss 0.4198 / Rouge-L 0.784. Last wake's feature-flag alignment held: data loading and
  `concatenate_datasets` passed.
- **NEW, and it re-prices the arm: the words cost 2.3× the training time per step, by design.**
  Measured **175 s/step** (steady 171 over steps 14→20; 178.5 over steps 2→20; the 461 s first step is one-time
  warm-up) against the reference finetune's **75 s/step** steady (`ft_P_s42`, job 194989, 437 steps in 10:45:49,
  same start model, same 28,000 rows, same A100 generation — every node here is an A100-SXM4-80GB, so it is not
  the machine). **The compressor token count predicts the ratio to within 1 %**: tokens per document row go from
  ~1,760 (4 image chunks at ~440 visual tokens) to ~4,100 (4 images + 9.15 text chunks × CML 256) = 2.3×. The
  law's 1.6× came from a prompt-length argument, which looks at the decoder and misses where the cost actually
  sits. Nothing pathological to chase.

**Open, and running**
- **ARM T, BOTH FULL CELLS — the campaign's first trained models.** `scripts/textslots/ft_ts.sbatch T <seed>`,
  437 steps = **28,000 rows = 1 epoch** each (20,000 image+text document rows + the 8,000 unchanged photo rows),
  bs 1 × accum 64, lr 2e-5, bf16, CML 256, 1,003,520 px, start `expQ/rebuild/P/model`, with the three settings
  the row format forces and nothing else (`topk_docs` 4→8, `chunk_docs` false→true, `decoder_max_length`
  1024→1152).
  - **seed 42 — job 205425**, RUNNING on homer-006 since 07:52.
  - **seed 43 — job 205426**, RUNNING on homer-012 since 07:53.
  - `--time 27:00:00` on `-p gpu`, `--requeue`. Expected to finish about **05:30 on 2026-12-26**.
  - **Both already cleared the deciding launch bar, live this wake: config check `7 difference(s), 0 unexpected
    -> OK`** — exactly the measured count for a full cell, each against its OWN seed's recorded reference
    (`ft_ts_205425.out:123` vs `expQ/ft_mm_4b_184778/training_config.yaml`, `ft_ts_205426.out:128` vs
    `…_184780`). So the recipe each is training is the reference's with only the three settings the row format
    forces.
  - What each must still give: 437/437 steps = 28,000 rows = 1 epoch, 0 NaN, 0 OOM, 0 traceback, last-10 loss
    beside `ft_P`'s (health only).

## This wake's decisions, and the one judgment call in them
1. **The smoke is a pass, so both full cells went out in this wake** (2 of 2 submissions). The law funds both in
   round 1, `CAMP_MAX_TRAIN=2` allows the pair in flight, and no claim may be made on one seed anyway ("seed 43
   always follows"), so running them side by side saves a day of wall clock and a wake.
2. **`-p gpu` only, never `gpu,gpu-be`** (the smoke used both). `ft_mm_4b.sh` has no resume-from-checkpoint path:
   a `gpu-be` preemption would restart 20 h of training from zero. `gpu` cannot be preempted here
   (`gpucap`: "preempt: gpu>gpu-be only"). `gpucap land a100 1` before the launch: "VERDICT: yes — 3 free
   node(s)", gpu QOS 5 of 8 used; the pair takes it to 7 of 8.
3. **THE JUDGMENT CALL, stated so it can be reversed.** `--time` from the law's rule (measured s/step × steps ×
   1.25) is **27:00:00**, which is **above** the law's "> 24 h per seed → BLOCKED.md" trigger; the projected run
   **duration** is **21.6 h**, which is **below** it. I read the trigger as the projected duration — it is the
   same quantity its own "19 h per seed" estimate names (2 × 19 = the 38 GPU-h budget line), and the ×1.25 is a
   separate universal `--time` rule, so reading the trigger on the padded request would have had the law expect
   to be blocked by any 1 % slippage on its own estimate. On that reading no owner question is due, and the two
   cells launched. **If the owner meant the padded request, these are the cells to stop** — nothing is lost but
   their GPU-hours. Recorded in `CAMPAIGN.md` under "Budget and caps" with both numbers, and in
   `known_issues.md`.
4. **The budget holds either way.** The pair projects **43.2 GPU-h** against the 38 the law budgets for two
   finetunes, but round 1 still lands at **≈ 61 of its 72**: the transcription came in at 1.30 GPU-h of 12
   budgeted and gate 0 at 0.41 of 6. Campaign total projects ≈ 103 of 115 even with arm N's round 2.

## What happens at the next wake (and why it is not at the end of the run)
The wake is set for **`checkpoint-200/trainer_state.json` of seed 42** (≈ 9.7 h in, max 12 h), not for the end of
the two runs, for one reason that closes a one-way door and one that saves GPU-hours:
1. **`save_total_limit: 2` deletes `checkpoint-100` when `checkpoint-300` is written** (≈ 14.6 h in).
   `known_issues.md` records campaign freeze losing its reference step-100 exactly this way, which left its
   previews stage-confounded. So at that wake: copy `checkpoint-100` of **both** seeds (all files but
   `optimizer.pt` / `scheduler.pt` / `training_args.bin`, ≈ 3.1 GB each) to
   `expQ/textslots/ft_T_s<seed>_step100/checkpoint-100`. Waiting on `checkpoint-200` rather than `-100`
   guarantees the 100 copy is complete and still leaves ≈ 5 h before rotation.
2. **Nothing else watches the loss.** The tick's sensors see job state, not a diverging curve. 42 GPU-h is 37 %
   of the campaign's budget; a collapse found at 9.7 h instead of 21.6 h saves half of one cell. At that wake:
   confirm both cells printed config check **0 unexpected**, compare the loss curve against `ft_P_s42`'s at the
   SAME step (job 194989, rows seen, never bare steps), and check the measured s/step against the 175 the
   `--time` rests on.
Then back to `wake-when job:205425,205426`. No preview READ is planned: a judged read costs ≈ 1.3 GPU-h per seed,
gates nothing here, and the owner's bar is a task score on the full model.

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
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h, `closed` | 8 CPUs could not land on `gpu-be`; StartTime 12:28 | replaced by 205246 |
| 205246 | arm T step 2, the row build | COMPLETED 0:0 in 23:05, `best` | 20,000 rows, 80,000 pages, 0 empty, dml 1,152, 691.9 slots/row | `data/textslots_ft_imgtext_20k/stats.json` |
| 205247 | arm T seed 42, 20-step smoke, first attempt | FAILED 1:0 in 1:43, `closed` | crashed in `concatenate_datasets` on the `doc_images` decode flag; 0 steps | `expQ/textslots/ft_ts_205247.out:120` |
| 205317 | arm T seed 42, 20-step smoke, relaunch | COMPLETED 0:0 in 1:08:50, `best` | **20/20 steps = 1,280 rows, 0 unexpected, loss 0.4905, 175 s/step** | `expQ/textslots/ft_ts_205317.out:125` |
| 205425 | **arm T seed 42, FULL** | RUNNING homer-006 since 07:52 | — | `expQ/textslots/ft_ts_205425.out` |
| 205426 | **arm T seed 43, FULL** | RUNNING homer-012 since 07:53 | — | `expQ/textslots/ft_ts_205426.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch` (204750, 7 differences / 0 unexpected), an 8-row
  transcription (26 pages) and **two real runs of `build_ft_imgtext.py`** (`--limit 8` and its `--shuffle_text`
  twin), both HEALTH OK exit 0. These satisfy the law's "first run on real output" for the builder.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204936, 204972), `passes` and `textonly` (205119, 205120) share
  the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.3 / +3.7 pt, (ii) +0.5 / +0.2 pt | none; its numbers are the yardstick arm T must beat by training |
| **T. the text-slot finetune** (seeds 42, 43) | **BOTH FULL CELLS RUNNING** (205425 / 205426), data stage closed, smoke passed | at ≈ 9.7 h: preserve `checkpoint-100`, read the curves. At the end: read both models against `ft_P_s<same seed>` — gate 2 = **≥ +5 pt at both seeds** with no guard losing ≥ 2 pt with its interval below 0; +3 to +5 = PROMISING, one owner question, nothing started |
| **N. the wrong-words twin** | not started, behind the **owner checkpoint** (42 GPU-h) | needs hand-off 24e7ef (the builder's one-line fix) before its set is built; gate 3 only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 205317: `sacct -X` COMPLETED 0:0, 1:08:50, homer-006, 1 A100 = 1.15 GPU-h. Config check at `:125`.
  Per-step cumulative times read off the tqdm bar: step 1 at 07:41, step 14 at 47:06, step 20 at 1:04:12 →
  (3,852 − 2,826) / 6 = **171.0 s/step** over the last six, 178.5 over steps 2–20, average 200.32 s/it inflated
  by the first step. One held-out eval inside the run: 145.8 s.
- 205425 / 205426: both RUNNING, `FACTORS kind=ft data=textslots arm=T seed=4x max_steps=full start=P
  rows=28000 bs=1 accum=64 lr=2e-5 px=1003520 topk=8 chunk_docs=true dml=1152`, `restart 0`, git `152b122`.
  Launch argv checked in `.expmon/runs.jsonl`: `['T','42']` and `['T','43']`.
- md5 at launch: `eval_mm_4b.sh` b46cb720 · `eval_mm_docqa.py` ef3c2b35 · `judge_mm_docqa.py` 02bc8748 ·
  `paired_judge.py` b1b5135d · `model.py` 2a1cc007 · `mm_collator.py` 5a8bb256. Unchanged since gate 1, so the
  gate-2 pairing against `ft_P` re-reads stays on the same code as arm P's reads.
- **GPU-hours spent by this campaign: 6.45 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31 +
  205060 0.47 + 205160 1.30 + 205247 0.03 + 205317 1.15). **In flight: 43.2 projected.** **Cells used: 17 of
  32.** Submissions this wake: **2 of 2**. Disk 1.1 T free, floor 200 G.

## Law changed this wake
- `CAMPAIGN.md`, "Budget and caps": one bullet added recording the **measured 175 s/step**, the 2.30× ratio and
  the compressor-token explanation, the resulting 21.6 h / `--time 27:00:00`, and **the reading taken for the
  "> 24 h per seed" trigger together with the alternative reading it rejects**. No cap raised, no bar relaxed,
  no bar re-read after its data.
- `known_issues.md` gained **one row**: a text-slot finetune's smoke running at 2.3× the reference's s/step —
  designed cost, how to price it (compressor tokens per row, not prompt length) and to take s/step from the
  smoke's steady tail, never its tqdm average.
- `campaign.conf` unchanged (the wake may not edit it).

## Blockers / needs the owner
- None. Open hand-off **24e7ef** (pisco chat): the one-line builder fix (`ShardWriter(a.out, ds.features, …)`),
  needed before **arm N's** twin set is built, not before arm T trains. The next owner checkpoint is **before
  arm N** (42 GPU-h), after gate 2 is read.
- Posted as news for the sibling campaigns this wake (`nec6a5c`): the 2.3× training cost of text slots, so
  `textonly` and `textarm` size their own `--time` from compressor tokens rather than prompt length.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference (the whole net gain sat
  there in the recorded untrained read, `docs/slot_checks.md:164`). It needs the arrow evaluation sets loaded,
  which may not happen on the login node, so it rides on a later CPU cell rather than buying one of its own.
- The train-vs-evaluation page overlap check (`scripts/dedup/page_hash.py`, RUN never edited) on
  `data/textslots_ft_imgtext_20k`. It is a property of the *existing* reference training data too, so it
  changes no comparison in this campaign.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of the builder's intermediate shards beside the 11 GB of
  `train/`. Disk is 1.1 T free, so nothing is deleted (and `rm -r` is refused by the guard anyway).
- `docs/textslots_results.md` is unchanged this wake: no gate decided. Its fourth table (the finetune set) has
  its numbers ready — 20,000 document rows + 8,000 photo rows, 4 pages per document row, 691.9 slots per row,
  1.30 GPU-h of transcription, 437 steps = 1 epoch, 175 s/step, ≈ 21.6 GPU-h per seed — and is written when the
  first full cell reports.
