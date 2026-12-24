# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 6 — 2026-12-25 03:00. **The probe has its answer at both seeds: the page's own words are worth +3.3 / +3.7 pt
untrained — and a cheaper rate knob on the image alone buys +2.8 of it.** Gate 1(i) PASSES at both seeds; gate 1(ii)
is half measured (+0.5 pt at seed 42) and its last file is queued (job 205060). Nothing is trained, and nothing
trains until gate 1(ii) has both seeds.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 is CLOSED and PASSED, at 0.41 of its 6 GPU-h** — (a) the measuring instrument, (b) which transcriber,
  (c) the nine evaluation sets, (d) the plumbing. Details in `docs/textslots_results.md` table 1; the per-part
  evidence is unchanged from wake 5 (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`,
  `sacct -X` Elapsed 00:05:37 + 00:08:13 + 00:10:28 on one A100 each = 0.09 + 0.14 + 0.17 GPU-h, the five CPU cells
  0 GPU-h).
- **Arm P's two main cells are read and healthy** (jobs **204964** seed 42, **204965** seed 43, both `best`,
  COMPLETED 0:0 in **1:18:58 / 1:18:52** on homer-010 = **1.32 + 1.31 GPU-h**). Each read **six 500-question sets in
  one job = 3,000 questions**. Health, every set: 500/500 judged, `judge_unparseable` **0**, **0** empty
  predictions, **0** `exceeds` in the LOG, slots per question **430.7** image / **655.0** image+text against the
  audit's 430.7 / 654.5 (bar 2 %), longest decoder prompt **1,105** (bar 2,048), answers near the 512-token cap
  **0 of 1,500** at seed 42 and **1 of 1,500** (0.07 %) at seed 43 (mean answer 2.5–2.7 words).
- **The identity check PASSES, and passes perfectly**: the pooled image-only re-read reproduces the recorded
  `ft_P_s<seed>` document file on **1,500 of 1,500 answer strings = 100.0 %** at BOTH seeds (bar ≥ 99 %). Judge
  .6500 vs recorded .6500 (seed 42) and .6453 vs .6460 (seed 43, one judge verdict differs). So the 2026-12-11
  evaluation-code merge (`eval_mm_4b.sh` md5 `09ae66f9` → `b46cb720`) is a **no-op on this path**, and the three
  rebuilt blocks carry exactly the pages of `mm_docqa_1500_1m`. Evidence `expQ/textslots/gate1/gate1_i.txt`.
- **GATE 1(i) PASSES at BOTH seeds** — image+text − image, both sides from the SAME job, n **1,500** paired per
  seed: **seed 42 +3.3 pt [+1.3, +5.0]**, McNemar 119 won / 70 lost, p **.000**; **seed 43 +3.7 pt [+1.9, +5.5]**,
  125 won / 70 lost, p **.000**. Bar: ≥ +3 pt with the 95 % CI above 0 at both seeds. Pooled accuracies
  .6827 / .6500 (seed 42) and .6820 / .6453 (seed 43). Per source, deciding nothing: InfographicVQA +4.2 / +5.6,
  MP-DocVQA +4.4 / +5.4, SlideVQA **+1.2 / +0.0** — the slides gain nothing.
- **Gate 1(ii) at seed 42: +0.5 pt — the words barely beat the cheaper knob.** Image+text (655.0 slots per
  question) − the same model reading its IMAGE slots at 5 tokens per slot (687.4 slots, job 204943, judge .678):
  **+0.47 pt [−1.5, +2.5]**, McNemar 121 won / 114 lost, p **.696**, n 1,500. The bar is ≥ 0 pt with the pooled CI
  not wholly below 0, so seed 42's half is met — but the honest reading is that most of the +3.3 is slot budget,
  not the words. `expQ/textslots/gate1/gate1_ii_s42.txt`.
- **Indexing cost, the owner's third question (measured, not projected):** transcription **0.185 s/page**
  (job 204869, 2,051 pages); compression **0.110 s/page** for image slots and **0.238 s/page** for image+text
  (mean `time_compress_mean_s` over the three blocks ÷ 4 pages per question). So the words cost **+0.32 s/page**
  at indexing for +3.3 / +3.7 pt, or **+0.00 s/page** for +2.8 pt if the budget goes into finer image slots instead.
- **Gap to the uncompressed decoder (.824 on the same questions), the owner's "good enough" bar of 2 pt:** image
  only **17.4 / 17.9 pt**, image+text **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **The deliverable exists:** `docs/textslots_results.md` — four tables (gate 0, the probe, the guards, the training
  set), each column naming its metric, unit and direction, with the indexing-cost and slots-per-page columns the
  law requires. The display page `display_textslots.html` is refreshed (11 rows).

**Open, and running**
- **Job 205060 — gate 1(ii)'s last file**: `ft_P_s43` reading the same 1,500 document questions with its IMAGE
  slots at 5 tokens per slot, the twin of 204943. `eval_mnt.sbatch … mm_docqa_1500_1m 5`, `--time 0:45:00`
  (= 204943's measured 27:46 × 1.25, rounded up), `-p gpu-be --exclude='homer-[005-009]'`, `MNT=512 PX=1003520`,
  `len(argv)` 5 (the empty positional survived). Submitted 02:59 and **RUNNING on homer-019 since 02:59:19** — it
  did not pend, although the only free A100s at submit time sat on homer-008, inside the law's exclusion. Expected
  ≈ 28 minutes (204943's measured 27:46 on the same work).

## What happens when 205060 lands (the arithmetic, written before the number exists)
1. **Health**: 1,500 judged, `judge_unparseable` 0, 0 empty, 0 `exceeds` in the log, `mems_used` ≈ 687 per question,
   `image_compr_rate` 5 in the summary.
2. **Gate 1(ii) seed 43** = pooled image+text (.6820) − this file, paired per question.
3. **Gate 1 decides**: (i) is already met at both seeds. If (ii) is ≥ 0 pt at seed 43 and the pooled CI is not
   wholly below 0 → **gate 1 PASSES and arm T is funded** (the 85,000 finetune-page transcriptions ≈ 4.4 GPU-h, then
   the two finetunes). The first launch is then the transcription, not a finetune.
4. If (ii) fails → **BLOCKED.md** with the table, recommendation "stop, the words add nothing a cheaper rate knob
   does not", NEXT `waiting-owner`; nothing trains.
5. Either way the next wake needs the full model: it either launches a 4.4 GPU-h pass or writes the stop.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED exit 0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED exit 0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds`, 11,404 + 2,412 = 13,816 slots | log `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED exit 0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.185 s/page wall, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED exit 0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, answer in text 438/500 | `eval_data/…_500_r3` |
| 204943 | arm P seed 42, images at 5 tokens per slot | COMPLETED exit 0 in 27:46, `best` | judge .678, n 1,500, 0 unparseable, 687.4 slots/question | log `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets (3 image + 3 image+text) | COMPLETED exit 0 in 1:18:58, `best` | image .6500 / image+text .6827 = **+3.3 pt [+1.3,+5.0]** p .000; identity 1500/1500 | log `expQ/longdoc/eval_seq_204964.out` |
| 204965 | arm P seed 43, the same six sets | COMPLETED exit 0 in 1:18:52, `best` | image .6453 / image+text .6820 = **+3.7 pt [+1.9,+5.5]** p .000; identity 1500/1500 | log `expQ/longdoc/eval_seq_204965.out` |
| 205060 | arm P seed 43, images at 5 tokens per slot | submitted 02:59 | — | the last file of gate 1(ii) |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204879 / 204880 / 204881 / 204882** (`scripts/textslots/cpu.sbatch`, label `textslots_prep`, the pisco chat):
  hand-off **73925f** delivered — the three block layouts and the round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same fast transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204936, 204972), `passes`, `textonly` (205058, 205059) and of the
  pisco chats share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **gate 1(i) PASSED** (+3.3 / +3.7 pt); gate 1(ii) seed 42 +0.5 pt, seed 43 queued (205060) | gate 1 decides when 205060 lands: pass → fund arm T, starting with the 85,000-page transcription; fail → BLOCKED.md and stop |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its CI below 0; plus the owner's second reporting line on the larger test |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 204964 / 204965: `sacct -X` COMPLETED 0:0, Elapsed 01:18:58 / 01:18:52, one A100 each; six result files per job,
  each `n` 500 with `judge` on every row; pooled files `expQ/textslots/gate1/pool_{img,imgtext}_s{42,43}.json`
  (1,500 rows each, question sets identical across the four, the three blocks pairwise disjoint — asserted while
  pooling); both read on judge prompt `rubric`, model `Qwen/Qwen3-8B`, the same as every file they are paired with.
- 205060: `--dry-run` printed `partition=gpu-be constraint=- exclude=homer-[005-009] time=0:45:00` before the
  launch; `runs.jsonl` records `len(argv)` 5.
- **GPU-hours spent by this campaign: 3.50 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31).
  **Cells used: 10 of 32.** Submissions this wake: **1 of 2**. Free GPUs at launch: 4 (2 of them on an excluded
  node). Disk 1.2 T free, floor 200 G.
- The pairings ran on the login node with `scripts/paired_judge.py` (stdlib, small JSON, 0 GPU-h) as hard rule 8 and
  `known_issues.md` allow; output teed to `expQ/textslots/gate1/gate1_i.txt` and `gate1_ii_s42.txt`.

## Law changed this wake
- None. CAMPAIGN.md, campaign.conf and known_issues.md are unchanged; no bar was re-read after its data, no cap
  raised, no new symptom appeared (both cells were clean).

## Blockers / needs the owner
- None yet. **A stop may be one read away**: if 205060 makes gate 1(ii) fail, the campaign writes BLOCKED.md with
  the recommendation "stop — the words add nothing a cheaper rate knob does not" and trains nothing.
- The ALERT of 2026-12-25 01:39 is about the tick's own verifier (it stopped at its turn cap at wake 5, so wake 5's
  STATE.md was never re-derived); it is not a campaign failure. Every claim above is quoted with the job, file or
  `sacct` field it comes from so the retry can check it.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference (the whole net gain sat there
  in the recorded untrained read, `docs/slot_checks.md:164`). It needs the arrow evaluation sets loaded, which may
  not happen on the login node, so it rides on the next CPU cell rather than buying one of its own.
