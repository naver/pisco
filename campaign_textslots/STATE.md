# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 — 2026-12-25 05:30. **The data stage of arm T is through its expensive half: the 19,380 finetune
pages are transcribed and healthy (job 205160, 1.30 GPU-h, not the 5.9 projected). The row build is RUNNING
(205246) and the first training check is chained behind it (205247).** Still nothing trained.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 1 PASSES — both halves, both seeds, so arm T is funded.** (Verified against the files by the
  read-only verifier of wake 7; unchanged this wake.)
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
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**. What survives after the slot budget is
  paid for is an infographic effect only (words − finer image slots: InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA
  −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt), not separated from noise at this size.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  images only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap on 10.2 % of pages
  against the slow one's 5.1 %, bar ±5 pt); "PASS" means the law's answer to that failure — one transcriber on
  both sides — was taken, not that every bar was met.
- **ARM T STEP 1 IS DONE AND HEALTHY — the 19,380 finetune pages are transcribed** (job 205160, `best`).
  COMPLETED 0:0 in 1:18:06 on homer-006 = **1.30 GPU-h** of the 12 budgeted for this step. The 5.9 GPU-h
  projection of wake 7 assumed 80,000 pages; the 20,000 rows **share** their pages (each distinct page serves
  4.1 row slots on average), so only **19,380 distinct pages** had to be written. `expQ/textslots/tx_ft/part_0.jsonl`:
  19,380 lines, **19,380 distinct page keys, 0 empty** (bar ≤ 2 %), **2,600 pages = 13.4 % at the 1,024-token cap**,
  **0.189 s/page** in generation (0.220 wall). Finetune pages are denser than evaluation pages, as predicted:
  **512.5 generated tokens and 298.2 words per page** against 366.2 / 195.4 — so the density factor was 1.40,
  not the 1.62 wake 7 used.
  The campaign's invariant holds: same program (`scripts/textslots/transcribe_ft_vllm.py`, md5 11ec31f7), the
  prompt string byte-identical to the evaluation run's (`tx_204869.out:8`), 1,003,520 px, 1,024-token cap.

**Open, and running**
- **Job 205246 — arm T step 2, the row build.** RUNNING on homer-014 since 05:31.
  `cpu.sbatch build_ft_imgtext.py --tx 'expQ/textslots/tx_ft/part_*.jsonl' --out data/textslots_ft_imgtext_20k
  --num_proc 4`, CPU, 0 GPU-h. Each page becomes its image **then** its transcription (8 documents a row), every
  other column copied; it writes `stats.json` and `dml.txt`, the decoder window arm T must train with.
  **Exit 4** on a page without transcription, rows ≠ 20,000, or more than 2 % empty transcriptions — that exit is
  also the independent check that the transcription covers every page the finetune will train on.
- **Job 205247 — arm T seed 42, the 20-step smoke**, chained `--dependency afterok:205246`.
  `ft_ts.sbatch T 42 20`: it reads the builder's `dml.txt`, runs the config check (allow-list of 9 keys, 0
  unexpected required) and measures seconds per step for the two full cells. It refuses a `dml` above 2,048.

## This wake's one intervention, and why
Job 205161 (the same build, launched at wake 7) never ran: its dependency cleared at 05:21 and SLURM put its
StartTime at **12:28 — seven hours away**. Cause, quoted from the job itself (`scontrol show job 205161`:
`NumCPUs=8`, `Reason=Resources`): `scripts/textslots/cpu.sbatch` hardcodes `#SBATCH --cpus-per-task=8`, and no
`gpu-be` node outside the excluded `homer-[005-009]` had more than **4 idle CPUs** (`sinfo -p gpu-be -N -o "%n %C"`:
010 0, 011 2, 012 3, 013 2, 014 4, 016 2, 017 4, 018 4, 019 4, 020 0). Memory was never the blocker (nodes are
1.9 TB with 373–1250 GB free; the twin builds' MaxRSS was 16.6 GiB). `known_issues.md` names this symptom and its
action, so: `expmon kill 205161`, relaunch **the same recipe** with `--cpus-per-task 4` on the launch line (flags
override the script's `#SBATCH`; the launcher itself may not be edited, `CAMP_PATCH_LINES=0`) and `--num_proc 4`
so the script's two `datasets.map` passes match the allocation. It started within seconds. Both new symptoms are
now rows in `known_issues.md`; the `--dry-run` blind spot is a +1 of gripe 0fb784d9.

## What happens when those two land
1. Read `data/textslots_ft_imgtext_20k/stats.json`: rows 20,000, pages ≈ 80,000 page slots, `empty_text` ≤ 2 %,
   and `decoder_max_length` — the third of the three settings the row format forces (`topk_docs` 4→8,
   `chunk_docs` false→true, `decoder_max_length` 1024→that number) and the only one not known in advance
   (the 8-row builder smoke 204760 gave 1,088 on its rows; the full set's maximum will be larger).
2. Read 205247: 20/20 steps = 1,280 rows seen, 0 NaN, 0 OOM, 0 traceback, config check 4 differences (the 3 the
   row format forces + `max_steps`) / 0 unexpected, and the measured seconds per step.
3. Re-project `--time` from that and launch the two full finetunes (437 steps = 28,000 rows = 1 epoch each,
   `CAMP_MAX_TRAIN=2` allows the pair). Over 24 h per seed → BLOCKED.md.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED 0:0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED 0:0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds` | `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED 0:0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.163 s/page generation, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED 0:0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED 0:0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, answer in text 438/500 | `eval_data/…_500_r3` |
| 204943 | arm P seed 42, images at 5 tokens per slot | COMPLETED 0:0 in 27:46, `best` | judge .6780, +2.80 pt over the same-job image read | `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets (3 image + 3 image+text) | COMPLETED 0:0 in 1:18:58, `best` | .6500 / .6827 = **+3.27 pt [+1.3,+5.0]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204964.out` |
| 204965 | arm P seed 43, the same six sets | COMPLETED 0:0 in 1:18:52, `best` | .6453 / .6820 = **+3.67 pt [+1.9,+5.5]** p .000; identity 1500/1500 | `expQ/longdoc/eval_seq_204965.out` |
| 205060 | arm P seed 43, images at 5 tokens per slot | COMPLETED 0:0 in 28:04, `best` | judge .6800; gate 1(ii) seed 43 **+0.20 pt [−1.8,+2.2]** p .893 → **gate 1 PASSES** | `expQ/longdoc/eval_mnt_205060.out` |
| 205160 | arm T step 1, finetune-page transcription | COMPLETED 0:0 in 1:18:06, `best` | **19,380 pages, 0 empty, 2,600 at cap, 0.189 s/page, 1.30 GPU-h** | `expQ/textslots/tx_ft/part_0.jsonl` |
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h | 8 CPUs could not land on `gpu-be`; StartTime 12:28 | replaced by 205246 |
| 205246 | arm T step 2, the row build | RUNNING homer-014 since 05:31 | — | `expQ/textslots/cpu_205246.out` |
| 205247 | arm T seed 42, 20-step smoke (chained afterok) | PENDING (Dependency) | — | `expQ/textslots/ft_ts_205247.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch` (204750, config check 7 differences / 0 unexpected), an 8-row
  transcription (26 pages) and **two real runs of `build_ft_imgtext.py`** (`--limit 8` and its `--shuffle_text`
  twin), both HEALTH OK exit 0 (204760: 8 rows, 32 pages, 0 empty, dml 1,088, 801.4 `<MEM>`s a row). These are
  what satisfies the law's "first run on real output" for the builder running now.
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
| **T. the text-slot finetune** (seeds 42, 43) | **data stage: step 1 done (19,380 pages), step 2 running, smoke chained** | after the smoke: re-project `--time`, launch the two full finetunes; gate 2 = ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its interval below 0 |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 205160: `sacct -X` COMPLETED 0:0, Elapsed 01:18:06, homer-006, one A100. The output file re-read with stdlib
  `python3` on the login node (hard rule 8): 19,380 lines, 19,380 distinct `key` values, 0 blank `text`,
  `finish` = stop 16,780 / length 2,600, generated tokens mean 512.5 p50 465 max 1,024. The log's
  `ResourceTracker … AttributeError: '_thread.RLock' object has no attribute '_recursion_count'` is the known
  benign vLLM 0.19.1 shutdown artefact (`known_issues.md`), exit code 0 — it is why the tick woke on `problems`.
- **GPU-hours spent by this campaign: 5.27 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31 +
  205060 0.47 + 205160 1.30). **Cells used: 14 of 32.** Submissions this wake: **2 of 2**. Disk 1.2 T free,
  floor 200 G.
- `gpucap land a100 1` before the GPU launch: "gpu=8 (you use 8, 0 free)", 2 free `gpu-be` nodes — which is why
  the smoke went to `-p gpu,gpu-be --requeue` rather than `-p gpu` alone, the same reading wake 7 made for the
  transcription. `--time 2:00:00` = 89.65 s/step measured on the 28,000-row reference finetune (job 201166,
  437 steps in 10:52:57, startup 2:17) × 1.6 (the law's own text-chunk factor) × 20 steps × 1.25 = 60 min, plus
  60 min for that factor's own uncertainty — which is exactly what this smoke exists to measure.

## Law changed this wake
- None. CAMPAIGN.md and campaign.conf are unchanged; no bar was re-read after its data, no cap raised.
- `known_issues.md` gained **two rows** (both symptoms resolved this wake): the 8-CPU CPU cell that cannot land
  on `gpu-be`, and the vLLM shutdown traceback printed *before* the launcher's exit-code line.

## Blockers / needs the owner
- None. The next owner checkpoint is **before arm N** (42 GPU-h), which is far away: arm T has to be built,
  trained at two seeds and read first.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference (the whole net gain sat
  there in the recorded untrained read, `docs/slot_checks.md:164`). It needs the arrow evaluation sets loaded,
  which may not happen on the login node, so it rides on a later CPU cell rather than buying one of its own.
- The train-vs-evaluation page overlap check (`scripts/dedup/page_hash.py`, RUN never edited) on the new
  training set, once `data/textslots_ft_imgtext_20k` exists. It is a property of the *existing* reference
  training data too, so it changes no comparison in this campaign.
- `docs/textslots_results.md` is unchanged this wake: no gate decided. Its fourth table (the finetune set: rows
  by source, documents per row, steps = 1 epoch, GPU-h) gets the transcription's measured numbers when the build
  lands and the set exists.
