# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 7 — 2026-12-25 04:00. **GATE 1 PASSES at both seeds. The two finetunes are funded, and the first launch
is the one the law names: the finetune pages are being transcribed (job 205160), with the row build chained
behind it (job 205161).** Still nothing trained.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 1 PASSES — both halves, both seeds.**
  - **(i) the page's own words as extra slots, against the same pages as images only** (bar ≥ +3 pt with the
    95 % interval above 0 at both seeds): **seed 42 +3.3 pt [+1.3, +5.0]** (McNemar 119 won / 70 lost, p .000),
    **seed 43 +3.7 pt [+1.9, +5.5]** (125 / 70, p .000), n 1,500 paired per seed, both sides from the same job
    (204964 / 204965). Pooled over the two seeds, n 3,000 question-seed pairs: **+3.47 pt [+2.2, +4.6]**,
    244 / 140, p .000. `expQ/textslots/gate1/gate1_i.txt`, `gate1_pooled.txt`.
  - **(ii) those words against the same slot budget spent on finer image slots** (bar ≥ 0 pt at both seeds with
    the pooled interval not wholly below 0): **seed 42 +0.47 pt [−1.5, +2.5]** (121 / 114, p .696, job 204943),
    **seed 43 +0.20 pt [−1.8, +2.2]** (113 / 110, p .893, job **205060**, the file this wake was waiting for),
    **pooled +0.33 pt [−1.0, +1.7]** (234 / 224, p .674). All three conditions hold.
    `expQ/textslots/gate1/gate1_ii_s43.txt`.
  - So the campaign funds arm T, and the honest reading travels with it: of the **+3.47 pt** the words buy,
    **+3.13 pt [+1.9, +4.4]** is bought by the cheaper knob alone (image slots at 5 tokens instead of 8, pooled
    n 3,000, 237 / 143, p .000) at **+0.002 s/page**, while the words cost **+0.31 s/page** of indexing.
- **Job 205060 is healthy** (COMPLETED 0:0 in 28:04 on homer-019 = **0.47 GPU-h**): 1,500/1,500 judged,
  `judge_unparseable` 0, 0 empty predictions, 0 `exceeds` in the log, `mems_used` **687.4** per question (the
  projection was 687.4), `image_compr_rate` 5 in the summary, longest decoder prompt 869 (bar 2,048), 0 answers
  over 250 words (mean 2.33). Judge **.6800** (InfoVQA .532 / MP-DocVQA .780 / SlideVQA .728).
- **The cross-code caveat the verifier raised is closed.** Seed 42's rate-5 control was first paired against the
  *recorded* image read (written on the older `eval_mm_4b.sh` md5 `09ae66f9`). Re-paired this wake against the
  **same-job** image re-read it gives **+2.80 pt [+0.9, +4.6]**, p .003, 119 / 77 — the same number to two
  decimals, as the 1,500/1,500 identity check predicted. Every figure above is now a same-code pairing.
- **Per source, pooled over both seeds** (deciding nothing): words − images **InfographicVQA +4.9 pt [+2.5, +7.3]**,
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**. What survives after the slot budget is
  paid for is an infographic effect only (words − finer image slots: InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA
  −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt) and it is not separated from noise at this size.
- **Indexing cost, measured, not projected:** transcription **0.185 s/page** (job 204869, 2,051 pages);
  compression **0.110 s/page** images only, **0.112** images at 5 tokens per slot, **0.238** images + words
  (`summary.time_compress_mean_s` ÷ 4 pages per question, four reads, all four agree to 0.001). So the words cost
  **+0.313 s/page** over images only and **+0.311** over the cheaper knob.
- **Gap to the uncompressed decoder (.824 on the same questions; the owner's "good enough" bar is 2 pt):** images
  only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Said plainly: part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap
  10.2 % of pages against the slow one's 5.1 %, bar ±5 pt), and "PASS" means the law's answer to that failure —
  one transcriber on both sides — was taken, not that every bar was met.
- **The deliverable is rewritten:** `docs/textslots_results.md` — **three tables** (gate 0 with its 10 checks;
  the probe with 11 rows, every column naming its metric, unit and direction, including slots per question, slots
  per page and indexing cost per page; the training set) **and one placeholder section** (the guards, read only
  at gate 2). `display_textslots.html` refreshed, 12 rows. This corrects wake 6's "four tables", which the
  verifier marked unsupported.

**Open, and running**
- **Job 205160 — arm T step 1, the finetune pages transcribed.** `tx.sbatch data/mm_ft_docpages_20k_1m_teacher
  0 20000 expQ/textslots/tx_ft/part_0.jsonl --topk 4`, the same program / prompt / pixel budget / 1,024-token cap
  as the evaluation side (the invariant the campaign rests on). RUNNING on `-p gpu,gpu-be` since 04:00.
  `--time 8:20:00` is measured, not guessed: 0.163 s/page generation on 2,051 evaluation pages (job 204869)
  × **1.62** (finetune pages are denser — 594.6 generated tokens per page in the 26-page smoke 204751 against
  366.2 on evaluation pages) = 0.264 s/page × 80,000 page slots = **5.9 GPU-h** × 1.25 = 7:20, plus an hour for
  the density estimate's own uncertainty. Budget line for this step: 12 GPU-h. Resumable: a preemption on
  `gpu-be` requeues and the script skips pages already written.
- **Job 205161 — arm T step 2, chained `--dependency afterok:205160`.** `cpu.sbatch build_ft_imgtext.py` writes
  `data/textslots_ft_imgtext_20k`: each page becomes its image **then** its transcription, every other column
  copied. CPU, 0 GPU-h, `--time 4:00:00` against a measured twin (the round-3 evaluation build did 1,500 rows ×
  4 pages in 1:52). It also writes `dml.txt`, the decoder window arm T must train with. Exit 4 on a page without
  transcription, rows ≠ 20,000, or more than 2 % empty transcriptions.

## What happens when those two land
1. Read `data/textslots_ft_imgtext_20k/stats.json`: rows 20,000, pages ≈ 80,000, `empty_text` ≤ 2 %, and
   `decoder_max_length` — the third of the three settings the row format forces (`topk_docs` 4→8,
   `chunk_docs` false→true, `decoder_max_length` 1024→that number) and the only one not known in advance.
2. Launch arm T's **20-step smoke** at seed 42 (`ft_ts.sbatch`), which re-projects `--time` from measured
   seconds per step and runs the config check (allow-list of 9 keys, 0 unexpected). Over 24 h per seed → BLOCKED.md.
3. Then the two full finetunes (437 steps = 28,000 rows = 1 epoch each, `CAMP_MAX_TRAIN=2` allows the pair).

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
| 205160 | arm T step 1, finetune-page transcription | RUNNING since 04:00 | — | `expQ/textslots/tx_205160.out` |
| 205161 | arm T step 2, row build (chained afterok) | PENDING (Dependency) | — | `expQ/textslots/cpu_205161.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the smoke of `ft_ts.sbatch`, an 8-row transcription (26 pages) and **two real runs of
  `build_ft_imgtext.py`** (`--limit 8`, and its `--shuffle_text` twin), both HEALTH OK exit 0. These are what
  satisfies the law's "first run on real output" for the builder chained this wake — it is not a new script
  meeting real data for the first time.
- **204879 / 204880 / 204881 / 204882** (`cpu.sbatch`, `textslots_prep`): the three block layouts and the
  round-3 builder smoke. Output used as it is.
- **204825** (`tx.sbatch`, label `bigeval`): the same transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204936, 204972), `passes` and `textonly` (205119, 205120) share
  the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS**, 0.41 of 6 GPU-h | none |
| **P. the probe** (untrained, both seeds) | **CLOSED — GATE 1 PASSES**: (i) +3.3 / +3.7 pt, (ii) +0.5 / +0.2 pt, pooled +0.33 pt | none; its numbers are the yardstick arm T must beat by training |
| **T. the text-slot finetune** (seeds 42, 43) | **funded and started**: transcription running (205160), row build chained (205161) | after the build: the 20-step smoke, then the two finetunes; gate 2 = ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its interval below 0 |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 205060: `sacct -X` COMPLETED 0:0, Elapsed 00:28:04, homer-019, one A100. 1,500 records, every one judged,
  `judge_unparseable` 0, 0 empty, `mems_used` mean 687.4, max decoder prompt 869, 0 answers over 250 words.
- The four pooled files `expQ/textslots/gate1/pool2_{img,imgtext,rate5}.json` (3,000 rows each) were built by
  prefixing every `query_id` with its seed and asserting no duplicate key survives, so a pooled pairing matches
  question **and** seed; all pairings report `paired 3000` of `A 3000, B 3000`.
- Every file paired here carries judge prompt `rubric`, judge model `Qwen/Qwen3-8B`, and `eval_mm_4b.sh` md5
  `b46cb720` (checked in 205060's own log header).
- **GPU-hours spent by this campaign: 3.97 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31 +
  205060 0.47). **Cells used: 12 of 32.** Submissions this wake: **2 of 2**. Disk 1.2 T free, floor 200 G; the
  new training set adds ≤ 45 G (the source set is 41 G and only the first 4 pages of a row are kept).
- `gpucap land a100 1` before the GPU launch: "gpu=8 (you use 8, 0 free)", 2 free nodes on `gpu-be` — which is
  why 205160 went to `-p gpu,gpu-be` with `--requeue` rather than to `-p gpu` alone, where the per-user QOS cap
  would have held it pending behind the sibling campaigns' jobs.
- The pairings ran on the login node with `scripts/paired_judge.py` (stdlib, small JSON, 0 GPU-h), as hard rule 8
  and `known_issues.md` allow. Output teed to `expQ/textslots/gate1/{gate1_ii_s43,gate1_pooled}.txt`.

## Law changed this wake
- None. CAMPAIGN.md, campaign.conf and known_issues.md are unchanged; no bar was re-read after its data, no cap
  raised, no new symptom appeared (205060 was clean).

## Blockers / needs the owner
- None. The next owner checkpoint is **before arm N** (42 GPU-h), which is far away: arm T has to be built,
  trained at two seeds and read first.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference (the whole net gain sat
  there in the recorded untrained read, `docs/slot_checks.md:164`). It needs the arrow evaluation sets loaded,
  which may not happen on the login node, so it rides on a later CPU cell rather than buying one of its own.
- The train-vs-evaluation page overlap check (`scripts/dedup/page_hash.py`, RUN never edited) on the new
  training set. It is a property of the *existing* reference training data too, so it changes no comparison in
  this campaign; it belongs on the same later CPU cell, after `data/textslots_ft_imgtext_20k` exists.
