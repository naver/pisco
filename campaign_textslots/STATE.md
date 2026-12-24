# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 9 — 2026-12-25 06:40. **Arm T's training set is BUILT and healthy (20,000 rows, job 205246): every
document page now carries its image and then its own transcription. The first training check died after
1:43 on a dataset feature flag — not on the data, not on the recipe — that flag is aligned and the check
is running again (205317).** Still nothing trained.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **GATE 1 PASSES — both halves, both seeds, so arm T is funded.** (Unchanged this wake; verified against the
  files by the read-only verifier of wake 7.)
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
  **MP-DocVQA +4.9 pt [+2.7, +7.3]**, **SlideVQA +0.6 pt [−1.2, +2.4]**. After the slot budget is paid for, what
  is left is an infographic effect only (words − finer image slots: InfoVQA +2.7 pt [+0.2, +5.2], MP-DocVQA
  −1.8 pt [−4.4, +0.8], SlideVQA +0.1 pt), not separated from noise at this size.
- **Gap to the uncompressed decoder** (.824 on the same questions; the owner's "good enough" bar is 2 pt):
  images only 17.4 / 17.9 pt, images + words **14.1 / 14.2 pt**. The words close a fifth of the gap.
- **Gate 0 is CLOSED and PASSED at 0.41 of its 6 GPU-h** — (a) instrument, (b) which transcriber, (c) the nine
  evaluation sets, (d) the plumbing (jobs 204834 / 204839 / 204869 / 204887 / 204888 / 204942, all `closed`).
  Part (b) **failed one of its four bars** (the fast transcriber stops at the 1,024-token cap on 10.2 % of pages
  against the slow one's 5.1 %, bar ±5 pt); "PASS" means the law's answer to that failure — one transcriber on
  both sides — was taken, not that every bar was met.
- **ARM T STEP 1 — the 19,380 finetune pages are transcribed** (job 205160, `best`, 1.30 GPU-h of the 12
  budgeted). 19,380 lines, 19,380 distinct page keys, **0 empty**, 2,600 = 13.4 % at the 1,024-token cap,
  0.189 s/page in generation, 512.5 generated tokens and 298.2 words per page. Same program, same prompt string,
  1,003,520 px, 1,024-token cap as the evaluation side — the campaign's invariant holds.
- **ARM T STEP 2 — the image+text training set EXISTS and is healthy** (job 205246, `best`, CPU, 0 GPU-h,
  23:05 on homer-014). `data/textslots_ft_imgtext_20k`: **rows 20,000 of 20,000** (0 skipped), **80,000 page
  slots**, **0 empty transcriptions** (bar ≤ 2 %), `fails []`, each page its image **then its own** words
  (`pages_with_text_of_own_row` 0). Audited row by row through the finetune's own collator (topk_docs 8,
  chunk_docs true, compressor window 256): decoder tokens p50 820 / p90 959 / p99 1,061 / **max 1,152**, so
  `dml.txt` = **1,152** (bar ≤ 2,048), **691.9 `<MEM>` slots per row** (max 1,011), 13.15 compressor chunks per
  row. **All three settings the row format forces are now known**: `topk_docs` 4→8, `chunk_docs` false→true,
  `decoder_max_length` 1024→1152. 11 GB under `…/train`.

**Open, and running**
- **Job 205317 — arm T seed 42, the 20-step smoke**, RUNNING on homer-006 since 06:36, `-p gpu,gpu-be --requeue`,
  `--time 2:00:00`. It is the relaunch of 205247 (relaunch 1 of the 2 the law allows for this cell), the same
  command on the same recipe. What it must give: 20/20 steps = **1,280 rows seen** at effective batch 64, 0 NaN,
  0 OOM, 0 traceback, config check 0 unexpected, and the **measured seconds per step** that sizes `--time` for
  the two full cells.

## This wake's one intervention, and why
Job 205247 (the smoke chained behind the build) FAILED exit 1 after 1:43. Everything up to data loading was
healthy — the start model loaded and the config check printed `8 difference(s), 0 unexpected -> OK`
(`expQ/textslots/ft_ts_205247.out:120`). The crash, quoted from the run itself:

    ValueError: The features can't be aligned because the key doc_images … has unexpected type -
    List(Image(mode=None, decode=True)) (expected either List(Image(mode=None, decode=False)) …
    — datasets 4.8.4, raised at pisco/train.py:198 (datasets.concatenate_datasets)

`pisco/train.py` joins the 20,000 new document rows with the 8,000 unchanged photo rows. The new set declared
`doc_images` as `Image(decode=false)` because `scripts/textslots/build_ft_imgtext.py:101-102` casts to
`decode=False` to copy the raw page bytes and then hands `ShardWriter` *those* features; the photo set
`data/mm_ft_natural_8k_teacher` declares the default `decode=true`. A web search on the exact error line
(HuggingFace forum, issue 4666) gives the same answer as the library: the two sides' features must match before
concatenating — there is no library bug and no version to change.

**`decode` is a reader flag, not data.** `Image` storage is `struct{bytes, path}` whichever way the flag is set,
and `pisco/mm_utils.py:108` (`to_rgb`) explicitly accepts the undecoded `{'bytes': …}` dict — which is why the
builder's own collator audit (dml 1,152, 691.9 slots per row) ran on exactly these rows and stays valid. So the
fix was applied to **the campaign's own data output** (`data/textslots_*` is this campaign's to write): the
`decode` key was removed from `data/textslots_ft_imgtext_20k/train/dataset_info.json`, after which **all 9 column
specs are byte-identical** to the photo set's. The as-built file is kept at
`expQ/textslots/buildfix/dataset_info.json.as_built`; no arrow byte, no row and no number changed.
No code was edited (`CAMP_PATCH_LINES=0`): the builder's one-line fix went to the pisco chat as hand-off
**24e7ef**, and it matters for **arm N's `--shuffle_text` twin build**, not for the set already built.

## What happens when 205317 lands
1. Read the smoke: 20/20 steps = 1,280 rows seen, 0 NaN / 0 OOM / 0 traceback, config check 0 unexpected
   (8 allowed differences), and the measured seconds per step.
2. Re-project `--time` = measured s/step × 437 × 1.25 and launch the **two full finetunes** (437 steps =
   28,000 rows = 1 epoch each; `CAMP_MAX_TRAIN=2` allows the pair, `CAMP_MAX_SUBMIT_PER_WAKE=2` allows both in
   one wake). The law's estimate is 19 h per seed; **over 24 h per seed → BLOCKED.md**.
3. If the smoke fails again on the data path, that is relaunch 2 of 2 for this cell → BLOCKED.md, and the
   builder hand-off becomes the blocking path.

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
| 205160 | arm T step 1, finetune-page transcription | COMPLETED 0:0 in 1:18:06, `best` | **19,380 pages, 0 empty, 2,600 at cap, 0.189 s/page, 1.30 GPU-h** | `expQ/textslots/tx_ft/part_0.jsonl` |
| 205161 | arm T step 2, first attempt | CANCELLED before it ran, 0 GPU-h, `closed` | 8 CPUs could not land on `gpu-be`; StartTime 12:28 | replaced by 205246 |
| 205246 | arm T step 2, the row build | COMPLETED 0:0 in 23:05, `best` | **20,000 rows, 80,000 pages, 0 empty, dml 1,152, 691.9 slots/row** | `data/textslots_ft_imgtext_20k/stats.json` |
| 205247 | arm T seed 42, 20-step smoke, first attempt | FAILED 1:0 in 1:43, `closed` | crashed in `concatenate_datasets` on the `doc_images` decode flag; 0 steps | `expQ/textslots/ft_ts_205247.out:120` (config check OK) |
| 205317 | arm T seed 42, 20-step smoke, relaunch | RUNNING homer-006 since 06:36 | — | `expQ/textslots/ft_ts_205317.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204750 / 204751 / 204752 / 204753 / 204760 / 204761** (label `textslots_prep`, the pisco chat, hand-off
  73925f): the config-only smoke of `ft_ts.sbatch` (204750, config check 7 differences / 0 unexpected), an 8-row
  transcription (26 pages) and **two real runs of `build_ft_imgtext.py`** (`--limit 8` and its `--shuffle_text`
  twin), both HEALTH OK exit 0 (204760: 8 rows, 32 pages, 0 empty, dml 1,088). These satisfy the law's "first run
  on real output" for the builder. Note: neither smoke could show the feature-flag fault — it appears only when
  `pisco/train.py` joins the new set with the photo set, which no CPU build does.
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
| **T. the text-slot finetune** (seeds 42, 43) | **data stage COMPLETE (set built, dml 1,152); the 20-step smoke is running** | after the smoke: re-project `--time`, launch both full finetunes; gate 2 = ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its interval below 0 |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | needs hand-off 24e7ef (the builder fix) before its set is built; gate 3 only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 205246: `sacct -X` COMPLETED 0:0, 23:05, homer-014, CPU only. `stats.json` quoted above; `dml.txt` = 1152.
- 205247: `sacct -X` FAILED 1:0, 1:43, homer-006. Config check `8 difference(s), 0 unexpected -> OK`
  (`ft_ts_205247.out:120`), traceback at the end of the same file. 0 training steps, so no number to report.
- Feature alignment verified before the relaunch with stdlib `python3` on the two `train/dataset_info.json`
  files (login node, hard rule 8): before the edit exactly one of the 9 column specs differed (`doc_images`,
  `{"feature": {"decode": false, "_type": "Image"}, "_type": "List"}` against
  `{"feature": {"_type": "Image"}, "_type": "List"}`); after it, 9 of 9 identical.
- **GPU-hours spent by this campaign: 5.30 of 115** (gate 0 0.41 + 204943 0.46 + 204964 1.32 + 204965 1.31 +
  205060 0.47 + 205160 1.30 + 205247 0.03). **Cells used: 15 of 32.** Submissions this wake: **1 of 2**.
  Disk 1.1 T free, floor 200 G.
- `gpucap land a100 1` before the launch: "VERDICT: yes — 2 free node(s)", gpu QOS 5 of 8 used (3 free). The
  relaunch repeated 205247's partition and wall-clock exactly (`-p gpu,gpu-be --requeue --time 2:00:00`).

## Law changed this wake
- `CAMPAIGN.md` health line **clarified, not relaxed**: "config check 3 (or 4) differences / 0 unexpected" now
  reads "**0 unexpected** (the deciding bar), measured count **7** for a full cell and **8** for a smoke", with
  the reason (the allow-list has 9 keys and the launcher's own regime flags differ from the recorded reference
  too). The bar itself — 0 unexpected — is untouched. No cap raised, no bar re-read after its data.
- `known_issues.md` gained **two rows**: the `concatenate_datasets` feature-flag crash with its fix, and the
  config-check count.
- `campaign.conf` unchanged (the wake may not edit it).

## Blockers / needs the owner
- None. Open hand-off **24e7ef** (pisco chat): the one-line builder fix, needed before **arm N's** twin set is
  built, not before arm T trains. The next owner checkpoint is **before arm N** (42 GPU-h), still far away.

## Deferred, costs nothing, decides nothing
- The "is the answer string inside the transcription?" split of the gate-1 difference (the whole net gain sat
  there in the recorded untrained read, `docs/slot_checks.md:164`). It needs the arrow evaluation sets loaded,
  which may not happen on the login node, so it rides on a later CPU cell rather than buying one of its own.
- The train-vs-evaluation page overlap check (`scripts/dedup/page_hash.py`, RUN never edited) on
  `data/textslots_ft_imgtext_20k`, now that it exists. It is a property of the *existing* reference training
  data too, so it changes no comparison in this campaign.
- `data/textslots_ft_imgtext_20k/shards/` holds 11 GB of the builder's intermediate shards beside the 11 GB of
  `train/`. Disk is 1.1 T free, so nothing is deleted (and `rm -r` is refused by the guard anyway).
- `docs/textslots_results.md` is unchanged this wake: no gate decided. Its fourth table (the finetune set: rows
  by source, documents per row, steps = 1 epoch, GPU-h) now has its numbers waiting — 20,000 document rows +
  8,000 photo rows, 4 pages per document row, 691.9 slots per row, 1.30 GPU-h of transcription — and is written
  when the first full cell reports.
