# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 — 2026-12-14 20:55. The feasibility gate PASSED: the campaign is released. Three cells launched (the cap),
nothing about the question itself is decided yet.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **The whole campaign was allowed to proceed (job 198703, COMPLETED 0:0, 12m43, 20 questions, 10-page
  documents, seed 42, three rates in one job on one GPU).** All four parts of the feasibility gate pass:
  - the rate knob reaches the model — slots per question 1 199.5 at 8 tokens per slot, 2 394.0 at 4
    (**ratio 1.9958**, per-question range 1.9915–2.0000, n 20) and 4 783.0 at 2 (**ratio 3.9875**, range
    3.9831–3.9917). The law's bars are 2.00 ± .02 and 3.99 ± .02;
  - it runs — no out-of-memory, **zero** `exceeds --decoder_max_length` in the log, **20/20 rows judged** at
    every rate, `judge_unparseable` 0, 0 % of answers at the 512-token cap, one attempt, peak host memory 6.2 GB;
  - it is affordable — wall per question **5.9 s at rate 8, 3.2 s at rate 4, 4.2 s at rate 2**; rate 4 costs
    0.54× the trained rate, far inside the owner's "no worse than 3×" rule;
  - positions fit — Qwen3.5-4B `max_position_embeddings` = 262 144 (read from the base config); the campaign's
    longest cell, 40 pages at 2 tokens per slot, needs ≈ 19 100 slots × stride 8 ≈ 155 000. No cell is dropped.
- The trial's judge accuracies (.55 / .65 / .60 at rates 8 / 4 / 2) are **n 20 and decide nothing** — the gap
  between .55 and .65 is two questions. Recorded as probes on 198703 so nobody mistakes them for a result.
- Carried from wake 1, re-checked: both known-positive controls the decision gates need PASS on recorded files
  (length contrast recovers campaign longdoc's arm-U dilution at +2.84 / +3.34 pt, n 1 407 each, and gives
  exactly +0.0000 for a file paired with itself; the uncompressed decoder beats the rate-8 control by
  +16.7 / +24.0 / +17.4 pt at seed 42 and +14.9 / +21.5 / +17.8 at seed 43, n 1 407 / 1 407 / 1 500,
  McNemar p < 0.001). The six shared eval/judge files are byte-identical to the law's pinned md5s — job 198703's
  own log reprints all six.
- provisional: for seed 43 the rate-8 twin to pair against is the POST-merge read `expQ/longread/ctl_P_s43_m2/eval/`
  (10 pages .5231, 40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442) the law quotes as ".514".
  The two differ by +0.9 pt at 10 pages and 0.0 at 40 — exactly the recorded re-read spread. Seed 42 has only the
  pre-merge read, which is what job 198727 tests.
- New in `known_issues.md`: the first set of a 3-rate job pays the one-off GPU warm-up, so its wall per question
  is inflated (that is why rate 8 looks slower than rate 4 above). Never read the first set's wall as that rate's cost.

**Open, and running** — three cells, the per-wake cap, all seed 42, all on `gpu-be`
- **198725 — arm F, the 40-page trial.** Same 20 questions read at 8 / 4 / 2 tokens per slot on 40-page
  documents, `DML` 5612 / 11264 / 21504. It gates only its own cells: the 40-page rate-2 read happens only if
  this clears "it runs" and "it is affordable" there.
- **198726 — arm F, the house-document trial, and the direction check.** 4-page house documents, same three
  rates. If the three rates give *exactly* the same answers here, the rate is not reaching the model and that
  round's long-document rows would decide nothing (fifth question review).
- **198727 — arm S, the same-code check.** Rate 8 (unchanged), first 100 questions of the 10- and 40-page sets.
  Seed 42's only recorded reference was produced by pre-merge code; this says whether the campaign's new cells
  may be paired against it (100/100 identical answers) or whether that reference must be re-read in full.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, seed 42) | COMPLETED 0:0, verdict `best` | 12:43 | 3/3 rates | — | the feasibility gate; MaxRSS 6.2 GB, `--time 1:30:00`, `--mem 16G` |
| 198725 | F (40 pages, seed 42) | RUNNING | just started | 1/3 rates | ~35-60 min | `--time 2:00:00`, `--mem 24G` (4× the page images of the 10-page trial, whose MaxRSS was 6.2 GB) |
| 198726 | F (house documents, seed 42) + direction check | PENDING | 0:00 | — | ~20-30 min | `--time 1:00:00`, `--mem 16G`; rate-8 and rate-4 rows take the eval defaults, the regime the house reference was recorded in |
| 198727 | S (same-code check, seed 42) | PENDING | 0:00 | — | ~30-45 min | `--time 1:30:00`, `--mem 24G`; `LIMIT=100`, files carry `_lim100`, nothing recorded is overwritten |
| 198682 | T tool trial (pre-wake, by the pisco chat) | COMPLETED, verdict `closed` | 2:30 | — | — | ColQwen2 scored 20 questions × 40 pages; proves the ranking path runs, decides nothing |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs in the queue belong to the live siblings longread (198495), qmem (198503, 198493/4)
  and firstshot (198524), and to the qgen / rl chats (198687, 198712) — untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | 10-page cell PASSED (198703); 40-page (198725) and house (198726) running | release or drop the 40-page rate-2 cell; confirm the rate changes answers on house documents |
| S same-code check (2 cells) | nothing — today's code on 100 recorded questions | seed 42 running (198727); seed 43 not launched | 100/100 identical answers → pair with the recorded files; else re-read rate 8 in full (arm R) |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | not launched — next in the order of spend | gates G1 (+3 pt, CI above 0, both seeds) and G2 (length pattern) |
| B rate 2 (3-4 cells) | 8 → 2 tokens per slot | not launched | as A; the 40-page cell only if 198725 clears it there |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | calibrate on its rate-8 row first |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | top-K − all pages, both seeds, 40 pages |
| C missing control reads (2) | new sets for the fp32 control | not launched | reported side by side, never paired across models |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | rate-8 row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A |

## Health evidence this wake (numbers, not adjectives)
- Submissions this wake: **3 of 3 allowed**. Cells used: **5 of 36**. GPU cells in flight: **3 of 3 allowed**.
- GPU-hours spent by this campaign so far: **0.25** (198703 = 0.21, the pre-wake ranking trial = 0.04) of 52;
  the three cells launched are worth roughly 1.3 more.
- Measured rate factors, replacing the law's estimates for 10-page documents: rate 4 = **0.54×** and rate 2 =
  **0.71×** the rate-8 wall of the same job (both warm-up-inflated in the rate-8 direction, so the true factors
  are nearer 1.2× and 2.4× on compression time alone: `time_compress_mean_s` 3.54 / 1.22 / 2.44 s). The budget
  line in the law stays as written until the 40-page trial gives the number that actually binds.
- Capacity at launch: 6 GPUs free in `gpu-be`, 3.2 TB free under the project root (floor 200 GB).
- `expmon display --exp lowrate` still writes 0 table rows from 0 runs although the grid holds 5; logged as a +1
  of the standing expmon defect 43db294f, not a campaign fault. The numbers live in the grid's probe line and in
  `docs/lowrate_inference.md`, which was written this wake with the feasibility table.

## Blockers / needs the owner
- none. No owner checkpoint is due before the cells inside the 25 GPU-h the owner released; the first one is the
  40-page rate-2 cell at seed 43, far away.
