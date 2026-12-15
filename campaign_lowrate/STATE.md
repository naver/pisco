# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 — 2026-12-15 19:30. **Every engineering check the law demanded has now passed on all three document
lengths, and the recorded references are proven re-usable.** The three deciding cells of the main arm are
launched (the per-wake cap). Nothing about the owner's question — do more `<MEM>` slots help on long
documents? — is decided yet; no cell with more than 20 questions has produced an accuracy number.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The rate knob works, is affordable and breaks nothing — on 4-page, 10-page AND 40-page documents**
  (jobs 198703 / 198725 / 198726, each COMPLETED 0:0 in 11–19 min on one A100, one attempt, peak host
  memory 6.2–6.3 GB). In each job the same 20 questions are read three times, at 8 then 4 then 2 tokens
  per slot:
  - **the knob reaches the model.** Slots per question against the trained rate: ×1.9958 / ×3.9875 on 10
    pages, ×1.9959 / ×3.9876 on 40 pages, ×1.9895 / ×3.9789 on house documents — every one inside the
    law's 2.00 ± .02 and 3.99 ± .02 bars (n 20 each);
  - **it runs.** Zero prompts over the decoder limit anywhere, no out-of-memory, 20/20 rows judged at
    every rate in every job, `judge_unparseable` 0, 0 % of answers at the 512-token cap. Longest prompt
    seen 19 680 tokens against a 21 504 limit;
  - **it is affordable.** Steady-state wall per question on 40 pages: 7.5 s at the trained rate, 7.5 s at
    4 tokens per slot, 8.7 s at 2 — so **rate 4 costs ≈ 1.0× and rate 2 ≈ 1.2× the trained rate**, far
    inside the owner's "no worse than 3×". (The law's planning estimates were 1.15× and 1.4×.)
  - **positions fit.** Exact maximum over the whole campaign — 40 pages at 2 tokens per slot — is
    19 680 slots × stride 8 = **157 440 positions** against Qwen3.5-4B's 262 144. **No cell is dropped**,
    and the 40-page rate-2 cell is released.
- **The rate really changes the answers, more so the longer the document** (direction check, the fifth
  question review's condition for this round to mean anything; same 20 questions, seed 42). Predictions
  identical to the trained rate: 16/20 at rate 4 and 14/20 at rate 2 on 4-page house documents, 10/20 and
  10/20 on 10 pages, 9/20 and 6/20 on 40 pages. A count of 20/20 would have voided this round's
  long-document rows; it did not happen.
- **Today's code reproduces the recorded reference exactly, so the campaign owes no re-read**
  (arm S, job 198727, n 200 pairs). Seed-42 control at the trained rate, first 100 recorded questions of
  each long set, against the **pre-merge** file `expQ/longread/ctl_P_s42/eval/`: 10 pages **100/100**
  identical predictions, 100/100 identical judge verdicts, 100/100 identical slot counts (judge .5100 on
  both sides); 40 pages **100/100 / 100/100 / 100/100** (judge .4600 both sides). Consequence:
  every rate-4 / rate-2 cell of seed 42 pairs directly with the recorded file, **arm R is CLOSED UNUSED**
  (1.2 GPU-h returned), and seed 43 needs no arm-S cell — its twin `ctl_P_s43_m2` (job 196490) is already
  post-merge. Posted to the sibling campaigns as news `n399c3f`.
- **The decoder-length budgets in the law hold with ≥ 10 % headroom, checked against the FULL reference
  files (n 1 407 / 1 407 / 1 500), not the 20-row trials.** Projected maximum prompt at rate 4 / rate 2:
  house 1 068 / 2 038 (limits 2 048 / 3 072), 10 pages 2 806 / 5 266 (3 328 / 6 144), 40 pages
  10 276 / 20 116 (11 264 / 21 504). Maximum positions 157 440 (limit 262 144).
- **The six shared eval/judge files are byte-identical to the law's pinned md5s, verified two ways this
  wake** (this replaces last wake's wording, which the verifier correctly marked unsupported): each cell's
  own log reprints **five** of them (`eval_mm_4b.sh` b46cb720, `eval_mm_docqa.py` ef3c2b35,
  `judge_mm_docqa.py` 02bc8748, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256) plus the
  launcher's own 45f94e82; the sixth, `scripts/paired_judge.py` **b1b5135d**, cannot appear in a job log
  because the eval job never runs it — it was verified this wake by `md5sum` on the login node, with
  `git status --porcelain` clean on all six. New `known_issues.md` row.
- Carried from wake 1, unchanged: both known-positive controls the decision gates need PASS on recorded
  files — the length contrast recovers campaign longdoc's arm-U dilution at +2.84 / +3.34 pt (n 1 407
  each) and gives exactly +0.0000 for a file paired with itself; the uncompressed decoder beats the
  trained-rate control by +16.7 / +24.0 / +17.4 pt at seed 42 and +14.9 / +21.5 / +17.8 at seed 43
  (n 1 407 / 1 407 / 1 500, McNemar p < 0.001).
- provisional: for seed 43 the trained-rate twin to pair against is the POST-merge read
  `expQ/longread/ctl_P_s43_m2/eval/` (10 pages .5231, 40 pages .4442), not the pre-merge `ctl_P_s43/eval/`
  (.5139 / .4442) the law quotes as ".514". The two differ by +0.9 pt at 10 pages and 0.0 at 40 — exactly
  the recorded re-read spread. (Provisional because the backing numbers live in campaign longread's files,
  not in this campaign's grid; this wake did not re-derive them.)

**Open, and running** — three cells, the per-wake cap, all on `gpu-be`, nothing decided
- **199323 — arm A, rate 4, seed 42** (RUNNING on arrival). One job, three sets in the order of spend:
  1 500 house documents → 1 407 questions on 10 pages → 1 407 on 40 pages, all at 4 tokens per slot.
  `--time 10:00:00`, `--mem 24G`; expected ≈ 4.9 h. This is the main arm: it carries gate G1 (rate 4 −
  rate 8 ≥ +3 pt with the interval above 0 at BOTH seeds) and gate G2 (the length pattern).
- **199324 — arm A, rate 4, seed 43.** Identical to 199323 but for the seed; pairs with the post-merge
  twin `ctl_P_s43_m2`. Both seeds must land before G1 can read a gain.
- **199325 — arm B, rate 2, seed 42.** House documents then 10 pages at 2 tokens per slot (4× the trained
  slot count). `--time 5:00:00`, `--mem 16G`; expected ≈ 2 h. The 40-page rate-2 cell is released but
  queued behind these by the law's order of spend and the 3-submission cap.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, seed 42) | COMPLETED 0:0, verdict `best` | 12:43 | 3/3 rates | — | the feasibility gate; MaxRSS 6.2 GB |
| 198725 | F (40 pages, seed 42) | COMPLETED 0:0, verdict `best` | 19:01 | 3/3 rates | — | homer-016, MaxRSS 6.3 GB; released the 40-page rate-2 cell |
| 198726 | F (house documents, seed 42) + direction check | COMPLETED 0:0, verdict `best` | 11:17 | 3/3 rates | — | homer-010, MaxRSS 6.2 GB |
| 198727 | S (same-code check, seed 42) | COMPLETED 0:0, verdict `best` | 17:56 | 2/2 sets | — | homer-018; one preemption + requeue, set 1 resumed from its done marker (benign, new known_issues row) |
| 199323 | A (rate 4, seed 42) | RUNNING | 3:06 | set 1/3 (house) | ≈ 4.9 h | `--time 10:00:00`, `--mem 24G` |
| 199324 | A (rate 4, seed 43) | PENDING (Priority) | 0:00 | — | ≈ 4.9 h after start | same spec as 199323 |
| 199325 | B (rate 2, seed 42) | PENDING (Priority) | 0:00 | — | ≈ 2 h after start | `--time 5:00:00`, `--mem 16G` |
| 198682 | T tool trial (pre-wake, by the pisco chat) | COMPLETED, verdict `closed` | 2:30 | — | — | proves the ColQwen2 ranking path runs; decides nothing |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs in the queue belong to the live siblings qmem (199242) and firstshot
  (199247, 199248), and to the expmon daemon (195708) and a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all three PASSED** (198703 / 198725 / 198726) | nothing; the campaign is released and no cell is dropped |
| S same-code check | nothing — today's code on 100 recorded questions | **DONE — PASSED 100/100 on both long sets** (198727), 1 cell of 2 spent | nothing; pairing against the recorded files is licensed |
| R reference re-read (contingency) | — | **CLOSED UNUSED** — arm S passed | nothing; 1.2 GPU-h returned to the budget |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **both seeds running** (199323, 199324) | gates G1 (+3 pt, interval above 0, both seeds) and G2 (length pattern) |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | seed 42 house+10 pages running (199325) | then seed 43 house+10 pages, then the two 40-page cells (both released by 198725) |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | calibrate on its trained-rate row first; past the 25 GPU-h line → one owner question |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | top-K − all pages, both seeds, 40 pages; past the 25 GPU-h line |
| C missing control reads (2) | new sets for the fp32 control | not launched | reported side by side, never paired across models; past the 25 GPU-h line |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | the trained-rate row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A decides |

## Law amended this wake (tightening and arithmetic only; no rule relaxed, no cap raised)
- **Budget line rewritten as it required.** The law said "the trials replace [the rate factors] with
  measured numbers at the first wake after arm F, and this line is rewritten then". Measured: rate 4 =
  **1.0×** and rate 2 = **1.2×** the trained rate's steady-state wall (planning estimates were 1.15× and
  1.4×). Rebuilt total for F, S, A and **all four** B cells: **22.6 GPU-h** (was 23.1 for F, S, A, B, R).
- **Which cell crosses the owner's 25-GPU-h checkpoint, recomputed.** The bar is unchanged. It is no
  longer the rate-2 40-page cell at seed 43: the whole rate question now fits inside the 25 the owner
  released, with 2.4 h to spare. The first cells past 25 are arms **E, T and C** (≈ 20 h together), and
  one owner question is owed before the first of them.
- Arms table: arm R marked **CLOSED UNUSED** with its reason, arm S marked **DONE, PASSED** with its
  result and "1 of 2 cells spent". A wrong prediction is kept and marked, never deleted.
- `known_issues.md`: two new rows — the launcher's md5 line covers five of the six pins and why that is
  not a gap; a requeued multi-set job's five-line first set is the done-marker resume working, not a
  failure.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **3 of 3 allowed**. Cells used: **8 of 36**. GPU cells in flight: **3 of 3 allowed**.
- GPU-hours spent by this campaign: **1.06 of 52** (198703 0.21 + 198725 0.32 + 198726 0.19 + 198727 0.30
  + the pre-wake ranking trial 0.04). The three cells launched are worth ≈ 11.8 more.
- Capacity at launch: 26 GPUs free in `gpu-be`, 2.4 TB free under the project root (floor 200 GB).
- Every one of the four finished cells: exit 0, one attempt (198727 one benign preemption + requeue),
  0 prompts over the decoder limit, 0 unparseable judgements, every row judged.
- `expmon display --exp lowrate` still writes 0 table rows from 0 runs although the grid holds 8 cells
  with 3 verdicts and 3 probe lines: logged as a +1 of the standing expmon defect 43db294f (entry
  eccff622), not a campaign fault. The numbers live in the grid's probe lines and in
  `docs/lowrate_inference.md`, rewritten this wake with the full feasibility, direction-check and
  same-code tables.
- Second gripe this wake: `expmon note -j <id> "<text>"` — the spelling the wake prompt teaches — printed
  a usage message and wrote nothing; `--long` was needed. Logged as a +1 of 05ddb089 (entry fd4c725b).

- The tick's efficiency line ("the login's usage limit held this loop for 20.5 h, 89 % of the window —
  move the loop or the chats sharing its login to a login with room"): **this campaign cannot act on it.**
  `cc-team` moves a loop between Claude login slots by editing `~/.claude`, which hard rule 3 forbids the
  wake to touch, and the other chats on that login belong to other projects. It is the owner's or the
  `~/.claude` chat's call. Said once here, as the brief asks; not repeated and not escalated, because the
  campaign is not behind: 3 of 3 submissions were made this wake and the queue is full at its cap.

## Blockers / needs the owner
- none. No owner checkpoint is due: the whole rate question (arms F, S, A, B) now measures at 22.6 GPU-h,
  inside the 25 the owner released. The next owner question comes before arms E, T or C.
