# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 10 — 2026-12-16 12:48. **The owner answered and the last cell is running.** The REQUEST of 12:48
(standing auto-accept of this wake's own recommendation) chose option A of `BLOCKED.md`: the single arm-M
cell — does page-transcription recall rise as slots are added? Launched as **job 199782** (RUNNING on
homer-010, 1 of 3 submissions, cell 18 of 36). `REQUEST` and `BLOCKED.md` are deleted: no question is open.
Two things were corrected before launching, both written into the law and `known_issues.md`: the cell costs
**≈ 4.6 GPU-h, not the ≈ 2.5 the option table quoted** (still inside the owner's 5-GPU-h auto-accept and the
≈ 16.3 h left), and its known positive is **exact, not ±1 pt** — a zero-GPU pairing of two finished files
shows this read is bit-exact across jobs, nodes and the 2026-12-11 code merge.

## TL;DR — Settled / Open (readable as an email)

**Settled** (every Δ is the SAME model and the SAME questions read at a lower rate minus its own trained rate
of 8 tokens per slot; judge = Qwen3-8B rubric, answers capped at 512 tokens; 95 % paired bootstrap interval +
exact McNemar; `scripts/paired_judge.py`, md5 b1b5135d)

- **Four times the slots (2 tokens per slot) LOSES heavily on 40-page documents, at BOTH seeds.** Seed 42:
  judge **.3085 vs .4193 = −11.1 pt [−13.3, −8.9]**, McNemar 65 / 221, p < .001, n 1,407 (job 199776, verdict
  `best`, COMPLETED 0:0 first attempt, 4:04:24; twin `expQ/longread/ctl_P_s42/eval/…_p40.json`, pre-merge,
  licensed by arm S). Seed 43: **.3234 vs .4442 = −12.1 pt [−14.3, −9.8]**, McNemar 61 / 231, p < .001,
  n 1,407 (job 199777, COMPLETED 0:0, 3:56:11; twin `ctl_P_s43_m2`). **Gate G1 at 40 pages is closed for BOTH
  low rates.**
- **At 40 pages the ladder is monotone DOWN** — paired on the same model and the same 1,407 questions, so
  these are tests, not subtractions: rate 2 − rate 4 = **−6.1 pt [−7.9, −4.3]**, McNemar 46 / 132, p < .001
  (seed 42) and **−7.4 pt [−9.4, −5.5]**, 50 / 154, p < .001 (seed 43). Judge accuracy: trained rate
  .419 / .444 → twice the slots .370 / .397 → four times the slots .309 / .323. (Reported contrast G1b of the
  law: it decides no arm and no gate.)
- **Gate G2 (the length pattern) is negative in all FOUR readings.** Rate 4: Δ_len_rate = −8.4 pt
  [−11.1, −5.7], sign p 3.1e−09 (seed 42) and −6.9 pt [−9.6, −4.2], p 4.7e−07 (seed 43). Rate 2:
  **−10.5 pt [−13.2, −7.6]**, non-zero +120 / −259, sign p 7.5e−13 (seed 42) and **−12.2 pt [−15.1, −9.2]**,
  +112 / −268, sign p 7.2e−16 (seed 43), n 1,407 each, `scripts/longdoc/length_effect.py` (md5 2ef82f2c)
  `--strip_bucket`, outputs in `expQ/lowrate/length/`. **Both known-positive controls pass at both seeds:**
  campaign longdoc's arm-U dilution recovers **+0.0284** (recorded +0.02843) and **+0.0334** (recorded
  +0.03340), bar ±0.1 pt; a file paired with itself gives exactly **+0.0000**. **G2 is closed for both rates.**
- **Arm A, rate 4, the whole ladder** (rate 4 − rate 8, seed 42 / seed 43): 4-page house documents
  **+3.7 [+1.7, +5.5]** / **+3.6 [+1.9, +5.5]**, n 1,500 — both clear the owner's +3-pt bar; 10-page documents
  **+3.4 [+1.5, +5.5]** (clears) / **+2.2 [+0.3, +4.1]** (0.8 pt under the bar = PROMISING by the law, never a
  pass and never a fail), n 1,407; 40-page documents **−5.0** / **−4.7** (LOSS). *(provisional on the seed-43
  10-page row only: it depends on the twin choice below, which moves it between +2.2 and +3.1.)*
- **Arm B, rate 2, the whole ladder** (jobs 199325 / 199563 / 199776 / 199777, all COMPLETED 0:0): house
  documents **+3.3 [+1.4, +5.3]** / **+5.7 [+3.7, +7.8]**, n 1,500; 10 pages −0.6 [−2.6, +1.4] / +0.1
  [−2.1, +2.1], n 1,407 (flat at both seeds); 40 pages **−11.1** / **−12.1** (LOSS).
- **Twice the slots is the better low rate on LONG documents**: rate 2 − rate 4 = −6.1 and −7.4 pt at 40 pages
  (both seeds, CI wholly below 0). At 10 pages the same contrast reads −4.1 [−6.0, −2.1] (seed 42) and
  *provisional:* −2.1 [−3.9, −0.4] (seed 43) — the seed-43 figure sits inside the law's own 10-page
  read-to-read envelope (+0.9 pt [−0.3, +2.2]) with a CI bound of −0.4, so only the 40-page half is settled.
  On 4-page house documents the two seeds disagree in sign (−0.3 [−1.9, +1.4] p = .76 at seed 42; +2.1
  [+0.4, +3.8] p = .016 at seed 43, n 1,500) — no consistent short-document difference.
- **Where the short-document gain lives, at both seeds** (rate 4 vs trained rate, paired, 500 questions per
  source, probes on 199323 / 199324): MP-DocVQA (dense printed pages) **+7.0** / **+7.8**; InfographicVQA
  +2.6 / +5.0; SlideVQA +1.4 / −2.0. Only MP-DocVQA replicates with the interval above 0 at both seeds.
- **The 40-page loss is not a truncation artefact at any rate or seed.** Answers at the 512-token cap
  (`scripts/longdoc/cell_health.py`, jobs 199744 / 199778 / 199781, CPU): rate 2 **3.41 %** (seed 42) and
  **2.49 %** (seed 43) against the trained-rate twins' **2.91 %** / **2.49 %**; rate 4 3.27 % / 1.85 %. All
  under the law's 5 % bar and at most 0.5 pt apart. This rules out the OUTPUT cap only.
- **Health passes on every landed row.** Slot ratios ×1.9953 / ×1.9954 at rate 4 and ×3.9834 / ×3.9871 at
  rate 2 (law bars 2.00 ± .02 and 3.99 ± .02; the 40-page rate-2 rows read 26,941,595 slots against the twin's
  6,757,206 = 19,148 per question); 1,407 / 1,407 and 1,500 / 1,500 rows judged everywhere; `judge_unparseable`
  0 everywhere; **zero** `exceeds --decoder_max_length` in every job log (positive control on 199776's log);
  longest decoder prompt of the campaign 19,962 of DML 21,504.
- **The price of the extra slots stays inside the owner's 3× bar even at the extreme.** Model time per
  question at 40 pages: 6.09 s at the trained rate → 6.81 s at rate 4 (×1.12) → **8.10 s at rate 2 (×1.33)**
  at seed 42, and 6.06 → 6.30 → 7.70 (×1.27) at seed 43.
- **Still far from "good enough".** Against the uncompressed decoder (.659 on the same 1,407 questions), the
  40-page gap is −24.0 / −21.5 pt at the trained rate, −28.9 / −26.2 at rate 4 and **−35.0 / −33.5 at rate 2**.
  Known-positive for the pairing on that set: uncompressed − trained-rate control = +24.0 / +21.5 pt, past the
  ≥ +10 pt the law requires.
- **NEW this wake, 0 GPU-h — the page-transcription read is BIT-EXACT across jobs, nodes and the 2026-12-11
  merge.** `scripts/longdoc/recall_pair.py` (md5 ea4a6bcd) on the recorded `expQ/rebuild/recall/p_docqa.json`
  (job 194828, homer-013, 2026-12-02) against the independent re-read `expQ/firstshot/recall/p2_docqa.json`
  (job 198524, 2026-12-14, post-merge code): **+0.000 [+0.000, +0.000] on 360 / 360 pages**, per source
  infovqa .529, mpdocvqa .782, slidevqa .781, **ALL .697**, answer-in-rebuild 198 / 360 on both. Recorded at
  rate 8: **39,140 slots** over those 360 pages (mean 108.7, max 123). Probe on 199782
  (`kp_reread_spread_pt=0.0`, `kp_reread_pages_identical=360`, `kp_r8_recall_recorded=0.697`,
  `kp_r8_mems_total=39140`). This turns arm M's ±1-pt known positive into an exact one.
- **The owner's SECOND pre-registered reading is the one the evidence supports**: *a gain at 10 pages but a
  loss at 40 → the decoder must first be trained to read many slots.* *(provisional on "at both rates": at
  rate 2 the 10-page rows are flat, −0.6 and +0.1, so the short-document gain at that rate is carried by the
  4-page house set.)* The campaign's own pre-registered prediction said the opposite on 40 pages; it is marked
  WRONG in the law and kept.

**Carried from earlier wakes**
- **provisional: arm F (feasibility, jobs 198703 / 198725 / 198726, verdict `best`)** — the rate knob reaches
  the model at every length (slot ratios 1.9958 / 3.9875, 1.9959 / 3.9876, 1.9895 / 3.9789), nothing over the
  decoder limit, affordable. Provisional because every cell is **n 20**. Its 157,440 is a POSITION-ID count
  (max slots × stride 8), under the decoder's 262,144; the largest *prompt* measured is 19,962 tokens.
- Arm S (job 198727, verdict `best`): today's code reproduces the pre-merge seed-42 reference exactly — 100 of
  100 predictions, judge verdicts and slot counts on BOTH long sets. The pre- and post-merge **house** reads
  are identical answer for answer at both seeds (+0.000, n 1,500), so a house row pairs the same against either.
- **provisional: seed 43's trained-rate twin on the LONG sets is the POST-merge `ctl_P_s43_m2`** (10 pages
  .5231, 40 pages .4442), not the pre-merge `ctl_P_s43` (.5139 / .4442). It matters only on 10 pages, where it
  moves the seed-43 rate-4 Δ between +2.2 and +3.1 pt, across the owner's +3-pt bar. Every seed-43 long row
  names its file.

**Open, and running — ONE cell: arm M, job 199782** (RUNNING on homer-010 since 12:57, 1 of 3 GPU cells
allowed in flight). Three transcription passes of `expQ/rebuild/P/model` over the same 360 gold pages of
`eval_data/mm_docqa_1500_1m` (120 per source) at 8 → 4 → 2 tokens per slot, one job, one node. Expected wall
≈ 4:33 (measured basis: 5,098 s for one 360-page pass, job 198524's log), `--time 13:40:00`, `--mem 17G`.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (10 pages, s42) | COMPLETED 0:0, `best` | 12:43 | 3/3 rates | — | feasibility gate, MaxRSS 6.2 GB |
| 198725 | F (40 pages, s42) | COMPLETED 0:0, `best` | 19:01 | 3/3 rates | — | released the 40-page rate-2 cell |
| 198726 | F (house, s42) + direction check | COMPLETED 0:0, `best` | 11:17 | 3/3 rates | — | homer-010 |
| 198727 | S (same-code check, s42) | COMPLETED 0:0, `best` | 17:56 (+22:20) | 2/2 sets | — | 100/100 on both long sets |
| 199323 | A (rate 4, s42) | COMPLETED 0:0, `best` | 3:33:53 (12.13 h over 6 attempts) | 3/3 sets | — | 40-page LOSS −5.0 pt |
| 199324 | A (rate 4, s43) | COMPLETED 0:0, `best` | 3:22:56 (8.56 h over 5) | 3/3 sets | — | 40-page LOSS −4.7 pt |
| 199325 | B (rate 2, s42) | COMPLETED 0:0, `best` | 1:32:48 (+1:57:22) | 2/2 sets | — | MaxRSS 6.0 GB |
| 199563 | B (rate 2, s43) | COMPLETED 0:0, `best` | 1:58:01 (+0:01:36) | 2/2 sets | — | house + 10 pages |
| 199566 | H (health round 1, CPU) | COMPLETED 0:0, `best` | 0:02 | 10/10 files | — | the cap-share bar |
| 199742 | B (rate 2, s42, 40 pages) | FAILED 1:0, `closed` | 0:51 | 0/1 set | — | launch typo, bare set name; 0.01 GPU-h |
| 199743 | B (rate 2, s43, 40 pages) | FAILED 1:0, `closed` | 0:51 | 0/1 set | — | same typo |
| 199744 | H (health round 2, CPU) | COMPLETED 0:0, `best` | 0:02 | 4/4 files | — | cap share 1.85 % at 40 pages, s43 |
| 199776 | B (rate 2, s42, 40 pages) | COMPLETED 0:0, `best` | 4:04:24 | 1/1 set | — | −11.1 pt, ONE attempt, homer-020 |
| 199777 | B (rate 2, s43, 40 pages) | COMPLETED 0:0, `best` | 3:56:11 | 1/1 set | — | −12.1 pt, ONE attempt, homer-018 |
| 199778 | H (health round 3, CPU) | COMPLETED 0:0, `best` | 0:02 | 2/2 files | — | cap share 3.27 % vs 2.91 %, s42 |
| 199781 | H (health round 4, CPU) | COMPLETED 0:0, `best` | 0:02 | 2/2 files | — | cap share 3.41 % / 2.49 %, rate 2 |
| **199782** | **M (slot content by rate)** | **RUNNING** | 0:03 at 13:00 | plumbing → 3 passes | ≈ 17:35 | **launched this wake**, homer-010 |
| 198682 | T tool trial (pre-wake) | COMPLETED, `closed` | 2:35 | — | — | proves the ColQwen2 path runs |

## Adopted jobs (found running, not launched by the campaign — never killed, never duplicated)
- none. The other pisco jobs belong to the live siblings (199780, a qmem `eval_qr` cell), to the expmon daemon
  (195708) and to a Reranking chat (198427) — all untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | **DONE — all PASSED** | nothing |
| S same-code check | nothing — today's code on recorded questions | **DONE — PASSED** | nothing |
| R reference re-read | — | **CLOSED UNUSED** | nothing; 1.2 GPU-h returned |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 and 10 pages, LOSS on 40 | nothing |
| B rate 2 (4 cells) | 8 → 2 tokens per slot | **DONE — DECIDED at both seeds**: gain on 4 pages, flat on 10, heavy LOSS on 40 | nothing |
| H health (4 cells) | nothing | **DONE for every landed row** | nothing |
| **M slot-content recall by rate (1)** | the rate, on page transcription | **RUNNING, job 199782** | when it ends: known positive first (m_r8 must reproduce .697 EXACTLY and 39,140 slots), then `recall_pair.py` m_r4 / m_r2 against the same reference; verdict, deliverable, then close |
| E equal-token raw baseline (3) | the pixel budget of a raw page | **NOT RUN — does not fit** | none; a separate campaign if the owner wants it |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | **NOT RUN — does not fit** (tool trial 198682 done) | same |
| C missing control reads (2) | new sets for the fp32 control | **NOT RUN — does not fit** | same |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | **NOT RUN — does not fit** | same |

## Owner REQUEST executed this wake (2026-12-16 12:48)
- The REQUEST applied the owner's standing auto-accept (2026-11-12 "i accept all recommended actions") to this
  campaign's own recommendation: **option A — the single arm-M cell**. Executed exactly and nothing wider:
  job 199782, one cell, three passes, no judge / guard / rule touched, fully undoable (it writes only new files
  under `expQ/lowrate/recall/`). `REQUEST` deleted; the `BLOCKED.md` section deleted with it. **No question is
  open.**
- **Price corrected before launching, and the correction is recorded in the law:** the option table quoted
  ≈ 2.5 GPU-h; the measured basis (5,098 s for one 360-page pass of that exact model and set, job 198524's log
  `[360/360] 5098s`) makes three passes **≈ 4.6 GPU-h**. Still under `CAMP_AUTO_ACCEPT_GPU_H=5` and inside the
  ≈ 16.3 h left, so the auto-accept holds; had it been over 5 the REQUEST itself says not to act.
- The non-blocking training question that rode inside that BLOCKED section ("is a chain TRAINED at 4 tokens per
  slot worth ≈ 60 GPU-h?") is **not** lost: by the law's "On acceptance" rule it is put ONCE, at the close of
  the campaign, with the complete tables beside it, and goes to the pisco chats as a hand-off. It is carried in
  `docs/lowrate_inference.md` §5 item 3 meanwhile. It is NOT re-opened as a blocker while arm M runs.

## Law amended this wake (tightened only)
- `CAMPAIGN.md`, Budget and caps: **arm M re-priced from a measured wall** (≈ 4.6 GPU-h, not ≈ 2.5), with the
  standing rule that every future `BLOCKED.md` option table prices each option from a measured wall of the same
  shape × the number of passes and prints that basis in the option row. After arm M ≈ 11.7 GPU-h remain; arms
  E / T / C (≈ 20 h) still do not fit. **No cap raised, no bar moved, no gate changed, no arm opened.**
- `known_issues.md` gains two rows: (1) an option-table price that is not a measured wall (arm M was 1.8× its
  quote); (2) how to calibrate a known positive from finished files at 0 GPU-h before the cell runs — the
  page-transcription read is bit-exact, so its ±1-pt bar is really an exact bar.

## Health evidence this wake (numbers, not adjectives)
- Submissions: **1 of 3 allowed** (199782, GPU). Cells used: **18 of 36**. GPU cells in flight: **1 of 3**.
- **GPU-hours, measured over EVERY attempt** (`sacct --duplicates`, 1 A100 per cell): **35.66 consumed** of the
  52 ceiling before this wake; arm M adds ≈ 4.6 projected, leaving **≈ 11.7 h**. Nothing else will be launched.
- Capacity at launch: 52 GPUs free in `gpu-be`, 4.8 TB free under the project root (floor 200 GB).
- Pinned code md5s verified this wake, `git status --porcelain` clean on each: `recall_rate.sbatch` b5e887ba,
  `mem_recall.py` 9f241620, `recall_pair.py` ea4a6bcd, `analyze_mem_recall.py` cdcded44, `model.py` 2a1cc007,
  `mm_collator.py` 5a8bb256; also `paired_judge.py` b1b5135d, `eval_mm_docqa.py` ef3c2b35, `judge_mm_docqa.py`
  02bc8748, `eval_mm_4b.sh` b46cb720, `eval_rate.sbatch` 45f94e82, `health.sbatch` 5d648624, `cell_health.py`
  981c0764, `length_effect.py` 2ef82f2c. **No code was written or changed this wake**, HEAD 140feb3, so no
  `--after-commit` was owed.
- `CODEREVIEW.md` (2026-12-15 23:48, `health.sbatch`): **0 findings, 0 critical** — nothing to fix.
- Verifier: the newest pass (`VERIFY.md`, 2026-12-16 12:18) reads **17 claims — 11 supported, 6 provisional,
  0 unsupported**. The standing `ALERT` still quotes the OLDER 2026-12-15 23:48 pass ("1 claim not backed");
  that claim is gone — every provisional claim above carries the `provisional:` marking the verifier asked for,
  and the three it would not raise higher (arm F's n 20, the seed-43 10-page twin, the equal-slot side-by-side)
  are written as such. Nothing is claimed here that the grid does not back.
- Deliverable `docs/lowrate_inference.md` rewritten (not appended): new §3 table with the bit-exact
  transcription re-read, new §5.1 with arm M's two possible readings fixed in advance, §5 item 2 now says the
  other side arms will not run, §6's stale "about one GPU-hour" corrected to 4.6.
  `expmon display --exp lowrate` refreshed (18 rows).

## Blockers / needs the owner
- **None. `BLOCKED.md` does not exist and no question is open.** The one remaining owner question (a chain
  *trained* at a low rate, ≈ 60 GPU-h) is scheduled by the law for the close of the campaign, after arm M, and
  is carried in the deliverable until then.
