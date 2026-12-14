# STATE — campaign lowrate   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 — 2026-12-14 20:18. First wake of the campaign. One GPU cell submitted, nothing decided yet.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Both known-positive controls the decision gates need PASS, on recorded files, 0 GPU-h. Length contrast
  (`length_effect.py --strip_bucket`): campaign longdoc's arm-U dilution recovered at **+2.84 pt (seed 42) /
  +3.34 (seed 43), n 1,407 each**, against the recorded +2.843 / +3.340 — inside the ±0.1 pt bar the law sets; a
  file paired with itself gives exactly **+0.0000, n 1,407**. So the length gate can register an effect and
  registers nothing where there is none.
- Accuracy pairing (`paired_judge.py`): the uncompressed decoder beats today's rate-8 control on the same
  questions by **+16.7 / +24.0 / +17.4 pt** (seed 42: 10 pages / 40 pages / 4-page house documents, n 1,407 /
  1,407 / 1,500) and **+14.9 / +21.5 / +17.8** (seed 43), every one past the +10 pt bar, McNemar p < 0.001.
- The six shared eval/judge files are byte-identical to the post-merge md5s the law pins (eval_mm_4b b46cb720,
  eval_mm_docqa ef3c2b35, judge 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256), so new
  cells are same-code with seed 43's post-merge twins.
- provisional: for seed 43 the rate-8 twin to pair against is the POST-merge read `expQ/longread/ctl_P_s43_m2/eval/`
  (10 pages .5231, 40 pages .4442), not the pre-merge `ctl_P_s43/eval/` (.5139 / .4442) the law quotes as ".514".
  The two differ by +0.9 pt at 10 pages and 0.0 at 40 — exactly the recorded re-read spread. Seed 42 has only the
  pre-merge read, which is what arm S tests.

**Open, and running**
- **Arm F, the feasibility trial that gates the whole campaign — job 198703**, submitted this wake, on hold until
  the tick commits `scripts/lowrate/` (`--after-commit`; state PENDING/JobHeldUser is expected, not a fault).
  Seed-42 control, 10-page documents, the same 20 questions read three times in one job on one node at 8, then 4,
  then 2 tokens per memory slot. It reads: slots per question must be 2.00× and 3.99× the rate-8 count; no
  out-of-memory and no "prompt exceeds the decoder limit"; every row judged; and the extra wall-clock per question
  at rate 4 at most 3× the rate-8 wall of the same job. **Failing the last two at rate 4 stops the campaign.**
- Everything else (the 40-page and house-document trials, the same-code check, rate 4, rate 2, retrieval, the
  equal-token raw baseline, the slot-content recall probe) waits on that one cell, by the law's order of spend.

## Owned jobs (jobid | arm | state | elapsed | step | eta | note)
| 198703 | F (feasibility, 10 pages, seed 42) | PENDING (held for the commit) | 0:00 | — | ~30-45 min once it starts | rates 8/4/2 x 20 questions, `--time 1:30:00`, `--mem 16G`, gpu-be, poisoned/image nodes excluded |
| 198682 | T tool trial (pre-wake, by the pisco chat) | COMPLETED, verdict `closed` | 2:30 | — | — | ColQwen2 scored 20 questions x 40 pages, exit 0; proves the ranking path runs, decides nothing |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- none. The five other jobs of this project in the queue belong to the live siblings longread (198495), qmem
  (198503, 198493/198494 pending), firstshot (198524) and the qgen/rl chats (198687, 198699) — untouched.

## Open arms and the next decision for each
| arm | what it varies | status | next decision |
|---|---|---|---|
| F feasibility (3 cells) | the rate, on 20 questions | 10-page cell running (198703); 40-page and house cells not launched | read (a) slot ratio (b) it runs (c) ≤ 3× wall; then release or stop the campaign |
| S same-code check (2 cells) | nothing — today's code on 100 recorded questions | not launched | 100/100 identical answers → pair with the recorded files; else re-read rate 8 in full (arm R) |
| A rate 4 (2 cells) | 8 → 4 tokens per slot | not launched | gates G1 (+3 pt, CI above 0, both seeds) and G2 (length pattern) |
| B rate 2 (3-4 cells) | 8 → 2 tokens per slot | not launched | as A; the 40-page cell only if arm F clears it there |
| E equal-token raw baseline (3) | the pixel budget of a raw page | not launched | calibrate on its rate-8 row first |
| T retrieval, top-K pages as slots (2 rank + 3 eval) | which pages are read | tool trial done (198682) | top-K − all pages, both seeds, 40 pages |
| C missing control reads (2) | new sets for the fp32 control | not launched | reported side by side, never paired across models |
| M slot-content recall by rate (1) | the rate, on page transcription | not launched | rate-8 row must reproduce the recorded recall within ±1 pt first |
| A20 / A4s / AT (5) | 20 pages · position step 4 · text rate 4 | not launched | after A |

## Health evidence this wake (numbers, not adjectives)
- Submissions this wake: 1 of 3 allowed. Cells used: 2 of 36 (the pre-wake ranking trial counts). GPU-hours spent
  by this campaign: ≈ 0.04 (the 2m30 ranking trial); budget 52.
- Capacity at launch: 4 GPUs free in `gpu-be`, 3.2 TB free under the project root (floor 200 GB). At most 3
  campaign GPU cells at once: 1 in flight.
- Both reference models load: `expQ/lowrate/m_s4{2,3}/model` symlinks created this wake and resolve to
  `expQ/rebuild/ft_P_s4{2,3}/model`; seed-42 `config.json` reads compr_rate 8, spread layout, position stride 8,
  1,003,520 px — the law's fixed setting.
- The reference regime was read off the recorded jobs, not guessed: campaign longread read both long sets with
  `DML=5612` (decoder prompt limit), so the rate-8 row of 198703 uses 5612 and the rate-4 / rate-2 rows use the
  law's 3328 / 6144.

## Blockers / needs the owner
- none. No owner checkpoint is due before the cells inside the 25 GPU-h the owner released.
