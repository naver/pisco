# Stage-2 rebuild — results (campaign rebuild)

Rewritten whenever a gate decides. Law: `campaign_rebuild/CAMPAIGN.md`. Live state: `campaign_rebuild/STATE.md`.

**Question:** can a rebuilt stage 2 (pretraining on page images) teach the image slots to keep the page's words?
Arms: K = control (today's recipe, seed 43), S = larger share of page transcription on document pages, W = transcription
of a random window of long pages, P = fp32 master weights, L = finetune with the judged-wrong teacher labels removed.

**Metric of gate 1:** page word recall ↑ in [0, 1] = share of the words of the page's uncompressed transcription found in
the text the model rebuilds from the page's slots alone (`scripts/longdoc/mem_recall.py`, plain `<AE>` prompt, greedy,
768 new tokens), paired per page by `scripts/longdoc/recall_pair.py` (bootstrap 95% CI, sign test).

## Feasibility gate — can gate 1 be read on today's code? (read 2026-11-25; PASSED by owner decision 2026-11-30)

Set `eval_data/slotcheck_dense100`: 100 dense document pages, untrained by every model below except the overfit one.
Compression rate: 8 visual tokens per slot, 116-123 slots per page (mean 119.9). Text-layer ceiling .974 (job 191893).

| check | model | n pages | word recall ↑ today | word recall ↑ recorded | today − recorded (95% CI, up / down pages, sign p) | bar | health | verdict |
|---|---|---|---|---|---|---|---|---|
| R2 = recorded stage 2, the start of every arm | `expQ/archq3/pt_mm_5M_spread/model` | 100 | **.715** (job 193565) | .702 (job 191893) | +1.3 pt [−2.4, +5.2], 52 / 45, p .54 | .702 ± .01 | 100 rows, 120 slots/page as recorded, stride 8 | missed by 0.3 pt; counted as passed (owner, 2026-11-30) |
| known positive: overfit on these 100 pages | `expQ/slotcheck/o_bf16/model` | 100 | .921 (job 193566) | .921 (job 192209) | 0.0 pt, 100 / 100 texts identical | .921 ± .01 | 100 rows, stride 8 | pass |
| reference transcription, paired with itself | uncompressed Qwen3.5-4B | 100 | 1.000 (job 193567) | 1.000 | fresh vs recorded reference: 1.000 (9 pages differ by < 0.1 pt) | 1.000 | 100 rows | pass |

**What it means for the stage-2 recipe:** the readout and today's code give the recorded numbers, but one read of a
non-overfit model moves by a lot from run to run, so gate 1 on 100 pages can only see large gains. The owner counted the
check as passed ("stage 2: yes", 2026-11-30 17:10); in exchange every model of one page set is read in one recall job
(one node), with a fresh R2 read beside the control, and R2's read-to-read difference is reported beside the seed floor.

Why the R2 bar was missed (evidence, not a guess):
- The code path is unchanged. The only change to `pisco/model.py` since the recorded run (994cff3d → 2a1cc007) is the
  opt-in one-row pad guard, off by default and off in R2. `mem_recall.py` and `probe_mem_recall.py` have the same md5.
- The same code reproduces the recorded run exactly on one node: the 5-page check pass of job 193565 (homer-019) wrote
  the same 5 texts as job 191893 (homer-016). Its 100-page pass (homer-017, all A100-SXM4-80GB) changed 99 of 100 texts.
- The overfit model does not move at all (100 / 100 identical texts): its outputs are very confident. R2's are not:
  10 of 100 rebuilds differ from the first character and 21 within the first 20 (the model starts at another part of
  the page); the median page diverges after 78 characters of a ~2,800-character rebuild.
- Size of this run-to-run noise on R2, per page: standard deviation of the difference .20; mean absolute difference .12;
  28 of 100 pages move by more than 10 pt; the largest move is 70 pt. On 100 pages that alone gives a paired CI of about
  ±4 pt, so a true +3 pt gain cannot clear "CI above 0" on the dense sets; on the 360 eval pages about ±2 pt.
- Not settled: the node-level cause. A candidate is the Triton kernels of Qwen3.5's linear-attention layers
  (flash-linear-attention picks its kernel settings by timing them), which changes bf16 rounding; untested.

## Checks gate 2 relies on (decided 2026-12-01)

| check | what was run | n | result | bar | verdict |
|---|---|---|---|---|---|
| finetune launchers train what R trained | `scripts/rebuild/preflight_cpu.sbatch` on the committed `ft.sbatch` (job 194766) | 40 unit tests; 9 resolved configs (stage 2 K / S / W / P, finetunes K 42 / 43, L 42 / 43, P 42) | 40 / 40 tests pass; every config differs from the recorded one only in the keys the law allows (0 unexpected) | 0 unexpected | pass |
| R's recorded answers still come out of today's code (arm L's baseline) | R s42 (`expQ/ft_mm_4b_184778/model`) re-run on the 1,500 document questions, PX 1,003,520 (job 194768) | 1,500 questions | 1,500 / 1,500 answers identical to the recorded file, judge accuracy ↑ .610 = recorded .610 | ≥ 1,493 / 1,500 identical | pass: R's six recorded eval files are arm L's baseline, no re-run |

**What it means:** a gate-2 difference against R or against the control finetune is not a code-drift artefact of the
finetune path.

## Arm L — finetune with the judged-wrong teacher labels removed (gate 2 read 2026-12-02; verdict waits for the finetune floor)

Change: finetune rows whose teacher label the Qwen3-8B rubric judge scores wrong against the dataset gold are dropped
(a refusal label counts as wrong unless the gold is a refusal). Kept 20,782 of 28,000 rows (documents 14,468 / 20,000,
photos 6,314 / 8,000; job 194777) = 324 optimizer steps; R (the reference finetunes) trained 28,000 rows = 437 steps.
Both start from R2, same recipe, 1 epoch. Metric: judge accuracy ↑ (Qwen3-8B rubric, greedy, answer cap 32), paired per
question by `scripts/paired_judge.py` (bootstrap 95% CI, exact McNemar). Compression rate: 8 tokens per slot; documents
107.7 slots per page (430.7 per question, 4 pages), photos 52.9 slots per photo, text 53.3 slots per question.

| arm | model | set | n pairs | L judge accuracy ↑ | R judge accuracy ↑ | L − R (95% CI, McNemar L-only / R-only, p) | finetune floor | uncompressed judge accuracy ↑ | health | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| L s42 | `expQ/rebuild/ft_L_s42` (194795 → eval 194802) | documents | 1,500 | .619 | .610 | +0.9 pt [−1.2, +2.9], 134 / 121, p .45 | pending (K-ft) | .809 | 1,500 rows, 0 unparseable | under the 3-pt bar |
| L s43 | `expQ/rebuild/ft_L_s43` (194796 → 194803) | documents | 1,500 | .639 | .615 | +2.4 pt [+0.3, +4.5], 146 / 110, p .029 | — | .809 | idem | under the 3-pt bar |
| L s42 | idem (194829) | photos | 1,500 | .685 | .677 | +0.9 pt [−0.8, +2.6], 92 / 79, p .36 | pending | .717 (451k px) | idem | guard held |
| L s43 | idem (194879) | photos | 1,500 | .691 | .685 | +0.6 pt [−1.1, +2.4], 95 / 86, p .55 | — | .717 | idem | guard held |
| L s42 | idem (194880) | text (CML 4096) | 1,500 | .725 | .718 | +0.7 pt [−1.1, +2.3], 92 / 82, p .50 | pending | .807 | idem | guard held |
| L s43 | idem (194881) | text | 1,500 | .736 | .724 | +1.2 pt [−0.5, +3.0], 98 / 80, p .20 | — | .807 | idem | guard held |
| both seeds pooled | — | documents | 3,000 | .629 | .613 | +1.6 pt [+0.2, +3.1], 280 / 231, p .034 | — | .809 | — | — |

Documents per source, L − R: infovqa +1.2 / +4.8 pt (s42 / s43; s43 p .010), mpdocvqa −0.8 / −0.2, slidevqa +2.2 / +2.6.
Finetune loss, mean of the last 10 logs: L .344 / .347 vs R .435 / .436 (fewer hard rows, not comparable as quality).

**What it means for the recipe (provisional until the K-ft floor, ≈ 15:30 2026-12-02):** dropping the judged-wrong
labels does not reach the +3-pt bar at either seed (+0.9 and +2.4 pt), so arm L cannot PASS; it loses nothing on photos or
text. The prediction "L ties R within ±2 pt at both seeds" holds at s42 and misses at s43 (+2.4). Even a gain would not
separate cleaner labels from fewer rows / steps (324 vs 437): that needs a random-drop control finetune.

## Stage-2 runs (training)

Test runs of 20 optimizer steps (1,280 of the 160,000 rows, seed 43, one A100 each) ended 2026-11-30 17:55-17:58; they
decide nothing, they check the path. The full runs (160,000 rows = 2,499 steps = 1 epoch) started 2026-11-30 18:04.

| arm (one change vs K) | test run | config check (differences, unexpected) | loss ↓ step 10 → 20 | s/step (steps 10 → 20) | host RAM peak | full run | full-run loss ↓ (last-10 mean; R2 .880) | document-row task shares at 140,008 rows (image AE / text / cont / desc / find) | health |
|---|---|---|---|---|---|---|---|---|---|
| K control | 194562 | 2, 0 | 2.104 → 1.709 | 45.0 | 35.7 GiB | 194577, 32:53 h | .892 | .275 / .501 / .050 / .076 / .098 | OK |
| S transcription share | 194563 | 8, 0 | 2.387 → 2.011 | 42.2 | 35.7 GiB | 194578, 28:59 h | .795 | .525 / .250 / .050 / .076 / .100 | OK |
| W window targets | 194564 | 5, 0 | 2.064 → 1.681 | 46.3 | 34.9 GiB | 194579, 30:05 h | .881 | .244 + window .032 / .499 / .050 / .074 / .101 | OK |
| P fp32 masters | 194565 | 4, 0 | 2.249 → 1.850 | 50.4 | 37.3 GiB | 194580, running (2,311 / 2,499 steps at 06:05) | .830 at 144,000 rows | — | running |

Desc rows without a chat fall back to image AE in every arm, so K's document shares sit +7.5 / −7.4 pt off the .2 / .15
mix; each arm is read after that shift (S .525 − .075 = .450 vs .45). Share of document image-AE targets cut at 768
tokens: K .227, S .226, W .227. S's lower loss is consistent with 2.25× the image-AE share. Gate 1 (page word recall,
change − K) is read when P ends (recall jobs chained after it).
