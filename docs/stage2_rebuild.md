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

## Stage-2 runs (training, no gate yet)

Test runs of 20 optimizer steps (1,280 of the 160,000 rows, seed 43, one A100 each) ended 2026-11-30 17:55-17:58; they
decide nothing, they check the path. The full runs (160,000 rows = 2,499 steps = 1 epoch) started 2026-11-30 18:04 on
the same nodes as their test runs.

| arm (one change vs K) | test run | config check (differences, unexpected) | loss ↓ step 10 → 20 | s/step (steps 10 → 20) | host RAM peak | stage 2 projected, GPU-h | full run |
|---|---|---|---|---|---|---|---|
| K control | 194562 | 2, 0 | 2.104 → 1.709 | 45.0 | 35.7 GiB | 31.2 | 194577, `expQ/rebuild/K` |
| S transcription share | 194563 | 8, 0 | 2.387 → 2.011 | 42.2 | 35.7 GiB | 29.3 | 194578, `expQ/rebuild/S` |
| W window targets | 194564 | 5, 0 | 2.064 → 1.681 | 46.3 | 34.9 GiB | 32.1 | 194579, `expQ/rebuild/W` |
| P fp32 masters | 194565 | 4, 0 | 2.249 → 1.850 | 50.4 | 37.3 GiB | 35.0 | 194580, `expQ/rebuild/P` |

Test-run differences are the seed and `max_steps` plus the arm's own keys. The recorded stage 2 (R2, job 184777) took
30.2 h for the same 2,499 steps (43.5 s/step with its evaluations). S's higher loss is consistent with more rows asking for a
full page transcription (not tested). The full runs passed the same config check at start (K 1, S 7, W 4, P 3
differences, 0 unexpected). Gate 1 (page word recall, change − K) is read when all four end.
