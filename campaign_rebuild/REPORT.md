# Campaign report — rebuild (2026-12-04 03:04)
Successor of campaign 'slotcheck' (report `campaign_slotcheck/REPORT.md`, brief `campaign_slotcheck/SUCCESSOR.md`, findings `docs/slot_checks.md`). **Question (owner, 2026-11-25 18:40 / 18:54 / ~19:25, hand-offs 4c0b26 + d30825):** rebuild stage 2 so the image slots keep the page's words. Owner's words: "A — a new campaign, stage 2 with a larger
window 2026-11-25 → 2026-12-04 (until 2027-02-23) · 397 ticks · 27 wakes (0 rc≠0) · 217.4 GPU-h over 52 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 114.6 h of its 198.0 h window (57%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- arm L s43 finetune: gate 2 read with s42, NO PASS, closed, no repeat (owner ruling 2026-12-03 17:56, option A). Documents L - R s43 +2.4 pt [+0.3, +4.5] p .029, n 1,500 paired; s42 +0.9 [-1.2, +2.9] p .45. See 194795 — job 194796, closed
- arm L (cleaned finetune labels) gate 2: NO PASS, closed, no repeat — owner ruling 2026-12-03 17:56 (REQUEST, 'yes' to BLOCKED.md question 2, option A). Judge accuracy L - R, n 1,500 paired per set: documents s42 +0.9 pt [-1.2, +2.9] p .45 (194802), s43 +2.4 [+0.3, +4.5] p .029 (194803); bar +3 with CI above 0 at both seeds missed; not PROMISING (s42 misses p < .05; its repeat = the s43 pair, already read). Guards held (photos +0.9 / +0.6, text +0.7 / +1.2). 20,782 rows / 324 steps vs R 28,000 / 437 — job 194795, closed
- arm S (transcription share) closed at gate 1, owner ruling 2026-12-03 17:56 (REQUEST, 'yes' to BLOCKED.md question 2, option A): fails both pass sets (held-out dense +2.3 pt [-2.5, +6.9], n 100; eval pages +1.6 [-0.6, +3.7], n 360, inside the 1.9 seed floor; jobs 194826 / 194828); no S finetune. Stage-2 health: 2,499/2,499 steps = 160,000 rows, no NaN, last-10 loss .795 = -11.7 % of the law's .90 (outside the 10 % band on the LOW side); owner accepted it as explained by S's 2.25x image-AE share (a lower-loss task); no relaunch — job 194578, closed
- provisional (one finetune seed): arm P gate 2 PASS. Health OK: COMPLETED 0:0 10:47:58 homer-009, 437/437 steps = 28,000 rows = 1 epoch, no NaN, config check 3 differences 0 unexpected, last-10 loss .392 (K-ft .420), MaxRSS 22.0 GiB. P-ft - K-ft judge accuracy, n 1,500 paired Q each: documents +3.3 pt [+1.2, +5.3] McNemar 156/107 p .003 (bar +3, CI above floor .6: met); photos +2.2 [+0.5, +3.9] p .017; text -0.5 [-2.2, +1.1] p .59 (guards held). Evals 194990/194991/195047 — job 194989, best
- arm P (fp32 trainable weights in stage 2, lr 3e-5, seed 43): gate 1 one set of two (held-out dense +8.6 pt, eval pages +1.5 inside floor); gate 2 PASS at finetune seed 42 via 194989 (documents +3.3 pt [+1.2, +5.3] p .003, guards held). Stage-2 health: 2,499/2,499 steps = 160,000 rows, last-10 loss .840. provisional until the seed-43 repeat — job 194580, best
- health OK: COMPLETED 0:0 17:18 homer-010, 1,500 rows, judge on all, 0 unparseable, CML 4096. P-ft text .717 vs K-ft .722: -0.5 pt [-2.2, +1.1] p .59; guard held (floor .4); uncompressed .807 — job 195047, closed
- … 38 more

**Open, and running**
- ft.sbatch — job 195192 RUNNING 9:01:21
- ft.sbatch — job 195193 RUNNING 9:01:13
- PX=1003520 — job 195194 PENDING 0:00
- PX=1003520 — job 195195 PENDING 0:00
- PX=1003520 — job 195296 PENDING 0:00
- CML=4096 PX=1003520 — job 195297 PENDING 0:00
- … 2 more

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| kind=unit_tests | 193554 | FAILED | 0.0 | closed | pre-arm unit tests, FAILED rc 1 in 3:10: 39/40 OK, one test-side miscount (Asser |
| kind=preflight_cpu | 193564 | COMPLETED | 0.0 | closed | pre-arm proof: RESULT preflight_cpu_ok=1, 40/40 unit tests (off = old RNG stream |
| kind=recall passes=r2_dense100:/beegfs/scratch/user/hdejean/pisco/expQ/archq3/pt_mm_5M_spread/model:slotcheck_dense100 px=1003520 | 193565 | COMPLETED | 0.0 | closed | feasibility gate R2 cell: 100/100 pages, stride 8, plumbing 5 pages non-empty; p |
| recall.sbatch | 193566 | COMPLETED | 0.0 | closed | feasibility gate known positive: o_bf16 100/100 pages, recall .921 = bar .921 +- |
| recall.sbatch | 193567 | COMPLETED | 0.6 | closed | feasibility gate reference: 100/100 pages, self-pair 1.000 PASS; vs recorded ref |
| pt_stage2.sbatch | 194562 | COMPLETED | 0.4 | closed | plumbing OK: K smoke 20 steps = 1,280 rows, COMPLETED 0:0 24:11 homer-007; confi |
| pt_stage2.sbatch | 194563 | COMPLETED | 0.4 | closed | plumbing OK: S smoke 20 steps = 1,280 rows, COMPLETED 0:0 23:23 homer-019; confi |
| pt_stage2.sbatch | 194564 | COMPLETED | 0.4 | closed | plumbing OK: W smoke 20 steps = 1,280 rows, COMPLETED 0:0 24:36 homer-019; confi |
| pt_stage2.sbatch | 194565 | COMPLETED | 0.4 | closed | plumbing OK: P smoke 20 steps = 1,280 rows, COMPLETED 0:0 26:14 homer-020; confi |
| pt_stage2.sbatch | 194577 | COMPLETED | 32.9 | closed | health OK: arm K stage 2 (control, seed 43) COMPLETED 0:0 1-08:52:46 homer-007;  |
| kind=pt_mm backbone=qwen3.5-4b init=pt_text_5M_spread samples=160000 bs=8 accum=8 vision_lora=merger max_pixels=451584 rate=8 | 194578 | COMPLETED | 29.0 | closed | arm S (transcription share) closed at gate 1, owner ruling 2026-12-03 17:56 (REQ |
| pt_stage2.sbatch | 194579 | COMPLETED | 30.1 | closed | arm W (window targets) FAILS its gate 1 -> closed. Bottom-window content gain W  |
| pt_stage2.sbatch | 194580 | COMPLETED | 38.5 | best | arm P (fp32 trainable weights in stage 2, lr 3e-5, seed 43): gate 1 one set of t |
| preflight_cpu.sbatch | 194766 | COMPLETED | 0.0 | closed | pre-arm proof finetune half PASSED: COMPLETED 0:0 9:16 homer-020 on git 6a59c04  |
| l_labels.sbatch | 194767 | COMPLETED | 0.1 | closed | plumbing OK: arm L label smoke, first 300 rows per set, COMPLETED 0:0 3:14 homer |
| kind=eval_mm mode=pisco ckpt=R_s42_rerun data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 | 194768 | COMPLETED | 0.5 | closed | R re-run check PASSED: R s42 (ft_mm_4b_184778) on mm_docqa_1500_1m PX 1003520 wi |
| kind=recall passes=ref_heldout:ref:slotcheck_dense100_heldout px=1003520 | 194769 | COMPLETED | 2.0 | closed | health OK: gate-1 references (uncompressed Qwen3.5-4B transcription), COMPLETED  |
| kind=l_labels limit=full judge=Qwen3-8B prompt=rubric L_KEEP_GOLD_REFUSAL=1 | 194777 | COMPLETED | 0.4 | closed | health OK: arm L labels full, COMPLETED 0:0 24:26 homer-018, MaxRSS 17.3 GiB; ju |
| long100.sbatch | 194778 | COMPLETED | 0.0 | closed | plumbing OK (decides nothing): long-page set smoke COMPLETED 0:0 0:56 homer-011, |
| long100.sbatch | 194779 | COMPLETED | 0.0 | closed | health OK: arm W long-page set built, COMPLETED 0:0 2:29 homer-011: 100 untraine |
| … 32 more | | | | | |

## Findings (from verdicts, not prose)
- arm L s43 finetune: gate 2 read with s42, NO PASS, closed, no repeat (owner ruling 2026-12-03 17:56, option A). Documents L - R s43 +2.4 pt [+0.3, +4.5] p .029, n 1,500 paired; s42 +0.9 [-1.2, +2.9] p .45. See 194795 (job 194796, closed)
- arm L (cleaned finetune labels) gate 2: NO PASS, closed, no repeat — owner ruling 2026-12-03 17:56 (REQUEST, 'yes' to BLOCKED.md question 2, option A). Judge accuracy L - R, n 1,500 paired per set: documents s42 +0.9 pt [-1.2, +2.9] p .45 (194802), s43 +2.4 [+0.3, +4.5] p .029 (194803); bar +3 with CI above 0 at both seeds missed; not PROMISING (s42 misses p < .05; its repeat = the s43 pair, already read). Guards held (photos +0.9 / +0.6, text +0.7 / +1.2). 20,782 rows / 324 steps vs R 28,000 / 437 (job 194795, closed)
- arm S (transcription share) closed at gate 1, owner ruling 2026-12-03 17:56 (REQUEST, 'yes' to BLOCKED.md question 2, option A): fails both pass sets (held-out dense +2.3 pt [-2.5, +6.9], n 100; eval pages +1.6 [-0.6, +3.7], n 360, inside the 1.9 seed floor; jobs 194826 / 194828); no S finetune. Stage-2 health: 2,499/2,499 steps = 160,000 rows, no NaN, last-10 loss .795 = -11.7 % of the law's .90 (outside the 10 % band on the LOW side); owner accepted it as explained by S's 2.25x image-AE share (a lower-loss task); no relaunch (job 194578, closed)
- provisional (one finetune seed): arm P gate 2 PASS. Health OK: COMPLETED 0:0 10:47:58 homer-009, 437/437 steps = 28,000 rows = 1 epoch, no NaN, config check 3 differences 0 unexpected, last-10 loss .392 (K-ft .420), MaxRSS 22.0 GiB. P-ft - K-ft judge accuracy, n 1,500 paired Q each: documents +3.3 pt [+1.2, +5.3] McNemar 156/107 p .003 (bar +3, CI above floor .6: met); photos +2.2 [+0.5, +3.9] p .017; text -0.5 [-2.2, +1.1] p .59 (guards held). Evals 194990/194991/195047 (job 194989, best)
- arm P (fp32 trainable weights in stage 2, lr 3e-5, seed 43): gate 1 one set of two (held-out dense +8.6 pt, eval pages +1.5 inside floor); gate 2 PASS at finetune seed 42 via 194989 (documents +3.3 pt [+1.2, +5.3] p .003, guards held). Stage-2 health: 2,499/2,499 steps = 160,000 rows, last-10 loss .840. provisional until the seed-43 repeat (job 194580, best)

## What went wrong
- The campaign idled 114.6 h of its 198.0 h window (57%) — with work outstanding, that is the main operational fact.
- Alert raised: expmon daemon not running (the tick resubmits it; if this pe|2026-11-27.
- 1 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 193554.

## Left, and what it costs
- 8 arm(s) without a verdict; at the median arm cost of 0.5 GPU-h that is ~3.7 GPU-h
- window: until 2027-02-23

## Artifacts
- /beegfs/scratch/user/hdejean/pisco/expQ/194989
- /beegfs/scratch/user/hdejean/pisco/expQ/194580
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild (STATE.md)
- ledger: 96 entries of this campaign — expmon ledger (linked, never pasted)
