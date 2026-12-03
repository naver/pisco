# Campaign report — rebuild (2026-12-03 09:33)
Successor of campaign 'slotcheck' (report `campaign_slotcheck/REPORT.md`, brief `campaign_slotcheck/SUCCESSOR.md`, findings `docs/slot_checks.md`). **Question (owner, 2026-11-25 18:40 / 18:54 / ~19:25, hand-offs 4c0b26 + d30825):** rebuild stage 2 so the image slots keep the page's words. Owner's words: "A — a new campaign, stage 2 with a larger
window 2026-11-25 → 2026-12-03 (until 2027-02-23) · 362 ticks · 22 wakes (0 rc≠0) · 199.4 GPU-h over 44 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 114.6 h of its 180.5 h window (63%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- health OK (plumbing, decides nothing): P-ft smoke (ft.sbatch P 42 20) COMPLETED 0:0 35:33 homer-013; config check 4 differences (start model, torch_dtype bf16, frozen_base_dtype null, max_steps), 0 unexpected; P state loaded (connector all keys matched); 20 steps = 1,280 rows; ~88-90 s/step (K smoke ~89); MaxRSS 20.7 GiB (K 21.0). Loss .515 (step 10) -> .519 (step 20): FLAT, not falling; same rows as K's smoke (seed 42) gave .605 -> .560, so P is lower on both windows (-.090 / -.042); grad norm .62 -> .40, no NaN; eval loss .428 (K smoke .475). Flat read as the smoke's lr decay (1.2e-5 -> 1.1e-6 over 20 steps) on a model already lower, not a fault; the full run 194989 confirms: step 10 loss .575 vs K-ft full .660 on the same rows and lr — job 194988, closed
- health OK: gate-1 recall, eval gold pages of mm_docqa_1500_1m (120 per source), 5 passes (K S W P R2) on homer-013, COMPLETED 0:0 7:17:20, 360 / 360 pages each, stride 8. Recall: K .683, S .698, W .676, P .697, R2 .664. vs K: S +1.6 [-0.6, +3.7] p .12; W -0.6 [-2.7, +1.3]; P +1.5 [-1.0, +3.9] p .038. Eval-page seed floor |K - R2| = 1.9 pt [-0.3, +4.0] p .14 (infovqa +5.5 [+1.5, +9.5], mpdocvqa +1.1, slidevqa -0.9): S and P are INSIDE the floor on eval pages; P's gate-1 status unchanged (one set of two) — job 194828, closed
- health OK: K-ft s42 text text_mrqa_ood_1500 CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .722 vs R s42 .718: K-ft - R +0.4 pt [-1.2, +2.1], McNemar 80 / 74 p .69 (n 1,500 paired) = finetune floor .4 pt on text — job 194928, closed
- health OK: K-ft s42 photos mm_naturalqa_1500, 1,500 rows, judge on all, 0 unparseable; judge .662 vs R s42 .677: K-ft - R -1.5 pt [-3.3, +0.3], McNemar 78 / 100 p .12 (n 1,500 paired) = finetune floor 1.5 pt on photos (vizwiz -4.0 pt) — job 194927, closed
- health OK: K-ft s42 documents mm_docqa_1500_1m PX 1003520, 1,500 rows, judge on all, 0 unparseable, no exceeds error, mems 646,042; judge .616 vs R s42 .610: K-ft - R +0.6 pt [-1.5, +2.7], McNemar 144 / 135 p .63 (n 1,500 paired) = finetune floor .6 pt on documents — job 194882, closed
- health OK: gate-1 recall, slotcheck_dense100, 5 passes (K S W P fresh R2) on homer-013 COMPLETED 0:0 3:26:21, 100 / 100 pages each. Recall: K .732, S .712, W .691, P .791, R2 fresh .715. vs K: S -1.9 [-6.0, +2.2] p .11; W -4.0 [-7.4, -0.5] p .13; P +5.9 [+2.9, +8.8] p 3e-10; seed floor |K - R2| 1.7 pt; R2 read-to-read (fresh - 193565) 0.0, 100 / 100 pages equal — job 194827, closed
- … 34 more

**Open, and running**
- ft.sbatch — job 194989 COMPLETED, no verdict
- PX=1003520 — job 194990 COMPLETED, no verdict
- kind=eval_mm mode=pisco ckpt=ft_P_s42 data=mm_naturalqa_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 — job 194991 COMPLETED, no verdict
- kind=eval_mm mode=pisco ckpt=ft_P_s42 data=text_mrqa_ood_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 CML=4096 PX=1003520 — job 195047 COMPLETED, no verdict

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
| kind=pt_mm backbone=qwen3.5-4b init=pt_text_5M_spread samples=160000 bs=8 accum=8 vision_lora=merger max_pixels=451584 rate=8 | 194578 | COMPLETED | 29.0 | closed | arm S (transcription share) FAILS gate 1 on both page sets -> closed, no finetun |
| pt_stage2.sbatch | 194579 | COMPLETED | 30.1 | closed | arm W (window targets) FAILS its gate 1 -> closed. Bottom-window content gain W  |
| pt_stage2.sbatch | 194580 | COMPLETED | 38.5 | closed | health OK: arm P stage 2 (fp32 trainable weights, seed 43) COMPLETED 0:0 1-14:29 |
| preflight_cpu.sbatch | 194766 | COMPLETED | 0.0 | closed | pre-arm proof finetune half PASSED: COMPLETED 0:0 9:16 homer-020 on git 6a59c04  |
| l_labels.sbatch | 194767 | COMPLETED | 0.1 | closed | plumbing OK: arm L label smoke, first 300 rows per set, COMPLETED 0:0 3:14 homer |
| kind=eval_mm mode=pisco ckpt=R_s42_rerun data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 | 194768 | COMPLETED | 0.5 | closed | R re-run check PASSED: R s42 (ft_mm_4b_184778) on mm_docqa_1500_1m PX 1003520 wi |
| kind=recall passes=ref_heldout:ref:slotcheck_dense100_heldout px=1003520 | 194769 | COMPLETED | 2.0 | closed | health OK: gate-1 references (uncompressed Qwen3.5-4B transcription), COMPLETED  |
| kind=l_labels limit=full judge=Qwen3-8B prompt=rubric L_KEEP_GOLD_REFUSAL=1 | 194777 | COMPLETED | 0.4 | closed | health OK: arm L labels full, COMPLETED 0:0 24:26 homer-018, MaxRSS 17.3 GiB; ju |
| long100.sbatch | 194778 | COMPLETED | 0.0 | closed | plumbing OK (decides nothing): long-page set smoke COMPLETED 0:0 0:56 homer-011, |
| long100.sbatch | 194779 | COMPLETED | 0.0 | closed | health OK: arm W long-page set built, COMPLETED 0:0 2:29 homer-011: 100 untraine |
| … 24 more | | | | | |

## Findings (from verdicts, not prose)
- health OK (plumbing, decides nothing): P-ft smoke (ft.sbatch P 42 20) COMPLETED 0:0 35:33 homer-013; config check 4 differences (start model, torch_dtype bf16, frozen_base_dtype null, max_steps), 0 unexpected; P state loaded (connector all keys matched); 20 steps = 1,280 rows; ~88-90 s/step (K smoke ~89); MaxRSS 20.7 GiB (K 21.0). Loss .515 (step 10) -> .519 (step 20): FLAT, not falling; same rows as K's smoke (seed 42) gave .605 -> .560, so P is lower on both windows (-.090 / -.042); grad norm .62 -> .40, no NaN; eval loss .428 (K smoke .475). Flat read as the smoke's lr decay (1.2e-5 -> 1.1e-6 over 20 steps) on a model already lower, not a fault; the full run 194989 confirms: step 10 loss .575 vs K-ft full .660 on the same rows and lr (job 194988, closed)
- health OK: gate-1 recall, eval gold pages of mm_docqa_1500_1m (120 per source), 5 passes (K S W P R2) on homer-013, COMPLETED 0:0 7:17:20, 360 / 360 pages each, stride 8. Recall: K .683, S .698, W .676, P .697, R2 .664. vs K: S +1.6 [-0.6, +3.7] p .12; W -0.6 [-2.7, +1.3]; P +1.5 [-1.0, +3.9] p .038. Eval-page seed floor |K - R2| = 1.9 pt [-0.3, +4.0] p .14 (infovqa +5.5 [+1.5, +9.5], mpdocvqa +1.1, slidevqa -0.9): S and P are INSIDE the floor on eval pages; P's gate-1 status unchanged (one set of two) (job 194828, closed)
- health OK: K-ft s42 text text_mrqa_ood_1500 CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .722 vs R s42 .718: K-ft - R +0.4 pt [-1.2, +2.1], McNemar 80 / 74 p .69 (n 1,500 paired) = finetune floor .4 pt on text (job 194928, closed)
- health OK: K-ft s42 photos mm_naturalqa_1500, 1,500 rows, judge on all, 0 unparseable; judge .662 vs R s42 .677: K-ft - R -1.5 pt [-3.3, +0.3], McNemar 78 / 100 p .12 (n 1,500 paired) = finetune floor 1.5 pt on photos (vizwiz -4.0 pt) (job 194927, closed)
- health OK: K-ft s42 documents mm_docqa_1500_1m PX 1003520, 1,500 rows, judge on all, 0 unparseable, no exceeds error, mems 646,042; judge .616 vs R s42 .610: K-ft - R +0.6 pt [-1.5, +2.7], McNemar 144 / 135 p .63 (n 1,500 paired) = finetune floor .6 pt on documents (job 194882, closed)

## What went wrong
- The campaign idled 114.6 h of its 180.5 h window (63%) — with work outstanding, that is the main operational fact.
- Alert raised: expmon daemon not running (the tick resubmits it; if this pe|2026-11-27.
- 1 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 193554.

## Left, and what it costs
- 4 arm(s) without a verdict; at the median arm cost of 0.5 GPU-h that is ~1.8 GPU-h
- window: until 2027-02-23

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild (STATE.md)
- ledger: 76 entries of this campaign — expmon ledger (linked, never pasted)
