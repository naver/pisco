# Campaign report — rebuild (2026-12-02 15:05)
Successor of campaign 'slotcheck' (report `campaign_slotcheck/REPORT.md`, brief `campaign_slotcheck/SUCCESSOR.md`, findings `docs/slot_checks.md`). **Question (owner, 2026-11-25 18:40 / 18:54 / ~19:25, hand-offs 4c0b26 + d30825):** rebuild stage 2 so the image slots keep the page's words. Owner's words: "A — a new campaign, stage 2 with a larger
window 2026-11-25 → 2026-12-02 (until 2027-02-23) · 325 ticks · 18 wakes (0 rc≠0) · 186.1 GPU-h over 39 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 114.6 h of its 162.0 h window (70%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- health OK: K-ft smoke (ft.sbatch K 42 20) COMPLETED 0:0 35:42 homer-007; config check 2 differences (start model, max_steps), 0 unexpected; loss .605 (step 10) -> .560 (step 20), 1,280 rows; ~89 s/step; MaxRSS 21.0 GiB. Plumbing only: decides nothing. Full K-ft 194800 started afterok, its config check 1 difference (start model), 0 unexpected — job 194797, closed
- health OK: L s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .736 vs R s43 .724: L - R +1.2 pt [-0.5, +3.0], p .20 (guard held) — job 194881, closed
- health OK: L s42 text text_mrqa_ood_1500 CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .725 vs R s42 .718: L - R +0.7 pt [-1.1, +2.3], p .50 (guard held) — job 194880, closed
- health OK: L s43 photos, 1,500 rows, judge on all, 0 unparseable; judge .691 vs R s43 .685: L - R +0.6 pt [-1.1, +2.4], p .55 (guard held) — job 194879, closed
- health OK: L s42 photos mm_naturalqa_1500, 1,500 rows, judge on all, 0 unparseable; judge .685 vs R s42 .677: L - R +0.9 pt [-0.8, +2.6], p .36 (guard held) — job 194829, closed
- health OK: L s43 documents, 1,500 rows, judge on all, 0 unparseable; judge .639 vs R s43 .615: L - R +2.4 pt [+0.3, +4.5], McNemar 146 / 110 p .029 (n 1,500 paired). Arm L verdict after the K-ft floor — job 194803, closed
- … 24 more

**Open, and running**
- recall.sbatch — job 194828 RUNNING 6:30:42
- pt_stage2.sbatch — job 194580 COMPLETED, no verdict
- ft.sbatch — job 194800 COMPLETED, no verdict
- cued_recall.sbatch — job 194801 COMPLETED, no verdict
- recall.sbatch — job 194826 COMPLETED, no verdict
- recall.sbatch — job 194827 COMPLETED, no verdict
- … 3 more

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
| kind=pt_mm backbone=qwen3.5-4b init=pt_text_5M_spread samples=160000 bs=8 accum=8 vision_lora=merger max_pixels=451584 rate=8 | 194578 | COMPLETED | 29.0 | closed | health OK: arm S stage 2 (transcription share, seed 43) COMPLETED 0:0 1-04:59:17 |
| pt_stage2.sbatch | 194579 | COMPLETED | 30.1 | closed | health OK: arm W stage 2 (window targets, seed 43) COMPLETED 0:0 1-06:05:15 home |
| pt_stage2.sbatch | 194580 | COMPLETED | 38.5 | - | probe @144000 loss_last10=0.830 ckpt_step=2250 note_prev_probe_step_mislabelled= |
| preflight_cpu.sbatch | 194766 | COMPLETED | 0.0 | closed | pre-arm proof finetune half PASSED: COMPLETED 0:0 9:16 homer-020 on git 6a59c04  |
| l_labels.sbatch | 194767 | COMPLETED | 0.1 | closed | plumbing OK: arm L label smoke, first 300 rows per set, COMPLETED 0:0 3:14 homer |
| kind=eval_mm mode=pisco ckpt=R_s42_rerun data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 | 194768 | COMPLETED | 0.5 | closed | R re-run check PASSED: R s42 (ft_mm_4b_184778) on mm_docqa_1500_1m PX 1003520 wi |
| kind=recall passes=ref_heldout:ref:slotcheck_dense100_heldout px=1003520 | 194769 | COMPLETED | 2.0 | closed | health OK: gate-1 references (uncompressed Qwen3.5-4B transcription), COMPLETED  |
| kind=l_labels limit=full judge=Qwen3-8B prompt=rubric L_KEEP_GOLD_REFUSAL=1 | 194777 | COMPLETED | 0.4 | closed | health OK: arm L labels full, COMPLETED 0:0 24:26 homer-018, MaxRSS 17.3 GiB; ju |
| long100.sbatch | 194778 | COMPLETED | 0.0 | closed | plumbing OK (decides nothing): long-page set smoke COMPLETED 0:0 0:56 homer-011, |
| long100.sbatch | 194779 | COMPLETED | 0.0 | closed | health OK: arm W long-page set built, COMPLETED 0:0 2:29 homer-011: 100 untraine |
| … 19 more | | | | | |

## Findings (from verdicts, not prose)
- health OK: K-ft smoke (ft.sbatch K 42 20) COMPLETED 0:0 35:42 homer-007; config check 2 differences (start model, max_steps), 0 unexpected; loss .605 (step 10) -> .560 (step 20), 1,280 rows; ~89 s/step; MaxRSS 21.0 GiB. Plumbing only: decides nothing. Full K-ft 194800 started afterok, its config check 1 difference (start model), 0 unexpected (job 194797, closed)
- health OK: L s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .736 vs R s43 .724: L - R +1.2 pt [-0.5, +3.0], p .20 (guard held) (job 194881, closed)
- health OK: L s42 text text_mrqa_ood_1500 CML 4096, 1,500 rows, judge on all, 0 unparseable; judge .725 vs R s42 .718: L - R +0.7 pt [-1.1, +2.3], p .50 (guard held) (job 194880, closed)
- health OK: L s43 photos, 1,500 rows, judge on all, 0 unparseable; judge .691 vs R s43 .685: L - R +0.6 pt [-1.1, +2.4], p .55 (guard held) (job 194879, closed)
- health OK: L s42 photos mm_naturalqa_1500, 1,500 rows, judge on all, 0 unparseable; judge .685 vs R s42 .677: L - R +0.9 pt [-0.8, +2.6], p .36 (guard held) (job 194829, closed)

## What went wrong
- The campaign idled 114.6 h of its 162.0 h window (70%) — with work outstanding, that is the main operational fact.
- Alert raised: expmon daemon not running (the tick resubmits it; if this pe|2026-11-27.
- 1 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 193554.

## Left, and what it costs
- 9 arm(s) without a verdict; at the median arm cost of 0.5 GPU-h that is ~4.1 GPU-h
- window: until 2027-02-23

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild (STATE.md)
- ledger: 57 entries of this campaign — expmon ledger (linked, never pasted)
