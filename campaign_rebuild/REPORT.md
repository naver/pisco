# Campaign report — rebuild (2026-12-04 17:08)
Successor of campaign 'slotcheck' (report `campaign_slotcheck/REPORT.md`, brief `campaign_slotcheck/SUCCESSOR.md`, findings `docs/slot_checks.md`). **Question (owner, 2026-11-25 18:40 / 18:54 / ~19:25, hand-offs 4c0b26 + d30825):** rebuild stage 2 so the image slots keep the page's words. Owner's words: "A — a new campaign, stage 2 with a larger
window 2026-11-25 → 2026-12-04 (until 2027-02-23) · 425 ticks · 29 wakes (0 rc≠0) · 223.5 GPU-h over 52 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 114.6 h of its 212.0 h window (54%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- P-ft s42, FINAL (owner checkpoint (4), option A, 2026-12-04 16:38): gate-2 pass at seed 42 (documents +3.3 pt [+1.2, +5.3] p .003, 194990); its seed-43 repeat 195192 under the bar (+2.1 pt [+0.1, +4.2] p .049, 195194); arm P = consistent with a gain of about 2-3 pt, not confirmed at the bar; candidate hand-off to the pisco chats — job 194989, best
- arm P (fp32 trainable weights, stage 2), FINAL by owner checkpoint (4), REQUEST 2026-12-04 16:38 'yes' to option A: consistent with a gain of about 2-3 pt on documents and photos, not confirmed at the bar. Documents P-ft - K-ft +3.3 pt [+1.2, +5.3] p .003 at s42 (194990, pass) and +2.1 pt [+0.1, +4.2] p .049 at s43 (195194, under the +3 bar); photos +2.2 / +2.7 (but vs the recorded finetune R only +0.7 / -0.6: K-ft's own photo drop of -1.5 / -3.3 makes most of it); text -0.5 / +0.5; n 1,500 paired each; gate 1 held-out dense recall +8.6 pt [+4.9, +12.7] (n 100, 194826). Not adopted by the campaign; handed to the pisco chats as a candidate for the next stage-2 recipe, flagged under the bar at the repeat — job 194580, best
- health OK: K-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 17:24 homer-010; .714 vs R s43 .724 (expQ/freeze/ref_s43): -1.0 pt [-2.7, +0.7] p .27 — job 195299, closed
- health OK: K-ft s43 photos, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 19:09 homer-010; .652 vs R s43 .685: -3.3 pt [-5.1, -1.4] p .001 (s43 finetune floor 3.3 pt; s42 was -1.5) — job 195298, closed
- health OK: P-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 16:35 homer-012; .719 vs K-ft s43 .714: +0.5 pt [-1.3, +2.2] p .65 (guard held) — job 195297, closed
- health OK: P-ft s43 photos, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 18:48 homer-012; .679 vs K-ft s43 .652: +2.7 pt [+0.9, +4.4] p .003 (guard held) — job 195296, closed
- … 46 more

**Open, and running**
- (none)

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
| pt_stage2.sbatch | 194580 | COMPLETED | 38.5 | best | arm P (fp32 trainable weights, stage 2), FINAL by owner checkpoint (4), REQUEST  |
| preflight_cpu.sbatch | 194766 | COMPLETED | 0.0 | closed | pre-arm proof finetune half PASSED: COMPLETED 0:0 9:16 homer-020 on git 6a59c04  |
| l_labels.sbatch | 194767 | COMPLETED | 0.1 | closed | plumbing OK: arm L label smoke, first 300 rows per set, COMPLETED 0:0 3:14 homer |
| kind=eval_mm mode=pisco ckpt=R_s42_rerun data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 | 194768 | COMPLETED | 0.5 | closed | R re-run check PASSED: R s42 (ft_mm_4b_184778) on mm_docqa_1500_1m PX 1003520 wi |
| kind=recall passes=ref_heldout:ref:slotcheck_dense100_heldout px=1003520 | 194769 | COMPLETED | 2.0 | closed | health OK: gate-1 references (uncompressed Qwen3.5-4B transcription), COMPLETED  |
| kind=l_labels limit=full judge=Qwen3-8B prompt=rubric L_KEEP_GOLD_REFUSAL=1 | 194777 | COMPLETED | 0.4 | closed | health OK: arm L labels full, COMPLETED 0:0 24:26 homer-018, MaxRSS 17.3 GiB; ju |
| long100.sbatch | 194778 | COMPLETED | 0.0 | closed | plumbing OK (decides nothing): long-page set smoke COMPLETED 0:0 0:56 homer-011, |
| long100.sbatch | 194779 | COMPLETED | 0.0 | closed | health OK: arm W long-page set built, COMPLETED 0:0 2:29 homer-011: 100 untraine |
| … 32 more | | | | | |

## Findings (from verdicts, not prose)
- P-ft s42, FINAL (owner checkpoint (4), option A, 2026-12-04 16:38): gate-2 pass at seed 42 (documents +3.3 pt [+1.2, +5.3] p .003, 194990); its seed-43 repeat 195192 under the bar (+2.1 pt [+0.1, +4.2] p .049, 195194); arm P = consistent with a gain of about 2-3 pt, not confirmed at the bar; candidate hand-off to the pisco chats (job 194989, best)
- arm P (fp32 trainable weights, stage 2), FINAL by owner checkpoint (4), REQUEST 2026-12-04 16:38 'yes' to option A: consistent with a gain of about 2-3 pt on documents and photos, not confirmed at the bar. Documents P-ft - K-ft +3.3 pt [+1.2, +5.3] p .003 at s42 (194990, pass) and +2.1 pt [+0.1, +4.2] p .049 at s43 (195194, under the +3 bar); photos +2.2 / +2.7 (but vs the recorded finetune R only +0.7 / -0.6: K-ft's own photo drop of -1.5 / -3.3 makes most of it); text -0.5 / +0.5; n 1,500 paired each; gate 1 held-out dense recall +8.6 pt [+4.9, +12.7] (n 100, 194826). Not adopted by the campaign; handed to the pisco chats as a candidate for the next stage-2 recipe, flagged under the bar at the repeat (job 194580, best)
- health OK: K-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 17:24 homer-010; .714 vs R s43 .724 (expQ/freeze/ref_s43): -1.0 pt [-2.7, +0.7] p .27 (job 195299, closed)
- health OK: K-ft s43 photos, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 19:09 homer-010; .652 vs R s43 .685: -3.3 pt [-5.1, -1.4] p .001 (s43 finetune floor 3.3 pt; s42 was -1.5) (job 195298, closed)
- health OK: P-ft s43 text CML 4096, 1,500 rows, judge on all, 0 unparseable, COMPLETED 0:0 16:35 homer-012; .719 vs K-ft s43 .714: +0.5 pt [-1.3, +2.2] p .65 (guard held) (job 195297, closed)

## What went wrong
- The campaign idled 114.6 h of its 212.0 h window (54%) — with work outstanding, that is the main operational fact.
- Alert raised: expmon daemon not running (the tick resubmits it; if this pe|2026-11-27.
- 1 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 193554.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-02-23

## Artifacts
- /beegfs/scratch/user/hdejean/pisco/expQ/194989
- /beegfs/scratch/user/hdejean/pisco/expQ/194580
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild (STATE.md)
- ledger: 109 entries of this campaign — expmon ledger (linked, never pasted)
