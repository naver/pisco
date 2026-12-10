# Campaign report — qcomp (2026-12-10 18:50)
Successor of campaign 'rebuild' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm. **Question (owner, 2026-12-09, `campaign_qcomp/QUESTION.md`):** does query-dependent compression (OSCAR style — the question is fed to the compressor too, so a page's `<MEM>` slots are written for that question) make the slots better
window 2026-12-09 → 2026-12-10 (until 2027-03-09) · 49 ticks · 14 wakes (5 rc≠0) · 29.1 GPU-h over 16 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 8.0 h of its 24.0 h window (33%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- GATE 2 PASS on documents, s43 (owner: not the direction, not adopted): arm Q with the question .702 vs control at cap 512 .646 (longread 195854 set 1, same md5s) = +5.6 pt [+3.5, +7.7], 168 / 84, McNemar p 1e-7, n 1,500 paired; seed floor 0.4 pt; known positive uncompressed .824 - control = +17.8 pt (holds). Same model WITHOUT the question: .623 = -2.3 pt [-4.3, -0.3] p .030 vs control. Slots +2.5%. Photos +2.7 / text +2.7 printed, NOT PAIRED, decide nothing. Size does not replicate across seeds (+12.0 vs +5.6, CIs do not overlap) — job 195794, closed
- GATE 2 PASS on documents, s42 (owner: not the direction, not adopted): arm Q with the question .770 vs control at cap 512 .650 (longread 195853 set 1, same md5s) = +12.0 pt [+9.8, +14.2], 240 / 60, McNemar p 1e-26, n 1,500 paired; seed floor 0.4 pt; known positive uncompressed .824 - control = +17.4 pt (>= 10, holds). Same model read WITHOUT the question: .619 = -3.1 pt [-5.2, -0.9] p .006 vs control. Slots +2.5%. Photos +3.2 / text +4.9 printed, NOT PAIRED (control sets ran on edited eval code), decide nothing. scripts/qcomp/gate2_read.py 3c625811 -> expQ/qcomp/gate2.json — job 195793, closed
- cap-32 count (provisional, decides nothing): health_q.sbatch e12e9adf CAP=32 on 18 files, COMPLETED 0:0 3 s homer-020. Control finetunes' recorded cap-32 files, answers with >= 30 tokens: documents 20 / 17 of 1,500 (1.3% / 1.1%), photos 109 / 108 (7.3% / 7.2%), text 43 / 39 (2.9% / 2.6%). Only those rows can change at the 512 cap: worst case documents QD - control +10.8 pt [+8.7,+12.9] s42, +4.5 [+2.5,+6.5] s43; text +2.2 / +0.1; photos -3.9 / -4.4 (cannot be settled without the real control read) — job 195809, closed
- health cell PASS (s43 eval dir): 6 files, 0 unparseable, at the 512 cap 0-2 / 1,500 (photos 2 = 0.13%), same slot totals as s42; COMPLETED 0:0 2 s homer-020 — job 195798, closed
- health cell PASS (s42 eval dir): 6 files, 0 unparseable, at the 512 cap 0 on every file, slots docs 662,293 (QD) / 646,042 (no question), text 83,114 / 80,003, mixed 335,036; COMPLETED 0:0 2 s homer-020 — job 195797, closed
- health OK: arm Q finetune s43, 437/437 steps = 28,000 rows (1 epoch), COMPLETED 0:0 10:55:10 homer-018, no NaN, config check 5 diffs 0 unexpected, query-dependent collator line once; last-10 loss .353 vs control .400 (195192); final held-out loss .348 vs .338. Gate 2 waits on the control's cap-512 reads (campaign longread) — job 195783, closed
- … 10 more

**Open, and running**
- (none)

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| kind=probe arm=G0 n_per_set=20 px=1003520 rate=8 model=rebuild_P sets=docpages_ft,natural_ft,text_mrqa_ood,mm_docqa_1500_1m | 195754 | COMPLETED | 0.1 | closed | G0 feasibility PASS (exit 0, COMPLETED 0:0 4:44 homer-010, A100): query-dependen |
| kind=ft_mm init=P samples=28000 bs=1 accum=64 topk=4 max_pixels=451584 ft_data=mm_ft_natural_8k_teacher:8000 | 195755 | COMPLETED | 0.6 | closed | gate 1 PASS (plumbing, decides nothing): COMPLETED 0:0 35:03 homer-010, 20 steps |
| kind=bench arm=X n_per_set=30 px=1003520 rate=8 model=ft_P_s42 sets=mm_docqa_1500_1m,mm_naturalqa_1500,text_mrqa_ood_1500 | 195756 | COMPLETED | 0.1 | closed | arm X cost (decides nothing), COMPLETED 0:0 7:42 homer-010 A100, 30 questions pe |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s42 data=slotcheck_docqa_imgtext_500 limit=all image_rate=ckpt topk=8 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 CML=2048 MNT=512 PX=1003520 TOPK=8 | 195763 | COMPLETED | 0.3 | closed | health OK: mixed-guard control P-ft s42, 500 / 500 rows judged, 0 unparseable, 0 |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=slotcheck_docqa_imgtext_500 limit=all image_rate=ckpt topk=8 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 CML=2048 MNT=512 PX=1003520 TOPK=8 | 195764 | CANCELLED | 0.9 | closed | node fault homer-012: CUDA Error 802 at torch init, CPU fallback (0 MiB GPU afte |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_qd_s42_smoke20 data=text_mrqa_ood_1500 limit=20 image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195765 | COMPLETED | 0.3 | closed | eval launcher smoke PASS: COMPLETED 0:0 19:17 homer-010; 6 / 6 sets rc 0, 20 row |
| kind=ft_mm init=P samples=28000 bs=1 accum=64 topk=4 max_pixels=451584 ft_data=mm_ft_natural_8k_teacher:8000 | 195782 | COMPLETED | 10.9 | closed | health OK: arm Q finetune s42, 437/437 steps = 28,000 rows (1 epoch), COMPLETED  |
| kind=ft_mm init=P samples=28000 bs=1 accum=64 topk=4 max_pixels=451584 ft_data=mm_ft_natural_8k_teacher:8000 | 195783 | COMPLETED | 10.9 | closed | health OK: arm Q finetune s43, 437/437 steps = 28,000 rows (1 epoch), COMPLETED  |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=slotcheck_docqa_imgtext_500 limit=all image_rate=ckpt topk=8 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 CML=2048 MNT=512 PX=1003520 TOPK=8 | 195784 | COMPLETED | 0.3 | closed | health OK: mixed-guard control P-ft s43 (relaunch 1 of 2 of node-fault 195764),  |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_qd_s42 data=text_mrqa_ood_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195793 | COMPLETED | 2.0 | closed | GATE 2 PASS on documents, s42 (owner: not the direction, not adopted): arm Q wit |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_qd_s43 data=text_mrqa_ood_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195794 | COMPLETED | 2.0 | closed | GATE 2 PASS on documents, s43 (owner: not the direction, not adopted): arm Q wit |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_qd_s42_step100 data=text_mrqa_ood_1500 limit=300 image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195795 | COMPLETED | 0.8 | closed | health OK: step-100 preview of arm Q s42 (6,400 rows = 0.23 epoch), 6/6 sets rc  |
| kind=health arm=Q files=8 cap=512 | 195796 | COMPLETED | 0.0 | closed | wrapper smoke PASS: scripts/qcomp/health_q.sbatch 364c9747 ran scripts/longdoc/c |
| kind=health arm=Q files=6 cap=512 | 195797 | COMPLETED | 0.0 | closed | health cell PASS (s42 eval dir): 6 files, 0 unparseable, at the 512 cap 0 on eve |
| kind=health arm=Q files=6 cap=512 | 195798 | COMPLETED | 0.0 | closed | health cell PASS (s43 eval dir): 6 files, 0 unparseable, at the 512 cap 0-2 / 1, |
| kind=health arm=Q files=18 cap=32 CAP=32 | 195809 | COMPLETED | 0.0 | closed | cap-32 count (provisional, decides nothing): health_q.sbatch e12e9adf CAP=32 on  |

## Findings (from verdicts, not prose)
- GATE 2 PASS on documents, s43 (owner: not the direction, not adopted): arm Q with the question .702 vs control at cap 512 .646 (longread 195854 set 1, same md5s) = +5.6 pt [+3.5, +7.7], 168 / 84, McNemar p 1e-7, n 1,500 paired; seed floor 0.4 pt; known positive uncompressed .824 - control = +17.8 pt (holds). Same model WITHOUT the question: .623 = -2.3 pt [-4.3, -0.3] p .030 vs control. Slots +2.5%. Photos +2.7 / text +2.7 printed, NOT PAIRED, decide nothing. Size does not replicate across seeds (+12.0 vs +5.6, CIs do not overlap) (job 195794, closed)
- GATE 2 PASS on documents, s42 (owner: not the direction, not adopted): arm Q with the question .770 vs control at cap 512 .650 (longread 195853 set 1, same md5s) = +12.0 pt [+9.8, +14.2], 240 / 60, McNemar p 1e-26, n 1,500 paired; seed floor 0.4 pt; known positive uncompressed .824 - control = +17.4 pt (>= 10, holds). Same model read WITHOUT the question: .619 = -3.1 pt [-5.2, -0.9] p .006 vs control. Slots +2.5%. Photos +3.2 / text +4.9 printed, NOT PAIRED (control sets ran on edited eval code), decide nothing. scripts/qcomp/gate2_read.py 3c625811 -> expQ/qcomp/gate2.json (job 195793, closed)
- cap-32 count (provisional, decides nothing): health_q.sbatch e12e9adf CAP=32 on 18 files, COMPLETED 0:0 3 s homer-020. Control finetunes' recorded cap-32 files, answers with >= 30 tokens: documents 20 / 17 of 1,500 (1.3% / 1.1%), photos 109 / 108 (7.3% / 7.2%), text 43 / 39 (2.9% / 2.6%). Only those rows can change at the 512 cap: worst case documents QD - control +10.8 pt [+8.7,+12.9] s42, +4.5 [+2.5,+6.5] s43; text +2.2 / +0.1; photos -3.9 / -4.4 (cannot be settled without the real control read) (job 195809, closed)
- health cell PASS (s43 eval dir): 6 files, 0 unparseable, at the 512 cap 0-2 / 1,500 (photos 2 = 0.13%), same slot totals as s42; COMPLETED 0:0 2 s homer-020 (job 195798, closed)
- health cell PASS (s42 eval dir): 6 files, 0 unparseable, at the 512 cap 0 on every file, slots docs 662,293 (QD) / 646,042 (no question), text 83,114 / 80,003, mixed 335,036; COMPLETED 0:0 2 s homer-020 (job 195797, closed)

## What went wrong
- The campaign idled 8.0 h of its 24.0 h window (33%) — with work outstanding, that is the main operational fact.
- 5 of 14 LLM wakes returned rc≠0.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-09.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-10.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-03-09

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_qcomp (STATE.md)
- ledger: 32 entries of this campaign — expmon ledger (linked, never pasted)
