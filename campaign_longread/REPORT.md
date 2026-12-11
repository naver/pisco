# Campaign report — longread (2026-12-11 09:55)
Successor of campaign 'longdoc' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_longdoc/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm. **Question (owner 2026-12-09, QUESTION.md, "both as recommended"), two parts, in this order:** (1) **Answer cap.** The shared eval cuts every answer at 32 tokens, which cuts the uncompressed decoder's sentences (LongDocURL judge .340 at cap 32 → .717 at cap 256, jobs 191634 → 191669). Re-measure the yardstick at cap 512 for the uncompressed decoder and for the models this campaign compares, on the house sets and on the long-document sets it gates on, before any training arm is judged. Old cap-32 numbers stay as recorded; nothing is overwritten.
window 2026-12-09 → 2026-12-11 (until 2027-03-09) · 79 ticks · 13 wakes (5 rc≠0) · 28.8 GPU-h over 26 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 11.4 h of its 39.0 h window (29%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- health PASS (arm C long half, blocking bar): 6 long files n 1,407 each, all judged, 0 unparseable, answers at cap 512: control s42 p10/p40 1.14%/2.91%, control s43 1.14%/2.49%, uncompressed .57%/1.00% (all < 5%, no set moves to cap 1024); mems_used = audit prediction 1,689,350 / 6,757,206 on all 4 compressed files; judge control s42 .505/.419, s43 .514/.444, uncompressed .672/.659; COMPLETED 0:0 homer-019, cell_health 981c0764 — job 195988, closed
- training health PASS (arm T seed 42): 437/437 steps = 28,000 rows = 1 epoch, 0 NaN, exit 0, 16:07 wall on homer-018 (A100); last-10 logged loss (steps 340-430) .399 vs control ft_P_s42 .392; held-out eval_loss .383/.345/.355/.340/.354 at steps 100/200/300/400/437; config check 3 differences, 0 unexpected; trained slot histogram = audit 195788 (3,000 of 20,000 document rows = 15% at >= 1,198 slots, p50 2,395, max 4,843). Gate read by 196288 — job 195856, closed
- health OK (arm C control s43, 5 sets at MNT=512 PX=1003520): documents .646 / photos .679 / text .719 (n 1,500 each, health 195859), 10 pages .514 / 40 pages .444 (n 1,407 each, health 195988); 1 requeue, COMPLETED 0:0 00:40 — job 195854, closed
- health OK (arm C control s42, 5 sets at MNT=512 PX=1003520): documents .650 / photos .686 / text .718 (n 1,500 each, health 195859), 10 pages .505 / 40 pages .419 (n 1,407 each, health 195988); preempted twice, per-set resume, set 5 regenerated 05:24-08:41 homer-010 at md5 09ae66f9/ef3c2b35/02bc8748/2a1cc007; COMPLETED 0:0 — job 195853, closed
- health PASS on the 9 house files at cap 512 (CPU, COMPLETED 0:0 8:03 homer-020, cell_health.py 981c0764 unedited): every file 1,500 rows, 1,500 judged, 0 unparseable; answers at the cap <= 2 / 1,500 (0.13%, bar 5%); slots documents 646,042, photos 79,322, text 80,003 (same for both controls). Judge: control s42 documents .650 / photos .686 / text .718; s43 .646 / .679 / .719; uncompressed .824 / .707 / .807. Wait-for-marker branch exercised (job started before 195855 had judged) — job 195859, closed
- re-run check PASS: uncompressed decoder on longdoc_pages_1500_p10 at cap 512, all 1,407 rows (LIMIT 1407 = same rows, same order) reproduces recorded 192287 on 1,407 / 1,407 predictions (100%, bar >= 99.5%), judge .6724 = .6724, prompt tokens equal on all rows; COMPLETED 0:0 1:19:22 homer-016; md5 eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge 02bc8748, model.py 2a1cc007 (192287 ran eval_mm_4b.sh b3d1cda1, model.py f8ae6efe: outputs identical). Recorded uncompressed long-document files at cap 512 (p10/p20/p40, mixed m10/m20/m40) are pairable — job 195857, closed
- … 13 more

**Open, and running**
- MNT=512 PX=1003520 — job 196288 RUNNING 23:31

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| MNT=512 PX=1003520 | 195757 | FAILED | 0.0 | closed | node fault: FAILED 0:53 (RaisedSignal:53) in 1 s on homer-011 before writing its |
| MNT=512 PX=1003520 | 195758 | FAILED | 0.0 | closed | node fault: FAILED 0:53 (RaisedSignal:53) in 1 s on homer-011 before writing its |
| MNT=512 PX=1003520 | 195759 | FAILED | 0.0 | closed | node fault: FAILED 0:53 (RaisedSignal:53) in 1 s on homer-011 before writing its |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195760 | CANCELLED | 0.4 | closed | node fault homer-012: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195761 | CANCELLED | 0.4 | closed | node fault homer-012: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=eval_mm max_new_tokens=512 mode=base ckpt=base_qwen35_4b data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195762 | CANCELLED | 0.4 | closed | node fault homer-012: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195767 | CANCELLED | 0.0 | closed | node fault homer-013: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195768 | CANCELLED | 0.0 | closed | node fault homer-013: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=eval_mm max_new_tokens=512 mode=base ckpt=base_qwen35_4b data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195769 | CANCELLED | 0.0 | closed | node fault homer-013: CUDA Error 802 (system not yet initialized) at torch init, |
| kind=build_long_rows arm=F tag=smoke_v2 per_size=20 sizes=10,20,40 rows=20000 smoke=2000 keep=4 | 195785 | COMPLETED | 0.0 | closed | smoke build PASS (plumbing, decides nothing): COMPLETED 0:0 on homer-012 (CPU),  |
| kind=audit_long_rows arm=F1 tag=smoke_v2 dml=6144 topk=40 n_long=0 n_same=200 | 195786 | COMPLETED | 0.0 | closed | smoke audit PASS (plumbing, 60 long rows; decides nothing): COMPLETED 0:0 1:13 h |
| kind=build_long_rows arm=F tag=docpages_v1 per_size=1000 sizes=10,20,40 rows=20000 smoke=0 keep=4 | 195787 | COMPLETED | 0.0 | closed | full build PASS (plumbing, decides nothing): COMPLETED 0:0 6:08 homer-012 (CPU), |
| kind=audit_long_rows arm=F1 tag=docpages_v1 dml=6144 topk=40 n_long=0 n_same=200 | 195788 | COMPLETED | 0.0 | closed | F1 audit PASS on ALL 3,000 long rows (law asks 200) + 200 untouched rows: n_mems |
| kind=ft_mm init=P samples=28000 bs=1 accum=64 topk=4 max_pixels=451584 ft_data=mm_ft_natural_8k_teacher:8000 | 195789 | COMPLETED | 0.0 | closed | launcher invariant PASS: ft_long.sbatch 42 cfg (md5 f8f766d0, bash -n OK) resolv |
| kind=ft_mm init=P samples=28000 bs=1 accum=64 topk=4 max_pixels=451584 ft_data=mm_ft_natural_8k_teacher:8000 | 195790 | COMPLETED | 0.9 | closed | F2 GPU smoke PASS (plumbing + wall projection, decides no science): 20 steps x 6 |
| kind=dctl arm=T_ctl | 195791 | FAILED | 0.0 | closed | launch fault (my launcher, not the script): length_effect.py found 0 common ques |
| kind=dctl arm=T_ctl | 195792 | COMPLETED | 0.0 | closed | Delta_drop known-positive control PASS (law: before the first arm-T read): lengt |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s42 data=longdoc_pages_1500_p40 limit=all image_rate=ckpt topk=1000 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195853 | COMPLETED | 3.3 | closed | health OK (arm C control s42, 5 sets at MNT=512 PX=1003520): documents .650 / ph |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=longdoc_pages_1500_p40 limit=all image_rate=ckpt topk=1000 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195854 | COMPLETED | 4.5 | closed | health OK (arm C control s43, 5 sets at MNT=512 PX=1003520): documents .646 / ph |
| kind=eval_mm max_new_tokens=512 mode=base ckpt=base_qwen35_4b data=text_mrqa_ood_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195855 | COMPLETED | 1.0 | closed | health OK (195859): uncompressed decoder, house sets at cap 512, COMPLETED 0:0 5 |
| … 6 more | | | | | |

## Findings (from verdicts, not prose)
- health PASS (arm C long half, blocking bar): 6 long files n 1,407 each, all judged, 0 unparseable, answers at cap 512: control s42 p10/p40 1.14%/2.91%, control s43 1.14%/2.49%, uncompressed .57%/1.00% (all < 5%, no set moves to cap 1024); mems_used = audit prediction 1,689,350 / 6,757,206 on all 4 compressed files; judge control s42 .505/.419, s43 .514/.444, uncompressed .672/.659; COMPLETED 0:0 homer-019, cell_health 981c0764 (job 195988, closed)
- training health PASS (arm T seed 42): 437/437 steps = 28,000 rows = 1 epoch, 0 NaN, exit 0, 16:07 wall on homer-018 (A100); last-10 logged loss (steps 340-430) .399 vs control ft_P_s42 .392; held-out eval_loss .383/.345/.355/.340/.354 at steps 100/200/300/400/437; config check 3 differences, 0 unexpected; trained slot histogram = audit 195788 (3,000 of 20,000 document rows = 15% at >= 1,198 slots, p50 2,395, max 4,843). Gate read by 196288 (job 195856, closed)
- health OK (arm C control s43, 5 sets at MNT=512 PX=1003520): documents .646 / photos .679 / text .719 (n 1,500 each, health 195859), 10 pages .514 / 40 pages .444 (n 1,407 each, health 195988); 1 requeue, COMPLETED 0:0 00:40 (job 195854, closed)
- health OK (arm C control s42, 5 sets at MNT=512 PX=1003520): documents .650 / photos .686 / text .718 (n 1,500 each, health 195859), 10 pages .505 / 40 pages .419 (n 1,407 each, health 195988); preempted twice, per-set resume, set 5 regenerated 05:24-08:41 homer-010 at md5 09ae66f9/ef3c2b35/02bc8748/2a1cc007; COMPLETED 0:0 (job 195853, closed)
- health PASS on the 9 house files at cap 512 (CPU, COMPLETED 0:0 8:03 homer-020, cell_health.py 981c0764 unedited): every file 1,500 rows, 1,500 judged, 0 unparseable; answers at the cap <= 2 / 1,500 (0.13%, bar 5%); slots documents 646,042, photos 79,322, text 80,003 (same for both controls). Judge: control s42 documents .650 / photos .686 / text .718; s43 .646 / .679 / .719; uncompressed .824 / .707 / .807. Wait-for-marker branch exercised (job started before 195855 had judged) (job 195859, closed)

## What went wrong
- The campaign idled 11.4 h of its 39.0 h window (29%) — with work outstanding, that is the main operational fact.
- 5 of 13 LLM wakes returned rc≠0.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-09.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-10.
- 4 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 195757 195758 195759 195791.

## Left, and what it costs
- 1 arm(s) without a verdict; at the median arm cost of 0.4 GPU-h that is ~0.4 GPU-h
- window: until 2027-03-09

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_longread (STATE.md)
- ledger: 52 entries of this campaign — expmon ledger (linked, never pasted)
