# Campaign report — longread (2026-12-11 02:30)
Successor of campaign 'longdoc' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_longdoc/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm. **Question (owner 2026-12-09, QUESTION.md, "both as recommended"), two parts, in this order:** (1) **Answer cap.** The shared eval cuts every answer at 32 tokens, which cuts the uncompressed decoder's sentences (LongDocURL judge .340 at cap 32 → .717 at cap 256, jobs 191634 → 191669). Re-measure the yardstick at cap 512 for the uncompressed decoder and for the models this campaign compares, on the house sets and on the long-document sets it gates on, before any training arm is judged. Old cap-32 numbers stay as recorded; nothing is overwritten.
window 2026-12-09 → 2026-12-11 (until 2027-03-09) · 64 ticks · 12 wakes (5 rc≠0) · 18.6 GPU-h over 26 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 11.4 h of its 31.5 h window (36%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- health PASS on the 9 house files at cap 512 (CPU, COMPLETED 0:0 8:03 homer-020, cell_health.py 981c0764 unedited): every file 1,500 rows, 1,500 judged, 0 unparseable; answers at the cap <= 2 / 1,500 (0.13%, bar 5%); slots documents 646,042, photos 79,322, text 80,003 (same for both controls). Judge: control s42 documents .650 / photos .686 / text .718; s43 .646 / .679 / .719; uncompressed .824 / .707 / .807. Wait-for-marker branch exercised (job started before 195855 had judged) — job 195859, closed
- re-run check PASS: uncompressed decoder on longdoc_pages_1500_p10 at cap 512, all 1,407 rows (LIMIT 1407 = same rows, same order) reproduces recorded 192287 on 1,407 / 1,407 predictions (100%, bar >= 99.5%), judge .6724 = .6724, prompt tokens equal on all rows; COMPLETED 0:0 1:19:22 homer-016; md5 eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge 02bc8748, model.py 2a1cc007 (192287 ran eval_mm_4b.sh b3d1cda1, model.py f8ae6efe: outputs identical). Recorded uncompressed long-document files at cap 512 (p10/p20/p40, mixed m10/m20/m40) are pairable — job 195857, closed
- health OK (195859): uncompressed decoder, house sets at cap 512, COMPLETED 0:0 57:53 homer-016: documents .824 (cap 32: .809), photos .707 (cap-32 file ran at 451,584 px, not comparable), text .807 (cap 32 .807); 1,500/1,500 judged each, 0 unparseable, answers at the cap 1 / 2 / 0 of 1,500 (<= 0.13%, bar 5%). Per-set md5: documents eval_mm_4b.sh 3bc52a92 / eval_mm_docqa.py dfe32aa0; photos + text 09ae66f9 / ef3c2b35 (compress_query edit 251acd8 landed 17:28) — job 195855, closed
- health wrapper smoke PASS: scripts/longread/health.sbatch 2f565900 ran cell_health.py 981c0764 (unedited) on qcomp's judged file of 195793 (read-only): marker found, 1,500 rows, 1,500 judged, 0 unparseable, judge .770, 0 at the 512 cap, slots 662,293 = qcomp health_195797; COMPLETED in seconds on homer-020 (CPU). Wait-for-marker branch not exercised (all markers present) — job 195858, closed
- Delta_drop known-positive control PASS (law: before the first arm-T read): length_effect.py (2ef82f2c, unedited) --strip_bucket on arm U's 4 recorded files per seed gives D +.0284 [+.0036,+.0533] s42 / +.0334 [+.0078,+.0597] s43 = recorded within 0.0000 at n 1,407; a file paired with itself gives exactly 0 (n 1,407, 0 non-zero) at both seeds; COMPLETED 0:0 0:22 homer-020 (CPU); dctl.sbatch a86be7dd; outputs expQ/longread/length/ctl_*.json — job 195792, closed
- launch fault (my launcher, not the script): length_effect.py found 0 common questions because p10 / p40 query_ids end in __p10 / __p40 and dctl.sbatch omitted --strip_bucket; FAILED 1:0 in 1 s homer-020. Fixed in dctl.sbatch, relaunched — job 195791, closed
- … 9 more

**Open, and running**
- MNT=512 PX=1003520 — job 195853 RUNNING 26:05
- ft_long.sbatch — job 195856 RUNNING 9:05:30
- WAIT_MIN=5 — job 195988 PENDING 0:00
- MNT=512 PX=1003520 — job 196288 PENDING 0:00
- kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=longdoc_pages_1500_p40 limit=all image_rate=ckpt topk=1000 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 — job 195854 COMPLETED, no verdict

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
| MNT=512 PX=1003520 | 195853 | RUNNING | 0.4 | - | - |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ctl_P_s43 data=longdoc_pages_1500_p40 limit=all image_rate=ckpt topk=1000 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195854 | COMPLETED | 4.5 | - | - |
| kind=eval_mm max_new_tokens=512 mode=base ckpt=base_qwen35_4b data=text_mrqa_ood_1500 limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 195855 | COMPLETED | 1.0 | closed | health OK (195859): uncompressed decoder, house sets at cap 512, COMPLETED 0:0 5 |
| … 6 more | | | | | |

## Findings (from verdicts, not prose)
- health PASS on the 9 house files at cap 512 (CPU, COMPLETED 0:0 8:03 homer-020, cell_health.py 981c0764 unedited): every file 1,500 rows, 1,500 judged, 0 unparseable; answers at the cap <= 2 / 1,500 (0.13%, bar 5%); slots documents 646,042, photos 79,322, text 80,003 (same for both controls). Judge: control s42 documents .650 / photos .686 / text .718; s43 .646 / .679 / .719; uncompressed .824 / .707 / .807. Wait-for-marker branch exercised (job started before 195855 had judged) (job 195859, closed)
- re-run check PASS: uncompressed decoder on longdoc_pages_1500_p10 at cap 512, all 1,407 rows (LIMIT 1407 = same rows, same order) reproduces recorded 192287 on 1,407 / 1,407 predictions (100%, bar >= 99.5%), judge .6724 = .6724, prompt tokens equal on all rows; COMPLETED 0:0 1:19:22 homer-016; md5 eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge 02bc8748, model.py 2a1cc007 (192287 ran eval_mm_4b.sh b3d1cda1, model.py f8ae6efe: outputs identical). Recorded uncompressed long-document files at cap 512 (p10/p20/p40, mixed m10/m20/m40) are pairable (job 195857, closed)
- health OK (195859): uncompressed decoder, house sets at cap 512, COMPLETED 0:0 57:53 homer-016: documents .824 (cap 32: .809), photos .707 (cap-32 file ran at 451,584 px, not comparable), text .807 (cap 32 .807); 1,500/1,500 judged each, 0 unparseable, answers at the cap 1 / 2 / 0 of 1,500 (<= 0.13%, bar 5%). Per-set md5: documents eval_mm_4b.sh 3bc52a92 / eval_mm_docqa.py dfe32aa0; photos + text 09ae66f9 / ef3c2b35 (compress_query edit 251acd8 landed 17:28) (job 195855, closed)
- health wrapper smoke PASS: scripts/longread/health.sbatch 2f565900 ran cell_health.py 981c0764 (unedited) on qcomp's judged file of 195793 (read-only): marker found, 1,500 rows, 1,500 judged, 0 unparseable, judge .770, 0 at the 512 cap, slots 662,293 = qcomp health_195797; COMPLETED in seconds on homer-020 (CPU). Wait-for-marker branch not exercised (all markers present) (job 195858, closed)
- Delta_drop known-positive control PASS (law: before the first arm-T read): length_effect.py (2ef82f2c, unedited) --strip_bucket on arm U's 4 recorded files per seed gives D +.0284 [+.0036,+.0533] s42 / +.0334 [+.0078,+.0597] s43 = recorded within 0.0000 at n 1,407; a file paired with itself gives exactly 0 (n 1,407, 0 non-zero) at both seeds; COMPLETED 0:0 0:22 homer-020 (CPU); dctl.sbatch a86be7dd; outputs expQ/longread/length/ctl_*.json (job 195792, closed)

## What went wrong
- The campaign idled 11.4 h of its 31.5 h window (36%) — with work outstanding, that is the main operational fact.
- 5 of 12 LLM wakes returned rc≠0.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-09.
- Alert raised: the last two LLM wakes failed fast (rc!= in <s) — unknown: r|2026-12-10.
- 4 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 195757 195758 195759 195791.

## Left, and what it costs
- 5 arm(s) without a verdict; at the median arm cost of 0.4 GPU-h that is ~2.1 GPU-h
- window: until 2027-03-09

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_longread (STATE.md)
- ledger: 47 entries of this campaign — expmon ledger (linked, never pasted)
