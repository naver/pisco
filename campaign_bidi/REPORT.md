# Campaign report — bidi (2026-12-31 19:25)
Successor of campaign 'textonly' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_textonly/REPORT.md). … (the whole Mission: CAMPAIGN.md)
window 2026-12-30 → 2026-12-31 (until 2027-03-29) · 85 ticks · 6 wakes (0 rc≠0) · 15.7 GPU-h over 25 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)

## Where this leaves the question
**Settled**
- THE DECIDING SET, EXACT COUNTS. CPU, 0 GPU-h, COMPLETED 0:0 in 3 s. Arm B seed 42 against this campaign's own read of the reference, out-of-domain text in 256-token chunks, n 1,500 paired (arm FIRST on the command line, so the printed diff IS B - R; known_issues row 89). judge accuracy .721 vs .723, diff -0.002 pt-equivalent -0.20 pt, SE 0.009, 95% CI [-0.019, +0.017], won 93 / lost 96 = net -3 questions of 1,500, McNemar p 0.884. Per source (250 each): BioASQ +1.2, DROP +0.8, DuoRC -1.2, RACE -0.4, RelationExtraction -0.4, TextbookQA -1.2 pt; no source moves beyond its own interval. Nothing distinguishes the two masks on this set. Evidence expQ/qgen/cpu_210257.out — job 210257, best
- GATE 1 IS READ AT SEED 42 AND REGISTERS NO GAIN. CPU, 0 GPU-h, COMPLETED 0:0 in 14 s. Control: the owner's REQUEST of 2026-12-31 ('yes' = BLOCKED option 1) makes the control this campaign's OWN read of the reference, job 208765, same launcher and same node (homer-012) as arm B's read 208940. DECIDING, n 1,500 paired per set, seed 42: B - R = -0.002 (-0.20 pt) [-0.019, +0.015] on out-of-domain text in 256-token chunks and -0.013 (-1.33 pt) [-0.031, +0.005] on multi-hop text at 10 paragraphs. Both inside the +-1.5 pt band and NEITHER above 0, so the law's seed rule (CAMPAIGN.md:33) closes the campaign at one seed. REPORTED: against the RECORDED reference read +0.003 / -0.009 / -0.011 (chunked, HotpotQA, one chunk); gap to the uncompressed decoder +8.6 / +8.7 / +10.8 pt (good-enough bar 2 pt, not met); the two reads of the same reference model differ by +0.005 on both sets. Blocking known positives re-derived on the same files: +0.089 and +0.099 exactly, self-pair 0.000 on all 12 lines, RESULT pooled_controls=PASS. Evidence expQ/bidi/gate1/pooled.md and expQ/qgen/cpu_210256.out — job 210256, best
- ARM B SEED 42'S READ IS HEALTHY — HEALTH ONLY, NOTHING COMPARED WITH ANYTHING. COMPLETED 0:0 in 03:09:36 on homer-012 = 3.16 GPU-h. 3 of 3 parts rc=0, 1,500/1,500 rows judged in each, judge_unparseable 0 three times, 0 'exceeds' in the log, 0 NaN/OOM/traceback over 5,206 lines, longest answer 740 characters against a 512-token cap, all NINE eval-code md5s equal the control read 208765's. The model was read WITH its mask: 'checkpoint bidi_slots = True' and '[bidi] loaded expQ/bidi/ft_B_s42/model: bidi_slots=True bidi_pairs=True' in all three parts — the line that prevents the failure of 2026-11-02. REPORTED, DECIDING NOTHING: arm B's own judge accuracy 72.07 (out-of-domain text in 256-token chunks), 71.93 (one chunk), 70.40 (multi-hop at 10 paragraphs), n 1,500 each, at 8 tokens per slot and 53.3 slots per question. NOT PAIRED with the reference or the uncompressed decoder: gate 0(e) did not meet its bar and owner question c133f3 decides which control read is the comparison. Evidence expQ/bidi/health/armB_s42_read_208940.txt. — job 208940, best
- ARM B SEED 42 IS PROVEN TO BE THE ARM IT CLAIMS. COMPLETED 0:0 in 00:06:11 on homer-011 = 0.10 GPU-h. RESULT gate_b=PASS flag_saved=True off_maxdiff_fp32=0 off_maxdiff_bf16=0 text_maxdiff_fp32=0 kernel_min_cos_fp32=1.000000 pad_min_cos=1.00000, on 64 passages / 1,749 slots. The saved checkpoint reads back bidi_slots=True and is loaded with the mask on, so it cannot be scored as a causal model by mistake (the failure of 2026-11-02). REPORTED, NEVER A HEALTH CONDITION (CAMPAIGN.md:57) - the wiring line on the TRAINED model, fp32 slot cosine with the mask ON against OFF: median 0.9987, min 0.8775, 0.7% of slots under 0.99, against median 0.9713 and 91.0% under 0.99 on the START model (job 208673). After one bidirectional epoch the slots barely move when the mask is removed. It is a reading to carry into the report, not a fault and not the answer: the question is decided by job 208940's paired judge read. — job 208938, best
- GATE 0(d), the arm-identity half: bidi_check on the model SAVED by arm B's 20-step smoke prints flag_saved=True with gate_b=PASS (kernel_min_cos_fp32=0.999997, pad_min_cos=0.99998). It is the line that prevents the failure of 2026-11-02, a bidirectionally trained model read causally. — job 208704, best
- GATE 0(b) re-run after the last pre-arming code change, same bars, same model: RESULT gate_b=PASS gate_c=PASS off_maxdiff_fp32=0 off_maxdiff_bf16=0 text_maxdiff_fp32=0 kernel_min_cos_fp32=1.000000 kernel_min_cos_bf16=0.9999 pad_min_cos=1.00000. flag_saved=False is correct here: the start model carries no flag. This is the run the law is armed on. — job 208703, best
- … 19 more (--limit N or --all lists them)

**Open, and running**
- (none)

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| ft_bidi.sbatch | 208663 | COMPLETED | 0.0 | best | pre-arming config-only cell, arm K: [config_check] 4 difference(s), 0 unexpected |
| ft_bidi.sbatch | 208664 | COMPLETED | 0.0 | best | pre-arming config-only cell, arm B: [config_check] 0 unexpected -> OK, same fix  |
| kind=qgen_cpu script=test_bidi.py args= | 208672 | COMPLETED | 0.0 | best | GATE 0(b) unit tests on the code the law is armed on: RESULT tests=6 failed=0, r |
| kind=bidi_check args= | 208673 | COMPLETED | 0.1 | best | GATE 0(b) PASSES on the START model (expQ/firstshot/D/model), 64 passages / 1,74 |
| kind=ft_text_bidi arm=B seed=42 max_steps=20 start=S2 rows=100000 lr=1e-4 bs=4 accum=32 cml=256 dml=512 | 208674 | COMPLETED | 0.3 | best | GATE 0(d) plumbing, arm B 20-step smoke: 20/20 steps at 40 s/step, [config_check |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_B_s42_smoke20 data=text_mrqa_ood_1500 limit=50 image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 LIMIT=50 MNT=512 PX=1003520 | 208675 | COMPLETED | 0.1 | best | GATE 0(d) plumbing, the read path: a 50-question LIMIT read of arm B's smoke mod |
| kind=bidi_check args=--model_model_--out_gate0_smokeB | 208676 | COMPLETED | 0.1 | closed | pre-arming attempt at gate 0(b) on a SAVED model, superseded within the hour: ga |
| kind=bidi_check args=--model_model_--out_gate0_smokeB | 208677 | COMPLETED | 0.1 | best | GATE 0(b) on arm B's 20-step smoke model: off_maxdiff_fp32=0 and bf16=0, text_ma |
| kind=bidi_check args=--model_model_--out_gate0_refS2 | 208678 | COMPLETED | 0.1 | best | GATE 0(b) on the FINISHED causal reference (expQ/textonly/ft_S2_s42): off_maxdif |
| kind=ft_text_bidi arm=K seed=42 max_steps=20 start=S2 rows=100000 lr=1e-4 bs=4 accum=32 cml=256 dml=512 | 208679 | COMPLETED | 0.3 | best | GATE 0(d) plumbing, arm K 20-step smoke (causal control launcher): 20/20 steps,  |
| kind=bidi_check args=--model_model_--out_gate0_smokeK | 208680 | COMPLETED | 0.1 | best | GATE 0(b) on arm K's 20-step smoke model (the causal-twin launcher the law keeps |
| kind=bidi_check args=--model_model_--out_gate0 | 208703 | COMPLETED | 0.1 | best | GATE 0(b) re-run after the last pre-arming code change, same bars, same model: R |
| kind=bidi_check args=--model_model_--out_gate0_smokeB | 208704 | COMPLETED | 0.1 | best | GATE 0(d), the arm-identity half: bidi_check on the model SAVED by arm B's 20-st |
| kind=qgen_cpu script=slice_pairs.py args=--pooled_campaign_bidi/gate0_pairs.tsv_--out_expQ/bidi/gate0 | 208746 | COMPLETED | 0.0 | best | GATE 0(a) PASSES: the instrument recovers all four recorded text differences exa |
| kind=ft_text_bidi arm=B seed=42 max_steps=full start=S2 rows=100000 lr=1e-4 bs=4 accum=32 cml=256 dml=512 | 208747 | COMPLETED | 8.7 | best | ARM B SEED 42 IS TRAINED AND PASSES EVERY LINE OF THE LAW'S HEALTH LIST (CAMPAIG |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ref_S2_s42 data=text_hotpotqa_1500 limit=all image_rate=ckpt topk=10 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 208765 | COMPLETED | 2.2 | closed | GATE 0(e) FAILS ITS WRITTEN BAR (0 verdicts differing), but the cell is healthy  |
| kind=bidi_check args=--model_expQ/bidi/ft_B_s42/model_--out_expQ/bidi/check_B_s42 | 208938 | COMPLETED | 0.1 | best | ARM B SEED 42 IS PROVEN TO BE THE ARM IT CLAIMS. COMPLETED 0:0 in 00:06:11 on ho |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_B_s42 data=text_hotpotqa_1500 limit=all image_rate=ckpt topk=10 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 208940 | COMPLETED | 3.2 | best | ARM B SEED 42'S READ IS HEALTHY — HEALTH ONLY, NOTHING COMPARED WITH ANYTHING. C |
| kind=qgen_cpu script=slice_pairs.py args=--pooled_campaign_bidi/gate1_pairs.tsv_--out_expQ/bidi/gate1 | 210256 | COMPLETED | 0.0 | best | GATE 1 IS READ AT SEED 42 AND REGISTERS NO GAIN. CPU, 0 GPU-h, COMPLETED 0:0 in  |
| kind=qgen_cpu script=paired_judge.py args=expQ/bidi/ft_B_s42/eval/mm_docqa_pisco_px1003520_chunk_cml256_mnt512_text_mrqa_ood_1500.json_expQ/bidi/ref_S2_s42/eval/m | 210257 | COMPLETED | 0.0 | best | THE DECIDING SET, EXACT COUNTS. CPU, 0 GPU-h, COMPLETED 0:0 in 3 s. Arm B seed 4 |
| … 5 older left out (all are in REPORT.json) | | | | | |

## Findings (from verdicts, not prose)
- THE DECIDING SET, EXACT COUNTS. CPU, 0 GPU-h, COMPLETED 0:0 in 3 s. Arm B seed 42 against this campaign's own read of the reference, out-of-domain text in 256-token chunks, n 1,500 paired (arm FIRST on the command line, so the printed diff IS B - R; known_issues row 89). judge accuracy .721 vs .723, diff -0.002 pt-equivalent -0.20 pt, SE 0.009, 95% CI [-0.019, +0.017], won 93 / lost 96 = net -3 questions of 1,500, McNemar p 0.884. Per source (250 each): BioASQ +1.2, DROP +0.8, DuoRC -1.2, RACE -0.4, RelationExtraction -0.4, TextbookQA -1.2 pt; no source moves beyond its own interval. Nothing distinguishes the two masks on this set. Evidence expQ/qgen/cpu_210257.out (job 210257, best)
- GATE 1 IS READ AT SEED 42 AND REGISTERS NO GAIN. CPU, 0 GPU-h, COMPLETED 0:0 in 14 s. Control: the owner's REQUEST of 2026-12-31 ('yes' = BLOCKED option 1) makes the control this campaign's OWN read of the reference, job 208765, same launcher and same node (homer-012) as arm B's read 208940. DECIDING, n 1,500 paired per set, seed 42: B - R = -0.002 (-0.20 pt) [-0.019, +0.015] on out-of-domain text in 256-token chunks and -0.013 (-1.33 pt) [-0.031, +0.005] on multi-hop text at 10 paragraphs. Both inside the +-1.5 pt band and NEITHER above 0, so the law's seed rule (CAMPAIGN.md:33) closes the campaign at one seed. REPORTED: against the RECORDED reference read +0.003 / -0.009 / -0.011 (chunked, HotpotQA, one chunk); gap to the uncompressed decoder +8.6 / +8.7 / +10.8 pt (good-enough bar 2 pt, not met); the two reads of the same reference model differ by +0.005 on both sets. Blocking known positives re-derived on the same files: +0.089 and +0.099 exactly, self-pair 0.000 on all 12 lines, RESULT pooled_controls=PASS. Evidence expQ/bidi/gate1/pooled.md and expQ/qgen/cpu_210256.out (job 210256, best)
- ARM B SEED 42'S READ IS HEALTHY — HEALTH ONLY, NOTHING COMPARED WITH ANYTHING. COMPLETED 0:0 in 03:09:36 on homer-012 = 3.16 GPU-h. 3 of 3 parts rc=0, 1,500/1,500 rows judged in each, judge_unparseable 0 three times, 0 'exceeds' in the log, 0 NaN/OOM/traceback over 5,206 lines, longest answer 740 characters against a 512-token cap, all NINE eval-code md5s equal the control read 208765's. The model was read WITH its mask: 'checkpoint bidi_slots = True' and '[bidi] loaded expQ/bidi/ft_B_s42/model: bidi_slots=True bidi_pairs=True' in all three parts — the line that prevents the failure of 2026-11-02. REPORTED, DECIDING NOTHING: arm B's own judge accuracy 72.07 (out-of-domain text in 256-token chunks), 71.93 (one chunk), 70.40 (multi-hop at 10 paragraphs), n 1,500 each, at 8 tokens per slot and 53.3 slots per question. NOT PAIRED with the reference or the uncompressed decoder: gate 0(e) did not meet its bar and owner question c133f3 decides which control read is the comparison. Evidence expQ/bidi/health/armB_s42_read_208940.txt. (job 208940, best)
- ARM B SEED 42 IS PROVEN TO BE THE ARM IT CLAIMS. COMPLETED 0:0 in 00:06:11 on homer-011 = 0.10 GPU-h. RESULT gate_b=PASS flag_saved=True off_maxdiff_fp32=0 off_maxdiff_bf16=0 text_maxdiff_fp32=0 kernel_min_cos_fp32=1.000000 pad_min_cos=1.00000, on 64 passages / 1,749 slots. The saved checkpoint reads back bidi_slots=True and is loaded with the mask on, so it cannot be scored as a causal model by mistake (the failure of 2026-11-02). REPORTED, NEVER A HEALTH CONDITION (CAMPAIGN.md:57) - the wiring line on the TRAINED model, fp32 slot cosine with the mask ON against OFF: median 0.9987, min 0.8775, 0.7% of slots under 0.99, against median 0.9713 and 91.0% under 0.99 on the START model (job 208673). After one bidirectional epoch the slots barely move when the mask is removed. It is a reading to carry into the report, not a fault and not the answer: the question is decided by job 208940's paired judge read. (job 208938, best)
- GATE 0(d), the arm-identity half: bidi_check on the model SAVED by arm B's 20-step smoke prints flag_saved=True with gate_b=PASS (kernel_min_cos_fp32=0.999997, pad_min_cos=0.99998). It is the line that prevents the failure of 2026-11-02, a bidirectionally trained model read causally. (job 208704, best)

## What went wrong
- No campaign job ran for up to 29.6 h, not counted as idle: 29.0 h waiting for the owner.
- 3 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 208655 208656 208657.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-03-29

## Artifacts
- /beegfs/scratch/user/hdejean/pisco/expQ/210257
- /beegfs/scratch/user/hdejean/pisco/expQ/210256
- /beegfs/scratch/user/hdejean/pisco/expQ/208940
- /beegfs/scratch/user/hdejean/pisco/expQ/208938
- /beegfs/scratch/user/hdejean/pisco/expQ/208704
- /beegfs/scratch/user/hdejean/pisco/expQ/208703
- /beegfs/scratch/user/hdejean/pisco/expQ/208680
- /beegfs/scratch/user/hdejean/pisco/expQ/208679
- /beegfs/scratch/user/hdejean/pisco/expQ/208678
- /beegfs/scratch/user/hdejean/pisco/expQ/208677
- /beegfs/scratch/user/hdejean/pisco/expQ/208675
- /beegfs/scratch/user/hdejean/pisco/expQ/208674
- /beegfs/scratch/user/hdejean/pisco/expQ/208673
- /beegfs/scratch/user/hdejean/pisco/expQ/208672
- /beegfs/scratch/user/hdejean/pisco/expQ/208664
- /beegfs/scratch/user/hdejean/pisco/expQ/208663
- /beegfs/scratch/user/hdejean/pisco/expQ/208662
- /beegfs/scratch/user/hdejean/pisco/expQ/208654
- /beegfs/scratch/user/hdejean/pisco/expQ/208747
- /beegfs/scratch/user/hdejean/pisco/expQ/208746
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_bidi (STATE.md)
- ledger: 35 entries of this campaign — expmon ledger (linked, never pasted)
- NOT in git: 3 file(s) written since the campaign began, outside its dir, job outputs and logs: display_bidi.html, display_passes.html, display_textonly.html — git add them, or name their folder in CAMP_COMMIT_PATHS (campaign.conf)
