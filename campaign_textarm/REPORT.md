# Campaign report — textarm (2026-12-28 02:51)
Successor of campaign 'firstshot' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_firstshot/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm. **Question (owner 2026-12-24, `campaign_textarm/QUESTION.md`): the question finetune (stage 3) holds 20,000 document-page rows and 8,000 photo rows — no text, table, web page, screen, diagram or slide row (`expQ/evalcheck/stage_data.json`, job 204690). Widen it.** (a) **text questions**: 4,000 already bought HotpotQA +9.7 / +9.1 pt — do more buy more? (b) **questions on the page types the finetune lacks** — do they raise anything, and on which set? (c) of the text arm's two changes — the 4,000 rows and the text chunk limit 256 → 1,024 — **which one carries the gain?** The decision it serves: the default finetune set of the next chains. **The number that decides each part**, paired per question against that arm's named baseline, at BOTH seeds: (a) and (c) judge accuracy on `eval_data/text_hotpotqa_1500` (10 paragraphs) and `eval_data/text_mrqa_ood_1500`; (b) judge accuracy on the **held-out new-type set** of 600 questions on tables, web pages, screens and diagrams (`data/textarm_pagetype_ft_4k_holdout`, built before arm B runs, gate B) — the document set `eval_data/mm_docqa_1500_1m` holds none of those page types: for part (b) it is read beside as a cost guard and never decides.
window 2026-12-24 → 2026-12-28 (until 2027-03-24) · 154 ticks · 19 wakes (0 rc≠0) · 113.6 GPU-h over 38 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)

## Where this leaves the question
**Settled**
- adoption read cell 4 of 4: the CONTROL T-full seed 43 (expQ/firstshot/ft_Tfull_s43/model, 32,000 rows incl. 4,000 text) on the 5,000-question balanced document test. COMPLETED 0:0 in 01:26:18 on homer-012, 1.44 GPU-h. judge 0.6736 (infovqa .5057 / mpdocvqa .7485 / slidevqa .7666), 5000/5000 rows judged, unparseable 0, 0 empty answers, mean answer 17.6 chars, 1 of 5000 over 1200 chars, 0 matches for exceeds|Traceback|OOM in the log. Six eval-code md5s equal 207814/207815/207817 and the frozen reference set, so the four files pair. — job 207861, best
- ADOPTION READ, CONTROL T-FULL SEED 42 — COMPLETED 0:0 01:26:57 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 empty answers, mean answer length 17.2 characters, 0 over 1,200. RESULT: judge .6740 (infovqa .5135, mpdocvqa .7443, slidevqa .7642). PAIRED against 207814: arm W minus T-full at seed 42 on the 5,000 balanced document questions = -0.9 pt [-2.0, +0.0] McNemar p .070 (300 won / 347 lost); infographics -1.0 pt [-2.9, +1.0], MP-DocVQA -0.7 [-2.4, +1.1], slides -1.1 [-2.5, +0.2]. File expQ/textarm/adopt/armW_s42_vs_Tfull_5000.txt. — job 207817, best
- ADOPTION READ, ARM W SEED 43 — COMPLETED 0:0 01:27:01 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 OOM / traceback, 0 empty answers, mean answer length 16.8 characters, 1 answer of 5,000 over 1,200 characters (0.02%, bar 5%). RESULT: judge .6740 (infovqa .5117, mpdocvqa .7467, slidevqa .7636), ANLS .6612, EM .5578. Pairs with 207861 (the seed-43 control), launched this wake. — job 207815, best
- ADOPTION READ, ARM W SEED 42 — COMPLETED 0:0 01:27:17 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 rows judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 OOM / traceback, 0 empty answers, mean answer length 16.9 characters, longest 675, 0 answers over 1,200 characters (bar 5%). Six eval-code md5s equal the frozen reference set. RESULT on eval_data/mm_docqa_5000_bal_1m: judge .6646 (infovqa .5033, mpdocvqa .7377, slidevqa .7528), ANLS .6479, EM .5490. — job 207814, best
- GATE B'S SEED-43 READ COMPLETE AND HEALTHY, AND IT DECIDES GATE B — COMPLETED 0:0 02:06:21 homer-010 = 2.11 GPU-h. All six 'eval_seq set N rc=0' (expQ/longdoc/eval_seq_206916.out:743,1313,3035,4757,6495,8213), 'unparseable: 0' six times (:741,1311,3033,4755,6493,8211), 0 matches for 'exceeds' in the LOG, 0 OOM / traceback, every row judged (600 / 450 / 1,500 x4 = 7,050 answers), 0 empty answers, 1 of 7,050 over 1,200 characters (0.01%, bar 5%). Six eval-code md5s equal the frozen reference set (eval_seq a0a2a212, eval_mnt 900ddc3e, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, model.py 2a1cc007). RESULT: on the 600-question deciding set .703 vs T-full s43's .662 = +4.2 pt [+1.5,+7.0] McNemar p .006 (51 won / 26 lost); on the 450-question annotation twin of the same pages .633 vs .638 = -0.4 pt [-4.2,+3.3] p .901. The two versions DO NOT agree in sign at this seed, which CAMPAIGN.md:51 makes decisive. — job 206916, best
- ARM B SEED 43 TRAINED AND HEALTHY — COMPLETED 0:0 13:26:55 homer-006 = 13.45 GPU-h, 562/562 steps = 35,968 of 36,000 rows = 1 epoch at 85.88 s/it average. 0 NaN / 0 OOM / 0 traceback (grep -c -iE over its own log ft_ta_206915.out = 0). Config check '6 difference(s), 0 unexpected -> OK' (ft_ta_206915.out:104). Last-10 training loss mean .3695 beside T-full s43's .3676 (health only, different row stream), first logged loss .5904, train_loss .3911, final held-out eval_loss .3831. Model expQ/textarm/ft_B_s43/model. Step rate steady, no slow regime, like its seed-42 twin. — job 206915, best
- … 32 more

**Open, and running**
- (none)

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_Tfull_s42 data=heldout_charts_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 204646 | COMPLETED | 1.2 | best | ADOPTED baseline read, T-full seed 42 on 4 sets (documents, photographs, held-ou |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_Tfull_s43 data=heldout_charts_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 204647 | COMPLETED | 1.2 | best | ADOPTED baseline read, T-full seed 43 on the same 4 sets, COMPLETED 0:0 1:12:26  |
| kind=ft_mm init=D samples=32000 bs=1 accum=64 topk=4 max_pixels=1003520 ft_data=firstshot_text_ft_4k_teacher:4000 | 204809 | COMPLETED | 0.6 | best | arm R seed 42, 20-step smoke PASSES, COMPLETED 0:0 in 33:54 on homer-012 = 0.57  |
| kind=ft_mm init=D samples=32000 bs=1 accum=64 topk=4 max_pixels=1003520 ft_data=firstshot_text_ft_4k_teacher:4000 | 204810 | TIMEOUT | 15.0 | closed | TIMEOUT from a wall-time misestimate, superseded by the resume 205796 (relaunch  |
| kind=textarm_cpu script=build_text_ft.py args=--n_hotpot_2000_--scale_3_--out_data/textarm_text_ft_12k | 204811 | COMPLETED | 0.0 | best | arm W's 12,000-row text set is BUILT and healthy, CPU 0 GPU-h, EXIT CODE 0 (expQ |
| kind=relabel what=firstshot_text src=textarm_text_ft_12k | 204826 | COMPLETED | 1.5 | best | arm W teacher labels DONE and healthy: COMPLETED 0:0 in 1:31:35 on homer-007 = 1 |
| kind=label_check src=textarm_text_ft_12k_teacher n=100 px=1003520 cap=48 bar=0.70 | 204827 | FAILED | 0.0 | closed | gate 0(d) take 1 CRASHED, no result, 0.04 GPU-h (FAILED 1:0 after 2:30 on homer- |
| kind=textarm_cpu script=dryrun_ft.py args=--set_text12k=data/textarm_text_ft_12k_teacher_--n_200_--cml_1024_--max_len_1024_--out_expQ/textarm/gate0/dryrun_text12k | 204828 | COMPLETED | 0.0 | best | gate 0(c) at the size the law asks PASSES for arm W's text rows, CPU 0 GPU-h, ex |
| kind=textarm_cpu script=label_agree.py args=data/textarm_text_ft_12k_teacher_--bar_0.70_--out_expQ/textarm/gate0/label_agree_text12k.json | 204934 | COMPLETED | 0.0 | best | GATE 0(d) PASSES for arm W's text rows at the FULL n, CPU 0 GPU-h, COMPLETED 0:0 |
| kind=ft_mm init=D samples=40000 bs=1 accum=64 topk=4 max_pixels=1003520 ft_data=textarm_text_ft_12k_teacher:12000 | 204935 | COMPLETED | 0.5 | best | arm W seed 42, 20-step smoke PASSES, COMPLETED 0:0 in 29:27 on homer-008 = 0.49  |
| kind=ft_mm init=D samples=40000 bs=1 accum=64 topk=4 max_pixels=1003520 ft_data=textarm_text_ft_12k_teacher:12000 | 204936 | COMPLETED | 13.8 | best | arm W seed 42 COMPLETE and HEALTHY: COMPLETED 0:0 13:50:11 homer-008 = 13.8 GPU- |
| kind=textarm_cpu script=label_agree.py args=data/firstshot_text_ft_4k_teacher_--bar_0.70_--out_expQ/textarm/gate0/label_agree_text4k.json | 204960 | COMPLETED | 0.0 | best | gate 0(d) LIKE-FOR-LIKE CONTROL done, CPU 0 GPU-h, COMPLETED 0:0 in seconds: the |
| kind=textarm_cpu script=build_pagetype_ft.py args=--out_data/textarm_pagetype_ft_4k_--n_4000_--holdout_150_--holdout_sets_2 | 204962 | COMPLETED | 0.0 | best | arm B's REAL sets are built, CPU 0 GPU-h, COMPLETED 0:0 in 50 s: data/textarm_pa |
| kind=textarm_cpu script=build_pagetype_annot.py args=--holdout_data/textarm_pagetype_ft_4k_holdout_--out_data/textarm_pagetype_ft_4k_holdout_annot HF_HUB_OFFLINE=0 | 204963 | COMPLETED | 0.0 | best | arm B's style-check twin of the held-out set is BUILT, CPU 0 GPU-h, COMPLETED 0: |
| kind=textarm_cpu script=page_hash.py args=--out_dedup_pagetype_--num_proc_4_--extra_pagetype=data/textarm_pagetype_ft_4k_pagetype_holdout=data/textarm_pagetype_ft | 204972 | FAILED | 0.0 | best | GATE 0(c) PAGE-OVERLAP CHECK PASSES for arm B's four new sets - 0 confirmed page |
| kind=textarm_cpu script=dryrun_ft.py args=--out_dryrun_pagetype.json_--n_200_--cml_1024_--max_len_1024_--set_pagetype=data/textarm_pagetype_ft_4k_holdout=data/tex | 204973 | COMPLETED | 0.0 | best | gate 0(c) PASSES on arm B's REAL sets, CPU 0 GPU-h, COMPLETED 0:0 in 4 min: all  |
| kind=label_check src=textarm_pagetype_ft_4k n=100 px=1003520 cap=48 bar=0.70 | 204974 | COMPLETED | 0.0 | best | gate 0(d) PASSES on arm B's REAL draw: the uncompressed decoder, answering 100 s |
| kind=ft_mm init=D samples=32000 bs=1 accum=64 topk=4 max_pixels=1003520 ft_data=firstshot_text_ft_4k_teacher:4000 | 205796 | COMPLETED | 3.3 | best | arm R seed 42 COMPLETE after the resume: COMPLETED 0:0 03:20:35 homer-008 = 3.3  |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_W_s42 data=text_hotpotqa_1500 limit=all image_rate=ckpt topk=10 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 205797 | COMPLETED | 2.0 | best | arm W seed 42 gate-A read, all six sets: COMPLETED 0:0 02:00:19 homer-019 = 2.0  |
| kind=eval_mm max_new_tokens=512 mode=pisco ckpt=ft_R_s42 data=text_hotpotqa_1500 limit=all image_rate=ckpt topk=10 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 MNT=512 PX=1003520 | 205804 | COMPLETED | 1.0 | best | arm R seed 42 gate-C read, both text sets: COMPLETED 0:0 00:58:10 homer-012 = 1. |
| … 18 more | | | | | |

## Findings (from verdicts, not prose)
- adoption read cell 4 of 4: the CONTROL T-full seed 43 (expQ/firstshot/ft_Tfull_s43/model, 32,000 rows incl. 4,000 text) on the 5,000-question balanced document test. COMPLETED 0:0 in 01:26:18 on homer-012, 1.44 GPU-h. judge 0.6736 (infovqa .5057 / mpdocvqa .7485 / slidevqa .7666), 5000/5000 rows judged, unparseable 0, 0 empty answers, mean answer 17.6 chars, 1 of 5000 over 1200 chars, 0 matches for exceeds|Traceback|OOM in the log. Six eval-code md5s equal 207814/207815/207817 and the frozen reference set, so the four files pair. (job 207861, best)
- ADOPTION READ, CONTROL T-FULL SEED 42 — COMPLETED 0:0 01:26:57 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 empty answers, mean answer length 17.2 characters, 0 over 1,200. RESULT: judge .6740 (infovqa .5135, mpdocvqa .7443, slidevqa .7642). PAIRED against 207814: arm W minus T-full at seed 42 on the 5,000 balanced document questions = -0.9 pt [-2.0, +0.0] McNemar p .070 (300 won / 347 lost); infographics -1.0 pt [-2.9, +1.0], MP-DocVQA -0.7 [-2.4, +1.1], slides -1.1 [-2.5, +0.2]. File expQ/textarm/adopt/armW_s42_vs_Tfull_5000.txt. (job 207817, best)
- ADOPTION READ, ARM W SEED 43 — COMPLETED 0:0 01:27:01 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 OOM / traceback, 0 empty answers, mean answer length 16.8 characters, 1 answer of 5,000 over 1,200 characters (0.02%, bar 5%). RESULT: judge .6740 (infovqa .5117, mpdocvqa .7467, slidevqa .7636), ANLS .6612, EM .5578. Pairs with 207861 (the seed-43 control), launched this wake. (job 207815, best)
- ADOPTION READ, ARM W SEED 42 — COMPLETED 0:0 01:27:17 homer-012 = 1.45 GPU-h. Health: 5,000/5,000 rows judged, 'unparseable: 0', 0 'exceeds' in the LOG, 0 OOM / traceback, 0 empty answers, mean answer length 16.9 characters, longest 675, 0 answers over 1,200 characters (bar 5%). Six eval-code md5s equal the frozen reference set. RESULT on eval_data/mm_docqa_5000_bal_1m: judge .6646 (infovqa .5033, mpdocvqa .7377, slidevqa .7528), ANLS .6479, EM .5490. (job 207814, best)
- GATE B'S SEED-43 READ COMPLETE AND HEALTHY, AND IT DECIDES GATE B — COMPLETED 0:0 02:06:21 homer-010 = 2.11 GPU-h. All six 'eval_seq set N rc=0' (expQ/longdoc/eval_seq_206916.out:743,1313,3035,4757,6495,8213), 'unparseable: 0' six times (:741,1311,3033,4755,6493,8211), 0 matches for 'exceeds' in the LOG, 0 OOM / traceback, every row judged (600 / 450 / 1,500 x4 = 7,050 answers), 0 empty answers, 1 of 7,050 over 1,200 characters (0.01%, bar 5%). Six eval-code md5s equal the frozen reference set (eval_seq a0a2a212, eval_mnt 900ddc3e, eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, model.py 2a1cc007). RESULT: on the 600-question deciding set .703 vs T-full s43's .662 = +4.2 pt [+1.5,+7.0] McNemar p .006 (51 won / 26 lost); on the 450-question annotation twin of the same pages .633 vs .638 = -0.4 pt [-4.2,+3.3] p .901. The two versions DO NOT agree in sign at this seed, which CAMPAIGN.md:51 makes decisive. (job 206916, best)

## What went wrong
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-12-24.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-12-25.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-12-26.
- Alert raised: crontab has no 'campaign tick' line — the loop is not arme|2026-12-26.
- 1 tick(s) could not push the campaign state.
- 3 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 204810 204827 204972.
- BLOCKED.md is standing: BLOCKED.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-03-24

## Artifacts
- /beegfs/scratch/user/hdejean/pisco/expQ/207861
- /beegfs/scratch/user/hdejean/pisco/expQ/207817
- /beegfs/scratch/user/hdejean/pisco/expQ/207815
- /beegfs/scratch/user/hdejean/pisco/expQ/207814
- /beegfs/scratch/user/hdejean/pisco/expQ/206916
- /beegfs/scratch/user/hdejean/pisco/expQ/206915
- /beegfs/scratch/user/hdejean/pisco/expQ/206772
- /beegfs/scratch/user/hdejean/pisco/expQ/206259
- /beegfs/scratch/user/hdejean/pisco/expQ/205969
- /beegfs/scratch/user/hdejean/pisco/expQ/205959
- /beegfs/scratch/user/hdejean/pisco/expQ/206202
- /beegfs/scratch/user/hdejean/pisco/expQ/205958
- /beegfs/scratch/user/hdejean/pisco/expQ/205957
- /beegfs/scratch/user/hdejean/pisco/expQ/206329
- /beegfs/scratch/user/hdejean/pisco/expQ/206036
- /beegfs/scratch/user/hdejean/pisco/expQ/205962
- /beegfs/scratch/user/hdejean/pisco/expQ/205961
- /beegfs/scratch/user/hdejean/pisco/expQ/205960
- /beegfs/scratch/user/hdejean/pisco/expQ/205804
- /beegfs/scratch/user/hdejean/pisco/expQ/205797
- /beegfs/scratch/user/hdejean/pisco/expQ/205796
- /beegfs/scratch/user/hdejean/pisco/expQ/204936
- /beegfs/scratch/user/hdejean/pisco/expQ/204972
- /beegfs/scratch/user/hdejean/pisco/expQ/204974
- /beegfs/scratch/user/hdejean/pisco/expQ/204973
- /beegfs/scratch/user/hdejean/pisco/expQ/204963
- /beegfs/scratch/user/hdejean/pisco/expQ/204962
- /beegfs/scratch/user/hdejean/pisco/expQ/204960
- /beegfs/scratch/user/hdejean/pisco/expQ/204935
- /beegfs/scratch/user/hdejean/pisco/expQ/204934
- /beegfs/scratch/user/hdejean/pisco/expQ/204809
- /beegfs/scratch/user/hdejean/pisco/expQ/204828
- /beegfs/scratch/user/hdejean/pisco/expQ/204826
- /beegfs/scratch/user/hdejean/pisco/expQ/204811
- /beegfs/scratch/user/hdejean/pisco/expQ/204647
- /beegfs/scratch/user/hdejean/pisco/expQ/204646
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_textarm (STATE.md, BLOCKED.md)
- ledger: 81 entries of this campaign — expmon ledger (linked, never pasted)
