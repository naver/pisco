# Campaign report — firstshot (2026-12-18 14:14)
Successor of campaign 'rebuild' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_rebuild/REPORT.md). Open at hand-off: nothing — the previous campaign settled every arm. **Question (owner 2026-12-10 / 11, `campaign_firstshot/QUESTION.md`, background `docs/firstshot_dataset.md`), two parts:** (1) does a stage 2 rebuilt on **new image sources** — everything else exactly the fp32 control `expQ/rebuild/P/model` (its overrides `expQ/rebuild/P/.hydra/overrides.yaml`) — give slots that keep more of a page and answer more document questions, without losing photos or text? (2) **arm T:** do slots from a **frozen** compressor serve a task that compressor was not finetuned on (text questions)? The owner can afford very few dataset attempts: **this is the one shot**, and the ONE variable of part 1 is the data.
window 2026-12-11 → 2026-12-18 (until 2027-01-15) · 318 ticks · 15 wakes (0 rc≠0) · 121.4 GPU-h over 73 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 33.9 h of its 158.5 h window (21%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- GATE 3 FAILS AT SEED 43 TOO — the campaign's last cell. T-frozen s43 minus T-full s43, paired per question, Qwen3-8B rubric judge, cap 512, n 1,500 each: MRQA .7127 vs .7247 = -1.2 pt [-2.7, +0.3] McNemar p .148 (60 won / 78 lost) — this set is INSIDE the bar at this seed; HotpotQA at 10 paragraphs .6313 vs .6760 = -4.5 pt [-6.3, -2.6] p .000 (66 / 133) — outside the bar, CI wholly below 0. The law needs >= -2 pt on BOTH sets at BOTH seeds with no CI wholly below 0: HotpotQA misses at both seeds (s42 -4.6, s43 -4.5), so gate 3 is FAILED and now read at both seeds. The bridge/comparison split REPLICATES exactly: bridge (n 1,197) -5.7 pt [-7.9,-3.5] p .000 at both seeds, comparison (n 303) -0.3 (s42) / +0.3 [-2.3,+3.0] p 1.000 (s43). Read healthy: COMPLETED 0:0 51:50 homer-010 = 0.86 GPU-h, 1,500/1,500 rows judged on both sets, judge_unparseable 0, 0 'exceeds' in the log, 1 answer of 3,000 above 1,200 characters (cap share << 5%) — job 201184, closed
- Module-move check PASSES at seed 43 too, CPU 0 GPU-h, COMPLETED 0:0: init_T_s43 vs ft_Tfrozen_s43/model — compressor and connector 0.0% of entries changed, 0.0000 of norm moved, in all five groups; decoder lora_A 83.3% / 0.0078 and lora_B 83.2% / 0.0739. With the md5 identity of compressor_state.pt + connector.pt at both seeds, the freeze is now proven three ways at both seeds — job 201186, best
- Module-move check PASSES at seed 42 (the law's extra health bar for the frozen arm, CAMPAIGN.md:55), CPU 0 GPU-h, COMPLETED 0:0: init_T_s42 vs ft_Tfrozen_s42/model — compressor lora_A / lora_B / token_adapter and connector linear + norm_gain all changed 0.0% of their entries and moved 0.0000 of their norm; the decoder moved, lora_A 83.3% of entries / 0.0078 of its norm and lora_B 83.2% / 0.0738. Only the decoder adapter trained, as designed — job 201185, best
- Gate 3's precondition PASSES at seed 43 as well, on HotpotQA: T-full s43 minus arm A s43, paired, n 1,500: HotpotQA at 10 paragraphs .6760 vs .5853 = +9.1 pt [+6.9, +11.2] McNemar p .000 (202 / 65; bridge +12.1, comparison -2.6); MRQA .7253 vs .7153 = +1.0 pt [-0.7, +2.7] p .284 — above 0 but its CI is not, so HotpotQA alone carries the precondition at this seed (the law needs MRQA OR HotpotQA). Seed 42 had +2.3 MRQA / +9.7 HotpotQA. Read healthy: COMPLETED 0:0 57:20 homer-019 = 1.0 GPU-h, 1,500/1,500 both sets, judge_unparseable 0, 0 'exceeds' — job 201140, best
- GATE 3 FAILS AT SEED 42 — a frozen compressor does NOT serve text questions as well as a trained one. T-frozen s42 minus T-full s42, paired per question, Qwen3-8B rubric judge, cap 512, n 1,500 each: MRQA .7113 vs .7347 = -2.3 pt [-3.9, -0.8] McNemar p .004 (54 won / 89 lost); HotpotQA at 10 paragraphs .6293 vs .6753 = -4.6 pt [-6.3, -2.8] p .000 (61 / 130, the loss is all in the bridge questions -5.7 pt, comparison -0.3). Bar was >= -2 pt on BOTH sets with no 95% CI wholly below 0: missed on both, both CIs wholly below 0. Read itself healthy: COMPLETED 0:0 55:21 homer-011 = 0.9 GPU-h, 1,500/1,500 rows on both sets, judge_unparseable 0, 0 'exceeds' in the log — job 201139, closed
- T-frozen seed 43 COMPLETE and HEALTHY, the campaign's last finetune: COMPLETED 0:0 9:27:29 = 9.5 GPU-h homer-020, 499/499 steps = 31,936 rows = 1 epoch, 0 NaN in 69 loss points, 0 OOM, 0 traceback, config check 7 difference(s) / 0 unexpected, last-10 training loss .3682 beside the control finetune's .400 at this seed (health only), final held-out eval loss .5538 Rouge-L .7321. FREEZE PROVEN at seed 43 too: log 'freeze_compressor=True: froze 506 compressor + connector tensors', Compressor trainable parameters 0 of 155,978,240, and compressor/compressor_state.pt (md5 1843e73a) + connector.pt (f3bc774d) bit-identical to init_T_s43; T-full s43's connector differs (279d2fa7), so the check discriminates — job 201138, best
- … 26 more

**Open, and running**
- (none)

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| kind=inventory | 196098 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=build what=firstshot_pages scale=0.01 tag=_smoke | 196236 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=build what=firstshot_short_texts n=200 tag=_smoke | 196237 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=build what=firstshot_pages scale=1.0 tag=none | 196324 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=build what=firstshot_short_texts n=10000 tag=none | 196325 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=transcribe data=firstshot_pages rows=0-200 | 196336 | COMPLETED | 0.2 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=describe data=firstshot_pages rows=0-200 | 196337 | COMPLETED | 0.1 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=transcribe data=mm_pretrain_pdfa_1m_desc rows=0-200 | 196338 | COMPLETED | 0.1 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=check_transcription data=mm_pretrain_pdfa_1m_desc jsonl=check_pdfa_tr.jsonl | 196356 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=transcribe data=firstshot_pages rows=0-24864 | 196357 | COMPLETED | 1.2 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=describe data=firstshot_pages rows=0-24864 | 196358 | COMPLETED | 0.9 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=attach.py args=short_--data_data/firstshot_short_texts_--out_data/firstshot_short_texts_desc | 196360 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=describe data=mm_pretrain_pdfa_1m_desc rows=40000-50000 | 196424 | COMPLETED | 0.5 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=teacher what=describe data=mm_pretrain_wiki_1m_desc rows=15000-20000 | 196425 | COMPLETED | 0.3 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=build_heldout.py args=docs_--out_eval_data/heldout_docs_1m HF_HUB_OFFLINE=0 | 196426 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=build_heldout.py args=charts_--out_eval_data/heldout_charts_1m HF_HUB_OFFLINE=0 | 196427 | FAILED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=build_heldout.py args=recall_--out_eval_data/firstshot_recall_pages HF_HUB_OFFLINE=0 | 196428 | FAILED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=build_heldout.py args=recall_--out_eval_data/firstshot_recall_pages HF_HUB_OFFLINE=0 | 196429 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=check_ids.py args=eval_data/heldout_docs_1m | 196431 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| kind=firstshot_cpu script=build_heldout.py args=charts_--out_eval_data/heldout_charts_1m HF_HUB_OFFLINE=0 | 196432 | COMPLETED | 0.0 | closed | data build of the pisco chat (docs/firstshot_dataset.md), done before arming; no |
| … 53 more | | | | | |

## Findings (from verdicts, not prose)
- GATE 3 FAILS AT SEED 43 TOO — the campaign's last cell. T-frozen s43 minus T-full s43, paired per question, Qwen3-8B rubric judge, cap 512, n 1,500 each: MRQA .7127 vs .7247 = -1.2 pt [-2.7, +0.3] McNemar p .148 (60 won / 78 lost) — this set is INSIDE the bar at this seed; HotpotQA at 10 paragraphs .6313 vs .6760 = -4.5 pt [-6.3, -2.6] p .000 (66 / 133) — outside the bar, CI wholly below 0. The law needs >= -2 pt on BOTH sets at BOTH seeds with no CI wholly below 0: HotpotQA misses at both seeds (s42 -4.6, s43 -4.5), so gate 3 is FAILED and now read at both seeds. The bridge/comparison split REPLICATES exactly: bridge (n 1,197) -5.7 pt [-7.9,-3.5] p .000 at both seeds, comparison (n 303) -0.3 (s42) / +0.3 [-2.3,+3.0] p 1.000 (s43). Read healthy: COMPLETED 0:0 51:50 homer-010 = 0.86 GPU-h, 1,500/1,500 rows judged on both sets, judge_unparseable 0, 0 'exceeds' in the log, 1 answer of 3,000 above 1,200 characters (cap share << 5%) (job 201184, closed)
- Module-move check PASSES at seed 43 too, CPU 0 GPU-h, COMPLETED 0:0: init_T_s43 vs ft_Tfrozen_s43/model — compressor and connector 0.0% of entries changed, 0.0000 of norm moved, in all five groups; decoder lora_A 83.3% / 0.0078 and lora_B 83.2% / 0.0739. With the md5 identity of compressor_state.pt + connector.pt at both seeds, the freeze is now proven three ways at both seeds (job 201186, best)
- Module-move check PASSES at seed 42 (the law's extra health bar for the frozen arm, CAMPAIGN.md:55), CPU 0 GPU-h, COMPLETED 0:0: init_T_s42 vs ft_Tfrozen_s42/model — compressor lora_A / lora_B / token_adapter and connector linear + norm_gain all changed 0.0% of their entries and moved 0.0000 of their norm; the decoder moved, lora_A 83.3% of entries / 0.0078 of its norm and lora_B 83.2% / 0.0738. Only the decoder adapter trained, as designed (job 201185, best)
- Gate 3's precondition PASSES at seed 43 as well, on HotpotQA: T-full s43 minus arm A s43, paired, n 1,500: HotpotQA at 10 paragraphs .6760 vs .5853 = +9.1 pt [+6.9, +11.2] McNemar p .000 (202 / 65; bridge +12.1, comparison -2.6); MRQA .7253 vs .7153 = +1.0 pt [-0.7, +2.7] p .284 — above 0 but its CI is not, so HotpotQA alone carries the precondition at this seed (the law needs MRQA OR HotpotQA). Seed 42 had +2.3 MRQA / +9.7 HotpotQA. Read healthy: COMPLETED 0:0 57:20 homer-019 = 1.0 GPU-h, 1,500/1,500 both sets, judge_unparseable 0, 0 'exceeds' (job 201140, best)
- GATE 3 FAILS AT SEED 42 — a frozen compressor does NOT serve text questions as well as a trained one. T-frozen s42 minus T-full s42, paired per question, Qwen3-8B rubric judge, cap 512, n 1,500 each: MRQA .7113 vs .7347 = -2.3 pt [-3.9, -0.8] McNemar p .004 (54 won / 89 lost); HotpotQA at 10 paragraphs .6293 vs .6753 = -4.6 pt [-6.3, -2.8] p .000 (61 / 130, the loss is all in the bridge questions -5.7 pt, comparison -0.3). Bar was >= -2 pt on BOTH sets with no 95% CI wholly below 0: missed on both, both CIs wholly below 0. Read itself healthy: COMPLETED 0:0 55:21 homer-011 = 0.9 GPU-h, 1,500/1,500 rows on both sets, judge_unparseable 0, 0 'exceeds' in the log (job 201139, closed)

## What went wrong
- The campaign idled 33.9 h of its 158.5 h window (21%) — with work outstanding, that is the main operational fact.
- Alert raised: no campaign job ran for .h (cap h) — held, not broken:  of i|2026-12-14.
- 3 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 196427 196428 196458.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-01-15

## Artifacts
- /beegfs/scratch/user/hdejean/pisco/expQ/201186
- /beegfs/scratch/user/hdejean/pisco/expQ/201185
- /beegfs/scratch/user/hdejean/pisco/expQ/201140
- /beegfs/scratch/user/hdejean/pisco/expQ/201138
- /beegfs/scratch/user/hdejean/pisco/expQ/200697
- /beegfs/scratch/user/hdejean/pisco/expQ/200696
- /beegfs/scratch/user/hdejean/pisco/expQ/200477
- /beegfs/scratch/user/hdejean/pisco/expQ/200476
- /beegfs/scratch/user/hdejean/pisco/expQ/199248
- /beegfs/scratch/user/hdejean/pisco/expQ/199247
- /beegfs/scratch/user/hdejean/pisco/expQ/198531
- /beegfs/scratch/user/hdejean/pisco/expQ/198524
- /beegfs/scratch/user/hdejean/pisco/expQ/196755
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_firstshot (STATE.md)
- ledger: 109 entries of this campaign — expmon ledger (linked, never pasted)
