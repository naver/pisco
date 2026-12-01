# Campaign report — longdoc (2026-12-01 19:32)
Successor of campaign 'longchunk' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_longchunk/REPORT.md). Open at hand-off: pt_text_4b_long.sh — job 189693 CANCELLED, no verdict. (REPORT.md is not written yet; REPORT.json carries the same Settled list. 189693 belongs to longchunk and was stopped by the owner on 2026-11-16: never verdict it or relaunch it here.)
window 2026-11-17 → 2026-12-01 (until 2027-02-14) · 709 ticks · 45 wakes (3 rc≠0) · 98.3 GPU-h over 101 runs (SLURM only; off-cluster compute: expmon probe <jid> card_h=<hours>)
⚠ The campaign idled 132.3 h of its 354.2 h window (37%) — with work outstanding, that is the main operational fact.

## Where this leaves the question
**Settled**
- no repeat by the size rule: build FAILED 2:0 at 3:22 (homer-018) by design, MMLongBench-Doc keeps 282 usable questions on 52 docs < 300 floor (drops: pdf under 40 pages 491, unanswerable 242, evidence span > 8 53, no evidence 9, outside pdf 5; 1,091 Q / 135 docs, mi_phone.pdf skipped HTTP 416). Not a download artefact: mi_phone holds 9 Q, at most 7 usable (HF datasets-server rows) -> at most 289 < 300. No set written — job 194603, closed
- build failed (FAILED 1:0, 0:40 on homer-020): huggingface_hub consistency check, documents/mi_phone.pdf served at 31,841,340 bytes vs hub record 24,877,442 (curl HEAD reproduces it: deterministic, not transient). Fix in build_mmlb.py 54c3aef6: per-file download, a mismatching PDF is skipped and its questions dropped — job 194566, closed
- launch fault: afterok on failed build 194566, DependencyNeverSatisfied; cancelled by the wake (expmon kill), never ran — jobs 194567-194569 (3 cells), closed
- health OK: arm J project-prompt re-judge of the 6 U/P files, 6 x 1407 rows, unparseable 0 in each, rubric column kept as judge_rubric (= original judge), COMPLETED 0:0 5:16 homer-014. D project: s42 +1.8 [-0.9,+4.5] 157/136 p .24, s43 +3.8 [+0.9,+6.6] 200/152 p .012; P project: s42 -0.4 [-1.4,+0.6], s43 -0.1 [-0.8,+0.6] — job 193645, closed
- health OK: arm U R s43 pages p40 eighth; 1407/1407 judged, unparseable 0, at cap 28 (1.99%), mems ratio 815,874/6,757,206 = .121 (eighth by design, = s42 twin); homer-014, COMPLETED 0:0 3:13, model.py 2a1cc007. eighth - plain p40 +3.8 [+1.9,+5.9] McNemar 136/82 (.461 vs 192364 .422). D s43 = +3.3 [+0.8,+6.0] sign 173/135 p .035 — job 193608, closed
- health OK: arm U R s43 pages p10 eighth; 1407/1407 judged, unparseable 0, at cap 0.78%, mems ratio .121 (eighth by design); homer-014, COMPLETED 0:0 1:11, model.py 2a1cc007. eighth - plain p10 +0.5 [-1.4,+2.3] 91/84; D s43 waits for 193608 (p40) — job 193607, closed
- … 84 more

**Open, and running**
- (none)

## Arms
| arm | job | state | GPU-h | verdict | headline (last verdict, else latest probe) |
|---|---|---|---|---|---|
| audit.sbatch | 191145 | CANCELLED | 0.0 | closed | cancelled before start: asked 16 CPUs, no allowed gpu-be node had 16 idle; resub |
| audit.sbatch | 191146 | COMPLETED | 0.0 | closed | plumbing smoke of the arm-A audit (12 rows per variant): runs clean, counts matc |
| audit.sbatch | 191147 | COMPLETED | 0.0 | closed | arm A full audit PASS: health docs_p4 <MEM> total 646,042 = expected; 0 errors o |
| kind=eval_mm mode=pisco ckpt=t_c256_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=451584 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 | 191148 | COMPLETED | 0.3 | closed | off-regime: ran at PX=451584 (the wake omitted --env PX=1003520; the plain pairs |
| kind=eval_mm mode=pisco ckpt=t_l1024_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=451584 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 | 191149 | COMPLETED | 0.3 | closed | off-regime: ran at PX=451584 (the wake omitted --env PX=1003520; the plain pairs |
| kind=eval_mm mode=pisco ckpt=t_c256_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=451584 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 | 191150 | COMPLETED | 0.3 | closed | off-regime: ran at PX=451584 (the wake omitted --env PX=1003520; the plain pairs |
| kind=eval_mm mode=pisco ckpt=t_l1024_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=451584 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 | 191151 | COMPLETED | 0.3 | closed | off-regime: ran at PX=451584 (the wake omitted --env PX=1003520; the plain pairs |
| kind=eval_mm mode=pisco ckpt=t_c256_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 PX=1003520 | 191152 | COMPLETED | 0.3 | closed | gold-only locate half decided: healthy (n=1,500, judge every row, unparseable 0, |
| kind=eval_mm mode=pisco ckpt=t_l1024_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 PX=1003520 | 191153 | COMPLETED | 0.3 | closed | gold-only locate half decided: healthy (n=1,500, judge every row, unparseable 0, |
| kind=eval_mm mode=pisco ckpt=t_c256_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 PX=1003520 | 191154 | COMPLETED | 0.3 | closed | gold-only locate half decided: healthy (n=1,500, judge every row, unparseable 0, |
| kind=eval_mm mode=pisco ckpt=t_l1024_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=none answer_style=brief gold_only=1 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 GOLD=1 PX=1003520 | 191155 | COMPLETED | 0.3 | closed | gold-only locate half decided: healthy (n=1,500, judge every row, unparseable 0, |
| kind=eval_mm mode=pisco ckpt=t_c256_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=route1 answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 RAW=route1 | 191165 | COMPLETED | 0.5 | closed | picked-page-raw locate half decided: healthy (n=1,500, judge every row, unparsea |
| kind=eval_mm mode=pisco ckpt=t_l1024_s42 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=route1 answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 RAW=route1 | 191166 | COMPLETED | 0.5 | closed | picked-page-raw locate half decided: healthy (n=1,500, judge every row, unparsea |
| kind=eval_mm mode=pisco ckpt=t_c256_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=route1 answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 RAW=route1 | 191167 | COMPLETED | 0.5 | closed | picked-page-raw locate half decided: healthy (n=1,500, judge every row, unparsea |
| kind=eval_mm mode=pisco ckpt=t_l1024_s43 data=mm_docqa_1500_1m limit=all image_rate=ckpt topk=4 max_pixels=1003520 merged=0 samples_per_q=0 raw_policy=route1 answer_style=brief gold_only=0 mem_quant=none extra_distractors=0 rank=none drop=0 keep_ranked=0 PX=1003520 RAW=route1 | 191168 | COMPLETED | 0.5 | closed | picked-page-raw locate half decided: healthy (n=1,500, judge every row, unparsea |
| mem_recall.sbatch | 191169 | COMPLETED | 1.4 | closed | port validation PASS: 360/360 pages byte-identical to the legacy probe, word rec |
| mem_recall.sbatch | 191170 | COMPLETED | 1.8 | closed | transcription reference: uncompressed Qwen3.5-4B, 501 gold pages of mm_docqa_150 |
| mem_recall.sbatch | 191171 | COMPLETED | 0.1 | closed | plumbing PASS: the stride-aware transcription port runs on a stride-8 stage-2 mo |
| ae_nll.sbatch | 191172 | COMPLETED | 0.1 | closed | plumbing PASS: stage-1 autoencoding probe runs on both stage-1 text models (stri |
| ae_nll.sbatch | 191218 | COMPLETED | 0.3 | closed | stage-1 AE probe, 500 held-out MS MARCO docs, nats/token (lower better), d = L10 |
| … 81 more | | | | | |

## Findings (from verdicts, not prose)
- no repeat by the size rule: build FAILED 2:0 at 3:22 (homer-018) by design, MMLongBench-Doc keeps 282 usable questions on 52 docs < 300 floor (drops: pdf under 40 pages 491, unanswerable 242, evidence span > 8 53, no evidence 9, outside pdf 5; 1,091 Q / 135 docs, mi_phone.pdf skipped HTTP 416). Not a download artefact: mi_phone holds 9 Q, at most 7 usable (HF datasets-server rows) -> at most 289 < 300. No set written (job 194603, closed)
- build failed (FAILED 1:0, 0:40 on homer-020): huggingface_hub consistency check, documents/mi_phone.pdf served at 31,841,340 bytes vs hub record 24,877,442 (curl HEAD reproduces it: deterministic, not transient). Fix in build_mmlb.py 54c3aef6: per-file download, a mismatching PDF is skipped and its questions dropped (job 194566, closed)
- launch fault: afterok on failed build 194566, DependencyNeverSatisfied; cancelled by the wake (expmon kill), never ran (jobs 194567-194569, closed)
- health OK: arm J project-prompt re-judge of the 6 U/P files, 6 x 1407 rows, unparseable 0 in each, rubric column kept as judge_rubric (= original judge), COMPLETED 0:0 5:16 homer-014. D project: s42 +1.8 [-0.9,+4.5] 157/136 p .24, s43 +3.8 [+0.9,+6.6] 200/152 p .012; P project: s42 -0.4 [-1.4,+0.6], s43 -0.1 [-0.8,+0.6] (job 193645, closed)
- health OK: arm U R s43 pages p40 eighth; 1407/1407 judged, unparseable 0, at cap 28 (1.99%), mems ratio 815,874/6,757,206 = .121 (eighth by design, = s42 twin); homer-014, COMPLETED 0:0 3:13, model.py 2a1cc007. eighth - plain p40 +3.8 [+1.9,+5.9] McNemar 136/82 (.461 vs 192364 .422). D s43 = +3.3 [+0.8,+6.0] sign 173/135 p .035 (job 193608, closed)

## What went wrong
- The campaign idled 132.3 h of its 354.2 h window (37%) — with work outstanding, that is the main operational fact.
- 3 of 45 LLM wakes returned rc≠0.
- Alert raised: last push FAILED (push_rc=, behind ) — git -C /beegfs/scratc|2026-11-17.
- Alert raised: commit(s) unpushed for >h — push or it didn't happen (git -|2026-11-17.
- Alert raised: no campaign job ran for .h (cap h) — held, not broken:  of i|2026-11-25.
- Alert raised: expmon daemon not running (the tick resubmits it; if this pe|2026-11-27.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-11-27.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-11-28.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-11-29.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-11-30.
- Alert raised: crontab has no 'campaign tick' line — the loop is not armed |2026-12-01.
- 1 tick(s) could not push the campaign state.
- 5 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 191308 191517 193533 194566 194603.

## Left, and what it costs
- 0 arm(s) without a verdict
- window: until 2027-02-14

## Artifacts
- (no best/runner-up run yet)
- campaign dir: /beegfs/scratch/user/hdejean/pisco/campaign_longdoc (STATE.md)
- ledger: 206 entries of this campaign — expmon ledger (linked, never pasted)
