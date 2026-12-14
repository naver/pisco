# Campaign lowrate — question for the law (owner, 2026-12-14)

**Question (owner, pisco chat 2026-12-14):** for long documents, do more `<MEM>` slots help? Read today's models at a
LOWER compression rate — fewer tokens per slot, so more slots: rate 4 and rate 2 ("20 means rate = 2") instead of the
trained rate 8 — **at inference only, no training**, on long documents, and see how accuracy behaves with length.
Lower rates were never tested on long documents; on 4-page documents they were tested only inside a finetune (rate 4:
+3.4 / −2.2 pt, not replicated; rate 2 on an older model: no gain; dense pages −7.5 pt). An untrained rate-4 re-read
of the one answer page gained +6.3 / +4.9 pt (campaign probes arm G, jobs 188590 / 188591). Against more slots: on
40 pages, keeping only the most-attended eighth of the slots gained +2.5 / +3.8 pt (campaign longdoc arm U).

## Models and data (all exist; nothing to build or train)
- Models: the fp32 control finetunes `expQ/rebuild/ft_P_s42/model`, `expQ/rebuild/ft_P_s43/model` (trained at rate 8,
  spread layout, stride 8). Both seeds: an effect under ~3 pt needs two.
- Sets: `eval_data/longdoc_pages_1500_p10` and `eval_data/longdoc_pages_1500_p40` (1,407 questions each: 10 / 40
  consecutive pages of one PDF, LongDocURL), and the house documents `eval_data/mm_docqa_1500_1m` (4 pages) as the
  short-document guard.
- Rate-8 references (recorded by campaign longread, cap 512): `expQ/longread/ctl_P_s4{2,3}/eval/
  mm_docqa_pisco_k1000_px1003520_cml1024_mnt512_longdoc_pages_1500_p{10,40}.json` (control s42 .505 / .419, s43
  .514 / .444) and the house documents files of the same dirs (.650 / .646). Uncompressed on the same questions:
  .672 / .659 (10 / 40 pages), .824 (house).
- Read regime of the references: `eval_mm_4b.sh` with TOPK=1000, PX=1003520, CML=1024, MNT=512; the rate goes in as
  the 5th argument (IMAGE_RATE → `--image_compr_rate`). Raise DML (decoder prompt limit) as needed: at rate 2,
  40 pages ≈ 19,000 slots.

## Arms (one variable: the inference rate)
- rate 4 and rate 2, at 10 pages, 40 pages, and 4-page house documents, both seeds; paired per question against the
  rate-8 file of the same model and set (`scripts/paired_judge.py`).
- Feasibility first: 20-question trial per cell (prompt length, GPU memory, time per question); rate 2 at 40 pages
  only if it fits one A100 80 GB within 3× the rate-8 time per question; otherwise drop that cell and say why.
- Same code on both sides: re-read rate 8 on the first 100 questions of each long set with today's code; pair with
  the recorded files only if answers are identical, else re-read rate 8 in full.

## What decides
Reported, not a training decision: rate − rate 8 per set and seed (judge accuracy, 95% CI, McNemar), slots per
question, share of answers at the cap, and the length pattern (does the rate-4/2 gain grow or shrink from 4 to 10 to
40 pages). The owner reads it to decide whether a model TRAINED at rate 4 or 2 (≈ 60 GPU-h, a new chain from stage 1)
is worth a round. Suggested reading, fixed in advance: a gain ≥ +3 pt with CI above 0 at both seeds on 10 AND 40
pages → a trained low-rate chain is worth proposing; a gain at 10 pages but a loss at 40 → the decoder must be trained
to read many slots before more slots can pay; no gain anywhere → more slots is not the lever.

## Rules
Inference only, no training, no code change to training or eval files (owner rule, `CLAUDE.md`). Budget: ≈ 25 GPU-h
(owner's go 2026-12-14; first estimate 5 GPU-h was before counting both seeds and rate 2 at 40 pages — the law states
the measured number after the trials). Live sibling campaigns: firstshot (stage-2 data, running), longread, qmem,
instr (waiting on the owner): keep off their files and jobs.
