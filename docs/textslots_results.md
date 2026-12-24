# Text slots: does a page's own words, compressed beside its image, make a trained model answer better?

Campaign `textslots` (armed 2026-12-24, window to 2027-03-24). The law is `campaign_textslots/CAMPAIGN.md`; live
state is `campaign_textslots/STATE.md`. **Rewritten whole whenever a gate decides. Last rewrite: 2026-12-24, wake 2.**

**The question (owner).** Each page of a document is transcribed once, offline, by the uncompressed Qwen3.5-4B, and
those words are compressed into extra `<MEM>` slots next to the page image's own slots. With a model that was never
trained to read them this was worth **+5.0 points of judge accuracy** on documents. Does a model *trained* on pages
that carry both kinds of slots gain **at least 5 points** over today's reference finetunes at both seeds, is that gain
larger than giving the page the same number of extra *image* slots, and what does the transcription cost at indexing
time?

**Nothing is trained yet.** Gate 0 (feasibility) is the only stage that has run. Tables 2–4 are empty by design.

---

## Table 1 — gate 0, feasibility (does the instrument work, and with which transcriber?)

| check | what it measures | n | number measured | bar | verdict |
|---|---|---|---|---|---|
| 0(a) instrument: recorded effect | paired judge-accuracy difference, page image + page words − page image alone, untrained model (pt, ↑) | 1,000 paired questions | **+5.0 pt [+2.4, +7.6]**, McNemar 107 won / 57 lost, p .000 | re-derive the recorded +5.0 [+2.5, +7.6] within ±0.1 pt | **PASS** |
| 0(a) instrument: per source | same difference, per data source (pt, ↑) | 334 / 334 / 332 | InfoVQA **+6.6**, MP-DocVQA **+7.5**, SlideVQA **+0.9** | equal the recorded +6.6 / +7.5 / +0.9 | **PASS** |
| 0(a) instrument: null control | a result file paired with itself (pt) | 1,500 paired | **+0.000 [0, 0]** | exactly 0.0 | **PASS** |
| 0(a) instrument: known positive | uncompressed decoder − reference finetune `ft_P_s42`, documents (pt, ↑) | 1,500 paired | **+17.4 pt [+15.1, +19.7]**, p .000 (.824 vs .650) | ≥ +10 pt | **PASS** |
| 0(b) transcriber: word agreement | mean word overlap, fast (vLLM) vs recorded slow (HF) transcription of the same page (0–1, ↑) | 98 pages | **.977** (median 1.000; 4 pages below .80) | ≥ .90 | **PASS** |
| 0(b) transcriber: answers kept | share of questions whose answer string appears in the page text (%, ↑) | 25 questions | **76.0 vs 76.0 = 0.0 pt gap** | within ±3 pt | **PASS** |
| 0(b) transcriber: how much is written | mean words per page, fast vs slow (words, relative) | 98 pages | **195.4 vs 197.4 = −1.0 %** | within ±10 % | **PASS** |
| 0(b) transcriber: pages that run long | share of pages stopped by the 1,024-token cap (%, gap in pt) | 98 pages | **10.2 % vs 5.1 % = +5.1 pt** | within ±5 pt | **FAIL by 0.1 pt → one program on both sides** |
| 0(b) transcription speed | seconds per page at 1,003,520 pixels (s, ↓) | 98 pages | fast **0.453 s** (generation) vs slow **8.18 s** (median) | project ≤ 25 GPU-h for the 85,000 training pages | **PASS** — projects **10.7 GPU-h** |
| 0(d) plumbing: answers | non-empty answers per 30-question read, image / text / image+text sets | 3 × 30 | **30 / 30 / 30**, 0 empty, 0 `exceeds` errors | all non-empty, no prompt over the limit | **PASS** |
| 0(d) plumbing: slot arithmetic | `<MEM>` slots used, image + text vs image+text | 3 × 30 | **11,404 + 2,412 = 13,816**, difference 0 (identical to the recorded read) | exact equality | **PASS** |
| 0(c) the three question blocks | 1,500 document questions rebuilt as three disjoint 500-question blocks with the chosen transcriber | 1,500 | transcription running (job 204869) | three blocks, disjoint, 1,500 of 1,500 | open |

**In plain words.** The measuring instrument is sound: on files already on disk it reproduces the recorded +5.0-point
effect, the recorded per-source values, a true zero on a null comparison, and the +17.4-point gap between an
uncompressed decoder and today's compressed model. The fast transcriber writes nearly the same text as the slow one
(97.7 % word overlap, half the pages word for word, the same answers present, the same amount of text per page) and is
**18× faster** — but it hits the 1,024-token cap on 10 % of pages against the slow one's 5 %, 0.1 point past the bar
set before the data existed. Rather than re-read a bar after seeing it, the campaign takes the branch its own law
provides: **one transcriber, the fast one, on both the training and the evaluation side**, which removes the question
instead of arguing it. That costs about 0.5 GPU-hours to re-transcribe the evaluation pages and leaves every recorded
file untouched.

---

## Table 2 — the probe and the trained arm (documents)

No cell has run. The probe (arm P, nothing trained, both seeds) opens once the three question blocks are rebuilt; the
finetune (arm T) is funded only if the probe clears gate 1. Columns fixed now so no number arrives without its
context: arm | seed | what is compressed | n pairs | judge accuracy ↑ (%) | baseline `ft_P` ↑ (%) | difference (pt,
95 % CI, McNemar p, won / lost) | seed floor (pt) | uncompressed decoder ↑ (%) on the same questions | **gap to
uncompressed (pt) ↓, owner's 2-pt bar** | compression (8 tokens per slot, slots per page, slots per question) |
**indexing cost per page (s: transcription + compression) ↓** | answers at the 512-token cap (%) | health | verdict.

Known now for that table: the reference finetunes score **.650** (seed 42) and **.646** (seed 43) on these 1,500
document questions, the uncompressed decoder **.824**, and the untrained read of text slots used **654.5 slots per
question against 431.9** for images alone (**1.52×**). Transcription costs **0.453 s per page**.

## Table 3 — the guards (photographs, multi-passage text, HotpotQA)

No cell has run. Same columns as table 2, one row per guard per seed. A guard losing 2 points or more with its
confidence interval wholly below zero fails the arm whatever the document gain.

## Table 4 — the finetune set

No cell has run. Columns: arm | rows by source | documents per row | steps = 1 epoch | GPU-h. Planned: 28,000 rows
(20,000 document rows carrying image **then** transcription per page, plus the 8,000 unchanged photograph rows) = 1
epoch; the 85,000 page transcriptions cost ≈ 10.7 GPU-h at the measured rate.

---

### Evidence behind table 1
- Gate 0(a): `expQ/textslots/gate0/instrument.txt`, inputs `expQ/textslots/gate0/pool_{img,imgtext}_1000.json`
  (rounds 1 and 2 of `expQ/slotcheck/x_s42/eval/`, `query_id` overlap 0, same rubric judge Qwen3-8B on both sides).
  Login-node CPU, 0 GPU-h, no SLURM job.
- Gate 0(b): job **204834** (A100, 5 minutes), transcriptions `expQ/textslots/gate0/tx_vllm_100.jsonl`, comparison
  `expQ/textslots/gate0/tx_check.json`, log `expQ/textslots/tx_204834.out`. Recorded slow-path text:
  `expQ/slotcheck/transcribe/shard?of4.json`.
- Gate 0(d): job **204839** (gpu-be, 8 minutes), log `expQ/longdoc/eval_seq_204839.out`, results under
  `expQ/textslots/P_s42/eval/` (read through a pointer directory, so the recorded model directory is untouched).
- Gate 0(c): job **204869** running, `expQ/textslots/tx_eval/part_0.jsonl`.
