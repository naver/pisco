# The question as `<MEM>` slots — campaign qmem

Rewritten (never appended) whenever a gate decides. Law: `campaign_qmem/CAMPAIGN.md`. Live state: `campaign_qmem/STATE.md`.

**The question (owner, 2026-12-10).** Can the question reach the decoder as `<MEM>` slots of its own — compressed
alone, the documents still compressed WITHOUT it — at no loss of judge accuracy against today's plain-text question,
and at what question rate (tokens per slot)? Only the chat template and the answer instruction stay plain text.

**Where it stands (2026-12-10 20:4x).** The feasibility gate passed: the question's slots can be added without moving
a single document slot, and training and evaluation build the same prompt. Nothing about accuracy is known yet. The
zero-shot read (no training) passed its 20-row plumbing trial; its full reads (n 1,500 per set, both seeds), the
readback probe and the 20-step finetune smoke are queued.

## Gate G0 — feasibility (job 195934, PASS; decides nothing about accuracy)

20 rows per set, built through `MultimodalFineTuningCollator` with `compress_query` off and on; start checkpoint the
seed-42 control `expQ/rebuild/ft_P_s42/model`; document rate 8 tokens per slot; `PX=1003520`.

| set | rows | (a) document slots unchanged ↑ | (b) train prompt = eval prompt ↑ | question tokens (median) | question slots at rate 4 / 8 / 16 / 32 (median) | document slots per row | slot growth at rate 8 ↓ | 20× question → × slots (bar ≥ 10) ↑ |
|---|---|---|---|---|---|---|---|---|
| finetune documents rows (`mm_ft_docpages_20k_1m_teacher`) | 20 | 20/20 | 20/20 | 12.0 | 4 / 2 / 1 / 1 | 480.1 | +0.43% | 15.5 |
| documents (`mm_docqa_1500_1m`) | 20 | 20/20 | 20/20 | 11.5 | 3.5 / 2 / 1 / 1 | 434.0 | +0.50% | 13.0 |
| photos (`mm_naturalqa_1500`) | 20 | 20/20 | 20/20 | 14.5 | 4 / 2.5 / 1.5 / 1 | 49.7 | **+7.1%** | 10.5 (the 256-token compressor cap cuts 20 × 14.5 tokens) |
| text (`text_mrqa_ood_1500`) | 20 | 20/20 | 20/20 | 11.0 | 3.5 / 2 / 1 / 1 | 56.8 | +3.5% | 15.5 |

Also: unit tests 67/67; one compressor forward on a mixed batch (documents + photo + text) gives only finite vectors
(444 with the question as slots, 437 without); longest decoder prompt 583 tokens (limit 1,024); photo finetune rows
on the one-row padding path 100/100 without the question as slots, 0/100 with it (a batch-shape difference on photos
only, written beside every photo number).

What it means for "the question as slots": the design is separable and consistent. A question costs 2 slots at rate 8
(+0.5% of a documents prompt). On photos the question adds 7.1% slots, above the law's 5% line: a photo GAIN can never
be credited to the question's form; a photo LOSS still counts. Rates 16 and 32 both give 1 slot for a median
question, so the useful rate choices are 4, 8 and 16.

**Pairing check (job 195935, PASS).** The seed-42 control re-read on the code with `compress_query` (question plain)
gives 100/100 identical predictions, slot counts and prompt lengths to campaign longread's control file on the first
100 documents rows. Files on either side of commit 251acd8 pair.

## Gate 2 — accuracy (not read yet)

One table per seed when the arm-Q reads exist: arm | model (job) | set | n pairs | judge accuracy with the question as
slots ↑ | control judge accuracy ↑ | difference (95% CI; McNemar counts; p) | seed floor | uncompressed judge accuracy ↑ |
compression rate | answers at the cap ↓ | health | verdict.

Control at the 512-token answer cap (campaign longread, health job 195859, n 1,500 each): seed 42 documents .650,
photos .686, text .718; seed 43 .646 / .679 / .719; uncompressed decoder .824 / .707 / .807.

## The rate

| question rate (tokens per slot) | question slots, documents (median) | readback, probe R ↑ | zero-shot documents ↑ | trained documents ↑ | verdict |
|---|---|---|---|---|---|
| 4 | 4 (3.5 on the eval set) | queued | — | — | — |
| 8 | 2 | queued | queued (arm A, n 1,500 per seed) | — | — |
| 16 | 1 | queued | — | — | — |
| 32 | 1 | queued | — | — | — |
