# Text slots: does a page's own words, compressed beside its image, make a trained model answer better?

Campaign `textslots` (armed 2026-12-24, window to 2027-03-24). The law is `campaign_textslots/CAMPAIGN.md`; live
state is `campaign_textslots/STATE.md`. **Rewritten whole whenever a gate decides. Last rewrite: 2026-12-25, wake 4 — gate 0 is COMPLETE.**

**The question (owner).** Each page of a document is transcribed once, offline, by the uncompressed Qwen3.5-4B, and
those words are compressed into extra `<MEM>` slots next to the page image's own slots. With a model that was never
trained to read them this was worth **+5.0 points of judge accuracy** on documents. Does a model *trained* on pages
that carry both kinds of slots gain **at least 5 points** over today's reference finetunes at both seeds, is that gain
larger than giving the page the same number of extra *image* slots, and what does the transcription cost at indexing
time?

**Nothing is trained yet.** Gate 0 (feasibility) has PASSED in full. The probe (arm P, nothing trained) is now running its first cell. Tables 2–4 are empty by design.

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
| 0(b) transcription speed | seconds per page at 1,003,520 pixels (s, ↓) | 98 pages, then **2,051 pages** | fast **0.453 s** on 98 pages, **0.163 s** generation / **0.185 s** wall on 2,051 pages (the larger run supersedes) vs slow **8.18 s** (median) | project ≤ 25 GPU-h for the 85,000 training pages | **PASS** — projects **4.4 GPU-h** (was 10.7 from the small sample) |
| 0(d) plumbing: answers | non-empty answers per 30-question read, image / text / image+text sets | 3 × 30 | **30 / 30 / 30**, 0 empty, 0 `exceeds` errors | all non-empty, no prompt over the limit | **PASS** |
| 0(d) plumbing: slot arithmetic | `<MEM>` slots used, image + text vs image+text | 3 × 30 | **11,404 + 2,412 = 13,816**, difference 0 (identical to the recorded read) | exact equality | **PASS** |
| 0(c) evaluation pages transcribed | pages of the 1,500 document questions written by the chosen (fast) transcriber | 2,051 distinct pages | **2,051 written, 0 empty, 163 (7.9 %) at the 1,024-token cap** | pages written = pages expected, empty ≤ 2 % | **PASS** (job 204869, 10 min, 0.17 GPU-h) |
| 0(c) same text as the slow program, whole population | word overlap of the new fast text against the recorded slow text on **every** page of blocks 1–2 (0–1, ↑) | 2,520 pages | **.980** (median 1.000; 61 pages = 2.4 % below .80); words per page **−0.4 %** | reported, decides nothing | confirms 0(b)'s 98-page sample |
| 0(c) the three question blocks | 1,500 document questions laid out as three disjoint 500-question blocks | 3 × 500 | **500 / 500 / 500 questions, 1,268 / 1,252 / 1,277 pages, 0 missing, 0 empty**; question overlap between any two blocks **0 / 0 / 0**, union **1,500 of 1,500**; the three blocks' pages union to **2,051** = the pages transcribed | three blocks, disjoint, 1,500 of 1,500 | **PASS** (jobs 204879–204881; counted in `expQ/textslots/gate0/block_disjoint.json`) |
| 0(c) the three evaluation sets built | `eval_data/slotcheck_docqa_{img,text,imgtext}_500_{vl,r2vl,r3}` | 9 sets, 500 rows each | **all nine built, 0 empty, `cut − cut_boundary` = 0 everywhere**; slots per question image + text = image+text **exactly** in each block (430.4 + 221.7 = 652.1 · 431.9 + 222.3 = 654.2 · 429.8 + 228.9 = 658.7); longest decoder prompt + 256 = **1,361 / 1,348 / 1,344**; answer string present in the page text 426 / 449 / 438 of 500 | builder exit 0 (its own exit-4 health), `cut − cut_boundary` = 0, image + text = image+text slots, prompt + 256 ≤ 2,048 | **PASS** (jobs 204887 / 204888 / 204942, 2 min of CPU each, 0 GPU-h) |

**In plain words.** The measuring instrument is sound: on files already on disk it reproduces the recorded +5.0-point
effect, the recorded per-source values, a true zero on a null comparison, and the +17.4-point gap between an
uncompressed decoder and today's compressed model. The fast transcriber writes nearly the same text as the slow one —
98 % word overlap on **all 2,520 pages** that both programs have written, half of them word for word, the same answers
present, the same amount of text per page (−0.4 %) — and is **44× faster** (0.185 vs 8.18 seconds per page). It does
hit the 1,024-token cap on 10 % of pages against the slow one's 5 %, 0.1 point past the bar set before the data
existed. Rather than re-read a bar after seeing it, the campaign takes the branch its own law provides: **one
transcriber, the fast one, on both the training and the evaluation side**, which removes the question instead of
arguing it. That cost **0.17 GPU-hours** to re-transcribe all 2,051 evaluation pages, and leaves every recorded file
untouched. The same measurement cuts the price of the training side: transcribing the 85,000 finetune pages now costs
about **4.4 GPU-hours**, not the 12 budgeted.

**Gate 0 is now complete.** All nine evaluation sets are built from that one transcriber, the three 500-question blocks share no question and cover all 1,500, and in every block the image slots plus the text slots add up to the image+text slots exactly — the arithmetic the whole comparison rests on. Total cost of the feasibility stage: **0.41 GPU-hours of the 6 budgeted**. Nothing has stopped the campaign, so the probe may now read.

---

## Table 2 — the probe and the trained arm (documents)

No result yet. The probe (arm P, nothing trained, both seeds) is open: its first cell — the **slot-matched control**, the reference finetune reading the same 1,500 questions with its *image* slots at 5 tokens per slot instead of 8 (1.6× the slots, so at least as many as the text-slot condition uses) — is running (job 204943, seed 42). The image and image+text reads of the three blocks follow. The finetune (arm T) is funded only if the probe clears gate 1. Columns fixed now so no number arrives without its
context: arm | seed | what is compressed | n pairs | judge accuracy ↑ (%) | baseline `ft_P` ↑ (%) | difference (pt,
95 % CI, McNemar p, won / lost) | seed floor (pt) | uncompressed decoder ↑ (%) on the same questions | **gap to
uncompressed (pt) ↓, owner's 2-pt bar** | compression (8 tokens per slot, slots per page, slots per question) |
**indexing cost per page (s: transcription + compression) ↓** | answers at the 512-token cap (%) | health | verdict.

Known now for that table: the reference finetunes score **.650** (seed 42) and **.646** (seed 43) on these 1,500
document questions, the uncompressed decoder **.824**, and the untrained read of text slots used **654.5 slots per
question against 431.9** for images alone (**1.52×**). Transcription costs **0.185 s per page** (wall, one A100).

**A second line at gate 2, on the owner's request of 2026-12-24 — it reports, it decides nothing here.** This
campaign is still decided by its own bar (at least +5 points at both seeds). Beside it, the result will also be stated
under the owner's new rule for future campaigns — *pooled difference of the two seeds at least +2 points, both seeds
positive* — on three sets of questions: the law's 1,500 document questions, the 3,135 **new** questions of
`eval_data/bigeval_docqa_imgtext_new` (read at both seeds in every case, against control reads already on disk), and
the 4,635 pooled. Each with its 95 % interval, each seed's sign, and a plain pass / does-not-pass. The two extra reads
cost about 3.2 GPU-hours and fit inside the budget without cutting anything.

## Table 3 — the guards (photographs, multi-passage text, HotpotQA)

No cell has run. Same columns as table 2, one row per guard per seed. A guard losing 2 points or more with its
confidence interval wholly below zero fails the arm whatever the document gain.

## Table 4 — the finetune set

No cell has run. Columns: arm | rows by source | documents per row | steps = 1 epoch | GPU-h. Planned: 28,000 rows
(20,000 document rows carrying image **then** transcription per page, plus the 8,000 unchanged photograph rows) = 1
epoch; the 85,000 page transcriptions cost ≈ **4.4 GPU-h** at the measured rate.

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
- Gate 0(c): job **204869** (A100, 10 minutes), `expQ/textslots/tx_eval/part_0.jsonl`, log
  `expQ/textslots/tx_204869.out`; block layout jobs **204879 / 204880 / 204881**
  (`expQ/textslots/smoke/shards/tx_vl_r{1,2,3}/stats.json`), round-3 builder smoke job **204882**;
  whole-population word overlap `expQ/textslots/gate0/tx_overlap_full.json`; block disjointness
  `expQ/textslots/gate0/block_disjoint.json`; set builds **204887 / 204888 / 204942**
  (`expQ/textslots/cpu_204887.out`, `cpu_204888.out`, `cpu_204942.out`; audits `expQ/textslots/textsets_vl_r{1,2,3}/audit.json`).
