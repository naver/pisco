# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 — 2026-12-24 23:05. Gate 0 (feasibility) is decided except its set-building step. Nothing is trained.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **Gate 0(a) PASSES — the measuring instrument is sound, at 0 GPU-hours** (unchanged from wake 1, re-verified by the
  read-only verifier). On files already on disk, `scripts/paired_judge.py` re-derives campaign slotcheck's recorded
  untrained effect (page image + page words vs page image alone) at **+5.0 pt [+2.4, +7.6], McNemar 107 won / 57 lost,
  p .000, n 1,000 paired questions** (recorded +5.0 [+2.5, +7.6], bar ±0.1 pt); the three per-source values come back
  exactly as recorded (InfoVQA +6.6, MP-DocVQA +7.5, SlideVQA +0.9); a file paired with itself gives **+0.000** on
  1,500 pairs; the blocking known positive, uncompressed decoder − `ft_P_s42` on documents, is **+17.4 pt
  [+15.1, +19.7]**, p .000 (.824 vs .650), bar ≥ +10. Evidence `expQ/textslots/gate0/instrument.txt`; inputs
  `expQ/textslots/gate0/pool_{img,imgtext}_1000.json`. Login-node CPU, no SLURM job, so no grid row.
- **Gate 0(b) is DECIDED: one transcriber — the fast one — on BOTH sides** (job **204834**, verdict `closed` in the
  grid, exit 0, 98/98 pages written, 0 empty, 10 at the 1,024-token cap). Against the recorded slow (HF) text on the
  **same 98 pages**: word overlap mean **.977** (bar ≥ .90; median 1.000; 4 pages below .8), answer present **.76 vs
  .76 = 0.0 pt** gap (bar ±3), words per page **195.4 vs 197.4 = −1.0 %** (bar ±10 %) — and pages stopped by the
  1,024-token cap **10/98 = 10.2 % vs 5/98 = 5.1 % = +5.1 pt**, which misses the ±5 pt bar tightened at wake 1 by
  **0.1 pt**. A bar is not re-read after its own data, so the law's FAIL branch is taken as written: **the vLLM
  transcriber writes both the training pages and the evaluation pages, and all three 500-question blocks are rebuilt
  from its text**. This is the conservative branch — it removes the two-program confound instead of arguing it is
  small — and the law calls it "always available and cheap". Numbers: `expQ/textslots/gate0/tx_check.{json,txt}`.
- **Speed, and the correction the verifier asked for.** This campaign's own cell measured **0.453 s per page in
  generation** at 1,003,520 px (slow path median **8.18 s/page** on the same 98 pages) → the **85,000 finetune pages
  project to ≈ 10.7 GPU-h**, under the law's 25 GPU-h stop and inside the 12 budgeted. Wake 1 wrote "well under one
  GPU-hour" from the pisco chat's job 204825 (0.17–0.26 s/page, generation only, on that set's pages): that arithmetic
  was wrong by about 5× — 85,000 × 0.17–0.26 s is 4.0–6.1 GPU-h, and this campaign's own slower measurement supersedes
  it. No BLOCKED.md: the projection clears the stop.
- **Gate 0(d) plumbing PASSES, deciding nothing else** (job **204839**, verdict `closed`, exit 0 on all three sets).
  30/30 non-empty answers in each of image / text / image+text, **0** `exceeds` errors in the log, and the slot
  arithmetic is exact: image **11,404** + text **2,412** = image+text **13,816** — the same three numbers as the
  recorded slotcheck smoke (job 192220). Read through the pointer dir `expQ/textslots/P_s42/model` →
  `expQ/rebuild/ft_P_s42/model`, so nothing was written under `expQ/rebuild`.
- **The two transcription programs use the identical prompt string** (verified again by the verifier):
  `scripts/textslots/transcribe_ft_vllm.py:17` equals `scripts/probe_mem_recall.py:34` character for character.

**Open, and running**
- **Gate 0(c), rebuilding the three question blocks — job 204869** (RUNNING on homer-008, partition gpu, A100,
  `--time 1:15:00`). The fast transcriber is writing every page of the 1,500 document questions
  (`eval_data/mm_docqa_1500_1m` rows 0–1500, `--topk 4`, stored 1,003,520 px, 1,024-token cap, same prompt) into
  `expQ/textslots/tx_eval/part_0.jsonl`. ≈ 3,750 pages at 0.453 s/page ≈ 30 minutes ≈ 0.5 GPU-h. Resumable.
- **Blocked behind one hand-off, not behind the owner:** turning that JSONL into the layout
  `scripts/slotcheck/build_text_sets.py` reads (`questions.json` + `shard0of1.json` per round) needs one new file,
  `scripts/textslots/tx_shards.py`. `CAMP_PATCH_LINES=0`, so the wake may not write it: **hand-off 73925f to the pisco
  chat**, filed this wake with the full specification. The builds (CPU) and then arm P follow immediately after.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED exit 0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt · 0.453 s/page | FAIL branch taken; `expQ/textslots/gate0/tx_check.json`, log `expQ/textslots/tx_204834.out` |
| 204839 | gate 0(d) plumbing | COMPLETED exit 0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds`, 11,404 + 2,412 = 13,816 slots | log `expQ/longdoc/eval_seq_204839.out`, results under `expQ/textslots/P_s42/eval/` |
| 204869 | gate 0(c) eval-page transcription | RUNNING (3 min at 23:05) | — | `expQ/textslots/tx_eval/part_0.jsonl`, log `expQ/textslots/tx_204869.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204825** (`tx.sbatch`, label **bigeval**, the pisco chat): the same fast transcriber on
  `eval_data/mm_docqa_5000_1m` rows 1,865–5,000. Not touched. Its speed figure (0.17–0.26 s/page, generation only) is
  **not** this campaign's number — see the correction above.
- Jobs of the live siblings `textarm` (204810, 204826–204828) and of the pisco chats share the machines. None touched.

## Owner REQUEST of 2026-12-24 22:41 — executed this wake, file deleted
The owner asked to record (not read, not launch) the repeat set that now exists for a gate-2 result between +3 and
+5 pt: **`eval_data/bigeval_docqa_imgtext_new`** = the **3,135 NEW questions** of `eval_data/mm_docqa_5000_1m`
(InfographicVQA 1,505, MP-DocVQA 1,630, never scored by a trained arm; `docs/big_document_test.md`), each page as its
image then its transcription, read with `TOPK=8 CHUNK=1 CML=256 DML=1376`; the image-only twin is the rows of
`mm_docqa_5000_1m` with the same `query_id` (reference reads
`expQ/lowrate/m_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_5000_1m.json`, jobs 204783 / 204784).
Transcriptions by job 204825 (3,128 pages, 0 empty, 365 at the 1,024-token cap), build job 204829 HEALTH OK, 727.6
slots per question, plumbing read job 204845 (20 questions, exit 0, no `exceeds`). **Nothing was launched or read for
it, and nothing may be read from it before gate 2 decides.** The owner's checkpoint before arm N stays as written.
One point the owner asked about is now answered: that set was transcribed with the **vLLM** transcriber, and gate 0(b)
has just put the vLLM transcriber on **both** sides here — so the repeat set matches this campaign's program, and the
caveat the owner asked for ("say so if gate 0(b) keeps the HF transcriber for the eval side") does not apply. It will
still be named in the one question to the owner if gate 2 lands between +3 and +5 pt.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | (a) PASS · (b) PASS→FAIL branch (one program) · (d) PASS · (c) transcription running 204869, then the builds | (c): three blocks, `query_id` sets pairwise disjoint, 1,500 of 1,500 questions, builder exit-4 health clean |
| **P. the probe** (untrained read, both seeds) | not started; waits on (c)'s sets | gate 1: image+text − image ≥ +3 pt with the CI above 0 at both seeds, and ≥ 0 pt against images at 5 tokens per slot. A stop: failing it trains nothing |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its CI below 0 |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 204834: 98 pages of 98 picked (the law said "100 pages"; the picker `tx_check.py pick` yields **98 distinct pages**
  for its 25 questions — 9 InfoVQA + 8 MP-DocVQA + 8 SlideVQA × 4 pages with two pages shared). 0 empty, 10 at the
  cap, exit 0. The traceback after `=== EXIT CODE 0 ===` is vLLM 0.19.1's shutdown message, benign — now a row in
  `known_issues.md` and a +1 on gripe d821b82b (it woke this wake as `problems`).
- 204839: 90 answers over three sets, 0 empty, 0 `exceeds`, slot arithmetic exact, three `=== EXIT CODE 0 ===`.
- GPU-hours spent by this campaign so far: **≈ 0.25 of 115** (204834 5 min, 204839 8 min, 204869 ≤ 1.25 h capped).
  Cells used: 3 of CAMP_MAX_CELLS=32. Submissions this wake: 1 of 2 allowed. Disk 1.4 T free (floor 200 G).
- `gpucap land a100 1` before the launch: yes, 8 free A100 nodes; the per-user cap on partition `gpu` left exactly 1
  slot, which this cell took for ≤ 1:15.

## Law changed this wake (recording an outcome and executing a branch; nothing relaxed)
- **Gate 0(b) in CAMPAIGN.md now carries its decision and its four numbers**, and states that a bar is not re-read
  after its data.
- **The output rule now also permits the two vLLM twins** `eval_data/slotcheck_docqa_{img,text,imgtext}_500_vl`
  (round 1) and `_500_r2vl` (round 2) beside the already-allowed `_500_r3`. The protection that rule exists for —
  the recorded `_500` and `_500_r2` are never rebuilt or overwritten — is unchanged and restated; the twins are extra
  directories, so both versions stay comparable. Without this the law's own FAIL branch could not be executed.
- **Gate 0(c) now runs the fast transcriber** (≈ 0.6 GPU-h) instead of the slow `transcribe_pages.sbatch` (≈ 4 GPU-h),
  because (b) chose one program for both sides. It gains a reported, non-deciding number: word overlap of the new text
  against the recorded text on all ≈ 2,500 pages of rounds 1–2 (gate 0(b) already decided on its 98-page sample; this
  cannot re-open it).

## Flagged, not yet a question for the owner
- **Arm T changes three training settings together with the text slots** (8 documents per row instead of 4, chunking
  on, a longer decoder prompt) because the row format forces them; the only cell that holds them fixed is arm N,
  behind the owner checkpoint. Live only at gate 2, which the owner already owns.
- **The campaign now measures the untrained effect on sets built with the fast transcriber**, not on the recorded
  slow-transcriber sets. That is what gate 1 is for (it re-measures the effect itself at both seeds), and the image
  blocks are byte-identical rows, so the identity check still ties to the recorded reads.

## Blockers / needs the owner
- None. No BLOCKED.md. The only thing outside this loop's hands is hand-off 73925f (one script, the pisco chat).
