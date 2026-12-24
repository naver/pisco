# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 — 2026-12-24 23:40. **Gate 0 (feasibility) is passed on every check that has run; two of its three evaluation
blocks are built.** Nothing is trained, nothing has been read by a model since the plumbing check.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0(a) PASSES — the measuring instrument is sound, at 0 GPU-hours.** On files already on disk
  `scripts/paired_judge.py` re-derives campaign slotcheck's recorded untrained effect (page image + page words vs page
  image alone) at **+5.0 pt [+2.4, +7.6], McNemar 107 won / 57 lost, p .000, n 1,000 paired questions** (recorded
  +5.0 [+2.5, +7.6]); the three per-source values come back exactly as recorded (InfoVQA +6.6, MP-DocVQA +7.5,
  SlideVQA +0.9); a file paired with itself gives **+0.000** on 1,500 pairs; the blocking known positive, uncompressed
  decoder − `ft_P_s42` on documents, is **+17.4 pt [+15.1, +19.7]**, p .000 (.824 vs .650), bar ≥ +10. Evidence
  `expQ/textslots/gate0/instrument.txt`. Login-node CPU, no SLURM job, so no grid row.
- **Gate 0(b) is DECIDED: one transcriber — the fast one — on BOTH sides** (job **204834**, `closed`). Against the
  recorded slow (HF) text on the same 98 pages: word overlap **.977** (bar ≥ .90), answer present **.76 vs .76 =
  0.0 pt** (bar ±3), words per page **−1.0 %** (bar ±10 %) — and pages stopped by the 1,024-token cap **10/98 vs 5/98
  = +5.1 pt**, missing the ±5 pt bar by 0.1. A bar is not re-read after its own data, so the law's FAIL branch was
  taken: the fast transcriber writes both sides and all three blocks are rebuilt from its text.
- **Gate 0(d) plumbing PASSES, deciding nothing else** (job **204839**, `closed`): 30/30 non-empty answers in each of
  image / text / image+text, **0** `exceeds`, slots image **11,404** + text **2,412** = image+text **13,816**, the
  same three numbers as the recorded slotcheck smoke (job 192220). Read through the pointer dir
  `expQ/textslots/P_s42/model`, so nothing was written under `expQ/rebuild`.
- **Gate 0(c), the evaluation pages: transcribed, healthy, and 44× cheaper than the slow program** (job **204869**,
  `closed`, exit 0, 10:28 on one A100 = **0.17 GPU-h**): **2,051** distinct pages of the 1,500 document questions,
  **0 empty**, 163 (7.9 %) at the 1,024-token cap, **0.163 s/page** generation / **0.185 s/page** wall.
  **Correction to wake 2:** that rate, measured on 2,051 pages rather than 98, re-projects the 85,000 finetune pages
  to **4.4 GPU-h**, not 10.7 — far under the law's 25 GPU-h stop and under the 12 budgeted.
- **Gate 0(c), the same text as the slow program on the WHOLE population — reported, decides nothing.** The new fast
  text against the recorded slow text on **every one of the 2,520 pages** of blocks 1–2: word overlap mean **.980**,
  median **1.000**, 61 pages (2.4 %) below .80; words per page **−0.4 %** (202.8 vs 203.7 and 205.0 vs 205.7). The
  98-page sample of gate 0(b) holds on the full population. `expQ/textslots/gate0/tx_overlap_full.json` (stdlib
  `python3` on 4 MB of JSON, no job, 0 GPU-h).
- **Gate 0(c), the three question blocks: built and disjoint** (jobs **204879 / 204880 / 204881**, the pisco chat's
  hand-off delivery, exit 0): 500 questions each, **1,268 / 1,252 / 1,277** pages, **0 missing, 0 empty**, at the cap
  9.6 / 9.7 / 10.1 %, words per page 195.4 / 198.0 / 196.6. The three `query_id` sets share **0** questions pairwise
  and cover 1,500 of 1,500; blocks 1 and 2 match the recorded slotcheck blocks exactly (500 shared with their own,
  0 with the other). Layout `expQ/textslots/smoke/shards/tx_vl_r{1,2,3}/`.
- **Gate 0(c), two of the three evaluation set triples BUILT and healthy** (jobs **204887 / 204888**, `closed`,
  2 minutes of CPU each, **0 GPU-h**): `eval_data/slotcheck_docqa_{img,text,imgtext}_500_vl` and `…_500_r2vl`,
  **500 rows per set**, 0 empty, `cut − cut_boundary` = **0**, slots per question **430.4 + 221.7 = 652.1** (block 1)
  and **431.9 + 222.3 = 654.2** (block 2) — image + text = image+text **exactly** — and max prompt + 256 = 1,361 /
  1,348, inside the 2,048 bar. **Identity against the recorded HF build of block 2** (hard rule 7): recorded slots
  431.9 / 222.6 / 654.5 vs **431.9 / 222.3 / 654.2** now (−0.3 slot on the text side), answer string present 454/500
  recorded vs **449/500** now (−1.0 pt, inside gate 0(b)'s ±3 pt bar on 5× the sample), and the `dml.txt` of all six
  sets equals the recorded one **to the token**. The recorded `_500` / `_500_r2` dirs were not touched.

**Open, nothing running**
- **Block 3's evaluation sets are not built yet**, and the probe (arm P) has not started. Both were ready to launch
  this wake; the law's cap of **2 submissions per wake** was spent on blocks 1 and 2 (the two cells finished in
  2 minutes each, so the cap, not the compute, is the pacing). Nothing is waiting on a job, a file or the owner:
  the next wake launches them.

## What the next wake launches (both ready, nothing blocks them)
1. **Block 3's sets** — `expmon launch --exp textslots --stage G0c --time 0:30:00 --exclude='homer-[005-009]'
   scripts/textslots/cpu.sbatch build_text_sets_r3.py --tx_dir
   /beegfs/scratch/user/hdejean/pisco/expQ/textslots/smoke/shards/tx_vl_r3 --n_shards 1 --round 3 --tag _r3 --out
   /beegfs/scratch/user/hdejean/pisco/expQ/textslots/textsets_vl_r3` (the wrapper, not the plain builder: the stock
   picker's assert stops on a third block — see `known_issues.md`). Smoke-tested end to end at n = 30 by the pisco
   chat (job 204882, exit 0, `ok=True`). Same health bars as 204887 / 204888.
2. **Arm P seed 42, the probe** — one job through `scripts/longdoc/eval_seq.sbatch`, `--dependency afterok` on (1),
   holding all its cells: the three image+text sets (`_vl`, `_r2vl`, `_r3`, `TOPK=8 CHUNK=1 CML=256`, `DML` = each
   set's own `dml.txt`: 1361 / 1348 / block 3's), the three image sets as the paired baseline, block 1's image set
   re-read as the identity check against the recorded file, and the slot-matched image read at 5 tokens per slot.
   Measured sizing: the recorded 3 × 500-question read took **36:49** (job 192223), so `--time 2:30:00`.
   Seed 43 follows in the wake after (the cap again).

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED exit 0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED exit 0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds`, 11,404 + 2,412 = 13,816 | log `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED exit 0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.185 s/page wall, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots, dml 839/862/1361 | `eval_data/…_500_vl`, audit `expQ/textslots/textsets_vl_r1/audit.json` |
| 204888 | gate 0(c) block-2 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots, dml 834/863/1348 | `eval_data/…_500_r2vl`, audit `expQ/textslots/textsets_vl_r2/audit.json` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204879 / 204880 / 204881 / 204882** (`scripts/textslots/cpu.sbatch`, label `textslots_prep`, the pisco chat):
  hand-off **73925f** delivered — `scripts/textslots/tx_shards.py` + `build_text_sets_r3.py`, the three block layouts
  and the round-3 smoke. Their output is used as it is; the hand-off is closed with the chat's own note.
- **204825** (`tx.sbatch`, label `bigeval`): the same fast transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204826–204828) and of the pisco chats share the machines. None touched.

## Owner REQUEST of 2026-12-24 23:20 — executed this wake, file deleted
The owner (pisco chat, asked "should the text-slots campaign also report under the new bar", answered "4. yes") added
a **second, clearly labelled reporting line at gate 2 that decides nothing in this law**. Written into CAMPAIGN.md as
such: this campaign's bars, gates, stop rules and the owner checkpoint before arm N are unchanged, and the +5-pt
two-seed bar still decides here. Beside it, at gate 2, the wake also reports arm T − its control under the owner's new
rule for future campaigns (**pooled two-seed difference ≥ +2 pt, both seeds positive**) on (a) the law's 1,500
document questions, (b) the repeat set `eval_data/bigeval_docqa_imgtext_new` (3,135 new questions, `TOPK=8 CHUNK=1
CML=256 DML=1376`; control reads already on disk, jobs 204783 / 204784) — **read at both seeds in EVERY case**, which
replaces wake 2's "only if gate 2 lands between +3 and +5 pt" — and (c) the pooled 4,635 questions, each with its
95 % interval, each seed's sign and a plain pass / does-not-pass. **The budget answer the owner asked for: the two
extra reads FIT.** ≈ 1.0–1.6 GPU-h each (the same chain read 5,000 questions at cap 512 with the judge in 1.49 / 1.53
GPU-h, jobs 204783 / 204784; scaled by 3,135/5,000 questions × 728/431 slots per question) = **≈ 3.2 GPU-h for the
pair**, against **≈ 13 GPU-h of measured slack** in round 1 (gate 0 has spent 0.41 of its 6; the 85,000 finetune pages
now project to 4.4 GPU-h instead of 12). Nothing was launched or read for it. `eval_data/mm_docqa_5000_1m` is
untouched, and the balanced slide version being built beside it is another loop's concern.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | (a) PASS · (b) PASS → FAIL branch (one program) · (d) PASS · (c) transcription + layout + 2 of 3 set triples PASS, block 3 left | (c) closes when block 3's sets build clean: 500 rows per set, `cut − cut_boundary` 0, image + text = image+text slots, dml + 256 ≤ 2,048 |
| **P. the probe** (untrained read, both seeds) | not started; every input but block 3 is on disk | gate 1: image+text − image ≥ +3 pt with the CI above 0 at both seeds, and ≥ 0 pt against images at 5 tokens per slot. A stop: failing it trains nothing |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its CI below 0; plus the owner's second reporting line above |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 204869: 2,051/2,051 pages, 0 empty, 163 at the cap, exit 0. The traceback after `=== EXIT CODE 0 ===` is vLLM
  0.19.1's benign shutdown message — already a row in `known_issues.md` and a +1 on gripe d821b82b; it is what raised
  the standing `problems` ✗ this wake, and the cell's verdict closes it.
- 204887 / 204888: exit 0, `ok=True`, 500 rows in each of 6 sets, 0 empty, cut − cut_boundary 0, slot arithmetic exact
  to 0.0 slots, dml identical to the recorded build.
- GPU-hours spent by this campaign so far: **0.41 of 115** (204834 0.09 + 204839 0.14 + 204869 0.17; the four CPU
  cells used none). Cells used: **5 of 32**. Submissions this wake: **2 of 2**. Disk 1.3 T free (floor 200 G).

## Law changed this wake (one owner addition and one recorded outcome; nothing relaxed)
- **Gate 2 gained the owner's second reporting line** (above), marked in CAMPAIGN.md as deciding nothing, with the
  budget arithmetic that shows the two extra reads fit.
- **`eval_data/mm_docqa_5000_1m` is named as untouched by this campaign**, per the same REQUEST.

## Blockers / needs the owner
- None. No BLOCKED.md. Hand-off 73925f is delivered and closed; nothing is waiting on another loop.
