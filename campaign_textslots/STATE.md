# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 5 — 2026-12-25 01:35. **The probe has its first number, and its two main cells are running at both seeds.**
Gate 0 stays closed and passed. Nothing is trained, and nothing will be until gate 1 decides.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0(a) PASSES — the measuring instrument is sound, at 0 GPU-hours.** On files already on disk
  `scripts/paired_judge.py` re-derives campaign slotcheck's recorded untrained effect (page image + page words vs page
  image alone) at **+5.0 pt [+2.4, +7.6], McNemar 107 won / 57 lost, p .000, n 1,000 paired questions** (recorded
  +5.0 [+2.5, +7.6]); the three per-source values come back exactly as recorded (InfoVQA +6.6, MP-DocVQA +7.5,
  SlideVQA +0.9); a file paired with itself gives **+0.000** on 1,500 pairs; the blocking known positive, uncompressed
  decoder − `ft_P_s42` on documents, is **+17.4 pt [+15.1, +19.7]**, p .000 (.824 vs .650), bar ≥ +10. Evidence
  `expQ/textslots/gate0/instrument.txt`. Login-node CPU, no SLURM job, so no grid row.
- **Gate 0(b) is DECIDED: one transcriber — the fast one — on BOTH sides** (job **204834**, `closed`,
  `expQ/textslots/gate0/tx_check.json`). Against the recorded slow (HF) text on the same 98 pages: word overlap
  **.977** (bar ≥ .90), answer present **.76 vs .76 = 0.0 pt** (bar ±3), words per page **195.4 vs 197.4 = −1.0 %**
  (bar ±10 %), and pages stopped by the 1,024-token cap **10/98 = 10.2 % vs 5/98 = 5.1 % = +5.1 pt**, missing the
  ±5 pt bar by 0.1. A bar is not re-read after its own data, so the law's FAIL branch was taken: the fast transcriber
  writes both sides and all three blocks were rebuilt from its text. (The script's own `pass: True` covers only two of
  the four bars — a row in `known_issues.md`.)
- **Gate 0(d) plumbing PASSES, deciding nothing else** (job **204839**, `closed`): 30/30 non-empty answers in each of
  image / text / image+text, **0** `exceeds`, slots image **11,404** + text **2,412** = image+text **13,816**, the
  same three numbers as the recorded slotcheck smoke (job 192220).
- **Gate 0(c), the evaluation pages: transcribed, healthy, 44× cheaper than the slow program** (job **204869**,
  `closed`, exit 0, `sacct` Elapsed **00:10:28** on one A100 = **0.17 GPU-h**): **2,051** distinct pages of the 1,500
  document questions, **0 empty**, 163 (7.9 %) at the 1,024-token cap, **0.163 s/page** generation / **0.185 s/page**
  wall. That rate re-projects the 85,000 finetune pages to **4.4 GPU-h** (law's stop: 25; budgeted: 12).
- **Gate 0(c), the same text as the slow program on the WHOLE population — reported, decides nothing.** New fast text
  vs recorded slow text on **every one of the 2,520 pages** of blocks 1–2: word overlap mean **.980**, median
  **1.000**, 61 pages (2.4 %) below .80; words per page **−0.4 %**. `expQ/textslots/gate0/tx_overlap_full.json`.
- **Gate 0(c) is CLOSED: all nine evaluation sets are built, disjoint and healthy** (jobs **204887 / 204888 /
  204942**, `closed`, ≈ 2 minutes of CPU each, **0 GPU-h**): `eval_data/slotcheck_docqa_{img,text,imgtext}_500_{vl,
  r2vl,r3}`, **500 rows per set**, 0 empty, `cut − cut_boundary` = **0** in every set, slots per question image + text
  = image+text **exactly** — **430.4 + 221.7 = 652.1**, **431.9 + 222.3 = 654.2**, **429.8 + 228.9 = 658.7** (block 3
  is +0.6 % of the recorded 654.5, bar 2 %). Longest decoder prompt + 256 = **1,361 / 1,348 / 1,344**, inside the
  2,048 bar. Answer string present in the page text 426 / 449 / 438 of 500. The three question blocks are pairwise
  disjoint (**0 / 0 / 0** overlap) and cover **1,500 of 1,500** questions; their pages union to **2,051** = exactly
  the pages job 204869 transcribed (`expQ/textslots/gate0/block_disjoint.json`). The recorded `_500` / `_500_r2` dirs
  were not touched.
- **Gate 0 as a whole cost 0.41 of its 6 GPU-h and stopped nothing** — `sacct -X` Elapsed on one A100 each: 204834
  **00:05:37** = 0.09 + 204839 **00:08:13** = 0.14 + 204869 **00:10:28** = 0.17; the five CPU cells used none.
- **NEW this wake — arm P's slot-matched control is measured** (job **204943**, `best`, COMPLETED 0:0 in **27:46** on
  homer-012 = **0.46 GPU-h**). `ft_P_s42` reads the same 1,500 document questions with its **image** slots at
  **5 tokens per slot** instead of 8: judge accuracy **.678** (InfoVQA .536 / MP-DocVQA .758 / SlideVQA .740),
  **687.4 slots per question** (the law projects 688.6, and the image+text condition uses 652.1, so the control is if
  anything generous). Health clean: 1,500 judged, `judge_unparseable` **0**, **0** empty predictions, **0** `exceeds`
  in the log, longest answer 88 words against the 512-token cap, `time_compress_mean` 0.448 s per question.
  Paired against the RECORDED rate-8 read of the same model (.650, job 195853): **+2.8 pt [+0.9, +4.6]**,
  McNemar 119 won / 77 lost, p .003 — in line with the recorded rate-4 reads (+3.7 / +3.6 pt). **That comparison is
  cross-code** (the recorded file was written on `eval_mm_4b.sh` md5 `09ae66f9`, today's is `b46cb720`), so it is
  reported, never used to decide; gate 1(ii) will pair this file against the image+text read instead, and both of
  those are written on today's code. Files: `expQ/textslots/P_s42/eval/mm_docqa_pisco_r5_px1003520_mnt512_
  mm_docqa_1500_1m.json`, pairing `expQ/textslots/gate1/rate5_vs_recorded_s42.txt`.

**Open, and running**
- **Arm P's two main cells, one per seed — jobs 204964 (seed 42) and 204965 (seed 43)**, both RUNNING on homer-010
  since 01:34, `--time 2:30:00`, `-p gpu-be --exclude='homer-[005-009]'`, `MNT=512 PX=1003520`. Each reads **six
  500-question sets in ONE job = 3,000 questions**: the three image-only blocks (`slotcheck_docqa_img_500_vl` /
  `_r2vl` / `_r3`, TOPK 4, DML 839 / 834 / 833) and then the three image+text blocks (`…imgtext…`, `TOPK=8 CHUNK=1
  CML=256`, DML 1361 / 1348 / 1344). Expected ≈ 1.5 h each (derived: 1,500 questions at 688 slots took 27:46 in job
  204943; the image+text half compresses ~1.6× more and there are six model loads).

## What happens when those two land (the gate-1 arithmetic, written before the numbers exist)
1. **Health first**, per set: 500 rows judged, `judge_unparseable` 0, 0 empty, 0 `exceeds` in the LOG, slots per
   question within 2 % of the audit value (430.4 / 652.1 · 431.9 / 654.2 · 429.8 / 658.7), ≤ 5 % of answers at the cap.
2. **Identity check** (a bar, not a report): the pooled image-only re-read of the three blocks against the recorded
   `ft_P_s42` document file must agree on **≥ 99 % of the 1,500 answers**. It tests in one number that the
   2026-12-11 evaluation-code merge is a no-op on this path and that the blocks carry the pages of
   `mm_docqa_1500_1m`.
3. **Gate 1(i)**: pooled image+text − pooled image, both from the SAME job, per seed. Funds training only at
   **≥ +3 pt with the 95 % CI above 0 at BOTH seeds**.
4. **Gate 1(ii)**: pooled image+text − the rate-5 control, per seed. Needs **≥ 0 pt at both seeds with the pooled CI
   not wholly below 0**. Seed 42's control is on disk (.678); seed 43's is the next launch.
5. Failing either → BLOCKED.md with the table, recommendation "stop, the words add nothing a cheaper rate knob does
   not", NEXT `waiting-owner`; nothing trains.

## What the next wake launches
- **Seed 43's slot-matched control**, the twin of 204943 (≈ 0.5 GPU-h), the last missing file of gate 1(ii):
```
expmon launch --exp textslots --stage P_rate --env MNT=512 --env PX=1003520 --time 1:00:00 \
  --exclude='homer-[005-009]' scripts/longdoc/eval_mnt.sbatch \
  /beegfs/scratch/user/hdejean/pisco/expQ/textslots/P_s43/model pisco "" \
  /beegfs/scratch/user/hdejean/pisco/eval_data/mm_docqa_1500_1m 5
```
  (`expmon launch` preserves the empty positional — checked on 204943, `len(argv)` 5.)
- Then the gate-1 pairings above, on the login node with `scripts/paired_judge.py` (stdlib, 0 GPU-h), teed to
  `expQ/textslots/gate1/`.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED exit 0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED exit 0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds`, 11,404 + 2,412 = 13,816 | log `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED exit 0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.185 s/page wall, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots, dml 839/862/1361 | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots, dml 834/863/1348 | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED exit 0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, dml 833/856/1344, answer in text 438/500 | `eval_data/…_500_r3`, log `expQ/textslots/cpu_204942.out` |
| 204943 | arm P seed 42, slot-matched control (images at 5 tokens per slot) | COMPLETED exit 0 in 27:46, `best` | judge .678, n 1,500, 0 unparseable, 0 empty, 687.4 slots/question, +2.8 pt vs the recorded rate-8 file | log `expQ/longdoc/eval_mnt_204943.out` |
| 204964 | arm P seed 42, six sets (3 image + 3 image+text) | RUNNING on homer-010 since 01:34 | — | log `expQ/longdoc/eval_seq_204964.out`, results under `expQ/textslots/P_s42/eval/` |
| 204965 | arm P seed 43, the same six sets | RUNNING on homer-010 since 01:34 | — | log `expQ/longdoc/eval_seq_204965.out`, results under `expQ/textslots/P_s43/eval/` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204879 / 204880 / 204881 / 204882** (`scripts/textslots/cpu.sbatch`, label `textslots_prep`, the pisco chat):
  hand-off **73925f** delivered — the three block layouts and the round-3 builder smoke. Their output is used as it
  is; a previous wake only counted their question lists into `expQ/textslots/gate0/block_disjoint.json`.
- **204825** (`tx.sbatch`, label `bigeval`): the same fast transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204936), `passes`, `textonly` and of the pisco chats (`bigeval`,
  `batchdiag`, `evalcheck`) share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS.** (a) PASS · (b) PASS → FAIL branch (one program) · (c) PASS (nine sets, blocks disjoint) · (d) PASS. 0.41 of 6 GPU-h | none; it stopped nothing, so the probe reads |
| **P. the probe** (untrained read, both seeds) | **open**: seed 42's slot-matched control is measured (.678); the two six-set reads are running (204964 / 204965); seed 43's control is the next launch | gate 1: image+text − image ≥ +3 pt with the CI above 0 at both seeds, AND ≥ 0 pt against images at 5 tokens per slot with the pooled CI not wholly below 0. A stop: failing it trains nothing |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its CI below 0; plus the owner's second reporting line |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 204943: `sacct` COMPLETED 0:0, Elapsed 00:27:46, one A100-80GB; summary `n 1500`, `judge 0.678`,
  `judge_unparseable 0`, `image_compr_rate 5`, `topk_docs 4`, `image_max_pixels 1003520`; records: 0 empty
  predictions, 0 missing judge, `mems_used` mean 687.4 (min 461, max 774), `decoder_prompt_tokens` max 869,
  longest prediction 88 words; log ends `=== EXIT CODE 0 ===` with 0 `exceeds` lines.
- 204964 / 204965: `--dry-run` printed `partition=gpu-be constraint=- exclude=homer-[005-009] time=2:30:00` before
  each launch; both are RUNNING, not PENDING.
- GPU-hours spent by this campaign: **0.87 of 115** (gate 0 0.41 + 204943 0.46), plus up to 5 running in
  204964 / 204965. Cells used: **9 of 32**. Submissions this wake: **2 of 2**. Free GPUs at launch: 26. Disk 1.3 T.
- The verifier's four `provisional` marks of wake 4 are now **supported**: every gate-0 number above is quoted with
  the file or `sacct` field it comes from, the 0.41 GPU-h is three `sacct -X` Elapsed values on one A100 each, and the
  204943 row is no longer a projection but a finished job with its health numbers.

## Law changed this wake
- None. CAMPAIGN.md and known_issues.md are unchanged; no bar was re-read, no cap raised.

## Blockers / needs the owner
- None. No BLOCKED.md, no REQUEST open. Nothing waits on another loop.
