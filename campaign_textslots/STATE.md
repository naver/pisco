# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 — 2026-12-25 00:40. **Gate 0 (feasibility) is COMPLETE and passed: all nine evaluation sets are built, the
three question blocks are disjoint and cover all 1,500 questions, and the campaign may now read.** The probe (arm P,
nothing trained) has started with its first cell. Still nothing trained.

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
  taken: the fast transcriber writes both sides and all three blocks were rebuilt from its text.
- **Gate 0(d) plumbing PASSES, deciding nothing else** (job **204839**, `closed`): 30/30 non-empty answers in each of
  image / text / image+text, **0** `exceeds`, slots image **11,404** + text **2,412** = image+text **13,816**, the
  same three numbers as the recorded slotcheck smoke (job 192220).
- **Gate 0(c), the evaluation pages: transcribed, healthy, and 44× cheaper than the slow program** (job **204869**,
  `closed`, exit 0, 10:28 on one A100 = **0.17 GPU-h**): **2,051** distinct pages of the 1,500 document questions,
  **0 empty**, 163 (7.9 %) at the 1,024-token cap, **0.163 s/page** generation / **0.185 s/page** wall. That rate
  re-projects the 85,000 finetune pages to **4.4 GPU-h** (law's stop: 25; budgeted: 12).
- **Gate 0(c), the same text as the slow program on the WHOLE population — reported, decides nothing.** New fast text
  vs recorded slow text on **every one of the 2,520 pages** of blocks 1–2: word overlap mean **.980**, median
  **1.000**, 61 pages (2.4 %) below .80; words per page **−0.4 %**. `expQ/textslots/gate0/tx_overlap_full.json`.
- **Gate 0(c), the three question blocks are disjoint and complete** (jobs **204879 / 204880 / 204881**, adopted from
  the pisco chat's hand-off, exit 0; counted this wake into `expQ/textslots/gate0/block_disjoint.json`):
  **500 / 500 / 500** questions, pairwise question overlap **0 / 0 / 0**, union **1,500 of 1,500**; pages
  1,268 / 1,252 / 1,277, union **2,051** = exactly the pages job 204869 transcribed; 0 missing, 0 empty,
  9.6 / 9.7 / 10.1 % at the token cap.
- **Gate 0(c) is CLOSED: all nine evaluation sets are built and healthy** (jobs **204887 / 204888 / 204942**,
  `closed`, ≈ 2 minutes of CPU each, **0 GPU-h**): `eval_data/slotcheck_docqa_{img,text,imgtext}_500_{vl,r2vl,r3}`,
  **500 rows per set**, 0 empty, `cut − cut_boundary` = **0** in every set, and slots per question image + text =
  image+text **exactly** in each block — **430.4 + 221.7 = 652.1**, **431.9 + 222.3 = 654.2**,
  **429.8 + 228.9 = 658.7** (block 3 is +0.6 % of the recorded 654.5, bar 2 %). Longest decoder prompt + 256 =
  **1,361 / 1,348 / 1,344**, all inside the 2,048 bar. Answer string present in the page text 426 / 449 / 438 of 500.
  Block 2 against the RECORDED HF build of the same block (hard rule 7): slots 431.9 / 222.6 / 654.5 recorded vs
  431.9 / 222.3 / 654.2 now, answer present 454 vs 449 of 500 (−1.0 pt, inside the ±3 pt bar). The recorded `_500` /
  `_500_r2` dirs were not touched.
- **Gate 0 as a whole has cost 0.41 of its 6 GPU-h** and stopped nothing: the campaign is cleared to read.

**Open, and running**
- **Arm P, seed 42, the slot-matched control of gate 1(ii)** — job **204943**, RUNNING on homer-012 since 00:33:
  `ft_P_s42` reading the same 1,500 document questions with its **image** slots at **5 tokens per slot** instead of 8
  (1.6× the slots = 688.6 per question, against the 652.1 the image+text condition uses, so the control is if
  anything generous), cap 512, 1,003,520 px, top-4 pages. Log confirms `image_rate=5 topk=4 max_pixels=1003520
  max_new_tokens=512` and a clean checkpoint load. Expected ≈ 1 GPU-h.

## What the next wake launches (both ready; block 3's sets exist, so nothing blocks them)
The two main probe cells, one per seed, each **six sets in ONE job** (3,000 questions), `--time 2:30:00`
(derived: 1.07 s/question measured on 5,000 judged questions at cap 512, job 204783 = 1:29:21; the three image+text
sets carry 8 documents and chunked text, taken at 2× → 1.34 h × 1.25 = 1.67 h, rounded up for model load + judge):

```
expmon launch --exp textslots --stage P --env MNT=512 --env PX=1003520 --time 2:30:00 \
  --exclude='homer-[005-009]' scripts/longdoc/eval_seq.sbatch \
  /beegfs/scratch/user/hdejean/pisco/expQ/textslots/P_s42/model pisco \
  DML=839  /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_img_500_vl \
  DML=834  /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_img_500_r2vl \
  DML=833  /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_img_500_r3 \
  TOPK=8 CHUNK=1 CML=256 DML=1361 /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_imgtext_500_vl \
  DML=1348 /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_imgtext_500_r2vl \
  DML=1344 /beegfs/scratch/user/hdejean/pisco/eval_data/slotcheck_docqa_imgtext_500_r3
```
and the identical line with `P_s43/model` (pointer dir created this wake →`expQ/rebuild/ft_P_s43/model`). A `KEY=VAL`
token persists for every later set, so the image sets (TOPK 4, no chunking) must come first, exactly as written.
After those two: seed 43's rate-5 control (`eval_mnt.sbatch … eval_data/mm_docqa_1500_1m 5`), the twin of 204943.

## Gate 1's cells, made concrete this wake (written into CAMPAIGN.md; nothing relaxed)
- **The image side is RE-READ instead of taken from the recorded file.** The recorded `ft_P_s42` document read at cap
  512 (`expQ/longread/ctl_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`, judge .650, job 195853)
  was written on `eval_mm_4b.sh` md5 **09ae66f9**; today's file is **b46cb720** (the 2026-12-11 code-review merge).
  The other three md5s that read logs (`scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `pisco/model.py`) are
  unchanged. The law's pre-authorised action for that case is "re-read the control model through a pointer dir", so
  the three image sets ARE that re-read, in the same job and on the same code as the image+text sets: gate 1(i) then
  pairs two files written by one job. The **identity check keeps its bar** and moves to this comparison — the pooled
  image re-read must agree with the recorded file on **≥ 99 % of the 1,500 answers**, which tests in one number that
  the code change is a no-op on this path and that the image sets carry the same pages as `mm_docqa_1500_1m`.
- **Why the rate cell is its own job and reads `mm_docqa_1500_1m`:** `eval_seq.sbatch` hands `eval_mm_4b.sh` only four
  positional arguments and the image rate is its fifth, so a rate cell can never ride inside a sequence job; reading
  `mm_docqa_1500_1m` puts all 1,500 questions in ONE job (a `_500_*` set would need three) on the same questions,
  pages, pixel budget and cap. Both points are now rows in `known_issues.md`.

## Owned jobs (jobid | arm | state | result | note)
| 204834 | gate 0(b) transcriber agreement | COMPLETED exit 0, `closed` | overlap .977 · answer gap 0.0 pt · words −1.0 % · cap share +5.1 pt | FAIL branch taken; `expQ/textslots/gate0/tx_check.json` |
| 204839 | gate 0(d) plumbing | COMPLETED exit 0, `closed` | 3 × 30/30 answers, 0 empty, 0 `exceeds`, 11,404 + 2,412 = 13,816 | log `expQ/longdoc/eval_seq_204839.out` |
| 204869 | gate 0(c) evaluation-page transcription | COMPLETED exit 0, `closed` | 2,051 pages, 0 empty, 163 at cap, 0.185 s/page wall, 0.17 GPU-h | `expQ/textslots/tx_eval/part_0.jsonl` |
| 204887 | gate 0(c) block-1 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut − cut_boundary 0, 430.4 + 221.7 = 652.1 slots, dml 839/862/1361 | `eval_data/…_500_vl` |
| 204888 | gate 0(c) block-2 sets | COMPLETED exit 0, `closed` | 3 × 500 rows, cut 0, 431.9 + 222.3 = 654.2 slots, dml 834/863/1348 | `eval_data/…_500_r2vl` |
| 204942 | gate 0(c) block-3 sets | COMPLETED exit 0 in 1:52, `closed` | 3 × 500 rows, cut 0, 429.8 + 228.9 = 658.7 slots, dml 833/856/1344, answer in text 438/500 | `eval_data/…_500_r3`, log `expQ/textslots/cpu_204942.out` |
| 204943 | arm P seed 42, slot-matched control (images at 5 tokens per slot) | RUNNING since 00:33 on homer-012 | — | log `expQ/longdoc/eval_mnt_204943.out`, result will be `expQ/textslots/P_s42/eval/mm_docqa_pisco_r5_px1003520_mnt512_mm_docqa_1500_1m.json` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204879 / 204880 / 204881 / 204882** (`scripts/textslots/cpu.sbatch`, label `textslots_prep`, the pisco chat):
  hand-off **73925f** delivered — the three block layouts and the round-3 builder smoke. Their output is used as it
  is; this wake only counted their question lists into `expQ/textslots/gate0/block_disjoint.json`.
- **204825** (`tx.sbatch`, label `bigeval`): the same fast transcriber on `eval_data/mm_docqa_5000_1m`. Not touched.
- Jobs of the live siblings `textarm` (204810, 204935, 204936), `textonly` and of the pisco chats (`bigeval`,
  `batchdiag`, `evalcheck`) share the machines. None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | **CLOSED — PASS.** (a) PASS · (b) PASS → FAIL branch (one program) · (c) PASS (nine sets, blocks disjoint) · (d) PASS. 0.41 of 6 GPU-h | none; it stopped nothing, so the probe reads |
| **P. the probe** (untrained read, both seeds) | **open**: the seed-42 slot-matched control is running (204943); the two six-set reads are the next launches | gate 1: image+text − image ≥ +3 pt with the CI above 0 at both seeds, AND ≥ 0 pt against images at 5 tokens per slot with the pooled CI not wholly below 0. A stop: failing it trains nothing |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt with its CI below 0; plus the owner's second reporting line |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- 204942: exit 0, `ok=True`, 1:52 of CPU on 8 cores, 3 × 500 rows, 0 empty, cut 0 and cut_boundary 0, slot arithmetic
  exact to 0.0 slots (429.8 + 228.9 = 658.7), dml 833 / 856 / 1344, `gold_dropped` 0.
- 204943: `FACTORS … image_rate=5 topk=4 max_pixels=1003520 max_new_tokens=512`, and
  `[pisco] loaded trainable state … (decoder=True, compressor=lora, connector=<All keys matched successfully>)`.
- The verifier's two `provisional` marks of wake 3 are now **supported**: block disjointness is counted into a file
  (`expQ/textslots/gate0/block_disjoint.json`: 0 / 0 / 0 overlap, union 1,500), and the 1.49 / 1.53 GPU-h of jobs
  204783 / 204784 are `sacct -X` Elapsed **01:29:21** and **01:32:02**, one A100 each (COMPLETED).
- GPU-hours spent by this campaign: **0.41 of 115** (204834 0.09 + 204839 0.14 + 204869 0.17; the five CPU cells used
  none), plus ≈ 1 running in 204943. Cells used: **7 of 32**. Submissions this wake: **2 of 2**. Disk 1.3 T free.

## Law changed this wake (one clarification, nothing relaxed)
- **CAMPAIGN.md gate 1 now names arm P's cells**: per seed, one six-set `eval_seq` job (three image sets, then the
  three image+text sets at `TOPK=8 CHUNK=1 CML=256`, each with its own `DML`) plus one `eval_mnt` rate-5 job on
  `mm_docqa_1500_1m`; with the two reasons above (the control's `eval_mm_4b.sh` md5 moved; the rate flag cannot pass
  through `eval_seq`). The identity check keeps its ≥ 99 % bar and is stated against the recorded file.
- **known_issues.md** gained those two rows.

## Blockers / needs the owner
- None. No BLOCKED.md, no REQUEST open. Nothing waits on another loop.
