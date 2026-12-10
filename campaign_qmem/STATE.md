# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 19:02 (the second). Question: can the question itself reach the decoder as `<MEM>` slots
(compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed; again 67/67 inside G0 trial 195933 and G0 full 195934.
- G0 feasibility gate PASS on 20 rows per set (80 rows) — job 195934, closed (COMPLETED 0:0, 4:57, homer-016):
  (a) document slots unchanged 80/80; (b) train prompt = eval prompt and `assert_consistent_n_mems` 80/80, mixed
  compress finite (444 / 437 vectors with / without the question as slots), longest prompt 583 < 1,024;
  (c) question tokens median documents 11.5 (finetune rows 12.0), photos 14.5, text 11.0; documents question slots
  median at rates 4 / 8 / 16 / 32 = 4 / 2 / 1 / 1 (40 rows pooled) = 3 distinct, so the rate axis exists, but 16 and 32
  give the same 1 slot; (d) 20× question gives 14.0× slots (documents, bar 10).
  Slot growth at rate 8: documents +0.50%, text +3.5%, photos +7.1% (above the 5% line: a photo GAIN never counts, a
  loss does). Photo finetune rows on the one-row padding path: 100/100 without the question as slots, 0/100 with it.
- Identity check of the law's md5 rule PASS — job 195935, closed (COMPLETED 0:0, 4:53, homer-016): seed-42 control
  on the new code, question plain, first 100 documents rows at cap 512 = 100/100 identical predictions, slot counts and
  prompt lengths to longread's control file (job 195853, old code). Files on either side of commit 251acd8 pair.
- G0 trial (plumbing, 2 rows per set, decides nothing) PASS — job 195933, closed.

**Open, and running**
- Arm A, zero-shot cost (the controls read with the question as slots, no training; decides nothing): trial on 20
  rows per set — job 196053 PENDING (Resources: all 32 GPUs of the 4 allowed nodes busy; top priority among pending
  gpu-be jobs); full reads seed 42 — job 196054 and seed 43 — job 196055, both PENDING afterok 196053.
- Control at the 512 answer cap (campaign longread, health job 195859, n 1,500 each, closed there): seed 42 documents
  .650 / photos .686 / text .718; seed 43 .646 / .679 / .719; uncompressed .824 / .707 / .807. The headline's "now"
  becomes .650 / .646 and the target (lower bound −3 pt) .620 / .616.

## Owned jobs (jobid | arm | state | rows | eta | note)
| 195933 | G0 trial + arm U | COMPLETED 0:0, closed PASS | 2 rows × 4 sets | — | `expQ/qmem/g0_195933.out` |
| 195934 | G0 full + arm U | COMPLETED 0:0, closed PASS | 20 rows × 4 sets + 100 photo rows | — | `expQ/qmem/g0_195934/g0.json` |
| 195935 | identity cell | COMPLETED 0:0, closed PASS | first 100 documents rows | — | `expQ/qmem/zs_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m_lim100.json` |
| 196053 | arm A trial | PENDING (Resources) | 20 rows × 3 house sets, seed-42 control | ~15 min once started | `scripts/qmem/eval_qc.sbatch …/zs_P_s42/model A 20`, `--time 0:45:00`, files `*_qc_mnt512_*_lim20.json`, log `expQ/qmem/eval_qc_196053.out` |
| 196054 | arm A seed 42 | PENDING afterok 196053 | 1,500 × 3 house sets | ~1 h once started | `--time 3:15:00` (= qcomp 195793 sets 1-3 1:04 × 3), log `expQ/qmem/eval_qc_196054.out` |
| 196055 | arm A seed 43 | PENDING afterok 196053 | 1,500 × 3 house sets | ~1 h once started | same, `zs_P_s43/model` |
All three: `-p gpu-be -c 4 --mem 16G --exclude homer-[005-009],homer-[011-014],homer-017,homer-019`, env MNT=512 PX=1003520.

## Adopted jobs
(none — longread's 195853 / 195854 / 195856 / 195988 and the daemon are a sibling's, never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U unit tests | done | — |
| G0 feasibility | PASS (195934) | — |
| identity (md5 rule) | PASS (195935) | — |
| A zero-shot | trial 196053 → full 196054 / 196055 queued | trial: rc 0, files `_qc` with `compress_query` set, answers not rambling to the cap; full: health (n, judge on all, 0 unparseable, 0 exceeds, answers at the cap by tokenizer, slot totals = control + question slots), then paired vs longread's control twins with `scripts/paired_judge.py` |
| R readback probe | `scripts/qmem/probe_question_ae.{py,sbatch}` (17b1acb8 / 59c4b9f6, never run) | next wake: trial `… 5`, then full `… 100` afterok |
| gate-1 smoke of Q | `scripts/qmem/ft_qc.sbatch` written this wake (fdd5863d, bash -n OK; diff vs qcomp's ft_qd.sbatch = only the arm's change, the allow-list, a rate arg and a resolved-config check) | next wake, after CODEREVIEW.md: `ft_qc.sbatch 42 8 20` on `-p gpu` after `gpucap land a100 1`, `--time` from qcomp's smoke 35:03 × 1.25 |
| Q compress-query finetune | waits on the owner checkpoint (BLOCKED.md with G0 + R + A) | — |
| Q2 second rate | owner checkpoint, outside the budget; useful rates 4 and 16 (32 = 16 in slots for a median question) | — |

## Health evidence this wake
- Code review 18:32 suggestion (check (d) can be capped by `compressor_max_length` 256): holds only for photos
  (20 × 14.5 = 290 tokens > 256 → ratio 10.5); documents (20 × 11.5 = 230 tokens) are not capped and the gate reads
  documents (14.0×). No fix needed; noted for any re-run of G0 on longer questions.
- md5 at the arm-A launch: `eval_mm_4b.sh` 09ae66f9, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py`
  02bc8748, `scripts/paired_judge.py` a3cc13b2, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 8ca0cd51,
  `scripts/qmem/eval_qc.sbatch` 65e107a7; git 59be306. Same as longread's photos and text control files; the documents
  control file ran on the older 3bc52a92 / dfe32aa0 / 12d80001 and pairs through the identity check.
- New this wake: `scripts/qmem/ft_qc.sbatch` (fdd5863d, uncommitted at write; nothing launched with it) and
  `docs/question_compression.md` (the deliverable: G0 table, pairing check, rate table).
- Node rule unchanged: exclude `homer-[005-009],homer-[011-014],homer-017,homer-019` (CUDA Error 802 since the
  2026-12-09 reboots; image answers move on 005-009). Other users now run short jobs on homer-012 / 013 / 014 / 019;
  whether those nodes work again is untested.
- Cells used: 8 of 30 (195860, 195861, 195933-195935, 196053-196055). GPU-h used: ≈ 0.2.

## Blockers / needs the owner
(none yet — the owner checkpoint comes after G0, probe R and arm A)
