# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 20:32 (the third). Question: can the question itself reach the decoder as `<MEM>` slots
(compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed; again 67/67 inside G0 trial 195933 and G0 full 195934.
- G0 feasibility gate PASS on 20 rows per set (80 rows) — job 195934, closed (COMPLETED 0:0, 4:57, homer-016):
  (a) document slots unchanged 80/80; (b) train prompt = eval prompt and `assert_consistent_n_mems` 80/80, mixed
  compress finite (444 / 437 vectors with / without the question as slots), longest prompt 583 < 1,024;
  (c) question tokens median documents 11.5 (finetune rows 12.0), photos 14.5, text 11.0; documents question slots
  median at rates 4 / 8 / 16 / 32 = 4 / 2 / 1 / 1 (40 rows pooled) = 3 distinct, so the rate axis exists, but 16 and 32
  give the same 1 slot; (d) 20× question gives 14.0× slots (documents, bar 10; about a third of documents rows hit the
  256-token compressor cap in this repeat test, so the ratio is capped there too, and still clears the bar).
  Slot growth at rate 8: documents +0.50%, text +3.5%, photos +7.1% (above the 5% line: a photo GAIN never counts, a
  loss does). Photo finetune rows on the one-row padding path: 100/100 without the question as slots, 0/100 with it
  (now listed in CAMPAIGN.md's arm-Q row as a side effect of the arm).
- Identity check of the law's md5 rule PASS — job 195935, closed (COMPLETED 0:0, 4:53, homer-016): seed-42 control
  on the new code, question plain, first 100 documents rows at cap 512 = 100/100 identical predictions, slot counts and
  prompt lengths to longread's control file (job 195853, old code). The first 100 rows are slidevqa only (the set is
  sorted by source), so the check covers that source's path. Files on either side of commit 251acd8 pair.
- Arm A trial PASS (plumbing, 20 rows per house set, decides nothing) — job 196053, closed (COMPLETED 0:0, 10:34,
  homer-010): 3/3 sets rc 0, `compress_query` true in every file, judge on 20/20 rows, 0 unparseable, 0 exceeds,
  0 Error 802; slots = control + 1-6 per question (documents), 1-4 (photos), 2-3 (text); longest answer 443 characters.
  Same 20 rows paired with the control (not a set score): documents 14 vs 17, photos 10 vs 9, text 14 vs 17 of 20.
- G0 trial (plumbing, 2 rows per set, decides nothing) PASS — job 195933, closed.

**Open, and running**
- Arm A full, zero-shot cost (the controls read with the question as slots, no training; decides nothing; feeds the
  owner checkpoint): seed 42 — job 196054, seed 43 — job 196055, both PENDING on gpu-be (Priority / Resources), n 1,500
  × 3 house sets each, ≈ 1 h once started.
- Probe R, readback of the question from its own slots at rates 4 / 8 / 16 / 32 (start model, no training; decides
  nothing, ranks the rates): trial on 5 questions per set — job 196094 PENDING; full on 100 per set — job 196095
  PENDING afterany 196094.
- Gate 1, 20-step smoke of arm Q (1,280 rows = 0.046 epoch, plumbing) — job 196096 RUNNING on homer-008 since 20:4x.
- Control at the 512 answer cap (campaign longread, health job 195859, n 1,500 each, closed there): seed 42 documents
  .650 / photos .686 / text .718; seed 43 .646 / .679 / .719; uncompressed .824 / .707 / .807. The gate is on the
  paired difference (lower CI bound above −3 pt), not on the arm's mean (wording fixed in CAMPAIGN.md this wake).

## Owned jobs (jobid | arm | state | rows | eta | note)
| 195933 | G0 trial + arm U | COMPLETED 0:0, closed PASS | 2 rows × 4 sets | — | `expQ/qmem/g0_195933.out` |
| 195934 | G0 full + arm U | COMPLETED 0:0, closed PASS | 20 rows × 4 sets + 100 photo rows | — | `expQ/qmem/g0_195934/g0.json` |
| 195935 | identity cell | COMPLETED 0:0, closed PASS | first 100 documents rows | — | `expQ/qmem/zs_P_s42/eval/…_mnt512_mm_docqa_1500_1m_lim100.json` |
| 196053 | arm A trial | COMPLETED 0:0, closed PASS | 20 rows × 3 house sets | — | `expQ/qmem/zs_P_s42/eval/*_qc_mnt512_*_lim20.json`, log `expQ/qmem/eval_qc_196053.out` |
| 196054 | arm A seed 42 | PENDING (afterok met) | 1,500 × 3 house sets | ~1 h once started | `--time 3:15:00`, log `expQ/qmem/eval_qc_196054.out` |
| 196055 | arm A seed 43 | PENDING (afterok met) | 1,500 × 3 house sets | ~1 h once started | same, `zs_P_s43/model` |
| 196094 | probe R trial | PENDING | 5 questions × 3 sets × (4 rates + plain) | ~5 min | `--time 0:20:00`, `--ok-exit 3`, out `expQ/qmem/probeR_196094/`, log `expQ/qmem/probeR_196094.out` |
| 196095 | probe R full | PENDING afterany 196094 | 100 × 3 sets × 5 | ~20 min | `--time 1:00:00`, `--ok-exit 3`; afterany, not afterok, because exit 3 = health FAIL on 5 rows would block an afterok chain |
| 196096 | gate-1 smoke Q s42 | RUNNING homer-008 | 20 steps × 64 = 1,280 rows | ~35 min | `--time 0:45:00` (qcomp smoke 35:03 × 1.25), `-p gpu --constraint gpu_a100`, out `expQ/qmem/ft_qc_s42_smoke20/`, log `expQ/qmem/ft_qc_196096.out` |
Evals and probe: `-p gpu-be --exclude homer-[005-009],homer-[011-014],homer-017,homer-019`. Smoke: `-p gpu --exclude homer-[011-014],homer-017,homer-019` after `gpucap land a100 1` (yes, 7 nodes).

## Adopted jobs
(none — longread's 195853 / 195854 / 195856 / 195988, reason's 196093 and the daemon are others', never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U unit tests | done | — |
| G0 feasibility | PASS (195934) | — |
| identity (md5 rule) | PASS (195935) | — |
| A zero-shot | trial PASS (196053); full 196054 / 196055 queued | health (n 1,500, judge on all, 0 unparseable, 0 exceeds in the LOG, answers at the cap by tokenizer, slots = control + question slots), then `scripts/paired_judge.py` vs `expQ/longread/ctl_P_s4{2,3}/eval/*_mnt512_*.json`; prediction: ≥ 10 pt loss on documents |
| R readback probe | 196094 → 196095 queued | health (no empty generation; plain control exact ≥ 95%), rate ranking by word / number recall |
| gate 1 smoke of Q | 196096 running | config check only the allow-list + max_steps, `compress_query: true` resolved, no NaN, loss beside control smoke 194988 (.515 / .519 at steps 10 / 20) |
| Q compress-query finetune | waits on the owner checkpoint | when A, R and gate 1 are in: BLOCKED.md with G0 + R + A + gate 1, NEXT `waiting-owner` |
| Q2 second rate | owner checkpoint, outside the budget; useful rates 4 and 16 (32 = 16 in slots for a median question) | — |

## Health evidence this wake
- Code review of `scripts/qmem/ft_qc.sbatch` (19:14): 0 findings; it did not run the launcher — the smoke does.
- Verifier (19:13): 7/7 claims supported. Its four caveats handled: the 20× check is partly capped on documents
  (fixed above); identity covered slidevqa rows only (written above); photo padding-path side effect now listed in the
  arm-Q row of CAMPAIGN.md; the target is on the paired CI lower bound (headline wording fixed in CAMPAIGN.md).
- md5 at these launches: `eval_mm_4b.sh` 09ae66f9, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py`
  02bc8748, `scripts/paired_judge.py` a3cc13b2, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 8ca0cd51,
  `pisco/mm_utils.py` c3ddfd97, `pisco/train.py` c208fd69, `ft_mm_4b.sh` 4522a9fc, `scripts/rebuild/config_check.py`
  29ad1852; `scripts/qmem/` ft_qc.sbatch fdd5863d, probe_question_ae.sbatch 59c4b9f6 / .py 17b1acb8, eval_qc.sbatch
  65e107a7 — all equal to HEAD 2a654d9 (checked with `git show HEAD:…`), no uncommitted edit in `scripts/qmem/`.
- Gripe filed: `--dependency afterok` never fires after a job launched with `--ok-exit 3` that exits 3.
- Cells used: 11 of 30 (195860, 195861, 195933-195935, 196053-196055, 196094-196096). GPU-h used: ≈ 0.4.

## Blockers / needs the owner
(none yet — the owner checkpoint comes after G0, probe R, arm A and gate 1)
