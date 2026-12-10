# STATE — campaign qmem   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 18:32 (the first). Question: can the question itself reach the decoder as `<MEM>` slots
(compressed on its own; documents still compressed without it) at no loss of judge accuracy, and at what question rate?

## TL;DR — where this leaves the question
**Settled**
- Arm U (unit tests): 67/67 CPU tests pass on the `compress_query` code, commit 251acd8 — job 195861, closed.
- Arm U again, inside the G0 trial job on today's tree (git 6225056, `pisco/mm_collator.py` 8ca0cd51): 12 + 45 + 10 = 67/67 pass — job 195933, closed.
- G0 trial (plumbing, 2 rows per set, decides nothing): (a) 8/8 rows, (b) 8/8 rows, mixed compress finite (444 / 437 vectors with / without the question as slots); documents question 11.5-13 tokens = 2 slots at rate 8 (+0.4-0.5% slots); photo finetune rows on the one-row pad path 5/5 without, 0/5 with — job 195933, closed (COMPLETED 0:0, 4:36, MaxRSS 5.9 GB).

**Open, and running**
- G0 feasibility gate, full (80 rows + 100 photo finetune rows) — job 195934 RUNNING on homer-016 since 18:46.
- provisional (2 rows only): the question's slots grow the prompt's slot budget by ≈ 13% on photos and ≈ 7% on text, above the law's 5% line, so a GAIN on those sets would not count (a loss still does); G0 full gives the 20-row numbers.
- Identity check of the law's md5 rule (seed-42 control, question plain, new code, first 100 documents rows, cap 512) — job 195935 PENDING, starts if G0 full exits 0. Read with `scripts/qmem/identity_read.py` against longread's file.
- provisional: the control's cap-512 documents score is now known for seed 42: judge .650, n 1,500 (campaign longread's file `expQ/longread/ctl_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`, job 195853). It replaces the cap-32 .649 of the headline once longread's health check passes.

## Owned jobs (jobid | arm | state | rows | eta | note)
| 195933 | G0 trial + arm U | COMPLETED 0:0, closed PASS | 2 rows × 4 sets + 5 photo rows | — | `expQ/qmem/g0_195933.out` |
| 195934 | G0 full + arm U | RUNNING (homer-016, 18:46) | 20 rows × 4 sets + 100 photo rows | ~19:00 | `expQ/qmem/g0_195934.out`, `--ok-exit 3,4,5,6`, `--time 0:45:00` |
| 195935 | identity cell | PENDING afterok 195934 | first 100 documents rows | ~19:30 | `eval_mm_4b.sh expQ/qmem/zs_P_s42/model pisco 100 …mm_docqa_1500_1m`, MNT=512 PX=1003520 JUDGE=0; log `eval_mm_4b_195935.out`; file `expQ/qmem/zs_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m_lim100.json` |

## Adopted jobs
(none — longread's 195853-195857 and the daemon are a sibling's, never touched)

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| U unit tests | done (195861; again in 195933) | — |
| G0 feasibility | trial 195933 PASS → full 195934 running | read `expQ/qmem/g0_195934/g0.json`: (a) 80/80, (b) 80/80 + mixed compress finite, (c) medians, (d) ≥10×; FAIL (a)/(b) → BLOCKED.md, campaign stops |
| identity (md5 rule) | 195935 queued | `python3 -I scripts/qmem/identity_read.py expQ/qmem/zs_P_s42/eval/…_lim100.json expQ/longread/ctl_P_s42/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json` → 100/100 = pass; FAIL → BLOCKED.md |
| A zero-shot | launcher written (`scripts/qmem/eval_qc.sbatch MODEL A [LIMIT]`, bash -n OK, not yet run) | next wake: trial `… zs_P_s42/model A 20` → full s42 + s43 `afterok` (3 submissions) |
| R readback probe | `scripts/qmem/probe_question_ae.py` + `.sbatch` written (py_compile / bash -n OK, never run) | the wake after arm A's launch: trial `… 5` then full `… 100` (rates 4/8/16/32, start model P, 100 questions per house set, plain-text repeat control) |
| gate-1 smoke of Q | `scripts/qmem/ft_qc.sbatch` not written | before the owner checkpoint, so the release launches at once |
| Q compress-query finetune | waits on the owner checkpoint (BLOCKED.md with G0 + R + A) | — |
| Q2 second rate | owner checkpoint, outside the budget | — |

## Health evidence this wake
- Scripts written (all under `scripts/qmem/`): `g0_qslots.py` fccd499d + `g0_qslots.sbatch` 07a45fc5 (G0 + arm U),
  `identity_read.py` (stdlib; smoke on the login node: a file against itself 1,500/1,500 PASS; seed 43 against seed 42
  969/1,500 FAIL, so it can pass and fail), `eval_qc.sbatch` (bash -n OK).
- G0's eval-path check runs `scripts/eval_mm_docqa.gen_pisco` itself (prompt and compressor tensors captured, stopped
  before compress); the finetune path is `torch_call` with `finetune_mm.yaml`'s collator kwargs (pad 64).
- Symlinks `expQ/qmem/zs_P_s42/model` → `expQ/rebuild/ft_P_s42/model`, `zs_P_s43/model` → `ft_P_s43/model` (arm A, identity).
- md5 at launch: `eval_mm_4b.sh` 09ae66f9, `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748,
  `scripts/paired_judge.py` a3cc13b2, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 8ca0cd51; git 6225056.
- Node rule: GPU cells exclude `homer-[005-009],homer-[011-014],homer-017,homer-019` (CUDA Error 802 after the
  2026-12-09 reboots; image answers move on 005-009). homer-016 runs fine (0 MiB at start = before the model loads).
- Cells used: 5 of 30 (195860, 195861 from the pisco chat; 195933-195935). GPU-h used: < 0.1 so far.

## Blockers / needs the owner
(none yet — the owner checkpoint comes after G0, probe R and arm A)
