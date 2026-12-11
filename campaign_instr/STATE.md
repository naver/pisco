# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- (none yet — wake 1, 2026-12-12 00:10)

**Open, and running**
- G0 feasibility (can a fixed instruction sit on the compressor side while the decoder keeps the real question, with new files only?): 5-row plumbing smoke job 196758 (held until the tick commits `scripts/instr/`), then the 100-row gate job 196759 (afterok 196758).
- Gate 1, first read: OSCAR model seed 42 on documents (n 1,500), prefixes none / question / I0 / I1 / I2 in one job, job 196760 (afterok 196759: runs only if G0 passes).
- Next wake (on G0's end): launch the same read on OSCAR seed 43 and on the two ordinary finetunes (arm C).

## Done this wake
- Wrote the round-1 code under `scripts/instr/` (no shared file touched; shared md5s at launch eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256 — same set as firstshot's gate-2 reads 196714/196715):
  - `instructions.py` e7d68c79 — I0 / I1 / I2 strings, `<id>x<k>` repeat for G0 (c) only, md5 helper.
  - `instr_collator.py` 5eaace5b — `InstrFineTuningCollator`: the parent's OSCAR path (`query_dependent=True`) with the fixed instruction passed in place of the question inside `example_chunks`; decoder prompt keeps the real question (eval and `torch_call`). No instruction = the plain collator.
  - `eval_instr.py` ffecc1f6 — imports `scripts/eval_mm_docqa.py` (never edited), reuses `gen_pisco` / `score` / the record and summary keys; adds per row `mems_per_doc`, `prompt_nomem_md5` (prompt with each `<MEM>` run collapsed), `n_mems_consistent`, `answer_tokens`; summary adds the instruction, its md5 and token count (refuses > 16), `at_cap`, code md5s. `--prefix rowq` = the row's own question through the instruction path (G0 (a) only). `--count_only` = no forward.
  - `read_instr.sbatch` 4a5e90e7 — one model × one set, a comma list of prefixes in one job; `none` / `query` call `eval_mm_4b.sh` unchanged (QD=0/1), `I*` call `eval_instr.py` + the rubric judge; regime fixed (MNT 512, PX 1003520; documents/photos TOPK 4, text CML 4096, mixed TOPK 8 CML 2048); requeue markers per prefix.
  - `g0_instr.sbatch` a9defc1d + `g0_check.py` e2cb99e2 — G0 in one job. `g0_check.py` was unit-tested on toy files on the login node (stdlib): PASS case rc 0, an (a) difference rc 3, a flat ×20 counter rc 5.
- Model cells (symlinks, outputs go to each cell's `eval/`): `expQ/instr/qd_s42|qd_s43/model` → `expQ/qcomp/ft_qd_s4{2,3}/model`; `expQ/instr/ftP_s42|ftP_s43/model` → `expQ/rebuild/ft_P_s4{2,3}/model`.
- Reading of G0 (b) written in known_issues.md: the prefix adds `<MEM>` slots by design, so "byte-equal" = equal once each `<MEM>` run is collapsed; the slot count is (c)'s measure.

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| job | arm | state | elapsed | rows | note |
|---|---|---|---|---|---|
| 196758 | G0 smoke | PENDING (held until commit) | 0 | 5 documents rows | `--time 1:00:00`, JUDGE=1 |
| 196759 | G0 | PENDING (afterok 196758) | 0 | 100 documents rows | `--time 1:00:00`; exit 3 = (a)/(b) FAIL → campaign stops; 5 = (c) FAIL → a bug |
| 196760 | gate 1, OSCAR s42, documents | PENDING (afterok 196759) | 0 | 5 × 1,500 | `--time 5:00:00` = 5 reads × ~20 min (qcomp 195793) × 3 |

## Adopted jobs
(none — every running job in the project belongs to firstshot, longread, qmem, the daemon or the owner's mm_bench)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | smoke + gate queued | exit 0 → reads go on; exit 3 → BLOCKED.md + `waiting-owner`; exit 5 → fix the counter, re-run |
| A0 anchors (none / question) | inside each read job | known positive: question − none ≥ +10 pt (s42) / ≥ +5 pt (s43) |
| I. instructions on OSCAR s42 + s43 | s42 queued (196760); s43 next wake | gate 1 at both seeds, with the I0 format control |
| C. instructions on ordinary finetunes s42 + s43 | next wake | gate 1b (reported) |
| G. guards photos / text / mixed | after documents | winning instruction + its none anchor |
| T. instruction finetune | not started; owner checkpoint first; `ft_instr.sbatch` not written | BLOCKED.md after gate 1 |

## Budget
GPU-h used: 0 (round 1 committed 15). Cells: 3 of 25.

## Health evidence this wake
- No job of this campaign has run yet. Free GPUs at wake: 1 on gpu/gpu-be. Disk 4.3 T free.
- Evals exclude `homer-[005-009]` (image answers move there) and `homer-[011-014],homer-017,homer-019` (booted 2026-12-10, NVSwitch Error 802 risk; boot times re-checked this wake, unchanged).

## Blockers / needs the owner
(none)
