# STATE — campaign instr   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- G0 feasibility PASS — a fixed instruction can sit on the compressor side while the decoder keeps the real question, through new files only (job 196759, COMPLETED 0:0 10:04 homer-018, 100 documents rows, OSCAR model s42):
  - (a) the new reader with the row's own question = `eval_mm_4b.sh QD=1`: 100/100 predictions, `<MEM>` counts and prompt tokens identical;
  - (b) decoder prompt with an instruction = the `none` prompt once each `<MEM>` run is collapsed, 100/100 (I1 and I1×20), `<MEM>` consistency 100/100; the only difference is a constant +2 slots per page with I1 (400/400 pages) and +31 with I1×20 (400/400), row totals = `none` + the pages' growth 100/100 (`expQ/instr/qd_s42/eval/mm_docqa_instrcount-*_lim100.json`);
  - (c) slots per page `none` 92.9 → I1 +2.15%, I1×20 +33.36% (bar ≥ 10%), 400/400 pages grown;
  - (d) reported: 100/100 current-code `QD=1` answers equal the recorded pre-merge file (job 195793). 0 `exceeds` lines.
- G0 plumbing smoke: 5/5 on every check (job 196758, COMPLETED 0:0 8:27 homer-010); decides nothing.

**Open, and running**
- Gate 1, documents, n 1,500 each, all PENDING on gpu-be (Resources):
  - OSCAR model s42 — no prefix / question / I0 / I1 / I2 — job 196760 (`--time 5:00:00`).
  - OSCAR model s43 — same five — job 196868 (`--time 7:00:00`).
- Arm C (gate 1b, reported), documents, n 1,500 each: ordinary finetune s42 — no prefix / I0 / I1 / I2 — job 196869; s43 — job 196870 (`--time 5:40:00` each).
- When all four are done: pair every instruction with its model's `none` read, the I0 format control, the known positive (question − none ≥ +10 / +5 pt), then choose the instruction for the photo / text / mixed guards.

## Done this wake (2026-12-12 08:10)
- Read G0's result (above) and closed 196758 / 196759 with verdicts.
- Launched OSCAR s43 (196868) and both ordinary finetunes (196869, 196870), documents, same exclude list, same code md5s as 196760: eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, paired_judge b1b5135d, model 2a1cc007, mm_collator 5a8bb256, eval_instr ffecc1f6, instr_collator 5eaace5b, instructions e7d68c79, read_instr 4a5e90e7; git 77a751a (scripts/instr committed in f2ca900).
- `--time` now measured: one documents read ≈ 28 min (196714 on homer-010: generation 1,416 s + loads and judge ≈ 4 min), × prefixes × 3. 196760 was sized at 5:00 for 5 reads from a guess (= 2.1× the measured 2:20; a TimeLimit can only go down), so it stays; on TIMEOUT the pre-authorised relaunch uses 7:00.
- Answered the verifier: (1) G0 (b) reading — now backed by the per-page count above (the only change is a constant slot count per page = the instruction's own slots, which the law's health line already expects); (2) the toy-file test of `g0_check.py` is superseded by its real run (rc 0, PASS); (3) the read time is now measured (known_issues.md row).
- Answered the code review (mixed set and `gen_pisco_mixed`): not an issue — `gen_pisco_mixed` runs only with `--raw_policy` ≠ none (`scripts/eval_mm_docqa.py:746`), `eval_mm_4b.sh` sets it only from env `RAW` (line 37) and `read_instr.sbatch` refuses `RAW`; so mixed reads go through `gen_pisco` on both sides (known_issues.md row).
- `docs/instruction_compression.md` status section rewritten with G0's numbers. `expmon display --exp instr` refreshed; it omits the closed G0 cells (gripe +1 on 43db294f).

## Owned jobs
| job | arm | state | rows | note |
|---|---|---|---|---|
| 196760 | gate 1, OSCAR s42, documents | PENDING (Resources) | 5 × 1,500 | none, query, I0, I1, I2; expected ≈ 2:20 |
| 196868 | gate 1, OSCAR s43, documents | PENDING (Resources) | 5 × 1,500 | same five; expected ≈ 2:20 |
| 196869 | arm C, ordinary finetune s42, documents | PENDING (Resources) | 4 × 1,500 | none, I0, I1, I2; expected ≈ 1:50 |
| 196870 | arm C, ordinary finetune s43, documents | PENDING (Resources) | 4 × 1,500 | same four; expected ≈ 1:50 |

## Adopted jobs
(none — every other running job belongs to firstshot, longread, qmem, the daemon or the owner's mm_rrk_data)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS** (196759) | — |
| A0 anchors (none / question) | inside 196760 / 196868 | known positive: question − none ≥ +10 pt (s42) / ≥ +5 pt (s43); fail → gate 1 decides nothing |
| I. instructions on OSCAR s42 + s43 | queued | gate 1 at both seeds, incl. the I0 format control and "not below the ordinary finetune read plain" (196869/196870 `none`) |
| C. instructions on ordinary finetunes | queued | gate 1b (reported) |
| G. guards photos / text / mixed | after the documents reads | the best instruction + its `none` anchor on each set, both OSCAR seeds (≈ 12 reads, ≈ 3.6 GPU-h) |
| T. instruction finetune | not started; owner checkpoint first; `ft_instr.sbatch` not written | BLOCKED.md after gate 1 |

## Budget
GPU-h used ≈ 0.3 (G0 smoke + G0). Queued ≈ 8.4 (18 documents reads × 28 min). Round 1 committed 15 → ≈ 6.3 left for the guards after the documents reads. Cells: 6 of 25.

## Health evidence this wake
- G0 log: 0 `exceeds` lines, rc 0 for every prefix.
- Evals exclude `homer-[005-009]` (image answers move there) and `homer-[011-014],homer-017,homer-019` (booted 2026-12-10, NVSwitch Error 802 risk) — the same list on all four read jobs so they pair.
- Free GPUs at wake: 1 on gpu-be. Disk 4.0 T free.

## Blockers / needs the owner
(none)
