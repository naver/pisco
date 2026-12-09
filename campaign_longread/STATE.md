# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 03:51-04:25. Woken by: the qcomp hand-off + the schedule. Outcome: arm F's CPU chain ran (smoke build and smoke audit passed, full build running); arm C still waits for the owner.

## TL;DR — where this leaves the question
**Settled** (plumbing only; nothing about the science yet)
- Arm F smoke build passes: 2,000 rows (every 10th of the 20,000 document rows) → 60 long rows at 10 / 20 / 40 pages over all 4 sources (docmatix 29, docvqa 22, chartqa 6, infographic_vqa 3), 1.2 GB, COMPLETED 0:0 in 46 s — job 195785, closed.
- Arm F smoke audit passes (60 long rows, too few to read the gold-position bar): 0 collator errors, `<MEM>` slots 1,200 / 2,396 / 4,794 at 10 / 20 / 40 pages (max 4,816), longest decoder prompt 5,106 tokens ≤ 6,144 (0 over), 200 / 200 untouched rows give the control's exact decoder input, natural set 8,000 / 8,000 rows hold 1 document — job 195786, closed.
- The same-document rule had to change before the first run: the ids are `<source>-<doc>-<qa>` (`scripts/build_mm_finetune.py:134`), so the eval's 12-character rule rejects every `infographic_vqa-…` row (assert crash) and lets another question of the same `docvqa-21` document through. Now `query_id.rsplit("-", 1)[0]`; questions per document in the smoke: docmatix 1,000 rows / 730 docs, docvqa 700 / 456, infographic 200 / 127, chartqa 100 / 50 — job 195785. known_issues.md row added.
- Nodes homer-011 (instant kill, 3 cells 195757-195759), homer-012 and homer-013 (CUDA Error 802, eval on CPU, 6 cells 195760-195762 / 195767-195769) broke arm C's GPU evals; all 9 closed "node fault". CPU jobs run fine on homer-012 (195785 / 195786 / 195787).
- homer-016 and homer-018 run GPU jobs now: qcomp's 195784 (homer-016, 23 GB, 75%) and 195782 (homer-018, 31 GB, 99%), `expmon occupancy` 2026-12-10 04:10.

**Open, and running**
- Arm F full build `data/longread_docpages_v1` (1,000 rows each at 10 / 20 / 40 pages of the 20,000; every row cut to 4 documents): job 195787 RUNNING on homer-012, past the long-row step for 20,000 / 20,000 rows, saving.
- Arm C (the yardstick at answer cap 512): no live cell; each of the three cells was launched 3 times, all node faults → BLOCKED.md asks the owner for a 4th launch (≈ 15 GPU-h, only on nodes booted 2026-12-07). Count corrected this wake (the verifier was right: it said "third").
- provisional: the nodes rebooted 2026-12-09 23:49 to 2026-12-10 00:57 (homer-011, 012, 013, 014, 017, 019) are unsafe for GPU jobs; 3 of 6 shown broken, 014 / 017 / 019 untested on GPU.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195787 | F | RUNNING | full build `docpages_v1` (20,000 rows, 3,000 long) | minutes (smoke: 46 s for 2,000 rows) | CPU, homer-012, `-c 8 --mem 48G --time 6:00:00` |
| 195786 | F | COMPLETED, closed | smoke audit | — | 1:13, MaxRSS 16 GB |
| 195785 | F | COMPLETED, closed | smoke build `smoke_v2` | — | 0:46, MaxRSS 6.8 GB |
| 195757-195759 / 195760-195762 / 195767-195769 | C | closed | the three cap-512 cells, launches 1 / 2 / 3 | — | homer-011 / 012 / 013 node faults |

Arm C cells, unchanged since the first launch (`.expmon/runs.jsonl`): `scripts/longdoc/eval_seq.sbatch`, env `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`; control s42 / s43: `expQ/longread/ctl_P_s4{2,3}/model pisco` docs, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` p10, p40, `--time 18:30:00`; uncompressed: `ctl_P_s42/model base` docs, photos, `CML=4096` text, `--time 12:00:00`. md5s: eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001. Exact relaunch lines: BLOCKED.md.
Arm F md5s this wake: build_long_rows.py 40f3a7ad, audit_long_rows.py f8a9fb9a, mm_collator.py 12d80001; git d73b348 + the uncommitted `scripts/longread/` patch (the tick commits it).

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | waits for the owner (BLOCKED.md) | on a REQUEST: the three launch lines of BLOCKED.md; within 15 min each log must show no `Error 802` and `expmon occupancy` > 0 MiB (else kill, stop). When they end: health per file (all rows judged, 0 unparseable, `<MEM>`s = p10 1,689,350 / p40 6,757,206, answers at the cap < 5% by the tokenizer rule in known_issues.md), then the re-run check (`eval_mnt.sbatch <ctl_P_s42/model> base 1407 eval_data/longdoc_pages_1500_p10`, env `CML=1024 MNT=512 PX=1003520 TOPK=1000`, ≥ 99.5% of answers equal to 192287), then the CPU known-positive control of Δ_drop (`length_effect.py` on arm U's files: +2.8 / +3.3 within ±0.1, self-pair 0). Then close hand-off 183140 for qcomp |
| F. feasibility | full build running | next wake: (1) verdict 195787 (rows 20,000, long 3,000 by size, bytes, no assert); (2) F1 audit on ALL 3,000 long rows (a superset of the law's 200; stricter) + 200 untouched: `audit_long_rows.sbatch docpages_v1 6144 0 200`, CPU, same flags, `--time` = 3 × measured wall (smoke 1:13 for 60 + 200 rows → scale by rows: ≈ 40 min → `--time 2:00:00`); (3) write `scripts/longread/ft_long.sbatch` = `scripts/rebuild/ft.sbatch` arm P path with `DATA=data/longread_docpages_v1:20000,natural:8000`, `++collator_kwargs.topk_docs=40 ++collator_kwargs.decoder_max_length=6144`, REC = `expQ/rebuild/ft_P_s4{2,3}/training_config.yaml`, ALLOW = those 3 keys (+ `hf_training.max_steps` in a smoke), outputs under `expQ/longread/`; invariant: `bash -n` + its `cfg` mode (CPU) listing only those keys; (4) F2 GPU smoke, design below |
| T. long-input finetune | not started | owner checkpoint first (BLOCKED.md with arm C's table + arm F's numbers) |

F2 design (to settle when `ft_long.sbatch` exists; facts checked 2026-12-10):
- "20 steps, the 40-page rows first" cannot mean 40-page rows only: 1,280 rows × 40 pages is ~10× a normal step (≈ 2,560 vs ≈ 220 page compressions per step), hours of A100 over arm F's 2 GPU-h, and its s/step would project the all-40-page worst case, not the run. Plan: 20 steps on the real mix (`docpages_v1`), where 1,000 of 28,000 rows are 40-page rows → ≈ 46 of them in 20 steps (≈ 2.3 per step; a step with none has p ≈ e^-2.3 ≈ .10), so the worst-case memory is hit from the first steps and s/step projects the real run directly. Law wording to clarify then (tightening only).
- provisional, to check: `pisco/train.py:197` calls `train_test_split` BEFORE `np.random.seed(42)` (line 259), so which 64 rows are held out, and hence the row order, may differ run to run (the control's seeds too). If true, "the same row order" in arm T's held-constant list is not something any run controls; it is shared run-to-run noise, not a confound of arm T.
- The control's resolved config (`expQ/rebuild/ft_P_s42/training_config.yaml`): docpages `:20000` + natural `:8000`; `compressor_max_length 256, decoder_max_length 1024, topk_docs 4`; no teacher inputs. Control wall 10:48 for 437 steps (194989), MaxRSS 23 GB under `--mem 36G`. qcomp's control smoke: 87.4 s/step (195755).

## Health evidence this wake
- 195785: log `=== EXIT CODE 0 ===`, `sacct` COMPLETED 0:0 0:46 homer-012; `long_rows.json` lists 60 long rows; 479 / 2,000 source rows held 5 documents (cut to 4).
- 195786: `data/longread_smoke_v2/audit.json` (numbers above); `same_mismatch_ctl_at_cap` 0 (the code review's suggestion, added this wake); gold bins 7.6 / 12.1 / 10.6 / 9.1 / 10.6 / 10.6 / 13.6 / 15.2 / 7.6 / 3.0 % on 66 gold pages (n too small for the 5-15% bar; the full audit reads it on ~3,300).
- Code review 0251 (1 suggestion, 0 critical): applied — the audit now counts untouched-row mismatches where the control's prompt hit its 1,024 cap (0 of 200).
- Verifier 0251: the "third launch" count was wrong (it is the 4th); BLOCKED.md fixed. The rebooted-node claim stays provisional.

## Patch this wake (scripts/longread/, 35 changed lines ≤ CAMP_PATCH_LINES 40)
- `build_long_rows.py`: same-document key `query_id.rsplit("-", 1)[0]` (was `[:12]`); `--smoke N` (N rows spread over the set, `step` written to `long_rows.json`); `long_rows.json` gains `step`, `docs_by_source`, `rows_by_source`, `qid_examples`. `build_long_rows.sbatch`: 5th arg SMOKE.
- `audit_long_rows.py`: built row i ↔ source row i × step; `same_mismatch_ctl_at_cap`. Syntax: `py_compile` + `bash -n` OK; smoke-tested by 195785 / 195786.
- `ft_long.sbatch` NOT written this wake (it would pass the 40-line cap; griped the ambiguity).

## Submissions this wake
3 (195785, 195786, 195787), the cap. Cells used: 12 of 30. GPU-hours this wake: 0 (CPU only).

## Hand-offs / news
- qcomp's hand-off 183140 (arm C's cap-512 house files, needed by ≈ 2026-12-10 18:00): claimed, noted, held until `campaign_longread/REQUEST` exists. Nothing can be launched before the owner answers.

## Blockers / needs the owner
- BLOCKED.md: a 4th launch of the three arm-C cells (≈ 15 GPU-h, recommendation A). Arm F goes on meanwhile.
