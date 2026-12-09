# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 04:21-05:00. Woken by: the full long-row build ended (wait condition). Outcome: build passed; the full audit, the new finetune launcher's config check and the first GPU smoke are chained; arm C still waits for the owner.

## TL;DR — where this leaves the question
**Settled** (plumbing only; nothing about the science yet)
- Arm F full build passes: `data/longread_docpages_v1` = the control's 20,000 document rows in their order, 3,000 of them long = 1,000 each at 10 / 20 / 40 pages (docmatix 1,476, docvqa 1,060, infographic_vqa 317, chartqa 147); 4,745 source rows held 5 documents, all cut to 4; 18 GB (the source's data shards are 11 GB; page images copied as bytes, never re-encoded); COMPLETED 0:0 in 6:08 — job 195787, closed.
- The new finetune launcher `scripts/longread/ft_long.sbatch` resolves a config that differs from the control's (`expQ/rebuild/ft_P_s42/training_config.yaml`) in exactly the 3 allowed keys, 0 unexpected (output pasted below) — job 195789, closed.
- Arm F smoke build and smoke audit pass (60 long rows; `<MEM>` slots 1,200 / 2,396 / 4,794 at 10 / 20 / 40 pages, longest decoder prompt 5,106 ≤ 6,144; 200 / 200 untouched rows give the control's exact decoder input) — jobs 195785 / 195786, closed.
- Arm C's three cap-512 cells were each launched 3 times and every attempt died of a node fault: homer-011 (instant kill, 195757-195759), homer-012 and homer-013 (CUDA Error 802, eval on CPU, 195760-195762 / 195767-195769); all 9 closed "node fault".
- The finetune's held-out rows and row order are fixed run to run: `pisco/train.py` seeds numpy at line 259 inside `__main__` before `main()` runs, so `train_test_split` (line 197) is seeded; the shuffles at lines 192 / 199 use seed 42. The verifier was right; the earlier "may differ run to run" note is withdrawn. provisional (inferred, not measured): because the long set keeps the 20,000 + 8,000 row counts, the arm sees the same row order and the same 64 held-out rows as the control.

**Open, and running**
- Arm F1 audit on ALL 3,000 long rows + 200 untouched rows (the law asks for 200 long rows; this is a superset) — job 195788 RUNNING, CPU.
- Arm F2 GPU smoke, 20 steps = 1,280 rows on the real mix — job 195790 PENDING on 195788 (afterok; 195789 already passed).
- Arm C (the yardstick at answer cap 512): nothing queued; BLOCKED.md asks the owner for a 4th launch (≈ 15 GPU-h, only on nodes booted 2026-12-07).
- provisional: the nodes rebooted 2026-12-09 23:49 to 2026-12-10 00:57 (homer-011, 012, 013, 014, 017, 019) are unsafe for GPU jobs; 3 of 6 shown broken, 014 / 017 / 019 untested on GPU. CPU jobs run fine on homer-012 (195785 / 195786 / 195787 / 195788).

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195788 | F1 | RUNNING (homer-012) | `audit_long_rows.sbatch docpages_v1 6144 0 200` | ~30 min | CPU `-p gpu-be --gres=gpu:0 -c 8 --mem 48G --time 1:30:00` (= 3 × smoke 1:13 scaled by pages ≈ 29 min) |
| 195790 | F2 | PENDING (Dependency) | `ft_long.sbatch 42 20` | ~1-1.5 h after start | `-p gpu -C gpu_a100 -c 8 --mem 48G --time 2:00:00`, excludes the rebooted nodes; afterok 195788:195789 |
| 195789 | F2_cfg | COMPLETED, closed | `ft_long.sbatch 42 cfg` | — | 1:00, homer-010 |
| 195787 | F | COMPLETED, closed | full build `docpages_v1` | — | 6:08, MaxRSS 59.5 GB (above `--mem 48G`; gpu-be does not enforce it, known_issues.md) |
| 195785 / 195786 | F | closed | smoke build / smoke audit | — | — |
| 195757-195759 / 195760-195762 / 195767-195769 | C | closed | the three cap-512 cells, launches 1 / 2 / 3 | — | node faults |

Arm C cells, unchanged since the first launch (`.expmon/runs.jsonl`): `scripts/longdoc/eval_seq.sbatch`, env `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`; control s42 / s43: `expQ/longread/ctl_P_s4{2,3}/model pisco` docs, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` p10, p40, `--time 18:30:00`; uncompressed: `ctl_P_s42/model base` docs, photos, `CML=4096` text, `--time 12:00:00`. md5s: eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001. Exact relaunch lines: BLOCKED.md.
Arm F md5s this wake: build_long_rows.py 40f3a7ad, audit_long_rows.py f8a9fb9a, ft_long.sbatch f8f766d0, config_check.py 29ad1852, mm_collator.py 12d80001, model.py 2a1cc007; git be72dc7 + the new `scripts/longread/ft_long.sbatch` (the tick commits it).

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | waits for the owner (BLOCKED.md) | on a REQUEST: the three launch lines of BLOCKED.md; within 15 min each log must show no `Error 802` and `expmon occupancy` > 0 MiB (else kill, stop). When they end: health per file (all rows judged, 0 unparseable, `<MEM>`s = p10 1,689,350 / p40 6,757,206, answers at the cap < 5%), then the re-run check (`base` on `longdoc_pages_1500_p10` at `MNT=512` ≥ 99.5% equal to 192287), then the CPU known-positive control of Δ_drop (`length_effect.py` on arm U's files: +2.8 / +3.3 within ±0.1, self-pair 0). Then close hand-off 183140 for qcomp |
| F. feasibility | F1 audit running; F2 smoke chained | next wake: (1) F1 bars from `data/longread_docpages_v1/audit.json`: errors 0, slots p50 ≥ 1,000 and max ≥ 4,000, prompt over 6,144 = 0, untouched 200 / 200 same ids and `<MEM>` count, gold bins 5-15% each, free disk ≥ 200 GB; if a bar fails, kill 195790 if it still runs; (2) F2 from `expQ/longread/ft_195790.out`: in-job config check 0 unexpected, no OOM, loss finite, s/step from step 10 to 20 × 437 ≤ 18 h, MaxRSS, peak GPU memory; (3) docs/longread.md first version; (4) owner checkpoint (BLOCKED.md: arm F numbers, both F2 readings below, arm C's table when it exists) |
| T. long-input finetune | not started | owner checkpoint first |

F2: how it is read (owner decides at the checkpoint; the law's F2 line is NOT reworded by the loop):
- The law says "20 steps, the 40-page rows first". The finetune shuffles its rows (`pisco/train.py:192,199` and the Trainer's sampler) and `pisco/**` may not be edited, so no launch can put the 40-page rows first. The smoke runs on the real mix: 1,000 of the 28,000 rows are 40-page rows, ≈ 46 expected in the 1,280 smoke rows (a smoke with none: p ≈ e^-46). At bs 1 each row is its own forward pass, so one 40-page row already tests the worst-case GPU memory.
- Reading 1 (real mix): s/step from step 10 to 20 × 437 is the projected wall of the planned run. Its noise: the 40-page rows in steps 10-20 are ≈ 23 ± 5, about ±7% on s/step.
- Reading 2 (literal, all 40-page rows): not measured. It would project a run made only of 40-page rows, which no planned run is, and costs ≈ 5 GPU-h over arm F's 2. The verifier (2026-12-10 03:51) holds that reading 1 relaxes the law; this is why the choice goes to the owner and not into the law.
- provisional estimate before the smoke: the long set has 146,000 pages per epoch against the control's 88,000 (×1.66) and ≈ 1.6× the decoder tokens, so the full run projects ≈ 10:48 × 1.6 ≈ 17-18 h, at the 18 h bar. If reading 1 lands over 18 h, the law's lever is the subset size (fewer 40-page rows).

## Health evidence this wake
- 195787: log `=== EXIT CODE 0 ===`, sacct COMPLETED 0:0 6:08 homer-012; `long_rows.json` counts 1,000 / 1,000 / 1,000 rows at 10 / 20 / 40 pages.
- 195789 (Patchable invariant for `ft_long.sbatch`; `bash -n` OK in the wake), its log:
  ```
  [config_check] …/expQ/longread/T_docpages_v1_s42_cfg/training_config.yaml vs …/expQ/rebuild/ft_P_s42/training_config.yaml; allowed: ['data.training_dataset', 'collator_kwargs.topk_docs', 'collator_kwargs.decoder_max_length']
    ALLOWED    collator_kwargs.decoder_max_length: 1024 -> 6144
    ALLOWED    collator_kwargs.topk_docs: 4 -> 40
    ALLOWED    data.training_dataset: '…/mm_ft_docpages_20k_1m_teacher:20000,…/mm_ft_natural_8k_teacher:8000' -> '…/longread_docpages_v1:20000,…/mm_ft…
  [config_check] 3 difference(s), 0 unexpected -> OK
  ```
  Cosmetic: `ft_mm_4b.sh`'s own FACTORS line always prints `topk=4 max_pixels=451584` (static text, the control's log shows the same); the resolved config is what counts.
- Verifier 0351: the homer-018 "31 GB, 99%" reading is dropped (not in any file); the `train_test_split` claim is withdrawn (see Settled); the stale owner question now says in its body that it is the same as the 4th-launch question (the tick restores its heading; known_issues.md row + gripe).

## Patch this wake (scripts/longread/, 38 new lines ≤ CAMP_PATCH_LINES 40)
- New `scripts/longread/ft_long.sbatch` (38 lines): the control's argv (`scripts/rebuild/ft.sbatch` arm P: lr 2e-5, 1,003,520 px, bf16 overrides, `+hf_training.seed=43` for s43, 28,000 rows, bs 1 × accum 64) + `++collator_kwargs.topk_docs=40 ++collator_kwargs.decoder_max_length=6144`, data `longread_<TAG>:20000` + natural `:8000`; config checked against the control of the SAME seed (`ft_P_s4{2,3}`), the run is killed on any unexpected key; modes `<seed> [STEPS|cfg] [TAG]`; outputs `expQ/longread/T_<TAG>_s<seed>[_smoke<N>|_cfg]`; refuses to overwrite a finished model.

## Submissions this wake
3 (195788, 195789, 195790), the cap. Cells used: 15 of 30. GPU-hours this wake: 0 so far (≤ 2 when 195790 runs).

## Hand-offs / news
- qcomp's hand-off 183140 (arm C's cap-512 house files, needed by ≈ 2026-12-10 18:00): held; nothing can be launched before the owner answers BLOCKED.md.

## Blockers / needs the owner
- BLOCKED.md: a 4th launch of the three arm-C cells (≈ 15 GPU-h, recommendation A). Arm F goes on meanwhile.
