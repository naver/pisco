# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 05:51-06:05. Woken by: the 20-step GPU smoke ended (wait condition). Outcome: the feasibility gate (arm F) passes; the Δ_drop known-positive control passes; both remaining steps (arm C yardstick, arm T seed 42) wait for the owner in BLOCKED.md. NEXT `waiting-owner`.

## TL;DR — where this leaves the question
**Settled** (plumbing and controls; nothing about the science yet)
- Arm F feasibility gate PASSES on both halves:
  - F1 audit on ALL 3,000 long rows (law asks 200) + 200 untouched rows through the real collator: 0 `<MEM>`-count errors; slots per long row p50 2,395 (bar ≥ 1,000), max 4,843 (bar ≥ 4,000), by size 1,198 / 2,396 / 4,791 at 10 / 20 / 40 pages; longest decoder prompt 5,134, 0 over 6,144; untouched rows equal the control's input 200 / 200 (ids and `<MEM>` count); gold-page depth 9.6-10.8% per tenth (bar 5-15%, 3,413 gold pages); 18.5 GB built, 4,802 GB free — job 195788, closed.
  - F2 GPU smoke, 20 steps × 64 = 1,280 rows = 0.046 epoch on the real mix: in-job config check 0 unexpected differences; no out-of-memory on one A100 80 GB, peak GPU memory 60,054 MiB (sacct `gres/gpumem`), GPU 97% busy; loss .555 at step 10, .522 at step 20 (control at the same steps .575 / .535, other lr schedule), eval loss .481, no NaN; 130.5 s per step from step 10 to step 20 → 437 steps = 15.8 h (bar ≤ 18 h); host MaxRSS 42.9 GiB; COMPLETED 0:0 51:40 on homer-020 — job 195790, closed.
- Long-row mix for the full run: the law's starting 3,000 rows kept (written into CAMPAIGN.md's arms paragraph with the slot histogram, as the law asks before seed 42).
- Δ_drop known-positive control PASSES: `scripts/longdoc/length_effect.py --strip_bucket` on arm U's recorded files gives D +.0284 (s42) / +.0334 (s43), equal to the recorded values at n 1,407; a file paired with itself gives exactly 0 at both seeds — job 195792, closed. First try 195791 was my launch fault (no `--strip_bucket`: the 10- and 40-page files tag ids `__p10` / `__p40`, so 0 questions in common), closed.
- Earlier this campaign: full long-row build `data/longread_docpages_v1` (20,000 rows in source order, 3,000 long) — job 195787; launcher config check, 3 allowed differences, 0 unexpected — job 195789; smoke build / audit — jobs 195785 / 195786; all closed.
- Arm C's three cap-512 cells were each launched 3 times; every attempt died of a node fault (homer-011 instant kill 195757-195759; CUDA Error 802 on homer-012 195760-195762 and homer-013 195767-195769); all 9 closed "node fault".
- provisional (inferred, not measured): because the long set keeps the 20,000 + 8,000 row counts, the arm sees the same row order and the same 64 held-out rows as the control (`pisco/train.py` seeds numpy at line 259 before `main()`; shuffles at lines 192 / 199 use seed 42). Covers row order only, not the collator's per-row random draws.
- provisional: about 46 of the 1,280 smoke rows were 40-page rows (1,000 / 28,000 × 1,280; not counted), so the worst-case memory was almost surely hit.

**Open, and running**
- Nothing is running for this campaign.
- Arm C (yardstick at answer cap 512): waits for the owner (BLOCKED.md question 1, a 4th launch, ≈ 15 GPU-h).
- Arm T seed 42: waits for the owner checkpoint (BLOCKED.md question 3, ≈ 20 GPU-h; exact launch line there).
- provisional: the nodes rebooted 2026-12-09 23:49 to 2026-12-10 00:57 (homer-011, 012, 013, 014, 017, 019) are unsafe for GPU jobs; 3 of 6 shown broken, 014 / 017 / 019 untested. homer-020 (booted 2026-12-07) ran the GPU smoke cleanly (195790); CPU jobs run fine on homer-012.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195792 | T_ctl | COMPLETED, closed | Δ_drop known-positive control | — | 0:22 homer-020, CPU, `dctl.sbatch` a86be7dd |
| 195791 | T_ctl | FAILED, closed | same, launch fault | — | no `--strip_bucket` |
| 195790 | F2 | COMPLETED, closed | `ft_long.sbatch 42 20` smoke | — | 51:40 homer-020 |
| 195788 | F1 | COMPLETED, closed | `audit_long_rows.sbatch docpages_v1 6144 0 200` | — | 9:18 homer-012, MaxRSS 25.9 GiB |
| 195785-195787, 195789 | F | closed | builds, audit, config check | — | — |
| 195757-195762, 195767-195769 | C | closed | the three cap-512 cells × 3 launches | — | node faults |

Arm C cells, unchanged since the first launch (`.expmon/runs.jsonl`): `scripts/longdoc/eval_seq.sbatch`, env `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`; control s42 / s43: `expQ/longread/ctl_P_s4{2,3}/model pisco` docs, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` p10, p40, `--time 18:30:00`; uncompressed: `ctl_P_s42/model base` docs, photos, `CML=4096` text, `--time 12:00:00`. md5s: eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001. Exact relaunch lines: BLOCKED.md.
Arm T md5s at the smoke: ft_mm_4b.sh 4522a9fc, train.py c208fd69, model.py 2a1cc007, mm_collator.py 12d80001, mm_utils.py c3ddfd97, ft_long.sbatch f8f766d0, config_check.py 29ad1852; git 3286364.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | waits for the owner (BLOCKED.md q1 = q2, same question) | on a REQUEST: the three launch lines of BLOCKED.md; within 15 min each log must show no `Error 802` and `expmon occupancy` > 0 MiB (else kill, stop). When they end: health per file (all rows judged, 0 unparseable, `<MEM>`s = p10 1,689,350 / p40 6,757,206, answers at the cap < 5%), the re-run check (`base` on `longdoc_pages_1500_p10` at `MNT=512` ≥ 99.5% equal to 192287), then close hand-off 183140 for qcomp |
| F. feasibility | PASSED (195788, 195790) | nothing |
| T. long-input finetune | waits for the owner checkpoint (BLOCKED.md q3) | on a REQUEST: `gpucap land a100 1`, then the launch line of BLOCKED.md q3 (`-p gpu -C gpu_a100`, exclude the rebooted nodes, `-c 8 --mem 66G --time 20:00:00`, `ft_long.sbatch 42`); `wake-when job:<id>`; preview at checkpoint-100 (copy it before step 300: `save_total_limit 2`) beside the control's curve (.575 / .535 at steps 10 / 20; last-10 .392). Δ_drop reads use `length_effect.py --strip_bucket` |

## Health evidence this wake
- 195788: `audit.json` fields pasted in the verdict; log `=== EXIT CODE 0 ===`; sacct COMPLETED 0:0.
- 195790: config check lines `ALLOWED collator_kwargs.decoder_max_length 1024 -> 6144`, `ALLOWED collator_kwargs.topk_docs 4 -> 40`, `ALLOWED data.training_dataset …`, `ALLOWED hf_training.max_steps <absent> -> 20`, `4 difference(s), 0 unexpected -> OK`; step stamps `10/20 [26:03` and `20/20 [47:48` → 1,305 s / 10 steps; `trainer_state.json` epoch .0458 at step 20 (→ 437 steps per epoch); sacct `gres/gpumem=60054M, gres/gpuutil=97, mem=45032160K`.
- 195792: `s42: D +0.0284 vs recorded +0.0284 n=1407 -> OK; self-pair +0.0000 n=1407 -> OK`, same for s43, `DCTL PASS`.

## Code review (CODEREVIEW.md 0421, suggestion on `ft_long.sbatch`) — not applied, why
- Missing existence checks for the start model and data dirs: the smoke loaded both (195790), and the in-job config check stops a wrong setup within minutes. Low value.
- `tee` without `-a` overwrites `stdout.txt` on a requeue: the full loss history survives anyway in each checkpoint's `trainer_state.json` (logging every 10 steps), which is where health reads the last-10 loss. A launcher change now would also need its invariant re-run and make the full run use a launcher the smoke did not. Kept for a later relaunch if a requeue ever loses a number.

## Patch this wake (scripts/longread/, 33 new lines ≤ CAMP_PATCH_LINES 40)
- New `scripts/longread/dctl.sbatch` (33 lines, bash -n OK, md5 a86be7dd): the Δ_drop known-positive control (runs `length_effect.py`, never edits it). One fix after its first run: `--strip_bucket` on both calls (`scripts/longread/dctl.sbatch` — `TypeError: unsupported format string passed to NoneType.__format__` at `length_effect.py:69`).
- CAMPAIGN.md: the chosen long-row mix and its slot histogram written into the arms paragraph (the law asks for it before seed 42; no rule changed).
- `docs/longread.md`: first version (yardstick table empty, feasibility table, gate table empty).

## Submissions this wake
2 (195791, 195792) of the cap 3. Cells used: 17 of 30. GPU-hours this wake: 0 (CPU only); arm F spent ≈ 0.9 GPU-h of its 2.

## Hand-offs / news
- qcomp's hand-off 183140 (arm C's cap-512 house files, needed by ≈ 2026-12-10 18:00): held; nothing can be launched before the owner answers BLOCKED.md q1.

## Blockers / needs the owner
- BLOCKED.md q1 (= q2, a stale duplicate the tick restores): a 4th launch of the three arm-C cells (≈ 15 GPU-h, recommendation A).
- BLOCKED.md q3: the owner checkpoint before arm T seed 42 (≈ 20 GPU-h, recommendation A: start now, beside arm C).
