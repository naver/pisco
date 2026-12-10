# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 17:21-17:45. Woken by: the owner's REQUEST 17:11 ("yes to all!!" = option A of all three BLOCKED.md questions). Outcome: REQUEST executed — arm C's three answer-cap-512 evals relaunched (4th launch) and arm T seed 42 (the long-input finetune) started; plus the re-run check and a health cell. All run on nodes booted 2026-12-07, no GPU fault. REQUEST and BLOCKED.md deleted (every question answered). NEXT `wake-when job:195857,195859 max 4h` + `full`.

## TL;DR — where this leaves the question
**Settled** (plumbing and controls; nothing about the science yet)
- Arm F feasibility gate:
  - F1 (CPU audit) PASSES on ALL 3,000 long rows (law asks 200) + 200 untouched rows through the real collator: 0 `<MEM>`-count errors; slots per long row p50 2,395 (bar ≥ 1,000), max 4,843 (bar ≥ 4,000), by size 1,198 / 2,396 / 4,791 at 10 / 20 / 40 pages; longest decoder prompt 5,134, 0 over 6,144; untouched rows equal the control's input 200 / 200; gold-page depth 9.6-10.8% per tenth (bar 5-15%); 18.5 GB built — job 195788, closed.
  - F2 (20-step GPU smoke = 1,280 rows = 0.046 epoch) passes on the real row mix: config check 0 unexpected; no out-of-memory on one A100 80 GB, peak 60,054 MiB, GPU 97%; loss .555 / .522 at steps 10 / 20, eval loss .481, no NaN; 130.5 s/step → 437 steps = 15.8 h (bar ≤ 18 h) — job 195790, closed. The law's "40-page rows first" was not imposed (the trainer shuffles; `pisco/**` is never-patch); the owner was told this in the checkpoint question and said yes to option A (REQUEST 2026-12-10 17:11).
- Long-row mix for the full run: the law's starting 3,000 rows kept (in CAMPAIGN.md's arms paragraph).
- Δ_drop known-positive control PASSES: `length_effect.py --strip_bucket` on arm U's recorded files gives D +.0284 (s42) / +.0334 (s43) = recorded, n 1,407; self-pair exactly 0 — job 195792, closed (195791 = launch fault, no `--strip_bucket`, closed).
- Health wrapper `scripts/longread/health.sbatch` (md5 2f565900) smoke PASS on a judged file of qcomp (read-only): 1,500 rows, 1,500 judged, 0 unparseable, 0 at the cap, slots 662,293 = qcomp's own health file — job 195858, closed. Its wait-for-judge-marker branch is not yet exercised.
- Earlier: long-row build `data/longread_docpages_v1` (195787), launcher config check 3 allowed differences / 0 unexpected (195789), smoke build / audit (195785 / 195786); arm C's first 3 launches all died of node faults (195757-195762, 195767-195769, closed "node fault").
- provisional: whether the arm sees the same 64 held-out rows as the control is not shown: the split at `pisco/train.py:197` takes no seed and draws from the global numpy state (verifier 2026-12-10). It decides nothing (eval loss is not a gate). Row order: shuffles at lines 192 / 199 use seed 42.
- provisional: about 46 of the 1,280 smoke rows were 40-page rows (expected count 1,000 / 28,000 × 1,280, not counted), so worst-case memory was probably hit. The full run (below) will show it for certain: it sees all 1,000 forty-page rows.

**Open, and running** (all started 17:2x)
- Arm C, control s42 — 195853 on homer-016: house documents / photos / text, then 10-page and 40-page sets, cap 512. Model loaded, 0 `Error 802`, GPU 20 GB in use.
- Arm C, control s43 — 195854 on homer-016: same sets. GPU 22 GB in use.
- Arm C, uncompressed decoder — 195855 on homer-016: house documents / photos / text, cap 512. GPU 11 GB in use.
- Arm C re-run check — 195857 on homer-016: uncompressed decoder on the 10-page set at cap 512, all 1,407 rows, written as `…_p10_lim1407.json` so the recorded file 192287 is never overwritten. Pass = ≥ 1,400 / 1,407 answers equal to 192287.
- Arm C health of the 9 house files — 195859, PENDING (afterany 195855), then waits ≤ 120 min for each file's judge marker.
- Arm T seed 42 full finetune — 195856 on homer-018: config check 3 differences, 0 unexpected → OK; 437 steps = 28,000 rows = 1 epoch, projected 15.8 h (ends ≈ 2026-12-11 09:30).
- Hand-off 183140 (qcomp needs the 9 house files at cap 512): claimed, held until 195855 ends; closed only after all 9 are judged and pass health.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195853 | C | RUNNING | control s42, 5 sets, cap 512 | house ≈ 18:30-19:00, all ≈ 23:00-00:00 | `--time 18:30:00` |
| 195854 | C | RUNNING | control s43, 5 sets, cap 512 | same | `--time 18:30:00` |
| 195855 | C | RUNNING | uncompressed, 3 house sets, cap 512 | ≈ 18:30-19:00 | `--time 12:00:00` |
| 195857 | C_rerun | RUNNING | uncompressed p10 re-run check (LIMIT 1407) | ≈ 18:45 (192287 took 1:22) | `--time 4:10:00` |
| 195859 | C_health | PENDING | health of the 9 house files | ≈ 19:00 | afterok 195858, afterany 195855 |
| 195856 | T | RUNNING | `ft_long.sbatch 42` full run | ≈ 2026-12-11 09:30 | `-p gpu -C gpu_a100 -c 8 --mem 66G --time 20:00:00` |
| 195858 | C_health | COMPLETED, closed | health wrapper smoke | — | seconds, homer-020 |
| 195785-195792 | F, T_ctl | closed | builds, audits, config check, smoke, Δ_drop control | — | — |
| 195757-195762, 195767-195769 | C | closed | first 3 launches of arm C | — | node faults |

Code md5s at this wake's launches (all equal to the earlier launches): eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, eval_seq.sbatch a0a2a212, eval_mnt.sbatch 900ddc3e, ft_mm_4b.sh 4522a9fc, train.py c208fd69, mm_utils.py c3ddfd97, ft_long.sbatch f8f766d0, config_check.py 29ad1852, cell_health.py 981c0764; git d281947.

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | running (4 GPU cells + health) | when 195857 + 195859 end: read health of the 9 house files (all rows judged, 0 unparseable, < 5% at the cap); close hand-off 183140 if all 9 pass; re-run check = count equal answers of `…_p10_lim1407.json` vs 192287's file (≥ 1,400 / 1,407); `expmon verdict` each. When 195853 / 195854 end: health of the 4 long files (`<MEM>`s = p10 1,689,350 / p40 6,757,206; < 5% at the cap); yardstick table in `docs/longread.md` |
| F. feasibility | PASSED | nothing |
| T. long-input finetune s42 | running | copy `checkpoint-100` (≈ 21:00 tonight; step 300 ≈ 04:20 deletes it, `save_total_limit 2`) to `expQ/longread/T_docpages_v1_s42_step100/` before step 300; preview beside the control's curve (last-10 loss .392); at the end: health (437 / 437, no NaN, last-10 loss, slot histogram), then one eval cell (house + p10 + p40) and the Δ_drop read |
| T. seed 43 | waits for seed 42's Δ_drop | pre-authorised only if s42 Δ_drop ≥ +1.2 pt |

## Budget
- GPU-hours spent ≈ 2.3 of 90 before this wake (arm C's dead attempts ≈ 1.4, arm F ≈ 0.9). Now running: 4 eval GPUs (≈ 13 GPU-h planned for arm C, inside its 15) + 1 training GPU (≈ 16 GPU-h).
- **Cells: 24 of 30 used.** What is left to run needs about: s42 eval 1 + s42 read 1 + s43 finetune 1 + s43 eval 1 + s43 read 1 = 5, leaving 1 for the reported rows (held-out long rows, long text, mixed). Plan: fold the arm C long-file health into the s42 read cell; one eval_seq cell per model (all sets in one job). If the reported rows still do not fit, one BLOCKED.md line (the law: over the cell cap → BLOCKED.md).

## Health evidence this wake
- 195853 / 195854 / 195855 / 195857: logs show the model loaded ("loaded trainable state … connector=<All keys matched successfully>" for the controls), 0 lines with `Error 802`; `expmon occupancy` 20.6 / 21.8 / 11.1 / 12.7 GB on gpu0, 36-50% busy.
- 195856: `[config_check] 3 difference(s), 0 unexpected -> OK` (decoder_max_length 1024 → 6144, topk_docs 4 → 40, training_dataset → longread_docpages_v1); node homer-018, restart 0.
- 195858: `judged: …`, cell_health line `n 1500, judged 1500, unparseable 0, at_cap 0, mems_used 662293`, `=== EXIT CODE 0 ===`.

## Code review (CODEREVIEW.md 0551, suggestion on `dctl.sbatch:8`) — not applied, why
- `expQ/longread` already exists (created 2026-12-10 02:25; every log of this campaign is written there), so the missing-directory case cannot happen for this campaign. No change.

## Patch this wake (scripts/longread/, 26 new lines ≤ CAMP_PATCH_LINES 40)
- New `scripts/longread/health.sbatch` (26 lines, `bash -n` OK, md5 2f565900): waits for each named eval file's judge marker, then runs `scripts/longdoc/cell_health.py` unedited. Smoke 195858 PASS.

## Submissions this wake
- Owner REQUEST (outside the per-wake cap): 195853, 195854, 195855 (arm C, exactly the recorded cells 195767-195769 with the new exclude list `homer-[005-009],homer-[011-014],homer-017,homer-019` and logs under `expQ/longread/`), 195856 (arm T seed 42, the BLOCKED.md line). One syntax change from the BLOCKED.md lines: a literal `--` before the script, which `expmon launch` needs to accept `--output` (known_issues.md).
- Pre-authorised, within the cap of 3: 195857 (re-run check), 195858 (health smoke), 195859 (health).

## Hand-offs / news
- 183140 (qcomp: the 9 house files at cap 512): claimed, `wait --until job:195855`, note added with job ids and ETA.

## Blockers / needs the owner
- None open. Worth telling the cluster admin: homer-011, 012, 013 gave CUDA Error 802 / instant kills after the 2026-12-09/10 reboot; 011, 013, 014, 017, 019 are still idle at 17:21 (nobody's jobs run there).
