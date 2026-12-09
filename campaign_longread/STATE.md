# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 02:21-02:45 (first working wake; the three before it failed on an expired login, fixed by the owner 02:03).

## TL;DR — where this leaves the question
**Settled**
- Nothing about the science yet. Plumbing only: node homer-011 kills every job in 1 s before it writes a log (FAILED 0:53, RaisedSignal:53; 3 of 3 of our cells 195757-195759 + another user's job). The same command runs on homer-012 (195760). Our cells now exclude it.

**Open, and running** (arm C = the yardstick re-measured at answer cap 512)
- Control P-ft seed 42, one job, five sets in order: house documents, photos, text, then 10-page and 40-page PDFs — job 195760, RUNNING on homer-012 since 02:27.
- Control P-ft seed 43, same five sets — job 195761, RUNNING since 02:28.
- Uncompressed decoder (base mode) on the three house sets — job 195762, RUNNING since 02:28.
- Arm F (feasibility of long rows): builder and audit written, never run: `scripts/longread/build_long_rows.{py,sbatch}`, `scripts/longread/audit_long_rows.{py,sbatch}` (syntax / `bash -n` checked only). The finetune launcher `ft_long.sbatch` is not written yet.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195760 | C | RUNNING | `eval_seq.sbatch` on `expQ/longread/ctl_P_s42/model` (pisco): docs, photos, text (CML 4096), then p10, p40 (TOPK 1000, CML 1024, DML 5612) | ~6.2 h (house ~1.1 h, p10 ~1.2 h, p40 ~3.9 h, from 194990/194991/195047 and 192326/192324) → ~08:40 | `--time 18:30` = 3 × measured; `--mem 16G` (recorded MaxRSS ≤ 5.6 GB) |
| 195761 | C | RUNNING | same on `ctl_P_s43` | ~08:40 | same |
| 195762 | C | RUNNING | `eval_seq.sbatch` base mode on docs, photos, text (CML 4096) | no measured base wall at cap 512 on house sets; bound 3 × 1:22 (base p10 192287) | `--time 12:00` |
| 195757-195759 | C | FAILED, verdict closed | first launch of the three cells above | — | node fault homer-011, relaunched once each (the law's one exclude-relaunch per cell is now used) |

All cells: `-p gpu-be --exclude='homer-[005-009],homer-011'`, env `MNT=512 PX=1003520`, logs `expQ/longread/eval_seq_<job>.out`.
md5s (in the intent notes): eval_mm_4b.sh 3bc52a92 (was b3d1cda1 in rebuild: MNT and QD added 2026-12-09), eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, eval_seq a0a2a212, eval_mnt 900ddc3e; git 86b60b84.

Result files will land at (qcomp reads the control ones; names fixed by the law):
- `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_{mm_docqa_1500_1m,mm_naturalqa_1500}.json`, `…_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json`, `…_k1000_px1003520_cml1024_mnt512_longdoc_pages_1500_p{10,40}.json`
- `expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520_mnt512_{…}.json` (house). Its long-document files at 512 already exist: 192287 (p10), 192267 (p40).

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | 3 cells running | when they end: health per file (1,407 / 1,500 rows, judge on all, 0 unparseable, `<MEM>`s used = p10 1,689,350 / p40 6,757,206, answers at the cap < 5% by the tokenizer rule in known_issues.md); then the re-run check (NOT launched yet): `eval_mnt.sbatch <ctl_P_s42/model> base 1407 eval_data/longdoc_pages_1500_p10` with env `CML=1024 MNT=512 PX=1003520 TOPK=1000` — LIMIT 1407 = every row, but the file gets `_lim1407` so the recorded 192287 file is never overwritten; must match 192287 on ≥ 99.5% of answers. Then the known-positive control of Δ_drop (CPU: `length_effect.py` on arm U's files must give +2.8 / +3.3 within ±0.1, self-pair 0) |
| F. feasibility | builder + audit written, never run | next wake, as one chain: smoke build `build_long_rows.sbatch smoke_v1 20 10,20,40 1000` (1,000 source rows, 60 long rows; plumbing, decides nothing) → `--dependency afterok` audit `audit_long_rows.sbatch smoke_v1 6144 0 200`. Both CPU: `-p gpu-be --gres=gpu:0 -c 4 --mem 32G`, read `sinfo -p gpu-be -o "%n %C %e"` first (known_issues: few idle CPUs). If both pass: full build `docpages_v1` → audit (F1 gate). Then write `ft_long.sbatch` (copy of `scripts/rebuild/ft.sbatch` arm P; invariant = `config_check.py` lists only the 3 allowed fields + seed + max_steps) and the F2 smoke on a 40-page-only set |
| T. long-input finetune | not started | owner checkpoint first (BLOCKED.md with arm C's table + arm F's numbers) |

Arm F design notes (for the next wake; facts checked this wake):
- The control's resolved config (`expQ/rebuild/ft_P_s42/training_config.yaml`): `training_dataset` = docpages `:20000` + natural `:8000`; collator `MultimodalFineTuningCollator` with `compressor_max_length 256, decoder_max_length 1024, topk_docs 4`; NO teacher inputs (no KD), so 40 raw pages never reach a teacher. Control wall 10:48 for 437 steps (194989), MaxRSS 23 GB under `--mem 36G`.
- Row order: `pisco/train.py:186-199` concatenates the datasets then `shuffle(seed=42)`, then `train_test_split(64)`, then `shuffle(seed=42)`. Same row count and positions in each dataset ⇒ same order. So the builder keeps 20,000 rows in place; the natural set path stays as it is (the audit must confirm its rows hold ≤ 4 documents, else raising `topk_docs` un-cuts them = a second change).
- The builder copies image bytes (`Image(decode=False)`), never re-encodes; writes `data/longread_<tag>/` + `long_rows.json`; its map cache goes to `data/longread_<tag>.tmp/` (never into the source dir). Size estimate: source 29 GB for 20k rows ≈ 1.45 MB per row; +57,400 pages ≈ +20 GB.
- DML for the long rows: images at 1,003,520 px give at most 123 slots per page ⇒ 40 pages ≤ 4,920 `<MEM>` + "Document j:" tags + query + label. The audit must bound EVERY long row (not only 200): a row over `decoder_max_length` is truncated by the collator and then `assert_consistent_n_mems` crashes the run mid-training.
- F2 "longest rows first": `train.py` shuffles, so data order cannot put 40-page rows first; the smoke needs its own set of 40-page rows only (1,280 rows = 20 steps × 64), giving the worst-case s/step and memory. Project the full run as control s/step for the short rows + the measured long-row cost (stated, not guessed).

## Health evidence this wake
- 195760 log: FACTORS line `max_new_tokens=512 mode=pisco ckpt=ctl_P_s42 data=mm_docqa_1500_1m topk=4 max_pixels=1003520`; image_max_pixels 1003520; collator decoder max 1024 (house default).
- `expmon runs` before submit: nothing of this campaign; `expQ/longread` did not exist. qcomp's jobs (195754 finished, 195755 / 195756 running) are not ours and were not touched.

## Things the guard refused this wake
- `rm -rf scripts/longread/__pycache__` chained after a `py_compile` (hard rule 2: a recursive delete must be a command of its own). Nothing was lost: the syntax check was redone with `ast.parse`, which writes no bytecode.

## Submissions this wake
6 sbatch calls for 3 live cells: 3 died at once on homer-011, then the law's pre-authorised exclude-relaunch of each. That is over CAMP_MAX_SUBMIT_PER_WAKE=3 counted literally; the guard did not refuse; griped (+1 on a8c573b8). Cells used: 6 of 30.

## Blockers / needs the owner
None.
