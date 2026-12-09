# STATE — campaign longread   (rewritten WHOLESALE by every LLM wake; never append)

Last wake: 2026-12-10 02:51-03:05. Woken by the ALERT (verifier + code review not run). Outcome: arm C has no live cell; its third launch is an owner question (BLOCKED.md).

## TL;DR — where this leaves the question
**Settled** (plumbing only; nothing about the science yet)
- Node homer-011 kills a job in 1 s before it writes a log: FAILED 0:53, 3 of 3 cells (195757-195759, verdict closed) plus another user's job.
- Nodes homer-012 and homer-013 cannot start CUDA: torch `Error 802: system not yet initialized`, the eval falls back to the CPU. Evidence: 195760 `expmon occupancy` 0/81920 MiB, 0% after 25 min, no row done; 6 of 6 cells hit it (195760-195762 on homer-012, 195767-195769 on homer-013, all verdict closed, killed by the wake, no result file).
- provisional: every gpu-be node rebooted 2026-12-09 23:49 to 2026-12-10 00:57 is broken or suspect (homer-011, 012, 013, 014, 017, 019; `scontrol` BootTime); 3 of them shown broken, 014 / 017 / 019 untested. Nodes booted 2026-12-07 (homer-010, 016, 018, 020) were not rebooted; homer-010 is shown working by qcomp's 195763 / 195755 (23 / 32 GB GPU memory in use).

**Open, and running**
- Nothing of this campaign is running.
- Arm C (the yardstick at answer cap 512): the three cells need a third launch; the law's 2 relaunches per cell are used → BLOCKED.md, recommendation A (≈ 15 GPU-h, only on the nodes booted 2026-12-07).
- Arm F (can the decoder be fed 10-40-page rows in one A100-day): builder and audit written last wake, never run, code review still pending (the reviewer's login was out of quota). It does not depend on arm C and goes on next wake.

## Owned jobs (jobid | arm | state | what | eta | note)
| job | arm | state | what | eta | note |
|---|---|---|---|---|---|
| 195757 / 195758 / 195759 | C | FAILED, closed | 1st launch: control s42, control s43, uncompressed decoder | — | homer-011, instant death |
| 195760 / 195761 / 195762 | C | killed, closed | 2nd launch, same three | — | homer-012, CPU fallback (Error 802) |
| 195767 / 195768 / 195769 | C | killed, closed | 3rd launch (relaunch 2 of 2), same three, `--exclude` + homer-012, homer-019 | — | homer-013, CPU fallback (Error 802); logs went to `expQ/longdoc/eval_seq_<job>.out` (the launcher's `#SBATCH --output`), because this launch did not pass `--output` |

The three cells, unchanged since the first launch (`.expmon/runs.jsonl`): `scripts/longdoc/eval_seq.sbatch` with env `MNT=512 PX=1003520`, `-p gpu-be -c 4 --mem 16G`; control s42 / s43 (11 args): `expQ/longread/ctl_P_s4{2,3}/model pisco` docs, photos, `CML=4096` text, `CML=1024 DML=5612 TOPK=1000` p10, p40, `--time 18:30:00`; uncompressed (6 args): `ctl_P_s42/model base` docs, photos, `CML=4096` text, `--time 12:00:00`.
md5s (same in all 9 launches): eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, eval_seq a0a2a212, eval_mnt 900ddc3e; git 86b60b84 (1st and 2nd launch), b0d0c615 (3rd).
Result files will land at (qcomp reads the control ones; names fixed by the law): `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_{mm_docqa_1500_1m,mm_naturalqa_1500}.json`, `…_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json`, `…_k1000_px1003520_cml1024_mnt512_longdoc_pages_1500_p{10,40}.json`; uncompressed under `expQ/base_qwen35_4b/eval/` with `_mnt512`. Its long-document files at 512 exist already: 192287 (p10), 192267 (p40).

## Open arms and the next decision for each
| arm | status | next |
|---|---|---|
| C. yardstick at cap 512 | no live cell; BLOCKED.md | on a REQUEST: the three launches written in BLOCKED.md, then within 15 min check each log for `Error 802` and occupancy > 0 MiB (kill + stop if not). When they end: health per file (1,407 / 1,500 rows, judge on all, 0 unparseable, `<MEM>`s used = p10 1,689,350 / p40 6,757,206, answers at the cap < 5% by the tokenizer rule in known_issues.md); then the re-run check (`eval_mnt.sbatch <ctl_P_s42/model> base 1407 eval_data/longdoc_pages_1500_p10`, env `CML=1024 MNT=512 PX=1003520 TOPK=1000`, file gets `_lim1407`, must match 192287 on ≥ 99.5% of answers); then the known-positive control of Δ_drop (CPU: `length_effect.py` on arm U's files must give +2.8 / +3.3 within ±0.1, self-pair 0) |
| F. feasibility | builder + audit written, never run | next wake, one chain: smoke build `build_long_rows.sbatch smoke_v1 20 10,20,40 1000` (1,000 source rows, 60 long rows; plumbing) → `--dependency afterok` audit `audit_long_rows.sbatch smoke_v1 6144 0 200`. Both CPU: `-p gpu-be --gres=gpu:0 -c 4 --mem 32G`, exclude homer-011 (kills any job at start) and homer-[005-009]; read `sinfo -p gpu-be -N -o "%n %C"` first (CPU jobs need no CUDA, so the Error 802 nodes are fine for them; homer-018 / 020 had 22 / 27 idle CPUs at 02:55). Read the code review first if it ran. If both pass: full build `docpages_v1` → audit (F1 gate). Then write `ft_long.sbatch` (copy of `scripts/rebuild/ft.sbatch` arm P; invariant = `config_check.py` lists only the 3 allowed fields + seed + max_steps) and the F2 smoke on a 40-page-only set; the F2 GPU smoke must exclude the rebooted nodes too |
| T. long-input finetune | not started | owner checkpoint first (BLOCKED.md with arm C's table + arm F's numbers) |

Arm F design notes (facts checked on 2026-12-10):
- The control's resolved config (`expQ/rebuild/ft_P_s42/training_config.yaml`): `training_dataset` = docpages `:20000` + natural `:8000`; collator `MultimodalFineTuningCollator` with `compressor_max_length 256, decoder_max_length 1024, topk_docs 4`; NO teacher inputs (no KD), so 40 raw pages never reach a teacher. Control wall 10:48 for 437 steps (194989), MaxRSS 23 GB under `--mem 36G`.
- Row order: `pisco/train.py:186-199` concatenates the datasets then `shuffle(seed=42)`, then `train_test_split(64)`, then `shuffle(seed=42)`. Same row count and positions in each dataset ⇒ same order. So the builder keeps 20,000 rows in place; the natural set path stays as it is (the audit must confirm its rows hold ≤ 4 documents, else raising `topk_docs` un-cuts them = a second change).
- The builder copies image bytes (`Image(decode=False)`), never re-encodes; writes `data/longread_<tag>/` + `long_rows.json`; its map cache goes to `data/longread_<tag>.tmp/`. Size estimate: source 29 GB for 20k rows ≈ 1.45 MB per row; +57,400 pages ≈ +20 GB.
- The builder takes distractors from rows whose `query_id` differs in its first 12 characters (the eval's `with_distractors` rule); the smoke audit must show that this rule really separates documents in `mm_ft_docpages_20k_1m_teacher` (no distractor page from the gold document).
- DML for the long rows: images at 1,003,520 px give at most 123 slots per page ⇒ 40 pages ≤ 4,920 `<MEM>` + "Document j:" tags + query + label. The audit must bound EVERY long row (not only 200): a row over `decoder_max_length` is truncated by the collator and then `assert_consistent_n_mems` crashes the run mid-training.
- F2 "longest rows first": `train.py` shuffles, so data order cannot put 40-page rows first; the smoke needs its own set of 40-page rows only (1,280 rows = 20 steps × 64), giving the worst-case s/step and memory. Project the full run as control s/step for the short rows + the measured long-row cost (stated, not guessed).

## Health evidence this wake
- 195760 / 195761 / 195762 logs line 10: `Error 802: system not yet initialized`; `expmon occupancy 195760` / `195762`: `gpu0 0/81920MiB 0%` at 25 min; qcomp's 195764 on homer-012: same line, 0 MiB; qcomp's 195763 on homer-010: 23,073 MiB, rows advancing.
- 195767-195769 logs (`expQ/longdoc/eval_seq_19576{7,8,9}.out`): the same Error 802 on homer-013, killed at 2 min.
- Web search (law step 1): Error 802 on 8-GPU A100 SXM = the NVSwitch fabric manager is not running; fixed by an admin restarting `nvidia-fabricmanager` (NVIDIA forums, NVIDIA NIM troubleshooting docs). Not fixable from a job.
- Verifier findings of the 02:21 wake (CUDA Error 802, unsupported ETA) were right; the cells they named are closed and no ETA is claimed now.
- Self-read of `build_long_rows.py`: the gold remap `order.index(g)` is correct for `docs_new[k] = docs[order[k]]`; no other fault found. The automatic code review of the 4 new files has not run yet (it retries after this wake).

## Things the guard refused this wake
- `expmon launch` refused the relaunch as "closed as a dead arm by run 195757" (a node-fault verdict, same cell). Dry-run then `--force`, with the factor difference written down: none (same argv, same env; only the exclude list changed). +1 on gripe bcedcbaf.

## Submissions this wake
3 (195767-195769), the cap. Cells used: 9 of 30. GPU time held by CPU-fallback cells: ≈ 1.4 GPU-h (3 × 26 min + 3 × 2 min), no result.

## Hand-offs / news
- Told qcomp (news nccb5b2 + update): homer-012 and homer-013 give Error 802; its 195764 sits on homer-012 with 0 MiB GPU; safe exclude list for GPU evals.

## Blockers / needs the owner
- BLOCKED.md: a third launch of the three arm-C cells (≈ 15 GPU-h, recommendation A). Arm F goes on meanwhile.
