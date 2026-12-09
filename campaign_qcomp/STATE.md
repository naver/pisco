# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- Feasibility gate G0 PASS: the question adds few memory slots on documents, so the comparison is fair on its
  headline set. Slots per page without / with the question: documents finetune rows 120.0 / 122.3 = +1.7% median per
  page (80 pages, bar 5%); documents eval set 108.5 / 110.7 = +1.9% (80). Counter check: question ×20 = +25.6% (bar
  20%). All 19,532 image slots sit inside their image grid; 4.0% of text slots (47 / 1,177) sit on the question
  prefix. Job 195754 (COMPLETED 0:0, 4:44, homer-010), verdict closed (PASS).
- Reported, not a stop: photos 42.1 / 44.9 = +5.3% median (+6.4% total, 20 pages); text 56.8 / 58.9 = +4.6% median
  (+3.7% total, 20 rows of one passage each). Job 195754.

**Open, and running**
- Gate-1 smoke of the query-dependent finetune, seed 42, 20 steps = 1,280 rows — job 195755 running on homer-010
  since 02:26; config check OK (5 differences, all on the allow-list, 0 unexpected).
- Cost bench X (compression time per question with vs without the question, 30 questions each of documents / photos
  / text, one A100) — job 195756 running since 02:26.
- Answer cap for every later eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 02:13-02:30)
- ALERT deleted: the two failed wakes were the expired Claude login (tick logs: "OAuth session expired"); the owner
  re-signed it (GATE 02:03). known_issues.md login rows merged into one with that signature.
- Wrote under `scripts/qcomp/` (uncommitted at launch; the tick commits): `shakeout.py` 2df1fa5d + `shakeout.sbatch`
  5c3f3bef (G0), `ft_qd.sbatch` 13347db0 (arm Q), `bench_qd.py` 10db52bb + `bench_qd.sbatch` 61167518 (arm X).
  Next wake: `git show <tick sha>:<path> | md5sum` = these md5s.
- `ft_qd.sbatch` invariant: `bash -n` passes; its config check at job start (`scripts/rebuild/config_check.py` vs
  `expQ/ft_mm_4b_184778/training_config.yaml`) printed in 195755: ALLOWED collator_kwargs.query_dependent → True,
  hf_training.max_steps → 20, model_config_overrides.frozen_base_dtype → None, model_config_overrides.torch_dtype →
  bfloat16, model_name_or_path → expQ/rebuild/P/model; "5 difference(s), 0 unexpected -> OK". Diff vs
  `scripts/rebuild/ft.sbatch` P path: + the append override, output `expQ/qcomp/`, a count of the "query-dependent
  collator" log line, the config reference fixed to 184778 for both seeds (the law's allow-list has hf_training.seed).
- Law tightened (CAMPAIGN.md): the guard rule's "slot budget grew by more than 5%" is now measured on the eval files'
  own per-row `mems_used` (QD file / control twin − 1, 1,500 rows), because G0's photo median (+5.3%) and total (+6.4%)
  straddle 5%. The written prediction is marked: text inflation was predicted +16%, measured +4.6%.
- `docs/query_compression.md` written: status table + the G0 table and what it means.

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, verdict closed |
| 195755 | Q gate-1 smoke s42 | RUNNING | since 02:26 | 1,280 rows (20 steps) | ≈ 03:02 (control smoke 35:33) | -p gpu -C gpu_a100, homer-010 |
| 195756 | X cost | RUNNING | since 02:26 | 30 questions × 3 sets | ≈ 02:45 (estimate) | -p gpu-be, A100 |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 shake-out | PASS (195754) | — |
| C control | trained (ft_P_s42 / s43); its cap-512 evals are campaign longread's arm C (longread has not launched them yet: its first working wake has not run) | read `expQ/longread/ctl_P_s4{2,3}/eval/*_mnt512*`; never launch a twin; if longread has none queued when arm Q's evals are ready, hand-off to pisco:longread |
| Q query-dependent finetune | smoke running (195755) | smoke health (no NaN; loss at or below control smoke 194988's .515 / .519 at steps 10 / 20; "query-dependent collator" line in the log) → `ft_qd.sbatch 42` and `43` on `-p gpu -C gpu_a100` after `gpucap land a100 1`, `--time` = smoke s/step × 437 × 1.25 (control 90 s/step → ≈ 13:40), `--mem 36G`; then evals `QD=1 MNT=512 PX=1003520` (documents, photos, text `CML=4096`) afterok, + documents with `QD=0`, + text with `QD=0` |
| Q mixed guard | not started | measure the longest transcription of `eval_data/slotcheck_docqa_imgtext_500` (compute node) to set `CML` (no CHUNK with QD=1); control cells via `expQ/qcomp/ctl_P_s4{2,3}/model` symlinks |
| X cost | running (195756) | report only, beside every score |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- G0 195754: COMPLETED 0:0 in 4:44 on homer-010 (A100); 80 rows through `torch_call` with 0 errors; decoder prompt
  max 622 / 1,024 tokens with the question; mixed compress 577 finite vectors (QD) / 560 (control), peak 20.1 GB.
- gpucap land a100 1: yes, 9 free nodes; 0 of the owner's 8 `gpu` GPUs in use before the smoke.
- md5 at launch: eval_mm_4b.sh 3bc52a92 (MNT / QD env added 2026-12-09, defaults byte-identical per its stub test),
  eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py
  12d80001 (model.py and mm_collator.py = the control finetunes' md5s); git 86b60b8.

## Blockers / needs the owner
(none)
