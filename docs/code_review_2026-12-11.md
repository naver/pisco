# Code review of the core path — 2026-12-11

Read-only review of `pisco/*.py`, the shared train / eval / judge path (`pt_mm_4b.sh`, `ft_mm_4b.sh`, `eval_mm_4b.sh`,
`scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`) and the
configs in use (`defaults`, `pt_lora_mm`, `finetune_mm`, `finetune_mm_kd`), at HEAD d0ee970. No code was run.
**No critical bug in the path the campaigns use.** Fixes are on branch `codefix-2026-12-11` (worktree
`/beegfs/scratch/user/hdejean/pisco-codefix`), tested there, merged into `arc` only when no campaign has cells
running or queued (CLAUDE.md rule). The merge changes the md5 of `eval_mm_4b.sh`, `pisco/mm_collator.py` and
`scripts/paired_judge.py`: a campaign that pairs a cell made after the merge with one made before runs an identity
cell first (100 documents rows, predictions identical; as campaign qmem's law does for commit 251acd8).

## Checked and clean
`<MEM>` count and order (chunks = `<MEM>`s = pixel_values = grid rows) in training, `example_chunks` and the eval,
including `compress_query`; train / eval prompt parity; label masking and left padding; KD teacher tails, KL shift and
`teacher_kd_rows` slicing; position ids with `mem_position_stride > 1`; judge pairing by `query_id`, McNemar and
bootstrap code; off-by-default options draw no randomness.

## Outcome per finding (file:line at d0ee970)
| # | severity | finding | outcome |
|---|---|---|---|
| 1 | medium | `pisco/train.py:48`: resume passed `compressor=bool(lora_compressor)`, so a FULL compressor was never reloaded on a requeue (silent restart from base weights; stage 1 `pretraining.yaml`) | **fixed**: `compressor=True` (`load_trainable_state` picks LoRA or full); test: a tiny full compressor is restored by `PISCOTrainer._load_from_checkpoint`, the old call leaves it scrambled |
| 2 | medium | `scripts/paired_judge.py`: paired without checking judge prompt / model; printed only the paired n | **fixed**: refuses different judge prompts / models (`--allow_judge_mismatch` overrides), notes an unrecorded one, prints n_A / n_B / n_paired and one-file-only questions on stderr; stdout table byte-identical (tested against the old script) |
| 3 | medium (suspected) | `finetune_mm_kd.yaml`: `teacher_max_length: 4096` borderline at 1,003,520 px | **fixed**: 6144 (only rows that used to crash change) |
| 4 | low-medium | finetune collator right-trimmed a prompt over `decoder_max_length`, clipping the answer with no error | **fixed** in `MultimodalFineTuningCollator`: raises, as the eval does; measured on the standard finetune data (`scripts/audit_prompt_lengths.py`, job 196455, 28,000 rows): longest prompt 658 tokens of 1,024 (605 with `compress_query`), 0 rows over; `torch_call` ran on 50 real rows per set. The stage-2 collator keeps its trim (a clipped continuation target is still a valid target; cut `<MEM>`s are already caught) |
| 5 | low | `train.py` `compute_metrics` compared argmax at t with labels at t | **fixed**: shifted by one; test: perfect next-token predictions score 1.0 |
| 6 | low | `eval_mm_4b.sh` exited 0 when the judge failed | **fixed**: exit 4 (stub-tested) |
| 7 | low | `eval_mm_4b.sh`: `MINPX` had no file suffix, every `CFG` the same `_cfg` | **fixed**: `_minpx<N>`, `_cfg<hash6>` (stub-tested; default runs give the same commands) |
| 8 | low | eval turns an empty text doc into `" "` (training `""`), same `<MEM>` count | **not changed**: no effect on scores, and `scripts/eval_mm_docqa.py` stays byte-identical so recorded eval cells keep pairing |
| 9 | low | `pisco/metrics.py`: "3.5" == "35"; `match` is a substring test | **documented, not changed**: the eval and two answer-in-text audits import these; changing them would change every recorded EM / match number. Add a stricter variant if needed |
| 10 | low | run-control flags (`freeze_compressor`, `kd_weight`, `one_row_pad_guard`, …) persist in saved configs | **not changed**: launchers override them explicitly and a log line names them; stripping them would change what a resumed or derived run inherits |
| 11 | low | `data.samples` takes the first N rows without a shuffle | **not changed**: a shuffle would change the row order of every future run against recorded controls |
| 12 | low | `pt_mm_4b.sh` / `ft_mm_4b.sh`: `EXTRA="$@"` splits an override with spaces; `FACTORS` hard-codes px / topk | **to apply at merge**: the two launchers are not tracked in git (no branch can carry them); fix in place and track them when campaigns are idle |
| 13 | low (suspected) | AE window cut on token ids can leave U+FFFD in a target | **fixed** for the window option only (off by default): edges stripped; default stage-2 targets byte-identical |
| 14 | low | rubric reply without a JSON verdict fell back to `"yes" in t` | **fixed**: unparseable; all 12,306 recorded rubric replies checked (12 result files) match the strict form, so no recorded verdict changes |
| 15 | low | `--mem_keep_frac` "first" keeps floor, comment says ceil | **not changed**: probe-only, and the eval file stays byte-identical |

## Not covered
Non-multimodal collators in `pisco/collator.py`, stage-1 configs, the eval's probe paths (`gen_pisco_mixed`, routing,
SEAL, `--num_samples`), dataset builders and contents. `eval_mm_docqa.py` imports `_count_mem_tokens` from
`scripts/eval_agent_qa.py`: an edit there can break every eval.
