# Code review of the core path — 2026-12-11

Read-only review of `pisco/*.py`, the shared train / eval / judge path (`pt_mm_4b.sh`, `ft_mm_4b.sh`, `eval_mm_4b.sh`,
`scripts/eval_mm_docqa.py`, `scripts/judge_mm_docqa.py`, `scripts/judge_prompts.py`, `scripts/paired_judge.py`) and the
configs in use (`defaults`, `pt_lora_mm`, `finetune_mm`, `finetune_mm_kd`), at HEAD d0ee970. No code was run.
**No critical bug in the path the campaigns use.** The fixes below wait until no campaign has cells running or queued
(CLAUDE.md rule); delete each line once fixed.

## Checked and clean
`<MEM>` count and order (chunks = `<MEM>`s = pixel_values = grid rows) in training, `example_chunks` and the eval,
including `compress_query`; train / eval prompt parity; label masking and left padding; KD teacher tails, KL shift and
`teacher_kd_rows` slicing; position ids with `mem_position_stride > 1`; judge pairing by `query_id`, McNemar and
bootstrap code; off-by-default options draw no randomness.

## To fix (most severe first; file:line at d0ee970)
1. **medium** `pisco/train.py:48` (+ `pisco/model.py:473-477`): resume passes `compressor=bool(lora_compressor)`, so a
   FULL (non-LoRA) compressor is never reloaded on a requeue: the run silently restarts the compressor from base weights.
   Affects full-compressor runs (stage 1 `pretraining.yaml`), not `pt_lora_mm` / `finetune_mm` (LoRA). Fix: pass
   `compressor=True`; `load_trainable_state` already picks LoRA or full. Verified by reading (pisco chat, 2026-12-11).
2. **medium** `scripts/paired_judge.py:57-62`: pairs on the id intersection without checking that both files used the
   same `judge_prompt` / `judge_model`, and prints only the paired n. A `rubric` file against a `project` one, or a
   `_lim300` file against a full one, gives a confident CI on a mismatched pair. Fix: assert equal judge fields, print
   n_A / n_B / n_paired. Verified by reading.
3. **medium (suspected)** `pisco/configs/finetune_mm_kd.yaml:15`: `teacher_max_length: 4096` is borderline at 1,003,520
   px (4 pages × ~980 visual tokens + prompt): a crash mid-run, not silent. Fix: 6144 for 1M-px KD runs.
4. **low-medium** `pisco/mm_collator.py:694-703`, `:453-461`: a training prompt over `decoder_max_length` is right-trimmed;
   if every `<MEM>` survives, the question / answer can be clipped with no error (the eval raises; training does not).
   Fix: raise when a tokenized prompt exceeds `max_length`.
5. **low** `pisco/train.py:111-144`: in-training `compute_metrics` compares argmax at t with labels at t (no shift):
   tensorboard Rouge / precision / recall are off by one token (`eval_loss` is fine).
6. **low** `eval_mm_4b.sh:84-93`: exits 0 when generation succeeded but the judge failed (file has no `judge`).
7. **low** `eval_mm_4b.sh:33,56`: `MINPX` has no file-name suffix and every `CFG` gets the same `_cfg`: two shake-outs
   overwrite each other.
8. **low** `scripts/eval_mm_docqa.py:274`: an empty text doc becomes `" "` at eval, `""` in training (same `<MEM>` count).
9. **low** `pisco/metrics.py:15-24,81-82`: EM / match normalisation drops punctuation ("3.5" = "35") and `match` is a
   substring test ("1" matches "11"): secondary metrics inflated on short numeric answers (the judge is the headline).
10. **low** `pisco/model.py:1393-1396`: `freeze_compressor`, `freeze_part`, `kd_weight`, `one_row_pad_guard`,
    `frozen_base_dtype` persist in a saved config and are inherited by a run started from it (a log line is printed).
11. **low** `pisco/train.py:196`: `data.samples` takes the first N rows of a single dataset (no shuffle first).
12. **low** `pt_mm_4b.sh:29`, `ft_mm_4b.sh:26`: `EXTRA="$@"` splits an override containing spaces; `FACTORS` hard-codes
    `max_pixels=451584 topk=4`.
13. **low (suspected)** `pisco/mm_collator.py:259-266`: AE window cut on token ids then decoded can put U+FFFD in a target.
14. **low** `scripts/judge_prompts.py:84-90`: a rubric reply with no `"verdict"` falls back to `"yes" in t`; should be
    unparseable (`judge_unparseable` is 0 in the files checked).
15. **low** `scripts/eval_mm_docqa.py:301`: `--mem_keep_frac` "first" keeps floor, not ceil, of n × frac.

## Not covered
Non-multimodal collators in `pisco/collator.py`, stage-1 configs, the eval's probe paths (`gen_pisco_mixed`, routing,
SEAL, `--num_samples`), dataset builders and contents. `eval_mm_docqa.py` imports `_count_mem_tokens` from
`scripts/eval_agent_qa.py`: an edit there can break every eval.
