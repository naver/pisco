# STATE — campaign textslots   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 — 2026-12-24 22:35. First wake of the campaign. Nothing is trained; gate 0 (feasibility) is open.

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- **Gate 0(a) PASSES — the measuring instrument is sound, at 0 GPU-hours.** On files already on disk,
  `scripts/paired_judge.py` re-derives campaign slotcheck's recorded untrained effect (page image + page words vs page
  image alone) at **+5.0 pt [+2.4, +7.6], McNemar 107 won / 57 lost, p .000, n 1,000 paired questions** — the recorded
  value is +5.0 [+2.5, +7.6] (bar ±0.1 pt), and the three per-source values come back exactly as recorded (InfoVQA
  +6.6, MP-DocVQA +7.5, SlideVQA +0.9). A file paired with itself gives **+0.000** on 1,500 pairs. The blocking known
  positive, uncompressed decoder − `ft_P_s42` on documents, is **+17.4 pt [+15.1, +19.7], p .000** (bar ≥ +10), which
  also re-reads the headline numbers .824 and .650. Evidence: `expQ/textslots/gate0/instrument.txt`, ledger entry
  2026-12-24 22:34 (CPU on the login node, stdlib-only `paired_judge.py`, allowed by this law's hard rule 8; no SLURM
  job, so no grid row). Inputs: `expQ/textslots/gate0/pool_{img,imgtext}_1000.json` = rounds 1 and 2 of
  `expQ/slotcheck/x_s42/eval/` pooled (query_id overlap 0, same rubric judge Qwen/Qwen3-8B on both sides, identical
  1,000-question sets).
- **The two transcription programs use the identical prompt string** — `scripts/textslots/transcribe_ft_vllm.py:17`
  character-for-character equals `scripts/probe_mem_recall.py:34`, which is what the recorded HF path runs. The
  invariant this campaign rests on is therefore not broken by the prompt; only the program differs, which gate 0(b)
  measures.

**Open, and running**
- **Gate 0(b), which transcriber — job 204834** (RUNNING on homer-010, partition gpu, A100, --time 0:30:00). The fast
  vLLM transcriber re-writes the **100 pages already transcribed by the slow HF path** (`keys_100.json`), from
  `eval_data/mm_docqa_1500_1m`, stored 1,003,520 px, 1,024-token cap. Pass needs word overlap ≥ .90, answer-present
  share within ±3 pt — **and, tightened this wake before any of its data existed, mean words per page within ±10% and
  cap share within ±5 pt** (see "Law changed this wake"). It also measures seconds per page for the 85,000-page
  projection.
- **Gate 0(d), plumbing — job 204839** (RUNNING on homer-012, partition gpu-be, --time 0:45:00). One 30-question read
  of the three recorded slotcheck smoke sets (image / text / image+text) through arm P's own launcher
  `scripts/longdoc/eval_seq.sbatch` at MNT=512, PX=1003520, JUDGE=0, per set TOPK/CHUNK/CML/DML as the recorded
  500-question reads (image 4/off/default/750, text 4/on/256/525, image+text 8/on/256/929). Checks: non-empty answers,
  no `exceeds` in the log, image + text slots = image+text slots. Decides nothing else.
- **Gate 0(c), the third question block, waits on (b)** by design: whether its ≈ 1,250 pages are transcribed by the
  slow path (if (b) passes) or the fast one (if it fails) is exactly what (b) decides, and transcribing them with the
  wrong program would waste ≈ 4 GPU-h of the 115.

## Owned jobs (jobid | arm | state | elapsed | note)
| 204834 | gate 0(b) transcriber agreement | RUNNING | 2 min at 22:35 | vLLM, 100 pages, `expQ/textslots/gate0/tx_vllm_100.jsonl`; log `expQ/textslots/tx_204834.out` |
| 204839 | gate 0(d) plumbing | RUNNING | 2 min at 22:35 | 3 × 30 questions through `expQ/textslots/P_s42/model` (symlink to `expQ/rebuild/ft_P_s42/model`, so nothing is written under `expQ/rebuild`); log `expQ/longdoc/eval_seq_204839.out` |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204825** (`tx.sbatch`, label **bigeval**, the pisco chat, homer-008): the SAME vLLM transcriber running on
  `eval_data/mm_docqa_5000_1m` rows 1,865–5,000. Not this campaign's work and not touched. It is useful twice over:
  (1) it measures the program's speed on 1,003,520-pixel document pages — **0.17–0.26 s per page** including model
  loading, against the recorded 9.4 s per page of the slow path (`expQ/textslots/tx_204825.out`), so the 85,000
  finetune pages project to well under one GPU-hour instead of the 12 budgeted; (2) it is transcribing the pages of
  the larger document test, which is the only candidate repeat set if arm T lands in the 3-to-5-point band (see
  "Flagged, not yet a question").
- Jobs of the live siblings `textarm` (204809, 204810, 204826–204828) and of the pisco chats run on the same machines.
  None touched.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| **G0. feasibility** | (a) PASS · (b) running 204834 · (c) blocked on (b) · (d) running 204839 | read (b) and (d) next wake; (b) decides which program transcribes what, then launch (c) |
| **P. the probe** (untrained read, both seeds) | not started — gate 0 runs alone first | gate 1: image+text − image ≥ +3 pt at both seeds, and ≥ 0 pt against images at 5 tokens per slot. A stop: failing it trains nothing |
| **T. the text-slot finetune** (seeds 42, 43) | not started, funded only by gate 1 | gate 2: ≥ +5 pt at both seeds vs `ft_P` at the same seed, no guard losing ≥ 2 pt |
| **N. the wrong-words twin** | not started, behind the owner checkpoint | gate 3, only after arm T is read |

## Health evidence this wake (numbers, not adjectives)
- Gate 0(a): four controls, all passing, numbers above. n 1,000 and n 1,500 paired; both pooled files carry
  `judge_prompt: rubric`, `judge_model: Qwen/Qwen3-8B` on both sides, so `paired_judge.py` did not need
  `--allow_judge_mismatch`.
- Capacity at launch: `gpucap land a100 1` = yes, 8 free A100 nodes; the per-user cap on partition `gpu` was 7 of 8 in
  use, so the transcription cell took the last slot for ≤ 30 minutes and every read goes to `gpu-be`.
- Disk 1.4 T free (floor 200 G). Cells used: 2 of CAMP_MAX_CELLS=32. Submissions this wake: 2 of 2 allowed.
- GPU-hours spent by this campaign so far: **≈ 0.2 of 115** (gate 0(a) cost nothing; the two running cells are capped
  at 0:30 and 0:45 wall on one GPU each).

## Law changed this wake (tightening only — hard rule 3 forbids relaxing)
- **Gate 0(b) now also requires the two length numbers `tx_check.py` already prints**: mean words per page within
  ±10% relative of the slow path's mean, and share of pages at the 1,024-token cap within ±5 pt. Why: the campaign's
  stated invariant is that training and evaluation transcribe with the same program, yet the PASS branch sends one
  program to the eval pages and the other to the 85,000 finetune pages; word overlap and answer presence cannot see a
  systematic difference in how much of a page each program writes, which would train the model on one kind of text and
  judge it on another. This was the third gap named by the law's own read-only question reviewer
  (`QUESTION_REVIEW.md`). Failing the new numbers takes the existing FAIL branch (the fast program on BOTH sides, the
  three eval blocks rebuilt with it, ≈ 1 GPU-h) — it never stops the campaign, and no existing bar was loosened.
  Written before job 204834 produced any output.

## Flagged, not yet a question for the owner
- **The repeat set, if arm T lands between +3 and +5 points.** The law says that band goes to the owner with nothing
  started, because no repeat set is ready. That may change on its own: the pisco chat's job 204825 is transcribing the
  pages of the larger document test (`eval_data/mm_docqa_5000_1m`, 3,135 questions disjoint from the gating 1,500).
  If those transcriptions land, the repeat set becomes buildable for roughly the cost of one read. Nothing is asked and
  nothing is built now — this is weeks away, behind gate 1 and gate 2, and the file belongs to another label.
- **Arm T changes three training settings together with the text slots** (8 documents per row instead of 4, chunking
  on, a longer decoder prompt) because the row format forces them; the only cell that holds them fixed is arm N,
  behind the owner checkpoint. Also named by the question reviewer. It becomes live only at gate 2 and the owner
  already owns that checkpoint, so it is not asked now.

## Blockers / needs the owner
- None. No BLOCKED.md.
