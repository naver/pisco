# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 3 — 2026-12-12 00:39 (woken by the owner files: a GATE marker and a REQUEST). Everything below is
re-derivable from `expmon grid firstshot`, the job logs named, and the saved outputs named.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The owner's REQUEST of 00:39 is executed.** It told this campaign to apply its own recommendation on
  the one open question — "D first, then A only if D shows a difference" — where D is a 100-question
  re-read with the no-compression decoder that writes a **new** file and overwrites nothing. That read is
  **job 196772**, launched this wake (0.1 GPU-h expected, `--time 0:30:00`). BLOCKED.md and REQUEST are
  deleted, as the REQUEST instructed.
- **The 2026-12-11 code merge is inert on the compressed read path — now on every house set and both
  seeds, not just documents.** Control finetune seed 42 (job **196714**, COMPLETED 0:0, 1:04:08,
  homer-010) and seed 43 (job **196715**, COMPLETED 0:0, 1:05:31, homer-010) were re-read with today's
  code and reproduce campaign longread's recorded files **answer for answer AND verdict for verdict**:
  documents 1,500/1,500, photos 1,500/1,500, text 1,500/1,500 at each seed — **9,000 answers and 9,000
  judge verdicts identical**, 0 unparseable. Judge accuracy seed 42 **.6500 / .6860 / .7180** and seed 43
  **.6460 / .6793 / .7187**, each equal to the recorded value. Derivation saved at
  `expQ/firstshot/gate1_tools/ctl_rereads_vs_recorded.txt`. Gate 2's "same code on both sides" no longer
  blocks any compressed-path pairing; posted to the sibling campaigns as news `n9b6879`.
- **Gate 0 passed in full and the new stage 2 is training** (unchanged from wake 2, verdicts recorded):
  (a) 0 rows without a target on all seven sets, 159,353 rows (job 196459); (b) owner accepted the dedup
  drop list (job 196450); (c) the control's page word recall on the NEW page types is **.629 over 267
  pages** vs **.777** on held-out dense PDF pages, 4 of 5 types below the .727 bar (job 196449); (d) the
  20-step smoke (job **196713**, COMPLETED 0:0, 25:15, 1,280 rows) printed config check **2 differences,
  0 unexpected**, loss 2.102 → 1.673, no NaN, no out-of-memory.

**Open, and running**
- **Arm D, the new stage 2 — job 196755**, 1 epoch of 159,296 rows on 1 A100 (homer-013). At step **29 of
  2,489**, **47.3 s/step**, loss 1.899 (ce 1.469, distillation 0.859), gradient norm 0.71, no NaN —
  projected ≈ 32 h against a 43-h wall. Everything after it waits on it.
- **The no-compression probe — job 196772** (launched this wake): first 100 document questions, today's
  code, new file `…_mm_docqa_1500_1m_lim100.json`. If its 100 answers equal the recorded ceiling's first
  100, the recorded ceiling (.824 documents / .707 photos / .807 text, job 195855) is valid under today's
  code and nothing needs regenerating; if they differ, that is the finding and the three recorded files
  get copied aside and re-read (≈ 1 GPU-h). **Next wake decides this.**
- **The no-compression ceiling on three sets nobody has ever read — job 196773** (launched this wake):
  held-out documents (365 questions), held-out charts (500), HotpotQA (1,500). New files, nothing
  overwritten, no permission needed. Pairs with the control reads 196756 / 196757 on the same three sets,
  which are still queued.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 196755 | **D — the new stage 2**, 2,489 steps = 159,296 rows = 1 epoch | RUNNING homer-013 | step 29, 47.3 s/step, loss 1.899, grad norm 0.71; `--time 43:00:00`; output `expQ/firstshot/D/` |
| 196772 | option D — no-compression read, 100 document questions | PENDING gpu-be | decides whether the recorded ceiling needs regenerating |
| 196773 | no-compression ceiling, held-out documents + held-out charts + HotpotQA | PENDING gpu-be | new files only; `--time 2:30:00` |
| 196715 | ctl — `ft_P_s43` on documents + photos + text | closed (verdict recorded) | .6460 / .6793 / .7187, all three = recorded, 4,500/4,500 identical |
| 196756 | ctl — `ft_P_s42` on held-out documents, held-out charts, HotpotQA | PENDING (Priority) | never-scored sets; new files |
| 196757 | ctl — `ft_P_s43`, same three sets | PENDING (Priority) | never-scored sets; new files |
| 196714 | ctl — `ft_P_s42`, three house sets | closed (verdict recorded) | identity PASS, numbers above |
| 196713 | D_smoke — gate 0(d) | closed (verdict recorded) | PASS, numbers above |
| 196767 | option D, first submission | CANCELLED unstarted | its log would have landed in the stood-down campaign longdoc's dir; resubmitted as 196772 with `-o`/`-e` into `expQ/firstshot/` |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), each with the ledger
  verdict "not a campaign cell". Nothing of theirs is running. **This campaign's own cells number 9.**
- Live sibling jobs, never touched: `longread` 196320 / 196321 / 196322 / 196490, `qmem` 196396, `instr`
  196758 / 196759 / 196760, daemon 195708, and the unlabelled `mm_bench` jobs of another chat.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | RUNNING (196755), ≈ 32 h left | mid-run, free: compare its loss curve with the control's recorded one at the same rows seen (`expQ/rebuild/pt_stage2_194580.out`) — "on track to tie" is a reason to redirect. At the end: health (2,489 / 2,489 steps, no NaN, last-10 loss beside the control's, task shares per source summed over the 4 workers), then gate 1. Checkpoints rotate (`save_steps` 250, `save_total_limit` 2 = only the last ~500 steps survive), so any checkpoint wanted for a preview recall must be copied out within ~7 h of being written |
| gate 1 — page word recall D − P | tools verified, cells need D | one `recall.sbatch` job per set holding BOTH models on ONE node |
| A — two finetunes from D | waits on **gate 1**, not just on D | the law puts gate 1 *before any finetune*, so do NOT chain arm A straight onto 196755: read the recall cells first, then launch both seeds |
| control re-reads, house sets | **both seeds closed**, identity PASS | none |
| control reads, never-scored sets | 196756 / 196757 queued | read them when they end |
| no-compression ceiling | house sets: recorded files stand, 196772 is checking them against today's code | **next wake:** 100 answers identical → keep the recorded ceiling and close the question; differ → copy the three recorded files into `expQ/firstshot/baseline_kept/` and re-read them (≈ 1 GPU-h) |
| no-compression ceiling, never-read sets | 196773 queued | read it when it ends |
| T-full / T-frozen | behind the owner checkpoint, after gates 1 and 2 | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line of this campaign. Disk 4.3 T free (floor 200 G). Free GPUs at launch: 1 in
  `gpu-be`, so both new reads are queued, not running.
- Three submissions this wake, the cap: 196767 (cancelled unstarted, log path), 196772, 196773.
- `--time` from measurement, never a guess: 196772 `0:30:00` = 6 min × 3 (100 questions × 0.83 s + a 60-s
  model load + a ~3.6-min judge, all read off job 195855's own log); 196773 `2:30:00` = 36 min × 3 (365 +
  500 image questions at 0.83 s, 1,500 text at 0.51 s, three model loads, three judges, same log).
- Code md5s of both cells launched this wake: `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py`
  ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py` b1b5135d, `pisco/model.py`
  2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/eval_seq.sbatch` a0a2a212,
  `scripts/longdoc/eval_mnt.sbatch` 900ddc3e; git f7a3779. No code was written or patched this wake.
- Spend so far: smoke 0.42 GPU-h + control re-reads 196714 1.07 h and 196715 1.09 h; arm D will cost
  ≈ 32 h of its 40-h line; the two reads launched this wake ≈ 0.7 h together. The control / ceiling line
  (8 GPU-h) is at ≈ 3 h used with ≈ 2.5 h still queued — inside budget.
- Why base mode is safe to run from this campaign: `--mode base` uses `--checkpoint_path` only to read
  `decoder_model_name` (`scripts/eval_mm_docqa.py:700`) and `eval_mm_4b.sh:31` forces the output folder to
  `expQ/base_qwen35_4b/`, so the checkpoint argument is this campaign's own symlink and no sibling dir is
  written. Added to known_issues.md.

## Blockers / needs the owner
- **None.** BLOCKED.md is deleted: its only question was answered by the owner's standing rule and the
  answer is executed (job 196772). NEXT is `wake-when`, not `waiting-owner`.
- The `GATE` file in this directory is **empty** (0 bytes, written by the tick at 00:39 beside the
  REQUEST). It carries no instruction, so nothing was done with it and it was left in place.
- No guard refusal this wake.
- Two gripes filed, both as +1 of an open report: `9d7d36e4` (expmon launch sends a frozen launcher's log
  to another campaign's dir unless `-o`/`-e` are passed before a literal `--`; cost a cancel and a
  resubmit here) and `43db294f` (`expmon display --exp firstshot` writes an empty page — "0 table rows
  from 0 runs" — while the grid has 48 runs, 2 verdicts and 3 probes, so this campaign's named default
  deliverable ships blank every wake).
