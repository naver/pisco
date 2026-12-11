# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 2 — 2026-12-12 00:09 (woken because the gate-0 smoke 196713 ended, as wake 1 asked). Everything below
is re-derivable from `expmon grid firstshot`, the job logs named, and the saved outputs named.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 passed in full, and the new stage 2 is training.** The last missing part, (d), was the 20-step
  plumbing smoke of arm D's launcher (job 196713, COMPLETED 0:0, 25 min, homer-010, 1,280 rows): the config
  check against the recorded control found **2 differences, 0 unexpected** (the data and the step cap, both
  allowed), loss fell 2.102 → 1.673 (ce 1.731 → 1.377, distillation 0.743 → 0.591), gradient norm ≈ 1.0, no
  NaN, no out-of-memory (34.2 GB used of 120 GB), and the start-up task mix printed
  `{image_ae .2, text .5, image_cont .05, desc .15, find .1}` = the plan exactly. The empty `TASK COUNTS`
  section is by design (known_issues: one print per 5,000 rows per worker; the smoke gave each worker 320).
- **Arm D runs with the one variable confirmed on the real run, not just on a smoke.** Job 196755 started
  2026-12-12 00:26 on homer-013 and its own config check against `expQ/rebuild/P/training_config.yaml`
  prints **1 difference, 0 unexpected** — `data.training_dataset`, nothing else (log
  `expQ/firstshot/pt_fs_196755.out`). 2,489 steps × 64 rows = 159,296 rows = 1 epoch of the first-shot data.
- **The 2026-12-11 code merge is inert on this read path (new, and it matters for every gate-2 pairing).**
  The two control finetunes re-read with today's code on the house document set reproduced campaign
  longread's recorded files **answer for answer: 1,500 / 1,500 identical at seed 42 and at seed 43**, judge
  accuracy .6500 vs .6500 and .6460 vs .6460 (jobs 196714 / 196715 vs
  `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520_mnt512_mm_docqa_1500_1m.json`). The law's
  blocking "same code on both sides" worry is settled for the compressed path on documents.
- **The gate-1 reading tools are sound, and this time the output is on disk.** `recall_pair.py` recovers the
  recorded known positive **+8.6 pt** [+4.9, +12.7], 68 pages up / 31 down, sign p **.00026**, n 100
  (control .777 vs its predecessor .691) — saved at
  `expQ/firstshot/gate1_tools/knownpos_p_minus_k_heldout.txt`. A file paired with itself returns exactly
  **+0.000** (`…/selfpair_p_heldout.txt`); that null is weak by construction and is not treated as a second
  program. Derived on the login node with stdlib `python3`, 0 GPU-h (hard rule 9 allows it).
- **There is room to improve, re-derived from the recall files themselves** (`…/p_newtypes_pertype.txt`):
  today's control rebuilds **.629** of a new-type page's words over **267 pages** — scans .761 (60), charts
  .653 (60), tables .622 (60), app screens .541 (60), web pages .494 (27) — against **.777** on held-out
  dense PDF pages of the kind it trained on (job 194826). 4 of the 5 types sit below the .727 bar, so gate
  0(c) = PASS. The law quotes the job's own summary line (.631 on 261, app screens .539 on 54); the
  file-derived numbers above are the ones reported.

**Open, and running**
- **Arm D, the new stage 2 — job 196755**, 1 epoch of 159,296 rows on 1 A100, started 00:26, expected ≈ 33 h
  (wall granted 43 h = steady-state 48.7 s/step × 2,489 × 1.25). Everything after it waits on it.
- **Control re-reads, house sets — jobs 196714 (seed 42) / 196715 (seed 43)**: documents done (above),
  photos and text still running.
- **Control reads, the three sets nobody has scored at this answer cap — jobs 196756 / 196757**: held-out
  documents (365 questions), held-out charts (500), HotpotQA (1,500, long-context setting). New files, so no
  permission was needed. Queued on the preemptible partition.
- **One owner question, not blocking** (BLOCKED.md): regenerating the three recorded no-compression
  reference files. Updated this wake with the identity evidence above, a corrected cost (**≈ 1 GPU-h**, from
  job 195855's 58 minutes, not the earlier guess of 2), and a new option D that settles it for ≈ 0.2 GPU-h
  without overwriting anything — a 100-question uncompressed read gets its own `_lim100` file name
  (`eval_mm_4b.sh:72`). I run D at the next wake unless the owner says otherwise.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 196755 | **D — the new stage 2**, 2,489 steps = 159,296 rows = 1 epoch | RUNNING homer-013 | config check 1 difference / 0 unexpected; `--time 43:00:00`; output `expQ/firstshot/D/` |
| 196714 | ctl — `ft_P_s42` on documents + photos + text, cap 512 | RUNNING homer-010 | documents .6500 = recorded, 1500/1500 identical; photos + text to come |
| 196715 | ctl — `ft_P_s43`, same three sets | RUNNING homer-010 | documents .6460 = recorded, 1500/1500 identical |
| 196756 | ctl — `ft_P_s42` on held-out documents, held-out charts, HotpotQA | PENDING (Priority) | never-scored sets; new files |
| 196757 | ctl — `ft_P_s43`, same three sets | PENDING (Priority) | never-scored sets; new files |
| 196713 | D_smoke — gate 0(d) | closed (verdict recorded) | PASS, numbers above |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583), each with the ledger
  verdict "not a campaign cell". Nothing of theirs is running. **This campaign's own cells number 6.**
- Live sibling jobs, never touched: `longread` 196320 / 196321 / 196322 / 196490, `qmem` 196396, daemon
  195708, and the unlabelled `mm_bench` jobs of another chat.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | RUNNING (196755), ≈ 33 h | mid-run, free: compare its loss curve with the control's recorded one at the same rows seen (`expQ/rebuild/pt_stage2_194580.out`) — "on track to tie" is a reason to redirect. At the end: health (2,489 / 2,489 steps, no NaN, last-10 loss beside the control's, task shares per source summed over the 4 workers), then gate 1. Checkpoints rotate (`save_steps` 250, `save_total_limit` 2 = only the last ~500 steps survive), so any checkpoint wanted for a preview recall must be copied out within ~7 h of being written |
| gate 1 — page word recall D − P | tools verified, cells need D | one `recall.sbatch` job per set holding BOTH models on ONE node |
| A — two finetunes from D | waits on **gate 1**, not just on D | the law puts gate 1 *before any finetune*, so do NOT chain arm A straight onto 196755: read the recall cells first, then launch both seeds |
| control re-reads, house sets | documents settled; photos + text running | read 196714 / 196715 when they end |
| control reads, never-scored sets | 196756 / 196757 queued | read them when they end |
| uncompressed ceiling | recorded files exist for the 3 house sets; 3 sets never read | run option D's 100-question probe, then the 3 never-read sets (no permission needed) |
| T-full / T-frozen | behind the owner checkpoint, after gates 1 and 2 | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line of this campaign. Capacity at launch: 2 free A100 nodes, personal GPU quota 6 of
  8 in use before arm D, 7 after. Disk 4.3 T free (floor 200 G).
- Arm D sized from measurement, not a guess: smoke steps 11–20 ran 48.7 s/step (step 1 took 319 s of
  start-up and is excluded); the recorded fp32 control took 38.5 h for 2,500 steps (job 194580, 55.4
  s/step), so ≈ 33 h here is consistent and the 43-h wall has margin. Memory: smoke 34.2 GB of 120 GB.
- Code md5s of every cell launched this wake (two cells pair only on these): `eval_mm_4b.sh` b46cb720,
  `scripts/eval_mm_docqa.py` ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py`
  b1b5135d, `pisco/model.py` 2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/mem_recall.py`
  9f241620, `scripts/firstshot/pt_fs.sbatch` 98d4f888 (byte-identical to the smoke's), `pt_mm_4b.sh`
  0c35864a, `scripts/longdoc/eval_seq.sbatch` a0a2a212; git f7a3779.
- Spend: the smoke cost 0.42 GPU-h. Arm D will cost ≈ 33 h of its 40-h line. Running evals not yet counted.
- **Budget note, now less alarming than wake 1 feared.** Wake 1 re-sized the control reads from campaign
  longread's 3.3 h / 4.5 h for three sets. This campaign's re-read did the 1,500-question document set in
  about 27 minutes, so the earlier "round 1 lands near 97 GPU-h of 85" is probably pessimistic. The real
  figure goes into the arm-T checkpoint table once 196714 / 196715 / 196756 / 196757 have ended.
- **Correction to the law's wording, not to its substance:** the law says "eight new training sets". Arm D
  trains on **seven** (`pt_fs.sbatch` and the config check both list seven paths, 159,353 rows); the eighth,
  `firstshot_text_ft_4k_teacher`, belongs to arm T's finetune. No number changes.

## Blockers / needs the owner
- BLOCKED.md — the one question above, rewritten this wake with new evidence, a corrected cost and an option
  that needs no permission. **Nothing waits on it**, so NEXT is not `waiting-owner`.
- No guard refusal this wake. No code written, no patch applied, nothing committed by me.
- Filed one gripe (gap): a result derived in the wake with no SLURM job (a gate known-positive, an identity
  check) has nowhere to live — `expmon probe` needs a job id, so the verifier downgrades it to provisional
  twice running. Suggested a `--no-job --evidence <path>` form. Worked around this wake by saving every
  derivation to `expQ/firstshot/gate1_tools/` and citing the path.
