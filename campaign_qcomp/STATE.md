# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- provisional: Feasibility gate G0 PASS: the question adds few memory slots on documents, so the comparison is fair on
  its headline set. Slots per page without / with the question: documents finetune rows 120.0 / 122.3 = +1.7% median
  per page (80 pages, bar 5%); documents eval set 108.5 / 110.7 = +1.9% (80). Counter check: question ×20 = +25.6% (bar
  20%). All 19,532 image slots sit inside their image grid; 4.0% of text slots (47 / 1,177) sit on the question
  prefix. Job 195754, verdict closed (PASS).
- provisional: reported, not a stop: photos 42.1 / 44.9 slots per page = +5.3% median (+6.4% total, 20 pages); text
  56.8 / 58.9 = +4.6% median (+3.7% total, 20 rows of one passage each). Job 195754.
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100, control weights ft_P_s42: documents 426 / 429 ms (4 pages per question), photos 100 / 100 ms, text
  74 / 74 ms. With a stored index the query-time compression is 0 ms; with the question every question recompresses its
  pages and the index is not reusable. Job 195756, verdict closed.
- provisional: Gate 1 PASS (plumbing, decides nothing). Training smoke, 20 steps = 1,280 rows, seed 42: config check 5
  differences, 0 unexpected; the query-dependent collator line once; no NaN; loss .518 / .487 at steps 10 / 20 vs the
  control smoke 194988 .515 / .519 (same seed, same rows). Job 195755, verdict closed. Read smoke of
  `scripts/qcomp/eval_q.sbatch`: 6 / 6 sets exit 0, 20 rows each, judge on every row, 0 unparseable, 0 `exceeds`;
  slots with / without the question on the same 20 questions: documents 7,816 / 7,596 (+2.9%), text 881 / 839 (+5.0%).
  Job 195765, verdict closed.
- provisional: mixed guard, control side, seed 42 (P-ft s42 on the 500-question image + transcription set, unchunked,
  compressor chunk length 2,048, cap 512): judge accuracy .664 (n 500; slidevqa .681, infovqa .569, mpdocvqa .743),
  every row judged, 0 unparseable; 649 slots per question. Job 195763, verdict closed (health OK). Read only against
  arm Q's twin later; it decides nothing alone.

**Open, and running**
- Arm Q finetunes, 437 steps = 28,000 rows (1 epoch) each, on homer-018 since 03:48: seed 42 job 195782, seed 43 job
  195783. Config check OK (s42: 4 differences, s43: 5, all on the allow-list). GPU in use (24 GB each). Expected end
  ≈ 14:40-15:00 (control finetunes took 10:48 / 10:59).
- Mixed guard, control side, seed 43: job 195784 on homer-016 (relaunch 1 of 2 of 195764, which ran 55 min on the CPU of
  broken node homer-012). GPU in use (20 GB).
- The control's cap-512 reads on documents / photos / text (and the uncompressed decoder) are campaign longread's arm
  C. All its launches died on broken nodes; it asks its owner for a third launch (campaign_longread/BLOCKED.md). Nothing
  is queued. Hand-off 183140 tells longread qcomp needs those files by ≈ 2026-12-10 18:00. Gate 2 cannot be read
  without them; this campaign never launches a twin (law).
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 03:43-03:55)
- Read gate 1 (training smoke 195755, read smoke 195765): PASS, verdicts closed. Code review of the 02:43 wake: 0
  findings (CODEREVIEW.md).
- Found the seed-43 mixed control 195764 on homer-012 running on the CPU for 55 min (log line 3: CUDA `Error 802:
  system not yet initialized`; `expmon occupancy` 0 / 81,920 MiB). Killed, verdict closed "node fault", relaunched the
  same 4-arg argv and env as 195784 with `--force` (launch reads the node-fault verdict as a dead arm: gripe +1
  bcedcbaf), `--mem 27G` (s42 twin MaxRSS 17.2 GiB × 1.5; 195763 ran over its 16G and still completed), `--time 0:50:00`
  (s42 twin 15:32 × 3). Gripe +1 782a5c7f (check called the CPU-fallback job OK). known_issues row added.
- Bad-node pattern (from longread, checked here with `scontrol … BootTime`): nodes rebooted 2026-12-09 23:49 to
  2026-12-10 00:57 = homer-011, 012, 013, 014, 017, 019 are broken or suspect; 010, 016, 018, 020 (booted 2026-12-07)
  work. Partition `gpu` lists 012 / 013 / 019 as idle, so trainings exclude them too.
- Launched the two arm-Q finetunes: `scripts/qcomp/ft_qd.sbatch 42` (195782) and `43` (195783), `--stage Q --parent
  195755`, `-p gpu -C gpu_a100 -c 8 --mem 36G --time 13:40:00 --exclude 'homer-[011-014],homer-017,homer-019'` (header
  `--requeue`; `pisco/train.py` resumes from the last checkpoint, saved every 100 steps). `gpucap land a100 1`: yes, 9
  nodes, 0 of 8 owner GPUs used. `--time` = 90 s/step (control full runs incl. evals) × 437 × 1.25.
- Rewrote `docs/query_compression.md` (status + gate 1 table); refreshed `expmon display --exp qcomp`.
- Submitted 3 (cap 3): 195782, 195783, 195784.

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, verdict closed |
| 195755 | Q gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows (20 steps) | — | PASS, verdict closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | verdict closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | — | .664, verdict closed (health OK) |
| 195764 | mixed guard, control s43 | CANCELLED (killed) | 56:35 | 0 | — | node fault homer-012, verdict closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | — | PASS, verdict closed |
| 195782 | Q finetune s42 | RUNNING | since 03:48 | 28,000 rows (437 steps) | ≈ 14:40 | homer-018, --time 13:40:00 |
| 195783 | Q finetune s43 | RUNNING | since 03:48 | 28,000 rows (437 steps) | ≈ 14:40 | homer-018, --time 13:40:00 |
| 195784 | mixed guard, control s43 (relaunch 1 of 2) | RUNNING | since 03:49 | 500 questions | ≈ 04:05 | homer-016, --time 0:50:00 |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 shake-out | PASS (195754) | — |
| X cost | done (195756) | report beside every score |
| C control | trained; cap-512 house reads = longread's arm C, NOT queued (longread BLOCKED on its owner; hand-off 183140) | read `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520[_cml4096]_mnt512_<set>.json` when they exist; never a twin |
| Q gate 1 | PASS (195755, 195765) | — |
| Q gate 2 | finetunes 195782 / 195783 running | NEXT wake (checkpoint-100 of s42 exists): (1) read 195784 health + verdict; (2) copy `checkpoint-100` of both seeds (all but optimizer.pt, scheduler.pt, training_args.bin) to `expQ/qcomp/ft_qd_s4X_step100/checkpoint-100` plus `training_config.yaml` beside it, BEFORE step 300 (≈ 11:20; save_total_limit 2); (3) submit `eval_q.sbatch expQ/qcomp/ft_qd_s42/model` afterok 195782 and `…s43/model` afterok 195783 (`--stage Q_eval -p gpu-be --exclude 'homer-[005-009],homer-[011-014],homer-017,homer-019' -c 4 --mem 27G --env MNT=512 --env PX=1003520`, `--time` from measured walls × 3: estimate per model docs ~56 + photos ~38 + text ~34 + mixed ~16 + docs QD=0 ~56 + text QD=0 ~34 min ≈ 3.9 h → derive from the cap-512 walls known then); (4) the step-100 preview of s42 (eval_q with a LIMIT on the copy) = 3rd submission |
| Q mixed guard | control s42 done (.664), s43 running (195784) | arm Q side is set 4 of eval_q; read beside the slot growth of the two files (total slots, QD / control − 1) |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- 195755: COMPLETED 0:0, 20 / 20 steps, losses `{'loss': '0.5176', 'grad_norm': '0.2617'}` (step 10) and `'0.4869'`,
  `'0.1719'` (step 20); eval_loss .435 at step 20. Control smoke 194988 log: .515 / .5185, 87.88 s/it.
- 195765: per-file n 20, judged 20, unparseable 0, `query_dependent` True on the 4 QD files and False on the 2 QD=0
  files; longest decoder prompt 635 tokens; the log's own `exceeds` count line reads 0; 0 `Error 802`.
- 195763: n 500, judged 500, unparseable 0, 0 `exceeds` in `eval_mm_4b_195763.out`; longest prompt 1,093 tokens; the
  eval's limit is `--decoder_max_length` default 2,048 and it raises above it (`scripts/eval_mm_docqa.py`:484), so the
  log's "Decoder max length in collator 1024" cut nothing. MaxRSS 17.2 GiB.
- 195782 / 195783 config check (verbatim): s42 `ALLOWED collator_kwargs.query_dependent: '<absent>' -> True`,
  `frozen_base_dtype -> None`, `torch_dtype -> 'bfloat16'`, `model_name_or_path … -> …/expQ/rebuild/P/model`,
  "4 difference(s), 0 unexpected -> OK"; s43 the same + `hf_training.seed: '<absent>' -> 43`, "5 difference(s), 0
  unexpected -> OK". Both logs: 0 `Error 802`; occupancy 24.2 / 24.4 GB.
- 195784: 0 `Error 802`, "[pisco] loaded trainable state … connector=<All keys matched successfully>", 20.0 GB in use.
- md5 at launch: eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py
  a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001 (= the control finetunes', G0's and the smokes'); ft_qd.sbatch
  13347db0 and eval_q.sbatch 6f581582 = `git show HEAD:<path> | md5sum` (committed); git d73b348; `git status --short
  pisco/ eval_mm_4b.sh scripts/` clean after the last launch.

## Blockers / needs the owner
(none for this campaign; gate 2 waits on longread's control files, hand-off 183140)
