# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- provisional: Feasibility gate G0 PASS: the question adds few memory slots on documents, so the comparison is fair on
  its headline set. Slots per page without / with the question: documents finetune rows 120.0 / 122.3 = +1.7% median
  per page (80 pages, bar 5%); documents eval set 108.5 / 110.7 = +1.9% (80). Counter check: question ×20 = +25.6% (bar
  20%). All 19,532 image slots sit inside their image grid; 4.0% of text slots (47 / 1,177) sit on the question
  prefix. Job 195754, verdict closed (PASS).
- provisional: reported, not a stop: photos 42.1 / 44.9 slots per page = +5.3% median (+6.4% total, 20 pages); text
  56.8 / 58.9 = +4.6% median (+3.7% total, +9.2% mean per row; 20 rows of one passage each). These straddle the 5% guard
  line, so a photo or text GAIN needs the total-slot growth of the two 1,500-row eval files (law). Job 195754.
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100, control weights ft_P_s42: documents 426 / 429 ms (4 pages per question), photos 100 / 100 ms, text
  74 / 74 ms. With a stored index the query-time compression is 0 ms; with the question every question recompresses its
  pages and the index is not reusable. Job 195756, verdict closed.
- provisional: Gate 1 PASS (plumbing, decides nothing). Training smoke, 20 steps = 1,280 rows, seed 42: config check 5
  differences, 0 unexpected; the query-dependent collator line once; no NaN; loss .518 / .487 at steps 10 / 20 vs the
  control smoke 194988 .515 / .519 (same seed, same rows; .003 above at step 10, below at step 20). Job 195755, verdict
  closed. Read smoke of `scripts/qcomp/eval_q.sbatch`: 6 / 6 sets exit 0, 20 rows each, judge on every row, 0
  unparseable, 0 `exceeds`; slots with / without the question on the same 20 questions: documents 7,816 / 7,596
  (+2.9%), text 881 / 839 (+5.0%). Job 195765, verdict closed.
- provisional: mixed guard, control side (the 500-question image + transcription set, unchunked, compressor chunk
  length 2,048, cap 512): P-ft s42 judge accuracy .664 (n 500; slidevqa .681, infovqa .569, mpdocvqa .743), job 195763;
  P-ft s43 .646 (n 500; slidevqa .717, infovqa .521, mpdocvqa .701), job 195784 (relaunch 1 of 2 of node-fault 195764).
  Both: every row judged, 0 unparseable, 0 `exceeds`, 324,319 slots = 649 per question. Verdicts closed (health OK).
  Read only against arm Q's twin of the same seed; decides nothing alone.

**Open, and running**
- Arm Q finetunes on homer-018 since 03:48, 437 steps = 28,000 rows (1 epoch) each: at 06:43 seed 42 (195782) at step
  115, seed 43 (195783) at step 114 (≈ 7,300 rows, 0.26 epoch), ≈ 90 s per step → end ≈ 14:50 (wall limit 13:40 h =
  17:28). No NaN. provisional (training signal, decides nothing): answer loss mean of logged steps 10-110 .439 vs the
  control's .453 (s42, 194989) and .442 vs .462 (s43, 195192), same rows; held-out loss at step 100 .345 vs .365 (s42)
  and .327 vs .415 (s43). Probes recorded at 7,040 rows.
- Step-100 copies (model files only; `diff -rq` = only optimizer.pt, rng_state.pth, scheduler.pt, training_args.bin
  missing) at `expQ/qcomp/ft_qd_s4{2,3}_step100/checkpoint-100` + `training_config.yaml`: safe from the trainer's
  rotation at step 300.
- Step-100 preview, seed 42 (195795, homer-010, RUNNING): `eval_q.sbatch` on the step-100 copy, first 300 questions
  of each of the 6 reads. The sets are sorted by source (documents = slidevqa 200 + infovqa 100; photos = vizwiz; text =
  BioASQ 250 + DROP 50), so it is read ONLY inside the model: question on vs off on the same rows (documents, text).
- Gate 2 reads of arm Q: 195793 (s42, afterok 195782) and 195794 (s43, afterok 195783), PENDING on their finetune;
  6 reads each (documents / photos / text / mixed with the question, documents / text without), ≈ 3.8 h → files ≈ 18:40.
- The control's cap-512 reads on documents / photos / text (and the uncompressed decoder) are campaign longread's arm
  C. Nothing queued: longread asks its owner for a 4th launch (campaign_longread/BLOCKED.md, first question; NEXT
  `waiting-owner`). Hand-off 183140 is open and claimed by longread. Gate 2 (the decision) cannot be read without them;
  this campaign never launches a twin (law). Readable without them: the mixed guard and arm Q's with-vs-without reads.
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 06:43-07:05)
- Woken by the step-100 checkpoint of seed 42. Verifier: 9 claims, 0 unsupported (warnings folded into the TL;DR: the
  text guard needs the 1,500-row slot total; text mean +9.2% added). CODEREVIEW (0243): 0 findings.
- 195784 health read and verdict closed (above).
- Copied both step-100 checkpoints before the step-300 rotation (≈ 11:20).
- Compared the in-flight training with the control logs (expQ/rebuild/ft_194989.out, ft_195192.out); `expmon probe`
  for both runs.
- Launched 3 (cap 3): 195793, 195794 (gate 2 reads, chained), 195795 (preview). Flags: `-p gpu-be --exclude
  'homer-[005-009],homer-[011-014],homer-017,homer-019' -c 4 --mem 40G --env MNT=512 --env PX=1003520`; `--time` 11:30:00
  for the full reads (per model ≈ 3.8 h: documents 2.8 s per question = the mean of the cold 4.3 and warm 1.3 s of smoke
  195765, photos 0.8, text 0.6, mixed 16 min measured by 195784, + 6 × 4 min model and judge loads; × 3), 3:20:00 for
  the preview (300 / 1,500 of that + loads ≈ 65 min × 3); `--mem` = largest eval MaxRSS 26.1 GiB (195784) × 1.5.
  `scontrol` ReqTRES shows mem=40G (squeue's 16G is cosmetic, known_issues row).
- Rewrote `docs/query_compression.md` status + new sections "Training so far" and "Mixed guard, control side".
- known_issues: 2 rows (row-limited reads are source-sorted; squeue memory display). Gripe +1 fa3c0b6d (runs.jsonl
  drops --dependency and --mem).

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, verdict closed |
| 195755 | Q gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows (20 steps) | — | PASS, verdict closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | verdict closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | — | .664, verdict closed |
| 195764 | mixed guard, control s43 | CANCELLED (killed) | 56:35 | 0 | — | node fault homer-012, verdict closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | — | PASS, verdict closed |
| 195782 | Q finetune s42 | RUNNING | since 03:48 | 7,360 / 28,000 rows at 06:43 | ≈ 14:50 | homer-018, --time 13:40:00 |
| 195783 | Q finetune s43 | RUNNING | since 03:48 | 7,296 / 28,000 rows at 06:43 | ≈ 14:50 | homer-018, --time 13:40:00 |
| 195784 | mixed guard, control s43 (relaunch 1 of 2) | COMPLETED 0:0 | 16:14 | 500 questions | — | .646, verdict closed |
| 195793 | Q gate-2 reads s42 (6 sets) | PENDING afterok 195782 | — | 1,500 × 5 + 500 | ≈ 18:40 | --time 11:30:00 |
| 195794 | Q gate-2 reads s43 (6 sets) | PENDING afterok 195783 | — | 1,500 × 5 + 500 | ≈ 18:40 | --time 11:30:00 |
| 195795 | Q step-100 preview s42 (6 sets × 300) | RUNNING | since 06:51 | 300 per set | ≈ 08:00 | homer-010, --time 3:20:00 |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 shake-out | PASS (195754) | — |
| X cost | done (195756) | report beside every score |
| C control | trained; cap-512 house reads = longread's arm C, NOT queued (longread waits on its owner; hand-off 183140) | read `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520[_cml4096]_mnt512_<set>.json` when they exist; never a twin |
| Q gate 1 | PASS (195755, 195765) | — |
| Q preview | 195795 running | NEXT wake: health (rows 300, judge on all, 0 unparseable, 0 `exceeds`, rc 0 per set); `scripts/paired_judge.py` QD=1 vs QD=0 on documents and text (same 300 rows, same model); slots per file; verdict closed; one `expmon note`; table in docs/query_compression.md |
| Q gate 2 | finetunes 195782 / 195783 running; reads 195793 / 195794 chained | after the preview: `wake-when job:195793,195794`. Then: finetune health (437 / 437 steps, no NaN, last-10 loss vs .392 / .400); read health (1,500 rows, judge on all, 0 unparseable, 0 `exceeds` in the eval_q log, `query_dependent` flag per file); mixed guard vs 195763 / 195784; QD=1 vs QD=0 within arm Q; documents / photos / text vs control only if longread's files exist |
| Q mixed guard | control s42 .664, s43 .646 done | arm Q side is set 4 of 195793 / 195794; read beside the slot growth of the two files (total slots, QD / control − 1) |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- 195782 / 195783 logs (06:43): steps 115 / 114 of 437, 90.5 / 88.5 s per step, `grep -ci "nan\|Error 802"` 0 each;
  losses at logged steps 10-110: s42 .609 .515 .420 .452 .433 .456 .392 .434 .380 .382 .353; s43 .619 .501 .431 .426
  .399 .423 .475 .410 .380 .393 .406; control s42 (ft_194989) .575 .535 .431 .441 .428 .450 .419 .466 .422 .421 .394;
  control s43 (ft_195192) .592 .509 .449 .464 .431 .449 .490 .439 .405 .419 .433. Held-out loss at epoch .2291 (step
  100): .3445 / .3266 vs control .365 / .4146.
- 195784: COMPLETED 0:0 16:14 homer-016, MaxRSS 27,383,100 K = 26.1 GiB (asked 27G), result file n 500, judged 500,
  `judge_unparseable` 0, `query_dependent` false, `image_max_pixels` 1,003,520, longest prompt 1,093; 0 `exceeds` and 0
  `Error 802` in eval_mm_4b_195784.out.
- 195795 start: log shows A100-SXM4-80GB on homer-010, `query_dependent=1`, `limit=300`, 0 `Error 802`.
- md5 at launch (= the control finetunes', G0's, the smokes', 195763's): eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py
  dfe32aa0, judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001,
  eval_q.sbatch 6f581582 (= `git show HEAD:` md5); git dad4c00; `git status --short pisco/ eval_mm_4b.sh scripts/`
  clean after the launches (this wake wrote no code).

## Blockers / needs the owner
(none for this campaign; gate 2 waits on longread's control files, hand-off 183140, which waits on the owner's answer to
the first question in campaign_longread/BLOCKED.md)
