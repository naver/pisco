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
  Both: every row judged, 0 unparseable, 0 `exceeds`, 0 answers at the 512 cap (tokenizer count, 195796), 324,319 slots
  = 649 per question. Verdicts closed (health OK). Read only against arm Q's twin of the same seed; decides nothing alone.
- provisional (preview, decides nothing): arm Q seed 42 after 6,400 rows (0.23 epoch), first 300 questions of each
  set (source-sorted: documents = slidevqa 200 + infovqa 100; text = BioASQ 250 + DROP 50), the SAME checkpoint read
  with vs without the question, paired: documents .670 vs .617 = +5.3 pt [+1.3, +9.7], McNemar 29 / 13, p .020, slots
  121,565 / 118,147 (+2.9%); text .847 vs .817 = +3.0 pt [−0.3, +6.3], 18 / 9, p .12, slots +5.8% (DROP 50 rows +14 pt,
  BioASQ +0.8). Photos .583 (vizwiz only) and mixed .603 (no mpdocvqa) were read with the question only. Health: 6 / 6
  sets rc 0, 300 rows, judge on every row, 0 unparseable, 0 `exceeds`, answers at the cap ≤ 1 / 300 (195796).
  Job 195795, verdict closed. Says the compressor is learning to use the question; says nothing about arm Q vs control.

**Open, and running**
- Arm Q finetunes on homer-018 since 03:48, 437 steps = 28,000 rows (1 epoch) each: at 07:45 both at step 157 =
  10,048 rows (0.36 epoch), 89.4 / 88.2 s per step → end ≈ 14:45 (wall limit 13:40 h = 17:28). No NaN.
  provisional (training signal, decides nothing): answer loss mean of logged steps 10-150 (9,600 rows) .417 vs the
  control's .441 (s42, 194989) and .429 vs .450 (s43, 195192), same rows; held-out loss at step 100 .345 vs .365 (s42)
  and .327 vs .415 (s43). Probes recorded at 9,600 rows.
- Step-100 copies (model files only) at `expQ/qcomp/ft_qd_s4{2,3}_step100/checkpoint-100` + `training_config.yaml`.
- Gate 2 reads of arm Q: 195793 (s42, afterok 195782) and 195794 (s43, afterok 195783), PENDING on their finetune;
  6 reads each (documents / photos / text / mixed with the question, documents / text without), ≈ 3.8 h → files ≈ 18:40.
- Their health cells: 195797 (s42 eval dir, afterok 195793) and 195798 (s43, afterok 195794): rows, judged,
  unparseable, answers at the 512 cap by tokenizer count, slot totals per file → `expQ/qcomp/health_<jid>.json`.
- The control's cap-512 reads on documents / photos / text (and the uncompressed decoder) are campaign longread's arm
  C. Nothing queued: longread asks its owner for a 4th launch (campaign_longread/BLOCKED.md, first question; no REQUEST
  there at 07:50). Hand-off 183140 is open and claimed by longread. Gate 2 (the decision) cannot be read without them;
  this campaign never launches a twin (law). Readable without them: the mixed guard and arm Q's with-vs-without reads.
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 07:43-07:55)
- Woken because the preview 195795 ended. Verifier (VERIFY.md): every claim provisional and matching its source; nothing
  marked unsupported. CODEREVIEW: none for the last wake (it wrote no code).
- Preview 195795: health read from its log (6 × rc 0, HEALTH line 0 `exceeds`), result files (n 300, judged 300,
  unparseable 0, `query_dependent` as launched, PX 1,003,520) and `sacct` (COMPLETED 0:0 45:22 homer-010, MaxRSS
  6.1 GiB); `scripts/paired_judge.py --boot 10000` on documents and text, QD=1 vs QD=0; probe + verdict closed.
- Wrote `scripts/qcomp/health_q.sbatch` (md5 364c9747, 23 lines, `bash -n` OK; freely patchable path): runs
  `scripts/longdoc/cell_health.py` (md5 981c0764, unedited) on every JSON of the given eval dirs. Uncommitted at launch
  (the tick commits it).
- Launched 3 (cap 3): 195796 (wrapper smoke on the preview + mixed-control files: COMPLETED 0:0 in 2 s, homer-020,
  verdict closed), 195797 / 195798 (chained after the gate-2 reads). Flags: `-p gpu-be --gres=gpu:0 -c 1 --mem 4G
  --time 0:15:00 --exclude 'homer-[005-009]'`; `--time` has no earlier measure (now 2 s for 8 files).
- `docs/query_compression.md`: status table, training table (steps 10-150), new section "Step-100 preview".
  `expmon display --exp qcomp` refreshed (16 table rows; its "0 rows" message is the known display bug).
- known_issues: 1 row (answer-cap share needs the tokenizer → health_q.sbatch). Gripe (gap): no expmon readout of an
  eval cell's health.

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, verdict closed |
| 195755 | Q gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows (20 steps) | — | PASS, verdict closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | verdict closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | — | .664, verdict closed |
| 195764 | mixed guard, control s43 | CANCELLED (killed) | 56:35 | 0 | — | node fault homer-012, verdict closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | — | PASS, verdict closed |
| 195782 | Q finetune s42 | RUNNING | since 03:48 | 10,048 / 28,000 rows at 07:45 | ≈ 14:45 | homer-018, --time 13:40:00 |
| 195783 | Q finetune s43 | RUNNING | since 03:48 | 10,048 / 28,000 rows at 07:45 | ≈ 14:45 | homer-018, --time 13:40:00 |
| 195784 | mixed guard, control s43 (relaunch 1 of 2) | COMPLETED 0:0 | 16:14 | 500 questions | — | .646, verdict closed |
| 195793 | Q gate-2 reads s42 (6 sets) | PENDING afterok 195782 | — | 1,500 × 5 + 500 | ≈ 18:40 | --time 11:30:00 |
| 195794 | Q gate-2 reads s43 (6 sets) | PENDING afterok 195783 | — | 1,500 × 5 + 500 | ≈ 18:40 | --time 11:30:00 |
| 195795 | Q step-100 preview s42 (6 sets × 300) | COMPLETED 0:0 | 45:22 | 300 per set | — | verdict closed |
| 195796 | health wrapper smoke (preview + mixed controls) | COMPLETED 0:0 | 0:02 | 8 files | — | PASS, verdict closed |
| 195797 | health of gate-2 reads s42 | PENDING afterok 195793 | — | 6 files | ≈ 18:40 | CPU |
| 195798 | health of gate-2 reads s43 | PENDING afterok 195794 | — | 6 files | ≈ 18:40 | CPU |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 shake-out | PASS (195754) | — |
| X cost | done (195756) | report beside every score |
| C control | trained; cap-512 house reads = longread's arm C, NOT queued (longread waits on its owner; hand-off 183140) | read `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520[_cml4096]_mnt512_<set>.json` when they exist; never a twin |
| Q gate 1 | PASS (195755, 195765) | — |
| Q preview | done (195795): documents +5.3 pt with vs without the question, inside the model | — |
| Q gate 2 | finetunes 195782 / 195783 running; reads 195793 / 195794 and health 195797 / 195798 chained | `wake-when job:195797,195798`. Then: finetune health (437 / 437 steps, no NaN, last-10 loss vs .392 / .400); read health from `expQ/qcomp/health_195797.json` / `_195798.json` (1,500 rows, judged, 0 unparseable, at the cap < 5%) + HEALTH line of the eval_q log (0 `exceeds`) + `query_dependent` flag per file; mixed guard vs 195763 / 195784 beside the total-slot growth; QD=1 vs QD=0 within arm Q on documents and text; documents / photos / text vs control only if longread's files exist. If a read fails, its health cell never runs (afterok): `expmon kill` it, relaunch the read set |
| Q mixed guard | control s42 .664, s43 .646 done | arm Q side is set 4 of 195793 / 195794; read beside the slot growth of the two files (total slots, QD / control − 1) |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- 195795: `expQ/qcomp/eval_q_195795.out`: 6 × `=== eval_q set N rc=0`, HEALTH `exceeds` count 0, 0 `Error 802`,
  `query_dependent=1` on sets 1-4, 0 on 5-6; files `expQ/qcomp/ft_qd_s42_step100/eval/*_lim300.json` (6), each n 300,
  judged 300, unparseable 0; `sacct` COMPLETED 0:0 45:22 homer-010, MaxRSS 6,378,992 K.
- 195796: `expQ/qcomp/health_195796.out` / `.json`: 8 files, at the cap 1 / 300 (mixed, QD), 1 / 300 (photos), 0 on the
  rest; mixed controls 0 / 500. COMPLETED 0:0 in 2 s.
- 195782 / 195783 logs (07:45): step 157 / 437, 89.43 / 88.21 s per step, `grep -ci nan` 0 each; losses at logged steps
  120-150: s42 .353 .405 .359 .325 .335, s43 .406 .397 .395 .404 .378; control s42 .394 .432 .430 .373 .405, control s43
  .433 .445 .405 .421 .406.
- md5 (unchanged since the launches of 195793-195795): eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, eval_q.sbatch
  6f581582; git 93f22ce. `git status --short pisco/ eval_mm_4b.sh scripts/` after the last write: only
  `?? scripts/qcomp/health_q.sbatch` (this wake's new wrapper) and ` M docs/query_compression.md`.

## Blockers / needs the owner
(none for this campaign; gate 2 waits on longread's control files, hand-off 183140, which waits on the owner's answer to
the first question in campaign_longread/BLOCKED.md)
