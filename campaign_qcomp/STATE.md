# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Settled**
- provisional: Feasibility gate G0 PASS: documents slots per page without / with the question 120.0 / 122.3 = +1.7%
  median (80 pages, bar 5%); eval set 108.5 / 110.7 = +1.9% (80); counter check question ×20 = +25.6% (bar 20%); all
  19,532 image slots inside their grid; 4.0% of text slots (47 / 1,177) on the prefix. Photos +5.3% median, text +4.6%
  (20 rows each, reported only). Job 195754, verdict closed (PASS).
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100: documents 426 / 429 ms (4 pages), photos 100 / 100, text 74 / 74 (no spread measured). With a
  stored index the query-time cost is 0; with the question it is the full time and the index is not reusable. Job 195756.
- provisional: Gate 1 (plumbing only): 20-step smoke (1,280 rows) config check 0 unexpected, collator line once, no
  NaN; loss .518 / .487 vs control smoke .515 / .519 (step 10 is .003 above; 2 logged points: the code runs, nothing
  more) (job 195755); read smoke 6 / 6 sets (job 195765). Both closed.
- provisional: arm Q finetunes healthy: 437 / 437 steps = 28,000 rows (1 epoch) each, COMPLETED 0:0 (10:54 / 10:55 h,
  homer-018), no NaN, config check 0 unexpected; last-10 training loss .310 (s42) / .353 (s43) vs the control's .392 /
  .400; final held-out loss .252 / .348 vs .369 / .338. Jobs 195782 / 195783, verdicts closed.
- provisional: arm Q reads healthy (jobs 195793 / 195794, COMPLETED 0:0 ≈ 2:00 h, homer-010): 6 sets each, n 1,500
  (mixed 500), judge on every row, 0 unparseable, 0 `exceeds`, 0 `Error 802`, answers at the 512 cap 0 (s42) and ≤ 2 /
  1,500 (s43 photos), `query_dependent` as launched (health 195797 / 195798). Verdicts closed.
- provisional: the SAME arm-Q model with vs without the question (cap 512, paired, n 1,500): documents .770 vs .619 =
  +15.1 pt [+12.9, +17.3] (272 / 46) at s42, .702 vs .623 = +7.9 pt [+5.9, +9.8] (173 / 55) at s43; text +6.3 pt
  [+4.4, +8.3] / +3.4 [+1.4, +5.3]. Slots +2.5% documents, +3.9% text. The gain needs the question at compression time.
  Jobs 195793 / 195794 (CIs in their grid probes).
- provisional: mixed guard (image + transcription set, both sides cap 512, n 500 paired): arm Q vs control +8.0 pt
  [+4.4, +11.6] p < .001 (.744 vs .664, s42), +4.0 pt [−0.2, +8.0] p .07 (.686 vs .646, s43); slots +3.3% (< 5%):
  guard held at both seeds. Jobs 195793 / 195794 vs 195763 / 195784.
- provisional: seed dependence: arm Q with the question s42 − s43 = +6.8 pt on documents (.770 − .702); without the
  question −0.4 pt (.619 − .623); the control's seed gap +0.3 pt is at the OLD cap 32 (195809). The direction
  replicates, the size does not.

**Open, and running**
- Nothing of this campaign runs. Gate 2 (the decision) waits only on the control's cap-512 reads + the uncompressed
  decoder's (campaign longread's arm C; hand-off 183140). **The owner said yes (2026-12-10 17:11 / 17:12) to longread's
  4th launch AND to qcomp waiting for it (option A)**; longread's next wake launches the three cells.
- provisional, decides nothing (the law pairs at cap 512): arm Q (cap 512) vs the control's recorded cap-32 files
  (re-derived this wake by `scripts/qcomp/gate2_read.py --cap 32`): documents +12.1 pt [+9.9, +14.3] (s42), +5.7
  [+3.6, +7.7] (s43); uncompressed − control +16.0 / +16.3 (known positive recovered at cap 32); worst case of the cap
  change (job 195809) +10.8 / +4.5. Text +5.1 / +2.7 (worst +2.2 / +0.1). Photos +3.4 / +2.8, worst −3.9 / −4.4, and a
  photo gain never counts here (slots +5.8% > 5%): the photo guard needs the real read.
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 17:13-17:30)
- Woken by REQUEST + GATE (owner) and the escalation check. REQUEST 17:12 executed: owner answer "yes to all!!" =
  option A (wait for longread's cap-512 control reads). Recorded (ledger note), REQUEST deleted, the answered question
  removed: BLOCKED.md deleted (it held only that question). The escalation check's advice (hand off to longread) is
  already in place: hand-off 183140, note added this wake asking longread to close it only once all 9 house files are
  judged (6 control + 3 uncompressed), not at launch.
- VERIFY.md: 0 unsupported; its caveats folded in (control seed gap is at cap 32; gate-1 loss .003 above at step 10).
  CODEREVIEW (suggestion): already fixed last wake (`health_q.sbatch` skips `health_*`).
- New readout `scripts/qcomp/gate2_read.py` (md5 c117a7f3, 120 lines, stdlib, imports `scripts/paired_judge.py`
  unedited; freely patchable path): pairs arm Q with the control and the uncompressed decoder per question, both seeds,
  three sets; prints the deliverable's columns (diff with CI, McNemar, seed floor, uncompressed − control, slot growth,
  per source) and the gate verdict as the law writes it (PASS / PROMISING / FAIL / NO-DECISION / INCOMPLETE); flags a
  file whose judge has not finished. Smoke on the control's cap-32 files reproduces last wake's numbers exactly; on the
  real cap-512 paths it prints INCOMPLETE (6 control files missing). Ran on the login node (stdlib, small JSON, 10 s:
  hard rule 11 allows it).
- `docs/query_compression.md` status rows updated (control coming, readout ready).
- Launched 0. Gripe (gap): wake-when cannot wait on "all of these files exist".

## Owned jobs (jobid | arm | state | elapsed | rows | eta | note)
| 195754 | G0 feasibility | COMPLETED 0:0 | 4:44 | 20 rows × 4 sets | — | PASS, closed |
| 195755 | Q gate-1 training smoke s42 | COMPLETED 0:0 | 35:03 | 1,280 rows | — | PASS, closed |
| 195756 | X cost | COMPLETED 0:0 | 7:42 | 30 questions × 3 sets | — | closed |
| 195763 | mixed guard, control s42 | COMPLETED 0:0 | 15:32 | 500 questions | — | .664, closed |
| 195764 | mixed guard, control s43 | CANCELLED (killed) | 56:35 | 0 | — | node fault homer-012, closed |
| 195765 | eval launcher smoke | COMPLETED 0:0 | 19:17 | 6 sets × 20 rows | — | PASS, closed |
| 195782 | Q finetune s42 | COMPLETED 0:0 | 10:54:32 | 28,000 rows (1 epoch) | — | health OK, closed |
| 195783 | Q finetune s43 | COMPLETED 0:0 | 10:55:10 | 28,000 rows (1 epoch) | — | health OK, closed |
| 195784 | mixed guard, control s43 (relaunch 1 of 2) | COMPLETED 0:0 | 16:14 | 500 questions | — | .646, closed |
| 195793 | Q reads s42 (6 sets) | COMPLETED 0:0 | 1:59:24 | 1,500 × 5 + 500 | — | health OK, closed |
| 195794 | Q reads s43 (6 sets) | COMPLETED 0:0 | 1:58:55 | 1,500 × 5 + 500 | — | health OK, closed |
| 195795 | Q step-100 preview s42 | COMPLETED 0:0 | 45:22 | 300 per set | — | closed |
| 195796 | health wrapper smoke | COMPLETED 0:0 | 0:02 | 8 files | — | PASS, closed |
| 195797 | health of reads s42 | COMPLETED 0:0 | 0:02 | 6 files | — | PASS, closed |
| 195798 | health of reads s43 | COMPLETED 0:0 | 0:02 | 6 files | — | PASS, closed |
| 195809 | cap-32 count (control cap-32 + arm Q files) | COMPLETED 0:0 | 0:03 | 18 files | — | closed |

## Adopted jobs
(none)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0, X, gate 1 | done | — |
| C control | trained; cap-512 house reads = longread's arm C, owner-approved 4th launch, not yet queued at 17:30 | when the 6 files `expQ/longread/ctl_P_s4{2,3}/eval/mm_docqa_pisco_px1003520{,_cml4096}_mnt512_{set}.json` + 3 `expQ/base_qwen35_4b/eval/mm_docqa_base_px1003520{,_cml4096}_mnt512_{set}.json` are judged: health (`scripts/qcomp/health_q.sbatch`, CAP 512, CPU job) on the control dirs, then gate 2 |
| Q gate 2 | arm Q side complete (12 files, healthy) | `python3 scripts/qcomp/gate2_read.py --json expQ/qcomp/gate2.json`: documents bar +3 pt, CI > 0, above the seed floor at both seeds; guards; known positive ≥ +10 pt. Then verdict, deliverable rewrite, one note; if PASS: hand-off to the pisco chats + ONE owner question (opt-in, cost line), then the owner checkpoint before arm Z |
| Z stage 2 with questions | not started | owner checkpoint first |

## Health evidence this wake
- No job ran. Readout smoke: `python3 -I scripts/qcomp/gate2_read.py --cap 32 --ctl_fmt 'expQ/rebuild/ft_P_s{seed}/eval'
  --boot 10000` → documents +12.1 [+9.9, +14.3] (242 / 60) / +5.7 [+3.6, +7.7] (169 / 84), uncompressed .809 (+16.0 /
  +16.3), photos +3.4 / +2.8 (slots +5.8%: "not a result"), text +5.1 / +2.7; the base photos cap-32 file does not exist.
- md5: gate2_read.py c117a7f3; the other scripts as last wake (eval_mm_4b.sh 3bc52a92, eval_mm_docqa.py dfe32aa0,
  judge_mm_docqa.py 02bc8748, paired_judge.py a3cc13b2, model.py 2a1cc007, mm_collator.py 12d80001, health_q.sbatch
  e12e9adf). git d281947.

## Blockers / needs the owner
- None. The owner's answer arrived this wake; the wait is on campaign longread (hand-off 183140).
