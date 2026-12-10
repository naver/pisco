# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Owner direction (REQUEST 2026-12-10 17:24, executed this wake):** the owner wants document compression independent
of the question; question-aware compression is not the direction. Launch nothing more (arm Z dropped). Read gate 2
once, no GPU, from campaign longread's cap-512 control files; write the final table as "the gap question-free slots
leave"; then report, retro, standby. If the files never come: close with the worst-case bound (job 195809).

**Settled**
- provisional: Feasibility gate G0 PASS: documents slots per page without / with the question 120.0 / 122.3 = +1.7%
  median (80 pages, bar 5%); eval set 108.5 / 110.7 = +1.9% (80); counter check question ×20 = +25.6% (bar 20%); all
  19,532 image slots inside their grid; 4.0% of text slots (47 / 1,177) on the prefix. Photos +5.3% median, text +4.6%
  (20 rows each, reported only). Job 195754, verdict closed (PASS).
- provisional: arm X cost (decides nothing): compression time per question without / with the question, 30 questions
  per set, one A100: documents 426 / 429 ms (4 pages), photos 100 / 100, text 74 / 74 (no spread measured). With a
  stored index the query-time cost is 0; with the question it is the full time and the index is not reusable. Job 195756.
- provisional: Gate 1 (plumbing only): 20-step smoke (1,280 rows) config check 0 unexpected, collator line once, no
  NaN; loss .518 / .487 vs control smoke .515 / .519 (step 10 is .003 above the control: the law's "at or below" holds
  at step 20 only; 2 logged points: the code runs, nothing more) (job 195755); read smoke 6 / 6 sets (job 195765).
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
  question −0.4 pt (.619 − .623). The control's own documents seed gap at the OLD cap 32: +0.33 pt paired (.6487 −
  .6453, n 1,500, recomputed this wake from expQ/rebuild/ft_P_s4{2,3}/eval; .649 / .645 rounded reads as 0.4). The
  direction replicates, the size does not.

**Open, and running**
- Gate 2 (the decision): waits only on campaign longread's 9 cap-512 house files (control s42 / s43 + uncompressed;
  documents, photos, text). Longread's cells run on homer-016 since 17:2x (195853 control s42, 195854 control s43,
  195855 uncompressed); at 17:45 documents stood at 1,200 / 1,180 / 1,400 of 1,500 questions; photos then text follow.
  Longread's health job 195859 (all 9 files: rows, judged, unparseable, answers at the cap) starts when 195855 ends.
- provisional, decides nothing (the law pairs at cap 512): arm Q (cap 512) vs the control's recorded cap-32 files:
  documents +12.1 pt [+9.9, +14.3] (s42), +5.7 [+3.6, +7.7] (s43); uncompressed − control +16.0 / +16.3; worst case of
  the cap change (job 195809) +10.8 / +4.5. Text +5.1 / +2.7 (worst +2.2 / +0.1). Photos +3.4 / +2.8, worst −3.9 /
  −4.4; a photo gain never counts here (slots +5.8% > 5%).
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 17:43-17:50)
- Woken by GATE + REQUEST (owner, 17:24). REQUEST executed: ledger note; law tightened (CAMPAIGN.md Mission: owner
  direction, launch nothing, read gate 2 once, close; arm Z row dropped; owner checkpoint passed; "On acceptance": no
  hand-off, no owner question after a pass); `docs/query_compression.md` status rows updated (owner direction, control
  cells running, arm Z dropped). REQUEST deleted.
- VERIFY.md (0 unsupported): caveats folded in (gate-1 step-10 loss; control seed gap 0.33 paired vs 0.4 rounded).
  CODEREVIEW.md: 0 findings.
- Checked the 3 longread cells' set order from `sacct SubmitLine`: controls run documents, photos, text (CML 4096),
  then two long-document sets qcomp does not need; the uncompressed cell runs only the 3 house sets. Readout paths in
  `scripts/qcomp/gate2_read.py` match the files those cells write.
- Launched 0.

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
(none — 195853 / 195854 / 195855 / 195859 are campaign longread's; read their files, never touch them)

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0, X, gate 1 | done | — |
| C control | cap-512 house reads running under longread (195853 / 195854 / 195855), health 195859 queued | when 195859 ends (or hand-off 183140 closes): read its output `expQ/longread/health_195859.{out,json}` for the 9 files: 1,500 rows, all judged, 0 unparseable, < 5% at the cap. Also grep each eval log for `exceeds` (the law's eval health) |
| Q gate 2 | arm Q side complete (12 files, healthy) | `python3 -I scripts/qcomp/gate2_read.py --json expQ/qcomp/gate2.json` (stdlib, login node OK). Then `expmon verdict` on 195793 / 195794 (gate-2 result), `expmon probe`, ONE note with the headline; rewrite `docs/query_compression.md` wholesale (gate-2 table at cap 512 framed as "the gap question-free slots leave": control = question-free slots, arm Q = with the question, uncompressed = the ceiling; drop the cap-32 table to a one-line "superseded"); `expmon display --exp qcomp`; then close-out: `expmon campaign report`, `expmon campaign retro` + Lessons in RETRO.md, `expmon gripe -c retro …`, `expmon handoff tell` the result, `expmon campaign standby`, NEXT `done` |
| fallback | — | if 195859 shows files missing and longread has nothing of arm C queued: close with the worst-case bound (195809: documents +10.8 / +4.5 pt; photos open) via the same close-out |
| Z stage 2 with questions | dropped by the owner 2026-12-10 17:24 | — |

## Health evidence this wake
- No job of this campaign ran. Longread cells (read-only look): logs `expQ/longread/eval_seq_1958{53,54,55}.out`, set 1
  (documents) at 1,200 / 1,180 / 1,400 of 1,500 at 17:45, md5s in each log = qcomp's (eval_mm_4b.sh 3bc52a92,
  eval_mm_docqa.py dfe32aa0, judge_mm_docqa.py 02bc8748, model.py 2a1cc007) → the two sides pair.
- md5: gate2_read.py c117a7f3; paired_judge.py a3cc13b2, mm_collator.py 12d80001, health_q.sbatch e12e9adf. git 251acd8.

## Blockers / needs the owner
- None. The wait is on campaign longread (hand-off 183140, its health job 195859).
