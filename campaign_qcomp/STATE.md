# STATE — campaign qcomp   (rewritten WHOLESALE by every LLM wake; never append)

## TL;DR — where this leaves the question (readable as an email)
**Owner direction (REQUEST 2026-12-10 17:24):** the owner wants document compression independent of the question;
question-aware compression is not the direction. Launch nothing more. Read gate 2 once, no GPU, from campaign
longread's cap-512 reference files; write the final table as "the gap question-free slots leave"; then report, retro,
standby. If the files never come: close with the worst-case bound (job 195809).
**New this wake:** only the documents set of longread's reference evals can be compared with arm Q under the law's
same-code-version rule; the photo and text guard sets ran on edited eval scripts, so they are shown, labelled, and
decide nothing (details under Open).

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
  .400; final held-out loss .252 / .348 vs .369 / .338 (s43 held-out is worse than the control's). Jobs 195782 /
  195783, verdicts closed. Health only.
- provisional: arm Q reads healthy (jobs 195793 / 195794, COMPLETED 0:0 ≈ 2:00 h, homer-010): 6 sets each, n 1,500
  (mixed 500), judge on every row, 0 unparseable, 0 `exceeds`, 0 `Error 802`, answers at the 512 cap 0 (s42) and ≤ 2 /
  1,500 (s43 photos), `query_dependent` as launched (health 195797 / 195798). Verdicts closed.
- provisional: the SAME arm-Q model with vs without the question (cap 512, paired, n 1,500): documents .770 vs .619 =
  +15.1 pt [+12.9, +17.3] (272 / 46) at s42, .702 vs .623 = +7.9 pt [+5.9, +9.8] (173 / 55) at s43; text +6.3 pt
  [+4.4, +8.3] / +3.4 [+1.4, +5.3]. Slots +2.5% documents, +3.9% text. The gain needs the question at compression time.
  Jobs 195793 / 195794 (CIs in their grid probes).
- provisional: mixed guard (image + transcription set, both sides cap 512, n 500 paired): arm Q vs control +8.0 pt
  [+4.4, +11.6] p < .001 (.744 vs .664, s42), +4.0 pt [−0.2, +8.0] p .07 (.686 vs .646, s43); slots +3.3% (< 5%):
  guard held at both seeds. Jobs 195793 / 195794 vs 195763 / 195784 (all before the 17:28 edit).
- provisional: seed dependence: arm Q with the question s42 − s43 = +6.8 pt on documents (.770 − .702); without the
  question −0.4 pt (.619 − .623). The control's own documents seed gap at the OLD cap 32: +0.33 pt paired (.6487 −
  .6453, n 1,500, from expQ/rebuild/ft_P_s4{2,3}/eval). The direction replicates, the size does not.

**Open, and running**
- Gate 2 (the decision) waits on longread's 9 cap-512 reference files and its health job 195859 (afterany 195855).
  At 18:20: all three cells (195853 control s42, 195854 control s43, 195855 uncompressed) have documents and photos
  written and judged; the uncompressed text file is written and being judged; the controls' text sets stood at 630 / 540
  of 1,500.
- Which reference sets pair with arm Q (law: same md5s of the listed files, per set): the compress_query edit (commit
  251acd8, off by default) landed on disk 17:28:24-17:29:05; the cells started 17:24:32-38 (sacct). Documents (set 1)
  printed eval_mm_4b.sh 3bc52a92 / eval_mm_docqa.py dfe32aa0 / judge 02bc8748 / model.py 2a1cc007 = arm Q's
  (eval_seq_1958{53,54,55}.out:4) → pairs; mm_collator.py is not printed by the cell: 12d80001 recorded by longread at
  17:24, the edit's first test was submitted 17:30:02 (195860), the edited files' last writes are 41 s apart → set 1
  loaded the old collator (inferred, not printed). Photos and text (sets 2-3) printed 09ae66f9 / ef3c2b35
  (eval_seq_195853.out:1726,3449; 195854:1726,3449; 195855:1711,3419) → do NOT pair under the law. The known-positive
  control (uncompressed − control on documents) is on set 1 → readable.
- Read command (stdlib, seconds): `python3 -I scripts/qcomp/gate2_read.py --unpaired photos,text --json
  expQ/qcomp/gate2.json`. It prints every row; photos / text rows are labelled "NOT PAIRED: md5 differs" and are
  left out of the verdict, which then reads e.g. "PASS on documents (guards unread …)".
- provisional, decides nothing (the law pairs at cap 512): arm Q (cap 512) vs the control's recorded cap-32 files:
  documents +12.1 pt [+9.9, +14.3] (s42), +5.7 [+3.6, +7.7] (s43); uncompressed − control +16.0 / +16.3; worst case of
  the cap change (job 195809) +10.8 / +4.5. Text +5.1 / +2.7 (worst +2.2 / +0.1). Photos +3.4 / +2.8, worst −3.9 /
  −4.4; a photo gain never counts here (slots +5.8% > 5%).
- Answer cap for every eval: 512 tokens (`MNT=512`, campaign_longread/CAMPAIGN.md:11).

## Done this wake (2026-12-10 18:13-18:25)
- Woken by the verifier's ALERT (17:43 pass: 1 unsupported claim, "gate 2 waits only on the 9 files"). Diagnosed: the
  compress_query edit changed eval_mm_4b.sh, scripts/eval_mm_docqa.py, pisco/mm_collator.py under longread's running
  evals (evidence in Open). Diff read: with the option off, the eval and the collator take the old path (only new
  arguments, default False; the code chat's tests 195861 67/67 incl. "off = old batch tensor for tensor").
- known_issues.md row 1 (written by the pisco chat with that edit, committed 089084c) said cells across the edit pair.
  The law's same-md5 line says no; a wake cannot relax it → strict reading for the verdict, both shown in the report.
  Row amended to say so; CAMPAIGN.md "Every intent note" tightened (md5s count per set; this case applied).
- `scripts/qcomp/gate2_read.py` c117a7f3 → 3c625811 (12 lines: `--unpaired photos,text`; default unchanged). Smoke on
  the recorded cap-32 files (`--cap 32 --ctl_fmt expQ/rebuild/ft_P_s{seed}/eval --boot 2000`, with and without the
  flag): documents +12.1 [+10.0, +14.3] / +5.7 [+3.6, +7.8], uncompressed +16.0 / +16.3 = the earlier read; with the
  flag the guards are labelled and the verdict reads "PASS on documents (guards unread: photos, text md5 differs)".
- Gripe +1 on 14c8ce42 (pinned shared-file hashes): a chat edited files of the pairing list under running cells.
  News nc3f9c3 to the sibling loops: which longread sets ran on which code.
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
| C control | longread's cap-512 reads running (195853 / 195854 / 195855), health 195859 queued | when 195859 ends (or hand-off 183140 closes): `expQ/longread/health_195859.{out,json}` for the 9 files: 1,500 rows, all judged, 0 unparseable, < 5% at the cap; grep each eval log for `exceeds` |
| Q gate 2 | arm Q side complete (12 files, healthy) | `python3 -I scripts/qcomp/gate2_read.py --unpaired photos,text --json expQ/qcomp/gate2.json`. Then `expmon verdict` on 195793 / 195794, `expmon probe`, one note; rewrite `docs/query_compression.md` wholesale (cap-512 table framed as "the gap question-free slots leave": control = question-free slots, arm Q = with the question, uncompressed = the ceiling; photo / text rows labelled "not paired: the reference ran on edited eval code" with the reason; cap-32 table → one "superseded" line); `expmon display --exp qcomp`; `expmon handoff tell` the documents number (qmem depends on it); then close-out: `expmon campaign report`, retro + Lessons in RETRO.md (lesson: a shared eval file edited under running reference cells), `expmon gripe -c retro …`, `expmon campaign standby`, NEXT `done` |
| fallback | — | if 195859 shows files missing and longread has nothing of arm C queued: close with the worst-case bound (195809: documents +10.8 / +4.5 pt; photos open) via the same close-out |
| Z stage 2 with questions | dropped by the owner 2026-12-10 17:24 | — |

## Health evidence this wake
- No job of this campaign ran. Longread cells (read-only): judge markers `.done/*.195853.judge`, `*.195854.judge` for
  documents + photos, `*.195855.judge` for documents + photos; text: controls at 630 / 540 of 1,500 (18:20).
- md5 now: gate2_read.py 3c625811; paired_judge.py a3cc13b2, judge_mm_docqa.py 02bc8748, model.py 2a1cc007 (unchanged);
  eval_mm_4b.sh 09ae66f9, eval_mm_docqa.py ef3c2b35, mm_collator.py 8ca0cd51 (= 251acd8; arm Q ran on 3bc52a92 /
  dfe32aa0 / 12d80001). git 0ecf4d0.

## Blockers / needs the owner
- None. The wait is on campaign longread (hand-off 183140, its health job 195859).
