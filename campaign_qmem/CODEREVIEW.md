# CODE REVIEW — campaign qmem — 2026-12-15_1902   (written by the tick from a READ-ONLY code review on claude-sonnet-5-5; the wake may not edit this file)

Files reviewed (2): scripts/qmem/identity2.sbatch, scripts/qmem/q2_read.py

The change adds an identity-check launcher (five 100-row reads of today's code against pre-merge result files) and a read-out script for the rate-2 arms. Both look safe to run: the output names the launcher expects match what eval_mm_4b.sh writes, and q2_read.py parses the paired_judge.py table correctly. Two suggestions remain: the identity verdict ignores `<MEM>` counts, and the launcher can exit 0 when a read produced no file.

2 finding(s): 0 critical · 2 suggestion(s)

| severity | file:line | problem | fix |
|---|---|---|---|
| suggestion | scripts/qmem/identity2.sbatch:55 | If an eval exits 0 but leaves no output file, `r` stays 0 and the identity step is skipped. No failure is recorded, so the job exits 0 with `identity_pass` below the number of reads. A caller that checks only the exit code would count that as a pass. | Set `r=1` (or RC) when `r -eq 0` and `$NEW` is missing. |
| suggestion | scripts/qmem/identity2.sbatch:22 | The header says a read passes on 100/100 identical predictions and `<MEM>` counts. `identity_read.py` computes `ok = not diff`, which looks at predictions only, so a `mems_used` or prompt-token mismatch still gives PASS. That is the code change the identity check is meant to catch, for example extra question slots on a QC=0 read. | Make `ok` also require `not mems` (and optionally `not toks`), or correct the header to say predictions only. |
