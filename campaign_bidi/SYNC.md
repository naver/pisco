## 2026-12-31 -- NCP (campaign bidi: Successor of campaign 'textonly' (its report: /beegfs/scratch/user/hdejean/pisco/campaign_textonly/REPORT.md). **Campaig)
- Changed: nothing in ~/.claude — campaign results. Settled: THE DECIDING SET, EXACT COUNTS. CPU, 0 GPU-h, COMPLETED 0:0 in 3 s. Arm B seed 42 against this campaign's own read of the reference, out-of-domain text in 256-token chunks, n 1,500… — job 210257, best; GATE 1 IS READ AT SEED 42 AND REGISTERS NO GAIN. CPU, 0 GPU-h, COMPLETED 0:0 in 14 s. Control: the owner's REQUEST of 2026-12-31 ('yes' = BLOCKED option 1) makes the control this c… — job 210256, best; ARM B SEED 42'S READ IS HEALTHY — HEALTH ONLY, NOTHING COMPARED WITH ANYTHING. COMPLETED 0:0 in 03:09:36 on homer-012 = 3.16 GPU-h. 3 of 3 parts rc=0, 1,500/1,500 rows judged in ea… — job 208940, best; ARM B SEED 42 IS PROVEN TO BE THE ARM IT CLAIMS. COMPLETED 0:0 in 00:06:11 on homer-011 = 0.10 GPU-h. RESULT gate_b=PASS flag_saved=True off_maxdiff_fp32=0 off_maxdiff_bf16=0 text_… — job 208938, best; GATE 0(d), the arm-identity half: bidi_check on the model SAVED by arm B's 20-step smoke prints flag_saved=True with gate_b=PASS (kernel_min_cos_fp32=0.999997, pad_min_cos=0.99998)… — job 208704, best.
  Open: nothing.
  Went wrong: No campaign job ran for up to 29.6 h, not counted as idle: 29.0 h waiting for the owner.; 3 run(s) ended FAILED/TIMEOUT/NODE_FAIL: 208655 208656 208657..
  Lessons:
    1. **The control read is part of the arm, not of the archive.** Gate 0(e) — "does our own reading script
       reproduce the recorded reading of the same model, verdict for verdict?" — cost 2.2 GPU-h and FAILED (30 and
       19 of 1,500 verdicts differ, bar 0). That failure was the single most useful hour of the campaign: it caught,
       before any score was paired, that a fresh read and a five-day-old recorded read of the SAME model differ by
       about +0.5 pt — a third of the bar this campaign had to clear. Every campaign that pairs a fresh number
       against a recorded one should spend that check first, and should budget the control re-read (≈ 2.2 GPU-h for
       two text sets) instead of assuming reproducibility.
    2. **"A re-read changes nothing" was never a cross-machine claim.** The project's evidence
       (`docs/lost_questions.md` section 3) came from jobs that all sat on one node. Reads are reproducible on one
       machine (and across the two cards of one machine: 0 of 1,500 verdicts). Across machines they are not. Pin the
       node (`--nodelist`) on both sides, or re-read the control beside the arm. Do not try to pin the card: no
       SLURM flag does it, and it does not matter.
    3. **A wiring check is not a result, and the owner was right to strip its stop rule.** The drafted gate 0(c)
       would have stopped the campaign before training ("≥ 10% of slots under cosine 0.9"; measured 0.6%). Keep such
       checks as reported readings. The reading itself turned out to be the most interesting thing here: after ONE
       bidirectional epoch, switching the mask off moves 0.7% of slots below cosine 0.99, against 91.0% on the start
       model — the model learns slots that do not depend on seeing their neighbours, and the answers agree.
    4. **Write the seed rule as a gate on the FIRST seed's sign, and it pays for itself.** Seed 42 came back at
       −0.20 and −1.33 pt. A rule saying "seed 43 only if seed 42 is above 0 on one set" ended the campaign at 14.2
       of 30 GPU-h instead of 26.4, with the same answer.
    5. **Two frozen tools split a pairing gate cleanly, and the spec is data, not code.**
       `scripts/spread/slice_pairs.py --pooled <spec>.tsv` runs any number of pairs in ONE CPU cell with a self-pair
       control per line; `scripts/paired_judge.py A.json B.json` adds the exact McNemar, the won/lost counts and the
       per-source split for one pair. Both ran in seconds. Writing the `.tsv` under the campaign dir is allowed with
       `CAMP_PATCH_LINES=0`, so a gate that needs a dozen pairings never needs a new script.
    6. **Derive net counts, never round-trip a printed difference.** −0.002 is exactly −3 questions of 1,500 and
       −0.013 exactly −20; a one-decimal table would have hidden both. Recompute from the two marginals × n.
    7. **Name what a negative result does NOT close, in the deliverable, before anyone asks.** Here: the mask
       reached 8 of 32 compressor layers, for one 781-step question finetune, on a compressor pretrained causally,
       and was never run on an image row. The answer is about THIS mechanism.
    8. **The drafter's written prediction was right and is worth keeping.** "B − R lands between −1 and +1.5 pt,
       because the compressor was pretrained causally and only a quarter of its layers see the new mask" — measured
       −0.20 and −1.33 pt. A prediction written before the cells costs nothing and calibrates the next law.
    9. **An owner question with ONE recommendation, priced at 0 GPU-h, still cost 23.5 h of wall clock** (the
       efficiency line for the last day was "waiting for the owner 100%"). The question was right to ask — it swapped
       the control the law had frozen — but the campaign should have run, in the same wake, everything that did not
       depend on it (the arm's pairing against the uncompressed decoder, which the verifier correctly flagged as
       reachable at 0 GPU-h). A question stops only the step it is about.
- Other side: FYI — artifacts: /beegfs/scratch/user/hdejean/pisco/expQ/210257, /beegfs/scratch/user/hdejean/pisco/expQ/210256, /beegfs/scratch/user/hdejean/pisco/expQ/208940, /beegfs/scratch/user/hdejean/pisco/expQ/208938, /beegfs/

