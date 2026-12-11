# BLOCKED — campaign firstshot

## May this campaign regenerate the three recorded "no-compression" baseline files?

**In plain words:** to compare the new model against today's model fairly I wanted to re-run the
no-compression reference read with today's code, but the shared eval script can only write that result on
top of three reference files already on disk. Since I wrote this question the picture changed: today's code
now provably reproduces the old reads answer for answer, so regenerating may be unnecessary. **Nothing is
waiting on your answer** — I can settle it myself with a cheap probe (option D below) and will run it at
the next wake unless you say otherwise.

**What.** The campaign law (gate 2, "same code on both sides") requires this campaign to re-read, with
today's code, the two control models AND the uncompressed decoder — the model that reads the pages with no
compression at all, our ceiling — on every deciding set. The control re-reads are done or running inside
this campaign's own folder. The uncompressed read cannot go there: the shared eval script `eval_mm_4b.sh`
hard-codes its output folder for that mode (`expQ/base_qwen35_4b/eval/`, line 31) and the file name carries
no job id, so re-running it on the document, photo and text sets would overwrite three recorded files, each
cited by campaign longread and by `docs/firstshot_dataset.md`. The campaign law forbids me to overwrite
recorded results, and I may not edit the shared eval script while campaigns are running.

**New evidence (2026-12-12, jobs 196714 / 196715).** The two control models were re-read with today's code
on the house document set. They reproduced the recorded reads **exactly: 1,500 / 1,500 identical answers at
both seeds**, judge accuracy .6500 vs .6500 and .6460 vs .6460. The 2026-12-11 merge is therefore inert on
the compressed read path. The uncompressed path (`--mode base`) shares the same page-chunking code but has
not itself been checked, so this is strong evidence, not proof.

**Cost, corrected.** The earlier "≈ 2 GPU-h" was a guess. The recorded read of all three house sets with the
uncompressed decoder (job 195855) took **58 minutes**, so regenerating all three costs **≈ 1 GPU-h**, not 2.

**Options.**
- **A — keep a copy, then regenerate.** Copy the three recorded files byte-for-byte into
  `expQ/firstshot/baseline_kept/` (this campaign's own folder, where I may write), then run the three
  uncompressed reads with today's code. ≈ 1 GPU-h. Fully reversible: copying the kept files back restores
  the old state exactly.
- **B — do not regenerate.** Keep the recorded numbers (.824 documents, .707 photos, .807 text) and state in
  the results document that the ceiling was read with pre-merge code. 0 GPU-h.
- **C — ask the pisco chat for an output-path option** in the shared eval script. Clean, but it edits a file
  you froze while campaigns have cells running, and it blocks this campaign until it lands.
- **D — prove it instead, overwriting nothing (new, needs no permission).** `eval_mm_4b.sh` gives a run with
  a row limit its **own** file name (`…_lim100.json`, line 72), so an uncompressed read of the first 100
  document questions writes a new file and touches nothing recorded. If its 100 answers match the recorded
  file's first 100, the recorded ceiling is valid under today's code and A becomes pointless; if they
  differ, that is itself the finding and A is clearly right. ≈ 0.2 GPU-h.

**Recommendation: D first, then A only if D shows a difference.** D needs no permission, weakens no gate,
judge or guard, and cannot damage anything, so I will run it at the next wake and report the result here.
Say "no, just regenerate" and I do A instead (≈ 1 GPU-h); say "no, leave it" and I do B and label the
ceiling as pre-merge in the results document.

**Not blocked by this:** the three sets nobody has ever read with the uncompressed decoder (held-out
documents, held-out charts, HotpotQA) create new files and need no permission; the control reads of those
three sets are running now (jobs 196756 / 196757).
