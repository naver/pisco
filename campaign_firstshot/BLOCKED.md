# BLOCKED — campaign firstshot

## May this campaign regenerate the three recorded "no-compression" baseline files?

**In plain words:** to compare the new model against today's model fairly I must re-run the no-compression
reference read with today's code, but the shared eval script can only write that result to one fixed place —
on top of the three reference files already on disk; I want to keep a copy of them first and then regenerate
them (about 2 GPU-hours, undoable by copying the kept files back). Say yes and every number of the deciding
gate is produced by one version of the code; say no and the reference stays a file written by older code.

**What.** The campaign law (gate 2, "same code on both sides") requires this campaign to re-read, with
today's code, the two control models AND the uncompressed decoder — the model that reads the pages with no
compression at all, our ceiling — on every deciding set. The control re-reads are running now and write
inside this campaign's own folder (jobs 196714 / 196715). The uncompressed read cannot: the shared eval
script `eval_mm_4b.sh` hard-codes its output folder for that mode (`expQ/base_qwen35_4b/eval/`) and the file
name carries no job id, so re-running it on the document, photo and text sets would overwrite three recorded
files, each cited by campaign longread and by `docs/firstshot_dataset.md`. The campaign law forbids me to
overwrite recorded results, and I may not edit the shared eval script while campaigns are running.

**Why it matters.** A code merge on 2026-12-11 changed the eval wrapper, the multimodal collator and the
pairing script. The recorded uncompressed files were written before it. The uncompressed read is the
blocking "known positive" of gate 2: it must beat the control by at least 10 points on documents, else the
pairing proves nothing. Reading it with other code than the rest of the gate is exactly what the law's rule
was written to prevent.

**Options.**
- **A — keep a copy, then regenerate.** Copy the three recorded files byte-for-byte into
  `expQ/firstshot/baseline_kept/` (this campaign's own folder, where I may write), then run the three
  uncompressed reads with today's code. ≈ 2 GPU-h. Fully reversible: copying the kept files back restores
  the old state exactly. Any other work that cites those paths keeps a valid file at the same path, only
  produced by newer code.
- **B — do not regenerate.** Keep the recorded numbers (.824 documents, .707 photos, .807 text) and state in
  the results document that the ceiling was read with pre-merge code while everything else was not.
  0 GPU-h, but the gate's known positive sits on code the deciding reads do not use.
- **C — ask the pisco chat for an output-path option** in the shared eval script. Clean, but it edits a file
  the owner froze while campaigns have cells running, and it blocks this campaign until it lands.

**Recommendation: A, ≈ 2 GPU-h.** It weakens no gate, judge or guard, keeps the old files recoverable, and
is what the law already asks for everywhere else. The three sets that nobody has ever read with the
uncompressed decoder (held-out documents, held-out charts, HotpotQA) create new files and need no
permission — I will run those when the schedule reaches them, whatever is decided here.
