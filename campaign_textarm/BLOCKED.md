# BLOCKED

**No open question. Nothing in this campaign is waiting for the owner, and the campaign is closed**
(2026-12-28 03:05, wake 20 — `expmon campaign standby`).

Both questions this file carried were answered by the owner on 2026-12-27 23:09 ("do as recommended") and both
answers are fully executed:

1. **Gate B's pass mark** — read as the two seeds pooled at least +2 pt with both seeds positive. Gate B's verdict
   is unchanged: it fails the style clause (a gain on the generator's own questions, nothing on the page
   collections' questions about the same pages), which no bar touches.
2. **Adopt arm W's row set** (12,000 text rows, 40,000 in all) — adopted, conditional on reading the document cost
   on the 5,000-question document test with infographics apart. **That read is done at both seeds** (jobs 207814 /
   207815 / 207817 / 207861, all COMPLETED 0:0): the cost is **−0.45 pt of judge accuracy pooled over 10,000
   question-seed pairs** [−1.1, +0.3], and **infographics are the smallest loser, not the largest** (−0.21 pt
   against scanned documents −0.42 and slides −0.72) — the −3.0 pt infographics reading from the smaller set does
   not reproduce. Reported in `docs/textarm_results.md` table 4. **Only the owner switches the set on.**

Two things for the owner to know, neither a question:

- The adoption read used **four cells beyond the 34** in `campaign.conf` (`CAMP_MAX_CELLS=34`, not enforced, and the
  wake may not edit that file), exactly as his REQUEST authorised. Spend **112.8 of 120 GPU-h**.
- The campaign is in **standby**: every later tick is a no-op. The crontab is untouched (the wake may never edit
  it); `expmon campaign disarm` is his to run when convenient, and `SYNC.md` in this directory is his to paste into
  `~/.claude/SYNC.md`.
