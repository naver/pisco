# Owner checkpoint — campaign firstshot, 2026-12-16

Round 1 is finished and its question is answered. One decision is needed before the second half of the
budget is spent. Nothing is running; no GPU is being used while this sits here.

---

## Should arm T run — and is it still worth 55 GPU-hours?

**In plain words:** the new training data did not help, so the first half of this campaign is answered
"no"; the second half (arm T — does a *frozen* compressor still answer text questions?) is a separate
question that has not been touched, and it would cost about 55 GPU-hours, the larger half of the budget.
Saying yes buys an answer to that second question; saying no closes the campaign today with about 71 of
its 140 GPU-hours unspent.

### What round 1 found (the full tables are in `docs/firstshot_results.md`)

**The gate that decides — document questions, new chain minus today's chain, paired per question, judged
by the same Qwen3-8B rubric judge, n 1,500 at each seed:**

| seed | new chain, judge accuracy ↑ | today's chain ↑ | difference (95 % CI, McNemar p) | bar |
|---|---|---|---|---|
| 42 | .6407 | .6500 | **−0.9 pt** [−2.9, +1.0], p .391 | ≥ +3 pt, CI above 0 — **missed** |
| 43 | .6460 | .6460 | **0.0 pt** [−1.9, +2.0], p 1.000 | ≥ +3 pt, CI above 0 — **missed** |

Nothing broke: photos +0.5 / +0.2 pt, text questions −0.6 / −0.4 pt (both guards hold). Two sets moved:
charts +3.2 pt at one seed and +1.4 at the other, HotpotQA −2.5 / −2.4 pt (the one real loss). The gate's
blocking sanity check passed — reading the pages uncompressed beats the compressed chain by +17.4 pt on
the same questions, so the comparison registers real differences. Health was clean on every file: all
rows judged, 0 unparseable, 0 over-length prompts, under 0.2 % of answers anywhere near the length cap.

**The result worth keeping, and it is not the gate.** The same new slots rebuild **+5.2 pt** more of the
very pages those questions ask about (page word recall, n 360, interval [+2.8, +7.6]). So the slots carry
more of the page and answer no more questions. Splitting the 360 pages by whether their rebuilding
improved:

| the 360 gold pages | n | answer difference, seed 42 | seed 43 |
|---|---|---|---|
| pages rebuilt **better** by the new slots | 202 | −0.5 pt [−5.9, +5.0] | +3.0 pt [−2.0, +7.9] |
| pages rebuilt worse | 121 | −10.7 pt [−18.2, −4.1] | −0.8 pt [−7.4, +5.0] |

Two sanity checks pass on exactly these 360 questions, so this split is not measuring noise: reading the
pages uncompressed scores +15.6 pt higher, and inside today's model alone the 180 pages it rebuilds best
are answered 11.7 pt better than the 180 it rebuilds worst. **Conclusion: how much of the page survives
compression is not what limits compressed document question answering.** Better or broader page images in
the page-pretraining stage will not close the 17–19 pt gap to reading the page uncompressed.

### Why this is a question and not a decision the loop can take

The law puts an owner checkpoint in front of arm T (`CAMPAIGN.md`, "Owner checkpoint"), and arm T is
≈ 55 GPU-h — far past the 5 GPU-h the standing rule lets a recommendation take on its own.

### The options

| option | what runs | cost | what it buys |
|---|---|---|---|
| **A (recommended)** | **only the first step of arm T**: one T-full finetune at seed 42, started from the new stage 2 exactly as the law specifies, then its two text reads against arm A seed 42 | **≈ 14 GPU-h** | tests the law's own precondition — do the 4,000 extra text-question rows move text at all? If they do not, arm T closes there and ≈ 41 GPU-h are saved. If they do, the frozen twin and the second seed follow as a second decision. |
| B | all four T finetunes now (T-full and T-frozen at both seeds) + evals | ≈ 55 GPU-h | the frozen-compressor answer at both seeds in one go, with no intermediate decision |
| C | nothing; close the campaign on round 1 | 0 | the frozen-compressor question stays unanswered; ≈ 71 of 140 GPU-h unspent |

**One point in favour of leaving the law alone rather than restarting arm T from today's production stage
2.** It would be reasonable to ask whether arm T should start from today's chain instead of the stage 2
that just failed. The data says it would make no difference to arm T's answer: on text questions the two
chains are indistinguishable (−0.6 and −0.4 pt, intervals straddling 0), and arm A seed 42 is already
evaluated on both text sets, so it is a ready-made baseline. Changing the start model would cost a new
baseline read and buy nothing. Option A keeps the law as written.

**Recommendation: option A** — ≈ 14 GPU-h, one finetune, one decision point after it, nothing irreversible.

### One practical note if the answer is yes

Arm T needs two launchers the law lists as "to write" (`scripts/firstshot/ft_T.sbatch`,
`build_init_fs.sbatch`). Their frozen originals are 53 and 69 lines; the loop's patch cap is 40 lines, so
it cannot write them. The same thing happened with the first two launchers of this campaign and the pisco
chat wrote them before arming. On a yes, the loop files a hand-off to the pisco chat for those two files
and smokes them (20 steps, ≈ 0.4 GPU-h) before the real cell.

### How to answer

`expmon campaign resolve firstshot "A"` (or B, or C), or a REQUEST file in this directory. Any answer in
your own words is fine — the loop reads it, records it, and acts on it in the next wake.
