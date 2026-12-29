# Bidirectional compressor slots — campaign bidi (text only)

**The question (owner, 2026-12-29).** Today the compressor reads a passage left to right: when it writes a memory
slot, that slot sees only what came before it. Does letting the slots of one chunk **see each other in both
directions** give the decoder better slots to answer from? One variable: the compressor's attention mask. Text
only, at 8 text tokens per slot, against the recorded text-only reference of campaign textonly.

**State: the answer is not in yet, and one question is with the owner.** The code and the measuring instrument
are proven. The one trained model the question needs is training (job 208747, 300 of 781 steps at 04:15, about
8.6 GPU-h in total). The last gate-0 check **did not meet its bar**: two runs of the *same* reference model, one
by this campaign's script and one recorded earlier, disagree on 30 of 1,500 and 19 of 1,500 verdicts (bar: 0), and
on 19% and 13% of the answer texts. The cause is not the judge, not the inputs and not this campaign's code; the
only candidate left is the machine the job landed on (see Table 1a). Until the owner answers
`campaign_bidi/BLOCKED.md`, no reading of the trained model is paired with anything.
Law: `campaign_bidi/CAMPAIGN.md`. Live state: `campaign_bidi/STATE.md`.

## Table 1 — gate 0: is the test sound before any training hour is spent?

| check | what it measures | n | number measured | bar | verdict |
|---|---|---|---|---|---|
| 0(a) instrument, known positive | uncompressed decoder − text reference `ft_S2_s42`, judge accuracy (pt, ↑), paired per question, out-of-domain text in 256-token chunks | 1,500 pairs | **+8.9** [+6.6, +11.3] | recorded +8.9, tolerance ±0.1 pt | **PASS** |
| 0(a) instrument, known positive | same, multi-hop text at 10 paragraphs (pt, ↑) | 1,500 pairs | **+9.9** [+7.5, +12.5] | recorded +9.9, ±0.1 pt | **PASS** |
| 0(a) instrument, blocking positive | uncompressed decoder − page model `ft_D_s42`, out-of-domain text, one chunk (pt, ↑) | 1,500 pairs | **+9.5** [+7.2, +11.7] | ≥ +5 pt | **PASS** |
| 0(a) instrument, blocking positive | same, multi-hop text at 10 paragraphs (pt, ↑) | 1,500 pairs | **+23.4** [+20.7, +25.9] | ≥ +10 pt | **PASS** |
| 0(a) instrument, no-op control | a judged result file paired with itself (pt) | 1,500 pairs × 4 files | **0.000** | exactly 0.0 | **PASS** |
| 0(b) the new forward, flag OFF | largest difference of any slot against today's model, fp32 and bf16 | 64 passages, 1,749 slots | **0** | 0 | **PASS** |
| 0(b) the new forward, flag ON | largest difference at the TEXT positions against the same explicit mask with nothing opened | 1,749 slots | **0** | 0 | **PASS** |
| 0(b) two attention code paths | smallest slot cosine, explicit mask with nothing opened against the flag off, fp32 | 1,749 slots | **1.000000** | ≥ 0.9999 | **PASS** |
| 0(b) no padding leak | smallest slot cosine, a passage alone against the same passage padded in a batch of 8, fp32 | 1,749 slots | **1.000000** | ≥ 0.999 | **PASS** |
| 0(c) wiring: does the mask reach the slots | slot cosine with the flag ON against OFF, fp32, on the start model (reported, never a stop rule — owner 2026-12-30) | 1,749 slots | median **0.9713**, minimum 0.8223, 91.0% under 0.99 | minimum under 0.99 | **PASS (wiring confirmed)** |
| 0(d) plumbing | a 20-step smoke of each arm: steps run, config check, saved flag, speed | 20 steps = 2,560 rows | 20/20, config check 0 unexpected, training loss 1.334 (B) / 1.283 (K), `bidi_slots=true` in the saved model, 40 s/step | the path runs and the model carries its arm | **PASS** |
| 0(e) do the two read paths pair | verdicts differing between this campaign's read script and the recorded read of the SAME reference model, out-of-domain text in 256-token chunks | 1,500 | **30** (2.0%) | 0 | **FAIL** |
| 0(e) do the two read paths pair | same, multi-hop text at 10 paragraphs | 1,500 | **19** (1.3%) | 0 | **FAIL** |

Jobs: 0(a) 208746 (`expQ/bidi/gate0/instrument.txt`); 0(b) and 0(c) 208673 / 208703 / 208704 and the unit tests
208672 (6 of 6); 0(d) 208674 / 208679 / 208675; 0(e) 208765 (`expQ/bidi/ref_S2_s42/eval/`). In plain words: the
yardstick still measures what it is supposed to measure, the new code is the old code when the switch is off, and
the switch really changes the slots — but **reading the same model twice does not give the same answers twice**,
and that has to be handled before the trained model is compared with anything.

## Table 1a — what gate 0(e) found: the same model, read twice, is not the same result

Job 208765 (COMPLETED, 2 h 13 min on one A100 = 2.22 GPU-h; healthy: both parts returned 0, 1,500 of 1,500 rows
judged in each, 0 unreadable judge answers, 0 empty answers, 0 answers at the length cap, mean answer 181 and 170
characters). The **same** trained reference model, the same 1,500 questions, the same settings — once through this
campaign's read script on machine homer-012, once through the recorded read on homer-010.

| Set (text, 1,500 questions) | Verdicts differing ↓ (n, bar 0) | Answer texts differing (n) | Judge accuracy ↑ (%, full system), this campaign's read | same, recorded read | Difference (pt) | 95% CI (pt) | McNemar p | Right only in the new / only in the recorded (n) |
|---|---|---|---|---|---|---|---|---|
| Out-of-domain text, 256-token chunks | **30** (2.0%) | 289 (19%) | 72.27 | 71.73 | **+0.53** | [−0.20, +1.27] | 0.200 | 19 / 11 |
| Multi-hop text, 10 paragraphs | **19** (1.3%) | 202 (13%) | 71.73 | 71.27 | **+0.47** | [−0.07, +1.07] | 0.167 | 13 / 6 |

Neither difference is significant on its own, and both are well under the campaign's noise band of 1.2 pt. But both
point the same way, and each is about **a third of the +1.5 pt bar** the campaign must clear — a term that cannot
be told apart from the effect being measured.

**What it is not** (each excluded by a measurement, at 0 GPU-hours):

- *Not the judge.* Where both runs wrote the identical answer text, 0 of 1,211 verdicts differ on out-of-domain
  text, 1 of 1,298 on multi-hop text.
- *Not the inputs.* Slots used per question and decoder prompt length are identical on 1,500 of 1,500 rows, both
  sets. The decoder was handed the same prompt, of the same length, from the same number of slots.
- *Not this campaign's code.* With the flag off the new class hands the call straight to today's model
  (`scripts/bidi/bidi_pisco.py:94-95`) and the wrapped layers pass their arguments through (`:55-59`); gate 0(b)(i)
  measured the largest slot difference between the two at **0**, in fp32 and in bf16, over 1,749 slots.
- *What is left: the machine.* The two runs landed on different A100 nodes. The answers agree for the first ~100
  characters and then split — a borderline next-word choice under tiny rounding differences, not a different prompt
  and not a different model. This is the remaining candidate, not a proven cause; proving it costs one 2.2 GPU-h
  re-read pinned to the first machine.

**A correction this project should carry beyond this campaign.** `docs/lost_questions.md` section 3 records "the
same model read again by another job changes 0 verdicts, answer texts identical too". The three jobs behind that
line — 195853, 196288, 196714 — all ran on **homer-010**, the same machine as the read they were compared with. So
reads are reproducible *on one machine*; across machines they are not, by about 1.3 to 2.0% of verdicts and about
half a point of score. Every campaign that pairs a fresh read against a recorded one carries that term.

## Table 2 — the arms

Nothing to report yet: **arm B at seed 42 is training** (job 208747, 99,936 rows = 1 epoch = 781 steps, start
`expQ/firstshot/D/model`, lr 1e-4, batch 4 × 32, chunks of 256 tokens, bf16, seed 42) and its read has not run.
Its control **R** is now in question (see Table 1a and `campaign_bidi/BLOCKED.md`): either the reading of the
reference made by this campaign's own script on the same machine (job 208765: out-of-domain text in 256-token
chunks **72.3 %**, multi-hop text at 10 paragraphs **71.7 %**), or the recorded text reference
`expQ/textonly/ft_S2_s42` / `ft_S2_s43` (judge accuracy ↑:
out-of-domain text in 256-token chunks **71.7 / 71.7 %**, multi-hop text at 10 paragraphs **71.3 / 70.9 %**;
uncompressed decoder on the same questions **80.7 / 81.2 %**; wrong-document floor **12.6 / 9.5 %**; 8 text
tokens per slot, 53.3 slots per question). Seed 43 of arm B runs only if seed 42 gains on one of the two sets.

## Table 3 — the one answer

Not yet. It is due when arm B has been read at seed 42 (and at seed 43 if the seed rule opens it): carry the
bidirectional mask to the page training chains, or keep the causal compressor.

**Scope, fixed before any cell ran:** the new attention pattern was switched on only for the 781-step question
finetune of a compressor that was **pretrained causally**, and it reaches **8 of its 32 layers** (the
full-attention ones). A result below the bar therefore closes THIS mechanism — slots seeing each other during a
question finetune — and says nothing about a compressor pretrained bidirectionally from the start.
**Pages:** the mechanism has never been run on an image row. The stock bidirectional flag is refused with images
because its 4D mask breaks the backbone's position ids; this implementation swaps the mask inside the
full-attention layers instead and leaves position ids alone, so that refusal does not apply to it — but that is
an argument, not a measurement. Any move to pages needs an image check first, and that is an owner question.
