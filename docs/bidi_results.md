# Bidirectional compressor slots — campaign bidi (text only)

**The question (owner, 2026-12-29).** Today the compressor reads a passage left to right: when it writes a memory
slot, that slot sees only what came before it. Does letting the slots of one chunk **see each other in both
directions** give the decoder better slots to answer from? One variable: the compressor's attention mask. Text
only, at 8 text tokens per slot, against the recorded text-only reference of campaign textonly.

**State: the answer is not in yet.** The code and the measuring instrument are proven; the one trained model the
question needs started on 2026-12-30 00:52 (job 208747, about 8.7 GPU-h; 67 of 781 steps at 01:42, on track for
about 8.7 h) and has not been read. The last gate-0 check — do this campaign's read script and the recorded one
give the same verdicts on the same model — is running since 01:47 (job 208765, about 2.5 GPU-h).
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
| 0(e) do the two read paths pair | verdicts differing between this campaign's read script and the recorded read of the SAME reference model, both deciding sets | 1,500 + 1,500 | **running** (job 208765, launched 2026-12-30 01:47) | 0 of 1,500 on each | — |

Jobs: 0(a) 208746 (`expQ/bidi/gate0/instrument.txt`); 0(b) and 0(c) 208673 / 208703 / 208704 and the unit tests
208672 (6 of 6); 0(d) 208674 / 208679 / 208675. In plain words: the yardstick still measures what it is supposed
to measure, the new code is the old code when the switch is off, and the switch really changes the slots.

## Table 2 — the arms

Nothing to report yet: **arm B at seed 42 is training** (job 208747, 99,936 rows = 1 epoch = 781 steps, start
`expQ/firstshot/D/model`, lr 1e-4, batch 4 × 32, chunks of 256 tokens, bf16, seed 42) and its read has not run.
Its control is the recorded text reference **R** = `expQ/textonly/ft_S2_s42` / `ft_S2_s43` (judge accuracy ↑:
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
