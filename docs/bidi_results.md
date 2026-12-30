# Bidirectional compressor slots — campaign bidi (text only)

**The question (owner, 2026-12-29).** Today the compressor reads a passage left to right: when it writes a memory
slot, that slot sees only what came before it. Does letting the slots of one chunk **see each other in both
directions** give the decoder better slots to answer from? One variable: the compressor's attention mask. Text
only, at 8 text tokens per slot, against the recorded text-only reference of campaign textonly.

**State: the bidirectional model is trained, it has been read, and one question is with the owner.** The code and
the measuring instrument are proven. The one trained model the question needs **finished on 2026-12-30 at 09:33**
and is healthy on every line of the law's list (job 208747, 781 of 781 steps = 1 epoch = 99,936 question rows,
8.67 GPU-h; Table 2a), the separate check that it really was *trained* with the new mask has passed (job 208938),
and its reading of the 4,500 questions **finished at 13:01, healthy on every line** (job 208940, 3.16 GPU-h;
Table 2c). The last gate-0 check **did not meet its bar**: two runs of the *same* reference model, one by this
campaign's script and one recorded earlier, disagree on 30 of 1,500 and 19 of 1,500 verdicts (bar: 0), and on 19%
and 13% of the answer texts. The cause is not the judge, not the inputs, not this campaign's code and **not the
graphics card** (Table 1c, measured 2026-12-30 at 0 GPU-h); the candidate left is the machine the job landed on
(Table 1a). **Until the owner answers `campaign_bidi/BLOCKED.md`, no score of the trained model is paired with
anything** — the reading has been made, it is not being compared.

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
| 0(c) wiring: does the mask reach the slots | slot cosine with the flag ON against OFF, fp32, on the start model (reported, never a stop rule — owner 2026-12-30) | 1,749 slots | median **0.9713**, minimum 0.8223, 91.0% under 0.99 | minimum under 0.99 | **PASS (wiring confirmed)** — on the *trained* model it is median 0.9987, see Table 1b |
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
- *Not the graphics card either* (measured 2026-12-30, Table 1c). The same model, the same 1,500 questions, the
  same node, **two different A100 cards**: 0 of 1,500 answers differ, 0 of 1,500 verdicts differ.
- *What is left: the machine.* The two runs landed on different A100 nodes. The answers agree for the first ~100
  characters and then split — a borderline next-word choice under tiny rounding differences, not a different prompt
  and not a different model. This is the remaining candidate, not a proven cause; proving it costs one 2.2 GPU-h
  re-read pinned to the first machine.

**A correction this project should carry beyond this campaign.** `docs/lost_questions.md` section 3 records "the
same model read again by another job changes 0 verdicts, answer texts identical too". The three jobs behind that
line — 195853, 196288, 196714 — all ran on **homer-010**, the same machine as the read they were compared with
(node records in `expQ/bidi/gate0/nodes.txt`, card records in `expQ/bidi/gate0/cards.txt`; the three job numbers
were recovered from the result files' own done-markers, not from that document, and those three were page reads
while gate 0(e) is a text read). Two of them (196288 and 196714) did sit on **different cards** of that one
machine and agreed byte for byte (Table 1c), so the line is a real cross-card result. So reads are reproducible
*on one machine*; across machines they are not, by about 1.3 to 2.0% of verdicts and about half a point of
score. Every campaign that pairs a fresh read against a recorded one carries that term.

## Table 1b — how much the new mask still changes the slots, once a model is trained

Reported by the law, never a pass-or-fail condition (`CAMPAIGN.md:57`, owner 2026-12-30). Each row loads one model
twice — once with the slots allowed to see each other, once without — and compares the memory slots the compressor
writes for the same 64 passages (1,749 slots), in fp32. A cosine of 1.000 means the mask changed nothing.

| model, same 64 passages / 1,749 slots | slot cosine, mask ON against OFF: median ↑ | minimum | share of slots under 0.99 | job |
|---|---|---|---|---|
| the **start** model, before any question finetune (`expQ/firstshot/D/model`) | 0.9713 | 0.8223 | **91.0 %** | 208673 |
| after **20 steps** of the bidirectional finetune (smoke) | 0.9993 | — | 0.1 % under 0.9 | 208677 |
| **arm B seed 42, after a full bidirectional epoch** (99,936 rows) | **0.9987** | 0.8775 | **0.7 %** | 208938 |
| the finished **causal** reference `ft_S2_s42`, for comparison | 0.9909 | — | 3.9 % under 0.9 | 208678 |

**In plain words.** Before any finetuning, switching the mask on moves almost every slot (91 % of them by more
than a hundredth). After the finetune — bidirectional or causal — it moves almost none. Whatever the finetune
teaches the compressor, it makes the slots it writes largely *independent* of whether they were allowed to see
each other. That is a reading, not the answer: whether the trained model answers questions better is decided by
the judge on 1,500 questions per set (job 208940, done — Table 2c), not by a cosine.

## Table 1c — is it the graphics card? No. (0 GPU-h, files already on disk)

Arm B's reading was pinned to the same *node* as its candidate control reading, but SLURM gave it a **different
physical card** on that node (`GPU-cf109b63…` against `GPU-beb42a26…`), so the pin had to be tested. Two readings
already on disk give that test for free: same model, same questions, same node, two different cards.

| What is held constant | What differs | n (paired questions) | Answer texts differing ↓ | Verdicts differing ↓ | Judge accuracy ↑ (%, full system) | Difference (pt) |
|---|---|---|---|---|---|---|
| model `expQ/rebuild/ft_P_s42/model`, set `mm_docqa_1500_1m`, node homer-010, generation + judge code md5-identical | **the physical A100**: `GPU-0e3489bc…` (job 196288) against `GPU-26c8ba63…` (job 196714) | 1,500 | **0** | **0** | 65.00 against 65.00 | **+0.00** |
| the same, machine **not** held constant: node homer-010 against homer-012 (Table 1a) | the machine | 1,500 | 289 (19%) | 30 (2.0%) | 71.73 against 72.27 | +0.53 |

**Read it as:** two A100s in one machine give byte-identical answers; two machines do not. `--nodelist` pins the
thing that moves answers even though it does not pin the card. It also fixes the record: the project's
"a re-read changes 0 verdicts" evidence (`docs/lost_questions.md` section 3) **was** a test across two cards on one
machine and it passed — it was never a test across two machines. Evidence `expQ/bidi/gate0/cards.txt`.

## Table 2 — the arms

**Arm B at seed 42 is trained and read. No score is paired with anything** — which reading of the reference is the
control is the owner's open question (`campaign_bidi/BLOCKED.md`).

### 2a — arm B seed 42, the training (job 208747): healthy on every line of the law's list

| line of the law's health list | bar | measured |
|---|---|---|
| steps run | 781 of 781 = epoch exactly 1 = 99,936 question rows | **781 / 781, epoch 1, 99,936 rows** |
| NaN, infinite loss, out of memory, traceback, CUDA error (whole 4,486-line log) | 0 | **0** |
| config check against the frozen recipe | 0 unexpected differences | **5 differences, 0 unexpected** — all five on the law's allow-list |
| training loss, mean of the last 10 logged points | below the run's own first logged point (0.7596) | **0.5911** |
| the launcher's own result line | `bidi_slots=true model=saved` | **`RESULT arm=B seed=42 rows=100000 last_loss=0.5709 train_loss=0.6169 bidi_slots=true model=saved`**, exit code 0 |
| the saved model carries the arm | `bidi_slots: true` in its `config.json` | **true** (plus `bidi_pairs: true`, `attn_implementation: sdpa`, `dtype: bfloat16`, 8 tokens per slot) |
| it was *trained* that way, not only labelled | `gate_b=PASS`, `flag_saved=True` | **both** — job 208938, COMPLETED exit 0 in 6 min = 0.10 GPU-h, on the same 64 passages / 1,749 slots (flag off against today's model: largest slot difference **0** in fp32 and bf16) |

COMPLETED exit 0 in 8 h 40 min on one A100 (homer-012) = **8.67 GPU-h**, one segment, no requeue. Recipe: start
`expQ/firstshot/D/model`, 99,936 rows of `maxoul/pisco_finetuning_data` = 1 epoch = 781 steps, lr 1e-4, batch
4 × 32, chunks of 256 tokens, bf16, seed 42. Evidence `expQ/bidi/health/armB_s42_208747.txt`.

### 2b — reported, decides nothing: the same recipe run with the ordinary causal mask

The reference `ft_S2_s42` (job 205740) is the *same* 781 steps over the *same* rows at the *same* learning rate,
with the compressor's ordinary left-to-right mask. The two training curves track each other closely, but they
are not identical point by point: the largest gap between them is 0.0120 (corrected 2026-12-30; an earlier
version of this section said every point agreed to 0.001, and only 3 of the 15 points do).

| training-loss point (↓, nats; decides nothing — owner 2026-12-24) | arm B, slots see each other | reference, causal | difference |
|---|---|---|---|
| first logged point | 0.7596 | 0.7603 | −0.0007 |
| last logged point | 0.5709 | 0.5710 | −0.0001 |
| mean over the whole run | 0.6169 | 0.6166 | +0.0003 |
| largest gap of the 15 logged points (point 4 of 15) | 0.6368 | 0.6488 | **−0.0120** |
| mean \|gap\| over the 15 logged points | — | — | 0.0040 |
| mean signed gap over the 15 logged points | — | — | +0.00046 |
| held-out set at epoch 1 (n = **64 rows** only) | 0.5718 | 0.5834 | −0.0116 |

All 15 points, side by side: `expQ/bidi/health/curve_points_208747_vs_205740.txt`.

In plain words: switching the mask on changed what the model *learned to predict* by almost nothing. That is not
the campaign's answer — the question is decided by whether a judge marks the model's answers right on 1,500
questions per set, not by a loss — but it is consistent with the prediction written before any cell ran
(`CAMPAIGN.md:161`: the gain lands between −1 and +1.5 pt, because the compressor was pretrained causally and the
new mask reaches only 8 of its 32 layers).

### 2c — arm B seed 42, the read (job 208940): healthy, and its own numbers

COMPLETED exit 0 in 3 h 10 min on one A100 (homer-012) = **3.16 GPU-h**, three parts, `MNT=512 PX=1003520`.

| line of the law's read-health list | bar | measured |
|---|---|---|
| the checkpoint carries the arm, and is loaded **with** the mask | `bidi_slots = True` in the log, three times | **`checkpoint bidi_slots = True`; `[bidi] loaded … bidi_slots=True bidi_pairs=True`** in all three parts |
| every part returned 0 | 3 of 3 | **3 of 3** |
| rows judged | 1,500 of 1,500 per part | **1,500 / 1,500 / 1,500** |
| unreadable judge answers | 0 | **0, 0, 0** |
| `exceeds` in the eval LOG (never in the json) | 0 | **0** |
| answers at the 512-token cap | ≤ 5% | **0%** — longest answer 740 / 706 / 632 characters |
| NaN, out of memory, traceback, CUDA error (5,206-line log) | 0 | **0** |
| generation + judge code against the control read 208765 | identical | **all nine md5s identical** |

**Arm B's own reading — reported, paired with nothing, deciding nothing** (8 tokens per slot throughout):

| Set (text, 1,500 questions each) | Judge accuracy ↑ (%, full system), arm B alone | Slots per question | Decoder prompt (tokens) | Mean answer length (characters) |
|---|---|---|---|---|
| Out-of-domain text, 256-token chunks (deciding set) | 72.07 | 54.6 | 118 | 177.3 |
| Out-of-domain text, one chunk (reported only) | 71.93 | 53.3 | 117 | 181.2 |
| Multi-hop text, 10 paragraphs (deciding set) | 70.40 | 177.3 | 286 | 169.7 |

By source, judge accuracy ↑ (%, full system), 250 questions each: out-of-domain text in 256-token chunks — BioASQ
88.8, DROP 67.6, DuoRC 55.6, RACE 54.0, RelationExtraction 86.8, TextbookQA 79.6; multi-hop text — bridge 69.67
(n 1,197), comparison 73.27 (n 303). Evidence `expQ/bidi/health/armB_s42_read_208940.txt`.

### 2d — the control **R** is still in question

Either the reading of the reference made by this campaign's own script on the same machine (job 208765:
out-of-domain text in 256-token chunks **72.3 %**, multi-hop text at 10 paragraphs **71.7 %**), or the recorded
text reference `expQ/textonly/ft_S2_s42` / `ft_S2_s43` (judge accuracy ↑: out-of-domain text in 256-token chunks
**71.7 / 71.7 %**, multi-hop text at 10 paragraphs **71.3 / 70.9 %**). On the same questions the uncompressed
decoder scores **80.7 / 81.2 %** and the reference answering from the *wrong* documents scores **12.6 / 9.5 %**;
compression throughout is 8 text tokens per slot, 53.3 slots per question. See Table 1a and
`campaign_bidi/BLOCKED.md`. Seed 43 of arm B runs only if seed 42 gains on one of the two sets.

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
