## Round 2 is finished: which ONE change should the next training round test?
In plain words: the question squeezed into 2 slots still carries the question and still points the model to the right page, but the model answers about 7 points worse from it; say yes and I train one model with about 6 question slots instead of 2 (≈ 15 GPU-hours, seed 42 only) to see whether more slots close the gap; say no and the campaign closes on "no, not at 8 tokens per slot".

**What Round 2 measured** — inference only, one seed (42), n 1,500 questions per set, paired per question; judge
accuracy ↑ (Qwen3-8B rubric judge), answer cap 512 tokens; all 9 reads healthy (job 196396 unless said; details in
`docs/question_compression.md`, section Round 2). "Slot" = one `<MEM>` vector; documents stay at 8 tokens per slot
(107.7 slots per page); the question at 8 tokens per slot is a median 2 slots.

| probe | number (95% CI) | what it says |
|---|---|---|
| the loss to explain (gate 2, job 196240) | question as slots − plain question: documents .583 vs .650 = −6.7 pt [−9.0, −4.5]; text −6.7 [−9.0, −4.5] | the trained model loses 7 pt |
| same trained model, question plain (196240) | documents +0.7 [−1.3, +2.6] vs the control | the finetune did not hurt the plain path: the 7 pt are the cost of reading the question from slots |
| D1: each question swapped for another row's | documents: control −58.7, arm Q −53.7; text: −60.9 / −56.2 (all CIs ±3) | both models depend on the question; arm Q does use its question slots |
| D2: the question rebuilt as text from the START model's 2 slots, read by the control | documents −0.5 [−1.1, +0.1]; text −0.9 [−1.7, −0.2]. Known positive: at 32 tokens per slot −24.0 / −18.6 | the slots keep the question: the information is NOT lost at compression |
| D3: copy the question back from its slots (n 100, no CI) | exact copy, documents: start model .87, control .77, arm Q .21 | arm Q's own slots copy back much worse; this cannot tell lost wording from a decoder that forgot how to copy |
| D4: the most-attended page is the gold page | control .987 vs arm Q .985 = −0.2 [−0.8, +0.4] | the question slots find the right page as well as the plain question |
| learning curve (arm Q − control, documents) | −11.2 at 0.23 epoch, −7.1 at 0.91, −6.7 at 1 epoch | most of the gap closed early; the flat end is at a near-zero learning rate |
| D5: where the loss sits (descriptive) | text: DROP −16.4, TextbookQA −12.8, RACE +0.4; documents: 1-slot questions −15.1 (n 73) | largest where the exact words of the question decide the answer |

**Conclusion:** the slots hold the question; the decoder does not use its wording well enough while it answers. Limit:
D2 tested the start model's slots; arm Q's own slots are read only by D3, which is ambiguous.

**Candidates, ranked (one per round):**

| # | change (one variable vs arm Q) | what it tests | ready? | GPU-h, seed 42 (seed 43 only if 42 passes alone) |
|---|---|---|---|---|
| 1 | about 6-7 question slots: 2 tokens per slot instead of 8 (your addition, 2026-12-11) | is 8 tokens per slot too dense to read while answering? Project Reranking: a fixed 8 slots cost −3.0 trained (one set), we lose −6.7 with 2 | **yes**: one flag; launcher and eval path already ran (`ft_qc.sbatch 42 2`, `QCR=2`) | ≈ 15 (smoke 0.6 + finetune 11 + reads 2 + a zero-shot read at rate 2 on the control 1.2, reported beside) |
| 2 | restate-then-answer: the training target is the question's words, then the answer | can the decoder learn to unpack the question before answering? The law's reading written before the probes points here | no: new training data (`data/qmem_*`), a step that cuts the restated question before the judge, and a law change (the training-data list is outside the config check's allow-list); about a day of code | ≈ 16 |
| 3 | distillation: the same model with the plain question as teacher | a per-token signal aimed at exactly this gap | no: the teacher pass needs new code in `pisco/`, forbidden while campaigns run → a hand-off, later. (KL to the uncompressed model at finetune was a dead end for documents; this teacher is different) | ≈ 15 + code |
| 4 | question-as-slots rows in stage 2 | the decoder learns to read short instructions from slots on 160k rows | campaign firstshot is building a new stage 2 now: a later add-on there | ≈ 40+ |
| 5 | the question's first words stay plain | partial compression | no: collator code in `pisco/`; also weakens "every input through slots" | — |
| E | plain-text enrichment ceiling (your addition, 2026-12-12), inference only | does extra text (a short LLM expansion, or text from the top page) help the control at all? If not, compressing it cannot | new `scripts/qmem/` code, a few hours | 2-3; can run beside any choice ("also E") |
| R | reranking read of arm Q in project Reranking's harness | "which page" among 20, harder than D4's 4 | a hand-off to the Reranking project | its own |

Not ranked: 4 tokens per slot (the law tied it to D2 showing loss; D2 shows none); a marker telling question slots
from document slots (model code, later).

**The training-loss bar.** The law needs your word on it before any new question-as-slots finetune. Arm Q's training
loss ended .09 above the control's (last-10 .480 vs .392, job 196239) because its input is harder, not because
training broke (437 / 437 steps, 0 NaN, 0 unexpected config keys). Options: (a) keep "beside the control's": any
question-as-slots run will likely miss it, and every result stays provisional; (b) for question-as-slots runs, the bar
becomes "last-10 loss no higher than arm Q seed 42's .480", with the gap to the control printed beside it.

**Recommendation: yes to #1 at seed 42 with loss bar (b), ≈ 15 GPU-h.** Why #1 although the law's reading points to #2:
it is the only change ready today, it is one variable vs arm Q, it also answers the mission's second half ("at what
rate"), and the reranking evidence says slot count matters. Risk: D2 says 2 slots already hold the question, so more
slots may not help; then #2 is next, and its code can be written while #1 trains. Bar (b) still fails a broken run, and
a run that reads the question better should pass it.
What a yes starts, in one wake: a 20-step smoke → the full finetune (28,000 rows, 1 epoch) → its reads on documents,
photos, text, mixed with the question at 2 tokens per slot, chained; plus the zero-shot rate-2 read of the control.
Same gate 2 as arm Q (documents CI lower bound above −3 pt, no guard below −3); seed 43 only if seed 42 passes on its
own. The law puts every rate round outside the 40 GPU-h budget; 25.5 of the 40 are spent, 21 of 30 cells used (25
after this).
