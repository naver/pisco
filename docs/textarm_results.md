# Widening the question finetune — results of campaign `textarm`

*Rewritten whole at every gate (law: `campaign_textarm/CAMPAIGN.md`). State on 2026-12-25 00:40.*

**The question the owner asked.** The last stage of training (the "question finetune", where the model learns to
answer a question from compressed pages) is fed 20,000 document-page rows and 8,000 photo rows — and nothing else:
no plain text, no tables, no web pages, no app screens, no diagrams, no slides. Widen it. Three parts:
(a) **more text questions** — 4,000 text rows already bought +9.7 / +9.1 points of judge accuracy on multi-hop text
questions (HotpotQA, two training seeds); do 12,000 buy more? (b) **questions on the page types the finetune has
never seen**; (c) the text rows arrived together with a second change — the limit on how much of a text document is
compressed went from 256 to 1,024 tokens — **which of the two carries the gain?**

**Nothing is decided yet.** No arm has been read on an evaluation set. Gate 0, the feasibility gate, is finished for
parts (a) and (c) and partly done for part (b); the two training runs that answer (a) and (c) are in the queue.

## 1. Gate 0 — may this campaign decide anything? (all checks on files already on disk or on CPU)

| check | what it measures | n | number measured | bar | verdict | evidence |
|---|---|---|---|---|---|---|
| 0(a) instrument, known positive | text arm minus default finetune, judge accuracy on multi-hop text questions (pt, ↑) | 1,500 pairs, seed 42 / 43 | **+9.7** [+7.6, +11.7] / **+9.1** [+6.9, +11.2] | the recorded +9.7 / +9.1 ± 0.1 pt | **PASS** | `expQ/textarm/gate0/instrument.txt` |
| 0(a) instrument, null | a results file paired with itself (pt, must be 0) | 1,500 pairs | **+0.000** | exactly 0.0 | **PASS** | same file |
| 0(a) instrument, blocking positive | uncompressed decoder minus default finetune on document questions (pt, ↑) | 1,500 pairs | **+18.3** [+15.9, +20.5], p .000 | ≥ +10 pt | **PASS** | same file |
| 0(b) is the text cut live? | text rows whose single document is cut at 256 compressor tokens (% of rows, and % of words lost) | 4,000 rows | **41.4%** of rows cut, **32.6%** of their words lost (at 1,024: 1 row) | > 0 rows, else arm R is dropped | **LIVE — arm R stays** | job 204721, `expQ/textarm/cpu_204721.out` |
| 0(c) do the new text rows read? | rows refused by the real training collator (count, ↓) and longest decoder prompt (tokens, ↓) | 200 sampled of 12,000 | **0** without a target, longest prompt **311** tokens, **0** over 1,024, **0** collator errors | 0 failures, 0 over 1,024 | **PASS** | job 204828 |
| 0(c) do arm W's rows contain T-full's? | share of the 4,000 original questions present in the 12,000-row set (%, ↑) | 4,000 questions | **100%** (question identical 4,000/4,000, document list identical 4,000/4,000; labels byte-identical on 95.1%, the rest wording only) | 100%, else a second difference is declared | **PASS, one residual declared** | job 204916, `expQ/textarm/smoke/contain_chat.json` |
| 0(d) are the new text labels sound? | training label contains the row's reference answer (% of rows, ↑) | **12,000** rows (law asked 100) | **79.0%** — SQuAD 89.7, HotpotQA bridge 83.2, comparison 77.9, SearchQA 77.4, TriviaQA 75.6, NaturalQuestions 73.7, NewsQA 62.6 | ≥ 70% | **PASS** | job 204934, `expQ/textarm/gate0/label_agree_text12k.json` |
| 0(d) are arm B's page-type labels sound? | uncompressed decoder's answer from the raw page contains the stored answer (% of rows, ↑) | 100 rows of a 200-row trial build | **91.0%** | ≥ 70% | **PASS on the trial build only** | job 204734 |
| 0(d) plumbing: 20-step smoke per new arm | config check / loss / NaN / OOM | arm R, 20 steps = 1,280 rows | 6 differences, **0 unexpected**; loss .543 → .558; 0 NaN, 0 OOM; 84.3 s/step | 0 unexpected, loss finite | **PASS (arm R)** | job 204809 |

**In plain words.** The measuring instrument works: it finds three differences we already know, at the recorded
values, and returns exactly zero when a file is compared with itself. The text-length limit really does cut
training documents (41% of the text rows), so the question "rows or limit?" is worth a training run. The 12,000 new
text rows read correctly, they contain the 4,000 older ones unchanged, and their machine-written labels hold the
reference answer as often as the rows already in use. Part (b)'s rows are only proven on a 200-row trial build.

## 2. Gates C / A / B — the numbers that decide

Empty: no arm has been read yet. Arm R (part c) is training, arm W (part a) is queued behind its smoke, arm B
(part b) waits for the owner checkpoint.

## 3. The finetune sets

| arm | rows by source | steps = 1 epoch (bs 1 × accum 64) | GPU-h |
|---|---|---|---|
| T-full (the baseline, already trained) | 20,000 document pages + 8,000 photos + 4,000 text = 32,000 | 499 | 11.9 measured, per seed |
| R — part (c): the same 32,000 rows, text cut back to 256 tokens | 20,000 + 8,000 + 4,000 = 32,000 | 499 | seed 42 running (18.3 h expected at the node rate measured) |
| W — part (a): 8,000 more text rows | 20,000 + 8,000 + 12,000 = 40,000 | 625 | seed 42 queued (≈ 15–23 h, node-dependent) |
| B — part (b): + tables / web pages / screens / diagrams | 20,000 + 8,000 + 4,000 + 4,000 = 36,000 | 563 | not built, behind the owner checkpoint |

Campaign budget 120 GPU-h; spent so far **4.5** (two baseline reads 2.4, arm R's smoke 0.6, teacher labels for the
12,000 text rows 1.5), committed and running **≈ 18**.
