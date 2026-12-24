# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 — 2026-12-24 21:44 → 22:05. First wake. Gate 0 passed, arm R launched, arm W's rows building.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0 (a), the instrument, PASSES on four checks, 0 GPU-h:** the paired judge re-derives the text arm
  minus the default finetune on HotpotQA (10 paragraphs) at **+9.7 pt** [+7.6, +11.7] (seed 42) and
  **+9.1 pt** [+6.9, +11.2] (seed 43) — both exactly the recorded values, bar ±0.1 pt; a file paired with
  itself gives **+0.000** on 1,500 pairs; the blocking known positive, the uncompressed decoder minus the
  default finetune on documents, comes back at **+18.3 pt** [+15.9, +20.5] p .000 (bar ≥ +10 pt). The
  campaign may decide things. Output `expQ/textarm/gate0/instrument.txt`, commit 08cd209.
- **Gate 0 (b): the training text cut is live, so arm R is NOT dropped** — **1,655 of the 4,000 text rows
  (41.4%)** have their passage cut at 256 compressor tokens, losing 32.6% of their words; at 1,024 exactly
  one row is cut (job 204721, `cut_count.py`). Per source: SearchQA 99.0%, TriviaQA 98.2%, NewsQA 97.2%,
  SQuAD 19.8%, NaturalQuestions 14.2%, HotpotQA bridge 17.9% / comparison 13.0%.
- **Gate 0 (c) and (d) PASS:** the new page-type rows build and read through the real finetune collator with
  0 rows without a target, 0 prompts over 1,024 tokens (longest 570), 0 slot-count errors and
  `gold_pages_shared=0`; the uncompressed decoder's answer contains the stored answer on **91.0% of 100**
  sampled page-type rows (bar ≥ 70%) (jobs 204722 / 204723 / 204733 / 204780 / 204734).
- **The baseline of every gate is read and healthy** (adopted jobs 204646 / 204647, 1.2 GPU-h each, every row
  judged, 0 unparseable, 0 over-length prompts): text arm minus default finetune, paired, judge, cap 512 —
  documents **+1.7 pt** [−0.1, +3.7] (s42) / **+2.2 pt** [+0.5, +3.9] (s43); photographs −1.1 / −0.3 pt;
  held-out documents (n 365) +4.4 / +2.2 pt; held-out charts (n 500) +1.4 / +2.4 pt.

**Open, and running**
- **Arm R (part c: rows or cut?), seed 42** — 20-step smoke running (job 204809), the full 499-step run held
  behind it on `afterok` (job 204810, `--time` 15:00:00 from T-full's measured 11.9 h).
- **Arm W (part a: do more text rows buy more?)** — the 12,000-row text set is building (job 204811). Next:
  teacher labels, the 70% label-quality check, the dry run, the smoke.
- **Arm B (part b: the missing page types)** — behind the owner checkpoint; its second, annotation-question
  version of the held-out test set does not exist yet (hand-off `d264d6`).
- **Containment of arm W's rows** — the 12,000-row set should contain the 4,000 of the baseline; no tool on
  disk reports it and this wake may not write code (hand-off `a1438e`).

## Owned jobs (jobid | arm | state | elapsed | epoch or step/total | eta | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204809 | R, seed 42, 20-step smoke | RUNNING homer-012 | 5 min | 20 steps = 1,280 rows of 32,000 | gate 0(d) plumbing; T-full's own smoke took 34 min wall |
| 204810 | R, seed 42, full | PENDING (Dependency) | — | 499 steps = 32,000 rows = 1 epoch | released by `afterok:204809`; `--time` 15:00:00 = 499 × 86 s × 1.25 |
| 204811 | W, row build (CPU) | RUNNING homer-006 | 4 min | 12,000 rows | `build_text_ft.py --n_hotpot 2000 --scale 3`, same `--seed 0` as the 4,000-row set |

## Adopted jobs (found running in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seed 42 / 43 on documents, photographs, held-out
  documents and held-out charts, launched under this label by the pisco chat. COMPLETED 0:0, 1:11:51 /
  1:12:26 on homer-006. Verdicts recorded `best` with their numbers. Never relaunched.
- **204718–204724, 204733, 204734, 204780** — the gate-0 prep cells, run by the pisco chat under its own
  label, outputs under `expQ/textarm/`. Adopted as gate-0 evidence (see Settled). A new known-issues row
  says to read `expQ/textarm/*.out` before launching anything, since the grid does not show them.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0 (a) stops the campaign on failure | **PASSED**, 0 GPU-h of 1.5 |
| R — text cut 1024 → 256 (part c) | `compressor_max_length` | gate C vs T-full **and** vs the default finetune | seed 42 launched; read both text sets when it ends |
| W — text rows 4,000 → 12,000 (part a) | the text rows | gate A vs T-full, same seed | rows building; then labels, label check, dry run, smoke |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **owner checkpoint first**; annotation version missing |
| S — same-size twin | total rows back to 32,000 | gate S | only if an arm passes |

## Health evidence this wake (numbers, not adjectives)
- Adopted reads 204646 / 204647: COMPLETED 0:0, every row judged (1,500 / 1,500 documents and photographs,
  365 held-out documents, 500 held-out charts), `judge_unparseable` 0, **0** `exceeds` lines in either log,
  answers over 1,200 characters ≤ 0.07% on every set.
- Config checks of the new arms already on disk: arm R seed 42 **5 differences, 0 unexpected** (job 204718),
  arm W seed 43 **6 / 0** (204719), twin SB seed 42 **6 / 0** (204720).
- Capacity at launch: `gpucap land a100 1` → yes, 6 free nodes; the user holds 4 of the 8-GPU `gpu` cap
  shared with sibling campaign `passes`. Disk 1.4 T free (floor 200 G).
- Spend so far: **2.4 GPU-h** (the two adopted reads) + 0 for gate 0's CPU work, of the 120 GPU-h budget.

## Law changes this wake (tightenings only — never a relaxation)
1. Gate 0(d) now also requires the **70% label-quality check on arm W's 8,000 new text rows** before arm W
   trains (`label_agree.py` on the relabelled set) — the question review's advice: those rows are
   machine-labelled by the same teacher, and degraded labels would read as "more text rows do not help"
   after 30 GPU-h.
2. "On acceptance" now says that if both arm W and arm B pass, they go to the owner as **two separate
   candidate sets**, with it stated in plain words that no cell trained the two additions together.
3. The campaign's written prediction is **marked half wrong** (kept, not deleted): the 256-token cut does
   touch HotpotQA rows — 341 of 2,000 — though they lose only 2.9% of their words.

## Blockers / needs the owner
- None blocking. Two hand-offs are open with the pisco chats (they own `scripts/textarm/`; this campaign may
  not write code, `CAMP_PATCH_LINES=0`): **d264d6** the annotation-question version of the held-out
  page-type test set (needed before arm B is trained), **a1438e** the containment report for arm W's rows
  (needed before arm W trains).
- The owner checkpoint before arm B is not written yet: it is due with gate C's table and arm W's seed-42
  table, which do not exist before those arms are read. Nothing waits on the owner today.
