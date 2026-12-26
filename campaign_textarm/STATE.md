# STATE — campaign textarm   (rewritten WHOLESALE by every LLM wake; never append)

Wake 16 — 2026-12-27 00:14 → 00:45. Woken by the wait condition (`job:206772` ended), no ALERT and no owner
REQUEST. **Gate B now has its first seed: +2.0 pt on its 600-question deciding set, interval [−1.2, +5.0], and no
cost on any of the four guard sets.** One seed is not a claim (`CAMPAIGN.md:52`), so the campaign's last two cells
were launched this wake (2 of 3 submissions): arm B seed 43 and its chained six-set read. The cell counter is now
exactly consumed, 34 of 34.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **ARM B SEED 42 TRAINED AND HEALTHY** — job **206259**, COMPLETED 0:0 13:22:21 homer-006 = **13.37 GPU-h**,
  562/562 steps = 35,968 of 36,000 rows = 1 epoch, config check `6 difference(s), 0 unexpected -> OK`
  (`ft_ta_206259.out:102`), 0 NaN / 0 OOM / 0 traceback, last-10 training loss mean **.3602** beside T-full s42's
  .3673 (health only, different row stream), final held-out eval_loss .3773 Rouge-L .8138. Step rate **84.5 to
  86.7 s/step in every one of its fourteen 40-step blocks** — no slow regime at all, unlike arm R's cells.
  Model `expQ/textarm/ft_B_s42/model`.
- **GATE B'S SEED-42 READ WAS HEALTHY** — job **206772**, COMPLETED 0:0 02:04:36 homer-012 = **2.08 GPU-h**, all
  six `eval_seq set N rc=0`, `judge_unparseable` 0 six times, **0** matches for `exceeds` in the log, every row
  judged (600 / 450 / 1,500 / 1,500 / 1,500 / 1,500), 0 empty answers of 7,050, 5 of 7,050 over 1,200 characters
  (0.07%, bar 5%). Six eval-code md5s equal the frozen reference set (eval_seq a0a2a212, eval_mnt 900ddc3e,
  eval_mm_4b b46cb720, eval_mm_docqa ef3c2b35, judge_mm_docqa 02bc8748, model.py 2a1cc007).
- **GATE C PASSES AT BOTH SEEDS — OF THE TEXT ARM'S TWO CHANGES, THE 4,000 TEXT ROWS CARRY THE GAIN** (wake 15,
  unchanged). Arm R = the text arm's rows with the text chunk limit put back at 256 compressor tokens, one factor
  off. Qwen3-8B rubric judge, cap 512, paired per question, n 1,500 per set per seed:
  - **the ROWS alone** (arm R − the default finetune `ft_D`), multi-hop text (HotpotQA, 10 paragraphs) — .663 vs
    .578 = **+8.5 pt [+6.5, +10.6]** p .000 (187 won / 59 lost) at seed 42; .669 vs .585 = **+8.5 pt [+6.5, +10.5]**
    p .000 (197 / 70) at seed 43.
  - **the CHUNK LIMIT alone** (T-full − arm R) — **+1.1 pt [−0.3, +2.6]** p .168 (s42); **+0.7 pt [−1.1, +2.2]**
    p .485 (s43). The law's pre-written reading (`CAMPAIGN.md:49`) needs rows ≥ +6 pt with the interval above 0 at
    both seeds AND the limit inside ±2 pt: both hold → **the rows carry it**. Pooled over 3,000 question-seed
    pairs: rows +8.5 pt [+7.0, +10.0], limit +0.9 pt [−0.2, +2.0]. Inside multi-hop text it is a bridge-question
    effect (pooled bridge +10.5 pt, comparison +0.5). Jobs **205804** / **205969**.
- **THE MOST USEFUL THING GATE C FOUND: cutting most of a text document away costs almost no answers.** 41.4% of
  the 4,000 text TRAINING rows are cut at the 256-token limit (`expQ/textarm/cpu_204721.out:12`) — yet giving all
  that text back buys +0.9 pt pooled on multi-hop text and +0.3 pt pooled out of domain. *Provisional in one
  respect the verifier named and this line keeps: the 59–71% token-loss band holds for three of the five
  out-of-domain training sources, and the test is training-side, not inference-side.* Posted to the siblings as
  news **n937258**.
- **GATE A PASSES AT BOTH SEEDS (unchanged): tripling the text rows 4,000 → 12,000 buys text accuracy.** Arm W −
  T-full at the same seed: multi-hop text **+3.3 pt [+1.3, +5.2]** p .001 (s42) and **+2.5 pt [+0.9, +4.3]** p .005
  (s43); out-of-domain text +1.1 (s42) and **+2.1 pt [+0.6, +3.6]** (s43). Pooled multi-hop +2.9 pt [+1.6, +4.2].
  Jobs 205797 / 205958.
- **GATE A'S COST, REPORTED AND NOT HIDDEN (unchanged): about 1.5 pt of documents, all of it infographics.** Per
  seed the guard holds as worded (documents −1.4 and −1.6 pt, photographs +0.3 and +1.5); pooled at n 3,000
  documents are **−1.5 pt [−2.8, −0.2]** p .027, entirely infographics (−3.0 pt [−5.4, −0.6], n 1,000).
- **AGAINST THE RECIPE A NEW CHAIN WOULD REPLACE (the default finetune `ft_D`), both seeds, unchanged:** arm W
  gives multi-hop text +12.9 / +11.7 pt, out-of-domain +3.4 / +3.1, documents +0.3 / +0.6 (flat), photographs
  −0.8 / +1.1. **Arm W does NOT meet the campaign's headline target of ≥ +3 pt over `ft_D` on DOCUMENTS**
  (`CAMPAIGN.md:13`) — more text rows buy text, not documents.
- **ARM R SEED 43 and ARM W SEED 43 TRAINED AND HEALTHY (unchanged)** — jobs 205959 (18.1 GPU-h, 499/499 steps =
  31,936 rows) and 205957 (13.4 GPU-h, 624/624 steps = 39,936 rows), both 0 NaN / 0 OOM / 0 traceback, config check
  0 unexpected.
- **GATE B'S PASS MARK IS UNSOUND AND IS WITH THE OWNER** (unchanged, `BLOCKED.md` 1, left byte-for-byte). The same
  recipe at two seeds moves gate B's own 600-question deciding set by **+3.0 pt [+0.2, +5.8]**, SE 1.5, 49 won /
  31 lost, McNemar p .057 (job 206329, CPU, 0 GPU-h). Recommendation on record: the owner's own 2026-12-24 mark
  (two seeds pooled ≥ +2 pt, both positive) on the same set, 0 extra GPU-hours. **This wake's seed-42 read makes
  the question live rather than theoretical: under the written bar gate B already fails, under the recommended bar
  it is still open.**
- **GATE B'S PRECONDITION PASSES AT BOTH SEEDS ON BOTH VERSIONS OF THE SET** (unchanged). Uncompressed decoder minus
  the text arm: 600-question set **+22.5 pt** (s42) / **+25.5 pt** (s43); 450-question annotation twin **+14.7** /
  **+14.4 pt**. Bar ≥ +10 pt. Jobs 205960 / 205961 / 205962.
- **GATE 0 PASSES ON EVERY CHECK (unchanged).** The pairing tool re-derives +9.7 / +9.1 pt, gives +0.000 on a
  self-pair and recovers +18.3 pt uncompressed − default finetune on documents; 41.4% of the text rows are cut at
  256; arm W's rows label 79.0% and its 8,000 NEW rows 76.2–81.2%; arm B's four new sets give 0 images confirmed by
  pixels against all 8 evaluation sets and label 86.0%.
- **THE BUDGET QUESTION IS CLOSED (unchanged)** — owner REQUEST 2026-12-26 01:28: keep the 120 GPU-hours, run arm B,
  drop arm S; `CAMPAIGN.md:22` carries the drop, `campaign.conf:41` reads `CAMP_MAX_CELLS=34`.
- **provisional: the step rate tracks neither machine nor recipe** (the verifier calls the causal reading an
  uncontrolled inference, and the deliverable says so). Arm B's seed-42 cell is this wake's new evidence and makes
  the point sharper, not weaker: it held 84.5–86.7 s/step in all fourteen of its 40-step blocks, while arm R's
  seed-42 cell ran 120–148 then 86–94 s/step on one node with one recipe. The operational consequence stands
  whatever the cause: `--time` is sized from the slowest regime an arm's OWN full cell has shown.

**Read at ONE seed — not a claim yet (`CAMPAIGN.md:52`)**
- **GATE B AT SEED 42: +2.0 pt on the deciding set, free everywhere else.** Arm B = the text arm plus 4,000
  question rows on tables / web pages / app screens / diagrams (36,000 rows, 562 steps = 1 epoch), against T-full
  at the same seed. Jobs 206259 + 206772, paired per question, Qwen3-8B rubric judge, cap 512, PX=1003520:
  - **deciding set** (600 held-out page-type questions, generated): .712 vs .692 = **+2.0 pt [−1.2, +5.0]** p .271
    (56 won / 44 lost).
  - **style check** (the same 600 pages, the collections' own 450 questions): .642 vs .636 = **+0.7 pt
    [−2.7, +3.8]** p .788 (29 / 26). **The two versions agree in sign**, which the law requires of gate B.
  - **all four cost guards pass** (≥ −2 pt, no interval wholly below 0): documents −0.4 pt [−2.3, +1.6],
    photographs −0.3 pt [−1.7, +1.2], out-of-domain text −0.6 pt [−2.5, +1.3], multi-hop text +0.7 pt [−1.3, +2.8].
  - **Against the two bars:** the law's written bar (+3 pt with the interval above 0, both seeds) is **not met at
    seed 42**; the owner's 2026-12-24 mark (two seeds pooled ≥ +2 pt, both positive) is **still open** — seed 42 is
    positive at +2.0.
  - **By page type, reported, deciding nothing:** hierarchical tables (HiTab, n 86) +7.0, diagrams (n 150) +3.3,
    web pages (n 150) +3.3, FinQA tables (n 33) +3.0, app screens (n 150) −0.7 (already at 94% before the change),
    TAT-QA tables (n 31) −12.9. The movement sits where table 2d said the headroom was.
  - **Mean answer length, reported beside:** arm B 12.8 / 25.9 characters on the two page-type sets against T-full's
    12.4 / 29.8 — this arm does **not** write longer answers than its baseline, so the +2.0 pt is not a length
    artefact.
  - **One number recorded so seed 43 can say whether it repeats:** inside out-of-domain text the
    RelationExtraction subset falls −6.0 pt [−10.4, −2.0] p .008 (n 250), the only one of 24 per-source rows
    outside its own noise. It does not move the whole set (−0.6 pt).
  - File `expQ/textarm/gate_b/armB_s42_pairings.txt`.

**Open, and running**
- **Arm B seed 43 — job 206915**, launched 00:30, RUNNING on homer-006, `-p gpu` 1 A100, `--time 29:00:00`.
  562 steps = 35,968 rows = 1 epoch expected in ≈ 13.4 h on its twin's rate, i.e. ending ≈ 14:00 today.
- **Arm B seed 43's gate-B read — job 206916**, PENDING on `afterok:206915`, `--time 2:45:00`,
  `-p gpu-be --exclude='homer-[005-009]'`, `--requeue`. Six sets, argv for argv its seed-42 twin 206772's with only
  the model dir changed, the two DECIDING page-type sets first so a requeue keeps them. **It decides gate B.**

## Owned jobs (jobid | arm | state | elapsed | epoch or rows seen | note)
| job | arm | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 206916 | B, seed 43, gate-B read | PENDING (Dependency) | — | 6 sets: 600 / 450 / 1,500 × 4 | `afterok:206915`, `--time 2:45:00` |
| 206915 | B, seed 43, full | RUNNING `gpu` homer-006 | 2 min | 562 steps = 35,968 rows expected | `--time 29:00:00`, ends ≈ 14:00 today |
| 206772 | B, seed 42, gate-B read | COMPLETED 0:0, `best` | 02:04:36 | 6 sets, 7,050 answers | 2.08 GPU-h; **gate B read at seed 42** |
| 206259 | B, seed 42, full | COMPLETED 0:0, `best` | 13:22:21 | 562 of 562 steps = 35,968 rows | 13.37 GPU-h, `expQ/textarm/ft_B_s42/model` |
| 205959 | R, seed 43, full | COMPLETED 0:0, `best` | 18:08:01 | 499 of 499 steps = 31,936 rows | 18.1 GPU-h |
| 205969 | R, seed 43, gate-C read | COMPLETED 0:0, `best` | 00:48:34 | 2 sets, 3,000 answers | 0.81 GPU-h; **gate C decided** |
| 206202 | B, seed 42, 20-step test | COMPLETED 0:0, `best` | 00:33:28 | 20 steps = 1,280 rows | 0.56 GPU-h; plumbing only |
| 205957 | W, seed 43, full | COMPLETED 0:0, `best` | 13:25:20 | 624 of 624 steps = 39,936 rows | 13.4 GPU-h |
| 205958 | W, seed 43, gate-A read | COMPLETED 0:0, `best` | 01:58:05 | 6 sets, 6,865 answers | 2.0 GPU-h; gate A decided |
| 206329 | bar audit, CPU | COMPLETED 0:0, `best` | seconds | 600 paired questions | 0 GPU-h; seed floor on gate B's set +3.0 pt |
| 206036 | B, teacher labels | COMPLETED 0:0, `best` | 00:36:51 | 4,000 of 4,000 rows | 0.61 GPU-h |
| 205960 / 205961 / 205962 | B precondition | COMPLETED 0:0, `best` | 00:23:45 / 00:23:30 / 00:16:41 | 600 + 450 questions each | 1.07 GPU-h; precondition PASSES |
| 204936 | W, seed 42, full | COMPLETED 0:0, `best` | 13:50:11 | 624 of 624 steps = 39,936 rows | 13.8 GPU-h |
| 205796 | R, seed 42, full (resume) | COMPLETED 0:0, `best` | 03:20:35 | 400 → 499 steps = 31,936 rows | 3.3 GPU-h; whole cell 18.3 GPU-h |
| 205797 | W, seed 42, gate-A read | COMPLETED 0:0, `best` | 02:00:19 | 6 sets, 6,865 answers | 2.0 GPU-h |
| 205804 | R, seed 42, gate-C read | COMPLETED 0:0, `best` | 00:58:10 | 2 sets, 3,000 answers | 1.0 GPU-h |
| 204810 | R, seed 42, full (take 1) | TIMEOUT 0:0, `closed` | 15:00:24 | 439 of 499 steps | superseded by 205796; 1 of 2 allowed relaunches spent |
| 204972 / 204974 / 204973 / 204963 / 204962 | B, gate-0 and set builds | ended, `best` | 26 / 4 / 4 / 2 min, 50 s | 22,600 images; 100 rows; 800 rows; 450 Q; 5,200 rows | 0 pixel matches; 86.0%; 0 failing rows; `gold_pages_shared=0` |
| 204960 / 204934 / 204827 | W, gate 0(d) | ended (`best`, `best`, `closed`) | seconds / 10 s / 2:30 | 4,000 / 12,000 rows | 79.6% / 79.0%; 204827 superseded |
| 204935 / 204809 | 20-step tests, arms W / R | COMPLETED 0:0, `best` | 29:27 / 33:54 | 20 steps = 1,280 rows each | 0.49 GPU-h |
| 204826 | W, teacher labels | COMPLETED 0:0, `best` | 1:31:35 | 12,000 rows | 1.53 GPU-h |
| 204811 / 204723 / 204733 / 204734 / 204721 | G0 prep cells | ended, verdicts recorded | — | — | gate 0 table 1 |

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- **204646 / 204647** — the baseline reads of T-full seeds 42 / 43 on documents, photographs, held-out documents and
  held-out charts. Verdicts recorded with their numbers; the paired table is `docs/textarm_results.md` 2c.
- **204718–204724, 204733, 204734, 204780, 204811–204813, 204823, 204824, 204915, 204916** — gate-0 prep, the arm-B
  trial builds, the annotation-set smoke and the containment measurement, run by the pisco chat under its own label
  with outputs under `expQ/textarm/`. Adopted as evidence.

## Open arms and the next decision for each
| arm | what varies | gate | status this wake |
|---|---|---|---|
| G0 feasibility | — | gate 0(a) stops the campaign on failure | **CLOSED, PASS on every check** |
| R — text cut 1024 → 256 (part c) | `collator_kwargs.compressor_max_length` | gate C vs T-full **and** vs the default finetune | **DECIDED AT BOTH SEEDS: the ROWS carry it** (+8.5 / +8.5 pt rows, +1.1 / +0.7 pt limit). Arm closed |
| W — text rows 4,000 → 12,000 (part a) | the text rows (+ a 4.9% label refresh of the shared 4,000) | gate A vs T-full, same seed | **DECIDED, PASS at both seeds** (+3.3 / +2.5 pt multi-hop text). Flat on documents vs `ft_D`; −1.5 pt pooled vs T-full, all infographics |
| B — +4,000 page-type rows (part b) | the new rows | gate B on the 600-question held-out new-type set | **seed 42 READ: +2.0 pt [−1.2, +5.0], style check agrees in sign, all four cost guards pass. Seed 43 TRAINING** (206915 + 206916). Its bar is the one open owner question |
| S — same-size twin | total rows back to 32,000 | gate S | **DROPPED by the owner 2026-12-26**; its question is parked, not answered |

## Health evidence this wake (numbers, not adjectives)
- Both cells read from their own logs, not from a verdict: `grep -c -iE 'nan|out of memory|Traceback'` returns
  **0** in `ft_ta_206259.out`; config check `6 difference(s), 0 unexpected -> OK` at `:102`; the final progress line
  is `562/562 [13:20:17, 85.44s/it]`; per-step deltas by 40-step block run 84.5 to 86.7 s/step with the only spikes
  at the five checkpoint writes (max single-step 141 s at step 101).
- Read 206772: six `eval_seq set N rc=0` (`eval_seq_206772.out:743,1313,3035,4757,6495,8213`), `unparseable: 0` six
  times, **0** matches for `exceeds`, 0 OOM / traceback, every row judged (600 / 450 / 1,500 ×4), 0 empty answers of
  7,050, 5 over 1,200 characters.
- The baseline of every pairing is a file already on disk (`expQ/firstshot/ft_Tfull_s42/eval/`), read with the same
  judge model and prompt as arm B — `paired_judge.py` refuses a mismatch and did not complain; it reported
  `n: A …, B …, paired …` equal on all six sets.
- **Spend: about 92 GPU-h of 120 done, about 15 running or queued, ≈ 107 projected** of 120.
- **Cells: 34 launched of CAMP_MAX_CELLS=34 — the counter is now exactly consumed.** A pre-authorised relaunch of a
  failed cell would need a cap raise only the owner can make (flagged below). Submissions this wake: **2 of 3**.

## Alerts handled this wake
- None. No ALERT, no REQUEST, no GATE. The verifier's last pass marked 13 claims supported, 5 provisional, **0
  unsupported**; of its five provisional items, two are retained verbatim as provisional here (the step rate, the
  token-loss band), one is now resolved (job 206772 has landed and its numbers are above), and two (gate C's
  "rows" limb also carrying 62 extra optimizer steps, and the single-seed answer lengths) are stated with that
  limitation in the deliverable and in the gate-C ledger entry.

## Law changes this wake
- None. No rule added, relaxed or removed; `campaign.conf` untouched. `CAMPAIGN.md:154`'s third prediction
  ("arm B moves documents by less than +3 pt because the page types it adds are not in any evaluation set, and its
  real value is the guard reading") is **on track at seed 42 and will be marked when seed 43 lands**: documents
  moved −0.4 pt.

## Deliverable
- `docs/textarm_results.md` rewritten: **new table 2f** carries gate B at seed 42 (six sets, per-page-type split,
  both bars, mean answer length, health), the header and the parts table say where part (b) stands, table 3 and the
  spend paragraph are updated, and the operational note now carries arm B's counter-case (a cell with no slow
  regime at all).
- `expmon display --exp textarm` refreshed (34 run rows; it still prints "0 results" — `expmon results` has no row
  for this campaign, gripe `a95163a1` already carries it).
- **Nothing posted to the siblings this wake**: a one-seed read is not something they can build on. The gate-B
  result goes to `passes`, `textonly` and `textslots` as news the moment seed 43 lands.

## Blockers / needs the owner
- **`BLOCKED.md` 1 — gate B's pass mark** (unchanged, left byte-for-byte). It is now the live question: at seed 42
  arm B gives +2.0 pt, so under the law's written bar (+3 pt with the interval above 0 at both seeds) gate B has
  already failed, and under the owner's own 2026-12-24 mark (two seeds pooled ≥ +2 pt, both positive) it is still
  open and seed 43 decides it. Recommendation unchanged, 0 extra GPU-hours.
- **Not a question yet:** the cell counter is now exactly consumed (34 of 34), so if either arm-B seed-43 cell fails
  the pre-authorised relaunch would need `CAMP_MAX_CELLS` raised — a campaign.conf change only the owner can make.
  Nothing is lost while the cells run.

## What the next wake does, in order
1. **When job 206916 lands (≈ 17:00 today): read gate B at seed 43.** Health first (every row judged,
   `judge_unparseable` 0, 0 `exceeds` in the LOG, answers at the cap, mean answer length), then pair arm B s43
   against `expQ/firstshot/ft_Tfull_s43/eval/` on BOTH versions of the held-out page-type set plus the four cost
   guards, teeing into `expQ/textarm/gate_b/armB_s43_pairings.txt`.
2. **Build the pooled two-seed read the owner's mark is stated in** — concatenate the two seeds' result files with
   each record id namespaced `…#s42` / `…#s43` before `paired_judge.py`, exactly as `gate_a/pool_*` and
   `gate_c/pool_*` were built, into `expQ/textarm/gate_b/pool_{B,Tfull}_{pagetype,annot}.json`. It is a required
   column of the deliverable and costs 0 GPU-hours.
3. **Decide gate B under both bars and say so in both words**: the written bar's verdict and the recommended
   pooled bar's verdict, side by side, since the owner has not yet chosen. Then `expmon verdict`, the point
   `gates-read-both-seeds` → 3/3, `docs/textarm_results.md` rewritten whole, `expmon display`, and
   `expmon handoff tell` to `passes`, `textonly` and `textslots`.
4. **Then the campaign's stop rule is met** (`CAMPAIGN.md:100`: gates C, A and B each read at both seeds). The next
   wake after that writes the opt-in hand-off the law requires — arm W and, if it passes, arm B as **two separate**
   candidate default finetune sets, with the plain-words statement that **no cell trained the two additions
   together** — then `expmon campaign report`, `retro`, the retro gripe, and `expmon campaign standby`.

**NEXT written this wake:** `wake-when job:206916 max 20h` + `full`. The wait is on arm B's seed-43 read alone: its
finetune needs ≈ 13.4 h on its twin's measured rate and the read ≈ 2 h, so the condition should fire around 17:00
today; the 20 h ceiling covers a slow queue and a slow regime. If the finetune fails instead, the chained read
leaves the queue too and the same condition fires. The step after this wait needs the pinned model: the campaign's
last gate verdict.
