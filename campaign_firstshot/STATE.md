# STATE — campaign firstshot   (rewritten WHOLESALE by every LLM wake; never append)

Wake 4 — 2026-12-14 18:10 (woken by the owner's REQUEST, an ALERT and the end of the 33-h pace hold).
Everything below is re-derivable from `expmon grid firstshot`, the job logs named, and the saved outputs named.

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **The owner's REQUEST of 17:47 is executed in both its parts, and the file is deleted.**
  (1) *HotpotQA regime fix.* `eval_data/text_hotpotqa_1500` carries **10 paragraphs per question**; the
  reads of jobs 196756 / 196757 / 196773 used the law's `TOPK=4`, which cuts the gold paragraph. Those
  three HotpotQA files now carry the verdict **invalid regime, not a finding** (uncompressed **.3833** at
  TOPK 4 against **.752** recorded at TOPK 10; controls .4460 / .4513). HotpotQA re-reads at `TOPK=10
  CML=4096 MNT=512 PX=1003520` are launched for `ft_P_s42` (**198529**), `ft_P_s43` (**198530**) and the
  uncompressed decoder (**198531**); they write new `_k10_` files and overwrite nothing. CAMPAIGN.md:10
  is amended so TOPK=10 is the regime for every HotpotQA read of this campaign; held-out documents and
  charts stay at TOPK=4 (they really carry 4 pages per question). (2) *Proceed to gate 1* — done, below.
- **Arm D, the new stage 2, is finished and healthy (job 196755, verdict `best`).** 2,489 / 2,489 steps =
  **159,296 rows = 1 epoch**, COMPLETED 0:0 in 31 h 57 m on homer-013, exit 0, **0 NaN** in 278 logged
  loss points. Last-10 loss **.856** against the control P's **.840** (whole-run .9327 vs .9296).
  Realised task mix summed over the 4 dataloader workers (143,398 draws): text **.517** / image-AE
  **.208** / image-continuation **.046** / describe **.137** / find **.092** against the plan
  .50 / .20 / .05 / .15 / .10 — **every task inside 1.7 pt** of plan, far inside the 5-pt bar. The
  control's own describe→transcribe fallback is visible in its log and absent here, as the data intends
  (control describe .096 and AE .283; on PDF pages control describe .071 vs arm D .142). Model at
  `expQ/firstshot/D/model`, `config.json` byte-identical to the control's. Derivation:
  `expQ/firstshot/gate1_tools/armD_health.txt`.
- **The recorded no-compression ceiling stands under today's code; nothing is regenerated** (job 196772,
  verdict closed). First 100 document questions re-read in base mode: judge **.7900 = the recorded
  file's own first-100 .7900**, 100 / 100 query ids aligned, **100 / 100 judge verdicts identical**,
  95 / 100 answer strings identical (5 greedy-generation jitters, none changed its verdict). So gate 2
  keeps **.824 documents / .707 photos / .807 text** (job 195855) as the ceiling.
- **The two sets nobody had ever scored now have a floor and a ceiling** (jobs 196756 / 196757 / 196773,
  all COMPLETED 0:0, every row judged, `judge_unparseable` 0). Held-out documents (365 Q): controls
  **.6301 (s42) / .6055 (s43)**, uncompressed **.7918**. Held-out charts (500 Q): controls **.3340 /
  .3460**, uncompressed **.5420**. Charts are by far the weakest thing these slots do — and a third of
  the new training rows are chart-like, so that is the set with the most to prove.

**Open, and running**
- **Gate 1 — does a new slot keep more of a page?** Three cells launched this wake, each holding **both**
  arm D and the control P in ONE job on ONE node (the law's rule; a same-model re-read on another node
  moves by up to 4 pt at n 100): **198524** eval gold pages `mm_docqa_1500_1m` 120/source, n 360 — the
  **+3-pt bar set**; **198525** held-out dense PDF pages, n 100 — the **guard**; **198526** the five new
  page types, n 267 — reported, never gating. All three PENDING on `gpu-be` (1 free GPU cluster-wide).
- **HotpotQA at the right regime** — 198529 / 198530 / 198531, PENDING on `gpu-be`.
- Everything after gate 1 waits on it: the law puts gate 1 **before any finetune**, so arm A's two
  finetunes are not chained onto arm D.

## Owned jobs (jobid | arm | state | note)
| job | arm / cell | state | note |
|---|---|---|---|
| 198524 | **gate 1, bar set** — arm D + control P, eval gold pages, n 360 | PENDING gpu-be | `--time 8:45:00` = 2 × 1:27 measured (194828) × 3; pairs with `expQ/rebuild/recall/ref_docqa.json` |
| 198525 | **gate 1, guard** — arm D + control P, held-out dense PDF pages, n 100 | PENDING gpu-be | `--time 4:15:00` = 2 × 0:41 (194827) × 3; control recorded .777 |
| 198526 | **gate 1, reported** — arm D + control P, new page types, n 267 | PENDING gpu-be | `--time 4:45:00` = 1:34 for 2 models (196449) × 3; control recorded .629 pooled |
| 198529 | ctl — `ft_P_s42` HotpotQA at TOPK=10 | PENDING gpu-be | REQUEST launch; new `_k10_` file |
| 198530 | ctl — `ft_P_s43` HotpotQA at TOPK=10 | PENDING gpu-be | REQUEST launch; new `_k10_` file |
| 198531 | ctl — uncompressed decoder HotpotQA at TOPK=10 | PENDING gpu-be | REQUEST launch; gate 3's known positive |
| 196755 | **D — the new stage 2** | closed `best` | 2,489/2,489 steps, exit 0, health PASS on every bar (above) |
| 196772 | no-compression identity probe, 100 document questions | closed | recorded ceiling stands |
| 196756 | ctl — `ft_P_s42`, held-out documents + charts + HotpotQA | closed | held-out numbers valid; its HotpotQA file invalid regime |
| 196757 | ctl — `ft_P_s43`, same three sets | closed | idem |
| 196773 | uncompressed decoder, same three sets | closed | idem |
| 196714 / 196715 | ctl re-reads, three house sets, both seeds | closed | identity PASS, 9,000 / 9,000 answers and verdicts |
| 196713 | D_smoke — gate 0(d) | closed | PASS |
| 196767 | first submission of the identity probe | CANCELLED unstarted | log path; resubmitted as 196772 |

**This campaign's own cells: 15 of CAMP_MAX_CELLS 35.** (The brief's "51 runs under --exp firstshot"
counts the pisco chat's 42 adopted data-build cells, all closed "not a campaign cell".)

## Adopted jobs (found in this project, not launched by the campaign — never killed, never duplicated)
- 42 closed data-build cells of the pisco chat under this label (196098 … 196583). None running.
- Live sibling jobs, never touched: `longread` 198495, `qmem` 198502 / 198503 / 198504, `qcomp` 198480 /
  198481 / 198493 / 198494, 198489 / 198490 / 198425 (other chats), daemon 195708.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | **PASS, closed** (a, b, c, d) | none |
| D — the new stage 2 | **done, health PASS** (196755) | none; it is gate 1's and arm A's start model |
| gate 1 — page word recall D − P | 3 cells running | when all three end: `python3 -I scripts/longdoc/recall_pair.py --ref <ref> --a expQ/firstshot/recall/p2_<set>.json --b expQ/firstshot/recall/d_<set>.json` (prints B − A = D − P), `tee` into `expQ/firstshot/gate1_tools/`; read the bar (+3 pt, CI above 0) on n 360, the guard on n 100, report the new types |
| A — two finetunes from D | waits on gate 1 | `scripts/firstshot/ft_fs.sbatch 42` and `43`, start `expQ/firstshot/D/model`, 437 steps = 28,000 rows = 1 epoch each; ≈ 10.8 h per seed; CAMP_MAX_TRAIN 2 allows both at once |
| control reads, never-scored sets | **done** | none |
| control reads, HotpotQA | re-reading at TOPK=10 | read 198529 / 198530 / 198531 when they end |
| no-compression ceiling | **settled** | none |
| T-full / T-frozen | behind the owner checkpoint, after gates 1 and 2 | launchers `ft_T.sbatch`, `build_init_fs.sbatch` still to write |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: no ✗ line of this campaign. Disk 3.3 T free (floor 200 G). Free GPUs at launch: 1 in
  `gpu-be`, so all six new cells are queued, not running.
- Six submissions: three gate-1 cells (the cap, CAMP_MAX_SUBMIT_PER_WAKE 3) and three HotpotQA re-reads
  that the owner's REQUEST ordered (REQUEST launches sit outside that cap).
- `--time` from measurement, never a guess — every figure is in the job table above.
- Code md5s of every cell launched this wake: `eval_mm_4b.sh` b46cb720, `scripts/eval_mm_docqa.py`
  ef3c2b35, `scripts/judge_mm_docqa.py` 02bc8748, `scripts/paired_judge.py` b1b5135d, `pisco/model.py`
  2a1cc007, `pisco/mm_collator.py` 5a8bb256, `scripts/longdoc/mem_recall.py` 9f241620 (= job 196449, so
  the recall reads are code-identical to the recorded ones), `scripts/longdoc/recall_pair.py` ea4a6bcd,
  `scripts/firstshot/recall.sbatch` ca2c425b, `scripts/longdoc/eval_seq.sbatch` a0a2a212,
  `scripts/longdoc/eval_mnt.sbatch` 900ddc3e; git 428feb5. **No code was written or patched this wake**
  (the only edits are `campaign_firstshot/` and `docs/firstshot_results.md`), so no `--after-commit`.
- Spend: **≈ 38.9 GPU-h used** of round 1's 85 — arm D 32.0 (its line is 40), the gate-0 smoke 0.4, the
  control / ceiling reads 4.9 (its line is 8). This wake adds ≈ 6.0 h of gate-1 recall (line 8) and
  ≈ 2.0 h of HotpotQA re-reads, so round 1 projects to ≈ 73 of 85 once arm A (22 + 6) runs. Inside budget.
- Verifier's one downgrade from wake 3 is cleared by its own evidence: the "merge is inert" bullet is now
  carried by the two headline checks the verifier re-derived itself (identical judge accuracy and
  identical verdicts in the jsons) plus `expQ/firstshot/gate1_tools/ctl_rereads_vs_recorded.txt`; the
  wake-written comparator that had no planted-mismatch control is **not** relied on anywhere above.

## Blockers / needs the owner
- **None.** BLOCKED.md is absent. REQUEST and ALERT are deleted (both handled this wake); the empty
  `GATE` file left by the tick at 17:47 carried no instruction and is deleted so it stops re-waking.
- The next owner checkpoint is the one the law fixes: **before arm T**, after gates 1 and 2.
- No guard refusal this wake.
- Two gripes filed, both as a +1 of an open report: `2655b5de` (`expmon display --exp firstshot` still
  writes "0 table rows from 0 runs" while the grid holds 51 runs, 10 verdicts and 6 probes — this
  campaign's named default deliverable has shipped blank four wakes running) and `8ca651c1` (a weekly
  pace hold suppressed 49 ticks for 24.9 h **after** the campaign's only training had finished: a
  finished training should break a pace hold).
