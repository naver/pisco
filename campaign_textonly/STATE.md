# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 8 · 2026-12-26 03:40 · model claude-opus-5 · reason: the owner's REQUEST (+ the GATE it touches) · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**This wake was woken by the owner, not by a result: he asked every campaign to check its pass bars against the
literature. The answer for this campaign is that the LEVEL of its bar is right and the SHAPE of it is not. Level:
the PISCO paper (Findings of ACL 2025, Table 2) gains 7 points for a whole method change and loses 0 to 3 points
to compression, and this project's own winning changes have landed between +2 and +5 points — so a 2-point bar is
not above what a sound change gains. Shape: the bar demands those 2 points TWICE, once at each training seed, and
with the measured noise of this instrument (bootstrap SE 0.9 points per seed) a change that truly wins 2 points
clears a double 2-point hurdle only about one time in four. Pooling the two seeds into one 3,000-question test at
the same 2-point level takes that to about one in two, and a true 3-point change from 3-in-4 to 9-in-10, at 0
GPU-hours and no change to any read. That is now ONE question to the owner in BLOCKED.md with the paper tables,
this project's past gains and the pass rates; the law stands as written until he answers, and it changes nothing
about gate 1, whose two differences are 16x above the bar and 4x below it. Meanwhile the campaign kept running:
the read of the text-pretraining rung at seed 43 and round 2's first cell (the 28,000-row finetune) are both
queued behind the training that ends at about 06:30. Nothing else needs the owner.**

**Settled**
- **The owner's REQUEST of 2026-12-26 03:09 is EXECUTED** (bar check against the literature) and deleted. Sources
  read: the PISCO paper (Louis, Déjean & Clinchant, *Findings of ACL 2025*, arXiv 2501.16075) — Table 2
  (uncompressed → PISCO 0 to −3 pt; COCOM → PISCO +7 pt at the same x16 rate; xRAG → PISCO +24 pt at x128; rate
  x16 → x128 −4 pt) and Section 4.3 ("Pretraining has little benefits … not useful at 450k samples", no number
  printed, the figures carry it); this project's own paired results (slotcheck +5.0 pt, rebuild +3.3 / +2.1 pt,
  qv +2.6 / +0.7 pt, firstshot −0.9 / 0.0 pt); and the noise measured in this campaign's own files (SE 0.9 pt,
  95% half-width ±1.7 to ±1.8 pt at n 1,500 paired per seed; ±1.25 pt pooled over two seeds). Verdict written in
  BLOCKED.md: **the +2 pt level is sound, the "at BOTH seeds" shape is not** (pass rate 25% for a true +2 pt
  change, 75% for a true +3 pt). No bar was changed by the wake, no gate was re-judged.
- **Arm F seed 43's read has its first part on disk — one-chunk MRQA .4000** (`expQ/textonly/ft_F_s43/eval/
  mm_docqa_pisco_px1003520_cml4096_mnt512_text_mrqa_ood_1500.json`, judge line `expQ/longdoc/eval_seq_206225.out:
  1729`), against seed 42's .3767: **arm F's collapse replicates at the second seed**. Per source, the same
  pattern as seed 42: DuoRC .096, RACE .152 against TextbookQA .744, BioASQ .684. The other two parts are
  re-running (see below); no gate-1 claim is made until all three land.
- **Both of round 1's remaining trainings are on track** — arm S1 seed 43 (job 206056) at **530 / 781 steps**
  (67,840 rows seen of 99,936 = 0.68 epoch) at 39.96 s/it, and arm S2 seed 43 (job 206228) at **127 / 781**
  (16,256 rows) at 39.72 s/it; 0 NaN, 0 OOM, 0 traceback in either log. The measured cost now holds across six
  cells at 39.7 to 40.8 s/step.
- `provisional:` **GATE 1's FIRST DECIDING DIFFERENCE, seed 42 only — S1 − F** (the verifier downgraded it for
  resting on one seed where the law demands both): chunked MRQA **+33.5 pt** [+30.7, +36.4] p .000, 577 won / 74
  lost; HotpotQA **+41.5 pt** [+38.7, +44.4] p .000, 687 / 64; n 1,500 paired per set. Jobs 205741 + 205955,
  file `expQ/textonly/gate1/gate1_s42_S1_pairings.txt`. With arm S2 in place of S1: +33.9 and +42.0 pt.
- `provisional:` **GATE 1's SECOND DECIDING DIFFERENCE, seed 42 only — S2 − S1** (same downgrade): chunked MRQA
  **+0.4 pt** [−1.3, +2.1] p .705 (90 / 84); HotpotQA **+0.5 pt** [−1.3, +2.2] p .646 (89 / 82); no question
  source beyond ±1.6 pt. Inside the law's ±2 pt band → "no difference registered at n 1,500" at this seed.
  Jobs 205740 + 206055 against 205120 + 205955, file `gate1_s42_S2_pairings.txt`.
- `provisional:` **both 100,000-row rungs beat the project's previous best text model on HotpotQA** (one seed,
  and `ft_Tfull_s42` differs from these rungs in start weights, training set and stage set at once): S2 −
  `ft_Tfull_s42` **+3.8 pt** [+1.3, +6.4] p .004, S1 − `ft_Tfull_s42` **+3.3 pt** [+0.9, +5.8] p .011. On chunked
  MRQA both are level with the page-trained models (−1.0 / +1.7 and −1.4 / +1.3, all ns).
- `provisional:` **the law's second written prediction reads CONFIRMED at seed 42** (it predicted "S2 − S1 inside
  ±2 pt at both seeds"; measured +0.4 / +0.5 pt at seed 42 — the wording asks for both seeds, so the marking in
  `CAMPAIGN.md:164` is not final). Its first prediction stays marked **WRONG** (predicted arm F 3 to 8 pt under
  S1; measured 33.5 pt under).
- `provisional:` **where arm F fails** (chunked MRQA by source, 250 questions each, seed 42, no replicate read
  yet): DuoRC .096 and RACE .160 — the sources that need the passage — against TextbookQA .712 and BioASQ .660,
  where the decoder can answer from its own knowledge; arms S1 and S2 repair exactly those (DuoRC .552 / .568,
  RACE .528 / .532). Arm F has no floor read of its own (the law funds one only for gate 3's reference cell).
- **The gap to the uncompressed decoder is paired per question, n 1,500 each, all p .000**: uncompressed − S1
  seed 42 chunked MRQA **+9.3 pt** [+7.1, +11.7], one chunk +8.9, HotpotQA **+10.4** [+8.1, +12.7]; uncompressed
  − S2 seed 42 chunked MRQA **+8.9** [+6.7, +11.2], one chunk +7.7, HotpotQA **+9.9** [+7.5, +12.3]. The owner's
  2-pt good-enough bar is met by no rung (`expQ/textonly/gate1/gate1_s42_gap_to_uncompressed.txt`).
- **The read regime is not a confound** (with its control): chunked minus one-chunk MRQA is +0.1 pt (arm F,
  p .902) and −0.5 pt (arm S1, p .621), while the July text-only model the test must register gives +8.8 pt
  [+6.7, +10.9] p .000 (`chunk_regime_paired.txt`).
- **Gate 0 stays closed in full** (wake 3): 0(a) the instrument re-derives +9.7 / +9.1 pt, gives 0.000 on a
  self-pair and recovers +9.5 / +23.4 pt; 0(b) the published finetune set shares **0.13%** of MRQA's questions
  and 0.00% of HotpotQA's (job 204838); 0(c) build + answers pass (204967 / 205058); 0(d) the deciding chunked
  MRQA read registers **+2.7 pt** [+0.9, +4.5] (job 204966).

**Open, and running** (5 cells; 2 of 2 submissions used this wake)
- **Arm S1 seed 43 — job 206056**, RUNNING on homer-006, 530 / 781 steps, ends ≈ **06:30**. It is the hinge of
  BOTH of gate 1's seed-43 differences.
- **Its three-part read — job 206339, launched this wake**, PENDING on `--dependency afterok:206056`, so it
  starts the minute that finetune ends and cannot run if the cell fails. Same nine settings as reads 205741 /
  205955 / 206055 / 206225, only the model path differs; `-p gpu-be -x homer-[005-009] --requeue --time 5:00:00`.
- **Arm S2 seed 43 — job 206228**, RUNNING on homer-006, 127 / 781 steps, ends ≈ **10:50**.
- **Arm F seed 43's read — job 206225**, **PREEMPTED on `gpu-be` at ≈ 03:40, requeued, and RUNNING again by 03:50** (checked with `expmon
  check`: OK). Its part 1 is finished and will not be re-run: `expQ/textonly/ft_F_s43/eval/.done/` holds this job's
  `*.gen` and `*.judge` markers for the one-chunk MRQA set, which `scripts/longdoc/eval_seq.sbatch` skips on
  resume. Parts 2 (chunked MRQA, the deciding read) and 3 (HotpotQA) re-run from the start; ≈ 2.3 h inside the
  fresh `--time 5:00:00`. No action: `--requeue` is the law's own line for a read on `gpu-be`.
- **Round 2's first cell — arm Z28 seed 42 (28,000 rows), job 206340, launched this wake**, PENDING on
  `--dependency afterany:206056` so trainings in flight never exceed CAMP_MAX_TRAIN=2; `-p gpu --time 3:10:00`
  (218 steps × 41.05 s/step measured × 1.25), 218 steps × 128 = 27,936 rows = 1 epoch. Round 2 needs no owner
  checkpoint (`CAMPAIGN.md:70`).
- Trainings in flight **2 of 2** (206056, 206228; 206340 waits behind 206056).

**Not started:** the read of S2 s43, arm L (lr 2e-5) at both seeds, Z28 seed 43 and their reads (round 2),
Z500 (round 3, behind the owner checkpoint).

## Owned jobs (jobid | arm | state | elapsed | progress | note)
| job | arm / cell | state | elapsed at 03:45 | progress | note |
|---|---|---|---|---|---|
| 205119 | arm F seed 42, full cell | ended COMPLETED 0:0, `best` | 8:38:06 | 781 / 781 steps | 8.64 GPU-h |
| 205741 | read of arm F seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:27:15 | 3 / 3 parts | 3.45 GPU-h; .3780 / .3767 / .2927 |
| 205120 | arm S1 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:40:21 | 781 / 781 steps | 8.67 GPU-h |
| 205955 | read of arm S1 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:26:16 | 3 / 3 parts | 3.44 GPU-h; .7133 / .7180 / .7080 |
| 205740 | arm S2 seed 42, full cell | ended COMPLETED 0:0, `best` | 8:45:32 | 781 / 781 steps | 8.76 GPU-h |
| 206055 | read of arm S2 seed 42 (3 parts) | ended COMPLETED 0:0, `best` | 3:13:12 | 3 / 3 parts | 3.22 GPU-h; .7173 / .7300 / .7127 |
| 205956 | arm F seed 43, full cell | ended COMPLETED 0:0, `best` | 8:54:19 | 781 / 781 steps | 8.91 GPU-h |
| 206225 | read of arm F seed 43 (3 parts) | **requeued after preemption, RUNNING again** | restarted 03:50 | **1 / 3 parts kept** | one-chunk MRQA **.4000** on disk |
| 206056 | arm S1 seed 43, full cell | RUNNING homer-006 | 6:04 | 530 / 781 steps | ends ≈ 06:30 |
| 206228 | arm S2 seed 43, full cell | RUNNING homer-006 | 1:36 | 127 / 781 steps | ends ≈ 10:50 |
| 206339 | **read of arm S1 seed 43** (3 parts) | **launched this wake**, PENDING (Dependency) | — | 0 / 3 parts | `afterok:206056`, `-p gpu-be --time 5:00:00` |
| 206340 | **arm Z28 seed 42**, full cell (28,000 rows) | **launched this wake**, PENDING (Dependency) | — | 0 / 218 steps | `afterany:206056`, `-p gpu --time 3:10:00` |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** the overlap count of gate 0(b) · **204840 / 204844** the pisco chat's 10-step build smokes ·
  **204832–204837** its CPU config resolutions · **204855** the 50-row `LIMIT` read of the arm-F smoke ·
  **204778 / 204871 / 204868 / 204696 / 204874 / 204875** the reference reads and the floors the law adopts.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) (b) (c) (d) all PASS — closed | nothing |
| F no pretraining, s42 | trained and READ: .3780 / .3767 / .2927 | nothing at this seed |
| F no pretraining, s43 | trained (205956); read requeued after preemption, **1 of 3 parts kept (.4000)** | when 206225 ends: health list on the three files, then pair S1 − F at seed 43 once 206339 lands |
| S1 text pretraining, s42 | trained and READ: .7133 / .7180 / .7080 | nothing at this seed |
| S1 text pretraining, s43 | training (206056), 530 / 781; read 206339 chained | health list at ≈ 06:30; the read then runs by itself |
| S2 page pretraining, s42 | trained and READ: .7173 / .7300 / .7127 | nothing at this seed |
| S2 page pretraining, s43 | training (206228), 127 / 781 | health list ≈ 10:50, then its three-part read (closes gate 1's second difference at both seeds) |
| Z28 28,000 rows, s42 | **launched (206340)**, starts ≈ 06:30 | health list, then its read; gate 2's first difference is S2(100k) − Z28 |
| Z28 s43 · L lr 2e-5 (both seeds) | not started | after Z28 s42's read, two at a time within CAMP_MAX_TRAIN=2 |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h; the law's recommendation will be option (ii) unless seed 43 overturns gate 1's first difference |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: **0 ✗ lines for this campaign** (the brief's other ✗ lines belong to siblings).
- Spend: **46.2 of 185 GPU-h** on finished cells; about **21 more in flight** (206056 ≈ 8.7 of which 6.1 spent,
  206228 ≈ 8.8, 206225 ≈ 3.3 of which the preempted 1.5 h is lost except part 1) and **2.5** booked for Z28.
  **Cells 16 of 30** (14 before this wake + 206339 + 206340).
- Submissions this wake **2 of 2**; trainings in flight **2 of CAMP_MAX_TRAIN=2**.
- Capacity at launch: `gpucap land a100 1` printed `VERDICT: yes — 2 free node(s)`, gpu QOS 6 of 8 used; the
  training went to `gpu`, the read to `gpu-be`, as the law requires. Disk 831 G free (floor 200 G).
- Both new jobs are chained to 206056, so neither can run before it ends and neither needed `--after-commit`
  (no code was written this wake).
- Deliverable `docs/textonly_reference.md` unchanged — no gate decided this wake; `expmon display --exp textonly`
  refreshed.

**Verifier findings of wake 7 (9 supported, 5 provisional, 0 unsupported) and what this wake did.** All five
downgrades were "one seed where the law demands both" or "an outside model differing in more than one factor";
each is now written with a `provisional:` prefix above, and none was upgraded. The two slips it found are fixed
here: the md5 count is **six** (not five) eval-code md5s printed by a read, and the slots-per-question figures
belong to each read part in the order the log prints them.

## Blockers / needs the owner
**ONE question, in BLOCKED.md: should the +2-point pass bar of gates 1 and 2 be read on the two seeds pooled
(3,000 questions) instead of at each seed separately?** Written because the owner's REQUEST asked for it and
forbids the wake to change a bar itself. Cost of the recommended option: **0 GPU-hours**; it weakens no judge,
no guard and no hard rule, and restores two lines of `CAMPAIGN.md` if undone. It does **not** hold up gate 1
(both measured differences read the same way under either form) — it matters for gate 2, whose first cell was
launched this wake. The law stands as written until the owner answers; any gate closing meanwhile is reported
under both readings.

## What the next wake does
1. **Health-list arm S1 seed 43 (job 206056)** when it ends ≈ 06:30: 781 steps = 99,936 rows = 1 epoch, 0 NaN,
   0 OOM, 0 traceback, config check 0 unexpected, last-10 loss below the run's own first point. Its read (206339)
   and round 2's first cell (206340) start by themselves; confirm both left PENDING.
2. **Record arm F seed 43's read (job 206225)** when it ends: three files under `expQ/textonly/ft_F_s43/eval/`,
   1,500 rows judged each, `judge_unparseable` 0, 0 `exceeds` in the log, six eval-code md5s equal to 204778's.
   Part 1 is already read (.4000).
3. **Do not pair gate 1 at seed 43 until 206339 lands** — S1 − F needs both reads; S2 − S1 needs 206228's read
   as well (S2 s43 ends ≈ 10:50).
4. If the owner has answered the bar question, apply his words exactly and re-read the closed gates under the
   chosen form; if not, keep both readings in every table.
