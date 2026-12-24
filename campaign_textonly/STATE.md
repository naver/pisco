# STATE — campaign textonly   (rewritten WHOLESALE by every LLM wake; never append)

Wake 1 · 2026-12-25 01:34 · model claude-opus-5 · reason: first wake · window to 2027-03-24
Question: on plain text only, which training steps does a compressed model need to answer as well as the
uncompressed decoder, and how large must the question finetune be?

## TL;DR — where this leaves the question (readable as an email)

**Settled**
- **Gate 0(a), the stopper, PASSES — the campaign may decide things.** On files already on disk, paired per
  question at n 1,500 each, 0 GPU-h: the extra-text-rows finetune minus the default finetune on HotpotQA
  re-derives **+9.7 pt** at seed 42 and **+9.1 pt** at seed 43 (recorded +9.7 / +9.1, difference 0.0 pt, tolerance
  ±0.1); a file paired with itself gives exactly **+0.000** with 0 discordant questions; the uncompressed decoder
  minus the default finetune recovers **+9.5 pt** on MRQA (bar ≥ +5) and **+23.4 pt** on HotpotQA (bar ≥ +10).
  Evidence `expQ/textonly/gate0/instrument.txt`, git b793a96, no job (CPU, login node, hard rule 9).
- **Gate 0(b) PASSES, adopted from job 204838 — no cell spent.** The published finetune set
  (`maxoul/pisco_finetuning_data`, **453,023 rows**) shares at most **2 of 1,500 questions (0.13%)** with MRQA at
  every size (28,000 / 100,000 / whole set), **0.00%** with HotpotQA and **0.00%** with `longdoc_text_1500`.
  Bar for "record as a limit and train on the set as published" is 1%, the stop bar 10%: both clear by a wide
  margin, and `longdoc_text_1500` is therefore available as the PROMISING repeat set.
- **The read path is unchanged since the reference job 204778.** All seven eval-code md5s match that job's log
  (eval_seq `a0a2a212`, eval_mnt `900ddc3e`, eval_mm_4b `b46cb720`, eval_mm_docqa `ef3c2b35`, judge_mm_docqa
  `02bc8748`, paired_judge `b1b5135d`, model.py `2a1cc007`), so new reads pair with the recorded ones.

**Open, and running** (both launched this wake, both RUNNING on homer-019, partition gpu-be)
- **Gate 0(c) — is the no-pretraining path alive?** Job **204967**, arm F seed 42, 20 build steps from no start
  checkpoint, ≈ 0.4 GPU-h. Decides whether arm F (18 + 2 GPU-h) runs at all; its model then feeds the 50-row
  `LIMIT` read that closes the gate. On track: the pisco chat's 10-step twin (job 204840) exited 0 with the
  config check at 14 differences / 0 unexpected and a saved model, and its `LIMIT` read (job 204855) returned
  50 of 50 judged answers, 0 unparseable.
- **Gate 0(d) — does the deciding MRQA read see a known training difference?** Job **204966**, the
  extra-text-rows finetune read on MRQA in **256-token chunks** (`CML=256 CHUNK=1`), ≈ 0.3 GPU-h. Its partner
  in that regime is already on disk (default finetune .701, job 204868). The one-chunk version of this
  difference is +2.3 pt [+0.5, +4.1] at seed 42; if the chunked CI is above 0, gates 1 and 2 read MRQA as
  written, otherwise the owner gets one question and no MRQA gate closes before the answer.

**Not started:** every training cell. Round 1 (arms F, S1, S2 at 18 + 2 GPU-h each) begins once gate 0 is
complete — the law runs gate 0 ALONE, before any training cell.

## Owned jobs (jobid | arm | state | elapsed | step/total | note)
| job | arm / cell | state | elapsed | progress | note |
|---|---|---|---|---|---|
| 204967 | G0(c) arm F seed 42, 20-step build smoke | RUNNING | 0:56 at 01:44 | 0 / 20 steps | `-p gpu-be -x homer-[005-009] -t 0:45:00 --requeue`; 10-step twin took 11:40, so ≈ 22 min expected |
| 204966 | G0(d) chunked MRQA read of the extra-text-rows finetune | RUNNING | 1:09 at 01:44 | set 1 of 1 | `--env MNT=512 --env PX=1003520 -p gpu-be -x homer-[005-009] -t 1:00:00`; the same read on the other model took 17:31 |

## Adopted jobs (found on disk, not launched by the campaign — never killed, never duplicated)
- **204838** — the overlap count of gate 0(b) (CPU, pisco chat, pre-arming). Verdict recorded this wake.
- **204840 / 204844** — the chat's 10-step build smokes of arms F and S2 (`expQ/textonly/ft_*_smoke10`), both
  EXIT 0, config check 0 unexpected, model saved. Evidence for gate 0(c), not a substitute for it.
- **204855** — the 50-row `LIMIT` read of the 10-step arm-F smoke: judge .76 on BioASQ, 0 unparseable. The law
  forbids quoting that score as a result (50 BioASQ rows, half answerable from the decoder's own knowledge).
- **204778 / 204871 / 204868 / 204696 / 204874 / 204875** — the reference reads and floors the law adopts.
  Recorded, never re-run.

## Open arms and the next decision for each
| arm | status | next decision |
|---|---|---|
| G0 feasibility | (a) PASS, (b) PASS, (c) and (d) running | read 204967 + 204966 next wake; (c) then needs its 50-row `LIMIT` read |
| F no pretraining, seeds 42/43 | not started, gated by G0(c) | launch seed 42 when gate 0 is complete |
| S1 text pretraining + finetune | not started | launch after gate 0; start `expQ/archq3/pt_text_5M_spread/model` |
| S2 page pretraining + finetune | not started | launch after gate 0; start `expQ/firstshot/D/model` |
| Z28 finetune at 28,000 rows | not started (round 2) | after round 1 |
| L learning rate 2e-5 | not started (round 2) | after round 1 |
| Z500 whole set, 453,023 rows | not started (round 3) | **owner checkpoint first**, 90 of 185 GPU-h |

## Health evidence this wake (numbers, not adjectives)
- `expmon check`: 0 ✗ lines for this campaign; 31 acknowledged jobs OK; the 2 ✗ lines belong to other campaigns.
- Spend so far: **0 of 185 GPU-h** budgeted (gate 0(a) and 0(b) cost nothing; 204966 + 204967 ≈ 0.7 GPU-h in
  flight). Cells used: **2 of 30**.
- Capacity: 26 GPUs free cluster-wide, 1.3 T free disk (floor 200 G).
- **Partition note:** the law's `-p gpu` for trainings is at this account's QOS ceiling right now —
  `gpucap land a100 1` prints `gpu=8 (you use 8, 8-8=0 free)` because sibling textarm's two finetunes, the
  expmon daemon and the pisco chats' / Reranking cells hold all 8. Both gate-0 cells are plumbing (CAMPAIGN.md:59
  "decide nothing"), so they went to `gpu-be` with `--requeue`, which `gpucap` suggested; both started within a
  minute. New row added to known_issues.md. The budgeted full finetunes still want `-p gpu`, launched one at a
  time as that line frees up.

## Blockers / needs the owner
None. No BLOCKED.md, no REQUEST, no GATE, no ALERT. The first owner checkpoint is before arm Z500 (round 3).

## What the next wake does
1. Read 204966: pair it with `expQ/firstshot/ft_D_s42/eval/mm_docqa_pisco_px1003520_chunk_cml256_mnt512_text_mrqa_ood_1500.json`
   (same seven md5s). CI above 0 → MRQA gates read as written; otherwise ONE owner question in BLOCKED.md while
   everything else keeps running.
2. Read 204967: finite loss, 0 NaN, model saved, config check 0 unexpected, and the `model/config.json`
   identity check against `expQ/archq3/pt_text_5M_spread/model/config.json` on `compr_rate` 8, spread layout,
   `mem_position_stride` 8, connector MLP 4096, LoRA r 64 both sides, both backbones `Qwen/Qwen3.5-4B`.
   Then launch the 50-row `LIMIT` read on its model to close gate 0(c), and re-project the full cells' `--time`
   from its measured seconds per step.
3. Start round 1 as submissions allow (2 per wake, 2 trainings in flight).
