In plain words: query-dependent compression's reads are done and beat the control by about +12 / +6 points on documents (seeds 42 / 43); the official decision only needs the control re-read at the 512-token answer cap, which waits on your yes to campaign longread's first question (≈ 15 GPU-hours that longread needs anyway).

## The decision needs the control read at the 512-token answer cap: say yes to longread's first question, or let qcomp read the control itself?
In plain words: a yes on campaign longread's first question gives qcomp its official decision about 1-2 h after longread's jobs start, at no extra cost here; the other option lets qcomp re-read the two control models itself for ≈ 2.2 GPU-hours.

**What is done (2026-12-10).** Arm Q = the usual finetune with the question also given to the compressor, 28,000 rows,
seeds 42 and 43 (jobs 195782 / 195783, healthy). Its 12 reads ran (195793 / 195794): every row judged, 0 unparseable,
0 answers at the 512 cap. Full tables: `docs/query_compression.md`.

| set (1,500 questions) | arm Q, seed 42 / 43 (cap 512) | control, seed 42 / 43 (OLD cap 32) | difference, seed 42 / 43 | worst case of the cap change (every cut control answer turns correct) |
|---|---|---|---|---|
| documents (the deciding set) | .770 / .702 | .649 / .645 | +12.1 / +5.7 pt | +10.8 [+8.7, +12.9] / +4.5 [+2.5, +6.5] pt |
| photos (guard) | .718 / .707 | .684 / .679 | +3.4 / +2.8 pt | −3.9 / −4.4 pt: cannot be settled without the real read |
| text (guard) | .767 / .745 | .717 / .719 | +5.1 / +2.7 pt | +2.2 / +0.1 pt: holds |
| mixed image + transcription (guard, both at cap 512) | .744 / .686 | .664 / .646 | +8.0 [+4.4, +11.6] / +4.0 [−0.2, +8.0] pt | same cap, no correction |

Cost beside it: with the question, every question re-compresses its pages (≈ 0.43 s of GPU per documents question,
job 195756) and the stored index cannot be reused. Read without the question, arm Q scores .619 / .623 on documents:
the gain needs the question at compression time.

**Why it waits.** The law compares both sides at the same answer cap (512 tokens). The control's cap-512 reads belong to
campaign longread (its arm C). They died three times on broken GPU nodes; longread's 4th launch waits for your yes in
`campaign_longread/BLOCKED.md` (first question). qcomp's law forbids it to launch those reads itself (it must not
duplicate longread's cells), so this campaign cannot unblock itself. Hand-off 183140 is open and noted.

**Options**
| option | what happens | cost |
|---|---|---|
| A. yes to longread's first question (recommended) | longread re-reads both controls and the uncompressed decoder at cap 512 on safe nodes; house sets run first, files ≈ 1-2 h after start; qcomp reads gate 2 at once (photo guard included) | ≈ 15 GPU-h inside longread's budget, needed by longread anyway before it can judge any of its own training arms; 0 for qcomp |
| B. qcomp re-reads the two control models itself on documents, photos and text at cap 512 (its own files under `expQ/qcomp/ctl_P_s4{2,3}/eval/`, one job per seed), and the uncompressed decoder's recorded cap-32 gap (+16 pt over the control) stands as the check that the judge registers a gain | gate 2 read ≈ 1.5 h after launch, independent of longread | ≈ 2.2 GPU-h (measured: 64 min per model for these three sets, jobs 195793 / 195794); duplicates longread's house reads if A happens later |
| C. take the worst-case bound above as the documents result now | documents passes at both seeds on the bound; the photo guard stays open; nothing launched | 0 |

**Recommendation: A.** One yes unblocks both campaigns, no compute is duplicated, and the uncompressed decoder is
re-measured at the same cap as the law asks. If you would rather keep longread's arm C parked, B is the cheap fallback.
