"""Campaign textslots, gate 0(c): scripts/slotcheck/build_text_sets.py, UNCHANGED, for the third question block.

Why a wrapper: build_text_sets.py picks its questions with transcribe_pages.pick_questions, whose blocks are
167 / 167 / 166 rows per source. Each source of eval_data/mm_docqa_1500_1m has 500 rows, so the third block is
166 / 166 / 168 and pick_questions(ds, 4, 3) stops on its own assert. This wrapper gives build_text_sets.py the picker
of scripts/textslots/tx_shards.py (`pick_round`: rounds 1-2 are the original function, round 3 = the remaining rows)
and the third block's per-source counts, then runs its main() with the same arguments. No file under
scripts/slotcheck is edited. Only --round 3 is accepted: rounds 1 and 2 run build_text_sets.py directly.

  expmon launch --exp textslots --stage G0c scripts/textslots/cpu.sbatch build_text_sets_r3.py \
      --tx_dir expQ/textslots/tx_vl_r3 --n_shards 1 --round 3 --tag _r3 --out expQ/textslots/textsets_r3
"""
import pathlib, sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/textslots")); sys.path.insert(0, str(REPO / "scripts/slotcheck"))


def main():
    argv = sys.argv[1:]
    assert "--round" in argv and argv[argv.index("--round") + 1] == "3", "this wrapper is for --round 3 only"
    import tx_shards                      # captures the original picker and the 167 / 167 / 166 counts first
    import transcribe_pages as TP
    import build_text_sets as B
    ap_path = [argv[argv.index("--data_path") + 1]] if "--data_path" in argv else [str(REPO / "eval_data/mm_docqa_1500_1m")]
    import datasets
    ds = datasets.load_from_disk(ap_path[0])
    ds = ds["train"] if isinstance(ds, datasets.DatasetDict) else ds
    rem = tx_shards.remainder(ds)
    print(f"[r3] third block per source: {rem} (the first two blocks took {tx_shards.PER0} each)", flush=True)
    TP.pick_questions = tx_shards.pick_round
    TP.PER_SOURCE.clear(); TP.PER_SOURCE.update(rem)   # in place: build_text_sets' row-count check reads this dict
    B.main()


if __name__ == "__main__":
    main()
