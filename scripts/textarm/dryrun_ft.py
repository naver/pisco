"""Campaign textarm, gate 0 (c), CPU: candidate finetune rows read through the REAL finetune collator.

For each set, --n rows spread evenly over it go through `MultimodalFineTuningCollator` exactly as in training (bs 1):
  - rows without a training target (empty `mistral_label`);
  - decoder prompt length (tokens) against --max_len: the collator raises on a longer prompt, so one such row kills
    a finetune;
  - `torch_call` on every sampled row: it asserts that the compressor and the decoder hold the same number of <MEM>s.
Reuses scripts/audit_prompt_lengths.py unchanged (its collator = the reference finetune's tokenizers and image
processor); only the text chunk limit is set here, as scripts/firstshot/audit_T.py does.

  scripts/textarm/cpu.sbatch scripts/textarm/dryrun_ft.py --out expQ/textarm/gate0/dryrun_<tag>.json \
      --set NAME=path[:N] … [--n 200] [--cml 1024] [--max_len 1024]
Exit 3 if any row has no target, a prompt over --max_len, or a torch_call error; else 0.
"""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import audit_prompt_lengths as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", required=True, help="NAME=path[:N] (N = first N rows, as the launcher takes them)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--cml", type=int, default=1024)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import datasets
    coll = A._collator(False, a.max_len)
    coll.compressor_max_length = a.cml           # read at call time (pisco/mm_collator.py example_chunks)
    A._C["coll"] = coll
    res, bad = {}, 0
    for spec in a.set:
        name, path = spec.split("=", 1)
        path, _, cap = path.partition(":")
        d = datasets.load_from_disk(path)
        if isinstance(d, datasets.DatasetDict):
            d = d["train"]
        if cap:
            d = d.select(range(min(int(cap), len(d))))
        k = min(a.n, len(d))
        idx = sorted({int(i * len(d) / k) for i in range(k)})
        A._C["ds"] = d
        lens, no_target, errors, mems = [], 0, [], []
        for i in idx:
            row = d[i]
            if not coll.clean_text(row.get("mistral_label") or "").strip():
                no_target += 1
                continue
            try:
                lens.append(A._length(i))
                b = coll.torch_call([row])            # asserts the <MEM> counts agree
                mems.append(int((b["decoder_input_ids"] == coll.decoder_tokenizer.mem_token_id).sum()))
            except Exception as e:                    # noqa: BLE001  (every failure is a finding here)
                errors.append(f"row {i}: {type(e).__name__}: {str(e)[:200]}")
                if len(errors) <= 3:
                    traceback.print_exc()
        over = sum(1 for x in lens if x > a.max_len)
        res[name] = dict(path=path, rows_in_set=len(d), sampled=len(idx), no_target=no_target,
                         prompt_max=max(lens) if lens else None, prompt_over=over, torch_call_errors=len(errors),
                         errors=errors[:10], mems_mean=(sum(mems) / len(mems)) if mems else None,
                         sources=sorted(set(d.select(idx)["source"])) if "source" in d.column_names else [])
        bad += no_target + over + len(errors)
        r = res[name]
        print(f"[dryrun] {name}: {r['rows_in_set']} rows, sampled {r['sampled']}, no target {no_target}, longest prompt "
              f"{r['prompt_max']} tokens, over {a.max_len}: {over}, torch_call errors {len(errors)}, "
              f"<MEM>s per row {r['mems_mean']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"RESULT sets={len(res)} failing_rows={bad} cml={a.cml} max_len={a.max_len}")
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
