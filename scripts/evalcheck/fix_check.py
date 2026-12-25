"""End-to-end check of two script fixes (hand-offs e84bf8 and 24e7ef, 2026-12-26). GPU, a few minutes.

  expmon launch --exp evalcheck scripts/evalcheck/gpu.sbatch scripts/evalcheck/fix_check.py

1. scripts/relabel_mm_teacher.py on a set that ALREADY has a gold_label column (it crashed at the save step):
   the shard is written, gold_label is the source's, mistral_label is a new answer.
2. The same script on a set WITHOUT gold_label (the old path): gold_label == the source's mistral_label.
3. scripts/textslots/build_ft_imgtext.py: the built set declares doc_images like the photo set and concatenates
   with it as pisco/train.py does (it declared decode=False and the join failed).
Prints RESULT ... and exits 1 on any failed check.
"""
import json, os, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "expQ/evalcheck/void" / f"fixcheck_{os.environ.get('SLURM_JOB_ID', 'local')}"
N = 6
fails = []


def run(*cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd=ROOT).returncode


def check(name, ok, detail=""):
    print(f"[fixcheck] {'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        fails.append(name)


def train_split(path):
    import datasets
    d = datasets.load_from_disk(str(path))
    return d["train"] if isinstance(d, datasets.DatasetDict) else d


def relabel(src, tag):
    out = OUT / tag
    rc = run("scripts/relabel_mm_teacher.py", "--src", src, "--out", out, "--limit", N, "--topk_docs", 4,
             "--max_new_tokens", 48, "--image_max_pixels", 1003520)
    check(f"{tag}: relabel exits 0", rc == 0, f"rc={rc}")
    if rc:
        return None, None
    return train_split(ROOT / src).select(range(N)), train_split(out / "shard_00")


def main():
    import datasets
    OUT.mkdir(parents=True, exist_ok=True)

    s, o = relabel("data/textarm_text_ft_12k_teacher", "relabel_has_gold")
    if o is not None:
        check("has_gold: one gold_label and one mistral_label column",
              o.column_names.count("gold_label") == 1 and o.column_names.count("mistral_label") == 1, str(o.column_names))
        check("has_gold: gold_label kept from the source", o["gold_label"] == s["gold_label"])
        check("has_gold: mistral_label is a non-empty new answer", all(t.strip() for t in o["mistral_label"]),
              repr(o["mistral_label"][0][:60]))
        check("has_gold: the other columns are the source's", o["query"] == s["query"] and len(o) == N)

    s, o = relabel("data/textarm_pagetype_ft_4k", "relabel_no_gold")
    if o is not None:
        check("no_gold: gold_label == the source's mistral_label", o["gold_label"] == s["mistral_label"])
        check("no_gold: column order as before the fix", o.column_names[-2:] == ["gold_label", "mistral_label"],
              str(o.column_names))

    built = OUT / "imgtext"
    rc = run("scripts/textslots/build_ft_imgtext.py", "--tx", "expQ/textslots/tx_ft/part_*.jsonl", "--out", built,
             "--limit", 40, "--num_proc", 2)
    check("build: exits 0 (its own health checks)", rc == 0, f"rc={rc}")
    if rc == 0:
        b = train_split(built)
        photo = train_split(ROOT / "data/mm_ft_natural_8k_teacher").select(range(8))
        spec = json.load(open(built / "train/dataset_info.json"))["features"]["doc_images"]
        check("build: doc_images declared without decode=false", "decode" not in json.dumps(spec), json.dumps(spec))
        check("build: same feature spec as the photo set", b.features["doc_images"] == photo.features["doc_images"],
              f"{b.features['doc_images']} vs {photo.features['doc_images']}")
        try:
            joint = datasets.concatenate_datasets([b, photo]).shuffle(seed=42)
            row = joint[0]; first = b[0]
            imgs = [im for im in first["doc_images"] if im is not None]
            check("build: concatenates with the photo set, rows readable", len(joint) == len(b) + 8 and "docs" in row,
                  f"{len(joint)} rows")
            check("build: a page image decodes, image then text per page",
                  bool(imgs) and hasattr(imgs[0], "size") and first["doc_images"][1] is None and first["docs"][0] == ""
                  and bool(first["docs"][1].strip()), f"image size {imgs[0].size if imgs else None}")
        except Exception as e:   # the failure of job 205247
            check("build: concatenates with the photo set", False, repr(e)[:300])

    print(f"RESULT fixcheck_fails={len(fails)} verdict={'PASS' if not fails else 'FAIL'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
