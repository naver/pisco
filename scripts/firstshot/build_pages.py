"""First-shot stage-2 set, the page types the old set lacks: scans, infographics, web-page screenshots, app screens,
rendered tables, diagrams. Source: HuggingFaceM4/the_cauldron TRAIN splits (one image per row). CPU only (SLURM).

Rows {image, text, title, docid, source}: the schema of data/mm_pretrain_* (so train.py's `path:N,path:N` mixes them).
`text` is EMPTY here: these images have no text layer. The transcription (the image-autoencoding target) and the
description are written afterwards by the uncompressed model (scripts/firstshot/teacher_transcribe_vllm.py,
scripts/teacher_describe_vllm.py) and attached by scripts/firstshot/attach.py. A row with an empty `text` must never
reach training.

Images are resized once to --max_pixels (1,003,520, the page budget) and stored as JPEG (mm_data_utils.prepare_page).
Skipped: rows with != 1 image, images under 200 px on a side, exact duplicates (md5 of the stored JPEG).
Resumable like build_mm_pretrain_natural.py (ShardWriter + stream skip; a resumed run can re-admit a duplicate).
  python -u scripts/firstshot/build_pages.py --out data/firstshot_pages [--scale 0.01]
"""
import argparse
import hashlib
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mm_data_utils import ShardWriter, image_bytes_feature, prepare_page  # noqa: E402

CAULDRON = "HuggingFaceM4/the_cauldron"
# config -> rows wanted (owner's split of the 25k, 2026-12-10); train sizes read by expQ/firstshot/inventory_196098.json
TARGETS = {
    "docvqa": 10000,            # scans (10,189 available)
    "infographic_vqa": 2118,    # all of them
    "visualmrc": 3000,          # web-page screenshots (3,027)
    "screen2words": 4000,       # app screens (15,730)
    # rendered tables, 3.5k. multihiertt (800 planned) has only multi-image rows (trial 196236: 0 of 7,619 usable),
    # its share went to hitab; two thirds of finqa and a quarter of tat_qa are strips under 200 px and are skipped.
    "finqa": 900, "tat_qa": 900, "hitab": 1700,
    "ai2d": 2400,               # diagrams (2,434)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="smoke: multiply every target")
    ap.add_argument("--max_pixels", type=int, default=1003520)
    args = ap.parse_args()
    import datasets
    from PIL import Image
    import io
    feats = datasets.Features({"image": datasets.Image(), "text": datasets.Value("string"),
                               "title": datasets.Value("string"), "docid": datasets.Value("string"),
                               "source": datasets.Value("string")})
    targets = {c: max(1, int(round(n * args.scale))) for c, n in TARGETS.items()}
    writer = ShardWriter(args.out, feats, shard_size=2000)
    done_before = writer.n_written
    starts, acc = {}, 0
    for c, n in targets.items():
        starts[c] = acc; acc += n
    seen_md5 = set()
    report = {}
    for cfg, target in targets.items():
        already = max(0, min(target, done_before - starts[cfg]))
        if already >= target:
            report[cfg] = {"rows": target, "resumed": True}
            continue
        ds = datasets.load_dataset(CAULDRON, cfg, split="train", streaming=True)
        n_cfg, n_seen, n_multi, n_small, n_dup, n_err = already, 0, 0, 0, 0, 0
        for row in ds:
            n_seen += 1
            if n_seen <= already:
                continue
            imgs = row.get("images") or []
            if len(imgs) != 1:
                n_multi += 1
                continue
            if min(imgs[0].size) < 200:
                n_small += 1
                continue
            try:
                jpg = prepare_page(imgs[0], max_pixels=args.max_pixels, crop_aspect=None)
            except Exception as e:
                n_err += 1
                print(f"  skip {cfg} row {n_seen}: {type(e).__name__}: {e}")
                continue
            h = hashlib.md5(jpg).hexdigest()
            if h in seen_md5:
                n_dup += 1
                continue
            seen_md5.add(h)
            writer.add({"image": image_bytes_feature(jpg), "text": "", "title": "",
                        "docid": f"{cfg}:{n_seen}", "source": f"cauldron/{cfg}"})
            n_cfg += 1
            if n_cfg % 1000 == 0:
                w, hh = Image.open(io.BytesIO(jpg)).size
                print(f"[pages] {cfg}: {n_cfg}/{target} (seen {n_seen}, dup {n_dup}, small {n_small}; last {w}x{hh})",
                      flush=True)
            if n_cfg >= target:
                break
        report[cfg] = {"rows": n_cfg, "wanted": target, "seen": n_seen, "multi_image": n_multi, "small": n_small,
                       "duplicates": n_dup, "errors": n_err}
        print(f"[pages] {cfg}: done {report[cfg]}", flush=True)
    writer.finalize()
    short = {c: r for c, r in report.items() if not r.get("resumed") and r["rows"] < r["wanted"]}
    print("REPORT", report)
    print(f"TOTAL {sum(r['rows'] for r in report.values())} rows; configs short of their target: {short or 'none'}")
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc or 0)   # streamed-download threads keep the process alive otherwise
