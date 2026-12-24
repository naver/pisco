#!/usr/bin/env python
"""Do training images or questions also sit in the evaluation sets? CPU only (SLURM), no model.

v3 (2026-12-11): every hash match is CONFIRMED by pixels: Pearson correlation of the two 64x64 grey thumbnails
>= --min_corr (default .95). v2 (hash only) let a few sparse eval pages attract hundreds of different training pages
(job 196335: 1,498 finetune document pages matched ONE eval photo). Confirmed matches are written per training set to
<out>/drop_<train>.json (training ids: query_id or docid), and eval images matched by >= 5 training images are listed
as hubs. The pixel step has its own control (re-encoded copies vs their hash-nearest different image).

v2 (2026-12-10). v1 used a 64-bit hash: near-blank pages collided (PDF pages "matched" eval photos) and re-encoded
copies sat as far as 6 bits from their original while different pages came as close as 4. v2:
  - 1,024-bit difference hash (grey, 33x32, row-wise neighbour comparison). A 256-bit hash (trial 196235) had to
    drop a fifth of the scanned pages as "near-blank": a sparse text page is uniform on a 17x16 thumbnail;
  - near-blank images (grey standard deviation of a 128x128 thumbnail < 4) are counted and left out;
  - a match also needs the same aspect ratio (within 3%).
A training image "matches" an eval image when the Hamming distance is <= --max_dist of 1,024 bits.
Questions are compared as normalised strings, and reported only when longer than 5 words (short generic questions
such as "what is this?" are shared by construction).

Controls (health; exit 3 when the first fails, the counts say nothing then):
  known positive: 300 eval images re-encoded at half size and JPEG quality 60 must match their original (>= 99%);
  separation:     the same 300 against every OTHER eval image of the set (different bytes): share that match is
                  printed with both distance distributions (same-document near-duplicates exist: reported, not gated).
Out: <out>/dedup.json (counts per train set x eval set, up to 40 example pairs each).

  python -u scripts/dedup/page_hash.py --out expQ/dedup/run_<job> [--limit N] [--extra name=data/dir ...]
"""
import argparse, io, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = {  # name: (path, max rows or None)
    "ft_docpages": ("data/mm_ft_docpages_20k_1m_teacher", 20000),
    "ft_photos": ("data/mm_ft_natural_8k_teacher", 8000),
    "pt_pdfa": ("data/mm_pretrain_pdfa_1m_desc", None),
    "pt_wiki": ("data/mm_pretrain_wiki_1m_desc", None),
    "pt_photos": ("data/mm_pretrain_natural_desc", None),
    "pt_charts": ("data/mm_pretrain_charts_desc", None),
}
EVAL = {
    "docs_1500": "eval_data/mm_docqa_1500_1m",
    "docs_longdoc": "eval_data/mm_docqa_longdoc_1m",
    "docs_retr10": "eval_data/mm_docqa_retr10_1m",
    "photos_1500": "eval_data/mm_naturalqa_1500",
    "longdoc_pages_p40": "eval_data/longdoc_pages_1500_p40",
    "heldout_docs": "eval_data/heldout_docs_1m",
    "heldout_charts": "eval_data/heldout_charts_1m",
    "recall_pages": "eval_data/firstshot_recall_pages",
}
BLANK_STD = 4.0


def dhash(img):
    """-> 128 bytes as a hex string, or '' for a near-blank image."""
    g0 = img.convert("L")
    if float(np.asarray(g0.resize((128, 128)), dtype=np.float32).std()) < BLANK_STD:
        return ""
    g = np.asarray(g0.resize((33, 32)), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).reshape(-1)
    return np.packbits(bits).tobytes().hex()


def thumb(img):
    v = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32).reshape(-1)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def row_images(row):
    imgs = row.get("doc_images")
    if imgs is None:
        imgs = [row.get("image")]
    return [i for i in imgs if i is not None]


def _row_hashes(row):
    imgs = row.get("doc_images")
    if imgs is None:
        imgs = [row.get("image")]
    imgs = [i for i in imgs if i is not None]
    return {"h": [dhash(i) for i in imgs], "ar": [i.width / i.height for i in imgs]}


def norm_q(q):
    return re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()


def load(path, limit):
    import datasets
    d = datasets.load_from_disk(os.path.join(ROOT, path))
    if isinstance(d, datasets.DatasetDict):
        d = d["train"] if "train" in d else d[list(d.keys())[0]]
    if limit:
        d = d.select(range(min(len(d), limit)))
    return d


def hashes_of(name, path, limit, num_proc):
    d = load(path, limit)
    keep = [c for c in ("doc_images", "image") if c in d.column_names]
    qs = [norm_q(q) for q in d["query"]] if "query" in d.column_names else []
    m = d.select_columns(keep).map(_row_hashes, num_proc=num_proc, remove_columns=keep, desc=name)
    rows, pos, hs, ars, blank = [], [], [], [], 0
    for i, (r, a) in enumerate(zip(m["h"], m["ar"])):
        for j, (h, x) in enumerate(zip(r, a)):
            if not h:
                blank += 1
                continue
            rows.append(i); pos.append(j); hs.append(np.frombuffer(bytes.fromhex(h), dtype=np.uint8)); ars.append(x)
    hs = np.stack(hs) if hs else np.zeros((0, 128), dtype=np.uint8)
    print(f"[hash] {name}: {len(d)} rows, {len(hs)} images kept, {blank} near-blank left out", flush=True)
    return {"d": d, "h": hs, "rows": np.array(rows, dtype=np.int64), "pos": np.array(pos, dtype=np.int64),
            "ar": np.array(ars), "q": qs, "blank": blank}


def image_at(D, k):
    return row_images(D["d"][int(D["rows"][k])])[int(D["pos"][k])]


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def min_dist(a, a_ar, b, b_ar, chunk=64):
    """For each hash of a: (min Hamming distance to a b of the same aspect ratio, argmin)."""
    best = np.full(len(a), 999, dtype=np.int32); arg = np.zeros(len(a), dtype=np.int64)
    if len(b) == 0:
        return best, arg
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk, None, :] ^ b[None, :, :]
        dist = POP[x].sum(-1).astype(np.int32)
        ratio = a_ar[s:s + chunk, None] / b_ar[None, :]
        dist[(ratio < 0.97) | (ratio > 1.03)] = 999
        arg[s:s + chunk] = dist.argmin(1); best[s:s + chunk] = dist.min(1)
    return best, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: rows per set")
    ap.add_argument("--num_proc", type=int, default=8)
    ap.add_argument("--max_dist", type=int, default=100)
    ap.add_argument("--extra", nargs="*", default=[], help="more training sets: name=data/dir")
    ap.add_argument("--min_corr", type=float, default=0.95)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    train = dict(TRAIN)
    for e in a.extra:
        n, p = e.split("=", 1); train[n] = (p, None)
    res = {"version": 3, "min_corr": a.min_corr, "max_dist": a.max_dist, "bits": 1024, "blank_std": BLANK_STD, "limit": a.limit,
           "sets": {}, "pairs": {}, "controls": {}}

    ev = {}
    for name, path in EVAL.items():
        if not os.path.exists(os.path.join(ROOT, path, "dataset_dict.json")):
            print(f"[skip] {path} missing"); continue
        ev[name] = hashes_of(name, path, a.limit or None, a.num_proc)
        res["sets"][name] = {"rows": len(ev[name]["d"]), "images": int(len(ev[name]["h"])), "blank": ev[name]["blank"]}

    # controls on the main documents set: every k-th non-blank page, 300 at most
    from PIL import Image
    E = ev["docs_1500"]; d, hs = E["d"], E["h"]
    want = min(300, len(hs)); step = max(1, len(hs) // want)
    d_pos, d_neg, c_pos, c_neg, k = [], [], [], [], 0
    for i in range(len(d)):
        for img in d[i]["doc_images"]:
            if img is None or not dhash(img):
                continue
            j = k; k += 1
            if j % step or len(d_pos) >= want:
                continue
            buf = io.BytesIO()
            img.convert("RGB").resize((max(8, img.width // 2), max(8, img.height // 2))).save(buf, "JPEG", quality=60)
            copy = Image.open(io.BytesIO(buf.getvalue()))
            h2 = dhash(copy)
            if not h2:
                continue
            c_pos.append(float(thumb(copy) @ thumb(img)))
            h2 = np.frombuffer(bytes.fromhex(h2), dtype=np.uint8)
            dist = POP[hs ^ h2[None, :]].sum(-1).astype(np.int32)
            d_pos.append(int(dist[j]))
            other = (hs != hs[j]).any(1)
            if other.any():
                d_neg.append(int(dist[other].min()))
                kk = int(np.where(other, dist, 10**6).argmin())
                c_neg.append(float(thumb(copy) @ thumb(image_at(E, kk))))
        if len(d_pos) >= want:
            break
    n_ctl = len(d_pos); ok = sum(x <= a.max_dist for x in d_pos); oth = sum(x <= a.max_dist for x in d_neg)
    sp, sn = sorted(d_pos), sorted(d_neg)
    res["controls"] = {"n": n_ctl, "known_positive_matched": ok, "matches_another_eval_image": oth,
                       "copy_dist": {"p50": sp[len(sp) // 2], "p99": sp[int(.99 * (len(sp) - 1))], "max": sp[-1]},
                       "nearest_other_dist": {"min": sn[0], "p01": sn[int(.01 * (len(sn) - 1))], "p50": sn[len(sn) // 2]}}
    print(f"[control] re-encoded copies matched {ok}/{n_ctl}; copy distance {res['controls']['copy_dist']}; "
          f"a DIFFERENT eval image within the threshold for {oth}/{len(d_neg)}, "
          f"nearest-other distance {res['controls']['nearest_other_dist']}", flush=True)
    both = sum(dd <= a.max_dist and cc >= a.min_corr for dd, cc in zip(d_pos, c_pos))
    false_pix = sum(cc >= a.min_corr for cc in c_neg)
    cp, cn = sorted(c_pos), sorted(c_neg)
    res["controls"].update({"copies_confirmed_hash_and_pixels": both, "corr_copies": {"min": cp[0], "p01": cp[int(.01 * (len(cp) - 1))], "p50": cp[len(cp) // 2]},
                            "corr_nearest_other": {"p50": cn[len(cn) // 2], "p99": cn[int(.99 * (len(cn) - 1))], "max": cn[-1]},
                            "nearest_other_confirmed_by_pixels": false_pix})
    print(f"[control] pixels: copies confirmed (hash AND corr >= {a.min_corr}) {both}/{n_ctl}; corr copies "
          f"{res['controls']['corr_copies']}; hash-nearest DIFFERENT image corr {res['controls']['corr_nearest_other']}, "
          f"confirmed {false_pix}/{len(c_neg)}", flush=True)
    health = n_ctl > 0 and both >= 0.98 * n_ctl and false_pix <= 0.01 * max(1, len(c_neg))

    drop = {}
    for tname, (tpath, tmax) in train.items():
        if not os.path.exists(os.path.join(ROOT, tpath, "dataset_dict.json")):
            print(f"[skip] {tpath} missing"); continue
        lim = min(a.limit, tmax) if (a.limit and tmax) else (a.limit or tmax)
        T = hashes_of(tname, tpath, lim, a.num_proc)
        td = T["d"]
        res["sets"][tname] = {"rows": len(td), "images": int(len(T["h"])), "blank": T["blank"]}
        ids = td["query_id"] if "query_id" in td.column_names else (td["docid"] if "docid" in td.column_names else None)
        for ename, E in ev.items():
            best, arg = min_dist(T["h"], T["ar"], E["h"], E["ar"])
            hit0 = np.where(best <= a.max_dist)[0]
            corr = np.array([float(thumb(image_at(T, k)) @ thumb(image_at(E, int(arg[k])))) for k in hit0])
            hit = hit0[corr >= a.min_corr] if len(hit0) else hit0
            ed = E["d"]; eids = ed["query_id"] if "query_id" in ed.column_names else None
            hub = {}
            for k in hit:
                hub[int(arg[k])] = hub.get(int(arg[k]), 0) + 1
            hubs = [{"eval_row": int(E["rows"][e]), "eval_id": str(eids[int(E["rows"][e])]) if eids else None, "n": n}
                    for e, n in sorted(hub.items(), key=lambda x: -x[1]) if n >= 5]
            if ids:
                drop.setdefault(tname, set()).update(str(ids[int(T["rows"][k])]) for k in hit)
            ex = [{"train_row": int(T["rows"][k]), "train_id": str(ids[int(T["rows"][k])]) if ids else None,
                   "eval_row": int(E["rows"][arg[k]]), "eval_id": str(eids[int(E["rows"][arg[k]])]) if eids else None,
                   "dist": int(best[k])} for k in hit[:40]]
            eq = {q for q in E["q"] if len(q.split()) > 5}
            qhit = sum(1 for q in T["q"] if q in eq)
            cell = {"train_images": int(len(T["h"])), "hash_matches": int(len(hit0)),
                    "train_images_matching_eval": int(len(hit)), "eval_hubs_ge5": hubs[:20],
                    "exact_hash": int((best == 0).sum()),
                    "train_rows_touched": int(len(set(T["rows"][hit].tolist()))),
                    "eval_rows_touched": int(len(set(E["rows"][arg[hit]].tolist()))), "eval_rows": len(ed),
                    "long_questions_shared": qhit, "examples": ex}
            res["pairs"][f"{tname} x {ename}"] = cell
            print(f"[pair] {tname} x {ename}: {len(hit0)} hash matches, {len(hit)}/{len(T['h'])} confirmed by pixels "
                  f"({cell['exact_hash']} exact), {cell['train_rows_touched']} train rows, "
                  f"{cell['eval_rows_touched']}/{len(ed)} eval rows touched, {qhit} long questions shared", flush=True)
        json.dump(res, open(os.path.join(a.out, "dedup.json"), "w"), indent=1)
        json.dump(sorted(drop.get(tname, set())), open(os.path.join(a.out, f"drop_{tname}.json"), "w"))
        print(f"[drop] {tname}: {len(drop.get(tname, set()))} training ids with a confirmed eval match", flush=True)

    res["health"] = "OK" if health else "FAIL"
    json.dump(res, open(os.path.join(a.out, "dedup.json"), "w"), indent=1)
    print(f"HEALTH {res['health']}  ->  {a.out}/dedup.json")
    sys.exit(0 if health else 3)


if __name__ == "__main__":
    main()
