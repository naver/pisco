"""Campaign longdoc, arm U repeat (owner REQUEST 2026-11-30 17:11, "long input repeat"): a SECOND long-document page
set on NEW documents, for one repeat of the slot-reading probe (dilution D) at 40 vs 10 pages.

Source: MMLongBench-Doc (yubo2333/MMLongBench-Doc, data CC BY-NC 4.0: research use; 1,091 Q on 135 PDFs; none of these
PDFs is in LongDocURL or in any training set of this project). The construction is arm E's pages set
(scripts/longdoc/longdoc_build.py), with two changes fixed before any cell:
  - buckets 10 and 40 pages only (D needs these two);
  - no per-PDF cap (LongDocURL's cap of 6 would leave about half of an already small pool).
Questions kept: answerable (answer_format != None, answer not "Not answerable"), evidence pages annotated, evidence span
<= 8 pages, PDF >= 40 pages. Each question gets nested windows of CONSECUTIVE pages of its own PDF holding every
evidence page (10 inside 40), placed at random but fixed per question id.
Writes (the same schema as the arm E sets; query_id `<qid>__p10` / `<qid>__p40`, length_effect.py --strip_bucket pairs):
  eval_data/longdoc_mmlb_pages_p10, eval_data/longdoc_mmlb_pages_p40   one row per question, same question order
  eval_data/longdoc_mmlb_closedbook                                   one row per question, no document (TOPK=0)
  eval_data/longdoc_mmlb_needle_pages   a synthetic page "the access code of the <name> archive is <6 digits>" at 10 /
                                        50 / 90% depth of a real 10- or 40-page window, 25 PDFs (exact scoring)
Run through scripts/longdoc/build_mmlb.sbatch (CPU job; the download runs inside it).
"""
import argparse, ast, collections, json, os, random, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longdoc_build as L

REPO = "yubo2333/MMLongBench-Doc"
L.SRC = f"{L.ED}/longdoc_src_mmlb"   # every helper of longdoc_build reads its paths from L.SRC at call time
L.PAGE_B = (10, 40)
MIN_Q = 300   # fewer usable questions than this = a builder fault, not a set: exit non-zero (dependent cells stay held)
log = L.log


def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    # One file at a time: a file the CDN serves at another size than the hub records (job 194566: documents/mi_phone.pdf,
    # 31,841,340 bytes served vs 24,877,442 recorded, every retry) cannot be trusted; it is skipped and listed, and the
    # questions on that PDF leave the pool as "pdfs missing". The data parquet itself must download.
    d = f"{L.SRC}/hf"
    bad = []
    for f in sorted(HfApi().list_repo_files(REPO, repo_type="dataset")):
        if not (f.startswith("data/") or f.startswith("documents/")):
            continue
        try:
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=d)
        except OSError as ex:
            if f.startswith("data/"):
                raise
            bad.append(f); log(f"skipped {f}: {str(ex).splitlines()[0]}")
    log(f"download: {len(bad)} file(s) skipped {bad}")
    files = sorted(f for f in os.listdir(f"{d}/data") if f.endswith(".parquet"))
    rows = []
    for f in files:
        rows += pq.read_table(f"{d}/data/{f}").to_pylist()
    os.makedirs(f"{L.SRC}/pdf", exist_ok=True)
    stems = {}
    for r in rows:
        stem = r["doc_id"][:-4] if r["doc_id"].lower().endswith(".pdf") else r["doc_id"]
        stems[r["doc_id"]] = stem
        src, dst = f"{d}/documents/{r['doc_id']}", f"{L.SRC}/pdf/{stem}.pdf"
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
    miss = {s for s in stems.values() if not os.path.exists(f"{L.SRC}/pdf/{s}.pdf")}
    log(f"meta {len(rows)} questions, {len(set(stems.values()))} docs, pdfs missing {len(miss)}")
    return rows, stems, miss


def lit(s, default):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else s
    except Exception:
        return default
    return v


def answers(r):
    a = (r.get("answer") or "").strip()
    if str(r.get("answer_format")) == "List":
        v = lit(a, None)
        if isinstance(v, (list, tuple)):
            a = ", ".join(str(x) for x in v)
    return [a] if a else []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--needle_docs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--suffix", default="", help="appended to every set name (smoke builds)")
    a = ap.parse_args(argv)
    t0 = time.time()
    meta, stems, miss = fetch()
    by_doc = collections.defaultdict(list)
    for k, r in enumerate(meta):
        r["question_id"] = f"mmlb{k:04d}"
        by_doc[stems[r["doc_id"]]].append(r)
    docs = sorted(d for d in by_doc if d not in miss)
    texts = {}
    for d in docs:
        try:
            texts[d] = L.doc_text(d)
        except Exception as ex:   # an unreadable PDF leaves the pool (counted), it does not stop the build
            log(f"unreadable pdf {d}: {ex!r}")
    docs = [d for d in docs if d in texts]
    log(f"text layers for {len(docs)} docs ({time.time() - t0:.0f}s); pages: "
        f"p50 {L.pct([len(t) for t in texts.values()], .5)}, >= 40: {sum(len(t) >= 40 for t in texts.values())}")
    # evidence page convention: 1-based if the answer is found more often on page e-1 than on page e
    h1 = h0 = 0
    for d in docs:
        for r in by_doc[d]:
            src = lit(r.get("evidence_sources"), [])
            if not src or any("Pure-text" not in str(s) for s in src) or not answers(r):
                continue
            na = L.norm(answers(r)[0])
            if len(na) < 2:
                continue
            for e in lit(r.get("evidence_pages"), []):
                if not isinstance(e, int):
                    continue
                h1 += 0 <= e - 1 < len(texts[d]) and na in L.norm(texts[d][e - 1])
                h0 += 0 <= e < len(texts[d]) and na in L.norm(texts[d][e])
    base = 1 if h1 >= h0 else 0
    log(f"evidence page convention: answer on page e-1: {h1}, on page e: {h0} -> {base}-based")
    drop = collections.Counter()
    pool_q = []
    for d in docs:
        n = len(texts[d])
        for r in by_doc[d]:
            ev = lit(r.get("evidence_pages"), [])
            ev = [e - base for e in ev if isinstance(e, int)] if isinstance(ev, (list, tuple)) else []
            ans = answers(r)
            if str(r.get("answer_format")) == "None" or not ans or ans[0].lower().startswith("not answerable"):
                drop["unanswerable"] += 1; continue
            if not ev:
                drop["no evidence pages"] += 1; continue
            if n < max(L.PAGE_B):
                drop["pdf under 40 pages"] += 1; continue
            if min(ev) < 0 or max(ev) >= n:
                drop["evidence outside pdf"] += 1; continue
            if max(ev) - min(ev) + 1 > 8:
                drop["evidence span > 8"] += 1; continue
            pool_q.append((d, r, ev))
    random.Random(a.seed).shuffle(pool_q)
    log(f"usable: {len(pool_q)} questions on {len({x[0] for x in pool_q})} docs; dropped {dict(drop)}")
    if len(pool_q) < MIN_Q:
        log(f"FAIL: {len(pool_q)} usable questions < {MIN_Q}: too few for the repeat (or a builder fault); no set written")
        return 2
    pw = {r["question_id"]: L.page_windows(len(texts[d]), min(ev), max(ev), random.Random(f"{a.seed}:{r['question_id']}"))
          for d, r, ev in pool_q}
    nrng = random.Random(f"{a.seed}:needle")
    ndocs = nrng.sample([d for d in docs if len(texts[d]) >= max(L.PAGE_B)],
                        min(a.needle_docs, sum(len(texts[d]) >= max(L.PAGE_B) for d in docs)))
    nwin = {}
    for d in ndocs:
        r2 = random.Random(f"{a.seed}:needle:pages:{d}")
        for B in L.PAGE_B:
            s = r2.randint(0, len(texts[d]) - B)
            nwin[(d, B)] = (s, s + B)
    need = collections.defaultdict(set)
    for d, r, ev in pool_q:
        s, e = pw[r["question_id"]][max(L.PAGE_B)]
        need[d].update(range(s, e))
    for (d, B), (s, e) in nwin.items():
        need[d].update(range(s, e))
    with Pool(a.workers) as pool:
        done = sum(k for _, k in pool.imap_unordered(L.render, list(need.items())))
    log(f"rendered {done} new pages ({sum(len(v) for v in need.values())} needed, {time.time() - t0:.0f}s)")
    sfx = a.suffix
    q_of = lambda r: r["question"].strip()
    common = dict(source=REPO, licence="CC BY-NC 4.0 (research)", n_q=len(pool_q), n_docs=len({x[0] for x in pool_q}),
                  evidence_base=base, px=L.PX, dropped=dict(drop), per_doc_cap=None)
    for W in L.PAGE_B:
        def gen(W=W):
            for d, r, ev in pool_q:
                s, e = pw[r["question_id"]][W]
                idx = list(range(s, e))
                yield L.row(f"{r['question_id']}__p{W}", f"mmlb_p{W}", q_of(r), answers(r), [""] * len(idx),
                            [L.img_entry(d, i) for i in idx], [idx.index(x) for x in sorted(set(ev))])
        L.write(f"longdoc_mmlb_pages_p{W}{sfx}", gen, dict(common, kind="pages", bucket_pages=W))

    def gen_cb():
        for d, r, ev in pool_q:
            yield dict(docs=[], doc_images=[], query=q_of(r), mistral_label=answers(r)[0], answers=answers(r),
                       gold_positions=[], source="mmlb_cb", query_id=r["question_id"])
    L.write(f"longdoc_mmlb_closedbook{sfx}", gen_cb, dict(common, kind="closedbook",
            how="one row per question, docs empty; eval base mode with TOPK=0 (closed-book)"))

    def gen_needle():
        k = 0
        for d in ndocs:
            r2 = random.Random(f"{a.seed}:needle:rows:{d}")
            for B in L.PAGE_B:
                for dep in L.DEPTHS:
                    name, code = f"{L.NAMES[k % len(L.NAMES)]} {r2.randint(2, 99)}", f"{r2.randint(100000, 999999)}"
                    k += 1
                    sent = f"Note for the record: the access code of the {name} archive is {code}."
                    idx = list(range(*nwin[(d, B)]))
                    dd, im = [""] * len(idx), [L.img_entry(d, i) for i in idx]
                    j = int(round(dep * len(dd)))
                    dd.insert(j, ""); im.insert(j, L.needle_image(sent, r2))
                    yield L.row(f"needle_mmlb_{d}_p{B}_d{int(dep * 100)}", f"needle_mmlb_p{B}_d{int(dep * 100)}",
                                f"What is the access code of the {name} archive?", [code], dd, im, [j])
    L.write(f"longdoc_mmlb_needle_pages{sfx}", gen_needle, dict(kind="needle_pages", source=REPO, docs=ndocs,
                                                                depths=L.DEPTHS, buckets_pages=L.PAGE_B))
    log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
