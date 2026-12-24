"""Label-and-value check: do the slots keep a value TOGETHER WITH what it refers to?

Input: a reference text of each page / passage (pages: the uncompressed model's transcription; text: the passage itself)
and the text a model rebuilds from the slots alone (the stage-2 autoencoding read, scripts/longdoc/mem_recall.py for
pages, scripts/evalcheck/text_rebuild.py for text).

For every VALUE of the reference (family "number": a token with a digit; family "name": a capitalised word that does
not open a sentence) and its LABEL (the content words within +-W tokens of it in the reference):
  kept        the value occurs in the rebuilt text
  bound       the value occurs AND >= half of its label words stand within +-2W tokens of that occurrence
  ordered     the value occurs AND the nearest reference token before it and the nearest after it stand within 3
              tokens on the same side (catches two cells swapped inside one row)
Scores per page, then the mean over pages (pages with no value of the family are skipped):
  value recall = kept / values      bound recall = bound / values      binding rate = bound / kept
Floor: the same scores after the values of the rebuilt text are shuffled among their own positions (the values are all
still there, only their places change): a check that sees binding must fall under it.

  python3 -I scripts/evalcheck/binding.py --ref REF.json --model NAME=FILE.json [NAME=FILE.json ...] [--pair A,B]
  REF.json / FILE.json: {"records": [{"query_id", "text", ...}]}   (--ref-field docs: reference = the passage text)
"""
import argparse
import json
import random
import re
import sys

W = 5
STOP = set("the and for are was were with that this from has have had not his her its their they she him who what which "
           "when where how many much than more about there been into after before over also both per all any can will "
           "one two of in on to a an is it by at as be or did does do no yes if but so we you he i".split())
TOK = re.compile(r"\d[\d,]*(?:\.\d+)?|[A-Za-z]+(?:['’][a-z]+)?")
SENT_END = re.compile(r"[.!?:;\n|•\-–—]\s*$")


def tokens(text):
    """[(norm, kind, raw)] kind: 'num' | 'name' | 'word'. A capitalised word counts as a name unless it opens a line or a
    sentence (the previous non-space character ends one)."""
    out = []
    for m in TOK.finditer(text):
        raw = m.group(0)
        if raw[0].isdigit():
            out.append((raw.replace(",", "").rstrip("."), "num", raw))
            continue
        low = raw.lower()
        before = text[:m.start()]
        opens = (not before.strip()) or bool(SENT_END.search(before))
        kind = "name" if (raw[0].isupper() and not opens and len(raw) > 2 and low not in STOP) else "word"
        out.append((low, kind, raw))
    return out


def content(tok):
    return tok[1] != "num" and len(tok[0]) > 2 and tok[0] not in STOP


def items(ref, family):
    """[(value, label set, prev token, next token)] for every value occurrence of the reference."""
    res = []
    for i, t in enumerate(ref):
        if t[1] != family:
            continue
        lab = {x[0] for x in ref[max(0, i - W):i] + ref[i + 1:i + 1 + W] if content(x) and x[0] != t[0]}
        prev = next((x[0] for x in reversed(ref[max(0, i - 4):i]) if x[1] == "num" or content(x)), None)
        nxt = next((x[0] for x in ref[i + 1:i + 5] if x[1] == "num" or content(x)), None)
        res.append((t[0], lab, prev, nxt))
    return res


def score(ref_items, hyp):
    """(n, kept, labelled, bound, ordered_n, ordered) over the items of one page."""
    pos = {}
    for j, t in enumerate(hyp):
        pos.setdefault(t[0], []).append(j)
    n = kept = labelled = bound = on = ordered = 0
    for v, lab, prev, nxt in ref_items:
        n += 1
        occ = pos.get(v, [])
        if occ:
            kept += 1
        if lab:
            labelled += 1
            best = 0.0
            for j in occ:
                win = {x[0] for x in hyp[max(0, j - 2 * W):j + 1 + 2 * W]}
                best = max(best, len(lab & win) / len(lab))
            bound += best >= 0.5
        if prev is not None and nxt is not None:
            on += 1
            for j in occ:
                if prev in {x[0] for x in hyp[max(0, j - 3):j]} and nxt in {x[0] for x in hyp[j + 1:j + 4]}:
                    ordered += 1
                    break
    return n, kept, labelled, bound, on, ordered


def shuffled(hyp, family, rng):
    idx = [j for j, t in enumerate(hyp) if t[1] == family]
    vals = [hyp[j] for j in idx]
    rng.shuffle(vals)
    out = list(hyp)
    for j, t in zip(idx, vals):
        out[j] = t
    return out


def page_scores(ref_text, hyp_text, family, rng=None, n_shuffle=0):
    ref, hyp = tokens(ref_text), tokens(hyp_text)
    it = items(ref, family)
    if not it:
        return None
    n, kept, labelled, bound, on, ordered = score(it, hyp)
    d = {"n": n, "value": kept / n, "bound": bound / labelled if labelled else None,
         "ordered": ordered / on if on else None, "rate": (bound / kept) if kept else None}
    if n_shuffle:
        fb = fo = 0.0
        for _ in range(n_shuffle):
            _, _, lab2, b2, on2, o2 = score(it, shuffled(hyp, family, rng))
            fb += (b2 / lab2) if lab2 else 0.0
            fo += (o2 / on2) if on2 else 0.0
        d["bound_floor"] = fb / n_shuffle if labelled else None
        d["ordered_floor"] = fo / n_shuffle if on else None
    return d


def word_recall(ref_text, hyp_text):
    r = {t[0] for t in tokens(ref_text) if content(t) or t[1] == "num"}
    h = {t[0] for t in tokens(hyp_text)}
    return len(r & h) / len(r) if r else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def boot(diffs, rng, B=2000):
    diffs = [d for d in diffs if d is not None]
    if not diffs:
        return float("nan"), float("nan"), float("nan"), 0
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(B))
    return m, bs[int(.025 * B)], bs[int(.975 * B)], len(diffs)


def load(path, field="text"):
    if path.endswith(".jsonl"):
        recs = [json.loads(l) for l in open(path)]
    else:
        recs = json.load(open(path))["records"]
    out = {}
    for r in recs:
        t = r[field]
        if isinstance(t, list):          # text sets: the passages; the gold ones when gold_positions is given
            gp = r.get("gold_positions") or range(len(t))
            t = "\n".join(t[g] for g in gp if g < len(t))
        out[r["query_id"]] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-field", default="text")
    ap.add_argument("--model", nargs="+", required=True, help="NAME=FILE.json")
    ap.add_argument("--pair", nargs="*", default=[], help="A,B : paired difference B - A with a bootstrap CI over pages")
    ap.add_argument("--families", default="num,name")
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--self-test", action="store_true", help="reference against itself: every score must be 1")
    a = ap.parse_args()
    rng = random.Random(0)
    ref = load(a.ref, a.ref_field)
    models = dict(m.split("=", 1) for m in a.model)
    hyp = {k: load(f) for k, f in models.items()}
    if a.self_test:
        hyp["REFERENCE (must be 100)"] = ref
    ids = sorted(set(ref).intersection(*[set(h) for h in hyp.values()]))
    print(f"pages / passages scored: {len(ids)}   window W={W}")
    per = {}
    for fam in a.families.split(","):
        label = {"num": "numbers", "name": "names (capitalised words)"}[fam]
        print(f"\n== family: {label}")
        print(f"{'model':28s} {'pages':>5s} {'values/page':>11s} | {'word recall %':>13s} {'value recall %':>14s} "
              f"{'bound recall %':>14s} {'(floor %)':>9s} {'ordered recall %':>16s} {'(floor %)':>9s} {'binding rate %':>14s}")
        for k, h in hyp.items():
            S = {q: page_scores(ref[q], h[q], fam, rng, a.shuffles) for q in ids}
            per[(k, fam)] = S
            ok = [s for s in S.values() if s]
            wr = mean([word_recall(ref[q], h[q]) for q in ids])
            print(f"{k:28s} {len(ok):5d} {mean([s['n'] for s in ok]):11.1f} | {100 * wr:13.1f} "
                  f"{100 * mean([s['value'] for s in ok]):14.1f} {100 * mean([s['bound'] for s in ok]):14.1f} "
                  f"{100 * mean([s.get('bound_floor') for s in ok]):9.1f} {100 * mean([s['ordered'] for s in ok]):16.1f} "
                  f"{100 * mean([s.get('ordered_floor') for s in ok]):9.1f} {100 * mean([s['rate'] for s in ok]):14.1f}")
        for p in a.pair:
            A, B = p.split(",")
            for key, name in (("value", "value recall"), ("bound", "bound recall"), ("ordered", "ordered recall")):
                d = [(per[(B, fam)][q][key] - per[(A, fam)][q][key]) if per[(A, fam)][q] and per[(B, fam)][q]
                     and per[(A, fam)][q][key] is not None and per[(B, fam)][q][key] is not None else None for q in ids]
                m, lo, hi, n = boot(d, rng)
                print(f"   {B} - {A}  {name:15s} {100 * m:+5.1f} pt [{100 * lo:+.1f}, {100 * hi:+.1f}]  n={n} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
