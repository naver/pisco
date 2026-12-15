#!/usr/bin/env python3
"""Arm QR (restate-then-answer, campaign_qmem/CAMPAIGN.md gate 4), stdlib only: remove the restated question from
every prediction of an eval result json BEFORE the unchanged judge reads it.

The arm trains on the target  "Question: <the question, whitespace collapsed>\nAnswer: <the original label>"
(scripts/qmem/restate_build.py, RESTATE_FMT). For each record of FILE (in place):
  prediction_restate_raw  = the generated text, as eval_mm_docqa.py wrote it (kept, never lost)
  prediction              = the text after the first "\nAnswer:" that follows "Question:" (else the first bare
                            "Answer:"), stripped
  restate                 = the restated question text (None when the output does not start with "Question:")
  restate_status          = "ok" (Question: ... Answer: ...) | "no_answer" (Question: but no Answer: -> prediction "")
                            | "none" (no restatement: prediction unchanged)
  restate_exact           = normalised restatement == normalised question (lower case, runs of non-alphanumerics
                            -> one space); restate_word_recall = share of the question's content words found in it
Summary gains restate_strip = {n, ok, no_answer, none, exact, exact_share, word_recall_mean, script_md5}.
Idempotent: a file whose summary already has restate_strip is left untouched (requeue-safe).
  python3 -I scripts/qmem/restate_strip.py FILE [FILE ...]
  python3 -I scripts/qmem/restate_strip.py --selftest
Exit 0 = every file stripped (or already stripped); 2 = a file without records.
"""
import hashlib
import json
import os
import re
import sys

RE_NL = re.compile(r"\n\s*Answer:")   # the trained separator; a bare "Answer:" is the fallback
RE_ANY = re.compile(r"Answer:")
STOP = set("a an the of in on at to for from by with and or is are was were be been what which who whom whose when "
           "where why how does do did this that these those it its as than there their his her they he she".split())


def norm(s):
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(s).lower()).split())


def strip_one(pred):
    """-> (answer, restated question or None, status)."""
    text = str(pred or "")
    if not text.lstrip().startswith("Question:"):
        return text, None, "none"
    body = text.lstrip()[len("Question:"):]
    m = RE_NL.search(body) or RE_ANY.search(body)
    if not m:
        return "", body.strip(), "no_answer"
    return body[m.end():].strip(), body[:m.start()].strip(), "ok"


def word_recall(q, r):
    qw = [w for w in norm(q).split() if w not in STOP]
    rw = set(norm(r).split())
    return sum(w in rw for w in qw) / len(qw) if qw else None


def md5_self():
    return hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8]


def strip_file(path):
    d = json.load(open(path))
    recs = d.get("records")
    if not recs:
        print(f"restate_strip: {path} has no records"); return 2
    if "restate_strip" in d.get("summary", {}):
        print(f"restate_strip: {path} already stripped: {d['summary']['restate_strip']}"); return 0
    cnt = {"ok": 0, "no_answer": 0, "none": 0}
    exact, rec_v = 0, []
    for r in recs:
        raw = r.get("prediction", "")
        ans, rq, st = strip_one(raw)
        r["prediction_restate_raw"] = raw
        r["prediction"] = ans
        r["restate"] = rq
        r["restate_status"] = st
        cnt[st] += 1
        if rq is not None:
            ex = norm(rq) == norm(r.get("query", ""))
            r["restate_exact"] = ex
            exact += ex
            wr = word_recall(r.get("query", ""), rq)
            r["restate_word_recall"] = wr
            if wr is not None:
                rec_v.append(wr)
    n = len(recs)
    s = {"n": n, **cnt, "exact": exact, "exact_share": round(exact / n, 4),
         "word_recall_mean": round(sum(rec_v) / len(rec_v), 4) if rec_v else None, "script_md5": md5_self()}
    d.setdefault("summary", {})["restate_strip"] = s
    tmp = path + ".restate_tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)   # a kill mid-write never leaves a cut result file
    print(f"restate_strip: {os.path.basename(path)} " + " ".join(f"{k}={v}" for k, v in s.items()))
    return 0


def selftest():
    cases = [
        ("Question: What is the GDP?\nAnswer: 42", "42", "What is the GDP?", "ok"),
        ("Question: What is the GDP? Answer: 42%", "42%", "What is the GDP?", "ok"),
        ("Question: Name them.\nAnswer: a\nb\nc", "a\nb\nc", "Name them.", "ok"),
        ("Question: Who said 'Answer: yes'?\nAnswer: Bob", "Bob", "Who said 'Answer: yes'?", "ok"),   # newline-led wins
        ("Question: cut at the cap with no answer", "", "cut at the cap with no answer", "no_answer"),
        ("42", "42", None, "none"),
        ("", "", None, "none"),
        ("  Question:  What?\n Answer:  Wind ", "Wind", "What?", "ok"),
    ]
    for pred, a, q, st in cases:
        got = strip_one(pred)
        assert got == (a, q, st), (pred, got)
    assert norm("What is the GDP?") == norm("what is  the gdp") and word_recall("What is the GDP of France?", "GDP France") == 1.0
    print(f"restate_strip selftest: {len(cases)} cases OK (md5 {md5_self()})")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    if not sys.argv[1:]:
        print(__doc__); sys.exit(2)
    rc = 0
    for p in sys.argv[1:]:
        rc = max(rc, strip_file(p))
    sys.exit(rc)
