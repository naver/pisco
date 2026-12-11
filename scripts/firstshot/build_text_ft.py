"""First-shot campaign, arm T (text questions in the finetune): 4,000 TEXT question rows in the finetune schema
(docs, doc_images all None, query, mistral_label, answers, gold_positions, source, query_id). CPU (SLURM).
Labels are dataset gold here; scripts/relabel_mm_teacher.py replaces `mistral_label` by the teacher's answer
(uncompressed Qwen3.5-4B on the raw text, same prompt as every finetune row), gold kept in `answers`.

  2,000 HotpotQA TRAIN (distractor config): the 2 supporting paragraphs + 2 of its distractors, shuffled, so the
        finetune's 4-document cut (topk_docs 4) never drops a gold paragraph. Eval set = HotpotQA validation.
  2,000 MRQA TRAIN in-domain subsets (SQuAD, NewsQA, TriviaQA-web, SearchQA, NaturalQuestions; 400 each; the
        HotpotQA subset is left out): one passage per question, <= --max_tokens tokens (the eval MRQA set is the six
        OUT-of-domain test subsets). A passage longer than the finetune's text cut (compressor_max_length 256) needs
        that cut raised for arm T: the dry run of the arm counts it.
Any question whose normalised text is a question of an eval_data set is left out.
  python -u scripts/firstshot/build_text_ft.py --out data/firstshot_text_ft_4k
"""
import argparse, collections, json, os, random, re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from build_mm_finetune import ft_features  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
NORM = lambda q: re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()
MRQA = {"SQuAD": 400, "NewsQA": 400, "TriviaQA-web": 400, "SearchQA": 400, "NaturalQuestionsShort": 400}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_hotpot", type=int, default=2000)
    ap.add_argument("--max_tokens", type=int, default=1000)
    ap.add_argument("--scale", type=float, default=1.0, help="smoke")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"refusing to overwrite {a.out}"
    import datasets
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    block = set()
    for e in ["text_hotpotqa_1500", "text_mrqa_ood_1500", "longdoc_text_1500", "mm_docqa_1500_1m", "mm_naturalqa_1500"]:
        d = datasets.load_from_disk(str(ROOT / "eval_data" / e)); d = d["train"] if isinstance(d, datasets.DatasetDict) else d
        block.update(NORM(q) for q in d["query"])
    rng = random.Random(a.seed)
    rows, st = [], collections.Counter()
    hp = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    for i in rng.sample(range(len(hp)), len(hp)):
        if st["hotpot"] >= int(a.n_hotpot * a.scale):
            break
        o = hp[i]
        if NORM(o["question"]) in block:
            st["hotpot_in_eval"] += 1; continue
        sup = set(o["supporting_facts"]["title"])
        paras = [(t, f"{t}: " + "".join(s).strip()) for t, s in zip(o["context"]["title"], o["context"]["sentences"])]
        gold = [p for p in paras if p[0] in sup]; other = [p for p in paras if p[0] not in sup]
        if len(gold) != 2 or len(other) < 2:
            st["hotpot_bad"] += 1; continue
        docs = gold + rng.sample(other, 2); rng.shuffle(docs)
        rows.append({"docs": [p for _, p in docs], "doc_images": [None] * 4, "query": o["question"],
                     "mistral_label": o["answer"], "answers": [o["answer"]],
                     "gold_positions": [j for j, (t, _) in enumerate(docs) if t in sup],
                     "source": f"text_hotpot_{o['type']}", "query_id": f"hotpot-train-{o['id']}"})
        st["hotpot"] += 1
    quota = {k: int(v * a.scale) for k, v in MRQA.items()}; got = collections.Counter()
    mr = datasets.load_dataset("mrqa-workshop/mrqa", split="train", streaming=True)
    for r in mr:
        s = r["subset"]
        if s not in quota or got[s] >= quota[s]:
            if all(got[k] >= quota[k] for k in quota):
                break
            continue
        q, c = (r["question"] or "").strip(), " ".join((r["context"] or "").split())
        ans = [x for x in (r.get("answers") or []) if x]
        if not q or not c or not ans or NORM(q) in block:
            st["mrqa_skip"] += 1; continue
        c = re.sub(r"\[(PAR|DOC|TLE|SEP)\]", " ", c); c = " ".join(c.split())
        if ntok(c) > a.max_tokens:
            st["mrqa_too_long"] += 1; continue
        rows.append({"docs": [c], "doc_images": [None], "query": q, "mistral_label": ans[0], "answers": ans,
                     "gold_positions": [0], "source": f"text_mrqa_{s}", "query_id": f"mrqa-train-{r['qid']}"})
        got[s] += 1
    rng.shuffle(rows)
    lens = sorted(sum(ntok(d) for d in r["docs"]) for r in rows[:500])
    ds = datasets.Dataset.from_list(rows, features=ft_features())
    datasets.DatasetDict({"train": ds}).save_to_disk(a.out)
    rep = {"rows": len(rows), "by_source": dict(collections.Counter(r["source"] for r in rows)), "skipped": dict(st),
           "mrqa": dict(got), "text_tokens_per_row": {"p10": lens[len(lens) // 10], "p50": lens[len(lens) // 2],
                                                     "p90": lens[9 * len(lens) // 10], "max": lens[-1]}}
    json.dump(rep, open(os.path.join(a.out, "build.json"), "w"), indent=1)
    print("REPORT", json.dumps(rep))
    want = int(a.n_hotpot * a.scale) + sum(quota.values())
    print("HEALTH", "OK" if len(rows) == want else f"FAIL {len(rows)} of {want}")
    return 0 if len(rows) == want else 3


if __name__ == "__main__":
    rc = main(); sys.stdout.flush(); os._exit(rc)
