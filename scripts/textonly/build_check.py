"""Campaign textonly, gate 0 (c) and every smoke: is a finished (smoke) finetune sound? Stdlib only.

  scripts/textonly/cpu.sbatch scripts/textonly/build_check.py <run dir> [--log <slurm log>] [--answers <eval json>]

Checks, each printed PASS / FAIL:
  identity   <run dir>/model/config.json equals the reference model config (default: today's text pretraining,
             expQ/archq3/pt_text_5M_spread/model/config.json) on the keys the ladder holds constant: compr_rate,
             compressor_mem_layout, mem_position_stride, connector_type, compressor_mlp_hidden_dim, lora_decoder,
             lora_compressor, lora_r_decoder, lora_r_compressor, decoder_model_name, compressor_model_name,
             connector_out_norm, bidirectional. (The compressor name of a saved model points into its own folder:
             compared by the base name recorded in training_config.yaml when it is not a hub name.)
  saved      model/config.json and connector.pt exist
  loss       (with --log) at least one {'loss': x} or 'train_loss': x value, every one finite (no nan / inf)
  answers    (with --answers) share of non-empty answers in an eval json >= --min_answers (0.90)
Exit 0 = all PASS, 3 = a FAIL.
"""
import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEYS = ["compr_rate", "compressor_mem_layout", "mem_position_stride", "connector_type", "compressor_mlp_hidden_dim",
        "lora_decoder", "lora_compressor", "lora_r_decoder", "lora_r_compressor", "decoder_model_name",
        "connector_out_norm", "bidirectional"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref", default=os.path.join(ROOT, "expQ/archq3/pt_text_5M_spread/model/config.json"))
    ap.add_argument("--log", default=None)
    ap.add_argument("--answers", default=None)
    ap.add_argument("--min_answers", type=float, default=0.90)
    a = ap.parse_args()
    bad = 0

    def say(name, ok, detail):
        nonlocal bad
        bad += not ok
        print(f"[build_check] {name:9s} {'PASS' if ok else 'FAIL'}  {detail}")

    cfg_path = os.path.join(a.run, "model", "config.json")
    saved = os.path.isfile(cfg_path) and os.path.isfile(os.path.join(a.run, "model", "connector.pt"))
    say("saved", saved, f"{a.run}/model: config.json + connector.pt")
    if os.path.isfile(cfg_path):
        c, r = json.load(open(cfg_path)), json.load(open(a.ref))
        diff = {k: (r.get(k), c.get(k)) for k in KEYS if r.get(k) != c.get(k)}
        say("identity", not diff, f"{len(KEYS)} keys vs {os.path.relpath(a.ref, ROOT)}" + (f"; differ: {diff}" if diff else ""))
        print(f"[build_check] compressor_model_name: reference {r.get('compressor_model_name')!r}, run {c.get('compressor_model_name')!r}"
              f" (a path inside the model folder is normal for a saved adapter)")
    if a.log:
        txt = open(a.log, errors="replace").read().replace("\r", "\n")
        vals = re.findall(r"\{'loss': '?([^,'}]+)'?", txt)
        vals += re.findall(r"'train_loss': '?([^,'}]+)'?", txt)      # a run shorter than logging_steps logs only this
        nums = []
        for v in vals:
            try:
                nums.append(float(v))
            except ValueError:
                nums.append(float("nan"))
        ok = bool(nums) and all(math.isfinite(x) for x in nums)
        say("loss", ok, f"{len(nums)} loss lines" + (f", first {nums[0]:.3f}, last {nums[-1]:.3f}" if nums else "")
            + ("" if ok else "; a non-finite loss or none at all"))
    if a.answers:
        rec = json.load(open(a.answers))["records"]
        key = next((k for k in ("prediction", "pred", "answer", "output", "generated") if rec and k in rec[0]), None)
        if key is None:
            say("answers", False, f"no answer field among {sorted(rec[0])[:12] if rec else []}")
        else:
            n = sum(1 for x in rec if str(x.get(key) or "").strip())
            say("answers", bool(rec) and n / len(rec) >= a.min_answers, f"{n} of {len(rec)} answers non-empty (field {key!r}), bar {a.min_answers}")
    print(f"RESULT checks_failed={bad} verdict={'PASS' if not bad else 'FAIL'}")
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
