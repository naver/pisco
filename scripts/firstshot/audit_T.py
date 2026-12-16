"""Arm T prompt-length check (campaign firstshot, gate 3; hand-off aedef7), CPU only: the 32,000 arm-T rows through
`MultimodalFineTuningCollator` at compressor_max_length 1024; rows whose decoder prompt is over --max_len (the
collator raises on them, so one such row kills a finetune). Reuses scripts/audit_prompt_lengths.py unchanged: only
its set list and the collator's compressor_max_length are replaced here.
  scripts/firstshot/cpu.sbatch audit_T.py [--max_len 1024] [--workers 8]      (options of the shared script)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import audit_prompt_lengths as A  # noqa: E402

CML = int(os.environ.get("AUDIT_CML", 1024))        # control: AUDIT_CML=256 AUDIT_ONLY=firstshot_text_ft_4k_teacher
A.SETS = {"docpages_20k_1m_teacher": (f"{A.MAIN}/data/mm_ft_docpages_20k_1m_teacher", 20000),
          "natural_8k_teacher": (f"{A.MAIN}/data/mm_ft_natural_8k_teacher", 8000),
          "firstshot_text_ft_4k_teacher": (f"{A.MAIN}/data/firstshot_text_ft_4k_teacher", 4000)}
if os.environ.get("AUDIT_ONLY"):
    A.SETS = {k: v for k, v in A.SETS.items() if k == os.environ["AUDIT_ONLY"]}
_orig = A._collator


def _collator(compress_query, max_len):
    coll = _orig(compress_query, max_len)
    coll.compressor_max_length = CML      # read at call time (pisco/mm_collator.py example_chunks)
    return coll


A._collator = _collator                   # Pool workers are forked, so they inherit the patch

if __name__ == "__main__":
    print(f"arm T audit: compressor_max_length {CML}, sets {list(A.SETS)}", flush=True)
    A.main()
