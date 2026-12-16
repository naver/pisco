"""scripts/eval_mm_docqa.py, unchanged, on a checkpoint whose compressor keeps a fraction of its feed-forward
neurons (width_mask.py). Env WIDTH_FRAC, WIDTH_MODE (top | first). All arguments go to eval_mm_docqa.main()."""
import os
import sys

REPO = "/beegfs/scratch/user/hdejean/pisco"
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "scripts", "probes"))

import eval_mm_docqa as ev  # noqa: E402
import width_mask  # noqa: E402

FRAC, MODE = float(os.environ["WIDTH_FRAC"]), os.environ.get("WIDTH_MODE", "top")
_orig = ev.PISCO.from_pretrained


def _patched(path, *a, **kw):
    return width_mask.apply_width(_orig(path, *a, **kw), FRAC, MODE)


ev.PISCO.from_pretrained = staticmethod(_patched)
ev.main()
