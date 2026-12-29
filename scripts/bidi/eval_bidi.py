"""scripts/eval_mm_docqa.py, unedited, with BidiPISCO in place of PISCO (campaign bidi). Same command line.

A checkpoint trained with `bidi_slots` must be read with the same attention pattern: the stock PISCO ignores the flag
and would compress causally. The flag is read from the checkpoint's config.json. `--config_override bidi_slots=true`
(env CFG of eval_mm_4b.sh) turns it on for a model that lacks it; with `bidi_pairs=false` beside it the mask opens
nothing, which reads a causal model through the attention kernel a bidi_slots model uses (the control read of the
recorded reference). Such a read gets its own `_cfg<hash>` file name, so it is never taken for a plain read."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # scripts/, for eval_mm_docqa and its own imports
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import eval_mm_docqa as E
from bidi_pisco import BidiPISCO

E.PISCO = BidiPISCO

if __name__ == "__main__":
    E.main()
