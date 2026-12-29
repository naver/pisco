"""pisco/train.py with BidiPISCO in place of PISCO (campaign bidi). Same Hydra command line as pisco/train.py,
plus --config-path=<repo>/pisco/configs (Hydra looks for the configs next to the main script).

The flag comes from the command line: `++model_config_overrides.bidi_slots=true` (a start checkpoint has no such
field, so BidiPISCO.from_pretrained sets it itself). With the flag off this is pisco/train.py on today's model.
Nothing else is changed: same split, same trainer, same saving (the flag is written to the saved config.json)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pisco.train as T
from bidi_pisco import BidiPISCO

T.PISCO = BidiPISCO

if __name__ == "__main__":
    T.main()
