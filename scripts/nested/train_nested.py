"""pisco/train.py with NestedPISCO in place of PISCO, and a FIXED train / held-out split (the stock split is
unseeded), so two arms train on the same rows in the same order and nll_nested.py can find the rows no arm saw.
Same Hydra command line as pisco/train.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets

import pisco.train as T
from nested_budget import NestedPISCO

SPLIT_SEED = 1234
_tts = datasets.Dataset.train_test_split


def _fixed_split(self, *a, **k):
    k.setdefault("seed", SPLIT_SEED)
    return _tts(self, *a, **k)


datasets.Dataset.train_test_split = _fixed_split
T.PISCO = NestedPISCO

if __name__ == "__main__":
    T.main()
