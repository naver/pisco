"""Campaign instr (campaign_instr/CAMPAIGN.md, "Arms"): the fixed instructions given to the compressor.

ONE string per id, identical for every row, page, set and question (hard rule 9): it never contains the question or
anything else from the row. It enters exactly where the question entered in campaign qcomp, the OSCAR prefix
"Query: <text>\\n Document: " before each image span and each text document; only <text> varies, never the frame.
Stdlib only.

  I0  the content-free format control (separates the prefix's frame from what it says)
  I1  generic: key facts, numbers and names
  I2  numbers-first: every number, name and table cell
  <id>x<k>  the instruction repeated k times, space-joined: G0 (c)'s counter known-positive only, never an arm
"""
import hashlib
import re

INSTRUCTIONS = {
    "I0": "A question will be asked about this document.",
    "I1": "Keep the key facts, numbers and names of this document.",
    "I2": "Record every number, name and table cell exactly.",
}
MAX_TOKENS = 16   # compressor tokens per instruction (CAMPAIGN.md "Arms"); eval_instr.py checks it at start-up


def resolve(pid: str) -> str:
    """The fixed string of an instruction id ("I1") or of a repeat ("I1x20")."""
    m = re.fullmatch(r"(I\d+)(?:x(\d+))?", pid)
    if not m or m.group(1) not in INSTRUCTIONS:
        raise ValueError(f"unknown instruction id {pid!r} (known: {sorted(INSTRUCTIONS)}, or <id>x<k>)")
    k = int(m.group(2) or 1)
    if k < 1:
        raise ValueError(f"repeat count must be >= 1 in {pid!r}")
    return " ".join([INSTRUCTIONS[m.group(1)]] * k)


def md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    for k, v in INSTRUCTIONS.items():
        print(k, md5(v)[:8], repr(v))
