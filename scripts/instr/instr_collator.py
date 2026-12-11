"""Campaign instr: MultimodalFineTuningCollator with a FIXED instruction on the compressor side.

The parent's OSCAR path (query_dependent=True) prepends "Query: <q>\\n Document: " to each text document and to each
image span, the prefix counting toward the page's <MEM> budget (pisco/mm_collator.py example_chunks / doc_segments,
pisco/mm_utils.py segments_to_chunks). This subclass passes the fixed instruction where the row's question went, so
only the prefix's CONTENT changes; the decoder prompt keeps the real question (eval: scripts/eval_mm_docqa.py
gen_pisco builds it from the row; training: torch_call builds it from queries[i]). No shared file is edited.

  eval:     InstrFineTuningCollator(..., instruction_id="I1")         (scripts/instr/eval_instr.py)
  finetune: ++collator_class=instr_collator.InstrFineTuningCollator ++collator_kwargs.instruction_id=I1,
            PYTHONPATH=scripts/instr                                   (scripts/instr/ft_instr.sbatch)
instruction_id=None and instruction=None = the plain collator (no prefix), token for token.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pisco.mm_collator import MultimodalFineTuningCollator  # noqa: E402

import instructions as INS  # noqa: E402


class InstrFineTuningCollator(MultimodalFineTuningCollator):
    def __init__(self, *args, instruction_id=None, instruction=None, **kwargs):
        if kwargs.get("query_dependent"):
            raise ValueError("InstrFineTuningCollator sets query_dependent itself: the question never reaches the compressor")
        if kwargs.get("compress_query"):
            raise ValueError("InstrFineTuningCollator: compress_query is another round's knob (one variable per round)")
        if instruction_id is not None and instruction is not None:
            raise ValueError("give instruction_id OR instruction, not both")
        text = INS.resolve(str(instruction_id)) if instruction_id is not None else instruction
        kwargs.pop("query_dependent", None)
        super().__init__(*args, query_dependent=text is not None, **kwargs)
        self.instruction_id = instruction_id
        self.instruction = text
        if text is not None:
            print(f"[instr] compressor prefix 'Query: <instruction>\\n Document: ', instruction_id={instruction_id} "
                  f"md5={INS.md5(text)[:8]} text={text[:120]!r}", flush=True)

    def example_chunks(self, docs, doc_images, query):
        # `query` is the row's (cleaned) question: the caller puts it in the decoder prompt. The compressor side gets
        # the fixed instruction instead; None = no prefix at all (query_dependent is False then).
        if self.instruction is None:
            return super().example_chunks(docs, doc_images, query)
        return super().example_chunks(docs, doc_images, self.clean_text(self.instruction))
