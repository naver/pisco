"""
Tests of the fixes from the core code review of 2026-12-11 (docs/code_review_2026-12-11.md). CPU only, no data,
no download: a tiny Llama built from a config stands in for the compressor.

Run:  python test_codefix.py          (or pytest test_codefix.py -v)
"""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32))


def fake_pisco(compressor, connector):
    cfg = types.SimpleNamespace(lora_compressor=False, freeze_decoder=True, lora_decoder=True, connector_type="mlp",
                                compressor_extra_layers=None, connector_out_norm_init=None)
    return types.SimpleNamespace(config=cfg, compressor=compressor, connector=connector, decoder=None)


class TestResumeFullCompressor(unittest.TestCase):
    """Finding 1: a requeued run with a FULL (non-LoRA) compressor must reload its compressor weights."""

    def _checkpoint(self, d):
        saved = tiny_llama()
        saved.save_pretrained(os.path.join(d, "compressor"))
        conn = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))
        torch.save(conn.state_dict(), os.path.join(d, "connector.pt"))
        return saved

    def _scrambled(self):
        live = tiny_llama()
        with torch.no_grad():
            for p in live.parameters():
                p.add_(1.0)
        return live

    def test_trainer_resume_reloads_the_full_compressor(self):
        from pisco.train import PISCOTrainer
        with tempfile.TemporaryDirectory() as d:
            saved = self._checkpoint(d)
            live = self._scrambled()
            model = fake_pisco(live, nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4)))
            PISCOTrainer._load_from_checkpoint(types.SimpleNamespace(model=model), d)
            for (k, a), b in zip(saved.state_dict().items(), live.state_dict().values()):
                self.assertTrue(torch.equal(a, b), k)

    def test_the_old_call_left_it_at_the_scrambled_weights(self):
        """Documents the bug: compressor=bool(lora_compressor) = False skipped the reload."""
        from pisco.model import load_trainable_state
        with tempfile.TemporaryDirectory() as d:
            saved = self._checkpoint(d)
            live = self._scrambled()
            model = fake_pisco(live, nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4)))
            load_trainable_state(model, d, decoder=False, compressor=False)
            w_saved = saved.state_dict()["model.embed_tokens.weight"]
            self.assertFalse(torch.equal(w_saved, live.state_dict()["model.embed_tokens.weight"]))


class TestComputeMetricsShift(unittest.TestCase):
    """Finding 5: the argmax at position t predicts token t+1."""

    def test_perfect_next_token_predictions_score_one(self):
        from pisco.train import compute_metrics

        class Tok:
            pad_token_id = 0

            def batch_decode(self, rows, skip_special_tokens=True):
                return [" ".join(f"w{int(t)}" for t in r if int(t) != 0) for r in rows]

        model = types.SimpleNamespace(decoder_tokenizer=Tok())
        labels = np.array([[-100, -100, 11, 12, 13], [-100, 21, 22, 23, 24]])
        preds = np.array([[5, 11, 12, 13, 99], [21, 22, 23, 24, 98]])    # preds[t] = labels[t + 1]
        m = compute_metrics((preds.copy(), labels.copy()), model)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["M"], 1.0)


class TestRubricParse(unittest.TestCase):
    """Finding 14: a rubric reply without a JSON verdict is unparseable, never guessed."""

    def test_strict(self):
        from judge_prompts import parse_verdict
        self.assertEqual(parse_verdict('{"verdict": "yes", "reason": "ok"}', "rubric"), 1)
        self.assertEqual(parse_verdict('<think>x</think>{"verdict" : "NO"}', "rubric"), 0)
        self.assertIsNone(parse_verdict("yes, the answer is right", "rubric"))
        self.assertIsNone(parse_verdict("I cannot tell", "rubric"))
        self.assertEqual(parse_verdict("Yes.", "project"), 1)          # the project prompt keeps its rule


class TestPairedJudgeChecks(unittest.TestCase):
    """Finding 2: refuse files scored with different judges; report n_A / n_B / n_paired on stderr."""
    script = os.path.join(HERE, "scripts", "paired_judge.py")

    def _file(self, d, name, judge, prompt="rubric", model="Qwen/Qwen3-8B", n=40, drop=0):
        recs = [{"query_id": f"q{i}", "source": "s", "judge": judge[i % len(judge)]} for i in range(drop, n)]
        summary = {"judge": 0.5}
        if prompt is not None:
            summary["judge_prompt"] = prompt
        if model is not None:
            summary["judge_model"] = model
        p = os.path.join(d, name)
        json.dump({"summary": summary, "records": recs}, open(p, "w"))
        return p

    def _run(self, a, b, *extra):
        return subprocess.run([sys.executable, self.script, a, b, *extra], capture_output=True, text=True)

    def test_same_judge_runs_and_reports_counts(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._file(d, "a.json", [1, 0, 1]), self._file(d, "b.json", [1, 1, 0], drop=5))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("n: A 40, B 35, paired 35", r.stderr)
            self.assertIn("in only one file", r.stderr)
            self.assertIn("ALL", r.stdout)

    def test_different_prompt_is_refused_unless_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            a = self._file(d, "a.json", [1, 0])
            b = self._file(d, "b.json", [1, 1], prompt="project")
            r = self._run(a, b)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("judge prompt differs", r.stderr)
            self.assertEqual(self._run(a, b, "--allow_judge_mismatch").returncode, 0)

    def test_different_model_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._file(d, "a.json", [1, 0]), self._file(d, "b.json", [1, 1], model="Qwen/Qwen3-14B"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("judge model differs", r.stderr)

    def test_unrecorded_judge_is_a_note_not_a_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._file(d, "a.json", [1, 0]), self._file(d, "b.json", [1, 1], model=None))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("not recorded", r.stderr)

    def test_stdout_table_unchanged(self):
        """The table on stdout is what other scripts read: same bytes as the version before the fix."""
        old = os.environ.get("PAIRED_JUDGE_OLD")
        if not old:
            self.skipTest("PAIRED_JUDGE_OLD not set (path to the pre-fix scripts/paired_judge.py)")
        with tempfile.TemporaryDirectory() as d:
            a, b = self._file(d, "a.json", [1, 0, 1, 1]), self._file(d, "b.json", [1, 1, 0, 0])
            new = self._run(a, b).stdout
            ref = subprocess.run([sys.executable, old, a, b], capture_output=True, text=True).stdout
            self.assertEqual(new, ref)


class TestFinetuneOverLengthRefused(unittest.TestCase):
    """Finding 4: a finetune prompt over decoder_max_length raises instead of clipping the answer."""

    def test_raises(self):
        from test_mm_collators import make_ft_collator, make_image
        row = {"docs": ["", "alpha beta gamma"], "doc_images": [make_image(64, 64), None],
               "query": "what is it", "mistral_label": "it is alpha"}
        coll = make_ft_collator(topk_docs=2)
        coll.torch_call([row])                                              # fits in the helper's 256
        coll.decoder_max_length = 12
        with self.assertRaises(ValueError):
            coll.torch_call([row])


class TestAEWindowEdges(unittest.TestCase):
    """Finding 13: no U+FFFD at the edges of a window / cue target (the window option only)."""

    def test_no_replacement_char(self):
        from test_mm_collators import make_image, make_pretrain_collator
        coll = make_pretrain_collator(p_image_ae=1.0, p_text=0.0, p_image_cont=0.0, ae_target_max_tokens=10,
                                      ae_window_p=1.0, ae_window_cue=3, ae_window_sources=["pdfa"])
        orig = coll.compressor_tokenizer.decode
        coll.compressor_tokenizer.decode = lambda ids, **kw: "�" + orig(ids, **kw) + "�"
        text_ids = coll.compressor_tokenizer(" ".join(f"w{i}" for i in range(40)))["input_ids"]
        np.random.seed(0)
        _, decoder_text = coll.prepare_for_image_autoencoding(make_image(64, 64), text_ids, source="pdfa")
        self.assertIsNotNone(coll._last_ae_window)
        self.assertNotIn("�", decoder_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
