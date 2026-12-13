"""The measurement's merge, on small CPU tensors only; no weights or packages are downloaded."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import merge_lora
from test_plumbing import ROOT, scratch

TENSORS = all(importlib.util.find_spec(name) for name in ("torch", "safetensors"))


class MergeSourceTests(unittest.TestCase):
    def test_the_measurements_merge_is_committed_byte_identical(self):
        self.assertEqual(hashlib.sha256((ROOT / "merge_lora.py").read_bytes()).hexdigest(),
                         "541fb1c6e7ef3c6574b729b845e45aa91b98378fdc7b1e9cdd19fafb3aba0d03")


@unittest.skipUnless(TENSORS, "needs an existing Python with torch and safetensors for small CPU tensors")
class MergeTensorTests(unittest.TestCase):
    def fixture(self, *, zero=False, unmapped=False):
        import torch
        from safetensors.torch import save_file
        base, adapter, out = (scratch() / name for name in ("base", "adapter", "merged"))
        base.mkdir()
        adapter.mkdir()
        names = [f"model.language_model.layers.{layer}.self_attn.q_proj.weight" for layer in range(2)]
        weights, lora = {}, {}
        for layer, name in enumerate(names):
            shard = f"model-{layer}.safetensors"
            save_file({name: torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16)}, str(base / shard), metadata={"format": "pt"})
            weights[name] = shard
            module = "missing" if unmapped else "self_attn.q_proj"
            stem = f"base_model.model.model.layers.{layer}.{module}"
            lora[f"{stem}.lora_A.weight"] = torch.tensor([[.25, .5]], dtype=torch.bfloat16)
            lora[f"{stem}.lora_B.weight"] = torch.tensor([[0.], [0.]] if zero and layer == 0 else [[.5], [1.]], dtype=torch.bfloat16)
        # One shard is copied without any adapter arithmetic.
        weights["other.weight"] = "other.safetensors"
        save_file({"other.weight": torch.tensor([5.])}, str(base / "other.safetensors"), metadata={"format": "pt"})
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))
        (base / "config.json").write_text("{}")
        (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2, "bias": "none"}))
        save_file(lora, str(adapter / "adapter_model.safetensors"))
        return base, adapter, out

    def merge(self, base, adapter, out):
        log = io.StringIO()
        with patch.object(sys, "argv", ["merge_lora.py", "merge", str(base), str(adapter), str(out)]), contextlib.redirect_stdout(log):
            merge_lora.main()
        return log.getvalue()

    def test_mapped_merge_changes_every_adapted_weight_with_one_rounding(self):
        import torch
        from safetensors.torch import load_file
        base, adapter, out = self.fixture()
        log = self.merge(base, adapter, out)
        pairs, scale, weights = merge_lora.plan(base, adapter)
        lora = load_file(str(adapter / "adapter_model.safetensors"))
        for name, (a, b) in pairs.items():
            before = load_file(str(base / weights[name]))[name]
            after = load_file(str(out / weights[name]))[name]
            self.assertFalse(torch.equal(before, after))
            self.assertTrue(torch.equal(after, (before.float() + scale * (lora[b].float() @ lora[a].float())).to(before.dtype)))
        self.assertEqual((base / "other.safetensors").read_bytes(), (out / "other.safetensors").read_bytes())
        self.assertIn("2 of 2 adapted weights changed", log)
        self.assertEqual(log.count("sha256"), 2)

    def test_unmapped_key_refuses_by_name_before_output(self):
        base, adapter, out = self.fixture(unmapped=True)
        with self.assertRaisesRegex(SystemExit, "the base holds no model.language_model.layers.0.missing.weight"):
            self.merge(base, adapter, out)
        self.assertFalse(out.exists())

    def test_any_unchanged_adapted_weight_stops(self):
        base, adapter, out = self.fixture(zero=True)
        with self.assertRaisesRegex(SystemExit, "1 of 2 adapted weights are unchanged.*layers.0.self_attn.q_proj.weight"):
            self.merge(base, adapter, out)


if __name__ == "__main__":
    unittest.main()
