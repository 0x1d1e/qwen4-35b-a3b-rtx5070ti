#!/usr/bin/env python3
"""Regression & invariant tests for Wave 106 DFlash2 Q4_0 codec and PyTorch forward parity."""
import os
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import train_dflash2_coding as df


class TestDFlash2Q4Codec(unittest.TestCase):
    def test_q4_0_roundtrip_accuracy(self):
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.float32) * 0.05
        raw = df.quantize_q4_0_bytes(w)
        self.assertEqual(len(raw), (64 * 128 // 32) * 18)
        w_rec = df.dequantize_q4_0_bytes(raw, (64, 128))
        cos = torch.nn.functional.cosine_similarity(w.flatten(), w_rec.flatten(), dim=0).item()
        self.assertGreater(cos, 0.992, f"Q4_0 roundtrip cosine too low: {cos}")

    def test_q4iq_identity_rewrite(self):
        base = "models/DFlash2/dflash2_q4.q4iq"
        if not os.path.exists(base):
            self.skipTest("Base DFlash2 model not present")
        codec = df.Q4IQCodec(base)
        self.assertEqual(len(codec.entries), 66)
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "copy.q4iq")
            # Rewrite with empty updated_tensors -> must be byte-identical
            codec.write_updated(out, {})
            self.assertEqual(os.path.getsize(out), os.path.getsize(base))
            c2 = df.Q4IQCodec(out)
            self.assertEqual(len(c2.entries), 66)
            for name in df.UNTOUCHED_TENSOR_NAMES:
                self.assertEqual(codec.read_raw(name), c2.read_raw(name))

    def test_causal_prefix_invariance(self):
        """Mutating future taps[t:] must NOT alter draft predictions at anchor t."""
        torch.manual_seed(1)
        m = df.DFlash2Model()
        for p in m.parameters():
            nn_val = torch.randn_like(p, dtype=torch.float32) * 0.02
            p.data.copy_(nn_val.to(torch.bfloat16))
        m.eval()
        S = 24
        taps1 = torch.randn(S, 10240, dtype=torch.bfloat16)
        taps2 = taps1.clone()
        taps2[12:] = torch.randn(S - 12, 10240, dtype=torch.bfloat16) * 5.0  # corrupt future
        ctx_pos = torch.arange(S, dtype=torch.int64)
        blk_emb = torch.randn(1, 8, 2048, dtype=torch.bfloat16)
        ctx_lens = torch.tensor([12], dtype=torch.int64)
        abs_pos = torch.tensor([12], dtype=torch.int64)
        with torch.no_grad():
            y1 = m.forward_blocks(taps1, ctx_pos, blk_emb, ctx_lens, abs_pos)
            y2 = m.forward_blocks(taps2, ctx_pos, blk_emb, ctx_lens, abs_pos)
        max_diff = (y1.float() - y2.float()).abs().max().item()
        self.assertEqual(max_diff, 0.0, f"Future tap leak detected: max_diff={max_diff}")



    def test_q4_0_ste_matches_codec(self):
        torch.manual_seed(7)
        w = torch.randn(32, 64, dtype=torch.float32) * 0.1
        w_ste = df.q4_0_ste(w)
        w_codec = df.dequantize_q4_0_bytes(df.quantize_q4_0_bytes(w), (32, 64))
        max_diff = (w_ste - w_codec).abs().max().item()
        self.assertEqual(max_diff, 0.0, f"STE Q4_0 diverged from binary codec: max_diff={max_diff}")


    def test_topk_soft_kl_zero_on_identical(self):
        torch.manual_seed(3)
        logits = torch.randn(4, 7, 128, dtype=torch.float32) * 2.0
        kl, am = df.topk_soft_kl_loss(logits, logits, topk=128, temp=1.0)
        self.assertLess(kl.abs().max().item(), 1e-4)
        self.assertTrue(torch.equal(am, logits.argmax(dim=-1)))

if __name__ == "__main__":
    unittest.main()
