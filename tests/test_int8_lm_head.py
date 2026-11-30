import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.layers.int8_lm_head import int8_lm_head, pack_lm_head
from nanovllm.utils.context import reset_context, set_context


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class Int8LMHeadTest(unittest.TestCase):
    def test_zero_row_and_tails(self):
        torch.manual_seed(0)
        torch.set_float32_matmul_precision("highest")
        x = torch.randn(1, 1000, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(259, 1000, device=x.device, dtype=x.dtype)
        weight[0].zero_()
        packed, scales = pack_lm_head(weight)
        logits = int8_lm_head(x, packed, scales)
        expected = ((x.float() @ packed.float().T) * scales).to(x.dtype)

        self.assertEqual(logits.shape, (1, 259))
        self.assertEqual(logits.dtype, x.dtype)
        self.assertEqual(logits[0, 0].item(), 0)
        torch.testing.assert_close(logits, expected, rtol=1e-2, atol=2e-3)

    @torch.inference_mode()
    def test_lm_head_dispatch(self):
        self.addCleanup(reset_context)
        with patch("nanovllm.layers.embed_head.dist.get_rank", return_value=0), patch(
            "nanovllm.layers.embed_head.dist.get_world_size", return_value=1
        ):
            head = ParallelLMHead(64, 32).to(device="cuda", dtype=torch.bfloat16)
        head.weight.normal_()
        head.enable_int8()
        self.assertEqual(set(head.state_dict()), {"weight"})
        x = torch.randn(2, 32, device=head.weight.device, dtype=head.weight.dtype)

        with patch("nanovllm.layers.embed_head.int8_lm_head", wraps=int8_lm_head) as project_int8:
            set_context(False)
            self.assertEqual(head(x[:1]).shape, (1, 64))
            project_int8.assert_called_once()
            torch.testing.assert_close(head(x), F.linear(x, head.weight), rtol=0, atol=0)

            cu_seqlens_q = torch.tensor([0, 1], device=x.device, dtype=torch.int32)
            set_context(True, cu_seqlens_q=cu_seqlens_q)
            torch.testing.assert_close(head(x[:1]), F.linear(x[:1], head.weight), rtol=0, atol=0)
            project_int8.assert_called_once()
