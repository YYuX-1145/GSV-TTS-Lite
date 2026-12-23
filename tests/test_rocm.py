"""ROCm device selection and masked attention checks. No pretrained weights required."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm GPU required")
class RocmTests(unittest.TestCase):
    def test_device_and_legacy_flags(self):
        from gsv_tts import TTS
        from gsv_tts.Config import asr_model_kwargs, device, dtype, global_config

        self.assertEqual(device.type, "cuda")
        self.assertEqual(dtype, torch.float16)
        self.assertEqual(asr_model_kwargs(True), {"device_map": str(device), "dtype": dtype})
        with (
            patch("gsv_tts.TTS.check_pretrained_models"),
            patch.object(global_config, "models_dir", None),
            patch.object(global_config, "use_jieba_fast", None),
            patch.dict(os.environ),
            patch.object(sys, "path", sys.path.copy()),
            patch.dict("sys.modules", {"triton": None, "flash_attn": None}),
        ):
            cfg = TTS(use_flash_attn=True, use_torch_compile=True).tts_config
            self.assertFalse(cfg.use_flash_attn)
            self.assertFalse(cfg.use_torch_compile)
            self.assertEqual(cfg.device, device)
            with patch.dict(os.environ, FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"):
                self.assertFalse(TTS(use_flash_attn=True).tts_config.use_flash_attn)

    def test_flash_decode_graph(self):
        from gsv_tts import TTS
        from gsv_tts.Config import device, global_config

        bundled = Path(sys.prefix) / "optional" / "fa-triton-hx470" / "flash_attn"
        setting = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE")
        if setting != "TRUE" and (
            setting is not None or not bundled.is_dir() or os.name != "nt"
            or not torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1150")
        ):
            self.skipTest("AMD FlashAttention unavailable or disabled")

        with (
            patch("gsv_tts.TTS.check_pretrained_models"),
            patch.object(global_config, "models_dir", None),
            patch.object(global_config, "use_jieba_fast", None),
        ):
            cfg = TTS().tts_config
            self.assertTrue(cfg.use_flash_attn)
            self.assertTrue(TTS(use_flash_attn=True).tts_config.use_flash_attn)
            self.assertFalse(TTS(use_flash_attn=False).tts_config.use_flash_attn)
            self.assertFalse(TTS(use_flash_attn=True, dtype="float32").tts_config.use_flash_attn)
            with patch.dict(os.environ, FLASH_ATTENTION_TRITON_AMD_ENABLE="FALSE"):
                self.assertFalse(TTS(use_flash_attn=True).tts_config.use_flash_attn)

        import flash_attn
        from flash_attn import flash_attn_with_kvcache
        if setting is None:
            self.assertEqual(Path(flash_attn.__file__).parent.resolve(), bundled.resolve())
        opts = dict(device=cfg.device, dtype=cfg.dtype)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            for batch, capacity in ((1, 512), (1, 768), (1, 1024), (4, 512), (4, 1024), (8, 512), (8, 1024)):
                q, k, v = torch.randn(batch, 1, 3, 16, 32, **opts).unbind(2)
                kc, vc = torch.randn(2, batch, 1024, 16, 32, **opts)[:, :, :capacity].unbind()
                lengths = torch.arange(batch, dtype=torch.int32, device=cfg.device)

                def decode():
                    return flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lengths, causal=True)

                decode()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = decode()
                for pos in (249, capacity - batch):
                    lengths.copy_(torch.arange(pos, pos + batch, dtype=torch.int32, device=cfg.device))
                    k.normal_()
                    v.normal_()
                    graph.replay()
                    for j, n in enumerate(lengths.tolist()):
                        torch.testing.assert_close(kc[j, n], k[j, 0])
                        torch.testing.assert_close(vc[j, n], v[j, 0])
                        ref = F.scaled_dot_product_attention(
                            q[j].float().cpu().transpose(0, 1),
                            kc[j, :n + 1].float().cpu().transpose(0, 1),
                            vc[j, :n + 1].float().cpu().transpose(0, 1),
                        )
                        torch.testing.assert_close(out[j].float().cpu(), ref.transpose(0, 1), atol=2e-3, rtol=2e-3)

    @torch.inference_mode()
    def test_gemv_decode(self):
        from gsv_tts.Config import device
        from gsv_tts.GPT_SoVITS.GPT.t2s_model import T2SBlock
        from gsv_tts.GPT_SoVITS.GPT.utils import compiled_gemv_decode, post_attention

        if os.name != "nt" or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1150":
            self.skipTest("Requires Windows gfx1150")
        compiled = compiled_gemv_decode()
        if compiled is None:
            self.skipTest("Missing Inductor GEMV options")
        project, finish = compiled
        torch.manual_seed(123)
        block = T2SBlock(512, 16).eval().to(device=device, dtype=torch.float16)
        for scale in (0.125, 1.0, 4.0):
            x, residual = torch.randn(2, 1, 1, 512, device=device, dtype=torch.float16).unbind()
            x = x * scale
            torch.testing.assert_close(project(x, block.qkv), block.qkv(x), atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(
                finish(block, x, residual), post_attention(block, x, residual),
                atol=3e-3, rtol=3e-3,
            )

    def test_masked_sdpa(self):
        from gsv_tts.Config import SDPBACKEND, choose_attention_backend, device

        if os.name == "nt" and torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1150"):
            with patch.dict(os.environ, TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="0"):
                self.assertEqual(choose_attention_backend(), SDPBackend.MATH)

        # The short bucket shares storage with a larger one. Each row has a different prefix.
        opts = dict(device=device, dtype=torch.float16)
        k, v = torch.randn(2, 2, 16, 1024, 32, **opts)[:, :, :, :512].unbind()
        q = torch.randn(2, 16, 1, 32, **opts)
        lengths = torch.tensor([73, 251], device=device)
        mask = (torch.arange(512, device=device) < lengths[:, None])[:, None, None, :]
        with sdpa_kernel(SDPBACKEND):
            actual = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        reference = F.scaled_dot_product_attention(
            q.float().cpu(), k.float().cpu(), v.float().cpu(), attn_mask=mask.cpu()
        )
        torch.testing.assert_close(actual.float().cpu(), reference, rtol=2e-3, atol=1e-3)
