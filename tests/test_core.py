"""Tests unitarios (stdlib unittest) para Portable-AI-USB."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_portable import bins, core, gguf, models, planner, presets, runner


def _make_sys(free_vram_gib: float = 15.0, free_ram_gib: float = 24.0, is_usb: bool = True) -> models.SystemInfo:
    dev = models.DeviceInfo(
        backend="cuda", device_id="CUDA0", name="TestGPU",
        total_mib=int((free_vram_gib + 1) * 1024), free_mib=int(free_vram_gib * 1024),
        fp16=True, compute_cap="8.9", score=1400.0,
    )
    vk = models.DeviceInfo(
        backend="vulkan", device_id="Vulkan0", name="TestGPU",
        total_mib=int((free_vram_gib + 1) * 1024), free_mib=int(free_vram_gib * 1024),
        fp16=True, matrix_cores="NV_coopmat2", score=950.0,
    )
    vk_old = models.DeviceInfo(
        backend="vulkan", device_id="Vulkan1", name="OldGPU",
        total_mib=8192, free_mib=7372, fp16=False, matrix_cores="none", score=185.0,
    )
    bi_cu = models.BackendInfo("cuda", "CUDA", "/bin/cuda", "/bin/cuda/llama-cli", "/bin/cuda/llama-server", "/bin/cuda/llama-bench")
    bi_vk = models.BackendInfo("vulkan", "Vulkan", "/bin/vk", "/bin/vk/llama-cli", "/bin/vk/llama-server", "/bin/vk/llama-bench")
    return models.SystemInfo(
        os_name="TestOS", os_arch="x86_64", hostname="test-host", cpu_name="TestCPU",
        physical_cores=8, logical_threads=16, ram_total_gib=free_ram_gib + 8, ram_free_gib=free_ram_gib,
        storage=models.StorageInfo("/tmp", "exfat" if is_usb else "ext4", is_usb, "USB" if is_usb else "Local"),
        backends={"cuda": bi_cu, "vulkan": bi_vk},
        devices=[dev, vk, vk_old],
    )


class TestBinsZip(unittest.TestCase):
    def test_flatten_and_block_zipslip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            z = tp / "ok.zip"
            with zipfile.ZipFile(z, "w") as zf:
                zf.writestr("llama-b9999/llama-cli.exe", b"ok")
                zf.writestr("llama-b9999/sub/a.dll", b"dll")
            out = tp / "out"
            out.mkdir()
            bins.extract_zip_flat(z, out)
            self.assertTrue((out / "llama-cli.exe").is_file())
            self.assertTrue((out / "sub" / "a.dll").is_file())

            bad = tp / "bad.zip"
            with zipfile.ZipFile(bad, "w") as zf:
                zf.writestr("../evil.txt", b"no")
            with self.assertRaises(ValueError):
                bins.extract_zip_flat(bad, out)


class TestGgufParser(unittest.TestCase):
    def test_parse_minimal_gguf_v3(self) -> None:
        def s(val: str) -> bytes:
            b = val.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "demo.gguf"
            kvs = [
                s("general.architecture") + struct.pack("<I", 8) + s("qwen2"),
                s("general.file_type") + struct.pack("<II", 4, 15),
                s("qwen2.block_count") + struct.pack("<II", 4, 28),
                s("qwen2.context_length") + struct.pack("<II", 4, 32768),
                s("qwen2.attention.sliding_window") + struct.pack("<II", 4, 4096),
            ]
            data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
            p.write_bytes(data)
            info = gguf.inspect_gguf(p, "demo.gguf", core.load_compat())
            self.assertEqual(info.arch, "qwen2")
            self.assertEqual(info.quant, "Q4_K_M")
            self.assertEqual(info.block_count, 28)
            self.assertEqual(info.sliding_window, 4096)

    def test_mtp_requires_real_tensor(self) -> None:
        def s(val: str) -> bytes:
            b = val.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        with tempfile.TemporaryDirectory() as td:
            # Metadata dice nextn_predict_layers=1 pero NO existe nextn.eh_proj
            p_fake = Path(td) / "fake_mtp.gguf"
            kvs = [s("general.architecture") + struct.pack("<I", 8) + s("qwen35"), s("qwen35.nextn_predict_layers") + struct.pack("<II", 4, 1)]
            t_fake = s("blk.0.attn_q.weight") + struct.pack("<I", 1) + struct.pack("<Q", 64) + struct.pack("<IQ", 0, 0)
            p_fake.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + t_fake)
            self.assertFalse(gguf.inspect_gguf(p_fake, "fake_mtp.gguf", core.load_compat()).has_mtp)

            # Con tensor real nextn.eh_proj -> True
            p_real = Path(td) / "real_mtp.gguf"
            t_real = s("blk.64.nextn.eh_proj.weight") + struct.pack("<I", 1) + struct.pack("<Q", 64) + struct.pack("<IQ", 0, 0)
            p_real.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs) + t_real)
            self.assertTrue(gguf.inspect_gguf(p_real, "real_mtp.gguf", core.load_compat()).has_mtp)


class TestPlannerAndRunner(unittest.TestCase):
    def test_moe_uses_ncmoe(self) -> None:
        si = _make_sys(free_vram_gib=12.0, free_ram_gib=40.0)
        moe = models.ModelInfo(
            path="/m/moe.gguf", rel_path="moe.gguf", size_bytes=18 * (1024 ** 3), size_gib=18.0,
            arch="qwen3moe", quant="Q4_K_M", block_count=48, context_length=32768,
            embedding_length=2048, head_count=32, head_count_kv=4, expert_count=128,
        )
        plan = planner.build_plan(si, moe, core.load_compat(), {})
        self.assertGreater(plan.n_cpu_moe, 0)
        self.assertEqual(plan.fit_badge, "[MoE GPU+RAM]")
        cmd, _ = runner.build_command(si, plan)
        assert cmd is not None
        self.assertIn("-ncmoe", cmd)
        self.assertIn("-np", cmd)
        self.assertIn("-cram", cmd)

    def test_cli_omits_server_only_flags(self) -> None:
        si = _make_sys()
        m = models.ModelInfo(path="/m/a.gguf", rel_path="a.gguf", size_bytes=4 * (1024 ** 3), size_gib=4.0, arch="qwen2", quant="Q4_K_M", block_count=28, context_length=32768)
        plan = planner.build_plan(si, m, core.load_compat(), {}, mode="cli")
        cmd, _ = runner.build_command(si, plan)
        assert cmd is not None
        self.assertNotIn("-np", cmd)
        self.assertNotIn("-cram", cmd)
        self.assertNotIn("--cache-reuse", cmd)

    def test_warn_suppressed_after_new_build_and_benchmark(self) -> None:
        compat = core.load_compat()
        rule = compat["backend_rules"]["TQ2_0"]
        self.assertIsNotNone(planner._should_warn_backend(rule, "cuda", 13368, None))
        self.assertIsNone(planner._should_warn_backend(rule, "cuda", 13723, None))
        self.assertIsNone(planner._should_warn_backend(rule, "cuda", 13368, 25.0))

    def test_mmproj_and_swa_vram(self) -> None:
        compat = core.load_compat()
        m = models.ModelInfo(
            path="/m/vl.gguf", rel_path="vl.gguf", size_bytes=4 * (1024 ** 3), size_gib=4.0,
            arch="qwen2vl", quant="Q4_K_M", block_count=32, context_length=32768,
            sliding_window=2048, mmproj_path="/m/mmproj.gguf", mmproj_size_gib=1.0,
        )
        v_with_mm = planner.estimate_vram_gib(m, 8192, "f16", compat, use_mmproj=True)
        v_no_mm = planner.estimate_vram_gib(m, 8192, "f16", compat, use_mmproj=False)
        self.assertGreater(v_with_mm, v_no_mm + 1.0)
        kv_swa = planner.estimate_kv_gib(m, 16384, "f16", compat)
        kv_cap = planner.estimate_kv_gib(m, 2048, "f16", compat)
        self.assertAlmostEqual(kv_swa, kv_cap, places=5)

    def test_dynamic_cache_ram_and_fit_target(self) -> None:
        self.assertEqual(planner.dynamic_cache_ram_mib(6.0), 0)
        self.assertEqual(planner.dynamic_cache_ram_mib(12.0), 512)
        self.assertEqual(planner.dynamic_cache_ram_mib(20.0), 2048)
        self.assertEqual(planner.dynamic_cache_ram_mib(40.0), 4096)
        self.assertEqual(planner.dynamic_fit_target_mib(7.2), 256)
        self.assertEqual(planner.dynamic_fit_target_mib(10.0), 512)
        self.assertEqual(planner.dynamic_fit_target_mib(15.0), 1024)

    def test_draft_model_pairing(self) -> None:
        big = models.ModelInfo(path="/m/big.gguf", rel_path="big.gguf", size_bytes=9 * (1024 ** 3), size_gib=9.0, arch="qwen2", vocab_size=152064)
        small = models.ModelInfo(path="/m/small.gguf", rel_path="small.gguf", size_bytes=1 * (1024 ** 3), size_gib=1.0, arch="qwen2", vocab_size=152064)
        other = models.ModelInfo(path="/m/other.gguf", rel_path="other.gguf", size_bytes=1 * (1024 ** 3), size_gib=1.0, arch="llama", vocab_size=128256)
        picked = planner.find_compatible_draft_model(big, [big, small, other])
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.rel_path, "small.gguf")

    def test_hybrid_ssm_disables_cache_reuse(self) -> None:
        si = _make_sys()
        hyb = models.ModelInfo(
            path="/m/hyb.gguf", rel_path="hyb.gguf", size_bytes=6 * (1024 ** 3), size_gib=6.0,
            arch="qwen35", quant="TQ2_0", block_count=65, full_attention_interval=4, ssm_state_size=128, ssm_inner_size=6144,
        )
        plan = planner.build_plan(si, hyb, core.load_compat(), {}, mode="browser")
        self.assertEqual(plan.cache_reuse, 0)
        cmd, _ = runner.build_command(si, plan)
        assert cmd is not None
        self.assertNotIn("--cache-reuse", cmd)

    def test_multi_gpu_tensor_split(self) -> None:
        si = _make_sys()
        ts = planner.compute_tensor_split([si.devices[1], si.devices[2]])
        parts = [float(x) for x in ts.split(",")]
        self.assertEqual(len(parts), 2)
        self.assertGreater(parts[0], parts[1])

    def test_preset_save_apply_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig = presets.PRESETS_DIR
            try:
                presets.PRESETS_DIR = Path(td)
                si = _make_sys()
                m = models.ModelInfo(path="/m/a.gguf", rel_path="a.gguf", size_bytes=4 * (1024 ** 3), size_gib=4.0, arch="qwen2", quant="Q4_K_M")
                p = planner.build_plan(si, m, core.load_compat(), {})
                p.ctx, p.kv_type, p.parallel = 16384, "q8_0", 2
                presets.save_preset("Mi Preset", p)
                loaded = presets.list_presets()
                self.assertEqual(len(loaded), 1)
                p2 = planner.build_plan(si, m, core.load_compat(), {})
                presets.apply_preset(p2, loaded[0])
                self.assertEqual((p2.ctx, p2.kv_type, p2.parallel), (16384, "q8_0", 2))
            finally:
                presets.PRESETS_DIR = orig


if __name__ == "__main__":
    unittest.main()
