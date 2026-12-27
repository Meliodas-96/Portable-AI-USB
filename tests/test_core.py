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

from ai_portable import bench, bins, core, gguf, hardware, hf, models, planner, presets, runner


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


class TestHfAndAuxPairing(unittest.TestCase):
    def test_classify_gguf_roles(self) -> None:
        self.assertEqual(gguf.classify_gguf_role("Model-30B-INT4-Q4_K.gguf"), "main")
        self.assertEqual(gguf.classify_gguf_role("mmproj-Model-30B-INT4.gguf"), "mmproj")
        self.assertEqual(gguf.classify_gguf_role("dflash-Model-30B-INT4-Q4_K.gguf"), "draft")
        self.assertEqual(gguf.classify_gguf_role("eagle3-Model-Q8_0.gguf"), "draft")
        self.assertEqual(gguf.classify_gguf_role("dspark-Model-Q4_K.gguf"), "draft")
        self.assertEqual(gguf.classify_gguf_role("lilicorr-Model-Q4_K.gguf"), "draft")
        self.assertEqual(gguf.guess_draft_spec_type("dflash-Model.gguf"), "draft-dflash")
        self.assertEqual(gguf.guess_draft_spec_type("dflash2-Model.gguf"), "draft-dflash2")
        self.assertEqual(gguf.guess_draft_spec_type("eagle3-Model.gguf"), "draft-eagle3")

    def test_group_and_build_hf_bundles(self) -> None:
        gib = 1024 ** 3
        tree = [
            {"type": "file", "path": "Demo-30B-Q4_K.gguf", "size": int(14.5 * gib)},
            {"type": "file", "path": "dflash-Demo-30B-Q4_K.gguf", "size": int(1.7 * gib)},
            {"type": "file", "path": "mmproj-Demo-30B.gguf", "size": int(1.5 * gib)},
            {"type": "file", "path": "README.md", "size": 1000},
        ]
        mains, mms, drs = hf.group_gguf_entries(tree)
        self.assertEqual((len(mains), len(mms), len(drs)), (1, 1, 1))
        bundles = hf.build_hf_bundles(mains[0], mms[0], drs[0])
        self.assertEqual(len(bundles), 4)
        self.assertAlmostEqual(bundles[0].total_gib, 14.5, places=1)
        self.assertAlmostEqual(bundles[1].total_gib, 16.0, places=1)
        self.assertAlmostEqual(bundles[2].total_gib, 16.2, places=1)
        self.assertAlmostEqual(bundles[3].total_gib, 17.7, places=1)
        self.assertEqual(hf.safe_repo_slug("org/Demo-30B-GGUF"), "Demo-30B-GGUF")
        self.assertEqual(hf.safe_repo_slug("../weird/repo"), "repo")

    def test_shard_grouping_and_multi_quant_match(self) -> None:
        gib = 1024 ** 3
        tree = [
            {"type": "file", "path": "Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf", "size": 10 * gib},
            {"type": "file", "path": "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf", "size": 8 * gib},
            {"type": "file", "path": "Q8_0/Big-Q8_0.gguf", "size": 30 * gib},
            {"type": "file", "path": "dflash-Big-Q4_K_M.gguf", "size": 1 * gib},
            {"type": "file", "path": "dflash-Big-Q8_0.gguf", "size": 2 * gib},
        ]
        mains, mms, drs = hf.group_gguf_entries(tree)
        self.assertEqual((len(mains), len(mms), len(drs)), (2, 0, 2))
        q4 = mains[0]
        self.assertTrue(q4.is_shard_set)
        self.assertEqual(len(q4.files), 2)
        self.assertAlmostEqual(q4.size_gib, 18.0, places=1)
        matched = hf.match_aux_file(q4, drs)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertIn("Q4_K_M", matched.display_name)
        self.assertEqual(hf._parse_multi_indices("0, 2, 0", 3), [0, 2])
        self.assertIsNone(hf._parse_multi_indices("0, 9", 3))

    def test_scan_models_hides_aux_and_pairs_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_dir = gguf.MODELS_DIR
            try:
                sub = Path(td) / "Demo-GGUF"
                sub.mkdir()
                hdr = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
                (sub / "Demo-Q4_K-00001-of-00002.gguf").write_bytes(hdr + b"\x00" * 1024)
                (sub / "Demo-Q4_K-00002-of-00002.gguf").write_bytes(hdr + b"\x00" * 2048)
                (sub / "mmproj-Demo.gguf").write_bytes(hdr + b"\x00" * 512)
                (sub / "dflash-Demo-Q4_K.gguf").write_bytes(hdr + b"\x00" * 512)
                gguf.MODELS_DIR = Path(td)
                found = gguf.scan_models(core.load_compat())
                self.assertEqual(len(found), 1)
                m = found[0]
                self.assertIn("00001-of-00002", m.rel_path)
                self.assertIsNotNone(m.mmproj_path)
                self.assertIsNotNone(m.draft_path)
                self.assertEqual(m.draft_kind, "draft-dflash")
                self.assertEqual(m.size_bytes, (len(hdr) + 1024) + (len(hdr) + 2048))
                si = _make_sys()
                plan = planner.build_plan(si, m, core.load_compat(), {})
                self.assertEqual(plan.spec_type, "none")
                self.assertTrue(any("draft-dflash" in w for w in plan.warnings))
            finally:
                gguf.MODELS_DIR = orig_dir

    def test_template_reasoning_effort_and_flags(self) -> None:
        tpl_effort = (
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\n"
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        )
        sup, lvls, default_e = gguf.detect_template_reasoning(tpl_effort)
        self.assertTrue(sup)
        self.assertEqual(lvls, ["low", "medium", "high", "xhigh"])
        self.assertEqual(default_e, "xhigh")

        sup_q, lvls_q, def_q = gguf.detect_template_reasoning("{% if enable_thinking %}<think>{% endif %}")
        self.assertTrue(sup_q)
        self.assertEqual((lvls_q, def_q), ([], ""))

        sup_no, lvls_no, def_no = gguf.detect_template_reasoning("{{ message.content }}")
        self.assertFalse(sup_no)
        self.assertEqual((lvls_no, def_no), ([], ""))

        si = _make_sys()
        m = models.ModelInfo(
            path="/m/mg.gguf", rel_path="mg.gguf", size_bytes=14 * (1024 ** 3), size_gib=14.0,
            arch="muse-glimmer", quant="Q4_K_S", supports_thinking=True,
            reasoning_effort_levels=["low", "medium", "high", "xhigh"], reasoning_default_effort="xhigh",
        )
        plan = planner.build_plan(si, m, core.load_compat(), {}, mode="cli")
        self.assertEqual((plan.reasoning, plan.reasoning_budget, plan.reasoning_effort), ("off", 0, "low"))
        cmd, _ = runner.build_command(si, plan)
        assert cmd is not None
        self.assertIn("--reasoning", cmd)
        self.assertIn("off", cmd)
        self.assertIn("--reasoning-budget", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--reasoning-effort", cmd)
        self.assertIn("low", cmd)

        # Manual override must still emit flags even if template detection returned False
        m_plain = models.ModelInfo(path="/m/p.gguf", rel_path="p.gguf", size_bytes=4 * (1024 ** 3), size_gib=4.0, arch="custom", quant="Q4_K_M")
        p_plain = planner.build_plan(si, m_plain, core.load_compat(), {}, mode="cli")
        p_plain.reasoning = "off"
        cmd_plain, _ = runner.build_command(si, p_plain)
        assert cmd_plain is not None
        self.assertIn("--reasoning", cmd_plain)
        self.assertIn("--reasoning-budget", cmd_plain)

    def test_hf_download_always_uses_repo_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_models = hf.MODELS_DIR
            orig_dl = hf.download_file_verified
            orig_free = hf.dir_free_gib
            saved_paths: list[Path] = []

            def fake_dl(_url: str, dest: Path, **_kw) -> None:
                dest.write_bytes(b"gguf")
                saved_paths.append(dest)

            try:
                hf.MODELS_DIR = Path(td)
                hf.download_file_verified = fake_dl
                hf.dir_free_gib = lambda _p: 100.0
                rc = hf._download_selected_files("org/Single-Model-GGUF", [{"path": "Single-Model-Q4_K_M.gguf", "size": 4}])
                self.assertEqual(rc, 0)
                self.assertEqual(saved_paths, [Path(td).resolve() / "Single-Model-GGUF" / "Single-Model-Q4_K_M.gguf"])
            finally:
                hf.MODELS_DIR = orig_models
                hf.download_file_verified = orig_dl
                hf.dir_free_gib = orig_free


class TestLinuxAndUmaOptimization(unittest.TestCase):
    def test_power_saving_classification(self) -> None:
        self.assertTrue(hardware.classify_power_saving("power-saver", "powersave", "power"))
        self.assertTrue(hardware.classify_power_saving("balanced", "powersave", "balance_power"))
        self.assertFalse(hardware.classify_power_saving("performance", "powersave", "performance"))
        self.assertFalse(hardware.classify_power_saving("balanced", "powersave", "balance_performance"))

    def test_uma_only_prefers_cpu_and_honest_badge(self) -> None:
        uma_dev = models.DeviceInfo(
            backend="vulkan", device_id="Vulkan0", name="Integrated GPU",
            total_mib=24000, free_mib=21000, uma=True, fp16=True, matrix_cores="none", score=180.0,
        )
        bi_vk = models.BackendInfo("vulkan", "Vulkan", "/bin/vk", "/bin/vk/llama-cli", "/bin/vk/llama-server", "/bin/vk/llama-bench")
        si = models.SystemInfo(
            os_name="Linux 7.0", os_arch="x86_64", hostname="laptop", cpu_name="LaptopCPU",
            physical_cores=4, logical_threads=8, ram_total_gib=31.0, ram_free_gib=27.0,
            storage=models.StorageInfo("/tmp", "exfat", True, "USB"),
            backends={"vulkan": bi_vk}, devices=[uma_dev],
        )
        big_dense = models.ModelInfo(
            path="/m/big.gguf", rel_path="big.gguf", size_bytes=7 * (1024 ** 3), size_gib=7.0,
            arch="qwen35", quant="TQ2_0", block_count=48, context_length=32768,
        )
        pref = models.PreflightReport(power_profile="power-saver", cpu_governor="powersave", cpu_epp="power", is_power_saving=True)
        plan = planner.build_plan(si, big_dense, core.load_compat(), {}, preflight=pref, mode="cli")
        self.assertEqual(plan.backend, "cpu")
        self.assertEqual(plan.poll, 0)
        self.assertTrue(any("denso grande" in w for w in plan.warnings))
        cmd, _ = runner.build_command(si, plan)
        assert cmd is not None
        self.assertIn("-dev", cmd)
        self.assertIn("none", cmd)
        self.assertIn("--poll", cmd)
        self.assertIn("0", cmd)

        # Seleccion manual de iGPU/UMA en MoE: nunca etiquetar [GPU - Rapido] ni usar -ncmoe
        moe = models.ModelInfo(
            path="/m/moe.gguf", rel_path="moe.gguf", size_bytes=16 * (1024 ** 3), size_gib=16.0,
            arch="gemma4", quant="Q4_K_M", block_count=30, context_length=32768,
            expert_count=128, expert_used_count=8,
        )
        self.assertIn("8/128E", moe.short_desc)
        p_uma = planner.build_plan(si, moe, core.load_compat(), {}, backend="vulkan", device=uma_dev, preflight=pref)
        self.assertEqual(p_uma.n_cpu_moe, 0)
        self.assertEqual(p_uma.fit_badge, "[iGPU / UMA]")
        self.assertNotIn("Rapido", p_uma.fit_badge)

    def test_saved_poll_and_device_lost_diag(self) -> None:
        si = _make_sys()
        m = models.ModelInfo(path="/m/a.gguf", rel_path="a.gguf", size_bytes=4 * (1024 ** 3), size_gib=4.0, arch="qwen2", quant="Q4_K_M")
        prof = {"benchmarks": {planner.model_cache_key(m): {"backend": "cpu", "device_id": None, "tg_ts": 10.0, "pp_ts": 40.0, "threads": 4, "poll": 0, "llama_build": 13733}}}
        p = planner.build_plan(si, m, core.load_compat(), prof, mode="cli")
        self.assertEqual((p.backend, p.threads, p.poll), ("cpu", 4, 0))
        self.assertIn("device lost", runner._diagnose_stderr("ggml_vulkan: device lost on Vulkan0").lower())
        self.assertIn("device lost", bench._classify_bench_error("ggml_vulkan: device lost on Vulkan0").lower())

        # Preset roundtrip incluyendo poll
        with tempfile.TemporaryDirectory() as td:
            orig = presets.PRESETS_DIR
            try:
                presets.PRESETS_DIR = Path(td)
                p.poll = 0
                presets.save_preset("cpu-laptop", p)
                loaded = presets.list_presets()
                p2 = planner.build_plan(si, m, core.load_compat(), {})
                presets.apply_preset(p2, loaded[0])
                self.assertEqual(p2.poll, 0)
            finally:
                presets.PRESETS_DIR = orig


if __name__ == "__main__":
    unittest.main()
