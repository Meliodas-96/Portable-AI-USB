"""Planificador de inferencia: reglas por version, VRAM exacta (SWA/SSM/mmproj), MoE, draft y Multi-GPU."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .core import IS_WINDOWS
from .models import DeviceInfo, LaunchPlan, ModelInfo, PreflightReport, SystemInfo


def model_cache_key(m: ModelInfo) -> str:
    return f"{m.rel_path}|{m.size_bytes}"


def get_rule(m: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    rules = compat.get("backend_rules", {})
    return rules.get(m.quant, rules.get("default", {"preferred_order": ["cuda", "vulkan", "cpu"], "warn_backends": {}, "reason": ""}))


def dynamic_fit_target_mib(free_vram_gib: float) -> int:
    if free_vram_gib >= 12.0:
        return 1024
    if free_vram_gib >= 8.0:
        return 512
    return 256


def dynamic_cache_ram_mib(ram_free_gib: float) -> int:
    """Evita el default de 8192 MiB de llama-server en portatiles con poca RAM."""
    if ram_free_gib < 8.0:
        return 0
    if ram_free_gib < 16.0:
        return 512
    if ram_free_gib < 28.0:
        return 2048
    return 4096


def estimate_kv_gib(m: ModelInfo, ctx: int, kv_type: str, compat: Dict[str, Any], parallel: int = 1) -> float:
    b_el = float(compat.get("kv_bytes_per_elem", {}).get(kv_type, 2.0))
    layers = m.block_count or 32
    interval = max(1, m.full_attention_interval or 1)
    attn_layers = max(1, layers // interval)
    hc = m.head_count or 32
    hkv = m.head_count_kv or hc
    kd = m.key_length or ((m.embedding_length or 4096) // hc)
    vd = m.value_length or kd
    eff_ctx = min(ctx, m.sliding_window) if (m.sliding_window and m.sliding_window > 0) else ctx
    kv_bytes = eff_ctx * max(1, parallel) * attn_layers * hkv * (kd + vd) * b_el

    # Estado recurrente SSM/DeltaNet constante por slot (no crece linealmente con ctx)
    ssm_bytes = 0.0
    if m.ssm_state_size > 0 and m.ssm_inner_size > 0:
        ssm_layers = max(0, layers - attn_layers)
        # state + conv ring buffer (float32 aprox.)
        per_layer = (m.ssm_inner_size * m.ssm_state_size * 4) + (m.ssm_inner_size * max(4, m.ssm_conv_kernel) * 4)
        ssm_bytes = ssm_layers * max(1, parallel) * per_layer
    elif interval > 1:
        ssm_bytes = 0.25 * (1024 ** 3) * max(1, parallel)

    return (kv_bytes + ssm_bytes) / (1024 ** 3)


def estimate_vram_gib(
    m: ModelInfo,
    ctx: int,
    kv_type: str,
    compat: Dict[str, Any],
    margin_gib: Optional[float] = None,
    use_mmproj: bool = True,
    parallel: int = 1,
) -> float:
    margin = margin_gib if margin_gib is not None else (0.9 if m.size_gib >= 4.0 else 0.6)
    mm_extra = (m.mmproj_size_gib * 1.15) if (use_mmproj and m.mmproj_path and m.mmproj_size_gib > 0) else 0.0
    return m.size_gib * 1.02 + estimate_kv_gib(m, ctx, kv_type, compat, parallel=parallel) + mm_extra + margin


def estimate_n_cpu_moe(m: ModelInfo, free_vram_gib: float, ctx: int, kv_type: str, compat: Dict[str, Any], margin_gib: float) -> int:
    """Estima cuantas capas de expertos MoE mandar a CPU para maximizar uso de VRAM."""
    if not m.is_moe or m.block_count <= 0:
        return 0
    # Heuristica conservadora: en MoE ~80-85% del peso son expertos enrutados, ~15-20% atencion/shared/embeddings
    non_exp_gib = m.size_gib * 0.20 + estimate_kv_gib(m, ctx, kv_type, compat) + margin_gib
    exp_total_gib = max(0.01, m.size_gib * 0.80)
    avail_for_exp = max(0.0, free_vram_gib - non_exp_gib)
    ratio_gpu = min(1.0, avail_for_exp / exp_total_gib)
    gpu_moe_layers = int(m.block_count * ratio_gpu)
    return max(0, min(m.block_count, m.block_count - gpu_moe_layers))


def find_compatible_draft_model(target: ModelInfo, all_models: List[ModelInfo]) -> Optional[ModelInfo]:
    """Busca un modelo pequeno compatible para speculative decoding (-md)."""
    if target.size_gib < 3.5 or not target.vocab_size:
        return None
    cands = [
        m for m in all_models
        if m.path != target.path
        and m.arch == target.arch
        and m.vocab_size == target.vocab_size
        and m.size_gib <= min(2.5, target.size_gib * 0.30)
    ]
    cands.sort(key=lambda m: m.size_gib)
    return cands[0] if cands else None


def compute_tensor_split(multi_devs: List[DeviceInfo]) -> str:
    """Pondera reparto multi-GPU combinando VRAM libre y capacidad (evita saturar GPUs lentas)."""
    if len(multi_devs) < 2:
        return ""
    weights = []
    for d in multi_devs:
        speed_factor = 1.0 if d.is_modern_gpu else 0.45
        if d.matrix_cores and d.matrix_cores != "none":
            speed_factor = 1.35
        weights.append(max(0.5, d.free_gib * speed_factor))
    total = sum(weights)
    if total <= 0:
        return ""
    return ",".join(f"{w / total:.2f}" for w in weights)


def default_sampling(m: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    if m.embedded_sampling:
        return dict(m.embedded_sampling)
    if m.is_loyal:
        return {k: v for k, v in compat.get("sampling_presets", {}).get("loyal", {}).items() if k != "label"}
    return {}


def _should_warn_backend(rule: Dict[str, Any], backend: str, installed_build: int, measured_tg: Optional[float]) -> Optional[str]:
    warn_map = rule.get("warn_backends", {})
    msg = warn_map.get(backend)
    if not msg:
        return None
    # Silenciar aviso obsoleto si el benchmark ya midio un rendimiento bueno o si la build supera max_build_for_warn
    if measured_tg is not None and measured_tg >= 12.0:
        return None
    max_b = int(rule.get("max_build_for_warn", 0) or 0)
    if max_b > 0 and installed_build > max_b:
        return None
    return msg


def is_weak_uma_device(dev: DeviceInfo) -> bool:
    """Detecta graficas integradas (memoria compartida UMA) sin matrix cores dedicados."""
    return dev.uma and dev.matrix_cores in ("", "none")


def dynamic_default_cpu_poll(si: SystemInfo, preflight: Optional[PreflightReport] = None) -> int:
    """Evita busy-wait (--poll 50) en portatiles/ahorro de energia; deja -1 en equipos sin limite hasta medir."""
    if preflight and preflight.is_power_saving:
        return 0
    if (not IS_WINDOWS) and si.physical_cores <= 6:
        return 0
    return -1


def compute_fit_for_target(
    si: SystemInfo,
    m: ModelInfo,
    backend: str,
    dev: Optional[DeviceInfo],
    compat: Dict[str, Any],
    multi_devs: Optional[List[DeviceInfo]] = None,
    installed_build: int = 0,
    measured_tg: Optional[float] = None,
) -> Tuple[int, str, str, str, int, str, int, int, int, float, List[str]]:
    """Devuelve (ctx, kv, fa, ngl, n_cpu_moe, badge, batch, ubatch, fit_target_mib, est_vram, warnings)."""
    max_native = m.context_length if m.context_length > 0 else 8192
    rule = get_rule(m, compat)
    warnings: List[str] = []
    wm = _should_warn_backend(rule, backend, installed_build, measured_tg)
    if wm:
        warnings.append(wm)

    if backend == "cpu":
        if (not m.is_moe) and m.size_gib >= 6.0:
            warnings.append("Modelo denso grande en CPU: lee todos sus pesos en cada token. Para mas fluidez usa un modelo ligero (1.5B-4B) o un MoE.")
        if si.ram_free_gib >= 16 and m.size_gib <= si.ram_free_gib * 0.65:
            return min(8192, max_native), "f16", "auto", "0", 0, "[Solo CPU]", 1024, 256, 0, 0.0, warnings
        if m.size_gib <= si.ram_free_gib * 0.80:
            return min(4096, max_native), "f16", "auto", "0", 0, "[Solo CPU]", 1024, 256, 0, 0.0, warnings
        warnings.append("RAM libre limitada para ejecutar este modelo en CPU.")
        return 2048, "f16", "auto", "0", 0, "[Justo RAM]", 1024, 256, 0, 0.0, warnings

    if multi_devs:
        free_total = sum(d.free_gib for d in multi_devs)
        modern = all(d.is_modern_gpu for d in multi_devs)
        fit_t = dynamic_fit_target_mib(min(d.free_gib for d in multi_devs))
        if not modern:
            warnings.append("Una de las GPUs no soporta FP16/matrix cores; puede frenar el conjunto.")
        est = estimate_vram_gib(m, 8192, "f16", compat, use_mmproj=bool(m.mmproj_path))
        if est <= free_total:
            return min(8192, max_native), "f16", ("on" if modern else "auto"), "all", 0, "[Multi-GPU]", 2048, 512, fit_t, round(est, 2), warnings
        return min(4096, max_native), "q8_0", "on", "auto", 0, "[Multi-GPU Hibrido]", 1024, 256, fit_t, round(est, 2), warnings

    assert dev is not None
    # En iGPU/UMA la "VRAM" es la propia RAM del sistema: acotar contra la RAM real disponible y etiquetar con honestidad.
    if dev.uma:
        eff_free = min(dev.free_gib, si.ram_free_gib * 0.80) if si.ram_free_gib > 0 else dev.free_gib
        fit_t = dynamic_fit_target_mib(eff_free)
        margin_g = (fit_t / 1024.0) + 0.15
        if is_weak_uma_device(dev):
            warnings.append(f"{dev.device_id} es grafica integrada (iGPU/UMA con RAM compartida); prueba [3] Auto-Benchmark para comparar contra Solo CPU.")
        if (not m.is_moe) and m.size_gib >= 6.0:
            warnings.append("Modelo denso grande en iGPU/UMA: en equipos sin GPU dedicada van mejor modelos ligeros (1.5B-4B) o MoE.")
        for kv, badge in (("f16", "[iGPU / UMA]"), ("q8_0", "[iGPU + KV8]")):
            for cand in (8192, 4096, 2048):
                if cand > max_native and max_native >= 2048:
                    continue
                need = estimate_vram_gib(m, cand, kv, compat, margin_gib=margin_g, use_mmproj=bool(m.mmproj_path))
                if need <= eff_free:
                    return cand, kv, "auto", "all", 0, badge, 1024, 256, fit_t, round(need, 2), warnings
        warnings.append("RAM libre ajustada para este modelo en iGPU/UMA; considera Solo CPU o menor contexto.")
        return 2048, "q8_0", "auto", "auto", 0, "[Justo RAM]", 1024, 256, fit_t, round(estimate_vram_gib(m, 2048, "q8_0", compat, margin_gib=margin_g), 2), warnings

    free_v = dev.free_gib
    fit_t = dynamic_fit_target_mib(free_v)
    margin_g = (fit_t / 1024.0) + 0.15
    fa = "on" if dev.is_modern_gpu else "auto"
    bs, ubs = (2048, 512) if free_v >= 6.0 else (1024, 256)
    for kv, badge in (("f16", "[GPU - Rapido]"), ("q8_0", "[GPU + KV8]")):
        for cand in (8192, 4096, 2048):
            if cand > max_native and max_native >= 2048:
                continue
            need = estimate_vram_gib(m, cand, kv, compat, margin_gib=margin_g, use_mmproj=bool(m.mmproj_path))
            if need <= free_v:
                return cand, kv, ("on" if kv != "f16" else fa), "all", 0, badge, bs, ubs, fit_t, round(need, 2), warnings

    # Si es un MoE y cabe en RAM, usar -ncmoe en lugar de -ngl auto ciego
    if m.is_moe and m.size_gib <= si.ram_free_gib * 0.85:
        c = 8192 if si.ram_free_gib >= 20 else 4096
        ncmoe = estimate_n_cpu_moe(m, free_v, c, "q8_0", compat, margin_g)
        warnings.append(f"MoE detectado: manteniendo atencion/KV en {dev.device_id} y {ncmoe} capas de expertos en RAM (-ncmoe {ncmoe}).")
        return c, "q8_0", "on", "all", ncmoe, "[MoE GPU+RAM]", bs, ubs, fit_t, round(estimate_vram_gib(m, c, "q8_0", compat, margin_gib=margin_g), 2), warnings

    if m.size_gib <= si.ram_free_gib * 0.80:
        c = 4096 if si.ram_free_gib >= 12 else 2048
        warnings.append(f"Excede VRAM libre de {dev.device_id} ({free_v:.1f} GiB); se usara modo hibrido (--fit).")
        return c, "q8_0", "on", "auto", 0, "[Hibrido GPU+RAM]", bs, ubs, fit_t, round(estimate_vram_gib(m, c, "q8_0", compat, margin_gib=margin_g), 2), warnings

    warnings.append("Memoria muy justa; considera reducir contexto o cerrar apps.")
    return 2048, "q8_0", "on", "auto", 0, "[Justo memoria]", 1024, 256, fit_t, round(estimate_vram_gib(m, 2048, "q8_0", compat, margin_gib=margin_g), 2), warnings


def build_plan(
    si: SystemInfo,
    m: ModelInfo,
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    backend: Optional[str] = None,
    device: Optional[DeviceInfo] = None,
    multi_devs: Optional[List[DeviceInfo]] = None,
    mode: str = "browser",
    preflight: Optional[PreflightReport] = None,
    all_models: Optional[List[ModelInfo]] = None,
) -> LaunchPlan:
    deg = preflight.degraded_backends if preflight else {}
    inst_builds = preflight.installed_builds if preflight else {}
    manual_pick = backend is not None
    rule = get_rule(m, compat)
    reason = rule.get("reason", "")
    measured_tg = measured_pp = None
    measured_build = 0
    saved_fa: Optional[str] = None
    saved_threads: Optional[int] = None
    saved_poll: Optional[int] = None
    extra_warns: List[str] = []

    if backend is None:
        bm = profile.get("benchmarks", {}).get(model_cache_key(m))
        if bm and bm.get("backend") not in deg:
            bb, bd = bm.get("backend"), bm.get("device_id")
            cur_b = inst_builds.get(bb, 0)
            bm_b = int(bm.get("llama_build", 0) or 0)
            if bm_b == 0:
                extra_warns.append("Benchmark guardado sin version de llama.cpp; recomendado re-medir con [3].")
            elif cur_b and bm_b != cur_b:
                extra_warns.append(f"Benchmark guardado de b{bm_b} (actual b{cur_b}); recomendado re-medir con [3].")
            if bb == "cpu":
                backend, device = "cpu", None
                measured_tg, measured_pp, measured_build = bm.get("tg_ts"), bm.get("pp_ts"), bm_b
                saved_fa, saved_threads = bm.get("fa"), bm.get("threads")
                saved_poll = int(bm["poll"]) if "poll" in bm and bm["poll"] is not None else None
                reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s)."
            elif bb in si.backends:
                dm = next((d for d in si.devices if d.backend == bb and d.device_id == bd), None)
                if dm:
                    backend, device = bb, dm
                    measured_tg, measured_pp, measured_build = bm.get("tg_ts"), bm.get("pp_ts"), bm_b
                    saved_fa, saved_threads = bm.get("fa"), bm.get("threads")
                    saved_poll = int(bm["poll"]) if "poll" in bm and bm["poll"] is not None else None
                    reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s en {dm.device_id})."
        elif bm and bm.get("backend") in deg:
            extra_warns.append(f"Se omitio {bm['backend'].upper()}: {deg[bm['backend']]}")

    if backend is None:
        # Sin benchmark previo, si solo hay graficas integradas (UMA sin matrix cores), priorizar Solo CPU por estabilidad y rendimiento real
        has_only_weak_uma = bool(si.devices) and all(is_weak_uma_device(d) for d in si.devices)
        if has_only_weak_uma:
            backend, device = "cpu", None
            reason = "Solo grafica integrada (iGPU/UMA sin matrix cores): priorizando Solo CPU por defecto (usa [3] para comparar con iGPU)."
        else:
            for bn in rule.get("preferred_order", ["cuda", "vulkan", "cpu"]):
                if bn == "cpu":
                    backend, device, reason = "cpu", None, "Solo CPU (no se detecto GPU compatible)."
                    break
                if bn in deg:
                    msg = f"Se omitio {bn.upper()}: {deg[bn]}"
                    if msg not in extra_warns:
                        extra_warns.append(msg)
                    continue
                if bn in si.backends:
                    cands = sorted([d for d in si.devices if d.backend == bn], key=lambda d: d.score, reverse=True)
                    if cands:
                        backend, device = bn, cands[0]
                        break
            if backend is None:
                backend, device, reason = "cpu", None, "Solo CPU (no se detecto GPU compatible)."

    cur_build = inst_builds.get(backend, 0)
    ctx, kv, fa, ngl, ncmoe, badge, bs, ubs, fit_t, est_v, warns = compute_fit_for_target(
        si, m, backend, device, compat, multi_devs, installed_build=cur_build, measured_tg=measured_tg,
    )
    if saved_fa in ("on", "off", "auto"):
        fa = saved_fa

    if manual_pick:
        tlbl = ",".join(d.device_id for d in multi_devs) if multi_devs else (device.device_id if device else "CPU")
        reason = f"Seleccion manual: {tlbl}."
        if device is not None and not device.is_modern_gpu and device.backend == "vulkan":
            warns.append(f"{device.device_id} ({device.name}) no tiene FP16 ni matrix cores; velocidad limitada en modelos grandes.")
    elif device is not None and len([d for d in si.devices if d.backend == backend]) > 1 and not multi_devs:
        reason += f" GPU fijada en {device.device_id} (evita mezcla con GPUs mas lentas)."

    # Reutilizacion KV solo en modelos de atencion pura (no SSM hibridos)
    cache_reuse = 256 if (not m.is_hybrid_ssm and mode in ("browser", "router")) else 0

    # Sugerencia de speculative decoding: nunca activar sin confirmacion manual (evita fallos en pesos/builds incompatibles)
    spec_type = "none"
    draft_path: Optional[str] = None
    if m.has_mtp:
        extra_warns.append("Tip: este modelo incluye tensor MTP (nextn.eh_proj); activable en [4] -> [9] (draft-mtp).")
    elif m.draft_path:
        kind = m.draft_kind or "draft-simple"
        hint = "draft-dflash / draft-dflash2" if kind == "draft-dflash" else kind
        extra_warns.append(f"Tip: acelerador auxiliar detectado ({kind}, {m.draft_size_gib:.2f} GiB); activable en [4] -> [9] ({hint}).")
    elif all_models:
        dm_model = find_compatible_draft_model(m, all_models)
        if dm_model:
            extra_warns.append(f"Tip: draft model compatible detectado ({dm_model.rel_path}); activable en [4] -> [9].")

    ts = compute_tensor_split(multi_devs) if multi_devs else ""
    threads = int(saved_threads) if (saved_threads and saved_threads > 0) else si.physical_cores
    poll = saved_poll if (saved_poll is not None and saved_poll >= 0) else (dynamic_default_cpu_poll(si, preflight) if backend == "cpu" else -1)

    return LaunchPlan(
        model=m, backend=backend, device_id=device.device_id if device else None,
        multi_gpu_devices=[d.device_id for d in multi_devs] if multi_devs else [],
        tensor_split=ts, mode=mode, ngl=ngl, n_cpu_moe=ncmoe,
        use_fit=(backend != "cpu" and ncmoe == 0), fit_target_mib=fit_t, fit_ctx=ctx,
        ctx=ctx, kv_type=kv, flash_attn=fa, batch_size=bs, ubatch_size=ubs,
        threads=threads, threads_batch=max(threads, si.logical_threads), poll=poll,
        load_mode="none" if si.storage.is_removable_or_exfat else "auto",
        parallel=1, cache_ram_mib=dynamic_cache_ram_mib(si.ram_free_gib), cache_reuse=cache_reuse,
        reasoning=("off" if m.supports_thinking else "auto"),
        reasoning_budget=(0 if m.supports_thinking else -1),
        reasoning_effort=(m.reasoning_effort_levels[0] if (m.supports_thinking and m.reasoning_effort_levels) else ""),
        sampling=default_sampling(m, compat),
        spec_type=spec_type, draft_model_path=draft_path,
        use_mmproj=bool(m.mmproj_path),
        fit_badge=badge, reason=reason.strip(), warnings=extra_warns + warns,
        est_vram_gib=est_v, measured_tg=measured_tg, measured_pp=measured_pp, measured_build=measured_build,
    )
