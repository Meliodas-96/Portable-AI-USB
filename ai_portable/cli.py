"""CLI interactiva en 3 pasos + flags no interactivos para Portable-AI-USB."""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bench import run_auto_benchmark
from .bins import discover_backends, run_binary_setup
from .core import (
    MAX_CONSECUTIVE_FAILURES, MODELS_DIR, c_cyan, c_dim, c_green, c_red, c_yellow,
    clear_screen, load_compat, load_profile, record_backend_result, setup_console,
)
from .env import ensure_venv_and_deps
from .gguf import scan_models
from .hardware import compute_machine_id, detect_system, run_preflight_checks
from .hf import run_hf_downloader
from .models import DeviceInfo, LaunchPlan, ModelInfo, PreflightReport, SystemInfo
from .planner import build_plan, estimate_vram_gib, find_compatible_draft_model, get_rule, is_weak_uma_device
from .presets import apply_preset, list_presets, save_preset
from .runner import build_command, execute_plan, fmt_cmd, print_plan_summary


def print_header(si: SystemInfo, preflight: Optional[PreflightReport] = None) -> None:
    clear_screen()
    print(c_cyan("=" * 66))
    print(c_cyan(f"  PORTABLE-AI-USB | {si.os_name}"))
    print(c_cyan("=" * 66))
    print(f"  CPU         : {si.cpu_name} ({si.physical_cores} nucleos / {si.logical_threads} hilos)")
    print(f"  RAM         : {si.ram_free_gib:.1f} GB libres / {si.ram_total_gib:.1f} GB totales")
    print(f"  Disco       : {si.storage.label} -> {MODELS_DIR}")
    if si.devices:
        for i, d in enumerate(si.devices):
            caps = f" [{d.caps_label()}]" if d.caps_label() else ""
            star = c_green("*") if i == 0 else " "
            print(f"  GPU {star}       : {d.device_id:<7} - {d.name} ({d.free_gib:.1f}/{d.total_gib:.1f} GiB libres){caps}")
    else:
        print("  GPU         : Ninguna GPU compatible (modo Solo CPU)")
    if preflight:
        print(c_dim("-" * 66))
        for ok, lbl, msg in preflight.summary_lines():
            badge = c_green("[OK]   ") if ok else c_yellow("[AVISO]")
            print(f"  {badge} {lbl:<12}: {msg}")
    print(c_cyan("=" * 66))


def choose_model(si: SystemInfo, models: List[ModelInfo], compat: Dict[str, Any], profile: Dict[str, Any], preflight: PreflightReport) -> Optional[ModelInfo]:
    print("\n" + c_cyan("=== PASO 1 / 3: ELIGE UN MODELO ==="))
    if not any(not d.uma for d in si.devices):
        print(c_dim("  (Sin GPU dedicada: para chat agil van mejor modelos ligeros 1.5B-4B o MoE pequenos.)"))
    for i, m in enumerate(models):
        rec = build_plan(si, m, compat, profile, preflight=preflight, all_models=models)
        b_col = c_green(rec.fit_badge) if "Rapido" in rec.fit_badge else (c_yellow(rec.fit_badge) if any(x in rec.fit_badge for x in ("KV8", "Hibrido", "MoE", "iGPU", "Justo")) else c_dim(rec.fit_badge))
        spd = c_green(f" [{rec.measured_tg:.1f} t/s medido]") if rec.measured_tg else ""
        extras = (" +Vision" if m.mmproj_path else "") + (" +Draft" if m.draft_path else "")
        print(f"  [{i}] {m.rel_path} ({m.short_desc}, {m.size_gib:.2f} GiB{extras}) {b_col}{spd}")
    print("  [D] Descargar un modelo .gguf desde Hugging Face")
    raw = input("\nNumero del modelo (Enter = [0]): ").strip().upper()
    if raw == "":
        return models[0]
    if raw == "D":
        run_hf_downloader(si)
        return None
    if raw.isdigit() and 0 <= int(raw) < len(models):
        return models[int(raw)]
    print(c_red("Seleccion invalida."))
    sys.exit(1)


def choose_gpu_and_engine(
    si: SystemInfo,
    m: ModelInfo,
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    preflight: PreflightReport,
    all_models: List[ModelInfo],
) -> LaunchPlan:
    rec = build_plan(si, m, compat, profile, preflight=preflight, all_models=all_models)
    rule = get_rule(m, compat)
    warn_map = rule.get("warn_backends", {})
    max_b = int(rule.get("max_build_for_warn", 0) or 0)
    print("\n" + c_cyan(f"=== PASO 2 / 3: ¿CON QUE GRAFICA / MOTOR ARRANCAR ({m.short_desc})? ==="))

    options: List[Tuple[str, str, Optional[DeviceInfo], Optional[List[DeviceInfo]]]] = []
    rec_key = (rec.backend, rec.device_id)
    for d in si.devices:
        tags = []
        if d.caps_label():
            tags.append(d.caps_label())
        if d.backend in preflight.degraded_backends:
            tags.append("DEGRADADO")
        inst_b = preflight.installed_builds.get(d.backend, 0)
        if d.backend in warn_map and (not max_b or inst_b <= max_b):
            tags.append(f"AVISO: revisar en {m.quant}")
        if is_weak_uma_device(d):
            tags.append("RAM compartida; prueba [3]")
        elif not d.is_modern_gpu and d.backend == "vulkan":
            tags.append("mas lenta")
        t_str = f" [{' | '.join(tags)}]" if tags else ""
        lbl = f"{d.device_id:<7} - {d.name} ({d.free_gib:.1f}/{d.total_gib:.1f} GiB libres, {d.backend.upper()}){t_str}"
        if (d.backend, d.device_id) != rec_key:
            options.append((lbl, d.backend, d, None))

    vk_devs = [d for d in si.devices if d.backend == "vulkan"]
    if len(vk_devs) >= 2:
        names = " + ".join(d.device_id for d in vk_devs)
        warn_s = " [AVISO: limitada por la GPU mas lenta]" if any(not d.is_modern_gpu for d in vk_devs) else ""
        options.append((f"Multi-GPU Vulkan ({names}){warn_s}", "vulkan", None, vk_devs))

    if rec.backend != "cpu":
        options.append((f"Solo CPU ({si.cpu_name} - {si.physical_cores} nucleos / {si.logical_threads} hilos)", "cpu", None, None))

    rec_dev_lbl = rec.device_id or "CPU"
    rec_name = next((d.name for d in si.devices if d.backend == rec.backend and d.device_id == rec.device_id), si.cpu_name)
    print(c_green(f"  [Enter] * RECOMENDADO: {rec_dev_lbl} - {rec_name} ({rec.backend.upper()}) {rec.fit_badge}"))
    if rec.reason:
        print(c_dim(f"            {rec.reason}"))
    for i, (lbl, *_r) in enumerate(options, 1):
        print(f"  [{i}]     {lbl}")

    ch = input("\nElige grafica / motor (Enter = recomendada): ").strip()
    if ch == "":
        return rec
    if ch.isdigit() and 1 <= int(ch) <= len(options):
        _lbl, b, d, mdevs = options[int(ch) - 1]
        return build_plan(si, m, compat, profile, backend=b, device=d, multi_devs=mdevs, preflight=preflight, all_models=all_models)
    print(c_yellow("Opcion no valida; usando la recomendada."))
    return rec


def apply_quick_profile(si: SystemInfo, plan: LaunchPlan, compat: Dict[str, Any]) -> None:
    presets = compat.get("sampling_presets", {})
    print("\n" + c_cyan("--- Perfiles rapidos y presets ---"))
    print("  [A] Chat rapido / diario   (ajusta ctx sin desbordar VRAM, thinking off)")
    print("  [B] Programacion / codigo  (temp 0.2, ngram-mod, preciso)")
    print("  [C] Textos largos / docs   (ctx 16384, kv q8_0, fa on)")
    print("  [D] Razonamiento profundo  (thinking budget 1024 / on)")
    print("  [E] Ahorro max de memoria  (ctx 2048, kv q4_0, fa on)")
    print("  [F] Modo Router web        (cambia entre modelos en web sin reiniciar)")
    print("  [G] Acceso en red (LAN)    (0.0.0.0 + API key opcional)")
    print("  [L] Cargar preset guardado (config/presets/)")
    print("  [S] Guardar preset actual  (config/presets/)")
    p = input("\nElige perfil (Enter = cancelar): ").strip().upper()
    cur_dev = next((d for d in si.devices if d.backend == plan.backend and d.device_id == plan.device_id), None)
    if p == "A":
        plan.profile_label = "Chat rapido"
        target_ctx = min(8192, plan.model.context_length or 8192)
        if cur_dev is not None:
            mg = (plan.fit_target_mib / 1024.0) + 0.15
            if estimate_vram_gib(plan.model, target_ctx, plan.kv_type, compat, margin_gib=mg, use_mmproj=plan.use_mmproj, parallel=plan.parallel) <= cur_dev.free_gib:
                plan.ctx = target_ctx
            else:
                plan.ctx = min(plan.ctx, 2048 if cur_dev.free_gib < 8.0 else 4096)
                print(c_yellow(f"  [AVISO] Contexto mantenido en {plan.ctx} para no expulsar mas capas de {cur_dev.device_id}."))
        else:
            plan.ctx = min(plan.ctx, target_ctx)
        plan.fit_ctx = plan.ctx
        plan.reasoning = "off"
        plan.reasoning_budget = 0
        if plan.model.reasoning_effort_levels:
            plan.reasoning_effort = plan.model.reasoning_effort_levels[0]
        plan.spec_type = "none"
        if not plan.model.is_loyal and not plan.model.embedded_sampling:
            plan.sampling = {k: v for k, v in presets.get("chat", {}).items() if k != "label"}
    elif p == "B":
        plan.profile_label = "Codigo"
        plan.sampling = {k: v for k, v in presets.get("coding", {"temp": 0.2, "top_p": 0.9, "top_k": 20}).items() if k != "label"}
        plan.spec_type = "ngram-mod"
    elif p == "C":
        plan.profile_label = "Textos largos"
        new_ctx = min(16384, plan.model.context_length or 16384)
        plan.ctx, plan.fit_ctx, plan.kv_type, plan.flash_attn = new_ctx, new_ctx, "q8_0", "on"
        if cur_dev is not None and estimate_vram_gib(plan.model, new_ctx, "q8_0", compat, use_mmproj=plan.use_mmproj, parallel=plan.parallel) > cur_dev.free_gib:
            plan.ngl = "auto"
            print(c_yellow(f"  [AVISO] {new_ctx} tokens superan la VRAM libre de {cur_dev.device_id}; se usara modo hibrido (--fit)."))
    elif p == "D":
        plan.profile_label = "Razonamiento"
        b = input("  Limite tokens thinking (Enter = 1024, 0 = sin limite): ").strip()
        if b == "0":
            plan.reasoning, plan.reasoning_budget = "on", -1
        else:
            plan.reasoning, plan.reasoning_budget = "budget", int(b) if b.isdigit() and int(b) > 0 else 1024
        if plan.model.reasoning_effort_levels:
            lvls = plan.model.reasoning_effort_levels
            def_e = plan.model.reasoning_default_effort or lvls[-1]
            ev = input(f"  Nivel reasoning_effort ({'/'.join(lvls)}, Enter={def_e}): ").strip().lower()
            plan.reasoning_effort = ev if ev in lvls else def_e
        elif not plan.model.supports_thinking:
            print(c_dim("  (Este modelo no anuncia soporte de thinking en su plantilla; se aplicara el flag igualmente.)"))
    elif p == "E":
        plan.profile_label = "Ahorro memoria"
        plan.ctx, plan.fit_ctx, plan.kv_type, plan.flash_attn, plan.cache_ram_mib = 2048, 2048, "q4_0", "on", 0
    elif p == "F":
        plan.profile_label, plan.mode = "Router multi-modelo", "router"
    elif p == "G":
        plan.profile_label, plan.mode, plan.host = "Red local (LAN)", "browser", "0.0.0.0"
        if input("  ¿Generar API key aleatoria? (S/n): ").strip().lower() not in ("n", "no"):
            plan.api_key = "ai-" + secrets.token_urlsafe(12)
            print(c_green(f"  [OK] API key generada: {plan.api_key}"))
    elif p == "L":
        plist = list_presets()
        if not plist:
            print(c_yellow("  No hay presets guardados en config/presets/."))
            return
        for i, pr in enumerate(plist):
            print(f"    [{i}] {pr.get('name', pr['_name'])} (ctx={pr.get('ctx')}, kv={pr.get('kv_type')})")
        idx = input("  Numero de preset: ").strip()
        if idx.isdigit() and 0 <= int(idx) < len(plist):
            apply_preset(plan, plist[int(idx)])
            print(c_green(f"  [OK] Preset aplicado: {plist[int(idx)].get('name')}"))
    elif p == "S":
        nm = input("  Nombre para guardar este preset: ").strip()
        if nm:
            path = save_preset(nm, plan)
            print(c_green(f"  [OK] Guardado en {path}"))


def run_advanced_editor(si: SystemInfo, plan: LaunchPlan, all_models: List[ModelInfo]) -> None:
    auto_draft = find_compatible_draft_model(plan.model, all_models)
    while True:
        cmd, _ = build_command(si, plan)
        print("\n" + c_cyan("--- AJUSTES AVANZADOS (Enter vacio = volver y listo) ---"))
        print(f"  [1] Modo             : {plan.mode} (browser / cli / router)")
        print(f"  [2] Capas / MoE      : -ngl {plan.ngl} | -ncmoe {plan.n_cpu_moe} | -fitt {plan.fit_target_mib} MiB")
        print(f"  [3] Contexto / KV/FA : -c {plan.ctx} | kv={plan.kv_type} | fa={plan.flash_attn}")
        print(f"  [4] Batch / uBatch   : -b {plan.batch_size} -ub {plan.ubatch_size}")
        poll_lbl = f"poll={plan.poll}" if plan.poll >= 0 else "poll=auto"
        print(f"  [5] Hilos CPU / Poll : -t {plan.threads} -tb {plan.threads_batch} | {poll_lbl} (fisicos: {si.physical_cores})")
        print(f"  [6] Carga / Slots    : -lm {plan.load_mode} | -np {plan.parallel} | -cram {plan.cache_ram_mib}M | reuse={plan.cache_reuse}")
        ef_lbl = f" | effort={plan.reasoning_effort}" if plan.reasoning_effort else ""
        print(f"  [7] Thinking         : {plan.reasoning} (off / budget / on) | budget={plan.reasoning_budget}{ef_lbl}")
        print(f"  [8] Muestreo         : {plan.sampling or '(por defecto del modelo)'}")
        d_avail = Path(plan.model.draft_path).name if plan.model.draft_path else (auto_draft.rel_path if auto_draft else "")
        d_lbl = Path(plan.draft_model_path).name if plan.draft_model_path else (f"disponible: {d_avail}" if d_avail else "ninguno")
        print(f"  [9] Especulativo     : spec={plan.spec_type} | draft={d_lbl}")
        if plan.multi_gpu_devices:
            print(f"  [T] Tensor split     : -ts {plan.tensor_split or 'auto'}")
        print(f"  [R] Red / API        : host={plan.host} port={plan.port} key={'si' if plan.api_key else 'no'} auto-web={'si' if plan.open_browser else 'no'}")
        if plan.model.mmproj_path:
            print(f"  [V] Vision (mmproj)  : {'activada' if plan.use_mmproj else 'desactivada'}")
        print(f"  [X] Args extra       : {' '.join(plan.extra_args) if plan.extra_args else '(ninguno)'}")
        if cmd:
            print(c_dim(f"\n  Cmd actual: {fmt_cmd(cmd)}"))

        k = input("\nQue ajuste cambiar (Enter = terminar): ").strip().upper()
        if k == "":
            return
        if k == "1":
            v = input("  Modo (browser/cli/router): ").strip().lower()
            if v in ("browser", "cli", "router"): plan.mode = v
        elif k == "2":
            v = input(f"  -ngl (all/auto/0..100, Enter={plan.ngl}): ").strip()
            if v: plan.ngl = v
            nc = input(f"  -ncmoe (0=desactivado, Enter={plan.n_cpu_moe}): ").strip()
            if nc.isdigit(): plan.n_cpu_moe = int(nc)
            ft = input(f"  --fit-target MiB (Enter={plan.fit_target_mib}): ").strip()
            if ft.isdigit(): plan.fit_target_mib = int(ft)
        elif k == "3":
            cv = input(f"  Contexto (Enter={plan.ctx}): ").strip()
            if cv.isdigit() and int(cv) >= 512:
                plan.ctx = plan.fit_ctx = int(cv)
            kv = input(f"  KV (f16/bf16/q8_0/q5_0/q4_0/f8_e4m3, Enter={plan.kv_type}): ").strip().lower()
            if kv in ("f16", "bf16", "q8_0", "q5_0", "q4_0", "f8_e4m3"):
                plan.kv_type = kv
                if kv != "f16": plan.flash_attn = "on"
            fa = input(f"  Flash Attention (on/auto/off, Enter={plan.flash_attn}): ").strip().lower()
            if fa in ("on", "auto", "off"): plan.flash_attn = fa
        elif k == "4":
            bv = input(f"  -b (Enter={plan.batch_size}): ").strip()
            uv = input(f"  -ub (Enter={plan.ubatch_size}): ").strip()
            if bv.isdigit(): plan.batch_size = int(bv)
            if uv.isdigit(): plan.ubatch_size = int(uv)
        elif k == "5":
            tv = input(f"  -t generacion (Enter={plan.threads}): ").strip()
            tb = input(f"  -tb batch/prompt (Enter={plan.threads_batch}): ").strip()
            pv = input(f"  --poll (-1=auto, 0=sin busy-wait, 0..100, Enter={plan.poll}): ").strip()
            if tv.isdigit() and int(tv) >= 1: plan.threads = int(tv)
            if tb.isdigit() and int(tb) >= 1: plan.threads_batch = int(tb)
            if pv == "-1": plan.poll = -1
            elif pv.isdigit() and 0 <= int(pv) <= 100: plan.poll = int(pv)
        elif k == "6":
            lm = input(f"  -lm (none/auto/mmap/dio/mlock, Enter={plan.load_mode}): ").strip().lower()
            if lm in ("none", "auto", "mmap", "dio", "mlock", "mmap+mlock"): plan.load_mode = lm
            npv = input(f"  -np slots servidor (Enter={plan.parallel}): ").strip()
            if npv.isdigit() and int(npv) >= 1: plan.parallel = int(npv)
            cr = input(f"  -cram MiB (0=off, Enter={plan.cache_ram_mib}): ").strip()
            if cr.isdigit(): plan.cache_ram_mib = int(cr)
            ru = input(f"  --cache-reuse tokens (0=off, Enter={plan.cache_reuse}): ").strip()
            if ru.isdigit(): plan.cache_reuse = int(ru)
        elif k == "7":
            th = input("  Thinking (off/budget/on): ").strip().lower()
            if th in ("off", "budget", "on"):
                plan.reasoning = th
                if th == "off":
                    plan.reasoning_budget = 0
                    if plan.model.reasoning_effort_levels:
                        plan.reasoning_effort = plan.model.reasoning_effort_levels[0]
                elif th == "on":
                    plan.reasoning_budget = -1
            if plan.reasoning == "budget":
                bg = input(f"  Budget tokens (Enter={plan.reasoning_budget if plan.reasoning_budget > 0 else 512}): ").strip()
                plan.reasoning_budget = int(bg) if bg.isdigit() and int(bg) > 0 else 512
            if plan.model.reasoning_effort_levels:
                lvls = plan.model.reasoning_effort_levels
                ev = input(f"  reasoning_effort ({'/'.join(lvls)}, Enter={plan.reasoning_effort or lvls[0]}): ").strip().lower()
                if ev in lvls:
                    plan.reasoning_effort = ev
        elif k == "8":
            for sk in ("temp", "top_p", "top_k", "min_p", "presence_penalty"):
                val = input(f"  {sk} (Enter=mantener {plan.sampling.get(sk, 'unset')}): ").strip()
                if val:
                    try: plan.sampling[sk] = int(val) if sk == "top_k" else float(val)
                    except ValueError: pass
        elif k == "9":
            allowed_spec = ("none", "ngram-cache", "ngram-mod", "ngram-simple", "draft-simple", "draft-mtp", "draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark", "draft-lilicorr")
            sp = input("  --spec-type (none/ngram-cache/ngram-mod/draft-simple/draft-mtp/draft-dflash/draft-dflash2/draft-eagle3/draft-dspark/draft-lilicorr): ").strip().lower()
            if sp in allowed_spec:
                plan.spec_type = sp
            paired_draft = plan.model.draft_path
            if paired_draft:
                d_kind = plan.model.draft_kind or "draft-simple"
                if input(f"  ¿Usar acelerador emparejado {Path(paired_draft).name}? (s/N): ").strip().lower() in ("s", "si", "y", "yes"):
                    plan.draft_model_path = paired_draft
                    if plan.spec_type == "none":
                        plan.spec_type = d_kind
            elif auto_draft and input(f"  ¿Usar draft model {auto_draft.rel_path}? (s/N): ").strip().lower() in ("s", "si", "y", "yes"):
                plan.draft_model_path = auto_draft.path
                if plan.spec_type == "none":
                    plan.spec_type = "draft-simple"
            if plan.spec_type == "none":
                plan.draft_model_path = None
        elif k == "T" and plan.multi_gpu_devices:
            tv = input(f"  -ts proporciones (ej: 0.75,0.25, Enter={plan.tensor_split}): ").strip()
            plan.tensor_split = tv
        elif k == "R":
            hv = input(f"  Host (127.0.0.1 o 0.0.0.0, Enter={plan.host}): ").strip()
            if hv: plan.host = hv
            pv = input(f"  Puerto (Enter={plan.port}): ").strip()
            if pv.isdigit() and 1 <= int(pv) <= 65535: plan.port = int(pv)
            kv = input("  API key (Enter=mantener, '-'=quitar, 'auto'=generar): ").strip()
            if kv == "-": plan.api_key = ""
            elif kv.lower() == "auto": plan.api_key = "ai-" + secrets.token_urlsafe(12)
            elif kv: plan.api_key = kv
            ob = input("  ¿Abrir navegador al estar listo? (S/n): ").strip().lower()
            if ob in ("n", "no"): plan.open_browser = False
            elif ob in ("s", "si", "y", "yes"): plan.open_browser = True
        elif k == "V" and plan.model.mmproj_path:
            plan.use_mmproj = not plan.use_mmproj
        elif k == "X":
            raw = input("  Args extra (vacio = limpiar): ").strip()
            plan.extra_args = raw.split() if raw else []


def print_inspect(si: SystemInfo, models: List[ModelInfo], compat: Dict[str, Any], profile: Dict[str, Any], as_json: bool, preflight: PreflightReport) -> None:
    if as_json:
        payload = {"system": asdict(si), "preflight": asdict(preflight), "models": []}
        for m in models:
            rec = build_plan(si, m, compat, profile, preflight=preflight, all_models=models)
            cmd, _ = build_command(si, rec)
            payload["models"].append({"model": asdict(m), "recommendation": {"backend": rec.backend, "device_id": rec.device_id, "ctx": rec.ctx, "kv_type": rec.kv_type, "flash_attn": rec.flash_attn, "load_mode": rec.load_mode, "n_cpu_moe": rec.n_cpu_moe, "threads": rec.threads, "poll": rec.poll, "parallel": rec.parallel, "cache_ram_mib": rec.cache_ram_mib, "cache_reuse": rec.cache_reuse, "reasoning": rec.reasoning, "reasoning_effort": rec.reasoning_effort, "fit_badge": rec.fit_badge, "reason": rec.reason, "warnings": rec.warnings, "command": cmd}})
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    print_header(si, preflight)
    print("\n" + c_cyan("=== MODELOS Y RECOMENDACION AUTOMATICA ==="))
    for i, m in enumerate(models):
        rec = build_plan(si, m, compat, profile, preflight=preflight, all_models=models)
        cmd, _ = build_command(si, rec)
        print(f"\n[{i}] {m.rel_path} ({m.short_desc}, {m.size_gib:.2f} GiB | arch={m.arch} | ctx_nativo={m.context_length} | thinking={m.supports_thinking})")
        print_plan_summary(rec)
        if cmd:
            print(f"  Cmd browser : {c_dim(fmt_cmd(cmd))}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable-AI-USB (launch_server): lanzador dinamico para llama.cpp")
    ap.add_argument("--inspect", action="store_true", help="Mostrar analisis de hardware, verificaciones y comandos")
    ap.add_argument("--json", action="store_true", help="Con --inspect, salida en JSON")
    ap.add_argument("--check-env", action="store_true", help="Verificar Python, venv y requirements.txt")
    ap.add_argument("--force-venv", action="store_true", help="Crear/usar venv aunque requirements.txt este vacio")
    ap.add_argument("--setup", action="store_true", help="Descargar o actualizar binarios portables en bin/")
    ap.add_argument("--setup-targets", type=str, default=None, help="Con --setup: win,win-cuda,linux,linux-cuda")
    ap.add_argument("--setup-dry-run", action="store_true", help="Mostrar que se descargaria (con SHA-256) sin bajar")
    ap.add_argument("--download-model", action="store_true", help="Buscar y descargar un modelo GGUF desde Hugging Face")
    ap.add_argument("--skip-update-check", action="store_true", help="Omitir comprobacion de actualizaciones en GitHub")
    ap.add_argument("--force-check", action="store_true", help="Resetear contadores de fallos y re-verificar")
    ap.add_argument("--dry-run", action="store_true", help="Mostrar comando final sin ejecutar llama.cpp")
    ap.add_argument("--model", type=str, default=None, help="Indice o subcadena del modelo")
    ap.add_argument("--mode", choices=["browser", "cli", "router"], default=None, help="Modo directo")
    return ap.parse_args()


def main(entry_script: Path) -> int:
    setup_console()
    args = parse_args()
    env_rc = ensure_venv_and_deps(entry_script, force_venv=args.force_venv, check_only=args.check_env)
    if env_rc is not None:
        return env_rc
    if args.setup or args.setup_dry_run:
        tlist = [t.strip().lower() for t in args.setup_targets.split(",") if t.strip()] if args.setup_targets else (["win", "win-cuda", "linux", "linux-cuda"] if args.setup_dry_run else None)
        return run_binary_setup(targets=tlist, dry_run=args.setup_dry_run)

    compat = load_compat()
    si = detect_system()
    if args.download_model:
        return run_hf_downloader(si)

    if not si.backends:
        print(c_yellow("\n[AVISO] No se encontraron binarios de llama.cpp en 'bin/'."))
        if sys.stdin.isatty() and not args.inspect:
            if run_binary_setup() != 0:
                return 1
            si = detect_system()
        if not si.backends:
            print("  Ejecuta: python3 launcher.py --setup")
            return 1

    preflight = run_preflight_checks(si, skip_update_check=args.skip_update_check, force_check=args.force_check)
    models = scan_models(compat)
    if not models:
        print_header(si, preflight)
        print(c_yellow(f"\n[AVISO] Binarios listos, pero no hay modelos .gguf en '{MODELS_DIR}'."))
        if sys.stdin.isatty() and not args.inspect and input("¿Buscar y descargar un modelo desde Hugging Face ahora? (S/n): ").strip().lower() not in ("n", "no"):
            run_hf_downloader(si)
            models = scan_models(compat)
        if not models:
            print("  Copia tus modelos .gguf en 'modelos/' (ver modelos/LEEME.md) y vuelve a arrancar.")
            return 1

    machine_id = compute_machine_id(si)
    profile = load_profile(machine_id)
    if args.inspect:
        print_inspect(si, models, compat, profile, args.json, preflight)
        return 0

    if args.model is not None or args.mode == "router":
        sel = models[0]
        if args.model is not None:
            if args.model.isdigit() and int(args.model) < len(models):
                sel = models[int(args.model)]
            else:
                found = next((m for m in models if args.model.lower() in m.rel_path.lower()), None)
                if not found:
                    print(c_red(f"[!] Modelo no encontrado: {args.model}"))
                    return 1
                sel = found
        for ok, lbl, msg in preflight.summary_lines():
            if not ok:
                print(c_yellow(f"[AVISO] {lbl}: {msg}"))
        plan = build_plan(si, sel, compat, profile, mode=args.mode or "browser", preflight=preflight, all_models=models)
        rc = execute_plan(si, plan, dry_run=args.dry_run)
        if not args.dry_run:
            record_backend_result(plan.backend, rc == 0)
        return rc

    print_header(si, preflight)
    if not preflight.syslib_ok and preflight.linux_install_hint:
        if input(c_yellow(f"\n[?] Faltan libs Linux ({', '.join(preflight.missing_libs)}). ¿Instalar ahora con '{preflight.linux_install_hint}'? (s/N): ")).strip().lower() in ("s", "si", "y", "yes"):
            subprocess.run(preflight.linux_install_hint, shell=True, check=False)
            preflight = run_preflight_checks(si, skip_update_check=True)
    if preflight.update_available and preflight.update_targets:
        if input(c_yellow(f"\n[?] Nueva version de llama.cpp disponible ({preflight.latest_tag}). ¿Actualizar ahora? (s/N, Enter = arrancar ya): ")).strip().lower() in ("s", "si", "y", "yes"):
            if run_binary_setup(targets=preflight.update_targets) == 0:
                si = detect_system()
                preflight = run_preflight_checks(si, skip_update_check=True)
            else:
                print(c_yellow("[AVISO] No se pudo actualizar; continuando con binarios locales."))
            print_header(si, preflight)

    model: Optional[ModelInfo] = None
    while model is None:
        model = choose_model(si, models, compat, profile, preflight)
        if model is None:
            models = scan_models(compat)
            print_header(si, preflight)
    plan = choose_gpu_and_engine(si, model, compat, profile, preflight, models)

    while True:
        print("\n" + c_cyan(f"=== PASO 3 / 3: MODO Y PERFIL PARA {model.rel_path} ==="))
        print_plan_summary(plan)
        print()
        print(c_green("  [Enter] Arrancar en NAVEGADOR     (Web UI + API local)"))
        print("  [1]     Arrancar en TERMINAL      (chat ligero en consola)")
        print("  [2]     Perfiles / Presets        (rapido / codigo / textos largos / router / LAN / guardar)")
        print("  [3]     Auto-Benchmark            (rapido o profundo; guarda build y ganador)")
        print("  [4]     Ajustes avanzados         (ngl, ncmoe, ctx, KV, FA, np, cram, reuse, draft, red)")
        print("  [5]     Actualizar llama.cpp      (descarga/organiza bin/ con SHA-256)")
        print("  [6]     Re-verificar entorno      (resetea contadores y revisa libs/CUDA/red)")
        print("  [G]     Cambiar de grafica/motor  (volver al Paso 2)")
        print("  [H]     Descargar modelo GGUF     (Hugging Face -> modelos/)")

        ch = input("\nElige opcion: ").strip().upper()
        if ch == "":
            if plan.mode != "router":
                plan.mode = "browser"
            break
        elif ch == "1":
            plan.mode = "cli"
            break
        elif ch == "2":
            apply_quick_profile(si, plan, compat)
        elif ch == "3":
            prev_key = (plan.backend, plan.device_id)
            winner = run_auto_benchmark(si, model, machine_id, profile, compat, preflight=preflight)
            if winner:
                win_key = (winner["backend"], winner["device_id"])
                if win_key != prev_key:
                    ans = input(c_yellow(f"\n[?] Ganador: {winner['backend'].upper()} ({winner.get('device_id') or 'CPU'}, {winner['tg_ts']:.1f} t/s). ¿Aplicar en lugar de {prev_key[1] or 'CPU'}? (S/n): ")).strip().lower()
                    if ans not in ("n", "no"):
                        plan = build_plan(si, model, compat, profile, preflight=preflight, all_models=models)
                else:
                    plan = build_plan(si, model, compat, profile, preflight=preflight, all_models=models)
            input("\nPulsa Enter para continuar...")
        elif ch == "4":
            run_advanced_editor(si, plan, models)
        elif ch == "5":
            run_binary_setup()
            si = detect_system()
            preflight = run_preflight_checks(si, skip_update_check=True)
            plan = build_plan(si, model, compat, profile, preflight=preflight, all_models=models)
            print_header(si, preflight)
        elif ch == "6":
            si = detect_system()
            preflight = run_preflight_checks(si, force_check=True)
            plan = build_plan(si, model, compat, profile, preflight=preflight, all_models=models)
            print_header(si, preflight)
        elif ch == "G":
            plan = choose_gpu_and_engine(si, model, compat, profile, preflight, models)
        elif ch == "H":
            run_hf_downloader(si)
            models = scan_models(compat)
            print_header(si, preflight)
        else:
            print(c_yellow("Opcion no valida."))

    rc = execute_plan(si, plan, dry_run=args.dry_run)
    if args.dry_run:
        return rc
    fails = record_backend_result(plan.backend, rc == 0)
    if rc != 0:
        if fails >= MAX_CONSECUTIVE_FAILURES:
            print(c_yellow(f"[AVISO] {plan.backend.upper()} fallo {fails} veces seguidas; se priorizara alternativa."))
        fb = "cpu" if plan.backend == "vulkan" else ("vulkan" if "vulkan" in si.backends else "cpu")
        if input(c_yellow(f"\n[?] El proceso termino con error ({rc}). ¿Reintentar en [{fb.upper()}]? (S/n): ")).strip().lower() not in ("n", "no"):
            fb_dev = sorted([d for d in si.devices if d.backend == fb], key=lambda d: d.score, reverse=True) if fb != "cpu" else []
            plan = build_plan(si, model, compat, profile, backend=fb, device=fb_dev[0] if fb_dev else None, mode=plan.mode, preflight=preflight, all_models=models)
            rc = execute_plan(si, plan, dry_run=False)
            record_backend_result(plan.backend, rc == 0)
    return rc
