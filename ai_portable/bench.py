"""Auto-Benchmark con llama-bench (rapido y profundo: -fa, hilos CPU y --poll dinamico, guarda build)."""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from .core import c_bold, c_cyan, c_green, c_red, c_yellow, save_profile
from .models import BackendInfo, DeviceInfo, ModelInfo, PreflightReport, SystemInfo
from .planner import dynamic_default_cpu_poll, get_rule, is_weak_uma_device, model_cache_key


def _classify_bench_error(stderr: str) -> str:
    low = stderr.lower()
    if "device lost" in low or "vk_error_device_lost" in low:
        return "device lost (GPU/iGPU colgada)"
    if "out of memory" in low or "failed to allocate" in low:
        return "memoria insuficiente"
    if "invalid argument" in low or "invalid parameter" in low:
        return "argumento incompatible"
    return "error de ejecucion"


def run_single_bench(
    bi: BackendInfo,
    model_path: str,
    dev_id: Optional[str],
    ngl: int,
    fa: str,
    threads: int,
    load_mode: str,
    pp: int = 128,
    tg: int = 32,
    poll: int = -1,
) -> Tuple[Optional[Tuple[float, float]], str]:
    if not bi.bench_path:
        return None, "sin llama-bench"
    cmd = [
        bi.bench_path, "-m", model_path, "-ngl", str(ngl), "-fa", fa,
        "-t", str(threads), "-lm", load_mode, "-p", str(pp), "-n", str(tg), "-r", "1", "-o", "json",
    ]
    if poll >= 0:
        cmd += ["--poll", str(poll)]
    cmd += ["-dev", "none"] if dev_id is None else ["-dev", dev_id]
    env = os.environ.copy()
    env.update(bi.env)
    try:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=150, check=False)
        if p.returncode != 0:
            return None, _classify_bench_error(p.stderr or "")
        pp_ts = tg_ts = 0.0
        for row in json.loads(p.stdout):
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                pp_ts = float(row.get("avg_ts", 0.0))
            elif row.get("n_gen", 0) > 0:
                tg_ts = float(row.get("avg_ts", 0.0))
        return ((round(pp_ts, 2), round(tg_ts, 2)), "") if (pp_ts or tg_ts) else (None, "salida vacia")
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except Exception as exc:
        return None, str(exc)


def _cpu_thread_candidates(si: SystemInfo) -> List[int]:
    return sorted({max(1, si.physical_cores - 1), si.physical_cores, si.logical_threads})


def run_auto_benchmark(
    si: SystemInfo,
    m: ModelInfo,
    machine_id: str,
    profile: Dict[str, Any],
    compat: Dict[str, Any],
    preflight: Optional[PreflightReport] = None,
) -> Optional[Dict[str, Any]]:
    print("\n" + c_cyan("=" * 66))
    print(c_cyan(f"  AUTO-BENCHMARK: {m.rel_path} ({m.short_desc})"))
    print(c_cyan("=" * 66))
    print("  [Enter] Rapido   (GPUs reales + CPU si no hay GPU dedicada)")
    print("  [1]     Profundo (compara -fa off/on, hilos CPU y --poll 0/50)")
    deep = input("\nElige modo: ").strip() == "1"

    # (label, backend_info, device_or_none, ngl, fa, threads, poll)
    cands: List[Tuple[str, BackendInfo, Optional[DeviceInfo], int, str, int, int]] = []
    for d in si.devices:
        bi = si.backends.get(d.backend)
        if not bi or not bi.bench_path:
            continue
        fa_list = ("off", "on") if deep else ("on" if d.is_modern_gpu else "auto",)
        for fa in fa_list:
            lbl = f"{bi.label} [{d.device_id}] (fa={fa})" if deep else f"{bi.label} [{d.device_id}: {d.name}]"
            cands.append((lbl, bi, d, 99, fa, si.physical_cores, -1))

    any_b = next((b for b in si.backends.values() if b.bench_path), None)
    only_weak_uma = bool(si.devices) and all(is_weak_uma_device(d) for d in si.devices)
    include_cpu = bool(any_b) and (
        not cands
        or only_weak_uma
        or deep
        or input("\n¿Incluir Solo CPU para comparar? (s/N): ").strip().lower() in ("s", "si", "y", "yes")
    )
    if include_cpu and any_b:
        if deep:
            for t in _cpu_thread_candidates(si):
                for pl in (0, 50):
                    cands.append((f"Solo CPU (-t {t} --poll {pl})", any_b, None, 0, "auto", t, pl))
        else:
            def_poll = dynamic_default_cpu_poll(si, preflight)
            lbl = f"Solo CPU (-t {si.physical_cores}" + (f" --poll {def_poll}" if def_poll >= 0 else "") + ")"
            cands.append((lbl, any_b, None, 0, "auto", si.physical_cores, def_poll))

    if not cands:
        print(c_red("[!] No se encontro llama-bench."))
        return None

    lm = "none" if si.storage.is_removable_or_exfat else "auto"
    inst_builds = preflight.installed_builds if preflight else {}
    max_build = get_rule(m, compat).get("max_build_for_warn", 0) or 0
    results: List[Dict[str, Any]] = []

    for label, bi, d, ngl, fa, thr, pl in cands:
        bnum = inst_builds.get(bi.name, 0)
        note = " (puede ser lento)" if (d and bi.name in get_rule(m, compat).get("warn_backends", {}) and (not max_build or bnum <= max_build)) else ""
        print(f"\nMidiendo {c_bold(label)}{note}...")
        res, err_note = run_single_bench(bi, m.path, d.device_id if d else None, ngl, fa, thr, lm, poll=pl)
        if not res:
            print(c_yellow(f"  -> Omitido ({err_note})."))
            continue
        pp_ts, tg_ts = res
        print(f"  -> Prompt: {c_green(f'{pp_ts:.1f} t/s')} | Generacion: {c_green(f'{tg_ts:.1f} t/s')}")
        results.append({
            "label": label,
            "backend": "cpu" if d is None else bi.name,
            "device_id": d.device_id if d else None,
            "device_name": d.name if d else "CPU",
            "fa": fa,
            "threads": thr,
            "poll": pl if pl >= 0 else None,
            "llama_build": bnum,
            "pp_ts": pp_ts,
            "tg_ts": tg_ts,
            "date": time.strftime("%Y-%m-%d %H:%M"),
        })

    if not results:
        print(c_red("\n[!] Ninguna prueba devolvio resultados."))
        return None

    results.sort(key=lambda r: (r["tg_ts"], r["pp_ts"]), reverse=True)
    print("\n" + c_cyan("--- TABLA DE RESULTADOS ---"))
    print(f"{'#':<3} {'Motor / GPU':<42} {'Prompt':>10} {'Generacion':>12}")
    print("-" * 71)
    for i, r in enumerate(results, 1):
        line = f"{i:<3} {r['label'][:42]:<42} {r['pp_ts']:>7.1f} t/s {r['tg_ts']:>8.1f} t/s" + (" <-- MEJOR" if i == 1 else "")
        print(c_green(line) if i == 1 else line)

    winner = results[0]
    profile.setdefault("machine_id", machine_id)
    profile.setdefault("hostname", si.hostname)
    profile.setdefault("benchmarks", {})[model_cache_key(m)] = winner
    if save_profile(machine_id, profile):
        print(c_green(f"\n[OK] Ganador guardado en config/profiles/{machine_id}.json (build b{winner['llama_build']})"))
    return winner
