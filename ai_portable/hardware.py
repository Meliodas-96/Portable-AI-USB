"""Deteccion real de hardware (CPU, RAM, GPUs, VRAM libre) y verificaciones previas."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .bins import backend_src_dir, detect_installed_build, discover_backends, extract_build_num, fetch_latest_llama_release
from .core import IS_WINDOWS, MAX_CONSECUTIVE_FAILURES, MODELS_DIR, BASE_DIR, load_runtime_state, run_capture, save_runtime_state
from .env import detect_storage
from .models import BackendInfo, DeviceInfo, PreflightReport, SystemInfo


def detect_cpu_ram() -> Tuple[str, int, int, float, float]:
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2) if logical >= 4 else logical
    cpu_name = platform.processor() or "Desconocido"
    ram_total = ram_free = 0.0
    if IS_WINDOWS:
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                ram_total, ram_free = st.ullTotalPhys / (1024 ** 3), st.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
        out = run_capture([
            "powershell", "-NoProfile", "-Command",
            "$c=(Get-CimInstance Win32_Processor | Select-Object -First 1); "
            "if($c){Write-Output ($c.Name.Trim()+'|'+$c.NumberOfCores+'|'+$c.NumberOfLogicalProcessors)}",
        ], timeout=10)
        for line in out.splitlines():
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 3:
                    cpu_name = parts[0] or cpu_name
                    try:
                        physical, logical = max(1, int(parts[1])), max(1, int(parts[2]))
                    except ValueError:
                        pass
                break
    else:
        try:
            pairs, pid, cid = set(), "", ""
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if ":" not in line:
                    continue
                k, v = [x.strip() for x in line.split(":", 1)]
                if k == "model name" and cpu_name in ("", "Desconocido", "x86_64", "aarch64"):
                    cpu_name = v
                elif k == "physical id":
                    pid = v
                elif k == "core id":
                    cid = v
                    if pid != "":
                        pairs.add((pid, cid))
            if pairs:
                physical = len(pairs)
        except Exception:
            pass
        try:
            vals = {m.group(1): int(m.group(2)) for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines() if (m := re.match(r"^(\w+):\s+(\d+)\s+kB", ln))}
            ram_total = vals.get("MemTotal", 0) / 1048576.0
            ram_free = vals.get("MemAvailable", vals.get("MemFree", 0)) / 1048576.0
        except Exception:
            pass
    return cpu_name, physical, logical, round(ram_total, 1), round(ram_free, 1)


def score_device(dev: DeviceInfo) -> float:
    fg = dev.free_gib
    if dev.backend in ("cuda", "cuda-custom"):
        try:
            cc = float(dev.compute_cap) if dev.compute_cap else 7.0
        except ValueError:
            cc = 7.0
        return 1000.0 + cc * 40.0 + fg * 10.0
    if dev.backend == "rocm":
        return 850.0 + fg * 10.0
    if dev.uma:
        return 120.0 + (20.0 if dev.fp16 else 0.0) + fg * 3.0
    if dev.matrix_cores and dev.matrix_cores != "none":
        return 800.0 + fg * 10.0
    if dev.fp16:
        return 600.0 + fg * 10.0
    return 150.0 + fg * 5.0


def _detect_devices_for_backend(backend: BackendInfo) -> List[DeviceInfo]:
    probe = backend.bench_path or backend.cli_path
    if not probe:
        return []
    out = run_capture([probe, "--list-devices"], env=backend.env, timeout=20)
    if not out:
        return []
    vk_caps, cu_caps = {}, {}
    for line in out.splitlines():
        mv = re.search(
            r"ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\(([^)]+)\)\s*\|\s*uma:\s*(\d+)\s*\|\s*rebar:\s*(\d+)"
            r"\s*\|\s*fp16:\s*(\d+)\s*\|\s*bf16:\s*(\d+)\s*\|\s*fp8:\s*(\d+).*?matrix cores:\s*([^\r\n|]+)", line,
        )
        if mv:
            vk_caps[int(mv.group(1))] = {
                "vendor": mv.group(3).strip(), "uma": mv.group(4) == "1", "rebar": mv.group(5) == "1",
                "fp16": mv.group(6) == "1", "bf16": mv.group(7) == "1", "fp8": mv.group(8) == "1",
                "matrix_cores": mv.group(9).strip(),
            }
            continue
        mc = re.search(r"Device\s+(\d+):\s*(.+?),\s*compute capability\s*([0-9.]+)", line)
        if mc:
            cu_caps[int(mc.group(1))] = mc.group(3).strip()

    devices, seen, in_sec = [], set(), False
    for line in out.splitlines():
        tr = line.strip()
        if tr.startswith("Available devices:"):
            in_sec = True
            continue
        if not in_sec:
            continue
        md = re.match(r"^([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s*free\)\s*$", tr)
        if not md:
            continue
        dev_id, dev_name, tot_s, free_s = md.groups()
        if dev_id in seen or any(sw in dev_name.lower() for sw in ("llvmpipe", "lavapipe", "swiftshader", "softpipe")):
            continue
        seen.add(dev_id)
        dev = DeviceInfo(backend=backend.name, device_id=dev_id, name=dev_name.strip(), total_mib=int(tot_s), free_mib=int(free_s))
        im = re.search(r"(\d+)$", dev_id)
        idx = int(im.group(1)) if im else 0
        if dev_id.lower().startswith("vulkan") and idx in vk_caps:
            c = vk_caps[idx]
            dev.vendor, dev.uma, dev.rebar, dev.fp16, dev.bf16, dev.fp8, dev.matrix_cores = c["vendor"], c["uma"], c["rebar"], c["fp16"], c["bf16"], c["fp8"], c["matrix_cores"]
        elif dev_id.lower().startswith("cuda") and idx in cu_caps:
            dev.vendor, dev.compute_cap, dev.fp16 = "NVIDIA", cu_caps[idx], True
        elif dev_id.lower().startswith("rocm"):
            dev.vendor, dev.fp16 = "AMD", True
        dev.score = score_device(dev)
        devices.append(dev)
    return devices


def detect_system() -> SystemInfo:
    backends = discover_backends()
    cpu_name, phys, log, rtot, rfree = detect_cpu_ram()
    storage = detect_storage(MODELS_DIR if MODELS_DIR.exists() else BASE_DIR)
    devs: List[DeviceInfo] = []
    for b in backends.values():
        devs.extend(_detect_devices_for_backend(b))
    devs.sort(key=lambda d: d.score, reverse=True)
    return SystemInfo(f"{platform.system()} {platform.release()}", platform.machine(), socket.gethostname(), cpu_name, phys, log, rtot, rfree, storage, backends, devs)


def compute_machine_id(si: SystemInfo) -> str:
    sig = sorted(f"{d.backend}:{d.name}:{d.total_mib}" for d in si.devices)
    return hashlib.sha256("|".join([platform.system(), si.os_arch, si.cpu_name, *sig]).encode("utf-8", errors="replace")).hexdigest()[:16]


def _detect_cuda_binary_major(binfo: BackendInfo) -> int:
    sd = backend_src_dir(binfo)
    vjson = sd / ".version.json"
    if vjson.is_file():
        try:
            for a in json.loads(vjson.read_text(encoding="utf-8")).get("assets", []):
                m = re.search(r"cuda-(\d+)\.\d+", str(a))
                if m:
                    return int(m.group(1))
        except Exception:
            pass
    for pat in ("cudart64_*.dll", "libcudart.so.*", "*cuda-*.tar.*"):
        for f in sd.glob(pat):
            m = re.search(r"(?:cudart64_|libcudart\.so\.|cuda-)(\d+)", f.name)
            if m:
                return int(m.group(1))
    return 0


def check_cuda_driver(si: SystemInfo) -> Tuple[bool, str, str, int, str]:
    cb = si.backends.get("cuda") or si.backends.get("cuda-custom")
    if not cb:
        return True, "", "", 0, ""
    bm = _detect_cuda_binary_major(cb)
    if not shutil.which("nvidia-smi"):
        return (False, "", "", bm, "No se encontro nvidia-smi (driver NVIDIA ausente).") if bm else (True, "", "", 0, "")
    out = run_capture(["nvidia-smi"], timeout=6)
    md = re.search(r"(?:Driver|KMD)\s+Version:\s*([0-9.]+)", out)
    mc = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", out)
    dv = md.group(1) if md else "desconocido"
    if not mc:
        return True, dv, "", bm, ""
    dm, dn = int(mc.group(1)), int(mc.group(2))
    if bm and dm < bm:
        return False, dv, f"{dm}.{dn}", bm, f"Driver NVIDIA {dv} soporta hasta CUDA {dm}.{dn}, pero binario requiere {bm}.x."
    return True, dv, f"{dm}.{dn}", bm, ""


def check_linux_syslibs(si: SystemInfo) -> Tuple[bool, List[str], List[str], str]:
    if IS_WINDOWS or not shutil.which("ldd"):
        return True, [], [], ""
    sample = next((b for b in si.backends.values() if b.cli_path), None)
    if not sample or not sample.cli_path:
        return True, [], [], ""
    miss_req = list(dict.fromkeys(ln.strip().split()[0] for ln in run_capture(["ldd", sample.cli_path], env=sample.env, timeout=8).splitlines() if "=> not found" in ln))
    miss_opt: List[str] = []
    vk = si.backends.get("vulkan")
    if vk and (Path(vk.bin_dir) / "libggml-vulkan.so").is_file():
        miss_opt = [ln.strip().split()[0] for ln in run_capture(["ldd", str(Path(vk.bin_dir) / "libggml-vulkan.so")], env=vk.env, timeout=8).splitlines() if "=> not found" in ln and ln.strip().split()[0] not in miss_req]
    hint = ""
    if miss_req:
        pm = {"libgomp.so.1": ("libgomp1", "libgomp", "gcc-libs"), "libssl.so.3": ("libssl3", "openssl-libs", "openssl"), "libcrypto.so.3": ("libssl3", "openssl-libs", "openssl"), "libstdc++.so.6": ("libstdc++6", "libstdc++", "gcc-libs")}
        if shutil.which("apt-get"):
            pkgs = sorted({pm[m][0] for m in miss_req if m in pm})
            hint = f"sudo apt-get update && sudo apt-get install -y {' '.join(pkgs)}" if pkgs else ""
        elif shutil.which("dnf"):
            pkgs = sorted({pm[m][1] for m in miss_req if m in pm})
            hint = f"sudo dnf install -y {' '.join(pkgs)}" if pkgs else ""
        elif shutil.which("pacman"):
            pkgs = sorted({pm[m][2] for m in miss_req if m in pm})
            hint = f"sudo pacman -S --noconfirm {' '.join(pkgs)}" if pkgs else ""
    return (not miss_req), miss_req, miss_opt, hint


def classify_power_saving(power_profile: str, governor: str, epp: str) -> bool:
    """Evalua de forma dinamica si Linux esta limitando CPU/iGPU por ahorro de energia."""
    pp = power_profile.strip().lower()
    gov = governor.strip().lower()
    ep = epp.strip().lower()
    if pp in ("power-saver", "low-power"):
        return True
    if ep in ("power", "balance_power"):
        return True
    # intel_pstate / amd-pstate usan governor='powersave' incluso en modo rendimiento si EPP != power
    if gov == "powersave" and not ep and pp == "":
        return False
    return False


def detect_linux_power_profile() -> Tuple[str, str, str, bool]:
    """Lee perfil energetico, governor y EPP en Linux (solo lectura, sin sudo)."""
    if IS_WINDOWS:
        return "", "", "", False
    gov = epp = pp = ""
    gov_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    epp_p = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    try:
        if gov_p.is_file():
            gov = gov_p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    try:
        if epp_p.is_file():
            epp = epp_p.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    if shutil.which("powerprofilesctl"):
        pp_out = run_capture(["powerprofilesctl", "get"], timeout=2).strip()
        pp = pp_out.splitlines()[0].strip() if pp_out else ""
    return pp, gov, epp, classify_power_saving(pp, gov, epp)


def run_preflight_checks(si: SystemInfo, skip_update_check: bool = False, force_check: bool = False) -> PreflightReport:
    rep = PreflightReport()
    state = load_runtime_state()
    if force_check:
        state["update_check_failures"] = 0
        state["backend_failures"] = {}
        save_runtime_state(state)

    rep.syslib_ok, rep.missing_libs, rep.optional_missing_libs, rep.linux_install_hint = check_linux_syslibs(si)
    rep.power_profile, rep.cpu_governor, rep.cpu_epp, rep.is_power_saving = detect_linux_power_profile()
    rep.cuda_ok, rep.cuda_driver_ver, rep.cuda_driver_cuda, rep.cuda_bin_major, rep.cuda_warning = check_cuda_driver(si)
    if not rep.cuda_ok:
        rep.degraded_backends["cuda"] = rep.cuda_warning
    for bn, cnt in state.get("backend_failures", {}).items():
        if int(cnt) >= MAX_CONSECUTIVE_FAILURES and bn in si.backends and bn not in rep.degraded_backends:
            rep.degraded_backends[bn] = f"fallo {cnt} veces seguidas (usa [6] para resetear)."

    for bn, bi in si.backends.items():
        num = detect_installed_build(bi)
        if num:
            rep.installed_builds[bn] = num
    min_local = min(rep.installed_builds.values()) if rep.installed_builds else 0
    local_lbl = f"b{min_local}" if min_local else "desconocida"
    fails = int(state.get("update_check_failures", 0))
    rep.update_failures = fails

    if skip_update_check:
        rep.update_status_msg = f"{local_lbl} (comprobacion omitida)"
        return rep
    if fails >= MAX_CONSECUTIVE_FAILURES and not force_check:
        rep.update_failed_skipped = True
        rep.update_status_msg = f"{local_lbl} | sin red ({fails} fallos seguidos; arranque local, usa [5]/[6])"
        return rep

    try:
        tag, _assets = fetch_latest_llama_release(timeout=3.5)
        lnum = extract_build_num(tag)
        rep.latest_tag, rep.latest_build = tag, lnum
        state["update_check_failures"], state["last_update_check"], state["latest_known_tag"] = 0, time.strftime("%Y-%m-%d %H:%M"), tag
        save_runtime_state(state)
        if min_local and lnum > min_local:
            rep.update_available = True
            tmap = {"vulkan": "win", "cuda": "win-cuda"} if IS_WINDOWS else {"vulkan": "linux", "cuda": "linux-cuda"}
            rep.update_targets = [tmap[b] for b, n in rep.installed_builds.items() if b in tmap and n < lnum]
            rep.update_status_msg = f"{local_lbl} -> nueva {tag} disponible (opcion [5])"
        else:
            rep.update_status_msg = f"{local_lbl} (al dia)" if min_local else f"ultima: {tag}"
    except Exception:
        fails += 1
        state["update_check_failures"], state["last_update_check"] = fails, time.strftime("%Y-%m-%d %H:%M")
        save_runtime_state(state)
        rep.update_failures = fails
        rep.update_failed_skipped = fails >= MAX_CONSECUTIVE_FAILURES
        rep.update_status_msg = f"{local_lbl} | sin red ({fails} fallos; arranque local)" if rep.update_failed_skipped else f"{local_lbl} | sin red ({fails}/{MAX_CONSECUTIVE_FAILURES})"
    return rep
