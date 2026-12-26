#!/usr/bin/env python3
"""AI-Portable: lanzador dinamico multiplataforma para llama.cpp (Windows/Linux).

Sin dependencias externas (solo biblioteca estandar de Python 3.8+).
Detecta hardware real (CPU fisica/logica, RAM libre, GPUs y VRAM libre real via
llama-bench/llama-cli --list-devices, tipo de almacenamiento USB/exFAT vs SSD),
inspecciona la cabecera binaria de cada GGUF y selecciona el backend, GPU y
flags optimos automaticamente, con soporte de Auto-Benchmark y perfiles por PC.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import zipfile
import threading
import time
import urllib.request
import webbrowser
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Utilidades de consola y configuracion
# ---------------------------------------------------------------------------

IS_WINDOWS = os.name == "nt"
BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin"
MODELS_DIR = BASE_DIR / "modelos"
CONFIG_DIR = BASE_DIR / "config"
COMPAT_PATH = CONFIG_DIR / "compat.json"
PROFILES_DIR = CONFIG_DIR / "profiles"
TMP_LINUX_ROOT = Path("/tmp/llama-portable-linux")


def setup_console() -> None:
    """Configura salida UTF-8 segura en Windows/Linux."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if IS_WINDOWS:
        # Activar ANSI en terminales modernos sin fallar en cmd antiguo
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            pass


USE_COLOR = sys.stdout.isatty()


def clr(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def c_cyan(t: str) -> str:
    return clr(t, "96")


def c_green(t: str) -> str:
    return clr(t, "92")


def c_yellow(t: str) -> str:
    return clr(t, "93")


def c_red(t: str) -> str:
    return clr(t, "91")


def c_dim(t: str) -> str:
    return clr(t, "90")


def c_bold(t: str) -> str:
    return clr(t, "1")


def clear_screen() -> None:
    if sys.stdout.isatty():
        os.system("cls" if IS_WINDOWS else "clear")


def load_compat() -> Dict[str, Any]:
    default_compat: Dict[str, Any] = {
        "schema_version": 1,
        "backend_rules": {
            "TQ2_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "warn_backends": {
                    "cuda": "CUDA estandar puede hacer fallback a CPU con TQ2_0."
                },
                "reason": "Cuantizacion ternaria TQ2_0: Vulkan ejecuta nativo en GPU.",
            },
            "TQ1_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "warn_backends": {
                    "cuda": "CUDA estandar puede caer a CPU con TQ1_0."
                },
                "reason": "Cuantizacion ternaria TQ1_0: se prioriza Vulkan o fork parcheado.",
            },
            "default": {
                "preferred_order": ["cuda", "cuda-custom", "rocm", "vulkan", "cpu"],
                "warn_backends": {},
                "reason": "Cuantizacion estandar: maxima velocidad con GPU nativa.",
            },
        },
        "file_type_map": {"15": "Q4_K_M", "36": "TQ1_0", "37": "TQ2_0"},
        "kv_bytes_per_elem": {
            "f32": 4.0,
            "f16": 2.0,
            "bf16": 2.0,
            "f8_e4m3": 1.0,
            "q8_0": 1.0625,
            "q4_0": 0.5625,
        },
        "sampling_presets": {
            "loyal": {"label": "Recomendado Loyal 6GB", "temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
            "chat": {"label": "Chat equilibrado", "temp": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05},
            "coding": {"label": "Codigo y precision", "temp": 0.2, "top_p": 0.9, "top_k": 20, "min_p": 0.05},
            "creative": {"label": "Creativo", "temp": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.02},
        },
    }
    if not COMPAT_PATH.exists():
        return default_compat
    try:
        data = json.loads(COMPAT_PATH.read_text(encoding="utf-8"))
        for k, v in default_compat.items():
            data.setdefault(k, v)
        return data
    except Exception as exc:
        print(c_yellow(f"[!] Aviso: no se pudo leer {COMPAT_PATH.name} ({exc}); usando reglas por defecto."))
        return default_compat


# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------


@dataclass
class BackendInfo:
    name: str  # "cuda-custom", "cuda", "rocm", "vulkan", "cpu"
    label: str
    bin_dir: str
    cli_path: Optional[str] = None
    server_path: Optional[str] = None
    bench_path: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class DeviceInfo:
    backend: str
    device_id: str  # e.g., "CUDA0", "Vulkan0"
    name: str
    total_mib: int = 0
    free_mib: int = 0
    uma: bool = False
    rebar: bool = False
    fp16: bool = True
    bf16: bool = False
    fp8: bool = False
    int_dot: bool = False
    matrix_cores: str = "none"
    compute_cap: str = ""
    vendor: str = ""
    score: float = 0.0

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024.0

    @property
    def free_gib(self) -> float:
        return self.free_mib / 1024.0

    @property
    def is_modern_gpu(self) -> bool:
        if self.backend in ("cuda", "cuda-custom", "rocm"):
            return True
        return (not self.uma) and (self.fp16 or self.matrix_cores not in ("", "none"))

    def short_caps(self) -> str:
        caps = []
        if self.compute_cap:
            caps.append(f"CC {self.compute_cap}")
        if self.matrix_cores and self.matrix_cores != "none":
            caps.append(self.matrix_cores)
        elif self.backend == "vulkan":
            caps.append("FP16" if self.fp16 else "sin FP16")
        if self.uma:
            caps.append("iGPU/UMA")
        return ", ".join(caps)


@dataclass
class StorageInfo:
    path: str
    filesystem: str = "Desconocido"
    is_removable_or_exfat: bool = False
    label: str = "Disco local"


@dataclass
class SystemInfo:
    os_name: str
    os_arch: str
    hostname: str
    cpu_name: str
    physical_cores: int
    logical_threads: int
    ram_total_gib: float
    ram_free_gib: float
    storage: StorageInfo
    backends: Dict[str, BackendInfo] = field(default_factory=dict)
    devices: List[DeviceInfo] = field(default_factory=list)


@dataclass
class ModelInfo:
    path: str
    rel_path: str
    size_bytes: int
    size_gib: float
    arch: str = "desconocida"
    name: str = ""
    size_label: str = ""
    file_type: Optional[int] = None
    quant: str = "desconocido"
    block_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    head_count: int = 0
    head_count_kv: int = 0
    key_length: int = 0
    value_length: int = 0
    full_attention_interval: int = 1
    expert_count: int = 0
    is_hadamard: bool = False
    is_loyal: bool = False
    supports_thinking: bool = False
    embedded_sampling: Dict[str, Any] = field(default_factory=dict)
    mmproj_path: Optional[str] = None
    parse_error: str = ""

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def short_desc(self) -> str:
        parts = []
        if self.size_label:
            parts.append(self.size_label)
        if self.quant and self.quant != "desconocido":
            parts.append(self.quant)
        if self.is_moe:
            parts.append(f"MoE({self.expert_count}E)")
        if self.arch and self.arch != "desconocida" and not parts:
            parts.append(self.arch)
        return " ".join(parts) if parts else self.arch


@dataclass
class LaunchPlan:
    model: ModelInfo
    backend: str
    device_id: Optional[str]  # None = CPU or auto multi-GPU
    multi_gpu_devices: List[str] = field(default_factory=list)
    mode: str = "browser"  # "browser" | "cli"
    ngl: str = "all"  # "all" | "auto" | "0" | "<N>"
    use_fit: bool = True
    fit_target_mib: int = 1024
    ctx: int = 8192
    kv_type: str = "f16"
    flash_attn: str = "on"  # "on" | "auto" | "off"
    batch_size: int = 2048
    ubatch_size: int = 512
    threads: int = 4
    threads_batch: int = 4
    load_mode: str = "auto"  # "none" | "auto" | "mmap" | "dio" | "mlock"
    reasoning: str = "auto"  # "off" | "budget" | "on" | "auto"
    reasoning_budget: int = -1
    sampling: Dict[str, Any] = field(default_factory=dict)
    spec_type: str = "none"
    port: int = 8080
    open_browser: bool = True
    fit_badge: str = ""
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    est_vram_gib: float = 0.0
    measured_tg: Optional[float] = None
    measured_pp: Optional[float] = None
    measured_date: str = ""


# ---------------------------------------------------------------------------
# Descubrimiento de binarios (Windows y Linux con cache .stamp)
# ---------------------------------------------------------------------------


def _dir_free_gib(path: Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / (1024 ** 3)
    except Exception:
        return 0.0


def _ensure_executable(path: Optional[Path]) -> None:
    if path and path.exists() and not IS_WINDOWS:
        try:
            mode = path.stat().st_mode
            path.chmod(mode | 0o111)
        except Exception:
            pass


def _find_exec_in_tree(root: Path, name: str) -> Optional[Path]:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


def _prepare_linux_tarball(backend_name: str, src_dir: Path) -> Optional[Path]:
    tarballs = sorted(list(src_dir.glob("*.tar.gz")) + list(src_dir.glob("*.tgz")))
    if not tarballs:
        # Quizas ya vienen binarios sin comprimir
        cli = _find_exec_in_tree(src_dir, "llama-cli")
        return cli.parent if cli else None

    stamp_parts = []
    total_bytes = 0
    for tp in tarballs:
        st = tp.stat()
        stamp_parts.append(f"{tp.name}|{st.st_size}|{int(st.st_mtime)}")
        total_bytes += st.st_size
    stamp = ";".join(stamp_parts)
    extract_root = TMP_LINUX_ROOT / backend_name
    stamp_file = extract_root / ".stamp"

    if extract_root.is_dir() and stamp_file.is_file():
        try:
            if stamp_file.read_text(encoding="utf-8").strip() == stamp:
                cli = _find_exec_in_tree(extract_root, "llama-cli")
                if cli:
                    return cli.parent
        except Exception:
            pass

    # Comprobar espacio libre en /tmp (aprox. 3.5x el tamaño comprimido o min 256 MB)
    needed_gib = max(0.25, (total_bytes / (1024 ** 3)) * 3.5)
    free_gib = _dir_free_gib(TMP_LINUX_ROOT.parent)
    if free_gib > 0 and free_gib < needed_gib:
        print(c_red(f"[!] Poco espacio en /tmp ({free_gib:.2f} GB libres; se necesitan ~{needed_gib:.2f} GB)."))
        return None

    print(c_cyan(f"Descomprimiendo binarios [{backend_name}] ({len(tarballs)} archivo/s) en {extract_root}..."))
    try:
        if extract_root.exists():
            shutil.rmtree(extract_root)
        extract_root.mkdir(parents=True, exist_ok=True)
        base_resolved = extract_root.resolve()
        for tp in tarballs:
            with tarfile.open(tp, "r:*") as tf:
                for member in tf.getmembers():
                    mpath = Path(member.name)
                    if mpath.is_absolute() or ".." in mpath.parts:
                        raise ValueError(f"Ruta insegura en archivo comprimido: {member.name}")
                    target = (extract_root / member.name).resolve()
                    try:
                        target.relative_to(base_resolved)
                    except ValueError:
                        raise ValueError(f"Ruta insegura en archivo comprimido: {member.name}")
                tf.extractall(extract_root)
        cli = _find_exec_in_tree(extract_root, "llama-cli")
        if not cli:
            print(c_red(f"[!] No se encontro llama-cli dentro de los archivos de {src_dir.name}."))
            return None
        bdir = cli.parent
        for exe_name in ("llama-cli", "llama-server", "llama-bench", "llama-fit-params"):
            _ensure_executable(bdir / exe_name)
        stamp_file.write_text(stamp, encoding="utf-8")
        return bdir
    except Exception as exc:
        print(c_red(f"[!] Error al descomprimir binarios de {backend_name}: {exc}"))
        return None


def discover_backends() -> Dict[str, BackendInfo]:
    backends: Dict[str, BackendInfo] = {}
    if IS_WINDOWS:
        candidates = [
            ("cuda-custom", "NVIDIA CUDA (custom)", BIN_DIR / "win-cuda-custom"),
            ("cuda", "NVIDIA CUDA", BIN_DIR / "win-cuda"),
            ("rocm", "AMD ROCm", BIN_DIR / "win-rocm"),
            ("vulkan", "Vulkan", BIN_DIR / "win"),
        ]
        for bname, label, bdir in candidates:
            if not bdir.is_dir():
                continue
            cli = bdir / "llama-cli.exe"
            srv = bdir / "llama-server.exe"
            bch = bdir / "llama-bench.exe"
            if cli.is_file() or srv.is_file():
                backends[bname] = BackendInfo(
                    name=bname,
                    label=label,
                    bin_dir=str(bdir),
                    cli_path=str(cli) if cli.is_file() else None,
                    server_path=str(srv) if srv.is_file() else None,
                    bench_path=str(bch) if bch.is_file() else None,
                    env={},
                )
    else:
        candidates = [
            ("cuda-custom", "NVIDIA CUDA (custom)", BIN_DIR / "linux-cuda-custom"),
            ("cuda", "NVIDIA CUDA", BIN_DIR / "linux-cuda"),
            ("rocm", "AMD ROCm", BIN_DIR / "linux-rocm"),
            ("vulkan", "Vulkan", BIN_DIR / "linux"),
        ]
        for bname, label, src_dir in candidates:
            if not src_dir.is_dir():
                continue
            bdir = _prepare_linux_tarball(bname, src_dir)
            if not bdir:
                continue
            cli = bdir / "llama-cli"
            srv = bdir / "llama-server"
            bch = bdir / "llama-bench"
            if cli.is_file() or srv.is_file():
                ld_prev = os.environ.get("LD_LIBRARY_PATH", "")
                ld_val = f"{bdir}:{ld_prev}" if ld_prev else str(bdir)
                backends[bname] = BackendInfo(
                    name=bname,
                    label=label,
                    bin_dir=str(bdir),
                    cli_path=str(cli) if cli.is_file() else None,
                    server_path=str(srv) if srv.is_file() else None,
                    bench_path=str(bch) if bch.is_file() else None,
                    env={"LD_LIBRARY_PATH": ld_val},
                )
    return backends


# ---------------------------------------------------------------------------
# Deteccion de hardware (CPU fisica/logica, RAM libre, disco, GPUs reales)
# ---------------------------------------------------------------------------


def _run_capture(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 15) -> str:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    try:
        proc = subprocess.run(
            cmd,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.stdout or ""
    except Exception:
        return ""


def _detect_cpu_ram() -> Tuple[str, int, int, float, float]:
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2) if logical >= 4 else logical
    cpu_name = platform.processor() or "Desconocido"
    ram_total = 0.0
    ram_free = 0.0

    if IS_WINDOWS:
        # RAM rapida y exacta via Win32 GlobalMemoryStatusEx (sin lanzar subproceso)
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                ram_total = stat.ullTotalPhys / (1024 ** 3)
                ram_free = stat.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass

        # CPU nombre y nucleos fisicos via PowerShell CIM (1 sola llamada)
        ps_out = _run_capture(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$c=(Get-CimInstance Win32_Processor | Select-Object -First 1); "
                "if($c){Write-Output ($c.Name.Trim()+'|'+$c.NumberOfCores+'|'+$c.NumberOfLogicalProcessors)}",
            ],
            timeout=10,
        )
        for line in ps_out.splitlines():
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 3:
                    cpu_name = parts[0] or cpu_name
                    try:
                        physical = max(1, int(parts[1]))
                        logical = max(1, int(parts[2]))
                    except ValueError:
                        pass
                break
    else:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            phys_pairs = set()
            phys_id = ""
            core_id = ""
            for line in cpuinfo.splitlines():
                if ":" not in line:
                    continue
                k, v = [x.strip() for x in line.split(":", 1)]
                if k == "model name" and cpu_name in ("", "Desconocido", "x86_64", "aarch64"):
                    cpu_name = v
                elif k == "physical id":
                    phys_id = v
                elif k == "core id":
                    core_id = v
                    if phys_id != "":
                        phys_pairs.add((phys_id, core_id))
            if phys_pairs:
                physical = len(phys_pairs)
        except Exception:
            pass
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            vals: Dict[str, int] = {}
            for line in meminfo.splitlines():
                m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
                if m:
                    vals[m.group(1)] = int(m.group(2))
            if "MemTotal" in vals:
                ram_total = vals["MemTotal"] / 1048576.0
            if "MemAvailable" in vals:
                ram_free = vals["MemAvailable"] / 1048576.0
            elif "MemFree" in vals:
                ram_free = vals["MemFree"] / 1048576.0
        except Exception:
            pass

    return cpu_name, physical, logical, round(ram_total, 1), round(ram_free, 1)


def _detect_storage(target_path: Path) -> StorageInfo:
    info = StorageInfo(path=str(target_path))
    if IS_WINDOWS:
        try:
            drive = target_path.drive
            if drive and len(drive) == 2 and drive[1] == ":":
                root = drive + "\\"
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                drive_type = kernel32.GetDriveTypeW(root)  # 2 = REMOVABLE, 3 = FIXED, 4 = REMOTE
                fs_buf = ctypes.create_unicode_buffer(64)
                vol_buf = ctypes.create_unicode_buffer(256)
                kernel32.GetVolumeInformationW(
                    root, vol_buf, len(vol_buf), None, None, None, fs_buf, len(fs_buf)
                )
                fs_name = fs_buf.value.strip() or "Desconocido"
                info.filesystem = fs_name
                is_rem = (drive_type == 2) or (fs_name.upper() in ("EXFAT", "FAT32", "FAT"))
                info.is_removable_or_exfat = is_rem
                if drive_type == 2:
                    info.label = f"USB/Extraible ({fs_name})"
                elif fs_name.upper() in ("EXFAT", "FAT32", "FAT"):
                    info.label = f"Portatil/exFAT ({fs_name})"
                else:
                    info.label = f"Disco local ({fs_name})"
        except Exception:
            pass
    else:
        try:
            out = _run_capture(["df", "-T", str(target_path)], timeout=5)
            lines = out.strip().splitlines()
            if len(lines) >= 2:
                cols = lines[-1].split()
                if len(cols) >= 2:
                    dev_path = cols[0]
                    fs_name = cols[1]
                    info.filesystem = fs_name
                    is_rem = fs_name.lower() in ("exfat", "vfat", "msdos", "fat32", "fuseblk")
                    if dev_path.startswith("/dev/"):
                        base = re.sub(r"p?\d+$", "", os.path.basename(dev_path))
                        rem_file = Path(f"/sys/block/{base}/removable")
                        if rem_file.is_file():
                            if rem_file.read_text().strip() == "1":
                                is_rem = True
                    info.is_removable_or_exfat = is_rem
                    info.label = f"USB/Portatil ({fs_name})" if is_rem else f"Disco local ({fs_name})"
        except Exception:
            pass
    return info


def _score_device(dev: DeviceInfo) -> float:
    free_g = dev.free_gib
    if dev.backend in ("cuda", "cuda-custom"):
        cc_val = 0.0
        try:
            cc_val = float(dev.compute_cap) if dev.compute_cap else 7.0
        except ValueError:
            cc_val = 7.0
        return 1000.0 + cc_val * 40.0 + free_g * 10.0
    if dev.backend == "rocm":
        return 850.0 + free_g * 10.0
    # Vulkan
    if dev.uma:
        return 120.0 + (20.0 if dev.fp16 else 0.0) + free_g * 3.0
    if dev.matrix_cores and dev.matrix_cores != "none":
        return 800.0 + free_g * 10.0
    if dev.fp16:
        return 600.0 + free_g * 10.0
    # dGPU antigua sin FP16 ni matrix cores
    return 150.0 + free_g * 5.0


def _detect_devices_for_backend(backend: BackendInfo) -> List[DeviceInfo]:
    probe_exe = backend.bench_path or backend.cli_path
    if not probe_exe:
        return []
    out = _run_capture([probe_exe, "--list-devices"], env=backend.env, timeout=20)
    if not out:
        return []

    # Parsear metadatos detallados de Vulkan y CUDA
    vk_caps: Dict[int, Dict[str, Any]] = {}
    cuda_caps: Dict[int, Dict[str, Any]] = {}
    for line in out.splitlines():
        m_vk = re.search(
            r"ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\(([^)]+)\)\s*\|\s*uma:\s*(\d+)\s*\|\s*rebar:\s*(\d+)"
            r"\s*\|\s*fp16:\s*(\d+)\s*\|\s*bf16:\s*(\d+)\s*\|\s*fp8:\s*(\d+).*?"
            r"int dot:\s*(\d+)\s*\|\s*matrix cores:\s*([^\r\n|]+)",
            line,
        )
        if m_vk:
            idx = int(m_vk.group(1))
            vk_caps[idx] = {
                "vendor": m_vk.group(3).strip(),
                "uma": m_vk.group(4) == "1",
                "rebar": m_vk.group(5) == "1",
                "fp16": m_vk.group(6) == "1",
                "bf16": m_vk.group(7) == "1",
                "fp8": m_vk.group(8) == "1",
                "int_dot": m_vk.group(9) == "1",
                "matrix_cores": m_vk.group(10).strip(),
            }
            continue
        m_cu = re.search(
            r"Device\s+(\d+):\s*(.+?),\s*compute capability\s*([0-9.]+)",
            line,
        )
        if m_cu:
            cuda_caps[int(m_cu.group(1))] = {"compute_cap": m_cu.group(3).strip()}

    # Parsear seccion "Available devices:"
    devices: List[DeviceInfo] = []
    seen_ids = set()
    in_section = False
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.startswith("Available devices:"):
            in_section = True
            continue
        if not in_section:
            continue
        m_dev = re.match(
            r"^([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB\s*free\)\s*$",
            stripped,
        )
        if not m_dev:
            continue
        dev_id, dev_name, total_s, free_s = m_dev.groups()
        if dev_id in seen_ids:
            continue
        low_name = dev_name.lower()
        if any(sw in low_name for sw in ("llvmpipe", "lavapipe", "swiftshader", "softpipe")):
            continue
        seen_ids.add(dev_id)

        dev = DeviceInfo(
            backend=backend.name,
            device_id=dev_id,
            name=dev_name.strip(),
            total_mib=int(total_s),
            free_mib=int(free_s),
        )
        idx_m = re.search(r"(\d+)$", dev_id)
        idx = int(idx_m.group(1)) if idx_m else 0
        if dev_id.lower().startswith("vulkan") and idx in vk_caps:
            caps = vk_caps[idx]
            dev.vendor = caps["vendor"]
            dev.uma = caps["uma"]
            dev.rebar = caps["rebar"]
            dev.fp16 = caps["fp16"]
            dev.bf16 = caps["bf16"]
            dev.fp8 = caps["fp8"]
            dev.int_dot = caps["int_dot"]
            dev.matrix_cores = caps["matrix_cores"]
        elif dev_id.lower().startswith("cuda") and idx in cuda_caps:
            dev.vendor = "NVIDIA"
            dev.compute_cap = cuda_caps[idx]["compute_cap"]
            dev.fp16 = True
        elif dev_id.lower().startswith("rocm"):
            dev.vendor = "AMD"
            dev.fp16 = True

        dev.score = _score_device(dev)
        devices.append(dev)

    return devices


def detect_system() -> SystemInfo:
    backends = discover_backends()
    cpu_name, phys_cores, log_threads, ram_total, ram_free = _detect_cpu_ram()
    storage = _detect_storage(MODELS_DIR if MODELS_DIR.exists() else BASE_DIR)
    all_devices: List[DeviceInfo] = []
    for b in backends.values():
        all_devices.extend(_detect_devices_for_backend(b))
    # Ordenar de mayor a menor puntuacion
    all_devices.sort(key=lambda d: d.score, reverse=True)
    return SystemInfo(
        os_name=f"{platform.system()} {platform.release()}",
        os_arch=platform.machine(),
        hostname=socket.gethostname(),
        cpu_name=cpu_name,
        physical_cores=phys_cores,
        logical_threads=log_threads,
        ram_total_gib=ram_total,
        ram_free_gib=ram_free,
        storage=storage,
        backends=backends,
        devices=all_devices,
    )


def compute_machine_id(sys_info: SystemInfo) -> str:
    dev_sig = sorted(f"{d.backend}:{d.name}:{d.total_mib}" for d in sys_info.devices)
    raw = "|".join([platform.system(), sys_info.os_arch, sys_info.cpu_name, *dev_sig])
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Inspector binario ligero de cabeceras GGUF (v2/v3, sin cargar pesos)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FMTS = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_gguf_string(f, max_keep: int = 8192) -> Tuple[Optional[str], int]:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise EOFError("EOF leyendo longitud de cadena GGUF")
    n = struct.unpack("<Q", raw_len)[0]
    if n <= max_keep:
        return f.read(n).decode("utf-8", errors="replace"), n
    f.seek(n, os.SEEK_CUR)
    return None, n


def _read_gguf_value(f, vtype: int, keep_key: bool, is_template: bool = False) -> Any:
    fmt = _GGUF_SCALAR_FMTS.get(vtype)
    if fmt is not None:
        sz = struct.calcsize(fmt)
        raw = f.read(sz)
        if len(raw) < sz:
            raise EOFError("EOF leyendo escalar GGUF")
        return struct.unpack(fmt, raw)[0] if keep_key else None
    if vtype == 8:  # STRING
        limit = 65536 if is_template else 4096
        val, _ = _read_gguf_string(f, max_keep=limit if keep_key else 0)
        return val
    if vtype == 9:  # ARRAY
        hdr = f.read(12)
        if len(hdr) < 12:
            raise EOFError("EOF leyendo array GGUF")
        atype, count = struct.unpack("<IQ", hdr)
        afmt = _GGUF_SCALAR_FMTS.get(atype)
        if afmt is not None:
            f.seek(struct.calcsize(afmt) * count, os.SEEK_CUR)
        elif atype == 8:
            for _ in range(count):
                _read_gguf_string(f, max_keep=0)
        else:
            for _ in range(count):
                _read_gguf_value(f, atype, keep_key=False)
        return None
    raise ValueError(f"Tipo GGUF desconocido: {vtype}")


def _guess_quant_from_filename(name: str) -> str:
    low = name.lower()
    patterns = [
        ("tq2_0", "TQ2_0"),
        ("tq1_0", "TQ1_0"),
        ("mxfp4", "MXFP4"),
        ("iq4_xs", "IQ4_XS"),
        ("iq4_nl", "IQ4_NL"),
        ("iq3_xxs", "IQ3_XXS"),
        ("iq3_xs", "IQ3_XS"),
        ("iq3_s", "IQ3_S"),
        ("iq3_m", "IQ3_M"),
        ("iq2_xxs", "IQ2_XXS"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_s", "IQ2_S"),
        ("iq2_m", "IQ2_M"),
        ("iq1_s", "IQ1_S"),
        ("iq1_m", "IQ1_M"),
        ("q8_0", "Q8_0"),
        ("q6_k", "Q6_K"),
        ("q5_k_m", "Q5_K_M"),
        ("q5_k_s", "Q5_K_S"),
        ("q4_k_m", "Q4_K_M"),
        ("q4_k_s", "Q4_K_S"),
        ("q4_0", "Q4_0"),
        ("q3_k_l", "Q3_K_L"),
        ("q3_k_m", "Q3_K_M"),
        ("q3_k_s", "Q3_K_S"),
        ("q2_k_s", "Q2_K_S"),
        ("q2_k", "Q2_K"),
        ("bf16", "BF16"),
        ("f16", "F16"),
    ]
    for pat, label in patterns:
        if pat in low:
            return label
    return "desconocido"


def inspect_gguf(path: Path, rel_path: str, compat: Dict[str, Any]) -> ModelInfo:
    st = path.stat()
    info = ModelInfo(
        path=str(path),
        rel_path=rel_path,
        size_bytes=st.st_size,
        size_gib=round(st.st_size / (1024 ** 3), 2),
    )
    ft_map = compat.get("file_type_map", {})
    want_suffixes = (
        "block_count",
        "context_length",
        "embedding_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "full_attention_interval",
        "expert_count",
    )
    try:
        with path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                info.parse_error = "No es cabecera GGUF valida"
                info.quant = _guess_quant_from_filename(path.name)
                return info
            hdr = f.read(20)
            if len(hdr) < 20:
                info.parse_error = "Cabecera GGUF truncada"
                return info
            ver, _n_tensors, n_kv = struct.unpack("<IQQ", hdr)
            if ver not in (2, 3):
                info.parse_error = f"Version GGUF {ver} no soportada"
                return info

            for _ in range(n_kv):
                key, _ = _read_gguf_string(f, max_keep=256)
                if key is None:
                    raise ValueError("Clave GGUF demasiado larga")
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vt = struct.unpack("<I", vt_raw)[0]
                is_tpl = key == "tokenizer.chat_template"
                keep = (
                    key.startswith("general.")
                    or key.startswith("prism.hadamard")
                    or key.startswith("loyal.")
                    or is_tpl
                    or any(key.endswith(s) for s in want_suffixes)
                )
                val = _read_gguf_value(f, vt, keep_key=keep, is_template=is_tpl)
                if not keep or val is None:
                    continue

                if key == "general.architecture" and isinstance(val, str):
                    info.arch = val
                elif key == "general.name" and isinstance(val, str):
                    info.name = val
                elif key == "general.size_label" and isinstance(val, str):
                    info.size_label = val
                elif key == "general.file_type" and isinstance(val, int):
                    info.file_type = val
                elif key == "general.sampling.temp" and isinstance(val, (int, float)):
                    info.embedded_sampling["temp"] = round(float(val), 4)
                elif key == "general.sampling.top_p" and isinstance(val, (int, float)):
                    info.embedded_sampling["top_p"] = round(float(val), 4)
                elif key == "general.sampling.top_k" and isinstance(val, int):
                    info.embedded_sampling["top_k"] = val
                elif key == "general.sampling.min_p" and isinstance(val, (int, float)):
                    info.embedded_sampling["min_p"] = round(float(val), 4)
                elif key.startswith("prism.hadamard"):
                    info.is_hadamard = True
                elif key.startswith("loyal."):
                    info.is_loyal = True
                elif is_tpl and isinstance(val, str):
                    if "<think>" in val or "enable_thinking" in val:
                        info.supports_thinking = True
                elif key.endswith(".block_count") and isinstance(val, int):
                    info.block_count = val
                elif key.endswith(".context_length") and isinstance(val, int):
                    info.context_length = val
                elif key.endswith(".embedding_length") and isinstance(val, int):
                    info.embedding_length = val
                elif key.endswith(".attention.head_count") and isinstance(val, int):
                    info.head_count = val
                elif key.endswith(".attention.head_count_kv") and isinstance(val, int):
                    info.head_count_kv = val
                elif key.endswith(".attention.key_length") and isinstance(val, int):
                    info.key_length = val
                elif key.endswith(".attention.value_length") and isinstance(val, int):
                    info.value_length = val
                elif key.endswith(".full_attention_interval") and isinstance(val, int):
                    info.full_attention_interval = max(1, val)
                elif key.endswith(".expert_count") and isinstance(val, int):
                    info.expert_count = val
    except Exception as exc:
        info.parse_error = str(exc)

    if info.file_type is not None and str(info.file_type) in ft_map:
        info.quant = ft_map[str(info.file_type)]
    else:
        info.quant = _guess_quant_from_filename(path.name)

    if "loyal" in path.name.lower() or "loyal" in info.name.lower():
        info.is_loyal = True
    return info


def scan_models(compat: Dict[str, Any]) -> List[ModelInfo]:
    if not MODELS_DIR.is_dir():
        return []
    files = sorted(MODELS_DIR.rglob("*.gguf"), key=lambda p: p.name.lower())
    mmprojs: List[Path] = []
    model_files: List[Path] = []
    for p in files:
        if "mmproj" in p.name.lower():
            mmprojs.append(p)
        else:
            model_files.append(p)

    models: List[ModelInfo] = []
    for p in model_files:
        rel = str(p.relative_to(MODELS_DIR))
        mi = inspect_gguf(p, rel, compat)
        # Emparejar mmproj si vive en la misma carpeta y hay coincidencia simple
        same_dir_mm = [m for m in mmprojs if m.parent == p.parent]
        if len(same_dir_mm) == 1:
            mi.mmproj_path = str(same_dir_mm[0])
        models.append(mi)
    return models


# ---------------------------------------------------------------------------
# Perfiles y cache de benchmarks por equipo
# ---------------------------------------------------------------------------


def _profile_path(machine_id: str) -> Path:
    return PROFILES_DIR / f"{machine_id}.json"


def load_profile(machine_id: str) -> Dict[str, Any]:
    pp = _profile_path(machine_id)
    if not pp.is_file():
        return {"machine_id": machine_id, "benchmarks": {}}
    try:
        return json.loads(pp.read_text(encoding="utf-8"))
    except Exception:
        return {"machine_id": machine_id, "benchmarks": {}}


def save_profile(machine_id: str, data: Dict[str, Any]) -> bool:
    try:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        _profile_path(machine_id).write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return True
    except Exception as exc:
        print(c_yellow(f"[!] No se pudo guardar perfil ({exc}); continuando sin cache."))
        return False


def model_cache_key(model: ModelInfo) -> str:
    return f"{model.rel_path}|{model.size_bytes}"


# ---------------------------------------------------------------------------
# Estimacion de memoria y motor de recomendacion dinamica
# ---------------------------------------------------------------------------


def estimate_kv_gib(model: ModelInfo, ctx: int, kv_type: str, compat: Dict[str, Any]) -> float:
    kv_bytes = float(compat.get("kv_bytes_per_elem", {}).get(kv_type, 2.0))
    layers = model.block_count or 32
    interval = max(1, model.full_attention_interval or 1)
    # Modelos hibridos (ej. qwen35) solo mantienen KV completo en 1 de cada N capas
    attn_layers = max(1, layers // interval)
    head_count = model.head_count or 32
    head_kv = model.head_count_kv or head_count
    emb = model.embedding_length or 4096
    k_dim = model.key_length or (emb // head_count)
    v_dim = model.value_length or k_dim
    total_bytes = ctx * attn_layers * head_kv * (k_dim + v_dim) * kv_bytes
    # Pequeño margen para estados SSM/recurrentes en modelos hibridos
    ssm_extra = 0.25 if interval > 1 else 0.0
    return (total_bytes / (1024 ** 3)) + ssm_extra


def estimate_total_vram_gib(model: ModelInfo, ctx: int, kv_type: str, compat: Dict[str, Any]) -> float:
    kv_gib = estimate_kv_gib(model, ctx, kv_type, compat)
    compute_margin = 0.9 if model.size_gib >= 4.0 else 0.6
    return model.size_gib * 1.04 + kv_gib + compute_margin


def pick_best_device(sys_info: SystemInfo, backend_name: str) -> Optional[DeviceInfo]:
    cands = [d for d in sys_info.devices if d.backend == backend_name]
    if not cands:
        return None
    cands.sort(key=lambda d: d.score, reverse=True)
    return cands[0]


def get_rule_for_model(model: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    rules = compat.get("backend_rules", {})
    if model.quant in rules:
        return rules[model.quant]
    return rules.get("default", {"preferred_order": ["cuda", "vulkan", "cpu"], "warn_backends": {}, "reason": ""})


def get_default_sampling(model: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    if model.embedded_sampling:
        return dict(model.embedded_sampling)
    if model.is_loyal:
        p = compat.get("sampling_presets", {}).get("loyal", {})
        return {k: v for k, v in p.items() if k != "label"}
    return {}


def build_recommendation(
    sys_info: SystemInfo,
    model: ModelInfo,
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    mode: str = "browser",
    degraded_backends: Optional[Dict[str, str]] = None,
) -> LaunchPlan:
    degraded = degraded_backends or {}
    rule = get_rule_for_model(model, compat)
    preferred_order: List[str] = rule.get("preferred_order", ["cuda", "vulkan", "cpu"])
    warn_map: Dict[str, str] = rule.get("warn_backends", {})
    degraded_notes: List[str] = []

    chosen_backend = "cpu"
    chosen_dev: Optional[DeviceInfo] = None
    reason = rule.get("reason", "")
    measured_tg = None
    measured_pp = None
    measured_date = ""

    # 1) ¿Hay un ganador real guardado por Auto-Benchmark para este PC y modelo?
    mkey = model_cache_key(model)
    bm_entry = profile.get("benchmarks", {}).get(mkey)
    if bm_entry:
        bm_backend = bm_entry.get("backend")
        bm_dev_id = bm_entry.get("device_id")
        if bm_backend in degraded:
            degraded_notes.append(f"Se omitio {bm_backend.upper()}: {degraded[bm_backend]}")
        elif bm_backend == "cpu" and sys_info.backends:
            chosen_backend = "cpu"
            chosen_dev = None
            measured_tg = bm_entry.get("tg_ts")
            measured_pp = bm_entry.get("pp_ts")
            measured_date = bm_entry.get("date", "")
            reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s)."
        elif bm_backend in sys_info.backends:
            dev_match = next(
                (d for d in sys_info.devices if d.backend == bm_backend and d.device_id == bm_dev_id),
                None,
            )
            if dev_match is not None:
                chosen_backend = bm_backend
                chosen_dev = dev_match
                measured_tg = bm_entry.get("tg_ts")
                measured_pp = bm_entry.get("pp_ts")
                measured_date = bm_entry.get("date", "")
                reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s en {dev_match.device_id})."

    # 2) Si no hay benchmark guardado, elegir por regla compat + mejor GPU real
    if measured_tg is None:
        for bname in preferred_order:
            if bname == "cpu":
                chosen_backend = "cpu"
                chosen_dev = None
                reason = "Solo CPU (no se detecto GPU compatible)."
                break
            if bname in degraded:
                msg = f"Se omitio {bname.upper()}: {degraded[bname]}"
                if msg not in degraded_notes:
                    degraded_notes.append(msg)
                continue
            if bname in sys_info.backends:
                dev = pick_best_device(sys_info, bname)
                if dev is not None:
                    chosen_backend = bname
                    chosen_dev = dev
                    break

    # 3) Ajustar contexto, KV cache, ngl y flash-attn segun memoria REAL libre
    max_native = model.context_length if model.context_length > 0 else 8192
    warnings: List[str] = list(degraded_notes)
    if chosen_backend in warn_map:
        warnings.append(warn_map[chosen_backend])

    load_mode = "none" if sys_info.storage.is_removable_or_exfat else "auto"
    threads = sys_info.physical_cores
    threads_batch = max(sys_info.physical_cores, sys_info.logical_threads)

    ctx = 8192
    kv_type = "f16"
    ngl = "all"
    use_fit = True
    fit_badge = "[GPU - Rapido]"
    est_vram = 0.0

    if chosen_dev is not None:
        free_vram = chosen_dev.free_gib
        flash_attn = "on" if chosen_dev.is_modern_gpu else "auto"
        batch_size = 2048 if free_vram >= 6.0 and not chosen_dev.uma else 1024
        ubatch_size = 512 if free_vram >= 6.0 and not chosen_dev.uma else 256

        # Elegir mayor contexto comodo (4096 / 8192) sin salir de VRAM
        chosen_ctx = None
        for cand_ctx in (8192, 4096, 2048):
            if cand_ctx > max_native and max_native >= 2048:
                continue
            need = estimate_total_vram_gib(model, cand_ctx, "f16", compat)
            if need <= free_vram:
                chosen_ctx = cand_ctx
                kv_type = "f16"
                est_vram = need
                fit_badge = "[GPU - Rapido]"
                break
        if chosen_ctx is None:
            # Probar KV cache q8_0 para caber entero en GPU
            for cand_ctx in (8192, 4096, 2048):
                if cand_ctx > max_native and max_native >= 2048:
                    continue
                need = estimate_total_vram_gib(model, cand_ctx, "q8_0", compat)
                if need <= free_vram:
                    chosen_ctx = cand_ctx
                    kv_type = "q8_0"
                    flash_attn = "on"
                    est_vram = need
                    fit_badge = "[GPU + KV8]"
                    break
        if chosen_ctx is not None:
            ctx = chosen_ctx
            ngl = "all"
            use_fit = True
        elif model.size_gib <= (sys_info.ram_free_gib * 0.80):
            # Hibrido GPU + RAM usando --fit nativo de llama.cpp
            ctx = 4096 if sys_info.ram_free_gib >= 12 else 2048
            kv_type = "q8_0"
            flash_attn = "on" if chosen_dev.is_modern_gpu else "auto"
            ngl = "auto"
            use_fit = True
            est_vram = estimate_total_vram_gib(model, ctx, kv_type, compat)
            fit_badge = "[Hibrido GPU+RAM]"
            warnings.append(
                f"El modelo ({model.size_gib:.2f} GiB) excede la VRAM libre de {chosen_dev.device_id} ({free_vram:.1f} GiB); se usara modo hibrido automatico (--fit)."
            )
        else:
            ctx = 2048
            kv_type = "q8_0"
            ngl = "auto"
            use_fit = True
            est_vram = estimate_total_vram_gib(model, ctx, kv_type, compat)
            fit_badge = "[Justo de memoria]"
            warnings.append("Memoria muy justa; considera cerrar aplicaciones o usar un modelo mas pequeno.")
    else:
        flash_attn = "auto"
        batch_size = 1024
        ubatch_size = 256
        ngl = "0"
        use_fit = False
        if sys_info.ram_free_gib >= 16 and model.size_gib <= sys_info.ram_free_gib * 0.65:
            ctx = min(8192, max_native)
            fit_badge = "[RAM - CPU]"
        elif model.size_gib <= sys_info.ram_free_gib * 0.80:
            ctx = min(4096, max_native)
            fit_badge = "[RAM - CPU]"
        else:
            ctx = 2048
            fit_badge = "[Justo de memoria]"
            warnings.append("RAM libre limitada para ejecutar este modelo en CPU.")

    # Si hay otras GPUs en el mismo backend, mencionar aislamiento para evitar mezclar con GPUs mas lentas
    if chosen_dev is not None:
        same_b = [d for d in sys_info.devices if d.backend == chosen_backend]
        if len(same_b) > 1:
            reason += f" GPU fijada en {chosen_dev.device_id} (evita mezcla con GPUs mas lentas)."

    # Thinking por defecto: off para respuestas agiles en modelos con razonamiento
    reasoning = "off" if model.supports_thinking else "auto"

    return LaunchPlan(
        model=model,
        backend=chosen_backend,
        device_id=chosen_dev.device_id if chosen_dev else None,
        mode=mode,
        ngl=ngl,
        use_fit=use_fit,
        fit_target_mib=1024,
        ctx=ctx,
        kv_type=kv_type,
        flash_attn=flash_attn,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        threads=threads,
        threads_batch=threads_batch,
        load_mode=load_mode,
        reasoning=reasoning,
        reasoning_budget=-1,
        sampling=get_default_sampling(model, compat),
        port=8080,
        open_browser=True,
        fit_badge=fit_badge,
        reason=reason.strip(),
        warnings=warnings,
        est_vram_gib=round(est_vram, 2),
        measured_tg=measured_tg,
        measured_pp=measured_pp,
        measured_date=measured_date,
    )


# ---------------------------------------------------------------------------
# Construccion de comandos llama.cpp y manejo de puerto/navegador
# ---------------------------------------------------------------------------


def resolve_backend_for_plan(sys_info: SystemInfo, plan: LaunchPlan) -> Optional[BackendInfo]:
    if plan.backend == "cpu":
        # Preferir vulkan/cuda existente (cualquiera corre con -ngl 0)
        for bname in ("vulkan", "cuda", "rocm", "cuda-custom"):
            if bname in sys_info.backends:
                return sys_info.backends[bname]
        return next(iter(sys_info.backends.values()), None)
    return sys_info.backends.get(plan.backend)


def find_free_port(preferred: int = 8080, max_tries: int = 20) -> int:
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def build_command(sys_info: SystemInfo, plan: LaunchPlan) -> Tuple[Optional[List[str]], Optional[BackendInfo]]:
    binfo = resolve_backend_for_plan(sys_info, plan)
    if not binfo:
        return None, None
    exe = binfo.server_path if plan.mode == "browser" else binfo.cli_path
    if not exe:
        return None, binfo

    cmd = [exe, "-m", plan.model.path]

    if plan.backend == "cpu":
        cmd += ["-ngl", "0", "-dev", "none"]
    else:
        if plan.multi_gpu_devices:
            cmd += ["-dev", ",".join(plan.multi_gpu_devices), "-sm", "layer"]
        elif plan.device_id:
            cmd += ["-dev", plan.device_id]
        cmd += ["-ngl", str(plan.ngl)]
        if plan.use_fit and plan.ngl in ("auto", "all"):
            cmd += ["-fit", "on", "-fitt", str(plan.fit_target_mib)]

    cmd += [
        "-c", str(plan.ctx),
        "-b", str(plan.batch_size),
        "-ub", str(plan.ubatch_size),
        "-fa", plan.flash_attn,
        "-t", str(plan.threads),
        "-tb", str(plan.threads_batch),
        "-lm", plan.load_mode,
    ]

    if plan.kv_type and plan.kv_type != "f16":
        cmd += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]

    if plan.model.supports_thinking:
        if plan.reasoning == "off":
            cmd += ["--reasoning", "off"]
        elif plan.reasoning == "on":
            cmd += ["--reasoning", "on"]
        elif plan.reasoning == "budget":
            budget = plan.reasoning_budget if plan.reasoning_budget > 0 else 512
            cmd += ["--reasoning", "on", "--reasoning-budget", str(budget)]

    if plan.spec_type and plan.spec_type != "none":
        cmd += ["--spec-type", plan.spec_type]

    if plan.model.mmproj_path:
        cmd += ["-mm", plan.model.mmproj_path]

    # Sampling (aplicar solo valores presentes)
    s = plan.sampling or {}
    if "temp" in s:
        cmd += ["--temp", str(s["temp"])]
    if "top_p" in s:
        cmd += ["--top-p", str(s["top_p"])]
    if "top_k" in s:
        cmd += ["--top-k", str(s["top_k"])]
    if "min_p" in s:
        cmd += ["--min-p", str(s["min_p"])]

    if plan.mode == "browser":
        cmd += ["--host", "127.0.0.1", "--port", str(plan.port), "--jinja"]

    return cmd, binfo


def format_cmd_preview(cmd: List[str]) -> str:
    parts = []
    for tok in cmd:
        if " " in tok or "\t" in tok:
            parts.append(f'"{tok}"')
        else:
            parts.append(tok)
    return " ".join(parts)


def _open_browser_when_ready(port: int, stop_event: threading.Event) -> None:
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/health"
    deadline = time.time() + 180.0
    while not stop_event.is_set() and time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                    return
        except Exception:
            pass
        stop_event.wait(0.6)


# ---------------------------------------------------------------------------
# Auto-Benchmark con llama-bench (-o json)
# ---------------------------------------------------------------------------


def _run_single_bench(
    binfo: BackendInfo,
    model_path: str,
    device_id: Optional[str],
    ngl: int,
    fa: str,
    threads: int,
    load_mode: str,
    pp: int = 128,
    tg: int = 32,
) -> Optional[Tuple[float, float]]:
    if not binfo.bench_path:
        return None
    cmd = [
        binfo.bench_path,
        "-m", model_path,
        "-ngl", str(ngl),
        "-fa", fa,
        "-t", str(threads),
        "-lm", load_mode,
        "-p", str(pp),
        "-n", str(tg),
        "-r", "1",
        "-o", "json",
    ]
    if device_id is None:
        cmd += ["-dev", "none"]
    else:
        cmd += ["-dev", device_id]

    full_env = os.environ.copy()
    full_env.update(binfo.env)
    try:
        proc = subprocess.run(
            cmd,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(c_yellow("  -> Timeout (>120s), omitiendo."))
        return None
    except Exception as exc:
        print(c_yellow(f"  -> Error: {exc}"))
        return None

    if proc.returncode != 0:
        err_tail = (proc.stderr or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit {proc.returncode}"
        print(c_yellow(f"  -> Fallo ({msg[:120]})"))
        return None

    try:
        rows = json.loads(proc.stdout)
        pp_ts = 0.0
        tg_ts = 0.0
        for row in rows:
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                pp_ts = float(row.get("avg_ts", 0.0))
            elif row.get("n_gen", 0) > 0:
                tg_ts = float(row.get("avg_ts", 0.0))
        if tg_ts > 0 or pp_ts > 0:
            return round(pp_ts, 2), round(tg_ts, 2)
    except Exception:
        pass
    return None


def run_auto_benchmark(
    sys_info: SystemInfo,
    model: ModelInfo,
    machine_id: str,
    profile: Dict[str, Any],
    compat: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    print()
    print(c_cyan("=" * 62))
    print(c_cyan(f"  AUTO-BENCHMARK: {model.rel_path} ({model.short_desc})"))
    print(c_cyan("=" * 62))

    # Construir lista de candidatos (mejor GPU por backend + CPU control si no hay GPUs)
    candidates: List[Tuple[str, BackendInfo, Optional[DeviceInfo], int, str]] = []
    seen_backends = set()
    for dev in sys_info.devices:
        if dev.backend in seen_backends:
            continue
        binfo = sys_info.backends.get(dev.backend)
        if not binfo or not binfo.bench_path:
            continue
        seen_backends.add(dev.backend)
        fa = "on" if dev.is_modern_gpu else "auto"
        candidates.append((f"{binfo.label} [{dev.device_id}: {dev.name}]", binfo, dev, 99, fa))

    # Incluir CPU solo si no hay GPU o si el usuario quiere medirla (preguntar)
    any_bench = next((b for b in sys_info.backends.values() if b.bench_path), None)
    if not candidates and any_bench:
        candidates.append(("Solo CPU", any_bench, None, 0, "auto"))
    elif any_bench:
        inc_cpu = input("\n¿Incluir tambien prueba Solo CPU para comparar? (s/N): ").strip().lower()
        if inc_cpu in ("s", "si", "y", "yes"):
            candidates.append(("Solo CPU", any_bench, None, 0, "auto"))

    if not candidates:
        print(c_red("[!] No se encontro llama-bench en los binarios instalados."))
        return None

    load_mode = "none" if sys_info.storage.is_removable_or_exfat else "auto"
    results: List[Dict[str, Any]] = []
    warn_map = get_rule_for_model(model, compat).get("warn_backends", {})

    for label, binfo, dev, ngl, fa in candidates:
        note = " (puede ir lento)" if (dev and binfo.name in warn_map) else ""
        print(f"\nMidiendo {c_bold(label)}{note}...")
        res = _run_single_bench(
            binfo=binfo,
            model_path=model.path,
            device_id=dev.device_id if dev else None,
            ngl=ngl,
            fa=fa,
            threads=sys_info.physical_cores,
            load_mode=load_mode,
        )
        if res is None:
            continue
        pp_ts, tg_ts = res
        print(f"  -> Prompt (pp128): {c_green(f'{pp_ts:.2f} t/s')} | Generacion (tg32): {c_green(f'{tg_ts:.2f} t/s')}")
        results.append(
            {
                "label": label,
                "backend": "cpu" if dev is None else binfo.name,
                "device_id": dev.device_id if dev else None,
                "device_name": dev.name if dev else "CPU",
                "fa": fa,
                "pp_ts": pp_ts,
                "tg_ts": tg_ts,
                "date": time.strftime("%Y-%m-%d %H:%M"),
            }
        )

    if not results:
        print(c_red("\n[!] Ninguna prueba devolvio resultados validos."))
        return None

    results.sort(key=lambda r: (r["tg_ts"], r["pp_ts"]), reverse=True)
    print("\n" + c_cyan("--- RESULTADOS (ordenados por velocidad de generacion) ---"))
    print(f"{'#':<3} {'Motor / Dispositivo':<42} {'Prompt':>10} {'Generacion':>12}")
    print("-" * 71)
    for i, r in enumerate(results, 1):
        tag = " <-- MEJOR" if i == 1 else ""
        line = f"{i:<3} {r['label'][:42]:<42} {r['pp_ts']:>7.1f} t/s {r['tg_ts']:>8.1f} t/s{tag}"
        print(c_green(line) if i == 1 else line)

    winner = results[0]
    mkey = model_cache_key(model)
    profile.setdefault("machine_id", machine_id)
    profile.setdefault("hostname", sys_info.hostname)
    profile.setdefault("benchmarks", {})[mkey] = winner
    if save_profile(machine_id, profile):
        print(c_green(f"\n[OK] Ganador guardado en config/profiles/{machine_id}.json"))
    return winner


# ---------------------------------------------------------------------------
# Menus interactivos (1-Enter, Asistente rapido, Personalizado)
# ---------------------------------------------------------------------------


def print_header(sys_info: SystemInfo, preflight: Optional["PreflightReport"] = None) -> None:
    clear_screen()
    print(c_cyan("=" * 64))
    print(c_cyan(f"  AI-PORTABLE | ANALISIS DE EQUIPO ({sys_info.os_name})"))
    print(c_cyan("=" * 64))
    print(
        f"  CPU         : {sys_info.cpu_name} "
        f"({sys_info.physical_cores} nucleos / {sys_info.logical_threads} hilos)"
    )
    print(f"  RAM         : {sys_info.ram_free_gib:.1f} GB libres / {sys_info.ram_total_gib:.1f} GB totales")
    print(f"  Disco       : {sys_info.storage.label} -> {MODELS_DIR}")
    if sys_info.devices:
        for i, d in enumerate(sys_info.devices):
            caps = d.short_caps()
            cap_str = f" [{caps}]" if caps else ""
            marker = c_green("*") if i == 0 else " "
            print(
                f"  GPU {marker}       : {d.device_id} - {d.name} "
                f"({d.free_gib:.1f} / {d.total_gib:.1f} GiB libres){cap_str}"
            )
    else:
        print("  GPU         : Ninguna GPU compatible detectada (modo CPU)")
    b_list = ", ".join(b.label for b in sys_info.backends.values()) or "ninguno"
    print(f"  Motores     : {b_list}")
    if preflight is not None:
        print(c_dim("-" * 64))
        for ok, label, msg in preflight.summary_lines():
            tag = c_green("[OK]") if ok else c_yellow("[AVISO]")
            print(f"  {tag} {label:<12}: {msg}")
    print(c_cyan("=" * 64))


def choose_model(
    sys_info: SystemInfo,
    models: List[ModelInfo],
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    degraded_backends: Optional[Dict[str, str]] = None,
) -> ModelInfo:
    print("\n" + c_cyan("=== 1. ELIGE UN MODELO ==="))
    for i, m in enumerate(models):
        rec = build_recommendation(sys_info, m, compat, profile, degraded_backends=degraded_backends)
        badge = rec.fit_badge
        if "Rapido" in badge:
            badge_str = c_green(badge)
        elif "KV8" in badge or "Hibrido" in badge:
            badge_str = c_yellow(badge)
        else:
            badge_str = c_dim(badge)
        speed_info = f" [{rec.measured_tg:.1f} t/s medido]" if rec.measured_tg else ""
        desc = f"{m.short_desc}, " if m.short_desc else ""
        mm_tag = " +Vision" if m.mmproj_path else ""
        print(f"[{i}] {m.rel_path} ({desc}{m.size_gib:.2f} GiB{mm_tag}) {badge_str}{c_green(speed_info)}")

    raw = input("\nNumero del modelo (Enter = [0]): ").strip()
    if raw == "":
        return models[0]
    try:
        idx = int(raw)
        if 0 <= idx < len(models):
            return models[idx]
    except ValueError:
        pass
    print(c_red("Seleccion invalida."))
    sys.exit(1)


def run_assistant_wizard(plan: LaunchPlan, compat: Dict[str, Any]) -> None:
    print("\n" + c_cyan("--- Asistente rapido (ajusta velocidad, memoria y muestreo) ---"))
    print("1) ¿Para que lo vas a usar principalmente?")
    print("  [Enter] Chat rapido y fluido")
    print("  [1]     Programacion / codigo (preciso, menos creativo)")
    print("  [2]     Textos largos / analisis (contexto amplio con KV8)")
    print("  [3]     Creativo / redaccion")
    use_in = input("Elige opcion: ").strip()
    presets = compat.get("sampling_presets", {})

    if use_in == "1":
        p = presets.get("coding", {"temp": 0.2, "top_p": 0.9, "top_k": 20, "min_p": 0.05})
        plan.sampling = {k: v for k, v in p.items() if k != "label"}
        plan.spec_type = "ngram-cache"
    elif use_in == "2":
        target_ctx = 16384
        if plan.model.context_length and plan.model.context_length < target_ctx:
            target_ctx = plan.model.context_length
        plan.ctx = max(plan.ctx, target_ctx)
        plan.kv_type = "q8_0"
        plan.flash_attn = "on"
    elif use_in == "3":
        p = presets.get("creative", {"temp": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.02})
        plan.sampling = {k: v for k, v in p.items() if k != "label"}

    if plan.model.supports_thinking:
        print("\n2) Este modelo soporta razonamiento paso a paso (thinking):")
        print("  [Enter] Desactivado -> Respuestas mucho mas rapidas")
        print("  [1]     Equilibrado -> Hasta 512 tokens de razonamiento")
        print("  [2]     Activado    -> Razonamiento completo (mas lento)")
        th_in = input("Elige opcion: ").strip()
        if th_in == "1":
            plan.reasoning = "budget"
            plan.reasoning_budget = 512
        elif th_in == "2":
            plan.reasoning = "on"
        else:
            plan.reasoning = "off"

    print("\n3) ¿Donde quieres abrirlo?")
    print("  [Enter] Navegador (Web UI + API local)")
    print("  [1]     Terminal (chat ligero en consola)")
    m_in = input("Elige opcion: ").strip()
    plan.mode = "cli" if m_in == "1" else "browser"


def run_custom_menu(sys_info: SystemInfo, plan: LaunchPlan, compat: Dict[str, Any]) -> None:
    print("\n" + c_cyan("--- Configuracion avanzada manual ---"))

    # Modo
    print("\n[Modo] [1] Terminal  |  [2] Navegador + API (Enter = actual: " + plan.mode + ")")
    m_in = input("Elige modo: ").strip()
    if m_in == "1":
        plan.mode = "cli"
    elif m_in == "2":
        plan.mode = "browser"

    # Motor / GPU exacta
    print("\n[Motor y GPU]")
    options: List[Tuple[str, str, Optional[str], List[str]]] = []
    for d in sys_info.devices:
        warn = ""
        if d.backend in get_rule_for_model(plan.model, compat).get("warn_backends", {}):
            warn = " [AVISO: lento con este modelo]"
        options.append((f"{d.backend} | {d.device_id} ({d.name}, {d.free_gib:.1f} GiB libres){warn}", d.backend, d.device_id, []))
    # Opcion multi-GPU si hay >=2 GPUs Vulkan
    vk_devs = [d for d in sys_info.devices if d.backend == "vulkan"]
    if len(vk_devs) >= 2:
        ids = [d.device_id for d in vk_devs]
        names = " + ".join(d.device_id for d in vk_devs)
        options.append((f"Multi-GPU Vulkan ({names}) [AVISO: limitado por la GPU mas lenta]", "vulkan", None, ids))
    options.append(("Solo CPU (seguro pero mas lento)", "cpu", None, []))

    print(f"  [Enter] Mantener recomendado ({plan.backend}" + (f" / {plan.device_id}" if plan.device_id else "") + ")")
    for i, (lbl, *_rest) in enumerate(options, 1):
        print(f"  [{i}]     {lbl}")
    e_in = input("Elige motor: ").strip()
    if e_in.isdigit() and 1 <= int(e_in) <= len(options):
        _, b, dev_id, multi = options[int(e_in) - 1]
        plan.backend = b
        plan.device_id = dev_id
        plan.multi_gpu_devices = multi
        if b == "cpu":
            plan.ngl = "0"
            plan.flash_attn = "auto"
        else:
            plan.ngl = "all"

    # Capas GPU
    if plan.backend != "cpu":
        ngl_in = input(f"\n[Capas GPU -ngl] Enter={plan.ngl} (opciones: all, auto, 0..100): ").strip()
        if ngl_in:
            plan.ngl = ngl_in

    # Contexto
    print(f"\n[Contexto] Enter={plan.ctx} | [1] 2048  [2] 4096  [3] 8192  [4] 16384  [5] 32768  (o escribe numero)")
    c_map = {"1": 2048, "2": 4096, "3": 8192, "4": 16384, "5": 32768}
    c_in = input("Elige contexto: ").strip()
    if c_in in c_map:
        plan.ctx = c_map[c_in]
    elif c_in.isdigit() and int(c_in) >= 512:
        plan.ctx = int(c_in)

    # KV cache
    print(f"\n[Cache KV] Enter={plan.kv_type} | [1] f16 (calidad max)  [2] q8_0 (mitad VRAM)  [3] q4_0 (ahorro max)")
    kv_in = input("Elige KV: ").strip()
    if kv_in == "1":
        plan.kv_type = "f16"
    elif kv_in == "2":
        plan.kv_type = "q8_0"
        plan.flash_attn = "on"
    elif kv_in == "3":
        plan.kv_type = "q4_0"
        plan.flash_attn = "on"

    # Flash Attention
    fa_in = input(f"\n[Flash Attention] Enter={plan.flash_attn} (on / auto / off): ").strip().lower()
    if fa_in in ("on", "auto", "off"):
        plan.flash_attn = fa_in

    # Modo de carga (-lm)
    lm_in = input(f"\n[Modo carga -lm] Enter={plan.load_mode} (none=USB/exFAT, auto=SSD, mmap, dio, mlock): ").strip().lower()
    if lm_in in ("none", "auto", "mmap", "dio", "mlock", "mmap+mlock"):
        plan.load_mode = lm_in

    # Hilos CPU
    t_in = input(f"\n[Hilos CPU -t] Enter={plan.threads} (fisicos recomendados: {sys_info.physical_cores}): ").strip()
    if t_in.isdigit() and int(t_in) >= 1:
        plan.threads = int(t_in)

    # Thinking
    if plan.model.supports_thinking:
        print(f"\n[Razonamiento/Thinking] Enter={plan.reasoning} | [1] off  [2] equilibrado (512 tok)  [3] on")
        th_in = input("Elige thinking: ").strip()
        if th_in == "1":
            plan.reasoning = "off"
        elif th_in == "2":
            plan.reasoning = "budget"
            plan.reasoning_budget = 512
        elif th_in == "3":
            plan.reasoning = "on"

    # Speculative ngram-cache (sin modelo extra)
    sp_in = input(f"\n[Aceleracion ngram-cache para codigo/repeticion] (s/N, actual={plan.spec_type}): ").strip().lower()
    if sp_in in ("s", "si", "y", "yes"):
        plan.spec_type = "ngram-cache"
    elif sp_in == "n":
        plan.spec_type = "none"

    if plan.mode == "browser":
        p_in = input(f"\n[Puerto web] Enter={plan.port}: ").strip()
        if p_in.isdigit() and 1 <= int(p_in) <= 65535:
            plan.port = int(p_in)
        ob_in = input("[Abrir navegador automaticamente?] (S/n): ").strip().lower()
        plan.open_browser = ob_in not in ("n", "no")


def print_plan_summary(plan: LaunchPlan) -> None:
    dev_str = (
        ",".join(plan.multi_gpu_devices)
        if plan.multi_gpu_devices
        else (plan.device_id or "CPU")
    )
    print(f"  Motor/GPU   : {c_green(plan.backend.upper())} -> {dev_str} ({plan.fit_badge})")
    print(f"  Ajustes     : ctx={plan.ctx} | kv={plan.kv_type} | fa={plan.flash_attn} | lm={plan.load_mode} | -t {plan.threads}")
    if plan.model.supports_thinking:
        th_lbl = f"budget {plan.reasoning_budget}" if plan.reasoning == "budget" else plan.reasoning
        print(f"  Thinking    : {th_lbl}")
    if plan.reason:
        print(f"  Motivo      : {c_dim(plan.reason)}")
    for w in plan.warnings:
        print(f"  {c_yellow('[AVISO]')}     : {c_yellow(w)}")


def diagnose_failure(returncode: int, plan: LaunchPlan, sys_info: SystemInfo) -> Optional[str]:
    print(c_red(f"\n[!] El proceso termino con codigo de error {returncode}."))
    print(c_yellow("    Posibles causas y sugerencias:"))
    if plan.backend in ("cuda", "cuda-custom"):
        print("    - Falta driver NVIDIA compatible o fallo de VRAM.")
    elif plan.backend == "vulkan":
        print("    - Driver Vulkan ausente/antiguo o VRAM insuficiente en la GPU elegida.")
    print("    - Prueba reducir contexto (-c 2048/4096) o usar KV cache q8_0.")

    # Sugerir siguiente backend disponible seguro
    fallback_order = ["vulkan", "cpu"] if plan.backend != "vulkan" else ["cpu"]
    for fb in fallback_order:
        if fb == "cpu" or fb in sys_info.backends:
            return fb
    return None


def execute_plan(sys_info: SystemInfo, plan: LaunchPlan, dry_run: bool = False) -> int:
    if plan.mode == "browser":
        free_port = find_free_port(plan.port)
        if free_port != plan.port:
            print(c_yellow(f"[!] El puerto {plan.port} estaba ocupado; usando {free_port}."))
            plan.port = free_port

    cmd, binfo = build_command(sys_info, plan)
    if not cmd or not binfo:
        print(c_red(f"[!] No se encontro el ejecutable necesario para el motor '{plan.backend}' y modo '{plan.mode}'."))
        return 1

    print("\n" + c_cyan("=" * 64))
    print_plan_summary(plan)
    print(f"  Comando     : {c_dim(format_cmd_preview(cmd))}")
    if plan.mode == "browser":
        print(f"  Web / API   : {c_yellow(f'http://127.0.0.1:{plan.port}')}")
    print(c_cyan("=" * 64) + "\n")

    if dry_run:
        return 0

    full_env = os.environ.copy()
    full_env.update(binfo.env)

    stop_event = threading.Event()
    browser_thread: Optional[threading.Thread] = None
    if plan.mode == "browser" and plan.open_browser:
        browser_thread = threading.Thread(
            target=_open_browser_when_ready, args=(plan.port, stop_event), daemon=True
        )
        browser_thread.start()

    try:
        proc = subprocess.run(cmd, env=full_env, check=False)
        return proc.returncode
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
        return 0
    finally:
        stop_event.set()
        if browser_thread:
            browser_thread.join(timeout=0.5)


# ---------------------------------------------------------------------------
# Modo --inspect / --json (util para diagnostico sin prompts)
# ---------------------------------------------------------------------------


def print_inspect(
    sys_info: SystemInfo,
    models: List[ModelInfo],
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    as_json: bool,
    preflight: Optional["PreflightReport"] = None,
) -> None:
    degraded = preflight.degraded_backends if preflight else {}
    if as_json:
        payload = {
            "system": asdict(sys_info),
            "preflight": asdict(preflight) if preflight else None,
            "models": [],
        }
        for m in models:
            rec = build_recommendation(sys_info, m, compat, profile, mode="browser", degraded_backends=degraded)
            cmd, _ = build_command(sys_info, rec)
            payload["models"].append(
                {
                    "model": asdict(m),
                    "recommendation": {
                        "backend": rec.backend,
                        "device_id": rec.device_id,
                        "ctx": rec.ctx,
                        "kv_type": rec.kv_type,
                        "flash_attn": rec.flash_attn,
                        "load_mode": rec.load_mode,
                        "reasoning": rec.reasoning,
                        "threads": rec.threads,
                        "threads_batch": rec.threads_batch,
                        "fit_badge": rec.fit_badge,
                        "est_vram_gib": rec.est_vram_gib,
                        "reason": rec.reason,
                        "warnings": rec.warnings,
                        "command": cmd,
                    },
                }
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    print_header(sys_info, preflight=preflight)
    print("\n" + c_cyan("=== MODELOS Y RECOMENDACION AUTOMATICA ==="))
    for i, m in enumerate(models):
        rec = build_recommendation(sys_info, m, compat, profile, mode="browser", degraded_backends=degraded)
        cmd, _ = build_command(sys_info, rec)
        print(f"\n[{i}] {m.rel_path} ({m.short_desc}, {m.size_gib:.2f} GiB | arch={m.arch} | ctx_nativo={m.context_length} | thinking={m.supports_thinking} | hadamard={m.is_hadamard})")
        print_plan_summary(rec)
        if cmd:
            print(f"  Cmd browser : {c_dim(format_cmd_preview(cmd))}")


# ---------------------------------------------------------------------------
# Verificacion de Python, venv inteligente y requirements.txt
# ---------------------------------------------------------------------------

REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"


def _read_requirements() -> List[str]:
    if not REQUIREMENTS_PATH.is_file():
        return []
    reqs: List[str] = []
    for raw in REQUIREMENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        reqs.append(line)
    return reqs


def _venv_python(venv_dir: Path) -> Path:
    if IS_WINDOWS:
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _is_valid_venv(venv_dir: Path) -> bool:
    vpy = _venv_python(venv_dir)
    if not vpy.is_file():
        return False
    cur_mm = f"{sys.version_info[0]}.{sys.version_info[1]}"
    out = _run_capture([str(vpy), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"], timeout=10)
    return out.strip() == cur_mm


def _resolve_venv_dir() -> Tuple[Path, str]:
    """Elige una ruta de venv segura por SO y sistema de archivos."""
    manual_venv = BASE_DIR / ".venv"
    if _is_valid_venv(manual_venv):
        return manual_venv, "venv local existente (.venv)"

    storage = _detect_storage(BASE_DIR)
    if IS_WINDOWS:
        return BASE_DIR / ".venv-win", (
            "venv en directorio actual (.venv-win, --copies en exFAT/USB)"
            if storage.is_removable_or_exfat
            else "venv en directorio actual (.venv-win)"
        )
    # Linux: exFAT/FAT/noexec/9p impiden symlinks y permisos +x en un venv
    fs_low = storage.filesystem.lower()
    if storage.is_removable_or_exfat or fs_low in ("exfat", "vfat", "msdos", "fat32", "ntfs", "fuseblk", "9p"):
        cache_dir = Path.home() / ".cache" / "ai-portable" / "venv-linux"
        return cache_dir, f"cache local ({cache_dir}) porque {BASE_DIR} usa {storage.filesystem}"
    return BASE_DIR / ".venv-linux", "venv en directorio actual (.venv-linux)"


def _in_current_venv(venv_dir: Path) -> bool:
    if os.environ.get("AI_PORTABLE_IN_VENV") == "1":
        return True
    try:
        return Path(sys.prefix).resolve() == venv_dir.resolve()
    except Exception:
        return False


def ensure_venv_and_deps(force_venv: bool = False, check_only: bool = False) -> Optional[int]:
    """Verifica Python/venv/dependencias. Devuelve exit code si re-ejecuta o solo comprueba."""
    reqs = _read_requirements()
    py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    venv_dir, venv_reason = _resolve_venv_dir()
    already_in_venv = _in_current_venv(venv_dir)
    venv_valid = _is_valid_venv(venv_dir)

    if check_only:
        print(c_cyan("=" * 64))
        print(c_cyan("  VERIFICACION DE ENTORNO PYTHON / VENV"))
        print(c_cyan("=" * 64))
        print(f"  Python      : {py_ver} ({sys.executable})")
        print(f"  En venv     : {'Si (' + sys.prefix + ')' if sys.prefix != sys.base_prefix else 'No'}")
        print(f"  Paquetes    : {len(reqs)} en requirements.txt" + (f" -> {', '.join(reqs)}" if reqs else " (solo libreria estandar)"))
        print(f"  Ruta venv   : {venv_dir} [{'OK' if venv_valid else 'no creado'}] - {venv_reason}")
        print(c_cyan("=" * 64))
        if not reqs and not force_venv:
            print(c_green("[OK] No se requieren paquetes externos; arranque directo sin venv."))
        return 0

    # Sin paquetes externos: no crear un venv vacio innecesario en el USB
    if not reqs and not force_venv:
        if venv_valid:
            print(c_dim(f"[OK] Python {py_ver} | venv detectado ({venv_dir.name}) | 0 paquetes extra"))
        else:
            print(c_dim(f"[OK] Python {py_ver} (solo libreria estandar; sin venv necesario)"))
        return None

    # Hay dependencias en requirements.txt (o --force-venv): asegurar venv e instalar
    if not venv_valid:
        storage = _detect_storage(venv_dir.parent if venv_dir.parent.exists() else BASE_DIR)
        print(c_cyan(f"[*] Creando venv en {venv_dir} ({venv_reason})..."))
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd_venv = [sys.executable, "-m", "venv"]
        if storage.is_removable_or_exfat:
            cmd_venv.append("--copies")
        cmd_venv.append(str(venv_dir))
        res = subprocess.run(cmd_venv, check=False)
        if res.returncode != 0 and "--copies" not in cmd_venv:
            # Reintento con --copies si el sistema de archivos rechaza symlinks
            res = subprocess.run([sys.executable, "-m", "venv", "--copies", str(venv_dir)], check=False)
        if res.returncode != 0 or not _venv_python(venv_dir).is_file():
            print(c_red("[!] No se pudo crear el venv."))
            if not IS_WINDOWS:
                print(c_yellow("    En Debian/Ubuntu instala: sudo apt install python3-venv"))
            return 1

    vpy = _venv_python(venv_dir)
    stamp_file = venv_dir / ".req.sha256"
    expected_stamp = hashlib.sha256(
        f"{sys.version_info[0]}.{sys.version_info[1]}|".encode("utf-8") + "\n".join(reqs).encode("utf-8")
    ).hexdigest()
    current_stamp = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.is_file() else ""

    if reqs and current_stamp != expected_stamp:
        print(c_cyan(f"[*] Instalando {len(reqs)} paquete(s) de requirements.txt en el venv..."))
        pip_res = subprocess.run(
            [str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS_PATH)],
            check=False,
        )
        if pip_res.returncode != 0:
            print(c_red("[!] Fallo la instalacion de paquetes en el venv (revisa tu conexion o requirements.txt)."))
            return pip_res.returncode
        stamp_file.write_text(expected_stamp, encoding="utf-8")
        print(c_green("[OK] Paquetes instalados y verificados en el venv."))

    if not already_in_venv:
        env = os.environ.copy()
        env["AI_PORTABLE_IN_VENV"] = "1"
        sub = subprocess.run([str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False)
        return sub.returncode

    return None


# ---------------------------------------------------------------------------
# Descarga y organizacion portable de binarios llama.cpp (dentro de bin/)
# ---------------------------------------------------------------------------

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
TARGET_META = {
    "win": ("Windows Vulkan", BIN_DIR / "win", "zip"),
    "win-cuda": ("Windows NVIDIA CUDA", BIN_DIR / "win-cuda", "zip"),
    "linux": ("Linux Vulkan", BIN_DIR / "linux", "tar"),
    "linux-cuda": ("Linux NVIDIA CUDA", BIN_DIR / "linux-cuda", "tar"),
}


def _host_arch_tag() -> str:
    m = platform.machine().lower()
    if m in ("aarch64", "arm64"):
        return "arm64"
    return "x64"


def _has_nvidia_gpu_hint() -> bool:
    """Comprobacion rapida antes de que existan binarios de llama.cpp."""
    if shutil.which("nvidia-smi"):
        out = _run_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=5)
        if out.strip():
            return True
    return False


def _fetch_latest_llama_release() -> Tuple[str, List[Dict[str, Any]]]:
    req = urllib.request.Request(
        LLAMA_RELEASES_API,
        headers={"User-Agent": "Portable-AI-USB", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:
        assets = rel.get("assets", [])
        if any("bin-win-vulkan-x64.zip" in a.get("name", "") for a in assets):
            return str(rel.get("tag_name", "unknown")), assets
    raise RuntimeError("No se encontro una release de llama.cpp con binarios precompilados.")


def _pick_cuda_pair(
    assets: List[Dict[str, Any]],
    llama_pat: str,
    cudart_pat: str,
) -> List[Dict[str, Any]]:
    llama_matches: List[Tuple[str, Dict[str, Any]]] = []
    cudart_map: Dict[str, Dict[str, Any]] = {}
    for a in assets:
        name = a.get("name", "")
        ml = re.match(llama_pat, name)
        if ml:
            llama_matches.append((ml.group(1), a))
        mc = re.match(cudart_pat, name)
        if mc:
            cudart_map[mc.group(1)] = a
    if not llama_matches:
        return []
    # Preferir CUDA 12.x por compatibilidad amplia con drivers; si no, la mas alta disponible
    cuda12 = [item for item in llama_matches if item[0].startswith("12.")]
    chosen_pool = sorted(cuda12 if cuda12 else llama_matches, key=lambda x: tuple(int(p) for p in x[0].split(".")), reverse=True)
    for ver, la in chosen_pool:
        if ver in cudart_map:
            return [la, cudart_map[ver]]
    return [chosen_pool[0][1]]


def resolve_release_assets(assets: List[Dict[str, Any]], target: str) -> List[Dict[str, Any]]:
    arch = _host_arch_tag()
    if target == "win":
        return [a for a in assets if re.match(r"^llama-b\d+-bin-win-vulkan-x64\.zip$", a.get("name", ""))][:1]
    if target == "win-cuda":
        return _pick_cuda_pair(
            assets,
            r"^llama-b\d+-bin-win-cuda-(\d+\.\d+)-x64\.zip$",
            r"^cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$",
        )
    if target == "linux":
        return [a for a in assets if re.match(rf"^llama-b\d+-bin-ubuntu-vulkan-{arch}\.tar\.gz$", a.get("name", ""))][:1]
    if target == "linux-cuda":
        return _pick_cuda_pair(
            assets,
            rf"^llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$",
            rf"^cudart-llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$",
        )
    return []


def _download_file(
    url: str,
    dest: Path,
    expected_size: int = 0,
    expected_digest: Optional[str] = None,
    max_retries: int = 3,
) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    want_sha256 = None
    if expected_digest and expected_digest.lower().startswith("sha256:"):
        want_sha256 = expected_digest.split(":", 1)[1].strip().lower()

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        downloaded = 0
        last_print = 0.0
        hasher = hashlib.sha256()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Portable-AI-USB"})
            with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out_f:
                total = expected_size or int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_print >= 0.25 or (total and downloaded >= total):
                        mb = downloaded / 1048576.0
                        if total > 0:
                            tmb = total / 1048576.0
                            pct = (downloaded / total) * 100.0
                            sys.stdout.write(f"\r    Descargando {dest.name}: {mb:6.1f} / {tmb:6.1f} MB ({pct:5.1f}%)")
                        else:
                            sys.stdout.write(f"\r    Descargando {dest.name}: {mb:6.1f} MB")
                        sys.stdout.flush()
                        last_print = now
            print()
            if want_sha256:
                got_sha256 = hasher.hexdigest().lower()
                if got_sha256 != want_sha256:
                    raise RuntimeError(
                        f"SHA-256 invalido para {dest.name} (esperado {want_sha256[:12]}..., obtenido {got_sha256[:12]}...)"
                    )
                print(c_green(f"    [OK] Integridad SHA-256 verificada ({got_sha256[:12]}...)"))
            part.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            if part.exists():
                try:
                    part.unlink()
                except Exception:
                    pass
            if attempt < max_retries:
                print(c_yellow(f"\n    [!] Reintento {attempt}/{max_retries - 1} para {dest.name} tras error: {exc}"))
                time.sleep(1.5)
    assert last_err is not None
    raise last_err


def _extract_zip_flat(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        for info in infos:
            norm = info.filename.replace("\\", "/")
            p = Path(norm)
            if p.is_absolute() or ".." in p.parts or re.match(r"^[A-Za-z]:", norm):
                raise ValueError(f"Ruta insegura en ZIP: {info.filename}")
        # Si todo viene dentro de una sola carpeta raiz segura, aplanar
        top_dirs = {Path(i.filename.replace("\\", "/")).parts[0] for i in infos if len(Path(i.filename.replace("\\", "/")).parts) > 1}
        has_root_files = any(len(Path(i.filename.replace("\\", "/")).parts) == 1 for i in infos)
        strip_prefix = ""
        if len(top_dirs) == 1 and not has_root_files:
            sole = next(iter(top_dirs))
            if sole not in (".", ".."):
                strip_prefix = sole + "/"

        for info in infos:
            rel_name = info.filename.replace("\\", "/")
            if strip_prefix and rel_name.startswith(strip_prefix):
                rel_name = rel_name[len(strip_prefix):]
            if not rel_name:
                continue
            target = (dest_dir / rel_name).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                raise ValueError(f"Ruta insegura en ZIP: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _install_target(tag: str, target: str, assets: List[Dict[str, Any]]) -> bool:
    label, dest_dir, kind = TARGET_META[target]
    chosen = resolve_release_assets(assets, target)
    if not chosen:
        print(c_yellow(f"[!] No se encontraron paquetes para '{target}' en la release {tag}."))
        return False

    total_bytes = sum(int(a.get("size", 0)) for a in chosen)
    total_mb = total_bytes / 1048576.0
    dest_dir.mkdir(parents=True, exist_ok=True)

    needed_gib = (total_bytes / (1024 ** 3)) * (2.6 if kind == "zip" else 1.2)
    free_gib = _dir_free_gib(dest_dir)
    if free_gib > 0 and free_gib < needed_gib:
        print(c_red(f"[!] Poco espacio en {dest_dir} ({free_gib:.2f} GiB libres; se necesitan ~{needed_gib:.2f} GiB)."))
        return False

    print(c_cyan(f"\n[*] Preparando {label} ({tag}, {total_mb:.1f} MB) -> {dest_dir}"))

    if kind == "zip":
        stage_dir = dest_dir.parent / f".{dest_dir.name}.staging"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            for a in chosen:
                zpath = stage_dir / a["name"]
                _download_file(
                    a["browser_download_url"],
                    zpath,
                    int(a.get("size", 0)),
                    expected_digest=a.get("digest"),
                )
                print(f"    Extrayendo {a['name']}...")
                _extract_zip_flat(zpath, stage_dir)
                zpath.unlink()
            if not (stage_dir / "llama-cli.exe").is_file() and not (stage_dir / "llama-server.exe").is_file():
                raise RuntimeError("No se encontro llama-cli.exe tras extraer.")
            # Limpiar binarios viejos preservando .gitkeep
            for old in list(dest_dir.iterdir()):
                if old.name == ".gitkeep":
                    continue
                if old.is_dir():
                    shutil.rmtree(old)
                else:
                    old.unlink()
            for item in list(stage_dir.iterdir()):
                shutil.move(str(item), str(dest_dir / item.name))
            (dest_dir / ".version.json").write_text(
                json.dumps(
                    {"tag": tag, "assets": [a["name"] for a in chosen], "date": time.strftime("%Y-%m-%d %H:%M")},
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(c_green(f"[OK] {label} listo en {dest_dir}"))
            return True
        except Exception as exc:
            print(c_red(f"[!] Error instalando {label}: {exc}"))
            return False
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
    else:
        # Linux: mantener los .tar.gz dentro de bin/linux* (compatible con USB exFAT)
        downloaded_names = []
        try:
            for a in chosen:
                tpath = dest_dir / a["name"]
                _download_file(
                    a["browser_download_url"],
                    tpath,
                    int(a.get("size", 0)),
                    expected_digest=a.get("digest"),
                )
                downloaded_names.append(a["name"])
            # Eliminar tarballs antiguos solo tras completar la descarga nueva
            for old in list(dest_dir.iterdir()):
                if old.name == ".gitkeep" or old.name in downloaded_names or old.name == ".version.json":
                    continue
                if old.name.endswith((".tar.gz", ".tgz")):
                    old.unlink()
            (dest_dir / ".version.json").write_text(
                json.dumps(
                    {"tag": tag, "assets": downloaded_names, "date": time.strftime("%Y-%m-%d %H:%M")},
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(c_green(f"[OK] {label} guardado en {dest_dir} (se extrae en /tmp al arrancar)"))
            return True
        except Exception as exc:
            print(c_red(f"[!] Error instalando {label}: {exc}"))
            return False


def _choose_setup_targets_interactive() -> List[str]:
    has_nv = _has_nvidia_gpu_hint()
    if IS_WINDOWS:
        rec = ["win", "win-cuda"] if has_nv else ["win"]
        rec_lbl = "Windows Vulkan + CUDA" if has_nv else "Windows Vulkan (compatible GPU/CPU)"
    else:
        rec = ["linux", "linux-cuda"] if has_nv else ["linux"]
        rec_lbl = "Linux Vulkan + CUDA" if has_nv else "Linux Vulkan (compatible GPU/CPU)"

    print("\n" + c_cyan("=" * 64))
    print(c_cyan("  DESCARGA PORTABLE DE BINARIOS LLAMA.CPP (solo dentro de bin/)"))
    print(c_cyan("=" * 64))
    print("  No se instala nada en el sistema; todo queda organizado en bin/.")
    print()
    print(c_green(f"[Enter] Recomendado para este equipo -> {rec_lbl}"))
    print("[1]     Solo Vulkan (ligero, ~28-30 MB; AMD/Intel/NVIDIA/CPU)")
    print("[2]     Solo CUDA (NVIDIA, ~750-800 MB)")
    print("[3]     Pack USB Windows + Linux (win, win-cuda, linux)")
    print("[4]     Pack USB completo (win, win-cuda, linux, linux-cuda)")
    print("[5]     Elegir manualmente (ej: win,linux)")
    print("[0]     Cancelar")

    ch = input("\nElige opcion: ").strip()
    if ch == "":
        return rec
    if ch == "1":
        return ["win"] if IS_WINDOWS else ["linux"]
    if ch == "2":
        return ["win-cuda"] if IS_WINDOWS else ["linux-cuda"]
    if ch == "3":
        return ["win", "win-cuda", "linux"]
    if ch == "4":
        return ["win", "win-cuda", "linux", "linux-cuda"]
    if ch == "5":
        raw = input("Carpetas separadas por coma (win, win-cuda, linux, linux-cuda): ").strip().lower()
        return [t.strip() for t in raw.split(",") if t.strip() in TARGET_META]
    return []


def run_binary_setup(targets: Optional[List[str]] = None, dry_run: bool = False) -> int:
    if targets is None:
        targets = _choose_setup_targets_interactive()
    if not targets:
        print("Descarga cancelada.")
        return 1

    print(c_cyan("\n[*] Consultando ultima release oficial de ggml-org/llama.cpp..."))
    try:
        tag, assets = _fetch_latest_llama_release()
    except Exception as exc:
        print(c_red(f"[!] No se pudo consultar GitHub Releases ({exc}). Revisa tu conexion."))
        return 1

    print(c_green(f"[OK] Release detectada: {tag}"))
    if dry_run:
        for t in targets:
            label, dest_dir, _kind = TARGET_META[t]
            chosen = resolve_release_assets(assets, t)
            print(f"\n  [{t}] {label} -> {dest_dir}")
            for a in chosen:
                dig = a.get("digest")
                dig_lbl = " [sha256 OK]" if dig and str(dig).startswith("sha256:") else " [sin digest]"
                print(f"    - {a['name']} ({a.get('size', 0)/1048576:.1f} MB){dig_lbl}")
            if not chosen:
                print("    (sin paquetes coincidentes)")
        return 0

    ok_any = False
    state = load_runtime_state()
    state["update_check_failures"] = 0
    state["latest_known_tag"] = tag
    for t in targets:
        if t not in TARGET_META:
            print(c_yellow(f"[!] Objetivo desconocido: {t}"))
            continue
        if _install_target(tag, t, assets):
            ok_any = True
            b_map = {"win": "vulkan", "win-cuda": "cuda", "linux": "vulkan", "linux-cuda": "cuda"}
            bf = state.setdefault("backend_failures", {})
            bf[b_map[t]] = 0
    save_runtime_state(state)
    return 0 if ok_any else 1


# ---------------------------------------------------------------------------
# Verificaciones previas al arranque (librerias Linux, driver CUDA, updates)
# ---------------------------------------------------------------------------

RUNTIME_STATE_PATH = PROFILES_DIR / ".runtime_state.json"
MAX_CONSECUTIVE_FAILURES = 3


def load_runtime_state() -> Dict[str, Any]:
    default_state: Dict[str, Any] = {
        "update_check_failures": 0,
        "last_update_check": "",
        "latest_known_tag": "",
        "backend_failures": {},
    }
    if not RUNTIME_STATE_PATH.is_file():
        return default_state
    try:
        data = json.loads(RUNTIME_STATE_PATH.read_text(encoding="utf-8"))
        for k, v in default_state.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return default_state


def save_runtime_state(state: Dict[str, Any]) -> None:
    try:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        RUNTIME_STATE_PATH.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass


def record_backend_result(backend_name: str, succeeded: bool) -> int:
    state = load_runtime_state()
    bf = state.setdefault("backend_failures", {})
    if succeeded:
        bf[backend_name] = 0
    else:
        bf[backend_name] = int(bf.get(backend_name, 0)) + 1
    save_runtime_state(state)
    return int(bf[backend_name])


def _extract_build_num(text: str) -> int:
    m = re.search(r"\bb?(\d{4,6})\b", text or "")
    return int(m.group(1)) if m else 0


def _detect_installed_build(binfo: BackendInfo) -> int:
    # 1) .version.json escrito por --setup
    vjson = Path(binfo.bin_dir) / ".version.json"
    if not vjson.is_file() and not IS_WINDOWS:
        # En Linux .version.json vive en bin/linux* (no en /tmp)
        cand_map = {"cuda-custom": "linux-cuda-custom", "cuda": "linux-cuda", "rocm": "linux-rocm", "vulkan": "linux"}
        vjson = BIN_DIR / cand_map.get(binfo.name, "linux") / ".version.json"
    if vjson.is_file():
        try:
            tag = str(json.loads(vjson.read_text(encoding="utf-8")).get("tag", ""))
            num = _extract_build_num(tag)
            if num:
                return num
        except Exception:
            pass
    # 2) Nombre de tarball Linux si existe
    if not IS_WINDOWS:
        cand_map = {"cuda-custom": "linux-cuda-custom", "cuda": "linux-cuda", "rocm": "linux-rocm", "vulkan": "linux"}
        src_dir = BIN_DIR / cand_map.get(binfo.name, "linux")
        for tp in sorted(src_dir.glob("*.tar.*")):
            m = re.search(r"llama-b(\d+)-", tp.name)
            if m:
                return int(m.group(1))
    # 3) llama-cli --version (salida: "version: ... (build 13368, ...)")
    if binfo.cli_path:
        out = _run_capture([binfo.cli_path, "--version"], env=binfo.env, timeout=8)
        m = re.search(r"build\s+(\d+)", out)
        if m:
            return int(m.group(1))
    return 0


def _detect_cuda_binary_major(binfo: BackendInfo) -> int:
    src_dir = Path(binfo.bin_dir)
    if not IS_WINDOWS:
        cand_map = {"cuda-custom": "linux-cuda-custom", "cuda": "linux-cuda"}
        src_dir = BIN_DIR / cand_map.get(binfo.name, "linux-cuda")
    vjson = src_dir / ".version.json"
    if vjson.is_file():
        try:
            assets = json.loads(vjson.read_text(encoding="utf-8")).get("assets", [])
            for a in assets:
                m = re.search(r"cuda-(\d+)\.\d+", str(a))
                if m:
                    return int(m.group(1))
        except Exception:
            pass
    for pat_name in ("cudart64_*.dll", "libcudart.so.*", "*cuda-*.tar.*"):
        for f in src_dir.glob(pat_name):
            m = re.search(r"(?:cudart64_|libcudart\.so\.|cuda-)(\d+)", f.name)
            if m:
                return int(m.group(1))
    return 0


def _check_cuda_driver(sys_info: SystemInfo) -> Tuple[bool, str, str, int, str]:
    """Devuelve (ok, driver_ver, driver_cuda_ver, bin_cuda_major, warning)."""
    cuda_binfo = sys_info.backends.get("cuda") or sys_info.backends.get("cuda-custom")
    if not cuda_binfo:
        return True, "", "", 0, ""
    bin_major = _detect_cuda_binary_major(cuda_binfo)
    if not shutil.which("nvidia-smi"):
        if bin_major:
            return False, "", "", bin_major, "No se encontro nvidia-smi (driver NVIDIA ausente o no accesible)."
        return True, "", "", 0, ""

    out = _run_capture(["nvidia-smi"], timeout=6)
    m_drv = re.search(r"(?:Driver|KMD)\s+Version:\s*([0-9.]+)", out)
    m_cu = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", out)
    drv_ver = m_drv.group(1) if m_drv else "desconocido"
    if not m_cu:
        return True, drv_ver, "", bin_major, ""
    drv_major = int(m_cu.group(1))
    drv_minor = int(m_cu.group(2))
    drv_cuda = f"{drv_major}.{drv_minor}"
    if bin_major and drv_major < bin_major:
        return (
            False,
            drv_ver,
            drv_cuda,
            bin_major,
            f"Driver NVIDIA {drv_ver} soporta hasta CUDA {drv_cuda}, pero el binario CUDA requiere {bin_major}.x.",
        )
    return True, drv_ver, drv_cuda, bin_major, ""


def _linux_lib_install_hint(missing: List[str]) -> str:
    pkg_map = {
        "libgomp.so.1": ("libgomp1", "libgomp", "gcc-libs"),
        "libssl.so.3": ("libssl3", "openssl-libs", "openssl"),
        "libcrypto.so.3": ("libssl3", "openssl-libs", "openssl"),
        "libstdc++.so.6": ("libstdc++6", "libstdc++", "gcc-libs"),
        "libvulkan.so.1": ("libvulkan1", "vulkan-loader", "vulkan-icd-loader"),
    }
    if shutil.which("apt-get"):
        pkgs = sorted({pkg_map[m][0] for m in missing if m in pkg_map})
        return f"sudo apt-get update && sudo apt-get install -y {' '.join(pkgs)}" if pkgs else ""
    if shutil.which("dnf"):
        pkgs = sorted({pkg_map[m][1] for m in missing if m in pkg_map})
        return f"sudo dnf install -y {' '.join(pkgs)}" if pkgs else ""
    if shutil.which("pacman"):
        pkgs = sorted({pkg_map[m][2] for m in missing if m in pkg_map})
        return f"sudo pacman -S --noconfirm {' '.join(pkgs)}" if pkgs else ""
    return ""


def _check_linux_syslibs(sys_info: SystemInfo) -> Tuple[bool, List[str], List[str], str]:
    if IS_WINDOWS or not shutil.which("ldd"):
        return True, [], [], ""
    sample = next((b for b in sys_info.backends.values() if b.cli_path), None)
    if not sample or not sample.cli_path:
        return True, [], [], ""

    missing_req: List[str] = []
    out_cli = _run_capture(["ldd", sample.cli_path], env=sample.env, timeout=8)
    for line in out_cli.splitlines():
        if "=> not found" in line:
            lib = line.strip().split()[0]
            if lib not in missing_req:
                missing_req.append(lib)

    missing_opt: List[str] = []
    vk_binfo = sys_info.backends.get("vulkan")
    if vk_binfo:
        vk_so = Path(vk_binfo.bin_dir) / "libggml-vulkan.so"
        if vk_so.is_file():
            out_vk = _run_capture(["ldd", str(vk_so)], env=vk_binfo.env, timeout=8)
            for line in out_vk.splitlines():
                if "=> not found" in line:
                    lib = line.strip().split()[0]
                    if lib not in missing_req and lib not in missing_opt:
                        missing_opt.append(lib)

    hint = _linux_lib_install_hint(missing_req) if missing_req else ""
    return (len(missing_req) == 0), missing_req, missing_opt, hint


@dataclass
class PreflightReport:
    syslib_ok: bool = True
    missing_libs: List[str] = field(default_factory=list)
    optional_missing_libs: List[str] = field(default_factory=list)
    linux_install_hint: str = ""
    cuda_ok: bool = True
    cuda_driver_ver: str = ""
    cuda_driver_cuda: str = ""
    cuda_bin_major: int = 0
    cuda_warning: str = ""
    installed_builds: Dict[str, int] = field(default_factory=dict)
    latest_tag: str = ""
    latest_build: int = 0
    update_available: bool = False
    update_targets: List[str] = field(default_factory=list)
    update_status_msg: str = ""
    update_failed_skipped: bool = False
    update_failures: int = 0
    degraded_backends: Dict[str, str] = field(default_factory=dict)

    def summary_lines(self) -> List[Tuple[bool, str, str]]:
        lines: List[Tuple[bool, str, str]] = []
        if not IS_WINDOWS:
            if self.syslib_ok:
                opt_note = f" (opcional ausente: {', '.join(self.optional_missing_libs)})" if self.optional_missing_libs else ""
                lines.append((not bool(self.optional_missing_libs), "Libs Linux", f"OK{opt_note}"))
            else:
                lines.append((False, "Libs Linux", f"Faltan: {', '.join(self.missing_libs)}"))
        if self.cuda_driver_ver or self.cuda_warning:
            if self.cuda_ok:
                bin_txt = f" | binario CUDA {self.cuda_bin_major}.x" if self.cuda_bin_major else ""
                lines.append((True, "Driver CUDA", f"NVIDIA {self.cuda_driver_ver} (CUDA {self.cuda_driver_cuda}{bin_txt})"))
            else:
                lines.append((False, "Driver CUDA", self.cuda_warning))
        if self.update_status_msg:
            is_ok = (not self.update_available) and (not self.update_failed_skipped) and ("sin red" not in self.update_status_msg.lower())
            lines.append((is_ok, "llama.cpp", self.update_status_msg))
        for bname, why in self.degraded_backends.items():
            if bname == "cuda" and not self.cuda_ok:
                continue
            lines.append((False, f"Motor {bname}", why))
        return lines


def run_preflight_checks(
    sys_info: SystemInfo,
    skip_update_check: bool = False,
    force_check: bool = False,
) -> PreflightReport:
    rep = PreflightReport()
    state = load_runtime_state()
    if force_check:
        state["update_check_failures"] = 0
        state["backend_failures"] = {}
        save_runtime_state(state)

    # 1) Librerias del sistema en Linux
    rep.syslib_ok, rep.missing_libs, rep.optional_missing_libs, rep.linux_install_hint = _check_linux_syslibs(sys_info)

    # 2) Compatibilidad driver NVIDIA / CUDA
    rep.cuda_ok, rep.cuda_driver_ver, rep.cuda_driver_cuda, rep.cuda_bin_major, rep.cuda_warning = _check_cuda_driver(sys_info)
    if not rep.cuda_ok:
        rep.degraded_backends["cuda"] = rep.cuda_warning

    # 3) Backends con mas de/igual a 3 fallos seguidos en arranques previos
    for bname, count in state.get("backend_failures", {}).items():
        if int(count) >= MAX_CONSECUTIVE_FAILURES and bname in sys_info.backends and bname not in rep.degraded_backends:
            rep.degraded_backends[bname] = f"fallo {count} veces seguidas; se prioriza alternativa (usa [6] para resetear)."

    # 4) Version instalada y comprobacion rapida de actualizaciones en GitHub
    for bname, binfo in sys_info.backends.items():
        bnum = _detect_installed_build(binfo)
        if bnum:
            rep.installed_builds[bname] = bnum
    min_local = min(rep.installed_builds.values()) if rep.installed_builds else 0
    local_lbl = f"b{min_local}" if min_local else "desconocida"

    failures = int(state.get("update_check_failures", 0))
    rep.update_failures = failures
    if skip_update_check:
        rep.update_status_msg = f"{local_lbl} (comprobacion omitida)"
        return rep

    if failures >= MAX_CONSECUTIVE_FAILURES and not force_check:
        rep.update_failed_skipped = True
        rep.update_status_msg = (
            f"{local_lbl} | sin red ({failures} fallos seguidos; se arranca en local, usa [5]/[6] para reintentar)"
        )
        return rep

    try:
        req = urllib.request.Request(
            LLAMA_RELEASES_API,
            headers={"User-Agent": "Portable-AI-USB", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        latest_tag = ""
        for rel in releases:
            if any("bin-win-vulkan-x64.zip" in a.get("name", "") for a in rel.get("assets", [])):
                latest_tag = str(rel.get("tag_name", ""))
                break
        if not latest_tag:
            raise RuntimeError("respuesta sin release precompilada")
        latest_num = _extract_build_num(latest_tag)
        rep.latest_tag = latest_tag
        rep.latest_build = latest_num
        state["update_check_failures"] = 0
        state["last_update_check"] = time.strftime("%Y-%m-%d %H:%M")
        state["latest_known_tag"] = latest_tag
        save_runtime_state(state)

        if min_local and latest_num > min_local:
            rep.update_available = True
            tmap_win = {"vulkan": "win", "cuda": "win-cuda"}
            tmap_lin = {"vulkan": "linux", "cuda": "linux-cuda"}
            tmap = tmap_win if IS_WINDOWS else tmap_lin
            rep.update_targets = [
                tmap[b] for b, num in rep.installed_builds.items() if b in tmap and num < latest_num
            ]
            rep.update_status_msg = f"{local_lbl} instalada | nueva version: {latest_tag} disponible (opcion [5])"
        elif min_local:
            rep.update_status_msg = f"{local_lbl} (al dia)"
        else:
            rep.update_status_msg = f"ultima en GitHub: {latest_tag}"
    except Exception:
        failures += 1
        state["update_check_failures"] = failures
        state["last_update_check"] = time.strftime("%Y-%m-%d %H:%M")
        save_runtime_state(state)
        rep.update_failures = failures
        if failures >= MAX_CONSECUTIVE_FAILURES:
            rep.update_failed_skipped = True
            rep.update_status_msg = (
                f"{local_lbl} | sin red ({failures} fallos seguidos; se omite en proximos arranques hasta [5]/[6])"
            )
        else:
            rep.update_status_msg = f"{local_lbl} | sin red ({failures}/{MAX_CONSECUTIVE_FAILURES}, arrancando en local)"
    return rep


# ---------------------------------------------------------------------------
# Entrada principal
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Lanzador dinamico AI-Portable para llama.cpp")
    ap.add_argument("--inspect", action="store_true", help="Mostrar analisis de hardware, modelos y comandos sin arrancar")
    ap.add_argument("--json", action="store_true", help="Con --inspect, salida en JSON")
    ap.add_argument("--check-env", action="store_true", help="Verificar Python, venv y requirements.txt sin arrancar")
    ap.add_argument("--force-venv", action="store_true", help="Crear/usar venv aunque requirements.txt este vacio")
    ap.add_argument("--setup", action="store_true", help="Descargar o actualizar binarios portables de llama.cpp dentro de bin/")
    ap.add_argument("--setup-targets", type=str, default=None, help="Con --setup: win,win-cuda,linux,linux-cuda")
    ap.add_argument("--setup-dry-run", action="store_true", help="Con --setup: mostrar que se descargaria sin bajar nada")
    ap.add_argument("--skip-update-check", action="store_true", help="No consultar GitHub al arrancar")
    ap.add_argument("--force-check", action="store_true", help="Ignorar contador de fallos y re-verificar entorno/red")
    ap.add_argument("--dry-run", action="store_true", help="Mostrar comando final sin ejecutar llama.cpp")
    ap.add_argument("--model", type=str, default=None, help="Indice o subcadena del modelo")
    ap.add_argument("--mode", choices=["browser", "cli"], default=None, help="Modo directo")
    return ap.parse_args()


def main() -> int:
    setup_console()
    args = parse_args()
    env_rc = ensure_venv_and_deps(force_venv=args.force_venv, check_only=args.check_env)
    if env_rc is not None:
        return env_rc

    if args.setup or args.setup_dry_run:
        tlist = None
        if args.setup_targets:
            tlist = [t.strip().lower() for t in args.setup_targets.split(",") if t.strip()]
        elif args.setup_dry_run:
            tlist = ["win", "win-cuda", "linux", "linux-cuda"]
        return run_binary_setup(targets=tlist, dry_run=args.setup_dry_run)

    compat = load_compat()
    sys_info = detect_system()

    if not sys_info.backends:
        print(c_yellow("\n[!] No se encontraron binarios de llama.cpp en 'bin/'."))
        if sys.stdin.isatty() and not args.inspect:
            rc_setup = run_binary_setup()
            if rc_setup != 0:
                return rc_setup
            sys_info = detect_system()
        if not sys_info.backends:
            print("    Ejecuta: python3 launcher.py --setup")
            return 1

    preflight = run_preflight_checks(
        sys_info,
        skip_update_check=args.skip_update_check,
        force_check=args.force_check,
    )

    models = scan_models(compat)
    if not models:
        print_header(sys_info, preflight=preflight)
        print(c_yellow(f"\n[!] Los binarios estan listos, pero aun no hay modelos .gguf en '{MODELS_DIR}'."))
        print("    1. Descarga un modelo en formato .gguf (p. ej. desde Hugging Face).")
        print(f"    2. Copialo dentro de '{MODELS_DIR}' (consulta modelos/LEEME.md).")
        print("    3. Vuelve a ejecutar iniciar-win.bat o ./lanzar-linux.sh.")
        return 1

    machine_id = compute_machine_id(sys_info)
    profile = load_profile(machine_id)

    if args.inspect:
        print_inspect(sys_info, models, compat, profile, args.json, preflight=preflight)
        return 0

    # Seleccion no interactiva opcional (--model / --mode)
    if args.model is not None:
        selected: Optional[ModelInfo] = None
        if args.model.isdigit() and int(args.model) < len(models):
            selected = models[int(args.model)]
        else:
            needle = args.model.lower()
            selected = next((m for m in models if needle in m.rel_path.lower()), None)
        if not selected:
            print(c_red(f"[!] Modelo no encontrado: {args.model}"))
            return 1
        for ok, lbl, msg in preflight.summary_lines():
            if not ok:
                print(c_yellow(f"[AVISO] {lbl}: {msg}"))
        plan = build_recommendation(
            sys_info, selected, compat, profile, mode=args.mode or "browser", degraded_backends=preflight.degraded_backends
        )
        rc = execute_plan(sys_info, plan, dry_run=args.dry_run)
        if not args.dry_run:
            record_backend_result(plan.backend, rc == 0)
        return rc

    # Flujo interactivo principal
    print_header(sys_info, preflight=preflight)

    # Avisos accionables al arrancar (sin bloquear si no se desea)
    if not preflight.syslib_ok and preflight.linux_install_hint:
        print(c_yellow(f"\n[AVISO] Faltan librerias de sistema en Linux: {', '.join(preflight.missing_libs)}"))
        inst = input(f"¿Ejecutar '{preflight.linux_install_hint}' ahora? (s/N): ").strip().lower()
        if inst in ("s", "si", "y", "yes"):
            subprocess.run(preflight.linux_install_hint, shell=True, check=False)
            preflight = run_preflight_checks(sys_info, skip_update_check=True)
    if preflight.update_available and preflight.update_targets:
        upd = input(
            c_yellow(f"\n[?] Hay nueva version de llama.cpp ({preflight.latest_tag}). ¿Actualizar ahora? (s/N, Enter = arrancar ya): ")
        ).strip().lower()
        if upd in ("s", "si", "y", "yes"):
            rc_upd = run_binary_setup(targets=preflight.update_targets)
            if rc_upd == 0:
                sys_info = detect_system()
                preflight = run_preflight_checks(sys_info, skip_update_check=True)
            else:
                print(c_yellow("[AVISO] No se pudo actualizar; continuando con los binarios locales."))
            print_header(sys_info, preflight=preflight)

    model = choose_model(sys_info, models, compat, profile, degraded_backends=preflight.degraded_backends)
    plan = build_recommendation(
        sys_info, model, compat, profile, mode="browser", degraded_backends=preflight.degraded_backends
    )

    while True:
        print("\n" + c_cyan(f"=== 2. ARRANQUE PARA: {model.rel_path} ({model.short_desc}) ==="))
        print_plan_summary(plan)
        print()
        print(c_green(f"[Enter] Recomendado en NAVEGADOR -> Web UI + API local ({plan.backend}, ctx {plan.ctx})"))
        print(f"[1]     Recomendado en TERMINAL  -> Chat ligero en consola ({plan.backend}, ctx {plan.ctx})")
        print("[2]     Asistente rapido         -> 2-3 preguntas (uso, thinking, modo)")
        print("[3]     Auto-Benchmark (~10-30s) -> Mide motores reales y guarda el ganador de este PC")
        print("[4]     Personalizar avanzado    -> Motor, GPU exacta, contexto, KV, thinking, hilos, etc.")
        print("[5]     Actualizar llama.cpp     -> Descarga/organiza binarios en bin/ (con SHA-256)")
        print("[6]     Re-verificar entorno     -> Revisa librerias, driver CUDA y actualizaciones")

        choice = input("\nElige opcion: ").strip()
        if choice == "":
            plan.mode = "browser"
            break
        elif choice == "1":
            plan.mode = "cli"
            break
        elif choice == "2":
            run_assistant_wizard(plan, compat)
            break
        elif choice == "3":
            winner = run_auto_benchmark(sys_info, model, machine_id, profile, compat)
            if winner:
                plan = build_recommendation(
                    sys_info, model, compat, profile, mode="browser", degraded_backends=preflight.degraded_backends
                )
            input("\nPulsa Enter para continuar...")
            continue
        elif choice == "4":
            run_custom_menu(sys_info, plan, compat)
            break
        elif choice == "5":
            run_binary_setup()
            sys_info = detect_system()
            preflight = run_preflight_checks(sys_info, skip_update_check=True)
            plan = build_recommendation(
                sys_info, model, compat, profile, mode="browser", degraded_backends=preflight.degraded_backends
            )
            print_header(sys_info, preflight=preflight)
            continue
        elif choice == "6":
            sys_info = detect_system()
            preflight = run_preflight_checks(sys_info, force_check=True)
            plan = build_recommendation(
                sys_info, model, compat, profile, mode="browser", degraded_backends=preflight.degraded_backends
            )
            print_header(sys_info, preflight=preflight)
            continue
        else:
            print(c_yellow("Opcion no valida. Intenta de nuevo."))

    rc = execute_plan(sys_info, plan, dry_run=args.dry_run)
    if not args.dry_run:
        fail_cnt = record_backend_result(plan.backend, rc == 0)
    else:
        fail_cnt = 0

    if rc != 0 and not args.dry_run:
        if fail_cnt >= MAX_CONSECUTIVE_FAILURES:
            print(c_yellow(f"[AVISO] {plan.backend.upper()} ha fallado {fail_cnt} veces seguidas; se priorizara alternativa en los proximos arranques."))
        fb = diagnose_failure(rc, plan, sys_info)
        if fb:
            retry = input(f"\n¿Reintentar automaticamente en [{fb.upper()}]? (S/n): ").strip().lower()
            if retry not in ("n", "no"):
                plan.backend = fb
                if fb == "cpu":
                    plan.device_id = None
                    plan.multi_gpu_devices = []
                    plan.ngl = "0"
                    plan.flash_attn = "auto"
                else:
                    fb_dev = pick_best_device(sys_info, fb)
                    plan.device_id = fb_dev.device_id if fb_dev else None
                    plan.multi_gpu_devices = []
                    plan.ngl = "all"
                rc = execute_plan(sys_info, plan, dry_run=False)
                record_backend_result(plan.backend, rc == 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
