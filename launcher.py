#!/usr/bin/env python3
"""Portable-AI-USB (launch_server): lanzador dinamico multiplataforma para llama.cpp.

Un solo archivo Python (biblioteca estandar 3.8+, sin dependencias externas):
- Verifica entorno Python/venv/requirements.txt (seguro para USB exFAT).
- Descarga, verifica (SHA-256) y organiza llama.cpp dentro de bin/ sin instalar nada en el sistema.
- Verifica librerias del sistema (Linux), compatibilidad driver NVIDIA/CUDA y actualizaciones en GitHub,
  con tolerancia a fallos (si falla 3 veces seguidas arranca en local / alternativa con aviso).
- Inspecciona hardware real (CPU fisica/logica, RAM libre, GPUs y VRAM libre real, disco)
  y cabeceras binarias GGUF (arquitectura, quant, ctx, MoE, thinking, hadamard, sampling, mmproj).
- Flujo guiado intuitivo + avanzado:
    1) Elegir modelo
    2) Elegir grafica / motor exacto (con recomendacion inteligente)
    3) Elegir modo, perfil rapido, Auto-Benchmark o ajustes avanzados con vista previa del comando.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import webbrowser
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Rutas, consola y colores ANSI
# ---------------------------------------------------------------------------

IS_WINDOWS = os.name == "nt"
BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin"
MODELS_DIR = BASE_DIR / "modelos"
CONFIG_DIR = BASE_DIR / "config"
COMPAT_PATH = CONFIG_DIR / "compat.json"
PROFILES_DIR = CONFIG_DIR / "profiles"
RUNTIME_STATE_PATH = PROFILES_DIR / ".runtime_state.json"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"
TMP_LINUX_ROOT = Path("/tmp/llama-portable-linux")

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
MAX_CONSECUTIVE_FAILURES = 3

TARGET_META = {
    "win": ("Windows Vulkan", BIN_DIR / "win", "zip"),
    "win-cuda": ("Windows NVIDIA CUDA", BIN_DIR / "win-cuda", "zip"),
    "linux": ("Linux Vulkan", BIN_DIR / "linux", "tar"),
    "linux-cuda": ("Linux NVIDIA CUDA", BIN_DIR / "linux-cuda", "tar"),
}


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if IS_WINDOWS:
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            h = k32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            pass


USE_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def c_cyan(t: str) -> str: return _c(t, "96")
def c_green(t: str) -> str: return _c(t, "92")
def c_yellow(t: str) -> str: return _c(t, "93")
def c_red(t: str) -> str: return _c(t, "91")
def c_dim(t: str) -> str: return _c(t, "90")
def c_bold(t: str) -> str: return _c(t, "1")


def clear_screen() -> None:
    if sys.stdout.isatty():
        os.system("cls" if IS_WINDOWS else "clear")


def _run_capture(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 15) -> str:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    try:
        p = subprocess.run(
            cmd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
        return p.stdout or ""
    except Exception:
        return ""


def _dir_free_gib(path: Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / (1024 ** 3)
    except Exception:
        return 0.0


def _ensure_exec(path: Optional[Path]) -> None:
    if path and path.is_file() and not IS_WINDOWS:
        try:
            path.chmod(path.stat().st_mode | 0o111)
        except Exception:
            pass


def _find_exec(root: Path, name: str) -> Optional[Path]:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


def _host_arch_tag() -> str:
    return "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"


# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------


@dataclass
class BackendInfo:
    name: str
    label: str
    bin_dir: str
    cli_path: Optional[str] = None
    server_path: Optional[str] = None
    bench_path: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class DeviceInfo:
    backend: str
    device_id: str
    name: str
    total_mib: int = 0
    free_mib: int = 0
    uma: bool = False
    rebar: bool = False
    fp16: bool = True
    bf16: bool = False
    fp8: bool = False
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

    def caps_label(self) -> str:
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
        return " ".join(parts) if parts else self.arch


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
                opt = f" (opcional ausente: {', '.join(self.optional_missing_libs)})" if self.optional_missing_libs else ""
                lines.append((not bool(self.optional_missing_libs), "Libs Linux", f"OK{opt}"))
            else:
                lines.append((False, "Libs Linux", f"Faltan: {', '.join(self.missing_libs)}"))
        if self.cuda_driver_ver or self.cuda_warning:
            if self.cuda_ok:
                btxt = f" | binario CUDA {self.cuda_bin_major}.x" if self.cuda_bin_major else ""
                lines.append((True, "Driver CUDA", f"NVIDIA {self.cuda_driver_ver} (CUDA {self.cuda_driver_cuda}{btxt})"))
            else:
                lines.append((False, "Driver CUDA", self.cuda_warning))
        if self.update_status_msg:
            ok = (not self.update_available) and (not self.update_failed_skipped) and ("sin red" not in self.update_status_msg.lower())
            lines.append((ok, "llama.cpp", self.update_status_msg))
        for bname, why in self.degraded_backends.items():
            if bname == "cuda" and not self.cuda_ok:
                continue
            lines.append((False, f"Motor {bname}", why))
        return lines


@dataclass
class LaunchPlan:
    model: ModelInfo
    backend: str
    device_id: Optional[str]
    multi_gpu_devices: List[str] = field(default_factory=list)
    mode: str = "browser"  # "browser" | "cli" | "router"
    profile_label: str = "Recomendado"
    ngl: str = "all"
    use_fit: bool = True
    fit_target_mib: int = 1024
    ctx: int = 8192
    kv_type: str = "f16"
    flash_attn: str = "on"
    batch_size: int = 2048
    ubatch_size: int = 512
    threads: int = 4
    threads_batch: int = 4
    load_mode: str = "auto"
    reasoning: str = "auto"  # "off" | "budget" | "on" | "auto"
    reasoning_budget: int = -1
    sampling: Dict[str, Any] = field(default_factory=dict)
    spec_type: str = "none"
    use_mmproj: bool = True
    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str = ""
    open_browser: bool = True
    extra_args: List[str] = field(default_factory=list)
    fit_badge: str = ""
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    est_vram_gib: float = 0.0
    measured_tg: Optional[float] = None
    measured_pp: Optional[float] = None


# ---------------------------------------------------------------------------
# Configuracion, estado y perfiles
# ---------------------------------------------------------------------------


def load_compat() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "schema_version": 1,
        "backend_rules": {
            "TQ2_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "warn_backends": {"cuda": "En llama.cpp estandar, CUDA puede hacer fallback lento a CPU con TQ2_0."},
                "reason": "Cuantizacion ternaria TQ2_0: Vulkan ejecuta nativo en GPU.",
            },
            "TQ1_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "warn_backends": {"cuda": "En llama.cpp estandar, CUDA puede caer a CPU con TQ1_0."},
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
            "f32": 4.0, "f16": 2.0, "bf16": 2.0, "f8_e4m3": 1.0,
            "q8_0": 1.0625, "q5_1": 0.75, "q5_0": 0.6875, "q4_1": 0.625, "q4_0": 0.5625,
        },
        "sampling_presets": {
            "loyal": {"label": "Loyal 6GB", "temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
            "chat": {"label": "Chat equilibrado", "temp": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05},
            "coding": {"label": "Codigo y precision", "temp": 0.2, "top_p": 0.9, "top_k": 20, "min_p": 0.05},
            "creative": {"label": "Creativo", "temp": 1.0, "top_p": 0.95, "top_k": 40, "min_p": 0.02},
        },
    }
    if not COMPAT_PATH.is_file():
        return defaults
    try:
        data = json.loads(COMPAT_PATH.read_text(encoding="utf-8"))
        for k, v in defaults.items():
            data.setdefault(k, v)
        return data
    except Exception as exc:
        print(c_yellow(f"[AVISO] No se pudo leer {COMPAT_PATH.name} ({exc}); usando reglas por defecto."))
        return defaults


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.is_file():
        return dict(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for k, v in default.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return dict(default)


def _save_json(path: Path, data: Dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return True
    except Exception:
        return False


def load_runtime_state() -> Dict[str, Any]:
    return _load_json(RUNTIME_STATE_PATH, {
        "update_check_failures": 0, "last_update_check": "",
        "latest_known_tag": "", "backend_failures": {},
    })


def save_runtime_state(state: Dict[str, Any]) -> None:
    _save_json(RUNTIME_STATE_PATH, state)


def record_backend_result(backend_name: str, succeeded: bool) -> int:
    state = load_runtime_state()
    bf = state.setdefault("backend_failures", {})
    bf[backend_name] = 0 if succeeded else int(bf.get(backend_name, 0)) + 1
    save_runtime_state(state)
    return int(bf[backend_name])


def load_profile(machine_id: str) -> Dict[str, Any]:
    return _load_json(PROFILES_DIR / f"{machine_id}.json", {"machine_id": machine_id, "benchmarks": {}})


def save_profile(machine_id: str, data: Dict[str, Any]) -> bool:
    return _save_json(PROFILES_DIR / f"{machine_id}.json", data)


# ---------------------------------------------------------------------------
# Verificacion de Python, venv inteligente y requirements.txt
# ---------------------------------------------------------------------------


def _read_requirements() -> List[str]:
    if not REQUIREMENTS_PATH.is_file():
        return []
    return [ln.strip() for ln in REQUIREMENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def _is_valid_venv(venv_dir: Path) -> bool:
    vpy = _venv_python(venv_dir)
    if not vpy.is_file():
        return False
    cur = f"{sys.version_info[0]}.{sys.version_info[1]}"
    return _run_capture([str(vpy), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"], timeout=10).strip() == cur


def _detect_storage(target_path: Path) -> StorageInfo:
    info = StorageInfo(path=str(target_path))
    if IS_WINDOWS:
        try:
            drive = target_path.drive
            if drive and len(drive) == 2 and drive[1] == ":":
                root = drive + "\\"
                k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                dtype = k32.GetDriveTypeW(root)
                fs_buf = ctypes.create_unicode_buffer(64)
                vol_buf = ctypes.create_unicode_buffer(256)
                k32.GetVolumeInformationW(root, vol_buf, len(vol_buf), None, None, None, fs_buf, len(fs_buf))
                fs_name = fs_buf.value.strip() or "Desconocido"
                info.filesystem = fs_name
                is_rem = (dtype == 2) or (fs_name.upper() in ("EXFAT", "FAT32", "FAT"))
                info.is_removable_or_exfat = is_rem
                info.label = f"USB/Extraible ({fs_name})" if dtype == 2 else (f"Portatil/exFAT ({fs_name})" if is_rem else f"Disco local ({fs_name})")
        except Exception:
            pass
    else:
        try:
            lines = _run_capture(["df", "-T", str(target_path)], timeout=5).strip().splitlines()
            if len(lines) >= 2:
                cols = lines[-1].split()
                if len(cols) >= 2:
                    dev_path, fs_name = cols[0], cols[1]
                    info.filesystem = fs_name
                    is_rem = fs_name.lower() in ("exfat", "vfat", "msdos", "fat32", "fuseblk")
                    if dev_path.startswith("/dev/"):
                        base = re.sub(r"p?\d+$", "", os.path.basename(dev_path))
                        rf = Path(f"/sys/block/{base}/removable")
                        if rf.is_file() and rf.read_text().strip() == "1":
                            is_rem = True
                    info.is_removable_or_exfat = is_rem
                    info.label = f"USB/Portatil ({fs_name})" if is_rem else f"Disco local ({fs_name})"
        except Exception:
            pass
    return info


def _resolve_venv_dir() -> Tuple[Path, str]:
    manual = BASE_DIR / ".venv"
    if _is_valid_venv(manual):
        return manual, "venv local existente (.venv)"
    st = _detect_storage(BASE_DIR)
    if IS_WINDOWS:
        note = "venv en directorio actual (.venv-win, --copies en exFAT/USB)" if st.is_removable_or_exfat else "venv en directorio actual (.venv-win)"
        return BASE_DIR / ".venv-win", note
    if st.is_removable_or_exfat or st.filesystem.lower() in ("exfat", "vfat", "msdos", "fat32", "ntfs", "fuseblk", "9p"):
        cd = Path.home() / ".cache" / "ai-portable" / "venv-linux"
        return cd, f"cache local ({cd}) porque {BASE_DIR} usa {st.filesystem}"
    return BASE_DIR / ".venv-linux", "venv en directorio actual (.venv-linux)"


def ensure_venv_and_deps(force_venv: bool = False, check_only: bool = False) -> Optional[int]:
    reqs = _read_requirements()
    py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    venv_dir, venv_reason = _resolve_venv_dir()
    venv_valid = _is_valid_venv(venv_dir)
    in_venv = (os.environ.get("AI_PORTABLE_IN_VENV") == "1") or (Path(sys.prefix).resolve() == venv_dir.resolve())

    if check_only:
        print(c_cyan("=" * 66))
        print(c_cyan("  VERIFICACION DE ENTORNO PYTHON / VENV"))
        print(c_cyan("=" * 66))
        print(f"  Python    : {py_ver} ({sys.executable})")
        print(f"  En venv   : {'Si (' + sys.prefix + ')' if sys.prefix != sys.base_prefix else 'No'}")
        print(f"  Paquetes  : {len(reqs)} en requirements.txt" + (f" -> {', '.join(reqs)}" if reqs else " (solo libreria estandar)"))
        print(f"  Ruta venv : {venv_dir} [{'OK' if venv_valid else 'no creado'}] - {venv_reason}")
        print(c_cyan("=" * 66))
        if not reqs and not force_venv:
            print(c_green("[OK] No se requieren paquetes externos; arranque directo sin venv."))
        return 0

    if not reqs and not force_venv:
        msg = f"Python {py_ver} | venv detectado ({venv_dir.name}) | 0 paquetes extra" if venv_valid else f"Python {py_ver} (solo libreria estandar; sin venv necesario)"
        print(c_dim(f"[OK] {msg}"))
        return None

    if not venv_valid:
        st = _detect_storage(venv_dir.parent if venv_dir.parent.exists() else BASE_DIR)
        print(c_cyan(f"[*] Creando venv en {venv_dir} ({venv_reason})..."))
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "venv"] + (["--copies"] if st.is_removable_or_exfat else []) + [str(venv_dir)]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0 and "--copies" not in cmd:
            res = subprocess.run([sys.executable, "-m", "venv", "--copies", str(venv_dir)], check=False)
        if res.returncode != 0 or not _venv_python(venv_dir).is_file():
            print(c_red("[!] No se pudo crear el venv."))
            if not IS_WINDOWS:
                print(c_yellow("    En Debian/Ubuntu instala: sudo apt install python3-venv"))
            return 1

    vpy = _venv_python(venv_dir)
    stamp_file = venv_dir / ".req.sha256"
    expected = hashlib.sha256(f"{sys.version_info[0]}.{sys.version_info[1]}|".encode() + "\n".join(reqs).encode()).hexdigest()
    current = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.is_file() else ""
    if reqs and current != expected:
        print(c_cyan(f"[*] Instalando {len(reqs)} paquete(s) de requirements.txt en el venv..."))
        pr = subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS_PATH)], check=False)
        if pr.returncode != 0:
            print(c_red("[!] Fallo la instalacion de paquetes en el venv."))
            return pr.returncode
        stamp_file.write_text(expected, encoding="utf-8")
        print(c_green("[OK] Paquetes instalados y verificados."))

    if not in_venv:
        env = os.environ.copy()
        env["AI_PORTABLE_IN_VENV"] = "1"
        return subprocess.run([str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False).returncode
    return None


# ---------------------------------------------------------------------------
# Binarios portables (extraccion Linux multi-tarball + descarga SHA-256)
# ---------------------------------------------------------------------------


def _prepare_linux_tarball(backend_name: str, src_dir: Path) -> Optional[Path]:
    tarballs = sorted(list(src_dir.glob("*.tar.gz")) + list(src_dir.glob("*.tgz")))
    if not tarballs:
        cli = _find_exec(src_dir, "llama-cli")
        return cli.parent if cli else None

    parts, total_bytes = [], 0
    for tp in tarballs:
        st = tp.stat()
        parts.append(f"{tp.name}|{st.st_size}|{int(st.st_mtime)}")
        total_bytes += st.st_size
    stamp = ";".join(parts)
    extract_root = TMP_LINUX_ROOT / backend_name
    stamp_file = extract_root / ".stamp"

    if extract_root.is_dir() and stamp_file.is_file():
        try:
            if stamp_file.read_text(encoding="utf-8").strip() == stamp:
                cli = _find_exec(extract_root, "llama-cli")
                if cli:
                    return cli.parent
        except Exception:
            pass

    needed_gib = max(0.25, (total_bytes / (1024 ** 3)) * 3.5)
    free_gib = _dir_free_gib(TMP_LINUX_ROOT.parent)
    if free_gib > 0 and free_gib < needed_gib:
        print(c_red(f"[!] Poco espacio en /tmp ({free_gib:.2f} GiB libres; se necesitan ~{needed_gib:.2f} GiB)."))
        return None

    print(c_cyan(f"[*] Extrayendo binarios [{backend_name}] ({len(tarballs)} archivo/s) en {extract_root}..."))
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
                        raise ValueError(f"Ruta insegura en tarball: {member.name}")
                    target = (extract_root / member.name).resolve()
                    try:
                        target.relative_to(base_resolved)
                    except ValueError:
                        raise ValueError(f"Ruta insegura en tarball: {member.name}")
                tf.extractall(extract_root)
        cli = _find_exec(extract_root, "llama-cli")
        if not cli:
            print(c_red(f"[!] No se encontro llama-cli en {src_dir.name}."))
            return None
        bdir = cli.parent
        for exe_name in ("llama-cli", "llama-server", "llama-bench", "llama-fit-params"):
            _ensure_exec(bdir / exe_name)
        stamp_file.write_text(stamp, encoding="utf-8")
        return bdir
    except Exception as exc:
        print(c_red(f"[!] Error al extraer {backend_name}: {exc}"))
        return None


def discover_backends() -> Dict[str, BackendInfo]:
    backends: Dict[str, BackendInfo] = {}
    if IS_WINDOWS:
        cands = [
            ("cuda-custom", "NVIDIA CUDA (custom)", BIN_DIR / "win-cuda-custom"),
            ("cuda", "NVIDIA CUDA", BIN_DIR / "win-cuda"),
            ("rocm", "AMD ROCm", BIN_DIR / "win-rocm"),
            ("vulkan", "Vulkan", BIN_DIR / "win"),
        ]
        for name, label, bdir in cands:
            if not bdir.is_dir():
                continue
            cli, srv, bch = bdir / "llama-cli.exe", bdir / "llama-server.exe", bdir / "llama-bench.exe"
            if cli.is_file() or srv.is_file():
                backends[name] = BackendInfo(name, label, str(bdir), str(cli) if cli.is_file() else None, str(srv) if srv.is_file() else None, str(bch) if bch.is_file() else None)
    else:
        cands = [
            ("cuda-custom", "NVIDIA CUDA (custom)", BIN_DIR / "linux-cuda-custom"),
            ("cuda", "NVIDIA CUDA", BIN_DIR / "linux-cuda"),
            ("rocm", "AMD ROCm", BIN_DIR / "linux-rocm"),
            ("vulkan", "Vulkan", BIN_DIR / "linux"),
        ]
        for name, label, src_dir in cands:
            if not src_dir.is_dir():
                continue
            bdir = _prepare_linux_tarball(name, src_dir)
            if not bdir:
                continue
            cli, srv, bch = bdir / "llama-cli", bdir / "llama-server", bdir / "llama-bench"
            if cli.is_file() or srv.is_file():
                prev = os.environ.get("LD_LIBRARY_PATH", "")
                ld = f"{bdir}:{prev}" if prev else str(bdir)
                backends[name] = BackendInfo(name, label, str(bdir), str(cli) if cli.is_file() else None, str(srv) if srv.is_file() else None, str(bch) if bch.is_file() else None, {"LD_LIBRARY_PATH": ld})
    return backends


def _fetch_latest_llama_release(timeout: float = 20.0) -> Tuple[str, List[Dict[str, Any]]]:
    req = urllib.request.Request(LLAMA_RELEASES_API, headers={"User-Agent": "Portable-AI-USB", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:
        assets = rel.get("assets", [])
        if any("bin-win-vulkan-x64.zip" in a.get("name", "") for a in assets):
            return str(rel.get("tag_name", "unknown")), assets
    raise RuntimeError("No se encontro release de llama.cpp con binarios precompilados.")


def _pick_cuda_pair(assets: List[Dict[str, Any]], llama_pat: str, cudart_pat: str) -> List[Dict[str, Any]]:
    l_matches: List[Tuple[str, Dict[str, Any]]] = []
    c_map: Dict[str, Dict[str, Any]] = {}
    for a in assets:
        nm = a.get("name", "")
        ml, mc = re.match(llama_pat, nm), re.match(cudart_pat, nm)
        if ml:
            l_matches.append((ml.group(1), a))
        if mc:
            c_map[mc.group(1)] = a
    if not l_matches:
        return []
    cuda12 = [x for x in l_matches if x[0].startswith("12.")]
    pool = sorted(cuda12 if cuda12 else l_matches, key=lambda x: tuple(int(p) for p in x[0].split(".")), reverse=True)
    for ver, la in pool:
        if ver in c_map:
            return [la, c_map[ver]]
    return [pool[0][1]]


def resolve_release_assets(assets: List[Dict[str, Any]], target: str) -> List[Dict[str, Any]]:
    arch = _host_arch_tag()
    if target == "win":
        return [a for a in assets if re.match(r"^llama-b\d+-bin-win-vulkan-x64\.zip$", a.get("name", ""))][:1]
    if target == "win-cuda":
        return _pick_cuda_pair(assets, r"^llama-b\d+-bin-win-cuda-(\d+\.\d+)-x64\.zip$", r"^cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$")
    if target == "linux":
        return [a for a in assets if re.match(rf"^llama-b\d+-bin-ubuntu-vulkan-{arch}\.tar\.gz$", a.get("name", ""))][:1]
    if target == "linux-cuda":
        return _pick_cuda_pair(assets, rf"^llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$", rf"^cudart-llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$")
    return []


def _download_file(url: str, dest: Path, expected_size: int = 0, expected_digest: Optional[str] = None, max_retries: int = 3) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    want_sha = expected_digest.split(":", 1)[1].strip().lower() if (expected_digest and expected_digest.lower().startswith("sha256:")) else None
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        downloaded, last_print, hasher = 0, 0.0, hashlib.sha256()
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
                            sys.stdout.write(f"\r    Descargando {dest.name}: {mb:6.1f} / {total/1048576.0:6.1f} MB ({downloaded*100/total:5.1f}%)")
                        else:
                            sys.stdout.write(f"\r    Descargando {dest.name}: {mb:6.1f} MB")
                        sys.stdout.flush()
                        last_print = now
            print()
            if want_sha:
                got = hasher.hexdigest().lower()
                if got != want_sha:
                    raise RuntimeError(f"SHA-256 invalido para {dest.name} (esperado {want_sha[:12]}..., obtenido {got[:12]}...)")
                print(c_green(f"    [OK] SHA-256 verificado ({got[:12]}...)"))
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
                print(c_yellow(f"\n    [AVISO] Reintento {attempt}/{max_retries - 1}: {exc}"))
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
        top_dirs = {Path(i.filename.replace("\\", "/")).parts[0] for i in infos if len(Path(i.filename.replace("\\", "/")).parts) > 1}
        has_root = any(len(Path(i.filename.replace("\\", "/")).parts) == 1 for i in infos)
        strip = (next(iter(top_dirs)) + "/") if (len(top_dirs) == 1 and not has_root and next(iter(top_dirs)) not in (".", "..")) else ""
        for info in infos:
            rel = info.filename.replace("\\", "/")
            if strip and rel.startswith(strip):
                rel = rel[len(strip):]
            if not rel:
                continue
            target = (dest_dir / rel).resolve()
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
        print(c_yellow(f"[AVISO] No hay paquetes para '{target}' en {tag}."))
        return False
    total_bytes = sum(int(a.get("size", 0)) for a in chosen)
    dest_dir.mkdir(parents=True, exist_ok=True)
    needed_gib = (total_bytes / (1024 ** 3)) * (2.6 if kind == "zip" else 1.2)
    free_gib = _dir_free_gib(dest_dir)
    if free_gib > 0 and free_gib < needed_gib:
        print(c_red(f"[!] Poco espacio en {dest_dir} ({free_gib:.2f} GiB libres; se necesitan ~{needed_gib:.2f} GiB)."))
        return False
    print(c_cyan(f"\n[*] Preparando {label} ({tag}, {total_bytes/1048576.0:.1f} MB) -> {dest_dir}"))

    if kind == "zip":
        stage = dest_dir.parent / f".{dest_dir.name}.staging"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        try:
            for a in chosen:
                zp = stage / a["name"]
                _download_file(a["browser_download_url"], zp, int(a.get("size", 0)), a.get("digest"))
                print(f"    Extrayendo {a['name']}...")
                _extract_zip_flat(zp, stage)
                zp.unlink()
            if not (stage / "llama-cli.exe").is_file() and not (stage / "llama-server.exe").is_file():
                raise RuntimeError("No se encontro llama-cli.exe tras extraer.")
            for old in list(dest_dir.iterdir()):
                if old.name == ".gitkeep":
                    continue
                shutil.rmtree(old) if old.is_dir() else old.unlink()
            for item in list(stage.iterdir()):
                shutil.move(str(item), str(dest_dir / item.name))
            _save_json(dest_dir / ".version.json", {"tag": tag, "assets": [a["name"] for a in chosen], "date": time.strftime("%Y-%m-%d %H:%M")})
            print(c_green(f"[OK] {label} listo en {dest_dir}"))
            return True
        except Exception as exc:
            print(c_red(f"[!] Error instalando {label}: {exc}"))
            return False
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    else:
        names = []
        try:
            for a in chosen:
                _download_file(a["browser_download_url"], dest_dir / a["name"], int(a.get("size", 0)), a.get("digest"))
                names.append(a["name"])
            for old in list(dest_dir.iterdir()):
                if old.name not in names and old.name not in (".gitkeep", ".version.json") and old.name.endswith((".tar.gz", ".tgz")):
                    old.unlink()
            _save_json(dest_dir / ".version.json", {"tag": tag, "assets": names, "date": time.strftime("%Y-%m-%d %H:%M")})
            print(c_green(f"[OK] {label} guardado en {dest_dir} (se extrae en /tmp al arrancar)"))
            return True
        except Exception as exc:
            print(c_red(f"[!] Error instalando {label}: {exc}"))
            return False


def _has_nvidia_hint() -> bool:
    return bool(shutil.which("nvidia-smi") and _run_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=5).strip())


def run_binary_setup(targets: Optional[List[str]] = None, dry_run: bool = False) -> int:
    if targets is None:
        has_nv = _has_nvidia_hint()
        rec = (["win", "win-cuda"] if has_nv else ["win"]) if IS_WINDOWS else (["linux", "linux-cuda"] if has_nv else ["linux"])
        rec_lbl = " + ".join(TARGET_META[t][0] for t in rec)
        print("\n" + c_cyan("=" * 66))
        print(c_cyan("  DESCARGA PORTABLE DE LLAMA.CPP (solo dentro de bin/)"))
        print(c_cyan("=" * 66))
        print(c_green(f"  [Enter] Recomendado para este equipo -> {rec_lbl}"))
        print("  [1]     Solo Vulkan (~28-30 MB; AMD/Intel/NVIDIA/CPU)")
        print("  [2]     Solo CUDA (NVIDIA)")
        print("  [3]     Pack USB Windows + Linux (win, win-cuda, linux)")
        print("  [4]     Pack USB completo (win, win-cuda, linux, linux-cuda)")
        print("  [5]     Elegir manualmente")
        print("  [0]     Cancelar")
        ch = input("\nElige opcion: ").strip()
        if ch == "":
            targets = rec
        elif ch == "1":
            targets = ["win"] if IS_WINDOWS else ["linux"]
        elif ch == "2":
            targets = ["win-cuda"] if IS_WINDOWS else ["linux-cuda"]
        elif ch == "3":
            targets = ["win", "win-cuda", "linux"]
        elif ch == "4":
            targets = ["win", "win-cuda", "linux", "linux-cuda"]
        elif ch == "5":
            raw = input("Carpetas (win, win-cuda, linux, linux-cuda): ").strip().lower()
            targets = [t.strip() for t in raw.split(",") if t.strip() in TARGET_META]
        else:
            targets = []
    if not targets:
        print("Descarga cancelada.")
        return 1

    print(c_cyan("\n[*] Consultando ultima release oficial de ggml-org/llama.cpp..."))
    try:
        tag, assets = _fetch_latest_llama_release(timeout=20.0)
    except Exception as exc:
        print(c_red(f"[!] No se pudo consultar GitHub Releases ({exc})."))
        return 1
    print(c_green(f"[OK] Release detectada: {tag}"))
    if dry_run:
        for t in targets:
            lbl, dd, _k = TARGET_META[t]
            chosen = resolve_release_assets(assets, t)
            print(f"\n  [{t}] {lbl} -> {dd}")
            for a in chosen:
                dig = a.get("digest")
                dlbl = " [sha256 OK]" if dig and str(dig).startswith("sha256:") else " [sin digest]"
                print(f"    - {a['name']} ({a.get('size', 0)/1048576:.1f} MB){dlbl}")
        return 0

    ok_any = False
    state = load_runtime_state()
    state["update_check_failures"] = 0
    state["latest_known_tag"] = tag
    bmap = {"win": "vulkan", "win-cuda": "cuda", "linux": "vulkan", "linux-cuda": "cuda"}
    for t in targets:
        if t in TARGET_META and _install_target(tag, t, assets):
            ok_any = True
            state.setdefault("backend_failures", {})[bmap[t]] = 0
    save_runtime_state(state)
    return 0 if ok_any else 1


# ---------------------------------------------------------------------------
# Hardware real (CPU fisica/logica, RAM libre, GPUs via llama-bench)
# ---------------------------------------------------------------------------


def _detect_cpu_ram() -> Tuple[str, int, int, float, float]:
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
        out = _run_capture([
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


def _score_device(dev: DeviceInfo) -> float:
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
    out = _run_capture([probe, "--list-devices"], env=backend.env, timeout=20)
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
        dev.score = _score_device(dev)
        devices.append(dev)
    return devices


def detect_system() -> SystemInfo:
    backends = discover_backends()
    cpu_name, phys, log, rtot, rfree = _detect_cpu_ram()
    storage = _detect_storage(MODELS_DIR if MODELS_DIR.exists() else BASE_DIR)
    devs: List[DeviceInfo] = []
    for b in backends.values():
        devs.extend(_detect_devices_for_backend(b))
    devs.sort(key=lambda d: d.score, reverse=True)
    return SystemInfo(f"{platform.system()} {platform.release()}", platform.machine(), socket.gethostname(), cpu_name, phys, log, rtot, rfree, storage, backends, devs)


def compute_machine_id(si: SystemInfo) -> str:
    sig = sorted(f"{d.backend}:{d.name}:{d.total_mib}" for d in si.devices)
    return hashlib.sha256("|".join([platform.system(), si.os_arch, si.cpu_name, *sig]).encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Verificaciones previas (librerias Linux, driver CUDA, actualizaciones)
# ---------------------------------------------------------------------------


def _extract_build_num(text: str) -> int:
    m = re.search(r"\bb?(\d{4,6})\b", text or "")
    return int(m.group(1)) if m else 0


def _backend_src_dir(binfo: BackendInfo) -> Path:
    if IS_WINDOWS:
        return Path(binfo.bin_dir)
    cmap = {"cuda-custom": "linux-cuda-custom", "cuda": "linux-cuda", "rocm": "linux-rocm", "vulkan": "linux"}
    return BIN_DIR / cmap.get(binfo.name, "linux")


def _detect_installed_build(binfo: BackendInfo) -> int:
    vjson = _backend_src_dir(binfo) / ".version.json"
    if vjson.is_file():
        try:
            n = _extract_build_num(str(json.loads(vjson.read_text(encoding="utf-8")).get("tag", "")))
            if n:
                return n
        except Exception:
            pass
    if not IS_WINDOWS:
        for tp in sorted(_backend_src_dir(binfo).glob("*.tar.*")):
            m = re.search(r"llama-b(\d+)-", tp.name)
            if m:
                return int(m.group(1))
    if binfo.cli_path:
        m = re.search(r"build\s+(\d+)", _run_capture([binfo.cli_path, "--version"], env=binfo.env, timeout=8))
        if m:
            return int(m.group(1))
    return 0


def _detect_cuda_binary_major(binfo: BackendInfo) -> int:
    sd = _backend_src_dir(binfo)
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


def _check_cuda_driver(si: SystemInfo) -> Tuple[bool, str, str, int, str]:
    cb = si.backends.get("cuda") or si.backends.get("cuda-custom")
    if not cb:
        return True, "", "", 0, ""
    bm = _detect_cuda_binary_major(cb)
    if not shutil.which("nvidia-smi"):
        return (False, "", "", bm, "No se encontro nvidia-smi (driver NVIDIA ausente).") if bm else (True, "", "", 0, "")
    out = _run_capture(["nvidia-smi"], timeout=6)
    md = re.search(r"(?:Driver|KMD)\s+Version:\s*([0-9.]+)", out)
    mc = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", out)
    dv = md.group(1) if md else "desconocido"
    if not mc:
        return True, dv, "", bm, ""
    dm, dn = int(mc.group(1)), int(mc.group(2))
    if bm and dm < bm:
        return False, dv, f"{dm}.{dn}", bm, f"Driver NVIDIA {dv} soporta hasta CUDA {dm}.{dn}, pero binario requiere {bm}.x."
    return True, dv, f"{dm}.{dn}", bm, ""


def _check_linux_syslibs(si: SystemInfo) -> Tuple[bool, List[str], List[str], str]:
    if IS_WINDOWS or not shutil.which("ldd"):
        return True, [], [], ""
    sample = next((b for b in si.backends.values() if b.cli_path), None)
    if not sample or not sample.cli_path:
        return True, [], [], ""
    miss_req = list(dict.fromkeys(ln.strip().split()[0] for ln in _run_capture(["ldd", sample.cli_path], env=sample.env, timeout=8).splitlines() if "=> not found" in ln))
    miss_opt: List[str] = []
    vk = si.backends.get("vulkan")
    if vk and (Path(vk.bin_dir) / "libggml-vulkan.so").is_file():
        miss_opt = [ln.strip().split()[0] for ln in _run_capture(["ldd", str(Path(vk.bin_dir) / "libggml-vulkan.so")], env=vk.env, timeout=8).splitlines() if "=> not found" in ln and ln.strip().split()[0] not in miss_req]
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


def run_preflight_checks(si: SystemInfo, skip_update_check: bool = False, force_check: bool = False) -> PreflightReport:
    rep = PreflightReport()
    state = load_runtime_state()
    if force_check:
        state["update_check_failures"] = 0
        state["backend_failures"] = {}
        save_runtime_state(state)

    rep.syslib_ok, rep.missing_libs, rep.optional_missing_libs, rep.linux_install_hint = _check_linux_syslibs(si)
    rep.cuda_ok, rep.cuda_driver_ver, rep.cuda_driver_cuda, rep.cuda_bin_major, rep.cuda_warning = _check_cuda_driver(si)
    if not rep.cuda_ok:
        rep.degraded_backends["cuda"] = rep.cuda_warning
    for bn, cnt in state.get("backend_failures", {}).items():
        if int(cnt) >= MAX_CONSECUTIVE_FAILURES and bn in si.backends and bn not in rep.degraded_backends:
            rep.degraded_backends[bn] = f"fallo {cnt} veces seguidas (usa [6] para resetear)."

    for bn, bi in si.backends.items():
        num = _detect_installed_build(bi)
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
        tag, _assets = _fetch_latest_llama_release(timeout=3.5)
        lnum = _extract_build_num(tag)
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


# ---------------------------------------------------------------------------
# Inspector binario ligero de cabeceras GGUF (v2/v3)
# ---------------------------------------------------------------------------

_GGUF_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_str(f, max_keep: int = 8192) -> Optional[str]:
    raw = f.read(8)
    if len(raw) < 8:
        raise EOFError("EOF leyendo cadena GGUF")
    n = struct.unpack("<Q", raw)[0]
    if n <= max_keep:
        return f.read(n).decode("utf-8", errors="replace")
    f.seek(n, os.SEEK_CUR)
    return None


def _gguf_val(f, vt: int, keep: bool, is_tpl: bool = False) -> Any:
    fmt = _GGUF_FMTS.get(vt)
    if fmt:
        raw = f.read(struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep else None
    if vt == 8:
        return _gguf_str(f, max_keep=(65536 if is_tpl else 4096) if keep else 0)
    if vt == 9:
        at, cnt = struct.unpack("<IQ", f.read(12))
        afmt = _GGUF_FMTS.get(at)
        if afmt:
            f.seek(struct.calcsize(afmt) * cnt, os.SEEK_CUR)
        elif at == 8:
            for _ in range(cnt):
                _gguf_str(f, 0)
        else:
            for _ in range(cnt):
                _gguf_val(f, at, False)
        return None
    raise ValueError(f"Tipo GGUF desconocido: {vt}")


def _guess_quant(name: str) -> str:
    low = name.lower()
    for pat in ("tq2_0", "tq1_0", "mxfp4", "iq4_xs", "iq4_nl", "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq1_s", "iq1_m", "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q4_0", "q3_k_l", "q3_k_m", "q3_k_s", "q2_k_s", "q2_k", "bf16", "f16"):
        if pat in low:
            return pat.upper()
    return "desconocido"


def inspect_gguf(path: Path, rel_path: str, compat: Dict[str, Any]) -> ModelInfo:
    st = path.stat()
    info = ModelInfo(str(path), rel_path, st.st_size, round(st.st_size / (1024 ** 3), 2))
    ft_map = compat.get("file_type_map", {})
    want = ("block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length", "full_attention_interval", "expert_count")
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                info.parse_error, info.quant = "Cabecera GGUF invalida", _guess_quant(path.name)
                return info
            ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
            if ver not in (2, 3):
                info.parse_error = f"Version GGUF {ver} no soportada"
                return info
            for _ in range(n_kv):
                key = _gguf_str(f, 256)
                if key is None:
                    break
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vt = struct.unpack("<I", vt_raw)[0]
                is_tpl = key == "tokenizer.chat_template"
                keep = key.startswith(("general.", "prism.hadamard", "loyal.")) or is_tpl or any(key.endswith(s) for s in want)
                val = _gguf_val(f, vt, keep, is_tpl)
                if not keep or val is None:
                    continue
                if key == "general.architecture" and isinstance(val, str): info.arch = val
                elif key == "general.name" and isinstance(val, str): info.name = val
                elif key == "general.size_label" and isinstance(val, str): info.size_label = val
                elif key == "general.file_type" and isinstance(val, int): info.file_type = val
                elif key == "general.sampling.temp" and isinstance(val, (int, float)): info.embedded_sampling["temp"] = round(float(val), 4)
                elif key == "general.sampling.top_p" and isinstance(val, (int, float)): info.embedded_sampling["top_p"] = round(float(val), 4)
                elif key == "general.sampling.top_k" and isinstance(val, int): info.embedded_sampling["top_k"] = val
                elif key == "general.sampling.min_p" and isinstance(val, (int, float)): info.embedded_sampling["min_p"] = round(float(val), 4)
                elif key.startswith("prism.hadamard"): info.is_hadamard = True
                elif key.startswith("loyal."): info.is_loyal = True
                elif is_tpl and isinstance(val, str) and ("<think>" in val or "enable_thinking" in val): info.supports_thinking = True
                elif key.endswith(".block_count") and isinstance(val, int): info.block_count = val
                elif key.endswith(".context_length") and isinstance(val, int): info.context_length = val
                elif key.endswith(".embedding_length") and isinstance(val, int): info.embedding_length = val
                elif key.endswith(".attention.head_count") and isinstance(val, int): info.head_count = val
                elif key.endswith(".attention.head_count_kv") and isinstance(val, int): info.head_count_kv = val
                elif key.endswith(".attention.key_length") and isinstance(val, int): info.key_length = val
                elif key.endswith(".attention.value_length") and isinstance(val, int): info.value_length = val
                elif key.endswith(".full_attention_interval") and isinstance(val, int): info.full_attention_interval = max(1, val)
                elif key.endswith(".expert_count") and isinstance(val, int): info.expert_count = val
    except Exception as exc:
        info.parse_error = str(exc)

    info.quant = ft_map[str(info.file_type)] if (info.file_type is not None and str(info.file_type) in ft_map) else _guess_quant(path.name)
    if "loyal" in path.name.lower() or "loyal" in info.name.lower():
        info.is_loyal = True
    return info


def scan_models(compat: Dict[str, Any]) -> List[ModelInfo]:
    if not MODELS_DIR.is_dir():
        return []
    files = sorted(MODELS_DIR.rglob("*.gguf"), key=lambda p: p.name.lower())
    mmprojs = [p for p in files if "mmproj" in p.name.lower()]
    models: List[ModelInfo] = []
    for p in files:
        if "mmproj" in p.name.lower():
            continue
        mi = inspect_gguf(p, str(p.relative_to(MODELS_DIR)), compat)
        same_mm = [m for m in mmprojs if m.parent == p.parent]
        if len(same_mm) == 1:
            mi.mmproj_path = str(same_mm[0])
        models.append(mi)
    return models


# ---------------------------------------------------------------------------
# Motor de estimacion y construccion del plan de arranque
# ---------------------------------------------------------------------------


def model_cache_key(m: ModelInfo) -> str:
    return f"{m.rel_path}|{m.size_bytes}"


def get_rule(m: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    rules = compat.get("backend_rules", {})
    return rules.get(m.quant, rules.get("default", {"preferred_order": ["cuda", "vulkan", "cpu"], "warn_backends": {}, "reason": ""}))


def estimate_kv_gib(m: ModelInfo, ctx: int, kv_type: str, compat: Dict[str, Any]) -> float:
    b_el = float(compat.get("kv_bytes_per_elem", {}).get(kv_type, 2.0))
    layers = m.block_count or 32
    interval = max(1, m.full_attention_interval or 1)
    attn_layers = max(1, layers // interval)
    hc = m.head_count or 32
    hkv = m.head_count_kv or hc
    kd = m.key_length or ((m.embedding_length or 4096) // hc)
    vd = m.value_length or kd
    return (ctx * attn_layers * hkv * (kd + vd) * b_el / (1024 ** 3)) + (0.25 if interval > 1 else 0.0)


def estimate_vram_gib(m: ModelInfo, ctx: int, kv_type: str, compat: Dict[str, Any], margin_gib: Optional[float] = None) -> float:
    margin = margin_gib if margin_gib is not None else (0.9 if m.size_gib >= 4.0 else 0.6)
    return m.size_gib * 1.02 + estimate_kv_gib(m, ctx, kv_type, compat) + margin


def _dynamic_fit_target_mib(free_vram_gib: float) -> int:
    if free_vram_gib >= 12.0:
        return 1024
    if free_vram_gib >= 8.0:
        return 512
    return 256


def default_sampling(m: ModelInfo, compat: Dict[str, Any]) -> Dict[str, Any]:
    if m.embedded_sampling:
        return dict(m.embedded_sampling)
    if m.is_loyal:
        return {k: v for k, v in compat.get("sampling_presets", {}).get("loyal", {}).items() if k != "label"}
    return {}


def compute_fit_for_target(
    si: SystemInfo, m: ModelInfo, backend: str, dev: Optional[DeviceInfo], compat: Dict[str, Any], multi_devs: Optional[List[DeviceInfo]] = None
) -> Tuple[int, str, str, str, str, int, int, int, float, List[str]]:
    """Devuelve (ctx, kv, fa, ngl, badge, batch, ubatch, fit_target_mib, est_vram, warnings)."""
    max_native = m.context_length if m.context_length > 0 else 8192
    warn_map = get_rule(m, compat).get("warn_backends", {})
    warnings: List[str] = [warn_map[backend]] if backend in warn_map else []
    if backend == "cpu":
        if si.ram_free_gib >= 16 and m.size_gib <= si.ram_free_gib * 0.65:
            return min(8192, max_native), "f16", "auto", "0", "[Solo CPU]", 1024, 256, 0, 0.0, warnings
        if m.size_gib <= si.ram_free_gib * 0.80:
            return min(4096, max_native), "f16", "auto", "0", "[Solo CPU]", 1024, 256, 0, 0.0, warnings
        warnings.append("RAM libre limitada para ejecutar este modelo en CPU.")
        return 2048, "f16", "auto", "0", "[Justo RAM]", 1024, 256, 0, 0.0, warnings

    if multi_devs:
        free_total = sum(d.free_gib for d in multi_devs)
        modern = all(d.is_modern_gpu for d in multi_devs)
        fit_t = _dynamic_fit_target_mib(min(d.free_gib for d in multi_devs))
        if not modern:
            warnings.append("Una de las GPUs no soporta FP16/matrix cores; puede frenar la velocidad.")
        est = estimate_vram_gib(m, 8192, "f16", compat)
        if est <= free_total:
            return min(8192, max_native), "f16", ("on" if modern else "auto"), "all", "[Multi-GPU]", 2048, 512, fit_t, est, warnings
        return min(4096, max_native), "q8_0", "on", "auto", "[Multi-GPU Hibrido]", 1024, 256, fit_t, est, warnings

    assert dev is not None
    free_v = dev.free_gib
    fit_t = _dynamic_fit_target_mib(free_v)
    margin_g = (fit_t / 1024.0) + 0.15
    fa = "on" if dev.is_modern_gpu else "auto"
    bs, ubs = (2048, 512) if (free_v >= 6.0 and not dev.uma) else (1024, 256)
    for kv, badge in (("f16", "[GPU - Rapido]"), ("q8_0", "[GPU + KV8]")):
        for cand in (8192, 4096, 2048):
            if cand > max_native and max_native >= 2048:
                continue
            need = estimate_vram_gib(m, cand, kv, compat, margin_gib=margin_g)
            if need <= free_v:
                return cand, kv, ("on" if kv != "f16" else fa), "all", badge, bs, ubs, fit_t, round(need, 2), warnings
    if m.size_gib <= si.ram_free_gib * 0.80:
        c = 4096 if si.ram_free_gib >= 12 else 2048
        warnings.append(f"Excede VRAM libre de {dev.device_id} ({free_v:.1f} GiB); se usara modo hibrido (--fit).")
        return c, "q8_0", "on", "auto", "[Hibrido GPU+RAM]", bs, ubs, fit_t, round(estimate_vram_gib(m, c, "q8_0", compat, margin_gib=margin_g), 2), warnings
    warnings.append("Memoria muy justa; considera reducir contexto o cerrar apps.")
    return 2048, "q8_0", "on", "auto", "[Justo memoria]", 1024, 256, fit_t, round(estimate_vram_gib(m, 2048, "q8_0", compat, margin_gib=margin_g), 2), warnings


def build_plan(
    si: SystemInfo,
    m: ModelInfo,
    compat: Dict[str, Any],
    profile: Dict[str, Any],
    backend: Optional[str] = None,
    device: Optional[DeviceInfo] = None,
    multi_devs: Optional[List[DeviceInfo]] = None,
    mode: str = "browser",
    degraded: Optional[Dict[str, str]] = None,
) -> LaunchPlan:
    deg = degraded or {}
    manual_pick = backend is not None
    rule = get_rule(m, compat)
    reason = rule.get("reason", "")
    measured_tg = measured_pp = None
    extra_warns: List[str] = []

    if backend is None:
        bm = profile.get("benchmarks", {}).get(model_cache_key(m))
        if bm and bm.get("backend") not in deg:
            bb, bd = bm.get("backend"), bm.get("device_id")
            if bb == "cpu":
                backend, device = "cpu", None
                measured_tg, measured_pp = bm.get("tg_ts"), bm.get("pp_ts")
                reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s)."
            elif bb in si.backends:
                dm = next((d for d in si.devices if d.backend == bb and d.device_id == bd), None)
                if dm:
                    backend, device = bb, dm
                    measured_tg, measured_pp = bm.get("tg_ts"), bm.get("pp_ts")
                    reason = f"Ganador medido en este equipo ({measured_tg:.1f} t/s en {dm.device_id})."
        elif bm and bm.get("backend") in deg:
            extra_warns.append(f"Se omitio {bm['backend'].upper()}: {deg[bm['backend']]}")

    if backend is None:
        for bn in rule.get("preferred_order", ["cuda", "vulkan", "cpu"]):
            if bn == "cpu":
                backend, device = "cpu", None
                reason = "Solo CPU (no se detecto GPU compatible)."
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

    ctx, kv, fa, ngl, badge, bs, ubs, fit_t, est_v, warns = compute_fit_for_target(si, m, backend, device, compat, multi_devs)
    if manual_pick:
        target_lbl = ",".join(d.device_id for d in multi_devs) if multi_devs else (device.device_id if device else "CPU")
        reason = f"Seleccion manual: {target_lbl}."
        if device is not None and not device.is_modern_gpu and device.backend == "vulkan":
            warns.append(f"{device.device_id} ({device.name}) no tiene FP16 ni matrix cores; su velocidad en modelos grandes es fisicamente limitada.")
    elif device is not None and len([d for d in si.devices if d.backend == backend]) > 1 and not multi_devs:
        reason += f" GPU fijada en {device.device_id} (evita mezcla con GPUs mas lentas)."

    return LaunchPlan(
        model=m, backend=backend, device_id=device.device_id if device else None,
        multi_gpu_devices=[d.device_id for d in multi_devs] if multi_devs else [],
        mode=mode, ngl=ngl, use_fit=(backend != "cpu"), fit_target_mib=fit_t,
        ctx=ctx, kv_type=kv, flash_attn=fa, batch_size=bs, ubatch_size=ubs,
        threads=si.physical_cores, threads_batch=max(si.physical_cores, si.logical_threads),
        load_mode="none" if si.storage.is_removable_or_exfat else "auto",
        reasoning="off" if m.supports_thinking else "auto",
        sampling=default_sampling(m, compat),
        use_mmproj=bool(m.mmproj_path),
        fit_badge=badge, reason=reason.strip(), warnings=extra_warns + warns,
        est_vram_gib=est_v, measured_tg=measured_tg, measured_pp=measured_pp,
    )


def resolve_backend(si: SystemInfo, plan: LaunchPlan) -> Optional[BackendInfo]:
    if plan.backend == "cpu":
        for bn in ("vulkan", "cuda", "rocm", "cuda-custom"):
            if bn in si.backends:
                return si.backends[bn]
        return next(iter(si.backends.values()), None)
    return si.backends.get(plan.backend)


def find_free_port(preferred: int = 8080, tries: int = 20) -> int:
    for p in range(preferred, preferred + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


def build_command(si: SystemInfo, plan: LaunchPlan) -> Tuple[Optional[List[str]], Optional[BackendInfo]]:
    bi = resolve_backend(si, plan)
    if not bi:
        return None, None
    exe = bi.server_path if plan.mode in ("browser", "router") else bi.cli_path
    if not exe:
        return None, bi

    cmd = [exe]
    if plan.mode == "router":
        cmd += ["--models-dir", str(MODELS_DIR), "--models-max", "1"]
    else:
        cmd += ["-m", plan.model.path]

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

    cmd += ["-c", str(plan.ctx), "-b", str(plan.batch_size), "-ub", str(plan.ubatch_size), "-fa", plan.flash_attn, "-t", str(plan.threads), "-tb", str(plan.threads_batch), "-lm", plan.load_mode]
    if plan.kv_type and plan.kv_type != "f16":
        cmd += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]

    if plan.mode != "router":
        if plan.model.supports_thinking:
            if plan.reasoning == "off":
                cmd += ["--reasoning", "off"]
            elif plan.reasoning == "on":
                cmd += ["--reasoning", "on"]
            elif plan.reasoning == "budget":
                cmd += ["--reasoning", "on", "--reasoning-budget", str(plan.reasoning_budget if plan.reasoning_budget > 0 else 512)]
        if plan.spec_type and plan.spec_type != "none":
            cmd += ["--spec-type", plan.spec_type]
        if plan.use_mmproj and plan.model.mmproj_path:
            cmd += ["-mm", plan.model.mmproj_path]
        s = plan.sampling or {}
        for key, flag in (("temp", "--temp"), ("top_p", "--top-p"), ("top_k", "--top-k"), ("min_p", "--min-p"), ("presence_penalty", "--presence-penalty")):
            if key in s:
                cmd += [flag, str(s[key])]

    if plan.mode in ("browser", "router"):
        cmd += ["--host", plan.host, "--port", str(plan.port), "--jinja"]
        if plan.api_key:
            cmd += ["--api-key", plan.api_key]
    if plan.extra_args:
        cmd += plan.extra_args
    return cmd, bi


def fmt_cmd(cmd: List[str]) -> str:
    return " ".join(f'"{t}"' if (" " in t or "\t" in t) else t for t in cmd)


def _open_browser_when_ready(port: int, stop: threading.Event) -> None:
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 180.0
    while not stop.is_set() and time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as r:
                if r.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            pass
        stop.wait(0.6)


# ---------------------------------------------------------------------------
# Auto-Benchmark (llama-bench -o json)
# ---------------------------------------------------------------------------


def _run_single_bench(bi: BackendInfo, model_path: str, dev_id: Optional[str], ngl: int, fa: str, threads: int, load_mode: str, pp: int = 128, tg: int = 32) -> Optional[Tuple[float, float]]:
    if not bi.bench_path:
        return None
    cmd = [bi.bench_path, "-m", model_path, "-ngl", str(ngl), "-fa", fa, "-t", str(threads), "-lm", load_mode, "-p", str(pp), "-n", str(tg), "-r", "1", "-o", "json"]
    cmd += ["-dev", "none"] if dev_id is None else ["-dev", dev_id]
    env = os.environ.copy()
    env.update(bi.env)
    try:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=120, check=False)
        if p.returncode != 0:
            return None
        pp_ts = tg_ts = 0.0
        for row in json.loads(p.stdout):
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                pp_ts = float(row.get("avg_ts", 0.0))
            elif row.get("n_gen", 0) > 0:
                tg_ts = float(row.get("avg_ts", 0.0))
        return (round(pp_ts, 2), round(tg_ts, 2)) if (pp_ts or tg_ts) else None
    except Exception:
        return None


def run_auto_benchmark(si: SystemInfo, m: ModelInfo, machine_id: str, profile: Dict[str, Any], compat: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    print("\n" + c_cyan("=" * 66))
    print(c_cyan(f"  AUTO-BENCHMARK: {m.rel_path} ({m.short_desc})"))
    print(c_cyan("=" * 66))
    cands: List[Tuple[str, BackendInfo, Optional[DeviceInfo], int, str]] = []
    for d in si.devices:
        bi = si.backends.get(d.backend)
        if bi and bi.bench_path:
            cands.append((f"{bi.label} [{d.device_id}: {d.name}]", bi, d, 99, "on" if d.is_modern_gpu else "auto"))
    any_b = next((b for b in si.backends.values() if b.bench_path), None)
    if not cands and any_b:
        cands.append(("Solo CPU", any_b, None, 0, "auto"))
    elif any_b and input("\n¿Incluir tambien Solo CPU para comparar? (s/N): ").strip().lower() in ("s", "si", "y", "yes"):
        cands.append(("Solo CPU", any_b, None, 0, "auto"))
    if not cands:
        print(c_red("[!] No se encontro llama-bench."))
        return None

    lm = "none" if si.storage.is_removable_or_exfat else "auto"
    warn_map = get_rule(m, compat).get("warn_backends", {})
    results = []
    for label, bi, d, ngl, fa in cands:
        note = " (puede ser lento)" if (d and bi.name in warn_map) else ""
        print(f"\nMidiendo {c_bold(label)}{note}...")
        res = _run_single_bench(bi, m.path, d.device_id if d else None, ngl, fa, si.physical_cores, lm)
        if not res:
            print(c_yellow("  -> Omitido (error o timeout)."))
            continue
        pp_ts, tg_ts = res
        print(f"  -> Prompt: {c_green(f'{pp_ts:.1f} t/s')} | Generacion: {c_green(f'{tg_ts:.1f} t/s')}")
        results.append({"label": label, "backend": "cpu" if d is None else bi.name, "device_id": d.device_id if d else None, "device_name": d.name if d else "CPU", "fa": fa, "pp_ts": pp_ts, "tg_ts": tg_ts, "date": time.strftime("%Y-%m-%d %H:%M")})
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
    profile.setdefault("machine_id", machine_id)
    profile.setdefault("hostname", si.hostname)
    profile.setdefault("benchmarks", {})[model_cache_key(m)] = results[0]
    if save_profile(machine_id, profile):
        print(c_green(f"\n[OK] Ganador guardado en config/profiles/{machine_id}.json"))
    return results[0]


# ---------------------------------------------------------------------------
# Interfaz guiada (intuitiva + seleccion explicita de GPU + avanzada)
# ---------------------------------------------------------------------------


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


def choose_model(si: SystemInfo, models: List[ModelInfo], compat: Dict[str, Any], profile: Dict[str, Any], degraded: Dict[str, str]) -> ModelInfo:
    print("\n" + c_cyan("=== PASO 1 / 3: ELIGE UN MODELO ==="))
    for i, m in enumerate(models):
        rec = build_plan(si, m, compat, profile, degraded=degraded)
        b_col = c_green(rec.fit_badge) if "Rapido" in rec.fit_badge else (c_yellow(rec.fit_badge) if ("KV8" in rec.fit_badge or "Hibrido" in rec.fit_badge) else c_dim(rec.fit_badge))
        spd = c_green(f" [{rec.measured_tg:.1f} t/s medido]") if rec.measured_tg else ""
        mm = " +Vision" if m.mmproj_path else ""
        print(f"  [{i}] {m.rel_path} ({m.short_desc}, {m.size_gib:.2f} GiB{mm}) {b_col}{spd}")
    raw = input("\nNumero del modelo (Enter = [0]): ").strip()
    if raw == "":
        return models[0]
    if raw.isdigit() and 0 <= int(raw) < len(models):
        return models[int(raw)]
    print(c_red("Seleccion invalida."))
    sys.exit(1)


def choose_gpu_and_engine(si: SystemInfo, m: ModelInfo, compat: Dict[str, Any], profile: Dict[str, Any], degraded: Dict[str, str]) -> LaunchPlan:
    rec = build_plan(si, m, compat, profile, degraded=degraded)
    warn_map = get_rule(m, compat).get("warn_backends", {})
    print("\n" + c_cyan(f"=== PASO 2 / 3: ¿CON QUE GRAFICA / MOTOR ARRANCAR ({m.short_desc})? ==="))

    # Construir opciones claras poniendo la recomendada en [Enter]
    options: List[Tuple[str, str, Optional[DeviceInfo], Optional[List[DeviceInfo]]]] = []
    rec_key = (rec.backend, rec.device_id)
    for d in si.devices:
        tags = []
        if d.caps_label():
            tags.append(d.caps_label())
        if d.backend in degraded:
            tags.append("DEGRADADO")
        if d.backend in warn_map:
            tags.append("AVISO: lento con " + m.quant)
        if not d.is_modern_gpu and d.backend == "vulkan":
            tags.append("mas lenta")
        t_str = f" [{' | '.join(tags)}]" if tags else ""
        lbl = f"{d.device_id:<7} - {d.name} ({d.free_gib:.1f}/{d.total_gib:.1f} GiB libres, {d.backend.upper()}){t_str}"
        if (d.backend, d.device_id) != rec_key:
            options.append((lbl, d.backend, d, None))

    vk_devs = [d for d in si.devices if d.backend == "vulkan"]
    if len(vk_devs) >= 2:
        names = " + ".join(d.device_id for d in vk_devs)
        slow = any(not d.is_modern_gpu for d in vk_devs)
        warn_s = " [AVISO: limitada por la GPU mas lenta]" if slow else ""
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
        return build_plan(si, m, compat, profile, backend=b, device=d, multi_devs=mdevs, degraded=degraded)
    print(c_yellow("Opcion no valida; usando la recomendada."))
    return rec


def apply_quick_profile(si: SystemInfo, plan: LaunchPlan, compat: Dict[str, Any]) -> None:
    presets = compat.get("sampling_presets", {})
    print("\n" + c_cyan("--- Perfiles rapidos ---"))
    print("  [A] Chat rapido / diario   (ajusta ctx sin desbordar VRAM, thinking off)")
    print("  [B] Programacion / codigo  (temp 0.2, ngram-cache, preciso)")
    print("  [C] Textos largos / docs   (ctx 16384-32768, kv q8_0, fa on)")
    print("  [D] Razonamiento profundo  (thinking budget 1024 / on)")
    print("  [E] Ahorro max de memoria  (ctx 2048, kv q4_0, fa on)")
    print("  [F] Modo Router web        (cambia entre modelos en web sin reiniciar)")
    print("  [G] Acceso en red (LAN)    (0.0.0.0 + API key opcional)")
    p = input("\nElige perfil (Enter = cancelar): ").strip().upper()
    cur_dev = next((d for d in si.devices if d.backend == plan.backend and d.device_id == plan.device_id), None)
    if p == "A":
        plan.profile_label = "Chat rapido"
        target_ctx = min(8192, plan.model.context_length or 8192)
        if cur_dev is not None:
            margin_g = (plan.fit_target_mib / 1024.0) + 0.15
            if estimate_vram_gib(plan.model, target_ctx, plan.kv_type, compat, margin_gib=margin_g) <= cur_dev.free_gib:
                plan.ctx = target_ctx
            else:
                plan.ctx = min(plan.ctx, 2048 if cur_dev.free_gib < 8.0 else 4096)
                print(c_yellow(f"  [AVISO] Contexto mantenido en {plan.ctx} para no expulsar mas capas de {cur_dev.device_id}."))
        else:
            plan.ctx = min(plan.ctx, target_ctx)
        plan.reasoning = "off" if plan.model.supports_thinking else "auto"
        plan.spec_type = "none"
        if not plan.model.is_loyal:
            plan.sampling = {k: v for k, v in presets.get("chat", {}).items() if k != "label"}
    elif p == "B":
        plan.profile_label = "Codigo"
        plan.sampling = {k: v for k, v in presets.get("coding", {"temp": 0.2, "top_p": 0.9, "top_k": 20}).items() if k != "label"}
        plan.spec_type = "ngram-cache"
    elif p == "C":
        plan.profile_label = "Textos largos"
        new_ctx = min(16384, plan.model.context_length or 16384)
        plan.ctx, plan.kv_type, plan.flash_attn = new_ctx, "q8_0", "on"
        if cur_dev is not None and estimate_vram_gib(plan.model, new_ctx, "q8_0", compat) > cur_dev.free_gib:
            plan.ngl = "auto"
            print(c_yellow(f"  [AVISO] {new_ctx} tokens superan la VRAM libre de {cur_dev.device_id}; se usara modo hibrido (--fit)."))
    elif p == "D":
        plan.profile_label = "Razonamiento"
        if plan.model.supports_thinking:
            b = input("  Limite tokens thinking (Enter = 1024, 0 = sin limite): ").strip()
            if b == "0":
                plan.reasoning, plan.reasoning_budget = "on", -1
            else:
                plan.reasoning = "budget"
                plan.reasoning_budget = int(b) if b.isdigit() and int(b) > 0 else 1024
        else:
            print(c_dim("  (Este modelo no indica soporte nativo de <think>.)"))
    elif p == "E":
        plan.profile_label = "Ahorro memoria"
        plan.ctx, plan.kv_type, plan.flash_attn = 2048, "q4_0", "on"
    elif p == "F":
        plan.profile_label, plan.mode = "Router multi-modelo", "router"
    elif p == "G":
        plan.profile_label, plan.mode, plan.host = "Red local (LAN)", "browser", "0.0.0.0"
        if input("  ¿Generar API key aleatoria? (S/n): ").strip().lower() not in ("n", "no"):
            plan.api_key = "ai-" + secrets.token_urlsafe(12)
            print(c_green(f"  [OK] API key generada: {plan.api_key}"))


def print_plan_summary(plan: LaunchPlan) -> None:
    dev_str = ",".join(plan.multi_gpu_devices) if plan.multi_gpu_devices else (plan.device_id or "CPU")
    mode_lbl = {"browser": "Navegador + API", "cli": "Terminal", "router": "Router multi-modelo"}.get(plan.mode, plan.mode)
    print(f"  Modo/Perfil : {mode_lbl} | {plan.profile_label}")
    print(f"  Motor/GPU   : {c_green(plan.backend.upper())} -> {dev_str} ({plan.fit_badge})")
    print(f"  Ajustes     : ngl={plan.ngl} | ctx={plan.ctx} | kv={plan.kv_type} | fa={plan.flash_attn} | b={plan.batch_size}/{plan.ubatch_size} | -t {plan.threads}/{plan.threads_batch} | lm={plan.load_mode}")
    if plan.model.supports_thinking and plan.mode != "router":
        th = f"budget {plan.reasoning_budget}" if plan.reasoning == "budget" else plan.reasoning
        print(f"  Thinking    : {th}" + (f" | spec={plan.spec_type}" if plan.spec_type != "none" else ""))
    if plan.mode in ("browser", "router"):
        print(f"  Red         : {plan.host}:{plan.port}" + (" | API key activa" if plan.api_key else ""))
    if plan.reason:
        print(f"  Motivo      : {c_dim(plan.reason)}")
    for w in plan.warnings:
        print(f"  {c_yellow('[AVISO]')}     : {c_yellow(w)}")


def run_advanced_editor(si: SystemInfo, plan: LaunchPlan) -> None:
    while True:
        cmd, _ = build_command(si, plan)
        print("\n" + c_cyan("--- AJUSTES AVANZADOS (Enter vacio = volver y listo) ---"))
        print(f"  [1] Modo            : {plan.mode} (browser / cli / router)")
        print(f"  [2] Capas GPU (-ngl): {plan.ngl} | fit-target={plan.fit_target_mib} MiB")
        print(f"  [3] Contexto (-c)   : {plan.ctx} | KV={plan.kv_type} | FA={plan.flash_attn}")
        print(f"  [4] Batch/uBatch    : -b {plan.batch_size} -ub {plan.ubatch_size}")
        print(f"  [5] Hilos CPU       : -t {plan.threads} -tb {plan.threads_batch} (fisicos: {si.physical_cores})")
        print(f"  [6] Carga (-lm)     : {plan.load_mode} (none=USB/exFAT, auto=SSD, mmap, dio, mlock)")
        print(f"  [7] Thinking        : {plan.reasoning} (off / budget / on) | budget={plan.reasoning_budget}")
        print(f"  [8] Muestreo        : {plan.sampling or '(por defecto del modelo)'}")
        print(f"  [9] Especulativo    : {plan.spec_type} (none / ngram-cache / ngram-simple)")
        print(f"  [R] Red / API       : host={plan.host} port={plan.port} key={'si' if plan.api_key else 'no'} auto-web={'si' if plan.open_browser else 'no'}")
        if plan.model.mmproj_path:
            print(f"  [V] Vision (mmproj) : {'activada' if plan.use_mmproj else 'desactivada'}")
        print(f"  [X] Args extra      : {' '.join(plan.extra_args) if plan.extra_args else '(ninguno)'}")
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
            ft = input(f"  --fit-target MiB (Enter={plan.fit_target_mib}): ").strip()
            if ft.isdigit(): plan.fit_target_mib = int(ft)
        elif k == "3":
            cv = input(f"  Contexto (2048/4096/8192/16384/32768..., Enter={plan.ctx}): ").strip()
            if cv.isdigit() and int(cv) >= 512: plan.ctx = int(cv)
            kv = input(f"  KV cache (f16/bf16/q8_0/q5_0/q4_0/f8_e4m3, Enter={plan.kv_type}): ").strip().lower()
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
            if tv.isdigit() and int(tv) >= 1: plan.threads = int(tv)
            if tb.isdigit() and int(tb) >= 1: plan.threads_batch = int(tb)
        elif k == "6":
            lm = input(f"  -lm (none/auto/mmap/dio/mlock/mmap+mlock, Enter={plan.load_mode}): ").strip().lower()
            if lm in ("none", "auto", "mmap", "dio", "mlock", "mmap+mlock"): plan.load_mode = lm
        elif k == "7":
            th = input("  Thinking (off/budget/on): ").strip().lower()
            if th in ("off", "budget", "on"): plan.reasoning = th
            if plan.reasoning == "budget":
                bg = input(f"  Budget tokens (Enter={plan.reasoning_budget if plan.reasoning_budget > 0 else 512}): ").strip()
                plan.reasoning_budget = int(bg) if bg.isdigit() and int(bg) > 0 else 512
        elif k == "8":
            for sk in ("temp", "top_p", "top_k", "min_p", "presence_penalty"):
                val = input(f"  {sk} (Enter=mantener {plan.sampling.get(sk, 'unset')}): ").strip()
                if val:
                    try: plan.sampling[sk] = int(val) if sk == "top_k" else float(val)
                    except ValueError: pass
        elif k == "9":
            sp = input("  --spec-type (none/ngram-cache/ngram-simple): ").strip().lower()
            if sp in ("none", "ngram-cache", "ngram-simple"): plan.spec_type = sp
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


def execute_plan(si: SystemInfo, plan: LaunchPlan, dry_run: bool = False) -> int:
    if plan.mode in ("browser", "router"):
        fp = find_free_port(plan.port)
        if fp != plan.port:
            print(c_yellow(f"[AVISO] Puerto {plan.port} ocupado; usando {fp}."))
            plan.port = fp
    cmd, bi = build_command(si, plan)
    if not cmd or not bi:
        print(c_red(f"[!] Falta ejecutable para '{plan.backend}' en modo '{plan.mode}'."))
        return 1

    print("\n" + c_cyan("=" * 66))
    print_plan_summary(plan)
    print(f"  Comando     : {c_dim(fmt_cmd(cmd))}")
    if plan.backend == "vulkan":
        print(c_dim("  Nota        : La primera respuesta en Vulkan puede tardar un poco mientras compila shaders."))
    if plan.mode in ("browser", "router"):
        print(f"  Web / API   : {c_yellow(f'http://127.0.0.1:{plan.port}')}")
    print(c_cyan("=" * 66) + "\n")
    if dry_run:
        return 0

    env = os.environ.copy()
    env.update(bi.env)
    stop = threading.Event()
    th = None
    if plan.mode in ("browser", "router") and plan.open_browser:
        th = threading.Thread(target=_open_browser_when_ready, args=(plan.port, stop), daemon=True)
        th.start()
    try:
        return subprocess.run(cmd, env=env, check=False).returncode
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
        return 0
    finally:
        stop.set()
        if th:
            th.join(timeout=0.5)


def print_inspect(si: SystemInfo, models: List[ModelInfo], compat: Dict[str, Any], profile: Dict[str, Any], as_json: bool, preflight: PreflightReport) -> None:
    if as_json:
        payload = {"system": asdict(si), "preflight": asdict(preflight), "models": []}
        for m in models:
            rec = build_plan(si, m, compat, profile, degraded=preflight.degraded_backends)
            cmd, _ = build_command(si, rec)
            payload["models"].append({"model": asdict(m), "recommendation": {"backend": rec.backend, "device_id": rec.device_id, "ctx": rec.ctx, "kv_type": rec.kv_type, "flash_attn": rec.flash_attn, "load_mode": rec.load_mode, "reasoning": rec.reasoning, "fit_badge": rec.fit_badge, "reason": rec.reason, "warnings": rec.warnings, "command": cmd}})
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    print_header(si, preflight)
    print("\n" + c_cyan("=== MODELOS Y RECOMENDACION AUTOMATICA ==="))
    for i, m in enumerate(models):
        rec = build_plan(si, m, compat, profile, degraded=preflight.degraded_backends)
        cmd, _ = build_command(si, rec)
        print(f"\n[{i}] {m.rel_path} ({m.short_desc}, {m.size_gib:.2f} GiB | arch={m.arch} | ctx_nativo={m.context_length} | thinking={m.supports_thinking})")
        print_plan_summary(rec)
        if cmd:
            print(f"  Cmd browser : {c_dim(fmt_cmd(cmd))}")


# ---------------------------------------------------------------------------
# Entrada principal
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable-AI-USB (launch_server): lanzador dinamico para llama.cpp")
    ap.add_argument("--inspect", action="store_true", help="Mostrar analisis de hardware, verificaciones y comandos")
    ap.add_argument("--json", action="store_true", help="Con --inspect, salida en JSON")
    ap.add_argument("--check-env", action="store_true", help="Verificar Python, venv y requirements.txt")
    ap.add_argument("--force-venv", action="store_true", help="Crear/usar venv aunque requirements.txt este vacio")
    ap.add_argument("--setup", action="store_true", help="Descargar o actualizar binarios portables en bin/")
    ap.add_argument("--setup-targets", type=str, default=None, help="Con --setup: win,win-cuda,linux,linux-cuda")
    ap.add_argument("--setup-dry-run", action="store_true", help="Mostrar que se descargaria (con SHA-256) sin bajar")
    ap.add_argument("--skip-update-check", action="store_true", help="Omitir comprobacion de actualizaciones en GitHub")
    ap.add_argument("--force-check", action="store_true", help="Resetear contadores de fallos y re-verificar")
    ap.add_argument("--dry-run", action="store_true", help="Mostrar comando final sin ejecutar llama.cpp")
    ap.add_argument("--model", type=str, default=None, help="Indice o subcadena del modelo")
    ap.add_argument("--mode", choices=["browser", "cli", "router"], default=None, help="Modo directo")
    return ap.parse_args()


def main() -> int:
    setup_console()
    args = parse_args()
    env_rc = ensure_venv_and_deps(force_venv=args.force_venv, check_only=args.check_env)
    if env_rc is not None:
        return env_rc
    if args.setup or args.setup_dry_run:
        tlist = [t.strip().lower() for t in args.setup_targets.split(",") if t.strip()] if args.setup_targets else (["win", "win-cuda", "linux", "linux-cuda"] if args.setup_dry_run else None)
        return run_binary_setup(targets=tlist, dry_run=args.setup_dry_run)

    compat = load_compat()
    si = detect_system()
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
        print("  Copia tus modelos .gguf dentro de 'modelos/' (ver modelos/LEEME.md) y vuelve a arrancar.")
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
        plan = build_plan(si, sel, compat, profile, mode=args.mode or "browser", degraded=preflight.degraded_backends)
        rc = execute_plan(si, plan, dry_run=args.dry_run)
        if not args.dry_run:
            record_backend_result(plan.backend, rc == 0)
        return rc

    # Flujo interactivo: 1) Modelo -> 2) Grafica/Motor -> 3) Modo/Perfil/Avanzado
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

    model = choose_model(si, models, compat, profile, preflight.degraded_backends)
    plan = choose_gpu_and_engine(si, model, compat, profile, preflight.degraded_backends)

    while True:
        print("\n" + c_cyan(f"=== PASO 3 / 3: MODO Y PERFIL PARA {model.rel_path} ==="))
        print_plan_summary(plan)
        print()
        print(c_green("  [Enter] Arrancar en NAVEGADOR     (Web UI + API local)"))
        print("  [1]     Arrancar en TERMINAL      (chat ligero en consola)")
        print("  [2]     Cambiar perfil rapido     (rapido / codigo / textos largos / thinking / router / LAN)")
        print("  [3]     Auto-Benchmark            (mide todas tus GPUs reales y guarda la mejor)")
        print("  [4]     Ajustes avanzados         (ngl, ctx, KV, FA, batch, hilos, lm, muestreo, red, extra)")
        print("  [5]     Actualizar llama.cpp      (descarga/organiza bin/ con SHA-256)")
        print("  [6]     Re-verificar entorno      (resetea contadores y revisa libs/CUDA/red)")
        print("  [G]     Cambiar de grafica/motor  (volver al Paso 2)")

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
            continue
        elif ch == "3":
            if run_auto_benchmark(si, model, machine_id, profile, compat):
                plan = build_plan(si, model, compat, profile, degraded=preflight.degraded_backends)
            input("\nPulsa Enter para continuar...")
            continue
        elif ch == "4":
            run_advanced_editor(si, plan)
            continue
        elif ch == "5":
            run_binary_setup()
            si = detect_system()
            preflight = run_preflight_checks(si, skip_update_check=True)
            plan = build_plan(si, model, compat, profile, degraded=preflight.degraded_backends)
            print_header(si, preflight)
            continue
        elif ch == "6":
            si = detect_system()
            preflight = run_preflight_checks(si, force_check=True)
            plan = build_plan(si, model, compat, profile, degraded=preflight.degraded_backends)
            print_header(si, preflight)
            continue
        elif ch == "G":
            plan = choose_gpu_and_engine(si, model, compat, profile, preflight.degraded_backends)
            continue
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
            plan = build_plan(si, model, compat, profile, backend=fb, device=fb_dev[0] if fb_dev else None, mode=plan.mode)
            rc = execute_plan(si, plan, dry_run=False)
            record_backend_result(plan.backend, rc == 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
