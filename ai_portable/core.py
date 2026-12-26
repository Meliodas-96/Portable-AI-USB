"""Rutas, consola, colores ANSI, JSON y utilidades compartidas."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

IS_WINDOWS = os.name == "nt"
BASE_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = BASE_DIR / "bin"
MODELS_DIR = BASE_DIR / "modelos"
CONFIG_DIR = BASE_DIR / "config"
COMPAT_PATH = CONFIG_DIR / "compat.json"
PROFILES_DIR = CONFIG_DIR / "profiles"
PRESETS_DIR = CONFIG_DIR / "presets"
LOGS_DIR = BASE_DIR / "logs"
LAST_LOG_PATH = LOGS_DIR / "last_run.log"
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

USE_COLOR = sys.stdout.isatty()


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


def run_capture(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 15) -> str:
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


def dir_free_gib(path: Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / (1024 ** 3)
    except Exception:
        return 0.0


def ensure_exec(path: Optional[Path]) -> None:
    if path and path.is_file() and not IS_WINDOWS:
        try:
            path.chmod(path.stat().st_mode | 0o111)
        except Exception:
            pass


def find_exec(root: Path, name: str) -> Optional[Path]:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


def host_arch_tag() -> str:
    return "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"


def load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.is_file():
        return dict(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for k, v in default.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return dict(default)


def save_json(path: Path, data: Dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return True
    except Exception:
        return False


def load_compat() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "schema_version": 2,
        "backend_rules": {
            "TQ2_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "max_build_for_warn": 13500,
                "warn_backends": {"cuda": "En builds antiguas (<= b13500), CUDA puede caer a CPU con TQ2_0."},
                "reason": "Cuantizacion ternaria TQ2_0: en builds nuevas CUDA puede igualar o superar a Vulkan (prueba [3]).",
            },
            "TQ1_0": {
                "preferred_order": ["cuda-custom", "vulkan", "rocm", "cpu", "cuda"],
                "max_build_for_warn": 13500,
                "warn_backends": {"cuda": "En builds antiguas, CUDA puede caer a CPU con TQ1_0."},
                "reason": "Cuantizacion ternaria TQ1_0: se prioriza fork parcheado o Vulkan.",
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


def load_runtime_state() -> Dict[str, Any]:
    return load_json(RUNTIME_STATE_PATH, {
        "update_check_failures": 0, "last_update_check": "",
        "latest_known_tag": "", "backend_failures": {},
    })


def save_runtime_state(state: Dict[str, Any]) -> None:
    save_json(RUNTIME_STATE_PATH, state)


def record_backend_result(backend_name: str, succeeded: bool) -> int:
    state = load_runtime_state()
    bf = state.setdefault("backend_failures", {})
    bf[backend_name] = 0 if succeeded else int(bf.get(backend_name, 0)) + 1
    save_runtime_state(state)
    return int(bf[backend_name])


def load_profile(machine_id: str) -> Dict[str, Any]:
    return load_json(PROFILES_DIR / f"{machine_id}.json", {"machine_id": machine_id, "benchmarks": {}})


def save_profile(machine_id: str, data: Dict[str, Any]) -> bool:
    return save_json(PROFILES_DIR / f"{machine_id}.json", data)


def write_last_run_log(cmd: List[str], returncode: int, stderr_tail: str, note: str = "") -> None:
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        content = [
            f"returncode: {returncode}",
            f"note: {note}" if note else "",
            f"command: {' '.join(cmd)}",
            "--- stderr/output tail ---",
            stderr_tail.strip(),
        ]
        LAST_LOG_PATH.write_text("\n".join(x for x in content if x != "") + "\n", encoding="utf-8")
    except Exception:
        pass
