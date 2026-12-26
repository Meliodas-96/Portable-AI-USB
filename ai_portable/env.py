"""Deteccion de almacenamiento (USB/exFAT vs local) y gestion inteligente de venv."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .core import BASE_DIR, IS_WINDOWS, REQUIREMENTS_PATH, c_cyan, c_dim, c_green, c_red, c_yellow, run_capture
from .models import StorageInfo


def detect_storage(target_path: Path) -> StorageInfo:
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
            lines = run_capture(["df", "-T", str(target_path)], timeout=5).strip().splitlines()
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
    return run_capture([str(vpy), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"], timeout=10).strip() == cur


def resolve_venv_dir() -> Tuple[Path, str]:
    manual = BASE_DIR / ".venv"
    if _is_valid_venv(manual):
        return manual, "venv local existente (.venv)"
    st = detect_storage(BASE_DIR)
    if IS_WINDOWS:
        note = "venv en directorio actual (.venv-win, --copies en exFAT/USB)" if st.is_removable_or_exfat else "venv en directorio actual (.venv-win)"
        return BASE_DIR / ".venv-win", note
    if st.is_removable_or_exfat or st.filesystem.lower() in ("exfat", "vfat", "msdos", "fat32", "ntfs", "fuseblk", "9p"):
        cd = Path.home() / ".cache" / "ai-portable" / "venv-linux"
        return cd, f"cache local ({cd}) porque {BASE_DIR} usa {st.filesystem}"
    return BASE_DIR / ".venv-linux", "venv en directorio actual (.venv-linux)"


def ensure_venv_and_deps(entry_script: Path, force_venv: bool = False, check_only: bool = False) -> Optional[int]:
    reqs = _read_requirements()
    py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    venv_dir, venv_reason = resolve_venv_dir()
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
        st = detect_storage(venv_dir.parent if venv_dir.parent.exists() else BASE_DIR)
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
        return subprocess.run([str(vpy), str(entry_script.resolve()), *sys.argv[1:]], env=env, check=False).returncode
    return None
