"""Gestion portable de binarios llama.cpp (descarga SHA-256, extraccion segura en /tmp)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .core import (
    BIN_DIR, IS_WINDOWS, LLAMA_RELEASES_API, TARGET_META, TMP_LINUX_ROOT,
    c_cyan, c_green, c_red, c_yellow, dir_free_gib, ensure_exec, find_exec,
    host_arch_tag, load_runtime_state, run_capture, save_json, save_runtime_state,
)
from .models import BackendInfo


def backend_src_dir(binfo: BackendInfo) -> Path:
    if IS_WINDOWS:
        return Path(binfo.bin_dir)
    cmap = {"cuda-custom": "linux-cuda-custom", "cuda": "linux-cuda", "rocm": "linux-rocm", "vulkan": "linux"}
    return BIN_DIR / cmap.get(binfo.name, "linux")


def extract_build_num(text: str) -> int:
    m = re.search(r"\bb?(\d{4,6})\b", text or "")
    return int(m.group(1)) if m else 0


def detect_installed_build(binfo: BackendInfo) -> int:
    vjson = backend_src_dir(binfo) / ".version.json"
    if vjson.is_file():
        try:
            n = extract_build_num(str(json.loads(vjson.read_text(encoding="utf-8")).get("tag", "")))
            if n:
                return n
        except Exception:
            pass
    if not IS_WINDOWS:
        for tp in sorted(backend_src_dir(binfo).glob("*.tar.*")):
            m = re.search(r"llama-b(\d+)-", tp.name)
            if m:
                return int(m.group(1))
    if binfo.cli_path:
        m = re.search(r"build\s+(\d+)", run_capture([binfo.cli_path, "--version"], env=binfo.env, timeout=8))
        if m:
            return int(m.group(1))
    return 0


def prepare_linux_tarballs(backend_name: str, src_dir: Path) -> Optional[Path]:
    tarballs = sorted(list(src_dir.glob("*.tar.gz")) + list(src_dir.glob("*.tgz")))
    if not tarballs:
        cli = find_exec(src_dir, "llama-cli")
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
                cli = find_exec(extract_root, "llama-cli")
                if cli:
                    return cli.parent
        except Exception:
            pass

    needed_gib = max(0.25, (total_bytes / (1024 ** 3)) * 3.5)
    free_gib = dir_free_gib(TMP_LINUX_ROOT.parent)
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
        cli = find_exec(extract_root, "llama-cli")
        if not cli:
            print(c_red(f"[!] No se encontro llama-cli en {src_dir.name}."))
            return None
        bdir = cli.parent
        for exe_name in ("llama-cli", "llama-server", "llama-bench", "llama-fit-params"):
            ensure_exec(bdir / exe_name)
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
            bdir = prepare_linux_tarballs(name, src_dir)
            if not bdir:
                continue
            cli, srv, bch = bdir / "llama-cli", bdir / "llama-server", bdir / "llama-bench"
            if cli.is_file() or srv.is_file():
                prev = os.environ.get("LD_LIBRARY_PATH", "")
                ld = f"{bdir}:{prev}" if prev else str(bdir)
                backends[name] = BackendInfo(name, label, str(bdir), str(cli) if cli.is_file() else None, str(srv) if srv.is_file() else None, str(bch) if bch.is_file() else None, {"LD_LIBRARY_PATH": ld})
    return backends


def fetch_latest_llama_release(timeout: float = 20.0) -> Tuple[str, List[Dict[str, Any]]]:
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
    arch = host_arch_tag()
    if target == "win":
        return [a for a in assets if re.match(r"^llama-b\d+-bin-win-vulkan-x64\.zip$", a.get("name", ""))][:1]
    if target == "win-cuda":
        return _pick_cuda_pair(assets, r"^llama-b\d+-bin-win-cuda-(\d+\.\d+)-x64\.zip$", r"^cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$")
    if target == "linux":
        return [a for a in assets if re.match(rf"^llama-b\d+-bin-ubuntu-vulkan-{arch}\.tar\.gz$", a.get("name", ""))][:1]
    if target == "linux-cuda":
        return _pick_cuda_pair(assets, rf"^llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$", rf"^cudart-llama-b\d+-bin-ubuntu-cuda-(\d+\.\d+)-{arch}\.tar\.gz$")
    return []


def download_file_verified(
    url: str,
    dest: Path,
    expected_size: int = 0,
    expected_digest: Optional[str] = None,
    max_retries: int = 3,
    headers: Optional[Dict[str, str]] = None,
) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    want_sha = expected_digest.split(":", 1)[1].strip().lower() if (expected_digest and expected_digest.lower().startswith("sha256:")) else None
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        downloaded, last_print, hasher = 0, 0.0, hashlib.sha256()
        try:
            req_headers = {"User-Agent": "Portable-AI-USB"}
            if headers:
                req_headers.update(headers)
            req = urllib.request.Request(url, headers=req_headers)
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


def extract_zip_flat(zip_path: Path, dest_dir: Path) -> None:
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
    free_gib = dir_free_gib(dest_dir)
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
                download_file_verified(a["browser_download_url"], zp, int(a.get("size", 0)), a.get("digest"))
                print(f"    Extrayendo {a['name']}...")
                extract_zip_flat(zp, stage)
                zp.unlink()
            if not (stage / "llama-cli.exe").is_file() and not (stage / "llama-server.exe").is_file():
                raise RuntimeError("No se encontro llama-cli.exe tras extraer.")
            for old in list(dest_dir.iterdir()):
                if old.name == ".gitkeep":
                    continue
                shutil.rmtree(old) if old.is_dir() else old.unlink()
            for item in list(stage.iterdir()):
                shutil.move(str(item), str(dest_dir / item.name))
            save_json(dest_dir / ".version.json", {"tag": tag, "assets": [a["name"] for a in chosen], "date": time.strftime("%Y-%m-%d %H:%M")})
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
                download_file_verified(a["browser_download_url"], dest_dir / a["name"], int(a.get("size", 0)), a.get("digest"))
                names.append(a["name"])
            for old in list(dest_dir.iterdir()):
                if old.name not in names and old.name not in (".gitkeep", ".version.json") and old.name.endswith((".tar.gz", ".tgz")):
                    old.unlink()
            save_json(dest_dir / ".version.json", {"tag": tag, "assets": names, "date": time.strftime("%Y-%m-%d %H:%M")})
            print(c_green(f"[OK] {label} guardado en {dest_dir} (se extrae en /tmp al arrancar)"))
            return True
        except Exception as exc:
            print(c_red(f"[!] Error instalando {label}: {exc}"))
            return False


def _has_nvidia_hint() -> bool:
    return bool(shutil.which("nvidia-smi") and run_capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=5).strip())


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
        tag, assets = fetch_latest_llama_release(timeout=20.0)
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
