"""Descargador guiado opcional de modelos GGUF desde Hugging Face (stdlib, filtrado por VRAM/RAM)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from .bins import download_file_verified
from .core import MODELS_DIR, c_cyan, c_dim, c_green, c_red, c_yellow, dir_free_gib
from .models import SystemInfo

HF_API = "https://huggingface.co/api/models"


def _hf_get(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Portable-AI-USB"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _fit_hint(size_gib: float, si: SystemInfo) -> str:
    best_vram = max((d.free_gib for d in si.devices), default=0.0)
    if best_vram > 0 and size_gib + 1.2 <= best_vram:
        return c_green("[Cabe en GPU]")
    if size_gib <= si.ram_free_gib * 0.75:
        return c_yellow("[RAM / Hibrido]")
    return c_red("[Muy grande]")


def run_hf_downloader(si: SystemInfo) -> int:
    print("\n" + c_cyan("=" * 66))
    print(c_cyan("  DESCARGADOR DE MODELOS GGUF (Hugging Face -> modelos/)"))
    print(c_cyan("=" * 66))
    query = input("Buscar modelo (ej: qwen2.5 3b gguf, Enter = cancelar): ").strip()
    if not query:
        return 1
    try:
        q = urllib.parse.urlencode({"search": query, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "10"})
        repos: List[Dict[str, Any]] = _hf_get(f"{HF_API}?{q}")
    except Exception as exc:
        print(c_red(f"[!] Error consultando Hugging Face: {exc}"))
        return 1
    if not repos:
        print(c_yellow("Sin resultados para esa busqueda."))
        return 1

    print("\nRepositorios encontrados:")
    for i, r in enumerate(repos):
        print(f"  [{i}] {r.get('id')} (descargas: {r.get('downloads', 0)})")
    ri = input("\nElige repositorio (Enter = cancelar): ").strip()
    if not ri.isdigit() or not (0 <= int(ri) < len(repos)):
        return 1
    repo_id = repos[int(ri)]["id"]

    try:
        tree = _hf_get(f"{HF_API}/{repo_id}/tree/main")
    except Exception as exc:
        print(c_red(f"[!] No se pudo listar archivos de {repo_id}: {exc}"))
        return 1

    ggufs = [f for f in tree if isinstance(f, dict) and str(f.get("path", "")).lower().endswith(".gguf")]
    if not ggufs:
        print(c_yellow("No hay archivos .gguf en la raiz de ese repositorio."))
        return 1

    print(f"\nArchivos .gguf en {repo_id}:")
    for i, f in enumerate(ggufs):
        sz = int(f.get("size", 0))
        sz_gib = sz / (1024 ** 3)
        print(f"  [{i}] {f['path']} ({sz_gib:.2f} GiB) {_fit_hint(sz_gib, si)}")
    fi = input("\nElige archivo para descargar (Enter = cancelar): ").strip()
    if not fi.isdigit() or not (0 <= int(fi) < len(ggufs)):
        return 1

    picked = ggufs[int(fi)]
    fname = Path(picked["path"]).name
    sz = int(picked.get("size", 0))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    free_gib = dir_free_gib(MODELS_DIR)
    need_gib = (sz / (1024 ** 3)) * 1.05
    if free_gib > 0 and free_gib < need_gib:
        print(c_red(f"[!] Poco espacio en {MODELS_DIR} ({free_gib:.1f} GiB libres; se necesitan {need_gib:.1f} GiB)."))
        return 1

    dest = MODELS_DIR / fname
    lfs = picked.get("lfs") or {}
    digest = f"sha256:{lfs['oid']}" if lfs.get("oid") else None
    url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(picked['path'])}"
    print(c_dim(f"\nURL: {url}"))
    try:
        download_file_verified(url, dest, expected_size=sz, expected_digest=digest)
        print(c_green(f"[OK] Modelo guardado en {dest}"))
        return 0
    except Exception as exc:
        print(c_red(f"[!] Error descargando {fname}: {exc}"))
        return 1
