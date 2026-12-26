"""Descargador guiado de paquetes GGUF desde Hugging Face (stdlib, roles claros y VRAM/RAM)."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bins import download_file_verified
from .core import MODELS_DIR, c_cyan, c_dim, c_green, c_red, c_yellow, dir_free_gib
from .gguf import classify_gguf_role, guess_draft_spec_type, parse_shard_info
from .models import SystemInfo

HF_API = "https://huggingface.co/api/models"

_ROLE_BADGES = {
    "main": "[PRINCIPAL - obligatorio]",
    "mmproj": "[VISION - opcional]",
    "draft": "[ACELERADOR - opcional]",
}
_QUANT_RE = re.compile(
    r"(tq[12]_0|mxfp4|iq[1-4]_[a-z0-9]+|q[2-8]_[0km](?:_[sml])?|int4|bf16|f16)",
    re.IGNORECASE,
)


@dataclass
class HfGgufGroup:
    """Agrupa un archivo GGUF individual o todos los shards de un modelo partido."""

    role: str  # "main" | "mmproj" | "draft"
    display_name: str
    files: List[Dict[str, Any]] = field(default_factory=list)
    size_bytes: int = 0
    is_shard_set: bool = False

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024 ** 3)

    @property
    def spec_hint(self) -> str:
        return guess_draft_spec_type(self.display_name) if self.role == "draft" else ""


@dataclass
class HfBundleOption:
    key: str
    label: str
    detail: str
    groups: List[HfGgufGroup] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(g.size_bytes for g in self.groups)

    @property
    def total_gib(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def all_files(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for g in self.groups:
            out.extend(g.files)
        return out


def _hf_get(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Portable-AI-USB"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def safe_repo_slug(repo_id: str) -> str:
    tail = repo_id.strip().rstrip("/").split("/")[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", tail).strip("-.")
    return slug or "modelo-hf"


def _fit_hint(size_gib: float, si: SystemInfo) -> str:
    best_vram = max((d.free_gib for d in si.devices), default=0.0)
    if best_vram > 0 and size_gib + 1.2 <= best_vram:
        return c_green("[Cabe en GPU]")
    if size_gib <= si.ram_free_gib * 0.75:
        return c_yellow("[RAM / Hibrido]")
    return c_red("[Muy grande]")


def _role_tag(role: str) -> str:
    lbl = _ROLE_BADGES.get(role, "[ARCHIVO]")
    if role == "main":
        return c_green(lbl)
    if role == "mmproj":
        return c_cyan(lbl)
    return c_yellow(lbl)


def group_gguf_entries(tree: List[Dict[str, Any]]) -> Tuple[List[HfGgufGroup], List[HfGgufGroup], List[HfGgufGroup]]:
    """Separa y agrupa los .gguf de Hugging Face en (principales, mmproj/vision, draft/aceleradores)."""
    ggufs = [
        f for f in tree
        if isinstance(f, dict) and f.get("type", "file") == "file" and str(f.get("path", "")).lower().endswith(".gguf")
    ]
    mains_map: Dict[str, List[Dict[str, Any]]] = {}
    mmprojs: List[HfGgufGroup] = []
    drafts: List[HfGgufGroup] = []

    for f in sorted(ggufs, key=lambda x: str(x.get("path", "")).lower()):
        path_str = str(f.get("path", ""))
        sz = int(f.get("size", 0) or 0)
        role = classify_gguf_role(path_str)
        if role == "mmproj":
            mmprojs.append(HfGgufGroup("mmproj", path_str, [f], sz))
        elif role == "draft":
            drafts.append(HfGgufGroup("draft", path_str, [f], sz))
        else:
            sh = parse_shard_info(path_str)
            if sh:
                parent = str(Path(path_str).parent).replace("\\", "/")
                key = f"{'' if parent == '.' else parent + '/'}{sh[0]}"
                mains_map.setdefault(key, []).append(f)
            else:
                mains_map[path_str] = [f]

    mains: List[HfGgufGroup] = []
    for key, flist in sorted(mains_map.items(), key=lambda kv: kv[0].lower()):
        flist.sort(key=lambda x: str(x.get("path", "")).lower())
        total = sum(int(x.get("size", 0) or 0) for x in flist)
        is_sh = len(flist) > 1 or (parse_shard_info(str(flist[0].get("path", ""))) is not None)
        label = f"{key}.gguf ({len(flist)} partes)" if is_sh and len(flist) > 1 else str(flist[0].get("path", ""))
        mains.append(HfGgufGroup("main", label, flist, total, is_shard_set=len(flist) > 1))

    return mains, mmprojs, drafts


def _quant_tokens(name: str) -> set[str]:
    return {m.group(1).lower() for m in _QUANT_RE.finditer(name)}


def match_aux_file(main_group: HfGgufGroup, aux_list: List[HfGgufGroup]) -> Optional[HfGgufGroup]:
    """Elige el mmproj o draft que mejor encaja con la cuantizacion/nombre del modelo principal."""
    if not aux_list:
        return None
    if len(aux_list) == 1:
        return aux_list[0]
    m_tokens = _quant_tokens(main_group.display_name)
    m_parent = Path(main_group.files[0]["path"]).parent if main_group.files else Path(".")
    best = aux_list[0]
    best_score = -1
    for a in aux_list:
        score = 0
        if a.files and Path(a.files[0]["path"]).parent == m_parent:
            score += 4
        overlap = m_tokens & _quant_tokens(a.display_name)
        score += len(overlap) * 2
        if "f16" in a.display_name.lower() or "bf16" in a.display_name.lower():
            score += 1
        if score > best_score:
            best_score = score
            best = a
    return best


def build_hf_bundles(
    main_group: HfGgufGroup,
    mmproj: Optional[HfGgufGroup],
    draft: Optional[HfGgufGroup],
) -> List[HfBundleOption]:
    """Construye opciones guiadas de instalacion para no descargar archivos a ciegas."""
    opts: List[HfBundleOption] = [
        HfBundleOption(
            key="1",
            label="Solo modelo principal",
            detail="minimo necesario para chat de texto",
            groups=[main_group],
        )
    ]
    nxt = 2
    if mmproj:
        opts.append(HfBundleOption(
            key=str(nxt),
            label="Principal + Vision",
            detail="chat + leer imagenes (mmproj)",
            groups=[main_group, mmproj],
        ))
        nxt += 1
    if draft:
        opts.append(HfBundleOption(
            key=str(nxt),
            label="Principal + Acelerador",
            detail=f"chat + borrador especulativo ({draft.spec_hint})",
            groups=[main_group, draft],
        ))
        nxt += 1
    if mmproj and draft:
        opts.append(HfBundleOption(
            key=str(nxt),
            label="Paquete completo",
            detail=f"principal + vision + acelerador ({draft.spec_hint})",
            groups=[main_group, mmproj, draft],
        ))
    return opts


def _parse_multi_indices(raw: str, count: int) -> Optional[List[int]]:
    parts = [p.strip() for p in re.split(r"[,\s]+", raw.strip()) if p.strip()]
    if not parts:
        return None
    picked: List[int] = []
    for p in parts:
        if not p.isdigit():
            return None
        idx = int(p)
        if not (0 <= idx < count):
            return None
        if idx not in picked:
            picked.append(idx)
    return picked or None


def _fetch_repo_ggufs(repo_id: str) -> List[Dict[str, Any]]:
    tree = _hf_get(f"{HF_API}/{repo_id}/tree/main")
    mains, mmprojs, drafts = group_gguf_entries(tree)
    has_dirs = any(isinstance(x, dict) and x.get("type") == "directory" for x in tree)
    if not mains and has_dirs:
        tree_rec = _hf_get(f"{HF_API}/{repo_id}/tree/main?recursive=true")
        mains_r, mm_r, dr_r = group_gguf_entries(tree_rec)
        if mains_r or mm_r or dr_r:
            return tree_rec
    return tree


def _print_role_legend() -> None:
    print(c_dim("\nGuia rapida de archivos:"))
    print(f"  {_role_tag('main')}  El modelo de IA (necesario para chatear).")
    print(f"  {_role_tag('mmproj')}    Proyector mmproj para leer imagenes (opcional).")
    print(f"  {_role_tag('draft')} Modelo borrador (dflash/draft) para acelerar (opcional).")


def _download_selected_files(repo_id: str, files: List[Dict[str, Any]], use_subfolder: bool) -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = (MODELS_DIR / safe_repo_slug(repo_id)) if use_subfolder else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    models_root = MODELS_DIR.resolve()

    plan_dl: List[Tuple[Dict[str, Any], Path, int, Optional[str]]] = []
    need_bytes = 0
    for f in files:
        fname = Path(str(f.get("path", ""))).name
        if not fname or fname in (".", ".."):
            print(c_red(f"[!] Nombre de archivo invalido en el repo: {f.get('path')}"))
            return 1
        dest = (target_dir / fname).resolve()
        try:
            dest.relative_to(models_root)
        except ValueError:
            print(c_red(f"[!] Ruta de destino bloqueada por seguridad: {fname}"))
            return 1
        sz = int(f.get("size", 0) or 0)
        lfs = f.get("lfs") or {}
        digest = f"sha256:{lfs['oid']}" if lfs.get("oid") else None
        if dest.is_file() and sz > 0 and dest.stat().st_size == sz:
            print(c_green(f"[OK] Ya existe con el mismo tamano (se omite): {dest.name}"))
            continue
        plan_dl.append((f, dest, sz, digest))
        need_bytes += sz

    if not plan_dl:
        print(c_green(f"\n[OK] Todos los archivos ya estaban en {target_dir}"))
        return 0

    free_gib = dir_free_gib(MODELS_DIR)
    need_gib = (need_bytes / (1024 ** 3)) * 1.05
    if free_gib > 0 and free_gib < need_gib:
        print(c_red(f"[!] Poco espacio en {MODELS_DIR} ({free_gib:.1f} GiB libres; se necesitan {need_gib:.1f} GiB)."))
        return 1

    if len(plan_dl) > 1:
        print(c_cyan(f"\nDescargando {len(plan_dl)} archivos ({need_bytes / (1024 ** 3):.2f} GiB en total) -> {target_dir}"))
    else:
        print(c_cyan(f"\nDescargando 1 archivo ({need_bytes / (1024 ** 3):.2f} GiB) -> {target_dir}"))

    for idx, (f, dest, sz, digest) in enumerate(plan_dl, 1):
        rel = str(f["path"])
        url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(rel, safe='/')}"
        print(c_dim(f"\n[{idx}/{len(plan_dl)}] {dest.name}"))
        print(c_dim(f"URL: {url}"))
        try:
            download_file_verified(url, dest, expected_size=sz, expected_digest=digest)
            print(c_green(f"[OK] Guardado: {dest}"))
        except Exception as exc:
            print(c_red(f"[!] Error descargando {dest.name}: {exc}"))
            return 1

    has_draft = any(classify_gguf_role(str(f["path"])) == "draft" for f, *_ in plan_dl)
    has_mm = any(classify_gguf_role(str(f["path"])) == "mmproj" for f, *_ in plan_dl)
    print(c_green(f"\n[OK] Instalacion completada en {target_dir}"))
    if has_mm:
        print(c_dim("  Nota: mmproj (vision) se emparejara automaticamente al escanear modelos/."))
    if has_draft:
        print(c_dim("  Tip : el acelerador draft/dflash no se activa solo; puedes probarlo en [4] -> [9]."))
    return 0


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
        tree = _fetch_repo_ggufs(repo_id)
    except Exception as exc:
        print(c_red(f"[!] No se pudo listar archivos de {repo_id}: {exc}"))
        return 1

    mains, mmprojs, drafts = group_gguf_entries(tree)
    all_groups = mains + mmprojs + drafts
    if not all_groups:
        print(c_yellow("No se encontraron archivos .gguf en ese repositorio."))
        return 1

    has_aux = bool(mmprojs or drafts)
    use_subfolder = has_aux or any(g.is_shard_set for g in mains)

    print(f"\nContenido de {repo_id}:")
    if has_aux:
        _print_role_legend()

    for i, g in enumerate(all_groups):
        extra = f" {_fit_hint(g.size_gib, si)}" if g.role == "main" else c_dim(f" (opcional: {g.spec_hint})" if g.role == "draft" else " (opcional)")
        print(f"  [{i}] {g.display_name} ({g.size_gib:.2f} GiB) {_role_tag(g.role)}{extra}")

    if not mains:
        print(c_yellow("\n[AVISO] Este repositorio solo tiene archivos auxiliares; tambien necesitaras un modelo PRINCIPAL."))
        raw = input("Elige indices a descargar separados por coma (ej: 0,1 | Enter = cancelar): ").strip()
        idxs = _parse_multi_indices(raw, len(all_groups))
        if not idxs:
            return 1
        files = [f for i in idxs for f in all_groups[i].files]
        return _download_selected_files(repo_id, files, use_subfolder=True)

    # Si no hay auxiliares, seleccion simple o manual
    if not has_aux:
        raw = input("\nElige modelo principal (o varios con coma ej: 0,1 | Enter = cancelar): ").strip()
        idxs = _parse_multi_indices(raw, len(mains))
        if not idxs:
            return 1
        files = [f for i in idxs for f in mains[i].files]
        return _download_selected_files(repo_id, files, use_subfolder=(len(idxs) > 1 or any(mains[i].is_shard_set for i in idxs)))

    # Flujo guiado para repositorios con extras (mmproj / dflash / draft)
    selected_main = mains[0]
    if len(mains) > 1:
        print(c_cyan("\nPaso A: Elige el modelo PRINCIPAL (la variante/cuantizacion que quieres):"))
        for i, g in enumerate(mains):
            print(f"  [{i}] {g.display_name} ({g.size_gib:.2f} GiB) {_fit_hint(g.size_gib, si)}")
        print("  [M] Elegir archivos a mano (varios numeros separados por coma)")
        ch_m = input("Elige principal (Enter = cancelar): ").strip().upper()
        if ch_m == "M":
            raw = input("Indices de la lista completa separados por coma (ej: 0,2): ").strip()
            idxs = _parse_multi_indices(raw, len(all_groups))
            if not idxs:
                return 1
            files = [f for i in idxs for f in all_groups[i].files]
            return _download_selected_files(repo_id, files, use_subfolder=use_subfolder)
        if not ch_m.isdigit() or not (0 <= int(ch_m) < len(mains)):
            return 1
        selected_main = mains[int(ch_m)]

    mm_match = match_aux_file(selected_main, mmprojs)
    dr_match = match_aux_file(selected_main, drafts)
    bundles = build_hf_bundles(selected_main, mm_match, dr_match)
    dest_preview = f"modelos/{safe_repo_slug(repo_id)}/"

    print(c_cyan(f"\nQue quieres instalar? (se guardara en {dest_preview}):"))
    for opt in bundles:
        tag = "[Enter / 1]" if opt.key == "1" else f"[{opt.key}]        "
        print(f"  {tag} {opt.label:<24} ({opt.total_gib:.2f} GiB) {_fit_hint(opt.total_gib, si)} - {opt.detail}")
    print("  [M]         Elegir archivos a mano   (varios numeros separados por coma, ej: 0,2)")

    pick = input("\nElige opcion (Enter = solo principal, C = cancelar): ").strip().upper()
    if pick == "C":
        return 1
    if pick == "M":
        raw = input("Indices de la lista completa separados por coma (ej: 0,1,2): ").strip()
        idxs = _parse_multi_indices(raw, len(all_groups))
        if not idxs:
            return 1
        files = [f for i in idxs for f in all_groups[i].files]
        return _download_selected_files(repo_id, files, use_subfolder=use_subfolder)

    chosen = bundles[0] if pick == "" else next((b for b in bundles if b.key == pick), None)
    if not chosen:
        print(c_yellow("Opcion no valida; cancelado."))
        return 1
    return _download_selected_files(repo_id, chosen.all_files, use_subfolder=use_subfolder)
