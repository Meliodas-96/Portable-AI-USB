"""Inspector binario ligero de cabeceras GGUF (v2/v3, sin cargar pesos)."""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .core import MODELS_DIR
from .models import ModelInfo

_GGUF_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_DRAFT_AUX_RE = re.compile(
    r"(?:^(?:dflash2?|dspark|eagle3?|lilicorr|draft)[-_.]|[-_.](?:dflash2?|dspark|eagle3?|lilicorr|draft)(?:[-_.]|$))",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def parse_shard_info(path_or_name: str) -> Optional[Tuple[str, int, int]]:
    """Devuelve (base_stem, num_parte, total_partes) si es un GGUF dividido en shards."""
    name = Path(path_or_name).name
    m = _SHARD_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def classify_gguf_role(path_or_name: str) -> str:
    """Clasifica un archivo .gguf en 'mmproj' (vision), 'draft' (acelerador) o 'main' (modelo)."""
    name = Path(path_or_name).name.lower()
    if "mmproj" in name:
        return "mmproj"
    stem = name[:-5] if name.endswith(".gguf") else name
    if _DRAFT_AUX_RE.search(stem):
        return "draft"
    return "main"


def guess_draft_spec_type(path_or_name: str) -> str:
    """Deduce el --spec-type de llama.cpp mas probable para un draft auxiliar."""
    low = Path(path_or_name).name.lower()
    if "dflash2" in low:
        return "draft-dflash2"
    if "dflash" in low:
        return "draft-dflash"
    if "dspark" in low:
        return "draft-dspark"
    if "eagle" in low:
        return "draft-eagle3"
    if "lilicorr" in low:
        return "draft-lilicorr"
    return "draft-simple"


_THINKING_MARKERS = (
    "<think>", "enable_thinking", "reasoning_effort", "reasoning_content",
    "<|thought|>", "start_thought", "end_thought", "thinking_budget",
)
_EFFORT_MAP_RE = re.compile(r"reasoning_effort_map\s*=\s*\{([^}]+)\}", re.IGNORECASE)
_EFFORT_KEY_RE = re.compile(r"['\"]([a-z0-9_-]+)['\"]\s*:")
_EFFORT_DEF_RE = re.compile(r"reasoning_effort\s*=\s*reasoning_effort\s*\|\s*default\(\s*['\"]([a-z0-9_-]+)['\"]", re.IGNORECASE)


def detect_template_reasoning(tpl: str) -> Tuple[bool, List[str], str]:
    """Detecta soporte de thinking/reasoning, niveles de reasoning_effort y default desde la plantilla Jinja."""
    low = tpl.lower()
    supports = any(marker in low for marker in _THINKING_MARKERS)
    levels: List[str] = []
    default_effort = ""
    m_map = _EFFORT_MAP_RE.search(tpl)
    if m_map:
        levels = [k.lower() for k in _EFFORT_KEY_RE.findall(m_map.group(1))]
    elif "reasoning_effort" in low:
        for cand in ("minimal", "low", "medium", "high", "xhigh"):
            if f"'{cand}'" in low or f'"{cand}"' in low:
                levels.append(cand)
    m_def = _EFFORT_DEF_RE.search(tpl)
    if m_def:
        default_effort = m_def.group(1).lower()
    if levels or default_effort:
        supports = True
    return supports, levels, default_effort


def _gguf_str(f, max_keep: int = 8192) -> Optional[str]:
    raw = f.read(8)
    if len(raw) < 8:
        raise EOFError("EOF leyendo cadena GGUF")
    n = struct.unpack("<Q", raw)[0]
    if n <= max_keep:
        return f.read(n).decode("utf-8", errors="replace")
    f.seek(n, os.SEEK_CUR)
    return None


def _gguf_val(f, vt: int, keep: bool, is_tpl: bool = False, capture_len: bool = False) -> Any:
    fmt = _GGUF_FMTS.get(vt)
    if fmt:
        raw = f.read(struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep else None
    if vt == 8:
        return _gguf_str(f, max_keep=(65536 if is_tpl else 4096) if keep else 0)
    if vt == 9:
        hdr = f.read(12)
        if len(hdr) < 12:
            raise EOFError("EOF leyendo array GGUF")
        at, cnt = struct.unpack("<IQ", hdr)
        afmt = _GGUF_FMTS.get(at)
        if afmt:
            f.seek(struct.calcsize(afmt) * cnt, os.SEEK_CUR)
        elif at == 8:
            for _ in range(cnt):
                _gguf_str(f, 0)
        else:
            for _ in range(cnt):
                _gguf_val(f, at, False)
        return cnt if capture_len else None
    raise ValueError(f"Tipo GGUF desconocido: {vt}")


def guess_quant(name: str) -> str:
    low = name.lower()
    for pat in ("tq2_0", "tq1_0", "mxfp4", "iq4_xs", "iq4_nl", "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq1_s", "iq1_m", "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q4_k_m", "q4_k_s", "q4_0", "q3_k_l", "q3_k_m", "q3_k_s", "q2_k_s", "q2_k", "bf16", "f16"):
        if pat in low:
            return pat.upper()
    return "desconocido"


def inspect_gguf(path: Path, rel_path: str, compat: Dict[str, Any]) -> ModelInfo:
    st = path.stat()
    info = ModelInfo(str(path), rel_path, st.st_size, round(st.st_size / (1024 ** 3), 2))
    ft_map = compat.get("file_type_map", {})
    want = (
        "block_count", "context_length", "embedding_length",
        "attention.head_count", "attention.head_count_kv", "attention.key_length",
        "attention.value_length", "attention.sliding_window", "full_attention_interval",
        "expert_count", "expert_used_count",
        "ssm.state_size", "ssm.inner_size", "ssm.group_count", "ssm.conv_kernel",
        "nextn_predict_layers",
    )
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                info.parse_error, info.quant = "Cabecera GGUF invalida", guess_quant(path.name)
                return info
            ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
            if ver not in (2, 3):
                info.parse_error = f"Version GGUF {ver} no soportada"
                return info
            nextn_meta = False
            for _ in range(n_kv):
                key = _gguf_str(f, 256)
                if key is None:
                    break
                vt_raw = f.read(4)
                if len(vt_raw) < 4:
                    break
                vt = struct.unpack("<I", vt_raw)[0]
                is_tpl = key == "tokenizer.chat_template"
                is_vocab = key == "tokenizer.ggml.tokens"
                keep = key.startswith(("general.", "prism.hadamard", "loyal.")) or is_tpl or any(key.endswith(s) for s in want)
                val = _gguf_val(f, vt, keep, is_tpl, capture_len=is_vocab)
                if is_vocab and isinstance(val, int):
                    info.vocab_size = val
                    continue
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
                elif is_tpl and isinstance(val, str):
                    sup_th, eff_lvls, eff_def = detect_template_reasoning(val)
                    if sup_th:
                        info.supports_thinking = True
                    if eff_lvls:
                        info.reasoning_effort_levels = eff_lvls
                    if eff_def:
                        info.reasoning_default_effort = eff_def
                elif key.endswith(".block_count") and isinstance(val, int): info.block_count = val
                elif key.endswith(".context_length") and isinstance(val, int): info.context_length = val
                elif key.endswith(".embedding_length") and isinstance(val, int): info.embedding_length = val
                elif key.endswith(".attention.head_count") and isinstance(val, int): info.head_count = val
                elif key.endswith(".attention.head_count_kv") and isinstance(val, int): info.head_count_kv = val
                elif key.endswith(".attention.key_length") and isinstance(val, int): info.key_length = val
                elif key.endswith(".attention.value_length") and isinstance(val, int): info.value_length = val
                elif key.endswith(".attention.sliding_window") and isinstance(val, int): info.sliding_window = val
                elif key.endswith(".full_attention_interval") and isinstance(val, int): info.full_attention_interval = max(1, val)
                elif key.endswith(".expert_count") and isinstance(val, int): info.expert_count = val
                elif key.endswith(".expert_used_count") and isinstance(val, int): info.expert_used_count = val
                elif key.endswith(".ssm.state_size") and isinstance(val, int): info.ssm_state_size = val
                elif key.endswith(".ssm.inner_size") and isinstance(val, int): info.ssm_inner_size = val
                elif key.endswith(".ssm.group_count") and isinstance(val, int): info.ssm_group_count = val
                elif key.endswith(".ssm.conv_kernel") and isinstance(val, int): info.ssm_conv_kernel = val
                elif key.endswith(".nextn_predict_layers") and isinstance(val, int) and val > 0: nextn_meta = True

            # Verificar existencia REAL del tensor MTP (evita asserts si la metadata anuncia nextn pero faltan pesos)
            if nextn_meta and _nt > 0:
                for _ in range(_nt):
                    tname = _gguf_str(f, 256)
                    if tname is None:
                        break
                    nd_raw = f.read(4)
                    if len(nd_raw) < 4:
                        break
                    n_dims = struct.unpack("<I", nd_raw)[0]
                    # n_dims * uint64 + uint32(ggml_type) + uint64(offset)
                    f.seek(n_dims * 8 + 12, os.SEEK_CUR)
                    if "nextn.eh_proj" in tname or "mtp.eh_proj" in tname:
                        info.has_mtp = True
                        break
    except Exception as exc:
        info.parse_error = str(exc)

    info.quant = ft_map[str(info.file_type)] if (info.file_type is not None and str(info.file_type) in ft_map) else guess_quant(path.name)
    if "loyal" in path.name.lower() or "loyal" in info.name.lower():
        info.is_loyal = True
    return info


def scan_models(compat: Dict[str, Any]) -> List[ModelInfo]:
    if not MODELS_DIR.is_dir():
        return []
    files = sorted(MODELS_DIR.rglob("*.gguf"), key=lambda p: str(p).lower())
    mmprojs: List[Path] = []
    drafts: List[Path] = []
    shard_sizes: Dict[Tuple[Path, str], int] = {}
    main_files: List[Path] = []

    for p in files:
        role = classify_gguf_role(p.name)
        if role == "mmproj":
            mmprojs.append(p)
            continue
        if role == "draft":
            drafts.append(p)
            continue
        sh = parse_shard_info(p.name)
        if sh:
            base, part_num, _total = sh
            key = (p.parent, base.lower())
            try:
                shard_sizes[key] = shard_sizes.get(key, 0) + p.stat().st_size
            except OSError:
                pass
            if part_num > 1:
                continue
        main_files.append(p)

    models: List[ModelInfo] = []
    for p in main_files:
        mi = inspect_gguf(p, str(p.relative_to(MODELS_DIR)), compat)
        sh = parse_shard_info(p.name)
        if sh:
            total_sz = shard_sizes.get((p.parent, sh[0].lower()), mi.size_bytes)
            if total_sz > mi.size_bytes:
                mi.size_bytes = total_sz
                mi.size_gib = round(total_sz / (1024 ** 3), 2)
        same_mm = [m for m in mmprojs if m.parent == p.parent]
        if len(same_mm) == 1:
            mm_path = same_mm[0]
            mi.mmproj_path = str(mm_path)
            try:
                mi.mmproj_size_gib = round(mm_path.stat().st_size / (1024 ** 3), 2)
            except OSError:
                mi.mmproj_size_gib = 0.75
        same_dr = [d for d in drafts if d.parent == p.parent]
        if len(same_dr) == 1:
            dr_path = same_dr[0]
            mi.draft_path = str(dr_path)
            mi.draft_kind = guess_draft_spec_type(dr_path.name)
            try:
                mi.draft_size_gib = round(dr_path.stat().st_size / (1024 ** 3), 2)
            except OSError:
                mi.draft_size_gib = 0.0
        models.append(mi)
    return models
