"""Estructuras de datos compartidas para Portable-AI-USB."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .core import IS_WINDOWS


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
    sliding_window: int = 0
    ssm_state_size: int = 0
    ssm_inner_size: int = 0
    ssm_group_count: int = 0
    ssm_conv_kernel: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    vocab_size: int = 0
    has_mtp: bool = False
    is_hadamard: bool = False
    is_loyal: bool = False
    supports_thinking: bool = False
    reasoning_effort_levels: List[str] = field(default_factory=list)
    reasoning_default_effort: str = ""
    embedded_sampling: Dict[str, Any] = field(default_factory=dict)
    mmproj_path: Optional[str] = None
    mmproj_size_gib: float = 0.0
    draft_path: Optional[str] = None
    draft_size_gib: float = 0.0
    draft_kind: str = ""
    parse_error: str = ""

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def is_hybrid_ssm(self) -> bool:
        return (self.full_attention_interval > 1) or (self.ssm_state_size > 0)

    @property
    def short_desc(self) -> str:
        parts = []
        if self.size_label:
            parts.append(self.size_label)
        if self.quant and self.quant != "desconocido":
            parts.append(self.quant)
        if self.is_moe:
            if self.expert_used_count > 0:
                parts.append(f"MoE({self.expert_used_count}/{self.expert_count}E)")
            else:
                parts.append(f"MoE({self.expert_count}E)")
        return " ".join(parts) if parts else self.arch


@dataclass
class PreflightReport:
    syslib_ok: bool = True
    missing_libs: List[str] = field(default_factory=list)
    optional_missing_libs: List[str] = field(default_factory=list)
    linux_install_hint: str = ""
    power_profile: str = ""
    cpu_governor: str = ""
    cpu_epp: str = ""
    is_power_saving: bool = False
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
            if self.is_power_saving:
                details = [x for x in (self.power_profile, f"EPP={self.cpu_epp}" if self.cpu_epp else "", f"gov={self.cpu_governor}" if self.cpu_governor else "") if x]
                lines.append((False, "Energia", f"Modo ahorro ({', '.join(details)}) - puede frenar CPU/iGPU; usa Equilibrado o Rendimiento"))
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
    tensor_split: str = ""
    mode: str = "browser"  # "browser" | "cli" | "router"
    profile_label: str = "Recomendado"
    ngl: str = "all"
    n_cpu_moe: int = 0
    use_fit: bool = True
    fit_target_mib: int = 1024
    fit_ctx: int = 0
    ctx: int = 8192
    kv_type: str = "f16"
    flash_attn: str = "on"
    batch_size: int = 2048
    ubatch_size: int = 512
    threads: int = 4
    threads_batch: int = 4
    poll: int = -1  # -1 = default llama.cpp, 0..100 = explicito (--poll)
    load_mode: str = "auto"
    parallel: int = 1
    cache_ram_mib: int = 2048
    cache_reuse: int = 0
    reasoning: str = "auto"  # "off" | "budget" | "on" | "auto"
    reasoning_budget: int = -1
    reasoning_effort: str = ""
    sampling: Dict[str, Any] = field(default_factory=dict)
    spec_type: str = "none"
    draft_model_path: Optional[str] = None
    draft_ngl: str = "all"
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
    measured_build: int = 0
