"""Construccion de comandos llama.cpp, ejecucion limpia y diagnostico real de fallos."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from typing import List, Optional, Tuple

from .core import IS_WINDOWS, LAST_LOG_PATH, MODELS_DIR, c_cyan, c_dim, c_red, c_yellow, write_last_run_log
from .models import BackendInfo, LaunchPlan, SystemInfo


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
    is_server = plan.mode in ("browser", "router")
    exe = bi.server_path if is_server else bi.cli_path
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
            if plan.tensor_split:
                cmd += ["-ts", plan.tensor_split]
        elif plan.device_id:
            cmd += ["-dev", plan.device_id]
        cmd += ["-ngl", str(plan.ngl)]
        if plan.n_cpu_moe > 0:
            cmd += ["-ncmoe", str(plan.n_cpu_moe)]
        elif plan.use_fit and plan.ngl in ("auto", "all"):
            fitc = plan.fit_ctx if plan.fit_ctx > 0 else plan.ctx
            cmd += ["-fit", "on", "-fitt", str(plan.fit_target_mib), "-fitc", str(fitc)]

    cmd += [
        "-c", str(plan.ctx), "-b", str(plan.batch_size), "-ub", str(plan.ubatch_size),
        "-fa", plan.flash_attn, "-t", str(plan.threads), "-tb", str(plan.threads_batch),
        "-lm", plan.load_mode,
    ]
    if plan.poll >= 0:
        cmd += ["--poll", str(plan.poll)]
    if plan.kv_type and plan.kv_type != "f16":
        cmd += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]

    if plan.mode != "router":
        if plan.model.supports_thinking or plan.reasoning != "auto":
            if plan.reasoning == "off":
                cmd += ["--reasoning", "off", "--reasoning-budget", "0"]
            elif plan.reasoning == "on":
                cmd += ["--reasoning", "on"]
            elif plan.reasoning == "budget":
                cmd += ["--reasoning", "on", "--reasoning-budget", str(plan.reasoning_budget if plan.reasoning_budget > 0 else 512)]
            if plan.reasoning_effort:
                cmd += ["--reasoning-effort", plan.reasoning_effort]
        if plan.draft_model_path:
            cmd += ["-md", plan.draft_model_path, "-ngld", plan.draft_ngl]
        if plan.spec_type and plan.spec_type != "none":
            cmd += ["--spec-type", plan.spec_type]
        if plan.use_mmproj and plan.model.mmproj_path:
            cmd += ["-mm", plan.model.mmproj_path]
        s = plan.sampling or {}
        for key, flag in (("temp", "--temp"), ("top_p", "--top-p"), ("top_k", "--top-k"), ("min_p", "--min-p"), ("presence_penalty", "--presence-penalty")):
            if key in s:
                cmd += [flag, str(s[key])]

    # Flags exclusivos de llama-server (nunca pasarlos a llama-cli)
    if is_server:
        cmd += ["-np", str(max(1, plan.parallel)), "-cram", str(plan.cache_ram_mib)]
        if plan.cache_reuse > 0 and not plan.model.is_hybrid_ssm:
            cmd += ["--cache-reuse", str(plan.cache_reuse)]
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


def _diagnose_stderr(tail: str) -> str:
    low = tail.lower()
    if "device lost" in low or "vk_error_device_lost" in low:
        return "La GPU/iGPU Vulkan se colgo (device lost). En graficas integradas usa Solo CPU o actualiza Mesa/drivers."
    if "out of memory" in low or "cuda error" in low or "failed to allocate" in low:
        return "Memoria VRAM/RAM insuficiente (prueba menor -c, KV q8_0/q4_0 o modo hibrido)."
    if "unknown model architecture" in low or "not supported" in low:
        return "Arquitectura no soportada por esta build (prueba [5] Actualizar llama.cpp)."
    if "invalid argument" in low or "unknown argument" in low:
        return "Flag incompatible con esta version de llama.cpp."
    if "driver" in low or "vulkan" in low and "error" in low:
        return "Error de driver grafico; prueba Vulkan o Solo CPU."
    return "Revisa el detalle completo en logs/last_run.log."


def _terminate_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if IS_WINDOWS:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def print_plan_summary(plan: LaunchPlan) -> None:
    dev_str = ",".join(plan.multi_gpu_devices) if plan.multi_gpu_devices else (plan.device_id or "CPU")
    mode_lbl = {"browser": "Navegador + API", "cli": "Terminal", "router": "Router multi-modelo"}.get(plan.mode, plan.mode)
    print(f"  Modo/Perfil : {mode_lbl} | {plan.profile_label}")
    print(f"  Motor/GPU   : {plan.backend.upper()} -> {dev_str} ({plan.fit_badge})" + (f" | ts={plan.tensor_split}" if plan.tensor_split else ""))
    moe_txt = f" | ncmoe={plan.n_cpu_moe}" if plan.n_cpu_moe > 0 else ""
    poll_txt = f" poll={plan.poll}" if plan.poll >= 0 else ""
    srv_txt = f" | np={plan.parallel} cram={plan.cache_ram_mib}M" if plan.mode in ("browser", "router") else ""
    print(f"  Ajustes     : ngl={plan.ngl}{moe_txt} | ctx={plan.ctx} | kv={plan.kv_type} | fa={plan.flash_attn} | -t {plan.threads}/{plan.threads_batch}{poll_txt} | lm={plan.load_mode}{srv_txt}")
    if plan.mode != "router" and (plan.model.supports_thinking or plan.reasoning != "auto" or plan.reasoning_effort):
        th = f"budget {plan.reasoning_budget}" if plan.reasoning == "budget" else plan.reasoning
        ef = f" | effort={plan.reasoning_effort}" if plan.reasoning_effort else ""
        print(f"  Thinking    : {th}{ef}")
    if plan.mode != "router" and (plan.spec_type != "none" or plan.draft_model_path):
        dr_txt = f" | draft={os.path.basename(plan.draft_model_path)}" if plan.draft_model_path else ""
        print(f"  Especulativo: {plan.spec_type}{dr_txt}")
    if plan.mode in ("browser", "router"):
        print(f"  Red         : {plan.host}:{plan.port}" + (" | API key activa" if plan.api_key else "") + (f" | reuse={plan.cache_reuse}" if plan.cache_reuse > 0 else ""))
    if plan.reason:
        print(f"  Motivo      : {c_dim(plan.reason)}")
    for w in plan.warnings:
        print(f"  {c_yellow('[AVISO]')}     : {c_yellow(w)}")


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
        print(c_dim("  Nota        : En Vulkan el primer mensaje puede tardar un poco compilando shaders."))
    if plan.mode in ("browser", "router"):
        print(f"  Web / API   : {c_yellow(f'http://127.0.0.1:{plan.port}')}")
    print(c_cyan("=" * 66) + "\n")
    if dry_run:
        return 0

    env = os.environ.copy()
    env.update(bi.env)
    stop = threading.Event()
    th = None
    is_server = plan.mode in ("browser", "router")
    if is_server and plan.open_browser:
        th = threading.Thread(target=_open_browser_when_ready, args=(plan.port, stop), daemon=True)
        th.start()

    kwargs = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    tail: deque[str] = deque(maxlen=60)
    try:
        if is_server:
            proc = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **kwargs)
            assert proc.stderr is not None
            for line in proc.stderr:
                tail.append(line.rstrip("\n"))
                print(line, end="", flush=True)
            rc = proc.wait()
        else:
            proc = subprocess.Popen(cmd, env=env, **kwargs)
            rc = proc.wait()
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
        _terminate_proc(proc)  # type: ignore[possibly-undefined]
        return 0
    finally:
        stop.set()
        if th:
            th.join(timeout=0.5)

    if rc != 0:
        err_text = "\n".join(tail)
        diag = _diagnose_stderr(err_text)
        write_last_run_log(cmd, rc, err_text, note=diag)
        print(c_red(f"\n[!] Proceso finalizado con codigo {rc}."))
        print(c_yellow(f"    Diagnostico: {diag}"))
        print(c_dim(f"    Log guardado en: {LAST_LOG_PATH}"))
    return rc
