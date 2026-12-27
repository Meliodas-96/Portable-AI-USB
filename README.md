# Portable-AI-USB

Lanzador portátil, modular y dinámico para ejecutar modelos **GGUF** con **llama.cpp** desde un USB o carpeta local en **Windows** y **Linux**, optimizando automáticamente el motor gráfico, la memoria y los parámetros según el hardware real de cada equipo.

- **Intuitivo en 3 pasos**: **Modelo → Gráfica/Motor → Modo/Perfil** (recomendación en `Enter` en cada paso y editor avanzado completo).
- **Motor modular sin dependencias externas**: Python 3.8+ (solo biblioteca estándar), organizado en `ai_portable/`.
- **No instala `llama.cpp` en el sistema**: descarga, verifica (**SHA-256**) y organiza los binarios oficiales **directamente dentro de `bin/`**.

## Estructura del proyecto

```text
Portable-AI-USB/
├── launch_server.bat            # Arrancador Windows (verifica/instala Python)
├── launch_server.sh             # Arrancador Linux (LF, verifica/instala Python)
├── launcher.py                  # Punto de entrada fino
├── ai_portable/                 # Motor modular (stdlib Python 3.8+)
│   ├── core.py                  # Rutas, consola, JSON, estado y logs
│   ├── models.py                # Dataclasses del sistema, modelo y plan
│   ├── env.py                   # Almacenamiento (USB/exFAT) y venv inteligente
│   ├── bins.py                  # Descarga SHA-256, staging ZIP y extracción /tmp
│   ├── hardware.py              # CPU, RAM, GPUs reales, nvidia-smi y ldd Linux
│   ├── gguf.py                  # Inspector binario GGUF (MoE, SWA, SSM, MTP, mmproj)
│   ├── planner.py               # Reglas por build, VRAM exacta, -ncmoe, -cram, -np, -ts
│   ├── bench.py                 # Auto-Benchmark rápido y profundo (guarda build)
│   ├── presets.py               # Presets persistentes de usuario
│   ├── hf.py                    # Descargador Hugging Face (roles, paquetes y VRAM/RAM)
│   ├── runner.py                # Comandos, cierre limpio, stderr -> logs/last_run.log
│   └── cli.py                   # Interfaz interactiva en 3 pasos y CLI flags
├── tests/test_core.py           # Tests unitarios (unittest stdlib)
├── .github/workflows/check.yml  # CI: bash -n, compileall y unittest
├── requirements.txt             # Dependencias opcionales (vacío por defecto)
├── config/
│   ├── compat.json              # Reglas cuantización <-> backend (con max_build)
│   ├── profiles/                # Benchmarks y estado local por PC (ignorado)
│   └── presets/                 # Presets guardados por el usuario (ignorado)
├── bin/                         # Binarios portables de llama.cpp (auto-descarga)
│   ├── win/                     # Windows Vulkan
│   ├── win-cuda/                # Windows NVIDIA CUDA
│   ├── linux/                   # Linux Vulkan (.tar.gz)
│   └── linux-cuda/              # Linux NVIDIA CUDA (.tar.gz, opcional)
└── modelos/                     # Tus archivos .gguf (no incluidos en Git)
```

## Paso a paso para arrancar

1. **Clonar o copiar**:
   ```bash
   git clone https://github.com/Meliodas-96/Portable-AI-USB.git
   cd Portable-AI-USB
   ```
2. **Arrancar**:
   - **Windows**: doble clic en `launch_server.bat`
   - **Linux**: `./launch_server.sh` *(en USB `exFAT` con `noexec`, usa `bash launch_server.sh`)*
3. El lanzador se encarga del resto:
   - Verifica/ofrece instalar **Python 3.8+** (y `venv` solo si añades paquetes a `requirements.txt`).
   - Si `bin/` está vacío, descarga y organiza `llama.cpp` dentro de `bin/` con verificación **SHA-256**.
   - Si `modelos/` está vacío, ofrece buscar y descargar un `.gguf` desde Hugging Face (explica qué es cada archivo —**principal**, **visión/`mmproj`**, **acelerador/`dflash`/`draft`**—, guarda siempre cada repositorio en su propia subcarpeta `modelos/<repo>/` para facilitar el emparejado y la limpieza, y verifica tamaño total + espacio libre).
   - Ejecuta verificaciones previas (librerías Linux con `ldd`, driver NVIDIA/CUDA clásico y `UMD`, actualizaciones en GitHub con timeout corto y skip tras 3 fallos seguidos).
4. **Flujo en 3 pasos**:
   - **Paso 1 / 3 — Modelo**: elige tu `.gguf` (o `[D]` para descargar uno desde Hugging Face).
   - **Paso 2 / 3 — ¿Con qué gráfica / motor arrancar?**: lista todas las GPUs reales detectadas, Multi-GPU Vulkan (con `-ts` ponderado) y Solo CPU, marcando la **★ RECOMENDADA**.
   - **Paso 3 / 3 — Modo, perfiles y ajustes**:
     - `Enter` Navegador (`llama-server` + API local, `-np 1`, `-cram` dinámico y `--cache-reuse` en modelos de atención pura)
     - `1` Terminal (`llama-cli`, solo flags compatibles con CLI)
     - `2` Perfiles y presets (chat rápido sin desbordar VRAM, código con `ngram-mod`, textos largos `q8_0`, razonamiento, ahorro `q4_0`, **Router multi-modelo**, **LAN** con API key opcional, **cargar/guardar presets**)
     - `3` Auto-Benchmark (**rápido** o **profundo** con barrido `-fa off/on` y `-t` en CPU; guarda `llama_build` y pregunta antes de pisar tu GPU elegida manualmente)
     - `4` Ajustes avanzados (`-ngl`, `-ncmoe`, `-fitt`, `-c`, KV, `-fa`, `-b/-ub`, `-t/-tb`, `-lm`, `-np`, `-cram`, `--cache-reuse`, *thinking*, muestreo, `--spec-type` / *draft model*, `-ts`, `mmproj`, red/API y args extra)
     - `5` Actualizar `llama.cpp` | `6` Re-verificar entorno | `G` Cambiar GPU | `H` Descargar modelo GGUF

## Optimizaciones clave de inferencia

- **MoE inteligente (`-ncmoe`)**: en modelos Mixture-of-Experts que superan la VRAM pero caben en RAM, mantiene atención/KV en GPU y calcula automáticamente cuántas capas de expertos pasar a CPU.
- **Estimación de VRAM más precisa**: descuenta `mmproj` en modelos de visión, `sliding_window` (**SWA**) y estado recurrente SSM/DeltaNet en modelos híbridos.
- **Benchmarks versionados**: guarda `llama_build`, `fa` y `threads`, avisa si un benchmark quedó antiguo tras actualizar `llama.cpp` y silencia avisos obsoletos de `compat.json`.
- **Control real de RAM y contexto**: `-np 1`, `-cram` dinámico según RAM libre, `-fitt` dinámico (256/512/1024 MiB según VRAM libre) y `-fitc` alineado con `-c`.
- **Linux, `iGPU/UMA` y CPU inteligentes**: detecta perfil energético/EPP en Linux (avisa si está en modo ahorro), etiqueta gráficas integradas como `[iGPU / UMA]` (acotando contra RAM real y sin `-ncmoe`), prioriza **Solo CPU** sin GPU dedicada hasta que el benchmark demuestre lo contrario, incluye ajuste/barrido dinámico de `--poll` y diagnostica `device lost` en Vulkan.
- **Diagnóstico real de fallos**: en modo servidor guarda el comando y la cola de `stderr` en `logs/last_run.log` (y cierra procesos hijo limpiamente con `Ctrl+C`).
- **Auto-detección de *draft models* (`-md`) y MTP** (`draft-mtp`) para aceleración especulativa.

## Comandos rápidos

```bash
python3 launcher.py --check-env
python3 launcher.py --inspect
python3 launcher.py --inspect --json
python3 launcher.py --setup
python3 launcher.py --setup-dry-run
python3 launcher.py --download-model
python3 launcher.py --skip-update-check
python3 launcher.py --force-check
python3 launcher.py --model qwen --mode browser --dry-run
python3 launcher.py --mode router --dry-run
```

*(En Windows puedes pasar cualquiera de estos flags a `launch_server.bat`.)*

## Tests y CI

```bash
bash -n launch_server.sh
python3 -m compileall -q launcher.py ai_portable tests
python3 -m unittest discover -s tests -v
```

## ¿Problemas o sugerencias?

Si encuentras cualquier fallo o tienes una idea de mejora, abrir un **Issue** ayuda muchísimo:
- https://github.com/Meliodas-96/Portable-AI-USB/issues

Incluye tu SO, GPU/CPU, `--inspect` (sin rutas ni datos personales) y, si hubo un crash del servidor, las últimas líneas de `logs/last_run.log`.

## Licencia

Distribuido bajo una **Licencia Personalizada de Uso Libre No Comercial** ([LICENSE](LICENSE), derivada de la estructura de MIT):
- **Cualquier persona** puede usarlo **gratis** para uso personal y educativo (no para venderlo ni cobrar por él).
- **Ninguna empresa** puede venderlo, modificarlo, cambiarlo ni redistribuir versiones alteradas; solo usarlo tal cual sin fines comerciales.
- Para cualquier otro uso, contacta antes con `Meliodas-96` a través de un Issue en GitHub.
