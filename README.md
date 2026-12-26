# Portable-AI-USB

Lanzador portátil y dinámico para ejecutar modelos **GGUF** con **llama.cpp** desde un USB o carpeta local en **Windows** y **Linux**, optimizando automáticamente el motor gráfico, la memoria y los parámetros según el hardware real de cada equipo.

- **Intuitivo en 3 pasos**: **Modelo → Gráfica/Motor → Modo/Perfil** (con opción recomendada en `Enter` en cada paso y editor avanzado completo).
- **No instala `llama.cpp` en el sistema**: [launcher.py](launcher.py) descarga, verifica (**SHA-256**) y organiza los binarios oficiales **directamente dentro de `bin/`**.
- **Los modelos `.gguf`** no se suben a Git por su tamaño; solo se añaden manualmente en `modelos/`.

## Estructura completa del proyecto

```text
Portable-AI-USB/
├── launch_server.bat            # Arrancador Windows (verifica/instala Python)
├── launch_server.sh             # Arrancador Linux (LF, verifica/instala Python)
├── launcher.py                  # Motor principal Python (sin dependencias externas)
├── requirements.txt             # Dependencias opcionales (vacío por defecto)
├── LICENSE                      # Licencia personalizada no comercial
├── .gitattributes               # Fuerza LF/CRLF correctos entre Windows y Linux
├── .gitignore                   # Excluye modelos, binarios y perfiles locales
├── config/
│   ├── compat.json              # Reglas cuantización <-> backend y presets
│   └── profiles/                # Benchmarks y estado local por PC (ignorado)
├── bin/
│   ├── LEEME.md                 # Detalle de carpetas de llama.cpp
│   ├── win/                     # Windows Vulkan (se rellena automáticamente)
│   ├── win-cuda/                # Windows NVIDIA CUDA (se rellena automáticamente)
│   ├── linux/                   # Linux Vulkan .tar.gz (se rellena automáticamente)
│   └── linux-cuda/              # Linux NVIDIA CUDA .tar.gz (opcional, automático)
└── modelos/
    └── LEEME.md                 # Guía para añadir tus modelos .gguf
```

*(Opcional: también detecta `bin/win-cuda-custom/`, `bin/linux-cuda-custom/`, `bin/win-rocm/` y `bin/linux-rocm/` si añades forks parcheados o builds AMD ROCm.)*

## Paso a paso para arrancar desde cero

### Paso 1 — Clonar o copiar en tu USB / disco
```bash
git clone https://github.com/Meliodas-96/Portable-AI-USB.git
cd Portable-AI-USB
```
*(En USB, `exFAT` funciona en Windows y Linux; el lanzador usa `-lm none` automáticamente y extrae los binarios Linux en `/tmp`.)*

### Paso 2 — Añadir tus modelos `.gguf`
Copia uno o varios modelos `.gguf` dentro de `modelos/`:
- **Uso general con GPU**: cuantizaciones estándar (`Q4_K_M`, `Q5_K_M`, `Q8_0`, etc.).
- **Modelos con visión (`mmproj`)**: guarda cada modelo y su `mmproj-*.gguf` juntos en una subcarpeta propia (ej. `modelos/mi-modelo-vl/`).
- **Portátiles sin gráfica (Solo CPU)**: añade algún modelo ligero (`1.5B`–`4B` en `Q4_K_M`) para ir ágil con poca RAM.

### Paso 3 — Arrancar
- **Windows**: doble clic en `launch_server.bat`
- **Linux**: abre terminal en la carpeta y ejecuta `./launch_server.sh` *(si el USB es `exFAT` con `noexec`, usa `bash launch_server.sh`)*

Al arrancar ocurre automáticamente:
1. **Python 3.8+**: si falta, ofrece instalarlo con `winget` (Windows) o `apt`/`dnf`/`pacman`/`zypper`/`apk` (Linux).
2. **`venv` inteligente**: si `requirements.txt` está vacío arranca directo y offline; si agregas paquetes, crea `.venv-win` (Windows), `.venv-linux` (Linux POSIX) o `~/.cache/ai-portable/venv-linux` (USB `exFAT`/`noexec`).
3. **Binarios portables**: si `bin/` está vacío, abre el descargador automático oficial de `ggml-org/llama.cpp` con verificación **SHA-256** (solo dentro de `bin/`).
4. **Verificaciones previas**: comprueba librerías en Linux (`ldd`), compatibilidad de driver NVIDIA/CUDA (`CUDA Version` / `CUDA UMD Version`) y actualizaciones en GitHub (timeout `3.5s`; tras 3 fallos seguidos arranca directo en local con aviso).
5. **Flujo guiado en 3 pasos**:
   - **Paso 1 / 3 — Modelo**: lista tus `.gguf` con tamaño, parámetros/cuantización, ajuste real a VRAM/RAM y velocidad medida (si existe benchmark).
   - **Paso 2 / 3 — ¿Con qué gráfica / motor arrancar?**: muestra **todas** las GPUs reales detectadas (más **Multi-GPU Vulkan** y **Solo CPU**), marcando la opción **★ RECOMENDADA** en `Enter` y avisando si alguna combinación es más lenta (p. ej. `TQ2_0` en CUDA estándar o GPU antigua sin FP16).
   - **Paso 3 / 3 — Modo y perfil**:
     - `Enter` → **Navegador** (`llama-server` + API local, puerto libre automático y apertura de navegador)
     - `1` → **Terminal** (`llama-cli`, ligero y directo)
     - `2` → **Perfiles rápidos** (chat rápido, código con `ngram-cache`, textos largos `q8_0`, razonamiento con límite de *thinking*, ahorro de memoria `q4_0`, **Router multi-modelo**, **Red local LAN** con API key opcional)
     - `3` → **Auto-Benchmark** (`llama-bench -o json`, mide todas tus GPUs reales y guarda la mejor para este PC)
     - `4` → **Ajustes avanzados** (`-ngl`, `--fit-target`, `-c`, `-ctk/-ctv`, `-fa`, `-b/-ub`, `-t/-tb`, `-lm`, *thinking*, muestreo completo, `--spec-type`, `mmproj`, red/API y argumentos extra, con vista previa del comando en tiempo real)
     - `5` → **Actualizar `llama.cpp`** (descarga/organiza en `bin/` con SHA-256)
     - `6` → **Re-verificar entorno** (resetea contadores de fallos y vuelve a comprobar librerías/CUDA/red)
     - `G` → **Cambiar de gráfica/motor** (vuelve al Paso 2)

## Comandos rápidos

```bash
# Descargar o actualizar binarios portables de llama.cpp dentro de bin/
python3 launcher.py --setup

# Ver qué archivos, tamaños y SHA-256 se descargarían sin bajar nada
python3 launcher.py --setup-dry-run

# Descargar packs concretos
python3 launcher.py --setup --setup-targets win,win-cuda,linux

# Verificar Python, venv y requirements.txt sin arrancar
python3 launcher.py --check-env

# Analizar hardware, verificaciones previas, modelos y comando recomendado
python3 launcher.py --inspect
python3 launcher.py --inspect --json

# Omitir comprobación de actualizaciones o forzar re-verificación
python3 launcher.py --skip-update-check
python3 launcher.py --force-check

# Previsualizar comando final o arrancar en modo router
python3 launcher.py --model qwen --mode browser --dry-run
python3 launcher.py --mode router --dry-run
```

*(En Windows puedes pasar cualquiera de estos flags a `launch_server.bat`, p. ej. `launch_server.bat --inspect`.)*

## Notas técnicas

- En **Linux sin GPU** (o con renderizadores software como `llvmpipe`/`swiftshader`), cae automáticamente a **Solo CPU** usando los núcleos físicos en `-t`; `llama-cli`/`llama-server` no requieren `libvulkan.so.1` para CPU (solo librerías estándar como `libgomp1`, `libssl3`, `libstdc++6`).
- En **Vulkan**, la primera respuesta puede tardar un poco más mientras compila shaders; a partir de la segunda alcanza su velocidad normal.
- Los fallos consecutivos de un motor (3 seguidos) activan un aviso y priorizan una alternativa funcional (Vulkan o CPU) automáticamente.

## ¿Problemas o sugerencias?

Si encuentras cualquier fallo, incompatibilidad con tu gráfica/sistema o tienes una idea de mejora, abrir un **Issue** ayuda muchísimo:
- https://github.com/Meliodas-96/Portable-AI-USB/issues

Incluye tu sistema operativo, GPU/CPU y la salida de `--check-env` o `--inspect` (revisando no compartir rutas ni datos personales).

## Licencia

Distribuido bajo una **Licencia Personalizada de Uso Libre No Comercial** ([LICENSE](LICENSE), derivada de la estructura de MIT):
- **Cualquier persona** puede usarlo **gratis** para uso personal y educativo (no para venderlo ni cobrar por él).
- **Ninguna empresa** puede venderlo, modificarlo, cambiarlo ni redistribuir versiones alteradas; solo usarlo tal cual sin fines comerciales.
- Para cualquier otro uso, contacta antes con `Meliodas-96` a través de un Issue en GitHub.
