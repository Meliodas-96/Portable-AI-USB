# Portable-AI-USB

Lanzador portátil y dinámico para ejecutar modelos **GGUF** con **llama.cpp** desde un USB o carpeta local en **Windows** y **Linux**, optimizando automáticamente el motor gráfico, la memoria y los parámetros según el hardware real de cada equipo.

- **No instala `llama.cpp` en el sistema**: el propio [launcher.py](launcher.py) descarga y organiza los binarios oficiales **directamente dentro de `bin/`**.
- **Los modelos `.gguf`** no se suben a Git por su tamaño; solo se añaden manualmente en `modelos/`.

## Estructura completa del proyecto

```text
Portable-AI-USB/
├── iniciar-win.bat              # Arrancador Windows (verifica/instala Python)
├── lanzar-linux.sh              # Arrancador Linux (LF, verifica/instala Python)
├── launcher.py                  # Motor principal Python (gestor de binarios + lanzador)
├── requirements.txt             # Dependencias opcionales (vacío por defecto)
├── LICENSE                      # Licencia MIT personalizada
├── .gitattributes               # Fuerza LF/CRLF correctos entre Windows y Linux
├── .gitignore                   # Excluye modelos, binarios y perfiles locales
├── config/
│   ├── compat.json              # Reglas cuantización <-> backend y presets
│   └── profiles/                # Benchmarks guardados por PC (local, ignorado)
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
*(En USB, `exFAT` funciona tanto en Windows como en Linux; el lanzador usa `-lm none` automáticamente y extrae los binarios Linux en `/tmp`.)*

### Paso 2 — Añadir tus modelos `.gguf`
Copia uno o varios modelos en formato `.gguf` dentro de `modelos/`:
- **Uso general con GPU**: cuantizaciones estándar como `Q4_K_M`, `Q5_K_M` o `Q8_0`.
- **Modelos con visión (`mmproj`)**: coloca cada modelo y su `mmproj-*.gguf` juntos en una subcarpeta propia (ej. `modelos/mi-modelo-vl/`).
- **Portátiles sin gráfica (Solo CPU)**: incluye algún modelo ligero (`1.5B`–`4B` en `Q4_K_M`) para ir fluido con poca RAM.

### Paso 3 — Arrancar (el script descarga `llama.cpp` por ti)
- **Windows**: haz doble clic en `iniciar-win.bat`
- **Linux**: abre terminal en la carpeta y ejecuta `./lanzar-linux.sh` *(si el USB es `exFAT` con `noexec`, usa `bash lanzar-linux.sh`)*

Al arrancar por primera vez ocurrirá todo en orden:
1. Comprueba si tienes **Python 3.8+** (si falta, ofrece instalarlo con `winget` en Windows o `apt`/`dnf`/`pacman`/`zypper`/`apk` en Linux).
2. Comprueba `requirements.txt` (si no agregaste paquetes extra, arranca directo sin crear un `venv` vacío).
3. Detecta que `bin/` está vacío y te ofrece descargar y organizar **automáticamente** `llama.cpp` desde las Releases oficiales de `ggml-org/llama.cpp` **solo dentro de `bin/`** (sin tocar el sistema):
   - `Enter` → recomendados para este equipo (Vulkan, o Vulkan + CUDA si detecta NVIDIA).
   - `1` → Solo Vulkan (~28–30 MB; AMD/Intel/NVIDIA/CPU).
   - `2` → Solo CUDA (NVIDIA).
   - `3` → Pack USB Windows + Linux (`win`, `win-cuda`, `linux`).
   - `4` → Pack USB completo (`win`, `win-cuda`, `linux`, `linux-cuda`).
   - `5` → Elegir manualmente.
4. Analiza tu equipo real (CPU física/lógica, RAM libre, GPUs con VRAM libre real y tipo de disco).
5. **Elige tu modelo** (`Enter` = `[0]`) y **cómo arrancarlo**:
   - `Enter` → **Navegador** (`llama-server` en `http://127.0.0.1:8080`, puerto libre automático y apertura del navegador).
   - `1` → **Terminal** (`llama-cli`, ligero y rápido).
   - `2` → **Asistente rápido** (2–3 preguntas: tipo de uso, *thinking* y modo).
   - `3` → **Auto-Benchmark** (`llama-bench -o json`, mide motores reales en este PC y guarda el ganador localmente).
   - `4` → **Personalizar avanzado** (motor, GPU exacta o multi-GPU, `-ngl`, contexto, KV `f16`/`q8_0`/`q4_0`, Flash Attention, `-lm`, hilos, *thinking*, `ngram-cache` y puerto).
   - `5` → **Actualizar `llama.cpp`** (descarga/organiza binarios en `bin/` con verificación **SHA-256** y hasta 3 reintentos).
   - `6` → **Re-verificar entorno y red** (resetea contadores de fallos y vuelve a comprobar librerías, driver CUDA y actualizaciones).

## Comandos útiles (actualización y diagnóstico)

```bash
# Descargar o actualizar binarios portables de llama.cpp dentro de bin/ (con SHA-256)
python3 launcher.py --setup

# Ver qué archivos, tamaños y SHA-256 se descargarían sin bajar nada
python3 launcher.py --setup-dry-run

# Descargar packs concretos de forma directa
python3 launcher.py --setup --setup-targets win,win-cuda,linux

# Comprobar Python, venv y requirements.txt sin arrancar modelos
python3 launcher.py --check-env

# Analizar hardware, verificaciones previas, modelos y comando recomendado
python3 launcher.py --inspect
python3 launcher.py --inspect --json

# Omitir la comprobación de red al arrancar o forzar re-verificación
python3 launcher.py --skip-update-check
python3 launcher.py --force-check

# Previsualizar comando final para un modelo sin ejecutarlo
python3 launcher.py --model qwen --mode browser --dry-run
```

*(En Windows puedes pasar los mismos flags a `iniciar-win.bat`, por ejemplo `iniciar-win.bat --setup` o `iniciar-win.bat --inspect`.)*

## Qué hace automáticamente por dentro

- **Verificación automática en cada arranque**:
  - **Actualizaciones de `llama.cpp`**: comprueba rápidamente GitHub Releases (timeout corto de `3.5s`) comparando con la build local; si falla 3 veces seguidas (p. ej. sin red), arranca directo en local mostrando un `[AVISO]` (se reactiva con `[5]`/`[6]` o `--force-check`).
  - **Driver NVIDIA / CUDA**: lee `nvidia-smi` (compatible con formato clásico `CUDA Version` y moderno `CUDA UMD Version`) y avisa / cambia a Vulkan o CPU si el driver es demasiado antiguo para el binario CUDA.
  - **Librerías del sistema en Linux**: comprueba con `ldd` las librerías obligatorias (`libgomp.so.1`, `libssl.so.3`, etc.) y la opcional `libvulkan.so.1`, sugiriendo el comando de instalación si falta alguna.
  - **Fallback automático tras 3 fallos**: si un motor falla 3 veces seguidas al arrancar, se degrada automáticamente con aviso previo para que el lanzador siga funcionando usando una alternativa disponible.
- **Todo portable dentro de `bin/` (con SHA-256)**: en Windows extrae y aplana las carpetas `bin/win/` y `bin/win-cuda/` verificando `sha256` del `digest` de GitHub (con hasta 3 reintentos y borrando los `.zip` temporales); en Linux guarda los `.tar.gz` (incluyendo `cudart` + `llama` en `bin/linux-cuda/`) y los extrae en `/tmp` con marcador `.stamp` para funcionar desde USB `exFAT`.
- **Detección real de GPU y VRAM libre** vía `llama-bench --list-devices` (evita el límite de 4 GB de WMI en Windows y descarta renderizadores software como `llvmpipe`/`swiftshader`).
- **Aislamiento multi-GPU**: fija la mejor GPU con `-dev` para no mezclar una dedicada moderna con una secundaria antigua o integrada.
- **Inspector binario GGUF** (sin cargar los pesos): arquitectura, tamaño, cuantización (`file_type`), `context_length`, MoE, soporte de *thinking*, `prism.hadamard`, muestreo embebido y `mmproj`.
- **Reglas backend ↔ cuantización** ([config/compat.json](config/compat.json)): prioriza Vulkan o `*-custom` en modelos ternarios `TQ2_0`/`TQ1_0` y CUDA/ROCm/Vulkan en cuantizaciones estándar.
- **Gestión de `venv` lógica** ([requirements.txt](requirements.txt)): sin dependencias externas arranca directo y offline; si agregas paquetes, usa `.venv-win` (Windows), `.venv-linux` (discos POSIX) o `~/.cache/ai-portable/venv-linux` (USB `exFAT`/`noexec`).

## Notas técnicas

- En **Linux sin GPU**, `llama-cli`/`llama-server` no necesitan `libvulkan.so.1` para correr en CPU; solo las librerías estándar (`libgomp1`, `libssl3`, `libstdc++6`).
- Los perfiles de benchmark (`config/profiles/*.json`), los binarios de `bin/` y los modelos de `modelos/` quedan ignorados por [.gitignore](.gitignore).

## ¿Problemas o sugerencias?

Si encuentras cualquier fallo, incompatibilidad con tu gráfica/sistema o tienes una idea de mejora, abrir un **Issue** ayuda muchísimo:
- https://github.com/Meliodas-96/Portable-AI-USB/issues

Si es un error, incluir tu sistema operativo, el tipo de GPU/CPU y la salida de `python3 launcher.py --check-env` o `--inspect` (revisando antes no incluir rutas o datos personales) agiliza mucho la solución.

## Licencia

Distribuido bajo una **Licencia Personalizada de Uso Libre No Comercial** ([LICENSE](LICENSE), derivada de la estructura de MIT):
- **Cualquier persona** puede usarlo **gratis** para uso personal y educativo (no para venderlo ni cobrar por él).
- **Ninguna empresa** puede venderlo, modificarlo, cambiarlo ni redistribuir versiones alteradas; solo usarlo tal cual sin fines comerciales.
- Para cualquier otro uso (modificar para redistribuir, uso comercial, acuerdos, etc.), contacta antes con `Meliodas-96` a través de un Issue en GitHub.
