# Portable-AI-USB

Lanzador portátil y dinámico para ejecutar modelos **GGUF** con **llama.cpp** desde un USB o carpeta local en **Windows** y **Linux**, optimizando automáticamente el motor gráfico, la memoria y los parámetros según el hardware real de cada equipo.

> Este repositorio contiene únicamente los scripts y reglas de configuración. **No incluye binarios de `llama.cpp` ni modelos `.gguf`.**

## Características principales

- **Un solo motor en Python** ([launcher.py](launcher.py)): sin dependencias externas obligatorias (solo librería estándar de Python 3.8+).
- **Arranque limpio multiplataforma**:
  - Windows: [iniciar-win.bat](iniciar-win.bat) verifica Python 3.8+ (descartando el stub de Microsoft Store), ofrece instalarlo con `winget` si falta y lanza `launcher.py`.
  - Linux: [lanzar-linux.sh](lanzar-linux.sh) verifica `python3` (y `python3-venv` solo si hace falta), ofrece instalarlo con `apt`/`dnf`/`pacman`/`zypper`/`apk` y lanza `launcher.py`.
- **Gestión inteligente de `venv`** ([requirements.txt](requirements.txt)):
  - Si no hay paquetes externos configurados, arranca al instante y 100 % offline sin crear un `venv` vacío.
  - Si agregas paquetes a `requirements.txt`, crea y valida automáticamente el entorno virtual (`.venv-win` en Windows, `.venv-linux` en discos Linux POSIX o `~/.cache/ai-portable/venv-linux` si el USB es `exFAT`/`noexec`).
- **Detección real de hardware**:
  - CPU física vs hilos lógicos (`-t` / `-tb`), RAM libre/total y tipo de almacenamiento (`USB/exFAT` → `-lm none`; disco local → `-lm auto`).
  - Todas las GPUs con **VRAM libre real** vía `llama-bench --list-devices` (evita el límite de 4 GB de WMI en Windows y puntúa capacidades como FP16/matrix cores).
  - Filtra renderizadores Vulkan por software (`llvmpipe`, `lavapipe`, `swiftshader`, `softpipe`) y cae limpiamente a modo **Solo CPU** en portátiles sin gráfica.
- **Aislamiento en equipos multi-GPU**: fija la mejor GPU con `-dev` para evitar repartir capas con una secundaria más lenta o una integrada.
- **Inspector binario de cabeceras GGUF** (sin cargar los pesos): detecta arquitectura, tamaño, cuantización (`file_type`), `context_length`, MoE, soporte de razonamiento (*thinking*), `prism.hadamard`, muestreo embebido y proyectores `mmproj`.
- **Selección inteligente backend ↔ cuantización** ([config/compat.json](config/compat.json)):
  - Modelos estándar (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ*`, etc.): prioriza CUDA / ROCm / Vulkan.
  - Modelos ternarios (`TQ2_0`, `TQ1_0`): prioriza un fork parcheado (`*-custom`) o Vulkan, avisando si se fuerza CUDA estándar (que puede caer a CPU).
- **Modos de arranque**:
  - `Enter`: **Navegador** (`llama-server` + API local OpenAI-compatible, busca puerto libre desde `8080` y abre el navegador al estar listo).
  - `1`: **Terminal** (`llama-cli`, ligero y directo en consola).
  - `2`: **Asistente rápido** (2–3 preguntas: tipo de uso, *thinking* y modo).
  - `3`: **Auto-Benchmark** (`llama-bench -o json`): mide motores reales en el equipo actual y guarda el ganador localmente en `config/profiles/` (ignorado por Git).
  - `4`: **Personalización avanzada** (motor, GPU exacta o multi-GPU, `-ngl`, contexto, caché KV `f16`/`q8_0`/`q4_0`, Flash Attention, `-lm`, hilos CPU, *thinking*, `ngram-cache` y puerto).
- **Compatibilidad Linux en USB `exFAT`**: extrae automáticamente los `.tar.gz` en `/tmp/llama-portable-linux/<backend>` usando un marcador `.stamp` para re-extraer solo cuando cambia el archivo.

## Estructura esperada de carpetas

```text
Portable-AI-USB/
├── iniciar-win.bat          # Arrancador Windows
├── lanzar-linux.sh          # Arrancador Linux (LF)
├── launcher.py              # Motor principal Python
├── requirements.txt         # Dependencias opcionales (vacío por defecto)
├── config/
│   ├── compat.json          # Reglas cuantización <-> backend y presets
│   └── profiles/            # (local, ignorado en Git) benchmarks por PC
├── bin/                     # (local, ignorado en Git) binarios de llama.cpp
│   ├── win-cuda/            # Release Windows CUDA (opcional)
│   ├── win-cuda-custom/     # Fork parcheado Windows CUDA (opcional)
│   ├── win-rocm/            # Release Windows ROCm (opcional)
│   ├── win/                 # Release Windows Vulkan
│   ├── linux/               # Release Linux Vulkan (.tar.gz o extraído)
│   ├── linux-cuda/          # Release Linux CUDA (opcional, .tar.gz o extraído)
│   ├── linux-cuda-custom/   # Fork parcheado Linux CUDA (opcional)
│   └── linux-rocm/          # Release Linux ROCm (opcional)
└── modelos/                 # (local, ignorado en Git) tus archivos .gguf
    ├── modelo-ejemplo.gguf
    └── modelo-vision/       # Recomendado: 1 modelo + su mmproj por subcarpeta
        ├── modelo-vl.gguf
        └── mmproj-modelo-vl.gguf
```

## Puesta en marcha

1. Clona o copia este repositorio en tu USB o disco local.
2. Descarga los binarios oficiales desde los [Releases de llama.cpp](https://github.com/ggml-org/llama.cpp/releases) y colócalos en las subcarpetas de `bin/` correspondientes.
3. Añade uno o varios modelos en formato `.gguf` dentro de `modelos/`.
   - Para equipos sin GPU o con poca RAM, se recomiendan modelos pequeños (`1.5B`–`4B` en `Q4_K_M`).
   - En modelos con visión, guarda cada modelo y su `mmproj-*.gguf` juntos en una subcarpeta propia.
4. Ejecuta:
   - **Windows**: doble clic en `iniciar-win.bat`
   - **Linux**: `chmod +x lanzar-linux.sh && ./lanzar-linux.sh` (o `bash lanzar-linux.sh` si el USB es `exFAT` con `noexec`)

## Opciones por línea de comandos

```bash
# Comprobar Python, estado del venv y requirements.txt sin arrancar
python3 launcher.py --check-env

# Analizar hardware, modelos y ver el comando recomendado (texto o JSON)
python3 launcher.py --inspect
python3 launcher.py --inspect --json

# Mostrar comando final de un modelo concreto sin ejecutarlo
python3 launcher.py --model qwen --mode browser --dry-run

# Forzar creación/uso del venv aunque requirements.txt esté vacío
python3 launcher.py --force-venv --check-env
```

*(En Windows puedes pasar cualquiera de estos flags directamente a `iniciar-win.bat`, por ejemplo `iniciar-win.bat --inspect`.)*

## Notas técnicas

- En **Linux sin GPU**, `llama-cli`/`llama-server` no requieren tener `libvulkan.so.1` instalado para ejecutar en CPU; solo las librerías estándar del sistema (`libgomp1`, `libssl3`, `libstdc++6`).
- Si añades nuevas cuantizaciones o cambias preferencias entre backends, edita [config/compat.json](config/compat.json).
- Los perfiles de rendimiento (`config/profiles/`), binarios (`bin/`), modelos (`modelos/`) y entornos virtuales están excluidos en [.gitignore](.gitignore) para no subir archivos pesados ni datos locales del equipo.

## Licencia

Distribuido bajo una **Licencia MIT Personalizada** ([LICENSE](LICENSE)): libre para personas individuales, estudiantes, desarrolladores independientes, comunidad open-source, ONG y equipos pequeños, con restricción expresa de uso, redistribución o entrenamiento por parte de grandes empresas de IA sin autorización previa por escrito de `Meliodas-96`.
