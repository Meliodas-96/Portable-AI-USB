# Portable-AI-USB

Lanzador portátil y dinámico para ejecutar modelos **GGUF** con **llama.cpp** desde un USB o carpeta local en **Windows** y **Linux**, optimizando automáticamente el motor gráfico, la memoria y los parámetros según el hardware real de cada equipo.

> Este repositorio incluye **toda la estructura de carpetas, scripts y configuración**. Los **modelos `.gguf`** (varios GB) y los **binarios de `llama.cpp`** (especialmente CUDA, que supera el límite de 100 MB/archivo de GitHub) no se almacenan en Git; consulta el paso a paso inferior.

## Estructura completa del proyecto

```text
Portable-AI-USB/
├── iniciar-win.bat              # Arrancador Windows (verifica/instala Python)
├── lanzar-linux.sh              # Arrancador Linux (LF, verifica/instala Python)
├── launcher.py                  # Motor principal Python (sin dependencias externas)
├── requirements.txt             # Dependencias opcionales (vacío por defecto)
├── LICENSE                      # Licencia MIT personalizada
├── .gitattributes               # Fuerza LF/CRLF correctos entre Windows y Linux
├── .gitignore                   # Excluye modelos, binarios y perfiles locales
├── config/
│   ├── compat.json              # Reglas cuantización <-> backend y presets
│   └── profiles/                # Benchmarks guardados por PC (local, ignorado)
├── bin/
│   ├── LEEME.md                 # Instrucciones de binarios de llama.cpp
│   ├── win/                     # Windows Vulkan (descomprimido)
│   ├── win-cuda/                # Windows NVIDIA CUDA (descomprimido)
│   ├── linux/                   # Linux Vulkan (.tar.gz o descomprimido)
│   └── linux-cuda/              # Linux NVIDIA CUDA (opcional, .tar.gz o descomprimido)
└── modelos/
    └── LEEME.md                 # Instrucciones para añadir modelos .gguf
```

*(Opcional: también detecta `bin/win-cuda-custom/`, `bin/linux-cuda-custom/`, `bin/win-rocm/` y `bin/linux-rocm/` si quieres añadir forks parcheados o builds AMD ROCm.)*

## Paso a paso para arrancar desde cero

### Paso 1 — Clonar o copiar en tu USB / disco
```bash
git clone https://github.com/Meliodas-96/Portable-AI-USB.git
cd Portable-AI-USB
```
*(En USB, `exFAT` funciona tanto en Windows como en Linux; el lanzador ajusta automáticamente `-lm none` y extrae los binarios Linux en `/tmp`.)*

### Paso 2 — Descargar los binarios de `llama.cpp`
Ve a los [Releases oficiales de llama.cpp](https://github.com/ggml-org/llama.cpp/releases) y coloca los archivos según los sistemas que vayas a usar:

1. **Windows (recomendado para AMD/Intel y modelos ternarios `TQ2_0`/`TQ1_0`)**:
   - Descarga `llama-*-bin-win-vulkan-x64.zip` y descomprímelo dentro de `bin/win/`.
2. **Windows con gráfica NVIDIA (máxima velocidad en modelos estándar)**:
   - Descarga `llama-*-bin-win-cuda-12.*-x64.zip` **y** `cudart-llama-bin-win-cuda-12.*-x64.zip`, y descomprímelos ambos dentro de `bin/win-cuda/`.
3. **Linux (GPU AMD/Intel/NVIDIA vía Vulkan o Solo CPU)**:
   - Descarga `llama-*-bin-ubuntu-vulkan-x64.tar.gz` y déjalo **directamente dentro de `bin/linux/`** (no hace falta descomprimirlo; `launcher.py` lo extrae automáticamente en `/tmp` y detecta cambios con `.stamp`).
4. **Linux con gráfica NVIDIA (opcional)**:
   - Si añades un tarball CUDA de Linux en `bin/linux-cuda/`, tendrá prioridad en modelos estándar.

### Paso 3 — Añadir modelos `.gguf`
Copia uno o varios archivos `.gguf` dentro de `modelos/`:
- **Uso general con GPU**: cuantizaciones estándar como `Q4_K_M`, `Q5_K_M` o `Q8_0`.
- **Modelos con visión (`mmproj`)**: crea una subcarpeta dentro de `modelos/` y mete juntos el modelo y su `mmproj-*.gguf` (ej. `modelos/mi-modelo-vl/`).
- **Portátiles sin gráfica (Solo CPU)**: incluye algún modelo ligero (`1.5B`–`4B` en `Q4_K_M`) para buena velocidad con poca RAM.

### Paso 4 — Arrancar en Windows
1. Haz doble clic en `iniciar-win.bat` (o ejecútalo desde terminal).
2. Comprueba automáticamente si tienes **Python 3.8+** (si no está, te pregunta si quieres instalarlo con `winget` en modo usuario).
3. Comprueba `requirements.txt` (como está vacío, arranca directo sin crear un `venv` innecesario).
4. Muestra el análisis real de tu equipo (CPU física/lógica, RAM libre, GPUs con VRAM libre real y tipo de disco).
5. **Elige el número del modelo** (o pulsa `Enter` para `[0]`).
6. **Elige cómo arrancarlo**:
   - `Enter` → **Navegador** (`llama-server` en `http://127.0.0.1:8080`, busca puerto libre y abre el navegador automáticamente al estar listo).
   - `1` → **Terminal** (`llama-cli`, ligero y directo en consola).
   - `2` → **Asistente rápido** (2–3 preguntas: tipo de uso, *thinking* y modo).
   - `3` → **Auto-Benchmark** (`llama-bench -o json`, mide motores reales en tu PC y guarda el ganador localmente).
   - `4` → **Personalizar avanzado** (motor, GPU exacta o multi-GPU, `-ngl`, contexto, KV `f16`/`q8_0`/`q4_0`, Flash Attention, `-lm`, hilos, *thinking*, `ngram-cache` y puerto).

### Paso 5 — Arrancar en Linux
1. Abre una terminal dentro de la carpeta del proyecto.
2. Ejecuta:
   ```bash
   chmod +x lanzar-linux.sh   # Solo necesario en discos Linux (ext4/btrfs); en exFAT usa bash directamente
   ./lanzar-linux.sh
   ```
   *(Si el USB es `exFAT` montado con `noexec`, ejecútalo con `bash lanzar-linux.sh`.)*
3. Comprueba `python3` ≥ 3.8 (y `python3-venv` solo si añades paquetes a `requirements.txt`); si falta, ofrece instalarlo con `apt`/`dnf`/`pacman`/`zypper`/`apk`.
4. Si no hay binarios extraídos o cambió el `.tar.gz`, descomprime en `/tmp/llama-portable-linux/<backend>`.
5. Sigue el mismo menú interactivo que en Windows. En portátiles sin GPU (o con Renderizadores software como `llvmpipe`/`swiftshader`), cae automáticamente a **Solo CPU** usando los núcleos físicos en `-t`.

## Qué hace automáticamente por dentro

- **Detección real de GPU y VRAM libre** vía `llama-bench --list-devices` (evita el límite de 4 GB de WMI en Windows).
- **Aislamiento multi-GPU**: fija la mejor GPU con `-dev` para no mezclar una GPU dedicada moderna con una secundaria antigua o integrada.
- **Inspector binario GGUF** (sin cargar los pesos): arquitectura, tamaño, cuantización (`file_type`), `context_length`, MoE, soporte de *thinking*, `prism.hadamard`, muestreo embebido y `mmproj`.
- **Reglas backend ↔ cuantización** ([config/compat.json](config/compat.json)): prioriza Vulkan o `*-custom` en modelos ternarios `TQ2_0`/`TQ1_0` y CUDA/ROCm/Vulkan en cuantizaciones estándar.
- **Gestión de `venv` lógica** ([requirements.txt](requirements.txt)): sin dependencias externas arranca directo y offline; si agregas paquetes, usa `.venv-win` (Windows), `.venv-linux` (discos POSIX) o `~/.cache/ai-portable/venv-linux` (USB `exFAT`/`noexec`).

## Comandos rápidos de diagnóstico

```bash
# Comprobar Python, venv y requirements.txt sin arrancar modelos
python3 launcher.py --check-env

# Analizar hardware, modelos detectados y comando exacto recomendado
python3 launcher.py --inspect
python3 launcher.py --inspect --json

# Previsualizar comando final para un modelo sin ejecutarlo
python3 launcher.py --model qwen --mode browser --dry-run

# Forzar creación/uso del venv aunque requirements.txt esté vacío
python3 launcher.py --force-venv --check-env
```

*(En Windows también puedes pasar estos flags a `iniciar-win.bat`, p. ej. `iniciar-win.bat --inspect`.)*

## Notas técnicas

- En **Linux sin GPU**, `llama-cli`/`llama-server` no necesitan `libvulkan.so.1` para correr en CPU; solo las librerías estándar (`libgomp1`, `libssl3`, `libstdc++6`).
- Los perfiles de benchmark (`config/profiles/*.json`), los binarios de `bin/` y los modelos de `modelos/` quedan ignorados por [.gitignore](.gitignore).

## Licencia

Distribuido bajo una **Licencia MIT Personalizada** ([LICENSE](LICENSE)): libre para personas individuales, estudiantes, desarrolladores independientes, comunidad open-source, ONG y equipos pequeños, con restricción expresa de uso, redistribución o entrenamiento por parte de grandes empresas de IA sin autorización previa por escrito de `Meliodas-96`.
