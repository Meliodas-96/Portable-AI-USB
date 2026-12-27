# Carpeta de modelos GGUF (no incluidos en Git)

Copia aquí cualquier modelo en formato `.gguf`. `launcher.py` los detecta y analiza automáticamente al arrancar (no hace falta editar ningún script).

## Consejos rápidos

- **Modelos estándar** (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`): mayor velocidad en NVIDIA vía CUDA (`bin/win-cuda/` o `bin/linux-cuda/`), o AMD/Intel vía Vulkan.
- **Modelos ternarios** (`TQ2_0`, `TQ1_0`): `launcher.py` prioriza automáticamente Vulkan o un fork `*-custom` para evitar el fallback lento a CPU de CUDA estándar.
- **Modelos con visión (`mmproj`)**: coloca cada modelo y su `mmproj-*.gguf` juntos dentro de su propia subcarpeta (por ejemplo `modelos/mi-modelo-vl/`) para que se emparejen automáticamente con `-mm`.
- **Portátiles sin gráfica (Solo CPU)**: añade algún modelo ligero (`1.5B`–`4B` en `Q4_K_M`) para respuestas ágiles con poca RAM.
- **Limpieza / reinstalación**: el descargador guarda cada repositorio en su propia subcarpeta (`modelos/<repo>/`). Si quieres borrar todos los modelos, conserva únicamente `.gitkeep` y este `LEEME.md`.
