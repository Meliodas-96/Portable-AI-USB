# Estructura de binarios de llama.cpp (no incluidos en Git)

Descarga los binarios oficiales desde:
https://github.com/ggml-org/llama.cpp/releases

Coloca cada paquete en su subcarpeta correspondiente:

- `bin/win/` -> Windows Vulkan (`llama-*-bin-win-vulkan-x64.zip`, descomprimido aquí). Recomendado para AMD/Intel y para modelos ternarios `TQ2_0` / `TQ1_0`.
- `bin/win-cuda/` -> Windows NVIDIA CUDA (`llama-*-bin-win-cuda-12.*-x64.zip` + `cudart-llama-bin-win-cuda-12.*-x64.zip`, descomprimidos aquí). Recomendado para NVIDIA con modelos estándar (`Q4_K_M`, `Q5_K_M`, `Q8_0`, etc.).
- `bin/linux/` -> Linux Vulkan (`llama-*-bin-ubuntu-vulkan-x64.tar.gz`, puede dejarse comprimido en `.tar.gz` — `launcher.py` lo descomprime en `/tmp` para funcionar también desde USB `exFAT`).
- `bin/linux-cuda/` -> *(Opcional)* Linux NVIDIA CUDA (`.tar.gz` o binarios descomprimidos).

Carpetas opcionales avanzadas (puedes crearlas manualmente si las necesitas):
- `bin/win-cuda-custom/` y `bin/linux-cuda-custom/` -> forks parcheados de `llama.cpp` (p. ej. soporte CUDA nativo para formatos ternarios especiales).
- `bin/win-rocm/` y `bin/linux-rocm/` -> builds oficiales AMD ROCm.

Nota: Los binarios CUDA superan el límite de 100 MB por archivo de GitHub, por lo que no se suben al repositorio.
