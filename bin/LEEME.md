# Estructura portable de binarios de llama.cpp (no incluidos en Git)

No necesitas descargar estos archivos a mano ni instalar `llama.cpp` en el sistema:
`launcher.py` los descarga, valida y organiza automáticamente dentro de estas carpetas la primera vez que arrancas (o cuando ejecutas `launcher.py --setup`).

- `bin/win/` -> Windows Vulkan (`llama-b*-bin-win-vulkan-x64.zip`, extraído aquí). Recomendado para AMD/Intel y para modelos ternarios `TQ2_0` / `TQ1_0`.
- `bin/win-cuda/` -> Windows NVIDIA CUDA (`llama-b*-bin-win-cuda-12.*-x64.zip` + `cudart-llama-bin-win-cuda-12.*-x64.zip`, extraídos aquí). Recomendado para NVIDIA con modelos estándar.
- `bin/linux/` -> Linux Vulkan (`llama-b*-bin-ubuntu-vulkan-x64.tar.gz`, se guarda comprimido para funcionar desde USB `exFAT` y se extrae en `/tmp` al arrancar).
- `bin/linux-cuda/` -> *(Opcional)* Linux NVIDIA CUDA (`llama-b*-bin-ubuntu-cuda-12.*-x64.tar.gz` + `cudart-llama-b*-bin-ubuntu-cuda-12.*-x64.tar.gz`).

Carpetas opcionales avanzadas (si quieres añadirlas manualmente):
- `bin/win-cuda-custom/` y `bin/linux-cuda-custom/` -> forks parcheados de `llama.cpp`.
- `bin/win-rocm/` y `bin/linux-rocm/` -> builds AMD ROCm.

Nota: Los binarios CUDA superan el límite de 100 MB por archivo de GitHub, por lo que no se suben al repositorio.
