#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$BASE_DIR/launcher.py"
REQ_FILE="$BASE_DIR/requirements.txt"

if [ ! -f "$LAUNCHER" ]; then
    echo "[!] No se encontro '$LAUNCHER'."
    exit 1
fi

has_python38() {
    command -v python3 >/dev/null 2>&1 || return 1
    python3 -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)" >/dev/null 2>&1
}

has_active_reqs() {
    [ -f "$REQ_FILE" ] || return 1
    grep -Eq '^[[:space:]]*[^#[:space:]]' "$REQ_FILE"
}

has_venv_module() {
    python3 -c "import venv" >/dev/null 2>&1
}

install_python_pkg() {
    local need_venv="$1"
    local sudo_cmd=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
        sudo_cmd="sudo"
    elif [ "$(id -u)" -ne 0 ]; then
        echo "[!] Necesitas permisos de root o sudo para instalar paquetes del sistema."
        return 1
    fi

    if command -v apt-get >/dev/null 2>&1; then
        $sudo_cmd apt-get update
        if [ "$need_venv" -eq 1 ]; then
            $sudo_cmd apt-get install -y python3 python3-venv
        else
            $sudo_cmd apt-get install -y python3
        fi
    elif command -v dnf >/dev/null 2>&1; then
        $sudo_cmd dnf install -y python3
    elif command -v pacman >/dev/null 2>&1; then
        $sudo_cmd pacman -Sy --noconfirm python
    elif command -v zypper >/dev/null 2>&1; then
        $sudo_cmd zypper --non-interactive install python3
    elif command -v apk >/dev/null 2>&1; then
        $sudo_cmd apk add --no-cache python3
    else
        echo "[!] No se detecto gestor de paquetes compatible (apt/dnf/pacman/zypper/apk)."
        echo "    Instala Python 3.8+ manualmente y vuelve a ejecutar ./lanzar-linux.sh"
        return 1
    fi
}

NEED_VENV=0
if has_active_reqs; then
    NEED_VENV=1
fi
for arg in "$@"; do
    [ "$arg" = "--force-venv" ] && NEED_VENV=1
done

# 1) Verificar Python 3.8+
if ! has_python38; then
    echo ""
    echo "[!] No se encontro Python 3.8+ en este equipo."
    read -rp "¿Instalar Python 3 automaticamente con tu gestor de paquetes? (S/n): " ans
    case "${ans,,}" in
        n|no) echo "Cancelado."; exit 1 ;;
    esac
    install_python_pkg "$NEED_VENV"
    if ! has_python38; then
        echo "[!] Python 3.8+ sigue sin estar disponible."
        exit 1
    fi
fi

# 2) Si hay paquetes en requirements.txt (o --force-venv), asegurar modulo venv
if [ "$NEED_VENV" -eq 1 ] && ! has_venv_module; then
    echo ""
    echo "[!] Falta el modulo 'venv' de Python (necesario por requirements.txt)."
    read -rp "¿Instalar python3-venv automaticamente? (S/n): " ans
    case "${ans,,}" in
        n|no) echo "Cancelado."; exit 1 ;;
    esac
    install_python_pkg 1
    if ! has_venv_module; then
        echo "[!] No se pudo activar el modulo venv de Python."
        exit 1
    fi
fi

# 3) Delegar verificacion de venv, dependencias y arranque a launcher.py
exec python3 "$LAUNCHER" "$@"
