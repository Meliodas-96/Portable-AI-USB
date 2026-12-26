#!/usr/bin/env python3
"""Punto de entrada fino para Portable-AI-USB (launch_server.bat / launch_server.sh)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_portable.cli import main

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve()))
