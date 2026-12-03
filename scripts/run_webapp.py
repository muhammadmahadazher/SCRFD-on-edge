#!/usr/bin/env python3
"""Entrypoint wrapper for SCRFD-on-edge local web app CLI."""

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scrfd_edge.webapp.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
