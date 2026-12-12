"""Vercel Serverless WSGI Entrypoint for Pneumonia CAD v2."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Use writable /tmp directory on serverless platforms
if os.environ.get("VERCEL"):
    os.environ.setdefault("UPLOAD_DIR", "/tmp/uploads")

from app import app, load_trained_models

load_trained_models()
