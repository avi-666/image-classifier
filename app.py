"""Hugging Face Spaces Entrypoint for Streamlit Image Classifier Dashboard."""
from __future__ import annotations

import runpy
from pathlib import Path

# Run the dashboard app located in dashboard/app.py
dashboard_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
runpy.run_path(str(dashboard_path), run_name="__main__")
