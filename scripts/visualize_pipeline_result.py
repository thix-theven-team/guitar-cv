"""Standalone entry point for rendering saved ML results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guitarcv_restapi.ml.visualize_pipeline_result import main

if __name__ == "__main__":
    main()
