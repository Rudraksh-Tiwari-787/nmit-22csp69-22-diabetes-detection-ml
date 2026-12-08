"""Run the whole project end to end: data -> validation -> models -> ablation -> SHAP -> figures -> saved models for the app."""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["generate_data.py", "validate_data.py", "train_evaluate.py", "ablation.py", "explain_shap.py", "make_figures.py",
         "export_models.py"]

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    t = time.time()
    subprocess.run([sys.executable, str(SRC / step)], cwd=SRC, check=True)
    print(f"--- {step} finished in {time.time() - t:.0f} s", flush=True)
