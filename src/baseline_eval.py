"""Phase 1 baseline evaluation on unpruned Qwen3.5-4B."""
import os, sys, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
MODEL = "C:/models/qwen3.5-4b"
# ensure cwd project root
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root)
print("Running baseline eval on", MODEL)
subprocess.run([sys.executable, "src/evaluate.py", MODEL], check=False)
