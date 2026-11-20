"""LAION-C P1 (DOCO+P1 seed 1) cache builder = preprocessing_table1.runner with the LAION patch installed."""
import os
import sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research_integration.laion_c import patch  # noqa: E402,F401  (must precede the runner import)
from research_integration.preprocessing_table1 import runner  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--output-root" not in argv:
        argv += ["--output-root", str(patch.LAION_P1_ROOT)]
    if "--data-root" not in argv:
        argv += ["--data-root", "E:/DOCO"]
    sys.exit(runner.main(argv))
