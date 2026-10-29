"""Run setup/validation commands with raw, timestamped evidence and exit codes."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root = Path(__file__).resolve().parent
env = os.environ.copy()
env["MAMBA_ROOT_PREFIX"] = str(root / ".runtime" / "mamba")
env["PYTHONNOUSERSITE"] = "1"
env["PIP_CACHE_DIR"] = str(root / ".runtime" / "pip-cache")
env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
env["PYTHONUTF8"] = "1"
env["HF_HOME"] = str(root / ".runtime" / "hf-cache")
env["TORCH_HOME"] = str(root / ".runtime" / "torch-cache")
command = sys.argv[1:]
if not command:
    raise SystemExit("Supply an executable and arguments.")
if Path(command[0]).name.lower() == "micromamba.exe" and "run" in command[1:3]:
    # The local environment persists these settings in conda-meta/state.
    # Let activation supply them without duplicate-variable warnings.
    for key in ("PYTHONNOUSERSITE", "HF_HOME", "TORCH_HOME"):
        env.pop(key, None)
header = {"time": datetime.datetime.now().astimezone().isoformat(),
          "cwd": str(Path.cwd()), "argv": command,
          "isolation": {k: env.get(k, "provided by local environment activation") for k in ["MAMBA_ROOT_PREFIX", "PYTHONNOUSERSITE", "HF_HOME", "TORCH_HOME"]}}
print(json.dumps(header), flush=True)
with (root / "command_evidence.txt").open("a", encoding="utf-8") as log:
    log.write("\n" + json.dumps(header) + "\n")
    log.flush()
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    code = process.wait()
    print("EXIT_CODE:", code, flush=True)
    log.write("\nEXIT_CODE: " + str(code) + "\n")
sys.exit(code)
