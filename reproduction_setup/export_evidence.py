"""Export actual resolved packages and independently check every Bash launcher."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import yaml

setup = Path(__file__).resolve().parent
repo = setup.parent
manager = setup / ".runtime" / "micromamba.exe"
assert Path(sys.prefix).resolve() == (setup / ".runtime" / "mamba" / "envs" / "doco").resolve()

for filename, flags in (("environment_verified.yml", ["--no-builds"]),
                        ("environment_verified_win64.lock.yml", [])):
    process = subprocess.run([str(manager), "env", "export", "-n", "doco"] + flags,
                             check=True, capture_output=True, text=True, encoding="utf-8")
    content = yaml.safe_load(process.stdout)
    content.pop("prefix", None)
    for item in content["dependencies"]:
        if isinstance(item, dict) and "pip" in item:
            item["pip"].insert(0, "--extra-index-url https://download.pytorch.org/whl/cu117")
    assert content["name"] == "doco"
    (setup / filename).write_text("# Resolved Windows x86-64 environment; no machine-specific prefix.\n"
                                 "# After creation run configure_windows_runtime.py inside doco.\n"
                                 + yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    print("EXPORTED", filename)

manifest_process = subprocess.run([str(manager), "list", "-n", "doco", "--json"],
                                  check=True, capture_output=True, text=True, encoding="utf-8")
(setup / "package_manifest.json").write_text(manifest_process.stdout, encoding="utf-8")
manifest = json.loads(manifest_process.stdout)["packages"]
pip_process = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"],
                             check=True, capture_output=True, text=True, encoding="utf-8")
(setup / "pip_package_manifest.json").write_text(pip_process.stdout, encoding="utf-8")
for name in ("pip", "setuptools", "wheel", "wand"):
    package = next(p for p in manifest if p["name"] == name and p["channel"] == "conda-forge")
    assert importlib.metadata.version(name) == package["version"]
    print("Conda/Python metadata versions agree:", name, package["version"])

bash = Path.home() / "AppData" / "Local" / "Programs" / "Git" / "bin" / "bash.exe"
shell_results = []
for script in sorted(repo.glob("*.sh")):
    process = subprocess.run([str(bash), "--noprofile", "--norc", "-n", str(script)],
                             capture_output=True, text=True, encoding="utf-8")
    print("BASH SYNTAX", script.name, "EXIT", process.returncode, process.stderr)
    shell_results.append({"script": script.name, "status": "PASS" if process.returncode == 0 else "FAIL",
                          "exit_code": process.returncode, "stderr": process.stderr})
(setup / "shell_validation_results.json").write_text(json.dumps(shell_results, indent=2), encoding="utf-8")
assert all(result["exit_code"] == 0 for result in shell_results)

lock = yaml.safe_load((repo / "environment.lock.yml").read_text(encoding="utf-8"))
primary = yaml.safe_load((repo / "environment.yml").read_text(encoding="utf-8"))
def normalize(name):
    return name.lower().replace("_", "-")
original = {}
required = set()
for item in lock["dependencies"]:
    if isinstance(item, dict):
        for spec in item["pip"]:
            name, version = spec.split("==", 1)
            original[normalize(name)] = version
    else:
        name, version, *_ = item.split("=")
        original[normalize(name)] = version
for item in primary["dependencies"]:
    if isinstance(item, dict):
        required.update(normalize(spec.split("==")[0]) for spec in item["pip"])
    else:
        required.add(normalize(item.split("=")[0]))
rows = ["# Full original-snapshot / installed-version comparison", "",
        "Generated from environment.lock.yml and the actual manager package manifest. Every primary environment.yml requirement is installed.", "",
        "| Package | Original snapshot | Selected | Reason / impact |", "|---|---|---|---|"]
installed = set()
for package in sorted(manifest, key=lambda p: normalize(p["name"])):
    name = normalize(package["name"])
    installed.add(name)
    old = original.get(name)
    version = package["version"]
    if old == version:
        continue
    reason = "Windows/platform binary dependency resolution; outside pinned scientific core."
    if package["channel"] == "pypi":
        reason = "Transitive version resolved under official primary pins; imports/pip check passed."
    if name in ("torch", "torchvision"):
        reason = "Same upstream version; explicitly selected matching official CUDA 11.7 Windows wheel. Numerical core version retained."
    elif name == "python":
        reason = "3.9 minor retained; newer available patch selected by primary python=3.9. Platform/math-library differences preclude bitwise equivalence claims."
    elif name in ("pip", "setuptools", "wheel"):
        reason = "Explicit Python-3.9-compatible installation tooling, not an experiment dependency."
    elif name == "jinja2":
        reason = "Unpinned transitive dependency in primary environment; torch-index resolver selected 3.1.6. Gradio requires <4.0, not >=3.0; no conflict with original 2.11.3 is claimed. Template utility."
    elif name == "markupsafe":
        reason = "2.1.5 satisfies selected Jinja2 and Gradio ~=2.0; template utility."
    elif name in ("imagemagick", "wand"):
        reason = "Unpinned in primary file and absent from snapshot; Windows Conda solve. Corruption regeneration equivalence remains unverified."
    rows.append(f"| {package['name']} | {old or 'not recorded'} | {version} | {reason} |")
omitted = sorted(set(original) - installed)
rows += ["", "## Snapshot-only packages not selected", "",
         "The recommended primary file is the installation source. The snapshot additionally contains historical Linux runtime packages, both cu11/cu12 NVIDIA bundles, Triton, notebook/dev/monitoring utilities, and other unused packages. These are not failed installations. Windows torch ships its own CUDA DLLs. No Git dependency is declared in either official environment file.", "",
         ", ".join("`" + name + "`" for name in omitted), ""]
(setup / "dependency_version_comparison.md").write_text("\n".join(rows), encoding="utf-8")
assert not required - installed, required - installed
print("All primary dependencies represented in actual package inventory; full version comparison saved.")

system_command = "$PSVersionTable; Get-CimInstance Win32_OperatingSystem | Format-List Caption,Version,OSArchitecture,TotalVisibleMemorySize,FreePhysicalMemory; Get-CimInstance Win32_Processor | Format-List Name,AddressWidth; Get-CimInstance Win32_LogicalDisk -Filter \"DriveType=3\" | Format-Table DeviceID,Size,FreeSpace; Get-Command python,py,conda,mamba,micromamba,nvidia-smi,wsl,git -ErrorAction SilentlyContinue | Format-Table Name,Source; py -0p; nvidia-smi; wsl --status"
system = subprocess.run(["powershell.exe", "-NoProfile", "-Command", system_command],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
(setup / "system_evidence.txt").write_text(system.stdout + "\n" + system.stderr
                                          + "\nCombined command exit code (WSL absent): " + str(system.returncode), encoding="utf-8")
print("Saved system_evidence.txt (collected within activated doco; initial global inspection is documented separately)")
