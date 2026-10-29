"""Download the official portable manager into this repository only."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

root = Path(__file__).resolve().parent
runtime = root / ".runtime"
runtime.mkdir(exist_ok=True)
target = runtime / "micromamba.exe"
if target.exists():
    raise SystemExit("Manager already exists; inspect it instead of overwriting.")
url = "https://micro.mamba.pm/api/micromamba/win-64/latest"
with urllib.request.urlopen(url, timeout=120) as response:
    data = response.read()
    resolved_url = response.url.split("?", 1)[0]
with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
    matches = [m for m in archive.getmembers() if m.name.endswith("micromamba.exe")]
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one micromamba executable")
    executable = archive.extractfile(matches[0]).read()
target.write_bytes(executable)
record = {"url": url, "resolved_url": resolved_url,
          "archive_sha256": hashlib.sha256(data).hexdigest(),
          "exe_sha256": hashlib.sha256(executable).hexdigest()}
(root / "manager_download.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(json.dumps(record, indent=2))
print("Installed portable executable:", target)
