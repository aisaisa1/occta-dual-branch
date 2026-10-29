"""Configure DLL discovery in the newly created repository-local environment."""
import hashlib
import json
import os
from pathlib import Path
import sys

setup = Path(__file__).resolve().parent
prefix = setup / ".runtime" / "mamba" / "envs" / "doco"
assert Path(sys.prefix).resolve() == prefix.resolve(), "Run inside local doco"
bin_dir = prefix / "Library" / "bin"
records = []
for library in ("MagickWand", "MagickCore"):
    source = bin_dir / (library + "-7.Q16HDRI-10.dll")
    alias = bin_dir / ("lib" + source.name)
    assert source.is_file(), source
    if alias.exists():
        assert os.path.samefile(source, alias), "Refusing to overwrite an existing DLL"
    else:
        os.link(source, alias)
    records.append({"source": source.name, "alias": alias.name,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "same_file": os.path.samefile(source, alias)})
variables = {
    "MAGICK_HOME": str(bin_dir),
    "WAND_MAGICK_LIBRARY_SUFFIX": "-7.Q16HDRI-10",
    "PYTHONNOUSERSITE": "1",
    "HF_HOME": str(setup / ".runtime" / "hf-cache"),
    "TORCH_HOME": str(setup / ".runtime" / "torch-cache"),
}
state_path = prefix / "conda-meta" / "state"
state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
assert "env_vars" not in state or state["env_vars"] == variables, "Inspect existing variables first"
state["env_vars"] = variables
state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
record = {"dll_aliases": records, "environment_variables": variables}
(setup / "windows_runtime_configuration.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(json.dumps(record, indent=2))
