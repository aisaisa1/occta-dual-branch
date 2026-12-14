"""PART 20: resume-safe runner for the CPU stages. Runs part20_<x>.main() unchanged, with ProcessPoolExecutor.map replaced
by a version that stores each finished job (= one stream-seed unit) as a pickle and reuses it after a crash.
Results are returned in job order, so outputs equal an uninterrupted run. Cache key = sha256(stage source + part20_k2x source)
+ worker name + job: any code change invalidates the cache. Input logits are not hashed (they are read-only run outputs).
  python -B -m research_integration.port_5080.pace_final.part20_ck x2
"""
import concurrent.futures as cf
import hashlib
import importlib
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["VRDD_5080_ROOT"]) / "PART20" / "ckpt"


def compute(fn, job, path):
    r = fn(job)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(r, f, protocol=4); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


class CkptPool(cf.ProcessPoolExecutor):
    directory = None

    def __init__(self, n=None, *a, **k):  # PART20_JOBS caps the workers (host load), results do not depend on it
        super().__init__(min(n or 8, int(os.environ.get("PART20_JOBS", "8"))), *a, **k)

    def map(self, fn, jobs):
        jobs = list(jobs)
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = [self.directory / f"{fn.__name__}_{hashlib.sha256(repr(j).encode()).hexdigest()[:20]}.pkl" for j in jobs]
        todo = [(j, p) for j, p in zip(jobs, paths) if not p.is_file()]
        print(f"[ckpt] {fn.__name__}: {len(jobs) - len(todo)}/{len(jobs)} units reused", flush=True)
        for f in cf.as_completed([self.submit(compute, fn, j, p) for j, p in todo]):
            f.result()
        for p in paths:
            with open(p, "rb") as f:
                yield pickle.load(f)


if __name__ == "__main__":
    x = sys.argv[1]
    sys.argv = [f"part20_{x}"] + sys.argv[2:]
    h = hashlib.sha256((HERE / f"part20_{x}.py").read_bytes() + (HERE / "part20_k2x.py").read_bytes()).hexdigest()[:16]
    # workers are unpickled by module name, so use the importable copy of this module, not __main__
    from research_integration.port_5080.pace_final import part20_ck as CK
    CK.CkptPool.directory = ROOT / x / h
    cf.ProcessPoolExecutor = CK.CkptPool
    importlib.import_module(f"research_integration.port_5080.pace_final.part20_{x}").main()
