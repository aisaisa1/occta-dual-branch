"""Writable overlay over the read-only 5080 data SSD (2026-11-22; the NTFS SSD is mounted read-only at /mnt/data_recovery
after an MFT/MFTMirr mismatch, and Ubuntu has no chkdsk). Nothing is copied and nothing on the SSD is modified:
the overlay holds real directories plus symlinks to the old results, so the harness reads old results through the links
and writes every new run into real directories on a writable disk.

Rules (per tree):
  work / work_closed : everything is linked, except DOCO_SM/runs/<tag>/<stream>/<arm>/, which become real directories;
                       inside them only domain directories WITH COMPLETE.json are linked (partial / interrupted domains are
                       left out, so they are re-run fresh in the overlay; the originals stay untouched on the SSD).
  DB0                : real directory, every entry linked except F1* (F1 is written new).
  P1CACHE            : not overlaid (read-only input; point VRDD_P1_ROOT straight at the SSD).
  python -B -m research_integration.port_5080.rw_overlay --src /mnt/data_recovery/DOCO_5080 --dst ~/DOCO_5080_rw
Idempotent: existing links / directories are kept; a real file or directory already in dst is never replaced.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

LOG = []


def link(s: Path, d: Path):
    if d.is_symlink() or d.exists():
        return
    d.symlink_to(s)
    LOG.append(("link", str(d)))


def mirror_runs(src_runs: Path, dst_runs: Path, skipped):
    dst_runs.mkdir(parents=True, exist_ok=True)
    for tag in sorted(src_runs.iterdir()):
        if not tag.is_dir() or tag.name.startswith("_"):
            link(tag, dst_runs / tag.name)          # _blocked, _interrupted, loose files: read-only links
            continue
        for stream in sorted(tag.iterdir()):
            if not stream.is_dir():
                (dst_runs / tag.name).mkdir(parents=True, exist_ok=True); link(stream, dst_runs / tag.name / stream.name); continue
            for arm in sorted(stream.iterdir()):
                da = dst_runs / tag.name / stream.name / arm.name
                if not arm.is_dir():
                    da.parent.mkdir(parents=True, exist_ok=True); link(arm, da); continue
                da.mkdir(parents=True, exist_ok=True)
                for dom in sorted(arm.iterdir()):
                    if dom.is_dir() and not (dom / "COMPLETE.json").is_file():
                        skipped.append(str(dom)); continue
                    link(dom, da / dom.name)


def mirror_work(src: Path, dst: Path, skipped):
    dst.mkdir(parents=True, exist_ok=True)
    for e in sorted(src.iterdir()):
        if e.name == "DOCO_SM" and e.is_dir():
            (dst / "DOCO_SM").mkdir(exist_ok=True)
            for f in sorted(e.iterdir()):
                if f.name == "runs" and f.is_dir():
                    mirror_runs(f, dst / "DOCO_SM" / "runs", skipped)
                else:
                    link(f, dst / "DOCO_SM" / f.name)
        else:
            link(e, dst / e.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(os.path.expanduser(a.dst))
    if str(dst).startswith(str(src)):
        raise SystemExit("dst must not be inside src")
    dst.mkdir(parents=True, exist_ok=True)
    t = dst / ".rw_check"; t.write_text("ok"); t.unlink()
    skipped = []
    for w in ("work", "work_closed"):
        if (src / w).is_dir():
            mirror_work(src / w, dst / w, skipped)
    (dst / "DB0").mkdir(exist_ok=True)
    if (src / "DB0").is_dir():
        for e in sorted((src / "DB0").iterdir()):
            if e.name.startswith("F1"):
                skipped.append(str(e)); continue
            link(e, dst / "DB0" / e.name)
    rep = {"src": str(src), "dst": str(dst), "links_created": len(LOG), "not_linked_partial_or_F1": skipped}
    (dst / "OVERLAY_MANIFEST.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
