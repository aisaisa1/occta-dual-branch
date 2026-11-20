"""Read-only dataset folder tree dump + compare, identical format on Windows (3060) and Ubuntu (5080).

dump:    python dataset_tree.py dump <root> <out.csv.gz>
compare: python dataset_tree.py compare <a.csv.gz> <b.csv.gz> [--a-name 3060 --b-name 5080]

One row per folder (relative POSIX path, sorted): direct subfolders, direct files, recursive files, recursive bytes.
Top-level entries whose name starts with '_' (archives, staging, quarantine) and loose files in the root are skipped.
Symlinks/junctions are not followed. Nothing is written inside <root>.
"""
import csv
import gzip
import os
import sys
import time


def low_priority():
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:
        pass


def walk(path, rel, rows):
    nd = nf = 0
    rf = rb = 0
    try:
        entries = list(os.scandir(path))
    except OSError as e:
        rows.append((rel, -1, -1, -1, -1, f"ERROR {e}"))
        return 0, 0
    for e in entries:
        if e.is_symlink() or (os.name == "nt" and e.is_dir(follow_symlinks=False) and _is_junction(e)):
            continue
        if e.is_dir(follow_symlinks=False):
            nd += 1
            f, b = walk(e.path, f"{rel}/{e.name}" if rel else e.name, rows)
            rf += f
            rb += b
        elif e.is_file(follow_symlinks=False):
            nf += 1
            rf += 1
            rb += e.stat(follow_symlinks=False).st_size
    rows.append((rel, nd, nf, rf, rb, ""))
    return rf, rb


def _is_junction(e):
    try:
        return bool(os.lstat(e.path).st_file_attributes & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except Exception:
        return False


def dump(root, out):
    low_priority()
    t0 = time.time()
    rows = []
    for e in sorted(os.scandir(root), key=lambda x: x.name):
        if e.name.startswith("_") or not e.is_dir(follow_symlinks=False):
            continue
        walk(e.path, e.name, rows)
        print(f"{e.name}: done ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: r[0])
    with gzip.open(out, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "subdirs", "files_direct", "files_recursive", "bytes_recursive", "error"])
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} folders, {sum(r[2] for r in rows if r[2] > 0)} files, {time.time() - t0:.0f}s")


def load(p):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return {r["path"]: r for r in csv.DictReader(fh)}


def compare(a, b, an="A", bn="B"):
    A, B = load(a), load(b)
    only_a = sorted(set(A) - set(B))
    only_b = sorted(set(B) - set(A))
    diff = sorted(p for p in set(A) & set(B) if A[p]["files_direct"] != B[p]["files_direct"] or A[p]["subdirs"] != B[p]["subdirs"])

    def collapse(paths):  # report only the top-most missing folder of each subtree
        out = []
        for p in paths:
            if not out or not p.startswith(out[-1] + "/"):
                out.append(p)
        return out

    print(f"folders: {an}={len(A)}  {bn}={len(B)}")
    for name, paths, src in ((f"ONLY in {an}", collapse(only_a), A), (f"ONLY in {bn}", collapse(only_b), B)):
        print(f"\n== {name}: {len(paths)} subtree(s)")
        for p in paths:
            print(f"  {p}  (files {src[p]['files_recursive']})")
    print(f"\n== same folder, different direct counts: {len(diff)}")
    for p in diff[:200]:
        print(f"  {p}  subdirs {A[p]['subdirs']} vs {B[p]['subdirs']}, files {A[p]['files_direct']} vs {B[p]['files_direct']}")
    tops = sorted({p.split('/')[0] for p in set(A) | set(B)})
    print("\n== per dataset (recursive files)")
    for t in tops:
        fa = A.get(t, {}).get("files_recursive", "-")
        fb = B.get(t, {}).get("files_recursive", "-")
        print(f"  {'OK ' if fa == fb else 'DIFF'} {t}: {an} {fa} | {bn} {fb}")
    return 0 if not (only_a or only_b or diff) else 1


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "compare":
        args = sys.argv[2:]
        an = args[args.index("--a-name") + 1] if "--a-name" in args else "A"
        bn = args[args.index("--b-name") + 1] if "--b-name" in args else "B"
        sys.exit(compare(args[0], args[1], an, bn))
