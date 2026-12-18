"""PART 25 (PREREG_PART25.md): role-specific calibration reference for TRIADE branch A. CPU replay only, no GPU.

System = TRIADE-FCS (T-M1-FCS, strong_method/sm15_fcs_analyze.py). Only the *reference population* of branch A's two
calibrations (diagonal K2 and EMAFC full-covariance recolouring) changes per arm; the map is always applied to every sample.
Branch V (K2 of PO_LR_MLL2) and the class fusion are computed once per unit and shared by every arm (Q5).

Arms (spec dict): pop in {full, topq, rand, orc_unk, orc_kn}; q (percent of batch); mem in {None, ("ema", rho_m), ("res", N)}.
  A0 full / A1 topq / A2 topq+mem / A3 full+mem / A4 rand / A5 orc_unk (diagnostic) / A6 orc_kn (diagnostic)
Labels enter only (i) metrics, (ii) oracle masks (A5/A6, tag diagnostic), (iii) replay-ratio subsampling (data construction).
The non-oracle mask builder has no access to labels (signature) and gate G-label re-runs every non-oracle arm with permuted
labels and requires bitwise-identical scores.

  python -B -m research_integration.port_5080.part25.part25_role_ref <mode> [--jobs N]
  modes: g0 | r0 | dev | test | ratio | cost | report
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from research_integration.dual_backbone.final_system import hm, logsm, lse
from research_integration.strong_method import sm15_fcs_analyze as S15
from research_integration.strong_method.diag import final_tables_k2 as FK

E = os.environ.get
REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CK = Path(E("VRDD_5080_ROOT", "")) / "PART25" / "ckpt"
W, B, PINV = FK.W, FK.B, FK.PINV
SD_SRC, MU_SRC = FK.SD_SRC, FK.MU_SRC
ST = S15.ST
NEAR = ("ssb_hard", "ninco")
TEST_STREAMS = {"imagenet_c": ST[1:], "laion_c": ST, "laion_c_i1": ST}
N_MIN = 8
MOM = 0.99
RATIOS = (0.10, 0.25, 0.50, 0.75, 0.90)

feat = lambda L: (L.astype(np.float64) - B) @ PINV.T   # noqa: E731  (identical to sm15_fcs_analyze.feat)
logit = lambda f: f @ W.T + B                            # noqa: E731


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit_rng(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


# ------------------------------------------------------------------ calibrators with a reference population
class Ref:
    """Moments of a reference population for one calibration: EMA (rho) or reservoir bank (N).
    upd(x, sel): sel None = whole batch (A0 rule: always update, exactly FK.K2 / EMAFC).
    sel given: |sel| < N_MIN -> no update; if still empty, initialise from the whole batch (fallback, PART 22 C.2)."""

    def __init__(self, cov, rho=0.9, res=None, rng=None):
        self.cov, self.rho, self.res, self.rng = cov, rho, res, rng
        self.m = self.s = None           # mean, and std (K2) or covariance (FC)
        self.bank, self.seen = None, 0
        self.fallback = 0

    def _mom(self, x):
        mu = x.mean(0)
        if self.cov:
            xc = x - mu
            return mu, xc.T @ xc / len(x)
        return mu, x.std(0) + 1e-6

    def _ema(self, x):
        mu, s = self._mom(x)
        if self.m is None:
            self.m, self.s = mu, s
        else:
            w = round(1 - self.rho, 12)
            self.m = self.rho * self.m + w * mu
            self.s = self.rho * self.s + w * s

    def _bank_add(self, x):
        N = self.res
        if self.bank is None:
            self.bank = np.empty((N, x.shape[1]))
        for row in x:
            if self.seen < N:
                self.bank[self.seen] = row
            else:
                j = int(self.rng.integers(0, self.seen + 1))
                if j < N:
                    self.bank[j] = row
            self.seen += 1
        self.m, self.s = self._mom(self.bank[:min(self.seen, N)])

    def upd(self, x, sel):
        if sel is None:
            pop = x
        else:
            pop = x[sel]
            if len(pop) < N_MIN:
                self.fallback += 1
                if self.m is None:
                    self.m, self.s = self._mom(x)
                return
        if self.res:
            self._bank_add(pop)
        else:
            self._ema(pop)


def sym_pow(C, p):
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-12, None) ** p) @ V.T


def k2_map(r, x):
    return (x - r.m) / r.s * SD_SRC + MU_SRC


def fc_map(r, x, Ct_half, mu_t):
    Cs = 0.9 * r.s + 0.1 * np.diag(np.diag(r.s))
    return (x - r.m) @ (Ct_half @ sym_pow(Cs, -0.5)).T + mu_t


class RZ:
    """RunningZ (final_system.py:43-56) on an explicit batch sequence: score with past stats, then update (first batch: own)."""

    def __init__(self):
        self.m = self.v = None

    def __call__(self, x):
        if self.m is None:
            self.m, self.v = float(x.mean()), float(x.var()) + 1e-8
        out = (x - self.m) / np.sqrt(self.v)
        self.m = MOM * self.m + (1 - MOM) * float(x.mean())
        self.v = MOM * self.v + (1 - MOM) * float(x.var())
        return out


# ------------------------------------------------------------------ masks (non-oracle builder has NO label argument)
def n_of(nb, q):
    return int(round(nb * q / 100))


def mask_blind(pop, q, energy_raw, rng):
    """Label-free reference masks. energy_raw = lse of branch A's raw stored logits for this batch."""
    if pop == "full":
        return None
    n = n_of(len(energy_raw), q)
    m = np.zeros(len(energy_raw), bool)
    if pop == "topq":                                  # lowest lse = most unknown-like (PART 22 C.4)
        m[np.argsort(energy_raw, kind="stable")[:n]] = True
    elif pop == "rand":
        m[rng.choice(len(energy_raw), n, replace=False)] = True
    else:
        raise ValueError(pop)
    return m


def mask_oracle(pop, q, y_batch, rng):
    """DIAGNOSTIC ONLY (A5/A6): same size as A1; if the batch has fewer of that class, all of them."""
    n = n_of(len(y_batch), q)
    cand = np.flatnonzero(y_batch < 0) if pop == "orc_unk" else np.flatnonzero(y_batch >= 0)
    m = np.zeros(len(y_batch), bool)
    m[cand if len(cand) <= n else rng.choice(cand, n, replace=False)] = True
    return m


# ------------------------------------------------------------------ data
def bench(bn):
    return S15.bench_cfg(bn)


def domains(bn):
    return [f"{i:02d}_{c}" for i, c in enumerate(bench(bn)["corr"])]


def load_domain(bn, st, seed, k):
    b = bench(bn)
    zm, za = S15.load(b, st, seed, "PO_LR_MLL2", k), S15.load(b, st, seed, "PO_LR_ALL", k)
    fd = b["dino"] / st / f"{k}.npz"
    if zm is None or za is None or not fd.is_file():
        raise FileNotFoundError(f"{bn} {st} s{seed} {k}")
    zd = np.load(fd)
    y = za["labels"]
    assert np.array_equal(zm["labels"], y) and len(zd["logits"]) == len(y)
    if "labels" in zd.files:
        assert np.array_equal(zd["labels"], y)
    return zm["logits"], za["logits"], zd["logits"], y


def batches_for(y, ratio, rng):
    nb = len(y) // 64
    out = []
    for j in range(nb):
        idx = np.arange(j * 64, (j + 1) * 64)
        if ratio is None:
            out.append(idx); continue
        kn, un = idx[y[idx] >= 0], idx[y[idx] < 0]
        k, u = len(kn), len(un)
        if u == 0 or k == 0:
            continue
        if u / (k + u) < ratio:
            nu, nk = u, min(k, int(round(u * (1 - ratio) / ratio)))
        else:
            nk, nu = k, min(u, int(round(k * ratio / (1 - ratio))))
        if nk < 1 or nu < 1:
            continue
        keep = np.concatenate([rng.choice(kn, nk, replace=False), rng.choice(un, nu, replace=False)])
        out.append(np.sort(keep))
    return out


def fpr95(s, kn):
    t = np.percentile(s[kn], 5)
    return 100 * float((s[~kn] >= t).mean())


# ------------------------------------------------------------------ one unit (bench, stream, seed), all arms, continual
def run_unit(job):
    bn, st, seed, arms, ratio, label_perm, tag = job[:7]
    lab = job[7] if len(job) > 7 else ""
    src = S15.source()
    _, mu_t, Ct_half, _ = src
    rows = []
    kV = Ref(False)                                   # branch V K2 (unchanged, shared)
    zD = RZ()
    st_arm = {}
    for name, a in arms.items():
        mem = a.get("mem")
        rho = mem[1] if mem and mem[0] == "ema" else 0.9
        res = mem[1] if mem and mem[0] == "res" else None
        st_arm[name] = {"k2": Ref(False, rho, res, unit_rng(bn, st, seed, name, "k2bank")),
                        "fc": Ref(True, rho, res, unit_rng(bn, st, seed, name, "fcbank")),
                        "z": RZ(), "rng": unit_rng(bn, st, seed, name, "mask"), "t": 0.0}
    for k in domains(bn):
        LM, LA, LD, y = load_domain(bn, st, seed, k)
        yl = y if label_perm is None else label_perm(y)   # G-label: labels seen by oracle/metrics only
        bl = batches_for(y, ratio, unit_rng(bn, st, seed, k, "ratio", ratio))
        idx_all = np.concatenate(bl)
        # branch V + class fusion (shared, computed once)
        cls_parts, sD = [], []
        lpd_all, ed_all = logsm(LD), lse(LD)
        for b_ in bl:
            fv = feat(LM[b_]); kV.upd(fv, None)
            cls_parts.append((logsm(logit(k2_map(kV, fv))) + lpd_all[b_]) / 2)
            sD.append(zD(ed_all[b_]))
        cls = np.concatenate(cls_parts); sD = np.concatenate(sD)
        yy = y[idx_all]; kn = yy >= 0
        acc = 100 * float((cls.argmax(1)[kn] == yy[kn]).mean())
        eA_raw = lse(LA)
        for name, a in arms.items():
            S = st_arm[name]; t0 = time.perf_counter()
            sA, nsel, cont = [], [], []
            for b_ in bl:
                if a["pop"] in ("orc_unk", "orc_kn"):
                    sel = mask_oracle(a["pop"], a["q"], yl[b_], S["rng"])
                else:
                    sel = mask_blind(a["pop"], a.get("q", 0), eA_raw[b_], S["rng"])
                f = feat(LA[b_])
                S["k2"].upd(f, sel)
                KA = logit(k2_map(S["k2"], f))
                fA = feat(KA)                       # as sm15: FC input = W+(K2 logits - b)
                S["fc"].upd(fA, sel)
                sA.append(lse(logit(fc_map(S["fc"], fA, Ct_half, mu_t))))
                nsel.append(len(b_) if sel is None else int(sel.sum()))
                if sel is not None:
                    cont.append(float((y[b_][sel] < 0).mean()) if sel.any() else np.nan)  # reporting only
            sA = np.concatenate(sA)
            zA = np.concatenate([S["z"](sA[o:o + len(b_)]) for o, b_ in zip(np.cumsum([0] + [len(x) for x in bl[:-1]]), bl)])
            Sf = zA + sD
            S["t"] += time.perf_counter() - t0
            u = 100 * float(roc_auc_score(kn, Sf))
            rows.append({"benchmark": bn, "stream": st, "seed": seed, "domain": k, "ratio": ratio if ratio else 0.5,
                         "replay_ratio": ratio is not None, "arm": name,
                         "tag": "diagnostic" if a["pop"].startswith("orc") else "blind",
                         "acc": acc, "auroc": u, "h": 100 * hm(acc / 100, u / 100),
                         "auroc_A": 100 * float(roc_auc_score(kn, sA)), "fpr95": fpr95(Sf, kn), "fpr95_A": fpr95(sA, kn),
                         "n_sel": float(np.mean(nsel)), "unk_share_ref": float(np.nanmean(cont)) if cont else float((~kn).mean()),
                         "fallback_k2": S["k2"].fallback, "fallback_fc": S["fc"].fallback, "n_samples": int(len(yy)),
                         "sA_sha": hashlib.sha1(np.ascontiguousarray(sA).tobytes()).hexdigest()[:16]})
    for name in arms:
        for r in rows:
            if r["arm"] == name:
                r["sec_per_domain"] = st_arm[name]["t"] / len(domains(bn))
        bank = [st_arm[name][c].bank for c in ("k2", "fc")]
        for r in rows:
            if r["arm"] == name:
                r["bank_mb"] = sum(x.nbytes for x in bank if x is not None) / 2**20
    out = CK / tag / f"{bn}__{st}__s{seed}__r{ratio}{lab}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))
    return f"{tag} {bn} {st} s{seed} r{ratio}: {len(rows)} rows"


def run_jobs(jobs, n):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    todo = [j for j in jobs if not (CK / j[6] / f"{j[0]}__{j[1]}__s{j[2]}__r{j[4]}{j[7] if len(j) > 7 else ''}.json").is_file()]
    print(f"{len(todo)}/{len(jobs)} units to run", flush=True)
    with ProcessPoolExecutor(n) as ex:
        for m in ex.map(run_unit, todo):
            print(time.strftime("%H:%M:%S"), m, flush=True)


def read(tag):
    rows = []
    for f in sorted((CK / tag).glob("*.json")):
        rows += json.loads(f.read_text())
    return rows


def wcsv(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ arm sets
def dev_arms():
    A = {"A0": {"pop": "full"}}
    for q in (25, 50):
        A[f"A1_q{q}"] = {"pop": "topq", "q": q}
        A[f"A2_q{q}_ema0.9"] = {"pop": "topq", "q": q, "mem": ("ema", 0.9)}        # identity with A1 (gate G-id)
        for m in (("ema", 0.99), ("res", 256), ("res", 1024)):
            A[f"A2_q{q}_{m[0]}{m[1]}"] = {"pop": "topq", "q": q, "mem": m}
        A[f"A4_q{q}"] = {"pop": "rand", "q": q}
        A[f"A5_q{q}"] = {"pop": "orc_unk", "q": q}
        A[f"A6_q{q}"] = {"pop": "orc_kn", "q": q}
    for m in (("ema", 0.99), ("res", 256), ("res", 1024)):
        A[f"A3_{m[0]}{m[1]}"] = {"pop": "full", "mem": m}
    return A


def selected():
    return json.loads((HERE / "dev_selected.json").read_text())


def test_arms(sel):
    q, mem = sel["A1_q"], tuple(sel["A2_mem"])
    return {"A0": {"pop": "full"}, "A1": {"pop": "topq", "q": q}, "A2": {"pop": "topq", "q": sel["A2_q"], "mem": mem},
            "A3": {"pop": "full", "mem": mem}, "A4": {"pop": "rand", "q": q}, "A5": {"pop": "orc_unk", "q": q},
            "A6": {"pop": "orc_kn", "q": q}}


# ------------------------------------------------------------------ modes
def mode_g0():
    """Inventory of branch-A artefacts (no metric computed)."""
    L = ["# G0 inventaris artefak cabang A (PART 25)", "", f"Dibuat {time.strftime('%F %T')}, CPU, baca saja.", ""]
    for bn in ("imagenet_c", "laion_c", "laion_c_i1"):
        b = bench(bn)
        ok, n = 0, 0
        for st in ST:
            for sd in (1, 2, 3):
                for k in domains(bn):
                    n += 1
                    ok += all((b["runs"] / b["tags"][sd] / st / a / k / "COMPLETE.json").is_file() for a in ("PO_LR_MLL2", "PO_LR_ALL")) \
                        and (b["dino"] / st / f"{k}.npz").is_file()
        z = S15.load(b, "textures", 1, "PO_LR_ALL", domains(bn)[0])
        L += [f"## {bn}", f"- runs root `{b['runs']}`, tags {b['tags']}, DINOv2 `{b['dino']}`",
              f"- stream×seed×domain dengan PO_LR_MLL2 + PO_LR_ALL + DINOv2 lengkap: **{ok}/{n}**",
              f"- `outputs.npz` PO_LR_ALL berisi: {', '.join(f'{f} {z[f].shape} {z[f].dtype}' for f in z.files)}", ""]
    s = S15.source()
    L += ["## Statistik sumber",
          f"- μ_S, σ_S (K2): `port_5080/source_stats_3060.pt` sha256 {sha(REPO / 'research_integration/port_5080/source_stats_3060.pt')}, 768-d, "
          "300 gambar ImageNet-train, raw CLS post-norm (doco.py:311-349, linux_paths.py:86-115)",
          f"- FCS: `strong_method/diag/fcs_source_stats_30k.npz` sha256 {s[0]} (== {S15.SRC_SHA}: {s[0] == S15.SRC_SHA}); "
          f"mu {s[1].shape}, Ct_half {s[2].shape}, sd {s[3].shape}",
          f"- head W {W.shape}, b {B.shape} (`strong_method/diag/head_vitb_augreg2_wb.npz`)", ""]
    L += ["## Temuan", "- **Fitur cabang A (768-d) TIDAK tersimpan.** Yang tersimpan hanya logit **float16** (9 984 × 1000 per domain), mask "
          "routing `used` (bool; untuk PO_LR_ALL selalu True, karena admit-all), pred, negent, label.",
          "- Fitur direkonstruksi `f = (L − b)·W⁺ᵀ` dari logit fp16. Ini **persis definisi TRIADE-FCS yang dilaporkan** "
          "(sm15_fcs_analyze.py:38,121-124), jadi R0 dan semua arm memakai jalur yang sama. Lantai fp16: residual relatif ≈ 1e-4 "
          "(PART 21 G-lin; cek sintetis PART 24: 3,8e-4). Dicatat sebagai keterbatasan (Q6).",
          "- Mask routing: tidak dihitung ulang. Cabang A memang tidak memakai routing untuk update (mask all-ones); arm PART 25 "
          "memilih populasi dari energi, bukan dari router.",
          "- Urutan stream dan seed: urutan sampel = cache P1 (identik antar seed); seed = init prompt (run_sm8.py:269-281).",
          "- Label: kolom `labels` (−1 = unknown), hanya untuk metrik, arm oracle A5/A6, dan subsampel replay-ratio.",
          "",
          "## Ekstraksi fitur fp32 (TIDAK dijalankan; Q1)",
          "Butuh run ulang PO_LR_ALL (dan PO_LR_MLL2 kalau cabang V juga ingin fp32) di GPU dengan hook `vit.head` seperti "
          "`online/pace_online.py:105-121`. Perkiraan dari waktu terukur PO_LR_ALL 136,7 s/domain (`08_efficiency/branch_efficiency.csv`): "
          "IN-C 6 stream × 3 seed × 15 domain = 270 domain ≈ 10,3 jam; LAION-C int 3 dan int 1 masing-masing 108 domain ≈ 4,1 jam; "
          "total ≈ 18,5 jam GPU untuk cabang A saja (≈ 34 jam bila MLL2 ikut). Catatan: PART 11 menunjukkan trajektori tidak "
          "reproducible bitwise (near-tie K-Means), sehingga run ulang akan menghasilkan logit yang berbeda dari angka TRIADE-FCS "
          "yang dilaporkan. Menunggu persetujuan Aisya; tidak ada GPU yang dipakai di PART 25.",
          "",
          "## Kausalitas fusi (G0.3)",
          "- RunningZ `dual_backbone/final_system.py:49-55`: batch t dinormalisasi dengan (m, v) yang hanya berisi batch < t "
          "(baris 53 sebelum update baris 54-55); batch pertama memakai momennya sendiri (baris 51-52) = batch ≤ t.",
          "- K2 `strong_method/diag/final_tables_k2.py:53-57` dan EMAFC `strong_method/sm15_fcs_analyze.py:59-61`: update dengan batch t, "
          "lalu memetakan batch t → hanya batch ≤ t.",
          "- Loop domain/batch berurutan `sm15_fcs_analyze.py:113-131`; tidak ada pass kedua, tidak ada statistik dari domain berikutnya. "
          "Dua run (V, A) dan DINOv2 hanya digabung per sampel; tidak ada informasi masa depan.",
          "- Engine PART 25 memakai urutan yang sama (`RZ`, `Ref.upd` lalu map)."]
    (HERE / "G0_inventory.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def mode_r0(n):
    jobs = [(bn, st, sd, {"A0": {"pop": "full"}}, None, None, "r0") for bn in ("imagenet_c", "laion_c", "laion_c_i1")
            for st in ST for sd in (1, 2, 3)]
    run_jobs(jobs, n)
    rows = read("r0")
    ref = {}
    for f, bn_map in (("stage1_per_domain.csv", None), ("stage2_per_domain.csv", "laion_c_i1")):
        for r in csv.DictReader(open(REPO / "research_integration/port_5080/PACE_FINAL/19_triade_fcs" / f)):
            ref[(r["benchmark"], r["stream"], int(r["seed"]), r["domain"])] = r
    out, d = [], {"acc": [], "auroc": [], "h": []}
    for r in rows:
        x = ref.get((r["benchmark"], r["stream"], r["seed"], r["domain"]))
        if x is None:
            continue
        o = {"benchmark": r["benchmark"], "stream": r["stream"], "seed": r["seed"], "domain": r["domain"]}
        for m in ("acc", "auroc", "h"):
            o[f"{m}_replay"], o[f"{m}_sm15"] = r[m], float(x[f"T-M1-FCS|{m}"])
            o[f"d_{m}"] = r[m] - float(x[f"T-M1-FCS|{m}"]); d[m].append(o[f"d_{m}"])
        out.append(o)
    wcsv(HERE / "R0_repro.csv", out)
    summ = {}
    for bn in ("imagenet_c", "laion_c", "laion_c_i1"):
        s = [o for o in out if o["benchmark"] == bn and (bn != "imagenet_c" or o["stream"] != "places365")]
        summ[bn] = {m: {"replay": float(np.mean([o[f"{m}_replay"] for o in s])), "sm15": float(np.mean([o[f"{m}_sm15"] for o in s])),
                        "max_abs_domain": float(np.max(np.abs([o[f"d_{m}"] for o in s])))} for m in ("acc", "auroc", "h")}
        summ[bn]["n_domains"] = len(s)
    ok = all(abs(v["h"]["replay"] - v["h"]["sm15"]) <= 0.10 and abs(v["auroc"]["replay"] - v["auroc"]["sm15"]) <= 0.10
             for v in summ.values())
    summ["PASS"] = ok
    (HERE / "R0_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def mode_dev(n):
    # one process per arm (arms are independent; branch V / class path is recomputed identically in each)
    run_jobs([("imagenet_c", "places365", 1, {k: v}, None, None, "dev", f"__{k}") for k, v in dev_arms().items()], n)
    rows = read("dev")
    A = dev_arms()
    grid = []
    for name, a in A.items():
        x = [r for r in rows if r["arm"] == name]
        grid.append({"arm": name, "pop": a["pop"], "q": a.get("q", ""), "mem": "" if not a.get("mem") else f"{a['mem'][0]}{a['mem'][1]}",
                     "tag": x[0]["tag"], **{m: float(np.mean([r[m] for r in x])) for m in
                                             ("acc", "auroc", "h", "auroc_A", "fpr95", "fpr95_A", "n_sel", "unk_share_ref")},
                     "sec_per_domain": x[0]["sec_per_domain"]})
    wcsv(HERE / "dev_grid.csv", grid)
    g = {r["arm"]: r for r in grid}
    # selection rules (PREREG §5): automatic, ties -> list order
    a1 = max(["A1_q25", "A1_q50"], key=lambda k: (round(g[k]["h"], 9), -["A1_q25", "A1_q50"].index(k)))
    a2c = [k for k in A if k.startswith("A2_") and not k.endswith("ema0.9")]
    a2 = max(a2c, key=lambda k: (round(g[k]["h"], 9), -a2c.index(k)))
    q1 = A[a1]["q"]
    gap = g[f"A5_q{q1}"]["auroc"] - g["A0"]["auroc"]
    G1 = {"A1": a1, "auroc_A0": g["A0"]["auroc"], "auroc_A1": g[a1]["auroc"], "auroc_A5": g[f"A5_q{q1}"]["auroc"],
          "closed_fraction": (g[a1]["auroc"] - g["A0"]["auroc"]) / gap if abs(gap) > 1e-9 else None}
    G1["PASS"] = G1["closed_fraction"] is not None and G1["closed_fraction"] >= 0.5
    gid = {f"q{q}": max(abs(g[f"A2_q{q}_ema0.9"][m] - g[f"A1_q{q}"][m]) for m in ("acc", "auroc", "h")) for q in (25, 50)}
    sel = {"A1_arm": a1, "A1_q": q1, "A2_arm": a2, "A2_q": A[a2]["q"], "A2_mem": list(A[a2]["mem"]),
           "A3_arm": f"A3_{A[a2]['mem'][0]}{A[a2]['mem'][1]}", "G1_dev": G1, "G_id_A2ema0.9_vs_A1_max_abs": gid,
           "dev_unit": "imagenet_c places365 seed 1 (PART 22 dev)", "rule": "argmax mean H over 15 domains; ties -> list order"}
    (HERE / "dev_selected.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


def label_gate():
    """G-label: every non-oracle arm, identical sA hashes with permuted labels (one LAION int3 unit, all arms)."""
    sel = selected()
    arms = {k: v for k, v in test_arms(sel).items() if not v["pop"].startswith("orc")}
    perm = lambda y: np.random.default_rng(7).permutation(y)   # noqa: E731
    run_unit(("laion_c", "ninco", 2, arms, None, None, "glabel_a"))
    run_unit(("laion_c", "ninco", 2, arms, None, perm, "glabel_b"))
    a, b = read("glabel_a"), read("glabel_b")
    same = all(x["sA_sha"] == z["sA_sha"] and x["arm"] == z["arm"] for x, z in zip(a, b)) and len(a) == len(b)
    return {"unit": "laion_c ninco s2", "arms": list(arms), "rows": len(a), "identical_scores_under_label_permutation": same}


def mode_test(n):
    sel = selected()
    arms = test_arms(sel)
    jobs = [(bn, st, sd, {k: v}, None, None, "test", f"__{k}") for bn in ("imagenet_c", "laion_c", "laion_c_i1")
            for st in ST if not (bn == "imagenet_c" and st == "places365") for sd in (1, 2, 3) for k, v in arms.items()]
    run_jobs(jobs, n)
    (HERE / "G_label.json").write_text(json.dumps(label_gate(), indent=1))


def mode_ratio(n):
    sel = selected()
    arms = {k: v for k, v in test_arms(sel).items() if k in ("A0", "A1", "A2", "A3", "A5")}
    jobs = [(bn, st, sd, {k: v}, r, None, "ratio", f"__{k}") for r in RATIOS for bn in ("imagenet_c", "laion_c")
            for st in TEST_STREAMS[bn] for sd in (1, 2, 3) for k, v in arms.items()]
    run_jobs(jobs, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["g0", "r0", "dev", "test", "ratio"])
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    {"g0": mode_g0, "r0": lambda: mode_r0(a.jobs), "dev": lambda: mode_dev(a.jobs), "test": lambda: mode_test(a.jobs),
     "ratio": lambda: mode_ratio(a.jobs)}[a.mode]()
