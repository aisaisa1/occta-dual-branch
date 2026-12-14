"""PART 20 closed-set R3 table (CPU): tables_part3.main unchanged on the R3 root; IN-C (Part 1) and IN-L (Part 3) are the old runs.
  python -B -m research_integration.port_5080.pace_final.part20_r3_table"""
import contextlib
import io
import json
import os
from pathlib import Path

from research_integration.port_5080 import tables_part3 as T3

OUT = T3.REPO / "research_integration/port_5080/PACE_FINAL/20_part20"
PAPER = {"IN-C": (49.8, 60.6), "IN-A": (28.1, 31.7), "IN-R": (43.6, 47.4), "IN-Sketch": (46.6, 49.5), "IN-L": (16.2, 26.3)}


def main():
    old_json = json.loads(T3.OUT.read_text())
    old, base = old_json["table3"], T3.BASE
    new = base.parent / "work_closed_p3_resize"
    for n in ("imagenet_l", "P1CLOSED_imagenet_l", "P1CLOSED_SOURCE_imagenet_l"):
        if not (new / n).exists():
            os.symlink(base / n, new / n)
    T3.BASE, T3.OUT = new, OUT / "closed_r3.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        T3.main()
    js = json.loads(T3.OUT.read_text()); t = js["table3"]
    assert not js["missing"], js["missing"]
    same = [k for k in t if k.endswith(("|IN-C", "|IN-L")) or (k.startswith("DINOv2-L|"))]
    mx = max(abs(t[k] - old[k]) for k in same)
    js["g3_unchanged_cells_max_abs_diff"] = mx
    T3.OUT.write_text(json.dumps(js, indent=1))
    cols = list(PAPER) + ["avg"]
    o = ["# Closed-set R3: IN-A / IN-R / IN-Sketch dengan Resize 256 + CenterCrop 224 + P1", "",
         "Amandemen `amendment_A20_closed_resize`. Hanya transform target ViT yang berubah; daftar sampel, harness, K2, fusi, dan logit DINOv2 sama "
         "dengan Bagian 3. IN-C dan IN-L memakai run lama. Tabel lama: `TABLES_PART3_5080.md`.", "",
         f"**G3 (sel IN-C, IN-L, dan DINOv2-L tidak berubah):** {len(same)} sel, max |selisih| = {mx:.4f} -> {'PASS' if mx == 0 else 'FAIL'}", "",
         "## Perubahan per sel: baru (lama)", "", "| Method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    o += [f"| {T3.LABEL.get(a, a)} | " + " | ".join(f"{t[f'{a}|{c}']:.2f} ({old[f'{a}|{c}']:.2f})" for c in cols) + " |" for a in T3.ROWS]
    o += ["", "## Jarak ke makalah DOCO (Tabel 3 makalah; deskriptif, makalah tidak memakai P1)", "",
          "| | " + " | ".join(PAPER) + " |", "|---" * 6 + "|",
          "| DOCO makalah | " + " | ".join(f"{v[1]:.1f}" for v in PAPER.values()) + " |",
          "| DOCO+P1 baru − makalah | " + " | ".join(f"{t[f'DOCO+P1|{c}'] - v[1]:+.2f}" for c, v in PAPER.items()) + " |",
          "| DOCO+P1 lama − makalah | " + " | ".join(f"{old[f'DOCO+P1|{c}'] - v[1]:+.2f}" for c, v in PAPER.items()) + " |", "", "---", "",
          "Keluaran `tables_part3.main` pada root R3:", "", buf.getvalue()]
    (OUT / "CLOSED_R3.md").write_text("\n".join(o), newline="\n")
    print("\n".join(o[:24]))
    assert mx == 0


if __name__ == "__main__":
    main()
