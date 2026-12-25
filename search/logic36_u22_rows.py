"""3,6/5：U22 のセルの計算の記録（runs/logic_3-6-5_u22_run_*.json）から、論文の表 docs/paper/rows_u22.tex を作る。止まったものだけ。
命令表をそのまま実行した増減の順序・値・答えと、論理の計算（logic36_logic.simulate。コマの数に比例してメモリを使うので、5,000 コマまでの計算だけ）に、もう 1 度比べてから書く"""
import glob
import gzip
import json

import fullspeed
import logic36_r110 as R
from logic36_events_long import track
from logic36_layout_proof import settle
from logic36_logic import read_layout, reference, simulate

fullspeed.on(); R.init("runs/logic36_parts"); D = settle(read_layout("runs/logic_3-6-5_u22_layout.json.gz")); out = []; F = lambda v: f"{v:,}".replace(",", "\\,")
for p in glob.glob("runs/logic_3-6-5_u22_run_*.json*") + ["runs/logic_3-6-5_u22_cloud_1_2.json"]:      # 最後の 1 つは、クラウドの logic36_u22.py の記録
    x = json.load((gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf8")); n0 = x["start"]; c = list(n0); h = []; f = int((x["gens"] + x["T0"]) / (48 * D["N"])) + 2; H = x["halt"] if isinstance(x["halt"], list) else [x["halt"]["gen"], {k: v[:2] for k, v in x["halt"]["lines"].items()}]; w, steps, j = reference(D["prog"], n0, 10**6); T = track(D["prog"], n0)[0]; end, log = simulate(D, n0, f) if f <= 5000 else (w, [(0, 0, 0, v) for v in T[1:]])
    for a in log:
        if a[3] != c:
            c = a[3]; h.append(c)
    assert H and all(a == b for a, b in H[1].values() if b) and [v for _, v in x["counts"]] == T and T[1:] == h and h[-1] == w == end and j == "H" and x["mismatches"] == 0
    assert x["start_cells"] == 460819402                                    # 論文の表の説明に 1 度だけ書いた数
    V = lambda v: f"$({','.join(map(str, v))})$"; out.append((len(steps), n0, f"{V(n0)} & {V(w)} & {len(set(steps))} & {F(len(h))} & {F(H[0])} & {F(x['compared'])}")); print(p, "★ 増減の順序・値・答えが、" + ("論理の計算と" if f <= 5000 else "") + "命令表の実行に一致", len(steps), "命令", len(set(steps)), "種類", len(h), "回")
open("../docs/paper/rows_u22.tex", "w", newline="\n").write("\\\\\n".join(a[2] for a in sorted(out)) + "\\\\\\bottomrule\n")
