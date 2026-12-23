"""3,6/5：U22 のセルの計算の記録（runs/logic_3-6-5_u22_run_*.json）から、論文の表 docs/paper/rows_u22.tex を作る。止まったものだけ。
論理の計算（logic36_logic.simulate）の増減の順序・値と、命令表をそのまま実行した答えに、もう 1 度比べてから書く"""
import glob
import json

import logic36_r110 as R
from logic36_layout_proof import settle
from logic36_logic import read_layout, reference, simulate

R.init("runs/logic36_parts"); D = settle(read_layout("runs/logic_3-6-5_u22_layout.json.gz")); out = []; F = lambda v: f"{v:,}".replace(",", "\\,")
for p in glob.glob("runs/logic_3-6-5_u22_run_*.json"):
    x = json.load(open(p, encoding="utf8")); n0 = x["start"]; c = list(n0); h = []; f = int(x["frame"]) + 1; end, log = simulate(D, n0, f); w, steps, j = reference(D["prog"], n0, 10**6)
    for a in log:
        if a[3] != c:
            c = a[3]; h.append(c)
    assert x["halt"] and all(a == b for a, b in x["halt"][1].values() if b) and [v for _, v in x["counts"]][1:] == h and h[-1] == w == end and j == "H" and x["mismatches"] == 0
    out.append((n0[1], n0[2], f"{n0[1]} & {n0[2]} & {F(x['start_cells'])} & $({','.join(map(str, w))})$ & {len(h)} & {F(x['halt'][0])} & {F(x['compared'])}")); print(p, "★ 増減の順序・値・答えが、論理の計算と命令表の実行に一致", len(steps), "命令", len(h), "回")
open("../docs/paper/rows_u22.tex", "w", newline="\n").write("\\\\\n".join(a[2] for a in sorted(out)) + "\\\\\\bottomrule\n")
