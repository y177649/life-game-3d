"""3,6/5：証明の文書（docs/PROOF_TURING.md）に書く数を計算する。
 1. 衝突：静かな時から次の静かな時までの 48 世代に、乱れの箱へ 3 マス以内に近づく枠は、続く 4 枠の中におさまるか（補題 3）
 2. 衝突：箱が、交わる点から 2 本の列に沿ってどこまで広がるか。同じ列の上の衝突を何マス離せばよいか（補題 5）
 3. カウンター：1 回の ±1 が使う枠の範囲と、静物へ向かう宇宙船が高さ 0 を通る時刻（補題 4）
 4. カウンター：高さ -30 より上の乱れと、信号線・判定の列の通り道との距離（補題 4：数が大きいとき）
usage: python -X utf8 logic36_bounds.py DIR"""
import json
import os
import sys

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
import logic36_r110_proof as PF
from logic36 import GP, P
from logic36_circuit import V
from logic36_compile import OPW, module
from logic36_layout_proof import prism

if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); d = json.load(open(K.OUT)); WA, WB = PF.WA, PF.WB; allok = True
    span, ext = 0, []
    for i, r in enumerate(d["kinds"]):
        ok, q, box = d["result"][str(i)]
        if not ok or box is None:
            continue
        A, B = K.base(r); lo, hi = np.array(box); ia, ib = R.ax(A[0]), R.ax(B[0]); ext.append((lo[ia] - B[2][ia], hi[ia] - B[2][ia], lo[ib] - A[2][ib], hi[ib] - A[2][ib]))
        for t0 in range(GP):                                                # 静かな時の位相は種類で違うので、48 通りすべてで調べる
            sl = []
            for dv, ta, qa in (A, B):
                a = R.ax(dv); sg = int(np.sum(dv)); w = [qa[a] + min(WA * 1, WA), qa[a] + WB]      # 枠 s の宇宙船は、時刻 t に、軸の上の w + 15 (t - ta - 48 s)/20 の近くにいる
                for s in range(-12, 13):
                    x0, x1 = 15 * (t0 - ta - GP * s) / P * sg, 15 * (t0 + GP - ta - GP * s) / P * sg
                    if min(x0, x1) + w[0] - 1 <= hi[a] + 3 and max(x0, x1) + w[1] + 1 >= lo[a] - 3:
                        sl.append(s)
            span = max(span, max(sl) - min(sl) + 1 if sl else 0)
    e = np.array(ext); ok = span <= 4; allok &= ok; print("1. 48 世代に箱へ近づく枠は、続く", span, "枠の中", "★" if ok else "4 枠を超える")
    need = max(e[:, 3].max(), e[:, 1].max()) - min(e[:, 2].min(), e[:, 0].min()) + 3; print("2. 箱の広がり：消す列に沿って", e[:, 0].min(), "〜", e[:, 1].max(), "、消される列に沿って", e[:, 2].min(), "〜", e[:, 3].max(), "→ 同じ列の衝突は", need, "マス離せばよい")
    L, inp, own, pat = module(o)
    for op, nm in ((1, "+"), (-1, "-")):
        S, _ = L.ships((op,), 0, 160, 144); t = [(L.ln[l, c][0] + GP * s - L.ln[l, c][1][2] * P / 15) / GP + OPW for l in (0, 1) for s, c in S[l] if c is not None]; v = [x + OPW for y in pat[nm].values() for x in y]
        print("3. 操作", nm, "空ける枠", min(v), "〜", max(v), "、静物へ向かう", len(t), "隻が高さ 0 を通る時刻（枠）", round(min(t), 1), "〜", round(max(t), 1))
    c = np.unique(np.concatenate([np.load(os.path.join(o, f"module_splash_{x}.npy")) for x in ("+0", "-1", "T0", "T1", "T2")]), axis=0); u = c[c[:, 2] > -30]
    for n in ("W0", "W1", "W2"):
        lo, hi = prism(inp[n]); g = int(np.maximum(lo - u, u - hi).max(1).min()); allok &= g >= 3; print("4. 上の乱れと", n, "の通り道の距離", g, "★" if g >= 3 else "近い")
    lo, hi = prism(inp["T"])
    for n in ("W0", "W1", "W2", "A0", "A1"):
        a, b = prism(inp[n]); g = int(np.maximum(lo - b, a - hi).max()); allok &= g >= 3; print("   判定の列と", n, "の通り道の距離", g, "★" if g >= 3 else "近い")
    print("★ 合格" if allok else "不合格")
