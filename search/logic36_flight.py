"""3,6/5：カウンターの数がいくつでも同じに動くことの検査。
+1・-1 で、ずらす列を全部通ったあとに残る宇宙船の群れだけを置き、20 世代で、形を変えずにちょうど 15 マス進むことを確かめる（以後も帰納法で同じ）。
さらに、数 n を大きくした盤面（銃なし、n = 0, 1, 7）で、終わりの静物の位置と、ほかに何も残らないことを確かめる。
usage: python -X utf8 logic36_flight.py DIR"""
import sys

import numpy as np

import logic36_module2 as M2
from logic36 import GP, P
from logic36_circuit import SH, Z
from logic36_compile import module

if __name__ == "__main__":
    L, inp, own, pat = module(sys.argv[1]); B = np.array(L.D["block"], np.int64); srt = lambda c: np.unique(c, axis=0); allok = True
    for f, nm in ((1, "+1"), (-1, "-1")):
        A, _ = L.ships((f,), 0, 160, 144); on = [(L.ln[l, c], s) for l in (0, 1) for s, c in A[l] if c is not None]      # ずらす列を通ったあとの線。いけにえは途中で消えている
        fleet = lambda t: srt(np.concatenate([SH[Z].at(t - q[0] - GP * s) + q[1] for q, s in on])); t0 = -400; e = fleet(t0); n = len(e); ok = n == sum(len(SH[Z].at(t0 - q[0] - GP * s)) for q, s in on)
        for t in range(t0 + 1, t0 + P + 1):
            e = M2.run(e, 1, 200000); ok &= np.array_equal(srt(e), fleet(t))
        ok &= np.array_equal(fleet(t0 + P), srt(fleet(t0) + [0, 0, 15])); allok &= ok; print(nm, "宇宙船", len(on), "20 世代で 15 マス、互いに影響なし", ok, flush=True)
        for k in (0, 1, 7):
            if f < 0 and k == 0:
                continue
            e = np.concatenate([fleet(t0), B + [0, 0, 15 * k]]); e = M2.run(e, int(max(s * GP + q[0] - q[1][2] * 4 / 3 for q, s in on)) - t0 + 20 * k + 300, 200000); r = M2.same(e, B + [0, 0, 15 * (k + f)]); allok &= bool(r); print("  数", k, "→", k + f, "終わりのセル", len(e), r, flush=True)
    d, t, q = inp["T"]                                                      # 判定の宇宙船が何隻続いても同じか：1 隻ごとに、48 世代前とまったく同じ形に戻る
    for k in (0, 1):
        e = B + [0, 0, 15 * k]; T = t - 160; old = None; same = 0
        for s in range(16):                                               # 遠くへ抜けた宇宙船は、宇宙船どうしのすき間（193）で切って除く
            e = np.concatenate([e, SH[d].at(-160) + q]); e = M2.run(e, GP, 200000); e = e[(e - q) @ np.array(d) < 193]; c = srt(e); same = same + 1 if old is not None and np.array_equal(c, old) else 0; old = c
        ok = same >= 3; allok &= ok; print("判定の列 数", k, "48 世代ごとに同じ形", ok, "続いた回数", same, flush=True)
    print("★ 合格" if allok else "不合格")
