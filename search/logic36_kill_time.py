"""3,6/5：衝突（logic36_kinds.py で合格した種類）で、消される宇宙船が「まだ無傷か、もう無傷でないか」が、交わる点を通る時刻から測って、まわりの枠の有無によらず、いつも同じか（補題 3）。
続く 4 枠の有無 4^4 = 256 通りをすべて含む列を流し、消される 64 隻について、交わる点を通る前後 60 世代の毎世代の「無傷かどうか」の並びを、1 隻どうしだけをぶつけた時の並びと比べる。
「無傷」は、その宇宙船のマスが全部生きていること。52 番だけは、なくなった 1 世代あとに、ほかのセルも合わせて 1 世代だけマスがそろうが、これもまわりの枠によらない。
これが同じなら、静かな時（宇宙船のほかに何もない時）の形は、まわりの枠の有無だけで決まる。
usage: python -X utf8 logic36_kill_time.py DIR [始め 終わり]"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
import logic36_r110_proof as PF
from logic36 import key
from logic36_circuit import GP, P, V

W, NEAR = 75, 60


def times(A, B, seq):
    """枠 s の (消す側, 消される側) の有無が seq[s] の 2 ビットの列を流す。返り値：{消される枠: 無傷かどうかの並び}、おわりに残ったセルの数"""
    cross = lambda a, b: a[1] + P * np.dot((b[2] - a[2]) * np.abs(V(*a[0])), V(*a[0])) / 15      # 枠 0 が、交わる点を通る時刻
    ta, tb, h, ev = cross(A, B), cross(B, A), W * P / 15, []
    for s, v in enumerate(seq):
        for who, t0, on in ((A, ta, v & 1), (B, tb, v >> 1)):
            if on:
                ev.append((int(np.ceil(t0 + GP * s - h)), 0, s, who))
                if who is A or v != 3:
                    ev.append((int(np.floor(t0 + GP * s + h)), 2, s, who))
                else:
                    ev += [(int(np.floor(t0)) + GP * s + o, 1, s, who) for o in range(-NEAR, NEAR + 1)]
    ev.sort(key=lambda x: x[:3]); C = PF.U.Sim(np.zeros((0, 3), np.int64), 16); t = ev[0][0]; x = C.cells(); out = {}
    for T, k, s, who in ev:
        if T > t:
            C.m = len(x); C.cur[:C.m] = key(x); C.run(T - t); t = T; x = C.cells()
        y = PF.ship(who, s, t)
        if k == 0:                                                          # 入れる。まわりに何もないこと
            assert PF.far3(y, x), ("入口", s); x = np.concatenate([x, y])
        elif k == 2:                                                        # 取り除く。無傷であること
            assert PF.isin(y, x).all(), ("出口", s); x = x[~PF.isin(x, y)]
        else:
            out.setdefault(s, []).append(bool(PF.isin(y, x).all()))
    return out, len(x)


def job(a):
    i, r = a; A, B = K.base(r); ref = times(A, B, [3])[0][0]; n = ref.index(False)
    try:
        g, rest = times(A, B, PF.debruijn(4, 4))
    except AssertionError as e:
        return i, False, n, str(e)
    return i, len(g) == 64 and all(v == ref for v in g.values()) and ref[0] and not ref[-1], n - NEAR, sum(v != ref for v in g.values())


if __name__ == "__main__":
    R.init(sys.argv[1]); d = json.load(open(K.OUT)); L = [(i, r) for i, r in enumerate(d["kinds"]) if d["result"][str(i)][0]]; L = L[slice(*map(int, sys.argv[2:4]))] if len(sys.argv) > 3 else L; t0 = time.time(); bad, t = [], []
    with Pool(int(os.environ.get("NP", 6)), R.init, (sys.argv[1],)) as p:
        for k, (i, ok, n, why) in enumerate(p.imap_unordered(job, L)):
            t.append(n); bad += [] if ok else [(i, n, why)]
            if k % 50 == 49:
                print(k + 1, "/", len(L), "違う種類", len(bad), round(time.time() - t0), "秒", flush=True)
    print("調べた種類", len(L), "、消える時刻（交わる点を通る時刻から）", min(t), "〜", max(t), "、まわりの枠で変わる種類", len(bad), bad[:5], "★ 合格" if not bad else "不合格", round(time.time() - t0), "秒", flush=True)
