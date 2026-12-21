"""3,6/5：周期 4・8 の宇宙船も「宇宙船」と数えて、2 つの物の衝突を分類し直す（logic36_react.py は周期 20 しか数えず、ほかが出た結果を捨てていた）。
宇宙船の種類：0 = 周期 20、1 = 周期 4（20〜44 セル）、2 = 周期 8、3 = 周期 4 の大きいもの。線は [向き, τ, q, 種類, 回し方]、時刻 t に at(t-τ)+q。
usage: python -X utf8 logic36_react4.py still|perp|head 当てる側の種類 相手の種類 DIR    （still の相手は使わない）"""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import logic36_react as A                                                  # スレッド数の設定も入る
import numpy as np

from logic36 import X, Z, canon, key, orients, run, unkey
from logic36_circuit import DD, V

HERE = os.path.dirname(os.path.abspath(__file__)); NZ = (0, 0, -1)


class Ship:
    def __init__(self, fr, d, P, D):
        self.fr, self.d, self.P, self.D = fr, V(*d), P, D

    def at(self, t):
        q, r = divmod(int(t), self.P); return self.fr[r] + q * self.D * self.d


def make():
    """種類 × 向き × 回し方"""
    ex = [(s["period"], s["move"], s["example"]) for s in json.load(open(os.path.join(HERE, "runs", "ships_3-6-5.json")))]; K = []
    for P, mv, c in sorted(ex, key=lambda e: (e[0] != 20, e[0], len(e[2])))[:2] + [e for e in ex if e[0] == 8] + [e for e in ex if e[0] == 4 and len(e[2]) == 56]:
        c = np.array(c, np.int64); fr = [c]
        for _ in range(P - 1):
            fr.append(run(fr[-1], 1))
        i = min(range(P), key=lambda i: (len(fr[i]), i)); D = max(map(abs, mv)); e = run(fr[-1], 1); dv = e.min(0) - fr[0].min(0); assert canon(e) == canon(c) and np.abs(dv).sum() == D
        fr = fr[i:] + [f + dv for f in fr[:i]]; R = {}
        for d in DD:
            seen = set()
            for m in orients():
                if tuple(m @ dv // D) == d:
                    f = [x @ m.T for x in fr]; f = [x - f[0].min(0) for x in f]; k = canon(f[0])
                    if k not in seen:
                        seen.add(k); R.setdefault(d, []).append(Ship(f, d, P, D))
        K.append(R)
    return K


K = make(); TAB = {}
for kd, R_ in enumerate(K):
    for d_, l_ in R_.items():
        for ro, s_ in enumerate(l_):
            for i_, f_ in enumerate(s_.fr):
                TAB.setdefault(canon(f_), (d_, i_, f_.min(0), kd, ro))


def line(d, tau, q, kd, ro):
    s = K[kd][d][ro]; j = int(np.dot(q, d)) // s.D; return [list(map(int, d)), int(tau) - s.P * j, [int(v) for v in np.asarray(q) - s.D * j * V(*d)], kd, ro]


def classify(cells, T=170):
    k = A.sim(np.sort(key(np.concatenate(cells))), T, A.NB27, 900)
    if len(k) == 0 or len(k) > 700:
        return ([], []) if len(k) == 0 and T > 0 else None
    c = unkey(k)
    for r in (2, 4, 7, 9):                                                 # 宇宙船は位相によって 9 マス離れた部分に分かれる
        ships, still, rest = [], [], []
        for g in A.groups(c, r):
            e = TAB.get(canon(g))
            if e:
                ships.append(line(e[0], T - e[1], g.min(0) - e[2], e[3], e[4]))
            elif len(g) <= 60 and np.array_equal(A.sim(np.sort(key(g)), 1, A.NB27, 900), np.sort(key(g))):
                still.append(g.tolist())
            else:
                rest.append(g)
        if not rest:
            return ships, still
        c = c if not ships else c                                          # 次の距離で全部やり直す
    return None


SHAPES = None


def job(a):
    kind, c, ka, kb = a
    if kind == "still":
        k, x, y, z, ph = c; cells = [np.array(SHAPES[k], np.int64), K[ka][Z][0].at(ph) + [x, y, z]]; own = [line(Z, -ph, V(x, y, z), ka, 0)]
    else:
        d = X if kind == "perp" else NZ; x, y, z, ph, qh = c; cells = [K[kb][d][0].at(qh), K[ka][Z][0].at(ph) + [x, y, z]]; own = [line(d, -qh, V(0, 0, 0), kb, 0), line(Z, -ph, V(x, y, z), ka, 0)]
        D = np.abs(cells[0][:, None] - cells[1][None]).max(2).min()
        if D < 3:
            return "near"
    r = classify(cells)
    if r is None:
        return None
    if (kind != "still" and all(o in r[0] for o in own)) or (kind == "still" and own[0] in r[0] and len(r[0]) == 1):
        return "pass"
    return [list(map(int, c)), r[0], r[1], own]


def init(s):
    global SHAPES
    SHAPES = s


def ext(s):
    f = np.concatenate(s.fr); return f.min(0), f.max(0)


def main():
    kind, ka, kb, o = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t0 = time.time(); shapes = None; J = []; a = K[ka][Z][0]; lo, hi = ext(a)
    if kind == "still":
        shapes = json.load(open(os.path.join(o, "morph.json")))["shapes"]; seen = set()
        for k, c in enumerate(shapes):
            c = np.array(c, np.int64); kk = min(canon(c @ m.T) for m in orients() if m[2, 2] == 1)
            if kk in seen:
                continue
            seen.add(kk); s = c.max(0) + 1
            J += [(kind, (k, x, y, -int(hi[2]) - 3 - z, 0), ka, 0) for x in range(-hi[0] - 1, s[0] - lo[0] + 1) for y in range(-hi[1] - 1, s[1] - lo[1] + 1) for z in range(a.D)]
    else:
        b = K[kb][X if kind == "perp" else NZ][0]; l2, h2 = ext(b); big, sm = max(a.P, b.P), min(a.P, b.P); W = max(a.D, b.D)
        for y in range(l2[1] - hi[1] - 1, h2[1] - lo[1] + 2):
            if kind == "perp":                                             # b は +x へ、a は +z へ。交点までの差 s をすべて
                for s in range(-44, 45):
                    for r in range(W):
                        for ph in range(sm):
                            J.append((kind, (int(h2[0]) + 14 + r, int(y), -int(hi[2]) - 14 - r + s, ph if a.P == sm else 0, 0 if a.P == sm else ph), ka, kb))
            else:
                for x in range(l2[0] - hi[0] - 1, h2[0] - lo[0] + 2):
                    J += [(kind, (int(x), int(y), int(l2[2]) - int(hi[2]) - 3 - r, ph if a.P == sm else 0, 0 if a.P == sm else ph), ka, kb) for r in range(2 * W) for ph in range(sm)]
    print(kind, ka, kb, f"{len(J):,} 通り", flush=True); cnt = collections.Counter(); tab = collections.Counter(); ex = {}; n = 0; f = os.path.join(o, f"react4_{kind}_{ka}{kb}.json"); rnd = np.random.default_rng(0).permutation(len(J))
    with Pool(12, init, (shapes,)) as p, open(f + ".tmp", "w") as w:
        for r in p.imap_unordered(job, [J[i] for i in rnd], 100):
            if not isinstance(r, list):
                cnt[str(r)] += 1; continue
            w.write(("[" if n == 0 else ",\n") + json.dumps(r)); n += 1; own = r[3]
            for l in r[1]:
                if l in own:
                    continue
                i = int(np.argmax(np.abs(l[0]))); lat = [v for v in range(3) if v != i]; par = [x for x in own if abs(x[0][i]) == 1]; e = min(par, key=lambda x: (sum(abs(l[2][v] - x[2][v]) for v in lat), x[3] != l[3])) if par else None
                dl = tuple(sorted(abs(l[2][v] - e[2][v]) for v in lat)) if e else None; same = e is not None and e[0] == l[0]
                dr = (l[2][i] * l[0][i] - e[2][i] * e[0][i]) % 3 if e else None
                t = (f"{e[3] if e else '-'}→{l[3]}", "同じ向き" if same else "逆向き" if e else "新しい軸", "横のずれ", dl, "余り", dr, "隻数", len(r[1]), "静物", len(r[2])); tab[t] += 1; ex.setdefault(t, r[0])
        w.write("]" if n else "[]")
    os.replace(f + ".tmp", f); print(f"{time.time() - t0:.0f} 秒。結果 {n} {dict(cnt)}", flush=True); agg = collections.Counter(); one = collections.Counter()
    for t, v in tab.items():
        agg[(t[0], t[1], "横ずれなし" if t[3] == (0, 0) else "横ずれあり" if t[3] else "-", "余り", t[5])] += v
        if t[7] == 1 and t[3] != (0, 0):
            one[t] += v
    for k, v in agg.most_common(30):
        print(v, *k)
    print("1 隻だけ出て、横がずれる（または新しい軸の）もの")
    for k, v in one.most_common(12):
        print(v, *k, "例", ex[k])


if __name__ == "__main__":
    main()
