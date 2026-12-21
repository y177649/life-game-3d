"""3,6/5：銃 3 台と「片方だけ無傷で残る衝突」で半加算器（和 = A xor B、桁上がり = A and B）を組み、端のない空間で動かして確かめる。
  ¬B  : 銃 Gb を B1 が消す        桁上がり : ¬B が A1 を消す（A1 の列に A∧B が残る）
  ¬桁上がり : 銃 H を桁上がりが消す   NOR : 銃 Gn を A2・B2 が消す   和 : NOR が H を消す（H の列に A xor B が残る）
入力は写し A1・A2・B1・B2 で与える（分ける部品は 38 節で別に確かめた）。列のつながりが木なので、置き方の矛盾が起きない。
向き・衝突の種類・場所を無作為に選び、真理値表どおりに動く置き方が見つかるまで試す。出力は要約の数行だけ。
usage: python -X utf8 logic36_adder.py DIR [試す数]"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from logic36_circuit import DD, GP, Circuit, V, Z, after, before, gunlib, links, run

A = [0, 0, 1, 1, 0, 1, 0, 1, 1, 0]; B = [0, 1, 0, 1, 1, 0, 0, 1, 1, 0]; N = len(A); T0 = 600
WANT = {"和": [a ^ b for a, b in zip(A, B)], "桁上がり": [a & b for a, b in zip(A, B)], "NOR": [1 - (a | b) for a, b in zip(A, B)]}
TYPES = LIB = None; CACHE = {}


def init(o):
    global TYPES, LIB
    TYPES = json.load(open(os.path.join(o, "kills.json"))); LIB = gunlib(os.path.join(o, "gunlib.pkl"))


def pick(rng, dk, dv):
    if (dk, dv) not in CACHE:
        CACHE[dk, dv] = links(TYPES, dk, dv)
    L = CACHE[dk, dv]; return L[rng.integers(len(L))]


def line3(d, tq):
    return (d, int(tq[0]), np.asarray(tq[1], np.int64))


def build(seed):
    rng = np.random.default_rng(seed); perp = lambda d: [e for e in DD if np.dot(e, d) == 0]; ch = lambda d: perp(d)[rng.integers(4)]
    A1 = (Z, T0, V(0, 0, 0)); d = ch(Z); Gb = line3(d, before(A1, pick(rng, d, Z), 6, d)[1:])
    d = ch(Gb[0]); B1 = line3(d, before(Gb, pick(rng, d, Gb[0]), -6, d)[1:])
    d = ch(Z); H = line3(d, after(A1, pick(rng, Z, d), 14))
    d = ch(H[0]); Gn = line3(d, before(H, pick(rng, d, H[0]), 6, d)[1:])
    d = ch(Gn[0]); A2 = line3(d, before(Gn, pick(rng, d, Gn[0]), -6, d)[1:])
    d = ch(Gn[0]); B2 = line3(d, before(Gn, pick(rng, d, Gn[0]), -12, d)[1:])
    return dict(A1=A1, A2=A2, B1=B1, B2=B2, Gb=Gb, H=H, Gn=Gn)


def job(seed):
    L = build(seed); C = Circuit(LIB)
    for g in ("Gb", "H", "Gn"):
        C.gun(L[g])
    for nm, bits in (("A1", A), ("A2", A), ("B1", B), ("B2", B)):
        C.ships(L[nm], [s for s in range(N) if bits[s]])
    try:
        c0 = C.start()
    except AssertionError:
        return seed, "重なり", None
    out = {"和": (L["H"], 6), "桁上がり": (L["A1"], 14), "NOR": (L["Gn"], 6)}
    T = max(l[1] + GP * (N - 1) + 20 * (k + 3) for l, k in out.values()); e = run(c0, T)
    got = {nm: [C.bit(e, l, T, s) for s in range(N)] for nm, (l, k) in out.items()}
    ok = all(got[k] == WANT[k] for k in WANT)
    return seed, "成功" if ok else "失敗", (c0, T, got, L) if ok else None


if __name__ == "__main__":
    o = sys.argv[1]; M = int(sys.argv[2]) if len(sys.argv) > 2 else 400; cnt = {}
    with Pool(10, init, (o,)) as p:
        for seed, st, r in p.imap_unordered(job, range(M)):
            cnt[st] = cnt.get(st, 0) + 1
            if r:
                p.terminate(); break
    print("試した", sum(cnt.values()), cnt)
    if r:
        c0, T, got, L = r; np.save(os.path.join(o, "adder.npy"), c0)
        json.dump({"seed": seed, "A": A, "B": B, "T": int(T), "got": got, "want": WANT, "lines": {k: [list(v[0]), v[1], v[2].tolist()] for k, v in L.items()}},
                  open(os.path.join(o, "adder.json"), "w"), ensure_ascii=False)
        print(f"★ 半加算器が動いた（種 {seed}）。{len(c0)} セル、大きさ {(np.ptp(c0, axis=0) + 1).tolist()}、{T} 世代")
        for k in WANT:
            print(" ", k, "".join(map(str, got[k])), "期待", "".join(map(str, WANT[k])))
