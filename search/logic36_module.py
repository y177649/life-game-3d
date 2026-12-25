"""3,6/5：±1 の部品。銃の級が 1 つずつの 2 本の線（横に 10 マス）と、級をずらす直角の列（入る級ごとに 1 本）で、同じ静物を +1 も −1 もする。
words：minclass.json の組から、宇宙船の少ない当て方を選ぶ。solve：枠とずらす列の置き方を無作為に選び、宇宙船を置いて確かめる。
usage: python -X utf8 logic36_module.py DIR words|solve [秒]"""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_lanes as L
from logic36 import P, Z, key, unkey
from logic36_circuit import SH, V
from logic36_machine import NB27, _run
from logic36_pm import check

W = L.W; LAT = (V(0, 0, 0), V(0, 10, 0)); same = lambda a, b: set(map(tuple, a.tolist())) == set(map(tuple, b.tolist()))


def run(c, n, cap=12000):
    """n 世代進める。セルが cap 個を超えたら（爆発とみなして）そこで止める。
    表の大きさはセル数 × 12 を目安にする（足りなければ _run が自分で広げる）
    セルの番号（key）は座標が ±2^20 までしか入らないので、超えそうなら原点をずらして計算する（U22 の遠い銃が、違う場所に置かれていた。12月23日）"""
    if len(c) and np.abs(c).max() >= (1 << 20) - n - 1002:
        o = (c.min(0) + c.max(0)) // 2; assert np.ptp(c, axis=0).max() < (1 << 21) - 2 * n - 8, "広がりが大きすぎて、1 度に計算できない"; return run(c - o, n, cap) + o
    k = key(c)
    while n > 0 and len(k) < cap:
        M = (1 << int(np.ceil(np.log2(len(k) * 12 + 8192)))) - 1
        k = _run(k, min(n, 20), NB27, M); n -= 20
    return unkey(k)


def trees(cs, g, one=True):
    """銃の級 g から cs の全部へ行く木（浅い順）：{級: (親, ずれ)}"""
    par = {g: None}; q = [g]
    while q:
        u = q.pop(0)
        for d in (3, 9, 12, 4):
            v = (u + d) % 15
            if v in cs and v not in par and not (one and d == 4 and u != g):
                par[v] = (u, d); q.append(v)
    return par


def words(o):
    E = np.load(os.path.join(o, "core_0_10.npy")); sh = json.load(open(os.path.join(o, "morph.json")))["shapes"]; best = []; dec = lambda s: (s // (W * W * 15), s // (W * 15) % W - 40, s // 15 % W - 40, s % 15)
    for n, (gd, ga), (A, B, _) in json.load(open(os.path.join(o, "minclass.json"))):
        out = collections.defaultdict(dict); m = np.isin(E[:, 3], A) & (E[:, 4] == 0) | np.isin(E[:, 3], B) & (E[:, 4] == 1)
        for a, b, mz, c, l in E[m].tolist():
            out[a].setdefault((b, mz), (l, c))
        for s0 in list(out):
            if len(sh[dec(s0)[0]]) != 4:
                continue
            seen = {(s0, 0): None}; cur = [(s0, 0)]; got = {}
            for _ in range(30):
                nx = []
                for s, z in cur:
                    for (b, mz), lc in out[s].items():
                        q = z + mz
                        if abs(q) <= 60 and (b, q) not in seen:
                            seen[b, q] = ((s, z), lc); nx.append((b, q))
                            if b == s0 and abs(q) == 15 and q not in got:
                                w, k = [], (b, q)
                                while seen[k]:
                                    k, x = seen[k]; w.append(x)
                                got[q] = w[::-1]
                cur = nx
                if not cur or len(got) == 2:
                    break
            if len(got) == 2:
                best.append((n, len(got[15]) + len(got[-15]), (ga, (ga + gd) % 15), (A, B), dec(s0), got[15], got[-15]))
    best.sort(key=lambda v: (v[0] + v[1] / 4)); R = []
    for b in best:
        if len(R) >= 12:
            break
        if all(check(sh, b[4], w, q, 0, 10, 96) for w, q in ((b[5], 15), (b[6], -15))):
            k, x, y, z = b[4]; R.append(dict(lines=b[0], guns=b[2], classes=b[3], state=b[4], block=(np.array(sh[k]) + [x, y, z]).tolist(), plus=b[5], minus=b[6])); print(b[0], "本、銃の級", b[2], "+", len(b[5]), "隻 −", len(b[6]), "隻", b[4], flush=True)
    json.dump(R, open(os.path.join(o, "module_words.json"), "w")); print("候補", len(best), "確かめた", len(R))


class Mod:
    """置き方。lane[l] = 銃の列 (τ, q)、X[(l, 級)] = (ずらす列の向き, τ, q)、ln[(l, 級)] = その級になったあとの列 (τ, q)"""

    def __init__(self, D, dt, rng, lib, step=3):
        self.D = D; self.lane = [(0, V(0, 0, D["guns"][0])), (int(dt), LAT[1] + V(0, 0, D["guns"][1]))]; self.ln, self.X, self.path, self.kz = {}, {}, {}, {}
        tr = [trees(D["classes"][l], D["guns"][l]) for l in (0, 1)]; E = [(l, v) for l in (0, 1) for v in tr[l] if tr[l][v]]; depth = lambda l, v: 0 if not tr[l][v] else 1 + depth(l, tr[l][v][0]); E.sort(key=lambda e: (depth(*e), rng.random()))
        for l in (0, 1):
            self.ln[l, D["guns"][l]] = self.lane[l]; self.path[l, D["guns"][l]] = []
        k = -step * len(E) - 4 - int(rng.integers(0, 3))
        for l, v in E:
            u, d = tr[l][v]; t, q = self.ln[l, u]; B = lib[str(d)]; B = [b for b in B if b[0][1] == 0] if rng.random() < .8 else B
            o, dt_, x, y, z, w, _ = B[rng.integers(len(B))]; o = tuple(o); self.X[l, v] = (o, t + dt_ + P * k, q + V(x, y, z + 15 * k)); self.ln[l, v] = (t + w[0], q + V(*w[1:])); self.path[l, v] = self.path[l, u] + [v]; self.kz[l, v] = k; k += int(rng.integers(step - 1, step + 2))
        self.tr = tr

    def arrive(self, l, c, s):
        t, q = self.ln[l, c]; return t + 48 * s - q[2] * 4 / 3

    def slots(self, word, s0, gap):
        """当てる順に、到着が gap 世代以上あく枠。+4 を通る宇宙船は、次の枠にいけにえを置く"""
        use, sac, T = {}, set(), -1e9
        for l, c in word:
            s = s0
            while self.arrive(l, c, s) < T + gap or (l, s) in use or (l, s) in sac or (self.four(l, c) and (l, s + 1) in use):
                s += 1
            T = self.arrive(l, c, s); use[l, s] = c
            if self.four(l, c):
                sac.add((l, s + 1))
        return use, sac

    def four(self, l, c):
        return any(self.tr[l][v][1] == 4 for v in self.path[l, c])

    def cells(self, use, sac, t):
        out = [SH[Z].at(t - self.lane[l][0] - 48 * s) + self.lane[l][1] for l, s in list(use) + list(sac)]; hit = set()
        for (l, s), c in use.items():
            for v in self.path[l, c]:
                o, a, q = self.X[l, v]; hit.add((l, v, s)); out.append(SH[o].at(t - a - 48 * s) + q)
        return out, hit


def trial(a):
    D, seed, sec = a; rng = np.random.default_rng(seed); t0 = time.time(); lib = json.load(open(os.path.join(sys.argv[1], "shiftlib.json"))); n = collections.Counter(); B = np.array(D["block"], np.int64)
    while time.time() - t0 < sec:
        M = Mod(D, rng.integers(48), rng, lib, int(rng.integers(2, 5))); gap = int(rng.choice([96, 120, 144])); n["試した"] += 1; good = True
        for w, q in ((D["minus"], -1), (D["plus"], 1)):
            use, sac = M.slots(w, 0, gap); T0 = -600; c, _ = M.cells(use, sac, T0); u = np.concatenate(c)
            if len(np.unique(u, axis=0)) != len(u):
                good = False; n["重なり"] += 1; break
            T1 = int(max(M.arrive(l, x, s) for (l, s), x in use.items())) + 400; e = run(np.concatenate([u, B]), T1 - T0)
            if not same(e, B + [0, 0, 15 * q]):
                good = False; n["−で違う" if q < 0 else "+で違う"] += 1; break
        if good:
            return dict(D=D, seed=seed, gap=gap, lane=[(t, q.tolist()) for t, q in M.lane], X=[[l, v, list(o), int(t), q.tolist()] for (l, v), (o, t, q) in M.X.items()], kz=[[l, v, k] for (l, v), k in M.kz.items()]), M, n
    return None, None, n


if __name__ == "__main__":
    o = sys.argv[1]
    if sys.argv[2] == "words":
        words(o); sys.exit()
    R = json.load(open(os.path.join(o, "module_words.json"))); sec = float(sys.argv[3]); N = int(os.environ.get("NP", 8)); n = collections.Counter(); G = []
    with Pool(N) as p:
        for g, M, c in p.imap_unordered(trial, [(R[i % len(R)], 1000 + i, sec) for i in range(N)]):
            n += c
            if g:
                G.append((g, M)); print("できた", g["D"]["guns"], "+", len(g["D"]["plus"]), "−", len(g["D"]["minus"]), "間隔", g["gap"], flush=True)
    print(dict(n), "できた", len(G))
    if G:
        import pickle
        pickle.dump(G, open(os.path.join(o, "module.pkl"), "wb"))
