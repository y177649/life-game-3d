"""3,6/5：+1 と −1 を同じ静物でするのに使う級の数を、線 2 本の合計で最少にする（無作為な順に 1 つずつ除く）。
ずらす列は、入る級ごとに 1 本要る。級 c は、銃の級から +3・+9・+12・+4 をたどって着ける道（途中の級も数える）で作る。
usage: python -X utf8 logic36_minclass.py DIR dx,dy 銃の級の差の一覧 [秒]"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_lanes as L
from logic36_minlines import both

STEP = (3, 9, 12, 4); E = None; ONE = bool(os.environ.get("ONE"))       # ONE=1：+4 は銃の級からの 1 回だけ


def tree(cs, g):
    """銃の級 g から cs だけを通って着ける級と、その親。全部に着けなければ None"""
    par = {g: None}; q = [g]
    while q:
        u = q.pop(0)
        for d in STEP:
            v = (u + d) % 15
            if v in cs and v not in par and not (ONE and d == 4 and u != g):
                par[v] = (u, d); q.append(v)
    return par if len(par) == len(set(cs) | {g}) else None


def ok(A, B):
    m = np.isin(E[:, 3], list(A)) & (E[:, 4] == 0) | np.isin(E[:, 3], list(B)) & (E[:, 4] == 1); r = both(E[m]); return sum(v[0] for v in r) if r else 0


def init(e):
    global E
    E = e


def job(a):
    seed, gs, sec = a; rng = np.random.default_rng(seed); t0 = time.time(); R = {}
    while time.time() - t0 < sec:
        gd = int(rng.choice(gs)); ga = int(rng.integers(15)); gb = (ga + gd) % 15; S = [{c for c in range(15) if not ONE or (c - g) % 3 < 2} for g in (ga, gb)]; todo = [(l, c) for l in (0, 1) for c in S[l] if c != (ga, gb)[l]]; rng.shuffle(todo)
        if not ok(*S):
            continue
        for _ in range(2):
            for l, c in [tuple(map(int, v)) for v in todo]:
                if c in S[l]:
                    T = [set(S[0]), set(S[1])]; T[l].discard(c)
                    if tree(T[0], ga) and tree(T[1], gb) and ok(*T):
                        S = T
        n = len(S[0]) + len(S[1]) - 2; k = (gd, ga)
        if k not in R or n < R[k][0]:
            R[k] = (n, sorted(S[0]), sorted(S[1]), ok(*S))
    return R


if __name__ == "__main__":
    o, d = sys.argv[1], tuple(map(int, sys.argv[2].split(","))); gs = list(map(int, sys.argv[3].split(","))); sec = float(sys.argv[4]) if len(sys.argv) > 4 else 300; f = os.path.join(o, f"core_{d[0]}_{d[1]}.npy")
    if not os.path.exists(f):
        L.init(os.path.join(o, "morph.json")); e = np.unique(np.concatenate([np.c_[L.edges(d[0] * l, d[1] * l, r), np.full(len(L.H) * 5, l)] for l in (0, 1) for r in range(3)]), axis=0); e = e[(e[:, 0] != e[:, 1]) | (e[:, 2] != 0)]; np.save(f, np.concatenate([x for _, x in both(e)]))
    e = np.load(f); n = int(os.environ.get("NP", 8)); B = {}
    with Pool(n, init, (e,)) as p:
        for R in p.imap_unordered(job, [(i, gs, sec) for i in range(n)]):
            for k, v in R.items():
                if k not in B or v[0] < B[k][0]:
                    B[k] = v
    X = sorted((v[0], k, v[1:]) for k, v in B.items()); json.dump(X, open(os.path.join(o, "minclass.json"), "w"))
    for x in X[:10]:
        print("ずらす列", x[0], "本。級の差・線 1 の銃の級", x[1], "線 1 の級", x[2][0], "線 2 の級", x[2][1], "状態", x[2][2])
