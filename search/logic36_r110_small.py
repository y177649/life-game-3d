"""3,6/5：いろいろな TMIN で作ったルール 110 の置き方（r110_plans*.json）を小さい順に並べ、証明の検査に合格するものを探す。
usage: python -X utf8 logic36_r110_small.py DIR [調べる数]"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import logic36_r110 as R
import logic36_r110_proof as F
from logic36_circuit import V


def size(p):
    """1 マスの部品（使う場所すべて）を囲む箱のいちばん長い辺、|T| の最大、K"""
    q = np.array([np.array(l[2]) + 15 * k * V(*l[0]) for n, l in p["L"].items() for k in p["ev"][n]]); return int(np.ptp(q, 0).max()), int(np.abs(p["T"]).max()), p["K"]


if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); P = []
    for f in glob.glob(os.path.join(o, "r110_plans*.json")):
        if "gap9" not in f and os.path.getmtime(f) > os.path.getmtime(os.path.join(o, "r110_best_gap9.json")):
            P += json.load(open(f))
    P.sort(key=lambda p: size(p)[0] + size(p)[1] + 10 * p["K"]); out = []; print("置き方", len(P), flush=True)
    with Pool(10) as pool:
        for p in P[:int(sys.argv[2]) if len(sys.argv) > 2 else 8]:
            ok, r = F.prove(p, pool); print(size(p), "★" if ok else "だめ", r["使える枠"] if ok else str(r)[:200], flush=True)
            if ok:
                out.append(p); json.dump(out, open(os.path.join(o, "r110_small.json"), "w"))
