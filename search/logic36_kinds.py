"""3,6/5：「消す側だけが無傷で残る」直角の衝突 731 種類を、続く 4 枠の有無 4^4 通りすべてを含む列で検査し、乱れの入る箱を求める（logic36_r110_proof.event）。
向きの違いは盤面の回転・鏡で同じなので、種類ごとに 1 回でよい。結果は runs/logic_3-6-5_kinds.json：[合否, 静かな位相の数, 箱（消す列の基準位置から）]
usage: python -X utf8 logic36_kinds.py DIR"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import fullspeed
import logic36_r110 as R
import logic36_r110_proof as PF
from logic36_circuit import GP, OR, P, V, X, Z, orient_off

OUT = os.environ.get("KINDS_OUT", "runs/logic_3-6-5_kinds.json")


def base(r):
    """種類 r の、消す列と消される列（枠 0 どうしが当たる）"""
    g, b = (X, 0, V(0, 0, 0)), (Z, -r[1], V(*r[2:5])); return (g, b) if r[0] == "G" else (b, g)


def table(kinds):
    """(消す向き, 消される向き) → {(時刻の差, 位置の差)（消される列の位置を 0〜14 に直したもの）: (種類, 向き m)}"""
    T = {}
    for mi, m in enumerate(OR):
        for i, r in enumerate(kinds):
            (da, ta, qa), (db, tb, qb) = base(r); a, b = tuple(int(v) for v in m @ V(*da)), tuple(int(v) for v in m @ V(*db)); pa, pb = m @ qa + orient_off(m, da), m @ qb + orient_off(m, db)
            T.setdefault((a, b), {})[norm(a, ta, pa, b, tb, pb)] = (i, mi)
    return T


def raw(a, ta, pa, b, tb, pb):
    """2 本の列の関係を、列の表し方（15 マス = 20 世代ずらしても同じ列）によらない形にする：(枠 0 どうしの時刻の差, 位置の差 3 つ, 消される列に沿ったずれ, 消す列に沿ったずれ)。
    時刻の差は 48 で割らない。割ると、何枠目を消すかがわからなくなる"""
    A, B = V(*a), V(*b); d = np.asarray(pb, dtype=np.int64) - np.asarray(pa, dtype=np.int64); t = int(tb) - int(ta); i = int(np.dot(d, B)) // 15; d = d - 15 * i * B; t -= P * i; j = int(np.dot(d, A)) // 15; d = d - 15 * j * A; t -= P * j; return (t, *(int(v) for v in d), i, j)


def norm(*x):
    """raw の時刻の差を 48 で割った余りにしたもの（どの種類かを引くため。枠の番号は決まらない）"""
    r = raw(*x); return (r[0] % GP, *r[1:4])


def lines_of(r, mi):
    """種類 r を向き OR[mi] に回した、消す列と消される列"""
    m = OR[mi]; return tuple((tuple(int(v) for v in m @ V(*d)), t, m @ q + orient_off(m, d)) for d, t, q in base(r))


def wait_ac(low=101):
    """電源が外れていて、電池が low % 未満の間は待つ（Windows 以外では何もしない）"""
    if os.name != "nt":
        return
    import ctypes
    b = (ctypes.c_ubyte * 12)()
    while ctypes.windll.kernel32.GetSystemPowerStatus(b) and b[0] == 0 and b[2] < low:
        time.sleep(20)


def job(a):
    wait_ac(); i, r = a; A, B = base(r); x = PF.event((i, A, B)); return i, bool(x[1]), x[2], None if x[3] is None or x[3][0][0] >= PF.INF else x[3]


if __name__ == "__main__":
    o = sys.argv[1]; kinds = json.load(open(os.path.join(o, "kills.json"))); done = json.load(open(OUT))["result"] if os.path.exists(OUT) else {}; t0 = time.time()
    with Pool(int(os.environ.get("NP", 6)), initializer=fullspeed.on) as p:
        for k, (i, ok, q, box) in enumerate(p.imap_unordered(job, [(i, r) for i, r in enumerate(kinds) if str(i) not in done])):
            done[str(i)] = [ok, q, box]
            if k % 20 == 0:
                json.dump(dict(kinds=kinds, result=done), open(OUT, "w")); print(len(done), "/", len(kinds), "合格", sum(v[0] for v in done.values()), round(time.time() - t0), "秒", flush=True)
    json.dump(dict(kinds=kinds, result=done), open(OUT, "w")); print("終わり", len(done), "合格", sum(v[0] for v in done.values()), round(time.time() - t0), "秒", flush=True)
