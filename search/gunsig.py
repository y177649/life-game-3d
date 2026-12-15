"""銃の「動く部分」の目印と、同じ動きをするルールの範囲。

目印（signature）:
  端のない空間で落ち着かせたあと 1 周期動かし、各位相の盤面から
    - 1 周期ずっと生きているセル（静物など）
    - small_max 世代以下の周期でくり返すセル（小さな振動子）
  を比べるときだけ消す（動かすときは残す）。残りを距離 D でつながるかたまりに分け、出ていく宇宙船と同じ形の
  かたまり（丸ごとの宇宙船）を除いて、かたまりの形の目印（48 通りの向きでそろえたもの）を位相ごとに集める。
  1 周期分を並べ替えて 1 つのハッシュにする。D は、遠くへ出ていった物が宇宙船 1 隻ずつのかたまりになる最小の距離
  （3,6/5 の周期 20 の宇宙船は、位相によってセルどうしが 2 マスより離れるので D = 9）。
  銃の位相・向き・位置、余分な静物や小さな振動子によらない（3,6/5 の周期 288 の銃 4 つで確かめた。RESEARCH_LOG 26 節）。
  空間は切らない（外へ出た宇宙船を途中で切ると、そのかけらがエンジンに戻ってくることがあるため）。

ルールの範囲（rule_range）:
  1 周期のあいだに、生きているセルと死んでいるセルが実際にとった「生きている隣の数」を集める。
  使われなかった数は、生存・誕生のどちらに入れても動きが変わらない。最小と最大のルールを返す（ship_info と同じ考え方）。

使い方:
  python gunsig.py GUNS.jsonl [...]   各行（rule, period, cells, settle_time）の目印とルールの範囲を出す
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import satparts as P                     # noqa: E402
from objlib import SYMS, orient, key_of  # noqa: E402

NB = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def clusters(cells, dist=2):
    """距離 dist（チェビシェフ）以内でつながるセルのかたまり（satparts.clusters と同じ結果。KD 木で速く）"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    cells = list(cells)
    if not cells:
        return []
    arr = np.asarray(cells)
    pairs = cKDTree(arr).query_pairs(r=dist, p=np.inf, output_type="ndarray")
    n = len(arr)
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    groups = {}
    for c, k in zip(cells, lab):
        groups.setdefault(k, set()).add(c)
    return list(groups.values())


def ckey(cells):
    """向き・位置によらない形の目印"""
    f = list(cells)
    return min(key_of(orient(f, s)) for s in SYMS)


def center(cells):
    a = np.asarray(cells)
    return tuple(int(v) for v in np.round((a.min(0) + a.max(0)) / 2))


def dist(c, o):
    return max(abs(c[0] - o[0]), abs(c[1] - o[1]), abs(c[2] - o[2]))


def settle(cells, rule, period, settle_time):
    """落ち着かせた盤面（settle_time + 2 周期あと）"""
    S, B = P.parse(rule)
    s = set(map(tuple, cells))
    for _ in range(int(settle_time) + 2 * period):
        s = P.life(s, S, B)
    return s


def ships_of(s, c, rule, far=30, pmax=64, dists=(2, 3, 4, 6, 9, 12, 16)):
    """中心から far マスより遠いセル（出ていった物）を見て、宇宙船 1 隻がひとかたまりになる最小の距離 D と、
    その宇宙船のすべての位相・向きの形（位置をそろえたもの）の集合を返す。
    遠いセルの 9 割以上が進むかたまりに入る D を選ぶ（3,6/5 の周期 20 の宇宙船は D = 9 が要る）"""
    S, B = P.parse(rule)
    farc = [x for x in s if dist(x, c) > far]
    if not farc:
        return 2, set()
    for D in dists:
        nk_seen, moving, covered = {}, set(), 0
        for g in clusters(farc, D):
            nk = key_of(g)
            if nk not in nk_seen:
                m = P.motion(set(g), S, B, pmax=pmax)
                nk_seen[nk] = m if (m and any(m[1])) else None
                if nk_seen[nk]:
                    h = set(g)
                    for _ in range(nk_seen[nk][0]):
                        for o in SYMS:
                            moving.add(key_of(orient(h, o)))
                        h = P.life(h, S, B)
            if nk_seen[nk]:
                covered += len(g)
        if covered >= 0.9 * len(farc):
            return D, moving
    return 2, set()


def signature(cells, rule, period, settle_time=0, small_max=8, s=None):
    """銃の動く部分の目印（dict）。sig が同じなら同じ銃（余分な静物・小さな振動子・位相・向き・位置の違いは除く）。
    s: 落ち着かせた盤面（settle() の結果。なければ作る）"""
    S, B = P.parse(rule)
    c = center(cells)
    if s is None:
        s = settle(cells, rule, period, settle_time)
    D, ships = ships_of(s, c, rule)
    frames = []
    t = s
    for _ in range(period):
        frames.append(t)
        t = P.life(t, S, B)
    allc = sorted(set().union(*frames))
    pos = {x: i for i, x in enumerate(allc)}
    M = np.zeros((len(allc), period), bool)
    for j, f in enumerate(frames):
        M[[pos[x] for x in f], j] = True
    still = M.all(1)
    small = np.zeros(len(allc), bool)
    for q in range(1, small_max + 1):
        if period % q == 0:
            small |= (M == np.roll(M, q, axis=1)).all(1)
    small &= ~still & M.any(1)
    hide = {allc[i] for i in np.nonzero(still | small)[0]}
    per_phase, nmov, cache = [], [], {}
    for f in frames:
        ks, n = [], 0
        for g in clusters(f - hide, D):
            nk = key_of(g)
            if nk in ships:                 # 丸ごとの宇宙船（どこにあっても）
                continue
            if nk not in cache:
                cache[nk] = ckey(g)
            ks.append(cache[nk])
            n += len(g)
        per_phase.append(sorted(ks))
        nmov.append(n)
    blob = json.dumps(sorted(json.dumps(p) for p in per_phase)).encode()
    return {"sig": hashlib.sha1(blob).hexdigest()[:16], "moving_min": min(nmov), "moving_max": max(nmov),
            "still": int(still.sum()), "small": int(small.sum()), "ship_shapes": len(ships), "cluster_dist": D}


def ranges(xs):
    xs = sorted(xs)
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(out)


def rule_range(cells, rule, period, settle_time=0, s=None):
    """1 周期のあいだに実際に使われた隣の数から、同じ動きをするルールの最小と最大（s: 落ち着かせた盤面）"""
    S, B = P.parse(rule)
    if s is None:
        s = settle(cells, rule, period, settle_time)
    s_used, b_used = set(), {0}
    t = s
    for _ in range(period):
        cnt = {}
        for (x, y, z) in t:
            for dx, dy, dz in NB:
                k = (x + dx, y + dy, z + dz)
                cnt[k] = cnt.get(k, 0) + 1
        for k, n in cnt.items():
            (s_used if k in t else b_used).add(n)
        if any(x not in cnt for x in t):
            s_used.add(0)
        t = P.life(t, S, B)
    full = set(range(27))
    return {"rule_min": f"S{ranges(S & s_used)}/B{ranges(B & b_used)}",
            "rule_max": f"S{ranges(S | (full - s_used))}/B{ranges(B | (full - b_used))}",
            "s_used": sorted(s_used), "b_used": sorted(b_used)}


def confirm_job(rec):
    """campaign 用：端のない空間で確かめ（gunconfirm）、銃なら動く部分の目印とルールの範囲も付ける"""
    import gunconfirm
    rec, res = gunconfirm._job(rec)
    if res.get("ok"):
        try:
            s = settle(rec["cells"], rec["rule"], rec["period"], rec.get("settle_time", 0))
            res["sig"] = signature(rec["cells"], rec["rule"], rec["period"], s=s)
            rr = rule_range(rec["cells"], rec["rule"], rec["period"], s=s)
            res["range"] = [rr["rule_min"], rr["rule_max"]]
        except Exception as e:          # 目印が作れなくても、確かめた結果は返す
            res["sig_error"] = repr(e)
    return rec, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("guns", nargs="+")
    a = ap.parse_args()
    for path in a.guns:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("period") or r.get("long") or r.get("wall"):
                continue
            s = settle(r["cells"], r["rule"], r["period"], r.get("settle_time", 0))
            sg = signature(r["cells"], r["rule"], r["period"], s=s)
            rr = rule_range(r["cells"], r["rule"], r["period"], s=s)
            print(f"{r['rule']} 周期 {r['period']}（{len(r['cells'])} セル）: {sg} 範囲 {rr['rule_min']} 〜 {rr['rule_max']}", flush=True)


if __name__ == "__main__":
    main()
