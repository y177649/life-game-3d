"""3D Life の宇宙船を、SAT（OR-Tools CP-SAT）で直接探す。

「周期 p 世代後に、形が d だけずれて元に戻る」「箱の外はずっと空」という条件を式にして、
それを満たす初期配置をソルバーに探させる。

usage: python satship.py RULE P DX DY DZ X Y Z SYM SECONDS [MAXSOL] [WORKERS]
  RULE  : Bays 2006式 "生存/誕生" 例 "4,5/5"
  SYM   : none | mx (x の鏡映) | mx_syz (x の鏡映 + y,z の入れ替え) | myz (y,z の入れ替え)
出力: 1行ごとに JSON（status と、見つかった形の第0世代の座標）
"""
import json
import sys
import time

try:
    from ortools.sat.python import cp_model
except ImportError:   # Windows のスマート アプリ コントロールが pandas を止める PC では、ソルバー本体を直接使う（satcore.py）
    import satcore as cp_model


def parse(rule):
    s, b = rule.split("/")
    S = {int(v) for v in s.split(",") if v}
    B = {int(v) for v in b.split(",") if v}
    return S, B


def build(rule, p, d, box, sym, banned):
    S, B = parse(rule)
    X, Y, Z = box
    m = cp_model.CpModel()
    # 世代 t の変数。箱の中だけ変数、外は 0
    cell = [{} for _ in range(p)]
    for t in range(p):
        for i in range(X):
            for j in range(Y):
                for k in range(Z):
                    cell[t][i, j, k] = m.NewBoolVar(f"c{t}_{i}_{j}_{k}")

    def get(t, i, j, k):
        if t == p:   # 第p世代 = 第0世代を d だけずらしたもの
            i, j, k = i - d[0], j - d[1], k - d[2]
            t = 0
        return cell[t].get((i, j, k))

    table = [(a, n, 1 if ((a and n in S) or (not a and n in B)) else 0) for a in (0, 1) for n in range(27)]
    zero_ok = [(a, n) for a in (0, 1) for n in range(27) if not ((a and n in S) or (not a and n in B))]
    # 調べる範囲: 箱の周り1マスに加え、ずれ d の分も広げる（第p世代 = 第0世代+d は箱からはみ出しうる）
    R = [range(-1 - abs(dd), n + 1 + abs(dd)) for dd, n in zip(d, box)]
    for t in range(p):
        for i in R[0]:
            for j in R[1]:
                for k in R[2]:
                    nb = [get(t, i + a, j + b, k + c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                          if (a, b, c) != (0, 0, 0)]
                    nb = [v for v in nb if v is not None]
                    me = get(t, i, j, k)
                    nxt = get(t + 1, i, j, k)
                    if not nb and me is None:
                        if nxt is not None:
                            m.Add(nxt == 0)
                        continue
                    n = m.NewIntVar(0, len(nb), "")
                    m.Add(n == sum(nb))
                    a = me if me is not None else m.NewConstant(0)
                    if nxt is None:      # 箱の外には生まれてはいけない
                        m.AddAllowedAssignments([a, n], [r for r in zero_ok if r[1] <= len(nb)])
                    else:
                        m.AddAllowedAssignments([a, n, nxt], [r for r in table if r[1] <= len(nb)])
    g0 = cell[0]
    # 平行移動のずれを消す: どこかの世代が各軸の低い面に触れる
    for ax in range(3):
        if sym.startswith("mx") and ax == 0:
            continue
        m.AddBoolOr([v for t in range(p) for key, v in cell[t].items() if key[ax] == 0])  # どこかの世代が低い面に触れる
    if sym.startswith("mx"):   # 鏡映の中心は箱の中心に固定（形が箱の幅いっぱいである必要はない）
        for (i, j, k), v in g0.items():
            m.Add(v == g0[X - 1 - i, j, k])
    if sym in ("mx_syz", "myz"):
        for (i, j, k), v in g0.items():
            if (i, k, j) in g0:
                m.Add(v == g0[i, k, j])
    # 周期が p より短い宇宙船（p の約数 r 世代で d*r/p だけずれて戻るもの）を除く
    for r in range(1, p):
        if p % r or any((dd * r) % p for dd in d):
            continue
        sh = [dd * r // p for dd in d]
        diffs = []
        for (i, j, k), v in cell[r].items():
            w = g0.get((i - sh[0], j - sh[1], k - sh[2]))
            if w is None:
                diffs.append(v)
            else:
                x = m.NewBoolVar(""); m.Add(v != w).OnlyEnforceIf(x); m.Add(v == w).OnlyEnforceIf(x.Not()); diffs.append(x)
        for (i, j, k), w in g0.items():
            if (i + sh[0], j + sh[1], k + sh[2]) not in cell[r]:
                diffs.append(w)
        m.AddBoolOr(diffs)
    # 見つけたものと同じ解（第0世代のセル集合）を禁止
    for pts in banned:
        sel = {tuple(q) for q in pts}
        m.AddBoolOr([v.Not() if key in sel else v for key, v in g0.items()])
    return m, cell


def search(rule, p, d, box, sym, seconds, maxsol=5, workers=8):
    banned = []
    out = []
    t0 = time.time()
    while len(out) < maxsol:
        left = seconds - (time.time() - t0)
        if left <= 1:
            out.append({"status": "TIMEOUT"}); break
        m, cell = build(rule, p, d, box, sym, banned)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = left
        s.parameters.num_workers = workers
        st = s.Solve(m)
        name = s.StatusName(st)
        if name not in ("OPTIMAL", "FEASIBLE"):
            out.append({"status": "UNSAT" if name == "INFEASIBLE" else name}); break
        pts = [list(key) for key, v in cell[0].items() if s.Value(v)]
        banned.append(pts)
        out.append({"status": "SAT", "pts": pts})
    return out, time.time() - t0


if __name__ == "__main__":
    a = sys.argv[1:]
    rule, p, d, box, sym, secs = a[0], int(a[1]), tuple(map(int, a[2:5])), tuple(map(int, a[5:8])), a[8], float(a[9])
    maxsol = int(a[10]) if len(a) > 10 else 5
    workers = int(a[11]) if len(a) > 11 else 8
    res, el = search(rule, p, d, box, sym, secs, maxsol, workers)
    print(json.dumps({"rule": rule, "p": p, "d": d, "box": box, "sym": sym, "secs": round(el, 1), "results": res}))
