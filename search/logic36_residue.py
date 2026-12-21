"""縦の線の宇宙船の級を、3 の倍数でない数だけずらす方法を探す。
直角の衝突（react_perp.json）で残った静物に、同じ線の次の宇宙船を 1〜3 隻続けて当て、同じ線に出てくる宇宙船の級を調べる。
usage: python -X utf8 logic36_residue.py DIR"""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from logic36 import key, unkey
from logic36_circuit import SH, V
from logic36_react import NB27, TAB, groups, line, sim


def job(r):
    c, ships, still, own = r; out = []; st0 = np.concatenate([np.array(s, np.int64) for s in still])
    for o in own:                                                        # どちらの線の次の宇宙船を当てるか
        d, _, q = o; ax = int(np.argmax(np.abs(d))); d = tuple(d); lat = [i for i in range(3) if i != ax]; q = V(*q)
        if (np.abs(st0[:, lat] - q[lat] - 2).max(1) > 12).all():
            continue
        st = st0
        for n in range(1, 4):
            j = (int(st[:, ax].min()) - int(q[ax]) - 40) // 15; k = sim(np.sort(key(np.concatenate([st, SH[d].at(0) + q + 15 * j * V(*d)]))), 170, NB27, 700)
            if len(k) == 0 or len(k) > 400:
                break
            nx, sh = [], []
            for g in groups(unkey(k)):
                e = TAB.get(__import__("logic36").canon(g))
                if e:
                    sh.append(line(e[0], 170 - e[1], g.min(0) - e[2]))
                elif len(g) <= 60 and np.array_equal(sim(np.sort(key(g)), 1, NB27, 700), np.sort(key(g))):
                    nx.append(g)
                else:
                    nx = None; break
            if nx is None:
                break
            for s in sh:
                same = all(s[2][i] == q[i] for i in lat) and s[0][ax]
                if s[0] == list(d) and same:
                    dc = (s[2][ax] - int(q[ax])) % 15
                    if dc % 3:
                        out.append(["級", dc, n, sum(map(len, nx)), len(sh), ax, c])
                elif not same and [abs(v) for v in s[0]] not in [[abs(v) for v in x[0]] for x in own if all(x[2][i] == s[2][i] for i in range(3) if not x[0][i])]:
                    out.append(["新しい線", s, n, sum(map(len, nx)), len(sh), ax, c])
            if not nx:
                break
            st = np.concatenate(nx)
    return out


if __name__ == "__main__":
    o = sys.argv[1]; t0 = time.time(); seen, J = set(), []
    for r in json.load(open(os.path.join(o, "react_perp.json"))):
        if r[2]:
            k = json.dumps([sorted(map(tuple, sum(r[2], []))), [x[2] for x in r[3]]])
            if k not in seen:
                seen.add(k); J.append(r)
    print("残る静物の種類", len(J), flush=True); res, cnt = [], collections.Counter()
    with Pool(10) as p:
        for a in p.imap_unordered(job, J, 100):
            for x in a:
                cnt[(x[0], x[1] if x[0] == "級" else tuple(x[1][0]), x[2], "静物が残る" if x[3] else "残らない", x[4])] += 1; res.append(x)
    json.dump(res, open(os.path.join(o, "residue.json"), "w")); print(f"{time.time() - t0:.0f} 秒", len(res))
    for k, v in sorted(cnt.items(), key=lambda v: str(v[0]))[:60]:
        print(v, k)
