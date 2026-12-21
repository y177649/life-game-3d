"""縦の線を逆向きに折り返す反応で、級がどれだけ変わるかを集計する。f = 出る級 - 入る級。
上下の鏡で下→上の折り返しは -f になるので、2 回折り返すと f1 - f2 だけずれる。
usage: python -X utf8 logic36_bounce.py DIR"""
import collections
import json
import os
import sys

o = sys.argv[1]; C = collections.defaultdict(collections.Counter); ex = {}
for kind in ("perp", "still", "head"):
    for r in json.load(open(os.path.join(o, f"react_{kind}.json"))):
        own = r[3]
        for w in own:
            ax = [abs(v) for v in w[0]].index(1); s = w[0][ax]; lat = [i for i in range(3) if i != ax]
            for l in r[1]:
                if l[0][ax] == -s and all(l[2][i] == w[2][i] for i in lat) and l not in own:
                    f = s * (l[2][ax] - w[2][ax]) % 15
                    k = ("残る静物 %d" % len(r[2]), "出る宇宙船 %d" % len(r[1]), "入った線は" + ("残る" if any(m[0] == w[0] and all(m[2][i] == w[2][i] for i in lat) for m in r[1]) else "消える"))
                    C[kind, ax, s][f] += 1; ex.setdefault((kind, ax, s, f), {}).setdefault(str(k), r)
for k, v in C.items():
    print(k, sorted(v.items()))
for k, v in ex.items():
    print(k, list(v))
json.dump([[list(k), v] for k, v in ex.items()], open(os.path.join(o, "bounce.json"), "w"))
