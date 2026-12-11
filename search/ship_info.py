"""宇宙船を調べて、Golly 3D.lua 用の RLE3 を書き出す。

usage:
  python ship_info.py ../ships/ships.json            # すべての船の情報を表示
  python ship_info.py ../ships/ships.json --rle3 DIR # DIR に <id>.rle3 を書き出す

調べること: 周期と移動（実際に動かして確かめる）、世代ごとのセル数、各位相の対称性、
鏡映型か（途中の位相が最初の形の鏡像か）、動くルールの範囲（最小ルールと最大ルール）。
"""
import itertools
import json
import os
import re
import sys

import numpy as np

import gsearch2 as g

M = 64
SYMS = [(perm, sg) for perm in itertools.permutations(range(3)) for sg in itertools.product((1, -1), repeat=3)]


def step_with_counts(c, T):
    s = sum(np.roll(np.roll(np.roll(c, i, 0), j, 1), k, 2)
            for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)) - c
    return T[2 * s + c], s


def norm(cells):
    a = np.array(sorted(cells)); a = a - a.min(0)
    return frozenset(map(tuple, a.tolist()))


def transform(shape, perm, sg):
    return norm({tuple(sg[i] * p[perm[i]] for i in range(3)) for p in shape})


def name_of(perm, sg):
    if perm == (0, 1, 2):
        flips = [a for a, s in zip("xyz", sg) if s < 0]
        if len(flips) == 1:
            return f"mirror ⊥{flips[0]}"
        if len(flips) == 2:
            return "180° rotation about " + [a for a, s in zip("xyz", sg) if s > 0][0]
        return "point inversion"
    return f"axes {''.join('xyz'[i] for i in perm)} signs {sg}"


def ranges(v):
    v = sorted(v); out = []; i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[j] + 1:
            j += 1
        out.append(str(v[i]) if j == i else (f"{v[i]},{v[i + 1]}" if j == i + 1 else f"{v[i]}-{v[j]}"))
        i = j + 1
    return ",".join(out)


def info(ship):
    rule, cells = ship["rule"], ship["cells"]
    T = np.array(g.parse(rule), np.int8)
    p, disp = g.test_glider(np.array(cells), list(T))
    c = np.zeros((M,) * 3, np.int8); c[tuple((np.array(cells) + 20).T)] = 1
    pops, shapes, phase_syms = [], [], []
    b_on, b_off, s_on, s_off = set(), set(), set(), set()
    for _ in range(p):
        q = np.argwhere(c)
        pops.append(len(q)); shape = norm(map(tuple, q.tolist())); shapes.append(shape)
        phase_syms.append([name_of(pe, sg) for pe, sg in SYMS
                           if (pe, sg) != ((0, 1, 2), (1, 1, 1)) and transform(shape, pe, sg) == shape])
        n, s = step_with_counts(c, T)
        lo = np.maximum(q.min(0) - 2, 0); hi = q.max(0) + 3
        sl = tuple(slice(lo[i], hi[i]) for i in range(3))
        for a, cnt, o in zip(c[sl].ravel(), s[sl].ravel(), n[sl].ravel()):
            (s_on if o else s_off).add(int(cnt)) if a else (b_on if o else b_off).add(int(cnt))
        c = n
    glide = None
    for t in range(1, p):
        for pe, sg in SYMS:
            if (pe, sg) != ((0, 1, 2), (1, 1, 1)) and transform(shapes[0], pe, sg) == shapes[t]:
                glide = (t, name_of(pe, sg)); break
        if glide:
            break
    every = set.intersection(*map(set, phase_syms)) if phase_syms else set()
    return {
        "period": p, "disp": list(disp), "pops": pops,
        "symmetry_all_phases": sorted(every), "glide": glide,
        "rule_min": f"S{ranges(s_on)}/B{ranges(b_on)}",
        "rule_max": f"S{ranges(set(range(27)) - s_off)}/B{ranges(set(range(27)) - b_off)}",
    }


def rle3(cells, rule, size=32):
    """Golly 3D.lua の RLE3。生 = o、死 = b、行の終わり = $、面（z）の終わり = /、最後 = !"""
    a = np.array(cells); a = a - a.min(0); X, Y, Z = (a.max(0) + 1).tolist()
    S = set(map(tuple, a.tolist()))

    def runs(s, chars):
        return re.sub(f"([{chars}])\\1*", lambda m: (str(len(m.group())) if len(m.group()) > 1 else "") + m.group()[0], s)

    planes = []
    for z in range(Z):
        rows = ["".join("o" if (x, y, z) in S else "b" for x in range(X)).rstrip("b") for y in range(Y)]
        planes.append(runs("$".join(rows).rstrip("$"), "$"))
    body = runs("/".join(planes), "/")
    body = re.sub(r"(o+|b+)", lambda m: (str(len(m.group())) if len(m.group()) > 1 else "") + m.group()[0], body)
    pos = (size - max(X, Y, Z)) // 2
    return f"3D version=1 size={size} pos={pos},{pos},{pos}\nx={X} y={Y} z={Z} rule=3D{rule}\n{body}!\n"


def parse_rle3(text):
    """rle3() の逆。書き出しの確認用"""
    body = "".join(l for l in text.splitlines()[2:])
    S = set(); x = y = z = 0
    for n, ch in re.findall(r"(\d*)([ob$/!])", body):
        n = int(n or 1)
        if ch == "o":
            S.update((x + i, y, z) for i in range(n)); x += n
        elif ch == "b":
            x += n
        elif ch == "$":
            y += n; x = 0
        elif ch == "/":
            z += n; y = x = 0
    return S


if __name__ == "__main__":
    ships = json.load(open(sys.argv[1], encoding="utf-8"))
    outdir = sys.argv[sys.argv.index("--rle3") + 1] if "--rle3" in sys.argv else None
    for sh in ships:
        r = info(sh)
        ok = (r["period"], r["disp"]) == (sh["period"], sh["disp"])
        print(f"== {sh['id']}  3D{sh['rule']}  period {r['period']}  disp {r['disp']}  {'OK' if ok else '!! 記録と違う'}")
        print(f"   pops {r['pops']}")
        print(f"   symmetry (all phases) {r['symmetry_all_phases']}  glide {r['glide']}")
        print(f"   rule range: min {r['rule_min']}  max {r['rule_max']}")
        if outdir:
            text = rle3(sh["cells"], sh["rule"])
            a = np.array(sh["cells"]); a = a - a.min(0)
            assert parse_rle3(text) == set(map(tuple, a.tolist()))
            open(os.path.join(outdir, sh["id"] + ".rle3"), "w", encoding="utf-8").write(text)
