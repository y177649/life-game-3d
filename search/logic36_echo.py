"""静物の動かし方に、こだま（下向きの宇宙船が返る反応）と、宇宙船が上へ通り抜ける反応も加えて、
1 本、または 9 マス以上離した 2 本の線で、増やす・減らすの両方ができるかを調べる。
usage: python -X utf8 logic36_echo.py DIR"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import logic36_lanes as L
from logic36 import Z
from logic36_circuit import OR, V, orient_off
from logic36_threelane import job


def extended(o):
    M = json.load(open(os.path.join(o, "morph.json"))); sh = [np.array(c, np.int64) for c in M["shapes"]]
    ix = {tuple(sorted(map(tuple, c.tolist()))): k for k, c in enumerate(sh)}; S = {tuple(h) for h in M["hits"]}; n0 = len(S)
    ms = [m for m in OR if tuple(m @ V(*Z)) == Z]; echo = set()
    for c, ships, st, own in json.load(open(os.path.join(o, "react_still.json"))):
        if len(st) != 1 or not ships:
            continue
        a, b, d = sh[c[0]], np.array(st[0], np.int64), V(*c[1:]); up = own[0] in ships; down = any(l[0][2] == -1 for l in ships)
        for m in ms:
            a2, b2, d2 = a @ m.T, b @ m.T, m @ d + orient_off(m, Z); la, lb = a2.min(0), b2.min(0)
            k1, k2 = ix.get(tuple(sorted(map(tuple, (a2 - la).tolist())))), ix.get(tuple(sorted(map(tuple, (b2 - lb).tolist()))))
            if k1 is None or k2 is None:
                continue
            h = (k1, *(int(v) for v in d2 - la), k2, *(int(v) for v in lb - la)); S.add(h); echo.add((*h, int(up), int(down)))
    print("反応", n0, "→", len(S), "こだま・通り抜け", len(echo), flush=True)
    f = os.path.join(o, "morph_echo.json"); json.dump({"shapes": M["shapes"], "hits": [list(h) for h in S]}, open(f, "w")); json.dump(sorted(echo), open(os.path.join(o, "echo.json"), "w")); return f


if __name__ == "__main__":
    o = sys.argv[1]; f = extended(o); out, n = [], collections.Counter()
    J = [((0, 0, 0),)] + [((0, 0, 0), (a, b, r)) for a in range(9, 20) for b in range(0, 20) for r in range(3)]
    with Pool(8, L.init, (f,)) as p:
        for r in p.imap_unordered(job, J):
            n[(r[1] > 0, r[2] > 0, len(r[3]) > 0)] += 1
            if len(r[0]) == 1 or r[3]:
                print("★" if r[3] else "", r, flush=True); out.append(r)
    print("(増やせる, 減らせる, 同じ所で両方)", n); json.dump(out, open(os.path.join(o, "echo_lanes.json"), "w"))
