"""3,6/5：10 マス間隔の線を 3〜5 本使い、どの線も級の余りを変えずに（+3・+9・+12 だけで）+1・−1 ができるかを調べる。
usage: python -X utf8 logic36_multilane.py DIR"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import logic36_lanes as L

if __name__ == "__main__":
    o = sys.argv[1]; J = []
    for n in (3, 4, 5):
        for r in itertools.product(range(3), repeat=n - 1):
            J.append(((0, 0, 0),) + tuple((0, 10 * (i + 1), x) for i, x in enumerate(r)))
    for a, b, c in itertools.product(range(3), repeat=3):
        J.append(((0, 0, 0), (0, 10, a), (10, 0, b), (10, 10, c)))
    R = []; n = {}
    with Pool(int(os.environ.get("NP", 6)), L.init, (os.path.join(o, "morph.json"),)) as p:
        for l, r in p.imap_unordered(L.job, J):
            k = (len(l), l[2][0], "".join(sorted(r))); n[k] = n.get(k, 0) + 1; R.append([l, r])
            if "+" in r and "-" in r and n[k] <= 5:
                print(l, r, flush=True)
    print(n); json.dump(R, open(os.path.join(o, "multilane.json"), "w"))
