"""3,6/5：直角の衝突 1 回で級が 4 ずれる（余りが 1 変わる）ので、1 本の線に 15 の級すべての宇宙船を流せる。
そのとき、銃を並べられる間隔（12 マス以上）の 1・2 本の線だけで、増やす・減らす・こだま が同じ強連結成分でできるかを調べ直す。
usage: python -X utf8 logic36_allres.py DIR [間隔の最小 間隔の上限]"""
import collections
import sys
from multiprocessing import Pool

import logic36_selfecho as S


def full(*xy):
    return tuple((x, y, r) for x, y in xy for r in range(3))


def job(a):
    r = S.job(full(*a)); return a, r


if __name__ == "__main__":
    o = sys.argv[1]; m = int(sys.argv[2]) if len(sys.argv) > 2 else 12; J = [((0, 0),)] + [((0, 0), (x, y)) for x in range(20) for y in range(20) if m <= max(x, y) < (int(sys.argv[3]) if len(sys.argv) > 3 else 20)]; n = collections.Counter()
    with Pool(8, S.init, (o,)) as p:
        for a, r in p.imap_unordered(job, J):
            k = ("増" if r[1] else "", "減" if r[2] else "", "こだま" if r[3] else "", "増とこだま" if r[4] else "", "減とこだま" if r[5] else "", "3 つとも" if set(r[4]) & set(r[5]) else ""); n[k] += 1
            if len(a) == 1 or (r[4] and n[k] <= 5):
                print(a, k, r[3:], flush=True)
    print(len(J), "通り"); [print(v, k) for k, v in n.most_common()]
