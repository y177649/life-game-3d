"""3,6/5：ほかの検査とは別の書き方で確かめる。使うのは numpy だけで、このリポジトリのほかのプログラムは読みこまない（ほかの検査は、どれも同じ 1 つの世代計算 logic36_machine._run に頼っているため）。
計算の方法：生きたセルの隣 26 マスの番号を全部並べて、同じ番号が何回出たかを数える。
usage: python -X utf8 logic36_independent.py                       公開している形（runs/*.rle3）で、宇宙船・銃・+1・-1 を確かめる
       python -X utf8 logic36_independent.py 形.npy 世代 出力.npy    形を進めて書き出す（丸ごとの計算と比べるため）"""
import re
import sys
import time

import numpy as np

B = 1 << 21; OFF = B // 2                                                   # 座標は -2^20 〜 2^20
NBR = np.array([(x * B + y) * B + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], np.int64)


def enc(c):
    c = np.asarray(c, np.int64) + OFF; assert c.min() > 0 and c.max() < B - 1; return np.sort((c[:, 0] * B + c[:, 1]) * B + c[:, 2])


def dec(k):
    return np.stack([k // B // B, k // B % B, k % B], 1) - OFF


def step(k):
    n = (k[:, None] + NBR).ravel(); n.sort(); i = np.flatnonzero(np.r_[True, n[1:] != n[:-1]]); u, c = n[i], np.diff(np.r_[i, len(n)]); j = np.minimum(np.searchsorted(k, u), len(k) - 1); live = k[j] == u
    return u[np.where(live, (c == 3) | (c == 6), c == 5)]                   # 生きたセルが生き残るには隣が 3 か 6 要るので、隣のないセルは u に出ず、死ぬ


def read(path):
    """RLE3：b と o がマス、$ が次の行、/ が次の面"""
    t = open(path, encoding="utf8").read().split("rule=", 1)[1].split("\n", 1)[1]; x = y = z = 0; out = []
    for n, a in re.findall(r"(\d*)([bo$/!])", t):
        n = int(n or 1)
        if a == "!":
            break
        if a == "/":
            x = y = 0; z += n
        elif a == "$":
            x = 0; y += n
        else:
            out += [(x + i, y, z) for i in range(n)] if a == "o" else []; x += n
    return np.array(out)


def run(c, n):
    k = enc(c)
    for _ in range(n):
        k = step(k)
    return dec(k)


def same(a, b):
    return len(a) == len(b) and np.array_equal(enc(a), enc(b))


def blocks(c):
    """2×2×1 の静物だけの場所（ほかのセルから 3 マス以上離れたもの）"""
    s = set(map(tuple, c.tolist())); r = []
    for x, y, z in s:
        if {(x + 1, y, z), (x, y + 1, z), (x + 1, y + 1, z)} <= s and sum((x + i, y + j, z + k) in s for i in range(-3, 5) for j in range(-3, 5) for k in range(-3, 4)) == 4:
            r.append((x, y, z))
    return r


def parts(D="runs"):
    r = {}; s = read(f"{D}/ship_3-6-5_p20_3c4.rle3"); e = run(s, 20); d = e.min(0) - s.min(0); r["宇宙船：20 世代で同じ形、1 つの軸に 15 マス"] = same(e, s + d) and sorted(np.abs(d).tolist()) == [0, 0, 15]
    r["宇宙船：20 世代より前には同じ形にもどらない"] = not any(len(x) == len(s) and same(x - x.min(0), s - s.min(0)) for x in (run(s, i) for i in range(1, 20)))
    g = read(f"{D}/gun_3-6-5_p48_min58.rle3"); a = run(g, 480); b = run(a, 48); A, C = enc(a), enc(b); lo, hi = g.min(0) - 60, g.max(0) + 60; near = lambda c: c[((c >= lo) & (c <= hi)).all(1)]
    r["銃：58 セル、48 世代で芯のまわりが同じ形"] = len(g) == 58 and same(near(a), near(b)); far = [x for x in range(3) if a[:, x].max() - a[:, x].min() > 300]
    f = lambda c, s: c[(c[:, far[0]] - g[:, far[0]].mean()) * s > 200]      # 遠くは、36 マスおきの宇宙船の列だけ
    r["銃：前後に、36 マス（48 世代）おきの宇宙船の列"] = len(far) == 1 and all(len(f(b, s)) > 0 for s in (1, -1)) and all(set(enc(x[np.abs(x[:, far[0]] - x[:, far[0]].mean()) < 40]).tolist()) <= set(enc(b).tolist()) for s in (1, -1) for x in [f(a, s)])
    for nm, f_, w in (("+1", "plus", 15), ("-1", "minus", -15)):
        p = read(f"{D}/logic_3-6-5_counter_{f_}.rle3"); z0 = blocks(p); q = run(p, 1000); z1 = blocks(q)      # z0 には、静物のほかに、宇宙船の一部がたまたま同じ形のものも入る
        r[f"{nm}：静物が z の向きに {w} マス動き、ほかに何も残らない"] = len(q) == 4 and len(z1) == 1 and (z1[0][0], z1[0][1], z1[0][2] - w) in z0
    return r


if __name__ == "__main__":
    if len(sys.argv) > 3:
        k = enc(np.load(sys.argv[1])); t = time.time()
        for i in range(int(sys.argv[2])):
            k = step(k)
        np.save(sys.argv[3], dec(k).astype(np.int32)); print("終わり", len(k), "セル", round(time.time() - t), "秒")
    else:
        r = parts(); [print("★ 合格" if v else "不合格", n) for n, v in r.items()]; sys.exit(0 if all(r.values()) else 1)
