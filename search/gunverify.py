"""グライダー銃の候補を CPU で確かめる（2次元・3次元どちらでも動く）。

候補を、GPU で使ったより大きな吸収壁の箱の中央に置いて動かし直す。
最後の区間で状態が周期 p でくり返し、しかも1周期ごとに壁に届くセルがあれば「銃」と判定する。
大きな箱で確かめるのは、壁にぶつかって起きた反応（壁が原因のにせ物）を除くため。
"""
import numpy as np
from scipy.ndimage import label


def rule_table(rule, ndim=3):
    """3D は Bays 式 "生存/誕生"（例 "5,7/6"）、2D は "B3/S23" も受け付ける。index = 2*隣の数 + 生死"""
    t = np.zeros(2 * 3 ** ndim, np.int8)
    if rule.upper().startswith("B"):
        b, s = rule.upper().split("/")
        surv, birth = [int(c) for c in s[1:]], [int(c) for c in b[1:]]
    else:
        e, f = rule.split("/")
        surv, birth = [int(v) for v in e.split(",") if v], [int(v) for v in f.split(",") if v]
    for n in birth:
        t[2 * n] = 1
    for n in surv:
        t[2 * n + 1] = 1
    return t


def step(c, tbl):
    """吸収壁つきの1世代。返り値: (次の状態, 壁で消えた数)"""
    nd = c.ndim
    p = np.pad(c, 1)
    s = -c.astype(np.int16)
    for off in np.ndindex(*(3,) * nd):
        s = s + p[tuple(slice(o, o + n) for o, n in zip(off, c.shape))]
    c = tbl[2 * s + c]
    wall = np.zeros(c.shape, bool)
    for ax in range(nd):
        idx = [slice(None)] * nd
        idx[ax] = [0, -1]
        wall[tuple(idx)] = True
    k = int(c[wall].sum())
    c[wall] = 0
    return c, k


def place(cells, shape):
    a = np.array(cells); a = a - a.min(0)
    c = np.zeros(shape, np.int8)
    off = (np.array(shape) - (a.max(0) + 1)) // 2
    c[tuple((a + off).T)] = 1
    return c


def run(c, tbl, T, H):
    """T 世代動かし、最後の H 世代の状態（bytes）と消えた数を返す"""
    states, kills = [], []
    for t in range(T):
        c, k = step(c, tbl)
        if t >= T - H:
            states.append(np.packbits(c).tobytes()); kills.append(k)
        if not c.any():
            return c, [], []
    return c, states, kills


def periodic(states, kills, pmax, window):
    """最後の window 世代が周期 p でくり返すなら (p, 1周期に消える数)"""
    if len(states) < window + pmax:
        return None
    for p in range(1, pmax + 1):
        if all(states[-1 - i] == states[-1 - i - p] for i in range(window)):
            return p, sum(kills[-p:])
    return None


def verify(cells, rule, shape, T=1200, pmax=256, window=256):
    """返り値: None（銃ではない）か dict(period, kill_per_period, final)"""
    nd = len(shape)
    tbl = rule_table(rule, nd)
    c = place(cells, shape)
    c, states, kills = run(c, tbl, T, window + pmax)
    r = periodic(states, kills, pmax, window)
    if not r or r[1] == 0:
        return None
    return {"period": r[0], "kill_per_period": r[1], "final": c}


def settle(c, tbl, tmax, pmax=512):
    """状態がくり返すまで動かす（くり返したらすぐ止める）。
    返り値: (周期, 1周期に壁で消えた数, 最後の状態, 世代) か、tmax までにくり返さなければ None"""
    from collections import deque
    seen, order, kills = {}, deque(), []
    for t in range(1, tmax + 1):
        c, k = step(c, tbl)
        kills.append(k)
        if not c.any():
            return 1, 0, c, t
        key = np.packbits(c).tobytes()
        if key in seen:
            p = t - seen[key]
            return p, sum(kills[-p:]), c, t
        seen[key] = t; order.append(key)
        if len(order) > pmax:
            del seen[order.popleft()]
    return None


def shape_key(c, tbl, p):
    """周期 p の状態の「形」の目印（位置と位相によらない）。同じものに落ち着いた種をまとめるのに使う"""
    keys = []
    for _ in range(p):
        q = np.argwhere(c)
        if len(q):
            q = q - q.min(0)
        keys.append(hash(tuple(map(tuple, q.tolist()))))
        c, _ = step(c, tbl)
    return min(keys)


def verify_fast(cells, rule, shape, tmax=3000, pmax=512):
    """verify と同じ判定を、くり返したらすぐ止めて行う。返り値: None（銃ではない）か dict"""
    tbl = rule_table(rule, len(shape))
    r = settle(place(cells, shape), tbl, tmax, pmax)
    if r is None:
        return {"period": None, "kill_per_period": None, "long": True}
    p, k, c, t = r
    if k == 0:
        return None
    return {"period": p, "kill_per_period": k, "final": c, "settle_time": t}


def wall_attached(c, tbl, p, d=2):
    """周期 p の状態で、1 周期のあいだずっと生きているセル（止まっている部分）が壁から d 以内にあるか。
    あれば「壁までつながった形」：ふくらんで壁に届いた形が、壁で削られながら止まっているだけで、銃ではない
    （銃なら壁に届くのは飛んでくる宇宙船だけなので、壁の近くにずっと生きているセルはない）"""
    inter = c.astype(bool).copy(); x = c
    for _ in range(p - 1):
        x, _ = step(x, tbl)
        inter &= x.astype(bool)
    if not inter.any():
        return False
    q = np.argwhere(inter)
    near = np.minimum(q, np.array(c.shape) - 1 - q).min(1)
    return bool((near <= d).any())


def emitted_objects(final, tbl_rule, min_dist=6):
    """最終状態を塊に分けて、壁の近く（＝外へ向かっているもの）の塊の座標を返す"""
    lab, n = label(final, np.ones((3,) * final.ndim))
    out = []
    for i in range(1, n + 1):
        q = np.argwhere(lab == i)
        near = min(min(q[:, a].min(), final.shape[a] - 1 - q[:, a].max()) for a in range(final.ndim))
        if near <= min_dist:
            out.append(q)
    return out
