"""3,6/5：NOT・NOR・OR・AND の全パターンと、それを組み合わせた足し算（半加算器、0+0・0+1・1+0・1+1）を、本物の銃と宇宙船で動かして動画にする。
表の値は、出口を通る宇宙船の有無を、計算した盤面から読んだもの。ffmpeg が要る。
usage: python -X utf8 logic36_gates_video.py DIR 出力.mp4 [静止画だけの番号,…]"""
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import logic36_adder as AD
import logic36_module2 as M2
from logic36_circuit import DD, GP, Circuit, P, SH, V, Z, after, before
from logic36_video import BG, FONT, H, W, card, draw

IN = {"A": [0, 0, 1, 1], "B": [0, 1, 0, 1]}; T0 = 420
C_ = dict(A=(74, 176, 255), B=(72, 214, 140), 中間=(178, 140, 255), 出力=(255, 150, 60), 銃=(120, 128, 150), 桁=(255, 214, 64), 光=(225, 228, 240))
perp = lambda d: [e for e in DD if np.dot(e, d) == 0]


def gate(nm, seed):
    """(列 {名前: 列}, 銃の列, 入力の列 {名前: A か B}, 出口 (列, 場所), 色の切り替え, 本当の値)。出口はいつも上向き"""
    rng = np.random.default_rng(seed); ch = lambda d: perp(d)[rng.integers(4)]; Q = (Z, T0, V(0, 0, 0)); ln = AD.line3
    kill = lambda vic, k, d: ln(d, before(vic, AD.pick(rng, d, vic[0]), k, d)[1:])
    if nm == "NOT":
        return dict(Q=Q, A=kill(Q, 0, ch(Z))), ["Q"], dict(A="A"), ("Q", 5), {}, lambda a, b: 1 - a
    if nm == "NOR":
        d = ch(Z); return dict(Q=Q, A=kill(Q, -5, d), B=kill(Q, 0, ch(Z))), ["Q"], dict(A="A", B="B"), ("Q", 5), {}, lambda a, b: 1 - (a | b)
    if nm == "OR":
        N = kill(Q, 0, ch(Z)); return dict(Q=Q, N=N, A=kill(N, -13, ch(N[0])), B=kill(N, -7, ch(N[0]))), ["Q", "N"], dict(A="A", B="B"), ("Q", 5), {}, lambda a, b: a | b
    N = kill(Q, 0, ch(Z)); return dict(Q=Q, N=N, B=kill(N, -8, ch(N[0]))), ["N"], dict(Q="A", B="B"), ("Q", 5), {"Q": (0, "出力")}, lambda a, b: a & b


def find(nm):
    """真理値表どおりに動く置き方を探す"""
    for seed in range(3000):
        L, guns, inp, (o, k), sw, f = gate(nm, seed); C = Circuit(AD.LIB)
        if len({tuple(L[x][0]) for x in L}) < len(L):                       # 見やすいように、向きがすべて違うものだけ
            continue
        for g in guns:
            C.gun(L[g])
        for x, v in inp.items():
            C.ships(L[x], [s for s in range(4) if IN[v][s]])
        try:
            c = C.start()
        except AssertionError:
            continue
        T = L[o][1] + P * k + GP * 3; e = M2.run(c, T, 200000)
        if [C.bit(e, L[o], T, s) for s in range(4)] == [f(a, b) for a, b in zip(IN["A"], IN["B"])]:
            return C, c, L, guns, inp, {"答え": (o, k)}, sw
    raise RuntimeError(nm)


def adder():
    L = AD.build(json.load(open("runs/logic_3-6-5_adder.json"))["seed"]); C = Circuit(AD.LIB); g = ["Gb", "H", "Gn"]
    for x in g:
        C.gun(L[x])
    inp = dict(A1="A", A2="A", B1="B", B2="B")
    for x, v in inp.items():
        C.ships(L[x], [s for s in range(4) if IN[v][s]])
    return C, C.start(), L, g, inp, {"桁": ("A1", 16), "和": ("H", 9)}, {"A1": (0, "桁")}


def pos(l, t, s):
    return np.asarray(l[2], float) + np.array([3, 3, 3]) + (t - l[1] - GP * s) * .75 * V(*l[0])


def panel(im, head, rows, got, title):
    d = ImageDraw.Draw(im); f, fb = ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT, 28); w = 58; x0 = W - 50 - w * len(head); y0 = 118; d.rounded_rectangle([x0 - 18, y0 - 18, W - 32, y0 + 54 + 44 * 4], 10, fill=(22, 28, 46), outline=(60, 72, 106))
    for i, (h, c) in enumerate(head):
        d.text((x0 + w * i + w / 2, y0 + 12), h, font=f, fill=c, anchor="mm")
    d.line([x0 - 6, y0 + 34, W - 44, y0 + 34], fill=(60, 72, 106), width=2); n = len(rows[0])
    for r, row in enumerate(rows):
        y = y0 + 60 + 44 * r; o = got.get(r, []); done = len(o) == len(head) - n
        for i, v in enumerate(list(row) + list(o)):
            d.text((x0 + w * i + w / 2, y), str(v), font=fb, fill=head[i][1] if v and done else (225, 230, 245) if done else (120, 130, 158), anchor="mm")
    return im


def scene(cfg, title, sub, head, step, end_sub):
    C, e, L, guns, inp, outs, sw = cfg; ins = list(dict.fromkeys(inp.values())); rows = [tuple(IN[v][s] for v in ins) for s in range(4)]; rows = rows if len(ins) > 1 else [(0,), (1,)]; smap = list(range(4)) if len(ins) > 1 else [0, 2]
    X = []                                                                  # 交点：列どうしが最も近づく場所（出口・分かれ目の計算ではなく、画面の決め方だけに使う）
    nm = list(L)
    for i, a in enumerate(nm):
        for b in nm[i + 1:]:
            A, B = L[a], L[b]; aa, bb = [abs(x) for x in A[0]].index(1), [abs(x) for x in B[0]].index(1)
            if aa != bb and abs(A[2][3 - aa - bb] - B[2][3 - aa - bb]) < 12:
                p = np.array(A[2], float); p[aa] = B[2][aa]; p[bb] = A[2][bb]; X.append((p, a, b, (p[aa] - A[2][aa]) * A[0][aa] / 15, (p[bb] - B[2][bb]) * B[0][bb] / 15))
    pts = np.array([x[0] for x in X] + [pos(L[o], L[o][1] + P * k, 0) for o, k in outs.values()]); c0 = (pts.min(0) + pts.max(0)) / 2; t0 = int(min(L[x][1] + P * min([(ka if a == x else kb) for _, a, b, ka, kb in X if x in (a, b)]) for x in inp)) - 100; assert t0 >= 0; t1 = max(L[o][1] + P * k for o, k in outs.values()) + GP * 3 + 60
    best = None
    for az in np.arange(.25, 6.2, .35):                                     # 交点が画面でいちばん離れて見える角度
        r = np.array([-np.sin(az), np.cos(az), 0]); q = (pts - c0) @ r; u = (pts - c0) @ np.array([-.4 * np.cos(az), -.4 * np.sin(az), .92]); D = np.hypot(q[:, None] - q, u[:, None] - u) + 1e9 * np.eye(len(q)); ln = sorted(abs(np.dot(V(*L[x][0]), r)) for x in L if L[x][0][2] == 0); s = min(D.min() / 40, 1) + (ln[0] if ln else 0)
        best = max(best or (-9, 0), (s, az))
    az = best[1]; r = np.array([-np.sin(az), np.cos(az), 0]); sc = min(6.0, 780 / (np.ptp((pts - c0) @ r) + 105), 520 / (np.ptp(pts[:, 2]) + 85)); c0 = c0 + r * 130 / sc; box = 640 / sc + 40; cores = [(c.min(0) - 6, c.max(0) + 6) for c in C.parts[:len(guns)]]; e = M2.run(e, t0, 200000); T = t0; got, val = {}, {}; frame = None
    name = {o: x for x, (o, _) in outs.items()}
    while T <= t1:
        for x, (o, k) in outs.items():
            for s in range(4):
                if T == L[o][1] + P * k + GP * s:
                    b = C.bit(e, L[o], T, s); assert b >= 0; val[x, s] = b
        for r_, s in enumerate(smap):
            if all((x, s) in val for x in outs):
                got[r_] = [val[x, s] for x in outs]
        if (T - t0) % step == 0:
            c = e[(np.abs(e - c0) < box).all(1)]; col = np.tile(np.array(C_["光"]), (len(c), 1)); key = {tuple(v): i for i, v in enumerate(c.tolist())}
            for lo, hi in cores:
                col[((c >= lo) & (c <= hi)).all(1)] = C_["銃"]
            for x, l in L.items():
                base = C_[inp[x]] if x in inp else C_["中間"] if x not in name else C_["桁" if name[x] == "桁" else "出力"]
                for s in range(-2 if x in inp else 0, 4 if x in inp else 40):
                    cs = SH[l[0]].at(T - l[1] - GP * s) + l[2]; ix = [key.get(tuple(v)) for v in cs.tolist()]
                    if None not in ix:
                        k = (T - l[1] - GP * s) / P; col[ix] = C_[sw[x][1]] if x in sw and k > sw[x][0] else base if x in inp or s < 4 else tuple(int(v * .55 + 20) for v in base)
            lab = []
            for x, l in L.items():
                ks = [(ka if a == x else kb) for _, a, b, ka, kb in X if x in (a, b)]
                for s in range(4):
                    k = (T - l[1] - GP * s) / P; up = np.array([0, 0, 13]) if l[0][2] == 0 else r * 13; p = pos(l, T, s) + up
                    if np.abs(p - c0).max() > box:
                        continue
                    if x in inp and k < (min(ks) if x in sw else max(ks)) - .3:
                        v = IN[inp[x]][s]; lab.append((p, str(v), C_[inp[x]] if v else (130, 140, 168)))
                    if x in name and (name[x], s) in val and k >= outs[name[x]][1]:
                        v = val[name[x], s]; lab.append((p, str(v), C_["桁" if name[x] == "桁" else "出力"] if v else (170, 178, 200)))
            g = [(pos(l, l[1] - 4000, 0), pos(l, l[1] + 4000, 0), (30, 37, 58)) for l in L.values()]
            frame = panel(draw(c, [tuple(int(z) for z in v) for v in col], (c0, az, .40, sc), title, sub, [], g, lab), head, rows, got, title); yield frame
        e = M2.run(e, 1, 200000); T += 1
    fin = draw(c, [tuple(int(z) for z in v) for v in col], (c0, az, .40, sc), title, end_sub, [], g, lab); fin = panel(fin, head, rows, got, title)
    for _ in range(50):
        yield fin


def scenes():
    a, b, q = ("A", C_["A"]), ("B", C_["B"]), C_["出力"]
    yield lambda: scene(find("NOT"), "NOT（反対にする）", "A の宇宙船が来ると、銃が撃った宇宙船が消える", [a, ("答え", q)], 1, "A が 0 なら 1、A が 1 なら 0")
    yield lambda: scene(find("NOR"), "NOR（どちらも 0 なら 1）", "A か B のどちらかが来ると、銃が撃った宇宙船が消える", [a, b, ("答え", q)], 1, "両方 0 のときだけ 1。これだけで、どんな論理演算も作れる")
    yield lambda: scene(find("OR"), "OR（どちらかが 1 なら 1）", "紫は NOR の答え。それをもう一度反対にする", [a, b, ("答え", q)], 1, "A か B の少なくとも片方が 1 なら 1")
    yield lambda: scene(find("AND"), "AND（両方 1 なら 1）", "紫は B の反対。B が 0 のときに A を消すので、両方 1 のときだけ残る", [a, b, ("答え", q)], 1, "両方 1 のときだけ 1")
    yield lambda: scene(adder(), "組み合わせて足し算をする", "黄色は上の桁（A AND B）、オレンジは下の桁（片方だけ 1）", [a, b, ("上桁", C_["桁"]), ("下桁", q)], 2, "0+0=00　0+1=01　1+0=01　1+1=10（2 進数の 10 は、2 のこと）")


if __name__ == "__main__":
    o, out = sys.argv[1:3]; AD.init(o); only = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    if not only:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE); put = lambda im, k=1: [ff.stdin.write(im.tobytes()) for _ in range(k)]
        put(card("宇宙船で論理演算をして、足し算をする", "3次元ライフゲーム 3,6/5。宇宙船が来れば 1、来なければ 0\n銃も宇宙船も衝突も、本物の規則で 1 世代ずつ計算しています"), 90)
    i = 0
    for sc in scenes():
        for fr in sc():
            if only is None:
                put(fr)
            elif i in only:
                fr.save(out.replace(".mp4", f"_{i}.png"))
            i += 1
        print("コマ", i, flush=True)
    if not only:
        put(card("4 種類の論理演算と、足し算ができた", "この足し算の回路は、本物の銃 3 台だけで動いています。A と B の宇宙船は、画面の外から入れています"), 100); ff.stdin.close(); ff.wait()
