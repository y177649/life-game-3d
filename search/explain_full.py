"""解説動画の完全版（万能計算機まで）で足す 4 章の絵。explain_video.py が EXPLAIN=full のときに読みこむ。台本は explain_script.py の EXTRA。
usage: python -X utf8 explain_full.py runs/logic36_parts DIR 機械の名前（double・copy・mul・u22）     機械の線と、回路の計算（どの列の宇宙船が、静かなときと変わったか）を DIR/machine_名前.pkl に書く
**セルの計算ではない**：線の光り方と数は、論理の計算（logic36_logic.py の simulate）から求める。2 倍と写す機械は、同じ数の動き方を別に全部のセルの計算でも確かめてある（runs/ の記録）。U22 はセルから動かしていない。"""
import pickle
import sys
import time

import numpy as np

M = {}
SPEC = {"double": ([1, 0], 7), "copy": ([1, 0, 0], 7), "mul": ([1, 2, 0, 0], 23), "u22": ([0, 1, 0, 0, 0, 0, 0, 0], 80)}      # はじめの数と、動かすコマの数


def data(o, out, only):
    import logic36_r110 as R
    from logic36_circuit import V
    from logic36_layout_proof import check, settle
    from logic36_logic import read_layout, simulate
    R.init(o); res = {}; t0 = time.time()
    for nm, (n0, F) in [(only, SPEC[only])]:
        D = settle(read_layout(f"runs/logic_3-6-5_{nm}_layout.json.gz")); L = D["L"]; bad, st, G = check(o, D); assert not bad; ev = {n: [] for n in L}; N = D["N"]
        for a, ka, b, kb, m in D["kill"]:
            ev[a].append(ka); ev[b].append(kb)
        print(nm, "検査", round(time.time() - t0), "秒", flush=True); ix, S, al = simulate(D, n0, F, 1 << 60); f = S // N; quiet = al[:, f == -2]; lit = np.array([(al[:, f == k] != quiet).any(1) for k in range(F)])
        end, log = simulate(D, n0, F)                                    # 数は、コマの終わりの値（同じコマの記録のうち、最後のもの）
        last = {}; [last.__setitem__(x[0], x[3]) for x in log]; cnt = [last.get(k, n0) for k in range(F)]; ins = [next((j for j in range(len(D["prog"])) if not al[ix[f"U{j}"], f == k].any()), None) for k in range(F)]
        print(nm, "回路", round(time.time() - t0), "秒", flush=True); seg = [(n, np.array(l[2]) + 15 * G[n] * V(*l[0]), np.array(l[2]) + 15 * max(ev[n]) * V(*l[0])) for n, l in L.items() if n in G and n != "START" and ev[n]]
        kind = [0 if n[0] in "rg" else 2 if n.split(".")[-1].isdigit() and n[0] in "TAWIJ" else 1 for n, _, _ in seg]
        res[nm] = dict(p=np.array([[a, b] for _, a, b in seg], float), kind=np.array(kind), lit=lit[:, [ix[n] for n, _, _ in seg]], cnt=cnt, ins=ins, base=np.array([D["base"][r][0] for r in sorted(D["base"])], float), prog=D["prog"], end=list(map(int, end)), st=st)
        print(nm, st, "終わり", end, "光る列", res[nm]["lit"].sum(1)[:10], "命令", ins[:14], "数", cnt[:8], flush=True)
    pickle.dump(res, open(f"{out}/machine_{only}.pkl", "wb"))


def load(o):
    for nm in SPEC:
        M.update(pickle.load(open(f"{o}/machine_{nm}.pkl", "rb")))
        m = M[nm]; n, j, w = list(SPEC[nm][0]), 0, []                       # いまの命令は、命令表から求める（引けたときは 2 コマ）。回路の ±1 の列が命令表と同じことは logic36_u22_logic.py などで確かめた
        while j != "H" and len(w) < len(m["cnt"]):
            q = m["prog"][j]; k = q[0] == "dec" and n[q[1]] > 0; w += [j] * (2 if k else 1); n[q[1]] += 1 if q[0] == "inc" else -k; j = q[3] if k else q[2]
        assert all(y in (None, x) for x, y in zip(w, m["ins"])), nm; m["ins"] = (w + [None] * len(m["cnt"]))[:len(m["cnt"])]


NOTE = (176, 188, 214); COL = np.array([(104, 116, 150), (74, 176, 255), (255, 150, 60)], float); NAME = "ABCDEFGH"


def view(c, nm, k, az, t, box=(30, 20, 860, 550), hot=True):
    """機械 nm の、コマ k の絵。変わっている列を明るくし、その上に、飛んでいく宇宙船の点を描く"""
    from explain_video import DARK, SS
    m = M[nm]; c0 = m["base"].mean(0); ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(.42), np.sin(.42); r, u = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]); q = np.stack([(m["p"] - c0) @ r, -(m["p"] - c0) @ u], -1)
    if "sc" not in m:                                                       # 大きさは、どの向きでもはみ出さないように 1 回だけ決める
        x = np.abs(m["p"] - c0); m["sc"] = 1 / np.quantile(np.hypot(np.hypot(x[..., 0], x[..., 1]), x[..., 2]), .985)
    w = min(box[2] - box[0], box[3] - box[1]) / 2 * 1.12; mid = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]); q = q * m["sc"] * w + mid; k = min(max(k, 0), len(m["lit"]) - 1); lit = m["lit"][k] if hot else np.zeros(len(q), bool)
    for i in np.argsort(lit, kind="stable"):
        a, b = q[i]; z = COL[m["kind"][i]]; c.l([tuple(a), tuple(b)], tuple(int(v) for v in (z if lit[i] else z * .55 + np.array(DARK) * .45)), 1.6 if lit[i] else .9)
    for i in np.flatnonzero(lit):
        a, b = q[i]; d = np.hypot(*(b - a)); s = np.arange((t * 40) % 24, d, 24)
        for e in s[:60]:
            x, y = a + (b - a) * e / max(d, 1e-9); c.d.ellipse([(x - 1.9) * SS, (y - 1.9) * SS, (x + 1.9) * SS, (y + 1.9) * SS], fill=(255, 246, 205))
    h = np.stack([(m["base"] - c0) @ r, -(m["base"] - c0) @ u], -1) * m["sc"] * w + mid
    for x, y in h:
        c.o(x, y, 7, None, (250, 200, 40), 2.5)


def prog_(c, rows, on, x=900, y=60, size=26):
    from explain_video import INK, YEL
    for i, w in enumerate(rows):
        c.r(x, y + i * 58, 1245, y + 50 + i * 58, YEL if i == on else (36, 44, 70), None, rad=10); c.t(x + 16, y + 25 + i * 58, f"{i + 1}　{w}", size, INK if i == on else (170, 180, 208), "lm")


def nums(c, v, y, x=900, w=345):
    from explain_video import YEL
    for i, n in enumerate(v):
        p = x + w * (i + .5) / len(v); c.t(p, y, NAME[i], 30); c.t(p, y + 62, str(n), 68, YEL)


def run_(c, nm, a, u, t, rows, name):
    from explain_video import GREEN
    m = M[nm]; K = next(i for i, x in enumerate(m["cnt"]) if x == m["end"] and all(y == x for y in m["cnt"][i:])) + 2; g = u if a else 0; f = int(np.clip((g - .28) / .62, 0, .999) * K) if nm == "double" else int(np.clip((g - .18) / .6, 0, .999) * K); go = g > (.28 if nm == "double" else .18); stop = go and f >= K - 1 or g > .9
    view(c, nm, f, .5 + t * .02 + g * .5, t, hot=go and not stop); c.t(40, 30, name, 30, None, "lm"); prog_(c, rows, None if stop or not go else m["ins"][f]); nums(c, m["end"] if stop else M[nm]["cnt"][max(f - 1, 0)] if go else m["cnt"][0], 300)
    if stop:
        c.r(960, 420, 1190, 480, GREEN, None, rad=10); c.t(1075, 450, "止まった", 32, (255, 255, 255))
    c.t(170, 566, "列の光り方は、回路の計算から描いたもの。数の動きは、全部のマスの計算でも確かめた", 18, NOTE, "lm")


def double(c, a, u, t):
    run_(c, "double", a, u, t, ["Aから1（0なら終わり）", "Bに1を足す", "Bに1を足す → 1へ"], "2倍にする機械")


def copy(c, a, u, t):
    run_(c, "copy", a, u, t, ["Aから1（0なら終わり）", "Bに1を足す", "Cに1を足す → 1へ"], "写す機械")


def mul(c, a, u, t):
    from explain_video import GREEN, INK, YEL
    m = M["mul"]; K = next(i for i in range(len(m["cnt"])) if all(y == m["end"] for y in m["cnt"][i:])) + 2; f = int(np.clip((u - .25) / .6, 0, .999) * K); go = u > .25; stop = go and f >= K - 1
    view(c, "mul", f, .5 + t * .02 + u * .5, t, hot=go and not stop); c.t(40, 30, "掛け算の機械　1 × 2", 30, None, "lm")
    for i, w in enumerate(["Aから1（0なら終わり）", "Bから1（0なら 5へ）", "Cに1を足す", "Dに1を足す → 2へ", "Dから1（0なら 1へ）", "Bに1を足す → 5へ"]):
        y = 50 + i * 46; on = go and not stop and i == m["ins"][f]; c.r(900, y, 1245, y + 40, YEL if on else (36, 44, 70), None, rad=9); c.t(914, y + 20, f"{i + 1}　{w}", 22, INK if on else (170, 180, 208), "lm")
    nums(c, m["end"] if stop else m["cnt"][max(f - 1, 0)] if go else m["cnt"][0], 352); c.t(1072, 473, "Cが 答え", 22, NOTE)
    if stop:
        c.r(960, 494, 1190, 546, GREEN, None, rad=10); c.t(1075, 520, "止まった", 32, (255, 255, 255))
    c.t(170, 566, "列の光り方は、回路の計算から描いたもの。数の動きは、全部のマスの計算でも確かめた", 18, NOTE, "lm")


def table_(c, rows, on=None, y=110, ttl=None):
    from explain_video import F2, INK, LINE, YEL
    ttl and c.t(640, 52, ttl, 42, f=F2)
    for i, (w, z) in enumerate(rows):
        p = y + i * 112; c.r(150, p, 1130, p + 96, YEL if i == on else (255, 255, 255), INK if i == on else LINE, 4); c.t(205, p + 48, str(i + 1), 44); c.t(510, p + 48, w, 36); c.t(925, p + 48, z, 32, (110, 116, 130))


def any_(c, a, u, t):
    from explain_video import BLUE, F2, GRAY, GREEN, LINE, ORG, PINK
    k = a[0]
    if k == 0:
        c.t(640, 90, "見たのは「足し算」だけ", 48, f=F2); c.r(360, 190, 920, 420, (255, 255, 255), BLUE, 6); c.t(640, 270, "1 + 1 の機械", 60, BLUE, f=F2); c.t(640, 360, "足し算専用に、小さくまとめた配線", 32)
    elif k == 1:
        c.t(640, 80, "ほかの計算は、また1から作る？", 46, f=F2)
        for i, (w, z) in enumerate([("足し算", GREEN), ("2倍", ORG), ("写す", PINK)]):
            x = 160 + i * 330; c.r(x, 190, x + 300, 400, (255, 255, 255), z, 6); c.t(x + 150, 262, w, 50, z); c.t(x + 150, 345, "機械？", 38, GRAY)
    else:
        for i, (w, z) in enumerate([("手順の表", ORG), ("配線を決める\nプログラム", BLUE), ("機械！", GREEN)]):
            x = 90 + i * 385
            if u > i * .3 or i == 0:
                c.r(x, 200, x + 310, 390, (255, 255, 255), z, 6); c.t(x + 155, 295, w, 42, z)
            if i < 2 and u > i * .3 + .15:
                c.arrow(x + 318, 295, x + 378, 295, GRAY, 9)
        c.t(640, 90, "表をわたすと、配線は自動で決まる", 46, f=F2); u > .7 and c.t(640, 480, "使う部品は、いつも同じ", 38, ORG)


def table(c, a, u, t):
    from explain_video import BLUE, F2, GREEN, LINE, ORG
    if a[0] == 0:
        c.t(640, 70, "表に書けるのは、この2種類だけ", 46, f=F2)
        for i, (w, s, z) in enumerate([("1を足す", "次は 何番へ進む", GREEN), ("0か調べて、\n0でなければ 1を引く", "0なら 何番へ、\n引いたら 何番へ", BLUE)]):
            x = 110 + i * 540; c.r(x, 150, x + 500, 440, (255, 255, 255), z, 6); c.t(x + 250, 240, w, 44, z); c.t(x + 250, 370, s, 32)
    else:
        table_(c, [("Aから1を引く", "0なら終わり、次は2へ"), ("Bに1を足す", "1へもどる")], int(u * 4) % 2, 150, "足し算の手順の表"); c.arrow(100, 310, 100, 198, ORG, 8); c.l([(150, 310), (100, 310)], ORG, 8); c.l([(100, 198), (140, 198)], ORG, 8); c.t(640, 440, "「次は何番へ」で、くり返しが作れる", 38, ORG)


def table2(c, a, u, t):
    from explain_video import F2, GREEN, ORG, candy_
    table_(c, [("Aから1を引く", "0なら終わり、次は2へ"), ("Bに1を足す", "次は3へ"), ("Bに1を足す", "1へもどる")], int(u * 3) % 3 if a[0] == 0 else None, 100, "2倍の手順の表")
    if a[0]:
        candy_(c, 330, 505); c.arrow(440, 505, 560, 505, (138, 144, 156), 9); candy_(c, 660, 505); candy_(c, 780, 505); c.t(1000, 505, "1個が 2個に！", 40, ORG)


def univ(c, a, u, t):
    from explain_video import BLUE, F2, GRAY, GREEN, LINE, ORG, PINK
    k = a[0]
    if k == 0:
        c.t(640, 90, "計算ごとに、ちがう機械？", 48, f=F2)
        for i, (w, z) in enumerate([("電卓", BLUE), ("ゲーム機", PINK)]):
            x = 230 + i * 440; c.r(x, 180, x + 380, 430, (255, 255, 255), z, 6); c.t(x + 190, 305, w, 60, z)
    elif k == 1:
        c.r(500, 70, 780, 540, (52, 58, 72), None, rad=34); c.r(520, 105, 760, 505, (255, 255, 255), None, rad=8); c.t(640, 60 - 25, "機械は 1つ", 40, f=F2)
        for i, (w, z) in enumerate([("電卓", BLUE), ("ゲーム", PINK), ("地図", GREEN), ("音楽", ORG)]):
            x, y = 540 + i % 2 * 105, 140 + i // 2 * 130; c.r(x, y, x + 92, y + 92, z, None, rad=18); c.t(x + 46, y + 46, w, 24, (255, 255, 255))
        c.t(270, 300, "アプリを\n入れかえるだけ", 38, ORG); c.t(1010, 300, "電卓にも\nゲーム機にもなる", 38, BLUE)
    else:
        c.t(640, 60, "手順の表を、数に直して入れる", 46, f=F2); c.r(70, 180, 390, 400, (255, 255, 255), ORG, 6); c.t(230, 290, "手順の表", 48, ORG); c.arrow(400, 290, 480, 290, GRAY, 9)
        if u > .25:
            c.r(490, 210, 760, 370, (255, 255, 255), PINK, 6); c.t(625, 290, "1つの\n大きな数", 34, PINK)
        if u > .5:
            c.arrow(770, 290, 850, 290, GRAY, 9); c.r(860, 180, 1210, 400, (255, 255, 255), GREEN, 6); c.t(1035, 262, "万能計算機", 48, GREEN); c.t(1035, 340, "数を読んで動く", 32); c.t(640, 480, "数を入れかえると、ちがう計算をする", 38, GREEN)


def u22(c, a, u, t):
    m = M["u22"]; f = int(u * 60); view(c, "u22", f, .4 + u * 1.3, t, hot=u > .06); c.t(40, 30, "万能計算機 U22", 32, None, "lm"); p = m["prog"]; on = m["ins"][f] if u > .06 else None; c.t(1072, 42, "手順の表（22行）", 24, NOTE)
    for i, q in enumerate(p):
        x, y = 910 + i // 11 * 170, 66 + i % 11 * 27; c.r(x, y, x + 160, y + 23, (250, 200, 40) if i == on else (36, 44, 70), None, rad=5); c.t(x + 8, y + 12, f"{i + 1}　{NAME[q[1]]} {'＋1' if q[0] == 'inc' else '0？ −1'}", 15, (52, 58, 72) if i == on else (170, 180, 208), "lm")
    for i, n in enumerate(m["cnt"][f - 1] if f and u > .06 else m["cnt"][0]):
        x, y = 945 + i % 4 * 85, 395 + i // 4 * 72; c.t(x, y, NAME[i], 22); c.t(x + 34, y, str(n), 40, (250, 200, 40))
    c.t(40, 68, "宇宙船の行列 1,620本", 22, NOTE, "lm"); c.t(170, 566, "回路の計算（どこに宇宙船がいるはずか）から描いた絵。マスの計算でも、数は同じに動いた", 20, (255, 208, 80), "lm")


def honest(c, a, u, t):
    from explain_video import BLUE, F2, GRAY, GREEN, LINE, ORG
    k = a[0]
    if k == 0:
        c.t(640, 70, "はじめに置くマスの数", 46, f=F2)
        for i, (w, n, v, z) in enumerate([("足し算の機械", "約179万", 179, GREEN), ("2倍の機械", "約1千万", 1028, BLUE), ("万能計算機", "約4億6千万", 46082, ORG)]):
            y = 150 + i * 115; c.t(300, y + 35, w, 34, m="rm"); L = max(3, 620 * v / 46082 * (ease_(u * 2) if i == 2 else 1)); c.r(330, y, 330 + L, y + 70, z, None, rad=3); c.t(350 + L if i < 2 else 640, y + 35, n, 34, z if i < 2 else (255, 255, 255), "lm" if i < 2 else "mm")
        c.t(640, 520, "万能計算機も、止まるところまで計算した", 38, ORG)
    elif k == 1:
        c.t(640, 60, "4億6千万マスの計算のしかた", 44, f=F2)
        for i, (w, s, z, y) in enumerate([("飛ぶだけの宇宙船", "形と場所だけを\n覚えておく", BLUE, "動きは決まっている"), ("変化のある所", "ルールどおりに\nマスを計算する", GREEN, "近似はしない")]):
            x = 150 + i * 520; c.r(x, 130, x + 460, 430, (255, 255, 255), z, 6); c.t(x + 230, 190, w, 46, z); c.t(x + 230, 290, s, 34); c.t(x + 230, 385, y, 36, z)
    elif k == 2:
        c.t(640, 60, "正しいと考える理由", 46, f=F2)
        for i, w in enumerate(["部品は、すべての場合を調べた", "部品どうしは、十分に離れている", "動かした機械は、予想どおりに動いた"]):
            y = 125 + i * 130; c.r(200, y, 1080, y + 108, (255, 255, 255), GREEN, 5)
            if u > i * .33:
                c.o(265, y + 54, 26, GREEN); c.t(265, y + 54, "○", 34, (255, 255, 255))
            c.t(670, y + 54, w, 38)
    elif k == 4:                                                            # 数字は runs/logic_3-6-5_u22_run_1_0.json
        c.t(640, 60, "万能計算機の結果", 46, f=F2)
        for i, (w, n) in enumerate([("止まるまで", "約2億8千万世代"), ("お皿の数の変化", "41回 すべて予想どおり"), ("くらべた宇宙船", "のべ 約185万隻、ちがい 0")]):
            y = 125 + i * 130; c.r(170, y, 1110, y + 108, (255, 255, 255), GREEN, 5)
            if u > i * .25:
                c.t(420, y + 54, w, 36, GRAY); c.t(800, y + 54, n, 38, GREEN)
    elif k == 5:
        c.t(640, 60, "正直に言うと", 46, f=F2)
        for i, (w, z) in enumerate([("入れたのは、小さな数だけ", ORG), ("答えに意味はない（動くことの確認）", ORG), ("どんな数でも正しいかは、証明の仕事", BLUE)]):
            y = 125 + i * 130; c.r(170, y, 1110, y + 108, (255, 255, 255), z, 5)
            if u > i * .3:
                c.t(640, y + 54, w, 40, z)
    else:
        c.t(640, 70, "残っているのは", 44, f=F2); c.r(190, 140, 1090, 320, (255, 255, 255), ORG, 6); c.t(640, 230, "専門の人に、証明を確かめてもらう", 48, ORG); c.arrow(640, 335, 640, 400, GRAY, 10); c.t(640, 465, "チューリング完全", 76, (228, 84, 84), f=F2)


ease_ = lambda x: (lambda v: v * v * (3 - 2 * v))(max(0., min(1., x)))
PIC = dict(any=any_, table=table, table2=table2, double=double, copy=copy, mul=mul, univ=univ, u22=u22, honest=honest); SPACE = {"double", "copy", "mul", "u22"}

if __name__ == "__main__":
    data(*sys.argv[1:4])
