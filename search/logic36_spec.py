"""3,6/5：証明の部品（宇宙船・銃・衝突 730 種類・カウンター）を、このリポジトリのプログラムを知らなくても検査できるように、数とセルだけで書き出す。
usage: python -X utf8 logic36_spec.py DIR → runs/logic_3-6-5_spec.json.gz"""
import gzip
import json
import sys

import numpy as np

import logic36_kinds as K
import logic36_module2 as M2
import logic36_module3 as M
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import DD, SH, V
from logic36_compile import module

NOTE = """規則：隣 26 マスの生きた数が、生きたセルは 3 か 6 で生き残り、死んだマスは 5 で生まれる。座標は [x, y, z]。
ship：向き d の宇宙船の、位相 0 のセル。1 世代ずつ規則で進めると 20 世代で d の向きに 15 マス進む。位相 p（負でもよい）のセルは、20 世代で 15 マスを使って戻す・進める。
列 [d, t, q]：枠 s（整数）の宇宙船は、時刻 T に、向き d・位相 T - t - 48 s のセルを q だけずらした場所にいる。
kinds：killer と victim は列。killer の枠 s に宇宙船がいると victim の枠 s + shift の宇宙船が消え、killer の宇宙船は無傷で残る。killer がいなければ victim は無傷。ok が偽の 1 種類は使わない。
gun：lines の列 [d, t, q] を撃つ銃の、時刻 0 のセル cells。枠 slot 以後の宇宙船を 48 世代に 1 隻ずつ撃つ（slot の宇宙船は、時刻 0 には、まだできていないか、できたばかり）。反対向きにも 1 隻ずつ撃つ。
counter：時刻 T0 に、guns のセル（11 台の銃）と、静物 block を [0, 0, 15 n] だけ上げたもの（数 n）を置く。入り口の列 inputs のうち T のほかには、全部の枠に宇宙船を入れる。T0 の時点で、入り口の列には、部品の手前まで宇宙船がもう並んでいること（後から遠くで入れ始めると、並ぶ前に銃の宇宙船が門を 1 隻通り抜けて、12 セルのごみが残り、正しく動かない）。
  しばらくすると静かな状態（48 世代ごとに同じ形）になる。操作 + か - は、ある枠 F（いつでもよい）から数えて pattern[操作][入り口] にある枠だけ、その入り口の宇宙船を抜くこと。
  判定は、T の列の続く枠に宇宙船を入れること（±1 とは別の時に行う）。
  主張：+ で静物が 15 マス上がり、-（n が 1 以上）で 15 マス下がり、そのほかは操作の前の静かな状態と同じに戻る。判定の宇宙船は、n = 0 なら全部消え、n が 1 以上なら全部通り抜け、静物は動かない。"""


def main(o):
    R.init(o); j = lambda x: np.asarray(x).astype(int).tolist(); ln = lambda l: [j(l[0]), int(l[1]), j(l[2])]; d = json.load(open(K.OUT)); kinds = []
    for i, r in enumerate(d["kinds"]):
        A, B = K.base(r); kinds.append(dict(id=i, killer=ln(A), victim=ln(B), shift=0, ok=bool(d["result"][str(i)][0])))
    guns = []
    for v in DD:
        c, s = R.place((v, 0, np.zeros(3, int)), 0); guns.append(dict(line=[j(v), 0, [0, 0, 0]], cells=j(c), slot=int(s)))
    L, inp, own, pat = module(o); low = min(L.k.values()); T0 = M.real(L, (0,), 160, 144, -75, {h: 12 for h in L.X}, [inp["A0"], inp["A1"]])[2]; C = []; dk = low - 14 - M2.KA
    for l, kz in ((0, M2.KA), (1, -75)):
        t, q = L.lane[l]; C.append(R.place((M.Z, t + P * (kz + dk) - T0, q + V(0, 0, 15 * (kz + dk))), 0)[0])
    for h, (v, a, p) in L.X.items():
        C.append(R.place((v, a - P * 12 - T0, p - 15 * 12 * V(*v)), 0)[0])
    cnt = dict(T0=int(T0), guns=[j(c) for c in C], block=j(L.D["block"]), inputs={n: ln(l) for n, l in inp.items()}, pattern={k: {w: j(x) for w, x in v.items()} for k, v in pat.items()})
    json.dump(dict(note=NOTE.split("\n"), ship=[dict(d=j(v), cells=j(SH[v].at(0))) for v in DD], kinds=kinds, gun=guns, counter=cnt), gzip.open("runs/logic_3-6-5_spec.json.gz", "wt", encoding="utf8"), ensure_ascii=False)
    print("書いた", len(kinds), "種類", len(C), "台")


if __name__ == "__main__":
    main(sys.argv[1])
