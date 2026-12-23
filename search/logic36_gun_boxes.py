"""3,6/5：銃 1 台を、列の時刻の 48 通りすべてで置き、48 世代でもとに戻ること・芯の箱・反対向きに出る宇宙船の列の位置を求める（logic36_r110_proof.gun）。
向きは +z だけ（ほかは盤面の回転・鏡）。結果は runs/logic_3-6-5_gun_boxes.json。usage: python -X utf8 logic36_gun_boxes.py DIR"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import logic36_r110 as R
import logic36_r110_proof as PF
from logic36_circuit import Z


def job(tau):
    R.init(sys.argv[1]) if R.LIB is None else None
    l = (Z, tau, np.zeros(3, np.int64)); c, s0 = R.place(l, 0); nm, ok, box, n, bl = PF.gun((str(tau), c, l, s0)); return tau, ok, box, n, None if bl is None else [list(bl[0]), int(bl[1]), [int(v) for v in bl[2]]]


if __name__ == "__main__":
    with Pool(4) as p:
        r = p.map(job, range(48), 1)
    b = np.array([x[2] for x in r]); q = np.array([x[4][2] for x in r]); json.dump(r, open("runs/logic_3-6-5_gun_boxes.json", "w"))
    print("合格", sum(x[1] for x in r), "/ 48  芯の箱 下", b[:, 0].min(0), "上", b[:, 1].max(0), " 後ろ向きの列の横の位置", np.unique(q[:, :2], axis=0).tolist())
