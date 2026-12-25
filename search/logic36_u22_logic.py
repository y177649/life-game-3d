"""3,6/5：万能機械 U22 の回路を、論理の計算（どの枠に宇宙船がいるか。logic36_logic.py の simulate）で止まるまで動かし、命令表をそのまま実行した結果と比べる。セルの計算ではない。
usage: python -X utf8 logic36_u22_logic.py [R1,R2 か、R0,…,R7 …]   R1 = 動かすプログラムの番号、R2 = そのプログラムへの入力、答えは R0
8 個とも決める入力 0,3,0,0,0,0,6,6 は、22 個の命令を全部通る（プログラムを表す入力ではない。R1・R2 だけを決めた上の 6 通りは 17 個しか通らない）"""
import json
import sys
import time

from logic36 import GP
from logic36_layout_proof import settle
from logic36_logic import read_layout, reference, simulate, trace_of

if __name__ == "__main__":
    D = settle(read_layout("runs/logic_3-6-5_u22_layout.json.gz")); out = []
    for v in [tuple(map(int, x.split(","))) for x in sys.argv[1:]] or [(1, 0), (1, 1), (1, 2), (1, 3), (5, 2), (7, 3), (0, 3, 0, 0, 0, 0, 6, 6)]:
        n = [0, *v, 0, 0, 0, 0, 0] if len(v) == 2 else list(v); a, b = n[1:3]; t = time.time(); c, tr, j = reference(D["prog"], n, 10 ** 6); assert j == "H"; m, k, ops = list(n), 0, []
        for i in tr:                                                        # 使うコマの数（引けたときだけ 2 コマ）と、±1 の列
            q = D["prog"][i]; w = q[0] == "dec" and m[q[1]] > 0; k += 2 if w else 1; ops += [("+" if q[0] == "inc" else "-", q[1])] if q[0] == "inc" or w else []; m[q[1]] += 1 if q[0] == "inc" else -w
        e, log = simulate(D, n, k + 6); T = trace_of(log); r = dict(R1=a, R2=b, start=n, instructions=len(tr), frames=k, generations=k * D["N"] * GP, circuit=[int(x) for x in e], table=c, same_registers=list(e) == c, operations=len(ops), same_operations=[tuple(x) for x in T] == ops, kinds=len(set(tr))); out.append(r); print(r, round(time.time() - t), "秒", flush=True)
    json.dump(dict(what="U22 の回路の論理の計算（セルの計算ではない）と、命令表の実行の比較", results=out), open("runs/logic_3-6-5_u22_logic_runs.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
