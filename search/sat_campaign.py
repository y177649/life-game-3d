"""SAT 探索のまとめ実行: 主要ルールに絞り、1通り最大 SECS 秒。

usage: python sat_campaign.py OUT.jsonl SECS
"""
import json, sys, time
import satship as S
JOBS = []
# まず候補の「仲間」（周期4・斜め2マス）を、候補が入る 4x8x8 の箱で最大10個まで列挙
for rule in ("6,7,8/5", "8/5"):
    JOBS.append((rule, 4, (0, 2, 2), (4, 8, 8), "mx_syz", 10))
# 主要4ルールで、Bentley が探していない周期5・6・8
for rule in ("4,5/5", "5,6,7/6", "5,6/5", "6,7,8/5"):
    for p, d in [(5, (0, 0, 1)), (5, (0, 1, 1)), (6, (0, 0, 1)), (6, (0, 1, 1)), (6, (0, 0, 2)), (8, (0, 0, 2))]:
        sym, box = ("mx_syz", (4, 6, 6)) if d[1] == d[2] else ("mx", (4, 5, 6))
        JOBS.append((rule, p, d, box, sym, 3))
out, secs = sys.argv[1], float(sys.argv[2])
for rule, p, d, box, sym, maxsol in JOBS:
    res, el = S.search(rule, p, d, box, sym, secs, maxsol=maxsol, workers=8)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"rule": rule, "p": p, "d": d, "box": box, "sym": sym, "secs": round(el, 1), "results": res}) + "\n")
    print(time.strftime("%H:%M"), rule, p, d, box, [r["status"] for r in res], round(el), "s", flush=True)
