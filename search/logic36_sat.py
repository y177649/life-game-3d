"""3,6/5：今ある宇宙船（周期 20・3c/4）と違う速さの宇宙船を SAT で探す。見つかれば、線の級の余りをそろえ直す部品の候補になる。
小さい箱から順に、1 通り最大 SECS 秒。INFEASIBLE なら、その周期・ずれ・箱・対称の宇宙船は存在しない。
usage: python -X utf8 logic36_sat.py OUT.jsonl SECS [WORKERS]"""
import json
import sys

import satship as S

MV = [(p, d) for p, ds in ((2, (1,)), (3, (1, 2)), (4, (1, 2, 3)), (5, (1, 2, 3)), (6, (1, 2, 3))) for d in ds]
JOBS = []
for bx, dg in (((7, 5, 5), (4, 6, 6)), ((8, 6, 6), (6, 7, 7)), ((10, 7, 7), (8, 8, 8))):
    for p, d in MV:
        JOBS.append((p, (0, 0, d), bx, "mx"))
        if d <= 2:
            JOBS.append((p, (0, d, d), dg, "mx_syz"))
if __name__ == "__main__":
    out, secs, w = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8; n = {}
    for p, d, box, sym in JOBS:
        res, el = S.search("3,6/5", p, d, box, sym, secs, maxsol=1, workers=w); st = [r.get("status") if isinstance(r, dict) else str(r)[:40] for r in res] if isinstance(res, list) else str(res)[:80]
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"p": p, "d": d, "box": box, "sym": sym, "secs": round(el, 1), "results": res}) + "\n")
        print(p, d, box, sym, st, round(el), "秒", flush=True)
