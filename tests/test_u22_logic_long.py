"""長い入力用の論理の計算（logic36_u22_logic_long.py）が、保存した simulate の結果と同じか。衝突を 1 つ消すと、違いが見つかるか"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.path.join(ROOT, "search"); sys.path.insert(0, S)


def test_same_as_simulate(monkeypatch):
    monkeypatch.chdir(S)
    from logic36_layout_proof import settle
    from logic36_logic import read_layout
    from logic36_u22_logic_long import run
    D = settle(read_layout(os.path.join(S, "runs", "logic_3-6-5_u22_layout.json.gz"))); old = json.load(open(os.path.join(S, "runs", "logic_3-6-5_u22_logic_runs.json"), encoding="utf8"))["results"]
    for x in old:
        if x["frames"] < 1000:
            r = run(D, x["start"]); assert r == x and r["same_registers"] and r["same_operations"]
    i = next(i for i, k in enumerate(D["kill"]) if k[2] == "NOP-"); r = run(D, [0, 5, 2, 0, 0, 0, 0, 0], drop=i); assert not (r["same_registers"] and r["same_operations"])
