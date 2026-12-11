"""複数のルールを GPU で順番に探す。

usage: python run_rules.py OUT.jsonl SECONDS_PER_RULE [RULE ...]

ルールを省くと、Bays の論文の18ルールをすべて探す。
例: python run_rules.py ../results/run.jsonl 600 5,7/6 2,5/5
"""
import json
import sys
import time

import gsearch_gpu as s

BAYS_RULES = ["6,7,8/5", "8/5", "6,8/5", "7,8/5", "4,5/5", "5,6,7/6", "5,6/5", "5,7/6", "5,8/5",
              "2,3/5", "2,5/5", "2,7/5", "3,5/5", "3,6/5", "3,7/5", "3,8/5", "4/5", "4,7/5"]

if __name__ == "__main__":
    out, secs = sys.argv[1], float(sys.argv[2])
    rules = sys.argv[3:] or BAYS_RULES
    for rule in rules:
        n, found = s.search(rule, secs)
        with open(out, "a", encoding="utf-8") as f:
            for v in found.values():
                v["experiments"] = n
                f.write(json.dumps(v) + "\n")
        print(time.strftime("%H:%M"), rule, n, "exps", len(found), "phases", flush=True)
