"""止めるまで続く探索。銃の候補・部品（静物・振動子）・宇宙船を探し続け、見つけたら知らせる。

1 周（cycle）でやること:
  1. ランダムな種（gunsearch_gpu.py --track）。campaign_rules.json の主なルールを重みつきで、
     それにまだ調べていないルールを少しずつ（下調べ）。                                  … GPU
  2. 1 の後片付け（次の段と同時に CPU で）:                                             … CPU
     - 外へ出ていった種から宇宙船を見分け（escapes.ships_of）、一覧（ships_catalog.json）にない形なら知らせる
     - 銃の候補（壁の確認を通ったもの）を端のない空間で確かめる（gunconfirm.confirm）
     - 周期 3 以上になった種から部品を取り出し（objlib.build）、部品の一覧に足す（lib/v<周>.json）
  3. 前の周に増えた部品で、振動子どうし（collide_gpu.py --only-new）とグライダー当て（glidehit_gpu.py --only-new）… GPU

止め方: OUTROOT/STOP というファイルを作ると、今の段が終わったところで止まる。
一時停止: pausectl.py（bench.py が効率を測る間。各探索プログラムが自分で止まる）。
知らせ: OUTROOT/campaign.log の「★」の行と OUTROOT/discoveries.jsonl。宇宙船・銃のパターン（.rle3）は OUTROOT/found/。
1 周の要約: OUTROOT/cycles.jsonl。

usage:
  python campaign.py OUTROOT [--soup-slice 120] [--explore 12] [--explore-slice 15] [--pair-limit 60000000]
                     [--init-osc A.jsonl B.jsonl ...] [--workers 3]
"""
import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import escapes      # noqa: E402
import gunsig       # noqa: E402
import objlib       # noqa: E402
import pausectl     # noqa: E402
import satparts as P  # noqa: E402
import ship_info    # noqa: E402
from analyze import KNOWN as BAYS_KNOWN   # noqa: E402  Bays の論文にある宇宙船（ルールごとの周期と移動の距離）

PY = sys.executable
LOCK = threading.Lock()


def split_rule(r):
    """"3,6/5" → ({3, 6}, "5")"""
    s, b = r.split("/")
    return frozenset(int(x) for x in s.split(",") if x), b


def bays_like(rule, sh):
    """Bays の論文にある宇宙船（ルールごとの周期と移動の距離）と同じかもしれないか。
    そのルールにあるか、Bays の一覧のルールでも同じ周期・同じ移動で動き、そこに周期・距離が同じものがあれば、そのルールを返す"""
    dist = sum(v * v for v in sh["move"]) ** 0.5

    def match(r):
        return any(p == sh["period"] and (dd is None or abs(dd - dist) < 1e-6) for p, dd in BAYS_KNOWN.get(r, []))
    if match(rule):
        return rule
    g = set(map(tuple, sh["example"]))
    for r in BAYS_KNOWN:
        if r != rule and match(r):
            S, B = P.parse(r)
            m = P.motion(g, S, B, pmax=64)
            if m and m[0] == sh["period"] and sorted(map(abs, m[1])) == sorted(sh["move"]):
                return r
    return None


class Campaign:
    def __init__(self, a):
        self.a = a
        self.root = a.root
        os.makedirs(os.path.join(self.root, "found"), exist_ok=True)
        os.makedirs(os.path.join(self.root, "lib"), exist_ok=True)
        self.state_path = os.path.join(self.root, "state.json")
        self.state = json.load(open(self.state_path, encoding="utf-8")) if os.path.exists(self.state_path) else \
            {"cycle": 0, "explored": [], "lib_version": 0}
        self.cat_path = os.path.join(self.root, "ships_catalog.json")
        self.catalog = json.load(open(self.cat_path, encoding="utf-8")) if os.path.exists(self.cat_path) else {}
        if not self.catalog:
            self.seed_catalog()
        if not os.path.exists(self.lib(0)):
            shutil.copy(os.path.join(HERE, "runs", "objlib_2026-12-12.json"), self.lib(0))
        # 知っている銃（動く部分の目印 → 名前など）。同じ銃が余分な静物などを付けて何度も出るので、★ は知らない銃だけにする
        self.gcat_path = os.path.join(self.root, "guns_catalog.json")
        src = self.gcat_path if os.path.exists(self.gcat_path) else os.path.join(HERE, "runs", "known_guns.json")
        self.gcat = json.load(open(src, encoding="utf-8")) if os.path.exists(src) else {}
        self.gcat.pop("_説明", None)

    # ---- 記録 ----
    def say(self, msg):
        line = time.strftime("%m-%d %H:%M:%S ") + msg
        with LOCK:
            print(line, flush=True)
            with open(os.path.join(self.root, "campaign.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def found(self, rec):
        with LOCK:
            with open(os.path.join(self.root, "discoveries.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save_state(self):
        with LOCK:
            json.dump(self.state, open(self.state_path, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(self.catalog, open(self.cat_path, "w", encoding="utf-8"), ensure_ascii=False)

    def lib(self, v):
        return os.path.join(self.root, "lib", f"v{v}.json")

    def stop_requested(self):
        return os.path.exists(os.path.join(self.root, "STOP"))

    # ---- 宇宙船の一覧 ----
    @staticmethod
    def ship_key(cells, rule, period):
        S, B = P.parse(rule)
        ph = [frozenset(map(tuple, cells))]
        for _ in range(period - 1):
            ph.append(frozenset(P.life(ph[-1], S, B)))
        return hashlib.sha1(str(objlib.canon(ph)).encode()).hexdigest()[:16]

    def seed_catalog(self):
        """これまでに知っている宇宙船（ships/ships.json の S1〜S4・C1〜C5 と、22 ルールの下調べで出たもの）を
        「既に見たもの」として一覧に入れる"""
        for sh in json.load(open(os.path.join(HERE, "ships", "ships.json"), encoding="utf-8")):
            k = self.ship_key(sh["cells"], sh["rule"], sh["period"])
            self.catalog.setdefault(sh["rule"], {})[k] = {"period": sh["period"], "move": sorted(abs(v) for v in sh["disp"]),
                                                          "cells": sh["population"], "count": 0, "first": "ships.json:" + sh["id"]}
        src = os.path.join(HERE, "runs", "escapes_survey_2026-12-12.json")
        for rule, v in json.load(open(src, encoding="utf-8")).items():
            for sh in v["ships"]:
                k = self.ship_key(sh["example"], rule, sh["period"])
                self.catalog.setdefault(rule, {})[k] = {"period": sh["period"], "move": sh["move"], "cells": sh["cells"],
                                                        "count": sh["count"], "first": "survey1"}

    # ---- 1. ランダムな種 ----
    def rules_for_cycle(self):
        cfg = json.load(open(self.a.config, encoding="utf-8"))
        # 重みは数のほか "8:23"（重み 8、種の対称は 2 と 3 だけ）とも書ける。そのまま gunsearch_gpu.py の
        # "ルール:重み:対称" になるので、動いている campaign を止めずに次の周から変えられる（RESEARCH_LOG 29 節）
        main = [f"{r}:{w}" for r, w in cfg["main"].items()]
        done = set(self.state["explored"]) | set(cfg["main"]) | set(cfg.get("surveyed", []))
        pool = []
        for b, smin, smax in cfg["explore_pool"]:
            for k in range(1, 6):
                for S in itertools.combinations(range(smin, smax + 1), k):
                    r = ",".join(map(str, S)) + f"/{b}"
                    if r not in done:
                        pool.append(r)
        # 主なルール（銃や宇宙船が出ているルール）に近いものから調べる：
        # 生存の数の集合の違い（対称差の大きさ）＋誕生が違えば 3
        near = [split_rule(r) for r in list(cfg["main"]) + cfg.get("focus", [])]

        def dist(r):
            S, b = split_rule(r)
            return min(len(S ^ S2) + (0 if b == b2 else 3) for S2, b2 in near)
        pool.sort(key=lambda r: (dist(r), len(split_rule(r)[0]), r))
        ex = pool[:self.a.explore]
        w = self.a.explore_slice / self.a.soup_slice
        return main + [f"{r}:{w:.4f}" for r in ex], ex

    def soup(self, k):
        rules, ex = self.rules_for_cycle()
        out = os.path.join(self.root, f"c{k:04d}", "soup")
        self.say(f"周 {k}：ランダムな種（主なルール {len(rules) - len(ex)}、下調べ {len(ex)}）")
        seed = (int(time.time()) * 7919 + k) % 2**31
        self.state.setdefault("seeds", {})[str(k)] = seed
        cmd = [PY, os.path.join(HERE, "gunsearch_gpu.py"), out, "--rules"] + rules + [
            "--slice", str(self.a.soup_slice), "--cycles", "1", "--hours", "48", "--batch", "32768", "--chunk", "2",
            "--win", "4", "--workers", "2", "--track", "--keep-esc", "200", "--keep-osc", "20", "--seed", str(seed),
            "--drain-max", str(self.a.drain_max)]
        self.run(cmd, os.path.join(self.root, f"c{k:04d}", "soup.out"))
        self.state["explored"] += ex
        return out

    def run(self, cmd, logfile):
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        with open(logfile, "a", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            self.say(f"失敗（終了コード {r.returncode}）: {' '.join(os.path.basename(c) for c in cmd[:3])}… → {logfile}")
        return r.returncode

    # ---- 2. 後片付け ----
    def post(self, k, soup_dir, extra_osc=()):
        try:
            summ = {"cycle": k}
            sh = self.ships(k, soup_dir)
            summ["ships_new"] = sh["new"] if isinstance(sh, dict) else sh
            if isinstance(sh, dict):
                summ["ships_by_rule"] = sh["by_rule"]
            summ["guns"] = self.guns(k, [os.path.join(soup_dir, "guns.jsonl")])
            summ["lib_base"] = self.state["lib_version"]
            summ["parts_new"] = self.parts(k, [os.path.join(soup_dir, "oscillators.jsonl")] + list(extra_osc))
            s = os.path.join(soup_dir, "summary.json")
            if os.path.exists(s):
                sj = json.load(open(s, encoding="utf-8"))
                summ["soups"] = {r: v.get("soups") for r, v in sj.items()}
                summ["escaped"] = {r: v.get("escaped") for r, v in sj.items()}
            summ["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with LOCK:
                with open(os.path.join(self.root, "cycles.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(summ, ensure_ascii=False) + "\n")
            self.save_state()
            return summ
        except Exception as e:                       # 後片付けの失敗で探索全体を止めない
            import traceback
            self.say(f"後片付けで失敗: {e!r}\n{traceback.format_exc()}")
            return {"cycle": k, "error": repr(e)}

    def ships(self, k, soup_dir):
        path = os.path.join(soup_dir, "escapes.jsonl")
        if not os.path.exists(path):
            return 0
        recs, used = [], {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if used.get(r["rule"], 0) < self.a.ship_limit:
                used[r["rule"]] = used.get(r["rule"], 0) + 1
                recs.append(r)
        n_new = 0
        stats = {}
        with ProcessPoolExecutor(max_workers=self.a.workers) as pool:
            for rule, ships in pool.map(escapes.ships_of, recs, [300] * len(recs), chunksize=4):
                st = stats.setdefault(rule, {"examined": 0, "with_ship": 0, "types": {}})
                st["examined"] += 1
                st["with_ship"] += bool(ships)
                for sh in ships:
                    key = hashlib.sha1(str(sh["key"]).encode()).hexdigest()[:16]
                    t = st["types"].setdefault(key, {"period": sh["period"], "move": sh["move"], "cells": sh["cells"], "count": 0})
                    t["count"] += 1
                    with LOCK:
                        cat = self.catalog.setdefault(rule, {})
                        if key in cat:
                            cat[key]["count"] += 1
                            continue
                        # 同じ形（同じ動き方）が、ほかのルールの一覧にあるか（Bays のグライダーなどは多くのルールで動く）
                        other = [r2 for r2, c2 in self.catalog.items() if r2 != rule and key in c2]
                        cat[key] = {"period": sh["period"], "move": sh["move"], "cells": sh["cells"], "count": 1,
                                    "first": f"c{k}" + (f"（{other[0]} と同じ形）" if other else "")}
                    if other:
                        self.say(f"宇宙船（{other[0]} で知っている形が {rule} でも動く）: 周期 {sh['period']}、移動 {sh['move']}、{sh['cells']} セル")
                        continue
                    bays = bays_like(rule, sh)
                    if bays:
                        self.say(f"宇宙船（{bays} の Bays の宇宙船と周期・距離が同じ。おそらく既知）: ルール {rule}、周期 {sh['period']}、移動 {sh['move']}、{sh['cells']} セル")
                        self.found({"kind": "ship_bays_like", "cycle": k, "rule": rule, "period": sh["period"], "move": sh["move"],
                                    "cells": sh["cells"], "key": key, "pattern": sh["example"]})
                        continue
                    n_new += 1
                    name = f"ship_{rule.replace('/', '_').replace(',', '')}_p{sh['period']}_{'-'.join(map(str, sh['move']))}_{sh['cells']}c_{key[:6]}.rle3"
                    open(os.path.join(self.root, "found", name), "w", encoding="utf-8").write(
                        ship_info.rle3([tuple(c) for c in sh["example"]], rule, size=64))
                    self.say(f"★ 宇宙船（一覧にない形）: ルール {rule}、周期 {sh['period']}、移動 {sh['move']}、{sh['cells']} セル → found/{name}")
                    self.found({"kind": "ship", "cycle": k, "rule": rule, "period": sh["period"], "move": sh["move"],
                                "cells": sh["cells"], "key": key, "file": name, "pattern": sh["example"]})
        return {"new": n_new, "by_rule": stats}

    def guns(self, k, paths):
        recs, seen = [], set()
        for p in paths:
            if not os.path.exists(p):
                continue
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                if r.get("long") or r.get("wall") or not r.get("period"):
                    continue
                key = (r["rule"], r.get("shape", {}).get("key"), r["period"])
                if key in seen:
                    continue
                seen.add(key); recs.append(r)
        n = 0
        if not recs:
            return 0
        with ProcessPoolExecutor(max_workers=self.a.workers) as pool:
            for rec, res in pool.map(gunsig.confirm_job, recs):
                n += 1
                name = f"gun_{rec['rule'].replace('/', '_').replace(',', '')}_p{rec['period']}_c{k}_{n}.rle3"
                open(os.path.join(self.root, "found", name), "w", encoding="utf-8").write(
                    ship_info.rle3([tuple(c) for c in rec["cells"]], rec["rule"], size=96))
                sig = (res.get("sig") or {}).get("sig")
                with LOCK:
                    # 目印はセルの形だけから作るので、同じ銃が別のルールでも動けば同じ目印になる。ルールをまたいで探す
                    known = next((v[sig] for v in self.gcat.values() if sig and sig in v), None)
                    if known:
                        known["count"] = known.get("count", 1) + 1
                    elif res.get("ok") and sig:
                        self.gcat.setdefault(rec["rule"], {})[sig] = {"name": name, "period": rec["period"], "cycle": k,
                                                                      "count": 1, "range": res.get("range")}
                    if res.get("ok") and sig:
                        json.dump(self.gcat, open(self.gcat_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                if not res.get("ok"):
                    mark = "銃の候補（端のない空間では確かめられなかった）"
                elif known:
                    mark = f"銃の候補（知っている銃 {known['name']} と動く部分が同じ。余分な静物などが違うだけ。{known['count']} 回目）"
                else:
                    mark = "★ 銃の候補（端のない空間でも確かめた。知っている銃と動く部分が違う）"
                self.say(f"{mark}: ルール {rec['rule']}、周期 {rec['period']}、{len(rec['cells'])} セル、{res} → found/{name}")
                self.found({"kind": "gun", "confirmed": bool(res.get("ok")), "known": known["name"] if known else None,
                            "cycle": k, "rule": rec["rule"], "period": rec["period"], "check": res, "file": name,
                            "pattern": rec["cells"]})
        return n

    def parts(self, k, osc_paths):
        paths = [p for p in osc_paths if os.path.exists(p)]
        old = json.load(open(self.lib(self.state["lib_version"]), encoding="utf-8"))
        new_lib = {r: list(v) for r, v in old.items()}
        added = {}
        if paths:
            got = objlib.build(paths, None, self.a.workers, 300)
            for rule, objs in got.items():
                have = {tuple(map(tuple, o["cells"])): o for o in new_lib.setdefault(rule, [])}
                for o in objs:
                    key = tuple(map(tuple, o["cells"]))
                    if key in have:
                        have[key]["count"] = have[key].get("count", 0) + o.get("count", 1)
                    else:
                        new_lib[rule].append(o); have[key] = o
                        added.setdefault(rule, []).append(o["period"])
                new_lib[rule].sort(key=lambda o: (o["period"], o["pop_min"]))
        v = k
        json.dump(new_lib, open(self.lib(v), "w", encoding="utf-8"), ensure_ascii=False)
        with LOCK:
            self.state["lib_prev"] = self.state["lib_version"]; self.state["lib_version"] = v
        if added:
            txt = "、".join(f"{r} {len(p)} 個（周期 {sorted(set(p))}）" for r, p in added.items())
            self.say(f"部品が増えた（周 {k}）: {txt}")
        return {r: len(p) for r, p in added.items()}

    # ---- 3. 新しい部品の総当たり ----
    def pairs_and_shots(self, k, lib_new, lib_old, added):
        cfg = json.load(open(self.a.config, encoding="utf-8"))
        for rule in cfg.get("pair_rules", []):
            if not added.get(rule) or self.stop_requested():
                continue
            pausectl.wait(self.say)
            tag = rule.replace(",", "").replace("/", "")
            out = os.path.join(self.root, f"c{k:04d}", f"pairs_{tag}")
            self.say(f"周 {k}：{rule} の新しい部品 {added[rule]} 個で、振動子どうしの総当たり")
            self.run([PY, os.path.join(HERE, "collide_gpu.py"), lib_new, out, "--rule", rule, "--minp", "1", "--pairs", "all",
                      "--only-new", lib_old, "--limit", str(self.a.pair_limit), "--shuffle", str(k), "--batch", "32768", "--chunk", "2",
                      "--workers", "2", "--keep-osc", "50"], out + ".out")
            self.guns(k, [os.path.join(out, "guns.jsonl")])
            out2 = os.path.join(self.root, f"c{k:04d}", f"shots_{tag}")
            ship = cfg.get("ships", {}).get(rule)
            if ship is None and rule not in ("4,5/5", "5,7/6"):
                continue
            self.say(f"周 {k}：{rule} の新しい部品にグライダーを当てる")
            cmd = [PY, os.path.join(HERE, "glidehit_gpu.py"), lib_new, out2, "--rule", rule, "--only-new", lib_old,
                   "--limit", str(self.a.shot_limit), "--shuffle", str(k), "--batch", "32768", "--chunk", "2", "--workers", "2"]
            if ship:
                cmd += ["--ship", os.path.join(HERE, ship)]
            self.run(cmd, out2 + ".out")
            self.guns(k, [os.path.join(out2, "guns.jsonl")])
            self.reactions(k, rule, out2)

    def reactions(self, k, rule, out):
        p = os.path.join(out, "reactions.jsonl")
        if not os.path.exists(p):
            return
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("tag") in ("reflect", "split"):
                self.say(f"★ グライダーの向きを変える／増やす反応（{r['tag']}）: ルール {rule}、出ていく物体 {r.get('objects')}")
                self.found({"kind": r["tag"], "cycle": k, "rule": rule, "rec": r})

    # ---- 全体 ----
    def loop(self):
        a = self.a
        ex = ThreadPoolExecutor(max_workers=1)
        fut = None; prev = None
        self.say(f"開始（周 {self.state['cycle'] + 1} から）。止めるには {os.path.join(self.root, 'STOP')} を作る")
        first = self.state["cycle"] == 0
        cpath = os.path.join(self.root, "cycles.jsonl")
        summaries = {}
        if os.path.exists(cpath):
            for line in open(cpath, encoding="utf-8"):
                c = json.loads(line); summaries[c["cycle"]] = c
        k0 = self.state["cycle"]
        sd0 = os.path.join(self.root, f"c{k0:04d}", "soup")
        if k0 >= 1 and k0 not in summaries and os.path.isdir(sd0):
            self.say(f"周 {k0} の後片付けが終わっていなかったので、やり直す")
            fut = ex.submit(self.post, k0, sd0, a.init_osc if k0 == 1 else ())
        # 総当たりがまだの周（後片付けのやり直しがあっても落とさない。以前は一番新しい周しかやらず、やり直しがあると何もしなかった）
        backlog = sorted((c for c in summaries.values()
                          if c.get("parts_new") and c["cycle"] not in self.state.get("pairs_done", [])), key=lambda c: c["cycle"])
        if backlog:
            self.say(f"周 {'、'.join(str(c['cycle']) for c in backlog)} で増えた部品の総当たりが終わっていなかったので、次の種のあとにやる")
        while not self.stop_requested():
            pausectl.wait(self.say)
            k = self.state["cycle"] + 1
            soup_dir = self.soup(k)
            if fut is not None:
                r = fut.result()
                if r and all(c["cycle"] != r["cycle"] for c in backlog):
                    backlog.append(r)
            self.state["cycle"] = k
            self.save_state()
            fut = ex.submit(self.post, k, soup_dir, a.init_osc if first else ())
            first = False
            while backlog and not self.stop_requested():
                prev = backlog.pop(0)
                if not prev.get("parts_new") or prev["cycle"] in self.state.get("pairs_done", []):
                    continue
                pk = prev["cycle"]                        # 周 pk で増えた部品だけを総当たりする
                self.pairs_and_shots(pk, self.lib(pk), self.lib(prev["lib_base"]), prev["parts_new"])
                if not self.stop_requested():
                    with LOCK:
                        self.state.setdefault("pairs_done", []).append(pk)
                    self.save_state()                     # 次の種の途中で止めても、やり直さないように
        if fut is not None:
            fut.result()
        self.save_state()
        self.say("STOP があったので止めた")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--soup-slice", type=float, default=120, help="主なルールの重み 1 あたりの秒数")
    ap.add_argument("--explore", type=int, default=12, help="1 周で下調べするルールの数")
    ap.add_argument("--explore-slice", type=float, default=15, help="下調べのルール 1 つあたりの秒数")
    ap.add_argument("--pair-limit", type=int, default=60_000_000, help="1 ルールの振動子どうしの種の数の上限")
    ap.add_argument("--ship-limit", type=int, default=60, help="1 周・1 ルールで宇宙船を調べる種の数")
    ap.add_argument("--shot-limit", type=int, default=20_000_000, help="1 ルールのグライダー当ての発数の上限")
    ap.add_argument("--drain-max", type=float, default=300, help="種の段のあと、確認待ちを待つ秒数の上限（そのあいだ GPU が空く）")
    ap.add_argument("--init-osc", nargs="*", default=[], help="最初の周だけ部品の一覧に足す oscillators.jsonl")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--config", default=os.path.join(HERE, "campaign_rules.json"), help="ルールの設定（周ごとに読み直す）")
    a = ap.parse_args()
    Campaign(a).loop()


if __name__ == "__main__":
    main()
