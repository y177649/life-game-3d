"""3,6/5：証明の文書（docs/PROOF_TURING.md）の「検査の一覧」を、まとめてやり直す。必要なファイルは全部 runs/ にある。
usage: python -X utf8 logic36_verify.py [short|long]
  short（数分）：論理式、間隔（わざと壊した配置が不合格になることも）、文書に書いた数、配線の補題
  long（数時間）：short に加えて、銃 48 通り、衝突 731 種類（runs/ の結果を使わず、始めから）、消える時刻、カウンター（+1・-1・判定）、1+1 を丸ごと動かして止まった合図を見る
結果は results/verify/（環境変数 OUT で変えられる）に書く。1 つでも不合格なら、終了コードが 1 になる"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

DIR = "runs/logic36_parts"; OUT = os.environ.get("OUT", "results/verify"); LAYOUTS = {n: f"runs/logic_3-6-5_{n}.json.gz" for n in ("u22_layout", "move_layout", "double_layout", "addmachine_layout", "addmachine_layout_b")}


def layouts(o=DIR, names=LAYOUTS):
    """間隔と論理式の検査。戻り値：{名前: 不合格の一覧}"""
    import logic36_r110 as R
    from logic36_layout_proof import check
    from logic36_logic import netlist, read_layout
    R.init(o); r = {}
    for n in names:
        D = read_layout(LAYOUTS[n]); r[n] = check(o, D)[0] + ([] if n.startswith("add") else netlist(D))      # addmachine は命令を選ぶ回路を省いた専用の配線なので、論理式は比べない
    return r


def broken(o=DIR):
    """わざと壊した配置。戻り値：{壊し方: 不合格の種類の集合}（空なら、検査が見落としている）"""
    import copy
    import logic36_r110 as R
    from logic36_layout_proof import check
    from logic36_logic import read_layout
    R.init(o); D = read_layout(LAYOUTS["addmachine_layout"]); r = {}

    def moved(E, n, dt, dq):
        d, t, q = E["L"][n]; E["L"][n] = (d, t + dt, np.array(q) + dq)

    def slot(E):
        a, ka, b, kb, m = E["kill"][5]; E["kill"][5] = (a, ka, b, kb, m + 1)
    relay = [n for n in D["L"] if n[0] == "r"][3]
    def pattern(E):
        E["pat"]["+"]["W0"] = [x + 3 for x in E["pat"]["+"]["W0"]]

    def place(E):
        E["kill"][5] = (*E["kill"][5][:1], E["kill"][5][1] + 30, *E["kill"][5][2:])

    def twin(E):                                                            # カウンター 1 個を、もう 1 個のすぐ近くへ動かす
        (q0, t0), (q1, t1) = (E["base"][r] for r in (0, 1)); dq = np.array(q0) + [0, 0, 40] - np.array(q1); E["base"][1] = ((np.array(q1) + dq).tolist(), t1)
        for n in [n for n in E["L"] if n.endswith(".1")]:
            moved(E, n, 0, dq)

    def lost(E):
        del E["base"][1]

    def empty(E):                                                           # 一覧を空にして、+1 の型を変える
        E["base"] = {}; E["pat"]["+"]["W0"] = [5, 6]

    def small(E):
        E["N"] = 300

    def extra(E):                                                           # カウンター 0 の列のような名前の、部品にない列
        E["L"]["K9_9.0"] = E["L"]["T.0"]

    def alias(E):                                                           # カウンター 0 の部品のような名前の列が、静物へ向かう列を横切る
        E["L"]["T.0.x"] = ((0, 1, 0), E["base"][0][1] + 7, np.array(E["base"][0][0]) + [0, 0, -60])

    def option(E):
        E["top"] = {"S0": 10**4}

    def dangling(E):                                                        # どこにもつながらない中継が、カウンターの中の列に当たる
        E["L"]["r_x"] = ((1, 0, 0), 161882, np.array([-210, -124, 79])); E["kill"].append(("K0_3.0", -14, "r_x", 0, 0))

    def loop(E):                                                            # 2 本の中継が、互いを消す
        a, ka, b, kb, m = next(k for k in E["kill"] if k[2] == relay); E["kill"] = [k for k in E["kill"] if k[2] != relay] + [(relay, ka, relay, kb, m)]

    def nan(E):                                                             # 衝突の場所が数でない（NaN）。どの大小の比べ方でも「偽」になる
        E["kill"][5] = (E["kill"][5][0], float("nan"), *E["kill"][5][2:])

    def blank(E):                                                           # 番号が空の、部品のような名前の列
        d, t, q = E["L"]["T.0"]; E["L"]["K9."] = (d, t, np.array(q) + [10**4, 0, 0])

    def names(E):                                                           # カウンター 1 と "1"：命令表では別のものなのに、列の名前では同じになる
        E["prog"][-1] = (E["prog"][-1][0], "1", *E["prog"][-1][2:]); E["regs"] = [*E["regs"], "1"]; E["base"]["1"] = E["base"][1]

    def jump(E):                                                            # ない命令へ進む
        E["prog"][0] = (*E["prog"][0][:-1], 99)
    for nm, f in (("カウンターの番号が文字", names), ("ない命令へ進む", jump), ("衝突の場所が NaN", nan), ("番号が空の、部品のような名前の列", blank), ("部品のような名前の列", alias), ("決まっていない項目", option), ("どこにもつながらない中継", dangling), ("中継の輪", loop), ("カウンターが一覧にない", lost), ("カウンターの一覧が空で、型もちがう", empty), ("1 コマが 300 枠", small), ("カウンターの中に、部品にない列", extra), ("消す枠を 1 つ変える", slot), ("型を 3 枠ずらす", pattern), ("衝突の場所の書きまちがい", place), ("カウンターどうしが近い", twin), ("前のゼロ判定の列（RESEARCH_LOG 53 節）", lambda E: moved(E, "T.0", 0, [0, -8, 1])), ("中継を 1 世代ずらす", lambda E: moved(E, relay, 1, [0, 0, 0])), ("列を 3 マスずらす", lambda E: moved(E, "S1", 0, [3, 3, 3]))):
        E = copy.deepcopy(D); f(E); r[nm] = {x[0] for x in check(o, E)[0]}
    return r


def halt(o=DIR):
    """丸ごと 1+1 の、はじめの形と終わりの形（results/verify/run_*）で、止まった合図の列を見る。戻り値：[はじめに見た枠, いた数, 終わりに見た枠, いた数]"""
    r = subprocess.run([sys.executable, "-X", "utf8", "logic36_halt.py", o, LAYOUTS["addmachine_layout"], "1,1", "7", f"{OUT}/run_start.npy", f"{OUT}/run_now.npz"], capture_output=True, text=True, encoding="utf8"); open(f"{OUT}/止まった合図.txt", "w", encoding="utf8").write(r.stdout + r.stderr); return [int(v) for x in re.findall(r"見た枠 (\d+) いる宇宙船 (\d+) 論理の予想と ★ 一致", r.stdout) for v in x]


def main(mode):
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); res = {}

    def note(nm, ok):
        res[nm] = bool(ok); print(f"[{time.time() - t0:7.0f} 秒] {'★ 合格' if ok else '不合格'}  {nm}", flush=True); json.dump(res, open(f"{OUT}/summary.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)

    def prog(nm, args, want, env=None):
        """別のプログラムを動かし、出力に want（文字列の一覧）が全部あり、「不合格」がなく、正しく終わったか"""
        f = f"{OUT}/{nm}.txt"; r = subprocess.run([sys.executable, "-X", "utf8", *args], stdout=open(f, "w", encoding="utf8"), stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}); s = open(f, encoding="utf8").read()
        note(nm, r.returncode == 0 and all(w in s for w in want) and "不合格" not in s)
    for n, b in layouts().items():
        note(f"間隔と論理式 {n}", not b)
    for n, b in broken().items():
        note(f"壊した配置を見つける：{n}", b)
    prog("文書に書いた数", ["logic36_bounds.py", DIR], ["★ 合格"]); ok = f"{OUT}/kinds_ok.json"
    k = json.load(open("runs/logic_3-6-5_kinds.json"))["result"]; json.dump([int(i) for i, v in k.items() if v[0]], open(ok, "w")); note("衝突の種類（runs/ の結果）：不合格は 327 番だけ", [i for i, v in k.items() if not v[0]] == ["327"])
    prog("広げた箱", ["logic36_kill_time.py", DIR, "boxes", f"{OUT}/kind_boxes.json"], ["広げた箱 730"]); note("広げた箱が、保存した値と同じ", json.load(open(f"{OUT}/kind_boxes.json")) == json.load(open("runs/logic_3-6-5_kind_boxes.json")))
    prog("配線の補題", ["logic36_reach.py", DIR, ok], ["★ 補題の検査に合格"]); prog("数が大きいとき", ["logic36_flight.py", DIR], ["★ 合格"])
    prog("別の書き方の計算", ["logic36_independent.py"], ["★ 合格 -1（機械で使う形）"])
    if mode == "long":
        W = f"{OUT}/parts"; shutil.copytree(DIR, W, dirs_exist_ok=True); g = "runs/logic_3-6-5_gun_boxes.json"; old = json.load(open(g))
        if os.path.exists(f"{OUT}/kinds_long.json"):
            os.remove(f"{OUT}/kinds_long.json")                              # 前の結果が残っていると、続きから計算してしまう
        prog("銃", ["logic36_gun_boxes.py", W], ["合格 48 / 48"]); note("銃の箱が、保存した値と同じ", json.load(open(g)) == old); prog("衝突", ["logic36_kinds.py", W], ["終わり 731 合格 730"], {"KINDS_OUT": f"{OUT}/kinds_long.json"}); a, b = (json.load(open(x)) for x in ("runs/logic_3-6-5_kinds.json", f"{OUT}/kinds_long.json")); note("衝突の合否と箱が、保存した値と同じ", a["result"] == b["result"] and a["kinds"] == b["kinds"])
        prog("消える時刻", ["logic36_kill_time.py", W], ["調べた種類 730", "★ 合格"])
        for op, n in (("+", 0), ("-", 1), ("T", 0), ("T", 1), ("T", 2)):
            prog(f"カウンター {op}{n}", ["logic36_module_proof.py", W, op, str(n)], ["★ 静かな状態に戻った", "★ 出口は無傷だけ", "★ 手前側も無傷だけ", "★ 後ろの 2 列は離れている", "静物 True", "位相が 48 世代ずれた静かな状態との違い 0 ★ 一致"] + (["★ 合格", "★ 同じ形に戻る"] if op == "T" else ["★ 群れは予定どおり"]))
            x, y = (np.unique(np.load(f"{q}/module_splash_{op}{n}.npy"), axis=0) for q in (DIR, W)); note(f"カウンター {op}{n} の乱れの場所が、保存した値と同じ", np.array_equal(x, y))
        prog("はじめの形のマス単位の比較", ["logic36_start_check.py", W, LAYOUTS["addmachine_layout"], "1,1", "1008"], ["★ 合格"])
        prog("丸ごと 1+1", ["logic36_whole.py", W, LAYOUTS["addmachine_layout"], "1,1", "5", f"{OUT}/run.json"], ["★ 数 [0, 1]", "★ 数 [0, 2]"])
        h = halt(W); note("止まった合図：はじめは 0 隻、終わりには予想どおりの枠にいる", len(h) == 4 and h[0] > 0 and h[1] == 0 and h[3] > 0)
    print("全部", "★ 合格" if all(res.values()) else "不合格あり", len(res), "項目", round(time.time() - t0), "秒", flush=True); return all(res.values())


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else "short") else 1)
