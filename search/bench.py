"""探索プログラムの効率を、コードの版どうしで「同じ仕事・同じ条件」で比べる。

使い方:
  python bench.py TASK [TASK ...] --case 名前=版[:追加の引数] [--case ...] [--repeat 2] [--out runs/bench.jsonl]
    版: HEAD・コミット・ブランチ名（git archive でその版の search/ を取り出して動かす）か WORK（作業中のファイル）、
        または snap-名前（--snapshot 名前 でとっておいた作業中のファイル。コミットせずに変更の前後を比べるとき）
  python bench.py --snapshot 名前   今の search/*.py を %TEMP%/gun/bench_src/snap-名前/search にとっておく
  例:
    python bench.py pairs455 pairs576 --case before=729ef5e --case after=WORK --repeat 2
    python bench.py pairs455 --case after=WORK --case after_nosym=WORK:--no-sym
    python bench.py soup455 soup576 --case now=WORK

TASK（中身を決めた仕事。どの版でも同じ入力・同じ設定で最後まで、またはきっかり同じ時間だけ動かす）:
  pairs455 / pairs576  bench/lib_455.json・lib_576.json の部品のすべての組を collide_gpu.py で最後まで
                       （4,5/5 は 7 個 28 組、5,7/6 は 5 個 15 組）。かかった時間で比べる
  hit455               bench/lib_455.json の部品すべてにグライダーを当てる（glidehit_gpu.py）を最後まで
  soup455 / soup576 / soup365 / soup685 / soup6785  ランダムな種を 30 秒（gunsearch_gpu.py、乱数の種は固定）。1 秒あたりの種の数で比べる
                       （種の作り方を変えたときは、1 秒あたりの「外へ出た種」と「銃の候補」の数も見る）

測るもの（1 回ごとに --out の JSONL に 1 行足す）:
  wall_s（起動から終わりまでの秒）、prog_s（プログラムが数えた探索の秒）、work（種の数）、
  rate（work / prog_s）、found（見つかったものの種類：周期の一覧・候補の数など。版で結果が変わっていないかを見る）、
  gpu_util_before（測る直前の GPU 使用率）、gpu_quiet（GPU があいていたか）、版のコミットと作業中の変更の目印。
表：TASK ごと・版ごとに、中央値と「最初の版にくらべて何倍速いか」を出す。

GPU を他の探索と分け合うと正しく測れない。測る間は一時停止ファイル（pausectl.py）を作って
止まる仕組みのある探索を止め、GPU の使用率が下がるまで待ってから測る（測り終えたら消す）。
同じ回のなかで版を交互に動かすので、温度や電力の変化は版どうしで同じように効く。
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TMP = os.path.join(os.environ.get("TEMP", "/tmp"), "gun")
sys.path.insert(0, HERE)
import pausectl  # noqa: E402

COMMON_GPU = ["--batch", "32768", "--chunk", "2", "--workers", "2"]
TASKS = {
    "pairs455": dict(kind="pairs", prog="collide_gpu.py",
                     args=["{bench}/lib_455.json", "{out}", "--rule", "4,5/5", "--minp", "1", "--pairs", "all"] + COMMON_GPU),
    "pairs576": dict(kind="pairs", prog="collide_gpu.py",
                     args=["{bench}/lib_576.json", "{out}", "--rule", "5,7/6", "--minp", "1", "--pairs", "all"] + COMMON_GPU),
    "hit455": dict(kind="hit", prog="glidehit_gpu.py",
                   args=["{bench}/lib_455.json", "{out}", "--rule", "4,5/5"] + COMMON_GPU),
    "soup455": dict(kind="soup", prog="gunsearch_gpu.py",
                    args=["{out}", "--rules", "4,5/5", "--slice", "30", "--hours", "0.0095", "--seed", "777", "--track"] + COMMON_GPU),
    "soup365": dict(kind="soup", prog="gunsearch_gpu.py",
                    args=["{out}", "--rules", "3,6/5", "--slice", "30", "--hours", "0.0095", "--seed", "777", "--track"] + COMMON_GPU),
    "soup685": dict(kind="soup", prog="gunsearch_gpu.py",
                    args=["{out}", "--rules", "6,8/5", "--slice", "30", "--hours", "0.0095", "--seed", "777", "--track"] + COMMON_GPU),
    "soup6785": dict(kind="soup", prog="gunsearch_gpu.py",
                     args=["{out}", "--rules", "6,7,8/5", "--slice", "30", "--hours", "0.0095", "--seed", "777", "--track"] + COMMON_GPU),
    "soup576": dict(kind="soup", prog="gunsearch_gpu.py",
                    args=["{out}", "--rules", "5,7/6", "--slice", "30", "--hours", "0.0095", "--seed", "777", "--track"] + COMMON_GPU),
}


def git(*args):
    return subprocess.check_output(["git", "-C", REPO] + list(args), text=True).strip()


def source(ref):
    """版 ref の search/ の場所と、版の目印"""
    if ref == "WORK":
        diff = subprocess.check_output(["git", "-C", REPO, "diff", "HEAD", "--", "search"])
        tag = git("rev-parse", "--short=12", "HEAD") + ("+" + hashlib.sha1(diff).hexdigest()[:8] if diff else "")
        return HERE, tag
    if ref.startswith("snap-"):
        d = os.path.join(TMP, "bench_src", ref, "search")
        if not os.path.isdir(d):
            raise SystemExit(f"{d} がない（python bench.py --snapshot {ref[5:]} で作る）")
        h = hashlib.sha1()
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                h.update(f.encode()); h.update(open(os.path.join(d, f), "rb").read())
        return d, ref + "+" + h.hexdigest()[:8]
    commit = git("rev-parse", ref)
    d = os.path.join(TMP, "bench_src", commit[:12])
    if not os.path.exists(os.path.join(d, "search")):
        os.makedirs(d, exist_ok=True)
        tar = subprocess.check_output(["git", "-C", REPO, "archive", "--format=tar", commit, "search"])
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            tf.extractall(d)
    return os.path.join(d, "search"), commit[:12]


def gpu_util():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,clocks.sm",
                                       "--format=csv,noheader,nounits"], text=True)
        u, p, c = [v.strip() for v in out.strip().split(",")]
        return float(u), float(p), float(c)
    except Exception:
        return None, None, None


def wait_quiet(timeout=180, limit=10.0):
    """GPU の使用率が limit % 未満の状態が 3 秒続くまで待つ。返り値: (あいたか, 直前の使用率)"""
    t0 = time.time(); ok = 0; u = None
    while time.time() - t0 < timeout:
        u, _, _ = gpu_util()
        if u is None:
            return True, None
        ok = ok + 1 if u < limit else 0
        if ok >= 3:
            return True, u
        time.sleep(1)
    return False, u


def metrics(kind, out):
    s = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    if kind == "pairs":
        found = {"periods": sorted(map(int, s.get("periods", {}))), "new_periods": sorted(map(int, s.get("new_periods", {}))),
                 "cand": s.get("cand"), "guns": s.get("stat", {}).get("guns")}
        return s["seeds"], s["seconds"], found
    if kind == "hit":
        c = s.get("count", {}); o = s.get("out", {})
        found = {k: c.get(k) for k in ("eater", "pass", "turn", "broken")}
        found.update({k: o.get(k) for k in ("reflect", "split", "same", "guns")})
        return s["seeds"], s["seconds"], found
    r = next(iter(s.values()))
    found = {"periods": sorted(map(int, r.get("periods", {}))), "cand": r.get("cand"), "escaped": r.get("escaped")}
    return r["soups"], r["seconds"], found


def run_one(task, case, ref, extra, rep, args):
    spec = TASKS[task]
    src, tag = source(ref)
    out = os.path.join(TMP, "bench_out", f"{time.strftime('%m%d_%H%M%S')}_{task}_{case}_{rep}")
    if os.path.exists(out):
        shutil.rmtree(out)
    cmd = [sys.executable, os.path.join(src, spec["prog"])]
    cmd += [x.format(bench=os.path.join(HERE, "bench"), out=out) for x in spec["args"]] + extra
    quiet, u0 = wait_quiet(args.quiet_timeout)
    env = dict(os.environ, GUN_NOPAUSE="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=src, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    wall = time.time() - t0
    if p.returncode != 0:
        print(p.stdout[-3000:])
        raise SystemExit(f"{task} {case} が失敗した（終了コード {p.returncode}）")
    work, prog_s, found = metrics(spec["kind"], out)
    rec = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "case": case, "ref": ref, "version": tag,
           "extra": extra, "rep": rep, "wall_s": round(wall, 2), "prog_s": round(prog_s, 2), "work": work,
           "rate": round(work / max(prog_s, 1e-9), 1), "found": found,
           "gpu_util_before": u0, "gpu_quiet": quiet, "note": args.note}
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  {task:9s} {case:12s} 回 {rep}: 起動から {wall:7.1f} 秒、探索 {prog_s:7.1f} 秒、種 {work:,}、"
          f"毎秒 {rec['rate']:,.0f}{'' if quiet else '（GPU があいていなかった）'}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", choices=sorted(TASKS))
    ap.add_argument("--case", action="append", default=[], help="名前=版[:追加の引数]")
    ap.add_argument("--snapshot", help="今の search/*.py を snap-名前 としてとっておいて終わる")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "bench.jsonl"))
    ap.add_argument("--note", default="")
    ap.add_argument("--quiet-timeout", type=float, default=180)
    a = ap.parse_args()
    if a.snapshot:
        d = os.path.join(TMP, "bench_src", "snap-" + a.snapshot, "search")
        if os.path.exists(d):
            raise SystemExit(f"{d} はもうある（別の名前にする）")
        os.makedirs(d)
        for f in sorted(os.listdir(HERE)):
            if f.endswith(".py"):
                shutil.copy2(os.path.join(HERE, f), d)
        print(f"{d} にとっておいた（{len([f for f in os.listdir(d) if f.endswith('.py')])} ファイル）。--case 名前=snap-{a.snapshot} で使う")
        return
    if not a.tasks or not a.case:
        ap.error("TASK と --case が要る")
    cases = []
    for c in a.case:
        name, _, rest = c.partition("=")
        ref, _, extra = rest.partition(":")
        cases.append((name, ref, extra.split() if extra else []))
    os.makedirs(os.path.dirname(pausectl.path()), exist_ok=True)
    open(pausectl.path(), "w").close()            # ほかの探索を止める
    recs = []
    try:
        for rep in range(1, a.repeat + 1):
            for task in a.tasks:
                for name, ref, extra in cases:
                    recs.append(run_one(task, name, ref, extra, rep, a))
    finally:
        if os.path.exists(pausectl.path()):
            os.remove(pausectl.path())          # 探索を再開させる
    print("\n結果（中央値。速さは最初の版を 1 とした倍率。pairs と hit は同じ仕事を終える時間、soup は毎秒の種の数で比べる）")
    for task in a.tasks:
        kind = TASKS[task]["kind"]
        base = None
        for name, ref, extra in cases:
            rs = [r for r in recs if r["task"] == task and r["case"] == name]
            wall = statistics.median(r["wall_s"] for r in rs); prog = statistics.median(r["prog_s"] for r in rs)
            work = statistics.median(r["work"] for r in rs); rate = statistics.median(r["rate"] for r in rs)
            score = rate if kind == "soup" else 1.0 / wall
            base = base or score
            print(f"  {task:9s} {name:12s} 起動から {wall:7.1f} 秒、探索 {prog:7.1f} 秒、種 {work:,.0f}、毎秒 {rate:,.0f} → {score / base:.2f} 倍")
            if kind == "soup":                 # 種の作り方（対称など）を変えたときは、こちらで比べる
                esc = statistics.median((r["found"].get("escaped") or 0) / max(r["prog_s"], 1e-9) for r in rs)
                cnd = statistics.median((r["found"].get("cand") or 0) / max(r["prog_s"], 1e-9) for r in rs)
                print(f"  {'':9s} {'':12s} 外へ出た種 毎秒 {esc:,.1f}、銃の候補 毎秒 {cnd:,.2f}")
        fs = {name: json.dumps([r["found"] for r in recs if r["task"] == task and r["case"] == name][0].get("periods"))
              for name, _, _ in cases}
        if len(set(fs.values())) > 1:
            print(f"  ※ {task}：見つかった周期の一覧が版で違う → {fs}")


if __name__ == "__main__":
    main()
