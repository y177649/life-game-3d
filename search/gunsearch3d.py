"""3次元ライフゲームのグライダー銃探索（CPU / GPU 両対応）

方法
  外側に「吸収壁」がある箱の中央にランダムな種（スープ）を置き、世代を進める。
  壁に触れたセルは毎世代消し、その数を「外へ出た数」として数える。
  グライダー銃なら、箱の中の状態が周期 p でくり返し、
  しかも周期ごとに宇宙船が壁に届いて消える（外へ出た数 > 0）。
  これを満たす種を候補として記録し、さらに大きな箱で再実行して確認する
  （壁が原因のにせ物を除くため）。

使い方
  python gunsearch3d.py --rule 4555 --workers 4          # CPU（並列）
  python gunsearch3d.py --rule 4555 --gpu cupy --batch 512 # GPU（CuPy）
  python gunsearch3d.py --rule 4555 --gpu torch --batch 512 # GPU（PyTorch）
  python gunsearch3d.py --replay results/xxx.json          # 候補を再生して詳しく確認

ルールの書き方
  Bays 式 "4555"（4〜5個で生存、5〜5個で誕生）、または "B5/S45" 形式。
"""
import argparse, json, os, sys, time
import numpy as np


# ---------------------------------------------------------------- ルール
def parse_rule(s):
    s = s.strip().upper()
    if s.startswith("B"):
        b, sv = s.split("/")
        return sorted({int(c) for c in b[1:]}), sorted({int(c) for c in sv[1:]})
    if len(s) == 4 and s.isdigit():
        el, eu, fl, fu = map(int, s)
        return list(range(fl, fu + 1)), list(range(el, eu + 1))
    raise ValueError("ルールは 4555 か B5/S45 の形で書いてください: " + s)


def rule_name(birth, survive):
    return "B" + "".join(map(str, birth)) + "/S" + "".join(map(str, survive))


# ---------------------------------------------------------------- 計算の裏方（NumPy / CuPy / PyTorch）
class Backend:
    def __init__(self, kind):
        self.kind = kind
        if kind == "numpy":
            self.xp = np
        elif kind == "cupy":
            import cupy
            self.xp = cupy
        elif kind == "torch":
            import torch
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            if self.dev == "cpu":
                print("注意: PyTorch で GPU が見つからないので CPU で動かします", flush=True)
        else:
            raise ValueError(kind)

    def asarray(self, a):
        if self.kind == "torch":
            return self.torch.as_tensor(a, device=self.dev)
        return self.xp.asarray(a)

    def tonp(self, a):
        if self.kind == "torch":
            return a.cpu().numpy()
        if self.kind == "cupy":
            return self.xp.asnumpy(a)
        return a

    def roll(self, a, s, ax):
        if self.kind == "torch":
            return self.torch.roll(a, s, ax)
        return self.xp.roll(a, s, ax)


def make_step(be, birth, survive, L):
    lut = np.zeros(2 * 27, np.uint8)
    for n in birth:
        lut[n] = 1
    for n in survive:
        lut[27 + n] = 1
    lut = be.asarray(lut)
    # 吸収壁：一番外側の1層
    shell = np.ones((L, L, L), bool)
    shell[1:-1, 1:-1, 1:-1] = False
    shell = be.asarray(shell)
    inner = be.asarray(~be.tonp(shell))

    def step(a):  # a: (B, L, L, L) uint8
        s = a
        for ax in (1, 2, 3):  # 3×3×3 の和を軸ごとに分けて計算（6回のずらし）
            s = s + be.roll(s, 1, ax) + be.roll(s, -1, ax)
        nxt = lut[(a * 27 + (s - a)).long() if be.kind == "torch" else a * 27 + (s - a)]
        escaped = (nxt * shell).sum(axis=(1, 2, 3)) if be.kind != "torch" else (nxt * shell).sum(dim=(1, 2, 3))
        nxt = nxt * inner
        return nxt, escaped

    return step


# ---------------------------------------------------------------- 種（スープ）
def make_soup(seed, S, L, density):
    rng = np.random.default_rng(seed)
    a = np.zeros((L, L, L), np.uint8)
    c = (L - S) // 2
    a[c:c + S, c:c + S, c:c + S] = rng.random((S, S, S)) < density
    return a


# ---------------------------------------------------------------- 1まとまり（バッチ）を走らせて判定
def run_batch(be, step, seeds, S, L, density, T, maxp, W):
    a = be.asarray(np.stack([make_soup(sd, S, L, density) for sd in seeds]))
    B = len(seeds)
    win = 2 * maxp + 50  # 最後のこの世代数で周期を調べる
    fp = np.zeros((win, B), np.int64)
    esc = np.zeros((win, B), np.int64)
    pop = np.zeros(B, np.int64)
    alive = np.ones(B, bool)
    w = be.asarray(W)
    cap = int(0.25 * L ** 3)
    for t in range(T):
        a, e = step(a)
        if t >= T - win:
            k = t - (T - win)
            ai = a.int() if be.kind == "torch" else a.astype(np.int64) if be.kind == "numpy" else a.astype(be.xp.int64)
            f = (ai * w).sum(axis=(1, 2, 3)) if be.kind != "torch" else (ai * w).sum(dim=(1, 2, 3))
            fp[k] = be.tonp(f)
            esc[k] = be.tonp(e)
        if t % 50 == 0:
            p = be.tonp(a.sum(axis=(1, 2, 3)) if be.kind != "torch" else a.sum(dim=(1, 2, 3)))
            alive &= (p > 0) & (p < cap)
            if not alive.any():
                break
    pop = be.tonp(a.sum(axis=(1, 2, 3)) if be.kind != "torch" else a.sum(dim=(1, 2, 3)))
    out = []
    for b in range(B):
        if not alive[b] or pop[b] == 0:
            continue
        f = fp[:, b]
        for p in range(1, maxp + 1):
            if np.array_equal(f[p:], f[:-p]):
                emitted = esc[-p:, b].sum()
                if emitted > 0:
                    out.append(dict(seed=int(seeds[b]), period=p, escaped_per_period=int(emitted),
                                    final_pop=int(pop[b])))
                break
    return out


# ---------------------------------------------------------------- 大きな箱で確かめる
def verify(birth, survive, seed, S, L, density, T, maxp):
    be = Backend("numpy")
    L2 = L + 32
    step = make_step(be, birth, survive, L2)
    W = np.random.default_rng(12345).integers(1, 2 ** 31, (L2, L2, L2))
    rng = np.random.default_rng(seed)
    soup = rng.random((S, S, S)) < density
    a = np.zeros((1, L2, L2, L2), np.uint8)
    c = (L2 - S) // 2
    a[0, c:c + S, c:c + S, c:c + S] = soup
    r = run_batch_from(be, step, a, T + 200, maxp, W)
    return r


def run_batch_from(be, step, a, T, maxp, W):
    win = 2 * maxp + 50
    fp, esc = [], []
    for t in range(T):
        a, e = step(a)
        if t >= T - win:
            fp.append(int((a[0].astype(np.int64) * W).sum()))
            esc.append(int(e[0]))
    fp = np.array(fp); esc = np.array(esc)
    for p in range(1, maxp + 1):
        if np.array_equal(fp[p:], fp[:-p]):
            return dict(period=p, escaped_per_period=int(esc[-p:].sum()), final_pop=int(a.sum()))
    return None


# ---------------------------------------------------------------- 作業者（CPU の1プロセス、または GPU）
def worker(args, wid, nworkers):
    birth, survive = parse_rule(args.rule)
    be = Backend(args.gpu or "numpy")
    L = args.box
    step = make_step(be, birth, survive, L)
    W = np.random.default_rng(12345).integers(1, 2 ** 31, (L, L, L))
    os.makedirs(args.out, exist_ok=True)
    rn = rule_name(birth, survive).replace("/", "_")
    log = os.path.join(args.out, f"log_{rn}_w{wid}.txt")
    done = 0
    t0 = time.time()
    batch_no = wid
    while args.soups == 0 or done < args.soups:
        seeds = [args.seed + batch_no * args.batch + i for i in range(args.batch)]
        batch_no += nworkers
        hits = run_batch(be, step, seeds, args.soup, L, args.density, args.gens, args.maxp, W)
        done += len(seeds)
        for h in hits:
            v = verify(birth, survive, h["seed"], args.soup, L, args.density, args.gens, args.maxp)
            h.update(rule=rule_name(birth, survive), soup=args.soup, box=L, density=args.density,
                     gens=args.gens, verified=v, ok=bool(v and v["period"] == h["period"] and v["escaped_per_period"] > 0))
            tag = "GUN" if h["ok"] else "cand"
            fn = os.path.join(args.out, f"{tag}_{rn}_seed{h['seed']}_p{h['period']}.json")
            with open(fn, "w") as f:
                json.dump(h, f, ensure_ascii=False, indent=1)
            print(f"[w{wid}] ★ {tag} seed={h['seed']} 周期={h['period']} 確認={h['ok']}", flush=True)
        rate = done / (time.time() - t0)
        with open(log, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} done={done} rate={rate:.2f}/s\n")
        if wid == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {rule_name(birth, survive)} 作業者0: {done} 個 "
                  f"({rate:.2f} 個/秒、全体はおよそ {rate * nworkers:.1f} 個/秒)", flush=True)


def replay(path):
    h = json.load(open(path))
    birth, survive = parse_rule(h["rule"])
    v = verify(birth, survive, h["seed"], h["soup"], h["box"], h["density"], h["gens"] + 1000, 400)
    print(json.dumps(h, ensure_ascii=False, indent=1))
    print("長めに再実行した結果:", v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", default="4555")
    ap.add_argument("--box", type=int, default=40, help="箱の一辺（吸収壁を含む）")
    ap.add_argument("--soup", type=int, default=8, help="種の一辺")
    ap.add_argument("--density", type=float, default=0.35)
    ap.add_argument("--gens", type=int, default=600)
    ap.add_argument("--maxp", type=int, default=120, help="調べる周期の上限")
    ap.add_argument("--batch", type=int, default=16, help="同時に走らせる種の数（GPU なら 256〜1024）")
    ap.add_argument("--workers", type=int, default=1, help="CPU の並列数")
    ap.add_argument("--soups", type=int, default=0, help="作業者ごとの種の数（0 = 止めるまで）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", choices=["cupy", "torch"], default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--replay", default=None)
    args = ap.parse_args()
    if args.replay:
        return replay(args.replay)
    print(f"ルール {rule_name(*parse_rule(args.rule))}  箱 {args.box}^3  種 {args.soup}^3  密度 {args.density}  "
          f"{args.gens} 世代  計算 {'GPU:' + args.gpu if args.gpu else 'CPU×' + str(args.workers)}", flush=True)
    if args.workers > 1 and not args.gpu:
        import multiprocessing as mp
        ps = [mp.Process(target=worker, args=(args, i, args.workers)) for i in range(args.workers)]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
    else:
        worker(args, 0, 1)


if __name__ == "__main__":
    main()
