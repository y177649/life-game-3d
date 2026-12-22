"""その時の電力と使用率に合わせて、CPU の段の働き手（Pool の子プロセス）の数を調整する（idlerun.py から使う）。

5 秒ごとに nvidia-smi で GPU の使用率・クロック・電力を読み、CPU の段が実際に使った CPU 時間を測る。
90 秒ごとに「評価 = w_cpu × CPU の働き ÷ これまでの最大 + w_gpu × GPU の働き（使用率 × クロック）÷ これまでの最大」を比べ、
働き手を 1 つずつ一時停止・再開して評価が上がる向きへ動く（山登り）。下がったら戻して、しばらく留まる。
一時停止しても CPU 時間で上限を数える段（logic36_module2.py）なら、損をするのは待ち時間だけ。
働き手の仕事が終わって手が空いたら、止めていた働き手をすぐ再開する（段が終われなくなるのを防ぐ）。
記録：results/autorun/tune.log
"""
import os, subprocess, time
import psutil

SMI = ["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"]


class Tuner:
    def __init__(self, folder, w_cpu=0.6, w_gpu=0.4, window=90):
        self.log, self.w_cpu, self.w_gpu, self.window = os.path.join(folder, "tune.log"), w_cpu, w_gpu, window
        self.gpu_max = self.cpu_max = 1e-9; self.gpu = (0, 0, 0.0); self.reset(None)

    def reset(self, proc):
        self.proc, self.off, self.prev, self.d, self.hold = proc, [], None, -1, 0
        self.t0 = self.ts = time.time(); self.cpu_t = self._cpu_times(); self.gs = []; self.cs = []

    def _workers(self):
        try:
            return sorted((c for c in self.proc.children() if "--multiprocessing-fork" in " ".join(c.cmdline())), key=lambda p: p.pid) if self.proc else []
        except psutil.Error:
            return []

    def _cpu_times(self):
        out = {}
        for p in self._workers():
            try:
                t = p.cpu_times(); out[p.pid] = t.user + t.system
            except psutil.Error:
                pass
        return out

    def _read_gpu(self):
        try:
            u, c, w = subprocess.run(SMI, capture_output=True, text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW).stdout.split(",")[:3]
            self.gpu = (int(u), int(c), float(w))
        except Exception:
            self.gpu = (0, 0, 0.0)
        return self.gpu[0] / 100 * self.gpu[1]

    def _set(self, n):
        """働き手を n 個だけ動かす（pid の大きいものから止める）。Windows の一時停止は回数を数える（2 回止めたら 2 回再開しないと動かない）ので、
        状態が変わる働き手だけに suspend / resume を 1 回ずつ送る"""
        W = self._workers(); n = max(1, min(n, len(W))); want = W[n:]
        for p in W:
            try:
                if p in want and p not in self.off:
                    p.suspend()
                elif p not in want and p in self.off:
                    p.resume()
            except psutil.Error:
                pass
        self.off = want

    def reapply(self):
        """何もしない。全体の一時停止（全員に 1 回）と再開（全員に 1 回）で回数がつり合うので、調整で止めた働き手は止まったまま。
        前は、ここでもう 1 回止めていたため回数が 2 になり、調整で 1 回再開しても動かない働き手が残った（12月21日の module2d）"""

    def status(self):
        W = len(self._workers()); u, c, w = self.gpu
        return f"CPU {W - len(self.off)}/{W}・GPU {u}% {w:.0f}W" if W else f"GPU {u}% {w:.0f}W"

    def step(self):
        now = time.time()
        if now - self.ts < 5:
            return
        dt = now - self.ts; self.ts = now; g = self._read_gpu(); t = self._cpu_times()
        busy = {pid: (t[pid] - self.cpu_t.get(pid, t[pid])) / dt for pid in t}; self.cpu_t = t
        self.gs.append(g); self.cs.append(sum(busy.values()))
        W = self._workers(); offp = {p.pid for p in self.off}
        if any(b < 0.1 for pid, b in busy.items() if pid not in offp):  # 手の空いた働き手がいる（段の終わり近く）：調整しない
            if self.off:
                self._set(len(W)); self._note("手が空いた働き手がいるので全員を再開")
            self.prev = None; self.gs, self.cs, self.t0 = [], [], now; return
        if len(W) < 2 or now - self.t0 < self.window:
            return
        G, C = sum(self.gs) / len(self.gs), sum(self.cs) / len(self.cs); self.gs, self.cs, self.t0 = [], [], now
        self.gpu_max, self.cpu_max = max(self.gpu_max, G), max(self.cpu_max, C)
        n = len(W) - len(self.off); score = lambda c, g: self.w_cpu * c / self.cpu_max + self.w_gpu * g / self.gpu_max
        s = score(C, G); msg = f"働き手 {n}/{len(W)} CPU {C:.1f} 個分 GPU {self.gpu[0]}% {G:.0f} {self.gpu[2]:.1f}W 評価 {s:.3f}"
        if self.prev and s < score(*self.prev[1:]) - 0.01:  # 下がった：戻して、しばらく留まる
            self._set(self.prev[0]); self.d = -self.d; self.hold = 4; self._note(msg + f" → 下がったので {self.prev[0]} に戻す"); self.prev = None; return
        if self.hold:
            self.hold -= 1; self.prev = None; self._note(msg); return
        lo = max(2, len(W) // 3); m = n + self.d
        if not lo <= m <= len(W):
            self.d = -self.d; m = n + self.d
        self.prev = (n, C, G); self._set(m); self._note(msg + f" → {m} を試す")

    def _note(self, msg):
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")
