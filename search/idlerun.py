"""空き時間だけ計算を動かす見張り役（Windows 専用）。

電源につながっていて（3 分続けて外れたときだけ「外れた」とみなす）、IDLE 秒以上キーボードとマウスの操作がないときだけ、
autorun.json の CPU の段と GPU の仕事を動かす。操作があったり電池に切り替わったりしたら、
仕事のプロセス（子も含む）をすぐ一時停止し、条件がそろったらそこから再開する。
動かしている間だけ、スリープしないよう Windows に知らせる（このプロセスが終われば元に戻る）。

  pythonw idlerun.py            # ふつうの起動（タスクスケジューラから）
  python idlerun.py --once      # 状態を 1 行出して終わる
  pythonw idlerun.py --toggle   # ワンタップの ON/OFF。ON なら電源につながっている間は操作中でも動かす

結果：results/autorun/summary.txt（短い要約）、state.json、段ごとのログ。
"""
import ctypes, json, os, re, subprocess, sys, time
from ctypes import wintypes
import psutil

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
OUT = os.environ.get("IDLERUN_OUT") or os.path.join(HERE, "results", "autorun"); os.makedirs(OUT, exist_ok=True)
CFG, STATE, SUMMARY, LOCK = os.environ.get("IDLERUN_CFG", "autorun.json"), os.path.join(OUT, "state.json"), os.path.join(OUT, "summary.txt"), os.path.join(OUT, "idlerun.pid")
PY = sys.executable.replace("pythonw.exe", "python.exe")


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class SPS(ctypes.Structure):
    _fields_ = [("AC", ctypes.c_byte), ("Flag", ctypes.c_byte), ("Pct", ctypes.c_byte), ("Saver", ctypes.c_byte), ("Life", wintypes.DWORD), ("Full", wintypes.DWORD)]


def idle_sec():
    li = LASTINPUTINFO(); li.cbSize = ctypes.sizeof(li); ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li))
    return ((ctypes.windll.kernel32.GetTickCount() - li.dwTime) & 0xFFFFFFFF) / 1000


def power():
    s = SPS(); ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)); return s.AC == 1, s.Pct & 0xFF


MODE = os.path.join(OUT, "mode.txt")  # "on"：電源につながっていれば操作中でも動かす。"auto"：空き時間だけ


def mode():
    try:
        return open(MODE).read().strip()
    except OSError:
        return "auto"


def flip():
    m = "auto" if mode() == "on" else "on"; open(MODE, "w").write(m); note(f"ワンタップで {m.upper() if m == 'on' else 'OFF（空き時間だけ）'}"); return m


def toggle():  # ワンタップの切り替え（デスクトップのショートカットから）
    m = flip()
    try:
        alive = psutil.pid_exists(int(open(LOCK).read()))
    except Exception:
        alive = False
    if not alive:
        subprocess.call(["schtasks", "/run", "/tn", "life3d-idlerun"], creationflags=subprocess.CREATE_NO_WINDOW)
    ac, pct = power()
    msg = ("計算 ON：電源につながっている間は、使っていても動きます。" + ("" if ac else "\n今は電源につながっていないので、つなぐと始まります。")) if m == "on" else "計算 OFF：PC を 10 分使わないときだけ動きます。"
    ctypes.windll.user32.MessageBeep(0x40)
    ctypes.windll.user32.MessageBoxTimeoutW(0, msg, "3D ライフの計算", 0x40 | 0x40000, 0, 2000)  # 2 秒で自動で消える


class _PPT(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


ctypes.windll.kernel32.OpenProcess.restype = wintypes.HANDLE


def unthrottle(p):  # Windows の省電力の絞り（裏のプロセスを遅くする）を、自分の仕事のプロセスだけ外す。外さないと 1 個あたり 0.15 個分しか動かなかった
    k = ctypes.windll.kernel32; s = _PPT(1, 0x1, 0)
    for q in tree(p):
        h = k.OpenProcess(0x0200 | 0x1000, False, q.pid)
        if h:
            k.SetProcessInformation(wintypes.HANDLE(h), 4, ctypes.byref(s), ctypes.sizeof(s)); k.CloseHandle(wintypes.HANDLE(h))


def awake(on):  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x1 if on else 0))


def load(p, d):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return d


def save(p, o):
    json.dump(o, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(p + ".tmp", p)


def note(msg):
    line = time.strftime("%m-%d %H:%M ") + msg
    L = open(SUMMARY, encoding="utf-8").read().splitlines() if os.path.exists(SUMMARY) else []
    open(SUMMARY, "w", encoding="utf-8").write("\n".join((L + [line])[-40:]) + "\n")


def tree(p):
    try:
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return []


def setstate(p, run):
    for q in tree(p):
        try:
            q.resume() if run else q.suspend()
        except psutil.Error:
            pass


def start(cmd, env, log):
    e = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", **{k: str(v) for k, v in env.items()})
    f = open(log, "a", encoding="utf-8"); f.write(time.strftime("\n=== %m-%d %H:%M start ") + " ".join(cmd) + "\n"); f.flush()
    p = subprocess.Popen([PY if c == "python" else c for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=e, cwd=HERE,
                         creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW)
    return psutil.Process(p.pid), p


def tail(log, n=3):
    try:
        L = [x for x in open(log, encoding="utf-8", errors="replace").read().splitlines() if x.strip()]
        return " / ".join(x[:160] for x in L[-n:])
    except Exception:
        return ""


def main():
    if os.path.exists(LOCK):
        try:
            old = int(open(LOCK).read())
            if psutil.pid_exists(old) and "python" in psutil.Process(old).name().lower() and old != os.getpid():
                return
        except Exception:
            pass
    open(LOCK, "w").write(str(os.getpid()))
    st = load(STATE, {"done": {}, "gpu_n": 0, "run_sec": 0})
    for pid, ct in st.pop("pids", []):  # 前の見張り役が残した自分の仕事だけを片付ける
        try:
            p = psutil.Process(pid)
            if abs(p.create_time() - ct) < 1:
                for q in tree(p)[::-1]:
                    q.kill()
        except psutil.Error:
            pass
    cpu = gpu = None; running = False; last = time.time(); beat = 0; gfail = 0; ac_seen = -1e9; unth = 0
    try:
        from idletray import Tray
        tray = Tray(OUT, flip)
    except Exception as e:
        tray = None; note(f"通知領域のアイコンを出せなかった: {e!r}")
    from idletune import Tuner
    tune = Tuner(OUT)
    note("見張り役を起動")
    while True:
        cfg = load(CFG, {}); idle, (ac, pct) = idle_sec(), power()
        if ac:  # 純正でないアダプターは数秒ごとに外れたと出るので、続けて ac_grace 秒外れたときだけ「電源なし」とする
            ac_seen = time.time()
        ac = time.time() - ac_seen < cfg.get("ac_grace", 180)
        ok = (ac or not cfg.get("need_ac", True)) and (mode() == "on" or idle >= cfg.get("idle_sec", 600))
        now = time.time()
        if running:
            st["run_sec"] += now - last
        last = now
        if ok:
            if cpu is None:  # 次の段を選ぶ
                for s in cfg.get("cpu", []):
                    if s["name"] in st["done"]:
                        continue
                    need = s.get("when")
                    if need and st["done"].get(need[1:]) != need[0]:
                        if need[1:] in st["done"]:
                            st["done"][s["name"]] = "skip"; save(STATE, st)
                        continue
                    log = os.path.join(OUT, s["name"] + ".log"); cpu = (s, log) + start(s["cmd"], s.get("env", {}), log)
                    note(f"開始 {s['name']}"); tune.reset(cpu[2]); break
            if gpu is None and cfg.get("gpu") and gfail < 3:
                g = cfg["gpu"]; st["gpu_n"] += 1; seed = g.get("seed0", 20261300) + st["gpu_n"]
                cmd = [c.replace("{seed}", str(seed)) for c in g["cmd"]]
                log = os.path.join(OUT, "gpu.log"); gpu = (g, log) + start(cmd, g.get("env", {}), log) + (now,)
            pids = [[j[2].pid, j[2].create_time()] for j in (cpu, gpu) if j]
            if pids != st.get("pids"):
                st["pids"] = pids; save(STATE, st)
            if not running:
                for j in (cpu, gpu):
                    j and setstate(j[2], True)
                tune.reapply(); awake(True); running = True
        elif running:
            for j in (cpu, gpu):
                j and setstate(j[2], False)
            awake(False); running = False
        if running and now - unth > 30:  # 新しくできた子プロセスにも
            unth = now
            for j in (cpu, gpu):
                j and unthrottle(j[2])
        if running and cpu:
            tune.step()
        if cpu and cpu[3].poll() is not None:  # 段が終わった
            s, log = cpu[0], cpu[1]; text = open(log, encoding="utf-8", errors="replace").read()
            text = text[text.rfind("=== "):]
            r = "+" if re.search(s.get("pass", "$^"), text) else "-"
            st["done"][s["name"]] = r; save(STATE, st)
            note(f"終了 {s['name']} {'合格' if r == '+' else '不合格'} 終了コード {cpu[3].returncode}: {tail(log)}"); cpu = None; tune.reset(None)
        if gpu and gpu[3].poll() is not None:
            gfail = gfail + 1 if now - gpu[4] < 120 else 0
            note(f"GPU の仕事が終わった（{gpu[3].returncode}）: {tail(gpu[1], 2)}" + ("。3 回続けてすぐ落ちたので止める" if gfail >= 3 else "")); gpu = None
        if now - beat > 3600:  # 1 時間に 1 回、状態を残す
            beat = now; st["last"] = time.strftime("%m-%d %H:%M"); st["ac"] = ac; st["battery"] = pct
            st["cpu_stage"] = cpu[0]["name"] if cpu else None; st["running"] = running; save(STATE, st)
        if tray:
            on = mode() == "on"; key = ("on" if running else "wait") if on else ("auto" if running else "off")
            label = {"on": "ON・計算中", "wait": "ON・電源待ち", "auto": "OFF・空き時間で計算中", "off": "OFF・待機中（空き時間だけ動く）"}[key]
            tray.set(key, f"3D ライフ：{label}\n段 {cpu[0]['name'] if cpu else 'なし'}・電池 {pct}%\n{tune.status()}\nクリックで ON/OFF")
        time.sleep(1 if running else 2)


if __name__ == "__main__":
    if "--toggle" in sys.argv:
        toggle()
    elif "--once" in sys.argv:
        ac, pct = power(); st = load(STATE, {})
        print(f"モード {mode()}, 操作なし {idle_sec():.0f} 秒, 電源 {'あり' if ac else 'なし'} {pct}%, 動かした時間 {st.get('run_sec', 0) / 3600:.1f} 時間, 段 {st.get('done')}")
    else:
        try:
            main()
        except Exception as e:
            note(f"見張り役が落ちた: {e!r}"); raise
