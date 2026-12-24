"""Windows が、窓のないプログラムを省電力の CPU（この PC では 16 個のうち 4 個）だけに寄せるのを、このプログラムについてだけ止める。PC の設定は変えない。
使い方：プログラムのはじめで fullspeed.on()。multiprocessing の子には Pool(initializer=fullspeed.on)。Windows 以外では何もしない。
動いているもの（自分で始めたものだけ）には：python fullspeed.py PID …"""
import os
import sys


def on(pid=None):
    """できたら True"""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes as W
    k = ctypes.WinDLL("kernel32", use_last_error=True); k.OpenProcess.restype = k.GetCurrentProcess.restype = W.HANDLE; k.SetProcessInformation.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]; k.CloseHandle.argtypes = [W.HANDLE]
    h = k.GetCurrentProcess() if pid is None else k.OpenProcess(0x0200, False, int(pid))           # PROCESS_SET_INFORMATION
    if not h:
        return False
    s = (ctypes.c_uint32 * 3)(1, 1, 0); ok = bool(k.SetProcessInformation(h, 4, s, 12))            # ProcessPowerThrottling：EXECUTION_SPEED を「しない」に
    if pid is not None:
        k.CloseHandle(h)
    return ok


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, on(p))
