"""タスクバーの通知領域のアイコン（idlerun.py から使う。ctypes だけで、追加のインストールは要らない）。

色：緑＝ON で計算中、橙＝ON で電源待ち、青＝OFF（空き時間だけ）で計算中、灰＝OFF で待機中。
左クリックで ON と OFF を切り替える。マウスを乗せると状態が出る。
"""
import ctypes, os, threading
from ctypes import wintypes as W

u32, sh32, k32 = ctypes.windll.user32, ctypes.windll.shell32, ctypes.windll.kernel32
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
u32.DefWindowProcW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]; u32.DefWindowProcW.restype = LRESULT
u32.CreateWindowExW.restype = W.HWND
u32.CreateWindowExW.argtypes = [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID]
u32.LoadImageW.restype = W.HANDLE
u32.LoadImageW.argtypes = [W.HINSTANCE, W.LPCWSTR, W.UINT, ctypes.c_int, ctypes.c_int, W.UINT]
k32.GetModuleHandleW.restype = W.HMODULE


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", W.UINT), ("style", W.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", W.HINSTANCE), ("hIcon", W.HICON), ("hCursor", W.HANDLE), ("hbrBackground", W.HBRUSH), ("lpszMenuName", W.LPCWSTR),
                ("lpszClassName", W.LPCWSTR), ("hIconSm", W.HICON)]


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [("cbSize", W.DWORD), ("hWnd", W.HWND), ("uID", W.UINT), ("uFlags", W.UINT), ("uCallbackMessage", W.UINT), ("hIcon", W.HICON),
                ("szTip", W.WCHAR * 128), ("dwState", W.DWORD), ("dwStateMask", W.DWORD), ("szInfo", W.WCHAR * 256), ("uVersion", W.UINT),
                ("szInfoTitle", W.WCHAR * 64), ("dwInfoFlags", W.DWORD), ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", W.HICON)]


sh32.Shell_NotifyIconW.argtypes = [W.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
COLORS = {"on": (40, 190, 70), "wait": (245, 150, 30), "auto": (50, 120, 230), "off": (140, 140, 140)}
CB = 0x8000 + 1  # WM_APP + 1


class Tray:
    def __init__(self, folder, on_click):
        self.folder, self.on_click, self.icons, self.hwnd = folder, on_click, {}, None
        self.key, self.tip = "off", "3D ライフの計算"; self.ready = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start(); self.ready.wait(5)

    def _icon(self, key):
        if key not in self.icons:
            from PIL import Image, ImageDraw
            p = os.path.join(self.folder, f"tray_{key}.ico"); im = Image.new("RGBA", (64, 64), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
            d.ellipse((4, 4, 60, 60), fill=COLORS[key] + (255,), outline=(255, 255, 255, 255), width=4); im.save(p, sizes=[(16, 16), (32, 32)])
            self.icons[key] = u32.LoadImageW(None, p, 1, 0, 0, 0x10 | 0x40)  # IMAGE_ICON, LR_LOADFROMFILE | LR_DEFAULTSIZE
        return self.icons[key]

    def _nid(self):
        n = NOTIFYICONDATAW(); n.cbSize = ctypes.sizeof(n); n.hWnd = self.hwnd; n.uID = 1; n.uFlags = 0x1 | 0x2 | 0x4
        n.uCallbackMessage = CB; n.hIcon = self._icon(self.key); n.szTip = self.tip[:127]; return n

    def set(self, key, tip):
        if (key, tip) != (self.key, self.tip) and self.hwnd:
            self.key, self.tip = key, tip; sh32.Shell_NotifyIconW(1, ctypes.byref(self._nid()))  # NIM_MODIFY

    def _proc(self, hwnd, msg, wp, lp):
        if msg == CB and lp == 0x202:  # 左ボタンを離した
            try:
                self.on_click()
            except Exception:
                pass
            return 0
        if msg == self.recreate:  # エクスプローラーが再起動したら付け直す
            sh32.Shell_NotifyIconW(0, ctypes.byref(self._nid())); return 0
        return u32.DefWindowProcW(hwnd, msg, wp, lp)

    def _loop(self):
        self._wp = WNDPROC(self._proc); hinst = k32.GetModuleHandleW(None); self.recreate = u32.RegisterWindowMessageW("TaskbarCreated")
        wc = WNDCLASSEXW(); wc.cbSize = ctypes.sizeof(wc); wc.lpfnWndProc = self._wp; wc.hInstance = hinst; wc.lpszClassName = "Life3dIdleTray"
        u32.RegisterClassExW(ctypes.byref(wc))
        self.hwnd = u32.CreateWindowExW(0, "Life3dIdleTray", "Life3dIdleTray", 0, 0, 0, 0, 0, None, None, hinst, None)
        sh32.Shell_NotifyIconW(0, ctypes.byref(self._nid())); self.ready.set()  # NIM_ADD
        msg = W.MSG()
        while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            u32.TranslateMessage(ctypes.byref(msg)); u32.DispatchMessageW(ctypes.byref(msg))

    def remove(self):
        if self.hwnd:
            sh32.Shell_NotifyIconW(2, ctypes.byref(self._nid()))  # NIM_DELETE
