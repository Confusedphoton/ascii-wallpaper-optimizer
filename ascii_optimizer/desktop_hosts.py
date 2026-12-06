"""Native desktop attachment. Qt owns drawing and playback on every platform.

Imported only by the optional desktop application; platform libraries stay lazy
so renderer-only installations do not need Qt or PyObjC.
"""

from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
import sys


class WindowsDesktop:
    """Attach a Qt window to Explorer's wallpaper WorkerW, below desktop icons."""

    def __init__(self):
        self.api = C.WinDLL("user32", use_last_error=True)
        self.worker = None
        self.progman = None
        self.enum_callback = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
        signatures = {
            "FindWindowW": ([W.LPCWSTR, W.LPCWSTR], W.HWND),
            "FindWindowExW": ([W.HWND, W.HWND, W.LPCWSTR, W.LPCWSTR], W.HWND),
            "SendMessageTimeoutW": ([W.HWND, W.UINT, C.c_size_t, C.c_ssize_t,
                                     W.UINT, W.UINT, C.POINTER(C.c_size_t)], C.c_ssize_t),
            "EnumWindows": ([self.enum_callback, W.LPARAM], W.BOOL),
            "SetParent": ([W.HWND, W.HWND], W.HWND),
            "GetParent": ([W.HWND], W.HWND),
            "IsWindow": ([W.HWND], W.BOOL),
            "SetWindowPos": ([W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT], W.BOOL),
            "MapWindowPoints": ([W.HWND, W.HWND, C.POINTER(W.POINT), W.UINT], C.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.api, name)
            function.argtypes, function.restype = arguments, result
        # Get/SetWindowLongPtr are macros mapping to the 32-bit names on x86.
        suffix = "PtrW" if C.sizeof(C.c_void_p) == 8 else "W"
        self.get_style = getattr(self.api, "GetWindowLong" + suffix)
        self.set_style = getattr(self.api, "SetWindowLong" + suffix)
        self.get_style.argtypes, self.get_style.restype = [W.HWND, C.c_int], C.c_ssize_t
        self.set_style.argtypes, self.set_style.restype = [W.HWND, C.c_int, C.c_ssize_t], C.c_ssize_t

    def _wallpaper_worker(self):
        progman = self.api.FindWindowW("Progman", None)
        if not progman:
            raise RuntimeError("Windows Explorer's desktop is unavailable. Start Explorer and try again.")
        result = C.c_size_t()
        self.api.SendMessageTimeoutW(progman, 0x052C, 0, 0, 0x0002, 1000, C.byref(result))
        workers = []

        @self.enum_callback
        def visit(window, _):
            if self.api.FindWindowExW(window, None, "SHELLDLL_DefView", None):
                worker = self.api.FindWindowExW(None, window, "WorkerW", None)
                if worker:
                    workers.append(worker)
            return True

        self.api.EnumWindows(visit, 0)
        if not workers:
            raise RuntimeError("Explorer did not expose a wallpaper WorkerW. Use --windowed to preview on this Windows build.")
        self.progman = progman
        self.worker = workers[0]
        return self.worker

    def _monitor_rect(self, screen):
        class MonitorInfo(C.Structure):
            _fields_ = [("size", W.DWORD), ("monitor", W.RECT), ("work", W.RECT),
                        ("flags", W.DWORD), ("device", W.WCHAR * 32)]

        callback_type = C.WINFUNCTYPE(W.BOOL, W.HANDLE, W.HDC, C.POINTER(W.RECT), W.LPARAM)
        self.api.GetMonitorInfoW.argtypes = [W.HANDLE, C.POINTER(MonitorInfo)]
        self.api.GetMonitorInfoW.restype = W.BOOL
        self.api.EnumDisplayMonitors.argtypes = [W.HDC, C.POINTER(W.RECT), callback_type, W.LPARAM]
        self.api.EnumDisplayMonitors.restype = W.BOOL
        matches = []

        @callback_type
        def visit(monitor, _dc, _rect, _data):
            info = MonitorInfo()
            info.size = C.sizeof(info)
            if self.api.GetMonitorInfoW(monitor, C.byref(info)) and info.device == screen.name():
                matches.append(info.monitor)
            return True

        self.api.EnumDisplayMonitors(None, None, visit, 0)
        if not matches:
            raise RuntimeError(f"Could not map Qt display {screen.name()} to a Windows monitor.")
        return matches[0]

    def attach(self, view):
        worker = self.worker
        if (not worker or not self.api.IsWindow(worker)
                or self.api.FindWindowW("Progman", None) != self.progman):
            worker = self._wallpaper_worker()
        handle = int(view.winId())
        style = self.get_style(handle, -16)
        self.set_style(handle, -16, (style | 0x40000000) & ~0x80000000)  # WS_CHILD, !WS_POPUP
        extended = self.get_style(handle, -20)
        self.set_style(handle, -20, (extended | 0x08000080 | 0x20) & ~0x00040000)
        C.set_last_error(0)
        previous = self.api.SetParent(handle, worker)
        if not previous and C.get_last_error():
            raise C.WinError(C.get_last_error())
        rect = self._monitor_rect(view.screen())
        position = W.POINT(rect.left, rect.top)
        self.api.MapWindowPoints(None, worker, C.byref(position), 1)
        if not self.api.SetWindowPos(handle, None, position.x, position.y,
                                     rect.right - rect.left, rect.bottom - rect.top,
                                     0x0010 | 0x0020 | 0x0040):  # no activate, frame changed, show
            raise C.WinError(C.get_last_error())

    def refresh(self, view):
        handle = int(view.winId())
        if not self.api.IsWindow(handle):
            # Explorer may destroy its child HWNDs during a shell restart.
            view.destroy()
            view.create()
            view.show()
            self.attach(view)
        elif (not self.worker or not self.api.IsWindow(self.worker)
              or self.api.GetParent(handle) != self.worker
              or self.api.FindWindowW("Progman", None) != self.progman):
            self.attach(view)

    def yield_focus(self):
        # attach() positions windows with SWP_NOACTIVATE, so nothing takes focus here.
        pass

    def reveal(self):
        pass


class MacDesktop:
    """A click-through NSWindow above the wallpaper and below desktop icons."""

    def __init__(self):
        try:
            import AppKit
            import Quartz
            import objc
        except ImportError as error:
            raise RuntimeError("macOS desktop mode requires the desktop extra: pip install -e '.[desktop]'") from error
        self.appkit, self.quartz, self.objc = AppKit, Quartz, objc
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    def attach(self, view):
        native_view = self.objc.objc_object(c_void_p=int(view.winId()))
        window = native_view.window()
        if window is None:
            raise RuntimeError("Qt's native macOS desktop window is unavailable.")
        a = self.appkit
        window.setLevel_(int(self.quartz.CGWindowLevelForKey(self.quartz.kCGDesktopWindowLevelKey)) + 1)
        window.setCollectionBehavior_(a.NSWindowCollectionBehaviorCanJoinAllSpaces
                                      | a.NSWindowCollectionBehaviorStationary
                                      | a.NSWindowCollectionBehaviorIgnoresCycle)
        window.setIgnoresMouseEvents_(True)
        window.setHidesOnDeactivate_(False)
        window.setCanHide_(False)
        window.orderBack_(None)

    def refresh(self, view):
        # Reapply after Space changes and Qt recreating a native surface.
        self.attach(view)

    def yield_focus(self):
        """Hand focus back to the previous app after Qt shows a wallpaper window.

        Qt activates the application whenever it shows a window, even one that
        does not accept focus. Hiding the app returns activation to whatever was
        frontmost; the wallpaper windows set canHide=False, so they stay up.
        """
        # Unconditional: the activation is still in flight when this runs, so
        # isActive() is not yet true, and hiding first also cancels it.
        self.appkit.NSApplication.sharedApplication().hide_(None)

    def reveal(self):
        """Undo yield_focus before showing the controls window."""
        self.appkit.NSApplication.sharedApplication().unhide_(None)


def desktop_host():
    if sys.platform == "win32":
        return WindowsDesktop()
    if sys.platform == "darwin":
        return MacDesktop()
    raise RuntimeError("Desktop attachment is available on Windows and macOS. Use --windowed here, or the Plasma plugin.")
