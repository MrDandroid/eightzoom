"""Local Windows status window for the server's current training job."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
from queue import Queue
import sys
import threading
import tkinter as tk
from tkinter import messagebox

from connection import follow
from window import MonitorWindow


def existing_window(profile_path):
    """Keep one sampling connection when the operator double-clicks twice."""
    if sys.platform != "win32":
        return None, False
    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateMutexW
    create.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    key = hashlib.sha256(str(profile_path.resolve()).casefold().encode("utf8")).hexdigest()[:24]
    handle = create(None, False, "Local\\EightzoomMonitor-" + key)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    exists = ctypes.get_last_error() == 183
    if exists:
        user = ctypes.windll.user32
        user.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user.FindWindowW.restype = wintypes.HWND
        user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user.SetForegroundWindow.argtypes = [wintypes.HWND]
        window = user.FindWindowW(None, "服务器训练监控")
        if window:
            user.ShowWindow(window, 9)
            user.SetForegroundWindow(window)
    return handle, exists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path(__file__).with_name("profile.local.json"))
    args = parser.parse_args()
    handle, exists = existing_window(args.profile)
    try:
        if exists:
            return
        if sys.platform == "win32":
            ctypes.windll.user32.SetProcessDPIAware()
        root = tk.Tk()
        root.withdraw()
        try:
            profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
            if not all(isinstance(profile.get(k), str) and profile[k] for k in ("credential_file", "run", "host_sha256")):
                raise ValueError("incomplete profile")
            interval = profile.get("interval_seconds", 5)
            if type(interval) is not int or not 5 <= interval <= 60:
                raise ValueError("invalid interval")
        except (OSError, ValueError, TypeError, AttributeError):
            messagebox.showerror("服务器训练监控", "未能读取监控配置，请检查本机 profile.local.json。", parent=root)
            root.destroy()
            return
        events, stop = Queue(), threading.Event()
        dashboard = MonitorWindow(root, events, stop, interval=interval)
        root.title("服务器训练监控")
        root.deiconify()
        worker = threading.Thread(target=follow, args=(profile, stop, events, interval), daemon=True)
        worker.start()
        try:
            root.mainloop()
        finally:
            stop.set()
    finally:
        if handle:
            close = ctypes.windll.kernel32.CloseHandle
            close.argtypes = [wintypes.HANDLE]
            close(handle)


if __name__ == "__main__":
    main()
