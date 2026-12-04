"""Open the approved loopback practice desk. Repeated double clicks reuse the same server."""
import argparse
from contextlib import contextmanager
import json
import msvcrt
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"learning/zoom8_mccfr").is_dir())
HOME_DIR=ROOT.parents[1] if ROOT.parent.name=="worktrees" else ROOT
DATA=HOME_DIR/"practice-data"/"v3-river"
PORTS=range(8782,8792)


def running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version",timeout=.3) as r:
            version=json.load(r)
            return version=={"product":"eightzoom-v3-river-practice","mode":"B","seed":11}
    except (OSError,urllib.error.URLError,ValueError):
        return False


def available(port):
    with socket.socket() as sock:
        try: sock.bind(("127.0.0.1",port))
        except OSError: return False
        return True


@contextmanager
def launching():
    with (DATA/"launch.lock").open("a+b") as stream:
        if not stream.tell():stream.write(b"0");stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
        try: yield
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def open_desk():
    DATA.mkdir(exist_ok=True,parents=True)
    with launching():
        port=next((p for p in PORTS if running(p)),None)
        if port is None:
            port=next((p for p in PORTS if available(p)),None)
            if port is None: raise RuntimeError("本地端口 8782–8791 已被占用")
            with (DATA/"server.log").open("ab") as log:
                server=subprocess.Popen([sys.executable,HERE/"serve.py","--no-browser","--port",str(port)],
                       stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            for _ in range(240):
                if running(port):break
                if server.poll() is not None:raise RuntimeError(f"启动失败，请查看 {DATA/'server.log'}")
                time.sleep(.25)
            else:raise RuntimeError(f"启动超时，请查看 {DATA/'server.log'}")
        return f"http://127.0.0.1:{port}/"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    url=open_desk()
    print(url,flush=True)
    if not args.no_browser:webbrowser.open_new_tab(url)
