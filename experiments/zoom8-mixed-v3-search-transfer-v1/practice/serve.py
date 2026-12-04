"""Loopback practice desk; the Windows worker owns betting, options, V3 decisions and settlement."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import threading
import webbrowser
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"learning/zoom8_mccfr").is_dir())
BUILD=HERE/"runtime"
META=HERE/"model.json"
NAMES={"B":"V3 · 双人河牌搜索"}


def compact(v):
    return json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)


class Conflict(ValueError):
    pass


class Desk:
    def __init__(self, db, exe, mode):
        self.mode=mode
        self.guard=threading.RLock()
        self.db=sqlite3.connect(db,check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS hands (id INTEGER PRIMARY KEY,mode TEXT NOT NULL, source TEXT NOT NULL,
                net INTEGER, rake INTEGER);
            CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, args TEXT NOT NULL);
        """)
        if mode!="B":
            raise ValueError("仅发布 B 版河牌策略")
        self.worker=subprocess.Popen([exe,META],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                     text=True,encoding="utf8",creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.last=int(self.db.execute("SELECT coalesce(max(id),0) FROM hands").fetchone()[0])
        if self.last:
            previous=self.db.execute("SELECT mode FROM hands WHERE id=?",(self.last,)).fetchone()[0]
            if previous!=mode:
                raise ValueError("saved desk uses a different registered strategy")
        else:
            with self.db:
                self.create(1)
            self.last=1
        self.snapshot(self.load(self.last))  # verify native path before listening

    def create(self,i):
        h=dict(id=i,deck=secrets.randbits(64),coin=secrets.randbits(64),hero=(i-1)%8,
               stacks=[10000+secrets.randbelow(50001) for _ in range(8)],path=[],decisions=[])
        self.db.execute("INSERT INTO hands(id,mode,source) VALUES(?,?,?)",(i,self.mode,compact(h)))
        return h

    def load(self,i):
        row=self.db.execute("SELECT source FROM hands WHERE id=?",(i,)).fetchone()
        if not row:
            raise ValueError("找不到这手牌")
        return json.loads(row[0])

    def native(self,h,decide):
        packet={k:h[k] for k in ("deck","coin","hero","stacks","path")}
        self.worker.stdin.write(compact({**packet,"decide":decide})+"\n")
        self.worker.stdin.flush()
        line=self.worker.stdout.readline()
        if not line:
            raise RuntimeError("V3 出牌程序已退出")
        s=json.loads(line)
        if "error" in s:
            raise RuntimeError(s["error"])
        return s

    def snapshot(self,h):
        s=self.native(h,False)
        s.pop("decision")
        recent=self.db.execute("SELECT id,net,rake FROM hands WHERE net IS NOT NULL ORDER BY id DESC LIMIT 30").fetchall()
        count,net=self.db.execute("SELECT count(*),coalesce(sum(net),0) FROM hands WHERE net IS NOT NULL").fetchone()
        s.update(hand_id=h["id"],revision=len(h["path"]),table_id=h["id"],policy=NAMES[self.mode],
                 history=[dict(hand_id=i,net_ticks=n,rake_ticks=r) for i,n,r in recent],stats=dict(hands=count,net_ticks=net))
        return s

    def mutation(self,q):
        key=q["request_id"]
        if not isinstance(key,str) or not 10<=len(key)<=80:
            raise ValueError("请求标识无效")
        fingerprint=compact([q.get(k) for k in ("hand_id","revision","action","index")])
        with self.guard,self.db:
            old=self.db.execute("SELECT args FROM requests WHERE id=?",(key,)).fetchone()
            if old:
                if old[0]!=fingerprint:
                    raise Conflict("过期请求")
                return self.snapshot(self.load(self.last))
            h=self.load(self.last)
            if (h["id"],len(h["path"]))!=(q["hand_id"],q["revision"]):
                raise Conflict("牌局已更新")
            action=q["action"]
            if action not in ("human","step","fast_fold","next"):
                raise ValueError("未知动作")
            s=self.native(h,action in ("step","fast_fold"))
            if (action=="next")!=s["hand_over"]:
                raise Conflict("牌局状态已改变")
            if action=="fast_fold" and s["seats"][h["hero"]]["status"]=="allin":
                raise ValueError("你已全下，等待结算")
            while not s["hand_over"]:
                actor=s["to_act"]
                if actor==h["hero"]:
                    if action=="human":
                        idx=q.get("index")
                    elif action=="fast_fold":
                        idx=0
                    else:
                        raise Conflict("轮到你行动")
                else:
                    if action=="human":
                        raise Conflict("等待电脑行动")
                    d=s["decision"]
                    idx=d["chosen"]
                    h["decisions"].append(d)
                if type(idx) is not int or not 0<=idx<len(s["options"]):
                    raise ValueError("下注超出训练动作菜单")
                h["path"].append(idx)
                s=self.native(h,action=="fast_fold")
                if action!="fast_fold":
                    break
            result=s["result"]
            self.db.execute("UPDATE hands SET source=?,net=?,rake=? WHERE id=?",
                            (compact(h),None if not result else result["hero_net_ticks"],
                             None if not result else result["rake_ticks"],h["id"]))
            if action in ("next","fast_fold"):
                h=self.create(self.last+1)
            self.db.execute("INSERT INTO requests VALUES(?,?)",(key,fingerprint))
            snapshot=self.snapshot(h)
            self.db.commit()
            self.last=h["id"]
            return snapshot

    def replay(self,hand):
        with self.guard:
            h=self.load(hand)
            full=self.native(h,False)
            if not full["hand_over"]:
                raise ValueError("本手尚未结算")
            # All player actions, seat/position and version can be inspected after settlement.
            return dict(hand_id=hand,policy=NAMES[self.mode],events=full["events"],
                        hero_seat=h["hero"],hero_cards=full["seats"][h["hero"]]["cards"],
                        board=full["board"],decisions=h["decisions"],result=full["result"])


def service(desk,assets,port):
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,data,typ):
            self.send_response(status)
            self.send_header("Content-Type",typ)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers(); self.wfile.write(data)
        def reply(self,code,v):
            self.send(code,compact(v).encode(),"application/json;charset=utf-8")
        def allowed(self):
            expected=f"127.0.0.1:{self.server.server_port}"
            return self.headers.get("Host")==expected and self.headers.get("Origin",f"http://{expected}")==f"http://{expected}"
        def do_GET(self):
            if not self.allowed():
                return self.reply(403,{"error":"仅允许本地访问"})
            path=urlsplit(self.path).path
            try:
                if path=="/api/state":
                    with desk.guard:
                        return self.reply(200,desk.snapshot(desk.load(desk.last)))
                if path=="/api/version":
                    return self.reply(200,{"product":"eightzoom-v3-river-practice","mode":"B","seed":11})
                if path.startswith("/api/replay/"):
                    return self.reply(200,desk.replay(int(path.rsplit("/",1)[-1])))
                target={"/":HERE/"index.html","/index.html":HERE/"index.html","/practice.css":HERE/"practice.css",
                        "/practice.js":BUILD/"practice.js","/index.css":assets/"index.css",
                        "/assets/table-felt-alpha.png":assets/"assets/table-felt-alpha.png"}.get(path)
                if target is None or not target.is_file():
                    return self.reply(404,{"error":"找不到资源"})
                types={".js":"text/javascript;charset=utf-8",".css":"text/css;charset=utf-8",".html":"text/html;charset=utf-8"}
                self.send(200,target.read_bytes(),types.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            except (ValueError,KeyError) as e:
                self.reply(400,{"error":str(e)})
        def do_POST(self):
            if not self.allowed() or self.headers.get("Content-Type","").split(";")[0]!="application/json":
                return self.reply(403,{"error":"仅允许本地访问"})
            if self.path!="/api/action":
                return self.reply(404,{"error":"找不到资源"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<4096: raise ValueError("请求大小无效")
                self.reply(200,desk.mutation(json.loads(self.rfile.read(n))))
            except Conflict as e: self.reply(409,{"error":str(e)})
            except (ValueError,TypeError,KeyError) as e: self.reply(400,{"error":str(e)})
            except (RuntimeError,sqlite3.DatabaseError,BrokenPipeError) as e: self.reply(500,{"error":str(e)})
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--port",type=int,default=8782)
    args.add_argument("--store",type=Path)
    args.add_argument("--no-browser",action="store_true")
    a=args.parse_args()
    receipt=json.loads((HERE/"release.json").read_bytes()); mode=receipt["mode"]
    if mode!="B": raise ValueError("未发布练习策略")
    for fpath,expected in [(BUILD/"V3-Practice.exe",receipt["worker_sha256"]),
                           (META,receipt["model_spec_sha256"]),(BUILD/"practice.js",receipt["frontend_sha256"])]:
        with fpath.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(f"练习程序文件校验不一致 {fpath.name}")
    project_home=ROOT.parents[1] if ROOT.parent.name=="worktrees" else ROOT
    store=a.store or project_home/"practice-data"/"v3-river"/"hands.sqlite"
    store.parent.mkdir(parents=True,exist_ok=True)
    desk=Desk(store,BUILD/"V3-Practice.exe",mode)
    srv=service(desk,ROOT/"web/dist",a.port)
    url=f"http://127.0.0.1:{srv.server_port}/"
    print(url,flush=True)
    if not a.no_browser:webbrowser.open_new_tab(url)
    try:srv.serve_forever()
    finally:
        srv.server_close();desk.worker.stdin.close();desk.worker.wait(timeout=5);desk.db.close()
