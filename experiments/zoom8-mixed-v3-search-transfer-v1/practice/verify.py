"""Verify the released backend on previously published development boards, independent of training."""
import argparse
import json
from pathlib import Path
import tempfile
import uuid
from serve import BUILD, ROOT, Desk, Conflict


def mix(x):
    mask=(1<<64)-1
    x=(x+0x9e3779b97f4a7c15)&mask
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
    x=((x^(x>>27))*0x94d049bb133111eb)&mask
    return x^(x>>31)


def verify(mode, dest):
    evidence={"mode":mode,"seed":11,"archived_states":[],"finished":[]}
    generate=ROOT/"experiments/generated"
    with tempfile.TemporaryDirectory() as temp:
        db=Path(temp)/"isolation.sqlite"
        desk=Desk(db,BUILD/"V3-Practice.exe",mode)
        try:
            for phase,folder,events in [
                ("TURN","zoom8-mixed-v3-turn-search-10s-v1","dev-runs"),
                ("RIVER","zoom8-mixed-v3-river-search-5s-v1","dev-final-audit"),
            ]:
                base=generate/folder
                dev=json.loads((base/"dev.json").read_bytes())
                with (base/events/"seed-11"/"decisions.jsonl").open() as f:
                    rows=[json.loads(next(f)) for _ in range(10)]
                for r in rows:
                    human=(r["hero"]+1)%8
                    packet=dict(deck=mix(dev["deck_seed"]^mix(r["cluster"])),coin=221,human=human,hero=human,
                                stacks=r["stacks"],path=r["public_path"])
                    s=desk.native(packet,True); d=s["decision"]
                    expected="BLUEPRINT" if phase=="TURN" else phase
                    assert (d["seat"],d["bucket"],d["key"],d["stage"])==(r["hero"],r["bucket"],r["key"],expected)
                    assert s["pot_ticks"]==r["pot_ticks"] and len(s["options"])==len(r["menu"])
                    assert s["seats"][human]["cards"] and sum(bool(v["cards"]) for v in s["seats"])==1
                    assert 0<=d["chosen"]<len(s["options"])
                evidence["archived_states"].append({"street":phase,"tested":len(rows),"stage":expected})
            def mutate(s,action,index=None):
                return desk.mutation(dict(request_id=str(uuid.uuid4()),hand_id=s["hand_id"],
                                          revision=s["revision"],action=action,index=index))
            s=desk.snapshot(desk.load(desk.last))
            for i in range(8):
                assert s["hero_seat"]==i
                for _ in range(256):
                    if s["hand_over"]: break
                    assert not ({"deck","coin","decisions","path"} & set(s))
                    assert sum(bool(v["cards"]) for v in s["seats"])==1
                    if s["to_act"]==s["hero_seat"]:
                        idx=next(j for j,a in enumerate(s["options"]) if a["action"] in ("check","call"))
                        s=mutate(s,"human",idx)
                    else:
                        s=mutate(s,"step")
                assert s["hand_over"]
                rec=desk.replay(s["hand_id"])
                assert sum(rec["result"]["net_ticks"])+rec["result"]["rake_ticks"]==0
                bot_actions=[ev for ev in rec["events"] if ev["seat"]!=i]
                assert len(bot_actions)==len(rec["decisions"])
                assert all(ev["seat"]==d["seat"] and ev["id"]==d["step"] for ev,d in zip(bot_actions,rec["decisions"]))
                evidence["finished"].append({"hand":s["hand_id"],"hero":i,"actions":len(rec["events"]),"bots":len(bot_actions)})
                s=mutate(s,"next")
            q=dict(request_id=str(uuid.uuid4()),hand_id=s["hand_id"],revision=s["revision"],action="fast_fold")
            after=desk.mutation(q)
            assert after["hand_id"]==s["hand_id"]+1 and desk.mutation(q)==after
            try: desk.mutation({**q,"request_id":str(uuid.uuid4())})
            except Conflict: pass
            else: raise AssertionError("stale cross-window action accepted")
            evidence["quick_fold_replay"]=desk.replay(s["hand_id"])["hand_id"]
        finally:
            desk.worker.stdin.close();desk.worker.wait(timeout=10);desk.db.close()
        restored=Desk(db,BUILD/"V3-Practice.exe",mode)
        try:
            assert restored.snapshot(restored.load(restored.last))==after
            evidence["restored_at_hand"]=restored.last
        finally:
            restored.worker.stdin.close();restored.worker.wait(timeout=10);restored.db.close()
    if dest:
        dest.write_text(json.dumps(evidence,indent=2),encoding="utf8")
    print(json.dumps(evidence))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=("B",),default="B")
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    verify(a.mode,a.out)
