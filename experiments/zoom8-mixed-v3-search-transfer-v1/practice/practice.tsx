import React, { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { PokerTable } from "eightzoom-table";
import { actionLabel, formatAmount, streetLabel } from "eightzoom-format";

async function request(path, body?) {
  const options = body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || "练习桌连接失败"), {status: response.status});
  return data;
}

function App() {
  const [s, setState] = useState(null), [paused, setPaused] = useState(false), [busy, setBusy] = useState(false);
  const [unit, setUnit] = useState("bb"), [error, setError] = useState(""), [record,setRecord] = useState(null);
  const locked = useRef(false), dialog = useRef(null);
  const load = useCallback(async () => {
    try { setState(await request("/api/state")); setError(""); }
    catch(e) { setError(e.message); }
  }, []);
  useEffect(() => { void load(); }, [load]);
  const act = useCallback(async(action, index?) => {
    if (locked.current || !s) return;
    locked.current = true; setBusy(true);
    try {
      setState(await request("/api/action", {request_id: crypto.randomUUID(), hand_id: s.hand_id, revision: s.revision, action, index}));
      setError("");
    } catch (e) {
      if(e.status===409) await load();
      else setError(e.message);
    } finally { locked.current=false; setBusy(false); }
  }, [s, load]);
  useEffect(() => {
    if (!s || paused || busy || error || record || s.hand_over || s.hero_seat===s.to_act) return;
    const timer=window.setTimeout(() => void act("step"), 330);
    return () => window.clearTimeout(timer);
  }, [s, paused, busy, error, record, act]);
  useEffect(() => { if (record) dialog.current?.showModal(); }, [record]);
  const openRecord = async(h) => {
    try { setRecord(await request("/api/replay/"+h)); }
    catch(e) { setError(e.message); }
  };
  const money = (ticks) => formatAmount(ticks,unit)+(unit==="bb"?" BB":" 筹码");
  const who = (actor, human) => actor===human ? "你" : "V3 "+String(actor+1).padStart(2,"0");
  const buttonText = o => (o.action==="raise_to"?"加到":actionLabel(o.action))+(o.amount_ticks ? " "+money(o.amount_ticks):"");
  return <div className="app-shell"><header className="app-header">
    <div className="brand"><span className="brand-mark" aria-hidden="true"><i/><i/></span><span>eightzoom</span></div>
    <span className="header-divider"/><span className="table-title">V3 练习桌</span><span className="blinds-label">1 / 2 / 4</span>
    <div className="header-right"><div className="unit-switch" aria-label="显示单位">
      {[["chips","筹码"],["bb","BB"]].map(([id,label])=><button key={id} className={unit===id?"selected":""} aria-pressed={unit===id} onClick={()=>setUnit(id)}>{label}</button>)}
    </div><button className="settings-button" aria-pressed={paused} onClick={()=>setPaused(!paused)}>{paused?"继续电脑行动":"暂停电脑行动"}</button></div>
  </header>
  {error && <div className="error-banner" role="alert">{error}<button onClick={load}>重新连接</button></div>}
  {!s ? <main className="connecting-state"><h1>正在打开练习桌</h1></main> : <>
    <main className="play-layout v3-layout"><section className="table-column">
      <div className="room-strip"><span><i className="live-dot"/>{s.policy}</span><span>8 人桌 · 抽水 5%，封顶 10 BB</span></div>
      <PokerTable state={s} unit={unit} transitioning={false}/>
      <div className="v3-actions">
        {s.hand_over ? <button className="primary" disabled={busy} onClick={()=>act("next")}>下一手</button> : <>
          <button className="v3-secondary" disabled={busy || s.seats[s.hero_seat].status==="allin"} onClick={()=>act("fast_fold")}>快速弃牌换桌</button>
          {s.to_act===s.hero_seat ? s.options.map((o,i)=><button key={i} className={"v3-action "+(o.action==="raise_to"?"raise":"")} disabled={busy} onClick={()=>act("human",i)}>{buttonText(o)}</button>)
          : <span aria-live="polite">{paused?"电脑行动已暂停":who(s.to_act,s.hero_seat)+" 正在行动"}</span>}
        </>}
      </div>
    </section><aside className="v3-history"><h2>手牌记录</h2><p>{s.stats.hands} 手 · 总净收益 {money(s.stats.net_ticks)}</p>
      {s.history.map(h=><button key={h.hand_id} onClick={()=>openRecord(h.hand_id)}><span>第 {h.hand_id} 手</span><span className={h.net_ticks>=0?"positive":"negative"}>{money(h.net_ticks)}</span></button>)}
      <h2>本手行动</h2><ol>{s.events.map(e=><li key={e.id}>{streetLabel(e.street)} · {who(e.seat,s.hero_seat)} {buttonText(e)}</li>)}</ol>
    </aside></main>
    {record && <dialog ref={dialog} className="v3-dialog" onClose={()=>setRecord(null)}>
      <div className="v3-dialog-head"><h2>第 {record.hand_id} 手</h2><button onClick={()=>dialog.current.close()}>关闭</button></div>
      <p>{record.policy} · 你的底牌 {record.hero_cards.join(" ")} · 公共牌 {record.board.join(" ")||"未发牌"}</p>
      <p>净收益 {money(record.result.hero_net_ticks)} · 抽水 {money(record.result.rake_ticks)}</p>
      <ol>{record.events.map(e=>{const d=record.decisions.find(x=>x.step===e.id); return <li key={e.id}>
        {streetLabel(e.street)} · {who(e.seat, record.hero_seat)} {buttonText(e)}
        {d && <small>{({BLUEPRINT:"基础策略",RIVER:"河牌搜索"})[d.stage]} · {d.status} · {d.support} · {(d.elapsed_us/1000).toFixed(1)} ms</small>}
      </li>})}</ol>
    </dialog>}
  </>}</div>
}
createRoot(document.getElementById("root")).render(<App/>);
