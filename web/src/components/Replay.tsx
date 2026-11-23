import { useState } from "react";
import { replay } from "../api";
import { formatAmount, streetLabel } from "../poker";
import type { HandRecord, Snapshot, Unit } from "../types";
import { HoleCards } from "./Cards";

export function Replay({ hand, unit }: { hand: HandRecord; unit: Unit }) {
  const [frames, setFrames] = useState<Snapshot[]>([]);
  const [index, setIndex] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [verified, setVerified] = useState(false);
  if (!hand.replayable) return <p className="dialog-footnote">旧版导入记录缺少完整输入，不能重放。</p>;
  const load = async () => {
    setBusy(true); setError("");
    try {
      const result = await replay(hand.hand_id, hand.session_id);
      setFrames(result.frames); setVerified(result.verified); setIndex(0);
    } catch (e) { setError(e instanceof Error ? e.message : "重放读取失败"); }
    finally { setBusy(false); }
  };
  const frame = frames[index];
  return <section className="replay-panel" aria-label="牌局重放">
    <div className="replay-heading">
      <strong>逐步重放</strong>
      <button className="secondary" disabled={busy} onClick={() => void load()}>{busy ? "读取中…" : frames.length ? "重新读取" : "载入重放"}</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {frame && <>
      <label htmlFor="replay-step">步骤 {index + 1} / {frames.length} · {streetLabel(frame.street)} · {verified ? "重放校验通过" : "未通过校验"}</label>
      <input id="replay-step" aria-label="重放步骤" type="range" min={0} max={frames.length - 1} value={index} onChange={(e) => setIndex(Number(e.target.value))} />
      <div className="replay-controls">
        <button className="secondary" disabled={index === 0} onClick={() => setIndex((i) => i - 1)}>上一步</button>
        <span>底池 {formatAmount(frame.pot_ticks, unit)}{unit === "bb" ? " BB" : " 筹码"}</span>
        <button className="secondary" disabled={index + 1 === frames.length} onClick={() => setIndex((i) => i + 1)}>下一步</button>
      </div>
      <p>公共牌：{frame.board.join(" ") || "尚未发出"} · {frame.hand_over ? "本手结算" : frame.to_act === 0 ? "轮到你行动" : `玩家 ${(frame.to_act ?? 0) + 1}行动`}</p>
      <div className="replay-seats">{frame.seats.map((seat) => <div key={seat.seat}>
        <span>{seat.seat === 0 ? "你" : seat.name.replace("Player ", "玩家 ")} · {seat.position}</span>
        <b>{formatAmount(seat.stack_ticks, unit)}{unit === "bb" ? " BB" : ""}</b>
        {seat.status === "folded" ? <small>已弃牌</small> : <HoleCards cards={seat.cards} hidden={!seat.cards?.length} small />}
      </div>)}</div>
      <p className="dialog-footnote">每一步仅显示当时公开的信息。摊牌牌面不会提前显示。</p>
    </>}
  </section>;
}
