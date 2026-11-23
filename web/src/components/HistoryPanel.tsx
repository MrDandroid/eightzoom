import { useEffect, useState } from "react";
import { HoleCards } from "./Cards";
import { Icon } from "./Icons";
import { eventDescription, formatAmount, streetLabel } from "../poker";
import type { HandRecord, Snapshot, Unit } from "../types";
import { Replay } from "./Replay";
import { historyPage } from "../api";

export function HandDetails({ hand, unit }: { hand: HandRecord; unit: Unit }) {
  return (
    <>
      <div className="record-overview">
        <HoleCards cards={hand.hero_cards} />
        <div>
          <span>公共牌</span>
          <strong>{hand.board.join(" ") || "翻前结束"}</strong>
          <b className={(hand.hero_net_ticks ?? 0) >= 0 ? "positive" : "negative"}>
            {hand.hero_net_ticks === null ? "未完成 · 会话已切换" : `${hand.hero_net_ticks > 0 ? "+" : ""}${formatAmount(hand.hero_net_ticks, "bb")} BB`}
          </b>
        </div>
      </div>
      <ol className="detail-events">
        {hand.events.map((event, i) => (
          <li key={`${event.id}-${i}`}>
            <span>{streetLabel(event.street)}</span>
            <p>{eventDescription(event, unit)}{(event.hero_in_hand ?? event.hero_participating) === false && <small className="observer-label"> · 你已弃牌后的行动</small>}</p>
          </li>
        ))}
      </ol>
      {hand.refunds_ticks?.some((x) => x > 0) && <div className="settlement-ledger">
        <strong>未匹配筹码返还</strong>
        {hand.refunds_ticks.map((amount, seat) => amount > 0 && <p key={seat}>{seat === 0 ? "你" : `座位 ${seat + 1}`}：{formatAmount(amount, unit)}{unit === "bb" ? " BB" : " 筹码"}</p>)}
      </div>}
      {hand.pots && <div className="settlement-ledger">
        {hand.pots.map((pot, i) => <p key={i}>{i === 0 ? "主池" : `边池 ${i}`} {formatAmount(pot.amount_ticks, unit)}{unit === "bb" ? " BB" : " 筹码"} · 抽水 {formatAmount(pot.rake_ticks ?? 0, unit)} · {pot.winners?.length ? `归属 ${pot.winners.map((seat) => seat === 0 ? "你" : `座位 ${seat + 1}`).join("、")}` : "无公开结算明细"}</p>)}
      </div>}
      <p className="dialog-footnote">
        {hand.hero_net_ticks === null ? "本手没有结算，不计作已完成牌局的盈亏。" : `本手抽水 ${formatAmount(hand.rake_ticks, unit)}${unit === "bb" ? " BB" : " 筹码"}。`}已弃牌玩家的底牌保持隐藏。
      </p>
      {hand.replayable !== undefined && <Replay hand={hand} unit={unit} />}
      {hand.policy_version && <p className="dialog-footnote">建议策略：{hand.policy_version} · 对手：{hand.opponent_version} · 会话 {hand.session_id}</p>}
    </>
  );
}
export function HistoryPanel({
  state,
  unit,
  openHand,
}: {
  state: Snapshot;
  unit: Unit;
  openHand: (hand: HandRecord) => void;
}) {
  const [tab, setTab] = useState<"history" | "live">("history");
  const [older, setOlder] = useState<HandRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [offset, setOffset] = useState(0);
  const durableSession = state.persistence?.durable ? state.persistence.session_id : undefined;
  useEffect(() => {
    if (!durableSession) return;
    let cancelled = false;
    setLoading(true);
    void historyPage(0).then((page) => {
      if (!cancelled) { setOlder(page.records); setOffset(page.records.length); setLoadError(""); }
    }).catch((e: Error) => { if (!cancelled) setLoadError(e.message); }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [durableSession]);
  const histories = [...new Map([...older, ...state.history].map((hand) => [`${hand.session_id ?? "legacy"}:${hand.hand_id}`, hand])).values()].sort((a, b) => (b.timestamp_ms ?? 0) - (a.timestamp_ms ?? 0) || b.hand_id - a.hand_id);
  const positive = state.stats.net_ticks >= 0;
  const recentEvents = [...state.events].reverse().slice(0, 40);
  const download = async () => {
    setLoadError("");
    let contents: unknown = {
      format: "eightzoom-local-practice-v1",
      exported_at: new Date().toISOString(),
      stats: state.stats,
      hands: state.history,
    };
    if (state.persistence?.durable) {
      try {
        const response = await fetch("/api/export", { cache: "no-store" });
        if (!response.ok) throw new Error("完整导出失败，请重试");
        contents = await response.json();
      } catch (e) { setLoadError(e instanceof Error ? e.message : "导出失败"); return; }
    }
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(contents, null, 2)], {
        type: "application/json",
      }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = `eightzoom-hands-${new Date().toLocaleDateString("sv-SE")}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return (
    <aside className="history-panel" aria-label="手牌记录与统计">
      <div className="panel-heading">
        <h2>手牌记录</h2>
        <button
          className="icon-button"
          title={state.persistence?.durable ? "导出所有持久记录" : "导出本次手牌记录"}
          aria-label="导出手牌记录"
          disabled={!histories.length && !state.persistence?.history_total}
          onClick={() => void download()}
        >
          <Icon name="download" size={18} />
        </button>
      </div>
      <div className="panel-tabs">
        <button
          className={tab === "history" ? "selected" : ""}
          onClick={() => setTab("history")}
        >
          最近手牌 <span>{state.persistence?.history_total ?? histories.length}</span>
        </button>
        <button
          className={tab === "live" ? "selected" : ""}
          onClick={() => setTab("live")}
        >
          本手行动
        </button>
      </div>
      <div className="history-scroll">
        {loadError && <p className="history-load-error" role="alert">{loadError}</p>}
        {tab === "history" ? (
          <>
            {!state.hand_over && (
              <div className="current-hand">
                <span>
                  <i className="live-dot" />第 {state.hand_id} 手进行中
                </span>
                <div>
                  <HoleCards
                    cards={
                      state.seats.find((s) => s.seat === state.hero_seat)?.cards
                    }
                    small
                  />
                  <p>
                    {streetLabel(state.street)}
                    <strong>
                      底池 {formatAmount(state.pot_ticks, unit)}
                      {unit === "bb" ? " BB" : ""}
                    </strong>
                  </p>
                </div>
              </div>
            )}
            {histories.length ? (
              histories.map((hand) => (
                <button
                  className="history-row"
                  key={`${hand.session_id ?? "legacy"}-${hand.hand_id}`}
                  onClick={() => openHand(hand)}
                >
                  <div className="history-row-top">
                    <span>#{hand.hand_id}</span>
                    <strong
                      className={
                        (hand.hero_net_ticks ?? 0) >= 0 ? "positive" : "negative"
                      }
                    >
                      {hand.hero_net_ticks === null ? "未完成" : <>{hand.hero_net_ticks > 0 ? "+" : ""}{formatAmount(hand.hero_net_ticks, "bb")} <small>BB</small></>}
                    </strong>
                  </div>
                  <div className="history-row-body">
                    <HoleCards cards={hand.hero_cards} small />
                    <div>
                      <span>
                        {hand.board.length === 5
                          ? "河牌结算"
                          : hand.board.length === 4
                            ? "转牌结束"
                            : hand.board.length === 3
                              ? "翻牌结束"
                              : "翻前结束"}
                      </span>
                      <p>{hand.board.join(" ") || "未发公共牌"}</p>
                    </div>
                  </div>
                </button>
              ))
            ) : (
              <div className="history-empty">
                <Icon name="history" size={30} />
                <strong>第一手，从这里开始</strong>
                <p>
                  完成一手后，可以回看
                  <br />
                  行动过程与结算结果。
                </p>
              </div>
            )}
            {state.persistence?.durable && <button className="history-load-more" disabled={loading} onClick={() => {
              setLoading(true); setLoadError("");
              void historyPage(offset).then((page) => { setOlder((hands) => [...hands, ...page.records]); setOffset((value) => value + page.records.length); if (!page.records.length) setLoadError("已载入全部持久记录"); }).catch((e: Error) => setLoadError(e.message)).finally(() => setLoading(false));
            }}>{loading ? "读取中…" : "载入更多持久记录"}</button>}
          </>
        ) : (
          <div className="live-events">
            {recentEvents.length ? (
              recentEvents.map((event, i) => (
                <div key={`${event.id}-${i}`}>
                  <small>{streetLabel(event.street)}</small>
                  <p>{eventDescription(event, unit)}</p>
                </div>
              ))
            ) : (
              <p className="muted">已发牌，等待玩家行动。</p>
            )}
          </div>
        )}
      </div>
      <div className="session-stats">
        <span>本次练习</span>
        <div className="session-profit">
          <span>净盈亏</span>
          <strong className={positive ? "positive" : "negative"}>
            {state.stats.net_ticks > 0 ? "+" : ""}
            {formatAmount(state.stats.net_ticks, "bb")}
            <small> BB</small>
          </strong>
        </div>
        <div className="stat-columns">
          <div>
            <b>{state.stats.hands}</b>
            <span>已完成手数</span>
          </div>
          <div>
            <b>
              {state.stats.hands
                ? `${Math.round((state.stats.wins / state.stats.hands) * 100)}%`
                : "—"}
            </b>
            <span>获胜手数占比</span>
          </div>
          <div>
            <b>{state.stats.fast_folds}</b>
            <span>快速弃牌</span>
          </div>
        </div>
      </div>
    </aside>
  );
}
