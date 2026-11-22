import { useState } from "react";
import { HoleCards } from "./Cards";
import { Icon } from "./Icons";
import { eventDescription, formatAmount, streetLabel } from "../poker";
import type { HandRecord, Snapshot, Unit } from "../types";

export function HandDetails({ hand, unit }: { hand: HandRecord; unit: Unit }) {
  return (
    <>
      <div className="record-overview">
        <HoleCards cards={hand.hero_cards} />
        <div>
          <span>公共牌</span>
          <strong>{hand.board.join(" ") || "翻前结束"}</strong>
          <b className={hand.hero_net_ticks >= 0 ? "positive" : "negative"}>
            {hand.hero_net_ticks > 0 ? "+" : ""}
            {formatAmount(hand.hero_net_ticks, "bb")} BB
          </b>
        </div>
      </div>
      <ol className="detail-events">
        {hand.events.map((event, i) => (
          <li key={`${event.id}-${i}`}>
            <span>{streetLabel(event.street)}</span>
            <p>{eventDescription(event, unit)}</p>
          </li>
        ))}
      </ol>
      <p className="dialog-footnote">
        本手抽水 {formatAmount(hand.rake_ticks, unit)}
        {unit === "bb" ? " BB" : " 筹码"}。已弃牌玩家的底牌保持隐藏。
      </p>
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
  const histories = [...state.history].sort((a, b) => b.hand_id - a.hand_id);
  const positive = state.stats.net_ticks >= 0;
  const recentEvents = [...state.events].reverse().slice(0, 40);
  const download = () => {
    const contents = {
      format: "eightzoom-local-practice-v1",
      exported_at: new Date().toISOString(),
      stats: state.stats,
      hands: state.history,
    };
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
          title="导出本次手牌记录"
          aria-label="导出手牌记录"
          disabled={!state.history.length}
          onClick={download}
        >
          <Icon name="download" size={18} />
        </button>
      </div>
      <div className="panel-tabs">
        <button
          className={tab === "history" ? "selected" : ""}
          onClick={() => setTab("history")}
        >
          最近手牌 <span>{state.history.length}</span>
        </button>
        <button
          className={tab === "live" ? "selected" : ""}
          onClick={() => setTab("live")}
        >
          本手行动
        </button>
      </div>
      <div className="history-scroll">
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
                  key={hand.hand_id}
                  onClick={() => openHand(hand)}
                >
                  <div className="history-row-top">
                    <span>#{hand.hand_id}</span>
                    <strong
                      className={
                        hand.hero_net_ticks >= 0 ? "positive" : "negative"
                      }
                    >
                      {hand.hero_net_ticks > 0 ? "+" : ""}
                      {formatAmount(hand.hero_net_ticks, "bb")}{" "}
                      <small>BB</small>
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
