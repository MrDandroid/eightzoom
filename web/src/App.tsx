import { useEffect, useState } from "react";
import { usePractice } from "./usePractice";
import { Icon } from "./components/Icons";
import { PokerTable } from "./components/PokerTable";
import { ActionBar } from "./components/ActionBar";
import { HandDetails, HistoryPanel } from "./components/HistoryPanel";
import { Dialog, Help, Settings } from "./components/Dialogs";
import { poolLabel } from "./poker";
import type { HandRecord, Unit } from "./types";

export default function App() {
  const game = usePractice();
  const [unit, setUnit] = useState<Unit>("chips");
  const [modal, setModal] = useState<"settings" | "help" | null>(null);
  const [hand, setHand] = useState<HandRecord | null>(null);
  const [advice, setAdvice] = useState(false);
  const [transitioning, setTransitioning] = useState(false);
  const [mobileHistory, setMobileHistory] = useState(false);
  const state = game.state;
  useEffect(() => {
    if (!state) return;
    setTransitioning(true);
    const timer = window.setTimeout(() => setTransitioning(false), 450);
    return () => window.clearTimeout(timer);
  }, [state?.hand_id]);
  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <i />
            <i />
          </span>
          <span>eightzoom</span>
        </div>
        <span className="header-divider" />
        <span className="table-title">快速桌</span>
        <span className="blinds-label">1 / 2 / 4</span>
        <div className="header-right">
          <span className="local-label">
            <i className="live-dot" />
            本地练习
          </span>
          <div className="unit-switch" aria-label="显示单位">
            <button
              className={unit === "chips" ? "selected" : ""}
              aria-pressed={unit === "chips"}
              onClick={() => setUnit("chips")}
            >
              筹码
            </button>
            <button
              className={unit === "bb" ? "selected" : ""}
              aria-pressed={unit === "bb"}
              onClick={() => setUnit("bb")}
            >
              BB
            </button>
          </div>
          <button
            className="icon-button pause-control"
            title={game.paused ? "继续电脑行动" : "暂停电脑行动"}
            aria-label={game.paused ? "继续电脑行动" : "暂停电脑行动"}
            onClick={() => game.setPaused(!game.paused)}
          >
            <Icon name={game.paused ? "play" : "pause"} size={18} />
          </button>
          <button
            className="icon-button help-control"
            aria-label="使用帮助"
            onClick={() => setModal("help")}
          >
            <Icon name="help" />
          </button>
          <button
            className="settings-button"
            aria-label="设置"
            onClick={() => setModal("settings")}
            disabled={!state}
          >
            <Icon name="settings" size={17} />
            <span>设置</span>
          </button>
        </div>
      </header>
      {game.error && (
        <div className="error-banner" role="alert">
          <span>{game.error}</span>
          <button onClick={() => void game.reconnect()} disabled={game.busy}>
            重新连接
          </button>
        </div>
      )}
      {state ? (
        <>
          <main
            className={`play-layout ${mobileHistory ? "mobile-history-open" : ""}`}
          >
            <div className="table-column">
              <div className="room-strip">
                <span>
                  <i className="live-dot" />
                  {poolLabel(state.config.pool)}
                  {state.persistence?.durable && <small className="saved-status"> · 已持久保存</small>}
                </span>
                <span>
                  8 人桌 <i /> UTG 活 Straddle
                </span>
                <button
                  className="mobile-history-toggle"
                  onClick={() => setMobileHistory(!mobileHistory)}
                >
                  <Icon name="history" size={15} />
                  {mobileHistory ? "收起记录" : "手牌记录"}
                </button>
              </div>
              <PokerTable
                state={state}
                unit={unit}
                transitioning={transitioning}
              />
            </div>
            <HistoryPanel state={state} unit={unit} openHand={setHand} />
          </main>
          <ActionBar
            state={state}
            unit={unit}
            busy={game.busy || !!game.error}
            paused={game.paused}
            advice={advice}
            act={(action, amount) => void game.act(action, amount)}
          />
        </>
      ) : (
        <main className="connecting-state">
          <span className="loading-orbit" />
          <h1>{game.error ? "牌桌暂未连接" : "正在准备你的牌桌"}</h1>
          <p>
            {game.error
              ? "请保持本地练习程序运行，再尝试重新连接。"
              : "正在载入练习策略、筹码与牌局。"}
          </p>
          {game.error && (
            <button className="primary" onClick={() => void game.reconnect()}>
              重新连接
            </button>
          )}
        </main>
      )}
      {modal === "settings" && state && (
        <Settings
          config={state.config}
          speed={game.speed}
          advice={advice}
          busy={game.busy}
          close={() => setModal(null)}
          setSpeed={game.setSpeed}
          setAdvice={setAdvice}
          apply={(config) => {
            void game.reset(config);
            setModal(null);
          }}
        />
      )}
      {modal === "help" && <Help close={() => setModal(null)} />}
      {hand && (
        <Dialog
          title={`第 ${hand.hand_id} 手 · 行动记录`}
          close={() => setHand(null)}
          wide
        >
          <HandDetails hand={hand} unit={unit} />
        </Dialog>
      )}
    </div>
  );
}
