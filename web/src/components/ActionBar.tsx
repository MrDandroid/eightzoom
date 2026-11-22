import { useEffect, useRef, useState } from "react";
import {
  actionLabel,
  formatAmount,
  parseAmount,
  potRaiseTarget,
} from "../poker";
import { Icon } from "./Icons";
import type { Action, Snapshot, Unit } from "../types";

export function ActionBar({
  state,
  unit,
  busy,
  paused,
  advice,
  act,
}: {
  state: Snapshot;
  unit: Unit;
  busy: boolean;
  paused: boolean;
  advice: boolean;
  act: (action: Action, amount?: number) => void;
}) {
  const bounds = state.legal;
  const min = bounds.min_raise_to_ticks ?? 0;
  const max = bounds.max_raise_to_ticks ?? 0;
  const turn = state.to_act === state.hero_seat && !state.hand_over;
  const [input, setInput] = useState("");
  const amountRef = useRef<HTMLInputElement>(null);
  const hero = state.seats.find((s) => s.seat === state.hero_seat)!;
  useEffect(() => {
    setInput(formatAmount(min, unit).replaceAll(",", ""));
  }, [state.hand_id, state.revision, unit, min]);
  const ticks = parseAmount(input, unit);
  const valid = ticks !== null && ticks >= min && ticks <= max && max > 0;
  const allowed = turn && !busy;
  const allIn = ["allin", "all_in", "all-in"].includes(
    hero.status.toLowerCase(),
  );
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (
        (event.target as HTMLElement)?.closest(
          'input,select,textarea,button,[role="dialog"]',
        ) ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.repeat
      )
        return;
      if (document.querySelector('[role="dialog"]')) return;
      if (event.key.toLowerCase() === "f" && allowed && bounds.can_fold)
        act("fold");
      if (event.key.toLowerCase() === "c" && allowed) act("check_call");
      if (event.key.toLowerCase() === "r" && allowed && max)
        amountRef.current?.focus();
    };
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  }, [allowed, bounds.can_fold, max, act]);
  const choose = (value: number) =>
    setInput(formatAmount(value, unit).replaceAll(",", ""));
  const label = (value: number) =>
    formatAmount(value, unit) + (unit === "bb" ? " BB" : "");
  return (
    <footer className="action-dock">
      <div className="fast-fold-area">
        <button
          className="fast-fold-button"
          disabled={busy || state.hand_over || allIn}
          onClick={() => act("fast_fold")}
        >
          <Icon name="bolt" size={22} />
          快速弃牌
          <span>
            换桌 <Icon name="arrow" size={16} />
          </span>
        </button>
        <small>
          {state.hand_over
            ? "本手结束，可以开始下一手"
            : allIn
              ? "已全下，等待本手结算"
              : "弃牌后立即进入新桌"}
        </small>
      </div>
      {state.hand_over ? (
        <div className="next-hand-area">
          <div>
            <strong>这一手结束了</strong>
            <span>你可以在右侧回看手牌过程</span>
          </div>
          <button
            className="primary next-button"
            disabled={busy}
            onClick={() => act("next")}
          >
            下一手 <Icon name="arrow" />
          </button>
        </div>
      ) : (
        <>
          <div
            className={`bet-builder ${!allowed || !max ? "inactive-builder" : ""}`}
          >
            <div className="bet-presets">
              {[
                ["最小", 0],
                ["1/3底池", 1 / 3],
                ["1/2底池", 0.5],
                ["底池", 1],
                ["全下", 2],
              ].map(([text, fraction]) => (
                <button
                  key={text}
                  disabled={!allowed || !max}
                  onClick={() =>
                    choose(
                      fraction === 0
                        ? min
                        : fraction === 2
                          ? max
                          : potRaiseTarget(
                              hero.bet_ticks,
                              bounds.to_call_ticks,
                              state.pot_ticks,
                              Number(fraction),
                              min,
                              max,
                            ),
                    )
                  }
                >
                  {text}
                </button>
              ))}
            </div>
            <div className="bet-input-row">
              <div className="amount-field">
                <label htmlFor="raise-amount">
                  加注到{unit === "bb" ? " · BB" : ""}
                </label>
                <input
                  ref={amountRef}
                  id="raise-amount"
                  aria-label="加注总额"
                  inputMode="decimal"
                  value={input}
                  disabled={!allowed || !max}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && valid && allowed)
                      act("raise_to", ticks!);
                  }}
                />
              </div>
              <div className="slider-wrap">
                <input
                  type="range"
                  aria-label="加注滑杆"
                  min={min}
                  max={Math.max(min, max)}
                  step="1"
                  value={
                    ticks === null ? min : Math.max(min, Math.min(max, ticks))
                  }
                  disabled={!allowed || !max}
                  onChange={(e) => choose(Number(e.target.value))}
                />
                <div>
                  <span>{label(min)}</span>
                  <span>{label(max)}</span>
                </div>
              </div>
            </div>
            {allowed && max > 0 && !valid && (
              <span className="input-error">
                请输入 {label(min)} 至 {label(max)}，精度 0.005 BB
              </span>
            )}
          </div>
          <div className="main-actions">
            <button
              className="fold-button"
              disabled={!allowed || !bounds.can_fold}
              onClick={() => act("fold")}
            >
              弃牌<kbd>F</kbd>
            </button>
            <button
              className="call-button"
              disabled={!allowed}
              onClick={() => act("check_call")}
            >
              {bounds.can_check ? (
                "过牌"
              ) : (
                <>
                  跟注 <b>{label(bounds.to_call_ticks)}</b>
                </>
              )}
              <kbd>C</kbd>
            </button>
            <button
              className="primary raise-button"
              disabled={!allowed || !valid}
              onClick={() => act("raise_to", ticks!)}
            >
              {valid && ticks === max ? "全下" : "加注到"}
              {valid && <b>{label(ticks!)}</b>}
              <kbd>R</kbd>
            </button>
          </div>
        </>
      )}
      <div className="dock-note">
        <span>
          <i className={paused ? "paused-dot" : "live-dot"} />
          {paused
            ? "已暂停自动行动"
            : busy
              ? "正在处理…"
              : state.hand_over
                ? "已完成结算"
                : turn
                  ? "请选择你的动作"
                  : "等待其他玩家行动"}
        </span>
        <span>
          {advice && turn && state.suggestion
            ? `Teacher 建议：${state.suggestion.action === "check_call" ? (bounds.can_check ? "过牌" : "跟注") : actionLabel(state.suggestion.action)}${state.suggestion.amount_ticks ? " " + label(state.suggestion.amount_ticks) : ""}`
            : "1 / 2 / 4 · 无 Ante · 抽水 5%，封顶 5 BB"}
        </span>
      </div>
    </footer>
  );
}
