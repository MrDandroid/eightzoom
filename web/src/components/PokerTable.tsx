import { Card, HoleCards } from "./Cards";
import { Icon } from "./Icons";
import { actionLabel, formatAmount, streetLabel } from "../poker";
import type { Snapshot, Unit } from "../types";

function Chips({
  amount,
  unit,
  center = false,
}: {
  amount: number;
  unit: Unit;
  center?: boolean;
}) {
  if (!amount) return null;
  return (
    <div className={`chip-bet ${center ? "center-chips" : ""}`}>
      <span className="chip-stack" aria-hidden="true">
        <i />
        <i />
        <i />
        <i />
      </span>
      <span>
        {formatAmount(amount, unit)}
        {unit === "bb" ? " BB" : ""}
      </span>
    </div>
  );
}

export function PokerTable({
  state,
  unit,
  transitioning,
}: {
  state: Snapshot;
  unit: Unit;
  transitioning: boolean;
}) {
  const active = state.seats.find((s) => s.seat === state.to_act);
  const street = streetLabel(state.street);
  const hero = state.seats.find((s) => s.seat === state.hero_seat);
  const shownPot = state.hand_over ? (state.accounting?.matched_ticks ?? state.pot_ticks) : state.pot_ticks;
  return (
    <section
      className={`table-stage ${transitioning ? "changing-table" : ""}`}
      aria-label="八人扑克桌"
    >
      <div className="table-meta">
        <span>
          快速桌 <b>#{state.table_id}</b>
        </span>
        <span>
          第 {state.hand_id} 手 <i />{" "}
          {state.config.stack_mode === "100" ? "100 BB" : "50–300 BB"}
        </span>
      </div>
      <div className="poker-table" key={`table-${state.hand_id}`}>
        <div className="felt-image" aria-hidden="true" />
        <div className="board-center">
          <div className="pot-label">
            底池 <strong>{formatAmount(shownPot, unit)}</strong>
            <span>{unit === "bb" ? "BB" : "筹码"}</span>
          </div>
          <div className="street-track" aria-label={`当前${street}`}>
            {["Preflop", "Flop", "Turn", "River"].map((s) => (
              <span
                key={s}
                className={
                  state.street.toLowerCase() === s.toLowerCase()
                    ? "current"
                    : ""
                }
              >
                {streetLabel(s)}
              </span>
            ))}
          </div>
          <div className="community-cards" aria-label="公共牌">
            {Array.from({ length: 5 }, (_, i) => (
              <Card
                key={`${state.hand_id}-${i}-${state.board[i] ?? "empty"}`}
                code={state.board[i]}
                empty={!state.board[i]}
              />
            ))}
          </div>
          <Chips amount={shownPot} unit={unit} center />
          <div className="felt-wordmark" aria-hidden="true">
            eightzoom
          </div>
        </div>
        {state.seats.map((player) => {
          const isHero = player.seat === state.hero_seat;
          const spot = (player.seat - state.hero_seat + 8) % 8;
          const isFolded = player.status.toLowerCase() === "folded";
          const isAllIn = ["allin", "all_in", "all-in"].includes(
            player.status.toLowerCase(),
          );
          const last = [...state.events]
            .reverse()
            .find((e) => e.seat === player.seat);
          const resultWin =
            state.result && state.result.net_ticks[player.seat] > 0;
          return (
            <div
              key={player.seat}
              className={`seat seat-${spot} ${isHero ? "hero-seat" : ""} ${state.to_act === player.seat && !state.hand_over ? "acting" : ""} ${isFolded ? "folded-seat" : ""} ${resultWin ? "winner-seat" : ""}`}
              data-seat={player.seat}
            >
              {!isFolded && (
                <HoleCards
                  cards={player.cards}
                  hidden={!player.cards?.length}
                  small={!isHero}
                />
              )}
              {isFolded && <div className="folded-label">已弃牌</div>}
              <div className="seat-plaque">
                <span className={`avatar avatar-${spot}`} aria-hidden="true">
                  {isHero ? (
                    <Icon name="user" size={23} />
                  ) : (
                    player.name.slice(-2)
                  )}
                </span>
                <div className="seat-info">
                  <span className="player-name">
                    {isHero ? "你" : player.name.replace("Player ", "玩家 ")}
                    <small>{player.position}</small>
                  </span>
                  <strong className="player-stack">
                    {formatAmount(player.stack_ticks, unit)}
                    <small>{unit === "bb" ? " BB" : ""}</small>
                  </strong>
                </div>
                {state.button === player.seat && (
                  <span className="dealer-button" aria-label="庄家">
                    D
                  </span>
                )}
              </div>
              <div className="seat-last-action">
                {isAllIn ? (
                  <b className="allin-label">ALL IN</b>
                ) : resultWin ? (
                  <b className="won-label">赢得底池</b>
                ) : !state.hand_over && state.to_act === player.seat ? (
                  "正在行动"
                ) : last ? (
                  actionLabel(last.action)
                ) : (
                  "等待行动"
                )}
              </div>
              <Chips amount={player.bet_ticks} unit={unit} />
            </div>
          );
        })}
      </div>
      <div className="table-caption" aria-live="polite">
        {state.hand_over ? (
          <>
            <span
              className={
                state.result && state.result.hero_net_ticks >= 0
                  ? "positive"
                  : "negative"
              }
            >
              本手 {state.result && state.result.hero_net_ticks > 0 ? "+" : ""}
              {formatAmount(state.result?.hero_net_ticks ?? 0, "bb")} BB
            </span>
            <span>
              已结算 · 抽水 {formatAmount(state.result?.rake_ticks ?? 0, "bb")}{" "}
              BB
            </span>
          </>
        ) : (
          <>
            <span
              className={state.to_act === state.hero_seat ? "your-turn" : ""}
            >
              {state.to_act === state.hero_seat
                ? "轮到你行动"
                : `${active?.name.replace("Player ", "玩家 ") ?? "牌桌"}正在行动`}
            </span>
            <span>
              {hero?.position} · {street}
            </span>
          </>
        )}
      </div>
      {state.hand_over && (state.result?.refunds_ticks ?? state.refunds_ticks)?.some((x) => x > 0) && (
        <div className="refund-note" role="status">
          {(state.result?.refunds_ticks ?? state.refunds_ticks)!.map((amount, seat) => amount > 0 &&
            <span key={seat}>{seat === state.hero_seat ? "你" : `玩家 ${seat + 1}`}返还未匹配筹码 {formatAmount(amount, unit)}{unit === "bb" ? " BB" : " 筹码"}</span>,
          )}
        </div>
      )}
    </section>
  );
}
