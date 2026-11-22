export type DisplayUnit = "chips" | "bb";
export function parseAmount(value: string, unit: DisplayUnit): number | null {
  if (!value.trim() || !/^\d+(\.\d+)?$/.test(value.trim())) return null;
  const raw = Number(value) * (unit === "bb" ? 200 : 100);
  const ticks = Math.round(raw);
  return Number.isSafeInteger(ticks) &&
    ticks >= 0 &&
    Math.abs(raw - ticks) < 1e-7
    ? ticks
    : null;
}
export function formatAmount(ticks: number, unit: DisplayUnit): string {
  const value = Math.abs(ticks) / (unit === "bb" ? 200 : 100);
  return (
    (ticks < 0 ? "−" : "") +
    value.toLocaleString("en-US", {
      maximumFractionDigits: unit === "bb" ? 3 : 2,
    })
  );
}
export function potRaiseTarget(
  heroBet: number,
  toCall: number,
  pot: number,
  fraction: number,
  min: number,
  max: number,
): number {
  return Math.max(
    min,
    Math.min(max, Math.round(heroBet + toCall + fraction * (pot + toCall))),
  );
}
export const streetLabel = (street: string): string =>
  ({ preflop: "翻前", flop: "翻牌", turn: "转牌", river: "河牌" })[
    street.toLowerCase()
  ] ?? street;
export const poolLabel = (pool: string): string =>
  ({
    mixed: "混合玩家",
    tight: "紧手玩家",
    loose: "松手玩家",
    pressure: "高压玩家",
    "self-play": "基础策略",
  })[pool] ?? pool;
export const actionLabel = (kind: string): string =>
  ({
    fold: "弃牌",
    fast_fold: "快速弃牌",
    check: "过牌",
    call: "跟注",
    check_call: "过牌 / 跟注",
    raise: "加注",
    raise_to: "加注",
    bet: "下注",
    all_in: "全下",
    post: "支付盲注",
    post_sb: "小盲",
    post_bb: "大盲",
    straddle: "Straddle",
  })[kind.toLowerCase()] ?? kind;
export function eventDescription(
  event: { seat: number; action: string; amount_ticks: number },
  unit: DisplayUnit,
): string {
  const who = event.seat === 0 ? "你" : `玩家 ${event.seat + 1}`;
  const amount =
    event.amount_ticks > 0
      ? ` ${formatAmount(event.amount_ticks, unit)}${unit === "bb" ? " BB" : " 筹码"}`
      : "";
  return `${who} ${actionLabel(event.action)}${amount}`;
}
