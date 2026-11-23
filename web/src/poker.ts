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
export function raisePresets(
  street: string, heroBet: number, toCall: number, pot: number,
  min: number, max: number, ownMax: number,
): { label: string; amount_ticks: number }[] {
  if (max <= 0 || min > max) return [];
  const sized = street.toLowerCase() === "preflop"
    ? [4, 5].map((bb) => ({ label: `${bb} BB`, amount_ticks: Math.max(min, Math.min(max, bb * 200)) }))
    : [["1/3底池", 1 / 3], ["1/2底池", 0.5], ["3/4底池", 0.75], ["底池", 1]].map(([label, fraction]) => ({
      label: String(label), amount_ticks: potRaiseTarget(heroBet, toCall, pot, Number(fraction), min, max),
    }));
  return [{ label: "最小", amount_ticks: min }, ...sized,
    { label: max < ownMax ? "有效上限" : "全下", amount_ticks: max }];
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
  event: { seat: number; action: string; amount_ticks: number; player_id?: string },
  unit: DisplayUnit,
): string {
  const identity = event.player_id?.match(/^player-(\d+)$/)?.[1];
  const who = event.seat === 0 ? "你" : identity ? `玩家 ${identity.padStart(3, "0")}` : `座位 ${event.seat + 1}`;
  const amount =
    event.amount_ticks > 0
      ? ` ${formatAmount(event.amount_ticks, unit)}${unit === "bb" ? " BB" : " 筹码"}`
      : "";
  return `${who} ${actionLabel(event.action)}${amount}`;
}
