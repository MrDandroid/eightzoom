const suits: Record<string, string> = { s: "♠", h: "♥", c: "♣", d: "♦" };
const names: Record<string, string> = {
  s: "黑桃",
  h: "红桃",
  c: "梅花",
  d: "方块",
};
export function Card({
  code,
  back = false,
  empty = false,
  small = false,
}: {
  code?: string;
  back?: boolean;
  empty?: boolean;
  small?: boolean;
}) {
  if (empty)
    return (
      <div
        className={`playing-card empty-card ${small ? "small-card" : ""}`}
        aria-hidden="true"
      />
    );
  if (back || !code)
    return (
      <div
        className={`playing-card card-back ${small ? "small-card" : ""}`}
        aria-label="隐藏底牌"
      >
        <span className="back-mark">8</span>
      </div>
    );
  const rank = code[0]?.toUpperCase() === "T" ? "10" : code[0]?.toUpperCase();
  const suit = code.slice(-1).toLowerCase();
  return (
    <div
      className={`playing-card suit-${suit} ${small ? "small-card" : ""}`}
      aria-label={`${names[suit] ?? ""}${rank}`}
      data-card={code}
    >
      <span className="card-corner">
        <b>{rank}</b>
        <i>{suits[suit]}</i>
      </span>
      <span className="card-suit">{suits[suit]}</span>
      <span className="card-corner inverted">
        <b>{rank}</b>
        <i>{suits[suit]}</i>
      </span>
    </div>
  );
}
export function HoleCards({
  cards,
  hidden = false,
  small = false,
}: {
  cards?: string[] | null;
  hidden?: boolean;
  small?: boolean;
}) {
  return (
    <div className={`hole-cards ${small ? "mini-cards" : ""}`}>
      <Card code={cards?.[0]} back={hidden || !cards?.length} small={small} />
      <Card code={cards?.[1]} back={hidden || !cards?.length} small={small} />
    </div>
  );
}
