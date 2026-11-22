export type Unit = "chips" | "bb";
export type Action = "fold" | "check_call" | "raise_to" | "fast_fold" | "next";
export type Event = {
  id: number;
  seat: number;
  street: string;
  action: string;
  amount_ticks: number;
  text: string;
};
export type Seat = {
  seat: number;
  id: string;
  name: string;
  position: string;
  stack_ticks: number;
  bet_ticks: number;
  status: string;
  cards?: string[] | null;
};
export type HandRecord = {
  hand_id: number;
  table_id: string | number;
  hero_cards: string[];
  board: string[];
  hero_net_ticks: number;
  rake_ticks: number;
  events: Event[];
};
export type Config = { pool: string; stack_mode: string };
export type Snapshot = {
  hand_id: number;
  revision: number;
  table_id: string | number;
  hero_seat: number;
  button: number;
  street: string;
  board: string[];
  pot_ticks: number;
  to_act?: number | null;
  hand_over: boolean;
  seats: Seat[];
  legal: {
    can_fold: boolean;
    can_check: boolean;
    to_call_ticks: number;
    min_raise_to_ticks?: number | null;
    max_raise_to_ticks?: number | null;
  };
  suggestion?: {
    action: string;
    amount_ticks?: number | null;
    label: string;
  } | null;
  events: Event[];
  result?: {
    hero_net_ticks: number;
    net_ticks: number[];
    rake_ticks: number;
  } | null;
  stats: { hands: number; net_ticks: number; wins: number; fast_folds: number };
  config: Config;
  history: HandRecord[];
};
