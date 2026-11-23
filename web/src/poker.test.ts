import test from "node:test";
import assert from "node:assert/strict";
import { parseAmount, formatAmount, potRaiseTarget, raisePresets } from "./poker.ts";

test("entering a legal 0.005BB tick preserves exact engine precision", () => {
  assert.equal(parseAmount("2.005", "bb"), 401);
  assert.equal(parseAmount("4.01", "chips"), 401);
  assert.equal(parseAmount("2.001", "bb"), null);
  assert.equal(parseAmount("-1", "bb"), null);
  assert.equal(parseAmount("", "bb"), null);
  assert.equal(parseAmount("Infinity", "chips"), null);
});

test("a half pot raise includes the call then computes a raise-to total", () => {
  assert.equal(potRaiseTarget(100, 300, 1000, 0.5, 800, 10000), 1050);
  assert.equal(potRaiseTarget(100, 300, 1000, 0.1, 800, 10000), 800);
  assert.equal(potRaiseTarget(100, 300, 1000, 1, 800, 1200), 1200);
});

test("small odd chip payouts remain visible in either display unit", () => {
  assert.equal(formatAmount(401, "bb"), "2.005");
  assert.equal(formatAmount(-401, "chips"), "−4.01");
  assert.equal(formatAmount(0, "chips"), "0");
});

test("presets stop at the coverable target and distinguish it from our all-in", () => {
  const menu = raisePresets("turn", 0, 0, 10000, 200, 4982, 25494);
  assert.ok(menu.every((x) => x.amount_ticks >= 200 && x.amount_ticks <= 4982));
  assert.equal(menu.at(-1)?.label, "有效上限");
  assert.equal(menu.at(-1)?.amount_ticks, 4982);
  assert.equal(raisePresets("river", 0, 0, 1000, 200, 1200, 1200).at(-1)?.label, "全下");
  assert.deepEqual(raisePresets("turn", 0, 0, 1000, 0, 0, 5000), []);
});

test("preflop presets express original big blinds rather than pot fractions", () => {
  const menu = raisePresets("preflop", 0, 400, 700, 800, 20000, 20000);
  assert.ok(menu.some((x) => x.label === "4 BB" && x.amount_ticks === 800));
  assert.ok(menu.some((x) => x.label === "5 BB" && x.amount_ticks === 1000));
});
