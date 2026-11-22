import test from "node:test";
import assert from "node:assert/strict";
import { parseAmount, formatAmount, potRaiseTarget } from "./poker.ts";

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
