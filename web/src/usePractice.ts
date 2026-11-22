import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "./api";
import type { Action, Config, Snapshot } from "./types";

export function usePractice() {
  const [state, setState] = useState<Snapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState(560);
  const lock = useRef(false);
  const stateRef = useRef(state);
  stateRef.current = state;
  const update = useCallback((next: Snapshot) => {
    stateRef.current = next;
    setState(next);
  }, []);
  const run = useCallback(
    async (work: (state: Snapshot | null) => Promise<Snapshot>) => {
      if (lock.current) return;
      lock.current = true;
      setBusy(true);
      setError("");
      try {
        update(await work(stateRef.current));
      } catch (e) {
        if (e instanceof api.ApiError && e.status === 409) {
          try {
            update(await api.getState());
          } catch {
            setError("连接已中断，请确认练习程序仍在运行，再点重新连接。");
          }
        } else
          setError(e instanceof Error ? e.message : "连接已中断，请重新连接。");
      } finally {
        lock.current = false;
        setBusy(false);
      }
    },
    [update],
  );
  const reconnect = useCallback(() => run(() => api.getState()), [run]);
  useEffect(() => {
    void reconnect();
  }, [reconnect]);
  const act = useCallback(
    (action: Action, amount?: number) =>
      run((s) => (s ? api.sendAction(s, action, amount) : api.getState())),
    [run],
  );
  const reset = useCallback(
    (config: Config) => run(() => api.newSession(config)),
    [run],
  );
  useEffect(() => {
    if (
      !state ||
      busy ||
      paused ||
      error ||
      state.hand_over ||
      state.to_act === state.hero_seat ||
      state.to_act == null
    )
      return;
    const handle = window.setTimeout(() => {
      void run((s) => (s ? api.step(s) : api.getState()));
    }, speed);
    return () => window.clearTimeout(handle);
  }, [state, busy, paused, speed, error, run]);
  useEffect(() => {
    const wake = () => {
      if (document.visibilityState === "visible" && !lock.current)
        void reconnect();
    };
    document.addEventListener("visibilitychange", wake);
    return () => document.removeEventListener("visibilitychange", wake);
  }, [reconnect]);
  return {
    state,
    busy,
    error,
    paused,
    speed,
    act,
    reset,
    reconnect,
    setPaused,
    setSpeed,
  };
}
