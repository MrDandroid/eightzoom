import type { Action, Config, Snapshot } from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}
async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(20000),
    cache: "no-store",
  });
  const data = await response.json();
  if (!response.ok)
    throw new ApiError(
      data.error ?? data.message ?? "请求没有完成，请重试",
      response.status,
    );
  return data as T;
}
export const getState = () => request<Snapshot>("/api/state");
export const newSession = (config: Config) =>
  request<Snapshot>("/api/session", { ...config, request_id: crypto.randomUUID() });
export const sendAction = (
  state: Snapshot,
  action: Action,
  amount_ticks?: number,
) =>
  request<Snapshot>("/api/action", {
    hand_id: state.hand_id,
    revision: state.revision,
    action,
    amount_ticks,
    request_id: crypto.randomUUID(),
  });
export const step = (state: Snapshot) =>
  request<Snapshot>("/api/step", {
    hand_id: state.hand_id,
    revision: state.revision,
    request_id: crypto.randomUUID(),
  });
export const replay = (handId: number, sessionId?: string) =>
  request<{ frames: Snapshot[]; verified: boolean }>(
    `/api/replay?hand_id=${handId}${sessionId ? `&session_id=${encodeURIComponent(sessionId)}` : ""}`,
  );
export const historyPage = (offset: number) =>
  request<{ records: import("./types").HandRecord[]; total: number }>(`/api/history?offset=${offset}&limit=50`);
