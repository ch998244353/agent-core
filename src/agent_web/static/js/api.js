// M06-L08: 统一 REST API 请求封装（零外部依赖，清晰透传 FastAPI 错误详情）

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail || `HTTP ${status}`;
  }
}

export async function extractErrorDetail(resp) {
  try {
    const data = await resp.json();
    if (data && typeof data.detail === "string") {
      return data.detail;
    }
    if (data && data.detail !== undefined) {
      return JSON.stringify(data.detail);
    }
  } catch {
    // 非 JSON 错误响应退回状态文本
  }
  return resp.statusText || `HTTP ${resp.status}`;
}

export async function requestJson(url, { method = "GET", body, signal } = {}) {
  const headers = { Accept: "application/json" };
  const init = { method, headers, signal };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(url, init);
  if (!resp.ok) {
    throw new ApiError(resp.status, await extractErrorDetail(resp));
  }
  return resp.json();
}

export const listSessions = () => requestJson("/api/sessions");

export const createSession = (sessionId = null) =>
  requestJson("/api/sessions", {
    method: "POST",
    body: sessionId ? { session_id: sessionId } : {},
  });

export const getSessionDetail = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}`);

export const deleteSession = (sid, { cancelRunning = false } = {}) =>
  requestJson(
    `/api/sessions/${encodeURIComponent(sid)}?cancel_running=${cancelRunning ? "true" : "false"}`,
    { method: "DELETE" }
  );

export const setModelSlot = (sid, model) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/model`, {
    method: "PATCH",
    body: { model },
  });

export const sendSteer = (sid, content, mode = "steering") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/steer`, {
    method: "POST",
    body: { content, mode },
  });

export const sendCancel = (sid, reason = "Cancelled by user") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/cancel`, {
    method: "POST",
    body: { reason },
  });

export const getTodos = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/todos`);

export const getTasks = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/tasks`);

export const getSkills = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/skills`);

export const getMcp = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/mcp`);

export const getMemory = (sid, { q = "", scope = "all", kind = "", includeHistory = false, limit = null } = {}) => {
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (scope && scope !== "all") params.set("scope", scope);
  if (kind) params.set("kind", kind);
  if (includeHistory) params.set("include_history", "true");
  if (limit !== null && limit !== undefined) params.set("limit", String(limit));
  const qs = params.toString();
  return requestJson(`/api/sessions/${encodeURIComponent(sid)}/memory${qs ? `?${qs}` : ""}`);
};

export const explainMemory = (sid, q = "") =>
  requestJson(
    `/api/sessions/${encodeURIComponent(sid)}/memory/explain?q=${encodeURIComponent(q)}`
  );

export const createMemoryCard = (sid, payload) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/memory`, {
    method: "POST",
    body: payload,
  });

export const deleteMemoryCard = (sid, cardId, { scope = "project", reason = "" } = {}) => {
  const params = new URLSearchParams({ scope });
  if (reason) params.set("reason", reason);
  return requestJson(
    `/api/sessions/${encodeURIComponent(sid)}/memory/${encodeURIComponent(cardId)}?${params.toString()}`,
    { method: "DELETE" }
  );
};

export const triggerDream = (sid, scope = "all") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/memory/dream`, {
    method: "POST",
    body: { scope },
  });

export const compactSession = (sid, instructions = "") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/compact`, {
    method: "POST",
    body: { instructions },
  });

export const getSessionTree = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/tree`);

export const forkSession = (sid, entryId, label = "") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/fork`, {
    method: "POST",
    body: { entry_id: entryId, label },
  });

export const rewindSession = (sid, entryId, label = "") =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/rewind`, {
    method: "POST",
    body: { entry_id: entryId, label },
  });

export const listFiles = (sid) =>
  requestJson(`/api/sessions/${encodeURIComponent(sid)}/files`);

export const getFileContent = (sid, path) =>
  requestJson(
    `/api/sessions/${encodeURIComponent(sid)}/files/content?path=${encodeURIComponent(path)}`
  );
