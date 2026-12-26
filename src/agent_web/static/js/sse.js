// M06-L08: 工业级原生 fetch SSE 流式消费器
// 完整处理 UTF-8 跨块拆字 (stream: true)、CRLF/LF 换行、TCP 粘包/拆包、多行 data 合并与心跳忽略。

import { ApiError, extractErrorDetail } from "./api.js";

/**
 * 解析单个由空行分隔出的原始 SSE 文本块。
 * - 纯注释块（如 ": keep-alive"）返回 { heartbeat: true }；
 * - 标准数据帧返回 { id, event, data, rawData }。
 */
export function parseSSEBlock(rawBlock) {
  if (!rawBlock || !rawBlock.trim()) {
    return null;
  }
  const lines = rawBlock.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  let id = null;
  let event = "message";
  const dataLines = [];
  let sawComment = false;

  for (const line of lines) {
    if (!line) continue;
    if (line.startsWith(":")) {
      sawComment = true;
      continue;
    }
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "id") {
      id = value;
    } else if (field === "event") {
      event = value || "message";
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return sawComment ? { heartbeat: true } : null;
  }

  const rawData = dataLines.join("\n");
  let parsed = null;
  try {
    parsed = JSON.parse(rawData);
  } catch {
    parsed = { event, data: { raw: rawData } };
  }
  return { heartbeat: false, id, event, data: parsed, rawData };
}

/**
 * 使用原生 fetch + ReadableStream 消费 POST/GET SSE 流。
 * 返回本次流中观察到的最大 lastEventId，便于后续断线续传。
 */
export async function consumeSSE(
  url,
  { method = "POST", body, lastEventId = 0, signal, onEvent, onOpen, onHeartbeat } = {}
) {
  const headers = { Accept: "text/event-stream" };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (lastEventId && Number(lastEventId) > 0) {
    headers["Last-Event-ID"] = String(lastEventId);
  }

  const resp = await fetch(url, {
    method,
    headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });

  if (!resp.ok) {
    throw new ApiError(resp.status, await extractErrorDetail(resp));
  }
  if (!resp.body) {
    throw new Error("ReadableStream is not supported by this browser response");
  }

  onOpen?.();

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let latestId = Number(lastEventId) || 0;

  const flushBlocks = (blocks) => {
    for (const block of blocks) {
      const frame = parseSSEBlock(block);
      if (!frame) continue;
      if (frame.heartbeat) {
        onHeartbeat?.();
        continue;
      }
      if (frame.id !== null) {
        const numeric = Number(frame.id);
        if (!Number.isNaN(numeric) && numeric > latestId) {
          latestId = numeric;
        }
      }
      onEvent?.(frame.data, frame);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      // stream: true 保证被 TCP 拆开的 3 字节 UTF-8 中文先暂存，不产生乱码替换符
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      // 最后一段可能尚未收到结尾空行，必须留回蓄水池等待下一块
      buffer = blocks.pop() ?? "";
      flushBlocks(blocks);
    }
    // 冲刷解码器内部残留并处理最后可能没有尾部双换行的残帧
    buffer += decoder.decode();
    if (buffer.trim()) {
      flushBlocks([buffer]);
    }
  } finally {
    reader.releaseLock();
  }

  return latestId;
}
