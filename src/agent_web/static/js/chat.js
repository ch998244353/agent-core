// M06-L08: 左栏多会话管理 + 中栏实时流式对话、安全 Markdown、思考链、工具卡片与嵌入式审批

import {
  compactSession,
  createSession,
  deleteSession,
  getSessionDetail,
  listSessions,
  sendCancel,
  sendSteer,
  setModelSlot,
} from "./api.js";
import { consumeSSE } from "./sse.js";

/** 严格 HTML 实体转义（所有不可信用户输入、模型输出与工具文本的 XSS 第一道防线）。 */
export function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** 校验链接协议白名单，彻底拦截 javascript: / data: / vbscript: 等 XSS 载荷。 */
export function isSafeHref(rawUrl) {
  const trimmed = String(rawUrl ?? "").trim();
  return /^https?:\/\//i.test(trimmed) || trimmed.startsWith("/");
}

function renderInlineMarkdown(escapedLine) {
  const codeTokens = [];
  let line = escapedLine.replace(/`([^`]+)`/g, (_m, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  line = line.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, label, url) => {
    const unescapedUrl = url.replace(/&amp;/g, "&");
    if (!isSafeHref(unescapedUrl)) {
      return `${label} (${url})`;
    }
    return `<a href="${escapeHtml(unescapedUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });
  line = line.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  line = line.replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");

  return line.replace(/\u0000CODE(\d+)\u0000/g, (_m, idx) => codeTokens[Number(idx)] ?? "");
}

function renderMarkdownBlocks(rawText) {
  const lines = escapeHtml(rawText).split("\n");
  const out = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      closeLists();
      continue;
    }
    const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      closeLists();
      const level = heading[1].length;
      out.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
      continue;
    }
    const ul = trimmed.match(/^[-*]\s+(.+)$/);
    if (ul) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${renderInlineMarkdown(ul[1])}</li>`);
      continue;
    }
    const ol = trimmed.match(/^\d+\.\s+(.+)$/);
    if (ol) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${renderInlineMarkdown(ol[1])}</li>`);
      continue;
    }
    const quote = trimmed.match(/^&gt;\s?(.*)$/);
    if (quote) {
      closeLists();
      out.push(`<blockquote>${renderInlineMarkdown(quote[1])}</blockquote>`);
      continue;
    }
    closeLists();
    out.push(`<p>${renderInlineMarkdown(line)}</p>`);
  }
  closeLists();
  return out.join("");
}

/** 安全轻量 Markdown 渲染：先抽离围栏代码块并全部 escapeHtml，再做白名单标签替换。 */
export function renderMarkdown(rawMarkdown) {
  const src = String(rawMarkdown ?? "").replace(/\r\n/g, "\n");
  const fenceRegex = /```([A-Za-z0-9_+-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let html = "";
  let match;

  while ((match = fenceRegex.exec(src)) !== null) {
    if (match.index > lastIndex) {
      html += renderMarkdownBlocks(src.slice(lastIndex, match.index));
    }
    const lang = escapeHtml(match[1] || "code");
    const code = escapeHtml(match[2]);
    html += `<div class="code-wrap"><div class="code-head"><span>${lang}</span><button type="button" class="copy-btn">复制</button></div><pre><code>${code}</code></pre></div>`;
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < src.length) {
    html += renderMarkdownBlocks(src.slice(lastIndex));
  }
  return html;
}

const STATUS_LABELS = {
  idle: "空闲",
  running: "生成中",
  awaiting_approval: "待审批",
};

export function createChatController({ onSessionSelected, onStreamEvent, onStageToggle } = {}) {
  const els = {
    sidebar: document.getElementById("sidebar"),
    toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
    newSessionBtn: document.getElementById("new-session-btn"),
    sessionList: document.getElementById("session-list"),
    sessionTitle: document.getElementById("current-session-title"),
    statusBadge: document.getElementById("status-badge"),
    sseIndicator: document.getElementById("sse-indicator"),
    tokenUsage: document.getElementById("token-usage"),
    compactBtn: document.getElementById("compact-btn"),
    modelSelect: document.getElementById("model-select"),
    toggleStageBtn: document.getElementById("toggle-stage-btn"),
    closeStageBtn: document.getElementById("close-stage-btn"),
    stagePane: document.getElementById("stage-pane"),
    stageResizer: document.getElementById("stage-resizer"),
    chatScroll: document.getElementById("chat-scroll"),
    chatMessages: document.getElementById("chat-messages"),
    composerForm: document.getElementById("composer-form"),
    composerInput: document.getElementById("composer-input"),
    composerHint: document.getElementById("composer-hint"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
  };

  const state = {
    sessionId: null,
    status: "idle",
    sessions: [],
    lastEventId: 0,
    streamAbort: null,
    activeBubble: null,
    stageOpen: false,
  };

  function scrollToBottom() {
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  }

  function setSseState(mode, label) {
    els.sseIndicator.className = `sse-indicator sse-${mode}`;
    const span = els.sseIndicator.querySelector(".sse-label");
    if (span) span.textContent = label;
  }

  function setStatus(status) {
    state.status = status;
    els.statusBadge.className = `status-badge status-${status}`;
    els.statusBadge.textContent = STATUS_LABELS[status] || status;

    if (status === "running") {
      els.composerInput.disabled = false;
      els.composerInput.placeholder = "运行中可随时输入中途插话 (Steering)，按 Enter 投递...";
      els.sendBtn.disabled = false;
      els.sendBtn.textContent = "中途插话";
      els.stopBtn.classList.remove("hidden");
      els.composerHint.textContent = "运行中 · 输入即中途插话，点停止中止回合";
    } else if (status === "awaiting_approval") {
      els.composerInput.disabled = true;
      els.composerInput.placeholder = "请先在上方审批卡片中点击「批准」或「拒绝」...";
      els.sendBtn.disabled = true;
      els.sendBtn.textContent = "等待审批";
      els.stopBtn.classList.add("hidden");
      els.composerHint.textContent = "暂停等待审批 · 刷新页面不会丢失";
    } else {
      els.composerInput.disabled = false;
      els.composerInput.placeholder = "输入消息（Enter 发送，Shift+Enter 换行）...";
      els.sendBtn.disabled = false;
      els.sendBtn.textContent = "发送";
      els.stopBtn.classList.add("hidden");
      els.composerHint.textContent = "空闲 · 就绪";
    }
  }

  function updateTokenBar(usage, contextBudget = null) {
    if (contextBudget && typeof contextBudget.fill_ratio === "number") {
      const pct = Math.round(contextBudget.fill_ratio * 100);
      els.tokenUsage.textContent = `上下文: ${contextBudget.total_estimated_tokens || 0}/${contextBudget.usable_tokens || 0} (${pct}%)`;
      return;
    }
    if (!usage) return;
    const total = usage.total_tokens ?? (usage.input_tokens || 0) + (usage.output_tokens || 0);
    els.tokenUsage.textContent = `Tokens: ${total} (入 ${usage.input_tokens || 0} / 出 ${usage.output_tokens || 0})`;
  }

  function clearEmptyState() {
    const empty = els.chatMessages.querySelector(".empty-state");
    if (empty) empty.remove();
  }

  function appendUserBubble(text) {
    clearEmptyState();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    els.chatMessages.appendChild(wrap);
    scrollToBottom();
  }

  function createAssistantBubble() {
    clearEmptyState();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";
    wrap.innerHTML = `<div class="msg-assistant-header"><span>助手</span></div>`;

    const thinkingBox = document.createElement("details");
    thinkingBox.className = "thinking-box hidden";
    thinkingBox.open = true;
    const thinkingSummary = document.createElement("summary");
    thinkingSummary.textContent = "思考过程...";
    const thinkingContent = document.createElement("div");
    thinkingContent.className = "thinking-content";
    thinkingBox.append(thinkingSummary, thinkingContent);

    const toolList = document.createElement("div");
    toolList.className = "tool-list";

    const mdEl = document.createElement("div");
    mdEl.className = "msg-markdown";

    wrap.append(thinkingBox, toolList, mdEl);
    els.chatMessages.appendChild(wrap);
    scrollToBottom();

    return {
      el: wrap,
      thinkingBox,
      thinkingSummary,
      thinkingContent,
      thinkingRaw: "",
      thinkingStartedAt: null,
      toolList,
      toolCards: new Map(),
      mdEl,
      textRaw: "",
    };
  }

  function ensureAssistantBubble() {
    if (!state.activeBubble) {
      state.activeBubble = createAssistantBubble();
    }
    return state.activeBubble;
  }

  function appendThinking(bubble, delta) {
    if (!delta) return;
    if (bubble.thinkingStartedAt === null) {
      bubble.thinkingStartedAt = performance.now();
    }
    bubble.thinkingBox.classList.remove("hidden");
    bubble.thinkingRaw += delta;
    bubble.thinkingContent.textContent = bubble.thinkingRaw;
    scrollToBottom();
  }

  function finishThinking(bubble, content) {
    if (content && !bubble.thinkingRaw) {
      bubble.thinkingRaw = content;
      bubble.thinkingContent.textContent = content;
    }
    if (!bubble.thinkingRaw) return;
    bubble.thinkingBox.classList.remove("hidden");
    const sec = bubble.thinkingStartedAt
      ? ((performance.now() - bubble.thinkingStartedAt) / 1000).toFixed(1)
      : null;
    bubble.thinkingSummary.textContent = sec ? `已思考 (${sec}s)` : "思考过程";
    bubble.thinkingBox.open = false;
  }

  function appendText(bubble, delta) {
    if (!delta) return;
    bubble.textRaw += delta;
    bubble.mdEl.innerHTML = renderMarkdown(bubble.textRaw);
    scrollToBottom();
  }

  function upsertToolCard(bubble, { tool_call_id, tool_name, args }, cardStatus = "running") {
    const key = tool_call_id || `${tool_name}-${bubble.toolCards.size}`;
    let entry = bubble.toolCards.get(key);
    if (!entry) {
      const details = document.createElement("details");
      details.className = "tool-card";
      const summary = document.createElement("summary");
      const nameSpan = document.createElement("span");
      nameSpan.className = "tool-name";
      nameSpan.textContent = tool_name || "tool";
      const badge = document.createElement("span");
      badge.className = `tool-state tool-state-${cardStatus}`;
      badge.textContent = cardStatus === "running" ? "执行中..." : cardStatus;
      summary.append(nameSpan, badge);

      const body = document.createElement("div");
      body.className = "tool-body";
      const argsPre = document.createElement("pre");
      argsPre.className = "tool-pre";
      const progressList = document.createElement("div");
      progressList.className = "tool-progress-list";
      const resultPre = document.createElement("pre");
      resultPre.className = "tool-pre hidden";
      body.append(argsPre, progressList, resultPre);

      details.append(summary, body);
      bubble.toolList.appendChild(details);
      entry = { details, badge, argsPre, progressList, resultPre };
      bubble.toolCards.set(key, entry);
    }
    if (args !== undefined) {
      entry.argsPre.textContent = JSON.stringify(args, null, 2);
    }
    scrollToBottom();
    return entry;
  }

  function appendToolProgress(bubble, data) {
    const entry = upsertToolCard(bubble, data, "running");
    const row = document.createElement("div");
    const text = typeof data.payload === "string" ? data.payload : JSON.stringify(data.payload);
    row.textContent = `• ${text}`;
    entry.progressList.appendChild(row);
    scrollToBottom();
  }

  function finishToolCard(bubble, data) {
    const entry = upsertToolCard(bubble, data, data.is_error ? "error" : "ok");
    const ok = !data.is_error;
    entry.badge.className = `tool-state ${ok ? "tool-state-ok" : "tool-state-error"}`;
    const ms = typeof data.duration_ms === "number" ? ` (${Math.round(data.duration_ms)}ms)` : "";
    entry.badge.textContent = `${ok ? "完成" : "失败"}${ms}`;
    entry.resultPre.classList.remove("hidden");
    entry.resultPre.textContent = String(data.content ?? "");
    scrollToBottom();
  }

  function appendSystemPill(text) {
    clearEmptyState();
    const pill = document.createElement("div");
    pill.className = "system-pill";
    pill.textContent = text;
    els.chatMessages.appendChild(pill);
    scrollToBottom();
  }

  function appendErrorBanner(message) {
    clearEmptyState();
    const div = document.createElement("div");
    div.className = "error-banner";
    div.textContent = `错误：${message}`;
    els.chatMessages.appendChild(div);
    scrollToBottom();
  }

  function removeExistingApprovalCards() {
    els.chatMessages.querySelectorAll(".approval-card").forEach((el) => el.remove());
  }

  function renderApprovalCard(requests) {
    if (!Array.isArray(requests) || requests.length === 0) return;
    removeExistingApprovalCards();
    clearEmptyState();

    const card = document.createElement("div");
    card.className = "approval-card";

    const header = document.createElement("div");
    header.className = "approval-header";
    header.textContent = `需要人工审批（${requests.length} 项敏感操作）`;
    card.appendChild(header);

    for (const req of requests) {
      const item = document.createElement("div");
      item.className = "approval-item";

      const head = document.createElement("div");
      head.className = "approval-item-head";
      const title = document.createElement("span");
      title.className = "tool-name";
      title.textContent = req.tool_name || "unknown_tool";
      const risk = document.createElement("span");
      const level = req.risk_level || "high";
      risk.className = `risk-tag risk-${level}`;
      risk.textContent = `风险: ${level}`;
      head.append(title, risk);

      const reasonText = document.createElement("div");
      reasonText.className = "session-item-meta";
      reasonText.textContent = req.reason || "敏感操作需确认";

      const argsPre = document.createElement("pre");
      argsPre.className = "tool-pre";
      argsPre.textContent = JSON.stringify(req.args ?? {}, null, 2);

      item.append(head, reasonText, argsPre);
      card.appendChild(item);
    }

    const reasonInput = document.createElement("input");
    reasonInput.type = "text";
    reasonInput.className = "approval-reason-input";
    reasonInput.placeholder = "可选：填写批准备注或拒绝理由...";

    const actions = document.createElement("div");
    actions.className = "approval-actions";
    const denyBtn = document.createElement("button");
    denyBtn.type = "button";
    denyBtn.className = "btn btn-danger btn-sm";
    denyBtn.textContent = "拒绝";
    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "btn btn-primary btn-sm";
    approveBtn.textContent = "批准执行";
    actions.append(denyBtn, approveBtn);

    const submitDecision = async (approved) => {
      approveBtn.disabled = true;
      denyBtn.disabled = true;
      const reason = reasonInput.value.trim() || (approved ? null : "Permission denied by user");
      const decisions = {};
      for (const req of requests) {
        decisions[req.tool_call_id] = { approved, reason };
      }
      card.remove();
      await runResumeStream(decisions);
    };

    approveBtn.addEventListener("click", () => submitDecision(true));
    denyBtn.addEventListener("click", () => submitDecision(false));

    card.append(reasonInput, actions);
    els.chatMessages.appendChild(card);
    scrollToBottom();
  }

  function handleEnvelope(envelope) {
    if (!envelope || typeof envelope !== "object") return;
    if (envelope.seq && envelope.seq > state.lastEventId) {
      state.lastEventId = envelope.seq;
    }
    const { event, data = {} } = envelope;

    switch (event) {
      case "turn_start":
        state.activeBubble = createAssistantBubble();
        break;
      case "thinking_delta":
        appendThinking(ensureAssistantBubble(), data.delta);
        break;
      case "thinking_end":
        finishThinking(ensureAssistantBubble(), data.content);
        break;
      case "text_delta":
        appendText(ensureAssistantBubble(), data.delta);
        break;
      case "text_end":
        if (data.content && !ensureAssistantBubble().textRaw) {
          appendText(ensureAssistantBubble(), data.content);
        }
        break;
      case "tool_execution_start":
        upsertToolCard(ensureAssistantBubble(), data, "running");
        break;
      case "tool_execution_update":
        appendToolProgress(ensureAssistantBubble(), data);
        break;
      case "tool_execution_end":
        finishToolCard(ensureAssistantBubble(), data);
        break;
      case "compaction": {
        const tokPart =
          typeof data.before_tokens === "number" && typeof data.after_tokens === "number"
            ? `, ${data.before_tokens} → ${data.after_tokens} tok`
            : "";
        appendSystemPill(
          `上下文已压缩 (${(data.tiers_applied || []).join("+")}): ${data.before_messages} → ${data.after_messages} 条${tokPart}`
        );
        break;
      }
      case "length_recovery":
        appendSystemPill(`输出截断自愈 (${data.attempt}/${data.max_recoveries}): ${data.action}`);
        break;
      case "retry_scheduled":
        appendSystemPill(`工具 ${data.tool_name} 触发自愈重试 (${data.retry}/${data.max_retries})`);
        break;
      case "steering_applied":
        appendSystemPill(`已注入${data.source === "followup" ? "收尾追问" : "中途插话 (Steering)"}`);
        break;
      case "run_paused":
        setStatus("awaiting_approval");
        renderApprovalCard(data.approval_requests || []);
        break;
      case "agent_end":
        updateTokenBar(data.usage);
        state.activeBubble = null;
        if (data.stop_reason === "paused_for_approval") {
          setStatus("awaiting_approval");
        } else {
          setStatus("idle");
          if (data.stop_reason === "cancelled") {
            appendSystemPill("本轮已停止");
          } else if (data.error_message) {
            appendErrorBanner(data.error_message);
          }
        }
        break;
      case "error":
        state.activeBubble = null;
        appendErrorBanner(data.message || "未知运行错误");
        setStatus("idle");
        break;
      default:
        break;
    }

    onStreamEvent?.(envelope, state.sessionId);
  }

  function abortLocalStream() {
    if (state.streamAbort) {
      state.streamAbort.abort();
      state.streamAbort = null;
    }
    setSseState("off", "待命");
  }

  async function openStream(url, { method = "POST", body, lastEventId = 0 } = {}) {
    abortLocalStream();
    const controller = new AbortController();
    state.streamAbort = controller;
    setStatus("running");
    setSseState("on", "已连接");

    try {
      state.lastEventId = await consumeSSE(url, {
        method,
        body,
        lastEventId,
        signal: controller.signal,
        onEvent: handleEnvelope,
      });
    } catch (err) {
      if (err?.name !== "AbortError") {
        setSseState("err", "连接断开");
        appendErrorBanner(err?.message || String(err));
        setStatus("idle");
      }
    } finally {
      if (state.streamAbort === controller) {
        state.streamAbort = null;
        setSseState("off", "待命");
      }
      await refreshSessions();
    }
  }

  async function runChatStream(text) {
    if (!state.sessionId) {
      const created = await createSession();
      await selectSession(created.session_id);
    }
    appendUserBubble(text);
    state.activeBubble = null;
    state.lastEventId = 0;
    await openStream(`/api/sessions/${encodeURIComponent(state.sessionId)}/chat`, {
      method: "POST",
      body: { message: text },
    });
  }

  async function runResumeStream(decisions) {
    if (!state.sessionId) return;
    state.activeBubble = null;
    state.lastEventId = 0;
    await openStream(`/api/sessions/${encodeURIComponent(state.sessionId)}/resume`, {
      method: "POST",
      body: { decisions },
    });
  }

  function renderHistory(detail) {
    els.chatMessages.innerHTML = "";
    state.activeBubble = null;
    const messages = detail.messages || [];
    const compactionsByIdx = new Map();
    for (const marker of detail.compactions || []) {
      const idx = Number(marker.display_index || 0);
      if (!compactionsByIdx.has(idx)) compactionsByIdx.set(idx, []);
      compactionsByIdx.get(idx).push(marker);
    }

    const appendCompactionMarkers = (idx) => {
      const markers = compactionsByIdx.get(idx);
      if (!markers) return;
      for (const m of markers) {
        const div = document.createElement("div");
        div.className = "compaction-divider";
        const tok =
          m.tokens_before != null && m.tokens_after != null
            ? ` (${m.tokens_before} → ${m.tokens_after} tok)`
            : "";
        div.textContent = `── 历史已压缩${tok} ──`;
        els.chatMessages.appendChild(div);
      }
    };

    if (messages.length === 0) {
      els.chatMessages.innerHTML = `<div class="empty-state"><h2>新会话已就绪</h2><p>在下方输入消息开始与 Agent 对话。</p></div>`;
    } else {
      let lastAssistant = null;
      messages.forEach((msg, idx) => {
        appendCompactionMarkers(idx);
        if (msg.role === "request") {
          const texts = [];
          for (const part of msg.parts || []) {
            if (part.kind === "text") {
              texts.push(part.content);
            } else if (part.kind === "tool_return" && lastAssistant) {
              finishToolCard(lastAssistant, {
                tool_call_id: part.tool_call_id,
                tool_name: part.tool_name,
                content: part.content,
                is_error: part.is_error,
              });
            }
          }
          if (texts.length > 0) {
            appendUserBubble(texts.join("\n"));
          }
        } else if (msg.role === "response") {
          const bubble = createAssistantBubble();
          lastAssistant = bubble;
          for (const part of msg.parts || []) {
            if (part.kind === "thinking") {
              finishThinking(bubble, part.content);
            } else if (part.kind === "text") {
              appendText(bubble, part.content);
            } else if (part.kind === "tool_call") {
              upsertToolCard(bubble, part, "ok");
            }
          }
        }
      });
      appendCompactionMarkers(messages.length);
    }

    if (detail.status === "awaiting_approval" && detail.approval_requests?.length) {
      renderApprovalCard(detail.approval_requests);
    }
  }

  function populateModelSelector(detail) {
    const slots = detail.available_slots || [];
    const current = detail.model_override || "";
    els.modelSelect.innerHTML = "";

    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = `默认 (${detail.model || "default"})`;
    els.modelSelect.appendChild(defaultOpt);

    for (const slot of slots) {
      const opt = document.createElement("option");
      opt.value = slot;
      opt.textContent = `槽位: ${slot}`;
      els.modelSelect.appendChild(opt);
    }
    if (current && !slots.includes(current)) {
      const customOpt = document.createElement("option");
      customOpt.value = current;
      customOpt.textContent = `自定义: ${current}`;
      els.modelSelect.appendChild(customOpt);
    }
    els.modelSelect.value = current;
  }

  function renderSessionList() {
    els.sessionList.innerHTML = "";
    for (const s of state.sessions) {
      const item = document.createElement("div");
      item.className = `session-item${s.session_id === state.sessionId ? " active" : ""}`;
      item.setAttribute("role", "listitem");

      const main = document.createElement("div");
      main.className = "session-item-main";
      const row = document.createElement("div");
      row.className = "session-item-row";
      const dot = document.createElement("span");
      dot.className = `session-dot session-dot-${s.status}`;
      dot.title = STATUS_LABELS[s.status] || s.status;
      const name = document.createElement("span");
      name.className = "session-item-name";
      name.textContent = s.session_id;
      row.append(dot, name);

      const meta = document.createElement("div");
      meta.className = "session-item-meta";
      meta.textContent = `${s.message_count} 条消息 · ${STATUS_LABELS[s.status] || s.status}`;
      main.append(row, meta);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "session-delete-btn";
      delBtn.title = "删除会话";
      delBtn.textContent = "✕";
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          await deleteSession(s.session_id);
          if (state.sessionId === s.session_id) {
            abortLocalStream();
            state.sessionId = null;
          }
          await refreshSessions();
          if (!state.sessionId && state.sessions.length > 0) {
            await selectSession(state.sessions[0].session_id);
          } else if (!state.sessionId) {
            const fresh = await createSession();
            await selectSession(fresh.session_id);
          }
        } catch (err) {
          appendErrorBanner(err.message || "删除失败");
        }
      });

      item.append(main, delBtn);
      item.addEventListener("click", () => selectSession(s.session_id));
      els.sessionList.appendChild(item);
    }
  }

  async function refreshSessions() {
    const data = await listSessions();
    state.sessions = data.sessions || [];
    renderSessionList();
  }

  async function selectSession(sid) {
    // 切换会话仅中止本地 SSE 阅读器，不取消旧会话后台任务
    abortLocalStream();
    state.sessionId = sid;
    els.sessionTitle.textContent = sid;
    renderSessionList();

    const detail = await getSessionDetail(sid);
    state.lastEventId = detail.latest_seq || 0;
    populateModelSelector(detail);
    updateTokenBar(null, detail.context_budget);
    renderHistory(detail);
    setStatus(detail.status || "idle");
    onSessionSelected?.(sid, detail);

    // 若刷新页面时后台回合仍在跑，自动通过 GET /stream 附着续传
    if (detail.status === "running") {
      openStream(`/api/sessions/${encodeURIComponent(sid)}/stream`, {
        method: "GET",
        lastEventId: 0,
      });
    }
  }

  function setStageOpen(open) {
    state.stageOpen = open;
    els.stagePane.classList.toggle("hidden", !open);
    els.stageResizer.classList.toggle("hidden", !open);
    onStageToggle?.(open);
  }

  function bindEvents() {
    // 左栏折叠
    els.toggleSidebarBtn.addEventListener("click", () => {
      els.sidebar.classList.toggle("collapsed");
    });

    // 右栏开关与 Tab 切换
    els.toggleStageBtn.addEventListener("click", () => setStageOpen(!state.stageOpen));
    els.closeStageBtn.addEventListener("click", () => setStageOpen(false));
    document.querySelectorAll(".stage-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.tab;
        document.querySelectorAll(".stage-tab").forEach((t) => {
          const active = t.dataset.tab === target;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".stage-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `stage-panel-${target}`);
        });
      });
    });

    // 右栏拖拽调宽
    let dragging = false;
    els.stageResizer.addEventListener("mousedown", () => {
      dragging = true;
      document.body.style.userSelect = "none";
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const nextWidth = Math.min(Math.max(window.innerWidth - e.clientX, 280), 760);
      document.documentElement.style.setProperty("--stage-width", `${nextWidth}px`);
    });
    window.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      document.body.style.userSelect = "";
    });

    // 新建会话
    els.newSessionBtn.addEventListener("click", async () => {
      const created = await createSession();
      await refreshSessions();
      await selectSession(created.session_id);
    });

    // 手动压缩按钮
    els.compactBtn?.addEventListener("click", async () => {
      if (!state.sessionId) return;
      try {
        els.compactBtn.disabled = true;
        const res = await compactSession(state.sessionId);
        if (res.compacted) {
          appendSystemPill(`已手动压缩上下文：${res.tokens_before} → ${res.tokens_after} tok`);
          await selectSession(state.sessionId);
        } else {
          appendSystemPill("当前无需压缩");
        }
      } catch (err) {
        appendErrorBanner(err.message || "压缩失败");
      } finally {
        els.compactBtn.disabled = false;
      }
    });

    // 模型槽位切换
    els.modelSelect.addEventListener("change", async () => {
      if (!state.sessionId) return;
      try {
        await setModelSlot(state.sessionId, els.modelSelect.value || null);
        appendSystemPill(`已切换模型设置：${els.modelSelect.value || "默认"}（下轮生效）`);
      } catch (err) {
        appendErrorBanner(err.message || "模型切换失败");
      }
    });

    // 一键停止（真取消后端 CancelToken）
    els.stopBtn.addEventListener("click", async () => {
      if (!state.sessionId) return;
      try {
        await sendCancel(state.sessionId);
      } catch (err) {
        appendErrorBanner(err.message || "停止失败");
      }
    });

    // 发送或运行中 Steering 中途插话
    els.composerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = els.composerInput.value.trim();
      if (!text) return;
      els.composerInput.value = "";

      if (state.status === "running" && state.sessionId) {
        try {
          await sendSteer(state.sessionId, text, "steering");
          appendSystemPill(`已发送中途插话：${text}`);
        } catch (err) {
          appendErrorBanner(err.message || "插话发送失败");
        }
        return;
      }
      await runChatStream(text);
    });

    els.composerInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        els.composerForm.requestSubmit();
      }
    });

    // 代码块一键复制事件委托
    els.chatMessages.addEventListener("click", async (e) => {
      const btn = e.target.closest(".copy-btn");
      if (!btn) return;
      const code = btn.closest(".code-wrap")?.querySelector("code")?.textContent || "";
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = "已复制";
        setTimeout(() => { btn.textContent = "复制"; }, 1200);
      } catch {
        btn.textContent = "复制失败";
      }
    });
  }

  async function init() {
    bindEvents();
    await refreshSessions();
    if (state.sessions.length > 0) {
      await selectSession(state.sessions[0].session_id);
    } else {
      const created = await createSession();
      await refreshSessions();
      await selectSession(created.session_id);
    }
  }

  return {
    init,
    getState: () => state,
    selectSession,
    refreshSessions,
    setStageOpen,
  };
}

if (typeof document !== "undefined" && document.body?.dataset.boot === "chat") {
  createChatController().init();
}
