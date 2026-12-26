// M06-L10: 右栏通用舞台（Todo/分层 SVG DAG、沙箱 iframe 预览、Skills/MCP/Memory 能力面板与 M08 反向观测槽位）

import {
  createMemoryCard,
  deleteMemoryCard,
  forkSession,
  getFileContent,
  getMcp,
  getMemory,
  getSessionTree,
  getSkills,
  getTasks,
  getTodos,
  listFiles,
  rewindSession,
  triggerDream,
} from "./api.js";
import { renderMarkdown } from "./chat.js";

const SVG_NS = "http://www.w3.org/2000/svg";

export const OBSERVATION_READ_TYPE = "agent:observation:read:v1";
export const OBSERVATION_RESULT_TYPE = "agent:observation:result:v1";
export const OBSERVATION_MAX_BYTES = 32768;

const DAG_STATUS_COLORS = {
  completed: { fill: "#ecfdf5", stroke: "#059669", text: "#065f46", label: "已完成" },
  in_progress: { fill: "#eff6ff", stroke: "#2563eb", text: "#1e40af", label: "进行中" },
  ready: { fill: "#fffbeb", stroke: "#d97706", text: "#92400e", label: "就绪" },
  blocked: { fill: "#f3f4f6", stroke: "#9ca3af", text: "#4b5563", label: "阻塞" },
  cancelled: { fill: "#fef2f2", stroke: "#dc2626", text: "#991b1b", label: "已取消" },
};

/**
 * 纯函数分层拓扑排版：无前置任务在第 0 列，其余 layer = max(前置 layer) + 1。
 * 零外部图库依赖，带防环保护，输出每个节点坐标、视觉状态与全部有向边。
 */
export function layoutDag(tasks, readyIds = []) {
  const readySet = new Set(readyIds);
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const layerOf = new Map();

  const computeLayer = (id, visiting = new Set()) => {
    if (layerOf.has(id)) return layerOf.get(id);
    if (visiting.has(id)) return 0; // 防异常数据成环导致无限递归
    visiting.add(id);
    const task = byId.get(id);
    const deps = (task?.blocked_by || []).filter((depId) => byId.has(depId));
    const layer = deps.length === 0 ? 0 : Math.max(...deps.map((d) => computeLayer(d, visiting))) + 1;
    visiting.delete(id);
    layerOf.set(id, layer);
    return layer;
  };

  for (const t of tasks) computeLayer(t.id);

  const columns = new Map();
  for (const t of tasks) {
    const col = layerOf.get(t.id) ?? 0;
    if (!columns.has(col)) columns.set(col, []);
    columns.get(col).push(t);
  }

  const nodeW = 156;
  const nodeH = 54;
  const colGap = 52;
  const rowGap = 20;
  const padX = 18;
  const padY = 18;

  const nodes = [];
  const nodeMap = new Map();
  const sortedCols = [...columns.keys()].sort((a, b) => a - b);
  let maxRows = 1;

  for (const col of sortedCols) {
    const list = columns.get(col);
    maxRows = Math.max(maxRows, list.length);
    list.forEach((task, rowIdx) => {
      let visualStatus = "blocked";
      if (task.status === "completed") visualStatus = "completed";
      else if (task.status === "in_progress") visualStatus = "in_progress";
      else if (task.status === "cancelled") visualStatus = "cancelled";
      else if (readySet.has(task.id)) visualStatus = "ready";

      const node = {
        id: task.id,
        task,
        layer: col,
        visualStatus,
        x: padX + col * (nodeW + colGap),
        y: padY + rowIdx * (nodeH + rowGap),
        w: nodeW,
        h: nodeH,
      };
      nodes.push(node);
      nodeMap.set(task.id, node);
    });
  }

  const edges = [];
  for (const task of tasks) {
    for (const depId of task.blocked_by || []) {
      if (nodeMap.has(depId)) {
        edges.push({ from: depId, to: task.id });
      }
    }
  }

  const colCount = Math.max(sortedCols.length, 1);
  const width = padX * 2 + colCount * nodeW + (colCount - 1) * colGap;
  const height = padY * 2 + maxRows * nodeH + (maxRows - 1) * rowGap;
  return { nodes, edges, nodeMap, width, height };
}

function svgEl(tag, attrs = {}) {
  // SVG 图形元素必须使用 SVG 命名空间创建，普通 createElement 不会被浏览器当图形渲染
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

/**
 * 预留给 M08 反向观测桥的 postMessage 安全槽位（对标 OpenMAIC observation-bridge.ts）。
 * 严守三道边界：event.source === iframe.contentWindow、requestId 配对、UTF-8 载荷上限 + 超时/卸载清理。
 */
export function createObservationSlot(getIframe, { maxBytes = OBSERVATION_MAX_BYTES } = {}) {
  const pendingCleanups = new Set();

  function requestObservation({ requestId, timeoutMs = 1500 } = {}) {
    const iframe = getIframe?.();
    const targetWin = iframe?.contentWindow;
    if (!targetWin) {
      return Promise.resolve({ ok: false, reason: "no-interface", raw: null });
    }
    const reqId =
      requestId ||
      (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `obs-${Date.now()}-${Math.random().toString(16).slice(2)}`);

    return new Promise((resolve) => {
      let settled = false;
      const finish = (result) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        window.removeEventListener("message", onMessage);
        pendingCleanups.delete(cancelSelf);
        resolve(result);
      };

      const cancelSelf = () => finish({ ok: false, reason: "cancelled", raw: null });
      pendingCleanups.add(cancelSelf);

      const timer = setTimeout(() => {
        finish({ ok: false, reason: "timeout", raw: null });
      }, timeoutMs);

      const onMessage = (event) => {
        if (event.source !== targetWin) return; // 第一道防线：锁死来源窗口身份
        const d = event.data;
        if (!d || d.type !== OBSERVATION_RESULT_TYPE || d.requestId !== reqId) return;
        if (d.reason) {
          finish({ ok: false, reason: String(d.reason), raw: null });
          return;
        }
        const rawStr = typeof d.raw === "string" ? d.raw : JSON.stringify(d.raw ?? "");
        const byteLen = new TextEncoder().encode(rawStr).length;
        if (byteLen > maxBytes) {
          finish({ ok: false, reason: "too-large", raw: null });
          return;
        }
        finish({ ok: true, reason: null, raw: rawStr, requestId: reqId });
      };

      window.addEventListener("message", onMessage);
      // 沙箱 srcdoc iframe 的 Origin 为不透明 null，父向子发消息需用 "*"，安全性由回执校验 event.source 保障
      targetWin.postMessage({ type: OBSERVATION_READ_TYPE, requestId: reqId }, "*");
    });
  }

  function dispose() {
    for (const cancel of Array.from(pendingCleanups)) {
      cancel();
    }
    pendingCleanups.clear();
  }

  return { requestObservation, dispose };
}

function wrapSvgForSandbox(svgMarkup) {
  return `<!DOCTYPE html><html><head><meta charset="UTF-8"><style>html,body{margin:0;padding:12px;min-height:100vh;box-sizing:border-box;display:grid;place-items:center;background:#ffffff;}svg{max-width:100%;height:auto;}</style></head><body>${svgMarkup}</body></html>`;
}

export function createStageController({ setStageOpen, onBranchChanged } = {}) {
  const byId = (id) => (typeof document !== "undefined" ? document.getElementById(id) : null);
  const panels = {
    tasks: byId("stage-panel-tasks"),
    preview: byId("stage-panel-preview"),
    capabilities: byId("stage-panel-capabilities"),
  };

  const state = {
    sessionId: null,
    selectedTaskId: null,
    selectedFilePath: null,
    previewMode: "render", // "render" | "source"
    lastFilePayload: null,
    activeIframe: null,
    files: [],
    tasks: [],
    readyIds: [],
    memoryQuery: "",
    eventSource: null,
  };

  const observationSlot = createObservationSlot(() => state.activeIframe);

  function activateTab(tabName) {
    document.querySelectorAll(".stage-tab").forEach((t) => {
      const active = t.dataset.tab === tabName;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".stage-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `stage-panel-${tabName}`);
    });
  }

  function renderTasksPanel(todosData, tasksData) {
    const root = panels.tasks;
    if (!root) return;
    root.innerHTML = "";

    const items = todosData?.items || [];
    const tasks = tasksData?.tasks || [];
    const readyIds = tasksData?.ready_ids || [];
    state.tasks = tasks;
    state.readyIds = readyIds;

    // 1. Todo 进度条与清单
    const todoSec = document.createElement("div");
    todoSec.className = "stage-section";
    const doneCount = items.filter((i) => i.status === "completed").length;
    const pct = items.length ? Math.round((doneCount / items.length) * 100) : 0;

    const todoTitle = document.createElement("div");
    todoTitle.className = "stage-section-title";
    todoTitle.textContent = `单轮 Todo 清单 (${doneCount}/${items.length})`;
    todoSec.appendChild(todoTitle);

    const bar = document.createElement("div");
    bar.className = "progress-bar";
    const fill = document.createElement("div");
    fill.className = "progress-bar-fill";
    fill.style.width = `${pct}%`;
    bar.appendChild(fill);
    todoSec.appendChild(bar);

    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "stage-muted";
      empty.textContent = "暂无单轮 Todo 项。";
      todoSec.appendChild(empty);
    } else {
      const ul = document.createElement("ul");
      ul.className = "todo-list";
      for (const item of items) {
        const li = document.createElement("li");
        li.className = `todo-item todo-${item.status}`;
        const icon = item.status === "completed" ? "✓" : item.status === "in_progress" ? "●" : "○";
        li.textContent = `${icon} ${item.content}`;
        ul.appendChild(li);
      }
      todoSec.appendChild(ul);
    }
    root.appendChild(todoSec);

    // 2. 分层 SVG DAG 流程图
    const dagSec = document.createElement("div");
    dagSec.className = "stage-section";
    const dagTitle = document.createElement("div");
    dagTitle.className = "stage-section-title";
    dagTitle.textContent = `持久化 DAG 任务图 (${tasks.length} 项)`;
    dagSec.appendChild(dagTitle);

    if (tasks.length === 0) {
      const empty = document.createElement("div");
      empty.className = "stage-muted";
      empty.textContent = "暂无持久化 DAG 任务，Agent 调用 task_create 后会自动在此绘制流程图。";
      dagSec.appendChild(empty);
      root.appendChild(dagSec);
      return;
    }

    const dagWrap = document.createElement("div");
    dagWrap.className = "dag-canvas-wrap";
    const detailBox = document.createElement("div");
    detailBox.className = "dag-detail-box";

    const drawSvg = () => {
      dagWrap.innerHTML = "";
      const { nodes, edges, nodeMap, width, height } = layoutDag(tasks, readyIds);
      const selected = state.selectedTaskId && nodeMap.has(state.selectedTaskId) ? state.selectedTaskId : null;

      // 计算选中节点的直接上下游高亮集合
      const related = new Set();
      if (selected) {
        related.add(selected);
        for (const e of edges) {
          if (e.from === selected) related.add(e.to);
          if (e.to === selected) related.add(e.from);
        }
      }

      const svg = svgEl("svg", {
        class: "dag-svg",
        viewBox: `0 0 ${width} ${height}`,
        width,
        height,
      });

      const defs = svgEl("defs");
      const marker = svgEl("marker", {
        id: "dag-arrow",
        viewBox: "0 0 10 10",
        refX: 8,
        refY: 5,
        markerWidth: 6,
        markerHeight: 6,
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#94a3b8" }));
      defs.appendChild(marker);
      svg.appendChild(defs);

      // 连线层（三次贝塞尔曲线）
      for (const edge of edges) {
        const a = nodeMap.get(edge.from);
        const b = nodeMap.get(edge.to);
        if (!a || !b) continue;
        const x1 = a.x + a.w;
        const y1 = a.y + a.h / 2;
        const x2 = b.x;
        const y2 = b.y + b.h / 2;
        const cx = (x1 + x2) / 2;
        const isHot = selected && (edge.from === selected || edge.to === selected);
        svg.appendChild(
          svgEl("path", {
            d: `M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}`,
            fill: "none",
            stroke: isHot ? "#2563eb" : "#cbd5e1",
            "stroke-width": isHot ? 2.4 : 1.6,
            "marker-end": "url(#dag-arrow)",
          })
        );
      }

      // 节点层
      for (const node of nodes) {
        const palette = DAG_STATUS_COLORS[node.visualStatus] || DAG_STATUS_COLORS.blocked;
        const dimmed = selected && !related.has(node.id);
        const g = svgEl("g", {
          class: "dag-node",
          opacity: dimmed ? "0.4" : "1",
        });

        g.appendChild(
          svgEl("rect", {
            x: node.x,
            y: node.y,
            width: node.w,
            height: node.h,
            rx: 8,
            fill: palette.fill,
            stroke: node.id === selected ? "#1d4ed8" : palette.stroke,
            "stroke-width": node.id === selected ? 2.5 : 1.5,
          })
        );

        const titleText = svgEl("text", {
          x: node.x + 10,
          y: node.y + 22,
          fill: palette.text,
          "font-size": 12,
          "font-weight": "600",
        });
        const rawSubj = node.task.subject || node.id;
        titleText.textContent = rawSubj.length > 14 ? `${rawSubj.slice(0, 14)}…` : rawSubj;

        const subText = svgEl("text", {
          x: node.x + 10,
          y: node.y + 40,
          fill: "#64748b",
          "font-size": 10.5,
        });
        subText.textContent = `${node.id} · ${palette.label}`;

        g.append(titleText, subText);
        g.addEventListener("click", () => {
          state.selectedTaskId = state.selectedTaskId === node.id ? null : node.id;
          drawSvg();
        });
        svg.appendChild(g);
      }
      dagWrap.appendChild(svg);

      // 选中任务详情
      detailBox.innerHTML = "";
      if (selected && nodeMap.has(selected)) {
        const t = nodeMap.get(selected).task;
        const h = document.createElement("div");
        h.className = "dag-detail-title";
        h.textContent = `${t.subject} (${t.id})`;
        const meta = document.createElement("div");
        meta.className = "stage-muted";
        meta.textContent = `状态: ${t.status} · 依赖: ${(t.blocked_by || []).join(", ") || "无"}`;
        detailBox.append(h, meta);
        if (t.description) {
          const desc = document.createElement("div");
          desc.className = "dag-detail-text";
          desc.textContent = t.description;
          detailBox.appendChild(desc);
        }
        if (t.result_summary) {
          const res = document.createElement("div");
          res.className = "dag-detail-result";
          res.textContent = `结果：${t.result_summary}`;
          detailBox.appendChild(res);
        }
      } else {
        const hint = document.createElement("div");
        hint.className = "stage-muted";
        hint.textContent = "点击任意任务节点可高亮上下游依赖并查看详情。";
        detailBox.appendChild(hint);
      }
    };

    drawSvg();
    dagSec.append(dagWrap, detailBox);
    root.appendChild(dagSec);
  }

  function renderPreviewContent() {
    const viewer = panels.preview?.querySelector(".preview-viewer");
    if (!viewer) return;
    observationSlot.dispose();
    state.activeIframe = null;
    viewer.innerHTML = "";

    const payload = state.lastFilePayload;
    if (!payload) {
      const hint = document.createElement("div");
      hint.className = "stage-muted";
      hint.textContent = "点击上方工作区文件即可预览文本、代码、Markdown 或安全沙箱 HTML/SVG。";
      viewer.appendChild(hint);
      return;
    }

    const metaBar = document.createElement("div");
    metaBar.className = "preview-meta";
    const info = document.createElement("span");
    info.textContent = `${payload.path} (${payload.kind}, ${payload.size} B${payload.truncated ? ", 已截断" : ""})`;
    metaBar.appendChild(info);

    const isSandboxable = payload.kind === "html" || payload.kind === "svg";
    if (isSandboxable) {
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "btn btn-ghost btn-sm";
      toggleBtn.textContent = state.previewMode === "render" ? "查看源码" : "沙箱渲染";
      toggleBtn.addEventListener("click", () => {
        state.previewMode = state.previewMode === "render" ? "source" : "render";
        renderPreviewContent();
      });
      metaBar.appendChild(toggleBtn);
    }
    viewer.appendChild(metaBar);

    if (isSandboxable && state.previewMode === "render") {
      const iframe = document.createElement("iframe");
      iframe.className = "preview-iframe";
      // 绝对安全红线：仅开放 allow-scripts，严禁叠加同源权限以防沙箱逃逸！
      iframe.setAttribute("sandbox", "allow-scripts");
      iframe.setAttribute("referrerpolicy", "no-referrer");
      iframe.srcdoc = payload.kind === "svg" ? wrapSvgForSandbox(payload.content) : payload.content;
      state.activeIframe = iframe;
      viewer.appendChild(iframe);
      return;
    }

    if (payload.kind === "markdown") {
      const md = document.createElement("div");
      md.className = "msg-markdown preview-markdown";
      md.innerHTML = renderMarkdown(payload.content);
      viewer.appendChild(md);
      return;
    }

    const pre = document.createElement("pre");
    pre.className = "preview-code";
    pre.textContent = payload.content;
    viewer.appendChild(pre);
  }

  async function openFile(filePath, { autoOpenStage = false } = {}) {
    if (!state.sessionId) return;
    state.selectedFilePath = filePath;
    state.previewMode = "render";
    try {
      state.lastFilePayload = await getFileContent(state.sessionId, filePath);
      renderPreviewPanel(state.files);
      if (autoOpenStage) {
        setStageOpen?.(true);
        activateTab("preview");
      }
    } catch (err) {
      const viewer = panels.preview?.querySelector(".preview-viewer");
      if (viewer) {
        viewer.innerHTML = "";
        const errBox = document.createElement("div");
        errBox.className = "error-banner";
        errBox.textContent = `无法预览 ${filePath}：${err.message || String(err)}`;
        viewer.appendChild(errBox);
      }
    }
  }

  function renderPreviewPanel(files) {
    const root = panels.preview;
    if (!root) return;
    state.files = files || [];
    root.innerHTML = "";

    const head = document.createElement("div");
    head.className = "stage-section-head";
    const title = document.createElement("span");
    title.className = "stage-section-title";
    title.textContent = `工作区文件 (${state.files.length})`;
    const refreshBtn = document.createElement("button");
    refreshBtn.type = "button";
    refreshBtn.className = "btn btn-ghost btn-sm";
    refreshBtn.textContent = "刷新";
    refreshBtn.addEventListener("click", () => refreshFiles());
    head.append(title, refreshBtn);
    root.appendChild(head);

    const list = document.createElement("div");
    list.className = "file-list";
    if (state.files.length === 0) {
      const empty = document.createElement("div");
      empty.className = "stage-muted";
      empty.textContent = "工作区暂无可预览文件。";
      list.appendChild(empty);
    } else {
      for (const f of state.files) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `file-item${f.path === state.selectedFilePath ? " active" : ""}`;
        const name = document.createElement("span");
        name.className = "file-item-path";
        name.textContent = f.path;
        const tag = document.createElement("span");
        tag.className = "file-item-kind";
        tag.textContent = f.kind;
        btn.append(name, tag);
        btn.addEventListener("click", () => openFile(f.path));
        list.appendChild(btn);
      }
    }
    root.appendChild(list);

    const viewer = document.createElement("div");
    viewer.className = "preview-viewer";
    root.appendChild(viewer);
    renderPreviewContent();
  }

  function renderCapabilitiesPanel(skillsData, mcpData, memoryData, treeData = null) {
    const root = panels.capabilities;
    if (!root) return;
    root.innerHTML = "";

    // Skills
    const skillSec = document.createElement("div");
    skillSec.className = "stage-section";
    const skills = skillsData?.skills || [];
    const sTitle = document.createElement("div");
    sTitle.className = "stage-section-title";
    sTitle.textContent = `已发现 Skills (${skills.length})`;
    skillSec.appendChild(sTitle);
    if (skills.length === 0) {
      const m = document.createElement("div");
      m.className = "stage-muted";
      m.textContent = "未在 skills/ 目录发现技能包。";
      skillSec.appendChild(m);
    } else {
      for (const sk of skills) {
        const card = document.createElement("div");
        card.className = "cap-card";
        const n = document.createElement("div");
        n.className = "cap-name";
        n.textContent = sk.name;
        const d = document.createElement("div");
        d.className = "stage-muted";
        d.textContent = sk.description;
        card.append(n, d);
        skillSec.appendChild(card);
      }
    }
    root.appendChild(skillSec);

    // MCP
    const mcpSec = document.createElement("div");
    mcpSec.className = "stage-section";
    const servers = mcpData?.servers || [];
    const tools = mcpData?.tools || [];
    const mTitle = document.createElement("div");
    mTitle.className = "stage-section-title";
    mTitle.textContent = `MCP 服务器 (${servers.length}) · 挂载工具 (${tools.length})`;
    mcpSec.appendChild(mTitle);
    if (servers.length === 0) {
      const m = document.createElement("div");
      m.className = "stage-muted";
      m.textContent = "当前未连接外部 MCP 服务器。";
      mcpSec.appendChild(m);
    } else {
      for (const tool of tools) {
        const card = document.createElement("div");
        card.className = "cap-card";
        const n = document.createElement("div");
        n.className = "cap-name";
        n.textContent = tool.prefixed_name;
        const d = document.createElement("div");
        d.className = "stage-muted";
        d.textContent = `[${tool.server_name}] ${tool.description || ""}`;
        card.append(n, d);
        mcpSec.appendChild(card);
      }
    }
    root.appendChild(mcpSec);

    // Long-Term Memory (Wave 4: 搜索 / 新增 / 归档 / Dream / 过期徽章)
    const memSec = document.createElement("div");
    memSec.className = "stage-section";
    const records = memoryData?.records || [];
    const trustNote = memoryData?.trusted === false ? " · 未信任工作区" : "";
    const memTitle = document.createElement("div");
    memTitle.className = "stage-section-title";
    memTitle.textContent = `跨会话长期记忆 (${records.length} 张卡片${trustNote})`;
    memSec.appendChild(memTitle);

    if (!memoryData?.enabled) {
      const m = document.createElement("div");
      m.className = "stage-muted";
      m.textContent = "长期记忆未启用或当前工作区未信任。";
      memSec.appendChild(m);
    } else {
      const toolbar = document.createElement("div");
      toolbar.className = "cap-toolbar";
      const searchInput = document.createElement("input");
      searchInput.type = "text";
      searchInput.className = "cap-input";
      searchInput.placeholder = "搜索长期记忆...";
      searchInput.value = state.memoryQuery || "";
      const searchBtn = document.createElement("button");
      searchBtn.type = "button";
      searchBtn.className = "btn btn-ghost btn-sm";
      searchBtn.textContent = "搜索";
      searchBtn.addEventListener("click", () => {
        state.memoryQuery = searchInput.value.trim();
        refreshCapabilities(state.sessionId);
      });
      const dreamBtn = document.createElement("button");
      dreamBtn.type = "button";
      dreamBtn.className = "btn btn-ghost btn-sm";
      dreamBtn.textContent = "整理";
      dreamBtn.title = "执行 Auto-Dream 归并整理";
      dreamBtn.addEventListener("click", async () => {
        if (!state.sessionId) return;
        dreamBtn.disabled = true;
        try {
          await triggerDream(state.sessionId, "all");
          await refreshCapabilities(state.sessionId);
        } finally {
          dreamBtn.disabled = false;
        }
      });
      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "btn btn-primary btn-sm";
      addBtn.textContent = "+ 记忆";
      addBtn.addEventListener("click", async () => {
        if (!state.sessionId || typeof window === "undefined") return;
        const name = window.prompt("记忆标题：");
        if (!name || !name.trim()) return;
        const desc = window.prompt("一句话摘要：") || name;
        await createMemoryCard(state.sessionId, {
          name: name.trim(),
          description: desc.trim(),
          body: desc.trim(),
          kind: "fact",
          scope: "project",
        });
        await refreshCapabilities(state.sessionId);
      });
      toolbar.append(searchInput, searchBtn, dreamBtn, addBtn);
      memSec.appendChild(toolbar);

      if (records.length === 0) {
        const m = document.createElement("div");
        m.className = "stage-muted";
        m.textContent = "暂无匹配的长期记忆卡片。";
        memSec.appendChild(m);
      } else {
        for (const rec of records) {
          const card = document.createElement("div");
          card.className = "cap-card";
          const head = document.createElement("div");
          head.className = "cap-head";
          const n = document.createElement("div");
          n.className = "cap-name";
          const scopeTag = rec.scope ? `${rec.scope}/` : "";
          n.textContent = `${rec.name} (${scopeTag}${rec.kind || rec.mem_type})`;
          head.appendChild(n);
          if (rec.staleness === "stale" || rec.staleness === "broken") {
            const badge = document.createElement("span");
            badge.className = rec.staleness === "broken" ? "badge-broken" : "badge-stale";
            badge.textContent = rec.staleness === "broken" ? "锚点失效" : "代码已变";
            head.appendChild(badge);
          }
          if (rec.id) {
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-ghost btn-sm";
            delBtn.textContent = "归档";
            delBtn.addEventListener("click", async () => {
              if (!state.sessionId) return;
              await deleteMemoryCard(state.sessionId, rec.id, {
                scope: rec.scope || "project",
                reason: "archived in UI",
              });
              await refreshCapabilities(state.sessionId);
            });
            head.appendChild(delBtn);
          }
          const d = document.createElement("div");
          d.className = "stage-muted";
          d.textContent = rec.description;
          card.append(head, d);
          memSec.appendChild(card);
        }
      }
    }
    root.appendChild(memSec);

    // Session Tree (Wave 4: 树状分叉与回退)
    if (treeData && Array.isArray(treeData.nodes)) {
      const treeSec = document.createElement("div");
      treeSec.className = "stage-section";
      const tTitle = document.createElement("div");
      tTitle.className = "stage-section-title";
      tTitle.textContent = `树状会话节点 (${treeData.nodes.length})`;
      treeSec.appendChild(tTitle);
      const visibleNodes = treeData.nodes
        .filter((node) => node.record_type === "message" || node.record_type === "compaction")
        .slice(-12);
      for (const node of visibleNodes) {
        const row = document.createElement("div");
        row.className = `tree-row${node.is_on_active_branch ? " active-branch" : ""}`;
        const label = document.createElement("span");
        label.textContent = `${node.entry_id.slice(0, 6)} · ${node.preview || node.record_type}`;
        row.appendChild(label);
        if (node.record_type === "message" && String(node.preview || "").startsWith("assistant:")) {
          const acts = document.createElement("div");
          acts.className = "tree-actions";
          const forkBtn = document.createElement("button");
          forkBtn.type = "button";
          forkBtn.className = "btn btn-ghost btn-sm";
          forkBtn.textContent = "分叉";
          forkBtn.addEventListener("click", async () => {
            if (!state.sessionId) return;
            await forkSession(state.sessionId, node.entry_id);
            await onBranchChanged?.(state.sessionId);
          });
          const rewindBtn = document.createElement("button");
          rewindBtn.type = "button";
          rewindBtn.className = "btn btn-ghost btn-sm";
          rewindBtn.textContent = "回退";
          rewindBtn.addEventListener("click", async () => {
            if (!state.sessionId) return;
            await rewindSession(state.sessionId, node.entry_id);
            await onBranchChanged?.(state.sessionId);
          });
          acts.append(forkBtn, rewindBtn);
          row.appendChild(acts);
        }
        treeSec.appendChild(row);
      }
      root.appendChild(treeSec);
    }
  }

  async function refreshTasks(sid = state.sessionId) {
    if (!sid) return;
    const [todosData, tasksData] = await Promise.all([getTodos(sid), getTasks(sid)]);
    if (sid !== state.sessionId) return;
    renderTasksPanel(todosData, tasksData);
    return { todosData, tasksData };
  }

  async function refreshFiles(sid = state.sessionId) {
    if (!sid) return;
    const data = await listFiles(sid);
    if (sid !== state.sessionId) return;
    renderPreviewPanel(data.files || []);
  }

  async function refreshCapabilities(sid = state.sessionId) {
    if (!sid) return;
    const [skillsData, mcpData, memoryData, treeData] = await Promise.all([
      getSkills(sid),
      getMcp(sid),
      getMemory(sid, { q: state.memoryQuery || "" }),
      getSessionTree(sid).catch(() => null),
    ]);
    if (sid !== state.sessionId) return;
    renderCapabilitiesPanel(skillsData, mcpData, memoryData, treeData);
  }

  function subscribeWorkspaceEvents() {
    // 严格守卫 Node-ESM 测试环境（无浏览器 EventSource 时安全跳过）
    if (typeof EventSource === "undefined") return;
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    const es = new EventSource("/api/events");
    es.addEventListener("memory_changed", () => {
      if (state.sessionId) {
        refreshCapabilities(state.sessionId).catch(() => {});
      }
    });
    state.eventSource = es;
  }

  function disposeWorkspaceEvents() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  async function refreshAll(sid) {
    observationSlot.dispose();
    state.sessionId = sid;
    state.selectedTaskId = null;
    state.selectedFilePath = null;
    state.lastFilePayload = null;
    await Promise.all([refreshTasks(sid), refreshFiles(sid), refreshCapabilities(sid)]);
  }

  async function onStreamEvent(envelope, sid) {
    if (!sid || sid !== state.sessionId) return;
    const { event, data = {} } = envelope;
    if (event === "tool_execution_end") {
      const name = data.tool_name || "";
      if (name === "todo_write" || name.startsWith("task_")) {
        const res = await refreshTasks(sid);
        if ((res?.tasksData?.tasks?.length || 0) > 0 || (res?.todosData?.items?.length || 0) > 0) {
          setStageOpen?.(true);
          activateTab("tasks");
        }
      } else if (name === "write_file" || name === "edit_file") {
        await refreshFiles(sid);
      }
    } else if (event === "agent_end") {
      await Promise.all([refreshTasks(sid), refreshFiles(sid), refreshCapabilities(sid)]);
    }
  }

  return {
    refreshAll,
    refreshTasks,
    refreshFiles,
    refreshCapabilities,
    openFile,
    activateTab,
    onStreamEvent,
    observationSlot,
    subscribeWorkspaceEvents,
    disposeWorkspaceEvents,
  };
}
