// M06-L10: 原生 Web 工作台总装入口（串联左/中栏对话控制器与右栏通用舞台控制器）

import { createChatController } from "./chat.js";
import { createStageController } from "./stage.js";

let chatController = null;

const stageController = createStageController({
  setStageOpen: (open) => chatController?.setStageOpen(open),
  onBranchChanged: (sid) => chatController?.selectSession(sid),
});

chatController = createChatController({
  onSessionSelected: (sid) => {
    stageController.refreshAll(sid).catch((err) => {
      console.error("Failed to refresh stage:", err);
    });
  },
  onStreamEvent: (envelope, sid) => {
    stageController.onStreamEvent(envelope, sid).catch((err) => {
      console.error("Failed to update stage on event:", err);
    });
  },
});

// 暴露稳定挂载点，供未来 M08 反向观测桥直接调用 observationSlot
window.__agentWorkbench = {
  chat: chatController,
  stage: stageController,
  observationSlot: stageController.observationSlot,
};

stageController.subscribeWorkspaceEvents();
chatController.init().catch((err) => {
  console.error("Failed to initialize workbench:", err);
});
