"""M06-L08: 静态前端资产托管、模块链接完整性与安全约束校验测试。"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import httpx
import pytest

from agent_core.cli import AgentRuntimeConfig
from agent_core.events import ResponseCompletedEvent
from agent_core.messages import ModelResponse, TextPart
from agent_web import SessionManager, create_app

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "agent_web" / "static"


class _DummyModel:
    async def stream(self, _request):
        yield ResponseCompletedEvent(response=ModelResponse(parts=(TextPart(content="ok"),)))


async def test_static_assets_served_with_valid_mime_and_links(tmp_path: Path) -> None:
    mgr = SessionManager(
        tmp_path,
        model=_DummyModel(),
        base_config=AgentRuntimeConfig(workspace=tmp_path, enable_memory=False, enable_compaction=False),
    )
    app = create_app(mgr)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            idx = await client.get("/")
            assert idx.status_code == 200
            assert "text/html" in idx.headers["content-type"]
            html = idx.text

            # 关键三区 DOM ID 必须完整存在
            for dom_id in (
                "sidebar",
                "session-list",
                "new-session-btn",
                "chat-messages",
                "composer-input",
                "send-btn",
                "stop-btn",
                "model-select",
                "token-usage",
                "stage-pane",
                "stage-resizer",
            ):
                assert f'id="{dom_id}"' in html

            # 校验 index.html 引用的所有 /static/* 资产均可 200 访问
            refs = re.findall(r'(?:href|src)="(/static/[^"]+)"', html)
            assert "/static/app.css" in refs
            assert any(r.endswith(".js") for r in refs)

            visited: set[str] = set()
            queue = list(refs)
            while queue:
                asset_path = queue.pop(0)
                if asset_path in visited:
                    continue
                visited.add(asset_path)
                resp = await client.get(asset_path)
                assert resp.status_code == 200, f"Broken static link: {asset_path}"
                ctype = resp.headers["content-type"].lower()
                if asset_path.endswith(".css"):
                    assert "text/css" in ctype
                elif asset_path.endswith(".js"):
                    assert "javascript" in ctype
                    # 递归验证 ES Modules 相对 import 路径无断链
                    base_dir = asset_path.rsplit("/", 1)[0]
                    for rel in re.findall(r'from\s+["\'](\./[^"\']+)["\']', resp.text):
                        queue.append(f"{base_dir}/{rel[2:]}")


def test_frontend_security_and_streaming_invariants() -> None:
    sse_js = (STATIC_DIR / "js" / "sse.js").read_text(encoding="utf-8")
    chat_js = (STATIC_DIR / "js" / "chat.js").read_text(encoding="utf-8")

    # SSE 必须开启 stream: true 防 UTF-8 跨块拆字，且兼容 CRLF/LF
    assert "stream: true" in sse_js
    assert "Last-Event-ID" in sse_js
    assert r"\r?\n\r?\n" in sse_js

    # XSS 防线：必须存在 HTML 转义与协议白名单，且禁止裸 allow-same-origin
    assert "function escapeHtml" in chat_js
    assert "function isSafeHref" in chat_js
    for file in STATIC_DIR.rglob("*"):
        if file.is_file():
            content = file.read_text(encoding="utf-8")
            assert "allow-same-origin" not in content


def test_js_files_pass_node_syntax_check_if_available() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not installed on host")
    for js_file in sorted((STATIC_DIR / "js").glob("*.js")):
        res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"JS syntax error in {js_file.name}: {res.stderr}"
