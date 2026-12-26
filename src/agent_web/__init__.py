"""M06: FastAPI SSE 后端与通用 Web 图形工作台。"""

from .server import create_app
from .session_manager import (
    ActiveTurn,
    InvalidSessionIdError,
    SessionBusyError,
    SessionError,
    SessionManager,
    SessionNotFoundError,
    SessionRecord,
    SessionStateError,
    validate_session_id,
)
from .stream_bus import (
    SSE_KEEPALIVE_FRAME,
    StreamBus,
    WebStreamEvent,
    encode_agent_event,
    encode_sse_frame,
    format_sse_frame,
)

__all__ = [
    "ActiveTurn",
    "InvalidSessionIdError",
    "SSE_KEEPALIVE_FRAME",
    "SessionBusyError",
    "SessionError",
    "SessionManager",
    "SessionNotFoundError",
    "SessionRecord",
    "SessionStateError",
    "StreamBus",
    "WebStreamEvent",
    "create_app",
    "encode_agent_event",
    "encode_sse_frame",
    "format_sse_frame",
    "validate_session_id",
]
