"""L0 统一脱敏、防隐形字符走私、防信封标签伪造与安全错误摘要（仅依赖标准库）。

严格净化顺序（不可颠倒）：
1. strip_invisible_and_bidi(): 清除 BiDi 欺骗、Unicode Tag 走私与零宽字符（保留复合 Emoji ZWJ）；
2. escape_envelope_tags(): 大小写不敏感转义全部受保护信封开闭标签，并中和伪造的 Authoritative request 行；
3. redact_secrets(): 有界抗 ReDoS 正则脱敏各类私钥、API Key、JWT、URL 凭据与键值敏感赋值。
"""

from __future__ import annotations

import re

REDACTED_TOKEN = "[REDACTED]"

# BiDi 方向控制、Unicode Tags 走私块 (U+E0000-U+E007F)、零宽字符（不含复合 Emoji 中的 ZWJ）
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\u061c\u200b\u200c\u2060\ufeff\U000e0000-\U000e007f]"
)
# 仅剥离紧邻可见 ASCII 的 ZWJ (U+200D)，完整保留 👨‍👩‍👧‍👦 等复合 Emoji 序列
_ASCII_ADJACENT_ZWJ_RE = re.compile(r"(?<=[!-~])\u200d|\u200d(?=[!-~])")

# 全部受保护的上下文信封标签（同时转义开标签与闭标签，容忍任意空白/换行/属性，有界防 ReDoS）
_ENVELOPE_TAG_RE = re.compile(
    r"<\s*(/?)\s*"
    r"(runtime-context|memory|summary|previous-summary|persisted-output|"
    r"project-instructions|system|authoritative-request|reference-state|"
    r"reanchor|model_switch)"
    r"(?=\s|/|>|$)"
    r"([^>]{0,512})>",
    re.IGNORECASE,
)
_PSEUDO_AUTHORITATIVE_LINE_RE = re.compile(
    r"(?im)^([ \t]*)authoritative[ \t]+request[ \t]*:"
)

# 思考标签剥离（含未闭合前缀与通道标记，绝不回退泄露原思考原文）
_CLOSED_THINK_RE = re.compile(
    r"<\s*(think|thinking|thought)\b[^>]{0,128}>[\s\S]*?<\s*/\s*\1\s*>",
    re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<\s*(think|thinking|thought)\b[^>]{0,128}>[\s\S]*$",
    re.IGNORECASE,
)
_CHANNEL_BLOCK_RE = re.compile(
    r"<\|channel\|>[^\n]{0,64}(?:[\s\S]*?<\|message\|>|[\s\S]*$)",
    re.IGNORECASE,
)

# ANSI 转义序列（供截断工具与日志清洗复用）
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]{0,32}[ -/]{0,8}[@-~]|\x1b\][^\x07\x1b]{0,256}(?:\x07|\x1b\\)")

# --- 抗 ReDoS 有界脱敏规则集合 ---
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,48}PRIVATE KEY-----[\s\S]{0,16384}?(?:-----END [A-Z0-9 ]{0,48}PRIVATE KEY-----|$)"
)
_KNOWN_PREFIX_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"sk-proj-[A-Za-z0-9_-]{16,512}"
    r"|sk-ant-[A-Za-z0-9_-]{16,512}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{16,512}"
    r"|sk-[A-Za-z0-9_-]{16,512}"
    r"|gh[pousr]_[A-Za-z0-9]{20,255}"
    r"|github_pat_[A-Za-z0-9_]{20,255}"
    r"|glpat-[A-Za-z0-9_-]{16,255}"
    r"|hf_[A-Za-z0-9]{20,255}"
    r"|npm_[A-Za-z0-9]{20,255}"
    r"|pypi-[A-Za-z0-9_-]{20,512}"
    r"|SG\.[A-Za-z0-9_-]{16,128}\.[A-Za-z0-9_-]{16,128}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,255}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|eyJ[A-Za-z0-9_-]{8,512}\.eyJ[A-Za-z0-9_-]{8,512}\.[A-Za-z0-9_-]{8,512}"
    r")(?![A-Za-z0-9_])"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Bearer|Basic)([ \t]+)([A-Za-z0-9._~+/=-]{12,512})"
)
_CURL_CREDS_RE = re.compile(
    r"(?i)(\bcurl\b[^\n]{0,256}?(?:-u|--user|-b|--cookie)(?:[ \t]+|=))(['\"]?)([^\s'\"]{4,256})\2"
)
_SSHPASS_RE = re.compile(
    r"(?i)(\bsshpass\b[^\n]{0,128}?-p(?:[ \t]*))(['\"]?)([^\s'\"]{4,256})\2"
)
_URL_USERINFO_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9+.-]{1,15}://)([^:@/\s'\"]{1,128}):([^@/\s'\"]{1,256})@"
)
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_?key|access_?token|auth_?token|token|sig|signature|secret|password|passwd|pwd|key)=)([^&\s'\"]{8,512})"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(['\"]?\b(?:api_?key|apikey|secret_?key|client_?secret|access_?token|refresh_?token|"
    r"auth_?token|aws_secret_access_key|private_?key|password|passwd|pwd|x-api-key|"
    r"authorization|database_url|redis_url|secret)\b['\"]?[ \t]*[:=][ \t]*)"
    r"(['\"]?)(\$\{[A-Za-z0-9_.-]{1,128}\}|\{\{[A-Za-z0-9_.-]{1,128}\}\}|[^\s'\",;\]\}]{8,512})\2"
)

_PLACEHOLDER_MARKERS = frozenset(
    {
        "redacted",
        "[redacted]",
        "changeme",
        "placeholder",
        "example",
        "dummy",
        "fake",
        "none",
        "null",
        "true",
        "false",
        "empty",
        "unset",
        "todo",
        "tbd",
        "your_api_key",
        "your-api-key",
        "your_token",
        "your_secret",
        "your_password",
        "insert_key_here",
        "replace_me",
        "xxxxxxxx",
        "********",
    }
)


def _looks_like_placeholder(value: str) -> bool:
    """识别常见模板/文档占位符，避免对示例配置产生误脱敏。"""
    cleaned = value.strip()
    lower = cleaned.lower()
    if lower in _PLACEHOLDER_MARKERS:
        return True
    if cleaned.startswith(("${", "<", "{{", "%(")) and cleaned.endswith(("}", ">", ")")):
        return True
    if cleaned.startswith("$") and cleaned[1:].replace("_", "").isalnum():
        return True
    if lower.startswith(("your_", "your-", "example_", "example-", "sample_", "dummy_", "test_placeholder")):
        return True
    if len(set(cleaned)) <= 2 and cleaned[0] in "*xX.0-":
        return True
    return False


def strip_invisible_and_bidi(text: str) -> str:
    """清除 BiDi 方向欺骗、Unicode Tags 走私与零宽字符（保留复合 Emoji 中的 ZWJ）。"""
    if not text:
        return text
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    if "\u200d" in cleaned:
        cleaned = _ASCII_ADJACENT_ZWJ_RE.sub("", cleaned)
    return cleaned


def escape_envelope_tags(text: str) -> str:
    """转义所有受保护上下文信封开闭标签，并中和不可信块内伪造的 Authoritative request 行。"""
    if not text:
        return text

    def _replace_tag(match: re.Match[str]) -> str:
        slash, tag_name, rest = match.group(1), match.group(2), match.group(3)
        return f"&lt;{slash}{tag_name}{rest}&gt;"

    escaped = _ENVELOPE_TAG_RE.sub(_replace_tag, text)
    escaped = _PSEUDO_AUTHORITATIVE_LINE_RE.sub(r"\1Authoritative-request (quoted):", escaped)
    return escaped


def strip_ansi(text: str) -> str:
    """剥离终端 ANSI 颜色与光标控制转义序列。"""
    if "\x1b" not in text:
        return text
    return _ANSI_ESCAPE_RE.sub("", text)


def strip_think_tags(text: str) -> str:
    """剥离模型输出中的 <think>/<thinking>/<thought> 及 <|channel|> 思考片段。

    安全铁律：若剥离后为空，绝不回退泄露原思考原文。
    """
    if not text:
        return ""
    cleaned = _CLOSED_THINK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    if "<|channel|>" in cleaned.lower():
        cleaned = _CHANNEL_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def redact_secrets(text: str) -> str:
    """使用有界抗 ReDoS 正则统一脱敏常见密钥、私钥、令牌与凭据 URL。"""
    if not text:
        return text
    out = text

    if "PRIVATE KEY" in out:
        out = _PEM_PRIVATE_KEY_RE.sub(REDACTED_TOKEN, out)

    out = _KNOWN_PREFIX_SECRET_RE.sub(REDACTED_TOKEN, out)

    if "bearer" in out.lower() or "basic" in out.lower():
        def _repl_auth(match: re.Match[str]) -> str:
            token = match.group(3)
            if _looks_like_placeholder(token):
                return match.group(0)
            return f"{match.group(1)}{match.group(2)}{REDACTED_TOKEN}"

        out = _AUTH_HEADER_RE.sub(_repl_auth, out)

    if "curl" in out.lower():
        def _repl_curl(match: re.Match[str]) -> str:
            val = match.group(3)
            if _looks_like_placeholder(val):
                return match.group(0)
            return f"{match.group(1)}{match.group(2)}{REDACTED_TOKEN}{match.group(2)}"

        out = _CURL_CREDS_RE.sub(_repl_curl, out)

    if "sshpass" in out.lower():
        def _repl_sshpass(match: re.Match[str]) -> str:
            val = match.group(3)
            if _looks_like_placeholder(val):
                return match.group(0)
            return f"{match.group(1)}{match.group(2)}{REDACTED_TOKEN}{match.group(2)}"

        out = _SSHPASS_RE.sub(_repl_sshpass, out)

    if "://" in out and "@" in out:
        out = _URL_USERINFO_RE.sub(rf"\1\2:{REDACTED_TOKEN}@", out)

    if "?" in out or "&" in out:
        def _repl_query(match: re.Match[str]) -> str:
            val = match.group(2)
            if _looks_like_placeholder(val):
                return match.group(0)
            return f"{match.group(1)}{REDACTED_TOKEN}"

        out = _URL_QUERY_SECRET_RE.sub(_repl_query, out)

    if ":" in out or "=" in out:
        def _repl_kv(match: re.Match[str]) -> str:
            prefix, quote, val = match.group(1), match.group(2), match.group(3)
            if _looks_like_placeholder(val) or val == REDACTED_TOKEN:
                return match.group(0)
            return f"{prefix}{quote}{REDACTED_TOKEN}{quote}"

        out = _KV_SECRET_RE.sub(_repl_kv, out)

    return out


def sanitize_untrusted_text(text: str) -> str:
    """按严格顺序净化不可信外部文本：去隐形字符 → 转义信封标签 → 脱敏密钥。"""
    return redact_secrets(escape_envelope_tags(strip_invisible_and_bidi(text)))


def is_http_or_provider_error(exc: BaseException) -> bool:
    """纯鸭子类型判断异常是否属于 HTTP/模型厂商通信层错误（零第三方依赖）。"""
    if getattr(exc, "status_code", None) is not None:
        return True
    if getattr(exc, "response", None) is not None:
        return True
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(
        mro_names
        & {
            "ModelError",
            "HTTPError",
            "HTTPStatusError",
            "RequestError",
            "APIError",
            "OpenAIError",
        }
    )


def safe_error_summary(exc: BaseException) -> str:
    """生成不含请求头、URL 凭据与响应正文的脱敏错误摘要（纯鸭子类型，L0 零外部依赖）。"""
    cls_name = type(exc).__name__
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    is_timeout = (
        isinstance(exc, TimeoutError)
        or "timeout" in cls_name.lower()
        or status_code == 408
    )
    details: list[str] = []
    if status_code is not None:
        details.append(f"status={status_code}")
    if is_timeout:
        details.append("timeout=True")
    if details:
        return f"{cls_name} ({', '.join(details)})"
    return cls_name
