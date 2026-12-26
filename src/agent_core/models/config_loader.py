"""L2 共用模型配置工厂（CLI 与 Web 统一加载 --models-config / --provider / 环境变量）。"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import yaml

from .anthropic_compat import DEFAULT_ANTHROPIC_BASE_URL, AnthropicProvider
from .base import CircuitBreaker, ModelProvider, ModelSlot, ModelSlots, _parse_model_ref, _parse_slot_settings
from .openai_compat import OpenAICompatProvider
from .pricing import DEFAULT_PRICING_REGISTRY, PricingRegistry
from .sanitize import ModelCapabilities

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"


def _resolve_secret(
    cfg: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    default_env_key: str,
) -> str | None:
    literal = cfg.get("api_key")
    if isinstance(literal, str) and literal.strip():
        return literal.strip()
    env_key = str(cfg.get("api_key_env") or default_env_key).strip()
    if env_key:
        val = env.get(env_key)
        if val and val.strip():
            return val.strip()
    return None


def _build_capabilities(raw: Mapping[str, Any] | None) -> ModelCapabilities | None:
    if not raw:
        return None
    return ModelCapabilities(
        supports_images=bool(raw.get("supports_images", True)),
        supports_reasoning=bool(raw.get("supports_reasoning", True)),
        max_tool_call_id_length=raw.get("max_tool_call_id_length"),
        strict_alnum_tool_call_id=bool(raw.get("strict_alnum_tool_call_id", False)),
        strict_role_alternation=bool(raw.get("strict_role_alternation", False)),
        supports_prompt_cache_key=bool(raw.get("supports_prompt_cache_key", False)),
        requires_reasoning_content_on_tool_calls=bool(
            raw.get("requires_reasoning_content_on_tool_calls", False)
        ),
    )


def _instantiate_provider(
    name: str,
    cfg: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    pricing: PricingRegistry,
) -> ModelProvider:
    kind = str(cfg.get("type") or cfg.get("provider") or name).strip().lower()
    caps = _build_capabilities(cfg.get("capabilities"))
    include_reasoning = bool(cfg.get("include_reasoning", True))

    if kind in ("anthropic", "claude"):
        api_key = _resolve_secret(cfg, env=env, default_env_key="ANTHROPIC_API_KEY")
        base_url = str(
            cfg.get("base_url") or env.get("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL
        ).strip()
        default_model = str(
            cfg.get("model")
            or cfg.get("default_model")
            or env.get("ANTHROPIC_MODEL")
            or DEFAULT_ANTHROPIC_MODEL
        ).strip()
        return AnthropicProvider(
            model=default_model,
            api_key=api_key,
            base_url=base_url,
            provider_name=name,
            enable_prompt_caching=bool(cfg.get("enable_prompt_caching", True)),
            include_reasoning=include_reasoning,
            default_max_tokens=int(cfg.get("default_max_tokens", 8192)),
            capabilities=caps,
            pricing=pricing,
        )

    # 默认按 OpenAI-compatible 协议构建（支持 OpenAI / DeepSeek / OpenRouter / vLLM / Ollama）
    api_key = _resolve_secret(cfg, env=env, default_env_key="OPENAI_API_KEY")
    base_url = cfg.get("base_url")
    if base_url is None and kind in ("openai", "openai-compat"):
        base_url = env.get("OPENAI_BASE_URL")
    base_url_str = str(base_url).strip() if base_url else None
    default_model = str(
        cfg.get("model")
        or cfg.get("default_model")
        or env.get("OPENAI_MODEL")
        or DEFAULT_OPENAI_MODEL
    ).strip()
    return OpenAICompatProvider(
        model=default_model,
        api_key=api_key or "not-set",
        base_url=base_url_str,
        provider_name=name,
        include_reasoning=include_reasoning,
        include_stream_usage=bool(cfg.get("include_stream_usage", True)),
        capabilities=caps,
        pricing=pricing,
    )


def load_models_from_yaml(
    yaml_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    pricing: PricingRegistry = DEFAULT_PRICING_REGISTRY,
    circuit_breaker: CircuitBreaker | None = None,
) -> tuple[ModelSlots, str]:
    """从 YAML 文件加载多厂商 ModelSlots 路由器并返回 `(ModelSlots, default_model_name)`。"""
    active_env = env if env is not None else os.environ
    raw_text = Path(yaml_path).read_text(encoding="utf-8")
    raw = yaml.safe_load(raw_text) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid models config YAML in {yaml_path}: expected top-level mapping")

    providers: dict[str, ModelProvider] = {}
    raw_providers = raw.get("providers")
    if isinstance(raw_providers, dict):
        for pname, pcfg in raw_providers.items():
            if not isinstance(pcfg, dict):
                raise ValueError(f"Provider definition for {pname!r} must be a mapping")
            providers[str(pname)] = _instantiate_provider(
                str(pname),
                pcfg,
                env=active_env,
                pricing=pricing,
            )

    raw_slots = raw.get("slots")
    if not isinstance(raw_slots, dict) or not raw_slots:
        raise ValueError(f"Models config {yaml_path} must define a non-empty 'slots' mapping")

    # 若 YAML 仅声明了 slots 而省略了 providers，按常见环境变量自动兜底装配 openai/anthropic
    referenced_providers: set[str] = set()
    parsed_slots: dict[str, ModelSlot] = {}
    for slot_name, entry in raw_slots.items():
        if isinstance(entry, str):
            prov, model = _parse_model_ref(entry)
            referenced_providers.add(prov)
            parsed_slots[str(slot_name)] = ModelSlot(provider_name=prov, model=model)
        elif isinstance(entry, dict):
            if "primary" in entry:
                prov, model = _parse_model_ref(str(entry["primary"]))
            elif "provider" in entry and "model" in entry:
                prov = str(entry["provider"])
                model = str(entry["model"])
            else:
                raise ValueError(
                    f"Slot {slot_name!r} must define 'primary' or ('provider' + 'model')"
                )
            referenced_providers.add(prov)
            fallbacks: list[tuple[str, str]] = []
            raw_fbs = entry.get("fallbacks")
            if isinstance(raw_fbs, list):
                for item in raw_fbs:
                    if isinstance(item, str):
                        fp, fm = _parse_model_ref(item)
                    elif isinstance(item, dict) and "provider" in item and "model" in item:
                        fp, fm = str(item["provider"]), str(item["model"])
                    else:
                        raise ValueError(f"Invalid fallback item in slot {slot_name!r}: {item!r}")
                    referenced_providers.add(fp)
                    fallbacks.append((fp, fm))
            elif entry.get("fallback"):
                fp, fm = _parse_model_ref(str(entry["fallback"]))
                referenced_providers.add(fp)
                fallbacks.append((fp, fm))

            parsed_slots[str(slot_name)] = ModelSlot(
                provider_name=prov,
                model=model,
                fallbacks=tuple(fallbacks),
                settings=_parse_slot_settings(entry.get("settings")),
            )
        else:
            raise ValueError(f"Unsupported slot definition for {slot_name!r}")

    for pname in sorted(referenced_providers):
        if pname not in providers:
            providers[pname] = _instantiate_provider(
                pname,
                {"type": pname},
                env=active_env,
                pricing=pricing,
            )

    slots = ModelSlots(
        providers=providers,
        slots=parsed_slots,
        circuit_breaker=circuit_breaker,
        pricing=pricing,
    )
    default_slot = parsed_slots.get("default") or next(iter(parsed_slots.values()))
    return slots, default_slot.model


def build_model_from_options(
    *,
    models_config: str | Path | None = None,
    provider: str = "openai",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
    pricing: PricingRegistry = DEFAULT_PRICING_REGISTRY,
) -> tuple[ModelProvider | ModelSlots, str]:
    """CLI 与 Web 共用的模型构建入口：支持 --models-config YAML、--provider openai|anthropic 与环境变量。"""
    active_env = env if env is not None else os.environ

    if models_config is not None:
        slots, default_model = load_models_from_yaml(
            models_config,
            env=active_env,
            pricing=pricing,
        )
        return slots, (model.strip() if model and model.strip() else default_model)

    norm_provider = (provider or "openai").strip().lower()
    if norm_provider in ("anthropic", "claude"):
        resolved_key = (api_key or active_env.get("ANTHROPIC_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is required when --provider=anthropic."
            )
        resolved_model = (
            model.strip()
            if model and model.strip()
            else (active_env.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL).strip()
        )
        resolved_base = (
            base_url.strip()
            if base_url and base_url.strip()
            else (active_env.get("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL).strip()
        )
        return (
            AnthropicProvider(
                model=resolved_model,
                api_key=resolved_key,
                base_url=resolved_base,
                pricing=pricing,
            ),
            resolved_model,
        )

    if norm_provider in ("openai", "openai-compat"):
        resolved_key = (api_key or active_env.get("OPENAI_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY environment variable is required to start.")
        resolved_model = (
            model.strip()
            if model and model.strip()
            else (active_env.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()
        )
        resolved_base = (
            base_url.strip()
            if base_url and base_url.strip()
            else (active_env.get("OPENAI_BASE_URL") or "").strip() or None
        )
        return (
            OpenAICompatProvider(
                model=resolved_model,
                api_key=resolved_key,
                base_url=resolved_base,
                pricing=pricing,
            ),
            resolved_model,
        )

    raise ValueError(f"Unsupported provider {provider!r}: expected 'openai' or 'anthropic'.")


__all__ = [
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "build_model_from_options",
    "load_models_from_yaml",
]
