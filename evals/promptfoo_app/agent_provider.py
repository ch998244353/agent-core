"""Promptfoo Custom Python Provider wrapping our real `agent_core.cli.AgentRuntime`.

Supports side-by-side comparison in Promptfoo UI via provider `config.profile`:
- `baseline`: runs with the original M05 baseline system instructions
- `current`: runs with the live `DEFAULT_SYSTEM_INSTRUCTIONS` in `src/agent_core/cli.py`
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.common.agent_harness import (  # noqa: E402
    BASELINE_SYSTEM_INSTRUCTIONS,
    run_agent_task,
)

_BENCHMARK_CACHE: dict[str, dict[str, Any]] | None = None


def _load_task_map() -> dict[str, dict[str, Any]]:
    global _BENCHMARK_CACHE
    if _BENCHMARK_CACHE is None:
        ds_path = PROJECT_ROOT / "evals" / "datasets" / "benchmark_48.json"
        items = json.loads(ds_path.read_text(encoding="utf-8"))
        _BENCHMARK_CACHE = {item["id"]: item for item in items}
    return _BENCHMARK_CACHE


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Promptfoo synchronous entrypoint calling async `run_agent_task`."""
    cfg = options.get("config", {}) or {}
    profile = cfg.get("profile", "current")
    vars_dict = context.get("vars", {}) or {}
    task_id = vars_dict.get("task_id")

    task_map = _load_task_map()
    if task_id and task_id in task_map:
        task = task_map[task_id]
    else:
        task = {
            "id": task_id or "ADHOC",
            "category": vars_dict.get("category", "adhoc"),
            "source_benchmark": "Promptfoo Ad-hoc",
            "difficulty": "medium",
            "prompt": prompt,
            "workspace_files": {},
            "permission_mode": "allow_workspace_writes",
            "grading": {},
        }

    sys_instr = BASELINE_SYSTEM_INSTRUCTIONS if profile == "baseline" else None
    result = asyncio.run(
        run_agent_task(
            task,
            system_instructions=sys_instr,
            use_baseline_prompt_builder=(profile == "baseline"),
            max_steps=int(cfg.get("max_steps", 16)),
            max_wall_time_seconds=float(cfg.get("max_wall_time_seconds", 120.0)),
        )
    )

    tool_summary = [f"{tc.tool_name}({'ERR' if tc.is_error else 'ok'})" for tc in result.tool_calls]
    # Pack rich output + metadata so Promptfoo UI table displays answer AND grade/trace cleanly
    return {
        "output": result.final_text or f"[{result.stop_reason}] {result.error_message or '(empty output)'}",
        "tokenUsage": {
            "total": result.input_tokens + result.output_tokens,
            "prompt": result.input_tokens,
            "completion": result.output_tokens,
        },
        "metadata": {
            "task_id": result.task_id,
            "category": result.category,
            "source_benchmark": result.source_benchmark,
            "profile": profile,
            "passed": result.grade.passed,
            "score": result.grade.score,
            "explanation": result.grade.explanation,
            "failure_tags": result.grade.failure_tags,
            "steps": result.steps,
            "duration_ms": round(result.duration_ms, 1),
            "stop_reason": result.stop_reason,
            "tools_used": tool_summary,
            "tool_count": len(result.tool_calls),
            "retries": len(result.retries),
        },
    }
