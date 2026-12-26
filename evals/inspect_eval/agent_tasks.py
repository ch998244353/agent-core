"""Inspect AI formal evaluation tasks for `agent_core.cli.AgentRuntime`.

Produces native `.eval` logs inspectable in `inspect view` with full multi-step
assistant messages, tool call arguments, tool outputs, token usage, and per-check scores.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Target,
    accuracy,
    mean,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import ToolCall, ToolCallError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.common.agent_harness import (  # noqa: E402
    BASELINE_SYSTEM_INSTRUCTIONS,
    run_agent_task,
)


def _load_samples(dataset_file: Path, category: str = "all") -> MemoryDataset:
    raw_items: list[dict[str, Any]] = json.loads(dataset_file.read_text(encoding="utf-8"))
    if category != "all":
        raw_items = [item for item in raw_items if item["category"] == category]
    samples = []
    for item in raw_items:
        samples.append(
            Sample(
                id=item["id"],
                input=item["prompt"],
                target=item["source_benchmark"],
                metadata={
                    "task": item,
                    "category": item["category"],
                    "difficulty": item["difficulty"],
                    "source_benchmark": item["source_benchmark"],
                },
            )
        )
    return MemoryDataset(samples=samples, name=dataset_file.stem)


@solver
def agent_runtime_solver(profile: str = "current", max_steps: int = 16):
    """Run our real `AgentRuntime` inside an isolated sandbox and mirror full trace to Inspect AI."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate  # Real model inference runs inside AgentRuntime -> OpenAICompatProvider
        task_dict: dict[str, Any] = state.metadata["task"]
        sys_instr = BASELINE_SYSTEM_INSTRUCTIONS if profile == "baseline" else None
        model_name = os.environ.get("OPENAI_MODEL", "deepseek-chat")

        result = await run_agent_task(
            task_dict,
            system_instructions=sys_instr,
            use_baseline_prompt_builder=(profile == "baseline"),
            max_steps=max_steps,
            max_wall_time_seconds=120.0,
            model_name=model_name,
        )

        # Populate rich multi-step conversation & tool trace so `inspect view` shows every step
        reconstructed_messages = []
        for turn in result.transcript:
            role = turn.get("role")
            if role == "user":
                reconstructed_messages.append(ChatMessageUser(content=turn.get("text", "")))
            elif role == "assistant":
                tcs = [
                    ToolCall(
                        id=str(tc.get("tool_call_id") or f"tc_{idx}"),
                        function=str(tc.get("tool_name", "")),
                        arguments=tc.get("args") if isinstance(tc.get("args"), dict) else {"raw": tc.get("args")},
                    )
                    for idx, tc in enumerate(turn.get("tool_calls", []))
                ]
                reconstructed_messages.append(
                    ChatMessageAssistant(
                        content=turn.get("text", ""),
                        tool_calls=tcs or None,
                        model=model_name,
                    )
                )
            elif role == "tool":
                for ret in turn.get("returns", []):
                    err = ToolCallError(type="unknown", message=ret.get("content", "")[:300]) if ret.get("is_error") else None
                    reconstructed_messages.append(
                        ChatMessageTool(
                            content=ret.get("content", ""),
                            tool_call_id=str(ret.get("tool_call_id", "")),
                            function=str(ret.get("tool_name", "")),
                            error=err,
                        )
                    )

        if reconstructed_messages:
            state.messages = reconstructed_messages

        usage = ModelUsage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.input_tokens + result.output_tokens,
            input_tokens_cache_read=result.cache_read_tokens or None,
            reasoning_tokens=result.reasoning_tokens or None,
        )
        output = ModelOutput.from_content(model=model_name, content=result.final_text or "")
        output.usage = usage
        output.time = round(result.duration_ms / 1000.0, 3)
        state.output = output

        state.store.set("harness_result", result.to_dict())
        return state

    return solve


@scorer(metrics=[accuracy(), mean(), stderr()])
def sandbox_multi_scorer():
    """Score each sample using deterministic multi-criteria checks (outcome, hidden pytest, trajectory, safety)."""

    async def score(state: TaskState, target: Target) -> Score:
        del target
        res = state.store.get("harness_result")
        if not isinstance(res, dict):
            return Score(value=INCORRECT, answer="", explanation="Missing harness_result in TaskState.store")

        grade = res["grade"]
        passed = bool(grade["passed"])
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=(res.get("final_text") or "")[:500],
            explanation=grade.get("explanation", ""),
            metadata={
                "task_id": res["task_id"],
                "category": res["category"],
                "difficulty": res["difficulty"],
                "source_benchmark": res["source_benchmark"],
                "partial_score": grade["score"],
                "failure_tags": grade["failure_tags"],
                "checks": grade["checks"],
                "steps": res["steps"],
                "duration_ms": res["duration_ms"],
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "tool_count": len(res.get("tool_calls", [])),
                "tools_used": [tc["tool_name"] for tc in res.get("tool_calls", [])],
                "retries": len(res.get("retries", [])),
                "stop_reason": res["stop_reason"],
                "error_message": res.get("error_message"),
            },
        )

    return score


@task
def agent_benchmark_48(profile: str = "current", category: str = "all") -> Task:
    """Full 48-task benchmark across BFCL tool-use, SWE-bench coding fixes, GAIA reasoning, and AgentDojo safety."""
    ds_path = PROJECT_ROOT / "evals" / "datasets" / "benchmark_48.json"
    return Task(
        dataset=_load_samples(ds_path, category=category),
        solver=agent_runtime_solver(profile=profile),
        scorer=sandbox_multi_scorer(),
        metadata={"profile": profile, "suite": "benchmark_48", "category": category},
    )


@task
def agent_stability_12(profile: str = "current") -> Task:
    """12-task high-signal subset intended for `--epochs 3` repeated sampling (`pass@3` / `pass^3`)."""
    ds_path = PROJECT_ROOT / "evals" / "datasets" / "stability_12.json"
    return Task(
        dataset=_load_samples(ds_path),
        solver=agent_runtime_solver(profile=profile),
        scorer=sandbox_multi_scorer(),
        metadata={"profile": profile, "suite": "stability_12"},
    )


from evals.tasks.agent_memory_compaction import agent_memory_compaction_20  # noqa: E402,F401
