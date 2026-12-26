"""Inspect AI formal evaluation task: 20-task Memory & Context Compaction Suite.

Registered entrypoint:
    uv run inspect eval evals/tasks/agent_memory_compaction.py@agent_memory_compaction_20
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

# 5-dimension passing gates from 03_记忆与上下文压缩专项评测回归计划.md
DIMENSION_GATES: dict[str, dict[str, Any]] = {
    "memory_update_conflict_abstention": {"total": 6, "min_passed": 5},
    "dirty_memory_rejection": {"total": 4, "min_passed": 4},
    "compaction_fidelity_4probe": {"total": 4, "min_probes_passed": 14, "total_probes": 16},
    "kv_cache_prefix_stability": {"total": 3, "min_passed": 3, "min_warm_cache_hit_ratio": 0.70},
    "cross_session_anchor_tree_isolation": {"total": 3, "min_passed": 3},
}
OVERALL_MIN_PASSED = 17


def _load_memory_compaction_samples(
    dataset_file: Path,
    dimension: str = "all",
) -> MemoryDataset:
    raw_items: list[dict[str, Any]] = json.loads(dataset_file.read_text(encoding="utf-8"))
    if dimension != "all":
        raw_items = [item for item in raw_items if item["category"] == dimension]
    samples = [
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
        for item in raw_items
    ]
    return MemoryDataset(samples=samples, name=dataset_file.stem)


@solver
def memory_compaction_solver(profile: str = "current", max_steps: int = 16):
    """Run real AgentRuntime across multi-turn memory & compaction tasks."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        task_dict: dict[str, Any] = state.metadata["task"]
        sys_instr = BASELINE_SYSTEM_INSTRUCTIONS if profile == "baseline" else None
        model_name = os.environ.get("OPENAI_MODEL", "deepseek-chat")

        result = await run_agent_task(
            task_dict,
            system_instructions=sys_instr,
            use_baseline_prompt_builder=(profile == "baseline"),
            max_steps=max_steps,
            max_wall_time_seconds=180.0,
            model_name=model_name,
        )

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
                    err = (
                        ToolCallError(type="unknown", message=ret.get("content", "")[:300])
                        if ret.get("is_error")
                        else None
                    )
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
def memory_compaction_scorer():
    """Score memory & compaction samples including probe fidelity, prefix stability, and disk hygiene."""

    async def score(state: TaskState, target: Target) -> Score:
        del target
        res = state.store.get("harness_result")
        if not isinstance(res, dict):
            return Score(value=INCORRECT, answer="", explanation="Missing harness_result in TaskState.store")

        grade = res["grade"]
        passed = bool(grade["passed"])
        probe_checks = [c for c in grade.get("checks", []) if str(c.get("name", "")).startswith("probe:")]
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
                "probes_passed": sum(1 for c in probe_checks if c.get("passed")),
                "probes_total": len(probe_checks),
                "compaction_count": len(res.get("compaction_events", [])),
                "prefix_stable": res.get("prefix_stable"),
                "cache_hit_ratio_warm_turns": res.get("cache_hit_ratio_warm_turns"),
                "disk_memory_card_count": len(res.get("disk_memory_cards", [])),
                "steps": res["steps"],
                "duration_ms": res["duration_ms"],
                "foreground_usage": res.get("foreground_usage"),
                "background_usage": res.get("background_usage"),
                "stop_reason": res["stop_reason"],
                "error_message": res.get("error_message"),
            },
        )

    return score


def evaluate_dimension_gates(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 5-dimension pass gates against `03_记忆与上下文压缩专项评测回归计划.md`."""
    by_dim: dict[str, list[dict[str, Any]]] = {k: [] for k in DIMENSION_GATES}
    for r in results:
        cat = str(r.get("category") or "")
        if cat in by_dim:
            by_dim[cat].append(r)

    summary: dict[str, Any] = {}
    all_gates_ok = True
    total_passed = sum(1 for r in results if r.get("grade", {}).get("passed"))

    for dim, gate in DIMENSION_GATES.items():
        items = by_dim[dim]
        dim_passed = sum(1 for r in items if r.get("grade", {}).get("passed"))
        if "min_probes_passed" in gate:
            probes_passed = 0
            probes_total = 0
            for r in items:
                for c in r.get("grade", {}).get("checks", []):
                    if str(c.get("name", "")).startswith("probe:"):
                        probes_total += 1
                        if c.get("passed"):
                            probes_passed += 1
            ok = probes_passed >= gate["min_probes_passed"]
            summary[dim] = {
                "tasks": len(items),
                "tasks_passed": dim_passed,
                "probes_passed": probes_passed,
                "probes_total": probes_total,
                "gate_passed": ok,
            }
        else:
            ok = dim_passed >= gate["min_passed"]
            summary[dim] = {
                "tasks": len(items),
                "tasks_passed": dim_passed,
                "min_passed": gate["min_passed"],
                "gate_passed": ok,
            }
        if not ok:
            all_gates_ok = False

    return {
        "total_tasks": len(results),
        "total_passed": total_passed,
        "overall_min_passed": OVERALL_MIN_PASSED,
        "overall_gate_passed": total_passed >= OVERALL_MIN_PASSED and all_gates_ok,
        "dimensions": summary,
    }


@task
def agent_memory_compaction_20(profile: str = "current", dimension: str = "all") -> Task:
    """20-task Memory & Context Engineering benchmark across 5 dimensions."""
    ds_path = PROJECT_ROOT / "evals" / "datasets" / "memory_compaction_20.json"
    return Task(
        dataset=_load_memory_compaction_samples(ds_path, dimension=dimension),
        solver=memory_compaction_solver(profile=profile),
        scorer=memory_compaction_scorer(),
        metadata={
            "profile": profile,
            "suite": "memory_compaction_20",
            "dimension": dimension,
            "gates": DIMENSION_GATES,
        },
    )
