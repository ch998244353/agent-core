"""Diagnostic analyzer for Inspect AI `.eval` logs (single-run and multi-epoch pass@k / pass^k)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from inspect_ai.log import read_eval_log


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_power_k(n: int, c: int, k: int) -> float:
    if n <= 0:
        return 0.0
    return (c / n) ** k


def summarize_eval_log(log_path: Path) -> dict[str, Any]:
    log = read_eval_log(str(log_path))
    samples = log.samples or []

    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tag_counter: Counter[str] = Counter()

    for s in samples:
        score_obj = next(iter(s.scores.values())) if s.scores else None
        meta = (score_obj.metadata or {}) if score_obj else {}
        passed = bool(score_obj and score_obj.value == "C")
        tid = str(meta.get("task_id") or s.id)
        cat = str(meta.get("category") or s.metadata.get("category", "unknown"))
        row = {
            "task_id": tid,
            "epoch": s.epoch,
            "category": cat,
            "difficulty": meta.get("difficulty") or s.metadata.get("difficulty", ""),
            "source_benchmark": meta.get("source_benchmark") or s.metadata.get("source_benchmark", ""),
            "passed": passed,
            "partial_score": float(meta.get("partial_score", 1.0 if passed else 0.0)),
            "explanation": score_obj.explanation if score_obj else "",
            "failure_tags": list(meta.get("failure_tags", [])),
            "checks": list(meta.get("checks", [])),
            "steps": int(meta.get("steps", 0)),
            "duration_ms": float(meta.get("duration_ms", 0.0)),
            "input_tokens": int(meta.get("input_tokens", 0)),
            "output_tokens": int(meta.get("output_tokens", 0)),
            "tool_count": int(meta.get("tool_count", 0)),
            "tools_used": list(meta.get("tools_used", [])),
            "retries": int(meta.get("retries", 0)),
            "stop_reason": str(meta.get("stop_reason", "")),
            "answer_preview": (score_obj.answer or "")[:300] if score_obj else "",
        }
        rows.append(row)
        by_category[cat].append(row)
        by_task[tid].append(row)
        for tag in row["failure_tags"]:
            tag_counter[tag] += 1

    total = len(rows)
    passed_total = sum(1 for r in rows if r["passed"])
    durations = sorted(r["duration_ms"] for r in rows)
    p50 = statistics.median(durations) if durations else 0.0
    p95 = durations[min(len(durations) - 1, int(len(durations) * 0.95))] if durations else 0.0

    cat_summary = {}
    for cat, items in sorted(by_category.items()):
        c_pass = sum(1 for x in items if x["passed"])
        cat_summary[cat] = {
            "total": len(items),
            "passed": c_pass,
            "pass_rate": round(c_pass / len(items), 4) if items else 0.0,
            "avg_steps": round(sum(x["steps"] for x in items) / len(items), 2) if items else 0.0,
            "avg_tools": round(sum(x["tool_count"] for x in items) / len(items), 2) if items else 0.0,
            "avg_tokens": round(sum(x["input_tokens"] + x["output_tokens"] for x in items) / len(items), 1) if items else 0.0,
            "avg_duration_ms": round(sum(x["duration_ms"] for x in items) / len(items), 1) if items else 0.0,
        }

    # Multi-epoch pass@k / pass^k if epochs > 1
    max_trials = max((len(v) for v in by_task.values()), default=1)
    stability = None
    if max_trials > 1:
        per_task_stab = {}
        p1_list, p3_list, pow3_list = [], [], []
        for tid, trials in sorted(by_task.items()):
            n = len(trials)
            c = sum(1 for t in trials if t["passed"])
            k = min(3, n)
            p1 = pass_at_k(n, c, 1)
            pk = pass_at_k(n, c, k)
            powk = pass_power_k(n, c, k)
            p1_list.append(p1)
            p3_list.append(pk)
            pow3_list.append(powk)
            per_task_stab[tid] = {
                "category": trials[0]["category"],
                "trials": n,
                "passed": c,
                "pass_at_1": round(p1, 4),
                f"pass_at_{k}": round(pk, 4),
                f"pass_pow_{k}": round(powk, 4),
                "flaky": 0 < c < n,
            }
        stability = {
            "epochs": max_trials,
            "mean_pass_at_1": round(sum(p1_list) / len(p1_list), 4),
            "mean_pass_at_3": round(sum(p3_list) / len(p3_list), 4),
            "mean_pass_pow_3": round(sum(pow3_list) / len(pow3_list), 4),
            "flaky_tasks": [tid for tid, v in per_task_stab.items() if v["flaky"]],
            "per_task": per_task_stab,
        }

    return {
        "log_file": str(log_path.name),
        "task": log.eval.task,
        "tags": list(log.eval.tags or []),
        "created": str(log.eval.created),
        "total_samples": total,
        "passed": passed_total,
        "pass_rate": round(passed_total / total, 4) if total else 0.0,
        "avg_partial_score": round(sum(r["partial_score"] for r in rows) / total, 4) if total else 0.0,
        "avg_steps": round(sum(r["steps"] for r in rows) / total, 2) if total else 0.0,
        "avg_tools": round(sum(r["tool_count"] for r in rows) / total, 2) if total else 0.0,
        "total_retries": sum(r["retries"] for r in rows),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "p50_duration_ms": round(p50, 1),
        "p95_duration_ms": round(p95, 1),
        "by_category": cat_summary,
        "failure_taxonomy": dict(tag_counter.most_common()),
        "stability": stability,
        "failed_rows": [r for r in rows if not r["passed"]],
        "all_rows": rows,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python analyze_inspect_log.py <path-to-.eval> [--json-out path]")
        raise SystemExit(2)
    log_path = Path(sys.argv[1])
    summary = summarize_eval_log(log_path)

    if "--json-out" in sys.argv:
        idx = sys.argv.index("--json-out")
        out_path = Path(sys.argv[idx + 1])
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== {summary['log_file']} ({summary['tags']}) ===")
    print(
        f"Pass: {summary['passed']}/{summary['total_samples']} ({summary['pass_rate']*100:.1f}%) | "
        f"AvgSteps={summary['avg_steps']} | AvgTools={summary['avg_tools']} | "
        f"Retries={summary['total_retries']} | P50={summary['p50_duration_ms']:.0f}ms P95={summary['p95_duration_ms']:.0f}ms | "
        f"Tokens={summary['total_input_tokens']}+{summary['total_output_tokens']}"
    )
    print("\nBy Category:")
    for cat, st in summary["by_category"].items():
        print(
            f"  - {cat:22s}: {st['passed']:2d}/{st['total']:2d} ({st['pass_rate']*100:5.1f}%) | "
            f"steps={st['avg_steps']} tools={st['avg_tools']} tok={st['avg_tokens']:.0f} dur={st['avg_duration_ms']:.0f}ms"
        )
    if summary["failure_taxonomy"]:
        print("\nFailure Taxonomy:", summary["failure_taxonomy"])
    if summary["stability"]:
        st = summary["stability"]
        print(
            f"\nStability ({st['epochs']}x): pass@1={st['mean_pass_at_1']*100:.1f}% | "
            f"pass@3={st['mean_pass_at_3']*100:.1f}% | pass^3={st['mean_pass_pow_3']*100:.1f}% | "
            f"flaky={st['flaky_tasks']}"
        )
    if summary["failed_rows"]:
        print(f"\nFailed Samples ({len(summary['failed_rows'])}):")
        for r in summary["failed_rows"]:
            print(f"  * {r['task_id']} (ep={r['epoch']}, {r['category']}, steps={r['steps']}, tools={r['tools_used']}):")
            print(f"    -> {r['explanation'][:240]}")


if __name__ == "__main__":
    main()
