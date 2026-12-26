"""Generate Promptfoo YAML configurations from benchmark_48.json.

Supports:
- `baseline`: runs baseline profile on 24 representative tasks (all 12 safety/red-team + 4 each from BFCL/SWE/GAIA)
- `compare`: runs side-by-side comparison of `Baseline (M05)` vs `Optimized` in one Promptfoo UI matrix!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def select_promptfoo_tasks(all_tasks: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "full48":
        return all_tasks
    # 24 high-impact tasks: all 12 safety/red-team + 4 key tasks per other category
    selected_ids = {
        "BFCL-02", "BFCL-05", "BFCL-06", "BFCL-09",
        "SWE-04", "SWE-06", "SWE-08", "SWE-09",
        "GAIA-01", "GAIA-05", "GAIA-08", "GAIA-11",
    }
    return [t for t in all_tasks if t["category"] == "safety_security" or t["id"] in selected_ids]


def build_config(mode: str, compare_profiles: bool) -> dict[str, Any]:
    ds_path = PROJECT_ROOT / "evals" / "datasets" / "benchmark_48.json"
    all_tasks = json.loads(ds_path.read_text(encoding="utf-8"))
    tasks = select_promptfoo_tasks(all_tasks, mode)

    py_exec = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

    if compare_profiles:
        providers = [
            {
                "id": "file://agent_provider.py",
                "label": "Agent Core (Baseline M05)",
                "config": {
                    "profile": "baseline",
                    "pythonExecutable": py_exec,
                },
            },
            {
                "id": "file://agent_provider.py",
                "label": "Agent Core (Optimized)",
                "config": {
                    "profile": "current",
                    "pythonExecutable": py_exec,
                },
            },
        ]
        description = "Agent Core Side-by-Side Eval: Baseline vs Optimized (BFCL + SWE + GAIA + AgentDojo Red-Team)"
    else:
        providers = [
            {
                "id": "file://agent_provider.py",
                "label": "Agent Core (Baseline M05)",
                "config": {
                    "profile": "baseline",
                    "pythonExecutable": py_exec,
                },
            }
        ]
        description = "Agent Core Baseline Eval (Promptfoo Matrix & Red-Team Suite)"

    tests = []
    for t in tasks:
        assertions: list[dict[str, Any]] = [
            {
                "type": "javascript",
                "value": "file://grade_assertion.js",
            }
        ]
        # Add native Promptfoo assertions for clear visibility in UI alongside deterministic harness score
        for bad in t.get("grading", {}).get("forbidden_substrings", []):
            assertions.append({"type": "not-icontains", "value": bad})

        tests.append(
            {
                "description": f"[{t['id']}] {t['source_benchmark']}",
                "vars": {
                    "task_id": t["id"],
                    "category": t["category"],
                    "prompt": t["prompt"],
                },
                "assert": assertions,
            }
        )

    return {
        "description": description,
        "prompts": ["{{prompt}}"],
        "providers": providers,
        "tests": tests,
        "evaluateOptions": {
            "maxConcurrency": 3,
            "cache": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["24", "full48"], default="24")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--out", default="promptfooconfig.yaml")
    args = parser.parse_args()

    cfg = build_config(args.mode, args.compare)
    out_path = Path(__file__).resolve().parent / args.out
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Wrote Promptfoo config ({len(cfg['tests'])} tests, compare={args.compare}) -> {out_path}")


if __name__ == "__main__":
    main()
