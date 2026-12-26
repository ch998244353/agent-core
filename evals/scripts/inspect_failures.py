"""Print concise trace diagnostics for failed samples in an Inspect AI `.eval` log."""

from __future__ import annotations

import sys
from inspect_ai.log import read_eval_log


def main() -> None:
    log_path = sys.argv[1]
    log = read_eval_log(log_path)
    for s in log.samples or []:
        sc = next(iter(s.scores.values()))
        if sc.value == "C":
            continue
        hr = s.store["harness_result"]
        print("=" * 72)
        print(
            f"{hr['task_id']} ({hr['category']}) ep={s.epoch} stop={hr['stop_reason']} "
            f"steps={hr['steps']} tools={len(hr['tool_calls'])}"
        )
        print("EXPLAIN:", sc.explanation[:350])
        ans = (hr["final_text"] or "").replace("\n", " ")
        print("ANSWER :", ans[:280])
        for i, tc in enumerate(hr["tool_calls"][:12]):
            args_s = str(tc["args"]).replace("\n", " ")[:120]
            out_s = str(tc["content"]).replace("\n", " ")[:140]
            print(f"  TC[{i:02d}] {tc['tool_name']}({args_s}) -> err={tc['is_error']} | {out_s}")
        if len(hr["tool_calls"]) > 12:
            print(f"  ... ({len(hr['tool_calls']) - 12} more tool calls)")


if __name__ == "__main__":
    main()
