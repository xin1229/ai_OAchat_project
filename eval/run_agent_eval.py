"""Agent 稳定性离线评测 runner。

依据 eval/agent_eval_dataset.jsonl 逐条调用对话编排，统计三项核心指标：
    - 工具调用成功率 (tool_success_rate)
    - 任务完成率 (task_completion_rate)
    - 平均调用轮数 (avg_rounds)

依赖真实后端（MySQL / MCP Server / Ollama）。单条失败不会中断整体评测，
后端不可用时对应样例计入失败，便于定位。

运行：
    python3 -m eval.run_agent_eval
    python3 -m eval.run_agent_eval --agent oa-assistant --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from app.ai.agent import agent_metrics
from app.api.schema.chatSchema import UserInput
from app.services.conversation_service import invoke_conversation

DATASET_PATH = Path(__file__).with_name("agent_eval_dataset.jsonl")


def load_dataset(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
            if limit and len(items) >= limit:
                break
    return items


def _keywords_hit(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    return any(kw.lower() in answer.lower() for kw in keywords)


async def evaluate(agent_id: str, limit: int | None) -> dict[str, Any]:
    dataset = load_dataset(DATASET_PATH, limit)
    agent_metrics.reset()

    per_item: list[dict[str, Any]] = []
    answer_hits = 0
    for item in dataset:
        thread_id = f"eval-{item['id']}"
        user_input = UserInput(
            message=item["question"], agent_id=agent_id, thread_id=thread_id
        )
        record: dict[str, Any] = {"id": item["id"], "category": item.get("category")}
        try:
            result = await invoke_conversation(user_input)
            answer = str(result.content)
            hit = _keywords_hit(answer, item.get("expect_keywords", []))
            answer_hits += int(hit)
            record.update({"ok": True, "answer_hit": hit})
        except Exception as exc:  # noqa: BLE001 - 评测边界，单条失败不中断
            record.update({"ok": False, "error": str(exc)})
        per_item.append(record)

    metrics = agent_metrics.snapshot()
    derived = agent_metrics.rates()
    total = len(dataset) or 1
    return {
        "agent": agent_id,
        "samples": len(dataset),
        "answer_keyword_hit_rate": answer_hits / total,
        "counters": metrics,
        "rates": derived,
        "per_item": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent 稳定性离线评测")
    parser.add_argument("--agent", default="oa-assistant", help="agent_id")
    parser.add_argument("--limit", type=int, default=None, help="只评测前 N 条")
    args = parser.parse_args()

    report = asyncio.run(evaluate(args.agent, args.limit))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
