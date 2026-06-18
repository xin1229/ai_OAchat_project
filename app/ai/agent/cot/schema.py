"""CoT 推理链统一数据模型。

纯数据载体（dataclass，无副作用、易单测），可序列化为 JSON 返回前端做可解释 trace。
字段命名尽量与现有 ``MultiAgentState`` / ``tool_result`` 契约对齐，便于平滑接入。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlanStep:
    """规划层产物：一个可执行步骤。

    ``agent`` / ``task`` / ``reason`` 与 collaborative_agent 现有 plan dict 字段对齐，
    ``as_dict()`` 输出可直接喂给现有 executor，避免改动执行层。
    """

    step_id: int
    agent: str  # 执行体：oa_agent / rag_agent / general_agent
    task: str  # 该步要完成的任务
    reason: str  # 选择该步的依据（可解释性）

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolTrace:
    """工具调用追踪：一次工具/子 Agent 执行的完整记录。"""

    tool_name: str
    action: str
    input: Any
    output: Any
    status: str  # success / not_found / need_more_info / error / unknown
    duration_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    """聚合后的单条证据：带来源与分数，支撑可引用、可核查的回答。"""

    rank: int
    source: str
    content: str
    score: float | None = None  # 相似度/重排分数（越大越相关，已归一方向）
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerifyResult:
    """回答校验结果。"""

    passed: bool
    score: float  # 0.0~1.0 置信度
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReasoningChain:
    """结构化推理链总线：串起规划 / 追踪 / 证据 / 校验的完整产物。"""

    query: str
    plan: list[PlanStep] = field(default_factory=list)
    traces: list[ToolTrace] = field(default_factory=list)
    evidences: list[Evidence] = field(default_factory=list)
    verify: VerifyResult | None = None
    final_answer: str = ""

    def add_trace(self, trace: ToolTrace) -> None:
        self.traces.append(trace)

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "plan": [step.as_dict() for step in self.plan],
            "traces": [trace.as_dict() for trace in self.traces],
            "evidences": [ev.as_dict() for ev in self.evidences],
            "verify": self.verify.as_dict() if self.verify else None,
            "final_answer": self.final_answer,
        }
