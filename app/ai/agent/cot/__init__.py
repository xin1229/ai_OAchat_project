"""CoT 结构化推理层：把隐式 LLM 推理拆成可追踪、可校验的显式链路。

五个维度：
- schema    结构化推理链数据模型（总线）
- planner   任务规划 Plan：把问题分解为可执行步骤
- trace     工具调用 Trace：记录每步执行的入参/出参/状态/耗时
- evidence  证据聚合 Evidence：把 RAG 文档与工具结果归一为带来源/分数的证据
- verifier  回答校验 Verifier：忠实度 / 覆盖度 / 引用核查，可触发重试

所有能力默认通过 ``settings.ENABLE_COT`` 等开关控制，关闭时不影响现有链路。
"""

from app.ai.agent.cot.schema import (
    Evidence,
    PlanStep,
    ReasoningChain,
    ToolTrace,
    VerifyResult,
)

__all__ = [
    "Evidence",
    "PlanStep",
    "ReasoningChain",
    "ToolTrace",
    "VerifyResult",
]
