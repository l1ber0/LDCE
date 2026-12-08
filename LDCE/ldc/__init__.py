"""LDC: LLM-driven Diffusion Condition search.

把 SACDG 这个「单一固定方法」改造成「全自动进化搜索框架」。
LLM 只负责生成/变异/组合「扩散条件原语」，绝不跑实验；
所有实验由 runner 在 SACDG 训练/评估流程上完成。

模块划分：
  primitives   : ConditionPrimitive 数据类 + 六轴 schema + 判重哈希 + JSONL 校验/读写
  conditions   : instantiate_condition(axes) -> 可执行条件模块（gen-0 复现原 SACDG）
  protocol     : 评估口径与搜索/LLM 配置（datasets / missing_rates / seeds / 聚合方式）
  runner       : 用 SACDG 训练流程评估一个原语 -> 回填 fitness
  llm          : Anthropic API 封装 + 三类操作 prompt + 严格 JSONL 解析（带本地回退）
  orchestrator : 进化主循环（评估->收敛判定->LLM 生成->校验判重选择->落盘->断点续跑）
"""

from .primitives import (
    AXES, AXIS_LETTER, LETTER_OF, ConditionPrimitive,
    validate_primitive, axis_signature, axis_hash,
    load_jsonl, dump_jsonl, append_jsonl,
)

__all__ = [
    "AXES", "AXIS_LETTER", "LETTER_OF", "ConditionPrimitive",
    "validate_primitive", "axis_signature", "axis_hash",
    "load_jsonl", "dump_jsonl", "append_jsonl",
]
