"""扩散条件原语（ConditionPrimitive）的数据结构、六轴 schema、判重哈希与 JSONL 读写。

六轴（沿用用户描述的 A..F，落盘时用 house-style 的描述性键名）：
  A diffusion_target  扩散目标：扩散在「什么对象」上做去噪
  B condition_source  条件来源：用「什么信号」构造条件 c
  C injection         注入方式：条件以「什么机制」进入去噪网络
  D alignment         对齐约束：跨视图一致性用「什么损失」约束
  E sampling          采样策略：反向去噪/补全用「什么采样器」
  F scope             作用范围：条件作用在「单视图 / 多视图」等范围

JSONL house style（沿用 generated/pop.jsonl，并按用户要求新增 parent_ids / fitness）：
  id, name, source, category, axes{A..F}, mechanism, formula, cost, caveat,
  ref, generation, parent_ids, fitness
每行一个 JSON 对象。读取时兼容 caveat/caveats 两种写法。
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


AXES: List[str] = [
    "diffusion_target",
    "condition_source",
    "injection",
    "alignment",
    "sampling",
    "scope",
]

AXIS_LETTER: Dict[str, str] = {
    "A": "diffusion_target",
    "B": "condition_source",
    "C": "injection",
    "D": "alignment",
    "E": "sampling",
    "F": "scope",
}
LETTER_OF: Dict[str, str] = {v: k for k, v in AXIS_LETTER.items()}


def normalize_axes(axes: Dict[str, Any]) -> Dict[str, str]:
    """把传入的 axes 规整为 {描述性键名: 值(str)}。

    既接受字母键 {A..F}，也接受描述性键 {diffusion_target..scope}；
    缺失的轴用空串占位（交由 validate 报错）。值统一转为去空白的字符串。
    """
    out: Dict[str, str] = {}
    for k, v in (axes or {}).items():
        key = AXIS_LETTER.get(str(k).upper(), str(k))
        out[key] = "" if v is None else str(v).strip()
    for a in AXES:
        out.setdefault(a, "")
    return {a: out[a] for a in AXES}


def axes_by_letter(axes: Dict[str, Any]) -> Dict[str, str]:
    """返回 {A..F: 值}，便于 prompt / 报告展示。"""
    named = normalize_axes(axes)
    return {LETTER_OF[a]: named[a] for a in AXES}


def axis_signature(axes: Dict[str, Any]) -> str:
    """六轴组合的规范签名（小写、去空白、按 A..F 顺序拼接）。

    判重以「轴的语义组合」为准，不信 LLM 的自述 id/name。
    """
    named = normalize_axes(axes)
    parts = []
    for a in AXES:
        val = named[a].strip().lower()
        val = " ".join(val.split())
        parts.append(f"{a}={val}")
    return "|".join(parts)


def axis_hash(axes: Dict[str, Any]) -> str:
    """六轴组合签名的稳定短哈希（12 位 hex），用于判重与生成稳定 id。"""
    sig = axis_signature(axes)
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]


def empty_fitness() -> Optional[Dict[str, Any]]:
    return None


@dataclass
class ConditionPrimitive:
    """一个「扩散条件原语」。

    必填语义字段：id、axes（六轴）。其余为 house-style 元信息与进化谱系。
    fitness 为 None 表示「未评估」；评估后回填为 dict：
        {"score": float, "acc": float, "nmi": float, "ari": float,
         "status": "ok|unsupported|error", "detail": {...}}
    """
    id: str
    axes: Dict[str, str]
    name: str = ""
    source: str = "unknown"
    category: str = ""
    mechanism: str = ""
    formula: str = ""
    cost: str = ""
    caveat: str = ""
    ref: Any = field(default_factory=dict)
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    fitness: Optional[Dict[str, Any]] = None
    code: str = ""

    def __post_init__(self):
        self.axes = normalize_axes(self.axes)
        if self.parent_ids is None:
            self.parent_ids = []
        self.code = self.code or ""
        if not self.id:
            self.id = "cond-" + self.dedup_hash()

    def is_custom(self) -> bool:
        return bool(self.code and self.code.strip())

    def axes_letter(self) -> Dict[str, str]:
        return axes_by_letter(self.axes)

    def signature(self) -> str:
        return axis_signature(self.axes)

    def signature_hash(self) -> str:
        return axis_hash(self.axes)

    def dedup_signature(self) -> str:
        """判重签名：六轴 + （自定义条件时）代码规范化哈希。

        这样两个六轴相同但代码不同的自定义原语被视为「不同」，
        不会被判重折叠——保证 LLM 生成的新机制真的能各自被评估。
        """
        sig = axis_signature(self.axes)
        if self.is_custom():
            norm = " ".join(self.code.split())
            sig += "|code=" + hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]
        return sig

    def dedup_hash(self) -> str:
        return hashlib.sha1(self.dedup_signature().encode("utf-8")).hexdigest()[:12]

    def evaluated(self) -> bool:
        return self.fitness is not None and self.fitness.get("status") not in (None,)

    def score(self) -> float:
        """便于排序：未评估或失败返回 -inf。"""
        if self.fitness is None:
            return float("-inf")
        s = self.fitness.get("score")
        return float(s) if s is not None else float("-inf")

    def to_record(self) -> Dict[str, Any]:
        """转为 JSONL 一行的 dict（house style 字段顺序）。"""
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "category": self.category,
            "axes": dict(self.axes),
            "mechanism": self.mechanism,
            "formula": self.formula,
            "cost": self.cost,
            "caveat": self.caveat,
            "ref": self.ref,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "fitness": self.fitness,
            "code": self.code,
        }

    @classmethod
    def from_record(cls, rec: Dict[str, Any]) -> "ConditionPrimitive":
        rec = dict(rec)
        caveat = rec.get("caveat", rec.get("caveats", ""))
        return cls(
            id=rec.get("id", ""),
            axes=rec.get("axes", {}),
            name=rec.get("name", ""),
            source=rec.get("source", "unknown"),
            category=rec.get("category", ""),
            mechanism=rec.get("mechanism", ""),
            formula=rec.get("formula", ""),
            cost=rec.get("cost", ""),
            caveat=caveat or "",
            ref=rec.get("ref", {}),
            generation=int(rec.get("generation", 0) or 0),
            parent_ids=list(rec.get("parent_ids", []) or []),
            fitness=rec.get("fitness", None),
            code=rec.get("code", "") or "",
        )


def validate_primitive(obj: Any) -> Tuple[bool, List[str]]:
    """校验一个原语（dict 或 ConditionPrimitive）是否结构合法。

    返回 (ok, errors)。要求：
      - 是对象/含 axes
      - 六轴齐全且非空字符串
      - id / generation 类型正确（若提供）
      - parent_ids 为 list（若提供）
      - fitness 若提供须为 None 或含 score 的 dict
    """
    errors: List[str] = []
    if isinstance(obj, ConditionPrimitive):
        rec = obj.to_record()
    elif isinstance(obj, dict):
        rec = obj
    else:
        return False, [f"不是 dict/ConditionPrimitive: {type(obj)}"]

    axes = rec.get("axes")
    if not isinstance(axes, dict):
        errors.append("缺少 axes 或 axes 不是对象")
    else:
        named = normalize_axes(axes)
        for a in AXES:
            if not named.get(a):
                errors.append(f"轴缺失或为空: {a} ({LETTER_OF[a]})")

    if "id" in rec and not isinstance(rec["id"], str):
        errors.append("id 必须是字符串")

    if "generation" in rec and rec["generation"] is not None:
        try:
            int(rec["generation"])
        except (TypeError, ValueError):
            errors.append("generation 必须可转为 int")

    if "parent_ids" in rec and rec["parent_ids"] is not None:
        if not isinstance(rec["parent_ids"], list):
            errors.append("parent_ids 必须是 list")

    fit = rec.get("fitness", None)
    if fit is not None:
        if not isinstance(fit, dict):
            errors.append("fitness 必须是 None 或 dict")
        elif "score" not in fit and fit.get("status") == "ok":
            errors.append("fitness.status=ok 时必须含 score")

    return (len(errors) == 0), errors


def load_jsonl(path: str, strict: bool = False) -> List[ConditionPrimitive]:
    """读取 JSONL 为原语列表。strict=True 时遇到非法行抛错，否则跳过并告警。"""
    out: List[ConditionPrimitive] = []
    try:
        f = open(path, "r", encoding="utf-8")
    except FileNotFoundError:
        return out
    with f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                msg = f"{path}:{ln} JSON 解析失败: {e}"
                if strict:
                    raise ValueError(msg)
                print("[load_jsonl][warn]", msg)
                continue
            ok, errs = validate_primitive(rec)
            if not ok:
                msg = f"{path}:{ln} 校验失败: {errs}"
                if strict:
                    raise ValueError(msg)
                print("[load_jsonl][warn]", msg)
                continue
            out.append(ConditionPrimitive.from_record(rec))
    return out


def dump_jsonl(path: str, prims: List[ConditionPrimitive]) -> None:
    """整表写出（覆盖）。每行一个原语。"""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in prims:
            f.write(json.dumps(p.to_record(), ensure_ascii=False) + "\n")


def append_jsonl(path: str, prims: List[ConditionPrimitive]) -> None:
    """追加写入（断点续跑/逐代落盘用）。"""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for p in prims:
            f.write(json.dumps(p.to_record(), ensure_ascii=False) + "\n")
