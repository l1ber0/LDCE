
from __future__ import annotations

from typing import Dict, List, Tuple

from .primitives import ConditionPrimitive, axis_hash


def _key(p: ConditionPrimitive) -> str:
    """判重键：六轴（自定义条件时并入代码哈希）。"""
    return p.dedup_hash()


def _rank_key(p: ConditionPrimitive):
    """判重时谁更「值得保留」：已评估优先、分数高优先、代数小优先。"""
    evaluated = 1 if (p.fitness is not None and p.fitness.get("status") == "ok") else 0
    score = p.score()
    return (evaluated, score, -int(p.generation))


def dedup_population(pop: List[ConditionPrimitive]
                    ) -> Tuple[List[ConditionPrimitive], List[ConditionPrimitive]]:
    """按六轴 hash 去重，保留每个 hash 下「最值得保留」的一个。

    返回 (unique, dropped)。顺序稳定：unique 按首次出现顺序排列。
    """
    best: Dict[str, ConditionPrimitive] = {}
    order: List[str] = []
    dropped: List[ConditionPrimitive] = []
    for p in pop:
        h = _key(p)
        if h not in best:
            best[h] = p
            order.append(h)
        else:
            cur = best[h]
            if _rank_key(p) > _rank_key(cur):
                dropped.append(cur)
                best[h] = p
            else:
                dropped.append(p)
    unique = [best[h] for h in order]
    return unique, dropped


def is_duplicate(prim: ConditionPrimitive, pop: List[ConditionPrimitive]) -> bool:
    """prim 的六轴（+自定义代码）组合是否已存在于 pop 中。"""
    h = _key(prim)
    return any(_key(p) == h for p in pop)


def filter_new_candidates(candidates: List[ConditionPrimitive],
                          existing: List[ConditionPrimitive]
                          ) -> Tuple[List[ConditionPrimitive], List[ConditionPrimitive]]:
    """从 LLM 候选里剔除与既有种群/历史重复、以及候选内部重复的项。

    返回 (accepted, rejected)。判重走六轴（自定义条件时并入代码哈希）。
    """
    seen = {_key(p) for p in existing}
    accepted: List[ConditionPrimitive] = []
    rejected: List[ConditionPrimitive] = []
    for c in candidates:
        h = _key(c)
        if h in seen:
            rejected.append(c)
        else:
            seen.add(h)
            accepted.append(c)
    return accepted, rejected


def select_survivors(population: List[ConditionPrimitive],
                     pop_size: int, n_elite: int) -> List[ConditionPrimitive]:

    unique, _ = dedup_population(population)

    ok = [p for p in unique if p.fitness is not None and p.fitness.get("status") == "ok"]
    fresh = [p for p in unique if p.fitness is None]

    ok_sorted = sorted(ok, key=lambda p: p.score(), reverse=True)
    elites = ok_sorted[:max(0, n_elite)]
    non_elite_ok = ok_sorted[max(0, n_elite):]

    survivors: List[ConditionPrimitive] = list(elites)
    for c in fresh:
        if len(survivors) >= pop_size:
            break
        survivors.append(c)
    for c in non_elite_ok:
        if len(survivors) >= pop_size:
            break
        survivors.append(c)

    return survivors[:pop_size]


def best_of(pop: List[ConditionPrimitive]) -> ConditionPrimitive:
    """返回种群中分数最高的已评估原语（无则返回第一个）。"""
    evaluated = [p for p in pop if p.fitness is not None and p.fitness.get("status") == "ok"]
    if evaluated:
        return max(evaluated, key=lambda p: p.score())
    return pop[0] if pop else None
