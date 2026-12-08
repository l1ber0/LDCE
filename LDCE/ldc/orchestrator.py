"""进化主循环 orchestrator（Step 2）。

在 SACDG 训练/评估之上加主循环：
  for gen in range(MAX_GEN):
    1. 对未评估原语：instantiate -> 用 SACDG 训练流程跑 IMVC ->
       在 datasets×missing_rates×seeds 上算 ACC/NMI/ARI -> 回填 fitness。
    2. 收敛判定（到 max_gen 或 top fitness 不再提升）。
    3. 调外部 LLM API，传入已评估种群 + 历史摘要，产出下一代候选原语。
    4. 校验/判重/选择幸存者（精英保留 + 新候选），写回 pop.jsonl。
  结束后选 best，与 baseline 对比出报告（含图）。
LLM 只负责生成/变异/组合条件，绝不跑实验。

支持从已有 pop.jsonl 断点续跑：每次评估完、每代选择完都落盘。
"""

from __future__ import annotations

import os
import json
import random
from typing import Dict, List, Optional

import torch

from .primitives import (ConditionPrimitive, axis_hash, load_jsonl, dump_jsonl,
                         append_jsonl, AXES, LETTER_OF)
from .conditions import instantiate_condition
from .protocol import LDCConfig
from .runner import evaluate_population, evaluate_primitive, promote_primitive
from .selection import (dedup_population, filter_new_candidates,
                        select_survivors, best_of)
from . import llm as llm_mod


SACDG_AXES = {
    'diffusion_target': 'per_view_latent',
    'condition_source': 'adaptive_knn_graph(all_views_fused)',
    'injection': 'cross_attention',
    'alignment': 'semantic_distribution_alignment',
    'sampling': 'DDIM',
    'scope': 'single_target_view',
}


def sacdg_seed() -> ConditionPrimitive:
    """gen-0 基线种子：原 SACDG 的固定条件。"""
    return ConditionPrimitive(
        id="paper-sacdg-imvc",
        axes=dict(SACDG_AXES),
        name="SACDG",
        source="sota",
        category="structure_aware_conditional_diffusion",
        mechanism="视图自编码器编码；自适应KNN图提取结构条件，cross-attention注入噪声预测；"
                  "DDIM补全缺失视图，语义分布对齐约束跨视图聚类一致性。",
        formula="C^v=A^v*Z^v; G^v=A_fuse^v*Z_avg^v; eps_hat=eps_theta(z_t^v,t,G^v); "
                "L=L_rec+lambda1*L_diff+lambda2*L_sda",
        cost="O(N_v^2*d) 自适应图构建 + T 步扩散；推理 DDIM 跳步。",
        caveat="端到端训练；自适应图限制大规模扩展；语义对齐依赖足够完整样本。",
        ref={"paper": "SACDG", "note": "gen-0 baseline seed"},
        generation=0, parent_ids=[], fitness=None,
    )


class Orchestrator:
    def __init__(self, cfg: LDCConfig, verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose
        self.device = torch.device(
            'cuda:0' if (cfg.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        self.archive: Dict[str, ConditionPrimitive] = {}
        self.gen_best: List[Dict] = []

    def log(self, *a):
        if self.verbose:
            print("[LDC]", *a)

    def load_population(self) -> List[ConditionPrimitive]:
        pop = load_jsonl(self.cfg.pop_path)
        if pop:
            self.log(f"断点续跑：从 {self.cfg.pop_path} 载入 {len(pop)} 个原语")
            self._refresh_archive(pop)
            return pop
        pop = self._build_seed()
        dump_jsonl(self.cfg.pop_path, pop)
        self.log(f"初始化 gen-0 种群 {len(pop)} 个，写入 {self.cfg.pop_path}")
        return pop

    def _build_seed(self) -> List[ConditionPrimitive]:
        seeds = load_jsonl(self.cfg.seed_path)
        for p in seeds:
            p.generation = 0
            if not p.source or p.source == "unknown":
                p.source = "seed"
        h_sacdg = axis_hash(SACDG_AXES)
        if not any(axis_hash(p.axes) == h_sacdg for p in seeds):
            seeds = [sacdg_seed()] + seeds
        seeds, _ = dedup_population(seeds)
        return seeds

    def _refresh_archive(self, pop: List[ConditionPrimitive]):
        for p in pop:
            if p.fitness is not None and p.fitness.get("status") == "ok":
                h = p.dedup_hash()
                cur = self.archive.get(h)
                if cur is None or p.score() > cur.score():
                    self.archive[h] = p

    def _history_summary(self) -> str:
        lines = []
        for rec in self.gen_best:
            lines.append(
                f"gen{rec['gen']}: best score={rec['score']} "
                f"(id={rec['id']}, acc={rec['acc']}) "
                f"评估数={rec['n_eval']} 不支持={rec['n_unsupported']}")
        return "\n".join(lines)

    def run(self) -> Optional[ConditionPrimitive]:
        cfg = self.cfg
        pop = self.load_population()
        prev_best = float("-inf")
        no_improve = 0

        for gen in range(cfg.search.max_gen + 1):
            self.log(f"========== Generation {gen} ==========")
            to_eval = [p for p in pop
                       if not (p.fitness and p.fitness.get("status") in ("ok", "unsupported"))]
            promo = cfg.promotion if cfg.promotion.enabled else None
            evaluate_population(pop, cfg.eval, device=self.device, verbose=self.verbose,
                               promotion=promo)
            dump_jsonl(cfg.pop_path, pop)
            self._refresh_archive(pop)

            if promo is not None:
                for p in pop:
                    f = p.fitness or {}
                    if (f.get("status") == "ok"
                            and f.get("beats_baseline", {}).get("beats")
                            and "promotion" not in f):
                        self.log(f"★ {p.id} 跑赢 baseline，晋级 {promo.dataset} 验证")
                        promote_primitive(p, promo, device=self.device, verbose=self.verbose)
                        pr = (p.fitness or {}).get("promotion", {})
                        append_jsonl_dict(cfg.history_path, {
                            "type": "promotion", "gen": gen, "id": p.id,
                            "dataset": promo.dataset, "result": pr})
                        dump_jsonl(cfg.pop_path, pop)
                self._refresh_archive(pop)
            for p in to_eval:
                f = p.fitness or {}
                append_jsonl_dict(cfg.history_path, {
                    "type": "eval", "gen": gen, "id": p.id, "source": p.source,
                    "status": f.get("status"), "score": f.get("score"),
                    "acc": f.get("acc"), "nmi": f.get("nmi"), "ari": f.get("ari"),
                    "axes": dict(p.axes), "parent_ids": list(p.parent_ids),
                    "code": p.code})
                _base = os.path.basename(cfg.pop_path).replace(".jsonl", "")
                _ev = os.path.join(os.path.dirname(cfg.pop_path) or ".",
                                   _base.replace("pop", "evaluated") + ".jsonl")
                append_jsonl(_ev, [p])

            best = best_of(list(self.archive.values()) or pop)
            cur_best = best.score() if best else float("-inf")
            n_ok = sum(1 for p in pop if p.fitness and p.fitness.get("status") == "ok")
            n_unsup = sum(1 for p in pop if p.fitness and p.fitness.get("status") == "unsupported")
            rec = {"gen": gen, "score": round(cur_best, 4) if cur_best != float("-inf") else None,
                   "id": best.id if best else None,
                   "acc": (best.fitness.get("acc") if best and best.fitness else None),
                   "n_eval": n_ok, "n_unsupported": n_unsup}
            self.gen_best.append(rec)
            append_jsonl_dict(cfg.history_path, {"type": "gen_summary", **rec})
            self.log(f"gen{gen} 最优 score={rec['score']} id={rec['id']} "
                     f"(评估 {n_ok} / 不支持 {n_unsup})")

            if cur_best <= prev_best + cfg.search.min_improve:
                no_improve += 1
            else:
                no_improve = 0
                prev_best = cur_best
            if no_improve >= cfg.search.patience:
                self.log(f"top fitness 连续 {no_improve} 代未提升 -> 收敛，提前结束")
                break
            if gen >= cfg.search.max_gen:
                self.log("到达 max_gen -> 结束")
                break

            next_gen = gen + 1
            rng = random.Random(20260630 + next_gen + cfg.search.rng_seed)
            cands, meta = llm_mod.propose_candidates(
                pop, self._history_summary(), cfg, next_gen, rng=rng)
            self.log(f"候选生成 mode={meta['mode']} 产出 {len(cands)} 个 "
                     f"(errors={len(meta.get('errors', []))})")
            append_jsonl_dict(cfg.history_path, {
                "type": "llm_call", "gen": next_gen, "mode": meta["mode"],
                "n_candidates": len(cands), "errors": meta.get("errors", [])})

            accepted, rejected = filter_new_candidates(cands, pop)
            if rejected:
                self.log(f"判重剔除 {len(rejected)} 个重复候选")
            combined = pop + accepted
            survivors = select_survivors(combined, cfg.search.pop_size, cfg.search.n_elite)
            n_elite_kept = min(cfg.search.n_elite,
                               sum(1 for p in combined if p.fitness and p.fitness.get("status") == "ok"))
            pop = survivors
            dump_jsonl(cfg.pop_path, pop)
            self.log(f"选择幸存者 {len(pop)} 个（精英 {n_elite_kept} + 新候选 {len(accepted)}，"
                     f"已淘汰不支持/出错个体）")

        best = best_of(list(self.archive.values()) or pop)
        self._write_report(best)
        return best

    def _baseline(self) -> Optional[ConditionPrimitive]:
        h = axis_hash(SACDG_AXES)
        if h in self.archive:
            return self.archive[h]
        for p in self.archive.values():
            cm = instantiate_condition(p.axes)
            if cm.is_default():
                return p
        return None

    def _write_report(self, best: Optional[ConditionPrimitive]):
        cfg = self.cfg
        baseline = self._baseline()
        os.makedirs(os.path.dirname(os.path.abspath(cfg.report_path)), exist_ok=True)

        lines = ["# LDC 进化搜索报告", ""]
        lines.append("## 评估口径")
        lines.append(f"- datasets: {cfg.eval.datasets}")
        lines.append(f"- missing_rates: {cfg.eval.missing_rates}")
        lines.append(f"- seeds: {cfg.eval.seeds}")
        lines.append(f"- epochs: {cfg.eval.epochs}, eval_every: {cfg.eval.eval_every}")
        lines.append(f"- 指标聚合权重: {cfg.eval.metric_weights}")
        lines.append("")

        def fmt(p):
            if not p or not p.fitness:
                return "（无）"
            f = p.fitness
            axes_str = "; ".join(f"{LETTER_OF[a]}={p.axes[a]}" for a in AXES)
            gate = f.get("beats_baseline", {})
            gate_str = ""
            if gate:
                pm = gate.get("per_metric", {})
                metric_str = ", ".join(
                    f"{m}:{pm[m]['cand_mean']}vs{pm[m]['base_mean']}({'✓' if pm[m]['pass'] else '✗'})"
                    for m in gate.get("metrics", []))
                gate_str = f"\n  vs baseline: beats={gate.get('beats')} | {metric_str}"
            promo = f.get("promotion")
            promo_str = ""
            if promo:
                if promo.get("status") == "ok":
                    promo_str = (f"\n  Reuters 晋级: ACC={promo.get('acc')} "
                                 f"NMI={promo.get('nmi')} ARI={promo.get('ari')} "
                                 f"(subsample={promo.get('subsample')})")
                else:
                    promo_str = f"\n  Reuters 晋级: {promo.get('status')} {promo.get('error','')}"
            return (f"id={p.id} | score={f.get('score')} "
                    f"acc={f.get('acc')} nmi={f.get('nmi')} ari={f.get('ari')}"
                    f"{gate_str}{promo_str}\n  axes: {axes_str}")

        lines.append("## Baseline (SACDG, gen-0)")
        lines.append(fmt(baseline))
        lines.append("")
        lines.append("## Best discovered")
        lines.append(fmt(best))
        lines.append("")

        if best and baseline and best.fitness.get("score") is not None \
                and baseline.fitness.get("score") is not None:
            delta = best.fitness["score"] - baseline.fitness["score"]
            lines.append(f"**相对 baseline 提升: {delta:+.4f} "
                         f"(score {baseline.fitness['score']} -> {best.fitness['score']})**")
            lines.append("")

        from .protocol import SACDG_BASELINE
        lines.append("## SACDG baseline 参考表 (Synthetic3d, %)")
        lines.append("| MR | ACC | NMI | ARI |")
        lines.append("| --- | --- | --- | --- |")
        for mr, m in SACDG_BASELINE["Synthetic3d"].items():
            lines.append(f"| {mr} | {m['acc']*100:.2f} | {m['nmi']*100:.2f} | {m['ari']*100:.2f} |")
        lines.append("")

        winners = [p for p in self.archive.values()
                   if p.fitness and p.fitness.get("beats_baseline", {}).get("beats")]
        lines.append(f"## 跑赢 baseline 的原语（{len(winners)} 个）")
        if winners:
            lines.append("| id | cand_mean | base_mean | Reuters(ACC/NMI/ARI) |")
            lines.append("| --- | --- | --- | --- |")
            for p in sorted(winners, key=lambda x: x.score(), reverse=True):
                g = p.fitness["beats_baseline"]; pr = p.fitness.get("promotion")
                rr = "未晋级"
                if pr and pr.get("status") == "ok":
                    rr = f"{pr['acc']}/{pr['nmi']}/{pr['ari']}"
                elif pr:
                    rr = pr.get("status", "?")
                lines.append(f"| {p.id} | {g.get('cand_mean')} | {g.get('base_mean')} | {rr} |")
        else:
            lines.append("（本次搜索没有原语在 Synthetic3d 上跑赢 baseline；因此未触发 Reuters 晋级。）")
        lines.append("")

        lines.append("## 每代最优")
        lines.append("| gen | best score | id | acc | 评估数 | 不支持 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for r in self.gen_best:
            lines.append(f"| {r['gen']} | {r['score']} | {r['id']} | {r['acc']} "
                         f"| {r['n_eval']} | {r['n_unsupported']} |")
        lines.append("")

        fig_path = self._plot(baseline, best)
        if fig_path:
            lines.append(f"## 报告图\n\n![report]({os.path.basename(fig_path)})")
            lines.append("")

        with open(cfg.report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        self.log(f"报告写入 {cfg.report_path}")

    def _plot(self, baseline, best) -> Optional[str]:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            self.log(f"matplotlib 不可用，跳过报告图: {e}")
            return None
        gens = [r["gen"] for r in self.gen_best]
        scores = [r["score"] if r["score"] is not None else float("nan") for r in self.gen_best]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(gens, scores, "-o", label="best score per gen", color="#2b8cbe")
        if baseline and baseline.fitness and baseline.fitness.get("score") is not None:
            ax.axhline(baseline.fitness["score"], ls="--", color="#e34a33",
                       label=f"baseline SACDG ({baseline.fitness['score']})")
        ax.set_xlabel("generation")
        ax.set_ylabel("fitness score (mean ACC by default)")
        ax.set_title("LDC evolutionary search")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.splitext(self.cfg.report_path)[0] + ".png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        self.log(f"报告图写入 {out}")
        return out


def append_jsonl_dict(path: str, rec: dict) -> None:
    """向历史文件追加一条 JSON 记录。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
