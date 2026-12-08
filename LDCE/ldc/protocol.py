"""评估口径与搜索/LLM 配置（写进 config 固定，保证可复现、可对比）。

评估口径（EvalProtocol）固定四件事：
  - datasets        : 在哪些数据集上评估
  - missing_rates   : 缺失率网格
  - seeds           : 数据划分种子（对应原 run.py 的 test_time）
  - 指标聚合方式     : 各 run 的 ACC/NMI/ARI 如何聚合成一个 fitness 标量

搜索配置（SearchConfig）固定进化过程；LLM 配置（LLMConfig）固定模型调用。
所有配置可 JSON 落盘/读取，便于审计与断点续跑。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


SACDG_BASELINE = {
    "Synthetic3d": {
        0.1: {"acc": 0.9640, "nmi": 0.8539, "ari": 0.8958},
        0.3: {"acc": 0.9440, "nmi": 0.7958, "ari": 0.8413},
        0.5: {"acc": 0.9160, "nmi": 0.7219, "ari": 0.7692},
        0.7: {"acc": 0.8770, "nmi": 0.6300, "ari": 0.6749},
    }
}


def beats_baseline(per_run: List[Dict[str, float]],
                   metrics=("acc",), mode: str = "mean",
                   margin: float = 0.0, baseline: Dict = None,
                   metric: str = None) -> Dict[str, Any]:
    """判断候选是否「跑赢 baseline」。

    per_run: 若干 {dataset, missing_rate, seed, acc, nmi, ari}。
    只对存在 baseline 的数据集（默认 Synthetic3d）比较。
      metrics : 需要同时超过的指标列表（如 ['acc'] 或 ['acc','nmi','ari']）。
                兼容旧参数 metric（单指标字符串）。
      mode='mean': 每个指标在各评估缺失率上的均值严格超过 baseline 对应均值 + margin。
      mode='all' : 每个指标在每个评估缺失率上都严格超过 baseline + margin。
    beats = 所有 metrics 都通过。
    返回 {beats, metrics, mode, per_metric:{m:{cand_mean,base_mean,pass}}, per_mr(主指标),
          cand_mean/base_mean(主指标，便于展示)}。
    """
    baseline = baseline if baseline is not None else SACDG_BASELINE
    import statistics as st
    if metric is not None:
        metrics = [metric]
    metrics = list(metrics)

    ds_with_base = set(baseline.keys())
    runs = [r for r in per_run if r["dataset"] in ds_with_base]

    def eval_metric(m):
        by_mr: Dict[float, List[float]] = {}
        for r in runs:
            by_mr.setdefault(r["missing_rate"], []).append(r[m])
        per_mr, cand_vals, base_vals, all_win = [], [], [], True
        for mr, vals in sorted(by_mr.items()):
            cand = st.fmean(vals)
            base_entry = _match_mr(baseline["Synthetic3d"], mr)
            base = base_entry[m] if base_entry else None
            win = (base is not None and cand > base + margin)
            per_mr.append({"mr": mr, "cand": round(cand, 4), "base": base, "win": win})
            cand_vals.append(cand)
            if base is not None:
                base_vals.append(base)
                if not win:
                    all_win = False
        cand_mean = round(st.fmean(cand_vals), 4) if cand_vals else None
        base_mean = round(st.fmean(base_vals), 4) if base_vals else None
        if not cand_vals or base_mean is None:
            passed = False
        elif mode == "all":
            passed = all_win
        else:
            passed = cand_mean > base_mean + margin
        return {"cand_mean": cand_mean, "base_mean": base_mean,
                "pass": bool(passed), "per_mr": per_mr}

    per_metric = {m: eval_metric(m) for m in metrics}
    beats = bool(runs) and all(per_metric[m]["pass"] for m in metrics)
    primary = "acc" if "acc" in metrics else metrics[0]
    return {"beats": beats, "metrics": metrics, "mode": mode,
            "per_metric": per_metric,
            "per_mr": per_metric[primary]["per_mr"],
            "cand_mean": per_metric[primary]["cand_mean"],
            "base_mean": per_metric[primary]["base_mean"]}


def _match_mr(table: Dict[float, Dict], mr: float):
    for k, v in table.items():
        if abs(float(k) - float(mr)) < 1e-6:
            return v
    return None


@dataclass
class PromotionConfig:
    """两级评估：在 Synthetic3d 上跑赢 baseline 的原语，晋级到 Reuters 再验证。"""
    enabled: bool = True
    dataset: str = "Reuters"
    gate_metrics: List[str] = field(default_factory=lambda: ["acc"])
    gate_mode: str = "mean"
    gate_margin: float = 0.0
    reuters_subsample: int = 2000
    reuters_missing_rates: List[float] = field(default_factory=lambda: [0.5])
    reuters_seeds: List[int] = field(default_factory=lambda: [1])
    reuters_epochs: int = 50
    reuters_eval_every: int = 10


@dataclass
class EvalProtocol:
    """评估口径。fitness = sum_m( weight_m * mean_runs(metric_m) )。"""
    datasets: List[str] = field(default_factory=lambda: ["Synthetic3d"])
    # 筛选阶段评估缺失率，可按需修改（支持 0.1 / 0.3 / 0.5 / 0.7 的任意子集）
    missing_rates: List[float] = field(default_factory=lambda: [0.1, 0.5])
    seeds: List[int] = field(default_factory=lambda: [1])
    epochs: int = 30
    eval_every: int = 10
    mask_seed: int = 1
    reuters_subsample: int = 0
    # 默认仅搜索真正使用扩散采样的条件（禁止 sampling=none）
    diffusion_only: bool = True
    metric_weights: Dict[str, float] = field(
        default_factory=lambda: {"acc": 1.0, "nmi": 0.0, "ari": 0.0})

    def runs(self):
        """展开成 (dataset, missing_rate, seed) 的笛卡尔积。"""
        for d in self.datasets:
            for mr in self.missing_rates:
                for s in self.seeds:
                    yield d, mr, s

    def aggregate(self, per_run: List[Dict[str, float]]) -> Dict[str, float]:
        """把若干 run 的 {acc,nmi,ari} 聚合为均值 + fitness score。"""
        import statistics as st
        if not per_run:
            return {"acc": 0.0, "nmi": 0.0, "ari": 0.0, "score": 0.0}
        acc = st.fmean([r["acc"] for r in per_run])
        nmi = st.fmean([r["nmi"] for r in per_run])
        ari = st.fmean([r["ari"] for r in per_run])
        w = self.metric_weights
        score = w.get("acc", 0) * acc + w.get("nmi", 0) * nmi + w.get("ari", 0) * ari
        return {"acc": round(acc, 4), "nmi": round(nmi, 4),
                "ari": round(ari, 4), "score": round(score, 4)}


@dataclass
class SearchConfig:
    """进化搜索过程参数。"""
    max_gen: int = 5
    pop_size: int = 12
    n_elite: int = 4
    n_find_similar: int = 3
    n_find_different: int = 2
    n_new: int = 2
    patience: int = 2
    min_improve: float = 1e-4
    rng_seed: int = 0


@dataclass
class LLMConfig:
    """LLM 调用参数。key 从环境变量读，绝不写进代码或落盘。

    provider: anthropic / deepseek / openai_compatible。
    openai_compatible 需配 base_url（如自建 vLLM）。
    """
    # 默认使用 DeepSeek API（如 DeepSeek V4.1 / deepseek-chat）；
    # 如需切换 Anthropic 或其它 OpenAI-compatible 接口，修改下方 provider/model/base_url 即可。
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com"
    max_tokens: int = 4096
    temperature: float = 1.0
    allow_local_fallback: bool = True


@dataclass
class LDCConfig:
    """顶层配置：评估口径 + 搜索 + LLM + 落盘路径。"""
    eval: EvalProtocol = field(default_factory=EvalProtocol)
    search: SearchConfig = field(default_factory=SearchConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    pop_path: str = "generated/ldc_pop.jsonl"
    history_path: str = "generated/ldc_history.jsonl"
    report_path: str = "generated/ldc_report.md"
    seed_path: str = "generated/pop.jsonl"
    device: str = "cpu"

    def to_json(self) -> str:
        return json.dumps(_asdict_deep(self), ensure_ascii=False, indent=2)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "LDCConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            eval=EvalProtocol(**d.get("eval", {})),
            search=SearchConfig(**d.get("search", {})),
            llm=LLMConfig(**d.get("llm", {})),
            promotion=PromotionConfig(**d.get("promotion", {})),
            pop_path=d.get("pop_path", "generated/ldc_pop.jsonl"),
            history_path=d.get("history_path", "generated/ldc_history.jsonl"),
            report_path=d.get("report_path", "generated/ldc_report.md"),
            seed_path=d.get("seed_path", "generated/pop.jsonl"),
            device=d.get("device", "cpu"),
        )


def _asdict_deep(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _asdict_deep(v) for k, v in asdict(obj).items()}
    return obj


def smoke_config() -> LDCConfig:
    cfg = LDCConfig()
    cfg.eval = EvalProtocol(datasets=["Synthetic3d"], missing_rates=[0.5],
                            seeds=[1], epochs=30, eval_every=10)
    cfg.search = SearchConfig(max_gen=3, pop_size=10, n_elite=3,
                              n_find_similar=2, n_find_different=2, n_new=1, patience=2)
    cfg.promotion.enabled = False
    return cfg


def quick_config() -> LDCConfig:
    cfg = LDCConfig()
    # 默认筛选缺失率 [0.1, 0.5]（可按需改为 [0.5] 或 [0.5, 0.7] 等）
    cfg.eval = EvalProtocol(datasets=["Synthetic3d"], missing_rates=[0.1, 0.5],
                            seeds=[1], epochs=200, eval_every=10, diffusion_only=True)
    cfg.search = SearchConfig(max_gen=12, pop_size=16, n_elite=4,
                              n_find_similar=3, n_find_different=2, n_new=2, patience=5)
    cfg.promotion.gate_metrics = ["acc", "nmi", "ari"]
    cfg.promotion.gate_mode = "all"
    return cfg


def paper_config() -> LDCConfig:
    cfg = LDCConfig()
    cfg.eval = EvalProtocol(datasets=["Synthetic3d"],
                            missing_rates=[0.1, 0.3, 0.5, 0.7],
                            seeds=[1, 2, 3], epochs=200, eval_every=10)
    cfg.search = SearchConfig(max_gen=8, pop_size=16, n_elite=4,
                              n_find_similar=3, n_find_different=2, n_new=2, patience=3)
    return cfg
