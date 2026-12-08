"""runner：在 SACDG 训练/评估流程上评估一个条件原语，回填 fitness。

职责边界：runner 是「唯一」真正跑实验的地方。LLM 只生成原语，绝不跑实验。
流程：instantiate_condition(axes) -> 在 datasets×missing_rates×seeds 上训练 SACDG
      -> 算 ACC/NMI/ARI -> 按评估口径聚合 -> 写回 prim.fitness。
不支持的轴组合（条件模块 supported()=False）直接标记 status=unsupported，不训练。
"""

from __future__ import annotations

import os
import random
import traceback
from typing import Dict, List, Tuple

import numpy as np
import torch

from get_indicator_matrix_A import get_mask
from datasets import load_data
from configure import get_default_config
from ICDM import icdm

from .primitives import ConditionPrimitive
from .conditions import instantiate_condition
from .protocol import EvalProtocol, PromotionConfig, beats_baseline


def _seed_everything(seed: int, use_cuda: bool) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def run_single(dataset: str, missing_rate: float, data_seed: int,
               condition, protocol: EvalProtocol, device,
               extra_config: dict = None) -> Dict[str, float]:
    """在单个 (dataset, missing_rate, data_seed) 上训练并评估，返回 {acc,nmi,ari}。

    数据准备与 seeding 严格对齐原 run.py，保证与论文口径一致、可复现。
    extra_config: 注入到 config 顶层的额外键（如 Reuters 的 reuters_subsample）。
    """
    config = get_default_config(dataset)
    config['dataset'] = dataset
    config['print_num'] = protocol.eval_every
    config['training']['epoch'] = protocol.epochs
    config['training']['missing_rate'] = missing_rate
    if extra_config:
        config.update(extra_config)

    X_list, Y_list = load_data(config)
    V = len(X_list)
    N = X_list[0].shape[0]

    np.random.seed(protocol.mask_seed)
    mask = get_mask(V, N, missing_rate)
    X_tensors = []
    for v in range(V):
        xv = X_list[v] * mask[:, v][:, np.newaxis]
        X_tensors.append(torch.from_numpy(xv).float().to(device))
    mask_t = torch.from_numpy(mask).long().to(device)

    use_cuda = (device.type == 'cuda')
    _seed_everything(int(data_seed), use_cuda)

    model = icdm(config, condition=condition)
    model.to_device(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'])
    acc, nmi, ari = model.train(config, X_tensors, Y_list, mask_t, optimizer, device)
    return {"dataset": dataset, "missing_rate": missing_rate, "seed": data_seed,
            "acc": float(acc), "nmi": float(nmi), "ari": float(ari)}


def evaluate_primitive(prim: ConditionPrimitive, protocol: EvalProtocol,
                       device=None, verbose: bool = True,
                       promotion: PromotionConfig = None) -> ConditionPrimitive:
    """评估单个原语，原地回填 prim.fitness 并返回。

    fitness = {"status": ok|unsupported|error, "score", "acc","nmi","ari",
               "beats_baseline": {...}, "detail": {...}}。
    已评估的原语（fitness.status=ok）直接跳过。
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    if prim.fitness is not None and prim.fitness.get("status") in ("ok", "unsupported"):
        return prim

    cond = instantiate_condition(prim.axes, code=prim.code)
    reasons = cond.unsupported_reasons()
    ok = cond.supported()
    if getattr(protocol, "diffusion_only", False) and cond.tokens.get("sampling") not in ("ddim", "ddpm"):
        ok = False
        reasons = reasons + [f"diffusion_only: sampling='{cond.tokens.get('sampling')}' 非扩散采样"]
    if not ok:
        prim.fitness = {
            "status": "unsupported",
            "score": None, "acc": None, "nmi": None, "ari": None,
            "detail": {"reasons": reasons, "tokens": dict(cond.tokens)},
        }
        if verbose:
            print(f"[runner] {prim.id} 不支持 -> {reasons}")
        return prim

    try:
        per_run: List[Dict[str, float]] = []
        sub = getattr(protocol, "reuters_subsample", 0)
        for dataset, mr, seed in protocol.runs():
            if verbose:
                print(f"[runner] {prim.id} | {dataset} mr={mr} seed={seed} "
                      f"tokens={cond.tokens}")
            extra = {"reuters_subsample": sub} if (dataset == "Reuters" and sub) else None
            r = run_single(dataset, mr, seed, cond, protocol, device, extra_config=extra)
            per_run.append(r)
            if verbose:
                print(f"[runner]   -> ACC={r['acc']:.4f} NMI={r['nmi']:.4f} ARI={r['ari']:.4f}")
        agg = protocol.aggregate(per_run)
        gate = beats_baseline(
            per_run,
            metrics=(promotion.gate_metrics if promotion else ["acc"]),
            mode=(promotion.gate_mode if promotion else "mean"),
            margin=(promotion.gate_margin if promotion else 0.0))
        prim.fitness = {
            "status": "ok",
            "score": agg["score"], "acc": agg["acc"],
            "nmi": agg["nmi"], "ari": agg["ari"],
            "beats_baseline": gate,
            "detail": {"per_run": per_run, "tokens": dict(cond.tokens),
                       "notes": cond.unsupported_reasons()},
        }
        if verbose:
            pm = gate.get("per_metric", {})
            detail = " ".join(f"{m}:{pm[m]['cand_mean']}>{pm[m]['base_mean']}?{pm[m]['pass']}"
                              for m in gate.get("metrics", []))
            mode = gate.get("mode", "mean")
            print(f"[runner] {prim.id} 对比 baseline (mode={mode}): beats={gate['beats']} | {detail}")
    except Exception as e:
        prim.fitness = {
            "status": "error",
            "score": None, "acc": None, "nmi": None, "ari": None,
            "detail": {"error": str(e), "trace": traceback.format_exc(),
                       "tokens": dict(cond.tokens)},
        }
        if verbose:
            print(f"[runner] {prim.id} 评估异常: {e}")
    return prim


def evaluate_population(pop: List[ConditionPrimitive], protocol: EvalProtocol,
                        device=None, verbose: bool = True,
                        promotion: PromotionConfig = None) -> List[ConditionPrimitive]:
    """评估种群中所有「未评估」原语，原地回填。已 ok/unsupported 的跳过。"""
    for prim in pop:
        if prim.fitness is not None and prim.fitness.get("status") in ("ok", "unsupported"):
            continue
        evaluate_primitive(prim, protocol, device=device, verbose=verbose,
                           promotion=promotion)
    return pop


def promote_primitive(prim: ConditionPrimitive, promo: PromotionConfig,
                      device=None, verbose: bool = True) -> ConditionPrimitive:
    """晋级评估：在 Reuters（子采样）上跑赢 baseline 的原语，回填 fitness['promotion']。

    只对 status=ok 且 beats_baseline.beats=True、且尚未晋级过的原语执行。
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if prim.fitness is None or prim.fitness.get("status") != "ok":
        return prim
    if not prim.fitness.get("beats_baseline", {}).get("beats"):
        return prim
    if "promotion" in prim.fitness:
        return prim

    cond = instantiate_condition(prim.axes, code=prim.code)
    reuters_proto = EvalProtocol(
        datasets=[promo.dataset], missing_rates=promo.reuters_missing_rates,
        seeds=promo.reuters_seeds, epochs=promo.reuters_epochs,
        eval_every=promo.reuters_eval_every)
    extra = {"reuters_subsample": promo.reuters_subsample} if promo.dataset == "Reuters" else None
    try:
        per_run: List[Dict[str, float]] = []
        for dataset, mr, seed in reuters_proto.runs():
            if verbose:
                print(f"[promote] {prim.id} -> {dataset} mr={mr} seed={seed} "
                      f"(subsample={promo.reuters_subsample})")
            r = run_single(dataset, mr, seed, cond, reuters_proto, device, extra_config=extra)
            per_run.append(r)
            if verbose:
                print(f"[promote]   -> ACC={r['acc']:.4f} NMI={r['nmi']:.4f} ARI={r['ari']:.4f}")
        agg = reuters_proto.aggregate(per_run)
        prim.fitness["promotion"] = {
            "status": "ok", "dataset": promo.dataset,
            "acc": agg["acc"], "nmi": agg["nmi"], "ari": agg["ari"], "score": agg["score"],
            "subsample": promo.reuters_subsample, "per_run": per_run,
        }
    except Exception as e:
        prim.fitness["promotion"] = {"status": "error", "dataset": promo.dataset,
                                     "error": str(e), "trace": traceback.format_exc()}
        if verbose:
            print(f"[promote] {prim.id} 晋级评估异常: {e}")
    return prim
