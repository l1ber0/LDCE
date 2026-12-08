"""instantiate_condition(axes) -> ConditionModule（可执行的扩散条件模块）。

把六轴原语「实例化」为真正参与 SACDG 训练/评估的条件计算逻辑。
设计要点：
  1) gen-0 的 sacdg 默认轴必须「逐位复现」原 SACDG（这是整个改造的支点）：
     - train_condition: build_adaptive_graph(z,K) @ z   （原 cond = A @ Z）
     - inject:          denoiser(z_t, t, cond)           （cross-attention，原样）
     - alignment_loss:  semantic distribution alignment   （ccl + lhc，原样）
     - infer_condition: caf(adj_list, src_ids) @ Z_avg    （CAF 融合，原样）
     - sample:          DDIM 确定性反向                    （原样）
     默认路径不消耗任何额外 RNG、不新增任何模块参数 -> 浮点逐位一致。
  2) 其余轴值实现为「真实可执行」的有限变体；LLM 提出的未实现轴值
     由 supported()=False 显式标记（runner 据此回填 status=unsupported），
     不静默崩溃、也不假装能跑。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from baseModels import build_adaptive_graph
from loss import EPS
from util import target_l2



_FORBIDDEN = re.compile(
    r"(__|\bimport\b|\bopen\b|\beval\b|\bexec\b|\bcompile\b|\bglobals\b|\blocals\b|"
    r"\bgetattr\b|\bsetattr\b|\bdelattr\b|\binput\b|\bsubprocess\b|\bsocket\b|"
    r"\bpickle\b|\bwhile\b)")

_SAFE_IMPORT = re.compile(
    r"^\s*(import\s+torch(\.[\w.]+)?(\s+as\s+\w+)?|"
    r"from\s+torch(\.[\w.]+)?\s+import\s+[\w,\s]+|"
    r"import\s+numpy(\s+as\s+\w+)?)\s*$")


def _strip_safe_imports(code: str) -> str:
    """去掉无害的 `import torch` / `from torch import ...` 等行（torch/F 已提供）。"""
    lines=[]
    for line in code.splitlines():
        alias=re.match(r'^(\s*)import\s+torch\s+as\s+(\w+)\s*$',line)
        if alias:
            lines.append(f'{alias.group(1)}{alias.group(2)} = torch')
        elif not _SAFE_IMPORT.match(line):
            lines.append(line)
    return '\n'.join(lines)

_SAFE_BUILTINS = {
    "range": range, "len": len, "min": min, "max": max, "abs": abs,
    "float": float, "int": int, "bool": bool, "enumerate": enumerate,
    "zip": zip, "sum": sum, "pow": pow, "round": round, "sorted": sorted,
    "list": list, "tuple": tuple, "dict": dict, "map": map, "isinstance": isinstance,
    "slice": slice, "print": lambda *a, **k: None,
}


class CodeConditionError(Exception):
    pass


def prepare_condition_code(code: str, max_length: int = 8000) -> str:
    """Shared LDCE source filtering for original conditions and six-axis programs."""
    if not code or not code.strip():
        raise CodeConditionError("空代码")
    if len(code) > max_length:
        raise CodeConditionError("代码过长")
    code = _strip_safe_imports(code)
    m = _FORBIDDEN.search(code)
    if m:
        raise CodeConditionError(f"代码包含禁止的片段: '{m.group(0)}'（import/eval/__ 等逃逸手段）")
    return code


def compile_condition_code(code: str) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """Compile the original build_condition(Z,K) through the shared LDCE source filter."""
    code = prepare_condition_code(code)

    g: Dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "torch": torch, "F": F}
    try:
        compiled = compile(code, "<llm_condition>", "exec")
        exec(compiled, g)
    except Exception as e:
        raise CodeConditionError(f"编译/执行失败: {e}")
    fn = g.get("build_condition")
    if not callable(fn):
        raise CodeConditionError("未定义 build_condition(Z, K)")
    return fn


def execution_firewall(check: Callable) -> Tuple[bool, str]:
    """LDCE smoke execution boundary. Adapters supply their actual interface exercise."""
    try:
        return check()
    except Exception as e:
        return False, f"冒烟执行异常: {e}"


def smoke_check_condition(fn: Callable, latent_dim: int = 16) -> Tuple[bool, str]:
    """Original shape/finite checks, using the shared execution boundary."""
    def check():
        for n in (8, 2, 1):
            Z = torch.randn(n, latent_dim)
            out = fn(Z, min(8, max(1, n - 1)))
            if not torch.is_tensor(out):
                return False, "返回非张量"
            if tuple(out.shape) != (n, latent_dim):
                return False, f"形状不符: {tuple(out.shape)} != {(n, latent_dim)}"
            if not torch.isfinite(out).all():
                return False, "输出含 NaN/Inf"
        return True, ""
    return execution_firewall(check)


def _has(s: str, *kw: str) -> bool:
    return any(k in s for k in kw)


def canonicalize_axis(axis: str, value: str) -> Tuple[str, bool, str]:
    """返回 (token, supported, note)。token 为可执行规范名；
    supported=False 表示当前 runner 尚无对应实现（会被标记 unsupported）。"""
    s = (value or "").strip().lower()
    s = " ".join(s.split())

    if axis == "diffusion_target":
        if _has(s, "per_view", "per-view", "view_latent", "latent") and not _has(s, "fused", "joint", "pixel"):
            return "per_view_latent", True, ""
        return s or "unknown", False, "仅实现 per_view_latent"

    if axis == "condition_source":
        if _has(s, "adaptive") and _has(s, "knn", "graph", "neighbor"):
            return "adaptive_knn_graph", True, ""
        if _has(s, "random") and _has(s, "graph"):
            return "random_graph", True, ""
        if _has(s, "knn") and _has(s, "mean"):
            return "intra_view_knn_mean", True, ""
        if _has(s, "neighbor") and _has(s, "mean"):
            return "intra_view_knn_mean", True, ""
        if _has(s, "uncond", "null", "zero", "none"):
            return "unconditional", True, ""
        if _has(s, "self", "identity"):
            return "self_latent", True, ""
        if _has(s, "view_mean", "global_mean", "batch_mean") or (_has(s, "mean") and not _has(s, "knn", "neighbor")):
            return "view_mean", True, ""
        if _has(s, "graph", "adjacency", "knn"):
            return "adaptive_knn_graph", True, "近似为 adaptive_knn_graph"
        if _has(s, "cluster_posterior", "cluster_assignment", "posterior_classifier",
                "pseudo_label", "cluster_classifier") or (_has(s, "classifier") and _has(s, "cluster")):
            return "adaptive_knn_graph", True, "cluster-posterior 引导：基条件用 SACDG 结构图，簇信号经采样期 guidance 注入"
        return s or "unknown", False, "未实现的条件来源"

    if axis == "injection":
        if _has(s, "classifier", "grad_log_p", "guidance") and "classifier_free" not in s:
            return "classifier_guidance", True, ""
        if _has(s, "cross", "attention", "attn"):
            return "cross_attention", True, ""
        if _has(s, "gate", "film", "modulat"):
            return "gate", True, ""
        if _has(s, "add", "sum", "residual"):
            return "add", True, ""
        if s in ("none", "no", "identity") or _has(s, "no_inject", "unconditional"):
            return "none", True, ""
        return s or "unknown", False, "未实现的注入方式（如 CFG/ControlNet/concat）"

    if axis == "alignment":
        if _has(s, "task_coupled", "impute_cluster"):
            return "semantic_distribution_alignment", True, "task_coupled -> SDA"
        if _has(s, "semantic") or (_has(s, "contrast") and _has(s, "kl")):
            return "semantic_distribution_alignment", True, ""
        if _has(s, "kl", "sharpen", "distill", "target_distribution", "self_label"):
            return "kl_only", True, ""
        if _has(s, "contrast"):
            return "contrastive_only", True, ""
        if _has(s, "none", "no_align", "downstream", "external"):
            return "none", True, ""
        return s or "unknown", False, "未实现的对齐约束"

    if axis == "sampling":
        if "ddim" in s:
            return "ddim", True, ""
        if _has(s, "guided", "guided_reverse"):
            return "ddim", True, "guided: 引导在采样步内处理"
        if _has(s, "ddpm", "ancestral", "stochastic", "multistep"):
            return "ddpm", True, ""
        if s in ("none", "no") or _has(s, "no_diffusion", "direct", "mean_fill"):
            return "none", True, ""
        return s or "unknown", False, "未实现的采样器（如 RePaint/DPS）"

    if axis == "scope":
        if _has(s, "single", "per_view", "one_view", "target_view"):
            return "single_target_view", True, ""
        return s or "unknown", False, "仅实现 single_target_view"

    return s or "unknown", False, "未知轴"


@dataclass
class ConditionModule:
    """实例化后的条件计算逻辑。被 ICDM 在 train/evaluation 的关键位置调用。"""
    axes: Dict[str, str]
    tokens: Dict[str, str] = field(default_factory=dict)
    _supported: bool = True
    reasons: List[str] = field(default_factory=list)
    fn: Optional[Callable] = None
    custom: bool = False
    guidance_scale: float = field(
        default_factory=lambda: float(os.environ.get("LDC_GUIDANCE_SCALE", "1.0")))
    head_ref: Optional[Any] = None

    def supported(self) -> bool:
        return self._supported

    def unsupported_reasons(self) -> List[str]:
        return list(self.reasons)

    def is_default(self) -> bool:
        """是否等价于原 SACDG 的固定条件（gen-0 种子）。"""
        d = {
            "diffusion_target": "per_view_latent",
            "condition_source": "adaptive_knn_graph",
            "injection": "cross_attention",
            "alignment": "semantic_distribution_alignment",
            "sampling": "ddim",
            "scope": "single_target_view",
        }
        return all(self.tokens.get(k) == v for k, v in d.items())

    def uses_diffusion(self) -> bool:
        return self.tokens.get("sampling") in ("ddim", "ddpm")

    def train_condition(self, zv: torch.Tensor, K: int) -> torch.Tensor:
        """给定本视图潜表示 zv:[n,d]，返回条件张量 cond:[n,d]。"""
        if self.custom and self.fn is not None:
            cond = self.fn(zv, K)
            if not torch.is_tensor(cond) or cond.shape != zv.shape:
                raise ValueError("自定义条件返回形状不符")
            return cond
        src = self.tokens["condition_source"]
        n = zv.shape[0]
        if src == "adaptive_knn_graph":
            A = build_adaptive_graph(zv, K)
            return A @ zv
        if src == "random_graph":
            if n == 1:
                return zv.clone()
            k = min(K, n - 1)
            R = torch.rand(n, n, device=zv.device, dtype=zv.dtype)
            R = R * (1.0 - torch.eye(n, device=zv.device, dtype=zv.dtype))
            topv, topi = torch.topk(R, k, dim=1)
            A = torch.zeros_like(R)
            A.scatter_(1, topi, topv)
            A = A / (A.sum(dim=1, keepdim=True) + 1e-8)
            return A @ zv
        if src == "intra_view_knn_mean":
            return _knn_mean(zv, K)
        if src == "view_mean":
            return zv.mean(dim=0, keepdim=True).expand_as(zv)
        if src == "self_latent":
            return zv
        if src == "unconditional":
            return torch.zeros_like(zv)
        return zv

    def inject(self, denoiser, z_t: torch.Tensor, t: torch.Tensor,
               cond: torch.Tensor) -> torch.Tensor:
        return denoiser(z_t, t, cond)

    def alignment_loss(self, model, X_list, idx_t, mask, criterion_cluster, device):
        """复现原 SDA：在完整样本上计算类簇对比 + 高置信 KL 精炼。
        返回标量 tensor。token=none 时返回 0。"""
        mode = self.tokens["alignment"]
        if mode == "none":
            return torch.tensor(0.0, device=device)

        comp = (mask[idx_t] == 1).all(dim=1)
        if comp.sum() <= 1:
            return torch.tensor(0.0, device=device)

        Qs = []
        for v in range(model.V):
            zc = model.aes[v].encoder(X_list[v][idx_t][comp])
            q, _ = model.head(zc)
            Qs.append(q)

        ccl = torch.tensor(0.0, device=device)
        if mode in ("semantic_distribution_alignment", "contrastive_only"):
            cnt = 0
            for a in range(model.V):
                for b in range(a + 1, model.V):
                    ccl = ccl + criterion_cluster(Qs[a], Qs[b])
                    cnt += 1
            ccl = ccl / max(cnt, 1)

        lhc = torch.tensor(0.0, device=device)
        if mode in ("semantic_distribution_alignment", "kl_only"):
            Qstack = torch.stack(Qs, dim=0)
            qmax = Qstack.max(dim=0).values
            p = target_l2(qmax).detach()
            qbar = Qstack.mean(dim=0).clamp_min(EPS)
            lhc = F.kl_div(qbar.log(), p, reduction='batchmean')

        return ccl + lhc

    def infer_condition(self, caf, adj_list, src_ids, Z_avg):
        """返回补全用的条件 G。默认 CAF 融合邻接 @ Z_avg。"""
        if self.custom and self.fn is not None:
            g = self.fn(Z_avg, 8)
            if not torch.is_tensor(g) or g.shape != Z_avg.shape:
                raise ValueError("自定义条件(推理)返回形状不符")
            return g
        src = self.tokens["condition_source"]
        if src in ("adaptive_knn_graph", "random_graph"):
            A_fuse = caf(adj_list, src_ids)
            return A_fuse @ Z_avg
        if src == "unconditional":
            return torch.zeros_like(Z_avg)
        return Z_avg

    def sample(self, denoiser, scheduler, Z_init, G, ddim_ts, device):
        """从 Z_init 出发反向去噪，返回估计的干净潜表示 z0。"""
        mode = self.tokens["sampling"]
        m = Z_init.shape[0]
        if mode == "ddim":
            guided = (self.tokens.get("injection") == "classifier_guidance"
                      and self.head_ref is not None and self.guidance_scale > 0)
            z = Z_init.clone()
            z0 = z
            y_star = None
            if guided:
                y_star = self.head_ref(Z_init)[0].argmax(dim=1)
            for i in range(len(ddim_ts) - 1, -1, -1):
                t = ddim_ts[i]
                t_prev = ddim_ts[i - 1] if i > 0 else -1
                t_batch = torch.full((m,), t, dtype=torch.long, device=device)
                if guided:
                    eps = self._classifier_guidance(
                        denoiser, scheduler, z, t, t_batch, G, y_star, device)
                else:
                    eps = self.inject(denoiser, z, t_batch, G)
                z, z0 = scheduler.ddim_step(eps, t, t_prev, z, device)
            if guided:
                z0 = z0.clamp_min(0)
                z0 = z0 / z0.sum(dim=1, keepdim=True).clamp_min(1e-8)
            return z0
        if mode == "ddpm":
            z = Z_init.clone()
            z0 = z
            for i in range(len(ddim_ts) - 1, -1, -1):
                t = ddim_ts[i]
                t_batch = torch.full((m,), t, dtype=torch.long, device=device)
                eps = self.inject(denoiser, z, t_batch, G)
                z0 = scheduler.reconstruct_x0(z, t, eps)
                z = scheduler.step(eps, t, z)
            return z0
        if mode == "none":
            return Z_init
        return Z_init

    def _classifier_guidance(self, denoiser, scheduler, z, t, t_batch, cond,
                             y_star, device):
        sigma_t = scheduler.sqrt_one_minus_alphas_cumprod[t].to(device)
        with torch.enable_grad():
            z_in = z.detach().requires_grad_(True)
            eps = self.inject(denoiser, z_in, t_batch, cond)
            x0hat = scheduler.reconstruct_x0(z_in, t, eps)
            p = x0hat.clamp_min(0)
            p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
            q, _ = self.head_ref(p)
            logp = torch.log(q.gather(1, y_star.view(-1, 1)).clamp_min(EPS)).sum()
            grad = torch.autograd.grad(logp, z_in)[0]
        return eps.detach() - self.guidance_scale * sigma_t * grad.detach()


def _knn_mean(Z: torch.Tensor, K: int, eps: float = 1e-8) -> torch.Tensor:
    """视图内 KNN 邻域均值（不含自身）。Z:[n,d] -> [n,d]。"""
    n = Z.shape[0]
    if n == 1:
        return Z.clone()
    k = min(K, n - 1)
    dist2 = torch.cdist(Z, Z, p=2) ** 2
    eye = torch.eye(n, device=Z.device, dtype=Z.dtype)
    dist2 = dist2 + eye * 1e12
    _, idx = torch.topk(dist2, k, dim=1, largest=False)
    neigh = Z[idx]
    return neigh.mean(dim=1)


def instantiate_condition(axes: Dict[str, Any], code: str = "",
                          latent_dim: int = 16) -> ConditionModule:
    """把六轴（字母键或描述性键均可）实例化为 ConditionModule。

    code 非空时，condition_source(B) 由这段 LLM 现写代码实现（沙箱编译 + 冒烟校验）；
    其余轴（注入/对齐/采样/范围）仍用词表 token。这样每个原语可以是一个
    「真正不同的扩散条件」，而不是词表组合。
    会逐轴规范化为可执行 token，并汇总是否整体可执行（supported）。
    """
    from .primitives import normalize_axes
    named = normalize_axes(axes)
    tokens: Dict[str, str] = {}
    reasons: List[str] = []
    ok_all = True
    fn = None
    custom = bool(code and code.strip())

    if custom:
        tokens["condition_source"] = "custom_code"
        try:
            fn = compile_condition_code(code)
            ok, why = smoke_check_condition(fn, latent_dim)
            if not ok:
                ok_all = False
                reasons.append(f"condition_source(custom_code) 冒烟失败: {why}")
                fn = None
        except CodeConditionError as e:
            ok_all = False
            reasons.append(f"condition_source(custom_code) 不合法: {e}")
            fn = None
    else:
        token, ok, note = canonicalize_axis("condition_source", named["condition_source"])
        tokens["condition_source"] = token
        if not ok:
            ok_all = False
            reasons.append(f"condition_source='{named['condition_source']}' -> {note}")
        elif note:
            reasons.append(f"condition_source: {note}")

    for a in ("diffusion_target", "injection", "alignment", "sampling", "scope"):
        token, ok, note = canonicalize_axis(a, named[a])
        tokens[a] = token
        if not ok:
            ok_all = False
            reasons.append(f"{a}='{named[a]}' -> {note}")
        elif note:
            reasons.append(f"{a}: {note}")

    return ConditionModule(axes=named, tokens=tokens, _supported=ok_all,
                           reasons=reasons, fn=fn, custom=custom)
