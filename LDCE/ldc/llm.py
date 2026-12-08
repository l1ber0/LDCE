"""LLM 驱动的条件原语生成（Step 3）。

职责：调外部 LLM（Anthropic，key 从环境变量读），传入「已评估种群 + 历史摘要」，
产出下一代候选原语。LLM 只负责「生成 / 变异 / 组合」，绝不跑实验。

三类操作（写进 prompt 约束）：
  - Find Similar (exploitation)：对 top performers 仅改 1-2 个轴的小变异。
  - Find Different (exploration)：多轴远离现有种群的探索性组合。
  - New Candidates：文献迁移或重组的新原语。

输出严格为合法 JSONL（每行一个 JSON 对象，无多余文字），parent_ids 标来源。
判重不在这里做（在 runner/selection 侧用六轴 hash 完成），不信 LLM 自述。

无 API key 或网络不可用时回退到「本地变异算子」，保证整套框架可离线端到端运行。
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
import urllib.error
from typing import Any, Dict, List, Tuple

from .primitives import (ConditionPrimitive, AXES, LETTER_OF, axis_hash,
                         normalize_axes, validate_primitive)
from .protocol import LDCConfig, SearchConfig


AXIS_VOCAB: Dict[str, List[str]] = {
    "diffusion_target": ["per_view_latent"],
    "condition_source": ["adaptive_knn_graph", "intra_view_knn_mean", "view_mean",
                         "self_latent", "unconditional", "random_graph"],
    "injection": ["cross_attention", "add", "gate"],
    "alignment": ["semantic_distribution_alignment", "contrastive_only",
                  "kl_only", "none"],
    "sampling": ["ddim", "ddpm"],
    "scope": ["single_target_view"],
}


SYSTEM_PROMPT = (
    "你是不完整多视图聚类(IMVC)条件扩散方法的研究助手。"
    "你的唯一任务是沿六个轴生成/变异/组合『扩散条件原语』，绝不执行或模拟实验，"
    "绝不编造实验数值。只输出严格合法的 JSONL。"
)


def _population_digest(pop: List[ConditionPrimitive], limit: int = 24) -> str:
    rows = []
    ranked = sorted(pop, key=lambda p: p.score(), reverse=True)[:limit]
    for p in ranked:
        fit = p.fitness or {}
        score = fit.get("score")
        status = fit.get("status", "unevaluated")
        axl = p.axes_letter()
        axes_str = ", ".join(f"{LETTER_OF[a]}={p.axes[a]}" for a in AXES)
        rows.append(
            f'- id={p.id} gen={p.generation} status={status} '
            f'score={score} | {axes_str}')
    return "\n".join(rows)


def build_prompt(pop: List[ConditionPrimitive], history_summary: str,
                 search: SearchConfig, next_gen: int,
                 diffusion_only: bool = False) -> str:
    """构造发给 LLM 的用户消息。diffusion_only=True 时禁止 sampling=none。"""
    e_vocab = AXIS_VOCAB['sampling'] if diffusion_only else AXIS_VOCAB['sampling'] + ['none']
    axes_doc = (
        "六轴定义（A..F）与可参考取值：\n"
        "  A diffusion_target 扩散目标，例: per_view_latent\n"
        "  B condition_source 条件来源，例: adaptive_knn_graph / intra_view_knn_mean / "
        "view_mean / self_latent / unconditional / random_graph / 文献新机制\n"
        "  C injection 注入方式，例: cross_attention / add / gate / FiLM / classifier_guidance / classifier_free_guidance\n"
        "  D alignment 对齐约束，例: semantic_distribution_alignment / contrastive_only / "
        "kl_only / none\n"
        "  E sampling 采样策略，例: DDIM / DDPM / RePaint / DPS\n"
        "  F scope 作用范围，例: single_target_view\n"
    )
    exec_vocab = (
        "【可执行取值 / 可执行代码 / 文献迁移】候选由系统自动校验可执行性，支持三条路径：\n"
        "(1) 基础词表取值（适合 Find Similar 小变异）——以下为基础内置 token：\n"
        f"    A: {AXIS_VOCAB['diffusion_target']}\n"
        f"    C injection: {AXIS_VOCAB['injection'] + ['none']}\n"
        f"    D alignment: {AXIS_VOCAB['alignment']}\n"
        f"    E sampling: {e_vocab}\n"
        f"    F scope: {AXIS_VOCAB['scope']}\n"
        "    注：New Candidates 文献迁移不限于上方基础词表，可自由提出扩散/IMVC 文献中的新机制，\n"
        "    系统会自动过滤并仅对当前骨架可执行的机制进行真实训练评分。\n"
        "(2) 【重点】条件源 B(condition_source) 强烈建议由你**现写代码**实现一个真正不同的扩散条件：\n"
        "    在该原语里加一个 \"code\" 字段，内容是一个 Python 函数：\n"
        "      def build_condition(Z, K):\n"
        "          # Z: [n, d] 本视图潜表示(torch.Tensor)；K: int 近邻数\n"
        "          # 只能用 torch 和 F(torch.nn.functional)，禁止 import / 文件 / 系统调用 / 双下划线\n"
        "          # 新建张量务必用 Z 的设备与类型：torch.eye(n, device=Z.device, dtype=Z.dtype) 等\n"
        "          # 必须返回与 Z 同形的条件张量 cond: [n, d]；注意 n 可能=1，避免除零/空邻居\n"
        "          ...\n"
        "          return cond\n"
        "    condition_source 轴填一个简短机制名(如 'attn_weighted_graph'/'lowrank_fusion'/"
        "'prototype_routing'/'spectral_cond')，真实实现放在 code 里。\n"
        "    这是产出「不同扩散条件」的主渠道——请让 Find Different 与 New 的候选都带 code，"
        "发明新的 c=f(Z,K) 机制（可参考 SACDG 的 A@Z、KNN 均值、注意力、低秩、原型、谱方法等，"
        "但要给出实质不同的实现）。词表里的 B 取值只留给 Find Similar 的小变异。\n"
        "    可执行词表(B, 仅小变异用): "
        f"{AXIS_VOCAB['condition_source']}\n"
    )
    ops = (
        f"请共产出 {search.n_find_similar + search.n_find_different + search.n_new} 个候选原语，"
        "分三类：\n"
        f"  1) Find Similar (exploitation)：{search.n_find_similar} 个。"
        "选当前 top performers，仅改动 1-2 个轴做小变异，source 标 'llm-find-similar'。\n"
        f"  2) Find Different (exploration)：{search.n_find_different} 个。"
        "多轴远离现有种群的探索性组合，source 标 'llm-find-different'。\n"
        f"  3) New Candidates：{search.n_new} 个。"
        "从扩散/IMVC 文献迁移或重组的新原语，source 标 'llm-new'。\n"
    )
    schema = (
        "每行输出一个 JSON 对象，键固定为：\n"
        '  id(字符串), name, source, category, '
        'axes(对象，含 diffusion_target/condition_source/injection/alignment/sampling/scope 六键), '
        'mechanism(中文机理), formula(ASCII 公式), cost, caveat, '
        'ref(对象), generation(整数), parent_ids(字符串数组，标来源原语 id), '
        'code(字符串，条件实现代码；无自定义条件时给空串 "")。\n'
        f"generation 一律填 {next_gen}。不要输出 fitness（由实验回填）。\n"
        'code 内的换行/引号必须按 JSON 规范转义（\\n、\\"），保证整行是合法 JSON。\n'
    )
    diff_rule = ("  - 【硬约束】E sampling 只能是 ddim 或 ddpm，禁止 none/其它——必须是真正用扩散的条件。\n"
                 if diffusion_only else "")
    rules = (
        "硬性要求：\n"
        "  - 只输出 JSONL，每行一个 JSON 对象，不要任何解释、不要 markdown 代码围栏。\n"
        f"{diff_rule}"
        "  - 六轴必须齐全且为非空字符串。\n"
        "  - parent_ids 必须指向上方种群里真实存在的 id（New Candidates 可为空数组）。\n"
        "  - 不要重复已有条件（六轴+代码判重由系统完成，请让每个 code 实质不同）。\n"
        "  - formula 用 ASCII，不要 LaTeX、不要 Unicode 数学符号。\n"
        "  - code 只用 torch 和 F，禁止 import/文件/系统调用/双下划线；返回 [n,d] 同形张量。\n"
    )
    digest = _population_digest(pop)
    digest = digest if digest.strip() else "（空）"
    return (
        f"{axes_doc}\n{exec_vocab}\n"
        f"当前种群（按 fitness 降序，含已评估分数）：\n{digest}\n\n"
        f"历史摘要：\n{history_summary or '（无）'}\n\n"
        f"{ops}\n{schema}\n{rules}"
    )


def call_anthropic(prompt: str, cfg: LDCConfig) -> str:
    """调用 Anthropic Messages API，返回模型输出文本。失败抛异常。"""
    key = os.environ.get(cfg.llm.api_key_env, "").strip()
    if not key:
        raise RuntimeError(f"环境变量 {cfg.llm.api_key_env} 未设置")

    payload = {
        "model": cfg.llm.model,
        "max_tokens": cfg.llm.max_tokens,
        "temperature": cfg.llm.temperature,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=data,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    parts = body.get("content", [])
    text = "".join(b.get("text", "") for b in parts if b.get("type") == "text")
    return text


def call_openai_compatible(prompt: str, cfg: LDCConfig, base_url: str) -> str:
    """调用 OpenAI-compatible /chat/completions，返回文本。key 从环境变量读。"""
    key = os.environ.get(cfg.llm.api_key_env, "").strip()
    if not key:
        raise RuntimeError(f"环境变量 {cfg.llm.api_key_env} 未设置")
    payload = {
        "model": cfg.llm.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": cfg.llm.max_tokens,
        "temperature": cfg.llm.temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def call_deepseek(prompt: str, cfg: LDCConfig) -> str:
    """调用 DeepSeek API（OpenAI-compatible）。"""
    base = cfg.llm.base_url or "https://api.deepseek.com"
    return call_openai_compatible(prompt, cfg, base)


def call_llm(prompt: str, cfg: LDCConfig) -> str:
    """按 cfg.llm.provider 分发到对应后端。返回模型输出文本。"""
    provider = (cfg.llm.provider or "anthropic").strip().lower()
    if provider == "anthropic":
        return call_anthropic(prompt, cfg)
    if provider == "deepseek":
        return call_deepseek(prompt, cfg)
    if provider in ("openai", "openai_compatible", "vllm", "custom"):
        if not cfg.llm.base_url:
            raise RuntimeError(f"provider={provider} 需要在 LLMConfig.base_url 配置接口地址")
        return call_openai_compatible(prompt, cfg, cfg.llm.base_url)
    raise RuntimeError(f"未知 LLM provider: {provider}")


def resolve_provider(cfg: LDCConfig) -> str:
    """若配置的 provider 对应环境变量无 key，则自动切换到「有 key」的 provider。

    返回一句话说明（写入 meta）。就地修改 cfg.llm 的 provider/api_key_env/model。
    优先级：先尊重已配置且有 key 的 provider；否则 DeepSeek > Anthropic。
    """
    def has(env):
        return bool(os.environ.get(env, "").strip())

    if has(cfg.llm.api_key_env):
        return f"使用已配置 provider={cfg.llm.provider} (key={cfg.llm.api_key_env})"
    if has("DEEPSEEK_API_KEY"):
        cfg.llm.provider = "deepseek"
        cfg.llm.api_key_env = "DEEPSEEK_API_KEY"
        if "deepseek" not in (cfg.llm.model or ""):
            cfg.llm.model = "deepseek-chat"
        return "自动切换到 DeepSeek (检测到 DEEPSEEK_API_KEY)"
    if has("ANTHROPIC_API_KEY"):
        cfg.llm.provider = "anthropic"
        cfg.llm.api_key_env = "ANTHROPIC_API_KEY"
        return "自动切换到 Anthropic (检测到 ANTHROPIC_API_KEY)"
    return "无可用 LLM key，将回退本地变异算子"


def decode_json_objects(text: str) -> Tuple[List[Dict], List[str]]:
    """Shared LDCE object extraction; retain parse errors, never alter code strings."""
    records: List[Dict] = []
    errors: List[str] = []
    body = _strip_fences(text)
    dec = json.JSONDecoder()
    i, n = 0, len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        if body[i] != "{":
            nb = body.find("{", i)
            if nb == -1:
                break
            i = nb
        try:
            rec, end = dec.raw_decode(body, i)
        except json.JSONDecodeError as e:
            errors.append(f"JSON 解析失败@{i}: {e}")
            nb = body.find("{", i + 1)
            if nb == -1:
                break
            i = nb
            continue
        i = end
        if not isinstance(rec, dict):
            errors.append("非对象")
            continue
        records.append(rec)
    return records, errors


def parse_jsonl_candidates(text: str, next_gen: int) -> Tuple[List[ConditionPrimitive], List[str]]:
    """Decode through the shared parser, then validate the original primitive schema."""
    records, errors = decode_json_objects(text)
    prims: List[ConditionPrimitive] = []
    for rec in records:
        rec.setdefault("generation", next_gen)
        rec.setdefault("source", "llm")
        rec.pop("fitness", None)
        ok, errs = validate_primitive(rec)
        if not ok:
            errors.append(f"校验失败: {errs} | id={rec.get('id')}")
            continue
        prims.append(ConditionPrimitive.from_record(rec))
    return prims, errors


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return text


def _make_prim(axes: Dict[str, str], source: str, parents: List[str],
               next_gen: int, name: str, mechanism: str) -> ConditionPrimitive:
    axes = normalize_axes(axes)
    return ConditionPrimitive(
        id="cond-" + axis_hash(axes),
        axes=axes, name=name, source=source,
        category="llm_local_fallback",
        mechanism=mechanism,
        formula="c=f(Z); eps_hat=eps_theta(z_t,t,c)",
        cost="同 SACDG 量级", caveat="本地回退算子生成，未经文献校核",
        ref={"note": "local-fallback"},
        generation=next_gen, parent_ids=parents, fitness=None,
    )


def local_propose(pop: List[ConditionPrimitive], search: SearchConfig,
                  next_gen: int, rng: random.Random) -> List[ConditionPrimitive]:
    """LLM 不可用时的确定性回退：用词表实现三类操作。"""
    evaluated = sorted(
        [p for p in pop if p.fitness and p.fitness.get("status") == "ok"],
        key=lambda p: p.score(), reverse=True)
    base_pool = evaluated or pop or []
    out: List[ConditionPrimitive] = []
    existing_hashes = {axis_hash(p.axes) for p in pop}

    def fresh(axes, source, parents, name, mech):
        h = axis_hash(axes)
        if h in existing_hashes or h in {axis_hash(o.axes) for o in out}:
            return None
        return _make_prim(axes, source, parents, next_gen, name, mech)

    for _ in range(search.n_find_similar * 4):
        if len([o for o in out if o.source == "llm-find-similar"]) >= search.n_find_similar:
            break
        if not base_pool:
            break
        parent = base_pool[rng.randrange(min(3, len(base_pool)))]
        axes = dict(parent.axes)
        n_change = rng.choice([1, 2])
        for a in rng.sample(AXES, n_change):
            axes[a] = rng.choice(AXIS_VOCAB[a])
        cand = fresh(axes, "llm-find-similar", [parent.id],
                     "FS-" + parent.id[:8], "对 top performer 的 1-2 轴小变异（本地）")
        if cand:
            out.append(cand)

    for _ in range(search.n_find_different * 6):
        if len([o for o in out if o.source == "llm-find-different"]) >= search.n_find_different:
            break
        axes = {a: rng.choice(AXIS_VOCAB[a]) for a in AXES}
        parents = [base_pool[0].id] if base_pool else []
        cand = fresh(axes, "llm-find-different", parents,
                     "FD-explore", "多轴远离现有种群的探索组合（本地）")
        if cand:
            out.append(cand)

    for _ in range(search.n_new * 6):
        if len([o for o in out if o.source == "llm-new"]) >= search.n_new:
            break
        if len(base_pool) >= 2:
            pa, pb = rng.sample(base_pool[:max(2, len(base_pool))], 2)
        elif base_pool:
            pa = pb = base_pool[0]
        else:
            break
        axes = {a: (pa.axes[a] if rng.random() < 0.5 else pb.axes[a]) for a in AXES}
        cand = fresh(axes, "llm-new", [pa.id, pb.id],
                     "NEW-recomb", "两个父代原语的轴重组（本地）")
        if cand:
            out.append(cand)

    return out


def propose_candidates(pop: List[ConditionPrimitive], history_summary: str,
                       cfg: LDCConfig, next_gen: int,
                       rng: random.Random = None) -> Tuple[List[ConditionPrimitive], Dict[str, Any]]:
    """产出下一代候选原语。优先调 LLM；失败且允许时回退本地算子。

    返回 (candidates, meta)。meta 记录来源(llm/local)、原始文本、解析错误等，便于审计。
    """
    if rng is None:
        rng = random.Random(20260630 + next_gen)
    meta: Dict[str, Any] = {"mode": None, "errors": [], "raw": None}

    resolve_note = resolve_provider(cfg)
    meta["provider_note"] = resolve_note
    meta["provider"] = cfg.llm.provider

    key = os.environ.get(cfg.llm.api_key_env, "").strip()
    if key:
        try:
            prompt = build_prompt(pop, history_summary, cfg.search, next_gen,
                                  diffusion_only=getattr(cfg.eval, "diffusion_only", False))
            text = call_llm(prompt, cfg)
            meta["raw"] = text
            cands, errs = parse_jsonl_candidates(text, next_gen)
            meta["errors"] = errs
            if cands:
                meta["mode"] = "llm"
                return cands, meta
            meta["errors"].append("LLM 未产出可用候选")
        except Exception as e:
            meta["errors"].append(f"LLM 调用失败: {e}")

    if cfg.llm.allow_local_fallback:
        meta["mode"] = "local"
        cands = local_propose(pop, cfg.search, next_gen, rng)
        return cands, meta

    meta["mode"] = "none"
    return [], meta
