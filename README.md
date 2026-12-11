# {Beyond Manual Design: Evolving Diffusion Conditions with LLMs for Incomplete Multi-View Clustering

[Quick start](#-quick-start) · [Motivation & Framework](#-motivation--framework) · [Datasets](#-benchmark-datasets)

Official PyTorch implementation for **Beyond Manual Design: Evolving Diffusion Conditions with LLMs for Incomplete Multi-View Clustering** (Qian Guo, Hao Li, Xinyan Liang*, Shuai Li, Gaohui Zuo, Zhihua Cui).

LDCE formulates diffusion-condition design for incomplete multi-view clustering (IMVC) as an automated evolutionary search over structured, executable six-axis specifications. This repository provides two modules:

- **LLM-Driven Evolutionary Search (`LDCE/`)**: closed-loop condition generation, sandboxed code synthesis, progressive two-stage screening, and evolutionary selection (`--mode evolve`).
- **Fixed-Condition Evaluation (`reproduce_config.py` + `LDCE/fixed_condition/`)**: reproducible evaluation of the discovered **ClusGuide** condition across five benchmark datasets and four missing ratios (Table 1).

---

## 🚀 Quick start

### 1. Environment

Tested with **Python 3.10** and **PyTorch 2.11.0 (CUDA)** on a single NVIDIA RTX 4070. Install a CUDA-enabled PyTorch build matching your system first, then install the remaining dependencies:

```bash
git clone https://github.com/l1ber0/LDCE.git
cd LDCE
pip install torch   # install the CUDA build matching your driver
pip install -r requirements.txt
```

### 2. Data preparation

- **Included in this repository** (ready to run out of the box):
  - `synthetic3d.mat` (in both `LDCE/data/` and `LDCE/fixed_condition/data/`)
  - `MNIST-USPS.mat` (in `LDCE/fixed_condition/data/`)
- **Download from [Google Drive](https://drive.google.com/drive/folders/1A9WdDMQ9mZKZAe62xCiydt5dEUGHX6GL?usp=drive_link)**:
  - `LandUse-21.mat`, `Multi-Fashion.mat`, and `Reuters.mat`
  - Place all three under `LDCE/fixed_condition/data/` (or pass `--data-dir PATH` for Table 1 evaluation; `Reuters_en_fr_ae50.npz` is automatically generated and cached from `Reuters.mat` on the first Reuters run).
  - For Stage-2 evolutionary search validation, also place `Reuters.mat` under `LDCE/data/`.

### 3. Run fixed-condition evaluation (Table 1 — ClusGuide)

Run from the repository root (`--dataset`: `sy3d`, `mnist`, `fashion`, `landuse`, or `reuters`; `--rate`: `0.1`, `0.3`, `0.5`, or `0.7`):

```bash
python reproduce_config.py --dataset sy3d --rate 0.1 --seed 1
```

### 4. Run LLM-driven evolutionary search

Supply your API key via an environment variable (never hardcode keys into configuration files). By default, both `--preset quick` and [ldc_search30.json](LDCE/ldc_search30.json) use the **DeepSeek API** (`DEEPSEEK_API_KEY`, `deepseek-chat`):

```bash
cd LDCE

# Linux / macOS
export DEEPSEEK_API_KEY="your_api_key"
python run.py --mode evolve --ldc_config ldc_search30.json

# Windows PowerShell
$env:DEEPSEEK_API_KEY="your_api_key"
python run.py --mode evolve --ldc_config ldc_search30.json
```

You can also run the built-in presets (`quick` / `smoke` / `paper`) via `python run.py --mode evolve --preset quick`, or switch to Anthropic / any OpenAI-compatible provider by editing the `llm` block in [LDCE/ldc_search30.json](LDCE/ldc_search30.json) (or `LLMConfig` in [LDCE/ldc/protocol.py](LDCE/ldc/protocol.py)).

---

## 🧭 Motivation & Framework

<p align="center">
  <img src="figures/figure1_motivation.png" width="760" alt="Motivation of LDCE: manual condition design vs. LLM-driven diffusion condition evolution">
</p>

**Figure 1.** Motivation of LDCE. In the vast six-axis condition space $\mathcal{C}$, manual design relies on experience to fix a single point, whereas LDCE uses LLM-guided evolution to explore diverse designs and discover $c^{*}$ with consistent clustering gains.

<p align="center">
  <img src="figures/figure2_framework.png" width="880" alt="Overall framework of LDCE">
</p>

**Figure 2.** Overall framework of LDCE. Starting from the 19-seed initial population ([pop.jsonl](LDCE/generated/pop.jsonl)), the LLM iteratively generates, recombines, and refines executable diffusion conditions; candidates are screened progressively on `Synthetic3d` and `Reuters` before final full-benchmark evaluation.

---

## 📊 Benchmark datasets

Dataset statistics match Table 6 (Appendix A) of the paper:

| Dataset | Samples ($N$) | Views ($V$) | Clusters ($K$) | Feature dimensions |
| :--- | :---: | :---: | :---: | :--- |
| **Synthetic3d** | 600 | 3 | 3 | `3, 3, 3` |
| **MNIST-USPS** | 5,000 | 2 | 10 | `784, 256` |
| **LandUse-21** | 2,100 | 2 | 21 | `59, 40` |
| **Fashion** | 10,000 | 3 | 10 | `784, 784, 784` |
| **Reuters** | 18,758 | 2 | 6 | `50, 50` |
