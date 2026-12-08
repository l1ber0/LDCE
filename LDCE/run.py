import os
import random
import argparse
import numpy as np
import torch

from get_indicator_matrix_A import get_mask
from datasets import load_data
from configure import get_default_config
from ICDM import icdm


def main(MR):
    """单方法模式：保留原 SACDG 行为（固定条件，不做搜索）。"""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.devices)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    print("GPU:", use_cuda)

    config = get_default_config(dataset)
    config['dataset'] = dataset
    config['print_num'] = 10
    print("Data set:", config['dataset'])

    seed = config['training']['seed']
    X_list, Y_list = load_data(config)
    V = len(X_list)
    N = X_list[0].shape[0]
    print("Views:", V, "Samples:", N)

    for missingrate in MR:
        config['training']['missing_rate'] = missingrate
        print('-------------------- Missing rate = %s --------------------' % missingrate)
        for data_seed in range(1, args.test_time + 1):
            np.random.seed(1)
            mask = get_mask(V, N, missingrate)

            X_tensors = []
            for v in range(V):
                xv = X_list[v] * mask[:, v][:, np.newaxis]
                X_tensors.append(torch.from_numpy(xv).float().to(device))
            mask_t = torch.from_numpy(mask).long().to(device)

            np.random.seed(seed)
            random.seed(seed)
            os.environ['PYTHONHASHSEED'] = str(seed)
            torch.manual_seed(seed)
            if use_cuda:
                torch.cuda.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = True

            model = icdm(config)
            model.to_device(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'])

            acc, nmi, ari = model.train(config, X_tensors, Y_list, mask_t, optimizer, device)
            print('------ run %d done | Missing rate = %s ------' % (data_seed, missingrate))
            print("ACC {:.2f}, NMI {:.2f}, ARI {:.2f}".format(acc, nmi, ari))


def run_evolve():
    """进化搜索模式：LDC 主循环（LLM 驱动的扩散条件搜索）。"""
    from ldc.protocol import quick_config, paper_config, smoke_config, LDCConfig
    from ldc.orchestrator import Orchestrator

    if args.ldc_config and os.path.exists(args.ldc_config):
        cfg = LDCConfig.load(args.ldc_config)
    elif args.preset == 'paper':
        cfg = paper_config()
    elif args.preset == 'smoke':
        cfg = smoke_config()
    else:
        cfg = quick_config()

    if args.max_gen is not None:
        cfg.search.max_gen = args.max_gen
    cfg.device = 'cuda' if (torch.cuda.is_available() and args.devices != '-1') else 'cpu'

    print("[LDC] 评估口径:", cfg.eval.datasets, "missing_rates=", cfg.eval.missing_rates,
          "seeds=", cfg.eval.seeds, "epochs=", cfg.eval.epochs)
    orch = Orchestrator(cfg, verbose=True)
    best = orch.run()
    if best is not None:
        print("[LDC] 最优原语:", best.id, "score=", best.score())


if __name__ == '__main__':
    datasets = {1: "Synthetic3d", 2: "CUB"}

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'evolve'],
                        help='single: 原 SACDG 单方法; evolve: LDC 进化搜索')
    parser.add_argument('--dataset', type=int, default=1, help='dataset id (single 模式)')
    parser.add_argument('--test_time', type=int, default=1, help='number of test times (single 模式)')
    parser.add_argument('--devices', type=str, default='0', help='gpu device ids')
    parser.add_argument('--preset', type=str, default='quick',
                        choices=['smoke', 'quick', 'paper'],
                        help='evolve 预设: smoke(冒烟) / quick(单MR全epoch筛选) / paper(4MR多seed)')
    parser.add_argument('--ldc_config', type=str, default=None, help='LDC 配置 JSON 路径')
    parser.add_argument('--max_gen', type=int, default=None, help='覆盖最大代数')
    args = parser.parse_args()

    if args.mode == 'evolve':
        run_evolve()
    else:
        dataset = datasets[args.dataset]
        MisingRate = [0.5]
        main(MR=MisingRate)
