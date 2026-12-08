import os
import random
import argparse
import numpy as np
import torch

from get_indicator_matrix_A import get_mask
from datasets import load_data
from configure import get_default_config
from ICDM import icdm

RESULTS_XLSX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.xlsx")


def append_result_to_excel(row, xlsx_path=RESULTS_XLSX):
    try:
        from openpyxl import Workbook, load_workbook
    except ImportError:
        print("openpyxl not installed -> skip Excel export (pip install openpyxl)")
        return
    if os.path.exists(xlsx_path):
        wb = load_workbook(xlsx_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "results"
        ws.append(list(row.keys()))
    ws.append(list(row.values()))
    wb.save(xlsx_path)


def main(MR):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.devices)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    print("GPU:", use_cuda)

    config = get_default_config(dataset)
    config['dataset'] = dataset
    config['print_num'] = 10
    config['diffusion'].setdefault('guidance_scale', 1.0)
    print("Data set:", config['dataset'], "| guidance_scale:", config['diffusion']['guidance_scale'])

    seed = random.SystemRandom().randint(1, 200)
    config['training']['seed'] = seed
    print('Random training seed:', seed)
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

            append_result_to_excel({
                "dataset": config["dataset"],
                "missing_rate": round(float(missingrate), 2),
                "run": data_seed,
                "views": V,
                "n_clusters": config["training"]["n_clusters"],
                "emb_size": config["diffusion"]["emb_size"],
                "num_timesteps": config["noise_scheduler"]["num_timesteps"],
                "ddim_steps": config["diffusion"]["ddim_steps"],
                "n_heads": config["diffusion"]["n_heads"],
                "K": config["training"]["K"],
                "lambda1": config["training"]["lambda1"],
                "lambda2": config["training"]["lambda2"],
                "epoch": config["training"]["epoch"],
                "lr": config["training"]["lr"],
                "seed": seed,
                "ACC": round(acc * 100, 2),
                "NMI": round(nmi * 100, 2),
                "ARI": round(ari * 100, 2),
            })


if __name__ == '__main__':
    datasets = {1: "Synthetic3d", 2: "CUB", 3: "MNIST-USPS", 4: "LandUse-21", 5: "Fashion", 6: "Reuters"}

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=int, default=1, help='dataset id')
    parser.add_argument('--test_time', type=int, default=1, help='number of test times')
    parser.add_argument('--devices', type=str, default='0', help='gpu device ids')
    args = parser.parse_args()
    dataset = datasets[args.dataset]

    MisingRate = [0.1, 0.3, 0.5, 0.7]
    main(MR=MisingRate)
