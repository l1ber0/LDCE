"""Run fixed ClusGuide evaluation for one dataset, missing rate, and seed."""
import argparse
import os
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIXED_DIR = ROOT / 'LDCE' / 'fixed_condition'
ALIASES = {
    'sy3d': 'Synthetic3d',
    'mnist': 'MNIST-USPS',
    'landuse': 'LandUse-21',
    'fashion': 'Fashion',
    'reuters': 'Reuters',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=list(ALIASES) + list(ALIASES.values()))
    parser.add_argument('--rate', required=True, type=float, choices=[0.1, 0.3, 0.5, 0.7])
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--mask-seed', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--data-dir', type=Path, default=FIXED_DIR / 'data')
    parser.add_argument('--dry-run', action='store_true', help='Print config and exit without training')
    args = parser.parse_args()

    dataset = ALIASES.get(args.dataset, args.dataset)
    if args.dry_run:
        print(f'Dataset: {dataset} | Missing rate: {args.rate} | Seed: {args.seed} | '
              f'Mask seed: {args.mask_seed} | Epochs: {args.epochs} | Data dir: {args.data_dir.resolve()}')
        return

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['PYTHONHASHSEED'] = str(args.seed)

    import numpy as np
    import torch
    from sklearn.exceptions import UndefinedMetricWarning

    warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

    sys.path.insert(0, str(FIXED_DIR))
    from reproduce_data import config_for, load_dataset
    from get_indicator_matrix_A import get_mask
    from ICDM import icdm

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')

    cfg = config_for(dataset, args.rate, args.seed, args.epochs, args.mask_seed)
    X, Y = load_dataset(dataset, args.data_dir.resolve())

    np.random.seed(args.mask_seed)
    mask = get_mask(len(X), len(Y[0]), args.rate)
    Xt = [torch.from_numpy(x * mask[:, v, None]).float().to(device) for v, x in enumerate(X)]
    mt = torch.from_numpy(mask).long().to(device)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    print(f'Dataset: {dataset} | Missing rate: {args.rate} | Seed: {args.seed} | '
          f'Epochs: {args.epochs} | Device: {device}', flush=True)
    model = icdm(cfg)
    model.to_device(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])
    acc, nmi, ari = model.train(cfg, Xt, Y, mt, optimizer, device)
    print(f'Best Result: ACC={acc * 100:.2f}, NMI={nmi * 100:.2f}, ARI={ari * 100:.2f}', flush=True)


if __name__ == '__main__':
    main()
