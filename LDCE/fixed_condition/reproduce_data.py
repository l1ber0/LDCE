"""Data and configuration for fixed ClusGuide single-seed reproduction."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ['Synthetic3d', 'MNIST-USPS', 'LandUse-21', 'Fashion', 'Reuters']
FILES = dict(zip(DATASETS, ['synthetic3d.mat', 'MNIST-USPS.mat', 'LandUse-21.mat',
                          'Multi-Fashion.mat', 'Reuters_en_fr_ae50.npz']))
RATES = [0.1, 0.3, 0.5, 0.7]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def key(dataset, rate, seed):
    return f'{dataset}_mr{rate:.1f}_seed{seed:03d}'


def config_for(dataset, rate, seed, epochs=200, mask_seed=1):
    import sys
    sys.path.insert(0, str(ROOT))
    from configure import get_default_config
    cfg = get_default_config(dataset)
    cfg.update(dataset=dataset, print_num=10)
    cfg['training'].update(seed=seed, mask_seed=mask_seed, missing_rate=rate, epoch=epochs)
    cfg['diffusion']['guidance_scale'] = 1.0
    return cfg


def load_dataset(dataset, data_dir):
    import numpy as np
    from scipy.io import loadmat
    path = Path(data_dir) / FILES[dataset]
    if dataset == 'Reuters':
        if not path.is_file():
            raw_mat = Path(data_dir) / 'Reuters.mat'
            if raw_mat.is_file():
                import sys
                from scipy import sparse
                from sklearn.feature_extraction.text import TfidfTransformer
                from sklearn.preprocessing import MinMaxScaler
                sys.path.insert(0, str(ROOT))
                from datasets import _autoencoder_reduce
                mat = loadmat(raw_mat)
                y_raw = np.squeeze(mat['Y']).astype('int64')
                proj = []
                for vi in [0, 1]:
                    Xs = sparse.csr_matrix(mat['X'][0, vi])
                    Xt = np.asarray(TfidfTransformer().fit_transform(Xs).todense(), dtype='float32')
                    Z = _autoencoder_reduce(Xt, out_dim=50, epochs=100, seed=0)
                    proj.append(MinMaxScaler().fit_transform(Z).astype('float32'))
                np.savez(path, v0=proj[0], v1=proj[1], y=y_raw)
        with np.load(path, allow_pickle=False) as d:
            views = [d['v0'].copy(), d['v1'].copy()]
            y = d['y'].copy().reshape(-1)
    else:
        mat = loadmat(path)
        if dataset == 'Synthetic3d':
            views = [mat['X'][v][0] for v in range(mat['X'].shape[0])]
            y = mat['Y'].reshape(-1)
        elif dataset == 'MNIST-USPS':
            y = mat[next(k for k in ['gnd', 'Y', 'gt', 'y'] if k in mat)].reshape(-1)
            views = [mat['X'][0][j] for j in range(mat['X'].shape[1])]
            views = [a.T if a.shape[0] != len(y) and a.shape[1] == len(y) else a for a in views]
        elif dataset == 'LandUse-21':
            views = [mat['X'][0][1], mat['X'][0][2]]
            y = mat['Y'].reshape(-1)
        else:
            views = [mat[k].reshape(mat[k].shape[0], -1) for k in ['X1', 'X2', 'X3']]
            y = mat['Y'].reshape(-1)
    views = [np.asarray(a, dtype=np.float32) for a in views]
    cfg = config_for(dataset, 0.1, 1)
    expected = [a[0] for a in cfg['Autoencoder']['archs']]
    if len(views) != len(expected) or [a.shape[1] for a in views] != expected:
        raise ValueError(f'{dataset}: expected view dimensions {expected}, got {[a.shape for a in views]}')
    if not np.isfinite(y).all() or len(np.unique(y)) != cfg['training']['n_clusters']:
        raise ValueError(f'{dataset}: invalid labels/class count')
    if any(a.ndim != 2 or len(a) != len(y) or not np.isfinite(a).all() for a in views):
        raise ValueError(f'{dataset}: invalid shape or nonfinite features')
    return views, [y]
