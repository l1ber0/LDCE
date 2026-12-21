import os
import sys
import numpy as np
import scipy.io as sio
import scipy.sparse as sp


def load_data(config):
    """Load a multi-view dataset as a list of V views."""
    data_name = config['dataset']
    main_dir = sys.path[0]

    X_list, Y_list = [], []

    if data_name in ['Synthetic3d']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'synthetic3d.mat'))
        V = mat['X'].shape[0]
        for v in range(V):
            X_list.append(np.asarray(mat['X'][v][0]).astype('float32'))
        Y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['CUB']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'cub_googlenet_doc2vec_c10.mat'))
        X_list.append(np.asarray(mat['X'][0][0]).astype('float32'))
        X_list.append(np.asarray(mat['X'][0][1]).astype('float32'))
        Y_list.append(np.squeeze(mat['gt']))

    elif data_name in ['MNIST-USPS']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'MNIST-USPS.mat'))
        X = mat['X']
        for v in range(X.shape[1]):
            X_list.append(np.asarray(X[0][v]).astype('float32'))
        Y_list.append(np.squeeze(mat['gnd']).astype('int64'))

    elif data_name in ['LandUse-21']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'LandUse-21.mat'))
        X = mat['X']
        for v in range(X.shape[1]):
            X_list.append(np.asarray(X[0][v]).astype('float32'))
        Y_list.append(np.squeeze(mat['Y']).astype('int64'))

    elif data_name in ['Reuters']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'Reuters.mat'))
        X = mat['X']
        Y = np.squeeze(mat['Y']).astype('int64')
        V = X.shape[1]
        N = X[0][0].shape[0]

        sub = config.get('reuters_subsample', None)
        if sub is not None and sub < N:
            rng = np.random.RandomState(config.get('reuters_sub_seed', 0))
            idx = _stratified_subsample(Y, sub, rng)
        else:
            idx = np.arange(N)

        for v in range(V):
            xv = X[0][v]
            xv = xv[idx]
            if sp.issparse(xv):
                xv = xv.toarray()
            X_list.append(np.asarray(xv, dtype='float32'))
        Y_list.append(Y[idx])

    else:
        raise Exception('Undefined data_name')

    return X_list, Y_list


def _stratified_subsample(Y, n_sub, rng):
    """按类分层子采样出约 n_sub 个样本的下标（保持类比例、可复现）。"""
    Y = np.asarray(Y)
    classes = np.unique(Y)
    per = max(1, n_sub // len(classes))
    idx = []
    for c in classes:
        ci = np.where(Y == c)[0]
        take = min(per, len(ci))
        idx.append(rng.choice(ci, size=take, replace=False))
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return np.sort(idx)
