import os
import sys
import numpy as np
import scipy.io as sio


def _autoencoder_reduce(Xnp, out_dim=10, epochs=100, lr=1e-3, bs=256, seed=0):
    """Project features to `out_dim` with a fully-connected autoencoder.
    Returns the bottleneck codes [N, out_dim]."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.from_numpy(Xnp).float().to(device)
    N, D = X.shape

    enc = nn.Sequential(nn.Linear(D, 1024), nn.ReLU(),
                        nn.Linear(1024, 256), nn.ReLU(),
                        nn.Linear(256, out_dim)).to(device)
    dec = nn.Sequential(nn.Linear(out_dim, 256), nn.ReLU(),
                        nn.Linear(256, 1024), nn.ReLU(),
                        nn.Linear(1024, D)).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            xb = X[perm[s:s + bs]]
            loss = F.mse_loss(dec(enc(xb)), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        Z = enc(X).cpu().numpy()
    del X
    return Z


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

    elif data_name in ['MNIST-USPS']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'MNIST-USPS.mat'))
        ykey = next(k for k in ['gnd', 'Y', 'gt', 'y'] if k in mat)
        y = np.squeeze(np.asarray(mat[ykey]))
        n = y.shape[0]
        for j in range(np.asarray(mat['X']).shape[1]):
            a = np.asarray(mat['X'][0][j]).astype('float32')
            if a.shape[0] != n and a.shape[1] == n:
                a = a.T
            X_list.append(a)
        Y_list.append(y)

    elif data_name in ['CUB']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'cub_googlenet_doc2vec_c10.mat'))
        X_list.append(np.asarray(mat['X'][0][0]).astype('float32'))
        X_list.append(np.asarray(mat['X'][0][1]).astype('float32'))
        Y_list.append(np.squeeze(mat['gt']))

    elif data_name in ['LandUse-21']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'LandUse-21.mat'))
        X_list.append(np.asarray(mat['X'][0][1]).astype('float32'))
        X_list.append(np.asarray(mat['X'][0][2]).astype('float32'))
        Y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['Fashion']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'Multi-Fashion.mat'))
        for k in ['X1', 'X2', 'X3']:
            arr = np.asarray(mat[k]).astype('float32')
            X_list.append(arr.reshape(arr.shape[0], -1))
        Y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['Reuters']:
        from scipy import sparse
        REUTERS_DIM = 50
        cache = os.path.join(main_dir, 'data', 'Reuters_en_fr_ae%d.npz' % REUTERS_DIM)
        if os.path.exists(cache):
            d = np.load(cache)
            X_list = [d['v0'], d['v1']]
            Y_list = [d['y']]
        else:
            from sklearn.feature_extraction.text import TfidfTransformer
            from sklearn.preprocessing import MinMaxScaler
            mat = sio.loadmat(os.path.join(main_dir, 'data', 'Reuters.mat'))
            y = np.squeeze(mat['Y']).astype('int64')
            for vi in [0, 1]:
                Xs = sparse.csr_matrix(mat['X'][0, vi])
                Xt = np.asarray(TfidfTransformer().fit_transform(Xs).todense(),
                                dtype='float32')
                Z = _autoencoder_reduce(Xt, out_dim=REUTERS_DIM, epochs=100, seed=0)
                Z = MinMaxScaler().fit_transform(Z).astype('float32')
                X_list.append(Z)
            Y_list.append(y)
            np.savez(cache, v0=X_list[0], v1=X_list[1], y=y)

    else:
        raise Exception('Undefined data_name')

    return X_list, Y_list
