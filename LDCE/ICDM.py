import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils import shuffle

from loss import ClusterLoss
from evaluation import evaluation
from baseModels import (Autoencoder, ClusterProject, CrossAttentionDenoiser,
                        CrossViewAdjacencyFusion, NoiseScheduler,
                        build_adaptive_graph)


class icdm():
    """Structure-Aware Conditional Diffusion Generation (SACDG).

    A V-view generic implementation:
      - View-specific autoencoders            (Eq.1-2)
      - Adaptive neighborhood graph (ANGC)     (Eq.3-4)
      - Cross-attention conditional diffusion  (Eq.5-10)
      - Semantic distribution alignment (SDA)  (Eq.11-17)
      - Cross-view adjacency fusion (CAF)+DDIM (Eq.20-24)
    """

    def __init__(self, config, condition=None):
        self._config = config
        archs = config['Autoencoder']['archs']
        acts = config['Autoencoder']['activations']
        bn = config['Autoencoder']['batchnorm']
        self.V = len(archs)
        self._latent_dim = archs[0][-1]
        for a in archs:
            if a[-1] != self._latent_dim:
                raise ValueError('Inconsistent latent dim across views!')

        if condition is None:
            from ldc.conditions import instantiate_condition
            condition = instantiate_condition({
                'diffusion_target': 'per_view_latent',
                'condition_source': 'adaptive_knn_graph',
                'injection': 'cross_attention',
                'alignment': 'semantic_distribution_alignment',
                'sampling': 'DDIM',
                'scope': 'single_target_view',
            })
        self.condition = condition
        injection = condition.tokens.get('injection', 'cross_attention')
        if injection == 'classifier_guidance':
            injection = 'cross_attention'

        self.aes = nn.ModuleList([Autoencoder(archs[v], acts[v], bn) for v in range(self.V)])
        self.dfs = nn.ModuleList([
            CrossAttentionDenoiser(config['diffusion']['emb_size'],
                                   config['diffusion']['time_type'],
                                   self._latent_dim,
                                   config['diffusion']['n_heads'],
                                   injection=injection)
            for _ in range(self.V)])
        self.head = ClusterProject(self._latent_dim, config['training']['n_clusters'])
        self.caf = CrossViewAdjacencyFusion(self.V)
        self.noise_scheduler = NoiseScheduler(config['noise_scheduler']['num_timesteps'],
                                              beta_schedule=config['noise_scheduler']['beta_schedule'])

    def _modules(self):
        return [self.aes, self.dfs, self.head, self.caf]

    def to_device(self, device):
        for m in self._modules():
            m.to(device)
        self.noise_scheduler.to(device)

    def parameters(self):
        return itertools.chain(*[m.parameters() for m in self._modules()])

    def _set_train(self, flag=True):
        for m in self._modules():
            m.train(flag)

    def train(self, config, X_list, Y_list, mask, optimizer, device):
        if getattr(self.condition, 'requires_context', False):
            raise ValueError('Condition program C requires the fixed run_pareto/base_compute_loss training harness')
        C = config['training']['n_clusters']
        K = config['training']['K']
        lam1 = config['training']['lambda1']
        lam2 = config['training']['lambda2']
        bs = config['training']['batch_size']
        T = config['noise_scheduler']['num_timesteps']
        criterion_cluster = ClusterLoss(C, 1.0, device).to(device)

        N = X_list[0].shape[0]
        Tmp_acc, Tmp_nmi, Tmp_ari = 0, 0, 0

        for epoch in range(config['training']['epoch'] + 1):
            perm = shuffle(np.arange(N))
            loss_all = loss_rec = loss_df = loss_sda = 0.0
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                if len(idx) <= 1:
                    continue
                idx_t = torch.from_numpy(idx).long().to(device)

                rec_loss = torch.tensor(0.0, device=device)
                df_loss = torch.tensor(0.0, device=device)

                for v in range(self.V):
                    obs = mask[idx_t, v] == 1
                    if obs.sum() <= 1:
                        continue
                    xv = X_list[v][idx_t][obs]
                    zv = self.aes[v].encoder(xv)
                    rec_loss = rec_loss + F.mse_loss(self.aes[v].decoder(zv), xv)

                    cond = self.condition.train_condition(zv, K)
                    noise = torch.randn_like(zv)
                    t = torch.randint(0, T, (zv.shape[0],), device=device).long()
                    z_t = self.noise_scheduler.add_noise(zv, noise, t, device)
                    noise_pred = self.condition.inject(self.dfs[v], z_t, t, cond)
                    df_loss = df_loss + F.mse_loss(noise_pred, noise)

                sda_loss = self.condition.alignment_loss(
                    self, X_list, idx_t, mask, criterion_cluster, device)

                loss = rec_loss + lam1 * df_loss + lam2 * sda_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                loss_all += loss.item()
                loss_rec += float(rec_loss.item())
                loss_df += float(df_loss.item())
                loss_sda += float(sda_loss) if isinstance(sda_loss, float) else sda_loss.item()

            if epoch % config['print_num'] == 0:
                print("Epoch {:.0f}/{:.0f} ==> loss={:.4f} | rec={:.4f} diff={:.4f} sda={:.4f}".format(
                    epoch, config['training']['epoch'], loss_all, loss_rec, loss_df, loss_sda))
                scores = self.evaluation(config, mask, X_list, Y_list, device)
                if scores['accuracy'] >= Tmp_acc:
                    Tmp_acc, Tmp_nmi, Tmp_ari = scores['accuracy'], scores['NMI'], scores['ARI']
        return Tmp_acc, Tmp_nmi, Tmp_ari

    def evaluation(self, config, mask, X_list, Y_list, device):
        y = self.predict(config, mask, X_list, device)
        return evaluation(y_pred=y, y_true=Y_list[0])

    def predict(self, config, mask, X_list, device):
        """Label-free inference; external evaluators alone receive ground truth."""
        K = config['training']['K']
        S = config['diffusion']['ddim_steps']
        d = self._latent_dim
        C = config['training']['n_clusters']
        N = X_list[0].shape[0]

        self._set_train(False)
        with torch.no_grad():
            Z_full = []
            for v in range(self.V):
                Zv = torch.zeros(N, d, device=device)
                obs = mask[:, v] == 1
                if obs.sum() > 0:
                    Zv[obs] = self.aes[v].encoder(X_list[v][obs])
                Z_full.append(Zv)

            ddim_ts = self.noise_scheduler.get_ddim_timesteps(S)
            contextual = getattr(self.condition, 'requires_context', False)
            if contextual:
                observed_sources = torch.stack(Z_full, dim=1)

            self.condition.head_ref = self.head

            for v in range(self.V):
                miss = mask[:, v] == 0
                m = int(miss.sum().item())
                if m == 0:
                    continue
                miss_idx = torch.where(miss)[0]

                adj_list, src_ids = [], []
                sum_lat = torch.zeros(m, d, device=device)
                cnt = torch.zeros(m, 1, device=device)
                for u in range(self.V):
                    if u == v:
                        continue
                    avail = mask[miss_idx, u] == 1
                    if avail.sum() == 0:
                        continue
                    sel = torch.where(avail)[0]
                    lat_sub = self.aes[u].encoder(X_list[u][miss_idx[avail]])
                    aligned = torch.zeros(m, d, device=device)
                    aligned[avail] = lat_sub
                    A_sub = build_adaptive_graph(lat_sub, K)
                    A_aligned = torch.zeros(m, m, device=device)
                    A_aligned[sel.unsqueeze(1), sel.unsqueeze(0)] = A_sub
                    adj_list.append(A_aligned)
                    src_ids.append(u)
                    sum_lat += aligned
                    cnt[avail] += 1
                if len(adj_list) == 0:
                    continue

                Z_avg = sum_lat / cnt.clamp_min(1)
                if contextual:
                    self.condition.set_context(observed_sources[miss_idx], mask[miss_idx], v,
                                               K, self.noise_scheduler.num_timesteps, 'infer')
                G = self.condition.infer_condition(self.caf, adj_list, src_ids, Z_avg)
                z0 = self.condition.sample(self.dfs[v], self.noise_scheduler,
                                           Z_avg, G, ddim_ts, device)
                Z_full[v][miss_idx] = z0

            Q_sum = torch.zeros(N, C, device=device)
            for v in range(self.V):
                q, _ = self.head(Z_full[v])
                Q_sum += q
            y = (Q_sum / self.V).argmax(1).cpu().numpy()

        self._set_train(True)
        return y
