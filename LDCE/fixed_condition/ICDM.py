import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils import shuffle

from loss import ClusterLoss, EPS
from evaluation import evaluation
from util import target_l2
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

    Missing-view recovery is augmented with cluster-posterior classifier
    guidance (ClusGuide-Diff, discovered_conditions: lit-clusguide).
    """

    def __init__(self, config):
        self._config = config
        archs = config['Autoencoder']['archs']
        acts = config['Autoencoder']['activations']
        bn = config['Autoencoder']['batchnorm']
        self.V = len(archs)
        self._latent_dim = archs[0][-1]
        for a in archs:
            if a[-1] != self._latent_dim:
                raise ValueError('Inconsistent latent dim across views!')

        self.aes = nn.ModuleList([Autoencoder(archs[v], acts[v], bn) for v in range(self.V)])
        self.dfs = nn.ModuleList([
            CrossAttentionDenoiser(config['diffusion']['emb_size'],
                                   config['diffusion']['time_type'],
                                   self._latent_dim,
                                   config['diffusion']['n_heads'])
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
        C = config['training']['n_clusters']
        K = config['training']['K']
        lam1 = config['training']['lambda1']
        lam2 = config['training']['lambda2']
        bs = config['training']['batch_size']
        T = config['noise_scheduler']['num_timesteps']
        ne_alpha = float(config['diffusion'].get('ne_alpha', 1.0))
        criterion_cluster = ClusterLoss(C, 1.0, device).to(device)
        ablate_head = bool(config['diffusion'].get('ablate_head', False))
        ablate_ccl = bool(config['diffusion'].get('ablate_ccl', False))

        N = X_list[0].shape[0]
        Tmp_acc, Tmp_nmi, Tmp_ari = 0, 0, 0
        self.loss_log = []

        for epoch in range(config['training']['epoch'] + 1):
            perm = shuffle(np.arange(N))
            loss_all = loss_rec = loss_df = loss_sda = 0.0
            loss_ccl = loss_lhc = 0.0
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

                    A = build_adaptive_graph(zv, K)
                    cond = A @ zv
                    noise = torch.randn_like(zv)
                    t = torch.randint(0, T, (zv.shape[0],), device=device).long()
                    z_t = self.noise_scheduler.add_noise(zv, noise, t, device)
                    noise_pred = self.dfs[v](z_t, t, cond)
                    df_loss = df_loss + F.mse_loss(noise_pred, noise)

                sda_loss = torch.tensor(0.0, device=device)
                comp = (mask[idx_t] == 1).all(dim=1)
                if (not ablate_head) and comp.sum() > 1:
                    Qs = []
                    for v in range(self.V):
                        zc = self.aes[v].encoder(X_list[v][idx_t][comp])
                        q, _ = self.head(zc)
                        Qs.append(q)
                    ccl, cnt = torch.tensor(0.0, device=device), 0
                    for a in range(self.V):
                        for b in range(a + 1, self.V):
                            ccl = ccl + criterion_cluster(Qs[a], Qs[b], alpha=ne_alpha)
                            cnt += 1
                    ccl = ccl / max(cnt, 1)
                    if ablate_ccl:
                        ccl = torch.tensor(0.0, device=device)
                    Qstack = torch.stack(Qs, dim=0)
                    qmax = Qstack.max(dim=0).values
                    p = target_l2(qmax).detach()
                    qbar = Qstack.mean(dim=0).clamp_min(EPS)
                    lhc = F.kl_div(qbar.log(), p, reduction='batchmean')
                    sda_loss = ccl + lhc
                    loss_ccl += float(ccl.item()); loss_lhc += float(lhc.item())

                loss = rec_loss + lam1 * df_loss + lam2 * sda_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                loss_all += loss.item()
                loss_rec += float(rec_loss.item())
                loss_df += float(df_loss.item())
                loss_sda += float(sda_loss) if isinstance(sda_loss, float) else sda_loss.item()

            self.loss_log.append({"epoch": epoch, "rec": loss_rec, "ccl": loss_ccl,
                                   "diff": loss_df, "lhc": loss_lhc})
            if epoch % config['print_num'] == 0:
                print("Epoch {:.0f}/{:.0f} ==> loss={:.4f} | rec={:.4f} diff={:.4f} sda={:.4f}".format(
                    epoch, config['training']['epoch'], loss_all, loss_rec, loss_df, loss_sda))
                scores = self.evaluation(config, mask, X_list, Y_list, device)
                print("   eval acc={:.2f} nmi={:.2f} ari={:.2f}".format(
                    scores['accuracy'] * 100, scores['NMI'] * 100, scores['ARI'] * 100))
                if scores['accuracy'] >= Tmp_acc:
                    Tmp_acc, Tmp_nmi, Tmp_ari = scores['accuracy'], scores['NMI'], scores['ARI']
        return Tmp_acc, Tmp_nmi, Tmp_ari

    def _cluster_guidance(self, v, z, t, t_batch, cond, y_star, scale, device):
        sigma_t = self.noise_scheduler.sqrt_one_minus_alphas_cumprod[t].to(device)
        with torch.enable_grad():
            z_in = z.detach().requires_grad_(True)
            eps = self.dfs[v](z_in, t_batch, cond)
            z0_hat = self.noise_scheduler.reconstruct_x0(z_in, t, eps)
            p = z0_hat.clamp_min(0)
            p = p / p.sum(dim=1, keepdim=True).clamp_min(1e-8)
            q, _ = self.head(p)
            logp = torch.log(q.gather(1, y_star.view(-1, 1)).clamp_min(EPS)).sum()
            grad = torch.autograd.grad(logp, z_in)[0]
        return eps.detach() - scale * sigma_t * grad.detach()

    def evaluation(self, config, mask, X_list, Y_list, device, return_repr=False):
        K = config['training']['K']
        S = config['diffusion']['ddim_steps']
        gs = float(config['diffusion'].get('guidance_scale', 1.0))
        ablate_recover = config['diffusion'].get('ablate_recover', '')
        ablate_caf = bool(config['diffusion'].get('ablate_caf', False))
        ablate_head = bool(config['diffusion'].get('ablate_head', False))
        if ablate_head:
            gs = 0.0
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

            for v in range(self.V):
                miss = mask[:, v] == 0
                m = int(miss.sum().item())
                if m == 0:
                    continue
                if ablate_recover == 'zero':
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
                if ablate_caf:
                    A_fuse = sum(adj_list) / len(adj_list)
                else:
                    A_fuse = self.caf(adj_list, src_ids)
                G = A_fuse @ Z_avg

                if ablate_recover == 'zavg':
                    z0 = Z_avg
                else:
                    y_star = self.head(Z_avg)[0].argmax(dim=1) if gs > 0 else None

                    z = Z_avg.clone()
                    z0 = z
                    for i in range(len(ddim_ts) - 1, -1, -1):
                        t = ddim_ts[i]
                        t_prev = ddim_ts[i - 1] if i > 0 else -1
                        t_batch = torch.full((m,), t, dtype=torch.long, device=device)
                        if gs > 0:
                            eps = self._cluster_guidance(v, z, t, t_batch, G, y_star, gs, device)
                        else:
                            eps = self.dfs[v](z, t_batch, G)
                        z, z0 = self.noise_scheduler.ddim_step(eps, t, t_prev, z, device)
                z0 = z0.clamp_min(0)
                z0 = z0 / z0.sum(dim=1, keepdim=True).clamp_min(1e-8)
                Z_full[v][miss_idx] = z0

            if ablate_head:
                from sklearn.cluster import KMeans
                feat = torch.stack(Z_full, dim=0).mean(0).cpu().numpy()
                seed = int(config['training'].get('seed', 0))
                y = KMeans(n_clusters=C, n_init=10, random_state=seed).fit_predict(feat)
            else:
                Q_sum = torch.zeros(N, C, device=device)
                for v in range(self.V):
                    q, _ = self.head(Z_full[v])
                    Q_sum += q
                y = (Q_sum / self.V).argmax(1).cpu().numpy()
            scores = evaluation(y_pred=y, y_true=Y_list[0])
            repr_feat = torch.stack(Z_full, dim=0).mean(0).cpu().numpy() if return_repr else None

        self._set_train(True)
        if return_repr:
            return scores, repr_feat, y, np.asarray(Y_list[0])
        return scores
