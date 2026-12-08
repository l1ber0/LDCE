import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embedding e(t), device-agnostic."""
    def __init__(self, size: int, scale: float = 1.0):
        super().__init__()
        self.size = size
        self.scale = scale

    def forward(self, x: torch.Tensor):
        device = x.device
        x = x.float() * self.scale
        half_size = self.size // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_size - 1)
        emb = torch.exp(-emb * torch.arange(half_size, device=device).float())
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
        return emb

    def __len__(self):
        return self.size


class PositionalEmbedding(nn.Module):
    def __init__(self, size: int, type: str, **kwargs):
        super().__init__()
        if type == "sinusoidal":
            self.layer = SinusoidalEmbedding(size, **kwargs)
        else:
            raise ValueError(f"Unknown positional embedding type: {type}")

    def forward(self, x: torch.Tensor):
        return self.layer(x)


def build_adaptive_graph(Z, K, eps=1e-8):
    """Build an adaptive, self-tuning, KNN-sparsified, row-normalized
    adjacency matrix A over latent representations Z (Eq.3-4).

    s_ij = exp(-||z_i - z_j||^2 / (sigma_i * sigma_j)) with a per-sample
    bandwidth sigma_i set to the distance to the K-th nearest neighbor so
    that the kernel adapts to the local density. Only the top-K neighbors
    of each node are kept and their weights are row-normalized.

    Args:
        Z: [n, d] latent representations.
        K: number of neighbors.
    Returns:
        A: [n, n] sparse-but-dense adjacency (row-stochastic).
    """
    n = Z.shape[0]
    if n == 1:
        return torch.ones(1, 1, device=Z.device)
    k = min(K, n - 1)

    dist2 = torch.cdist(Z, Z, p=2) ** 2

    knn_d2, _ = torch.topk(dist2, k + 1, dim=1, largest=False)
    sigma = torch.sqrt(knn_d2[:, -1].clamp_min(eps))
    sigma = sigma.clamp_min(eps)
    denom = sigma.unsqueeze(1) * sigma.unsqueeze(0)

    S = torch.exp(-dist2 / denom)

    eye = torch.eye(n, device=S.device, dtype=S.dtype)
    S = S * (1.0 - eye)
    topv, topi = torch.topk(S, k, dim=1, largest=True)
    A = torch.zeros_like(S)
    A.scatter_(1, topi, topv)
    A = A / (A.sum(dim=1, keepdim=True) + eps)
    return A


class NoiseScheduler():
    def __init__(self,
                 num_timesteps=1000,
                 beta_start=0.0001,
                 beta_end=0.02,
                 beta_schedule="linear"):

        self.num_timesteps = num_timesteps
        if beta_schedule == "linear":
            self.betas = torch.linspace(
                beta_start, beta_end, num_timesteps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.)

        self.sqrt_alphas_cumprod = self.alphas_cumprod ** 0.5
        self.sqrt_one_minus_alphas_cumprod = (1 - self.alphas_cumprod) ** 0.5

        self.sqrt_inv_alphas_cumprod = torch.sqrt(1 / self.alphas_cumprod)
        self.sqrt_inv_alphas_cumprod_minus_one = torch.sqrt(1 / self.alphas_cumprod - 1)
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1. - self.alphas_cumprod)

    def to(self, device):
        """Move all precomputed coefficient buffers to the given device so that
        CUDA timestep indices can index them directly."""
        for k, val in vars(self).items():
            if torch.is_tensor(val):
                setattr(self, k, val.to(device))
        return self

    def add_noise(self, x_start, x_noise, timesteps, device):
        s1 = self.sqrt_alphas_cumprod[timesteps].to(device).view(-1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[timesteps].to(device).view(-1, 1)
        return s1 * x_start + s2 * x_noise

    def reconstruct_x0(self, x_t, t, noise):
        s1 = self.sqrt_inv_alphas_cumprod[t].to(x_t.device).reshape(-1, 1)
        s2 = self.sqrt_inv_alphas_cumprod_minus_one[t].to(x_t.device).reshape(-1, 1)
        return s1 * x_t - s2 * noise

    def q_posterior(self, x_0, x_t, t):
        s1 = self.posterior_mean_coef1[t].to(x_0.device).reshape(-1, 1)
        s2 = self.posterior_mean_coef2[t].to(x_t.device).reshape(-1, 1)
        return s1 * x_0 + s2 * x_t

    def get_variance(self, t):
        if t == 0:
            return 0
        variance = self.betas[t] * (1. - self.alphas_cumprod_prev[t]) / (1. - self.alphas_cumprod[t])
        return variance.clip(1e-20)

    def step(self, model_output, timestep, sample):
        t = timestep
        pred_original_sample = self.reconstruct_x0(sample, t, model_output)
        pred_prev_sample = self.q_posterior(pred_original_sample, sample, t)
        variance = 0
        if t > 0:
            noise = torch.randn_like(model_output)
            variance = (self.get_variance(t) ** 0.5) * noise
        return pred_prev_sample + variance

    def ddim_step(self, model_output, t, t_prev, sample, device):
        a_t = self.alphas_cumprod[t].to(device)
        a_prev = self.alphas_cumprod[t_prev].to(device) if t_prev >= 0 \
            else torch.tensor(1.0, device=device)
        z0 = (sample - torch.sqrt(1 - a_t) * model_output) / torch.sqrt(a_t)
        z_prev = torch.sqrt(a_prev) * z0 + torch.sqrt(1 - a_prev) * model_output
        return z_prev, z0

    def get_ddim_timesteps(self, num_ddim_steps):
        num_ddim_steps = min(num_ddim_steps, self.num_timesteps)
        steps = torch.linspace(0, self.num_timesteps - 1, num_ddim_steps)
        return steps.round().long().tolist()

    def __len__(self):
        return self.num_timesteps


class Autoencoder(nn.Module):
    """AutoEncoder that projects features to a latent space (simplex via softmax)."""
    def __init__(self, encoder_dim, activation='relu', batchnorm=True):
        super(Autoencoder, self).__init__()
        self._dim = len(encoder_dim) - 1
        self._activation = activation
        self._batchnorm = batchnorm

        encoder_layers = []
        for i in range(self._dim):
            encoder_layers.append(nn.Linear(encoder_dim[i], encoder_dim[i + 1]))
            if i < self._dim - 1:
                if self._batchnorm:
                    encoder_layers.append(nn.BatchNorm1d(encoder_dim[i + 1]))
                if self._activation == 'sigmoid':
                    encoder_layers.append(nn.Sigmoid())
                elif self._activation == 'leakyrelu':
                    encoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
                elif self._activation == 'tanh':
                    encoder_layers.append(nn.Tanh())
                elif self._activation == 'relu':
                    encoder_layers.append(nn.ReLU())
                else:
                    raise ValueError('Unknown activation type %s' % self._activation)
        encoder_layers.append(nn.Softmax(dim=1))
        self._encoder = nn.Sequential(*encoder_layers)

        decoder_dim = [i for i in reversed(encoder_dim)]
        decoder_layers = []
        for i in range(self._dim):
            decoder_layers.append(nn.Linear(decoder_dim[i], decoder_dim[i + 1]))
            if self._batchnorm:
                decoder_layers.append(nn.BatchNorm1d(decoder_dim[i + 1]))
            if self._activation == 'sigmoid':
                decoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                decoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
            elif self._activation == 'tanh':
                decoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                decoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        self._decoder = nn.Sequential(*decoder_layers)

    def encoder(self, x):
        return self._encoder(x)

    def decoder(self, latent):
        return self._decoder(latent)

    def forward(self, x):
        latent = self.encoder(x)
        x_hat = self.decoder(latent)
        return x_hat, latent


class ClusterProject(nn.Module):
    def __init__(self, latent_dim, n_clusters):
        super(ClusterProject, self).__init__()
        self._latent_dim = latent_dim
        self._n_clusters = n_clusters
        self.cluster_projector = nn.Sequential(
            nn.Linear(self._latent_dim, self._latent_dim),
            nn.BatchNorm1d(self._latent_dim),
            nn.ReLU(),
        )
        self.cluster = nn.Sequential(
            nn.Linear(self._latent_dim, self._n_clusters),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        z = self.cluster_projector(x)
        y = self.cluster(z)
        return y, z


class CrossAttentionDenoiser(nn.Module):
    """Structure-aware conditional noise predictor.

    The noisy latent (with time embedding added) acts as the Query, while the
    structure-aware conditional feature c = A Z acts as Key/Value. Attention is
    computed over the set of samples (permutation-invariant, no positional
    encoding), injecting neighborhood structure into the denoising process.
    """
    def __init__(self, emb_size=128, time_type="sinusoidal", out_size=128, n_heads=4,
                 injection="cross_attention"):
        super().__init__()
        d = emb_size
        assert d % n_heads == 0, "latent dim must be divisible by n_heads"
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.injection = injection

        self.time_mlp = PositionalEmbedding(d, time_type)

        self.WQ = nn.Linear(d, d)
        self.WK = nn.Linear(d, d)
        self.WV = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

        layers = [
            nn.Linear(d, 2000), nn.ReLU(),
            nn.Linear(2000, 500), nn.ReLU(),
            nn.Linear(500, 500), nn.ReLU(),
            nn.Linear(500, 2000), nn.ReLU(),
            nn.Linear(2000, out_size),
        ]
        self.ffn = nn.Sequential(*layers)

    def forward(self, z_t, t, cond):
        """z_t: [n, d] noisy latent; t: [n] timesteps; cond: [n, d] = A Z."""
        t_emb = self.time_mlp(t)
        zq = z_t + t_emb

        n = zq.shape[0]
        mode = getattr(self, "injection", "cross_attention")
        if mode == "cross_attention":
            Q = self.WQ(zq).view(n, self.n_heads, self.dh).transpose(0, 1)
            K = self.WK(cond).view(n, self.n_heads, self.dh).transpose(0, 1)
            V = self.WV(cond).view(n, self.n_heads, self.dh).transpose(0, 1)
            attn = torch.softmax((Q @ K.transpose(-1, -2)) / (self.dh ** 0.5), dim=-1)
            O = attn @ V
            O = O.transpose(0, 1).contiguous().view(n, self.d)
            o = self.norm(zq + self.out_proj(O))
        elif mode == "add":
            o = self.norm(zq + self.out_proj(cond))
        elif mode == "gate":
            g = torch.sigmoid(self.WK(cond))
            o = self.norm(zq * g)
        elif mode == "none":
            o = self.norm(zq)
        else:
            raise ValueError(f"Unknown injection mode: {mode}")

        eps = self.ffn(o)
        return eps


Unet = CrossAttentionDenoiser


class CrossViewAdjacencyFusion(nn.Module):
    """Fuse adjacency graphs aligned from available source views via learnable,
    softmax-normalized fusion coefficients."""
    def __init__(self, num_views):
        super().__init__()
        self.pi = nn.Parameter(torch.zeros(num_views))

    def forward(self, adj_list, source_ids):
        """adj_list: list of aligned [m, m] adjacency tensors from source views.
        source_ids: the global view id of each entry, used to pick its pi.
        Returns the fused adjacency A_fuse = sum_u alpha_u A_u."""
        logits = torch.stack([self.pi[u] for u in source_ids])
        alpha = torch.softmax(logits, dim=0)
        A_fuse = sum(a * adj for a, adj in zip(alpha, adj_list))
        return A_fuse
