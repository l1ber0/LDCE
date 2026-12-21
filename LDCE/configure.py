def get_default_config(data_name):
    """SACDG default configs (V-view generic).

    Paper defaults: lambda1 = lambda2 = 1, K = 8, T = 200, lr = 1e-4,
    batch_size = 256, 200 epochs, linear beta schedule, DDIM (eta = 0).
    """
    if data_name in ['Synthetic3d']:
        return dict(
            Autoencoder=dict(
                archs=[[3, 1024, 1024, 1024, 128],
                       [3, 1024, 1024, 1024, 128],
                       [3, 1024, 1024, 1024, 128]],
                activations=['relu', 'relu', 'relu'],
                batchnorm=True,
            ),
            training=dict(
                seed=1,
                mask_seed=5,
                missing_rate=0.3,
                batch_size=256,
                epoch=200,
                lr=1.0e-4,
                lambda1=1.0,
                lambda2=1.0,
                K=8,
                n_clusters=3,
            ),
            diffusion=dict(
                emb_size=128,
                time_type="sinusoidal",
                n_heads=4,
                ddim_steps=20,
            ),
            noise_scheduler=dict(
                num_timesteps=200,
                beta_schedule="linear",
            ),
        )

    elif data_name in ['CUB']:
        return dict(
            Autoencoder=dict(
                archs=[[1024, 512, 1024, 1024, 128],
                       [300, 512, 1024, 1024, 128]],
                activations=['sigmoid', 'relu'],
                batchnorm=True,
            ),
            training=dict(
                seed=8,
                mask_seed=5,
                missing_rate=0.5,
                batch_size=256,
                epoch=200,
                lr=1.0e-4,
                lambda1=1.0,
                lambda2=1.0,
                K=8,
                n_clusters=10,
            ),
            diffusion=dict(
                emb_size=128,
                time_type="sinusoidal",
                n_heads=4,
                ddim_steps=20,
            ),
            noise_scheduler=dict(
                num_timesteps=100,
                beta_schedule="linear",
            ),
        )

    elif data_name in ['MNIST-USPS']:
        return dict(
            Autoencoder=dict(
                archs=[[784, 512, 1024, 1024, 128],
                       [256, 512, 1024, 1024, 128]],
                activations=['relu', 'relu'],
                batchnorm=True,
            ),
            training=dict(seed=1, mask_seed=1, missing_rate=0.5, batch_size=256,
                          epoch=100, lr=1.0e-4, lambda1=1.0, lambda2=1.0, K=8, n_clusters=10),
            diffusion=dict(emb_size=128, time_type="sinusoidal", n_heads=4, ddim_steps=20),
            noise_scheduler=dict(num_timesteps=200, beta_schedule="linear"),
        )

    elif data_name in ['LandUse-21']:
        return dict(
            Autoencoder=dict(
                archs=[[20, 512, 1024, 1024, 128],
                       [59, 512, 1024, 1024, 128],
                       [40, 512, 1024, 1024, 128]],
                activations=['relu', 'relu', 'relu'],
                batchnorm=True,
            ),
            training=dict(seed=1, mask_seed=1, missing_rate=0.5, batch_size=256,
                          epoch=100, lr=1.0e-4, lambda1=1.0, lambda2=1.0, K=8, n_clusters=21),
            diffusion=dict(emb_size=128, time_type="sinusoidal", n_heads=4, ddim_steps=20),
            noise_scheduler=dict(num_timesteps=200, beta_schedule="linear"),
        )

    elif data_name in ['Reuters']:
        return dict(
            Autoencoder=dict(
                archs=[[21531, 512, 1024, 1024, 128],
                       [24892, 512, 1024, 1024, 128],
                       [34251, 512, 1024, 1024, 128],
                       [15506, 512, 1024, 1024, 128],
                       [11547, 512, 1024, 1024, 128]],
                activations=['relu', 'relu', 'relu', 'relu', 'relu'],
                batchnorm=True,
            ),
            training=dict(
                seed=1,
                mask_seed=5,
                missing_rate=0.5,
                batch_size=256,
                epoch=100,
                lr=1.0e-4,
                lambda1=1.0,
                lambda2=1.0,
                K=8,
                n_clusters=6,
            ),
            diffusion=dict(
                emb_size=128,
                time_type="sinusoidal",
                n_heads=4,
                ddim_steps=20,
            ),
            noise_scheduler=dict(
                num_timesteps=100,
                beta_schedule="linear",
            ),
        )

    else:
        raise Exception('Undefined data_name')
