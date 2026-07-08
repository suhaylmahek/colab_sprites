"""
diffusion_utils.py
==================
Self-contained utilities for training and sampling a tiny DDPM on the
16x16 sprites dataset, designed to run on Google Colab (GPU) or locally.

Contents
--------
- DEFAULT_CONFIG     : model / diffusion / train hyper-parameters (16x16 sprites)
- get_device()       : pick cuda / mps / cpu
- Unet               : the noise-prediction network (faithful port of the
                       DDPM-Pytorch unet_base.Unet)
- LinearNoiseScheduler : forward noising + reverse sampling step
- SpritesDataset     : loads the .npy sprites, optionally filtered to one class
- EMA                : exponential moving average of weights (cleaner samples)
- show_grid / to_numpy_img : matplotlib plotting helpers
- save_checkpoint / load_model : checkpoint helpers

This is the single source of truth — the notebooks import from here so the
training and sampling architectures are guaranteed identical.
"""

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Config (16x16 sprites). Edit train_params for your run.
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    'diffusion_params': {
        'num_timesteps': 1000,
        'beta_start': 0.0001,
        'beta_end': 0.02,
    },
    'model_params': {
        'im_channels': 3,
        'im_size': 16,
        'down_channels': [32, 64, 128, 256],
        'mid_channels': [256, 256, 128],
        'down_sample': [True, True, False],   # 16 -> 8 -> 4
        'time_emb_dim': 128,
        'num_down_layers': 2,
        'num_mid_layers': 2,
        'num_up_layers': 2,
        'num_heads': 4,
    },
    'train_params': {
        'task_name': 'sprites_hero',
        'batch_size': 64,
        'num_epochs': 60,
        'num_samples': 64,
        'num_grid_rows': 8,
        'lr': 0.0002,
        'ckpt_name': 'ddpm_ckpt.pth',
        'ema_ckpt_name': 'ddpm_ema.pth',
    },
}

# Class order in sprite_labels_nc_1788_16x16.npy (one-hot over these 5).
SPRITE_CLASSES = ['hero', 'non-hero', 'food', 'spell', 'side-facing']


def get_device():
    """Pick the best available backend: CUDA (Colab GPU) > MPS (Mac) > CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ===========================================================================
# Noise scheduler  (faithful port of scheduler/linear_noise_scheduler.py)
# ===========================================================================
class LinearNoiseScheduler:
    """Linear-beta noise scheduler used in DDPM."""

    def __init__(self, num_timesteps, beta_start, beta_end):
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1. - self.betas
        self.alpha_cum_prod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1 - self.alpha_cum_prod)

    def add_noise(self, original, noise, t):
        """Forward process: add `t` steps of noise to `original` in closed form."""
        original_shape = original.shape
        batch_size = original_shape[0]

        sqrt_alpha_cum_prod = self.sqrt_alpha_cum_prod.to(original.device)[t].reshape(batch_size)
        sqrt_one_minus_alpha_cum_prod = self.sqrt_one_minus_alpha_cum_prod.to(original.device)[t].reshape(batch_size)

        for _ in range(len(original_shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
        for _ in range(len(original_shape) - 1):
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(-1)

        return (sqrt_alpha_cum_prod.to(original.device) * original
                + sqrt_one_minus_alpha_cum_prod.to(original.device) * noise)

    def sample_prev_timestep(self, xt, noise_pred, t):
        """Reverse step: given x_t and predicted noise, return (x_{t-1}, x0_pred)."""
        x0 = ((xt - (self.sqrt_one_minus_alpha_cum_prod.to(xt.device)[t] * noise_pred)) /
              torch.sqrt(self.alpha_cum_prod.to(xt.device)[t]))
        x0 = torch.clamp(x0, -1., 1.)

        mean = xt - ((self.betas.to(xt.device)[t]) * noise_pred) / (self.sqrt_one_minus_alpha_cum_prod.to(xt.device)[t])
        mean = mean / torch.sqrt(self.alphas.to(xt.device)[t])

        if t == 0:
            return mean, x0
        variance = (1 - self.alpha_cum_prod.to(xt.device)[t - 1]) / (1.0 - self.alpha_cum_prod.to(xt.device)[t])
        variance = variance * self.betas.to(xt.device)[t]
        sigma = variance ** 0.5
        z = torch.randn(xt.shape).to(xt.device)
        return mean + sigma * z, x0


# ===========================================================================
# U-Net  (faithful port of models/unet_base.py)
# ===========================================================================
def get_time_embedding(time_steps, temb_dim):
    """Sinusoidal timestep embedding -> (B, temb_dim)."""
    assert temb_dim % 2 == 0, "time embedding dimension must be divisible by 2"
    factor = 10000 ** ((torch.arange(
        start=0, end=temb_dim // 2, dtype=torch.float32, device=time_steps.device) / (temb_dim // 2)))
    t_emb = time_steps[:, None].repeat(1, temb_dim // 2) / factor
    t_emb = torch.cat([torch.sin(t_emb), torch.cos(t_emb)], dim=-1)
    return t_emb


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t_emb_dim,
                 down_sample=True, num_heads=4, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.down_sample = down_sample
        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, 1, 1),
            ) for i in range(num_layers)])
        self.t_emb_layers = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_channels))
            for _ in range(num_layers)])
        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            ) for _ in range(num_layers)])
        self.attention_norms = nn.ModuleList(
            [nn.GroupNorm(8, out_channels) for _ in range(num_layers)])
        self.attentions = nn.ModuleList(
            [nn.MultiheadAttention(out_channels, num_heads, batch_first=True) for _ in range(num_layers)])
        self.residual_input_conv = nn.ModuleList(
            [nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 1) for i in range(num_layers)])
        self.down_sample_conv = nn.Conv2d(out_channels, out_channels, 4, 2, 1) \
            if self.down_sample else nn.Identity()

    def forward(self, x, t_emb):
        out = x
        for i in range(self.num_layers):
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = out + self.t_emb_layers[i](t_emb)[:, :, None, None]
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            batch_size, channels, h, w = out.shape
            in_attn = out.reshape(batch_size, channels, h * w)
            in_attn = self.attention_norms[i](in_attn)
            in_attn = in_attn.transpose(1, 2)
            out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
            out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
            out = out + out_attn
        out = self.down_sample_conv(out)
        return out


class MidBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t_emb_dim, num_heads=4, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, 1, 1),
            ) for i in range(num_layers + 1)])
        self.t_emb_layers = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_channels))
            for _ in range(num_layers + 1)])
        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            ) for _ in range(num_layers + 1)])
        self.attention_norms = nn.ModuleList(
            [nn.GroupNorm(8, out_channels) for _ in range(num_layers)])
        self.attentions = nn.ModuleList(
            [nn.MultiheadAttention(out_channels, num_heads, batch_first=True) for _ in range(num_layers)])
        self.residual_input_conv = nn.ModuleList(
            [nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 1) for i in range(num_layers + 1)])

    def forward(self, x, t_emb):
        out = x
        resnet_input = out
        out = self.resnet_conv_first[0](out)
        out = out + self.t_emb_layers[0](t_emb)[:, :, None, None]
        out = self.resnet_conv_second[0](out)
        out = out + self.residual_input_conv[0](resnet_input)

        for i in range(self.num_layers):
            batch_size, channels, h, w = out.shape
            in_attn = out.reshape(batch_size, channels, h * w)
            in_attn = self.attention_norms[i](in_attn)
            in_attn = in_attn.transpose(1, 2)
            out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
            out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
            out = out + out_attn

            resnet_input = out
            out = self.resnet_conv_first[i + 1](out)
            out = out + self.t_emb_layers[i + 1](t_emb)[:, :, None, None]
            out = self.resnet_conv_second[i + 1](out)
            out = out + self.residual_input_conv[i + 1](resnet_input)
        return out


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t_emb_dim, up_sample=True, num_heads=4, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.up_sample = up_sample
        self.resnet_conv_first = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, in_channels if i == 0 else out_channels),
                nn.SiLU(),
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, 1, 1),
            ) for i in range(num_layers)])
        self.t_emb_layers = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_channels))
            for _ in range(num_layers)])
        self.resnet_conv_second = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, out_channels),
                nn.SiLU(),
                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            ) for _ in range(num_layers)])
        self.attention_norms = nn.ModuleList(
            [nn.GroupNorm(8, out_channels) for _ in range(num_layers)])
        self.attentions = nn.ModuleList(
            [nn.MultiheadAttention(out_channels, num_heads, batch_first=True) for _ in range(num_layers)])
        self.residual_input_conv = nn.ModuleList(
            [nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 1) for i in range(num_layers)])
        self.up_sample_conv = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, 4, 2, 1) \
            if self.up_sample else nn.Identity()

    def forward(self, x, out_down, t_emb):
        x = self.up_sample_conv(x)
        x = torch.cat([x, out_down], dim=1)
        out = x
        for i in range(self.num_layers):
            resnet_input = out
            out = self.resnet_conv_first[i](out)
            out = out + self.t_emb_layers[i](t_emb)[:, :, None, None]
            out = self.resnet_conv_second[i](out)
            out = out + self.residual_input_conv[i](resnet_input)

            batch_size, channels, h, w = out.shape
            in_attn = out.reshape(batch_size, channels, h * w)
            in_attn = self.attention_norms[i](in_attn)
            in_attn = in_attn.transpose(1, 2)
            out_attn, _ = self.attentions[i](in_attn, in_attn, in_attn)
            out_attn = out_attn.transpose(1, 2).reshape(batch_size, channels, h, w)
            out = out + out_attn
        return out


class Unet(nn.Module):
    """U-Net: down blocks -> mid blocks -> up blocks. Predicts the noise."""

    def __init__(self, model_config):
        super().__init__()
        im_channels = model_config['im_channels']
        self.down_channels = model_config['down_channels']
        self.mid_channels = model_config['mid_channels']
        self.t_emb_dim = model_config['time_emb_dim']
        self.down_sample = model_config['down_sample']
        self.num_down_layers = model_config['num_down_layers']
        self.num_mid_layers = model_config['num_mid_layers']
        self.num_up_layers = model_config['num_up_layers']

        assert self.mid_channels[0] == self.down_channels[-1]
        assert self.mid_channels[-1] == self.down_channels[-2]
        assert len(self.down_sample) == len(self.down_channels) - 1

        self.t_proj = nn.Sequential(
            nn.Linear(self.t_emb_dim, self.t_emb_dim),
            nn.SiLU(),
            nn.Linear(self.t_emb_dim, self.t_emb_dim))

        self.up_sample = list(reversed(self.down_sample))
        self.conv_in = nn.Conv2d(im_channels, self.down_channels[0], kernel_size=3, padding=(1, 1))

        self.downs = nn.ModuleList([])
        for i in range(len(self.down_channels) - 1):
            self.downs.append(DownBlock(self.down_channels[i], self.down_channels[i + 1], self.t_emb_dim,
                                        down_sample=self.down_sample[i], num_layers=self.num_down_layers))

        self.mids = nn.ModuleList([])
        for i in range(len(self.mid_channels) - 1):
            self.mids.append(MidBlock(self.mid_channels[i], self.mid_channels[i + 1], self.t_emb_dim,
                                      num_layers=self.num_mid_layers))

        self.ups = nn.ModuleList([])
        for i in reversed(range(len(self.down_channels) - 1)):
            self.ups.append(UpBlock(self.down_channels[i] * 2, self.down_channels[i - 1] if i != 0 else 16,
                                    self.t_emb_dim, up_sample=self.down_sample[i], num_layers=self.num_up_layers))

        self.norm_out = nn.GroupNorm(8, 16)
        self.conv_out = nn.Conv2d(16, im_channels, kernel_size=3, padding=1)

    def forward(self, x, t):
        out = self.conv_in(x)
        t_emb = get_time_embedding(torch.as_tensor(t).long(), self.t_emb_dim)
        t_emb = self.t_proj(t_emb)

        down_outs = []
        for down in self.downs:
            down_outs.append(out)
            out = down(out, t_emb)
        for mid in self.mids:
            out = mid(out, t_emb)
        for up in self.ups:
            down_out = down_outs.pop()
            out = up(out, down_out, t_emb)
        out = self.norm_out(out)
        out = nn.SiLU()(out)
        out = self.conv_out(out)
        return out


# ===========================================================================
# Dataset: 16x16 sprites from .npy, optionally filtered to one class
# ===========================================================================
class SpritesDataset(torch.utils.data.Dataset):
    """
    images_path : .npy of shape (N, 16, 16, 3) uint8, values 0-255
    labels_path : .npy of shape (N, 5) one-hot over SPRITE_CLASSES (optional)
    only_class  : class name ('hero', ...) or index to filter to. Requires labels_path.
    im_aug      : random horizontal flip (cheap augmentation for small sets)
    """

    def __init__(self, images_path, labels_path=None, only_class=None, im_aug=False):
        self.im_aug = im_aug
        ims = np.load(images_path)
        assert ims.ndim == 4 and ims.shape[-1] == 3, \
            "expected (N, H, W, 3) image array, got {}".format(ims.shape)

        if only_class is not None:
            assert labels_path is not None, "only_class requires labels_path"
            labels = np.load(labels_path)
            idx = SPRITE_CLASSES.index(only_class) if isinstance(only_class, str) else int(only_class)
            mask = labels[:, idx] == 1
            ims = ims[mask]
            print("Filtered to class {!r}: {} images".format(only_class, len(ims)))

        self.images = np.ascontiguousarray(ims)
        print("Loaded {} sprite images of size {}x{}".format(
            len(self.images), self.images.shape[1], self.images.shape[2]))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        im = self.images[index]                                    # (H,W,3) uint8
        im_tensor = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        if self.im_aug and torch.rand(1).item() < 0.5:
            im_tensor = torch.flip(im_tensor, dims=[2])            # horizontal flip
        return 2 * im_tensor - 1                                   # -> [-1, 1]


# ===========================================================================
# EMA: exponential moving average of weights -> noticeably cleaner samples
# ===========================================================================
class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self):
        return self.shadow


# ===========================================================================
# Plotting / checkpoint helpers
# ===========================================================================
def to_numpy_img(x):
    """Tensor in [-1,1], (C,H,W) or (B,C,H,W) -> numpy HWC / BHWC in [0,1]."""
    x = x.detach().cpu().float()
    x = (x.clamp(-1, 1) + 1) / 2
    if x.dim() == 4:
        return x.permute(0, 2, 3, 1).numpy()
    return x.permute(1, 2, 0).numpy()


def show_grid(batch, nrow=8, title=None, figsize=(8, 8), scale=1.0):
    """Show a batch of images (tensor in [-1,1] or numpy BHWC in [0,1]) as a grid."""
    import matplotlib.pyplot as plt
    imgs = to_numpy_img(batch) if torch.is_tensor(batch) else np.asarray(batch)
    b = imgs.shape[0]
    ncol = min(nrow, b)
    nrows = int(np.ceil(b / ncol))
    fig, axes = plt.subplots(nrows, ncol, figsize=(figsize[0] * scale, figsize[1] * scale * nrows / ncol))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        ax.axis('off')
        if i < b:
            ax.imshow(np.clip(imgs[i], 0, 1), interpolation='nearest')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def sample(model, scheduler, n_samples=64, im_channels=3, im_size=16,
           device=None, capture_every=None, seed=None):
    """
    Generate samples by running the full reverse diffusion process from pure noise.

    Returns the final batch (B,C,H,W) in [-1,1] on CPU.
    If capture_every is set, also returns a list of intermediate x_t snapshots
    (every `capture_every` steps, plus the final one) for the "watch it emerge" strip.
    """
    device = device or get_device()
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()
    xt = torch.randn(n_samples, im_channels, im_size, im_size, device=device)
    frames = []
    for i in reversed(range(scheduler.num_timesteps)):
        noise_pred = model(xt, torch.as_tensor(i).unsqueeze(0).to(device))
        xt, _ = scheduler.sample_prev_timestep(xt, noise_pred, torch.as_tensor(i).to(device))
        if capture_every is not None and (i % capture_every == 0 or i == 0):
            frames.append(xt.detach().cpu())
    final = xt.detach().cpu()
    return (final, frames) if capture_every is not None else final


def save_checkpoint(state_dict, path):
    torch.save(state_dict, path)
    print("Saved checkpoint -> {}".format(path))


def load_model(ckpt_path, config=DEFAULT_CONFIG, device=None):
    """Build a Unet from config and load weights from ckpt_path. Returns eval()-mode model."""
    device = device or get_device()
    model = Unet(config['model_params']).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print("Loaded model from {} on {}".format(ckpt_path, device))
    return model
