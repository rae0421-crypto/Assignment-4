import math

import torch
from torch import nn
import torch.nn.functional as F


class EnergyModel(nn.Module):
    """Convolutional energy function for 32x32 RGB images."""

    def __init__(self, channels: int = 64):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (channels, channels * 2, channels * 4, channels * 4):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                    nn.SiLU(),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.energy = nn.Linear(channels * 4 * 2 * 2, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.energy(self.features(images).flatten(1)).squeeze(1)

    def sample(
        self,
        batch_size: int,
        steps: int = 60,
        step_size: float = 0.1,
        noise_scale: float = 0.01,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        images = torch.empty(batch_size, 3, 32, 32, device=device).uniform_(-1, 1)
        was_training = self.training
        self.eval()
        for _ in range(steps):
            images.requires_grad_(True)
            gradient = torch.autograd.grad(self(images).sum(), images)[0]
            images = (
                images - step_size * gradient + noise_scale * torch.randn_like(images)
            ).detach().clamp_(-1, 1)
        self.train(was_training)
        return images


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        scale = math.log(10_000) / max(half - 1, 1)
        frequencies = torch.exp(
            torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale
        )
        angles = timesteps.float()[:, None] * frequencies[None]
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time(time)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(x)


class DiffusionModel(nn.Module):
    """Small timestep-conditioned U-Net for CIFAR-10 DDPM training."""

    def __init__(self, channels: int = 64, time_dim: int = 256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input = nn.Conv2d(3, channels, 3, padding=1)
        self.down1 = ResidualBlock(channels, channels, time_dim)
        self.downsample1 = nn.Conv2d(channels, channels * 2, 4, stride=2, padding=1)
        self.down2 = ResidualBlock(channels * 2, channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(channels * 2, channels * 4, 4, stride=2, padding=1)
        self.middle = ResidualBlock(channels * 4, channels * 4, time_dim)
        self.upsample2 = nn.ConvTranspose2d(channels * 4, channels * 2, 4, stride=2, padding=1)
        self.up2 = ResidualBlock(channels * 4, channels * 2, time_dim)
        self.upsample1 = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.up1 = ResidualBlock(channels * 2, channels, time_dim)
        self.output = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 3, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time = self.time_mlp(timesteps)
        skip1 = self.down1(self.input(x), time)
        skip2 = self.down2(self.downsample1(skip1), time)
        hidden = self.middle(self.downsample2(skip2), time)
        hidden = self.up2(torch.cat((self.upsample2(hidden), skip2), dim=1), time)
        hidden = self.up1(torch.cat((self.upsample1(hidden), skip1), dim=1), time)
        return self.output(hidden)


class GaussianDiffusion(nn.Module):
    def __init__(self, model: DiffusionModel, timesteps: int = 1_000):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def training_loss(self, clean: torch.Tensor) -> torch.Tensor:
        batch_size = clean.shape[0]
        t = torch.randint(self.timesteps, (batch_size,), device=clean.device)
        noise = torch.randn_like(clean)
        alpha_bar = self.alpha_bars[t][:, None, None, None]
        noisy = alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise
        return F.mse_loss(self.model(noisy, t), noise)

    @torch.no_grad()
    def sample(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        images = torch.randn(batch_size, 3, 32, 32, device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            predicted_noise = self.model(images, t)
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            mean = (images - (1 - alpha) / (1 - alpha_bar).sqrt() * predicted_noise) / alpha.sqrt()
            if step:
                images = mean + self.betas[step].sqrt() * torch.randn_like(images)
            else:
                images = mean
        return images.clamp(-1, 1)
