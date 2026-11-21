"""
Semantic encoder / decoder for makam audio (Phase 2).

Transmitter:  log-mel (80 x 62.5 fps)  -> VAE encoder -> latent (D x 62.5/stride fps)
              -> 8-bit uniform quantisation -> packets of P latent frames  ==> network
Receiver:     received packets (+ loss mask) -> generative decoder -> DAC latent (1024 x 50 fps)
              -> pretrained DAC 16 kHz decoder -> waveform

The decoder sees which packets were lost (mask channel) and is trained with random
i.i.d. and Gilbert-Elliott burst packet loss, so it learns latent-domain concealment.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.GELU(), nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.GELU(), nn.Conv1d(ch, ch, 1))
        self.norm = nn.GroupNorm(1, ch)

    def forward(self, x):
        return x + self.net(self.norm(x))


class Encoder(nn.Module):
    def __init__(self, n_mels=80, ch=256, latent_dim=64, stride=2):
        super().__init__()
        self.inp = nn.Conv1d(n_mels, ch, 5, padding=2)
        self.res = nn.Sequential(*[ResBlock(ch, d) for d in (1, 2, 4, 1, 2, 4)])
        self.down = nn.Conv1d(ch, ch, stride * 2, stride=stride, padding=stride // 2) if stride > 1 else nn.Identity()
        self.out = nn.Conv1d(ch, 2 * latent_dim, 1)

    def forward(self, mel):
        h = self.down(self.res(self.inp(mel)))
        mu, logvar = self.out(h).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 5)


class Decoder(nn.Module):
    def __init__(self, latent_dim=64, ch=512, out_dim=1024):
        super().__init__()
        self.inp = nn.Conv1d(latent_dim + 1, ch, 3, padding=1)
        dil = (1, 2, 4, 8, 16) * 2  # wide receptive field: fills lost packets from context
        self.res = nn.Sequential(*[ResBlock(ch, d) for d in dil])
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv1d(ch, out_dim, 1))

    def forward(self, z, mask, n_out):
        h = self.res(self.inp(torch.cat([z * mask, mask], dim=1)))
        h = F.interpolate(h, size=n_out, mode="linear", align_corners=False)  # 31.25 fps -> DAC 50 fps
        return self.out(h)


class SemComVAE(nn.Module):
    def __init__(self, n_mels=80, latent_dim=64, stride=2, bits=8, clip_range=4.0, packet_frames=2):
        super().__init__()
        self.cfg = dict(n_mels=n_mels, latent_dim=latent_dim, stride=stride, bits=bits,
                        clip_range=clip_range, packet_frames=packet_frames)
        self.enc = Encoder(n_mels, latent_dim=latent_dim, stride=stride)
        self.dec = Decoder(latent_dim)
        self.bits, self.R, self.P = bits, clip_range, packet_frames

    # ---- transmitter -------------------------------------------------------
    def quantise(self, z, train):
        z = z.clamp(-self.R, self.R)
        step = 2 * self.R / (2 ** self.bits - 1)
        if train:  # differentiable proxy for quantisation noise
            return z + (torch.rand_like(z) - 0.5) * step
        return torch.round((z + self.R) / step) * step - self.R

    def encode(self, mel, train=False):
        mu, logvar = self.enc(mel)
        if train:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.quantise(z, train), mu, logvar

    # ---- channel -----------------------------------------------------------
    def packet_mask(self, B, T, loss_rate, burst=False, device="cpu", generator=None):
        """1 = received, 0 = lost; loss decided per packet of P latent frames."""
        n_pk = math.ceil(T / self.P)
        if not burst:
            lost = torch.rand(B, n_pk, generator=generator) < loss_rate
        else:  # Gilbert-Elliott: mean burst length 3 packets, stationary loss = loss_rate
            p_bg = 1 / 3.0
            p_gb = min(0.99, loss_rate * p_bg / max(1e-6, 1 - loss_rate))
            lost = torch.zeros(B, n_pk, dtype=torch.bool)
            state = torch.rand(B, generator=generator) < loss_rate
            for k in range(n_pk):
                lost[:, k] = state
                u = torch.rand(B, generator=generator)
                state = torch.where(state, u >= p_bg, u < p_gb)
        m = (~lost).float().repeat_interleave(self.P, dim=1)[:, :T]
        return m.unsqueeze(1).to(device)

    # ---- receiver ----------------------------------------------------------
    def decode(self, z, mask, n_out):
        return self.dec(z, mask, n_out)

    def bitrate_kbps(self, mel_fps=62.5):
        return self.cfg["latent_dim"] * self.bits * mel_fps / self.cfg["stride"] / 1000

    def forward(self, mel, n_out, loss_rate=0.0, burst=False, train=True):
        z, mu, logvar = self.encode(mel, train=train)
        mask = self.packet_mask(z.shape[0], z.shape[-1], loss_rate, burst, device=z.device)
        return self.decode(z, mask, n_out), mu, logvar, mask
