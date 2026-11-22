"""
Plan C: DAC codes over the lossy channel + learned latent-domain packet-loss concealment.

Transmitter : DAC 16 kHz encoder -> RVQ codes (12 codebooks x 10 bit x 50 fps = 6 kbps),
              4 DAC frames (80 ms) per packet.
Receiver    : received frames are decoded exactly (code -> quantised latent); for lost frames a
              generative concealment network predicts the latent from the surrounding received
              frames. Output = mask * z_received + (1 - mask) * z_predicted, so with no loss the
              result is bit-exact DAC.
The network is causal with a fixed look-ahead of `lookahead` DAC frames (receiver jitter buffer),
so the algorithmic latency is packet (80 ms) + look-ahead (lookahead x 20 ms).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalRes(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.proj = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(1, ch)

    def forward(self, x):
        h = F.gelu(self.norm(x))
        h = self.conv(F.pad(h, (self.pad, 0)))
        return x + self.proj(F.gelu(h))


class Concealer(nn.Module):
    def __init__(self, dim=1024, ch=512, lookahead=8, packet_frames=4, n_blocks=12):
        super().__init__()
        self.cfg = dict(dim=dim, ch=ch, lookahead=lookahead, packet_frames=packet_frames, n_blocks=n_blocks)
        self.L, self.P = lookahead, packet_frames
        self.inp = nn.Conv1d(dim + 1, ch, 1)
        dil = [1, 2, 4, 8, 16, 32] * (n_blocks // 6)
        self.res = nn.Sequential(*[CausalRes(ch, d) for d in dil])
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(ch, dim, 1))

    def forward(self, z_rx, mask):
        """z_rx: (B, 1024, T) scaled latent with lost frames zeroed; mask: (B, 1, T), 1 = received."""
        x = torch.cat([z_rx * mask, mask], dim=1)
        x = F.pad(x, (0, self.L))                    # future zeros beyond the end of the clip
        h = self.out(self.res(self.inp(x)))[..., self.L:]   # prediction for t uses inputs <= t + L
        return mask * z_rx + (1 - mask) * h

    def latency_ms(self, frame_ms=20):
        return self.P * frame_ms + self.L * frame_ms

    @staticmethod
    def bitrate_kbps(n_codebooks=12, bits=10, fps=50):
        return n_codebooks * bits * fps / 1000

    def frame_mask(self, lost_packets, T, device="cpu"):
        """lost_packets: numpy bool array (True = lost) -> (1,1,T) float mask at DAC frame rate"""
        m = torch.from_numpy(~lost_packets).float().repeat_interleave(self.P)[:T]
        if m.numel() < T:
            m = F.pad(m, (0, T - m.numel()), value=1.0)
        return m.view(1, 1, -1).to(device)
