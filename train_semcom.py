"""
Phase 2 - train the semantic VAE (mel -> latent -> DAC latent) with packet-loss-aware training.

  python train_semcom.py --data data --epochs 30 --name vae64
  python train_semcom.py --data data --epochs 1 --max-batches 20 --name smoke   # quick test

Outputs in runs/<name>/: best.pt, last.pt, mel_stats.npz, log.csv, samples/*.wav
The DAC 16 kHz model is downloaded automatically on first use (~300 MB) and kept frozen.
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from semcom_model import SemComVAE


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ClipSet(Dataset):
    def __init__(self, manifest, split, mel_mean=None, mel_std=None, limit=None):
        df = pd.read_csv(manifest)
        df = df[df.split == split].reset_index(drop=True)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)
        self.df, self.mean, self.std = df, mel_mean, mel_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        mel = np.load(r.features)["logmel"]
        if self.mean is not None:
            mel = (mel - self.mean[:, None]) / self.std[:, None]
        wav, _ = sf.read(r.wav, dtype="float32")
        return torch.from_numpy(mel.astype(np.float32)), torch.from_numpy(wav)


def mel_stats(manifest, n=2000):
    df = pd.read_csv(manifest)
    df = df[df.split == "train"].sample(frac=1, random_state=0).head(n)
    s = s2 = cnt = 0
    for f in df.features:
        m = np.load(f)["logmel"].astype(np.float64)
        s = s + m.sum(1); s2 = s2 + (m ** 2).sum(1); cnt += m.shape[1]
    mean = s / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def load_dac(device):
    import dac
    m = dac.DAC.load(dac.utils.download(model_type="16khz")).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def dac_latent(dacm, wav):
    x = dacm.preprocess(wav.unsqueeze(1), 16000)
    z = dacm.encode(x)[0]
    return z


def step_losses(model, mel, z_t, loss_rate, burst, train, beta, z_scale):
    z_hat, mu, logvar, mask = model(mel, z_t.shape[-1], loss_rate=loss_rate, burst=burst, train=train)
    rec = F.l1_loss(z_hat, z_t) / z_scale + F.mse_loss(z_hat, z_t) / z_scale ** 2
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).mean()
    return rec + beta * kl, rec.item(), kl.item(), z_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--name", default="vae64")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--packet-frames", type=int, default=2)
    ap.add_argument("--max-loss", type=float, default=0.35, help="max packet-loss rate seen in training")
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (for quick tests)")
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)
    run = Path("runs") / a.name
    (run / "samples").mkdir(parents=True, exist_ok=True)
    manifest = Path(a.data) / "manifest.csv"

    mean, std = mel_stats(manifest)
    np.savez(run / "mel_stats.npz", mean=mean, std=std)
    tr = ClipSet(manifest, "train", mean, std)
    va = ClipSet(manifest, "val", mean, std, limit=512)
    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                       persistent_workers=a.workers > 0)
    dl_va = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)

    dacm = load_dac(dev)
    model = SemComVAE(latent_dim=a.latent_dim, stride=a.stride, bits=a.bits, packet_frames=a.packet_frames).to(dev)
    print(f"device {dev} | train clips {len(tr)} | val clips {len(va)} | params {sum(p.numel() for p in model.parameters())/1e6:.1f} M")
    print(f"transmitted bitrate {model.bitrate_kbps():.1f} kbps = {model.bitrate_kbps()/256*100:.2f}% of 16-bit PCM "
          f"(reduction {100 - model.bitrate_kbps()/256*100:.2f}%)")

    # scale of DAC latents, for a loss of order 1
    mel0, wav0 = next(iter(dl_tr))
    z_scale = dac_latent(dacm, wav0.to(dev)).abs().mean().item()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * (a.max_batches or len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total + 1,
                                                pct_start=min(0.3, max(0.05, 3 / total)))

    best, step = float("inf"), 0
    logf = open(run / "log.csv", "w", newline="")
    log = csv.writer(logf)
    log.writerow(["epoch", "train_rec", "train_kl", "val_rec_0", "val_rec_10", "val_rec_30", "minutes"])
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tr_rec = tr_kl = n = 0
        for b, (mel, wav) in enumerate(dl_tr):
            if a.max_batches and b >= a.max_batches:
                break
            mel, wav = mel.to(dev), wav.to(dev)
            z_t = dac_latent(dacm, wav)
            lr_ = 0.0 if random.random() < 0.25 else random.uniform(0, a.max_loss)
            beta = a.beta * min(1.0, step / 1000)
            loss, rec, kl, _ = step_losses(model, mel, z_t, lr_, random.random() < 0.5, True, beta, z_scale)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tr_rec += rec; tr_kl += kl; n += 1
            if b % 50 == 0:
                print(f"  ep {ep} batch {b}/{len(dl_tr)} rec {rec:.4f} kl {kl:.3f} loss_rate {lr_:.2f}", flush=True)

        model.eval(); vals = {}
        with torch.no_grad():
            for pl in (0.0, 0.1, 0.3):
                torch.manual_seed(123); s = c = 0
                for mel, wav in dl_va:
                    mel, wav = mel.to(dev), wav.to(dev)
                    _, rec, _, _ = step_losses(model, mel, dac_latent(dacm, wav), pl, False, False, 0, z_scale)
                    s += rec; c += 1
                vals[pl] = s / max(c, 1)
        mins = (time.time() - t0) / 60
        print(f"epoch {ep}: train rec {tr_rec/max(n,1):.4f} | val rec @0% {vals[0.0]:.4f} @10% {vals[0.1]:.4f} "
              f"@30% {vals[0.3]:.4f} | {mins:.1f} min", flush=True)
        log.writerow([ep, tr_rec / max(n, 1), tr_kl / max(n, 1), vals[0.0], vals[0.1], vals[0.3], round(mins, 2)])
        logf.flush()
        ck = dict(model=model.state_dict(), cfg=model.cfg, z_scale=z_scale, epoch=ep, args=vars(a))
        torch.save(ck, run / "last.pt")
        score = (vals[0.0] + vals[0.1] + vals[0.3]) / 3
        if score < best:
            best = score
            torch.save(ck, run / "best.pt")
            # listening samples from the first validation clip
            mel, wav = va[0]
            with torch.no_grad():
                m = mel.unsqueeze(0).to(dev)
                z = model.encode(m)[0]
                for pl in (0.0, 0.2):
                    g = torch.Generator().manual_seed(7)
                    mask = model.packet_mask(1, z.shape[-1], pl, False, device=dev, generator=g)
                    zt = dac_latent(dacm, wav.unsqueeze(0).to(dev))
                    y = dacm.decode(model.decode(z, mask, zt.shape[-1]))[0, 0, :wav.shape[0]].cpu().numpy()
                    sf.write(run / "samples" / f"recon_loss{int(pl*100)}.wav", y, 16000)
            sf.write(run / "samples" / "original.wav", wav.numpy(), 16000)
    logf.close()
    print(f"done. best checkpoint: {run/'best.pt'}")


if __name__ == "__main__":
    main()
