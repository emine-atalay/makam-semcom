"""
Train the Plan C concealment network (DAC 6 kbps codes + learned packet-loss concealment).

  python train_conceal.py --data data --epochs 12 --name conceal
  python train_conceal.py --data data --epochs 1 --max-batches 20 --name smoke_c      # quick test
  # optional second stage, audio-domain fine-tuning:
  python train_conceal.py --data data --epochs 3 --init runs/conceal/best.pt --audio-loss 1.0 --lr 1e-4 --name conceal_ft
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from concealer import Concealer
from semcom_model import loss_trace
from train_semcom import dac_latent, get_device, load_dac, mrstft


class WavSet(Dataset):
    def __init__(self, manifest, split, limit=None):
        df = pd.read_csv(manifest)
        df = df[df.split == split].reset_index(drop=True)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=0).reset_index(drop=True)
        self.files = list(df.wav)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        y, _ = sf.read(self.files[i], dtype="float32")
        return torch.from_numpy(y)


def batch_mask(model, B, T, rate, burst, rng, device):
    n_pk = -(-T // model.P)
    ms = []
    for _ in range(B):
        lost = loss_trace(n_pk, rate, burst, rng)
        if rate > 0 and not lost.any():
            lost[rng.integers(n_pk)] = True          # make sure every training clip has a gap
        ms.append(model.frame_mask(lost, T, device))
    return torch.cat(ms, 0)


def lost_loss(z_hat, z_t, mask, z_scale):
    lost = 1 - mask
    n = lost.sum() * z_t.shape[1] + 1e-6
    d = (z_hat - z_t / z_scale) * lost
    return d.abs().sum() / n + (d ** 2).sum() / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--name", default="conceal")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lookahead", type=int, default=8, help="DAC frames of look-ahead (20 ms each)")
    ap.add_argument("--ch", type=int, default=512)
    ap.add_argument("--min-loss", type=float, default=0.05)
    ap.add_argument("--max-loss", type=float, default=0.40)
    ap.add_argument("--audio-loss", type=float, default=0.0)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--init", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-batches", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = get_device(a.device)
    run = Path("runs") / a.name
    (run / "samples").mkdir(parents=True, exist_ok=True)
    man = Path(a.data) / "manifest.csv"
    tr, va = WavSet(man, "train"), WavSet(man, "val", limit=512)
    dl_tr = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                       persistent_workers=a.workers > 0)
    dl_va = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    dacm = load_dac(dev)

    if a.init:
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        model = Concealer(**ck0["cfg"]).to(dev); model.load_state_dict(ck0["model"]); z_scale = ck0["z_scale"]
        print(f"initialised from {a.init}")
    else:
        model = Concealer(ch=a.ch, lookahead=a.lookahead).to(dev)
        z_scale = dac_latent(dacm, next(iter(dl_tr)).to(dev)).abs().mean().item()
    print(f"device {dev} | train clips {len(tr)} | val clips {len(va)} | params {sum(p.numel() for p in model.parameters())/1e6:.1f} M")
    print(f"transmitted bitrate {model.bitrate_kbps():.1f} kbps = {model.bitrate_kbps()/256*100:.2f}% of 16-bit PCM "
          f"(reduction {100-model.bitrate_kbps()/256*100:.2f}%) | algorithmic latency {model.latency_ms()} ms")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * (a.max_batches or len(dl_tr))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total + 1,
                                                pct_start=min(0.3, max(0.05, 3 / total)))
    logf = open(run / "log.csv", "w", newline=""); log = csv.writer(logf)
    log.writerow(["epoch", "train_lost", "val_lost_10", "val_lost_30", "val_repeat_10", "val_repeat_30", "minutes"])
    best, t0 = float("inf"), time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); s = n = aud_s = 0
        for b, wav in enumerate(dl_tr):
            if a.max_batches and b >= a.max_batches:
                break
            wav = wav.to(dev)
            z_t = dac_latent(dacm, wav)
            rate = random.uniform(a.min_loss, a.max_loss)
            mask = batch_mask(model, z_t.shape[0], z_t.shape[-1], rate, random.random() < 0.5, rng, dev)
            z_hat = model(z_t / z_scale, mask)
            loss = lost_loss(z_hat, z_t, mask, z_scale)
            if a.audio_loss > 0:
                c = min(a.crop_frames, z_t.shape[-1]); s0 = random.randint(0, z_t.shape[-1] - c)
                with torch.no_grad():
                    y_ref = dacm.decode(z_t[..., s0:s0 + c])[:, 0]
                y_hat = dacm.decode(z_hat[..., s0:s0 + c] * z_scale)[:, 0]
                aud = mrstft(y_hat, y_ref); loss = loss + a.audio_loss * aud; aud_s += aud.item()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            s += loss.item(); n += 1
            if b % 50 == 0:
                print(f"  ep {ep} batch {b}/{len(dl_tr)} loss {loss.item():.4f} rate {rate:.2f}"
                      + (f" audio {aud_s/n:.3f}" if a.audio_loss > 0 else ""), flush=True)

        # validation: lost-frame error of the network vs. simple frame repetition, same traces
        model.eval(); v = {}
        with torch.no_grad():
            for pl in (0.1, 0.3):
                r2 = np.random.default_rng(123); e = er = c = 0
                for wav in dl_va:
                    z_t = dac_latent(dacm, wav.to(dev))
                    mask = batch_mask(model, z_t.shape[0], z_t.shape[-1], pl, False, r2, dev)
                    e += lost_loss(model(z_t / z_scale, mask), z_t, mask, z_scale).item()
                    rep = z_t.clone() / z_scale
                    for t in range(1, rep.shape[-1]):
                        lost_t = mask[:, :, t] == 0
                        rep[:, :, t] = torch.where(lost_t, rep[:, :, t - 1], rep[:, :, t])
                    er += lost_loss(rep, z_t, mask, z_scale).item(); c += 1
                v[pl] = (e / c, er / c)
        mins = (time.time() - t0) / 60
        print(f"epoch {ep}: train {s/max(n,1):.4f} | val lost-frame error @10% {v[0.1][0]:.4f} (repeat {v[0.1][1]:.4f}) "
              f"@30% {v[0.3][0]:.4f} (repeat {v[0.3][1]:.4f}) | {mins:.1f} min", flush=True)
        log.writerow([ep, s / max(n, 1), v[0.1][0], v[0.3][0], v[0.1][1], v[0.3][1], round(mins, 2)]); logf.flush()
        ck = dict(model=model.state_dict(), cfg=model.cfg, z_scale=z_scale, epoch=ep, args=vars(a), kind="conceal")
        torch.save(ck, run / "last.pt")
        score = -ep if a.audio_loss > 0 else (v[0.1][0] + v[0.3][0])
        if score < best:
            best = score; torch.save(ck, run / "best.pt")
    logf.close()
    print(f"done. best checkpoint: {run/'best.pt'}")


if __name__ == "__main__":
    main()
