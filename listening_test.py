"""
Uzman dinleme testi için ses dosyalarını hazırlar (kör test).

Her test kaydından bir parça alınır ve dört versiyonu üretilir:
  original          : orijinal kayıt (gizli referans)
  codec_only        : DAC 6 kbps, kayıp yok (yalnızca kodek etkisi; perde kayması burada duyulur)
  frame_repetition  : DAC 6 kbps, %30 paket kaybı, son alınan çerçeveyi tekrar
  proposed          : DAC 6 kbps, %30 paket kaybı, öğrenilmiş gizleme (önerilen sistem)

Dosyalar karıştırılıp A01.wav, A02.wav ... diye adlandırılır; hangisinin ne olduğu yalnızca
KEY_gizli.csv dosyasında yazar. Bu dosyayı dinleyiciye verme.

Çalıştırma (proje klasöründe):
  .venv/bin/python listening_test.py --run runs/conceal --n 8 --seconds 10 --loss 0.3
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from concealer import Concealer
from semcom_model import loss_trace
from train_semcom import dac_latent, get_device, load_dac

SR = 16000
PACKET_MS = 80
CONDS = ["original", "codec_only", "frame_repetition", "proposed"]


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def make_excerpt(clips, seconds):
    """Ardışık 4 s klipleri kaydın ortasından başlayarak birleştirir."""
    clips = sorted(clips, key=lambda r: natural_key(r.clip_id))
    need = math.ceil(seconds / 4)
    start = max(0, (len(clips) - need) // 2)
    parts = [sf.read(r.wav, dtype="float32")[0] for r in clips[start:start + need]]
    return np.concatenate(parts)[: int(seconds * SR)], clips[start].clip_id


def loudness_match(y, target_rms=0.05):
    y = y * (target_rms / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    peak = np.abs(y).max()
    if peak > 0.98:
        y = y / peak * 0.98
    fade = int(0.02 * SR)                      # 20 ms giriş/çıkış: tıklama olmasın
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    y[:fade] *= ramp
    y[-fade:] *= ramp[::-1]
    return y.astype(np.float32)


@torch.no_grad()
def versions(ref, model, zs, dacm, trace, dev):
    z = dac_latent(dacm, torch.from_numpy(ref)[None].to(dev))
    n = len(ref)
    out = {"original": ref, "codec_only": dacm.decode(z)[0, 0].cpu().numpy()[:n]}
    # son alınan çerçeveyi tekrar (baselines.py ile aynı kural)
    fpp = PACKET_MS // 20
    zr = z.clone()
    for t in range(zr.shape[-1]):
        if trace[min(t // fpp, len(trace) - 1)]:
            zr[..., t] = zr[..., t - 1] if t > 0 else 0
    out["frame_repetition"] = dacm.decode(zr)[0, 0].cpu().numpy()[:n]
    mask = model.frame_mask(trace, z.shape[-1], dev)
    out["proposed"] = dacm.decode(model(z / zs, mask) * zs)[0, 0].cpu().numpy()[:n]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/conceal")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=8, help="kaç farklı kayıttan parça alınacak")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--loss", type=float, default=0.3)
    ap.add_argument("--burst", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="listening_test")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    dev = get_device(a.device)
    ck = torch.load(Path(a.run) / a.ckpt, map_location="cpu", weights_only=False)
    model = Concealer(**ck["cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    zs = ck["z_scale"]
    dacm = load_dac(dev)

    man = pd.read_csv(Path(a.data) / "manifest.csv")
    man = man[man.split == "test"]
    need = math.ceil(a.seconds / 4)
    groups = {k: list(g.itertuples()) for k, g in man.groupby("recording_id") if len(g) >= need}
    rng = np.random.default_rng(a.seed)
    recs = rng.choice(sorted(groups), size=min(a.n, len(groups)), replace=False)

    stimuli = []
    for rec in recs:
        ref, first_clip = make_excerpt(groups[rec], a.seconds)
        n_pk = math.ceil(len(ref) / SR * 1000 / PACKET_MS)
        trace = loss_trace(n_pk, a.loss, a.burst, rng)
        for cond, y in versions(ref, model, zs, dacm, trace, dev).items():
            stimuli.append(dict(recording_id=rec, start_clip=first_clip, condition=cond,
                                loss=0.0 if cond in ("original", "codec_only") else a.loss,
                                received=float(1 - trace.mean()), audio=loudness_match(y.copy())))
        print(f"  {rec}: {len(ref) / SR:.1f} s, paket kaybı {trace.mean():.0%}")

    order = rng.permutation(len(stimuli))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    key = []
    for k, idx in enumerate(order, 1):
        s = stimuli[idx]
        name = f"A{k:02d}.wav"
        sf.write(out / name, s["audio"], SR)
        key.append({"file": name, **{c: s[c] for c in ("recording_id", "start_clip", "condition", "loss", "received")}})
    pd.DataFrame(key).to_csv(out / "KEY_gizli.csv", index=False)
    print(f"\n{len(key)} dosya yazıldı: {out}/A01.wav ... A{len(key):02d}.wav")
    print(f"Anahtar: {out}/KEY_gizli.csv  (dinleyiciye VERME)")


if __name__ == "__main__":
    main()
