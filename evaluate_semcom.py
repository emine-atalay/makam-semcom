"""
Objective evaluation on the TEST split (no network yet: the packet loss is applied to the latent
exactly as the socket channel will do it in Phase 3).

For each test clip and each packet-loss rate it reconstructs audio and computes
PESQ (wide-band), STOI, log-spectral distance (LSD) and a pitch-class-histogram distance.
It also scores the DAC 16 kHz codec on the true audio as an upper bound for the decoder.

  python evaluate_semcom.py --run runs/vae64 --n 200
Outputs: runs/<name>/eval_<ckpt>.csv (one row per clip x condition) and a printed summary table,
plus runs/<name>/eval_samples/*.wav for listening.
"""
import argparse
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from pesq import pesq
from pystoi import stoi

import math
from semcom_model import SemComVAE, loss_trace
from train_semcom import dac_latent, get_device, load_dac, model_input

warnings.filterwarnings("ignore")
SR = 16000


def lsd(ref, est):
    S1 = np.abs(librosa.stft(ref, n_fft=512, hop_length=128)) ** 2 + 1e-10
    S2 = np.abs(librosa.stft(est, n_fft=512, hop_length=128)) ** 2 + 1e-10
    d = (10 * np.log10(S1) - 10 * np.log10(S2)) ** 2
    return float(np.mean(np.sqrt(d.mean(axis=0))))


def pitch_hist(y, bins=48, rms_gate_db=-40.0):
    """Octave-folded pitch-class histogram (bins per octave, A4 = 440 Hz reference) from YIN f0
    on frames whose energy is within rms_gate_db of the clip maximum. Used to check that the
    microtonal pitch distribution (makam intervals) survives transmission."""
    f0 = librosa.yin(y, fmin=65, fmax=1600, sr=SR, frame_length=2048, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    keep = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12) > rms_gate_db
    f0 = f0[keep & np.isfinite(f0)]
    h = np.zeros(bins)
    if f0.size:
        idx = np.round((1200 * np.log2(f0 / 440.0) % 1200) / (1200 / bins)).astype(int) % bins
        np.add.at(h, idx, 1); h /= h.sum()
    return h


def scores(ref, est, with_pitch, ph_ref=None):
    n = min(len(ref), len(est)); ref, est = ref[:n], est[:n]
    out = dict(lsd=lsd(ref, est), stoi=float(stoi(ref, est, SR, extended=False)))
    try:
        out["pesq"] = float(pesq(SR, ref, est, "wb"))
    except Exception:
        out["pesq"] = np.nan
    if with_pitch and ph_ref is not None:
        ph = pitch_hist(est)
        out["pitch_hist_l1"] = float(np.abs(ph - ph_ref).sum()) if ph.sum() and ph_ref.sum() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/vae64")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200, help="number of test clips (0 = all)")
    ap.add_argument("--losses", default="0,0.05,0.1,0.2,0.3")
    ap.add_argument("--burst", action="store_true", help="Gilbert-Elliott burst loss instead of i.i.d.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pitch", action="store_true", help="also compute pitch-histogram distance (makam check)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    dev = get_device(a.device)
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    model = SemComVAE(**ck["cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    st = np.load(run / "mel_stats.npz")
    dacm = load_dac(dev)

    man = pd.read_csv(Path(a.data) / "manifest.csv")
    man = man[man.split == a.split]
    if a.n:
        man = man.sample(n=min(a.n, len(man)), random_state=a.seed)
    losses = [float(x) for x in a.losses.split(",")]
    (run / "eval_samples").mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)  # same traces as baselines.py
    rows = []
    print(f"evaluating {len(man)} {a.split} clips, losses {losses}, {'burst' if a.burst else 'iid'}, "
          f"bitrate {model.bitrate_kbps():.1f} kbps")
    for i, r in enumerate(man.itertuples()):
        ref, _ = sf.read(r.wav, dtype="float32")
        mel = np.load(r.features)["logmel"]
        mel = torch.from_numpy(((mel - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32))[None].to(dev)
        wav_t = torch.from_numpy(ref)[None].to(dev)
        ph_ref = pitch_hist(ref) if a.pitch else None
        n_pk = math.ceil(len(ref) / SR * 1000 / 80)
        traces = {pl: loss_trace(n_pk, pl, a.burst, rng) for pl in losses}
        with torch.no_grad():
            z_true = dac_latent(dacm, wav_t)
            y_dac = dacm.decode(z_true)[0, 0].cpu().numpy()
            rows.append(dict(clip_id=r.clip_id, recording_id=r.recording_id, method="DAC-16k (no channel, upper bound)",
                             loss=0.0, **scores(ref, y_dac, a.pitch, ph_ref)))
            z = model.encode(model_input(model, mel, z_true, ck["z_scale"]))[0]
            for pl in losses:
                mask = model.mask_from_trace(traces[pl], z.shape[-1], device=dev)
                y = dacm.decode(model.decode(z, mask, z_true.shape[-1]))[0, 0].cpu().numpy()
                rows.append(dict(clip_id=r.clip_id, recording_id=r.recording_id, method=f"Proposed semantic VAE ({model.cfg.get('input_type','mel')} input, {model.bitrate_kbps():.1f} kbps)",
                                 loss=pl, received=float(mask.mean()), **scores(ref, y, a.pitch, ph_ref)))
                if i < 3:
                    sf.write(run / "eval_samples" / f"{r.clip_id}_loss{int(pl*100)}.wav", y, SR)
        if i < 3:
            sf.write(run / "eval_samples" / f"{r.clip_id}_original.wav", ref, SR)
            sf.write(run / "eval_samples" / f"{r.clip_id}_dac.wav", y_dac, SR)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(man)}", flush=True)

    df = pd.DataFrame(rows)
    tag = f"{a.split}_{'burst' if a.burst else 'iid'}_seed{a.seed}"
    df.to_csv(run / f"eval_{tag}.csv", index=False)
    cols = [c for c in ("pesq", "stoi", "lsd", "pitch_hist_l1") if c in df]
    summ = df.groupby(["method", "loss"])[cols].agg(["mean", "std"]).round(3)
    print("\n", summ.to_string())
    print(f"\nsaved {run / f'eval_{tag}.csv'} and listening samples in {run / 'eval_samples'}")


if __name__ == "__main__":
    main()
