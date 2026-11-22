"""
Phase 4 baselines over the SAME lossy channel as the proposed model.

Every method sends 80 ms packets and loses exactly the same packets: the loss traces are drawn
with the same seed, clip order and loss model as evaluate_semcom.py, so the proposed model and all
baselines see identical traces (i.i.d. or Gilbert-Elliott burst):
  * Opus (libopus, 'audio' mode) at --opus-kbps, 20 ms frames, libopus built-in PLC for lost frames
  * AAC-LC (ffmpeg) at --aac-kbps, ADTS frames, lost frames replaced by the last good frame
  * DAC 16 kHz codes (6 kbps), lost frames replaced by the last received latent frame
Outputs runs/baselines/eval_<split>_<iid|burst>_seed<k>.csv (same columns as evaluate_semcom.py).

  python baselines.py --n 200            # i.i.d. loss
  python baselines.py --n 200 --burst    # burst loss
Requires:  brew install opus  &&  pip install opuslib   (ffmpeg with libopus encodes, opuslib decodes)
"""
import argparse
import math
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from evaluate_semcom import pitch_hist, scores
from semcom_model import loss_trace
from train_semcom import dac_latent, get_device, load_dac

warnings.filterwarnings("ignore")
SR = 16000
PACKET_MS = 80


def frame_lost(lost_packets, start_s, dur_s):
    """a codec frame is lost if its centre falls inside a lost 80 ms packet"""
    k = int(((start_s + dur_s / 2) * 1000) // PACKET_MS)
    return bool(lost_packets[min(k, len(lost_packets) - 1)])


def align(ref, y, max_lag=4000):
    """remove codec delay by cross-correlation (lag estimated once on the loss-free decode)"""
    n = len(ref) + len(y)
    c = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(ref, n)), n)
    lags = np.concatenate([c[:max_lag + 1], c[-max_lag:]])
    i = int(np.argmax(lags))
    return i if i <= max_lag else i - len(lags)


def shift(y, lag, n):
    y = y[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag, y.dtype), y])
    return np.pad(y, (0, max(0, n - len(y))))[:n]


# ----------------------------------------------------------------------------- Opus
def ogg_packets(data):
    """split an Ogg stream into its packets (segment-table lacing)"""
    pkts, cur, i = [], b"", 0
    while i + 27 <= len(data):
        if data[i:i + 4] != b"OggS":
            i += 1; continue
        nseg = data[i + 26]
        lace = data[i + 27:i + 27 + nseg]
        j = i + 27 + nseg
        for L in lace:
            cur += data[j:j + L]; j += L
            if L < 255:
                pkts.append(cur); cur = b""
        i = j
    return pkts


def opus_encode(ref, kbps, tmp):
    """encode with ffmpeg/libopus (20 ms frames); returns the raw Opus packets.
    (Setting the bitrate through opuslib's ctl call fails on Apple Silicon, so only its decoder is used.)"""
    wav, ogg = Path(tmp) / "in_opus.wav", Path(tmp) / "out.ogg"
    sf.write(wav, ref, SR, subtype="PCM_16")
    base = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-b:a", f"{kbps:g}k"]
    try:
        subprocess.run(base + ["-c:a", "libopus", "-application", "audio", "-frame_duration", "20",
                               "-vbr", "off", str(ogg)], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(base + ["-c:a", "opus", "-strict", "-2", "-ar", "48000", str(ogg)], check=True)
    pk = ogg_packets(ogg.read_bytes())
    return [p for p in pk if not p.startswith(b"OpusHead") and not p.startswith(b"OpusTags")]


def opus_decode(packets, lost_packets):
    import opuslib
    fs = 320  # 20 ms at 16 kHz
    dec = opuslib.Decoder(SR, 1)
    out = []
    for k, pkt in enumerate(packets):
        if lost_packets is not None and frame_lost(lost_packets, k * 0.02, 0.02):
            out.append(dec.decode(b"", fs))          # libopus packet-loss concealment
        else:
            out.append(dec.decode(pkt, fs))
    return np.frombuffer(b"".join(out), dtype=np.int16).astype(np.float32) / 32768.0


# ----------------------------------------------------------------------------- AAC
def adts_frames(data):
    frames, i = [], 0
    while i + 7 <= len(data):
        if data[i] != 0xFF or (data[i + 1] & 0xF0) != 0xF0:
            i += 1; continue
        ln = ((data[i + 3] & 0x03) << 11) | (data[i + 4] << 3) | (data[i + 5] >> 5)
        frames.append(data[i:i + ln]); i += ln
    return frames


def aac_encode(ref, kbps, tmp):
    wav, aac = Path(tmp) / "in.wav", Path(tmp) / "out.aac"
    sf.write(wav, ref, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", f"{kbps}k",
                    "-f", "adts", str(aac)], check=True)
    return adts_frames(aac.read_bytes())


def aac_decode(frames, lost_packets, tmp):
    fdur = 1024 / SR
    kept, last = [], None
    for k, f in enumerate(frames):
        if lost_packets is not None and frame_lost(lost_packets, k * fdur, fdur):
            if last is not None:
                kept.append(last)                     # frame repetition concealment
            continue
        kept.append(f); last = f
    p = Path(tmp) / "lossy.aac"; o = Path(tmp) / "dec.wav"
    p.write_bytes(b"".join(kept))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(p), "-ac", "1", "-ar", str(SR), str(o)], check=True)
    y, _ = sf.read(o, dtype="float32")
    return y


# ----------------------------------------------------------------------------- DAC
@torch.no_grad()
def dac_codec(dacm, ref, lost_packets, dev):
    x = torch.from_numpy(ref)[None].to(dev)
    z = dac_latent(dacm, x)                            # quantised latent from the 6 kbps codes
    if lost_packets is not None:
        fpp = int(PACKET_MS / 20)                      # 4 DAC frames (50 fps) per packet
        z = z.clone()
        for t in range(z.shape[-1]):
            if lost_packets[min(t // fpp, len(lost_packets) - 1)]:
                z[..., t] = z[..., t - 1] if t > 0 else 0   # repeat last received frame
    return dacm.decode(z)[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--losses", default="0,0.05,0.1,0.2,0.3")
    ap.add_argument("--burst", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opus-kbps", type=float, default=12.0)
    ap.add_argument("--aac-kbps", type=float, default=24.0)
    ap.add_argument("--no-dac", action="store_true")
    ap.add_argument("--pitch", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    out = Path("runs/baselines"); (out / "samples").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(Path(a.data) / "manifest.csv")
    man = man[man.split == a.split]
    if a.n:
        man = man.sample(n=min(a.n, len(man)), random_state=a.seed)
    losses = [float(x) for x in a.losses.split(",")]
    dev = get_device(a.device)
    dacm = None if a.no_dac else load_dac(dev)
    rng = np.random.default_rng(a.seed)
    names = {"opus": f"Opus {a.opus_kbps:g} kbps (libopus PLC)", "aac": f"AAC-LC {a.aac_kbps:g} kbps (frame repeat)",
             "dac": "DAC-16k codes 6 kbps (frame repeat)"}
    print(f"baselines on {len(man)} {a.split} clips, losses {losses}, {'burst' if a.burst else 'iid'}")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(man.itertuples()):
            ref, _ = sf.read(r.wav, dtype="float32")
            n = len(ref)
            n_pk = math.ceil(n / SR * 1000 / PACKET_MS)
            ph_ref = pitch_hist(ref) if a.pitch else None
            traces = {pl: loss_trace(n_pk, pl, a.burst, rng) for pl in losses}
            aac_frames = aac_encode(ref, a.aac_kbps, tmp)
            opus_pk = opus_encode(ref, a.opus_kbps, tmp)
            lag = {"opus": align(ref, opus_decode(opus_pk, None)),
                   "aac": align(ref, aac_decode(aac_frames, None, tmp))}
            for pl in losses:
                lp = traces[pl]
                outs = {"opus": shift(opus_decode(opus_pk, lp), lag["opus"], n),
                        "aac": shift(aac_decode(aac_frames, lp, tmp), lag["aac"], n)}
                if dacm is not None:
                    outs["dac"] = dac_codec(dacm, ref, lp, dev)[:n]
                for k, y in outs.items():
                    rows.append(dict(clip_id=r.clip_id, recording_id=r.recording_id, method=names[k], loss=pl,
                                     received=float(1 - lp.mean()), **scores(ref, y, a.pitch, ph_ref)))
                    if i < 3:
                        sf.write(out / "samples" / f"{r.clip_id}_{k}_loss{int(pl*100)}.wav", y, SR)
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(man)}", flush=True)

    df = pd.DataFrame(rows)
    tag = f"{a.split}_{'burst' if a.burst else 'iid'}_seed{a.seed}"
    df.to_csv(out / f"eval_{tag}.csv", index=False)
    cols = [c for c in ("pesq", "stoi", "lsd", "pitch_hist_l1") if c in df]
    print("\n", df.groupby(["method", "loss"])[cols].agg(["mean", "std"]).round(3).to_string())
    print(f"\nsaved {out / f'eval_{tag}.csv'}")


if __name__ == "__main__":
    main()
