"""
Phase 1 - Audio feature pipeline for the makam semantic-communication project.

What it does
  1. Finds every audio file (mp3/wav/flac) under --input.
  2. Decodes to mono, resamples to --sr (16 kHz by default, needed for PESQ).
  3. Splits RECORDINGS (not clips) into train / val / test, so no recording
     appears in two splits.
  4. Cuts each recording into --clip-sec second clips and saves them as 16-bit WAV.
  5. Extracts, per clip:
       - log-mel spectrogram (n_mels x frames), the encoder input
       - microtonal pitch-class histogram (--pitch-bins bins per octave, default 48)
         from pYIN f0, folded into one octave
  6. Writes data/manifest.csv (one row per clip) and data/recordings.csv
     (one row per recording, with an empty 'makam' column to fill in by hand).

Usage
  python prepare_data.py --input ~/Desktop/musics --out data
  python prepare_data.py --input ~/Desktop/musics --out data --no-pitch   # faster

Raw audio and clips stay in data/ and must NOT be committed (see .gitignore).
"""
import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="folder with the source audio files")
    p.add_argument("--out", default="data", help="output folder")
    p.add_argument("--source", default="qanun", help="label written to the 'source' column (e.g. qanun, trt, compmusic)")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--clip-sec", type=float, default=4.0)
    p.add_argument("--train-hop-sec", type=float, default=2.0, help="hop between training clips (overlap allowed)")
    p.add_argument("--n-mels", type=int, default=80)
    p.add_argument("--n-fft", type=int, default=1024)
    p.add_argument("--hop", type=int, default=256, help="STFT hop in samples (256 @16 kHz = 62.5 frames/s)")
    p.add_argument("--pitch-bins", type=int, default=48, help="bins per octave (48 = 25 cents; 53 = Holdrian comma)")
    p.add_argument("--no-pitch", action="store_true", help="skip pYIN pitch histograms")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-rms-db", type=float, default=-45.0, help="drop near-silent clips")
    return p.parse_args()


def rec_id(path: Path) -> str:
    return hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:10]


def split_recordings(ids, val, test, seed):
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = max(1, round(n * test)) if n >= 3 else 0
    n_val = max(1, round(n * val)) if n >= 3 else 0
    out = {}
    for i, r in enumerate(ids):
        out[r] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return out


def log_mel(y, sr, a):
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=a.n_fft, hop_length=a.hop,
                                       n_mels=a.n_mels, fmin=20, fmax=sr // 2, power=2.0)
    return np.log(np.maximum(m, 1e-10)).astype(np.float32)


def pitch_histogram(y, sr, bins):
    """Octave-folded pitch-class histogram from pYIN, `bins` per octave, reference A4=440 Hz.
    Absolute (not tonic-normalised); tonic normalisation is done later once the tonic is known."""
    f0, voiced, _ = librosa.pyin(y, fmin=65.0, fmax=1600.0, sr=sr, frame_length=2048, hop_length=256)
    f0 = f0[voiced & ~np.isnan(f0)]
    h = np.zeros(bins, dtype=np.float32)
    if f0.size:
        cents = 1200.0 * np.log2(f0 / 440.0)
        idx = np.round((cents % 1200.0) / (1200.0 / bins)).astype(int) % bins  # bin 0 centred on A
        np.add.at(h, idx, 1.0)
        h /= h.sum()
    return h, float(voiced.mean()) if voiced.size else 0.0


def main():
    a = parse_args()
    src = Path(a.input).expanduser()
    out = Path(a.out)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXT and not p.name.startswith("."))
    if not files:
        sys.exit(f"No audio files found in {src}")
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(parents=True, exist_ok=True)

    ids = {rec_id(f): f for f in files}
    split = split_recordings(list(ids), a.val, a.test, a.seed)
    clip_len = int(a.clip_sec * a.sr)

    rec_rows, clip_rows = [], []
    t0 = time.time()
    for rid, f in ids.items():
        try:
            y, _ = librosa.load(str(f), sr=a.sr, mono=True)
        except Exception as e:  # unreadable file
            print(f"  ! skipped {f.name}: {e}")
            continue
        dur = len(y) / a.sr
        sp = split[rid]
        hop = int((a.train_hop_sec if sp == "train" else a.clip_sec) * a.sr)
        n_kept = 0
        for k, start in enumerate(range(0, max(len(y) - clip_len + 1, 1), hop)):
            seg = y[start:start + clip_len]
            if len(seg) < clip_len:
                break
            rms_db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)
            if rms_db < a.min_rms_db:
                continue
            peak = np.max(np.abs(seg))
            if peak > 0.999:
                seg = seg / peak * 0.999
            cid = f"{rid}_{k:04d}"
            wav = out / "clips" / sp / f"{cid}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, seg, a.sr, subtype="PCM_16")
            feats = {"logmel": log_mel(seg, a.sr, a)}
            voiced_ratio = np.nan
            if not a.no_pitch:
                feats["pitch_hist"], voiced_ratio = pitch_histogram(seg, a.sr, a.pitch_bins)
            np.savez_compressed(out / "features" / f"{cid}.npz", **feats)
            clip_rows.append(dict(clip_id=cid, recording_id=rid, split=sp, start_s=round(start / a.sr, 3),
                                  wav=str(wav), features=str(out / "features" / f"{cid}.npz"),
                                  rms_db=round(float(rms_db), 2), voiced_ratio=voiced_ratio))
            n_kept += 1
        rec_rows.append(dict(recording_id=rid, file=f.name, source=a.source, split=sp,
                             duration_s=round(dur, 2), n_clips=n_kept, makam="", tonic_hz=""))
        print(f"  {sp:5s} {n_kept:4d} clips  {dur/60:5.1f} min  {f.name}")

    rec_path, man_path = out / "recordings.csv", out / "manifest.csv"
    # keep makam / tonic labels already typed into an existing recordings.csv
    new = pd.DataFrame(rec_rows)
    if rec_path.exists():
        old = pd.read_csv(rec_path, dtype=str).set_index("recording_id")
        for col in ("makam", "tonic_hz"):
            if col in old:
                new[col] = new["recording_id"].map(old[col]).fillna("")
    new.to_csv(rec_path, index=False)
    man = pd.DataFrame(clip_rows)
    man.to_csv(man_path, index=False)

    print("\nSummary")
    print(new.groupby("split").agg(recordings=("recording_id", "count"), minutes=("duration_s", lambda s: round(s.sum() / 60, 1))))
    print(man.groupby("split").size().rename("clips"))
    fps = a.sr / a.hop
    print(f"\nlog-mel: {a.n_mels} bins x {fps:.1f} frames/s; pitch histogram: {a.pitch_bins} bins/octave")
    print(f"PCM reference rate: {a.sr * 16 / 1000:.1f} kbps; 10% target: {a.sr * 16 / 10000:.1f} kbps")
    print(f"Done in {time.time() - t0:.0f} s -> {rec_path}, {man_path}")


if __name__ == "__main__":
    main()
