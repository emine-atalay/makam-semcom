"""
Evaluate Plan C (DAC 6 kbps + learned concealment) on the test split with the SAME loss traces
as evaluate_semcom.py and baselines.py (same seed, clip order and channel model).

  python evaluate_conceal.py --run runs/conceal --n 200
  python evaluate_conceal.py --run runs/conceal --n 200 --burst
"""
import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from concealer import Concealer
from evaluate_semcom import pitch_hist, scores
from semcom_model import loss_trace
from train_semcom import dac_latent, get_device, load_dac

warnings.filterwarnings("ignore")
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/conceal")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--losses", default="0,0.05,0.1,0.2,0.3")
    ap.add_argument("--burst", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pitch", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    dev = get_device(a.device)
    run = Path(a.run)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    model = Concealer(**ck["cfg"]).to(dev).eval(); model.load_state_dict(ck["model"])
    zs = ck["z_scale"]
    dacm = load_dac(dev)
    man = pd.read_csv(Path(a.data) / "manifest.csv")
    man = man[man.split == a.split]
    if a.n:
        man = man.sample(n=min(a.n, len(man)), random_state=a.seed)
    losses = [float(x) for x in a.losses.split(",")]
    rng = np.random.default_rng(a.seed)
    (run / "eval_samples").mkdir(exist_ok=True)
    name = f"Proposed: DAC {model.bitrate_kbps():.0f} kbps + learned concealment ({model.latency_ms()} ms)"
    print(f"evaluating {len(man)} {a.split} clips, losses {losses}, {'burst' if a.burst else 'iid'} | {name}")
    rows = []
    for i, r in enumerate(man.itertuples()):
        ref, _ = sf.read(r.wav, dtype="float32")
        ph_ref = pitch_hist(ref) if a.pitch else None
        n_pk = math.ceil(len(ref) / SR * 1000 / 80)
        traces = {pl: loss_trace(n_pk, pl, a.burst, rng) for pl in losses}
        with torch.no_grad():
            z = dac_latent(dacm, torch.from_numpy(ref)[None].to(dev))
            for pl in losses:
                mask = model.frame_mask(traces[pl], z.shape[-1], dev)
                y = dacm.decode(model(z / zs, mask) * zs)[0, 0].cpu().numpy()[:len(ref)]
                rows.append(dict(clip_id=r.clip_id, recording_id=r.recording_id, method=name, loss=pl,
                                 received=float(1 - traces[pl].mean()), **scores(ref, y, a.pitch, ph_ref)))
                if i < 3:
                    sf.write(run / "eval_samples" / f"{r.clip_id}_loss{int(pl*100)}.wav", y, SR)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(man)}", flush=True)
    df = pd.DataFrame(rows)
    tag = f"{a.split}_{'burst' if a.burst else 'iid'}_seed{a.seed}"
    df.to_csv(run / f"eval_{tag}.csv", index=False)
    cols = [c for c in ("pesq", "stoi", "lsd", "pitch_hist_l1") if c in df]
    print("\n", df.groupby(["method", "loss"])[cols].agg(["mean", "std"]).round(3).to_string())
    print(f"\nsaved {run / f'eval_{tag}.csv'}")


if __name__ == "__main__":
    main()
