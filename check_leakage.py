"""
Finds val/test recordings whose music also appears in the training split (same performance
re-shared or re-encoded under another file name). Such recordings leak test data into training.

For every clip, a small fingerprint is made from its log-mel (pooled to 20 bands x 25 steps,
mean-removed, unit-normalised). A val/test clip counts as "seen" when some training clip has
cosine similarity >= --thr. A recording with >= --frac of its clips seen is reported as leaking.

  python check_leakage.py --data data            # report only
  python check_leakage.py --data data --fix      # move leaking recordings into 'train' in manifest.csv
                                                 # (a backup manifest_before_fix.csv is written first)
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def fingerprint(path):
    m = np.load(path)["logmel"]                      # 80 x T
    m = m[: 80 // 4 * 4, : m.shape[1] // 10 * 10]
    m = m.reshape(20, 4, 25, -1).mean(axis=(1, 3))   # 20 bands x 25 time steps
    v = (m - m.mean()).ravel()
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--thr", type=float, default=0.97)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    man_path = Path(a.data) / "manifest.csv"
    man = pd.read_csv(man_path)
    rec = pd.read_csv(Path(a.data) / "recordings.csv").set_index("recording_id")

    print("fingerprinting", len(man), "clips ...")
    F = np.stack([fingerprint(f) for f in man.features]).astype(np.float32)
    tr = man.split.values == "train"
    Ftr = F[tr]
    best = np.zeros(len(man), dtype=np.float32)
    idx = np.where(~tr)[0]
    for s in range(0, len(idx), 512):
        ii = idx[s:s + 512]
        best[ii] = (F[ii] @ Ftr.T).max(axis=1)
    man["max_sim_train"] = best

    g = man[~tr].groupby("recording_id").agg(split=("split", "first"), clips=("clip_id", "count"),
                                              seen=("max_sim_train", lambda s: float((s >= a.thr).mean())),
                                              median_sim=("max_sim_train", "median"))
    g["file"] = rec.loc[g.index, "file"]
    leak = g[g.seen >= a.frac].sort_values("seen", ascending=False)
    print(f"\nval/test recordings: {len(g)}   leaking (>= {a.frac:.0%} of clips matched in train): {len(leak)}")
    if len(leak):
        print(leak[["split", "file", "clips", "seen", "median_sim"]].to_string())
    print("\nmedian similarity of val/test clips to nearest train clip:", round(float(np.median(best[~tr])), 3))

    if a.fix and len(leak):
        shutil.copy(man_path, Path(a.data) / "manifest_before_fix.csv")
        man.loc[man.recording_id.isin(leak.index), "split"] = "train"
        man.drop(columns=["max_sim_train"]).to_csv(man_path, index=False)
        rec.loc[leak.index, "split"] = "train"
        rec.reset_index().to_csv(Path(a.data) / "recordings.csv", index=False)
        print(f"\nmoved {len(leak)} recordings to train. New split counts:")
        print(man.groupby("split").recording_id.nunique().rename("recordings"))


if __name__ == "__main__":
    main()
