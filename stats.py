"""
Collects all evaluation CSVs (5 seeds x {iid, burst}) and writes the final result tables, paired
Wilcoxon signed-rank tests and figures for the paper.

  python stats.py
Reads   runs/conceal, runs/baselines, runs/dac64_ft : eval_test_<mode>_seed<k>.csv
Writes  results/table_<mode>.csv / .md   mean +- SD over seeds (per-seed mean of 200 clips)
        results/wilcoxon_<mode>.csv       proposed vs every other method, paired by clip
        results/fig_<metric>_<mode>.png   metric vs packet-loss rate with SD error bars
        results/bitrate.csv
"""
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RUNS = ["runs/conceal", "runs/baselines", "runs/dac64_ft"]
METRICS = [("pesq", "PESQ (WB)", True), ("stoi", "STOI", True), ("lsd", "LSD (dB)", False),
           ("pitch_hist_l1", "Pitch-histogram L1 (makam)", False)]
BITRATE = {"Proposed": 6.0, "DAC-16k codes": 6.0, "Opus": 12.0, "AAC-LC": 24.0, "Ablation": 12.8}


def short(m):
    if m.startswith("Proposed: DAC"):
        return "Proposed (DAC 6 kbps + learned PLC)"
    if m.startswith("Proposed semantic VAE"):
        return "Ablation: semantic VAE 12.8 kbps"
    return m


def load():
    frames = []
    for run in RUNS:
        for f in glob.glob(f"{run}/eval_test_*_seed*.csv"):
            mode, seed = re.search(r"eval_test_(\w+)_seed(\d+)\.csv", f).groups()
            d = pd.read_csv(f)
            d = d[~d.method.str.contains("upper bound")]
            d["mode"], d["seed"] = mode, int(seed)
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["method"] = df.method.map(short)
    return df


def main():
    out = Path("results"); out.mkdir(exist_ok=True)
    df = load()
    metrics = [m for m in METRICS if m[0] in df and df[m[0]].notna().any()]
    proposed = "Proposed (DAC 6 kbps + learned PLC)"
    print("seeds per method/mode:\n", df.groupby(["mode", "method"]).seed.nunique().to_string(), "\n")

    rows = []
    for k, v in BITRATE.items():
        rows.append(dict(method=k, payload_kbps=v, pcm_kbps=256, share_of_pcm=round(v / 256 * 100, 2),
                         bandwidth_reduction=round(100 - v / 256 * 100, 2)))
    pd.DataFrame(rows).to_csv(out / "bitrate.csv", index=False)

    for mode in sorted(df["mode"].unique()):
        d = df[df["mode"] == mode]
        per_seed = d.groupby(["method", "loss", "seed"])[[m[0] for m in metrics]].mean()
        agg = per_seed.groupby(["method", "loss"]).agg(["mean", "std"])
        agg.to_csv(out / f"table_{mode}.csv")
        # markdown table: mean +- sd
        lines = ["| Method | Loss | " + " | ".join(m[1] for m in metrics) + " |",
                 "|---|---|" + "---|" * len(metrics)]
        for (meth, loss), r in agg.iterrows():
            cells = [f"{r[(m[0], 'mean')]:.3f} ± {r[(m[0], 'std')]:.3f}" for m in metrics]
            lines.append(f"| {meth} | {int(loss*100)}% | " + " | ".join(cells) + " |")
        (out / f"table_{mode}.md").write_text("\n".join(lines) + "\n")
        print(f"=== {mode} ===\n" + "\n".join(lines) + "\n")

        # paired Wilcoxon: proposed vs others, per loss and metric
        w = []
        p = d[d.method == proposed].set_index(["seed", "clip_id", "loss"])
        for other in sorted(set(d.method) - {proposed}):
            o = d[d.method == other].set_index(["seed", "clip_id", "loss"])
            j = p.join(o, lsuffix="_p", rsuffix="_o", how="inner")
            for loss, g in j.groupby(level="loss"):
                for m, _, higher in metrics:
                    a_, b_ = g[f"{m}_p"], g[f"{m}_o"]
                    ok = a_.notna() & b_.notna()
                    diff = (a_ - b_)[ok]
                    if len(diff) < 10 or np.allclose(diff, 0):
                        stat, pv = np.nan, np.nan
                    else:
                        stat, pv = wilcoxon(a_[ok], b_[ok])
                    better = (diff.median() > 0) if higher else (diff.median() < 0)
                    w.append(dict(other=other, loss=loss, metric=m, n_pairs=int(ok.sum()),
                                  median_diff=round(float(diff.median()), 4) if len(diff) else np.nan,
                                  proposed_better=bool(better) if len(diff) and not np.allclose(diff, 0) else None,
                                  p_value=pv))
        wd = pd.DataFrame(w)
        wd.to_csv(out / f"wilcoxon_{mode}.csv", index=False)

        # figures
        for m, label, _ in metrics:
            fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=160)
            for meth, g in agg[(m, "mean")].groupby(level="method"):
                x = np.array(g.index.get_level_values("loss")) * 100
                sd = agg.loc[meth][(m, "std")].values
                ax.errorbar(x, g.values, yerr=sd, marker="o", capsize=3, lw=1.6 if meth == proposed else 1.0,
                            label=meth)
            ax.set_xlabel(f"Packet loss (%) - {'Gilbert-Elliott burst' if mode == 'burst' else 'i.i.d.'}")
            ax.set_ylabel(label); ax.grid(alpha=0.3)
            ax.legend(fontsize=6.5)
            fig.tight_layout(); fig.savefig(out / f"fig_{m}_{mode}.png"); plt.close(fig)
    print("written to", out.resolve())


if __name__ == "__main__":
    main()
