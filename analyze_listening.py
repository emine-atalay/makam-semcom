"""
Dinleme testi sonuçlarını özetler.
  .venv/bin/python analyze_listening.py --form Dinleme_Testi_Formu.xlsx --key listening_test/KEY_gizli.csv
"""
import argparse
import pandas as pd
from openpyxl import load_workbook
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--form", required=True)
ap.add_argument("--key", required=True)
a = ap.parse_args()

key = pd.read_csv(a.key)
ws = load_workbook(a.form).active
rows = [r[:5] for r in ws.iter_rows(values_only=True)
        if r[0] and str(r[0]).startswith("A") and len(str(r[0])) == 3]
form = pd.DataFrame(rows, columns=["id", "quality", "makam", "interruption", "note"])
form["file"] = form["id"] + ".wav"
d = key.merge(form, on="file")

summary = d.groupby("condition").agg(
    quality_mean=("quality", "mean"), quality_sd=("quality", "std"),
    makam_mean=("makam", "mean"), makam_sd=("makam", "std"),
    interruptions=("interruption", lambda s: int((s == "Evet").sum())), n=("quality", "size"))
print(summary.round(2).to_string(), "\n")

for x, y in [("proposed", "frame_repetition"), ("original", "codec_only"), ("original", "proposed")]:
    for col in ("quality", "makam"):
        p = d.pivot(index="recording_id", columns="condition", values=col)
        diff = p[x] - p[y]
        res = wilcoxon(p[x], p[y]) if (diff != 0).any() else None
        print(f"{x} vs {y} [{col}]: higher {int((diff > 0).sum())}, equal {int((diff == 0).sum())}, "
              f"lower {int((diff < 0).sum())}, p = {res.pvalue:.3f}" if res else f"{x} vs {y} [{col}]: all equal")
