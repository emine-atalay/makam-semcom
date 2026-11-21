"""
Inventory of the raw audio folder: duration, format, sample rate and exact duplicates.
Writes <folder>/../inventory_<name>.csv and prints a summary. Reads files only; never moves or deletes.

Usage:  python inventory.py data/raw/qanun
"""
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}


def probe(p: Path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
                       capture_output=True, text=True)
    try:
        j = json.loads(r.stdout)
        a = next(s for s in j["streams"] if s.get("codec_type") == "audio")
        tags = {k.lower(): v for k, v in j["format"].get("tags", {}).items()}
        return dict(duration_s=round(float(j["format"]["duration"]), 1), codec=a.get("codec_name", ""),
                    sample_rate=int(a.get("sample_rate", 0)), channels=a.get("channels", 0),
                    kbps=round(int(j["format"].get("bit_rate", 0)) / 1000), artist=tags.get("artist", ""),
                    title=tags.get("title", ""))
    except Exception:
        return dict(duration_s=0, codec="unreadable", sample_rate=0, channels=0, kbps=0, artist="", title="")


def md5(p: Path):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    folder = Path(sys.argv[1]).expanduser()
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXT and not p.name.startswith("."))
    rows, by_hash = [], defaultdict(list)
    for p in files:
        r = dict(file=p.name, **probe(p), md5=md5(p))
        by_hash[r["md5"]].append(p.name)
        rows.append(r)
    for r in rows:
        keep = min(by_hash[r["md5"]], key=lambda n: (len(n), n))  # keep the plainest name
        r["duplicate_of"] = keep if r["file"] != keep else ""
    out = folder.parent / f"inventory_{folder.name}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    uniq = [r for r in rows if not r["duplicate_of"]]
    total = sum(r["duration_s"] for r in uniq)
    short = [r for r in uniq if r["duration_s"] < 30]
    print(f"Files: {len(rows)}   unique: {len(uniq)}   exact duplicates: {len(rows) - len(uniq)}")
    print(f"Total unique duration: {total/3600:.2f} h ({total/60:.0f} min)")
    print(f"Shorter than 30 s: {len(short)}")
    by_codec = defaultdict(lambda: [0, 0.0])
    for r in uniq:
        k = f'{r["codec"]} {r["sample_rate"]} Hz {r["channels"]}ch'
        by_codec[k][0] += 1; by_codec[k][1] += r["duration_s"]
    print("\nFormat                          files   minutes")
    for k, (n, d) in sorted(by_codec.items(), key=lambda x: -x[1][1]):
        print(f"{k:30s} {n:6d} {d/60:9.1f}")
    arts = defaultdict(int)
    for r in uniq:
        if r["artist"]: arts[r["artist"]] += 1
    if arts:
        print("\nArtist tags:", dict(sorted(arts.items(), key=lambda x: -x[1])[:10]))
    if rows and len(rows) != len(uniq):
        print("\nDuplicates (keep the first, move the others out):")
        for r in rows:
            if r["duplicate_of"]:
                print(f'  {r["file"]}  (copy of {r["duplicate_of"]})')
    print(f"\nDetails: {out}")


if __name__ == "__main__":
    main()
