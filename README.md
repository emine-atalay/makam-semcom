# makam-semcom

Semantic communication of Turkish makam music over lossy, low-bandwidth networks.

A frozen neural audio codec (DAC, 16 kHz) acts as the semantic encoder. Only its 6 kbps codes are sent over UDP, four 20 ms frames per 80 ms packet. At the receiver, a causal temporal convolutional network (13.7 M parameters, 160 ms look-ahead) predicts the latent frames of lost packets before the frozen DAC decoder. Received frames are never changed, so without loss the output is bit-exact with the codec.

Code for the CIS513/613 Advanced Computer Networks term project, Near East University (Emine Atalay, 2026).

## Main results (held-out qanun recordings, 5 runs × 200 clips)

| | Value |
|---|---|
| Payload | 6 kbps, 2.34% of 16-bit PCM (97.7% reduction) |
| PESQ at 30% i.i.d. loss | 1.56 vs 1.27 for frame repetition |
| STOI at 30% i.i.d. loss | 0.68 vs 0.60 for frame repetition |
| Pitch-histogram L1 at 30% i.i.d. loss | 30% lower than frame repetition |
| Real-time UDP testbed | RTF 0.047, end-to-end latency 303.8 ms |
| Blind expert listening test (1 listener, 8 excerpts) | Quality 3.12 vs 1.88 for frame repetition; indicative (Wilcoxon p = 0.06) |

Full tables are in `results/`.

## Files

| File | Purpose |
|---|---|
| `inventory.py` | List the audio files and their total duration |
| `prepare_data.py` | Cut recordings into 4 s clips at 16 kHz with a recording-level train/val/test split |
| `check_leakage.py` | Check for duplicate or near-duplicate audio across splits |
| `semcom_model.py`, `train_semcom.py`, `evaluate_semcom.py` | Semantic VAE ablation (12.8 kbps) and shared helpers |
| `concealer.py`, `train_conceal.py`, `evaluate_conceal.py` | Proposed latent-domain concealment network |
| `baselines.py` | Opus 12 kbps, AAC-LC 24 kbps and DAC with frame repetition on identical loss traces |
| `socket_test.py` | Real-time UDP testbed with emulated delay, jitter and loss |
| `stats.py` | Mean ± s.d. over runs and paired Wilcoxon tests |
| `run_all.sh` | All evaluations, 5 seeds × i.i.d. and burst loss |
| `listening_test.py`, `order_listening.py`, `analyze_listening.py` | Blind expert listening test: stimuli, ordering and analysis |
| `paper_figures/` | `figures.py` and `results_data.py`: Figs. 1–3 of the paper (`cd paper_figures && python figures.py`) |
| `logs/` | Training logs |

## Quick start

Requires Python 3.11, ffmpeg and the Opus library (macOS: `brew install ffmpeg opus`).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prepare_data.py --input <audio folder> --out data --source qanun
.venv/bin/python train_conceal.py --data data --name conceal --epochs 12 --lookahead 8
bash run_all.sh
.venv/bin/python stats.py
```

## Data

The qanun recordings come from the archive of Tahir Aydoğdu and are used with permission. They are not redistributed for copyright reasons, so `data/`, `runs/` and all listening-test audio are excluded from this repository.

## Citation

E. Atalay and S. Ebadinezhad, "Semantic Communication of Turkish Makam Music over Lossy Low-Bandwidth Networks Using Neural Codec Latents and Learned Packet-Loss Concealment," CIS513/613 term paper, Near East University, Nicosia, North Cyprus, 2026.

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover the audio recordings.
