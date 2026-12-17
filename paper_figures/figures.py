import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from results_data import R, LOSSES, LABEL

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "axes.edgecolor": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
ORDER = ["Proposed", "DAC", "Opus", "AAC", "Ablation"]
COL = {"Proposed": "#2a78d6", "DAC": "#eb6834", "Opus": "#1baf7a", "AAC": "#eda100", "Ablation": "#e87ba4"}
MK = {"Proposed": "o", "DAC": "s", "Opus": "^", "AAC": "D", "Ablation": "v"}
LS = {"Proposed": "-", "DAC": "--", "Opus": "-.", "AAC": ":", "Ablation": (0, (5, 1, 1, 1))}
IDX = {"pesq": 0, "stoi": 2, "lsd": 4, "pitch": 6}
YL = {"pesq": "PESQ (WB)", "stoi": "STOI", "lsd": "LSD (dB)", "pitch": "Pitch-histogram L1"}


def panel(ax, mode, metric, title):
    i = IDX[metric]
    for m in ORDER:
        y = [r[i] for r in R[mode][m]]; e = [r[i + 1] for r in R[mode][m]]
        ax.errorbar(LOSSES, y, yerr=e, color=COL[m], marker=MK[m], ms=4.5, lw=2 if m == "Proposed" else 1.3,
                    ls=LS[m], capsize=2, label=LABEL[m], zorder=3 if m == "Proposed" else 2,
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.set_title(title, fontsize=8.5); ax.set_xlabel("Packet-loss rate (%)"); ax.set_ylabel(YL[metric])
    ax.set_xticks(LOSSES); ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.0), dpi=300)
panel(axs[0, 0], "iid", "pesq", "(a) PESQ, i.i.d. loss"); panel(axs[0, 1], "burst", "pesq", "(b) PESQ, Gilbert-Elliott burst loss")
panel(axs[1, 0], "iid", "stoi", "(c) STOI, i.i.d. loss"); panel(axs[1, 1], "burst", "stoi", "(d) STOI, Gilbert-Elliott burst loss")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("fig2_quality.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), dpi=300)
panel(axs[0], "iid", "lsd", "(a) LSD, i.i.d. loss"); panel(axs[1], "iid", "pitch", "(b) Pitch-histogram L1, i.i.d. loss")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig("fig3_spectral_pitch.png"); plt.close(fig)

# ---- Fig. 1 system diagram
fig, ax = plt.subplots(figsize=(7.1, 2.35), dpi=300); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
def box(x, y, w, h, t, fc="#eef4fc", ec="#2a78d6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6, linespacing=1.3)
def arr(x1, y1, x2, y2, t=None, dy=1.6):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#52514e", lw=0.9))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, t, ha="center", fontsize=5.8, color="#52514e")
ax.text(15, 31.5, "Transmitter", ha="center", fontsize=7.5, weight="bold")
ax.text(50, 31.5, "Lossy IP channel", ha="center", fontsize=7.5, weight="bold")
ax.text(84, 31.5, "Receiver", ha="center", fontsize=7.5, weight="bold")
box(0.5, 17, 11, 10, "Makam audio\n16 kHz mono")
box(15, 17, 14, 10, "DAC encoder\n(frozen RVQGAN)\n12 codebooks")
box(32.5, 17, 13, 10, "Packetiser\n4 frames = 80 ms\n60 B payload")
box(49, 17, 14, 10, "UDP socket\ni.i.d. / Gilbert-Elliott\nloss + jitter", fc="#fdf0ea", ec="#eb6834")
box(66.5, 17, 13, 10, "Jitter buffer\n40 ms, late =\nlost, loss mask")
box(83, 17, 16.5, 10, "Learned PLC\ncausal TCN, 160 ms\nlook-ahead, 13.7 M")
box(83, 2, 16.5, 10, "DAC decoder\n(frozen)\n16 kHz audio out")
box(12, 2, 66, 10, "Evaluation: PESQ, STOI, LSD, pitch-histogram L1 (makam),\nlatency, RTF; 5 seeds x 200 clips; Wilcoxon tests", fc="#f5f5f3", ec="#9a9893")
arr(11.9, 22, 14.6, 22); arr(29.4, 22, 32.1, 22); ax.text(30.75, 14.2, "codes, 6 kbps", ha="center", fontsize=5.8, color="#52514e"); arr(45.9, 22, 48.6, 22)
arr(63.4, 22, 66.1, 22); arr(79.9, 22, 82.6, 22); arr(91.25, 16.6, 91.25, 12.4); ax.text(89.8, 14.2, "latent z", ha="right", va="center", fontsize=5.8, color="#52514e")
arr(82.6, 7, 78.4, 7)
fig.tight_layout(); fig.savefig("fig1_system.png"); plt.close(fig)
print("ok")
