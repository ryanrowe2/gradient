"""Proposed public research preview from recovered measured arrays (not a screenshot)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import argparse

import matplotlib.pyplot as plt
import numpy as np

from app.research import experiment

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
OUT = parser.parse_args().output
report, arr = experiment("official_4_9")
fig = plt.figure(figsize=(13.5, 6.1), dpi=160, facecolor="#0d121d")
fig.text(0.04, 0.93, "Gradient  /  Verified research evidence", fontsize=22, color="#eaf0f8", fontweight="semibold")
fig.text(
    0.04,
    0.865,
    "Official-split 4-versus-9 experiment  •  96.3% accuracy  •  963 / 1,000 correct  •  2,000 updates",
    fontsize=13,
    color="#a3b2c7",
)
fig.text(
    0.04,
    0.04,
    "Measured archive: GitHub Actions 43321505201  |  Original NumPy model  |  "
    "Research visualization, not a UI screenshot",
    fontsize=10,
    color="#a3b2c7",
)
gs = fig.add_gridspec(1, 3, left=0.06, right=0.94, bottom=0.16, top=0.75, width_ratios=[1.5, 1, 1], wspace=0.42)
ax = fig.add_subplot(gs[0])
ax.set_facecolor("#141d2b")
ax.plot(arr["iteration"], arr["objective"], color="#79b8f5", linewidth=2.5)
ax.scatter([arr["iteration"][-1]], [arr["objective"][-1]], color="#75d7b5", s=30, zorder=4)
ax.set_title("Training objective", color="#eaf0f8", loc="left", fontweight="medium")
ax.set_xlabel("Completed updates", color="#a3b2c7")
ax.set_ylabel("Regularized mean loss", color="#a3b2c7")
ax.grid(alpha=0.18, color="#a3b2c7")
ax.tick_params(colors="#a3b2c7")
ax.set_ylim(0, 0.73)
[s.set_color("#394b62") for s in ax.spines.values()]
ax = fig.add_subplot(gs[1])
m = np.asarray(report["evaluation"]["confusion_rows_true_cols_pred_minus_plus"])
ax.imshow(m, cmap="Blues", vmin=0, vmax=500)
ax.set_title("Confusion matrix", color="#eaf0f8", loc="left", fontweight="medium")
ax.set_xticks([0, 1], ["4", "9"])
ax.set_yticks([0, 1], ["4", "9"])
ax.set_xlabel("Predicted digit", color="#a3b2c7")
ax.set_ylabel("Actual digit", color="#a3b2c7")
ax.tick_params(colors="#a3b2c7")
for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(m[i, j]),
            ha="center",
            va="center",
            color="white" if m[i, j] > 250 else "#192638",
            fontsize=18,
            fontweight="bold",
        )
ax = fig.add_subplot(gs[2])
w = arr["weights"][:784].reshape(28, 28)
bound = np.max(np.abs(w))
im = ax.imshow(w, cmap="RdBu_r", vmin=-bound, vmax=bound, interpolation="nearest")
ax.set_title("Learned coefficients", color="#eaf0f8", loc="left", fontweight="medium")
ax.set_xticks([])
ax.set_yticks([])
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.12)
cb.ax.tick_params(colors="#a3b2c7", labelsize=9)
cb.outline.set_edgecolor("#394b62")
fig.savefig(OUT, dpi=160, facecolor=fig.get_facecolor())
plt.close(fig)
print(OUT)
