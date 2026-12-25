"""Figure: what each 8-bit version changes against the deployed 32-bit smoke detector.

python smoke/plot.py results/summary.json assets/int8_smoke.png
Left: smoke frames that raise an alarm and clear frames that raise one, at the engine's alert threshold (0.35).
Right: smoke plumes found at the same threshold, by plume size (thirds of all boxes by area).
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

res = json.load(open(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "assets/int8_smoke.png"
T = "0.35"
LABELS = {"fp32": "32-bit (deployed)", "int8_pc_mixed": "8-bit, per-channel,\ncalibrated on all services",
          "int8_pc_force06": "8-bit, per-channel,\ncalibrated on Force 06 only",
          "int8_pt_mixed": "8-bit, per-tensor\n(ONNX Runtime default)",
          "int8_pc_mixed_cls_stem": "8-bit, class scores and\nfirst layer in 32 bits",
          "int8_all_mixed": "8-bit, head also\nin 8 bits"}
SHORT = {"fp32": "32-bit (deployed)", "int8_pc_mixed": "8-bit per-channel, all services",
         "int8_pc_force06": "8-bit per-channel, Force 06 only", "int8_pt_mixed": "8-bit per-tensor (default)",
         "int8_pc_mixed_cls_stem": "8-bit, scores and first layer 32-bit"}
COLORS = {"fp32": "#333333", "int8_pc_mixed": "#257de0", "int8_pc_force06": "#7aa6e8",
          "int8_pt_mixed": "#f47230", "int8_pc_mixed_cls_stem": "#00a37a", "int8_all_mixed": "#b8b8b8"}
models = [m for m in LABELS if m in res["models"]]
INK = "#222222"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})

ax = axes[0]
y = np.arange(len(models))[::-1]
for k, m in enumerate(models):
    d = res["models"][m]["by_threshold"][T]
    ax.barh(y[k] + 0.18, d["smoke_images_alarmed"] * 100, height=0.34, color=COLORS[m], edgecolor="white")
    ax.barh(y[k] - 0.18, d["clear_images_alarmed"] * 100, height=0.34, color=COLORS[m], alpha=0.35, edgecolor="white")
    ax.text(d["smoke_images_alarmed"] * 100 + 1, y[k] + 0.18, f'{d["smoke_images_alarmed"] * 100:.1f}% of smoke frames',
            va="center", fontsize=8.5)
    ax.text(d["clear_images_alarmed"] * 100 + 1, y[k] - 0.18, f'{d["clear_images_alarmed"] * 100:.1f}% of clear frames',
            va="center", fontsize=8.5, color="#555555")
ax.set_yticks(y, [LABELS[m] for m in models], fontsize=9)
ax.set_xlim(0, 118)
ax.set_xlabel("Frames with an alarm at confidence 0.35 (%)")
ax.set_title(f'Alarms on {res["n_smoke_images"]} smoke frames (dark) and\n{res["n_images"] - res["n_smoke_images"]} clear frames '
             f'(light) from {len(res["partners"])} fire services', loc="left", fontsize=11)

ax = axes[1]
sizes = ["Small plumes", "Medium plumes", "Large plumes"]
x = np.arange(3)
bar_models = [m for m in models if m != "int8_all_mixed"]  # finds nothing at all; said in the text
w = 0.8 / len(bar_models)
for k, m in enumerate(bar_models):
    vals = np.array(res["models"][m]["by_threshold"][T]["boxes_found_by_size"]) * 100
    ax.bar(x - 0.4 + w * (k + 0.5), vals, width=w * 0.92, color=COLORS[m], label=SHORT[m])
ax.set_xticks(x, sizes)
ax.set_ylabel("Smoke boxes found at confidence 0.35 (%)")
ax.set_ylim(0, 132)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.yaxis.grid(True, color="#e6e6e6", zorder=0)
ax.set_axisbelow(True)
ax.set_title("Plumes found, by size (thirds of all boxes by area)", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8.2, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.4)
fig.text(0.01, 0.01, "Pyronear YOLO11s v8.3.0 (1024 x 1024), ONNX Runtime on a CPU; Pyro-SDIS v2.0 validation split. "
         "A box counts as found when a detection overlaps it (IoU at least 0.1).", fontsize=7.5, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out, dpi=160)
print("saved", out)
