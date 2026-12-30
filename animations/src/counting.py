"""The animation: is the true wall inside the 90 % band? Plates with twice the noise, counted one by one.

python counting.py              writes counting.mp4 and counting.gif (needs ffmpeg)
python counting.py frame 300    writes one frame only, to frame.png
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[1])
sys.path.insert(0, str(HERE.parents[1]))
import tests as h  # noqa: E402     the code of heat.py and tests.py

NAVY, BLUE, PALE, GOLD, RED, GREY = "#0B3156", "#3D6FA5", "#D5E2F1", "#E0A800", "#8C2341", "#78808C"
HEAT = LinearSegmentedColormap.from_list("heat", ["#0B3156", "#3D6FA5", "#D5E2F1", "#F4CA3E", "#C4502E"])
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA3AE", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
PLATES, SECONDS, HOLD_FIRST, HOLD_LAST, FPS = 200, 11, 1.0, 5.0, 24     # plates and seconds per model

# --- the plates and the two bands of each
walls, readings = h.plates("more noise")
walls, readings = walls[:PLATES], readings[:PLATES]
B = h.bumps(h.line)
truth = np.linalg.lstsq(B, walls.T, rcond=None)[0].T                    # the heights of every true wall
fields = np.array([h.solve_plate(w) for w in truth @ h.bumps(h.edge).T])
low, high, middle = (np.zeros((2, PLATES, len(h.line))) for _ in range(3))    # the band and the estimate of every plate
for m, sigmas in enumerate(([h.SIGMA], h.SIGMAS)):
    log_weight, means, covs = h.fit(h.G, readings.T, h.x, h.y, sigmas, [0])
    sd = np.sqrt(np.einsum("ij,pjk,ik->pi", B, covs, B))
    for k in range(PLATES):
        weight, f_mean = h.weights(log_weight[:, k]), means[:, :, k] @ B.T
        low[m, k], high[m, k], middle[m, k] = *h.band(weight, f_mean, sd), weight @ f_mean
inside = (walls > low) & (walls < high)                                 # (model, plate, position)
so_far = 100 * np.cumsum(inside.mean(2), axis=1) / np.arange(1, PLATES + 1)

# --- the picture: 1280 x 720, with the plate and its wall on the left and one chart on the right
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
strip = fig.add_axes([0.04, 0.21, 0.19, 0.50])
plate = fig.add_axes([0.235, 0.21, 0.281, 0.50])
chart = fig.add_axes([0.575, 0.25, 0.375, 0.46])

sky.text(60, 662, "Is the true wall inside the band?", fontsize=25, weight="bold", va="center", color=NAVY)
count_text = sky.text(1216, 662, "", fontsize=25, weight="bold", ha="right", va="center", color=GREY)
model_text = sky.text(60, 612, "", fontsize=16, weight="bold", va="center")
message = sky.text(640, 62, "", fontsize=16, weight="bold", color=NAVY, va="center", ha="center")
sky.text(173, 545, "error of the estimate", fontsize=13, ha="center", color="#333")
sky.text(481, 545, "the plate and its 100 sensors", fontsize=13, ha="center", color="#333")
sky.plot([78, 112], [118, 118], color=NAVY, lw=2.5)
sky.text(122, 118, "true wall minus estimate", fontsize=12.5, va="center", color="#333")
sky.plot([338, 372], [118, 118], color=RED, lw=4.5)
sky.text(382, 118, "outside the band", fontsize=12.5, va="center", color="#333")
sky.fill_between([530, 564], 110, 126, color=PALE)
sky.text(574, 118, "90 % band", fontsize=12.5, va="center", color="#333")

image = plate.imshow(fields[0].T, origin="lower", extent=(0, 1, 0, 1), cmap=HEAT, vmin=-2, vmax=2, interpolation="bilinear")
plate.scatter(h.x, h.y, s=7, color="#333", zorder=3)
plate.set(xlim=(0, 1), ylim=(0, 1))
plate.axis("off")
strip.set(xlim=(0.35, -0.35), ylim=(0, 1))                                 # the temperature grows to the left
strip.axis("off")
strip.axvline(0, color="#C9CED6", lw=1)
true_line, = strip.plot([], [], color=NAVY, lw=2.5, zorder=3)
out_line, = strip.plot([], [], color=RED, lw=4.5, zorder=4, solid_capstyle="round")
area = None

chart.plot([0, PLATES], [90, 90], color=GREY, lw=1.2, ls="--")
chart.text(PLATES, 93, "90 %: as it should be", ha="right", color=GREY, fontsize=12)
chart.set(xlim=(0, PLATES * 1.16), ylim=(40, 100), xlabel="plates so far", xticks=[0, 50, 100, 150, 200])
chart.set_title("True wall inside the band so far, in %", loc="left", fontsize=14, color="#333")
lines = [chart.plot([], [], color=c, lw=2.6)[0] for c in (GREY, NAVY)]
ends = [chart.plot([], [], "o", color=c, ms=8)[0] for c in (GREY, NAVY)]
labels = [chart.text(0, 0, "", color=c, fontsize=14, weight="bold", va="center") for c in (GREY, NAVY)]
NAMES = ("First version: the noise level is taken as 0.02", "This version: the noise level is unknown")


def draw(step, last=False):
    """The picture after `step` plates in all: the first model up to step PLATES, then the second."""
    global area
    m, k = (0, step - 1) if step <= PLATES else (1, step - PLATES - 1)
    count_text.set_text(f"plate {k + 1} of {PLATES}")
    model_text.set_text(NAMES[m])
    model_text.set_color((GREY, NAVY)[m])
    image.set_data(fields[k].T)
    if area is not None:
        area.remove()
    area = strip.fill_betweenx(h.line, low[m, k] - middle[m, k], high[m, k] - middle[m, k], color=PALE, lw=0)
    true_line.set_data(walls[k] - middle[m, k], h.line)
    out_line.set_data(np.where(inside[m, k], np.nan, walls[k] - middle[m, k]), h.line)
    for j in range(m + 1):
        n = PLATES if j < m else k + 1
        lines[j].set_data(np.arange(1, n + 1), so_far[j, :n])
        ends[j].set_data([n], [so_far[j, n - 1]])
        labels[j].set_position((n + 5, so_far[j, n - 1]))
        labels[j].set_text(f"{so_far[j, n - 1]:.0f} %")
    message.set_text("The noise was twice as large as assumed. With the noise level unknown, the band is right again."
                     if last else "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["frame"]:
        draw(int(sys.argv[2]), last=int(sys.argv[2]) >= 2 * PLATES)
        fig.savefig("frame.png")
        sys.exit()
    # slow at the start of each model, then faster
    one = np.maximum(1, np.round(PLATES * np.linspace(0, 1, SECONDS * FPS) ** 2.4)).astype(int)
    steps = np.concatenate([one, PLATES + one])
    with tempfile.TemporaryDirectory() as folder:
        for f, step in enumerate(steps):
            draw(step, last=f == len(steps) - 1)
            fig.savefig(f"{folder}/{f:04d}.png")
        hold = f"tpad=start_mode=clone:start_duration={HOLD_FIRST}:stop_mode=clone:stop_duration={HOLD_LAST}"
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png"]
        out = HERE.parent / "counting"
        subprocess.run([*source, "-vf", hold, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-map_metadata", "-1", f"{out}.mp4"], check=True)
        small = f"{hold},fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none"
        subprocess.run([*source, "-vf", small, "-loop", "0", f"{out}.gif"], check=True)
    print("counting.mp4 and counting.gif")
