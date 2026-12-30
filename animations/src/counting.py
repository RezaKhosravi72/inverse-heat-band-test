"""The film: is the true wall inside the 90 % band? 200 plates with twice the noise, counted one by one.

python counting.py              writes counting.mp4 and counting.gif (needs ffmpeg)
python counting.py frame 40     writes one frame only, after 40 plates, to frame.png
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[1])
sys.path.insert(0, str(HERE.parents[1]))
import tests as h  # noqa: E402     the code of heat.py and tests.py

INK, SOFT, BLUE, PALE, RED = "#1b2733", "#6b7683", "#1f5aa6", "#9fc0e4", "#8c2341"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa3ae", "text.color": INK})
PLATES, FPS, HOLD_LAST = 200, 24, 5.0

# --- the plates, and the band of the two models for each plate
walls, readings = h.plates("more noise")
walls, readings = walls[:PLATES], readings[:PLATES]
B = h.bumps(h.line)
low, high = (np.zeros((2, PLATES, len(h.line))) for _ in range(2))
for m, sigmas in enumerate(([h.SIGMA], h.SIGMAS)):
    log_weight, means, covs = h.fit(h.G, readings.T, h.x, h.y, sigmas, [0])
    sd = np.sqrt(np.einsum("ij,pjk,ik->pi", B, covs, B))
    for k in range(PLATES):
        low[m, k], high[m, k] = h.band(h.weights(log_weight[:, k]), means[:, :, k] @ B.T, sd)
inside = (walls > low) & (walls < high)                                 # (model, plate, position)
so_far = 100 * np.cumsum(inside.mean(2), axis=1) / np.arange(1, PLATES + 1)

# --- the picture: 1280 x 720, two bands above each other, and one chart on the right
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
sky.text(60, 672, "Is the true wall inside the 90 % band?", fontsize=25, weight="bold", va="center")
sky.text(60, 632, "Made-up plates. The noise is twice as large as the first model assumes.", fontsize=15, color=SOFT, va="center")
count = sky.text(1216, 672, "", fontsize=25, weight="bold", color=SOFT, ha="right", va="center")
message = sky.text(640, 26, "", fontsize=17, weight="bold", color=BLUE, ha="center", va="center")
for x, colour, width, name in ((60, INK, 3, "true wall, inside"), (240, RED, 5, "outside"), (356, PALE, 14, "90 % band")):
    sky.plot([x, x + 30], [70, 70], color=colour, lw=width, solid_capstyle="butt")
    sky.text(x + 40, 70, name, fontsize=13, color=SOFT, va="center")


class Row:
    """One model: the band of the plate, and the true wall."""

    def __init__(self, bottom, name, colour, model):
        self.model, self.area = model, None
        sky.text(60, bottom + 222, name, fontsize=17, weight="bold", color=colour, va="center")
        self.chart = fig.add_axes([60 / 1280, bottom / 720, 610 / 1280, 200 / 720])
        self.chart.set(xlim=(0, 1), ylim=(-2.4, 2.4), xticks=[], yticks=[])
        self.true, = self.chart.plot([], [], color=INK, lw=2.6, zorder=3)
        self.out, = self.chart.plot([], [], color=RED, lw=5.5, zorder=4, solid_capstyle="round")

    def show(self, k):
        if self.area is not None:
            self.area.remove()
        self.area = self.chart.fill_between(h.line, low[self.model, k], high[self.model, k], color=PALE, lw=0)
        self.true.set_data(h.line, walls[k])
        self.out.set_data(h.line, np.where(inside[self.model, k], np.nan, walls[k]))
        bottom, top = low[:, k].min(), high[:, k].max()                 # the same scale for both rows
        self.chart.set_ylim(bottom - 0.08 * (top - bottom), top + 0.08 * (top - bottom))


rows = [Row(362, "the noise level is taken as known", SOFT, 0), Row(108, "the noise level is unknown", BLUE, 1)]
share = fig.add_axes([790 / 1280, 150 / 720, 400 / 1280, 412 / 720])
share.axhline(90, color=INK, lw=1.4, ls=(0, (1.5, 2)))
share.text(PLATES * 1.15, 94, "90 %: what the band promises", fontsize=13, color=INK, ha="right")
share.set(xlim=(0, PLATES * 1.15), ylim=(40, 100), yticks=[40, 60, 80, 100], xticks=[0, 100, 200])
share.tick_params(length=0, labelsize=13, colors=SOFT)
share.set_xlabel("plates", fontsize=13, color=SOFT)
sky.text(766, 584, "share of the true wall inside the band, so far (%)", fontsize=14, color=SOFT, va="center")
lines = [share.plot([], [], color=c, lw=3.4)[0] for c in (SOFT, BLUE)]
labels = [share.text(0, 0, "", color=c, fontsize=17, weight="bold", va="center") for c in (SOFT, BLUE)]


def draw(k, last=False, plate=None):
    """The picture after k plates. The two rows show the plate `plate` (the last one, if it is not given)."""
    count.set_text(f"plate {k}")
    for row in rows:
        row.show((plate or k) - 1)
    for m in (0, 1):
        lines[m].set_data(np.arange(1, k + 1), so_far[m, :k])
        labels[m].set_position((k + 5, so_far[m, k - 1] - (3.2 if m else 0)))
        labels[m].set_text(f"{so_far[m, k - 1]:.0f} %")
    message.set_text("The readings can tell how noisy they are. Then the band is right again." if last else "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["frame"]:
        draw(int(sys.argv[2]), last=int(sys.argv[2]) >= PLATES)
        fig.savefig("frame.png")
        sys.exit()
    # the first plates stay on the screen for a second; then the count runs, and the rows change three times a second
    counts = [k for k in range(1, 6) for _ in range(FPS)] + list(np.linspace(6, PLATES, 9 * FPS).round().astype(int))
    with tempfile.TemporaryDirectory() as folder:
        for f, k in enumerate(counts):
            seen = k if f < 5 * FPS else counts[f - f % 8]
            draw(k, last=f == len(counts) - 1, plate=seen)
            fig.savefig(f"{folder}/{f:04d}.png")
        hold = f"tpad=stop_mode=clone:stop_duration={HOLD_LAST}"
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png"]
        out = HERE.parent / "counting"
        subprocess.run([*source, "-vf", hold, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-map_metadata", "-1", f"{out}.mp4"], check=True)
        small = f"{hold},fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none"
        subprocess.run([*source, "-vf", small, "-loop", "0", f"{out}.gif"], check=True)
    print("counting.mp4 and counting.gif")
