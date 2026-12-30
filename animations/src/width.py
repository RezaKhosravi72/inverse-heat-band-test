"""The animation: the real plate, fitted with bumps of every width from 0.05 to 0.40. It uses the results of heat.py.

python width.py              writes width.mp4 and width.gif (needs ffmpeg)
python width.py frame 40     writes one frame only, for width number 40 of the list, to frame.png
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
SECONDS, HOLD_FIRST, HOLD_LAST, FPS = 14, 1.0, 5.0, 24

# --- the fit for every width, from the results of heat.py
d = np.load("results/heat.npz")
W, mean, low, high, true_in = d["widths"], d["width_mean"], d["width_low"], d["width_high"], d["width_true"]
probable = d["probable"] / d["probable"].max()
fields = [h.solve_plate(h.bumps(np.linspace(0, 1, h.N_GRID + 2), width) @ c) for width, c in zip(W, d["width_coefficients"])]

# --- the picture: 1280 x 720, with the plate and its wall on the left and one chart on the right
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
strip = fig.add_axes([0.04, 0.21, 0.19, 0.50])
plate = fig.add_axes([0.235, 0.21, 0.281, 0.50])
chart = fig.add_axes([0.575, 0.37, 0.375, 0.34])
below = fig.add_axes([0.575, 0.185, 0.375, 0.10], sharex=chart)

sky.text(60, 662, "Which width should the bumps have?", fontsize=25, weight="bold", va="center", color=NAVY)
width_text = sky.text(1216, 662, "", fontsize=25, weight="bold", ha="right", va="center", color=GREY)
message = sky.text(640, 50, "", fontsize=16, weight="bold", color=NAVY, va="center", ha="center")
sky.text(173, 545, "temperature of the wall", fontsize=13, ha="center", color="#333")
sky.text(481, 545, "the plate and its 100 sensors", fontsize=13, ha="center", color="#333")
sky.fill_between([78, 112], 104, 120, color=PALE)
sky.text(122, 112, "90 % band", fontsize=12.5, va="center", color="#333")
sky.plot([238], [112], "o", color=RED, ms=8)
sky.text(252, 112, "true value, inside", fontsize=12.5, va="center", color="#333")
sky.plot([420], [112], "o", mfc="white", mec=RED, mew=2, ms=8)
sky.text(434, 112, "outside", fontsize=12.5, va="center", color="#333")

image = plate.imshow(fields[0].T, origin="lower", extent=(0, 1, 0, 1), cmap=HEAT, vmin=-0.6, vmax=0.6, interpolation="bilinear")
plate.scatter(h.x, h.y, s=7, color="#333", zorder=3)
plate.set(xlim=(0, 1), ylim=(0, 1))
plate.axis("off")
strip.set(xlim=(0.68, -0.12), ylim=(0, 1))                                # the temperature grows to the left
strip.axis("off")
strip.axvline(0, color="#C9CED6", lw=1)
mean_line, = strip.plot([], [], color=NAVY, lw=2.5, zorder=3)
dots_in, = strip.plot([], [], "o", color=RED, ms=7, mec="white", mew=0.8, zorder=5)
dots_out, = strip.plot([], [], "o", mfc="white", mec=RED, mew=2, ms=7, zorder=5)
area = None

chart.set(xlim=(0.05, 0.40), ylim=(0, 1.08), yticks=[0, 0.5, 1])
chart.set_title("How probable the readings are with this width (largest value = 1)", loc="left", fontsize=13.5, color="#333")
chart.tick_params(labelbottom=False)
below.set(ylim=(0, 11), yticks=[0, 10], xlabel="width of a bump")
below.set_title("True values inside the band, of 10", loc="left", fontsize=13.5, color="#333")
line_p, = chart.plot([], [], color=NAVY, lw=2.6)
end_p, = chart.plot([], [], "o", color=NAVY, ms=8)
line_t, = below.plot([], [], color=RED, lw=2.6, drawstyle="steps-post")
end_t, = below.plot([], [], "o", color=RED, ms=8)
label_t = below.text(0, 0, "", color=RED, fontsize=14, weight="bold", va="center")


def draw(k, last=False):
    """The picture for width number k of the list."""
    global area
    width_text.set_text(f"width {W[k]:.2f}")
    image.set_data(fields[k].T)
    if area is not None:
        area.remove()
    area = strip.fill_betweenx(h.line, low[k], high[k], color=PALE, lw=0)
    mean_line.set_data(mean[k], h.line)
    dots_in.set_data(h.f_true[true_in[k]], h.y_true[true_in[k]])
    dots_out.set_data(h.f_true[~true_in[k]], h.y_true[~true_in[k]])
    line_p.set_data(W[:k + 1], probable[:k + 1])
    end_p.set_data([W[k]], [probable[k]])
    line_t.set_data(W[:k + 1], true_in[:k + 1].sum(1))
    end_t.set_data([W[k]], [true_in[k].sum()])
    label_t.set_position((W[k] + 0.006, true_in[k].sum() + (0 if k < 62 else 2.6)))
    label_t.set_ha("left" if k < 62 else "right")
    label_t.set_text(f"{true_in[k].sum()}")
    message.set_text("The readings prefer wide bumps. But then the band is narrow, and half of the true values are outside." if last else "")


if __name__ == "__main__":
    if sys.argv[1:2] == ["frame"]:
        draw(int(sys.argv[2]), last=int(sys.argv[2]) >= len(W) - 1)
        fig.savefig("frame.png")
        sys.exit()
    numbers = np.round(np.linspace(0, len(W) - 1, SECONDS * FPS)).astype(int)
    with tempfile.TemporaryDirectory() as folder:
        for f, k in enumerate(numbers):
            draw(k, last=f == len(numbers) - 1)
            fig.savefig(f"{folder}/{f:04d}.png")
        hold = f"tpad=start_mode=clone:start_duration={HOLD_FIRST}:stop_mode=clone:stop_duration={HOLD_LAST}"
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{folder}/%04d.png"]
        out = HERE.parent / "width"
        subprocess.run([*source, "-vf", hold, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-map_metadata", "-1", f"{out}.mp4"], check=True)
        small = f"{hold},fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none"
        subprocess.run([*source, "-vf", small, "-loop", "0", f"{out}.gif"], check=True)
    print("width.mp4 and width.gif")
