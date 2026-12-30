"""The film: the same 100 readings, fitted with narrow and with wide bumps. It uses the results of heat.py.

python width.py              writes width.mp4 and width.gif (needs ffmpeg)
python width.py frame 40     writes one frame only, for width number 40 of the list, to frame.png
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, SOFT, BLUE, PALE, RED = "#1b2733", "#6b7683", "#1f5aa6", "#c9dbef", "#8c2341"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa3ae", "text.color": INK})
SECONDS, HOLD_FIRST, HOLD_LAST, FPS = 13, 1.0, 5.0, 24

d = np.load(HERE.parents[1] / "results" / "heat.npz")
W, mean, low, high, inside = d["widths"], d["width_mean"], d["width_low"], d["width_high"], d["width_true"]
y_true, f_true = d["y_true"], d["f_true"]
probable = d["probable"] / d["probable"].max()
line = np.linspace(0, 1, mean.shape[1])
centres = np.linspace(0, 1, d["width_coefficients"].shape[1])

# --- the picture: 1280 x 720, the bumps and the wall on the left, one chart on the right
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
sky = fig.add_axes([0, 0, 1, 1])
sky.set(xlim=(0, 1280), ylim=(0, 720))
sky.axis("off")
sky.text(60, 672, "How wide should the bumps be?", fontsize=25, weight="bold", va="center")
width_text = sky.text(1216, 672, "", fontsize=25, weight="bold", color=SOFT, ha="right", va="center")
message = sky.text(640, 26, "", fontsize=17, weight="bold", color=BLUE, ha="center", va="center")

sky.text(60, 612, "the wall is a sum of these bumps", fontsize=17, weight="bold", color=SOFT, va="center")
top = fig.add_axes([60 / 1280, 472 / 720, 660 / 1280, 118 / 720])
top.set(xlim=(0, 1), ylim=(0, 1.08), xticks=[], yticks=[])
top.spines["left"].set_visible(False)
bump_lines = [top.plot([], [], color=BLUE, lw=1.8, alpha=0.75)[0] for _ in centres]

sky.text(60, 432, "the fitted wall", fontsize=17, weight="bold", color=BLUE, va="center")
count = sky.text(720, 432, "", fontsize=17, weight="bold", color=RED, ha="right", va="center")
wall = fig.add_axes([60 / 1280, 112 / 720, 660 / 1280, 300 / 720])
wall.set(xlim=(0, 1), ylim=(-0.35, 1.0), xticks=[], yticks=[])
mean_line, = wall.plot([], [], color=BLUE, lw=3, zorder=3)
dots_in, = wall.plot([], [], "o", color=RED, ms=10, mec="white", mew=1, zorder=5)
dots_out, = wall.plot([], [], "o", mfc="white", mec=RED, mew=2.6, ms=10, zorder=5)
area = None
sky.fill_between([60, 92], 72, 88, color=PALE)
sky.text(102, 80, "90 % band", fontsize=13, color=SOFT, va="center")
sky.plot([220], [80], "o", color=RED, ms=9)
sky.text(234, 80, "true value, inside", fontsize=13, color=SOFT, va="center")
sky.plot([390], [80], "o", mfc="white", mec=RED, mew=2.4, ms=9)
sky.text(404, 80, "true value, outside", fontsize=13, color=SOFT, va="center")

sky.text(830, 612, "what the readings prefer", fontsize=17, weight="bold", color=SOFT, va="center")
chart = fig.add_axes([830 / 1280, 150 / 720, 386 / 1280, 440 / 720])
chart.set(xlim=(W[0], W[-1]), ylim=(0, 1.08), yticks=[], xticks=[0.1, 0.2, 0.3, 0.4])
chart.tick_params(length=0, labelsize=13, colors=SOFT, pad=7)
chart.set_xlabel("width of a bump", fontsize=13, color=SOFT, labelpad=8)
curve, = chart.plot([], [], color=BLUE, lw=3.4)
end, = chart.plot([], [], "o", color=BLUE, ms=9, clip_on=False, zorder=5)


def draw(k, last=False):
    """The picture for width number k of the list."""
    global area
    width_text.set_text(f"width {W[k]:.2f}")
    for bump, centre in zip(bump_lines, centres):
        bump.set_data(line, np.exp(-0.5 * ((line - centre) / W[k]) ** 2))
    if area is not None:
        area.remove()
    area = wall.fill_between(line, low[k], high[k], color=PALE, lw=0)
    mean_line.set_data(line, mean[k])
    dots_in.set_data(y_true[inside[k]], f_true[inside[k]])
    dots_out.set_data(y_true[~inside[k]], f_true[~inside[k]])
    count.set_text(f"{inside[k].sum()} of {len(y_true)} true values inside")
    curve.set_data(W[:k + 1], probable[:k + 1])
    end.set_data([W[k]], [probable[k]])
    message.set_text("The readings prefer wide bumps. The band is then too narrow for the true wall." if last else "")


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
