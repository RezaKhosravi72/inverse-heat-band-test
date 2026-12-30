"""Figures 1 to 7, from results/heat.npz (heat.py), results/tests.npz (tests.py) and results/compare.npz (compare.py).
Figure 8, the published example, is drawn only where its two files are present: data/published.npz and
results/published_formula.npz.

    python plots.py      writes figures/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAVY, BLUE, PALE, GOLD, RED, GREY = "#0B3156", "#3D6FA5", "#D5E2F1", "#E0A800", "#8C2341", "#78808C"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": NAVY, "axes.labelcolor": "#333", "axes.edgecolor": "#9AA3AE", "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": "#555", "ytick.color": "#555", "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.12})
d, t, c = (np.load(f) for f in ("results/heat.npz", "results/tests.npz", "results/compare.npz"))
line = d["line"]


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def wall(ax, mean, low, high, ok, title):
    """The wall of one fit with its 90 % band, and the ten true values: filled if inside the band."""
    ax.fill_between(line, low, high, color=PALE, label="90 % band")
    ax.plot(line, mean, color=NAVY, lw=2.2, label="posterior mean")
    ax.scatter(d["y_true"][ok], d["f_true"][ok], color=RED, s=40, zorder=4, edgecolor="white", linewidth=0.8, label="true value inside the band")
    if not ok.all():
        ax.scatter(d["y_true"][~ok], d["f_true"][~ok], facecolor="white", s=40, zorder=4, edgecolor=RED, linewidth=1.6, label="true value outside")
    ax.set(xlabel="position y on the wall", xlim=(0, 1), title=title)


# --- 1. the noise level that the readings give
fig, ax = plt.subplots(figsize=(6.4, 3.5))
density = d["p_sigma"] / d["sigmas"]                                     # the list has a constant ratio
ax.fill_between(d["sigmas"], density, color=PALE)
ax.plot(d["sigmas"], density, color=NAVY, lw=2.2)
ax.axvline(0.02, color=RED, lw=1.6)
ax.text(0.0197, density.max(), "the first version\ntook 0.020", color=RED, ha="right", va="top")
ax.text(d["sigma"][0] + 0.0031, 0.62 * density.max(), f"the readings give {d['sigma'][0]:.3f}\n90 % between {d['sigma'][1]:.3f} and {d['sigma'][2]:.3f}", color=NAVY)
ax.set(xlim=(0.012, 0.036), ylim=(0, None), xlabel="noise level (standard deviation of a reading)", yticks=[], ylabel="probability",
       title="The readings determine the noise level")
ax.spines["left"].set_visible(False)
save(fig, "1_noise")

# --- 2. the wall: the first version and the version with unknown noise level and length
fig, ax = plt.subplots(figsize=(7.2, 4.0))
wall(ax, *(d[f"both_{part}"] for part in ("mean", "low", "high", "true")), "The band with the noise level unknown: a little wider")
for end in ("low", "high"):
    ax.plot(line, d[f"first_{end}"], color=GREY, lw=1.2, ls="--", label="band of the first version" if end == "low" else None)
ax.set(ylabel="wall temperature f(y)")
ax.legend(loc="lower left")
save(fig, "2_wall")

# --- 3. the tests: how often is the true wall inside the 90 % band?
names = ["nothing wrong", "noise twice as large", "errors related", "bumps narrower", "wall twice as large", "wall made of sines", "sensors displaced"]
share = 100 * t["inside"].mean(2)                                        # (cases, models)
first, kept, other = share[:, 0], share[:, 2], np.where(np.arange(7) == 4, share[:, 4], share[:, 3])
fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.axvspan(85, 95, color="#EEF1F4", lw=0)
ax.text(90, -0.78, "as it should be", ha="center", color=GREY, fontsize=10)
rows = np.arange(7)
for r in rows:
    ax.plot([min(first[r], kept[r], other[r] if r > 2 else 99), max(first[r], kept[r], other[r] if r > 2 else 0)], [r, r], color="#C9CED6", lw=1.4, zorder=1)
ax.scatter(first, rows, s=62, facecolor="white", edgecolor=GREY, linewidth=1.8, zorder=3, label="first version")
ax.scatter(kept, rows, s=62, color=NAVY, zorder=4, label="noise level and length unknown")
ax.scatter(other[3:], rows[3:], s=62, color=GOLD, marker="D", zorder=5, label="noise level and width or size unknown")
for r in rows:
    best = other[r] if r > 2 else kept[r]
    if abs(best - first[r]) > 3:
        ax.text(first[r] - 2, r, f"{first[r]:.0f}", ha="right", va="center", color=GREY)
    ax.text(best + 2, r, f"{best:.0f}", ha="left", va="center", color="#333")
ax.set(yticks=rows, yticklabels=names, xlim=(38, 102), ylim=(6.6, -1.1), xlabel="true wall inside the 90 % band, in % of 2000 made-up plates")
ax.tick_params(axis="y", length=0, labelsize=11)
ax.spines["left"].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.36, 1.2), ncol=1, handletextpad=0.4)
save(fig, "3_tests")

# --- 4. the width of the bumps: what the readings prefer, and what is true
fig, axes = plt.subplots(3, 1, figsize=(6.4, 6.0), sharex=True, gridspec_kw={"hspace": 0.32})
middle = (line > 0.1) & (line < 0.9)
curves = ((d["probable"] / d["probable"].max(), NAVY, "How probable the readings are (largest value = 1)"),
          (d["width_sd"][:, middle].mean(1), NAVY, "Standard deviation of the wall"),
          (d["width_true"].sum(1), RED, "True wall values inside the band, of 10"))
for ax, (values, colour, title) in zip(axes, curves):
    ax.plot(d["widths"], values, color=colour, lw=2.2, drawstyle="steps-mid" if colour == RED else "default")
    ax.axvline(0.15, color=GREY, lw=1.2, ls="--")
    ax.set_title(title, fontsize=11, color="#333", fontweight="normal")
    ax.set(ylim=(0, None))
axes[0].text(0.155, 0.12, "first version", color=GREY)
axes[2].set(xlabel="width of a bump", xlim=(0.05, 0.40), ylim=(0, 10.8), yticks=[0, 5, 10])
fig.suptitle("The readings prefer wide bumps. The true values do not.", x=0.125, ha="left", color=NAVY, fontweight="bold", fontsize=12.5, y=0.965)
save(fig, "4_width")

# --- 5. the wall with the width 0.15 of the first version, and with the width 0.25 that the readings find more probable
wide = np.argmin(np.abs(d["widths"] - 0.25))
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True, gridspec_kw={"wspace": 0.06})
wall(axes[0], *(d[f"noise_{part}"] for part in ("mean", "low", "high", "true")), f"Width 0.15, as in the first version: {d['noise_true'].sum()} of 10 inside")
wall(axes[1], *(d[f"width_{part}"][wide] for part in ("mean", "low", "high", "true")),
     f"Width 0.25, {d['probable'][wide]:.0f} times as probable: {d['width_true'][wide].sum()} of 10 inside")
axes[0].set(ylabel="wall temperature f(y)", xticks=[0, 0.2, 0.4, 0.6, 0.8])
axes[1].legend(loc="lower left", fontsize=9.5)
save(fig, "5_wall_width")

# --- 6. what the made-up walls look like
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, case, title in zip(axes, (0, 3, 5), ("Bumps of width 0.15", "Bumps of width 0.10", "Sums of sine waves")):
    for wall_k, colour in zip(t["examples"][case], (NAVY, BLUE, GREY)):
        ax.plot(line, wall_k, color=colour, lw=1.8)
    ax.set(xlabel="position y on the wall", xlim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8], title=title)
    ax.title.set_fontsize(11.5)
axes[0].set(ylabel="wall temperature")
save(fig, "6_walls")

# --- 7. three methods for the same posterior
fig, ax = plt.subplots(figsize=(6.8, 2.6))
methods = ["sum over the list", "Gibbs sampling", "NUTS in PyMC"]
seconds = [float(c["sum_seconds"]), float(c["Gibbs_seconds"]), float(c["NUTS_seconds"])]
ax.barh(methods, seconds, color=[NAVY, BLUE, BLUE], height=0.55)
for k, (s, key) in enumerate(zip(seconds, (None, "Gibbs", "NUTS"))):
    note = "the reference" if key is None else f"wall differs by {np.abs((c[f'{key}_mean'] - c['ref_mean']) / c['ref_sd'])[10:91].max():.2f} standard deviations"
    ax.text(s * 1.25, k, f"{s:.2f} s" if s < 1 else f"{s:.0f} s", va="center", color="#333", fontweight="bold")
    ax.text(s * 1.25, k + 0.33, note, va="center", color=GREY, fontsize=9.5)
ax.set(xscale="log", xlim=(0.005, 3000), ylim=(2.7, -0.5), xlabel="computing time, seconds", title="Three methods, one posterior")
ax.tick_params(axis="y", length=0, labelsize=11)
ax.spines["left"].set_visible(False)
save(fig, "7_methods")

# --- 8. the published example: the samples of its authors and the closed formula
if Path("data/published.npz").exists() and Path("results/published_formula.npz").exists():
    pub, own = np.load("data/published.npz"), np.load("results/published_formula.npz")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, gridspec_kw={"wspace": 0.06})
    nodes = np.linspace(1 / 101, 100 / 101, 100)
    for ax, case, title in zip(axes, ("kl1", "kl2", "kl3"), ("Noise 0.1 %", "Noise 5 %", "Noise 5 %, sensors on the left half only")):
        ax.fill_between(nodes, pub[f"{case}_low"], pub[f"{case}_high"], color=PALE, label="95 % interval of the authors' sampler")
        for sign in (-1.96, 1.96):
            ax.plot(nodes, own[f"{case}_mean"] + sign * own[f"{case}_sd"], color=NAVY, lw=1.3, label="95 % interval of the formula" if sign < 0 else None)
        ax.plot(nodes, pub[f"{case}_exact"], color=RED, lw=1.6, ls="--", label="true temperature")
        ax.set(xlabel="position on the rod", xlim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8], title=title)
        ax.title.set_fontsize(11.5)
    axes[0].set(ylabel="temperature at time 0")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=10)
    save(fig, "8_published")
