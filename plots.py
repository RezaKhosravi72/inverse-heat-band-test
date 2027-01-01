"""The figures of the README and the report, from results/heat.npz (heat.py), results/tests.npz (tests.py) and results/compare.npz (compare.py).
Figure 8, the published example, is drawn only where its two files are present: data/published.npz and
results/published_formula.npz.

    python plots.py      writes figures/*.png, and figures/pdf/*.pdf for the report
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLUMN, PAGE = 3.45, 7.1                                        # inches: the width of one column, and of the page
NAVY, BLUE, PALE, RED, GREY = "#0B3156", "#3D6FA5", "#D5E2F1", "#8C2341", "#6B7480"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": "#333", "axes.edgecolor": "#9AA3AE", "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": "#555", "ytick.color": "#555", "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False, "legend.fontsize": 7.5,
    "lines.linewidth": 1.6, "pdf.fonttype": 42})
d, t, c = (np.load(f) for f in ("results/heat.npz", "results/tests.npz", "results/compare.npz"))
line = d["line"]
POSITION, TEMPERATURE = "position y on the wall", "wall temperature f(y)"
Path("figures/pdf").mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(f"figures/pdf/{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)


def wall(ax, mean, low, high, ok):
    """The wall of one fit with its 90 % band, and the ten true values: filled if inside the band."""
    ax.fill_between(line, low, high, color=PALE, lw=0, label="90 % band")
    ax.plot(line, mean, color=NAVY, label="posterior mean")
    ax.scatter(d["y_true"][ok], d["f_true"][ok], color=RED, s=18, zorder=4, edgecolor="white", linewidth=0.5, label="true value, inside")
    if not ok.all():
        ax.scatter(d["y_true"][~ok], d["f_true"][~ok], facecolor="white", s=18, zorder=4, edgecolor=RED, linewidth=1.1, label="true value, outside")
    ax.set(xlabel=POSITION, xlim=(0, 1))


# --- 1. the noise level that the measurements give
fig, ax = plt.subplots(figsize=(COLUMN, 1.45))
density = d["p_sigma"] / d["sigmas"]                                     # the grid of values has a constant ratio
ax.fill_between(d["sigmas"], density, color=PALE, lw=0)
ax.plot(d["sigmas"], density, color=NAVY)
ax.axvline(0.02, color=RED, lw=1.1)
ax.text(0.0196, 0.97 * density.max(), "stated with\nthe data", color=RED, ha="right", va="top")
ax.text(0.0256, 0.62 * density.max(), "inferred", color=NAVY)
ax.set(xlim=(0.012, 0.036), ylim=(0, None), xlabel=r"noise level $\sigma$", yticks=[], ylabel="posterior density")
ax.spines["left"].set_visible(False)
save(fig, "1_noise")

# --- 2. the wall: the baseline model, and the model with unknown noise level and correlation length
fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
wall(ax, *(d[f"both_{part}"] for part in ("mean", "low", "high", "true")))
for end in ("low", "high"):
    ax.plot(line, d[f"first_{end}"], color=GREY, lw=0.9, ls="--", label="baseline band" if end == "low" else None)
ax.set(ylabel=TEMPERATURE)
ax.legend(loc="lower left")
save(fig, "2_wall")

# --- 3. the tests: how often is the true wall inside the 90 % band?
names = ["none", "noise twice as large", "correlated errors", "finer detail", "twice the amplitude", "sum of sine waves", "sensors displaced"]
groups = {"": (0, 0), "errors": (1, 2), "wall": (3, 5), "plate": (6, 6)}
share = 100 * t["inside"].mean(2)                                        # (cases, models)
first, extended = share[:, 0], share[:, 2]
rows = np.array([0, 1.4, 2.4, 3.8, 4.8, 5.8, 7.2])                        # a gap between the groups
fig, ax = plt.subplots(figsize=(5.4, 2.75))
ax.axvspan(85, 95, color="#E9EDF2", lw=0)
ax.text(90, -0.85, "target", ha="center", color=GREY)
ax.text(-0.01, -0.85, "wrong assumption", transform=ax.get_yaxis_transform(), ha="right", color=GREY)
ax.hlines(rows, first, extended, color="#C2C9D2", lw=1.6, zorder=1)
ax.scatter(first, rows, s=30, facecolor="white", edgecolor=GREY, linewidth=1.3, zorder=3, label="baseline model")
ax.scatter(extended, rows, s=32, color=NAVY, zorder=4, label="noise level and correlation length inferred")
for r, a, b in zip(rows, first, extended):
    if abs(a - b) > 3:
        ax.text(a - 1.5, r, f"{a:.0f}", ha="right", va="center", color=GREY)
    ax.text(b + 1.5, r, f"{b:.0f}", ha="left", va="center", color=NAVY, fontweight="bold")
for name, (top, bottom) in groups.items():
    if name:
        ax.text(-0.335, (rows[top] + rows[bottom]) / 2, name, transform=ax.get_yaxis_transform(), rotation=90 if bottom > top else 0,
                ha="center", va="center", color=GREY, fontweight="bold")
        ax.plot([-0.3, -0.3], [rows[top] - 0.35, rows[bottom] + 0.35], transform=ax.get_yaxis_transform(), color="#C2C9D2", lw=1, clip_on=False)
ax.set(yticks=rows, yticklabels=names, xlim=(38, 101), ylim=(7.8, -1.2), xlabel="true wall inside the 90 % band (%)")
ax.tick_params(axis="y", length=0, labelcolor="#333")
ax.spines["left"].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.4)
save(fig, "3_tests")

# --- 4. the width of the basis functions: what the measurements prefer, and what is true
fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 2.8), sharex=True, gridspec_kw={"hspace": 0.42})
middle = (line > 0.1) & (line < 0.9)
curves = ((d["probable"] / d["probable"].max(), NAVY, "Marginal likelihood (largest value = 1)"),
          (d["width_sd"][:, middle].mean(1), NAVY, "Standard deviation of the wall"),
          (d["width_true"].sum(1), RED, "True values inside the band (of 10)"))
for ax, (values, colour, title) in zip(axes, curves):
    ax.plot(d["widths"], values, color=colour, drawstyle="steps-mid" if colour == RED else "default")
    ax.axvline(0.15, color=GREY, lw=0.9, ls="--")
    ax.set_title(title, fontsize=8, fontweight="normal", color="#333")
    ax.set(ylim=(0, None))
axes[0].text(0.145, 0.72, "baseline", color=GREY, ha="right")
axes[2].set(xlabel=r"width $\ell$ of the basis functions", xlim=(0.05, 0.40), ylim=(0, 10.8), yticks=[0, 5, 10])
save(fig, "4_width")

# --- 5. the wall with the baseline width 0.15, and with the width 0.25 that the measurements prefer
wide = np.argmin(np.abs(d["widths"] - 0.25))
fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.0), sharey=True, gridspec_kw={"wspace": 0.07})
wall(axes[0], *(d[f"noise_{part}"] for part in ("mean", "low", "high", "true")))
wall(axes[1], *(d[f"width_{part}"][wide] for part in ("mean", "low", "high", "true")))
axes[0].set(ylabel=TEMPERATURE, title=f"Width 0.15: {d['noise_true'].sum()} of 10 inside", xticks=[0, 0.2, 0.4, 0.6, 0.8])
axes[1].set(title=f"Width 0.25: {d['width_true'][wide].sum()} of 10 inside")
axes[1].legend(loc="lower left")
save(fig, "5_wall_width")

# --- 6. what the simulated walls look like
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.9), sharey=True, gridspec_kw={"wspace": 0.07})
for ax, case, title in zip(axes, (0, 3, 5), ("Baseline: width 0.15", "Finer detail: width 0.10", "Sum of sine waves")):
    for wall_k, colour in zip(t["examples"][case], (NAVY, BLUE, GREY)):
        ax.plot(line, wall_k, color=colour, lw=1.3)
    ax.set(xlabel=POSITION, xlim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8], title=title)
axes[0].set(ylabel="wall temperature")
save(fig, "6_walls")

# --- 7. three methods for the same posterior
fig, ax = plt.subplots(figsize=(COLUMN, 1.4))
seconds = [float(c[f"{key}_seconds"]) for key in ("sum", "Gibbs", "NUTS")]
ax.barh(["sum over a grid", "Gibbs sampling", "NUTS (PyMC)"], seconds, color=[NAVY, BLUE, BLUE], height=0.55)
for k, s in enumerate(seconds):
    ax.text(s * 1.25, k, f"{s:.2f} s" if s < 1 else f"{s:.0f} s", va="center", color="#333")
ax.set(xscale="log", xlim=(0.005, 600), ylim=(2.6, -0.5), xlabel="computing time (s)")
ax.tick_params(axis="y", length=0)
save(fig, "7_methods")

# --- 8. the published example: the samples of its authors and the closed formula
if Path("data/published.npz").exists() and Path("results/published_formula.npz").exists():
    pub, own = np.load("data/published.npz"), np.load("results/published_formula.npz")
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.7), sharey=True, gridspec_kw={"wspace": 0.07})
    nodes = np.linspace(1 / 101, 100 / 101, 100)
    for ax, case, title in zip(axes, ("kl1", "kl2", "kl3"), ("Noise 0.1 %", "Noise 5 %", "Noise 5 %, sensors on the left half")):
        ax.fill_between(nodes, pub[f"{case}_low"], pub[f"{case}_high"], color=PALE, lw=0, label="95 % interval, authors' sampler")
        for sign in (-1.96, 1.96):
            ax.plot(nodes, own[f"{case}_mean"] + sign * own[f"{case}_sd"], color=NAVY, lw=1, label="95 % interval, closed form" if sign < 0 else None)
        ax.plot(nodes, pub[f"{case}_exact"], color=RED, lw=1.1, ls="--", label="true temperature")
        ax.set(xlabel="position on the rod", xlim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8], title=title)
    axes[0].set(ylabel="initial temperature")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3)
    save(fig, "8_published")
